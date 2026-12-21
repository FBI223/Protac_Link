"""
Generowanie linkerów i ocena jakości (wspólne dla finetune.py i analysis/ablation.py).

Metryki jednego wygenerowanego linkera (check_sample):
  valid     - poprawny SMILES z dokładnie dwoma punktami przyłączenia '*'
  len_ok    - liczba ciężkich atomów zgodna z [L_n] z wejścia (tylko gdy wejście ma jawną długość)
  type_ok   - typ linkera zgodny z [LINK_x] z wejścia (tylko gdy wejście ma jawny typ)
  span_ok   - liczba wiązań między punktami przyłączenia zgodna z [SPAN_n] z wejścia (tylko gdy wejście ma jawną wartość)
  asm       - linker da się wstawić między warhead i ligand E3 tak, żeby powstała poprawna cząsteczka
  all_ok    - valid + asm + zgodność z długością, typem i [SPAN_n]
  novel     - linkera nie ma w zbiorze train
  sa, rot_ratio, hbd, pains - jakość chemiczna (common/props.py): SA score, udział wiązań rotowalnych, donory H linkera i filtr PAINS
                              złożonego PROTAC-a; raportowane jako średnie obok wartości dla prawdziwych linkerów (ref_*)

Dla zbiorów, w których to samo wejście (warhead + E3) ma kilka różnych poprawnych linkerów (seria SAR), `exact` (jeden wzorzec)
ma sufit poniżej 100%, więc raportujemy też:
  exact_any     - wynik zgadza się z KTÓRYMKOLWIEK znanym linkerem dla tego warheadu i E3 (w danym zbiorze)
  exact_ceiling - maksymalne `exact` dla modelu deterministycznego (dla każdej pary warhead+E3 najczęstszy linker)
"""
import re
from functools import lru_cache

import numpy as np
import torch

from protac_link.common.assemble import assemble, role_atoms
from protac_link.common.chem import canon, mol_or_none, n_dummies, no_stereo
from protac_link.common.props import is_pains, linker_props, pains_touches
from protac_link.common.protac_format import linker_span, linker_type
from protac_link.training.train_utils import USE_CUDA

COND_TOKEN = re.compile(r"^\[(L_|LINK_|SPAN_|E3_|TGT_|POTENCY_|DIST_|ANG_|SHAPE_)")


# ----------------------------------------------------------------------
# Wejście, kanonizacja, podstawienie linkera
# ----------------------------------------------------------------------
def parse_input(inp):
    """Wejście -> (długość lub None, typ lub None, warhead, e3). [L_AUTO] i [LINK_AUTO] oznaczają brak wymagania."""
    toks = inp.split()
    length = ltype = None
    for t in toks:
        m = re.fullmatch(r"\[L_(\d+)\]", t)
        if m:
            length = int(m.group(1))
        m = re.fullmatch(r"\[LINK_(PEG|ALKYL|CYCLIC|LINEAR)\]", t)
        if m:
            ltype = m.group(1)
    rest = [t for t in toks if not COND_TOKEN.match(t)]
    if "<SEP>" in rest:
        i = rest.index("<SEP>")
        return length, ltype, " ".join(rest[:i]), " ".join(rest[i + 1:])
    return length, ltype, None, None


def parse_span(inp):
    """Wymagana liczba wiązań między punktami przyłączenia z [SPAN_n] albo None ([SPAN_AUTO] lub brak tokenu)."""
    for t in inp.split():
        m = re.fullmatch(r"\[SPAN_(\d+)\]", t)
        if m:
            return int(m.group(1))
    return None


@lru_cache(maxsize=8192)
def _cached_mol(smiles):
    """Ten sam warhead / ligand E3 jest oceniany wielokrotnie (próbkowanie) - parsujemy go raz. Cząsteczek nie modyfikować!"""
    return mol_or_none(smiles)


def assemble_ok(warhead, e3, linker):
    """Czy linker da się wstawić między warhead i E3 tak, żeby powstała poprawna cząsteczka (obie orientacje)."""
    return assemble(_cached_mol(warhead), _cached_mol(e3), _cached_mol(linker)) is not None


# ----------------------------------------------------------------------
# Generacja
# ----------------------------------------------------------------------
def build_prompts(tokenizer, rows, add_eos, max_in):
    """Zwraca (prompty jako listy id, indeksy zachowanych wierszy). Za długie wejścia są pomijane."""
    prompts, keep = [], []
    for idx, (inp, _) in enumerate(rows):
        ids = add_eos([tokenizer(inp)["input_ids"]])[0]
        if len(ids) <= max_in + 1:
            prompts.append(ids)
            keep.append(idx)
    return prompts, keep


@torch.no_grad()
def generate(model, tokenizer, prompts, *, num_beams=1, num_return=1, sample=False,
             batch_size=128, max_new=64, temperature=1.0, top_p=0.95):
    """Zwraca dla każdego promptu listę `num_return` napisów (SMILES linkera)."""
    model.eval()
    device = next(model.parameters()).device
    pad_id, eos_id = tokenizer.pad_token_id, tokenizer.eos_token_id
    order = np.argsort([len(p) for p in prompts])           # sortowanie po długości = mniej paddingu
    results = [None] * len(prompts)
    for s in range(0, len(order), batch_size):
        batch_idx = order[s:s + batch_size]
        batch = [prompts[i] for i in batch_idx]
        width = max(len(b) for b in batch)
        ids = torch.tensor([b + [pad_id] * (width - len(b)) for b in batch], device=device)
        mask = torch.tensor([[1] * len(b) + [0] * (width - len(b)) for b in batch], device=device)
        kwargs = dict(attention_mask=mask, max_new_tokens=max_new, num_return_sequences=num_return,
                      pad_token_id=pad_id, eos_token_id=eos_id,
                      decoder_start_token_id=model.config.decoder_start_token_id)
        if sample:
            kwargs.update(do_sample=True, temperature=temperature, top_p=top_p, top_k=0, num_beams=1)
        else:
            kwargs.update(do_sample=False, num_beams=num_beams)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_CUDA):
            out = model.generate(input_ids=ids, **kwargs)
        texts = [t.replace(" ", "") for t in tokenizer.batch_decode(out, skip_special_tokens=True)]   # SMILES bez spacji
        for j, bi in enumerate(batch_idx):
            results[bi] = texts[j * num_return:(j + 1) * num_return]
    return results


# ----------------------------------------------------------------------
# Ocena
# ----------------------------------------------------------------------
def check_sample(inp, pred, train_linkers, linker_pains=False):
    """Ocena jednego wygenerowanego linkera względem warunków z wejścia.
    linker_pains=True dodaje klucz "pains_linker": czy wzorzec PAINS dotyka atomów linkera (wolniejsze; używa infer.py)."""
    length, ltype, warhead, e3 = parse_input(inp)
    mol = mol_or_none(pred)
    valid = mol is not None and n_dummies(mol) == 2
    len_ok = None if length is None else bool(valid and mol.GetNumHeavyAtoms() == length)
    type_ok = None if ltype is None else bool(valid and linker_type(pred) == ltype)
    span = parse_span(inp)
    span_ok = None if span is None else bool(valid and linker_span(mol) == span)
    asm_mol = assemble(_cached_mol(warhead), _cached_mol(e3), mol) if valid and warhead and e3 else None
    asm = asm_mol is not None
    c = no_stereo(mol) if valid else None
    props = linker_props(mol) if valid else None
    out = {"valid": valid, "canon": c, "len_ok": len_ok, "type_ok": type_ok, "span_ok": span_ok, "asm": asm,
           "all_ok": valid and asm and len_ok is not False and type_ok is not False and span_ok is not False,
           # „nowy” w najłagodniejszym sensie: kanoniczny linker (bez stereochemii, `no_stereo`) nie występuje w zbiorze TRAIN fine-tuningu (train_linkers jest zbiorem
           # kanonicznych SMILES-ów z `common.chem.canon`). Ostrzejsze poziomy (ściśle nowy, daleko) liczy analysis/novelty_reference.NoveltyReference tylko dla takich linkerów.
           "novel": valid and c not in train_linkers,
           "pains": is_pains(asm_mol) if asm else None,
           "sa": props["sa"] if props else None, "rot_ratio": props["rot_ratio"] if props else None,
           "hbd": props["hbd"] if props else None}
    if linker_pains:
        out["pains_linker"] = pains_touches(asm_mol, role_atoms(asm_mol)["linker"]) if asm else None
    return out


def quality_means(checks, prefix=""):
    """Średnie jakości chemicznej (SA, elastyczność, donory H) i odsetek PAINS wśród ocenionych próbek (pomija brakujące wartości)."""
    out = {}
    for k in ("sa", "rot_ratio", "hbd"):
        vals = [c[k] for c in checks if c[k] is not None]
        out[f"{prefix}{k}_mean"] = float(np.mean(vals)) if vals else float("nan")
    out[f"{prefix}pains"] = pct(c["pains"] for c in checks if c["pains"] is not None)
    return out


def random_subset(n, m, seed=0):
    """Posortowane indeksy losowej próbki m z n elementów (ustalone ziarno; None/0/m >= n = wszystkie). Zbiory val i test są
    ułożone wg baz, więc samo `[:m]` dawałoby wycinek jednej bazy zamiast reprezentatywnej próbki."""
    if not m or m >= n:
        return list(range(n))
    return sorted(np.random.default_rng(seed).choice(n, size=int(m), replace=False).tolist())


def pair_key(inp):
    """Klucz pary (warhead, E3) z wejścia modelu - niezależny od tokenów sterujących."""
    _, _, warhead, e3 = parse_input(inp)
    return warhead, e3


def reference_sets(rows):
    """rows: (input, target). Zwraca ({para (warhead, E3): zbiór kanonicznych linkerów}, sufit exact w ułamku)."""
    counts = {}
    for inp, tgt in rows:
        c = canon(tgt)
        if c is not None:
            counts.setdefault(pair_key(inp), {}).setdefault(c, 0)
            counts[pair_key(inp)][c] += 1
    ceiling = sum(max(v.values()) for v in counts.values()) / max(len(rows), 1)
    return {k: set(v) for k, v in counts.items()}, ceiling


def pct(flags):
    flags = list(flags)
    return 100.0 * sum(flags) / max(len(flags), 1)


def evaluate_generation(model, tokenizer, rows, add_eos, max_in, train_linkers, topk=1, n_sample_prompts=0,
                        samples_per_prompt=10, **gen_kw):
    """
    rows: lista (input, target). Zwraca słownik metryk w % (zachłannie; opcjonalnie beam search top-k
    i próbkowanie wielu linkerów na zapytanie). gen_kw: batch_size, max_new, temperature, top_p (patrz generate()).
    """
    prompts, keep = build_prompts(tokenizer, rows, add_eos, max_in)
    n = len(prompts)
    if n == 0:
        return {}
    kept = [rows[i] for i in keep]
    out = {"n": n, "dropped": len(rows) - n}

    # --- zachłannie ---
    preds = [p[0] for p in generate(model, tokenizer, prompts, **gen_kw)]
    checks = [check_sample(inp, p, train_linkers) for (inp, _), p in zip(kept, preds)]
    refs = [canon(t) for _, t in kept]
    valid = [c for c in checks if c["valid"]]
    out["valid"] = pct(c["valid"] for c in checks)
    out["exact"] = pct(c["canon"] is not None and c["canon"] == r for c, r in zip(checks, refs))
    pair_refs, ceiling = reference_sets(kept)                              # wszystkie znane linkery dla tej samej pary warhead+E3
    row_refs = [pair_refs.get(pair_key(inp), set()) for inp, _ in kept]
    out["exact_any"] = pct(c["canon"] is not None and c["canon"] in rr for c, rr in zip(checks, row_refs))
    out["exact_ceiling"] = 100.0 * ceiling
    novel_gold = [r is not None and r not in train_linkers for r in refs]        # złoty linker spoza train
    out["novel_targets"] = pct(novel_gold)
    out["exact_novel"] = pct(c["canon"] is not None and c["canon"] == r for c, r, nv in zip(checks, refs, novel_gold) if nv)
    out["len_ok"] = pct(c["len_ok"] for c in checks if c["len_ok"] is not None)
    out["type_ok"] = pct(c["type_ok"] for c in checks if c["type_ok"] is not None)
    out["span_ok"] = pct(c["span_ok"] for c in checks if c["span_ok"] is not None)
    out["assemble_ok"] = pct(c["asm"] for c in checks)
    out["all_ok"] = pct(c["all_ok"] for c in checks)
    out["novel"] = pct(c["novel"] for c in valid) if valid else 0.0       # wśród ważnych: linker spoza zbioru train
    out["unique"] = 100.0 * len({c["canon"] for c in valid}) / max(len(valid), 1)
    out["ref_unique"] = 100.0 * len({r for r in refs if r}) / max(n, 1)    # różnorodność prawdziwych linkerów w próbce
    # jakość chemiczna: wygenerowane linkery vs prawdziwe linkery z bazy dla tych samych wejść (odniesienie do interpretacji)
    out.update(quality_means(checks))
    out.update(quality_means([check_sample(inp, t, train_linkers) for inp, t in kept], prefix="ref_"))

    # --- beam search: czy prawdziwy linker jest w top-k ---
    if topk > 1:
        beams = generate(model, tokenizer, prompts, num_beams=topk, num_return=topk, **gen_kw)
        out[f"top{topk}"] = pct(r is not None and r in {canon(p) for p in plist} for plist, r in zip(beams, refs))
        out[f"top{topk}_any"] = pct(bool({canon(p) for p in plist} & rr) for plist, rr in zip(beams, row_refs))

    # --- próbkowanie: wiele linkerów na zapytanie (różnorodność i nowość - właściwa jakość generatora) ---
    if n_sample_prompts > 0:
        sel = random_subset(n, n_sample_prompts, 0)         # losowa (ale stała) próbka zapytań, nie początek pliku
        samples = generate(model, tokenizer, [prompts[i] for i in sel], num_return=samples_per_prompt, sample=True, **gen_kw)
        tot = v = nov = ok = 0
        uniq_ratio, distinct = [], []
        for (inp, _), plist in zip([kept[i] for i in sel], samples):
            cs = [check_sample(inp, p, train_linkers) for p in plist]
            vc = [c for c in cs if c["valid"]]
            tot += len(cs)
            v += len(vc)
            nov += sum(c["novel"] for c in vc)
            ok += sum(c["all_ok"] for c in cs)
            distinct.append(len({c["canon"] for c in cs if c["all_ok"]}))
            uniq_ratio.append(len({c["canon"] for c in vc}) / max(len(vc), 1))
        out["sample_valid"] = 100.0 * v / max(tot, 1)
        out["sample_all_ok"] = 100.0 * ok / max(tot, 1)        # poprawny, zgodny z długością i typem, da się podstawić
        out["sample_novel"] = 100.0 * nov / max(v, 1)          # wśród ważnych: spoza train
        out["sample_unique"] = 100.0 * float(np.mean(uniq_ratio))
        out["sample_distinct_ok"] = float(np.mean(distinct))   # ile różnych dobrych linkerów na zapytanie
    return out
