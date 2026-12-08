"""
Inferencja: generowanie linkerów PROTAC modelem po fine-tuningu dla wybranych par (warhead, ligand E3) i różnych
KOMBINACJI TOKENÓW sterujących, żeby zobaczyć, jak model reaguje na długość, typ linkera, klasę ligazy i klasę celu.

Uruchomienie (z korzenia projektu; albo przyciskiem Run w PyCharm, ustawienia w sekcji USTAWIENIA):
    python -m protac_link.inference.infer                              # najlepszy model, 6 przypadków z testu (po jednym na klasę celu)
    python -m protac_link.inference.infer --model bart_bpe_ft_lr3e-05   # inny model z katalogu finetuned_models_<split>/
    python -m protac_link.inference.infer --target-class KINASE --n-cases 4
    python -m protac_link.inference.infer --warhead "*C(=O)Nc1ccc..." --e3 "*c1cccc2c1C(=O)N(...)C2=O" --target-class KINASE
    python -m protac_link.inference.infer --scenarios auto pelne typy cele      # własny zestaw scenariuszy (nazwy niżej)

Przypadek = (warhead z jednym '*', ligand E3 z jednym '*', opcjonalnie prawdziwy linker z bazy). Domyślnie przypadki bierzemy
ze zbioru TEST (model ich nie widział), po jednym na klasę celu, żeby zobaczyć różne cele białkowe.

Scenariusz = zestaw tokenów w wejściu modelu  [L_n] [LINK_x] [SPAN_n] [E3_x] [TGT_x]  warhead <SEP> E3:
    auto          bez żadnych wskazówek ([L_AUTO] [LINK_AUTO] [SPAN_AUTO] [E3_ANY] [TGT_ANY])
    dlugosc       tylko prawdziwa długość linkera
    dlugosc_typ   prawdziwa długość + prawdziwy typ linkera
    rozpietosc    tylko prawdziwa rozpiętość [SPAN_n] (liczba wiązań między punktami przyłączenia; bez długości i typu)
    rozpietosc+N / rozpietosc-N   rozpiętość przesunięta o N wiązań, reszta bez wskazówek
    pelne         wszystkie tokeny prawdziwe (tak jak w danych treningowych)
    typ_<X>       prawdziwa długość, WYMUSZONY typ linkera X (PEG, ALKYL, CYCLIC, LINEAR), reszta prawdziwa
    dlugosc+N / dlugosc-N   długość przesunięta o N atomów względem prawdziwej, reszta prawdziwa (rozpiętość bez wskazówki)
    cel_<X>       jak 'pelne', ale klasa celu zamieniona na X (KINASE, NUCLEAR, EPIGENETIC, BCL2, RAS_TF, OTHER)
    e3_<X>        jak 'pelne', ale klasa ligazy zamieniona na X (CRBN, VHL, IAP, MDM2, OTHER)
  grupy: typy = typ_PEG typ_ALKYL typ_CYCLIC typ_LINEAR | dlugosci = dlugosc-3 dlugosc+3 | rozpietosci = rozpietosc-2 rozpietosc+2
         cele = cel_<wszystkie klasy>
         e3 = e3_<wszystkie klasy>

Wynik w inference_runs/<nazwa>/:  results.json (wszystko, co potrzebne do rysowania), results.csv (tabela), a potem automatycznie
report.html, cases/*.png i scenario_summary.png (rysuje inference/render.py; można go uruchomić osobno na gotowym results.json).
Dla każdego scenariusza generujemy 1 wynik zachłanny (greedy) + (SAMPLES - 1) próbkowanych, żeby zobaczyć też różnorodność.

FILTR I RANKING (pole "ranked" w results.json, sekcja "Ranking po filtrze" w raporcie): z puli CANDIDATES kandydatów na scenariusz
(greedy + próbkowane) zostają linkery, które: (1) spełniają warunki z tokenów i dają się złożyć między warhead i E3 (all_ok),
(2) nie mają wzorca PAINS dotykającego atomów linkera (PAINS w samym warheadzie/E3 nie jest winą linkera), (3) mają SA <= SA_MAX.
Unikalne linkery są sortowane: najpierw częstość w puli (co model powtarza, w tym jest pewniejszy), potem rosnące SA.
Filtr nie zmienia modelu ani samples[0] (greedy), tylko wybiera z puli to, co warto pokazać; gdy nic nie przejdzie, ranking jest pusty.
"""
import argparse
import datetime
import json
import os
import re

import numpy as np
import pandas as pd
import torch
from transformers import set_seed

from protac_link.common.chem import canon, mol_or_none
from protac_link.common.config import abspath, finetune_paths, load_config
from protac_link.common.protac_format import (E3_TOKENS, LINK_TOKENS, SPAN_MAX, TGT_TOKENS, build_input, e3_class, linker_span,
                                              linker_type)
from protac_link.training.generation import build_prompts, check_sample, generate, parse_input
from protac_link.training.models import MODEL_CLASSES
from protac_link.training.train_utils import USE_CUDA, length_limits, load_tokenizer, make_preprocess

# ----------------------------------------------------------------------
# USTAWIENIA (CLI nadpisuje te wartości; reszta parametrów w config.yaml)
# ----------------------------------------------------------------------
MODEL = None                  # nazwa przebiegu (np. "bart_bpe_ft_lr1e-05") albo ścieżka; None = najlepszy wg val loss z summary.csv
N_CASES = 6                   # ile przypadków z testu (po jednym na klasę celu, potem uzupełniane)
TARGET_CLASS_FILTER = None    # np. "KINASE": tylko przypadki z tą klasą celu
SCENARIOS = ["auto", "dlugosc_typ", "rozpietosc", "pelne", "typy", "dlugosci"]
SAMPLES = 4                   # ile wyników pokazać na scenariusz: 1 zachłanny + (SAMPLES-1) próbkowanych
CANDIDATES = 50               # (50: ustawienie sprawdzone w analysis/generation_compare.py) wielkość puli kandydatów na scenariusz (1 zachłanny + próbkowane) do filtra i rankingu; 1 = bez rankingu
SA_MAX = 4.0                  # filtr: linker z SA score powyżej tej wartości odpada (typowe linkery PROTAC mają SA ok. 2)
RANK_TOP = 10                 # (10 jak w generation_compare) ile najlepszych kandydatów po filtrze pokazać w rankingu
TEMPERATURE = 1.0             # temperatura próbkowania (wyższa = bardziej różnorodnie, ale więcej błędów)
TOP_P = 0.95
SEED = 0
DEFAULT_LENGTH = 10           # długość używana, gdy przypadek własny nie ma prawdziwego linkera
RUN_NAME = None               # nazwa katalogu wyników; None = <model>_<data i godzina>

GROUPS = {"typy": ["typ_PEG", "typ_ALKYL", "typ_CYCLIC", "typ_LINEAR"], "dlugosci": ["dlugosc-3", "dlugosc+3"],
          "rozpietosci": ["rozpietosc-2", "rozpietosc+2"],
          "cele": [f"cel_{c}" for c in TGT_TOKENS if c not in ("ANY",)], "e3": [f"e3_{c}" for c in E3_TOKENS if c not in ("ANY",)]}
OUT_ROOT = abspath("inference_runs")


# ----------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------
def finetuned_dir():
    """Katalog z modelami po fine-tuningu dla aktualnego splitu (np. finetuned_models_target)."""
    cfg = load_config()
    return abspath(cfg["training"].get("finetuned_dir", "finetuned_models")) + finetune_paths(cfg).suffix


def resolve_model_dir(name):
    """Nazwa przebiegu / ścieżka -> katalog modelu. None = model z najniższym val loss wg summary.csv."""
    base = finetuned_dir()
    if name:
        path = name if os.path.isdir(name) else os.path.join(base, name)
        if not os.path.isdir(path):
            raise SystemExit(f"Nie ma modelu '{name}'. Dostępne w {base}: {list_models()}")
        return path
    summary = os.path.join(base, "summary.csv")
    if os.path.exists(summary):                                # tabela z finetune.py jest posortowana po val_eval_loss
        best = pd.read_csv(summary).sort_values("val_eval_loss").iloc[0]["run"]
        if os.path.isdir(os.path.join(base, best)):
            return os.path.join(base, best)
    models = list_models()
    if not models:
        raise SystemExit(f"Brak modeli w {base}. Najpierw uruchom training/finetune.py.")
    return os.path.join(base, models[0])


def list_models():
    base = finetuned_dir()
    return sorted(d for d in os.listdir(base) if os.path.exists(os.path.join(base, d, "config.json"))) if os.path.isdir(base) else []


def load_model(model_dir):
    """Wczytuje model i tokenizer (nazwa tokenizera jest w nazwie katalogu: <model>_<tokenizer>_ft_lr<LR>)."""
    tok_name = os.path.basename(model_dir.rstrip("/\\")).split("_")[1]
    tokenizer = load_tokenizer(tok_name)
    mtype = json.load(open(os.path.join(model_dir, "config.json")))["model_type"]       # "bart"
    model = MODEL_CLASSES[mtype].from_pretrained(model_dir)
    model.to("cuda" if USE_CUDA else "cpu").eval()
    return model, tokenizer, mtype


# ----------------------------------------------------------------------
# Przypadki
# ----------------------------------------------------------------------
def cases_from_test(n, seed, target_class=None):
    """
    Przypadki ze zbioru test: po jednym na klasę celu (najpierw największe klasy), w obrębie klasy z różnymi ligazami E3.
    Gdy n jest większe niż liczba klas, kolejne rundy dobierają następne przykłady.
    """
    df = pd.read_csv(finetune_paths(load_config()).test)
    if target_class:
        df = df[df["warhead_type"] == target_class]
        if df.empty:
            raise SystemExit(f"W teście nie ma przykładów z klasą celu {target_class}.")
    rng = np.random.default_rng(seed)
    groups = {k: g.sample(frac=1, random_state=int(rng.integers(1 << 30))) for k, g in df.groupby("warhead_type")}
    order = sorted(groups, key=lambda k: -len(groups[k]))      # największe klasy najpierw
    picked, used_e3 = [], {k: set() for k in groups}
    while len(picked) < n and any(len(g) for g in groups.values()):
        for k in order:
            g = groups[k]
            if not len(g) or len(picked) >= n:
                continue
            fresh = g[~g["e3_class"].isin(used_e3[k])]            # preferuj ligazę, której jeszcze nie pokazano dla tej klasy
            row = (fresh if len(fresh) else g).iloc[0]
            groups[k] = g.drop(row.name)
            used_e3[k].add(row["e3_class"])
            picked.append(row)
    cases = []
    for i, row in enumerate(picked, 1):
        _, _, warhead, e3 = parse_input(row["input"])
        span = row.get("linker_span")
        span = int(span) if pd.notna(span) else linker_span(row["target"])
        cases.append({"id": f"p{i}", "source": "test", "target_name": str(row.get("target_name", "")),
                      "tgt_class": row["warhead_type"], "e3_class": row["e3_class"], "link_type": row["linker_type"],
                      "length": int(row["linker_len"]), "span": span, "warhead": warhead, "e3": e3, "ref_linker": row["target"]})
    return cases


def case_from_args(warhead, e3, tgt_class, e3_cls, length, link_type, name, span=None):
    """Przypadek własny z linii poleceń. Warhead i E3 muszą mieć po jednym '*' (punkt przyłączenia linkera)."""
    for label, smi in (("warhead", warhead), ("E3", e3)):
        m = mol_or_none(smi)
        if m is None or sum(a.GetAtomicNum() == 0 for a in m.GetAtoms()) != 1:
            raise SystemExit(f"{label}: SMILES musi być poprawny i mieć dokładnie jeden punkt przyłączenia '*': {smi}")
    return [{"id": "wlasny", "source": "własny", "target_name": name or "", "tgt_class": tgt_class or "ANY",
             "e3_class": e3_cls or e3_class(e3), "link_type": link_type or "AUTO", "length": length, "span": span,
             "warhead": warhead, "e3": e3, "ref_linker": None}]


# ----------------------------------------------------------------------
# Scenariusze (kombinacje tokenów)
# ----------------------------------------------------------------------
def expand_scenarios(names, case):
    """Grupy (typy, cele, ...) -> pojedyncze scenariusze; pomija zamianę na klasę, którą przypadek już ma."""
    out = []
    for n in names:
        for s in GROUPS.get(n, [n]):
            same = s in (f"cel_{case['tgt_class']}", f"e3_{case['e3_class']}", f"typ_{case['link_type']}")
            no_span = s.startswith("rozpietosc") and not case.get("span")          # przypadek bez znanej rozpiętości
            if not same and not no_span and s not in out:
                out.append(s)
    return out


def scenario_input(case, name):
    """(wejście modelu, opis po polsku) dla scenariusza `name` i przypadku `case`. Brakujące wartości = tokeny neutralne."""
    true_len = case["length"] or DEFAULT_LENGTH
    true = {"link": case["link_type"] if case["link_type"] in LINK_TOKENS else "AUTO",
            "e3": case["e3_class"] if case["e3_class"] in E3_TOKENS else "ANY",
            "tgt": case["tgt_class"] if case["tgt_class"] in TGT_TOKENS else "ANY"}
    # domyślnie wszystko prawdziwe; scenariusz nadpisuje wybrane pola
    true_span = case.get("span") or "AUTO"
    s = {"length": true_len, "span": true_span, **true}
    if name == "auto":
        s = {"length": "AUTO", "link": "AUTO", "span": "AUTO", "e3": "ANY", "tgt": "ANY"}
        desc = "bez wskazówek: model sam wybiera długość, typ i rozpiętość, a ligazę i cel odgaduje"
    elif name == "dlugosc":
        s = {"length": true_len, "link": "AUTO", "span": "AUTO", "e3": "ANY", "tgt": "ANY"}
        desc = "tylko prawdziwa długość linkera"
    elif name == "dlugosc_typ":
        s.update(e3="ANY", tgt="ANY", span="AUTO")
        desc = "prawdziwa długość i typ linkera, bez informacji o rozpiętości, ligazie i celu"
    elif name == "rozpietosc":
        s = {"length": "AUTO", "link": "AUTO", "span": true_span, "e3": "ANY", "tgt": "ANY"}
        desc = f"tylko prawdziwa rozpiętość [SPAN_{true_span}] (liczba wiązań między punktami przyłączenia)"
    elif m := re.fullmatch(r"rozpietosc([+-]\d+)", name):
        s = {"length": "AUTO", "link": "AUTO", "span": max(2, min(SPAN_MAX, int(true_span) + int(m.group(1)))), "e3": "ANY", "tgt": "ANY"}
        desc = f"rozpiętość {s['span']} zamiast prawdziwej {true_span}"
    elif name == "pelne":
        desc = "wszystkie tokeny prawdziwe (jak w danych treningowych)"
    elif m := re.fullmatch(r"typ_([A-Z]+)", name):
        s["link"] = m.group(1)
        desc = f"wymuszony typ linkera {m.group(1)}"
    elif m := re.fullmatch(r"dlugosc([+-]\d+)", name):
        s["length"] = max(4, min(30, true_len + int(m.group(1))))
        s["span"] = "AUTO"                                  # przesunięta długość nie pasuje do prawdziwej rozpiętości
        desc = f"długość {s['length']} zamiast prawdziwej {true_len}"
    elif m := re.fullmatch(r"cel_([A-Z0-9_]+)", name):
        s["tgt"] = m.group(1)
        desc = f"klasa celu zamieniona na {m.group(1)} (prawdziwa: {case['tgt_class']})"
    elif m := re.fullmatch(r"e3_([A-Z0-9]+)", name):
        s["e3"] = m.group(1)
        desc = f"klasa ligazy zamieniona na {m.group(1)} (prawdziwa: {case['e3_class']})"
    else:
        raise SystemExit(f"Nieznany scenariusz '{name}'. Zobacz opis na początku pliku infer.py.")
    for fam, table in (("link", LINK_TOKENS), ("e3", E3_TOKENS), ("tgt", TGT_TOKENS)):
        if s[fam] not in table:
            raise SystemExit(f"Scenariusz '{name}': nieznana wartość {s[fam]} (dostępne: {list(table)})")
    cond_cfg = load_config()["data"].get("finetune_conditioning", {})      # model uczony bez [E3_x] / [TGT_x] nie dostaje ich też w zapytaniu
    inp = build_input(s["length"] if s["length"] != "AUTO" else 0, case["warhead"], case["e3"], link_type=s["link"],
                      e3_cls=s["e3"] if cond_cfg.get("use_e3_token", False) else None,
                      length_token="AUTO" if s["length"] == "AUTO" else None,
                      tgt_cls=s["tgt"] if cond_cfg.get("use_target_token", False) else None, span=s["span"])
    return inp, desc


# ----------------------------------------------------------------------
# Generowanie i ocena
# ----------------------------------------------------------------------
def describe(linker):
    """Długość (ciężkie atomy bez '*') i typ wygenerowanego linkera albo (None, None), gdy SMILES jest niepoprawny."""
    m = mol_or_none(linker)
    if m is None:
        return None, None
    return m.GetNumHeavyAtoms(), linker_type(linker)


def sample_record(chk, linker, kind, inp):
    """Wynik check_sample + opis linkera -> rekord zapisywany w results.json (wspólny dla próbek i listy rankingowej)."""
    n_atoms, ltype = describe(linker)
    return {"kind": kind, "linker": linker, "valid": bool(chk["valid"]), "len_ok": chk["len_ok"],
            "type_ok": chk["type_ok"], "span_ok": chk["span_ok"], "span": linker_span(linker),
            "asm": bool(chk["asm"]), "all_ok": bool(chk["all_ok"]), "novel": bool(chk["novel"]),
            "n_atoms": n_atoms, "type": ltype, "sa": chk["sa"], "pains_linker": chk.get("pains_linker")}


def passes_filter(rec):
    """
    Filtr jakości kandydata (uczciwa wersja): (1) spełnia warunki z tokenów i da się złożyć (all_ok),
    (2) żaden wzorzec PAINS nie dotyka atomów LINKERA (PAINS w warheadzie/E3 nie jest winą linkera),
    (3) SA nie przekracza SA_MAX (odcina skrajnie trudne do syntezy). Brak SA (brak modułu Contrib) nie dyskwalifikuje.
    """
    return bool(rec["all_ok"] and rec["pains_linker"] is not True and (rec["sa"] is None or rec["sa"] <= SA_MAX))


def rank_candidates(pool, ref):
    """
    Pula (lista rekordów, pierwszy = greedy) -> lista unikalnych linkerów, które przeszły filtr, posortowana:
    najpierw częstość w puli (model powtarza to, czego jest pewny), potem rosnące SA (łatwiejsza synteza).
    Do rekordu dodajemy count (ile razy linker wystąpił w puli) i is_ref (= linker z bazy).
    """
    groups = {}
    for rec in pool:
        groups.setdefault(rec["canon"], []).append(rec)
    ranked = []
    for canon_smi, recs in groups.items():
        first = recs[0]
        if canon_smi is None or not passes_filter(first):
            continue
        ranked.append({**{k: v for k, v in first.items() if k != "canon"}, "kind": "ranked", "count": len(recs),
                       "is_ref": bool(ref and canon_smi == ref)})
    ranked.sort(key=lambda r: (-r["count"], r["sa"] if r["sa"] is not None else 99.0))
    return ranked[:RANK_TOP]


def run_inference(model, tokenizer, cases, scenario_names, train_linkers, max_in):
    """
    Dla każdej pary (przypadek, scenariusz): pula CANDIDATES kandydatów (1 zachłanny + próbkowane), każdy oceniony check_sample().
    Pokazujemy pierwsze SAMPLES z puli (samples[0] = greedy) oraz ranking po filtrze jakości (`ranked`, patrz rank_candidates).
    """
    add_eos, _ = make_preprocess(tokenizer, max_in)
    jobs = []                                                   # (indeks przypadku, scenariusz, wejście, opis)
    for ci, case in enumerate(cases):
        for name in expand_scenarios(scenario_names, case):
            inp, desc = scenario_input(case, name)
            jobs.append((ci, name, inp, desc))
    rows = [(inp, "") for _, _, inp, _ in jobs]
    prompts, keep = build_prompts(tokenizer, rows, add_eos, max_in)
    gen_kw = dict(batch_size=64, max_new=64)
    pool_size = max(SAMPLES, CANDIDATES)
    greedy = generate(model, tokenizer, prompts, **gen_kw)
    sampled = generate(model, tokenizer, prompts, num_return=pool_size - 1, sample=True,
                       temperature=TEMPERATURE, top_p=TOP_P, **gen_kw) if pool_size > 1 else [[] for _ in prompts]

    for case in cases:
        case["scenarios"] = []
    for k, ji in enumerate(keep):                               # za długie wejścia zostały pominięte przez build_prompts
        ci, name, inp, desc = jobs[ji]
        case = cases[ci]
        ref = canon(case["ref_linker"]) if case["ref_linker"] else None
        pool = []
        for kind, linker in [("greedy", greedy[k][0])] + [("sample", x) for x in sampled[k]]:
            chk = check_sample(inp, linker, train_linkers, linker_pains=True)
            pool.append({**sample_record(chk, linker, kind, inp), "canon": chk["canon"], "is_ref": bool(ref and chk["canon"] == ref)})
        samples = [{kk: v for kk, v in r.items() if kk != "canon"} for r in pool[:SAMPLES]]
        passed = [r for r in pool if passes_filter(r)]
        case["scenarios"].append({"name": name, "desc": desc, "input": inp,
                                  "tokens": " ".join(t for t in inp.split() if re.match(r"\[(L_|LINK_|SPAN_|E3_|TGT_)", t)),
                                  "samples": samples, "ranked": rank_candidates(pool, ref),
                                  "pool": {"n": len(pool), "unique": len({r["canon"] for r in pool if r["canon"]}),
                                           "all_ok": sum(r["all_ok"] for r in pool), "passed": len(passed),
                                           "unique_passed": len({r["canon"] for r in passed})}})
    return cases


def flat_table(cases):
    """Wyniki jako płaska tabela (jeden wiersz = jeden wygenerowany linker)."""
    recs = []
    for c in cases:
        for s in c["scenarios"]:
            for i, x in enumerate(s["samples"]):
                recs.append({"case": c["id"], "target": c["target_name"], "tgt_class": c["tgt_class"], "e3_class": c["e3_class"],
                             "scenario": s["name"], "tokens": s["tokens"], "sample": i, **x, "ref_linker": c["ref_linker"],
                             "warhead": c["warhead"], "e3": c["e3"]})
            for i, x in enumerate(s.get("ranked", [])):          # ranking po filtrze: kind = "ranked", sample = pozycja w rankingu
                recs.append({"case": c["id"], "target": c["target_name"], "tgt_class": c["tgt_class"], "e3_class": c["e3_class"],
                             "scenario": s["name"], "tokens": s["tokens"], "sample": i, **x, "ref_linker": c["ref_linker"],
                             "warhead": c["warhead"], "e3": c["e3"]})
    return pd.DataFrame(recs)


# ----------------------------------------------------------------------
def main():
    global SAMPLES, TEMPERATURE, CANDIDATES, SA_MAX, RANK_TOP    # ustawienia z CLI nadpisują stałe z sekcji USTAWIENIA
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--n-cases", type=int, default=N_CASES)
    ap.add_argument("--target-class", default=TARGET_CLASS_FILTER)
    ap.add_argument("--scenarios", nargs="+", default=SCENARIOS)
    ap.add_argument("--samples", type=int, default=SAMPLES)
    ap.add_argument("--candidates", type=int, default=CANDIDATES, help="pula kandydatów na scenariusz do filtra i rankingu")
    ap.add_argument("--sa-max", type=float, default=SA_MAX, help="filtr: maksymalny SA score linkera")
    ap.add_argument("--rank-top", type=int, default=RANK_TOP, help="ile linkerów pokazać w rankingu")
    ap.add_argument("--temperature", type=float, default=TEMPERATURE)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--run-name", default=RUN_NAME)
    ap.add_argument("--warhead", help="własny warhead (SMILES z jednym '*')")
    ap.add_argument("--e3", help="własny ligand E3 (SMILES z jednym '*')")
    ap.add_argument("--e3-class")
    ap.add_argument("--length", type=int, default=DEFAULT_LENGTH)
    ap.add_argument("--link-type")
    ap.add_argument("--span", type=int, help="rozpiętość [SPAN_n] dla przypadku własnego (liczba wiązań między punktami przyłączenia)")
    ap.add_argument("--name", help="nazwa celu dla przypadku własnego (tylko opis)")
    ap.add_argument("--no-render", action="store_true", help="tylko results.json/csv, bez HTML i PNG")
    args = ap.parse_args()
    SAMPLES, TEMPERATURE, CANDIDATES, SA_MAX, RANK_TOP = args.samples, args.temperature, args.candidates, args.sa_max, args.rank_top
    set_seed(args.seed)

    model_dir = resolve_model_dir(args.model)
    model, tokenizer, mtype = load_model(model_dir)
    cfg = load_config()
    run_cfg = next(m for m in cfg["training"]["models"] if m["type"] == mtype)
    max_in, _ = length_limits(cfg["training"]["pretraining"], run_cfg)
    print(f"Model: {model_dir} ({mtype}, urządzenie: {next(model.parameters()).device})")

    if args.warhead and args.e3:
        cases = case_from_args(args.warhead, args.e3, args.target_class, args.e3_class, args.length, args.link_type, args.name, args.span)
    else:
        cases = cases_from_test(args.n_cases, args.seed, args.target_class)
    train_linkers = {canon(t) for t in pd.read_csv(finetune_paths(cfg).train)["target"]} - {None}   # do oceny „nowy linker”

    cases = run_inference(model, tokenizer, cases, args.scenarios, train_linkers, max_in)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(OUT_ROOT, args.run_name or f"{os.path.basename(model_dir)}_{stamp}")
    os.makedirs(out, exist_ok=True)
    meta = {"model": os.path.basename(model_dir), "model_type": mtype, "split": finetune_paths(cfg).split,
            "date": stamp, "seed": args.seed, "samples": SAMPLES, "candidates": CANDIDATES, "sa_max": SA_MAX,
            "temperature": TEMPERATURE, "top_p": TOP_P,
            "scenarios": args.scenarios}
    with open(os.path.join(out, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "cases": cases}, f, ensure_ascii=False, indent=1)
    flat_table(cases).to_csv(os.path.join(out, "results.csv"), index=False)
    print(f"Zapisano wyniki: {out}")

    if not args.no_render:
        from protac_link.inference.render import render_run       # import tutaj: rysowanie nie jest potrzebne do samego generowania
        render_run(out)


if __name__ == "__main__":
    main()
