"""
Uczciwa ocena generacji dla finetune.py (a funkcje pomocnicze używa też analysis/ablation.py).

Trzy tryby oceny (patrz analysis/honest_eval.py):
  AUTO    wszystkie tokeny sterujące neutralne ([L_AUTO] [LINK_AUTO] [SPAN_AUTO] [E3_ANY] [TGT_ANY])  <- GŁÓWNY wynik
  PRED    podpowiedzi PRZEWIDZIANE z warheadu i E3 (las losowy uczony tylko na train)
  ORACLE  podpowiedzi ze złotego linkera (to liczy generation.evaluate_generation; górna granica)
oraz punkty odniesienia bez podpowiedzi (najbliższy sąsiad, najczęstszy linker) liczone na tych samych przykładach testu
i exact na linkerach NOWYCH (spoza train).

Dlaczego nie tylko exact: ten sam warhead z tym samym E3 ma w danych często kilka różnych linkerów, więc trafienie w JEDEN linker z bazy
jest miarą surową. Dlatego w trybie AUTO raportujemy też:
  top-k      czy złoty linker jest wśród k propozycji beam search (k = 3, 5, 10) oraz top-k_any: czy któraś propozycja to KTÓRYKOLWIEK
             znany linker dla tej pary warhead+E3
  wiarygodność  linker jest "sensowny", gdy: poprawny SMILES z dwoma '*', da się go wstawić między warhead i E3 (składalność), ma długość
             w zakresie linkerów z train (percentyle 1-99) i SA nie gorsze niż percentyl 99 linkerów z train
  rozkład    odległość rozkładu długości i typu wygenerowanych linkerów od rozkładu złotych linkerów testu (total variation, 0% = identyczne)

Zwracane klucze (bez prefiksu test_; finetune.py dopisuje go):
  auto_valid, auto_exact, auto_all_ok, auto_exact_novel, auto_novel, auto_top3/5/10, auto_top3_any/5_any/10_any
  auto_plausible          % przykładów, w których zachłanny wynik jest sensowny
  auto_beam_plausible     średni % sensownych wśród propozycji beam search
  auto_beam_distinct      średnia liczba RÓŻNYCH sensownych propozycji na zapytanie (z K propozycji)
  auto_len_tv, auto_type_tv   odległość rozkładu długości i typu od rozkładu złotych linkerów (%, niżej = lepiej)
  auto_sim, auto_sim_top3/5/10   Tanimoto x 100 do złotego linkera: propozycja nr 1 / najlepsza z k propozycji (częściowy kredyt za linker bliski wzorcowi)
  auto_near_miss          % przykładów, w których propozycja nr 1 jest INNA niż złoty linker, ale ma Tanimoto >= NEAR_MISS (0,7)
  auto_train_sim          średnie Tanimoto x 100 wyniku zachłannego do najbliższego linkera z train (100 = kopia biblioteki)
  baseline_nn_sim*, baseline_freq_sim*, *_near_miss   te same miary podobieństwa dla baseline'ów
  pot_n, pot_exact_auto/true/wrong, pot_sim_auto/true/wrong, pot_sensitive   czy token [POTENCY_x] steruje generacją (potency_steering;
                          tylko przykłady testu z pomiarem DC50, tylko gdy dane mają token potencji)
  nov_n, nov_<beam|t07|t10|t13>_{plausible, distinct, novel, queries_novel, novel_share, best_sim, best_novel_sim, gold_hit, any_hit}
                          ile NOWYCH sensownych linkerów daje próbkowanie (3 temperatury) wobec beam search (novelty_yield)
  dist_n, dist_hit_req/auto, dist_hit_pm1_*, dist_mae_*, dist_hit_gold_*, dist_novel_*, dist_queries_novel_*, dist_slope_req, dist_geom_fail
                          czy model spełnia ŻĄDANĄ odległość [DIST_n] i ile nowych linkerów ją spełnia (distance_control; tylko z use_dist_token)
  pred_valid, pred_exact, pred_exact_novel, pred_len_acc, pred_len_within1, pred_type_acc, pred_span_acc, pred_span_within1
  baseline_nn_exact, baseline_nn_top3/5/10, baseline_freq_exact, baseline_freq_top3/5/10
  novel_targets   (% przykładów testu, których złotego linkera nie ma w train)
  ref_len_tv, ref_type_tv     punkt odniesienia dla *_tv: odległość rozkładu linkerów train od rozkładu linkerów testu
"""
import os
import re
from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd
from rdkit import DataStructs

from protac_link.analysis.honest_eval import (HintPredictor, NeighbourBaseline, fingerprint, leakage_stats, max_similarity,
                                              pairs_from_inputs, with_predicted_hints)
from protac_link.common.chem import canon, heavy_atoms, mol_or_none
from protac_link.common.props import linker_props
from protac_link.common.protac_format import DIST_STEP, dist_class, linker_type
from protac_link.training.generation import (build_prompts, check_sample, generate, pair_key, pct, random_subset,
                                             reference_sets)

NEAR_MISS = 0.7         # Tanimoto >= tyle (a linker inny niż złoty) = "prawie trafienie"
KS = (3, 5, 10)         # progi top-k (używane są te nie większe niż liczba propozycji beam search)
NEUTRAL = [(r"\[L_\d+\]", "[L_AUTO]"), (r"\[LINK_[A-Z]+\]", "[LINK_AUTO]"), (r"\[SPAN_\d+\]", "[SPAN_AUTO]"),
           (r"\[E3_[A-Z0-9]+\]", "[E3_ANY]"), (r"\[TGT_[A-Z0-9_]+\]", "[TGT_ANY]"), (r"\[POTENCY_[A-Z]+\]", "[POTENCY_UNK]"),
           (r"\[DIST_\d+\]", "[DIST_AUTO]"), (r"\[ANG_[A-Z0-9]+\]", "[ANG_AUTO]"), (r"\[SHAPE_[A-Z]+\]", "[SHAPE_AUTO]")]


def neutralize(inp):
    """Wejście z WSZYSTKIMI tokenami sterującymi zastąpionymi neutralnymi ([L_AUTO], [LINK_AUTO], [SPAN_AUTO], [E3_ANY], [TGT_ANY])."""
    for pattern, repl in NEUTRAL:
        inp = re.sub(pattern, repl, inp)
    return inp


def novel_target_mask(rows, train_linkers):
    """True dla przykładów, których złoty linker jest poprawny i NIE występuje w train (rows: (input, target))."""
    return np.array([(c := canon(t)) is not None and c not in train_linkers for _, t in rows], dtype=bool)


# ----------------------------------------------------------------------
# Wiarygodność linkera i odległość rozkładów
# ----------------------------------------------------------------------
class Plausibility:
    """
    Kiedy wygenerowany linker jest "sensowny" (zakresy z linkerów TRAIN): poprawny SMILES z dwoma '*', składalny między warhead i E3,
    długość (ciężkie atomy) między percentylami 1 i 99 długości linkerów z train oraz SA nie większe niż percentyl 99 z train.
    To NIE jest dowód, że linker zadziała biologicznie: tylko filtr odrzucający oczywiste śmieci.
    """

    def __init__(self, train_targets):
        lens, sas = [], []
        for c in {canon(t) for t in train_targets} - {None}:
            m = mol_or_none(c)
            lens.append(m.GetNumHeavyAtoms())
            props = linker_props(m)
            if props and props["sa"] is not None:
                sas.append(props["sa"])
        self.len_lo, self.len_hi = (float(x) for x in np.percentile(lens, [1, 99]))
        self.sa_max = float(np.percentile(sas, 99)) if sas else float("inf")

    def ok(self, check):
        """check: wynik generation.check_sample dla wejścia z warheadem i E3."""
        if not (check["valid"] and check["asm"]):
            return False
        sa = check["sa"]
        return self.len_lo <= heavy_atoms(check["canon"]) <= self.len_hi and (sa is None or sa <= self.sa_max)

    def describe(self):
        return f"długość {self.len_lo:.0f}-{self.len_hi:.0f} ciężkich atomów, SA <= {self.sa_max:.2f}"


def tv_distance(a, b):
    """Odległość total variation (w %) między empirycznymi rozkładami dwóch list wartości: 0 = identyczne, 100 = rozłączne."""
    ca, cb = Counter(a), Counter(b)
    na, nb = max(sum(ca.values()), 1), max(sum(cb.values()), 1)
    return 50.0 * sum(abs(ca[k] / na - cb[k] / nb) for k in set(ca) | set(cb))


def _lengths_types(smiles_list):
    """(lista długości, lista typów) poprawnych kanonicznych SMILES-ów; niepoprawne (None) są pomijane."""
    cs = [c for c in smiles_list if c is not None]
    return [heavy_atoms(c) for c in cs], [linker_type(c) for c in cs]


@lru_cache(maxsize=None)
def _fp(smiles):
    return fingerprint(smiles)


def tanimoto(a, b):
    """Tanimoto (odcisk Morgana r=2, kotwice '*' zostają) dwóch SMILES-ów; 0, gdy któryś jest pusty albo niepoprawny."""
    fa, fb = _fp(a), _fp(b)
    return 0.0 if fa is None or fb is None else float(DataStructs.TanimotoSimilarity(fa, fb))


def best_similarity(cands, gold, k=None):
    """Największe Tanimoto do złotego linkera wśród pierwszych k propozycji (0, gdy brak propozycji); None, gdy złoty linker jest niepoprawny."""
    if gold is None:
        return None
    return max([tanimoto(c, gold) for c in cands[:k] if c] or [0.0])


def similarity_metrics(gold, tops, train_linkers, ks, prefix):
    """
    Podobieństwo do złotego linkera w % (Tanimoto x 100), liczone na przykładach ze złotym linkerem poprawnym:
      {prefix}_sim            propozycja nr 1 (zachłanna / pierwsza z beam search)
      {prefix}_sim_top{k}     najlepsza z k pierwszych propozycji (czy w liście jest coś BLISKIEGO wzorcowi, nawet gdy nie identycznego)
      {prefix}_near_miss      % przykładów, w których propozycja nr 1 NIE jest złotym linkerem, ale ma Tanimoto >= NEAR_MISS
    tops: dla każdego przykładu lista propozycji (kanoniczne SMILES albo None; pusta = brak wyniku, liczy się jako 0).
    """
    idx = [i for i, g in enumerate(gold) if g is not None]
    out = {}
    for k in (1, *ks):
        vals = [best_similarity(tops[i], gold[i], k) for i in idx]
        out[f"{prefix}_sim" if k == 1 else f"{prefix}_sim_top{k}"] = 100.0 * float(np.mean(vals)) if vals else float("nan")
    first = [(tops[i][0] if tops[i] else None) for i in idx]
    near = [c is not None and c != gold[i] and tanimoto(c, gold[i]) >= NEAR_MISS for i, c in zip(idx, first)]
    out[f"{prefix}_near_miss"] = 100.0 * float(np.mean(near)) if near else float("nan")
    return out


def candidate_metrics(plaus, rows, keep, greedy_checks, beams, train_linkers, ks=KS):
    """
    Metryki top-k, wiarygodności i rozkładu dla trybu AUTO.
    rows: lista (input z warheadem i E3, złoty linker) całego testu; keep: indeksy przykładów, które miały prompt;
    greedy_checks: check_sample wyników zachłannych (kolejność jak keep); beams: lista list propozycji beam search (jak keep) albo None.
    Przykład bez promptu liczy się jako porażka. Klucze bez prefiksu test_.
    """
    n = len(rows)
    gold = [canon(t) for _, t in rows]
    pair_refs, _ = reference_sets(rows)
    out = {}
    plausible = np.zeros(n)
    for i, c in zip(keep, greedy_checks):
        plausible[i] = float(plaus.ok(c))
    out["auto_plausible"] = 100.0 * plausible.mean()
    g_len, g_type = _lengths_types([c["canon"] for c in greedy_checks if c["valid"]])
    gold_len, gold_type = _lengths_types(gold)
    out["auto_len_tv"] = tv_distance(g_len, gold_len)
    out["auto_type_tv"] = tv_distance(g_type, gold_type)
    # Tanimoto do złotego linkera: lista propozycji = wynik zachłanny albo (gdy jest) lista z beam search; brak promptu = pusta lista
    tops = [[] for _ in range(n)]
    for j, i in enumerate(keep):
        tops[i] = [canon(p) for p in beams[j]] if beams else [greedy_checks[j]["canon"]]
    out.update(similarity_metrics(gold, tops, train_linkers, [k for k in ks if beams and k <= max(len(b) for b in beams)], "auto"))
    valid_out = [c["canon"] for c in greedy_checks if c["valid"] and c["canon"]]
    sim_train = max_similarity(list(train_linkers), valid_out)      # najbliższy linker z train dla każdego wyniku (kopiuje bibliotekę?)
    out["auto_train_sim"] = 100.0 * float(np.nanmean(sim_train)) if len(sim_train) else float("nan")
    if not beams:
        return out
    k_max = max(len(b) for b in beams)
    ks = [k for k in ks if k <= k_max]
    hit = {k: np.zeros(n) for k in ks}
    hit_any = {k: np.zeros(n) for k in ks}
    frac, distinct = np.zeros(n), np.zeros(n)
    for i, plist in zip(keep, beams):
        cands = [canon(p) for p in plist]
        known = pair_refs.get(pair_key(rows[i][0]), set())
        for k in ks:
            top = {c for c in cands[:k] if c is not None}
            hit[k][i] = float(gold[i] is not None and gold[i] in top)
            hit_any[k][i] = float(bool(top & known))
        oks = [c for c, p in zip(cands, plist) if c is not None and plaus.ok(check_sample(rows[i][0], p, train_linkers))]
        frac[i] = len(oks) / max(len(plist), 1)
        distinct[i] = len(set(oks))
    for k in ks:
        out[f"auto_top{k}"] = 100.0 * hit[k].mean()
        out[f"auto_top{k}_any"] = 100.0 * hit_any[k].mean()
    out["auto_beam_plausible"] = 100.0 * frac.mean()
    out["auto_beam_distinct"] = float(distinct.mean())
    return out


# ----------------------------------------------------------------------
# Kontekst liczony raz na przebieg
# ----------------------------------------------------------------------
class HonestContext:
    """Rzeczy liczone raz na cały przebieg finetune.py: baseline'y, klasyfikator podpowiedzi, wiarygodność i przeciek test -> train."""

    def __init__(self, train_df, test_df, pred_hints=True, novelty_ref=None):
        self.train_df, self.test_df, self.pred_hints = train_df, test_df, pred_hints
        self.novelty_ref = novelty_ref          # analysis.novelty_reference.NoveltyReference albo None (wtedy tylko łagodna miara „spoza train")
        self.neighbours = NeighbourBaseline(train_df["input"], train_df["target"])
        self.hint_predictor = HintPredictor(train_df) if pred_hints else None
        self.hint_accuracy = self.hint_predictor.accuracy(test_df) if pred_hints else {}
        self.leakage = leakage_stats(train_df, test_df)
        self.plausibility = Plausibility(train_df["target"])
        tr_len, tr_type = _lengths_types([canon(t) for t in train_df["target"]])
        te_len, te_type = _lengths_types([canon(t) for t in test_df["target"]])
        # odniesienie dla *_tv: tyle różni się rozkład linkerów z train od rozkładu linkerów z testu (nie zejdziesz wiele poniżej)
        self.ref_tv = {"ref_len_tv": tv_distance(tr_len, te_len), "ref_type_tv": tv_distance(tr_type, te_type)}


def baseline_metrics(ctx, rows, beams):
    """Baseline'y BEZ uczenia i BEZ podpowiedzi na tych samych przykładach: najbliższy sąsiad (nn) i najczęstszy linker (freq)."""
    out = {}
    pairs = list(zip(*pairs_from_inputs([i for i, _ in rows])))
    gold = [canon(t) for _, t in rows]
    ks = [k for k in KS if k <= beams]
    for name in ("nn", "freq"):
        tops = [ctx.neighbours.top(w, e, beams) if name == "nn" else ctx.neighbours.top_frequent(beams) for w, e in pairs]
        out[f"baseline_{name}_exact"] = pct(bool(t) and g is not None and t[0] == g for t, g in zip(tops, gold))
        for k in ks:
            out[f"baseline_{name}_top{k}"] = pct(g is not None and g in t[:k] for t, g in zip(tops, gold))
        out.update(similarity_metrics(gold, tops, None, ks, f"baseline_{name}"))      # te same miary podobieństwa dla punktu odniesienia
    return out


POT_LABELS = ("HIGH", "MED", "LOW")
_POT_TOKEN = re.compile(r"\[POTENCY_(HIGH|MED|LOW)\]")


def with_potency(inp, label):
    """Wejście z wszystkimi tokenami neutralnymi, ale z [POTENCY_<label>] (label: HIGH / MED / LOW / UNK); bez tokenu potencji w wejściu nic nie zmienia."""
    return neutralize(inp).replace("[POTENCY_UNK]", f"[POTENCY_{label}]")


def potency_steering(model, tokenizer, rows, add_eos, max_in, **gen_kw):
    """
    Czy token [POTENCY_x] STERUJE generacją? Tylko przykłady testu z pomiarem DC50 (prawdziwy kubełek HIGH / MED / LOW w wejściu), reszta tokenów neutralna,
    generacja zachłanna czterema wejściami: bez potencji (UNK), z PRAWDZIWĄ potencją, z każdą z dwóch INNYCH. Jeśli token niesie informację,
    trafność i podobieństwo do złotego linkera z prawdziwą potencją powinny być wyższe niż z błędną. Klucze (%):
      pot_n                      liczba przykładów z pomiarem
      pot_exact_auto/true/wrong  exact bez potencji / z prawdziwą / ze średnią po błędnych
      pot_sim_auto/true/wrong    to samo dla Tanimoto do złotego linkera (x100)
      pot_sensitive              % przykładów, w których zmiana kubełka zmienia wynik zachłanny (czy model w ogóle reaguje na token)
    Pusty słownik, gdy w teście nie ma tokenu potencji (model/dane bez use_potency_token) albo brak pomiarów.
    """
    lab = [(m.group(1) if (m := _POT_TOKEN.search(i)) else None) for i, _ in rows]
    idx = [i for i, l in enumerate(lab) if l]
    if not idx:
        return {}
    gold = {i: canon(rows[i][1]) for i in idx}
    outs = {}
    for label in ("UNK", *POT_LABELS):
        prompts, keep = build_prompts(tokenizer, [(with_potency(rows[i][0], label), rows[i][1]) for i in idx], add_eos, max_in)
        preds = [p[0] for p in generate(model, tokenizer, prompts, **gen_kw)]
        outs[label] = {idx[k]: canon(p) for k, p in zip(keep, preds)}       # przykład bez promptu = brak wyniku (porażka)

    def exact(label, i):
        return float(gold[i] is not None and outs[label].get(i) == gold[i])

    def sim(label, i):
        o = outs[label].get(i)
        return tanimoto(o, gold[i]) if o and gold[i] else 0.0

    out = {"pot_n": float(len(idx))}
    for name, f in (("exact", exact), ("sim", sim)):
        scale = 100.0
        out[f"pot_{name}_auto"] = scale * float(np.mean([f("UNK", i) for i in idx]))
        out[f"pot_{name}_true"] = scale * float(np.mean([f(lab[i], i) for i in idx]))
        out[f"pot_{name}_wrong"] = scale * float(np.mean([np.mean([f(l, i) for l in POT_LABELS if l != lab[i]]) for i in idx]))
    out["pot_sensitive"] = 100.0 * float(np.mean([len({outs[l].get(i) for l in POT_LABELS}) > 1 for i in idx]))
    return out


# ----------------------------------------------------------------------
# Nowe linkery: próbkowanie zamiast beam search (exact na nowych linkerach jest miarą niemal nieosiągalną, więc oceniamy jakość nowych)
# ----------------------------------------------------------------------
NOV_TEMPS = (0.7, 1.0, 1.3)       # temperatury próbkowania (niżej = bliżej beam search, wyżej = bardziej różnorodnie)


def _tkey(t):
    return f"t{int(round(t * 10)):02d}"         # 0.7 -> t07, 1.0 -> t10, 1.3 -> t13


def _pool_summary(inp, preds, plaus, train_linkers, ref=None):
    """
    Pula propozycji dla jednego zapytania: n (ile propozycji), n_pl (ile sensownych), valid (zbiór poprawnych kanonicznych linkerów),
    plausible (RÓŻNE sensowne), novel (RÓŻNE sensowne spoza train). Każdą różną propozycję oceniamy raz (próbki się powtarzają).
    ref (analysis.novelty_reference.NoveltyReference) dodaje ostrzejsze poziomy nowości wśród `novel`: new (też nie ma ich w val, test ani w pretreningu),
    far (new i Tanimoto do najbliższego linkera z train < 0,7), in_pre (nowe względem train, ale znane z pretreningu).
    """
    cnt = Counter(preds)
    valid, plausible, n_pl = set(), set(), 0
    for p, k in cnt.items():
        c = check_sample(inp, p, train_linkers)
        if c["valid"] and c["canon"]:
            valid.add(c["canon"])
        if plaus.ok(c):
            plausible.add(c["canon"])
            n_pl += k
    out = {"n": len(preds), "n_pl": n_pl, "valid": valid, "plausible": plausible, "novel": {c for c in plausible if c not in train_linkers}}
    if ref is not None:
        out["new"] = {c for c in out["novel"] if ref.is_new(c)}
        out["far"] = {c for c in out["new"] if ref.is_far(c)}
        out["in_pre"] = {c for c in out["novel"] if ref.in_pre(c)}
    return out


def _summarize_pools(prefix, pools, gold, known, out):
    """Miary puli propozycji (średnie po zapytaniach); klucze {prefix}_*, patrz novelty_yield."""
    out[f"{prefix}_plausible"] = 100.0 * sum(p["n_pl"] for p in pools) / max(sum(p["n"] for p in pools), 1)
    out[f"{prefix}_distinct"] = float(np.mean([len(p["plausible"]) for p in pools]))
    out[f"{prefix}_novel"] = float(np.mean([len(p["novel"]) for p in pools]))
    out[f"{prefix}_queries_novel"] = 100.0 * float(np.mean([bool(p["novel"]) for p in pools]))
    tot = sum(len(p["plausible"]) for p in pools)
    out[f"{prefix}_novel_share"] = 100.0 * sum(len(p["novel"]) for p in pools) / tot if tot else float("nan")
    if pools and "far" in pools[0]:                      # ostrzejsze poziomy nowości (są tylko z odniesieniem NoveltyReference)
        out[f"{prefix}_new"] = float(np.mean([len(p["new"]) for p in pools]))
        out[f"{prefix}_queries_new"] = 100.0 * float(np.mean([bool(p["new"]) for p in pools]))
        out[f"{prefix}_far"] = float(np.mean([len(p["far"]) for p in pools]))
        out[f"{prefix}_queries_far"] = 100.0 * float(np.mean([bool(p["far"]) for p in pools]))
        out[f"{prefix}_far_share"] = 100.0 * sum(len(p["far"]) for p in pools) / tot if tot else float("nan")
        out[f"{prefix}_in_pre"] = float(np.mean([len(p["in_pre"]) for p in pools]))
    ok = [(p, g) for p, g in zip(pools, gold) if g is not None]
    out[f"{prefix}_best_sim"] = 100.0 * float(np.mean([best_similarity(list(p["plausible"]), g) for p, g in ok])) if ok else float("nan")
    nv = [best_similarity(list(p["novel"]), g) for p, g in ok if p["novel"]]
    out[f"{prefix}_best_novel_sim"] = 100.0 * float(np.mean(nv)) if nv else float("nan")
    out[f"{prefix}_gold_hit"] = 100.0 * float(np.mean([g is not None and g in p["valid"] for p, g in zip(pools, gold)]))
    out[f"{prefix}_any_hit"] = 100.0 * float(np.mean([bool(p["valid"] & k) for p, k in zip(pools, known)]))


def novelty_yield(model, tokenizer, rows, add_eos, max_in, train_linkers, plaus, n_prompts=300, n_samples=50, temps=NOV_TEMPS,
                  beams=10, seed=0, ref=None, **gen_kw):
    """
    Ile NOWYCH (spoza train) i SENSOWNYCH linkerów da się dostać bez podpowiedzi (tryb AUTO): próbkowanie n_samples propozycji (top-p) w kilku
    temperaturach oraz beam search (punkt odniesienia) na tych samych zapytaniach. exact na nowych linkerach jest tu miarą niemal nieosiągalną
    (jedna para warhead+E3 ma wiele poprawnych linkerów), więc oceniamy jakość i ilość nowych propozycji. Klucze (bez prefiksu test_), dla
    p = t07 / t10 / t13 (temperatury) i beam (beam search top-`beams`):
      nov_n                        liczba zapytań
      nov_<p>_plausible            % propozycji sensownych (poprawne, składalne, długość i SA jak w train)
      nov_<p>_distinct             średnio ile RÓŻNYCH sensownych linkerów na zapytanie
      nov_<p>_novel                średnio ile RÓŻNYCH sensownych linkerów SPOZA TRAIN na zapytanie (główna miara)
      nov_<p>_queries_novel        % zapytań z co najmniej jednym nowym sensownym linkerem
      nov_<p>_novel_share          % różnych sensownych linkerów, które są nowe
      nov_<p>_best_sim             Tanimoto x 100 najlepszego sensownego linkera do złotego (średnia po zapytaniach)
      nov_<p>_best_novel_sim       to samo tylko wśród NOWYCH sensownych (zapytania z co najmniej jednym)
      nov_<p>_gold_hit / _any_hit  % zapytań, w których pula zawiera złoty linker / KTÓRYKOLWIEK znany linker dla tej pary (pokrycie)
    Z odniesieniem `ref` (analysis.novelty_reference.NoveltyReference) dochodzą ostrzejsze poziomy nowości (patrz moduł; „nowy" = spoza train jest łagodny):
      nov_<p>_new / _queries_new   średnio ile RÓŻNYCH sensownych linkerów na zapytanie nie ma w train, val, test ani w pretreningu / % zapytań z takim
      nov_<p>_far / _queries_far   z nich ile ma Tanimoto < 0,7 do najbliższego linkera z train (nie jest drobnym wariantem znanego) / % zapytań z takim
      nov_<p>_far_share            % różnych sensownych linkerów, które są „daleko"
      nov_<p>_in_pre               średnio ile „nowych" (spoza train) linkerów na zapytanie model zna z pretreningu
    """
    sel = random_subset(len(rows), n_prompts, seed)
    sub = [rows[i] for i in sel]
    prompts, keep = build_prompts(tokenizer, [(neutralize(i), t) for i, t in sub], add_eos, max_in)
    if not prompts:
        return {}
    kept = [sub[j] for j in keep]
    nin = [neutralize(i) for i, _ in kept]
    gold = [canon(t) for _, t in kept]
    pair_refs, _ = reference_sets(rows)
    known = [pair_refs.get(pair_key(i), set()) for i, _ in kept]
    out = {"nov_n": float(len(kept))}
    beam_preds = generate(model, tokenizer, prompts, num_beams=beams, num_return=beams, **gen_kw)
    _summarize_pools("nov_beam", [_pool_summary(i, p, plaus, train_linkers, ref) for i, p in zip(nin, beam_preds)], gold, known, out)
    for t in temps:
        kw = {**gen_kw, "temperature": float(t), "batch_size": min(int(gen_kw.get("batch_size", 128)), 32)}
        preds = generate(model, tokenizer, prompts, sample=True, num_return=n_samples, **kw)
        _summarize_pools(f"nov_{_tkey(t)}", [_pool_summary(i, p, plaus, train_linkers, ref) for i, p in zip(nin, preds)], gold, known, out)
    return out


# ----------------------------------------------------------------------
# Spełnianie zadanej odległości [DIST_n]: czy model składa linker o ŻĄDANEJ geometrii (zamiast trafiać w linker z bazy)
# ----------------------------------------------------------------------
_DIST_TOKEN = re.compile(r"\[DIST_(\d+)\]")
DIST_REQ_OFFSETS = (-4, 0, 4)     # żądane przedziały względem prawdziwego (złotego) przedziału odległości, w Å
DIST_REQ_RANGE = (4, 18)          # zakres żądań (poza nim w danych jest mało linkerów)


def with_dist(inp, d):
    """Wejście ze wszystkimi tokenami neutralnymi, ale z [DIST_d] (d = początek przedziału w Å); bez tokenu w wejściu nic nie zmienia."""
    return neutralize(inp).replace("[DIST_AUTO]", f"[DIST_{d}]")


def _geometry_dist(linkers, cache_path, procs):
    """Mediana odległości końców (Å) dla listy linkerów: z pliku podręcznego (tylko odczyt), brakujące liczone w pamięci. Brak = NaN."""
    from protac_link.data.linker_geometry import compute_geometry     # import tu: moduł używa sygnałów (Linux) i nie jest potrzebny bez tej oceny
    linkers = list(dict.fromkeys(linkers))
    known = {}
    if cache_path and os.path.exists(cache_path):
        known = pd.read_csv(cache_path, index_col="linker", usecols=["linker", "dist_med"])["dist_med"].to_dict()
    missing = [s for s in linkers if s not in known]
    if missing:
        known.update(compute_geometry(missing, procs)["dist_med"].to_dict())
    return {s: known.get(s, float("nan")) for s in linkers}


def distance_control(model, tokenizer, rows, add_eos, max_in, train_linkers, plaus, n_prompts=300, n_samples=10, procs=1,
                     cache_path=None, seed=0, **gen_kw):
    """
    Czy model spełnia ŻĄDANĄ odległość między końcami linkera (token [DIST_n])? Tylko przykłady testu, których wejście ma token odległości (model i dane
    z use_dist_token). Dla każdego zapytania: 3 żądania (prawdziwy przedział złotego linkera oraz +-4 Å, w zakresie DIST_REQ_RANGE) i kontrola BEZ żądania
    ([DIST_AUTO]); próbkujemy n_samples linkerów, bierzemy RÓŻNE sensowne, liczymy ich odległość z konformerów samego linkera (tak jak tokeny w danych)
    i sprawdzamy, czy mieści się w żądanym przedziale. Kontrola bez żądania jest oceniana względem TYCH SAMYCH żądań: pokazuje, ile spełnień
    wychodzi przypadkiem. Klucze (bez prefiksu test_), średnie po parach (zapytanie, żądanie):
      dist_n                    liczba zapytań;  dist_jobs  liczba par (zapytanie, żądanie)
      dist_hit_req / _auto      % linkerów w żądanym przedziale (z żądaniem / bez)
      dist_hit_pm1_req / _auto  % linkerów w żądanym przedziale albo sąsiednim (+-2 Å)
      dist_mae_req / _auto      średni błąd |odległość - środek żądanego przedziału| w Å
      dist_hit_gold_req / _auto to samo dla żądania = prawdziwy przedział złotego linkera
      dist_novel_req / _auto    średnio ile RÓŻNYCH sensownych linkerów SPOZA TRAIN w żądanym przedziale na parę (główna miara)
      dist_queries_novel_req / _auto  % par z co najmniej jednym takim linkerem
      dist_slope_req            średnie nachylenie WEWNĄTRZ zapytania: o ile Å zmienia się średnia uzyskana odległość, gdy żądanie rośnie o 1 Å
                                (1 = pełne sterowanie, 0 = model ignoruje token; bez żądania wynosi 0 z konstrukcji, bo pula jest ta sama)
      dist_geom_fail            % linkerów, dla których nie udały się konformery (pominięte)
    """
    idx_all = [i for i, (inp, _) in enumerate(rows) if _DIST_TOKEN.search(inp)]
    if not idx_all:
        return {}
    sel = [idx_all[j] for j in random_subset(len(idx_all), n_prompts, seed)]
    lo, hi = DIST_REQ_RANGE
    gold_bin = {i: min(max(int(_DIST_TOKEN.search(rows[i][0]).group(1)), lo), hi) for i in sel}
    jobs = []                                   # (indeks zapytania, żądanie albo None = kontrola bez żądania)
    for i in sel:
        jobs += [(i, min(max(gold_bin[i] + o, lo), hi)) for o in DIST_REQ_OFFSETS]
        jobs.append((i, None))
    jobs = list(dict.fromkeys(jobs))
    texts = [(neutralize(rows[i][0]) if r is None else with_dist(rows[i][0], r), rows[i][1]) for i, r in jobs]
    prompts, keep = build_prompts(tokenizer, texts, add_eos, max_in)
    if not prompts:
        return {}
    kw = {**gen_kw, "batch_size": min(int(gen_kw.get("batch_size", 128)), 64)}
    preds = generate(model, tokenizer, prompts, sample=True, num_return=n_samples, **kw)
    pools = {jobs[k]: _pool_summary(neutralize(rows[jobs[k][0]][0]), p, plaus, train_linkers) for k, p in zip(keep, preds)}
    dist = _geometry_dist({c for p in pools.values() for c in p["plausible"]}, cache_path, procs)
    all_lk = [c for c in dist]
    out = {"dist_n": float(len(sel)), "dist_geom_fail": 100.0 * float(np.mean([np.isnan(dist[c]) for c in all_lk])) if all_lk else float("nan")}

    def eval_pool(pool, r):
        """(% w przedziale, % w przedziale lub sąsiednim, błąd Å, liczba nowych w przedziale, uzyskana średnia odległość) dla puli i żądania r."""
        ds = [(c, dist[c]) for c in pool["plausible"] if not np.isnan(dist[c])]
        if not ds:
            return None
        bins = [int(dist_class(d)) for _, d in ds]
        hit = [b == r for b in bins]
        return (100.0 * np.mean(hit), 100.0 * np.mean([abs(b - r) <= DIST_STEP for b in bins]),
                float(np.mean([abs(d - (r + DIST_STEP / 2)) for _, d in ds])),
                float(sum(h and c not in train_linkers for h, (c, _) in zip(hit, ds))), float(np.mean([d for _, d in ds])))

    res = {"req": [], "auto": [], "gold_req": [], "gold_auto": []}
    per_query = {}                              # zapytanie -> [(żądanie, średnia uzyskana odległość)] do nachylenia wewnątrz zapytania
    for (i, r), pool in pools.items():
        if r is None:
            continue
        auto_pool = pools.get((i, None))
        for name, p in (("req", pool), ("auto", auto_pool)):
            if p is None:
                continue
            e = eval_pool(p, r)
            # para bez żadnego sensownego linkera z geometrią: 0 trafień, 0 nowych (błąd odległości pomijamy)
            res[name].append(e if e else (0.0, 0.0, float("nan"), 0.0, float("nan")))
            if r == gold_bin[i]:
                res["gold_" + name].append(res[name][-1])
            if e and name == "req":
                per_query.setdefault(i, []).append((r, e[4]))
    slopes = [np.polyfit(*zip(*v), 1)[0] for v in per_query.values() if len({r for r, _ in v}) >= 2]
    out["dist_slope_req"] = float(np.mean(slopes)) if slopes else float("nan")
    out["dist_jobs"] = float(len(res["req"]))
    for name in ("req", "auto"):
        a = res[name]
        out[f"dist_hit_{name}"] = float(np.mean([x[0] for x in a])) if a else float("nan")
        out[f"dist_hit_pm1_{name}"] = float(np.mean([x[1] for x in a])) if a else float("nan")
        out[f"dist_mae_{name}"] = float(np.nanmean([x[2] for x in a])) if a else float("nan")
        g = res["gold_" + name]
        out[f"dist_hit_gold_{name}"] = float(np.mean([x[0] for x in g])) if g else float("nan")
        out[f"dist_novel_{name}"] = float(np.mean([x[3] for x in a])) if a else float("nan")
        out[f"dist_queries_novel_{name}"] = 100.0 * float(np.mean([x[3] > 0 for x in a])) if a else float("nan")
    return out


def evaluate_honest(model, tokenizer, rows, add_eos, max_in, train_linkers, ctx, beams=10, novelty=None, distance=None, **gen_kw):
    """rows: lista (input, target) z ORYGINALNYMI tokenami testu. Zwraca słownik metryk AUTO / PRED / baseline'ów w % (patrz docstring modułu).
    beams: liczba propozycji beam search w trybie AUTO (top-k dla k = 3, 5, 10 nie większych niż beams).
    novelty / distance: słowniki argumentów novelty_yield / distance_control (None = pomiń tę ocenę)."""
    novel = novel_target_mask(rows, train_linkers)
    gold = [canon(t) for _, t in rows]
    out = {"novel_targets": 100.0 * float(novel.mean()), **ctx.ref_tv}

    def run_mode(mode_rows, prefix):
        prompts, keep = build_prompts(tokenizer, mode_rows, add_eos, max_in)
        preds = [p[0] for p in generate(model, tokenizer, prompts, **gen_kw)]
        valid, exact, allok = (np.zeros(len(rows)) for _ in range(3))
        checks, novel_pred = [], []
        for i, p in zip(keep, preds):
            c = check_sample(rows[i][0], p, train_linkers)      # tokeny wejścia nie są tu sprawdzane (tryb bez wymagań)
            checks.append(c)
            valid[i] = c["valid"]
            exact[i] = float(c["canon"] is not None and c["canon"] == gold[i])
            allok[i] = float(c["valid"] and c["asm"])
            if c["valid"]:
                novel_pred.append(c["novel"])
        out[f"{prefix}_valid"] = 100.0 * valid.mean()
        out[f"{prefix}_exact"] = 100.0 * exact.mean()
        out[f"{prefix}_exact_novel"] = 100.0 * float(exact[novel].mean()) if novel.any() else float("nan")
        if prefix == "auto":
            out["auto_all_ok"] = 100.0 * allok.mean()
            out["auto_novel"] = 100.0 * float(np.mean(novel_pred or [0.0]))
            plist = generate(model, tokenizer, prompts, num_beams=beams, num_return=beams, **gen_kw) if beams > 1 else None
            out.update(candidate_metrics(ctx.plausibility, rows, keep, checks, plist, train_linkers))

    run_mode([(neutralize(i), t) for i, t in rows], "auto")
    out.update(potency_steering(model, tokenizer, rows, add_eos, max_in, **gen_kw))
    if novelty:
        out.update(novelty_yield(model, tokenizer, rows, add_eos, max_in, train_linkers, ctx.plausibility, ref=ctx.novelty_ref, **novelty, **gen_kw))
    if distance:
        out.update(distance_control(model, tokenizer, rows, add_eos, max_in, train_linkers, ctx.plausibility, **distance, **gen_kw))
    if ctx.pred_hints:
        ph = ctx.hint_predictor.predict([i for i, _ in rows])
        run_mode([(with_predicted_hints(i, L, T, S), t) for (i, t), L, T, S
                  in zip(rows, ph["linker_len"], ph["linker_type"], ph["linker_span"])], "pred")
        out.update(ctx.hint_accuracy)
    out.update(baseline_metrics(ctx, rows, beams))
    return out
