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
  pred_valid, pred_exact, pred_exact_novel, pred_len_acc, pred_len_within1, pred_type_acc, pred_span_acc, pred_span_within1
  baseline_nn_exact, baseline_nn_top3/5/10, baseline_freq_exact, baseline_freq_top3/5/10
  novel_targets   (% przykładów testu, których złotego linkera nie ma w train)
  ref_len_tv, ref_type_tv     punkt odniesienia dla *_tv: odległość rozkładu linkerów train od rozkładu linkerów testu
"""
import re
from collections import Counter

import numpy as np

from protac_link.analysis.honest_eval import (HintPredictor, NeighbourBaseline, leakage_stats, pairs_from_inputs,
                                              with_predicted_hints)
from protac_link.common.chem import canon, heavy_atoms, mol_or_none
from protac_link.common.props import linker_props
from protac_link.common.protac_format import linker_type
from protac_link.training.generation import build_prompts, check_sample, generate, pair_key, pct, reference_sets

KS = (3, 5, 10)         # progi top-k (używane są te nie większe niż liczba propozycji beam search)
NEUTRAL = [(r"\[L_\d+\]", "[L_AUTO]"), (r"\[LINK_[A-Z]+\]", "[LINK_AUTO]"), (r"\[SPAN_\d+\]", "[SPAN_AUTO]"),
           (r"\[E3_[A-Z0-9]+\]", "[E3_ANY]"), (r"\[TGT_[A-Z0-9_]+\]", "[TGT_ANY]")]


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

    def __init__(self, train_df, test_df, pred_hints=True):
        self.train_df, self.test_df, self.pred_hints = train_df, test_df, pred_hints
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
    return out


def evaluate_honest(model, tokenizer, rows, add_eos, max_in, train_linkers, ctx, beams=10, **gen_kw):
    """rows: lista (input, target) z ORYGINALNYMI tokenami testu. Zwraca słownik metryk AUTO / PRED / baseline'ów w % (patrz docstring modułu).
    beams: liczba propozycji beam search w trybie AUTO (top-k dla k = 3, 5, 10 nie większych niż beams)."""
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
    if ctx.pred_hints:
        ph = ctx.hint_predictor.predict([i for i, _ in rows])
        run_mode([(with_predicted_hints(i, L, T, S), t) for (i, t), L, T, S
                  in zip(rows, ph["linker_len"], ph["linker_type"], ph["linker_span"])], "pred")
        out.update(ctx.hint_accuracy)
    out.update(baseline_metrics(ctx, rows, beams))
    return out
