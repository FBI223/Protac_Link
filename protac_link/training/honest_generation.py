"""
Uczciwa ocena generacji dla finetune.py (a funkcje pomocnicze używa też analysis/ablation.py).

Trzy tryby oceny (patrz analysis/honest_eval.py):
  AUTO    wszystkie tokeny sterujące neutralne ([L_AUTO] [LINK_AUTO] [SPAN_AUTO] [E3_ANY] [TGT_ANY])  <- GŁÓWNY wynik
  PRED    podpowiedzi PRZEWIDZIANE z warheadu i E3 (las losowy uczony tylko na train)
  ORACLE  podpowiedzi ze złotego linkera (to liczy generation.evaluate_generation; górna granica)
oraz punkty odniesienia bez podpowiedzi (najbliższy sąsiad, najczęstszy linker) liczone na tych samych przykładach testu
i exact na linkerach NOWYCH (spoza train).

Zwracane klucze (bez prefiksu test_; finetune.py dopisuje go):
  auto_valid, auto_exact, auto_all_ok, auto_top5, auto_exact_novel, auto_novel
  pred_valid, pred_exact, pred_exact_novel, pred_len_acc, pred_len_within1, pred_type_acc, pred_span_acc, pred_span_within1
  baseline_nn_exact, baseline_nn_top5, baseline_freq_exact, baseline_freq_top5
  novel_targets   (% przykładów testu, których złotego linkera nie ma w train)
"""
import re

import numpy as np

from protac_link.analysis.honest_eval import (HintPredictor, NeighbourBaseline, leakage_stats, pairs_from_inputs,
                                              with_predicted_hints)
from protac_link.common.chem import canon
from protac_link.training.generation import build_prompts, check_sample, generate, pct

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


class HonestContext:
    """Rzeczy liczone raz na cały przebieg finetune.py: baseline'y, klasyfikator podpowiedzi i przeciek test -> train."""

    def __init__(self, train_df, test_df, pred_hints=True):
        self.train_df, self.test_df, self.pred_hints = train_df, test_df, pred_hints
        self.neighbours = NeighbourBaseline(train_df["input"], train_df["target"])
        self.hint_predictor = HintPredictor(train_df) if pred_hints else None
        self.hint_accuracy = self.hint_predictor.accuracy(test_df) if pred_hints else {}
        self.leakage = leakage_stats(train_df, test_df)


def baseline_metrics(ctx, rows, topk):
    """Baseline'y BEZ uczenia i BEZ podpowiedzi na tych samych przykładach: najbliższy sąsiad (nn) i najczęstszy linker (freq)."""
    out = {}
    pairs = [(w, e) for w, e in zip(*pairs_from_inputs([i for i, _ in rows]))]
    gold = [canon(t) for _, t in rows]
    for name in ("nn", "freq"):
        tops = [ctx.neighbours.top(w, e, topk) if name == "nn" else ctx.neighbours.top_frequent(topk) for w, e in pairs]
        out[f"baseline_{name}_exact"] = pct(bool(t) and g is not None and t[0] == g for t, g in zip(tops, gold))
        out[f"baseline_{name}_top5"] = pct(g is not None and g in t for t, g in zip(tops, gold))
    return out


def evaluate_honest(model, tokenizer, rows, add_eos, max_in, train_linkers, ctx, topk=5, **gen_kw):
    """rows: lista (input, target) z ORYGINALNYMI tokenami testu. Zwraca słownik metryk AUTO / PRED / baseline'ów w % (patrz docstring modułu)."""
    novel = novel_target_mask(rows, train_linkers)
    gold = [canon(t) for _, t in rows]
    out = {"novel_targets": 100.0 * float(novel.mean())}

    def run_mode(mode_rows, prefix, beams):
        prompts, keep = build_prompts(tokenizer, mode_rows, add_eos, max_in)
        preds = [p[0] for p in generate(model, tokenizer, prompts, **gen_kw)]
        valid = np.zeros(len(rows))
        exact = np.zeros(len(rows))
        allok = np.zeros(len(rows))
        novel_pred = []
        for i, p in zip(keep, preds):
            c = check_sample(rows[i][0], p, train_linkers)      # tokeny wejścia nie są tu sprawdzane (tryb bez wymagań)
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
            if beams > 1:
                top = np.zeros(len(rows))
                for i, plist in zip(keep, generate(model, tokenizer, prompts, num_beams=beams, num_return=beams, **gen_kw)):
                    top[i] = float(gold[i] is not None and gold[i] in {canon(q) for q in plist})
                out["auto_top5"] = 100.0 * top.mean()

    run_mode([(neutralize(i), t) for i, t in rows], "auto", topk)
    if ctx.pred_hints:
        ph = ctx.hint_predictor.predict([i for i, _ in rows])
        run_mode([(with_predicted_hints(i, L, T, S), t) for (i, t), L, T, S
                  in zip(rows, ph["linker_len"], ph["linker_type"], ph["linker_span"])], "pred", 1)
        out.update(ctx.hint_accuracy)
    out.update(baseline_metrics(ctx, rows, topk))
    return out
