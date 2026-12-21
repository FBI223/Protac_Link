"""
Fine-tuning pretrenowanego modelu (BART) na bazach PROTAC. Uruchamiasz przyciskiem Run w PyCharm albo
`python -m protac_link.training.finetune` (z korzenia projektu). Sterowanie uruchomieniem jest w sekcji USTAWIENIA poniżej;
parametry uczenia (LR, epoki, batch, patience), modele, tokenizery i ścieżki bierze z config.yaml (training.finetune).

Wejście:  pretrained_models/<model>_<tokenizer>_pretrained   (z pretrain.py)
          DATASETS/finetune_dataset_1d_{train,val,test}.csv   (z prepare_finetune_data.py)
          tokenizer_<tokenizer>                               (ten sam, który był użyty w pretreningu!)
Wyjście:  finetuned_models[_<split>]/<model>_<tokenizer>_ft_lr<LR>/   (najlepszy model wg eval_loss na walidacji + tokenizer)
          finetuned_models[_<split>]/results/*.json                   (metryki każdego przebiegu)
          finetuned_models[_<split>]/summary.md / summary.csv         (tabela podsumowująca)
Dla splitu innego niż 'pair' wyniki trafiają do osobnego katalogu (np. finetuned_models_target) i niczego nie nadpisują.

Format wejścia modelu: [L_n] [LINK_x] [SPAN_n] [E3_x] [TGT_x] warhead* <SEP> E3*  ->  linker (dwa punkty przyłączenia '*').
Augmentacja (training.finetune.augment_smiles): w każdej epoce warhead i E3 mają losową notację SMILES (target kanoniczny).

Trening: najlepsza epoka wybierana po eval_loss na walidacji, zatrzymanie po `patience` epokach bez poprawy (config.yaml).
Wynik główny na teście to tryb AUTO (model dostaje tylko warhead i E3, wszystkie tokeny sterujące neutralne) oraz PRED (podpowiedzi
przewidziane z warheadu i E3), razem z baseline'ami bez uczenia (najbliższy sąsiad, najczęstszy linker) i exact na linkerach spoza train
(training/honest_generation.py, analysis/honest_eval.py; wyłączasz przez HONEST_EVAL). Tryb z podpowiedziami ze złotego linkera (ORACLE)
zostaje w raporcie jako górna granica, nie jako wynik generatora.
Ocena po treningu (walidacja i test): generacja zachłanna (ważność, dokładne odtworzenie, zgodność długości i typu,
rozpiętość [SPAN_n], nowość linkera względem train, możliwość podstawienia między warhead i E3, jakość chemiczna: SA, PAINS,
udział wiązań rotowalnych, donory wodoru), beam search (top-k) oraz próbkowanie wielu
linkerów na zapytanie (różnorodność i nowość - to jest właściwa jakość generatora; patrz generation.py).
Test jest liczony po wyborze modelu na walidacji; nie służy do strojenia. Przebiegi z gotowym wynikiem są pomijane.
"""
import glob
import json
import math
import os
import time

import pandas as pd
import torch
from datasets import load_dataset
from transformers import EarlyStoppingCallback, set_seed

from protac_link.common.chem import canon
from protac_link.common.config import abspath, finetune_paths, load_config
from protac_link.analysis.honest_eval import leakage_lines
from protac_link.analysis.novelty_reference import FAR_SIM, NoveltyReference
from protac_link.training.generation import evaluate_generation, random_subset
from protac_link.training.honest_generation import HonestContext, evaluate_honest
from protac_link.training.models import MODEL_CLASSES
from protac_link.training.train_utils import (LengthBucketTrainer, batch_plan, check_position_limits, df_to_md,
                                              build_train_dataset, free_memory, get_lengths, length_limits, load_pretrained,
                                              load_tokenizer, make_collator, make_preprocess, make_training_args, md_table, tokenize_dataset)

# ----------------------------------------------------------------------
# USTAWIENIA (edytuj tutaj; reszta parametrów w config.yaml)
# ----------------------------------------------------------------------
MODE = "train"                 # "train" = trenuj i oceń; "report" = tylko odbuduj tabelę z zapisanych wyników
ONLY = []                      # filtr przebiegów (podciągi nazw), np. ["bart"] albo ["bart_bpe_ft_lr1e-05"]; [] = wszystkie
RECOMPUTE = True              # True = policz od nowa także przebiegi z gotowym wynikiem

VAL_GEN_SAMPLES = 1000         # ile przykładów walidacji do oceny generacji (None = wszystkie)
TEST_GEN_SAMPLES = None        # ile przykładów testu do oceny generacji (None = wszystkie)
TOPK_BEAMS = 5                 # beam search: top-k odtworzenia (tylko na teście; 1 = pomiń)
HONEST_EVAL = True             # uczciwa ocena na teście: AUTO (bez podpowiedzi, wynik główny), PRED, baseline'y, exact na nowych linkerach
PRED_HINTS = False             # tryb PRED (podpowiedzi przewidziane z warheadu i E3, las losowy): domyślnie WYŁĄCZONY, bo wyszedł gorzej niż AUTO (2,3% wobec 3,7%)
AUTO_BEAMS = 10                # propozycji beam search w trybie AUTO: top-3/5/10, wiarygodność i różnorodność propozycji (1 = pomiń; wolniejsze przy większej wartości)
SAMPLE_PROMPTS = 200           # ile zapytań z testu do próbkowania wielu linkerów (0 = pomiń)
SAMPLES_PER_PROMPT = 10        # ile linkerów próbkować na jedno zapytanie
GEN_KW = dict(batch_size=128, max_new=64, temperature=1.0, top_p=0.95)   # max_new: linker <= 30 atomów, p99 targetu to 8 tokenów
# Nowe linkery zamiast odtwarzania (honest_generation.novelty_yield): próbkowanie n propozycji w kilku temperaturach i beam search na tych samych zapytaniach
NOVELTY_PROMPTS = 300          # ile zapytań z testu (0 = pomiń tę ocenę)
NOVELTY_SAMPLES = 50           # propozycji na zapytanie w próbkowaniu
NOVELTY_TEMPS = (0.7, 1.0, 1.3)
NOVELTY_STRICT = True          # ostrzejsze poziomy nowości (analysis/novelty_reference.py): ściśle nowy (nie ma w train/val/test/pretreningu) i daleko (Tanimoto do train < 0,7);
                               # pierwsze użycie jednorazowo buduje listę linkerów z pretreningu (2-3 min); False = tylko łagodne „spoza train"
# Spełnianie żądanej odległości [DIST_n] (honest_generation.distance_control; tylko gdy dane mają token odległości, use_dist_token)
DIST_PROMPTS = 300             # ile zapytań z testu (0 = pomiń); każde daje 3 żądania + kontrolę bez żądania
DIST_SAMPLES = 10              # propozycji na żądanie
GEOM_PROCS = 16                # procesy liczące konformery wygenerowanych linkerów
SAVE_MODEL = True              # zapis najlepszego modelu do finetuned_models/<przebieg>/
NUM_PROC = 8                   # procesy tokenizacji (zbiory są małe)
NUM_WORKERS = 4                # procesy dataloadera

# ----------------------------------------------------------------------
# Konfiguracja (bez efektów ubocznych - importuje to też analysis/ablation.py)
# ----------------------------------------------------------------------
CFG = load_config()
TRAIN_CFG = CFG["training"]
PT = TRAIN_CFG["pretraining"]
FT = TRAIN_CFG["finetune"]                                     # parametry uczenia: wyłącznie z config.yaml (training.finetune)
FT_BATCH = int(FT["batch_size"])
PER_DEVICE_BATCH = int(FT["per_device_batch_size"])
FT_LRS = [float(x) for x in FT["learning_rates"]]
EPOCHS = int(FT["epochs"])
PATIENCE = int(FT["patience"])
WARMUP_RATIO = float(FT["warmup_ratio"])
FT_WD = float(FT["weight_decay"])
AUGMENT = bool(FT.get("augment_smiles", True))
# Harmonogram LR zależy od reguły stopu. Przy STOP_RULE = "fixed" (dokładnie max_epochs epok) cosine opada do zera w ostatniej epoce.
# Przy early stoppingu liczba epok nie jest znana z góry, więc cosine rozpisany na max_epochs nie zdążyłby opaść; tu stały LR po rozgrzewce.
LR_SCHEDULER = "cosine"                            # reguła "fixed"
LR_SCHEDULER_EARLY_STOP = "constant_with_warmup"   # reguła "val_loss" (early stopping)
EVAL_BS = PT.get("eval_batch_size", 256)
LENGTH_BUCKETING = PT.get("length_bucketing", True)
SEED = PT.get("seed", 42)
PRETRAINED_DIR = abspath(TRAIN_CFG.get("pretrained_dir", "pretrained_models"))
DATA = finetune_paths(CFG)                                      # pliki train/val/test i nazwa splitu
OUT_DIR = abspath(TRAIN_CFG.get("finetuned_dir", "finetuned_models")) + DATA.suffix
RESULTS_DIR = os.path.join(OUT_DIR, "results")


def check_split_matches_config():
    config_split = CFG["data"].get("finetune_split", {}).get("strategy", "pair")
    if config_split != DATA.split:
        raise SystemExit(f"W config.yaml jest finetune_split.strategy = '{config_split}', ale pliki z danymi mają split "
                         f"'{DATA.split}'. Uruchom prepare_finetune_data.py (albo przywróć strategię w config.yaml).")
    print(f"[split] dane: '{DATA.split}' | wyniki fine-tuningu: {OUT_DIR}")


# ----------------------------------------------------------------------
# Trening z early stoppingiem (używa też analysis/ablation.py)
# ----------------------------------------------------------------------
def fit(model, tokenizer, train_ds, val_ds, *, lr, max_epochs, ckpt_dir, seed=SEED, patience=PATIENCE,
        per_device_batch=PER_DEVICE_BATCH, run_name="", stop_rule="val_loss", **extra_args):
    """
    Trenuje model. Zwraca (trainer, słownik z czasem i epokami).
    stop_rule:
      "val_loss" - do `max_epochs` z early stoppingiem; po treningu wczytywany jest model z epoki o najniższym eval_loss,
      "fixed"    - dokładnie `max_epochs` epok, bez early stoppingu i bez wyboru epoki; zostaje OSTATNI model.
                   Przydatne w ablacji: wybór epoki po val loss mógłby faworyzować jeden z porównywanych wariantów.
    """
    if stop_rule not in ("val_loss", "fixed"):
        raise ValueError(f"stop_rule musi być 'val_loss' albo 'fixed', jest: {stop_rule!r}")
    fixed = stop_rule == "fixed"
    pdb, accum, eff_bs = batch_plan(FT_BATCH, per_device_batch)
    steps_per_epoch = math.ceil(len(train_ds) / eff_bs)
    print(f"[{run_name}] batch: {pdb} na kartę x akumulacja {accum} = efektywny {eff_bs} | "
          f"{steps_per_epoch} kroków/epokę, maks. {max_epochs} epok")
    args = make_training_args(
        ckpt_dir, lr=lr, scheduler=LR_SCHEDULER if fixed else LR_SCHEDULER_EARLY_STOP, warmup_steps=max(1, int(WARMUP_RATIO * steps_per_epoch * max_epochs)),
        per_device_batch=pdb, accum=accum, eval_batch=EVAL_BS, weight_decay=FT_WD, epochs=max_epochs,
        workers=NUM_WORKERS, seed=seed, eval_strategy="epoch", save_strategy="no" if fixed else "epoch", save_total_limit=1,
        load_best_model_at_end=not fixed, metric_for_best_model="eval_loss", greater_is_better=False,
        logging_steps=max(10, steps_per_epoch // 4), **extra_args)
    trainer = LengthBucketTrainer(
        train_lengths=get_lengths(train_ds) if LENGTH_BUCKETING else None,
        model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
        processing_class=tokenizer, data_collator=make_collator(tokenizer, model),
        callbacks=None if fixed else [EarlyStoppingCallback(early_stopping_patience=patience)])
    t0 = time.time()
    trainer.train()
    info = {"train_min": round((time.time() - t0) / 60, 2)}
    evals = [h for h in trainer.state.log_history if "eval_loss" in h]     # liczone przed końcową ewaluacją
    best = trainer.state.best_metric
    info["epochs_run"] = len(evals)
    info["stop_rule"] = stop_rule
    info["best_epoch"] = len(evals) if fixed else next((round(h.get("epoch", 0)) for h in evals if best is not None and abs(h["eval_loss"] - best) < 1e-9), None)
    info["val_eval_loss"] = float(trainer.evaluate()["eval_loss"])
    return trainer, info


# ----------------------------------------------------------------------
# Raport
# ----------------------------------------------------------------------
def build_report():
    files = sorted(glob.glob(os.path.join(RESULTS_DIR, "*.json")))
    if not files:
        print("Brak wyników do podsumowania.")
        return
    df = pd.DataFrame([json.load(open(f)) for f in files])
    df = df.sort_values("val_eval_loss").reset_index(drop=True)   # wybór po walidacji, nie po teście
    os.makedirs(OUT_DIR, exist_ok=True)
    df.to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)
    main_cols = ["run", "lr", "best_epoch", "train_min", "val_eval_loss", "test_auto_exact", "test_auto_top5", "test_auto_exact_novel",
                 "test_auto_valid", "test_auto_all_ok", "test_pred_exact", "test_pred_exact_novel"]
    cols = ["run", "test_valid", "test_exact", "test_exact_novel", "test_exact_any", "test_exact_ceiling", "test_top5",
            "test_top5_any", "test_len_ok", "test_type_ok", "test_span_ok",
            "test_all_ok", "test_sample_all_ok", "test_sample_unique", "test_sample_novel", "test_sample_distinct_ok"]
    quality = ["run", "test_sa_mean", "test_ref_sa_mean", "test_rot_ratio_mean", "test_ref_rot_ratio_mean", "test_hbd_mean",
               "test_ref_hbd_mean", "test_pains", "test_ref_pains"]
    best = df.iloc[0]
    text = ["# Fine-tuning - podsumowanie", "",
            "Sortowanie po val_eval_loss (wybór modelu po walidacji; test tylko do raportu).", ""]
    if "test_auto_exact" in df.columns:
        text += ["## 1. Wynik główny: AUTO (bez podpowiedzi)" + (" i PRED (podpowiedzi przewidziane z warheadu i E3)" if "test_pred_exact" in df.columns else ""), "",
                 "*auto_exact* / *auto_top5*: trafienie w linker z bazy, gdy model dostaje tylko warhead i E3 (wszystkie tokeny sterujące neutralne). "
                 "*_exact_novel*: to samo tylko na przykładach, których linkera nie ma w train (czyli prawdziwa generacja, a nie wybór z biblioteki). "
                 "*pred_*: tokeny [L_n] [LINK_x] [SPAN_n] przewidziane klasyfikatorem uczonym na train.", "",
                 df_to_md(df[[c for c in main_cols if c in df.columns]]), ""]
        def tops(prefix):    # "top-1 x%, top-3 y% ..." dla kolumn, które istnieją w wynikach
            parts = [(f"top-1 {best[f'test_{prefix}_exact']:.1f}%" if f"test_{prefix}_exact" in best else None)]
            parts += [f"top-{k} {best[f'test_{prefix}_top{k}']:.1f}%" for k in (3, 5, 10) if f"test_{prefix}_top{k}" in best]
            return ", ".join(p for p in parts if p)
        base = [f"nn: {tops('baseline_nn')}", f"najczęstszy linker: {tops('baseline_freq')}"]
        text += ["Punkty odniesienia bez uczenia i bez podpowiedzi (te same przykłady testu; model musi je pobić): " + " | ".join(base), ""]
        topk_cols = ["run", "test_auto_exact", "test_auto_top3", "test_auto_top5", "test_auto_top10", "test_auto_top3_any", "test_auto_top5_any",
                     "test_auto_top10_any", "test_baseline_nn_top5", "test_baseline_nn_top10"]
        plaus_cols = ["run", "test_auto_plausible", "test_auto_beam_plausible", "test_auto_beam_distinct", "test_auto_len_tv",
                      "test_ref_len_tv", "test_auto_type_tv", "test_ref_type_tv", "test_auto_novel"]
        if "test_auto_top5_any" in df.columns:
            text += ["### 1a. Top-k (beam search, bez podpowiedzi)", "",
                     "*top-k*: złoty linker jest wśród k propozycji. *top-k_any*: któraś z k propozycji to KTÓRYKOLWIEK znany linker dla tej pary warhead+E3 "
                     "(ten sam warhead i E3 mają w danych często kilka linkerów, więc samo `top-k` jest surowe). Ostatnie dwie kolumny to baseline `nn`.", "",
                     df_to_md(df[[c for c in topk_cols if c in df.columns]]), "",
                     "### 1b. Czy wygenerowany linker jest sensowny i ma rozkład jak w bazie (bez podpowiedzi)", "",
                     "*plausible*: poprawny SMILES z dwoma `*`, składalny między warhead i E3, długość i SA w zakresie linkerów z train (percentyle 1-99 / <= 99). "
                     "*beam_plausible*: średni % sensownych propozycji beam search; *beam_distinct*: średnio ile RÓŻNYCH sensownych propozycji na zapytanie. "
                     "*len_tv* i *type_tv*: odległość rozkładu długości / typu wygenerowanych linkerów od rozkładu linkerów testu (% total variation, 0 = identyczne); "
                     "*ref_len_tv* i *ref_type_tv* to odniesienie: tyle różni się rozkład linkerów train od linkerów testu, więc niżej niż to nie trzeba schodzić. "
                     "To filtr na oczywiste śmieci, a nie dowód działania biologicznego.", "",
                     df_to_md(df[[c for c in plaus_cols if c in df.columns]]), ""]
        sim_cols = ["run", "test_auto_sim", "test_auto_sim_top3", "test_auto_sim_top10", "test_auto_near_miss", "test_auto_train_sim",
                    "test_baseline_nn_sim", "test_baseline_nn_sim_top10", "test_baseline_nn_near_miss"]
        if "test_auto_sim" in df.columns:
            text += ["### 1c. Podobieństwo do złotego linkera (Tanimoto x 100, bez podpowiedzi)", "",
                     "Exact liczy tylko identyczny linker; Tanimoto (odcisk Morgana r=2, kotwice `*` zostają) daje częściowy kredyt. "
                     "*sim*: propozycja nr 1; *sim_top3/10*: najlepsza z k propozycji (czy lista zawiera coś bliskiego wzorcowi). "
                     "*near_miss*: % przykładów, w których propozycja nr 1 NIE jest złotym linkerem, ale ma Tanimoto >= 0,7. "
                     "*train_sim*: średnie Tanimoto wyniku do najbliższego linkera z train (blisko 100 = model kopiuje bibliotekę, nie generuje nowych). "
                     "Kolumny *baseline_nn* to ta sama miara dla najbliższego sąsiada bez uczenia.", "",
                     df_to_md(df[[c for c in sim_cols if c in df.columns]]), ""]
        pot_cols = ["run", "test_pot_n", "test_pot_exact_auto", "test_pot_exact_true", "test_pot_exact_wrong", "test_pot_sim_auto",
                    "test_pot_sim_true", "test_pot_sim_wrong", "test_pot_sensitive"]
        if "test_pot_exact_true" in df.columns:
            text += ["### 1d. Czy token potencji [POTENCY_x] steruje generacją", "",
                     "Tylko przykłady testu z pomiarem DC50 (*pot_n*; kubełek HIGH / MED / LOW z prawdziwego DC50), pozostałe tokeny neutralne, generacja zachłanna. "
                     "*auto*: bez potencji ([POTENCY_UNK]); *true*: z prawdziwą potencją; *wrong*: średnia z dwóch INNYCH kubełków. *exact* w %, *sim* = Tanimoto do złotego linkera x 100. "
                     "Jeśli token niesie informację, *true* powinno być wyższe niż *wrong* (i niż *auto*). *sensitive*: % przykładów, w których zmiana kubełka zmienia linker "
                     "(czy model w ogóle reaguje na token). Próba jest mała (kilkaset przykładów, jedno ziarno), więc różnice rzędu 1-2 pp to szum; "
                     "to test sterowalności, a nie dowód, że linker da silniejszy degrader.", "",
                     df_to_md(df[[c for c in pot_cols if c in df.columns]]), ""]
        if "test_nov_beam_novel" in df.columns:
            names = [("beam search (10)", "beam")] + [(f"próbkowanie T={t}", f"t{int(round(t * 10)):02d}") for t in NOVELTY_TEMPS]
            f = lambda k, p, d=1: (f"{best[f'test_nov_{p}_{k}']:.{d}f}" if f"test_nov_{p}_{k}" in best and pd.notna(best[f"test_nov_{p}_{k}"]) else "-")
            nov_rows = [[n, f("plausible", p), f("distinct", p), f("novel", p, 2), f("queries_novel", p), f("novel_share", p), f("best_sim", p),
                         f("best_novel_sim", p), f("gold_hit", p), f("any_hit", p)] for n, p in names]
            text += ["### 1e. Nowe linkery: próbkowanie zamiast beam search (bez podpowiedzi)", "",
                     f"Exact na linkerach spoza train jest miarą niemal nieosiągalną (jedna para warhead+E3 ma wiele poprawnych linkerów), więc oceniamy, ile NOWYCH "
                     f"(spoza train) i SENSOWNYCH linkerów model daje: {int(best['test_nov_n'])} zapytań z testu, bez żadnych wskazówek, {NOVELTY_SAMPLES} próbek na zapytanie "
                     f"(top-p {GEN_KW['top_p']}) w kilku temperaturach wobec beam search na tych samych zapytaniach. *sensowne %*: poprawne, składalne, długość i SA jak w train. "
                     "*różne*: ile różnych sensownych linkerów na zapytanie; *nowe*: ile z nich spoza train (główna miara); *zapytań z nowym*: % zapytań z co najmniej jednym nowym "
                     "sensownym linkerem; *udział nowych*: % różnych sensownych linkerów, które są nowe; *Tanimoto*: najlepszy sensowny linker do złotego (x100), *Tanimoto nowy*: "
                     "to samo tylko wśród nowych; *złoty w puli* i *znany w puli*: % zapytań, w których pula zawiera złoty linker / którykolwiek znany linker dla pary. "
                     "Wyższa temperatura daje więcej nowych linkerów kosztem sensowności; sensowność to tylko filtr na oczywiste śmieci, nie dowód działania biologicznego.", "",
                     md_table(["tryb", "sensowne %", "różne", "nowe", "zapytań z nowym %", "udział nowych %", "Tanimoto", "Tanimoto nowy", "złoty w puli %", "znany w puli %"],
                              nov_rows), ""]
            if "test_nov_beam_far" in df.columns:
                strict_rows = [[n, f("novel", p, 2), f("in_pre", p, 2), f("new", p, 2), f("queries_new", p), f("far", p, 2), f("queries_far", p), f("far_share", p)]
                               for n, p in names]
                text += ["#### Ostrzejsza miara nowości", "",
                         "„Nowy” w tabeli wyżej znaczy tylko: nie ma go w train, a to miara łagodna: nowy bywa trywialnym wariantem znanego linkera (np. o kilka grup CH2 dłuższym), "
                         "a część „nowych” model zna z pretreningu. Dlatego liczymy dwa dalsze poziomy (`analysis/novelty_reference.py`): **ściśle nowy** = nie ma go w train, val, test ani w pretreningu "
                         f"(ChEMBL), **daleko** = ściśle nowy i Tanimoto (Morgan r=2) do najbliższego linkera z train < {FAR_SIM}. Odcisk Morgana nie odróżnia długości łańcuchów alkilowych, "
                         "więc „daleko” jest miarą ostrożną (zaniża różnicę dla homologów). *nowe*: spoza train (jak wyżej); *znane z pretreningu*: ile z nich model zna z pretreningu; "
                         "*ściśle nowe* i *daleko*: średnio różnych sensownych linkerów na zapytanie; *% zapytań*: z co najmniej jednym takim; *udział daleko*: % różnych sensownych linkerów, "
                         "które są „daleko”.", "",
                         md_table(["tryb", "nowe (spoza train)", "w tym znane z pretreningu", "ściśle nowe", "zapytań ze ściśle nowym %", "daleko", "zapytań z daleko %", "udział daleko %"],
                                  strict_rows), ""]
        if "test_dist_hit_req" in df.columns:
            g = lambda k, d=1: (f"{best[f'test_dist_{k}']:.{d}f}" if f"test_dist_{k}" in best and pd.notna(best[f"test_dist_{k}"]) else "-")
            dist_rows = [["trafienie w żądany przedział (±0 Å) %", g("hit_req"), g("hit_auto")],
                         ["trafienie w żądany lub sąsiedni przedział (±2 Å) %", g("hit_pm1_req"), g("hit_pm1_auto")],
                         ["błąd względem środka przedziału (Å)", g("mae_req", 2), g("mae_auto", 2)],
                         ["trafienie, gdy żądanie = prawdziwy przedział złotego linkera %", g("hit_gold_req"), g("hit_gold_auto")],
                         ["nowe sensowne linkery w żądanym przedziale na żądanie", g("novel_req", 2), g("novel_auto", 2)],
                         ["żądań z co najmniej jednym takim nowym linkerem %", g("queries_novel_req"), g("queries_novel_auto")],
                         ["nachylenie w zapytaniu: zmiana uzyskanej odległości (Å) na 1 Å żądania (1 = pełne sterowanie, 0 = brak)", g("slope_req", 2), "0 (z konstrukcji)"]]
            text += ["### 1f. Czy model spełnia ŻĄDANĄ odległość między końcami linkera ([DIST_n])", "",
                     f"Zamiast trafiania w linker z bazy sprawdzamy sterowalność: dla {int(best['test_dist_n'])} zapytań z testu żądamy odległości (prawdziwy przedział złotego linkera oraz "
                     f"±4 Å, {int(best['test_dist_jobs'])} żądań), próbkujemy {DIST_SAMPLES} linkerów na żądanie, liczymy odległość końców wygenerowanych sensownych linkerów z konformerów "
                     "samego linkera (tak samo jak tokeny w danych) i sprawdzamy, czy mieści się w żądanym przedziale (szerokość 2 Å). Kolumna *bez żądania* to te same żądania "
                     "oceniane na próbkach z `[DIST_AUTO]`: pokazuje, ile spełnień wychodzi przypadkiem. Jeśli token działa, kolumna *z żądaniem* jest wyraźnie lepsza, a nachylenie "
                     "bliskie 1 (przy 0 model ignoruje token). Wiersz o nowych linkerach pokazuje, ile NOWYCH linkerów spełnia zadaną geometrię (te nie muszą być w bazie). "
                     f"Linkerów bez konformerów (pominięte): {g('geom_fail')}%. Geometria to konformery samego linkera, nie kompleksu trójskładnikowego, a przedziały są względne "
                     "(kwartyle linkerów z baz); to test sterowalności, nie dowód biologiczny. Jedno ziarno, kilkaset zapytań: różnice rzędu 1-2 pp to szum.", "",
                     md_table(["miara", "z żądaniem", "bez żądania ([DIST_AUTO])"], dist_rows), ""]
        if "test_pred_len_within1" in df.columns:
            text += [f"Klasyfikator podpowiedzi (test): długość ±1 {best['test_pred_len_within1']:.0f}%, typ {best['test_pred_type_acc']:.0f}%, "
                     f"rozpiętość ±1 {best['test_pred_span_within1']:.0f}%.", ""]
        if "leak_warhead_podobny_0.7" in df.columns:
            text += [f"Przeciek test -> train: identyczny warhead {best['leak_warhead_identyczny']:.0%}, podobny warhead (Tanimoto >= 0.7) "
                     f"{best['leak_warhead_podobny_0.7']:.0%}, linker spoza train {best['leak_linker_nowy']:.0%}.", ""]
        text += ["## 2. ORACLE: podpowiedzi ze złotego linkera (górna granica, NIE wynik generatora)", ""]
    text += [df_to_md(df[[c for c in cols if c in df.columns]]), "",
            "Jakość chemiczna wygenerowanych linkerów (test, generacja zachłanna; *ref_* = te same wskaźniki dla linkerów z bazy):", "",
            df_to_md(df[[c for c in quality if c in df.columns]]), "",
            f"- Najlepszy wg walidacji: **{best['run']}** (val_eval_loss {best['val_eval_loss']:.3f})", "",
            "Uwagi: *_exact to dokładne odtworzenie linkera z bazy (łatwa metryka, bo splity mają przecieki); to samo wejście "
            "(warhead + E3) bywa w danych z kilkoma różnymi linkerami, więc exact ma sufit `test_exact_ceiling` poniżej 100%, a *_any "
            "liczy trafienie w którykolwiek znany linker dla tej pary (top5_any analogicznie dla beam search); span_ok to zgodność z [SPAN_n] "
            "(liczba wiązań między punktami przyłączenia), a sa/rot_ratio/hbd/pains to jakość chemiczna (SA: niżej = łatwiejsza synteza; "
            "pains: ułamek linkerów z motywem PAINS; porównuj z kolumnami ref_); "
            "sample_* mierzą próbkowanie wielu linkerów na zapytanie, a sample_all_ok to linker poprawny, zgodny z "
            "[L_n], [LINK_x] i [SPAN_n] oraz możliwy do podstawienia między warhead i E3."]
    with open(os.path.join(OUT_DIR, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(text))
    print("\n".join(text))
    print(f"\nZapisano: {OUT_DIR}/summary.csv oraz summary.md")


# ----------------------------------------------------------------------
# Jeden przebieg
# ----------------------------------------------------------------------
def run_finetune(run, lr, run_name, raw, rows, train_linkers, cache, honest=None):
    model_type, tok_type = run["type"], run["tokenizer"]
    set_seed(SEED)
    max_in, max_tgt = length_limits(PT, run)

    key = (model_type, tok_type, max_in, max_tgt)
    if cache.get("key") != key:  # tokenizacja nie zależy od LR: liczymy raz na model
        tokenizer = load_tokenizer(tok_type)
        add_eos, process_fn = make_preprocess(tokenizer, max_in, max_tgt)
        tag = f"{model_type}_{tok_type}"
        cache.clear()
        cache.update(key=key, tokenizer=tokenizer, add_eos=add_eos,
                     train_ds=build_train_dataset(raw["train"], tokenizer, max_in, max_tgt, NUM_PROC, f"train {tag}", AUGMENT, SEED),
                     val_ds=tokenize_dataset(raw["val"], process_fn, NUM_PROC, f"val {tag}"))
    tokenizer, add_eos = cache["tokenizer"], cache["add_eos"]

    model = trainer = None
    try:
        # tokeny dopisane na końcu słownika (geometria linkera) dostają nowe embeddingi; inna różnica słowników = błąd (patrz load_pretrained)
        model = load_pretrained(MODEL_CLASSES[model_type], os.path.join(PRETRAINED_DIR, f"{model_type}_{tok_type}_pretrained"), tokenizer)
        check_position_limits(model, model_type, max_in, max_tgt)

        trainer, info = fit(model, tokenizer, cache["train_ds"], cache["val_ds"], lr=lr, run_name=run_name,
                            max_epochs=EPOCHS,
                            ckpt_dir=os.path.join(OUT_DIR, "tmp", run_name),
                            per_device_batch=PER_DEVICE_BATCH)
        result = {"run": run_name, "model": model_type, "tokenizer": tok_type, "lr": lr, **info}

        # Ocena generacji: walidacja (zachłannie) i test (zachłannie + beam + próbkowanie)
        # losowe (ze stałym ziarnem), a nie pierwsze N wierszy: pliki val i test są ułożone wg baz, więc początek to jedna baza
        val_rows = [rows["val"][i] for i in random_subset(len(rows["val"]), VAL_GEN_SAMPLES, SEED)]
        test_rows = [rows["test"][i] for i in random_subset(len(rows["test"]), TEST_GEN_SAMPLES, SEED)]
        gm = evaluate_generation(model, tokenizer, val_rows, add_eos, max_in, train_linkers, **GEN_KW)
        result.update({f"val_{k}": v for k, v in gm.items()})
        gm = evaluate_generation(model, tokenizer, test_rows, add_eos, max_in, train_linkers, topk=TOPK_BEAMS,
                                 n_sample_prompts=SAMPLE_PROMPTS, samples_per_prompt=SAMPLES_PER_PROMPT, **GEN_KW)
        result.update({f"test_{k}": v for k, v in gm.items()})   # to jest tryb ORACLE (podpowiedzi ze złotego linkera): górna granica
        if honest is not None:                                   # tryb AUTO (wynik główny), PRED i baseline'y bez podpowiedzi
            novelty = dict(n_prompts=NOVELTY_PROMPTS, n_samples=NOVELTY_SAMPLES, temps=NOVELTY_TEMPS, seed=SEED) if NOVELTY_PROMPTS else None
            distance = dict(n_prompts=DIST_PROMPTS, n_samples=DIST_SAMPLES, procs=GEOM_PROCS, seed=SEED,
                            cache_path=abspath(CFG["data"].get("linker_geometry", {}).get("cache", "DATASETS/linker_geometry.csv"))) if DIST_PROMPTS else None
            hm = evaluate_honest(model, tokenizer, test_rows, add_eos, max_in, train_linkers, honest, beams=AUTO_BEAMS,
                                 novelty=novelty, distance=distance, **GEN_KW)
            result.update({f"test_{k}": v for k, v in hm.items()})
            result.update({f"leak_{k}": v for k, v in honest.leakage.items()})

        if SAVE_MODEL:
            final_dir = os.path.join(OUT_DIR, run_name)
            trainer.save_model(final_dir)
            tokenizer.save_pretrained(final_dir)
            print(f"[{run_name}] model zapisano w: {final_dir}")
        with open(os.path.join(RESULTS_DIR, f"{run_name}.json"), "w") as f:
            json.dump(result, f, indent=2)
        print(json.dumps(result, indent=2))
    finally:
        del trainer, model
        free_memory()


# ----------------------------------------------------------------------
def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    if MODE == "report":
        build_report()
        return
    check_split_matches_config()
    for p in (DATA.train, DATA.val, DATA.test):
        if not os.path.exists(p):
            raise SystemExit(f"Brak pliku {p}: najpierw uruchom prepare_finetune_data.py.")

    raw = {name: load_dataset("csv", data_files=path, split="train")
           for name, path in (("train", DATA.train), ("val", DATA.val), ("test", DATA.test))}
    rows = {k: list(zip(v["input"], v["target"])) for k, v in raw.items() if k != "train"}
    train_linkers = {canon(t) for t in raw["train"]["target"]} - {None}
    print(f"Fine-tuning: train={len(raw['train']):,}, val={len(raw['val']):,}, test={len(raw['test']):,} | "
          f"unikalnych linkerów w train: {len(train_linkers):,}")

    honest = None
    if HONEST_EVAL:
        nov_ref = NoveltyReference.from_config(CFG) if (NOVELTY_STRICT and NOVELTY_PROMPTS) else None
        honest = HonestContext(pd.read_csv(DATA.train), pd.read_csv(DATA.test), PRED_HINTS, nov_ref)
        if nov_ref is not None:
            print("Odniesienie nowości: " + ", ".join(f"{k}={v}" for k, v in nov_ref.describe().items()))
        print("\n".join(leakage_lines(honest.leakage, "test")))
        if PRED_HINTS:
            print("Klasyfikator podpowiedzi (test): " + ", ".join(f"{k}={v:.1f}" for k, v in honest.hint_accuracy.items()))

    cache, failed = {}, []
    for run in TRAIN_CFG["models"]:
        base = f"{run['type']}_{run['tokenizer']}"
        for lr in FT_LRS:
            run_name = f"{base}_ft_lr{lr:g}"
            if ONLY and not any(o in run_name for o in ONLY):
                continue
            if os.path.exists(os.path.join(RESULTS_DIR, f"{run_name}.json")) and not RECOMPUTE:
                print(f"[{run_name}] już policzony - pomijam")
                continue
            if not os.path.isdir(os.path.join(PRETRAINED_DIR, f"{base}_pretrained")):
                print(f"[{run_name}] brak pretrenowanego modelu w {PRETRAINED_DIR} - pomijam (najpierw pretrain.py)")
                continue
            print(f"\n{'=' * 60}\nFine-tuning: {run_name}\n{'=' * 60}")
            try:
                run_finetune(run, lr, run_name, raw, rows, train_linkers, cache, honest)
            except torch.cuda.OutOfMemoryError:
                print(f"[{run_name}] BRAK PAMIĘCI GPU - zmniejsz training.finetune.per_device_batch_size w config.yaml. Idę dalej.")
                failed.append(run_name)
    if failed:
        print("\nPrzebiegi bez wyniku (OOM):", ", ".join(failed))
    build_report()


if __name__ == "__main__":
    main()
