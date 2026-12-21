"""
Ablacja fine-tuningu: ile daje pretraining, tokeny sterujące i dropout tokenów. Uruchamiasz przyciskiem Run w PyCharm albo
`python -m protac_link.analysis.ablation` (z korzenia projektu); ustawienia w sekcji USTAWIENIA poniżej. Korzysta z
training/finetune.py (trening), training/generation.py (ocena), config.yaml, tokenizer_bpe i modeli z pretrained_models/.

Trzy tryby oceny (od najuczciwszego; szczegóły i uzasadnienie w analysis/honest_eval.py):
  AUTO    BEZ wskazówek (test_auto_*: wszystkie tokeny neutralne)                           <- GŁÓWNY wynik raportu
  PRED    podpowiedzi PRZEWIDZIANE z warheadu i E3 (test_pred_*), klasyfikator uczony tylko na train
  ORACLE  podpowiedzi ze ZŁOTEGO linkera ([L_n] [LINK_x] [SPAN_n]; test_exact, all_ok...) = górna granica, a nie wynik generatora
Dodatkowo: top-5 z beam search w trybie AUTO, exact na linkerach NOWYCH (spoza train: jedyna miara, czy model coś generuje, a nie
wybiera z biblioteki), baseline'y bez podpowiedzi (baseline_nn = linker z najbardziej podobnej pary z train, baseline_freq_auto =
najczęstszy linker) i przeciek test -> train liczony także po podobieństwie warheadów.

Warianty (słownik VARIANTS; aktywne wybierasz w ACTIVE):
  pretrained        baza odniesienia: start z pretrenowanego modelu, wszystkie tokeny sterujące
  scratch           ten sam model BEZ pretreningu (losowe wagi); własny LR i więcej epok, żeby porównanie było uczciwe
  baseline_freq     BEZ uczenia, ale Z podpowiedziami: najczęstszy linker z train o zadanej długości, typie i rozpiętości (oracle)
  baseline_freq_auto BEZ uczenia i BEZ podpowiedzi: najczęstszy linker z train
  baseline_nn       BEZ uczenia i BEZ podpowiedzi: linker z najbardziej podobnej pary warhead+E3 z train (baseline do pobicia)
  plus_dist / plus_angle / plus_shape / plus_geom   (KONCEPCJE, 1 ziarno) dopisują tokeny geometrii linkera z konformerów samego linkera:
                    [DIST_n] (odległość końców), [ANG_x] (kąt wyjść), [SHAPE_x] (ROD / MID / COMPACT); dane z prepare_finetune_data (kolumny *_class)
  no_dist / no_angle / no_shape / no_geom   (KONCEPCJE, 1 ziarno) odwrotność: usuwają te tokeny z danych, które je mają (use_*_token w config.yaml);
                    bez tokenów w danych są tożsame z `pretrained`
  no_len_type       bez [L_n] i [LINK_x]            -> ile daje kontrola długości i typu linkera
  no_span           bez [SPAN_n] (zostaje [L_n])    -> ile daje token rozpiętości (liczba wiązań między punktami przyłączenia)
  no_potency        bez [POTENCY_x] (kubełek DC50)  -> czy token potencji coś zmienia w wyniku AUTO (ma sens tylko przy data.finetune_conditioning.use_potency_token)
  no_cond           bez żadnych tokenów sterujących -> model "czysty"
  no_dropout        w train tokeny zawsze jawne (bez [L_AUTO], [LINK_AUTO], [SPAN_AUTO], [E3_ANY], [TGT_ANY]) -> ile daje dropout tokenów
  augment           z losową notacją SMILES warheadu i E3 w treningu (augment_smiles; domyślnie wyłączona) -> porównanie z bazą bez augmentacji
  pretrained_25pct / scratch_25pct / ..._10pct   krzywa uczenia: ile danych fine-tuningu wystarcza z pretreningiem i bez

Ważne: poprawność względem warunków (zgodność z [L_n], [LINK_x] i [SPAN_n]) liczymy ZAWSZE względem PIERWOTNEGO wejścia testu, także
dla wariantów, w których modelowi tokenów nie podano. Dzięki temu widać, ile kontroli dają tokeny (bez nich zgodność jest
przypadkowa).

Reguła zatrzymania treningu (STOP_RULE): "val_loss" = early stopping i wybór epoki po najniższym val loss (jak w finetune.py);
"fixed" = dokładnie MAX_EPOCHS epok, bez early stoppingu, bierzemy ostatni model. Wybór epoki po val loss może faworyzować
wariant, który szybciej osiąga minimum val loss, choć niekoniecznie generuje lepsze linkery; "fixed" to sprawdza. RUN_TAG
dopisuje etykietę do katalogu wyników (np. ablation_runs_target_v2), więc nowe przebiegi nie mieszają się ze starymi.

Statystyki na końcu (ablation_runs[_<split>][_<RUN_TAG>]/summary.md i summary.csv): średnia i odchylenie z ziaren (SEEDS), różnica
względem bazy z 95% przedziałem ufności i p-wartością (sparowany bootstrap po przykładach testowych), krzywa uczenia,
automatyczne wnioski i lista ograniczeń. Przebiegi z gotowym wynikiem są pomijane (można przerwać i wznowić).

Czego ten skrypt NIE sprawdza (wymaga ponownego pretreningu lub danych): warianty pretreningu (bez [LINK_x], mniej danych),
tokenizer, rozmiar modelu. Inny split (linker/target) ustawiasz w config.yaml (finetune_split.strategy) i uruchamiasz
prepare_finetune_data.py.
"""
import glob
import json
import os
import re
from collections import Counter

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import set_seed

from protac_link.analysis.honest_eval import (HintPredictor, NeighbourBaseline, leakage_lines, leakage_stats, pairs_from_inputs,
                                              with_predicted_hints)
from protac_link.analysis.stats import mean_sd, paired_bootstrap
from protac_link.common.chem import canon, heavy_atoms
from protac_link.common.config import abspath
from protac_link.common.protac_format import ANG_TOKENS, DIST_TOKENS, SHAPE_TOKENS, SPAN_MAX, linker_span, linker_type
from protac_link.training import finetune as ft
from protac_link.training.generation import (COND_TOKEN, assemble_ok, build_prompts, check_sample, generate, pair_key, parse_input,
                                              parse_span, quality_means, random_subset, reference_sets)
from protac_link.training.honest_generation import Plausibility, candidate_metrics, neutralize, novel_target_mask   # wspólne z finetune.py
from protac_link.training.models import MODEL_CLASSES, get_model
from protac_link.training.train_utils import (build_train_dataset, check_position_limits, free_memory, length_limits,
                                              load_pretrained, load_tokenizer, make_preprocess, md_table, tokenize_dataset)

# ----------------------------------------------------------------------
# Parametry uczenia z config.yaml (wspólne z finetune.py)
# ----------------------------------------------------------------------
SCRATCH_LR = ft.FT["scratch_learning_rate"]      # LR bez pretreningu (losowe wagi zwykle wymagają wyższego)
MAX_EPOCHS = ft.EPOCHS                           # maks. epok; przy STOP_RULE = "fixed" dokładna liczba epok KAŻDEGO wariantu
SCRATCH_MAX_EPOCHS = int(1.5 * MAX_EPOCHS)       # maks. epok bez pretreningu przy STOP_RULE = "val_loss" (early stopping i tak zatrzyma wcześniej)
PATIENCE = ft.PATIENCE                           # epoki bez poprawy eval_loss, po których trening się kończy (tylko STOP_RULE = "val_loss")

# ----------------------------------------------------------------------
# USTAWIENIA
# ----------------------------------------------------------------------
MODE = "run"                       # "run" = licz brakujące przebiegi i zrób podsumowanie; "report" = tylko podsumowanie
MODELS = ["bart"]                  # które modele z config.yaml (obecnie tylko BART)
#SEEDS = [0, 1, 2]                  # ziarna (więcej = pewniejsze wnioski; min. 2, żeby policzyć odchylenie)
#SEEDS = [0, 1]                  # 2 ziarna: odchylenie standardowe z ziaren, ale dwa razy dłużej
SEEDS = [0]                     # SZYBKO: jedno ziarno. Różnica to jeden przebieg, więc ufaj tylko testowi bootstrapu (zmienność przykładów testu), a nie kilku pp bez przedziału ufności
# Parametry uczenia (LR, epoki, patience) są w config.yaml (training.finetune); LR wariantów z pretreningiem to najlepszy z wyników finetune.py (best_ft_lr).
STOP_RULE = "val_loss"             # "val_loss" = early stopping + epoka z najniższym val loss; "fixed" = MAX_EPOCHS epok, ostatni model
#RUN_TAG = ""                       # etykieta dopisywana do katalogu wyników, np. "v2" -> ablation_runs_target_v2 ("" = bez etykiety)
RUN_TAG = "v5"                     # v5 = jak v4 (patenty, [POTENCY_x], geometria, tryb "same tokeny sterujące"), ale BEZ patentów w train; wyniki w ablation_runs_target_v5
BASELINE = "pretrained"

VARIANTS = {
    "pretrained":       dict(init="pretrained"),
    "scratch":          dict(init="scratch"),
    "baseline_freq":    dict(init="baseline", kind="freq_hints"),     # z podpowiedziami (oracle)
    "baseline_freq_auto": dict(init="baseline", kind="freq_auto"),    # bez podpowiedzi: najczęstszy linker
    "baseline_nn":      dict(init="baseline", kind="nn"),             # bez podpowiedzi: linker najbardziej podobnej pary z train
    "no_len_type":      dict(init="pretrained", strip=["len", "type"]),
    "no_span":          dict(init="pretrained", strip=["span"]),
    # KONCEPCJE (eksploracyjne, "seeds": jedno ziarno): czy nowy token coś daje. Porównanie jest z `pretrained` z TYM SAMYM ziarnem (sparowany bootstrap),
    # a różnice rzędu 1-2 pp przy n testu ~2,6 tys. to szum; obiecujący wynik powtórz na 3 ziarnach (usuń "seeds" z wariantu).
    "no_potency":       dict(init="pretrained", strip=["pot"], seeds=[0]),       # bez [POTENCY_x]: ile daje token potencji (DC50)
    "plus_dist":        dict(init="pretrained", add=["dist"], seeds=[0]),         # + [DIST_n]: odległość końców linkera (konformery linkera)
    "plus_angle":       dict(init="pretrained", add=["ang"], seeds=[0]),          # + [ANG_x]: kąt między kierunkami wyjścia z linkera
    "plus_shape":       dict(init="pretrained", add=["shape"], seeds=[0]),        # + [SHAPE_x]: pałeczka / dysk / kula
    "plus_geom":        dict(init="pretrained", add=["dist", "ang", "shape"], seeds=[0]),   # wszystkie trzy tokeny geometrii
    # odwrotność plus_*: dla danych z już włączonymi use_dist_token / use_angle_token / use_shape_token (config.yaml, po prepare_finetune_data) baza `pretrained` ma
    # te tokeny, a te warianty usuwają je z wejścia: "ile daje token". Przy danych bez tych tokenów są tożsame z `pretrained` (nie licz ich wtedy).
    "no_dist":          dict(init="pretrained", strip=["dist"], seeds=[0]),
    "no_angle":         dict(init="pretrained", strip=["ang"], seeds=[0]),
    "no_shape":         dict(init="pretrained", strip=["shape"], seeds=[0]),
    "no_geom":          dict(init="pretrained", strip=["dist", "ang", "shape"], seeds=[0]),
    "no_cond":          dict(init="pretrained", strip=["len", "type", "span", "e3", "tgt", "pot", "dist", "ang", "shape"]),
    "no_dropout":       dict(init="pretrained", no_dropout=True),
    "augment":          dict(init="pretrained", augment=True),        # augmentacja SMILES jest domyślnie wyłączona (ablacja: brak efektu)
    "pretrained_25pct": dict(init="pretrained", frac=0.25),
    "scratch_25pct":    dict(init="scratch", frac=0.25),
    "pretrained_10pct": dict(init="pretrained", frac=0.10),
    "scratch_10pct":    dict(init="scratch", frac=0.10),
}
# Tokeny [E3_x]/[TGT_x] i augmentacja są domyślnie wyłączone w config.yaml, więc nie ma wariantów "bez nich" (byłyby tożsame z `pretrained`).
# Pytanie odwrotne ("czy ich dodanie coś daje?") wymaga włączenia flag finetune_conditioning / augment_smiles w config.yaml.
#ACTIVE = list(VARIANTS)   # wszystkie warianty (w tym scratch, augment, krzywa uczenia: długo); baseline_* liczą się raz, bez uczenia
# Sprawdzenie nowych tokenów (2 ziarna bazy + 1 ziarno na koncepcję): potencja i geometria linkera. no_dist / no_angle / no_shape / no_geom dopiero, gdy włączysz use_*_token w config.yaml.
# Pełne sprawdzenie "co pomaga, co szkodzi" na danych v4 (patenty, [POTENCY_x], geometria, tryb "same tokeny sterujące"): pretraining, długość i typ, rozpiętość, wszystkie
# tokeny naraz, dropout tokenów, potencja i geometria (dane mają już tokeny geometrii, więc plus_* byłyby tożsame z bazą; zamiast nich no_*). Baza `pretrained` i warianty bez
# "seeds" liczą się na ziarnach z SEEDS (teraz jedno), koncepcje (no_potency, no_dist, ...) zawsze na jednym.
# no_angle i no_shape pominięte (no_geom usuwa wszystkie trzy tokeny geometrii naraz, no_dist samą odległość); dodaj je, jeśli no_geom coś pokaże.
ACTIVE = ["pretrained", "scratch", "baseline_nn", "no_len_type", "no_span", "no_cond", "no_dropout",
          "no_potency", "no_dist", "no_geom"]

TEST_GEN_SAMPLES = None            # ile przykładów testu do oceny (None = wszystkie)
TOPK = 5                           # beam search w trybie AUTO: czy złoty linker jest w top-k
PRED_HINTS = False                 # tryb PRED (podpowiedzi przewidziane z warheadu i E3, las losowy): domyślnie WYŁĄCZONY, bo wyszedł gorzej niż AUTO
SAMPLE_PROMPTS = 100               # ile zapytań do próbkowania wielu linkerów (0 = pomiń)
SAMPLES_PER_PROMPT = 5             # linkerów na zapytanie
BOOTSTRAP = 2000                   # liczba powtórzeń bootstrapu
RECOMPUTE = False                  # True = policz od nowa także przebiegi z gotowym wynikiem
SAVE_MODELS = False                # True = zapisz każdy model (zajmuje miejsce; zwykle niepotrzebne)

# Katalog wyników: ablation_runs + sufiks splitu (dla splitu innego niż pair, np. _target) + etykieta przebiegu (np. _v2).
# Ten sam wzór stosuje analysis/ablation_plots.py, więc ustaw tam taki sam RUN_TAG.
OUT_DIR = abspath("ablation_runs") + ft.DATA.suffix + (f"_{RUN_TAG}" if RUN_TAG else "")
RESULTS_DIR = os.path.join(OUT_DIR, "results")
PER_EX_DIR = os.path.join(OUT_DIR, "per_example")

FAMILY_RE = {"len": r"\[L_[A-Za-z0-9]+\]", "type": r"\[LINK_[A-Za-z]+\]", "span": r"\[SPAN_[A-Za-z0-9]+\]",
             "e3": r"\[E3_[A-Za-z0-9]+\]", "tgt": r"\[TGT_[A-Za-z_]+\]", "pot": r"\[POTENCY_[A-Z]+\]",
             "dist": r"\[DIST_[A-Z0-9]+\]", "ang": r"\[ANG_[A-Z0-9]+\]", "shape": r"\[SHAPE_[A-Z]+\]"}
# warianty "plus_*": rodzina -> (kolumna zbioru z klasą, tablica tokenów); tokeny dopisujemy do wejścia, jeśli danych nie mają ich z prepare_finetune_data
ADD_FAMILIES = {"dist": ("dist_class", DIST_TOKENS), "ang": ("ang_class", ANG_TOKENS), "shape": ("shape_class", SHAPE_TOKENS)}
AUTO_KEYS = ("auto_valid", "auto_exact", "auto_all_ok", "auto_top5")   # ocena na wejściach BEZ wskazówek (wszystkie tokeny neutralne)
PRED_KEYS = ("pred_valid", "pred_exact")                        # ocena z podpowiedziami PRZEWIDZIANYMI z warheadu i E3
# exact liczony tylko na przykładach, których złotego linkera NIE ma w train (poza nimi NaN): miara prawdziwej generacji
NOVEL_KEYS = ("exact_novel", "auto_exact_novel", "pred_exact_novel")
FLAG_KEYS = ("valid", "exact", "exact_any", "all_ok", "len_ok", "type_ok", "span_ok", "asm", "novel") + AUTO_KEYS + PRED_KEYS + NOVEL_KEYS

# ----------------------------------------------------------------------
# Dane wariantu
# ----------------------------------------------------------------------
def strip_families(inp, families):
    for fam in families:
        inp = re.sub(FAMILY_RE[fam], "", inp)
    return " ".join(inp.split())


def undo_dropout(inp, row):
    """Podstaw jawne wartości w miejsce [L_AUTO], [LINK_AUTO], [SPAN_AUTO], [E3_ANY], [TGT_ANY], [POTENCY_UNK] (z kolumn zbioru)."""
    for tok, col, fmt in (("[L_AUTO]", "linker_len", "[L_{}]"), ("[LINK_AUTO]", "linker_type", "[LINK_{}]"),
                          ("[SPAN_AUTO]", "linker_span", "[SPAN_{}]"), ("[E3_ANY]", "e3_class", "[E3_{}]"),
                          ("[TGT_ANY]", "warhead_type", "[TGT_{}]"), ("[POTENCY_UNK]", "potency", "[POTENCY_{}]")):
        if col not in row.index:                              # starszy plik bez kolumny potency: ten token zostaje, jak był
            continue
        val = row[col]
        if isinstance(val, (float, np.floating)) and np.isfinite(val) and float(val).is_integer():
            val = int(val)                                    # kolumna z brakami wczytuje się jako float (np. 6.0)
        if tok in inp and isinstance(val, (str, int, np.integer)) and str(val) not in ("AUTO", "ANY", "UNK", "nan"):
            inp = inp.replace(tok, fmt.format(min(val, SPAN_MAX) if col == "linker_span" else val))
    return inp


def add_tokens(df, families, train, p_drop, seed, no_dropout=False):
    """
    Dopisuje do wejścia tokeny rodzin z `families` (dist / ang / shape) z kolumn zbioru, zaraz po ostatnim tokenie sterującym; rodzina, którą wejście
    już ma (data z włączoną flagą w config.yaml), zostaje bez zmian. Dropout jak w prepare_finetune_data, tylko w train: w przykładzie, w którym
    wszystkie tokeny długości, typu i rozpiętości są neutralne, nowe tokeny też są neutralne (AUTO); w pozostałych każdy token osobno z p_drop.
    val i test dostają prawdziwe wartości (a ocena AUTO neutralizuje je przez honest_generation.neutralize).
    """
    missing = [ADD_FAMILIES[f][0] for f in families if ADD_FAMILIES[f][0] not in df.columns]
    if missing:
        raise SystemExit(f"Warianty plus_* potrzebują kolumn {missing} w danych fine-tuningu: uruchom prepare_finetune_data.py "
                         f"(liczy geometrię linkera, data/linker_geometry.py).")
    rng = np.random.default_rng(seed + 1000)
    cols = {f: df[ADD_FAMILIES[f][0]].tolist() for f in families}
    out = []
    for n, inp in enumerate(df["input"]):
        toks = inp.split(" ")
        k = 0
        while k < len(toks) and COND_TOKEN.match(toks[k]):
            k += 1
        neutral_all = train and not no_dropout and inp.startswith("[L_AUTO] [LINK_AUTO] [SPAN_AUTO]")
        new = []
        for f in families:
            if re.search(FAMILY_RE[f], inp):
                continue
            cls = str(cols[f][n])
            if neutral_all or (train and not no_dropout and rng.random() < p_drop):
                cls = "AUTO"
            new.append(ADD_FAMILIES[f][1][cls])
        out.append(" ".join(toks[:k] + new + toks[k:]))
    return out


def variant_data(vcfg, seed):
    """Zwraca (train_rows, val_rows, test_rows_prompt, test_rows_check) jako listy (input, target)."""
    tr, va, te = (pd.read_csv(p) for p in (ft.DATA.train, ft.DATA.val, ft.DATA.test))
    fams = vcfg.get("strip", [])
    if vcfg.get("no_dropout"):
        missing = [c for c in ("linker_len", "linker_type", "linker_span", "e3_class", "warhead_type") if c not in tr.columns]
        if missing:
            raise SystemExit(f"Wariant no_dropout potrzebuje kolumn {missing} w {ft.DATA.train} (z prepare_finetune_data.py).")
        tr["input"] = [undo_dropout(r["input"], r) for _, r in tr.iterrows()]
    add = vcfg.get("add", [])
    if add:
        p_drop = float(ft.CFG["data"].get("token_dropout", 0.1))
        tr["input"] = add_tokens(tr, add, True, p_drop, seed, vcfg.get("no_dropout", False))
        va["input"] = add_tokens(va, add, False, p_drop, seed)
        te_check = list(zip(te["input"], te["target"]))                 # pierwotne wejście testu: warunki (długość, typ, rozpiętość) liczymy z niego
        te = te.assign(input=add_tokens(te, add, False, p_drop, seed))
    if vcfg.get("frac", 1.0) < 1.0:
        tr = tr.sample(frac=vcfg["frac"], random_state=seed)

    def rows(df):
        return list(zip([strip_families(i, fams) for i in df["input"]], df["target"]))

    if add:
        return rows(tr), rows(va), rows(te), te_check

    return rows(tr), rows(va), rows(te), list(zip(te["input"], te["target"]))


def to_dataset(rows):
    return Dataset.from_dict({"input": [r[0] for r in rows], "target": [r[1] for r in rows]})


def tokenize(rows, process_fn, name):
    return tokenize_dataset(to_dataset(rows), process_fn, ft.NUM_PROC, name)


# ----------------------------------------------------------------------
# Flagi dla każdego przykładu testowego (podstawa testów istotności)
# ----------------------------------------------------------------------
def new_flags(n, novel_mask=None):
    flags = {k: np.full(n, np.nan) for k in FLAG_KEYS}
    for k in ("valid", "exact", "exact_any", "all_ok", "asm"):
        flags[k][:] = 0         # zapytanie bez wyniku (pominięte, niepoprawne) liczy się jako porażka
    if novel_mask is not None:  # miary na nowych linkerach: 0 dla przykładów z nowym linkerem (porażka, gdy pominięty), NaN dla pozostałych
        for k in NOVEL_KEYS:
            flags[k][:] = np.where(novel_mask, 0.0, np.nan)
    return flags


def set_flags(flags, i, check, target, any_refs=()):
    """any_refs: kanoniczne linkery znane dla tej samej pary warhead+E3 (exact_any = trafienie w którykolwiek)."""
    flags["valid"][i] = check["valid"]
    flags["exact"][i] = float(check["canon"] is not None and check["canon"] == canon(target))
    flags["exact_any"][i] = float(check["canon"] is not None and check["canon"] in any_refs)
    flags["all_ok"][i] = check["all_ok"]
    flags["asm"][i] = check["asm"]
    flags["len_ok"][i] = np.nan if check["len_ok"] is None else float(check["len_ok"])
    flags["type_ok"][i] = np.nan if check["type_ok"] is None else float(check["type_ok"])
    flags["span_ok"][i] = np.nan if check["span_ok"] is None else float(check["span_ok"])
    flags["novel"][i] = float(check["novel"]) if check["valid"] else np.nan


def summarize(flags):
    return {f"test_{k}": 100.0 * float(np.nanmean(v)) if np.isfinite(v).any() else float("nan") for k, v in flags.items()}


def evaluate(model, tokenizer, prompt_rows, check_rows, add_eos, max_in, train_linkers, auto_rows=None, pred_rows=None, plaus=None):
    """Ocena na teście: generacja zachłanna (flagi na przykład) + próbkowanie wielu linkerów na zapytanie.
    auto_rows: te same przykłady z neutralnymi tokenami (neutralize) - ocena BEZ wskazówek (test_auto_*); pomijana, gdy None.
    pred_rows: te same przykłady z podpowiedziami PRZEWIDZIANYMI z warheadu i E3 (test_pred_*); pomijana, gdy None."""
    n_total = len(prompt_rows)
    prompts, keep = build_prompts(tokenizer, prompt_rows, add_eos, max_in)
    preds = [p[0] for p in generate(model, tokenizer, prompts, **ft.GEN_KW)]
    novel = novel_target_mask(check_rows, train_linkers)
    flags = new_flags(n_total, novel)
    pair_refs, ceiling = reference_sets(check_rows)       # znane linkery dla każdej pary warhead+E3 (do exact_any i sufitu exact)
    checks = []
    for i, p in zip(keep, preds):
        inp, tgt = check_rows[i]
        checks.append(check_sample(inp, p, train_linkers))
        set_flags(flags, i, checks[-1], tgt, pair_refs.get(pair_key(inp), ()))
        if novel[i]:
            flags["exact_novel"][i] = flags["exact"][i]
    for mode_rows, key in ((auto_rows, "auto_exact_novel"), (pred_rows, "pred_exact_novel")):
        if mode_rows is None:                                  # tryb nie był oceniany: brak wyniku, a nie 0%
            flags[key][:] = np.nan
    out = {**summarize(flags), "test_n": n_total, "test_dropped": n_total - len(keep), "test_exact_ceiling": 100.0 * ceiling,
           "test_novel_targets": 100.0 * float(novel.mean())}
    out.update({f"test_{k}": v for k, v in quality_means(checks).items()})     # SA, elastyczność, donory H, PAINS

    if auto_rows is not None:
        # Ocena bez wskazówek: model dostaje [L_AUTO] [LINK_AUTO] [SPAN_AUTO] [E3_ANY] [TGT_ANY] (warianty bez rodziny tokenów jej nie dostają).
        # Nie ma warunków do sprawdzenia, więc mierzymy poprawność (valid + składalność) i trafienie w linker z bazy; porównuje to
        # wariant z dropoutem tokenów z wariantem bez niego (no_dropout), czego ocena z pełnymi tokenami nie pokazuje.
        for k in AUTO_KEYS:
            flags[k][:] = 0
        a_prompts, a_keep = build_prompts(tokenizer, auto_rows, add_eos, max_in)
        a_preds = [p[0] for p in generate(model, tokenizer, a_prompts, **ft.GEN_KW)]
        a_checks = []
        for i, p in zip(a_keep, a_preds):
            c = check_sample(check_rows[i][0], p, train_linkers)       # wejście z oryginalnymi tokenami; len/type/span nie są tu raportowane
            a_checks.append(c)
            flags["auto_valid"][i] = c["valid"]
            flags["auto_all_ok"][i] = float(c["valid"] and c["asm"])
            flags["auto_exact"][i] = float(c["canon"] is not None and c["canon"] == canon(check_rows[i][1]))
            if novel[i]:
                flags["auto_exact_novel"][i] = flags["auto_exact"][i]
        beams = None
        if TOPK > 1:       # beam search: czy złoty linker jest wśród TOPK propozycji (też bez wskazówek)
            beams = generate(model, tokenizer, a_prompts, num_beams=TOPK, num_return=TOPK, **ft.GEN_KW)
            for i, plist in zip(a_keep, beams):
                flags["auto_top5"][i] = float(canon(check_rows[i][1]) in {canon(q) for q in plist})
        out.update(summarize({k: flags[k] for k in AUTO_KEYS + ("auto_exact_novel",)}))
        out["test_auto_novel"] = 100.0 * float(np.mean([c["novel"] for c in a_checks if c["valid"]] or [0.0]))
        if plaus is not None:      # wiarygodność, top-k_any i rozkład (te same miary co w finetune.py; zagregowane, bez testów istotności)
            cm = candidate_metrics(plaus, check_rows, a_keep, a_checks, beams, train_linkers)
            out.update({f"test_{k}": v for k, v in cm.items() if f"test_{k}" not in out})

    if pred_rows is not None:
        # Tryb PRED: podpowiedzi przewidziane z warheadu i E3 (nie ze złotego linkera), więc wynik jest realistyczny.
        for k in PRED_KEYS:
            flags[k][:] = 0
        p_prompts, p_keep = build_prompts(tokenizer, pred_rows, add_eos, max_in)
        p_preds = [p[0] for p in generate(model, tokenizer, p_prompts, **ft.GEN_KW)]
        for i, p in zip(p_keep, p_preds):
            c = check_sample(pred_rows[i][0], p, train_linkers)
            flags["pred_valid"][i] = c["valid"]
            flags["pred_exact"][i] = float(c["canon"] is not None and c["canon"] == canon(check_rows[i][1]))
            if novel[i]:
                flags["pred_exact_novel"][i] = flags["pred_exact"][i]
        out.update(summarize({k: flags[k] for k in PRED_KEYS + ("pred_exact_novel",)}))

    if SAMPLE_PROMPTS > 0:
        # LOSOWA, stała dla wszystkich wariantów i ziaren próbka zapytań (wybierana po indeksie w teście, więc wariant z krótszymi
        # promptami, który nic nie odrzuca, dostaje te same przykłady); `[:m]` brałoby początek pliku, czyli jedną bazę
        chosen = set(random_subset(n_total, SAMPLE_PROMPTS, 0))
        pos = [j for j, i in enumerate(keep) if i in chosen]
        samples = generate(model, tokenizer, [prompts[j] for j in pos], num_return=SAMPLES_PER_PROMPT, sample=True, **ft.GEN_KW)
        tot = ok = v = nov = 0
        distinct = []
        for i, plist in zip([keep[j] for j in pos], samples):
            cs = [check_sample(check_rows[i][0], p, train_linkers) for p in plist]
            vc = [c for c in cs if c["valid"]]
            tot += len(cs)
            v += len(vc)
            nov += sum(c["novel"] for c in vc)
            ok += sum(c["all_ok"] for c in cs)
            distinct.append(len({c["canon"] for c in cs if c["all_ok"]}))
        out["test_sample_all_ok"] = 100.0 * ok / max(tot, 1)
        out["test_sample_novel"] = 100.0 * nov / max(v, 1)
        out["test_sample_distinct_ok"] = float(np.mean(distinct)) if distinct else 0.0
    return out, flags


def best_ft_lr(model_type):
    """LR fine-tuningu dla wariantów z pretreningiem: najlepszy (najniższy val_eval_loss) z wyników finetune.py.
    Bierzemy pod uwagę tylko LR wymienione teraz w config.yaml (training.finetune.learning_rates): zostaw tam jedną wartość, żeby ją wymusić."""
    rows = [json.load(open(f)) for f in glob.glob(os.path.join(ft.RESULTS_DIR, "*.json"))]
    rows = [r for r in rows if r.get("model") == model_type and "val_eval_loss" in r
            and any(abs(float(r["lr"]) - lr) < 1e-12 for lr in ft.FT_LRS)]
    if not rows:
        raise SystemExit(f"Brak wyników fine-tuningu dla {model_type} w {ft.RESULTS_DIR}. Uruchom najpierw finetune.py "
                         f"(LR do sprawdzenia to training.finetune.learning_rates w config.yaml).")
    best = min(rows, key=lambda r: r["val_eval_loss"])      # wybór po walidacji, nie po teście
    print(f"[{model_type}] LR fine-tuningu z wyników finetune.py: {best['lr']} (najniższy val_eval_loss {best['val_eval_loss']:.3f}, run {best['run']})")
    return float(best["lr"])


# ----------------------------------------------------------------------
# Punkt odniesienia bez uczenia
# ----------------------------------------------------------------------
def run_baseline_nohint(model_type, variant, run_name, train_linkers, kind):
    """Baseline BEZ uczenia i BEZ podpowiedzi (porównywalny z trybem AUTO modelu): "freq_auto" = najczęstszy linker z train,
    "nn" = linkery z najbardziej podobnych par warhead+E3 z train (top-TOPK różnych). Liczy te same flagi auto_* co model,
    więc różnice względem bazy mają sparowane przedziały ufności. Wybiera z biblioteki train, więc exact na NOWYCH linkerach wynosi 0."""
    tr, te = pd.read_csv(ft.DATA.train), pd.read_csv(ft.DATA.test)
    if TEST_GEN_SAMPLES:
        te = te.iloc[random_subset(len(te), TEST_GEN_SAMPLES)]
    rows = list(zip(te["input"], te["target"]))
    nb = NeighbourBaseline(tr["input"], tr["target"])
    novel = novel_target_mask(rows, train_linkers)
    flags = new_flags(len(te), novel)
    for k in ("valid", "exact", "exact_any", "all_ok", "asm", "exact_novel", "pred_exact_novel"):
        flags[k][:] = np.nan                       # bez podpowiedzi: brak ocen oracle i PRED (NaN, a nie 0%)
    for k in AUTO_KEYS:
        flags[k][:] = 0
    for i, (inp, tgt) in enumerate(rows):
        warhead, e3 = (x[0] for x in pairs_from_inputs([inp]))
        top = nb.top_frequent(TOPK) if kind == "freq_auto" else nb.top(warhead, e3, TOPK)
        if not top:
            continue
        c = check_sample(inp, top[0], train_linkers)
        gold = canon(tgt)
        flags["auto_valid"][i] = c["valid"]
        flags["auto_all_ok"][i] = float(c["valid"] and c["asm"])
        flags["auto_exact"][i] = float(gold is not None and top[0] == gold)
        flags["auto_top5"][i] = float(gold is not None and gold in top)
        if novel[i]:
            flags["auto_exact_novel"][i] = flags["auto_exact"][i]
    _, ceiling = reference_sets(rows)
    result = {"run": run_name, "model": model_type, "variant": variant, "seed": 0, "n_test": len(te), **summarize(flags),
              "test_exact_ceiling": 100.0 * ceiling, "test_novel_targets": 100.0 * float(novel.mean())}
    np.savez_compressed(os.path.join(PER_EX_DIR, f"{run_name}.npz"), **flags)
    with open(os.path.join(RESULTS_DIR, f"{run_name}.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


def run_baseline(model_type, variant, run_name, train_linkers, kind="freq_hints"):
    """Dla każdego przykładu testu zwraca najczęstszy linker z train o zadanej długości i typie (bez modelu, bez uczenia).

    Kandydaci są po kolei sprawdzani pod kątem możliwości podstawienia między warhead i E3 (do 50 najczęstszych), więc
    to mocny, uczciwy punkt odniesienia dla all_ok. Jeśli model nie bije go wyraźnie, uczy się tylko częstości linkerów.
    """
    tr, te = pd.read_csv(ft.DATA.train), pd.read_csv(ft.DATA.test)
    if TEST_GEN_SAMPLES:                                  # losowa (ta sama dla każdego przebiegu) próbka, nie pierwsze N wierszy
        te = te.iloc[random_subset(len(te), TEST_GEN_SAMPLES)]
    freq = Counter(c for c in map(canon, tr["target"]) if c is not None)
    cands = [(c, heavy_atoms(c), linker_type(c), linker_span(c)) for c, _ in freq.most_common()]
    rows_te = list(zip(te["input"], te["target"]))
    if kind != "freq_hints":
        return run_baseline_nohint(model_type, variant, run_name, train_linkers, kind)
    novel = novel_target_mask(rows_te, train_linkers)
    flags = new_flags(len(te), novel)
    flags["auto_exact_novel"][:] = np.nan
    flags["pred_exact_novel"][:] = np.nan          # to baseline oracle: nie ma oceny AUTO ani PRED
    pair_refs, ceiling = reference_sets(list(zip(te["input"], te["target"])))
    for i, (inp, tgt) in enumerate(zip(te["input"], te["target"])):
        length, ltype, warhead, e3 = parse_input(inp)
        span = parse_span(inp)
        pool = [c for c, n, t, s in cands if (length is None or n == length) and (ltype is None or t == ltype)
                and (span is None or s == span)]
        if not pool:
            continue
        pick = next((c for c in pool[:50] if warhead and e3 and assemble_ok(warhead, e3, c)), pool[0])
        set_flags(flags, i, check_sample(inp, pick, train_linkers), tgt, pair_refs.get(pair_key(inp), ()))
        if novel[i]:
            flags["exact_novel"][i] = flags["exact"][i]
    result = {"run": run_name, "model": model_type, "variant": variant, "seed": 0, "n_test": len(te), **summarize(flags),
              "test_exact_ceiling": 100.0 * ceiling}
    np.savez_compressed(os.path.join(PER_EX_DIR, f"{run_name}.npz"), **flags)
    with open(os.path.join(RESULTS_DIR, f"{run_name}.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


# ----------------------------------------------------------------------
# Przewidywane podpowiedzi (tryb PRED)
# ----------------------------------------------------------------------
_PREDICTOR = {}


def get_plausibility():
    """Zakresy "sensownego" linkera (długość, SA) z train; liczone raz i współdzielone przez przebiegi."""
    if "plaus" not in _PREDICTOR:
        _PREDICTOR["plaus"] = Plausibility(pd.read_csv(ft.DATA.train)["target"])
        print("Sensowny linker (z train): " + _PREDICTOR["plaus"].describe())
    return _PREDICTOR["plaus"]


def get_hint_predictor():
    """(klasyfikator podpowiedzi, jego trafność na teście); uczony raz na cały train i współdzielony przez przebiegi."""
    if "hp" not in _PREDICTOR:
        tr, te = pd.read_csv(ft.DATA.train), pd.read_csv(ft.DATA.test)
        hp = HintPredictor(tr)
        _PREDICTOR.update(hp=hp, acc=hp.accuracy(te))
        print("Klasyfikator podpowiedzi (test): " + ", ".join(f"{k}={v:.1f}" for k, v in _PREDICTOR["acc"].items()))
    return _PREDICTOR["hp"], _PREDICTOR["acc"]


# ----------------------------------------------------------------------
# Jeden przebieg
# ----------------------------------------------------------------------
def run_one(run_cfg, variant, vcfg, seed, run_name, train_linkers):
    model_type, tok_type = run_cfg["type"], run_cfg["tokenizer"]
    if vcfg["init"] == "baseline":
        run_baseline(model_type, variant, run_name, train_linkers, vcfg.get("kind", "freq_hints"))
        return
    set_seed(seed)
    scratch = vcfg["init"] == "scratch"
    max_in, max_tgt = length_limits(ft.PT, run_cfg)

    tokenizer = load_tokenizer(tok_type)
    add_eos, process_fn = make_preprocess(tokenizer, max_in, max_tgt)
    train_rows, val_rows, test_rows, test_check = variant_data(vcfg, seed)
    train_ds = build_train_dataset(to_dataset(train_rows), tokenizer, max_in, max_tgt, ft.NUM_PROC, f"train {run_name}",
                                   vcfg.get("augment", ft.AUGMENT), seed)
    val_ds = tokenize(val_rows, process_fn, f"val {run_name}")

    if scratch:
        model = get_model(model_type, len(tokenizer), tokenizer.pad_token_id, tokenizer.bos_token_id, tokenizer.eos_token_id)
    else:
        model = load_pretrained(MODEL_CLASSES[model_type], os.path.join(ft.PRETRAINED_DIR, f"{model_type}_{tok_type}_pretrained"), tokenizer)
    check_position_limits(model, model_type, max_in, max_tgt)

    lr = SCRATCH_LR if scratch else best_ft_lr(model_type)
    trainer = None
    try:
        # "fixed": wszystkie warianty dostają tę samą liczbę epok (MAX_EPOCHS); "val_loss": scratch może trwać dłużej
        max_epochs = MAX_EPOCHS if (STOP_RULE == "fixed" or not scratch) else SCRATCH_MAX_EPOCHS
        trainer, info = ft.fit(model, tokenizer, train_ds, val_ds, lr=lr, run_name=run_name, seed=seed, patience=PATIENCE,
                               max_epochs=max_epochs, stop_rule=STOP_RULE,
                               ckpt_dir=os.path.join(OUT_DIR, "tmp", run_name), data_seed=seed)
        if TEST_GEN_SAMPLES:
            keep = random_subset(len(test_rows), TEST_GEN_SAMPLES)   # losowa próbka (stałe ziarno), nie pierwsze N wierszy
            test_rows, test_check = [test_rows[j] for j in keep], [test_check[j] for j in keep]
        fams = vcfg.get("strip", [])
        auto_rows = [(strip_families(neutralize(i), fams), t) for i, t in test_check]   # oryginalne wejście testu, wszystkie tokeny neutralne
        pred_rows, pred_acc = None, {}
        if PRED_HINTS:
            hp, pred_acc = get_hint_predictor()
            ph = hp.predict([i for i, _ in test_check])
            pred_rows = [(strip_families(with_predicted_hints(i, L, T, S), fams), t) for (i, t), L, T, S
                         in zip(test_check, ph["linker_len"], ph["linker_type"], ph["linker_span"])]
        metrics, flags = evaluate(model, tokenizer, test_rows, test_check, add_eos, max_in, train_linkers, auto_rows, pred_rows,
                                  get_plausibility())
        result = {"run": run_name, "model": model_type, "variant": variant, "seed": seed, "lr": lr,
                  "n_train": len(train_ds), "run_tag": RUN_TAG, **info, **metrics, **pred_acc}
        np.savez_compressed(os.path.join(PER_EX_DIR, f"{run_name}.npz"), **flags)
        if SAVE_MODELS:
            trainer.save_model(os.path.join(OUT_DIR, "models", run_name))
        with open(os.path.join(RESULTS_DIR, f"{run_name}.json"), "w") as f:
            json.dump(result, f, indent=2)
        print(json.dumps(result, indent=2))
    finally:
        del trainer, model
        free_memory()


# ----------------------------------------------------------------------
# Podsumowanie
# ----------------------------------------------------------------------
LIMITATIONS = [
    "- **Wiele porównań bez korekty.** Każdy wariant jest testowany osobno względem bazy; przy wielu wariantach "
    "część wyników p<0,05 pojawi się przypadkiem. Przy wnioskach stosuj korektę (Holm lub Bonferroni: próg 0,05/liczba "
    "porównań) albo traktuj wyniki z p w pobliżu 0,05 jako wskazówki.",
    "- **Mało ziaren.** Przy 3 ziarnach odchylenie jest niepewne; przy decyzji o publikacji użyj 5 i więcej. "
    "Bootstrap uwzględnia zmienność przykładów testowych, nie zmienność inicjalizacji; patrz też odchylenie z ziaren.",
    "- **Przeciek test -> train.** Sekcja \"Przeciek test -> train\" powyżej liczy go po napisach i po PODOBIEŃSTWIE warheadów. "
    "Split `target` rozdziela cele białkowe, ale analogi warheadów z tej samej serii mogą być w train (podobny warhead "
    "z Tanimoto >= 0,7 to ułamek testu podany w raporcie). Jeśli jest duży, użyj `warhead_scaffold` albo grupowania po "
    "podobieństwie, a wynik na podzbiorze testu o niskim podobieństwie traktuj jako realistyczniejszy.",
    "- **Linkery są wspólną biblioteką.** Większość linkerów z testu występuje w train, więc exact głównie mierzy wybór ze znanej "
    "biblioteki. Miarą generacji jest exact na linkerach NOWYCH (kolumna `AUTO exact na nowych`), liczony tylko na przykładach z "
    "linkerem spoza train; baseline'y wybierające z biblioteki mają tam z konstrukcji 0.",
    "- **Podpowiedzi oracle nie są wynikiem generatora.** Tryb z podpowiedziami ze złotego linkera (exact, all_ok) mówi, jak dobrze model "
    "dopasowuje się do znanych wymiarów. Głównym wynikiem jest AUTO; PRED (podpowiedzi przewidziane z warheadu i E3) to wynik "
    "realistyczny, ograniczony trafnością klasyfikatora podpowiedzi (podana w tabeli).",
    "- **Jeden LR na wariant.** Scratch ma osobny LR i więcej epok, ale nie jest strojony; jeśli scratch jest bliski "
    "pretrained, sprawdź jeszcze 1e-4 i 6e-4 dla scratch, zanim uznasz, że pretraining nic nie daje.",
    "- **Metryki chemiczne są zastępcze.** Są SA, PAINS, udział wiązań rotowalnych i donory wodoru, ale nie ma oceny "
    "dopasowania do kieszeni ani dockingu. Dodaj je, jeśli ocena ma mieć znaczenie biologiczne.",
    "- **Jeden pretraining.** Wszystkie warianty startują z tego samego pretrenowanego modelu, a ziarna zmieniają tylko "
    "fine-tuning. Warianty pretreningu (bez [LINK_x], mniej danych), tokenizer i rozmiar modelu wymagają osobnego "
    "pretreningu i nie są tu sprawdzane.",
    "- **Wybór epoki po val loss może zaniżać bazę.** Przy `STOP_RULE = \"val_loss\"` każdy przebieg zatrzymuje się w epoce "
    "o najniższym val loss, a ta nie musi być epoką o najlepszych linkerach (val loss mierzy prawdopodobieństwo tokenów, a "
    "nie poprawność chemiczną). Warianty z mniejszą liczbą tokenów sterujących osiągają minimum val loss w innym momencie niż "
    "baza, więc porównanie może być obciążone. Sprawdź to przebiegiem z `STOP_RULE = \"fixed\"` (stała liczba epok dla wszystkich) "
    "i `RUN_TAG`, który nie miesza wyników ze starymi.",
    "- **Test nie służy do wyboru.** Wybór epoki (tylko `val_loss`) opiera się na walidacji; test jest użyty wyłącznie do raportu.",
]
# Tabela 1 (GŁÓWNA): bez podpowiedzi. Tabela 2: podpowiedzi przewidziane. Tabela 3 (REPORT_METRICS): oracle, podpowiedzi ze złotego linkera.
MAIN_METRICS = [("val_eval_loss", "val loss", 3), ("test_auto_exact", "AUTO exact %", 1), ("test_auto_top5", "AUTO top5 %", 1),
                ("test_auto_exact_novel", "AUTO exact na nowych %", 1), ("test_auto_all_ok", "AUTO valid+skład. %", 1),
                ("test_auto_novel", "AUTO novel %", 1), ("epochs_run", "epoki", 1)]
PLAUS_METRICS = [("test_auto_top3_any", "top3_any %", 1), ("test_auto_top5_any", "top5_any %", 1), ("test_auto_plausible", "sensowny %", 1),
                 ("test_auto_beam_plausible", "sensowne w beam %", 1), ("test_auto_beam_distinct", "różne sensowne", 2),
                 ("test_auto_len_tv", "rozkład długości TV %", 1), ("test_auto_type_tv", "rozkład typu TV %", 1),
                 ("test_auto_sim", "Tanimoto do wzorca %", 1), ("test_auto_sim_top10", "Tanimoto top10 %", 1),
                 ("test_auto_near_miss", "prawie trafienia %", 1), ("test_auto_train_sim", "Tanimoto do train %", 1)]
PRED_METRICS = [("test_pred_exact", "PRED exact %", 1), ("test_pred_exact_novel", "PRED exact na nowych %", 1),
                ("test_pred_valid", "PRED valid %", 1), ("pred_len_within1", "podp. długość ±1 %", 1),
                ("pred_type_acc", "podp. typ %", 1), ("pred_span_within1", "podp. rozpiętość ±1 %", 1)]
REPORT_METRICS = [("val_eval_loss", "val loss", 3), ("test_valid", "valid %", 1), ("test_exact", "exact %", 1),
                  ("test_exact_novel", "exact na nowych %", 1), ("test_exact_any", "exact_any %", 1), ("test_len_ok", "len_ok %", 1), ("test_type_ok", "type_ok %", 1), ("test_span_ok", "span_ok %", 1),
                  ("test_all_ok", "all_ok %", 1), ("test_auto_all_ok", "AUTO valid+skład. %", 1), ("test_auto_exact", "AUTO exact %", 1),
                  ("test_novel", "novel %", 1), ("test_sa_mean", "SA", 2), ("test_pains", "PAINS %", 1), ("test_sample_all_ok", "sample_all_ok %", 1),
                  ("test_sample_distinct_ok", "distinct_ok", 2), ("epochs_run", "epoki", 1)]


def seeds_of(variant):
    """Ziarna wariantu: baseline'y bez uczenia jedno; warianty-koncepcje ("seeds" w VARIANTS) tylko wskazane; reszta wszystkie SEEDS."""
    v = VARIANTS[variant]
    if v["init"] == "baseline":
        return SEEDS[:1]
    return list(v["seeds"]) if "seeds" in v else list(SEEDS)


def per_example(d, variant, key, seeds=None):
    """Flagi danego wariantu uśrednione po ziarnach (jeden wektor na przykład testowy); seeds = tylko te ziarna (sparowanie z wariantem 1-ziarnowym)."""
    g = d[d["variant"] == variant]
    if seeds is not None:
        g = g[g["seed"].isin(seeds)]
    arrs = [np.load(os.path.join(PER_EX_DIR, f"{r}.npz"))[key] for r in g["run"]]
    return np.nanmean(np.vstack(arrs), axis=0) if arrs else None


def report_model(model, d):
    """Tekst raportu dla jednego modelu + wnioski + wiersze do summary.csv."""
    variants = [v for v in VARIANTS if v in set(d["variant"])]
    rows, summary = [], []
    tables = {"main": MAIN_METRICS, "plaus": PLAUS_METRICS, "oracle": REPORT_METRICS}
    if "test_pred_exact" in d and d["test_pred_exact"].notna().any():       # tabela PRED tylko, gdy tryb był liczony (PRED_HINTS = True)
        tables["pred"] = PRED_METRICS
    trows = {k: [] for k in tables}
    for v in variants:
        g = d[d["variant"] == v]
        for k, metrics in tables.items():
            trows[k].append([v, len(g)] + [mean_sd(g[m].tolist(), dg) if m in g else "-" for m, _, dg in metrics])
        summary.append({"model": model, "variant": v, "n_seeds": len(g),
                        **{m: float(g[m].mean()) for k in tables for m, _, _ in tables[k] if m in g}})
    heads = lambda ms: ["wariant", "ziarna"] + [n for _, n, _ in ms]
    text = [f"## Model: {model}", "",
            "### 1. GŁÓWNY wynik: bez wskazówek (AUTO)", "",
            "Model nie wie nic o linkerze (tokeny neutralne). `na nowych` = exact tylko na przykładach z linkerem spoza train "
            "(miara prawdziwej generacji). Baseline'y `baseline_nn` i `baseline_freq_auto` są w tym samym trybie.", "",
            md_table(heads(MAIN_METRICS), trows["main"]), "",
            "### 1b. Top-k i wiarygodność (bez wskazówek)", "",
            "`top-k_any`: któraś z k propozycji beam search to KTÓRYKOLWIEK znany linker dla tej pary warhead+E3 (exact jest surowy, bo para ma często kilka linkerów). "
            "`sensowny`: poprawny, składalny między warhead i E3, długość i SA w zakresie linkerów z train. `różne sensowne`: ile różnych sensownych propozycji "
            "na zapytanie. `TV`: odległość rozkładu długości / typu wygenerowanych linkerów od rozkładu linkerów testu (0 = identyczne). "
            "`Tanimoto do wzorca`: podobieństwo (x100) propozycji nr 1 do złotego linkera (top10: najlepsza z 10); `prawie trafienia`: propozycja inna niż "
            "złoty linker, ale Tanimoto >= 0,7; `Tanimoto do train`: jak blisko najbliższego linkera z train (100 = kopia). "
            "Miary zagregowane (średnia ± odchylenie z ziaren), bez testów istotności; dla baseline'ów bez uczenia brak części kolumn.", "",
            md_table(heads(PLAUS_METRICS), trows["plaus"]), "",
            *(["### 2. Podpowiedzi PRZEWIDZIANE z warheadu i E3 (PRED)", "",
               "Długość, typ i rozpiętość przewiduje las losowy uczony tylko na train; kolumny `podp.` to jego trafność na teście.", "",
               md_table(heads(PRED_METRICS), trows["pred"]), ""] if "pred" in trows else []),
            "### 3. ORACLE: podpowiedzi ze złotego linkera (górna granica, NIE wynik generatora)", "",
            "Model dostaje długość, typ i rozpiętość prawdziwego linkera, więc `exact` i `all_ok` mierzą dopasowanie do znanych wymiarów.", "",
            md_table(heads(REPORT_METRICS), trows["oracle"]), ""]
    conclusions = []

    if BASELINE in variants:   # różnice względem bazy: sparowany bootstrap po przykładach testowych
        diff_rows = []
        for v in (x for x in variants if x != BASELINE):
            # baseline_freq wybiera linker o zadanej długości i typie, więc spełnia len_ok i type_ok z konstrukcji;
            # all_ok nie jest dla niego informatywne, dlatego wniosek o nim opieramy na exact
            verdict_key = "exact" if v == "baseline_freq" else "all_ok"
            cells = [v]
            for key in ("auto_exact", "auto_top5", "auto_exact_novel", "pred_exact", "exact", "all_ok"):
                # wariant 1-ziarnowy (koncepcja) porównujemy z bazą na TYM SAMYM ziarnie (sparowanie); pozostałe: średnia po wszystkich ziarnach
                vs = VARIANTS[v].get("seeds")
                a, b = per_example(d, v, key), per_example(d, BASELINE, key, vs)
                if v == "baseline_freq" and key == "all_ok":      # spełnione z konstrukcji: różnica nic nie mówi
                    cells.append("n/d (z konstrukcji)")
                    continue
                if a is None or b is None or not np.isfinite(a).any() or not np.isfinite(b).any():     # brak oceny AUTO (np. baseline_freq)
                    cells.append("-")
                    continue
                mean, lo, hi, p = paired_bootstrap(a, b, BOOTSTRAP)
                cells.append(f"{mean:+.1f} [{lo:+.1f}; {hi:+.1f}] " + (f"p<{1 / BOOTSTRAP:.4f}" if p < 1 / BOOTSTRAP else f"p={p:.3f}"))
                if key in (verdict_key, "auto_exact", "auto_exact_novel", "pred_exact"):
                    verdict = ("istotnie " + ("LEPSZY" if mean > 0 else "GORSZY") + " od bazy") if np.isfinite(p) and p < 0.05 \
                        else "nie różni się istotnie od bazy"
                    where = {"auto_exact": "(wejście BEZ wskazówek, tokeny neutralne) ", "pred_exact": "(podpowiedzi PRZEWIDZIANE) ",
                             "auto_exact_novel": "(BEZ wskazówek, tylko linkery spoza train) "}.get(key, "")
                    expl = " [EKSPLORACYJNIE: 1 ziarno, bez oceny zmienności ziaren; powtórz na kilku ziarnach przed wnioskiem]" if vs else ""
                    conclusions.append(f"- {model}: wariant **{v}** {verdict} pod względem {key} {where}"
                                       f"({mean:+.1f} pp, 95% CI [{lo:+.1f}; {hi:+.1f}], p={p:.3f}).{expl}")
            diff_rows.append(cells)
        text += [f"### Różnice względem `{BASELINE}` (punkty procentowe, 95% CI, sparowany bootstrap)", "",
                 md_table(["wariant", "AUTO exact", "AUTO top5", "AUTO exact na nowych", "PRED exact", "exact (oracle)", "all_ok (oracle)"],
                          diff_rows), "",
                 "> Przedziały ufności (bootstrap po przykładach testowych) uwzględniają tylko zmienność przykładów testu, "
                 "**nie** zmienność ziaren (inicjalizacji i kolejności danych). Przy kilku ziarnach oceniaj różnicę razem z "
                 "odchyleniem standardowym z tabeli powyżej.",
                 ">",
                 "> Warianty-koncepcje (`plus_*`, `no_dist`, `no_angle`, `no_shape`, `no_geom`, `no_potency`) liczą się na JEDNYM ziarnie i są porównywane z `pretrained` "
                 "z tego samego ziarna. To sito eksploracyjne: jedno ziarno nie pokazuje zmienności inicjalizacji, więc różnice rzędu 1-2 pp to szum; "
                 "obiecujący wariant powtórz na kilku ziarnach (usuń `seeds` z jego definicji w VARIANTS).",
                 ">",
                 "> `AUTO exact` = trafienie w linker z bazy, gdy wszystkie tokeny sterujące są neutralne ([L_AUTO] itd.): GŁÓWNA miara; tylko ona "
                 "pokazuje wartość dropoutu tokenów, bo test z pełnymi tokenami go nie sprawdza. `na nowych` = tylko przykłady z linkerem "
                 "spoza train. `exact (oracle)` i `all_ok (oracle)` korzystają z podpowiedzi ze złotego linkera.",
                 ">",
                 "> `baseline_freq` (bez uczenia, Z podpowiedziami) wybiera najczęstszy linker z train o zadanej długości, typie i rozpiętości, więc "
                 "spełnia `len_ok`, `type_ok` i `span_ok` z konstrukcji; dlatego jest oceniany po `exact`, a nie po `all_ok`. "
                 "`baseline_nn` i `baseline_freq_auto` działają BEZ podpowiedzi i są właściwymi punktami odniesienia dla AUTO.", ""]

    curve = []   # krzywa uczenia
    for init in ("pretrained", "scratch"):
        for tag, frac in (("10pct", 0.10), ("25pct", 0.25), ("", 1.0)):
            g = d[d["variant"] == (init if not tag else f"{init}_{tag}")]
            if len(g):
                curve.append([init, f"{int(frac * 100)}%", int(g["n_train"].iloc[0]), mean_sd(g["test_all_ok"].tolist()),
                              mean_sd(g["test_exact"].tolist()), mean_sd(g["val_eval_loss"].tolist(), 3)])
    if len({r[1] for r in curve}) > 1:
        text += ["### Krzywa uczenia: ile danych fine-tuningu potrzeba", "",
                 md_table(["start", "dane", "n train", "all_ok %", "exact %", "val loss"], curve), ""]
    return text, conclusions, summary


def leakage_section():
    """Sekcja raportu: przeciek test -> train po napisach i po podobieństwie warheadów (Tanimoto)."""
    try:
        tr, va, te = (pd.read_csv(p) for p in (ft.DATA.train, ft.DATA.val, ft.DATA.test))
        lines = leakage_lines(leakage_stats(tr, te), "test") + leakage_lines(leakage_stats(tr, va), "val")
    except Exception as e:                                          # raport ma powstać także bez plików danych
        return [f"## Przeciek test -> train: nie policzono ({e})", ""]
    return ["## Przeciek test -> train (po napisach i po podobieństwie warheadów)", "", "```"] + lines + ["```", "",
            "Wysoki udział podobnych warheadów (Tanimoto >= 0,7) oznacza, że split po celu nie jest w pełni zimny: analogi z tej samej "
            "serii są w train. Wysoki udział linkerów z testu obecnych w train oznacza, że exact mierzy głównie wybór ze znanej "
            "biblioteki (patrz miary `na nowych`).", ""]


def build_report():
    files = sorted(glob.glob(os.path.join(RESULTS_DIR, "*.json")))
    if not files:
        print("Brak wyników do podsumowania.")
        return
    df = pd.DataFrame([json.load(open(f)) for f in files])
    os.makedirs(OUT_DIR, exist_ok=True)
    df.to_csv(os.path.join(OUT_DIR, "all_runs.csv"), index=False)

    rules = sorted(df["stop_rule"].dropna().unique().tolist()) if "stop_rule" in df else ["val_loss"]   # starsze wyniki: brak kolumny
    rule_txt = {"val_loss": "early stopping, epoka z najniższym val loss", "fixed": f"stała liczba epok ({MAX_EPOCHS}), ostatni model"}
    text = ["# Ablacja fine-tuningu - podsumowanie", "",
            f"Przebiegów: {len(df)}; ziarna: {sorted(df['seed'].unique().tolist())}. Wartości: średnia ± odchylenie "
            f"standardowe z ziaren. Zgodność z warunkami ([L_n], [LINK_x], [SPAN_n]) liczona względem PIERWOTNEGO wejścia testu.",
            f"Reguła zatrzymania: {', '.join(rule_txt.get(r, r) for r in rules)}"
            + (f"; etykieta przebiegu: `{RUN_TAG}`." if RUN_TAG else "."), ""]
    text += leakage_section()
    conclusions, summary = [], []
    for model in sorted(df["model"].unique()):
        t, c, s = report_model(model, df[df["model"] == model])
        text += t
        conclusions += c
        summary += s
    pd.DataFrame(summary).to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)
    text += ["## Wnioski (automatyczne, sprawdź je z tabelami)", ""] + conclusions + ["", "## Ograniczenia i jak je poprawić", ""] + LIMITATIONS
    out = "\n".join(text)
    with open(os.path.join(OUT_DIR, "summary.md"), "w", encoding="utf-8") as f:
        f.write(out)
    print(out)
    print(f"\nZapisano: {OUT_DIR}/summary.md, summary.csv, all_runs.csv")


# ----------------------------------------------------------------------
def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(PER_EX_DIR, exist_ok=True)
    if MODE == "report":
        build_report()
        return
    ft.check_split_matches_config()
    unknown = [v for v in ACTIVE if v not in VARIANTS]
    if unknown:
        raise SystemExit(f"Nieznane warianty w ACTIVE: {unknown}. Dostępne: {list(VARIANTS)}")
    cfg_models = {m["type"]: m for m in ft.TRAIN_CFG["models"]}
    # wariant bez uczenia jest deterministyczny: jedno ziarno wystarcza; warianty-koncepcje ("seeds" w VARIANTS) liczą się tylko na wskazanych ziarnach
    todo = [(m, v, s) for m in MODELS for v in ACTIVE for s in seeds_of(v)]
    todo = [t for t in todo if RECOMPUTE or not os.path.exists(os.path.join(RESULTS_DIR, f"{t[0]}_{t[1]}_s{t[2]}.json"))]
    print(f"Do policzenia: {len(todo)} przebiegów (modele {MODELS} x warianty {ACTIVE} x ziarna {SEEDS})")

    train_linkers = {canon(t) for t in pd.read_csv(ft.DATA.train)["target"]} - {None}
    for model_type, variant, seed in todo:
        run_name = f"{model_type}_{variant}_s{seed}"
        if model_type not in cfg_models:
            print(f"[{run_name}] model {model_type} nie występuje w training.models - pomijam")
            continue
        vcfg = VARIANTS[variant]
        pre_dir = os.path.join(ft.PRETRAINED_DIR, f"{model_type}_{cfg_models[model_type]['tokenizer']}_pretrained")
        if vcfg["init"] == "pretrained" and not os.path.isdir(pre_dir):
            print(f"[{run_name}] brak pretrenowanego modelu - pomijam")
            continue
        print(f"\n{'=' * 60}\nAblacja: {run_name}\n{'=' * 60}")
        try:
            run_one(cfg_models[model_type], variant, vcfg, seed, run_name, train_linkers)
        except torch.cuda.OutOfMemoryError:
            print(f"[{run_name}] BRAK PAMIĘCI GPU - zmniejsz training.finetune.per_device_batch_size w config.yaml. Idę dalej.")
    build_report()


if __name__ == "__main__":
    main()
