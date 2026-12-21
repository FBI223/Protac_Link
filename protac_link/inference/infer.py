"""
Inferencja: generowanie linkerów PROTAC modelem po fine-tuningu dla wybranych par (warhead, ligand E3) i różnych KOMBINACJI TOKENÓW
sterujących. Służy do dwóch rzeczy: (1) zobaczyć, co model robi z konkretnymi cząsteczkami, (2) zrozumieć i pokazać innym, jak działa
(raport HTML zaczyna się mini-wykładem, potem są testy z opisem: co sprawdzamy, czego się spodziewać, co wyszło).

Uruchomienie (z korzenia projektu; albo przyciskiem Run w PyCharm, ustawienia w sekcji USTAWIENIA):
    python -m protac_link.inference.infer                              # najlepszy model, 6 przypadków z testu (po jednym na klasę celu)
    python -m protac_link.inference.infer --model bart_bpe_ft_lr1e-05   # inny model z katalogu finetuned_models_<split>/
    python -m protac_link.inference.infer --target-class KINASE --n-cases 4
    python -m protac_link.inference.infer --warhead "*C(=O)Nc1ccc..." --e3 "*c1cccc2c1C(=O)N(...)C2=O" --target-class KINASE
    python -m protac_link.inference.infer --scenarios auto pelne typy odleglosci      # własny zestaw scenariuszy (nazwy niżej)

Przypadek = (warhead z jednym '*', ligand E3 z jednym '*', opcjonalnie prawdziwy linker z bazy). Domyślnie przypadki bierzemy
ze zbioru TEST (model ich nie widział), po jednym na klasę celu, żeby zobaczyć różne cele białkowe.

Scenariusz = zestaw tokenów w wejściu modelu:
    [L_n] [LINK_x] [SPAN_n]   [E3_x] [TGT_x]   [POTENCY_x]   [DIST_n] [ANG_x] [SHAPE_x]   warhead <SEP> E3
    długość, typ, rozpiętość   (wyłączone)      potencja DC50   geometria linkera z konformerów

  BEZ WSKAZÓWEK
    auto          wszystkie tokeny neutralne (tryb AUTO: to, co dostaje użytkownik bez wymagań; główny wynik modelu)
  DŁUGOŚĆ, TYP, ROZPIĘTOŚĆ (sterowanie wymiarami linkera)
    dlugosc       tylko prawdziwa długość linkera
    dlugosc_typ   prawdziwa długość + prawdziwy typ linkera
    rozpietosc    tylko prawdziwa rozpiętość [SPAN_n] (liczba wiązań między punktami przyłączenia)
    rozpietosc+N / rozpietosc-N   rozpiętość przesunięta o N wiązań, reszta bez wskazówek
    typ_<X>       prawdziwa długość, WYMUSZONY typ linkera X (PEG, ALKYL, CYCLIC, LINEAR), reszta prawdziwa
    dlugosc+N / dlugosc-N   długość przesunięta o N atomów względem prawdziwej, reszta prawdziwa (rozpiętość bez wskazówki)
    pelne         wszystkie tokeny prawdziwe, także geometria i potencja (tak jak w danych treningowych; górna granica, ORACLE)
  GEOMETRIA 3D LINKERA (wymaga modelu uczonego z tokenami geometrii; podajemy TYLKO geometrię, reszta neutralna)
    odleglosc     żądana odległość między końcami = prawdziwa z bazy (przedział 2 Å); odleglosc+N / odleglosc-N: przesunięta o N angstremów (N parzyste)
    dist_<n>      żądana odległość n (początek przedziału 2 Å: 4, 6, ..., 18), bez odniesienia do bazy (też dla przypadku własnego)
    kat_<1..4>    żądany kąt wyjść z linkera (1 = zawinięty ... 4 = końce patrzą od siebie)
    ksztalt_<X>   żądane wydłużenie: ROD (bardzo wydłużony), MID, COMPACT (zbity)
    geometria     prawdziwa odległość + kąt + kształt z bazy, bez długości, typu i rozpiętości
  POTENCJA
    potencja_<X>  bez wskazówek o linkerze, ale z żądaną potencją [POTENCY_X] (HIGH <= 10 nM, MED 10-100 nM, LOW > 100 nM DC50)
  PODMIANA KLAS (tylko modele uczone z [E3_x] / [TGT_x]; domyślnie wyłączone)
    cel_<X>       jak 'pelne', ale klasa celu zamieniona na X (KINASE, NUCLEAR, EPIGENETIC, BCL2, RAS_TF, OTHER)
    e3_<X>        jak 'pelne', ale klasa ligazy zamieniona na X (CRBN, VHL, IAP, MDM2, OTHER)
  grupy: typy = typ_PEG typ_ALKYL typ_CYCLIC typ_LINEAR | dlugosci = dlugosc-3 dlugosc+3 | rozpietosci = rozpietosc-2 rozpietosc+2
         odleglosci = odleglosc-4 odleglosc odleglosc+4 | katy = kat_1 kat_4 | ksztalty = ksztalt_ROD ksztalt_COMPACT
         geometrie = odleglosci + katy + ksztalty + geometria | potencje = potencja_HIGH potencja_MED potencja_LOW
         cele = cel_<wszystkie klasy> | e3 = e3_<wszystkie klasy>
  Scenariusze wymagające tokenów, których model nie zna (np. geometria dla modelu bez tokenów geometrii), są pomijane z komunikatem.

Wynik w inference_runs/<nazwa>/:  results.json (wszystko, co potrzebne do rysowania), results.csv (tabela), a potem automatycznie
report.html, cases/*.png i scenario_summary.png (rysuje inference/render.py; można go uruchomić osobno na gotowym results.json).
Dla każdego scenariusza generujemy 1 wynik zachłanny (greedy) + (SAMPLES - 1) próbkowanych, żeby zobaczyć też różnorodność.

GEOMETRIA WYNIKÓW: dla każdego pokazanego linkera liczymy jego prawdziwą geometrię z konformerów (data/linker_geometry.py: odległość końców, klasa kąta i kształtu)
i porównujemy ją z żądaniem z tokenów ("czy model spełnił żądanie [DIST_n]?"). Cache geometrii jest tylko czytany, brakujące linkery liczone w pamięci.

TEST TEMPERATURY (sekcja "temperature_test" w results.json): dla scenariusza auto losujemy TEMP_SAMPLES linkerów w kilku temperaturach i liczymy, ile RÓŻNYCH
sensownych i NOWYCH (spoza train) linkerów daje model, wobec beam search; to ten sam pomiar co sekcja 1e w raporcie finetune.py.

JAK OKREŚLAMY, CZY LINKER JEST NOWY (pola `novel` i `strict` w results.json, sekcje w raporcie: 2.6, T1, T6, znaczki na kartach):
  1. Normalizacja: każdy wygenerowany SMILES jest kanonizowany bez stereochemii (`common.chem.canon`), więc ta sama cząsteczka zapisana inaczej liczy się jako jedna. Linkery niepoprawne
     (zły SMILES, nie dwie gwiazdki) w ogóle nie są oceniane pod kątem nowości.
  2. „nowy” (pole `novel`, liczy `generation.check_sample`): kanoniczny linker NIE występuje w zbiorze TRAIN fine-tuningu. To miara łagodna.
  3. Dla linkerów „nowych” `annotate_novelty` dopisuje `strict` (analysis/novelty_reference.py): `in_val`, `in_test`, `in_pre` (linker jest w val / test / pretreningu ChEMBL; pretraining
     jest kanonizowany raz i trzymany w pliku podręcznym obok pliku pretreningu), `sim` = największe Tanimoto (odcisk Morgana r=2, 2048 bitów, kotwice '*' zostają) do któregokolwiek linkera
     z train. „ściśle nowy” (`new`) = nie ma go w train, val, test ani w pretreningu; „daleko” (`far`) = ściśle nowy i `sim` < 0,7 (`FAR_SIM`). Obecność w teście oznacza TRAFIENIE w prawdziwy
     linker, a nie nowość.
  4. Zliczanie w raporcie: po RÓŻNYCH kanonicznych linkerach na zapytanie (powtórzenia w puli liczą się raz), średnio po zapytaniach; „zapytania z …” to odsetek zapytań z co najmniej jednym takim linkerem.
  Ograniczenia: odcisk Morgana nie odróżnia długości łańcuchów alkilowych (homologi mają Tanimoto bliskie 1), więc „daleko” zaniża różnicę dla homologów; „nowy” znaczy nowy tylko względem
  wymienionych zbiorów, a nie względem całej literatury. Ta sama miara jest w ocenie `training/finetune.py` (sekcja 1e), żeby liczby z raportu i z oceny dało się porównywać.
  Wyłączenie ostrzejszych poziomów (zostaje samo „nowy”): `--no-strict-novelty`.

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

from protac_link.analysis.novelty_reference import NoveltyReference
from protac_link.common.chem import canon, mol_or_none
from protac_link.common.config import abspath, finetune_paths, load_config
from protac_link.common.protac_format import (ANG_TOKENS, DIST_TOKENS, E3_TOKENS, LINK_TOKENS, POTENCY_TOKENS, SHAPE_TOKENS, SPAN_MAX, TGT_TOKENS,
                                              ang_class, build_input, dist_class, e3_class, linker_span, linker_type, shape_class)
from protac_link.training.generation import COND_TOKEN, build_prompts, check_sample, generate, parse_input
from protac_link.training.honest_generation import Plausibility, _pool_summary
from protac_link.training.models import MODEL_CLASSES
from protac_link.training.train_utils import USE_CUDA, length_limits, load_tokenizer, make_preprocess

# ----------------------------------------------------------------------
# USTAWIENIA (CLI nadpisuje te wartości; reszta parametrów w config.yaml)
# ----------------------------------------------------------------------
MODEL = None                  # nazwa przebiegu (np. "bart_bpe_ft_lr1e-05") albo ścieżka; None = najlepszy wg val loss z summary.csv
N_CASES = 6                   # ile przypadków z testu (po jednym na klasę celu, potem uzupełniane)
TARGET_CLASS_FILTER = None    # np. "KINASE": tylko przypadki z tą klasą celu
SCENARIOS = ["auto", "dlugosc_typ", "rozpietosc", "pelne", "typy", "dlugosci", "odleglosci", "katy", "ksztalty", "geometria", "potencje"]
SAMPLES = 4                   # ile wyników pokazać na scenariusz: 1 zachłanny + (SAMPLES-1) próbkowanych
CANDIDATES = 50               # (50: ustawienie sprawdzone w analysis/generation_compare.py) wielkość puli kandydatów na scenariusz (1 zachłanny + próbkowane) do filtra i rankingu; 1 = bez rankingu
SA_MAX = 4.0                  # filtr: linker z SA score powyżej tej wartości odpada (typowe linkery PROTAC mają SA ok. 2)
RANK_TOP = 10                 # (10 jak w generation_compare) ile najlepszych kandydatów po filtrze pokazać w rankingu
TEMPERATURE = 1.3             # temperatura próbkowania puli kandydatów (wyższa = więcej nowych linkerów, ale mniej sensownych); 1,3 wybrane testem analysis/novelty_sweep (ok. 2,6x więcej użytecznych nowych niż przy 1,0 za ok. 3 pp sensowności)
TOP_P = 0.95
SEED = 0
DEFAULT_LENGTH = 10           # długość używana, gdy przypadek własny nie ma prawdziwego linkera
RUN_NAME = None               # nazwa katalogu wyników; None = <model>_<data i godzina>
GEOM_PROCS = 8                # procesy liczące konformery wygenerowanych linkerów
TEMP_TEST = True              # test temperatury (scenariusz auto)
TEMPS = (0.7, 1.0, 1.3)
TEMP_SAMPLES = 50             # próbek na zapytanie w teście temperatury
BEAMS = 10                    # propozycji beam search w teście temperatury (punkt odniesienia)
STRICT_NOVELTY = True         # ostrzejsza ocena nowości (analysis/novelty_reference.py): „ściśle nowy” (nie ma w train/val/test/pretreningu) i „daleko” (Tanimoto do train < 0,7)
NOV_REF = None                # NoveltyReference (ustawiane w main)

GROUPS = {"typy": ["typ_PEG", "typ_ALKYL", "typ_CYCLIC", "typ_LINEAR"], "dlugosci": ["dlugosc-3", "dlugosc+3"],
          "rozpietosci": ["rozpietosc-2", "rozpietosc+2"],
          "odleglosci": ["odleglosc-4", "odleglosc", "odleglosc+4"], "katy": ["kat_1", "kat_4"], "ksztalty": ["ksztalt_ROD", "ksztalt_COMPACT"],
          "cele": [f"cel_{c}" for c in TGT_TOKENS if c not in ("ANY",)], "e3": [f"e3_{c}" for c in E3_TOKENS if c not in ("ANY",)],
          "potencje": ["potencja_HIGH", "potencja_MED", "potencja_LOW"]}
GROUPS["geometrie"] = GROUPS["odleglosci"] + GROUPS["katy"] + GROUPS["ksztalty"] + ["geometria"]
OUT_ROOT = abspath("inference_runs")
CAPS = {}                     # które rodziny tokenów zna model (ustawiane w main po wczytaniu modelu; patrz model_capabilities)
GEOM_CACHE = None             # plik z cache geometrii linkerów (data.linker_geometry.cache)


# ----------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------
def finetuned_dir():
    """Katalog z modelami po fine-tuningu dla aktualnego splitu (np. finetuned_models_v5_target)."""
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


def model_capabilities(model, tokenizer):
    """
    Które tokeny model zna: potencja i klasy E3 / celu według config.yaml (data.finetune_conditioning: zgodnie z tym, na czym model był uczony), a tokeny geometrii
    dodatkowo tylko wtedy, gdy słownik modelu ma na nie miejsce (model sprzed ich dodania ma słownik 5000 i nie zna ich identyfikatorów).
    UWAGA: config.yaml opisuje aktualne ustawienia, więc dla starszego modelu (uczonego z innymi flagami) trzeba je ustawić tak jak przy jego treningu.
    """
    cond = load_config()["data"].get("finetune_conditioning", {})
    vocab = model.get_input_embeddings().num_embeddings
    geom = vocab >= len(tokenizer)
    return {"e3": bool(cond.get("use_e3_token", False)), "tgt": bool(cond.get("use_target_token", False)),
            "pot": bool(cond.get("use_potency_token", False)),
            "dist": bool(cond.get("use_dist_token", False)) and geom, "ang": bool(cond.get("use_angle_token", False)) and geom,
            "shape": bool(cond.get("use_shape_token", False)) and geom, "vocab": int(vocab), "tokenizer": int(len(tokenizer))}


def model_eval_summary(model_dir):
    """Wyniki oceny tego modelu z finetune.py (results/<przebieg>.json obok katalogu modelu), jeśli są: do mini-wykładu w raporcie."""
    path = os.path.join(os.path.dirname(model_dir.rstrip("/\\")), "results", os.path.basename(model_dir.rstrip("/\\")) + ".json")
    if not os.path.exists(path):
        return {}
    r = json.load(open(path))
    keys = ["val_eval_loss", "test_auto_exact", "test_auto_top5", "test_auto_top10", "test_auto_top5_any", "test_auto_top10_any", "test_auto_sim",
            "test_auto_novel", "test_auto_train_sim", "test_exact", "test_top5", "test_all_ok", "test_baseline_nn_exact", "test_baseline_nn_top5",
            "test_pot_exact_true", "test_pot_exact_wrong", "test_dist_hit_req", "test_dist_hit_auto", "test_dist_slope_req"]
    out = {k: r[k] for k in keys if k in r and r[k] is not None}
    for k in r:
        if k.startswith("test_nov_") and r[k] is not None:
            out[k] = r[k]
    return out


# ----------------------------------------------------------------------
# Przypadki
# ----------------------------------------------------------------------
def _cls(v, table):
    """Klasa geometrii z pliku danych (np. 10, 3, 'ROD') -> klucz tabeli tokenów (str) albo None, gdy brak / 'AUTO'."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    try:
        v = str(int(float(v)))
    except (TypeError, ValueError):
        v = str(v)
    return v if v in table and v != "AUTO" else None


def cases_from_test(n, seed, target_class=None):
    """
    Przypadki ze zbioru test: po jednym na klasę celu (najpierw największe klasy), w obrębie klasy z różnymi ligazami E3.
    Gdy n jest większe niż liczba klas, kolejne rundy dobierają następne przykłady.
    """
    df = pd.read_csv(finetune_paths(load_config()).test, low_memory=False)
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
        pot = str(row.get("potency")) if str(row.get("potency")) in POTENCY_TOKENS else "UNK"
        cases.append({"id": f"p{i}", "source": "test", "target_name": str(row.get("target_name", "")),
                      "tgt_class": row["warhead_type"], "e3_class": row["e3_class"], "link_type": row["linker_type"],
                      "length": int(row["linker_len"]), "span": span, "warhead": warhead, "e3": e3, "ref_linker": row["target"],
                      "dist": _cls(row.get("dist_class"), DIST_TOKENS), "ang": _cls(row.get("ang_class"), ANG_TOKENS),
                      "shape": _cls(row.get("shape_class"), SHAPE_TOKENS), "potency": pot,
                      "dc50_nm": None if pd.isna(row.get("dc50_nm", np.nan)) else float(row["dc50_nm"])})
    return cases


def case_from_args(warhead, e3, tgt_class, e3_cls, length, link_type, name, span=None, dist=None, ang=None, shape=None, potency=None):
    """Przypadek własny z linii poleceń. Warhead i E3 muszą mieć po jednym '*' (punkt przyłączenia linkera)."""
    for label, smi in (("warhead", warhead), ("E3", e3)):
        m = mol_or_none(smi)
        if m is None or sum(a.GetAtomicNum() == 0 for a in m.GetAtoms()) != 1:
            raise SystemExit(f"{label}: SMILES musi być poprawny i mieć dokładnie jeden punkt przyłączenia '*': {smi}")
    return [{"id": "wlasny", "source": "własny", "target_name": name or "", "tgt_class": tgt_class or "ANY",
             "e3_class": e3_cls or e3_class(e3), "link_type": link_type or "AUTO", "length": length, "span": span,
             "warhead": warhead, "e3": e3, "ref_linker": None, "dist": _cls(dist, DIST_TOKENS), "ang": _cls(ang, ANG_TOKENS),
             "shape": _cls(shape, SHAPE_TOKENS), "potency": potency if potency in POTENCY_TOKENS else "UNK", "dc50_nm": None}]


# ----------------------------------------------------------------------
# Scenariusze (kombinacje tokenów)
# ----------------------------------------------------------------------
def scenario_family(name):
    """Jakiej rodziny tokenów potrzebuje scenariusz (klucz CAPS) albo None, gdy działa zawsze."""
    for prefix, fam in (("odleglosc", "dist"), ("dist_", "dist"), ("kat_", "ang"), ("ksztalt_", "shape"), ("geometria", "dist"), ("potencja_", "pot"),
                        ("cel_", "tgt"), ("e3_", "e3")):
        if name.startswith(prefix):
            return fam
    return None


def expand_scenarios(names, case, skipped=None):
    """Grupy (typy, cele, ...) -> pojedyncze scenariusze; pomija zamianę na klasę, którą przypadek już ma, i scenariusze, których tokenów model nie zna."""
    out = []
    for n in names:
        for s in GROUPS.get(n, [n]):
            same = s in (f"cel_{case['tgt_class']}", f"e3_{case['e3_class']}", f"typ_{case['link_type']}")
            no_span = s.startswith("rozpietosc") and not case.get("span")          # przypadek bez znanej rozpiętości
            no_ref = (s.startswith("odleglosc") or s == "geometria") and not case.get("dist")     # bez prawdziwej geometrii z bazy
            fam = scenario_family(s)
            unsupported = fam is not None and not CAPS.get(fam, False)
            if unsupported and skipped is not None:
                skipped.setdefault(s, fam)
            if not (same or no_span or no_ref or unsupported) and s not in out:
                out.append(s)
    return out


def _shift_bin(b, delta):
    """Przedział odległości przesunięty o delta Å, w granicach tokenów (2..30, parzyste)."""
    return str(max(2, min(30, int(b) + int(delta))))


def scenario_input(case, name):
    """(wejście modelu, opis po polsku) dla scenariusza `name` i przypadku `case`. Brakujące wartości = tokeny neutralne."""
    true_len = case["length"] or DEFAULT_LENGTH
    true_span = case.get("span") or "AUTO"
    neutral = {"length": "AUTO", "link": "AUTO", "span": "AUTO", "e3": "ANY", "tgt": "ANY", "pot": "UNK", "dist": "AUTO", "ang": "AUTO", "shape": "AUTO"}
    true = {"length": true_len, "span": true_span, "pot": case.get("potency") or "UNK",
            "link": case["link_type"] if case["link_type"] in LINK_TOKENS else "AUTO",
            "e3": case["e3_class"] if case["e3_class"] in E3_TOKENS else "ANY",
            "tgt": case["tgt_class"] if case["tgt_class"] in TGT_TOKENS else "ANY",
            "dist": case.get("dist") or "AUTO", "ang": case.get("ang") or "AUTO", "shape": case.get("shape") or "AUTO"}
    # domyślnie: wymiary linkera, klasy E3 i celu prawdziwe, potencja i geometria neutralne (jak w dawnych scenariuszach); scenariusz nadpisuje wybrane pola
    s = {**true, "pot": "UNK", "dist": "AUTO", "ang": "AUTO", "shape": "AUTO"}
    if name == "auto":
        s = dict(neutral)
        desc = "bez wskazówek: model sam wybiera długość, typ, rozpiętość i geometrię, a ligazę i cel odgaduje"
    elif name == "dlugosc":
        s = {**neutral, "length": true_len}
        desc = "tylko prawdziwa długość linkera"
    elif name == "dlugosc_typ":
        s.update(e3="ANY", tgt="ANY", span="AUTO")
        desc = "prawdziwa długość i typ linkera, bez informacji o rozpiętości, ligazie i celu"
    elif name == "rozpietosc":
        s = {**neutral, "span": true_span}
        desc = f"tylko prawdziwa rozpiętość [SPAN_{true_span}] (liczba wiązań między punktami przyłączenia)"
    elif m := re.fullmatch(r"rozpietosc([+-]\d+)", name):
        s = {**neutral, "span": max(2, min(SPAN_MAX, int(true_span) + int(m.group(1))))}
        desc = f"rozpiętość {s['span']} zamiast prawdziwej {true_span}"
    elif name == "pelne":
        s = dict(true)
        desc = "wszystkie tokeny prawdziwe, także potencja i geometria (jak w danych treningowych): górna granica możliwości modelu (ORACLE)"
    elif name == "geometria":
        s = {**neutral, "dist": true["dist"], "ang": true["ang"], "shape": true["shape"]}
        desc = (f"tylko prawdziwa geometria linkera z bazy: odległość [DIST_{true['dist']}], kąt [ANG_{true['ang']}], kształt [SHAPE_{true['shape']}]; "
                "długość, typ i rozpiętość bez wskazówek")
    elif name == "odleglosc" or (m := re.fullmatch(r"odleglosc([+-]\d+)", name)):
        delta = 0 if name == "odleglosc" else int(m.group(1))
        b = _shift_bin(true["dist"], delta)
        s = {**neutral, "dist": b}
        desc = (f"tylko żądana odległość między końcami linkera: [DIST_{b}] (przedział {b}-{int(b) + 2} Å), czyli " +
                ("prawdziwa z bazy" if delta == 0 else f"prawdziwa ({true['dist']}) {'plus' if delta > 0 else 'minus'} {abs(delta)} Å"))
    elif m := re.fullmatch(r"dist_(\d+)", name):
        s = {**neutral, "dist": m.group(1)}
        desc = f"tylko żądana odległość między końcami linkera: [DIST_{m.group(1)}] (przedział {m.group(1)}-{int(m.group(1)) + 2} Å)"
    elif m := re.fullmatch(r"kat_([1-4])", name):
        s = {**neutral, "ang": m.group(1)}
        desc = f"tylko żądany kąt wyjść z linkera: [ANG_{m.group(1)}] ({'końce zawinięte ku sobie' if m.group(1) == '1' else 'końce patrzą od siebie' if m.group(1) == '4' else 'kąt pośredni'})"
    elif m := re.fullmatch(r"ksztalt_(ROD|MID|COMPACT)", name):
        s = {**neutral, "shape": m.group(1)}
        desc = f"tylko żądane wydłużenie linkera: [SHAPE_{m.group(1)}] ({'bardzo wydłużony' if m.group(1) == 'ROD' else 'zbity' if m.group(1) == 'COMPACT' else 'pośredni'})"
    elif m := re.fullmatch(r"potencja_(HIGH|MED|LOW)", name):
        s = {**neutral, "pot": m.group(1)}
        desc = f"bez wskazówek o linkerze, ale z żądaną potencją degradacji {m.group(1)} (DC50: HIGH <= 10 nM, MED 10-100 nM, LOW > 100 nM)"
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
    for fam, table in (("link", LINK_TOKENS), ("e3", E3_TOKENS), ("tgt", TGT_TOKENS), ("pot", POTENCY_TOKENS), ("dist", DIST_TOKENS),
                       ("ang", ANG_TOKENS), ("shape", SHAPE_TOKENS)):
        if str(s[fam]) not in table:
            raise SystemExit(f"Scenariusz '{name}': nieznana wartość {s[fam]} (dostępne: {list(table)})")
    inp = build_input(s["length"] if s["length"] != "AUTO" else 0, case["warhead"], case["e3"], link_type=s["link"],
                      e3_cls=s["e3"] if CAPS.get("e3") else None,
                      length_token="AUTO" if s["length"] == "AUTO" else None,
                      tgt_cls=s["tgt"] if CAPS.get("tgt") else None, span=s["span"],
                      potency=s["pot"] if CAPS.get("pot") else None,
                      dist=str(s["dist"]) if CAPS.get("dist") else None,
                      ang=str(s["ang"]) if CAPS.get("ang") else None,
                      shape=str(s["shape"]) if CAPS.get("shape") else None)
    return inp, desc


def requested_geometry(inp):
    """Żądania z tokenów wejścia: {'dist': '10' | None, 'ang': '3' | None, 'shape': 'ROD' | None, 'potency': 'HIGH' | None} (None = neutralne albo brak tokenu)."""
    pick = lambda pat: (m.group(1) if (m := re.search(pat, inp)) else None)
    return {"dist": pick(r"\[DIST_(\d+)\]"), "ang": pick(r"\[ANG_([1-4])\]"), "shape": pick(r"\[SHAPE_(ROD|MID|COMPACT)\]"),
            "potency": pick(r"\[POTENCY_(HIGH|MED|LOW)\]")}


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
    skipped = {}
    for ci, case in enumerate(cases):
        for name in expand_scenarios(scenario_names, case, skipped):
            inp, desc = scenario_input(case, name)
            jobs.append((ci, name, inp, desc))
    for name, fam in skipped.items():
        print(f"[pominięto] scenariusz {name}: model nie zna tokenów rodziny '{fam}' (patrz model_capabilities)")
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
                                  "tokens": " ".join(t for t in inp.split() if COND_TOKEN.match(t)),
                                  "request": requested_geometry(inp),
                                  "samples": samples, "ranked": rank_candidates(pool, ref),
                                  "pool_items": [{"linker": r["linker"], "canon": r["canon"], "valid": r["valid"], "all_ok": r["all_ok"], "novel": r["novel"]}
                                                 for r in pool],
                                  "pool": {"n": len(pool), "unique": len({r["canon"] for r in pool if r["canon"]}),
                                           "all_ok": sum(r["all_ok"] for r in pool), "passed": len(passed),
                                           "unique_passed": len({r["canon"] for r in passed}),
                                           "novel_unique_passed": len({r["canon"] for r in passed if r["novel"]})}})
    return cases, sorted(skipped)


def annotate_geometry(cases, procs):
    """
    Dopisuje do pokazanych linkerów (samples i ranked) PRAWDZIWĄ geometrię z konformerów (odległość końców, klasa kąta i kształtu) oraz werdykt względem żądania z tokenów:
    dist_ok (przedział zgodny z [DIST_n]), dist_near (±2 Å), ang_ok, shape_ok; None = żądania nie było. Cache geometrii tylko czytamy.
    """
    from protac_link.data.linker_geometry import lookup_geometry          # import tu: moduł używa sygnałów (Linux) i jest potrzebny tylko do tej oceny
    shown = [(s, x) for c in cases for s in c["scenarios"] for x in s["samples"] + s.get("ranked", []) if x["valid"]]
    pooled = [x["linker"] for c in cases for s in c["scenarios"] for x in s.get("pool_items", []) if x["valid"]]
    table = lookup_geometry([x["linker"] for _, x in shown] + pooled, GEOM_CACHE, procs)

    def geom_of(smi):
        """Klasy geometrii jednego linkera albo None, gdy konformerów nie udało się policzyć."""
        row = table.loc[smi]
        if pd.isna(row["dist_med"]):
            return None
        return {"dist": round(float(row["dist_med"]), 2), "dist_bin": dist_class(row["dist_med"]), "ang_deg": round(float(row["ang_med"]), 1),
                "ang": ang_class(row["ang_med"]), "shape": shape_class(row["npr1"], row["npr2"])}

    def verdict(g, req):
        """Czy geometria g spełnia żądanie req z tokenów (None = nie było żądania danej cechy)."""
        return {"dist_ok": None if req.get("dist") is None else g["dist_bin"] == req["dist"],
                "dist_near": None if req.get("dist") is None else abs(int(g["dist_bin"]) - int(req["dist"])) <= 2,
                "ang_ok": None if req.get("ang") is None else g["ang"] == req["ang"],
                "shape_ok": None if req.get("shape") is None else g["shape"] == req["shape"]}

    for s, x in shown:
        g = geom_of(x["linker"])
        x["geom"] = None if g is None else {**g, **verdict(g, s.get("request", {}))}
    # cała pula kandydatów scenariusza (greedy + próbki): ile spełnia żądanie, i to samo dla linii bazowej = pula scenariusza auto tego samego przypadku
    for c in cases:
        auto = next((s for s in c["scenarios"] if s["name"] == "auto"), None)
        base = [g for it in (auto or {}).get("pool_items", []) if it["valid"] and (g := geom_of(it["linker"]))]
        for s in c["scenarios"]:
            gs = [g for it in s.get("pool_items", []) if it["valid"] and (g := geom_of(it["linker"]))]
            req = s.get("request", {})
            if not gs:
                s["pool_geom"] = None
                continue
            frac = lambda items, key: 100.0 * float(np.mean([verdict(g, req)[key] for g in items]))
            pg = {"n": len(gs), "mean_dist": round(float(np.mean([g["dist"] for g in gs])), 2),
                  "dist_hit": None, "dist_near": None, "ang_hit": None, "shape_hit": None,
                  "base_dist_hit": None, "base_dist_near": None, "base_ang_hit": None, "base_shape_hit": None}
            if req.get("dist") is not None:
                pg["dist_hit"], pg["dist_near"] = frac(gs, "dist_ok"), frac(gs, "dist_near")
                if base:
                    pg["base_dist_hit"], pg["base_dist_near"] = frac(base, "dist_ok"), frac(base, "dist_near")
            if req.get("ang") is not None:
                pg["ang_hit"] = frac(gs, "ang_ok")
                pg["base_ang_hit"] = frac(base, "ang_ok") if base else None
            if req.get("shape") is not None:
                pg["shape_hit"] = frac(gs, "shape_ok")
                pg["base_shape_hit"] = frac(base, "shape_ok") if base else None
            s["pool_geom"] = pg
    # prawdziwa geometria linkera z bazy (do porównania w raporcie), liczona tak samo
    refs = [c["ref_linker"] for c in cases if c["ref_linker"]]
    if refs:
        rt = lookup_geometry(refs, GEOM_CACHE, procs)
        for c in cases:
            if c["ref_linker"] and c["ref_linker"] in rt.index and pd.notna(rt.loc[c["ref_linker"], "dist_med"]):
                r = rt.loc[c["ref_linker"]]
                c["ref_geom"] = {"dist": round(float(r["dist_med"]), 2), "dist_bin": dist_class(r["dist_med"]), "ang_deg": round(float(r["ang_med"]), 1),
                                 "ang": ang_class(r["ang_med"]), "shape": shape_class(r["npr1"], r["npr2"])}
    return cases


def annotate_novelty(cases, ref):
    """
    Dla linkerów spoza train (pole novel) dopisuje `strict`: {sim (Tanimoto do najbliższego linkera z train), in_val, in_test, in_pre, new, far}
    (patrz analysis/novelty_reference.py) w pulach kandydatów (pool_items) i w pokazanych linkerach (samples, ranked).
    Kolejność oceny: najpierw `novel` (nie ma w train; liczy check_sample przy generowaniu), dopiero dla takich linkerów sprawdzamy val, test, pretraining i podobieństwo do train,
    bo to droższe (odciski Morgana). Linkery znane z train nie dostają `strict` (są „znane z train”). Pełny opis: sekcja „JAK OKREŚLAMY, CZY LINKER JEST NOWY” na górze pliku.
    """
    for c in cases:
        for s in c["scenarios"]:
            for it in s.get("pool_items", []):
                if it["valid"] and it["novel"] and it["canon"]:
                    it["strict"] = ref.status(it["canon"])
            for x in s["samples"] + s.get("ranked", []):
                if x["valid"] and x["novel"]:
                    cn = canon(x["linker"])
                    if cn:
                        x["strict"] = ref.status(cn)
    return cases


def temperature_test(model, tokenizer, cases, train_linkers, plaus, max_in):
    """
    Ile różnych SENSOWNYCH i NOWYCH linkerów daje model bez wskazówek (scenariusz auto) przy różnych temperaturach próbkowania, wobec beam search.
    Ten sam pomiar co sekcja 1e w raporcie finetune.py (honest_generation.novelty_yield), tu na przypadkach z raportu.
    """
    add_eos, _ = make_preprocess(tokenizer, max_in)
    inps = [scenario_input(c, "auto")[0] for c in cases]
    prompts, keep = build_prompts(tokenizer, [(i, "") for i in inps], add_eos, max_in)
    kw = dict(batch_size=32, max_new=64)
    modes = [("beam search (%d)" % BEAMS, generate(model, tokenizer, prompts, num_beams=BEAMS, num_return=BEAMS, **kw))]
    for t in TEMPS:
        modes.append((f"próbkowanie T={t}", generate(model, tokenizer, prompts, sample=True, num_return=TEMP_SAMPLES, temperature=float(t), top_p=TOP_P, **kw)))
    rows = []
    for label, preds in modes:
        for k, ci in enumerate(keep):
            p = _pool_summary(inps[ci], preds[k], plaus, train_linkers, NOV_REF)
            rows.append({"mode": label, "case": cases[ci]["id"], "n": p["n"], "plausible_pct": 100.0 * p["n_pl"] / max(p["n"], 1),
                         "distinct": len(p["plausible"]), "novel": len(p["novel"]),
                         "new": len(p.get("new", ())), "far": len(p.get("far", ())), "in_pre": len(p.get("in_pre", ()))})
    df = pd.DataFrame(rows)
    mean = df.groupby("mode", sort=False).agg(plausible_pct=("plausible_pct", "mean"), distinct=("distinct", "mean"), novel=("novel", "mean"),
                                              queries_novel=("novel", lambda x: 100.0 * float((x > 0).mean())),
                                              new=("new", "mean"), far=("far", "mean"), in_pre=("in_pre", "mean"),
                                              queries_far=("far", lambda x: 100.0 * float((x > 0).mean()))).reset_index()
    return {"scenario": "auto", "samples": TEMP_SAMPLES, "beams": BEAMS, "temps": list(TEMPS), "rows": rows, "mean": mean.to_dict("records")}


def flat_table(cases):
    """Wyniki jako płaska tabela (jeden wiersz = jeden wygenerowany linker)."""
    recs = []
    for c in cases:
        for s in c["scenarios"]:
            for kind_list in (s["samples"], s.get("ranked", [])):     # ranking po filtrze: kind = "ranked", sample = pozycja w rankingu
                for i, x in enumerate(kind_list):
                    g = x.get("geom") or {}
                    recs.append({"case": c["id"], "target": c["target_name"], "tgt_class": c["tgt_class"], "e3_class": c["e3_class"],
                                 "scenario": s["name"], "tokens": s["tokens"], "sample": i,
                                 **{kk: v for kk, v in x.items() if kk not in ("geom", "strict")},
                                 "sim_train": (x.get("strict") or {}).get("sim"), "strict_new": (x.get("strict") or {}).get("new"),
                                 "far_from_train": (x.get("strict") or {}).get("far"), "in_pretrain": (x.get("strict") or {}).get("in_pre"),
                                 "geom_dist_A": g.get("dist"), "geom_dist_bin": g.get("dist_bin"), "geom_ang": g.get("ang"), "geom_shape": g.get("shape"),
                                 "dist_ok": g.get("dist_ok"), "ang_ok": g.get("ang_ok"), "shape_ok": g.get("shape_ok"),
                                 "ref_linker": c["ref_linker"], "warhead": c["warhead"], "e3": c["e3"]})
    return pd.DataFrame(recs)


def run_summary(cfg, model_dir, caps, ref=None):
    """Informacje o modelu i danych do mini-wykładu w raporcie (wersja danych, co model zna, wyniki oceny)."""
    d = cfg["data"]
    fp = finetune_paths(cfg)
    info = {"model": os.path.basename(model_dir.rstrip("/\\")), "results_dir": os.path.basename(os.path.dirname(model_dir.rstrip("/\\"))),
            "caps": caps, "patents": bool((d.get("patents") or {}).get("enabled", False)), "steering_only_fraction": d.get("steering_only_fraction", 0),
            "token_dropout": d.get("token_dropout"), "token_dropout_all": d.get("token_dropout_all"), "eval": model_eval_summary(model_dir),
            "novelty_ref": ref.describe() if ref is not None else None}
    try:
        tr = pd.read_csv(fp.train, usecols=["target", "source"], low_memory=False)
        info["train_rows"] = int(len(tr))
        info["train_unique_linkers"] = int(tr["target"].nunique())
        info["sources"] = {str(k): int(v) for k, v in tr["source"].value_counts().items()}
        info["val_rows"] = int(len(pd.read_csv(fp.val, usecols=["target"])))
        info["test_rows"] = int(len(pd.read_csv(fp.test, usecols=["target"])))
    except Exception:
        pass
    return info


# ----------------------------------------------------------------------
def main():
    global SAMPLES, TEMPERATURE, CANDIDATES, SA_MAX, RANK_TOP, GEOM_PROCS, TEMP_TEST, TEMP_SAMPLES, CAPS, GEOM_CACHE, STRICT_NOVELTY, NOV_REF   # CLI nadpisuje stałe z sekcji USTAWIENIA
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
    ap.add_argument("--dist", help="odległość [DIST_n] (początek przedziału 2 Å) znana dla przypadku własnego; potrzebna scenariuszom odleglosc* i geometria")
    ap.add_argument("--ang", help="klasa kąta 1-4 dla przypadku własnego")
    ap.add_argument("--shape", help="kształt ROD / MID / COMPACT dla przypadku własnego")
    ap.add_argument("--potency", help="prawdziwy kubełek potencji HIGH / MED / LOW dla przypadku własnego (scenariusz pelne)")
    ap.add_argument("--name", help="nazwa celu dla przypadku własnego (tylko opis)")
    ap.add_argument("--geom-procs", type=int, default=GEOM_PROCS, help="procesy liczące konformery wygenerowanych linkerów")
    ap.add_argument("--no-temp-test", action="store_true", help="pomiń test temperatury (scenariusz auto w kilku temperaturach)")
    ap.add_argument("--temp-samples", type=int, default=TEMP_SAMPLES)
    ap.add_argument("--no-strict-novelty", action="store_true", help="pomiń ostrzejszą ocenę nowości (train/val/test/pretraining, Tanimoto do train)")
    ap.add_argument("--no-render", action="store_true", help="tylko results.json/csv, bez HTML i PNG")
    args = ap.parse_args()
    STRICT_NOVELTY = not args.no_strict_novelty
    SAMPLES, TEMPERATURE, CANDIDATES, SA_MAX, RANK_TOP = args.samples, args.temperature, args.candidates, args.sa_max, args.rank_top
    GEOM_PROCS, TEMP_TEST, TEMP_SAMPLES = args.geom_procs, not args.no_temp_test, args.temp_samples
    set_seed(args.seed)

    model_dir = resolve_model_dir(args.model)
    model, tokenizer, mtype = load_model(model_dir)
    cfg = load_config()
    CAPS = model_capabilities(model, tokenizer)
    GEOM_CACHE = abspath(cfg["data"].get("linker_geometry", {}).get("cache", "DATASETS/linker_geometry.csv"))
    run_cfg = next(m for m in cfg["training"]["models"] if m["type"] == mtype)
    max_in, _ = length_limits(cfg["training"]["pretraining"], run_cfg)
    print(f"Model: {model_dir} ({mtype}, urządzenie: {next(model.parameters()).device})")
    print("Tokeny, które model zna: " + ", ".join(k for k in ("e3", "tgt", "pot", "dist", "ang", "shape") if CAPS[k]) + f" (słownik {CAPS['vocab']})")

    if args.warhead and args.e3:
        cases = case_from_args(args.warhead, args.e3, args.target_class, args.e3_class, args.length, args.link_type, args.name, args.span,
                               args.dist, args.ang, args.shape, args.potency)
    else:
        cases = cases_from_test(args.n_cases, args.seed, args.target_class)
    train_df = pd.read_csv(finetune_paths(cfg).train, usecols=["target"])
    train_linkers = {canon(t) for t in train_df["target"]} - {None}   # do oceny „nowy linker”
    if STRICT_NOVELTY:
        print("Odniesienie nowości (train, val, test, pretraining; przy pierwszym użyciu jednorazowo buduje listę linkerów z pretreningu, kilka minut)...")
        NOV_REF = NoveltyReference.from_config(cfg)
        print("  " + ", ".join(f"{k}={v}" for k, v in NOV_REF.describe().items()))

    cases, skipped = run_inference(model, tokenizer, cases, args.scenarios, train_linkers, max_in)
    print("Liczę geometrię wygenerowanych linkerów (konformery)...")
    cases = annotate_geometry(cases, GEOM_PROCS)
    if NOV_REF is not None:
        cases = annotate_novelty(cases, NOV_REF)
    temp = None
    if TEMP_TEST:
        print("Test temperatury (scenariusz auto)...")
        temp = temperature_test(model, tokenizer, cases, train_linkers, Plausibility(train_df["target"]), max_in)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(OUT_ROOT, args.run_name or f"{os.path.basename(model_dir)}_{stamp}")
    os.makedirs(out, exist_ok=True)
    meta = {"model": os.path.basename(model_dir), "model_type": mtype, "split": finetune_paths(cfg).split,
            "date": stamp, "seed": args.seed, "samples": SAMPLES, "candidates": CANDIDATES, "sa_max": SA_MAX,
            "temperature": TEMPERATURE, "top_p": TOP_P, "scenarios": args.scenarios, "skipped_scenarios": skipped,
            "info": run_summary(cfg, model_dir, CAPS, NOV_REF)}
    with open(os.path.join(out, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "cases": cases, "temperature_test": temp}, f, ensure_ascii=False, indent=1)
    flat_table(cases).to_csv(os.path.join(out, "results.csv"), index=False)
    print(f"Zapisano wyniki: {out}")

    if not args.no_render:
        from protac_link.inference.render import render_run       # import tutaj: rysowanie nie jest potrzebne do samego generowania
        render_run(out)


if __name__ == "__main__":
    main()
