"""
Dopisuje tokeny geometrii linkera ([DIST_n] [ANG_x] [SHAPE_x]) do pliku pretrainingu (wynik data_prep.py), żeby model uczył się ich na milionach przykładów
ChEMBL już w pretrainingu, a nie dopiero w fine-tuningu (tam dostałby je jako nowe, nieuczone embeddingi).

Kroki:
  1. zbiera unikalne linkery (kolumna `target`; ok. 1 mln przy 15 mln wierszy, bo wiersze to głównie warianty SMILES kotwic),
  2. liczy ich geometrię z konformerów samego linkera (data/linker_geometry.py; wynik w DATASETS/linker_geometry.csv, partiami, więc przerwanie nie traci pracy),
  3. przepisuje plik wiersz po wierszu, w TEJ SAMEJ kolejności (pretrain.py dzieli dane na bloki całych cząsteczek, więc kolejność musi zostać),
     dopisując po [L_n] [LINK_x] [SPAN_n] trzy tokeny geometrii. Dropout jak w data_prep: gdy [L_n], [LINK_x] i [SPAN_n] są wszystkie neutralne, neutralne są też
     tokeny geometrii; w pozostałych wierszach każdy token osobno z prawdopodobieństwem data.token_dropout.

Wynik trafia do OSOBNEGO pliku (data.pretrain_geometry.output_file); oryginał zostaje nietknięty. Żeby pretraining i tokenizer go używały,
ustaw w config.yaml data.pretrain_geometry.enabled: true (common/config.py: pretrain_path). Wtedy pretrain.py ładuje tokenizer ze słownikiem rozszerzonym o 25 tokenów na
końcu (tokenizera przebudowywać nie trzeba), ale pretraining trzeba powtórzyć. DOMYŚLNIE WYŁĄCZONE (pretraining bez konformerów): bez flagi lub --force skrypt odmawia uruchomienia.

Uruchomienie (z korzenia projektu; Linux/WSL):
    python -m protac_link.data.pretrain_geometry                       # cały plik wg config.yaml (ok. 1,5-2 h: konformery ~1 mln linkerów, ok. 155 linkerów/s na 30 procesach)
    python -m protac_link.data.pretrain_geometry --limit 50000 --output /tmp/geom_test.csv --cache /tmp/geom_cache.csv    # próba na początku pliku
"""
import argparse
import os

import numpy as np
import pandas as pd

from protac_link.common.config import abspath, load_config
from protac_link.common.protac_format import (ANG_TOKENS, DIST_TOKENS, SHAPE_TOKENS, ang_class, dist_class, shape_class)
from protac_link.data.linker_geometry import get_geometry

CHUNK = 1_000_000


def unique_linkers(path, limit=None):
    """Zbiór unikalnych linkerów (kolumna `target`) z pliku pretrainingu; czyta kawałkami, żeby nie ładować 1,8 GB naraz."""
    seen = set()
    for chunk in pd.read_csv(path, usecols=["target"], chunksize=CHUNK, nrows=limit, dtype=str, keep_default_na=False):
        seen.update(chunk["target"].tolist())
    return seen


def token_maps(geom):
    """linker -> gotowe napisy tokenów ([DIST_10], [ANG_2], [SHAPE_MID]); brak geometrii (nieudane konformery) = tokeny neutralne."""
    dist = {s: DIST_TOKENS[dist_class(v)] for s, v in geom["dist_med"].items()}
    ang = {s: ANG_TOKENS[ang_class(v)] for s, v in geom["ang_med"].items()}
    shape = {s: SHAPE_TOKENS[shape_class(v)] for s, v in geom["npr1"].items()}
    return dist, ang, shape


def add_geometry(inp, linkers, maps, p_drop, rng):
    """
    Wejścia (Series) z dopisanymi tokenami geometrii po trzecim tokenie. Neutralne ([..._AUTO]) gdy wszystkie trzy tokeny sterujące są neutralne
    albo wylosowany dropout (osobno dla każdego tokenu, tylko w wierszach z choć jednym tokenem sterującym).
    """
    parts = inp.str.split(" ", n=3, expand=True)
    neutral_all = ((parts[0] == "[L_AUTO]") & (parts[1] == "[LINK_AUTO]") & (parts[2] == "[SPAN_AUTO]")).to_numpy()
    cols = []
    for m, auto in zip(maps, (DIST_TOKENS["AUTO"], ANG_TOKENS["AUTO"], SHAPE_TOKENS["AUTO"])):
        tok = linkers.map(m).fillna(auto).to_numpy(dtype=object)
        drop = neutral_all | (rng.random(len(tok)) < p_drop)
        cols.append(np.where(drop, auto, tok))
    return parts[0] + " " + parts[1] + " " + parts[2] + " " + cols[0] + " " + cols[1] + " " + cols[2] + " " + parts[3]


def main():
    cfg = load_config()["data"]
    g = cfg.get("pretrain_geometry") or {}
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=cfg["pretrain_data"])
    ap.add_argument("--output", default=g.get("output_file", "DATASETS/pretraining_dataset_geom.csv"))
    ap.add_argument("--cache", default=cfg.get("linker_geometry", {}).get("cache", "DATASETS/linker_geometry.csv"))
    ap.add_argument("--limit", type=int, default=None, help="tylko pierwsze N wierszy (próba)")
    ap.add_argument("--procs", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="uruchom mimo data.pretrain_geometry.enabled: false (próby)")
    a = ap.parse_args()
    if not g.get("enabled", False) and not a.force:
        raise SystemExit("Geometria w pretrainingu jest WYŁĄCZONA (data.pretrain_geometry.enabled: false w config.yaml): pretraining zostaje bez konformerów, "
                         "a geometria liczy się tylko dla fine-tuningu (prepare_finetune_data). Liczenie ok. 1 mln linkerów trwa ok. 1,5-2 h. "
                         "Ustaw enabled: true albo dodaj --force.")
    src, dst, cache = abspath(a.input), abspath(a.output), abspath(a.cache)
    procs = a.procs or cfg.get("num_proc") or max(1, (os.cpu_count() or 2) - 2)
    p_drop = float(cfg.get("token_dropout", 0.1))
    seed = int(cfg.get("seed", 42))

    print(f"[1/3] unikalne linkery z {src}")
    linkers = unique_linkers(src, a.limit)
    print(f"      {len(linkers):,} unikalnych linkerów")
    print(f"[2/3] geometria z konformerów linkera (procesy: {procs})")
    geom = get_geometry(sorted(linkers), cache, procs)
    maps = token_maps(geom)
    for name, m in zip(("odległość", "kąt", "kształt"), maps):
        print(f"      {name}: {pd.Series(list(m.values())).value_counts().head(8).to_dict()}")
    print(f"      bez geometrii (nieudane konformery): {int(geom['dist_med'].isna().sum()):,} linkerów -> tokeny neutralne")

    print(f"[3/3] przepisuję plik z tokenami geometrii -> {dst}")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    rows = 0
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        for i, chunk in enumerate(pd.read_csv(src, chunksize=CHUNK, nrows=a.limit, dtype=str, keep_default_na=False)):
            rng = np.random.default_rng(seed + i)                # ten sam wynik przy ponownym uruchomieniu
            chunk["input"] = add_geometry(chunk["input"], chunk["target"], maps, p_drop, rng)
            chunk.to_csv(f, index=False, header=(i == 0), lineterminator="\n")
            rows += len(chunk)
            print(f"      {rows:,} wierszy", end="\r")
    os.replace(tmp, dst)
    print(f"\nZapisano {rows:,} wierszy: {dst}\nUstaw data.pretrain_geometry.enabled: true i powtórz pretraining (tokenizera nie trzeba przebudowywać).")


if __name__ == "__main__":
    main()
