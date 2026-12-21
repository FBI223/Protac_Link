"""
Geometria 3D linkera z konformerów SAMEGO linkera (bez warheadu i E3) - podstawa tokenów [DIST_n], [ANG_x] i [SHAPE_x].

Dla każdego unikalnego linkera (SMILES z dwoma '*'): oba '*' zamieniamy na atom C (czapka, która stoi mniej więcej tam, gdzie będzie pierwszy atom
kotwicy), generujemy zespół konformerów (ETKDGv3, N_CONF, ustalone ziarno) i liczymy:
  dist_med / dist_min / dist_max  odległość (Å) między czapkami, mediana / minimum / maksimum po konformerach
  ang_med                         kąt (stopnie) między kierunkami wyjścia z linkera (atom linkera -> czapka na obu końcach), mediana:
                                  ok. 180 = końce patrzą w przeciwne strony (linker wyprostowany), małe wartości = zawinięty
  npr1, npr2                      znormalizowane momenty bezwładności (średnia po konformerach): (0,1) pałeczka, (0,5;0,5) dysk, (1,1) kula
Linker jest elastyczny, więc odległość nie jest jedna: tokeny opierają się na medianie, a min-max zostaje w tabeli (opis rozrzutu).

To NIE jest geometria PROTAC-a w kompleksie trójskładnikowym: linker bez warheadu i E3 nie wie, jak ligandy leżą względem siebie. Opisuje, jak linker
sam układa się w przestrzeni (a więc też rozstaw i kierunek jego końców). Wartość wylicza się ze złotego linkera, więc w treningu to podpowiedź
(jak [L_n] i [SPAN_n]); w inferencji trzeba ją podać (np. z modelu kompleksu) albo zostawić [DIST_AUTO] / [ANG_AUTO] / [SHAPE_AUTO].

Wynik jest zapisywany w pliku podręcznym (data.linker_geometry.cache w config.yaml, domyślnie DATASETS/linker_geometry.csv) i liczony tylko dla linkerów,
których w nim jeszcze nie ma, więc kolejne uruchomienia prepare_finetune_data są szybkie.

Uruchomienie samodzielnie (z korzenia projektu; Linux/WSL, bo limit czasu na cząsteczkę używa SIGALRM):
    python -m protac_link.data.linker_geometry --smiles "*CCOCCN(*)C"
    python -m protac_link.data.linker_geometry          (wszystkie linkery z DATASETS/finetune_dataset_1d.csv)
"""
import argparse
import os
import signal
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdDistGeom, rdMolDescriptors
from tqdm import tqdm

from protac_link.common.config import abspath, load_config

RDLogger.DisableLog("rdApp.*")
N_CONF = 20            # konformerów na linker
SEED = 42
TIME_LIMIT_S = 30      # zapasowy limit (SIGALRM); NIE przerywa kodu C++ RDKit, więc głównym zabezpieczeniem jest EMBED_TIMEOUT_S
EMBED_TIMEOUT_S = 3    # limit RDKit (params.timeout) na osadzanie konformerów JEDNEGO linkera: ok. 0,13% linkerów (bicykliczne cukry ze stereocentrami) wisiało
                       # minutami i blokowało rdzeń, a z nim całą partię puli procesów; po limicie dostają tokeny neutralne
MIN_CONF_ON_TIMEOUT = 3  # po przekroczeniu limitu wynik z mniej niż tylu konformerów jest odrzucany (sztywny linker ma legalnie 1 konformer, ale bez timeoutu)
NPR_CONFS = 10         # momenty bezwładności liczymy na tylu pierwszych konformerach (wystarcza i jest szybciej)
COLUMNS = ["dist_med", "dist_min", "dist_max", "ang_med", "npr1", "npr2", "n_conf"]


class _Timeout(Exception):
    pass


def _on_alarm(signum, frame):
    raise _Timeout()


def _init():
    if hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, _on_alarm)


def _capped(smiles):
    """(cząsteczka z czapkami C i wodorami, indeksy czapek, indeksy atomów linkera przy czapkach) albo None."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    dummies = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) != 2:
        return None
    anchors = []
    for i in dummies:
        nbrs = [n.GetIdx() for n in mol.GetAtomWithIdx(i).GetNeighbors()]
        if len(nbrs) != 1:
            return None
        anchors.append(nbrs[0])
    rw = Chem.RWMol(mol)
    for i in dummies:
        a = rw.GetAtomWithIdx(i)
        a.SetAtomicNum(6)
        a.SetIsotope(0)
        a.SetAtomMapNum(0)
        a.SetNoImplicit(False)
        a.SetNumExplicitHs(0)
    capped = rw.GetMol()
    try:
        Chem.SanitizeMol(capped)
    except Exception:
        return None
    return Chem.AddHs(capped), dummies, anchors      # AddHs dopisuje wodory na końcu: indeksy atomów się nie zmieniają


def geometry_of(smiles, n_conf=N_CONF, seed=SEED):
    """Słownik cech z COLUMNS dla jednego linkera; NaN, gdy nie da się wygenerować konformerów."""
    nan = {c: float("nan") for c in COLUMNS}
    prepared = _capped(smiles)
    if prepared is None:
        return nan
    mol, dummies, anchors = prepared
    params = rdDistGeom.ETKDGv3()
    params.randomSeed = seed
    params.pruneRmsThresh = 0.3
    params.numThreads = 1
    params.timeout = EMBED_TIMEOUT_S
    t0 = time.time()
    cids = list(rdDistGeom.EmbedMultipleConfs(mol, n_conf, params))
    if not cids and time.time() - t0 < EMBED_TIMEOUT_S:
        params.useRandomCoords = True               # trudne pierścienie: druga próba z losowymi współrzędnymi startowymi
        t0 = time.time()
        cids = list(rdDistGeom.EmbedMultipleConfs(mol, n_conf, params))
    if not cids or (time.time() - t0 >= 0.9 * EMBED_TIMEOUT_S and len(cids) < MIN_CONF_ON_TIMEOUT):
        return nan                                  # nieudane osadzanie albo timeout z garścią konformerów: token neutralny
    dist, ang = [], []
    for cid in cids:
        pos = mol.GetConformer(cid).GetPositions()
        p1, p2 = pos[dummies[0]], pos[dummies[1]]
        dist.append(float(np.linalg.norm(p1 - p2)))
        v1, v2 = p1 - pos[anchors[0]], p2 - pos[anchors[1]]
        cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
        ang.append(float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))))
    heavy = Chem.RemoveHs(mol)                      # konformery zostają; momenty liczymy na atomach ciężkich (z czapkami)
    n1 = [rdMolDescriptors.CalcNPR1(heavy, confId=c) for c in cids[:NPR_CONFS]]
    n2 = [rdMolDescriptors.CalcNPR2(heavy, confId=c) for c in cids[:NPR_CONFS]]
    return {"dist_med": float(np.median(dist)), "dist_min": float(np.min(dist)), "dist_max": float(np.max(dist)),
            "ang_med": float(np.median(ang)), "npr1": float(np.mean(n1)), "npr2": float(np.mean(n2)), "n_conf": len(cids)}


def _work(smiles):
    if hasattr(signal, "SIGALRM"):
        signal.alarm(TIME_LIMIT_S)
    try:
        return smiles, geometry_of(smiles)
    except _Timeout:
        return smiles, {c: float("nan") for c in COLUMNS}
    except Exception:                               # pojedynczy zły linker nie może przerwać całości
        return smiles, {c: float("nan") for c in COLUMNS}
    finally:
        if hasattr(signal, "SIGALRM"):
            signal.alarm(0)


def compute_geometry(smiles_list, procs=1):
    """DataFrame (indeks = SMILES linkera, kolumny COLUMNS) dla listy unikalnych linkerów."""
    smiles_list = list(dict.fromkeys(smiles_list))
    if procs <= 1 or len(smiles_list) < 50:
        _init()
        res = [_work(s) for s in tqdm(smiles_list, desc="Geometria linkerów", unit="linker")]
    else:
        with Pool(procs, initializer=_init) as pool:
            res = list(tqdm(pool.imap_unordered(_work, smiles_list, chunksize=8), total=len(smiles_list),
                            desc="Geometria linkerów", unit="linker"))
    return pd.DataFrame([r for _, r in res], index=[s for s, _ in res], columns=COLUMNS)


def get_geometry(smiles_list, cache_path, procs=1, batch=50_000):
    """
    Geometria dla podanych linkerów: bierze z pliku podręcznego, resztę liczy i dopisuje do niego. Zwraca DataFrame z indeksem = SMILES.
    Liczenie idzie partiami po `batch` linkerów i po każdej partii zapisuje plik podręczny, więc przerwane liczenie (np. ~1 mln linkerów
    pretrainingu) nie traci wykonanej pracy: kolejne uruchomienie liczy tylko brakujące.
    """
    smiles_list = list(dict.fromkeys(s for s in smiles_list if isinstance(s, str)))
    cache = pd.read_csv(cache_path, index_col="linker") if os.path.exists(cache_path) else pd.DataFrame(columns=COLUMNS)
    known = set(cache.index)
    missing = [s for s in smiles_list if s not in known]
    print(f"Geometria linkerów: {len(smiles_list) - len(missing)} z pliku podręcznego, do policzenia {len(missing)} ({cache_path}).")
    ok = 0
    for i in range(0, len(missing), batch):
        new = compute_geometry(missing[i:i + batch], procs)
        cache = pd.concat([cache, new]) if len(cache) else new
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        cache.rename_axis("linker").to_csv(cache_path)
        ok += int(new["dist_med"].notna().sum())
    if missing:
        print(f"  konformery udały się dla {ok}/{len(missing)} nowych linkerów.")
    return cache.reindex(smiles_list)


def lookup_geometry(smiles_list, cache_path=None, procs=1):
    """
    Geometria dla listy linkerów BEZ zapisu do pliku podręcznego (inferencja nie ma zmieniać cache): wartości z cache, brakujące liczone w pamięci.
    Zwraca DataFrame z indeksem = SMILES i kolumnami z COLUMNS (NaN, gdy konformery się nie udały).
    """
    smiles_list = list(dict.fromkeys(s for s in smiles_list if isinstance(s, str)))
    out = pd.DataFrame(np.nan, index=smiles_list, columns=COLUMNS)
    if cache_path and os.path.exists(cache_path):
        out = pd.read_csv(cache_path, index_col="linker").reindex(smiles_list)[COLUMNS]
    missing = [s for s, v in zip(smiles_list, out["dist_med"]) if pd.isna(v)]
    if missing:
        new = compute_geometry(missing, procs)
        out.loc[new.index, COLUMNS] = new[COLUMNS].to_numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smiles", nargs="+", help="linkery do policzenia (SMILES z dwoma '*'); wynik na ekran, bez zapisu")
    ap.add_argument("--procs", type=int, default=0)
    a = ap.parse_args()
    cfg = load_config()["data"]
    procs = a.procs or cfg.get("num_proc") or max(1, (os.cpu_count() or 2) - 2)
    if a.smiles:
        print(compute_geometry(a.smiles, 1).round(2).to_string())
        return
    from protac_link.common.protac_format import ang_class, dist_class, shape_class
    ft = pd.read_csv(abspath(cfg["output_file"]), usecols=["target"])
    cache = abspath(cfg.get("linker_geometry", {}).get("cache", "DATASETS/linker_geometry.csv"))
    g = get_geometry(ft["target"].tolist(), cache, procs)
    print(g.describe().round(2).to_string())
    print("odległość:", pd.Series([dist_class(v) for v in g["dist_med"]]).value_counts().to_dict())
    print("kąt:", pd.Series([ang_class(v) for v in g["ang_med"]]).value_counts().to_dict())
    print("kształt:", pd.Series([shape_class(a, b) for a, b in zip(g["npr1"], g["npr2"])]).value_counts().to_dict())


if __name__ == "__main__":
    main()
