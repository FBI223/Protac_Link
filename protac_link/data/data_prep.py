"""
Pretraining: cięcie cząsteczek ChEMBL na przykłady "dwie kotwice -> linker" (symulacja PROTAC-a bez wiedzy o PROTAC-ach).

Każdą cząsteczkę tniemy w 2 miejscach (pojedyncze niepierścieniowe wiązania) na 3 fragmenty: kotwica1 - linker - kotwica2.
Wynik: DATASETS/pretraining_dataset.csv z kolumnami `input`, `target`:
    input : [L_n] [LINK_x] [SPAN_n] kotwica1* <SEP> kotwica2*        target: *linker*  (dwa punkty przyłączenia '*')
[SPAN_n] = liczba wiązań między punktami przyłączenia (linker_span); typy linkera są ważone (data.linker_type_weights, patrz niżej).
Długość linkera = liczba ciężkich atomów bez '*' (tak samo jak w prepare_finetune_data.py). Augmentacja dotyczy tylko
WEJŚCIA (losowe warianty SMILES kotwic); target jest zawsze kanoniczny.

Opcjonalnie WYKLUCZA z ChEMBL cząsteczki identyczne z PROTAC-ami z baz fine-tuningu (config.yaml -> data.datasets), żeby
pretraining nie widział cząsteczek, które potem są w train/val/test fine-tuningu (wyciek). DOMYŚLNIE WŁĄCZONE.
Sterowanie: `data.exclude` w config.yaml (none | exact | like) albo flaga --exclude (ma pierwszeństwo). Wymaga wcześniej wykonanego convert_databases (DATASETS/unified/*.csv).
Znalezione i usunięte cząsteczki są zapisywane do DATASETS/stats/pretrain_wykluczone_protaci.txt.

Uruchomienie (z korzenia projektu; ok. 20 min na 30 procesach):
    python -m protac_link.data.data_prep                # wg config.yaml (data.exclude, domyślnie "like")
    python -m protac_link.data.data_prep --exclude none # bez wykluczania (np. do porównania); exact = tylko identyczne z PROTAC-ami z baz
UWAGA: wynik nadpisuje DATASETS/pretraining_dataset.csv, a zmiana pretrainingu wymaga ponownego tokenizera i pretrainingu.
"""
import argparse
import os
import random
from itertools import combinations
from multiprocessing import Pool

import pandas as pd
from rdkit import Chem
from tqdm import tqdm

from protac_link.common.chem import SINGLE_ACYCLIC, largest_fragment, mol_or_none, n_dummies, no_stereo
from protac_link.common.config import abspath, load_config
from protac_link.common.protac_format import build_input, e3_class_mol, linker_span, linker_type

# Parametry czytane na poziomie modułu, żeby widziały je wszystkie procesy Pool.
_CFG = load_config()["data"]
NUM_AUG = _CFG.get("num_augmentations", 1)                # ile LOSOWYCH wariantów wejścia (oprócz kanonicznego)
MAX_COMBOS = _CFG.get("max_combos_per_molecule", 10)       # ile POPRAWNYCH cięć na cząsteczkę
MAX_TRIES = _CFG.get("max_tries_per_molecule", 100)        # ile losowych par wiązań maksymalnie sprawdzić
MIN_MOL_ATOMS = _CFG.get("min_mol_atoms", 25)              # min. liczba ciężkich atomów całej cząsteczki
MIN_ANCHOR_ATOMS = _CFG.get("min_anchor_atoms", 8)         # min. rozmiar kotwicy
MIN_LINKER_ATOMS = _CFG.get("min_linker_atoms", 4)
MAX_LINKER_ATOMS = _CFG.get("max_linker_atoms", 30)
TOKEN_DROPOUT_ALL = float(_CFG.get("token_dropout_all", 0.25))   # ułamek wierszy, w których WSZYSTKIE tokeny są neutralne naraz
TOKEN_DROPOUT = float(_CFG.get("token_dropout", 0.1))          # ułamek wierszy z [LINK_AUTO] i (osobno) z [L_AUTO]: model uczy się też bez wskazania
EXCLUDE = _CFG.get("exclude", "none")                          # none | exact | like: wykluczanie PROTAC-ów z baz z ChEMBL (flaga --exclude nadpisuje)
TYPE_WEIGHTS = {k: float(v) for k, v in (_CFG.get("linker_type_weights") or {}).items()}   # waga typu linkera: > 1 = więcej wariantów SMILES cięcia, < 1 = losowo pomijane cięcia
LIKE_MIN_ATOMS = 40                                            # tryb "like": min. liczba ciężkich atomów cząsteczki "podobnej do PROTAC-a"


def slice_molecule(smiles):
    """Zwraca listę wierszy CSV 'input,target\\n' dla jednej cząsteczki (może być pusta)."""
    mol = mol_or_none(smiles)
    if mol is None:
        return []
    mol = largest_fragment(mol)
    if mol.GetNumHeavyAtoms() < MIN_MOL_ATOMS:
        return []
    bonds = [mol.GetBondBetweenAtoms(a, b).GetIdx() for a, b in mol.GetSubstructMatches(SINGLE_ACYCLIC)]
    if len(bonds) < 2:
        return []

    # Losowa para wiązań przechodzi filtry rozmiaru tylko w ok. 10-30% przypadków, więc próbujemy kolejne pary,
    # aż zbierzemy MAX_COMBOS poprawnych cięć (albo skończy się limit prób).
    combos = list(combinations(bonds, 2))
    combos = random.sample(combos, min(len(combos), MAX_TRIES))

    rows, accepted = [], 0
    for b1, b2 in combos:
        if accepted >= MAX_COMBOS:
            break
        frags = Chem.GetMolFrags(Chem.FragmentOnBonds(mol, [b1, b2], dummyLabels=[(0, 0), (0, 0)]), asMols=True)
        linkers = [f for f in frags if n_dummies(f) == 2]
        anchors = [f for f in frags if n_dummies(f) == 1]
        if len(frags) != 3 or len(linkers) != 1 or len(anchors) != 2:
            continue
        linker = linkers[0]
        length = linker.GetNumHeavyAtoms()
        if not (MIN_LINKER_ATOMS <= length <= MAX_LINKER_ATOMS):
            continue
        if any(a.GetNumHeavyAtoms() < MIN_ANCHOR_ATOMS for a in anchors):
            continue

        random.shuffle(anchors)  # kolejność kotwic nie może zależeć od numeracji atomów
        target = Chem.MolToSmiles(linker)
        link_cls = linker_type(target)
        # Ważenie typów: ChEMBL ma za mało linkerów PEG/ALKYL, a za dużo LINEAR w porównaniu z bazami PROTAC. Waga w < 1 losowo
        # pomija cięcia danego typu; w > 1 dodaje (w - 1) kolejnych losowych zapisów SMILES kotwic tego samego cięcia (inne wejście, ten sam target).
        w = TYPE_WEIGHTS.get(link_cls, 1.0)
        if w < 1.0 and random.random() > w:
            continue
        n_extra = (int(w) - 1 + int(random.random() < w - int(w))) if w > 1.0 else 0
        span = linker_span(target)
        variants = [[Chem.MolToSmiles(a) for a in anchors]]
        variants += [[Chem.MolToSmiles(a, canonical=False, doRandom=True) for a in anchors] for _ in range(NUM_AUG + n_extra)]
        for a1, a2 in dict.fromkeys(map(tuple, variants)):  # bez duplikatów
            if random.random() < TOKEN_DROPOUT_ALL:
                link, length_token, span_token = "AUTO", "AUTO", "AUTO"
            else:
                link = "AUTO" if random.random() < TOKEN_DROPOUT else link_cls
                length_token = "AUTO" if random.random() < TOKEN_DROPOUT else None
                span_token = "AUTO" if random.random() < TOKEN_DROPOUT else span
            rows.append(build_input(length, a1, a2, link_type=link, length_token=length_token, span=span_token) + f",{target}\n")
        accepted += 1
    return rows


# ----------------------------------------------------------------------
# Wykluczanie PROTAC-ów z baz fine-tuningu
# ----------------------------------------------------------------------
_PROTAC_KEYS = frozenset()   # klucze PROTAC-ów z baz (ustawiane w procesach roboczych przez _init_exclude)


def _key(smiles):
    """Klucz porównawczy cząsteczki: kanoniczny SMILES największego fragmentu bez stereochemii (None, gdy SMILES zły)."""
    mol = mol_or_none(smiles)
    return no_stereo(largest_fragment(mol)) if mol is not None else None


_LIKE_MIN = 0                # >0 = dodatkowo usuwaj cząsteczki z motywem ligandu E3 (glutarimid/hydroksyprolina) i tylu+ atomami


def _init_exclude(keys, like_min_atoms=0):
    global _PROTAC_KEYS, _LIKE_MIN
    _PROTAC_KEYS, _LIKE_MIN = keys, like_min_atoms


def _is_protac(smiles):
    """True, gdy cząsteczka ChEMBL jest PROTAC-iem z baz albo (opcja) wygląda jak PROTAC: ma motyw ligandu E3 i jest duża."""
    mol = mol_or_none(smiles)
    if mol is None:
        return False
    mol = largest_fragment(mol)
    if no_stereo(mol) in _PROTAC_KEYS:
        return True
    return _LIKE_MIN > 0 and mol.GetNumHeavyAtoms() >= _LIKE_MIN and e3_class_mol(mol) != "OTHER"


def load_protac_keys():
    """Zbiór kluczy wszystkich PROTAC-ów z baz fine-tuningu (data.datasets w config.yaml; kolumna protac_smiles)."""
    keys = set()
    for rel in _CFG.get("datasets", []):
        path = abspath(rel)
        if not os.path.exists(path):
            print(f"  UWAGA: brak {rel} - pomijam (uruchom najpierw convert_databases).")
            continue
        keys.update(_key(s) for s in pd.read_csv(path, usecols=["protac_smiles"])["protac_smiles"].dropna().unique())
    keys.discard(None)
    if not keys:
        raise SystemExit("Wykluczanie PROTAC-ów: brak PROTAC-ów z baz (DATASETS/unified/*.csv). Uruchom convert_databases.")
    return keys


def drop_protacs(smiles_list, procs, like_min_atoms=0):
    """Usuwa z listy cząsteczki ChEMBL identyczne z PROTAC-ami z baz. Zwraca (lista bez PROTAC-ów, usunięte SMILES)."""
    keys = load_protac_keys()
    # PROTAC-i są duże: SMILES krótszy niż najkrótszy PROTAC z baz (z marginesem na różnice zapisu) nie wymaga sprawdzania
    min_len = max(1, min(len(k) for k in keys) - 10)
    if like_min_atoms:
        min_len = min(min_len, like_min_atoms)          # cząsteczka z >= N atomami ma co najmniej tyle znaków SMILES
    candidates = [s for s in smiles_list if len(s) >= min_len]
    print(f"Wykluczanie PROTAC-ów: {len(keys):,} PROTAC-ów z baz, do sprawdzenia {len(candidates):,} cząsteczek ChEMBL (SMILES >= {min_len} znaków).")
    with Pool(procs, initializer=_init_exclude, initargs=(frozenset(keys), like_min_atoms)) as pool:
        flags = list(tqdm(pool.imap(_is_protac, candidates, chunksize=2000), total=len(candidates), desc="Wykluczanie", unit="cz."))
    dropped = {s for s, f in zip(candidates, flags) if f}
    return [s for s in smiles_list if s not in dropped], sorted(dropped)


def _seed_worker():
    random.seed()  # każdy proces losuje niezależnie (po fork dziedziczyłby ten sam stan generatora)


def process_chunk(chunk):
    return [row for smiles in chunk for row in slice_molecule(smiles)]


def main():
    ap = argparse.ArgumentParser(description="Pretraining: cięcie ChEMBL na przykłady kotwica-linker-kotwica.")
    ap.add_argument("--exclude", choices=["none", "exact", "like"], default=None,
                    help="wykluczanie PROTAC-ów z ChEMBL: none, exact (identyczne z bazami) albo like (exact + podobne); domyślnie data.exclude z config.yaml")
    args = ap.parse_args()
    exclude = EXCLUDE if args.exclude is None else args.exclude                              # flaga > config
    if exclude not in ("none", "exact", "like"):
        raise SystemExit(f"data.exclude musi być none, exact albo like (jest: {exclude!r}).")
    raw_path, out_path = abspath(_CFG["raw_chembl"]), abspath(_CFG["pretrain_data"])
    procs = _CFG.get("num_proc", 30)
    print(f"Plik źródłowy: {raw_path}\nnum_augmentations={NUM_AUG}, max_combos={MAX_COMBOS}, min_mol={MIN_MOL_ATOMS}, "
          f"min_anchor={MIN_ANCHOR_ATOMS}, linker={MIN_LINKER_ATOMS}-{MAX_LINKER_ATOMS}")

    smiles_list = (pd.read_csv(raw_path, sep="\t", compression="gzip", usecols=["canonical_smiles"])
                   ["canonical_smiles"].dropna().drop_duplicates().tolist())
    print(f"Wczytano {len(smiles_list):,} unikalnych cząsteczek z ChEMBL.")

    print(f"Wykluczanie PROTAC-ów z baz: tryb '{exclude}'")
    if exclude != "none":
        smiles_list, dropped = drop_protacs(smiles_list, procs, LIKE_MIN_ATOMS if exclude == "like" else 0)
        report = os.path.join(abspath("DATASETS"), "stats", "pretrain_wykluczone_protaci.txt")
        os.makedirs(os.path.dirname(report), exist_ok=True)
        with open(report, "w") as f:
            f.write(os.linesep.join(dropped) + os.linesep)
        print(f"Wykluczono {len(dropped):,} cząsteczek (lista: {report}); zostaje {len(smiles_list):,}.")

    chunk_size = 2000
    chunks = [smiles_list[i:i + chunk_size] for i in range(0, len(smiles_list), chunk_size)]
    print(f"{len(chunks)} paczek, start cięcia na {procs} procesach...")

    n_rows = 0
    with open(out_path, "w") as f, Pool(procs, initializer=_seed_worker) as pool:
        f.write("input,target\n")
        for result in tqdm(pool.imap_unordered(process_chunk, chunks), total=len(chunks), desc="Cięcie ChEMBL", unit="paczka"):
            f.writelines(result)
            n_rows += len(result)
    print(f"\nGotowe: {n_rows:,} wierszy zapisano do {out_path}")


if __name__ == "__main__":
    main()
