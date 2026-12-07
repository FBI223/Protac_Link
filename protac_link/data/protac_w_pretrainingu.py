"""
Sprawdza, ILE i JAKIE PROTAC-i z danych fine-tuningu są obecne w danych pretrainingu (czyli czy model widział je w pretreningu).

Pretraining powstaje z cząsteczek ChEMBL (data_prep.py), a ChEMBL zawiera też PROTAC-i. Skrypt sprawdza to na dwóch poziomach:

  POZIOM 1 (zawsze, szybki): czy PROTAC z fine-tuningu jest cząsteczką ChEMBL, z której ucięto przykłady pretrainingu.
      Porównanie pełnych cząsteczek (największy fragment, bez stereochemii). Daje też identyfikator ChEMBL.
      To jest właściwa miara "wycieku": jeśli cząsteczka jest w ChEMBL, to jej kotwice i linkery mogły trafić do pretrainingu.

  POZIOM 2 (opcja --scan-pretrain, wolniejszy): czy w samym pliku pretraining_dataset.csv jest wiersz z DOKŁADNIE tym
      rozkładem co w fine-tuningu, czyli tym samym linkerem i tą samą parą kotwic (warhead + E3, w dowolnej kolejności).
      Pretraining tnie każdą cząsteczkę w losowych miejscach (maks. kilka cięć), więc cząsteczka może być w ChEMBL, a jej
      dokładne cięcie nie - dlatego liczba z poziomu 2 jest zwykle mniejsza niż z poziomu 1. Liczba wierszy obejmuje też
      augmentację wejścia (losowe warianty SMILES kotwic), więc 1 cięcie daje zwykle 2 wiersze.
      Przefiltrowanie po linkerze porównuje zapis SMILES linkera, więc linkery z inną notacją stereochemii mogą zostać
      niewykryte (liczba jest dolnym oszacowaniem).

Uruchomienie: przyciskiem Run w PyCharm (ustawienia SCAN_PRETRAIN, MAX_ROWS... na górze pliku) albo z terminala (z korzenia):
    python -m protac_link.data.protac_w_pretrainingu                    # poziom 1 (kilka minut)
    python -m protac_link.data.protac_w_pretrainingu --scan-pretrain    # + poziom 2 (przejście po całym pretrainingu)
    python -m protac_link.data.protac_w_pretrainingu --scan-pretrain --max-rows 2000000    # szybka próba na początku pliku
Opcje: --procs N (procesy RDKit), --min-len N (ChEMBL: pomijamy SMILES krótsze niż N znaków, PROTAC-i są długie),
       --show N (ile przykładów wypisać), --exclude-splits val test (dla których splitów zapisać listę ID ChEMBL do wykluczenia).

Wyniki w DATASETS/stats/:
    protac_w_pretrainingu.csv         każdy PROTAC z fine-tuningu + kolumny in_chembl, chembl_id, pretrain_rows
    protac_w_pretrainingu_split.csv   podsumowanie wg splitu (train/val/test) i wg bazy źródłowej
    chembl_id_do_wykluczenia.txt      identyfikatory ChEMBL PROTAC-ów z wybranych splitów (do filtra w data_prep.py)
"""
import argparse
import os
from collections import Counter
from functools import lru_cache
from multiprocessing import Pool

import pandas as pd
from rdkit import RDLogger
from tqdm import tqdm

from protac_link.common.chem import largest_fragment, mol_or_none, no_stereo
from protac_link.common.config import abspath, load_config
from protac_link.common.protac_format import split_input

RDLogger.DisableLog("rdApp.*")

# ----------------------------------------------------------------------
# USTAWIENIA (uruchomienie przyciskiem Run w PyCharm; te same opcje działają też jako flagi w terminalu)
# ----------------------------------------------------------------------
SCAN_PRETRAIN = False          # True = poziom 2: szukaj dokładnych cięć w pretraining_dataset.csv (przejście po całym pliku, wolne)
MAX_ROWS = 0                   # przy SCAN_PRETRAIN: przerwij po tylu wierszach pliku (0 = cały plik; np. 2_000_000 = szybka próba)
PROCS = 6                      # procesy RDKit przy porównaniu z ChEMBL
MIN_LEN = 40                   # ChEMBL: pomijaj SMILES krótsze niż tyle znaków (PROTAC-i są duże)
SHOW = 15                      # ile przykładowych PROTAC-ów wypisać (najpierw z val i test)
EXCLUDE_SPLITS = ["val", "test"]   # dla jakich splitów zapisać ID ChEMBL do wykluczenia z pretrainingu


@lru_cache(maxsize=2_000_000)
def _key(smiles):
    """Klucz porównawczy cząsteczki: kanoniczny SMILES największego fragmentu, bez stereochemii (None, gdy SMILES zły)."""
    mol = mol_or_none(smiles)
    return no_stereo(largest_fragment(mol)) if mol is not None else None


def _chembl_key(item):
    """(chembl_id, smiles) -> (klucz cząsteczki, chembl_id); wywoływane w procesach roboczych Poola."""
    chembl_id, smiles = item
    return _key(smiles), chembl_id


# ----------------------------------------------------------------------
# Wczytanie fine-tuningu
# ----------------------------------------------------------------------
def load_finetune(cfg):
    """Cały zbiór fine-tuningu (train+val+test) z kolumnami: protac_smiles, split, source, warhead, e3, linker, klucze."""
    df = pd.read_csv(abspath(cfg["data"]["output_file"]))
    parts = [split_input(x) for x in df["input"]]                # (tokeny sterujące, warhead, E3) z wejścia modelu
    df["warhead"] = [p[1] for p in parts]
    df["e3"] = [p[2] for p in parts]
    df["linker"] = df["target"]
    df["protac_key"] = [_key(s) for s in df["protac_smiles"]]
    # klucz rozkładu: ten sam linker + ta sama para kotwic (kolejność kotwic bez znaczenia), tak jak w wierszach pretrainingu
    df["cut_key"] = [(frozenset((_key(w), _key(e))), _key(l)) for w, e, l in zip(df["warhead"], df["e3"], df["linker"])]
    return df


# ----------------------------------------------------------------------
# Poziom 1: cząsteczki ChEMBL
# ----------------------------------------------------------------------
def find_in_chembl(raw_path, wanted, procs, min_len):
    """Zwraca słownik {klucz PROTAC-a: chembl_id} dla PROTAC-ów z `wanted` znalezionych w ChEMBL."""
    chembl = pd.read_csv(raw_path, sep="\t", compression="gzip", usecols=["chembl_id", "canonical_smiles"])
    chembl = chembl.dropna().drop_duplicates("canonical_smiles")
    items = [(i, s) for i, s in zip(chembl["chembl_id"], chembl["canonical_smiles"]) if len(s) >= min_len]
    print(f"ChEMBL: {len(chembl):,} cząsteczek, do porównania {len(items):,} (SMILES >= {min_len} znaków), procesów: {procs}")
    found = {}
    with Pool(procs) as pool:
        for key, chembl_id in tqdm(pool.imap_unordered(_chembl_key, items, chunksize=2000), total=len(items),
                                   desc="ChEMBL", unit="cz."):
            if key in wanted and key not in found:
                found[key] = chembl_id
    return found


# ----------------------------------------------------------------------
# Poziom 2: wiersze pliku pretrainingu
# ----------------------------------------------------------------------
def scan_pretraining(path, cut_keys, linker_strings, chunk, max_rows):
    """Liczy wiersze pretrainingu zgodne z rozkładem (linker + para kotwic) PROTAC-ów z fine-tuningu: {cut_key: liczba}."""
    counts, rows_seen = Counter(), 0
    for df in tqdm(pd.read_csv(path, chunksize=chunk), desc="pretraining", unit="paczka"):
        rows_seen += len(df)
        sub = df[df["target"].isin(linker_strings)]                # tani filtr po zapisie linkera; RDKit tylko dla reszty
        for inp, tgt in zip(sub["input"], sub["target"]):
            _, a1, a2 = split_input(inp)
            key = (frozenset((_key(a1), _key(a2))), _key(tgt))
            if key in cut_keys:
                counts[key] += 1
        if max_rows and rows_seen >= max_rows:
            print(f"Przerwano po {rows_seen:,} wierszach (--max-rows).")
            break
    print(f"Przejrzano {rows_seen:,} wierszy pretrainingu.")
    return counts


# ----------------------------------------------------------------------
def summarize(df, scanned):
    """Tabele: ile PROTAC-ów (i jaki odsetek) jest w ChEMBL, osobno dla splitów i baz; opcjonalnie wiersze pretrainingu."""
    def table(by):
        g = df.groupby(by)
        out = pd.DataFrame({"protaci": g.size(), "w_chembl": g["in_chembl"].sum()})
        out["w_chembl_%"] = (100 * out["w_chembl"] / out["protaci"]).round(1)
        if scanned:
            out["z_cieciem_w_pretrainingu"] = g["pretrain_rows"].apply(lambda s: int((s > 0).sum()))
            out["wiersze_pretrainingu"] = g["pretrain_rows"].sum()
        return out
    by_split, by_source = table("split"), table("source")
    by_split.insert(0, "grupa", "split")
    by_source.insert(0, "grupa", "baza")
    total = pd.DataFrame([{"grupa": "razem", "protaci": len(df), "w_chembl": int(df["in_chembl"].sum()),
                           "w_chembl_%": round(100 * df["in_chembl"].mean(), 1),
                           **({"z_cieciem_w_pretrainingu": int((df["pretrain_rows"] > 0).sum()),
                               "wiersze_pretrainingu": int(df["pretrain_rows"].sum())} if scanned else {})}], index=["wszystkie"])
    return pd.concat([by_split, by_source, total])


def main():
    ap = argparse.ArgumentParser(description="Które PROTAC-i z fine-tuningu są w danych pretrainingu (ChEMBL).")
    ap.add_argument("--scan-pretrain", action="store_true", default=SCAN_PRETRAIN, help="dodatkowo szukaj dokładnych cięć w pretraining_dataset.csv (wolne)")
    ap.add_argument("--max-rows", type=int, default=MAX_ROWS, help="przy --scan-pretrain: przerwij po tylu wierszach (0 = cały plik)")
    ap.add_argument("--chunk", type=int, default=500_000, help="rozmiar paczki przy czytaniu pretrainingu")
    ap.add_argument("--procs", type=int, default=PROCS, help="liczba procesów do porównania z ChEMBL")
    ap.add_argument("--min-len", type=int, default=MIN_LEN, help="pomijaj SMILES ChEMBL krótsze niż tyle znaków (PROTAC-i są duże)")
    ap.add_argument("--show", type=int, default=SHOW, help="ile przykładowych PROTAC-ów wypisać")
    ap.add_argument("--exclude-splits", nargs="*", default=EXCLUDE_SPLITS,
                    help="dla jakich splitów zapisać identyfikatory ChEMBL do wykluczenia z pretrainingu")
    a = ap.parse_args()

    cfg = load_config()
    out_dir = os.path.join(abspath("DATASETS"), "stats")
    os.makedirs(out_dir, exist_ok=True)

    df = load_finetune(cfg)
    print(f"Fine-tuning: {len(df):,} PROTAC-ów (train {int((df['split'] == 'train').sum()):,}, "
          f"val {int((df['split'] == 'val').sum()):,}, test {int((df['split'] == 'test').sum()):,})")

    # Poziom 1: czy PROTAC jest cząsteczką ChEMBL
    found = find_in_chembl(abspath(cfg["data"]["raw_chembl"]), set(df["protac_key"].dropna()), a.procs, a.min_len)
    df["in_chembl"] = df["protac_key"].isin(found)
    df["chembl_id"] = df["protac_key"].map(found)

    # Poziom 2: czy dokładne cięcie jest w pliku pretrainingu
    if a.scan_pretrain:
        in_chembl_cuts = set(df.loc[df["in_chembl"], "cut_key"])    # szukamy tylko cięć PROTAC-ów, które w ogóle są w ChEMBL
        linker_strings = set(df.loc[df["in_chembl"], "linker"]) | {k[1] for k in in_chembl_cuts}
        counts = scan_pretraining(abspath(cfg["data"]["pretrain_data"]), in_chembl_cuts, linker_strings, a.chunk, a.max_rows)
        df["pretrain_rows"] = df["cut_key"].map(counts).fillna(0).astype(int)

    scanned = a.scan_pretrain
    cols = ["protac_smiles", "split", "source", "target_name", "target_uniprot", "e3_class", "warhead_type",
            "linker_len", "linker_type", "in_chembl", "chembl_id"] + (["pretrain_rows"] if scanned else [])
    df[[c for c in cols if c in df.columns]].to_csv(os.path.join(out_dir, "protac_w_pretrainingu.csv"), index=False)

    summary = summarize(df, scanned)
    summary.to_csv(os.path.join(out_dir, "protac_w_pretrainingu_split.csv"))
    print("\n" + summary.to_string())

    # lista identyfikatorów do wykluczenia z pretrainingu (np. filtr w data_prep.py)
    ex = df[df["in_chembl"] & df["split"].isin(a.exclude_splits)]["chembl_id"].dropna().drop_duplicates()
    with open(os.path.join(out_dir, "chembl_id_do_wykluczenia.txt"), "w") as f:
        f.write("\n".join(ex) + "\n")
    print(f"\nID ChEMBL do wykluczenia ({', '.join(a.exclude_splits)}): {len(ex):,} -> chembl_id_do_wykluczenia.txt")

    hit = df[df["in_chembl"]]
    hit = hit.assign(_ord=hit["split"].map({"test": 0, "val": 1, "train": 2})).sort_values("_ord", kind="stable")   # najpierw test i val
    if len(hit):
        print(f"\nPrzykładowe PROTAC-i obecne w ChEMBL (z {len(hit):,}):")
        show = ["chembl_id", "split", "source", "target_name"] + (["pretrain_rows"] if scanned else [])
        print(hit[show].head(a.show).to_string(index=False))
    print(f"\nPełna lista: {os.path.join(out_dir, 'protac_w_pretrainingu.csv')}")


if __name__ == "__main__":
    main()
