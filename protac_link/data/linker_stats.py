"""
Statystyki linkerów ze WSZYSTKICH baz po konwersji (DATASETS/unified/*.csv): rozkład typów wg reguł z protac_format.py,
najczęstsze motywy chemiczne, długości i najczęstsze linkery. Służy do ustalania reguł typu linkera na danych, nie na intuicji:
 - klasa poniżej ~5% danych jest za rzadka, żeby model nauczył się jej tokenu (połącz ją z inną),
 - motyw, który występuje często i nie ma swojej klasy, jest kandydatem na nową klasę.

Uruchomienie (z korzenia projektu):  python -m protac_link.data.linker_stats
"""
import glob
import os
from collections import Counter

import pandas as pd
from rdkit import Chem

from protac_link.common.config import abspath, load_config
from protac_link.common.protac_format import linker_type

MOTIFS = {
    "PEG (-CH2CH2-O-)": "[CH2;!R][CH2;!R][OX2;!R]",
    "łańcuch >=3 CH2": "[CH2;!R][CH2;!R][CH2;!R]",
    "łańcuch >=6 CH2": "[CH2;!R]" * 6,
    "amid": "C(=O)[NX3]",
    "amina trzeciorzędowa": "[NX3;H0;!$(NC=O)]([#6])([#6])[#6]",
    "amina drugorzędowa": "[NX3;H1;!$(NC=O)]([#6])[#6]",
    "eter": "[OX2]([#6])[#6]",
    "piperazyna": "N1CCNCC1",
    "piperydyna": "N1CCCCC1",
    "pierścień aromatyczny": "a1aaaaa1",
    "triazol": "c1cnnn1",
    "alkin": "C#C",
    "wiązanie podwójne C=C": "C=C",
    "spiro/mostek (pierścień zlewany)": "[R2]",
    "halogen": "[F,Cl,Br,I]",
}


def main():
    root = abspath(load_config()["data"].get("databases_root", "DATASETS"))
    files = sorted(glob.glob(os.path.join(root, "unified", "*.csv")))
    if not files:
        raise SystemExit("Brak DATASETS/unified/*.csv - najpierw uruchom convert_databases.py")

    # wszystkie bazy w jednej tabeli (kolumna db = nazwa pliku); ten sam PROTAC z kilku baz liczymy raz
    df = pd.concat([pd.read_csv(f).assign(db=os.path.basename(f)[:-4]) for f in files], ignore_index=True)
    df = df.drop_duplicates("protac_smiles")
    df["mol"] = df["linker_smiles"].map(Chem.MolFromSmiles)
    df = df[df["mol"].notna()].copy()
    df["n"] = df["mol"].map(lambda m: m.GetNumHeavyAtoms())   # RDKit nie liczy '*' jako ciężkich atomów = długość linkera jak w [L_n]
    df["type"] = df["linker_smiles"].map(linker_type)
    print(f"Unikalnych PROTAC-ów z linkerem: {len(df):,} (bazy: {', '.join(sorted(df['db'].unique()))})\n")

    # 1) rozkład typów linkera; klasa < 5% jest za rzadka, żeby model nauczył się jej tokenu
    print("--- Typ linkera (wg reguł z protac_format.py) ---")
    for k, v in df["type"].value_counts().items():
        flag = "  <-- poniżej 5%: rozważ scalenie" if v / len(df) < 0.05 else ""
        print(f"{k:8s} {v:7d}  {v / len(df):6.1%}{flag}")
    print("\nPer baza (%):")
    print((pd.crosstab(df["db"], df["type"], normalize="index") * 100).round(1).to_string())

    print("\n--- Motywy w linkerach (% linkerów zawierających motyw) ---")
    rows = []
    # 2) jak często w linkerach występują typowe motywy chemiczne (SMARTS z listy MOTIFS na górze pliku)
    for name, sma in MOTIFS.items():
        q = Chem.MolFromSmarts(sma)
        has = df["mol"].map(lambda m: m.HasSubstructMatch(q))
        rows.append((name, has.mean(), has.sum()))
    for name, frac, n in sorted(rows, key=lambda x: -x[1]):
        print(f"{name:34s} {frac:6.1%}  ({n})")

    print("\n--- Długość linkera (atomy) ---")
    # 3) długości w koszykach po 5 atomów (długość = liczba ciężkich atomów bez '*', jak w tokenie [L_n])
    bins = pd.cut(df["n"], [0, 5, 10, 15, 20, 25, 30, 1000], labels=["1-5", "6-10", "11-15", "16-20", "21-25", "26-30", ">30"])
    print((bins.value_counts(normalize=True).sort_index() * 100).round(1).to_string())
    print("\nNajczęstsze linkery (kanoniczne):")
    for s, c in Counter(df["linker_smiles"]).most_common(10):
        print(f"{c:6d}  {linker_type(s):7s} {s}")


if __name__ == "__main__":
    main()
