"""
Porównanie rozkładów pretrainingu (ChEMBL) i fine-tuningu (bazy PROTAC): długość linkera i typ linkera.
Pokazuje, czy pretraining uczy się na linkerach podobnych do tych z zadania. Nie potrzebuje RDKit.
Odległość TV (total variation) = 0 oznacza identyczne rozkłady, 1 całkowicie różne.

Uruchomienie (z korzenia projektu):  python -m protac_link.analysis.compare_distributions
(domyślnie pierwsze 2 mln wierszy pretrainingu)
"""
from collections import Counter

import pandas as pd

from protac_link.common.config import abspath, load_config

N_PRETRAIN_ROWS = 2_000_000                                   # ile początkowych wierszy pretrainingu porównujemy (cały plik jest bardzo duży)
# koszyki długości linkera po 5 atomów: "1-5", "6-10", ...
LENGTH_BINS = [f"{a}-{a + 4}" for a in range(1, 31, 5)]
TYPES = ["PEG", "ALKYL", "CYCLIC", "LINEAR", "AUTO"]


def tv(a, b):
    """Odległość total variation dwóch rozkładów (słowniki kategoria -> udział): połowa sumy różnic udziałów."""
    return 0.5 * sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b))


def dist(series):
    """Ciąg wartości -> rozkład (słownik wartość -> udział w całości)."""
    c = Counter(series)
    n = sum(c.values())
    return {k: v / n for k, v in c.items()}


def show(title, dp, df, keys):
    """Wypisuje tabelę udziałów pretrainingu (dp) i fine-tuningu (df) dla kolejnych kategorii oraz odległość TV."""
    print(f"--- {title} ---\n{'wartość':>10} {'pretraining':>12} {'fine-tuning':>12} {'różnica':>9}")
    for k in keys:
        print(f"{str(k):>10} {dp.get(k, 0):12.1%} {df.get(k, 0):12.1%} {df.get(k, 0) - dp.get(k, 0):+9.1%}")
    print(f"Odległość TV: {tv(dp, df):.2f}\n")


def to_bin(x):
    """Długość linkera -> nazwa koszyka po 5 atomów (np. 7 -> \"6-10\")."""
    lo = (x - 1) // 5 * 5 + 1
    return f"{lo}-{lo + 4}"


def main():
    cfg = load_config()["data"]
    pre_path, ft_path = abspath(cfg["pretrain_data"]), abspath(cfg["output_file"].replace(".csv", "_train.csv"))
    pre = pd.read_csv(pre_path, usecols=["input"], nrows=N_PRETRAIN_ROWS)
    # z wejścia pretrainingu wyciągamy tokeny długości [L_n] i typu [LINK_x] (AUTO = brak wskazania, pomijamy w rozkładzie długości)
    tok = pre["input"].str.extract(r"^(\[L_(?:\d+|AUTO)\])\s*(\[LINK_[A-Z]+\])?")
    pre_len = tok[0].str.extract(r"(\d+)")[0].dropna().astype(int)
    pre_type = tok[1].dropna().str.replace(r"\[LINK_|\]", "", regex=True)
    ft = pd.read_csv(ft_path)                                    # fine-tuning: tylko train (val i test nie służą do dopasowywania pretrainingu)
    print(f"Pretraining: {len(pre):,} wierszy (z {pre_path}); fine-tuning train: {len(ft):,} wierszy (z {ft_path})\n")

    show("Długość linkera (atomy, koszyki po 5)", dist(pre_len.map(to_bin)), dist(ft["linker_len"].map(to_bin)), LENGTH_BINS)
    if len(pre_type):
        show("Typ linkera", dist(pre_type), dist(ft["linker_type"]), TYPES)
    else:
        print("Pretraining nie ma tokenów [LINK_x] - pomijam typ linkera.\n")

    # które długości pretraining ma najbardziej NADMIAROWE względem PROTAC-ów (kandydaci do przerzedzenia / ważenia)
    pre_d, ft_d = dist(pre_len), dist(ft["linker_len"])
    over = sorted(pre_d, key=lambda k: -pre_d[k] / max(ft_d.get(k, 1e-9), 1e-9))[:3]
    print("Wnioski:\n - TV < 0.2: pretraining jest dobrze dopasowany; 0.2-0.4: umiarkowanie; "
          "> 0.4: rozważ filtrowanie lub ważenie pretrainingu.")
    print(f" - Długości najbardziej nadreprezentowane w pretreningu względem PROTAC-ów: {over}")


if __name__ == "__main__":
    main()
