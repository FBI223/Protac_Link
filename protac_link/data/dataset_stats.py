"""
Statystyki wszystkich zbiorów danych projektu w jednym raporcie: bazy PROTAC po konwersji, zbiór fine-tuningu (train/val/test),
próbka pretrainingu. Odpowiada na pytania: ile jest danych, jak rozkładają się długości i typy linkerów, klasy ligaz i celów,
jak bardzo test przecieka z train i czy pretraining jest podobny do zadania docelowego.

Uruchomienie (z korzenia projektu):
    python -m protac_link.data.dataset_stats                     # próbka pretrainingu: 1 mln wierszy
    python -m protac_link.data.dataset_stats --pretrain-rows 0   # bez analizy pretrainingu (szybko)
    python -m protac_link.data.dataset_stats --pretrain-rows 5000000 --count-rows   # większa próbka + liczba wierszy całego pliku

Wejście (brakujące pliki są pomijane, raport opisuje to, co jest):
    DATASETS/unified/*.csv                    (convert_databases)
    DATASETS/finetune_dataset_1d.csv          (prepare_finetune_data; kolumna split)
    DATASETS/pretraining_dataset.csv          (data_prep)
Wyjście:  DATASETS/stats/stats_report.md oraz tabele CSV obok (sources, overlap, splits, leakage, categories, lengths, pretrain).
Funkcje `*_table` zwracają DataFrame'y, z których korzysta też visualization/dataset_plots.py.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from protac_link.common.chem import heavy_atoms
from protac_link.common.config import abspath, load_config
from protac_link.common.markdown import md_table
from protac_link.common.protac_format import linker_type, split_input

SPLITS = ("train", "val", "test")
CATEGORIES = [("linker_type", "typ linkera"), ("e3_class", "klasa ligazy E3"), ("warhead_type", "klasa celu")]


# ----------------------------------------------------------------------
# Wczytywanie
# ----------------------------------------------------------------------
def stats_dir():
    return abspath(os.path.join(load_config()["data"].get("databases_root", "DATASETS"), "stats"))


def load_unified():
    """Wszystkie bazy po konwersji (DATASETS/unified/*.csv) w jednej tabeli z kolumną `db` + długość i typ linkera. None, gdy brak."""
    root = abspath(load_config()["data"].get("databases_root", "DATASETS"))
    files = sorted(glob.glob(os.path.join(root, "unified", "*.csv")))
    if not files:
        return None
    df = pd.concat([pd.read_csv(f).assign(db=os.path.basename(f)[:-4]) for f in files], ignore_index=True)
    df["linker_len"] = df["linker_smiles"].map(heavy_atoms)               # liczba ciężkich atomów bez '*' (jak [L_n])
    df["linker_type"] = df["linker_smiles"].map(linker_type)
    return df[df["linker_len"] > 0]                                         # wiersze z niepoprawnym linkerem odpadają


def load_finetune():
    """Zbiór fine-tuningu ze wszystkimi splitami + kolumny warhead i e3 wyciągnięte z wejścia modelu. None, gdy brak pliku."""
    path = abspath(load_config()["data"]["output_file"])
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    parts = df["input"].map(split_input)
    df["warhead"] = [p[1] for p in parts]
    df["e3"] = [p[2] for p in parts]
    return df


def load_pretrain_sample(n_rows):
    """Pierwsze n_rows wierszy pretrainingu + wartości tokenów [L_n] i [LINK_x] z wejścia. None, gdy brak pliku albo n_rows = 0."""
    path = abspath(load_config()["data"]["pretrain_data"])
    if not n_rows or not os.path.exists(path):
        return None
    df = pd.read_csv(path, nrows=n_rows, usecols=["input", "target"])
    df["length_token"] = df["input"].str.extract(r"\[L_(\d+|AUTO)\]", expand=False)
    df["link_token"] = df["input"].str.extract(r"\[LINK_([A-Z]+)\]", expand=False)
    return df


def count_rows(path):
    """Liczba wierszy dużego pliku (bez nagłówka) przez szybkie zliczanie znaków nowej linii."""
    n = 0
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            n += chunk.count(b"\n")
    return n - 1


# ----------------------------------------------------------------------
# Tabele
# ----------------------------------------------------------------------
def len_summary(s):
    """Podstawowe liczby o długościach: średnia, mediana, 5. i 95. percentyl, min, max."""
    s = pd.Series(s).dropna()
    return {"srednia": round(s.mean(), 2), "mediana": s.median(), "p5": s.quantile(.05), "p95": s.quantile(.95),
            "min": s.min(), "max": s.max()}


def source_table(un):
    """Jedna linia na bazę PROTAC: ile wpisów, ile unikalnych PROTAC-ów / linkerów / warheadów / ligandów E3 / celów."""
    rows = []
    for db, g in un.groupby("db"):
        rows.append({"baza": db, "wpisy": len(g), "unikalne_protac": g["protac_smiles"].nunique(),
                     "unikalne_linkery": g["linker_smiles"].nunique(), "unikalne_warheady": g["warhead_smiles"].nunique(),
                     "unikalne_e3": g["e3_smiles"].nunique(), "cele": g["target_name"].nunique(),
                     "mediana_dlugosci_linkera": g["linker_len"].median()})
    total = {"baza": "RAZEM (unikalne)", "wpisy": len(un), "unikalne_protac": un["protac_smiles"].nunique(),
             "unikalne_linkery": un["linker_smiles"].nunique(), "unikalne_warheady": un["warhead_smiles"].nunique(),
             "unikalne_e3": un["e3_smiles"].nunique(), "cele": un["target_name"].nunique(),
             "mediana_dlugosci_linkera": un["linker_len"].median()}
    return pd.DataFrame(rows + [total])


def overlap_table(un):
    """Ile PROTAC-ów (po SMILES) wspólnych jest dla każdej pary baz (przekątna = liczba unikalnych w bazie)."""
    sets = {db: set(g["protac_smiles"]) for db, g in un.groupby("db")}
    names = list(sets)
    table = pd.DataFrame([[len(sets[a] & sets[b]) for b in names] for a in names], index=names, columns=names)
    table.index.name = "baza"
    return table


def split_table(ft):
    """Rozmiar i różnorodność każdego splitu (train/val/test) oraz długość linkerów."""
    rows = []
    for sp in SPLITS:
        g = ft[ft["split"] == sp]
        if g.empty:
            continue
        rows.append({"split": sp, "przyklady": len(g), "unikalne_linkery": g["target"].nunique(),
                     "unikalne_warheady": g["warhead"].nunique(), "unikalne_e3": g["e3"].nunique(),
                     "cele": g["target_name"].nunique(), **{f"dlugosc_{k}": v for k, v in len_summary(g["linker_len"]).items()}})
    return pd.DataFrame(rows)


def leakage_table(ft):
    """
    Przeciek danych: jaki procent przykładów val/test ma ten sam linker / warhead / ligand E3 / cel co jakiś przykład z train.
    Porównanie po tekście (kanoniczne SMILES z pliku), więc to dolne oszacowanie przecieku chemicznego.
    """
    train = ft[ft["split"] == "train"]
    keys = {"linker": "target", "warhead": "warhead", "ligand_E3": "e3", "cel": "target_name"}
    rows = []
    for sp in ("val", "test"):
        g = ft[ft["split"] == sp]
        if g.empty or train.empty:
            continue
        rows.append({"split": sp, **{f"{name}_w_train_%": round(100 * g[col].isin(set(train[col])).mean(), 1)
                                     for name, col in keys.items()}})
    return pd.DataFrame(rows)


def category_table(ft, pre=None):
    """Udział kategorii (typ linkera, klasa E3, klasa celu) w każdym splicie; typ linkera także w próbce pretrainingu."""
    rows = []
    for col, _ in CATEGORIES:
        for sp in SPLITS:
            g = ft[ft["split"] == sp]
            if g.empty:
                continue
            for val, cnt in g[col].value_counts().items():
                rows.append({"zmienna": col, "wartosc": val, "zbior": sp, "liczba": cnt, "procent": round(100 * cnt / len(g), 2)})
    if pre is not None:
        for val, cnt in pre["link_token"].value_counts().items():
            rows.append({"zmienna": "linker_type", "wartosc": val, "zbior": "pretraining", "liczba": cnt,
                         "procent": round(100 * cnt / len(pre), 2)})
    return pd.DataFrame(rows)


def length_table(ft, pre=None):
    """Rozkład długości linkera: liczba i udział przykładów o danej długości w train/val/test i (próbce) pretrainingu."""
    cols = {}
    for sp in SPLITS:
        g = ft[ft["split"] == sp]
        if len(g):
            cols[sp] = g["linker_len"].value_counts()
    if pre is not None:
        cols["pretraining"] = pd.to_numeric(pre["length_token"], errors="coerce").dropna().astype(int).value_counts()
    counts = pd.DataFrame(cols).fillna(0).astype(int).sort_index()
    counts.index.name = "dlugosc"
    return counts


def tv_distance(p, q):
    """Odległość total variation między dwoma rozkładami (Series z indeksem kategorii): 0 = identyczne, 1 = rozłączne."""
    idx = p.index.union(q.index)
    p, q = p.reindex(idx, fill_value=0) / p.sum(), q.reindex(idx, fill_value=0) / q.sum()
    return 0.5 * float(np.abs(p - q).sum())


def pretrain_summary(pre, total_rows):
    """Kilka liczb o próbce pretrainingu: udział tokenów AUTO, zakres długości, odległość TV od fine-tuningu liczy main()."""
    lens = pd.to_numeric(pre["length_token"], errors="coerce")
    return {"wierszy_w_pliku": total_rows if total_rows is not None else "nie liczono (--count-rows)",
            "wierszy_w_probce": len(pre), "L_AUTO_%": round(100 * (pre["length_token"] == "AUTO").mean(), 2),
            "LINK_AUTO_%": round(100 * (pre["link_token"] == "AUTO").mean(), 2),
            **{f"dlugosc_{k}": v for k, v in len_summary(lens).items()}}


# ----------------------------------------------------------------------
# Raport
# ----------------------------------------------------------------------
def to_md(df, index=False):
    d = df.reset_index() if index else df
    return md_table([str(c) for c in d.columns], [[("" if pd.isna(v) else (f"{v:g}" if isinstance(v, float) else v)) for v in r]
                                                    for r in d.itertuples(index=False)])


def main():
    ap = argparse.ArgumentParser(description="Statystyki zbiorów danych projektu.")
    ap.add_argument("--pretrain-rows", type=int, default=1_000_000, help="ile początkowych wierszy pretrainingu analizować (0 = pomiń)")
    ap.add_argument("--count-rows", action="store_true", help="policz też wszystkie wiersze pliku pretrainingu (kilkanaście sekund)")
    args = ap.parse_args()
    out = stats_dir()
    os.makedirs(out, exist_ok=True)
    report = ["# Statystyki zbiorów danych", ""]

    def add(df, name, heading, note="", index=False):
        df.to_csv(os.path.join(out, f"{name}.csv"), index=index)
        report.extend([f"## {heading}", "", to_md(df, index), ""] + ([note, ""] if note else []))

    un = load_unified()
    if un is not None:
        add(source_table(un), "sources", "Bazy PROTAC po konwersji (DATASETS/unified)",
            "Wpisy = wiersze po konwersji (jeden PROTAC bywa w bazie kilka razy z różnymi celami); unikalne = po SMILES.")
        add(overlap_table(un), "overlap", "Wspólne PROTAC-i między bazami (po SMILES)", "Przekątna = liczba unikalnych PROTAC-ów w bazie.",
            index=True)
    else:
        report += ["_Brak DATASETS/unified - uruchom convert_databases._", ""]

    ft = load_finetune()
    pre = load_pretrain_sample(args.pretrain_rows)
    if ft is not None:
        add(split_table(ft), "splits", f"Zbiór fine-tuningu: rozmiary splitów ({len(ft):,} przykładów)")
        add(leakage_table(ft), "leakage", "Przeciek train -> val/test",
            "Odsetek przykładów val/test, których linker / warhead / ligand E3 / cel występuje też w train. Wysoki przeciek "
            "linkerów i celów oznacza łatwy test (split `pair`); `target`, `linker` i `warhead_scaffold` mierzą uogólnianie.")
        cat = category_table(ft, pre)
        cat.to_csv(os.path.join(out, "categories.csv"), index=False)
        for col, name in CATEGORIES:
            wide = cat[cat["zmienna"] == col].pivot_table(index="wartosc", columns="zbior", values="procent").fillna(0)
            report += [f"## Udział: {name} (%)", "", to_md(wide.round(1), index=True), ""]
        lens = length_table(ft, pre)
        lens.to_csv(os.path.join(out, "lengths.csv"))
        if "pretraining" in lens:
            tvl = tv_distance(lens["pretraining"], lens[["train", "val", "test"]].sum(axis=1))
            link_ft = ft["linker_type"].value_counts()
            tvt = tv_distance(pre["link_token"].value_counts().drop("AUTO", errors="ignore"), link_ft.drop("AUTO", errors="ignore"))
            report += ["## Pretraining a zadanie docelowe", "",
                       f"Odległość total variation (0 = identyczne, 1 = rozłączne): długość linkera **{tvl:.2f}**, typ linkera **{tvt:.2f}**. "
                       "Duża odległość typu oznacza, że pretraining uczy się na innych linkerach niż te z PROTAC-ów.", ""]
        for sp in SPLITS:
            g = ft[ft["split"] == sp]
            if len(g):
                auto = {c: float(round(100 * g["input"].str.contains(t, regex=False).mean(), 1))
                        for c, t in (("L_AUTO", "[L_AUTO]"), ("LINK_AUTO", "[LINK_AUTO]"), ("SPAN_AUTO", "[SPAN_AUTO]"), ("E3_ANY", "[E3_ANY]"), ("TGT_ANY", "[TGT_ANY]"))}
                report += [f"- {sp}: udział tokenów neutralnych w wejściu (%): {auto}"]
        report += ["", "_Tokeny neutralne pojawiają się w train przez dropout (ok. 10% każdego) oraz z łączenia rzadkich kategorii; "
                       "val i test mają zwykle pełne tokeny._", ""]
    else:
        report += ["_Brak finetune_dataset_1d.csv - uruchom prepare_finetune_data._", ""]

    if pre is not None:
        total = count_rows(abspath(load_config()["data"]["pretrain_data"])) if args.count_rows else None
        summ = pd.DataFrame([pretrain_summary(pre, total)])
        add(summ, "pretrain", "Pretraining (ChEMBL): próbka", "Statystyki z pierwszych wierszy pliku; plik nie jest tasowany, więc to przybliżenie.")

    text = "\n".join(report)
    with open(os.path.join(out, "stats_report.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print(f"\nZapisano: {out}/stats_report.md i tabele CSV")


if __name__ == "__main__":
    main()
