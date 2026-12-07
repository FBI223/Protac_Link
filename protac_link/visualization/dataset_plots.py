"""
Wykresy etapu DANYCH: co jest w bazach, jak wygląda rozkład na składniki, jakie są rozkłady linkerów, jak podzielono dane i ile
przecieka z train do testu. Liczby pochodzą z data/dataset_stats.py (te same tabele co w raporcie tekstowym).

Uruchomienie (z korzenia projektu):  python -m protac_link.visualization.dataset_plots [--examples 12]
Wyniki (PNG) w DATASETS/stats/figures/:
  01_bazy.png              ile PROTAC-ów, linkerów, warheadów i ligandów E3 jest w każdej bazie
  02_dlugosc_linkera.png   rozkład długości linkera: pretraining (ChEMBL) vs fine-tuning (train/val/test)
  03_typ_linkera.png       udział typów linkera (PEG/ALKYL/CYCLIC/LINEAR): pretraining vs splity fine-tuningu
  04_klasy_w_splitach.png  klasy ligazy E3 i klasy celu w train/val/test (widać, czy split przesuwa rozkład)
  05_przeciek.png          jaki odsetek val/test ma linker, warhead, ligand E3 lub cel obecny w train
  06_przyklady_rozkladu.png losowe PROTAC-i z baz rozłożone na warhead / linker / ligand E3 (kolory ról, podpisane)
"""
import argparse
import os

import numpy as np
import pandas as pd

from protac_link.common.assemble import assemble
from protac_link.data import dataset_stats as ds
from protac_link.visualization import style
from protac_link.visualization.molecules import ROLE_HEX, ROLE_LABEL, draw_mol
from protac_link.visualization.style import INK, INK2, LINK_COLORS, SPLIT_COLORS, color_cycle, grid, save, title

plt = style.plt


def out_dir():
    return os.path.join(ds.stats_dir(), "figures")


# ----------------------------------------------------------------------
def plot_sources(un):
    """Słupki grupowane: dla każdej bazy liczba unikalnych PROTAC-ów, linkerów, warheadów i ligandów E3."""
    tab = ds.source_table(un)
    tab = tab[~tab["baza"].str.startswith("RAZEM")]
    metrics = [("unikalne_protac", "PROTAC-i"), ("unikalne_linkery", "linkery"), ("unikalne_warheady", "warheady"),
               ("unikalne_e3", "ligandy E3")]
    colors = color_cycle([n for _, n in metrics])
    fig, ax = plt.subplots(figsize=(9, 4.6))
    grid(ax, "y")
    x = np.arange(len(tab))
    w = 0.2
    for k, (col, name) in enumerate(metrics):
        vals = tab[col].to_numpy()
        ax.bar(x + (k - 1.5) * w, vals, w * 0.9, color=colors[name], label=name, zorder=2)
        for xi, v in zip(x + (k - 1.5) * w, vals):
            ax.text(xi, v, f"{v:,}".replace(",", " "), ha="center", va="bottom", fontsize=7, color=INK2, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(tab["baza"])
    ax.set_ylabel("liczba unikalnych")
    ax.set_ylim(0, tab[[c for c, _ in metrics]].to_numpy().max() * 1.18)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    title(fig, "Zawartość baz PROTAC po konwersji (unikalne po SMILES)",
          "Baz jest kilka i nakładają się częściowo (patrz overlap.csv); po deduplikacji zostaje jedna lista PROTAC-ów.")
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    save(fig, out_dir(), "01_bazy")


def plot_lengths(ft, pre):
    """Rozkład długości linkera (udział %), pretraining jako szara linia, splity fine-tuningu kolorowe."""
    lens = ds.length_table(ft, pre)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    grid(ax, "y")
    for name in lens.columns:
        share = 100 * lens[name] / lens[name].sum()
        color = "#9a9a9a" if name == "pretraining" else SPLIT_COLORS[name]
        ax.plot(share.index, share.values, "-o", ms=4, lw=2.2 if name == "pretraining" else 1.6, color=color, label=name, zorder=3)
    ax.set_xlabel("długość linkera (liczba ciężkich atomów, bez '*')")
    ax.set_ylabel("% przykładów")
    ax.legend()
    note = None
    if "pretraining" in lens:
        tv = ds.tv_distance(lens["pretraining"], lens[[c for c in lens.columns if c != "pretraining"]].sum(axis=1))
        note = f"Odległość total variation pretraining vs fine-tuning: {tv:.2f} (0 = identyczne rozkłady)."
    title(fig, "Długość linkera: pretraining (ChEMBL) vs fine-tuning (PROTAC-i)", note)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    save(fig, out_dir(), "02_dlugosc_linkera")


def plot_link_types(ft, pre):
    """Udział typów linkera: pretraining (bez AUTO) i każdy split fine-tuningu, jako słupki grupowane."""
    cat = ds.category_table(ft, pre)
    cat = cat[(cat["zmienna"] == "linker_type") & (cat["wartosc"] != "AUTO")]
    sets = [s for s in ("pretraining", "train", "val", "test") if s in set(cat["zbior"])]
    types = [t for t in ("PEG", "ALKYL", "CYCLIC", "LINEAR") if t in set(cat["wartosc"])]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    grid(ax, "y")
    w = 0.8 / len(sets)
    x = np.arange(len(types))
    for k, s in enumerate(sets):
        vals = [cat[(cat["zbior"] == s) & (cat["wartosc"] == t)]["procent"].sum() for t in types]
        # udziały liczymy bez AUTO, więc normalizujemy do 100% w obrębie zbioru
        vals = 100 * np.array(vals) / max(sum(vals), 1e-9)
        color = "#9a9a9a" if s == "pretraining" else SPLIT_COLORS[s]
        pos = x + (k - (len(sets) - 1) / 2) * w
        ax.bar(pos, vals, w * 0.9, color=color, label=s, zorder=2)
        for xi, v in zip(pos, vals):
            ax.text(xi, v + 0.6, f"{v:.0f}", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels(types)
    ax.set_ylabel("% przykładów (bez AUTO)")
    ax.legend(ncol=len(sets))
    title(fig, "Typ linkera: pretraining vs fine-tuning",
          "Różnice między pretrainingiem a PROTAC-ami pokazują, czego model musi się douczyć dopiero w fine-tuningu.")
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    save(fig, out_dir(), "03_typ_linkera")


def plot_split_classes(ft):
    """Dwa panele: klasa ligazy E3 i klasa celu w train/val/test (słupki grupowane, podpisane procentami)."""
    cat = ds.category_table(ft)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, (col, name) in zip(axes, [("e3_class", "klasa ligazy E3"), ("warhead_type", "klasa celu")]):
        grid(ax, "y")
        sub = cat[cat["zmienna"] == col]
        values = [v for v in sub.groupby("wartosc")["liczba"].sum().sort_values(ascending=False).index]
        w = 0.8 / 3
        x = np.arange(len(values))
        for k, sp in enumerate(("train", "val", "test")):
            vals = [sub[(sub["zbior"] == sp) & (sub["wartosc"] == v)]["procent"].sum() for v in values]
            pos = x + (k - 1) * w
            ax.bar(pos, vals, w * 0.9, color=SPLIT_COLORS[sp], label=sp, zorder=2)
            for xi, v in zip(pos, vals):
                if v >= 1:
                    ax.text(xi, v + 0.5, f"{v:.0f}", ha="center", fontsize=7.5, color=INK2)
        ax.set_xticks(x)
        ax.set_xticklabels(values, rotation=30, ha="right")
        ax.set_ylabel("% przykładów")
        ax.set_title(name)
    axes[0].legend()
    title(fig, "Klasy ligazy i celu w splitach",
          "Przy splicie biologicznym (np. `target`) rozkłady klas w val i test są celowo inne niż w train: tak mierzymy uogólnianie na nowe cele.")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    save(fig, out_dir(), "04_klasy_w_splitach")


def plot_leakage(ft):
    """Odsetek val/test, którego linker / warhead / ligand E3 / cel jest już w train (im wyżej, tym łatwiejszy test)."""
    tab = ds.leakage_table(ft)
    if tab.empty:
        return
    keys = [c for c in tab.columns if c != "split"]
    labels = [c.replace("_w_train_%", "").replace("_", " ") for c in keys]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    grid(ax, "y")
    x = np.arange(len(keys))
    w = 0.8 / len(tab)
    for k, (_, row) in enumerate(tab.iterrows()):
        pos = x + (k - (len(tab) - 1) / 2) * w
        vals = [row[c] for c in keys]
        ax.bar(pos, vals, w * 0.9, color=SPLIT_COLORS[row["split"]], label=row["split"], zorder=2)
        for xi, v in zip(pos, vals):
            ax.text(xi, v + 1, f"{v:.0f}%", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 112)
    ax.set_ylabel("% przykładów val/test z tym samym w train")
    ax.legend()
    title(fig, "Przeciek train → val/test", "Wysoki przeciek linkera i celu = łatwy test. Niski przeciek celu jest zamierzony w splicie `target`.")
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    save(fig, out_dir(), "05_przeciek")


def plot_decomposition_examples(un, n, seed=0):
    """Losowe PROTAC-i z baz złożone z trzech części i narysowane z kolorami ról; pod każdym podpis (baza, cel, ligaza, linker)."""
    rng = np.random.default_rng(seed)
    cols = 3
    picks = un.drop_duplicates("protac_smiles").sample(frac=1, random_state=int(rng.integers(1 << 30)))
    cells = []
    for _, r in picks.iterrows():
        mol = assemble(r["warhead_smiles"], r["e3_smiles"], r["linker_smiles"])
        if mol is None:
            continue
        roles = {a.GetIdx(): a.GetProp("role") for a in mol.GetAtoms()}
        img = draw_mol(mol, (520, 380), "png", atom_roles=roles)
        cells.append((img, f"{r['db']} · cel: {r['target_name']} · E3: {r['e3_ligase']}\n"
                           f"linker: {r['linker_len']} at., {r['linker_type']}"))
        if len(cells) >= n:
            break
    if not cells:
        return
    rows = int(np.ceil(len(cells) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.4 * cols, 4.1 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (img, cap) in zip(axes.ravel(), cells):
        ax.imshow(img)
        ax.set_title(cap, fontsize=8.5, loc="left")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=ROLE_HEX[r], label=ROLE_LABEL[r]) for r in ("warhead", "linker", "e3")],
               loc="lower center", ncol=3, fontsize=9.5, frameon=False)
    title(fig, "Przykłady rozkładu PROTAC-ów na warhead / linker / ligand E3 (po konwersji baz)")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    save(fig, out_dir(), "06_przyklady_rozkladu", dpi=120)


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Wykresy etapu danych (baz, splitów, rozkładów).")
    ap.add_argument("--pretrain-rows", type=int, default=1_000_000, help="próbka pretrainingu do rozkładów (0 = pomiń)")
    ap.add_argument("--examples", type=int, default=12, help="ile przykładów rozkładu PROTAC-ów narysować")
    args = ap.parse_args()
    style.apply_style()
    un, ft, pre = ds.load_unified(), ds.load_finetune(), ds.load_pretrain_sample(args.pretrain_rows)
    if un is not None:
        plot_sources(un)
        if args.examples:
            plot_decomposition_examples(un, args.examples)
    else:
        print("Brak DATASETS/unified - pomijam wykresy baz (uruchom convert_databases).")
    if ft is not None:
        if pre is not None:
            plot_lengths(ft, pre)
            plot_link_types(ft, pre)
        plot_split_classes(ft)
        plot_leakage(ft)
    else:
        print("Brak finetune_dataset_1d.csv - pomijam wykresy splitów (uruchom prepare_finetune_data).")
    print(f"Gotowe: {out_dir()}")


if __name__ == "__main__":
    main()
