"""
Wykresy etapu TOKENIZACJI: jak tokenizer BPE dzieli SMILES, jak długie są sekwencje (czy mieszczą się w limicie modelu), jakie tokeny
są najczęstsze i jak używane są tokeny sterujące w pretreningu i fine-tuningu.

Uruchomienie (z korzenia projektu):  python -m protac_link.visualization.tokenizer_plots [--pretrain-rows 200000]
Wymaga: tokenizera (tokenizer_bpe/), DATASETS/finetune_dataset_1d.csv i (opcjonalnie) DATASETS/pretraining_dataset.csv.
Wyniki (PNG) w tokenizer_<nazwa>/figures/:
  01_dlugosc_w_tokenach.png    rozkład liczby tokenów wejścia i celu (pretraining vs fine-tuning) + limit z config.yaml
  02_najczestsze_tokeny.png    30 najczęstszych tokenów w fine-tuningu (sterujące i SMILES osobnymi kolorami)
  03_tokeny_sterujace.png      udział wartości [L_n], [LINK_x], [SPAN_n], [E3_x], [TGT_x] w pretreningu i fine-tuningu
  04_przyklad_tokenizacji.png  jeden przykład wejścia i celu pocięty na tokeny (każdy token osobnym kolorowym polem)
"""
import argparse
import os
import re

import numpy as np
import pandas as pd

from protac_link.common.config import abspath, load_config, tokenizer_dir
from protac_link.visualization import style
from protac_link.visualization.style import INK, INK2, PALETTE, grid, save, title

plt = style.plt
COND = re.compile(r"^\[(L_|LINK_|SPAN_|E3_|TGT_)")
SPECIAL = re.compile(r"^(<.*>|\[(PAD|UNK|CLS|SEP|MASK)\])$")


def kind(token):
    """Rodzaj tokenu do kolorowania: sterujący, specjalny (pad, eos, <SEP>...) albo fragment SMILES."""
    return "sterujący" if COND.match(token) else "specjalny" if SPECIAL.match(token) else "SMILES"


KIND_COLORS = {"sterujący": PALETTE[1], "specjalny": "#9a9a9a", "SMILES": PALETTE[0]}


def load_data(pre_rows):
    cfg = load_config()
    ft = pd.read_csv(abspath(cfg["data"]["output_file"]))
    path = abspath(cfg["data"]["pretrain_data"])
    pre = pd.read_csv(path, nrows=pre_rows) if pre_rows and os.path.exists(path) else None
    return cfg, ft, pre


# ----------------------------------------------------------------------
def plot_lengths(tok, ft, pre, max_len, outdir):
    """Histogramy liczby tokenów wejścia i celu; pionowa linia = limit modelu (dłuższe przykłady są odrzucane, nie obcinane)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    sets = [("fine-tuning", ft, style.PALETTE[0])] + ([("pretraining", pre, "#9a9a9a")] if pre is not None else [])
    for ax, col, name in zip(axes, ("input", "target"), ("wejście modelu (z tokenami sterującymi)", "cel (linker)")):
        grid(ax, "y")
        for label, df, color in sets:
            lens = np.array([len(x) for x in tok(list(df[col]), add_special_tokens=False)["input_ids"]])
            ax.hist(lens, bins=np.arange(0, max(max_len + 20, lens.max() + 2), 2), weights=np.full(len(lens), 100 / len(lens)),
                    histtype="stepfilled", alpha=0.35, color=color, label=f"{label} (p99 = {np.percentile(lens, 99):.0f})")
            ax.hist(lens, bins=np.arange(0, max(max_len + 20, lens.max() + 2), 2), weights=np.full(len(lens), 100 / len(lens)),
                    histtype="step", color=color, linewidth=1.6)
        if col == "input":
            ax.axvline(max_len, color=PALETTE[7], linewidth=1.5)
            ax.text(max_len + 1, ax.get_ylim()[1] * 0.92, f"limit {max_len}", color=PALETTE[7], fontsize=9)
        if col == "target":
            ax.set_xlim(0, 25)          # linkery mają kilka tokenów; reszta osi byłaby pusta
        ax.set_xlabel("liczba tokenów")
        ax.set_ylabel("% przykładów")
        ax.set_title(name)
        ax.legend()
    title(fig, "Długość sekwencji w tokenach", "Przykłady dłuższe niż limit w config.yaml (max_input_tokens) są odrzucane przy treningu, nie obcinane.")
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    save(fig, outdir, "01_dlugosc_w_tokenach")


def plot_top_tokens(tok, ft, outdir, k=30):
    """k najczęstszych tokenów w danych fine-tuningu (wejście i cel razem); kolor = rodzaj tokenu."""
    ids = [i for ids in tok(list(ft["input"]) + list(ft["target"]), add_special_tokens=False)["input_ids"] for i in ids]
    counts = np.bincount(np.array(ids), minlength=len(tok))
    top = np.argsort(-counts)[:k]
    names = tok.convert_ids_to_tokens(top.tolist())
    fig, ax = plt.subplots(figsize=(8.5, 0.28 * k + 1.5))
    grid(ax, "x")
    y = np.arange(k)[::-1]
    share = 100 * counts[top] / counts.sum()
    ax.barh(y, share, color=[KIND_COLORS[kind(n)] for n in names], height=0.7, zorder=2)
    for yi, v in zip(y, share):
        ax.text(v + 0.05, yi, f"{v:.1f}%", va="center", fontsize=8, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontfamily="monospace", fontsize=9)
    ax.set_xlabel("% wszystkich tokenów w danych fine-tuningu")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=n) for n, c in KIND_COLORS.items()], loc="lower right")
    title(fig, f"{k} najczęstszych tokenów (fine-tuning)", f"Użyto {int((counts > 0).sum())} z {len(tok)} tokenów słownika.")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    save(fig, outdir, "02_najczestsze_tokeny")


def plot_control_tokens(ft, pre, outdir):
    """Udział wartości każdej rodziny tokenów sterujących. Tokeny E3 i TGT występują tylko w fine-tuningu (to zamierzone)."""
    fams = [("L", r"\[L_(\d+|AUTO)\]", "długość [L_n]"), ("LINK", r"\[LINK_([A-Z]+)\]", "typ linkera [LINK_x]"),
            ("SPAN", r"\[SPAN_(\d+|AUTO)\]", "rozpiętość [SPAN_n]"), ("E3", r"\[E3_([A-Z0-9]+)\]", "ligaza [E3_x]"), ("TGT", r"\[TGT_([A-Z_0-9]+)\]", "cel [TGT_x]")]
    fig, axes = plt.subplots(2, 3, figsize=(17, 7))
    axes.ravel()[-1].axis("off")                                   # pięć rodzin w siatce 2x3: ostatnie pole puste
    for ax, (fam, rx, name) in zip(axes.ravel(), fams):
        grid(ax, "y")
        series = {"fine-tuning": ft["input"].str.extract(rx, expand=False).dropna()}
        if pre is not None:
            series["pretraining"] = pre["input"].str.extract(rx, expand=False).dropna()
        vals = sorted(set().union(*[set(s) for s in series.values()]), key=lambda v: (not v.isdigit(), int(v) if v.isdigit() else 0, v))
        x = np.arange(len(vals))
        w = 0.8 / len(series)
        for k, (label, s) in enumerate(series.items()):
            share = 100 * s.value_counts(normalize=True).reindex(vals).fillna(0)
            ax.bar(x + (k - (len(series) - 1) / 2) * w, share.values, w * 0.9, color="#9a9a9a" if label == "pretraining" else PALETTE[0],
                   label=f"{label} (n={len(s):,})".replace(",", " "), zorder=2)
        ax.set_xticks(x)
        ax.set_xticklabels(vals, rotation=60 if len(vals) > 8 else 0, ha="right" if len(vals) > 8 else "center", fontsize=8)
        ax.set_ylabel("% przykładów z tokenem")
        ax.set_title(name)
        ax.legend(fontsize=8)
    title(fig, "Użycie tokenów sterujących", "Brak słupka pretrainingu przy [E3_x] i [TGT_x] jest zamierzony: ogólna chemia nie ma ligand E3 ani celów białkowych.")
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    save(fig, outdir, "03_tokeny_sterujace")


def plot_example(tok, ft, outdir, seed=0):
    """Jeden przykład (wejście i cel) pocięty na tokeny: każdy token w osobnym polu, tokeny sterujące w innym kolorze."""
    row = ft[ft["split"] == "train"].sample(1, random_state=seed).iloc[0] if "split" in ft else ft.sample(1, random_state=seed).iloc[0]
    fig, ax = plt.subplots(figsize=(13, 3.9))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    char_w, line_h, y = 0.0082, 0.125, 0.93          # szerokość znaku i wysokość linii w jednostkach osi (czcionka monospace)
    for label, text in (("WEJŚCIE", row["input"]), ("CEL (linker)", row["target"])):
        ax.text(0.0, y, label, fontsize=10, color=INK, fontweight="bold", va="center")
        y -= line_h
        x, toks = 0.0, tok.tokenize(text)
        for i, t in enumerate(toks):
            clean = t.replace("Ġ", "").replace("▁", "") or t
            w = (len(clean) + 1.2) * char_w
            if x + w > 1.0:
                x, y = 0.0, y - line_h
            color = KIND_COLORS[kind(clean)] if kind(clean) != "SMILES" else PALETTE[i % 2 * 2]    # SMILES: naprzemiennie niebieski/turkus
            ax.text(x + w / 2, y, clean, ha="center", va="center", fontsize=8.5, fontfamily="monospace", color="white",
                    bbox=dict(boxstyle="round,pad=0.25", fc=color, ec="none"))
            x += w + 0.004
        y -= line_h * 1.6
    ids = tok(row["input"], add_special_tokens=False)["input_ids"]
    title(fig, "Przykład tokenizacji BPE", f"Wejście: {len(ids)} tokenów; cel: {len(tok(row['target'], add_special_tokens=False)['input_ids'])} tokenów. "
                                           "Pomarańczowe = tokeny sterujące, szare = specjalne, niebieskie/turkusowe = fragmenty SMILES.")
    save(fig, outdir, "04_przyklad_tokenizacji")


# ----------------------------------------------------------------------
def main():
    from transformers import PreTrainedTokenizerFast           # import tu: reszta modułu działa bez transformers
    ap = argparse.ArgumentParser(description="Wykresy etapu tokenizacji.")
    ap.add_argument("--pretrain-rows", type=int, default=200_000, help="próbka pretrainingu (0 = pomiń)")
    args = ap.parse_args()
    style.apply_style()
    cfg, ft, pre = load_data(args.pretrain_rows)
    name = sorted({m["tokenizer"] for m in cfg["training"]["models"]})[0]
    tok = PreTrainedTokenizerFast.from_pretrained(tokenizer_dir(name))
    outdir = os.path.join(tokenizer_dir(name), "figures")
    max_len = cfg["training"]["pretraining"].get("max_input_tokens", 127) + 1
    plot_lengths(tok, ft, pre, max_len, outdir)
    plot_top_tokens(tok, ft, outdir)
    plot_control_tokens(ft, pre, outdir)
    plot_example(tok, ft, outdir)
    print(f"Gotowe: {outdir}")


if __name__ == "__main__":
    main()
