"""
Wykres etapu TRENINGU z zapisanych wyników (nie wymaga GPU ani torcha):
  - fine-tuning (finetuned_models_<split>/results/*.json): porównanie przebiegów (LR) na walidacji i teście.

Uruchomienie (z korzenia projektu):  python -m protac_link.visualization.training_plots
Wynik (PNG): finetuned_models_<split>/figures/finetune_porownanie.png
Wykresy z ablacji rysuje analysis/ablation_plots.py, a wyniki inferencji inference/render.py.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

from protac_link.common.config import abspath, finetune_paths, load_config
from protac_link.visualization import style
from protac_link.visualization.style import INK2, MODEL_COLORS, grid, save, title

plt = style.plt


def load_results(folder):
    """Wszystkie results/*.json z katalogu jako DataFrame (None, gdy brak)."""
    files = sorted(glob.glob(os.path.join(folder, "results", "*.json")))
    return pd.DataFrame([json.load(open(f, encoding="utf-8")) for f in files]) if files else None


def _lr_label(lr):
    return f"{lr:g}"


def plot_finetune(df, outdir, split):
    """
    Porównanie przebiegów fine-tuningu: (A) val loss (niżej = lepiej), (B) metryki na teście dla każdego przebiegu
    (all_ok, odtworzenie z bazy, top-5, poprawne próbki, nowe linkery). Kolor = model, podpis = learning rate.
    """
    df = df.sort_values("val_eval_loss").reset_index(drop=True)
    labels = [f"{r.model}\nlr {_lr_label(r.lr)}" for r in df.itertuples()]
    colors = [MODEL_COLORS.get(m, "#9a9a9a") for m in df["model"]]
    metrics = [("test_all_ok", "all_ok"), ("test_exact", "exact"), ("test_top5", "top-5"),
               ("test_sample_all_ok", "próbki all_ok"), ("test_sample_novel", "próbki nowe")]
    metrics = [(c, n) for c, n in metrics if c in df]
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 2.4]})
    grid(a, "y")
    x = np.arange(len(df))
    a.bar(x, df["val_eval_loss"], 0.6, color=colors, zorder=2)
    for xi, v in zip(x, df["val_eval_loss"]):
        a.text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=8.5, color=INK2)
    a.set_xticks(x)
    a.set_xticklabels(labels, fontsize=8.5)
    a.set_ylim(0, df["val_eval_loss"].max() * 1.15)
    a.set_title("val loss (niżej = lepiej)")
    grid(b, "y")
    w = 0.8 / len(df)
    xm = np.arange(len(metrics))
    for k, r in enumerate(df.itertuples()):
        pos = xm + (k - (len(df) - 1) / 2) * w
        vals = [getattr(r, c) for c, _ in metrics]
        b.bar(pos, vals, w * 0.9, color=colors[k], alpha=1 - 0.18 * (k % 2), zorder=2, label=labels[k].replace("\n", " "))
        for xi, v in zip(pos, vals):
            b.text(xi, v + 0.8, f"{v:.0f}", ha="center", fontsize=7.5, color=INK2)
    b.set_xticks(xm)
    b.set_xticklabels([n for _, n in metrics])
    b.set_ylim(0, 112)
    b.set_ylabel("% przykładów testowych")
    b.set_title("metryki na teście (wyżej = lepiej)")
    b.legend(ncol=2, fontsize=8, loc="upper right")
    title(fig, f"Fine-tuning: porównanie przebiegów (split {split})",
          "all_ok = poprawny linker pasujący do warheadu i E3, zgodny z [L_n], [LINK_x] i [SPAN_n]; exact = identyczny z linkerem z bazy; "
          "próbki = wiele linkerów na zapytanie. Wybór modelu po val loss, test tylko do raportu.")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    save(fig, outdir, "finetune_porownanie")


# ----------------------------------------------------------------------
def main():
    style.apply_style()
    cfg = load_config()
    paths = finetune_paths(cfg)
    ft_dir = abspath(cfg["training"].get("finetuned_dir", "finetuned_models")) + paths.suffix
    ft = load_results(ft_dir)
    if ft is not None:
        plot_finetune(ft, os.path.join(ft_dir, "figures"), paths.split)
    else:
        print(f"Brak wyników fine-tuningu w {ft_dir} - pomijam.")
    print("Gotowe.")


if __name__ == "__main__":
    main()
