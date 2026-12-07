"""
Wspólny styl wykresów (matplotlib) dla całego projektu: paleta, kolory przypisane do KATEGORII (nie do kolejności) i drobne
pomocnicze funkcje. Dzięki temu np. "PEG" ma ten sam kolor na każdym wykresie.

Paleta: pierwsze sloty zwalidowanej palety kategorialnej (rozróżnialne także przy zaburzeniach widzenia barw). Kolor nigdy nie jest
jedyną informacją: kategorie są też podpisane (legenda albo opis przy słupku). Wykresy są w jasnym motywie.
"""
import os

import matplotlib

matplotlib.use("Agg")            # bez okna: wykresy tylko zapisujemy do plików
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"

# Paleta kategorialna w stałej kolejności (niebieski, pomarańczowy, turkus, żółty, magenta, zielony, fiolet, czerwony).
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

# Stałe kolory kategorii używanych na wielu wykresach.
SPLIT_COLORS = {"train": PALETTE[0], "val": PALETTE[1], "test": PALETTE[2]}
LINK_COLORS = {"PEG": PALETTE[0], "ALKYL": PALETTE[1], "CYCLIC": PALETTE[2], "LINEAR": PALETTE[3], "AUTO": "#9a9a9a"}
SOURCE_COLORS = {"pretraining": "#9a9a9a", "finetune": PALETTE[0]}
MODEL_COLORS = {"bart": PALETTE[0]}


def color_cycle(names):
    """Kolory dla listy nazw w stałej kolejności z palety (powyżej 8 kategorii zwija resztę w szary)."""
    return {n: (PALETTE[i] if i < len(PALETTE) else "#9a9a9a") for i, n in enumerate(names)}


def apply_style():
    """Ustawia wspólny styl: jasne tło, cienkie osie, bez górnej i prawej ramki, czytelna czcionka."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": AXIS, "axes.linewidth": 1.0, "axes.spines.top": False, "axes.spines.right": False,
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left",
        "legend.frameon": False, "xtick.major.size": 0, "ytick.major.size": 0,
    })


def grid(ax, axis="x"):
    """Delikatna siatka pod danymi (tylko w jednym kierunku)."""
    ax.set_axisbelow(True)
    ax.grid(True, axis=axis, color=GRID, linewidth=1.0)


def title(fig, text, note=None):
    """Tytuł figury (wyrównany do lewej) i opcjonalna notka pod wykresem."""
    fig.suptitle(text, x=0.01, ha="left", fontsize=13, color=INK)
    if note:
        fig.text(0.01, 0.0, note, fontsize=8.5, color=INK2, ha="left", va="top")


def save(fig, outdir, name, dpi=160):
    """Zapis do outdir/name.png (katalog jest tworzony) i zamknięcie figury."""
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"{name}.png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  zapisano {path}")
    return path
