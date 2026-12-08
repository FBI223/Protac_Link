"""
Wykresy do ablacji (osobno od ablation.py). Uruchamiasz przyciskiem Run w PyCharm albo
`python -m protac_link.analysis.ablation_plots` (z korzenia projektu); ustawienia w sekcji USTAWIENIA poniżej.

Czyta wyniki zapisane przez ablation.py (ablation_runs*/results/*.json oraz per_example/*.npz) i rysuje. Ustaw RUN_TAG taki sam
jak w ablation.py (np. "v2" -> ablation_runs_target_v2), żeby rysować właściwy przebieg, a nie stare wyniki.
  01_przeglad.png        porównanie wariantów: all_ok, exact, len_ok, sample_all_ok (słupek = średnia, kropki = ziarna)
  02_roznice.png         różnica względem bazy z 95% przedziałem ufności (sparowany bootstrap); pełna kropka = istotna (p<0,05)
  03_krzywa_uczenia.png  jakość w zależności od ilości danych fine-tuningu: pretrained vs scratch (+ punkt odniesienia bez uczenia)
  04_jakosc_vs_nowosc.png  odtwarzanie linkera z bazy (exact) vs udział nowych linkerów w próbkowaniu
  05_porownanie_splitow.png  ten sam wariant na splicie pair i target (rysowane tylko, gdy są wyniki z obu)
  dane_wykresow.csv      tabela z liczbami użytymi na wykresach (wersja tabelaryczna)

Wykresy trafiają do <katalog ablacji>/wykresy (jasny motyw) i <katalog ablacji>/wykresy_ciemny (ciemny motyw).
Wariant baseline_freq (bez uczenia) spełnia długość i typ linkera z konstrukcji, więc na wykresie różnic jest porównywany
tylko po exact (w panelu all_ok jest pominięty), a przy słupkach len_ok / all_ok ma dopisek "z konstrukcji".
Kolory: baza = niebieski, warianty ablacji = pomarańczowy, punkt odniesienia bez uczenia = szary; kolor oznacza rolę wariantu,
a nie jego kolejność. Nazwy zawsze są też podpisane na wykresie, więc wykresy czyta się bez rozróżniania barw.
"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from protac_link.analysis.stats import paired_bootstrap  # noqa: E402
from protac_link.common.config import abspath  # noqa: E402

# ----------------------------------------------------------------------
# USTAWIENIA
# ----------------------------------------------------------------------
RUN_TAG = "quick"                  # etykieta przebiegu jak w ablation.py (np. "v2"); "" = wyniki bez etykiety
_TAG = f"_{RUN_TAG}" if RUN_TAG else ""
# Katalogi wyników (istniejące są używane); wzór nazwy ten sam co w ablation.py: ablation_runs[_<split>][_<RUN_TAG>]
SPLIT_DIRS = {"pair": abspath(f"ablation_runs{_TAG}"), "target": abspath(f"ablation_runs_target{_TAG}")}
MODEL = "bart"                  # którego modelu wyniki rysować
BASELINE = "pretrained"         # wariant odniesienia do wykresu różnic (jak w ablation.py)
THEME = "both"                  # "light", "dark" albo "both"
FORMATS = ["png"]               # np. ["png", "svg", "pdf"]
DPI = 200
BOOTSTRAP = 2000                # powtórzenia bootstrapu dla przedziałów ufności
ALPHA = 0.05                    # próg istotności (pełna kropka na wykresie różnic)

# Nazwy wariantów na wykresach (brak w słowniku = surowa nazwa)
LABELS = {
    "pretrained": "pretrained (baza)",
    "scratch": "scratch (bez pretreningu)",
    "baseline_freq": "bez uczenia (najczęstszy linker)",
    "no_e3": "bez tokenu E3",
    "no_tgt": "bez tokenu celu",
    "no_e3_tgt": "bez E3 i celu",
    "no_len_type": "bez długości i typu",
    "no_span": "bez rozpiętości [SPAN]",
    "no_augment": "bez augmentacji SMILES",
    "no_cond": "bez żadnych tokenów",
    "no_dropout": "bez dropoutu tokenów",
    "pretrained_25pct": "pretrained, 25% danych",
    "pretrained_10pct": "pretrained, 10% danych",
    "scratch_25pct": "scratch, 25% danych",
    "scratch_10pct": "scratch, 10% danych",
}

# ----------------------------------------------------------------------
# Motywy (tokeny z palety referencyjnej; kolory zwalidowane validate_palette.js)
# ----------------------------------------------------------------------
THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  blue="#257de0", orange="#f47230", gray="#9a9a9a"),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
                 blue="#338ced", orange="#e76624", gray="#7d7d7d"),
}
METRICS = [("test_all_ok", "all_ok (%)"), ("test_exact", "exact (%)"), ("test_len_ok", "len_ok (%)"),
           ("test_sample_all_ok", "sample_all_ok (%)")]


# Metryki, które baseline_freq spełnia z konstrukcji (wybiera linker o zadanej długości i typie) - nie porównujemy po nich
BY_CONSTRUCTION = {"baseline_freq": {"test_all_ok", "test_len_ok", "test_type_ok", "test_span_ok", "all_ok", "len_ok", "type_ok", "span_ok"}}


def label(v):
    return LABELS.get(v, v)


def rule_note(df):
    """Krótki opis reguły zatrzymania treningu z wyników (starsze wyniki nie mają tej kolumny = val_loss)."""
    rules = sorted(df["stop_rule"].dropna().unique()) if "stop_rule" in df else ["val_loss"]
    names = {"val_loss": "early stopping po val loss", "fixed": "stała liczba epok, ostatni model"}
    return "Trening: " + ", ".join(names.get(r, r) for r in rules) + (f"; przebieg {RUN_TAG}" if RUN_TAG else "")


def role(v):
    """Rola wariantu = kolor: baza, punkt odniesienia bez uczenia, wariant ablacji."""
    if v == BASELINE:
        return "blue"
    if v == "baseline_freq":
        return "gray"
    return "orange"


# ----------------------------------------------------------------------
# Dane
# ----------------------------------------------------------------------
def load(dirname):
    files = sorted(glob.glob(os.path.join(dirname, "results", "*.json")))
    if not files:
        return None
    df = pd.DataFrame([json.load(open(f)) for f in files])
    df = df[df["model"] == MODEL]
    return df if len(df) else None


def per_example(dirname, df, variant, key):
    arrs = [np.load(os.path.join(dirname, "per_example", f"{r}.npz"))[key] for r in df[df["variant"] == variant]["run"]]
    return np.nanmean(np.vstack(arrs), axis=0) if arrs else None


def stats(df):
    """Średnia i odchylenie z ziaren dla każdego wariantu i metryki."""
    out = {}
    for v, g in df.groupby("variant"):
        out[v] = {m: (float(g[m].mean()), float(g[m].std(ddof=1)) if len(g) > 1 else 0.0, g[m].dropna().tolist())
                  for m, _ in METRICS + [("test_sample_novel", "")] if m in g and g[m].notna().any()}
    return out


# ----------------------------------------------------------------------
# Styl
# ----------------------------------------------------------------------
def style(theme):
    t = THEMES[theme]
    plt.rcParams.update({
        "figure.facecolor": t["surface"], "axes.facecolor": t["surface"], "savefig.facecolor": t["surface"],
        "text.color": t["ink"], "axes.labelcolor": t["ink2"], "xtick.color": t["ink2"], "ytick.color": t["ink2"],
        "axes.edgecolor": t["axis"], "axes.linewidth": 1.0, "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": t["grid"], "grid.linewidth": 1.0, "grid.linestyle": "-", "axes.grid": False,
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "normal",
        "axes.titlelocation": "left", "legend.frameon": False, "xtick.major.size": 0, "ytick.major.size": 0,
    })
    return t


def save(fig, outdir, name):
    os.makedirs(outdir, exist_ok=True)
    for ext in FORMATS:
        fig.savefig(os.path.join(outdir, f"{name}.{ext}"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  zapisano {os.path.join(outdir, name)}.{'/'.join(FORMATS)}")


def role_legend(ax, t, roles, loc="lower right"):
    names = {"blue": "baza (pretrained)", "orange": "wariant ablacji", "gray": "bez uczenia (punkt odniesienia)"}
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=t[r], markeredgecolor=t["surface"],
                      markersize=9, label=names[r]) for r in ("blue", "orange", "gray") if r in roles]
    if len(handles) > 1:
        # ax może być też całą figurą (fig.legend): wtedy legenda leży poza osiami i nie zasłania słupków
        return ax.legend(handles=handles, loc=loc, fontsize=9, labelcolor=t["ink2"], handletextpad=0.4,
                         ncol=len(handles) if hasattr(ax, "add_subplot") else 1)


def hgrid(ax, t):
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color=t["grid"], linewidth=1.0)
    ax.yaxis.grid(False)


# ----------------------------------------------------------------------
# Wykresy
# ----------------------------------------------------------------------
def plot_overview(df, st, t, split, outdir):
    cols = [(m, n) for m, n in METRICS if any(m in s for s in st.values())]
    variants = sorted(st, key=lambda v: -st[v].get("test_all_ok", (0,))[0])
    n = len(variants)
    ncol = 2 if len(cols) > 1 else 1
    nrow = int(np.ceil(len(cols) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.4 * ncol, max(3.2, 0.42 * n + 1.2) * nrow), squeeze=False)
    y = np.arange(n)[::-1]
    for ax, (m, name) in zip(axes.ravel(), cols):
        hgrid(ax, t)
        for yi, v in zip(y, variants):
            if m not in st[v]:
                continue
            mean, sd, vals = st[v][m]
            ax.barh(yi, mean, height=0.46, color=t[role(v)], zorder=2)
            if len(vals) > 1:
                ax.plot(vals, [yi] * len(vals), "o", ms=5, mfc=t["ink"], mec=t["surface"], mew=1.2, zorder=3, linestyle="none")
            note = " (z konstrukcji)" if m in BY_CONSTRUCTION.get(v, ()) else ""
            ax.text(max(mean, max(vals) if vals else mean) + 1.2, yi, f"{mean:.1f}{note}", va="center", fontsize=8.5, color=t["ink2"])
        ax.set_yticks(y)
        ax.set_yticklabels([label(v) for v in variants], fontsize=9, color=t["ink"])
        ax.set_xlim(0, 125)    # miejsce na opisy przy słupkach
        ax.set_title(name, color=t["ink"])
    for ax in axes.ravel()[len(cols):]:
        ax.axis("off")
    role_legend(fig, t, {role(v) for v in variants}, loc="upper right")      # legenda przy tytule, nie nad słupkami
    fig.suptitle(f"Ablacja ({MODEL}, split {split}): porównanie wariantów", x=0.01, ha="left", fontsize=13, color=t["ink"])
    fig.text(0.01, 0.0, f"Słupek = średnia z ziaren; kropki = pojedyncze ziarna. {rule_note(df)}.", color=t["ink2"],
             fontsize=8.5, ha="left", va="top")
    fig.tight_layout(rect=(0, 0.01, 1, 0.97))
    save(fig, outdir, "01_przeglad")


def plot_differences(dirname, df, st, t, split, outdir):
    if BASELINE not in st:
        print(f"  [różnice] brak wariantu bazowego '{BASELINE}' - pomijam")
        return None
    keys = [("all_ok", "różnica all_ok (pp)"), ("exact", "różnica exact (pp)")]
    rows = []
    for v in st:
        if v == BASELINE:
            continue
        r = {"variant": v}
        for key, _ in keys:
            a, b = per_example(dirname, df, v, key), per_example(dirname, df, BASELINE, key)
            if key in BY_CONSTRUCTION.get(v, ()):        # np. all_ok dla baseline_freq: nie porównujemy (z konstrukcji)
                r[key] = (np.nan,) * 4
            else:
                r[key] = paired_bootstrap(a, b, BOOTSTRAP) if a is not None and b is not None else (np.nan,) * 4
        rows.append(r)
    if not rows:
        return None
    rows.sort(key=lambda r: -np.nan_to_num(r["all_ok"][0], nan=-1e9))
    n = len(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, max(3.0, 0.45 * n + 1.4)), sharey=True)
    y = np.arange(n)[::-1]
    for ax, (key, name) in zip(axes, keys):
        hgrid(ax, t)
        ax.axvline(0, color=t["axis"], linewidth=1.2, zorder=1)
        for yi, r in zip(y, rows):
            mean, lo, hi, p = r[key]
            if not np.isfinite(mean):
                if key in BY_CONSTRUCTION.get(r["variant"], ()):   # wiersz pominięty celowo: pokaż dlaczego
                    ax.text(0, yi, "pominięty: spełnia z konstrukcji", va="center", ha="center", fontsize=8.5, color=t["ink2"])
                continue
            c = t[role(r["variant"])]
            sig = np.isfinite(p) and p < ALPHA
            ax.plot([lo, hi], [yi, yi], color=c, linewidth=2, solid_capstyle="round", zorder=2)
            ax.plot(mean, yi, "o", ms=9, mfc=c if sig else t["surface"], mec=c if sig else c, mew=2 if not sig else 1.5, zorder=3)
            ax.annotate(f"{mean:+.1f}", (hi, yi), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5, color=t["ink2"])
        ax.set_title(name, color=t["ink"])
        ax.set_xlabel("pp względem bazy  (← gorzej | lepiej →)", fontsize=9)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([label(r["variant"]) for r in rows], fontsize=9, color=t["ink"])
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=t["ink2"], markeredgecolor=t["ink2"], markersize=9,
                      label=f"istotne (p<{ALPHA})"),
               Line2D([0], [0], marker="o", color="none", markerfacecolor=t["surface"], markeredgecolor=t["ink2"], markeredgewidth=2,
                      markersize=9, label="nieistotne")]
    axes[1].legend(handles=handles, loc="lower right", fontsize=9, labelcolor=t["ink2"])
    fig.suptitle(f"Różnica względem bazy: {label(BASELINE)} ({MODEL}, split {split}); linia = 95% CI", x=0.01, ha="left",
                 fontsize=13, color=t["ink"])
    fig.text(0.01, 0.0, "CI = bootstrap po przykładach testowych; NIE uwzględnia zmienności ziaren (patrz odchylenie na wykresie 01). "
             f"{rule_note(df)}.", color=t["ink2"], fontsize=8.5, ha="left", va="top")
    fig.tight_layout(rect=(0, 0.01, 1, 0.95))
    save(fig, outdir, "02_roznice")
    return rows


def plot_learning_curve(df, st, t, split, outdir):
    fracs = [("10pct", 10), ("25pct", 25), ("", 100)]
    series = {}
    for init in ("pretrained", "scratch"):
        pts = []
        for tag, pct in fracs:
            name = init if not tag else f"{init}_{tag}"
            if name in st:
                pts.append((pct, name))
        if len(pts) > 1:
            series[init] = pts
    if not series:
        print("  [krzywa uczenia] brak wariantów *_25pct / *_10pct - pomijam")
        return
    metrics = [("test_all_ok", "all_ok (%)"), ("test_exact", "exact (%)")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    colors = {"pretrained": t["blue"], "scratch": t["orange"]}
    for ax, (m, name) in zip(axes, metrics):
        hgrid(ax, t)
        ax.yaxis.grid(True, color=t["grid"], linewidth=1.0)
        if "baseline_freq" in st and m in st["baseline_freq"]:
            b = st["baseline_freq"][m][0]
            ax.axhline(b, color=t["gray"], linewidth=1.5, zorder=1)
            ax.text(9, b, "bez uczenia", color=t["ink2"], fontsize=8.5, va="bottom", ha="left")
        for init, pts in series.items():
            xs = [p for p, _ in pts]
            mean = np.array([st[n][m][0] for _, n in pts])
            sd = np.array([st[n][m][1] for _, n in pts])
            ax.fill_between(xs, mean - sd, mean + sd, color=colors[init], alpha=0.10, linewidth=0)
            ax.plot(xs, mean, "-o", color=colors[init], linewidth=2, ms=8, mec=t["surface"], mew=2, label=init, zorder=3)
            ax.annotate(f"{init} {mean[-1]:.1f}", (xs[-1], mean[-1]), xytext=(9, 0), textcoords="offset points", va="center",
                        fontsize=9, color=t["ink"], annotation_clip=False)
        ax.set_xscale("log")
        ax.set_xticks([10, 25, 100])
        ax.set_xticklabels(["10%", "25%", "100%"])
        ax.minorticks_off()
        ax.set_xlabel("ilość danych fine-tuningu", fontsize=9)
        ax.set_title(name, color=t["ink"])
        ax.set_xlim(8, 100)
    axes[1].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=9, labelcolor=t["ink2"])
    fig.suptitle(f"Krzywa uczenia: ile danych potrzeba z pretreningiem i bez ({MODEL}, split {split})", x=0.01, ha="left",
                 fontsize=13, color=t["ink"])
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, outdir, "03_krzywa_uczenia")


def plot_tradeoff(st, t, split, outdir):
    pts = [(v, st[v]["test_exact"][0], st[v]["test_sample_novel"][0]) for v in st
           if "test_exact" in st[v] and "test_sample_novel" in st[v]]
    if len(pts) < 2:
        print("  [jakość vs nowość] za mało wariantów z próbkowaniem - pomijam")
        return
    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    ax.set_axisbelow(True)
    ax.grid(True, color=t["grid"], linewidth=1.0)
    for v, x, yv in pts:
        ax.plot(x, yv, "o", ms=10, color=t[role(v)], mec=t["surface"], mew=2, zorder=3)
    # etykiety: przesunięcia naprzemienne, by nie nachodziły na siebie
    xr = (max(p[1] for p in pts) - min(p[1] for p in pts)) or 1.0
    yr = (max(p[2] for p in pts) - min(p[2] for p in pts)) or 1.0
    placed = []
    for v, x, yv in sorted(pts, key=lambda p: (p[1], p[2])):
        k = sum(1 for px, py in placed if abs(px - x) < 0.12 * xr and abs(py - yv) < 0.06 * yr)   # ile etykiet już jest w pobliżu
        placed.append((x, yv))
        ax.annotate(label(v), (x, yv), xytext=(10, 8 + 13 * k), textcoords="offset points", fontsize=8.5, color=t["ink"],
                    ha="left")
    ax.set_xlabel("exact (%)  - odtworzenie linkera z bazy (beam)")
    ax.set_ylabel("sample_novel (%)  - nowe linkery wśród próbek")
    ax.set_title(f"Wierność bazie vs nowość ({MODEL}, split {split})", color=t["ink"])
    role_legend(ax, t, {role(v) for v, _, _ in pts}, loc="upper right")
    save(fig, outdir, "04_jakosc_vs_nowosc")


def plot_split_comparison(data, t, outdir):
    """data: {split: stats}. Dumbbell: ten sam wariant na różnych splitach."""
    splits = list(data)
    if len(splits) < 2:
        return
    common = [v for v in data[splits[0]] if all(v in data[s] for s in splits[1:])]
    if not common:
        return
    metrics = [("test_all_ok", "all_ok (%)"), ("test_exact", "exact (%)")]
    common.sort(key=lambda v: -data[splits[0]][v].get("test_all_ok", (0,))[0])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, max(3.0, 0.45 * len(common) + 1.4)), sharey=True)
    y = np.arange(len(common))[::-1]
    cols = {splits[0]: t["blue"], splits[1]: t["orange"]}
    for ax, (m, name) in zip(axes, metrics):
        hgrid(ax, t)
        for yi, v in zip(y, common):
            vals = [data[s][v][m][0] for s in splits if m in data[s][v]]
            if len(vals) == len(splits):
                ax.plot([min(vals), max(vals)], [yi, yi], color=t["axis"], linewidth=2, zorder=1)
            for s in splits:
                if m in data[s][v]:
                    ax.plot(data[s][v][m][0], yi, "o", ms=9, color=cols[s], mec=t["surface"], mew=2, zorder=3)
        ax.set_xlim(0, 105)
        ax.set_title(name, color=t["ink"])
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([label(v) for v in common], fontsize=9, color=t["ink"])
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=cols[s], markeredgecolor=t["surface"], markersize=9,
                      label=f"split {s}") for s in splits]
    axes[1].legend(handles=handles, loc="lower right", fontsize=9, labelcolor=t["ink2"])
    fig.suptitle(f"Ten sam wariant na różnych splitach ({MODEL})", x=0.01, ha="left", fontsize=13, color=t["ink"])
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, outdir, "05_porownanie_splitow")


def write_table(st, rows_diff, outdir, split):
    recs = []
    diff = {r["variant"]: r for r in (rows_diff or [])}
    for v, ms in st.items():
        rec = {"split": split, "variant": v, "nazwa": label(v)}
        for m, (mean, sd, _) in ms.items():
            rec[f"{m}_mean"], rec[f"{m}_sd"] = round(mean, 3), round(sd, 3)
        if v in diff:
            for key in ("all_ok", "exact"):
                d = diff[v][key]
                rec.update({f"diff_{key}": round(d[0], 2), f"diff_{key}_lo": round(d[1], 2), f"diff_{key}_hi": round(d[2], 2),
                            f"diff_{key}_p": round(d[3], 4)})
        recs.append(rec)
    os.makedirs(outdir, exist_ok=True)
    pd.DataFrame(recs).to_csv(os.path.join(outdir, "dane_wykresow.csv"), index=False)


# ----------------------------------------------------------------------
def main():
    themes = ["light", "dark"] if THEME == "both" else [THEME]
    data, dfs = {}, {}
    for split, d in SPLIT_DIRS.items():
        df = load(d) if os.path.isdir(d) else None
        if df is None:
            print(f"[{split}] brak wyników w {d} (model {MODEL}) - pomijam")
            continue
        dfs[split], data[split] = df, stats(df)
    if not data:
        raise SystemExit("Nie znaleziono wyników ablacji. Najpierw uruchom ablation.py.")

    for theme in themes:
        t = style(theme)
        suffix = "wykresy" if theme == "light" else "wykresy_ciemny"
        for split, df in dfs.items():
            d = SPLIT_DIRS[split]
            outdir = os.path.join(d, suffix)
            print(f"[{split}] motyw {theme} -> {outdir}")
            st = data[split]
            plot_overview(df, st, t, split, outdir)
            rows = plot_differences(d, df, st, t, split, outdir)
            plot_learning_curve(df, st, t, split, outdir)
            plot_tradeoff(st, t, split, outdir)
            if theme == themes[0]:
                write_table(st, rows, os.path.join(d, "wykresy"), split)
        if len(data) > 1:
            plot_split_comparison(data, t, os.path.join(abspath(f"ablation_porownanie_splitow{_TAG}"), suffix))
    print("Gotowe.")


if __name__ == "__main__":
    main()
