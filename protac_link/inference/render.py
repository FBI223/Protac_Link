"""
Wizualizacja wyników inferencji (results.json z infer.py): raport HTML, rysunki PNG per przypadek i wykres podsumowujący.
Nie potrzebuje modelu ani torcha, więc można przerysować gotowy wynik bez ponownego generowania:

    python -m protac_link.inference.render                           # najnowszy katalog w inference_runs/
    python -m protac_link.inference.render inference_runs/<nazwa>    # wskazany przebieg

Wyniki w katalogu przebiegu:
  report.html          samodzielny raport (obrazy wbudowane): podsumowanie scenariuszy + każdy przypadek z wejściem i wynikami
  cases/<id>.png       jeden rysunek na przypadek: wejście (warhead, ligand E3, linker z bazy) i wynik każdego scenariusza
  scenario_summary.png jak scenariusze (kombinacje tokenów) wpływają na poprawność, wierność bazie i nowość linkerów
  scenario_summary.csv te same liczby w tabeli

Kolory na wszystkich rysunkach: warhead = niebieski, linker = pomarańczowy, ligand E3 = turkusowy (patrz visualization/molecules.py).
Każdy rysunek ma podpisy: skąd pochodzi cząsteczka, jakie tokeny podano modelowi i czy wynik spełnia warunki.
"""
import base64
import glob
import html
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from protac_link.common.config import abspath  # noqa: E402
from protac_link.visualization.molecules import (ROLE_HEX, ROLE_LABEL, draw_fragment, draw_protac,  # noqa: E402
                                                 role_legend_html)

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"


# ----------------------------------------------------------------------
# Obrazy cząsteczek dla wyniku
# ----------------------------------------------------------------------
def sample_image(case, smp, size, fmt, full=True):
    """
    Obraz wygenerowanego linkera. full=True: cały PROTAC z kolorami ról (jeśli linker pasuje do warheadu i E3);
    w przeciwnym razie (albo gdy się nie składa) sam linker. None = niepoprawny SMILES, nie ma czego rysować.
    """
    if full:
        img = draw_protac(case["warhead"], case["e3"], smp["linker"], size, fmt)
        if img is not None:
            return img
    return draw_fragment(smp["linker"], "linker", (size[0] // 2 + 60, size[1] // 2 + 40) if full else size, fmt)


def pct_pool(sc):
    """% kandydatów z puli, którzy przeszli filtr jakości (łącznie po przypadkach; nan, gdy brak informacji o puli)."""
    pools = [s["pool"] for _, s in sc if s.get("pool")]
    total = sum(p["n"] for p in pools)
    return 100.0 * sum(p["passed"] for p in pools) / total if total else float("nan")


def stats_table(cases):
    """Statystyki na scenariusz (zbiorczo po wszystkich przypadkach): zachłanny wynik i próbki osobno oraz skuteczność filtra jakości."""
    rows = []
    names = list(dict.fromkeys(s["name"] for c in cases for s in c["scenarios"]))
    for name in names:
        sc = [(c, s) for c in cases for s in c["scenarios"] if s["name"] == name]
        greedy = [s["samples"][0] for _, s in sc]
        smp = [x for _, s in sc for x in s["samples"][1:]]
        valid_smp = [x for x in smp if x["valid"]]

        def pct(xs):
            xs = list(xs)
            return 100.0 * sum(xs) / len(xs) if xs else float("nan")

        rows.append({"scenariusz": name, "przypadki": len(sc),
                     "greedy_all_ok": pct(x["all_ok"] for x in greedy),
                     "greedy_len_ok": pct(x["len_ok"] for x in greedy if x["len_ok"] is not None),
                     "greedy_type_ok": pct(x["type_ok"] for x in greedy if x["type_ok"] is not None),
                     "greedy_span_ok": pct(x["span_ok"] for x in greedy if x.get("span_ok") is not None),
                     "greedy_identyczny_z_baza": pct(x["is_ref"] for x in greedy),
                     "probki_all_ok": pct(x["all_ok"] for x in smp),
                     "probki_nowe": pct(x["novel"] for x in valid_smp),
                     # filtr jakości (puste, gdy wynik pochodzi z wersji bez rankingu)
                     "pula_po_filtrze": pct_pool(sc), "ranking_niepusty": pct(bool(s["ranked"]) for _, s in sc if "ranked" in s)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Wykres podsumowujący scenariusze
# ----------------------------------------------------------------------
def summary_figure(df, path):
    """Dwa panele: poprawność (all_ok) oraz wierność bazie vs nowość. Słupki podpisane liczbami (nie tylko kolorem)."""
    n = len(df)
    y = np.arange(n)[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, max(3.2, 0.5 * n + 1.6)), sharey=True)
    panels = [("Poprawność wyniku (all_ok, %)", [("greedy_all_ok", "zachłanny (greedy)", BLUE), ("probki_all_ok", "próbkowane", ORANGE)]),
              ("Wierność bazie i nowość (%)", [("greedy_identyczny_z_baza", "greedy = linker z bazy", BLUE),
                                              ("probki_nowe", "próbki: nowy linker (spoza train)", ORANGE)])]
    for ax, (title, series) in zip(axes, panels):
        ax.set_axisbelow(True)
        ax.xaxis.grid(True, color=GRID)
        for k, (col, name, color) in enumerate(series):
            off = 0.2 if k == 0 else -0.2
            for yi, v in zip(y, df[col]):
                if np.isfinite(v):
                    ax.barh(yi + off, v, height=0.34, color=color, zorder=2)
                    ax.text(v + 1, yi + off, f"{v:.0f}", va="center", fontsize=8, color=INK2)
        ax.set_xlim(0, 112)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.spines[["top", "right"]].set_visible(False)
        # legenda pod osiami, żeby nie zasłaniała słupków
        ax.legend(handles=[Patch(color=c, label=nm) for _, nm, c in series], loc="upper center", bbox_to_anchor=(0.5, -0.08),
                  ncol=2, frameon=False, fontsize=8.5)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(df["scenariusz"], fontsize=9)
    fig.suptitle("Jak kombinacje tokenów wpływają na wynik (średnia po przypadkach)", x=0.01, ha="left", fontsize=13, color=INK)
    fig.text(0.01, 0.0, "all_ok = poprawny SMILES + linker da się wstawić między warhead i E3 + zgodność z podaną długością i typem "
                        "(tylko tam, gdzie je podano).", fontsize=8.5, color=INK2, va="top")
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------
# Rysunek PNG jednego przypadku
# ----------------------------------------------------------------------
def verdict_text(smp):
    """Krótki opis wyniku pod rysunkiem: długość, typ i werdykt."""
    if not smp["valid"]:
        return "✗ niepoprawny linker"
    base = f"linker: {smp['n_atoms']} at., {smp['type']}"
    flags = [("długość", smp["len_ok"]), ("typ", smp["type_ok"]), ("rozpiętość", smp.get("span_ok")), ("złożenie", smp["asm"])]
    marks = " ".join(f"{n} {'✓' if v else '✗'}" for n, v in flags if v is not None)
    return f"{base}\n{marks}  →  {'✓ OK' if smp['all_ok'] else '✗ nie spełnia'}"


def case_figure(case, path, cols=3):
    """Rysunek: wiersz wejścia (warhead, ligand E3, PROTAC z bazy) + wynik zachłanny każdego scenariusza, wszystko podpisane."""
    cells = []   # (obraz PIL albo None, tytuł, kolor tytułu)
    size = (460, 330)
    cells.append((draw_fragment(case["warhead"], "warhead", size, "png"),
                  f"WEJŚCIE: warhead\ncel: {case['target_name'] or '?'} (klasa {case['tgt_class']})", INK))
    cells.append((draw_fragment(case["e3"], "e3", size, "png"), f"WEJŚCIE: ligand E3\nklasa {case['e3_class']}", INK))
    if case["ref_linker"]:
        ref = {"linker": case["ref_linker"]}
        cells.append((draw_protac(case["warhead"], case["e3"], ref["linker"], size, "png"),
                      f"PROTAC z bazy (wzorzec)\nlinker: {case['length']} at., {case['link_type']}", INK))
    for s in case["scenarios"]:
        g = s["samples"][0]
        cells.append((sample_image(case, g, size, "png"),
                      f"{s['name']}  {s['tokens']}\n{verdict_text(g)}", "#008a17" if g["all_ok"] else "#c0282a"))
        top = s["ranked"][0] if s.get("ranked") else None       # najlepszy kandydat po filtrze (jeśli inny niż zachłanny)
        if top and top["linker"] != g["linker"]:
            sa = "" if top.get("sa") is None else f", SA {top['sa']:.2f}"
            cells.append((sample_image(case, top, size, "png"),
                          f"{s['name']} · #1 po filtrze (×{top['count']}{sa})\n{verdict_text(top)}", "#008a17"))
    rows = int(np.ceil(len(cells) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.0 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (img, title, color) in zip(axes.ravel(), cells):
        if img is not None:
            ax.imshow(img)
        else:
            ax.text(0.5, 0.5, "niepoprawny SMILES", ha="center", va="center", color=INK2, transform=ax.transAxes)
        ax.set_title(title, fontsize=8.5, color=color, loc="left")
    handles = [Patch(color=ROLE_HEX[r], label=ROLE_LABEL[r]) for r in ("warhead", "linker", "e3")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(f"Przypadek {case['id']}: {case['target_name'] or case['tgt_class']}, ligaza {case['e3_class']} (źródło: {case['source']})",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.005 + 0.0, "Tytuły scenariuszy: nazwa + tokeny podane modelowi; wynik zachłanny (greedy) oraz #1 po filtrze jakości, gdy różni się od greedy.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------
# Raport HTML
# ----------------------------------------------------------------------
CSS = """
body{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:24px auto;max-width:1280px;color:#191919;background:#fff;line-height:1.4}
h1{font-size:22px} h2{font-size:18px;margin-top:36px;border-bottom:1px solid #e7e7e7;padding-bottom:4px} h3{font-size:14px;margin:18px 0 4px}
.meta,.note{color:#666;font-size:13px} code{font-size:11.5px;background:#f4f4f4;padding:1px 4px;border-radius:3px;word-break:break-all}
.legend{display:flex;gap:18px;margin:10px 0;font-size:13px} .leg i{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:6px;vertical-align:-1px}
table{border-collapse:collapse;font-size:12.5px;margin:8px 0} td,th{border-bottom:1px solid #e7e7e7;padding:4px 10px;text-align:right} th:first-child,td:first-child{text-align:left}
.inputs,.cards{display:flex;flex-wrap:wrap;gap:10px;align-items:flex-start}
.box,.card{border:1px solid #e0e0e0;border-radius:6px;padding:6px;background:#fff} .card.ok{border-color:#008a17;border-width:2px} .card.bad{border-color:#ec4647;border-width:2px}
.cap{font-size:12px;margin:2px 0;max-width:420px} .scen{margin-top:14px} .tok{font-family:monospace;font-size:12px;color:#444}
.badges{display:flex;flex-wrap:wrap;gap:4px;margin-top:4px;max-width:420px} .b{font-size:11px;padding:1px 6px;border-radius:9px;border:1px solid}
.b.ok{color:#008a17;border-color:#008a17} .b.bad{color:#c0282a;border-color:#c0282a} .b.na{color:#777;border-color:#bbb} .b.info{color:#257de0;border-color:#257de0}
.noimg{width:200px;height:90px;display:flex;align-items:center;justify-content:center;color:#888;font-size:12px}
img.sum{max-width:100%} svg{max-width:100%;height:auto}
"""


def _b(text, state):
    """Znaczek (badge): state True = spełnione (✓), False = niespełnione (✗), None = nie dotyczy (–), 'info' = informacja."""
    cls, mark = {True: ("ok", "✓ "), False: ("bad", "✗ "), None: ("na", "– "), "info": ("info", "")}[state]
    return f'<span class="b {cls}">{mark}{html.escape(text)}</span>'


def sample_card(case, s, idx, ranked=False):
    """Karta jednego wyniku: obraz (PROTAC dla zachłannego i dla nr 1 rankingu, sam linker dla reszty), SMILES i znaczki warunków.
    ranked=True: karta z listy rankingowej (po filtrze jakości), tytuł z pozycją i częstością w puli."""
    x = s["ranked"][idx] if ranked else s["samples"][idx]
    greedy = idx == 0 and not ranked
    full = greedy or (ranked and idx == 0)
    img = sample_image(case, x, (400, 290) if full else (230, 160), "svg", full=full)
    body = img if img else '<div class="noimg">niepoprawny SMILES</div>'
    if ranked:
        title = f"#{idx + 1} w rankingu (wystąpił {x['count']}× w puli {s['pool']['n']})"
    else:
        title = "wynik zachłanny (greedy)" if greedy else f"próbka {idx}"
    desc = f"linker: {x['n_atoms']} at., {x['type']}" if x["valid"] else "niepoprawny linker"
    if x.get("sa") is not None:
        desc += f" · SA {x['sa']:.2f}"
    badges = [_b("poprawny SMILES", x["valid"]), _b("długość zgodna z [L_n]", x["len_ok"]), _b("typ zgodny z [LINK_x]", x["type_ok"]),
              _b("rozpiętość zgodna z [SPAN_n]", x.get("span_ok")), _b("pasuje między warhead i E3", x["asm"]),
              _b("nowy (spoza train)" if x["novel"] else "znany z train", "info") if x["valid"] else ""]
    if x.get("pains_linker") is not None:
        badges.append(_b("bez PAINS w linkerze", not x["pains_linker"]))
    if x["is_ref"]:
        badges.append(_b("= linker z bazy", "info"))
    return (f'<div class="card {"ok" if x["all_ok"] else "bad"}">{body}<div class="cap"><b>{title}</b> · {desc}</div>'
            f'<div class="cap"><code>{html.escape(x["linker"])}</code></div><div class="badges">{"".join(badges)}</div></div>')


def case_html(case):
    ref = case["ref_linker"]
    box = lambda svg, cap: f'<div class="box">{svg or ""}<div class="cap">{cap}</div></div>'
    inputs = [box(draw_fragment(case["warhead"], "warhead", (280, 220)),
                  f"<b>Warhead</b> (wejście) · cel: {html.escape(case['target_name'] or '?')} · klasa {case['tgt_class']}"),
              box(draw_fragment(case["e3"], "e3", (280, 220)), f"<b>Ligand E3</b> (wejście) · klasa {case['e3_class']}")]
    if ref:
        inputs.append(box(draw_fragment(ref, "linker", (260, 180)),
                          f"<b>Linker z bazy</b> (wzorzec) · {case['length']} at., {case['link_type']}"))
        inputs.append(box(draw_protac(case["warhead"], case["e3"], ref, (420, 300)), "<b>PROTAC z bazy</b> (warhead + linker + E3)"))
    parts = [f'<h2>Przypadek {case["id"]}: {html.escape(case["target_name"] or case["tgt_class"])}, ligaza {case["e3_class"]}'
             f' <span class="meta">(źródło: {case["source"]})</span></h2>',
             f'<div class="inputs">{"".join(inputs)}</div>']
    for s in case["scenarios"]:
        cards = "".join(sample_card(case, s, i) for i in range(len(s["samples"])))
        ranking = ""
        if s.get("pool"):
            pool = s["pool"]
            head = (f'<div class="note">Ranking po filtrze jakości (all_ok + brak PAINS w linkerze + SA ≤ SA_MAX): z puli {pool["n"]} kandydatów '
                    f'({pool["unique"]} unikalnych) filtr przeszło {pool["passed"]} ({pool["unique_passed"]} unikalnych).</div>')
            top = "".join(sample_card(case, s, i, ranked=True) for i in range(len(s["ranked"])))
            ranking = head + (f'<div class="cards">{top}</div>' if top else '<div class="note"><b>Żaden kandydat nie przeszedł filtra.</b></div>')
        parts.append(f'<div class="scen"><h3>{html.escape(s["name"])} <span class="meta">— {html.escape(s["desc"])}</span></h3>'
                     f'<div class="tok">tokeny: {html.escape(s["tokens"])}</div><div class="cards">{cards}</div>{ranking}</div>')
    return "\n".join(parts)


def df_html(df):
    """Tabela podsumowania scenariuszy (liczby w %)."""
    head = "".join(f"<th>{c}</th>" for c in df.columns)
    rows = "".join("<tr>" + "".join(f"<td>{v:.0f}</td>" if isinstance(v, float) and np.isfinite(v)
                                    else f"<td>{'–' if isinstance(v, float) else v}</td>" for v in r) + "</tr>"
                   for r in df.itertuples(index=False))
    return f"<table><tr>{head}</tr>{rows}</table>"


def write_html(data, df, summary_png, path):
    meta = data["meta"]
    img = base64.b64encode(open(summary_png, "rb").read()).decode()
    head = f"""<h1>Inferencja modelu {html.escape(meta['model'])}</h1>
<div class="meta">split: {meta['split']} · ziarno {meta['seed']} · pokazanych wyników na scenariusz: {meta['samples']} (1 zachłanny + próbkowane, T={meta['temperature']}, top-p {meta['top_p']}) · pula do rankingu: {meta.get('candidates', '–')}, SA ≤ {meta.get('sa_max', '–')} · {meta['date']}</div>
{role_legend_html()}
<p class="note"><b>Jak czytać.</b> Model dostaje warhead i ligand E3 z punktami przyłączenia (*) oraz tokeny sterujące
([L_n] długość linkera, [LINK_x] typ, [SPAN_n] rozpiętość = liczba wiązań między punktami przyłączenia, [E3_x] klasa ligazy, [TGT_x] klasa celu) i generuje linker. Każdy scenariusz to inna kombinacja
tokenów dla tej samej pary. Rysunek przedstawia PROTAC złożony z warheadu, wygenerowanego linkera i ligandu E3 (kolory jak w legendzie).
Zielona ramka = wynik spełnia warunki (all_ok), czerwona = nie; znaczki ✓/✗/– mówią, który warunek jest spełniony, a – oznacza,
że warunku nie podano w tokenach (np. [L_AUTO]).</p>
<h2>Podsumowanie scenariuszy</h2>
<img class="sum" src="data:image/png;base64,{img}">
{df_html(df.round(1))}
<p class="note">Kolumny w %: greedy_* = wynik zachłanny, probki_* = wyniki próbkowane; greedy_len_ok / type_ok / span_ok liczone tylko tam, gdzie scenariusz podaje długość / typ / rozpiętość.
pula_po_filtrze = odsetek kandydatów z puli, którzy przeszli filtr jakości (all_ok + brak PAINS w linkerze + SA ≤ SA_MAX); ranking_niepusty = odsetek przypadków, dla których cokolwiek przeszło filtr.</p>"""
    body = "\n".join(case_html(c) for c in data["cases"])
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"<!DOCTYPE html><html lang='pl'><head><meta charset='utf-8'><title>Inferencja {html.escape(meta['model'])}</title>"
                f"<style>{CSS}</style></head><body>{head}{body}</body></html>")


# ----------------------------------------------------------------------
def render_run(run_dir):
    """Rysuje cały przebieg: tabela i wykres scenariuszy, PNG per przypadek, raport HTML."""
    data = json.load(open(os.path.join(run_dir, "results.json"), encoding="utf-8"))
    cases = [c for c in data["cases"] if c["scenarios"]]
    if not cases:
        raise SystemExit("results.json nie zawiera wyników (wszystkie wejścia były za długie?).")
    df = stats_table(cases)
    df.to_csv(os.path.join(run_dir, "scenario_summary.csv"), index=False)
    summary_png = os.path.join(run_dir, "scenario_summary.png")
    summary_figure(df, summary_png)
    os.makedirs(os.path.join(run_dir, "cases"), exist_ok=True)
    for c in cases:
        case_figure(c, os.path.join(run_dir, "cases", f"{c['id']}.png"))
    write_html({**data, "cases": cases}, df, summary_png, os.path.join(run_dir, "report.html"))
    print(f"Zapisano: {os.path.join(run_dir, 'report.html')}, cases/*.png, scenario_summary.png")


def latest_run():
    runs = sorted(glob.glob(os.path.join(abspath("inference_runs"), "*", "results.json")), key=os.path.getmtime)
    if not runs:
        raise SystemExit("Brak wyników w inference_runs/. Najpierw uruchom: python -m protac_link.inference.infer")
    return os.path.dirname(runs[-1])


if __name__ == "__main__":
    render_run(sys.argv[1] if len(sys.argv) > 1 else latest_run())
