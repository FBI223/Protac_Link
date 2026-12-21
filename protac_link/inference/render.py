"""
Wizualizacja wyników inferencji (results.json z infer.py): czytelny raport HTML, rysunki PNG per przypadek i wykres podsumowujący.
Nie potrzebuje modelu ani torcha, więc można przerysować gotowy wynik bez ponownego generowania:

    python -m protac_link.inference.render                           # najnowszy katalog w inference_runs/
    python -m protac_link.inference.render inference_runs/<nazwa>    # wskazany przebieg

Wyniki w katalogu przebiegu:
  report.html          samodzielny raport (obrazy wbudowane); wnioski na początku, szczegóły w dodatkach na końcu:
                         1. Wnioski w skrócie: kilka kart z werdyktem (DZIAŁA / CZĘŚCIOWO / NIE DZIAŁA) i liczbami, co z tego wynika, czego nie wiemy
                         2. Jak działa model (mini-wykład): zadanie, wejście i wyjście, tokeny, trening i dane, AUTO i ORACLE, generowanie i poziomy nowości, wyniki z całego testu
                         Dodatek A: testy T1 bez wskazówek | T2 długość, typ, rozpiętość | T3 ORACLE | T4 geometria 3D | T5 potencja | T6 nowość i temperatura
                                    (każdy: pytanie, metoda, oczekiwanie, wynik, wniosek) oraz zbiorcze podsumowanie scenariuszy
                         Dodatek B: przypadki (wejście, scenariusze, zmierzona geometria, ranking)  |  C: ograniczenia  |  D: słownik znaczków i filtra
  cases/<id>.png       jeden rysunek na przypadek: wejście (warhead, ligand E3, linker z bazy) i wynik kluczowych scenariuszy
  scenario_summary.png cztery panele: poprawność, zgodność z tokenami, nowość, skuteczność filtra jakości (scenariusze wymiarów linkera)
  geometry_test.png    test T4: trafienie w żądaną geometrię z żądaniem i bez (linia bazowa = scenariusz auto)
  temperature_test.png test T6: ile różnych sensownych i nowych linkerów daje beam search i próbkowanie w różnych temperaturach
  scenario_summary.csv te same liczby w tabeli

Kolory na wszystkich rysunkach: warhead = niebieski, linker = pomarańczowy, ligand E3 = turkusowy (patrz visualization/molecules.py).
Każdy rysunek ma podpisy: skąd pochodzi cząsteczka, jakie tokeny podano modelowi i czy wynik spełnia warunki.
"""
import base64
import glob
import html
import json
import os
import re
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from protac_link.common.config import abspath  # noqa: E402
from protac_link.inference import report_sections as RS  # noqa: E402
from protac_link.visualization.molecules import (ROLE_HEX, ROLE_LABEL, draw_fragment, draw_protac,  # noqa: E402
                                                 role_legend_html)

RANK_SHOW = 4        # ile pozycji rankingu rysować w HTML (results.json ma pełny ranking; więcej kart = dużo cięższy plik)
BLUE, ORANGE, TEAL = ROLE_HEX["warhead"], ROLE_HEX["linker"], ROLE_HEX["e3"]
INK, INK2, GRID, GREEN, RED = "#191919", "#555555", "#e3e3e3", "#0a7d2c", "#c0282a"

# ----------------------------------------------------------------------
# Słowniki objaśnień (używane w raporcie i na rysunkach)
# ----------------------------------------------------------------------
TYPE_HELP = {"PEG": "zawiera jednostkę glikolu etylenowego -CH2CH2O- (elastyczny, dobrze rozpuszczalny)",
             "ALKYL": "łańcuch co najmniej 3 grup CH2 (elastyczny, tłusty)",
             "CYCLIC": "zawiera pierścień (np. piperazyna, fenyl, triazol), bez łańcucha PEG/alkilowego (sztywniejszy)",
             "LINEAR": "pozostałe łańcuchy: amidy, aminy, alkiny, krótkie odcinki (bez pierścienia)"}
TOKEN_FAMILY = {"L": ("Długość linkera", "l"), "LINK": ("Typ linkera", "k"), "SPAN": ("Rozpiętość linkera", "s"),
                "E3": ("Klasa ligazy E3", "e"), "TGT": ("Klasa białka docelowego", "t"), "POTENCY": ("Potencja degradacji", "p"),
                "DIST": ("Odległość końców linkera (3D)", "d"), "ANG": ("Kąt wyjść z linkera (3D)", "a"), "SHAPE": ("Kształt linkera (3D)", "h")}
NEUTRAL = {"AUTO", "ANY", "UNK"}                           # wartości „bez wskazówki”
TOKEN_RE = re.compile(r"\[(L|LINK|SPAN|E3|TGT|POTENCY|DIST|ANG|SHAPE)_([A-Z0-9_]+)\]")
ANG_TEXT = {"1": "kąt najmniejszy: końce zawinięte ku sobie", "2": "kąt mały do średniego", "3": "kąt średni do dużego",
            "4": "kąt największy: końce patrzą od siebie"}
SHAPE_TEXT = {"ROD": "bardzo wydłużony (pałeczka)", "MID": "pośredni", "COMPACT": "zbity (zwinięty)"}
POT_TEXT = {"HIGH": "DC50 <= 10 nM (silny degrader)", "MED": "DC50 10-100 nM", "LOW": "DC50 > 100 nM (słaby)"}


def explain_token(fam, val):
    """Token sterujący -> (nazwa pola, wartość po polsku, czy to wartość neutralna „bez wskazówki”)."""
    name = TOKEN_FAMILY[fam][0]
    if val in NEUTRAL:
        return name, "bez wskazówki (model wybiera sam)", True
    if fam == "L":
        return name, f"{val} atomów ciężkich", False
    if fam == "SPAN":
        return name, f"{val} wiązań między punktami przyłączenia", False
    if fam == "DIST":
        return name, f"{val}-{int(val) + 2} Å (mediana z konformerów)", False
    if fam == "ANG":
        return name, ANG_TEXT.get(val, val), False
    if fam == "SHAPE":
        return name, SHAPE_TEXT.get(val, val), False
    if fam == "POTENCY":
        return name, POT_TEXT.get(val, val), False
    return name, val, False


def token_chips(tokens):
    """Napis z tokenami '[L_11] [LINK_PEG] ...' -> HTML: kolorowe plakietki z tokenem i jego znaczeniem po polsku."""
    out = []
    for m in TOKEN_RE.finditer(tokens):
        fam, val = m.group(1), m.group(2)
        name, text, neutral = explain_token(fam, val)
        cls = "chip neutral" if neutral else f"chip {TOKEN_FAMILY[fam][1]}"
        out.append(f'<span class="{cls}"><code>{html.escape(m.group(0))}</code><span><b>{name}:</b> {html.escape(text)}</span></span>')
    return "".join(out)


def pct_text(v, digits=0):
    return "–" if v is None or not np.isfinite(v) else f"{v:.{digits}f}%"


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


# ----------------------------------------------------------------------
# Statystyki scenariuszy
# ----------------------------------------------------------------------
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
                     "pula_po_filtrze": pct_pool(sc),
                     "ranking_niepusty": pct(bool(s["ranked"]) for _, s in sc if "ranked" in s)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Wykres podsumowujący scenariusze (4 panele)
# ----------------------------------------------------------------------
PANELS = [
    ("A. Czy wynik jest poprawny?", "all_ok: poprawny SMILES + da się złożyć PROTAC + zgodność z podanymi tokenami",
     [("greedy_all_ok", "zachłanny (greedy)", BLUE), ("probki_all_ok", "próbkowane", ORANGE)]),
    ("B. Czy model słucha tokenów? (greedy)", "% wyników zgodnych z tokenem; brak słupka (–) = tokenu nie podano w tym scenariuszu",
     [("greedy_len_ok", "długość [L_n]", BLUE), ("greedy_type_ok", "typ [LINK_x]", ORANGE), ("greedy_span_ok", "rozpiętość [SPAN_n]", TEAL)]),
    ("C. Nowość i zgodność z bazą", "czy model kopiuje bazę, czy proponuje coś nowego",
     [("greedy_identyczny_z_baza", "greedy = linker z bazy", BLUE), ("probki_nowe", "próbki: nowy linker (spoza train)", ORANGE)]),
    ("D. Filtr jakości (brak PAINS w linkerze, SA)", "ile kandydatów z puli zostaje po filtrze i w ilu przypadkach cokolwiek zostaje",
     [("pula_po_filtrze", "kandydaci z puli, którzy przeszli filtr", BLUE), ("ranking_niepusty", "przypadki z niepustym rankingiem", ORANGE)]),
]


def summary_figure(df, path):
    """
    Cztery panele ze słupkami poziomymi (wiersz = scenariusz, w nawiasie liczba przypadków). Każdy panel ma tytuł, objaśnienie,
    oś 0-100% z podziałką co 25 i legendę; słupki są podpisane liczbami, więc kolor nie jest jedyną informacją.
    """
    n = len(df)
    panel_h = max(3.6, 0.68 * n + 2.0)
    fig, axes = plt.subplots(2, 2, figsize=(17, 2 * panel_h + 2.2))
    labels = [f"{r.scenariusz}  (n={r.przypadki})" for r in df.itertuples()]
    y = np.arange(n)[::-1]
    for ax, (title, subtitle, series) in zip(axes.ravel(), PANELS):
        ax.set_axisbelow(True)
        ax.xaxis.grid(True, color=GRID, linewidth=1)
        k = len(series)
        h = 0.78 / k
        for si, (col, name, color) in enumerate(series):
            off = (si - (k - 1) / 2) * h * -1                   # pierwszy słupek na górze
            for yi, v in zip(y, df[col]):
                if np.isfinite(v):
                    ax.barh(yi + off, v, height=h * 0.9, color=color, zorder=2)
                    ax.text(v + 1.5, yi + off, f"{v:.0f}%", va="center", fontsize=10, color=INK2)
                else:
                    ax.text(1.5, yi + off, "–", va="center", fontsize=10, color="#999999")
        ax.set_xlim(0, 118)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=11)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=11)
        ax.set_ylim(-0.6, n - 0.4)
        ax.tick_params(length=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#bbbbbb")
        ax.text(0, 1.115, title, transform=ax.transAxes, fontsize=14, fontweight="bold", color=INK, va="bottom")
        ax.text(0, 1.04, subtitle, transform=ax.transAxes, fontsize=10.5, color=INK2, va="bottom")
        ax.legend(handles=[Patch(color=c, label=nm) for _, nm, c in series], loc="upper left", bbox_to_anchor=(0, -0.07),
                  ncol=min(k, 3), frameon=False, fontsize=10.5, handlelength=1.4, columnspacing=1.6)
    fig.suptitle("Jak kombinacje tokenów wpływają na wynik (średnia po przypadkach; n = liczba przypadków w scenariuszu)",
                 x=0.01, ha="left", fontsize=16, color=INK)
    fig.text(0.01, 0.005, "Greedy = jeden, najbardziej prawdopodobny wynik modelu. Próbkowane = wyniki losowane z rozkładu modelu (różnorodne, ale "
                          "częściej błędne).\nWszystkie liczby to odsetki (0-100%). Przy małym n (kilka przypadków) różnice rzędu kilkunastu punktów "
                          "to przypadek, nie wniosek.", fontsize=10.5, color=INK2, va="bottom")
    fig.tight_layout(rect=(0, 0.045, 1, 0.955), h_pad=4.5, w_pad=3.5)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------
# Rysunek PNG jednego przypadku
# ----------------------------------------------------------------------
def verdict_text(smp):
    """Krótki opis wyniku pod rysunkiem: długość, typ i werdykt."""
    if not smp["valid"]:
        return "✗ niepoprawny linker"
    sa = f" · SA {smp['sa']:.1f}" if smp.get("sa") is not None else ""
    base = f"linker: {smp['n_atoms']} at., {smp['type']}{sa}"
    flags = [("długość", smp["len_ok"]), ("typ", smp["type_ok"]), ("rozpiętość", smp.get("span_ok")), ("złożenie", smp["asm"])]
    g = smp.get("geom")
    if g:                                                       # zmierzona geometria; ✓/✗ tylko dla cech, o które prosił token
        base += f"\n3D: {g['dist']:.1f} Å · kąt {g['ang']} · {g['shape']}"
        flags += [("odległość", g.get("dist_ok")), ("kąt", g.get("ang_ok")), ("kształt", g.get("shape_ok"))]
    items = [f"{n} {'✓' if v else '✗'}" for n, v in flags if v is not None]
    marks = "\n".join("  ".join(items[i:i + 4]) for i in range(0, len(items), 4))       # po 4 znaczki w wierszu, żeby nie wychodziły poza kolumnę
    return f"{base}\n{marks}  →  {'✓ OK' if smp['all_ok'] else '✗ nie spełnia'}"


def case_figure(case, path, cols=3):
    """
    Rysunek przypadku w trzech częściach: WEJŚCIE (warhead, ligand E3, PROTAC z bazy), WYNIKI (wynik zachłanny każdego scenariusza
    i - gdy inny - najlepszy kandydat po filtrze). Pod każdym wynikiem: tokeny, opis scenariusza i werdykt.
    """
    size = (560, 400)
    inputs = [(draw_fragment(case["warhead"], "warhead", size, "png"), "Warhead (ligand białka docelowego)",
               f"cel: {case['target_name'] or '?'} · klasa {case['tgt_class']}", INK),
              (draw_fragment(case["e3"], "e3", size, "png"), "Ligand E3 (ligaza)", f"klasa {case['e3_class']}", INK)]
    if case["ref_linker"]:
        inputs.append((draw_protac(case["warhead"], case["e3"], case["ref_linker"], size, "png"), "PROTAC z bazy (wzorzec)",
                       f"linker wzorcowy: {case['length']} at., {case['link_type']}", INK))
    results = []
    shown = [s for s in case["scenarios"] if s["name"] in RS.CORE] or case["scenarios"][:9]     # na rysunku tylko kluczowe scenariusze (reszta jest w raporcie HTML)
    for s in shown:
        g = s["samples"][0]
        desc = "\n".join(textwrap.wrap(s["desc"], 58))
        results.append((sample_image(case, g, size, "png"), s["name"] + "  ·  wynik zachłanny (greedy)",
                        "\n".join(textwrap.wrap(s["tokens"], 62)) + f"\n{desc}", verdict_text(g), GREEN if g["all_ok"] else RED))
        top = s["ranked"][0] if s.get("ranked") else None       # najlepszy kandydat po filtrze (jeśli inny niż zachłanny)
        if top and top["linker"] != g["linker"]:
            sa = "" if top.get("sa") is None else f", SA {top['sa']:.2f}"
            results.append((sample_image(case, top, size, "png"), s["name"] + f"  ·  #1 po filtrze (×{top['count']} w puli{sa})",
                            "ten sam scenariusz, najlepszy kandydat po filtrze jakości", verdict_text(top), GREEN))
    n_rows = int(np.ceil(len(results) / cols))
    strip_h, gap_h, img_h, txt_h, in_txt_h = 0.5, 0.45, 4.3, 2.4, 0.6      # txt_h: tokeny (2 wiersze) + opis (do 3) + werdykt (3), więc wysoki wiersz tekstu
    height = 1.8 + 2 * (strip_h + gap_h) + img_h + in_txt_h + (img_h + txt_h) * n_rows + 0.9
    fig = plt.figure(figsize=(6.3 * cols, height))
    ratios = [strip_h, gap_h, img_h, in_txt_h, strip_h, gap_h] + [r for _ in range(n_rows) for r in (img_h, txt_h)]
    gs = fig.add_gridspec(len(ratios), cols, height_ratios=ratios, hspace=0.02, wspace=0.06,
                          left=0.015, right=0.985, top=1 - 1.8 / height, bottom=0.9 / height)

    def strip(row, text):
        ax = fig.add_subplot(gs[row, :])
        ax.axis("off")
        ax.add_patch(plt.Rectangle((0, 0.08), 1, 0.84, transform=ax.transAxes, color="#ececec", zorder=0))
        ax.text(0.008, 0.5, text, transform=ax.transAxes, fontsize=14, fontweight="bold", color=INK, va="center")

    def cell(row, col, img, title, info, verdict, color):
        """Komórka = pole z obrazem (tytuł nad nim) + osobne pole z tekstem pod spodem (tokeny, opis, werdykt), więc nic się nie nakłada."""
        ax = fig.add_subplot(gs[row, col])
        ax.axis("off")
        if img is not None:
            ax.imshow(img)
        else:
            ax.text(0.5, 0.5, "niepoprawny SMILES", ha="center", va="center", color=INK2, fontsize=13, transform=ax.transAxes)
        ax.set_title(title, fontsize=12.5, fontweight="bold", color=color, loc="left", pad=6)
        tx = fig.add_subplot(gs[row + 1, col])
        tx.axis("off")
        tx.text(0, 1, info, transform=tx.transAxes, fontsize=10.5, color=INK2, va="top", linespacing=1.4)
        if verdict:
            tx.text(0, 0.47, verdict, transform=tx.transAxes, fontsize=10.8, color=color, va="top", linespacing=1.4, fontweight="bold")

    strip(0, "1. WEJŚCIE — to dostaje model (dwa fragmenty z punktami przyłączenia *)")
    for j, (img, title, sub, color) in enumerate(inputs):
        cell(2, j, img, title, sub, "", color)
    strip(4, "2. WYNIKI — linker (pomarańczowy) wygenerowany dla różnych kombinacji tokenów; zielony = spełnia warunki, czerwony = nie")
    for i, (img, title, info, verdict, color) in enumerate(results):
        cell(6 + 2 * (i // cols), i % cols, img, title, info, verdict, color)

    fig.suptitle(f"Przypadek {case['id']}: {case['target_name'] or case['tgt_class']}, ligaza {case['e3_class']} (źródło: {case['source']})",
                 x=0.015, y=1 - 0.3 / height, ha="left", fontsize=19, fontweight="bold", color=INK)
    fig.text(0.015, 1 - 0.8 / height, "PROTAC = warhead (wiąże białko docelowe) + linker + ligand E3 (wiąże ligazę, która oznacza białko do rozkładu). "
             "Model dostaje oba końce i tokeny sterujące, a generuje linker.", fontsize=11.5, color=INK2, va="center")
    handles = [Patch(color=ROLE_HEX[r], label=ROLE_LABEL[r]) for r in ("warhead", "linker", "e3")]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.015, 1 - 1.3 / height), ncol=3, frameon=False, fontsize=12)
    fig.text(0.015, 0.4 / height, "Tokeny: [L_n] długość linkera, [LINK_x] typ, [SPAN_n] rozpiętość, [POTENCY_x] potencja, [DIST_n] odległość końców (Å), [ANG_x] kąt, "
             "[SHAPE_x] kształt;\nAUTO / UNK = bez wskazówki. 3D = zmierzona geometria wyniku. SA = łatwość syntezy (1 łatwo, 10 trudno).",
             fontsize=10.5, color=INK2, va="center")
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------
# Raport HTML
# ----------------------------------------------------------------------
CSS = """
*{box-sizing:border-box}
body{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:0;color:#191919;background:#f6f7f9;line-height:1.55;font-size:16px}
main{max-width:1240px;margin:0 auto;padding:0 28px 80px}
nav{position:sticky;top:0;z-index:10;background:#191919;color:#fff;padding:10px 28px;font-size:14.5px;display:flex;gap:22px;flex-wrap:wrap;align-items:center}
nav a{color:#dfe9ff;text-decoration:none} nav a:hover{text-decoration:underline} nav b{color:#fff;margin-right:6px}
h1,h2,.scen,.def{scroll-margin-top:64px}
h1{font-size:32px;margin:34px 0 4px} h2{font-size:26px;margin:54px 0 10px;padding-bottom:8px;border-bottom:3px solid #191919}
h3{font-size:20px;margin:30px 0 6px} h4{font-size:16px;margin:18px 0 6px;color:#333}
.meta{color:#666;font-size:14.5px} .note{color:#555;font-size:15px} code{font-size:13px;background:#eef0f3;padding:1px 5px;border-radius:4px;word-break:break-all}
.panel{background:#fff;border:1px solid #dde0e5;border-radius:10px;padding:18px 22px;margin:14px 0}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:14px}
.def{background:#fff;border:1px solid #dde0e5;border-radius:10px;padding:14px 18px} .def h4{margin:0 0 4px;font-size:17px} .def p{margin:4px 0;font-size:15px}
.legend{display:flex;gap:22px;margin:10px 0;font-size:15px;flex-wrap:wrap} .leg i{display:inline-block;width:14px;height:14px;border-radius:3px;margin-right:7px;vertical-align:-2px}
.flow{display:flex;flex-wrap:wrap;gap:28px 30px;align-items:stretch;margin:12px 0}
.flow div{background:#fff;border:1px solid #c9ced6;border-radius:8px;padding:10px 14px;font-size:14.5px;flex:1;min-width:150px;position:relative}
.flow div+div:before{content:"\\2192";position:absolute;left:-25px;top:50%;transform:translateY(-50%);font-size:20px;color:#888}
.flow b{display:block;font-size:15.5px}
table{border-collapse:collapse;font-size:14.5px;margin:10px 0;background:#fff;width:100%} td,th{border-bottom:1px solid #e3e5e8;padding:7px 11px;text-align:right}
th{background:#eef0f3;font-weight:600;vertical-align:bottom;font-size:13.5px} th:first-child,td:first-child{text-align:left} td.l,th.l{text-align:left}
tr:nth-child(even) td{background:#fafbfc}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0}
.chip{display:inline-flex;flex-direction:column;border:1.5px solid;border-radius:8px;padding:4px 10px;font-size:13.5px;line-height:1.35;background:#fff}
.chip code{background:none;padding:0;font-weight:700;font-size:13.5px}
.chip.l{border-color:#257de0} .chip.k{border-color:#f47230} .chip.s{border-color:#00b894} .chip.e{border-color:#6a4ce2} .chip.t{border-color:#f2a600}
.chip.p{border-color:#c0282a} .chip.d{border-color:#0a7d2c} .chip.a{border-color:#8a5a00} .chip.h{border-color:#7a3fb5}
.test{background:#fff;border:1px solid #dde0e5;border-radius:10px;padding:8px 22px 18px;margin:22px 0}
.test h3{margin:12px 0 8px;font-size:22px} .tid{background:#191919;color:#fff;border-radius:6px;padding:1px 9px;margin-right:8px;font-size:18px}
.tgrid{display:grid;grid-template-columns:130px 1fr;gap:8px 16px;margin:8px 0} .tlab{font-weight:700;color:#555;font-size:14px;text-transform:uppercase;letter-spacing:.03em}
.tres{margin:14px 0;padding:12px 14px;background:#f6f8fb;border-radius:8px} .tcon{margin:8px 0 2px;padding:10px 14px;border:2px solid #257de0;border-radius:8px;background:#f2f7fe}
.vgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:14px;margin:14px 0}
.vcard{background:#fff;border:1px solid #dde0e5;border-radius:10px;padding:14px 18px} .vcard p{margin:6px 0;font-size:15.5px}
.vh{display:flex;gap:10px;align-items:center;margin-bottom:4px;font-size:17px} .more{font-size:13.5px;color:#257de0}
.verd{font-size:12px;font-weight:700;border-radius:5px;padding:2px 8px;color:#fff;letter-spacing:.03em;white-space:nowrap}
.verd.ok{background:#0a7d2c} .verd.part{background:#9a6200} .verd.no{background:#c0282a}
h2.appx{margin-top:80px;border-bottom-color:#9aa0a6;color:#444}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:12px 0}
.stat{background:#f6f8fb;border:1px solid #dde0e5;border-radius:10px;padding:12px 14px} .sv{font-size:30px;font-weight:700;color:#191919} .sl{font-size:14.5px;font-weight:600}
.sh{font-size:13px;color:#666;margin-top:2px}
pre.io{background:#191919;color:#e9eef7;padding:12px 14px;border-radius:8px;white-space:pre-wrap;word-break:break-all;font-size:13px;line-height:1.5}
pre.io.out{background:#3a2308;color:#ffd9b3}
.chip.neutral{border-style:dashed;border-color:#aaa;color:#777} .chip.neutral code{font-weight:400}
.inputs,.cards{display:flex;flex-wrap:wrap;gap:14px;align-items:flex-start}
.box,.card{border:1px solid #d5d9df;border-radius:8px;padding:8px;background:#fff}
.card.ok{border:2.5px solid #0a7d2c} .card.bad{border:2.5px solid #ec4647} .card h5{margin:2px 0 4px;font-size:15px}
.cap{font-size:14px;margin:3px 0;max-width:440px} .badges{display:flex;flex-wrap:wrap;gap:5px;margin-top:6px;max-width:440px}
.b{font-size:12.5px;padding:2px 8px;border-radius:10px;border:1px solid;background:#fff;white-space:nowrap}
.b.ok{color:#0a7d2c;border-color:#0a7d2c} .b.bad{color:#c0282a;border-color:#c0282a} .b.na{color:#777;border-color:#bbb} .b.info{color:#257de0;border-color:#257de0}
.noimg{width:220px;height:90px;display:flex;align-items:center;justify-content:center;color:#888;font-size:13.5px}
.scen{background:#fff;border:1px solid #dde0e5;border-radius:10px;padding:6px 20px 16px;margin:18px 0}
.scen h3{margin-top:14px} .tag{font-size:12px;font-weight:600;color:#fff;background:#666;border-radius:4px;padding:1px 7px;vertical-align:3px}
details{margin:12px 0} summary{cursor:pointer;font-weight:600;font-size:15px;padding:4px 0}
.ok-t{color:#0a7d2c;font-weight:600} .bad-t{color:#c0282a;font-weight:600}
.key li{margin:4px 0} img.sum{max-width:100%;border:1px solid #dde0e5;border-radius:8px;background:#fff}
svg{max-width:100%;height:auto} .how{font-size:15px} .how li{margin:3px 0}
.pool{font-size:14px;color:#555;margin:8px 0}
"""

ANATOMY_SVG = f"""<svg viewBox="0 0 800 170" width="800" role="img" aria-label="Budowa PROTAC: warhead, linker, ligand E3">
<rect x="10" y="30" width="220" height="70" rx="14" fill="{BLUE}22" stroke="{BLUE}" stroke-width="3"/>
<text x="120" y="62" text-anchor="middle" font-size="19" font-weight="700" fill="#191919">WARHEAD</text>
<text x="120" y="84" text-anchor="middle" font-size="13.5" fill="#444">ligand białka docelowego</text>
<rect x="300" y="45" width="200" height="40" rx="20" fill="{ORANGE}22" stroke="{ORANGE}" stroke-width="3"/>
<text x="400" y="71" text-anchor="middle" font-size="19" font-weight="700" fill="#191919">LINKER</text>
<rect x="570" y="30" width="220" height="70" rx="14" fill="{TEAL}22" stroke="{TEAL}" stroke-width="3"/>
<text x="680" y="62" text-anchor="middle" font-size="19" font-weight="700" fill="#191919">LIGAND E3</text>
<text x="680" y="84" text-anchor="middle" font-size="13.5" fill="#444">ligand ligazy (CRBN, VHL, ...)</text>
<line x1="230" y1="65" x2="300" y2="65" stroke="#555" stroke-width="3"/><line x1="500" y1="65" x2="570" y2="65" stroke="#555" stroke-width="3"/>
<text x="265" y="55" text-anchor="middle" font-size="22" font-weight="700" fill="#333">*</text><text x="535" y="55" text-anchor="middle" font-size="22" font-weight="700" fill="#333">*</text>
<text x="120" y="130" text-anchor="middle" font-size="14" fill="#333">dane wejściowe (z gwiazdką *)</text>
<text x="400" y="130" text-anchor="middle" font-size="14" font-weight="700" fill="#b9501a">to generuje model</text>
<text x="680" y="130" text-anchor="middle" font-size="14" fill="#333">dane wejściowe (z gwiazdką *)</text>
<text x="400" y="154" text-anchor="middle" font-size="13" fill="#555">* = punkt przyłączenia: miejsce, w którym linker łączy się z warheadem albo z ligandem E3</text>
</svg>"""


def _b(text, state, tip=""):
    """Znaczek (badge): state True = spełnione (✓), False = niespełnione (✗), None = nie dotyczy (–), 'info' = informacja."""
    cls, mark = {True: ("ok", "✓ "), False: ("bad", "✗ "), None: ("na", "– "), "info": ("info", "")}[state]
    return f'<span class="b {cls}" title="{html.escape(tip)}">{mark}{html.escape(text)}</span>'


def card(case, x, title, full, size, note=""):
    """Karta jednego wyniku: obraz (cały PROTAC albo sam linker), SMILES i znaczki spełnionych warunków (z podpowiedzią po najechaniu)."""
    img = sample_image(case, x, size, "svg", full=full)
    body = img if img else '<div class="noimg">niepoprawny SMILES</div>'
    desc = f"linker: {x['n_atoms']} at., {x['type']}" if x["valid"] else "niepoprawny linker"
    if x.get("sa") is not None:
        desc += f" · SA {x['sa']:.2f}"
    badges = [_b("poprawny SMILES", x["valid"], "SMILES da się wczytać i ma dokładnie dwa punkty przyłączenia *"),
              _b("długość = [L_n]", x["len_ok"], "liczba atomów ciężkich linkera zgadza się z tokenem [L_n]; – = nie podano"),
              _b("typ = [LINK_x]", x["type_ok"], "typ linkera zgadza się z tokenem [LINK_x]; – = nie podano"),
              _b("rozpiętość = [SPAN_n]", x.get("span_ok"), "liczba wiązań między punktami przyłączenia zgadza się z [SPAN_n]; – = nie podano"),
              _b("pasuje między warhead i E3", x["asm"], "z warheadu, linkera i ligandu E3 da się złożyć poprawną cząsteczkę")]
    g = x.get("geom")
    if g:                                                        # zmierzona geometria (konformery) i, gdy były żądania, werdykt względem tokenów
        desc += f"<br>geometria 3D: {g['dist']:.1f} Å, kąt {g['ang']} ({g['ang_deg']:.0f}°), {g['shape']}"
        for key, label, tip in (("dist_ok", "odległość = [DIST_n]", "zmierzona odległość końców mieści się w żądanym przedziale 2 Å"),
                                ("ang_ok", "kąt = [ANG_x]", "zmierzona klasa kąta zgadza się z żądaniem"),
                                ("shape_ok", "kształt = [SHAPE_x]", "zmierzony kształt zgadza się z żądaniem")):
            if g.get(key) is not None:
                badges.append(_b(label, g[key], tip))
        if g.get("dist_ok") is False and g.get("dist_near"):
            badges.append(_b("odległość ±2 Å od żądanej", "info", "trafienie w sąsiedni przedział"))
    if x.get("pains_linker") is not None:
        badges.append(_b("bez PAINS w linkerze", not x["pains_linker"], "PAINS = wzorce związków dających fałszywe wyniki w testach; liczy się tylko, gdy dotyka linkera"))
    if x["valid"]:
        st = x.get("strict")                                     # poziomy nowości (tylko dla linkerów spoza train, gdy odniesienie było policzone)
        if not x["novel"]:
            badges.append(_b("znany z train", "info", "ten linker występował w zbiorze treningowym"))
        elif st and st["in_test"]:
            badges.append(_b("w teście: prawdziwy linker spoza train", "info", "nie ma go w train, ale jest w zbiorze testowym, więc to trafienie w prawdziwy linker, a nie nowość"))
        elif st and st["in_val"]:
            badges.append(_b("w zbiorze walidacyjnym", "info", "nie ma go w train, ale jest w zbiorze walidacyjnym"))
        elif st and st["in_pre"]:
            badges.append(_b("nowy względem train, znany z pretreningu", "info", "nie ma go w train fine-tuningu, ale model widział go w pretreningu (ChEMBL)"))
        elif st and st["far"]:
            badges.append(_b(f"ściśle nowy, daleko od train (Tanimoto {st['sim']:.2f})", "info",
                             "nie ma go w train, val, test ani pretreningu, a najbliższy linker z train ma Tanimoto < 0,7"))
        elif st:
            badges.append(_b(f"ściśle nowy, ale podobny do train (Tanimoto {st['sim']:.2f})", "info",
                             "nie ma go w żadnym zbiorze, ale jest wariantem znanego linkera (Tanimoto >= 0,7, np. inna długość łańcucha)"))
        else:
            badges.append(_b("nowy (spoza train)", "info", "ten linker nie występował w zbiorze treningowym (bez dalszej oceny nowości)"))
    if x["is_ref"]:
        badges.append(_b("= linker z bazy", "info", "model odtworzył dokładnie linker wzorcowy z bazy"))
    return (f'<div class="card {"ok" if x["all_ok"] else "bad"}"><h5>{title}</h5>{body}<div class="cap">{desc}{note}</div>'
            f'<div class="cap"><code>{html.escape(x["linker"])}</code></div><div class="badges">{"".join(badges)}</div></div>')


def scenario_overview(case):
    """Tabela scenariuszy przypadku: tokeny, werdykt greedy i skuteczność filtra, z odnośnikami do szczegółów."""
    rows = []
    for i, s in enumerate(case["scenarios"]):
        g = s["samples"][0]
        pool = s.get("pool")
        verdict = '<span class="ok-t">✓ spełnia</span>' if g["all_ok"] else '<span class="bad-t">✗ nie spełnia</span>'
        rows.append(f'<tr><td><a href="#{case["id"]}-{i}">{html.escape(s["name"])}</a></td><td class="l"><code>{html.escape(s["tokens"])}</code></td>'
                    f'<td class="l">{verdict}</td><td>{g["n_atoms"] if g["valid"] else "–"}</td><td class="l">{g["type"] if g["valid"] else "–"}</td>'
                    f'<td>{pct_text(100.0 * pool["passed"] / pool["n"]) if pool and pool["n"] else "–"}</td>'
                    f'<td>{len(s["ranked"]) if "ranked" in s else "–"}</td></tr>')
    head = ("<tr><th class='l'>Scenariusz</th><th class='l'>Tokeny podane modelowi</th><th class='l'>Wynik greedy</th><th>Długość wyniku (at.)</th>"
            "<th class='l'>Typ wyniku</th><th>Pula po filtrze</th><th>Linkerów w rankingu</th></tr>")
    return f"<table>{head}{''.join(rows)}</table>"


def case_html(case, meta):
    ref = case["ref_linker"]
    box = lambda svg, cap: f'<div class="box">{svg or ""}<div class="cap">{cap}</div></div>'
    inputs = [box(draw_fragment(case["warhead"], "warhead", (300, 240)),
                  f"<b>Warhead</b> (wejście) · ligand białka docelowego<br>cel: {html.escape(case['target_name'] or '?')} · klasa {case['tgt_class']}"),
              box(draw_fragment(case["e3"], "e3", (300, 240)), f"<b>Ligand E3</b> (wejście) · ligand ligazy<br>klasa {case['e3_class']}")]
    if ref:
        inputs.append(box(draw_fragment(ref, "linker", (280, 200)),
                          f"<b>Linker z bazy</b> (wzorzec, prawdziwa odpowiedź) · {case['length']} at., {case['link_type']}"
                          + (f", rozpiętość {case['span']}" if case.get("span") else "")))
        inputs.append(box(draw_protac(case["warhead"], case["e3"], ref, (440, 320)), "<b>PROTAC z bazy</b> = warhead + linker wzorcowy + ligand E3"))
    parts = [f'<h2 id="{case["id"]}">Przypadek {case["id"]}: {html.escape(case["target_name"] or case["tgt_class"])}, ligaza {case["e3_class"]}'
             f' <span class="meta">(źródło: {case["source"]})</span></h2>',
             f'<p class="note">Model dostaje <b>warhead</b> i <b>ligand E3</b> (poniżej) oraz tokeny sterujące i ma wygenerować <b>linker</b>. '
             f'{"Poniżej widać też prawdziwy linker z bazy, z którym można porównać wyniki." if ref else "To przypadek własny: nie ma linkera wzorcowego."}</p>',
             "<h3>Wejście</h3>", f'<div class="inputs">{"".join(inputs)}</div>',
             "<h3>Przegląd scenariuszy</h3>", scenario_overview(case)]
    for i, s in enumerate(case["scenarios"]):
        g_card = card(case, s["samples"][0], "Wynik zachłanny (greedy)", s["name"] in RS.CORE, (440, 320) if s["name"] in RS.CORE else (300, 220))   # reszta: sam linker (mały rysunek)
        ranked = s.get("ranked", [])
        pool = s.get("pool")
        core = s["name"] in RS.CORE                              # pełny ranking i próbki tylko dla kluczowych scenariuszy (HTML byłby za ciężki)
        top_html = ""
        pg = s.get("pool_geom")
        if pg:
            bits = [f"średnia zmierzona odległość linkerów z puli: {pg['mean_dist']:.1f} Å"]
            for key, base, lab in (("dist_hit", "base_dist_hit", "w żądanym przedziale odległości"), ("ang_hit", "base_ang_hit", "w żądanej klasie kąta"),
                                   ("shape_hit", "base_shape_hit", "o żądanym kształcie")):
                if pg.get(key) is not None:
                    bits.append(f"<b>{pg[key]:.0f}%</b> puli {lab}" + (f" (bez żądania: {pg[base]:.0f}%)" if pg.get(base) is not None else ""))
            top_html += f'<div class="pool">Geometria puli: {" · ".join(bits)}.</div>'
        if pool and core:
            if ranked and ranked[0]["linker"] == s["samples"][0]["linker"]:
                top1 = '<div class="note" style="max-width:480px"><b>#1 w rankingu = wynik greedy</b> (ten sam linker, bez ponownego rysowania).</div>'
            elif ranked:
                top1 = card(case, ranked[0], "#1 po filtrze", True, (440, 320), f" · wystąpił {ranked[0]['count']}× w puli {pool['n']}")
            else:
                top1 = '<div class="note" style="max-width:480px"><b>Żaden kandydat z puli nie przeszedł filtra jakości</b> (zwykle sprzeczne albo zbyt trudne warunki).</div>'
            rest = "".join(card(case, r, f"#{j + 2} po filtrze", False, (260, 190), f" · {r['count']}× w puli") for j, r in enumerate(ranked[1:RANK_SHOW], 0)
                           if r["linker"] != s["samples"][0]["linker"])
            top_html += (f'<h4>Ranking po filtrze jakości</h4><div class="pool">Z puli {pool["n"]} kandydatów ({pool["unique"]} unikalnych) '
                        f'filtr przeszło {pool["passed"]} ({pool["unique_passed"]} unikalnych). Kolejność: najpierw jak często model wygenerował '
                        f'dany linker, potem rosnące SA.</div><div class="cards">{top1}</div>'
                        + (f'<div class="cards" style="margin-top:12px">{rest}</div>' if rest else ""))
        n_smp = len(s["samples"]) - 1
        smp_cards = "".join(card(case, s["samples"][j], f"Próbka {j}", False, (260, 190)) for j in range(1, len(s["samples"]))) if core else ""
        n_smp = n_smp if core else 0
        parts.append(
            f'<section class="scen" id="{case["id"]}-{i}"><h3>{html.escape(s["name"])} <span class="tag">scenariusz</span></h3>'
            f'<p class="note">{html.escape(s["desc"])}</p><div class="chips">{token_chips(s["tokens"])}</div>'
            f'<div class="cards">{g_card}</div>{top_html}'
            + (f'<details><summary>Pokaż próbki losowane z modelu ({n_smp}) — różnorodność wyników</summary><div class="cards">{smp_cards}</div></details>'
               if n_smp else "") + "</section>")
    return "\n".join(parts)


HEADERS = [("scenariusz", "Scenariusz", "nazwa kombinacji tokenów"), ("przypadki", "Przy-<br>padków", "ile par warhead + E3 sprawdzono"),
           ("greedy_all_ok", "Greedy:<br>poprawne", "% wyników greedy spełniających wszystkie podane warunki (all_ok)"),
           ("greedy_len_ok", "Greedy:<br>długość", "% zgodnych z [L_n]; – = tokenu nie podano"),
           ("greedy_type_ok", "Greedy:<br>typ", "% zgodnych z [LINK_x]; – = tokenu nie podano"),
           ("greedy_span_ok", "Greedy:<br>rozpiętość", "% zgodnych z [SPAN_n]; – = tokenu nie podano"),
           ("greedy_identyczny_z_baza", "Greedy =<br>baza", "% przypadków, w których greedy odtworzył linker z bazy"),
           ("probki_all_ok", "Próbki:<br>poprawne", "% losowanych próbek spełniających warunki"),
           ("probki_nowe", "Próbki:<br>nowe", "% poprawnych SMILES-ów, których nie było w zbiorze treningowym"),
           ("pula_po_filtrze", "Pula po<br>filtrze", "% kandydatów z puli, którzy przeszli filtr jakości"),
           ("ranking_niepusty", "Ranking<br>niepusty", "% przypadków, w których coś przeszło filtr")]


def df_html(df):
    """Tabela podsumowania scenariuszy (liczby w %, tło komórki proporcjonalne do wartości; opisy kolumn w podpowiedziach)."""
    head = "".join(f'<th class="{"l" if c == "scenariusz" else ""}" title="{html.escape(tip)}">{label}</th>' for c, label, tip in HEADERS)
    rows = []
    for r in df.itertuples(index=False):
        d = r._asdict()
        cells = []
        for c, _, _ in HEADERS:
            v = d[c]
            if c == "scenariusz":
                cells.append(f"<td>{html.escape(str(v))}</td>")
            elif c == "przypadki":
                cells.append(f"<td>{int(v)}</td>")
            elif np.isfinite(v):
                cells.append(f'<td style="background:rgba(37,125,224,{0.04 + 0.22 * v / 100:.2f})">{v:.0f}%</td>')
            else:
                cells.append('<td style="color:#999">–</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><tr>{head}</tr>{''.join(rows)}</table>"


def findings(df):
    """Kilka zdań wniosków wyliczonych automatycznie z tabeli (średnie ważone liczbą przypadków)."""
    w = df["przypadki"].to_numpy(float)
    avg = lambda col: float(np.nansum(df[col] * w) / w[np.isfinite(df[col])].sum()) if np.isfinite(df[col]).any() else float("nan")
    best, worst = df.loc[df["greedy_all_ok"].idxmax()], df.loc[df["greedy_all_ok"].idxmin()]
    out = [f"Średnio {pct_text(avg('greedy_all_ok'))} wyników zachłannych (greedy) spełnia wszystkie podane warunki, a wśród losowanych próbek "
           f"{pct_text(avg('probki_all_ok'))}."]
    out.append(f"Najłatwiejszy scenariusz: <b>{html.escape(best['scenariusz'])}</b> (greedy poprawne w {pct_text(best['greedy_all_ok'])}); "
               f"najtrudniejszy: <b>{html.escape(worst['scenariusz'])}</b> ({pct_text(worst['greedy_all_ok'])}).")
    if df["pula_po_filtrze"].notna().any():
        out.append(f"Filtr jakości zostawia średnio {pct_text(avg('pula_po_filtrze'))} kandydatów z puli, a w {pct_text(avg('ranking_niepusty'))} "
                   "przypadków udaje się zbudować niepusty ranking.")
    out.append("Uwaga: to są średnie z kilku przypadków, więc służą do obejrzenia zachowania modelu, a nie do twierdzeń statystycznych "
               "(do tego służy ablacja i ocena na całym zbiorze testowym).")
    return "<ul class='key'>" + "".join(f"<li>{t}</li>" for t in out) + "</ul>"


def scenarios_table(cases):
    """Tabela wszystkich scenariuszy z przebiegu: nazwa, opis i przykładowe tokeny (z pierwszego przypadku, w którym wystąpił)."""
    seen = {}
    for c in cases:
        for s in c["scenarios"]:
            seen.setdefault(s["name"], s)
    rows = "".join(f'<tr><td>{html.escape(n)}</td><td class="l">{html.escape(s["desc"])}</td><td class="l"><code>{html.escape(s["tokens"])}</code></td></tr>'
                   for n, s in seen.items())
    return ("<table><tr><th class='l'>Scenariusz</th><th class='l'>Co się zmienia (opis z pierwszego przypadku)</th>"
            f"<th class='l'>Przykładowe tokeny</th></tr>{rows}</table>")


def glossary_html(data, cases):
    meta = data["meta"]
    n_pool = meta.get("candidates") or meta["samples"]
    sa_max = meta.get("sa_max", "?")
    return f"""
<p class="note">Objaśnienie PROTAC-u, tokenów i sposobów generowania jest w części 2 (mini-wykład). Tu zostaje to, co potrzebne do czytania kart wyników.</p>
<h4>Scenariusze użyte w tym przebiegu</h4>{scenarios_table(cases)}

<h3>Znaczki na kartach wyników</h3>
<div class="grid2">
<div class="def"><p>{_b("poprawny SMILES", True)} wynik da się wczytać jako cząsteczkę z dwoma punktami przyłączenia.</p>
<p>{_b("pasuje między warhead i E3", True)} z warheadu, linkera i ligandu E3 da się złożyć poprawny PROTAC.</p></div>
<div class="def"><p>{_b("długość = [L_n]", True)} {_b("typ = [LINK_x]", True)} {_b("rozpiętość = [SPAN_n]", True)} wynik zgadza się z podanym tokenem.
Znaczek <span class="b na">– …</span> oznacza, że tokenu nie podano (<code>AUTO</code>), więc nie ma czego sprawdzać.</p></div>
<div class="def"><p><b>Zielona ramka</b> = wszystkie podane warunki spełnione (<code>all_ok</code>), <b>czerwona</b> = co najmniej jeden niespełniony.</p></div>
<div class="def"><p>{_b("nowy (spoza train)", "info")} linker nie występował w zbiorze treningowym (nowość). {_b("= linker z bazy", "info")} model odtworzył prawdziwy linker.</p></div></div>

<h3>Filtr jakości (ranking)</h3>
<ul class="how">
<li><b>all_ok</b> — wynik spełnia podane tokeny i da się złożyć w PROTAC.</li>
<li><b>PAINS</b> — wzorce strukturalne związków, które często dają fałszywie dodatnie wyniki w testach biologicznych. Odrzucamy linker tylko wtedy, gdy wzorzec
dotyka jego atomów; PAINS w samym warheadzie lub ligandzie E3 nie jest winą linkera.</li>
<li><b>SA</b> (synthetic accessibility) — łatwość syntezy od 1 (łatwo) do 10 (trudno); typowe linkery PROTAC mają około 2. Odrzucamy linkery z SA &gt; {sa_max}.</li></ul>
"""


def data_uri(path):
    """Plik PNG -> adres data: do wbudowania w raport (albo pusty napis, gdy pliku nie ma)."""
    if not path or not os.path.exists(path):
        return ""
    return "data:image/png;base64," + base64.b64encode(open(path, "rb").read()).decode()


def write_html(data, df, summary_png, path, geom_png=None, temp_png=None):
    meta = data["meta"]
    cases = data["cases"]
    img = data_uri(summary_png)
    nav = ("<nav><b>Inferencja</b><a href='#wnioski'>1. Wnioski</a><a href='#wyklad'>2. Jak działa model</a>"
           "<span>Dodatki:</span><a href='#testy'>A. Testy</a>"
           "<span>(" + " ".join(f"<a href='#{t}'>{t}</a>" for t, _ in RS.TESTS) + ")</span>"
           "<a href='#przypadki'>B. Przypadki:</a>" + "".join(f"<a href='#{c['id']}'>{c['id']} ({html.escape(c['target_name'] or c['tgt_class'])})</a>" for c in cases) +
           "<a href='#ograniczenia'>C. Ograniczenia</a><a href='#slownik'>D. Słownik</a></nav>")
    skipped = meta.get("skipped_scenarios") or []
    skip_note = (f'<p class="note"><b>Pominięte scenariusze:</b> {html.escape(", ".join(skipped))} (ten model nie zna potrzebnych tokenów).</p>' if skipped else "")
    summary = RS.summary_html(data, cases, df)
    lecture = RS.lecture_html(data, cases, token_chips, ANATOMY_SVG, role_legend_html())
    tests = RS.tests_html(data, cases, df, token_chips)
    tests = tests.replace("__GEOM_PNG__", data_uri(geom_png)).replace("__TEMP_PNG__", data_uri(temp_png))
    dim = df[[RS.group_of(n) in ("T1", "T2", "T3") for n in df["scenariusz"]]]
    head = f"""<h1>Inferencja modelu {html.escape(meta['model'])}</h1>
<div class="meta">podział danych: {meta['split']} · ziarno {meta['seed']} · {len(cases)} przypadków · pula do rankingu: {meta.get('candidates', '–')} kandydatów na scenariusz ·
filtr SA ≤ {meta.get('sa_max', '–')} · {meta['date']}</div>
<p class="note">Układ raportu: <b>1. Wnioski</b> (kilka kart z odpowiedziami), <b>2. Jak działa model</b> (mini-wykład od zera), a na końcu <b>dodatki ze szczegółami</b>:
A. testy T1-T6, B. przypadki, C. ograniczenia, D. słownik.</p>{skip_note}
{summary}
{lecture}
<h2 class="appx" id="dodatki">Dodatki: szczegółowe wyniki</h2>
<p class="note">Poniżej są szczegóły, na których opierają się wnioski z części 1. Nie trzeba ich czytać po kolei.</p>
{tests}
<h3 id="podsumowanie">Zbiorcze podsumowanie scenariuszy topologii (T1-T3)</h3>
<div class="panel"><b>Najważniejsze</b>{findings(dim) if len(dim) else ""}</div>
<p class="note">Każdy wiersz to jeden scenariusz (w nawiasie liczba przypadków), każdy panel to inne pytanie. Wartości to odsetki 0–100%; wyższy słupek jest lepszy
w panelach A, B i D. W panelu C „nowość” nie jest ani dobra, ani zła sama w sobie: wysoka oznacza, że model proponuje nowe linkery, niska, że głównie kopiuje bazę.
Scenariusze geometrii i potencji mają własne testy (T4, T5).</p>
<img class="sum" src="{img}" alt="Podsumowanie scenariuszy">
<h4>Tabela wszystkich scenariuszy</h4>{df_html(df)}
<p class="note">Najedź na nagłówek kolumny, żeby zobaczyć jej definicję. Greedy = jeden najbardziej prawdopodobny wynik; Próbki = wyniki losowane; Pula po filtrze =
odsetek kandydatów, którzy przeszli filtr jakości. – oznacza brak danych (np. tokenu nie podano w tym scenariuszu).</p>
<h2 id="przypadki">Dodatek B. Przypadki</h2>
<p class="note">Dla każdego przypadku: wejście, przegląd scenariuszy w tabeli, a niżej szczegóły każdego scenariusza (tokeny z objaśnieniem, wynik greedy, geometria zmierzona z
konformerów, a dla kluczowych scenariuszy ranking po filtrze i rozwijana lista próbek).</p>"""
    body = "\n".join(case_html(c, meta) for c in cases)
    tail = RS.limits_html(data) + '<h2 id="slownik">Dodatek D. Słownik znaczków i filtr jakości</h2>' + glossary_html(data, cases)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"<!DOCTYPE html><html lang='pl'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
                f"<title>Inferencja {html.escape(meta['model'])}</title><style>{CSS}</style></head><body>{nav}<main>{head}{body}{tail}</main></body></html>")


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
    dim = df[[RS.group_of(n) in ("T1", "T2", "T3") for n in df["scenariusz"]]]          # wykres: tylko scenariusze topologii (geometria i potencja mają testy T4 i T5)
    summary_figure(dim if len(dim) else df, summary_png)
    geom_png = os.path.join(run_dir, "geometry_test.png")
    temp_png = os.path.join(run_dir, "temperature_test.png")
    if not RS.geometry_figure(cases, geom_png):
        geom_png = None
    if not RS.temperature_figure(data.get("temperature_test"), temp_png):
        temp_png = None
    os.makedirs(os.path.join(run_dir, "cases"), exist_ok=True)
    for c in cases:
        case_figure(c, os.path.join(run_dir, "cases", f"{c['id']}.png"))
    write_html({**data, "cases": cases}, df, summary_png, os.path.join(run_dir, "report.html"), geom_png, temp_png)
    print(f"Zapisano: {os.path.join(run_dir, 'report.html')}, cases/*.png, scenario_summary.png, geometry_test.png, temperature_test.png")


def latest_run():
    runs = sorted(glob.glob(os.path.join(abspath("inference_runs"), "*", "results.json")), key=os.path.getmtime)
    if not runs:
        raise SystemExit("Brak wyników w inference_runs/. Najpierw uruchom: python -m protac_link.inference.infer")
    return os.path.dirname(runs[-1])


if __name__ == "__main__":
    render_run(sys.argv[1] if len(sys.argv) > 1 else latest_run())
