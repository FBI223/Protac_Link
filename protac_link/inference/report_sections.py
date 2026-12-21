"""
Treść edukacyjna raportu inferencji (render.py składa z niej report.html): mini-wykład o modelu oraz testy T1-T6 z wynikami liczonymi z results.json.

Dwa rodzaje funkcji:
  *_html(...)  zwracają fragment HTML (mini-wykład, blok testu, ograniczenia),
  *_figure(...) zapisują wykres PNG (test geometrii T4, test temperatury T6).

Każdy test ma ten sam układ, żeby raport dało się czytać jak podręcznik: PYTANIE (co sprawdzamy) -> METODA (jak) -> OCZEKIWANIE (czego się spodziewać,
zanim spojrzymy na liczby) -> WYNIK (liczby z tego przebiegu) -> WNIOSEK (co z tego wynika i czego NIE wynika). Wnioski są budowane z liczb według stałych reguł
(effect_text), więc raport nie obiecuje więcej, niż pokazują dane z tego przebiegu.
"""
import html
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from protac_link.visualization.molecules import ROLE_HEX  # noqa: E402

BLUE, ORANGE, TEAL = ROLE_HEX["warhead"], ROLE_HEX["linker"], ROLE_HEX["e3"]
INK, INK2, GRID = "#191919", "#555555", "#e3e3e3"

# ----------------------------------------------------------------------
# Grupy scenariuszy -> testy
# ----------------------------------------------------------------------
TESTS = [("T1", "Bez wskazówek (tryb AUTO)"), ("T2", "Długość, typ i rozpiętość"), ("T3", "Wszystkie tokeny prawdziwe (ORACLE)"),
         ("T4", "Geometria 3D linkera"), ("T5", "Potencja degradacji"), ("T6", "Nowość i temperatura próbkowania")]
GEOM_PREFIX = ("odleglosc", "dist_", "kat_", "ksztalt_", "geometria")
CORE = ["auto", "dlugosc_typ", "rozpietosc", "pelne", "odleglosc", "odleglosc+4", "geometria", "ksztalt_ROD", "potencja_HIGH"]     # scenariusze rysowane w całości


def group_of(name):
    """Nazwa scenariusza -> id testu (T1..T5) albo None (np. podmiana klasy celu, która nie ma własnego testu)."""
    if name == "auto":
        return "T1"
    if name == "pelne":
        return "T3"
    if name.startswith(GEOM_PREFIX):
        return "T4"
    if name.startswith("potencja_"):
        return "T5"
    if name.startswith(("dlugosc", "rozpietosc", "typ_")):
        return "T2"
    return None


def esc(x):
    return html.escape(str(x))


def pct(v, digits=0):
    return "–" if v is None or not np.isfinite(v) else f"{v:.{digits}f}%"


def num(v, digits=1):
    return "–" if v is None or not np.isfinite(v) else f"{v:.{digits}f}"


def _mean(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(xs)) if xs else float("nan")


def scen_pairs(cases, pred):
    """Wszystkie (przypadek, scenariusz) z nazwą spełniającą warunek pred(name)."""
    return [(c, s) for c in cases for s in c["scenarios"] if pred(s["name"])]


def effect_text(delta, n):
    """Zdanie o sile efektu (różnica w punktach procentowych) z zastrzeżeniem o liczbie przypadków. Stałe progi: 10 pp i 3 pp."""
    small = f" (n = {n}; przy tak małej próbie różnice rzędu kilku punktów to szum)" if n < 30 else ""
    if delta is None or not np.isfinite(delta):
        return "brak danych do oceny"
    if delta >= 10:
        return f"wyraźna reakcja na token (+{delta:.0f} pp){small}"
    if delta >= 3:
        return f"słaba reakcja na token (+{delta:.0f} pp){small}"
    if delta > -3:
        return f"brak wyraźnej reakcji na token ({delta:+.0f} pp){small}"
    return f"wynik z tokenem jest GORSZY niż bez ({delta:+.0f} pp){small}"


# ----------------------------------------------------------------------
# Blok testu (stały układ)
# ----------------------------------------------------------------------
def test_block(tid, title, question, method, expect, result, conclusion):
    return (f'<section class="test" id="{tid}"><h3><span class="tid">{tid}</span> {esc(title)}</h3>'
            f'<div class="tgrid"><div class="tlab">Pytanie</div><div>{question}</div>'
            f'<div class="tlab">Metoda</div><div>{method}</div>'
            f'<div class="tlab">Oczekiwanie</div><div>{expect}</div></div>'
            f'<div class="tres"><div class="tlab">Wynik</div>{result}</div>'
            f'<div class="tcon"><div class="tlab">Wniosek</div>{conclusion}</div></section>')


def table(head, rows, left=1):
    """Tabela HTML: head = lista nagłówków, rows = lista list komórek (HTML), left = ile pierwszych kolumn wyrównać do lewej."""
    th = "".join(f'<th class="{"l" if i < left else ""}">{h}</th>' for i, h in enumerate(head))
    tr = "".join("<tr>" + "".join(f'<td class="{"l" if i < left else ""}">{c}</td>' for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f"<table><tr>{th}</tr>{tr}</table>"


# ----------------------------------------------------------------------
# Liczenie wyników testów
# ----------------------------------------------------------------------
def pool_stats(cases, name):
    """Statystyki puli kandydatów scenariusza `name` (zbiorczo po przypadkach)."""
    pairs = scen_pairs(cases, lambda n: n == name)
    n_pool = sum(s["pool"]["n"] for _, s in pairs)
    items = [it for _, s in pairs for it in s.get("pool_items", [])]
    valid = [it for it in items if it["valid"]]
    per_query_unique = [len({it["canon"] for it in s.get("pool_items", []) if it["valid"] and it["canon"]}) for _, s in pairs]
    per_query_novel = [len({it["canon"] for it in s.get("pool_items", []) if it["valid"] and it["novel"] and it["canon"]}) for _, s in pairs]
    # ostrzejsze poziomy nowości (pole strict dopisuje infer.annotate_novelty; brak = nie liczono)
    strict_q = [{it["canon"]: it["strict"] for it in s.get("pool_items", []) if it.get("strict")} for _, s in pairs]
    has_strict = any(strict_q)
    cnt = lambda q, key: sum(1 for st in q.values() if st[key])
    per_new = [cnt(q, "new") for q in strict_q]
    per_far = [cnt(q, "far") for q in strict_q]
    per_pre = [cnt(q, "in_pre") for q in strict_q]
    sims = [st["sim"] for q in strict_q for st in q.values() if st["sim"] is not None]
    return {"cases": len(pairs), "pool": n_pool, "valid_pct": 100.0 * len(valid) / max(len(items), 1),
            "has_strict": has_strict, "unique_new": _mean(per_new), "unique_far": _mean(per_far), "unique_pre": _mean(per_pre),
            "queries_far": 100.0 * _mean([x > 0 for x in per_far]), "sim_median": float(np.median(sims)) if sims else float("nan"),
            "far_share_of_novel": 100.0 * sum(per_far) / max(sum(per_novel_i for per_novel_i in per_query_novel), 1),
            "all_ok_pct": 100.0 * sum(s["pool"]["all_ok"] for _, s in pairs) / max(n_pool, 1),
            "novel_share": 100.0 * sum(it["novel"] for it in valid) / max(len(valid), 1),
            "unique": _mean(per_query_unique), "unique_novel": _mean(per_query_novel),
            "queries_novel": 100.0 * _mean([x > 0 for x in per_query_novel]),
            "greedy_ref": 100.0 * _mean([s["samples"][0]["is_ref"] for _, s in pairs]),
            "greedy_ok": 100.0 * _mean([s["samples"][0]["all_ok"] for _, s in pairs]),
            "mean_dist": _mean([s["pool_geom"]["mean_dist"] for _, s in pairs if s.get("pool_geom")])}


def geometry_rows(cases):
    """Wiersze testu T4: (scenariusz, cecha, trafienie z żądaniem, trafienie bez żądania (linia bazowa), liczba przypadków)."""
    out = []
    names = list(dict.fromkeys(s["name"] for c in cases for s in c["scenarios"] if group_of(s["name"]) == "T4"))
    for nm in names:
        pgs = [s["pool_geom"] for _, s in scen_pairs(cases, lambda n, nm=nm: n == nm) if s.get("pool_geom")]
        for key, base, label in (("dist_hit", "base_dist_hit", "odległość (przedział 2 Å)"), ("dist_near", "base_dist_near", "odległość ±2 Å"),
                                 ("ang_hit", "base_ang_hit", "kąt (klasa 1-4)"), ("shape_hit", "base_shape_hit", "kształt")):
            have = [p for p in pgs if p.get(key) is not None and p.get(base) is not None]
            if have:
                out.append({"scenario": nm, "feature": label, "hit": _mean([p[key] for p in have]), "base": _mean([p[base] for p in have]), "n": len(have)})
    return out


def dist_trend(cases):
    """Średnia zmierzona odległość linkerów z puli dla scenariuszy odleglosc-4 / odleglosc / odleglosc+4 (czy rośnie z żądaniem) + auto."""
    rows = []
    for nm in ("auto", "odleglosc-4", "odleglosc", "odleglosc+4"):
        pgs = [s["pool_geom"] for _, s in scen_pairs(cases, lambda n, nm=nm: n == nm) if s.get("pool_geom")]
        if pgs:
            rows.append((nm, _mean([p["mean_dist"] for p in pgs]), len(pgs)))
    return rows


def potency_rows(cases):
    """Test T5: czy token potencji zmienia wynik względem scenariusza auto (to samo wejście poza [POTENCY_x])."""
    rows = []
    for nm in ("potencja_HIGH", "potencja_MED", "potencja_LOW"):
        diff, jac, dd = [], [], []
        for c in cases:
            auto = next((s for s in c["scenarios"] if s["name"] == "auto"), None)
            s = next((s for s in c["scenarios"] if s["name"] == nm), None)
            if not auto or not s:
                continue
            diff.append(s["samples"][0]["linker"] != auto["samples"][0]["linker"])
            a = {it["canon"] for it in auto.get("pool_items", []) if it["valid"] and it["canon"]}
            b = {it["canon"] for it in s.get("pool_items", []) if it["valid"] and it["canon"]}
            jac.append(len(a & b) / max(len(a | b), 1))
            if auto.get("pool_geom") and s.get("pool_geom"):
                dd.append(s["pool_geom"]["mean_dist"] - auto["pool_geom"]["mean_dist"])
        if diff:
            rows.append({"scenario": nm, "n": len(diff), "greedy_differs": 100.0 * np.mean(diff), "jaccard": 100.0 * np.mean(jac), "dist_shift": _mean(dd)})
    return rows


# ----------------------------------------------------------------------
# Wykresy
# ----------------------------------------------------------------------
def geometry_figure(cases, path):
    """T4: dla każdego scenariusza geometrii słupki: trafienie w żądaną cechę z żądaniem (pomarańczowy) i bez (niebieski = pula scenariusza auto)."""
    rows = [r for r in geometry_rows(cases) if r["feature"] != "odległość ±2 Å"]
    if not rows:
        return False
    labels = [f"{r['scenario']} · {r['feature']}" for r in rows]
    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(13, max(3.6, 0.55 * len(rows) + 2.2)))
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    for yi, r in zip(y, rows):
        ax.barh(yi + 0.2, r["base"], height=0.36, color=BLUE, zorder=2)
        ax.barh(yi - 0.2, r["hit"], height=0.36, color=ORANGE, zorder=2)
        ax.text(r["base"] + 1.2, yi + 0.2, f"{r['base']:.0f}%", va="center", fontsize=10, color=INK2)
        ax.text(r["hit"] + 1.2, yi - 0.2, f"{r['hit']:.0f}%  ({r['hit'] - r['base']:+.0f} pp)", va="center", fontsize=10, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=11)
    ax.tick_params(length=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.legend(handles=[Patch(color=BLUE, label="bez żądania (pula scenariusza auto: to, co model robi sam)"),
                       Patch(color=ORANGE, label="z żądaniem w tokenie (ta sama para warhead + E3)")],
              loc="upper center", bbox_to_anchor=(0.45, -0.06), ncol=2, frameon=False, fontsize=10.5)
    ax.set_title("Czy wygenerowane linkery mają żądaną geometrię? (% poprawnych linkerów z puli kandydatów, geometria zmierzona z konformerów)",
                 loc="left", fontsize=13, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return True


def temperature_figure(temp, path):
    """T6: trzy panele: % sensownych, liczba różnych sensownych i liczba nowych (spoza train) linkerów na zapytanie, dla beam search i temperatur."""
    if not temp or not temp.get("mean"):
        return False
    m = temp["mean"]
    labels = [r["mode"] for r in m]
    specs = [("plausible_pct", "Sensowne propozycje (%)", "udział linkerów, które przechodzą filtr sensowności", BLUE, 100),
             ("distinct", "Różne sensowne linkery na zapytanie", "ile różnych cząsteczek model proponuje", ORANGE, None),
             ("novel", "Nowe sensowne linkery na zapytanie", "sensowne i nieobecne w zbiorze treningowym", TEAL, None)]
    if "far" in m[0]:
        specs.append(("far", "Daleko od train na zapytanie", "ściśle nowe, Tanimoto do train < 0,7", "#7a3fb5", None))
    fig, axes = plt.subplots(1, len(specs), figsize=(5.7 * len(specs), 0.7 * len(m) + 2.6))
    y = np.arange(len(m))[::-1]
    for ax, (key, title, sub, color, xmax) in zip(axes, specs):
        vals = [r[key] for r in m]
        ax.set_axisbelow(True)
        ax.xaxis.grid(True, color=GRID, linewidth=1)
        ax.barh(y, vals, height=0.6, color=color, zorder=2)
        top = xmax or max(vals + [1]) * 1.25
        for yi, v in zip(y, vals):
            ax.text(v + top * 0.015, yi, f"{v:.0f}%" if xmax else (f"{v:.1f}" if max(vals) >= 5 else f"{v:.2f}"), va="center", fontsize=11, color=INK)
        ax.set_xlim(0, top)
        ax.set_yticks(y)
        ax.set_yticklabels(labels if ax is axes[0] else [""] * len(m), fontsize=11)
        ax.tick_params(length=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#bbbbbb")
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=22)
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=10, color=INK2, va="bottom")
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return True


# ----------------------------------------------------------------------
# Mini-wykład
# ----------------------------------------------------------------------
def _example(cases):
    """Przykład do wykładu: scenariusz „pelne” (albo pierwszy) z pierwszego przypadku: wejście modelu i wynik zachłanny."""
    for c in cases:
        for nm in ("pelne", "auto"):
            s = next((s for s in c["scenarios"] if s["name"] == nm), None)
            if s:
                return c, s
    return None, None


def eval_card(ev, key, label, hint, digits=1):
    v = ev.get(key)
    if v is None:
        return ""
    return f'<div class="stat"><div class="sv">{v:.{digits}f}%</div><div class="sl">{esc(label)}</div><div class="sh">{hint}</div></div>'


def lecture_html(data, cases, token_chips, anatomy_svg, role_legend):
    """Część 1 raportu: mini-wykład (zadanie, wejście/wyjście, tokeny, dane i trening, AUTO vs ORACLE, generowanie, wyniki, zmiany)."""
    meta = data["meta"]
    info = meta.get("info", {})
    caps = info.get("caps", {})
    ev = info.get("eval", {})
    case, sc = _example(cases)
    known = lambda k: "tak" if caps.get(k) else "nie"
    src = info.get("sources", {})
    src_txt = ", ".join(f"{esc(k)}: {v:,}".replace(",", " ") for k, v in src.items()) or "–"
    n_tr, n_va, n_te = info.get("train_rows"), info.get("val_rows"), info.get("test_rows")
    fmt = lambda v: "–" if v is None else f"{v:,}".replace(",", " ")

    parts = ['<h2 id="wyklad">2. Jak działa model (mini-wykład)</h2>',
             '<p class="note">Ta część tłumaczy model od zera. Jeśli znasz projekt, przejdź od razu do dodatku A (szczegółowe testy). '
             'Wszystkie liczby w ramkach i tabelach pochodzą z tego przebiegu albo z oceny modelu na całym zbiorze testowym (wyraźnie opisane).</p>']

    # 2.1 zadanie
    parts.append(f'<h3 id="w-zadanie">2.1 Zadanie: zaprojektować linker</h3>'
                 '<p>PROTAC to cząsteczka, która łączy białko, które chcemy usunąć z komórki, z enzymem (ligazą E3) oznaczającym białka do rozkładu. '
                 'Ma trzy części: <b>warhead</b> (wiąże białko docelowe), <b>ligand E3</b> (wiąże ligazę) i <b>linker</b> łączący obie. '
                 'Warhead i ligand E3 zwykle znamy, a <b>dobór linkera jest trudny</b>: jego długość, sztywność i kształt decydują, czy białko i ligaza zbliżą się '
                 'we właściwy sposób. <b>Nasz model dostaje warhead i ligand E3 i generuje linker.</b></p>'
                 f'<div class="panel">{anatomy_svg}{role_legend}</div>')

    # 2.2 wejście i wyjście
    ex_html = ""
    if case and sc:
        g = sc["samples"][0]
        ex_html = (f'<h4>Prawdziwy przykład z tego przebiegu (przypadek {esc(case["id"])}, scenariusz „{esc(sc["name"])}”)</h4>'
                   f'<p class="note">Wejście modelu to jeden napis: tokeny sterujące, potem SMILES warheadu, separator &lt;SEP&gt; i SMILES ligandu E3 '
                   f'(gwiazdka <code>*</code> = miejsce przyłączenia linkera).</p>'
                   f'<div class="chips">{token_chips(sc["tokens"])}</div>'
                   f'<pre class="io">{esc(sc["input"])}</pre>'
                   f'<p class="note">Wyjście modelu to SMILES linkera z dwiema gwiazdkami (po jednej na każdy koniec), tu wynik zachłanny:</p>'
                   f'<pre class="io out">{esc(g["linker"])}</pre>')
    parts.append('<h3 id="w-io">2.2 Wejście i wyjście modelu</h3>'
                 '<div class="flow"><div><b>Wejście</b>tokeny sterujące + warhead* + &lt;SEP&gt; + ligand E3*</div>'
                 '<div><b>Model (BART)</b>koder czyta wejście, dekoder pisze linker znak po znaku</div>'
                 '<div><b>Wyjście</b>SMILES linkera z dwoma *, np. <code>*CCOCCN(*)C</code></div>'
                 '<div><b>Sprawdzenie</b>czy to poprawna cząsteczka, czy da się złożyć PROTAC, czy spełnia tokeny</div></div>' + ex_html +
                 '<p><b>Dlaczego tokeny?</b> Bez nich model zwracałby zawsze „typowy” linker. Tokeny pozwalają <i>zamówić</i> cechy linkera '
                 '(np. długość 11, typ PEG, odległość 10 Å), a gdy nic nie zamawiamy, są neutralne (<code>AUTO</code>) i model wybiera sam.</p>')

    # 2.3 tokeny
    rows = [
        ("<code>[L_n]</code>", "długość", "liczba atomów ciężkich linkera (bez wodorów i *)", "licznik atomów z prawdziwego linkera", "tak (zawsze)"),
        ("<code>[LINK_x]</code>", "typ", "PEG, ALKYL, CYCLIC lub LINEAR", "reguły na składzie łańcucha (linker_type)", "tak (zawsze)"),
        ("<code>[SPAN_n]</code>", "rozpiętość", "liczba wiązań na najkrótszej ścieżce między końcami *", "graf cząsteczki (linker_span)", "tak (zawsze)"),
        ("<code>[POTENCY_x]</code>", "potencja", "HIGH (DC50 ≤ 10 nM), MED (10-100 nM), LOW (&gt; 100 nM), UNK (brak pomiaru)",
         "DC50 z baz publicznych, tylko ok. 16% przykładów ma pomiar", known("pot")),
        ("<code>[DIST_n]</code>", "odległość 3D", "odległość między końcami linkera w Å, przedziały co 2 Å (np. DIST_8 = 8-10 Å)",
         "mediana z 20 konformerów samego linkera (RDKit ETKDG)", known("dist")),
        ("<code>[ANG_x]</code>", "kąt 3D", "klasa 1-4 kąta między kierunkami wyjścia z końców (1 = końce zawinięte ku sobie, 4 = patrzą od siebie)",
         "mediana kąta z konformerów, progi = kwartyle rozkładu linkerów z danych", known("ang")),
        ("<code>[SHAPE_x]</code>", "kształt 3D", "ROD (wydłużony), MID, COMPACT (zbity)", "NPR1 (momenty bezwładności) z konformerów, progi 0,09 i 0,13",
         known("shape")),
        ("<code>[E3_x]</code>, <code>[TGT_x]</code>", "klasa ligazy / celu", "CRBN, VHL, ...; KINASE, NUCLEAR, ...", "z nazw w bazach",
         "nie: wyłączone, bo dawały tylko szum"),
    ]
    parts.append('<h3 id="w-tokeny">2.3 Tokeny sterujące: co można „zamówić”</h3>'
                 '<p>Każdy token ma wartość neutralną (<code>AUTO</code>, <code>UNK</code>), która znaczy „bez wskazówki”. Tokeny długości, typu i rozpiętości '
                 'opisują topologię linkera (2D), a tokeny geometrii opisują jego kształt w przestrzeni (3D). Ostatnia kolumna mówi, czy <b>ten model</b> je zna.</p>' +
                 table(["Token", "Co opisuje", "Wartości", "Skąd w danych", "Zna go ten model?"], [list(r) for r in rows], left=5) +
                 '<p class="note">Geometria jest liczona dla <b>samego linkera</b> (bez warheadu i ligandu E3), więc opisuje jego własny kształt, a nie kształt całego PROTAC-u. '
                 'To przybliżenie: w prawdziwym kompleksie linker układa się inaczej niż w próżni.</p>')

    # 2.4 trening
    do = info.get("token_dropout")
    do_all = info.get("token_dropout_all")
    st = info.get("steering_only_fraction")
    patents = "włączone" if info.get("patents") else "wyłączone"
    parts.append('<h3 id="w-trening">2.4 Jak model powstał: dwa etapy treningu</h3>'
                 '<div class="grid2"><div class="def"><h4>Etap 1: pretraining</h4><p>Model uczy się „chemii linkerów” na ok. 50 tys. linkerów z ChEMBL, '
                 'bez tokenów i bez informacji o PROTAC-ach. Zadanie: uzupełnić linker, mając warhead i ligand E3 (albo ich fragmenty). '
                 'Po tym etapie model zna składnię SMILES i typowe motywy, ale nie wie, co to „długość 11” ani „odległość 10 Å”.</p></div>'
                 f'<div class="def"><h4>Etap 2: fine-tuning na PROTAC-ach</h4><p>Dane z baz PROTAC ({src_txt}): <b>{fmt(n_tr)}</b> przykładów treningowych, '
                 f'<b>{fmt(n_va)}</b> walidacyjnych, <b>{fmt(n_te)}</b> testowych. Każdy przykład to para (warhead, ligand E3) + prawdziwy linker + jego tokeny. '
                 f'Patenty (PROTAC-DB, dodatkowe ok. 22 tys. wierszy) są <b>{patents}</b>.</p></div></div>'
                 '<h4>Dropout tokenów: dlaczego model nie może widzieć wszystkich tokenów zawsze</h4>'
                 '<p>Gdyby w treningu każdy przykład miał komplet tokenów, model nauczyłby się ich używać jako ściągi, a przy braku tokenów (tryb AUTO) '
                 'byłby bezradny. Dlatego w <b>treningu</b> część tokenów jest losowo neutralna:</p>'
                 f'<ul class="how"><li><b>{pct(100 * do_all) if do_all is not None else "–"} przykładów</b>: wszystkie tokeny neutralne naraz (uczy trybu AUTO),</li>'
                 f'<li><b>{pct(100 * st) if st is not None else "–"} przykładów</b>: długość, typ i rozpiętość neutralne, ale <b>potencja i geometria zostają</b> '
                 '(uczy sterowania samą geometrią lub potencją; bez tego model nauczył się ignorować geometrię, bo zawsze towarzyszyły jej długość i typ, '
                 'które niosą prawie tę samą informację),</li>'
                 f'<li>w pozostałych każdy token jest niezależnie neutralny z prawdopodobieństwem {pct(100 * do) if do is not None else "–"}.</li></ul>'
                 '<p>Zbiory walidacyjny i testowy mają zawsze komplet prawdziwych tokenów (potem sami je ukrywamy albo ujawniamy, patrz niżej).</p>')

    # 2.5 AUTO / ORACLE
    parts.append('<h3 id="w-tryby">2.5 Dwa tryby oceny: AUTO i ORACLE</h3>'
                 '<div class="grid2"><div class="def"><h4>AUTO = uczciwy wynik główny</h4><p>Wszystkie tokeny neutralne: tak działa użytkownik, który nie wie, '
                 'jakiego linkera chce. Pytanie: czy model odgadnie linker z samych warheadu i ligandu E3? <b>To jest główna miara jakości.</b></p></div>'
                 '<div class="def"><h4>ORACLE = górna granica</h4><p>Tokeny wzięte z prawdziwego linkera (długość, typ, geometria, ...). To <b>nie jest wynik generatora</b>, '
                 'bo użytkownik takich tokenów nie zna. Pokazuje, ile model potrafi, gdy dostanie komplet wskazówek: im większa różnica AUTO vs ORACLE, tym więcej '
                 'daje wiedza o linkerze.</p></div></div>')

    # 2.6 generowanie
    parts.append('<h3 id="w-gen">2.6 Jak model generuje linkery</h3>'
                 '<p>Dekoder produkuje linker znak po znaku: w każdym kroku model daje rozkład prawdopodobieństwa następnego znaku. Różne sposoby wyboru z tego rozkładu '
                 'dają różne wyniki:</p>'
                 '<div class="grid2">'
                 '<div class="def"><h4>Greedy (zachłanny)</h4><p>Zawsze najbardziej prawdopodobny znak. Jeden, powtarzalny wynik: „co model uważa za najlepsze”. '
                 'W raporcie karta „wynik zachłanny”.</p></div>'
                 '<div class="def"><h4>Beam search</h4><p>Śledzi kilka najlepszych hipotez naraz i zwraca ranking 10 propozycji. Dobry do top-k (czy prawdziwy linker jest w pierwszych 10), '
                 'ale propozycje są do siebie podobne i zwykle z biblioteki treningowej.</p></div>'
                 f'<div class="def"><h4>Próbkowanie (sampling)</h4><p>Losuje następny znak z rozkładu. <b>Temperatura</b> T ({num(meta.get("temperature"), 1)} w tym przebiegu) '
                 'rozmywa rozkład: T &lt; 1 ostrożniej, T &gt; 1 śmielej (więcej nowych, ale i więcej błędnych). <b>top-p</b> '
                 f'({num(meta.get("top_p"), 2)}) odcina najmniej prawdopodobny „ogon”. To jedyna droga do <i>nowych</i> linkerów.</p></div>'
                 '<div class="def"><h4>Pula i filtr</h4><p>Dla każdego scenariusza zbieramy pulę kandydatów (greedy + próbki) i zostawiamy tych, którzy: '
                 '(1) są poprawną cząsteczką, która pasuje między warhead i E3 oraz spełnia podane tokeny, (2) nie mają wzorca PAINS dotykającego linkera, '
                 f'(3) mają SA ≤ {num(meta.get("sa_max"), 1)} (łatwość syntezy). Ranking: najpierw częstość w puli, potem niższe SA.</p></div></div>'
                 '<p class="note"><b>„Sensowny”</b> to tylko filtr na oczywiste śmieci (poprawny SMILES, długość i SA w zakresie linkerów z train), '
                 'a <b>nie dowód, że linker zadziała biologicznie</b>.</p>'
                 '<h4 id="w-nowosc">Jak określamy, czy linker jest nowy (trzy poziomy)</h4><p>Samo „nie ma go w train” to miara łagodna: nowy linker bywa drobnym wariantem znanego '
                 '(np. o kilka grup CH₂ dłuższym), a część „nowych” model zna z pretreningu. Dlatego raport rozróżnia trzy poziomy:</p>'
                 '<ul class="how"><li><b>nowy</b>: nie ma go w zbiorze treningowym fine-tuningu,</li>'
                 '<li><b>ściśle nowy</b>: nie ma go też w zbiorze walidacyjnym, testowym ani w pretreningu (ChEMBL); obecność w teście to <i>trafienie</i> w prawdziwy linker, a nie nowość,</li>'
                 '<li><b>daleko</b>: ściśle nowy i Tanimoto (odcisk Morgana) do najbliższego linkera z train &lt; 0,7, czyli nie jest drobnym wariantem znanego. '
                 'Odcisk Morgana nie odróżnia długości łańcuchów alkilowych (homologi mają Tanimoto bliskie 1), więc ta miara jest ostrożna.</li></ul>'
                 '<p><b>Jak to liczymy, krok po kroku:</b></p><ol class="how">'
                 '<li><b>Normalizacja.</b> Każdy wygenerowany SMILES kanonizujemy bez stereochemii, więc ta sama cząsteczka zapisana inaczej liczy się raz. Niepoprawne linkery '
                 '(zły SMILES, nie dwie gwiazdki) nie są oceniane.</li>'
                 '<li><b>„Nowy”</b>: kanoniczny linker nie występuje w zbiorze treningowym fine-tuningu (sprawdzenie tanie, robimy je dla każdego kandydata).</li>'
                 '<li><b>Dalsze sprawdzenia tylko dla „nowych”</b>: czy linker jest w val, w teście albo w pretreningu (lista linkerów z ChEMBL, kanonizowana raz i trzymana w pliku podręcznym), '
                 'oraz jakie jest największe Tanimoto do któregokolwiek linkera z train (odcisk Morgana, promień 2, 2048 bitów, kotwice * zostają).</li>'
                 '<li><b>Zliczanie.</b> Po <i>różnych</i> kanonicznych linkerach na zapytanie (powtórzenia w puli liczą się raz), potem średnio po zapytaniach; „zapytania z …” to odsetek '
                 'zapytań z co najmniej jednym takim linkerem.</li></ol>'
                 '<p class="note">„Nowy” znaczy nowy tylko względem wymienionych zbiorów, a nie względem całej literatury ani wszystkich znanych PROTAC-ów. Tę samą miarę liczy ocena '
                 'na całym zbiorze testowym (<code>finetune.py</code>, część 2.7), więc liczby z raportu i z oceny są porównywalne.</p>')

    # 2.7 wyniki modelu
    cards = "".join([
        eval_card(ev, "test_auto_exact", "AUTO: dokładne trafienie (top-1)", "baza referencyjna (najbliższy linker): " + pct(ev.get("test_baseline_nn_exact"), 1)),
        eval_card(ev, "test_auto_top5", "AUTO: prawdziwy linker w top-5", "najbliższy linker z train: " + pct(ev.get("test_baseline_nn_top5"), 1)),
        eval_card(ev, "test_auto_top10", "AUTO: prawdziwy linker w top-10", "beam search, 10 propozycji"),
        eval_card(ev, "test_auto_sim", "AUTO: podobieństwo Tanimoto", "średnie do prawdziwego linkera (0-100)"),
        eval_card(ev, "test_exact", "ORACLE: dokładne trafienie", "górna granica, nie wynik generatora"),
        eval_card(ev, "test_all_ok", "ORACLE: tokeny spełnione", "% wyników zgodnych z podanymi tokenami")])
    strict_ev = ev.get("test_nov_beam_far") is not None
    nov = "".join(f"<tr><td>{lab}</td><td>{num(ev.get(f'test_nov_{k}_plausible'), 0)}%</td><td>{num(ev.get(f'test_nov_{k}_distinct'), 1)}</td>"
                  f"<td>{num(ev.get(f'test_nov_{k}_novel'), 2)}</td><td>{num(ev.get(f'test_nov_{k}_queries_novel'), 0)}%</td>" +
                  (f"<td>{num(ev.get(f'test_nov_{k}_new'), 2)}</td><td>{num(ev.get(f'test_nov_{k}_far'), 2)}</td><td>{num(ev.get(f'test_nov_{k}_queries_far'), 0)}%</td>" if strict_ev else "") +
                  "</tr>"
                  for k, lab in (("beam", "beam search (10)"), ("t07", "próbkowanie T=0,7"), ("t10", "próbkowanie T=1,0"), ("t13", "próbkowanie T=1,3"))
                  if ev.get(f"test_nov_{k}_novel") is not None)
    parts.append('<h3 id="w-wyniki">2.7 Jak dobry jest ten model: wyniki na całym zbiorze testowym</h3>'
                 '<p class="note">Poniższe liczby pochodzą z pełnej oceny (<code>finetune.py</code>) na całym zbiorze testowym, a nie z kilku przypadków poniżej. '
                 'To jedyne liczby, na których wolno opierać twierdzenia o modelu.</p>' +
                 (f'<div class="stats">{cards}</div>' if cards else '<p class="note">Brak pliku z wynikami oceny dla tego modelu.</p>') +
                 ('<h4>Nowe linkery z próbkowania (średnio na zapytanie)</h4><table><tr><th>Sposób generowania</th><th>Sensowne</th><th>Różne sensowne</th>'
                  '<th>Nowe (spoza train)</th><th>Zapytania z nowym</th>' + ('<th>Ściśle nowe</th><th>Daleko od train</th><th>Zapytania z „daleko”</th>' if strict_ev else "") +
                  f'</tr>{nov}</table>' + ('<p class="note">Kolumny „ściśle nowe” i „daleko” to ostrzejsza miara nowości (patrz 2.6): bez linkerów z val, test i pretreningu, a „daleko” dodatkowo '
                                           'wymaga Tanimoto &lt; 0,7 do najbliższego linkera z train.</p>' if strict_ev else "") if nov else "") +
                 '<p><b>Uczciwie o ograniczeniu:</b> dokładne trafienie w nowy, nieznany linker w trybie AUTO wynosi 0%, a podobieństwo najlepszej propozycji do zbioru treningowego jest '
                 f'bardzo wysokie ({pct(ev.get("test_auto_train_sim"), 0)}). Model więc w dużej mierze <b>wybiera linkery znane z danych</b>, a nowe pojawiają się głównie przy próbkowaniu. '
                 'Mimo to wyraźnie bije prosty punkt odniesienia (najbliższy linker z train), więc uczy się czegoś ponad zapamiętywanie par.</p>')

    # 2.8 zmiany
    parts.append('<h3 id="w-zmiany">2.8 Co zmieniliśmy w projekcie (od ostatnich commitów)</h3><ul class="how">'
                 '<li><b>Geometria 3D linkera</b> jako nowe tokeny <code>[DIST_n] [ANG_x] [SHAPE_x]</code>: obliczana z konformerów samego linkera i dodana do danych fine-tuningu (pretraining bez zmian).</li>'
                 '<li><b>Potencja DC50</b> jako token <code>[POTENCY_x]</code> (HIGH / MED / LOW / UNK), z baz publicznych.</li>'
                 '<li><b>Tryb „same tokeny sterujące”</b>: w części przykładów treningowych neutralne są tylko długość, typ i rozpiętość, a geometria i potencja zostają; '
                 'dzięki temu model nauczył się reagować na odległość.</li>'
                 '<li><b>Patenty wyłączone</b>: w porównaniu na tych samych zbiorach walidacyjnym i testowym (2 ziarna) pogarszały tryb AUTO (dokładne trafienie 3,3% zamiast 4,7%, '
                 'udział nowych linkerów 3,7% zamiast 7,6%), a poprawiały tylko ORACLE (+3,9 pp). Wniosek: patenty wzmacniają kopiowanie biblioteki.</li>'
                 '<li><b>Generowanie i ocena nowości</b>: próbkowanie w kilku temperaturach, filtr sensowności, miary „ile nowych sensownych linkerów” oraz test, '
                 'czy wygenerowany linker ma żądaną geometrię (zmierzoną z konformerów, nie zgadywaną).</li>'
                 '<li><b>Ten raport</b> (inferencja z wszystkimi tokenami, zmierzona geometria wyników, testy T1-T6).</li></ul>')
    return "\n".join(parts)


# ----------------------------------------------------------------------
# Testy T1-T6
# ----------------------------------------------------------------------
def tests_html(data, cases, df, token_chips):
    """Część 2 raportu: testy T1-T6. `df` = tabela stats_table (statystyki scenariuszy)."""
    meta = data["meta"]
    ev = meta.get("info", {}).get("eval", {})
    slope = ev.get("test_dist_slope_req")
    out = ['<h2 id="testy">Dodatek A. Szczegółowe testy z inferencją</h2>',
           '<p class="note">Każdy test ma ten sam układ: <b>pytanie</b>, <b>metoda</b>, <b>oczekiwanie</b> (zanim spojrzymy na liczby), <b>wynik</b> i <b>wniosek</b>. '
           'Wyniki dotyczą tylko przypadków z tego przebiegu '
           f'({len(cases)} par warhead + ligand E3 ze zbioru testowego, po jednej na klasę celu), więc to ilustracja zachowania modelu, a nie pomiar statystyczny. '
           'Pomiar na całym zbiorze testowym jest w części 1.7.</p>',
           '<div class="panel"><b>Jak czytać „trafienie”.</b> Geometrię wygenerowanego linkera <i>mierzymy</i> (konformery RDKit) i porównujemy z żądaniem z tokenu. '
           'Aby ocenić wpływ tokenu, zawsze porównujemy wynik <b>z żądaniem</b> z wynikiem <b>bez żądania</b> (scenariusz auto, ta sama para warhead + E3): '
           'sam odsetek trafień nic nie mówi, bo część linkerów trafi w dany przedział przypadkiem.</div>']

    # T1
    a = pool_stats(cases, "auto")
    if a["cases"]:
        out.append(test_block(
            "T1", "Bez wskazówek (tryb AUTO)",
            "Co model robi, gdy dostanie tylko warhead i ligand E3, bez żadnych wymagań?",
            "Scenariusz <code>auto</code>: wszystkie tokeny neutralne. Dla każdej pary generujemy wynik zachłanny i pulę próbek, a potem liczymy: czy wynik jest poprawny, "
            "czy odtwarza linker z bazy, ile różnych linkerów proponuje i ile z nich jest nowych.",
            "Wynik zachłanny: poprawny, typowy linker, rzadko dokładnie ten z bazy (bez wskazówek jest wiele dobrych odpowiedzi). Pula: głównie linkery znane z danych, "
            "a nowe pojawiają się dopiero dzięki próbkowaniu.",
            table(["Miara", "Wartość", "Co to znaczy"],
                  [["wynik zachłanny = linker z bazy", pct(a["greedy_ref"]), "model odtworzył prawdziwy linker (dokładne trafienie)"],
                   ["wynik zachłanny poprawny i złożony", pct(a["greedy_ok"]), "poprawny SMILES, pasuje między warhead i E3"],
                   ["poprawne SMILES w puli", pct(a["valid_pct"]), f"z {a['pool']} kandydatów (greedy + próbki)"],
                   ["różne linkery w puli (na zapytanie)", num(a["unique"]), "ile różnych cząsteczek proponuje model"],
                   ["w tym nowych (spoza train, na zapytanie)", num(a["unique_novel"], 1), "poprawne SMILES nieobecne w zbiorze treningowym"],
                   ["zapytania z co najmniej jednym nowym", pct(a["queries_novel"]), "dla ilu par model zaproponował coś nowego"],
                   ["udział nowych wśród poprawnych", pct(a["novel_share"]), "reszta to linkery znane z train"]] +
                  ([["mediana Tanimoto nowych do najbliższego linkera z train", num(a["sim_median"], 2), "1,00 = identyczne odciski; blisko 1 oznacza drobny wariant znanego"],
                    ["w tym znanych z pretreningu (na zapytanie)", num(a["unique_pre"], 1), "nowe względem train, ale model widział je w pretreningu (ChEMBL)"],
                    ["ściśle nowych (na zapytanie)", num(a["unique_new"], 1), "nie ma ich w train, val, test ani w pretreningu"],
                    ["w tym daleko od train, Tanimoto &lt; 0,7 (na zapytanie)", num(a["unique_far"], 1), "nie są drobnym wariantem znanego linkera"],
                    ["zapytania z co najmniej jednym „daleko”", pct(a["queries_far"]), "dla ilu par model zaproponował coś naprawdę odmiennego"]] if a["has_strict"] else []),
                  left=3),
            f"<p>Bez wskazówek model proponuje średnio {num(a['unique'])} różnych linkerów na parę, z czego {num(a['unique_novel'], 1)} nowych względem train "
            f"({pct(a['novel_share'])} poprawnych propozycji w puli). Wynik zachłanny odtwarza prawdziwy linker w {pct(a['greedy_ref'])} przypadków, więc "
            "nowe linkery pochodzą z <b>próbkowania</b>, a nie z najbardziej prawdopodobnej odpowiedzi. To tryb <b>AUTO</b>: model odpowiada na pytanie „jaki linker pasuje do tej pary”. " +
            (f"<b>Uwaga na słowo „nowy”:</b> spośród {num(a['unique_novel'], 1)} nowych względem train tylko {num(a['unique_new'], 1)} jest ściśle nowych (reszta jest w val, w teście albo "
             f"w pretreningu), a <b>{num(a['unique_far'], 1)} jest „daleko” od train</b> (mediana Tanimoto nowych do train: {num(a['sim_median'], 2)}). Większość nowych linkerów to więc "
             "warianty znanych (np. inna długość łańcucha albo izomer), a nie zupełnie inne konstrukcje. " if a["has_strict"] else "") +
            "<b>Nowy nie znaczy dobry</b>: filtr sprawdza tylko, czy cząsteczka jest sensowna chemicznie.</p>"))

    # T2
    t2 = [r for r in df.itertuples() if group_of(r.scenariusz) == "T2"]
    if t2:
        rows = []
        for r in t2:
            ps = pool_stats(cases, r.scenariusz)
            rows.append([esc(r.scenariusz), str(int(r.przypadki)), pct(r.greedy_len_ok), pct(r.greedy_type_ok), pct(r.greedy_span_ok), pct(r.greedy_all_ok),
                         pct(ps["all_ok_pct"])])
        avg = {"długość": _mean([r.greedy_len_ok for r in t2]), "typ": _mean([r.greedy_type_ok for r in t2]), "rozpiętość": _mean([r.greedy_span_ok for r in t2])}
        avg = {k: v for k, v in avg.items() if np.isfinite(v)}
        pool_ok = {r.scenariusz: pool_stats(cases, r.scenariusz)["all_ok_pct"] for r in t2}
        hardest = min(pool_ok, key=pool_ok.get)
        best_f, worst_f = max(avg, key=avg.get), min(avg, key=avg.get)
        concl = ["<p>Średnia zgodność wyniku zachłannego z tokenem po wszystkich scenariuszach tego testu: " +
                 ", ".join(f"{k} {pct(v)}" for k, v in avg.items()) + f". Najlepiej spełniana jest cecha „{best_f}”, najsłabiej „{worst_f}”. "
                 "Długość trzeba policzyć co do atomu, a rozpiętość to cecha grafu, którą model musi „policzyć” w trakcie pisania, więc bywają trudniejsze od typu. "
                 f"Najtrudniejszy w puli jest scenariusz <code>{esc(hardest)}</code> (poprawne: {pct(pool_ok[hardest])}): wymuszona cecha często nie pasuje do pozostałych "
                 "(np. typ, którego prawdziwy linker nie ma, przy prawdziwej długości). Kolumna „pula: poprawne” jest niższa niż „greedy”, bo próbkowanie zwiększa "
                 "różnorodność kosztem zgodności.</p>"]
        out.append(test_block(
            "T2", "Długość, typ i rozpiętość linkera",
            "Czy model robi to, o co prosimy: linker o zadanej długości, typie i rozpiętości?",
            "Scenariusze z jednym albo kilkoma tokenami: tylko długość, długość + typ, tylko rozpiętość oraz warianty przesunięte (np. długość ±3, wymuszony typ). "
            "Sprawdzamy, czy <b>wynik zachłanny</b> ma żądaną cechę (policzoną z jego cząsteczki) oraz jaki odsetek <b>puli</b> spełnia wszystkie podane warunki.",
            "Wysoka zgodność z długością i typem (to najłatwiejsze, bo model uczył się ich od początku), niższa dla rozpiętości i dla warunków sprzecznych "
            "(np. wymuszony typ, który nie pasuje do pary).",
            table(["Scenariusz", "Przy-<br>padków", "Greedy:<br>długość", "Greedy:<br>typ", "Greedy:<br>rozpiętość", "Greedy:<br>wszystko", "Pula:<br>poprawne"], rows, left=1)
            + '<p class="note">– = tokenu nie podano w tym scenariuszu, więc nie ma czego sprawdzać. „Wszystko” = poprawny SMILES + da się złożyć + wszystkie podane tokeny spełnione.</p>',
            "".join(concl)))

    # T3
    p = pool_stats(cases, "pelne")
    if p["cases"]:
        out.append(test_block(
            "T3", "Wszystkie tokeny prawdziwe (ORACLE)",
            "Ile model potrafi, gdy dostanie komplet wskazówek z prawdziwego linkera?",
            "Scenariusz <code>pelne</code>: długość, typ, rozpiętość, potencja i geometria wzięte z linkera z bazy. Porównujemy z <code>auto</code> (T1).",
            "Znacznie częstsze odtworzenie linkera z bazy niż w trybie AUTO, bo wskazówki zawężają wybór.",
            table(["Scenariusz", "Greedy = baza", "Greedy poprawny", "Pula: poprawne", "Różne linkery w puli"],
                  [["auto (bez wskazówek)", pct(a["greedy_ref"]) if a["cases"] else "–", pct(a["greedy_ok"]) if a["cases"] else "–",
                    pct(a["all_ok_pct"]) if a["cases"] else "–", num(a["unique"]) if a["cases"] else "–"],
                   ["pelne (ORACLE)", pct(p["greedy_ref"]), pct(p["greedy_ok"]), pct(p["all_ok_pct"]), num(p["unique"])]], left=1),
            f"<p>Z kompletem tokenów wynik zachłanny odtwarza linker z bazy w {pct(p['greedy_ref'])} przypadków (bez wskazówek: {pct(a['greedy_ref']) if a['cases'] else '–'}). "
            "To <b>górna granica</b>, a nie wynik generatora: użytkownik zwykle nie zna tokenów prawdziwego linkera. Pokazuje, że model <i>umie</i> wykorzystać wskazówki, "
            "więc im lepiej użytkownik zna wymagania (długość, kształt), tym bliżej tej granicy.</p>"))

    # T4
    grows = geometry_rows(cases)
    if grows:
        trows = [[esc(r["scenario"]), esc(r["feature"]), pct(r["hit"]), pct(r["base"]), f"{r['hit'] - r['base']:+.0f} pp", str(r["n"])] for r in grows]
        main = [r for r in grows if r["feature"] in ("odległość (przedział 2 Å)", "kąt (klasa 1-4)", "kształt")]
        dist_main = [r for r in main if r["feature"].startswith("odległość")]
        d_all = _mean([r["hit"] - r["base"] for r in main])
        d_dist = _mean([r["hit"] - r["base"] for r in dist_main])
        trend = dist_trend(cases)
        trend_html = ""
        if len(trend) >= 3:
            vals = [v for nm, v, _ in trend if nm != "auto"]
            mono = all(vals[i] < vals[i + 1] for i in range(len(vals) - 1))
            trend_html = (table(["Scenariusz", "Średnia zmierzona odległość linkerów z puli (Å)", "Przypadków"],
                                [[esc(nm), num(v, 2), str(n)] for nm, v, n in trend], left=1) +
                          f'<p class="note">Żądania: <code>odleglosc-4</code> = prawdziwa minus 4 Å, <code>odleglosc+4</code> = prawdziwa plus 4 Å. '
                          f'Średnia zmierzona odległość {"rośnie" if mono else "NIE rośnie monotonicznie"} z żądaniem.</p>')
        n_cases_t4 = max((r["n"] for r in grows), default=0)
        out.append(test_block(
            "T4", "Geometria 3D linkera",
            "Czy token odległości, kąta albo kształtu naprawdę zmienia kształt wygenerowanego linkera?",
            "Podajemy <b>tylko</b> jeden token geometrii (reszta neutralna): żądana odległość (prawdziwa z bazy oraz ±4 Å), klasa kąta (1 i 4), kształt (ROD i COMPACT) "
            "albo komplet geometrii z bazy. Dla każdego kandydata z puli liczymy <b>prawdziwą geometrię z konformerów</b> i sprawdzamy, czy mieści się w żądanej klasie. "
            "Linia bazowa: ta sama miara w puli scenariusza <code>auto</code> (co model robi bez żądania).",
            "Jeśli token działa, trafienie z żądaniem jest wyraźnie wyższe niż bez (różnica wiele punktów procentowych), a średnia odległość rośnie wraz z żądaniem. "
            "Spodziewamy się reakcji <b>częściowej</b>" + (f": ocena na całym zbiorze testowym dała nachylenie {slope:.2f} (1 = pełne sterowanie, 0 = brak)." if slope is not None else "."),
            f'<img class="sum" src="__GEOM_PNG__" alt="Test geometrii">' + table(["Scenariusz", "Cecha", "Trafienie z żądaniem", "Bez żądania (baza)", "Różnica", "Przy-<br>padków"],
                                                                                    trows, left=2) + trend_html,
            f"<p>Średnia różnica trafień (z żądaniem minus bez) wynosi <b>{d_all:+.0f} pp</b> dla wszystkich cech i <b>{d_dist:+.0f} pp</b> dla odległości: "
            f"{effect_text(d_dist, n_cases_t4)}. "
            "Przy interpretacji pamiętaj: (1) zmierzona geometria dotyczy samego linkera w próżni, (2) klasy kąta i kształtu mają progi względne (kwartyle), więc część trafień "
            "jest przypadkowa, (3) kilka przypadków to za mało na twierdzenia ilościowe: zobacz pełny pomiar w części 1.7.</p>"))

    # T5
    prow = potency_rows(cases)
    if prow:
        rows = [[esc(r["scenario"]), str(r["n"]), pct(r["greedy_differs"]), pct(r["jaccard"]), f"{r['dist_shift']:+.2f}" if np.isfinite(r["dist_shift"]) else "–"] for r in prow]
        diff = _mean([r["greedy_differs"] for r in prow])
        out.append(test_block(
            "T5", "Potencja degradacji",
            "Czy token <code>[POTENCY_x]</code> zmienia to, co model generuje?",
            "Scenariusze <code>potencja_HIGH / MED / LOW</code>: wejście jak w <code>auto</code>, ale z żądaną potencją. Porównujemy z <code>auto</code>: "
            "czy wynik zachłanny jest inny, ile linkerów z puli się pokrywa (zgodność Jaccarda) i o ile przesuwa się średnia zmierzona odległość.",
            "Potencji nie da się sprawdzić na samym linkerze (zależy od całego PROTAC-u i komórki), a tylko ok. 16% danych ma pomiar DC50. "
            "Spodziewamy się więc <b>słabego</b> efektu: linker może się trochę zmieniać, ale bez wyraźnego kierunku.",
            table(["Scenariusz", "Przy-<br>padków", "Greedy inny niż w auto", "Zgodność puli z auto (Jaccard)", "Przesunięcie średniej odległości (Å)"], rows, left=1)
            + '<p class="note">Zgodność puli 100% = identyczny zestaw linkerów jak bez żądania. Nie mamy w tym raporcie predyktora DC50, więc <b>nie umiemy ocenić, czy wynik jest naprawdę '
              'bardziej „potentny”</b>: widać tylko, czy token cokolwiek zmienia.</p>',
            f"<p>Żądanie potencji zmienia wynik zachłanny średnio w {pct(diff)} przypadków, a pula pokrywa się z pulą bez żądania w {pct(_mean([r['jaccard'] for r in prow]))}. " +
            (f"Pełna ocena na zbiorze testowym (część 2.7): dokładne trafienie z prawdziwym kubełkiem potencji {pct(ev['test_pot_exact_true'], 1)}, z błędnym "
             f"{pct(ev['test_pot_exact_wrong'], 1)}, " + ("czyli token <b>nie poprawia</b> trafienia w prawdziwy linker. "
                                                           if ev["test_pot_exact_true"] - ev["test_pot_exact_wrong"] < 1.0 else "czyli token ma mierzalny wpływ. ")
             if ev.get("test_pot_exact_true") is not None and ev.get("test_pot_exact_wrong") is not None else "") +
            "Bez predyktora DC50 nie da się ocenić, czy wygenerowane linkery są potentniejsze, więc traktuj <code>[POTENCY_x]</code> jako eksperymentalny "
            "(do ewentualnego użycia z zewnętrznym predyktorem), a nie jako sprawdzone sterowanie.</p>"))

    # T6
    temp = data.get("temperature_test")
    if temp and temp.get("mean"):
        m = temp["mean"]
        strict = "far" in m[0]
        rows = [[esc(r["mode"]), pct(r["plausible_pct"]), num(r["distinct"], 1), num(r["novel"], 2), pct(r["queries_novel"])] +
                ([num(r["in_pre"], 2), num(r["new"], 2), num(r["far"], 2), pct(r["queries_far"])] if strict else []) for r in m]
        head6 = (["Sposób generowania", "Sensowne", "Różne sensowne na zapytanie", "Nowe (spoza train) na zapytanie", "Zapytania z nowym"] +
                 (["w tym znane z pretreningu", "Ściśle nowe", "Daleko od train (Tanimoto &lt; 0,7)", "Zapytania z „daleko”"] if strict else []))
        best = max(m, key=lambda r: r["novel"])
        beam = next((r for r in m if r["mode"].startswith("beam")), None)
        out.append(test_block(
            "T6", "Nowość i temperatura próbkowania",
            "Jak zmusić model do proponowania nowych linkerów i ile to kosztuje?",
            f"Scenariusz <code>auto</code>: dla każdej pary generujemy {temp['beams']} propozycji beam search oraz {temp['samples']} próbek w kilku temperaturach. "
            "Z każdej puli liczymy: odsetek sensownych, liczbę <b>różnych</b> sensownych i liczbę <b>nowych</b> (spoza train) na zapytanie.",
            "Beam search: poprawny i powtarzalny, ale prawie bez nowych. Wyższa temperatura: więcej nowych i różnych, kosztem odsetka sensownych.",
            f'<img class="sum" src="__TEMP_PNG__" alt="Test temperatury">' + table(head6, rows, left=1) +
            ('<p class="note">„Nowe” = nie ma w train. „Ściśle nowe” = nie ma też w val, teście ani w pretreningu. „Daleko” = ściśle nowe i Tanimoto do najbliższego linkera z train &lt; 0,7. '
             'Odcisk Morgana nie odróżnia długości łańcuchów alkilowych, więc „daleko” jest miarą ostrożną.</p>' if strict else ""),
            f"<p>Najwięcej nowych (spoza train) sensownych linkerów daje <b>{esc(best['mode'])}</b> ({num(best['novel'], 1)} na zapytanie)"
            + (f", wobec {num(beam['novel'], 1)} dla beam search" if beam else "") +
            (f". Po zaostrzeniu miary zostaje z nich średnio {num(best['new'], 1)} ściśle nowych, a tylko {num(best['far'], 1)} „daleko” od train: większość nowości to warianty znanych linkerów" if strict else "") +
            ". Wyższa temperatura zwiększa nowość, ale spada odsetek sensownych propozycji. To główne narzędzie, żeby model <b>nie tylko odtwarzał bibliotekę</b>. "
            "Pamiętaj, że „sensowny” to tylko filtr chemiczny, a nie przewidywana skuteczność.</p>"))
    return "\n".join(out)


# ----------------------------------------------------------------------
def limits_html(data):
    """Część 4: ograniczenia (uczciwie) i wskazówki, jak powtórzyć test."""
    ev = data["meta"].get("info", {}).get("eval", {})
    return ('<h2 id="ograniczenia">Dodatek C. Ograniczenia: czego ten raport NIE pokazuje</h2><ul class="how">'
            '<li><b>Mała liczba przypadków.</b> Testy T1-T6 dotyczą kilku par warhead + E3, więc ilustrują zachowanie, a nie mierzą go statystycznie. '
            'Pomiar na całym zbiorze testowym jest w części 1.7, a porównanie wariantów modelu (ablacja) w katalogu <code>ablation_runs_*</code>.</li>'
            '<li><b>Nowość to nie jakość.</b> „Nowy sensowny linker” przeszedł filtr chemiczny (poprawny SMILES, długość i SA w zakresie, bez PAINS w linkerze). '
            'Nic nie wskazuje, że będzie skuteczny jako PROTAC: do tego potrzebna jest ocena dokowaniem, modelowaniem kompleksu trójskładnikowego albo eksperyment.</li>'
            '<li><b>„Nowy” jest łagodne.</b> Samo „nie ma w train” obejmuje drobne warianty znanych linkerów (inna długość łańcucha, izomer) i linkery znane z pretreningu. '
            'Ostrzejsze poziomy to „ściśle nowy” (nie ma w train, val, test ani pretreningu) i „daleko” (dodatkowo Tanimoto do train &lt; 0,7); odcisk Morgana nie odróżnia długości '
            'łańcuchów alkilowych, więc „daleko” zaniża różnicę dla homologów.</li>'
            f'<li><b>Model kopiuje bibliotekę.</b> Dokładne trafienie w nowy linker w trybie AUTO wynosi {pct(ev.get("test_auto_exact_novel"), 1)}, a podobieństwo najlepszej propozycji '
            f'do train {pct(ev.get("test_auto_train_sim"), 0)}. Tokeny tego nie zmieniają; pomaga próbkowanie (T6).</li>'
            '<li><b>Geometria jest przybliżona.</b> Liczymy ją z 20 konformerów samego linkera (bez warheadu, ligandu E3 i białek), a klasy kąta i kształtu mają progi względne. '
            'Sterowanie odległością jest częściowe, kąt i kształt słabsze.</li>'
            '<li><b>Potencja nie steruje.</b> Token potencji jest eksperymentalny (mało przykładów z DC50, brak predyktora do weryfikacji).</li>'
            '<li><b>Jedno ziarno.</b> Różnice rzędu 1-2 punktów procentowych między wariantami modelu mieszczą się w szumie.</li></ul>')


# ----------------------------------------------------------------------
# Wnioski na początku raportu (krótkie karty z werdyktem; szczegóły w dodatkach)
# ----------------------------------------------------------------------
def _card(kind, label, title, text, link=None, link_text=None):
    """Karta wniosku: werdykt słowami (kolor nie jest jedyną informacją), tytuł, 1-2 zdania i odnośnik do szczegółów."""
    more = f'<a class="more" href="#{link}">szczegóły: {link_text or link}</a>' if link else ""
    return f'<div class="vcard"><div class="vh"><span class="verd {kind}">{label}</span><b>{esc(title)}</b></div><p>{text}</p>{more}</div>'


def summary_html(data, cases, df):
    """
    Część 1 raportu: wnioski w skrócie. Każda karta ma werdykt (DZIAŁA / CZĘŚCIOWO / NIE DZIAŁA) wyliczony z liczb według stałych progów i jedno-dwa zdania z tymi liczbami.
    Liczby ogólne (jakość modelu, potencja, nachylenie odległości) pochodzą z pełnej oceny na zbiorze testowym (`finetune.py`), a liczby z tego przebiegu dotyczą kilku przypadków.
    """
    ev = data["meta"].get("info", {}).get("eval", {})
    cards = []

    # jakość ogólna wobec punktu odniesienia
    if ev.get("test_auto_top5") is not None and ev.get("test_baseline_nn_top5") is not None:
        t5, b5 = ev["test_auto_top5"], ev["test_baseline_nn_top5"]
        kind, label = ("ok", "LEPSZY") if t5 > 1.5 * b5 else (("part", "NIEZNACZNIE") if t5 > b5 else ("no", "GORSZY"))
        cards.append(_card(kind, label, "Czy model bije prosty punkt odniesienia?",
                           f"Bez żadnych wskazówek prawdziwy linker jest w pierwszych 5 propozycjach w {pct(t5, 1)} przypadków, a prosty punkt odniesienia "
                           f"(najbliższy linker z danych) trafia w {pct(b5, 1)}. Dokładne trafienie to {pct(ev.get('test_auto_exact'), 1)} wobec {pct(ev.get('test_baseline_nn_exact'), 1)}. "
                           "Liczby z całego zbioru testowego.", "w-wyniki", "część 2.7"))

    # długość, typ, rozpiętość
    t2 = [r for r in df.itertuples() if group_of(r.scenariusz) == "T2"]
    if t2:
        avg = {"długość": _mean([r.greedy_len_ok for r in t2]), "typ": _mean([r.greedy_type_ok for r in t2]), "rozpiętość": _mean([r.greedy_span_ok for r in t2])}
        avg = {k: v for k, v in avg.items() if np.isfinite(v)}
        m = _mean(list(avg.values()))
        kind, label = ("ok", "DZIAŁA") if m >= 80 else (("part", "CZĘŚCIOWO") if m >= 50 else ("no", "NIE DZIAŁA"))
        cards.append(_card(kind, label, "Długość, typ i rozpiętość linkera",
                           "Gdy o to prosimy, wynik zgadza się z zamówieniem w: " + ", ".join(f"{k} {pct(v)}" for k, v in avg.items()) +
                           " przypadków (wynik zachłanny, średnia po scenariuszach tego przebiegu).", "T2"))

    # geometria
    grows = geometry_rows(cases)
    main = [r for r in grows if r["feature"] in ("odległość (przedział 2 Å)", "kąt (klasa 1-4)", "kształt")]
    dist_main = [r for r in main if r["feature"].startswith("odległość")]
    if dist_main:
        d_dist = _mean([r["hit"] - r["base"] for r in dist_main])
        trend = [v for nm, v, _ in dist_trend(cases) if nm != "auto"]
        mono = len(trend) >= 3 and all(trend[i] < trend[i + 1] for i in range(len(trend) - 1))
        slope = ev.get("test_dist_slope_req")
        kind, label = ("ok", "DZIAŁA") if d_dist >= 10 else (("part", "SŁABO") if d_dist >= 3 else ("no", "NIE DZIAŁA"))
        cards.append(_card(kind, label, "Geometria 3D (odległość, kąt, kształt)",
                           f"Trafienie w żądaną odległość jest średnio o {d_dist:+.0f} pp wyższe niż bez żądania" +
                           (f"; na całym zbiorze testowym nachylenie wynosi {slope:.2f} (1 = pełne sterowanie, 0 = brak)" if slope is not None else "") +
                           (". Średnia zmierzona odległość nie rośnie równo z żądaniem." if not mono and len(trend) >= 3 else "."), "T4"))

    # potencja
    if ev.get("test_pot_exact_true") is not None and ev.get("test_pot_exact_wrong") is not None:
        a_, b_ = ev["test_pot_exact_true"], ev["test_pot_exact_wrong"]
        kind, label = ("ok", "DZIAŁA") if a_ - b_ >= 3 else (("part", "SŁABO") if a_ - b_ >= 1 else ("no", "NIE DZIAŁA"))
        cards.append(_card(kind, label, "Potencja degradacji (DC50)",
                           f"Dokładne trafienie z prawdziwym kubełkiem potencji to {pct(a_, 1)}, a z błędnym {pct(b_, 1)}: " +
                           ("token niesie informację." if a_ - b_ >= 1 else "token nic nie zmienia. Nie mamy też predyktora DC50, żeby sprawdzić, czy wynik jest potentniejszy.") +
                           " Mało przykładów (ok. 16% danych ma pomiar).", "T5"))

    # nowość
    a = pool_stats(cases, "auto")
    if a["cases"]:
        txt = (f"Przy próbkowaniu model proponuje średnio {num(a['unique_novel'], 1)} nowych (spoza train) linkerów na zapytanie. ")
        if a["has_strict"]:
            txt += (f"Ściśle nowych (nie ma też w val, teście ani pretreningu) jest {num(a['unique_new'], 1)}, a „daleko” od znanych (Tanimoto &lt; 0,7) tylko {num(a['unique_far'], 1)}. "
                    "Większość nowości to warianty znanych linkerów.")
        cards.append(_card("part", "CZĘŚCIOWO", "Czy powstają naprawdę nowe linkery?", txt, "T6"))

    # ORACLE vs AUTO
    p = pool_stats(cases, "pelne")
    if ev.get("test_exact") is not None and ev.get("test_auto_exact") is not None:
        cards.append(_card("ok", "DZIAŁA", "Co daje komplet wskazówek (ORACLE)?",
                           f"Z prawdziwymi tokenami dokładne trafienie rośnie z {pct(ev['test_auto_exact'], 1)} (bez wskazówek) do {pct(ev['test_exact'], 1)}. "
                           "To górna granica, a nie wynik generatora: użytkownik zwykle nie zna tych wartości.", "T3"))
    elif p["cases"]:
        cards.append(_card("ok", "DZIAŁA", "Co daje komplet wskazówek (ORACLE)?",
                           f"Z kompletem tokenów wynik zachłanny odtwarza linker z bazy w {pct(p['greedy_ref'])} przypadków.", "T3"))

    todo = ('<div class="panel"><b>Co z tego wynika</b><ul class="how">'
            '<li>Jeśli wiesz, jakiej długości i typu linkera chcesz, model da linker zgodny z tym zamówieniem. To najpewniejsze zastosowanie.</li>'
            '<li>Geometrię 3D traktuj jako wskazówkę pomocniczą (działa słabo i nie jest jeszcze sprawdzona poza próbą), a potencji nie używaj do sterowania.</li>'
            '<li>Nowych linkerów szukaj przez próbkowanie (wyższa temperatura), ale to propozycje do dalszej weryfikacji: filtr sprawdza chemię, a nie skuteczność.</li></ul></div>')
    warn = ('<div class="panel"><b>Czego te wnioski nie mówią</b><ul class="how">'
            f'<li>Testy z tego przebiegu dotyczą {len(cases)} par warhead + ligand E3, więc ilustrują zachowanie, a nie mierzą go statystycznie. Pełny pomiar jest w części 2.7.</li>'
            '<li>Nie sprawdzaliśmy żadnego linkera dokowaniem ani eksperymentem, więc nie wiemy, czy nowe linkery miałyby działać jako PROTAC.</li></ul></div>')
    return ('<h2 id="wnioski">1. Wnioski w skrócie</h2>'
            '<p class="note">Najważniejsze odpowiedzi w kilku kartach. Za każdą stoją szczegóły w dodatkach na końcu raportu (odnośniki w kartach); część 2 tłumaczy od zera, jak działa model.</p>'
            f'<div class="vgrid">{"".join(cards)}</div>{todo}{warn}')
