"""
Przygotowanie danych do fine-tuningu: łączenie baz PROTAC (DATASETS/unified/*.csv), deduplikacja, tokeny warunkujące
i split CHEMICZNY lub BIOLOGICZNY z raportem przecieków.

Format:  [L_<n>] [LINK_<typ>] [SPAN_<n>] [E3_<klasa>] [TGT_<klasa>] <warhead z *> <SEP> <ligand E3 z *>   ->   linker z dwoma *
(reguły tokenów w common/protac_format.py, parametry w config.yaml -> data.finetune_*)

Uruchomienie (z korzenia projektu):  python -m protac_link.data.prepare_finetune_data
Wynik: DATASETS/finetune_dataset_1d.csv (z kolumną split), _train.csv / _val.csv / _test.csv i _split.txt (nazwa strategii).
"""
import os
import random
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from protac_link.common.chem import mol_or_none, n_dummies, no_stereo, strip_dummies
from protac_link.common.config import abspath, load_config
from protac_link.analysis.honest_eval import leakage_lines, leakage_stats, max_similarity
from protac_link.common.protac_format import (ang_class, build_input, dist_class, e3_class, linker_span, linker_type, potency_class,
                                              shape_class, target_class)
from protac_link.data.linker_geometry import get_geometry

# Strategie splitu: klucz = kolumna grupująca (grupa trafia w całości do jednego zbioru)
CHEMICAL = {"pair": "key_pair", "linker": "key_linker", "warhead": "key_warhead", "warhead_scaffold": "key_warhead_scaffold"}
BIOLOGICAL = {"target": "key_target", "e3": "key_e3"}
ALL_KEYS = {**CHEMICAL, **BIOLOGICAL}
ALL_STRATEGIES = ["random"] + list(ALL_KEYS)

# Rzadkie atomy (metale itp.) nie występują w pretrainingu, a tokenizer rozbija je na litery.
ALLOWED_ATOMS = {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Se", "Br", "I"}
REQUIRED_COLS = ["warhead_smiles", "e3_smiles", "linker_smiles", "protac_smiles"]
ACTIVITY_COLS = ["dc50_nm", "dc50_op", "dmax_pct"]       # aktywność degradacji z baz (convert_databases); pusta dla części wierszy
GEOMETRY_COLS = ["dist_med", "ang_med", "npr1", "npr2"]  # geometria 3D linkera z konformerów samego linkera (data/linker_geometry.py)
OPTIONAL_COLS = ["target_name", "e3_ligase", "target_uniprot", *ACTIVITY_COLS]
OUTPUT_COLS = ["input", "target", "protac_smiles", "linker_len", "linker_span", "linker_type", "e3_class", "warhead_type",
               "target_name", "target_uniprot", "source", "split", *ACTIVITY_COLS, "potency",
               *GEOMETRY_COLS, "dist_class", "ang_class", "shape_class"]


def normalize(mol):
    """Wszystkie punkty przyłączenia ([*:1], [1*], [*]) -> zwykłe '*'; kanoniczny SMILES."""
    m = Chem.Mol(mol)                      # kopia, nie ruszamy oryginału
    for a in m.GetAtoms():
        if a.GetAtomicNum() == 0:              # atom '*' (punkt przyłączenia): zerujemy izotop i numer mapowania
            a.SetIsotope(0)
            a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m)


def warhead_scaffold(mol, fallback):
    """Rusztowanie Murcko warheadu (bez '*'); gdy się nie da - `fallback`."""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=strip_dummies(mol, sanitize=True)) or fallback
    except Exception:
        return fallback


def clean_text(value, upper=False):
    """Napis z komórki bazy -> przycięty (małe/duże litery) albo None dla pustych i NaN."""
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip().upper() if upper else value.strip().lower()


def target_tokens(uniprot, name):
    """Wierzchołki celu jednego wiersza: składniki UniProt ("U:P10275") i nazwy ("N:smarca2"); lista pusta, gdy wiersz nie ma celu."""
    def tokens(value, prefix, lower=False):
        if not isinstance(value, str):
            return []
        parts = re.split(r"[/;,\s]+", value.strip())
        return [prefix + (p.lower() if lower else re.sub(r"-\d+$", "", p.upper())) for p in parts if p and p.upper() != "NAN"]

    return tokens(uniprot, "U:") + tokens(name, "N:", lower=True)


def target_groups(uniprot, name):
    """
    Grupa celu dla każdego wiersza: składowa połączona grafu białek. Jeden wpis bywa listą białek ("P10275/P10275",
    "P51531/P51532", nazwy "smarca2;smarca4"), więc samo pole nie nadaje się na klucz: ten sam cel wpadałby do kilku grup
    (np. "P10275" i "P10275/P10275") i trafiał jednocześnie do train i test. Tutaj każdy składnik UniProt i każda nazwa to
    wierzchołek; składniki z jednego wiersza łączymy, a wiersze z choć jednym wspólnym białkiem lądują w tej samej grupie.
    Zwraca listę etykiet (najmniejszy token składowej, np. "U:O60885") albo None dla wiersza bez żadnego celu.
    """
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]        # skracanie ścieżek
            x = parent[x]
        return x

    per_row = [target_tokens(u, n) for u, n in zip(uniprot, name)]
    for toks in per_row:
        for t in toks[1:]:                       # łączymy wszystkie wierzchołki z jednego wiersza
            ra, rb = find(toks[0]), find(t)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    return [find(toks[0]) if toks else None for toks in per_row]


# ----------------------------------------------------------------------
# Split
# ----------------------------------------------------------------------
def make_split(df, strategy, val_frac, test_frac, seed, test_groups=None, val_groups=None, max_group_fraction=0.25,
               search_trials=0, balance_cols=None):
    """
    random: losowo po wierszach. Pozostałe: grupy (kolumna key_*) trafiają w całości do jednego zbioru.
    test_groups / val_groups: jawne wartości grup (np. ["VHL"] dla strategii e3) - mają pierwszeństwo.
    Duże grupy idą do train, żeby jeden cel nie zdominował val/test: grupa może mieć co najwyżej max_group_fraction
    docelowego rozmiaru val/test (domyślnie 25%; None = limit równy całemu rozmiarowi val/test). Dzięki temu val i test
    składają się z wielu różnych celów, a nie z jednego-dwóch.
    search_trials > 0: zamiast jednego losowania sprawdza tyle układów grup i wybiera ten, w którym val i test mają skład
    kategorii (balance_cols) najbliższy całości (szczegóły: _search_assignment).
    """
    n = len(df)
    rng = random.Random(seed)                                    # to samo ziarno = ten sam split (powtarzalność)
    split = np.array(["train"] * n, dtype=object)
    val_target, test_target = int(round(n * val_frac)), int(round(n * test_frac))

    # losowy split po wierszach: najprostszy, ale ten sam linker/cel wpada do train i test (duży przeciek)
    if strategy == "random":
        idx = list(range(n))
        rng.shuffle(idx)
        split[idx[:test_target]] = "test"
        split[idx[test_target:test_target + val_target]] = "val"
        return split

    # split grupowy: wszystkie wiersze o tym samym kluczu (np. ten sam cel białkowy) trafiają do JEDNEGO zbioru, więc test
    # sprawdza uogólnianie na nowe linkery / cele / warheady, a nie zapamiętywanie
    keys = df[ALL_KEYS[strategy]].tolist()
    norm = lambda g: str(g).strip().lower()
    t_set = {norm(g) for g in (test_groups or [])}
    v_set = {norm(g) for g in (val_groups or [])}
    for i, k in enumerate(keys):
        if norm(k) in t_set:
            split[i] = "test"
        elif norm(k) in v_set:
            split[i] = "val"
    n_test, n_val = int((split == "test").sum()), int((split == "val").sum())
    if t_set:
        test_target = 0     # jawnie wskazane grupy zastępują losowanie
    if v_set:
        val_target = 0

    # pozostałe grupy losujemy do val i test, aż osiągną docelowy rozmiar; reszta zostaje w train
    groups = defaultdict(list)
    for i, k in enumerate(keys):
        if split[i] == "train":
            groups[k].append(i)
    biggest = max(val_target, test_target, 1)
    limit = biggest if max_group_fraction is None else max(1, int(float(max_group_fraction) * biggest))
    small = [k for k, v in groups.items() if len(v) <= limit]
    if search_trials and small and not t_set and not v_set:
        # wyszukiwanie najlepszego podziału grup (patrz _search_assignment); jawne grupy (test_groups/val_groups) go wyłączają
        to_test, to_val, info = _search_assignment(groups, small, df, balance_cols or [], val_target, test_target, rng, search_trials)
        for k in to_test:
            split[groups[k]] = "test"
        for k in to_val:
            split[groups[k]] = "val"
        print(f"Wyszukiwanie splitu: {search_trials} prób, najlepszy wynik {info['score']:.3f} "
              f"(TV klas val {info['tv_val']:.3f}, test {info['tv_test']:.3f}); grup: val {len(to_val)}, test {len(to_test)}")
        return split
    rng.shuffle(small)
    for k in small:
        rows = groups[k]
        if n_test < test_target:
            split[rows] = "test"
            n_test += len(rows)
        elif n_val < val_target:
            split[rows] = "val"
            n_val += len(rows)
    return split


def _search_assignment(groups, eligible, df, balance_cols, val_target, test_target, rng, trials):
    """
    Wybiera, które grupy trafią do val i test: losuje `trials` kolejności grup, każdą zachłannie układa (grupa wchodzi do
    zbioru, jeśli jego rozmiar nie przekroczy celu o więcej niż 8%) i zostawia układ z najmniejszym wynikiem. Wynik to suma:
      - odległości TV rozkładu kategorii (kolumny balance_cols, np. klasa celu, ligazy, typ linkera) val i test od całego zbioru,
      - względnego odchylenia rozmiaru val i test od celu,
      - 0,5 x udziału największej grupy w val i w test (żeby jeden cel nie dominował).
    Dzięki temu val i test mają podobny skład klas jak całość, a grupy nadal są rozdzielone (brak przecieku celu).
    """
    cols = [c for c in balance_cols if c in df.columns]
    if cols:      # macierz: dla każdej grupy liczba wierszy w każdej kategorii (kolejno dla wszystkich kolumn)
        dummies = [pd.get_dummies(df[c]).astype(np.int32) for c in cols]
        slices, start = [], 0
        for dm in dummies:
            slices.append(slice(start, start + dm.shape[1]))
            start += dm.shape[1]
        full = pd.concat(dummies, axis=1).to_numpy()
    else:
        full, slices = np.zeros((len(df), 0), dtype=np.int32), []
    total = full.sum(axis=0)
    keys = list(eligible)
    sizes = np.array([len(groups[k]) for k in keys])
    mat = np.array([full[groups[k]].sum(axis=0) for k in keys]) if cols else np.zeros((len(keys), 0))

    def tv(vec):
        out = 0.0
        for sl in slices:
            p, q = total[sl] / max(total[sl].sum(), 1), vec[sl] / max(vec[sl].sum(), 1)
            out += 0.5 * float(np.abs(p - q).sum())
        return out / max(len(slices), 1)

    best, np_rng = None, np.random.default_rng(rng.randrange(2 ** 31))
    for _ in range(trials):
        order = np_rng.permutation(len(keys))
        sel = {"test": [], "val": []}
        cnt = {"test": 0, "val": 0}
        vec = {"test": np.zeros(mat.shape[1]), "val": np.zeros(mat.shape[1])}
        target = {"test": test_target, "val": val_target}
        for i in order:
            for name in ("test", "val"):
                if cnt[name] < target[name] and cnt[name] + sizes[i] <= 1.08 * target[name]:
                    sel[name].append(i)
                    cnt[name] += sizes[i]
                    vec[name] += mat[i]
                    break
        if not sel["test"] or not sel["val"]:
            continue
        tv_t, tv_v = tv(vec["test"]), tv(vec["val"])
        size_pen = abs(cnt["test"] - test_target) / max(test_target, 1) + abs(cnt["val"] - val_target) / max(val_target, 1)
        dom = sum(max(sizes[sel[nm]]) / cnt[nm] for nm in ("test", "val"))
        score = tv_t + tv_v + size_pen + 0.5 * dom
        if best is None or score < best[0]:
            best = (score, [keys[i] for i in sel["test"]], [keys[i] for i in sel["val"]], tv_t, tv_v)
    if best is None:
        raise SystemExit("Nie udało się ułożyć splitu: za mało grup spełnia limit wielkości (zwiększ max_group_fraction).")
    return best[1], best[2], {"score": best[0], "tv_test": best[3], "tv_val": best[4]}


# ----------------------------------------------------------------------
# Wczytanie i czyszczenie baz
# ----------------------------------------------------------------------
def load_rows(files, min_l, max_l, seen=None):
    """Wiersze (słowniki) ze wszystkich baz, po filtrach i deduplikacji po PROTAC-u (bez stereo).
    seen: zbiór już znanych PROTAC-ów (klucze no_stereo); wiersze, które w nim są, uznajemy za duplikaty (używa tego add_patent_rows)."""
    rows = []
    by_key = {}      # klucz PROTAC-a -> przyjęty wiersz (żeby duplikat z innej bazy mógł uzupełnić brakujące DC50 / Dmax)
    seen = set() if seen is None else seen
    for path in files:
        print(f"\nPrzetwarzanie bazy: {path}")
        if not os.path.exists(path):
            print(" -> Plik nie istnieje. Pomijam.")
            continue
        df = pd.read_csv(path)                                   # baza po konwersji (convert_databases.py)
        missing = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing:
            print(f" -> Brakuje kolumn {missing}. Dostępne to: {list(df.columns)}")
            continue
        for c in OPTIONAL_COLS:
            if c not in df.columns:
                df[c] = np.nan
        df = df.dropna(subset=REQUIRED_COLS)
        stats = Counter(wczytano=len(df))

        # każdy wiersz przechodzi kolejno filtry; odrzucenia są liczone w stats i wypisywane po bazie
        for r in df.itertuples(index=False):
            P, W, E, L = (mol_or_none(getattr(r, c)) for c in ("protac_smiles", "warhead_smiles", "e3_smiles", "linker_smiles"))
            if any(m is None for m in (P, W, E, L)):
                stats["odrzucone: niepoprawny SMILES"] += 1
                continue
            if any(a.GetSymbol() not in ALLOWED_ATOMS for a in P.GetAtoms() if a.GetAtomicNum() != 0):
                stats["odrzucone: atom spoza zestawu organicznego"] += 1
                continue
            if (n_dummies(W), n_dummies(E), n_dummies(L)) != (1, 1, 2):
                stats["odrzucone: zła liczba punktów przyłączenia (*)"] += 1
                continue
            l_len = L.GetNumHeavyAtoms()  # bez '*', tak jak w pretrainingu
            if not min_l <= l_len <= max_l:
                stats[f"odrzucone: długość linkera poza {min_l}-{max_l}"] += 1
                continue
            key = no_stereo(P)  # deduplikacja po kanonicznym PROTAC-u (bez stereo)
            if key in seen:
                stats["odrzucone: duplikat"] += 1
                kept = by_key.get(key)
                if kept is not None:              # ten sam PROTAC w innej bazie: dopisz pomiary, których brakuje w przyjętym wierszu
                    if pd.isna(kept["dc50_nm"]) and not pd.isna(r.dc50_nm):
                        kept["dc50_nm"], kept["dc50_op"] = r.dc50_nm, r.dc50_op
                    if pd.isna(kept["dmax_pct"]) and not pd.isna(r.dmax_pct):
                        kept["dmax_pct"] = r.dmax_pct
                continue
            seen.add(key)

            # kanoniczne SMILES części + klucze do splitów (key_*): po nich grupujemy dane przy podziale
            w_smi, e_smi, l_smi = normalize(W), normalize(E), normalize(L)
            w_m, e_m = Chem.MolFromSmiles(w_smi), Chem.MolFromSmiles(e_smi)
            l_mol = Chem.MolFromSmiles(l_smi)
            tname = clean_text(r.target_name)
            e3_cls = e3_class(e_smi, label=r.e3_ligase)
            rows.append({
                "warhead": w_smi, "e3": e_smi, "target": l_smi, "protac_smiles": Chem.MolToSmiles(P),
                "linker_len": l_len, "linker_span": linker_span(l_smi), "linker_type": linker_type(l_smi), "e3_class": e3_cls,
                "target_name": tname, "target_uniprot": clean_text(r.target_uniprot, upper=True),
                "warhead_type": target_class(tname), "source": os.path.basename(path),
                "key_warhead": no_stereo(w_m), "key_linker": no_stereo(l_mol),
                "key_pair": no_stereo(w_m) + "|" + no_stereo(e_m),
                "key_warhead_scaffold": warhead_scaffold(w_m, no_stereo(w_m)),
                "key_e3": e3_cls, "patent": getattr(r, "patent", None),
                "dc50_nm": r.dc50_nm, "dc50_op": r.dc50_op, "dmax_pct": r.dmax_pct,
            })
            by_key[key] = rows[-1]
            stats["przyjęte"] += 1
        print(" -> " + ", ".join(f"{k}: {v}" for k, v in stats.items()))
    return rows


def merge_rare_categories(final, min_count):
    """Rzadkie kategorie tokenów -> neutralne (żeby nie uczyć się na pojedynczych przypadkach)."""
    print("\n--- Tokeny warunkujące: liczność kategorii ---")
    # ile przykładów ma każda kategoria; kategorie rzadsze niż min_count zastępujemy neutralnymi (model nie nauczy się ich z kilku przykładów)
    counts = {col: Counter(final[col].tolist()) for col in ("linker_type", "e3_class", "warhead_type")}
    print(f"typ linkera:   {dict(counts['linker_type'])}\nklasa E3:      {dict(counts['e3_class'])}\n"
          f"typ warheadu:  {dict(counts['warhead_type'])}  (z nazwy celu białkowego)")
    other = Counter(final.loc[final["warhead_type"] == "OTHER", "target_name"].dropna().tolist())
    if other:
        print("   najczęstsze cele w klasie OTHER (dopisz do TARGET_KEYWORDS w protac_format.py, jeśli pasują): "
              + ", ".join(f"{k} ({v})" for k, v in other.most_common(15)))
    # kolumna -> (wartości, które zawsze zostają, kategoria zastępcza)
    for col, keep, fallback in (("linker_type", (), "AUTO"), ("e3_class", ("OTHER",), "OTHER"),
                                ("warhead_type", ("OTHER", "ANY"), "OTHER")):
        rare = sorted(k for k, v in counts[col].items() if v < min_count and k not in keep)
        final.loc[final[col].isin(rare), col] = fallback
        if rare:
            print(f"rzadsze niż {min_count}: {col} {rare} -> {fallback}")


def add_patent_rows(final, pcfg, min_l, max_l, seed):
    """
    Dokłada patenty (DATASETS/unified/patents.csv, po convert_databases --only patents) WYŁĄCZNIE do train, PO ustaleniu splitu na bazach.
    Dzięki temu val i test są dokładnie takie same jak bez patentów, a patenty nie mogą ich zanieczyścić. Wiersz patentowy odpada, gdy:
      - nie ma celu dopasowanego do UniProt (require_target; to jest „pewność high": cel, warhead, E3 i linker rozpoznane),
      - jego cel należy do grupy celów obecnej w val/test (grupy liczone na sumie baz i patentów; patrz target_groups),
      - jego warhead jest podobny (Tanimoto >= max_sim_to_eval) do któregokolwiek warheadu z val/test (analogi testowych serii
        w patentach są często pod innym zapisem celu),
      - to duplikat PROTAC-a z baz albo ponad limit max_per_pair wierszy dla tej samej pary (warhead, E3) (patenty to długie serie SAR).
    Zwraca (final z dopisanymi wierszami, słownik statystyk).
    """
    path = abspath(pcfg.get("file", "DATASETS/unified/patents.csv"))
    if not os.path.exists(path):
        print(f"\n[patenty] brak pliku {path}: najpierw `python -m protac_link.data.convert_databases --only patents`. Pomijam.")
        return final, {}
    seen = {no_stereo(m) for m in (mol_or_none(s) for s in final["protac_smiles"]) if m is not None}
    rows = load_rows([path], min_l, max_l, seen=seen)
    if not rows:
        return final, {}
    p = pd.DataFrame(rows)
    stats = {"po filtrach SMILES, dlugosci i duplikatach": len(p)}

    if pcfg.get("require_target", True):
        p = p[p["target_uniprot"].notna()]
    stats["z celem dopasowanym do UniProt"] = len(p)

    # Wiersz patentowy odpada, jeśli ma choć jeden wierzchołek celu (UniProt lub nazwa) występujący w val/test. Grupy val/test to składowe
    # liczone na samych bazach, więc wystarczy sprawdzać bezpośrednio wspólne wierzchołki; łączenie przez inne patenty zablokowałoby zbyt
    # wiele (jeden patent z celem „A/B" zlałby grupy w jedną ogromną składową).
    ev = final[final["split"].isin(["val", "test"])]
    eval_tokens = {t for u, n in zip(ev["target_uniprot"], ev["target_name"]) for t in target_tokens(u, n)}
    p = p[[not (set(target_tokens(u, n)) & eval_tokens) for u, n in zip(p["target_uniprot"], p["target_name"])]]
    stats["cel spoza val/test (brak wspolnego bialka ani nazwy)"] = len(p)

    thr = float(pcfg.get("max_sim_to_eval", 0.7))
    if thr and len(p):
        eval_w = final.loc[final["split"].isin(["val", "test"]), "warhead"].tolist()
        sim = max_similarity(eval_w, p["warhead"].tolist())
        p = p[~(sim >= thr)]
    stats[f"warhead niepodobny do val/test (Tanimoto < {thr})"] = len(p)

    cap = int(pcfg.get("max_per_pair", 0) or 0)
    if cap and len(p):
        p = p.sample(frac=1.0, random_state=seed).groupby("key_pair", sort=False).head(cap)
        p = p.loc[sorted(p.index)]
    stats[f"po limicie {cap} wierszy na pare (warhead, E3)"] = len(p)

    p = p.copy()
    p["split"] = "train"
    p["key_target"] = "patent|" + p["key_warhead_scaffold"]
    for col, fallback in (("linker_type", "AUTO"), ("e3_class", "OTHER"), ("warhead_type", "OTHER")):    # kategorie rzadkie w bazach już zastąpiono
        p.loc[~p[col].isin(set(final[col])), col] = fallback
    print("\n--- Patenty (tylko train) ---")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print(f"  dopisano do train: {len(p)} wierszy (patentów: {p['patent'].nunique()}, celów: {p['target_uniprot'].nunique()})")
    return pd.concat([final, p], ignore_index=True), stats


def build_inputs(final, p_drop, seed, p_all=0.0, use_e3=False, use_tgt=False, use_pot=False, use_geom=(False, False, False), p_steer=0.0):
    """
    Wejścia modeli. Dropout tokenów tylko w train, trzy mechanizmy:
      p_all  - z tym prawdopodobieństwem WSZYSTKIE tokeny sterujące są neutralne naraz (wejście bez żadnej wskazówki, jak w trybie AUTO);
      p_steer - z tym prawdopodobieństwem tylko [L_n] [LINK_x] [SPAN_n] (i E3 / cel) są neutralne, a tokeny sterujące potencją i geometrią ([POTENCY_x], [DIST_n],
               [ANG_x], [SHAPE_x]) zostają z prawdziwymi wartościami. Bez tego trybu sama geometria przy neutralnej długości prawie nigdy nie występowała
               (szansa ok. p_drop^3), więc model uczył się czytać długość i rozpiętość, a geometrię ignorował (test sterowalności: nachylenie 0);
      p_drop - w pozostałych przykładach każdy token osobno z tym prawdopodobieństwem (wejścia z częścią wskazówek).
    Samo niezależne losowanie nie wystarczało: wejście całkiem bez wskazówek trafiało się w ok. p_drop^3 przykładów.
    use_e3 / use_tgt: czy w ogóle dawać tokeny [E3_x] / [TGT_x] (domyślnie nie; ablacja pokazała, że nic nie wnoszą).
    use_pot: czy dawać [POTENCY_x] z kolumny `potency` (kubełek DC50; UNK, gdy PROTAC nie ma pomiaru). Dropout zamienia go na [POTENCY_UNK].
    use_geom: (dist, ang, shape) czy dawać [DIST_n] / [ANG_x] / [SHAPE_x] z kolumn dist_class / ang_class / shape_class (geometria linkera);
    dropout zamienia je na [DIST_AUTO] / [ANG_AUTO] / [SHAPE_AUTO].
    """
    rng = np.random.default_rng(seed)
    inputs = []                      # wejścia modelu w kolejności wierszy tabeli
    for r in final.itertuples(index=False):
        link, length, span = r.linker_type, None, r.linker_span
        e3 = r.e3_class if use_e3 else None
        tgt = r.warhead_type if use_tgt else None
        pot = r.potency if use_pot else None
        geom = [r.dist_class if use_geom[0] else None, r.ang_class if use_geom[1] else None, r.shape_class if use_geom[2] else None]
        if r.split == "train":          # val i test zostają z pełnymi tokenami, żeby ocena była porównywalna
            u = rng.random()            # jedno losowanie na wiersz (jak dawniej), więc przy p_steer = 0 dane są identyczne
            if u < p_all:
                link, length, span = "AUTO", "AUTO", "AUTO"
                e3 = "ANY" if use_e3 else None
                tgt = "ANY" if use_tgt else None
                pot = "UNK" if use_pot else None
                geom = ["AUTO" if g is not None else None for g in geom]
            elif u < p_all + p_steer:   # tryb "same tokeny sterujące": długość / typ / rozpiętość neutralne, potencja i geometria prawdziwe
                link, length, span = "AUTO", "AUTO", "AUTO"
                e3 = "ANY" if use_e3 else None
                tgt = "ANY" if use_tgt else None
            else:
                if use_pot and rng.random() < p_drop:
                    pot = "UNK"
                for k in range(3):
                    if geom[k] is not None and rng.random() < p_drop:
                        geom[k] = "AUTO"
                if rng.random() < p_drop:
                    link = "AUTO"
                if use_e3 and rng.random() < p_drop:
                    e3 = "ANY"
                if use_tgt and rng.random() < p_drop:
                    tgt = "ANY"
                if rng.random() < p_drop:
                    length = "AUTO"
                if rng.random() < p_drop:
                    span = "AUTO"
        inputs.append(build_input(r.linker_len, r.warhead, r.e3, link, e3, length, tgt, span, pot, *geom))
    return inputs


def print_report(final, strategy, val_frac, test_frac, seed, has_target):
    # raport: rozmiary splitów i przecieki (jaka część val/test ma ten sam linker, warhead, cel... co train)
    kind = "biologiczny" if strategy in BIOLOGICAL else ("losowy" if strategy == "random" else "chemiczny")
    print("\n" + "=" * 60)
    print(f"Zakończono. Unikalnych PROTAC-ów: {len(final)}")
    print(f"Split {kind}, strategia '{strategy}' (val {val_frac}, test {test_frac}, seed {seed})")
    tr = final[final["split"] == "train"]
    leak_keys = [("pair", "key_pair"), ("linker", "key_linker"), ("warhead", "key_warhead"),
                 ("rusztowanie warheadu", "key_warhead_scaffold"), ("E3", "key_e3")]
    if has_target:
        leak_keys.insert(0, ("cel białkowy", "key_target"))
    for name in ("train", "val", "test"):
        part = final[final["split"] == name]
        print(f"  {name:5s}: {len(part):6d} wierszy ({len(part) / len(final):.0%})")
        if name != "train" and len(part):   # raport przecieków: jaka część val/test jest już w train
            print("         już w train -> " + " | ".join(f"{lbl}: {part[col].isin(tr[col].tolist()).mean():.0%}"
                                                          for lbl, col in leak_keys))
    # przeciek po PODOBIEŃSTWIE: identyczne napisy nie wystarczą, bo analogi warheadu z tej samej serii też podpowiadają odpowiedź
    print("\nPrzeciek po podobieństwie warheadów (Tanimoto, Morgan r=2) i linkery spoza train:")
    cols = ["input", "target"] + (["target_uniprot"] if "target_uniprot" in final else [])
    for name in ("val", "test"):
        part = final[final["split"] == name]
        if len(part) and len(tr):
            print("  " + "\n  ".join(leakage_lines(leakage_stats(tr[cols], part[cols]), name)))
    print(f"Długość linkera: min {final['linker_len'].min()}, mediana {int(final['linker_len'].median())}, "
          f"max {final['linker_len'].max()}")


# ----------------------------------------------------------------------
def main():
    d = load_config()["data"]        # sekcja data z config.yaml: bazy, filtry, strategia splitu, dropout tokenów
    out_file = abspath(d["output_file"])
    sp = d.get("finetune_split", {})
    strategy = sp.get("strategy", "pair")
    val_frac, test_frac = float(sp.get("val_fraction", 0.1)), float(sp.get("test_fraction", 0.1))
    seed = int(sp.get("seed", 42))
    if strategy not in ALL_STRATEGIES:
        raise ValueError(f"finetune_split.strategy musi być jednym z: {ALL_STRATEGIES}")

    cond = d.get("finetune_conditioning", {})
    p_drop = float(d.get("token_dropout", 0.1))     # dropout pojedynczego tokenu sterującego
    p_all = float(d.get("token_dropout_all", 0.25))  # dropout WSZYSTKICH tokenów naraz (wejście bez wskazówek)
    p_steer = float(d.get("steering_only_fraction", 0.0))   # ułamek wierszy z neutralną długością / typem / rozpiętością, ale z potencją i geometrią

    # 1) wczytanie, filtry i deduplikacja baz  2) klucze splitu  3) rzadkie kategorie  4) split  5) tokeny wejścia  6) zapis
    rows = load_rows([abspath(p) for p in d["datasets"]], d.get("min_linker_atoms", 4), d.get("max_linker_atoms", 30))
    if not rows:
        raise SystemExit("Brak poprawnych wierszy - uruchom najpierw convert_databases.py.")
    final = pd.DataFrame(rows)

    # Klucz biologiczny: składowa połączona białek (UniProt, a bez niego nazwa celu; patrz target_groups). Łączy zapisy typu
    # "P10275" i "P10275/P10275", żeby ten sam cel nie trafił jednocześnie do train i test.
    # Brak celu -> grupa zastępcza po rusztowaniu warheadu (proxy chemiczny).
    target_key = pd.Series(target_groups(final["target_uniprot"], final["target_name"]), index=final.index)
    has_target = target_key.notna()
    if strategy == "target":
        if not has_target.any():
            raise SystemExit("Strategia 'target' wymaga nazw celów (kolumna target_name / target_uniprot) w bazach.")
        print(f"\nCel białkowy znany dla {has_target.mean():.0%} wierszy; reszta grupowana po rusztowaniu warheadu.")
    final["key_target"] = np.where(has_target, target_key.fillna(""), "brak_celu|" + final["key_warhead_scaffold"])

    merge_rare_categories(final, int(cond.get("min_token_count", 30)))
    final["split"] = make_split(final, strategy, val_frac, test_frac, seed, sp.get("test_groups"), sp.get("val_groups"),
                                 sp.get("max_group_fraction", 0.25), int(sp.get("search_trials", 0)),
                                 sp.get("balance_columns", ["warhead_type", "e3_class", "linker_type"]))
    for name, frac, explicit in (("val", val_frac, sp.get("val_groups")), ("test", test_frac, sp.get("test_groups"))):
        want, got = frac * len(final), int((final["split"] == name).sum())
        if strategy != "random" and not explicit and want > 0 and got < 0.5 * want:
            print(f"\n!!! UWAGA: zbiór {name} ma tylko {got} wierszy (cel ok. {want:.0f}). Grupy dla strategii '{strategy}' "
                  f"są za duże lub za nieliczne. Zmniejsz val/test_fraction, wybierz inną strategię albo wskaż grupy "
                  f"jawnie (finetune_split.{name}_groups).")
    pcfg = d.get("patents", {})
    if pcfg.get("enabled", False):      # patenty tylko do train, po ustaleniu splitu (val i test zostają takie same jak bez patentów)
        final, _ = add_patent_rows(final, pcfg, d.get("min_linker_atoms", 4), d.get("max_linker_atoms", 30), seed)
    final["potency"] = [potency_class(v, o) for v, o in zip(final["dc50_nm"], final["dc50_op"])]      # kubełek DC50 (UNK = brak pomiaru)
    print(f"\nPotencja (DC50): {final['potency'].value_counts().to_dict()}")
    # Geometria 3D linkera (konformery samego linkera; plik podręczny, liczone tylko brakujące linkery). Kolumny są ZAWSZE w plikach; tokeny w wejściu
    # tylko po włączeniu use_dist_token / use_angle_token / use_shape_token, a ablacja (warianty plus_*) potrafi je dodać do dowolnych danych.
    gcfg = d.get("linker_geometry", {})
    procs = int(d.get("num_proc") or max(1, (os.cpu_count() or 2) - 2))
    geom = get_geometry(final["target"].tolist(), abspath(gcfg.get("cache", "DATASETS/linker_geometry.csv")), procs)
    for c in GEOMETRY_COLS:
        final[c] = final["target"].map(geom[c])
    final["dist_class"] = [dist_class(v) for v in final["dist_med"]]
    final["ang_class"] = [ang_class(v) for v in final["ang_med"]]
    final["shape_class"] = [shape_class(a, b) for a, b in zip(final["npr1"], final["npr2"])]
    print(f"Geometria linkera: odległość {final['dist_class'].value_counts().head(8).to_dict()}, kąt {final['ang_class'].value_counts().to_dict()}, "
          f"kształt {final['shape_class'].value_counts().to_dict()}")
    use_geom = (bool(cond.get("use_dist_token", False)), bool(cond.get("use_angle_token", False)), bool(cond.get("use_shape_token", False)))
    final["input"] = build_inputs(final, p_drop, seed, p_all, bool(cond.get("use_e3_token", False)),
                                 bool(cond.get("use_target_token", False)),
                                 bool(cond.get("use_potency_token", False)), use_geom, p_steer)   # składamy wejście modelu (tokeny + warhead <SEP> E3)

    # --- zapis ---
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    base, ext = os.path.splitext(out_file)
    final[OUTPUT_COLS].to_csv(out_file, index=False)
    for name in ("train", "val", "test"):
        final[final["split"] == name][OUTPUT_COLS].to_csv(f"{base}_{name}{ext}", index=False)
    with open(f"{base}_split.txt", "w", encoding="utf-8") as f:   # finetune.py / ablation.py czytają stąd, jaki to split
        f.write(strategy)

    print_report(final, strategy, val_frac, test_frac, seed, bool(has_target.any()))
    print(f"Pliki: {out_file} oraz {base}_train{ext}, {base}_val{ext}, {base}_test{ext}")


if __name__ == "__main__":
    main()
