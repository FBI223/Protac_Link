"""
Konwersja baz PROTAC (xlsx / csv / txt / parquet) do jednego formatu, który czyta prepare_finetune_data.py:
    protac_smiles, warhead_smiles, e3_smiles, linker_smiles (z '*'), target_name, target_uniprot, e3_ligase, source

Bazy zawierają głównie SMILES całego PROTAC-a, więc warhead / E3 / linker odtwarzamy przez rozkład
(decompose.py; biblioteki linkerów i ligandów z PROTAC-DB).

Uruchomienie (z korzenia projektu; wymaga Linuxa/WSL - limit czasu używa SIGALRM):
    python -m protac_link.data.convert_databases              (cały zbiór)
    python -m protac_link.data.convert_databases --limit 300  (test na 300 PROTAC-ach z każdej bazy)
Wynik: DATASETS/unified/<baza>.csv + raport pokrycia.
"""
import argparse
import os
import re
import signal
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd
from rdkit import Chem
from tqdm import tqdm

from protac_link.common.chem import largest_fragment, mol_or_none
from protac_link.common.config import abspath, load_config
from protac_link.data.decompose import Decomposer

TIME_LIMIT_S = 30   # jedna bardzo duża cząsteczka nie może blokować procesu (i końca całej konwersji)
_DECOMPOSER = None  # jeden Decomposer na proces roboczy (biblioteki wczytujemy raz, nie dla każdego PROTAC-a)


class _Timeout(Exception):
    """Zgłaszany przez alarm, gdy rozkład jednej cząsteczki trwa dłużej niż TIME_LIMIT_S."""


def _on_alarm(signum, frame):
    """Obsługa SIGALRM: przerywa trwające obliczenia wyjątkiem (Linux/WSL; na Windowsie SIGALRM nie istnieje)."""
    raise _Timeout()


def _init(paths):
    """Inicjalizacja procesu roboczego Poola: ładuje biblioteki do Decomposera i podpina obsługę alarmu."""
    global _DECOMPOSER
    _DECOMPOSER = Decomposer(*paths)
    signal.signal(signal.SIGALRM, _on_alarm)


def _work(smiles):
    """Zwraca (smiles, wynik, powód). Wynik nie zależy od kolejności, więc można użyć imap_unordered."""
    signal.alarm(TIME_LIMIT_S)          # od teraz każda cząsteczka ma limit czasu
    try:
        # Szybki test przed ciężkim cięciem: PROTAC bez ligandu E3 i tak się nie rozłoży
        if not _DECOMPOSER.is_e3_in_protac(smiles):
            return smiles, None, "brak ligandu E3 w cząsteczce"
        out, why = _DECOMPOSER.decompose(smiles)
        return smiles, out, why
    except _Timeout:
        return smiles, None, f"przekroczono limit czasu {TIME_LIMIT_S} s"
    except Exception as e:  # pojedynczy zły rekord nie może przerwać całości
        return smiles, None, f"błąd: {type(e).__name__}"
    finally:
        signal.alarm(0)                 # wyłączamy alarm, żeby nie zadziałał na następnej cząsteczce


# ----------------------------------------------------------------------
# Wczytanie baz
# ----------------------------------------------------------------------
def _main_fragment(smiles):
    """SMILES bez soli i rozpuszczalników (największy fragment); gdy się nie da sparsować, zostaje bez zmian."""
    mol = mol_or_none(smiles)
    return Chem.MolToSmiles(largest_fragment(mol)) if mol is not None else smiles


def _uni_list(x):
    """Lista UniProt z pola (może być 'Q9H8M2, Q9NPI1' albo 'P10275-3'); izoformy obcinamy."""
    if not isinstance(x, str):
        return []
    ids = [t.split("-")[0].upper() for t in re.split(r"[;,\s]+", x.strip()) if t and t not in (".", "nan")]
    return list(dict.fromkeys(ids))


def _activity(dc50, dmax):
    """Surowe kolumny DC50 i Dmax bazy -> kolumny dc50_nm, dc50_op, dmax_pct (liczbowe; parse_dc50 / parse_dmax)."""
    parsed = [parse_dc50(x) for x in dc50]
    return {"dc50_nm": pd.Series([p[0] for p in parsed], index=dc50.index),
            "dc50_op": pd.Series([p[1] for p in parsed], index=dc50.index),
            "dmax_pct": pd.Series([parse_dmax(x) for x in dmax], index=dmax.index)}


def load_sources(root):
    """Każda baza -> DataFrame: protac_smiles, target_name, target_uniprot, e3_ligase. Brakujące nazwy celów bierzemy z UniProt."""
    # nazwa kolumn w każdej bazie: (SMILES, nazwa celu, UniProt celu, ligaza); None = baza nie ma tej kolumny
    readers = {
        "protac_db": (os.path.join(root, "PROTAC_DB", "protac.xlsx"), pd.read_excel,
                      ("Smiles", "Target", "Uniprot", "E3 ligase")),
        "tack": (os.path.join(root, "TACK", "data", "train-00000-of-00001.parquet"), pd.read_parquet,
                 ("SMILES", "POI_Name", "POI_UniProt", "Ligase_Name")),
        "tpddb": (os.path.join(root, "TPDDB", "PROTAC_main_table.txt"),
                  lambda p: pd.read_csv(p, sep="\t", low_memory=False),
                  ("SMILES", "Target Symbol", "Target ID", "Ligase")),
        "protacpedia": (os.path.join(root, "PROTACPEDIA", "protacdb_20220210.csv"), pd.read_csv,
                        ("PROTAC SMILES", None, "Target", "E3 Ligase")),     # 'Target' to tu UniProt
        # patenty: tylko SMILES, nazwa celu (symbol genu / rodzina) i numer patentu; UniProt dopasowujemy z nazw celów z pozostałych baz
        "patents": (os.path.join(root, "PROTAC_PATENTDB", "PROTAC_Patent_Compounds.xlsx"),
                    lambda p: pd.read_excel(p, usecols=["SMILES", "Target", "Patent Number"]),
                    ("SMILES", "Target", None, None)),
    }
    raw, extra = {}, {}                          # baza -> (SMILES, nazwa, UniProt, ligaza); brakujące bazy pomijamy
    for key, (path, read, cols) in readers.items():
        if os.path.exists(path):
            d = read(path)
            raw[key] = tuple(d[c] if c else None for c in cols)
            if key == "patents":
                extra[key] = {"patent": d["Patent Number"]}
            elif key == "protac_db":
                extra[key] = _activity(d["DC50 (nM)"], d["Dmax (%)"])
            elif key == "protacpedia":                       # wartości z jednostką ('53 nM', '4.5 uM'), Dmax jak '~ 100 %'
                extra[key] = _activity(d["Dc50"], d["Dmax"])
            elif key == "tack":                              # jeden wiersz = jeden pomiar (Value_Type DC50 albo Dmax); operator osobno
                is_dc, is_dm = d["Value_Type"].eq("DC50"), d["Value_Type"].eq("Dmax")
                op = d["Value_Operator"].fillna("").astype(str)
                dc_raw = (op + d["Value"].astype(str)).where(is_dc)
                dm_raw = d["Value"].where(is_dm)
                extra[key] = _activity(dc_raw, dm_raw)

    names = {}                                   # słownik UniProt -> nazwa (pierwszeństwo: PROTAC-DB, TACK, TPDDB)
    for key in ("protac_db", "tack", "tpddb"):
        if key in raw:
            _, nm, uni, _ = raw[key]
            for n, u in zip(nm, uni):
                u = next(iter(_uni_list(u)), None)
                if u and isinstance(n, str) and u not in names:
                    names[u] = n

    # słownik odwrotny nazwa -> UniProt (nazwy z baz z UniProt; klucz bez znaków specjalnych, np. "BCL-2" i "bcl2" to to samo)
    name2uni = {}
    for key in ("protac_db", "tack", "tpddb"):
        if key in raw:
            _, nm, uni, _ = raw[key]
            for n, u in zip(nm, uni):
                u = next(iter(_uni_list(u)), None)
                for token in _name_tokens(n):
                    if u and token not in name2uni:
                        name2uni[token] = u

    out = {}
    for key, (smi, nm, uni, e3) in raw.items():
        if uni is not None:
            ids = uni.map(_uni_list)             # lista identyfikatorów UniProt dla każdego wiersza
        else:                                    # baza bez UniProt (patenty): dopasowanie z nazw celów; brak dopasowania = pusta lista
            ids = nm.map(lambda n: list(dict.fromkeys(name2uni[t] for t in _name_tokens(n) if t in name2uni)))
        # Gdy baza nie podaje nazwy celu (PROTACpedia), składamy ją ze słownika UniProt -> nazwa (albo zostaje sam UniProt)
        name = nm if nm is not None else ids.map(lambda l: "; ".join(names.get(u, u) for u in l) if l else None)
        # target_uniprot: pierwszy UniProt (reszta w target_name). Dla patentów wpisujemy WSZYSTKIE dopasowane ("P1/P2"):
        # prepare_finetune_data łączy je w jedną grupę celu, więc cel wieloraki nie trafia do kilku zbiorów naraz
        uni_col = ids.map(lambda l: ("/".join(l) if key == "patents" else l[0]) if l else None)
        df = pd.DataFrame({"protac_smiles": smi, "target_name": name, "target_uniprot": uni_col, "e3_ligase": e3})
        for col, series in extra.get(key, {}).items():
            df[col] = series
        out[key] = df
    return out


_UNIT_NM = {"pm": 1e-3, "nm": 1.0, "um": 1e3, "µm": 1e3, "μm": 1e3, "mm": 1e6}      # jednostka stężenia -> nM
_NUM_RE = re.compile(r"([<>~]?)\s*(\d+(?:\.\d+)?)\s*([pnuµμm]M)?", re.I)


def _geomean(vals):
    """Średnia geometryczna zaokrąglona do 6 cyfr znaczących (bez szumu zmiennoprzecinkowego typu 559.9999999)."""
    return float(f"{float(np.exp(np.mean(np.log(vals)))):.6g}")


def parse_dc50(value, default_unit="nM"):
    """
    Pole DC50 z bazy -> (wartość w nM, operator): operator '=' (pomiar; także '~'), '>' albo '<' (wartość graniczna, np. '>1000' = nieaktywny).
    Obsługuje zapisy typu '560', '<=10', '> 1000', '53 nM', '4.5 uM', '2/8' (kilka linii komórkowych). Wiele wartości dajemy średnią
    geometryczną, o ile wszystkie są tego samego rodzaju (pomiary albo ten sam operator). Zakresy ('5-10', '>1 and <5'), 'N.D.' i
    mieszanki pomiarów z wartościami granicznymi -> (NaN, None), bo są niejednoznaczne.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan, None
    s = str(value).strip().replace("＞", ">").replace("＜", "<").replace("≥", ">").replace("≤", "<").replace(">=", ">").replace("<=", "<")
    if not s or "and" in s.lower() or re.search(r"\d\s*-\s*\d", s):
        return np.nan, None
    found = _NUM_RE.findall(s)
    if not found:
        return np.nan, None
    ops = {("=" if o in ("", "~") else o) for o, _, _ in found}
    if len(ops) != 1:
        return np.nan, None
    vals = []
    for _, num, unit in found:
        v = float(num) * _UNIT_NM.get((unit or default_unit).lower(), 1.0)
        if v <= 0:
            return np.nan, None
        vals.append(v)
    return _geomean(vals), ops.pop()


def parse_dmax(value):
    """Dmax (%) z pola bazy ('80', '~ 100 %', '95/90'): średnia liczb, ograniczona do 0-100; brak liczby ('N.D.') -> NaN."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", str(value))]
    return float(min(max(np.mean(nums), 0.0), 100.0)) if nums else np.nan


def aggregate_activity(df, keys=("protac_smiles", "target_uniprot")):
    """
    Ten sam PROTAC + cel może mieć kilka pomiarów (różne linie komórkowe, publikacje): zwracamy po jednym wierszu na klucz z kolumnami
    dc50_nm (średnia geometryczna pomiarów '='; gdy ich nie ma, pierwsza wartość graniczna), dc50_op i dmax_pct (średnia).
    """
    acc = {}
    for k, nm, op, dm in zip(zip(*(df[c].fillna("") for c in keys)), df["dc50_nm"], df["dc50_op"], df["dmax_pct"]):   # brak celu = ""
        a = acc.setdefault(k, {"exact": [], "cens": [], "dmax": []})
        if not np.isnan(nm):
            (a["exact"] if op == "=" else a["cens"]).append((nm, op))
        if not np.isnan(dm):
            a["dmax"].append(dm)
    rows = []
    for k, a in acc.items():
        if a["exact"]:
            dc, op = _geomean([v for v, _ in a["exact"]]), "="
        elif a["cens"]:
            dc, op = a["cens"][0]
        else:
            dc, op = np.nan, None
        rows.append((*k, dc, op, float(np.mean(a["dmax"])) if a["dmax"] else np.nan))
    return pd.DataFrame(rows, columns=[*keys, "dc50_nm", "dc50_op", "dmax_pct"])


def _name_tokens(name):
    """Nazwa celu -> znormalizowane człony (małe litery, bez znaków specjalnych): "SMARCA2/SMARCA4" -> ["smarca2", "smarca4"]."""
    if not isinstance(name, str):
        return []
    parts = re.split(r"[/;,]+", name)
    return [t for t in (re.sub(r"[^a-z0-9]", "", p.lower()) for p in parts) if t]


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="test: tylko tyle PROTAC-ów z każdej bazy")
    ap.add_argument("--procs", type=int, default=0, help="liczba procesów (domyślnie data.num_proc z config.yaml)")
    ap.add_argument("--only", nargs="+", help="tylko te bazy (np. --only patents); pozostałe pliki w unified/ zostają bez zmian")
    a = ap.parse_args()

    cfg = load_config()["data"]
    root = abspath(cfg.get("databases_root", "DATASETS"))
    out_dir = os.path.join(root, "unified")
    os.makedirs(out_dir, exist_ok=True)
    # Biblioteki PROTAC-DB potrzebne do rozkładu: linkery, ligandy E3, warheady
    lib = tuple(os.path.join(root, "PROTAC_DB", f) for f in ("linker.xlsx", "e3_ligand.xlsx", "warhead.xlsx"))
    procs = a.procs or cfg.get("num_proc") or max(1, (os.cpu_count() or 2) - 2)

    sources = load_sources(root)
    if a.only:
        sources = {k: v for k, v in sources.items() if k in a.only}
    if not sources:
        raise SystemExit(f"Nie znaleziono baz w {root} (wybrane: {a.only or 'wszystkie'}).")
    # Każdy proces roboczy ładuje biblioteki raz (_init); potem dostaje pojedyncze SMILES-y do rozkładu (_work)
    with Pool(procs, initializer=_init, initargs=(lib,)) as pool:
        for name, df in sources.items():
            # Czyszczenie: usuwamy puste i zduplikowane wiersze (ten sam PROTAC + ten sam cel)
            df = df.dropna(subset=["protac_smiles"]).copy()
            df["protac_smiles"] = df["protac_smiles"].astype(str).str.strip()
            if name == "patents":      # patenty podają sole i rozpuszczalniki (np. ".O=C(O)C(F)(F)F"): zostaje największy fragment, żeby duplikaty były wykrywalne
                df["protac_smiles"] = df["protac_smiles"].map(_main_fragment)
            if "dc50_nm" in df.columns:    # kilka pomiarów tego samego PROTAC-a i celu -> jedna wartość (przed usunięciem duplikatów)
                act = aggregate_activity(df)
                df = df.drop(columns=["dc50_nm", "dc50_op", "dmax_pct"]).drop_duplicates(["protac_smiles", "target_uniprot"])
                df = df.assign(_u=df["target_uniprot"].fillna("")).merge(
                    act.rename(columns={"target_uniprot": "_u"}), on=["protac_smiles", "_u"], how="left").drop(columns="_u")
            df = df.drop_duplicates(["protac_smiles", "target_uniprot"]).reset_index(drop=True)
            if a.limit:
                df = df.sample(min(a.limit, len(df)), random_state=0).reset_index(drop=True)
            uniq = df["protac_smiles"].drop_duplicates().tolist()      # rozkładamy każdy unikalny PROTAC tylko raz
            print(f"\n[{name}] {len(df)} wierszy, {len(uniq)} unikalnych PROTAC-ów, rozkład na {procs} procesów...", flush=True)
            res = dict((smi, (out, why)) for smi, out, why in
                       tqdm(pool.imap_unordered(_work, uniq, chunksize=2), total=len(uniq), desc=name, unit="PROTAC"))

            # Składamy wiersze wyniku (po jednym na wiersz bazy, bo ten sam PROTAC może mieć kilka celów) i liczymy powody odrzuceń
            rows, why_count = [], Counter()
            for r in df.itertuples(index=False):
                out, reason = res[r.protac_smiles]
                why_count[reason] += 1
                if out is not None:
                    row = {"protac_smiles": r.protac_smiles, "warhead_smiles": out[0], "e3_smiles": out[1],
                           "linker_smiles": out[2], "target_name": r.target_name,
                           "target_uniprot": r.target_uniprot, "e3_ligase": r.e3_ligase, "source": name}
                    if "patent" in df.columns:
                        row["patent"] = r.patent
                    if "dc50_nm" in df.columns:
                        row.update(dc50_nm=r.dc50_nm, dc50_op=r.dc50_op, dmax_pct=r.dmax_pct)
                    rows.append(row)
            pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
            ok = why_count.get("ok", 0)
            print(f"[{name}] rozłożono {ok}/{len(df)} ({ok / max(len(df), 1):.0%}) -> {out_dir}/{name}.csv")
            if rows and "dc50_nm" in rows[0]:
                out_df = pd.DataFrame(rows)
                n_dc, n_ex = int(out_df["dc50_nm"].notna().sum()), int((out_df["dc50_op"] == "=").sum())
                print(f"[{name}] z DC50: {n_dc} wierszy ({n_dc / len(out_df):.0%}), w tym pomiary dokładne: {n_ex}; z Dmax: {int(out_df['dmax_pct'].notna().sum())}")
            for k, v in why_count.most_common():
                if k != "ok":
                    print(f"      odrzucone: {k}: {v}")


if __name__ == "__main__":
    main()
