"""
Uczciwa ewaluacja: elementy, których brakowało w ablacji (analysis/ablation.py korzysta z nich, prepare_finetune_data.py z leakage_stats).

Problem, który to naprawia: wynik "z podpowiedziami" ([L_n] [LINK_x] [SPAN_n] ze ZŁOTEGO linkera) mierzy odtwarzanie linkera o znanych
wymiarach, a nie generowanie. Dlatego raportujemy trzy tryby, od najuczciwszego:
  AUTO    wszystkie tokeny neutralne (model nie wie nic o linkerze)                          <- GŁÓWNY wynik
  PRED    podpowiedzi PRZEWIDZIANE z warheadu i E3 klasyfikatorem uczonym tylko na train     <- realistyczne użycie
  ORACLE  podpowiedzi ze złotego linkera (górna granica, nie wynik generatora)               <- tylko dodatek
oraz punkty odniesienia bez podpowiedzi (NeighbourBaseline, najczęstszy linker) i miary:
  exact na linkerach NOWYCH (spoza train): jedyna miara, czy model coś generuje, a nie wybiera z biblioteki,
  przeciek test -> train liczony też po PODOBIEŃSTWIE warheadów (Tanimoto), nie tylko po identycznych napisach.
"""
from collections import Counter

import numpy as np
import pandas as pd
from rdkit import DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from protac_link.common.chem import canon, mol_or_none
from protac_link.common.protac_format import SPAN_MAX, split_input      # bez torcha: moduł używa też prepare_finetune_data.py

RDLogger.DisableLog("rdApp.*")
SIM_THRESHOLDS = (0.5, 0.7)          # progi podobieństwa warheadów do raportu przecieku (0,7 = praktycznie ta sama seria)
_GENS = {}


# ----------------------------------------------------------------------
# Odciski palca i podobieństwo
# ----------------------------------------------------------------------
def fingerprint(smiles, bits=2048):
    """Odcisk Morgana (r=2) albo None, gdy SMILES jest niepoprawny. Kotwice '*' zostają (jak w reszcie projektu)."""
    mol = mol_or_none(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    mol.UpdatePropertyCache(strict=False)
    gen = _GENS.setdefault(bits, rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=bits))
    return gen.GetFingerprint(mol)


def pairs_from_inputs(inputs):
    """Wejścia modelu -> (lista warheadów, lista ligandów E3)."""
    parsed = [split_input(i) for i in inputs]
    return [p[1] for p in parsed], [p[2] for p in parsed]


def max_similarity(train_smiles, test_smiles, bits=2048):
    """Dla każdego elementu test_smiles: największe podobieństwo Tanimoto do któregokolwiek z train_smiles (NaN = niepoprawny SMILES)."""
    tr_unique = [s for s in dict.fromkeys(train_smiles) if s]
    tr_fps = [f for f in (fingerprint(s, bits) for s in tr_unique) if f is not None]
    cache = {}
    out = []
    for s in test_smiles:
        if s not in cache:
            f = fingerprint(s, bits)
            cache[s] = float("nan") if f is None or not tr_fps else max(DataStructs.BulkTanimotoSimilarity(f, tr_fps))
        out.append(cache[s])
    return np.array(out, dtype=float)


def leakage_stats(train_df, test_df):
    """
    Przeciek test -> train. Ramki z kolumnami `input` i `target` (opcjonalnie `target_uniprot`).
    Zwraca słownik: odsetki testu z identycznym warheadem / E3 / parą / linkerem / celem w train oraz
    z warheadem PODOBNYM (max Tanimoto >= próg) i medianę max podobieństwa.
    """
    tr_w, tr_e = pairs_from_inputs(train_df["input"])
    te_w, te_e = pairs_from_inputs(test_df["input"])
    tr_pairs, tr_wset, tr_eset = set(zip(tr_w, tr_e)), set(tr_w), set(tr_e)
    tr_linkers = {canon(t) for t in train_df["target"]} - {None}
    te_linkers = [canon(t) for t in test_df["target"]]
    out = {"n_test": len(test_df),
           "warhead_identyczny": float(np.mean([w in tr_wset for w in te_w])),
           "e3_identyczny": float(np.mean([e in tr_eset for e in te_e])),
           "para_identyczna": float(np.mean([p in tr_pairs for p in zip(te_w, te_e)])),
           "linker_w_train": float(np.mean([c in tr_linkers for c in te_linkers if c is not None] or [0.0]))}
    out["linker_nowy"] = 1.0 - out["linker_w_train"]
    if "target_uniprot" in test_df and "target_uniprot" in train_df:
        tr_t = set(train_df["target_uniprot"].dropna())
        known = test_df["target_uniprot"].notna()
        out["cel_w_train"] = float(test_df.loc[known, "target_uniprot"].isin(tr_t).mean()) if known.any() else float("nan")
    sim = max_similarity(tr_w, te_w)
    out["warhead_max_sim_mediana"] = float(np.nanmedian(sim))
    for thr in SIM_THRESHOLDS:
        out[f"warhead_podobny_{thr}"] = float(np.nanmean(sim >= thr))
    return out


def leakage_lines(stats, name="test"):
    """Wiersze markdown/tekstu z wyniku leakage_stats (do raportów)."""
    s = stats
    parts = [f"identyczny warhead {s['warhead_identyczny']:.0%}", f"identyczna para warhead+E3 {s['para_identyczna']:.0%}",
             f"E3 {s['e3_identyczny']:.0%}"]
    if "cel_w_train" in s:
        parts.append(f"cel białkowy {s['cel_w_train']:.0%}")
    sim = " | ".join(f"podobny warhead (Tanimoto >= {t}) {s[f'warhead_podobny_{t}']:.0%}" for t in SIM_THRESHOLDS)
    return [f"{name} (n={s['n_test']}): już w train -> " + " | ".join(parts),
            f"   podobieństwo warheadów: {sim} | mediana max podobieństwa {s['warhead_max_sim_mediana']:.2f}",
            f"   linker z {name} jest w train: {s['linker_w_train']:.0%}; NOWY (spoza train): {s['linker_nowy']:.0%}"]


# ----------------------------------------------------------------------
# Punkty odniesienia bez podpowiedzi
# ----------------------------------------------------------------------
class NeighbourBaseline:
    """
    Bez uczenia i BEZ podpowiedzi: dla pary (warhead, E3) bierze linkery z najbardziej podobnych par z train
    (podobieństwo = średnia Tanimoto warheadu i E3). To baseline, który model generujący musi pobić, żeby coś wnosić.
    """

    def __init__(self, train_inputs, train_targets):
        w, e = pairs_from_inputs(train_inputs)
        self.link = [canon(t) for t in train_targets]
        keep = [i for i, c in enumerate(self.link) if c is not None]
        self.link = [self.link[i] for i in keep]
        w, e = [w[i] for i in keep], [e[i] for i in keep]
        self.w_u, self.w_id = self._index(w)
        self.e_u, self.e_id = self._index(e)
        self.w_fp = [fingerprint(s) for s in self.w_u]
        self.e_fp = [fingerprint(s) for s in self.e_u]
        self.freq = [c for c, _ in Counter(self.link).most_common()]
        self._cache = {}

    @staticmethod
    def _index(items):
        uniq = list(dict.fromkeys(items))
        pos = {s: i for i, s in enumerate(uniq)}
        return uniq, np.array([pos[s] for s in items])

    @staticmethod
    def _sims(smiles, fps):
        f = fingerprint(smiles)
        if f is None:
            return np.zeros(len(fps))
        valid = [(i, g) for i, g in enumerate(fps) if g is not None]
        out = np.zeros(len(fps))
        out[[i for i, _ in valid]] = DataStructs.BulkTanimotoSimilarity(f, [g for _, g in valid])
        return out

    def top(self, warhead, e3, k=5):
        """k różnych linkerów (kanonicznych) od najbardziej podobnych par z train."""
        key = (warhead, e3)
        if key not in self._cache:
            score = 0.5 * self._sims(warhead, self.w_fp)[self.w_id] + 0.5 * self._sims(e3, self.e_fp)[self.e_id]
            seen, out = set(), []
            for i in np.argsort(-score, kind="stable"):
                c = self.link[i]
                if c not in seen:
                    seen.add(c)
                    out.append(c)
                    if len(out) == k:
                        break
            self._cache[key] = out
        return self._cache[key][:k]

    def top_frequent(self, k=5):
        """Najczęstsze linkery z train, niezależnie od wejścia (najprostszy punkt odniesienia bez podpowiedzi)."""
        return self.freq[:k]


# ----------------------------------------------------------------------
# Przewidywane podpowiedzi (tryb PRED)
# ----------------------------------------------------------------------
class HintPredictor:
    """
    Przewiduje [L_n], [LINK_x] i [SPAN_n] z warheadu i E3 (odciski Morgana -> las losowy), uczony WYŁĄCZNIE na train.
    Zastępuje podpowiedzi ze złotego linkera: tak wygląda użycie w praktyce, gdy długości linkera nie znamy.
    """

    def __init__(self, train_df, bits_w=1024, bits_e=512, seed=0):
        from sklearn.ensemble import RandomForestClassifier
        self.bits_w, self.bits_e = bits_w, bits_e
        w, e = pairs_from_inputs(train_df["input"])
        X = self._features(w, e)
        self.models = {}
        for col in ("linker_len", "linker_type", "linker_span"):
            y = train_df[col]
            ok = y.notna().to_numpy()
            y = y[ok].astype(str) if col == "linker_type" else y[ok].astype(int)
            if col == "linker_span":
                y = y.clip(upper=SPAN_MAX)
            clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=seed)
            self.models[col] = clf.fit(X[ok], y)

    def _features(self, warheads, e3s):
        def bits(smiles, n):
            f = fingerprint(smiles, n)
            arr = np.zeros(n, dtype=np.uint8)
            if f is not None:
                DataStructs.ConvertToNumpyArray(f, arr)
            return arr
        cache_w, cache_e = {}, {}
        rows = []
        for w, e in zip(warheads, e3s):
            if w not in cache_w:
                cache_w[w] = bits(w, self.bits_w)
            if e not in cache_e:
                cache_e[e] = bits(e, self.bits_e)
            rows.append(np.concatenate([cache_w[w], cache_e[e]]))
        return np.vstack(rows)

    def predict(self, inputs):
        """Lista wejść -> DataFrame z przewidywanymi kolumnami linker_len, linker_type, linker_span."""
        w, e = pairs_from_inputs(inputs)
        X = self._features(w, e)
        return pd.DataFrame({c: m.predict(X) for c, m in self.models.items()})

    def accuracy(self, test_df):
        """Trafność przewidywań na teście: dokładnie i z tolerancją ±1 (długość, rozpiętość), typ dokładnie."""
        p = self.predict(test_df["input"])
        out = {}
        for col, tag in (("linker_len", "len"), ("linker_span", "span")):
            ok = test_df[col].notna().to_numpy()
            diff = np.abs(p[col].to_numpy()[ok].astype(int) - test_df[col].to_numpy()[ok].astype(int))
            out[f"pred_{tag}_acc"] = 100.0 * float(np.mean(diff == 0))
            out[f"pred_{tag}_within1"] = 100.0 * float(np.mean(diff <= 1))
        out["pred_type_acc"] = 100.0 * float(np.mean(p["linker_type"].to_numpy() == test_df["linker_type"].astype(str).to_numpy()))
        return out


def with_predicted_hints(inp, length, ltype, span):
    """Wejście modelu, w którym tokeny [L_n] [LINK_x] [SPAN_n] zastąpiono przewidzianymi (tokeny, których wejście nie ma, zostają nieobecne)."""
    import re
    inp = re.sub(r"\[L_(?:\d+|AUTO)\]", f"[L_{int(length)}]", inp)
    inp = re.sub(r"\[LINK_[A-Z]+\]", f"[LINK_{ltype}]", inp)
    inp = re.sub(r"\[SPAN_(?:\d+|AUTO)\]", f"[SPAN_{min(int(span), SPAN_MAX)}]", inp)
    return inp
