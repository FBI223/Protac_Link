"""
Rozkład PROTAC-a na  warhead* - linker(*,*) - E3*  przy użyciu bibliotek z PROTAC-DB:
  - linker.xlsx    (kolumna Smiles_R, np. [R1]CCOCCOC[R2]) -> zbiór dozwolonych linkerów (kanoniczne SMILES z '*')
  - e3_ligand.xlsx (Smiles)                                -> rozpoznawanie, która kotwica to ligand E3
  - warhead.xlsx   (Smiles)                                -> tylko do punktacji cięć
Metoda: tniemy PROTAC w każdej parze pojedynczych niecyklicznych wiązań (jak w pretrainingu) i zostawiamy cięcia,
w których środkowy fragment jest linkerem z biblioteki, a dokładnie jedna kotwica jest ligandem E3.
Cięcia punktujemy: im więcej kotwic pasuje DOKŁADNIE do biblioteki ligandów, tym lepiej; przy remisie wygrywa dłuższy linker
(krótszy "zjadałby" PEG do warheadu).
"""
import re
from itertools import combinations

import pandas as pd
from rdkit import Chem

from protac_link.common.chem import SINGLE_ACYCLIC, largest_fragment, mol_or_none, n_dummies, no_stereo
from protac_link.common.protac_format import e3_class_mol

MIN_LINKER, MAX_LINKER, MIN_ANCHOR = 2, 30, 5
MAX_BONDS = 120      # cząsteczki z większą liczbą wiązań do cięcia pomijamy (rzadkie, bardzo wolne)


def _smiles_set(path, column):
    """Zbiór kanonicznych SMILES (bez stereo) największych fragmentów z kolumny arkusza."""
    out = set()
    for s in pd.read_excel(path)[column].dropna():
        m = mol_or_none(s)
        if m is not None:
            out.add(no_stereo(largest_fragment(m)))
    return out


def strip_to_smiles(m):
    """Fragment bez atomów '*' (miejsce po nich dostaje H) -> kanoniczny SMILES bez stereo (do porównań z biblioteką)."""
    rw = Chem.RWMol(m)
    for idx in sorted((a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0), reverse=True):
        rw.RemoveAtom(idx)
    try:
        mm = rw.GetMol()
        Chem.SanitizeMol(mm)
        return no_stereo(mm)
    except Exception:
        return None


def _side_sets(mol, bonds):
    """Dla każdego wiązania-mostu: zbiór atomów po stronie jego początku (bez przechodzenia przez to wiązanie)."""
    adj = [[nb.GetIdx() for nb in at.GetNeighbors()] for at in mol.GetAtoms()]
    side = {}
    for bi in bonds:
        bd = mol.GetBondWithIdx(bi)
        u, v = bd.GetBeginAtomIdx(), bd.GetEndAtomIdx()
        seen, stack = {u}, [u]
        while stack:
            x = stack.pop()
            for y in adj[x]:
                if (x == u and y == v) or (x == v and y == u) or y in seen:
                    continue
                seen.add(y)
                stack.append(y)
        side[bi] = frozenset(seen)
    return side


class Decomposer:
    """
    Rozkłada pełny PROTAC na (warhead, ligand E3, linker) z '*' w miejscach cięcia.
    Linkery i ligandy E3 pochodzą z bibliotek (xlsx): tniemy tylko tam, gdzie wycięty fragment jest znanym linkerem.
    """

    def __init__(self, linker_xlsx, e3_xlsx, warhead_xlsx):
        # Biblioteka linkerów: SMILES z '[R1]', '[R2]' zamieniamy na '*'; zostają linkery z dokładnie 2 punktami przyłączenia
        self.linkers = set()
        for s in pd.read_excel(linker_xlsx)["Smiles_R"].dropna():
            m = mol_or_none(re.sub(r"\[R\d*\]", "*", s))
            # UWAGA: GetNumHeavyAtoms() nie liczy '*', więc "- 2" dodatkowo zawęża zakres (efektywnie 4-32 atomy).
            # Zachowane bez zmian, żeby wynik zgadzał się z już wygenerowanymi DATASETS/unified/*.csv.
            if m is not None and n_dummies(m) == 2 and MIN_LINKER <= m.GetNumHeavyAtoms() - 2 <= MAX_LINKER:
                self.linkers.add(no_stereo(m))
        # Ligandy E3: pełne SMILES (do dokładnego porównania) oraz wzorce do szukania podstruktury w kotwicy
        self.e3_exact, self.e3_queries = set(), []
        for s in pd.read_excel(e3_xlsx)["Smiles"].dropna():
            m = mol_or_none(s)
            if m is None:
                continue
            m = largest_fragment(m)
            self.e3_exact.add(no_stereo(m))
            if m.GetNumHeavyAtoms() >= 8:          # bardzo małe ligandy dawałyby fałszywe trafienia jako podstruktura
                self.e3_queries.append(m)
        self.w_exact = _smiles_set(warhead_xlsx, "Smiles")     # znane warheady: służą tylko do wyboru najlepszego cięcia

    def is_e3(self, anchor):
        """Kotwica jest ligandem E3, jeśli ma motyw CRBN/VHL albo zawiera któryś ligand E3 z biblioteki."""
        if e3_class_mol(anchor) != "OTHER":
            return True
        return any(anchor.HasSubstructMatch(q) for q in self.e3_queries)

    def is_e3_in_protac(self, smiles):
        """Szybki test przed ciężkim cięciem: czy cząsteczka w ogóle zawiera ligand E3."""
        mol = mol_or_none(smiles)
        return mol is not None and self.is_e3(largest_fragment(mol))

    def decompose(self, smiles):
        """Zwraca ((warhead, e3, linker) z '*', "ok") albo (None, powód odrzucenia)."""
        mol = mol_or_none(smiles)
        if mol is None:
            return None, "niepoprawny SMILES"
        mol = largest_fragment(mol)
        bonds = [mol.GetBondBetweenAtoms(a, b).GetIdx() for a, b in mol.GetSubstructMatches(SINGLE_ACYCLIC)]
        if len(bonds) < 2:
            return None, "za mało wiązań do cięcia"
        if len(bonds) > MAX_BONDS:
            return None, "cząsteczka za duża"

        # Rozmiary fragmentów liczymy na grafie (bez budowania cząsteczek): wiązania niepierścieniowe to mosty, więc po
        # dwóch cięciach powstają dokładnie 3 części: kotwica1 | linker | kotwica2. Pełne cięcie RDKit robimy dopiero
        # dla par o dopuszczalnych rozmiarach (wynik taki sam jak przy cięciu wszystkich par, ale wielokrotnie szybciej).
        everything = frozenset(range(mol.GetNumAtoms()))
        side = _side_sets(mol, bonds)
        begin = {bi: mol.GetBondWithIdx(bi).GetBeginAtomIdx() for bi in bonds}
        found = []                                                # kandydackie cięcia: (linker, [kotwica, kotwica])
        for b1, b2 in combinations(bonds, 2):
            s1, s2 = side[b1], side[b2]
            to1 = s1 if begin[b2] in s1 else everything - s1        # strona b1, na której leży b2
            to2 = s2 if begin[b1] in s2 else everything - s2        # strona b2, na której leży b1
            if not (MIN_LINKER <= len(to1 & to2) <= MAX_LINKER):
                continue
            if len(everything - to1) < MIN_ANCHOR or len(everything - to2) < MIN_ANCHOR:
                continue
            parts = Chem.GetMolFrags(Chem.FragmentOnBonds(mol, [b1, b2], dummyLabels=[(0, 0), (0, 0)]), asMols=True)
            lk = [p for p in parts if n_dummies(p) == 2]
            an = [p for p in parts if n_dummies(p) == 1]
            if len(parts) != 3 or len(lk) != 1 or len(an) != 2:
                continue
            # "- 1" zachowane z oryginału (kotwica musi mieć min. MIN_ANCHOR + 1 ciężkich atomów; '*' nie jest liczone)
            if no_stereo(lk[0]) not in self.linkers or any(a.GetNumHeavyAtoms() - 1 < MIN_ANCHOR for a in an):
                continue
            found.append((lk[0], an))
        if not found:
            return None, "linker spoza biblioteki"

        # Z kandydatów wybieramy ten, w którym dokładnie jedna kotwica jest ligandem E3 (druga = warhead). Przy remisie
        # wygrywa cięcie z większą liczbą dopasowań do bibliotek, a potem to z dłuższym linkerem.
        best = None
        for lk, an in found:
            flags = [self.is_e3(a) for a in an]
            if sum(flags) != 1:
                continue
            e3, w = (an[0], an[1]) if flags[0] else (an[1], an[0])
            score = (strip_to_smiles(e3) in self.e3_exact) + (strip_to_smiles(w) in self.w_exact)
            key = (score, lk.GetNumHeavyAtoms())           # więcej dopasowań do biblioteki, potem DŁUŻSZY linker
            if best is None or key > best[0]:
                best = (key, w, e3, lk)
        if best is None:
            return None, "nie rozpoznano jednoznacznie ligandu E3"
        _, w, e3, lk = best
        return (Chem.MolToSmiles(w), Chem.MolToSmiles(e3), Chem.MolToSmiles(lk)), "ok"
