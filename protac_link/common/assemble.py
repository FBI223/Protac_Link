"""
Składanie PROTAC-a z trzech części:  warhead*  +  linker(*,*)  +  E3*  ->  jedna cząsteczka.

Używane w dwóch miejscach:
  - training/generation.py  (assemble_ok: czy wygenerowany linker w ogóle pasuje między warhead i E3),
  - visualization/molecules.py  (rysowanie złożonego PROTAC-a z kolorami: warhead / linker / ligand E3).

Każdy atom wyniku ma właściwość "role" = "warhead" | "linker" | "e3", dzięki czemu wiadomo, do której części należy.
"""
from rdkit import Chem

from protac_link.common.chem import mol_or_none

ROLES = ("warhead", "linker", "e3")


def _as_mol(x):
    """SMILES albo gotowa cząsteczka RDKit -> cząsteczka (None, gdy się nie da)."""
    return x if isinstance(x, Chem.Mol) else mol_or_none(x)


def _dummy_idx(mol):
    """Indeksy atomów '*' (punktów przyłączenia)."""
    return [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]


def assemble(warhead, e3, linker):
    """
    Wstawia linker między warhead i E3. Argumenty: SMILES z '*' albo cząsteczki RDKit (nie są modyfikowane).
    Zwraca złożoną cząsteczkę z właściwością atomów "role" albo None, gdy się nie da (zła liczba '*', błąd walencji).
    Linker ma dwa '*', więc próbujemy obu orientacji (który koniec łączy się z warheadem) i bierzemy pierwszą poprawną.
    """
    W, E, L = _as_mol(warhead), _as_mol(e3), _as_mol(linker)
    if W is None or E is None or L is None:
        return None
    dw, de, dl = _dummy_idx(W), _dummy_idx(E), _dummy_idx(L)
    if len(dw) != 1 or len(de) != 1 or len(dl) != 2:
        return None

    nW, nL = W.GetNumAtoms(), L.GetNumAtoms()
    combo = Chem.CombineMols(Chem.CombineMols(W, L), E)       # kolejność atomów: warhead, linker, E3
    for atom in combo.GetAtoms():                             # etykiety części liczymy z zakresów indeksów
        i = atom.GetIdx()
        atom.SetProp("role", "warhead" if i < nW else "linker" if i < nW + nL else "e3")

    # atom, do którego przyczepiony jest '*' (to jego łączymy z sąsiednią częścią)
    anchor = lambda idx: combo.GetAtomWithIdx(idx).GetNeighbors()[0].GetIdx()
    w_d, e_d, l_d = dw[0], de[0] + nW + nL, [x + nW for x in dl]

    for a, b in ((l_d[0], l_d[1]), (l_d[1], l_d[0])):         # a -> warhead, b -> E3
        rw = Chem.RWMol(combo)
        try:
            rw.AddBond(anchor(w_d), anchor(a), Chem.BondType.SINGLE)
            rw.AddBond(anchor(b), anchor(e_d), Chem.BondType.SINGLE)
            for idx in sorted([w_d, e_d, a, b], reverse=True):   # usuwamy '*' od końca, żeby indeksy się nie przesuwały
                rw.RemoveAtom(idx)
            Chem.SanitizeMol(rw)
            return rw.GetMol()
        except Exception:
            continue
    return None


def role_atoms(mol):
    """Złożona cząsteczka -> słownik {"warhead": [indeksy atomów], "linker": [...], "e3": [...]}."""
    out = {r: [] for r in ROLES}
    for a in mol.GetAtoms():
        out[a.GetProp("role")].append(a.GetIdx())
    return out
