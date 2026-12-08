"""
Własności chemiczne do oceny jakości wygenerowanych linkerów (standard w pracach DeLinker / Link-INVENT):
  - SA score (łatwość syntezy, 1 = łatwo, 10 = trudno) - RDKit Contrib; brak modułu = None,
  - PAINS (filtr związków interferujących w testach) dla złożonego PROTAC-a,
  - elastyczność linkera: udział wiązań rotowalnych wśród wszystkich wiązań ("linker ratio of rotatable bonds"),
  - liczba donorów wiązań wodorowych linkera (wpływ na przepuszczalność błon).
Własności linkera liczymy po zastąpieniu punktów przyłączenia '*' atomem węgla (poprawne walencje i donory H).
Same wartości bezwzględne nic nie mówią (PROTAC-i mają wysokie SA), więc raporty porównują je z prawdziwymi linkerami z bazy.
"""
import os
import sys

from rdkit import Chem, RDConfig
from rdkit.Chem import Lipinski, rdMolDescriptors
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams


def _load_sascorer():
    """SA score z RDKit Contrib. Wersja z pip ma pakiet rdkit.Contrib, a conda trzyma moduł w share/RDKit/Contrib/SA_Score
    (poza pakietem), więc próbujemy obu miejsc. Zwraca None, gdy modułu nie ma (wtedy SA = brak)."""
    try:
        from rdkit.Contrib.SA_Score import sascorer
        return sascorer
    except ImportError:
        pass
    path = os.path.join(RDConfig.RDContribDir, "SA_Score")
    if os.path.isdir(path):
        sys.path.append(path)
        try:
            import sascorer
            return sascorer
        except ImportError:
            pass
    print("[props] UWAGA: brak modułu SA_Score w RDKit Contrib - SA score nie będzie liczony (wartości nan).")
    return None


sascorer = _load_sascorer()

_DUMMY = Chem.MolFromSmarts("[#0]")
_CARBON = Chem.MolFromSmiles("C")
_PAINS = None                # katalog PAINS tworzymy leniwie (raz na proces)


def capped(linker_mol):
    """Linker z '*' zastąpionymi węglem (None, gdy cząsteczka się nie sanityzuje)."""
    mol = Chem.ReplaceSubstructs(linker_mol, _DUMMY, _CARBON, replaceAll=True)[0]
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    return mol


def linker_props(linker_mol):
    """Słownik {sa, rot_ratio, hbd} dla linkera z dwoma '*' (None, gdy się nie da policzyć); sa = None bez RDKit Contrib."""
    mol = capped(linker_mol)
    if mol is None:
        return None
    sa = None
    if sascorer is not None:
        try:
            sa = float(sascorer.calculateScore(mol))
        except Exception:
            sa = None
    return {"sa": sa, "rot_ratio": rdMolDescriptors.CalcNumRotatableBonds(mol) / max(mol.GetNumBonds(), 1),
            "hbd": float(Lipinski.NumHDonors(mol))}


def _pains_catalog():
    """Katalog PAINS tworzony raz na proces."""
    global _PAINS
    if _PAINS is None:
        params = FilterCatalogParams()
        params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
        _PAINS = FilterCatalog(params)
    return _PAINS


def is_pains(mol):
    """True, gdy cząsteczka (złożony PROTAC) pasuje do któregokolwiek wzorca PAINS."""
    return _pains_catalog().HasMatch(mol)


def pains_touches(mol, atom_indices):
    """
    True, gdy któryś wzorzec PAINS w cząsteczce obejmuje choć jeden z podanych atomów (np. atomy linkera z role_atoms()).
    Wzorce leżące w całości w warheadzie albo w ligandzie E3 nie liczą się: linker nic na nie nie wpływa,
    więc nie powinny dyskwalifikować wygenerowanego linkera.
    """
    wanted = set(atom_indices)
    for entry in _pains_catalog().GetMatches(mol):
        for match in entry.GetFilterMatches(mol):
            if any(mol_idx in wanted for _, mol_idx in match.atomPairs):
                return True
    return False
