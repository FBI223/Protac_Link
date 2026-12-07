"""
Własności chemiczne do oceny jakości wygenerowanych linkerów (standard w pracach DeLinker / Link-INVENT):
  - SA score (łatwość syntezy, 1 = łatwo, 10 = trudno) - RDKit Contrib; brak modułu = None,
  - PAINS (filtr związków interferujących w testach) dla złożonego PROTAC-a,
  - elastyczność linkera: udział wiązań rotowalnych wśród wszystkich wiązań ("linker ratio of rotatable bonds"),
  - liczba donorów wiązań wodorowych linkera (wpływ na przepuszczalność błon).
Własności linkera liczymy po zastąpieniu punktów przyłączenia '*' atomem węgla (poprawne walencje i donory H).
Same wartości bezwzględne nic nie mówią (PROTAC-i mają wysokie SA), więc raporty porównują je z prawdziwymi linkerami z bazy.
"""
from rdkit import Chem
from rdkit.Chem import Lipinski, rdMolDescriptors
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams

try:
    from rdkit.Contrib.SA_Score import sascorer
except ImportError:          # RDKit bez katalogu Contrib: SA score pomijamy (metryka = brak)
    sascorer = None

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


def is_pains(mol):
    """True, gdy cząsteczka (złożony PROTAC) pasuje do któregokolwiek wzorca PAINS."""
    global _PAINS
    if _PAINS is None:
        params = FilterCatalogParams()
        params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
        _PAINS = FilterCatalog(params)
    return _PAINS.HasMatch(mol)
