"""Małe funkcje RDKit używane w wielu miejscach (jedno źródło zamiast kopii w każdym skrypcie)."""
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

# Pojedyncze, niepierścieniowe wiązanie = miejsce, w którym wolno ciąć cząsteczkę.
SINGLE_ACYCLIC = Chem.MolFromSmarts("[*]-!@[*]")


def mol_or_none(smiles):
    """SMILES -> cząsteczka RDKit albo None (puste, niepoprawne albo nie-tekst)."""
    return Chem.MolFromSmiles(smiles.strip()) if isinstance(smiles, str) and smiles.strip() else None


def n_dummies(mol):
    """Liczba punktów przyłączenia '*' w cząsteczce."""
    return sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 0)


def largest_fragment(mol):
    """Bazy (np. ChEMBL) bywają zasolone ('.') - bierzemy największy składnik."""
    frags = Chem.GetMolFrags(mol, asMols=True)
    return mol if len(frags) == 1 else max(frags, key=lambda m: m.GetNumHeavyAtoms())


def no_stereo(mol):
    """Kanoniczny SMILES bez stereochemii (klucze porównań i deduplikacji)."""
    return Chem.MolToSmiles(mol, isomericSmiles=False)


def canon(smiles):
    """Kanoniczny SMILES bez stereo albo None, gdy SMILES jest niepoprawny."""
    m = mol_or_none(smiles)
    return no_stereo(m) if m is not None else None


def random_smiles(smiles, rng):
    """Losowa (niekanoniczna) notacja tej samej cząsteczki: kolejność atomów mieszana generatorem numpy `rng`.
    Stereochemia zostaje, jeśli była w wejściu; niepoprawny SMILES wraca bez zmian."""
    m = mol_or_none(smiles)
    if m is None:
        return smiles
    shuffled = Chem.RenumberAtoms(m, rng.permutation(m.GetNumAtoms()).tolist())
    stereo = any(c in smiles for c in "@/\\")
    return Chem.MolToSmiles(shuffled, canonical=False, isomericSmiles=stereo)


def heavy_atoms(smiles):
    """Liczba ciężkich atomów (z '*'), -1 dla niepoprawnego SMILES."""
    m = mol_or_none(smiles)
    return m.GetNumHeavyAtoms() if m is not None else -1


def strip_dummies(mol, sanitize=False):
    """Cząsteczka bez atomów '*' (w ich miejsce zostaje wolna wartościowość)."""
    rw = Chem.RWMol(mol)
    for idx in sorted((a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0), reverse=True):
        rw.RemoveAtom(idx)
    m = rw.GetMol()
    if sanitize:
        Chem.SanitizeMol(m)
    else:
        m.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(m)
    return m
