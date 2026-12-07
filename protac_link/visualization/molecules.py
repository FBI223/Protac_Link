"""
Rysowanie cząsteczek (RDKit) z kolorami według roli:  warhead (niebieski) - linker (pomarańczowy) - ligand E3 (turkusowy).
Wspólne dla inference/ (wyniki generowania), visualization/dataset_plots.py (przykłady rozkładu baz) i innych skryptów.

Kolory (pierwsze trzy sloty zwalidowanej palety kategorialnej, rozróżnialne także przy zaburzeniach widzenia barw):
    warhead #257de0   linker #f47230   ligand E3 #00b894
Każda funkcja zwraca SVG (tekst, do wklejenia w HTML) albo obraz PIL (do matplotlib / zapisu PNG).
"""
import io

from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from protac_link.common.assemble import assemble
from protac_link.common.chem import mol_or_none

# Kolory ról: hex do HTML / wykresów, RGB (0-1) do podświetleń RDKit.
ROLE_HEX = {"warhead": "#257de0", "linker": "#f47230", "e3": "#00b894"}
ROLE_RGB = {r: tuple(int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)) for r, h in ROLE_HEX.items()}
# Podpisy ról (po polsku) używane w legendach i opisach.
ROLE_LABEL = {"warhead": "Warhead (ligand białka docelowego)", "linker": "Linker", "e3": "Ligand E3 (ligaza)"}
ROLE_SHORT = {"warhead": "Warhead", "linker": "Linker", "e3": "Ligand E3"}


def _new_drawer(size, fmt):
    """Obiekt rysujący RDKit: SVG (wektorowy) albo Cairo (PNG)."""
    d = rdMolDraw2D.MolDraw2DSVG(*size) if fmt == "svg" else rdMolDraw2D.MolDraw2DCairo(*size)
    o = d.drawOptions()
    o.legendFontSize = 15            # podpis pod cząsteczką
    o.bondLineWidth = 1.6
    o.addStereoAnnotation = False    # bez etykiet R/S: obraz ma pokazać strukturę, nie stereochemię
    o.clearBackground = fmt != "svg"
    return d


def _finish(d, fmt):
    """Zamyka rysunek: SVG -> tekst, PNG -> obraz PIL."""
    d.FinishDrawing()
    if fmt == "svg":
        return d.GetDrawingText()
    return Image.open(io.BytesIO(d.GetDrawingText())).convert("RGBA")


def draw_mol(mol, size=(360, 260), fmt="svg", legend="", atom_roles=None):
    """
    Rysuje cząsteczkę. atom_roles: {indeks atomu: rola} -> atomy i wiązania wewnątrz roli dostają jej kolor;
    wiązania łączące dwie różne role (miejsca przyłączenia linkera) dostają kolor linkera.
    legend: podpis rysowany pod cząsteczką.
    """
    mol = Chem.Mol(mol)                                   # kopia: rysowanie nie może zmieniać oryginału
    rdDepictor.SetPreferCoordGen(True)                    # ładniejsze układy 2D, zwłaszcza dla dużych cząsteczek
    d = _new_drawer(size, fmt)
    kw = {}
    if atom_roles:
        kw["highlightAtoms"] = list(atom_roles)
        kw["highlightAtomColors"] = {i: ROLE_RGB[r] for i, r in atom_roles.items()}
        bonds, bond_colors = [], {}
        for b in mol.GetBonds():
            ra, rb = atom_roles.get(b.GetBeginAtomIdx()), atom_roles.get(b.GetEndAtomIdx())
            if ra is None or rb is None:
                continue
            bonds.append(b.GetIdx())
            bond_colors[b.GetIdx()] = ROLE_RGB[ra if ra == rb else "linker"]
        kw["highlightBonds"], kw["highlightBondColors"] = bonds, bond_colors
        d.drawOptions().fillHighlights = True
        d.drawOptions().highlightRadius = 0.22
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol, legend=legend, **kw)
    return _finish(d, fmt)


def draw_fragment(smiles, role, size=(240, 200), fmt="svg", legend=""):
    """Fragment z punktem przyłączenia '*' (warhead, ligand E3 albo linker), cały w kolorze swojej roli."""
    mol = mol_or_none(smiles)
    if mol is None:
        return None
    roles = {a.GetIdx(): role for a in mol.GetAtoms()}
    return draw_mol(mol, size, fmt, legend, roles)


def draw_protac(warhead, e3, linker, size=(420, 300), fmt="svg", legend=""):
    """
    Składa PROTAC z trzech części i rysuje go z kolorami ról. Zwraca None, gdy części do siebie nie pasują
    (np. linker bez dwóch '*'); wtedy pokaż sam linker przez draw_fragment().
    """
    mol = assemble(warhead, e3, linker)
    if mol is None:
        return None
    roles = {a.GetIdx(): a.GetProp("role") for a in mol.GetAtoms()}
    return draw_mol(mol, size, fmt, legend, roles)


def role_legend_html():
    """Mała legenda kolorów (HTML): kwadrat w kolorze roli + podpis."""
    items = "".join(f'<span class="leg"><i style="background:{ROLE_HEX[r]}"></i>{ROLE_LABEL[r]}</span>'
                    for r in ("warhead", "linker", "e3"))
    return f'<div class="legend">{items}</div>'
