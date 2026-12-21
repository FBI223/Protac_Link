"""
Format wejścia modelu i reguły tokenów warunkujących - WSPÓLNE dla przygotowania danych i generowania.
Dzięki temu przy generowaniu budujesz wejście dokładnie tak samo jak w treningu.

Format:  [L_<n>] [LINK_<typ>] [SPAN_<n>] [E3_<klasa>] [TGT_<klasa>] <warhead z *> <SEP> <ligand E3 z *>
[L_n] = liczba ciężkich atomów linkera, [SPAN_n] = liczba wiązań na najkrótszej ścieżce między punktami przyłączenia ("effective length":
odległość warhead - E3, niezależna od rozgałęzień). W pretreningu są tylko [L_n], [LINK_x] i [SPAN_n] (ogólna chemia nie ma ligandów E3
ani celów); [E3_x], [TGT_x] i [POTENCY_x] (kubełek DC50: HIGH <= 10 nM, MED 10-100 nM, LOW > 100 nM, UNK = brak pomiaru) pojawiają się dopiero
w fine-tuningu. Wszystkie tokeny istnieją w tokenizerze od początku (tokenization/build_tokenizers.py).

Reguły są celowo proste i czytelne - zmień je tutaj, jeśli chcesz inne kategorie.
"""
import re

from rdkit import Chem

from protac_link.common.chem import mol_or_none

LINK_TOKENS = {"CYCLIC": "[LINK_CYCLIC]", "LINEAR": "[LINK_LINEAR]", "PEG": "[LINK_PEG]",
               "ALKYL": "[LINK_ALKYL]", "AUTO": "[LINK_AUTO]"}
SPAN_MAX = 32                                                   # linker ma <= 30 ciężkich atomów, więc ścieżka <= 31 wiązań
E3_TOKENS = {"CRBN": "[E3_CRBN]", "VHL": "[E3_VHL]", "IAP": "[E3_IAP]", "MDM2": "[E3_MDM2]",
             "OTHER": "[E3_OTHER]", "ANY": "[E3_ANY]"}
TGT_TOKENS = {"KINASE": "[TGT_KINASE]", "NUCLEAR": "[TGT_NUCLEAR]", "EPIGENETIC": "[TGT_EPIGENETIC]",
              "BCL2": "[TGT_BCL2]", "RAS_TF": "[TGT_RAS_TF]", "OTHER": "[TGT_OTHER]", "ANY": "[TGT_ANY]"}
# Potencja degradacji (DC50 z baz). Tokeny były zarezerwowane w tokenizerze od początku (build_tokenizers.RESERVED_TOKENS), więc nie trzeba go
# przebudowywać ani powtarzać pretreningu; w pretreningu ich nie ma (jak [E3_x]), uczą się w fine-tuningu. UNK = brak pomiaru albo token neutralny.
POTENCY_TOKENS = {"HIGH": "[POTENCY_HIGH]", "MED": "[POTENCY_MED]", "LOW": "[POTENCY_LOW]", "UNK": "[POTENCY_UNK]"}
POTENCY_HIGH_NM = 10.0      # DC50 <= 10 nM = HIGH
POTENCY_MED_NM = 100.0      # 10-100 nM = MED, > 100 nM = LOW

# Geometria 3D linkera z konformerów SAMEGO linkera (data/linker_geometry.py). Tokeny NIE były zarezerwowane w tokenizerze: train_utils.load_tokenizer
# dopisuje je na KOŃCU słownika (kolejność poniżej jest częścią formatu), a fine-tuning rozszerza embeddingi pretrenowanego modelu.
DIST_STEP = 2                                           # [DIST_n]: odległość między końcami linkera w Å, przedział [n, n+2)
DIST_MAX = 30
DIST_TOKENS = {"AUTO": "[DIST_AUTO]", **{str(n): f"[DIST_{n}]" for n in range(DIST_STEP, DIST_MAX + 1, DIST_STEP)}}
# Progi kąta i kształtu to KWARTYLE rozkładu 3445 linkerów z baz (stałe progi dawały prawie jedną klasę: 64% "prosty kąt", 99% "pałeczka", bo kąt
# mierzony na końcach elastycznego linkera ma medianę ok. 105 stopni, a NPR1 linkera ok. 0,11); klasy są więc porządkowe i względne, nie fizyczne.
ANG_EDGES = (92.0, 105.0, 114.0)                        # stopnie; [ANG_1] = najbardziej zawinięty ... [ANG_4] = końce patrzą najbardziej od siebie
ANG_TOKENS = {"AUTO": "[ANG_AUTO]", **{str(i): f"[ANG_{i}]" for i in range(1, len(ANG_EDGES) + 2)}}
SHAPE_EDGES = (0.09, 0.13)                              # NPR1 (0 = idealna pałeczka); [SHAPE_ROD] bardzo wydłużony, [SHAPE_MID], [SHAPE_COMPACT] bardziej zbity
SHAPE_TOKENS = {"AUTO": "[SHAPE_AUTO]", "ROD": "[SHAPE_ROD]", "MID": "[SHAPE_MID]", "COMPACT": "[SHAPE_COMPACT]"}
GEOMETRY_TOKENS = list(DIST_TOKENS.values()) + list(ANG_TOKENS.values()) + list(SHAPE_TOKENS.values())


def dist_class(d):
    """Mediana odległości końców linkera (Å) -> klucz DIST_TOKENS ('2', '4', ... '30'); brak wartości -> 'AUTO'."""
    try:
        d = float(d)
    except (TypeError, ValueError):
        return "AUTO"
    if d != d or d < 0:
        return "AUTO"
    return str(min(max(int(d // DIST_STEP) * DIST_STEP, DIST_STEP), DIST_MAX))


def ang_class(angle):
    """Mediana kąta (stopnie) między kierunkami wyjścia z linkera -> klucz ANG_TOKENS '1'..'4' (progi ANG_EDGES; 4 = końce patrzą najbardziej od siebie)."""
    try:
        a = float(angle)
    except (TypeError, ValueError):
        return "AUTO"
    if a != a:
        return "AUTO"
    return str(1 + sum(a >= e for e in ANG_EDGES))


def shape_class(npr1, npr2=None):
    """Wydłużenie linkera z NPR1 (momenty bezwładności; NPR2 jest u linkerów prawie stałe, więc go pomijamy) -> ROD / MID / COMPACT (progi SHAPE_EDGES)."""
    try:
        x = float(npr1)
    except (TypeError, ValueError):
        return "AUTO"
    if x != x:
        return "AUTO"
    return "ROD" if x < SHAPE_EDGES[0] else "MID" if x < SHAPE_EDGES[1] else "COMPACT"

# ----------------------------------------------------------------------
# Typ linkera
# ----------------------------------------------------------------------
_ETHER_EG = [Chem.MolFromSmarts("[CH2;!R][CH2;!R][OX2;!R][#6]"), Chem.MolFromSmarts("[#6][OX2;!R][CH2;!R][CH2;!R]")]
_ALKYL_RUN = Chem.MolFromSmarts("[CH2;!R][CH2;!R][CH2;!R]")      # >= 3 kolejne niepierścieniowe CH2


def linker_type(linker_smiles):
    """
    Typ szkieletu linkera wg składu łańcucha (jak w klasyfikacji PROTACpedia), pierwsza pasująca reguła wygrywa:
      PEG    - zawiera jednostkę etylenoglikolu  -CH2-CH2-O-C  (pierścienie gdzie indziej są dozwolone)
      ALKYL  - zawiera łańcuch >= 3 kolejnych niepierścieniowych CH2 (np. -CH2CH2CH2-)
      CYCLIC - ma pierścień, a nie ma łańcucha PEG/alkilowego (sztywne linkery: piperazyna, fenyl, triazol)
      LINEAR - pozostałe łańcuchy (amidy, aminy, alkiny, krótkie)
      AUTO   - nie udało się sklasyfikować (niepoprawny SMILES)
    Sprawdzone na 500 PROTAC-ach z PROTACpedia: 92% jego 'PEG' i 85% jego 'Alkane' trafia w PEG / ALKYL.
    """
    m = mol_or_none(linker_smiles)
    if m is None:
        return "AUTO"
    if any(m.HasSubstructMatch(q) for q in _ETHER_EG):
        return "PEG"
    if m.HasSubstructMatch(_ALKYL_RUN):
        return "ALKYL"
    return "CYCLIC" if m.GetRingInfo().NumRings() > 0 else "LINEAR"


# ----------------------------------------------------------------------
# Klasa ligazy E3
# ----------------------------------------------------------------------
_GLUTARIMIDE = Chem.MolFromSmarts("O=C1CCCC(=O)N1")                             # CRBN: talidomid, lenalidomid itp.
_HYP = Chem.MolFromSmarts("[OX2H][CH]1C[CH](C(=O)[NX3])N(C1)C(=O)")             # VHL: hydroksyprolina


def e3_class_mol(m):
    """Klasa E3 wg struktury (glutarimid -> CRBN, hydroksyprolina -> VHL, inaczej OTHER)."""
    if m is None:
        return "OTHER"
    if m.HasSubstructMatch(_GLUTARIMIDE):
        return "CRBN"
    if m.HasSubstructMatch(_HYP):
        return "VHL"
    return "OTHER"


def e3_class(e3_smiles, label=None):
    """
    Klasa ligazy E3. Jeśli baza podaje nazwę ligazy (label), ma pierwszeństwo; w przeciwnym razie
    rozpoznajemy po strukturze ligandu. IAP i MDM2 tylko z etykiety.
    """
    if isinstance(label, str) and label.strip():
        t = label.lower()
        if re.search(r"crbn|cereblon|\bcrl4\b", t):
            return "CRBN"
        if re.search(r"vhl|hippel", t):
            return "VHL"
        if re.search(r"iap|bir[c]?\d", t):
            return "IAP"
        if "mdm2" in t:
            return "MDM2"
        return "OTHER"
    return e3_class_mol(mol_or_none(e3_smiles))


# ----------------------------------------------------------------------
# Klasa celu białkowego (typ warheadu)
# ----------------------------------------------------------------------
# Dopasowanie po słowach kluczowych (cała nazwa/słowo); lista jest punktem startowym - prepare_finetune_data.py
# wypisuje najczęstsze nierozpoznane nazwy (klasa OTHER), dopisz je tutaj.
TARGET_KEYWORDS = {
    "KINASE": r"kinase|btk|egfr|cdk\d*|alk|jak\d*|braf|raf1|mek\d*|erk\d*|akt\d*|pi3k|mtor|src|abl\d*|bcr-abl|flt3|"
              r"her2|erbb\d*|fak|ptk2|plk\d*|aurora\w*|aurk\w*|lrrk2|irak\d*|rip\d*|tyk2|syk|itk|met|ret|kit|fgfr\d*|vegfr\d*|"
              r"hpk1|atr|atm|prkdc|lck|sgk\d|tbk\d|map\d*k\d*|mapk\d*|p38\w*|pi3k\w*|eef2k|ikk\w*|nek\d+|wee1|chk\d|pim\d|dyrk\d\w*",
    "NUCLEAR": r"androgen|estrogen|glucocorticoid|progesterone|retinoic|nuclear receptor|ar|er|esr\d*|rar\w*|rxr\w*|"
               r"pparg?|nr\d\w+|vdr|thr|era\w*|erb\w*|ar-?v\d+|arv\d+|gr|pr|mr",
    "EPIGENETIC": r"brd\d*|bet|hdac\d*|ezh\d*|smarca\d*|brm|pcaf|cbp|ep300|dot1l|kdm\d*\w*|wdr5|prmt\d*|suz12|"
                  r"bromodomain|histone\w*",
    "BCL2": r"bcl-?2\w*|bcl2l\d*|bcl-?xl|bclxl|bcl-?w|mcl-?1|bax|bak",   # rodzina BCL2; BCL6 (represor transkrypcji) NIE należy tu
    "RAS_TF": r"kras|hras|nras|ras|stat\d\w?|myc|mycn|tp53|p53|foxa\d|hif\d\w*|nf-?kb|ctnnb1|beta-catenin",
}
_TGT_RE = {k: re.compile(r"(?<![a-z0-9])(" + v + r")(?![a-z0-9])") for k, v in TARGET_KEYWORDS.items()}


def target_class(name):
    """Nazwa celu (np. 'BRD4', 'Androgen receptor') -> KINASE/NUCLEAR/EPIGENETIC/BCL2/RAS_TF/OTHER; brak nazwy -> ANY."""
    if not isinstance(name, str) or not name.strip():
        return "ANY"
    t = name.lower()
    for cls in ("EPIGENETIC", "BCL2", "RAS_TF", "NUCLEAR", "KINASE"):   # kolejność: bardziej swoiste pierwsze
        if _TGT_RE[cls].search(t):
            return cls
    return "OTHER"


def potency_class(dc50_nm, dc50_op="="):
    """
    Kubełek potencji z DC50 w nM: HIGH (<= 10 nM), MED (10-100 nM), LOW (> 100 nM); brak pomiaru -> UNK.
    Wartość graniczna (operator '<' / '>') daje kubełek tylko wtedy, gdy rozstrzyga go jednoznacznie: '<5' = HIGH, '>500' = LOW;
    '<50' (HIGH albo MED) i '>20' (MED albo LOW) są niejednoznaczne, więc UNK.
    """
    try:
        v = float(dc50_nm)
    except (TypeError, ValueError):
        return "UNK"
    if v != v or v <= 0:                                   # NaN albo zła wartość
        return "UNK"
    op = dc50_op if isinstance(dc50_op, str) else "="
    if op == "<":
        return "HIGH" if v <= POTENCY_HIGH_NM else "UNK"
    if op == ">":
        return "LOW" if v >= POTENCY_MED_NM else "UNK"
    return "HIGH" if v <= POTENCY_HIGH_NM else ("MED" if v <= POTENCY_MED_NM else "LOW")


def linker_span(linker_smiles):
    """Liczba wiązań na najkrótszej ścieżce między dwoma punktami przyłączenia '*' (None, gdy nie ma dokładnie dwóch '*').

    To odległość topologiczna warhead - E3 przez linker (Link-INVENT: "linker effective length"); dla rozgałęzionego linkera jest
    mniejsza niż liczba jego atomów, więc [L_n] i [SPAN_n] niosą różną informację."""
    mol = linker_smiles if isinstance(linker_smiles, Chem.Mol) else mol_or_none(linker_smiles)
    if mol is None:
        return None
    dummies = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) != 2:
        return None
    return int(Chem.GetDistanceMatrix(mol)[dummies[0], dummies[1]])


# ----------------------------------------------------------------------
# Budowa wejścia modelu
# ----------------------------------------------------------------------
def build_input(linker_len, warhead, e3, link_type=None, e3_cls=None, length_token=None, tgt_cls=None, span=None, potency=None,
                dist=None, ang=None, shape=None):
    """
    Składa wejście modelu: [L_n] [LINK_x] [SPAN_n] [E3_x] [TGT_x] [POTENCY_x] [DIST_n] [ANG_x] [SHAPE_x] warhead <SEP> e3.
    link_type / e3_cls / tgt_cls / potency / dist / ang / shape: None = pomiń token; "AUTO"/"ANY"/"UNK" = token neutralny ('bez wskazania').
    dist / ang / shape to klucze DIST_TOKENS / ANG_TOKENS / SHAPE_TOKENS (z dist_class / ang_class / shape_class).
    length_token: None -> [L_<linker_len>], "AUTO" -> [L_AUTO].
    span: liczba wiązań między punktami przyłączenia (int) -> [SPAN_n]; None albo "AUTO" -> [SPAN_AUTO] (token zawsze jest w wejściu,
    bo model nie widział w treningu wejść bez niego).
    """
    parts = ["[L_AUTO]" if length_token == "AUTO" else f"[L_{int(linker_len)}]"]
    if link_type is not None:
        parts.append(LINK_TOKENS[link_type])
    parts.append("[SPAN_AUTO]" if span in (None, "AUTO") else f"[SPAN_{min(int(span), SPAN_MAX)}]")
    if e3_cls is not None:
        parts.append(E3_TOKENS[e3_cls])
    if tgt_cls is not None:
        parts.append(TGT_TOKENS[tgt_cls])
    if potency is not None:
        parts.append(POTENCY_TOKENS[potency])
    if dist is not None:
        parts.append(DIST_TOKENS[str(dist)])
    if ang is not None:
        parts.append(ANG_TOKENS[ang])
    if shape is not None:
        parts.append(SHAPE_TOKENS[shape])
    return f"{' '.join(parts)} {warhead} <SEP> {e3}"


# ----------------------------------------------------------------------
# Rozbiór wejścia modelu (odwrotność build_input)
# ----------------------------------------------------------------------
_COND_TOKEN = re.compile(r"^\[(L_|LINK_|SPAN_|E3_|TGT_|POTENCY_|DIST_|ANG_|SHAPE_)")


def split_input(inp):
    """Wejście modelu -> (lista tokenów sterujących, warhead, ligand E3). Warhead i E3 to None, gdy brak <SEP>."""
    toks = inp.split()
    cond = [t for t in toks if _COND_TOKEN.match(t)]
    rest = [t for t in toks if not _COND_TOKEN.match(t)]
    if "<SEP>" not in rest:
        return cond, None, None
    i = rest.index("<SEP>")
    return cond, " ".join(rest[:i]), " ".join(rest[i + 1:])
