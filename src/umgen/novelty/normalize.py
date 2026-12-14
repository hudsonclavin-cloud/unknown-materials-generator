"""Formula conventions of the novelty sources, and composition comparison.

Every source wants the same compound spelled differently, and a wrong spelling fails silently (the
server answers "no entries" instead of an error). Measured on the eight known compounds of the truth set:

* Alexandria (OPTIMADE ``chemical_formula_reduced``): elements alphabetical, no ``1``: ``Cl6Li3Y``.
  The literature spelling ``Li3YCl6`` returns zero rows with HTTP 200.
* COD REST: Hill order with spaces, ``Cl6 Li3 Y``; carbon first, hydrogen second: ``C Ca O3``.
* Literature search (OpenAlex) is a plain string match: ``Li3YCl6`` has 155 title/abstract hits,
  ``YLi3Cl6``, ``Cl6Li3Y`` and ``Li3Cl6Y`` have none. pymatgen's ``reduced_formula`` is not the
  literature spelling for every compound (``InCuSe2``, ``Li10Ge(PS6)2``); its ``iupac_formula``
  order reproduced the literature string for all eight compounds.
* Free-text names (NEMAD ``Material_Name``, COD ``- As2 Fe2 La2 O2 -``) are unreduced, carry refined
  occupancies or unicode subscripts, and can only be compared as atomic fractions.
"""
from __future__ import annotations

import re

from pymatgen.core import Composition, Element

FormulaLike = str | Composition

_TOKEN = re.compile(r"([A-Z][a-z]?)([\d.]*)$")
_ELEMENT_TOKEN = re.compile(r"[A-Z][a-z]?[\d.]*")
_FORMULA_TOKEN = re.compile(r"(?:[A-Z][a-z]?[\d.]*){2,}")
_SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_NON_STOICHIOMETRY_MARKS = ("−δ", "-δ", "+δ", "±δ", "δ")


def plain_composition(formula: FormulaLike) -> Composition:
    """Composition over plain elements, from a formula string or a (possibly decorated) Composition.

    Raises ``ValueError`` for anything that is not a formula of real elements. pymatgen itself turns an
    unknown symbol into a placeholder species (``Xx2O3`` parses), which would then be sent to the
    databases as if it were chemistry.
    """
    try:
        comp = (formula if isinstance(formula, Composition) else Composition(formula)).element_composition
    except Exception as exc:  # noqa: BLE001 - pymatgen raises several types for malformed formulas
        raise ValueError(f"not a chemical formula: {formula!r}") from exc
    if len(comp) == 0 or comp.num_atoms <= 0 or not all(isinstance(el, Element) for el in comp):
        raise ValueError(f"not a chemical formula: {formula!r}")
    return comp


def _amount(x: float) -> str:
    """Subscript text: nothing for 1, an integer where the amount is integral, otherwise the shortest decimal."""
    if abs(x - 1) < 1e-8:
        return ""
    if abs(x - round(x)) < 1e-8:
        return str(int(round(x)))
    return f"{x:g}"


def optimade_reduced(formula: FormulaLike) -> str:
    """OPTIMADE ``chemical_formula_reduced``: reduced, elements alphabetical, no ``1``.

    ``Li3YCl6`` -> ``Cl6Li3Y``. This is the key of Alexandria, of PubChem's formula search and of the
    two offline lists (MC3D, UCI SuperCon).
    """
    comp = plain_composition(formula).reduced_composition
    return "".join(f"{el}{_amount(comp[el])}" for el in sorted(e.symbol for e in comp))


def hill_spaced(formula: FormulaLike) -> str:
    """Hill order, space separated, no ``1``: the form the COD REST ``formula=`` parameter matches.

    ``Li3YCl6`` -> ``Cl6 Li3 Y``; with carbon present carbon comes first and hydrogen second
    (``CaCO3`` -> ``C Ca O3``), otherwise all elements are alphabetical.
    """
    comp = plain_composition(formula).reduced_composition
    symbols = sorted(e.symbol for e in comp)
    if "C" in symbols:
        rest = [s for s in symbols if s not in ("C", "H")]
        symbols = ["C"] + (["H"] if "H" in symbols else []) + rest
    return " ".join(f"{el}{_amount(comp[el])}" for el in symbols)


def iupac_compact(formula: FormulaLike) -> str:
    """Literature-style element order (pymatgen ``iupac_formula``) without spaces and ``1``.

    ``InCuSe2`` -> ``CuInSe2``; ``Li10Ge(PS6)2`` -> ``Li10GeP2S12``; ``LaOFeAs`` -> ``LaFeAsO``.
    """
    comp = plain_composition(formula).reduced_composition
    parts = []
    for token in comp.iupac_formula.split():
        match = _TOKEN.match(token)
        if match is None:  # pymatgen always emits "<symbol><amount>" tokens; keep anything else verbatim
            parts.append(token)
            continue
        parts.append(match.group(1) + ("" if match.group(2) in ("", "1") else match.group(2)))
    return "".join(parts)


# Central atoms of common oxyanions and the oxygen counts of their usual groups (SO4, SO3, PO4, CO3, ...).
OXYANION_GROUPS: dict[str, tuple[int, ...]] = {
    "S": (4, 3), "Se": (4, 3), "Te": (3,), "P": (4,), "As": (4,), "V": (4,), "Cr": (4,), "Mo": (4,),
    "W": (4,), "Si": (4,), "Ge": (4,), "B": (3,), "C": (3,), "N": (3,), "Cl": (4,), "Br": (3,), "I": (3,),
}


def oxyanion_spellings(formula: FormulaLike) -> list[str]:
    """Spellings that write one oxyanion as a group, the way chemists write salts and oxysalts.

    A reduced formula hides the group: the terbium oxysulfate ``Tb2O2SO4`` reduces to ``Tb2SO6``, and a
    literature search for ``Tb2SO6`` finds nothing although the compound is well known. Only one central
    atom per formula unit is written as a group (``Tb2O2SO4``, ``LiFePO4``, ``CaCO3``); groups that
    would need parentheses are skipped (see :func:`search_variants`). Remaining oxygen is written as
    oxide between the cations and the group.
    """
    comp = plain_composition(formula).reduced_composition
    amounts = {el.symbol: float(n) for el, n in comp.items()}
    n_oxygen = amounts.get("O", 0.0)
    if n_oxygen <= 0 or any(abs(n - round(n)) > 1e-8 for n in amounts.values()):
        return []
    out: list[str] = []
    for centre, group_sizes in OXYANION_GROUPS.items():
        if amounts.get(centre) != 1.0:
            continue
        others = {el: n for el, n in amounts.items() if el not in (centre, "O")}
        if not others:
            continue
        cations = "".join(_TOKEN.match(t).group(1) + ("" if _TOKEN.match(t).group(2) in ("", "1") else _TOKEN.match(t).group(2))
                          for t in Composition(others).iupac_formula.split())   # not reduced: Tb2 stays Tb2
        for size in group_sizes:
            rest = int(round(n_oxygen)) - size
            if rest < 0:
                continue
            oxide = "" if rest == 0 else ("O" if rest == 1 else f"O{rest}")
            text = f"{cations}{oxide}{centre}O{size}"
            if text not in out:
                out.append(text)
    return out


def search_variants(formula: FormulaLike) -> list[str]:
    """Spellings to OR together in a literature string search, most literature-like first.

    IUPAC order, pymatgen's reduced formula, Hill order and alphabetical order, then oxyanion group
    spellings (``Tb2SO6`` -> ``Tb2O2SO4``), without duplicates. Spellings with parentheses are
    dropped: the search tokeniser splits at them and returns noise (``LiFe(PO4)`` matches "Life-PO4
    batteries").
    """
    comp = plain_composition(formula).reduced_composition
    candidates = [iupac_compact(comp), comp.reduced_formula, hill_spaced(comp).replace(" ", ""), optimade_reduced(comp)]
    candidates += oxyanion_spellings(comp)
    out: list[str] = []
    for text in candidates:
        if "(" not in text and text not in out:
            out.append(text)
    return out


def fractions(formula: FormulaLike) -> dict[str, float]:
    """Atomic fractions per element symbol (they sum to 1)."""
    comp = plain_composition(formula)
    return {el.symbol: float(amount) for el, amount in comp.fractional_composition.items()}


def composition_distance(a: FormulaLike, b: FormulaLike) -> float:
    """Largest difference in atomic fraction over all elements of either composition.

    An element missing from one side counts as fraction zero there, so compositions over different
    element sets are far apart rather than incomparable. ``LaFeAsO`` and ``LaFeAsO0.85`` are 0.029
    apart; ``CuInSe2`` and ``Cu0.98In0.98Se2`` are 0.005 apart.
    """
    fa, fb = fractions(a), fractions(b)
    return max(abs(fa.get(el, 0.0) - fb.get(el, 0.0)) for el in set(fa) | set(fb))


def same_composition(a: FormulaLike, b: FormulaLike, tol: float = 0.02) -> bool:
    """True when both have the same elements and every atomic fraction differs by less than ``tol``.

    The default 0.02 treats refined occupancies (``Cu0.98 In0.98 Se2``) and unreduced cells
    (``As2 Fe2 La2 O2``) as the same compound and keeps ``LaFeAsO0.85`` distinct. It is a judgement
    call, not a fitted value.
    """
    fa, fb = fractions(a), fractions(b)
    if set(fa) != set(fb):
        return False
    return max(abs(fa[el] - fb[el]) for el in fa) < tol


def parse_loose(name: str | None) -> Composition | None:
    """Composition of a free-text material name, or None when no formula can be read from it.

    Handles the COD list form (``- Fe Li O4 P -``, every token one element) and literature names
    (``MgB₂``, ``Bulk MgB2``, ``SrTiO3−δ``, ``n-doped SrTiO3``), where the first token that looks like
    a formula of at least two elements is taken. Known limits: composite names such as
    ``AZO/SrTiO3 (2.0 wt% SrTiO3)`` and isotope notation such as ``Mg11B2`` are misread.
    """
    if not name:
        return None
    text = name.translate(_SUBSCRIPTS).strip().strip("-").strip()
    for mark in _NON_STOICHIOMETRY_MARKS:
        text = text.replace(mark, "")
    tokens = text.split()
    if tokens and all(_ELEMENT_TOKEN.fullmatch(t) for t in tokens):
        candidates = ["".join(tokens)]
    else:
        stripped = (t.strip("(),;:") for t in tokens)
        candidates = [t for t in stripped if _FORMULA_TOKEN.fullmatch(t)][:1]
    for candidate in candidates:
        try:
            return plain_composition(candidate)
        except ValueError:   # a capitalised word that is not made of element symbols
            continue
    return None
