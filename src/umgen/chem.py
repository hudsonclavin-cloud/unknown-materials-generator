"""Chemistry toolbox shared by the generators, the plausibility gates and the novelty checks.

Everything here is a thin, defensive layer over pymatgen and spglib. The choices (tolerances, comparator,
decoration order) are the ones measured in ``research/toolbox`` on real Materials Project structures:

* Materials Project structures carry a ``magmom`` site property that makes
  ``Structure.get_primitive_structure()`` raise ``IndexError`` after a substitution, so structures are
  stripped on load (:func:`clean`).
* The 50-atom limit is counted on the primitive cell (:func:`canonical_cell`): 33 of 346 tested MP
  structures exceed 50 sites in the conventional cell while every primitive cell is within the limit.
* Oxidation states come from the bond-valence analyser first and an integer composition guess second
  (:func:`decorate`); this succeeds for 63 of 80 real structures (62 by bond valence, 1 by the guess) and
  for no intermetallic. The research counted 66 because it also accepted fractional guesses, which the
  species-level substitution model cannot use.
* Sameness is judged with ``ElementComparator`` (:data:`MATCHER`): with the default comparator a decorated
  and an undecorated copy of the same structure compare asymmetrically in pymatgen-core 2026.12.
"""
from __future__ import annotations

import logging
import os
import re
from collections import defaultdict
from functools import lru_cache
from typing import Sequence

from pymatgen.analysis.bond_valence import BVAnalyzer
from pymatgen.analysis.local_env import CovalentRadius
from pymatgen.analysis.structure_matcher import ElementComparator, StructureMatcher
from pymatgen.core import Composition, Lattice, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from .types import MAX_SITES

logger = logging.getLogger(__name__)

# spglib reports recoverable internal failures ("spglib: ssm_get_exact_positions failed.") straight to the
# C-level stderr, several lines per affected structure, which floods the log of a batch run. Its runtime
# switch is this environment variable (checked in spglib 2.8.0: only the value OFF silences it). A value
# set by the user wins.
os.environ.setdefault("SPGLIB_WARNING", "OFF")

# Elements that can act as the anion in a salt-like compound. A composition without any of them is
# treated as an intermetallic: no oxidation-state model applies (BVAnalyzer and the composition guess
# both failed on 6 of 6 intermetallics in the research set, or returned nonsense such as Al3+ Ni-).
ANION_FORMERS = frozenset(
    {"O", "F", "Cl", "Br", "I", "S", "Se", "N", "H", "Te", "P", "As", "C", "Sb", "Si", "B", "Ge"}
)

# Cheetham & Seshadri (Chem. Mater. 2024) recommend treating the rare earths plus Y, and Zr/Hf, as
# near-interchangeable when judging whether a predicted compound is new. All fifteen La-Lu symbols are
# mapped (the fourteen stable lanthanides and radioactive Pm, which never appears in candidates) plus Y.
# Sc is deliberately not included: its ionic radius is about 15 percent smaller than that of Lu.
RARE_EARTH_LIKE = frozenset(
    {"La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Y"}
)
_COLLAPSE = {**{sym: "La" for sym in RARE_EARTH_LIKE}, "Hf": "Zr"}
_LN_TOKEN = re.compile(r"La(?![a-z])")

_DEFAULT_COVALENT_RADIUS = 1.5  # A; only used for elements missing from the Cordero table (Z > 96)

# One matcher for every "is this the same structure" question. ElementComparator ignores oxidation-state
# decoration; attempt_supercell lets a non-primitive cell match its primitive parent (the one rattle
# failure in the research set, a 24-site non-primitive MP cell, is fixed by it).
MATCHER = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5, primitive_cell=True, scale=True,
                           attempt_supercell=True, comparator=ElementComparator())


# --------------------------------------------------------------------------------------------- radii
def covalent_radius(symbol: str) -> float:
    """Cordero covalent radius in A (pymatgen's table), with a generic 1.5 A for elements it lacks."""
    return float(CovalentRadius.radius.get(symbol, _DEFAULT_COVALENT_RADIUS))


# ------------------------------------------------------------------------------------------ cleaning
def strip_site_properties(structure: Structure) -> Structure:
    """Copy of ``structure`` without site properties and labels; species (and oxidation states) are kept."""
    return Structure(Lattice(structure.lattice.matrix), [site.species for site in structure],
                     structure.frac_coords, coords_are_cartesian=False)


def clean(structure: Structure) -> Structure:
    """Copy of ``structure`` as plain elements: no site properties, labels, oxidation states or charge.

    This is the form every ``Candidate.structure`` has. The input is not modified.
    """
    species = []
    for site in structure:
        comp = site.species.element_composition
        if len(comp) == 1 and abs(next(iter(comp.values())) - 1.0) < 1e-8:
            species.append(next(iter(comp.keys())))
        else:  # disordered site: keep the occupancies, drop the oxidation states
            species.append({el: amt for el, amt in comp.items()})
    return Structure(Lattice(structure.lattice.matrix), species, structure.frac_coords,
                     coords_are_cartesian=False)


# ------------------------------------------------------------------------------------------ symmetry
def spacegroup_number(structure: Structure, symprec: float = 0.1) -> int | None:
    """International space group number, or None when spglib cannot analyse the cell.

    The default tolerance of 0.1 A is the one the Materials Project uses for its ``symmetry`` field, so
    labels computed here agree with the ones stored in the index.
    """
    try:
        return int(SpacegroupAnalyzer(structure, symprec=symprec).get_space_group_number())
    except Exception as exc:  # spglib raises several unrelated exception types on degenerate cells
        logger.debug("space group detection failed: %s", exc)
        return None


def canonical_cell(structure: Structure, max_sites: int | None = MAX_SITES, *, symprec: float = 0.01,
                   primitive_tolerance: float = 0.25) -> Structure | None:
    """Primitive cell with sites sorted by electronegativity; None when it has more than ``max_sites`` sites.

    Two reductions are tried and the smaller cell wins: spglib's primitive standard cell at ``symprec`` and
    pymatgen's translation search at ``primitive_tolerance`` (which also reduces slightly distorted cells:
    the two disagreed on 3 of 346 MP structures). Site properties are dropped (see the module docstring);
    species, including any oxidation states, are kept, so pass a :func:`clean` structure to obtain the cell
    of the plain-element structure. ``max_sites=None`` disables the limit.
    """
    base = strip_site_properties(structure)
    cells = []
    try:
        cells.append(SpacegroupAnalyzer(base, symprec=symprec).get_primitive_standard_structure())
    except Exception as exc:
        logger.debug("spglib primitive cell failed: %s", exc)
    try:
        cells.append(base.get_primitive_structure(tolerance=primitive_tolerance))
    except Exception as exc:
        logger.debug("pymatgen primitive cell failed: %s", exc)
    cells = [c for c in cells if c is not None and len(c) > 0]
    best = min(cells, key=len) if cells else base  # min() keeps the first (spglib) cell on a tie
    best = strip_site_properties(best).get_sorted_structure()
    if max_sites is not None and len(best) > max_sites:
        return None
    return best


def prototype_label(structure: Structure, symprec: float = 0.1) -> str:
    """Structure-type label ``"<anonymous formula>_<space group number>"``, e.g. ``"ABC3_221"``.

    Matches the key built from a Materials Project row (``formula_anonymous`` and the symmetry number, both
    of which MP derives the same way). The space group part is 0 when symmetry detection fails.
    """
    plain = clean(structure)
    number = spacegroup_number(plain, symprec=symprec)
    return f"{plain.composition.anonymized_formula}_{number or 0}"


# -------------------------------------------------------------------------------------- oxidation states
def is_intermetallic(composition: Composition) -> bool:
    """True when the composition contains no element that can act as an anion (see ``ANION_FORMERS``)."""
    return not any(el.symbol in ANION_FORMERS for el in Composition(composition).elements)


def decorate(structure: Structure) -> tuple[Structure | None, str]:
    """Assign oxidation states. Returns ``(decorated copy | None, method)``.

    ``method`` is ``"bva"`` (bond-valence analysis: site resolved, integer, handles mixed valence),
    ``"guess"`` (pymatgen's composition-level guess, accepted only when every element gets a non-zero
    integer state), ``"intermetallic"`` (no anion former, nothing attempted) or ``"failed"``.
    The decorated copy has the same sites in the same order, no site properties, and zero net charge.
    """
    base = clean(structure)
    if not base.is_ordered:
        return None, "failed"
    if is_intermetallic(base.composition):
        return None, "intermetallic"
    try:
        decorated = BVAnalyzer().get_oxi_state_decorated_structure(base)
        if abs(decorated.charge) < 1e-6:
            return strip_site_properties(decorated), "bva"
    except Exception as exc:  # ValueError for "cannot assign" and for elements without BV parameters
        logger.debug("BVAnalyzer failed for %s: %s", base.composition.reduced_formula, exc)
    try:
        guesses = base.composition.oxi_state_guesses()
    except Exception as exc:
        logger.debug("oxidation-state guess failed for %s: %s", base.composition.reduced_formula, exc)
        guesses = ()
    if guesses:
        states = guesses[0]
        integer = all(abs(v - round(v)) < 1e-6 for v in states.values())
        nonzero = all(abs(v) > 0.5 for v in states.values())
        if integer and nonzero:
            decorated = base.copy()
            decorated.add_oxidation_state_by_element({el: int(round(v)) for el, v in states.items()})
            if abs(decorated.charge) < 1e-6:
                return strip_site_properties(decorated), "guess"
    return None, "failed"


def average_oxidation_states(decorated: Structure) -> dict[str, float]:
    """Mean oxidation state per element symbol of a decorated structure (fractional for mixed valence)."""
    sums: dict[str, float] = defaultdict(float)
    counts: dict[str, float] = defaultdict(float)
    for site in decorated:
        for specie, amount in site.species.items():
            sums[specie.symbol] += float(getattr(specie, "oxi_state", 0.0) or 0.0) * amount
            counts[specie.symbol] += amount
    return {sym: sums[sym] / counts[sym] for sym in sorted(sums)}


# ------------------------------------------------------------------------------------------- sameness
def same_structure(a: Structure, b: Structure) -> bool:
    """True when the two structures are the same compound in the same structure type.

    Oxidation-state decoration and cell choice are ignored. Different reduced formulas never match. A
    failure inside the matcher counts as "not the same" so that a pathological cell cannot stop a run.
    """
    try:
        if a.composition.element_composition.reduced_formula != b.composition.element_composition.reduced_formula:
            return False
        return bool(MATCHER.fit(a, b))
    except Exception as exc:
        logger.debug("structure match failed: %s", exc)
        return False


def dedupe(structures: Sequence[Structure]) -> list[list[int]]:
    """Group equal structures. Returns lists of indices into ``structures``.

    Structures are bucketed by reduced formula first and compared with :func:`same_structure` against the
    first member of each existing group. Groups are ordered by their first index and indices inside a
    group ascend, so ``[g[0] for g in dedupe(xs)]`` keeps the first occurrence of every distinct structure.
    """
    by_formula: dict[str, list[list[int]]] = defaultdict(list)
    for i, structure in enumerate(structures):
        formula = structure.composition.element_composition.reduced_formula
        for group in by_formula[formula]:
            if same_structure(structures[group[0]], structure):
                group.append(i)
                break
        else:
            by_formula[formula].append([i])
    return sorted((g for groups in by_formula.values() for g in groups), key=lambda g: g[0])


# ------------------------------------------------------------------------------------ chemical cousins
@lru_cache(maxsize=262144)
def collapse_formula(formula: str) -> str:
    """Reduced formula with chemically near-identical elements merged onto one label.

    The rare earths La-Lu and Y become ``"Ln"`` and Hf becomes ``"Zr"``; amounts of merged elements are
    added before the formula is reduced. ``"GdFeO3"`` and ``"LaFeO3"`` both give ``"LnFeO3"``,
    ``"Y3Al5O12"`` gives ``"Ln3Al5O12"``, ``"HfO2"`` gives ``"ZrO2"``, ``"LaYO3"`` gives ``"Ln2O3"``.
    Two different formulas with the same collapsed formula are chemical cousins: a candidate whose cousin
    is a known compound is far more likely to be an unreported member of a known family (or a point of a
    known solid solution) than a new structure type. Raises ``ValueError`` for an unparsable formula.
    """
    try:
        comp = Composition(formula).element_composition
    except Exception as exc:
        raise ValueError(f"cannot parse formula {formula!r}: {exc}") from exc
    if len(comp) == 0:
        raise ValueError(f"empty formula {formula!r}")
    merged: dict[str, float] = defaultdict(float)
    for el, amount in comp.items():
        merged[_COLLAPSE.get(el.symbol, el.symbol)] += amount
    return _LN_TOKEN.sub("Ln", Composition(merged).reduced_formula)

