"""The orbit arm: symmetry-aware partial substitution.

Where the ionic arm replaces a species everywhere, this arm replaces it on part of its sites only, and
chooses that part by symmetry so that the result is an ordered structure with as much symmetry as possible
(the "SAPS" idea that produced 232,477 of the 381,000 hull entries of GNoME, see ``research/literature``).
One attempt:

1. draw an oxidation-state-decorated parent and one of its species;
2. if the species occupies several Wyckoff orbits, replace one of them (three times in four) or a larger
   proper subset in the parent cell; if it occupies a single orbit, build a supercell of index 2 to 4,
   replace one "seed" site (which breaks the symmetry and splits the remaining sites into new orbits)
   and, half of the time, one further of those orbits;
3. draw the replacement from the Hautier conditional probabilities ``P(new | old)^(1/T)``, restricted to
   elements the parent does not contain. A replacement of equal charge is accepted as it is. One of
   different charge is accepted only together with a compensating replacement on one other orbit that
   restores neutrality (2 Ti4+ -> Fe3+ + Ta5+ gives the double perovskites; O2- -> F- is balanced by
   reducing a cation). The compensating species may be a new element or another oxidation state of the
   element it replaces, and must itself be a likely substitution (``P >= 0.005``, the threshold of the
   research script): because its charge is dictated, it would otherwise often be the only, absurd, option;
4. rescale the cell with the site-additive volume predictor (which, unlike pymatgen's, is valid for
   partial substitution) and return the plain-element canonical primitive cell.

Two restrictions on top of the substitution probabilities, both measured on 3,000 draws from real parents:

* hydrogen takes no part, neither as the replaced nor as the incoming species: a proton sits inside the
  electron cloud of its anion (OH-, H2O, NH4+) and not on a lattice site that another cation could
  take. Of 40 candidates with a hydrogen swap, 3 passed the distance gates;
* the incoming ion may be at most twice as large as the one it replaces (crystal radii). Most of the
  framework stays as it is in a partial substitution, so Ba2+ does not fit where B3+ or C4+ was: of 60
  such candidates 26 passed the gates, against 97 percent of those with a radius misfit below 0.5.

Caveat carried by the flag ``partial_substitution_of_similar_ions``: when the incoming and the remaining
ion have the same charge and radii within 15 percent, nature usually mixes them at random on the shared
sites. The ordered structure proposed here is then at best an approximant of a solid solution that may
already be known. This is the documented main failure of published discovery claims, and no check in
this program can rule it out.
"""
from __future__ import annotations

import logging
import math
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Iterable, Sequence

import numpy as np
from pymatgen.core import DummySpecies, Element, Species, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from ..chem import average_oxidation_states
from ..config import DEFAULT_EXCLUDED_ELEMENTS
from ..types import MAX_SITES, Candidate
from ..volume import ionic_radius, predict_volume
from . import build_candidate
from .ionic import SubstitutionSampler, conditional_probability, in_table
from .templates import row_prototype

logger = logging.getLogger(__name__)

SIMILAR_IONS_FLAG = "partial_substitution_of_similar_ions"
SIMILAR_RADIUS_TOLERANCE = 0.15   # relative radius difference below which two equal-charge ions count as similar
MAX_SUPERCELL_INDEX = 4
SINGLE_ORBIT_PROBABILITY = 0.75   # several orbits: share of attempts that replace exactly one of them
SEED_ONLY_PROBABILITY = 0.5       # supercell: share of attempts that replace the seed site alone
MIN_COMPENSATION_PROBABILITY = 5e-3   # P(new | old) at temperature 1 below which a compensation is not offered
NOT_SUBSTITUTED = frozenset({"H"})    # elements that are neither replaced nor introduced (see the module docstring)
MAX_RADIUS_MISFIT = 1.0               # largest (r_new - r_old) / r_old of a partial replacement
# Marks the seed site while the orbits of a supercell are worked out, so that the splitting of the other
# sites does not depend on which replacement is drawn afterwards.
_SEED_MARKER = DummySpecies("X")


@dataclass(frozen=True)
class Orbit:
    """One set of symmetry-equivalent sites of a cell.

    ``wyckoff`` is pymatgen's label: the number of sites of the orbit in this cell followed by the Wyckoff
    letter, so the count refers to the cell that was analysed (primitive cells give ``1a`` where the
    conventional setting of a face-centred group says ``4a``).
    """

    indices: tuple[int, ...]
    specie: Any
    wyckoff: str


def wyckoff_orbits(structure: Structure, symprec: float = 0.1) -> tuple[int, list[Orbit]]:
    """Space group number and symmetry orbits of ``structure``, ordered by their first site index.

    Sites with different species, or the same element in different oxidation states, are never equivalent.
    Raises whatever spglib raises on a cell it cannot analyse.
    """
    analyzer = SpacegroupAnalyzer(structure, symprec=symprec)
    symmetrized = analyzer.get_symmetrized_structure()
    orbits = [Orbit(tuple(sorted(int(i) for i in indices)), structure[int(indices[0])].specie, str(label))
              for indices, label in zip(symmetrized.equivalent_indices, symmetrized.wyckoff_symbols)]
    return int(analyzer.get_space_group_number()), sorted(orbits, key=lambda orbit: orbit.indices[0])


@lru_cache(maxsize=None)
def supercell_matrices(index: int) -> tuple[tuple[tuple[int, int, int], ...], ...]:
    """All distinct superlattices of the given index as integer matrices, in a fixed order.

    The matrices are the upper-triangular Hermite normal forms ``[[a, b, d], [0, c, e], [0, 0, f]]`` with
    ``a * c * f == index``. Upper-triangular is required because pymatgen's ``make_supercell`` reads the
    rows as the new lattice vectors: with the lower-triangular form several matrices describe the same
    lattice and others are lost (the rock-salt-ordered double perovskite cell ``[[1, 0, 1], [0, 1, 1],
    [0, 0, 2]]`` was missing in the research). There are 7, 13 and 35 matrices of index 2, 3 and 4.
    """
    if index < 1:
        raise ValueError("the supercell index must be positive")
    matrices = []
    for a in range(1, index + 1):
        if index % a:
            continue
        for c in range(1, index // a + 1):
            if (index // a) % c:
                continue
            f = index // a // c
            matrices.extend(((a, b, d), (0, c, e), (0, 0, f))
                            for b in range(c) for d in range(f) for e in range(f))
    return tuple(matrices)


def radius_misfit(host: Species, guest: Species) -> float | None:
    """``|r_guest - r_host| / r_host``, or None when a radius is missing.

    Ionic radii (coordination VI crystal radii) are compared when both species have one; otherwise the
    atomic radii of the two elements.
    """
    r_host, r_guest = ionic_radius(host), ionic_radius(guest)
    if r_host is None or r_guest is None:
        r_host, r_guest = Element(host.symbol).atomic_radius, Element(guest.symbol).atomic_radius
    if not r_host or not r_guest:
        return None
    return abs(float(r_guest) - float(r_host)) / float(r_host)


def similar_ions(host: Species, guest: Species, tolerance: float = SIMILAR_RADIUS_TOLERANCE) -> bool:
    """True when two ions have the same charge and radii within ``tolerance`` (relative to the host)."""
    if host.oxi_state != guest.oxi_state:
        return False
    misfit = radius_misfit(host, guest)
    return misfit is not None and misfit <= tolerance


def fits(host: Species, guest: Species) -> bool:
    """False when ``guest`` is more than twice as large as ``host`` (unknown radii count as fitting)."""
    misfit = radius_misfit(host, guest)
    return misfit is None or misfit <= MAX_RADIUS_MISFIT


class _SymmetryFailure(Exception):
    """spglib could not analyse a cell; the attempt ends with the outcome ``symmetry_failed``."""


def _labels(orbits: Sequence[Orbit]) -> str:
    return ("orbit " if len(orbits) == 1 else "orbits ") + "+".join(orbit.wyckoff for orbit in orbits)


class OrbitSubstitutionGenerator:
    """Partial substitution on Wyckoff orbits of a parent drawn from a :class:`TemplatePool`.

    ``sample`` makes one attempt and returns a ``Candidate`` or None. ``stats`` counts the outcomes:
    ``ok``; ``parent_not_decorated``, ``species_outside_model`` (parents the element arm takes instead);
    ``excluded_element_in_parent`` (a partial substitution would keep it); ``too_many_elements`` (the
    parent already has ``max_elements`` elements and a partial substitution adds one);
    ``symmetry_failed``; ``no_partial_site`` (every species sits on one orbit and no supercell fits in
    ``max_sites``, or nothing may replace any species); ``no_neutral_substitution`` (no accepted draw in
    ``max_tries``); ``not_neutral`` (an internal check that should never trigger); ``too_many_sites``;
    ``parent_unavailable``; ``error``.

    Candidate fields: ``substitution`` holds one entry for the replaced sites and, for a replacement of
    different charge, a second one for the compensation, each saying which orbits and how many of the
    species' sites; ``log_prob`` is the sum of ``ln P(new | old)`` at temperature 1 over those entries,
    rounded to 10 decimals (unchanged species do not contribute, so it is not on the scale of the ionic
    arm's value);
    ``oxidation_states`` are element averages; ``meta`` has ``route`` (``"wyckoff"`` or ``"supercell"``),
    ``supercell_matrix`` (rows are the new lattice vectors; None for the wyckoff route),
    ``supercell_index``, ``parent_spacegroup``, ``replaced_fraction`` (of the chosen species' sites),
    ``aliovalent``, ``decoration``, ``temperature``, ``volume_method`` and ``volume_ratio`` (per atom,
    relative to the parent).
    """

    name = "orbit"
    _LOUD_ERRORS = 5   # unexpected errors reported at warning level before the log goes quiet

    def __init__(self, pool: Any, temperature: float = 1.5,
                 exclude_elements: Iterable[str] = DEFAULT_EXCLUDED_ELEMENTS, max_sites: int = MAX_SITES,
                 max_elements: int = 5, max_tries: int = 50, max_supercell_index: int = MAX_SUPERCELL_INDEX,
                 symprec: float = 0.1) -> None:
        self.pool = pool
        self.sampler = SubstitutionSampler(temperature, exclude_elements)
        self.max_sites = int(max_sites)
        self.max_elements = int(max_elements)
        self.max_tries = int(max_tries)
        self.max_supercell_index = int(max_supercell_index)
        self.symprec = float(symprec)
        self.stats: Counter[str] = Counter()

    @property
    def temperature(self) -> float:
        return self.sampler.temperature

    def sample(self, rng: np.random.Generator) -> Candidate | None:
        """One attempt; never raises (an unexpected error is logged and counted as ``"error"``)."""
        try:
            candidate, outcome = self._attempt(rng)
        except LookupError as exc:   # the pool could not supply the drawn parent
            logger.debug("orbit arm: %s", exc)
            candidate, outcome = None, "parent_unavailable"
        except Exception as exc:
            level = logging.WARNING if self.stats["error"] < self._LOUD_ERRORS else logging.DEBUG
            logger.log(level, "orbit arm attempt failed: %s: %s", type(exc).__name__, exc)
            candidate, outcome = None, "error"
        self.stats[outcome] += 1
        return candidate

    # ------------------------------------------------------------------------------------------ pieces
    def _orbits(self, structure: Structure) -> tuple[int, list[Orbit]]:
        """:func:`wyckoff_orbits` at this generator's tolerance; any failure becomes ``_SymmetryFailure``."""
        try:
            return wyckoff_orbits(structure, self.symprec)
        except Exception as exc:
            raise _SymmetryFailure(f"{type(exc).__name__}: {exc}") from exc

    def _supercell_indices(self, n_sites: int) -> list[int]:
        """Supercell indices that keep the cell within the site limit."""
        return [k for k in range(2, self.max_supercell_index + 1) if k * n_sites <= self.max_sites]

    def _replacements(self, target: Species, present: frozenset[str]) -> tuple[tuple[Species, ...], np.ndarray]:
        """Species that may replace ``target`` on part of its sites, with probabilities that sum to one.

        Same charge sign (the sampler's rule), an element new to the parent, not hydrogen, and not more
        than twice the size of ``target``.
        """
        if target.symbol in NOT_SUBSTITUTED:
            return (), np.zeros(0)
        species, probabilities = self.sampler.candidates(target)
        keep = [i for i, specie in enumerate(species)
                if specie.symbol not in present and specie.symbol not in NOT_SUBSTITUTED and fits(target, specie)]
        if not keep:
            return (), np.zeros(0)
        weights = probabilities[keep]
        total = float(weights.sum())
        if not total > 0:
            return (), np.zeros(0)
        return tuple(species[i] for i in keep), weights / total

    def _compensations(self, orbits: Sequence[Orbit], taken: frozenset[int], excess: float,
                       present: frozenset[str]) -> list[tuple[Orbit, Species, float]]:
        """Every single-orbit replacement that removes ``excess`` charge, with its sampling weight.

        ``present`` holds the elements of the parent and of the primary replacement. The compensating
        species must have the charge that balances the cell exactly, keep the sign of the species it
        replaces, be either a new element or another oxidation state of the same element, and have a
        conditional probability of at least ``MIN_COMPENSATION_PROBABILITY``. Hydrogen is left alone,
        and the size limit of the primary replacement applies here too.
        """
        options = []
        for orbit in orbits:
            if taken.intersection(orbit.indices) or orbit.specie.symbol in NOT_SUBSTITUTED:
                continue
            old = orbit.specie
            wanted = old.oxi_state - excess / len(orbit.indices)
            if abs(wanted - round(wanted)) > 1e-9 or wanted * old.oxi_state <= 0:
                continue
            species, probabilities = self.sampler.candidates(old)
            for specie, probability in zip(species, probabilities):
                if abs(specie.oxi_state - wanted) > 1e-9:
                    continue
                if specie.symbol in NOT_SUBSTITUTED or (specie.symbol != old.symbol and specie.symbol in present):
                    continue
                if len(present | {specie.symbol}) > self.max_elements:
                    continue
                if conditional_probability(specie, old) < MIN_COMPENSATION_PROBABILITY or not fits(old, specie):
                    continue
                options.append((orbit, specie, float(probability)))
        return options

    def _choose_sites(self, parent: Structure, target: Species, target_orbits: Sequence[Orbit],
                      orbits: Sequence[Orbit], rng: np.random.Generator
                      ) -> tuple[Structure, list[Orbit], list[Orbit], tuple[tuple[int, int, int], ...] | None]:
        """The cell to work in, all its orbits, the orbits to replace, and the supercell matrix (or None).

        Several orbits: one of them, or (one time in four, when there are at least three) a larger proper
        subset, in the parent cell. One orbit: a supercell (index drawn uniformly among those that fit,
        then a matrix of that index), the seed site, and half of the time one of the orbits into which
        the seed splits the other sites, as long as at least one site of the species stays unreplaced.
        """
        if len(target_orbits) >= 2:
            count = 1
            if len(target_orbits) >= 3 and rng.random() >= SINGLE_ORBIT_PROBABILITY:
                count = 2 + int(rng.integers(len(target_orbits) - 2))
            picks = sorted(int(i) for i in rng.choice(len(target_orbits), size=count, replace=False))
            return parent, list(orbits), [target_orbits[i] for i in picks], None

        indices = self._supercell_indices(len(parent))
        matrices = supercell_matrices(indices[int(rng.integers(len(indices)))])
        matrix = matrices[int(rng.integers(len(matrices)))]
        cell = parent.copy()
        cell.make_supercell(np.array(matrix))
        seed = next(i for i, site in enumerate(cell) if site.specie == target)
        marked = cell.copy()
        marked.replace(seed, _SEED_MARKER)
        _, broken = self._orbits(marked)
        seed_orbit = next(orbit for orbit in broken if orbit.indices == (seed,))
        others = [orbit for orbit in broken if orbit.specie == target]
        replaced = [seed_orbit]
        if len(others) >= 2 and rng.random() >= SEED_ONLY_PROBABILITY:
            replaced.append(others[int(rng.integers(len(others)))])
        return cell, broken, replaced, matrix

    # ----------------------------------------------------------------------------------------- attempt
    def _attempt(self, rng: np.random.Generator) -> tuple[Candidate | None, str]:
        row = self.pool.sample_row(rng)
        template_id = row["material_id"]
        parent, decoration = self.pool.get_decorated(template_id)
        if parent is None:
            return None, "parent_not_decorated"
        species = sorted(parent.composition.elements, key=str)
        if not all(in_table(specie) for specie in species):
            return None, "species_outside_model"
        present = frozenset(specie.symbol for specie in species)
        if present & self.sampler.exclude:
            return None, "excluded_element_in_parent"
        if len(present) >= self.max_elements:
            return None, "too_many_elements"
        try:
            return self._substitute(row, parent, decoration, species, present, rng)
        except _SymmetryFailure as exc:
            logger.debug("orbit arm: symmetry analysis for %s failed: %s", template_id, exc)
            return None, "symmetry_failed"

    def _substitute(self, row: dict[str, Any], parent: Structure, decoration: str, species: Sequence[Species],
                    present: frozenset[str], rng: np.random.Generator) -> tuple[Candidate | None, str]:
        """The attempt proper, for a parent that passed the cheap checks. May raise ``_SymmetryFailure``."""
        template_id = row["material_id"]
        spacegroup, orbits = self._orbits(parent)
        by_species = {specie: [orbit for orbit in orbits if orbit.specie == specie] for specie in species}
        can_enlarge = bool(self._supercell_indices(len(parent)))
        eligible = [specie for specie in species
                    if (len(by_species[specie]) >= 2 or can_enlarge) and self._replacements(specie, present)[0]]
        if not eligible:
            return None, "no_partial_site"
        target = eligible[int(rng.integers(len(eligible)))]
        cell, cell_orbits, replaced, matrix = self._choose_sites(parent, target, by_species[target], orbits, rng)
        primary = sorted(i for orbit in replaced for i in orbit.indices)
        n_target = sum(1 for site in cell if site.specie == target)

        choices, probabilities = self._replacements(target, present)
        compensation: tuple[Orbit, Species] | None = None
        for _ in range(self.max_tries):
            new = choices[int(rng.choice(len(choices), p=probabilities))]
            excess = len(primary) * (new.oxi_state - target.oxi_state)
            if abs(excess) < 1e-9:
                compensation = None
                break
            options = self._compensations(cell_orbits, frozenset(primary), excess, present | {new.symbol})
            if options:
                weights = np.array([weight for _, _, weight in options])
                orbit, specie, _ = options[int(rng.choice(len(options), p=weights / weights.sum()))]
                compensation = (orbit, specie)
                break
        else:
            return None, "no_neutral_substitution"

        substituted = cell.copy()
        for i in primary:
            substituted.replace(i, new)
        if compensation is not None:
            for i in compensation[0].indices:
                substituted.replace(i, compensation[1])
        if abs(substituted.charge) > 1e-6:   # cannot happen by construction; guards the invariant
            return None, "not_neutral"
        volume, radius_set = predict_volume(substituted, cell)
        substituted.scale_lattice(volume)

        where = "" if matrix is None else f" of a {len(cell) // len(parent)}x supercell"
        substitution = [{"from": str(target), "to": str(new),
                         "sites": f"{_labels(replaced)}{where} ({len(primary)} of {n_target} {target} sites)"}]
        log_prob = math.log(conditional_probability(new, target))
        if compensation is not None:
            orbit, specie = compensation
            n_old = sum(1 for site in cell if site.specie == orbit.specie)
            substitution.append({"from": str(orbit.specie), "to": str(specie),
                                 "sites": f"{_labels([orbit])}{where} ({len(orbit.indices)} of {n_old} "
                                          f"{orbit.specie} sites), charge compensation"})
            log_prob += math.log(conditional_probability(specie, orbit.specie))

        candidate = build_candidate(
            self.name, substituted, rng, max_sites=self.max_sites,
            template_id=template_id,
            template_formula=parent.composition.element_composition.reduced_formula,
            prototype=row_prototype(row),
            substitution=substitution,
            # pymatgen normalises the substitution table by a sum over a set, so the last digit of P
            # depends on the hash seed of the process; rounding keeps seeded runs identical
            log_prob=round(log_prob, 10),
            oxidation_states=average_oxidation_states(substituted),
            meta={
                "decoration": decoration,
                "temperature": self.temperature,
                "route": "wyckoff" if matrix is None else "supercell",
                "supercell_matrix": None if matrix is None else [list(vector) for vector in matrix],
                "supercell_index": len(cell) // len(parent),
                "parent_spacegroup": spacegroup,
                "replaced_fraction": round(len(primary) / n_target, 4),
                "aliovalent": compensation is not None,
                "volume_method": radius_set,
                "volume_ratio": round(volume / cell.volume, 4),
            },
            flags=[SIMILAR_IONS_FLAG] if similar_ions(target, new) else [],
        )
        if candidate is None:
            return None, "too_many_sites"
        return candidate, "ok"
