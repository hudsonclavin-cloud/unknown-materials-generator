"""The ionic arm: whole-species substitution into known structure types.

Every species of an oxidation-state-decorated parent is replaced by a species drawn from the data-mined
substitution model of Hautier et al. (Inorg. Chem. 2011) as shipped with pymatgen (230 species of 90
elements; anions are only F-, Cl-, Br-, I-, O2-, S2-, Se2- and N3-). The draw for one parent species is

    P(new | old) ^ (1 / temperature)        over the species with the same sign of charge,

and a joint draw is accepted when the new species are chemically distinct, at least one species changed
and the cell is charge neutral. Because only the sign of the charge is fixed, aliovalent coupled swaps such
as Sr2+ Ti4+ -> K+ Ta5+ appear whenever the stoichiometry lets them balance.

This is the most productive known strategy per energy evaluation (about 9 percent of such substitutions
are stable in DFT against 1.4 percent for random enumeration, see ``research/literature``), and by
construction it cannot produce a new structure type.
"""
from __future__ import annotations

import logging
import math
from collections import Counter
from functools import lru_cache
from typing import Any, Iterable, Sequence

import numpy as np
from pymatgen.analysis.structure_prediction.substitution_probability import SubstitutionProbability
from pymatgen.core import Composition, Species

from ..chem import average_oxidation_states
from ..config import DEFAULT_EXCLUDED_ELEMENTS
from ..types import MAX_SITES, Candidate
from ..volume import predict_volume
from . import build_candidate
from .templates import row_prototype

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def substitution_model() -> SubstitutionProbability:
    """The Hautier substitution-probability model (pymatgen ``lambda.json``, alpha = -5), loaded once."""
    return SubstitutionProbability()


@lru_cache(maxsize=1)
def species_table() -> tuple[Species, ...]:
    """All species of the model in a fixed order (the model stores a set; sampling needs a stable order)."""
    return tuple(sorted(substitution_model().species, key=str))


def in_table(specie: Any) -> bool:
    """Whether the model knows this species. Species outside it make the model raise ZeroDivisionError."""
    return specie in substitution_model().species


def conditional_probability(new: Species, old: Species) -> float:
    """P(new | old): probability that ``new`` occupies, in some compound, the site ``old`` occupies in another."""
    return float(substitution_model().cond_prob(new, old))


class SubstitutionSampler:
    """Seeded sampling of replacement species at a temperature, with an element exclusion list.

    Shared by the ionic arm (whole species) and the orbit arm (one Wyckoff orbit). ``temperature`` above 1
    flattens the distribution and explores less likely swaps; below 1 it concentrates on the likeliest.
    Excluded elements are never proposed, also not as "keep the old species".
    """

    def __init__(self, temperature: float = 1.0, exclude_elements: Iterable[str] = ()) -> None:
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = float(temperature)
        self.exclude = frozenset(exclude_elements)
        self._tables: dict[str, tuple[tuple[Species, ...], np.ndarray]] = {}

    def candidates(self, old: Species) -> tuple[tuple[Species, ...], np.ndarray]:
        """Replacement species for ``old`` (same charge sign, not excluded) and their sampling probabilities.

        The old species itself is included unless its element is excluded. Both sequences are empty when
        ``old`` is not in the model or nothing is allowed.
        """
        key = str(old)
        if key not in self._tables:
            species: tuple[Species, ...] = ()
            probabilities = np.zeros(0)
            if in_table(old):
                species = tuple(s for s in species_table()
                                if s.oxi_state * old.oxi_state > 0 and s.symbol not in self.exclude)
                if species:
                    weights = np.array([conditional_probability(s, old) for s in species]) ** (1.0 / self.temperature)
                    total = float(weights.sum())
                    if total > 0 and math.isfinite(total):
                        probabilities = weights / total
                    else:
                        species = ()
            self._tables[key] = (species, probabilities)
        return self._tables[key]

    def draw(self, old: Species, rng: np.random.Generator) -> Species | None:
        """One replacement for ``old`` (possibly ``old`` itself), or None when nothing is allowed."""
        species, probabilities = self.candidates(old)
        if not species:
            return None
        return species[int(rng.choice(len(species), p=probabilities))]

    @staticmethod
    def chemically_distinct(olds: Sequence[Species], news: Sequence[Species]) -> bool:
        """Reject joint draws that merge sublattices.

        No two parent species may end up as the same species, and two parent species of different elements
        may not end up as the same element. Two oxidation states of one parent element (a mixed-valence
        parent such as Fe3O4) may map to two states of one new element (Mn3O4) or to two elements (MgAl2O4).
        """
        if len(set(news)) < len(news):
            return False
        parent_of: dict[str, str] = {}
        for old, new in zip(olds, news):
            if parent_of.setdefault(new.symbol, old.symbol) != old.symbol:
                return False
        return True

    def sample_mapping(self, composition: Composition, rng: np.random.Generator, *, max_tries: int = 200,
                       max_elements: int | None = None) -> tuple[dict[Species, Species], float] | None:
        """One charge-neutral whole-species mapping for a decorated composition.

        Returns ``({old: new}, log_prob)`` with ``log_prob = sum(log P(new | old))`` over all parent species
        (probabilities at temperature 1, unchanged species included), or None when a parent species is
        outside the model or no acceptable draw was found in ``max_tries`` attempts.
        """
        olds = sorted(composition.elements, key=str)
        if not olds or not all(isinstance(o, Species) and in_table(o) for o in olds):
            return None
        tables = [self.candidates(o) for o in olds]
        if any(len(species) == 0 for species, _ in tables):
            return None
        amounts = [float(composition[o]) for o in olds]
        for _ in range(max_tries):
            news = [species[int(rng.choice(len(species), p=probabilities))] for species, probabilities in tables]
            if all(o == n for o, n in zip(olds, news)):
                continue
            if not self.chemically_distinct(olds, news):
                continue
            if max_elements is not None and len({n.symbol for n in news}) > max_elements:
                continue
            if abs(sum(n.oxi_state * amount for n, amount in zip(news, amounts))) > 1e-8:
                continue
            # rounded: pymatgen sums over a set, so the last digit differs between processes
            log_prob = round(sum(math.log(conditional_probability(n, o)) for o, n in zip(olds, news)), 10)
            return dict(zip(olds, news)), log_prob
        return None


class IonicSubstitutionGenerator:
    """Whole-species ionic substitution into a parent drawn from a :class:`TemplatePool`.

    ``sample`` makes one attempt: draw a parent, decorate it, draw a neutral species mapping, rescale the
    cell with :func:`umgen.volume.predict_volume`, and return the plain-element canonical primitive cell as
    a ``Candidate``. Parents that cannot be decorated or contain species outside the model give None, as do
    attempts without a neutral mapping and cells above ``max_sites``. ``stats`` counts the outcomes:
    ``ok``, ``parent_not_decorated``, ``species_outside_model``, ``no_neutral_mapping``, ``too_many_sites``,
    ``parent_unavailable`` (structure neither cached nor obtainable, or an empty pool) and ``error``.
    """

    name = "ionic"
    _LOUD_ERRORS = 5   # unexpected errors reported at warning level before the log goes quiet

    def __init__(self, pool: Any, temperature: float = 1.5,
                 exclude_elements: Iterable[str] = DEFAULT_EXCLUDED_ELEMENTS, max_sites: int = MAX_SITES,
                 max_elements: int = 5, max_tries: int = 200) -> None:
        self.pool = pool
        self.sampler = SubstitutionSampler(temperature, exclude_elements)
        self.max_sites = int(max_sites)
        self.max_elements = int(max_elements)
        self.max_tries = int(max_tries)
        self.stats: Counter[str] = Counter()

    @property
    def temperature(self) -> float:
        return self.sampler.temperature

    def sample(self, rng: np.random.Generator) -> Candidate | None:
        """One attempt; never raises (an unexpected error is logged and counted as ``"error"``)."""
        try:
            candidate, outcome = self._attempt(rng)
        except LookupError as exc:   # the pool could not supply the drawn parent
            logger.debug("ionic arm: %s", exc)
            candidate, outcome = None, "parent_unavailable"
        except Exception as exc:
            level = logging.WARNING if self.stats["error"] < self._LOUD_ERRORS else logging.DEBUG
            logger.log(level, "ionic arm attempt failed: %s: %s", type(exc).__name__, exc)
            candidate, outcome = None, "error"
        self.stats[outcome] += 1
        return candidate

    def _attempt(self, rng: np.random.Generator) -> tuple[Candidate | None, str]:
        row = self.pool.sample_row(rng)
        template_id = row["material_id"]
        parent, decoration = self.pool.get_decorated(template_id)
        if parent is None:
            return None, "parent_not_decorated"
        composition = parent.composition
        if not all(in_table(specie) for specie in composition.elements):
            return None, "species_outside_model"
        drawn = self.sampler.sample_mapping(composition, rng, max_tries=self.max_tries,
                                            max_elements=self.max_elements)
        if drawn is None:
            return None, "no_neutral_mapping"
        mapping, log_prob = drawn

        substituted = parent.copy()
        substituted.replace_species(mapping)
        if abs(substituted.charge) > 1e-6:   # cannot happen for a whole-species mapping; guards the invariant
            return None, "not_neutral"
        volume, radius_set = predict_volume(substituted, parent)
        substituted.scale_lattice(volume)

        changed = sorted(((old, new) for old, new in mapping.items() if old != new), key=lambda pair: str(pair[0]))
        candidate = build_candidate(
            self.name, substituted, rng, max_sites=self.max_sites,
            template_id=template_id,
            template_formula=composition.element_composition.reduced_formula,
            prototype=row_prototype(row),
            substitution=[{"from": str(old), "to": str(new), "sites": "all"} for old, new in changed],
            log_prob=log_prob,
            oxidation_states=average_oxidation_states(substituted),
            meta={
                "decoration": decoration,
                "temperature": self.temperature,
                "volume_method": radius_set,
                "volume_ratio": round(volume / parent.volume, 4),
                "aliovalent": any(old.oxi_state != new.oxi_state for old, new in changed),
            },
        )
        if candidate is None:
            return None, "too_many_sites"
        return candidate, "ok"
