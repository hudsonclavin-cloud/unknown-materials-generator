"""The element arm: element-for-element substitution where no charge model applies.

Four in ten draws of a parent cannot be used by the ionic and orbit arms (578 of 1,500 draws from 3,357
real parents): intermetallics have no oxidation states (12 percent), the decoration fails (13 percent), or
a species is missing from the Hautier table, which has no tellurides, phosphides, arsenides, antimonides,
hydrides, carbides or silicides (14 percent). This arm takes exactly those parents and replaces one or two
of their elements, on all sites, by chemically similar elements. The similarity of a replacement ``new``
for ``old`` is the weight

    exp(-|dM| / 3) * exp(-misfit / 0.15) * (1 if same block else 0.5)

where ``dM`` is the difference of the Mendeleev (Pettifor) numbers, a numbering that runs through the
periodic table group by group so that chemically related elements are neighbours, and
``misfit = |r_new - r_old| / r_old`` with the empirical atomic radii of pymatgen. In the research the hard
limits ``|dM| <= 4`` and ``misfit <= 0.15`` gave sensible swaps (Al -> Ga; Ni -> Pt, Ir, Pd, Rh, Co;
Ti -> Hf, Ta, Zr, Nb, V); here the same two quantities are decay lengths, so that less obvious partners
are reached with a small probability. A swap is drawn as a pair: among all (old, new) pairs of the parent
in proportion to their weights, so an element whose only partner is a poor one is rarely the one replaced.
Two additions keep the draws chemical:

* pairs with a weight below 0.05 are not offered at all;
* pnictogens, chalcogens and halogens (groups 15 to 17) are exchanged only with elements of their own
  group. Without a charge model this is the only way to keep the electron count of a salt-like compound:
  Te -> Se is offered, O -> N and O -> F are not. O -> S fails the weight limit on the radius misfit, so
  oxygen, nitrogen and fluorine (and hydrogen and carbon, which have no similar partner either) are
  never replaced by this arm.

The scales, the block factor and the limit are judgement values, not fitted ones. There is no charge
model: candidates carry ``oxidation_states=None`` and the flag ``no_charge_model``, and ``log_prob`` is
the sum of the logarithms of the normalised pair probabilities, which is not on the scale of the
substitution probabilities of the ionic and orbit arms.
"""
from __future__ import annotations

import logging
import math
import warnings
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Collection, Iterable, Sequence

import numpy as np
from pymatgen.core import Element

from ..chem import RARE_EARTH_LIKE
from ..config import DEFAULT_EXCLUDED_ELEMENTS
from ..types import MAX_SITES, Candidate
from ..volume import predict_volume
from . import build_candidate
from .ionic import in_table
from .templates import row_prototype

logger = logging.getLogger(__name__)

NO_CHARGE_MODEL_FLAG = "no_charge_model"
MENDELEEV_SCALE = 3.0        # decay length of the weight in Mendeleev-number units
RADIUS_SCALE = 0.15          # decay length in relative atomic-radius misfit
OTHER_BLOCK_FACTOR = 0.5     # weight factor for a replacement from another block of the periodic table
MIN_WEIGHT = 0.05            # pairs below this weight are not offered
GROUP_LOCKED = frozenset({15, 16, 17})   # exchanged within their own group only
_HIGHEST_Z = 118


@dataclass(frozen=True)
class ElementProperties:
    """What the similarity weight needs to know about an element."""

    mendeleev: float
    radius: float      # empirical atomic radius, A
    family: str        # block of the periodic table; Sc, Y and the lanthanides form one family
    group: int


@lru_cache(maxsize=1)
def element_properties() -> dict[str, ElementProperties]:
    """Properties of every element that can take part in a swap, keyed by symbol in order of atomic number.

    Left out: the noble gases, and elements for which pymatgen has no Mendeleev number or no atomic radius
    (At, Fr and everything from Cm on). Sc, Y and La-Lu are put into one family, because pymatgen files La
    under the f block but Lu, Y and Sc under the d block, which would penalise the most natural swaps there are.
    """
    rare_earths = RARE_EARTH_LIKE | {"Sc"}
    table: dict[str, ElementProperties] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # pymatgen warns for every element without a Mendeleev number
        for z in range(1, _HIGHEST_Z + 1):
            element = Element.from_Z(z)
            if element.is_noble_gas or element.mendeleev_no is None or element.atomic_radius is None:
                continue
            family = "rare_earth" if element.symbol in rare_earths else str(element.block)
            table[element.symbol] = ElementProperties(float(element.mendeleev_no), float(element.atomic_radius),
                                                      family, int(element.group))
    return table


def similarity_weight(old: str, new: str, *, mendeleev_scale: float = MENDELEEV_SCALE,
                      radius_scale: float = RADIUS_SCALE, other_block_factor: float = OTHER_BLOCK_FACTOR) -> float:
    """Weight of replacing element ``old`` by ``new`` (see the module docstring); 0 when not allowed.

    Not allowed: identical elements, elements without the needed data, and exchanges across groups that
    involve a pnictogen, chalcogen or halogen. The weight is not symmetric, because the radius misfit is
    taken relative to the element that is replaced.
    """
    table = element_properties()
    a, b = table.get(old), table.get(new)
    if a is None or b is None or old == new:
        return 0.0
    if a.group != b.group and (a.group in GROUP_LOCKED or b.group in GROUP_LOCKED):
        return 0.0
    misfit = abs(b.radius - a.radius) / a.radius
    weight = math.exp(-abs(b.mendeleev - a.mendeleev) / mendeleev_scale) * math.exp(-misfit / radius_scale)
    return weight if a.family == b.family else weight * other_block_factor


class ElementSubstitutionGenerator:
    """Whole-element substitution by similar elements, for parents the charge-model arms cannot use.

    ``sample`` makes one attempt and returns a ``Candidate`` or None. ``stats`` counts the outcomes:
    ``ok``; ``parent_has_charge_model`` (decorated and inside the Hautier table: left to the ionic and
    orbit arms); ``excluded_element_in_parent``; ``too_many_elements`` (the parent itself has more than
    ``max_elements``); ``no_similar_element`` (no element of the parent has a partner that is allowed, not
    excluded and not already in the parent); ``too_many_sites``; ``parent_unavailable``; ``error``.

    ``charge_model_parents=True`` lets the arm take parents that do have a charge model as well. Runs that
    draw only metallic parents (``umgen run --parents metal``) use it: a metal's electrons are not counted
    per ion, so an element-for-element swap is the natural move there even when bond-valence analysis
    manages to assign oxidation states to it.

    Candidate fields: ``substitution`` has one ``{"from", "to", "sites": "all"}`` entry per replaced
    element; ``log_prob`` is the sum of ``ln`` of the normalised pair probabilities; ``oxidation_states`` is
    None; ``flags`` is ``["no_charge_model"]``; ``meta`` has ``reason`` (why no charge model applies:
    ``"intermetallic"``, ``"failed"`` or ``"species_outside_model"``; ``"charge_model_not_used"`` for a parent
    that has one, taken because ``charge_model_parents`` is on), ``swaps`` (per replaced element the
    Mendeleev distance, radius misfit, whether the block is the same, and the probability of the pair),
    ``volume_method`` and ``volume_ratio``.
    """

    name = "element"
    _LOUD_ERRORS = 5   # unexpected errors reported at warning level before the log goes quiet

    def __init__(self, pool: Any, exclude_elements: Iterable[str] = DEFAULT_EXCLUDED_ELEMENTS,
                 max_sites: int = MAX_SITES, max_elements: int = 5, *, two_element_probability: float = 0.35,
                 mendeleev_scale: float = MENDELEEV_SCALE, radius_scale: float = RADIUS_SCALE,
                 other_block_factor: float = OTHER_BLOCK_FACTOR, min_weight: float = MIN_WEIGHT,
                 charge_model_parents: bool = False) -> None:
        if mendeleev_scale <= 0 or radius_scale <= 0:
            raise ValueError("the decay lengths must be positive")
        if not 0.0 <= two_element_probability <= 1.0:
            raise ValueError("two_element_probability must lie between 0 and 1")
        self.pool = pool
        self.exclude = frozenset(exclude_elements)
        self.max_sites = int(max_sites)
        self.max_elements = int(max_elements)
        self.two_element_probability = float(two_element_probability)
        self.mendeleev_scale = float(mendeleev_scale)
        self.radius_scale = float(radius_scale)
        self.other_block_factor = float(other_block_factor)
        self.min_weight = float(min_weight)
        self.charge_model_parents = bool(charge_model_parents)
        self.stats: Counter[str] = Counter()
        self._weights: dict[str, dict[str, float]] = {}

    def replacement_weights(self, symbol: str) -> dict[str, float]:
        """Allowed replacements for ``symbol`` with their weights, in order of atomic number.

        Elements on the exclusion list and pairs below the weight limit are left out. Empty when the
        element has no partner (H, C, N, O and F with the default settings).
        """
        if symbol not in self._weights:
            table: dict[str, float] = {}
            for other in element_properties():
                if other in self.exclude:
                    continue
                weight = similarity_weight(symbol, other, mendeleev_scale=self.mendeleev_scale,
                                           radius_scale=self.radius_scale,
                                           other_block_factor=self.other_block_factor)
                if weight > 0 and weight >= self.min_weight:
                    table[other] = weight
            self._weights[symbol] = table
        return self._weights[symbol]

    def pair_probabilities(self, olds: Sequence[str], taken: Collection[str]
                           ) -> tuple[list[tuple[str, str]], np.ndarray]:
        """All offered ``(old, new)`` pairs for the elements ``olds`` and their normalised probabilities.

        ``taken`` holds the elements that may not be introduced (those of the parent and those already
        introduced by an earlier swap). Both sequences are empty when no pair is offered.
        """
        pairs, weights = [], []
        for old in olds:
            for new, weight in self.replacement_weights(old).items():
                if new not in taken:
                    pairs.append((old, new))
                    weights.append(weight)
        if not pairs:
            return [], np.zeros(0)
        array = np.array(weights, dtype=float)
        return pairs, array / array.sum()

    def sample(self, rng: np.random.Generator) -> Candidate | None:
        """One attempt; never raises (an unexpected error is logged and counted as ``"error"``)."""
        try:
            candidate, outcome = self._attempt(rng)
        except LookupError as exc:   # the pool could not supply the drawn parent
            logger.debug("element arm: %s", exc)
            candidate, outcome = None, "parent_unavailable"
        except Exception as exc:
            level = logging.WARNING if self.stats["error"] < self._LOUD_ERRORS else logging.DEBUG
            logger.log(level, "element arm attempt failed: %s: %s", type(exc).__name__, exc)
            candidate, outcome = None, "error"
        self.stats[outcome] += 1
        return candidate

    def _attempt(self, rng: np.random.Generator) -> tuple[Candidate | None, str]:
        row = self.pool.sample_row(rng)
        template_id = row["material_id"]
        decorated, decoration = self.pool.get_decorated(template_id)
        has_model = decorated is not None and all(in_table(specie) for specie in decorated.composition.elements)
        if has_model and not self.charge_model_parents:
            return None, "parent_has_charge_model"
        if has_model:
            reason = "charge_model_not_used"
        else:
            reason = decoration if decorated is None else "species_outside_model"
        parent = self.pool.get_structure(template_id)
        symbols = sorted(element.symbol for element in parent.composition.elements)
        if self.exclude.intersection(symbols):
            return None, "excluded_element_in_parent"
        if len(symbols) > self.max_elements:
            return None, "too_many_elements"

        pairs, _ = self.pair_probabilities(symbols, symbols)
        if not pairs:
            return None, "no_similar_element"
        two = len({old for old, _ in pairs}) >= 2 and rng.random() < self.two_element_probability
        properties = element_properties()
        remaining = list(symbols)
        taken = set(symbols)
        mapping: dict[str, str] = {}
        swaps = []
        log_prob = 0.0
        for _ in range(2 if two else 1):
            pairs, probabilities = self.pair_probabilities(remaining, taken)
            if not pairs:   # the first swap used the only partner of every other element
                break
            pick = int(rng.choice(len(pairs), p=probabilities))
            old, new = pairs[pick]
            mapping[old] = new
            remaining.remove(old)
            taken.add(new)
            log_prob += math.log(probabilities[pick])
            a, b = properties[old], properties[new]
            swaps.append({"from": old, "to": new, "mendeleev_distance": abs(b.mendeleev - a.mendeleev),
                          "radius_misfit": round(abs(b.radius - a.radius) / a.radius, 4),
                          "same_block": a.family == b.family, "probability": round(float(probabilities[pick]), 6)})

        substituted = parent.copy()
        substituted.replace_species({Element(old): Element(new) for old, new in mapping.items()})
        volume, radius_set = predict_volume(substituted, parent)
        substituted.scale_lattice(volume)
        candidate = build_candidate(
            self.name, substituted, rng, max_sites=self.max_sites,
            template_id=template_id,
            template_formula=parent.composition.reduced_formula,
            prototype=row_prototype(row),
            substitution=[{"from": old, "to": new, "sites": "all"} for old, new in mapping.items()],
            log_prob=log_prob,
            oxidation_states=None,
            meta={"reason": reason, "swaps": swaps, "volume_method": radius_set,
                  "volume_ratio": round(volume / parent.volume, 4)},
            flags=[NO_CHARGE_MODEL_FLAG],
        )
        if candidate is None:
            return None, "too_many_sites"
        return candidate, "ok"
