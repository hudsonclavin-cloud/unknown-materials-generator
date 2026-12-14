"""Cheap plausibility gates applied to every generated structure before any energy is computed.

Hard gates (a failure rejects the candidate), with the pass rates measured on 80 / 1000 real, experimentally
observed near-hull Materials Project structures in ``research/toolbox``:

* ``min_dist``: the shortest interatomic distance is at least 0.70 x the sum of the two Cordero covalent
  radii (98.8 % / 99.6 % pass; the lowest observed ratios, 0.67-0.68, are uranyl U-O bonds and Cs-Cs contacts);
* ``isolated_atom``: every atom has a neighbour within 1.5 x the covalent-radius sum (100 % / 99.9 %);
* ``volume_per_atom``: between 5 and 80 A^3 per atom (real structures span 7.3 to 50.9);
* ``too_many_sites``: at most ``max_sites`` atoms in the cell.

These are sanity checks, not stability evidence: 95 % of real structures still pass after being compressed
to 0.7 x their volume. Soft scores are recorded but never reject: charge neutrality of the supplied
oxidation states, ``smact_validity`` (passes only 86-91 % of real structures, so it cannot be a gate), the
global instability index from pymatgen's bond-valence parameters (median 0.4, 90 % of real structures below
1.0; the literature threshold of 0.2 is not usable with these parameters) and the pair-distance deviation.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Mapping

import numpy as np
from pymatgen.analysis.bond_valence import BV_PARAMS, calculate_bv_sum
from pymatgen.core import Element, Structure

from .chem import covalent_radius
from .types import MAX_SITES

logger = logging.getLogger(__name__)

MIN_DIST_RATIO = 0.70
MAX_NN_RATIO = 1.50
VOLUME_PER_ATOM_RANGE = (5.0, 80.0)   # A^3
GII_CUTOFF = 4.0                      # A, neighbour radius of the bond-valence sums (as in the research)
NO_NEIGHBOUR_RATIO = 99.0             # reported ratio of a site with no neighbour inside the search radius

REASON_MIN_DIST = "min_dist"
REASON_ISOLATED = "isolated_atom"
REASON_VOLUME = "volume_per_atom"
REASON_SITES = "too_many_sites"
REASON_ERROR = "check_failed"

try:  # smact is an optional dependency (extra "screen")
    from smact.screening import smact_validity as _smact_validity
except ImportError:  # pragma: no cover - exercised only in installs without smact
    _smact_validity = None


def geometry(structure: Structure) -> dict[str, float | int]:
    """Distance and volume descriptors: ``min_dist_ratio``, ``max_nn_ratio``, ``n_isolated``, ``vol_per_atom``.

    Ratios are distances divided by the sum of the two covalent radii. ``max_nn_ratio`` is the largest
    nearest-neighbour ratio over the sites; a site with no neighbour inside the search radius (which always
    exceeds 1.5 x the largest radius sum of the structure) reports ``NO_NEIGHBOUR_RATIO``.
    """
    radii = np.array([covalent_radius(site.specie.symbol) for site in structure])
    # The search radius must cover MAX_NN_RATIO x the largest radius sum, or a Cs-Cs contact at 6.5 A
    # (ratio 1.33) would be reported as an isolated atom.
    cutoff = max(6.0, MAX_NN_RATIO * 2.0 * float(radii.max()) + 0.1)
    centre, neighbour, _, dist = structure.get_neighbor_list(cutoff)
    nearest = np.full(len(structure), NO_NEIGHBOUR_RATIO)
    if len(dist):
        ratio = dist / (radii[centre] + radii[neighbour])
        np.minimum.at(nearest, centre, ratio)
        min_ratio = float(ratio.min())
    else:
        min_ratio = NO_NEIGHBOUR_RATIO
    return {
        "min_dist_ratio": min_ratio,
        "max_nn_ratio": float(nearest.max()),
        "n_isolated": int((nearest > MAX_NN_RATIO).sum()),
        "vol_per_atom": float(structure.volume) / len(structure),
    }


def charge_neutral(structure: Structure, oxidation_states: Mapping[str, float] | None) -> bool | None:
    """Whether the per-element oxidation states sum to zero over the cell; None without a charge model.

    None is also returned when an element of the structure has no entry in ``oxidation_states``.
    """
    if not oxidation_states:
        return None
    total = 0.0
    for el, amount in structure.composition.element_composition.items():
        if el.symbol not in oxidation_states:
            return None
        total += float(oxidation_states[el.symbol]) * amount
    return abs(total) < 1e-6


def smact_valid(structure: Structure) -> bool | None:
    """``smact.screening.smact_validity`` of the reduced composition (default settings); None without smact."""
    if _smact_validity is None:
        return None
    try:
        return bool(_smact_validity(structure.composition.element_composition.reduced_composition))
    except Exception as exc:  # unknown elements raise inside smact
        logger.debug("smact_validity failed: %s", exc)
        return None


def global_instability_index(structure: Structure, oxidation_states: Mapping[str, float] | None) -> float | None:
    """Root-mean-square deviation of the bond-valence sums from the assumed oxidation states.

    Uses pymatgen's element-pair bond-valence parameters, which exist for 75 elements; None when an element
    has no parameters, no oxidation states were supplied, or an element lacks a state. For mixed-valence
    elements the element-averaged state is compared, which inflates the index somewhat. Soft score only.
    """
    if not oxidation_states:
        return None
    symbols = [site.specie.symbol for site in structure]
    if any(sym not in oxidation_states or Element(sym) not in BV_PARAMS for sym in set(symbols)):
        return None
    try:
        neighbours = structure.get_all_neighbors(GII_CUTOFF)
        deviations = [calculate_bv_sum(site, nn) - float(oxidation_states[sym])
                      for site, nn, sym in zip(structure, neighbours, symbols)]
    except Exception as exc:
        logger.debug("bond-valence sum failed: %s", exc)
        return None
    value = float(np.sqrt(np.mean(np.square(deviations))))
    return value if math.isfinite(value) else None


def check(structure: Structure, oxidation_states: Mapping[str, float] | None = None, pair_library: Any = None,
          *, max_sites: int = MAX_SITES) -> dict[str, Any]:
    """Run all gates and scores. Returns exactly the ``Candidate.plausibility`` dict and never raises.

    ``oxidation_states`` maps element symbol to its (average) oxidation state, as stored on the candidate;
    ``pair_library`` is a ``umgen.pairdist.PairDistanceLibrary`` or None. ``reasons`` names every failed
    hard gate (``"min_dist"``, ``"isolated_atom"``, ``"volume_per_atom"``, ``"too_many_sites"``, or
    ``"check_failed"`` when the structure could not be analysed at all); ``passed`` is True when it is empty.
    """
    result: dict[str, Any] = {
        "passed": False, "reasons": [], "min_dist_ratio": 0.0, "max_nn_ratio": NO_NEIGHBOUR_RATIO,
        "vol_per_atom": 0.0, "n_isolated": 0, "charge_neutral": None, "smact_valid": None,
        "gii": None, "pair_z_max": None,
    }
    reasons: list[str] = result["reasons"]
    try:
        if len(structure) == 0 or not structure.is_ordered:
            raise ValueError("empty or disordered structure")
        geo = geometry(structure)
    except Exception as exc:
        logger.debug("plausibility check failed: %s", exc)
        reasons.append(REASON_ERROR)
        return result

    result.update({key: (round(value, 4) if isinstance(value, float) else value) for key, value in geo.items()})
    if geo["min_dist_ratio"] < MIN_DIST_RATIO:
        reasons.append(REASON_MIN_DIST)
    if geo["n_isolated"] > 0:
        reasons.append(REASON_ISOLATED)
    if not VOLUME_PER_ATOM_RANGE[0] <= geo["vol_per_atom"] <= VOLUME_PER_ATOM_RANGE[1]:
        reasons.append(REASON_VOLUME)
    if len(structure) > max_sites:
        reasons.append(REASON_SITES)

    result["passed"] = not reasons
    # Soft scores: a failure of any of them (malformed oxidation states, an element unknown to a table)
    # leaves that score at None and never changes the verdict of the hard gates.
    try:
        result["charge_neutral"] = charge_neutral(structure, oxidation_states)
    except Exception as exc:
        logger.debug("charge-neutrality check failed: %s", exc)
    result["smact_valid"] = smact_valid(structure)
    try:
        gii = global_instability_index(structure, oxidation_states)
        result["gii"] = None if gii is None else round(gii, 4)
    except Exception as exc:
        logger.debug("global instability index failed: %s", exc)
    if pair_library is not None:
        try:
            result["pair_z_max"] = pair_library.summary(structure)["pair_z_max"]
        except Exception as exc:
            logger.debug("pair-distance summary failed: %s", exc)
    return result
