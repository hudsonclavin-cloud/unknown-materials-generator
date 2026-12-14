"""Cell volume of a substituted structure, predicted from the parent's volume.

Method (site-additive bond ratio, verified in ``research/toolbox``): every first-shell bond of the parent
is assumed to stretch by the ratio of the radius sums after and before the substitution; the mean ratio
over all first-shell bonds, cubed, scales the cell volume. On 71 isostructural hold-out pairs of Materials
Project structures this gave a mean absolute volume error of 4.3 percent (median 2.4 percent), the same as
pymatgen's ``RLSVolumePredictor``, but unlike that predictor it stays correct for partial substitution
(RLS: +46.7 percent on Sr2Ti2O6 -> Sr2ZrTiO6). ``DLSVolumePredictor`` was no better than not rescaling at
all (14.8 percent against 15.2 percent) and is not used.

One consistent radius set is used for both structures: ionic radii when every species of both structures
has one, otherwise atomic radii, otherwise covalent radii.
"""
from __future__ import annotations

import warnings
from functools import lru_cache

import numpy as np
from pymatgen.core import Element, Species, Structure

from .chem import covalent_radius

FIRST_SHELL_TOLERANCE = 1.25   # a neighbour belongs to the first shell when d <= 1.25 x the site's shortest bond
_NEIGHBOUR_CUTOFF = 6.0        # A, first search radius; doubled until every site has a neighbour
_MAX_CUTOFF = 24.0

# pymatgen's ``Species.ionic_radius`` is the Shannon crystal radius at coordination number VI (checked for
# 172 species of the substitution table: 161 agree within 0.011 A, the rest are spin-state choices). 49 of
# the 230 species of the Hautier substitution table have none; without a value the whole prediction falls
# back to atomic radii, which produced the worst hold-out error (SnTe -> PbTe, +30.8 percent).
# The species below are the ones for which a coordination-VI crystal radius exists in the machine-learned
# extension of Shannon's table: A. A. Baloch et al., "Extending Shannon's ionic radii database using
# machine learning", Phys. Rev. Materials 5, 043804 (2021). Every value is the "ML Work", coordination 6,
# crystal_radius entry of smact 4.0.2 ``data/shannon_radii_ML_extended.csv`` (rounded to 0.001 A).
SUPPLEMENTARY_IONIC_RADII: dict[tuple[str, int], float] = {
    ("Sn", 2): 1.139,   # Baloch 2021, CN 6
    ("In", 2): 1.164,   # Baloch 2021, CN 6
    ("Sc", 2): 1.064,   # Baloch 2021, CN 6
    ("Y", 2): 1.207,    # Baloch 2021, CN 6
    ("La", 2): 1.389,   # Baloch 2021, CN 6
    ("Ce", 2): 1.375,   # Baloch 2021, CN 6
    ("Pr", 2): 1.378,   # Baloch 2021, CN 6
    ("Nb", 2): 1.024,   # Baloch 2021, CN 6
    ("Ru", 6): 0.691,   # Baloch 2021, CN 6
    ("Ir", 6): 0.672,   # Baloch 2021, CN 6
}


@lru_cache(maxsize=4096)
def _pymatgen_ionic_radius(symbol: str, oxidation_state: int) -> float | None:
    """pymatgen's ionic radius for an integer oxidation state, without its "No ionic radius" warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        radius = Species(symbol, oxidation_state).ionic_radius
    return None if radius is None else float(radius)


def ionic_radius(specie) -> float | None:
    """Coordination-VI crystal radius of an oxidation-state-decorated species in A, or None.

    The value is pymatgen's when it has one and the supplementary table's otherwise (the two never
    overlap, so the lookup order does not matter; the table is consulted first only to avoid pymatgen's
    warning for a missing radius).
    Plain elements and species with a zero or non-integer oxidation state have no ionic radius.
    """
    oxi = getattr(specie, "oxi_state", None)
    if oxi is None or abs(oxi) < 1e-8 or abs(oxi - round(oxi)) > 1e-8:
        return None
    key = (specie.symbol, int(round(oxi)))
    supplementary = SUPPLEMENTARY_IONIC_RADII.get(key)
    if supplementary is not None:
        return supplementary
    return _pymatgen_ionic_radius(*key)


def _site_radii(structure: Structure, kind: str) -> np.ndarray | None:
    """Radius of every site for one radius set, or None when the set does not cover all sites."""
    radii = []
    for site in structure:
        if not site.is_ordered:
            return None
        specie = site.specie
        if kind == "ionic":
            value = ionic_radius(specie)
        elif kind == "atomic":
            raw = Element(specie.symbol).atomic_radius
            value = None if raw is None else float(raw)
        else:
            value = covalent_radius(specie.symbol)
        if value is None or value <= 0:
            return None
        radii.append(value)
    return np.asarray(radii, dtype=float)


def predict_volume(substituted: Structure, reference: Structure) -> tuple[float, str]:
    """Predicted cell volume (A^3) of ``substituted`` and the radius set used.

    ``substituted`` must hold the same sites in the same order as ``reference`` (the parent with its
    trusted volume), differing only in the species on some or all sites; its own lattice is ignored.
    Both should be oxidation-state decorated for the ionic radius set to apply. The second return value is
    ``"ionic"``, ``"atomic"`` or ``"covalent"``. Raises ``ValueError`` when the site counts differ or the
    reference has no interatomic contacts at all.
    """
    if len(substituted) != len(reference):
        raise ValueError(f"site count differs: {len(substituted)} substituted vs {len(reference)} reference")
    for kind in ("ionic", "atomic", "covalent"):
        r_new, r_old = _site_radii(substituted, kind), _site_radii(reference, kind)
        if r_new is not None and r_old is not None:
            break
    else:
        raise ValueError("no radius set covers every species of both structures")

    cutoff = _NEIGHBOUR_CUTOFF
    while True:
        centre, neighbour, _, dist = reference.get_neighbor_list(cutoff)
        nearest = np.full(len(reference), np.inf)
        if len(dist):
            np.minimum.at(nearest, centre, dist)
        if np.isfinite(nearest).all() or cutoff >= _MAX_CUTOFF:
            break
        cutoff *= 2.0
    if not len(dist):
        raise ValueError("reference structure has no neighbours within the search radius")
    first_shell = dist <= FIRST_SHELL_TOLERANCE * nearest[centre]
    i, j = centre[first_shell], neighbour[first_shell]
    scale = float(np.mean((r_new[i] + r_new[j]) / (r_old[i] + r_old[j])))
    return float(reference.volume) * scale ** 3, kind
