"""Fixed-length descriptors of a composition and a crystal structure, for the coupling surrogate and the metal gate.

Composition: fraction-weighted statistics (mean, minimum, maximum, range, mean absolute deviation) of 16
element properties from pymatgen's periodic table, plus valence-shell electron counts and the shares of
element families that matter here (hydrogen and light elements stiffen phonons and raise omega_log;
anion-formers make an insulator likely). Structure: size, volume, packing, nearest-neighbour distances
against covalent radii, coordination, and symmetry. Missing element data stay NaN; the gradient-boosted
models used here handle NaN natively.
"""
from __future__ import annotations

import math
import warnings
from functools import lru_cache
from typing import Any

import numpy as np
from pymatgen.core import Composition, Element, Structure

ELEMENT_PROPERTIES = ("Z", "atomic_mass", "X", "row", "group", "atomic_radius", "atomic_radius_calculated",
                      "mendeleev_no", "molar_volume", "melting_point", "ionization_energy", "electron_affinity",
                      "average_ionic_radius", "n_s", "n_p", "n_d")
STATS = ("mean", "min", "max", "range", "mad")
ANION_FORMERS = frozenset({"O", "F", "Cl", "Br", "I", "S", "Se", "Te", "N"})
LIGHT = frozenset({"H", "Li", "Be", "B", "C", "N", "O", "F"})


def _float(value: Any) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return math.nan
    return x if math.isfinite(x) else math.nan


@lru_cache(maxsize=None)
def element_vector(symbol: str) -> tuple[float, ...]:
    """The 16 properties of one element (NaN where pymatgen has no value)."""
    el = Element(symbol)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        values = {
            "Z": el.Z, "atomic_mass": el.atomic_mass, "X": el.X, "row": el.row, "group": el.group,
            "atomic_radius": el.atomic_radius, "atomic_radius_calculated": el.atomic_radius_calculated,
            "mendeleev_no": el.mendeleev_no, "molar_volume": el.molar_volume, "melting_point": el.melting_point,
            "ionization_energy": el.ionization_energy, "electron_affinity": el.electron_affinity,
            "average_ionic_radius": el.average_ionic_radius,
        }
        values.update(_valence_counts(el))
    return tuple(_float(values[p]) for p in ELEMENT_PROPERTIES)


def _valence_counts(el: Element) -> dict[str, float]:
    """Electrons in the outer s and p shells, and in the (n-1) d shell (Magpie's convention, f left out)."""
    shells = el.full_electronic_structure
    n_max = max(n for n, _, _ in shells)
    count = {"s": 0, "p": 0, "d": 0}
    for n, orbital, electrons in shells:
        if orbital in ("s", "p") and n == n_max:
            count[orbital] += electrons
        elif orbital == "d" and n == n_max - 1:
            count["d"] += electrons
    return {"n_s": count["s"], "n_p": count["p"], "n_d": count["d"]}


def composition_names() -> list[str]:
    names = [f"{p}_{s}" for p in ELEMENT_PROPERTIES for s in STATS]
    return names + ["n_elements", "frac_l2", "frac_l3", "frac_max", "frac_H", "frac_light", "frac_anion_formers",
                    "frac_transition_metal", "frac_rare_earth", "frac_alkali_alkaline", "frac_metalloid",
                    "valence_electrons_mean", "d_shell_open_share"]


def composition_features(composition: Composition | str) -> np.ndarray:
    comp = Composition(composition) if not isinstance(composition, Composition) else composition
    amounts = comp.get_el_amt_dict()
    symbols = list(amounts)
    frac = np.array([amounts[s] for s in symbols], dtype=float)
    frac = frac / frac.sum()
    table = np.array([element_vector(s) for s in symbols])         # elements x properties
    out: list[float] = []
    for j in range(table.shape[1]):
        col = table[:, j]
        ok = ~np.isnan(col)
        if not ok.any():
            out += [math.nan] * len(STATS)
            continue
        c, f = col[ok], frac[ok] / frac[ok].sum()
        mean = float((f * c).sum())
        out += [mean, float(c.min()), float(c.max()), float(c.max() - c.min()), float((f * np.abs(c - mean)).sum())]
    els = [Element(s) for s in symbols]
    share = lambda test: float(sum(f for f, e in zip(frac, els) if test(e)))  # noqa: E731
    valence = table[:, ELEMENT_PROPERTIES.index("n_s")] + table[:, ELEMENT_PROPERTIES.index("n_p")]
    d = table[:, ELEMENT_PROPERTIES.index("n_d")]
    out += [len(symbols), float(np.sqrt((frac ** 2).sum())), float(np.cbrt((frac ** 3).sum())), float(frac.max()),
            share(lambda e: e.symbol == "H"), share(lambda e: e.symbol in LIGHT),
            share(lambda e: e.symbol in ANION_FORMERS), share(lambda e: e.is_transition_metal),
            share(lambda e: e.is_rare_earth), share(lambda e: e.is_alkali or e.is_alkaline),
            share(lambda e: e.is_metalloid), float((frac * valence).sum()),
            float(sum(f for f, e, n in zip(frac, els, d) if e.is_transition_metal and 0 < n < 10))]
    return np.array(out, dtype=float)


def structure_names() -> list[str]:
    return ["nsites", "volume_per_atom", "density", "packing_fraction", "nn_min", "nn_mean", "nn_ratio_min",
            "nn_ratio_mean", "nn_ratio_max", "coordination_mean", "coordination_max", "spacegroup",
            "lattice_anisotropy"]


def structure_features(structure: Structure) -> np.ndarray:
    n = len(structure)
    volume = float(structure.volume)
    radii = []
    for site in structure:
        r = _float(site.specie.atomic_radius) if hasattr(site.specie, "atomic_radius") else math.nan
        radii.append(r if not math.isnan(r) else 1.5)
    packing = sum(4.0 / 3.0 * math.pi * r ** 3 for r in radii) / volume
    cov = [_covalent(site.specie.symbol) for site in structure]
    nn: list[float] = []
    ratio: list[float] = []
    coord: list[int] = []
    neighbours = structure.get_all_neighbors(6.0)
    for i, found in enumerate(neighbours):
        if not found:
            continue
        dists = np.array([nb.nn_distance for nb in found])
        sums = np.array([cov[i] + _covalent(nb.specie.symbol) for nb in found])
        k = int(np.argmin(dists))
        nn.append(float(dists[k]))
        ratio.append(float(dists[k] / sums[k]))
        coord.append(int((dists <= 1.15 * dists[k]).sum()))      # first shell: within 15 % of the nearest
    try:
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

        sg = SpacegroupAnalyzer(structure, symprec=0.1).get_space_group_number()
    except Exception:
        sg = 1
    abc = structure.lattice.abc
    nan = math.nan
    return np.array([n, volume / n, float(structure.density), packing,
                     min(nn) if nn else nan, float(np.mean(nn)) if nn else nan,
                     min(ratio) if ratio else nan, float(np.mean(ratio)) if ratio else nan,
                     max(ratio) if ratio else nan, float(np.mean(coord)) if coord else nan,
                     max(coord) if coord else nan, sg, max(abc) / min(abc)], dtype=float)


@lru_cache(maxsize=None)
def _covalent(symbol: str) -> float:
    from .. import chem

    try:
        return float(chem.covalent_radius(symbol))
    except Exception:
        r = _float(Element(symbol).atomic_radius)
        return r if not math.isnan(r) else 1.5


def all_names() -> list[str]:
    return composition_names() + structure_names()


def features(structure: Structure) -> np.ndarray:
    """Composition and structure descriptors of one crystal."""
    return np.concatenate([composition_features(structure.composition), structure_features(structure)])
