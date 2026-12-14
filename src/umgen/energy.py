"""Energetics on the Materials Project GGA/GGA+U scale: MP2020 corrections and energy above the hull.

The reference hull is built from MP's ``GGA_GGA+U`` thermo documents, whose energies carry the
MP2020 corrections (anion corrections and GGA/GGA+U mixing corrections). A raw PBE-like total energy,
which is what MatterSim and SevenNet predict, must receive the same corrections before it can be
compared with that hull; CHGNet already predicts corrected energies and is used as is.

All energies handled here are totals in eV for the given cell unless a name says ``per_atom``.

Measured accuracy of the correction recipe (uncorrected MP energy in, MP's stored corrected energy
out): 2,695 of 2,700 random MP entries reproduced exactly. The five misses were peroxide, superoxide,
ozonide or hydroxide classification edge cases with errors of 0.10 to 0.28 eV/atom, which is why
structures with short O-O contacts get a flag.
"""
from __future__ import annotations

import functools
import logging
import math
import warnings
from typing import Any

import numpy as np
from pymatgen.analysis.phase_diagram import PDEntry
from pymatgen.core import Composition, Structure
from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
from pymatgen.entries.computed_entries import ComputedStructureEntry
from pymatgen.io.vasp.sets import MPRelaxSet

logger = logging.getLogger(__name__)

ENERGY_KINDS = ("uncorrected", "mp2020_corrected")
THERMO_TYPE = "GGA_GGA+U"
#: O-O distances below this (in A) mark a possible peroxide or superoxide. pymatgen classifies
#: peroxides below 1.56 A; the margin catches structures that are close to that boundary.
OO_BOND_CUTOFF = 1.6
#: Energies this far below the MP hull (eV/atom) are more likely a model artefact than a discovery.
BELOW_HULL_SUSPICIOUS = -0.1


class _NoReference(ValueError):
    """An element of the candidate has no elemental reference energy in the hull data."""


@functools.lru_cache(maxsize=1)
def _compatibility() -> MaterialsProject2020Compatibility:
    return MaterialsProject2020Compatibility(check_potcar=False)


def _plain_structure(structure: Structure) -> Structure:
    """Copy with plain elements and no site properties; raises ValueError for disordered sites."""
    if not structure.is_ordered:
        raise ValueError("structure has partially occupied or mixed sites")
    return Structure(structure.lattice, [site.specie.symbol for site in structure], structure.frac_coords)


def mp_hubbard_u(composition: Any) -> dict[str, float]:
    """Hubbard U values (eV) the Materials Project would have used for this composition.

    MP's relaxation settings (MPRelaxSet) switch +U on for Co, Cr, Fe, Mn, Mo, Ni, V and W, and only
    when the most electronegative element of the compound is O or F; everything else is plain GGA.
    This rule reproduced MP's run type for 3,199 of 3,199 thermo documents. The values are read from
    pymatgen's MPRelaxSet, the table the MP2020 correction scheme validates against.

    Returns:
        Element symbol -> U for the elements that get a U; empty when the calculation would be plain GGA.
    """
    comp = Composition(composition).element_composition
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # noble gases have no electronegativity; pymatgen warns per element
        # Same ordering expression as MaterialsProject2020Compatibility, so both pick the same anion.
        by_electronegativity = sorted((el for el in comp.elements if comp[el] > 0), key=lambda el: el.X)
    if not by_electronegativity:
        return {}
    u_table = MPRelaxSet.CONFIG["INCAR"]["LDAUU"].get(by_electronegativity[-1].symbol, {})
    return {el.symbol: float(u_table[el.symbol]) for el in by_electronegativity if el.symbol in u_table}


def _mp2020_entry(structure: Structure, e_total_uncorrected: float) -> ComputedStructureEntry:
    """Entry for ``structure`` with MP2020 adjustments applied; ValueError when that is impossible."""
    energy = float(e_total_uncorrected)
    if not math.isfinite(energy):
        raise ValueError(f"energy is not finite: {e_total_uncorrected!r}")
    plain = _plain_structure(structure)
    hubbards = mp_hubbard_u(plain.composition)
    parameters = {"run_type": "GGA+U" if hubbards else "GGA", "is_hubbard": bool(hubbards), "hubbards": hubbards}
    # The empty oxidation-state dict is deliberate. It makes pymatgen apply the halide, pnictide and
    # chalcogenide anion correction to the most electronegative element only, which is what MP's
    # stored energies contain. Letting pymatgen guess oxidation states (its default), or reusing the
    # oxidation states MP stores, disagrees with MP's energies for 5 to 6% of entries (multi-anion
    # compounds, up to 0.37 eV/atom).
    entry = ComputedStructureEntry(plain, energy, parameters=parameters, data={"oxidation_states": {}})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "Failed to guess oxidation states" is expected for every entry
        try:
            processed = _compatibility().process_entry(entry, on_error="raise")
        except Exception as exc:  # noqa: BLE001 - CompatibilityError, or a structure-analysis failure inside pymatgen
            raise ValueError(f"MP2020 correction rejected {plain.composition.reduced_formula}: "
                             f"{type(exc).__name__}: {str(exc)[:200]}") from exc
    if processed is None:
        raise ValueError(f"MP2020 correction rejected {plain.composition.reduced_formula}")
    return processed


def mp2020_corrected_energy(structure: Structure, e_total_uncorrected: float) -> float:
    """Total energy (eV, same cell) after the corrections MP applies to a GGA or GGA+U calculation.

    Args:
        structure: the cell the energy belongs to; the structure is needed, not just the composition,
            because the oxide/peroxide/superoxide and sulfide/sulfate distinctions are geometric.
        e_total_uncorrected: raw PBE-like total energy of that cell in eV (not per atom).

    Raises:
        ValueError: the correction scheme rejects the entry, the energy is not finite, or the
            structure is disordered.
    """
    return float(_mp2020_entry(structure, e_total_uncorrected).energy)


def _has_short_oo_contact(structure: Structure, cutoff: float = OO_BOND_CUTOFF) -> bool:
    """True when two oxygen atoms (periodic images included) are closer than ``cutoff`` A."""
    is_oxygen = np.array([site.specie.symbol == "O" for site in structure])
    if not is_oxygen.any():
        return False
    centers, neighbours, _, _ = structure.get_neighbor_list(cutoff)
    return bool(np.any(is_oxygen[centers] & is_oxygen[neighbours]))


def evaluate_stability(structure: Structure, energy_total: float, energy_kind: str, index: Any) -> dict[str, Any]:
    """Energy above the Materials Project GGA/GGA+U hull for a (relaxed) structure.

    Args:
        structure: the cell ``energy_total`` belongs to.
        energy_total: total energy of that cell in eV (not per atom).
        energy_kind: ``"uncorrected"`` for raw PBE-like energies (MatterSim, SevenNet), which get the
            MP2020 corrections here, or ``"mp2020_corrected"`` for energies already on MP's scale (CHGNet).
        index: an :class:`umgen.mp.index.MPIndex` (needs ``phase_diagram``, ``has_reference``, ``db_version``).

    Returns:
        The ``Candidate.stability`` dict. It never raises: on failure ``ok`` is False, ``error``
        says why and the energies that could not be computed are NaN. Keys:

        * ``e_above_hull`` (eV/atom): negative when the candidate lies below MP's hull.
        * ``energy_per_atom_corrected`` (eV/atom): on MP's corrected scale.
        * ``formation_energy_per_atom`` (eV/atom): relative to MP's elemental references.
        * ``decomposition``: the MP phases the candidate competes with at its composition, each with
          reduced formula, material id and atomic fraction, largest first.
        * ``n_hull_entries``: number of MP entries (all sub-systems) the hull was built from; a hull
          made of a handful of entries is weak evidence.
        * ``hull``: provenance string, e.g. ``"MP GGA_GGA+U 2026.09.28"``.
        * ``plus_u`` and the flags ``plus_u_chemistry`` (error bars about three times wider),
          ``peroxide_or_superoxide_possible`` (O-O contact below 1.6 A, anion correction ambiguous),
          ``below_hull_suspicious`` (more than 0.1 eV/atom below the hull) and ``no_reference``
          (an element without an MP reference energy, e.g. Yb; no hull exists).
    """
    result: dict[str, Any] = {
        "ok": False,
        "e_above_hull": float("nan"),
        "energy_per_atom_corrected": float("nan"),
        "formation_energy_per_atom": None,
        "decomposition": [],
        "n_hull_entries": 0,
        "hull": f"MP {THERMO_TYPE} {getattr(index, 'db_version', 'unknown')}",
        "plus_u": False,
        "flags": [],
        "error": None,
    }
    try:
        _fill_stability(result, structure, energy_total, energy_kind, index)
    except _NoReference as exc:
        result["flags"].append("no_reference")
        result["error"] = str(exc)
    except Exception as exc:  # noqa: BLE001 - one bad candidate must not stop a batch
        logger.debug("stability evaluation failed", exc_info=True)
        result["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    return result


def _fill_stability(result: dict[str, Any], structure: Structure, energy_total: float, energy_kind: str,
                    index: Any) -> None:
    """Do the work of :func:`evaluate_stability`, writing into ``result`` as far as it gets."""
    if energy_kind not in ENERGY_KINDS:
        raise ValueError(f"energy_kind must be one of {ENERGY_KINDS}, got {energy_kind!r}")
    energy = float(energy_total)
    if not math.isfinite(energy):
        raise ValueError(f"energy is not finite: {energy_total!r}")
    plain = _plain_structure(structure)
    composition = plain.composition
    symbols = sorted(el.symbol for el in composition.elements)

    if mp_hubbard_u(composition):
        result["plus_u"] = True
        result["flags"].append("plus_u_chemistry")
    if len(symbols) > 1 and _has_short_oo_contact(plain):
        result["flags"].append("peroxide_or_superoxide_possible")

    missing = [el for el in symbols if not index.has_reference(el)]
    if missing:
        raise _NoReference(f"no Materials Project {THERMO_TYPE} reference energy for {', '.join(missing)}")

    corrected = _mp2020_entry(plain, energy).energy if energy_kind == "uncorrected" else energy
    result["energy_per_atom_corrected"] = float(corrected) / len(plain)

    diagram = index.phase_diagram(symbols)
    entry = PDEntry(composition, float(corrected))
    # check_stable=False: always decompose against MP's phases, also when the energy ties an MP entry.
    decomposition, e_above_hull = diagram.get_decomp_and_e_above_hull(entry, allow_negative=True, check_stable=False)
    result["e_above_hull"] = float(e_above_hull)
    result["formation_energy_per_atom"] = float(diagram.get_form_energy_per_atom(entry))
    result["n_hull_entries"] = len(diagram.all_entries)
    products = [{"formula": phase.composition.reduced_formula, "material_id": phase.name, "fraction": float(amount)}
                for phase, amount in decomposition.items()]
    result["decomposition"] = sorted(products, key=lambda p: (-p["fraction"], p["formula"], str(p["material_id"])))
    if result["e_above_hull"] < BELOW_HULL_SUSPICIOUS:
        result["flags"].append("below_hull_suspicious")
    result["ok"] = True
