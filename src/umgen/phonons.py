"""Dynamic stability from harmonic phonons computed with a machine-learned potential.

A structure can sit below the convex hull and still be a saddle point of the energy surface: cubic
fluorite ZrO2 and cubic perovskite BaTiO3 are textbook cases. Such a structure has vibrational
modes with imaginary frequency (reported as negative numbers) and distorts spontaneously. The check
here builds a supercell, displaces symmetry-distinct atoms by a small amount, takes the forces from
the ASE calculator, and lets phonopy assemble the force constants and the frequencies on a mesh of
wave vectors.

How far to trust it. Against PBE phonons of about 10,000 non-magnetic semiconductors (Loew et al.,
arXiv:2412.16551), MatterSim-v1 recognised 95% of the dynamically stable compounds as stable and
wrongly called 25% of the dynamically unstable ones stable. A "stable" verdict is therefore weak
evidence and an "unstable" verdict is fairly strong evidence. Those rates were obtained with that
study's own protocol and a tolerance of about -1 THz (-50 K) for acoustic modes at the zone centre;
the default tolerance here is stricter (-0.3 THz at every sampled wave vector), so the rates are
indicative, not a calibration of this function. Universal potentials also tend to underestimate vibrational
frequencies (Deng et al., npj Comput. Mater. 2025).

Limits of the method as implemented:

* No non-analytic correction: the potential provides no Born charges, so the splitting of
  longitudinal and transverse optical modes near the zone centre is missing. That lowers some
  optical frequencies of polar crystals but does not create imaginary modes.
* The verdict rests on the wave vectors that fit the supercell, where finite displacements are
  exact. Frequencies in between have to be interpolated from force constants cut off at the
  supercell, and with a 10 A supercell that is not safe: a message-passing potential couples
  atoms well beyond its cutoff radius. Measured with MatterSim-1M on two crystals that are stable
  in experiment: anatase TiO2 in a 3x3x4 supercell has nothing below -0.03 THz at the wave
  vectors that fit and -2.1 THz at one in between; V2O5 in a 3x3x1 supercell -0.03 against
  -1.4 THz. Both dips are gone in 4x4x4 and 4x4x2 supercells. The price is that an instability
  whose wave vector does not fit the supercell goes unseen. Odd repeat counts are therefore
  raised to even ones when the atom limit allows it, so that the zone boundary, where
  cell-doubling distortions such as octahedral tilts live, is sampled: the tilt mode of SrTiO3
  (-2.1 THz at the R point) shows in a 4x4x4 supercell and not in a 3x3x3 one.
* Phonons are defined at a minimum of the energy, and a relaxation stopped at 0.05 eV/A is often
  not there yet: it rests on the flank of a shallow valley, where the curvature is still negative.
  Measured with MatterSim-1M: orthorhombic CaTiO3 relaxed that far keeps its space group and
  shows a -1.8 THz mode at the zone centre; relaxed to 0.005 eV/A it settles 0.35 meV/atom lower
  and the mode is gone. The check therefore first finishes the relaxation (cell and positions,
  no rattle) and reports how far that moved the structure. The verdict is for the refined
  structure, which is returned with it. Forces that remain on the undisplaced supercell are
  subtracted, which removes their first-order effect.
* Harmonic, zero temperature: phases stabilised by anharmonicity at high temperature (cubic
  perovskites, cubic zirconia) are reported as unstable, as they are by DFT.
"""
from __future__ import annotations

import logging
import time
import warnings
from typing import Any, Literal, Sequence

import numpy as np
from ase import Atoms
from pymatgen.core import Lattice, Structure

from .relax import SYMPREC, relax_structure

logger = logging.getLogger(__name__)

#: Measured reliability of MatterSim-v1 phonons against PBE (Loew et al., arXiv:2412.16551).
RELIABILITY_NOTE = ("MLIP phonons: MatterSim-v1 recovers about 95% of truly stable compounds and wrongly "
                    "calls about 25% of unstable ones stable (vs PBE, Loew et al. 2024)")
#: Step limit of the relaxation that precedes the displacements.
REFINE_MAX_STEPS = 500
_TIGHT_SYMPREC = 1.0e-5
# A lowest frequency this close to the tolerance (THz, relative to it) is not trusted when a
# symmetry was assumed at a loose tolerance: the measured error of that shortcut is up to 0.22 THz.
_MARGINAL_BAND = (-0.5, 0.2)
_UNRELAXED_FORCE = 0.1  # eV/A on the undisplaced supercell; twice the default relaxation threshold

PHONON_KEYS = ("ok", "dynamically_stable", "min_frequency_thz", "max_frequency_thz", "min_frequency_qpoint",
               "n_displacements", "supercell_atoms", "supercell", "mesh", "refinement", "seconds", "note")


class _Timeout(Exception):
    """The time budget ran out between two force evaluations."""


def supercell_multipliers(lattice: Lattice, min_length: float) -> tuple[int, int, int]:
    """Repeats of each lattice vector that make the cell at least ``min_length`` wide everywhere.

    The width along a direction is the spacing of the lattice planes spanned by the other two
    vectors, not the length of the lattice vector: in a skewed cell (an fcc primitive cell, say)
    the vectors are longer than the cell is wide, and periodic images are closer than they suggest.
    """
    matrix = np.asarray(lattice.matrix, dtype=float)
    volume = abs(float(np.linalg.det(matrix)))
    repeats = []
    for axis in range(3):
        face = np.linalg.norm(np.cross(matrix[(axis + 1) % 3], matrix[(axis + 2) % 3]))
        width = volume / face
        repeats.append(max(1, int(np.ceil(min_length / width - 1.0e-9))))
    return repeats[0], repeats[1], repeats[2]


def _even_repeats(repeats: tuple[int, int, int]) -> tuple[int, int, int]:
    """Odd repeat counts of three or more raised to the next even number.

    A wave vector at the zone boundary fits the supercell only when the repeat count along that
    axis is even. A count of one stays: the cell is already wide there, a distortion that doubles
    it is rarer than in a small cell, and doubling it is what makes large cells unaffordable.
    """
    even = [r + 1 if r >= 3 and r % 2 else r for r in repeats]
    return even[0], even[1], even[2]


def _forces(cell: Any, calc: Any) -> np.ndarray:
    """Forces (eV/A) on a phonopy cell from the ASE calculator, one structure per call."""
    atoms = Atoms(symbols=cell.symbols, cell=cell.cell, scaled_positions=cell.scaled_positions, pbc=True)
    atoms.calc = calc
    forces = np.array(atoms.get_forces(), dtype=float)
    if not np.isfinite(forces).all():
        raise FloatingPointError("the potential returned non-finite forces")
    return forces


def _run_phonopy(structure: Structure, calc: Any, repeats: tuple[int, int, int], displacement: float,
                 mesh: Sequence[int], symprec: float, deadline: float) -> dict[str, Any]:
    """One finite-displacement calculation; raises on any failure (the caller turns that into a note)."""
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms

    unitcell = PhonopyAtoms(symbols=[site.specie.symbol for site in structure], cell=structure.lattice.matrix,
                            scaled_positions=structure.frac_coords)
    # The input cell is used as the primitive cell. If it is not primitive the bands are folded,
    # which changes neither the set of frequencies nor the verdict, and no symmetry search can fail.
    phonon = Phonopy(unitcell, supercell_matrix=np.diag(repeats), primitive_matrix=np.eye(3), symprec=symprec)
    phonon.generate_displacements(distance=displacement)
    supercells = phonon.supercells_with_displacements
    residual = _forces(phonon.supercell, calc)
    forces = []
    for done, cell in enumerate(supercells):
        if time.perf_counter() > deadline:
            raise _Timeout(f"timeout after {done} of {len(supercells)} displacements")
        forces.append(_forces(cell, calc) - residual)
    phonon.forces = np.array(forces)
    phonon.produce_force_constants(show_drift=False)
    # Enforces translational invariance, so the three acoustic modes vanish at the zone centre
    # instead of scattering around zero with the numerical noise of the forces.
    phonon.symmetrize_force_constants(show_drift=False)
    phonon.run_mesh(list(mesh), is_gamma_center=True, with_eigenvectors=False)
    mesh_data = phonon.get_mesh_dict()
    frequencies = np.asarray(mesh_data["frequencies"], dtype=float)
    if frequencies.size == 0 or not np.isfinite(frequencies).all():
        raise FloatingPointError("phonopy returned no finite frequencies")
    worst = int(np.unravel_index(frequencies.argmin(), frequencies.shape)[0])
    symmetry = getattr(phonon.symmetry.dataset, "international", None) or "unknown"
    return {
        "min_frequency_thz": float(frequencies.min()),
        "max_frequency_thz": float(frequencies.max()),
        "min_frequency_qpoint": [round(float(x), 4) for x in mesh_data["qpoints"][worst]],
        "n_displacements": len(supercells),
        "symmetry": str(symmetry),
        "residual_force": float(np.abs(residual).max()),
    }


def phonon_check(structure: Structure, calc: Any, *, min_supercell_length: float = 10.0,
                 displacement: float = 0.01, mesh: Sequence[int] | Literal["auto"] = "auto",
                 imag_tol_thz: float = -0.3, max_atoms: int = 400, timeout: float = 1800.0,
                 symprec: float = SYMPREC, refine_fmax: float | None = 0.005) -> dict[str, Any]:
    """Harmonic phonons by finite displacements; says whether any mode is imaginary. Never raises.

    Args:
        structure: ordered structure, relaxed with ``calc`` (to the usual 0.05 eV/A is enough,
            see ``refine_fmax``).
        calc: ASE calculator with conservative forces (direct-force models fail at phonons).
        min_supercell_length: minimum width (A) of the supercell in every direction. Odd repeat
            counts of three or more are raised to the next even number if the supercell then
            still has at most ``max_atoms`` atoms.
        displacement: displacement amplitude in A.
        mesh: wave vectors at which the frequencies are evaluated, as a mesh for the input cell
            centred on the zone centre. "auto" takes the supercell repeats, that is exactly the
            wave vectors that fit the supercell. An explicit mesh is used as given; where its
            points do not fit the supercell the frequencies are interpolated and can come out
            imaginary for a stable crystal (see the module docstring).
        imag_tol_thz: the structure counts as stable when no frequency on the mesh lies below
            this value (THz, imaginary frequencies are negative). The margin absorbs numerical
            noise in the acoustic modes near the zone centre.
        max_atoms: largest supercell that will be attempted.
        timeout: seconds for the refinement and the displacements together; checked between
            force evaluations.
        symprec: distance tolerance (A) for the symmetry used to reduce the number of displacements.
            The default equals the tolerance of the space group reported after relaxation, because
            relaxed candidates keep a residual of the symmetry-breaking rattle; with a tight
            tolerance they count as triclinic and need six displacements per atom. Assuming a
            symmetry the structure only has approximately costs accuracy: on six crystals the
            lowest frequency differed by up to 0.22 THz between the tolerances 1e-5 and 0.1. A
            lowest frequency that close to ``imag_tol_thz`` (from 0.5 THz below to 0.2 THz above)
            is therefore recomputed with the exact symmetry only (tolerance 1e-5 A), and so is a
            calculation in which phonopy fails with this tolerance.
        refine_fmax: force threshold (eV/A) of the relaxation that is finished before the
            displacements, at most :data:`REFINE_MAX_STEPS` steps, without rattle, so a structure
            on a symmetric saddle point stays there. None checks the structure exactly as given;
            the calculator then needs no stress.

    Returns:
        A dict with the keys of :data:`PHONON_KEYS`. ``ok`` is False, with the reason in ``note``,
        when phonopy is missing, the structure is unusable, the supercell would exceed
        ``max_atoms``, the time ran out or the calculation failed; ``dynamically_stable`` and the
        frequencies are then None. ``min_frequency_qpoint`` is the wave vector (fractional, basis
        of the input cell) of the lowest frequency. ``supercell`` holds the three repeats and
        ``mesh`` the mesh that was evaluated. ``refinement`` is None without refinement, otherwise
        a dict with ``fmax`` (requested), ``steps``, ``converged``, ``fmax_final`` (eV/A),
        ``energy_change_per_atom`` (eV/atom, negative when the energy dropped), ``rms_disp`` (A),
        the space-group numbers ``spacegroup_initial`` and ``spacegroup_final``, and
        ``structure``, the refined structure the verdict is for, as a pymatgen dict.
        ``n_displacements`` counts every displaced supercell that was evaluated. ``note`` names
        the symmetry used, the largest force on the undisplaced supercell, anything that limits
        the verdict, and the literature reliability of such checks.
    """
    t_start = time.perf_counter()
    result: dict[str, Any] = dict.fromkeys(PHONON_KEYS)
    result.update(ok=False, n_displacements=0, supercell_atoms=0, seconds=0.0, note="")

    def finish(note: str) -> dict[str, Any]:
        result["note"] = note
        result["seconds"] = time.perf_counter() - t_start
        return result

    try:
        import phonopy  # noqa: F401
    except ImportError:
        return finish("phonopy is not installed (pip install 'umgen[phonons]')")
    except Exception as exc:  # noqa: BLE001 - an installed but broken phonopy must not stop a run either
        return finish(f"phonopy cannot be imported: {type(exc).__name__}: {str(exc)[:200]}")
    try:
        if len(structure) == 0 or not structure.is_ordered:
            return finish("structure is empty or has partially occupied sites")
        plain = Structure(structure.lattice, [site.specie.symbol for site in structure], structure.frac_coords)
        repeats = supercell_multipliers(plain.lattice, float(min_supercell_length))
        even = _even_repeats(repeats)
        if len(plain) * even[0] * even[1] * even[2] <= max_atoms:
            repeats = even
    except Exception as exc:  # noqa: BLE001 - malformed structure
        return finish(f"structure could not be used: {type(exc).__name__}: {str(exc)[:200]}")
    result["supercell"] = list(repeats)
    result["supercell_atoms"] = len(plain) * repeats[0] * repeats[1] * repeats[2]
    if result["supercell_atoms"] > max_atoms:
        return finish(f"supercell {repeats[0]}x{repeats[1]}x{repeats[2]} has {result['supercell_atoms']} atoms, "
                      f"more than the limit of {max_atoms}")
    if isinstance(mesh, str):
        mesh_numbers = list(repeats) if mesh == "auto" else []
    else:
        try:
            mesh_numbers = [int(m) for m in mesh]
        except (TypeError, ValueError):
            mesh_numbers = []
    if len(mesh_numbers) != 3 or min(mesh_numbers) < 1:
        return finish(f"mesh must be 'auto' or three positive integers, got {mesh!r}")
    result["mesh"] = mesh_numbers

    deadline = t_start + float(timeout)
    parts: list[str] = []
    if refine_fmax is not None:
        try:
            threshold = float(refine_fmax)
        except (TypeError, ValueError):
            threshold = 0.0
        if not threshold > 0.0:
            return finish(f"refine_fmax must be a positive number or None, got {refine_fmax!r}")
        try:
            outcome, refined = relax_structure(plain, calc, fmax=threshold, max_steps=REFINE_MAX_STEPS, rattle=0.0,
                                               timeout=max(deadline - time.perf_counter(), 0.0))
        except Exception as exc:  # noqa: BLE001 - relax_structure reports failures as flags; this is a last resort
            logger.debug("refinement raised", exc_info=True)
            return finish(f"refinement failed: {type(exc).__name__}: {str(exc)[:200]}")
        if "abort_timeout" in outcome["flags"]:
            return finish(f"timeout after {outcome['steps']} steps of the refinement")
        if not outcome["ok"]:
            return finish(f"refinement to {threshold:g} eV/A failed ({', '.join(outcome['flags'])}); "
                          "refine_fmax=None checks the structure as given")
        plain = refined
        result["refinement"] = {
            "fmax": threshold, "steps": outcome["steps"], "converged": outcome["converged"],
            "fmax_final": outcome["fmax_final"],
            "energy_change_per_atom": outcome["energy_per_atom"] - outcome["e0_per_atom"],
            "rms_disp": outcome["rms_disp"], "spacegroup_initial": outcome["spacegroup_initial"],
            "spacegroup_final": outcome["spacegroup_final"], "structure": refined.as_dict(),
        }
        parts.append(
            f"relaxation finished first: {outcome['steps']} steps to {outcome['fmax_final']:.4f} eV/A"
            f"{'' if outcome['converged'] else ' (not converged)'}, "
            f"{1000.0 * result['refinement']['energy_change_per_atom']:+.2f} meV/atom, "
            f"atoms moved {outcome['rms_disp']:.3f} A rms, "
            f"space group {outcome['spacegroup_initial']} -> {outcome['spacegroup_final']}")

    def run(tolerance: float) -> dict[str, Any]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return _run_phonopy(plain, calc, repeats, float(displacement), mesh_numbers, tolerance, deadline)

    fallback = ""
    data: dict[str, Any] | None = None
    for tolerance in dict.fromkeys((float(symprec), _TIGHT_SYMPREC)):
        try:
            data = run(tolerance)
            break
        except _Timeout as exc:
            return finish(str(exc))
        except Exception as exc:  # noqa: BLE001 - phonopy or the potential failed on this structure
            logger.debug("phonon calculation failed with symprec %g", tolerance, exc_info=True)
            fallback = f"{type(exc).__name__}: {str(exc)[:200]}"
    if data is None:
        return finish(f"phonon calculation failed: {fallback}")

    marginal = ""
    distance = data["min_frequency_thz"] - imag_tol_thz
    if tolerance > _TIGHT_SYMPREC and data["symmetry"] != "P1" and _MARGINAL_BAND[0] < distance < _MARGINAL_BAND[1]:
        marginal = (f"lowest mode {data['min_frequency_thz']:.2f} THz with symmetry {data['symmetry']} assumed at "
                    f"tolerance {tolerance:g} A is too close to the tolerance of {imag_tol_thz:g} THz; ")
        try:
            exact = run(_TIGHT_SYMPREC)
        except Exception as exc:  # noqa: BLE001 - includes the timeout; the first result stands
            marginal += f"the repeat with exact symmetry only failed ({type(exc).__name__}: {str(exc)[:200]})"
        else:
            marginal += "repeated with exact symmetry only"
            exact["n_displacements"] += data["n_displacements"]
            data, tolerance = exact, _TIGHT_SYMPREC

    minimum = data["min_frequency_thz"]
    result.update(ok=True, dynamically_stable=bool(minimum >= imag_tol_thz), min_frequency_thz=minimum,
                  max_frequency_thz=data["max_frequency_thz"], min_frequency_qpoint=data["min_frequency_qpoint"],
                  n_displacements=data["n_displacements"])
    cell = "x".join(str(r) for r in repeats)
    parts += [f"symmetry {data['symmetry']} at tolerance {tolerance:g} A",
              f"largest force on the undisplaced supercell {data['residual_force']:.3f} eV/A"]
    if data["residual_force"] > _UNRELAXED_FORCE:
        parts.append("the structure is not relaxed with this potential, so the frequencies are unreliable")
    if fallback:
        parts.append(f"first attempt with tolerance {symprec:g} A failed ({fallback})")
    if marginal:
        parts.append(marginal)
    if any(r % m for r, m in zip(repeats, mesh_numbers)):
        parts.append(f"mesh {'x'.join(str(m) for m in mesh_numbers)} does not fit the {cell} supercell: "
                     "frequencies are interpolated and can be spuriously imaginary")
    elif any(r >= 3 and r % 2 for r in repeats):
        parts.append(f"zone boundary not sampled along every axis: an even supercell instead of {cell} "
                     f"would exceed {max_atoms} atoms")
    if not result["dynamically_stable"]:
        parts.append(f"lowest mode {minimum:.2f} THz at q = {tuple(data['min_frequency_qpoint'])}")
    parts.append(RELIABILITY_NOTE)
    return finish("; ".join(parts))
