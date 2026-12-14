"""Tests of umgen.phonons.

Offline tests use ASE's EMT potential for copper: fcc copper is dynamically stable, bcc and simple
cubic copper are not, which gives a known answer for both verdicts without a machine-learned
potential. Tests marked ``slow`` run MatterSim-1M on rock salt and on two textbook unstable
structures (cubic fluorite ZrO2, cubic perovskite BaTiO3), and on the two cases that shaped the
protocol: a loosely relaxed CaTiO3 cell and the interpolated phonon branches of anatase.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT
from pymatgen.core import Lattice, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

import umgen.phonons as phonons_mod
from umgen.config import default_cache_dir
from umgen.phonons import PHONON_KEYS, RELIABILITY_NOTE, _even_repeats, phonon_check, supercell_multipliers
from umgen.relax import get_calculator, relax_structure

MP_REFERENCE = Path(__file__).parent / "data" / "relax" / "mp_reference.json"
# Keys promised by the build contract; the implementation adds a few descriptive ones.
CONTRACT_KEYS = {"ok", "dynamically_stable", "min_frequency_thz", "n_displacements", "supercell_atoms",
                 "seconds", "note"}


def relaxed(structure: Structure, calc, **kwargs) -> Structure:
    result, out = relax_structure(structure, calc, **{"rattle": 0.0, **kwargs})
    assert result["ok"] and result["converged"], result
    return out


def fcc_cu_primitive() -> Structure:
    return Structure.from_spacegroup("Fm-3m", Lattice.cubic(3.61), ["Cu"], [[0, 0, 0]]).get_primitive_structure()


def fcc_cu_conventional() -> Structure:
    return Structure.from_spacegroup("Fm-3m", Lattice.cubic(3.61), ["Cu"], [[0, 0, 0]])


def bcc_cu() -> Structure:
    return Structure.from_spacegroup("Im-3m", Lattice.cubic(2.87), ["Cu"], [[0, 0, 0]])


def simple_cubic_cu() -> Structure:
    return Structure(Lattice.cubic(2.4), ["Cu"], [[0, 0, 0]])


class Untouchable(Calculator):
    implemented_properties = ["energy", "forces", "stress"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        raise RuntimeError("the potential must not be called for this input")


class Counting(Calculator):
    """EMT that counts force evaluations and, like some potentials, offers no stress."""

    implemented_properties = ["energy", "forces"]

    def __init__(self) -> None:
        super().__init__()
        self._emt = EMT()
        self.evaluations = 0

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.evaluations += 1
        work = atoms.copy()
        work.calc = self._emt
        self.results = {"energy": work.get_potential_energy(), "forces": work.get_forces()}


# ----------------------------------------------------------------------------------------- supercell
def test_supercell_multipliers_use_cell_width_not_vector_length():
    assert supercell_multipliers(Lattice.cubic(4.0), 10.0) == (3, 3, 3)
    assert supercell_multipliers(Lattice.cubic(5.0), 10.0) == (2, 2, 2)
    assert supercell_multipliers(Lattice.cubic(10.0), 10.0) == (1, 1, 1)
    assert supercell_multipliers(Lattice.cubic(12.0), 10.0) == (1, 1, 1)
    assert supercell_multipliers(Lattice.orthorhombic(3.0, 6.0, 11.0), 10.0) == (4, 2, 1)
    # fcc primitive cell of a = 4 A: vectors are 2.83 A long but the cell is only 2.31 A wide.
    primitive = Structure.from_spacegroup("Fm-3m", Lattice.cubic(4.0), ["Cu"], [[0, 0, 0]]).get_primitive_structure()
    assert primitive.lattice.a == pytest.approx(4.0 / np.sqrt(2))
    assert supercell_multipliers(primitive.lattice, 10.0) == (5, 5, 5)
    # Every lattice vector of the resulting supercell is at least the requested length.
    widths = 5 * 4.0 / np.sqrt(3)
    assert widths >= 10.0 > 4 * 4.0 / np.sqrt(3)


def test_odd_repeats_become_even_so_that_the_zone_boundary_fits():
    assert _even_repeats((3, 3, 3)) == (4, 4, 4)
    assert _even_repeats((5, 2, 4)) == (6, 2, 4)
    assert _even_repeats((1, 1, 7)) == (1, 1, 8), "a cell that is already wide enough is not doubled"


# ---------------------------------------------------------------------------------- verdicts with EMT
def test_fcc_copper_is_stable():
    calc = Counting()
    structure = relaxed(fcc_cu_primitive(), EMT())
    result = phonon_check(structure, calc, refine_fmax=None)
    assert tuple(result) == PHONON_KEYS and CONTRACT_KEYS <= set(result)
    assert result["ok"] is True and result["dynamically_stable"] is True and result["refinement"] is None
    # Five repeats reach 10 A; six are used so that the zone boundary fits the supercell.
    assert result["supercell"] == [6, 6, 6] and result["supercell_atoms"] == 216 and result["mesh"] == [6, 6, 6]
    assert result["n_displacements"] == 1
    assert calc.evaluations == 2, "one displaced supercell plus the undisplaced reference"
    # Acoustic modes vanish at the zone centre; nothing is imaginary anywhere on the mesh.
    assert abs(result["min_frequency_thz"]) < 1e-3 and result["min_frequency_qpoint"] == [0.0, 0.0, 0.0]
    # Copper's highest phonon is 7.3 THz in experiment; EMT gives 8.1. A unit error would be far off.
    assert result["max_frequency_thz"] == pytest.approx(8.1, abs=0.3)
    assert result["seconds"] > 0 and "Fm-3m" in result["note"] and RELIABILITY_NOTE in result["note"]
    assert "not relaxed" not in result["note"] and "interpolated" not in result["note"]
    assert "zone boundary" not in result["note"]
    json.dumps(result)


@pytest.mark.parametrize("builder, lowest, supercell", [(bcc_cu, -1.14, [4, 4, 4]), (simple_cubic_cu, -3.42, [6, 6, 6])])
def test_bcc_and_simple_cubic_copper_are_unstable(builder, lowest, supercell):
    structure = relaxed(builder(), EMT())
    result = phonon_check(structure, EMT())
    assert result["ok"] is True and result["dynamically_stable"] is False
    assert result["supercell"] == supercell and result["mesh"] == supercell
    assert result["min_frequency_thz"] == pytest.approx(lowest, abs=0.15)
    assert sorted(abs(x) for x in result["min_frequency_qpoint"]) == [0.0, 0.5, 0.5]
    assert f"lowest mode {result['min_frequency_thz']:.2f} THz" in result["note"]


def test_odd_supercell_is_kept_under_the_atom_limit_and_misses_the_zone_boundary():
    """Simple cubic copper is most unstable at the zone boundary (-3.42 THz). When the even
    supercell is too large the odd one is used, the note says what is not sampled, and the lowest
    mode found is the neighbouring wave vector."""
    structure = relaxed(simple_cubic_cu(), EMT())
    result = phonon_check(structure, EMT(), max_atoms=200)
    assert result["ok"] and result["supercell"] == [5, 5, 5] and result["mesh"] == [5, 5, 5]
    assert "zone boundary not sampled along every axis: an even supercell instead of 5x5x5 would exceed 200 atoms" \
        in result["note"]
    assert result["dynamically_stable"] is False
    assert sorted(abs(x) for x in result["min_frequency_qpoint"]) == [0.0, 0.4, 0.4]
    assert -3.42 < result["min_frequency_thz"] == pytest.approx(-3.27, abs=0.1)


def test_tolerance_decides_the_verdict():
    structure = relaxed(bcc_cu(), EMT())
    assert phonon_check(structure, EMT(), imag_tol_thz=-2.0)["dynamically_stable"] is True
    assert phonon_check(structure, EMT(), imag_tol_thz=-0.3)["dynamically_stable"] is False


def test_conventional_cell_gives_the_same_frequencies_as_the_primitive_cell():
    calc = EMT()
    primitive = phonon_check(relaxed(fcc_cu_primitive(), calc), calc)
    conventional = phonon_check(relaxed(fcc_cu_conventional(), calc), calc)
    assert conventional["ok"] and conventional["dynamically_stable"]
    assert conventional["supercell"] == [4, 4, 4] and conventional["supercell_atoms"] == 256
    assert conventional["max_frequency_thz"] == pytest.approx(primitive["max_frequency_thz"], abs=0.1)


def test_rattled_relaxed_structure_needs_few_displacements_and_gives_the_same_answer():
    calc = EMT()
    start = fcc_cu_conventional()
    start.scale_lattice(start.volume * 1.05)
    result, structure = relax_structure(start, calc, rattle=0.05, seed=4)
    assert result["ok"] and result["converged"]
    loose = phonon_check(structure, calc)                 # symmetry at the 0.1 A tolerance of the relaxation
    tight = phonon_check(structure, calc, symprec=1e-5)   # the residual rattle makes the cell triclinic
    assert loose["ok"] and tight["ok"]
    assert loose["n_displacements"] == 1 and tight["n_displacements"] >= 12
    assert loose["dynamically_stable"] and tight["dynamically_stable"]
    assert loose["max_frequency_thz"] == pytest.approx(tight["max_frequency_thz"], abs=0.2)
    assert "Fm-3m" in loose["note"] and "P1" in tight["note"]


def test_explicit_mesh_and_displacement():
    structure = relaxed(fcc_cu_primitive(), EMT())
    result = phonon_check(structure, EMT(), mesh=(2, 2, 2), displacement=0.02, min_supercell_length=7.0)
    assert result["ok"] and result["mesh"] == [2, 2, 2] and result["supercell"] == [4, 4, 4]
    assert result["max_frequency_thz"] == pytest.approx(8.1, abs=0.4)
    assert "interpolated" not in result["note"], "a 2x2x2 mesh fits a 4x4x4 supercell"


def test_mesh_that_does_not_fit_the_supercell_is_flagged_as_interpolated():
    structure = relaxed(fcc_cu_primitive(), EMT())
    result = phonon_check(structure, EMT(), mesh=np.array([9, 9, 9]), min_supercell_length=7.0)
    assert result["ok"] and result["mesh"] == [9, 9, 9] and result["supercell"] == [4, 4, 4]
    assert "mesh 9x9x9 does not fit the 4x4x4 supercell: frequencies are interpolated" in result["note"]
    assert result["dynamically_stable"] is True, "copper's short-ranged EMT forces interpolate well"


def unrelaxed_cu() -> Structure:
    structure = fcc_cu_conventional()
    structure.translate_sites([0], [0.03, 0.0, 0.0])   # 0.11 A off its site: a force of about 0.4 eV/A
    return structure


def test_unrelaxed_structure_is_called_out_when_checked_as_given():
    result = phonon_check(unrelaxed_cu(), EMT(), refine_fmax=None)
    assert result["ok"] is True and result["refinement"] is None
    assert "the structure is not relaxed with this potential, so the frequencies are unreliable" in result["note"]


def test_relaxation_is_finished_before_the_displacements():
    calc = EMT()
    start = unrelaxed_cu()
    result = phonon_check(start, calc)
    refinement = result["refinement"]
    assert result["ok"] is True and result["dynamically_stable"] is True
    assert set(refinement) == {"fmax", "steps", "converged", "fmax_final", "energy_change_per_atom", "rms_disp",
                               "spacegroup_initial", "spacegroup_final", "structure"}
    assert refinement["fmax"] == 0.005 and refinement["converged"] is True and refinement["fmax_final"] < 0.005
    assert 0 < refinement["steps"] <= phonons_mod.REFINE_MAX_STEPS
    # Per atom, in eV: the displaced atom costs a few meV for the four-atom cell.
    assert -0.02 < refinement["energy_change_per_atom"] < -0.0005
    assert 0.02 < refinement["rms_disp"] < 0.11
    assert refinement["spacegroup_final"] == 225
    assert result["note"].startswith(f"relaxation finished first: {refinement['steps']} steps to ")
    assert "not relaxed" not in result["note"]
    # The refined structure is the one a plain relaxation without rattle arrives at, with the atom back on its site.
    again, expected = relax_structure(start, calc, fmax=0.005, rattle=0.0, max_steps=phonons_mod.REFINE_MAX_STEPS)
    assert again["energy_per_atom"] - again["e0_per_atom"] == pytest.approx(refinement["energy_change_per_atom"], abs=1e-9)
    refined = Structure.from_dict(refinement["structure"])
    assert np.allclose(refined.frac_coords, expected.frac_coords, atol=1e-9)
    assert np.allclose(refined.lattice.matrix, expected.lattice.matrix, atol=1e-9)
    assert not np.allclose(refined.frac_coords, start.frac_coords, atol=1e-3)
    json.dumps(result)


def test_symmetric_saddle_point_survives_the_refinement():
    """Without rattle the refinement cannot leave a symmetric saddle point: bcc copper stays bcc
    and is reported as unstable, with or without refinement."""
    structure = relaxed(bcc_cu(), EMT())
    refined = phonon_check(structure, EMT())
    given = phonon_check(structure, EMT(), refine_fmax=None)
    assert refined["refinement"]["spacegroup_final"] == 229 and refined["dynamically_stable"] is False
    assert refined["min_frequency_thz"] == pytest.approx(given["min_frequency_thz"], abs=0.02)


# ---------------------------------------------------------------------------------- failures as notes
def test_supercell_above_the_atom_limit_is_refused_without_calling_the_model():
    result = phonon_check(fcc_cu_primitive(), Untouchable(), max_atoms=100)
    assert tuple(result) == PHONON_KEYS
    assert result["ok"] is False and result["dynamically_stable"] is None and result["min_frequency_thz"] is None
    assert result["supercell_atoms"] == 125 and result["n_displacements"] == 0
    assert "125 atoms, more than the limit of 100" in result["note"]
    big = Structure(Lattice.cubic(9.0), ["Cu"] * 60, np.random.default_rng(0).random((60, 3)))
    refused = phonon_check(big, Untouchable())  # 2x2x2 of 60 atoms = 480 > 400
    assert refused["ok"] is False and refused["supercell_atoms"] == 480


def test_missing_phonopy_is_reported(monkeypatch):
    monkeypatch.setitem(sys.modules, "phonopy", None)
    result = phonon_check(fcc_cu_primitive(), Untouchable())
    assert result["ok"] is False and result["dynamically_stable"] is None
    assert "phonopy is not installed" in result["note"]


def test_timeout_is_reported():
    result = phonon_check(fcc_cu_primitive(), EMT(), timeout=0.0)
    assert result["ok"] is False and result["dynamically_stable"] is None
    assert result["note"] == "timeout after 0 steps of the refinement"
    result = phonon_check(fcc_cu_primitive(), EMT(), timeout=0.0, refine_fmax=None)
    assert result["ok"] is False and result["dynamically_stable"] is None
    assert result["note"] == "timeout after 0 of 1 displacements"


def test_potential_failure_is_reported_not_raised():
    result = phonon_check(fcc_cu_primitive(), Untouchable())
    assert result["ok"] is False and result["dynamically_stable"] is None and result["refinement"] is None
    assert result["note"] == ("refinement to 0.005 eV/A failed (static_eval_error:RuntimeError); "
                              "refine_fmax=None checks the structure as given")
    result = phonon_check(fcc_cu_primitive(), Untouchable(), refine_fmax=None)
    assert result["ok"] is False and result["dynamically_stable"] is None
    assert result["note"].startswith("phonon calculation failed: RuntimeError")


def test_potential_without_stress_cannot_refine_and_says_so():
    result = phonon_check(fcc_cu_primitive(), Counting())
    assert result["ok"] is False
    assert result["note"].startswith("refinement to 0.005 eV/A failed (relax_error:PropertyNotImplementedError)")


def test_unusable_inputs_are_reported():
    disordered = Structure(Lattice.cubic(3.6), [{"Cu": 0.5, "Au": 0.5}], [[0, 0, 0]])
    empty = Structure(Lattice.cubic(3.6), [], [])
    for bad in (disordered, empty):
        result = phonon_check(bad, Untouchable())
        assert result["ok"] is False and "empty or has partially occupied" in result["note"]
    for mesh in ((4, 4), (0, 4, 4), "dense"):
        result = phonon_check(fcc_cu_primitive(), Untouchable(), mesh=mesh)
        assert result["ok"] is False and "mesh must be" in result["note"]
    for threshold in (0.0, -0.01, "tight", float("nan")):
        result = phonon_check(fcc_cu_primitive(), Untouchable(), refine_fmax=threshold)
        assert result["ok"] is False and "refine_fmax must be a positive number or None" in result["note"]


def test_falls_back_to_no_symmetry_when_the_loose_tolerance_fails(monkeypatch):
    real = phonons_mod._run_phonopy
    tolerances = []

    def flaky(structure, calc, repeats, displacement, mesh, symprec, deadline):
        tolerances.append(symprec)
        if symprec > 1e-4:
            raise ValueError("symmetry search failed")
        return real(structure, calc, repeats, displacement, mesh, symprec, deadline)

    monkeypatch.setattr(phonons_mod, "_run_phonopy", flaky)
    result = phonon_check(relaxed(fcc_cu_primitive(), EMT()), EMT())
    assert tolerances == [0.1, 1e-5]
    assert result["ok"] and result["dynamically_stable"]
    assert "first attempt with tolerance 0.1 A failed (ValueError: symmetry search failed)" in result["note"]


def scripted_runs(monkeypatch, outcomes):
    """Replace the phonopy run by scripted results, one per call; returns the list of tolerances used."""
    tolerances = []

    def fake(structure, calc, repeats, displacement, mesh, symprec, deadline):
        tolerances.append(symprec)
        outcome = outcomes[len(tolerances) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        minimum, symmetry, n_displacements = outcome
        return {"min_frequency_thz": minimum, "max_frequency_thz": 9.0, "min_frequency_qpoint": [0.25, 0.25, 0.25],
                "n_displacements": n_displacements, "symmetry": symmetry, "residual_force": 0.001}

    monkeypatch.setattr(phonons_mod, "_run_phonopy", fake)
    return tolerances


@pytest.mark.parametrize("first, second, stable", [(-0.25, -0.01, True), (-0.20, -0.45, False), (-0.75, -0.2, True)])
def test_marginal_result_is_repeated_with_exact_symmetry_only(monkeypatch, first, second, stable):
    tolerances = scripted_runs(monkeypatch, [(first, "R3m", 6), (second, "P1", 18)])
    result = phonon_check(fcc_cu_primitive(), EMT(), refine_fmax=None)
    assert tolerances == [0.1, 1e-5]
    assert result["ok"] and result["dynamically_stable"] is stable and result["min_frequency_thz"] == second
    assert result["n_displacements"] == 24, "every displaced supercell that was evaluated"
    assert f"lowest mode {first:.2f} THz with symmetry R3m assumed at tolerance 0.1 A is too close to the " \
           "tolerance of -0.3 THz; repeated with exact symmetry only" in result["note"]
    assert "symmetry P1 at tolerance 1e-05 A" in result["note"]


@pytest.mark.parametrize("first, symmetry", [(-0.05, "R3m"), (0.0, "R3m"), (-0.85, "R3m"), (-3.0, "R3m"), (-0.25, "P1")])
def test_clear_result_or_no_assumed_symmetry_is_not_repeated(monkeypatch, first, symmetry):
    tolerances = scripted_runs(monkeypatch, [(first, symmetry, 6)])
    result = phonon_check(fcc_cu_primitive(), EMT(), refine_fmax=None)
    assert tolerances == [0.1]
    assert result["ok"] and result["dynamically_stable"] is (first >= -0.3) and result["n_displacements"] == 6
    assert "too close" not in result["note"]


def test_failed_repeat_leaves_the_first_result_standing(monkeypatch):
    tolerances = scripted_runs(monkeypatch, [(-0.4, "R3m", 6), phonons_mod._Timeout("timeout after 3 of 18 displacements")])
    result = phonon_check(fcc_cu_primitive(), EMT(), refine_fmax=None)
    assert tolerances == [0.1, 1e-5]
    assert result["ok"] and result["dynamically_stable"] is False and result["min_frequency_thz"] == -0.4
    assert result["n_displacements"] == 6
    assert "the repeat with exact symmetry only failed (_Timeout: timeout after 3 of 18 displacements)" in result["note"]


def test_marginal_repeat_end_to_end_on_bcc_copper():
    """A rattled, relaxed bcc copper cell is cubic only approximately. With the tolerance set next
    to its -1.14 THz mode that symmetry is not taken on trust: the repeat keeps only the exact
    symmetry (two equal atoms always have an inversion centre between them: P-1, six displacements
    of one atom) and confirms the value."""
    outcome, structure = relax_structure(bcc_cu(), EMT(), rattle=0.02, seed=0)
    assert outcome["ok"] and outcome["spacegroup_final"] == 229
    result = phonon_check(structure, EMT(), imag_tol_thz=-1.0)
    assert result["ok"] and result["dynamically_stable"] is False
    assert result["n_displacements"] == 1 + 6
    assert result["min_frequency_thz"] == pytest.approx(-1.14, abs=0.05)
    assert "with symmetry Im-3m assumed at tolerance 0.1 A is too close to the tolerance of -1 THz" in result["note"]
    assert "symmetry P-1 at tolerance 1e-05 A" in result["note"]


def test_decorated_structure_is_accepted():
    structure = relaxed(fcc_cu_primitive(), EMT())
    structure.add_oxidation_state_by_element({"Cu": 0})
    assert phonon_check(structure, EMT())["dynamically_stable"] is True


# ----------------------------------------------------------------------------------- MatterSim (slow)
@pytest.fixture(scope="module")
def mattersim():
    """The MatterSim-1M calculator. Skipped when the optional package is absent; an installed but
    broken package is an error, so that a green run never means that nothing was tested."""
    if importlib.util.find_spec("mattersim") is None:
        pytest.skip("the optional package mattersim is not installed")
    return get_calculator("mattersim-1m", default_cache_dir())


@pytest.mark.slow
def test_mattersim_nacl_has_no_imaginary_modes(mattersim):
    nacl = Structure.from_spacegroup("Fm-3m", Lattice.cubic(5.69), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    result, structure = relax_structure(nacl.get_primitive_structure(), mattersim, seed=1)  # rattled, as in a run
    assert result["ok"] and result["converged"]
    phonons = phonon_check(structure, mattersim)
    assert phonons["ok"] is True and phonons["dynamically_stable"] is True
    assert phonons["min_frequency_thz"] > -0.3
    assert phonons["supercell"] == [4, 4, 4] and phonons["supercell_atoms"] == 128 and phonons["mesh"] == [4, 4, 4]
    refinement = phonons["refinement"]
    assert refinement["converged"] and refinement["fmax_final"] < 0.005 and refinement["spacegroup_final"] == 225
    assert abs(refinement["energy_change_per_atom"]) < 1e-3 and refinement["rms_disp"] < 0.05
    # Without the longitudinal-transverse splitting the highest mode of NaCl sits near 7 THz.
    assert phonons["max_frequency_thz"] == pytest.approx(7.0, abs=0.7)


@pytest.mark.slow
def test_mattersim_cubic_zirconia_is_unstable_at_the_zone_boundary(mattersim):
    """Cubic fluorite ZrO2 is the textbook dynamically unstable oxide: an oxygen mode at the X point
    is imaginary in DFT and drives the cubic-to-tetragonal distortion. MatterSim-1M reproduces it
    (measured: -6.5 THz at X). The 3-atom primitive cell cannot express that distortion, so a
    rattled relaxation of it returns to the cubic structure: only the phonon check reveals it."""
    cubic = Structure.from_spacegroup("Fm-3m", Lattice.cubic(5.12), ["Zr", "O"], [[0, 0, 0], [0.25, 0.25, 0.25]])
    structure = relaxed(cubic.get_primitive_structure(), mattersim)
    phonons = phonon_check(structure, mattersim)
    assert phonons["ok"] is True and phonons["supercell_atoms"] == 192
    assert phonons["dynamically_stable"] is False
    assert -8.5 < phonons["min_frequency_thz"] < -4.5
    assert sorted(abs(x) for x in phonons["min_frequency_qpoint"]) == [0.0, 0.5, 0.5]
    rattled, _ = relax_structure(cubic.get_primitive_structure(), mattersim, seed=3)
    assert rattled["spacegroup_final"] == 225, "the primitive cell is too small to leave the cubic phase"


@pytest.mark.slow
def test_mattersim_cubic_batio3_is_unstable_and_its_relaxed_form_is_not(mattersim):
    """Cubic BaTiO3 has the ferroelectric instability at the zone centre (measured: -6.9 THz).
    The rattled relaxation falls into the rhombohedral phase, which has no imaginary mode."""
    cubic = Structure(Lattice.cubic(4.03), ["Ba", "Ti", "O", "O", "O"],
                      [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    saddle = phonon_check(relaxed(cubic, mattersim), mattersim)
    assert saddle["ok"] and saddle["dynamically_stable"] is False
    assert -9.0 < saddle["min_frequency_thz"] < -5.0
    assert saddle["min_frequency_qpoint"] == [0.0, 0.0, 0.0]
    # Three repeats reach 10 A; four are used so that the zone boundary fits the supercell.
    assert saddle["supercell"] == [4, 4, 4] and saddle["supercell_atoms"] == 320 and saddle["n_displacements"] == 3
    assert saddle["refinement"]["spacegroup_final"] == 221, "without rattle the refinement stays on the saddle"

    result, ferroelectric = relax_structure(cubic, mattersim, rattle=0.05, seed=3)
    assert result["ok"] and result["spacegroup_final"] != 221
    ground = phonon_check(ferroelectric, mattersim)
    assert ground["ok"] and ground["dynamically_stable"] is True
    assert ground["min_frequency_thz"] > -0.3
    assert ground["supercell"] == [4, 4, 4] and ground["refinement"]["spacegroup_final"] == result["spacegroup_final"]


@pytest.mark.slow
def test_mattersim_loosely_relaxed_catio3_is_refined_before_it_is_judged(mattersim):
    """The reason for the refinement. Orthorhombic CaTiO3 (stable in experiment) relaxed to the
    default 0.05 eV/A keeps its space group but is not at a minimum of the potential yet: judged
    as given it has a -1.8 THz mode at the zone centre. Finishing the relaxation lowers the energy
    by 0.36 meV/atom, and no imaginary mode is left."""
    entries = {entry["formula"]: entry for entry in json.loads(MP_REFERENCE.read_text())["entries"]}
    result, structure = relax_structure(Structure.from_dict(entries["CaTiO3"]["structure"]), mattersim, seed=1)
    assert result["ok"] and result["converged"] and result["spacegroup_final"] == 62

    as_given = phonon_check(structure, mattersim, refine_fmax=None)
    assert as_given["ok"] and as_given["dynamically_stable"] is False
    assert -2.6 < as_given["min_frequency_thz"] < -1.0 and as_given["min_frequency_qpoint"] == [0.0, 0.0, 0.0]

    refined = phonon_check(structure, mattersim)
    assert refined["ok"] and refined["dynamically_stable"] is True and refined["min_frequency_thz"] > -0.3
    assert refined["supercell"] == [2, 2, 2] and refined["supercell_atoms"] == 160
    refinement = refined["refinement"]
    assert refinement["converged"] and 0 < refinement["steps"] < 500
    assert -2e-3 < refinement["energy_change_per_atom"] < -1e-4, "a fraction of a meV per atom"
    assert 0.01 < refinement["rms_disp"] < 0.15
    assert len(Structure.from_dict(refinement["structure"])) == 20


@pytest.mark.slow
def test_mattersim_anatase_is_stable_and_interpolated_branches_are_not_trusted(mattersim):
    """The reason for judging only wave vectors that fit the supercell. Anatase TiO2 is stable in
    experiment. In a 3x3x4 supercell (10 A wide) MatterSim-1M gives no imaginary mode at the wave
    vectors that fit, while the branches interpolated between them dip to -1.2 THz."""
    conventional = Structure.from_spacegroup("I4_1/amd", Lattice.tetragonal(3.785, 9.514), ["Ti", "O"],
                                             [[0, 0, 0], [0, 0, 0.2081]])
    primitive = SpacegroupAnalyzer(conventional, symprec=0.01).get_primitive_standard_structure()
    structure = relaxed(primitive, mattersim, fmax=0.005, max_steps=1000)
    assert len(structure) == 6

    exact = phonon_check(structure, mattersim, refine_fmax=None, max_atoms=300)
    assert exact["ok"] and exact["supercell"] == [3, 3, 4] and exact["mesh"] == [3, 3, 4]
    assert exact["dynamically_stable"] is True and exact["min_frequency_thz"] > -0.1
    assert "zone boundary not sampled along every axis: an even supercell instead of 3x3x4 would exceed 300 atoms" \
        in exact["note"]

    interpolated = phonon_check(structure, mattersim, refine_fmax=None, max_atoms=300, mesh=(6, 6, 8))
    assert interpolated["ok"] and interpolated["supercell"] == [3, 3, 4]
    assert interpolated["min_frequency_thz"] < -0.6 and interpolated["dynamically_stable"] is False
    assert any(abs(6 * x - round(6 * x)) < 1e-3 and abs(3 * x - round(3 * x)) > 1e-3
               for x in interpolated["min_frequency_qpoint"][:2]), "the dip is at a wave vector that does not fit"
    assert "mesh 6x6x8 does not fit the 3x3x4 supercell: frequencies are interpolated" in interpolated["note"]

    default = phonon_check(structure, mattersim)   # 4x4x4, zone boundary included
    assert default["supercell"] == [4, 4, 4] and default["supercell_atoms"] == 384
    assert default["dynamically_stable"] is True and default["min_frequency_thz"] > -0.1
