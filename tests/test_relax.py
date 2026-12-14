"""Tests of umgen.relax.

Offline tests drive the relaxation code with ASE's EMT potential (copper) and with a calculator
that injects one fault at a chosen moment, so every guard is exercised without a machine-learned
potential. Tests marked ``slow`` load MatterSim-1M; their reference numbers come from the Materials
Project fixture in ``tests/data/relax`` and from the measurements in the MLIP research report.
"""
from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT
from pymatgen.core import Lattice, Structure

import umgen.relax as relax_mod
from umgen.config import default_cache_dir
from umgen.relax import (
    HARD_FLAG_PREFIXES,
    MODELS,
    RELAX_KEYS,
    RelaxPool,
    ensure_checkpoint,
    failed_result,
    get_calculator,
    is_hard_flag,
    relax_structure,
    static_energy,
)

DATA = Path(__file__).parent / "data" / "relax"
# The key set documented on Candidate.relax in umgen/types.py.
CANDIDATE_RELAX_KEYS = {"ok", "model", "energy_kind", "converged", "steps", "seconds", "flags", "e0_per_atom",
                        "energy_per_atom", "energy_total", "vol_ratio", "fmax_final", "rms_disp",
                        "spacegroup_initial", "spacegroup_final"}
# Flags the pipeline treats as fatal (umgen/pipeline.py HARD_RELAX_FLAGS).
PIPELINE_HARD_FLAGS = ("pre_", "abort_", "relax_error", "static_eval_error", "post_atoms_too_close",
                       "post_isolated_atoms", "post_energy_out_of_range", "worker_")
EMT_CU_ENERGY = -0.0070  # eV/atom, relaxed fcc copper with ASE's EMT


# ------------------------------------------------------------------------------------------ helpers
def fcc_cu(a: float = 3.61) -> Structure:
    return Structure.from_spacegroup("Fm-3m", Lattice.cubic(a), ["Cu"], [[0, 0, 0]])


def rocksalt(a: float = 5.69) -> Structure:
    return Structure.from_spacegroup("Fm-3m", Lattice.cubic(a), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])


def with_close_pair(structure: Structure, distance: float) -> Structure:
    """Move site 0 along the line to its nearest neighbour until they are ``distance`` A apart."""
    neighbour = min(structure.get_neighbors(structure[0], 6.0), key=lambda nb: nb.nn_distance)
    direction = (neighbour.coords - structure[0].coords) / neighbour.nn_distance
    moved = structure.copy()
    moved.translate_sites([0], direction * (neighbour.nn_distance - distance), frac_coords=False, to_unit_cell=True)
    return moved


def scaled(structure: Structure, volume_factor: float) -> Structure:
    out = structure.copy()
    out.scale_lattice(structure.volume * volume_factor)
    return out


class Scripted(Calculator):
    """EMT that counts distinct geometries and injects ``fault`` after ``after`` of them."""

    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self, fault: str | None = None, after: int = 0, delay: float = 0.0) -> None:
        super().__init__()
        self._emt = EMT()
        self.fault, self.after, self.delay = fault, after, delay
        self.evaluations = 0

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.evaluations += 1
        if self.delay:
            time.sleep(self.delay)
        work = atoms.copy()
        work.calc = self._emt
        energy, forces, stress = work.get_potential_energy(), work.get_forces(), work.get_stress()
        fault = self.fault if self.evaluations > self.after else None
        if fault == "raise":
            raise RuntimeError("the potential failed")
        if fault == "nan":
            forces = forces * np.nan
        elif fault == "floor":
            energy = -1000.0 * len(atoms)
        elif fault == "ceiling":
            energy = 10.0 * len(atoms)
        elif fault == "explode":
            forces = forces + 5.0e3
        elif fault == "expand":  # a huge constant pressure: the cell grows without bound
            stress = np.array([-1.0, -1.0, -1.0, 0.0, 0.0, 0.0])
        elif fault == "uphill":  # forces that point up the energy surface
            forces, stress = -forces, -stress
        self.results = {"energy": energy, "forces": forces, "stress": stress}


class Flat(Calculator):
    """Constant energy, zero forces and stress: every geometry is already 'converged'."""

    implemented_properties = ["energy", "forces", "stress"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results = {"energy": -1.0 * len(atoms), "forces": np.zeros((len(atoms), 3)), "stress": np.zeros(6)}


class Untouchable(Calculator):
    """Fails the test if the potential is evaluated at all."""

    implemented_properties = ["energy", "forces", "stress"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        raise AssertionError("the potential must not be called for this input")


class Poison:
    """Pickles into a call of ``function(*args)`` that runs when a worker unpickles the job."""

    def __init__(self, function, *args) -> None:
        self.function, self.args = function, args

    def __reduce__(self):
        return self.function, self.args


def collect(pool: RelaxPool, jobs: list) -> dict:
    results = {}
    for key, relax, structure_dict in pool.map(jobs):
        assert key not in results, f"job {key!r} was answered twice"
        results[key] = (relax, structure_dict)
    return results


# -------------------------------------------------------------------------------------------- models
def test_models_metadata():
    assert set(MODELS) == {"mattersim-1m", "sevenn-0", "chgnet"}
    assert MODELS["mattersim-1m"]["energy_kind"] == "uncorrected"
    assert MODELS["sevenn-0"]["energy_kind"] == "uncorrected"
    assert MODELS["chgnet"]["energy_kind"] == "mp2020_corrected"
    assert MODELS["mattersim-1m"]["checkpoint_sha256"] == \
        "28b0b0b0f13efefee06b47ea4c9105a26bd3e2c8396da193430da96b3b49a8be"
    for info in MODELS.values():  # the pipeline copies scalar values into the run metadata
        assert all(isinstance(value, (str, int, float, bool)) for value in info.values())


def test_result_keys_match_candidate_documentation():
    assert set(RELAX_KEYS) == CANDIDATE_RELAX_KEYS
    assert set(failed_result("mattersim-1m", "worker_crash")) == CANDIDATE_RELAX_KEYS
    assert HARD_FLAG_PREFIXES == PIPELINE_HARD_FLAGS


def test_hard_and_soft_flags():
    for flag in ("pre_atoms_too_close", "pre_isolated_atoms", "abort_timeout", "relax_error:RuntimeError",
                 "static_eval_error:ValueError", "post_atoms_too_close", "worker_crash", "worker_timeout"):
        assert is_hard_flag(flag)
    for flag in ("not_converged", "large_volume_change", "energy_increased"):
        assert not is_hard_flag(flag)


def test_failed_result_shape():
    result = failed_result("chgnet", "worker_timeout", seconds=3.5)
    assert result["ok"] is False and result["flags"] == ["worker_timeout"] and result["seconds"] == 3.5
    assert result["model"] == "chgnet" and result["energy_kind"] == "mp2020_corrected"
    assert result["energy_total"] is None and result["energy_per_atom"] is None


# ---------------------------------------------------------------------------------------- checkpoint
def _fake_checkpoint_model(monkeypatch, content: bytes) -> str:
    sha = hashlib.sha256(content).hexdigest()
    monkeypatch.setitem(relax_mod.MODELS, "mattersim-1m", {**MODELS["mattersim-1m"], "checkpoint_sha256": sha})
    return sha


def _forbid_fetching(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("no download expected")
    monkeypatch.setattr(relax_mod, "_fetch_with_git", refuse)
    monkeypatch.setattr(relax_mod, "_fetch_with_mattersim", refuse)


def test_ensure_checkpoint_bundled_weights_and_unknown_model(tmp_path):
    assert ensure_checkpoint("sevenn-0", tmp_path) is None
    assert ensure_checkpoint("chgnet", tmp_path) is None
    with pytest.raises(ValueError, match="unknown model"):
        ensure_checkpoint("mace", tmp_path)


def test_ensure_checkpoint_uses_verified_cache_file(tmp_path, monkeypatch):
    _fake_checkpoint_model(monkeypatch, b"weights")
    _forbid_fetching(monkeypatch)
    target = tmp_path / "models" / "mattersim-v1.0.0-1M.pth"
    target.parent.mkdir()
    target.write_bytes(b"weights")
    assert ensure_checkpoint("mattersim-1m", tmp_path) == target


def test_ensure_checkpoint_git_route_replaces_corrupt_file(tmp_path, monkeypatch):
    _fake_checkpoint_model(monkeypatch, b"weights")
    target = tmp_path / "models" / "mattersim-v1.0.0-1M.pth"
    target.parent.mkdir()
    target.write_bytes(b"truncated download")
    commands = []

    def fake_git(command, **kwargs):
        commands.append(command)
        assert kwargs["timeout"] > 0 and kwargs["check"] is False
        if command[1] == "clone":
            Path(command[-1]).mkdir()
        else:  # checkout of the one file
            repo = Path(command[2])
            (repo / "pretrained_models").mkdir()
            (repo / command[-1]).write_bytes(b"weights")
        return relax_mod.subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(relax_mod.subprocess, "run", fake_git)
    monkeypatch.setattr(relax_mod, "_fetch_with_mattersim",
                        lambda *a: (_ for _ in ()).throw(AssertionError("git should have been enough")))
    assert ensure_checkpoint("mattersim-1m", tmp_path) == target
    assert target.read_bytes() == b"weights"
    # The two commands verified in this container (research/mlip_facts.md).
    assert commands[0][:7] == ["git", "clone", "--quiet", "--depth", "1", "--filter=blob:none", "--no-checkout"]
    assert commands[0][7] == "https://github.com/microsoft/mattersim.git"
    assert commands[1][:2] == ["git", "-C"] and commands[1][3:] == \
        ["checkout", "--quiet", "HEAD", "--", "pretrained_models/mattersim-v1.0.0-1M.pth"]
    assert list(target.parent.iterdir()) == [target], "temporary clone must be removed"


def test_ensure_checkpoint_falls_back_to_mattersim_downloader(tmp_path, monkeypatch):
    _fake_checkpoint_model(monkeypatch, b"weights")

    def git_refused(name, target, sha256):
        raise RuntimeError("`git clone` failed: could not resolve host")

    def downloader(name, target, sha256):
        target.write_bytes(b"weights")

    monkeypatch.setattr(relax_mod, "_fetch_with_git", git_refused)
    monkeypatch.setattr(relax_mod, "_fetch_with_mattersim", downloader)
    path = ensure_checkpoint("mattersim-1m", tmp_path)
    assert path == tmp_path / "models" / "mattersim-v1.0.0-1M.pth" and path.read_bytes() == b"weights"


def test_ensure_checkpoint_rejects_wrong_checksum_and_explains(tmp_path, monkeypatch):
    sha = _fake_checkpoint_model(monkeypatch, b"weights")

    def fake_git(command, **kwargs):
        if command[1] == "clone":
            Path(command[-1]).mkdir()
        else:
            repo = Path(command[2])
            (repo / "pretrained_models").mkdir()
            (repo / command[-1]).write_bytes(b"something else")
        return relax_mod.subprocess.CompletedProcess(command, 0, "", "")

    def downloader(name, target, sha256):
        raise ConnectionError("raw.githubusercontent.com unreachable")

    monkeypatch.setattr(relax_mod.subprocess, "run", fake_git)
    monkeypatch.setattr(relax_mod, "_fetch_with_mattersim", downloader)
    with pytest.raises(RuntimeError) as caught:
        ensure_checkpoint("mattersim-1m", tmp_path)
    message = str(caught.value)
    assert "checksum mismatch" in message and "ConnectionError" in message
    assert str(tmp_path / "models" / "mattersim-v1.0.0-1M.pth") in message and sha in message
    assert not (tmp_path / "models" / "mattersim-v1.0.0-1M.pth").exists(), "an unverified file must not be installed"


def test_ensure_checkpoint_reports_failing_git_command(tmp_path, monkeypatch):
    _fake_checkpoint_model(monkeypatch, b"weights")
    monkeypatch.setattr(relax_mod.subprocess, "run", lambda command, **kwargs:
                        relax_mod.subprocess.CompletedProcess(command, 128, "", "fatal: unable to access"))
    monkeypatch.setattr(relax_mod, "_fetch_with_mattersim",
                        lambda *a: (_ for _ in ()).throw(OSError("offline")))
    with pytest.raises(RuntimeError, match="git clone.*unable to access"):
        ensure_checkpoint("mattersim-1m", tmp_path)


# ---------------------------------------------------------------------------------------- calculator
def test_get_calculator_unknown_model():
    with pytest.raises(ValueError, match="unknown model"):
        get_calculator("orb-v3")


@pytest.mark.parametrize("model", ["sevenn-0", "chgnet"])
def test_get_calculator_missing_package_says_how_to_install(model):
    if importlib.util.find_spec(MODELS[model]["package"]) is not None:
        pytest.skip(f"{MODELS[model]['package']} is installed here")
    with pytest.raises(ImportError) as caught:
        get_calculator(model)
    assert f"pip install {MODELS[model]['requirement']}" in str(caught.value)


def test_get_calculator_broken_package_becomes_helpful_import_error(tmp_path, monkeypatch):
    def broken(model):
        raise RuntimeError("operator torchvision::nms does not exist")

    monkeypatch.setattr(relax_mod, "_require_package", lambda model: None)
    monkeypatch.setattr(relax_mod, "ensure_checkpoint", lambda model, cache_dir: tmp_path / "x.pth")
    monkeypatch.setattr(relax_mod, "_import_backend", broken)
    with pytest.raises(ImportError) as caught:
        get_calculator("mattersim-1m", tmp_path)
    assert "torchvision::nms" in str(caught.value) and "download.pytorch.org/whl/cpu" in str(caught.value)


# ----------------------------------------------------------------------------------- relax_structure
def test_relaxes_expanded_rattled_copper_back_to_the_ground_state():
    calc = EMT()
    reference, relaxed_reference = relax_structure(fcc_cu(), calc, rattle=0.0)
    result, relaxed = relax_structure(scaled(fcc_cu(), 1.08), calc, rattle=0.08, seed=5)
    for r in (reference, result):
        assert set(r) == CANDIDATE_RELAX_KEYS
        assert r["ok"] and r["converged"] and r["flags"] == []
        assert r["model"] == "EMT" and r["energy_kind"] == "uncorrected"
        assert r["fmax_final"] <= 0.05 and r["steps"] > 0 and r["seconds"] > 0
        assert r["energy_total"] == pytest.approx(4 * r["energy_per_atom"], abs=1e-12)
        assert r["spacegroup_initial"] == 225 and r["spacegroup_final"] == 225
    assert reference["energy_per_atom"] == pytest.approx(EMT_CU_ENERGY, abs=2e-4)
    assert result["energy_per_atom"] == pytest.approx(reference["energy_per_atom"], abs=1e-3)
    assert result["e0_per_atom"] > result["energy_per_atom"] + 0.05
    assert result["vol_ratio"] == pytest.approx(relaxed_reference.volume / (1.08 * fcc_cu().volume), rel=5e-3)
    assert relaxed.volume == pytest.approx(relaxed_reference.volume, rel=5e-3)
    assert result["rms_disp"] < 0.02, "the rattle must relax away"
    assert reference["rms_disp"] == pytest.approx(0.0, abs=1e-9)
    assert len(relaxed) == 4 and relaxed.composition.reduced_formula == "Cu"
    assert not relaxed.site_properties and all(0 <= x < 1 for x in relaxed.frac_coords.ravel())


def test_same_seed_is_bit_identical_and_seed_changes_the_start():
    structure = scaled(fcc_cu(), 1.05)
    first, s1 = relax_structure(structure, EMT(), seed=11)
    again, s2 = relax_structure(structure, EMT(), seed=11)
    other, _ = relax_structure(structure, EMT(), seed=12)
    assert first["energy_total"] == again["energy_total"] and first["steps"] == again["steps"]
    assert np.array_equal(s1.frac_coords, s2.frac_coords) and np.array_equal(s1.lattice.matrix, s2.lattice.matrix)
    assert other["e0_per_atom"] != first["e0_per_atom"]
    assert other["energy_per_atom"] == pytest.approx(first["energy_per_atom"], abs=1e-3)


def test_invalid_seed_is_the_callers_error():
    with pytest.raises(ValueError):
        relax_structure(fcc_cu(), EMT(), seed=-1)


def test_input_structure_is_not_modified_and_decorations_are_ignored():
    structure = fcc_cu()
    structure.add_oxidation_state_by_element({"Cu": 0})
    structure.add_site_property("magmom", [0.5] * 4)
    before = structure.copy()
    result, relaxed = relax_structure(structure, EMT(), seed=1)
    assert result["ok"]
    assert structure == before
    assert all(site.specie.symbol == "Cu" and not hasattr(site.specie, "oxi_state") for site in relaxed)


def test_guard_costs_no_extra_model_evaluation():
    calc = Scripted()
    result, _ = relax_structure(scaled(fcc_cu(), 1.05), calc, seed=1)
    assert result["converged"] and result["steps"] >= 5
    assert calc.evaluations == result["steps"] + 1  # the starting point plus one geometry per step


def test_atoms_too_close_are_rejected_before_the_model_is_called():
    # Na-Cl at 0.3, 0.8 and 1.4 A: ratios 0.11, 0.30 and 0.52 of the covalent-radius sum.
    for distance in (0.3, 0.8, 1.4):
        bad = with_close_pair(rocksalt(), distance)
        result, returned = relax_structure(bad, Untouchable(), rattle=0.0)
        assert result["flags"] == ["pre_atoms_too_close"] and result["ok"] is False
        assert result["steps"] == 0 and result["energy_total"] is None and result["e0_per_atom"] is None
        assert returned is bad
    # 1.8 A (ratio 0.67) is above the 0.60 threshold: the model is asked (and here refuses).
    result, _ = relax_structure(with_close_pair(rocksalt(), 1.8), Untouchable(), rattle=0.0)
    assert result["flags"] == ["static_eval_error:AssertionError"]


def test_dilute_cells_are_rejected_as_isolated_atoms():
    # Tenfold volume puts Na-Cl at 6.1 A: beyond every model cutoff, zero forces, garbage energy.
    for factor in (4.0, 10.0):
        result, _ = relax_structure(scaled(rocksalt(), factor), Untouchable())
        assert result["flags"] == ["pre_isolated_atoms"] and result["ok"] is False
        assert result["converged"] is False and result["energy_total"] is None
    molecule_in_a_box = Structure(Lattice.cubic(15.0), ["Cu", "Cu"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    assert relax_structure(molecule_in_a_box, Untouchable())[0]["flags"] == ["pre_isolated_atoms"]


def test_invalid_structures_are_rejected_without_raising():
    disordered = Structure(Lattice.cubic(3.6), [{"Cu": 0.5, "Au": 0.5}], [[0, 0, 0]])
    empty = Structure(Lattice.cubic(3.6), [], [])
    flat_cell = Structure(Lattice([[3.6, 0, 0], [0, 3.6, 0], [3.6, 3.6, 0]]), ["Cu"], [[0, 0, 0]])
    not_a_number = Structure(Lattice.cubic(3.6), ["Cu", "Cu"], [[0, 0, 0], [0.5, float("nan"), 0.5]])
    for bad in (disordered, empty, flat_cell, not_a_number):
        result, returned = relax_structure(bad, Untouchable())
        assert result["flags"] == ["pre_invalid_structure"] and not result["ok"]
        assert returned is bad and set(result) == CANDIDATE_RELAX_KEYS


@pytest.mark.parametrize("fault, after, flag", [
    ("raise", 0, "static_eval_error:RuntimeError"),
    ("floor", 0, "pre_energy_out_of_range"),
    ("ceiling", 0, "pre_energy_out_of_range"),
    ("nan", 0, "abort_non_finite"),
    ("raise", 3, "relax_error:RuntimeError"),
    ("nan", 3, "abort_non_finite"),
    ("floor", 3, "abort_energy_below_floor"),
    ("explode", 8, "abort_force_explosion"),
    ("expand", 1, "abort_volume_runaway"),
])
def test_hard_failures_are_flagged_not_raised(fault, after, flag):
    structure = scaled(fcc_cu(), 1.10)
    result, returned = relax_structure(structure, Scripted(fault, after), rattle=0.1, seed=3, fmax=1e-4, max_steps=200)
    assert result["flags"] == [flag], result
    assert result["ok"] is False and is_hard_flag(flag)
    assert result["energy_total"] is None and result["energy_per_atom"] is None
    assert returned is structure, "a failed relaxation hands back the input structure"
    assert set(result) == CANDIDATE_RELAX_KEYS


def test_force_explosion_is_tolerated_during_the_first_steps():
    # Atoms 0.3 A apart gave forces of 3,900 eV/A and still recovered with MatterSim, so the limit
    # only applies after step 5.
    result, _ = relax_structure(scaled(fcc_cu(), 1.10), Scripted("explode", 2), rattle=0.1, seed=3, max_steps=200)
    assert result["flags"] == ["abort_force_explosion"] and result["steps"] == 6


def test_timeout_aborts_the_optimisation():
    start = time.perf_counter()
    result, _ = relax_structure(scaled(fcc_cu(), 1.10), Scripted(delay=0.05), rattle=0.1, fmax=1e-6, timeout=0.3)
    assert result["flags"] == ["abort_timeout"] and not result["ok"]
    assert 1 <= result["steps"] <= 8
    assert time.perf_counter() - start < 5.0


def test_soft_flags_keep_the_result_usable():
    # Step limit.
    result, relaxed = relax_structure(scaled(fcc_cu(), 1.10), EMT(), rattle=0.1, seed=3, max_steps=2)
    assert result["flags"] == ["not_converged"] and result["ok"] and not result["converged"]
    assert result["steps"] == 2 and result["energy_total"] is not None and len(relaxed) == 4
    # Volume shrinks to 0.43 of the start: energy is right, the volume guess of the generator was not.
    result, _ = relax_structure(scaled(fcc_cu(), 2.3), EMT(), rattle=0.0)
    assert result["flags"] == ["large_volume_change"] and result["ok"] and result["converged"]
    assert result["vol_ratio"] == pytest.approx(0.43, abs=0.01)
    assert result["energy_per_atom"] == pytest.approx(EMT_CU_ENERGY, abs=1e-3)
    # Forces that point uphill.
    result, _ = relax_structure(fcc_cu(), Scripted("uphill", 0), rattle=0.05, seed=3, max_steps=3)
    assert result["flags"] == ["not_converged", "energy_increased"] and result["ok"]
    assert result["energy_per_atom"] > result["e0_per_atom"] + 1e-3


def test_fused_atoms_after_relaxation_are_a_hard_failure():
    # Cu-Cu at 1.72 A is 0.65 of the covalent-radius sum: allowed in (>= 0.60), not allowed out (< 0.70).
    squeezed = fcc_cu(a=1.72 * np.sqrt(2))
    result, returned = relax_structure(squeezed, Flat(), rattle=0.0)
    assert result["flags"] == ["post_atoms_too_close"] and result["ok"] is False
    assert result["converged"] and result["energy_per_atom"] == pytest.approx(-1.0)
    assert returned is squeezed


def test_rms_displacement_uses_minimum_image_and_ignores_rigid_shifts():
    atoms = Atoms("Cu2", cell=[4.0, 4.0, 4.0], scaled_positions=[[0.05, 0.5, 0.5], [0.5, 0.5, 0.5]], pbc=True)
    start = np.array([[0.95, 0.5, 0.5], [0.5, 0.5, 0.5]])
    # Atom 0 crossed the cell boundary by 0.1 of 4 A; after removing the mean both moved by 0.2 A.
    assert relax_mod._rms_displacement(start, atoms) == pytest.approx(0.2, abs=1e-12)
    shifted = atoms.copy()
    shifted.positions += [1.3, -0.7, 0.2]
    assert relax_mod._rms_displacement(start, shifted) == pytest.approx(0.2, abs=1e-12)
    # A change of cell shape alone is not an atomic displacement.
    strained = atoms.copy()
    strained.set_cell([4.4, 3.8, 4.1], scale_atoms=True)
    assert relax_mod._rms_displacement(atoms.get_scaled_positions(), strained) == pytest.approx(0.0, abs=1e-12)


def test_rms_displacement_reports_a_frozen_rattle():
    result, _ = relax_structure(fcc_cu(), Flat(), rattle=0.05, seed=2)
    expected = np.random.default_rng(2).normal(scale=0.05, size=(4, 3))
    expected -= expected.mean(axis=0)
    assert result["rms_disp"] == pytest.approx(np.sqrt((expected ** 2).sum(axis=1).mean()), rel=1e-9)
    assert result["vol_ratio"] == pytest.approx(1.0)


def test_static_energy():
    calc = EMT()
    structure = fcc_cu()
    energy = static_energy(structure, calc)
    relaxed_from_here, _ = relax_structure(structure, calc, rattle=0.0)
    assert energy == pytest.approx(4 * relaxed_from_here["e0_per_atom"], abs=1e-12)
    with pytest.raises(ValueError, match="pre_isolated_atoms"):
        static_energy(scaled(rocksalt(), 10.0), Untouchable())
    with pytest.raises(ValueError, match="pre_atoms_too_close"):
        static_energy(with_close_pair(rocksalt(), 0.3), Untouchable())
    with pytest.raises(ValueError, match="partially occupied"):
        static_energy(Structure(Lattice.cubic(3.6), [{"Cu": 0.5, "Au": 0.5}], [[0, 0, 0]]), calc)
    with pytest.raises(ValueError, match="non-finite"):
        static_energy(structure, _NotANumber())
    assert np.isfinite(static_energy(scaled(fcc_cu(), 10.0), calc, check=False))


class _NotANumber(Calculator):
    implemented_properties = ["energy"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results = {"energy": float("nan")}


# ---------------------------------------------------------------------------------------------- pool
def _copper_jobs(n: int) -> list:
    return [(f"cu-{i}", scaled(fcc_cu(), 1.0 + 0.02 * i).as_dict(), 100 + i) for i in range(n)]


def test_pool_in_process_answers_every_job():
    jobs = _copper_jobs(2) + [
        ("close", with_close_pair(rocksalt(), 0.3).as_dict(), 1),
        ("garbage", {"not": "a structure"}, 2),
        ("dilute", scaled(rocksalt(), 10.0).as_dict(), 3),
    ]
    with RelaxPool("emt", workers=1, calculator_factory=EMT) as pool:
        keys = [key for key, _, _ in pool.map(jobs)]
        assert keys == [job[0] for job in jobs], "in-process results keep the input order"
        results = collect(pool, jobs)
        assert list(pool.map([])) == []
    for key in ("cu-0", "cu-1"):
        relax, structure_dict = results[key]
        assert relax["ok"] and relax["model"] == "emt" and relax["energy_kind"] == "uncorrected"
        assert Structure.from_dict(structure_dict).composition.reduced_formula == "Cu"
    assert results["close"][0]["flags"] == ["pre_atoms_too_close"] and results["close"][1] is None
    assert results["dilute"][0]["flags"] == ["pre_isolated_atoms"] and results["dilute"][1] is None
    assert results["garbage"][0]["flags"][0].startswith("worker_error:") and results["garbage"][1] is None
    assert all(set(relax) == CANDIDATE_RELAX_KEYS for relax, _ in results.values())


def test_pool_settings_reach_the_relaxation():
    job = [("cu", scaled(fcc_cu(), 1.10).as_dict(), 7)]
    with RelaxPool("emt", workers=0, calculator_factory=EMT, max_steps=2, rattle=0.1) as pool:
        relax, structure_dict = collect(pool, job)["cu"]
    direct, relaxed = relax_structure(scaled(fcc_cu(), 1.10), EMT(), max_steps=2, rattle=0.1, seed=7)
    assert relax["flags"] == ["not_converged"] and relax["steps"] == 2
    assert relax["energy_total"] == direct["energy_total"]
    assert Structure.from_dict(structure_dict) == relaxed


def test_pool_rejects_unknown_model_at_construction():
    with pytest.raises(ValueError, match="unknown model"):
        RelaxPool("mace-mp-0")


def test_pool_workers_survive_crashes_hangs_and_bad_jobs():
    jobs = _copper_jobs(4) + [
        ("close", with_close_pair(rocksalt(), 0.3).as_dict(), 1),
        ("crash", Poison(os._exit, 3), 2),            # the worker process dies while reading the job
        ("garbage", {"not": "a structure"}, 3),
        ("unreadable", Poison(int, "not a number"), 4),  # unpickling raises inside the worker
        ("hang", Poison(time.sleep, 600), 5),          # the worker never answers
    ]
    with RelaxPool("emt", workers=2, calculator_factory=EMT, timeout=30.0) as pool:
        pool.hard_timeout = 3.0
        started = time.perf_counter()
        results = collect(pool, jobs)
        assert time.perf_counter() - started < 60.0
        assert set(results) == {job[0] for job in jobs}
        # The pool is still usable: the dead workers were replaced.
        again = collect(pool, _copper_jobs(3))
        assert all(relax["ok"] for relax, _ in again.values()) and len(again) == 3
    assert not pool._workers
    for i in range(4):
        relax, structure_dict = results[f"cu-{i}"]
        assert relax["ok"] and relax["converged"] and structure_dict is not None
        assert relax["energy_per_atom"] == pytest.approx(EMT_CU_ENERGY, abs=1e-3)
    assert results["close"][0]["flags"] == ["pre_atoms_too_close"]
    assert results["crash"][0]["flags"] == ["worker_crash"]
    assert results["hang"][0]["flags"] == ["worker_timeout"] and results["hang"][0]["seconds"] >= 3.0
    assert results["unreadable"][0]["flags"] == ["worker_error:ValueError"]
    assert results["garbage"][0]["flags"][0].startswith("worker_error:")
    for key in ("close", "crash", "hang", "unreadable", "garbage"):
        relax, structure_dict = results[key]
        assert relax["ok"] is False and structure_dict is None and is_hard_flag(relax["flags"][0])
        assert set(relax) == CANDIDATE_RELAX_KEYS


def test_pool_results_do_not_depend_on_the_number_of_workers():
    jobs = _copper_jobs(5)
    with RelaxPool("emt", workers=1, calculator_factory=EMT) as pool:
        serial = collect(pool, jobs)
    with RelaxPool("emt", workers=2, calculator_factory=EMT) as pool:
        parallel = collect(pool, jobs)
    assert set(serial) == set(parallel)
    for key in serial:
        assert parallel[key][0]["energy_total"] == serial[key][0]["energy_total"]
        assert parallel[key][0]["steps"] == serial[key][0]["steps"]
        assert parallel[key][1] == serial[key][1]


def test_pool_abandoned_iteration_does_not_leak_into_the_next_call():
    with RelaxPool("emt", workers=2, calculator_factory=EMT) as pool:
        iterator = pool.map(_copper_jobs(6))
        next(iterator)
        iterator.close()
        results = collect(pool, [("other", fcc_cu().as_dict(), 1)])
    assert set(results) == {"other"} and results["other"][0]["ok"]


def test_pool_that_cannot_start_any_worker_raises():
    factory = functools.partial(int, "not a calculator")  # raises ValueError in every worker
    with RelaxPool("emt", workers=2, calculator_factory=factory) as pool:
        with pytest.raises(RuntimeError, match="no relaxation worker could be started: ValueError"):
            list(pool.map(_copper_jobs(2)))


def test_pool_reports_missing_package_before_starting_workers(monkeypatch):
    def missing(model):
        raise ImportError("model needs the Python package 'mattersim'")
    monkeypatch.setattr(relax_mod, "_require_package", missing)
    with RelaxPool("mattersim-1m", workers=2) as pool:
        with pytest.raises(ImportError, match="mattersim"):
            list(pool.map(_copper_jobs(1)))
        assert not pool._workers


# ----------------------------------------------------------------------------------- MatterSim (slow)
@pytest.fixture(scope="module")
def mattersim():
    """The MatterSim-1M calculator. Skipped when the optional package is absent; an installed but
    broken package is an error, so that a green run never means that nothing was tested."""
    if importlib.util.find_spec("mattersim") is None:
        pytest.skip("the optional package mattersim is not installed")
    return get_calculator("mattersim-1m", default_cache_dir())


@pytest.fixture(scope="module")
def mp_reference() -> dict:
    entries = json.loads((DATA / "mp_reference.json").read_text())["entries"]
    return {e["formula"]: (Structure.from_dict(e["structure"]), e["uncorrected_energy_per_atom"]) for e in entries}


@pytest.mark.slow
def test_mattersim_checkpoint_in_cache_is_verified():
    path = default_cache_dir() / "models" / MODELS["mattersim-1m"]["checkpoint"]
    if not path.is_file():
        pytest.skip("checkpoint not in the cache")
    assert ensure_checkpoint("mattersim-1m", default_cache_dir()) == path
    assert path.stat().st_size == 17_932_943


@pytest.mark.slow
def test_mattersim_nacl_matches_materials_project(mattersim, mp_reference):
    structure, mp_energy = mp_reference["NaCl"]
    assert mp_energy == pytest.approx(-3.388147555)
    result, relaxed = relax_structure(structure, mattersim, seed=1)
    assert result["ok"] and result["converged"] and result["flags"] == []
    assert result["model"] == "mattersim-1m" and result["energy_kind"] == "uncorrected"
    assert abs(result["energy_per_atom"] - mp_energy) < 0.03
    assert result["energy_total"] == pytest.approx(2 * result["energy_per_atom"])
    assert result["spacegroup_initial"] == 225 and result["spacegroup_final"] == 225
    assert 0.97 < result["vol_ratio"] < 1.03 and result["rms_disp"] < 0.05
    assert relaxed.composition.reduced_formula == "NaCl" and len(relaxed) == 2
    # The static energy of the MP structure is already that close (measured MAE 0.014 eV/atom).
    assert abs(static_energy(structure, mattersim) / 2 - mp_energy) < 0.03


@pytest.mark.slow
@pytest.mark.parametrize("formula", ["NaCl", "CaTiO3"])
def test_mattersim_expanded_rattled_cell_returns_to_the_same_energy(mattersim, mp_reference, formula):
    structure, mp_energy = mp_reference[formula]
    reference, _ = relax_structure(structure, mattersim, seed=1)
    perturbed, _ = relax_structure(scaled(structure, 1.08), mattersim, rattle=0.08, seed=2)
    assert reference["ok"] and perturbed["ok"] and perturbed["converged"]
    # Research: at most 1.4 meV/atom difference over 34 stable compounds.
    assert abs(perturbed["energy_per_atom"] - reference["energy_per_atom"]) < 0.005
    assert perturbed["vol_ratio"] == pytest.approx(1 / 1.08, abs=0.02)
    assert abs(reference["energy_per_atom"] - mp_energy) < 0.03


@pytest.mark.slow
def test_mattersim_is_deterministic(mattersim, mp_reference):
    structure, _ = mp_reference["NaCl"]
    start = scaled(structure, 1.05)
    first, s1 = relax_structure(start, mattersim, seed=42)
    again, s2 = relax_structure(start, mattersim, seed=42)
    assert first["energy_total"] == pytest.approx(again["energy_total"], abs=1e-6)
    assert first["steps"] == again["steps"]
    assert np.allclose(s1.frac_coords, s2.frac_coords, atol=1e-8)


@pytest.mark.slow
def test_mattersim_bad_inputs_are_rejected(mattersim):
    close, _ = relax_structure(with_close_pair(rocksalt(), 0.3), mattersim)
    assert close["flags"] == ["pre_atoms_too_close"] and not close["ok"]
    dilute, _ = relax_structure(scaled(rocksalt(), 10.0), mattersim)
    assert dilute["flags"] == ["pre_isolated_atoms"] and not dilute["ok"]
    # Without the guard the model answers: an "energy" for atoms that do not interact at all.
    garbage = static_energy(scaled(rocksalt(), 10.0), mattersim, check=False) / 8
    assert garbage > -1.5, "isolated atoms should be far above the crystal energy of -3.39 eV/atom"


@pytest.mark.slow
def test_mattersim_rattle_lets_cubic_batio3_fall_into_the_ferroelectric_phase(mattersim):
    cubic = Structure(Lattice.cubic(4.03), ["Ba", "Ti", "O", "O", "O"],
                      [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    symmetric, _ = relax_structure(cubic, mattersim, rattle=0.0)
    rattled, _ = relax_structure(cubic, mattersim, rattle=0.05, seed=3)
    assert symmetric["ok"] and symmetric["spacegroup_final"] == 221
    assert rattled["ok"] and rattled["spacegroup_final"] != 221
    # Measured: R3m, 11.7 meV/atom below the cubic saddle point.
    assert rattled["energy_per_atom"] < symmetric["energy_per_atom"] - 0.005
    assert rattled["rms_disp"] > 0.03


@pytest.mark.slow
def test_mattersim_pool_answers_every_job(mattersim, mp_reference):
    nacl, mp_energy = mp_reference["NaCl"]
    jobs = [
        ("nacl-a", nacl.as_dict(), 1),
        ("nacl-b", scaled(nacl, 1.08).as_dict(), 2),
        ("close", with_close_pair(rocksalt(), 0.3).as_dict(), 3),
        ("dilute", scaled(rocksalt(), 10.0).as_dict(), 4),
        ("crash", Poison(os._exit, 1), 5),
        ("garbage", {"lattice": None}, 6),
    ]
    with RelaxPool("mattersim-1m", default_cache_dir(), workers=2) as pool:
        results = collect(pool, jobs)
    assert set(results) == {job[0] for job in jobs}
    for key in ("nacl-a", "nacl-b"):
        relax, structure_dict = results[key]
        assert relax["ok"] and relax["converged"] and relax["model"] == "mattersim-1m"
        assert abs(relax["energy_per_atom"] - mp_energy) < 0.03
        assert Structure.from_dict(structure_dict).composition.reduced_formula == "NaCl"
    assert results["close"][0]["flags"] == ["pre_atoms_too_close"]
    assert results["dilute"][0]["flags"] == ["pre_isolated_atoms"]
    assert results["crash"][0]["flags"] == ["worker_crash"]
    assert results["garbage"][0]["flags"][0].startswith("worker_error:")
    assert all(results[key][1] is None for key in ("close", "dilute", "crash", "garbage"))
    # Same job, same seed, in this process: identical to the worker's answer.
    local, _ = relax_structure(nacl, mattersim, seed=1)
    assert results["nacl-a"][0]["energy_total"] == pytest.approx(local["energy_total"], abs=1e-6)
    assert results["nacl-a"][0]["steps"] == local["steps"]


# ---------------------------------------------------------------------------------------------- live
@pytest.mark.live
def test_checkpoint_download_through_github(tmp_path):
    """The git partial clone is the only route that works where raw.githubusercontent.com is blocked."""
    path = ensure_checkpoint("mattersim-1m", tmp_path)
    assert path == tmp_path / "models" / "mattersim-v1.0.0-1M.pth"
    assert path.stat().st_size == 17_932_943
    assert hashlib.sha256(path.read_bytes()).hexdigest() == MODELS["mattersim-1m"]["checkpoint_sha256"]
    assert [p.name for p in path.parent.iterdir()] == [path.name]
