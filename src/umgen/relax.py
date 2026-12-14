"""Structure relaxation with a machine-learned interatomic potential, guarded against bad inputs.

Every candidate is relaxed (atomic positions and cell) with ASE's FIRE optimiser driving a
universal potential on CPU. The potentials were tested on deliberately broken inputs before this
module was written, and each guard below answers a failure that was actually observed:

* atoms 0.3 A apart: SevenNet-0 returned -4.7 million eV/atom and CHGNet fused the atoms into an
  unphysical low-energy state, so close contacts are rejected before the model is called;
* a cell expanded tenfold: every atom sits beyond the model's cutoff, forces are exactly zero and
  the optimiser reports "converged" at step 0 with a meaningless energy, so isolated atoms are
  rejected before the model is called;
* runaway volume, exploding forces and non-finite numbers abort the optimisation;
* a relaxation that needs more than a twofold volume change, does not converge, or ends above its
  starting energy still yields an energy, but carries a flag that lowers the confidence score.

Units: energies in eV (``energy_total`` for the whole cell, ``*_per_atom`` per atom), lengths in A,
forces in eV/A. MatterSim and SevenNet predict raw PBE-like energies (``energy_kind`` "uncorrected",
to be MP2020-corrected by :mod:`umgen.energy`); CHGNet predicts already corrected energies.

MatterSim's batched inference is never used: with batch sizes above one it returned wrong energies
for 117 to 124 of 125 test structures in this software stack (errors up to 2.3 eV/atom). All
evaluations here go through the ASE calculator, one structure at a time.
"""
from __future__ import annotations

import hashlib
import importlib.util
import logging
import os
import signal
import subprocess
import sys
import tempfile
import time
import warnings
from collections import deque
from dataclasses import dataclass
from multiprocessing import connection as mp_connection
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from ase.filters import FrechetCellFilter
from ase.neighborlist import neighbor_list
from ase.optimize import FIRE
from pymatgen.core import Lattice, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from .config import default_cache_dir

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------------------------- models
#: Supported potentials. Only scalar values, so the mapping can be copied into a run's metadata.
#: ``energy_kind`` says which energy scale the model predicts (measured on 125 experimental
#: Materials Project entries): "uncorrected" energies need the MP2020 corrections before they are
#: compared with the Materials Project hull, "mp2020_corrected" energies are used as they are.
#: ``energy_mae_ev_per_atom`` is the static-energy error against that scale and
#: ``ehull_mae_ev_per_atom`` the error in energy above the hull for 34 stable compounds; both are
#: in-distribution numbers and optimistic for new chemistry.
MODELS: dict[str, dict[str, Any]] = {
    "mattersim-1m": {
        "label": "MatterSim-v1.0.0-1M",
        "energy_kind": "uncorrected",
        "package": "mattersim",
        "requirement": "mattersim==1.2.5",
        "extra": "mattersim",
        "checkpoint": "mattersim-v1.0.0-1M.pth",
        "checkpoint_sha256": "28b0b0b0f13efefee06b47ea4c9105a26bd3e2c8396da193430da96b3b49a8be",
        "license": "MIT",
        "energy_mae_ev_per_atom": 0.014,
        "ehull_mae_ev_per_atom": 0.016,
    },
    "sevenn-0": {
        "label": "SevenNet-0 (11 July 2024)",
        "energy_kind": "uncorrected",
        "package": "sevenn",
        "requirement": "sevenn==0.13.0",
        "extra": "sevenn",
        "license": "MIT",
        "energy_mae_ev_per_atom": 0.019,
        "ehull_mae_ev_per_atom": 0.021,
    },
    "chgnet": {
        "label": "CHGNet 0.3.0",
        "energy_kind": "mp2020_corrected",
        "package": "chgnet",
        "requirement": "chgnet==0.4.2",
        "extra": "chgnet",
        "license": "Modified BSD",
        "energy_mae_ev_per_atom": 0.042,
        "ehull_mae_ev_per_atom": 0.045,
    },
}

MATTERSIM_REPOSITORY = "https://github.com/microsoft/mattersim.git"
_GIT_TIMEOUT = 300.0  # seconds for each git command; the 18 MB checkpoint took 1.8 s when measured

# ------------------------------------------------------------------------------------------- guards
#: Before relaxation: smallest allowed distance divided by the sum of the two covalent radii.
#: Na-Cl at 1.4 A (ratio 0.52) is rejected, at 1.8 A (0.67) it relaxes to the correct energy.
PRE_MIN_DIST_RATIO = 0.60
#: After relaxation; relaxed real structures had ratios from 0.89 (P-O) upwards.
POST_MIN_DIST_RATIO = 0.70
#: An atom with no neighbour within this multiple of the covalent-radius sum is isolated.
ISOLATED_FACTOR = 1.6
#: Final volume over initial volume outside this range is flagged but the energy is kept.
SOFT_VOLUME_RATIO = (0.5, 2.0)
#: Leaving this range during the optimisation aborts it.
ABORT_VOLUME_RATIO = (0.3, 3.0)
#: Largest force component (eV/A) tolerated after the first five steps.
ABORT_FORCE = 1.0e3
#: Plausible range of the starting energy (eV/atom); the floor also applies during and after relaxation.
ENERGY_FLOOR = -20.0
ENERGY_CEILING = 5.0
#: A final energy this much above the starting energy (eV/atom) is flagged.
ENERGY_INCREASE_TOLERANCE = 1.0e-3
#: Tolerance (A) for the space groups reported before and after relaxation. It is the Materials
#: Project's value and loose enough to see through the residual of the symmetry-breaking rattle.
SYMPREC = 0.1

#: A flag starting with one of these prefixes means the result has no usable energy or structure.
#: Every other flag ("not_converged", "large_volume_change", "energy_increased") is a caveat only.
HARD_FLAG_PREFIXES = ("pre_", "abort_", "relax_error", "static_eval_error", "post_atoms_too_close",
                      "post_isolated_atoms", "post_energy_out_of_range", "worker_")

RELAX_KEYS = ("ok", "model", "energy_kind", "converged", "steps", "seconds", "flags", "e0_per_atom",
              "energy_per_atom", "energy_total", "vol_ratio", "fmax_final", "rms_disp",
              "spacegroup_initial", "spacegroup_final")

Job = tuple[Any, dict, int]
JobResult = tuple[Any, dict, dict | None]


class _Abort(Exception):
    """Raised by the per-step guard to stop an optimisation; the message becomes the flag suffix."""


def is_hard_flag(flag: str) -> bool:
    """True when ``flag`` marks a relaxation whose energy and structure must not be used."""
    return flag.startswith(HARD_FLAG_PREFIXES)


# ---------------------------------------------------------------------------------------- checkpoint
def _model_info(model: str) -> dict[str, Any]:
    try:
        return MODELS[model]
    except KeyError:
        raise ValueError(f"unknown model {model!r}; choose one of {sorted(MODELS)}") from None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _install_file(source: Path, target: Path, sha256: str) -> None:
    """Move ``source`` to ``target`` after verifying its checksum; raises RuntimeError on mismatch."""
    actual = _sha256(source)
    if actual != sha256:
        raise RuntimeError(f"checksum mismatch for {target.name}: expected {sha256}, got {actual}")
    os.replace(source, target)  # atomic, so a concurrent reader never sees a partial file


def _fetch_with_git(name: str, target: Path, sha256: str) -> None:
    """Fetch one checkpoint from the MatterSim repository with a blob-less partial clone.

    Only github.com is contacted and only the requested file is downloaded. This is the route that
    works where raw.githubusercontent.com (MatterSim's own download host) is blocked.
    """
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".fetch-") as tmp:
        repo = Path(tmp) / "mattersim"
        commands = (
            ["git", "clone", "--quiet", "--depth", "1", "--filter=blob:none", "--no-checkout",
             MATTERSIM_REPOSITORY, str(repo)],
            ["git", "-C", str(repo), "checkout", "--quiet", "HEAD", "--", f"pretrained_models/{name}"],
        )
        for command in commands:
            done = subprocess.run(command, capture_output=True, text=True, timeout=_GIT_TIMEOUT, check=False,
                                  env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})  # fail instead of asking
            if done.returncode != 0:
                raise RuntimeError(f"`{' '.join(command[:2])}` failed: {done.stderr.strip()[:300]}")
        _install_file(repo / "pretrained_models" / name, target, sha256)


def _fetch_with_mattersim(name: str, target: Path, sha256: str) -> None:
    """Fetch one checkpoint with MatterSim's own downloader (raw.githubusercontent.com).

    The downloader sets no timeout of its own; it is only the second choice.
    """
    from mattersim.utils.download_utils import download_checkpoint

    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".fetch-") as tmp:
        download_checkpoint(name, save_folder=tmp)
        _install_file(Path(tmp) / name, target, sha256)


def ensure_checkpoint(model: str, cache_dir: Path | str | None = None) -> Path | None:
    """Make sure the weights of ``model`` are on disk and intact.

    Returns:
        Path of the verified checkpoint, or None for models whose weights ship inside their
        Python package (SevenNet-0, CHGNet).

    For MatterSim the file ``<cache_dir>/models/<checkpoint>`` is used when its SHA-256 matches.
    Otherwise it is fetched, first with a git partial clone of the MatterSim repository, then with
    MatterSim's own downloader, and verified before it replaces anything.

    Raises:
        ValueError: unknown model name.
        RuntimeError: the checkpoint could not be obtained; the message names both failures and
            says where to put a manually downloaded file.
    """
    info = _model_info(model)
    name = info.get("checkpoint")
    if name is None:
        return None
    sha256 = info["checkpoint_sha256"]
    target = Path(cache_dir if cache_dir is not None else default_cache_dir()) / "models" / name
    if target.is_file():
        if _sha256(target) == sha256:
            return target
        logger.warning("checkpoint %s is corrupt (checksum mismatch); fetching it again", target)
    target.parent.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    for label, fetch in (("git partial clone of github.com/microsoft/mattersim", _fetch_with_git),
                         ("MatterSim's downloader", _fetch_with_mattersim)):
        try:
            fetch(name, target, sha256)
        except Exception as exc:  # noqa: BLE001 - git missing, network refused, checksum mismatch, ...
            failures.append(f"{label}: {type(exc).__name__}: {str(exc)[:300]}")
            continue
        logger.info("fetched %s with %s", target, label)
        return target
    raise RuntimeError(
        f"could not obtain the {info['label']} checkpoint. " + "; ".join(failures) + ". "
        f"Download pretrained_models/{name} from https://github.com/microsoft/mattersim yourself and "
        f"save it as {target} (expected SHA-256 {sha256})."
    )


# ---------------------------------------------------------------------------------------- calculator
def _require_package(model: str) -> None:
    """Raise an ImportError that says how to install the package behind ``model`` when it is missing."""
    info = _model_info(model)
    if importlib.util.find_spec(info["package"]) is None:
        raise ImportError(
            f"model {model!r} needs the Python package '{info['package']}', which is not installed. "
            "Install CPU PyTorch first (pip install torch --index-url https://download.pytorch.org/whl/cpu), "
            f"then `pip install {info['requirement']}` (or `pip install 'umgen[{info['extra']}]'`)."
        )


def _import_backend(model: str) -> Callable[[Path | None], Any]:
    """Import the package of ``model``; returns a function that builds its CPU calculator."""
    if model == "mattersim-1m":
        from mattersim.forcefield import MatterSimCalculator

        # An absolute path is essential: given the bare file name, MatterSim ignores the argument
        # and downloads into the home directory instead.
        return lambda checkpoint: MatterSimCalculator.from_checkpoint(str(Path(checkpoint).resolve()), device="cpu")
    if model == "sevenn-0":
        from sevenn.calculator import SevenNetCalculator

        return lambda checkpoint: SevenNetCalculator("7net-0", device="cpu")
    from chgnet.model import CHGNet  # "chgnet"; unknown names never get here
    from chgnet.model.dynamics import CHGNetCalculator

    return lambda checkpoint: CHGNetCalculator(model=CHGNet.load(verbose=False, use_device="cpu"), use_device="cpu")


def get_calculator(model: str = "mattersim-1m", cache_dir: Path | str | None = None) -> Any:
    """Build the ASE calculator of ``model`` on CPU.

    The potential's package is imported here, not at module import, so that the rest of umgen works
    without any potential installed. The returned calculator carries ``umgen_model`` so that
    :func:`relax_structure` can label its results. Thread counts are left to the caller.

    Raises:
        ValueError: unknown model name.
        ImportError: the package is missing or broken; the message says how to install or repair it.
        RuntimeError: the MatterSim checkpoint could not be obtained.
    """
    _require_package(model)
    checkpoint = ensure_checkpoint(model, cache_dir)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # deprecation noise from torch, e3nn and friends at load time
        try:
            build = _import_backend(model)
        except Exception as exc:  # noqa: BLE001
            # Seen in practice: a CUDA build of torchvision next to CPU torch makes `import mattersim`
            # die with "RuntimeError: operator torchvision::nms does not exist".
            raise ImportError(
                f"the package behind model {model!r} is installed but cannot be imported "
                f"({type(exc).__name__}: {str(exc)[:200]}). A frequent cause is torch, torchvision and "
                "torchaudio coming from different builds; reinstall all three from one index, for example "
                "`pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu`."
            ) from exc
        calc = build(checkpoint)
    calc.umgen_model = model
    return calc


def _identify(calc: Any, model: str | None) -> tuple[str, str]:
    """Model label and energy kind recorded in a result."""
    name = model or getattr(calc, "umgen_model", None) or type(calc).__name__
    return name, MODELS.get(name, {}).get("energy_kind", "uncorrected")


# ------------------------------------------------------------------------------------------ geometry
def _to_atoms(structure: Structure) -> Atoms:
    """ASE atoms with plain elements; ValueError for empty or disordered structures."""
    if len(structure) == 0:
        raise ValueError("structure has no sites")
    if not structure.is_ordered:
        raise ValueError("structure has partially occupied or mixed sites")
    return Atoms(numbers=[site.specie.Z for site in structure], cell=structure.lattice.matrix,
                 scaled_positions=structure.frac_coords, pbc=True)


def _to_structure(atoms: Atoms) -> Structure:
    """Plain-element pymatgen structure, same site order, coordinates wrapped into the cell."""
    return Structure(Lattice(atoms.cell.array), atoms.get_chemical_symbols(),
                     atoms.get_scaled_positions(wrap=True))


def _min_dist_ratio(atoms: Atoms) -> float:
    """Smallest interatomic distance over the covalent-radius sum of the pair (periodic images included)."""
    i, j, d = neighbor_list("ijd", atoms, 4.0)
    if len(d) == 0:
        return float("inf")
    z = atoms.numbers
    return float((d / (covalent_radii[z[i]] + covalent_radii[z[j]])).min())


def _n_isolated(atoms: Atoms) -> int:
    """Number of atoms without any neighbour within ``ISOLATED_FACTOR`` covalent-radius sums."""
    i, j, d = neighbor_list("ijd", atoms, 6.0)
    z = atoms.numbers
    bonded = d < ISOLATED_FACTOR * (covalent_radii[z[i]] + covalent_radii[z[j]])
    has_neighbour = np.zeros(len(atoms), dtype=bool)
    has_neighbour[i[bonded]] = True
    return int((~has_neighbour).sum())


def _spacegroup(structure: Structure) -> int | None:
    try:
        return int(SpacegroupAnalyzer(structure, symprec=SYMPREC).get_space_group_number())
    except Exception as exc:  # noqa: BLE001 - spglib fails in several ways on degenerate cells
        logger.debug("space group detection failed: %s", exc)
        return None


def _rms_displacement(frac_initial: np.ndarray, atoms: Atoms) -> float:
    """RMS displacement (A) of the atoms between the start and the relaxed geometry.

    Displacements are taken in fractional coordinates with the minimum-image convention and mapped
    to Cartesian with the relaxed cell, so a pure change of cell size or shape counts as zero. The
    mean displacement is removed first: a rigid shift of all atoms (the rattle causes a small one)
    is not a structural change.
    """
    delta = atoms.cell.scaled_positions(atoms.positions) - frac_initial
    delta -= np.round(delta)
    delta -= delta.mean(axis=0)
    cartesian = delta @ atoms.cell.array
    return float(np.sqrt((cartesian ** 2).sum(axis=1).mean()))


def _geometry_problem(atoms: Atoms, min_ratio: float, stage: str) -> str | None:
    if _min_dist_ratio(atoms) < min_ratio:
        return f"{stage}_atoms_too_close"
    if _n_isolated(atoms) > 0:
        return f"{stage}_isolated_atoms"
    return None


# ---------------------------------------------------------------------------------------- relaxation
def _blank_result(model: str, energy_kind: str) -> dict[str, Any]:
    result: dict[str, Any] = dict.fromkeys(RELAX_KEYS)
    result.update(ok=False, model=model, energy_kind=energy_kind, converged=False, steps=0, seconds=0.0, flags=[])
    return result


def failed_result(model: str, flag: str, seconds: float = 0.0) -> dict[str, Any]:
    """A ``Candidate.relax`` dict for a job that produced no relaxation at all (crash, timeout, bad input)."""
    result = _blank_result(model, MODELS.get(model, {}).get("energy_kind", "uncorrected"))
    result["flags"].append(flag)
    result["seconds"] = float(seconds)
    return result


def relax_structure(structure: Structure, calc: Any, *, fmax: float = 0.05, max_steps: int = 400,
                    rattle: float = 0.05, seed: int = 0, timeout: float = 600.0,
                    model: str | None = None) -> tuple[dict[str, Any], Structure]:
    """Relax atomic positions and cell of ``structure`` with FIRE; never raises for a bad structure.

    The atoms are first displaced by seeded Gaussian noise (``rattle`` is its standard deviation in
    A per Cartesian component). Without it a symmetric candidate stays on its symmetric saddle
    point; with it, 4 of 12 unstable Materials Project structures fell into a known ground state.

    Args:
        structure: ordered structure; oxidation states and site properties are ignored.
        calc: ASE calculator giving energy, forces and stress.
        fmax: convergence threshold (eV/A) on atomic forces and on the cell gradient.
        max_steps: FIRE step limit. Reaching it gives the soft flag "not_converged".
        rattle: standard deviation of the symmetry-breaking displacement; 0 disables it.
        seed: seed of the rattle. Equal inputs and seeds give bit-identical results.
        timeout: seconds after which the optimisation is aborted (checked after every step).
        model: label stored in the result; defaults to the one :func:`get_calculator` attached to
            ``calc``. Calculators unknown to :data:`MODELS` are assumed to return uncorrected energies.

    Returns:
        ``(relax, relaxed)``. ``relax`` has exactly the keys of ``Candidate.relax`` (see
        :data:`RELAX_KEYS`); values that were never computed are None. ``ok`` is True when no hard
        flag was raised (see :func:`is_hard_flag`), so the energy and structure are usable; soft
        flags may still be present. ``energy_total`` is for the returned cell, which has the same
        atoms in the same order as the input. ``fmax_final`` is the quantity the optimiser tested:
        the largest norm among atomic forces and cell-gradient rows. ``rms_disp`` and
        ``spacegroup_initial`` refer to the input structure before the rattle. ``relaxed`` is the
        final geometry as plain elements, or the input structure when a hard flag was raised.
    """
    t_start = time.perf_counter()
    name, energy_kind = _identify(calc, model)
    result = _blank_result(name, energy_kind)
    # Drawn before anything else so that an invalid seed is reported as the caller's error it is.
    displacement = np.random.default_rng(seed).normal(scale=max(float(rattle), 0.0), size=(len(structure), 3))

    def finish(flag: str | None = None, final: Structure | None = None) -> tuple[dict[str, Any], Structure]:
        if flag is not None:
            result["flags"].append(flag)
        result["ok"] = not any(is_hard_flag(f) for f in result["flags"])
        result["seconds"] = time.perf_counter() - t_start
        return result, final if final is not None and result["ok"] else structure

    try:
        atoms = _to_atoms(structure)
        n = len(atoms)
        volume_initial = float(atoms.get_volume())
        if not (np.isfinite(atoms.positions).all() and np.isfinite(volume_initial) and volume_initial > 1e-6):
            raise ValueError("degenerate cell or non-finite coordinates")
        frac_initial = atoms.cell.scaled_positions(atoms.positions)
        result["spacegroup_initial"] = _spacegroup(_to_structure(atoms))
        atoms.positions += displacement
        problem = _geometry_problem(atoms, PRE_MIN_DIST_RATIO, "pre")
    except Exception as exc:  # noqa: BLE001 - disordered, empty, singular lattice, ...
        logger.debug("structure rejected before relaxation: %s", exc)
        return finish("pre_invalid_structure")
    if problem is not None:
        return finish(problem)
    atoms.calc = calc
    try:
        e0 = float(atoms.get_potential_energy()) / n
    except Exception as exc:  # noqa: BLE001 - whatever the potential raises on an input it cannot digest
        return finish("static_eval_error:" + type(exc).__name__)
    if not np.isfinite(e0) or not ENERGY_FLOOR <= e0 <= ENERGY_CEILING:
        return finish("pre_energy_out_of_range")
    result["e0_per_atom"] = e0

    cell_filter = FrechetCellFilter(atoms)
    optimiser = FIRE(cell_filter, logfile=None)

    def guard() -> None:
        # Energy and forces of the current geometry are cached by the calculator and reused by the
        # optimiser's next step, so this costs no extra model evaluation.
        energy = atoms.get_potential_energy() / n
        force = np.abs(atoms.get_forces()).max()
        ratio = atoms.get_volume() / volume_initial
        if not (np.isfinite(energy) and np.isfinite(force)):
            raise _Abort("non_finite")
        if energy < ENERGY_FLOOR:
            raise _Abort("energy_below_floor")
        if force > ABORT_FORCE and optimiser.get_number_of_steps() > 5:
            raise _Abort("force_explosion")
        if not ABORT_VOLUME_RATIO[0] < ratio < ABORT_VOLUME_RATIO[1]:
            raise _Abort("volume_runaway")
        if time.perf_counter() - t_start > timeout:
            raise _Abort("timeout")

    optimiser.attach(guard, interval=1)
    failure = None
    try:
        result["converged"] = bool(optimiser.run(fmax=fmax, steps=max_steps))
    except _Abort as abort:
        failure = f"abort_{abort}"
    except Exception as exc:  # noqa: BLE001 - numerical failure inside the potential or the optimiser
        failure = "relax_error:" + type(exc).__name__
    result["steps"] = int(optimiser.get_number_of_steps())
    if failure is not None:
        return finish(failure)

    try:
        e1 = float(atoms.get_potential_energy()) / n
        result["fmax_final"] = float(np.linalg.norm(cell_filter.get_forces(), axis=1).max())
        vol_ratio = float(atoms.get_volume()) / volume_initial
        result.update(energy_per_atom=e1, energy_total=e1 * n, vol_ratio=vol_ratio,
                      rms_disp=_rms_displacement(frac_initial, atoms))
        problem = _geometry_problem(atoms, POST_MIN_DIST_RATIO, "post")
        relaxed = _to_structure(atoms)
    except Exception as exc:  # noqa: BLE001
        return finish("relax_error:" + type(exc).__name__)
    flags = result["flags"]
    if not result["converged"]:
        flags.append("not_converged")
    if problem is not None:
        flags.append(problem)
    if not SOFT_VOLUME_RATIO[0] <= vol_ratio <= SOFT_VOLUME_RATIO[1]:
        flags.append("large_volume_change")
    if e1 > e0 + ENERGY_INCREASE_TOLERANCE:
        flags.append("energy_increased")
    if not np.isfinite(e1) or e1 < ENERGY_FLOOR:
        flags.append("post_energy_out_of_range")
    result["spacegroup_final"] = _spacegroup(relaxed)
    return finish(final=relaxed)


def static_energy(structure: Structure, calc: Any, *, check: bool = True) -> float:
    """Total energy (eV, whole cell) of ``structure`` as given: no rattle, no relaxation.

    Args:
        check: apply the pre-relaxation geometry guards first. Leave it on unless the structure is
            known to be sane: on overlapping or isolated atoms the potentials return numbers that
            look like energies but are not.

    Raises:
        ValueError: empty or disordered structure, a geometry guard failed, or the energy is not finite.
    """
    atoms = _to_atoms(structure)
    if check:
        problem = _geometry_problem(atoms, PRE_MIN_DIST_RATIO, "pre")
        if problem is not None:
            raise ValueError(f"static energy refused: {problem}")
    atoms.calc = calc
    energy = float(atoms.get_potential_energy())
    if not np.isfinite(energy):
        raise ValueError("the potential returned a non-finite energy")
    return energy


# ---------------------------------------------------------------------------------------------- pool
def _run_job(calc: Any, model: str, job: Job, settings: dict[str, Any]) -> JobResult:
    """Relax one job. Any exception becomes a failed result, so a bad job cannot stop a batch."""
    t_start = time.perf_counter()
    key = None
    try:
        key, structure_dict, seed = job
        structure = Structure.from_dict(structure_dict)
        result, relaxed = relax_structure(structure, calc, seed=int(seed), model=model, **settings)
    except Exception as exc:  # noqa: BLE001
        logger.debug("job %r failed", key, exc_info=True)
        return key, failed_result(model, "worker_error:" + type(exc).__name__, time.perf_counter() - t_start), None
    return key, result, relaxed.as_dict() if result["ok"] else None


def _worker_main(conn: Any, model: str, cache_dir: str, settings: dict[str, Any],
                 calculator_factory: Callable[[], Any] | None) -> None:
    """Entry point of a worker process: load one calculator, then relax jobs until told to stop."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the parent handles Ctrl-C and shuts the workers down
    warnings.simplefilter("ignore")
    try:
        from loguru import logger as loguru_logger  # MatterSim logs every model load through loguru

        loguru_logger.disable("mattersim")
    except ImportError:
        pass
    try:
        if calculator_factory is None:
            import torch

            torch.set_num_threads(1)  # one thread per worker scaled linearly; more threads oversubscribe
            calc = get_calculator(model, cache_dir)
        else:
            calc = calculator_factory()
            if "torch" in sys.modules:
                sys.modules["torch"].set_num_threads(1)
    except BaseException as exc:  # noqa: BLE001 - reported to the parent, which decides what to do
        conn.send(("init_error", f"{type(exc).__name__}: {str(exc)[:300]}"))
        return
    conn.send(("ready", None))
    while True:
        try:
            job = conn.recv()
        except (EOFError, OSError):  # the parent is gone
            return
        except Exception as exc:  # noqa: BLE001 - the job could not be unpickled; the stream is still intact
            conn.send(("job_error", type(exc).__name__))
            continue
        if job is None:
            return
        conn.send(("done", _run_job(calc, model, job, settings)))


@dataclass
class _Worker:
    process: Any
    conn: Any
    state: str = "starting"          # "starting" -> "idle" <-> "busy"
    job: Job | None = None
    since: float = 0.0               # time.perf_counter() of the last state change


class RelaxPool:
    """Relax many structures in parallel worker processes, one calculator per worker.

    Usage::

        with RelaxPool("mattersim-1m", cache_dir, workers=4) as pool:
            for key, relax, structure_dict in pool.map(jobs):   # job = (key, structure.as_dict(), seed)
                ...

    Results arrive in completion order (in input order when ``workers`` is 0 or 1), each with the
    key of its job. ``structure_dict`` is None whenever ``relax["ok"]`` is False. Results do not
    depend on the number of workers: every job carries its own seed.

    Workers are separate processes started with the "spawn" method, each pinned to one torch thread
    (the fastest layout measured on four cores). They are managed directly instead of through
    ``multiprocessing.Pool`` because a ``Pool`` silently loses the task of a worker that dies and
    then waits for it forever. Here a job always comes back:

    * a worker that crashes yields the flag "worker_crash" for its job and is replaced;
    * a worker that exceeds ``hard_timeout`` seconds on one job is killed ("worker_timeout");
      normally the optimiser's own guard stops earlier with "abort_timeout";
    * an exception inside a job yields "worker_error:<type>".

    Configuration errors (unknown model, missing or broken package, checkpoint not obtainable, no
    worker ever managed to start) are raised from :meth:`map` instead, because they would fail every
    job in the same way.

    ``workers`` of 0 or 1 runs the jobs in the calling process with the same code path, without
    crash isolation and without the hard timeout.

    Args:
        calculator_factory: optional picklable callable returning an ASE calculator, used instead
            of ``get_calculator(model, cache_dir)``; ``model`` is then only the label of the results.
    """

    #: Seconds a worker may take to import its libraries and load the model.
    startup_timeout = 600.0
    #: Workers lost while starting or idle (so not because of a job) since the last finished job.
    #: Beyond this number no more workers are started and the remaining jobs are failed.
    max_worker_losses = 3
    _poll_seconds = 0.5

    def __init__(self, model: str = "mattersim-1m", cache_dir: Path | str | None = None, workers: int = 4,
                 fmax: float = 0.05, max_steps: int = 400, rattle: float = 0.05, timeout: float = 600.0, *,
                 calculator_factory: Callable[[], Any] | None = None) -> None:
        if calculator_factory is None:
            _model_info(model)
        self.model = model
        self.cache_dir = Path(cache_dir if cache_dir is not None else default_cache_dir())
        self.workers = max(int(workers), 0)
        self.settings = {"fmax": float(fmax), "max_steps": int(max_steps), "rattle": float(rattle),
                         "timeout": float(timeout)}
        #: Wall-clock limit for one job in a worker process, generous enough for the in-job guard
        #: (``timeout``) to fire first and for the final bookkeeping.
        self.hard_timeout = float(timeout) + max(60.0, 0.25 * float(timeout))
        self.calculator_factory = calculator_factory
        self._context = get_context("spawn")
        self._workers: list[_Worker] = []
        self._calc: Any = None
        self._prepared = False
        self._worker_losses = 0
        self._start_error = ""
        self._ever_ready = False

    # ------------------------------------------------------------------------------ context manager
    def __enter__(self) -> "RelaxPool":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close(graceful=exc_type is None)

    def close(self, graceful: bool = True) -> None:
        """Stop all worker processes. The pool can be used again; workers are restarted on demand."""
        for worker in self._workers:
            if graceful and worker.state != "busy":
                try:
                    worker.conn.send(None)
                    worker.process.join(5.0)
                except (OSError, ValueError):
                    pass
            self._stop(worker)
        self._workers.clear()
        self._calc = None

    # ------------------------------------------------------------------------------------------ map
    def map(self, jobs: Iterable[Job]) -> Iterator[JobResult]:
        """Relax ``jobs`` and yield ``(key, relax_dict, structure_dict | None)`` for every one of them."""
        jobs = list(jobs)
        if not jobs:
            return
        if self.workers <= 1:
            if self._calc is None:
                self._calc = (self.calculator_factory() if self.calculator_factory is not None
                              else get_calculator(self.model, self.cache_dir))
            for job in jobs:
                yield _run_job(self._calc, self.model, job, self.settings)
            return
        if not self._prepared:
            if self.calculator_factory is None:
                _require_package(self.model)
                ensure_checkpoint(self.model, self.cache_dir)  # once, in the parent, not once per worker
            self._prepared = True
        yield from self._map_in_workers(jobs)

    def _map_in_workers(self, jobs: list[Job]) -> Iterator[JobResult]:
        pending = deque(jobs)
        try:
            while pending or any(w.state == "busy" for w in self._workers):
                done: list[JobResult] = []
                self._start_workers(len(pending) + sum(w.state == "busy" for w in self._workers))
                if not self._workers:  # none could be started
                    detail = self._start_error or "the worker processes died while starting"
                    if not self._ever_ready:
                        raise RuntimeError(f"no relaxation worker could be started: {detail}")
                    logger.error("relaxation workers can no longer be started (%s); failing %d jobs",
                                 detail, len(pending))
                    while pending:
                        yield self._failure(pending.popleft(), "worker_init_error:" + detail.split(":")[0])
                    return
                for worker in list(self._workers):
                    if worker.state == "idle" and pending:
                        job = pending.popleft()
                        if not self._dispatch(worker, job, done):
                            pending.appendleft(job)  # it never reached the worker: another one takes it
                handles = [w.conn for w in self._workers] + [w.process.sentinel for w in self._workers]
                ready = set(mp_connection.wait(handles, timeout=self._poll_seconds))
                now = time.perf_counter()
                for worker in list(self._workers):
                    if worker.conn in ready:
                        self._receive(worker, done)
                    if worker.process.sentinel in ready or not worker.process.is_alive():
                        self._drain(worker, done)
                        self._retire(worker, done, "worker_crash")
                    elif worker.state == "busy" and now - worker.since > self.hard_timeout:
                        self._retire(worker, done, "worker_timeout")
                    elif worker.state == "starting" and now - worker.since > self.startup_timeout:
                        self._start_error = "TimeoutError: worker did not start in time"
                        self._retire(worker, done, "worker_crash")
                yield from done
        finally:
            # Reached with busy workers only when the caller abandons the iteration. Their results
            # would otherwise be mistaken for results of the next call.
            for worker in [w for w in self._workers if w.state == "busy"]:
                self._workers.remove(worker)
                self._stop(worker)

    # -------------------------------------------------------------------------------------- helpers
    def _failure(self, job: Job, flag: str, seconds: float = 0.0) -> JobResult:
        try:
            key = job[0]
        except Exception:  # noqa: BLE001 - a malformed job still gets an answer
            key = None
        return key, failed_result(self.model, flag, seconds), None

    def _start_workers(self, needed: int) -> None:
        target = min(self.workers, needed)
        while len(self._workers) < target and self._worker_losses < self.max_worker_losses:
            parent_end, child_end = self._context.Pipe(duplex=True)
            process = self._context.Process(
                target=_worker_main, name="umgen-relax-worker", daemon=True,
                args=(child_end, self.model, str(self.cache_dir), self.settings, self.calculator_factory))
            process.start()
            child_end.close()
            self._workers.append(_Worker(process, parent_end, since=time.perf_counter()))

    def _dispatch(self, worker: _Worker, job: Job, done: list[JobResult]) -> bool:
        """Send ``job`` to an idle worker. Returns False when the worker turned out to be dead."""
        try:
            worker.conn.send(job)
        except OSError:  # broken pipe: the worker died while idle
            self._retire(worker, done, "worker_crash")
            return False
        except Exception as exc:  # noqa: BLE001 - the job cannot be pickled; nothing was sent
            done.append(self._failure(job, "worker_error:" + type(exc).__name__))
            return True
        worker.state, worker.job, worker.since = "busy", job, time.perf_counter()
        return True

    def _receive(self, worker: _Worker, done: list[JobResult]) -> bool:
        """Handle one message of ``worker``. Returns False when its pipe is closed."""
        try:
            kind, payload = worker.conn.recv()
        except (EOFError, OSError):
            return False  # the process is exiting; the caller sees its sentinel and retires it
        if kind == "ready":
            worker.state, worker.since = "idle", time.perf_counter()
            self._ever_ready = True
        elif kind == "init_error":
            self._start_error = str(payload)
            logger.warning("relaxation worker failed to start: %s", payload)
        elif worker.job is not None:
            if kind == "done":
                done.append(payload)
            else:  # "job_error"
                done.append(self._failure(worker.job, f"worker_error:{payload}",
                                          time.perf_counter() - worker.since))
            worker.state, worker.job, worker.since = "idle", None, time.perf_counter()
            self._worker_losses = 0
        return True

    def _drain(self, worker: _Worker, done: list[JobResult]) -> None:
        """Read what a dead worker managed to send before it died."""
        try:
            while worker.conn.poll() and self._receive(worker, done):
                pass
        except (OSError, ValueError):
            pass

    def _retire(self, worker: _Worker, done: list[JobResult], flag: str) -> None:
        """Remove a dead or stuck worker; its unfinished job, if any, is reported with ``flag``."""
        self._workers.remove(worker)
        if worker.state == "busy" and worker.job is not None:
            logger.warning("relaxation worker lost (%s) while working on job %r", flag, worker.job[0])
            done.append(self._failure(worker.job, flag, time.perf_counter() - worker.since))
        else:
            self._worker_losses += 1
        self._stop(worker)

    @staticmethod
    def _stop(worker: _Worker) -> None:
        process = worker.process
        if process.is_alive():
            process.terminate()
            process.join(2.0)
        if process.is_alive():
            process.kill()
        process.join(5.0)
        try:
            worker.conn.close()
        except OSError:
            pass
