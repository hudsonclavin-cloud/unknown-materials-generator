"""A Quantum ESPRESSO phonon and electron-phonon package for one candidate, ready for RT-SuperConductor's chain.

The layout, inputs and settings are those of RT-SuperConductor's ``scripts/prepare_phonon_candidate.py``, so
a package written here runs unchanged with its ``scripts/hpc/submit_phonon_chain.sh`` (dense ground state,
ground state, ``ph.x`` with ``electron_phonon = 'interpolated'``, ``q2r.x``, ``matdyn.x`` with ``la2F``) and
is read by its ``scripts/phonon_chain_report.py``. Put the package directory next to that project's shared
``pp`` folder (``data/benchmarks/candidates/``): ``chain.conf`` copies ``../pp``.

Settings: ONCV PBE scalar-relativistic pseudopotentials named ``<El>_ONCV_PBE_sr.upf``, 90 Ry, Marzari-
Vanderbilt smearing of 0.02 Ry, ten electron-phonon broadenings from 0.005 Ry. Meshes follow that project's
rule of a k spacing of about 0.15 per angstrom (2 pi / (|a_i| k_i)), q about a third of k and dividing it,
twice k for the fitted ground state and for ``matdyn.x``; the smoke mode halves both.

The geometry is the machine-learned potential's. That project relaxes each structure with its own
pseudopotentials first, so ``relax.in`` is written too: run it, then call :func:`write_package` again with
``relax_out`` to put the relaxed cell into every input.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Sequence

from pymatgen.core import Element, Lattice, Structure

ECUTWFC, SMEARING, DEGAUSS = 90, "mv", 0.02
BOHR = 0.529177210903
K_SPACING = 0.15                    # per angstrom
PH_TIME = "24:00:00"
#: RT-SuperConductor's packages so far have 3 to 9 atoms; DFPT cost grows roughly as the cube of the count.
LARGE_CELL = 12


def snap(x: float) -> float:
    """A coordinate within 1e-5 of a multiple of 1/24 is put exactly on it, so no symmetry is lost to rounding."""
    nearest = round(x * 24) / 24
    return nearest % 1.0 if abs(x - nearest) < 1e-5 else x


def qe_orientation(cell: Sequence[Sequence[float]]) -> list[list[float]]:
    """A hexagonal cell turned to Quantum ESPRESSO's setting (a1 along x). Found necessary on SbTe2 by that
    project: ph.x stops with "divide_class: Wrong classes for D_3d" in the Materials Project's orientation."""
    a1, a2, a3 = (list(map(float, v)) for v in cell)
    length = [math.sqrt(sum(x * x for x in v)) for v in (a1, a2, a3)]
    dot = lambda u, v: sum(x * y for x, y in zip(u, v))  # noqa: E731
    hexagonal = (abs(length[0] - length[1]) < 1e-4 * length[0]
                 and abs(dot(a1, a2) / (length[0] * length[1]) + 0.5) < 1e-4
                 and abs(dot(a1, a3)) < 1e-4 * length[0] * length[2]
                 and abs(dot(a2, a3)) < 1e-4 * length[1] * length[2])
    if not hexagonal:
        return [a1, a2, a3]
    a, c = (length[0] + length[1]) / 2, length[2]
    return [[a, 0.0, 0.0], [-a / 2, a * math.sqrt(3) / 2, 0.0], [0.0, 0.0, c]]


def symmetrised(structure: Structure, symprec: float = 1e-2) -> tuple[list[list[float]], list[tuple[str, list[float]]]]:
    """The primitive standard cell with atoms exactly on their symmetry positions (same atom count)."""
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    refined = SpacegroupAnalyzer(structure, symprec=symprec).get_primitive_standard_structure()
    # A smaller primitive cell of the same compound is welcome (DFPT cost grows fast with atoms); anything else
    # means the symmetrisation merged or invented atoms, and the cell as given is used instead.
    if (refined.composition.reduced_formula != structure.composition.reduced_formula
            or len(refined) > len(structure)):
        refined = structure
    return (qe_orientation(refined.lattice.matrix.tolist()),
            [(site.specie.symbol, [snap(float(x) % 1.0) for x in site.frac_coords]) for site in refined])


def meshes(cell: Sequence[Sequence[float]], spacing: float = K_SPACING) -> dict[str, tuple[int, int, int]]:
    lengths = [math.sqrt(sum(x * x for x in v)) for v in cell]
    k = [max(1, math.ceil(2 * math.pi / (a * spacing))) for a in lengths]
    q = [max(1, round(ki / 3)) for ki in k]
    k = [qi * math.ceil(ki / qi) for ki, qi in zip(k, q)]
    sq = [max(1, qi // 2) for qi in q]
    sk = [max(sqi, sqi * math.ceil(math.ceil(ki / 2) / sqi)) for ki, sqi in zip(k, sq)]
    return {"k": tuple(k), "q": tuple(q), "smoke_k": tuple(sk), "smoke_q": tuple(sq), "matdyn_k": tuple(2 * x for x in k)}


def pw_input(name: str, calculation: str, cell, sites, kmesh, la2f: bool, pseudo_dir: str = "../pp/",
             press_kbar: float = 0.0) -> str:
    species = sorted({s for s, _ in sites})
    lines = [" &control", f"    calculation = '{calculation}'", f"    prefix      = '{name}'",
             f"    pseudo_dir  = '{pseudo_dir}'", "    outdir      = './tmp'", "    tprnfor     = .true.",
             "    tstress     = .true.", " /", " &system", "    ibrav       = 0", f"    nat         = {len(sites)}",
             f"    ntyp        = {len(species)}", f"    ecutwfc     = {ECUTWFC}", "    occupations = 'smearing'",
             f"    smearing    = '{SMEARING}'", f"    degauss     = {DEGAUSS}"]
    if la2f:
        lines.append("    la2F        = .true.")
    lines += [" /", " &electrons", "    mixing_beta = 0.4", "    conv_thr    = 1.0d-12", " /"]
    if calculation == "vc-relax":
        lines += [" &ions", " /", " &cell"] + ([f"    press = {press_kbar}"] if press_kbar else []) + \
                 ["    press_conv_thr = 0.1", " /"]
    lines.append("ATOMIC_SPECIES")
    lines += [f" {s} {float(Element(s).atomic_mass):.5f} {s}_ONCV_PBE_sr.upf" for s in species]
    lines.append("CELL_PARAMETERS angstrom")
    lines += [" " + " ".join(f"{x:.9f}" for x in row) for row in cell]
    lines.append("ATOMIC_POSITIONS crystal")
    lines += [f" {s} " + " ".join(f"{x:.9f}" for x in abc) for s, abc in sites]
    lines += ["K_POINTS automatic", " " + " ".join(str(k) for k in kmesh) + " 0 0 0", ""]
    return "\n".join(lines)


def ph_input(name: str, q) -> str:
    return "\n".join(["phonons and electron-phonon coupling", " &inputph", f"    prefix   = '{name}'",
                      "    outdir   = './tmp'", f"    fildyn   = '{name}.dyn'", "    fildvscf = 'dvscf'",
                      "    ldisp    = .true.", f"    nq1 = {q[0]}", f"    nq2 = {q[1]}", f"    nq3 = {q[2]}",
                      "    tr2_ph   = 1.0d-14", "    trans    = .true.",
                      "    electron_phonon = 'interpolated'", "    el_ph_sigma  = 0.005", "    el_ph_nsigma = 10",
                      "    recover  = .true.", " /", ""])


def q2r_input(name: str) -> str:
    return "\n".join([" &input", "    zasr   = 'simple'", f"    fildyn = '{name}.dyn'", f"    flfrc  = '{name}.fc'",
                      "    la2F   = .true.", " /", ""])


def matdyn_input(name: str, kmesh) -> str:
    return "\n".join([" &input", "    asr    = 'simple'", f"    flfrc  = '{name}.fc'", f"    flfrq  = '{name}.freq'",
                      "    dos    = .true.", f"    fldos  = '{name}.phdos'", f"    nk1 = {kmesh[0]}",
                      f"    nk2 = {kmesh[1]}", f"    nk3 = {kmesh[2]}", "    ndos   = 500", "    la2F   = .true.",
                      " /", ""])


def from_relax(text: str) -> tuple[list[list[float]], list[tuple[str, list[float]]]]:
    """The final cell (angstrom) and crystal positions of a finished pw.x vc-relax output."""
    if "End final coordinates" not in text:
        raise ValueError("the relaxation did not finish (no 'End final coordinates')")
    final = text.split("Begin final coordinates")[-1].split("End final coordinates")[0]
    header = re.search(r"CELL_PARAMETERS\s*\((.*?)\)\s*\n((?:\s*[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*\n){3})", final)
    if header is None:
        raise ValueError("no CELL_PARAMETERS block in the final coordinates")
    unit = header.group(1).strip()
    scale = 1.0
    if unit.startswith("alat"):
        scale = float(unit.split("=")[1]) * BOHR
    elif unit == "bohr":
        scale = BOHR
    elif unit != "angstrom":
        raise ValueError(f"unexpected cell unit: {unit}")
    cell = [[float(x) * scale for x in line.split()] for line in header.group(2).strip().splitlines()]
    block = re.search(r"ATOMIC_POSITIONS\s*\(crystal\)\s*\n((?:\s*[A-Z][a-z]?\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+.*\n)+)",
                      final)
    if block is None:
        raise ValueError("no ATOMIC_POSITIONS (crystal) block in the final coordinates")
    sites = [(line.split()[0], [snap(float(x)) for x in line.split()[1:4]]) for line in block.group(1).strip().splitlines()]
    return cell, sites


def package_name(formula: str, cid: str) -> str:
    tail = re.sub(r"[^0-9]", "", cid)[-5:] or "0"
    return re.sub(r"[^a-z0-9]", "", formula.lower())[:24] + "-" + tail


def write_package(out_root: Path, name: str, structure: Structure, provenance: dict[str, Any],
                  relax_out: Path | None = None, pp_dir: Path | None = None,
                  precheck_failure: str | None = None) -> Path:
    """Write ``<out_root>/<name>/`` and return it. ``provenance`` goes into package.json as given."""
    package = Path(out_root) / name
    (package / "run").mkdir(parents=True, exist_ok=True)
    if relax_out is not None:
        cell, sites = from_relax(Path(relax_out).read_text(encoding="utf-8", errors="replace"))
        cell = qe_orientation(cell)
        geometry = "relaxed with these pseudopotentials and cutoff (pw.x vc-relax)"
    else:
        cell, sites = symmetrised(structure)
        geometry = ("machine-learned potential (umgen); not yet relaxed with these pseudopotentials: run relax.in "
                    "with pw.x, then write the package again from its output")
    m = meshes(cell)
    fit = tuple(2 * k for k in m["k"])
    smoke_fit = tuple(2 * k for k in m["smoke_k"])
    files = {"run/scf_fit.in": pw_input(name, "scf", cell, sites, fit, la2f=True),
             "run/scf.in": pw_input(name, "scf", cell, sites, m["k"], la2f=True),
             "run/ph.in": ph_input(name, m["q"]), "run/q2r.in": q2r_input(name),
             "run/matdyn.in": matdyn_input(name, m["matdyn_k"]),
             "relax.in": pw_input(name, "vc-relax", cell, sites, m["k"], la2f=False)}
    for relative, text in files.items():
        (package / relative).write_text(text, encoding="utf-8")
    mesh = lambda v: " " + " ".join(str(x) for x in v) + " 0 0 0"  # noqa: E731
    edits = ["# Smoke-mode edits: file, text to find, replacement (tab-separated). Coarser meshes; tools check only.",
             f"run/scf_fit.in\t{mesh(fit)}\t{mesh(smoke_fit)}", f"run/scf.in\t{mesh(m['k'])}\t{mesh(m['smoke_k'])}"]
    edits += [f"run/ph.in\tnq{i + 1} = {m['q'][i]}\tnq{i + 1} = {m['smoke_q'][i]}" for i in range(3)
              if m["q"][i] != m["smoke_q"][i]]
    edits += [f"run/matdyn.in\tnk{i + 1} = {m['matdyn_k'][i]}\tnk{i + 1} = {m['smoke_k'][i] * 2}" for i in range(3)
              if m["matdyn_k"][i] != m["smoke_k"][i] * 2]
    (package / "smoke-edits.tsv").write_text("\n".join(edits) + "\n", encoding="utf-8")
    (package / "chain.conf").write_text("\n".join([
        "# Read by RT-SuperConductor's scripts/hpc/submit_phonon_chain.sh. Paths are relative to this directory.",
        f"CHAIN_NAME={name}", f"PREFIX={name}", "RUN_DIR=run", 'COPY_ITEMS="../pp run"', f"FULL_PH_TIME={PH_TIME}", ""]),
        encoding="utf-8")
    from pymatgen.io.cif import CifWriter

    (package / f"{name}.cif").write_text(str(CifWriter(Structure(Lattice(cell), [s for s, _ in sites],
                                                                 [abc for _, abc in sites]), symprec=0.01)),
                                         encoding="utf-8")
    species = sorted({s for s, _ in sites})
    pseudos: dict[str, Any] = {}
    if pp_dir is not None:
        for s in species:
            path = Path(pp_dir) / f"{s}_ONCV_PBE_sr.upf"
            pseudos[path.name] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing"
    notes = []
    if len(sites) > LARGE_CELL:
        notes.append(f"{len(sites)} atoms: DFPT cost grows roughly as the cube of the atom count, and the packages run "
                     "so far have 3 to 9 atoms; expect the phonon step to need far more than the default time")
    if pseudos and "missing" in pseudos.values():
        notes.append("pseudopotentials missing from the pp folder: "
                     + ", ".join(k for k, v in pseudos.items() if v == "missing"))
    meta = {"name": name, "formula": provenance.get("formula"), **provenance, "atoms": len(sites),
            "ecutwfc_ry": ECUTWFC, "smearing": SMEARING, "degauss_ry": DEGAUSS, "k_mesh": m["k"], "fit_k_mesh": fit,
            "q_mesh": m["q"], "matdyn_k_mesh": m["matdyn_k"], "smoke_k_mesh": m["smoke_k"], "smoke_q_mesh": m["smoke_q"],
            "cell_angstrom": cell, "geometry": geometry, "pseudopotential_sha256": pseudos, "notes": notes,
            "written_by": "umgen eph qe"}
    (package / "package.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    flag = package / "PRECHECK_FAILED.txt"
    if precheck_failure:
        flag.write_text(precheck_failure.rstrip() + "\n", encoding="utf-8")
    elif flag.exists():
        flag.unlink()
    return package
