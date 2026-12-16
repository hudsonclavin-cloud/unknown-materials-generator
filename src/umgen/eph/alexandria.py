"""The Alexandria PBEsol phonon and electron-phonon release (2025.08.11), reduced to a slim local table.

Source: https://alexandria.icams.rub.de/data/pbesol_ph/3d/alexandria_ph_000..092.json.bz2, CC BY 4.0
(Gao et al., Nat. Commun. 2025, doi:10.1038/s41467-025-63702-w; Cerqueira, Sanna, Marques et al.).
93 files of about 52 MB. Each is downloaded, reduced and deleted in turn, so the raw 5 GB never sits on
disk. The same release, reduced the same way, trains the structure network of the RT-SuperConductor
project (scripts/alexandria_eph_2025.py there), which makes the two tools' numbers comparable.

Kept per entry: id, formula, number of sites, the imaginary-mode flag, the Fermi level, lambda,
omega_log and omega_2 (the release's headline broadening), lambda at each of the ten broadenings, Tc by
McMillan (Allen-Dynes prefactor), full Allen-Dynes and isotropic Eliashberg at mu* = 0.10 and 0.13, and
the relaxed structure. Every value is a calculation (Quantum ESPRESSO DFPT, PBEsol, harmonic phonons),
not a measurement. Entries without a coupling are the ones with an imaginary mode: the release computes
the coupling only for dynamically stable metals.
"""
from __future__ import annotations

import bz2
import gzip
import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Iterator

log = logging.getLogger(__name__)

BASE_URL = "https://alexandria.icams.rub.de/data/pbesol_ph/3d/alexandria_ph_{:03d}.json.bz2"
N_FILES = 93
RELEASE = "2025.08.11"
LICENCE = "CC BY 4.0"
CITATION = ("Gao et al., Nat. Commun. 2025, doi:10.1038/s41467-025-63702-w; Alexandria PBEsol phonon release "
            "2025.08.11 (alexandria.icams.rub.de), CC BY 4.0")
#: The release's headline lambda is that of its sixth broadening (0.030 Ry): checked against the a2F
#: spectra of the first file, where that column reproduces the headline lambda to a median 0.04 %.
HEADLINE_BROADENING_RY = 0.030


def data_dir(cache_dir: Path) -> Path:
    return Path(cache_dir) / "eph" / "alexandria-ph-2025"


def at_mu(values: list[float | None] | None, grid: list[float] | None, mu: float) -> float | None:
    """Linear interpolation of a Tc array on the release's mu* grid (0, 0.02, ..., 0.38)."""
    if not values or not grid:
        return None
    for i in range(len(grid) - 1):
        if grid[i] <= mu <= grid[i + 1]:
            w = (mu - grid[i]) / (grid[i + 1] - grid[i])
            lo, hi = values[i], values[i + 1]
            if lo is None or hi is None:           # a gap in the source array: only an exact grid point is usable
                exact = lo if w < 1e-9 else hi if w > 1 - 1e-9 else None
                return None if exact is None else round(float(exact), 4)
            return round(float(lo) * (1 - w) + float(hi) * w, 4)
    return None


def compact_structure(structure: dict[str, Any]) -> dict[str, Any]:
    """A pymatgen Structure dict reduced to lattice rows, species and fractional coordinates."""
    sites = structure["sites"]
    return {"lattice": [[round(float(x), 8) for x in row] for row in structure["lattice"]["matrix"]],
            "species": [site["species"][0]["element"] for site in sites],
            "frac": [[round(float(x), 8) for x in site["abc"]] for site in sites]}


def reduce_entry(entry: dict[str, Any]) -> dict[str, Any]:
    data = entry["data"]
    row: dict[str, Any] = {"mat_id": data["mat_id"], "formula": data["formula"], "nsites": data.get("nsites"),
                           "imag": bool(data.get("imag")), "fermi_level_ev": data.get("fermi_level"),
                           "structure": compact_structure(entry["structure"])}
    tc = data.get("tc") or {}
    if tc:
        grid = tc.get("mustr") or []
        row.update({"lambda": round(float(tc["lambda"]), 5), "wlog_k": round(float(tc["wlog[K]"]), 3),
                    "w2_k": round(float(tc["w2av[K]"]), 3)})
        for name, key in (("mcmillan", "TcMcMillan"), ("allen_dynes", "TcAllenDynes"), ("eliashberg", "TcEliashberg")):
            row[f"tc_{name}_mu010"] = at_mu(tc.get(key), grid, 0.10)
            row[f"tc_{name}_mu013"] = at_mu(tc.get(key), grid, 0.13)
    broadening = data.get("broadening") or {}
    if broadening:
        items = sorted(((float(k.split("_")[1]), v) for k, v in broadening.items()), key=lambda kv: kv[0])
        row["lambda_by_broadening"] = [[b, round(float(v["lambda"]), 5)] for b, v in items]
        row["dos_ef_by_broadening"] = [[b, round(float(v["dos(Ef)"]), 5)] for b, v in items]
    return row


def _download(url: str, target: Path, attempts: int = 4) -> None:
    import requests

    for attempt in range(attempts):
        try:
            with requests.get(url, stream=True, timeout=(30, 900)) as response:
                response.raise_for_status()
                expected = int(response.headers.get("Content-Length") or 0)
                tmp = target.with_suffix(".part")
                with tmp.open("wb") as fh:
                    for chunk in response.iter_content(chunk_size=1 << 20):
                        fh.write(chunk)
                if expected and tmp.stat().st_size != expected:
                    raise OSError(f"short download: {tmp.stat().st_size} of {expected} bytes")
                tmp.replace(target)
                return
        except Exception as exc:  # network errors and short reads alike: retry, then give up loudly
            if attempt == attempts - 1:
                raise RuntimeError(f"download failed for {url}: {exc}") from exc
            time.sleep(2 ** (attempt + 2))


def reduce_file(index: int, out: Path) -> dict[str, Any]:
    """Download, reduce and delete one release file. Already reduced files are skipped."""
    part = out / f"part-{index:03d}.jsonl.gz"
    if part.is_file():
        return {"file": index, "skipped": True}
    out.mkdir(parents=True, exist_ok=True)
    lock = out / f"part-{index:03d}.lock"
    try:                                   # two downloaders on one cache must not write the same file
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        if time.time() - lock.stat().st_mtime < 3600:
            return {"file": index, "skipped": "being reduced by another process"}
        lock.unlink(missing_ok=True)       # left by a process that died an hour or more ago
        return reduce_file(index, out)
    try:
        return _reduce_locked(index, out, part)
    finally:
        lock.unlink(missing_ok=True)


def _reduce_locked(index: int, out: Path, part: Path) -> dict[str, Any]:
    raw = out / f"raw-{index:03d}.json.bz2"
    _download(BASE_URL.format(index), raw)
    sha = hashlib.sha256(raw.read_bytes()).hexdigest()
    with bz2.open(raw, "rt", encoding="utf-8") as fh:
        entries = json.load(fh)["entries"]          # a truncated stream fails here, before anything is written
    rows = [reduce_entry(e) for e in entries]
    tmp = part.with_name(part.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")
    os.replace(tmp, part)
    size = raw.stat().st_size
    raw.unlink()
    info = {"file": index, "entries": len(rows), "with_coupling": sum("lambda" in r for r in rows),
            "bytes": size, "sha256": sha}
    with (out / "files.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(info) + "\n")
    return info


def _reduce_one(args: tuple[int, str]) -> dict[str, Any]:
    return reduce_file(args[0], Path(args[1]))


def download(cache_dir: Path, files: range | list[int] | None = None, workers: int = 1,
             progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Fetch and reduce the release (resumable; several processes may share one cache). Returns counts."""
    say = progress or (lambda m: log.info(m))
    out = data_dir(cache_dir)
    out.mkdir(parents=True, exist_ok=True)
    todo = [(i, str(out)) for i in (files if files is not None else range(N_FILES))]
    from .. import progress as prog

    prog.emit("eph_data", 0, len(todo))
    if workers > 1:
        import multiprocessing as mp

        with mp.get_context("spawn").Pool(workers) as pool:
            results = pool.imap_unordered(_reduce_one, todo)
            for done, info in enumerate(results, start=1):
                prog.emit("eph_data", done, len(todo))
                if not info.get("skipped"):
                    say(f"alexandria phonon file {info['file']:03d}: {info['entries']} entries, "
                        f"{info['with_coupling']} with a coupling")
    else:
        for done, job in enumerate(todo, start=1):
            info = _reduce_one(job)
            prog.emit("eph_data", done, len(todo))
            if not info.get("skipped"):
                say(f"alexandria phonon file {info['file']:03d}: {info['entries']} entries, "
                    f"{info['with_coupling']} with a coupling")
    meta = {"source": BASE_URL.rsplit("/", 1)[0], "release": RELEASE, "licence": LICENCE, "citation": CITATION,
            "files_reduced": len(list(out.glob("part-*.jsonl.gz"))), "files_expected": N_FILES}
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return meta


def is_complete(cache_dir: Path) -> bool:
    return len(list(data_dir(cache_dir).glob("part-*.jsonl.gz"))) == N_FILES


def iter_rows(cache_dir: Path) -> Iterator[dict[str, Any]]:
    """Every reduced entry, once (a few ids appear in two release files; the first is kept)."""
    seen: set[str] = set()
    for part in sorted(data_dir(cache_dir).glob("part-*.jsonl.gz")):
        with gzip.open(part, "rt", encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                if row["mat_id"] in seen:
                    continue
                seen.add(row["mat_id"])
                yield row
