"""Local index of the Materials Project: the offline basis for novelty screening and convex hulls.

Two gzip-compressed JSON-lines files live under ``<cache_dir>/mp/``, each with a ``.meta.json`` stamp:

* ``mp_summary_index.jsonl.gz``: one row per current (non-deprecated) material. This is the
  authority for "is this composition known to MP", because it also holds the roughly 1,950
  materials (all Yb compounds among them) that have no GGA/GGA+U thermodynamic data.
* ``mp_thermo_GGA_GGA+U.jsonl.gz``: one row per material with thermo type ``GGA_GGA+U``. This is the
  only data hulls are built from: its corrected energies share one scale across all chemical systems,
  and a hull rebuilt from them reproduces MP's own ``energy_above_hull`` bit for bit (checked on
  2,636 documents of 600 random systems). Energies of the summary endpoint are in the GGA/r2SCAN
  mixing scheme, shifted per chemical system, and give hull errors of several eV/atom; they are
  therefore dropped when the summary index is loaded.

Rows are kept as small dicts with shared keys and are sorted by ``material_id`` so that everything
derived from the index is deterministic, whatever order the download arrived in.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import logging
import shutil
import sys
import time
import warnings
import zlib
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.core import Composition

from .client import BASE_URL, MAX_PAGE_SIZE, THERMO_FIELDS, subsystems

logger = logging.getLogger(__name__)

THERMO_TYPE = "GGA_GGA+U"
SUMMARY_FILE = "mp_summary_index.jsonl.gz"
THERMO_FILE = f"mp_thermo_{THERMO_TYPE}.jsonl.gz"

#: Fields downloaded for the summary index (``symmetry`` and ``database_IDs`` are flattened on write).
SUMMARY_FIELDS = (
    "material_id", "formula_pretty", "formula_anonymous", "chemsys", "nelements", "nsites",
    "energy_above_hull", "formation_energy_per_atom", "energy_per_atom", "uncorrected_energy_per_atom",
    "is_stable", "theoretical", "symmetry", "volume", "density", "density_atomic", "database_IDs",
    "possible_species", "band_gap", "is_metal",
)
#: Keys of the summary rows held in memory. ``energy_above_hull`` here is MP's website value (mixing
#: scheme); it can differ from the GGA_GGA+U value used for all hull work by more than 0.05 eV/atom
#: for about 1% of materials.
SUMMARY_ROW_KEYS = (
    "material_id", "formula_pretty", "formula_anonymous", "chemsys", "nelements", "nsites",
    "energy_above_hull", "formation_energy_per_atom", "is_stable", "theoretical", "spacegroup_number",
    "spacegroup_symbol", "crystal_system", "volume", "density", "band_gap", "is_metal", "icsd_ids",
)
#: Keys of the thermo rows held in memory. ``energy_per_atom`` is MP2020-corrected, eV/atom.
THERMO_ROW_KEYS = (
    "material_id", "formula_pretty", "chemsys", "nsites", "composition", "energy_per_atom",
    "uncorrected_energy_per_atom", "formation_energy_per_atom", "energy_above_hull", "is_stable",
    "energy_type",
)

ProgressFn = Callable[[str, int, int], None]


class MPIndexError(RuntimeError):
    """The local Materials Project index is missing, incomplete or inconsistent."""


@dataclass(frozen=True)
class _IndexSpec:
    """What to download for one index file."""

    kind: str
    filename: str
    path: str
    params: dict[str, str]


_SUMMARY_SPEC = _IndexSpec("summary", SUMMARY_FILE, "/materials/summary/",
                           {"deprecated": "false", "_fields": ",".join(SUMMARY_FIELDS)})
_THERMO_SPEC = _IndexSpec("thermo", THERMO_FILE, "/materials/thermo/",
                          {"thermo_types": THERMO_TYPE, "_fields": ",".join(THERMO_FIELDS)})


# ---------------------------------------------------------------------------------- row handling
def _intern(value: Any) -> Any:
    return sys.intern(value) if isinstance(value, str) else value


def _flatten_summary(doc: dict) -> dict:
    """API summary document -> flat index row (symmetry unpacked, ICSD ids as sorted integers)."""
    row = dict(doc)
    symmetry = row.pop("symmetry", None) or {}
    row["spacegroup_number"] = symmetry.get("number")
    row["spacegroup_symbol"] = symmetry.get("symbol")
    row["crystal_system"] = symmetry.get("crystal_system")
    row["point_group"] = symmetry.get("point_group")
    database_ids = row.pop("database_IDs", None) or {}
    icsd: list[int] = []
    for item in database_ids.get("icsd") or []:
        try:
            icsd.append(int(str(item).rsplit("-", 1)[-1]))
        except ValueError:
            continue
    row["icsd_ids"] = sorted(icsd)
    other = {k: v for k, v in database_ids.items() if k != "icsd" and v}
    if other:
        row["other_database_IDs"] = other
    return row


def _compact_summary(raw: dict) -> dict:
    """Keep only ``SUMMARY_ROW_KEYS``; the literal keys are shared by all rows, repeated strings interned."""
    return {
        "material_id": raw["material_id"],
        "formula_pretty": raw["formula_pretty"],
        "formula_anonymous": _intern(raw.get("formula_anonymous")),
        "chemsys": _intern(raw["chemsys"]),
        "nelements": raw.get("nelements"),
        "nsites": raw.get("nsites"),
        "energy_above_hull": raw.get("energy_above_hull"),
        "formation_energy_per_atom": raw.get("formation_energy_per_atom"),
        "is_stable": raw.get("is_stable"),
        "theoretical": raw.get("theoretical"),
        "spacegroup_number": raw.get("spacegroup_number"),
        "spacegroup_symbol": _intern(raw.get("spacegroup_symbol")),
        "crystal_system": _intern(raw.get("crystal_system")),
        "volume": raw.get("volume"),
        "density": raw.get("density"),
        "band_gap": raw.get("band_gap"),
        "is_metal": raw.get("is_metal"),
        "icsd_ids": list(raw.get("icsd_ids") or ()),
    }


def _compact_thermo(raw: dict) -> dict:
    """Keep only ``THERMO_ROW_KEYS``; ``nsites`` falls back to the atom count of the composition."""
    composition = {sys.intern(str(el)): float(amount) for el, amount in raw["composition"].items()}
    nsites = raw.get("nsites")
    return {
        "material_id": raw["material_id"],
        "formula_pretty": raw["formula_pretty"],
        "chemsys": _intern(raw["chemsys"]),
        "nsites": nsites if nsites is not None else int(round(sum(composition.values()))),
        "composition": composition,
        "energy_per_atom": raw["energy_per_atom"],
        "uncorrected_energy_per_atom": raw.get("uncorrected_energy_per_atom"),
        "formation_energy_per_atom": raw.get("formation_energy_per_atom"),
        "energy_above_hull": raw.get("energy_above_hull"),
        "is_stable": raw.get("is_stable"),
        "energy_type": _intern(raw.get("energy_type")),
    }


def _reduced_formula(formula: str) -> str:
    """pymatgen reduced formula; the warnings about noble-gas electronegativity are noise here."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Composition(formula).reduced_formula


def _element_key(elements: Iterable[Any]) -> tuple[str, ...]:
    """Sorted tuple of unique element symbols from symbols, ``Element`` or ``Species`` objects."""
    return tuple(sorted({str(getattr(el, "symbol", el)) for el in elements}))


# ---------------------------------------------------------------------------------- file handling
def _meta_path(path: Path) -> Path:
    return path.with_name(path.name + ".meta.json")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_meta(path: Path) -> dict:
    try:
        meta = json.loads(_meta_path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise MPIndexError(f"cannot read {_meta_path(path)}: {exc}. Run `umgen index` to rebuild the index.") from exc
    if not isinstance(meta, dict) or "db_version" not in meta:
        raise MPIndexError(f"{_meta_path(path)} has no db_version. Run `umgen index` to rebuild the index.")
    return meta


def _read_rows(path: Path, compact: Callable[[dict], dict]) -> list[dict]:
    """Parse a ``.jsonl.gz`` index file into compact rows; any damage is reported as MPIndexError."""
    rows: list[dict] = []
    try:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(compact(json.loads(line)))
    except (OSError, EOFError, ValueError, KeyError, TypeError, AttributeError, zlib.error) as exc:
        raise MPIndexError(f"{path} is damaged ({type(exc).__name__}: {exc}). "
                           "Run `umgen index` to download it again.") from exc
    return rows


def _check_file(path: Path, meta: dict) -> None:
    """Compare an index file with its stamp (completeness flag, size, checksum when recorded)."""
    if meta.get("complete") is False:
        raise MPIndexError(f"{path} is a partial download. Run `umgen index` to finish it.")
    size = meta.get("output_bytes")
    if size is not None and path.stat().st_size != size:
        raise MPIndexError(f"{path} has {path.stat().st_size} bytes but its stamp says {size}. "
                           "Run `umgen index` to download it again.")
    checksum = meta.get("sha256")
    if checksum is not None and _sha256(path) != checksum:
        raise MPIndexError(f"{path} does not match its recorded sha256. Run `umgen index` to download it again.")


def _is_current(path: Path, db_version: str) -> bool:
    """True when ``path`` is a complete index of database release ``db_version``."""
    if not path.is_file() or not _meta_path(path).is_file():
        return False
    try:
        meta = _read_meta(path)
        _check_file(path, meta)
    except MPIndexError:
        return False
    return meta.get("db_version") == db_version and meta.get("complete", True) is True


def _read_page(page_file: Path, kind: str) -> list[dict]:
    """Documents of one stored page of a partial download.

    A page that cannot be read is deleted before MPIndexError is raised: left in place it would
    fail every later run as well, deleted it is simply fetched again.
    """
    try:
        with gzip.open(page_file, "rt", encoding="utf-8") as fh:
            docs = json.load(fh)
        if not isinstance(docs, list):
            raise ValueError("not a list of documents")
    except (OSError, EOFError, ValueError, zlib.error) as exc:
        page_file.unlink(missing_ok=True)
        raise MPIndexError(f"{kind} index: stored page {page_file.name} of the partial download was damaged "
                           f"({type(exc).__name__}) and has been discarded. Nothing was replaced; "
                           "run `umgen index` again to fetch it.") from exc
    return docs


def _download(client: Any, spec: _IndexSpec, out: Path, heartbeat: dict, force: bool,
              progress: ProgressFn | None, page_size: int = MAX_PAGE_SIZE) -> dict:
    """Download one index with paging into ``out`` and return its stamp.

    Every page is stored under ``<out>.parts/`` first, so an interrupted download resumes where it
    stopped; stored pages are discarded when the database release, the query, the page size or the
    document count changed. The final file replaces the old one only after the integrity check
    passed: as many rows as the server reported, no duplicate ids, same release before and after.
    """
    started = time.time()
    requests_before = getattr(client, "n_requests", 0)
    db_version = heartbeat.get("db_version")
    parts = out.with_name(out.name + ".parts")
    if force and parts.exists():
        shutil.rmtree(parts)
    parts.mkdir(parents=True, exist_ok=True)

    _, total = client.get_page(spec.path, spec.params, 0, 1)
    if not total:
        raise MPIndexError(f"{spec.path} reported {'no document count' if total is None else 'zero documents'}; "
                           "the download cannot be verified and nothing was replaced")
    state = {"db_version": db_version, "total_doc": total, "page_size": page_size, "params": spec.params}
    state_file = parts / "state.json"
    try:
        resumable = json.loads(state_file.read_text(encoding="utf-8")) == state
    except (OSError, ValueError):
        resumable = False
    if not resumable:
        for stale in parts.glob("page_*.json.gz"):
            stale.unlink()
    state_file.write_text(json.dumps(state), encoding="utf-8")

    n_pages = (total + page_size - 1) // page_size
    reused = 0
    for page in range(n_pages):
        page_file = parts / f"page_{page:06d}.json.gz"
        if page_file.exists():
            reused += 1
        else:
            data, page_total = client.get_page(spec.path, spec.params, page * page_size, page_size)
            if page_total != total:
                raise MPIndexError(f"{spec.kind} index: the document count changed from {total} to "
                                   f"{page_total} during the download. Run `umgen index` again.")
            tmp = page_file.with_suffix(".tmp")
            with gzip.open(tmp, "wt", encoding="utf-8") as fh:
                json.dump(data, fh)
            tmp.replace(page_file)
        if progress is not None:
            progress(spec.kind, min((page + 1) * page_size, total), total)

    tmp_out = out.with_name(out.name + ".tmp")
    seen: set[str] = set()
    n_rows = duplicates = 0
    try:
        with gzip.open(tmp_out, "wt", encoding="utf-8") as fh:
            for page in range(n_pages):
                for doc in _read_page(parts / f"page_{page:06d}.json.gz", spec.kind):
                    row = _flatten_summary(doc) if spec.kind == "summary" else doc
                    material_id = row.get("material_id")
                    duplicates += material_id in seen
                    seen.add(material_id)
                    fh.write(json.dumps(row, separators=(",", ":")) + "\n")
                    n_rows += 1
    except MPIndexError:
        tmp_out.unlink(missing_ok=True)
        raise

    db_version_at_end = client.heartbeat().get("db_version")
    problems = []
    if n_rows != total:
        problems.append(f"{n_rows} rows written but the server reported {total}")
    if duplicates:
        problems.append(f"{duplicates} duplicate material ids")
    if db_version_at_end != db_version:
        problems.append(f"database release changed from {db_version} to {db_version_at_end}")
    if problems:
        tmp_out.unlink(missing_ok=True)
        shutil.rmtree(parts, ignore_errors=True)
        raise MPIndexError(f"{spec.kind} index failed its integrity check ({'; '.join(problems)}). "
                           "Nothing was replaced; run `umgen index` again.")

    meta = {
        "kind": spec.kind,
        "endpoint": BASE_URL + spec.path,
        "query": spec.params,
        "db_version": db_version,
        "db_version_at_end": db_version_at_end,
        "api_version": heartbeat.get("version"),
        "server_pymatgen": heartbeat.get("pymatgen"),
        "downloaded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_doc_reported": total,
        "rows_written": n_rows,
        "unique_material_ids": len(seen),
        "duplicate_material_ids": duplicates,
        "pages": {"total": n_pages, "reused_from_cache": reused},
        "requests_this_run": getattr(client, "n_requests", 0) - requests_before,
        "wall_seconds_this_run": round(time.time() - started, 1),
        "output_file": out.name,
        "output_bytes": tmp_out.stat().st_size,
        "sha256": _sha256(tmp_out),
        "complete": True,
    }
    # Order matters for crash safety: without a stamp the index counts as missing, never as valid.
    _meta_path(out).unlink(missing_ok=True)
    tmp_out.replace(out)
    meta_tmp = _meta_path(out).with_name(_meta_path(out).name + ".tmp")
    meta_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    meta_tmp.replace(_meta_path(out))
    shutil.rmtree(parts, ignore_errors=True)
    logger.info("MP %s index: %d rows, release %s, %s s", spec.kind, n_rows, db_version, meta["wall_seconds_this_run"])
    return meta


# ---------------------------------------------------------------------------------- the index
class MPIndex:
    """In-memory view of the two local Materials Project indexes.

    Build one with :meth:`load` (from the cache directory), :meth:`build` (download, then load) or
    :meth:`from_rows` (tests and small custom sets).

    Attributes:
        db_version: Materials Project database release the rows come from, e.g. ``"2026.09.28"``.
        api_version: API version that served them, when known.
        n_summary: number of summary rows (current materials).
        n_thermo: number of GGA_GGA+U thermo rows.
    """

    def __init__(self, summary_rows: list[dict], thermo_rows: list[dict], db_version: str,
                 api_version: str | None = None, pd_cache_size: int = 128) -> None:
        self.db_version = str(db_version)
        self.api_version = api_version
        self._summary = sorted(summary_rows, key=lambda r: r["material_id"])
        # A thermo row without an energy cannot enter a hull; such a material is treated like the
        # ones that have no GGA_GGA+U row at all (none exist in release 2026.09.28).
        usable = [r for r in thermo_rows if r["energy_per_atom"] is not None]
        if len(usable) != len(thermo_rows):
            logger.warning("ignoring %d MP thermo rows without energy_per_atom", len(thermo_rows) - len(usable))
        self._thermo = sorted(usable, key=lambda r: r["material_id"])
        self.n_summary = len(self._summary)
        self.n_thermo = len(self._thermo)

        self._summary_by_chemsys: dict[str, list[dict]] = {}
        for row in self._summary:
            self._summary_by_chemsys.setdefault(row["chemsys"], []).append(row)
        self._thermo_by_chemsys: dict[str, list[dict]] = {}
        self._thermo_by_id: dict[str, dict] = {}
        for row in self._thermo:
            self._thermo_by_chemsys.setdefault(row["chemsys"], []).append(row)
            self._thermo_by_id[row["material_id"]] = row
        if len(self._thermo_by_id) != self.n_thermo:
            raise MPIndexError(f"thermo index has {self.n_thermo - len(self._thermo_by_id)} duplicate material ids")
        if len({row["material_id"] for row in self._summary}) != self.n_summary:
            raise MPIndexError("summary index has duplicate material ids")
        self._references = frozenset(c for c in self._thermo_by_chemsys if "-" not in c)

        # Formula lookups need pymatgen's reduced formula of every distinct formula (about 4 s for
        # the full database), so those two maps are built on first use.
        self._reduced: dict[str, str] = {}
        self._summary_by_formula: dict[str, list[dict]] | None = None
        self._thermo_by_formula: dict[str, list[dict]] | None = None
        self._pd_cache: OrderedDict[tuple[str, ...], PhaseDiagram] = OrderedDict()
        self._pd_cache_size = max(1, int(pd_cache_size))

    def __repr__(self) -> str:
        return f"MPIndex(db_version={self.db_version!r}, n_summary={self.n_summary}, n_thermo={self.n_thermo})"

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_rows(cls, summary_rows: Iterable[dict], thermo_rows: Iterable[dict], db_version: str = "fixture",
                  api_version: str | None = None) -> "MPIndex":
        """Index over rows given directly (index-file format); used by tests and for custom subsets."""
        return cls([_compact_summary(r) for r in summary_rows], [_compact_thermo(r) for r in thermo_rows],
                   db_version, api_version)

    @classmethod
    def load(cls, cache_dir: str | Path) -> "MPIndex":
        """Load both indexes from ``<cache_dir>/mp/``.

        Raises:
            MPIndexError: files are missing (the message says to run ``umgen index``), damaged,
                partial, of different database releases, or inconsistent with their stamps.
        """
        mp_dir = Path(cache_dir) / "mp"
        summary_path, thermo_path = mp_dir / SUMMARY_FILE, mp_dir / THERMO_FILE
        missing = [p.name for path in (summary_path, thermo_path) for p in (path, _meta_path(path)) if not p.is_file()]
        if missing:
            raise MPIndexError(f"Materials Project index not found in {mp_dir} (missing: {', '.join(missing)}). "
                               "Run `umgen index` to download it (about 4 minutes, about 315 requests).")
        started = time.time()
        summary_meta, thermo_meta = _read_meta(summary_path), _read_meta(thermo_path)
        if summary_meta["db_version"] != thermo_meta["db_version"]:
            raise MPIndexError(f"index files are from different database releases ({summary_meta['db_version']} "
                               f"and {thermo_meta['db_version']}). Run `umgen index` to rebuild them.")
        _check_file(summary_path, summary_meta)
        _check_file(thermo_path, thermo_meta)
        summary_rows = _read_rows(summary_path, _compact_summary)
        thermo_rows = _read_rows(thermo_path, _compact_thermo)
        for name, rows, meta in (("summary", summary_rows, summary_meta), ("thermo", thermo_rows, thermo_meta)):
            expected = meta.get("rows_written")
            if expected is not None and expected != len(rows):
                raise MPIndexError(f"{name} index has {len(rows)} rows but its stamp says {expected}. "
                                   "Run `umgen index` to download it again.")
        index = cls(summary_rows, thermo_rows, summary_meta["db_version"], summary_meta.get("api_version"))
        logger.info("loaded %r in %.1f s", index, time.time() - started)
        return index

    @classmethod
    def build(cls, client: Any, cache_dir: str | Path, force: bool = False,
              progress: ProgressFn | None = None) -> "MPIndex":
        """Download both indexes into ``<cache_dir>/mp/`` and load them.

        An index file that is complete and already belongs to the server's current database release
        is kept unless ``force`` is set. The download is paged (1000 documents per request, about
        160 requests per file), resumable and integrity-checked; see :func:`_download`.

        Args:
            client: an :class:`~umgen.mp.client.MPClient` (anything with ``heartbeat`` and ``get_page``).
            cache_dir: cache root; files go to its ``mp`` sub-directory.
            force: download again even if the files are current.
            progress: optional ``progress(kind, rows_done, rows_total)`` callback, called per page.

        Raises:
            MPIndexError: the integrity check failed; existing files are left untouched.
        """
        mp_dir = Path(cache_dir) / "mp"
        mp_dir.mkdir(parents=True, exist_ok=True)
        heartbeat = client.heartbeat()
        db_version = heartbeat.get("db_version")
        if not db_version:
            raise MPIndexError("the Materials Project heartbeat did not report a db_version")
        for spec in (_SUMMARY_SPEC, _THERMO_SPEC):
            out = mp_dir / spec.filename
            if not force and _is_current(out, db_version):
                logger.info("MP %s index is current (release %s); not downloading", spec.kind, db_version)
                continue
            _download(client, spec, out, heartbeat, force, progress)
        return cls.load(cache_dir)

    def is_stale(self, client: Any) -> bool:
        """True when the server's database release differs from the one this index was built from."""
        return client.heartbeat().get("db_version") != self.db_version

    # ------------------------------------------------------------------ summary lookups
    def iter_rows(self) -> Iterator[dict]:
        """All summary rows, sorted by ``material_id``. Rows are shared objects: do not modify them."""
        return iter(self._summary)

    def chemsys_rows(self, chemsys: str | Iterable[str]) -> list[dict]:
        """Summary rows of exactly this chemical system (``"Fe-Li-O"`` in any order, or an element list)."""
        return list(self._summary_by_chemsys.get(self._chemsys_key(chemsys), ()))

    def has_formula(self, reduced_formula: str) -> bool:
        """True when a current MP material has this reduced composition."""
        return bool(self._formula_lookup(self._summary_formula_map(), reduced_formula))

    def formula_rows(self, reduced_formula: str) -> list[dict]:
        """Summary rows of this composition; the key is ``Composition(formula_pretty).reduced_formula``."""
        return list(self._formula_lookup(self._summary_formula_map(), reduced_formula))

    # ------------------------------------------------------------------ thermo lookups
    def thermo_rows(self, chemsys: str | Iterable[str]) -> list[dict]:
        """GGA_GGA+U thermo rows of exactly this chemical system (sub-systems not included)."""
        return list(self._thermo_by_chemsys.get(self._chemsys_key(chemsys), ()))

    def formula_thermo(self, reduced_formula: str) -> list[dict]:
        """GGA_GGA+U thermo rows of this composition: MP's own answers, used as known-answer truth."""
        return list(self._formula_lookup(self._thermo_formula_map(), reduced_formula))

    def has_reference(self, element: Any) -> bool:
        """True when MP has a GGA_GGA+U energy for the pure element (false for Yb and anything not in MP)."""
        return str(getattr(element, "symbol", element)) in self._references

    def phase_diagram(self, elements: Iterable[Any]) -> PhaseDiagram:
        """Convex hull of a chemical system from the GGA_GGA+U rows of the system and all sub-systems.

        Entries are ``PDEntry(composition, energy_per_atom * natoms, name=material_id)``, the recipe
        that reproduces MP's stored ``energy_above_hull`` exactly. Diagrams are cached per element
        set (least recently used ones are dropped beyond the cache size).

        Raises:
            ValueError: an element has no elemental reference in MP's GGA_GGA+U data; the message names it.
        """
        key = _element_key(elements)
        if not key:
            raise ValueError("phase_diagram needs at least one element")
        cached = self._pd_cache.get(key)
        if cached is not None:
            self._pd_cache.move_to_end(key)
            return cached
        missing = [el for el in key if el not in self._references]
        if missing:
            raise ValueError(f"no Materials Project {THERMO_TYPE} reference energy for element(s) "
                             f"{', '.join(missing)}: no hull can be built for {'-'.join(key)}")
        entries = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for sub in subsystems(key):
                for row in self._thermo_by_chemsys.get(sub, ()):
                    composition = Composition(row["composition"])
                    entries.append(PDEntry(composition, row["energy_per_atom"] * composition.num_atoms,
                                           name=row["material_id"]))
            diagram = PhaseDiagram(entries)
        self._pd_cache[key] = diagram
        while len(self._pd_cache) > self._pd_cache_size:
            self._pd_cache.popitem(last=False)
        return diagram

    # ------------------------------------------------------------------ templates
    def template_rows(self, max_sites: int = 50, max_ehull: float = 0.05, experimental_only: bool = True,
                      exclude_elements: Iterable[str] = (), max_elements: int = 5,
                      min_elements: int = 2) -> list[dict]:
        """Parent structures for the substitution generators, sorted by ``material_id``.

        A material qualifies when it has at most ``max_sites`` sites, ``min_elements`` to
        ``max_elements`` elements, none of ``exclude_elements``, is experimentally observed (unless
        ``experimental_only`` is off) and lies within ``max_ehull`` eV/atom of the GGA_GGA+U hull.
        Materials without a GGA_GGA+U thermo row are skipped: their distance to the hull the
        pipeline uses is unknown.

        Returns copies of the summary rows in which ``energy_above_hull`` is the GGA_GGA+U value;
        the summary (website) value is kept as ``energy_above_hull_summary``.
        """
        excluded = {str(getattr(el, "symbol", el)) for el in exclude_elements}
        out = []
        for row in self._summary:
            nsites, nelements = row["nsites"], row["nelements"]
            if nsites is None or nsites > max_sites:
                continue
            if nelements is None or not min_elements <= nelements <= max_elements:
                continue
            if experimental_only and row["theoretical"] is not False:
                continue
            thermo = self._thermo_by_id.get(row["material_id"])
            if thermo is None or thermo["energy_above_hull"] is None or thermo["energy_above_hull"] > max_ehull:
                continue
            if excluded and not excluded.isdisjoint(row["chemsys"].split("-")):
                continue
            out.append({**row, "energy_above_hull": thermo["energy_above_hull"],
                        "energy_above_hull_summary": row["energy_above_hull"]})
        return out

    # ------------------------------------------------------------------ internals
    @staticmethod
    def _chemsys_key(chemsys: str | Iterable[str]) -> str:
        parts = chemsys.split("-") if isinstance(chemsys, str) else chemsys
        return "-".join(_element_key(p.strip() if isinstance(p, str) else p for p in parts))

    def _formula_map(self, rows: list[dict]) -> dict[str, list[dict]]:
        """Group rows by ``Composition(formula_pretty).reduced_formula`` (memoised per distinct formula)."""
        out: dict[str, list[dict]] = {}
        reduced = self._reduced
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for row in rows:
                formula = row["formula_pretty"]
                key = reduced.get(formula)
                if key is None:
                    key = reduced[formula] = Composition(formula).reduced_formula
                out.setdefault(key, []).append(row)
        return out

    def _summary_formula_map(self) -> dict[str, list[dict]]:
        if self._summary_by_formula is None:
            self._summary_by_formula = self._formula_map(self._summary)
        return self._summary_by_formula

    def _thermo_formula_map(self) -> dict[str, list[dict]]:
        if self._thermo_by_formula is None:
            self._thermo_by_formula = self._formula_map(self._thermo)
        return self._thermo_by_formula

    @staticmethod
    def _formula_lookup(mapping: dict[str, list[dict]], formula: str) -> list[dict]:
        """Rows for a formula; anything pymatgen can parse is reduced first (``Na2Cl2`` finds ``NaCl``)."""
        rows = mapping.get(formula)
        if rows is None:
            try:
                rows = mapping.get(_reduced_formula(formula))
            except Exception:  # noqa: BLE001 - an unparsable formula is simply not in the index
                rows = None
        return rows or []
