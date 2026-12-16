"""Parent ("template") structures for the substitution arms.

A :class:`TemplatePool` knows which Materials Project entries may serve as parents (experimentally observed,
on or near the hull, small enough), draws one without letting common structure types dominate, and hands
out its structure as a cleaned canonical primitive cell, with or without oxidation states.

Structures are fetched from the Materials Project in batches and kept on disk, one small JSON file per
material under ``<cache_dir>/structures/<db_version>/``. The file holds the canonical cell (so loading needs
no symmetry analysis and is identical in every run) and, once computed, the oxidation-state decoration
(bond-valence analysis takes 6 ms in the median but up to 2 s). A new database version uses a new directory,
so stale structures are never mixed in.
"""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

import numpy as np
from pymatgen.core import Composition, Lattice, Structure

from ..chem import canonical_cell, clean, decorate, spacegroup_number
from ..config import NON_INTERMETALLIC_ELEMENTS, PARENT_SETS
from ..types import MAX_SITES

logger = logging.getLogger(__name__)

FORMAT_VERSION = 1
_FETCH_BATCH = 400          # ids per request; keeps the URL below the server's 8 kB limit
_MAX_FAILED_REQUESTS = 3    # consecutive failed requests after which a pool stops asking the server
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]")


def row_prototype(row: Mapping[str, Any]) -> str:
    """Structure-type key of an index row: ``"<formula_anonymous>_<space group number>"``, e.g. ``"ABC3_221"``.

    Accepts the flat index layout (``spacegroup_number``) and the nested API layout (``symmetry.number``).
    A missing anonymous formula is derived from ``formula_pretty``; a missing space group gives ``_0``.
    """
    anonymous = row.get("formula_anonymous")
    if not anonymous:
        anonymous = Composition(row["formula_pretty"]).anonymized_formula
    number = row.get("spacegroup_number")
    if number is None:
        number = (row.get("symmetry") or {}).get("number")
    return f"{anonymous}_{int(number) if number is not None else 0}"


def intermetallic_elements(symbols: Iterable[str]) -> bool:
    """True when none of the elements is an anion former of :data:`NON_INTERMETALLIC_ELEMENTS`."""
    return NON_INTERMETALLIC_ELEMENTS.isdisjoint(str(getattr(s, "symbol", s)) for s in symbols)


def parent_set_accepts(row: Mapping[str, Any], parents: str) -> bool:
    """Whether an index row belongs to a parent set of :data:`PARENT_SETS`.

    ``"all"`` takes every row. ``"metal"`` takes rows with ``is_metal`` exactly True (the Materials Project's
    GGA/GGA+U call; a row without it is left out). ``"intermetallic"`` takes those metals whose ``chemsys``
    has no anion-forming element.
    """
    if parents not in PARENT_SETS:
        raise ValueError(f"unknown parent set {parents!r}; choose from {list(PARENT_SETS)}")
    if parents == "all":
        return True
    if row.get("is_metal") is not True:
        return False
    if parents == "intermetallic":
        return intermetallic_elements((row.get("chemsys") or "").split("-"))
    return True


class TemplatePool:
    """Draws parent structures and serves them from a disk cache.

    ``index`` needs ``template_rows(max_sites=, max_ehull=, experimental_only=, exclude_elements=,
    max_elements=, min_elements=)`` and may have ``db_version``; ``parents`` restricts the rows to one of the
    parent sets of :func:`parent_set_accepts` (rows need ``is_metal`` and ``chemsys`` for that); ``client`` needs
    ``structures(material_ids) -> {id: pymatgen structure dict}`` and may be None for offline use with a
    warm cache. ``lazy_batch`` is how many not-yet-cached parents are fetched together when one is missing:
    the requested one plus the uncached ones that follow it in id order, so a cold cache warms up with one
    request per ``lazy_batch`` structures instead of one request per draw.

    Which parent is drawn never depends on the state of the cache, so a run is reproducible from its seed
    as long as every drawn parent can be obtained. After three consecutive failed requests the pool stops
    asking the server (a dead network would otherwise cost one timed-out request per draw); parents that
    are not cached then raise ``LookupError`` at once.
    """

    def __init__(self, index: Any, client: Any, cache_dir: str | os.PathLike, *, max_sites: int = MAX_SITES,
                 max_ehull: float = 0.05, experimental_only: bool = True, exclude_elements: Iterable[str] = (),
                 max_elements: int = 5, min_elements: int = 2, lazy_batch: int = 50, parents: str = "all") -> None:
        if parents not in PARENT_SETS:
            raise ValueError(f"unknown parent set {parents!r}; choose from {list(PARENT_SETS)}")
        self.index = index
        self.parents = parents
        self.client = client
        self.cache_dir = Path(cache_dir)
        self.max_sites = int(max_sites)
        self.lazy_batch = max(1, int(lazy_batch))
        self.db_version = str(getattr(index, "db_version", "") or "unknown")
        self.structure_dir = self.cache_dir / "structures" / _SAFE_NAME.sub("_", self.db_version)
        # Sorted here as well: the draw order of a seeded run must not depend on how the index orders rows.
        self.rows: list[dict] = sorted(index.template_rows(
            max_sites=max_sites, max_ehull=max_ehull, experimental_only=experimental_only,
            exclude_elements=tuple(sorted(set(exclude_elements))), max_elements=max_elements,
            min_elements=min_elements), key=lambda row: row["material_id"])
        if parents != "all":
            self.rows = [row for row in self.rows if parent_set_accepts(row, parents)]
        self._row_position = {row["material_id"]: i for i, row in enumerate(self.rows)}
        self._prototypes: dict[str, list[dict]] = {}
        for row in self.rows:
            self._prototypes.setdefault(row_prototype(row), []).append(row)
        self._prototype_keys = sorted(self._prototypes)
        self._added: dict[str, Structure] = {}                       # pseudo id -> structure (memory only)
        self._added_decorated: dict[str, tuple[Structure | None, str]] = {}
        self._unavailable: set[str] = set()                           # ids the server did not return
        self._failed_requests = 0                                     # consecutive; see _MAX_FAILED_REQUESTS

    # ------------------------------------------------------------------------------------------ sampling
    @property
    def n_prototypes(self) -> int:
        return len(self._prototype_keys)

    def row(self, material_id: str) -> dict | None:
        """The row of a parent (index row or the row given to :meth:`add_structure`), or None."""
        position = self._row_position.get(material_id)
        return None if position is None else self.rows[position]

    def sample_row(self, rng: np.random.Generator) -> dict:
        """Draw a parent row: uniformly over structure types, then uniformly within the type.

        Without the first step the handful of very common types (rock salt, perovskite, spinel, ...) would
        supply most parents. Raises ``LookupError`` when the pool is empty.
        """
        if not self._prototype_keys:
            raise LookupError("the template pool is empty: no index row passes the template filters")
        members = self._prototypes[self._prototype_keys[int(rng.integers(len(self._prototype_keys)))]]
        return members[int(rng.integers(len(members)))]

    # ---------------------------------------------------------------------------------------- disk cache
    def _path(self, material_id: str) -> Path:
        return self.structure_dir / f"{_SAFE_NAME.sub('_', material_id)}.json"

    def is_cached(self, material_id: str) -> bool:
        """True when the structure is available without a network request."""
        return material_id in self._added or self._path(material_id).is_file()

    def _read(self, material_id: str) -> dict | None:
        path = self._path(material_id)
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:   # truncated or corrupt file: treat as not cached
            logger.warning("ignoring unreadable structure cache file %s: %s", path, exc)
            return None
        if record.get("format") != FORMAT_VERSION:
            return None
        return record

    def _write(self, material_id: str, record: dict) -> None:
        path = self._path(material_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(record), encoding="utf-8")
        os.replace(tmp, path)   # atomic: readers never see a partial file

    @staticmethod
    def _to_structure(record: Mapping[str, Any]) -> Structure:
        return Structure(Lattice(record["lattice"]), record["species"], record["frac_coords"],
                         coords_are_cartesian=False)

    def _store(self, material_id: str, structure_dict: Mapping[str, Any]) -> bool:
        """Canonicalise one fetched structure and write it to the cache. False when it cannot be used."""
        try:
            raw = Structure.from_dict(dict(structure_dict))
            cell = canonical_cell(clean(raw), None)
            if cell is None or not cell.is_ordered:
                raise ValueError("no ordered canonical cell")
            self._write(material_id, {
                "format": FORMAT_VERSION, "material_id": material_id, "db_version": self.db_version,
                "nsites_source": len(raw), "lattice": cell.lattice.matrix.tolist(),
                "species": [site.specie.symbol for site in cell], "frac_coords": cell.frac_coords.tolist(),
            })
            return True
        except Exception as exc:
            logger.warning("template %s cannot be cached: %s", material_id, exc)
            self._unavailable.add(material_id)
            return False

    def _fetch(self, material_ids: list[str]) -> int:
        """Download and cache the given structures. Returns how many were cached. Never raises."""
        if self.client is None or not material_ids:
            return 0
        stored = 0
        for start in range(0, len(material_ids), _FETCH_BATCH):
            if self._failed_requests >= _MAX_FAILED_REQUESTS:
                break
            chunk = material_ids[start:start + _FETCH_BATCH]
            try:
                fetched = self.client.structures(chunk)
            except Exception as exc:   # one failed request must not end a run; the ids stay uncached
                self._failed_requests += 1
                logger.warning("fetching %d template structures failed: %s: %s", len(chunk), type(exc).__name__, exc)
                if self._failed_requests >= _MAX_FAILED_REQUESTS:
                    logger.error("%d consecutive structure requests failed; this pool now serves cached "
                                 "structures only", self._failed_requests)
                continue
            self._failed_requests = 0
            missing = [material_id for material_id in chunk if material_id not in fetched]
            if missing:   # never silently shorter than what was asked for
                logger.warning("the server returned no structure for %d of %d requested ids (first: %s)",
                               len(missing), len(chunk), missing[0])
                self._unavailable.update(missing)
            for material_id in chunk:
                if material_id in fetched:
                    stored += self._store(material_id, fetched[material_id])
        return stored

    def prefetch(self, material_ids: Iterable[str] | None = None) -> int:
        """Warm the disk cache for many parents at once (all rows when ``material_ids`` is None).

        Only structures that are not cached yet are requested, 400 per request. Returns the number of
        structures newly cached; failures are logged and skipped.
        """
        wanted = [row["material_id"] for row in self.rows] if material_ids is None else list(material_ids)
        missing = [m for m in dict.fromkeys(wanted) if not self.is_cached(m) and m not in self._unavailable]
        if not missing:
            return 0
        logger.info("fetching %d template structures from the Materials Project", len(missing))
        return self._fetch(missing)

    def _lazy_ids(self, material_id: str) -> list[str]:
        """The missing id plus the next uncached parents in id order, ``lazy_batch`` in total."""
        ids = [material_id]
        position = self._row_position.get(material_id)
        if position is None:
            return ids
        for row in self.rows[position + 1: position + 1 + 8 * self.lazy_batch]:
            if len(ids) >= self.lazy_batch:
                break
            other = row["material_id"]
            if other not in self._added and other not in self._unavailable and not self._path(other).is_file():
                ids.append(other)
        return ids

    def _record(self, material_id: str) -> dict:
        record = self._read(material_id)
        if record is None and material_id not in self._unavailable:
            self._fetch(self._lazy_ids(material_id))
            record = self._read(material_id)
        if record is None:
            raise LookupError(f"structure of {material_id} is not cached and could not be fetched")
        return record

    # ---------------------------------------------------------------------------------------- structures
    def get_structure(self, material_id: str) -> Structure:
        """Plain-element canonical primitive cell of a parent (a fresh object; callers may modify it).

        Raises ``LookupError`` when the structure is neither cached nor obtainable from the server.
        """
        if material_id in self._added:
            return self._added[material_id].copy()
        return self._to_structure(self._record(material_id))

    def get_decorated(self, material_id: str) -> tuple[Structure | None, str]:
        """Oxidation-state-decorated parent and the method label of :func:`umgen.chem.decorate`.

        Same cell and site order as :meth:`get_structure`. The result is computed once per material and
        then read from the cache. Raises ``LookupError`` like :meth:`get_structure`.
        """
        if material_id in self._added:
            if material_id not in self._added_decorated:
                self._added_decorated[material_id] = decorate(self._added[material_id])
            decorated, method = self._added_decorated[material_id]
            return (None if decorated is None else decorated.copy()), method
        record = self._record(material_id)
        structure = self._to_structure(record)
        stored = record.get("decoration")
        if stored is None:
            decorated, method = decorate(structure)
            stored = {"method": method}
            if decorated is not None:
                stored["oxidation_states"] = [int(round(site.specie.oxi_state)) for site in decorated]
            try:
                self._write(material_id, {**record, "decoration": stored})
            except OSError as exc:   # a read-only cache only costs time
                logger.debug("could not store the decoration of %s: %s", material_id, exc)
        # Always rebuild from the stored integers, so a freshly computed decoration and a cached one are
        # the same objects to the samplers (reproducibility must not depend on the state of the cache).
        states = stored.get("oxidation_states")
        if states is None:
            return None, stored["method"]
        structure.add_oxidation_state_by_site(states)
        return structure, stored["method"]

    def add_structure(self, pseudo_id: str, structure: Structure, row: Mapping[str, Any] | None = None) -> dict:
        """Register a structure that is not in the Materials Project as an additional parent.

        Used to let the survivors of one round be parents in the next. The structure is kept in memory only
        (it is hypothetical and must not enter the cache of known structures). Missing row fields
        (``formula_pretty``, ``formula_anonymous``, ``spacegroup_number``, ``nsites``, ``nelements``,
        ``chemsys``) are derived from the structure. Returns the stored row. Raises ``ValueError`` when the
        canonical cell exceeds the pool's site limit.
        """
        cell = canonical_cell(clean(structure), self.max_sites)
        if cell is None:
            raise ValueError(f"{pseudo_id}: primitive cell exceeds {self.max_sites} sites")
        composition = cell.composition
        full_row = {
            "formula_pretty": composition.reduced_formula,
            "formula_anonymous": composition.anonymized_formula,
            "spacegroup_number": spacegroup_number(cell),
            "nsites": len(cell),
            "nelements": len(composition.elements),
            "chemsys": "-".join(sorted(el.symbol for el in composition.elements)),
            "theoretical": True,
            "hypothetical": True,
        }
        full_row.update({key: value for key, value in (row or {}).items() if value is not None})
        full_row["material_id"] = pseudo_id
        if pseudo_id in self._row_position:   # replace an earlier registration under the same id
            old = self.rows[self._row_position[pseudo_id]]
            members = self._prototypes[row_prototype(old)]
            members.remove(old)
            if not members:
                del self._prototypes[row_prototype(old)]
            self.rows[self._row_position[pseudo_id]] = full_row
        else:
            self._row_position[pseudo_id] = len(self.rows)
            self.rows.append(full_row)
        self._prototypes.setdefault(row_prototype(full_row), []).append(full_row)
        self._prototype_keys = sorted(self._prototypes)
        self._added[pseudo_id] = cell
        self._added_decorated.pop(pseudo_id, None)
        return full_row

    def iter_cached_structures(self) -> Iterator[tuple[str, Structure]]:
        """``(material_id, structure)`` for every structure in the disk cache of this database version.

        Sorted by file name, so the order is stable. Structures registered with :meth:`add_structure` are
        not included: statistics of known structures must not contain hypothetical ones.
        """
        if not self.structure_dir.is_dir():
            return
        for path in sorted(self.structure_dir.glob("*.json")):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                if record.get("format") != FORMAT_VERSION:
                    continue
                yield record["material_id"], self._to_structure(record)
            except Exception as exc:
                logger.warning("skipping unreadable structure cache file %s: %s", path, exc)
