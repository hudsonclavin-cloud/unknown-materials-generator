"""Data-mined pair-distance prior: how unusual are the contacts of each atom?

This is the crystal analogue of AlphaFold's distogram, built from data instead of predicted by a network:
for every unordered pair of elements the library stores the distribution of first-shell distances observed
in known structures (the cached template structures from the Materials Project). A candidate is then
scored site by site: a contact much shorter or longer than anything seen for that element pair gives a
large deviation. The per-site scores feed the per-site part of the confidence score.

What it is not: evidence of stability. It only says whether the local geometry looks like geometry that has
been observed. Distributions that mix bonding situations (O-O in peroxides and in oxides of large cations)
are broad, so the score is insensitive there; the hard distance gates in ``umgen.plausibility`` remain
the safety net.

Conventions
-----------
* First shell of a site: every neighbour within ``tol`` (1.25) times the site's nearest-neighbour distance.
* A contact is recorded from the point of view of each of its two sites when it lies in both first shells,
  so symmetric contacts weigh twice; robust statistics are insensitive to this.
* ``sigma`` is 1.4826 x the median absolute deviation, floored at ``SIGMA_FLOOR`` so that a pair seen at
  nearly one single distance does not turn a 0.05 A difference into a huge deviation.
* A pair with fewer than ``MIN_SAMPLES`` samples falls back to the covalent-radius sum times the library's
  global median ratio, with the library's global relative spread.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from pymatgen.core import Structure

from .chem import covalent_radius

logger = logging.getLogger(__name__)

FORMAT_VERSION = 1
FIRST_SHELL_TOLERANCE = 1.25
MIN_SAMPLES = 20            # below this a pair uses the covalent-radius fallback
SIGMA_FLOOR = 0.05          # A
MAX_Z = 99.0                # cap, also the score of a site without any neighbour (keeps the output JSON-safe)
_DEFAULT_RATIO_MEDIAN = 1.0   # first-shell distance over covalent-radius sum, used by an empty library
_DEFAULT_RATIO_SIGMA = 0.15
_NEIGHBOUR_CUTOFF = 6.0
_MAX_CUTOFF = 24.0


def pair_key(a: str, b: str) -> str:
    """Canonical key of an unordered element pair: the two symbols in alphabetical order, e.g. ``"Cl-Na"``."""
    return "-".join(sorted((a, b)))


def first_shell_contacts(structure: Structure, tol: float = FIRST_SHELL_TOLERANCE
                         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """First-shell contacts as arrays ``(centre index, neighbour index, distance)``.

    The search radius starts at 6 A and doubles until every site has a neighbour (or 24 A is reached, in
    which case the remaining sites simply have no contacts).
    """
    cutoff = _NEIGHBOUR_CUTOFF
    while True:
        centre, neighbour, _, dist = structure.get_neighbor_list(cutoff)
        nearest = np.full(len(structure), np.inf)
        if len(dist):
            np.minimum.at(nearest, centre, dist)
        if np.isfinite(nearest).all() or cutoff >= _MAX_CUTOFF:
            break
        cutoff *= 2.0
    if not len(dist):
        empty = np.array([], dtype=int)
        return empty, empty, np.array([], dtype=float)
    keep = dist <= tol * nearest[centre]
    return centre[keep], neighbour[keep], dist[keep]


class PairDistanceLibrary:
    """Robust first-shell distance statistics per element pair, and scores derived from them.

    ``pairs`` maps :func:`pair_key` to ``{"n", "median", "sigma", "p01", "p99"}`` (distances in A).
    ``ratio_median`` / ``ratio_sigma`` describe distance over covalent-radius sum across all pairs and
    drive the fallback for pairs with too few samples.
    """

    def __init__(self, pairs: dict[str, dict[str, float]] | None = None, *, n_structures: int = 0,
                 ratio_median: float = _DEFAULT_RATIO_MEDIAN, ratio_sigma: float = _DEFAULT_RATIO_SIGMA,
                 tol: float = FIRST_SHELL_TOLERANCE, source: str = "") -> None:
        self.pairs: dict[str, dict[str, float]] = dict(pairs or {})
        self.n_structures = int(n_structures)
        self.ratio_median = float(ratio_median)
        self.ratio_sigma = float(ratio_sigma)
        self.tol = float(tol)
        self.source = source

    @property
    def n_pairs(self) -> int:
        """Number of element pairs with stored statistics (including those below ``MIN_SAMPLES``)."""
        return len(self.pairs)

    # ------------------------------------------------------------------------------------ construction
    @classmethod
    def build(cls, structures: Iterable[Structure], *, tol: float = FIRST_SHELL_TOLERANCE,
              source: str = "") -> "PairDistanceLibrary":
        """Collect first-shell distances from ``structures`` (plain or decorated; only elements are used).

        A structure that cannot be processed (disordered sites, a failing neighbour search) is skipped with
        a debug log; it never aborts the build.
        """
        samples: dict[str, list[np.ndarray]] = {}
        ratios: list[np.ndarray] = []
        n_used = 0
        for structure in structures:
            try:
                symbols = np.array([site.specie.symbol for site in structure])
                centre, neighbour, dist = first_shell_contacts(structure, tol)
            except Exception as exc:
                logger.debug("pair-distance build skipped a structure: %s", exc)
                continue
            if not len(dist):
                continue
            n_used += 1
            radii = np.array([covalent_radius(s) for s in symbols])
            ratios.append(dist / (radii[centre] + radii[neighbour]))
            first, second = symbols[centre], symbols[neighbour]
            swap = first > second
            lo, hi = np.where(swap, second, first), np.where(swap, first, second)
            keys = np.char.add(np.char.add(lo, "-"), hi)
            for key in np.unique(keys):
                samples.setdefault(str(key), []).append(dist[keys == key])
        pairs: dict[str, dict[str, float]] = {}
        for key in sorted(samples):
            d = np.concatenate(samples[key])
            median = float(np.median(d))
            mad = float(np.median(np.abs(d - median)))
            pairs[key] = {
                "n": int(len(d)),
                "median": round(median, 4),
                "sigma": round(1.4826 * mad, 4),
                "p01": round(float(np.percentile(d, 1)), 4),
                "p99": round(float(np.percentile(d, 99)), 4),
            }
        if ratios:
            all_ratios = np.concatenate(ratios)
            ratio_median = float(np.median(all_ratios))
            ratio_sigma = float(1.4826 * np.median(np.abs(all_ratios - ratio_median)))
        else:
            ratio_median, ratio_sigma = _DEFAULT_RATIO_MEDIAN, _DEFAULT_RATIO_SIGMA
        return cls(pairs, n_structures=n_used, ratio_median=round(ratio_median, 4),
                   ratio_sigma=round(max(ratio_sigma, 0.02), 4), tol=tol, source=source)

    # ------------------------------------------------------------------------------------- persistence
    def to_dict(self) -> dict[str, Any]:
        return {"format": FORMAT_VERSION, "source": self.source, "n_structures": self.n_structures,
                "tol": self.tol, "ratio_median": self.ratio_median, "ratio_sigma": self.ratio_sigma,
                "pairs": self.pairs}

    def save(self, path: str | os.PathLike) -> Path:
        """Write the library as JSON (atomically: a crashed run never leaves a truncated file)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(self.to_dict(), sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path: str | os.PathLike) -> "PairDistanceLibrary":
        """Read a library written by :meth:`save`. Raises ``ValueError`` for an unknown format version."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != FORMAT_VERSION:
            raise ValueError(f"{path}: unsupported pair-distance library format {data.get('format')!r}")
        return cls(data["pairs"], n_structures=data.get("n_structures", 0),
                   ratio_median=data.get("ratio_median", _DEFAULT_RATIO_MEDIAN),
                   ratio_sigma=data.get("ratio_sigma", _DEFAULT_RATIO_SIGMA),
                   tol=data.get("tol", FIRST_SHELL_TOLERANCE), source=data.get("source", ""))

    # ----------------------------------------------------------------------------------------- scoring
    def reference(self, a: str, b: str) -> tuple[float, float, bool]:
        """``(expected distance, sigma, from_statistics)`` for an element pair, in A.

        ``from_statistics`` is False when the pair has fewer than ``MIN_SAMPLES`` samples and the
        covalent-radius fallback was used.
        """
        stats = self.pairs.get(pair_key(a, b))
        if stats is not None and stats["n"] >= MIN_SAMPLES:
            return float(stats["median"]), max(float(stats["sigma"]), SIGMA_FLOOR), True
        radius_sum = covalent_radius(a) + covalent_radius(b)
        return self.ratio_median * radius_sum, max(self.ratio_sigma * radius_sum, SIGMA_FLOOR), False

    def _scores(self, structure: Structure) -> tuple[list[float], int]:
        """Per-site scores and the number of distinct element pairs scored without statistics."""
        symbols = [site.specie.symbol for site in structure]
        centre, neighbour, dist = first_shell_contacts(structure, self.tol)
        scores = np.full(len(structure), MAX_Z)   # a site without any neighbour keeps the cap
        seen = np.zeros(len(structure), dtype=bool)
        fallback_pairs: set[str] = set()
        cache: dict[str, tuple[float, float, bool]] = {}
        for i, j, d in zip(centre.tolist(), neighbour.tolist(), dist.tolist()):
            key = pair_key(symbols[i], symbols[j])
            if key not in cache:
                cache[key] = self.reference(symbols[i], symbols[j])
            expected, sigma, from_stats = cache[key]
            if not from_stats:
                fallback_pairs.add(key)
            z = min(abs(d - expected) / sigma, MAX_Z)
            scores[i] = z if not seen[i] else max(scores[i], z)
            seen[i] = True
        return [round(float(z), 3) for z in scores], len(fallback_pairs)

    def site_scores(self, structure: Structure) -> list[float]:
        """One deviation per site: the largest ``|d - expected| / sigma`` over the site's first-shell contacts.

        Values near or below 3 are ordinary for real structures; the cap ``MAX_Z`` (99) marks a site with
        no neighbour within 24 A. The list follows the site order of ``structure``.
        """
        return self._scores(structure)[0]

    def summary(self, structure: Structure) -> dict[str, Any]:
        """``{"pair_z_max", "pair_z_mean", "n_pairs_without_stats"}`` for one structure."""
        scores, n_fallback = self._scores(structure)
        if not scores:
            return {"pair_z_max": None, "pair_z_mean": None, "n_pairs_without_stats": 0}
        return {"pair_z_max": round(max(scores), 3), "pair_z_mean": round(float(np.mean(scores)), 3),
                "n_pairs_without_stats": n_fallback}


def default_library_path(cache_dir: str | os.PathLike) -> Path:
    """Where the library built from the template cache is stored: ``<cache_dir>/pairdist/library.json``."""
    return Path(cache_dir) / "pairdist" / "library.json"


def build_library_from_pool(cache_dir: str | os.PathLike | None, pool: Any, *,
                            max_structures: int | None = None) -> PairDistanceLibrary:
    """Build the library from every structure a ``TemplatePool`` has cached on disk, and save it.

    ``pool`` only needs ``iter_cached_structures()`` yielding ``(material_id, Structure)`` in a stable
    order; ``max_structures`` limits the build to the first structures of that order. The library is
    written to :func:`default_library_path` unless ``cache_dir`` is None or no structure was available
    (an empty library, which scores everything with the covalent-radius fallback, is never saved).
    """
    def structures() -> Iterable[Structure]:
        for count, (_, structure) in enumerate(pool.iter_cached_structures()):
            if max_structures is not None and count >= max_structures:
                return
            yield structure

    library = PairDistanceLibrary.build(structures(), source="template structure cache")
    logger.info("pair-distance library: %d structures, %d element pairs", library.n_structures, library.n_pairs)
    if cache_dir is not None and library.n_structures > 0:
        library.save(default_library_path(cache_dir))
    return library


def load_or_build_library(cache_dir: str | os.PathLike, pool: Any, *, sample_size: int = 3000
                          ) -> PairDistanceLibrary:
    """The library a run should use: the saved one when it exists, otherwise a freshly built one.

    Without a saved library, a deterministic sample of the pool's parents (``sample_size`` rows evenly
    spread over the id-sorted row list) is used: the ones missing from the disk cache are fetched with
    ``pool.prefetch`` (8 requests for the default size), and the library is built from exactly that sample,
    so the result does not depend on what else happens to be cached. It is saved for later runs when at
    least half of the sample was available; otherwise (offline with a cold cache) the result, possibly an
    empty library that scores everything with the covalent-radius fallback, is used but not kept. Run
    :func:`build_library_from_pool` after warming the whole cache for the most complete statistics.
    """
    path = default_library_path(cache_dir)
    if path.is_file():
        try:
            return PairDistanceLibrary.load(path)
        except (OSError, ValueError, KeyError) as exc:
            logger.warning("rebuilding the pair-distance library, %s is unreadable: %s", path, exc)
    ids = [row["material_id"] for row in pool.rows if not row.get("hypothetical")]
    if sample_size > 0 and len(ids) > sample_size:
        ids = ids[:: len(ids) // sample_size][:sample_size]
    try:
        pool.prefetch(ids)
    except Exception as exc:   # the library is optional; a failed download must not stop the set-up
        logger.warning("could not fetch template structures for the pair-distance library: %s", exc)

    def structures() -> Iterable[Structure]:
        for material_id in ids:
            if pool.is_cached(material_id):
                try:
                    yield pool.get_structure(material_id)
                except Exception as exc:
                    logger.debug("pair-distance library: skipping %s: %s", material_id, exc)

    library = PairDistanceLibrary.build(structures(), source=f"sample of {len(ids)} template structures")
    logger.info("pair-distance library: %d structures, %d element pairs", library.n_structures, library.n_pairs)
    if library.n_structures > 0 and 2 * library.n_structures >= len(ids):
        library.save(path)   # a library from a mostly failed download is used for this run but not kept
    return library
