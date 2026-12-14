"""The novelty cascade: is a composition already known, and how well is that known?

Novelty is decided for the chemical composition, not for the structure, and it is reported as one of
five verdicts instead of a yes/no:

* ``experimental``: an experimental structure or measurement exists (COD, the MC3D list, a NEMAD row
  flagged experimental, a Materials Project entry with experimental provenance);
* ``literature``: the composition is mentioned without that guarantee (other NEMAD rows, the UCI
  SuperCon list, PubChem, a verified OpenAlex title/abstract match);
* ``computed``: someone already calculated it (Alexandria, a theoretical Materials Project entry);
* ``unknown``: every source that was asked answered and none has it;
* ``inconclusive``: nothing was found but at least one source could not be asked or could not decide.

"Unknown" is the ceiling of what this check can say. ICSD, the Pauling File, OQMD, AFLOW, JARVIS,
GNoME, NOMAD and the patent literature are not reachable; :meth:`NoveltyChecker.coverage_statement`
states this for every output.

Order (cheapest and most decisive first; measured 3 to 13 s per uncached composition, mostly COD latency):
Materials Project index, MC3D and UCI lists (offline) -> Alexandria (one request per chemical system)
-> COD (one request per system) -> NEMAD (four requests) -> PubChem -> OpenAlex (metered, only when it
can still change the verdict).
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
import warnings
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import requests
from pymatgen.core import Composition, Element, Structure

from ..chem import collapse_formula
from ..config import NOVELTY_SOURCES
from ..types import VERDICTS
from . import sources as src
from .normalize import fractions, iupac_compact, optimade_reduced, parse_loose, plain_composition

logger = logging.getLogger(__name__)

Record = dict[str, Any]

#: Databases that hold relevant compounds and cannot be queried from this program.
NOT_REACHABLE = ("ICSD", "Pauling File", "OQMD", "AFLOW", "JARVIS", "GNoME", "NOMAD", "patents")
SOURCE_LABELS = {
    "mp": "the Materials Project (local index)",
    "mc3d": "MC3D (offline list of experimentally known stoichiometric inorganics derived from ICSD 2017.2, MPDS and COD)",
    "uci": "the UCI SuperCon list (offline)",
    "alexandria": "Alexandria PBE (computed structures)",
    "cod": "the Crystallography Open Database",
    "nemad": "NEMAD (literature-mined magnetic, thermoelectric and superconductor tables)",
    "pubchem": "PubChem",
    "openalex": "an OpenAlex title/abstract search",
}
CACHE_SCHEMA = 1
MAX_NEAR_LISTED = 10
MAX_COUSINS_LISTED = 5
BREAKER_THRESHOLD = 3        # consecutive service failures of one source before it is paused
BREAKER_PAUSE_SECONDS = 300.0
_EXACT = 1e-6                # atomic-fraction distance below which two compositions are identical
_ELEMENT = re.compile(r"[A-Z][a-z]?")


class IndexLike(Protocol):
    """The part of :class:`umgen.mp.index.MPIndex` the checker needs; tests pass a small fake."""

    def has_formula(self, reduced_formula: str) -> bool: ...

    def formula_rows(self, reduced_formula: str) -> list[dict]: ...

    def chemsys_rows(self, chemsys: str) -> list[dict]: ...

    def iter_rows(self) -> Iterable[dict]: ...


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


@lru_cache(maxsize=1)
def _collapse_labels() -> dict[str, str]:
    """Element symbol -> the label :func:`umgen.chem.collapse_formula` gives it (``La`` -> ``Ln``, ``Hf`` -> ``Zr``).

    Derived from ``collapse_formula`` itself so that the two modules cannot disagree about which
    elements count as interchangeable. pymatgen warns once per superheavy element that it has no
    electronegativity; that is noise here, since the table is only walked to read the labels.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="No Pauling electronegativity", category=UserWarning)
        return {el.symbol: re.sub(r"\d+", "", collapse_formula(el.symbol)) for el in Element}


@lru_cache(maxsize=1)
def _family_symbols() -> frozenset[str]:
    """Elements that share their collapsed label with another element (the rare earths, Y, Zr and Hf)."""
    labels = _collapse_labels()
    shared = Counter(labels.values())
    return frozenset(symbol for symbol, label in labels.items() if shared[label] > 1)


def _family_key(symbols: Iterable[str]) -> tuple[str, ...]:
    labels = _collapse_labels()
    return tuple(sorted({labels.get(s, s) for s in symbols}))


def evidence_level(source: str, record: Record) -> str | None:
    """What a hit in ``source`` proves: ``"experimental"``, ``"literature"``, ``"computed"``; None for no hit."""
    if record.get("status") != "hit":
        return None
    extra = record.get("extra") or {}
    if source in ("cod", "mc3d"):
        return "experimental"
    if source == "mp":
        return "experimental" if extra.get("experimental") else "computed"
    if source == "nemad":
        return "experimental" if extra.get("n_experimental") else "literature"
    if source == "alexandria":
        return "computed"
    return "literature"   # uci, pubchem, openalex


def decide_verdict(records: dict[str, Record]) -> str:
    """Strongest evidence wins; without any hit a single failed source makes the answer inconclusive."""
    levels = {evidence_level(name, record) for name, record in records.items()}
    for verdict in VERDICTS[:3]:   # experimental, literature, computed
        if verdict in levels:
            return verdict
    if any(record.get("status") == "error" for record in records.values()):
        return "inconclusive"
    return "unknown"


class NoveltyChecker:
    """Runs the cascade for compositions and remembers every answer on disk.

    Args:
        index: local Materials Project index (``has_formula``, ``formula_rows``, ``chemsys_rows``,
            ``iter_rows``; ``db_version`` is used in the coverage statement when present).
        cache_dir: answers are stored under ``<cache_dir>/novelty/<source>/<chemical system>.json``
            with their fetch time. Alexandria and COD are stored per chemical system, so a second
            composition in the same system costs no request. Failed requests are never stored.
            NEMAD entries hold counts and DOIs only (its terms forbid redistributing rows).
        sources: which sources to use, a subset of ``umgen.config.NOVELTY_SOURCES``.
        composition_tolerance: largest atomic-fraction difference at which a database composition
            still counts as the same compound (COD and NEMAD list refined occupancies).
        openalex_budget_floor: USD of the daily OpenAlex allowance that is never touched.
        session: ``requests.Session`` to use; the shared one with the project's User-Agent by default.
        near_tolerance: compositions of the same elements up to this atomic-fraction distance are
            reported as off-stoichiometric or disordered relatives.
        cache_max_age_days: stored answers older than this are fetched again; None keeps them forever.
    """

    def __init__(self, index: IndexLike, cache_dir: str | Path, sources: Sequence[str] = NOVELTY_SOURCES,
                 composition_tolerance: float = 0.02, openalex_budget_floor: float = 0.05,
                 session: requests.Session | None = None, *, near_tolerance: float = 0.05,
                 cache_max_age_days: float | None = 30.0) -> None:
        unknown = sorted(set(sources) - set(NOVELTY_SOURCES))
        if unknown:
            raise ValueError(f"unknown novelty sources {unknown}; choose from {list(NOVELTY_SOURCES)}")
        if not 0 < composition_tolerance <= near_tolerance:
            raise ValueError("need 0 < composition_tolerance <= near_tolerance")
        self.index = index
        self.cache_dir = Path(cache_dir) / "novelty"
        self.sources = tuple(name for name in NOVELTY_SOURCES if name in set(sources))   # cascade order
        self.composition_tolerance = float(composition_tolerance)
        self.near_tolerance = float(near_tolerance)
        self.openalex_budget_floor = float(openalex_budget_floor)
        self.session = session
        self.cache_max_age = None if cache_max_age_days is None else timedelta(days=float(cache_max_age_days))
        self._documents: dict[Path, dict] = {}
        self._openalex_remaining: float | None = None
        self._failures: Counter[str] = Counter()
        self._paused_until: dict[str, float] = {}
        self._outcomes: dict[str, dict[str, str]] = {name: {} for name in self.sources}   # source -> formula -> status
        self._family_index: dict[str, dict[tuple[str, ...], dict[str, str | None]]] = {}
        self._mc3d_systems: dict[tuple[str, ...], list[str]] | None = None

    # --------------------------------------------------------------------------------------- public
    def prescreen(self, formula: str) -> dict[str, Any]:
        """Zero-network check: Materials Project index and the offline lists.

        Returns ``{"in_mp": bool, "mp_ids": [...], "mp_min_ehull": float | None, "offline_hits":
        {"mc3d": bool, "uci": bool}}`` (only the offline lists that are enabled).
        ``mp_min_ehull`` is the lowest ``energy_above_hull`` of the index rows, eV/atom.

        This runs for every generated candidate, so it does not raise: for a string that is not a
        chemical formula, or when the index cannot be read, the result says "nothing known" and
        carries the reason under an additional key ``"error"``.
        """
        try:
            comp = plain_composition(formula)
            rows = self._mp_rows(comp)
            hull = [float(r["energy_above_hull"]) for r in rows if r.get("energy_above_hull") is not None]
            return {
                "in_mp": bool(rows) or bool(self.index.has_formula(comp.reduced_formula)),
                "mp_ids": sorted(str(r["material_id"]) for r in rows),
                "mp_min_ehull": min(hull) if hull else None,
                "offline_hits": {name: src.offline_set(comp, name)["status"] == "hit"
                                 for name in ("mc3d", "uci") if name in self.sources},
            }
        except Exception as exc:  # noqa: BLE001 - one bad candidate must never stop a run
            logger.warning("novelty pre-screen failed for %r: %s", formula, exc)
            return {"in_mp": False, "mp_ids": [], "mp_min_ehull": None, "offline_hits": {},
                    "error": f"{type(exc).__name__}: {exc}"[:200]}

    def check(self, formula: str, structure: Structure | None = None, *, use_openalex: bool = True) -> dict[str, Any]:
        """Run the cascade for one composition and return the ``Candidate.novelty`` dict.

        ``{"verdict", "in_mp", "sources": {name: record}, "analogs": [...], "flags": [...],
        "checked_at"}``. Each record is ``{"status", "count", "detail", "ids", "extra"}``; the
        Alexandria record of a hit carries ``extra["alexandria_hull_distance"]`` (eV/atom, also as
        ``min_hull_distance``) and the matching ids, independent DFT evidence for later validation.

        The metered OpenAlex search runs only when ``use_openalex`` is true and the verdict so far is
        neither ``experimental`` nor ``literature`` (it could not change those). A stored OpenAlex
        answer is used in any case, since it is free. Flags:

        * ``near_known_composition``: a composition of the same elements within ``near_tolerance``
          exists in the Materials Project, MC3D, COD or NEMAD (listed in ``analogs`` with
          ``relation = "near_composition"``); the candidate may be an ordered model of a known
          off-stoichiometric or disordered phase.
        * ``lanthanide_or_zr_hf_analogue_known``: replacing rare earths by one label and Hf by Zr gives
          the formula of a compound in the Materials Project or MC3D (up to five listed with
          ``relation = "lanthanide_or_zr_hf_analogue"``).
        * ``novelty_check_incomplete``: a source failed, or the literature search was skipped for lack
          of budget.
        * ``no_literature_search``: OpenAlex is enabled but was not asked for this composition.

        ``structure`` is accepted so that callers can pass what they have; the decision is made on the
        composition alone. This method does not raise: an unparsable formula gives ``inconclusive``
        with the flag ``invalid_formula``.
        """
        checked_at = _utcnow().isoformat()
        try:
            comp = plain_composition(formula)
        except ValueError as exc:
            logger.warning("novelty check skipped: %s", exc)
            return {"verdict": "inconclusive", "in_mp": False, "sources": {}, "analogs": [], "flags": ["invalid_formula"],
                    "checked_at": checked_at}
        elements = sorted(el.symbol for el in comp)
        chemsys = "-".join(elements)
        key = optimade_reduced(comp)
        mp_rows: list[dict] = []
        mp_failure: Record | None = None
        try:
            mp_rows = self._mp_rows(comp)
        except Exception as exc:  # noqa: BLE001 - an unreadable index is a failed source, not "not in MP"
            logger.exception("Materials Project index lookup failed for %s", key)
            mp_failure = src.make_record("error", detail=f"index lookup failed: {type(exc).__name__}: {exc}"[:200])
        records: dict[str, Record] = {}
        systems: dict[str, Record] = {}
        steps: dict[str, Callable[[], Record]] = {
            "mp": lambda: mp_failure or self._mp_record(key, mp_rows),
            "mc3d": lambda: src.offline_set(comp, "mc3d"),
            "uci": lambda: src.offline_set(comp, "uci"),
            "alexandria": lambda: self._alexandria(comp, elements, chemsys, systems),
            "cod": lambda: self._cod(comp, elements, chemsys, systems),
            "nemad": lambda: self._stored(
                "nemad", chemsys, key,
                lambda: src.nemad(comp, self.composition_tolerance, self.near_tolerance, session=self.session),
                params={"tol": self.composition_tolerance, "near_tol": self.near_tolerance}),
            "pubchem": lambda: self._stored("pubchem", chemsys, key, lambda: src.pubchem(comp, session=self.session)),
            "openalex": lambda: self._openalex(comp, chemsys, key, use_openalex, decide_verdict(records)),
        }
        for name in self.sources:
            record = self._guard(name, steps[name])
            records[name] = record
            self._outcomes[name][key] = record["status"]   # the latest answer per composition

        analogs: list[dict[str, Any]] = []
        flags: list[str] = []
        near = self._guard("near", lambda: self._near_compositions(comp, elements, systems, records), default=[])
        if near:
            flags.append("near_known_composition")
            analogs.extend(near)
        cousins = self._guard("cousins", lambda: self._cousins(key, elements), default=[])
        if cousins:
            flags.append("lanthanide_or_zr_hf_analogue_known")
            analogs.extend(cousins)
        openalex = records.get("openalex")
        not_searched = openalex["extra"].get("reason") if openalex and openalex["status"] == "skipped" else None
        if any(record["status"] == "error" for record in records.values()) or not_searched == "budget":
            flags.append("novelty_check_incomplete")
        if not_searched in ("budget", "not_requested", "not_searchable"):
            flags.append("no_literature_search")
        return {"verdict": decide_verdict(records), "in_mp": bool(mp_rows), "sources": records, "analogs": analogs,
                "flags": flags, "checked_at": checked_at}

    def coverage_statement(self) -> str:
        """The sentence every output must carry: what was checked, what failed, what cannot be checked."""
        version = getattr(self.index, "db_version", None)
        names = []
        for name in self.sources:
            label = SOURCE_LABELS[name]
            if name == "mp" and version:
                label = label.replace("local index", f"release {version}, local index")
            names.append(label)
        text = (f"Novelty was checked for the chemical composition only, as of {_utcnow().date().isoformat()} (UTC), "
                f"against: {'; '.join(names) if names else 'no source'}.")
        notes = []
        for name in self.sources:
            tally = Counter(self._outcomes[name].values())
            total = sum(tally.values())
            if tally["error"]:
                notes.append(f"{name} gave no usable answer for {tally['error']} of {total} compositions")
            if name == "openalex" and total:
                notes.append(f"the OpenAlex search was run or reused for {total - tally['skipped']} of {total} "
                             "compositions (it is metered and is skipped when stronger evidence exists)")
        if notes:
            text += " In this run " + "; ".join(notes) + "."
        disabled = [name for name in NOVELTY_SOURCES if name not in self.sources]
        if disabled:
            text += f" Switched off for this run: {', '.join(disabled)}."
        text += (f" Not checked, because they cannot be reached from this program: {', '.join(NOT_REACHABLE)}."
                 ' "Unknown" therefore means "not found in the sources listed", not "proven to be new".')
        return text

    # ------------------------------------------------------------------------------ Materials Project
    def _mp_rows(self, comp: Composition) -> list[dict]:
        return list(self.index.formula_rows(comp.reduced_formula))

    def _mp_record(self, key: str, rows: list[dict]) -> Record:
        """Record for the local Materials Project index; ``extra["experimental"]`` when a row is not theoretical."""
        version = getattr(self.index, "db_version", None)
        if not rows:
            return src.make_record("miss", 0, f"{key} is not in the Materials Project index", db_version=version)
        ids = sorted(str(r["material_id"]) for r in rows)
        n_experimental = sum(1 for r in rows if r.get("theoretical") is False)
        hull = [float(r["energy_above_hull"]) for r in rows if r.get("energy_above_hull") is not None]
        return src.make_record(
            "hit", len(rows), f"{len(rows)} Materials Project entries, {n_experimental} with experimental provenance",
            ids[:20], experimental=n_experimental > 0, n_experimental=n_experimental,
            min_e_above_hull=min(hull) if hull else None, db_version=version)

    # ------------------------------------------------------------------------------- network sources
    def _alexandria(self, comp: Composition, elements: list[str], chemsys: str, systems: dict[str, Record]) -> Record:
        systems["alexandria"] = self._stored(
            "alexandria", chemsys, chemsys, lambda: src.alexandria_system(elements, session=self.session))
        record = src.alexandria_match(comp, systems["alexandria"])
        record["extra"]["fetched_at"] = systems["alexandria"]["extra"].get("fetched_at")
        return record

    def _cod(self, comp: Composition, elements: list[str], chemsys: str, systems: dict[str, Record]) -> Record:
        systems["cod"] = self._stored("cod", chemsys, chemsys, lambda: src.cod_system(elements, session=self.session))
        record = src.cod_match(comp, systems["cod"], self.composition_tolerance)
        record["extra"]["fetched_at"] = systems["cod"]["extra"].get("fetched_at")
        return record

    def _openalex(self, comp: Composition, chemsys: str, key: str, use_openalex: bool, verdict_so_far: str) -> Record:
        stored = self._load("openalex", chemsys, key, {})
        if stored is not None:
            return stored
        if verdict_so_far in ("experimental", "literature"):
            return src.make_record("skipped", detail=f"not needed: {verdict_so_far} evidence already found",
                                   reason="not_needed")
        if not use_openalex:
            return src.make_record("skipped", detail="literature search not requested for this check",
                                   reason="not_requested")
        record = self._fetch("openalex", lambda: src.openalex_verified(
            comp, budget_floor=self.openalex_budget_floor, remaining_usd=self._openalex_remaining, session=self.session))
        remaining = record["extra"].get("remaining_usd")
        if remaining is not None:
            self._openalex_remaining = float(remaining)
        if record["status"] in ("hit", "miss") or record["extra"].get("unverified"):
            self._save("openalex", chemsys, key, {}, record)   # an unverifiable answer is an answer; asking again costs money
        return record

    # ------------------------------------------------------------------------------------- relatives
    def _near_compositions(self, comp: Composition, elements: list[str], systems: dict[str, Record],
                           records: dict[str, Record]) -> list[dict[str, Any]]:
        """Known compositions of the same elements within ``near_tolerance`` that are not the composition itself.

        One entry per composition, nearest first; a composition found in several sources names the
        first one in ``source`` and the others in ``also_in``.
        """
        target = fractions(comp)
        found: dict[tuple, dict[str, Any]] = {}

        def consider(source: str, text: str, ident: Any, other: Composition | None, lower: float) -> None:
            if other is None:
                return
            theirs = fractions(other)
            if set(theirs) != set(target):
                return
            distance = max(abs(target[el] - theirs[el]) for el in target)
            if not lower <= distance <= self.near_tolerance + _EXACT:
                return
            slot = tuple(sorted((el, round(fraction, 4)) for el, fraction in theirs.items()))   # one per composition
            if slot not in found:
                found[slot] = {"relation": "near_composition", "formula": text, "source": source,
                               "id": None if ident is None else str(ident), "distance": round(distance, 4)}
            elif found[slot]["source"] != source and source not in found[slot].setdefault("also_in", []):
                found[slot]["also_in"].append(source)

        if "mp" in self.sources:
            rows = sorted(self.index.chemsys_rows("-".join(elements)), key=lambda r: str(r.get("material_id")))
            for row in rows:
                text = str(row["formula_pretty"])
                consider("mp", text, row.get("material_id"), self._try_parse(text), _EXACT)
        if "mc3d" in self.sources:
            for text in self._mc3d_by_elements().get(tuple(elements), ()):
                consider("mc3d", iupac_compact(text), None, self._try_parse(text), _EXACT)
        if "cod" in systems and systems["cod"]["status"] == "hit":
            for row in systems["cod"]["extra"].get("rows") or []:   # closer COD entries are already counted as hits
                consider("cod", row["formula"], row["id"], parse_loose(row["formula"]), self.composition_tolerance)
        listed = sorted(found.values(), key=lambda e: (e["distance"], e["source"], e["formula"]))[:MAX_NEAR_LISTED]
        n_nemad = int((records.get("nemad") or {}).get("extra", {}).get("n_near") or 0)
        if n_nemad:   # NEMAD rows may not be passed on: only their number is reported
            listed.append({"relation": "near_composition", "formula": None, "source": "nemad", "id": None,
                           "distance": None, "count": n_nemad})
        return listed

    def _cousins(self, key: str, elements: list[str]) -> list[dict[str, Any]]:
        """Known compounds whose formula equals the candidate's after merging rare earths and Zr/Hf.

        At most ``MAX_COUSINS_LISTED`` compositions, Materials Project first, then MC3D, alphabetical.
        """
        if not _family_symbols().intersection(elements):
            return []
        group = _family_key(elements)
        collapsed = collapse_formula(key)
        found: dict[str, dict[str, Any]] = {}
        for source in ("mp", "mc3d"):
            if source not in self.sources:
                continue
            for text, ident in sorted(self._family(source).get(group, {}).items()):
                try:
                    slot = optimade_reduced(text)
                    if slot == key or collapse_formula(text) != collapsed:
                        continue
                except ValueError:
                    continue
                if slot in found:
                    if found[slot]["source"] != source:
                        found[slot].setdefault("also_in", []).append(source)
                elif len(found) < MAX_COUSINS_LISTED:
                    found[slot] = {"relation": "lanthanide_or_zr_hf_analogue",
                                   "formula": text if source == "mp" else iupac_compact(text), "source": source,
                                   "id": ident, "distance": None}
        return list(found.values())

    def _family(self, source: str) -> dict[tuple[str, ...], dict[str, str | None]]:
        """Formulas of ``source`` that contain a rare earth, Y, Zr or Hf, grouped by collapsed element set.

        Built once per checker: one pass over the index (about 0.2 s for the full Materials Project)
        instead of collapsing 150 thousand formulas, of which a check needs a few dozen.
        """
        if source not in self._family_index:
            family = _family_symbols()
            grouped: dict[tuple[str, ...], dict[str, str | None]] = {}
            if source == "mp":
                pairs: Iterable[tuple[str, str | None]] = (
                    (str(row["formula_pretty"]), str(row["material_id"])) for row in self.index.iter_rows())
            else:
                pairs = ((text, None) for text in src.offline_formulas(source))
            for text, ident in pairs:
                symbols = set(_ELEMENT.findall(text))
                if not family.intersection(symbols):
                    continue
                slot = grouped.setdefault(_family_key(symbols), {})
                known = slot.get(text)
                if text not in slot or (ident is not None and known is not None and ident < known):
                    slot[text] = ident   # one id per formula: the smallest, so the listing is reproducible
            self._family_index[source] = grouped
        return self._family_index[source]

    def _mc3d_by_elements(self) -> dict[tuple[str, ...], list[str]]:
        if self._mc3d_systems is None:
            grouped: dict[tuple[str, ...], list[str]] = {}
            for text in sorted(src.offline_formulas("mc3d")):
                grouped.setdefault(tuple(sorted(set(_ELEMENT.findall(text)))), []).append(text)
            self._mc3d_systems = grouped
        return self._mc3d_systems

    @staticmethod
    def _try_parse(text: str) -> Composition | None:
        try:
            return plain_composition(text)
        except ValueError:   # an unreadable database formula is skipped, not fatal
            return None

    # ------------------------------------------------------------------------- failures and the cache
    def _guard(self, name: str, step: Callable[[], Any], default: Any = None) -> Any:
        """Run one step of a check; a bug or a malformed stored answer becomes an error record, not a crash."""
        try:
            return step()
        except Exception as exc:  # noqa: BLE001 - one bad composition must never stop a run
            logger.exception("novelty step %s failed", name)
            if default is not None:
                return default
            return src.make_record("error", detail=f"internal error: {type(exc).__name__}: {exc}"[:200])

    def _fetch(self, source: str, fetch: Callable[[], Record]) -> Record:
        """Ask a network source, pausing it after repeated service failures.

        Without the pause a host that is down would cost three timed-out attempts per composition for
        the rest of a run. A paused source returns ``error`` records, so affected compositions come out
        as inconclusive, never as misses.
        """
        until = self._paused_until.get(source)
        if until is not None:
            if time.monotonic() < until:
                return src.make_record("error", detail=f"not asked: {source} failed {BREAKER_THRESHOLD} times in a row "
                                       f"and is paused for {BREAKER_PAUSE_SECONDS:.0f} s", transient=True, paused=True)
            del self._paused_until[source]
        record = fetch()
        if record["status"] == "error" and record["extra"].get("transient"):
            self._failures[source] += 1
            if self._failures[source] >= BREAKER_THRESHOLD:
                self._failures[source] = 0
                self._paused_until[source] = time.monotonic() + BREAKER_PAUSE_SECONDS
                logger.warning("novelty source %s paused for %.0f s after %d consecutive failures", source,
                               BREAKER_PAUSE_SECONDS, BREAKER_THRESHOLD)
        else:
            self._failures[source] = 0
        return record

    def _stored(self, source: str, chemsys: str, key: str, fetch: Callable[[], Record],
                params: dict[str, Any] | None = None) -> Record:
        """The stored answer for ``key`` if there is a fresh one, otherwise fetch it and store a usable result."""
        params = params or {}
        record = self._load(source, chemsys, key, params)
        if record is None:
            record = self._fetch(source, fetch)
            if record["status"] in ("hit", "miss"):
                self._save(source, chemsys, key, params, record)
        return record

    def _path(self, source: str, chemsys: str) -> Path:
        return self.cache_dir / source / f"{chemsys}.json"

    def _document(self, source: str, chemsys: str) -> dict:
        path = self._path(source, chemsys)
        if path not in self._documents:
            document: dict = {}
            if path.exists():
                try:
                    with path.open(encoding="utf-8") as handle:
                        loaded = json.load(handle)
                    if isinstance(loaded, dict) and loaded.get("schema") == CACHE_SCHEMA and isinstance(loaded.get("entries"), dict):
                        document = loaded
                except (OSError, ValueError) as exc:
                    logger.warning("ignoring unreadable novelty cache file %s: %s", path, exc)
            if not document:
                document = {"schema": CACHE_SCHEMA, "source": source, "chemsys": chemsys, "entries": {}}
            self._documents[path] = document
        return self._documents[path]

    def _load(self, source: str, chemsys: str, key: str, params: dict[str, Any]) -> Record | None:
        """The stored record for ``key``, or None when there is none that is intact, fresh and made with ``params``."""
        entry = self._document(source, chemsys)["entries"].get(key)
        if not isinstance(entry, dict) or entry.get("params") != params:
            return None
        stored = entry.get("record")
        if not (isinstance(stored, dict) and stored.get("status") in ("hit", "miss", "error")
                and isinstance(stored.get("extra"), dict) and {"count", "detail", "ids"} <= set(stored)):
            return None   # a damaged entry is fetched again instead of failing every later check
        if self.cache_max_age is not None:
            try:
                expired = _utcnow() - datetime.fromisoformat(entry["fetched_at"]) > self.cache_max_age
            except (KeyError, TypeError, ValueError):   # missing, malformed or without time zone: fetch again
                return None
            if expired:
                return None
        record = dict(stored)
        record["extra"] = {**stored["extra"], "fetched_at": entry.get("fetched_at")}
        return record

    def _save(self, source: str, chemsys: str, key: str, params: dict[str, Any], record: Record) -> None:
        """Store an answer with its fetch time. Written to a temporary file first so a crash cannot corrupt it."""
        document = self._document(source, chemsys)
        fetched_at = _utcnow().isoformat()
        stored = dict(record)
        stored["extra"] = {k: v for k, v in record["extra"].items() if k != "fetched_at"}
        document["entries"][key] = {"fetched_at": fetched_at, "params": params, "record": stored}
        record["extra"]["fetched_at"] = fetched_at
        path = self._path(source, chemsys)
        temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(document, handle)
            os.replace(temporary, path)
        except OSError as exc:
            logger.warning("could not write novelty cache file %s: %s", path, exc)
