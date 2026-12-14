"""One client per external novelty source. Every function returns the same kind of record.

A record is ``{"status": "hit" | "miss" | "error" | "skipped", "count": int, "detail": str,
"ids": [str], "extra": {...}}``. The four states are kept strictly apart because they mean different
things for a novelty claim:

* ``hit``: the source has the composition.
* ``miss``: the source answered and does not have it.
* ``error``: the source could not be asked or its answer could not be used. This is never reported as
  a miss: an unreachable database says nothing about novelty.
* ``skipped``: the source was deliberately not asked (budget floor, not applicable).

What each source means and how it must be queried was measured on 20 formulas (8 known compounds, 4
Alexandria-only predictions, 8 nonsense formulas; 0 false positives in every source):

==========  =====================================  ==========================================  =========
source      evidence it gives                      query that works                            recall 8
==========  =====================================  ==========================================  =========
alexandria  already computed (DFT, PBE)            one OPTIMADE request per chemical system    8/8
cod         experimental structure                 strict element set, then local fractions    7/8
mc3d        experimental (ICSD/MPDS/COD-derived)   offline list                                5/8
nemad       mentioned in the literature            element-set endpoints, then local fractions 5/8
pubchem     registered substance                   order-insensitive formula search            5/8
uci         SuperCon superconductor list           offline list                                3/8
openalex    title/abstract mention                 OR of spellings, regex-verified             8/8
==========  =====================================  ==========================================  =========

Functions never raise for anything a server or the network does; they return an ``error`` record.
Requests are spaced per host, and only 429, 5xx and transport failures are retried.
"""
from __future__ import annotations

import json
import logging
import math
import re
import time
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import requests

from ..config import USER_AGENT
from .normalize import FormulaLike, fractions, optimade_reduced, parse_loose, search_variants

logger = logging.getLogger(__name__)

Record = dict[str, Any]

DATA_DIR = Path(__file__).resolve().parent / "data"
#: Offline lists shipped with the package: name -> (file, key inside the JSON document or None, description).
OFFLINE_SETS: dict[str, tuple[str, str | None, str]] = {
    "mc3d": ("mc3d_reduced_formulas.json", None,
             "MC3D list of experimentally known stoichiometric inorganics (ICSD 2017.2, MPDS and COD derived)"),
    "uci": ("uci_supercon_formulas.json", "stoich",
            "UCI SuperCon list of superconductors with integer stoichiometry"),
}

ALEXANDRIA_URL = "https://alexandria.icams.rub.de/{db}/v1/structures"
ALEXANDRIA_FIELDS = ("chemical_formula_reduced", "nsites", "_alexandria_space_group", "_alexandria_hull_distance",
                     "_alexandria_formation_energy_per_atom")
ALEXANDRIA_PAGE_LIMIT = 500   # the server refuses more (HTTP 403)
ALEXANDRIA_MAX_PAGES = 400    # 200,000 rows; no strict chemical system comes near this
COD_URL = "https://www.crystallography.net/cod/result"
COD_MAX_ELEMENTS = 8          # the REST interface has parameters el1 .. el8
NEMAD_URL = "https://api.nemad.org/materials/search_{table}"
NEMAD_TABLES = ("magnetic", "magnetic_anisotropy", "thermoelectric", "superconductor")
PUBCHEM_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/fastformula/{formula}/cids/JSON"
OPENALEX_URL = "https://api.openalex.org/works"
OPENALEX_BUDGET_URL = "https://api.openalex.org/rate-limit"
OPENALEX_SEARCH_COST_USD = 0.001   # every search request, read from X-Ratelimit-Cost-Usd
OPENALEX_SAMPLE = 25               # results fetched and verified per search

#: Seconds between two requests to the same host.
MIN_INTERVAL = {"alexandria": 0.3, "cod": 0.7, "nemad": 0.25, "pubchem": 0.3, "openalex": 1.0}
#: (connect, read) timeouts in seconds. Observed worst cases: Alexandria 6.3 s, COD 9.0 s, others below 3 s.
TIMEOUT = {"alexandria": (10.0, 45.0), "cod": (10.0, 60.0), "nemad": (10.0, 20.0), "pubchem": (10.0, 30.0),
           "openalex": (10.0, 30.0)}
RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
MAX_RETRIES = 2
BACKOFF_SECONDS = 2.0
MAX_RETRY_AFTER_SECONDS = 30.0

_TRANSPORT_ERRORS = (
    requests.ConnectionError,   # includes ProxyError and SSLError
    requests.Timeout,
    requests.exceptions.ChunkedEncodingError,
    requests.exceptions.ContentDecodingError,
)
_ELEMENT = re.compile(r"[A-Z][a-z]?")
_TAG = re.compile(r"<[^>]+>")
_SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")

_sleep = time.sleep                      # one indirection so that tests run without waiting
_last_request: dict[str, float] = {}     # host -> monotonic time of the last request, for spacing
_shared_session: requests.Session | None = None


class SourceError(RuntimeError):
    """A source could not be queried or returned something unusable. Becomes an ``error`` record.

    ``transient`` marks failures of the service or the network (no response, 429, 5xx) as opposed to
    answers that are wrong for this particular request; callers use it to pause a source that is down.
    """

    def __init__(self, message: str, transient: bool = False) -> None:
        super().__init__(message)
        self.transient = transient


# ------------------------------------------------------------------------------------------- plumbing
def make_record(status: str, count: int = 0, detail: str = "", ids: Iterable[Any] = (), **extra: Any) -> Record:
    """Build a source record; ``extra`` holds the source-specific numbers."""
    if status not in ("hit", "miss", "error", "skipped"):
        raise ValueError(f"invalid status {status!r}")
    return {"status": status, "count": int(count), "detail": detail, "ids": [str(i) for i in ids], "extra": extra}


def get_session() -> requests.Session:
    """The process-wide session, created on first use, carrying the project's generic User-Agent."""
    global _shared_session
    if _shared_session is None:
        session = requests.Session()
        session.headers["User-Agent"] = USER_AGENT
        _shared_session = session
    return _shared_session


def _describe(exc: BaseException) -> str:
    """Short, single-line description of a failure for the ``detail`` field."""
    text = " ".join(str(exc).split())
    return f"{type(exc).__name__}: {text}"[:200] if text else type(exc).__name__


def _reason(exc: BaseException) -> str:
    return str(exc.args[0]) if isinstance(exc, SourceError) and exc.args else _describe(exc)


def _error(exc: BaseException, **extra: Any) -> Record:
    """Error record for a failure; ``extra["transient"]`` is set when the service itself was failing."""
    if getattr(exc, "transient", False):
        extra["transient"] = True
    return make_record("error", detail=_reason(exc), **extra)


def _http_error(host: str, response: requests.Response) -> SourceError:
    return SourceError(f"{host}: HTTP {response.status_code}", transient=response.status_code in RETRY_STATUS)


def _symbols(elements: Iterable[Any]) -> list[str]:
    """Sorted, de-duplicated element symbols; raises ``ValueError`` for anything that is not a symbol."""
    out = sorted({str(getattr(el, "symbol", el)).strip() for el in elements})
    bad = [s for s in out if not _ELEMENT.fullmatch(s)]
    if bad or not out:
        raise ValueError(f"not a list of element symbols: {sorted(bad) or list(out)}")
    return out


def _retry_after(response: requests.Response) -> float | None:
    """Seconds asked for by a ``Retry-After`` header, capped; None when absent, a date or not a positive number."""
    try:
        seconds = float(response.headers.get("Retry-After", ""))
    except (TypeError, ValueError):
        return None
    if not 0.0 < seconds < math.inf:   # also false for NaN
        return None
    return min(seconds, MAX_RETRY_AFTER_SECONDS)


def _get(session: requests.Session | None, source: str, url: str, params: dict[str, Any] | None = None) -> requests.Response:
    """Polite GET: per-host spacing, explicit timeouts, bounded retries.

    Retried: 429, 5xx and transport failures, ``MAX_RETRIES`` times with exponential back-off (a
    ``Retry-After`` header is honoured up to 30 s). Every response is returned for the caller to
    interpret, including a 429 or 5xx that survived the retries; ``SourceError`` is raised only when
    the last attempt got no response at all. Redirects are not followed, so that a request can never
    be passed on to a host the caller did not name.
    """
    session = session or get_session()
    host = urlsplit(url).netloc
    response: requests.Response | None = None
    failure = "no attempt made"
    for attempt in range(MAX_RETRIES + 1):
        last = _last_request.get(host)
        if last is not None:
            wait = MIN_INTERVAL[source] - (time.monotonic() - last)
            if wait > 0:
                _sleep(wait)
        delay = BACKOFF_SECONDS * 2 ** attempt
        try:
            response = session.get(url, params=params, timeout=TIMEOUT[source], allow_redirects=False)
        except _TRANSPORT_ERRORS as exc:
            response, failure = None, type(exc).__name__
        else:
            if response.status_code not in RETRY_STATUS:
                return response
            failure = f"HTTP {response.status_code}"
            delay = _retry_after(response) or delay
        finally:
            _last_request[host] = time.monotonic()
        if attempt < MAX_RETRIES:
            logger.debug("%s: %s, retrying in %.0f s", host, failure, delay)
            _sleep(delay)
    if response is not None:
        return response
    raise SourceError(f"{host}: {failure} after {MAX_RETRIES + 1} attempts", transient=True)


def _json(response: requests.Response, host: str) -> Any:
    try:
        return response.json()
    except ValueError as exc:
        raise SourceError(f"{host}: HTTP {response.status_code} with a body that is not JSON") from exc


# --------------------------------------------------------------------------------------- offline lists
@lru_cache(maxsize=None)
def offline_formulas(name: str) -> frozenset[str]:
    """The formulas of an offline list (``"mc3d"`` or ``"uci"``), in the ``optimade_reduced`` spelling."""
    if name not in OFFLINE_SETS:
        raise ValueError(f"unknown offline list {name!r}; choose from {sorted(OFFLINE_SETS)}")
    filename, key, _ = OFFLINE_SETS[name]
    with (DATA_DIR / filename).open(encoding="utf-8") as handle:
        document = json.load(handle)
    return frozenset(document[key] if key else document)


def offline_set(formula: FormulaLike, name: str) -> Record:
    """Is the reduced formula in the offline list ``name``? Zero network, about a microsecond.

    MC3D holds 36,890 formulas of ordered, stoichiometric, experimentally known inorganics (snapshot
    ICSD 2017.2): disordered compounds such as Li3YCl6 and anything reported later are absent, so a
    miss is weak evidence. The UCI list holds 2,084 integer-stoichiometry superconductors.
    """
    formulas = offline_formulas(name)
    key = optimade_reduced(formula)
    description = OFFLINE_SETS[name][2]
    if key in formulas:
        return make_record("hit", 1, f"{key} is in the {description}", [key], list_size=len(formulas))
    return make_record("miss", 0, f"{key} is not in the {description}", list_size=len(formulas))


# ------------------------------------------------------------------------------------------ Alexandria
def _alexandria_row(item: dict) -> dict:
    attributes = item.get("attributes") or {}
    return {
        "id": str(item["id"]),
        "formula": attributes["chemical_formula_reduced"],
        "spg": attributes.get("_alexandria_space_group"),
        "e_hull": attributes.get("_alexandria_hull_distance"),
        "e_form": attributes.get("_alexandria_formation_energy_per_atom"),
        "nsites": attributes.get("nsites"),
    }


def alexandria_system(elements: Iterable[Any], *, db: str = "pbe", session: requests.Session | None = None) -> Record:
    """Every Alexandria entry whose elements are exactly ``elements`` (5.78 million PBE entries in total).

    One filter per chemical system (``elements HAS ALL ... AND nelements=N``), paged with the server's
    maximum of 500 rows until ``links.next`` is empty. The server cannot OR formula filters, so one
    request per system, cached by the caller, is the cheapest way to check many compositions.
    ``extra["rows"]`` holds ``{"id", "formula", "spg", "e_hull", "e_form", "nsites"}`` per entry with
    energies in eV/atom; the formula is the alphabetical reduced one. A listing that is shorter than
    the server's own count is an error, not a short answer.
    """
    chemsys = "?"
    try:
        symbols = _symbols(elements)
        chemsys = "-".join(symbols)
        base = ALEXANDRIA_URL.format(db=db)
        host = urlsplit(base).netloc
        url: str | None = base
        params: dict[str, Any] | None = {
            "filter": "elements HAS ALL " + ",".join(f'"{s}"' for s in symbols) + f" AND nelements={len(symbols)}",
            "page_limit": ALEXANDRIA_PAGE_LIMIT,
            "response_fields": ",".join(ALEXANDRIA_FIELDS),
        }
        rows: list[dict] = []
        expected: int | None = None
        pages = 0
        while url:
            if pages >= ALEXANDRIA_MAX_PAGES:
                raise SourceError(f"{host}: listing of {chemsys} did not end after {pages} pages")
            response = _get(session, "alexandria", url, params)
            if response.status_code != 200:
                raise _http_error(host, response)
            body = _json(response, host)
            pages += 1
            rows.extend(_alexandria_row(item) for item in body["data"])
            meta = body.get("meta") or {}
            if meta.get("data_returned") is not None:
                expected = int(meta["data_returned"])
            nxt = (body.get("links") or {}).get("next")
            if isinstance(nxt, dict):   # OPTIMADE allows a link object; Alexandria sends a plain URL
                nxt = nxt.get("href")
            if nxt and urlsplit(nxt).netloc != host:
                raise SourceError(f"{host}: next page points to another host")
            if not nxt and meta.get("more_data_available"):
                raise SourceError(f"{host}: more data announced for {chemsys} but no next page given")
            url, params = nxt or None, None
        if expected is not None and len(rows) != expected:
            raise SourceError(f"{host}: incomplete listing of {chemsys}: {len(rows)} of {expected} rows")
    except Exception as exc:  # noqa: BLE001 - one bad response must never stop a run
        logger.warning("Alexandria query failed for %s: %s", chemsys, _describe(exc))
        return _error(exc, db=db)
    n_formulas = len({row["formula"] for row in rows})
    return make_record("hit" if rows else "miss", len(rows),
                       f"{len(rows)} Alexandria {db.upper()} entries ({n_formulas} compositions) in {chemsys}",
                       chemsys=chemsys, db=db, pages=pages, rows=rows)


def alexandria_match(formula: FormulaLike, system: Record) -> Record:
    """The Alexandria entries of one composition, picked from an :func:`alexandria_system` record.

    On a hit ``ids`` lists the entries by rising hull distance and ``extra`` carries
    ``alexandria_hull_distance`` (the lowest PBE distance to Alexandria's own hull, eV/atom; also
    stored as ``min_hull_distance``). That number is independent DFT evidence about the composition,
    not a truth label: the known compound LaFeAsO sits 0.126 eV/atom above the PBE hull.
    """
    if system["status"] in ("error", "skipped"):
        return make_record(system["status"], detail=system["detail"], **{k: v for k, v in system["extra"].items() if k != "rows"})
    key = optimade_reduced(formula)
    rows = system["extra"].get("rows") or []
    db = system["extra"].get("db", "pbe")
    matches = sorted((row for row in rows if row["formula"] == key),
                     key=lambda row: (row["e_hull"] is None, row["e_hull"] if row["e_hull"] is not None else 0.0, row["id"]))
    if not matches:
        return make_record("miss", 0, f"{key} is not among the {len(rows)} Alexandria {db.upper()} entries of its system",
                           db=db, n_system=len(rows))
    distances = [row["e_hull"] for row in matches if row["e_hull"] is not None]
    lowest = min(distances) if distances else None
    best = matches[0]
    where = "unknown hull distance" if lowest is None else f"lowest hull distance {lowest:.4f} eV/atom, space group {best['spg']}"
    return make_record("hit", len(matches), f"{len(matches)} Alexandria {db.upper()} entries of {key}; {where}",
                       [row["id"] for row in matches[:20]], db=db, n_system=len(rows),
                       alexandria_hull_distance=lowest, min_hull_distance=lowest, entries=matches[:10])


# ------------------------------------------------------------------------------------------------- COD
def _cod_row(item: dict) -> dict:
    return {
        "id": str(item["file"]),
        "formula": str(item.get("formula") or "").strip().strip("-").strip(),
        "sg": item.get("sg"),
        "year": item.get("year"),
        "doi": item.get("doi"),
    }


def cod_system(elements: Iterable[Any], *, session: requests.Session | None = None) -> Record:
    """Every COD entry with exactly these elements (535 thousand experimental structures in total).

    The exact-formula search of COD under-reports: entries are stored unreduced or with refined
    occupancies (``As2 Fe2 La2 O2``, ``Cu0.98 In0.98 Se2``). The strict element-set query
    (``el1..elN`` with ``strictmin = strictmax = N``) returns them all in one response, and
    :func:`cod_match` then compares atomic fractions. ``extra["rows"]`` holds
    ``{"id", "formula", "sg", "year", "doi"}``.
    """
    chemsys = "?"
    try:
        symbols = _symbols(elements)
        chemsys = "-".join(symbols)
        if len(symbols) > COD_MAX_ELEMENTS:
            return make_record("skipped", detail=f"COD cannot be searched for more than {COD_MAX_ELEMENTS} elements",
                               chemsys=chemsys)
        params: dict[str, Any] = {"format": "json", "strictmin": len(symbols), "strictmax": len(symbols)}
        params.update({f"el{i}": symbol for i, symbol in enumerate(symbols, start=1)})
        response = _get(session, "cod", COD_URL, params)
        host = urlsplit(COD_URL).netloc
        if response.status_code != 200:
            raise _http_error(host, response)
        body = _json(response, host)
        if not isinstance(body, list):
            raise SourceError(f"{host}: expected a list of entries, got {type(body).__name__}")
        rows = [_cod_row(item) for item in body]
    except Exception as exc:  # noqa: BLE001 - one bad response must never stop a run
        logger.warning("COD query failed for %s: %s", chemsys, _describe(exc))
        return _error(exc)
    return make_record("hit" if rows else "miss", len(rows), f"{len(rows)} COD entries in {chemsys}",
                       chemsys=chemsys, rows=rows)


def cod_match(formula: FormulaLike, system: Record, tol: float = 0.02) -> Record:
    """The COD entries of one composition, picked from a :func:`cod_system` record by atomic fractions.

    An entry matches when its elements are the same and no atomic fraction differs by ``tol`` or more.
    A miss is weak evidence: COD is mostly organic and metal-organic (Li3YCl6 has 150 papers and no
    COD entry).
    """
    if system["status"] in ("error", "skipped"):
        return make_record(system["status"], detail=system["detail"])
    rows = system["extra"].get("rows") or []
    target = fractions(formula)
    hits, unparsed = [], 0
    for row in rows:
        comp = parse_loose(row["formula"])
        if comp is None:
            unparsed += 1
            continue
        other = fractions(comp)
        if set(other) == set(target) and max(abs(target[el] - other[el]) for el in target) < tol:
            hits.append(row)
    key = optimade_reduced(formula)
    if not hits:
        return make_record("miss", 0, f"none of the {len(rows)} COD entries of the system has the composition {key}",
                           n_system=len(rows), n_unparsed=unparsed)
    dois = sorted({row["doi"] for row in hits if row.get("doi")})
    return make_record("hit", len(hits), f"{len(hits)} of {len(rows)} COD entries of the system have the composition {key}",
                       [row["id"] for row in hits[:20]], n_system=len(rows), n_unparsed=unparsed, entries=hits[:10],
                       dois=dois[:10])


# ----------------------------------------------------------------------------------------------- NEMAD
def nemad(formula: FormulaLike, tol: float = 0.02, near_tol: float = 0.05, *,
          session: requests.Session | None = None) -> Record:
    """Literature-mined NEMAD tables (magnetic, magnetic anisotropy, thermoelectric, superconductor).

    The ``*_formula`` endpoints match the name string as written in the source paper (``MgB2`` 632
    rows, ``B2Mg`` none), so the element-set endpoints are used instead and the names are compared
    locally as atomic fractions. No key is needed for these endpoints.

    NEMAD's terms of use forbid redistribution. The record therefore carries only counts and DOIs:
    ``count`` matching rows, ``extra["n_experimental"]`` of them flagged experimental by NEMAD,
    ``extra["n_near"]`` rows of the same elements within ``near_tol`` (doped or off-stoichiometric
    relatives), per-table counts, and up to ten DOIs in ``ids``. Names and property values are dropped here.

    The status is ``error`` when a table could not be read and no other table matched: an unread
    table cannot support a miss.
    """
    try:
        target = fractions(formula)
        elements = ",".join(sorted(target))
        key = optimade_reduced(formula)
    except Exception as exc:  # noqa: BLE001
        return _error(exc)
    tables: dict[str, dict[str, Any]] = {}
    dois: set[str] = set()
    transient = False
    host = urlsplit(NEMAD_URL).netloc
    for table in NEMAD_TABLES:
        try:
            response = _get(session, "nemad", NEMAD_URL.format(table=table), {"elements": elements, "limit": -1})
            if response.status_code != 200:
                raise _http_error(host, response)
            rows = _json(response, host)
            if not isinstance(rows, list):
                raise SourceError(f"{host}: expected a list of rows, got {type(rows).__name__}")
            n_match = n_experimental = n_near = 0
            for row in rows:
                comp = parse_loose(row.get("Material_Name")) if isinstance(row, dict) else None
                other = fractions(comp) if comp is not None else {}
                if set(other) != set(target):
                    continue
                distance = max(abs(target[el] - other[el]) for el in target)
                if distance < tol:
                    n_match += 1
                    n_experimental += bool(row.get("Experimental"))
                    if row.get("DOI"):
                        dois.add(str(row["DOI"]))
                elif distance <= near_tol + 1e-6:
                    n_near += 1
            tables[table] = {"n_system": len(rows), "n_match": n_match, "n_experimental": n_experimental, "n_near": n_near}
        except Exception as exc:  # noqa: BLE001 - one bad table must not hide the others
            logger.warning("NEMAD table %s failed: %s", table, _describe(exc))
            tables[table] = {"error": _reason(exc)}
            transient = transient or bool(getattr(exc, "transient", False))
    read = [t for t in tables.values() if "error" not in t]
    failed = sorted(name for name, t in tables.items() if "error" in t)
    count = sum(t["n_match"] for t in read)
    extra = {
        "n_experimental": sum(t["n_experimental"] for t in read),
        "n_near": sum(t["n_near"] for t in read),
        "n_system": sum(t["n_system"] for t in read),
        "tables": tables,
    }
    if count:
        where = ", ".join(name for name, t in tables.items() if t.get("n_match"))
        return make_record("hit", count, f"{count} NEMAD rows have the composition {key} ({extra['n_experimental']} flagged "
                           f"experimental) in: {where}", sorted(dois)[:10], **extra)
    if failed:
        if transient:
            extra["transient"] = True
        return make_record("error", 0, f"NEMAD tables not read: {', '.join(failed)} ({tables[failed[0]]['error']})", **extra)
    return make_record("miss", 0, f"none of the {extra['n_system']} NEMAD rows of the element set has the composition {key}",
                       **extra)


# --------------------------------------------------------------------------------------------- PubChem
def pubchem(formula: FormulaLike, *, session: requests.Session | None = None) -> Record:
    """PubChem compounds with exactly this formula (element order does not matter there).

    A miss is signalled by HTTP 404 with fault code ``PUGREST.NotFound``; any other non-200 answer is
    an error. Coverage of inorganic solids is partial (5 of 8 known test compounds), and charged
    species with the same formula are included, so a hit is weak positive evidence only.
    """
    try:
        key = optimade_reduced(formula)
        if "." in key:   # PubChem registers integer molecular formulas; a refined occupancy cannot be asked
            return make_record("skipped", detail=f"PubChem cannot be searched for the non-integer formula {key}",
                               reason="non_integer_formula")
        url = PUBCHEM_URL.format(formula=key)
        host = urlsplit(url).netloc
        response = _get(session, "pubchem", url)
        if response.status_code == 404:
            fault = (_json(response, host).get("Fault") or {})
            if fault.get("Code") == "PUGREST.NotFound":
                return make_record("miss", 0, f"PubChem has no compound with the formula {key}")
            raise SourceError(f"{host}: HTTP 404 {fault.get('Code', 'without a PUG fault code')}")
        if response.status_code != 200:
            raise _http_error(host, response)
        cids = (_json(response, host).get("IdentifierList") or {}).get("CID")
        if not isinstance(cids, list):
            raise SourceError(f"{host}: answer without a compound list")
    except Exception as exc:  # noqa: BLE001 - one bad response must never stop a run
        logger.warning("PubChem query failed: %s", _describe(exc))
        return _error(exc)
    if not cids:
        return make_record("miss", 0, f"PubChem has no compound with the formula {key}")
    return make_record("hit", len(cids), f"{len(cids)} PubChem compounds with the formula {key}", cids[:10])


# -------------------------------------------------------------------------------------------- OpenAlex
def _formula_regex(variant: str) -> re.Pattern[str]:
    """Case-sensitive pattern for one spelling of a formula in running text.

    Tolerates spaces around subscripts (``Li 3 YCl 6``) and rejects a longer formula that merely
    starts with it (``Li3YCl5Br``, ``Li 3 YCl 5 Br``, ``MgB2C2``): the negative look-ahead refuses a
    following letter or digit, or another element symbol that is itself followed by a subscript, a
    space, punctuation or the end of the text.
    """
    tokens = re.findall(r"[A-Z][a-z]?|\d+(?:\.\d+)?", variant)
    body = r"\s*".join(re.escape(token) for token in tokens)
    continuation = r"(?:[A-Za-z0-9]|\s*[A-Z][a-z]?(?![a-z])(?:\s*\d|\s|$|[-:,.;)]))"
    return re.compile(r"(?<![A-Za-z0-9])" + body + r"(?!" + continuation + r")")


def _abstract_text(inverted_index: dict[str, list[int]] | None) -> str:
    """Rebuild an abstract from OpenAlex's word -> positions index."""
    if not inverted_index:
        return ""
    placed = sorted((position, word) for word, positions in inverted_index.items() for position in positions)
    return " ".join(word for _, word in placed)


def _plain_text(text: str) -> str:
    """Drop markup (``Li<sub>3</sub>YCl<sub>6</sub>``) and turn unicode subscripts into digits."""
    return _TAG.sub("", text).translate(_SUBSCRIPTS)


def _usd(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def openalex_budget(*, session: requests.Session | None = None) -> float | None:
    """Remaining OpenAlex budget of the day in USD, or None when it cannot be read. The call is free."""
    try:
        response = _get(session, "openalex", OPENALEX_BUDGET_URL)
        if response.status_code != 200:
            return None
        body = _json(response, urlsplit(OPENALEX_BUDGET_URL).netloc)
        return _usd((body.get("rate_limit") or {}).get("daily_remaining_usd"))
    except Exception as exc:  # noqa: BLE001 - the budget is advisory; the search itself reports it again
        logger.debug("OpenAlex budget could not be read: %s", _describe(exc))
        return None


def openalex_verified(formula: FormulaLike, *, budget_floor: float = 0.05, remaining_usd: float | None = None,
                      sample: int = OPENALEX_SAMPLE, session: requests.Session | None = None) -> Record:
    """Is the formula mentioned in a title or abstract indexed by OpenAlex (about 300 million works)?

    One metered request (0.001 USD of a 1 USD daily allowance): all spellings from
    :func:`~umgen.novelty.normalize.search_variants` OR-ed with ``|``, datasets excluded because the
    Materials Project's own records are indexed as works ("Materials Data on InCuSe2 by Materials
    Project"). The search is case-insensitive and tokenised, which produces two kinds of false match:
    word collisions (``CoIn`` finds 150 thousand papers about coins) and prefixes of longer formulas
    (``Li3YCl5`` finds ``Li 3 YCl 5 Br``). The returned sample (title and rebuilt abstract of the best
    ``sample`` matches) is therefore checked with a case-sensitive pattern.

    Status: ``hit`` when at least one sampled work passes that check; ``miss`` when the search finds
    nothing; ``error`` with ``extra["unverified"] = True`` when there are matches but none could be
    verified (the literature may or may not mention the compound; ``extra["all_inspected"]`` tells
    whether every match was looked at or only the best ``sample``); ``skipped`` without a request when
    the remaining budget is below ``budget_floor``. ``remaining_usd`` is the budget known from the
    previous answer; when None it is read first from the free ``/rate-limit`` endpoint. Every answer
    reports ``extra["remaining_usd"]`` from the ``X-Ratelimit-Remaining-Usd`` header.
    """
    try:
        variants = search_variants(formula)
        if not variants:
            return make_record("skipped", detail="no spelling of the formula can be searched as text",
                               reason="not_searchable")
        if remaining_usd is None:
            remaining_usd = openalex_budget(session=session)
        if remaining_usd is not None and remaining_usd < budget_floor:
            return make_record("skipped", detail=f"OpenAlex budget {remaining_usd:.3f} USD is below the floor of "
                               f"{budget_floor:.3f} USD", remaining_usd=remaining_usd, reason="budget")
        query = "title_and_abstract.search:" + "|".join(variants) + ",type:!dataset"
        host = urlsplit(OPENALEX_URL).netloc
        response = _get(session, "openalex", OPENALEX_URL, {
            "filter": query, "per-page": int(sample),
            "select": "id,doi,title,publication_year,type,abstract_inverted_index"})
        remaining = _usd(response.headers.get("X-Ratelimit-Remaining-Usd"))
        if remaining is None:
            remaining = remaining_usd
        if response.status_code == 429 and remaining is not None and remaining < OPENALEX_SEARCH_COST_USD:
            return make_record("skipped", detail="OpenAlex budget of the day is used up", remaining_usd=remaining,
                               reason="budget")
        if response.status_code != 200:
            raise _http_error(host, response)
        body = _json(response, host)
        n_raw = int(body["meta"]["count"])
        results = body["results"]
        patterns = [_formula_regex(variant) for variant in variants]
        verified = []
        for work in results:
            text = _plain_text((work.get("title") or "") + " \n " + _abstract_text(work.get("abstract_inverted_index")))
            if any(pattern.search(text) for pattern in patterns):
                verified.append({"id": work.get("id"), "doi": work.get("doi"), "year": work.get("publication_year"),
                                 "type": work.get("type"), "title": _plain_text(work.get("title") or "")[:120]})
    except Exception as exc:  # noqa: BLE001 - one bad response must never stop a run
        logger.warning("OpenAlex query failed: %s", _describe(exc))
        return _error(exc, remaining_usd=remaining_usd)
    extra = {"query": query, "n_raw": n_raw, "n_sample": len(results), "n_verified": len(verified),
             "all_inspected": n_raw <= len(results), "remaining_usd": remaining,
             "cost_usd": _usd(response.headers.get("X-Ratelimit-Cost-Usd"))}
    if verified:
        return make_record("hit", n_raw, f"{n_raw} works match in title or abstract; {len(verified)} of the "
                           f"{len(results)} best matches verified", [w["doi"] or w["id"] for w in verified[:5] if w["doi"] or w["id"]],
                           verified=verified[:5], **extra)
    if n_raw == 0:
        return make_record("miss", 0, f"no title or abstract matches {' | '.join(variants)}", **extra)
    return make_record("error", n_raw, f"unverified: {n_raw} raw matches, {len(results)} inspected, none contains the "
                       "formula as a standalone token (word collision or a longer formula)", unverified=True, **extra)
