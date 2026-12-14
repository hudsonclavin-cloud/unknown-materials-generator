"""Thin Materials Project REST client built on ``requests`` only.

The official ``mp-api`` package is deliberately not used: it pulls about 70 packages, insists on an
exactly 32-character key and sends bulk reads to a cloud bucket instead of the REST API.

Rules encoded here, each one a trap that was hit and verified against API 0.88.3 (database 2026.09.28):

* Filters always travel through ``params=``. A literal ``+`` in a hand-built URL is decoded as a
  space by the server, so ``thermo_types=GGA_GGA+U`` silently matches nothing.
* ``/materials/...`` paths need the trailing slash. Without it the server answers 307 to a plain
  ``http://`` URL. Redirects are therefore never followed: the key must not travel over plain HTTP.
* ``_limit`` is always explicit. The default of 100 silently truncates, also for id lists.
* The request line must stay below about 8 kB: at most 500 ids or a 9-element chemical system.
* HTTP 400 means a wrong parameter name (a programming error) and is never retried. Only 429, 5xx
  and transport errors are retried, with exponential back-off.
* Paged results are checked against ``meta.total_doc``; a short result raises instead of returning
  a truncated list.
"""
from __future__ import annotations

import itertools
import logging
import os
import time
from collections.abc import Iterable, Mapping
from typing import Any

import requests

from ..config import USER_AGENT
from .ids import to_alpha

logger = logging.getLogger(__name__)

BASE_URL = "https://api.materialsproject.org"
#: Placeholder sent when ``MP_API_KEY`` is unset; an egress proxy may substitute the real key.
DUMMY_KEY = "dummy00000000000000000000000000000"
MAX_PAGE_SIZE = 1000
MAX_IDS_PER_REQUEST = 500
MAX_CHEMSYS_ELEMENTS = 9  # 511 sub-systems; 10 elements give a 15 kB URL and HTTP 414
RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
MAX_BACKOFF_SECONDS = 60.0

#: Light thermo fields: everything a convex hull and a known-answer check need.
THERMO_FIELDS = (
    "material_id", "thermo_type", "energy_type", "formula_pretty", "chemsys", "nelements", "nsites",
    "composition", "energy_per_atom", "uncorrected_energy_per_atom", "formation_energy_per_atom",
    "energy_above_hull", "is_stable",
)

_TRANSPORT_ERRORS = (
    requests.ConnectionError,
    requests.Timeout,
    requests.exceptions.ChunkedEncodingError,
    requests.exceptions.ContentDecodingError,
)


class MPError(RuntimeError):
    """A Materials Project request failed for good (not retryable, or retries exhausted)."""


def _encode(value: Any) -> Any:
    """Turn a Python filter value into the spelling the API expects."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (set, frozenset)):
        return ",".join(str(v) for v in sorted(value))
    if isinstance(value, (list, tuple)):
        return ",".join(str(v) for v in value)
    return value


def _clean_params(params: Mapping[str, Any] | None) -> dict[str, Any]:
    return {k: _encode(v) for k, v in (params or {}).items() if v is not None}


def subsystems(elements: Iterable[str]) -> list[str]:
    """All sub-systems of a chemical system, e.g. Li, O, Li-O for ``["O", "Li"]`` (elements sorted)."""
    els = sorted({str(e) for e in elements})
    return ["-".join(c) for n in range(1, len(els) + 1) for c in itertools.combinations(els, n)]


class MPClient:
    """Polite, retrying access to the Materials Project REST API.

    Args:
        api_key: key to send; defaults to ``$MP_API_KEY`` and then to a dummy that a proxy may replace.
            The key is sent only as a per-request header to this host and is never logged.
        sleep: seconds to pause after every successful request (the limit is 25 requests/s, 1000/min).
        timeout: seconds per request.
        max_retries: retries after the first attempt, for 429/5xx and transport errors only.
        session: optional shared ``requests.Session``; the client never stores the key on it.
    """

    def __init__(self, api_key: str | None = None, sleep: float = 0.15, timeout: float = 120,
                 max_retries: int = 5, *, session: requests.Session | None = None) -> None:
        self._headers = {
            "X-API-KEY": api_key or os.environ.get("MP_API_KEY") or DUMMY_KEY,
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        }
        self._owns_session = session is None
        self._session = session if session is not None else requests.Session()
        self.sleep = float(sleep)
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.n_requests = 0
        self.n_retries = 0

    def __repr__(self) -> str:  # the key must never appear in logs or tracebacks
        return f"MPClient(base={BASE_URL!r}, requests={self.n_requests}, retries={self.n_retries})"

    def __enter__(self) -> "MPClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the HTTP session if this client created it."""
        if self._owns_session:
            self._session.close()

    # ------------------------------------------------------------------ transport
    def _request(self, method: str, path: str, params: Mapping[str, Any] | None = None,
                 json_body: Any = None) -> dict[str, Any]:
        """One API call with bounded retries; returns the decoded JSON object."""
        url = BASE_URL + path
        query = _clean_params(params)
        last_error = "no attempt made"
        for attempt in range(self.max_retries + 1):
            wait = min(MAX_BACKOFF_SECONDS, 2.0 ** attempt)
            try:
                self.n_requests += 1
                response = self._session.request(method, url, params=query, json=json_body,
                                                 headers=self._headers, timeout=self.timeout,
                                                 allow_redirects=False)
            except _TRANSPORT_ERRORS as exc:
                last_error = f"{type(exc).__name__}: {self._scrub(str(exc))[:200]}"
            except requests.RequestException as exc:  # malformed request: retrying cannot help
                raise MPError(f"{method} {path}: {type(exc).__name__}: {self._scrub(str(exc))[:200]}") from None
            else:
                status = response.status_code
                if status == 200:
                    try:
                        body = response.json()
                    except ValueError:
                        last_error = "HTTP 200 with a body that is not valid JSON (cut-off transfer?)"
                    else:
                        if not isinstance(body, dict):
                            raise MPError(f"{method} {path}: expected a JSON object, got {type(body).__name__}")
                        time.sleep(self.sleep)
                        return body
                elif status in RETRY_STATUS:
                    last_error = f"HTTP {status}"
                    wait = self._retry_after(response, wait)
                elif 300 <= status < 400:
                    raise MPError(f"{method} {path}: unexpected redirect (HTTP {status}); the endpoint "
                                  "path is wrong or misses its trailing slash")
                else:
                    raise MPError(f"{method} {path}: HTTP {status}: {self._scrub(response.text)[:300]}")
            if attempt < self.max_retries:
                self.n_retries += 1
                logger.warning("MP request %s %s failed (%s); retry %d/%d in %.0f s",
                               method, path, last_error, attempt + 1, self.max_retries, wait)
                time.sleep(wait)
        raise MPError(f"{method} {path}: giving up after {self.max_retries + 1} attempts: {last_error}")

    def _scrub(self, text: str) -> str:
        """``text`` with the API key removed, should a server or library ever echo it back."""
        return text.replace(self._headers["X-API-KEY"], "<api key>")

    @staticmethod
    def _retry_after(response: requests.Response, default: float) -> float:
        """Server-requested pause (``Retry-After`` in seconds), bounded; ``default`` when absent."""
        try:
            asked = float(response.headers.get("Retry-After", ""))
        except ValueError:
            return default
        return min(MAX_BACKOFF_SECONDS, max(asked, 0.0)) or default

    # ------------------------------------------------------------------ paging
    def get_page(self, path: str, params: Mapping[str, Any] | None, skip: int, limit: int) -> tuple[list[dict], int | None]:
        """One page of a query: ``(documents, meta.total_doc)``; the total is None if the server omits it."""
        if not 1 <= limit <= MAX_PAGE_SIZE:
            raise ValueError(f"limit must be within 1..{MAX_PAGE_SIZE}, got {limit}")
        if not path.endswith("/"):
            path += "/"
        body = self._request("GET", path, {**(params or {}), "_skip": int(skip), "_limit": int(limit)})
        data = body.get("data")
        if not isinstance(data, list):
            raise MPError(f"GET {path}: response has no 'data' list")
        total = (body.get("meta") or {}).get("total_doc")
        return data, (int(total) if total is not None else None)

    def get_all(self, path: str, params: Mapping[str, Any] | None, page_size: int = 1000) -> list[dict]:
        """Every document matching a query, fetched page by page with ``_skip``/``_limit``.

        The server's default order is stable, so paging returns each document exactly once
        (verified on the full collection). Raises MPError if the result is shorter or longer than
        the total the server reported, or if that total changes while paging.
        """
        out: list[dict] = []
        total: int | None = None
        skip = 0
        while True:
            data, page_total = self.get_page(path, params, skip, page_size)
            if total is None:
                total = page_total
            elif page_total != total:
                raise MPError(f"GET {path}: total_doc changed from {total} to {page_total} while paging")
            out.extend(data)
            skip += page_size
            if not data or len(data) < page_size or (total is not None and skip >= total):
                break
        if total is not None and len(out) != total:
            raise MPError(f"GET {path}: received {len(out)} documents but the server reported {total}")
        return out

    # ------------------------------------------------------------------ endpoints
    def heartbeat(self) -> dict[str, Any]:
        """Server status: ``db_version`` (database release), ``version`` (API), ``pymatgen``, ``time``."""
        return self._request("GET", "/heartbeat")  # the one path that must NOT end with a slash

    def summary(self, fields: Iterable[str] | str, **filters: Any) -> list[dict]:
        """Query ``/materials/summary/``.

        Filters are the API's own parameter names, for example ``formula="NaCl,KCl"``,
        ``chemsys="Li-Fe-O"`` (exact match), ``elements="Li,O"`` (contains), ``nsites_max=50``,
        ``energy_above_hull_max=0.05``, ``theoretical=False``. Deprecated materials are hidden by
        default. Summary energies are in the GGA/r2SCAN mixing scheme: never build a hull from them.
        """
        field_list = fields if isinstance(fields, str) else ",".join(fields)
        return self.get_all("/materials/summary/", {**filters, "_fields": field_list})

    def structures(self, material_ids: Iterable[str], batch: int = 400) -> dict[str, dict]:
        """Structures for many materials: requested id -> pymatgen ``Structure`` dict.

        Ids the database does not know (or that are deprecated) are simply absent from the result.
        Keys are spelled as the caller spelled them, whichever id form was used.
        """
        if not 1 <= batch <= MAX_IDS_PER_REQUEST:
            raise ValueError(f"batch must be within 1..{MAX_IDS_PER_REQUEST}, got {batch}")
        ids = list(dict.fromkeys(str(m) for m in material_ids))
        out: dict[str, dict] = {}
        for start in range(0, len(ids), batch):
            chunk = ids[start:start + batch]
            spelled: dict[str, list[str]] = {}  # AlphaID -> every spelling of it in this chunk
            for mid in chunk:
                try:
                    spelled.setdefault(to_alpha(mid), []).append(mid)
                except ValueError:
                    spelled.setdefault(mid, []).append(mid)
            docs = self.get_all("/materials/summary/", {"material_ids": ",".join(chunk),
                                                        "_fields": "material_id,structure"},
                                page_size=len(chunk))
            for doc in docs:
                structure = doc.get("structure")
                if structure is not None:
                    for mid in spelled.get(doc["material_id"], [doc["material_id"]]):
                        out[mid] = structure
        if len(out) < len(ids):
            logger.info("MP returned structures for %d of %d requested ids", len(out), len(ids))
        return out

    def thermo_chemsys(self, elements: Iterable[str], thermo_type: str = "GGA_GGA+U",
                       fields: Iterable[str] | str = THERMO_FIELDS) -> list[dict]:
        """Thermo documents of a chemical system and all its sub-systems, in one request per 1000 documents.

        Only ``GGA_GGA+U`` (and ``r2SCAN``) documents share one energy scale across chemical systems
        and can be used to build a convex hull; ``GGA_GGA+U_R2SCAN`` cannot.
        """
        els = sorted({str(e) for e in elements})
        if not els:
            raise ValueError("thermo_chemsys needs at least one element")
        if len(els) > MAX_CHEMSYS_ELEMENTS:
            raise ValueError(f"at most {MAX_CHEMSYS_ELEMENTS} elements fit into one request, got {len(els)}")
        field_list = fields if isinstance(fields, str) else ",".join(fields)
        return self.get_all("/materials/thermo/", {"chemsys": ",".join(subsystems(els)),
                                                   "thermo_types": thermo_type, "_fields": field_list})

    def find_structure(self, structure: Any, limit: int = 5, ltol: float = 0.2, stol: float = 0.3,
                       angle_tol: float = 5.0) -> list[dict]:
        """Server-side structure match: materials whose structure matches ``structure``.

        Returns dicts with ``material_id``, ``normalized_rms_displacement`` and
        ``max_distance_paired_sites`` (empty list: no match). The endpoint only compares against
        materials of the same reduced formula and is volume-scale invariant. It silently finds
        nothing unless the sites are in electronegativity order, so the structure is stripped to
        plain elements and sorted here. Treat it as a second opinion next to a local StructureMatcher.
        """
        from pymatgen.core import Structure  # local import: keeps the client importable without pymatgen loaded

        plain = structure.copy()
        plain.remove_oxidation_states()
        plain = Structure(plain.lattice, plain.species_and_occu, plain.frac_coords).get_sorted_structure()
        body = self._request("POST", "/materials/core/find_structure/",
                             {"_limit": int(limit), "ltol": ltol, "stol": stol, "angle_tol": angle_tol},
                             json_body=plain.as_dict())
        data = body.get("data")
        if not isinstance(data, list):
            raise MPError("POST /materials/core/find_structure/: response has no 'data' list")
        return data
