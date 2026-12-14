"""Tests for umgen.mp: id conversion, the REST client and the local index.

Offline tests use a fake HTTP session and the fixture index under tests/data/mp (2,654 real summary
rows and 2,603 real GGA_GGA+U thermo rows of 78 chemical systems, see the README there).
``slow`` tests read the full index from the cache directory; ``live`` tests talk to the API.
"""
from __future__ import annotations

import gzip
import itertools
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
import requests

from umgen.config import USER_AGENT, default_cache_dir
from umgen.mp import MPClient, MPError, MPIndex, MPIndexError, to_alpha, to_legacy
from umgen.mp import client as client_module
from umgen.mp import index as index_module
from umgen.mp.client import DUMMY_KEY, subsystems
from umgen.mp.ids import LAST_LEGACY_NUMBER
from umgen.mp.index import SUMMARY_FILE, SUMMARY_ROW_KEYS, THERMO_FILE, THERMO_ROW_KEYS

REPO = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data"
MP_DATA = DATA / "mp"
DB_VERSION = "2026.09.28"
N_SUMMARY, N_THERMO = 2654, 2603


# =====================================================================================  helpers
def read_jsonl(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


@pytest.fixture(scope="module")
def index() -> MPIndex:
    return MPIndex.load(DATA)


@pytest.fixture(scope="module")
def raw_summary() -> list[dict]:
    return read_jsonl(MP_DATA / SUMMARY_FILE)


@pytest.fixture(scope="module")
def raw_thermo() -> list[dict]:
    return read_jsonl(MP_DATA / THERMO_FILE)


def real_cache_dir() -> Path | None:
    for candidate in (default_cache_dir(), REPO / ".umgen_cache"):
        if (candidate / "mp" / SUMMARY_FILE).is_file() and (candidate / "mp" / THERMO_FILE).is_file():
            return candidate
    return None


@pytest.fixture(scope="module")
def real_index() -> MPIndex:
    cache = real_cache_dir()
    if cache is None:
        pytest.skip("full Materials Project index not in the cache directory (run `umgen index`)")
    return MPIndex.load(cache)


class FakeResponse:
    def __init__(self, status: int = 200, body=None, headers: dict | None = None, text: str = "") -> None:
        self.status_code = status
        self._body = body
        self.headers = headers or {}
        self.text = text or json.dumps(body)[:300]

    def json(self):
        if self._body is None:
            raise ValueError("no JSON")
        return self._body


class FakeSession:
    """Stands in for requests.Session: records every call and answers from a handler."""

    def __init__(self, handler) -> None:
        self.handler = handler
        self.calls: list[dict] = []
        self.headers: dict = {}
        self.closed = False

    def request(self, method, url, params=None, json=None, headers=None, timeout=None, allow_redirects=True):
        call = {"method": method, "url": url, "params": dict(params or {}), "json": json,
                "headers": dict(headers or {}), "timeout": timeout, "allow_redirects": allow_redirects}
        self.calls.append(call)
        out = self.handler(call)
        if isinstance(out, Exception):
            raise out
        return out

    def close(self) -> None:
        self.closed = True


def paged_handler(docs: list[dict], total: int | None = None):
    """Handler that serves ``docs`` with _skip/_limit like the API does."""
    def handler(call):
        skip, limit = call["params"]["_skip"], call["params"]["_limit"]
        return FakeResponse(body={"data": docs[skip:skip + limit],
                                  "meta": {"total_doc": len(docs) if total is None else total}})
    return handler


@pytest.fixture
def no_sleep(monkeypatch) -> list[float]:
    slept: list[float] = []
    monkeypatch.setattr(client_module.time, "sleep", slept.append)
    return slept


def make_client(handler, **kwargs) -> tuple[MPClient, FakeSession]:
    session = FakeSession(handler)
    return MPClient(sleep=0, session=session, **kwargs), session


# =====================================================================================  ids
@pytest.mark.parametrize("legacy, alpha", [
    ("mp-22862", "mp-aaaabhvi"), ("mp-149", "mp-aaaaaaft"), ("mp-1120767", "mp-aaacltyl"),
    ("mp-3347425", "mp-aaahilvd"), ("mp-1", "mp-aaaaaaab"), ("mp-0", "mp-aaaaaaaa"), ("mvc-12", "mvc-aaaaaaam"),
])
def test_id_round_trip(legacy, alpha):
    assert to_alpha(legacy) == alpha
    assert to_legacy(alpha) == legacy
    assert to_alpha(alpha) == alpha
    assert to_legacy(legacy) == legacy


@pytest.mark.parametrize("sloppy", ["22862", "MP-22862", "mp-00022862", "mp-bhvi", " mp-aaaabhvi ", "aaaabhvi"])
def test_id_accepts_the_spellings_the_api_accepts(sloppy):
    assert to_alpha(sloppy) == "mp-aaaabhvi"
    assert to_legacy(sloppy) == "mp-22862"


def test_id_without_legacy_form():
    # CaTi(BiO3)2: one of the 107 newest materials the API only prints as an AlphaID (integer 3,731,878)
    assert to_alpha("mp-3731878") == "mp-aaaieinu"
    assert to_legacy("mp-aaaieinu") is None
    assert to_legacy(f"mp-{LAST_LEGACY_NUMBER}") == f"mp-{LAST_LEGACY_NUMBER}"
    assert to_legacy(f"mp-{LAST_LEGACY_NUMBER + 1}") is None


@pytest.mark.parametrize("not_an_id", ["umgen-r1-0003", "ionic-000017", "nacl", "mp-", "", "mp-abcdefghi", "icsd-1234", "mp-12a"])
def test_non_mp_ids_stay_opaque(not_an_id):
    assert to_legacy(not_an_id) is None
    with pytest.raises(ValueError, match="not a Materials Project id"):
        to_alpha(not_an_id)


def test_id_rejects_non_strings_and_overflow():
    assert to_legacy(None) is None
    with pytest.raises(ValueError):
        to_alpha(22862)
    with pytest.raises(ValueError, match="does not fit"):
        to_alpha("mp-" + str(26 ** 8))


def test_every_fixture_id_round_trips(index):
    ids = [row["material_id"] for row in index.iter_rows()]
    assert len(ids) == N_SUMMARY
    with_legacy = 0
    for mid in ids:
        assert to_alpha(mid) == mid
        legacy = to_legacy(mid)
        if legacy is not None:
            with_legacy += 1
            assert to_alpha(legacy) == mid
    assert with_legacy == N_SUMMARY - 1        # mp-aaaieiuj is one of the AlphaID-only newcomers


# =====================================================================================  client: requests
def test_client_sends_key_and_user_agent_per_request_only(monkeypatch, no_sleep):
    monkeypatch.setenv("MP_API_KEY", "k" * 32)
    client, session = make_client(lambda call: FakeResponse(body={"status": "OK", "db_version": DB_VERSION}))
    assert client.heartbeat()["db_version"] == DB_VERSION
    call = session.calls[0]
    assert call["url"] == "https://api.materialsproject.org/heartbeat"   # the one path without a trailing slash
    assert call["headers"]["X-API-KEY"] == "k" * 32
    assert call["headers"]["User-Agent"] == USER_AGENT
    assert call["allow_redirects"] is False and call["timeout"] == 120
    assert session.headers == {}, "the key must not be stored on a session that may be shared with other hosts"
    assert "k" * 32 not in repr(client)


def test_client_key_precedence(monkeypatch, no_sleep):
    monkeypatch.delenv("MP_API_KEY", raising=False)
    client, session = make_client(lambda call: FakeResponse(body={}))
    client.heartbeat()
    assert session.calls[0]["headers"]["X-API-KEY"] == DUMMY_KEY == "dummy00000000000000000000000000000"
    client, session = make_client(lambda call: FakeResponse(body={}), api_key="explicit")
    client.heartbeat()
    assert session.calls[0]["headers"]["X-API-KEY"] == "explicit"


def test_client_closes_only_its_own_session():
    shared = FakeSession(lambda call: FakeResponse(body={}))
    with MPClient(session=shared):
        pass
    assert shared.closed is False
    own = MPClient()
    own.close()


def test_thermo_chemsys_is_one_request_with_encoded_plus(no_sleep):
    docs = [{"material_id": f"mp-{i}"} for i in range(378)]
    client, session = make_client(paged_handler(docs))
    out = client.thermo_chemsys(["O", "Li", "Fe"])
    assert out == docs and len(session.calls) == 1
    params = session.calls[0]["params"]
    assert session.calls[0]["url"].endswith("/materials/thermo/")
    assert params["chemsys"] == "Fe,Li,O,Fe-Li,Fe-O,Li-O,Fe-Li-O"
    assert params["thermo_types"] == "GGA_GGA+U"
    assert params["_limit"] == 1000 and params["_skip"] == 0
    assert "energy_per_atom" in params["_fields"].split(",") and "composition" in params["_fields"].split(",")
    # what actually goes on the wire: '+' must be %2B (a raw '+' is read as a space and matches nothing)
    url = requests.Request("GET", session.calls[0]["url"], params=params).prepare().url
    assert "thermo_types=GGA_GGA%2BU" in url and "GGA_GGA+U" not in url


def test_subsystems_and_element_limits(no_sleep):
    assert subsystems(["O", "Li", "Fe", "O"]) == ["Fe", "Li", "O", "Fe-Li", "Fe-O", "Li-O", "Fe-Li-O"]
    assert len(subsystems(list("ABCDEFGHI"))) == 511
    client, _ = make_client(paged_handler([]))
    with pytest.raises(ValueError, match="at most 9 elements"):
        client.thermo_chemsys(["H", "Li", "Be", "B", "C", "N", "O", "F", "Na", "Mg"])
    with pytest.raises(ValueError):
        client.thermo_chemsys([])


def test_summary_encodes_filters(no_sleep):
    client, session = make_client(paged_handler([{"material_id": "mp-aaaabhvi"}]))
    client.summary(["material_id", "nsites"], formula=["NaCl", "KCl"], theoretical=False, nsites_max=50,
                   is_stable=True, chemsys=None)
    params = session.calls[0]["params"]
    assert session.calls[0]["url"].endswith("/materials/summary/")
    assert params == {"formula": "NaCl,KCl", "theoretical": "false", "nsites_max": 50, "is_stable": "true",
                      "_fields": "material_id,nsites", "_skip": 0, "_limit": 1000}


# =====================================================================================  client: paging
def test_get_all_pages_until_total(no_sleep):
    docs = [{"material_id": f"mp-{i}"} for i in range(2350)]
    client, session = make_client(paged_handler(docs))
    out = client.get_all("/materials/summary", {"_fields": "material_id"})   # slash is added
    assert out == docs
    assert [c["params"]["_skip"] for c in session.calls] == [0, 1000, 2000]
    assert all(c["params"]["_limit"] == 1000 and c["url"].endswith("/materials/summary/") for c in session.calls)
    assert client.n_requests == 3


def test_get_all_exact_multiple_of_page_size_needs_no_extra_request(no_sleep):
    docs = [{"i": i} for i in range(200)]
    client, session = make_client(paged_handler(docs))
    assert client.get_all("/materials/summary/", {}, page_size=100) == docs
    assert len(session.calls) == 2


def test_get_all_raises_on_silent_truncation(no_sleep):
    docs = [{"i": i} for i in range(1500)]
    client, _ = make_client(paged_handler(docs, total=2350))      # server claims more than it delivers
    with pytest.raises(MPError, match="received 1500 documents but the server reported 2350"):
        client.get_all("/materials/summary/", {})

    def short_first_page(call):                                    # a short page in the middle of the result
        skip = call["params"]["_skip"]
        return FakeResponse(body={"data": docs[skip:skip + 900], "meta": {"total_doc": 1500}})
    client, _ = make_client(short_first_page)
    with pytest.raises(MPError, match="received 900 documents"):
        client.get_all("/materials/summary/", {})


def test_get_all_raises_when_total_changes(no_sleep):
    totals = iter([2500, 2501, 2501])

    def handler(call):
        return FakeResponse(body={"data": [{}] * 1000, "meta": {"total_doc": next(totals)}})
    client, _ = make_client(handler)
    with pytest.raises(MPError, match="total_doc changed from 2500 to 2501"):
        client.get_all("/materials/summary/", {})


def test_get_page_validates_limit_and_shape(no_sleep):
    client, _ = make_client(lambda call: FakeResponse(body={"meta": {}}))
    with pytest.raises(ValueError):
        client.get_page("/materials/summary/", {}, 0, 1001)
    with pytest.raises(ValueError):
        client.get_page("/materials/summary/", {}, 0, 0)
    with pytest.raises(MPError, match="no 'data' list"):
        client.get_page("/materials/summary/", {}, 0, 10)


# =====================================================================================  client: errors and retries
def test_retry_on_429_then_success(no_sleep):
    answers = iter([FakeResponse(429), FakeResponse(503), FakeResponse(body={"data": [], "meta": {"total_doc": 0}})])
    client, session = make_client(lambda call: next(answers))
    assert client.get_all("/materials/summary/", {}) == []
    assert len(session.calls) == 3 and client.n_retries == 2
    assert no_sleep == [1.0, 2.0, 0.0]      # exponential back-off, then the polite pause (0 in tests)


def test_retry_after_header_is_honoured_and_bounded(no_sleep):
    answers = iter([FakeResponse(429, headers={"Retry-After": "7"}), FakeResponse(429, headers={"Retry-After": "9999"}),
                    FakeResponse(429, headers={"Retry-After": "soon"}), FakeResponse(body={})])
    client, _ = make_client(lambda call: next(answers))
    client.heartbeat()
    assert no_sleep == [7.0, 60.0, 4.0, 0.0]


def test_retry_on_transport_errors_and_bad_json(no_sleep):
    answers = iter([requests.ConnectionError("reset"), requests.Timeout("slow"),
                    requests.exceptions.ChunkedEncodingError("cut"), FakeResponse(200, body=None),
                    FakeResponse(body={"ok": True})])
    client, session = make_client(lambda call: next(answers))
    assert client.heartbeat() == {"ok": True}
    assert len(session.calls) == 5 and client.n_retries == 4


def test_gives_up_after_max_retries(no_sleep):
    client, session = make_client(lambda call: FakeResponse(500), max_retries=3)
    with pytest.raises(MPError, match="giving up after 4 attempts: HTTP 500"):
        client.heartbeat()
    assert len(session.calls) == 4
    assert no_sleep == [1.0, 2.0, 4.0]


@pytest.mark.parametrize("status", [400, 401, 403, 404, 414, 422])
def test_client_errors_are_not_retried(no_sleep, status):
    client, session = make_client(lambda call: FakeResponse(status, text='{"detail":"Request contains query parameters which cannot be used: elements"}'))
    with pytest.raises(MPError, match=f"HTTP {status}"):
        client.get_all("/materials/thermo/", {"elements": "Fe"})
    assert len(session.calls) == 1 and no_sleep == []


def test_redirect_is_an_error_not_followed(no_sleep):
    client, session = make_client(lambda call: FakeResponse(307, headers={"Location": "http://api.materialsproject.org/x/"}))
    with pytest.raises(MPError, match="redirect"):
        client.heartbeat()
    assert len(session.calls) == 1


def test_non_object_json_is_an_error(no_sleep):
    client, _ = make_client(lambda call: FakeResponse(body=[1, 2, 3]))
    with pytest.raises(MPError, match="expected a JSON object"):
        client.heartbeat()


def test_malformed_request_is_an_mp_error_without_retry(no_sleep):
    client, session = make_client(lambda call: requests.exceptions.InvalidHeader("bad header"))
    with pytest.raises(MPError, match="InvalidHeader"):
        client.heartbeat()
    assert len(session.calls) == 1 and no_sleep == []


def test_error_messages_never_contain_the_key(no_sleep):
    secret = "k" * 32
    client, _ = make_client(lambda call: FakeResponse(403, text=f"Invalid API key {secret} for this route"), api_key=secret)
    with pytest.raises(MPError) as err:
        client.heartbeat()
    assert secret not in str(err.value) and "<api key>" in str(err.value)
    client, _ = make_client(lambda call: requests.ConnectionError(f"proxy said no to {secret}"), api_key=secret, max_retries=1)
    with pytest.raises(MPError) as err:
        client.heartbeat()
    assert secret not in str(err.value) and "ConnectionError" in str(err.value)
    assert secret not in repr(client)


# =====================================================================================  client: structures, find_structure
def test_structures_batches_and_keeps_requested_spelling(no_sleep):
    known = {"mp-aaaabhvi": {"lattice": "nacl"}, "mp-aaaaaaft": {"lattice": "si"}, "mp-aaaabhux": {"lattice": "nacl-b2"}}

    def handler(call):
        asked = [to_alpha(m) for m in call["params"]["material_ids"].split(",") if not m.startswith("zz")]
        data = [{"material_id": m, "structure": known[m]} for m in asked if m in known]
        return FakeResponse(body={"data": data, "meta": {"total_doc": len(data)}})
    client, session = make_client(handler)
    out = client.structures(["mp-22862", "mp-aaaaaaft", "mp-99999999", "mp-aaaabhux", "mp-22862"], batch=2)
    assert out == {"mp-22862": {"lattice": "nacl"}, "mp-aaaaaaft": {"lattice": "si"}, "mp-aaaabhux": {"lattice": "nacl-b2"}}
    assert [c["params"]["material_ids"] for c in session.calls] == ["mp-22862,mp-aaaaaaft", "mp-99999999,mp-aaaabhux"]
    assert all(c["params"]["_limit"] == 2 and c["params"]["_fields"] == "material_id,structure" for c in session.calls)
    with pytest.raises(ValueError):
        client.structures(["mp-1"], batch=501)
    assert client.structures([]) == {}
    # one material asked for in two spellings within one request: both keys are answered
    both = client.structures(["mp-22862", "mp-aaaabhvi", "zz-not-an-id"])
    assert both == {"mp-22862": {"lattice": "nacl"}, "mp-aaaabhvi": {"lattice": "nacl"}}


def test_find_structure_posts_sorted_plain_structure(no_sleep):
    from pymatgen.core import Lattice, Structure

    client, session = make_client(lambda call: FakeResponse(body={"data": [{"material_id": "mp-aaaabhvi"}]}))
    nacl = Structure(Lattice.cubic(5.64), ["Cl-", "Na+"], [[0.5, 0.5, 0.5], [0, 0, 0]],
                     site_properties={"magmom": [0.0, 0.0]})
    assert client.find_structure(nacl, limit=3) == [{"material_id": "mp-aaaabhvi"}]
    call = session.calls[0]
    assert call["method"] == "POST" and call["url"].endswith("/materials/core/find_structure/")
    assert call["params"] == {"_limit": 3, "ltol": 0.2, "stol": 0.3, "angle_tol": 5.0}
    sent = Structure.from_dict(call["json"])
    assert [str(sp) for sp in sent.species] == ["Na", "Cl"]      # electronegativity order, no oxidation states
    assert sent.site_properties == {}
    assert [str(sp) for sp in nacl.species] == ["Cl-", "Na+"]    # the caller's structure is untouched


# =====================================================================================  index: load
def test_load_fixture_index(index):
    assert (index.db_version, index.api_version) == (DB_VERSION, "0.88.3")
    assert (index.n_summary, index.n_thermo) == (N_SUMMARY, N_THERMO)
    assert repr(index) == f"MPIndex(db_version='{DB_VERSION}', n_summary={N_SUMMARY}, n_thermo={N_THERMO})"
    rows = list(index.iter_rows())
    assert len(rows) == N_SUMMARY
    assert [r["material_id"] for r in rows] == sorted(r["material_id"] for r in rows)
    assert all(tuple(r) == SUMMARY_ROW_KEYS for r in rows)
    assert all(tuple(r) == THERMO_ROW_KEYS for r in index.thermo_rows("Cl-Na"))


def test_rows_are_compact_and_drop_mixing_scheme_energies(index, raw_summary):
    row = index.formula_rows("NaCl")[0]
    assert "energy_per_atom" in raw_summary[0] and "energy_per_atom" not in row
    assert "uncorrected_energy_per_atom" not in row and "possible_species" not in row
    rows = list(index.iter_rows())
    assert all(k1 is k2 for k1, k2 in zip(rows[0], rows[-1])), "row keys should be shared string objects"
    assert rows[0]["chemsys"] is index.chemsys_rows(rows[0]["chemsys"])[-1]["chemsys"]


def test_load_missing_index_says_how_to_fix(tmp_path):
    with pytest.raises(MPIndexError, match="umgen index") as err:
        MPIndex.load(tmp_path)
    assert SUMMARY_FILE in str(err.value) and THERMO_FILE in str(err.value)


def copy_fixture(tmp_path: Path) -> Path:
    shutil.copytree(MP_DATA, tmp_path / "mp")
    return tmp_path / "mp"


def edit_meta(mp_dir: Path, name: str, drop: tuple[str, ...] = (), **changes) -> None:
    path = mp_dir / (name + ".meta.json")
    meta = json.loads(path.read_text())
    meta.update(changes)
    path.write_text(json.dumps({k: v for k, v in meta.items() if k not in drop}))


def test_load_rejects_truncated_file(tmp_path):
    mp_dir = copy_fixture(tmp_path)
    blob = (mp_dir / THERMO_FILE).read_bytes()
    (mp_dir / THERMO_FILE).write_bytes(blob[: len(blob) // 2])
    with pytest.raises(MPIndexError, match="bytes but its stamp says"):
        MPIndex.load(tmp_path)
    edit_meta(mp_dir, THERMO_FILE, drop=("output_bytes", "sha256"))   # no size or checksum recorded: parsing must catch it
    with pytest.raises(MPIndexError, match="damaged"):
        MPIndex.load(tmp_path)


def test_load_rejects_checksum_and_row_count_mismatch(tmp_path):
    mp_dir = copy_fixture(tmp_path)
    edit_meta(mp_dir, SUMMARY_FILE, sha256="0" * 64)
    with pytest.raises(MPIndexError, match="sha256"):
        MPIndex.load(tmp_path)
    edit_meta(mp_dir, SUMMARY_FILE, drop=("sha256",), rows_written=N_SUMMARY + 1)
    with pytest.raises(MPIndexError, match=f"{N_SUMMARY} rows but its stamp says {N_SUMMARY + 1}"):
        MPIndex.load(tmp_path)


def test_load_rejects_mixed_releases_partial_and_unstamped(tmp_path):
    mp_dir = copy_fixture(tmp_path)
    edit_meta(mp_dir, THERMO_FILE, db_version="2027.01.01")
    with pytest.raises(MPIndexError, match="different database releases"):
        MPIndex.load(tmp_path)
    edit_meta(mp_dir, THERMO_FILE, db_version=DB_VERSION, complete=False)
    with pytest.raises(MPIndexError, match="partial download"):
        MPIndex.load(tmp_path)
    (mp_dir / (THERMO_FILE + ".meta.json")).write_text("{not json")
    with pytest.raises(MPIndexError, match="cannot read"):
        MPIndex.load(tmp_path)
    (mp_dir / (THERMO_FILE + ".meta.json")).unlink()
    with pytest.raises(MPIndexError, match="umgen index"):
        MPIndex.load(tmp_path)


def test_load_reports_a_corrupt_stream_of_unchanged_size(tmp_path):
    # no checksum in the stamp (older stamps) and the size still fits: decompression must report it
    mp_dir = copy_fixture(tmp_path)
    edit_meta(mp_dir, THERMO_FILE, drop=("sha256",))
    blob = (mp_dir / THERMO_FILE).read_bytes()
    (mp_dir / THERMO_FILE).write_bytes(blob[:10] + bytes(len(blob) - 10))
    with pytest.raises(MPIndexError, match="damaged"):
        MPIndex.load(tmp_path)


def test_thermo_rows_without_energy_are_ignored(raw_summary, raw_thermo, caplog):
    nacl = [r for r in raw_thermo if r["chemsys"] in ("Cl", "Na", "Cl-Na")]
    broken = [dict(r, energy_per_atom=None) if r["formula_pretty"] == "NaCl" and i % 2 else r for i, r in enumerate(nacl)]
    n_broken = sum(r["energy_per_atom"] is None for r in broken)
    assert 0 < n_broken < len(nacl)
    with caplog.at_level("WARNING", logger="umgen.mp.index"):
        small = MPIndex.from_rows([r for r in raw_summary if r["chemsys"] in ("Cl", "Na", "Cl-Na")], broken)
    assert small.n_thermo == len(nacl) - n_broken and f"ignoring {n_broken} MP thermo rows" in caplog.text
    assert len(small.phase_diagram(["Na", "Cl"]).all_entries) == small.n_thermo
    assert all(r["energy_above_hull"] is not None for r in small.template_rows(experimental_only=False, min_elements=1))


def test_load_accepts_stamp_written_by_the_research_builder(tmp_path):
    # the index files already in the cache carry stamps without sha256; they must stay loadable
    mp_dir = copy_fixture(tmp_path)
    for name in (SUMMARY_FILE, THERMO_FILE):
        edit_meta(mp_dir, name, drop=("sha256", "fixture"))
    assert MPIndex.load(tmp_path).n_summary == N_SUMMARY


def test_duplicate_ids_are_rejected(raw_summary, raw_thermo):
    with pytest.raises(MPIndexError, match="duplicate"):
        MPIndex.from_rows(raw_summary[:3], raw_thermo[:3] + raw_thermo[:1])
    with pytest.raises(MPIndexError, match="duplicate"):
        MPIndex.from_rows(raw_summary[:3] + raw_summary[:1], raw_thermo[:3])


# =====================================================================================  index: lookups
def test_formula_lookups(index):
    assert index.has_formula("NaCl") and index.has_formula("Fe2O3") and index.has_formula("LiCoO2")
    assert sorted(r["material_id"] for r in index.formula_rows("NaCl")) == ["mp-aaaabhux", "mp-aaaabhvi", "mp-aaacltyl"]
    # any spelling pymatgen can parse is reduced first
    assert index.formula_rows("Na2Cl2") == index.formula_rows("ClNa") == index.formula_rows("NaCl")
    assert len(index.formula_rows("TiO2")) == 46 and len(index.formula_thermo("TiO2")) == 44
    assert not index.has_formula("Sr5Ti4O13") and index.formula_rows("Sr5Ti4O13") == []
    assert not index.has_formula("NaXe") and not index.has_formula("not a formula") and not index.has_formula("")
    rows = index.formula_rows("NaCl")
    rows.clear()                                                   # callers get their own list
    assert len(index.formula_rows("NaCl")) == 3


def test_formula_key_is_pymatgen_reduced_formula(index):
    from pymatgen.core import Composition

    for row in itertools.islice(index.iter_rows(), 0, None, 25):
        key = Composition(row["formula_pretty"]).reduced_formula
        assert row in index.formula_rows(key)


def test_summary_knows_materials_the_thermo_index_lacks(index):
    # Yb2O3 is a known, experimental compound, but MP has no GGA/GGA+U energies for Yb at all
    assert index.has_formula("Yb2O3")
    assert index.formula_thermo("Yb2O3") == [] and index.thermo_rows("O-Yb") == []
    assert len(index.chemsys_rows("O-Yb")) == 4 and len(index.chemsys_rows("Yb")) == 4
    assert not index.has_reference("Yb")
    assert index.has_reference("Fe") and index.has_reference("O") and not index.has_reference("Xx")


def test_chemsys_lookups_are_order_insensitive(index):
    assert len(index.chemsys_rows("Cl-Na")) == 13
    assert index.chemsys_rows("Na-Cl") == index.chemsys_rows(["Na", "Cl"]) == index.chemsys_rows("Cl-Na")
    assert index.thermo_rows("O-Fe-Li") == index.thermo_rows("Fe-Li-O")
    assert {r["chemsys"] for r in index.thermo_rows("Li-Fe-O")} == {"Fe-Li-O"}      # exact system, no sub-systems
    assert index.chemsys_rows("Na-Xe") == [] and index.thermo_rows("Na-Xe") == []


def test_formula_thermo_is_mp_truth(index):
    rows = {r["material_id"]: r for r in index.formula_thermo("NaCl")}
    rock_salt = rows["mp-aaaabhvi"]                                # mp-22862
    assert rock_salt["energy_above_hull"] == 0.0 and rock_salt["is_stable"] is True
    assert rock_salt["uncorrected_energy_per_atom"] == pytest.approx(-3.388147555, abs=1e-9)
    assert rock_salt["energy_per_atom"] == pytest.approx(-3.695147555, abs=1e-9)   # -0.614 eV per Cl
    assert rock_salt["composition"] == {"Na": 1.0, "Cl": 1.0} and rock_salt["nsites"] == 2
    assert rows["mp-aaaabhux"]["energy_above_hull"] == pytest.approx(0.15438884, abs=1e-8)   # CsCl-type NaCl


# =====================================================================================  index: hulls
@pytest.mark.parametrize("elements, n_rows", [(("Fe", "Li", "O"), 378), (("Ca", "O", "Ti"), 225),
                                              (("Co", "Li", "O"), 458), (("F", "K", "Ni"), 48), (("Na", "Cl"), 29)])
def test_phase_diagram_reproduces_mp_energy_above_hull(index, elements, n_rows):
    diagram = index.phase_diagram(elements)
    assert len(diagram.all_entries) == n_rows
    by_id = {entry.name: entry for entry in diagram.all_entries}
    rows = [row for sub in subsystems(elements) for row in index.thermo_rows(sub)]
    assert len(rows) == n_rows
    worst = max(abs(diagram.get_e_above_hull(by_id[row["material_id"]]) - row["energy_above_hull"]) for row in rows)
    assert worst < 1e-9
    stable = {entry.name for entry in diagram.stable_entries}
    assert stable == {row["material_id"] for row in rows if row["is_stable"]}
    worst_formation = max(abs(diagram.get_form_energy_per_atom(by_id[row["material_id"]]) - row["formation_energy_per_atom"])
                          for row in rows)
    assert worst_formation < 1e-9


def test_phase_diagram_entries_use_total_corrected_energy(index):
    diagram = index.phase_diagram(["Fe", "O"])
    hematite = next(e for e in diagram.all_entries if e.name == "mp-aaaabdgk")     # Fe2O3, mp-19770, 10 atoms
    assert hematite.composition.num_atoms == 10
    assert hematite.energy == pytest.approx(-8.06387644 * 10, abs=1e-6)
    assert hematite.energy_per_atom == pytest.approx(-8.06387644, abs=1e-7)


def test_phase_diagram_is_cached_per_element_set(index):
    first = index.phase_diagram(["O", "Ti", "Sr"])
    assert index.phase_diagram(("Sr", "Ti", "O")) is first
    assert index.phase_diagram("Sr Ti O Sr".split()) is first
    from pymatgen.core import Element
    assert index.phase_diagram([Element("Sr"), Element("O"), Element("Ti")]) is first


def test_phase_diagram_cache_is_bounded(raw_summary, raw_thermo):
    small = MPIndex([], [index_module._compact_thermo(r) for r in raw_thermo], "fixture", pd_cache_size=2)
    first = small.phase_diagram(["Na", "Cl"])
    small.phase_diagram(["Mg", "O"])
    assert small.phase_diagram(["Na", "Cl"]) is first              # still cached, now most recently used
    small.phase_diagram(["Fe", "O"])                               # evicts Mg-O
    assert list(small._pd_cache) == [("Cl", "Na"), ("Fe", "O")]
    assert small.phase_diagram(["Na", "Cl"]) is first


def test_phase_diagram_names_the_element_without_reference(index):
    with pytest.raises(ValueError, match=r"reference energy for element\(s\) Yb"):
        index.phase_diagram(["Yb", "O"])
    with pytest.raises(ValueError, match="Xe, Yb"):
        index.phase_diagram(["Yb", "Xe", "O"])
    with pytest.raises(ValueError):
        index.phase_diagram([])


def test_from_rows_builds_a_working_index():
    thermo = [
        {"material_id": "mp-aaaaaaab", "formula_pretty": "Na", "chemsys": "Na", "composition": {"Na": 2.0}, "energy_per_atom": -1.0},
        {"material_id": "mp-aaaaaaac", "formula_pretty": "Cl2", "chemsys": "Cl", "composition": {"Cl": 4.0}, "energy_per_atom": -2.0},
        {"material_id": "mp-aaaaaaad", "formula_pretty": "NaCl", "chemsys": "Cl-Na", "composition": {"Na": 4.0, "Cl": 4.0}, "energy_per_atom": -3.5},
        {"material_id": "mp-aaaaaaae", "formula_pretty": "NaCl3", "chemsys": "Cl-Na", "composition": {"Na": 1.0, "Cl": 3.0}, "energy_per_atom": -2.0},
    ]
    summary = [{"material_id": "mp-aaaaaaad", "formula_pretty": "NaCl", "chemsys": "Cl-Na", "nsites": 8, "nelements": 2,
                "theoretical": False}]
    small = MPIndex.from_rows(summary, thermo, db_version="test")
    assert (small.db_version, small.n_summary, small.n_thermo) == ("test", 1, 4)
    assert small.thermo_rows("Na")[0]["nsites"] == 2               # falls back to the atom count of the composition
    diagram = small.phase_diagram(["Na", "Cl"])
    nacl3 = next(e for e in diagram.all_entries if e.name == "mp-aaaaaaae")
    # hull at x_Cl = 0.75 between NaCl (-3.5) and Cl2 (-2.0): -2.75; NaCl3 at -2.0 is 0.75 above
    assert diagram.get_e_above_hull(nacl3) == pytest.approx(0.75)
    assert small.has_formula("NaCl") and small.formula_thermo("NaCl")[0]["material_id"] == "mp-aaaaaaad"
    assert small.template_rows() == []                             # no energy_above_hull in the thermo row


# =====================================================================================  index: templates
def test_template_rows_defaults(index):
    rows = index.template_rows()
    assert len(rows) == 285
    ids = [r["material_id"] for r in rows]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)
    for row in rows:
        assert row["theoretical"] is False and row["nsites"] <= 50 and 2 <= row["nelements"] <= 5
        assert row["energy_above_hull"] <= 0.05
        assert index.formula_thermo(row["formula_pretty"])
    assert index.template_rows() == rows                           # deterministic


def test_template_rows_use_the_gga_hull_not_the_summary_hull(index):
    by_id = {r["material_id"]: r for r in index.template_rows()}
    summary = {r["material_id"]: r for r in index.iter_rows()}
    # TiO2 mp-aaaaaaqo: 0.039 eV/atom above the summary (mixing-scheme) hull, 0.065 above the GGA_GGA+U hull
    assert summary["mp-aaaaaaqo"]["energy_above_hull"] == pytest.approx(0.0395, abs=1e-4)
    assert "mp-aaaaaaqo" not in by_id
    # TiO mp-aaaaabuh: the other way round (0.053 summary, 0.043 GGA_GGA+U)
    tio = by_id["mp-aaaaabuh"]
    assert tio["energy_above_hull"] == pytest.approx(0.0427, abs=1e-4)
    assert tio["energy_above_hull_summary"] == pytest.approx(0.0526, abs=1e-4)
    assert "energy_above_hull_summary" not in summary["mp-aaaaabuh"], "index rows must not be modified"
    assert summary["mp-aaaaabuh"]["energy_above_hull"] == pytest.approx(0.0526, abs=1e-4)
    for mid, row in by_id.items():
        thermo = next(t for t in index.thermo_rows(row["chemsys"]) if t["material_id"] == mid)
        assert row["energy_above_hull"] == thermo["energy_above_hull"]


def test_template_rows_skip_materials_without_thermo_row(index):
    # Yb2O3 mp-aaaaaeeg is experimental, 40 sites, on the summary hull: only the missing thermo row excludes it
    yb2o3 = next(r for r in index.chemsys_rows("O-Yb") if r["material_id"] == "mp-aaaaaeeg")
    assert yb2o3["theoretical"] is False and yb2o3["nsites"] == 40 and yb2o3["energy_above_hull"] == 0.0
    assert "mp-aaaaaeeg" not in {r["material_id"] for r in index.template_rows()}
    assert not any("Yb" in r["chemsys"].split("-") for r in index.template_rows(experimental_only=False, max_ehull=10))


def test_template_rows_filters(index):
    assert len(index.template_rows(experimental_only=False)) == 578
    assert len(index.template_rows(max_ehull=0.0)) == 77
    assert len(index.template_rows(max_sites=10)) == 95
    assert len(index.template_rows(min_elements=3)) == 32
    assert len(index.template_rows(min_elements=1)) == 366
    assert all(r["nelements"] == 2 for r in index.template_rows(max_elements=2))
    without_li = index.template_rows(exclude_elements=("Li",))
    assert len(without_li) == 278
    assert not any("Li" in r["chemsys"].split("-") for r in without_li)
    from umgen.config import DEFAULT_EXCLUDED_ELEMENTS
    assert index.template_rows(exclude_elements=DEFAULT_EXCLUDED_ELEMENTS) == index.template_rows()   # none in the fixture
    assert index.template_rows(max_sites=0) == []


# =====================================================================================  index: build
class FakeMP:
    """Minimal stand-in for MPClient that serves the fixture rows in API document shape."""

    def __init__(self, summary_rows: list[dict], thermo_rows: list[dict], db_version: str = DB_VERSION) -> None:
        self.docs = {"/materials/summary/": [self.unflatten(r) for r in summary_rows],
                     "/materials/thermo/": [dict(r) for r in thermo_rows]}
        self.db_version = db_version
        self.n_requests = 0
        self.page_requests: list[tuple[str, int, int]] = []
        self.fail_on_page_request: int | None = None
        self.lie_about_total = 0
        self.heartbeats = 0
        self.release_after_heartbeats: tuple[int, str] | None = None

    @staticmethod
    def unflatten(row: dict) -> dict:
        doc = {k: v for k, v in row.items() if k not in ("spacegroup_number", "spacegroup_symbol", "crystal_system",
                                                          "point_group", "icsd_ids", "other_database_IDs")}
        doc["symmetry"] = {"number": row["spacegroup_number"], "symbol": row["spacegroup_symbol"],
                           "crystal_system": row["crystal_system"], "point_group": row["point_group"]}
        doc["database_IDs"] = {"icsd": [f"icsd-{i}" for i in row["icsd_ids"]], **row.get("other_database_IDs", {})}
        return doc

    def heartbeat(self) -> dict:
        self.n_requests += 1
        self.heartbeats += 1
        version = self.db_version
        if self.release_after_heartbeats and self.heartbeats > self.release_after_heartbeats[0]:
            version = self.release_after_heartbeats[1]
        return {"status": "OK", "db_version": version, "version": "0.88.3", "pymatgen": "2026.10.31"}

    def get_page(self, path, params, skip, limit):
        self.n_requests += 1
        assert params["_fields"] and (path != "/materials/thermo/" or params["thermo_types"] == "GGA_GGA+U")
        assert path != "/materials/summary/" or params["deprecated"] == "false"
        if limit > 1:
            self.page_requests.append((path, skip, limit))
            if self.fail_on_page_request is not None and len(self.page_requests) == self.fail_on_page_request:
                raise MPError("GET: giving up after 6 attempts: HTTP 503")
        docs = self.docs[path]
        return [dict(d) for d in docs[skip:skip + limit]], len(docs) + self.lie_about_total


@pytest.fixture
def fake_mp(raw_summary, raw_thermo) -> FakeMP:
    return FakeMP(raw_summary, raw_thermo)


def test_build_downloads_stamps_and_loads(tmp_path, fake_mp, raw_summary, raw_thermo):
    seen: list[tuple[str, int, int]] = []
    built = MPIndex.build(fake_mp, tmp_path, progress=lambda kind, done, total: seen.append((kind, done, total)))
    assert (built.db_version, built.api_version, built.n_summary, built.n_thermo) == (DB_VERSION, "0.88.3", N_SUMMARY, N_THERMO)
    # paging: 1000 documents per request
    assert fake_mp.page_requests == [("/materials/summary/", 0, 1000), ("/materials/summary/", 1000, 1000),
                                     ("/materials/summary/", 2000, 1000), ("/materials/thermo/", 0, 1000),
                                     ("/materials/thermo/", 1000, 1000), ("/materials/thermo/", 2000, 1000)]
    assert seen == [("summary", 1000, N_SUMMARY), ("summary", 2000, N_SUMMARY), ("summary", N_SUMMARY, N_SUMMARY),
                    ("thermo", 1000, N_THERMO), ("thermo", 2000, N_THERMO), ("thermo", N_THERMO, N_THERMO)]
    # the written files hold exactly the rows of the fixture files (flattening round-trips)
    assert read_jsonl(tmp_path / "mp" / SUMMARY_FILE) == raw_summary
    assert read_jsonl(tmp_path / "mp" / THERMO_FILE) == raw_thermo
    for name, n_rows in ((SUMMARY_FILE, N_SUMMARY), (THERMO_FILE, N_THERMO)):
        meta = json.loads((tmp_path / "mp" / (name + ".meta.json")).read_text())
        assert meta["db_version"] == meta["db_version_at_end"] == DB_VERSION and meta["api_version"] == "0.88.3"
        assert meta["rows_written"] == meta["total_doc_reported"] == meta["unique_material_ids"] == n_rows
        assert meta["duplicate_material_ids"] == 0 and meta["complete"] is True
        assert meta["output_bytes"] == (tmp_path / "mp" / name).stat().st_size and len(meta["sha256"]) == 64
        stamp = time.strptime(meta["downloaded_at_utc"], "%Y-%m-%dT%H:%M:%SZ")
        assert abs(time.mktime(stamp) - time.mktime(time.gmtime())) < 300
        assert not (tmp_path / "mp" / (name + ".parts")).exists() and not (tmp_path / "mp" / (name + ".tmp")).exists()
    assert "GGA_GGA+U" in json.loads((tmp_path / "mp" / (THERMO_FILE + ".meta.json")).read_text())["query"]["thermo_types"]
    # same content as the fixture index
    reference = MPIndex.load(DATA)
    assert list(built.iter_rows()) == list(reference.iter_rows())
    assert built.thermo_rows("Fe-Li-O") == reference.thermo_rows("Fe-Li-O")


def test_build_is_a_no_op_when_current_and_force_downloads_again(tmp_path, fake_mp):
    MPIndex.build(fake_mp, tmp_path)
    fake_mp.page_requests.clear()
    again = MPIndex.build(fake_mp, tmp_path)
    assert fake_mp.page_requests == [] and again.n_summary == N_SUMMARY
    MPIndex.build(fake_mp, tmp_path, force=True)
    assert len(fake_mp.page_requests) == 6


def test_build_refreshes_a_stale_index(tmp_path, fake_mp, raw_summary, raw_thermo):
    old = MPIndex.build(fake_mp, tmp_path)
    newer = FakeMP(raw_summary[:1200], raw_thermo[:1100], db_version="2027.01.15")
    assert old.is_stale(newer) and not old.is_stale(fake_mp)
    fresh = MPIndex.build(newer, tmp_path)
    assert (fresh.db_version, fresh.n_summary, fresh.n_thermo) == ("2027.01.15", 1200, 1100)
    assert not fresh.is_stale(newer)


def test_build_resumes_an_interrupted_download(tmp_path, fake_mp):
    fake_mp.fail_on_page_request = 3                                # third summary page
    with pytest.raises(MPError):
        MPIndex.build(fake_mp, tmp_path)
    parts = tmp_path / "mp" / (SUMMARY_FILE + ".parts")
    assert sorted(p.name for p in parts.glob("page_*.json.gz")) == ["page_000000.json.gz", "page_000001.json.gz"]
    assert not (tmp_path / "mp" / SUMMARY_FILE).exists()
    with pytest.raises(MPIndexError, match="umgen index"):
        MPIndex.load(tmp_path)
    fake_mp.fail_on_page_request = None
    fake_mp.page_requests.clear()
    built = MPIndex.build(fake_mp, tmp_path)
    assert fake_mp.page_requests[0] == ("/materials/summary/", 2000, 1000)     # only the missing page
    assert len(fake_mp.page_requests) == 4
    meta = json.loads((tmp_path / "mp" / (SUMMARY_FILE + ".meta.json")).read_text())
    assert meta["pages"] == {"total": 3, "reused_from_cache": 2}
    assert list(built.iter_rows()) == list(MPIndex.load(DATA).iter_rows())


def test_build_discards_stored_pages_of_another_release(tmp_path, fake_mp, raw_summary, raw_thermo):
    fake_mp.fail_on_page_request = 3
    with pytest.raises(MPError):
        MPIndex.build(fake_mp, tmp_path)
    newer = FakeMP(raw_summary, raw_thermo, db_version="2027.01.15")
    built = MPIndex.build(newer, tmp_path)
    assert [p for p in newer.page_requests if p[0] == "/materials/summary/"] == [
        ("/materials/summary/", 0, 1000), ("/materials/summary/", 1000, 1000), ("/materials/summary/", 2000, 1000)]
    assert built.db_version == "2027.01.15"


@pytest.mark.parametrize("fault", ["short", "duplicates", "release_change", "total_change"])
def test_build_integrity_check_keeps_the_old_index(tmp_path, fake_mp, raw_summary, raw_thermo, fault):
    MPIndex.build(fake_mp, tmp_path)
    before = {p.name: p.read_bytes() for p in (tmp_path / "mp").iterdir() if p.is_file()}
    if fault == "short":
        bad = FakeMP(raw_summary, raw_thermo)
        bad.lie_about_total = 7                                     # server reports more rows than it serves
        expected = "rows written but the server reported"
    elif fault == "duplicates":
        bad = FakeMP(raw_summary[:-1] + raw_summary[:1], raw_thermo)
        expected = "1 duplicate material ids"
    elif fault == "release_change":
        bad = FakeMP(raw_summary, raw_thermo)
        bad.release_after_heartbeats = (1, "2027.01.15")            # release flips while downloading
        expected = "database release changed from 2026.09.28 to 2027.01.15"
    else:
        bad = FakeMP(raw_summary, raw_thermo)
        original = bad.get_page

        def growing(path, params, skip, limit):
            data, total = original(path, params, skip, limit)
            return data, total + (1 if skip >= 1000 else 0)
        bad.get_page = growing
        expected = "document count changed"
    with pytest.raises(MPIndexError, match=expected):
        MPIndex.build(bad, tmp_path, force=True)
    after = {p.name: p.read_bytes() for p in (tmp_path / "mp").iterdir() if p.is_file()}
    assert after == before, "a failed build must leave the existing index untouched"
    assert MPIndex.load(tmp_path).n_summary == N_SUMMARY


def test_build_needs_a_db_version(tmp_path, fake_mp):
    fake_mp.db_version = None
    with pytest.raises(MPIndexError, match="db_version"):
        MPIndex.build(fake_mp, tmp_path)


def test_build_refuses_an_empty_collection(tmp_path, fake_mp, raw_thermo):
    MPIndex.build(fake_mp, tmp_path)
    before = (tmp_path / "mp" / SUMMARY_FILE).read_bytes()
    with pytest.raises(MPIndexError, match="zero documents"):
        MPIndex.build(FakeMP([], raw_thermo), tmp_path, force=True)
    assert (tmp_path / "mp" / SUMMARY_FILE).read_bytes() == before
    assert MPIndex.load(tmp_path).n_summary == N_SUMMARY


@pytest.mark.parametrize("damage", ["truncated", "garbage", "not_a_list"])
def test_build_recovers_from_a_damaged_stored_page(tmp_path, fake_mp, damage):
    fake_mp.fail_on_page_request = 3
    with pytest.raises(MPError):
        MPIndex.build(fake_mp, tmp_path)
    bad_page = tmp_path / "mp" / (SUMMARY_FILE + ".parts") / "page_000001.json.gz"
    blob = bad_page.read_bytes()
    if damage == "truncated":
        bad_page.write_bytes(blob[: len(blob) // 2])
    elif damage == "garbage":                                      # valid gzip header, broken deflate stream
        bad_page.write_bytes(blob[:10] + bytes(len(blob) - 10))
    else:
        with gzip.open(bad_page, "wt") as fh:
            json.dump({"detail": "not a page"}, fh)
    fake_mp.fail_on_page_request = None
    with pytest.raises(MPIndexError, match="page_000001.json.gz .* was damaged"):
        MPIndex.build(fake_mp, tmp_path)
    assert not bad_page.exists() and not (tmp_path / "mp" / SUMMARY_FILE).exists()
    assert not (tmp_path / "mp" / (SUMMARY_FILE + ".tmp")).exists()
    fake_mp.page_requests.clear()
    built = MPIndex.build(fake_mp, tmp_path)                        # the next run fetches only that page again
    assert fake_mp.page_requests[0] == ("/materials/summary/", 1000, 1000)
    assert list(built.iter_rows()) == list(MPIndex.load(DATA).iter_rows())


def test_flatten_summary_document():
    doc = {"material_id": "mp-aaaabhvi", "symmetry": {"number": 225, "symbol": "Fm-3m", "crystal_system": "Cubic",
                                                     "point_group": "m-3m", "version": "2.7.0"},
           "database_IDs": {"icsd": ["icsd-52232", "icsd-41439", "icsd-x"], "pauling": ["sd_1"]}}
    row = index_module._flatten_summary(doc)
    assert row == {"material_id": "mp-aaaabhvi", "spacegroup_number": 225, "spacegroup_symbol": "Fm-3m",
                   "crystal_system": "Cubic", "point_group": "m-3m", "icsd_ids": [41439, 52232],
                   "other_database_IDs": {"pauling": ["sd_1"]}}
    assert index_module._flatten_summary({"material_id": "x", "symmetry": None, "database_IDs": None}) == {
        "material_id": "x", "spacegroup_number": None, "spacegroup_symbol": None, "crystal_system": None,
        "point_group": None, "icsd_ids": []}
    assert "symmetry" in doc, "the input document must not be modified"


# =====================================================================================  slow: the full cached index
@pytest.mark.slow
def test_full_index_counts_and_coverage(real_index):
    cache = real_cache_dir()
    for name, n in ((SUMMARY_FILE, real_index.n_summary), (THERMO_FILE, real_index.n_thermo)):
        meta = json.loads((cache / "mp" / (name + ".meta.json")).read_text())
        assert meta["rows_written"] == n and meta["db_version"] == real_index.db_version
    if real_index.db_version != DB_VERSION:
        pytest.skip(f"cached index is release {real_index.db_version}; the counts below are for {DB_VERSION}")
    assert (real_index.n_summary, real_index.n_thermo) == (154377, 152426)
    references = [c for c in real_index._thermo_by_chemsys if "-" not in c]
    assert len(references) == 88 and not real_index.has_reference("Yb")
    thermo_ids = set(real_index._thermo_by_id)
    without_thermo = [r for r in real_index.iter_rows() if r["material_id"] not in thermo_ids]
    assert len(without_thermo) == 1951
    assert sum(1 for r in without_thermo if r["nsites"] <= 50) == 1872
    assert sum(1 for r in without_thermo if r["theoretical"] is False) == 382
    assert len(real_index._summary_formula_map()) == 104734 and len(real_index._summary_by_chemsys) == 49573
    assert real_index.has_formula("NaCl") and real_index.has_formula("Yb2O3") and not real_index.has_formula("NaXe")
    assert len(real_index.formula_rows("NaCl")) == 3


@pytest.mark.slow
def test_full_index_template_pool(real_index):
    if real_index.db_version != DB_VERSION:
        pytest.skip(f"counts are for release {DB_VERSION}")
    # the research count (summary hull, any number of elements): 30,029
    by_summary = [r for r in real_index.iter_rows() if r["theoretical"] is False and r["energy_above_hull"] is not None
                  and r["energy_above_hull"] <= 0.05 and r["nsites"] <= 50]
    assert len(by_summary) == 30029
    rows = real_index.template_rows()
    assert len(rows) == 29782
    assert [r["material_id"] for r in rows] == sorted(r["material_id"] for r in rows)
    from umgen.config import DEFAULT_EXCLUDED_ELEMENTS
    filtered = real_index.template_rows(exclude_elements=DEFAULT_EXCLUDED_ELEMENTS)
    assert len(filtered) == 28221
    assert not any(set(r["chemsys"].split("-")) & set(DEFAULT_EXCLUDED_ELEMENTS) for r in filtered)


@pytest.mark.slow
def test_full_index_hulls_reproduce_mp_for_random_systems(real_index):
    rng = random.Random(1)
    systems = sorted(c for c in real_index._thermo_by_chemsys if 2 <= c.count("-") + 1 <= 5)
    worst, n_docs, n_nonzero = 0.0, 0, 0
    for chemsys in rng.sample(systems, 600):
        diagram = real_index.phase_diagram(chemsys.split("-"))
        by_id = {entry.name: entry for entry in diagram.all_entries}
        for row in real_index.thermo_rows(chemsys):
            mine = diagram.get_e_above_hull(by_id[row["material_id"]])
            worst = max(worst, abs(mine - row["energy_above_hull"]))
            assert (mine < 1e-8) == bool(row["is_stable"])
            n_docs += 1
            n_nonzero += row["energy_above_hull"] > 0
    print(f"\nhulls of 600 random systems: {n_docs} documents compared, {n_nonzero} above the hull, worst difference {worst:.1e}")
    assert n_docs > 1500 and n_nonzero > 1000
    assert worst < 1e-9


@pytest.mark.slow
def test_full_index_loads_fast_and_small():
    cache = real_cache_dir()
    if cache is None:
        pytest.skip("full Materials Project index not in the cache directory")
    if not Path("/proc/self/status").exists():
        pytest.skip("memory is read from /proc/self/status (Linux)")
    # A fresh interpreter, so that the numbers are not mixed with what this test process already holds.
    # VmHWM is the peak resident set of that interpreter (ru_maxrss would be inherited from this process).
    code = ("import json, sys, time\n"
            "def status(key):\n"
            "    with open('/proc/self/status') as fh:\n"
            "        return next(int(line.split()[1]) / 1024 for line in fh if line.startswith(key))\n"
            "from umgen.mp import MPIndex\n"
            "base = status('VmRSS')\n"
            "t = time.time(); index = MPIndex.load(sys.argv[1]); load = time.time() - t\n"
            "t = time.time(); index.has_formula('NaCl'); index.formula_thermo('NaCl'); formulas = time.time() - t\n"
            "print(json.dumps({'load_s': load, 'formula_s': formulas, 'peak_mb': status('VmHWM'),\n"
            "                  'index_mb': status('VmRSS') - base}))\n")
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", code, str(cache)], capture_output=True, text=True, check=True)
    stats = json.loads(out.stdout.strip().splitlines()[-1])
    print(f"\nfull index: load {stats['load_s']:.1f} s, formula maps {stats['formula_s']:.1f} s, "
          f"peak RSS {stats['peak_mb']:.0f} MB of which index {stats['index_mb']:.0f} MB")
    assert stats["load_s"] < 30 and stats["formula_s"] < 30, "contract: a few tens of seconds"
    assert stats["peak_mb"] < 1000 and stats["index_mb"] > 50, "contract: well under 2 GB"


# =====================================================================================  live: the real API
@pytest.fixture(scope="module")
def live_client():
    with MPClient() as client:
        yield client


@pytest.mark.live
def test_live_heartbeat_and_staleness(live_client, index):
    heartbeat = live_client.heartbeat()
    assert heartbeat["status"] == "OK" and heartbeat["db_version"] and heartbeat["version"]
    assert index.is_stale(live_client) == (heartbeat["db_version"] != DB_VERSION)


@pytest.mark.live
def test_live_summary_and_id_forms(live_client):
    docs = live_client.summary(["material_id", "formula_pretty", "nsites", "theoretical"], formula="NaCl")
    by_id = {d["material_id"]: d for d in docs}
    assert "mp-aaaabhvi" in by_id and by_id["mp-aaaabhvi"]["formula_pretty"] == "NaCl"     # ids come back as AlphaIDs
    assert by_id["mp-aaaabhvi"]["nsites"] == 2 and by_id["mp-aaaabhvi"]["theoretical"] is False
    legacy = live_client.summary(["material_id"], formula="NaCl", id_format="legacy")
    assert "mp-22862" in {d["material_id"] for d in legacy}
    assert {to_alpha(d["material_id"]) for d in legacy} == set(by_id)


@pytest.mark.live
def test_live_structures_in_both_id_forms(live_client):
    from pymatgen.core import Structure

    out = live_client.structures(["mp-22862", "mp-aaaaaaft", "mp-99999999"])
    assert set(out) == {"mp-22862", "mp-aaaaaaft"}
    assert Structure.from_dict(out["mp-22862"]).composition.reduced_formula == "NaCl"
    assert Structure.from_dict(out["mp-aaaaaaft"]).composition.reduced_formula == "Si"


@pytest.mark.live
def test_live_thermo_chemsys_one_request_and_hull(live_client, index):
    before = live_client.n_requests
    docs = live_client.thermo_chemsys(["Li", "Fe", "O"])
    assert live_client.n_requests - before == 1
    assert len(docs) > 300 and {d["thermo_type"] for d in docs} == {"GGA_GGA+U"}       # the '+' survived the URL
    assert {d["chemsys"] for d in docs} == {"Fe", "Li", "O", "Fe-Li", "Fe-O", "Li-O", "Fe-Li-O"}
    hull = MPIndex.from_rows([], docs, db_version="live")
    diagram = hull.phase_diagram(["Li", "Fe", "O"])
    by_id = {entry.name: entry for entry in diagram.all_entries}
    worst = max(abs(diagram.get_e_above_hull(by_id[d["material_id"]]) - d["energy_above_hull"]) for d in docs)
    assert worst < 1e-9
    if not index.is_stale(live_client):                                               # same release as the fixture
        local = [row for sub in subsystems(["Li", "Fe", "O"]) for row in index.thermo_rows(sub)]
        assert len(local) == len(docs) == 378
        live = {d["material_id"]: d for d in docs}
        assert all(live[row["material_id"]]["energy_per_atom"] == row["energy_per_atom"] for row in local)


@pytest.mark.live
def test_live_paging_returns_every_document_once(live_client):
    params = {"chemsys": ",".join(subsystems(["Li", "Fe", "O"])), "thermo_types": "GGA_GGA+U", "_fields": "material_id"}
    before = live_client.n_requests
    paged = live_client.get_all("/materials/thermo/", params, page_size=100)
    n_requests = live_client.n_requests - before
    single = live_client.get_all("/materials/thermo/", params)
    assert [d["material_id"] for d in paged] == [d["material_id"] for d in single]
    assert len({d["material_id"] for d in paged}) == len(paged) > 300
    assert n_requests == (len(paged) + 99) // 100


@pytest.mark.live
def test_live_unknown_parameter_is_an_error(live_client):
    before = live_client.n_requests
    with pytest.raises(MPError, match="HTTP 400.*cannot be used: elements"):
        live_client.get_all("/materials/thermo/", {"chemsys": "Li-O", "thermo_types": "GGA_GGA+U", "elements": "Fe"})
    assert live_client.n_requests - before == 1                                        # not retried
    with pytest.raises(MPError, match="redirect"):
        live_client._request("GET", "/materials/summary", {"formula": "NaCl", "_fields": "material_id", "_limit": 5})


@pytest.mark.live
def test_live_find_structure(live_client):
    from pymatgen.core import Lattice, Structure

    nacl = Structure.from_spacegroup("Fm-3m", Lattice.cubic(5.64), ["Cl", "Na"], [[0.5, 0.5, 0.5], [0, 0, 0]])
    hits = live_client.find_structure(nacl)                       # sites deliberately in the "wrong" order
    assert hits and hits[0]["material_id"] == "mp-aaaabhvi"
    assert hits[0]["normalized_rms_displacement"] == pytest.approx(0.0, abs=1e-6)
    fictional = Structure.from_spacegroup("Fm-3m", Lattice.cubic(6.0), ["Na", "Xe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    assert live_client.find_structure(fictional) == []


@pytest.mark.live
def test_live_paged_download_with_integrity_check(live_client, tmp_path, index):
    """The download routine of MPIndex.build, on a query small enough for a test (4 pages of 100)."""
    spec = index_module._IndexSpec("thermo", THERMO_FILE, "/materials/thermo/",
                                   {"chemsys": ",".join(subsystems(["Li", "Fe", "O"])), "thermo_types": "GGA_GGA+U",
                                    "_fields": ",".join(client_module.THERMO_FIELDS)})
    out = tmp_path / THERMO_FILE
    progress: list[tuple[str, int, int]] = []
    heartbeat = live_client.heartbeat()
    meta = index_module._download(live_client, spec, out, heartbeat, False, lambda *a: progress.append(a), page_size=100)
    rows = read_jsonl(out)
    assert meta["rows_written"] == len(rows) == meta["total_doc_reported"] == meta["unique_material_ids"] > 300
    assert meta["db_version"] == heartbeat["db_version"] and meta["complete"] is True
    assert meta["pages"]["total"] == (len(rows) + 99) // 100 and progress[-1] == ("thermo", len(rows), len(rows))
    assert json.loads((tmp_path / (THERMO_FILE + ".meta.json")).read_text()) == meta
    hull = MPIndex.from_rows([], rows, db_version=meta["db_version"])
    assert hull.thermo_rows("Fe-Li-O") and hull.has_reference("Li")
    if not index.is_stale(live_client):
        assert {r["material_id"] for r in rows} == {row["material_id"] for sub in subsystems(["Li", "Fe", "O"])
                                                   for row in index.thermo_rows(sub)}


@pytest.mark.live
@pytest.mark.slow
def test_live_full_build_matches_cached_index(live_client, tmp_path):
    """Full download of both indexes (313 requests, 252 s when measured). Opt in with UMGEN_TEST_FULL_INDEX=1."""
    if os.environ.get("UMGEN_TEST_FULL_INDEX") != "1":
        pytest.skip("set UMGEN_TEST_FULL_INDEX=1 to download the complete index (about 315 requests, 4 minutes)")
    started = time.time()
    before = live_client.n_requests
    built = MPIndex.build(live_client, tmp_path)
    print(f"\nfull build: {built!r}, {live_client.n_requests - before} requests, {time.time() - started:.0f} s, "
          f"{live_client.n_retries} retries")
    assert built.n_summary > 150000 and built.n_thermo > 150000
    assert not built.is_stale(live_client)
    cache = real_cache_dir()
    if cache is not None:
        cached = MPIndex.load(cache)
        if cached.db_version == built.db_version:
            assert (built.n_summary, built.n_thermo) == (cached.n_summary, cached.n_thermo)
            assert list(built.iter_rows()) == list(cached.iter_rows())
            assert built._thermo == cached._thermo
