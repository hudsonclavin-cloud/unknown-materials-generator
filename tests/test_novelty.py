"""Novelty cascade: formula normalisation, the source clients and the verdict logic.

Offline tests replay responses recorded from the real services on 2026-12-14 (``tests/data/novelty``,
see the README there) through a fake ``requests`` session, and compare the outcome with the hit table
measured by the research (``hit_table.json``). NEMAD rows may not be redistributed, so the NEMAD
responses used offline are invented rows with the real column names. Live tests repeat the hit table
against the real services (about 0.004 USD of OpenAlex budget per run).
"""
from __future__ import annotations

import json
import re
from datetime import timedelta
from pathlib import Path
from urllib.parse import urlsplit

import pytest
import requests
from pymatgen.core import Composition, Lattice, Structure

from umgen.config import NOVELTY_SOURCES, USER_AGENT, default_cache_dir
from umgen.novelty import cascade, normalize, sources
from umgen.novelty.cascade import NOT_REACHABLE, NoveltyChecker, decide_verdict, evidence_level
from umgen.types import VERDICTS, Candidate

DATA = Path(__file__).parent / "data" / "novelty"
RECORD_KEYS = {"status", "count", "detail", "ids", "extra"}
NOVELTY_KEYS = {"verdict", "in_mp", "sources", "analogs", "flags", "checked_at"}
KNOWN = ("LiFePO4", "Li3YCl6", "Cs2AgBiBr6", "SrTiO3", "Li10GeP2S12", "MgB2", "CuInSe2", "LaFeAsO")


@pytest.fixture(scope="module")
def hit_table() -> dict:
    return json.loads((DATA / "hit_table.json").read_text())


@pytest.fixture(scope="module")
def recorded() -> dict:
    databases = json.loads((DATA / "recorded_databases.json").read_text())
    databases["openalex"] = json.loads((DATA / "recorded_openalex.json").read_text())
    return databases


# ------------------------------------------------------------------------------------- fake transport
class FakeResponse:
    def __init__(self, status: int = 200, payload=None, headers: dict | None = None, not_json: bool = False):
        self.status_code = status
        self.headers = headers or {}
        self._payload = payload
        self._not_json = not_json

    def json(self):
        if self._not_json:
            raise ValueError("no JSON")
        return self._payload


#: Invented NEMAD rows (real column names, made-up values and DOIs): table -> chemical system -> rows.
NEMAD_ROWS = {
    "superconductor": {
        "As-Fe-La-O": [
            {"Material_Name": "LaFeAsO", "DOI": "10.0000/invented.1", "Experimental": True,
             "Superconducting_Transition_Temperature": "26 K", "Space_Group": "P4/nmm"},
            {"Material_Name": "LaOFeAs", "DOI": "10.0000/invented.2", "Experimental": False,
             "Superconducting_Transition_Temperature": "SECRET-VALUE"},
            {"Material_Name": "La2Fe2As2O2", "DOI": "10.0000/invented.2", "Experimental": True},
            {"Material_Name": "Bulk LaFeAsO", "DOI": None, "Experimental": False},
            {"Material_Name": "LaFeAsO0.85", "DOI": "10.0000/invented.3", "Experimental": True},   # 0.029 away
            {"Material_Name": "LaFeAsO−δ", "DOI": "10.0000/invented.4", "Experimental": False},
            {"Material_Name": "La(O,F)FeAs thin film", "DOI": "10.0000/invented.5", "Experimental": True},
            {"Material_Name": "LaFe2As2O", "DOI": "10.0000/invented.6", "Experimental": True},     # other compound
            {"Material_Name": None, "DOI": "10.0000/invented.7", "Experimental": True},
        ],
        "B-Mg": [
            {"Material_Name": "MgB₂", "DOI": "10.0000/invented.8", "Experimental": True},
            {"Material_Name": "MgB2 + 1 wt.% starch", "DOI": "10.0000/invented.9", "Experimental": False},
            {"Material_Name": "MgB4", "DOI": "10.0000/invented.10", "Experimental": True},
        ],
    },
    "magnetic": {
        "As-Fe-La-O": [{"Material_Name": "LaFeAsO", "DOI": "10.0000/invented.11", "Experimental": False,
                        "Neel(Tn)": "137 K"}],
    },
}


class FakeSession:
    """Answers like the five services, from the recorded fixtures. ``plan[host]`` queues failures first."""

    def __init__(self, recorded: dict, budget: float = 0.8):
        self.recorded = recorded
        self.budget = budget
        self.calls: list[tuple[str, dict]] = []
        self.plan: dict[str, list] = {}
        self.always: dict[str, object] = {}
        self._next: dict[str, tuple[str, int]] = {}
        for chemsys, pages in recorded["alexandria"].items():
            for i, page in enumerate(pages):
                if page["links"]["next"]:
                    self._next[page["links"]["next"]] = (chemsys, i + 1)

    def hosts(self) -> list[str]:
        return [urlsplit(url).netloc for url, _ in self.calls]

    def count(self, host: str) -> int:
        return self.hosts().count(host)

    def get(self, url, params=None, timeout=None, allow_redirects=True):
        assert timeout is not None, "every request needs an explicit timeout"
        assert allow_redirects is False
        self.calls.append((url, dict(params or {})))
        host = urlsplit(url).netloc
        queued = self.plan.get(host)
        outcome = queued.pop(0) if queued else self.always.get(host)
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, FakeResponse):
            return outcome
        return getattr(self, "_" + host.split(".")[-2])(url, dict(params or {}))

    # one method per registered domain: rub.de, crystallography.net, nemad.org, nih.gov, openalex.org
    def _rub(self, url, params):
        if "filter" in params:
            symbols = re.findall(r'"([A-Z][a-z]?)"', params["filter"])
            assert f"nelements={len(symbols)}" in params["filter"] and "HAS ALL" in params["filter"]
            assert params["page_limit"] == 500
            chemsys, page = "-".join(sorted(symbols)), 0
        else:
            chemsys, page = self._next[url]
        pages = self.recorded["alexandria"].get(chemsys)
        if pages is None:
            return FakeResponse(200, {"data": [], "meta": {"data_returned": 0, "more_data_available": False},
                                      "links": {"next": None}})
        return FakeResponse(200, pages[page])

    def _crystallography(self, url, params):
        n = int(params["strictmin"])
        assert params["strictmax"] == n and params["format"] == "json"
        chemsys = "-".join(sorted(params[f"el{i}"] for i in range(1, n + 1)))
        return FakeResponse(200, self.recorded["cod"].get(chemsys, []))

    def _nemad(self, url, params):
        table = url.rsplit("search_", 1)[1]
        assert params["limit"] == -1
        chemsys = "-".join(sorted(params["elements"].split(",")))
        return FakeResponse(200, NEMAD_ROWS.get(table, {}).get(chemsys, []))

    def _nih(self, url, params):
        formula = url.split("/fastformula/")[1].split("/")[0]
        rec = self.recorded["pubchem"].get(formula)
        if rec is None:
            return FakeResponse(404, {"Fault": {"Code": "PUGREST.NotFound", "Message": "Search returned no hits"}})
        return FakeResponse(rec["status"], rec["json"])

    def _openalex(self, url, params):
        if url.endswith("/rate-limit"):
            return FakeResponse(200, {"rate_limit": {"daily_budget_usd": 1, "daily_remaining_usd": self.budget}})
        assert params["filter"].endswith(",type:!dataset") and params["per-page"] == 25
        first = params["filter"].split(":", 1)[1].split("|")[0].split(",")[0]
        self.budget = round(self.budget - 0.001, 4)
        headers = {"X-Ratelimit-Cost-Usd": "0.001", "X-Ratelimit-Remaining-Usd": str(self.budget)}
        rec = self.recorded["openalex"].get(first)
        if rec is None:
            return FakeResponse(200, {"meta": {"count": 0}, "results": []}, headers)
        return FakeResponse(rec["status"], rec["json"], headers)


class FakeIndex:
    """The four methods of ``MPIndex`` the checker uses, over a handful of rows."""

    db_version = "fixture-1"

    def __init__(self, rows=()):
        self.rows = [dict(r) for r in rows]

    @staticmethod
    def _key(formula: str) -> str:
        return Composition(formula).reduced_formula

    def has_formula(self, reduced_formula):
        return bool(self.formula_rows(reduced_formula))

    def formula_rows(self, reduced_formula):
        return [r for r in self.rows if self._key(r["formula_pretty"]) == self._key(reduced_formula)]

    def chemsys_rows(self, chemsys):
        key = "-".join(sorted(chemsys.split("-")))
        return [r for r in self.rows if r["chemsys"] == key]

    def iter_rows(self):
        return iter(self.rows)


MP_ROWS = [
    {"material_id": "mp-763", "formula_pretty": "MgB2", "chemsys": "B-Mg", "theoretical": False, "energy_above_hull": 0.0},
    {"material_id": "mp-1000763", "formula_pretty": "MgB2", "chemsys": "B-Mg", "theoretical": True, "energy_above_hull": 0.31},
    {"material_id": "mp-365", "formula_pretty": "MgB4", "chemsys": "B-Mg", "theoretical": False, "energy_above_hull": 0.0},
    {"material_id": "mp-900001", "formula_pretty": "Li3ErCl6", "chemsys": "Cl-Er-Li", "theoretical": True, "energy_above_hull": 0.012},
    {"material_id": "mp-900002", "formula_pretty": "Rb3YI6", "chemsys": "I-Rb-Y", "theoretical": True, "energy_above_hull": None},
    {"material_id": "mp-900003", "formula_pretty": "Rb5(TmI4)3", "chemsys": "I-Rb-Tm", "theoretical": True, "energy_above_hull": 0.02},
    {"material_id": "mp-900004", "formula_pretty": "RbTmI3", "chemsys": "I-Rb-Tm", "theoretical": True, "energy_above_hull": 0.0},
    {"material_id": "mp-900005", "formula_pretty": "BaZrO3", "chemsys": "Ba-O-Zr", "theoretical": False, "energy_above_hull": 0.0},
]


@pytest.fixture(autouse=True)
def no_waiting(request, monkeypatch):
    """Offline tests must not sleep and must not reach the network through the shared session."""
    if request.node.get_closest_marker("live"):
        return None
    slept: list[float] = []
    monkeypatch.setattr(sources, "_sleep", slept.append)
    monkeypatch.setattr(sources, "_last_request", {})

    def forbidden():
        raise AssertionError("offline test tried to use the real network session")

    monkeypatch.setattr(sources, "get_session", forbidden)
    return slept


@pytest.fixture
def session(recorded):
    return FakeSession(recorded)


def make_checker(tmp_path, session, rows=(), **kwargs) -> NoveltyChecker:
    return NoveltyChecker(FakeIndex(rows), tmp_path, session=session, **kwargs)


def statuses(result: dict) -> dict[str, str]:
    return {name: record["status"] for name, record in result["sources"].items()}


# ====================================================================================== normalisation
def test_optimade_reduced_matches_the_queries_that_worked(hit_table):
    for formula, row in hit_table.items():
        assert normalize.optimade_reduced(formula) == row["optimade_formula"]
    assert normalize.optimade_reduced("Li6Y2Cl12") == "Cl6Li3Y"            # unreduced input
    assert normalize.optimade_reduced("InCuSe2") == "CuInSe2"              # pymatgen's reduced_formula as input
    assert normalize.optimade_reduced("Li10Ge(PS6)2") == "GeLi10P2S12"
    assert normalize.optimade_reduced(Composition({"Fe2+": 1, "O2-": 1})) == "FeO"


def test_hill_spaced_matches_the_cod_queries(hit_table):
    for formula, row in hit_table.items():
        assert normalize.hill_spaced(formula) == row["hill_spaced"]
    assert normalize.hill_spaced("Li3YCl6") == "Cl6 Li3 Y"
    assert normalize.hill_spaced("CaCO3") == "C Ca O3"                     # carbon first
    assert normalize.hill_spaced("NaHCO3") == "C H Na O3"                  # then hydrogen
    assert normalize.hill_spaced("LiOH") == "H Li O"                       # no carbon: alphabetical
    assert normalize.hill_spaced("SiC") == "C Si"


@pytest.mark.parametrize("formula", KNOWN)
def test_iupac_compact_reproduces_the_literature_spelling(formula):
    assert normalize.iupac_compact(formula) == formula


@pytest.mark.parametrize("variant, literature", [
    ("InCuSe2", "CuInSe2"), ("Li10Ge(PS6)2", "Li10GeP2S12"), ("LaOFeAs", "LaFeAsO"), ("AsFeLaO", "LaFeAsO"),
    ("Cl6Li3Y", "Li3YCl6"), ("YLi3Cl6", "Li3YCl6"), ("B2Mg", "MgB2"), ("O3SrTi", "SrTiO3"),
])
def test_order_variants_normalise_to_one_spelling(variant, literature):
    """The pitfalls: pymatgen writes InCuSe2 and Li10Ge(PS6)2, papers write LaOFeAs as well as LaFeAsO."""
    assert normalize.iupac_compact(variant) == literature
    assert normalize.optimade_reduced(variant) == normalize.optimade_reduced(literature)
    assert normalize.same_composition(variant, literature)
    assert normalize.composition_distance(variant, literature) == pytest.approx(0.0, abs=1e-12)


def test_pymatgen_reduced_formula_is_not_the_literature_spelling():
    """Why reduced_formula alone must not be searched (pymatgen 2026.10)."""
    assert Composition("CuInSe2").reduced_formula == "InCuSe2"
    assert Composition("Li10GeP2S12").reduced_formula == "Li10Ge(PS6)2"


def test_search_variants_reproduce_the_openalex_queries(hit_table):
    for formula, row in hit_table.items():
        query = "title_and_abstract.search:" + "|".join(normalize.search_variants(formula)) + ",type:!dataset"
        assert query == row["openalex_query"], formula
    assert normalize.search_variants("CuInSe2") == ["CuInSe2", "InCuSe2"]
    assert normalize.search_variants("LaOFeAs") == ["LaFeAsO", "AsFeLaO"]
    variants = normalize.search_variants("Li10Ge(PS6)2")
    assert variants == ["Li10GeP2S12", "GeLi10P2S12"]
    assert all("(" not in v for v in variants)                             # parentheses are tokenised into noise


def test_fractions_and_distance():
    assert normalize.fractions("LaFeAsO") == {"La": 0.25, "Fe": 0.25, "As": 0.25, "O": 0.25}
    assert sum(normalize.fractions("Li10GeP2S12").values()) == pytest.approx(1.0)
    assert normalize.composition_distance("LaFeAsO", "LaFeAsO0.85") == pytest.approx(0.029, abs=5e-4)
    assert normalize.composition_distance("CuInSe2", "Cu0.98In0.98Se2") == pytest.approx(0.00505, abs=1e-5)
    assert normalize.composition_distance("NaCl", "KCl") == pytest.approx(0.5)     # missing element counts as zero
    assert normalize.composition_distance("MgB2", "MgB2") == 0.0


def test_same_composition_tolerance():
    assert normalize.same_composition("LaFeAsO", "As2 Fe2 La2 O2".replace(" ", ""))
    assert normalize.same_composition("CuInSe2", "Cu0.98In0.98Se2")
    assert normalize.same_composition("CuInSe2", "Cu0.978InSe1.988")
    assert not normalize.same_composition("LaFeAsO", "LaFeAsO0.85")               # 0.029 > 0.02
    assert normalize.same_composition("LaFeAsO", "LaFeAsO0.85", tol=0.05)
    assert not normalize.same_composition("NaCl", "KCl", tol=1.0)                 # different elements never match
    assert not normalize.same_composition("SrTiO3", "SrTiO2.8", tol=0.005)


@pytest.mark.parametrize("name, expected", [
    ("- Fe Li O4 P -", "LiFePO4"), ("- As2 Fe2 La2 O2 -", "LaFeAsO"), ("- C Ca O3 -", "CaCO3"),
    ("MgB₂", "MgB2"), ("Bulk MgB2", "MgB2"), ("MgB2 + 1 wt.% starch", "MgB2"), ("SrTiO3 (doped)", "SrTiO3"),
    ("SrTiO3−δ", "SrTiO3"), ("n-doped SrTiO3", "SrTiO3"), ("LaOFeAs", "LaFeAsO"), ("(LaFeAsO)", "LaFeAsO"),
])
def test_parse_loose_reads_database_names(name, expected):
    parsed = normalize.parse_loose(name)
    assert parsed is not None and normalize.same_composition(parsed, expected, tol=1e-9)


def test_parse_loose_keeps_occupancies_and_rejects_text():
    parsed = normalize.parse_loose("- Cu0.98 In0.98 Se2 -")
    assert parsed["Cu"] == pytest.approx(0.98) and parsed["Se"] == pytest.approx(2.0)
    for junk in (None, "", "   ", "thin film on glass", "La(O,F)FeAs", "Xx2Zz", "-"):
        assert normalize.parse_loose(junk) is None


# ========================================================================================== transport
def test_get_session_carries_the_project_user_agent(monkeypatch):
    monkeypatch.undo()                       # the real factory; nothing is sent
    monkeypatch.setattr(sources, "_shared_session", None)
    shared = sources.get_session()
    assert shared.headers["User-Agent"] == USER_AGENT
    assert sources.get_session() is shared
    assert "@" not in USER_AGENT             # no email address in any request


def test_requests_are_spaced_per_host(session, no_waiting):
    sources.pubchem("MgB2", session=session)
    sources.pubchem("CuInSe2", session=session)
    assert len(no_waiting) == 1 and 0 < no_waiting[0] <= sources.MIN_INTERVAL["pubchem"]


def test_transport_errors_are_retried_then_reported_as_error(session, no_waiting):
    host = "pubchem.ncbi.nlm.nih.gov"
    session.plan[host] = [requests.exceptions.ProxyError("proxy down")]
    assert sources.pubchem("MgB2", session=session)["status"] == "hit"            # second attempt succeeds
    assert session.count(host) == 2
    session.always[host] = requests.exceptions.ConnectTimeout("no route")
    record = sources.pubchem("MgB2", session=session)
    assert record["status"] == "error" and record["extra"]["transient"] is True
    assert "ConnectTimeout after 3 attempts" in record["detail"]
    assert session.count(host) == 2 + 1 + sources.MAX_RETRIES
    assert [s for s in no_waiting if s >= sources.BACKOFF_SECONDS][-2:] == [2.0, 4.0]   # exponential back-off


def test_retry_only_on_429_and_5xx(session):
    host = "pubchem.ncbi.nlm.nih.gov"
    session.plan[host] = [FakeResponse(503, {}), FakeResponse(429, {}, {"Retry-After": "1"})]
    assert sources.pubchem("MgB2", session=session)["status"] == "hit"
    assert session.count(host) == 3
    session.always[host] = FakeResponse(400, {"Fault": {"Code": "PUGREST.BadRequest"}})
    record = sources.pubchem("MgB2", session=session)
    assert record["status"] == "error" and "HTTP 400" in record["detail"]
    assert "transient" not in record["extra"]
    assert session.count(host) == 4                                               # a 400 is not retried


@pytest.mark.parametrize("header, waits", [
    ("7", [7.0, 7.0]),                                    # the server's wish
    ("900", [30.0, 30.0]),                                # capped
    ("0", [2.0, 4.0]), ("-5", [2.0, 4.0]), ("nan", [2.0, 4.0]), ("inf", [2.0, 4.0]),
    ("Wed, 21 Oct 2026 07:28:00 GMT", [2.0, 4.0]),        # a date: fall back to the own back-off
])
def test_retry_after_header_cannot_break_the_back_off(session, no_waiting, header, waits):
    host = "pubchem.ncbi.nlm.nih.gov"
    session.always[host] = FakeResponse(429, {}, {"Retry-After": header})
    record = sources.pubchem("MgB2", session=session)
    assert record["status"] == "error" and record["extra"]["transient"] is True and "HTTP 429" in record["detail"]
    assert [s for s in no_waiting if s >= sources.BACKOFF_SECONDS] == waits


# ========================================================================================= Alexandria
def test_alexandria_system_follows_pages(session):
    record = sources.alexandria_system(["Li", "Y", "Cl"], session=session)
    assert set(record) == RECORD_KEYS
    assert record["status"] == "hit" and record["count"] == 88                    # research: 88 entries
    assert len({row["formula"] for row in record["extra"]["rows"]}) == 23         # research: 23 formulas
    assert record["extra"]["pages"] == 2 and record["extra"]["chemsys"] == "Cl-Li-Y"
    first, second = session.calls
    assert first[1]["filter"] == 'elements HAS ALL "Cl","Li","Y" AND nelements=3'
    assert set(first[1]["response_fields"].split(",")) >= {"chemical_formula_reduced", "_alexandria_hull_distance",
                                                         "_alexandria_space_group", "_alexandria_formation_energy_per_atom"}
    assert "page_offset=50" in second[0] and second[1] == {}                      # the server's own next link
    row = record["extra"]["rows"][0]
    assert set(row) == {"id", "formula", "spg", "e_hull", "e_form", "nsites"}
    assert all(normalize.optimade_reduced(r["formula"]) == r["formula"] for r in record["extra"]["rows"])


def test_alexandria_match_reproduces_the_research_numbers(session, hit_table):
    system = sources.alexandria_system(["Cl", "Li", "Y"], session=session)
    record = sources.alexandria_match("Li3YCl6", system)
    assert set(record) == RECORD_KEYS
    assert record["status"] == "hit" and record["count"] == hit_table["Li3YCl6"]["alexandria"] == 3
    assert record["ids"] == ["agm003579841", "agm005962839", "agm070953623"]      # by rising hull distance
    assert record["extra"]["alexandria_hull_distance"] == pytest.approx(0.0543, abs=1e-4)
    assert record["extra"]["min_hull_distance"] == record["extra"]["alexandria_hull_distance"]
    assert [e["spg"] for e in record["extra"]["entries"]] == [14, 148, 212]
    assert "rows" not in record["extra"]
    for spelling in ("YLi3Cl6", "Cl6Li3Y", "Li6Y2Cl12"):                          # order and reduction do not matter
        assert sources.alexandria_match(spelling, system)["count"] == 3
    miss = sources.alexandria_match("Li3YCl5", system)
    assert miss["status"] == "miss" and miss["count"] == 0 and miss["extra"]["n_system"] == 88


@pytest.mark.parametrize("formula", ["MgB2", "CuInSe2", "LaFeAsO", "Rb3TmI6", "KHfPdTe3", "K5Hf2PdTe7", "Cs7Ta3Se2F9"])
def test_alexandria_hit_table(session, hit_table, formula):
    elements = [el.symbol for el in Composition(formula)]
    record = sources.alexandria_match(formula, sources.alexandria_system(elements, session=session))
    expected = hit_table[formula]
    assert record["count"] == expected["alexandria"]
    assert record["status"] == ("hit" if expected["alexandria"] else "miss")
    if expected["alexandria"]:
        assert record["ids"][0] == expected["alexandria_best_id"]
        assert record["extra"]["alexandria_hull_distance"] == pytest.approx(expected["alexandria_min_hull_distance"], abs=1e-6)


def test_alexandria_incomplete_listing_is_an_error(session, recorded):
    pages = recorded["alexandria"]["Cl-Li-Y"]
    cut = {**pages[0], "links": {"next": None}, "meta": {**pages[0]["meta"], "more_data_available": False}}
    session.plan["alexandria.icams.rub.de"] = [FakeResponse(200, cut)]
    record = sources.alexandria_system(["Li", "Y", "Cl"], session=session)
    assert record["status"] == "error" and "50 of 88" in record["detail"]         # never a silently short list
    announced = {**pages[0], "links": {"next": None}}
    session.plan["alexandria.icams.rub.de"] = [FakeResponse(200, announced)]
    assert sources.alexandria_system(["Li", "Y", "Cl"], session=session)["status"] == "error"


def test_alexandria_never_follows_a_link_to_another_host(session, recorded):
    page = {**recorded["alexandria"]["Cl-Li-Y"][0], "links": {"next": "https://example.org/pbe/v1/structures?page_offset=50"}}
    session.plan["alexandria.icams.rub.de"] = [FakeResponse(200, page)]
    record = sources.alexandria_system(["Li", "Y", "Cl"], session=session)
    assert record["status"] == "error" and "another host" in record["detail"]
    assert session.hosts() == ["alexandria.icams.rub.de"]


def test_alexandria_server_errors_are_errors_not_misses(session):
    host = "alexandria.icams.rub.de"
    session.always[host] = FakeResponse(500, {"errors": [{"detail": "statement timeout"}]})
    system = sources.alexandria_system(["Li", "Y", "Cl"], session=session)
    assert system["status"] == "error" and "HTTP 500" in system["detail"] and system["extra"]["transient"]
    assert session.count(host) == 1 + sources.MAX_RETRIES
    match = sources.alexandria_match("Li3YCl6", system)
    assert match["status"] == "error" and match["count"] == 0
    session.always[host] = FakeResponse(200, not_json=True)
    assert sources.alexandria_system(["Li", "Y", "Cl"], session=session)["status"] == "error"
    assert sources.alexandria_system(["not an element"], session=session)["status"] == "error"


# ================================================================================================ COD
@pytest.mark.parametrize("formula, n_system", [("LaFeAsO", 2), ("CuInSe2", 21), ("Li3YCl6", 1), ("MgB2", 8),
                                               ("Rb3TmI6", 2), ("K5Hf2PdTe7", 0)])
def test_cod_composition_match_reproduces_the_hit_table(session, hit_table, formula, n_system):
    elements = [el.symbol for el in Composition(formula)]
    system = sources.cod_system(elements, session=session)
    assert system["count"] == n_system and set(system) == RECORD_KEYS
    record = sources.cod_match(formula, system, tol=0.02)
    assert set(record) == RECORD_KEYS
    assert record["count"] == hit_table[formula]["cod"]
    assert record["status"] == ("hit" if hit_table[formula]["cod"] else "miss")
    assert record["extra"]["n_system"] == n_system and len(record["ids"]) == record["count"]


def test_cod_matches_unreduced_and_partial_occupancy_entries(session):
    """The exact-formula search finds 5 CuInSe2 entries; fractions find 10 (research)."""
    system = sources.cod_system(["Cu", "In", "Se"], session=session)
    params = session.calls[0][1]
    assert {params["el1"], params["el2"], params["el3"]} == {"Cu", "In", "Se"}
    assert params["strictmin"] == params["strictmax"] == 3
    record = sources.cod_match("InCuSe2", system)
    formulas = {entry["formula"] for entry in record["extra"]["entries"]}
    assert {"Cu In Se2", "Cu0.98 In0.98 Se2", "Cu0.978 In Se1.988", "Cu0.5 In0.5 Se"} <= formulas
    assert sum(1 for row in system["extra"]["rows"] if row["formula"] == "Cu In Se2") == 5
    assert sources.cod_match("CuInSe2", system, tol=0.001)["count"] == 6          # only the exact fractions
    assert "1540093" not in record["ids"]                                         # Cu0.79 In0.78 Se1.8: 0.034 away


def test_cod_failures_are_errors_not_misses(session):
    host = "www.crystallography.net"
    session.always[host] = requests.exceptions.ProxyError("Unable to connect to proxy")   # seen once in the research
    system = sources.cod_system(["La", "Fe", "As", "O"], session=session)
    assert system["status"] == "error" and system["extra"]["transient"]
    assert sources.cod_match("LaFeAsO", system)["status"] == "error"
    session.always[host] = FakeResponse(200, not_json=True)
    assert sources.cod_system(["La", "Fe", "As", "O"], session=session)["status"] == "error"
    session.always[host] = FakeResponse(200, {"error": "bad query"})
    assert sources.cod_system(["La", "Fe", "As", "O"], session=session)["status"] == "error"
    session.always[host] = FakeResponse(404, [])
    assert sources.cod_system(["La", "Fe", "As", "O"], session=session)["status"] == "error"
    nine = ["H", "C", "N", "O", "F", "P", "S", "Cl", "Br"]
    calls = len(session.calls)
    assert sources.cod_system(nine, session=session)["status"] == "skipped"       # el1..el8 only
    assert len(session.calls) == calls


# ============================================================================================== NEMAD
def test_nemad_counts_by_composition_not_by_name(session):
    record = sources.nemad("LaFeAsO", session=session)
    assert set(record) == RECORD_KEYS
    # LaFeAsO, LaOFeAs, La2Fe2As2O2, "Bulk LaFeAsO", "LaFeAsO-delta" in one table, LaFeAsO in another
    assert record["status"] == "hit" and record["count"] == 6
    assert record["extra"]["n_experimental"] == 2
    assert record["extra"]["n_near"] == 1                                         # LaFeAsO0.85
    assert record["extra"]["tables"]["superconductor"] == {"n_system": 9, "n_match": 5, "n_experimental": 2, "n_near": 1}
    assert record["extra"]["tables"]["thermoelectric"]["n_system"] == 0
    assert record["ids"] == ["10.0000/invented.1", "10.0000/invented.11", "10.0000/invented.2", "10.0000/invented.4"]
    assert session.count("api.nemad.org") == 4
    urls = [url for url, _ in session.calls]
    assert urls == [f"https://api.nemad.org/materials/search_{t}" for t in sources.NEMAD_TABLES]
    assert all(params["elements"] == "As,Fe,La,O" for _, params in session.calls)
    assert sources.nemad("LaOFeAs", session=session)["count"] == 6                # element order is irrelevant
    assert sources.nemad("MgB2", session=session)["count"] == 2                   # unicode subscript, free text
    miss = sources.nemad("K5Hf2PdTe7", session=session)
    assert miss["status"] == "miss" and miss["count"] == 0 and miss["ids"] == []


def test_nemad_record_holds_no_rows(session):
    """Terms of use: no redistribution. Only counts and DOIs may leave the function."""
    text = json.dumps(sources.nemad("LaFeAsO", session=session))
    for forbidden in ("Material_Name", "SECRET-VALUE", "26 K", "137 K", "P4/nmm", "Bulk", "LaOFeAs"):
        assert forbidden not in text


def test_nemad_unread_table_cannot_support_a_miss(session):
    host = "api.nemad.org"
    session.plan[host] = [FakeResponse(400, {"detail": "Invalid elements: Xx"})]  # first table fails, not retried
    record = sources.nemad("K5Hf2PdTe7", session=session)
    assert record["status"] == "error" and "magnetic" in record["detail"] and "HTTP 400" in record["detail"]
    assert "transient" not in record["extra"]
    assert session.count(host) == 4
    session.plan[host] = [FakeResponse(400, {})]
    assert sources.nemad("LaFeAsO", session=session)["status"] == "hit"           # a hit elsewhere still counts
    session.plan.clear()
    session.always[host] = requests.exceptions.ReadTimeout("slow")
    record = sources.nemad("LaFeAsO", session=session)
    assert record["status"] == "error" and record["extra"]["transient"] is True
    assert all("error" in table for table in record["extra"]["tables"].values())
    session.always[host] = FakeResponse(200, {"detail": "not a list"})
    assert sources.nemad("LaFeAsO", session=session)["status"] == "error"
    assert sources.nemad("not a formula!", session=session)["status"] == "error"


# ============================================================================================ PubChem
@pytest.mark.parametrize("formula", ["MgB2", "CuInSe2", "Li3YCl6", "LaFeAsO", "K5Hf2PdTe7"])
def test_pubchem_hit_table(session, hit_table, formula):
    record = sources.pubchem(formula, session=session)
    assert set(record) == RECORD_KEYS
    assert record["count"] == hit_table[formula]["pubchem"] == len(record["ids"])
    assert record["status"] == ("hit" if hit_table[formula]["pubchem"] else "miss")
    assert session.calls[0][0].endswith(f"/fastformula/{hit_table[formula]['optimade_formula']}/cids/JSON")


def test_pubchem_only_a_not_found_fault_is_a_miss(session):
    host = "pubchem.ncbi.nlm.nih.gov"
    session.always[host] = FakeResponse(404, {"Fault": {"Code": "PUGREST.Unimplemented"}})
    assert sources.pubchem("MgB2", session=session)["status"] == "error"
    session.always[host] = FakeResponse(404, not_json=True)
    assert sources.pubchem("MgB2", session=session)["status"] == "error"
    session.always[host] = FakeResponse(503, {"Fault": {"Code": "PUGREST.ServerBusy"}})
    busy = sources.pubchem("MgB2", session=session)
    assert busy["status"] == "error" and busy["extra"]["transient"]
    session.always[host] = FakeResponse(200, {"Waiting": {"ListKey": "123"}})
    assert sources.pubchem("MgB2", session=session)["status"] == "error"
    session.always[host] = FakeResponse(200, {"IdentifierList": {"CID": []}})
    assert sources.pubchem("MgB2", session=session)["status"] == "miss"


def test_pubchem_is_not_asked_for_refined_occupancies(session):
    record = sources.pubchem("Cu0.98In0.98Se2", session=session)                 # would be HTTP 400, i.e. an "error"
    assert record["status"] == "skipped" and record["extra"]["reason"] == "non_integer_formula"
    assert session.calls == []


# =========================================================================================== OpenAlex
def test_openalex_hit_is_regex_verified(session):
    record = sources.openalex_verified("Li3YCl6", remaining_usd=0.8, session=session)
    assert set(record) == RECORD_KEYS
    assert record["status"] == "hit" and record["count"] == 153                   # research: 153 title/abstract works
    assert record["extra"]["n_sample"] == 25 and record["extra"]["n_verified"] == 24   # research: 24 of 25
    assert record["extra"]["query"] == "title_and_abstract.search:Li3YCl6|Cl6Li3Y,type:!dataset"
    assert record["extra"]["remaining_usd"] == pytest.approx(0.799) and record["extra"]["cost_usd"] == 0.001
    assert len(record["ids"]) == 5 and all(i.startswith("https://doi.org/") for i in record["ids"])
    assert all("Li3YCl6" in work["title"] for work in record["extra"]["verified"])
    url, params = session.calls[0]
    assert url == "https://api.openalex.org/works" and len(session.calls) == 1    # one metered request
    assert "abstract_inverted_index" in params["select"]


def test_openalex_prefix_trap_is_not_a_hit(session):
    """Li3YCl5 finds four works, all about Li3YCl5Br / Li 3 YCl 5 I 1 / Li 3 YCl 5 F: a longer formula."""
    record = sources.openalex_verified("Li3YCl5", remaining_usd=0.8, session=session)
    assert record["status"] == "error" and record["extra"]["unverified"] is True
    assert record["count"] == 4 and record["extra"]["n_sample"] == 4 and record["extra"]["n_verified"] == 0
    assert record["extra"]["all_inspected"] is True                               # every match seen, none is it
    assert record["detail"].startswith("unverified") and record["ids"] == []
    assert "transient" not in record["extra"]


def test_openalex_word_collision_is_not_a_hit(session):
    """CoIn finds 156,573 works about coins; none of the sampled ones contains the formula."""
    record = sources.openalex_verified("CoIn", remaining_usd=0.8, session=session)
    assert record["status"] == "error" and record["extra"]["unverified"] is True
    assert record["count"] == 156573 and record["extra"]["n_sample"] == 25 and record["extra"]["n_verified"] == 0
    assert record["extra"]["all_inspected"] is False                              # 25 of 156,573 seen


def test_openalex_miss(session):
    record = sources.openalex_verified("Rb3TmI6", remaining_usd=0.8, session=session)
    assert record["status"] == "miss" and record["count"] == 0 and record["extra"]["n_raw"] == 0


@pytest.mark.parametrize("text, expected", [
    ("Stability and Metastability of Li3YCl6 and Li3HoCl6", True),
    ("Structure of Li 3 YCl 6 and its conductivity", True),                       # spaced subscripts
    ("Halide electrolyte Li<sub>3</sub>YCl<sub>6</sub>: a review", True),         # markup
    ("Ionic transport in Li₃YCl₆", True),                                         # unicode subscripts
    ("Li3YCl6:Ce3+ crystals", True), ("(Li3YCl6)", True), ("Li3YCl6–lithium metal interface", True),
    ("Interface stability of Li3YCl6Br with cathodes", False),                    # longer formula
    ("Reaction mechanisms of Li 3 YCl 6 Br with cathodes", False),
    ("Cs2Li3YCl6 scintillators", False),                                          # formula is the tail of another
    ("li3ycl6 in lower case", False),                                             # the check is case-sensitive
    ("Fast-charging batteries", False),
])
def test_formula_pattern(text, expected):
    pattern = sources._formula_regex("Li3YCl6")
    assert bool(pattern.search(sources._plain_text(text))) is expected


def test_formula_pattern_rejects_words_and_superstrings():
    assert not sources._formula_regex("CoIn").search("Private coins versus public coins")
    assert not sources._formula_regex("CoIn").search("COIN flips")
    assert sources._formula_regex("CoIn").search("The intermetallic CoIn was not observed")
    assert not sources._formula_regex("MgB2").search("MgB2C2, a new graphite-related compound")
    assert sources._formula_regex("MgB2").search("Superconductivity at 39 K in MgB2.")


def test_abstract_is_rebuilt_from_the_inverted_index():
    assert sources._abstract_text({"in": [1], "Superconductivity": [0], "MgB2": [2, 4], "and": [3]}) == \
        "Superconductivity in MgB2 and MgB2"
    assert sources._abstract_text(None) == ""


def test_openalex_budget_floor(session):
    record = sources.openalex_verified("Li3YCl6", budget_floor=0.05, remaining_usd=0.049, session=session)
    assert record["status"] == "skipped" and record["extra"]["reason"] == "budget"
    assert session.calls == []                                                    # nothing was spent
    session.budget = 0.03                                                         # unknown budget: asked first, free
    record = sources.openalex_verified("Li3YCl6", budget_floor=0.05, session=session)
    assert record["status"] == "skipped" and record["extra"]["remaining_usd"] == 0.03
    assert [url for url, _ in session.calls] == ["https://api.openalex.org/rate-limit"]
    session.budget = 0.051
    assert sources.openalex_verified("Li3YCl6", budget_floor=0.05, session=session)["status"] == "hit"
    assert sources.openalex_budget(session=session) == pytest.approx(0.05)


def test_openalex_failures(session):
    host = "api.openalex.org"
    session.always[host] = FakeResponse(429, {"error": "budget"}, {"X-Ratelimit-Remaining-Usd": "0"})
    used_up = sources.openalex_verified("Li3YCl6", remaining_usd=0.5, session=session)
    assert used_up["status"] == "skipped" and used_up["extra"]["reason"] == "budget"
    session.always[host] = FakeResponse(429, {"error": "slow down"}, {"X-Ratelimit-Remaining-Usd": "0.7"})
    limited = sources.openalex_verified("Li3YCl6", remaining_usd=0.5, session=session)
    assert limited["status"] == "error" and limited["extra"]["transient"]
    session.always[host] = requests.exceptions.ConnectionError("reset")
    assert sources.openalex_verified("Li3YCl6", remaining_usd=0.5, session=session)["status"] == "error"
    assert sources.openalex_budget(session=session) is None
    session.always[host] = FakeResponse(200, {"meta": {}}, {})
    assert sources.openalex_verified("Li3YCl6", remaining_usd=0.5, session=session)["status"] == "error"


# ======================================================================================= offline lists
def test_offline_lists_reproduce_the_hit_table(hit_table):
    """All 20 formulas of the truth set against the two shipped lists; needs no network."""
    for formula, row in hit_table.items():
        for name in ("mc3d", "uci"):
            record = sources.offline_set(formula, name)
            assert set(record) == RECORD_KEYS
            assert record["count"] == row[name], (formula, name)
            assert record["status"] == ("hit" if row[name] else "miss")
    assert sum(hit_table[f]["mc3d"] for f in KNOWN) == 5 and sum(hit_table[f]["uci"] for f in KNOWN) == 3


def test_offline_lists_are_the_shipped_files():
    assert len(sources.offline_formulas("mc3d")) == 36890
    assert len(sources.offline_formulas("uci")) == 2084
    assert sources.offline_set("InCuSe2", "mc3d")["status"] == "hit"              # any spelling
    assert sources.offline_set("Mg2B4", "uci")["ids"] == ["B2Mg"]
    with pytest.raises(ValueError):
        sources.offline_set("MgB2", "icsd")
    notes = (sources.DATA_DIR / "SOURCES.md").read_text()
    assert "10.24435/materialscloud:jn-ac" in notes and "10.24432/C53P47" in notes and "CC BY 4.0" in notes


def test_make_record_rejects_unknown_status():
    with pytest.raises(ValueError):
        sources.make_record("maybe")
    assert sources.make_record("hit", 2, "x", [1, 2], a=1) == {"status": "hit", "count": 2, "detail": "x",
                                                              "ids": ["1", "2"], "extra": {"a": 1}}


# ============================================================================================ verdicts
def rec(status: str, **extra) -> dict:
    return sources.make_record(status, 1 if status == "hit" else 0, **extra)


def test_evidence_levels():
    assert evidence_level("cod", rec("hit")) == "experimental"
    assert evidence_level("mc3d", rec("hit")) == "experimental"
    assert evidence_level("mp", rec("hit", experimental=True)) == "experimental"
    assert evidence_level("mp", rec("hit", experimental=False)) == "computed"
    assert evidence_level("nemad", rec("hit", n_experimental=3)) == "experimental"
    assert evidence_level("nemad", rec("hit", n_experimental=0)) == "literature"
    for name in ("uci", "pubchem", "openalex"):
        assert evidence_level(name, rec("hit")) == "literature"
    assert evidence_level("alexandria", rec("hit")) == "computed"
    for status in ("miss", "error", "skipped"):
        assert evidence_level("cod", rec(status)) is None


def test_verdict_precedence():
    miss, error, skipped = rec("miss"), rec("error"), rec("skipped")
    assert decide_verdict({"alexandria": rec("hit"), "openalex": rec("hit"), "cod": rec("hit")}) == "experimental"
    assert decide_verdict({"alexandria": rec("hit"), "openalex": rec("hit"), "cod": miss}) == "literature"
    assert decide_verdict({"alexandria": rec("hit"), "openalex": miss, "cod": miss}) == "computed"
    assert decide_verdict({"alexandria": miss, "openalex": miss, "cod": miss}) == "unknown"
    assert decide_verdict({"alexandria": miss, "openalex": skipped, "cod": miss}) == "unknown"
    assert decide_verdict({"alexandria": miss, "openalex": miss, "cod": error}) == "inconclusive"
    assert decide_verdict({"alexandria": rec("hit"), "cod": error}) == "computed"     # a hit outranks a failure
    assert decide_verdict({}) == "unknown"
    assert {decide_verdict({"cod": r}) for r in (rec("hit"), miss, error)} <= set(VERDICTS)


# ============================================================================================= cascade
def test_known_compound_is_experimental_and_costs_no_literature_search(tmp_path, session, hit_table):
    checker = make_checker(tmp_path, session)
    result = checker.check("MgB2")
    assert set(result) == NOVELTY_KEYS and all(set(r) == RECORD_KEYS for r in result["sources"].values())
    assert list(result["sources"]) == list(NOVELTY_SOURCES)
    assert result["verdict"] == "experimental" and result["in_mp"] is False       # empty index
    assert statuses(result) == {"mp": "miss", "mc3d": "hit", "uci": "hit", "alexandria": "hit", "cod": "hit",
                                "nemad": "hit", "pubchem": "hit", "openalex": "skipped"}
    for name in ("alexandria", "cod", "pubchem", "mc3d", "uci"):
        assert result["sources"][name]["count"] == hit_table["MgB2"][name]
    assert result["sources"]["alexandria"]["extra"]["alexandria_hull_distance"] == 0.0
    assert result["sources"]["openalex"]["extra"]["reason"] == "not_needed"
    assert session.count("api.openalex.org") == 0
    assert "no_literature_search" not in result["flags"] and "novelty_check_incomplete" not in result["flags"]
    json.dumps(result)


def test_literature_only_compound_needs_the_search(tmp_path, session):
    """Li3YCl6: 153 papers, but absent from COD, MC3D, NEMAD and PubChem. Alexandria alone says 'computed'."""
    checker = make_checker(tmp_path, session)
    first = checker.check("Li3YCl6", use_openalex=False)
    assert first["verdict"] == "computed" and first["flags"] == ["no_literature_search"]
    assert first["sources"]["openalex"]["status"] == "skipped"
    assert first["sources"]["openalex"]["extra"]["reason"] == "not_requested"
    assert first["sources"]["alexandria"]["extra"]["alexandria_hull_distance"] == pytest.approx(0.0543, abs=1e-4)
    assert first["sources"]["alexandria"]["ids"][0] == "agm003579841"
    calls = len(session.calls)
    second = checker.check("Li3YCl6", use_openalex=True)
    assert second["verdict"] == "literature" and second["flags"] == []
    assert second["sources"]["openalex"]["status"] == "hit"
    new = [url for url, _ in session.calls[calls:]]                              # everything else came from the cache
    assert new == ["https://api.openalex.org/rate-limit", "https://api.openalex.org/works"]
    calls = len(session.calls)
    third = checker.check("YLi3Cl6", use_openalex=False)                         # stored answer is reused for free
    assert third["verdict"] == "literature" and len(session.calls) == calls


def test_predicted_but_unreported_compound_is_computed(tmp_path, session):
    """Rb3TmI6 is on Alexandria's hull and nowhere else: it must not be called new."""
    result = make_checker(tmp_path, session).check("Rb3TmI6")
    assert result["verdict"] == "computed"
    assert statuses(result) == {"mp": "miss", "mc3d": "miss", "uci": "miss", "alexandria": "hit", "cod": "miss",
                                "nemad": "miss", "pubchem": "miss", "openalex": "miss"}
    alexandria = result["sources"]["alexandria"]
    assert alexandria["count"] == 4 and alexandria["extra"]["alexandria_hull_distance"] == 0.0
    assert alexandria["ids"][0] == "agm003312677" or alexandria["ids"][0].startswith("agm")
    assert result["sources"]["cod"]["extra"]["n_system"] == 2                     # RbTmI3 and Rb4TmI6, both far


@pytest.mark.parametrize("formula", ["K5Hf2PdTe7", "Cs7Ta3Se2F9"])
def test_nonsense_formula_is_unknown(tmp_path, session, formula):
    result = make_checker(tmp_path, session).check(formula)
    assert result["verdict"] == "unknown" and result["in_mp"] is False
    assert set(statuses(result).values()) == {"miss"}
    assert result["flags"] == [] and result["analogs"] == []
    assert all(r["count"] == 0 and r["ids"] == [] for r in result["sources"].values())


def test_failed_source_gives_inconclusive_never_unknown(tmp_path, session):
    session.always["www.crystallography.net"] = requests.exceptions.ProxyError("down")
    checker = make_checker(tmp_path, session)
    nonsense = checker.check("K5Hf2PdTe7")
    assert nonsense["verdict"] == "inconclusive" and nonsense["sources"]["cod"]["status"] == "error"
    assert nonsense["flags"] == ["novelty_check_incomplete"]
    predicted = checker.check("Rb3TmI6")                                          # a hit elsewhere still decides
    assert predicted["verdict"] == "computed" and "novelty_check_incomplete" in predicted["flags"]
    assert not (tmp_path / "novelty" / "cod").exists()                            # failures are never stored
    del session.always["www.crystallography.net"]
    assert checker.check("K5Hf2PdTe7")["verdict"] == "unknown"                    # asked again once it works


def test_unverifiable_literature_match_is_inconclusive(tmp_path, session):
    checker = make_checker(tmp_path, session)
    for formula in ("Li3YCl5", "CoIn"):                                           # prefix trap, word collision
        result = checker.check(formula)
        assert result["verdict"] == "inconclusive", formula
        assert result["sources"]["openalex"]["status"] == "error"
        assert result["sources"]["openalex"]["extra"]["unverified"] is True
        assert result["flags"] == ["novelty_check_incomplete"]
    searches = session.count("api.openalex.org")
    assert checker.check("Li3YCl5")["verdict"] == "inconclusive"                  # stored: not paid for twice
    assert session.count("api.openalex.org") == searches


def test_answers_are_cached_per_chemical_system(tmp_path, session):
    checker = make_checker(tmp_path, session)
    first = checker.check("KHfPdTe3", use_openalex=False)
    assert first["verdict"] == "computed"
    hosts = session.hosts()
    assert hosts.count("alexandria.icams.rub.de") == 1 and hosts.count("www.crystallography.net") == 1
    assert hosts.count("api.nemad.org") == 4 and hosts.count("pubchem.ncbi.nlm.nih.gov") == 1
    calls = len(session.calls)
    assert checker.check("KHfPdTe3", use_openalex=False)["sources"] == first["sources"]
    assert len(session.calls) == calls                                            # second time: no request at all
    other = checker.check("K5Hf2PdTe7", use_openalex=False)                       # same chemical system
    assert other["verdict"] == "unknown"
    new = [urlsplit(url).netloc for url, _ in session.calls[calls:]]
    assert sorted(set(new)) == ["api.nemad.org", "pubchem.ncbi.nlm.nih.gov"]      # Alexandria and COD reused

    for source in ("alexandria", "cod", "nemad", "pubchem"):
        path = tmp_path / "novelty" / source / "Hf-K-Pd-Te.json"
        document = json.loads(path.read_text())
        assert document["source"] == source and document["chemsys"] == "Hf-K-Pd-Te"
        for entry in document["entries"].values():
            assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00", entry["fetched_at"])
    assert set(json.loads((tmp_path / "novelty" / "alexandria" / "Hf-K-Pd-Te.json").read_text())["entries"]) == {"Hf-K-Pd-Te"}
    assert set(json.loads((tmp_path / "novelty" / "nemad" / "Hf-K-Pd-Te.json").read_text())["entries"]) == \
        {"HfKPdTe3", "Hf2K5PdTe7"}
    assert first["sources"]["alexandria"]["extra"]["fetched_at"] is not None

    fresh = make_checker(tmp_path, session)                                       # a new process reads the files
    calls = len(session.calls)
    assert fresh.check("KHfPdTe3", use_openalex=False)["verdict"] == "computed"
    assert len(session.calls) == calls


def test_nemad_cache_file_holds_counts_and_dois_only(tmp_path, session):
    make_checker(tmp_path, session).check("LaFeAsO", use_openalex=False)
    text = (tmp_path / "novelty" / "nemad" / "As-Fe-La-O.json").read_text()
    for forbidden in ("Material_Name", "SECRET-VALUE", "26 K", "137 K", "Bulk"):
        assert forbidden not in text
    entry = json.loads(text)["entries"]["AsFeLaO"]
    assert entry["params"] == {"tol": 0.02, "near_tol": 0.05}
    assert entry["record"]["count"] == 6 and entry["record"]["ids"][0].startswith("10.0000/")


def test_cache_expires_and_survives_corruption(tmp_path, session, monkeypatch):
    checker = make_checker(tmp_path, session, cache_max_age_days=30)
    checker.check("KHfPdTe3", use_openalex=False)
    calls = len(session.calls)
    real_now = cascade._utcnow
    monkeypatch.setattr(cascade, "_utcnow", lambda: real_now() + timedelta(days=29))
    make_checker(tmp_path, session, cache_max_age_days=30).check("KHfPdTe3", use_openalex=False)
    assert len(session.calls) == calls
    monkeypatch.setattr(cascade, "_utcnow", lambda: real_now() + timedelta(days=31))
    make_checker(tmp_path, session, cache_max_age_days=30).check("KHfPdTe3", use_openalex=False)
    assert len(session.calls) == calls + 7                                        # everything fetched again
    calls = len(session.calls)
    make_checker(tmp_path, session, cache_max_age_days=None).check("KHfPdTe3", use_openalex=False)
    assert len(session.calls) == calls                                            # None: never expires
    monkeypatch.setattr(cascade, "_utcnow", real_now)
    (tmp_path / "novelty" / "alexandria" / "Hf-K-Pd-Te.json").write_text("{ not json")
    (tmp_path / "novelty" / "cod" / "Hf-K-Pd-Te.json").write_text(json.dumps({"schema": 0, "entries": {}}))
    result = make_checker(tmp_path, session).check("KHfPdTe3", use_openalex=False)
    assert result["verdict"] == "computed" and len(session.calls) == calls + 2    # only the two broken files
    changed = make_checker(tmp_path, session, composition_tolerance=0.01)         # other tolerance: NEMAD re-asked
    calls = len(session.calls)
    changed.check("KHfPdTe3", use_openalex=False)
    assert session.hosts()[calls:] == ["api.nemad.org"] * 4
    make_checker(tmp_path, session).check("KHfPdTe3", use_openalex=False)        # NEMAD back at the default tolerance
    path = tmp_path / "novelty" / "pubchem" / "Hf-K-Pd-Te.json"                   # damaged entries heal themselves
    document = json.loads(path.read_text())
    for damage in ({"record": {}}, {"record": {"status": "miss"}}, {"fetched_at": "2026-12-14T03:00:00"},
                   {"fetched_at": None}):
        broken = json.loads(json.dumps(document))
        broken["entries"]["HfKPdTe3"].update(damage)
        path.write_text(json.dumps(broken))
        calls = len(session.calls)
        result = make_checker(tmp_path, session).check("KHfPdTe3", use_openalex=False)
        assert result["sources"]["pubchem"]["status"] == "miss" and result["verdict"] == "computed"
        assert session.hosts()[calls:] == ["pubchem.ncbi.nlm.nih.gov"]
        assert json.loads(path.read_text())["entries"]["HfKPdTe3"]["record"]["status"] == "miss"


def test_unwritable_cache_does_not_stop_a_check(tmp_path, session):
    (tmp_path / "novelty").write_text("a file where the cache directory should be")
    result = make_checker(tmp_path, session).check("KHfPdTe3", use_openalex=False)
    assert result["verdict"] == "computed"


def test_source_that_is_down_is_paused(tmp_path, session, monkeypatch):
    host = "www.crystallography.net"
    session.always[host] = requests.exceptions.ProxyError("down")
    checker = make_checker(tmp_path, session, sources=("alexandria", "cod"))
    formulas = ["KHfPdTe3", "Rb3TmI6", "Li3YCl6", "MgB2", "CuInSe2"]
    results = [checker.check(f) for f in formulas]
    assert session.count(host) == cascade.BREAKER_THRESHOLD * (1 + sources.MAX_RETRIES)   # 3 systems tried, then paused
    assert [r["sources"]["cod"]["status"] for r in results] == ["error"] * 5
    assert "paused" in results[3]["sources"]["cod"]["detail"]
    assert [r["verdict"] for r in results] == ["computed"] * 5                    # Alexandria still answers
    del session.always[host]
    clock = cascade.time.monotonic()
    monkeypatch.setattr(cascade.time, "monotonic", lambda: clock + cascade.BREAKER_PAUSE_SECONDS + 1)
    assert checker.check("MgB2")["sources"]["cod"]["status"] == "hit"             # asked again after the pause


def test_request_errors_do_not_pause_a_source(tmp_path, session):
    """A 400 for one composition says nothing about the service."""
    session.always["api.nemad.org"] = FakeResponse(400, {"detail": "Invalid elements"})
    checker = make_checker(tmp_path, session, sources=("nemad",))
    for formula in ("KHfPdTe3", "Rb3TmI6", "Li3YCl6", "MgB2", "CuInSe2"):
        record = checker.check(formula)["sources"]["nemad"]
        assert record["status"] == "error" and "paused" not in record["detail"]
    assert session.count("api.nemad.org") == 20


def test_budget_floor_stops_the_literature_search(tmp_path, session):
    session.budget = 0.0505
    checker = make_checker(tmp_path, session, openalex_budget_floor=0.05)
    first = checker.check("K5Hf2PdTe7")
    assert first["verdict"] == "unknown" and first["sources"]["openalex"]["status"] == "miss"
    assert first["sources"]["openalex"]["extra"]["remaining_usd"] == pytest.approx(0.0495)
    searches = session.count("api.openalex.org")
    second = checker.check("Cs7Ta3Se2F9")                                         # budget now below the floor
    assert second["sources"]["openalex"]["status"] == "skipped"
    assert second["sources"]["openalex"]["extra"]["reason"] == "budget"
    assert second["verdict"] == "unknown"
    assert second["flags"] == ["novelty_check_incomplete", "no_literature_search"]
    assert session.count("api.openalex.org") == searches                          # known from the last answer


def test_sources_can_be_restricted(tmp_path, session):
    checker = make_checker(tmp_path, session, MP_ROWS, sources=("alexandria",))
    result = checker.check("Rb3TmI6", Structure(Lattice.cubic(4.0), ["Rb"], [[0, 0, 0]]), use_openalex=False)
    assert list(result["sources"]) == ["alexandria"] and result["verdict"] == "computed"
    assert result["flags"] == []                                                  # relatives need mp/mc3d/cod/nemad
    assert session.hosts() == ["alexandria.icams.rub.de"]
    assert make_checker(tmp_path, session, MP_ROWS, sources=("alexandria",)).check("MgB2")["in_mp"] is True
    assert checker.prescreen("MgB2")["offline_hits"] == {}
    with pytest.raises(ValueError):
        make_checker(tmp_path, session, sources=("icsd",))
    with pytest.raises(ValueError):
        make_checker(tmp_path, session, composition_tolerance=0.1, near_tolerance=0.05)


def test_materials_project_record(tmp_path, session):
    checker = make_checker(tmp_path, session, MP_ROWS, sources=("mp",))
    known = checker.check("Mg2B4")
    assert known["in_mp"] is True and known["verdict"] == "experimental"
    mp = known["sources"]["mp"]
    assert mp["status"] == "hit" and mp["count"] == 2 and mp["ids"] == ["mp-1000763", "mp-763"]
    assert mp["extra"] == {"experimental": True, "n_experimental": 1, "min_e_above_hull": 0.0, "db_version": "fixture-1"}
    theoretical = checker.check("Li3ErCl6")
    assert theoretical["verdict"] == "computed" and theoretical["sources"]["mp"]["extra"]["experimental"] is False
    absent = checker.check("K5Hf2PdTe7")
    assert absent["in_mp"] is False and absent["verdict"] == "unknown" and absent["sources"]["mp"]["status"] == "miss"
    assert session.calls == []


def test_prescreen_uses_no_network(tmp_path, session):
    checker = make_checker(tmp_path, session, MP_ROWS)
    assert checker.prescreen("MgB2") == {"in_mp": True, "mp_ids": ["mp-1000763", "mp-763"], "mp_min_ehull": 0.0,
                                         "offline_hits": {"mc3d": True, "uci": True}}
    assert checker.prescreen("LaFeAsO") == {"in_mp": False, "mp_ids": [], "mp_min_ehull": None,
                                            "offline_hits": {"mc3d": False, "uci": True}}
    assert checker.prescreen("Rb3YI6")["mp_min_ehull"] is None                    # row without a hull energy
    assert checker.prescreen("Li10Ge(PS6)2")["offline_hits"] == {"mc3d": False, "uci": False}
    assert checker.prescreen("K5Hf2PdTe7") == {"in_mp": False, "mp_ids": [], "mp_min_ehull": None,
                                               "offline_hits": {"mc3d": False, "uci": False}}
    assert session.calls == [] and not (tmp_path / "novelty").exists()


def test_prescreen_never_raises(tmp_path, session):
    """The pipeline calls it for every generated candidate, outside any try block."""
    checker = make_checker(tmp_path, session, MP_ROWS)
    for bad in ("not a formula!", "", "Xx2O3", None):
        result = checker.prescreen(bad)
        assert result["in_mp"] is False and result["mp_ids"] == [] and result["mp_min_ehull"] is None
        assert result["offline_hits"] == {} and result["error"].startswith("ValueError")

    class BrokenIndex(FakeIndex):
        def formula_rows(self, reduced_formula):
            raise RuntimeError("index file damaged")

    result = NoveltyChecker(BrokenIndex(), tmp_path, session=session).prescreen("MgB2")
    assert result["in_mp"] is False and result["error"] == "RuntimeError: index file damaged"
    assert session.calls == []


def test_near_known_composition_flag(tmp_path, session):
    checker = make_checker(tmp_path, session, MP_ROWS)
    result = checker.check("Rb3TmI6", use_openalex=False)
    assert "near_known_composition" in result["flags"]
    near = [a for a in result["analogs"] if a["relation"] == "near_composition"]
    assert near == [{"relation": "near_composition", "formula": "Rb5(TmI4)3", "source": "mp", "id": "mp-900003",
                     "distance": 0.05}]                                           # RbTmI3 is 0.1 away: not listed
    cod = checker.check("Cu5In5Se9", use_openalex=False)                          # 0.026 from CuInSe2
    assert cod["sources"]["cod"]["status"] == "miss" and "near_known_composition" in cod["flags"]
    assert cod["verdict"] == "unknown"                                            # a near neighbour is no hit
    nearest = cod["analogs"][0]                                                   # one entry per composition: the COD
    assert nearest == {"relation": "near_composition", "formula": "CuInSe2", "source": "mc3d", "id": None,
                       "distance": 0.0263, "also_in": ["cod"]}                    # rows "Cu In Se2" and "Cu0.5 In0.5 Se"
    assert [a["formula"] for a in cod["analogs"]].count("CuInSe2") == 1           # are the MC3D compound
    assert {"Cu0.978 In Se1.988", "Cu0.974 In Se1.989", "Cu0.98 In0.98 Se2", "Cu0.961 In0.961 Se2"} == \
        {a["formula"] for a in cod["analogs"][1:]}                                # refined occupancies stay separate
    assert all(a["source"] == "cod" and a["id"] for a in cod["analogs"][1:])
    assert all(0.02 < a["distance"] <= 0.05 for a in cod["analogs"])
    assert [a["distance"] for a in cod["analogs"]] == sorted(a["distance"] for a in cod["analogs"])
    assert len(cod["analogs"]) <= cascade.MAX_NEAR_LISTED
    refined = checker.check("Cu4In4Se9", use_openalex=False)                      # within 0.02 of two refined COD
    assert refined["sources"]["cod"]["status"] == "hit" and refined["sources"]["cod"]["count"] == 2   # entries: a hit
    assert refined["verdict"] == "experimental"
    exact = checker.check("CuInSe2", use_openalex=False)                          # the compound itself is a hit, and
    assert ("cod", "Cu In Se2") not in {(a["source"], a["formula"]) for a in exact["analogs"]}   # not its own relative
    assert ("cod", "Cu0.79 In0.78 Se1.8") in {(a["source"], a["formula"]) for a in exact["analogs"]}
    nemad = checker.check("LaFeAsO", use_openalex=False)                          # NEMAD: only the number of rows
    assert {"relation": "near_composition", "formula": None, "source": "nemad", "id": None, "distance": None,
            "count": 1} in nemad["analogs"]


def test_lanthanide_and_zr_hf_analogue_flag(tmp_path, session):
    checker = make_checker(tmp_path, session, MP_ROWS, sources=("mp", "mc3d"))
    result = checker.check("Rb3TmI6")
    assert "lanthanide_or_zr_hf_analogue_known" in result["flags"]
    cousins = [a for a in result["analogs"] if a["relation"] == "lanthanide_or_zr_hf_analogue"]
    assert {"relation": "lanthanide_or_zr_hf_analogue", "formula": "Rb3YI6", "source": "mp", "id": "mp-900002",
            "distance": None} in cousins
    hafnate = checker.check("BaHfO3")                                             # in MC3D itself, Zr twin in both
    twins = [a for a in hafnate["analogs"] if a["relation"] == "lanthanide_or_zr_hf_analogue"]
    assert twins == [{"relation": "lanthanide_or_zr_hf_analogue", "formula": "BaZrO3", "source": "mp",
                      "id": "mp-900005", "distance": None, "also_in": ["mc3d"]}]
    arsenide = checker.check("LaFeAsO")                                           # real MC3D content: CeFeAsO, ...
    listed = [a["formula"] for a in arsenide["analogs"] if a["relation"] == "lanthanide_or_zr_hf_analogue"]
    assert "CeFeAsO" in listed and "GdFeAsO" in listed and "LaFeAsO" not in listed
    assert 1 <= len(listed) <= cascade.MAX_COUSINS_LISTED
    assert all(a["source"] == "mc3d" for a in arsenide["analogs"] if a["relation"] != "near_composition")
    for formula in ("MgB2", "K5Hf2PdTe7", "KZrPdTe3"):                           # no twin known (Hf twin unknown too)
        assert "lanthanide_or_zr_hf_analogue_known" not in checker.check(formula)["flags"]
    assert "lanthanide_or_zr_hf_analogue_known" not in \
        make_checker(tmp_path, session, MP_ROWS, sources=("alexandria",)).check("Rb3TmI6", use_openalex=False)["flags"]


def test_collapsed_labels_come_from_chem():
    labels = cascade._collapse_labels()
    assert labels["La"] == labels["Y"] == labels["Lu"] == labels["Tm"] == "Ln" and labels["Hf"] == labels["Zr"] == "Zr"
    assert labels["O"] == "O" and labels["Sc"] == "Sc" and labels["Ti"] == "Ti"
    family = cascade._family_symbols()
    assert {"La", "Y", "Tm", "Zr", "Hf"} <= family and not {"Sc", "Ti", "O", "Ba"} & family
    assert cascade._family_key(["Rb", "Tm", "I"]) == cascade._family_key(["I", "Y", "Rb"]) == ("I", "Ln", "Rb")


def test_check_never_raises(tmp_path, session):
    checker = make_checker(tmp_path, session, MP_ROWS)
    for bad in ("not a formula!", "", "Xx2O3"):
        result = checker.check(bad)
        assert set(result) == NOVELTY_KEYS
        assert result["verdict"] == "inconclusive" and result["flags"] == ["invalid_formula"] and result["sources"] == {}
    assert session.calls == []

    class BrokenIndex(FakeIndex):
        def formula_rows(self, reduced_formula):
            raise RuntimeError("index file damaged")

        def chemsys_rows(self, chemsys):
            raise RuntimeError("index file damaged")

    result = NoveltyChecker(BrokenIndex(), tmp_path, session=session).check("KHfPdTe3", use_openalex=False)
    assert result["verdict"] == "computed" and result["in_mp"] is False           # the other sources still answer
    assert result["sources"]["mp"]["status"] == "error" and "index file damaged" in result["sources"]["mp"]["detail"]
    assert "novelty_check_incomplete" in result["flags"]
    result = NoveltyChecker(BrokenIndex(), tmp_path, session=session, sources=("mp",)).check("KHfPdTe3")
    assert result["sources"]["mp"]["status"] == "error" and result["verdict"] == "inconclusive"   # never a miss


def test_novelty_dict_round_trips_through_a_candidate(tmp_path, session):
    result = make_checker(tmp_path, session, MP_ROWS).check("Rb3TmI6", use_openalex=False)
    structure = Structure(Lattice.cubic(4.0), ["Rb"], [[0, 0, 0]])
    candidate = Candidate(cid="t-1", arm="ionic", structure=structure, novelty=result)
    restored = Candidate.from_dict(json.loads(json.dumps(candidate.to_dict())))
    assert restored.novelty == result and restored.novelty["verdict"] in VERDICTS


def test_coverage_statement(tmp_path, session):
    checker = make_checker(tmp_path, session, MP_ROWS)
    text = checker.coverage_statement()
    for name in ("Materials Project", "fixture-1", "MC3D", "UCI SuperCon", "Alexandria", "Crystallography Open Database",
                 "NEMAD", "PubChem", "OpenAlex"):
        assert name in text
    for name in NOT_REACHABLE:
        assert name in text
    assert NOT_REACHABLE == ("ICSD", "Pauling File", "OQMD", "AFLOW", "JARVIS", "GNoME", "NOMAD", "patents")
    assert "not found in the sources listed" in text and "composition only" in text and "In this run" not in text
    session.always["www.crystallography.net"] = requests.exceptions.ProxyError("down")
    checker.check("K5Hf2PdTe7")
    checker.check("MgB2")
    text = checker.coverage_statement()
    assert "cod gave no usable answer for 2 of 2 compositions" in text
    assert "OpenAlex search was run or reused for 1 of 2 compositions" in text
    checker.check("K5Hf2PdTe7")                                                   # a repeated check is not a new composition
    assert "cod gave no usable answer for 2 of 2 compositions" in checker.coverage_statement()
    restricted = make_checker(tmp_path, session, sources=("mp", "alexandria")).coverage_statement()
    assert "Switched off for this run: mc3d, uci, cod, nemad, pubchem, openalex" in restricted
    assert "PubChem;" not in restricted and all(name in restricted for name in NOT_REACHABLE)


def test_package_exports_the_checker():
    import umgen.novelty

    assert umgen.novelty.NoveltyChecker is NoveltyChecker
    with pytest.raises(AttributeError):
        umgen.novelty.does_not_exist


# ================================================================================================ live
class EmptyIndex(FakeIndex):
    """No Materials Project rows: the live hit table is about the other sources."""


@pytest.fixture(scope="module")
def live_checker(tmp_path_factory):
    return NoveltyChecker(EmptyIndex(), tmp_path_factory.mktemp("novelty-live"))


@pytest.mark.live
@pytest.mark.parametrize("formula, verdict, hits", [
    ("MgB2", "experimental", {"mc3d", "uci", "alexandria", "cod", "nemad", "pubchem"}),
    ("LaFeAsO", "experimental", {"uci", "alexandria", "cod", "nemad"}),
    ("Li3YCl6", "literature", {"alexandria", "openalex"}),
])
def test_live_known_compounds_reproduce_the_hit_table(live_checker, hit_table, formula, verdict, hits):
    result = live_checker.check(formula)
    assert result["verdict"] == verdict
    assert {name for name, r in result["sources"].items() if r["status"] == "hit"} == hits
    assert not [name for name, r in result["sources"].items() if r["status"] == "error"]
    expected = hit_table[formula]
    for name in ("alexandria", "cod", "nemad", "pubchem"):                        # databases only grow
        assert result["sources"][name]["count"] >= expected[name], name
        assert result["sources"][name]["count"] <= 2 * expected[name] + 2, name
    alexandria = result["sources"]["alexandria"]["extra"]
    assert alexandria["alexandria_hull_distance"] == pytest.approx(expected["alexandria_min_hull_distance"], abs=0.02)
    if formula == "Li3YCl6":
        openalex = result["sources"]["openalex"]
        assert openalex["count"] >= 150 and openalex["extra"]["n_verified"] >= 15
        assert openalex["extra"]["remaining_usd"] > 0.05
    else:
        assert result["sources"]["openalex"]["extra"]["reason"] == "not_needed"   # no money spent
        assert result["sources"]["nemad"]["extra"]["n_experimental"] >= expected["nemad_experimental"]


@pytest.mark.live
@pytest.mark.parametrize("formula", ["K5Hf2PdTe7", "Cs7Ta3Se2F9"])
def test_live_nonsense_formulas_are_unknown(live_checker, formula):
    result = live_checker.check(formula)
    assert result["verdict"] == "unknown"
    assert set(statuses(result).values()) == {"miss"}
    assert result["flags"] == []


@pytest.mark.live
def test_live_alexandria_only_prediction_is_computed(live_checker):
    result = live_checker.check("Rb3TmI6")
    assert result["verdict"] == "computed"
    assert {name for name, r in result["sources"].items() if r["status"] == "hit"} == {"alexandria"}
    assert set(statuses(result).values()) == {"hit", "miss"}
    assert result["sources"]["alexandria"]["count"] >= 4
    assert result["sources"]["alexandria"]["extra"]["alexandria_hull_distance"] == pytest.approx(0.0, abs=0.01)
    again = live_checker.check("Rb3TmI6")                                         # second call: served from the cache
    assert again["sources"] == result["sources"]


@pytest.mark.live
def test_live_real_index_prescreen_and_relatives(tmp_path):
    """The real Materials Project index (154,377 rows) behind the checker; skipped when it is not built."""
    from umgen.mp.index import MPIndex

    cache = default_cache_dir()
    if not (cache / "mp" / "mp_summary_index.jsonl.gz").exists():
        pytest.skip("Materials Project index not built (run `umgen index`)")
    checker = NoveltyChecker(MPIndex.load(cache), tmp_path, sources=("mp", "mc3d", "uci"))
    known = checker.prescreen("MgB2")
    assert known["in_mp"] is True and known["mp_min_ehull"] == 0.0 and known["offline_hits"] == {"mc3d": True, "uci": True}
    assert checker.prescreen("K5Hf2PdTe7")["in_mp"] is False
    result = checker.check("Rb3TmI6")
    assert result["verdict"] == "unknown" and result["in_mp"] is False
    assert "lanthanide_or_zr_hf_analogue_known" in result["flags"]                # Rb3YI6 is in the Materials Project
    assert any(a["formula"] == "Rb3YI6" and a["source"] == "mp" for a in result["analogs"])
    assert checker.check("LaFeAsO")["verdict"] == "experimental"


def test_oxyanion_spellings_find_the_literature_form_of_oxysalts():
    """A reduced formula hides oxyanion groups; the search must also try the chemist's spelling."""
    from umgen.novelty.normalize import oxyanion_spellings, search_variants

    assert "Tb2O2SO4" in search_variants("Tb2SO6")          # terbium oxysulfate, reduced to Tb2SO6
    assert "Na2SO4" in search_variants("Na2SO4")
    assert oxyanion_spellings("La2O3") == []                  # no central atom
    assert oxyanion_spellings("BiOCl") == []                  # not enough oxygen for ClO4
    assert oxyanion_spellings("Sr2P2O7") == []                # two central atoms would need parentheses
    assert all("(" not in v for v in search_variants("Ca5(PO4)3F"))
