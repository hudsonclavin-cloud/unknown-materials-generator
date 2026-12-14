"""Report writing, novelty tiers and command-line parsing, on synthetic candidates (no network, no model)."""
from __future__ import annotations

import csv
import json

import pytest
from pymatgen.core import Lattice, Structure

from umgen import cli, confidence as cf, report
from umgen.config import RUN_EXCLUDED_ELEMENTS, RunConfig
from umgen.types import Candidate


def _rocksalt(a: str, b: str, lattice: float = 5.6) -> Structure:
    return Structure.from_spacegroup("Fm-3m", Lattice.cubic(lattice), [a, b], [[0, 0, 0], [0.5, 0.5, 0.5]]).get_primitive_structure()


def _candidate(cid: str, a: str, b: str, e_hull: float, verdict: str = "unknown", flags=(), novelty_flags=()) -> Candidate:
    s = _rocksalt(a, b)
    c = Candidate(cid=cid, arm="ionic", structure=s, initial_structure=s.copy(), template_id="mp-22862",
                  template_formula="NaCl", prototype="AB_225")
    c.relax = {"ok": True, "model": "mattersim-1m", "energy_kind": "uncorrected", "flags": [], "energy_total": -6.0,
               "energy_per_atom": -3.0}
    c.stability = {"ok": True, "e_above_hull": e_hull, "energy_per_atom_corrected": -3.0, "decomposition": [],
                   "hull": "MP GGA_GGA+U test", "flags": []}
    c.novelty = {"verdict": verdict, "in_mp": False, "flags": list(novelty_flags), "analogs": [],
                 "sources": {"alexandria": {"status": "miss", "count": 0, "detail": "", "ids": [], "extra": {}}}}
    for f in list(flags) + list(novelty_flags):
        c.add_flag(f)
    c.status = "checked"
    c.confidence = cf.score_candidate(c, cf.prior_calibration(0.1), None)
    return c


def test_novelty_tier_marks_candidates_with_a_known_relative():
    plain = _candidate("a", "Na", "Cl", 0.01)
    twin = _candidate("b", "K", "Br", 0.0, novelty_flags=["lanthanide_or_zr_hf_analogue_known"])
    similar = _candidate("c", "Rb", "I", 0.0, flags=["partial_substitution_of_similar_ions"])
    assert report.novelty_tier(plain) == ("A", [])
    assert report.novelty_tier(twin)[0] == "B"
    assert report.novelty_tier(similar) == ("B", ["partial_substitution_of_similar_ions"])


def test_tier_a_is_listed_before_tier_b_whatever_the_score():
    better_b = _candidate("b", "K", "Br", -0.02, novelty_flags=["near_known_composition"])
    worse_a = _candidate("a", "Na", "Cl", 0.08)
    groups = report.split_by_verdict([better_b, worse_a], ehull_keep=0.1)
    assert [c.cid for c in groups["unknown"]] == ["a", "b"]


def test_candidate_row_does_not_repeat_flags():
    c = _candidate("a", "Na", "Cl", 0.01, novelty_flags=["no_literature_search"])
    row = report.candidate_row(c, 1)
    assert "no_literature_search" not in row["flags"].split(";")
    assert row["novelty_flags"] == "no_literature_search"
    assert row["tier"] == "A"


def test_write_outputs_writes_every_file(tmp_path):
    cands = [_candidate("a", "Na", "Cl", 0.01), _candidate("b", "K", "Br", 0.02, verdict="computed"),
             _candidate("c", "Rb", "I", 0.3)]
    summary = {"config": RunConfig(out_dir=tmp_path).to_dict(), "coverage_statement": "test coverage",
               "funnel": {"totals": {}, "by_arm": {}, "rejected_by_reason": {}},
               "validation": {"calibration": cf.prior_calibration(0.1).to_dict()}, "not_checked": [],
               "databases": {"materials_project": {"db_version": "test"}}, "hull": "test", "model": {"name": "m"}}
    written = report.write_outputs(tmp_path, cands, summary)
    assert written["unknown"] == 1 and written["predicted_elsewhere"] == 1
    rows = list(csv.DictReader((tmp_path / "unknown_candidates.csv").open()))
    assert rows[0]["formula"] == "NaCl" and rows[0]["tier"] == "A"
    cif = (tmp_path / rows[0]["cif"]).read_text()
    assert cif.startswith("# PROPOSED HYPOTHETICAL COMPOUND, UNVERIFIED")
    text = (tmp_path / "REPORT.md").read_text()
    assert "proposed hypothetical compound, unverified" in text and "tier A" in text
    assert json.loads((tmp_path / "run.json").read_text())["coverage_statement"] == "test coverage"
    assert len((tmp_path / "candidates.jsonl").read_text().splitlines()) == 3


def test_run_config_leaves_out_hydrogen_by_default():
    assert "H" in RunConfig().exclude_elements
    assert "H" in RUN_EXCLUDED_ELEMENTS


def test_cli_parses_run_options():
    args = cli.build_parser().parse_args(["run", "--n", "10", "--seed", "3", "--arms", "ionic=1,orbit=0.5",
                                          "--allow-hydrogen", "--exclude", "Pb,Cd"])
    assert args.n == 10 and args.seed == 3 and args.arms == {"ionic": 1.0, "orbit": 0.5}
    assert args.allow_hydrogen and args.exclude == "Pb,Cd"


def test_cli_rejects_bad_arm_weights():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["run", "--arms", "ionic=x"])


def test_web_export_is_strict_json_with_structures(tmp_path):
    from umgen import web

    good = _candidate("a", "Na", "Cl", 0.01)
    failed = _candidate("b", "K", "Br", 0.0)
    failed.stability = {"ok": False, "e_above_hull": float("nan"), "flags": []}
    summary = {"config": RunConfig(out_dir=tmp_path).to_dict(), "funnel": {"totals": {"generated": 2}},
               "validation": {}, "databases": {"materials_project": {"db_version": "t"}}}
    data = web.build_data(summary, [good, failed])
    assert [c["id"] for c in data["cands"]] == ["a"]          # failed evaluations are not shown
    entry = data["cands"][0]
    assert entry["tier"] == "A" and entry["pid"] == "mp-22862"
    assert len(entry["el"]) == good.nsites and len(entry["x"]) == 3 * good.nsites and len(entry["lat"]) == 9
    json.dumps(data, allow_nan=False)                         # NaN would break the page's JSON.parse
