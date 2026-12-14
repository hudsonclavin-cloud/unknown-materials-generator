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


def _summary(tmp_path, unknown: int = 0, arm: str = "ionic") -> dict:
    return {"config": RunConfig(out_dir=tmp_path).to_dict(), "coverage_statement": "test coverage",
            "funnel": {"totals": {"unknown": unknown}, "by_arm": {arm: {"unknown": unknown}}, "rejected_by_reason": {}},
            "validation": {"calibration": cf.prior_calibration(0.1).to_dict()}, "not_checked": [],
            "databases": {"materials_project": {"db_version": "test"}}, "hull": "test", "model": {"name": "m"}}


def test_rewriting_a_run_removes_cifs_of_candidates_no_longer_listed(tmp_path):
    first = [_candidate("a", "Na", "Cl", 0.01), _candidate("b", "K", "Br", 0.02)]
    report.write_outputs(tmp_path, first, _summary(tmp_path))
    (tmp_path / "cifs" / "my_own_notes.cif").write_text("kept")   # not named the way write_outputs names files
    assert len(list((tmp_path / "cifs").glob("*.cif"))) == 3
    # a recheck finds "a" in the literature: "b" moves up to rank 1 and the old files must go
    second = [_candidate("a", "Na", "Cl", 0.01, verdict="literature"), _candidate("b", "K", "Br", 0.02)]
    report.write_outputs(tmp_path, second, _summary(tmp_path))
    names = sorted(p.name for p in (tmp_path / "cifs").glob("*.cif"))
    assert names == ["001_KBr_b.cif", "my_own_notes.cif"]
    rows = list(csv.DictReader((tmp_path / "unknown_candidates.csv").open()))
    assert [r["cif"] for r in rows] == ["cifs/001_KBr_b.cif"]


def test_recheck_searches_only_unsearched_unknowns_and_rewrites_the_run(tmp_path, monkeypatch):
    from umgen import pipeline
    from umgen.mp import index as mp_index
    from umgen.novelty import cascade

    searched = _candidate("a", "Na", "Cl", 0.01)
    found = _candidate("b", "K", "Br", 0.02, novelty_flags=["no_literature_search"])
    still = _candidate("c", "Rb", "I", 0.03, novelty_flags=["no_literature_search"])
    report.write_outputs(tmp_path, [searched, found, still], _summary(tmp_path, unknown=3))
    calls = []

    class FakeChecker:
        def __init__(self, *args, **kwargs):
            pass

        def check(self, formula, structure, use_openalex=False):
            calls.append((formula, use_openalex))
            verdict = "literature" if formula == "KBr" else "unknown"
            return {"verdict": verdict, "in_mp": False, "flags": [], "analogs": [], "sources": {}}

        def coverage_statement(self):
            return "fake literature source"

    monkeypatch.setattr(mp_index.MPIndex, "load", classmethod(lambda cls, cache_dir: None))
    monkeypatch.setattr(cascade, "NoveltyChecker", FakeChecker)
    result = pipeline.complete_literature_search(tmp_path, tmp_path / "cache")
    assert calls == [("KBr", True), ("RbI", True)]       # the already-searched NaCl is left alone
    assert result["searched"] == 2 and result["changed"] == {"KBr": "literature"}
    summary = json.loads((tmp_path / "run.json").read_text())
    assert summary["funnel"]["totals"]["unknown"] == 2 and summary["funnel"]["by_arm"]["ionic"]["unknown"] == 2
    assert "umgen recheck" in summary["coverage_statement"]
    rows = list(csv.DictReader((tmp_path / "unknown_candidates.csv").open()))
    assert [r["formula"] for r in rows] == ["NaCl", "RbI"]
    assert all("no_literature_search" not in r["novelty_flags"] for r in rows)
    # nothing is left to search, so a second recheck changes nothing
    assert pipeline.complete_literature_search(tmp_path, tmp_path / "cache")["searched"] == 0
    assert json.loads((tmp_path / "run.json").read_text()) == summary


def test_recheck_failed_retries_candidates_a_source_outage_left_inconclusive(tmp_path, monkeypatch):
    from umgen import pipeline
    from umgen.mp import index as mp_index
    from umgen.novelty import cascade

    outage = {"pubchem": {"status": "error", "count": 0, "detail": "HTTP 503", "ids": [], "extra": {"transient": True}}}
    ok = _candidate("a", "Na", "Cl", 0.01)
    down = _candidate("b", "K", "Br", 0.02, verdict="inconclusive")
    down.novelty["sources"].update(outage)
    still_down = _candidate("c", "Rb", "I", 0.03, verdict="inconclusive")
    still_down.novelty["sources"].update(outage)
    too_high = _candidate("d", "Cs", "F", 0.30, verdict="inconclusive")       # above the run's hull limit
    too_high.novelty["sources"].update(outage)
    report.write_outputs(tmp_path, [ok, down, still_down, too_high], _summary(tmp_path, unknown=1))
    calls = []

    class FakeChecker:
        def __init__(self, *args, **kwargs):
            pass

        def check(self, formula, structure, use_openalex=False):
            calls.append(formula)
            if formula == "RbI":
                return {"verdict": "inconclusive", "in_mp": False, "flags": [], "analogs": [], "sources": outage}
            return {"verdict": "unknown", "in_mp": False, "flags": [], "analogs": [], "sources": {}}

        def coverage_statement(self):
            return "fake sources"

    monkeypatch.setattr(mp_index.MPIndex, "load", classmethod(lambda cls, cache_dir: None))
    monkeypatch.setattr(cascade, "NoveltyChecker", FakeChecker)
    # without --failed nothing qualifies: every unknown already has its literature search
    assert pipeline.complete_literature_search(tmp_path, tmp_path / "cache")["searched"] == 0 and calls == []
    assert pipeline.failed_sources(down) == ["pubchem"] and pipeline.failed_sources(ok) == []
    result = pipeline.complete_literature_search(tmp_path, tmp_path / "cache", retry_failed=True)
    assert calls == ["KBr", "RbI"] and result["retried_failed"] == 2 and result["changed"] == {"KBr": "unknown"}
    summary = json.loads((tmp_path / "run.json").read_text())
    assert summary["funnel"]["totals"]["unknown"] == 2 and summary["funnel"]["by_arm"]["ionic"]["unknown"] == 2
    assert "2 left inconclusive by a failed source" in summary["coverage_statement"]
    rows = list(csv.DictReader((tmp_path / "unknown_candidates.csv").open()))
    assert [r["formula"] for r in rows] == ["NaCl", "KBr"]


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


def _with_coupling(c: Candidate, p_metal: float, tc: float) -> Candidate:
    c.eph = {"model": "m", "p_metal": p_metal, "applicable": p_metal >= 0.5, "lambda": 0.9, "omega_log_k": 210.0,
             "omega_2_k": 300.0, "tc_k": tc, "tc_interval_k": [tc / 2, tc * 2], "tc_from_parts_mu010_k": tc,
             "tc_from_parts_mu013_k": tc * 0.8, "spread_ln1p_tc": 0.1, "flags": [] if p_metal >= 0.5 else
             ["eph_insulator_expected"]}
    return c


def test_coupling_columns_and_section(tmp_path):
    metal = _with_coupling(_candidate("a", "Na", "Cl", 0.01), 0.8, 7.5)
    insulator = _with_coupling(_candidate("b", "K", "Br", 0.02), 0.1, 30.0)
    plain = _candidate("c", "Rb", "I", 0.03)
    summary = _summary(tmp_path, unknown=3)
    summary["coupling"] = {"estimated": 2, "expected_metals": 1, "model": "m",
                           "test": {"rows": 10, "tc_mae_k": 2.5, "tc_spearman": 0.85},
                           "reference_network_same_split": {"tc_mae_k": 2.095}, "gate_test": {"auc": 0.94}}
    report.write_outputs(tmp_path, [metal, insulator, plain], summary)
    rows = {r["formula"]: r for r in csv.DictReader((tmp_path / "unknown_candidates.csv").open())}
    assert rows["NaCl"]["eph_tc_k"] == "7.5" and rows["NaCl"]["eph_tc_80pct_k"] == "3.75-15.0"
    assert rows["KBr"]["p_metal"] == "0.1" and rows["KBr"]["eph_tc_k"] == ""   # an insulator gets no Tc
    assert rows["KBr"]["eph_flags"] == "eph_insulator_expected"
    assert rows["RbI"]["p_metal"] == ""
    text = (tmp_path / "REPORT.md").read_text()
    assert "Estimated electron-phonon coupling" in text and "1 of 3 unknown candidates are expected to be metals" in text
    assert "| NaCl |" in text.replace("  ", " ") or "NaCl" in text.split("Estimated electron-phonon coupling")[1]


def test_report_says_when_coupling_was_not_estimated(tmp_path):
    summary = _summary(tmp_path, unknown=1)
    summary["coupling"] = {"estimated": 0, "note": "not estimated: the coupling model was not trained in this cache"}
    report.write_outputs(tmp_path, [_candidate("a", "Na", "Cl", 0.01)], summary)
    assert "not estimated: the coupling model was not trained" in (tmp_path / "REPORT.md").read_text()


def test_web_export_carries_coupling(tmp_path):
    from umgen import web

    metal = _with_coupling(_candidate("a", "Na", "Cl", 0.01), 0.8, 7.5)
    summary = {"config": RunConfig(out_dir=tmp_path).to_dict(), "funnel": {"totals": {}}, "validation": {},
               "databases": {"materials_project": {}},
               "coupling": {"estimated": 1, "expected_metals": 1, "test": {"rows": 10, "tc_mae_k": 2.5},
                            "reference_network_same_split": {"tc_mae_k": 2.095}, "gate_test": {"auc": 0.94},
                            "data": {"citation": "Gao et al."}}}
    data = web.build_data(summary, [metal, _candidate("b", "K", "Br", 0.0)])
    eph = {c["id"]: c["eph"] for c in data["cands"]}
    assert eph["a"]["ap"] and eph["a"]["tc"] == 7.5 and eph["a"]["lo"] == 3.75 and eph["b"] is None
    assert data["coupling"]["metals"] == 1 and data["coupling"]["ref"]["tc_mae_k"] == 2.095
    assert web.build_data({"config": {}}, [])["coupling"] is None
    json.dumps(data, allow_nan=False)


def test_cli_parses_eph_commands(tmp_path):
    p = cli.build_parser()
    a = p.parse_args(["eph", "qe", "results/seed-1", "000001", "--out", str(tmp_path)])
    assert a.command == "eph" and a.eph_command == "qe" and a.cid == "000001" and a.relaxed is None
    assert p.parse_args(["eph", "lambda", "lambda.out"]).broadening == 0.030
    assert p.parse_args(["eph", "moments", "x.a2f", "--column", "6"]).column == 6
    assert p.parse_args(["run", "--no-coupling"]).no_coupling


def test_cli_eph_lambda_and_moments(tmp_path, capsys):
    import math

    lam = tmp_path / "lambda"
    lam.write_text(" Broadening   0.0200 lambda       2.6031 dos(Ef) 23.5174 omega_ln [K]     80.6585\n"
                   " Broadening   0.0300 lambda       2.2650 dos(Ef) 22.1001 omega_ln [K]     82.8000\n")
    assert cli.main(["eph", "lambda", str(lam)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["headline"]["lambda"] == 2.265 and out["headline"]["tc_modified_mcmillan_mu010"] > 0
    a2f = tmp_path / "x.a2f"
    a2f.write_text("\n".join(f"{x:.4f} {0.4 * math.exp(-((x - 15) / 3) ** 2):.6f}" for x in
                             [0.5 + 0.1 * i for i in range(400)]) + "\n")
    assert cli.main(["eph", "moments", str(a2f)]) == 0
    m = json.loads(capsys.readouterr().out)
    assert 0 < m["lambda"] < 2 and m["omega_log_k"] > 0 and "tc_allen_dynes_mu010" in m
