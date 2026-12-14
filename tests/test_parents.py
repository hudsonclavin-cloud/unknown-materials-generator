"""Tests of the metallic parent sets (``umgen run --parents metal|intermetallic``) and the pieces they touch:
the template-pool filter, the element arm's ``charge_model_parents`` option, phonon targets chosen by
estimated Tc, metal-only recycling, the CLI presets, the report line, and the multi-run explorer export.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Composition, Lattice, Structure

from umgen import cli, report, web
from umgen.config import (DEFAULT_ARMS, MAGNETIC_ELEMENTS, NON_INTERMETALLIC_ELEMENTS, PARENT_SET_ARMS, PARENT_SETS,
                          RunConfig)
from umgen.generate.element import ElementSubstitutionGenerator
from umgen.generate.templates import TemplatePool, intermetallic_elements, parent_set_accepts
from umgen.pipeline import Pipeline, phonon_targets
from umgen.types import Candidate

from test_generate_element import FakeClient, FakeIndex, draw, kept

# The fixture documents carry no is_metal; these stand in for the Materials Project's call.
METALS = {"AlNi3", "MgCu2", "NaCoO2", "Fe3O4"}
NO_CALL = {"CsCl"}


class MetalIndex(FakeIndex):
    def template_rows(self, **kwargs):
        rows = super().template_rows(**kwargs)
        for row in rows:
            formula = Composition(row["formula_pretty"]).reduced_formula
            if formula not in NO_CALL:
                row["is_metal"] = formula in METALS
        return rows


def metal_pool(tmp_path, parents="all", keep=None) -> TemplatePool:
    return TemplatePool(MetalIndex(keep), FakeClient(), tmp_path, parents=parents)


def formulas(pool) -> set[str]:
    return {Composition(r["formula_pretty"]).reduced_formula for r in pool.rows}


# ------------------------------------------------------------------------------------------- the filter
def test_parent_set_accepts():
    metal = {"is_metal": True, "chemsys": "Al-Ni"}
    oxide = {"is_metal": True, "chemsys": "Co-Na-O"}
    salt = {"is_metal": False, "chemsys": "Cl-Na"}
    unknown = {"chemsys": "Cs-Cl"}
    assert all(parent_set_accepts(r, "all") for r in (metal, oxide, salt, unknown))
    assert [parent_set_accepts(r, "metal") for r in (metal, oxide, salt, unknown)] == [True, True, False, False]
    assert [parent_set_accepts(r, "intermetallic") for r in (metal, oxide, salt, unknown)] == [True, False, False, False]
    assert parent_set_accepts({"is_metal": 1, "chemsys": "Al-Ni"}, "metal") is False   # exactly True only
    with pytest.raises(ValueError):
        parent_set_accepts(metal, "metals")
    assert PARENT_SETS == ("all", "metal", "intermetallic")


def test_intermetallic_elements():
    assert intermetallic_elements(["Al", "Ni"]) and intermetallic_elements(["Nb", "Si", "B", "C", "P", "Sb", "As"])
    for anion_former in sorted(NON_INTERMETALLIC_ELEMENTS):
        assert not intermetallic_elements(["Nb", anion_former])
    assert intermetallic_elements(Composition("Nb3Sn").elements)


def test_pool_draws_only_from_the_parent_set(tmp_path):
    everything = metal_pool(tmp_path / "a")
    metals = metal_pool(tmp_path / "m", "metal")
    inter = metal_pool(tmp_path / "i", "intermetallic")
    assert formulas(metals) == METALS and formulas(inter) == {"AlNi3", "MgCu2"}
    assert "CsCl" in formulas(everything) and len(everything.rows) > len(metals.rows)
    assert metals.parents == "metal" and everything.parents == "all"
    rng = np.random.default_rng(0)
    drawn = {Composition(metals.sample_row(rng)["formula_pretty"]).reduced_formula for _ in range(200)}
    assert drawn == METALS
    with pytest.raises(ValueError):
        metal_pool(tmp_path / "x", "metallic")


def test_recycled_survivors_join_a_filtered_pool(tmp_path):
    pool = metal_pool(tmp_path, "intermetallic")
    structure = Structure(Lattice.cubic(3.6), ["Al", "Ni", "Ni", "Ni"],
                          [[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    child = structure.copy()
    child.replace_species({"Ni": "Pd"})
    pool.add_structure("umgen:x", child, {"formula_pretty": "AlPd3"})
    assert pool.row("umgen:x") is not None   # the filter applies to index rows; the run vets what it adds


# --------------------------------------------------------------------------------------- the element arm
def test_element_arm_takes_metallic_parents_with_a_charge_model_when_asked(tmp_path):
    pool = metal_pool(tmp_path, "metal", keep=("NaCoO2",))
    default = ElementSubstitutionGenerator(pool)
    assert kept(draw(default, seed=1, n=20)) == [] and default.stats == {"parent_has_charge_model": 20}

    metal_mode = ElementSubstitutionGenerator(pool, charge_model_parents=True)
    made = kept(draw(metal_mode, seed=1, n=20))
    assert made and metal_mode.stats["ok"] == len(made)
    for c in made:
        assert c.meta["reason"] == "charge_model_not_used" and c.oxidation_states is None
        assert "O" in c.elements                          # oxygen is never replaced by this arm
        assert c.template_formula == "NaCoO2"


def test_element_arm_keeps_its_reasons_for_parents_without_a_model(tmp_path):
    pool = metal_pool(tmp_path, "intermetallic", keep=("AlNi3",))
    made = kept(draw(ElementSubstitutionGenerator(pool, charge_model_parents=True), seed=2, n=10))
    assert made and {c.meta["reason"] for c in made} == {"intermetallic"}


# ------------------------------------------------------------------------------------------ phonon picks
def _unknown(cid: str, e_hull: float, tc: float | None = None, applicable: bool = True, flags=()) -> Candidate:
    s = Structure(Lattice.cubic(4.0), ["Nb", "Sn"], [[0, 0, 0], [.5, .5, .5]])
    c = Candidate(cid=cid, arm="element", structure=s, initial_structure=s.copy())
    c.stability = {"ok": True, "e_above_hull": e_hull}
    if tc is not None:
        c.eph = {"applicable": applicable, "tc_k": tc, "flags": list(flags)}
    return c


def test_phonon_targets_by_hull_and_by_tc():
    a = _unknown("a", 0.00, tc=0.5)
    b = _unknown("b", 0.03, tc=9.0)
    c = _unknown("c", 0.01, tc=12.0, flags=["eph_magnetic_elements:Ni"])
    d = _unknown("d", 0.02, tc=4.0)
    e = _unknown("e", 0.005, tc=30.0, applicable=False)       # expected insulator: its Tc means nothing
    f = _unknown("f", 0.04)                                     # no estimate
    pool = [a, b, c, d, e, f]
    assert [x.cid for x in phonon_targets(pool, 3, "hull")] == ["a", "e", "c"]
    assert [x.cid for x in phonon_targets(pool, 3, "tc")] == ["b", "d", "a"]
    assert [x.cid for x in phonon_targets(pool, 5, "tc")] == ["b", "d", "a", "c", "e"]   # magnetic last, then by hull
    assert [x.cid for x in phonon_targets(pool, 9, "tc")] == ["b", "d", "a", "c", "e", "f"]
    assert phonon_targets(pool, 0, "tc") == []
    plain = [_unknown("p", 0.02), _unknown("q", 0.01)]
    assert [x.cid for x in phonon_targets(plain, 2, "tc")] == ["q", "p"]   # without estimates: hull order
    with pytest.raises(ValueError):
        phonon_targets(pool, 2, "lambda")


# -------------------------------------------------------------------------------------------- recycling
class RecordingPool:
    def __init__(self):
        self.added = []
        self.rows = []

    def add_structure(self, pseudo_id, structure, row=None):
        self.added.append(row["formula_pretty"])


def _survivor(cid: str, species: list[str]) -> Candidate:
    s = Structure(Lattice.cubic(4.0), species, [[0, 0, 0], [.5, .5, .5]])
    c = Candidate(cid=cid, arm="element", structure=s, initial_structure=s.copy())
    c.stability = {"ok": True, "e_above_hull": 0.01}
    c.relax = {"ok": True, "flags": [], "energy_total": -10.0}
    c.status = "relaxed"
    return c


@pytest.mark.parametrize("parents, gate, expected", [
    ("all", None, ["NbSn", "NaCl", "NbO"]),
    ("metal", [0.9, 0.1, 0.8], ["NbSn", "NbO"]),
    ("intermetallic", [0.9, 0.1, 0.8], ["NbSn"]),
    ("intermetallic", None, ["NbSn"]),          # no gate: the composition test alone
    ("metal", None, ["NbSn", "NaCl", "NbO"]),   # no gate: every survivor
])
def test_recycle_offers_only_survivors_of_the_parent_set(monkeypatch, tmp_path, parents, gate, expected):
    from umgen.eph import model as eph_model

    monkeypatch.setattr(eph_model, "metal_probability",
                        lambda comps, cache_dir: None if gate is None else np.array(gate[:len(list(comps))]))
    pipe = Pipeline(RunConfig(parents=parents, cache_dir=tmp_path), progress=lambda m: None)
    pipe.pool = RecordingPool()
    pipe.recycle([_survivor("1", ["Nb", "Sn"]), _survivor("2", ["Na", "Cl"]), _survivor("3", ["Nb", "O"])])
    assert pipe.pool.added == expected


# ------------------------------------------------------------------------------------------------- CLI
class FakePipeline:
    seen: list[RunConfig] = []

    def __init__(self, config):
        FakePipeline.seen.append(config)

    def run(self, resume=False, command=""):
        return {"written": {"unknown": 0}}


@pytest.mark.parametrize("argv, arms, phonons_by", [
    ([], DEFAULT_ARMS, "hull"),
    (["--parents", "metal"], PARENT_SET_ARMS["metal"], "tc"),
    (["--parents", "intermetallic"], {"element": 1.0}, "tc"),
    (["--parents", "metal", "--arms", "ionic=1", "--phonons-by", "hull"], {"ionic": 1.0}, "hull"),
    (["--phonons-by", "tc"], DEFAULT_ARMS, "tc"),
])
def test_cli_parent_presets(monkeypatch, tmp_path, argv, arms, phonons_by):
    import umgen.pipeline

    monkeypatch.setattr(umgen.pipeline, "Pipeline", FakePipeline)
    FakePipeline.seen.clear()
    assert cli.main(["--cache-dir", str(tmp_path), "run", "--out", str(tmp_path / "out"), *argv]) == 0
    config = FakePipeline.seen[-1]
    assert config.arms == arms and config.phonons_by == phonons_by
    assert config.parents == (argv[argv.index("--parents") + 1] if "--parents" in argv else "all")


def test_cli_exclude_magnetic_shorthand(monkeypatch, tmp_path):
    import umgen.pipeline

    monkeypatch.setattr(umgen.pipeline, "Pipeline", FakePipeline)
    FakePipeline.seen.clear()
    assert cli.main(["--cache-dir", str(tmp_path), "run", "--out", str(tmp_path / "o"), "--parents", "metal",
                     "--exclude", "magnetic,Bi"]) == 0
    excluded = set(FakePipeline.seen[-1].exclude_elements)
    assert MAGNETIC_ELEMENTS <= excluded and "Bi" in excluded and "H" in excluded
    assert "magnetic" not in excluded


def test_preset_weights_cover_known_arms_only():
    for parents, arms in PARENT_SET_ARMS.items():
        assert parents in PARENT_SETS and set(arms) <= set(DEFAULT_ARMS) and sum(arms.values()) > 0
    for parents in ("metal", "intermetallic"):
        assert "denovo" not in PARENT_SET_ARMS[parents]       # the de novo arm draws no parents


# ---------------------------------------------------------------------------------------------- report
def test_report_states_the_parent_set():
    summary = {"config": {"parents": "metal", "arms": {"element": 0.7, "ionic": 0.15, "orbit": 0.15},
                          "phonons_top": 8, "phonons_by": "tc"},
               "parent_pool": {"set": "metal", "parents": 14211, "structure_types": 1914}}
    text = report._parent_text(summary)
    assert "Parent set: metal" in text and "14,211 parents in 1,914 structure types" in text
    assert "element 0.7, ionic 0.15, orbit 0.15" in text and "highest estimated Tc first" in text
    assert "does not guarantee a metallic candidate" in text
    old = report._parent_text({"config": {"arms": DEFAULT_ARMS, "phonons_top": 6}})
    assert old.startswith("Parent set: all") and "closest to the hull" in old and "guarantee" not in old


# ------------------------------------------------------------------------------------------ explorer page
def _write_run(run_dir: Path, seed: int, parents: str, exclude=()) -> None:
    from test_report_cli import _candidate

    run_dir.mkdir(parents=True)
    summary = {"config": {"seed": seed, "parents": parents, "exclude_elements": list(exclude), "ehull_keep": 0.1,
                          "arms": PARENT_SET_ARMS[parents]},
               "funnel": {"totals": {"generated": 1234}}, "parent_pool": {"set": parents, "parents": 10},
               "command": "umgen run --note '</script><!-- <b>'"}
    (run_dir / "run.json").write_text(json.dumps(summary))
    cands = [_candidate(f"s{seed}-a", "Na", "Cl", 0.01), _candidate(f"s{seed}-b", "K", "Br", 0.02)]
    (run_dir / "candidates.jsonl").write_text("".join(json.dumps(c.to_dict()) + "\n" for c in cands))


def test_run_label():
    assert web.run_label({"config": {"seed": 2, "parents": "metal", "exclude_elements": sorted(MAGNETIC_ELEMENTS)},
                          "funnel": {"totals": {"generated": 400}}}) \
        == "Seed 2 · metallic parents, no magnetic elements · 400 draws"
    assert web.run_label({"config": {"seed": 1}}) == "Seed 1 · all parents"


def test_export_one_run_keeps_the_plain_format_and_several_make_a_bundle(tmp_path):
    _write_run(tmp_path / "seed-1", 1, "all")
    _write_run(tmp_path / "seed-2-metal", 2, "metal", MAGNETIC_ELEMENTS)
    one = json.loads(web.export(tmp_path / "seed-1", tmp_path / "w1").read_text())
    assert "bundle" not in one and one["meta"]["parents"] == "all" and len(one["cands"]) == 2
    assert not (tmp_path / "w1" / web.STANDALONE_NAME).exists()          # no page in the folder: nothing to embed in

    both = json.loads(web.export([tmp_path / "seed-1", tmp_path / "seed-2-metal"], tmp_path / "w2").read_text())
    assert both["bundle"] == 1 and [r["key"] for r in both["runs"]] == ["seed-1", "seed-2-metal"]
    assert both["runs"][1]["label"].startswith("Seed 2 · metallic parents, no magnetic elements")
    assert both["runs"][1]["data"]["meta"]["arms"] == PARENT_SET_ARMS["metal"]
    with pytest.raises(ValueError):
        web.build_bundle([tmp_path / "seed-1", tmp_path / "seed-1"])
    with pytest.raises(ValueError):
        web.build_bundle([])


def test_standalone_page_embeds_the_data_safely(tmp_path):
    _write_run(tmp_path / "seed-1", 1, "all")
    _write_run(tmp_path / "seed-2-metal", 2, "metal")
    page_dir = tmp_path / "web"
    page_dir.mkdir()
    page = Path(__file__).resolve().parents[1] / "web" / "index.html"
    (page_dir / "index.html").write_text(page.read_text(encoding="utf-8"), encoding="utf-8")
    web.export([tmp_path / "seed-1", tmp_path / "seed-2-metal"], page_dir)
    html = (page_dir / web.STANDALONE_NAME).read_text(encoding="utf-8")
    start = html.index('<script id="umgen-data" type="application/json">') + len('<script id="umgen-data" type="application/json">')
    end = html.index("</script>", start)
    payload = html[start:end]
    assert "<" not in payload                                   # nothing in the data can close the element
    data = json.loads(payload)
    assert data["runs"][0]["data"]["meta"]["command"] == "umgen run --note '</script><!-- <b>'"
    assert data == json.loads((page_dir / "data.json").read_text())
    assert html.index("umgen-data") < html.index("\n<script>")  # the data comes before the page's code
    assert 'document.getElementById("umgen-data")' in html
    with pytest.raises(ValueError):
        web.embed(html, data)                                  # never embedded twice


# ------------------------------------------------------------------------------- phonons after the run
def test_phonon_checks_after_the_run(tmp_path, monkeypatch):
    import umgen.phonons
    import umgen.relax
    from umgen import pipeline
    from test_report_cli import _candidate, _summary

    outage = {"status": "error", "count": 0, "detail": "HTTP 503", "ids": [], "extra": {"transient": True}}
    low_tc = _candidate("a", "Na", "Cl", 0.01)
    pending = _candidate("b", "K", "Br", 0.02, verdict="inconclusive")
    pending.novelty["sources"]["pubchem"] = outage
    known = _candidate("c", "Rb", "I", 0.0, verdict="computed")
    high = _candidate("d", "Cs", "F", 0.30)                                    # above the hull limit
    for c, tc in ((low_tc, 1.0), (pending, 5.0), (known, 9.0), (high, 9.0)):
        c.eph = {"applicable": True, "tc_k": tc, "flags": []}
    report.write_outputs(tmp_path, [low_tc, pending, known, high], _summary(tmp_path, unknown=1))
    checked = []

    def fake_check(structure, calc):
        formula = structure.composition.reduced_formula
        checked.append(formula)
        return {"ok": True, "dynamically_stable": formula != "KBr"}

    monkeypatch.setattr(umgen.phonons, "phonon_check", fake_check)
    monkeypatch.setattr(umgen.relax, "get_calculator", lambda model, cache_dir: None)
    result = pipeline.add_phonon_checks(tmp_path, tmp_path / "cache", top=5, by="tc", progress=lambda m: None)
    assert checked == ["KBr", "NaCl"]                     # highest Tc first; known and above-limit ones left out
    assert result["results"] == {"KBr": False, "NaCl": True}
    rows = {json.loads(line)["formula"]: json.loads(line) for line in (tmp_path / "candidates.jsonl").open()}
    assert rows["KBr"]["phonons"]["dynamically_stable"] is False and "dynamically_unstable" in rows["KBr"]["flags"]
    assert rows["KBr"]["meta"]["phonon_pick"] == "estimated_tc"
    summary = json.loads((tmp_path / "run.json").read_text())
    assert summary["phonons_after_run"]["checked"] == 2 and summary["phonons_after_run"]["by"] == "tc"
    # everything eligible is checked now
    assert pipeline.add_phonon_checks(tmp_path, tmp_path / "cache", top=5, progress=lambda m: None)["checked"] == 0
