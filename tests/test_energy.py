"""Tests for umgen.energy: the MP +U rule, MP2020 corrections and energy above the MP hull.

The central check is the known-answer test: real Materials Project structures with MP's own
uncorrected energies go through the correction path, and MP's stored corrected energy and
``energy_above_hull`` must come back. Offline it runs on 57 materials against the fixture index,
``slow`` on 137 against the full cached index, ``live`` on a random sample fetched from the API.
"""
from __future__ import annotations

import gzip
import json
import math
import random
from collections import Counter
from pathlib import Path

import pytest
from pymatgen.core import Composition, Lattice, Structure

from umgen.config import default_cache_dir
from umgen.energy import evaluate_stability, mp2020_corrected_energy, mp_hubbard_u
from umgen.mp import MPClient, MPIndex
from umgen.mp.client import subsystems
from umgen.mp.index import SUMMARY_FILE, THERMO_FILE

REPO = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data"
HULL = "MP GGA_GGA+U 2026.09.28"
STABILITY_KEYS = ("ok", "e_above_hull", "energy_per_atom_corrected", "formation_energy_per_atom", "decomposition",
                  "n_hull_entries", "hull", "plus_u", "flags", "error")
# MPRelaxSet U values (eV), as verified by the research against MP's own entries
MP_U = {"Co": 3.32, "Cr": 3.7, "Fe": 5.3, "Mn": 3.9, "Mo": 4.38, "Ni": 6.2, "V": 3.25, "W": 6.2}


# =====================================================================================  fixtures
@pytest.fixture(scope="module")
def index() -> MPIndex:
    return MPIndex.load(DATA)


@pytest.fixture(scope="module")
def answers() -> list[dict]:
    with gzip.open(DATA / "mp" / "known_answers.json.gz", "rt", encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def offline_answers(answers) -> list[dict]:
    return [a for a in answers if a["in_fixture_index"]]


@pytest.fixture(scope="module")
def real_index() -> MPIndex:
    for cache in (default_cache_dir(), REPO / ".umgen_cache"):
        if (cache / "mp" / SUMMARY_FILE).is_file() and (cache / "mp" / THERMO_FILE).is_file():
            return MPIndex.load(cache)
    pytest.skip("full Materials Project index not in the cache directory (run `umgen index`)")


def structure_of(answer: dict) -> Structure:
    s = answer["structure"]
    return Structure(s["lattice"], s["species"], s["frac_coords"])


def by_formula(answers: list[dict], formula: str, kind: str | None = None) -> dict:
    hits = [a for a in answers if a["formula_pretty"] == formula and (kind is None or a["kind"] == kind)]
    assert len(hits) == 1, (formula, kind, len(hits))
    return hits[0]


def total_uncorrected(answer: dict) -> float:
    return answer["uncorrected_energy_per_atom"] * answer["nsites"]


def rock_salt(a: float = 5.64, cation: str = "Na", anion: str = "Cl") -> Structure:
    """Primitive (two-atom) rock-salt cell with cubic lattice constant ``a``."""
    h = a / 2
    return Structure(Lattice([[0, h, h], [h, 0, h], [h, h, 0]]), [cation, anion], [[0, 0, 0], [0.5, 0.5, 0.5]])


# =====================================================================================  +U rule
@pytest.mark.parametrize("formula, expected", [
    ("Fe2O3", {"Fe": 5.3}), ("FeF3", {"Fe": 5.3}), ("LiFePO4", {"Fe": 5.3}), ("LiCoO2", {"Co": 3.32}),
    ("V2O5", {"V": 3.25}), ("WO3", {"W": 6.2}), ("MoO3", {"Mo": 4.38}), ("Cr2O3", {"Cr": 3.7}),
    ("Mn3O4", {"Mn": 3.9}), ("KNiF3", {"Ni": 6.2}), ("LiFeCoO4", {"Fe": 5.3, "Co": 3.32}),
    ("FeOCl", {"Fe": 5.3}),      # O is more electronegative than Cl: the oxide rule applies
    ("FeS2", {}), ("MoS2", {}), ("FeCl3", {}), ("Fe3N", {}), ("TiFe", {}), ("Fe", {}),   # no O or F on top: plain GGA
    ("TiO2", {}), ("NaCl", {}), ("O2", {}), ("CaF2", {}),                                # O or F but no +U metal
])
def test_mp_hubbard_u_rule(formula, expected):
    assert mp_hubbard_u(formula) == expected
    assert mp_hubbard_u(Composition(formula)) == expected


def test_mp_hubbard_u_values_are_the_mprelaxset_table():
    for anion in ("O", "F"):
        for metal, u in MP_U.items():
            assert mp_hubbard_u(f"{metal}{anion}2") == {metal: u}
    assert all(isinstance(v, float) for v in mp_hubbard_u("Fe2O3").values())
    # decorated species and structures' compositions work too
    assert mp_hubbard_u(Composition({"Fe3+": 2, "O2-": 3})) == {"Fe": 5.3}
    assert mp_hubbard_u(rock_salt(4.2, "Ni", "O").composition) == {"Ni": 6.2}
    assert mp_hubbard_u(Composition()) == {}


def test_mp_hubbard_u_matches_mp_run_type_for_every_fixture_row(index):
    """The research check (3,199 of 3,199 run types) repeated on the 2,603 real thermo rows of the fixture."""
    rows = [row for chemsys in sorted(index._thermo_by_chemsys) for row in index.thermo_rows(chemsys)]
    counts = Counter()
    for row in rows:
        rule = "GGA+U" if mp_hubbard_u(Composition(row["composition"])) else "GGA"
        counts[(row["energy_type"], rule)] += 1
    assert counts == {("GGA", "GGA"): 1380, ("GGA+U", "GGA+U"): 1223}


# =====================================================================================  MP2020 corrections
def test_mp2020_known_values(answers):
    nacl = by_formula(answers, "NaCl")
    assert nacl["nsites"] == 2 and nacl["uncorrected_energy_per_atom"] == pytest.approx(-3.388147555, abs=1e-9)
    corrected = mp2020_corrected_energy(structure_of(nacl), total_uncorrected(nacl))
    # a TOTAL energy: two atoms, one Cl carrying the -0.614 eV anion correction
    assert corrected == pytest.approx(2 * -3.388147555 - 0.614, abs=1e-8)
    assert corrected / 2 == pytest.approx(-3.695147555, abs=1e-8)

    hematite = by_formula(answers, "Fe2O3")
    assert hematite["nsites"] == 10 and hematite["energy_type"] == "GGA+U"
    corrected = mp2020_corrected_energy(structure_of(hematite), total_uncorrected(hematite))
    # 6 O x -0.687 (oxide) + 4 Fe x -2.256 (GGA/GGA+U mixing) = -13.146 eV for the 10-atom cell
    assert corrected == pytest.approx(10 * -6.74927644 - 13.146, abs=1e-6)
    assert corrected / 10 == pytest.approx(-8.06387644, abs=1e-7)

    alloy = by_formula(answers, "TiFe")
    assert mp2020_corrected_energy(structure_of(alloy), total_uncorrected(alloy)) == pytest.approx(total_uncorrected(alloy))


def test_mp2020_reproduces_mp_corrected_energy_for_all_known_answers(answers):
    """137 real MP entries: uncorrected energy in, MP's stored corrected energy out (no hull needed)."""
    worst = 0.0
    for a in answers:
        corrected = mp2020_corrected_energy(structure_of(a), total_uncorrected(a))
        worst = max(worst, abs(corrected / a["nsites"] - a["energy_per_atom"]))
    assert len(answers) == 137 and worst < 1e-6
    corrections = Counter(name for a in answers for name in a["mp_adjustments"])
    # the set exercises every kind of correction MP applied to these entries
    for needed in ("oxide", "F", "Cl", "S", "N", "Se", "Te", "Br", "I", "H", "Si", "superoxide"):
        assert corrections[f"MP2020 anion correction ({needed})"] >= 1
    for metal in MP_U:
        assert corrections[f"MP2020 GGA/GGA+U mixing correction ({metal})"] >= 1


def test_mp2020_distinguishes_sulfate_from_sulfide_and_peroxide_from_oxide(answers):
    def correction_per_formula_unit(formula, kind=None):
        a = by_formula(answers, formula, kind)
        z = a["nsites"] / Composition(formula).num_atoms
        return (mp2020_corrected_energy(structure_of(a), total_uncorrected(a)) - total_uncorrected(a)) / z

    assert correction_per_formula_unit("ZnS") == pytest.approx(-0.503)                  # sulfide: S corrected
    assert correction_per_formula_unit("BaSO4") == pytest.approx(4 * -0.687)            # sulfate: O only, no S term
    assert correction_per_formula_unit("ZnO") == pytest.approx(-0.687)
    assert correction_per_formula_unit("ZnO2") == pytest.approx(2 * -0.161)             # O-O 1.3 A: superoxide value


def test_mp2020_corrects_only_the_most_electronegative_anion():
    """The deliberate ``oxidation_states = {}`` recipe: it is what MP's stored energies contain.

    pymatgen's default (guessed oxidation states) would also correct N here; that disagreed with MP
    for 5 to 6% of random entries in the research, this recipe for 0.2%.
    """
    ticln = Structure(Lattice.orthorhombic(3.3, 3.9, 8.0), ["Ti", "Ti", "N", "N", "Cl", "Cl"],
                      [[0, 0, 0.1], [0.5, 0.5, 0.9], [0.5, 0, 0.05], [0, 0.5, 0.95], [0, 0, 0.33], [0.5, 0.5, 0.67]])
    assert mp2020_corrected_energy(ticln, -40.0) == pytest.approx(-40.0 + 2 * -0.614)   # Cl only, not N (-0.361)


def test_mp2020_ignores_decoration_and_does_not_touch_the_input(answers):
    a = by_formula(answers, "LiCoO2")
    plain = structure_of(a)
    decorated = plain.copy()
    decorated.add_oxidation_state_by_element({"Li": 1, "Co": 3, "O": -2})
    decorated.add_site_property("magmom", [0.5] * len(decorated))
    before = decorated.as_dict()
    energy = total_uncorrected(a)
    assert mp2020_corrected_energy(decorated, energy) == pytest.approx(mp2020_corrected_energy(plain, energy), abs=1e-12)
    assert decorated.as_dict() == before


def test_mp2020_rejects_bad_input(answers):
    nacl = rock_salt()
    for bad in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError, match="not finite"):
            mp2020_corrected_energy(nacl, bad)
    disordered = Structure(Lattice.cubic(5.64), [{"Na": 0.5, "K": 0.5}, "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    with pytest.raises(ValueError, match="partially occupied or mixed"):
        mp2020_corrected_energy(disordered, -7.0)


def test_mp2020_scheme_rejection_becomes_value_error(monkeypatch):
    import umgen.energy as energy_module

    # a U value the scheme does not expect is what pymatgen rejects with a CompatibilityError
    monkeypatch.setattr(energy_module, "mp_hubbard_u", lambda composition: {"Fe": 4.0})
    with pytest.raises(ValueError, match="MP2020 correction rejected Fe2O3"):
        mp2020_corrected_energy(Structure(Lattice.cubic(4.0), ["Fe", "Fe", "O", "O", "O"],
                                          [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]]), -30.0)


# =====================================================================================  evaluate_stability: known answers
def test_known_answer_set_is_mixed(offline_answers):
    classes = Counter(a["class"] for a in offline_answers)
    energy_types = Counter(a["energy_type"] for a in offline_answers)
    assert len(offline_answers) == 57
    assert energy_types == {"GGA": 34, "GGA+U": 23}
    assert classes["oxide_U"] >= 10 and classes["oxide_noU"] >= 5 and classes["sulfide"] >= 3
    assert classes["chloride"] >= 2 and classes["fluoride"] >= 4 and classes["nitride"] >= 3 and classes["intermetallic"] >= 5
    assert sum(1 for a in offline_answers if a["energy_above_hull"] > 0.1) >= 10       # clearly unstable ones too
    assert sum(1 for a in offline_answers if a["energy_above_hull"] == 0.0) >= 25


def test_known_answers_reproduce_mp_energy_above_hull(index, offline_answers):
    """MP structure + MP uncorrected energy -> MP's own energy_above_hull (contract: within 1e-3 eV/atom)."""
    worst_hull = worst_energy = worst_formation = 0.0
    for a in offline_answers:
        result = evaluate_stability(structure_of(a), total_uncorrected(a), "uncorrected", index)
        assert tuple(result) == STABILITY_KEYS
        assert result["ok"] is True and result["error"] is None, (a["formula_pretty"], result)
        assert result["hull"] == HULL
        assert result["plus_u"] == (a["energy_type"] == "GGA+U")
        assert ("plus_u_chemistry" in result["flags"]) == result["plus_u"]
        truth = next(row for row in index.formula_thermo(a["formula_pretty"]) if row["material_id"] == a["material_id"])
        assert truth["energy_above_hull"] == a["energy_above_hull"]
        worst_hull = max(worst_hull, abs(result["e_above_hull"] - truth["energy_above_hull"]))
        worst_energy = max(worst_energy, abs(result["energy_per_atom_corrected"] - truth["energy_per_atom"]))
        worst_formation = max(worst_formation, abs(result["formation_energy_per_atom"] - truth["formation_energy_per_atom"]))
        assert result["n_hull_entries"] == sum(len(index.thermo_rows(sub)) for sub in subsystems(a["chemsys"].split("-")))
        assert sum(p["fraction"] for p in result["decomposition"]) == pytest.approx(1.0, abs=1e-9)
        assert "below_hull_suspicious" not in result["flags"] and "no_reference" not in result["flags"]
    assert worst_hull < 1e-3 and worst_energy < 1e-3 and worst_formation < 1e-3      # the contract's tolerance
    assert max(worst_hull, worst_energy, worst_formation) < 1e-9                     # what is actually achieved


def test_already_corrected_energies_are_used_as_is(index, offline_answers):
    for a in offline_answers:
        result = evaluate_stability(structure_of(a), a["energy_per_atom"] * a["nsites"], "mp2020_corrected", index)
        assert result["ok"] and result["e_above_hull"] == pytest.approx(a["energy_above_hull"], abs=1e-9)
        assert result["energy_per_atom_corrected"] == pytest.approx(a["energy_per_atom"], abs=1e-12)
        assert result["plus_u"] == (a["energy_type"] == "GGA+U")        # the flag describes the chemistry, not the model
    # feeding an uncorrected energy as "corrected" must NOT silently give the same answer for an oxide
    hematite = by_formula(offline_answers, "Fe2O3")
    wrong = evaluate_stability(structure_of(hematite), total_uncorrected(hematite), "mp2020_corrected", index)
    assert wrong["e_above_hull"] == pytest.approx(1.3146, abs=1e-4)     # the 13.146 eV correction over 10 atoms


def test_result_is_plain_json(index, offline_answers):
    a = by_formula(offline_answers, "LiCoO2")
    result = evaluate_stability(structure_of(a), total_uncorrected(a), "uncorrected", index)
    assert json.loads(json.dumps(result)) == result
    assert type(result["e_above_hull"]) is float and type(result["energy_per_atom_corrected"]) is float
    assert type(result["formation_energy_per_atom"]) is float and type(result["n_hull_entries"]) is int
    assert all(type(p["fraction"]) is float and isinstance(p["material_id"], str) for p in result["decomposition"])


# =====================================================================================  evaluate_stability: behaviour
def test_energy_shift_moves_hull_distance_one_to_one(index, offline_answers):
    a = by_formula(offline_answers, "Al2O3", kind="stable_exp")
    structure, n = structure_of(a), a["nsites"]
    assert a["energy_above_hull"] == 0.0
    for shift in (0.05, 0.0, -0.05, -0.25):
        result = evaluate_stability(structure, total_uncorrected(a) + shift * n, "uncorrected", index)
        assert result["ok"] and result["e_above_hull"] == pytest.approx(shift, abs=1e-9)   # per atom, sign kept
        assert ("below_hull_suspicious" in result["flags"]) == (shift < -0.1)
        # the competing phase is MP's own corundum entry, never the candidate itself
        assert result["decomposition"] == [{"formula": "Al2O3", "material_id": a["material_id"], "fraction": 1.0}]


def test_unstable_polymorph_decomposes_into_the_stable_one(index, offline_answers):
    a = by_formula(offline_answers, "Li(CoO2)2")                      # mp-1235745, 0.177 eV/atom above the hull
    result = evaluate_stability(structure_of(a), total_uncorrected(a), "uncorrected", index)
    assert result["e_above_hull"] == pytest.approx(0.1767, abs=1e-4)
    assert result["decomposition"] == [{"formula": "Li(CoO2)2", "material_id": "mp-aaabsbck", "fraction": 1.0}]
    assert a["material_id"] != "mp-aaabsbck"
    stable = next(row for row in index.formula_thermo("Li(CoO2)2") if row["material_id"] == "mp-aaabsbck")
    assert stable["energy_above_hull"] == 0.0


def test_decomposition_products_and_peroxide_flag(index, offline_answers):
    zno2 = by_formula(offline_answers, "ZnO2")
    result = evaluate_stability(structure_of(zno2), total_uncorrected(zno2), "uncorrected", index)
    assert result["e_above_hull"] == pytest.approx(0.4605, abs=1e-4)
    assert result["flags"] == ["peroxide_or_superoxide_possible"]
    # ZnO2 -> ZnO + 1/2 O2: two thirds of the atoms end up in ZnO, one third in O2; largest first
    assert [(p["formula"], round(p["fraction"], 6)) for p in result["decomposition"]] == [("ZnO", 0.666667), ("O2", 0.333333)]
    for product in result["decomposition"]:
        row = next(r for r in index.formula_thermo(product["formula"]) if r["material_id"] == product["material_id"])
        assert row["is_stable"] is True
    for formula in ("ZnO", "BaSO4", "TiO2", "Fe2O3", "CaCO3"):
        for a in (x for x in offline_answers if x["formula_pretty"] == formula):
            flags = evaluate_stability(structure_of(a), total_uncorrected(a), "uncorrected", index)["flags"]
            assert "peroxide_or_superoxide_possible" not in flags


def test_short_oxygen_contact_threshold(index):
    def flagged(distance: float) -> bool:
        frac = distance / 2 / 6.0
        cell = Structure(Lattice.cubic(6.0), ["Mg", "O", "O"], [[0, 0, 0], [0.5 - frac, 0.5, 0.5], [0.5 + frac, 0.5, 0.5]])
        return "peroxide_or_superoxide_possible" in evaluate_stability(cell, -15.0, "uncorrected", index)["flags"]

    assert flagged(1.30) and flagged(1.50) and flagged(1.59)
    assert not flagged(1.61) and not flagged(2.8)
    # periodic images count: one O per cell, 1.5 A cell edge along c
    chain = Structure(Lattice.tetragonal(5.0, 1.5), ["Mg", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    assert "peroxide_or_superoxide_possible" in evaluate_stability(chain, -8.0, "uncorrected", index)["flags"]
    # molecular oxygen itself is an element: no anion correction, no flag
    o2 = Structure(Lattice.cubic(6.0), ["O", "O"], [[0.4, 0.5, 0.5], [0.6, 0.5, 0.5]])
    result = evaluate_stability(o2, -9.8, "uncorrected", index)
    assert result["ok"] and "peroxide_or_superoxide_possible" not in result["flags"]


def test_novel_composition_decomposes_into_stable_mp_phases(index):
    """Sr5Ti4O13 (a Ruddlesden-Popper member MP does not have) sits between Sr3Ti2O7 and SrTiO3."""
    assert not index.has_formula("Sr5Ti4O13")
    diagram = index.phase_diagram(["Sr", "Ti", "O"])
    composition = Composition("Sr5Ti4O13")
    hull_energy = diagram.get_hull_energy_per_atom(composition)
    # a cubic toy cell with the right composition; the energy is given, so the geometry only has to be valid
    species = ["Sr"] * 5 + ["Ti"] * 4 + ["O"] * 13
    rng = random.Random(0)
    coords = [[(i % 3) / 3 + 0.05 * rng.random(), (i // 3 % 3) / 3 + 0.05 * rng.random(), (i // 9) / 3 + 0.05 * rng.random()]
              for i in range(22)]
    structure = Structure(Lattice.cubic(9.0), species, coords)
    result = evaluate_stability(structure, (hull_energy + 0.03) * 22, "mp2020_corrected", index)
    assert result["ok"] and result["e_above_hull"] == pytest.approx(0.03, abs=1e-9)
    assert result["n_hull_entries"] == 204
    assert [(p["formula"], round(p["fraction"], 6)) for p in result["decomposition"]] == [
        ("Sr3Ti2O7", round(12 / 22, 6)), ("SrTiO3", round(10 / 22, 6))]
    assert all(p["material_id"].startswith("mp-") for p in result["decomposition"])
    # formation energy: relative to MP's lowest-energy elemental entries, per atom
    reference = {el: min(row["energy_per_atom"] for row in index.thermo_rows(el)) for el in ("Sr", "Ti", "O")}
    expected = hull_energy + 0.03 - (5 * reference["Sr"] + 4 * reference["Ti"] + 13 * reference["O"]) / 22
    assert result["formation_energy_per_atom"] == pytest.approx(expected, abs=1e-9)
    assert -4.0 < result["formation_energy_per_atom"] < -3.0
    # the same structure with an uncorrected energy gets 13 oxide corrections: 13 x -0.687 eV on 22 atoms
    raw = evaluate_stability(structure, (hull_energy + 0.03) * 22, "uncorrected", index)
    assert raw["e_above_hull"] == pytest.approx(0.03 - 13 * 0.687 / 22, abs=1e-9)
    assert "below_hull_suspicious" in raw["flags"]


def test_plus_u_chemistry_flag(index):
    def raw_ground_state_energy(formula: str) -> float:
        return next(r["uncorrected_energy_per_atom"] for r in index.formula_thermo(formula) if r["is_stable"])

    e_nio = 2 * (raw_ground_state_energy("NiO") + 0.02)               # 20 meV/atom above MP's NiO
    nio = evaluate_stability(rock_salt(4.2, "Ni", "O"), e_nio, "uncorrected", index)
    assert nio["ok"] and nio["plus_u"] is True and nio["flags"] == ["plus_u_chemistry"]
    assert nio["e_above_hull"] == pytest.approx(0.02, abs=1e-9)
    # NiO per formula unit: -0.687 (oxide) - 2.541 (Ni GGA/GGA+U mixing)
    assert nio["energy_per_atom_corrected"] == pytest.approx((e_nio - 0.687 - 2.541) / 2)
    e_fes = 2 * (raw_ground_state_energy("FeS") + 0.02)
    fes = evaluate_stability(rock_salt(5.0, "Fe", "S"), e_fes, "uncorrected", index)   # sulfide: MP runs plain GGA
    assert fes["ok"] and fes["plus_u"] is False and fes["flags"] == []
    assert fes["e_above_hull"] == pytest.approx(0.02, abs=1e-9)
    assert fes["energy_per_atom_corrected"] == pytest.approx((e_fes - 0.503) / 2)


# =====================================================================================  evaluate_stability: failure paths
def assert_failed(result: dict) -> None:
    assert tuple(result) == STABILITY_KEYS
    assert result["ok"] is False and isinstance(result["error"], str) and result["error"]
    assert math.isnan(result["e_above_hull"])
    assert result["formation_energy_per_atom"] is None and result["decomposition"] == [] and result["n_hull_entries"] == 0
    assert result["hull"] == HULL


def test_missing_reference_is_reported_not_raised(index):
    yb2o3 = Structure(Lattice.cubic(5.2), ["Yb", "Yb", "O", "O", "O"],
                      [[0.25, 0.25, 0.25], [0.75, 0.75, 0.75], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]])
    for kind in ("uncorrected", "mp2020_corrected"):
        result = evaluate_stability(yb2o3, -40.0, kind, index)
        assert_failed(result)
        assert result["flags"] == ["no_reference"]
        assert "Yb" in result["error"] and "reference" in result["error"]
    # an element the index has no rows for at all behaves the same
    result = evaluate_stability(rock_salt(6.0, "Na", "Xe"), -5.0, "uncorrected", index)
    assert_failed(result)
    assert result["flags"] == ["no_reference"] and "Xe" in result["error"] and "Na" not in result["error"]


def test_missing_reference_keeps_chemistry_flags(index):
    cell = Structure(Lattice.cubic(6.0), ["Yb", "Fe", "O", "O"], [[0, 0, 0], [0.5, 0.5, 0], [0.4, 0.5, 0.5], [0.6, 0.5, 0.5]])
    result = evaluate_stability(cell, -25.0, "uncorrected", index)
    assert_failed(result)
    assert result["plus_u"] is True
    assert result["flags"] == ["plus_u_chemistry", "peroxide_or_superoxide_possible", "no_reference"]


@pytest.mark.parametrize("energy", [float("nan"), float("inf"), None, "abc"])
def test_bad_energy_is_reported_not_raised(index, energy):
    assert_failed(evaluate_stability(rock_salt(), energy, "uncorrected", index))


def test_bad_energy_kind_and_bad_structures_are_reported_not_raised(index):
    result = evaluate_stability(rock_salt(), -7.0, "corrected", index)
    assert_failed(result)
    assert "energy_kind" in result["error"]
    disordered = Structure(Lattice.cubic(5.64), [{"Na": 0.5, "K": 0.5}, "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    assert_failed(evaluate_stability(disordered, -7.0, "uncorrected", index))
    assert_failed(evaluate_stability(None, -7.0, "uncorrected", index))
    no_index = evaluate_stability(rock_salt(), -7.0, "uncorrected", None)
    assert no_index["ok"] is False and no_index["error"] and no_index["hull"] == "MP GGA_GGA+U unknown"


def test_failing_index_is_reported_not_raised():
    class BrokenIndex:
        db_version = "broken"

        def has_reference(self, element):
            return True

        def phase_diagram(self, elements):
            raise RuntimeError("qhull exploded")

    result = evaluate_stability(rock_salt(), -7.0, "uncorrected", BrokenIndex())
    assert result["ok"] is False and "qhull exploded" in result["error"] and result["hull"] == "MP GGA_GGA+U broken"
    assert result["energy_per_atom_corrected"] == pytest.approx((-7.0 - 0.614) / 2)   # what was computed is kept


def test_per_atom_and_total_are_not_confused(index, offline_answers):
    """The same material in a doubled cell with a doubled total energy gives the same per-atom answers."""
    a = by_formula(offline_answers, "NaCl")
    primitive = structure_of(a)
    supercell = primitive.copy()
    supercell.make_supercell([2, 1, 1])
    one = evaluate_stability(primitive, total_uncorrected(a), "uncorrected", index)
    two = evaluate_stability(supercell, 2 * total_uncorrected(a), "uncorrected", index)
    assert len(supercell) == 2 * len(primitive)
    for key in ("e_above_hull", "energy_per_atom_corrected", "formation_energy_per_atom"):
        assert two[key] == pytest.approx(one[key], abs=1e-9)
    assert one["energy_per_atom_corrected"] == pytest.approx(-3.695147555, abs=1e-8)
    assert one["formation_energy_per_atom"] == pytest.approx(-2.1096165783, abs=1e-8)
    # passing a per-atom energy where a total is expected is far off the hull, not quietly accepted
    wrong = evaluate_stability(supercell, total_uncorrected(a), "uncorrected", index)
    assert wrong["e_above_hull"] == pytest.approx(-a["uncorrected_energy_per_atom"] / 2, abs=1e-6)


# =====================================================================================  slow: full cached index
@pytest.mark.slow
def test_known_answers_against_the_full_index(real_index, answers):
    """All 137 known answers (GGA and GGA+U, 2 to 4 elements, up to 28 sites) on the full MP hull."""
    if real_index.db_version != "2026.09.28":
        pytest.skip(f"known answers are for release 2026.09.28, the cached index is {real_index.db_version}")
    worst = 0.0
    per_class: Counter = Counter()
    for a in answers:
        result = evaluate_stability(structure_of(a), total_uncorrected(a), "uncorrected", real_index)
        assert result["ok"], (a["formula_pretty"], result["error"])
        assert result["hull"] == HULL and result["plus_u"] == (a["energy_type"] == "GGA+U")
        worst = max(worst, abs(result["e_above_hull"] - a["energy_above_hull"]),
                    abs(result["energy_per_atom_corrected"] - a["energy_per_atom"]))
        per_class[a["class"]] += 1
    assert worst < 1e-3 and worst < 1e-9
    assert sum(per_class.values()) == 137
    assert per_class["sulfide"] >= 10 and per_class["chloride"] >= 10 and per_class["fluoride"] >= 10
    assert per_class["oxide_U"] >= 15 and per_class["oxyanion"] >= 10 and per_class["intermetallic"] >= 10
    lifepo4 = by_formula(answers, "LiFePO4")                          # 4 elements, +U, 974-entry hull
    result = evaluate_stability(structure_of(lifepo4), total_uncorrected(lifepo4), "uncorrected", real_index)
    assert result["n_hull_entries"] == 974 and result["e_above_hull"] == pytest.approx(0.0, abs=1e-9)
    assert result["decomposition"] == [{"formula": "LiFePO4", "material_id": lifepo4["material_id"], "fraction": 1.0}]


@pytest.mark.slow
def test_fixture_and_full_index_agree(real_index, index, offline_answers):
    if real_index.db_version != index.db_version:
        pytest.skip("cached index is a different database release than the fixture")
    for a in offline_answers:
        small = evaluate_stability(structure_of(a), total_uncorrected(a), "uncorrected", index)
        full = evaluate_stability(structure_of(a), total_uncorrected(a), "uncorrected", real_index)
        assert small == full


# =====================================================================================  live: random MP entries
@pytest.mark.live
@pytest.mark.slow
def test_live_random_mp_entries_reproduce_mp_energy_above_hull(real_index):
    """120 random MP materials (60 of them with two or more anion-forming elements) fetched from the API.

    Research rate for this recipe: 2,695 of 2,700 exact; the misses are peroxide/superoxide/hydroxide
    classification cases. The test asserts at least 97% within 1e-3 eV/atom and prints the misses.
    """
    anions = {"N", "O", "F", "Cl", "Br", "I", "S", "Se", "Te", "H"}
    rng = random.Random(20261214)
    pool = [row for row in real_index._thermo if row["nsites"] <= 40 and len(row["composition"]) >= 2]
    multi_anion = [row for row in pool if len(anions & set(row["composition"])) >= 2]
    sample = rng.sample(pool, 60) + rng.sample(multi_anion, 60)
    truth = {row["material_id"]: row for row in sample}
    with MPClient() as client:
        if real_index.is_stale(client):
            pytest.skip("the cached index is older than the live database; run `umgen index`")
        docs = client.get_all("/materials/thermo/", {
            "material_ids": ",".join(truth), "thermo_types": "GGA_GGA+U",
            "_fields": "material_id,formula_pretty,energy_type,uncorrected_energy_per_atom,energy_per_atom,energy_above_hull,entries"},
            page_size=len(truth))
    assert len(docs) == len(truth)
    misses, flagged_misses, worst_ok = [], 0, 0.0
    for doc in docs:
        entry = doc["entries"][doc["energy_type"]]
        structure = Structure.from_dict(entry["structure"])
        assert doc["energy_above_hull"] == truth[doc["material_id"]]["energy_above_hull"]
        result = evaluate_stability(structure, entry["energy"], "uncorrected", real_index)
        assert result["ok"], (doc["formula_pretty"], result["error"])
        assert result["plus_u"] == (doc["energy_type"] == "GGA+U")
        error = abs(result["e_above_hull"] - doc["energy_above_hull"])
        if error > 1e-3:
            misses.append((doc["material_id"], doc["formula_pretty"], round(result["e_above_hull"] - doc["energy_above_hull"], 4),
                           result["flags"]))
            flagged_misses += "peroxide_or_superoxide_possible" in result["flags"]
        else:
            worst_ok = max(worst_ok, error)
    print(f"\nlive known-answer check: {len(docs) - len(misses)} of {len(docs)} within 1e-3 eV/atom "
          f"(worst of those {worst_ok:.1e}); misses: {misses}; misses carrying the O-O flag: {flagged_misses}")
    assert len(misses) <= 0.03 * len(docs)
