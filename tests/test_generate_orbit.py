"""Tests of the orbit arm (symmetry-aware partial substitution).

Offline tests use a duck-typed fake index and client over real Materials Project structures
(tests/data/chem/named.json); the live test uses the real local index and the API.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Composition, Element, Lattice, Species, Structure

import umgen
from umgen import chem, plausibility
from umgen.config import DEFAULT_EXCLUDED_ELEMENTS, default_cache_dir
from umgen.generate import Generator
from umgen.generate import orbit as orbit_module
from umgen.generate.ionic import conditional_probability, species_table
from umgen.generate.orbit import (MAX_RADIUS_MISFIT, MIN_COMPENSATION_PROBABILITY, SIMILAR_IONS_FLAG,
                                  OrbitSubstitutionGenerator, fits, radius_misfit, similar_ions,
                                  supercell_matrices, wyckoff_orbits)
from umgen.generate.templates import TemplatePool, row_prototype
from umgen.types import Candidate

DATA = Path(__file__).parent / "data" / "chem"
DOCS = json.loads((DATA / "named.json").read_text())
ID = {Composition(d["formula_pretty"]).reduced_formula: d["material_id"] for d in DOCS}
SITES = re.compile(r"^orbits? (?P<labels>[0-9a-zA-Z+]+)(?: of a (?P<index>\d)x supercell)? "
                   r"\((?P<k>\d+) of (?P<n>\d+) (?P<species>\S+) sites\)(?P<comp>, charge compensation)?$")


class FakeIndex:
    """The part of MPIndex the pool uses, over the fixture documents."""

    db_version = "fixture"

    def __init__(self, keep: tuple[str, ...] | None = None) -> None:
        self.keep = None if keep is None else {Composition(f).reduced_formula for f in keep}

    def template_rows(self, max_sites=50, max_ehull=0.05, experimental_only=True, exclude_elements=(),
                      max_elements=5, min_elements=2):
        excluded = set(exclude_elements)
        rows = []
        for doc in DOCS:
            if self.keep is not None and Composition(doc["formula_pretty"]).reduced_formula not in self.keep:
                continue
            if doc["nsites"] > max_sites or not min_elements <= doc["nelements"] <= max_elements:
                continue
            if doc["energy_above_hull"] > max_ehull or excluded & set(doc["chemsys"].split("-")):
                continue
            rows.append({k: v for k, v in doc.items() if k != "structure"})
        return sorted(rows, key=lambda r: r["material_id"])


class FakeClient:
    """``structures`` like MPClient: requested id -> pymatgen structure dict; unknown ids are absent."""

    def __init__(self, fail: bool = False) -> None:
        self.calls: list[list[str]] = []
        self.fail = fail

    def structures(self, material_ids, batch=400):
        self.calls.append(list(material_ids))
        if self.fail:
            raise ConnectionError("simulated network failure")
        by_id = {d["material_id"]: d["structure"] for d in DOCS}
        return {mid: by_id[mid] for mid in material_ids if mid in by_id}


def make_pool(tmp_path, keep=None, client=None, **kwargs) -> TemplatePool:
    return TemplatePool(FakeIndex(keep), FakeClient() if client is None else client, tmp_path, **kwargs)


def draw(generator, seed: int, n: int) -> list[Candidate | None]:
    rng = np.random.default_rng(seed)
    return [generator.sample(rng) for _ in range(n)]


def kept(candidates) -> list[Candidate]:
    return [c for c in candidates if c is not None]


def digest(candidates) -> str:
    dicts = [None if c is None else c.to_dict() for c in candidates]
    return hashlib.sha256(json.dumps(dicts, sort_keys=True).encode()).hexdigest()


def digest_in_another_process(code: str, hash_seed: int) -> str:
    """Run ``code`` in a fresh interpreter with the given string-hash seed; it prints ``DIGEST <hex>``."""
    source_root = str(Path(umgen.__file__).resolve().parents[1])
    environment = dict(os.environ, PYTHONHASHSEED=str(hash_seed))
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, [source_root, environment.get("PYTHONPATH")]))
    done = subprocess.run([sys.executable, "-c", code], env=environment, capture_output=True, text=True, timeout=600)
    lines = [line for line in done.stdout.splitlines() if line.startswith("DIGEST ")]
    assert done.returncode == 0 and len(lines) == 1, done.stderr[-2000:]
    return lines[0].split()[1]


# ------------------------------------------------------------------------------------------- helpers
def test_supercell_matrices_are_the_hermite_normal_forms():
    assert [len(supercell_matrices(k)) for k in (1, 2, 3, 4)] == [1, 7, 13, 35]
    assert supercell_matrices(1) == (((1, 0, 0), (0, 1, 0), (0, 0, 1)),)
    # the rock-salt ordered double-perovskite cell, which the lower-triangular enumeration misses
    assert ((1, 0, 1), (0, 1, 1), (0, 0, 2)) in supercell_matrices(2)
    for index in (2, 3, 4):
        matrices = [np.array(m) for m in supercell_matrices(index)]
        for m in matrices:
            assert m[1, 0] == m[2, 0] == m[2, 1] == 0 and round(np.linalg.det(m)) == index
            assert 0 <= m[0, 1] < m[1, 1] and 0 <= m[0, 2] < m[2, 2] and 0 <= m[1, 2] < m[2, 2]
        # no two matrices span the same lattice: M1 M2^-1 is never an integer matrix
        for i, a in enumerate(matrices):
            for b in matrices[i + 1:]:
                ratio = a @ np.linalg.inv(b)
                assert not np.allclose(ratio, np.round(ratio), atol=1e-9)
    assert supercell_matrices(4) is supercell_matrices(4)          # cached, so the order is fixed
    with pytest.raises(ValueError):
        supercell_matrices(0)


def test_wyckoff_orbits_of_known_structures(tmp_path):
    """Research (toolbox): Li2MnO3 is C2/m with Li on 2b, 2c, 4h, Mn on 4g, O on 4i, 8j (conventional cell)."""
    pool = make_pool(tmp_path, lazy_batch=1)
    decorated, _ = pool.get_decorated(ID["Li2MnO3"])
    number, orbits = wyckoff_orbits(decorated)
    assert number == 12 and len(decorated) == 12                   # primitive cell: half the conventional counts
    assert [(str(o.specie), o.wyckoff, len(o.indices)) for o in orbits] == [
        ("Li+", "1b", 1), ("Li+", "1c", 1), ("Li+", "2h", 2),
        ("Mn4+", "2g", 2), ("O2-", "2i", 2), ("O2-", "4j", 4)]
    assert sorted(i for o in orbits for i in o.indices) == list(range(12))
    assert [o.indices[0] for o in orbits] == sorted(o.indices[0] for o in orbits)
    # Fe2+ and Fe3+ are different species and never share an orbit
    spinel, _ = pool.get_decorated(ID["Fe3O4"])
    assert Counter((str(o.specie), len(o.indices)) for o in wyckoff_orbits(spinel)[1]) == {
        ("Fe2+", 2): 1, ("Fe3+", 4): 1, ("O2-", 8): 1}


def test_seed_site_splits_a_supercell_into_orbits(tmp_path):
    """Research (toolbox): one Ti of the face-centred double cell of SrTiO3 marked gives Fm-3m, 2c 1b 1a 6e."""
    pool = make_pool(tmp_path, lazy_batch=1)
    cell, _ = pool.get_decorated(ID["SrTiO3"])
    cell.make_supercell(np.array([[1, 0, 1], [0, 1, 1], [0, 0, 2]]))
    seed = next(i for i, site in enumerate(cell) if site.specie == Species("Ti", 4))
    cell.replace(seed, orbit_module._SEED_MARKER)
    number, orbits = wyckoff_orbits(cell)
    assert number == 225
    labels = sorted((o.specie.symbol, o.wyckoff) for o in orbits)
    assert labels == [("O", "6e"), ("Sr", "2c"), ("Ti", "1a"), ("X", "1b")]


@pytest.mark.parametrize("host, guest, expected", [
    ("Sr2+", "Ba2+", True),      # 1.32 and 1.49 A: 13 percent
    ("Ti4+", "Sn4+", True),      # 0.745 and 0.83 A: 11 percent
    ("Ti4+", "Zr4+", False),     # 0.745 and 0.86 A: 15.4 percent of the host radius
    ("Zr4+", "Ti4+", True),      # the same pair seen from the larger host: 13.4 percent
    ("O2-", "S2-", False),       # 1.26 and 1.70 A
    ("Na+", "K+", False),
    ("Sr2+", "La3+", False),     # close radii, different charge
    ("Te2-", "Se2-", True),
])
def test_similar_ions(host, guest, expected):
    assert similar_ions(Species.from_str(host), Species.from_str(guest)) is expected


def test_similar_ions_tolerance_and_missing_radii():
    assert not similar_ions(Species("Sr", 2), Species("Ba", 2), tolerance=0.10)
    assert similar_ions(Species("O", -2), Species("S", -2), tolerance=0.40)
    # no ionic radius is tabulated for Au5+: the atomic radii decide (Au 1.35, Pt 1.35)
    assert similar_ions(Species("Au", 5), Species("Pt", 5))


def test_radius_misfit_and_size_limit():
    assert radius_misfit(Species("Sr", 2), Species("Ba", 2)) == pytest.approx((1.49 - 1.32) / 1.32)
    assert radius_misfit(Species("Cs", 1), Species("Li", 1)) == pytest.approx(0.503, abs=1e-3)   # relative to the host
    assert radius_misfit(Species("Li", 1), Species("Cs", 1)) == pytest.approx(1.011, abs=1e-3)
    assert radius_misfit(Species("Au", 5), Species("Pt", 5)) == 0.0     # atomic radii, both 1.35 A
    assert MAX_RADIUS_MISFIT == 1.0
    assert fits(Species("B", 3), Species("Al", 3)) and not fits(Species("B", 3), Species("La", 3))
    assert fits(Species("Cs", 1), Species("Li", 1)) and not fits(Species("Li", 1), Species("Cs", 1))
    assert fits(Species("O", -2), Species("I", -1))                     # 1.26 -> 2.06 A: large, but not double


def test_replacement_choices(tmp_path):
    generator = OrbitSubstitutionGenerator(make_pool(tmp_path, keep=("NaCl",)), temperature=1.0)
    everything, _ = generator.sampler.candidates(Species("Sr", 2))
    species, probabilities = generator._replacements(Species("Sr", 2), frozenset({"Sr", "Ti", "O"}))
    assert probabilities.sum() == pytest.approx(1.0) and len(species) == len(probabilities) > 100
    assert set(species) < set(everything) and list(species) == sorted(species, key=str)
    assert not {s.symbol for s in species} & {"Sr", "Ti", "O", "H"}     # new elements only, never hydrogen
    assert any(s.symbol == "H" for s in everything)                      # the substitution table itself offers H+
    assert species[int(probabilities.argmax())] == Species("Ba", 2)
    # nothing more than twice the size of the ion it replaces
    small, _ = generator._replacements(Species("B", 3), frozenset({"B", "O", "Fe"}))
    assert Species("Al", 3) in small and Species("La", 3) not in small
    assert all(fits(Species("B", 3), s) for s in small)
    # hydrogen is never the replaced species, and nothing replaces a species outside the table
    assert generator._replacements(Species("H", 1), frozenset({"H", "O", "Mg"}))[0] == ()
    assert generator._replacements(Species("Te", -2), frozenset({"Cd", "Te"}))[0] == ()


# ------------------------------------------------------------------------------------------ the arm
def test_generator_satisfies_the_protocol(tmp_path):
    generator = OrbitSubstitutionGenerator(make_pool(tmp_path), temperature=1.5,
                                           exclude_elements=DEFAULT_EXCLUDED_ELEMENTS, max_sites=50, max_elements=5)
    assert isinstance(generator, Generator) and generator.name == "orbit"
    assert generator.temperature == 1.5 and generator.max_sites == 50 and generator.max_elements == 5


def test_same_seed_gives_identical_candidates(tmp_path):
    first = draw(OrbitSubstitutionGenerator(make_pool(tmp_path / "a")), seed=42, n=80)
    # second run: a fresh generator, structures and decorations now come from the warm disk cache
    second = draw(OrbitSubstitutionGenerator(make_pool(tmp_path / "a")), seed=42, n=80)
    third = draw(OrbitSubstitutionGenerator(make_pool(tmp_path / "b")), seed=43, n=80)
    as_dicts = lambda cands: [None if c is None else c.to_dict() for c in cands]   # noqa: E731
    assert as_dicts(first) == as_dicts(second)
    assert as_dicts(first) != as_dicts(third)
    assert sum(c is not None for c in first) > 50


def test_same_seed_gives_identical_candidates_in_other_processes(tmp_path):
    """Sets are ordered by the string-hash seed of the process: nothing that reaches a candidate may depend on it."""
    code = (f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
            "from test_generate_orbit import *\n"
            f"candidates = draw(OrbitSubstitutionGenerator(make_pool(Path({str(tmp_path)!r}))), seed=123, n=60)\n"
            "print('DIGEST', digest(candidates))\n")
    here = digest(draw(OrbitSubstitutionGenerator(make_pool(tmp_path)), seed=123, n=60))
    assert digest_in_another_process(code, 0) == digest_in_another_process(code, 1) == here


def expected_formula(pool, cand) -> str:
    """Composition that the recorded substitution implies for the parent, as a reduced formula."""
    parent, _ = pool.get_decorated(cand.template_id)
    index = cand.meta["supercell_index"]
    counts = Counter()
    for site in parent:
        counts[str(site.specie)] += index
    for entry in cand.substitution:
        found = SITES.match(entry["sites"])
        k, n = int(found["k"]), int(found["n"])
        assert found["species"] == entry["from"] and n == index * sum(str(s.specie) == entry["from"] for s in parent)
        counts[entry["from"]] -= k
        counts[entry["to"]] += k
    elements = Counter()
    for species, amount in counts.items():
        elements[Species.from_str(species).symbol] += amount
    return Composition({el: n for el, n in elements.items() if n}).reduced_formula


def test_every_candidate_is_well_formed(tmp_path):
    pool = make_pool(tmp_path)
    generator = OrbitSubstitutionGenerator(pool, temperature=1.5, max_sites=50, max_elements=5)
    candidates = kept(draw(generator, seed=0, n=300))
    assert len(candidates) > 200                                     # measured: 267
    table = {str(s) for s in species_table()}
    for cand in candidates:
        assert cand.arm == "orbit" and cand.status == "generated" and cand.cid.startswith("orbit-")
        assert 1 < cand.nsites <= 50 and len(cand.elements) <= 5
        assert all(isinstance(site.specie, Element) for site in cand.structure)
        assert cand.structure.site_properties == {} and cand.structure.is_ordered
        assert not set(cand.elements) & set(DEFAULT_EXCLUDED_ELEMENTS)
        assert cand.initial_structure == cand.structure
        assert len(chem.canonical_cell(cand.structure)) == cand.nsites
        # charge neutral under the stored (element-averaged) oxidation states
        assert set(cand.oxidation_states) == set(cand.elements)
        assert plausibility.charge_neutral(cand.structure, cand.oxidation_states) is True
        # provenance
        row = pool.row(cand.template_id)
        assert row is not None and cand.prototype == row_prototype(row)
        assert cand.template_formula == Composition(row["formula_pretty"]).reduced_formula
        # the substitution record
        meta = cand.meta
        assert len(cand.substitution) == (2 if meta["aliovalent"] else 1)
        assert all(s["from"] in table and s["to"] in table and s["from"] != s["to"] for s in cand.substitution)
        assert all(fits(Species.from_str(s["from"]), Species.from_str(s["to"])) for s in cand.substitution)
        assert all((s["from"][-1] == "-") == (s["to"][-1] == "-") for s in cand.substitution)   # same charge sign
        first = SITES.match(cand.substitution[0]["sites"])
        assert first and not first["comp"]
        k, n = int(first["k"]), int(first["n"])
        assert 0 < k < n and meta["replaced_fraction"] == pytest.approx(k / n, abs=1e-4)      # partial, never all
        old, new = (Species.from_str(cand.substitution[0][key]) for key in ("from", "to"))
        assert new.symbol not in Composition(cand.template_formula)                           # a new element
        assert (old.oxi_state != new.oxi_state) == meta["aliovalent"]
        assert (SIMILAR_IONS_FLAG in cand.flags) == similar_ions(old, new)
        log_prob = math.log(conditional_probability(new, old))
        if meta["aliovalent"]:
            second = SITES.match(cand.substitution[1]["sites"])
            assert second and second["comp"] and second["index"] == first["index"]
            old2, new2 = (Species.from_str(cand.substitution[1][key]) for key in ("from", "to"))
            assert conditional_probability(new2, old2) >= MIN_COMPENSATION_PROBABILITY
            assert k * (new.oxi_state - old.oxi_state) + int(second["k"]) * (new2.oxi_state - old2.oxi_state) == 0
            log_prob += math.log(conditional_probability(new2, old2))
        assert cand.log_prob == pytest.approx(log_prob)
        # the supercell record
        assert meta["route"] in ("wyckoff", "supercell") and meta["decoration"] in ("bva", "guess")
        if meta["route"] == "wyckoff":
            assert meta["supercell_matrix"] is None and meta["supercell_index"] == 1 and first["index"] is None
        else:
            matrix = tuple(tuple(vector) for vector in meta["supercell_matrix"])
            assert meta["supercell_index"] in (2, 3, 4) and matrix in supercell_matrices(meta["supercell_index"])
            assert int(first["index"]) == meta["supercell_index"]
        assert cand.nsites <= meta["supercell_index"] * row["nsites"]
        assert cand.formula == expected_formula(pool, cand)
        assert meta["volume_method"] in ("ionic", "atomic") and 0.5 < meta["volume_ratio"] < 3.5
        assert Candidate.from_dict(json.loads(json.dumps(cand.to_dict()))).to_dict() == cand.to_dict()
    stats = generator.stats
    assert stats["ok"] == len(candidates) and sum(stats.values()) == 300
    assert stats["parent_not_decorated"] > 0 and stats["species_outside_model"] > 0 and stats["error"] == 0
    assert {c.meta["route"] for c in candidates} == {"wyckoff", "supercell"}
    assert 0.2 < np.mean([c.meta["aliovalent"] for c in candidates]) < 0.8     # measured 0.51 on this pool
    assert any(SIMILAR_IONS_FLAG in c.flags for c in candidates)
    # the cheap gates accept most of them (measured: 260 of 267)
    passed = sum(plausibility.check(c.structure, c.oxidation_states)["passed"] for c in candidates)
    assert passed / len(candidates) > 0.85


def test_single_orbit_species_use_a_supercell(tmp_path):
    """Every species of cubic SrTiO3 sits on one orbit, so all candidates come from supercells."""
    pool = make_pool(tmp_path, keep=("SrTiO3",))
    generator = OrbitSubstitutionGenerator(pool, temperature=1.0)
    candidates = kept(draw(generator, seed=7, n=600))
    assert len(candidates) == 600 and generator.stats == {"ok": 600}
    assert all(c.meta["route"] == "supercell" and c.meta["parent_spacegroup"] == 221 for c in candidates)
    # a replaced pair related by a lattice translation of the parent gives back a 5-atom cell
    assert {c.nsites for c in candidates} <= {5, 10, 15, 20}
    indices = Counter(c.meta["supercell_index"] for c in candidates)
    assert set(indices) == {2, 3, 4} and min(indices.values()) > 150   # drawn uniformly; measured 198, 207, 195
    assert {s["from"] for c in candidates for s in c.substitution[:1]} == {"Sr2+", "Ti4+", "O2-"}
    # half of the Ti in the face-centred double cell, alone: the rock-salt ordered double perovskite
    rock_salt = [c for c in candidates if c.meta["supercell_matrix"] == [[1, 0, 1], [0, 1, 1], [0, 0, 2]]
                 and c.substitution[0]["from"] == "Ti4+" and c.meta["replaced_fraction"] == 0.5]
    assert len(rock_salt) >= 5                                         # measured 13
    assert all(c.nsites == 10 and chem.spacegroup_number(c.structure) == 225 for c in rock_salt)
    assert all(Composition(c.formula).anonymized_formula in ("AB2C2D6", "ABC2D6") for c in rock_salt)
    # coupled aliovalent replacements exist and keep the cell neutral
    aliovalent = [c for c in candidates if c.meta["aliovalent"]]
    assert len(aliovalent) > 200                                       # measured 369
    assert all(plausibility.charge_neutral(c.structure, c.oxidation_states) for c in aliovalent)
    # likely replacements dominate at temperature 1
    assert Counter(c.formula for c in candidates).most_common(1)[0][0] == "BaSrTi2O6"


def test_species_on_several_orbits_keep_the_parent_cell(tmp_path):
    """LiFePO4 (28 atoms): no supercell fits in 50 sites, and only O occupies more than one orbit."""
    pool = make_pool(tmp_path, keep=("LiFePO4",))
    generator = OrbitSubstitutionGenerator(pool)
    candidates = kept(draw(generator, seed=3, n=120))
    assert len(candidates) > 80
    labels = set()
    for cand in candidates:
        assert cand.meta["route"] == "wyckoff" and cand.meta["supercell_matrix"] is None and cand.nsites == 28
        assert cand.substitution[0]["from"] == "O2-"
        found = SITES.match(cand.substitution[0]["sites"])
        assert int(found["n"]) == 16 and int(found["k"]) in (4, 8, 12)
        labels.add(found["labels"])
    assert {"4c", "8d"} <= labels and any("+" in label for label in labels)   # one orbit, or a larger subset
    assert set(generator.stats) <= {"ok", "no_neutral_substitution"}
    # Li2MnO3: Li on three orbits, O on two, Mn on one (replaced through a supercell)
    mixed = kept(draw(OrbitSubstitutionGenerator(make_pool(tmp_path / "b", keep=("Li2MnO3",))), seed=3, n=200))
    routes = Counter((c.substitution[0]["from"], c.meta["route"]) for c in mixed)
    assert routes[("Li+", "wyckoff")] > 20 and routes[("O2-", "wyckoff")] > 20 and routes[("Mn4+", "supercell")] > 20
    assert routes[("Li+", "supercell")] == routes[("O2-", "supercell")] == routes[("Mn4+", "wyckoff")] == 0


def test_hydrogen_is_never_swapped(tmp_path):
    """Brucite, Mg(OH)2: Mg and O may be replaced in part, the protons stay where they are."""
    pool = make_pool(tmp_path, keep=("NaCl",))
    brucite = Structure.from_spacegroup("P-3m1", Lattice.hexagonal(3.142, 4.766), ["Mg", "O", "H"],
                                        [[0, 0, 0], [1 / 3, 2 / 3, 0.2216], [1 / 3, 2 / 3, 0.4303]])
    pool.add_structure("umgen:brucite", brucite, {"formula_pretty": "Mg(OH)2"})
    decorated, _ = pool.get_decorated("umgen:brucite")
    assert Counter(str(site.specie) for site in decorated) == {"Mg2+": 1, "O2-": 2, "H+": 2}
    generator = OrbitSubstitutionGenerator(pool)
    candidates = [c for c in kept(draw(generator, seed=0, n=300)) if c.template_id == "umgen:brucite"]
    assert len(candidates) > 100                                      # measured 158
    swapped = Counter(s[key] for c in candidates for s in c.substitution for key in ("from", "to"))
    assert swapped["H+"] == 0 and swapped["Mg2+"] > 50 and swapped["O2-"] > 50
    for cand in candidates:
        assert cand.structure.composition["H"] / cand.nsites == pytest.approx(0.4)
        assert plausibility.charge_neutral(cand.structure, cand.oxidation_states) is True


def test_excluded_elements(tmp_path):
    pool = make_pool(tmp_path, keep=("SrTiO3", "NaCl"))
    generator = OrbitSubstitutionGenerator(pool, exclude_elements=("Ba", "Ca", "K", "Zr", "S", "Na"))
    candidates = kept(draw(generator, seed=1, n=200))
    assert len(candidates) > 60
    assert not any({"Ba", "Ca", "K", "Zr", "S", "Na"} & set(c.elements) for c in candidates)
    # a partial substitution keeps part of every parent species, so a parent with an excluded element is unusable
    assert generator.stats["excluded_element_in_parent"] > 60
    assert generator.stats["ok"] + generator.stats["excluded_element_in_parent"] == 200


def test_max_elements(tmp_path):
    quaternary = OrbitSubstitutionGenerator(make_pool(tmp_path, keep=("LiFePO4",)), max_elements=4)
    assert draw(quaternary, seed=0, n=20) == [None] * 20 and quaternary.stats == {"too_many_elements": 20}
    generator = OrbitSubstitutionGenerator(make_pool(tmp_path / "b", keep=("SrTiO3",)), max_elements=4)
    candidates = kept(draw(generator, seed=0, n=200))
    assert len(candidates) > 100 and all(len(c.elements) == 4 for c in candidates)
    # with one new element allowed, a charge can only be compensated by a valence change of a parent element
    aliovalent = [c for c in candidates if c.meta["aliovalent"]]
    assert aliovalent
    for cand in aliovalent:
        old, new = (Species.from_str(cand.substitution[1][key]) for key in ("from", "to"))
        assert old.symbol == new.symbol and old.oxi_state != new.oxi_state
        assert cand.oxidation_states[old.symbol] != old.oxi_state      # the element average has moved


def test_max_sites(tmp_path):
    pool = make_pool(tmp_path, keep=("SrTiO3",))
    doubled = OrbitSubstitutionGenerator(pool, max_sites=10)
    candidates = kept(draw(doubled, seed=0, n=60))
    assert len(candidates) == 60 and all(c.meta["supercell_index"] == 2 and c.nsites <= 10 for c in candidates)
    none_fits = OrbitSubstitutionGenerator(pool, max_sites=9)
    assert draw(none_fits, seed=0, n=20) == [None] * 20 and none_fits.stats == {"no_partial_site": 20}
    capped = OrbitSubstitutionGenerator(pool, max_supercell_index=3)
    assert {c.meta["supercell_index"] for c in kept(draw(capped, seed=0, n=80))} == {2, 3}


@pytest.mark.parametrize("keep, outcome", [(("CdTe",), "species_outside_model"),
                                           (("AlNi3", "MgCu2"), "parent_not_decorated")])
def test_parents_without_a_charge_model_return_none(tmp_path, keep, outcome):
    generator = OrbitSubstitutionGenerator(make_pool(tmp_path, keep=keep))
    assert draw(generator, seed=0, n=20) == [None] * 20
    assert generator.stats == {outcome: 20}


def test_sample_never_raises(tmp_path, monkeypatch):
    dead = FakeClient(fail=True)
    offline = OrbitSubstitutionGenerator(make_pool(tmp_path, client=dead))
    assert draw(offline, seed=0, n=10) == [None] * 10 and offline.stats == {"parent_unavailable": 10}
    assert len(dead.calls) == 3
    empty = OrbitSubstitutionGenerator(make_pool(tmp_path / "e", keep=()))
    assert draw(empty, seed=0, n=5) == [None] * 5 and empty.stats == {"parent_unavailable": 5}

    class BrokenPool:
        def sample_row(self, rng):
            return {"material_id": "x", "formula_pretty": "NaCl"}

        def get_decorated(self, material_id):
            raise RuntimeError("boom")

    broken = OrbitSubstitutionGenerator(BrokenPool())
    assert draw(broken, seed=0, n=3) == [None] * 3 and broken.stats == {"error": 3}

    def no_symmetry(structure, symprec=0.1):
        raise RuntimeError("spglib gave up")

    monkeypatch.setattr(orbit_module, "wyckoff_orbits", no_symmetry)
    blind = OrbitSubstitutionGenerator(make_pool(tmp_path / "s", keep=("SrTiO3",)))
    assert draw(blind, seed=0, n=4) == [None] * 4 and blind.stats == {"symmetry_failed": 4}


def test_symmetry_failure_in_the_supercell_is_counted(tmp_path, monkeypatch):
    real = orbit_module.wyckoff_orbits

    def parent_only(structure, symprec=0.1):
        if any(site.specie == orbit_module._SEED_MARKER for site in structure):
            raise RuntimeError("spglib gave up")
        return real(structure, symprec)

    monkeypatch.setattr(orbit_module, "wyckoff_orbits", parent_only)
    generator = OrbitSubstitutionGenerator(make_pool(tmp_path, keep=("SrTiO3",)))
    assert draw(generator, seed=0, n=6) == [None] * 6 and generator.stats == {"symmetry_failed": 6}


def test_recycled_survivor_can_be_a_parent(tmp_path):
    pool = make_pool(tmp_path, keep=("SrTiO3",))
    generator = OrbitSubstitutionGenerator(pool, temperature=1.0)
    survivor = next(c for c in draw(generator, seed=5, n=40)
                    if c is not None and not c.meta["aliovalent"] and c.nsites == 10 and len(c.elements) == 4)
    pool.add_structure(f"umgen:{survivor.cid}", survivor.structure, {"formula_pretty": survivor.formula})
    children = kept(draw(generator, seed=6, n=80))
    from_survivor = [c for c in children if c.template_id == f"umgen:{survivor.cid}"]
    assert from_survivor and all(c.template_formula == survivor.formula for c in from_survivor)
    assert all(plausibility.charge_neutral(c.structure, c.oxidation_states) for c in from_survivor)


# ----------------------------------------------------------------------------------------------- live
@pytest.mark.live
def test_orbit_arm_against_the_real_index_and_api(tmp_path):
    """Real MPIndex from the local cache, real MPClient: fetch parents lazily and draw candidates."""
    index_module = pytest.importorskip("umgen.mp.index")
    client_module = pytest.importorskip("umgen.mp.client")
    cache = default_cache_dir()
    if not (cache / "mp").is_dir():
        pytest.skip(f"no Materials Project index under {cache}")
    index = index_module.MPIndex.load(cache)
    pool = TemplatePool(index, client_module.MPClient(), tmp_path, exclude_elements=DEFAULT_EXCLUDED_ELEMENTS,
                        lazy_batch=1)
    generator = OrbitSubstitutionGenerator(pool)
    candidates = kept(draw(generator, seed=0, n=40))
    assert generator.stats["parent_unavailable"] == 0 and generator.stats["error"] == 0
    assert len(candidates) >= 10                                      # measured share of successful attempts: 0.53
    for cand in candidates:
        assert plausibility.charge_neutral(cand.structure, cand.oxidation_states) is True
        assert cand.nsites <= 50 and len(cand.elements) <= 5
        assert not set(cand.elements) & set(DEFAULT_EXCLUDED_ELEMENTS)
        assert all(index.has_reference(element) for element in cand.elements)
    replay = kept(draw(OrbitSubstitutionGenerator(pool), seed=0, n=40))
    assert [c.to_dict() for c in replay] == [c.to_dict() for c in candidates]
