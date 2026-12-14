"""Tests of the element arm (element-for-element substitution without a charge model).

Offline tests use a duck-typed fake index and client over real Materials Project structures
(tests/data/chem/named.json); the live test uses the real local index and the API.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Composition, Element

import umgen
from umgen import chem, plausibility
from umgen.config import DEFAULT_EXCLUDED_ELEMENTS, default_cache_dir
from umgen.generate import Generator
from umgen.generate.element import (GROUP_LOCKED, MIN_WEIGHT, NO_CHARGE_MODEL_FLAG, ElementSubstitutionGenerator,
                                    element_properties, similarity_weight)
from umgen.generate.templates import TemplatePool, row_prototype
from umgen.types import Candidate

DATA = Path(__file__).parent / "data" / "chem"
DOCS = json.loads((DATA / "named.json").read_text())
ID = {Composition(d["formula_pretty"]).reduced_formula: d["material_id"] for d in DOCS}
# fixture parents without a usable charge model: intermetallics, tellurides, and one failed decoration
NO_MODEL = {"AlNi3": "intermetallic", "MgCu2": "intermetallic", "CdTe": "species_outside_model",
            "SnTe": "species_outside_model", "TePb": "species_outside_model", "LiMn2O4": "failed"}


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


# ---------------------------------------------------------------------------------- similarity weights
def test_element_properties():
    table = element_properties()
    assert len(table) == 87 and list(table)[:5] == ["H", "Li", "Be", "B", "C"]         # in order of atomic number
    assert [Element(s).Z for s in table] == sorted(Element(s).Z for s in table)
    assert not {"He", "Ne", "Ar", "Kr", "Xe", "Rn", "At", "Fr", "Cm", "Og"} & set(table)
    assert {table[s].family for s in ("Sc", "Y", "La", "Gd", "Lu")} == {"rare_earth"}
    assert table["Ni"].family == "d" and table["Al"].family == "p" and table["Mg"].family == "s"
    assert table["Te"].group == 16 and table["Al"].radius == pytest.approx(1.25)
    assert element_properties() is table


def test_similarity_weight_formula():
    table = element_properties()
    al, ga = table["Al"], table["Ga"]
    misfit = abs(ga.radius - al.radius) / al.radius
    expected = math.exp(-abs(ga.mendeleev - al.mendeleev) / 3.0) * math.exp(-misfit / 0.15)
    assert similarity_weight("Al", "Ga") == pytest.approx(expected) == pytest.approx(0.549, abs=1e-3)
    # the misfit is relative to the replaced element, so the weight is not symmetric
    assert similarity_weight("Ga", "Al") != pytest.approx(similarity_weight("Al", "Ga"))
    # another block costs a factor: Mg (s) -> Zn (d)
    assert similarity_weight("Mg", "Zn") == pytest.approx(0.5 * similarity_weight("Mg", "Zn", other_block_factor=1.0))
    # Sc, Y and the lanthanides count as one family although pymatgen files Y under d and Dy under f
    assert Element("Y").block != Element("Dy").block
    assert similarity_weight("Y", "Dy") == pytest.approx(similarity_weight("Y", "Dy", other_block_factor=0.01))
    # longer decay lengths give larger weights
    assert similarity_weight("Ti", "Zr", mendeleev_scale=6.0) > similarity_weight("Ti", "Zr")
    assert similarity_weight("Ti", "Zr", radius_scale=0.3) > similarity_weight("Ti", "Zr")
    # not allowed at all
    assert similarity_weight("Ni", "Ni") == 0.0
    assert similarity_weight("Ni", "Xe") == similarity_weight("Xe", "Ni") == 0.0      # no data for noble gases
    assert similarity_weight("Ni", "Fm") == similarity_weight("Ni", "Nope") == 0.0


def test_pnictogens_chalcogens_and_halogens_stay_in_their_group():
    assert GROUP_LOCKED == {15, 16, 17}
    assert similarity_weight("Te", "Se") > 0 and similarity_weight("P", "As") > 0 and similarity_weight("Cl", "Br") > 0
    for old, new in [("O", "N"), ("O", "F"), ("N", "O"), ("S", "Cl"), ("Sb", "Sn"), ("Sn", "Sb"), ("Ge", "As"),
                     ("Te", "I"), ("Bi", "Pb"), ("Pb", "Bi")]:
        assert similarity_weight(old, new) == 0.0, (old, new)


def test_replacement_tables_match_the_research():
    """Research (toolbox, element fallback): Al -> Ga; Ni -> Ir, Pt, Rh, Pd, Co; Ti -> Ta, Hf, Nb, Zr, V."""
    generator = ElementSubstitutionGenerator(None)

    def ranked(symbol: str) -> list[str]:
        weights = generator.replacement_weights(symbol)
        return sorted(weights, key=weights.get, reverse=True)

    assert ranked("Al")[0] == "Ga"
    assert set(ranked("Ni")[:5]) == {"Ir", "Pt", "Rh", "Pd", "Co"}
    assert set(ranked("Ti")[:5]) == {"Ta", "Hf", "Nb", "Zr", "V"}
    assert ranked("Te") == ["Se", "S"] and ranked("P") == ["As"]
    assert all(ranked(symbol) == [] for symbol in ("H", "C", "N", "O", "F"))
    assert set(ranked("La")) <= {"Ce", "Pr", "Nd", "Sm", "Gd", "Y", "Eu", "Tb"}
    for symbol in ("Al", "Ni", "Ti", "Mg", "Cu", "Sn"):
        weights = generator.replacement_weights(symbol)
        assert weights and min(weights.values()) >= MIN_WEIGHT and symbol not in weights
        assert [Element(s).Z for s in weights] == sorted(Element(s).Z for s in weights)   # fixed order for the sampler
        assert not set(weights) & set(DEFAULT_EXCLUDED_ELEMENTS)
    assert generator.replacement_weights("Al") is generator.replacement_weights("Al")
    assert generator.replacement_weights("Xx") == {}
    # exclusions and the weight limit shape the table
    assert "Ga" not in ElementSubstitutionGenerator(None, exclude_elements=("Ga",)).replacement_weights("Al")
    assert set(ElementSubstitutionGenerator(None, min_weight=0.5).replacement_weights("Ni")) == {"Ir", "Pt", "Rh"}
    assert len(ElementSubstitutionGenerator(None, min_weight=0.0).replacement_weights("Ni")) > 40


def test_pair_probabilities():
    generator = ElementSubstitutionGenerator(None)
    pairs, probabilities = generator.pair_probabilities(["Al", "Ni"], ["Al", "Ni"])
    assert probabilities.sum() == pytest.approx(1.0) and len(pairs) == len(probabilities) == len(set(pairs))
    assert {old for old, _ in pairs} == {"Al", "Ni"} and not {new for _, new in pairs} & {"Al", "Ni"}
    weights = {**{("Al", n): w for n, w in generator.replacement_weights("Al").items()},
               **{("Ni", n): w for n, w in generator.replacement_weights("Ni").items()}}
    total = sum(w for (_, new), w in weights.items() if new not in ("Al", "Ni"))
    assert dict(zip(pairs, probabilities)) == pytest.approx({pair: weights[pair] / total for pair in pairs})
    # elements that are already present, or were introduced by an earlier swap, are not offered
    fewer, _ = generator.pair_probabilities(["Al"], ["Al", "Ni", "Ga"])
    assert ("Al", "Ga") in pairs and ("Al", "Ga") not in fewer and all(old == "Al" for old, _ in fewer)
    empty, none = generator.pair_probabilities(["O", "H"], ["O", "H"])
    assert empty == [] and len(none) == 0


def test_constructor_rejects_bad_settings():
    with pytest.raises(ValueError):
        ElementSubstitutionGenerator(None, mendeleev_scale=0.0)
    with pytest.raises(ValueError):
        ElementSubstitutionGenerator(None, radius_scale=-1.0)
    with pytest.raises(ValueError):
        ElementSubstitutionGenerator(None, two_element_probability=1.5)


# ------------------------------------------------------------------------------------------ the arm
def test_generator_satisfies_the_protocol(tmp_path):
    generator = ElementSubstitutionGenerator(make_pool(tmp_path), exclude_elements=DEFAULT_EXCLUDED_ELEMENTS,
                                             max_sites=50, max_elements=5)
    assert isinstance(generator, Generator) and generator.name == "element"
    assert generator.max_sites == 50 and generator.max_elements == 5


def test_same_seed_gives_identical_candidates(tmp_path):
    first = draw(ElementSubstitutionGenerator(make_pool(tmp_path / "a")), seed=42, n=150)
    # second run: a fresh generator, structures and decorations now come from the warm disk cache
    second = draw(ElementSubstitutionGenerator(make_pool(tmp_path / "a")), seed=42, n=150)
    third = draw(ElementSubstitutionGenerator(make_pool(tmp_path / "b")), seed=43, n=150)
    as_dicts = lambda cands: [None if c is None else c.to_dict() for c in cands]   # noqa: E731
    assert as_dicts(first) == as_dicts(second)
    assert as_dicts(first) != as_dicts(third)
    assert sum(c is not None for c in first) > 10


def test_same_seed_gives_identical_candidates_in_other_processes(tmp_path):
    """Sets are ordered by the string-hash seed of the process: nothing that reaches a candidate may depend on it."""
    code = (f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
            "from test_generate_element import *\n"
            f"candidates = draw(ElementSubstitutionGenerator(make_pool(Path({str(tmp_path)!r}))), seed=123, n=150)\n"
            "print('DIGEST', digest(candidates))\n")
    here = draw(ElementSubstitutionGenerator(make_pool(tmp_path)), seed=123, n=150)
    assert len(kept(here)) > 10
    assert digest_in_another_process(code, 0) == digest_in_another_process(code, 1) == digest(here)


def test_every_candidate_is_well_formed(tmp_path):
    pool = make_pool(tmp_path)
    generator = ElementSubstitutionGenerator(pool)
    candidates = kept(draw(generator, seed=0, n=400))
    assert len(candidates) > 35                                      # measured: 53 (6 of the 43 parents qualify)
    for cand in candidates:
        assert cand.arm == "element" and cand.status == "generated" and cand.cid.startswith("element-")
        assert all(isinstance(site.specie, Element) for site in cand.structure)
        assert cand.structure.site_properties == {} and cand.structure.is_ordered
        assert not set(cand.elements) & set(DEFAULT_EXCLUDED_ELEMENTS)
        assert cand.initial_structure == cand.structure
        # no charge model
        assert cand.oxidation_states is None and cand.flags == [NO_CHARGE_MODEL_FLAG]
        assert plausibility.charge_neutral(cand.structure, cand.oxidation_states) is None
        # provenance: only parents the charge-model arms cannot use
        row = pool.row(cand.template_id)
        assert row is not None and cand.prototype == row_prototype(row)
        assert cand.template_formula == Composition(row["formula_pretty"]).reduced_formula
        assert cand.meta["reason"] == NO_MODEL[cand.template_formula]
        # the substitution: whole elements, new to the parent, one or two of them
        parent = pool.get_structure(cand.template_id)
        mapping = {s["from"]: s["to"] for s in cand.substitution}
        assert 1 <= len(mapping) == len(cand.substitution) <= 2 and len(set(mapping.values())) == len(mapping)
        assert all(s["sites"] == "all" for s in cand.substitution)
        present = {el.symbol for el in parent.composition.elements}
        assert set(mapping) <= present and not set(mapping.values()) & present
        swapped = Composition({mapping.get(el.symbol, el.symbol): n for el, n in parent.composition.items()})
        assert cand.formula == swapped.reduced_formula
        assert cand.nsites == len(parent) <= 50 and len(cand.elements) == len(present) <= 5
        assert chem.spacegroup_number(cand.structure) == chem.spacegroup_number(parent)    # same structure type
        assert cand.structure.volume == pytest.approx(parent.volume * cand.meta["volume_ratio"], rel=1e-3)
        assert cand.meta["volume_method"] in ("ionic", "atomic", "covalent")
        # the sampling record
        swaps = cand.meta["swaps"]
        assert [(s["from"], s["to"]) for s in swaps] == list(mapping.items())
        assert all(0 < s["probability"] <= 1 for s in swaps)
        assert all(s["radius_misfit"] >= 0 and s["mendeleev_distance"] >= 0 for s in swaps)
        assert cand.log_prob == pytest.approx(sum(math.log(s["probability"]) for s in swaps), abs=1e-3)
        assert Candidate.from_dict(json.loads(json.dumps(cand.to_dict()))).to_dict() == cand.to_dict()
    stats = generator.stats
    assert stats["ok"] == len(candidates) and sum(stats.values()) == 400
    assert set(stats) == {"ok", "parent_has_charge_model"}
    assert {c.template_formula for c in candidates} == set(NO_MODEL)
    assert {len(c.substitution) for c in candidates} == {1, 2}
    # whole-element swaps by similar elements barely disturb the geometry (measured: 53 of 53 pass)
    passed = sum(plausibility.check(c.structure, c.oxidation_states)["passed"] for c in candidates)
    assert passed / len(candidates) > 0.9


def test_similar_elements_dominate(tmp_path):
    generator = ElementSubstitutionGenerator(make_pool(tmp_path, keep=("AlNi3",)), two_element_probability=0.0)
    candidates = kept(draw(generator, seed=1, n=300))
    assert len(candidates) == 300 and generator.stats == {"ok": 300}
    assert all(len(c.substitution) == 1 and c.nsites == 4 and c.prototype == "AB3_221" for c in candidates)
    formulas = Counter(c.formula for c in candidates)
    # measured for this seed: 44, 43, 36 and 30 of 300
    assert set(f for f, _ in formulas.most_common(4)) == {"AlPt3", "AlIr3", "AlRh3", "GaNi3"}
    # the empirical frequencies follow the pair probabilities
    pairs, probabilities = generator.pair_probabilities(["Al", "Ni"], ["Al", "Ni"])
    expected = dict(zip(pairs, probabilities))
    seen = Counter((c.substitution[0]["from"], c.substitution[0]["to"]) for c in candidates)
    assert set(seen) <= set(pairs)
    assert seen[("Ni", "Pt")] / 300 == pytest.approx(expected[("Ni", "Pt")], abs=0.06)
    assert sum(n for (old, _), n in seen.items() if old == "Al") / 300 == pytest.approx(
        sum(p for (old, _), p in expected.items() if old == "Al"), abs=0.08)
    for cand in candidates:
        pair = (cand.substitution[0]["from"], cand.substitution[0]["to"])
        assert cand.log_prob == pytest.approx(math.log(expected[pair]))


def test_two_element_swaps(tmp_path):
    pool = make_pool(tmp_path, keep=("AlNi3", "CdTe"))
    both = ElementSubstitutionGenerator(pool, two_element_probability=1.0)
    candidates = kept(draw(both, seed=2, n=120))
    assert len(candidates) == 120
    for cand in candidates:
        assert len(cand.substitution) == 2
        assert not set(cand.elements) & set(Composition(cand.template_formula).as_dict())   # both elements replaced
        first, second = cand.meta["swaps"]
        # the second pair is drawn among the pairs that remain, so its probability is renormalised
        remaining = [el for el in Composition(cand.template_formula).as_dict() if el != first["from"]]
        taken = list(Composition(cand.template_formula).as_dict()) + [first["to"]]
        pairs, probabilities = both.pair_probabilities(sorted(remaining), taken)
        offered = dict(zip(pairs, probabilities))
        assert offered[(second["from"], second["to"])] == pytest.approx(second["probability"], abs=1e-6)
        assert cand.log_prob < math.log(first["probability"]) + 1e-9
    single = ElementSubstitutionGenerator(pool, two_element_probability=0.0)
    assert all(len(c.substitution) == 1 for c in kept(draw(single, seed=2, n=60)))


@pytest.mark.parametrize("keep", [("NaCl", "SrTiO3"), ("Fe3O4", "LiFePO4", "K2PtCl6")])
def test_parents_with_a_charge_model_are_left_to_the_other_arms(tmp_path, keep):
    generator = ElementSubstitutionGenerator(make_pool(tmp_path, keep=keep))
    assert draw(generator, seed=0, n=20) == [None] * 20
    assert generator.stats == {"parent_has_charge_model": 20}


def test_exclusions_and_limits(tmp_path):
    pool = make_pool(tmp_path, keep=("AlNi3", "MgCu2"))
    generator = ElementSubstitutionGenerator(pool, exclude_elements=("Pt", "Ir", "Ga", "Mg"))
    candidates = kept(draw(generator, seed=1, n=200))
    assert len(candidates) > 60 and not any({"Pt", "Ir", "Ga", "Mg"} & set(c.elements) for c in candidates)
    assert {c.template_formula for c in candidates} == {"AlNi3"}
    assert generator.stats["excluded_element_in_parent"] > 60       # MgCu2 would keep its Mg or its Cu
    only = make_pool(tmp_path / "b", keep=("AlNi3",))
    picky = ElementSubstitutionGenerator(only, min_weight=0.99)
    assert draw(picky, seed=0, n=10) == [None] * 10 and picky.stats == {"no_similar_element": 10}
    unary = ElementSubstitutionGenerator(only, max_elements=1)
    assert draw(unary, seed=0, n=10) == [None] * 10 and unary.stats == {"too_many_elements": 10}
    tiny = ElementSubstitutionGenerator(only, max_sites=3)
    assert draw(tiny, seed=0, n=10) == [None] * 10 and tiny.stats == {"too_many_sites": 10}


def test_sample_never_raises(tmp_path):
    dead = FakeClient(fail=True)
    offline = ElementSubstitutionGenerator(make_pool(tmp_path, client=dead))
    assert draw(offline, seed=0, n=10) == [None] * 10 and offline.stats == {"parent_unavailable": 10}
    assert len(dead.calls) == 3
    empty = ElementSubstitutionGenerator(make_pool(tmp_path / "e", keep=()))
    assert draw(empty, seed=0, n=5) == [None] * 5 and empty.stats == {"parent_unavailable": 5}

    class BrokenPool:
        def sample_row(self, rng):
            return {"material_id": "x", "formula_pretty": "AlNi3"}

        def get_decorated(self, material_id):
            raise RuntimeError("boom")

    broken = ElementSubstitutionGenerator(BrokenPool())
    assert draw(broken, seed=0, n=3) == [None] * 3 and broken.stats == {"error": 3}


def test_recycled_survivor_can_be_a_parent(tmp_path):
    pool = make_pool(tmp_path, keep=("AlNi3",))
    generator = ElementSubstitutionGenerator(pool)
    survivor = next(c for c in draw(generator, seed=5, n=10) if c is not None)
    pool.add_structure(f"umgen:{survivor.cid}", survivor.structure, {"formula_pretty": survivor.formula})
    children = kept(draw(generator, seed=6, n=60))
    from_survivor = [c for c in children if c.template_id == f"umgen:{survivor.cid}"]
    assert from_survivor and all(c.template_formula == survivor.formula for c in from_survivor)


# ----------------------------------------------------------------------------------------------- live
@pytest.mark.live
def test_element_arm_against_the_real_index_and_api(tmp_path):
    """Real MPIndex from the local cache, real MPClient: fetch parents lazily and draw candidates."""
    index_module = pytest.importorskip("umgen.mp.index")
    client_module = pytest.importorskip("umgen.mp.client")
    cache = default_cache_dir()
    if not (cache / "mp").is_dir():
        pytest.skip(f"no Materials Project index under {cache}")
    index = index_module.MPIndex.load(cache)
    pool = TemplatePool(index, client_module.MPClient(), tmp_path, exclude_elements=DEFAULT_EXCLUDED_ELEMENTS,
                        lazy_batch=1)
    generator = ElementSubstitutionGenerator(pool)
    candidates = kept(draw(generator, seed=0, n=60))
    assert generator.stats["parent_unavailable"] == 0 and generator.stats["error"] == 0
    assert len(candidates) >= 10                                      # measured share of successful attempts: 0.39
    for cand in candidates:
        assert cand.oxidation_states is None and cand.flags == [NO_CHARGE_MODEL_FLAG]
        assert cand.nsites <= 50 and len(cand.elements) <= 5
        assert not set(cand.elements) & set(DEFAULT_EXCLUDED_ELEMENTS)
        parent = pool.get_structure(cand.template_id)
        assert cand.nsites == len(parent) and chem.spacegroup_number(cand.structure) == chem.spacegroup_number(parent)
    replay = kept(draw(ElementSubstitutionGenerator(pool), seed=0, n=60))
    assert [c.to_dict() for c in replay] == [c.to_dict() for c in candidates]
