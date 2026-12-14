"""Tests of the generator helpers, the template pool and the ionic arm.

Offline tests use a duck-typed fake index and client over real Materials Project structures
(tests/data/chem/named.json). The live test runs the pool against the real local index and the API.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Composition, Element, Lattice, Species, Structure

from umgen import chem, plausibility
from umgen.config import DEFAULT_EXCLUDED_ELEMENTS, default_cache_dir
from umgen.generate import Generator, build_candidate, make_cid
from umgen.generate import ionic
from umgen.generate.ionic import IonicSubstitutionGenerator, SubstitutionSampler
from umgen.generate.templates import TemplatePool, row_prototype
from umgen.types import Candidate

DATA = Path(__file__).parent / "data" / "chem"
DOCS = json.loads((DATA / "named.json").read_text())
ID = {Composition(d["formula_pretty"]).reduced_formula: d["material_id"] for d in DOCS}


class FakeIndex:
    """The part of MPIndex the pool uses, over the fixture documents."""

    db_version = "fixture"

    def __init__(self, keep: tuple[str, ...] | None = None) -> None:
        self.keep = None if keep is None else {Composition(f).reduced_formula for f in keep}
        self.calls: list[dict] = []

    def template_rows(self, max_sites=50, max_ehull=0.05, experimental_only=True, exclude_elements=(),
                      max_elements=5, min_elements=2):
        self.calls.append(dict(max_sites=max_sites, max_ehull=max_ehull, experimental_only=experimental_only,
                               exclude_elements=tuple(exclude_elements), max_elements=max_elements,
                               min_elements=min_elements))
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


# ------------------------------------------------------------------------------------------- helpers
def test_make_cid_is_seeded():
    a = make_cid("ionic", np.random.default_rng(5))
    b = make_cid("ionic", np.random.default_rng(5))
    c = make_cid("ionic", np.random.default_rng(6))
    assert a == b != c
    assert a.startswith("ionic-") and len(a) == len("ionic-") + 12
    int(a.split("-")[1], 16)


def test_build_candidate_cleans_and_canonicalises():
    decorated = Structure.from_spacegroup("Fm-3m", Lattice.cubic(5.64), ["Na+", "Cl-"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    decorated.add_site_property("magmom", [0.0] * len(decorated))
    rng = np.random.default_rng(0)
    cand = build_candidate("ionic", decorated, rng, template_id="mp-x", template_formula="NaCl", prototype="AB_225",
                           substitution=[{"from": "K+", "to": "Na+", "sites": "all"}], log_prob=-1.5,
                           oxidation_states={"Na": 1, "Cl": -1}, meta={"k": 1})
    assert isinstance(cand, Candidate) and cand.arm == "ionic" and cand.status == "generated"
    assert cand.nsites == 2 and cand.formula == "NaCl"
    assert all(isinstance(site.specie, Element) for site in cand.structure)
    assert cand.structure.site_properties == {}
    assert cand.initial_structure == cand.structure and cand.initial_structure is not cand.structure
    assert cand.oxidation_states == {"Na": 1.0, "Cl": -1.0} and cand.log_prob == -1.5
    assert Candidate.from_dict(json.loads(json.dumps(cand.to_dict()))).to_dict() == cand.to_dict()
    # the site limit counts the primitive cell; no identifier is drawn for a rejected structure
    state = rng.bit_generator.state
    assert build_candidate("ionic", decorated, rng, max_sites=1) is None
    assert rng.bit_generator.state == state


# ------------------------------------------------------------------------------------- template pool
def test_row_prototype_layouts():
    assert row_prototype({"formula_anonymous": "ABC3", "spacegroup_number": 221}) == "ABC3_221"
    assert row_prototype({"formula_anonymous": "ABC3", "symmetry": {"number": 62}}) == "ABC3_62"
    assert row_prototype({"formula_pretty": "SrTiO3", "spacegroup_number": 221}) == "ABC3_221"
    assert row_prototype({"formula_anonymous": "AB"}) == "AB_0"


def test_pool_passes_filters_to_the_index(tmp_path):
    index = FakeIndex()
    pool = TemplatePool(index, None, tmp_path, max_sites=20, max_ehull=0.02, experimental_only=False,
                        exclude_elements=("Pb", "Cs", "Pb"), max_elements=3, min_elements=2)
    assert index.calls == [dict(max_sites=20, max_ehull=0.02, experimental_only=False,
                                exclude_elements=("Cs", "Pb"), max_elements=3, min_elements=2)]
    assert [r["material_id"] for r in pool.rows] == sorted(r["material_id"] for r in pool.rows)
    assert all(r["nsites"] <= 20 and r["nelements"] <= 3 for r in pool.rows)
    assert not any({"Pb", "Cs"} & set(r["chemsys"].split("-")) for r in pool.rows)
    assert pool.row(ID["NaCl"])["formula_pretty"] == "NaCl" and pool.row("mp-unknown") is None


def test_rows_are_sorted_whatever_the_index_returns(tmp_path):
    class ReversedIndex(FakeIndex):
        def template_rows(self, **kwargs):
            return list(reversed(super().template_rows(**kwargs)))

    shuffled = TemplatePool(ReversedIndex(), None, tmp_path)
    ordered = TemplatePool(FakeIndex(), None, tmp_path)
    assert [r["material_id"] for r in shuffled.rows] == [r["material_id"] for r in ordered.rows]
    rng_a, rng_b = np.random.default_rng(3), np.random.default_rng(3)
    assert [shuffled.sample_row(rng_a)["material_id"] for _ in range(100)] == \
           [ordered.sample_row(rng_b)["material_id"] for _ in range(100)]


def test_sample_row_is_uniform_over_structure_types(tmp_path):
    """Rock salt supplies 7 of the 43 usable fixture rows (16 percent) but is one of 23 structure types (4.3 percent)."""
    pool = make_pool(tmp_path)
    assert len(pool.rows) == 43 and pool.n_prototypes == 23
    # cubic SrZrO3 lies 0.055 eV/atom above the hull: outside the default 0.05 window, inside a wider one
    assert pool.row(ID["SrZrO3"]) is None
    assert make_pool(tmp_path, max_ehull=0.1).row(ID["SrZrO3"])["energy_above_hull"] == pytest.approx(0.05491)
    rock_salt = [r for r in pool.rows if row_prototype(r) == "AB_225"]
    assert len(rock_salt) == 7
    rng = np.random.default_rng(1)
    drawn = [pool.sample_row(rng) for _ in range(6000)]
    share = Counter(row_prototype(r) for r in drawn)["AB_225"] / len(drawn)
    assert share == pytest.approx(1 / 23, abs=0.012)
    within = Counter(r["material_id"] for r in drawn if row_prototype(r) == "AB_225")
    assert len(within) == 7 and min(within.values()) > 0.5 * max(within.values())
    rng_a, rng_b = np.random.default_rng(9), np.random.default_rng(9)
    assert [pool.sample_row(rng_a)["material_id"] for _ in range(50)] == \
           [pool.sample_row(rng_b)["material_id"] for _ in range(50)]


def test_empty_pool_raises_lookup_error(tmp_path):
    pool = make_pool(tmp_path, keep=())
    assert pool.rows == []
    with pytest.raises(LookupError):
        pool.sample_row(np.random.default_rng(0))


def test_get_structure_fetches_canonicalises_and_caches(tmp_path):
    client = FakeClient()
    pool = make_pool(tmp_path, client=client, lazy_batch=1)
    structure = pool.get_structure(ID["Li2MnO3"])
    assert client.calls == [[ID["Li2MnO3"]]]
    assert len(structure) == 12                                      # MP cell has 24 sites; primitive has 12
    assert all(isinstance(site.specie, Element) for site in structure) and structure.site_properties == {}
    assert pool.is_cached(ID["Li2MnO3"]) and not pool.is_cached(ID["NaCl"])
    files = list((tmp_path / "structures" / "fixture").glob("*.json"))
    assert [f.name for f in files] == [f"{ID['Li2MnO3']}.json"]
    again = pool.get_structure(ID["Li2MnO3"])
    assert len(client.calls) == 1 and again == structure and again is not structure
    again.replace_species({"Li": "Na"})                              # callers may modify what they get
    assert pool.get_structure(ID["Li2MnO3"]).composition.reduced_formula == "Li2MnO3"
    # a second pool without a client serves the same structure from disk
    offline = make_pool(tmp_path, client=None)
    offline.client = None
    assert offline.get_structure(ID["Li2MnO3"]) == structure
    # magmom site property of real API documents is stripped
    assert "magmom" in Structure.from_dict(DOCS[0]["structure"]).site_properties
    assert pool.get_structure(DOCS[0]["material_id"]).site_properties == {}


def test_lazy_fetch_warms_the_cache_in_batches(tmp_path):
    client = FakeClient()
    pool = make_pool(tmp_path, client=client, lazy_batch=10)
    first_id = pool.rows[0]["material_id"]
    pool.get_structure(first_id)
    assert client.calls == [[r["material_id"] for r in pool.rows[:10]]]
    for row in pool.rows[:10]:
        pool.get_structure(row["material_id"])
    assert len(client.calls) == 1


def test_prefetch_requests_only_missing_structures(tmp_path):
    client = FakeClient()
    pool = make_pool(tmp_path, client=client)
    some = [r["material_id"] for r in pool.rows[:5]]
    assert pool.prefetch(some) == 5
    assert pool.prefetch() == 38 and len(client.calls) == 2
    assert set(client.calls[1]).isdisjoint(some)
    assert pool.prefetch() == 0 and len(client.calls) == 2
    cached = list(pool.iter_cached_structures())
    assert [mid for mid, _ in cached] == sorted(r["material_id"] for r in pool.rows)
    source = {d["material_id"]: Structure.from_dict(d["structure"]) for d in DOCS}
    assert all(chem.same_structure(structure, source[mid]) for mid, structure in cached)


def test_unavailable_structures_raise_lookup_error_and_are_not_retried(tmp_path, caplog):
    failing = FakeClient(fail=True)
    pool = make_pool(tmp_path, client=failing, lazy_batch=1)
    with pytest.raises(LookupError):
        pool.get_structure(ID["NaCl"])
    assert pool.prefetch() == 0                                      # failures are logged, never raised
    unknown = make_pool(tmp_path / "b", lazy_batch=1)
    with caplog.at_level("WARNING", logger="umgen.generate.templates"):
        with pytest.raises(LookupError):
            unknown.get_structure("mp-doesnotexist")
    assert "no structure for 1 of 1 requested ids" in caplog.text    # a short answer is reported, not swallowed
    with pytest.raises(LookupError):
        unknown.get_structure("mp-doesnotexist")
    assert unknown.client.calls == [["mp-doesnotexist"]]             # asked once
    no_client = TemplatePool(FakeIndex(), None, tmp_path / "c")
    with pytest.raises(LookupError):
        no_client.get_decorated(ID["NaCl"])


def test_dead_network_is_asked_three_times_only(tmp_path, caplog):
    """Without this a run on a cold cache with no network would spend one timed-out request per draw."""
    client = FakeClient(fail=True)
    pool = make_pool(tmp_path, client=client, lazy_batch=1)
    with caplog.at_level("ERROR", logger="umgen.generate.templates"):
        for row in pool.rows[:10]:
            with pytest.raises(LookupError):
                pool.get_structure(row["material_id"])
    assert len(client.calls) == 3 and "serves cached structures only" in caplog.text
    assert pool.prefetch() == 0 and len(client.calls) == 3
    # a success in between resets the count: three failures must be consecutive
    flaky = FakeClient()
    pool = make_pool(tmp_path / "flaky", client=flaky, lazy_batch=1)
    ids = [row["material_id"] for row in pool.rows[:8]]
    for i, material_id in enumerate(ids):
        flaky.fail = i % 3 != 2                                      # fail, fail, succeed, fail, fail, succeed, ...
        if flaky.fail:
            with pytest.raises(LookupError):
                pool.get_structure(material_id)
        else:
            assert len(pool.get_structure(material_id)) > 0
    assert len(flaky.calls) == 8


def test_corrupt_cache_file_is_refetched(tmp_path):
    client = FakeClient()
    pool = make_pool(tmp_path, client=client, lazy_batch=1)
    pool.get_structure(ID["NaCl"])
    path = tmp_path / "structures" / "fixture" / f"{ID['NaCl']}.json"
    path.write_text("{ truncated")
    assert pool.get_structure(ID["NaCl"]).composition.reduced_formula == "NaCl"
    assert len(client.calls) == 2
    assert [mid for mid, _ in pool.iter_cached_structures()] == [ID["NaCl"]]


def test_get_decorated_is_cached_and_aligned(tmp_path):
    pool = make_pool(tmp_path, lazy_batch=1)
    decorated, method = pool.get_decorated(ID["Fe3O4"])
    assert method == "bva"
    assert Counter(str(site.specie) for site in decorated) == {"Fe2+": 2, "Fe3+": 4, "O2-": 8}
    plain = pool.get_structure(ID["Fe3O4"])
    assert [site.specie.symbol for site in decorated] == [site.specie.symbol for site in plain]
    np.testing.assert_allclose(decorated.frac_coords, plain.frac_coords)
    record = json.loads((tmp_path / "structures" / "fixture" / f"{ID['Fe3O4']}.json").read_text())
    assert record["decoration"]["method"] == "bva" and sorted(set(record["decoration"]["oxidation_states"])) == [-2, 2, 3]
    cached, method2 = pool.get_decorated(ID["Fe3O4"])                # second call reads the stored integers
    assert method2 == "bva" and cached == decorated
    assert pool.get_decorated(ID["AlNi3"]) == (None, "intermetallic")
    assert pool.get_decorated(ID["AlNi3"]) == (None, "intermetallic")
    assert json.loads((tmp_path / "structures" / "fixture" / f"{ID['AlNi3']}.json").read_text())["decoration"] == {
        "method": "intermetallic"}


def test_add_structure_registers_a_hypothetical_parent(tmp_path):
    pool = make_pool(tmp_path, keep=("NaCl",))
    pool.prefetch()
    new = Structure.from_spacegroup("Pm-3m", Lattice.cubic(4.1), ["Ba", "Sn", "O"],
                                    [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0]])
    row = pool.add_structure("umgen:c1", new, {"formula_pretty": "BaSnO3", "energy_above_hull": 0.01})
    assert row["material_id"] == "umgen:c1" and row["formula_anonymous"] == "ABC3" and row["spacegroup_number"] == 221
    assert row["nsites"] == 5 and row["nelements"] == 3 and row["chemsys"] == "Ba-O-Sn" and row["hypothetical"] is True
    assert row_prototype(row) == "ABC3_221" and pool.n_prototypes == 2 and len(pool.rows) == 2
    assert pool.is_cached("umgen:c1") and pool.row("umgen:c1") is row
    assert pool.get_structure("umgen:c1").composition.reduced_formula == "BaSnO3"
    decorated, method = pool.get_decorated("umgen:c1")
    assert method == "bva" and {str(sp) for sp in decorated.composition.elements} == {"Ba2+", "Sn4+", "O2-"}
    rng = np.random.default_rng(0)
    assert {pool.sample_row(rng)["material_id"] for _ in range(60)} == {ID["NaCl"], "umgen:c1"}
    # hypothetical structures never reach the disk cache or the statistics of known structures
    assert [mid for mid, _ in pool.iter_cached_structures()] == [ID["NaCl"]]
    assert not list((tmp_path / "structures").rglob("*umgen*"))
    # registering the same id again replaces the earlier entry
    pool.add_structure("umgen:c1", pool.get_structure(ID["NaCl"]))
    assert len(pool.rows) == 2 and pool.n_prototypes == 1 and pool.row("umgen:c1")["formula_pretty"] == "NaCl"
    big = pool.get_structure(ID["NaCl"])
    big.make_supercell([3, 3, 3])
    for i in range(len(big)):
        big.replace(i, "K" if i % 5 == 0 else big[i].specie)
    small_pool = make_pool(tmp_path / "small", keep=("NaCl",), max_sites=10)
    with pytest.raises(ValueError):
        small_pool.add_structure("umgen:big", big)


# ---------------------------------------------------------------------------------- substitution model
def test_hautier_model_numbers():
    """Research snippet B: 230 species; P(Ba2+ | Sr2+) = 0.14328, P(Sr2+ | Ba2+) = 0.07431."""
    table = ionic.species_table()
    assert len(table) == 230 and list(table) == sorted(table, key=str)
    assert Counter(int(s.oxi_state) for s in table if s.oxi_state < 0) == {-1: 4, -2: 3, -3: 1}
    assert ionic.conditional_probability(Species("Ba", 2), Species("Sr", 2)) == pytest.approx(0.143278541, rel=1e-6)
    assert ionic.conditional_probability(Species("Sr", 2), Species("Ba", 2)) == pytest.approx(0.074311607, rel=1e-6)
    assert ionic.in_table(Species("Sr", 2)) and not ionic.in_table(Species("Te", -2))
    assert not ionic.in_table(Element("Sr"))


def test_sampler_candidates():
    sampler = SubstitutionSampler(1.0, exclude_elements=("Ba",))
    species, probabilities = sampler.candidates(Species("Sr", 2))
    assert probabilities.sum() == pytest.approx(1.0)
    assert all(s.oxi_state > 0 and s.symbol != "Ba" for s in species)
    assert list(species) == sorted(species, key=str)
    assert species[int(probabilities.argmax())] == Species("Sr", 2)   # keeping the species is the likeliest draw
    anions, _ = sampler.candidates(Species("O", -2))
    assert {str(s) for s in anions} == {"Br-", "Cl-", "F-", "I-", "N3-", "O2-", "S2-", "Se2-"}
    assert sampler.candidates(Species("Te", -2))[0] == ()
    assert SubstitutionSampler(1.0, exclude_elements=("Sr",)).candidates(Species("Sr", 2))[0].count(Species("Sr", 2)) == 0
    hot = SubstitutionSampler(2.0).candidates(Species("Sr", 2))[1]
    cold = SubstitutionSampler(1.0).candidates(Species("Sr", 2))[1]
    assert hot.max() < cold.max()                                     # temperature flattens the distribution
    with pytest.raises(ValueError):
        SubstitutionSampler(0.0)


def test_sampler_draw_is_seeded_and_keeps_the_charge_sign():
    sampler = SubstitutionSampler(1.5, exclude_elements=DEFAULT_EXCLUDED_ELEMENTS)
    rng_a, rng_b = np.random.default_rng(4), np.random.default_rng(4)
    a = [sampler.draw(Species("Ti", 4), rng_a) for _ in range(40)]
    assert a == [sampler.draw(Species("Ti", 4), rng_b) for _ in range(40)]
    assert all(s.oxi_state > 0 and s.symbol not in DEFAULT_EXCLUDED_ELEMENTS for s in a)
    assert len(set(a)) > 5
    assert sampler.draw(Species("Te", -2), rng_a) is None


def test_chemically_distinct_rule():
    sr, ti, o = Species("Sr", 2), Species("Ti", 4), Species("O", -2)
    fe2, fe3, mn2, mn3 = Species("Fe", 2), Species("Fe", 3), Species("Mn", 2), Species("Mn", 3)
    distinct = SubstitutionSampler.chemically_distinct
    assert distinct([sr, ti, o], [Species("Ba", 2), Species("Zr", 4), o])
    assert not distinct([sr, ti, o], [Species("Ti", 2), ti, o])        # two parent elements onto one element
    assert not distinct([sr, ti, o], [Species("Ba", 2), Species("Ba", 2), o])
    assert distinct([fe2, fe3, o], [mn2, mn3, o])                      # mixed valence kept: Fe3O4 -> Mn3O4
    assert distinct([fe2, fe3, o], [Species("Mg", 2), Species("Al", 3), o])
    assert not distinct([fe2, fe3, o], [mn3, mn3, o])                  # the two sublattices would merge


def test_sample_mapping_is_neutral_and_seeded():
    sampler = SubstitutionSampler(1.5, exclude_elements=DEFAULT_EXCLUDED_ELEMENTS)
    composition = Composition({Species("Sr", 2): 1, Species("Ti", 4): 1, Species("O", -2): 3})
    rng = np.random.default_rng(11)
    seen = []
    for _ in range(200):
        mapping, log_prob = sampler.sample_mapping(composition, rng)
        assert sum(new.oxi_state * composition[old] for old, new in mapping.items()) == pytest.approx(0)
        assert any(old != new for old, new in mapping.items())
        assert all(old.oxi_state * new.oxi_state > 0 for old, new in mapping.items())
        assert len({new.symbol for new in mapping.values()}) == 3
        assert log_prob == pytest.approx(sum(math.log(ionic.conditional_probability(n, o)) for o, n in mapping.items()))
        seen.append(tuple(str(mapping[k]) for k in sorted(mapping, key=str)))
    rng = np.random.default_rng(11)
    replay = [sampler.sample_mapping(composition, rng)[0] for _ in range(200)]
    assert seen == [tuple(str(m[k]) for k in sorted(m, key=str)) for m in replay]
    assert any(m[Species("Sr", 2)].oxi_state != 2 for m in replay)    # aliovalent coupled swaps do occur
    telluride = Composition({Species("Cd", 2): 1, Species("Te", -2): 1})
    assert sampler.sample_mapping(telluride, rng) is None             # Te2- is outside the model
    assert sampler.sample_mapping(Composition("NaCl"), rng) is None   # not decorated
    assert sampler.sample_mapping(composition, rng, max_tries=0) is None


# ------------------------------------------------------------------------------------------ ionic arm
def test_generator_satisfies_the_protocol(tmp_path):
    generator = IonicSubstitutionGenerator(make_pool(tmp_path))
    assert isinstance(generator, Generator) and generator.name == "ionic"
    assert generator.temperature == 1.5 and generator.max_sites == 50


def test_same_seed_gives_identical_candidates(tmp_path):
    first = draw(IonicSubstitutionGenerator(make_pool(tmp_path / "a")), seed=42, n=80)
    # second run: a fresh generator, structures and decorations now come from the warm disk cache
    second = draw(IonicSubstitutionGenerator(make_pool(tmp_path / "a")), seed=42, n=80)
    third = draw(IonicSubstitutionGenerator(make_pool(tmp_path / "b")), seed=43, n=80)
    as_dicts = lambda cands: [None if c is None else c.to_dict() for c in cands]   # noqa: E731
    assert as_dicts(first) == as_dicts(second)
    assert as_dicts(first) != as_dicts(third)
    assert sum(c is not None for c in first) > 50


def test_every_candidate_is_well_formed(tmp_path):
    pool = make_pool(tmp_path)
    generator = IonicSubstitutionGenerator(pool, temperature=1.5, max_sites=50, max_elements=5)
    candidates = [c for c in draw(generator, seed=0, n=300) if c is not None]
    assert len(candidates) > 200
    table = {str(s) for s in ionic.species_table()}
    for cand in candidates:
        assert cand.arm == "ionic" and cand.status == "generated" and cand.cid.startswith("ionic-")
        assert 1 < cand.nsites <= 50 and len(cand.elements) <= 5
        assert all(isinstance(site.specie, Element) for site in cand.structure)
        assert cand.structure.site_properties == {} and cand.structure.is_ordered
        assert not set(cand.elements) & set(DEFAULT_EXCLUDED_ELEMENTS)
        # charge neutral under the stored oxidation states
        assert set(cand.oxidation_states) == set(cand.elements)
        assert plausibility.charge_neutral(cand.structure, cand.oxidation_states) is True
        # provenance
        row = pool.row(cand.template_id)
        assert row is not None and cand.prototype == row_prototype(row)
        assert cand.template_formula == Composition(row["formula_pretty"]).reduced_formula
        assert cand.formula != cand.template_formula or cand.meta["aliovalent"]
        assert cand.substitution and all(s["sites"] == "all" and s["from"] != s["to"] for s in cand.substitution)
        assert all(s["from"] in table and s["to"] in table for s in cand.substitution)
        assert all((s["from"][-1] == "-") == (s["to"][-1] == "-") for s in cand.substitution)   # same charge sign
        assert cand.log_prob is not None and math.isfinite(cand.log_prob) and cand.log_prob < 0
        assert cand.meta["decoration"] in ("bva", "guess") and cand.meta["volume_method"] in ("ionic", "atomic")
        assert cand.initial_structure == cand.structure
        # the canonical cell is primitive: canonicalising again changes nothing
        assert len(chem.canonical_cell(cand.structure)) == cand.nsites
        json.dumps(cand.to_dict())
    stats = generator.stats
    assert stats["ok"] == len(candidates) and sum(stats.values()) == 300
    assert stats["parent_not_decorated"] > 0 and stats["species_outside_model"] > 0 and stats["error"] == 0
    # the cheap gates accept most of them (measured: 249 of 260 for this seed)
    passed = sum(plausibility.check(c.structure, c.oxidation_states)["passed"] for c in candidates)
    assert passed / len(candidates) > 0.85


def test_volume_follows_the_predicted_ratio(tmp_path):
    pool = make_pool(tmp_path, keep=("SrTiO3",))
    parent = pool.get_structure(ID["SrTiO3"])
    candidates = [c for c in draw(IonicSubstitutionGenerator(pool), seed=3, n=40) if c is not None]
    assert len(candidates) == 40
    for cand in candidates:
        assert cand.nsites == 5
        assert cand.structure.volume == pytest.approx(parent.volume * cand.meta["volume_ratio"], rel=1e-3)
    assert len({round(c.meta["volume_ratio"], 3) for c in candidates}) > 10


def test_likely_substitutions_dominate_at_temperature_one(tmp_path):
    """Research: the likeliest neighbours of SrTiO3 are BaTiO3, SrSnO3 and CaTiO3."""
    pool = make_pool(tmp_path, keep=("SrTiO3",))
    cold = [c for c in draw(IonicSubstitutionGenerator(pool, temperature=1.0), seed=7, n=400) if c is not None]
    top = [formula for formula, _ in Counter(c.formula for c in cold).most_common(3)]
    assert top[0] == "BaTiO3" and set(top) <= {"BaTiO3", "SrSnO3", "CaTiO3", "SrZrO3", "SrRuO3", "BaSnO3", "SrMnO3"}
    hot = [c for c in draw(IonicSubstitutionGenerator(pool, temperature=2.0), seed=7, n=400) if c is not None]
    assert len({c.formula for c in hot}) > 1.5 * len({c.formula for c in cold})   # measured 329 against 154
    assert np.mean([c.log_prob for c in hot]) < np.mean([c.log_prob for c in cold])
    aliovalent = [c for c in hot if c.meta["aliovalent"]]
    assert len(aliovalent) > 50                                                   # measured 238 of 400
    assert all(plausibility.charge_neutral(c.structure, c.oxidation_states) for c in aliovalent)


def test_mixed_valence_parent(tmp_path):
    """Fe3O4 (Fe2+ and Fe3+ on separate sites) yields spinel-type AB2O4 compositions such as MgFe2O4."""
    pool = make_pool(tmp_path, keep=("Fe3O4",))
    candidates = [c for c in draw(IonicSubstitutionGenerator(pool, temperature=1.0), seed=7, n=150) if c is not None]
    formulas = Counter(c.formula for c in candidates)
    assert formulas.most_common(1)[0][0] == "Mg(FeO2)2" and formulas["Mg(FeO2)2"] > 3     # measured: 6 of 150
    assert all(plausibility.charge_neutral(c.structure, c.oxidation_states) for c in candidates)
    assert all(c.nsites == 14 and c.prototype == "A3B4_227" for c in candidates)
    mixed = [c for c in candidates if any(abs(v - round(v)) > 1e-6 for v in c.oxidation_states.values())]
    assert mixed, "a parent element in two oxidation states may be replaced by another such element"


def test_excluded_elements_never_appear_even_from_the_parent(tmp_path):
    pool = make_pool(tmp_path, keep=("NaCl", "SrTiO3"))
    generator = IonicSubstitutionGenerator(pool, exclude_elements=("Na", "Ti", "Ba", "K"))
    candidates = [c for c in draw(generator, seed=1, n=150) if c is not None]
    assert len(candidates) > 100
    assert not any({"Na", "Ti", "Ba", "K"} & set(c.elements) for c in candidates)


def test_max_elements_and_max_sites_are_enforced(tmp_path):
    pool = make_pool(tmp_path, keep=("Fe3O4", "LiFePO4"))
    binary_or_ternary = IonicSubstitutionGenerator(pool, max_elements=3, max_sites=20)
    candidates = [c for c in draw(binary_or_ternary, seed=2, n=200) if c is not None]
    assert candidates and all(len(c.elements) <= 3 and c.nsites <= 20 for c in candidates)
    assert binary_or_ternary.stats["too_many_sites"] + binary_or_ternary.stats["no_neutral_mapping"] > 0


@pytest.mark.parametrize("keep, outcome", [(("CdTe",), "species_outside_model"), (("AlNi3", "MgCu2"), "parent_not_decorated")])
def test_unusable_parents_return_none(tmp_path, keep, outcome):
    generator = IonicSubstitutionGenerator(make_pool(tmp_path, keep=keep))
    assert draw(generator, seed=0, n=20) == [None] * 20
    assert generator.stats == {outcome: 20}


def test_sample_never_raises(tmp_path):
    dead = FakeClient(fail=True)
    offline = IonicSubstitutionGenerator(make_pool(tmp_path, client=dead))
    assert draw(offline, seed=0, n=10) == [None] * 10 and offline.stats == {"parent_unavailable": 10}
    assert len(dead.calls) == 3
    empty = IonicSubstitutionGenerator(make_pool(tmp_path / "e", keep=()))
    assert draw(empty, seed=0, n=5) == [None] * 5 and empty.stats == {"parent_unavailable": 5}

    class BrokenPool:
        def sample_row(self, rng):
            return {"material_id": "x", "formula_pretty": "NaCl"}

        def get_decorated(self, material_id):
            raise RuntimeError("boom")

    broken = IonicSubstitutionGenerator(BrokenPool())
    assert draw(broken, seed=0, n=3) == [None] * 3 and broken.stats == {"error": 3}


def test_recycled_survivor_can_be_a_parent(tmp_path):
    pool = make_pool(tmp_path, keep=("SrTiO3",))
    generator = IonicSubstitutionGenerator(pool, temperature=1.0)
    survivor = next(c for c in draw(generator, seed=5, n=20) if c is not None)
    pool.add_structure(f"umgen:{survivor.cid}", survivor.structure, {"formula_pretty": survivor.formula})
    children = [c for c in draw(generator, seed=6, n=60) if c is not None]
    from_survivor = [c for c in children if c.template_id == f"umgen:{survivor.cid}"]
    assert from_survivor and all(c.template_formula == survivor.formula for c in from_survivor)


# ----------------------------------------------------------------------------------------------- live
@pytest.mark.live
def test_pool_against_the_real_index_and_api(tmp_path):
    """Real MPIndex from the local cache, real MPClient: fetch a few parents and draw candidates."""
    index_module = pytest.importorskip("umgen.mp.index")
    client_module = pytest.importorskip("umgen.mp.client")
    cache = default_cache_dir()
    if not (cache / "mp").is_dir():
        pytest.skip(f"no Materials Project index under {cache}")
    index = index_module.MPIndex.load(cache)
    pool = TemplatePool(index, client_module.MPClient(), tmp_path, exclude_elements=DEFAULT_EXCLUDED_ELEMENTS,
                        lazy_batch=25)
    assert len(pool.rows) > 20000 and pool.n_prototypes > 3000
    assert [r["material_id"] for r in pool.rows[:500]] == sorted(r["material_id"] for r in pool.rows[:500])
    assert pool.db_version == index.db_version
    # the row layout the pool relies on
    sample = pool.rows[::997]
    assert all(row_prototype(r) == f"{Composition(r['formula_pretty']).anonymized_formula}_{r['spacegroup_number']}"
               for r in sample)
    ids = [r["material_id"] for r in pool.rows[::1500]][:20]
    assert pool.prefetch(ids) == len(ids)
    same_label = 0
    for material_id in ids:
        structure = pool.get_structure(material_id)
        row = pool.row(material_id)
        assert structure.composition.reduced_formula == Composition(row["formula_pretty"]).reduced_formula
        assert len(structure) <= row["nsites"] <= 50
        same_label += chem.prototype_label(structure) == row_prototype(row)
    assert same_label >= len(ids) - 2      # measured 397 of 400: MP's stored space group can differ at 0.1 A
    generator = IonicSubstitutionGenerator(pool)
    candidates = [c for c in draw(generator, seed=0, n=40) if c is not None]
    assert len(candidates) >= 10
    for cand in candidates:
        assert plausibility.charge_neutral(cand.structure, cand.oxidation_states) is True
        assert cand.nsites <= 50 and not set(cand.elements) & set(DEFAULT_EXCLUDED_ELEMENTS)
    replay = [c for c in draw(IonicSubstitutionGenerator(pool), seed=0, n=40) if c is not None]
    assert [c.to_dict() for c in replay] == [c.to_dict() for c in candidates]
