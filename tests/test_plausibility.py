"""Offline tests of umgen.plausibility and umgen.pairdist on real Materials Project structures."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Composition, Lattice, Structure

from umgen import chem, pairdist, plausibility
from umgen.pairdist import PairDistanceLibrary

DATA = Path(__file__).parent / "data" / "chem"
PLAUSIBILITY_KEYS = {"passed", "reasons", "min_dist_ratio", "max_nn_ratio", "vol_per_atom", "n_isolated",
                     "charge_neutral", "smact_valid", "gii", "pair_z_max"}      # as documented on Candidate


@pytest.fixture(scope="module")
def named() -> dict[str, Structure]:
    docs = json.loads((DATA / "named.json").read_text())
    return {Composition(d["formula_pretty"]).reduced_formula: chem.clean(Structure.from_dict(d["structure"]))
            for d in docs}


@pytest.fixture(scope="module")
def mp80() -> list[Structure]:
    rows = json.loads((DATA / "mp80.json").read_text())
    return [Structure(Lattice(r["lattice"]), r["species"], r["frac_coords"]) for r in rows]


@pytest.fixture(scope="module")
def library(mp80) -> PairDistanceLibrary:
    return PairDistanceLibrary.build(mp80, source="test")


SRTIO3_STATES = {"Sr": 2.0, "Ti": 4.0, "O": -2.0}


# ----------------------------------------------------------------------------------------- hard gates
def test_check_returns_exactly_the_documented_keys(named, library):
    result = plausibility.check(named["SrTiO3"], SRTIO3_STATES, library)
    assert set(result) == PLAUSIBILITY_KEYS
    json.dumps(result)                                             # checkpoints are JSON lines


def test_research_numbers_for_srtio3(named):
    """Research snippet G: min_cov 0.8656, max_nn 0.9545, 11.98 A^3/atom; snippet I: GII 0.32."""
    result = plausibility.check(named["SrTiO3"], SRTIO3_STATES)
    assert result["passed"] is True and result["reasons"] == []
    assert result["min_dist_ratio"] == pytest.approx(0.8656, abs=1e-4)
    assert result["max_nn_ratio"] == pytest.approx(0.9545, abs=1e-4)
    assert result["vol_per_atom"] == pytest.approx(11.98, abs=0.005)
    assert result["n_isolated"] == 0
    assert result["gii"] == pytest.approx(0.32, abs=0.005)
    assert result["charge_neutral"] is True
    assert result["pair_z_max"] is None                            # no library given


def test_hard_gates_pass_rate_on_80_real_structures(mp80):
    """Research: the distance gate passes 98.8 percent (79 of 80, lowest ratio 0.674), the others 100 percent."""
    results = [plausibility.check(s) for s in mp80]
    passed = sum(r["passed"] for r in results)
    assert passed / len(results) >= 0.95
    assert passed == 79
    failures = [r for r in results if not r["passed"]]
    assert failures[0]["reasons"] == ["min_dist"]
    assert failures[0]["min_dist_ratio"] == pytest.approx(0.674, abs=0.001)
    assert all(r["n_isolated"] == 0 for r in results)
    assert max(r["max_nn_ratio"] for r in results) < 1.5
    volumes = [r["vol_per_atom"] for r in results]
    assert 5 < min(volumes) and max(volumes) < 80


def test_gates_are_weak_against_compression(mp80):
    """Research: 95 percent of real structures still pass at 0.7 x volume. The gates are sanity checks only."""
    passed = 0
    for structure in mp80:
        squeezed = structure.copy()
        squeezed.scale_lattice(structure.volume * 0.7)
        passed += plausibility.check(squeezed)["passed"]
    assert passed / len(mp80) > 0.85


def test_min_dist_gate(named):
    crowded = named["SrTiO3"].copy()
    crowded.append("O", crowded[0].coords + np.array([0.3, 0.0, 0.0]), coords_are_cartesian=True)
    result = plausibility.check(crowded)
    assert not result["passed"] and "min_dist" in result["reasons"]
    assert result["min_dist_ratio"] < 0.2


def test_isolated_atom_and_volume_gates(named):
    blown_up = named["SrTiO3"].copy()
    blown_up.scale_lattice(blown_up.volume * 10)
    result = plausibility.check(blown_up)
    assert not result["passed"]
    assert set(result["reasons"]) == {"isolated_atom", "volume_per_atom"}
    assert result["n_isolated"] == len(blown_up) and result["max_nn_ratio"] > 1.5
    squeezed = named["SrTiO3"].copy()
    squeezed.scale_lattice(4.9 * len(squeezed))
    assert "volume_per_atom" in plausibility.check(squeezed)["reasons"]


def test_single_isolated_atom_is_counted(named):
    host = named["NaCl"].copy()
    host.make_supercell([[2, 0, 0], [0, 2, 0], [0, 0, 6]])
    lattice = Lattice.from_parameters(host.lattice.a, host.lattice.b, host.lattice.c + 16.0, *host.lattice.angles)
    slab = Structure(lattice, host.species, host.cart_coords, coords_are_cartesian=True)
    slab.append("Na", slab.lattice.get_cartesian_coords([0.5, 0.5, 0.0]) + np.array([0, 0, host.lattice.c + 8.0]),
                coords_are_cartesian=True)
    result = plausibility.check(slab, max_sites=1000)
    assert result["n_isolated"] == 1 and "isolated_atom" in result["reasons"]


def test_neighbour_search_covers_large_atoms():
    """Cs-Cs at 6.5 A is 1.33 x the covalent sum: not isolated, although beyond a fixed 6 A search radius."""
    caesium = Structure(Lattice.cubic(6.5), ["Cs"], [[0, 0, 0]])
    geo = plausibility.geometry(caesium)
    assert geo["n_isolated"] == 0
    assert geo["max_nn_ratio"] == pytest.approx(6.5 / (2 * 2.44), abs=1e-3)
    far = Structure(Lattice.cubic(30.0), ["Cs"], [[0, 0, 0]])
    geo = plausibility.geometry(far)
    assert geo["n_isolated"] == 1 and geo["max_nn_ratio"] == plausibility.NO_NEIGHBOUR_RATIO


def test_site_limit_gate(named):
    big = named["LiFePO4"].copy()
    big.make_supercell([2, 1, 1])
    assert len(big) == 56
    assert plausibility.check(big)["reasons"] == ["too_many_sites"]
    assert plausibility.check(big, max_sites=56)["passed"]


def test_check_never_raises():
    empty = Structure(Lattice.cubic(4.0), [], [])
    result = plausibility.check(empty)
    assert result["passed"] is False and result["reasons"] == ["check_failed"]
    assert set(result) == PLAUSIBILITY_KEYS
    json.dumps(result)
    disordered = Structure(Lattice.cubic(4.0), [{"Na": 0.5, "K": 0.5}, "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    assert plausibility.check(disordered)["reasons"] == ["check_failed"]

    class BrokenLibrary:
        def summary(self, structure):
            raise RuntimeError("boom")

    ok = plausibility.check(Structure(Lattice.cubic(5.64 / 2 ** (1 / 3)), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]),
                            pair_library=BrokenLibrary())
    assert ok["pair_z_max"] is None and "check_failed" not in ok["reasons"]
    # malformed oxidation states cost the soft scores, never the verdict of the hard gates
    rock_salt = Structure(Lattice.cubic(5.64 / 2 ** (1 / 3)), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    odd = plausibility.check(rock_salt, {"Na": "one", "Cl": None})
    assert odd["charge_neutral"] is None and odd["gii"] is None
    assert odd["passed"] == plausibility.check(rock_salt)["passed"] and "check_failed" not in odd["reasons"]


# ---------------------------------------------------------------------------------------- soft scores
def test_charge_neutrality_is_recorded_not_gated(named):
    sto = named["SrTiO3"]
    assert plausibility.check(sto)["charge_neutral"] is None
    wrong = plausibility.check(sto, {"Sr": 2, "Ti": 3, "O": -2})
    assert wrong["charge_neutral"] is False and wrong["passed"] is True
    assert plausibility.check(sto, {"Sr": 2, "O": -2})["charge_neutral"] is None       # Ti missing
    mixed = plausibility.check(named["Fe3O4"], {"Fe": 8 / 3, "O": -2})
    assert mixed["charge_neutral"] is True


def test_smact_validity_is_recorded_not_gated(named, mp80):
    pytest.importorskip("smact")
    assert plausibility.check(named["SrTiO3"])["smact_valid"] is True
    fluorite = named["CaF2"].copy()
    fluorite.replace_species({"Ca": "Na", "F": "Cl"})                  # NaCl2 cannot be charge balanced
    result = plausibility.check(fluorite)
    assert result["smact_valid"] is False
    # research: smact's default settings accept only 86.2 percent (69 of 80) of these real structures
    assert sum(bool(plausibility.check(s)["smact_valid"]) for s in mp80) == 69


def test_gii_needs_bond_valence_parameters_and_states(named):
    assert plausibility.check(named["SrTiO3"])["gii"] is None                        # no oxidation states
    assert plausibility.check(named["K2PtCl6"], {"K": 1, "Pt": 4, "Cl": -1})["gii"] is None   # no parameters for Pt
    stretched = named["SrTiO3"].copy()
    stretched.scale_lattice(stretched.volume * 1.2)
    # research sensitivity: 0.32 at the MP volume, 1.07 at 1.2 x volume
    assert plausibility.check(stretched, SRTIO3_STATES)["gii"] == pytest.approx(1.07, abs=0.01)


def test_gii_distribution_on_real_structures(mp80):
    """Research: median 0.41 and 90 percent below 1.0 on the decorated part of the 80 structures."""
    values = []
    for structure in mp80:
        decorated, _ = chem.decorate(structure)
        if decorated is None:
            continue
        result = plausibility.check(structure, chem.average_oxidation_states(decorated))
        assert result["charge_neutral"] is True
        if result["gii"] is not None:
            values.append(result["gii"])
    assert len(values) >= 60
    assert np.median(values) == pytest.approx(0.42, abs=0.03)
    assert np.mean(np.array(values) <= 1.0) == pytest.approx(0.90, abs=0.02)


def test_pair_library_score_is_attached(named, library):
    result = plausibility.check(named["SrTiO3"], SRTIO3_STATES, library)
    assert result["pair_z_max"] == library.summary(named["SrTiO3"])["pair_z_max"]
    assert result["pair_z_max"] is not None and result["pair_z_max"] >= 0


# -------------------------------------------------------------------------------- pair-distance library
def test_library_statistics(library):
    assert library.n_structures == 80
    assert library.n_pairs == len(library.pairs) > 150
    assert all(key == "-".join(sorted(key.split("-"))) for key in library.pairs)       # canonical keys
    assert list(library.pairs) == sorted(library.pairs)
    phosphate = library.pairs["O-P"]                                                   # P-O bond, about 1.52 A
    assert phosphate["n"] >= 100
    assert phosphate["median"] == pytest.approx(1.52, abs=0.03)
    assert phosphate["p01"] <= phosphate["median"] <= phosphate["p99"]
    assert 0 < phosphate["sigma"] < 0.1
    assert library.ratio_median == pytest.approx(1.0, abs=0.05)                        # distance / covalent sum
    assert 0.02 <= library.ratio_sigma < 0.2
    assert pairdist.pair_key("Na", "Cl") == pairdist.pair_key("Cl", "Na") == "Cl-Na"


def test_first_shell_is_within_tolerance_of_nearest_neighbour(named):
    centre, neighbour, dist = pairdist.first_shell_contacts(named["NaCl"])
    assert len(dist) == 12                                                             # 6 per atom, 2 atoms
    assert np.allclose(dist, dist[0])
    assert all(named["NaCl"][int(i)].specie != named["NaCl"][int(j)].specie for i, j in zip(centre, neighbour))


def test_library_round_trip(tmp_path, library, mp80):
    path = library.save(tmp_path / "sub" / "library.json")
    loaded = PairDistanceLibrary.load(path)
    assert loaded.pairs == library.pairs
    assert (loaded.n_structures, loaded.ratio_median, loaded.ratio_sigma, loaded.tol, loaded.source) == (
        library.n_structures, library.ratio_median, library.ratio_sigma, library.tol, "test")
    assert loaded.site_scores(mp80[3]) == library.site_scores(mp80[3])
    path.write_text(json.dumps({"format": 999, "pairs": {}}))
    with pytest.raises(ValueError):
        PairDistanceLibrary.load(path)


def test_site_scores_shape_and_scale(library, mp80):
    for structure in mp80[:20]:
        scores = library.site_scores(structure)
        assert len(scores) == len(structure)
        assert all(0 <= z <= pairdist.MAX_Z for z in scores)
        summary = library.summary(structure)
        assert set(summary) == {"pair_z_max", "pair_z_mean", "n_pairs_without_stats"}
        assert summary["pair_z_max"] == pytest.approx(max(scores))
        assert summary["pair_z_mean"] == pytest.approx(np.mean(scores), abs=1e-3)
    medians = np.median([library.summary(s)["pair_z_mean"] for s in mp80])
    assert medians < 2.5                                                               # measured 1.41 in sample


def test_scores_respond_to_wrong_volume(library, mp80):
    """A wrong cell volume, which the hard gates miss, moves every contact away from its usual length."""
    worse = 0
    for structure in mp80:
        squeezed = structure.copy()
        squeezed.scale_lattice(structure.volume * 0.6)
        worse += library.summary(squeezed)["pair_z_mean"] > library.summary(structure)["pair_z_mean"]
    assert worse >= 76                                                                 # measured 80 of 80


def test_fallback_for_pairs_without_statistics(library):
    assert "Cl-Na" not in library.pairs or library.pairs["Cl-Na"]["n"] < pairdist.MIN_SAMPLES
    rock_salt = Structure.from_spacegroup("Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    expected, sigma, from_stats = library.reference("Na", "Cl")
    assert from_stats is False
    assert expected == pytest.approx(library.ratio_median * (1.66 + 1.02), abs=1e-6)
    assert sigma == pytest.approx(library.ratio_sigma * (1.66 + 1.02), abs=1e-6)
    summary = library.summary(rock_salt)
    assert summary["n_pairs_without_stats"] == 1
    assert summary["pair_z_max"] < 3                                # 2.82 A against 2.69 +- 0.24
    assert library.reference("O", "P")[2] is True


def test_empty_library_scores_with_covalent_radii(named):
    empty = PairDistanceLibrary.build([])
    assert empty.n_structures == 0 and empty.n_pairs == 0
    summary = empty.summary(named["SrTiO3"])
    # Sr-O (2.76 A), Ti-O (1.95 A) and Sr-Ti (3.38 A, inside 1.25 x 2.76 A around Sr)
    assert summary["n_pairs_without_stats"] == 3
    assert 0 <= summary["pair_z_max"] < 5


def test_site_without_neighbours_gets_the_cap(library):
    lonely = Structure(Lattice.cubic(60.0), ["Na"], [[0, 0, 0]])
    assert library.site_scores(lonely) == [pairdist.MAX_Z]
    assert library.summary(lonely)["pair_z_max"] == pairdist.MAX_Z


def test_build_skips_unusable_structures(mp80):
    disordered = Structure(Lattice.cubic(4.0), [{"Na": 0.5, "K": 0.5}, "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    built = PairDistanceLibrary.build([mp80[0], disordered, mp80[1]])
    assert built.n_structures == 2


class FakePool:
    """Just the part of TemplatePool the library builders use."""

    def __init__(self, structures: list[Structure], cached: int | None = None) -> None:
        self._structures = {f"mp-{i:04d}": s for i, s in enumerate(structures)}
        self.rows = [{"material_id": mid} for mid in self._structures]
        self._cached = set(list(self._structures)[: len(structures) if cached is None else cached])
        self.prefetched: list[list[str]] = []

    def iter_cached_structures(self):
        for mid in sorted(self._cached):
            yield mid, self._structures[mid]

    def prefetch(self, material_ids):
        self.prefetched.append(list(material_ids))
        self._cached.update(material_ids)

    def is_cached(self, material_id):
        return material_id in self._cached

    def get_structure(self, material_id):
        return self._structures[material_id]


def test_build_library_from_pool_saves_under_the_cache_dir(tmp_path, mp80, library):
    pool = FakePool(mp80)
    built = pairdist.build_library_from_pool(tmp_path, pool)
    assert built.pairs == library.pairs
    assert PairDistanceLibrary.load(pairdist.default_library_path(tmp_path)).pairs == library.pairs
    limited = pairdist.build_library_from_pool(None, pool, max_structures=10)
    assert limited.n_structures == 10
    nothing = pairdist.build_library_from_pool(tmp_path / "other", FakePool([]))
    assert nothing.n_structures == 0 and not pairdist.default_library_path(tmp_path / "other").exists()


def test_load_or_build_library(tmp_path, mp80):
    pool = FakePool(mp80, cached=5)                                  # cold cache: 5 of 80 on disk
    first = pairdist.load_or_build_library(tmp_path, pool, sample_size=40)
    assert len(pool.prefetched) == 1 and len(pool.prefetched[0]) == 40      # an even, deterministic sample
    assert pool.prefetched[0] == [row["material_id"] for row in pool.rows][::2]
    assert first.n_structures == 40
    assert pairdist.default_library_path(tmp_path).is_file()
    second = pairdist.load_or_build_library(tmp_path, pool, sample_size=40)
    assert len(pool.prefetched) == 1                                 # loaded from disk, nothing fetched
    assert second.pairs == first.pairs


def test_load_or_build_library_offline_with_cold_cache(tmp_path, mp80):
    class Offline(FakePool):
        def prefetch(self, material_ids):
            raise ConnectionError("no network")

    pool = Offline(mp80, cached=3)
    library = pairdist.load_or_build_library(tmp_path, pool, sample_size=80)
    assert library.n_structures == 3                                 # used for this run
    assert not pairdist.default_library_path(tmp_path).exists()     # but too thin to keep
