"""Tests of the de novo arm (random symmetric structures for random charge-balanced compositions).

All tests are offline: the arm needs no network. Those that run PyXtal are skipped when it is not installed.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Composition, Element

import umgen
from umgen import chem, plausibility
from umgen.config import DEFAULT_EXCLUDED_ELEMENTS
from umgen.generate import Generator
from umgen.generate import denovo
from umgen.generate.denovo import DeNovoGenerator, anion_formers, charge_balanced_compositions
from umgen.types import Candidate

HAVE_PYXTAL = denovo._pyxtal_api() is not None
HAVE_SMACT = denovo._smact_api() is not None
needs_pyxtal = pytest.mark.skipif(not HAVE_PYXTAL, reason="PyXtal is not installed")
needs_smact = pytest.mark.skipif(not HAVE_SMACT, reason="smact is not installed")
needs_alarm = pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="no SIGALRM on this platform")
ALL_SYMBOLS = [Element.from_Z(z).symbol for z in range(1, 119)]


def only(*symbols: str) -> list[str]:
    """An exclusion list that leaves just the given elements."""
    return [s for s in ALL_SYMBOLS if s not in symbols]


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


def nacl_fields(*_args) -> dict:
    """What PyXtal would return for rock salt, in the layout of ``_structure_fields``."""
    return {"lattice": [[0.0, 2.82, 2.82], [2.82, 0.0, 2.82], [2.82, 2.82, 0.0]], "species": ["Na", "Cl"],
            "frac_coords": [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]}


# ---------------------------------------------------------------------------------------- compositions
def test_anion_formers():
    formers = anion_formers()
    assert {"H", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Ge", "As", "Se", "Br", "Sn", "Sb", "Te", "I"} <= formers
    assert not formers & {"Na", "Mg", "Al", "Fe", "Mo", "Co", "Au", "Ga", "Tl", "Bi", "La"}
    assert anion_formers() is formers


def check_compositions(elements, compositions, max_stoichiometry=6):
    formers = anion_formers()
    assert isinstance(compositions, tuple) and list(compositions) == sorted(set(compositions))
    for states, amounts in compositions:
        assert len(states) == len(amounts) == len(elements)
        assert sum(q * a for q, a in zip(states, amounts)) == 0
        assert min(states) < 0 < max(states) and 0 not in states
        assert all(1 <= a <= max_stoichiometry for a in amounts) and math.gcd(*amounts) == 1
        assert all(q > 0 or el in formers for el, q in zip(elements, states))
        # cations are at most as electronegative as anions
        cations = [Element(el).X for el, q in zip(elements, states) if q > 0]
        anions = [Element(el).X for el, q in zip(elements, states) if q < 0]
        assert max(cations) <= min(anions)


@pytest.mark.parametrize("use_smact", [pytest.param(True, marks=needs_smact), False])
def test_charge_balanced_compositions(use_smact):
    assert charge_balanced_compositions(("Cl", "Na"), 6, use_smact) == (((-1, 1), (1, 1)),)
    perovskite = charge_balanced_compositions(("O", "Sr", "Ti"), 6, use_smact)
    assert ((-2, 2, 4), (3, 1, 1)) in perovskite                       # SrTiO3
    check_compositions(("O", "Sr", "Ti"), perovskite)
    for elements in [("Fe", "O"), ("Li", "Mn", "O"), ("Ba", "Cu", "O", "Y"), ("O", "S"), ("Cs", "I", "Pb")]:
        found = charge_balanced_compositions(elements, 6, use_smact)
        assert found, elements
        check_compositions(elements, found)
    small = charge_balanced_compositions(("Al", "O"), 2, use_smact)
    assert small == () and ((3, -2), (2, 3)) in charge_balanced_compositions(("Al", "O"), 3, use_smact)   # Al2O3
    # nothing without an anion former, with one element, or with a repeated element
    assert charge_balanced_compositions(("Al", "Ni"), 6, use_smact) == ()
    assert charge_balanced_compositions(("Mo", "Ta"), 6, use_smact) == ()   # smact alone accepts Mo- here
    assert charge_balanced_compositions(("Na",), 6, use_smact) == ()
    assert charge_balanced_compositions(("Na", "Na"), 6, use_smact) == ()
    assert charge_balanced_compositions(("F", "O"), 6, use_smact) == ()     # two anions, no cation


@needs_smact
def test_smact_offers_more_oxidation_states_than_the_fallback():
    with_smact = charge_balanced_compositions(("O", "Sr", "Ti"), 6, True)
    without = charge_balanced_compositions(("O", "Sr", "Ti"), 6, False)
    assert len(with_smact) == 34 and len(without) == 5 and set(without) <= set(with_smact)
    assert ((-2, 2, 3), (5, 2, 2)) in with_smact and ((-2, 2, 3), (5, 2, 2)) not in without   # Ti3+: Sr2Ti2O5


def test_compositions_without_smact(monkeypatch):
    monkeypatch.setattr(denovo, "_smact_api", lambda: None)
    elements = ("O", "Sr", "Ti")
    assert charge_balanced_compositions(elements, 6, True) == charge_balanced_compositions(elements, 6, False)
    assert DeNovoGenerator().composition_source == "pymatgen_common"


def test_an_element_unknown_to_smact_gives_no_composition(monkeypatch):
    if not HAVE_SMACT:
        pytest.skip("smact is not installed")
    element_class, _ = denovo._smact_api()

    def failing_filter(*args, **kwargs):
        raise ValueError("no oxidation states")

    monkeypatch.setattr(denovo, "_smact_api", lambda: (element_class, failing_filter))
    assert charge_balanced_compositions(("Cl", "Na"), 6, True) == ()


# ---------------------------------------------------------------------------------------- the generator
def test_generator_settings():
    generator = DeNovoGenerator(exclude_elements=DEFAULT_EXCLUDED_ELEMENTS, max_sites=50, max_elements=5)
    assert isinstance(generator, Generator) and generator.name == "denovo"
    assert generator.available is HAVE_PYXTAL
    assert generator.max_sites == 50 and generator.timeout == 5.0 and generator.t_factor == 1.4
    assert len(generator.elements) == 75 and list(generator.elements[:4]) == ["H", "Li", "Be", "B"]
    assert not set(generator.elements) & set(DEFAULT_EXCLUDED_ELEMENTS)
    assert not any(Element(s).is_noble_gas for s in DeNovoGenerator(exclude_elements=()).elements)
    assert generator._sizes == [2, 3, 4] and sum(generator._size_probabilities) == pytest.approx(1.0)
    assert DeNovoGenerator(max_elements=2)._sizes == [2]
    assert generator.composition_source == ("smact_icsd24" if HAVE_SMACT else "pymatgen_common")
    assert DeNovoGenerator(use_smact=False).composition_source == "pymatgen_common"
    with pytest.raises(ValueError):
        DeNovoGenerator(timeout=0)


def test_nothing_to_combine_means_unavailable():
    for generator in (DeNovoGenerator(max_elements=1), DeNovoGenerator(exclude_elements=only("Na"))):
        rng = np.random.default_rng(0)
        state = rng.bit_generator.state
        assert generator.available is False
        assert [generator.sample(rng) for _ in range(3)] == [None] * 3 and generator.stats == {"unavailable": 3}
        assert rng.bit_generator.state == state


def test_missing_pyxtal_means_unavailable(monkeypatch):
    monkeypatch.setattr(denovo, "_pyxtal_api", lambda: None)
    generator = DeNovoGenerator()
    rng = np.random.default_rng(0)
    state = rng.bit_generator.state
    assert generator.available is False
    assert [generator.sample(rng) for _ in range(4)] == [None] * 4 and generator.stats == {"unavailable": 4}
    assert rng.bit_generator.state == state                            # an absent arm consumes no random numbers


@needs_pyxtal
def test_requests_are_consistent_and_seeded():
    generator = DeNovoGenerator(max_sites=30)
    rng = np.random.default_rng(3)
    requests = [generator._request(rng) for _ in range(150)]
    found = [r for r in requests if r is not None]
    assert 15 < len(found) < 90                                        # measured: 27 percent of the draws fit
    for request in found:
        elements, states, amounts = request["elements"], request["states"], request["amounts"]
        assert 2 <= len(elements) <= 4 and list(elements) == sorted(elements, key=lambda s: Element(s).Z)
        assert set(elements) <= set(generator.elements)
        assert sum(q * a for q, a in zip(states, amounts)) == 0
        assert request["counts"] == [request["formula_units"] * a for a in amounts]
        assert sum(request["counts"]) <= 30 and request["formula_units"] in denovo.FORMULA_UNITS
        assert 1 <= request["spacegroup"] <= 230
        group = denovo._group(request["spacegroup"])
        assert group.check_compatible([c * group.cellsize() for c in request["counts"]])[0]
    rng = np.random.default_rng(3)
    assert [generator._request(rng) for _ in range(150)] == requests
    assert len({r["spacegroup"] for r in found}) > 10 and {len(r["elements"]) for r in found} == {2, 3, 4}


@needs_pyxtal
def test_same_seed_gives_identical_candidates():
    first = draw(DeNovoGenerator(max_sites=16), seed=11, n=10)
    second = draw(DeNovoGenerator(max_sites=16), seed=11, n=10)
    third = draw(DeNovoGenerator(max_sites=16), seed=12, n=10)
    as_dicts = lambda cands: [None if c is None else c.to_dict() for c in cands]   # noqa: E731
    assert as_dicts(first) == as_dicts(second)
    assert as_dicts(first) != as_dicts(third)
    assert sum(c is not None for c in first) >= 7


@needs_pyxtal
def test_same_seed_gives_identical_candidates_in_other_processes():
    """Sets are ordered by the string-hash seed of the process: nothing that reaches a candidate may depend on it."""
    code = (f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
            "from test_generate_denovo import *\n"
            "print('DIGEST', digest(draw(DeNovoGenerator(max_sites=12), seed=21, n=5)))\n")
    here = draw(DeNovoGenerator(max_sites=12), seed=21, n=5)
    assert len(kept(here)) >= 3
    assert digest_in_another_process(code, 0) == digest_in_another_process(code, 1) == digest(here)


@needs_pyxtal
def test_every_candidate_is_well_formed():
    generator = DeNovoGenerator(max_sites=24)
    candidates = kept(draw(generator, seed=0, n=30))
    assert len(candidates) >= 22                                       # measured: 143 of 150 at 50 sites
    for cand in candidates:
        assert cand.arm == "denovo" and cand.status == "generated" and cand.cid.startswith("denovo-")
        assert 1 < cand.nsites <= 24 and 2 <= len(cand.elements) <= 4
        assert all(isinstance(site.specie, Element) for site in cand.structure)
        assert cand.structure.site_properties == {} and cand.structure.is_ordered
        assert not set(cand.elements) & set(DEFAULT_EXCLUDED_ELEMENTS)
        assert cand.initial_structure == cand.structure
        assert len(chem.canonical_cell(cand.structure)) == cand.nsites
        # no parent, no substitution
        assert cand.template_id is None and cand.template_formula is None and cand.prototype is None
        assert cand.substitution == [] and cand.log_prob is None and cand.flags == []
        # charge neutral under the oxidation states the composition was built from
        assert set(cand.oxidation_states) == set(cand.elements)
        assert all(float(q).is_integer() and q != 0 for q in cand.oxidation_states.values())
        assert plausibility.charge_neutral(cand.structure, cand.oxidation_states) is True
        assert all(q > 0 or el in anion_formers() for el, q in cand.oxidation_states.items())
        meta = cand.meta
        assert 1 <= meta["spacegroup_requested"] <= 230
        assert meta["spacegroup_generated"] == chem.spacegroup_number(cand.structure)
        assert meta["t_factor"] == 1.4 and 0 <= meta["pyxtal_seed"] < 2 ** 31
        assert meta["composition_source"] == generator.composition_source
        per_formula_unit = Composition(cand.formula).num_atoms
        assert cand.nsites % per_formula_unit == 0 and cand.nsites <= meta["formula_units"] * per_formula_unit
        assert Candidate.from_dict(json.loads(json.dumps(cand.to_dict()))).to_dict() == cand.to_dict()
    stats = generator.stats
    assert stats["ok"] == len(candidates) and sum(stats.values()) == 30 and stats["error"] == 0
    assert set(stats) <= {"ok", "timeout", "generation_failed", "no_request"}
    # t_factor = 1.4 keeps the atoms apart (measured: 138 of 143 pass the hard gates)
    passed = sum(plausibility.check(c.structure, c.oxidation_states)["passed"] for c in candidates)
    assert passed / len(candidates) > 0.8
    # PyXtal usually lands in the requested space group or a supergroup of it (measured: the same in 121 of 143)
    same = sum(c.meta["spacegroup_generated"] == c.meta["spacegroup_requested"] for c in candidates)
    assert same > len(candidates) / 2


@needs_pyxtal
def test_limits_and_exclusions():
    allowed = ("Na", "K", "Mg", "Ca", "Cl", "Br", "O", "S")
    generator = DeNovoGenerator(exclude_elements=only(*allowed), max_sites=8, max_elements=2)
    assert generator.elements == ("O", "Na", "Mg", "S", "Cl", "K", "Ca", "Br")
    candidates = kept(draw(generator, seed=4, n=12))
    assert len(candidates) >= 8
    assert all(set(c.elements) <= set(allowed) and len(c.elements) == 2 and c.nsites <= 8 for c in candidates)
    assert all(plausibility.charge_neutral(c.structure, c.oxidation_states) for c in candidates)


@needs_pyxtal
def test_fallback_compositions_generate_structures():
    generator = DeNovoGenerator(max_sites=12, use_smact=False)
    candidates = kept(draw(generator, seed=2, n=6))
    assert len(candidates) >= 3
    for cand in candidates:
        assert cand.meta["composition_source"] == "pymatgen_common"
        assert plausibility.charge_neutral(cand.structure, cand.oxidation_states) is True
        assert all(q in Element(el).common_oxidation_states for el, q in cand.oxidation_states.items())


def test_no_request_when_nothing_is_charge_balanced():
    metals = DeNovoGenerator(exclude_elements=only("Na", "K", "Mg"))
    if not metals.available:
        pytest.skip("PyXtal is not installed")
    assert draw(metals, seed=0, n=5) == [None] * 5 and metals.stats == {"no_request": 5}
    hasty = DeNovoGenerator(max_tries=0)
    assert draw(hasty, seed=0, n=3) == [None] * 3 and hasty.stats == {"no_request": 3}


# ------------------------------------------------------------------------------- failures and the limit
@needs_pyxtal
def test_generation_failures_never_raise(monkeypatch):
    def broken(*args):
        raise RuntimeError("PyXtal could not place the atoms")

    monkeypatch.setattr(denovo, "_structure_fields", broken)
    generator = DeNovoGenerator(max_sites=12)
    assert draw(generator, seed=0, n=4) == [None] * 4 and generator.stats == {"generation_failed": 4}
    # a structure of another composition than the one requested is not passed on
    monkeypatch.setattr(denovo, "_structure_fields", nacl_fields)
    other = DeNovoGenerator(exclude_elements=only("Mg", "O"), max_sites=12)
    assert draw(other, seed=0, n=3) == [None] * 3 and other.stats == {"wrong_composition": 3}
    salt = DeNovoGenerator(exclude_elements=only("Na", "Cl"), max_sites=12)
    made = draw(salt, seed=0, n=3)
    assert [c.formula for c in made] == ["NaCl"] * 3 and made[0].oxidation_states == {"Na": 1.0, "Cl": -1.0}
    assert made[0].nsites == 2 and made[0].meta["spacegroup_generated"] == 225
    # an unexpected error anywhere in the attempt is counted, not raised
    monkeypatch.setattr(DeNovoGenerator, "_request", lambda self, rng: 1 / 0)
    faulty = DeNovoGenerator()
    assert draw(faulty, seed=0, n=3) == [None] * 3 and faulty.stats == {"error": 3}


@needs_pyxtal
@needs_alarm
def test_time_limit_stops_a_hanging_generation(monkeypatch):
    def hangs(*args):
        time.sleep(30)

    def swallows_the_first_alarm(*args):
        try:
            time.sleep(30)
        except BaseException:   # noqa: BLE001 - PyXtal's from_random has a bare except of this kind
            pass
        time.sleep(30)

    handler_before = signal.getsignal(signal.SIGALRM)
    for function in (hangs, swallows_the_first_alarm):   # the second needs the repeated alarm, one second later
        monkeypatch.setattr(denovo, "_structure_fields", function)
        generator = DeNovoGenerator(max_sites=12, timeout=0.3)
        started = time.monotonic()
        assert generator.sample(np.random.default_rng(0)) is None
        assert time.monotonic() - started < 10.0 and generator.stats == {"timeout": 1}   # not the 30 s of the sleep
        assert signal.getsignal(signal.SIGALRM) is handler_before
        assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)


@needs_pyxtal
@needs_alarm
def test_time_limit_restores_a_timer_of_the_caller(monkeypatch):
    fired = []
    own_handler = lambda signum, frame: fired.append(signum)   # noqa: E731
    previous = signal.signal(signal.SIGALRM, own_handler)
    try:
        signal.setitimer(signal.ITIMER_REAL, 60.0)
        monkeypatch.setattr(denovo, "_structure_fields", nacl_fields)
        salt = DeNovoGenerator(exclude_elements=only("Na", "Cl"), max_sites=12, timeout=0.5)
        assert salt.sample(np.random.default_rng(0)).formula == "NaCl"
        assert signal.getsignal(signal.SIGALRM) is own_handler
        remaining, interval = signal.getitimer(signal.ITIMER_REAL)
        assert 50.0 < remaining <= 60.0 and interval == 0.0 and fired == []
        # a timer of the caller that runs out during the generation fires right after it
        signal.setitimer(signal.ITIMER_REAL, 0.2)
        monkeypatch.setattr(denovo, "_structure_fields", lambda *args: time.sleep(0.4) or nacl_fields())
        assert salt.sample(np.random.default_rng(0)).formula == "NaCl"
        time.sleep(0.05)
        assert fired == [signal.SIGALRM]
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous)


@needs_pyxtal
@needs_alarm
def test_real_generation_under_an_impossible_limit():
    """One millisecond is not enough for PyXtal: every request that is made ends as a timeout."""
    generator = DeNovoGenerator(max_sites=12, timeout=0.001)
    assert draw(generator, seed=1, n=4) == [None] * 4
    assert generator.stats["timeout"] >= 3 and set(generator.stats) <= {"timeout", "no_request"}
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)


@needs_pyxtal
def test_outside_the_main_thread_a_child_process_does_the_work():
    """SIGALRM cannot be armed in a worker thread; the result must not depend on where sample runs."""
    in_main = draw(DeNovoGenerator(max_sites=12), seed=5, n=2)
    results: list = []

    def work():
        results.append(denovo._alarm_usable())
        results.extend(draw(DeNovoGenerator(max_sites=12), seed=5, n=2))

    worker = threading.Thread(target=work)
    worker.start()
    worker.join()
    assert results[0] is False and len(results) == 3
    as_dicts = lambda cands: [None if c is None else c.to_dict() for c in cands]   # noqa: E731
    assert as_dicts(results[1:]) == as_dicts(in_main) and any(c is not None for c in in_main)


@needs_pyxtal
def test_child_process_reports_failures_and_timeouts(monkeypatch):
    monkeypatch.setattr(denovo, "_alarm_usable", lambda: False)        # as on a platform without SIGALRM
    arguments = (["Na", "Cl"], [1, 1], 225, 7, 1.4)
    fields = denovo._call_in_child(arguments, 20.0)
    # PyXtal answers with the conventional cell; build_candidate reduces it to the primitive one
    assert sorted(fields["species"]) == ["Cl"] * 4 + ["Na"] * 4 and np.array(fields["lattice"]).shape == (3, 3)
    assert fields == denovo._structure_fields(*arguments)              # the same numbers as in this process
    with pytest.raises(RuntimeError, match="not compatible with symmetry 227"):
        denovo._call_in_child((["Na", "Cl"], [1, 1], 227, 7, 1.4), 20.0)   # Fd-3m has no position of multiplicity 1
    if hasattr(signal, "SIGALRM"):
        with pytest.raises(denovo._Deadline):
            denovo._call_in_child(arguments, 0.001)
    # a child that cannot answer at all (here: no interpreter output) is a failure, not a crash
    monkeypatch.setattr(denovo, "_CHILD_CODE", "pass")
    with pytest.raises(RuntimeError, match="gave no result"):
        denovo._call_in_child(arguments, 20.0)
