"""Tests for the confidence module (pure numpy, no network, no potential)."""
import math

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from umgen import confidence as cf
from umgen.types import Candidate


def _candidate(e_hull=0.02, flags=(), ok=True):
    s = Structure(Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    c = Candidate(cid="t-1", arm="ionic", structure=s)
    c.stability = {"ok": ok, "e_above_hull": e_hull, "flags": []}
    c.relax = {"ok": True, "flags": []}
    c.flags = list(flags)
    return c


def test_fit_logistic_recovers_known_slope():
    rng = np.random.default_rng(0)
    x = rng.uniform(-0.1, 0.5, 4000)
    p = 1.0 / (1.0 + np.exp(-(3.0 - 30.0 * x)))  # true a=3, b=-30
    y = (rng.uniform(size=x.size) < p).astype(int)
    a, b = cf.fit_logistic(x, y, l2=1e-6)
    assert a == pytest.approx(3.0, abs=0.35)
    assert b == pytest.approx(-30.0, abs=3.0)


def test_fit_logistic_survives_perfect_separation():
    x = [0.0, 0.01, 0.02, 0.3, 0.4, 0.5]
    y = [1, 1, 1, 0, 0, 0]
    a, b = cf.fit_logistic(x, y)
    assert math.isfinite(a) and math.isfinite(b) and b < 0


def test_prior_is_half_at_threshold_and_monotonic():
    cal = cf.prior_calibration(threshold=0.1)
    assert cal.kind == "prior"
    assert cal.p_stable(0.1) == pytest.approx(0.5)
    assert cal.p_stable(0.0) > cal.p_stable(0.05) > cal.p_stable(0.2)
    # one assumed standard deviation above the threshold leaves roughly one chance in six
    assert cal.p_stable(0.1 + cf.PRIOR_SIGMA) == pytest.approx(0.14, abs=0.03)


def test_fit_calibration_needs_enough_cases_of_both_classes():
    assert cf.fit_calibration([0.0] * 10, [0.0] * 10, kind="controls") is None            # too few
    assert cf.fit_calibration([0.0] * 40, [0.0] * 40, kind="controls") is None            # one class only
    rng = np.random.default_rng(1)
    truth = rng.uniform(-0.05, 0.4, 200)
    pred = truth + rng.normal(0.0, 0.03, 200)
    cal = cf.fit_calibration(pred, truth, kind="controls", threshold=0.1)
    assert cal is not None and cal.b < 0 and cal.n == 200
    assert cal.p_stable(0.0) > 0.9 and cal.p_stable(0.3) < 0.1
    table = cf.reliability_table(cal, pred, truth)
    assert sum(r["n"] for r in table) == 200
    top = table[-1]
    assert top["observed_fraction"] > 0.85  # high-probability bin is mostly truly stable


def test_fit_calibration_rejects_uninformative_predictor():
    rng = np.random.default_rng(2)
    truth = rng.uniform(-0.05, 0.4, 300)
    pred = -truth  # anti-correlated: higher prediction, more stable
    assert cf.fit_calibration(pred, truth, kind="controls") is None


def test_classification_metrics_counts():
    m = cf.classification_metrics([0.0, 0.05, 0.2, 0.3], [0.0, 0.2, 0.05, 0.3], threshold=0.1)
    assert m["predicted_positive"] == 2 and m["true_positive"] == 1 and m["truth_positive"] == 2
    assert m["precision"] == pytest.approx(0.5) and m["recall"] == pytest.approx(0.5)
    assert m["mae"] == pytest.approx((0 + 0.15 + 0.15 + 0) / 4)


def test_site_confidences_scale():
    conf = cf.site_confidences([0.0, 1.0, 3.0, 6.0])
    assert conf[0] == 100.0 and conf[1] > 94 and conf[2] == pytest.approx(60.7, abs=0.2) and conf[3] < 15
    assert cf.site_confidences(None) is None


def test_score_combines_probability_structure_and_flags():
    cal = cf.prior_calibration()
    clean = cf.score_candidate(_candidate(0.0), cal, site_scores=[0.0, 0.0])
    assert clean["p_stable"] > 0.9 and clean["score"] == pytest.approx(100 * clean["p_stable"], abs=0.2)
    flagged = cf.score_candidate(_candidate(0.0, flags=["not_converged", "plus_u_chemistry"]), cal, site_scores=[0.0, 0.0])
    assert flagged["score"] == pytest.approx(clean["score"] * 0.80 * 0.85, abs=0.2)
    odd_sites = cf.score_candidate(_candidate(0.0), cal, site_scores=[6.0, 6.0])
    assert odd_sites["score"] < 0.2 * clean["score"]
    assert cf.score_candidate(_candidate(0.3), cal)["score"] < 5


def test_score_without_stability_is_zero():
    out = cf.score_candidate(_candidate(ok=False), cf.prior_calibration())
    assert out["score"] == 0.0 and out["p_stable"] is None


def test_unstable_phonons_lower_the_score():
    cal = cf.prior_calibration()
    c = _candidate(0.0)
    base = cf.score_candidate(c, cal)["score"]
    c.phonons = {"ok": True, "dynamically_stable": False}
    assert cf.score_candidate(c, cal)["score"] == pytest.approx(base * 0.30, abs=0.2)
