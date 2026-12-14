"""Confidence estimates for candidates.

Two different things are reported and they must not be confused:

``p_stable``
    A probability that an independent DFT calculation would place the composition within
    ``threshold`` eV/atom of the convex hull. It is calibrated on known-answer cases from the same run
    (see ``Calibration``): candidates whose composition already has a DFT result in the Materials
    Project (controls) or in Alexandria. When too few such cases exist it falls back to an
    uncalibrated prior, and says so.

``score``
    A 0-100 ranking number: ``100 * p_stable * structure_factor * relaxation_factor``. The two factors
    are heuristics (documented below), so the score is a ranking aid, not a probability. It plays the
    role that pLDDT plays for AlphaFold models, with the difference that only ``p_stable`` has a
    calibration behind it.

Per-site confidences (0-100) come from the data-mined pair-distance prior: a site whose shortest
contacts look like those in known crystals scores high. They are written into the CIF files the way
AlphaFold writes pLDDT into the B-factor column.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Sequence

import numpy as np

from .config import EHULL_KEEP
from .types import Candidate

# Spread of the fallback prior, eV/atom. The measured in-distribution error of MatterSim-1M on known
# Materials Project compounds is about 0.016 (MAE); published out-of-distribution errors of universal
# potentials on generated structures are several times larger, so the prior assumes 0.06.
PRIOR_SIGMA = 0.06
MIN_CALIBRATION_CASES = 30
MIN_CASES_PER_CLASS = 5

# Multipliers applied to the ranking score for caveats raised by earlier stages. They are judgement
# values, chosen to reorder candidates with known weaknesses below clean ones, not fitted quantities.
FLAG_FACTORS = {
    "not_converged": 0.80,
    "relaxation_seed_sensitive": 0.80,
    "large_volume_change": 0.90,
    "energy_increased": 0.90,
    "plus_u_chemistry": 0.85,
    "peroxide_or_superoxide_possible": 0.80,
    "below_hull_suspicious": 0.50,
    "no_charge_model": 0.90,
    "dynamically_unstable": 0.30,
}


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def fit_logistic(x: Sequence[float], y: Sequence[int], l2: float = 1.0, iterations: int = 100) -> tuple[float, float]:
    """Fit ``P(y=1 | x) = sigmoid(a + b * x)`` by Newton's method with a ridge penalty on ``b``.

    ``x`` is standardised internally so the penalty does not depend on units. The penalty keeps the fit
    finite when the two classes are perfectly separated, which is common with a few dozen cases.
    """
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    if xa.size == 0 or xa.size != ya.size:
        raise ValueError("x and y must be non-empty and of equal length")
    mu, sd = float(xa.mean()), float(xa.std())
    sd = sd if sd > 1e-9 else 1.0
    xs = (xa - mu) / sd
    design = np.column_stack([np.ones_like(xs), xs])
    w = np.zeros(2)
    penalty = np.diag([0.0, l2])
    for _ in range(iterations):
        p = _sigmoid(design @ w)
        grad = design.T @ (p - ya) + penalty @ w
        hess = design.T @ (design * (p * (1.0 - p))[:, None]) + penalty + 1e-9 * np.eye(2)
        step = np.linalg.solve(hess, grad)
        w -= step
        if float(np.abs(step).max()) < 1e-10:
            break
    b = w[1] / sd
    a = w[0] - b * mu
    return float(a), float(b)


@dataclass
class Calibration:
    """Maps a predicted energy above hull to ``p_stable``.

    kind: "alexandria" (compositions absent from the Materials Project whose DFT hull distance is in
        Alexandria), "controls" (compositions present in the Materials Project, hull rebuilt without
        them), or "prior" (no data; uncalibrated).
    """

    kind: str
    a: float
    b: float
    threshold: float
    n: int = 0
    n_positive: int = 0
    brier: float | None = None
    note: str = ""

    def p_stable(self, e_above_hull: float) -> float:
        return float(_sigmoid(self.a + self.b * float(e_above_hull)))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def prior_calibration(threshold: float = EHULL_KEEP, sigma: float = PRIOR_SIGMA) -> Calibration:
    """Uncalibrated fallback: a logistic approximation of a normal error with standard deviation ``sigma``."""
    scale = sigma * math.sqrt(3.0) / math.pi
    return Calibration(
        kind="prior",
        a=threshold / scale,
        b=-1.0 / scale,
        threshold=threshold,
        note=f"uncalibrated prior: assumes a {sigma:.2f} eV/atom error on the predicted hull distance",
    )


def fit_calibration(
    predicted: Sequence[float],
    truth: Sequence[float],
    kind: str,
    threshold: float = EHULL_KEEP,
) -> Calibration | None:
    """Calibrate on cases with a known DFT answer. Returns None when the data cannot support a fit."""
    pred = np.asarray(predicted, dtype=float)
    tru = np.asarray(truth, dtype=float)
    ok = np.isfinite(pred) & np.isfinite(tru)
    pred, tru = pred[ok], tru[ok]
    labels = (tru <= threshold).astype(int)
    n, n_pos = int(labels.size), int(labels.sum())
    if n < MIN_CALIBRATION_CASES or n_pos < MIN_CASES_PER_CLASS or n - n_pos < MIN_CASES_PER_CLASS:
        return None
    a, b = fit_logistic(np.clip(pred, -0.3, 1.0), labels)
    if b >= 0.0:
        # A higher predicted hull distance must not raise the probability of stability. If the data say
        # otherwise the predictor carries no usable signal here and the caller should fall back.
        return None
    p = _sigmoid(a + b * np.clip(pred, -0.3, 1.0))
    brier = float(np.mean((p - labels) ** 2))
    return Calibration(kind=kind, a=a, b=b, threshold=threshold, n=n, n_positive=n_pos, brier=brier,
                       note=f"logistic fit on {n} known-answer cases ({n_pos} within {threshold:.2f} eV/atom of the hull)")


def reliability_table(calibration: Calibration, predicted: Sequence[float], truth: Sequence[float],
                      edges: Sequence[float] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0001)) -> list[dict[str, Any]]:
    """Observed fraction of stable cases per bin of predicted probability (the calibration curve)."""
    rows = []
    p = np.array([calibration.p_stable(x) for x in predicted])
    y = (np.asarray(truth, dtype=float) <= calibration.threshold).astype(int)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi)
        rows.append({
            "p_low": float(lo), "p_high": float(min(hi, 1.0)), "n": int(m.sum()),
            "mean_predicted": float(p[m].mean()) if m.any() else None,
            "observed_fraction": float(y[m].mean()) if m.any() else None,
        })
    return rows


def classification_metrics(predicted: Sequence[float], truth: Sequence[float], threshold: float) -> dict[str, Any]:
    """Precision and recall of "predicted within threshold" against "DFT within threshold"."""
    pred = np.asarray(predicted, dtype=float)
    tru = np.asarray(truth, dtype=float)
    ok = np.isfinite(pred) & np.isfinite(tru)
    pred, tru = pred[ok], tru[ok]
    pp, tp = pred <= threshold, tru <= threshold
    n_tp = int((pp & tp).sum())
    return {
        "threshold": threshold,
        "n": int(pred.size),
        "predicted_positive": int(pp.sum()),
        "true_positive": n_tp,
        "truth_positive": int(tp.sum()),
        "precision": n_tp / int(pp.sum()) if pp.any() else None,
        "recall": n_tp / int(tp.sum()) if tp.any() else None,
        "mae": float(np.mean(np.abs(pred - tru))) if pred.size else None,
        "mean_signed_error": float(np.mean(pred - tru)) if pred.size else None,
    }


def site_confidences(site_scores: Iterable[float] | None) -> list[float] | None:
    """Turn robust z-like deviations of each site's shortest contacts into 0-100 confidences.

    A site within one robust standard deviation of what known crystals show scores above 94; three
    deviations give 61, six give 14. The width (3) is a judgement value.
    """
    if site_scores is None:
        return None
    return [round(100.0 * math.exp(-0.5 * (float(z) / 3.0) ** 2), 1) for z in site_scores]


def score_candidate(candidate: Candidate, calibration: Calibration,
                    site_scores: Iterable[float] | None = None) -> dict[str, Any]:
    """Build the ``Candidate.confidence`` dict. Requires a successful stability evaluation."""
    stability = candidate.stability or {}
    e_hull = stability.get("e_above_hull")
    if e_hull is None or not stability.get("ok", False):
        return {"score": 0.0, "p_stable": None, "components": {"reason": "no stability evaluation"}, "per_site": None}
    p_stable = calibration.p_stable(e_hull)
    per_site = site_confidences(site_scores)
    structure_factor = float(np.mean(per_site)) / 100.0 if per_site else 1.0

    flags = set(candidate.flags)
    flags.update((candidate.relax or {}).get("flags") or [])
    flags.update(stability.get("flags") or [])
    phonons = candidate.phonons or {}
    if phonons.get("ok") and phonons.get("dynamically_stable") is False:
        flags.add("dynamically_unstable")
    applied = {f: FLAG_FACTORS[f] for f in sorted(flags) if f in FLAG_FACTORS}
    relaxation_factor = float(np.prod(list(applied.values()))) if applied else 1.0

    score = 100.0 * p_stable * structure_factor * relaxation_factor
    return {
        "score": round(score, 1),
        "p_stable": round(p_stable, 3),
        "components": {
            "calibration": calibration.kind,
            "threshold_ev_per_atom": calibration.threshold,
            "structure_factor": round(structure_factor, 3),
            "relaxation_factor": round(relaxation_factor, 3),
            "flag_factors": applied,
        },
        "per_site": per_site,
    }
