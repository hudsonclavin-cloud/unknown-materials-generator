"""A surrogate of the electron-phonon DFPT calculation, and a gate that says whether it applies (metal or not).

**What it learns.** Alexandria's PBEsol DFPT results (see :mod:`umgen.eph.alexandria`): lambda, omega_log,
omega_2 / omega_log and Tc by the full Allen-Dynes equation at mu* = 0.10. The rows and the held-out split
are those of the RT-SuperConductor structure network (scripts/eph_gpu.py there): dynamically stable entries
with a coupling, without lambda > 5 or omega_log < 100 K, and whole element sets sent to fit (75 %),
validation (10 %) or test (15 %) by a hash of the sorted element symbols. The two models' test scores are
therefore on nearly the same compounds (that network also dropped about 450 rows it could not graph).

**How.** Gradient-boosted trees (scikit-learn) on 106 composition and structure descriptors, five
bootstrap members per target. Settings were fixed before any score was seen and are not tuned. The 80 %
interval for Tc is split-conformal: the 80th percentile of the validation rows' absolute error in
ln(1 + Tc). The test rows are scored once per training, and the number of trainings is recorded with the
model, so a reader can tell how often the test split has been looked at.

**What it is not.** A prediction of a calculation, never a measurement, and only for metals: the
release computes the coupling only for metals, so the trees have never seen an insulator. The gate is a
classifier of the Materials Project's GGA metal flag, trained on 154,000 compositions; GGA calls some
Mott insulators metals, so it errs towards "metal" for open-shell transition-metal and rare-earth oxides.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import logging
import math
import pickle
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
from pymatgen.core import Composition, Lattice, Structure

from ..config import MAGNETIC_ELEMENTS  # noqa: F401  (re-exported: older code imports it from here)
from . import alexandria, features, physics

log = logging.getLogger(__name__)

MODEL_VERSION = "umgen-eph-hgb-1"
FEATURE_VERSION = "features-1"
TARGETS = ("ln_lambda", "ln_wlog_k", "ln_w2_over_wlog", "ln1p_tc_ad_mu010")
TC = 3
MEMBERS = 5
INTERVAL = 0.80
LAMBDA_MAX, WLOG_MIN_K = 5.0, 100.0
RARE_ELEMENT_ROWS = 20
#: Fixed before training. Chosen as ordinary settings for some 20,000 rows, not tuned on any score.
TREE_SETTINGS = dict(max_iter=800, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=15,
                     l2_regularization=1e-3, early_stopping=True, validation_fraction=0.1, n_iter_no_change=40)
GATE_SETTINGS = dict(max_iter=600, learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=20,
                     l2_regularization=1e-3, early_stopping=True, validation_fraction=0.1, n_iter_no_change=30)
#: RT-SuperConductor's structure network on the same split (data/benchmarks/local-gpu/eph-20261128/result.json).
REFERENCE_NETWORK = {"source": "RT-SuperConductor eph_gpu.py, run eph-20261128 (CGCNN ensemble of 5, 5.75 GPU hours)",
                     "tc_mae_k": 2.095, "tc_mae_k_fit_median_baseline": 5.376, "tc_spearman": 0.8953,
                     "auc_tc_at_least_10k": 0.9507, "auc_tc_at_least_20k": 0.9607, "lambda_mae": 0.1116,
                     "ln_wlog_mae": 0.122, "rows": {"fit": 18119, "valid": 2364, "test": 3303}}


def model_dir(cache_dir: Path) -> Path:
    return Path(cache_dir) / "eph" / "model"


def element_set(composition: Composition | str) -> str:
    comp = Composition(composition) if isinstance(composition, str) else composition
    return ",".join(sorted(el.symbol for el in comp.elements))


def split_of(elements: str) -> str:
    """fit, valid or test for a whole element set, as RT-SuperConductor's ``split_of`` assigns it."""
    u = int(hashlib.sha256(elements.encode()).hexdigest()[:12], 16) / 16 ** 12
    return "test" if u < 0.15 else "valid" if u < 0.25 else "fit"


def structure_from_compact(compact: dict[str, Any]) -> Structure:
    return Structure(Lattice(compact["lattice"]), compact["species"], compact["frac"])


# ---------------------------------------------------------------------------
# Data


def coupling_rows(cache_dir: Path) -> list[dict[str, Any]]:
    """The training rows: dynamically stable, with a coupling, inside the range harmonic DFPT describes."""
    rows = []
    for r in alexandria.iter_rows(cache_dir):
        if r.get("imag") or r.get("lambda") is None or r.get("wlog_k") is None or r.get("tc_allen_dynes_mu010") is None:
            continue
        if r["lambda"] > LAMBDA_MAX or r["wlog_k"] < WLOG_MIN_K:
            continue
        rows.append(r)
    return rows


def targets_of(rows: Sequence[dict[str, Any]]) -> np.ndarray:
    return np.array([[math.log(r["lambda"]), math.log(r["wlog_k"]), math.log(max(r["w2_k"], r["wlog_k"]) / r["wlog_k"]),
                      math.log1p(max(r["tc_allen_dynes_mu010"], 0.0))] for r in rows], dtype=float)


def _row_features(compact: dict[str, Any]) -> np.ndarray | None:
    try:
        return features.features(structure_from_compact(compact))
    except Exception:
        return None


def feature_matrix(structures: Sequence[dict[str, Any]], workers: int = 4, chunk: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Descriptors of compact structures, in parallel. Returns (X, ok mask)."""
    n = len(features.all_names())
    if workers > 1 and len(structures) > 4 * chunk:
        from ..procs import pool_context

        with pool_context().Pool(workers) as pool:
            made = pool.map(_row_features, structures, chunksize=chunk)
    else:
        made = [_row_features(s) for s in structures]
    ok = np.array([m is not None for m in made])
    X = np.full((len(made), n), np.nan)
    for i, m in enumerate(made):
        if m is not None:
            X[i] = m
    return X, ok


def coupling_features(cache_dir: Path, rows: Sequence[dict[str, Any]], workers: int = 4, batch: int = 2000,
                      progress: Callable[[str], None] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Descriptors of the training rows, kept per Alexandria id so an interrupted or partial build is reused."""
    say = progress or (lambda m: log.info(m))
    path = model_dir(cache_dir) / f"coupling-features-{FEATURE_VERSION}.npz"
    ids: list[str] = []
    X = np.zeros((0, len(features.all_names())))
    ok = np.zeros(0, dtype=bool)
    if path.is_file():
        data = np.load(path, allow_pickle=False)
        ids, X, ok = [str(i) for i in data["ids"]], data["X"], data["ok"]
    index = {mid: i for i, mid in enumerate(ids)}
    missing = [r for r in rows if r["mat_id"] not in index]
    from .. import progress as prog

    for start in range(0, len(missing), batch):
        prog.emit("descriptors", start, len(missing))
        part = missing[start:start + batch]
        Xb, okb = feature_matrix([r["structure"] for r in part], workers)
        ids += [r["mat_id"] for r in part]
        X, ok = np.vstack([X, Xb]), np.concatenate([ok, okb])
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(tmp, ids=np.array(ids), X=X, ok=ok)
        tmp.replace(path)
        say(f"coupling descriptors: {min(start + batch, len(missing))}/{len(missing)} new rows")
        prog.emit("descriptors", min(start + batch, len(missing)), len(missing))
    index = {mid: i for i, mid in enumerate(ids)}
    take = np.array([index[r["mat_id"]] for r in rows], dtype=int)
    return X[take], ok[take]


def _cached_matrix(cache_dir: Path, name: str, ids: Sequence[str], build: Callable[[], tuple[np.ndarray, np.ndarray]]):
    key = hashlib.sha256(("\n".join(ids) + FEATURE_VERSION).encode()).hexdigest()[:16]
    path = model_dir(cache_dir) / f"{name}-{key}.npz"
    if path.is_file():
        data = np.load(path)
        return data["X"], data["ok"]
    X, ok = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X=X, ok=ok)
    return X, ok


# ---------------------------------------------------------------------------
# Metrics


def _auc(truth: np.ndarray, score: np.ndarray) -> float | None:
    from sklearn.metrics import roc_auc_score

    return round(float(roc_auc_score(truth, score)), 4) if 0 < truth.sum() < len(truth) else None


def regression_metrics(Y: np.ndarray, P: np.ndarray, fit_median_tc: float, halfwidth: float | None = None) -> dict:
    from scipy.stats import spearmanr

    tc, tc_hat = np.expm1(Y[:, TC]), np.clip(np.expm1(P[:, TC]), 0.0, None)
    lam, lam_hat = np.exp(Y[:, 0]), np.exp(P[:, 0])
    out = {"rows": int(len(Y)),
           "tc_mae_k": round(float(np.mean(np.abs(tc_hat - tc))), 3),
           "tc_mae_k_fit_median_baseline": round(float(np.mean(np.abs(fit_median_tc - tc))), 3),
           "tc_spearman": round(float(spearmanr(tc, tc_hat)[0]), 4),
           "auc_tc_at_least_10k": _auc(tc >= 10, P[:, TC]), "auc_tc_at_least_20k": _auc(tc >= 20, P[:, TC]),
           "lambda_mae": round(float(np.mean(np.abs(lam_hat - lam))), 4),
           "lambda_spearman": round(float(spearmanr(lam, lam_hat)[0]), 4),
           "ln_wlog_mae": round(float(np.mean(np.abs(P[:, 1] - Y[:, 1]))), 4)}
    parts = np.array([physics.tc_allen_dynes(math.exp(p[0]), math.exp(p[1]), math.exp(p[1] + p[2]), 0.10) for p in P])
    out["tc_mae_k_from_parts"] = round(float(np.mean(np.abs(parts - tc))), 3)
    if halfwidth is not None:
        inside = np.abs(P[:, TC] - Y[:, TC]) <= halfwidth
        out["tc_interval_coverage"] = round(float(inside.mean()), 4)
    return out


# ---------------------------------------------------------------------------
# The models


@dataclass
class CouplingSurrogate:
    members: list[list[Any]]                        # members x targets
    feature_names: list[str]
    halfwidth: list[float]                          # split-conformal half-width per target (ln units)
    spread_p90: float                               # 90th percentile of the members' spread in ln(1 + Tc), validation
    max_nsites: int
    element_rows: dict[str, int]
    meta: dict[str, Any] = field(default_factory=dict)

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mean and spread (standard deviation over members) of each target."""
        stack = np.stack([np.column_stack([m.predict(X) for m in member]) for member in self.members])
        return stack.mean(axis=0), stack.std(axis=0)


@dataclass
class MetalGate:
    model: Any
    meta: dict[str, Any] = field(default_factory=dict)

    def p_metal(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]


def _fit_members(X: np.ndarray, Y: np.ndarray, seed: int, progress: Callable[[str], None]) -> list[list[Any]]:
    from sklearn.ensemble import HistGradientBoostingRegressor

    rng = np.random.default_rng(seed)
    members = []
    for m in range(MEMBERS):
        idx = rng.integers(0, len(X), len(X))
        members.append([HistGradientBoostingRegressor(random_state=seed + 101 * m + t, **TREE_SETTINGS).fit(X[idx], Y[idx, t])
                        for t in range(Y.shape[1])])
        progress(f"coupling surrogate: member {m + 1}/{MEMBERS} trained")
    return members


def train_surrogate(cache_dir: Path, workers: int = 4, seed: int = 0,
                    progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Build descriptors, fit the members on the fit rows, calibrate on validation, score the test rows once."""
    say = progress or (lambda m: log.info(m))
    if not alexandria.is_complete(cache_dir):
        raise RuntimeError("the Alexandria phonon release is not fully downloaded; run `umgen eph data` first")
    rows = coupling_rows(cache_dir)
    say(f"coupling surrogate: {len(rows)} rows; computing descriptors")
    X, ok = coupling_features(cache_dir, rows, workers, progress=say)
    rows = [r for r, k in zip(rows, ok) if k]
    X = X[ok]
    Y = targets_of(rows)
    split = np.array([split_of(element_set(Composition(r["formula"]))) for r in rows])
    fit, valid, test = (split == "fit"), (split == "valid"), (split == "test")
    from .. import progress as prog

    prog.emit("fit", note=f"{int(fit.sum())} training rows")
    members = _fit_members(X[fit], Y[fit], seed, say)
    surrogate = CouplingSurrogate(members=members, feature_names=features.all_names(), halfwidth=[], spread_p90=0.0,
                                  max_nsites=int(max(r["nsites"] for r, f in zip(rows, fit) if f)),
                                  element_rows={})
    counts: dict[str, int] = {}
    for r, f in zip(rows, fit):
        if f:
            for el in set(r["structure"]["species"]):
                counts[el] = counts.get(el, 0) + 1
    surrogate.element_rows = counts
    Pv, Sv = surrogate.predict(X[valid])
    surrogate.halfwidth = [float(np.quantile(np.abs(Pv[:, t] - Y[valid][:, t]), INTERVAL)) for t in range(len(TARGETS))]
    surrogate.spread_p90 = float(np.quantile(Sv[:, TC], 0.90))
    fit_median = float(np.median(np.expm1(Y[fit][:, TC])))
    validation = regression_metrics(Y[valid], Pv, fit_median, surrogate.halfwidth[TC])

    out_dir = model_dir(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scorings_path = out_dir / "test-scorings.json"
    scorings = json.loads(scorings_path.read_text(encoding="utf-8")) if scorings_path.is_file() else {"count": 0}
    scorings["count"] += 1
    scorings_path.write_text(json.dumps(scorings) + "\n", encoding="utf-8")
    Pt, _ = surrogate.predict(X[test])
    test_metrics = regression_metrics(Y[test], Pt, fit_median, surrogate.halfwidth[TC])
    surrogate.meta = {"version": MODEL_VERSION, "features": FEATURE_VERSION, "seed": seed, "members": MEMBERS,
                      "tree_settings": TREE_SETTINGS, "rows": {"fit": int(fit.sum()), "valid": int(valid.sum()),
                                                               "test": int(test.sum())},
                      "data": {"release": alexandria.RELEASE, "licence": alexandria.LICENCE,
                               "citation": alexandria.CITATION},
                      "interval": INTERVAL, "fit_median_tc_k": fit_median}
    report = {"model": surrogate.meta, "validation": validation, "test": test_metrics,
              "test_scorings_so_far": scorings["count"], "reference_network_same_split": REFERENCE_NETWORK,
              "max_training_sites": surrogate.max_nsites}
    with (out_dir / "surrogate.pkl").open("wb") as fh:
        pickle.dump(surrogate, fh)
    (out_dir / "surrogate-report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    _load.cache_clear()
    return report


def metal_rows(cache_dir: Path) -> list[tuple[str, bool]]:
    """(reduced formula, GGA metal flag of its lowest-energy Materials Project entry)."""
    best: dict[str, tuple[float, bool]] = {}
    path = Path(cache_dir) / "mp" / "mp_summary_index.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("is_metal") is None:
                continue
            formula = Composition(r["formula_pretty"]).reduced_formula
            e = r.get("energy_above_hull")
            e = float(e) if e is not None else 9.9
            if formula not in best or e < best[formula][0]:
                best[formula] = (e, bool(r["is_metal"]))
    return sorted((f, m) for f, (_, m) in best.items())


def train_gate(cache_dir: Path, workers: int = 4, seed: int = 0,
               progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    from sklearn.ensemble import HistGradientBoostingClassifier

    say = progress or (lambda m: log.info(m))
    rows = metal_rows(cache_dir)
    formulas = [f for f, _ in rows]
    say(f"metal gate: {len(rows)} Materials Project compositions; computing descriptors")
    from .. import progress as prog

    prog.emit("gate", note=f"{len(rows)} compositions")

    def build():
        if workers > 1:
            from ..procs import pool_context

            with pool_context().Pool(workers) as pool:
                made = pool.map(features.composition_features, formulas, chunksize=256)
        else:
            made = [features.composition_features(f) for f in formulas]
        return np.array(made), np.ones(len(made), dtype=bool)

    X, _ = _cached_matrix(cache_dir, "gate-features", formulas, build)
    y = np.array([m for _, m in rows])
    split = np.array([split_of(element_set(Composition(f))) for f in formulas])
    fit = split == "fit"
    model = HistGradientBoostingClassifier(random_state=seed, **GATE_SETTINGS).fit(X[fit], y[fit])
    gate = MetalGate(model=model)
    report: dict[str, Any] = {"rows": {s: int((split == s).sum()) for s in ("fit", "valid", "test")},
                              "metal_share": round(float(y.mean()), 4)}
    for name in ("valid", "test"):
        mask = split == name
        p = gate.p_metal(X[mask])
        report[name] = {"auc": _auc(y[mask], p), "accuracy_at_0.5": round(float(((p >= 0.5) == y[mask]).mean()), 4),
                        "metals_called_insulators": round(float(((p < 0.5) & y[mask]).sum() / max(y[mask].sum(), 1)), 4),
                        "insulators_called_metals": round(float(((p >= 0.5) & ~y[mask]).sum() / max((~y[mask]).sum(), 1)), 4)}
    gate.meta = {"version": MODEL_VERSION, "features": FEATURE_VERSION, "label": "Materials Project GGA is_metal",
                 "settings": GATE_SETTINGS, **report}
    out_dir = model_dir(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "gate.pkl").open("wb") as fh:
        pickle.dump(gate, fh)
    (out_dir / "gate-report.json").write_text(json.dumps(gate.meta, indent=1, default=str) + "\n", encoding="utf-8")
    _load.cache_clear()
    return gate.meta


# ---------------------------------------------------------------------------
# Use


@lru_cache(maxsize=4)
def _load(cache_dir: str) -> tuple[CouplingSurrogate, MetalGate] | None:
    d = model_dir(Path(cache_dir))
    if not (d / "surrogate.pkl").is_file() or not (d / "gate.pkl").is_file():
        return None
    with (d / "surrogate.pkl").open("rb") as fh:          # written by train_surrogate in this same cache
        surrogate = pickle.load(fh)
    with (d / "gate.pkl").open("rb") as fh:
        gate = pickle.load(fh)
    return surrogate, gate


def available(cache_dir: Path) -> bool:
    """A trained model is in the cache and loads (scikit-learn installed, same major version as at training)."""
    try:
        return _load(str(Path(cache_dir).resolve())) is not None
    except (ImportError, AttributeError, ModuleNotFoundError, pickle.UnpicklingError, EOFError) as exc:
        log.warning("coupling model in the cache does not load (%s); retrain with `umgen eph train`", exc)
        return False


def metal_probability(compositions: Iterable[Composition | str], cache_dir: Path) -> np.ndarray | None:
    """The metal gate's probability that each composition is a metal, or None without a trained model.

    The gate uses composition descriptors only, so this also works for structures that are not relaxed yet.
    """
    if not available(cache_dir):
        return None
    _, gate = _load(str(Path(cache_dir).resolve()))
    rows = [features.composition_features(Composition(c) if isinstance(c, str) else c) for c in compositions]
    if not rows:
        return np.zeros(0)
    return gate.p_metal(np.array(rows))


def estimate(structures: Iterable[Structure], cache_dir: Path,
             dynamically_stable: Sequence[bool | None] | None = None) -> list[dict[str, Any]]:
    """The coupling estimate of each structure (see the module notes for what it is and is not)."""
    loaded = _load(str(Path(cache_dir).resolve()))
    if loaded is None:
        raise RuntimeError("no trained coupling model in the cache; run `umgen eph train` first")
    surrogate, gate = loaded
    structures = list(structures)
    if not structures:
        return []
    X = np.array([features.features(s) for s in structures])
    p_metal = gate.p_metal(X[:, :len(features.composition_names())])
    mean, spread = surrogate.predict(X)
    h = surrogate.halfwidth[TC]
    stable = list(dynamically_stable) if dynamically_stable is not None else [None] * len(structures)
    out = []
    for s, pm, mu, sd, dyn in zip(structures, p_metal, mean, spread, stable):
        lam, wlog = math.exp(mu[0]), math.exp(mu[1])
        w2 = wlog * math.exp(max(mu[2], 0.0))
        tc = max(math.expm1(mu[TC]), 0.0)
        flags = []
        if pm < 0.5:
            flags.append("eph_insulator_expected")
        if len(s) > surrogate.max_nsites:
            flags.append("eph_more_sites_than_any_training_cell")
        rare = sorted({el.symbol for el in s.composition.elements
                       if surrogate.element_rows.get(el.symbol, 0) < RARE_ELEMENT_ROWS})
        if rare:
            flags.append("eph_elements_rare_in_training:" + ",".join(rare))
        magnetic = sorted({el.symbol for el in s.composition.elements} & MAGNETIC_ELEMENTS)
        if magnetic and pm >= 0.5:
            flags.append("eph_magnetic_elements:" + ",".join(magnetic))
        if sd[TC] > surrogate.spread_p90:
            flags.append("eph_members_disagree")
        parts = physics.tc_allen_dynes(lam, wlog, w2, 0.10)
        if max(tc, parts) > 1.0 and not 0.5 <= (tc + 0.1) / (parts + 0.1) <= 2.0:
            flags.append("eph_parts_disagree_with_direct_tc")
        tc13 = physics.tc_allen_dynes(lam, wlog, w2, 0.13)
        if dyn is True and pm >= 0.5 and tc13 >= 2.0:
            flags.append("eph_estimate_meets_rung4_bar")
        elif dyn is None and pm >= 0.5:
            flags.append("eph_dynamic_stability_unchecked")
        out.append({"model": MODEL_VERSION, "p_metal": round(float(pm), 3), "applicable": bool(pm >= 0.5),
                    "lambda": round(lam, 3), "omega_log_k": round(wlog, 1), "omega_2_k": round(w2, 1),
                    "tc_k": round(tc, 2),
                    "tc_interval_k": [round(max(math.expm1(mu[TC] - h), 0.0), 2), round(math.expm1(mu[TC] + h), 2)],
                    "tc_from_parts_mu010_k": round(parts, 2), "tc_from_parts_mu013_k": round(tc13, 2),
                    "spread_ln1p_tc": round(float(sd[TC]), 3), "flags": flags})
    return out


def describe(cache_dir: Path) -> dict[str, Any] | None:
    """The reports written at training, for run summaries."""
    d = model_dir(cache_dir)
    if not (d / "surrogate-report.json").is_file():
        return None
    return {"surrogate": json.loads((d / "surrogate-report.json").read_text(encoding="utf-8")),
            "gate": json.loads((d / "gate-report.json").read_text(encoding="utf-8")) if (d / "gate-report.json").is_file() else None}
