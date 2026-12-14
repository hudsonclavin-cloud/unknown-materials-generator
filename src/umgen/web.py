"""Export a finished run as ``data.json`` for the interactive explorer page in ``web/index.html``.

    umgen web results/seed-1 --out web

The page reads only this file. Everything in it comes from the run's ``run.json`` and
``candidates.jsonl``; nothing is recomputed except space-group symbols and the novelty tier.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

from . import report
from .mp.ids import to_legacy
from .types import Candidate

SOURCE_ORDER = ("mp", "mc3d", "uci", "alexandria", "cod", "nemad", "pubchem", "openalex")


def _num(x: Any, digits: int = 4) -> float | None:
    """Finite floats rounded for the page; None for anything else (NaN is not valid JSON)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, digits) if math.isfinite(v) else None


def _structure(c: Candidate) -> dict[str, Any]:
    s = c.structure
    lattice = [_num(v, 4) for row in s.lattice.matrix for v in row]
    return {
        "lat": lattice,
        "el": [site.specie.symbol for site in s],
        "x": [_num(v % 1.0, 4) for site in s for v in site.frac_coords],
    }


def _verdict(c: Candidate, ehull_keep: float) -> str:
    e = (c.stability or {}).get("e_above_hull")
    if e is None or not math.isfinite(float(e)):
        return "failed"
    if float(e) > ehull_keep:
        return "above"
    return (c.novelty or {}).get("verdict") or "not_checked"


def candidate_entry(c: Candidate, ehull_keep: float) -> dict[str, Any]:
    stability = c.stability or {}
    novelty = c.novelty or {}
    confidence = c.confidence or {}
    verdict = _verdict(c, ehull_keep)
    tier, reasons = report.novelty_tier(c)
    sources = novelty.get("sources") or {}
    alex = (sources.get("alexandria") or {})
    phon = c.phonons or None
    consistency = (c.relax or {}).get("consistency") or {}
    flags = list(dict.fromkeys(list(c.flags) + list((c.relax or {}).get("flags") or [])
                               + list(stability.get("flags") or []) + list(novelty.get("flags") or [])))
    return {
        "id": c.cid,
        "f": c.formula,
        "arm": c.arm,
        "v": verdict,
        "tier": tier if verdict == "unknown" else None,
        "tr": reasons if verdict == "unknown" else [],
        "e": _num(stability.get("e_above_hull")),
        "ef": _num(stability.get("formation_energy_per_atom")),
        "p": _num(confidence.get("p_stable"), 3),
        "sc": _num(confidence.get("score"), 1),
        "sg": report.spacegroup_symbol(c),
        "n": c.nsites,
        "par": c.template_formula,
        "pid": (to_legacy(c.template_id) or c.template_id) if c.template_id else None,
        "proto": c.prototype,
        "sub": [{"from": s.get("from"), "to": s.get("to"), "sites": s.get("sites")} for s in c.substitution or []],
        "dec": [[d.get("formula"), _num(d.get("fraction"), 3)] for d in stability.get("decomposition") or []][:6],
        "src": {name: (sources.get(name) or {}).get("status") for name in SOURCE_ORDER if name in sources},
        "alex": _num((alex.get("extra") or {}).get("min_hull_distance")) if alex.get("status") == "hit" else None,
        "lit": [w.get("title") for w in ((sources.get("openalex") or {}).get("extra") or {}).get("verified") or []][:3],
        "flags": flags,
        "ph": None if not phon else {"ok": bool(phon.get("ok")), "stable": phon.get("dynamically_stable"),
                                     "fmin": _num(phon.get("min_frequency_thz"), 2)},
        "cons": _num(consistency.get("delta_e_per_atom")) if consistency.get("ok") else None,
        "conf": [_num(v, 0) for v in confidence.get("per_site") or []],
        "eph": _eph(c.eph),
        **_structure(c),
    }


def _eph(eph: dict[str, Any] | None) -> dict[str, Any] | None:
    """The coupling estimate, short keys: p(metal), whether it applies, lambda, omega_log, Tc and its range."""
    if not eph:
        return None
    lo, hi = (eph.get("tc_interval_k") or [None, None])[:2]
    return {"pm": _num(eph.get("p_metal"), 3), "ap": bool(eph.get("applicable")), "l": _num(eph.get("lambda"), 3),
            "wl": _num(eph.get("omega_log_k"), 1), "tc": _num(eph.get("tc_k"), 2), "lo": _num(lo, 2),
            "hi": _num(hi, 2), "t13": _num(eph.get("tc_from_parts_mu013_k"), 2), "fl": list(eph.get("flags") or [])}


def _points(candidates: Iterable[Candidate]) -> dict[str, list[list[Any]]]:
    controls, alexandria = [], []
    for c in candidates:
        ctl = c.meta.get("control_result")
        if ctl:
            controls.append([_num(ctl.get("predicted_e_above_hull")), _num(ctl.get("mp_e_above_hull")), c.formula,
                             bool(ctl.get("matches_mp_polymorph"))])
            continue
        if c.status == "rejected" or c.meta.get("control") or not (c.stability or {}).get("ok"):
            continue
        rec = ((c.novelty or {}).get("sources") or {}).get("alexandria") or {}
        truth = (rec.get("extra") or {}).get("min_hull_distance") if rec.get("status") == "hit" else None
        if truth is not None:
            alexandria.append([_num(c.stability["e_above_hull"]), _num(truth), c.formula])
    return {"controls": controls, "alexandria": alexandria}


def build_data(summary: dict[str, Any], candidates: list[Candidate]) -> dict[str, Any]:
    cfg = summary.get("config") or {}
    ehull_keep = float(cfg.get("ehull_keep", 0.1))
    shown = [c for c in candidates
             if c.status != "rejected" and not c.meta.get("control") and (c.stability or {}).get("ok")]
    entries = [candidate_entry(c, ehull_keep) for c in shown]
    order = {"unknown": 0, "computed": 1, "literature": 2, "experimental": 3, "inconclusive": 4, "not_checked": 5,
             "above": 6, "failed": 7}
    entries.sort(key=lambda d: (order.get(d["v"], 9), d["tier"] or "Z", -(d["sc"] or 0), d["e"] if d["e"] is not None else 9, d["id"]))
    totals = (summary.get("funnel") or {}).get("totals") or {}
    verdicts: dict[str, int] = {}
    for d in entries:
        key = f"unknown_{d['tier']}" if d["v"] == "unknown" else d["v"]
        verdicts[key] = verdicts.get(key, 0) + 1
    db = ((summary.get("databases") or {}).get("materials_project") or {})
    return {
        "meta": {
            "seed": cfg.get("seed"), "n_requested": cfg.get("n_candidates"), "ehull_keep": ehull_keep,
            "max_sites": cfg.get("max_sites"), "db_version": db.get("db_version"), "n_mp": db.get("n_summary"),
            "model": (summary.get("model") or {}).get("name"), "hull": summary.get("hull"),
            "finished": summary.get("finished_utc"), "command": summary.get("command"),
            "version": summary.get("umgen_version"), "coverage": summary.get("coverage_statement", ""),
            "not_checked": summary.get("not_checked") or [], "excluded": cfg.get("exclude_elements") or [],
            "timing": summary.get("timing_seconds") or {},
            "workers": cfg.get("workers"),
        },
        "totals": totals,
        "by_arm": (summary.get("funnel") or {}).get("by_arm") or {},
        "rejected": (summary.get("funnel") or {}).get("rejected_by_reason") or {},
        "verdicts": verdicts,
        "validation": summary.get("validation") or {},
        "coupling": _coupling_summary(summary.get("coupling")),
        "points": _points(candidates),
        "cands": entries,
    }


def _coupling_summary(coupling: dict[str, Any] | None) -> dict[str, Any] | None:
    if not coupling or not coupling.get("estimated"):
        return None
    test, ref, gate = coupling.get("test") or {}, coupling.get("reference_network_same_split") or {}, \
        coupling.get("gate_test") or {}
    keys = ("rows", "tc_mae_k", "tc_mae_k_fit_median_baseline", "tc_spearman", "auc_tc_at_least_10k",
            "tc_interval_coverage", "lambda_mae")
    return {"estimated": coupling.get("estimated"), "metals": coupling.get("expected_metals"),
            "model": coupling.get("model"), "test": {k: test.get(k) for k in keys},
            "ref": {k: ref.get(k) for k in ("tc_mae_k", "tc_spearman", "auc_tc_at_least_10k", "lambda_mae")},
            "gate_auc": gate.get("auc"), "citation": (coupling.get("data") or {}).get("citation")}


def export(run_dir: Path, out_dir: Path) -> Path:
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    summary = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    with (run_dir / "candidates.jsonl").open(encoding="utf-8") as fh:
        candidates = [Candidate.from_dict(json.loads(line)) for line in fh if line.strip()]
    data = build_data(summary, candidates)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "data.json"
    path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    return path
