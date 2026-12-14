"""Export finished runs as ``data.json`` for the interactive explorer page in ``web/index.html``.

    umgen web results/seed-1 results/seed-2-metal --out web

One run gives the plain run record; several give a bundle ``{"bundle": 1, "runs": [{"key", "label",
"data"}, ...]}`` and the page shows a run picker. Everything in a run record comes from the run's
``run.json`` and ``candidates.jsonl``; nothing is recomputed except space-group symbols and the novelty tier.

The page fetches ``data.json``, which works only through a web server or a published page. When the page
itself (``index.html``) is in the output directory, the export also writes ``standalone.html``: the same page
with the data inside it, which opens with a double-click or in a file viewer.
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
            "parents": cfg.get("parents", "all"), "parent_pool": summary.get("parent_pool") or {},
            "arms": cfg.get("arms") or {}, "phonons_top": cfg.get("phonons_top"),
            "phonons_by": cfg.get("phonons_by", "hull"),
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


PARENT_LABEL = {"all": "all parents", "metal": "metallic parents", "intermetallic": "intermetallic parents"}
STANDALONE_NAME = "standalone.html"
_DATA_TAG = '<script id="umgen-data" type="application/json">'


def run_label(summary: dict[str, Any]) -> str:
    """Short name of a run for the page's run picker, e.g. ``"Seed 2 · metallic parents, no magnetic elements · 400 draws"``."""
    from .config import MAGNETIC_ELEMENTS

    cfg = summary.get("config") or {}
    parts = [f"Seed {cfg.get('seed', '?')}", PARENT_LABEL.get(cfg.get("parents", "all"), str(cfg.get("parents")))]
    if MAGNETIC_ELEMENTS <= set(cfg.get("exclude_elements") or ()):
        parts[-1] += ", no magnetic elements"
    drawn = ((summary.get("funnel") or {}).get("totals") or {}).get("generated")
    if drawn is not None:
        parts.append(f"{drawn:,} draws")
    return " · ".join(parts)


def load_run(run_dir: Path) -> tuple[dict[str, Any], list[Candidate]]:
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    with (run_dir / "candidates.jsonl").open(encoding="utf-8") as fh:
        candidates = [Candidate.from_dict(json.loads(line)) for line in fh if line.strip()]
    return summary, candidates


def build_bundle(run_dirs: Iterable[Path]) -> dict[str, Any]:
    """The page data of one run, or a bundle of several in the order given (the first is shown first)."""
    runs = []
    for run_dir in run_dirs:
        summary, candidates = load_run(run_dir)
        runs.append({"key": Path(run_dir).name, "label": run_label(summary), "data": build_data(summary, candidates)})
    if not runs:
        raise ValueError("no run given")
    keys = [r["key"] for r in runs]
    if len(set(keys)) != len(keys):
        raise ValueError(f"two runs share a directory name: {keys}")
    return runs[0]["data"] if len(runs) == 1 else {"bundle": 1, "runs": runs}


def embed(page: str, data: dict[str, Any]) -> str:
    """The page with the data inside it, in a JSON script element the page reads before trying ``data.json``.

    Every ``<`` is written as ``\\u003c``, so no text in the data can end the script element.
    """
    if _DATA_TAG in page:
        raise ValueError("the page already holds embedded data")
    marker = "\n<script>"
    at = page.find(marker)
    if at < 0:
        raise ValueError("no <script> element to put the data in front of")
    text = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return page[:at] + "\n" + _DATA_TAG + text + "</script>" + page[at:]


def export(run_dirs: Path | Iterable[Path], out_dir: Path) -> Path:
    """Write ``data.json`` (and ``standalone.html`` when ``index.html`` is in ``out_dir``); returns ``data.json``."""
    if isinstance(run_dirs, (str, Path)):
        run_dirs = [run_dirs]
    out_dir = Path(out_dir)
    data = build_bundle([Path(d) for d in run_dirs])
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "data.json"
    path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    page = out_dir / "index.html"
    if page.is_file():
        (out_dir / STANDALONE_NAME).write_text(embed(page.read_text(encoding="utf-8"), data), encoding="utf-8")
    return path
