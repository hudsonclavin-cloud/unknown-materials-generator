"""Write the results of a run: machine-readable tables, CIF files and a human-readable report.

Wording rule used throughout: the outputs are "proposed hypothetical compounds, unverified". They have
not been confirmed by DFT or experiment, and "not found" always names the sources that were searched.
"""
from __future__ import annotations

import csv
import json
import logging
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

from pymatgen.io.cif import CifWriter
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from .config import EHULL_METASTABLE_P90, EHULL_ON_HULL
from .types import Candidate

log = logging.getLogger(__name__)

HEADLINE_COLUMNS = [
    "rank", "cid", "formula", "score", "p_stable", "e_above_hull_ev_per_atom", "stability_band", "nsites",
    "spacegroup", "prototype", "arm", "parent_id", "parent_formula", "substitution", "decomposes_to",
    "novelty_verdict", "tier", "tier_reason", "sources_hit", "sources_missed", "sources_failed", "novelty_flags",
    "flags", "phonons", "p_metal", "eph_lambda", "eph_omega_log_k", "eph_tc_k", "eph_tc_80pct_k", "eph_flags", "cif",
]

# Flags that say a candidate's composition is unknown but a close relative is known. Such a candidate is
# listed in tier B: probably a family member of something known, or an ordered model of a known solid
# solution (the main failure of published discovery claims). Tier A has none of these flags.
RELATIVE_FLAGS = {
    "lanthanide_or_zr_hf_analogue_known": "the same compound with another lanthanide (or Zr and Hf swapped) is known",
    "near_known_composition": "a composition within 0.05 atomic fraction is known",
    "partial_substitution_of_similar_ions": "part of a site was swapped for a similar ion: may be an ordered "
                                            "model of a known solid solution",
}


def novelty_tier(candidate: Candidate) -> tuple[str, list[str]]:
    """("A", []) when no close relative is known, else ("B", the flags that say why)."""
    flags = set(candidate.flags) | set((candidate.novelty or {}).get("flags") or [])
    reasons = [f for f in RELATIVE_FLAGS if f in flags]
    return ("B" if reasons else "A"), reasons


def stability_band(e_above_hull: float | None) -> str:
    """Label a hull distance using the metastability scale of Sun et al. (Sci. Adv. 2016)."""
    if e_above_hull is None:
        return "not evaluated"
    if e_above_hull <= EHULL_ON_HULL:
        return "on or below hull"
    if e_above_hull <= EHULL_METASTABLE_P90:
        return "within observed metastable range"
    if e_above_hull <= 0.1:
        return "within 0.1 eV/atom"
    return "above 0.1 eV/atom"


def spacegroup_symbol(candidate: Candidate, symprec: float = 0.1) -> str:
    """Space group of the (relaxed) structure. A loose tolerance is used because relaxations start
    from deliberately rattled positions and end with small residual distortions."""
    try:
        sga = SpacegroupAnalyzer(candidate.structure, symprec=symprec)
        return f"{sga.get_space_group_symbol()} ({sga.get_space_group_number()})"
    except Exception:  # spglib can fail on pathological cells; the table should still be written
        return "unknown"


def _substitution_text(candidate: Candidate) -> str:
    parts = []
    for s in candidate.substitution:
        sites = s.get("sites", "all")
        parts.append(f"{s.get('from')}->{s.get('to')}" + ("" if sites in ("all", None) else f" [{sites}]"))
    return "; ".join(parts)


def _decomposition_text(candidate: Candidate) -> str:
    products = (candidate.stability or {}).get("decomposition") or []
    return " + ".join(f"{p['fraction']:.2f} {p['formula']}" for p in products)


def _source_lists(candidate: Candidate) -> tuple[str, str, str]:
    sources = (candidate.novelty or {}).get("sources") or {}
    hit = sorted(n for n, r in sources.items() if r.get("status") == "hit")
    miss = sorted(n for n, r in sources.items() if r.get("status") == "miss")
    failed = sorted(n for n, r in sources.items() if r.get("status") in ("error", "skipped"))
    return ",".join(hit), ",".join(miss), ",".join(failed)


def _phonon_text(candidate: Candidate) -> str:
    ph = candidate.phonons
    if not ph:
        return "not run"
    if not ph.get("ok"):
        return "failed: " + str(ph.get("note", ""))
    verdict = {True: "no imaginary modes", False: "imaginary modes"}.get(ph.get("dynamically_stable"), "unclear")
    return f"{verdict} (min {ph.get('min_frequency_thz', float('nan')):.2f} THz)"


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", text)


def candidate_row(candidate: Candidate, rank: int | None = None, cif_name: str = "") -> dict[str, Any]:
    stability = candidate.stability or {}
    confidence = candidate.confidence or {}
    novelty = candidate.novelty or {}
    hit, miss, failed = _source_lists(candidate)
    novelty_flags = list(novelty.get("flags") or [])
    all_flags = [f for f in dict.fromkeys(list(candidate.flags) + list((candidate.relax or {}).get("flags") or [])
                                          + list(stability.get("flags") or [])) if f not in novelty_flags]
    tier, tier_reasons = novelty_tier(candidate)
    e_hull = stability.get("e_above_hull")
    return {
        "rank": rank if rank is not None else "",
        "cid": candidate.cid,
        "formula": candidate.formula,
        "score": confidence.get("score", ""),
        "p_stable": confidence.get("p_stable", ""),
        "e_above_hull_ev_per_atom": "" if e_hull is None else round(float(e_hull), 4),
        "stability_band": stability_band(e_hull),
        "nsites": candidate.nsites,
        "spacegroup": spacegroup_symbol(candidate),
        "prototype": candidate.prototype or "",
        "arm": candidate.arm,
        "parent_id": candidate.template_id or "",
        "parent_formula": candidate.template_formula or "",
        "substitution": _substitution_text(candidate),
        "decomposes_to": _decomposition_text(candidate),
        "novelty_verdict": novelty.get("verdict", "not checked"),
        "sources_hit": hit,
        "sources_missed": miss,
        "sources_failed": failed,
        "tier": tier if novelty.get("verdict") == "unknown" else "",
        "tier_reason": "; ".join(RELATIVE_FLAGS[f] for f in tier_reasons) if novelty.get("verdict") == "unknown" else "",
        "novelty_flags": ";".join(novelty_flags),
        "flags": ";".join(all_flags),
        "phonons": _phonon_text(candidate),
        **_eph_columns(candidate),
        "cif": cif_name,
    }


def _eph_columns(candidate: Candidate) -> dict[str, Any]:
    """The coupling estimate (umgen.eph); empty where none was made. Coupling values only for likely metals."""
    eph = candidate.eph or {}
    if not eph:
        return {k: "" for k in ("p_metal", "eph_lambda", "eph_omega_log_k", "eph_tc_k", "eph_tc_80pct_k", "eph_flags")}
    metal = bool(eph.get("applicable"))
    lo, hi = (eph.get("tc_interval_k") or ["", ""])[:2]
    return {"p_metal": eph.get("p_metal", ""), "eph_lambda": eph.get("lambda", "") if metal else "",
            "eph_omega_log_k": eph.get("omega_log_k", "") if metal else "",
            "eph_tc_k": eph.get("tc_k", "") if metal else "", "eph_tc_80pct_k": f"{lo}-{hi}" if metal else "",
            "eph_flags": ";".join(eph.get("flags") or [])}


def write_cif(candidate: Candidate, path: Path, header_lines: Sequence[str] = ()) -> None:
    """Write the primitive cell in P1 with a per-site ``confidence`` column when available
    (the analogue of AlphaFold storing pLDDT in the B-factor column), preceded by provenance comments."""
    structure = candidate.structure.copy()
    per_site = (candidate.confidence or {}).get("per_site")
    if per_site and len(per_site) == len(structure):
        structure.add_site_property("confidence", [float(x) for x in per_site])
    body = str(CifWriter(structure, write_site_properties=True))
    comments = "".join(f"# {line}\n" for line in header_lines)
    path.write_text(comments + body, encoding="utf-8")


def _write_csv(path: Path, rows: Iterable[dict[str, Any]], columns: Sequence[str]) -> int:
    n = 0
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            n += 1
    return n


def rank_candidates(candidates: Iterable[Candidate]) -> list[Candidate]:
    """Best first: by score, then by hull distance, then by id so the order is deterministic."""
    def key(c: Candidate) -> tuple[float, float, str]:
        score = (c.confidence or {}).get("score") or 0.0
        e_hull = (c.stability or {}).get("e_above_hull")
        return (-float(score), float(e_hull) if e_hull is not None else 9.0, c.cid)
    return sorted(candidates, key=key)


def split_by_verdict(candidates: Iterable[Candidate], ehull_keep: float) -> dict[str, list[Candidate]]:
    """Group evaluated, non-control candidates that are within the hull-distance limit by novelty verdict."""
    groups: dict[str, list[Candidate]] = {"unknown": [], "computed": [], "literature": [], "experimental": [],
                                          "inconclusive": []}
    for c in candidates:
        if c.status == "rejected" or c.meta.get("control") or not (c.stability or {}).get("ok"):
            continue
        if c.stability["e_above_hull"] > ehull_keep or not c.novelty:
            continue
        groups.setdefault(c.novelty.get("verdict", "inconclusive"), []).append(c)
    out = {k: rank_candidates(v) for k, v in groups.items()}
    # unknown: tier A (no close relative known) before tier B, each ranked by score
    out["unknown"] = sorted(out["unknown"], key=lambda c: novelty_tier(c)[0])   # stable sort keeps the ranking
    return out


# Names of the CIF files write_outputs makes: a rank of three or more digits, then formula and candidate id.
_OWN_CIF = re.compile(r"^\d{3,}_.+\.cif$")


def remove_stale_cifs(cif_dir: Path, keep: set[str]) -> int:
    """Delete CIFs an earlier write of this run made that the current table no longer lists.

    Ranks change when a run is rewritten (a literature recheck moves candidates between verdicts and tiers),
    so the old rank-prefixed files would otherwise stay beside the new ones, including structures of
    candidates that are no longer unknown. Only files named the way write_outputs names them are touched.
    """
    removed = 0
    for path in Path(cif_dir).glob("*.cif"):
        if path.name not in keep and _OWN_CIF.match(path.name) and path.is_file():
            path.unlink()
            removed += 1
    return removed


def write_outputs(run_dir: Path, candidates: Sequence[Candidate], summary: dict[str, Any]) -> dict[str, Any]:
    """Write every output file of a run and return a small index of what was written."""
    run_dir = Path(run_dir)
    cif_dir = run_dir / "cifs"
    cif_dir.mkdir(parents=True, exist_ok=True)
    ehull_keep = float(summary["config"]["ehull_keep"])
    coverage = summary.get("coverage_statement", "")
    groups = split_by_verdict(candidates, ehull_keep)

    with (run_dir / "candidates.jsonl").open("w", encoding="utf-8") as fh:
        for c in candidates:
            fh.write(json.dumps(c.to_dict(), sort_keys=True) + "\n")

    headline_rows = []
    written: set[str] = set()
    for rank, c in enumerate(groups["unknown"], start=1):
        cif_name = f"{rank:03d}_{safe_name(c.formula)}_{safe_name(c.cid)}.cif"
        header = [
            "PROPOSED HYPOTHETICAL COMPOUND, UNVERIFIED. Not confirmed by DFT or experiment.",
            f"formula {c.formula}; candidate {c.cid}; generator arm {c.arm}; parent {c.template_id} ({c.template_formula})",
            f"predicted energy above hull {c.stability['e_above_hull']:.4f} eV/atom against {c.stability.get('hull', 'MP hull')}",
            f"model {(c.relax or {}).get('model')}; p_stable {(c.confidence or {}).get('p_stable')}; score {(c.confidence or {}).get('score')}",
            coverage,
            "The site column 'confidence' (0-100) rates how typical each site's shortest contacts are of known crystals.",
        ]
        try:
            write_cif(c, cif_dir / cif_name, header)
        except Exception as exc:  # one unwritable structure must not lose the whole table
            log.warning("could not write CIF for %s: %s", c.cid, exc)
            cif_name = ""
        headline_rows.append(candidate_row(c, rank, f"cifs/{cif_name}" if cif_name else ""))
        if cif_name:
            written.add(cif_name)
    _write_csv(run_dir / "unknown_candidates.csv", headline_rows, HEADLINE_COLUMNS)
    removed = remove_stale_cifs(cif_dir, written)
    if removed:
        log.info("removed %d CIF files left by an earlier write of this run", removed)

    elsewhere = [candidate_row(c, i) for i, c in enumerate(groups["computed"], start=1)]
    for row, c in zip(elsewhere, groups["computed"]):
        alex = ((c.novelty or {}).get("sources") or {}).get("alexandria", {})
        row["alexandria_min_hull_distance"] = (alex.get("extra") or {}).get("min_hull_distance", "")
        row["alexandria_ids"] = ",".join((alex.get("ids") or [])[:5])
    _write_csv(run_dir / "predicted_elsewhere.csv", elsewhere,
               HEADLINE_COLUMNS[:-1] + ["alexandria_min_hull_distance", "alexandria_ids"])

    known = [candidate_row(c, i) for i, c in
             enumerate(groups["experimental"] + groups["literature"] + groups["inconclusive"], start=1)]
    _write_csv(run_dir / "known_or_inconclusive.csv", known, HEADLINE_COLUMNS[:-1])

    control_rows = []
    for c in candidates:
        ctl = c.meta.get("control_result")
        if not ctl:
            continue
        control_rows.append({"cid": c.cid, "formula": c.formula, "arm": c.arm, "parent_id": c.template_id or "",
                             "nsites": c.nsites, **ctl})
    control_cols = ["cid", "formula", "arm", "parent_id", "nsites", "predicted_e_above_hull", "mp_e_above_hull",
                    "error", "mp_best_id", "matches_mp_polymorph", "relax_flags"]
    _write_csv(run_dir / "controls.csv", control_rows, control_cols)

    (run_dir / "run.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    (run_dir / "REPORT.md").write_text(render_report(summary, groups, headline_rows, elsewhere), encoding="utf-8")
    return {"unknown": len(headline_rows), "predicted_elsewhere": len(elsewhere), "known_or_inconclusive": len(known),
            "controls": len(control_rows)}


# ----------------------------------------------------------------------------------------------- markdown
def _md_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join("" if v is None else str(v) for v in r) + " |")
    return "\n".join(out)


def _fmt(x: Any, digits: int = 3) -> str:
    if x is None or x == "":
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{digits}f}"
    return str(x)


def _metrics_rows(name: str, metrics: dict[str, Any] | None) -> list[list[Any]]:
    rows = []
    for m in (metrics or {}).get("by_threshold", []):
        rows.append([name, f"{m['threshold']:.2f}", m["n"], m["predicted_positive"], m["true_positive"],
                     _fmt(m.get("precision"), 2), _fmt(m.get("recall"), 2)])
    return rows


def coupling_section(summary: dict[str, Any], headline_rows: Sequence[dict[str, Any]], add) -> None:
    """Estimated phonon-mediated superconductivity of the unknown candidates expected to be metals."""
    coupling = summary.get("coupling") or {}
    add("## Estimated electron-phonon coupling (unknown candidates expected to be metals)")
    add("")
    if not coupling.get("estimated"):
        add(coupling.get("note") or "Not estimated in this run.")
        add("")
        return
    test, ref = coupling.get("test") or {}, coupling.get("reference_network_same_split") or {}
    gate = coupling.get("gate_test") or {}
    add("A surrogate of density-functional perturbation theory: what a DFPT electron-phonon calculation "
        "(Alexandria's PBEsol release) would probably give, not a calculation and not a measurement. Tc is the "
        "full Allen-Dynes equation at mu* = 0.10; the range is an 80 % interval calibrated on held-out "
        "calculations. It applies only to metals: insulators have no phonon-mediated superconductivity "
        "unless doped, so they are left out of this table.")
    add("")
    if test:
        add(f"On {test.get('rows', 'n/a')} held-out calculations (whole element systems unseen in training): "
            f"Tc mean absolute error {_fmt(test.get('tc_mae_k'), 2)} K (always guessing the training median: "
            f"{_fmt(test.get('tc_mae_k_fit_median_baseline'), 2)} K), rank correlation "
            f"{_fmt(test.get('tc_spearman'), 2)}, AUC for Tc of 10 K or more {_fmt(test.get('auc_tc_at_least_10k'), 2)}, "
            f"interval coverage {_fmt(test.get('tc_interval_coverage'), 2)}. RT-SuperConductor's GPU network on "
            f"the same split: {_fmt(ref.get('tc_mae_k'), 2)} K, {_fmt(ref.get('tc_spearman'), 2)}, "
            f"{_fmt(ref.get('auc_tc_at_least_10k'), 2)}. The metal gate classifies the Materials Project's GGA "
            f"metal flag with AUC {_fmt(gate.get('auc'), 2)} on held-out element systems; GGA itself calls some "
            f"magnetic or strongly correlated salts metals that are insulators in reality. Both scores are on "
            f"small calculated cells; these candidates are larger and new, so expect worse. Magnetism is not "
            f"modelled: the magnetic_elements caveat marks compounds where it may suppress superconductivity.")
        add("")
    metals = sorted((r for r in headline_rows if r.get("p_metal") not in ("", None) and float(r["p_metal"]) >= 0.5),
                    key=lambda r: -float(r["eph_tc_k"] or 0))
    add(f"{len(metals)} of {len(headline_rows)} unknown candidates are expected to be metals.")
    add("")
    if metals:
        add(_md_table(["formula", "tier", "p(metal)", "lambda", "omega_log K", "Tc K (mu* 0.10)", "80 % range K",
                       "sites", "E above hull", "phonons", "caveats"],
                      [[r["formula"], r["tier"], r["p_metal"], r["eph_lambda"], r["eph_omega_log_k"], r["eph_tc_k"],
                        r["eph_tc_80pct_k"], r["nsites"], r["e_above_hull_ev_per_atom"], r["phonons"] or "not run",
                        r["eph_flags"].replace("eph_", "") or "none"] for r in metals[:40]]))
        add("")


PARENT_SET_TEXT = {
    "all": "every experimentally observed Materials Project structure that passes the parent filters",
    "metal": "only the parents the Materials Project's GGA/GGA+U calculation calls metallic",
    "intermetallic": "only metallic parents without H, N, O, S, Se, Te or a halogen (intermetallics, "
                     "borides, carbides, silicides and metal pnictides)",
}


def _parent_text(summary: dict[str, Any]) -> str:
    """One paragraph on where the parents came from, the arm weights, and how phonon targets were picked."""
    cfg = summary.get("config") or {}
    pool = summary.get("parent_pool") or {}
    parents = cfg.get("parents", "all")
    size = ""
    if pool.get("parents"):
        size = f" ({pool['parents']:,} parents in {pool.get('structure_types', 0):,} structure types)"
    arms = ", ".join(f"{a} {w:g}" for a, w in sorted((cfg.get("arms") or {}).items(), key=lambda kv: -kv[1]) if w > 0)
    text = f"Parent set: {parents}, {PARENT_SET_TEXT.get(parents, parents)}{size}. Generator weights: {arms}."
    if parents != "all":
        text += (" A metallic parent does not guarantee a metallic candidate: a substitution can open a gap, "
                 "so the coupling section counts the candidates the metal gate expects to be metals.")
    if int(cfg.get("phonons_top") or 0) > 0:
        if cfg.get("phonons_by", "hull") == "tc":
            text += (f" Phonon checks: up to {cfg['phonons_top']} unknown candidates, highest estimated Tc first "
                     "among expected metals (those with a magnetic element last), then the closest to the hull.")
        else:
            text += f" Phonon checks: the {cfg['phonons_top']} unknown candidates closest to the hull."
    return text


def render_report(summary: dict[str, Any], groups: dict[str, list[Candidate]],
                  headline_rows: Sequence[dict[str, Any]], elsewhere: Sequence[dict[str, Any]]) -> str:
    cfg = summary["config"]
    funnel = summary.get("funnel", {})
    val = summary.get("validation", {})
    db = summary.get("databases", {}).get("materials_project", {})
    lines: list[str] = []
    add = lines.append

    add(f"# umgen run report (seed {cfg['seed']})")
    add("")
    add("**Every entry below is a proposed hypothetical compound, unverified.** Nothing here has been confirmed "
        "by a DFT calculation or by experiment. The energies come from a machine-learned potential, and "
        "\"not found\" means not found in the sources listed under Coverage.")
    add("")
    add("## Result")
    add("")
    totals = funnel.get("totals", {})
    add(f"- Candidates drawn: {totals.get('generated', 'n/a')} (after removing duplicates)")
    add(f"- Passed the geometry gates: {totals.get('plausible', 'n/a')}")
    add(f"- Composition already in the Materials Project: {totals.get('known_in_mp', 'n/a')} "
        f"(of which {totals.get('controls', 'n/a')} were relaxed anyway as known-answer controls)")
    add(f"- Relaxed without a hard failure: {totals.get('relaxed', 'n/a')}")
    add(f"- New to the Materials Project and predicted within {cfg['ehull_keep']:.2f} eV/atom of its hull: "
        f"{totals.get('within_keep', 'n/a')}")
    add(f"- Of those, by novelty verdict: unknown {len(groups['unknown'])}, already computed elsewhere "
        f"{len(groups['computed'])}, in the literature {len(groups['literature'])}, experimentally known "
        f"{len(groups['experimental'])}, inconclusive {len(groups['inconclusive'])}")
    add("")
    add(_parent_text(summary))
    add("")
    add(f"Materials Project database version {db.get('db_version', 'n/a')}; hull type "
        f"{summary.get('hull', 'MP GGA_GGA+U')}; potential {summary.get('model', {}).get('name', cfg['model'])}; "
        f"run finished {summary.get('finished_utc', 'n/a')} UTC.")
    add("")

    add("## Funnel by generator arm")
    add("")
    arm_rows = []
    for arm, s in sorted((funnel.get("by_arm") or {}).items()):
        arm_rows.append([arm, s.get("attempts", 0), s.get("generated", 0), s.get("plausible", 0),
                         s.get("known_in_mp", 0), s.get("relaxed", 0), s.get("within_keep", 0), s.get("unknown", 0)])
    add(_md_table(["arm", "attempts", "generated", "plausible", "already in MP", "relaxed", "within limit",
                   "unknown"], arm_rows))
    add("")

    add("## How far to trust the numbers")
    add("")
    cal = val.get("calibration") or {}
    add(f"`p_stable` calibration: **{cal.get('kind', 'prior')}**. {cal.get('note', '')}")
    add("")
    metric_rows = _metrics_rows("controls (compositions in the Materials Project)", val.get("controls")) + \
        _metrics_rows("Alexandria (compositions absent from MP, DFT hull distance from Alexandria)", val.get("alexandria"))
    if metric_rows:
        add(_md_table(["known-answer set", "threshold eV/atom", "cases", "predicted within", "truly within",
                       "precision", "recall"], metric_rows))
        add("")
    ctl = val.get("controls") or {}
    if ctl.get("n_matched"):
        add(f"For the {ctl['n_matched']} controls whose relaxed structure matches a Materials Project polymorph, "
            f"the mean absolute error of the predicted hull distance is {_fmt(ctl.get('mae_matched'))} eV/atom "
            f"(mean signed error {_fmt(ctl.get('mse_matched'))}).")
        add("")
    add("Both known-answer sets are easier than the real task. Compositions that someone already chose to "
        "compute are more likely to be stable than a fresh random draw (selection bias), and the potential "
        "was trained on data resembling these databases. Read the precision values as upper bounds.")
    add("")
    rel = val.get("reliability") or []
    if rel:
        add(_md_table(["predicted p_stable", "cases", "mean predicted", "observed fraction stable"],
                      [[f"{r['p_low']:.1f}-{r['p_high']:.1f}", r["n"], _fmt(r["mean_predicted"], 2),
                        _fmt(r["observed_fraction"], 2)] for r in rel]))
        add("")

    def unknown_table(rows: Sequence[dict[str, Any]], with_reason: bool) -> None:
        top = list(rows)[:50]
        headers = ["#", "formula", "score", "p_stable", "E above hull", "sites", "space group", "arm", "parent", "flags"]
        if with_reason:
            headers.append("close relative")
        add(_md_table(headers,
                      [[r["rank"], r["formula"], r["score"], r["p_stable"], r["e_above_hull_ev_per_atom"], r["nsites"],
                        r["spacegroup"], r["arm"], f"{r['parent_formula']} ({r['parent_id']})" if r["parent_id"] else "",
                        ";".join(x for x in (r["flags"], r["novelty_flags"]) if x) or "none"]
                       + ([r["tier_reason"]] if with_reason else []) for r in top]))
        if len(rows) > len(top):
            add("")
            add(f"Showing {len(top)} of {len(rows)}; the full list is in `unknown_candidates.csv`.")
        add("")

    tier_a = [r for r in headline_rows if r["tier"] == "A"]
    tier_b = [r for r in headline_rows if r["tier"] != "A"]
    add("## Unknown candidates, no close relative found (tier A)")
    add("")
    add("Not found in any source checked, predicted within the hull-distance limit, and no lanthanide twin, "
        "near composition or similar-ion parent was flagged. Ranked by score.")
    add("")
    unknown_table(tier_a, with_reason=False)
    add("## Unknown candidates with a known close relative (tier B)")
    add("")
    add("The composition was not found, but a close relative was. These are the most likely to be known under "
        "another name, or to be ordered models of a known disordered compound.")
    add("")
    unknown_table(tier_b, with_reason=True)

    coupling_section(summary, headline_rows, add)

    add("## Already predicted elsewhere")
    add("")
    add("These compositions are absent from the Materials Project but present in Alexandria, a database of "
        "DFT calculations of mostly hypothetical compounds. They are not new predictions. Alexandria's own "
        "DFT hull distance is shown next to this run's estimate; this is the comparison the calibration uses.")
    add("")
    add(_md_table(["formula", "E above hull (this run)", "Alexandria hull distance", "sites", "arm", "parent"],
                  [[r["formula"], r["e_above_hull_ev_per_atom"], _fmt(r.get("alexandria_min_hull_distance")),
                    r["nsites"], r["arm"], r["parent_formula"]] for r in list(elsewhere)[:40]]))
    if len(elsewhere) > 40:
        add("")
        add(f"Showing 40 of {len(elsewhere)}; the full list is in `predicted_elsewhere.csv`.")
    add("")

    add("## Coverage")
    add("")
    add(summary.get("coverage_statement", ""))
    add("")
    add("## What was not checked")
    add("")
    for item in summary.get("not_checked", []):
        add(f"- {item}")
    add("")
    add("## Files")
    add("")
    add("- `unknown_candidates.csv`: the ranked list above, complete, with decomposition products and per-source results")
    add("- `predicted_elsewhere.csv`: candidates already in Alexandria")
    add("- `known_or_inconclusive.csv`: candidates found in experimental or literature sources, or whose check failed")
    add("- `controls.csv`: known-answer controls with the Materials Project value next to the prediction")
    add("- `candidates.jsonl`: every candidate drawn, including rejected ones with the reason")
    add("- `cifs/`: one structure file per unknown candidate")
    add("- `run.json`: configuration, database versions, funnel counts, validation metrics and the coupling model's scores")
    add("")
    add(f"Reproduce with: `{summary.get('command', 'umgen run')}`")
    add("")
    return "\n".join(lines)
