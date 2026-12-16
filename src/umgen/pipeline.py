"""The funnel: generate, gate, relax, place on the hull, check novelty, score, report.

Design notes that are not obvious from the code:

* Novelty is decided at the level of the composition (reduced formula). A candidate whose composition
  has any Materials Project entry is not reported as new, whatever its structure.
* A share of those already-known candidates is relaxed anyway. They are *controls*: the Materials
  Project holds a DFT answer for them, so they measure how well the pipeline would have done had the
  compound been unknown. For a fair comparison the hull is rebuilt without the control's own
  composition, both for the prediction and for the Materials Project value.
* Candidates absent from the Materials Project but present in Alexandria carry an independent DFT hull
  distance. They are reported as "already predicted elsewhere" and form the second known-answer set,
  the one closest to the real task, which the probability calibration prefers.
* Relaxation is the expensive step, so everything cheap happens before it and a checkpoint is written
  right after it.
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.core import Composition, Structure

from . import __version__
from . import confidence as cf
from . import progress as prog
from . import report
from .config import RunConfig
from .types import Candidate

log = logging.getLogger(__name__)

# Relaxation flags that mean the result cannot be used at all (defined next to the relaxation code).
# Every other flag only lowers the score.
from .relax import HARD_FLAG_PREFIXES as HARD_RELAX_FLAGS  # noqa: E402
ARM_STAT_KEYS = ("attempts", "generated", "plausible", "known_in_mp", "known_offline", "controls", "relaxed",
                 "within_keep", "unknown")
SEED_SENSITIVE_EV = 0.010      # eV/atom difference between two relaxations that triggers the flag
ADOPT_LOWER_EV = 0.002         # a second relaxation this much lower replaces the first
RECYCLE_MAX_EHULL = 0.05       # survivors at or below this become parents in the next round

NOT_CHECKED = [
    "No DFT calculation was run. All energies come from a machine-learned potential trained on DFT data.",
    "Dynamic stability (phonons) is only checked for candidates listed with a phonon result.",
    "Compositional disorder: an ordered model here may correspond in reality to a disordered solid "
    "solution or alloy that is already known. This was the main failure of published discovery claims.",
    "Synthesizability: no reaction pathway, precursor or kinetic consideration.",
    "Temperature and pressure: all energies are for zero temperature and zero pressure.",
    "Magnetic order: the potential is given no magnetic configuration; errors are larger for "
    "transition-metal oxides and fluorides.",
    "Databases that could not be reached: ICSD, Pauling File, OQMD, AFLOW, JARVIS, GNoME, NOMAD, patents.",
]


def _utcnow() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def phonon_targets(unknown: Iterable[Candidate], top: int, by: str = "hull") -> list[Candidate]:
    """The unknown candidates that get the dynamic-stability check, at most ``top`` of them.

    ``by="hull"`` takes the ones closest to the hull. ``by="tc"`` first takes the candidates the coupling
    estimate expects to be metals, highest estimated Tc first, with those containing a magnetic element
    (whose estimate is least trustworthy) after all others; it fills any remaining places in hull order.
    Without coupling estimates ``"tc"`` is the same as ``"hull"``.
    """
    if by not in ("hull", "tc"):
        raise ValueError(f"phonons_by must be 'hull' or 'tc', not {by!r}")
    unknown = list(unknown)
    by_hull = sorted(unknown, key=lambda c: (c.stability["e_above_hull"], c.cid))
    if top <= 0:
        return []
    if by == "hull":
        return by_hull[:top]

    def magnetic(c: Candidate) -> bool:
        return any(str(f).startswith("eph_magnetic_elements") for f in (c.eph or {}).get("flags") or [])

    metals = [c for c in unknown if (c.eph or {}).get("applicable")]
    picked = sorted(metals, key=lambda c: (magnetic(c), -float(c.eph.get("tc_k") or 0.0),
                                           c.stability["e_above_hull"], c.cid))[:top]
    chosen = {c.cid for c in picked}
    return picked + [c for c in by_hull if c.cid not in chosen][: top - len(picked)]


def relax_hard_failure(relax: dict[str, Any] | None) -> str | None:
    """Return the first flag that makes a relaxation unusable, or None when the result can be used."""
    if not relax:
        return "no_relax_result"
    for flag in relax.get("flags") or []:
        if flag.startswith(HARD_RELAX_FLAGS):
            return flag
    if relax.get("energy_total") is None:
        return "no_energy"
    return None


class Pipeline:
    """One run of the generator. Construct, then call :meth:`run`."""

    def __init__(self, config: RunConfig, progress: Callable[[str], None] | None = None) -> None:
        self.config = config
        self._progress = progress or (lambda msg: log.info(msg))
        self.stats: dict[str, dict[str, int]] = defaultdict(lambda: {k: 0 for k in ARM_STAT_KEYS})
        self.timing: dict[str, float] = {}
        self.index = None
        self.client = None
        self.pool = None
        self.pair_library = None
        self.generators: dict[str, Any] = {}
        self.checker = None
        self.alex_checker = None
        self._counter = 0

    # ------------------------------------------------------------------------------------------- set-up
    def say(self, message: str) -> None:
        self._progress(message)

    def setup(self) -> None:
        """Load the local Materials Project index and build the generators and the novelty checker."""
        from .generate.denovo import DeNovoGenerator
        from .generate.element import ElementSubstitutionGenerator
        from .generate.ionic import IonicSubstitutionGenerator
        from .generate.orbit import OrbitSubstitutionGenerator
        from .generate.templates import TemplatePool
        from .mp.client import MPClient
        from .mp.index import MPIndex
        from .novelty.cascade import NoveltyChecker
        from .pairdist import load_or_build_library

        cfg = self.config
        t0 = time.perf_counter()
        self.index = MPIndex.load(cfg.cache_dir)
        self.client = MPClient()
        self.pool = TemplatePool(
            self.index, self.client, cfg.cache_dir, max_sites=cfg.max_sites, max_ehull=cfg.template_max_ehull,
            experimental_only=cfg.template_experimental_only, exclude_elements=cfg.exclude_elements,
            max_elements=cfg.max_elements, parents=cfg.parents,
        )
        self.pair_library = load_or_build_library(cfg.cache_dir, self.pool)
        common = dict(exclude_elements=cfg.exclude_elements, max_sites=cfg.max_sites, max_elements=cfg.max_elements)
        available = {
            "ionic": IonicSubstitutionGenerator(self.pool, temperature=cfg.temperature, **common),
            "orbit": OrbitSubstitutionGenerator(self.pool, temperature=cfg.temperature, **common),
            # With metallic parents only, the element arm takes the ones that have a charge model as well.
            "element": ElementSubstitutionGenerator(self.pool, charge_model_parents=cfg.parents != "all", **common),
            "denovo": DeNovoGenerator(**common),
        }
        self.generators = {}
        for arm, weight in cfg.arms.items():
            if weight <= 0:
                continue
            if arm not in available:
                raise ValueError(f"unknown generator arm {arm!r}; choose from {sorted(available)}")
            gen = available[arm]
            if getattr(gen, "available", True):
                self.generators[arm] = gen
            else:
                self.say(f"arm '{arm}' is unavailable (optional dependency missing) and is skipped")
        if not self.generators:
            raise RuntimeError("no generator arm is available")
        if cfg.parents != "all" and "denovo" in self.generators:
            self.say("note: the de novo arm draws no parents, so its candidates are not limited to the "
                     f"{cfg.parents} parent set")
        self.checker = NoveltyChecker(self.index, cfg.cache_dir, sources=cfg.novelty_sources,
                                      composition_tolerance=cfg.composition_tolerance)
        self.timing["setup"] = time.perf_counter() - t0
        self.say(f"Materials Project index {self.index.db_version}: {self.index.n_summary} materials, "
                 f"{len(self.pool.rows)} usable parent structures ({cfg.parents} parents, "
                 f"{self.pool.n_prototypes} structure types); arms: {sorted(self.generators)}")

    # --------------------------------------------------------------------------------------- generation
    def generate(self, rng: np.random.Generator, n: int, round_no: int, known: dict[str, list[Structure]]) -> list[Candidate]:
        """Draw ``n`` distinct candidates. ``known`` holds structures already drawn, per formula."""
        from .chem import same_structure

        cfg = self.config
        arms = sorted(self.generators)
        weights = np.array([cfg.arms[a] for a in arms], dtype=float)
        weights /= weights.sum()
        excluded = set(cfg.exclude_elements)
        out: list[Candidate] = []
        attempts, cap = 0, max(200, n * 40)
        while len(out) < n and attempts < cap:
            attempts += 1
            arm = arms[int(rng.choice(len(arms), p=weights))]
            self.stats[arm]["attempts"] += 1
            try:
                cand = self.generators[arm].sample(rng)
            except Exception as exc:  # generators promise not to raise; a bug in one must not end the run
                log.warning("generator %s raised %s: %s", arm, type(exc).__name__, exc)
                continue
            if cand is None:
                continue
            els = cand.elements
            if cand.nsites > cfg.max_sites or not (2 <= len(els) <= cfg.max_elements):
                continue
            if excluded.intersection(els) or not all(self.index.has_reference(e) for e in els):
                continue
            same = known.setdefault(cand.formula, [])
            if any(same_structure(cand.structure, s) for s in same):
                continue
            same.append(cand.structure)
            self._counter += 1
            cand.cid = f"s{cfg.seed}-r{round_no}-{arm}-{self._counter:05d}"
            cand.meta["round"] = round_no
            self.stats[arm]["generated"] += 1
            out.append(cand)
            prog.emit("generate", len(out), n, round=round_no)
        if len(out) < n:
            self.say(f"only {len(out)} of {n} requested candidates could be drawn in {attempts} attempts")
        return out

    # ------------------------------------------------------------------------------------ cheap screens
    def screen(self, candidates: list[Candidate], rng: np.random.Generator) -> list[Candidate]:
        """Geometry gates, then the offline novelty pre-screen. Returns the candidates to relax."""
        from . import plausibility

        cfg = self.config
        to_relax: list[Candidate] = []
        n_controls = sum(a["controls"] for a in self.stats.values())
        for cand in candidates:
            cand.plausibility = plausibility.check(cand.structure, oxidation_states=cand.oxidation_states,
                                                   pair_library=self.pair_library)
            if not cand.plausibility.get("passed"):
                cand.reject("implausible:" + ",".join(cand.plausibility.get("reasons") or ["unspecified"]))
                continue
            self.stats[cand.arm]["plausible"] += 1
            pre = self.checker.prescreen(cand.formula)
            cand.meta["prescreen"] = pre
            offline_hits = sorted(k for k, v in (pre.get("offline_hits") or {}).items() if v)
            take_control = rng.random() < cfg.controls_fraction   # drawn for every candidate: keeps the stream aligned
            if pre.get("in_mp"):
                self.stats[cand.arm]["known_in_mp"] += 1
                if take_control and n_controls < cfg.max_controls:
                    cand.meta["control"] = "materials_project"
                    self.stats[cand.arm]["controls"] += 1
                    n_controls += 1
                    to_relax.append(cand)
                else:
                    cand.reject("composition_in_materials_project")
            elif offline_hits:
                self.stats[cand.arm]["known_offline"] += 1
                if take_control and n_controls < cfg.max_controls:
                    cand.meta["control"] = "experimental_list"
                    cand.meta["control_sources"] = offline_hits
                    self.stats[cand.arm]["controls"] += 1
                    n_controls += 1
                    to_relax.append(cand)
                else:
                    cand.reject("known_offline:" + ",".join(offline_hits))
            else:
                to_relax.append(cand)
        return to_relax

    # --------------------------------------------------------------------------------------- relaxation
    def relax(self, candidates: list[Candidate], seed_stream: int, rattle_scale: float = 1.0,
              stage: str = "relax") -> dict[str, tuple[dict, Structure | None]]:
        """Relax candidates in worker processes. Returns ``{cid: (relax dict, relaxed structure)}``.

        ``stage`` names the step in the progress lines: ``relax`` for the first relaxation, ``consistency``
        for the second one of the shortlist.
        """
        from .relax import RelaxPool

        cfg = self.config
        if not candidates:
            return {}
        seeds = np.random.SeedSequence([cfg.seed, seed_stream]).generate_state(len(candidates))
        jobs = [(c.cid, (c.initial_structure or c.structure).as_dict(), int(s)) for c, s in zip(candidates, seeds)]
        results: dict[str, tuple[dict, Structure | None]] = {}
        t0 = time.perf_counter()
        prog.emit(stage, 0, len(jobs), note="loading the potential")
        with RelaxPool(cfg.model, cfg.cache_dir, workers=cfg.workers, fmax=cfg.fmax, max_steps=cfg.max_steps,
                       rattle=cfg.rattle * rattle_scale, timeout=cfg.relax_timeout) as pool:
            for done, (key, relax, sdict) in enumerate(pool.map(jobs), start=1):
                results[key] = (relax, Structure.from_dict(sdict) if sdict else None)
                prog.emit(stage, done, len(jobs))
                if done % 25 == 0 or done == len(jobs):
                    rate = (time.perf_counter() - t0) / done
                    self.say(f"relaxed {done}/{len(jobs)} ({rate:.1f} s each, {rate * (len(jobs) - done) / 60:.1f} min left)")
        return results

    def apply_relaxation(self, cand: Candidate, relax: dict, structure: Structure | None) -> bool:
        """Store a relaxation on the candidate. Returns False (and rejects) when it is unusable."""
        cand.relax = relax
        failure = relax_hard_failure(relax)
        if failure or structure is None:
            cand.reject("relaxation_failed:" + (failure or "no_structure"))
            return False
        if cand.initial_structure is None:
            cand.initial_structure = cand.structure
        cand.structure = structure
        cand.status = "relaxed"
        for flag in relax.get("flags") or []:
            cand.add_flag(flag)
        return True

    # ---------------------------------------------------------------------------------------- stability
    def evaluate(self, cand: Candidate) -> bool:
        """Energy above the Materials Project hull. Returns False (and rejects) on failure."""
        from .energy import evaluate_stability

        relax = cand.relax or {}
        try:
            cand.stability = evaluate_stability(cand.structure, relax["energy_total"], relax["energy_kind"], self.index)
        except Exception as exc:
            cand.stability = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "flags": []}
        if not cand.stability.get("ok"):
            cand.reject("stability_failed:" + str(cand.stability.get("error")))
            return False
        cand.status = "evaluated"
        for flag in cand.stability.get("flags") or []:
            cand.add_flag(flag)
        return True

    def control_result(self, cand: Candidate, mp_structures: dict[str, Structure]) -> None:
        """Known-answer comparison for a control whose composition is in the Materials Project.

        Both hull distances are measured against a hull from which every entry of the control's own
        composition was removed, so that the number means "how far from the competing phases", the same
        quantity a new compound gets.
        """
        from .chem import same_structure

        formula = cand.formula
        rows = self.index.formula_thermo(formula)
        if not rows:
            cand.meta["control_result"] = None   # known to MP only outside the GGA/GGA+U data: no comparable truth
            return
        full = self.index.phase_diagram(cand.elements)
        others = [e for e in full.all_entries if e.composition.reduced_formula != formula]
        try:
            hull = PhaseDiagram(others)
        except Exception as exc:
            log.warning("control hull for %s failed: %s", formula, exc)
            cand.meta["control_result"] = None
            return
        comp = cand.structure.composition
        predicted = hull.get_e_above_hull(
            PDEntry(comp, cand.stability["energy_per_atom_corrected"] * comp.num_atoms), allow_negative=True)
        best = min(rows, key=lambda r: r["energy_per_atom"])
        best_comp = Composition(best["composition"])
        truth = hull.get_e_above_hull(
            PDEntry(best_comp, best["energy_per_atom"] * best_comp.num_atoms), allow_negative=True)
        matched = []
        for row in rows:
            s = mp_structures.get(row["material_id"])
            if s is not None:
                try:
                    if same_structure(cand.structure, s):
                        matched.append(row["material_id"])
                except Exception:
                    continue
        cand.meta["control_result"] = {
            "predicted_e_above_hull": round(float(predicted), 5),
            "mp_e_above_hull": round(float(truth), 5),
            "error": round(float(predicted - truth), 5),
            "mp_best_id": best["material_id"],
            "matches_mp_polymorph": bool(matched),
            "matched_ids": matched,
            "relax_flags": ";".join((cand.relax or {}).get("flags") or []),
        }

    def evaluate_controls(self, controls: list[Candidate]) -> None:
        ids: list[str] = []
        for c in controls:
            if c.meta.get("control") == "materials_project":
                ids.extend(r["material_id"] for r in self.index.formula_thermo(c.formula))
        structures: dict[str, Structure] = {}
        if ids:
            from .chem import clean
            try:
                raw = self.client.structures(sorted(set(ids)))
                structures = {k: clean(Structure.from_dict(v)) for k, v in raw.items()}
            except Exception as exc:  # the comparison still works without the polymorph match
                log.warning("could not fetch Materials Project structures for controls: %s", exc)
        for c in controls:
            if c.meta.get("control") == "materials_project":
                self.control_result(c, structures)

    def keep_best_polymorphs(self, candidates: Iterable[Candidate]) -> None:
        """Among non-control candidates of equal composition keep the lowest-energy one."""
        best: dict[str, Candidate] = {}
        for c in candidates:
            if c.status == "rejected" or c.meta.get("control") or not (c.stability or {}).get("ok"):
                continue
            cur = best.get(c.formula)
            if cur is None:
                best[c.formula] = c
            elif c.stability["energy_per_atom_corrected"] < cur.stability["energy_per_atom_corrected"]:
                cur.reject(f"higher_energy_structure_of_same_composition:{c.cid}")
                best[c.formula] = c
            else:
                c.reject(f"higher_energy_structure_of_same_composition:{cur.cid}")

    # --------------------------------------------------------------------------------- shortlist stages
    def consistency(self, shortlist: list[Candidate]) -> None:
        """Relax the shortlist again from a different, larger random displacement and compare."""
        from .chem import same_structure

        results = self.relax(shortlist, seed_stream=7, rattle_scale=2.0, stage="consistency")
        for cand in shortlist:
            relax2, struct2 = results.get(cand.cid, ({}, None))
            if relax_hard_failure(relax2) or struct2 is None:
                cand.relax["consistency"] = {"ok": False}
                cand.add_flag("relaxation_seed_sensitive")
                continue
            delta = float(relax2["energy_per_atom"] - cand.relax["energy_per_atom"])
            try:
                same = bool(same_structure(cand.structure, struct2))
            except Exception:
                same = False
            record = {"ok": True, "delta_e_per_atom": round(delta, 5), "same_structure": same}
            if abs(delta) > SEED_SENSITIVE_EV or not same:
                cand.add_flag("relaxation_seed_sensitive")
            if delta < -ADOPT_LOWER_EV:
                first = {k: v for k, v in cand.relax.items() if k != "consistency"}
                cand.relax = dict(relax2)
                cand.structure = struct2
                record["adopted_second_relaxation"] = True
                record["first_energy_per_atom"] = first.get("energy_per_atom")
                self.evaluate(cand)
            cand.relax["consistency"] = record

    def check_novelty(self, evaluated: list[Candidate], shortlist: list[Candidate]) -> None:
        """Alexandria for every evaluated candidate (it supplies known answers), the full cascade for the shortlist."""
        from .novelty.cascade import NoveltyChecker

        cfg = self.config
        if "alexandria" in cfg.novelty_sources:
            self.alex_checker = alex_only = NoveltyChecker(self.index, cfg.cache_dir, sources=("alexandria",),
                                       composition_tolerance=cfg.composition_tolerance)
            in_shortlist = {c.cid for c in shortlist}
            others = [c for c in evaluated if c.cid not in in_shortlist]
            prog.emit("alexandria", 0, len(others))
            for i, cand in enumerate(others, start=1):
                try:
                    cand.novelty = alex_only.check(cand.formula, cand.structure, use_openalex=False)
                except Exception as exc:
                    log.warning("Alexandria check failed for %s: %s", cand.formula, exc)
                prog.emit("alexandria", i, len(others))
                if i % 50 == 0:
                    self.say(f"Alexandria lookups {i}/{len(others)}")
        prog.emit("novelty", 0, len(shortlist))
        for i, cand in enumerate(shortlist, start=1):
            prog.emit("novelty", i - 1, len(shortlist), note=cand.formula)
            try:
                cand.novelty = self.checker.check(cand.formula, cand.structure, use_openalex=False)
            except Exception as exc:
                log.warning("novelty cascade failed for %s: %s", cand.formula, exc)
                cand.novelty = {"verdict": "inconclusive", "in_mp": False, "sources": {}, "analogs": [],
                                "flags": [f"cascade_error:{type(exc).__name__}"], "checked_at": _utcnow()}
            prog.emit("novelty", i, len(shortlist))
            if i % 20 == 0 or i == len(shortlist):
                self.say(f"novelty cascade {i}/{len(shortlist)}")
        if "openalex" in cfg.novelty_sources and cfg.openalex_max > 0:
            unknown = sorted((c for c in shortlist if c.novelty.get("verdict") == "unknown"),
                             key=lambda c: (c.stability["e_above_hull"], c.cid))[: cfg.openalex_max]
            prog.emit("literature", 0, len(unknown))
            for i, cand in enumerate(unknown, start=1):
                try:
                    cand.novelty = self.checker.check(cand.formula, cand.structure, use_openalex=True)
                except Exception as exc:
                    log.warning("literature search failed for %s: %s", cand.formula, exc)
                prog.emit("literature", i, len(unknown), note=cand.formula)
            skipped = sum(1 for c in shortlist if c.novelty.get("verdict") == "unknown") - len(unknown)
            if skipped > 0:
                self.say(f"literature search covered the best {len(unknown)} unknown candidates; "
                         f"{skipped} more were not searched (openalex_max={cfg.openalex_max})")
        for cand in shortlist:
            cand.status = "checked"
            for flag in (cand.novelty or {}).get("flags") or []:
                cand.add_flag(flag)

    def run_phonons(self, unknown: list[Candidate]) -> None:
        from .phonons import phonon_check
        from .relax import get_calculator

        cfg = self.config
        targets = phonon_targets(unknown, cfg.phonons_top, cfg.phonons_by)
        if not targets:
            return
        for cand in targets:
            picked_by_tc = cfg.phonons_by == "tc" and (cand.eph or {}).get("applicable")
            cand.meta["phonon_pick"] = "estimated_tc" if picked_by_tc else "hull_distance"
        prog.emit("phonons", 0, len(targets), note="loading the potential")
        calc = get_calculator(cfg.model, cfg.cache_dir)
        for i, cand in enumerate(targets, start=1):
            prog.emit("phonons", i - 1, len(targets), note=cand.formula)
            try:
                cand.phonons = phonon_check(cand.structure, calc)
            except Exception as exc:
                cand.phonons = {"ok": False, "dynamically_stable": None, "note": f"{type(exc).__name__}: {exc}"}
            if cand.phonons.get("ok") and cand.phonons.get("dynamically_stable") is False:
                cand.add_flag("dynamically_unstable")
            prog.emit("phonons", i, len(targets))
            self.say(f"phonons {i}/{len(targets)}: {cand.formula} -> {cand.phonons.get('dynamically_stable')}")

    # --------------------------------------------------------------------------------------- validation
    @staticmethod
    def alexandria_truth(cand: Candidate) -> float | None:
        """Alexandria's lowest DFT hull distance for the candidate's composition, if it has one."""
        rec = ((cand.novelty or {}).get("sources") or {}).get("alexandria") or {}
        if rec.get("status") != "hit":
            return None
        value = (rec.get("extra") or {}).get("min_hull_distance")
        return float(value) if value is not None else None

    def validate(self, candidates: list[Candidate]) -> tuple[dict[str, Any], cf.Calibration]:
        """Known-answer statistics and the probability calibration built from them."""
        cfg = self.config
        thresholds = (0.05, cfg.ehull_keep) if abs(cfg.ehull_keep - 0.05) > 1e-9 else (cfg.ehull_keep,)
        out: dict[str, Any] = {}

        ctl = [c.meta["control_result"] for c in candidates if c.meta.get("control_result")]
        ctl_pred = [r["predicted_e_above_hull"] for r in ctl]
        ctl_true = [r["mp_e_above_hull"] for r in ctl]
        matched = [r for r in ctl if r["matches_mp_polymorph"]]
        out["controls"] = {
            "n": len(ctl),
            "n_matched": len(matched),
            "mae_matched": float(np.mean([abs(r["error"]) for r in matched])) if matched else None,
            "mse_matched": float(np.mean([r["error"] for r in matched])) if matched else None,
            "by_threshold": [cf.classification_metrics(ctl_pred, ctl_true, t) for t in thresholds] if ctl else [],
        }

        exp = [c for c in candidates if c.meta.get("control") == "experimental_list" and (c.stability or {}).get("ok")]
        exp_e = [c.stability["e_above_hull"] for c in exp]
        out["experimental_list"] = {
            "n": len(exp),
            "within_keep": int(sum(e <= cfg.ehull_keep for e in exp_e)),
            "median_e_above_hull": float(np.median(exp_e)) if exp_e else None,
        }

        alex = [(c.stability["e_above_hull"], self.alexandria_truth(c)) for c in candidates
                if not c.meta.get("control") and (c.stability or {}).get("ok")]
        alex = [(p, t) for p, t in alex if t is not None]
        alex_pred, alex_true = [p for p, _ in alex], [t for _, t in alex]
        out["alexandria"] = {
            "n": len(alex),
            "by_threshold": [cf.classification_metrics(alex_pred, alex_true, t) for t in thresholds] if alex else [],
        }

        calibration = cf.fit_calibration(alex_pred, alex_true, "alexandria", cfg.ehull_keep) if alex else None
        used_pred, used_true = alex_pred, alex_true
        if calibration is None and ctl:
            calibration = cf.fit_calibration(ctl_pred, ctl_true, "controls", cfg.ehull_keep)
            used_pred, used_true = ctl_pred, ctl_true
        if calibration is None:
            calibration = cf.prior_calibration(cfg.ehull_keep)
            out["reliability"] = []
        else:
            out["reliability"] = cf.reliability_table(calibration, used_pred, used_true)
        out["calibration"] = calibration.to_dict()
        return out, calibration

    def score(self, candidates: list[Candidate], calibration: cf.Calibration) -> None:
        for cand in candidates:
            if cand.status == "rejected" or not (cand.stability or {}).get("ok"):
                continue
            site_scores = None
            if self.pair_library is not None:
                try:
                    site_scores = self.pair_library.site_scores(cand.structure)
                except Exception as exc:
                    log.debug("site scores failed for %s: %s", cand.cid, exc)
            cand.confidence = cf.score_candidate(cand, calibration, site_scores)

    # -------------------------------------------------------------------------------------- checkpoints
    def _checkpoint_path(self) -> Path:
        return Path(self.config.out_dir) / "checkpoint.jsonl"

    def save_checkpoint(self, candidates: list[Candidate]) -> None:
        path = self._checkpoint_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps({"config": self.config.to_dict(), "stats": dict(self.stats)}, sort_keys=True) + "\n")
            for c in candidates:
                fh.write(json.dumps(c.to_dict(), sort_keys=True) + "\n")
        tmp.replace(path)

    def load_checkpoint(self) -> list[Candidate] | None:
        """Candidates of an interrupted run with the same generation settings, or None."""
        path = self._checkpoint_path()
        if not path.exists():
            return None
        with path.open(encoding="utf-8") as fh:
            header = json.loads(fh.readline())
            stored = {"parents": "all", **header["config"]}   # runs from before the parent sets drew from all
            same = all(stored.get(k) == v for k, v in self.config.to_dict().items()
                       if k in ("seed", "n_candidates", "arms", "parents", "max_sites", "max_elements", "temperature",
                                "exclude_elements", "template_max_ehull", "template_experimental_only", "rounds",
                                "model", "fmax", "max_steps", "rattle", "controls_fraction", "max_controls"))
            if not same:
                return None
            for arm, s in header.get("stats", {}).items():
                self.stats[arm].update(s)
            return [Candidate.from_dict(json.loads(line)) for line in fh if line.strip()]

    # ---------------------------------------------------------------------------------------------- run
    def run(self, resume: bool = False, command: str = "") -> dict[str, Any]:
        cfg = self.config
        started = _utcnow()
        t_start = time.perf_counter()
        out_dir = Path(cfg.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        prog.emit("setup", note="loading the Materials Project index")
        self.setup()

        candidates = self.load_checkpoint() if resume else None
        if candidates is not None:
            self.say(f"resumed {len(candidates)} candidates from {self._checkpoint_path()}")
        else:
            candidates = []
            rng = np.random.default_rng(cfg.seed)
            known: dict[str, list[Structure]] = {}
            for round_no in range(1, cfg.rounds + 1):
                t0 = time.perf_counter()
                drawn = self.generate(rng, cfg.n_candidates, round_no, known)
                to_relax = self.screen(drawn, rng)
                self.timing[f"generate_round{round_no}"] = time.perf_counter() - t0
                self.say(f"round {round_no}: drew {len(drawn)}, {len(to_relax)} go to relaxation "
                         f"({sum(1 for c in to_relax if c.meta.get('control'))} of them controls)")
                t0 = time.perf_counter()
                results = self.relax(to_relax, seed_stream=round_no)
                self.timing[f"relax_round{round_no}"] = time.perf_counter() - t0
                for cand in to_relax:
                    relax, structure = results.get(cand.cid, ({"flags": ["worker_missing_result"]}, None))
                    if self.apply_relaxation(cand, relax, structure):
                        self.stats[cand.arm]["relaxed"] += 1
                        self.evaluate(cand)
                candidates.extend(drawn)
                self.save_checkpoint(candidates)
                if round_no < cfg.rounds:
                    self.recycle(drawn)

        t0 = time.perf_counter()
        controls = [c for c in candidates if c.meta.get("control") and c.status != "rejected"]
        self.evaluate_controls(controls)
        self.keep_best_polymorphs(candidates)
        evaluated = [c for c in candidates if c.status != "rejected" and not c.meta.get("control")
                     and (c.stability or {}).get("ok")]
        shortlist = [c for c in evaluated if c.stability["e_above_hull"] <= cfg.ehull_keep]
        self.timing["controls"] = time.perf_counter() - t0
        self.say(f"{len(evaluated)} candidates new to the Materials Project were evaluated; "
                 f"{len(shortlist)} are within {cfg.ehull_keep:.2f} eV/atom of the hull")

        if cfg.consistency_check and shortlist:
            t0 = time.perf_counter()
            self.consistency(shortlist)
            shortlist = [c for c in shortlist if c.status != "rejected"
                         and c.stability["e_above_hull"] <= cfg.ehull_keep]
            self.timing["consistency"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        self.check_novelty(evaluated, shortlist)
        self.timing["novelty"] = time.perf_counter() - t0
        for cand in shortlist:
            self.stats[cand.arm]["within_keep"] += 1
            if cand.novelty.get("verdict") == "unknown":
                self.stats[cand.arm]["unknown"] += 1

        unknown = [c for c in shortlist if c.novelty.get("verdict") == "unknown"]
        if cfg.phonons_top > 0 and unknown:
            if cfg.phonons_by == "tc" and cfg.coupling_estimates:
                # The targets are chosen by estimated Tc, so estimate first; the estimate is repeated below
                # so that its flags take the phonon results into account.
                t0 = time.perf_counter()
                prog.emit("coupling")
                self.coupling = estimate_coupling(candidates, cfg.cache_dir, self.say)
                self.timing["coupling"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            self.run_phonons(unknown)
            self.timing["phonons"] = time.perf_counter() - t0

        if cfg.coupling_estimates:
            t0 = time.perf_counter()
            prog.emit("coupling")
            self.coupling = estimate_coupling(candidates, cfg.cache_dir, self.say)
            self.timing["coupling"] = self.timing.get("coupling", 0.0) + time.perf_counter() - t0

        validation, calibration = self.validate(candidates)
        self.score(candidates, calibration)

        prog.emit("report")
        self.timing["total"] = time.perf_counter() - t_start
        summary = self.summary(candidates, validation, started, command)
        written = report.write_outputs(out_dir, candidates, summary)
        summary["written"] = written
        self.say(f"done: {written['unknown']} unknown candidates, {written['predicted_elsewhere']} already "
                 f"predicted elsewhere, {written['known_or_inconclusive']} known or inconclusive; "
                 f"report at {out_dir / 'REPORT.md'}")
        return summary

    def coverage_statement(self) -> str:
        """What the novelty search covered, including the Alexandria-only lookups outside the shortlist."""
        text = self.checker.coverage_statement() if self.checker is not None else ""
        if self.alex_checker is not None:
            extra = self.alex_checker.coverage_statement()
            if extra:
                text = (text + "\n\nAlexandria lookups for candidates outside the shortlist: " + extra).strip()
        return text

    def recycle(self, drawn: list[Candidate]) -> None:
        """Offer the best survivors of a round as parents for the next one (the analogue of recycling).

        With a metallic parent set, only survivors that belong to it are offered: those the metal gate of
        the coupling model expects to be metals, and for ``intermetallic`` also free of anion formers.
        Without a trained gate, ``intermetallic`` falls back to the composition test alone and ``metal``
        offers every survivor.
        """
        from .generate.templates import intermetallic_elements

        cfg = self.config
        eligible = []
        for cand in drawn:
            if cand.status == "rejected" or cand.meta.get("control") or not (cand.stability or {}).get("ok"):
                continue
            if cand.stability["e_above_hull"] > RECYCLE_MAX_EHULL or relax_hard_failure(cand.relax):
                continue
            eligible.append(cand)
        held_back = 0
        if cfg.parents != "all" and eligible:
            keep = [True] * len(eligible)
            if cfg.parents == "intermetallic":
                keep = [intermetallic_elements(c.elements) for c in eligible]
            p_metal = None
            try:
                from .eph.model import metal_probability
                p_metal = metal_probability([c.structure.composition for c in eligible], cfg.cache_dir)
            except Exception as exc:   # the gate is optional; recycling must not stop the run
                log.debug("metal gate unavailable for recycling: %s", exc)
            if p_metal is None:
                self.say(f"recycling: no metal gate trained, so the {cfg.parents} test is "
                         + ("the composition alone" if cfg.parents == "intermetallic" else "skipped"))
            else:
                keep = [k and float(p) >= 0.5 for k, p in zip(keep, p_metal)]
            held_back = keep.count(False)
            eligible = [c for c, k in zip(eligible, keep) if k]
        added = 0
        for cand in eligible:
            try:
                self.pool.add_structure(f"umgen:{cand.cid}", cand.structure,
                                        {"formula_pretty": cand.formula, "energy_above_hull": cand.stability["e_above_hull"]})
                added += 1
            except Exception as exc:
                log.debug("could not recycle %s: %s", cand.cid, exc)
        extra = f" ({held_back} held back: not expected to be {cfg.parents} compounds)" if held_back else ""
        self.say(f"{added} survivors added to the parent pool for the next round{extra}")

    def parent_pool_summary(self) -> dict[str, Any]:
        """The parent set of the run and the size of its Materials Project part (recycled survivors left out)."""
        from .generate.templates import row_prototype

        rows = [r for r in self.pool.rows if not r.get("hypothetical")] if self.pool is not None else []
        return {"set": self.config.parents, "parents": len(rows),
                "structure_types": len({row_prototype(r) for r in rows})}

    def summary(self, candidates: list[Candidate], validation: dict[str, Any], started: str, command: str) -> dict[str, Any]:
        cfg = self.config
        totals = {k: int(sum(s[k] for s in self.stats.values())) for k in ARM_STAT_KEYS}
        rejected = defaultdict(int)
        for c in candidates:
            if c.status == "rejected" and c.reject_reason:
                rejected[c.reject_reason.split(":")[0]] += 1
        model_info: dict[str, Any] = {"name": cfg.model}
        try:
            from .relax import MODELS
            model_info.update({k: v for k, v in MODELS.get(cfg.model, {}).items() if isinstance(v, (str, int, float, bool))})
        except Exception:
            pass
        return {
            "umgen_version": __version__,
            "started_utc": started,
            "finished_utc": _utcnow(),
            "command": command,
            "config": cfg.to_dict(),
            "databases": {"materials_project": {"db_version": self.index.db_version, "n_summary": self.index.n_summary,
                                               "n_thermo": self.index.n_thermo}},
            "hull": f"MP GGA_GGA+U {self.index.db_version}",
            "parent_pool": self.parent_pool_summary(),
            "model": model_info,
            "funnel": {"totals": totals, "by_arm": {a: dict(s) for a, s in sorted(self.stats.items())},
                       "rejected_by_reason": dict(sorted(rejected.items()))},
            "validation": validation,
            "coverage_statement": self.coverage_statement(),
            "coupling": getattr(self, "coupling", None),
            "not_checked": NOT_CHECKED,
            "timing_seconds": {k: round(v, 1) for k, v in self.timing.items()},
        }


def failed_sources(cand: Candidate) -> list[str]:
    """The sources whose failure left a candidate's novelty verdict inconclusive (empty for any other verdict)."""
    novelty = cand.novelty or {}
    if novelty.get("verdict") != "inconclusive":
        return []
    return sorted(name for name, record in (novelty.get("sources") or {}).items()
                  if (record or {}).get("status") == "error")


def complete_literature_search(run_dir: Path, cache_dir: Path, limit: int | None = None,
                               progress: Callable[[str], None] | None = None,
                               retry_failed: bool = False) -> dict[str, Any]:
    """Run the metered literature search for unknown candidates of a finished run that did not get one.

    A run searches only its best ``openalex_max`` unknown candidates; the rest keep the verdict
    "unknown" with the flag ``no_literature_search``. This finishes the job and rewrites every output
    file of the run. With ``retry_failed`` it also runs the whole cascade again for the candidates within
    the run's hull limit that came out inconclusive because a source failed (a server outage during the
    run: failed answers are never stored, so the sources are asked again). Returns ``{"searched": n,
    "retried_failed": m, "changed": {formula: new verdict}}``.
    """
    from .mp.index import MPIndex
    from .novelty.cascade import NoveltyChecker

    say = progress or (lambda m: log.info(m))
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    with (run_dir / "candidates.jsonl").open(encoding="utf-8") as fh:
        candidates = [Candidate.from_dict(json.loads(line)) for line in fh if line.strip()]
    cfg = summary["config"]
    checker = NoveltyChecker(MPIndex.load(cache_dir), cache_dir, sources=tuple(cfg["novelty_sources"]),
                             composition_tolerance=cfg["composition_tolerance"])
    eligible = [c for c in candidates if c.status != "rejected" and not c.meta.get("control")
                and (c.stability or {}).get("ok")]
    todo = [c for c in eligible
            if (c.novelty or {}).get("verdict") == "unknown" and "no_literature_search" in (c.novelty.get("flags") or [])]
    failed = []
    if retry_failed:
        keep = float(cfg.get("ehull_keep", 0.1))
        failed = [c for c in eligible if failed_sources(c) and c.stability["e_above_hull"] <= keep]
    todo = sorted(todo + failed, key=lambda c: (c.stability["e_above_hull"], c.cid))
    if limit is not None:
        todo = todo[:limit]
    n_failed = sum(1 for c in todo if failed_sources(c))
    if not todo:
        say("every unknown candidate of this run already has a literature search"
            + (" and no candidate was left inconclusive by a failed source" if retry_failed else "") + "; nothing to do")
        return {"searched": 0, "retried_failed": 0, "changed": {}, "written": None}
    changed: dict[str, str] = {}
    funnel = summary.get("funnel") or {}
    prog.emit("literature", 0, len(todo))
    for i, cand in enumerate(todo, start=1):
        prog.emit("literature", i - 1, len(todo), note=cand.formula)
        old_flags = set(cand.novelty.get("flags") or [])
        old_verdict = cand.novelty.get("verdict")
        cand.novelty = checker.check(cand.formula, cand.structure, use_openalex=True)
        cand.flags = [f for f in cand.flags if f not in old_flags]
        for flag in cand.novelty.get("flags") or []:
            cand.add_flag(flag)
        new_verdict = cand.novelty.get("verdict")
        if new_verdict != old_verdict:
            changed[cand.formula] = new_verdict
            step = (new_verdict == "unknown") - (old_verdict == "unknown")
            for counts in ((funnel.get("by_arm") or {}).get(cand.arm), funnel.get("totals")):
                if counts is not None and step:
                    counts["unknown"] = max(0, int(counts.get("unknown", 0)) + step)
        prog.emit("literature", i, len(todo))
        if i % 20 == 0 or i == len(todo):
            say(f"literature search {i}/{len(todo)}; {len(changed)} verdicts changed so far")
    what = f"{len(todo) - n_failed} further unknown candidates"
    if n_failed:
        what += f" and {n_failed} left inconclusive by a failed source"
    summary["coverage_statement"] = (summary.get("coverage_statement", "") + "\n\nLiterature searches completed after the "
                                     f"run with `umgen recheck` for {what}: " + checker.coverage_statement()).strip()
    earlier = summary.get("literature_recheck")
    summary["literature_recheck"] = {"searched": len(todo), "retried_failed": n_failed, "changed": changed,
                                     "at_utc": _utcnow(), **({"earlier": earlier} if earlier else {})}
    prog.emit("report")
    written = report.write_outputs(run_dir, candidates, summary)
    say(f"rewrote {run_dir}: {written}")
    return {"searched": len(todo), "retried_failed": n_failed, "changed": changed, "written": written}


def add_phonon_checks(run_dir: Path, cache_dir: Path, top: int, by: str = "tc",
                      progress: Callable[[str], None] | None = None,
                      cids: Sequence[str] | None = None) -> dict[str, Any]:
    """Run the dynamic-stability check on candidates of a finished run and rewrite its output files.

    Takes the candidates within the run's hull limit that no source has seen: verdict ``unknown``, or
    ``inconclusive`` because a source failed (dynamic stability does not depend on that source, and a
    later ``umgen recheck --failed`` settles the verdict). Candidates already checked are left out;
    ``top`` and ``by`` choose among the rest as :func:`phonon_targets` does. With ``cids`` (candidate ids
    or formulas), exactly those evaluated candidates are checked instead, whatever their verdict, unless
    they already have a phonon result. The coupling estimate is repeated afterwards, so its stability
    flags follow the new results.
    """
    from .phonons import phonon_check
    from .relax import get_calculator

    say = progress or (lambda m: log.info(m))
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    with (run_dir / "candidates.jsonl").open(encoding="utf-8") as fh:
        candidates = [Candidate.from_dict(json.loads(line)) for line in fh if line.strip()]
    cfg = summary.get("config") or {}
    keep = float(cfg.get("ehull_keep", 0.1))
    pool = [c for c in candidates
            if c.status != "rejected" and not c.meta.get("control") and (c.stability or {}).get("ok")
            and c.stability["e_above_hull"] <= keep and not c.phonons
            and ((c.novelty or {}).get("verdict") == "unknown" or failed_sources(c))]
    if cids:
        wanted = set(cids)
        named = [c for c in candidates if (c.cid in wanted or c.formula in wanted) and c.status != "rejected"
                 and not c.meta.get("control") and (c.stability or {}).get("ok")]
        missing = wanted - {c.cid for c in named} - {c.formula for c in named}
        if missing:
            raise ValueError(f"no evaluated candidate {', '.join(sorted(missing))} in {run_dir}")
        targets = [c for c in named if not c.phonons]
    else:
        targets = phonon_targets(pool, top, by)
    if not targets:
        say("no candidate of this run is waiting for a phonon check")
        return {"checked": 0, "results": {}, "written": None}
    prog.emit("phonons", 0, len(targets), note="loading the potential")
    calc = get_calculator(cfg.get("model", "mattersim-1m"), cache_dir)
    results: dict[str, Any] = {}
    for i, cand in enumerate(targets, start=1):
        prog.emit("phonons", i - 1, len(targets), note=cand.formula)
        picked_by_tc = by == "tc" and (cand.eph or {}).get("applicable")
        cand.meta["phonon_pick"] = "chosen" if cids else "estimated_tc" if picked_by_tc else "hull_distance"
        try:
            cand.phonons = phonon_check(cand.structure, calc)
        except Exception as exc:
            cand.phonons = {"ok": False, "dynamically_stable": None, "note": f"{type(exc).__name__}: {exc}"}
        if cand.phonons.get("ok") and cand.phonons.get("dynamically_stable") is False:
            cand.add_flag("dynamically_unstable")
        results[cand.formula] = cand.phonons.get("dynamically_stable")
        prog.emit("phonons", i, len(targets))
        say(f"phonons {i}/{len(targets)}: {cand.formula} -> {cand.phonons.get('dynamically_stable')}")
    if (summary.get("coupling") or {}).get("estimated"):
        prog.emit("coupling")
        summary["coupling"] = {**estimate_coupling(candidates, cache_dir, say),
                               **{k: v for k, v in summary["coupling"].items() if k == "added_after_run_utc"}}
    earlier = summary.get("phonons_after_run")
    summary["phonons_after_run"] = {"checked": len(targets), "by": "chosen" if cids else by, "results": results,
                                    "at_utc": _utcnow(), **({"earlier": earlier} if earlier else {})}
    prog.emit("report")
    written = report.write_outputs(run_dir, candidates, summary)
    say(f"rewrote {run_dir}: {written}")
    return {"checked": len(targets), "results": results, "written": written}


def estimate_coupling(candidates: Iterable[Candidate], cache_dir: Path,
                      progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Attach the electron-phonon coupling estimate (umgen.eph) to every evaluated candidate.

    Returns what the run summary records: whether the model was there, how many candidates were estimated,
    and the model's own scores on held-out data. Without a trained model nothing is attached.
    """
    from .eph import model as eph_model

    say = progress or (lambda m: log.info(m))
    if not eph_model.available(cache_dir):
        say("coupling estimates skipped: no trained model (run `umgen eph data` and `umgen eph train`)")
        return {"estimated": 0, "model": None,
                "note": "not estimated: the coupling model was not trained in this cache"}
    todo = [c for c in candidates if c.status != "rejected" and (c.stability or {}).get("ok")]
    dyn = [(c.phonons or {}).get("dynamically_stable") if (c.phonons or {}).get("ok") else None for c in todo]
    for cand, est in zip(todo, eph_model.estimate([c.structure for c in todo], cache_dir, dyn)):
        cand.eph = est
    reports = eph_model.describe(cache_dir) or {}
    surrogate, gate = reports.get("surrogate") or {}, reports.get("gate") or {}
    metals = sum(1 for c in todo if (c.eph or {}).get("applicable"))
    say(f"coupling estimated for {len(todo)} candidates; {metals} expected to be metals")
    return {"estimated": len(todo), "expected_metals": metals, "model": (surrogate.get("model") or {}).get("version"),
            "data": (surrogate.get("model") or {}).get("data"), "test": surrogate.get("test"),
            "test_scorings_so_far": surrogate.get("test_scorings_so_far"),
            "reference_network_same_split": surrogate.get("reference_network_same_split"),
            "gate_test": gate.get("test"), "gate_label": gate.get("label")}


def add_coupling_estimates(run_dir: Path, cache_dir: Path,
                           progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Estimate the coupling for a finished run and rewrite its output files."""
    say = progress or (lambda m: log.info(m))
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    with (run_dir / "candidates.jsonl").open(encoding="utf-8") as fh:
        candidates = [Candidate.from_dict(json.loads(line)) for line in fh if line.strip()]
    prog.emit("coupling")
    summary["coupling"] = estimate_coupling(candidates, cache_dir, say)
    if not summary["coupling"]["estimated"]:
        return summary["coupling"]
    summary["coupling"]["added_after_run_utc"] = _utcnow()
    prog.emit("report")
    written = report.write_outputs(run_dir, candidates, summary)
    say(f"rewrote {run_dir}: {written}")
    return summary["coupling"]
