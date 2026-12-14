"""Shared data types. Every stage reads and writes a ``Candidate``.

Stage results are plain dicts so that a run can be checkpointed as JSON lines and resumed.
The keys of each stage dict are documented on the field that holds it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pymatgen.core import Structure

MAX_SITES = 50  # hard limit on atoms in the primitive cell

# Novelty verdicts, strongest evidence of prior knowledge first.
VERDICTS = ("experimental", "literature", "computed", "unknown", "inconclusive")


@dataclass
class Candidate:
    """One hypothetical compound moving through the pipeline.

    cid: stable identifier, unique within a run.
    arm: which generator produced it: "ionic", "orbit", "element" or "denovo".
    structure: the current structure (as generated, later replaced by the relaxed one), primitive cell,
        no site properties, no oxidation-state decoration (plain elements).
    initial_structure: the structure as generated, kept after relaxation.
    template_id / template_formula: Materials Project id and reduced formula of the parent structure, if any.
    prototype: label of the parent structure type, "<anonymous formula>_<space group number>", e.g. "ABC3_221".
    substitution: list of {"from": "Sr2+", "to": "Ba2+", "sites": "all" | "orbit 4a (4 of 8 Sr sites)"}.
    log_prob: sum of log conditional substitution probabilities (data-mined), None where not defined.
    oxidation_states: assumed oxidation state per element symbol, None for the element and de novo arms
        when no assignment exists.
    meta: free-form generator details (supercell matrix, requested space group, round number, ...).

    plausibility: {"passed": bool, "reasons": [str], "min_dist_ratio": float, "max_nn_ratio": float,
        "vol_per_atom": float, "n_isolated": int, "charge_neutral": bool|None, "smact_valid": bool|None,
        "gii": float|None, "pair_z_max": float|None}
    relax: {"ok": bool, "model": str, "energy_kind": "uncorrected"|"mp2020_corrected", "converged": bool,
        "steps": int, "seconds": float, "flags": [str], "e0_per_atom": float, "energy_per_atom": float,
        "energy_total": float, "vol_ratio": float, "fmax_final": float, "rms_disp": float|None,
        "spacegroup_initial": int|None, "spacegroup_final": int|None}
    stability: {"ok": bool, "e_above_hull": float, "energy_per_atom_corrected": float,
        "formation_energy_per_atom": float|None, "decomposition": [{"formula": str, "material_id": str,
        "fraction": float}], "n_hull_entries": int, "hull": str, "plus_u": bool, "flags": [str], "error": str|None}
    novelty: {"verdict": one of VERDICTS, "in_mp": bool, "sources": {name: {"status": "hit"|"miss"|"error"|"skipped",
        "count": int, "detail": str, "ids": [str]}}, "analogs": [..], "flags": [str], "checked_at": iso time}
    phonons: {"ok": bool, "dynamically_stable": bool|None, "min_frequency_thz": float, ...}
    eph: estimated electron-phonon coupling (umgen.eph): {"p_metal", "lambda", "omega_log_k", "tc_k", ...},
        None where not estimated. A surrogate of a DFPT calculation, not a calculation.
    confidence: {"score": float 0-100, "p_stable": float|None, "components": {...}, "per_site": [float]}
    flags: human-readable caveats accumulated by all stages.
    status: "generated" | "rejected" | "relaxed" | "evaluated" | "checked".
    reject_reason: set when status == "rejected".
    """

    cid: str
    arm: str
    structure: Structure
    initial_structure: Structure | None = None
    template_id: str | None = None
    template_formula: str | None = None
    prototype: str | None = None
    substitution: list[dict[str, Any]] = field(default_factory=list)
    log_prob: float | None = None
    oxidation_states: dict[str, float] | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    plausibility: dict[str, Any] | None = None
    relax: dict[str, Any] | None = None
    stability: dict[str, Any] | None = None
    novelty: dict[str, Any] | None = None
    phonons: dict[str, Any] | None = None
    eph: dict[str, Any] | None = None
    confidence: dict[str, Any] | None = None
    flags: list[str] = field(default_factory=list)
    status: str = "generated"
    reject_reason: str | None = None

    # ------------------------------------------------------------------ derived
    @property
    def formula(self) -> str:
        """pymatgen reduced formula, the key used for Materials Project lookups."""
        return self.structure.composition.reduced_formula

    @property
    def elements(self) -> list[str]:
        return sorted(el.symbol for el in self.structure.composition.elements)

    @property
    def chemsys(self) -> str:
        return "-".join(self.elements)

    @property
    def nsites(self) -> int:
        return len(self.structure)

    def reject(self, reason: str) -> "Candidate":
        self.status = "rejected"
        self.reject_reason = reason
        return self

    def add_flag(self, flag: str) -> None:
        if flag not in self.flags:
            self.flags.append(flag)

    # ------------------------------------------------------------- persistence
    def to_dict(self) -> dict[str, Any]:
        return {
            "cid": self.cid,
            "arm": self.arm,
            "formula": self.formula,
            "chemsys": self.chemsys,
            "nsites": self.nsites,
            "structure": self.structure.as_dict(),
            "initial_structure": self.initial_structure.as_dict() if self.initial_structure is not None else None,
            "template_id": self.template_id,
            "template_formula": self.template_formula,
            "prototype": self.prototype,
            "substitution": self.substitution,
            "log_prob": self.log_prob,
            "oxidation_states": self.oxidation_states,
            "meta": self.meta,
            "plausibility": self.plausibility,
            "relax": self.relax,
            "stability": self.stability,
            "novelty": self.novelty,
            "phonons": self.phonons,
            "eph": self.eph,
            "confidence": self.confidence,
            "flags": list(self.flags),
            "status": self.status,
            "reject_reason": self.reject_reason,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Candidate":
        init = d.get("initial_structure")
        return cls(
            cid=d["cid"],
            arm=d["arm"],
            structure=Structure.from_dict(d["structure"]),
            initial_structure=Structure.from_dict(init) if init else None,
            template_id=d.get("template_id"),
            template_formula=d.get("template_formula"),
            prototype=d.get("prototype"),
            substitution=d.get("substitution") or [],
            log_prob=d.get("log_prob"),
            oxidation_states=d.get("oxidation_states"),
            meta=d.get("meta") or {},
            plausibility=d.get("plausibility"),
            relax=d.get("relax"),
            stability=d.get("stability"),
            novelty=d.get("novelty"),
            phonons=d.get("phonons"),
            eph=d.get("eph"),
            confidence=d.get("confidence"),
            flags=list(d.get("flags") or []),
            status=d.get("status", "generated"),
            reject_reason=d.get("reject_reason"),
        )
