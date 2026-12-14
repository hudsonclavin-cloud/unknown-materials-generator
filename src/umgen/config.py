"""Run configuration and shared constants."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .types import MAX_SITES

USER_AGENT = "umgen/0.1 (open-source materials screening tool)"

# Elements never proposed. Radioactive elements and noble gases are chemistry choices
# (Cheetham & Seshadri 2024 single out radioactive entries as noise in predicted-compound lists).
# Yb is excluded because the Materials Project has no GGA/GGA+U energies for it, so no hull can be built.
RADIOACTIVE = ("Tc", "Pm", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk",
               "Cf", "Es", "Fm", "Md", "No", "Lr")
NOBLE_GASES = ("He", "Ne", "Ar", "Kr", "Xe")
NO_MP_REFERENCE = ("Yb",)
DEFAULT_EXCLUDED_ELEMENTS = tuple(sorted(set(RADIOACTIVE + NOBLE_GASES + NO_MP_REFERENCE)))
# A run also leaves out hydrogen unless asked otherwise (``umgen run --allow-hydrogen``). Hydrogen-bearing
# parents are mostly hydrates, acid salts and molecular crystals (5.5 % of parents but 13.9 % of draws,
# because they are one-of-a-kind structure types); the substitution table treats H+ like a metal ion,
# and the first test run ranked an O->Se swap in an acid phosphite hydrate first. Both the potential and
# the Materials Project hull are least reliable for such crystals.
RUN_EXCLUDED_ELEMENTS = tuple(sorted(set(DEFAULT_EXCLUDED_ELEMENTS) | {"H"}))

# Energy-above-hull bands in eV/atom. 0.067 is the 90th percentile of known metastable compounds in
# Sun et al., Sci. Adv. 2016; 0.1 is the convention used for "stable" by MatterGen (Zeni et al. 2025).
EHULL_ON_HULL = 0.0
EHULL_METASTABLE_P90 = 0.067
EHULL_KEEP = 0.100

NOVELTY_SOURCES = ("mp", "mc3d", "uci", "alexandria", "cod", "nemad", "pubchem", "openalex")

# Elements that often carry local magnetic moments: RT-SuperConductor's 3d set plus the open-4f lanthanides.
# The coupling surrogate (umgen.eph) does not model magnetism, which usually suppresses conventional
# superconductivity. ``umgen run --exclude magnetic`` leaves them out.
MAGNETIC_ELEMENTS = frozenset({"Cr", "Mn", "Fe", "Co", "Ni", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy",
                               "Ho", "Er", "Tm"})

# Parent sets a run can draw from (``umgen run --parents``). "metal": parents the Materials Project calls
# metallic (GGA/GGA+U band gap of zero; GGA over-calls metals for some open-shell salts, so a few of these
# are insulators in reality). "intermetallic": those metals with none of the anion-forming elements below,
# so metal borides, carbides, silicides, phosphides, arsenides and antimonides stay in, while oxides,
# nitrides, chalcogenides, halides and hydrides are left out.
PARENT_SETS = ("all", "metal", "intermetallic")
NON_INTERMETALLIC_ELEMENTS = frozenset({"H", "N", "O", "F", "S", "Cl", "Se", "Br", "Te", "I"})
# Generator weights when no --arms are given, set from draws on each parent set (numbers in the README,
# "Metallic parents"). With metallic parents the element arm succeeds on every draw and three in four of
# its candidates are expected metals; the ionic and orbit arms need oxidation states, so they work only on
# the metallic oxides and chalcogenides (three in ten draws) and on no intermetallic at all. The de novo arm
# draws charge-balanced compositions and no parents, so the metallic sets leave it out.
DEFAULT_ARMS = {"ionic": 0.45, "orbit": 0.40, "element": 0.10, "denovo": 0.05}
PARENT_SET_ARMS = {
    "all": DEFAULT_ARMS,
    "metal": {"element": 0.70, "ionic": 0.15, "orbit": 0.15},
    "intermetallic": {"element": 1.0},
}


def default_cache_dir() -> Path:
    """Cache location: $UMGEN_CACHE if set, otherwise ./.umgen_cache in the working directory."""
    return Path(os.environ.get("UMGEN_CACHE", ".umgen_cache")).expanduser().resolve()


@dataclass
class RunConfig:
    """Everything that defines a run. Two runs with equal configs and equal database versions give equal output."""

    seed: int = 0
    n_candidates: int = 400                      # candidates drawn from the generators before any filter
    arms: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_ARMS))
    parents: str = "all"                         # parent set: "all" | "metal" | "intermetallic" (PARENT_SETS)
    max_sites: int = MAX_SITES
    max_elements: int = 5
    temperature: float = 1.5                     # substitution sampling temperature; above 1 explores less likely swaps
    exclude_elements: tuple[str, ...] = RUN_EXCLUDED_ELEMENTS
    template_max_ehull: float = 0.05             # eV/atom, parents must be on or near the hull
    template_experimental_only: bool = True      # parents must be experimentally observed structures
    rounds: int = 1                              # >1: survivors of a round become parents in the next one

    model: str = "mattersim-1m"                  # "mattersim-1m" | "sevenn-0" | "chgnet"
    fmax: float = 0.05                           # eV/A
    max_steps: int = 400
    rattle: float = 0.05                         # A, seeded symmetry-breaking displacement before relaxation
    workers: int = 4
    relax_timeout: float = 600.0                 # seconds per structure

    controls_fraction: float = 0.25              # share of already-known (in MP) candidates relaxed anyway as known-answer controls
    max_controls: int = 150
    ehull_keep: float = EHULL_KEEP               # candidates above this are dropped before the online novelty checks
    novelty_sources: tuple[str, ...] = NOVELTY_SOURCES
    openalex_max: int = 200                      # literature searches are metered; only the best candidates get one
    composition_tolerance: float = 0.02          # max atomic-fraction difference to call two compositions the same compound
    consistency_check: bool = True               # second relaxation from a different rattle seed for the shortlist
    phonons_top: int = 0                         # run the dynamic-stability check on this many of the best unknown candidates
    phonons_by: str = "hull"                     # pick phonon targets by "hull" distance or by estimated "tc"
    coupling_estimates: bool = True              # estimate electron-phonon coupling (umgen.eph) when its model is trained

    cache_dir: Path = field(default_factory=default_cache_dir)
    out_dir: Path = Path("results/run")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["cache_dir"] = str(self.cache_dir)
        d["out_dir"] = str(self.out_dir)
        d["exclude_elements"] = list(self.exclude_elements)
        d["novelty_sources"] = list(self.novelty_sources)
        return d
