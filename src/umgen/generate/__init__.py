"""Candidate generators ("arms").

Every arm implements :class:`Generator`: ``sample(rng)`` makes one attempt and returns a ``Candidate`` or
None, and never raises. All randomness comes from the ``numpy.random.Generator`` passed in, so a run is
reproducible from its seed. The helpers here give every arm the same final steps: plain elements, the
canonical primitive cell, the site limit, and a filled ``Candidate``.
"""
from __future__ import annotations

from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np
from pymatgen.core import Structure

from ..chem import canonical_cell, clean
from ..types import MAX_SITES, Candidate

__all__ = ["Generator", "make_cid", "build_candidate"]


@runtime_checkable
class Generator(Protocol):
    """One generator arm. ``name`` is the arm label stored in ``Candidate.arm``."""

    name: str

    def sample(self, rng: np.random.Generator) -> Candidate | None:
        """One attempt. None when the attempt produced nothing valid. Must never raise."""
        ...


def make_cid(arm: str, rng: np.random.Generator) -> str:
    """Candidate identifier ``"<arm>-<12 hex digits>"`` drawn from ``rng`` (so it is reproducible).

    48 random bits: the chance of a collision among 10,000 candidates of a run is below 2e-7. The pipeline
    may replace it with a sequential identifier.
    """
    return f"{arm}-{int(rng.integers(0, 2 ** 48)):012x}"


def build_candidate(arm: str, structure: Structure, rng: np.random.Generator, *, max_sites: int = MAX_SITES,
                    template_id: str | None = None, template_formula: str | None = None,
                    prototype: str | None = None, substitution: Sequence[Mapping[str, Any]] = (),
                    log_prob: float | None = None, oxidation_states: Mapping[str, float] | None = None,
                    meta: Mapping[str, Any] | None = None, flags: Sequence[str] = ()) -> Candidate | None:
    """Final steps shared by all arms: clean, canonicalise, enforce the site limit, fill a ``Candidate``.

    ``structure`` may be decorated and may be a supercell; the candidate holds the plain-element canonical
    primitive cell (also stored as ``initial_structure``). Returns None when that cell has more than
    ``max_sites`` sites. An identifier is drawn from ``rng`` only for candidates that are returned.
    """
    cell = canonical_cell(clean(structure), max_sites)
    if cell is None:
        return None
    return Candidate(
        cid=make_cid(arm, rng),
        arm=arm,
        structure=cell,
        initial_structure=cell.copy(),
        template_id=template_id,
        template_formula=template_formula,
        prototype=prototype,
        substitution=[dict(item) for item in substitution],
        log_prob=None if log_prob is None else float(log_prob),
        oxidation_states=None if oxidation_states is None else {k: float(v) for k, v in oxidation_states.items()},
        meta=dict(meta or {}),
        flags=list(flags),
    )
