"""Novelty checks: is a composition already known, computed, or mentioned anywhere we can look?

* :mod:`umgen.novelty.normalize`: the formula spelling each source needs, and composition comparison.
* :mod:`umgen.novelty.sources`: one client per source (Alexandria, COD, NEMAD, PubChem, OpenAlex and the
  two offline lists), all returning the same hit / miss / error / skipped record.
* :mod:`umgen.novelty.cascade`: :class:`NoveltyChecker`, which runs them in order, caches the answers
  and assigns the verdict.

``NoveltyChecker`` is imported lazily: it needs ``umgen.chem`` (structure matching, spglib), which the
formula helpers and the source clients do not.
"""
from __future__ import annotations

from typing import Any

__all__ = ["NoveltyChecker"]


def __getattr__(name: str) -> Any:
    if name == "NoveltyChecker":
        from .cascade import NoveltyChecker

        return NoveltyChecker
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
