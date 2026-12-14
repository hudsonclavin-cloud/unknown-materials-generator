"""The de novo arm: random symmetric structures for random charge-balanced compositions.

This is the only arm that does not start from a known structure, and therefore the only one that can
produce a new structure type. It is also by far the least productive: for random charge-balanced
enumeration the literature reports about 1.4 percent DFT-stable results, against about 9 percent for
substitution into known structures (``research/literature``). It serves as the seeded "random" baseline.

One attempt:

1. draw 2 to 4 elements (never five, whatever ``max_elements`` allows: the formula units to enumerate
   grow about tenfold with every element, with medians of 6, 73 and 583; where to stop is a judgement),
   and for them a charge-neutral composition. With ``smact`` installed this is
   ``smact_filter`` (oxidation states observed in the ICSD, charge neutrality, cations less electronegative
   than anions); without it, the same two tests on pymatgen's common oxidation states. In both cases a
   negative oxidation state is accepted only on the elements for which pymatgen lists a common negative
   one (H, C, N, O, F, Si, P, S, Cl, Ge, As, Se, Br, Sn, Sb, Te, I, Po, At): the ICSD list of smact also has
   Mo-, Co-, Au-, Ga3- and the like, with which nearly every intermetallic composition counts as charge
   balanced (in a sample of 60 requests, 20 of the 71 anions were such elements);
2. draw a number of formula units and a space group, and keep the request only if the atom counts fit
   the Wyckoff positions of the group. Steps 1 and 2 together succeed for 27 percent of the draws, so
   they are repeated up to ``max_tries`` times;
3. let PyXtal place the atoms, with the settings verified in ``research/toolbox``: primitive-cell atom
   counts (``conventional=False``), ``t_factor=1.4`` (in the research every structure then passed the
   0.70 distance gate, against one in five at the default 1.0; here, with cells of up to 50 atoms, 183
   of 189 did), an integer ``random_state`` (PyXtal's ``seed=`` argument is not reproducible) and a hard
   time limit, because an over-dense request made PyXtal hang for more than two minutes. The limit is
   5 s: of 200 requests of up to 50 atoms, 187 finished within 5 s (half of them within 0.22 s), 5 more
   within 20 s, and 8 not at all.

The time limit uses an interval timer and ``SIGALRM``, which only work in the main thread of the main
interpreter. Anywhere else (a worker thread, or a platform without ``SIGALRM``) the generation runs in
a short-lived child process, which applies the limit in its own main thread and is killed if it does
not answer; the result is the same, but starting the child costs about 1.5 s per attempt.

PyXtal and smact are optional. Without PyXtal ``available`` is False and ``sample`` returns None.
"""
from __future__ import annotations

import itertools
import json
import logging
import math
import os
import signal
import subprocess
import sys
import threading
import time
import warnings
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
from pymatgen.core import Composition, Element, Lattice, Structure

from ..chem import spacegroup_number
from ..config import DEFAULT_EXCLUDED_ELEMENTS
from ..types import MAX_SITES, Candidate
from . import build_candidate

logger = logging.getLogger(__name__)

T_FACTOR = 1.4                          # PyXtal distance-tolerance factor (see the module docstring)
DEFAULT_TIMEOUT = 5.0                   # seconds for one PyXtal generation (see the module docstring)
MAX_STOICHIOMETRY = 6                   # largest coefficient of a formula unit
FORMULA_UNITS = (1, 2, 3, 4, 6, 8)      # formula units per primitive cell that a request may ask for
ELEMENT_COUNT_WEIGHTS = {2: 0.3, 3: 0.5, 4: 0.2}   # share of draws with 2, 3 and 4 elements (a judgement)
SMACT_OXIDATION_STATES = "icsd24"
_HEAVIEST_Z = 94                        # Pu; nothing heavier is offered even with an empty exclusion list
_SEED_RANGE = 2 ** 31 - 1
_ALARM_REPEAT = 1.0                     # seconds between repeated alarms once the limit has passed
_CHILD_STARTUP = 60.0                   # seconds granted to a child process on top of the limit, for its imports
_CHILD_CODE = ("import json, sys\n"
               "from umgen.generate.denovo import _child_main\n"
               "_child_main(json.loads(sys.argv[1]), float(sys.argv[2]))\n")
_CHILD_MARKER = "UMGEN-DENOVO-RESULT "


class _Deadline(BaseException):
    """Raised by the alarm handler. Not an ``Exception``, so library code cannot swallow it by accident."""


# ------------------------------------------------------------------------------------ optional imports
@lru_cache(maxsize=1)
def _pyxtal_api() -> tuple[Any, Any] | None:
    """``(pyxtal class, Group class)``, or None when PyXtal cannot be imported."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from pyxtal import pyxtal
            from pyxtal.symmetry import Group
    except Exception as exc:   # ImportError, or a broken dependency of PyXtal
        logger.info("PyXtal is not usable (%s: %s); the de novo arm is unavailable", type(exc).__name__, exc)
        return None
    return pyxtal, Group


@lru_cache(maxsize=1)
def _smact_api() -> tuple[Any, Any] | None:
    """``(smact.Element, smact_filter)``, or None when smact cannot be imported."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from smact import Element as SmactElement
            from smact.screening import smact_filter
    except Exception as exc:
        logger.info("smact is not usable (%s: %s); compositions come from pymatgen's common oxidation "
                    "states", type(exc).__name__, exc)
        return None
    return SmactElement, smact_filter


@lru_cache(maxsize=230)
def _group(number: int) -> Any:
    """PyXtal ``Group`` of a space group (building one takes about 30 ms, so they are kept)."""
    api = _pyxtal_api()
    if api is None:
        raise RuntimeError("PyXtal is not installed")
    return api[1](number)


# ----------------------------------------------------------------------------------------- compositions
@lru_cache(maxsize=1)
def anion_formers() -> frozenset[str]:
    """Elements that may carry a negative oxidation state: those with a common negative one in pymatgen."""
    return frozenset(element.symbol for element in (Element.from_Z(z) for z in range(1, _HEAVIEST_Z + 1))
                     if any(state < 0 for state in element.common_oxidation_states))


@lru_cache(maxsize=8)
def _amount_grid(n_elements: int, max_stoichiometry: int) -> np.ndarray:
    """Every tuple of ``n_elements`` amounts between 1 and ``max_stoichiometry``, one per row."""
    axes = [np.arange(1, max_stoichiometry + 1)] * n_elements
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, n_elements)


def _from_smact(elements: Sequence[str], max_stoichiometry: int) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    smact_element, smact_filter = _smact_api()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            found = smact_filter(tuple(smact_element(symbol) for symbol in elements), threshold=max_stoichiometry,
                                 oxidation_states_set=SMACT_OXIDATION_STATES)
        except Exception as exc:   # ValueError for an element without oxidation states, NameError for unknown ones
            logger.debug("smact_filter failed for %s: %s", "-".join(elements), exc)
            return []
    # smact lists states and amounts in the order of the elements it was given (the tests check this)
    return [(tuple(int(q) for q in states), tuple(int(a) for a in amounts)) for _, states, amounts in found]


def _from_pymatgen(elements: Sequence[str], max_stoichiometry: int) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    choices, electronegativity = [], []
    for symbol in elements:
        element = Element(symbol)
        states = tuple(int(q) for q in element.common_oxidation_states if q != 0)
        if not states:
            return []
        choices.append(states)
        electronegativity.append(float(element.X))
    grid = _amount_grid(len(elements), max_stoichiometry)
    found = []
    for states in itertools.product(*choices):
        cations = [x for x, q in zip(electronegativity, states) if q > 0]
        anions = [x for x, q in zip(electronegativity, states) if q < 0]
        if not cations or not anions or max(cations) > min(anions):
            continue
        for amounts in grid[grid @ np.array(states) == 0]:
            found.append((states, tuple(int(a) for a in amounts)))
    return found


def charge_balanced_compositions(elements: tuple[str, ...], max_stoichiometry: int = MAX_STOICHIOMETRY,
                                 use_smact: bool = True) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
    """Charge-neutral formula units of the given elements as sorted ``(oxidation states, amounts)`` pairs.

    Every element has one oxidation state, at least one is positive and one negative, negative ones occur
    only on :func:`anion_formers`, every cation is at most as electronegative as every anion, the amounts
    lie between 1 and ``max_stoichiometry`` and have no common divisor. ``use_smact`` selects
    ``smact_filter`` with the ICSD oxidation states; when it is False or smact is missing, pymatgen's
    (much shorter) lists of common oxidation states are used. Four elements can have more than 20,000
    such formula units and take a second; the result is not cached, because a random draw of elements
    is rarely repeated.
    """
    formers = anion_formers()
    if len(elements) < 2 or len(set(elements)) != len(elements) or not formers.intersection(elements):
        return ()
    if use_smact and _smact_api() is not None:
        found = _from_smact(elements, max_stoichiometry)
    else:
        found = _from_pymatgen(elements, max_stoichiometry)
    kept = {(states, amounts) for states, amounts in found
            if min(states) < 0 < max(states) and math.gcd(*amounts) == 1 and max(amounts) <= max_stoichiometry
            and all(state > 0 or symbol in formers for symbol, state in zip(elements, states))}
    return tuple(sorted(kept))


# -------------------------------------------------------------------------------------- PyXtal and time
def _structure_fields(elements: Sequence[str], counts: Sequence[int], spacegroup: int, seed: int,
                      t_factor: float) -> dict[str, Any]:
    """Run PyXtal once. Returns lattice rows, species and fractional coordinates; raises on failure."""
    api = _pyxtal_api()
    if api is None:
        raise RuntimeError("PyXtal is not installed")
    crystal = api[0]()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        crystal.from_random(3, int(spacegroup), list(elements), [int(c) for c in counts], conventional=False,
                            t_factor=float(t_factor), random_state=int(seed))
        if not crystal.valid:
            raise RuntimeError("PyXtal returned an invalid structure")
        structure = crystal.to_pymatgen()
    return {"lattice": structure.lattice.matrix.tolist(),
            "species": [site.specie.symbol for site in structure],
            "frac_coords": structure.frac_coords.tolist()}


def _alarm_usable() -> bool:
    """Whether a SIGALRM time limit can be armed here (POSIX, main thread)."""
    return (hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")
            and threading.current_thread() is threading.main_thread())


def _call_with_alarm(function: Callable[[], Any], seconds: float) -> Any:
    """``function()`` with a hard time limit; raises ``_Deadline`` when it is exceeded.

    The alarm repeats every second after the limit, in case the first one is swallowed by a bare
    ``except`` inside the library. A timer and handler that were active before the call are restored.
    """
    def on_alarm(signum: int, frame: Any) -> None:
        raise _Deadline()

    started = time.monotonic()
    previous_handler = signal.getsignal(signal.SIGALRM)
    if previous_handler is None:   # a handler that was not installed from Python cannot be put back
        previous_handler = signal.SIG_DFL
    previous_delay, previous_interval = signal.getitimer(signal.ITIMER_REAL)
    try:   # armed inside the block: an alarm that fires at once must still pass through the clean-up
        signal.signal(signal.SIGALRM, on_alarm)
        signal.setitimer(signal.ITIMER_REAL, seconds, _ALARM_REPEAT)
        return function()
    finally:
        while True:   # an alarm that fires during the clean-up must not leave our handler installed
            try:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
                signal.signal(signal.SIGALRM, previous_handler)
                if previous_delay > 0:
                    remaining = max(previous_delay - (time.monotonic() - started), 1e-3)
                    signal.setitimer(signal.ITIMER_REAL, remaining, previous_interval)
                break
            except _Deadline:
                continue


def _run_limited(arguments: Sequence[Any], seconds: float) -> dict[str, Any]:
    """One PyXtal run under the SIGALRM limit where that can be armed, else without a limit."""
    if _alarm_usable():
        return _call_with_alarm(lambda: _structure_fields(*arguments), seconds)
    return _structure_fields(*arguments)


def _child_main(arguments: Sequence[Any], seconds: float) -> None:
    """Entry point of the child process: one limited PyXtal run, answered as one marked JSON line on stdout."""
    try:
        result: dict[str, Any] = {"ok": True, "fields": _run_limited(arguments, seconds)}
    except _Deadline:
        result = {"ok": False, "timeout": True}
    except Exception as exc:
        result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    sys.stdout.write(_CHILD_MARKER + json.dumps(result) + "\n")


def _call_in_child(arguments: Sequence[Any], seconds: float) -> dict[str, Any]:
    """The same PyXtal run in a child interpreter, for callers that cannot arm the alarm themselves.

    The child applies the limit to the generation alone, so the outcome does not depend on how long its
    imports take; the parent kills it ``_CHILD_STARTUP`` seconds after the limit if it has not answered
    (which is also the only limit on a platform without ``SIGALRM``).
    """
    source_root = str(Path(__file__).resolve().parents[2])   # the directory that holds the umgen package
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, [source_root, environment.get("PYTHONPATH")]))
    command = [sys.executable, "-c", _CHILD_CODE, json.dumps(list(arguments)), repr(float(seconds))]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=seconds + _CHILD_STARTUP,
                              check=False, env=environment)
    except subprocess.TimeoutExpired:
        raise _Deadline() from None
    for line in reversed(done.stdout.splitlines()):
        if line.startswith(_CHILD_MARKER):
            result = json.loads(line[len(_CHILD_MARKER):])
            if result.get("ok"):
                return result["fields"]
            if result.get("timeout"):
                raise _Deadline()
            raise RuntimeError(result.get("error", "PyXtal failed in the child process"))
    raise RuntimeError(f"the PyXtal child process gave no result (exit code {done.returncode})")


# --------------------------------------------------------------------------------------------- the arm
class DeNovoGenerator:
    """Random symmetric structures from PyXtal for random charge-balanced compositions.

    ``available`` is False when PyXtal cannot be imported (or the settings leave fewer than two elements);
    ``sample`` then returns None without touching the random generator. ``sample`` makes one attempt,
    which is one PyXtal generation after up to ``max_tries`` draws of a request that passes the cheap
    pre-checks. ``stats`` counts the outcomes: ``ok``; ``unavailable``; ``no_request`` (no compatible
    composition, cell content and space group within ``max_tries``); ``timeout``; ``generation_failed``
    (PyXtal raised or returned an invalid structure); ``wrong_composition``; ``too_many_sites``; ``error``.
    A timeout depends on the speed of the machine, so a seeded run can differ in that one candidate; the
    caller's generator advances by the same amount either way, so the candidates that follow do not change.

    Candidate fields: no template, prototype, substitution or ``log_prob``; ``oxidation_states`` are the
    ones under which the composition is charge neutral; ``meta`` has ``spacegroup_requested``,
    ``spacegroup_generated`` (found in the result at 0.1 A; PyXtal often lands in a supergroup of the
    request), ``formula_units`` (requested per primitive cell), ``pyxtal_seed``, ``t_factor`` and
    ``composition_source`` (``"smact_icsd24"`` or ``"pymatgen_common"``).
    """

    name = "denovo"
    _LOUD_ERRORS = 5   # unexpected errors reported at warning level before the log goes quiet

    def __init__(self, exclude_elements: Iterable[str] = DEFAULT_EXCLUDED_ELEMENTS, max_sites: int = MAX_SITES,
                 max_elements: int = 5, *, timeout: float = DEFAULT_TIMEOUT, t_factor: float = T_FACTOR,
                 max_stoichiometry: int = MAX_STOICHIOMETRY, max_tries: int = 30, use_smact: bool = True) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.exclude = frozenset(exclude_elements)
        self.max_sites = int(max_sites)
        self.max_elements = int(max_elements)
        self.timeout = float(timeout)
        self.t_factor = float(t_factor)
        self.max_stoichiometry = int(max_stoichiometry)
        self.max_tries = int(max_tries)
        self.use_smact = bool(use_smact)
        self.stats: Counter[str] = Counter()
        self.elements: tuple[str, ...] = tuple(
            element.symbol for element in (Element.from_Z(z) for z in range(1, _HEAVIEST_Z + 1))
            if not element.is_noble_gas and element.symbol not in self.exclude)
        sizes = [n for n in sorted(ELEMENT_COUNT_WEIGHTS) if n <= min(self.max_elements, len(self.elements))]
        weights = np.array([ELEMENT_COUNT_WEIGHTS[n] for n in sizes], dtype=float)
        self._sizes = sizes
        self._size_probabilities = weights / weights.sum() if sizes else weights

    @property
    def available(self) -> bool:
        """True when PyXtal can be imported and the settings leave at least two elements to combine."""
        return bool(self._sizes) and _pyxtal_api() is not None

    @property
    def composition_source(self) -> str:
        return "smact_icsd24" if self.use_smact and _smact_api() is not None else "pymatgen_common"

    def sample(self, rng: np.random.Generator) -> Candidate | None:
        """One attempt; never raises (an unexpected error is logged and counted as ``"error"``)."""
        try:
            candidate, outcome = self._attempt(rng)
        except Exception as exc:
            level = logging.WARNING if self.stats["error"] < self._LOUD_ERRORS else logging.DEBUG
            logger.log(level, "de novo arm attempt failed: %s: %s", type(exc).__name__, exc)
            candidate, outcome = None, "error"
        self.stats[outcome] += 1
        return candidate

    # ------------------------------------------------------------------------------------------ pieces
    def _request(self, rng: np.random.Generator) -> dict[str, Any] | None:
        """One draw of elements, composition, formula units and space group; None when they do not fit."""
        size = self._sizes[int(rng.choice(len(self._sizes), p=self._size_probabilities))]
        picks = sorted(int(i) for i in rng.choice(len(self.elements), size=size, replace=False))
        elements = tuple(self.elements[i] for i in picks)
        compositions = charge_balanced_compositions(elements, self.max_stoichiometry, self.use_smact)
        if not compositions:
            return None
        # Small formula units are favoured: the weight falls with the square of the atoms per formula unit.
        weights = np.array([1.0 / sum(amounts) ** 2 for _, amounts in compositions])
        states, amounts = compositions[int(rng.choice(len(compositions), p=weights / weights.sum()))]
        units = [z for z in FORMULA_UNITS if z * sum(amounts) <= self.max_sites]
        if not units:
            return None
        formula_units = units[int(rng.integers(len(units)))]
        spacegroup = int(rng.integers(1, 231))
        counts = [formula_units * amount for amount in amounts]
        group = _group(spacegroup)
        compatible, _ = group.check_compatible([count * group.cellsize() for count in counts])
        if not compatible:
            return None
        return {"elements": elements, "states": states, "amounts": amounts, "counts": counts,
                "formula_units": formula_units, "spacegroup": spacegroup}

    def _generate(self, request: dict[str, Any], seed: int) -> Structure:
        """Run PyXtal under the time limit. Raises ``_Deadline`` on a timeout and ``Exception`` on failure."""
        arguments = (list(request["elements"]), list(request["counts"]), request["spacegroup"], seed, self.t_factor)
        if _alarm_usable():
            fields = _run_limited(arguments, self.timeout)
        else:
            fields = _call_in_child(arguments, self.timeout)
        return Structure(Lattice(fields["lattice"]), fields["species"], fields["frac_coords"],
                         coords_are_cartesian=False)

    # ----------------------------------------------------------------------------------------- attempt
    def _attempt(self, rng: np.random.Generator) -> tuple[Candidate | None, str]:
        if not self.available:
            return None, "unavailable"
        request = None
        for _ in range(self.max_tries):
            request = self._request(rng)
            if request is not None:
                break
        if request is None:
            return None, "no_request"
        # Everything after the request is seeded by this one number, so the caller's generator ends in the
        # same state whether PyXtal succeeds, fails or runs out of time (which depends on the machine).
        seed = int(rng.integers(0, _SEED_RANGE))
        try:
            structure = self._generate(request, seed)
        except _Deadline:
            logger.debug("de novo arm: PyXtal exceeded %.0f s for %s in space group %d", self.timeout,
                         request["elements"], request["spacegroup"])
            return None, "timeout"
        except Exception as exc:
            logger.debug("de novo arm: PyXtal failed for %s in space group %d: %s", request["elements"],
                         request["spacegroup"], exc)
            return None, "generation_failed"

        wanted = Composition(dict(zip(request["elements"], request["amounts"]))).reduced_formula
        if structure.composition.reduced_formula != wanted:
            return None, "wrong_composition"
        candidate = build_candidate(
            self.name, structure, np.random.default_rng(seed), max_sites=self.max_sites,
            oxidation_states=dict(zip(request["elements"], request["states"])),
            meta={"spacegroup_requested": request["spacegroup"], "formula_units": request["formula_units"],
                  "pyxtal_seed": seed, "t_factor": self.t_factor, "composition_source": self.composition_source},
        )
        if candidate is None:
            return None, "too_many_sites"
        candidate.meta["spacegroup_generated"] = spacegroup_number(candidate.structure)
        return candidate, "ok"
