"""Materials Project identifier conversion.

Since 2026 the API returns "AlphaID" identifiers (``mp-aaaabhvi``); papers, older tools and most
people still use the legacy form (``mp-22862``). The two are the same integer written in different
bases: the AlphaID body is the legacy number in base 26 (``a`` = 0 ... ``z`` = 25), left-padded with
``a`` to eight characters. Verified against all 154,377 ids of database version 2026.09.28.

Everything else in umgen treats ids as opaque strings and stores them in the form the API returned
(AlphaID). These helpers exist to print the familiar form for humans and to accept either form as input.
"""
from __future__ import annotations

import re

#: Largest id that the API itself still prints in legacy form (``id_format=legacy``). The 107 newer
#: materials of database version 2026.09.28 (integer value >= 3,731,878) exist only as AlphaIDs.
LAST_LEGACY_NUMBER = 3_347_425

_ALPHA_WIDTH = 8
_LEGACY = re.compile(r"^(?:(mp|mvc)-)?(\d+)$")
_ALPHA = re.compile(r"^(?:(mp|mvc)-)([a-z]{1,8})$")
_BARE_ALPHA = re.compile(r"^([a-z]{8})$")


def _alpha_to_int(body: str) -> int:
    value = 0
    for ch in body:
        value = value * 26 + (ord(ch) - 97)
    return value


def _int_to_alpha(number: int) -> str:
    digits, rest = "", number
    while rest > 0:
        rest, rem = divmod(rest, 26)
        digits = chr(97 + rem) + digits
    if len(digits) > _ALPHA_WIDTH:
        raise ValueError(f"{number} does not fit into an {_ALPHA_WIDTH}-letter AlphaID")
    return digits.rjust(_ALPHA_WIDTH, "a")


def _parse(mpid: str) -> tuple[str, int]:
    """Return (prefix, integer value) of an id in either form; raise ValueError for anything else."""
    if not isinstance(mpid, str):
        raise ValueError(f"not a Materials Project id: {mpid!r}")
    text = mpid.strip().lower()
    match = _LEGACY.match(text)
    if match:
        return match.group(1) or "mp", int(match.group(2))
    match = _ALPHA.match(text)
    if match:
        return match.group(1), _alpha_to_int(match.group(2))
    match = _BARE_ALPHA.match(text)
    if match:
        return "mp", _alpha_to_int(match.group(1))
    raise ValueError(f"not a Materials Project id: {mpid!r}")


def to_alpha(mpid: str) -> str:
    """Normalise an id to the AlphaID form the API returns.

    Accepts the spellings the API accepts: ``mp-22862``, ``22862``, ``MP-22862``, ``mp-00022862``,
    ``mp-bhvi``, ``mp-aaaabhvi`` and a bare eight-letter body. All of these give ``mp-aaaabhvi``.

    Raises:
        ValueError: the string is not a Materials Project id (for example a run-local pseudo id).
    """
    prefix, number = _parse(mpid)
    return f"{prefix}-{_int_to_alpha(number)}"


def to_legacy(mpid: str) -> str | None:
    """Legacy spelling (``mp-22862``) of an id, for display.

    Returns None when no legacy form exists: the string is not a Materials Project id, or it names
    one of the newest materials that the API only ever prints as an AlphaID. Callers that print ids
    can therefore write ``to_legacy(x) or x``.
    """
    try:
        prefix, number = _parse(mpid)
    except ValueError:
        return None
    if number > LAST_LEGACY_NUMBER:
        return None
    return f"{prefix}-{number}"
