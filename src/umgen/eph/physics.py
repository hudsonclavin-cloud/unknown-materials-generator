"""Electron-phonon coupling quantities and the critical temperature formulas, with readers for DFPT output.

Ported from the RT-SuperConductor project (scripts/epw_diagnostics.py, scripts/phonon_chain_report.py,
scripts/ingest_dft_results.py) and checked against the Alexandria PBEsol phonon release. Two things differ
from that code, both on purpose:

1. **Two Tc formulas, named by what they compute.** RT-SuperConductor's ``allen_dynes`` and EPW's printed
   "Allen-Dynes Tc" are the McMillan equation with the Allen-Dynes prefactor omega_log / 1.2. Alexandria
   calls that one "McMillan" and reports, as "Allen-Dynes", the same equation times the strong-coupling
   and shape factors f1 * f2 (Allen and Dynes 1975, eq. 34). Both are reproduced here to 0.004 K over 2,331
   values of the release. The factors grow with lambda: about 6 % at lambda = 0.84, 30 to 80 % above
   lambda = 2. :func:`tc_modified_mcmillan` is the first, :func:`tc_allen_dynes` the second.
2. **The a2F integrals start at 1 meV, with the trapezoid rule.** lambda = 2 * integral a2F(w) / w dw
   divides by w, so noise near zero frequency is amplified. With the 0.2 meV cut-off of the original, one
   of 125 Alexandria spectra came out 94 % off the release's own lambda; at 1 meV the worst is 7 % and the
   median 0.02 %. The share of lambda the cut leaves out is reported, so a spectrum where it matters shows.

Units: frequencies in meV unless a name says otherwise; temperatures in K.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np

MEV_PER_KELVIN = 0.0861733326            # Boltzmann constant in meV/K
RY_TO_MEV = 13605.693122994
RY_TO_KELVIN = RY_TO_MEV / MEV_PER_KELVIN
THZ_TO_MEV = 4.135667696
CM1_TO_MEV = 0.12398419843
AMU_KG, HBAR_JS, EV_J = 1.66053907e-27, 1.054571817e-34, 1.602176634e-19

#: Values of the Coulomb pseudopotential reported side by side; 0.10 is Alexandria's and RT-SuperConductor's
#: usual choice, 0.13 their conservative one.
MU_STAR_VALUES = (0.10, 0.13)


# ---------------------------------------------------------------------------
# Critical temperature


def tc_modified_mcmillan(lam: float, omega_log_k: float, mu_star: float = 0.10) -> float:
    """McMillan's equation with the Allen-Dynes prefactor (K).

    Tc = omega_log / 1.2 * exp(-1.04 (1 + lambda) / (lambda - mu* (1 + 0.62 lambda))).
    This is what EPW prints as "Allen-Dynes Tc", what RT-SuperConductor's chain report calls Allen-Dynes, and
    what Alexandria lists as "TcMcMillan". Returns 0 where the denominator is not positive (no pairing).
    """
    if not (lam > 0 and omega_log_k > 0):
        return 0.0
    denominator = lam - mu_star * (1.0 + 0.62 * lam)
    if denominator <= 0:
        return 0.0
    return omega_log_k / 1.2 * math.exp(-1.04 * (1.0 + lam) / denominator)


def strong_coupling_factors(lam: float, omega_log_k: float, omega_2_k: float | None,
                            mu_star: float = 0.10) -> tuple[float, float]:
    """Allen and Dynes' f1 (strong coupling) and f2 (shape of a2F); f2 = 1 when omega_2 is unknown.

    f1 = [1 + (lambda / L1)^(3/2)]^(1/3), L1 = 2.46 (1 + 3.8 mu*)
    f2 = 1 + (omega_2 / omega_log - 1) lambda^2 / (lambda^2 + L2^2), L2 = 1.82 (1 + 6.3 mu*) omega_2 / omega_log
    omega_2 >= omega_log always (a power mean is at least the geometric mean), so f2 >= 1.
    """
    if lam <= 0:
        return 1.0, 1.0
    f1 = (1.0 + (lam / (2.46 * (1.0 + 3.8 * mu_star))) ** 1.5) ** (1.0 / 3.0)
    if not omega_2_k or not omega_log_k or omega_log_k <= 0:
        return f1, 1.0
    ratio = omega_2_k / omega_log_k
    l2 = 1.82 * (1.0 + 6.3 * mu_star) * ratio
    return f1, 1.0 + (ratio - 1.0) * lam * lam / (lam * lam + l2 * l2)


def tc_allen_dynes(lam: float, omega_log_k: float, omega_2_k: float | None = None, mu_star: float = 0.10) -> float:
    """The full Allen-Dynes equation (K): the modified McMillan Tc times f1 * f2.

    This is Alexandria's "TcAllenDynes", the target the RT-SuperConductor structure network was trained on.
    Without omega_2 only f1 is applied, which is a lower bound of the full value.
    """
    f1, f2 = strong_coupling_factors(lam, omega_log_k, omega_2_k, mu_star)
    return f1 * f2 * tc_modified_mcmillan(lam, omega_log_k, mu_star)


def tc_table(lam: float, omega_log_k: float, omega_2_k: float | None = None,
             mu_stars: Sequence[float] = MU_STAR_VALUES) -> dict[str, float]:
    """Both formulas at each mu*, rounded, keyed like ``tc_allen_dynes_mu010``."""
    out: dict[str, float] = {}
    for mu in mu_stars:
        tag = f"mu{round(mu * 100):03d}"
        out[f"tc_allen_dynes_{tag}"] = round(tc_allen_dynes(lam, omega_log_k, omega_2_k, mu), 3)
        out[f"tc_modified_mcmillan_{tag}"] = round(tc_modified_mcmillan(lam, omega_log_k, mu), 3)
    return out


# ---------------------------------------------------------------------------
# Moments of the Eliashberg function


def a2f_moments(omega_mev: Sequence[float], a2f: Sequence[float], lowest_mev: float = 1.0,
                mass_amu: float | None = None) -> dict[str, float]:
    """lambda, omega_log, omega_1, omega_2 and diagnostics from an Eliashberg function a2F(omega).

    All averages use the weight 2 a2F(w) / w that defines lambda:
        lambda    = 2 integral a2F(w) / w dw
        omega_log = exp(2 / lambda integral ln(w) a2F(w) / w dw)
        omega_2   = sqrt(2 / lambda integral w a2F(w) dw)
    Frequencies at or below ``lowest_mev`` are left out (see the module notes); ``lambda_share_below_cut``
    estimates what they would add, from the trapezoid over the points that are there.
    """
    w = np.asarray(omega_mev, dtype=float)
    f = np.asarray(a2f, dtype=float)
    order = np.argsort(w)
    w, f = w[order], f[order]
    keep = w > lowest_mev
    if keep.sum() < 3:
        raise ValueError("fewer than three frequencies above the cut-off")
    wk, fk = w[keep], f[keep]
    weight = 2.0 * fk / wk
    lam = float(np.trapezoid(weight, wk))
    if lam <= 0:
        raise ValueError("the Eliashberg function integrates to zero or less")
    log_avg = math.exp(float(np.trapezoid(weight * np.log(wk), wk)) / lam)
    first = float(np.trapezoid(weight * wk, wk)) / lam
    second = math.sqrt(float(np.trapezoid(weight * wk * wk, wk)) / lam)
    low = (w > 0) & ~keep
    below = float(np.trapezoid(2.0 * f[low] / w[low], w[low])) if low.sum() >= 2 else 0.0
    cumulative = np.concatenate([[0.0], np.cumsum(0.5 * (weight[1:] + weight[:-1]) * np.diff(wk))])
    out = {"lambda": lam, "omega_log_k": log_avg / MEV_PER_KELVIN, "omega_1_k": first / MEV_PER_KELVIN,
           "omega_2_k": second / MEV_PER_KELVIN, "omega_log_mev": log_avg,
           "half_of_lambda_below_mev": float(wk[min(int(np.searchsorted(cumulative, lam / 2.0)), len(wk) - 1)]),
           "highest_frequency_mev": float(wk[fk > 1e-4 * fk.max()].max()) if fk.max() > 0 else float(wk.max()),
           "lambda_share_below_cut": max(below, 0.0) / (lam + max(below, 0.0)),
           "lowest_mev": lowest_mev}
    if mass_amu:
        out["eta_ev_per_a2"] = eta_ev_per_a2(lam, out["omega_2_k"], mass_amu)
    return out


def eta_ev_per_a2(lam: float, omega_2_k: float, mass_amu: float) -> float:
    """Hopfield-type eta = M <omega^2> lambda in eV per square angstrom.

    It depends on the electrons and how strongly they couple, not on how stiff the lattice is, so comparing
    it with a published value separates a wrong lambda from a wrong phonon spectrum.
    """
    angular = omega_2_k * MEV_PER_KELVIN * 1e-3 * EV_J / HBAR_JS
    return float(mass_amu * AMU_KG * angular ** 2 * lam / EV_J * 1e-20)


# ---------------------------------------------------------------------------
# Readers


def read_epw_a2f(path: Path | str, column: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """(frequency in meV, a2F) from an EPW ``<prefix>.a2f`` file; ``column`` picks the phonon smearing."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.lstrip().startswith("Integrated"):
            break
        parts = line.split()
        if len(parts) > column:
            try:
                rows.append((float(parts[0]), float(parts[column])))
            except ValueError:
                continue
    if len(rows) < 10:
        raise ValueError(f"{path} does not look like an EPW a2f file")
    data = np.array(rows)
    return data[:, 0], data[:, 1]


_LAMBDA_ROW = re.compile(r"Broadening\s+([\d.]+)\s+lambda\s+([-\d.]+)\s+dos\(Ef\)\s*([-\d.]+)\s+omega_ln \[K\]\s+([-\d.]+)")


def read_qe_lambda_table(text: str) -> list[dict[str, float]]:
    """matdyn.x's ``lambda`` file (``la2F = .true.``): lambda, DOS at E_F and omega_log for each broadening."""
    return [{"broadening_ry": float(m.group(1)), "lambda": float(m.group(2)), "dos_ef": float(m.group(3)),
             "omega_log_k": float(m.group(4))} for m in _LAMBDA_ROW.finditer(text)]


def headline_row(table: list[dict[str, float]], broadening_ry: float = 0.030) -> dict[str, Any] | None:
    """The row nearest a chosen electronic broadening, with the spread of lambda over all of them.

    0.030 Ry is Alexandria's headline and so the surrogate's scale; RT-SuperConductor's chain report uses
    0.020 Ry. lambda typically falls by 10 to 25 % from the smallest broadening to the largest, which is why
    the spread is kept: a value that moves a lot with broadening is not converged in k.
    """
    if not table:
        return None
    row = dict(min(table, key=lambda r: abs(r["broadening_ry"] - broadening_ry)))
    lambdas = [r["lambda"] for r in table]
    row["lambda_range_over_broadenings"] = [min(lambdas), max(lambdas)]
    return row


_FLOAT = r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[EeDd][-+]?\d+)?"
_EPW_LAMBDA = re.compile(rf"Electron-phonon coupling strength\s*=\s*({_FLOAT})", re.I)
_EPW_WLOG = re.compile(rf"Estimated w_log\s*=\s*({_FLOAT})\s*(meV|eV|K)\b", re.I)
_EPW_LOGAVG_RY = re.compile(rf"\blogavg\s*=\s*({_FLOAT})", re.I)
_EPW_A2F_LAMBDA = re.compile(rf"^\s*lambda\s*:\s*({_FLOAT})", re.M)


def _num(text: str) -> float:
    return float(text.replace("D", "E").replace("d", "e"))


def read_epw_summary(text: str) -> dict[str, float | None]:
    """lambda and omega_log (K) from an EPW standard output, as RT-SuperConductor's ingest reads them.

    Prefers EPW's summary lines ("Electron-phonon coupling strength", "Estimated w_log"); an a2F-only run
    prints "lambda :" and "logavg =" in rydberg instead.
    """
    lam_match = _EPW_LAMBDA.search(text) or _EPW_A2F_LAMBDA.search(text)
    lam = _num(lam_match.group(1)) if lam_match else None
    omega = None
    wlog = _EPW_WLOG.search(text)
    if wlog:
        to_k = {"k": 1.0, "mev": 1.0 / MEV_PER_KELVIN, "ev": 1000.0 / MEV_PER_KELVIN}
        omega = _num(wlog.group(1)) * to_k[wlog.group(2).lower()]
    else:
        logavg = _EPW_LOGAVG_RY.search(text)
        if logavg:
            omega = _num(logavg.group(1)) * RY_TO_KELVIN
    return {"lambda": lam, "omega_log_k": omega}
