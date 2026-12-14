"""Electron-phonon coupling (umgen.eph): formulas against real Alexandria and EPW numbers, readers on real output
formats, the descriptors, the Quantum ESPRESSO hand-off and the estimate on a stand-in model (no network)."""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from umgen.eph import alexandria, features, model, physics, qe
from umgen.types import Candidate

FIXTURE = Path(__file__).parent / "data" / "eph" / "alexandria_a2f_sample.json.gz"


@pytest.fixture(scope="module")
def spectra():
    return json.loads(gzip.open(FIXTURE, "rt", encoding="utf-8").read())["entries"]


# ---------------------------------------------------------------------------
# Tc formulas


def test_tc_formulas_reproduce_alexandria_at_every_mu(spectra):
    """Alexandria's TcMcMillan is the modified McMillan equation, its TcAllenDynes the full one with f1 f2."""
    for e in spectra:
        for mu, mcm, ad in zip(e["mustr"], e["tc_mcmillan"], e["tc_allen_dynes"]):
            if mcm is None or ad is None:
                continue
            assert physics.tc_modified_mcmillan(e["lambda"], e["wlog_k"], mu) == pytest.approx(mcm, abs=6e-3)
            assert physics.tc_allen_dynes(e["lambda"], e["wlog_k"], e["w2_k"], mu) == pytest.approx(ad, abs=6e-3)


def test_tc_reproduces_epw_allen_dynes_for_lead():
    """EPW 5.x a2F-mode output for Pb (RT-SuperConductor fixture): lambda 0.5232564, logavg 0.0003531 Ry."""
    text = "     lambda :    0.5232564\n     logavg =    0.0003531 l_a2f =    0.5232946\n"
    got = physics.read_epw_summary(text)
    assert got["lambda"] == pytest.approx(0.5232564)
    assert got["omega_log_k"] == pytest.approx(0.0003531 * 157887.512, rel=1e-6)
    tc = physics.tc_modified_mcmillan(got["lambda"], got["omega_log_k"], 0.10)
    assert tc == pytest.approx(0.806700595152, rel=1e-3)


def test_read_epw_summary_prefers_summary_lines_and_converts_units():
    text = ("     Electron-phonon coupling strength =    0.8714948\n"
            "     Estimated w_log =  61.4704 meV\n")
    got = physics.read_epw_summary(text)
    assert got["lambda"] == pytest.approx(0.8714948)
    assert got["omega_log_k"] == pytest.approx(61.4704 / physics.MEV_PER_KELVIN)
    assert physics.read_epw_summary("nothing here") == {"lambda": None, "omega_log_k": None}


def test_allen_dynes_is_above_mcmillan_and_the_gap_grows_with_lambda():
    """The two definitions RT-SuperConductor mixes: about 6 % apart at lambda 0.84, far apart in strong coupling."""
    weak = physics.tc_allen_dynes(0.84, 300, 450) / physics.tc_modified_mcmillan(0.84, 300)
    strong = physics.tc_allen_dynes(2.5, 300, 900) / physics.tc_modified_mcmillan(2.5, 300)
    assert 1.03 < weak < 1.10
    assert strong > 1.3
    assert physics.tc_allen_dynes(0.84, 300) <= physics.tc_allen_dynes(0.84, 300, 450)  # f2 >= 1


def test_no_pairing_gives_zero():
    assert physics.tc_modified_mcmillan(0.1, 300, 0.13) == 0.0
    assert physics.tc_allen_dynes(0.0, 300, 400) == 0.0
    assert physics.tc_modified_mcmillan(0.5, 0.0) == 0.0


def test_tc_table_keys():
    t = physics.tc_table(1.0, 200.0, 300.0)
    assert set(t) == {"tc_allen_dynes_mu010", "tc_modified_mcmillan_mu010", "tc_allen_dynes_mu013",
                      "tc_modified_mcmillan_mu013"}
    assert t["tc_allen_dynes_mu010"] > t["tc_allen_dynes_mu013"]


# ---------------------------------------------------------------------------
# Moments


def test_moments_match_alexandria_headline(spectra):
    for e in spectra:
        w = np.array(e["freqs_ry"]) * physics.RY_TO_MEV
        m = physics.a2f_moments(w, e["a2f"])
        tol = 0.05 if m["lambda_share_below_cut"] > 0.02 else 0.002
        assert m["lambda"] == pytest.approx(e["lambda"], rel=tol)
        assert m["omega_log_k"] == pytest.approx(e["wlog_k"], rel=tol)
        assert m["omega_2_k"] == pytest.approx(e["w2_k"], rel=tol)
        assert m["omega_log_k"] <= m["omega_1_k"] <= m["omega_2_k"]


def test_moments_of_an_einstein_spectrum_are_analytic():
    """A narrow peak at w0 with weight lambda w0 / 2 gives lambda, and omega_log = omega_2 = w0."""
    w0, lam, width = 20.0, 0.8, 0.2
    w = np.linspace(0.05, 60, 60000)
    peak = np.exp(-0.5 * ((w - w0) / width) ** 2) / (width * math.sqrt(2 * math.pi))
    m = physics.a2f_moments(w, lam * w0 / 2 * peak, lowest_mev=1.0)
    assert m["lambda"] == pytest.approx(lam, rel=1e-3)
    assert m["omega_log_mev"] == pytest.approx(w0, rel=1e-3)
    assert m["omega_2_k"] * physics.MEV_PER_KELVIN == pytest.approx(w0, rel=1e-3)
    assert m["half_of_lambda_below_mev"] == pytest.approx(w0, abs=0.2)


def test_moments_cut_reports_low_frequency_share():
    """A soft-mode tail below the cut-off is reported, not silently counted or dropped."""
    w = np.linspace(0.01, 40, 4000)
    a2f = 0.4 * np.exp(-0.5 * ((w - 15) / 3) ** 2) + 0.02 * (w < 1.0)
    m = physics.a2f_moments(w, a2f, lowest_mev=1.0)
    assert m["lambda_share_below_cut"] > 0.05


def test_moments_refuse_empty_spectra():
    with pytest.raises(ValueError):
        physics.a2f_moments([0.1, 0.2, 0.5], [1, 1, 1])
    with pytest.raises(ValueError):
        physics.a2f_moments(np.linspace(2, 30, 50), np.zeros(50))


def test_eta_is_positive_and_scales_with_mass():
    a = physics.eta_ev_per_a2(1.0, 300.0, 10.0)
    assert a > 0 and physics.eta_ev_per_a2(1.0, 300.0, 20.0) == pytest.approx(2 * a)


def test_read_epw_a2f_file(tmp_path):
    path = tmp_path / "pb.a2f"
    rows = ["# Frequency [meV] Eliashberg function a2F (per both spin)"]
    for x in np.linspace(0.5, 10, 50):
        rows.append(f"{x:12.6f} {0.3 * math.exp(-((x - 4) / 1.5) ** 2):12.6f} {0.25:12.6f}")
    rows.append("Integrated el-ph coupling")
    path.write_text("\n".join(rows) + "\n")
    omega, f = physics.read_epw_a2f(path)
    assert len(omega) == 50 and f[0] == pytest.approx(0.3 * math.exp(-((0.5 - 4) / 1.5) ** 2), abs=1e-6)
    omega2, f2 = physics.read_epw_a2f(path, column=2)
    assert np.allclose(f2, 0.25) and np.allclose(omega2, omega)


# ---------------------------------------------------------------------------
# matdyn's lambda file


LAMBDA_FILE = """
  Electron-phonon coupling constant, lambda

 Broadening   0.0150 lambda       2.8010 dos(Ef) 24.8488 omega_ln [K]     79.7752
 Broadening   0.0200 lambda       2.6031 dos(Ef) 23.5174 omega_ln [K]     80.6585
 Broadening   0.0250 lambda       2.4204 dos(Ef) 22.8094 omega_ln [K]     81.6900
 Broadening   0.0300 lambda       2.2650 dos(Ef) 22.1001 omega_ln [K]     82.8000
"""


def test_lambda_table_reads_matdyn_format_and_picks_headline():
    rows = physics.read_qe_lambda_table(LAMBDA_FILE)
    assert len(rows) == 4
    assert rows[1] == {"broadening_ry": 0.02, "lambda": 2.6031, "dos_ef": 23.5174, "omega_log_k": 80.6585}
    head = physics.headline_row(rows)
    assert head["broadening_ry"] == 0.03 and head["lambda_range_over_broadenings"] == [2.265, 2.801]
    assert physics.headline_row(rows, 0.020)["lambda"] == 2.6031
    assert physics.headline_row([]) is None


# ---------------------------------------------------------------------------
# Alexandria entries


def _entry():
    grid = [round(0.02 * i, 2) for i in range(20)]
    s = Structure(Lattice.cubic(3.0), ["Nb"], [[0, 0, 0]])
    return {"data": {"mat_id": "agm-test", "formula": "Nb", "nsites": 1, "fermi_level": 5.0, "imag": False,
                     "tc": {"lambda": 1.1, "wlog[K]": 150.0, "w2av[K]": 210.0, "mustr": grid,
                            "TcMcMillan": [10 - 0.1 * i for i in range(20)],
                            "TcAllenDynes": [11 - 0.1 * i for i in range(20)],
                            "TcEliashberg": [None] * 20},
                     "broadening": {"Broadening_0.0050": {"lambda": 1.3, "dos(Ef)": 2.0, "omega_ln_[K]": 140.0},
                                    "Broadening_0.0300": {"lambda": 1.1, "dos(Ef)": 1.8, "omega_ln_[K]": 150.0}}},
            "structure": s.as_dict()}


def test_at_mu_interpolates_and_handles_missing():
    grid = [0.0, 0.1, 0.2]
    assert alexandria.at_mu([3.0, 2.0, 1.0], grid, 0.13) == pytest.approx(1.7)
    assert alexandria.at_mu(None, grid, 0.1) is None
    assert alexandria.at_mu([None, None, None], grid, 0.1) is None


def test_reduce_entry_keeps_coupling_and_structure():
    row = alexandria.reduce_entry(_entry())
    assert row["mat_id"] == "agm-test" and row["lambda"] == 1.1 and row["wlog_k"] == 150.0 and row["w2_k"] == 210.0
    assert row["tc_allen_dynes_mu010"] == pytest.approx(10.5)
    assert row["tc_mcmillan_mu013"] == pytest.approx(10 - 0.1 * 6.5)
    assert row["structure"]["species"] == ["Nb"] and len(row["structure"]["lattice"]) == 3
    assert not row["imag"]


# ---------------------------------------------------------------------------
# Split and descriptors


def test_split_matches_rt_superconductor():
    """RT-SuperConductor hashes the sorted element symbols joined by commas; the same sets must land the same."""
    import hashlib

    for elements in ("B,Mg", "Nb", "H,La", "Ga,Ni,Zr", "Ir,Re"):
        u = int(hashlib.sha256(elements.encode()).hexdigest()[:12], 16) / 16 ** 12
        want = "test" if u < 0.15 else "valid" if u < 0.25 else "fit"
        assert model.split_of(elements) == want
    assert model.element_set("MgB2") == "B,Mg"
    assert model.split_of(model.element_set("Mg2B4")) == model.split_of(model.element_set("MgB2"))


def _rocksalt(a="Na", b="Cl", lattice=5.64):
    return Structure.from_spacegroup("Fm-3m", Lattice.cubic(lattice), [a, b],
                                     [[0, 0, 0], [0.5, 0.5, 0.5]]).get_primitive_structure()


def test_features_shape_and_simple_values():
    s = _rocksalt()
    x = features.features(s)
    names = features.all_names()
    assert x.shape == (len(names),) and len(names) == 106 and np.all(np.isfinite(x))
    v = dict(zip(names, x))
    assert v["n_elements"] == 2 and v["nsites"] == 2
    assert v["coordination_mean"] == pytest.approx(6.0)
    assert v["nn_min"] == pytest.approx(5.64 / 2, rel=1e-3)
    assert v["frac_anion_formers"] == pytest.approx(0.5)
    assert v["spacegroup"] == 225


def test_composition_features_are_the_first_block():
    s = _rocksalt()
    n = len(features.composition_names())
    assert np.allclose(features.features(s)[:n], features.composition_features(s.composition))


# ---------------------------------------------------------------------------
# Estimates with a stand-in model


class _Const:
    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value)


class _Clf:
    def __init__(self, p):
        self.p = p

    def predict_proba(self, X):
        p = np.full(len(X), self.p)
        return np.column_stack([1 - p, p])


def _stand_in(p_metal, ln_lambda=math.log(1.0), ln_wlog=math.log(200.0), ln_ratio=math.log(1.5), tc=None):
    lam, wlog = math.exp(ln_lambda), math.exp(ln_wlog)
    tc = physics.tc_allen_dynes(lam, wlog, wlog * math.exp(ln_ratio), 0.10) if tc is None else tc
    member = [_Const(ln_lambda), _Const(ln_wlog), _Const(ln_ratio), _Const(math.log1p(tc))]
    surrogate = model.CouplingSurrogate(members=[member, member], feature_names=features.all_names(),
                                        halfwidth=[0.2, 0.2, 0.2, 0.5], spread_p90=0.3, max_nsites=20,
                                        element_rows={"Na": 500, "Cl": 500})
    return surrogate, model.MetalGate(model=_Clf(p_metal))


def test_estimate_metal_with_consistent_parts(monkeypatch):
    monkeypatch.setattr(model, "_load", lambda _: _stand_in(0.9))
    out = model.estimate([_rocksalt()], Path("."), [True])
    e = out[0]
    assert e["applicable"] and e["p_metal"] == 0.9 and e["lambda"] == 1.0 and e["omega_log_k"] == 200.0
    assert e["tc_interval_k"][0] < e["tc_k"] < e["tc_interval_k"][1]
    assert e["tc_from_parts_mu010_k"] == pytest.approx(e["tc_k"], abs=0.02)
    assert "eph_estimate_meets_rung4_bar" in e["flags"]
    assert not any(f.startswith("eph_elements_rare") for f in e["flags"])


def test_estimate_flags_insulators_rare_elements_and_disagreement(monkeypatch):
    monkeypatch.setattr(model, "_load", lambda _: _stand_in(0.1, tc=60.0))
    big = _rocksalt("K", "Br", 6.6)
    big.make_supercell([3, 2, 2])
    e = model.estimate([big], Path("."), [None])[0]
    assert not e["applicable"]
    assert "eph_insulator_expected" in e["flags"]
    assert "eph_more_sites_than_any_training_cell" in e["flags"]
    assert "eph_elements_rare_in_training:Br,K" in e["flags"]
    assert "eph_parts_disagree_with_direct_tc" in e["flags"]
    assert "eph_dynamic_stability_unchecked" not in e["flags"]  # only said of metals


def test_estimate_flags_magnetic_elements_in_metals_only(monkeypatch):
    fe = Structure(Lattice.cubic(2.87), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    monkeypatch.setattr(model, "_load", lambda _: _stand_in(0.9))
    assert "eph_magnetic_elements:Fe" in model.estimate([fe], Path("."))[0]["flags"]
    monkeypatch.setattr(model, "_load", lambda _: _stand_in(0.2))
    assert not any(f.startswith("eph_magnetic") for f in model.estimate([fe], Path("."))[0]["flags"])


def test_estimate_without_model_raises(monkeypatch):
    monkeypatch.setattr(model, "_load", lambda _: None)
    with pytest.raises(RuntimeError):
        model.estimate([_rocksalt()], Path("."))


def test_regression_metrics_on_perfect_predictions():
    Y = np.array([[math.log(0.5), math.log(300), 0.3, math.log1p(2.0)],
                  [math.log(1.5), math.log(150), 0.4, math.log1p(25.0)],
                  [math.log(0.9), math.log(200), 0.2, math.log1p(12.0)]])
    m = model.regression_metrics(Y, Y.copy(), 5.0, halfwidth=0.1)
    assert m["tc_mae_k"] == 0 and m["tc_interval_coverage"] == 1.0
    assert m["tc_mae_k_fit_median_baseline"] > 0


# ---------------------------------------------------------------------------
# Candidate round trip and pipeline


def test_candidate_round_trips_eph():
    s = _rocksalt()
    c = Candidate(cid="c1", arm="ionic", structure=s, initial_structure=s.copy())
    c.eph = {"model": "x", "p_metal": 0.7, "applicable": True, "tc_k": 3.2, "flags": ["eph_members_disagree"]}
    back = Candidate.from_dict(json.loads(json.dumps(c.to_dict())))
    assert back.eph == c.eph
    old = c.to_dict()
    old.pop("eph")
    assert Candidate.from_dict(old).eph is None


def test_estimate_coupling_skips_rejected_and_unstable(monkeypatch, tmp_path):
    from umgen import pipeline

    monkeypatch.setattr(model, "_load", lambda _: _stand_in(0.9))
    monkeypatch.setattr(model, "describe", lambda _: {"surrogate": {"model": {"version": "v"}, "test": {"rows": 3}},
                                                      "gate": {"test": {"auc": 0.9}, "label": "lbl"}})
    s = _rocksalt()
    good = Candidate(cid="a", arm="ionic", structure=s, initial_structure=s.copy())
    good.stability = {"ok": True}
    good.phonons = {"ok": True, "dynamically_stable": False}
    bad = Candidate(cid="b", arm="ionic", structure=s, initial_structure=s.copy())
    bad.stability = {"ok": True}
    bad.status = "rejected"
    out = pipeline.estimate_coupling([good, bad], tmp_path, lambda m: None)
    assert out["estimated"] == 1 and out["expected_metals"] == 1 and out["gate_test"] == {"auc": 0.9}
    assert good.eph and bad.eph is None
    assert "eph_estimate_meets_rung4_bar" not in good.eph["flags"]  # imaginary modes: no


# ---------------------------------------------------------------------------
# Quantum ESPRESSO package


def test_meshes_follow_rt_superconductor_rules():
    m = qe.meshes([[3.08, 0, 0], [-1.54, 2.667, 0], [0, 0, 3.52]])
    assert m["k"] == (15, 15, 12) and m["q"] == (5, 5, 4)   # ceil(2 pi / (a 0.15)) = 14, raised to a multiple of q
    assert all(k % q == 0 for k, q in zip(m["k"], m["q"]))
    assert m["matdyn_k"] == tuple(2 * k for k in m["k"])
    assert all(s <= k for s, k in zip(m["smoke_k"], m["k"]))


def test_write_package(tmp_path):
    pb = Structure.from_spacegroup("Fm-3m", Lattice.cubic(4.95), ["Pb"], [[0, 0, 0]])
    path = qe.write_package(tmp_path, "pb-00001", pb, {"formula": "Pb", "status": "test"},
                            precheck_failure="imaginary modes")
    names = {p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()}
    assert {"run/scf_fit.in", "run/scf.in", "run/ph.in", "run/q2r.in", "run/matdyn.in", "relax.in",
            "smoke-edits.tsv", "chain.conf", "pb-00001.cif", "package.json", "PRECHECK_FAILED.txt"} <= names
    scf = (path / "run/scf.in").read_text()
    assert "nat = 1" in scf.replace("  ", " ") or "nat=1" in scf.replace(" ", "")
    ph = (path / "run/ph.in").read_text()
    assert "electron_phonon" in ph and "interpolated" in ph
    assert "la2F" in (path / "run/matdyn.in").read_text() or "la2f" in (path / "run/matdyn.in").read_text().lower()
    meta = json.loads((path / "package.json").read_text())
    assert meta["formula"] == "Pb" and meta["status"] == "test" and meta["atoms"] == 1
    for line in (path / "smoke-edits.tsv").read_text().splitlines()[1:]:
        target, find, _ = line.split("\t")
        assert find in (path / target).read_text()
