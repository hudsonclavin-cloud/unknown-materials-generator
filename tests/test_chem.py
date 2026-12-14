"""Offline tests of umgen.chem and umgen.volume on real Materials Project structures (tests/data/chem)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Composition, Element, Lattice, Species, Structure

from umgen import chem, volume

DATA = Path(__file__).parent / "data" / "chem"


@pytest.fixture(scope="module")
def named() -> dict[str, dict]:
    """44 MP documents (structure as the API returns it) keyed by reduced formula."""
    docs = json.loads((DATA / "named.json").read_text())
    return {Composition(d["formula_pretty"]).reduced_formula: d for d in docs}


@pytest.fixture(scope="module")
def mp80() -> list[tuple[dict, Structure]]:
    """The 80 stratified experimental near-hull MP structures the research measured its pass rates on."""
    rows = json.loads((DATA / "mp80.json").read_text())
    return [(r, Structure(Lattice(r["lattice"]), r["species"], r["frac_coords"])) for r in rows]


def raw(named: dict, formula: str) -> Structure:
    return Structure.from_dict(named[Composition(formula).reduced_formula]["structure"])


# ------------------------------------------------------------------------------------------------ clean
def test_clean_strips_properties_and_oxidation_states(named):
    source = raw(named, "NaCl")
    assert "magmom" in source.site_properties          # the fixture carries it like real API documents
    source.add_oxidation_state_by_element({"Na": 1, "Cl": -1})
    plain = chem.clean(source)
    assert plain.site_properties == {}
    assert all(isinstance(site.specie, Element) for site in plain)
    assert plain.charge == 0
    assert plain.composition.reduced_formula == "NaCl"
    np.testing.assert_allclose(plain.frac_coords, source.frac_coords)
    np.testing.assert_allclose(plain.lattice.matrix, source.lattice.matrix)
    # the input is untouched
    assert "magmom" in source.site_properties and isinstance(source[0].specie, Species)


def test_canonical_cell_survives_the_magmom_replace_bug(named):
    """Structure.replace() leaves a None in 'magmom', which makes get_primitive_structure raise IndexError."""
    broken = raw(named, "NaCl")
    broken.replace(0, "K")
    assert None in broken.site_properties["magmom"]
    cell = chem.canonical_cell(broken)
    assert cell is not None and cell.composition.reduced_formula == "KCl" and cell.site_properties == {}


# ------------------------------------------------------------------------------------- canonical cells
@pytest.mark.parametrize("formula, n_raw, n_primitive", [("Li2MnO3", 24, 12), ("LiMn2O4", 42, 14), ("SrTiO3", 5, 5)])
def test_canonical_cell_is_primitive(named, formula, n_raw, n_primitive):
    source = raw(named, formula)
    assert len(source) == n_raw
    cell = chem.canonical_cell(source)
    assert len(cell) == n_primitive
    assert chem.same_structure(cell, source)


def test_canonical_cell_reduces_conventional_cell_and_sorts():
    conventional = Structure.from_spacegroup("Fm-3m", Lattice.cubic(5.64), ["Cl", "Na"], [[0.5, 0.5, 0.5], [0, 0, 0]])
    assert len(conventional) == 8
    cell = chem.canonical_cell(conventional)
    assert len(cell) == 2
    assert [site.specie.symbol for site in cell] == ["Na", "Cl"]      # ascending electronegativity


def test_canonical_cell_site_limit(named):
    source = raw(named, "LiFePO4")                                     # 28 sites, already primitive
    assert chem.canonical_cell(source, 28) is not None
    assert chem.canonical_cell(source, 27) is None
    assert len(chem.canonical_cell(source, None)) == 28


def test_canonical_cell_keeps_oxidation_states(named):
    decorated, method = chem.decorate(raw(named, "Li2MnO3"))
    cell = chem.canonical_cell(decorated)
    assert method == "bva" and len(cell) == 12
    assert sorted({str(sp) for sp in cell.composition.elements}) == ["Li+", "Mn4+", "O2-"]


def test_all_80_real_structures_fit_the_site_limit(mp80):
    """Research: every primitive cell of the tested MP structures has at most 50 sites."""
    cells = [chem.canonical_cell(s) for _, s in mp80]
    assert all(c is not None for c in cells)
    assert max(len(c) for c in cells) <= 50
    assert all(len(c) <= len(s) for c, (_, s) in zip(cells, mp80))


# ------------------------------------------------------------------------------------------ decoration
def test_decorate_perovskite(named):
    decorated, method = chem.decorate(raw(named, "SrTiO3"))
    assert method == "bva"
    assert {str(sp) for sp in decorated.composition.elements} == {"Sr2+", "Ti4+", "O2-"}
    assert decorated.site_properties == {} and abs(decorated.charge) < 1e-9
    assert chem.average_oxidation_states(decorated) == {"O": -2.0, "Sr": 2.0, "Ti": 4.0}


def test_decorate_mixed_valence_is_site_resolved(named):
    decorated, method = chem.decorate(raw(named, "Fe3O4"))
    assert method == "bva"
    assert Counter(str(site.specie) for site in decorated) == {"Fe2+": 2, "Fe3+": 4, "O2-": 8}
    assert chem.average_oxidation_states(decorated)["Fe"] == pytest.approx(8 / 3)


def test_decorate_falls_back_to_integer_guess(named):
    """pymatgen has no bond-valence parameters for Pt, so BVAnalyzer fails on K2PtCl6 (research)."""
    decorated, method = chem.decorate(raw(named, "K2PtCl6"))
    assert method == "guess"
    assert {str(sp) for sp in decorated.composition.elements} == {"K+", "Pt4+", "Cl-"}


@pytest.mark.parametrize("formula", ["AlNi3", "MgCu2"])
def test_decorate_refuses_intermetallics(named, formula):
    structure = raw(named, formula)
    assert chem.is_intermetallic(structure.composition)
    assert chem.decorate(structure) == (None, "intermetallic")


def test_is_intermetallic():
    assert chem.is_intermetallic(Composition("TiNi"))
    assert not chem.is_intermetallic(Composition("SrTiO3"))
    assert not chem.is_intermetallic(Composition("CdTe"))


def test_decoration_rate_on_80_real_structures(mp80):
    """Research: BVAnalyzer decorates 62 of 80, none of the 6 intermetallics."""
    results = [chem.decorate(s) for _, s in mp80]
    methods = Counter(method for _, method in results)
    assert methods["bva"] == 62
    assert methods["intermetallic"] == 6
    assert methods["bva"] + methods["guess"] >= 62
    for (_, plain), (decorated, method) in zip(mp80, results):
        if decorated is None:
            assert method in ("intermetallic", "failed")
            continue
        assert abs(decorated.charge) < 1e-6
        assert [site.specie.symbol for site in decorated] == [site.specie.symbol for site in plain]
        assert all(abs(site.specie.oxi_state) >= 1 for site in decorated)


# ----------------------------------------------------------------------------------------- prototypes
def test_prototype_label(named):
    assert chem.prototype_label(raw(named, "SrTiO3")) == "ABC3_221"
    assert chem.prototype_label(raw(named, "MgAl2O4")) == "AB2C4_227"
    decorated, _ = chem.decorate(raw(named, "Fe3O4"))
    assert chem.prototype_label(decorated) == "A3B4_227"            # decoration does not split Fe into two labels


def test_prototype_space_groups_agree_with_materials_project(mp80):
    """Research: space group at symprec 0.1 agrees with MP's symmetry field for 80 of 80."""
    for row, structure in mp80:
        assert chem.prototype_label(structure).endswith(f"_{row['spacegroup_number']}"), row["formula_pretty"]
        assert chem.spacegroup_number(structure) == row["spacegroup_number"]


# ------------------------------------------------------------------------------------------- sameness
def test_same_structure_ignores_decoration_in_both_directions(named):
    """The default comparator is asymmetric for decorated vs undecorated structures; ours must not be."""
    plain = chem.clean(raw(named, "SrTiO3"))
    decorated, _ = chem.decorate(plain)
    assert chem.same_structure(plain, decorated)
    assert chem.same_structure(decorated, plain)


def test_same_structure_cell_choice_rattle_and_scale(named):
    plain = chem.clean(raw(named, "MgAl2O4"))
    rng = np.random.default_rng(3)
    supercell = plain.copy()
    supercell.make_supercell([2, 1, 1])
    supercell.translate_sites(list(range(len(supercell))), rng.normal(0, 0.02, 3), frac_coords=False)
    for i in range(len(supercell)):
        supercell.translate_sites([i], rng.normal(0, 0.03, 3), frac_coords=False)
    assert chem.same_structure(plain, supercell)
    swollen = plain.copy()
    swollen.scale_lattice(plain.volume * 1.3)
    assert chem.same_structure(plain, swollen)


def test_same_structure_distinguishes_polymorphs_and_formulas(named):
    rock_salt = chem.clean(raw(named, "NaCl"))
    cscl_type = Structure(Lattice.cubic(3.5), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    assert not chem.same_structure(rock_salt, cscl_type)
    assert not chem.same_structure(rock_salt, chem.clean(raw(named, "KCl")))


def test_dedupe_groups_indices(named):
    a = chem.clean(raw(named, "NaCl"))
    b = chem.clean(raw(named, "SrTiO3"))
    c = chem.clean(raw(named, "KCl"))
    a_super = a.copy()
    a_super.make_supercell([1, 1, 2])
    b_decorated, _ = chem.decorate(b)
    a_other = Structure(Lattice.cubic(3.5), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    assert chem.dedupe([a, b, a_super, c, b_decorated, a_other]) == [[0, 2], [1, 4], [3], [5]]
    assert chem.dedupe([]) == []


# -------------------------------------------------------------------------------------------- cousins
@pytest.mark.parametrize("formula, collapsed", [
    ("LaFeO3", "LnFeO3"), ("GdFeO3", "LnFeO3"), ("YFeO3", "LnFeO3"), ("LuFeO3", "LnFeO3"),
    ("Y3Al5O12", "Ln3Al5O12"), ("HfO2", "ZrO2"), ("ZrO2", "ZrO2"), ("HfSiO4", "ZrSiO4"),
    ("LaYO3", "Ln2O3"), ("Lu2O3", "Ln2O3"), ("ZrHfO4", "ZrO2"), ("NaCl", "NaCl"), ("ScFeO3", "ScFeO3"),
    ("Rb3TmI6", "Rb3LnI6"), ("Y2 O3", "Ln2O3"),
])
def test_collapse_formula(formula, collapsed):
    assert chem.collapse_formula(formula) == collapsed


def test_collapse_formula_merges_exactly_the_rare_earths_and_hafnium():
    lanthanides = ["La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"]
    assert {chem.collapse_formula(f"{el}2O3") for el in lanthanides + ["Y"]} == {"Ln2O3"}
    untouched = [el.symbol for el in Element if el.Z <= 83 and el.symbol not in lanthanides + ["Y", "Hf"]
                 and not el.is_noble_gas and el.symbol not in ("O", "H", "F", "N", "Cl")]
    for symbol in untouched:
        assert "Ln" not in chem.collapse_formula(f"{symbol}Cl")
    with pytest.raises(ValueError):
        chem.collapse_formula("not a formula!")


def test_covalent_radius():
    assert chem.covalent_radius("O") == pytest.approx(0.66)
    assert chem.covalent_radius("Sr") == pytest.approx(1.95)
    assert chem.covalent_radius("Cs") == pytest.approx(2.44)
    assert chem.covalent_radius("Lr") == 1.5                           # not in the Cordero table


# --------------------------------------------------------------------------------------------- volume
def substituted_pair(named, parent_formula, target_formula):
    """Parent decorated cell with the target's species on it, and the true target volume (research protocol)."""
    parent, _ = chem.decorate(raw(named, parent_formula))
    target, _ = chem.decorate(raw(named, target_formula))
    parent, target = parent.get_primitive_structure(), target.get_primitive_structure()
    mapping = StructureMatcher().get_all_anonymous_mappings(chem.clean(parent), chem.clean(target))[0]
    element_map = {k.symbol: v.symbol for k, v in mapping.items()}
    target_species = {sp.symbol: sp for sp in target.composition.elements}
    substituted = parent.copy()
    substituted.replace_species({sp: target_species[element_map[sp.symbol]] for sp in parent.composition.elements})
    return substituted, parent, target.volume


def test_predict_volume_reproduces_research_numbers(named):
    """Research snippet F: SrTiO3 (59.9 A^3) -> BaZrO3 gives 75.61 A^3 with ionic radii; MP BaZrO3 is 74.7."""
    substituted, parent, true_volume = substituted_pair(named, "SrTiO3", "BaZrO3")
    predicted, kind = volume.predict_volume(substituted, parent)
    assert kind == "ionic"
    assert predicted == pytest.approx(75.61, abs=0.01)
    assert true_volume == pytest.approx(74.75, abs=0.01)
    substituted, parent, true_volume = substituted_pair(named, "NaCl", "KCl")
    assert volume.predict_volume(substituted, parent)[0] == pytest.approx(62.48, abs=0.01)   # MP KCl: 62.03


def test_predict_volume_partial_substitution(named):
    """Research: Sr2Ti2O6 -> Sr2ZrTiO6 gives 126.28 A^3 (RLSVolumePredictor: 175.74, i.e. +46.7 percent)."""
    parent, _ = chem.decorate(raw(named, "SrTiO3"))
    parent.make_supercell([[1, 0, 1], [0, 1, 1], [0, 0, 2]])
    substituted = parent.copy()
    substituted[next(i for i, site in enumerate(substituted) if site.specie.symbol == "Ti")] = "Zr4+"
    predicted, kind = volume.predict_volume(substituted, parent)
    assert kind == "ionic"
    assert predicted == pytest.approx(126.28, abs=0.01)
    # between twice SrTiO3 (119.80) and SrTiO3 + cubic SrZrO3 from MP (133.86)
    assert parent.volume == pytest.approx(119.80, abs=0.01)
    assert parent.volume < predicted < parent.volume / 2 + raw(named, "SrZrO3").volume


HOLD_OUT = [("NaCl", "KCl"), ("NaCl", "NaBr"), ("MgO", "CaO"), ("SrTiO3", "BaZrO3"), ("SrTiO3", "KTaO3"),
            ("CsPbCl3", "CsPbBr3"), ("CsPbBr3", "CsSnBr3"), ("MgAl2O4", "ZnAl2O4"), ("SnTe", "PbTe"),
            ("LiCoO2", "NaCoO2"), ("CaF2", "SrF2"), ("ZnS", "ZnSe")]


def test_predict_volume_hold_out_accuracy(named):
    """12 of the research's 71 isostructural hold-out pairs (71 pairs: MAE 4.3 percent, median 2.4 percent)."""
    errors = {}
    for parent_formula, target_formula in HOLD_OUT:
        substituted, parent, true_volume = substituted_pair(named, parent_formula, target_formula)
        predicted, kind = volume.predict_volume(substituted, parent)
        assert kind == "ionic"
        errors[f"{parent_formula}->{target_formula}"] = 100 * (predicted / true_volume - 1)
    absolute = np.abs(list(errors.values()))
    assert absolute.mean() < 5.0, errors                      # measured 3.8
    assert np.median(absolute) < 3.0, errors                  # measured 2.1
    assert absolute.max() < 14.0, errors                      # worst: SrTiO3->KTaO3 +13.2
    assert sum(absolute < 10) >= 11


def test_supplementary_radius_fixes_the_tin_outliers(named, monkeypatch):
    """Sn2+ has no ionic radius in pymatgen: SnTe -> PbTe was the worst research outlier (+30.8 percent)."""
    with pytest.warns(UserWarning, match="No ionic radius"):
        assert Species("Sn", 2).ionic_radius is None
    assert volume.ionic_radius(Species("Sn", 2)) == pytest.approx(1.139)
    substituted, parent, true_volume = substituted_pair(named, "SnTe", "PbTe")
    predicted, kind = volume.predict_volume(substituted, parent)
    assert kind == "ionic" and 100 * (predicted / true_volume - 1) == pytest.approx(9.9, abs=0.2)
    substituted2, parent2, true2 = substituted_pair(named, "CsPbBr3", "CsSnBr3")
    predicted2, kind2 = volume.predict_volume(substituted2, parent2)
    assert kind2 == "ionic" and 100 * (predicted2 / true2 - 1) == pytest.approx(-5.8, abs=0.2)
    # without the table the research numbers come back
    monkeypatch.setattr(volume, "SUPPLEMENTARY_IONIC_RADII", {})
    predicted, kind = volume.predict_volume(substituted, parent)
    assert kind == "atomic" and 100 * (predicted / true_volume - 1) == pytest.approx(30.8, abs=0.2)
    predicted2, kind2 = volume.predict_volume(substituted2, parent2)
    assert kind2 == "atomic" and 100 * (predicted2 / true2 - 1) == pytest.approx(-13.4, abs=0.2)


def test_ionic_radius_sources():
    assert volume.ionic_radius(Species("O", -2)) == pytest.approx(1.26)      # pymatgen: Shannon crystal radius, CN VI
    assert volume.ionic_radius(Species("Ti", 4)) == pytest.approx(0.745)
    assert volume.ionic_radius(Element("Ti")) is None
    assert volume.ionic_radius(Species("Ga", 2)) is None                     # neither pymatgen nor the supplement
    for (symbol, charge), radius in volume.SUPPLEMENTARY_IONIC_RADII.items():
        with pytest.warns(UserWarning, match="No ionic radius"):
            assert Species(symbol, charge).ionic_radius is None, "supplement must not shadow a pymatgen value"
        assert 0.5 < radius < 1.6


def test_predict_volume_radius_fallbacks(named):
    plain = chem.clean(raw(named, "MgCu2"))
    swapped = plain.copy()
    swapped.replace_species({"Mg": "Ca", "Cu": "Al"})
    predicted, kind = volume.predict_volume(swapped, plain)
    assert kind == "atomic" and predicted > plain.volume
    xenon = Structure(Lattice.cubic(4.0), ["Xe", "F"], [[0, 0, 0], [0.5, 0.5, 0.5]])   # Xe has no atomic radius
    krypton = xenon.copy()
    krypton.replace_species({"Xe": "Kr"})
    predicted, kind = volume.predict_volume(krypton, xenon)
    assert kind == "covalent" and predicted < xenon.volume
    identical, kind = volume.predict_volume(plain, plain)
    assert identical == pytest.approx(plain.volume)


def test_predict_volume_rejects_mismatched_cells(named):
    parent = chem.clean(raw(named, "NaCl"))
    bigger = parent.copy()
    bigger.make_supercell([2, 1, 1])
    with pytest.raises(ValueError):
        volume.predict_volume(bigger, parent)
