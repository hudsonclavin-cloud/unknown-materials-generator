# Chemistry test fixtures

Real structures from the Materials Project REST API (api.materialsproject.org), database release
2026.09.28, fetched 2026-12-14 during the research phase. The API tags every one of these documents
`BY-C` (Creative Commons Attribution); cite A. Jain et al., APL Materials 1, 011002 (2013).

| file | content |
| --- | --- |
| `mp80.json` | 80 experimentally observed structures within 0.05 eV/atom of the hull, stratified over chemistries (oxides, halides, chalcogenides, nitrides, intermetallics, ...), at most 40 sites. The set on which the research measured decoration, gate and matcher rates. |
| `named.json` | 44 well-known compounds (rock salt, perovskite, spinel, fluorite, olivine, ...), each the lowest-energy MP entry with the stated space group. Laid out like index rows plus the structure, so a fake index and client can serve them. |

`mp80.json` is a list of `{material_id, formula_pretty, spacegroup_number, energy_above_hull (eV/atom),
lattice (rows, A), species, frac_coords}`; coordinates are rounded to 6 decimals, site properties removed.

`named.json` is a list of `{material_id, formula_pretty, formula_anonymous, chemsys, nelements, nsites,
energy_above_hull (eV/atom), theoretical, spacegroup_number, spacegroup_symbol, volume (A^3), structure}`
where `structure` is the pymatgen structure dict as fetched from the API during the research phase.

What is not from the API:

* `formula_anonymous` (computed with pymatgen from the structure) and `theoretical` (`false` for all 44)
  were filled in by the fixture script rather than copied. Both, and every other row field, were then
  compared with the local index of the same release: all 44 rows agree (energy above hull within
  0.0001 eV/atom).
* NaCl and KCl were given a `magmom` site property of 0.0 on every site. Seven other documents carry the
  `magmom` MP itself returned. The property matters: it makes `Structure.get_primitive_structure()` fail
  after a substitution unless it is stripped, which `tests/test_chem.py` checks.
