# Offline formula lists: sources and attribution

Both files hold chemical formulas only, in the OPTIMADE reduced spelling (elements alphabetical, no
`1`, for example `Cl6Li3Y`). They were derived from the datasets below; the derivation changed the
data (formulas were extracted and reduced, everything else was dropped).

## `mc3d_reduced_formulas.json`

A JSON list of 36,890 distinct reduced formulas of experimentally known, stoichiometric, ordered
inorganic compounds.

- Source: MC3D, the Materials Cloud three-dimensional structure database
  ("MC3D: The Materials Cloud computational database of experimentally known stoichiometric
  inorganics"), Materials Cloud Archive record `szjaf-cfv74`, DOI
  [10.24435/materialscloud:jn-ac](https://doi.org/10.24435/materialscloud:jn-ac).
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0),
  https://creativecommons.org/licenses/by/4.0/
- Derivation: reduced formulas of the 47,130 structures in `mc3d-pbesol-v2-metadata.json`,
  `mc3d-pbe-v1-cifs.tar.gz` and `mc3d-pbesol-v1-cifs.tar.gz`, deduplicated.
- What it covers: structures that MC3D imported from ICSD (2017.2), MPDS and COD and that passed its
  workflow: ordered and stoichiometric, at most 64 atoms. Disordered or partially occupied compounds
  (for example Li3YCl6, Li10GeP2S12) and compounds reported after the 2017 snapshot are missing, so
  absence from this list is weak evidence of novelty.

## `uci_supercon_formulas.json`

A JSON object `{"stoich": [...], "all_n": 15542}`. `stoich` lists the 2,084 reduced formulas with
integer stoichiometry; `all_n` is the number of distinct material strings in the source file, most of
which are doped compositions with fractional amounts and are not listed.

- Source: "Superconductivty Data" (sic), UCI Machine Learning Repository, dataset 464 (K. Hamidieh,
  2018; 21,263 rows derived from the SuperCon database), DOI
  [10.24432/C53P47](https://doi.org/10.24432/C53P47).
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0),
  https://creativecommons.org/licenses/by/4.0/
- Derivation: the `material` column of `unique_m.csv`, parsed, kept when every amount is an integer,
  reduced, deduplicated.

## Sources queried at run time (nothing from them is shipped here)

- Alexandria (PBE), https://alexandria.icams.rub.de, CC BY 4.0. Cite: Cavignac et al., J. Phys. Mater.
  9, 025014 (2026), doi:10.1088/2515-7639/ae6620.
- Crystallography Open Database, https://www.crystallography.net/cod/, CC0. Acknowledge the original
  authors of the structures.
- NEMAD, https://nemad.org. Its terms of use allow academic and research use, forbid redistribution
  and require citation (Y. Zhang et al., J. Magn. Magn. Mater. 597, 172001 (2024); arXiv:2409.15675;
  arXiv:2501.00564). `umgen` keeps only hit/miss, row counts and DOIs from NEMAD, in memory and in its
  local cache; never commit NEMAD rows to this repository.
- PubChem, https://pubchem.ncbi.nlm.nih.gov, public domain.
- OpenAlex, https://openalex.org, CC0.
