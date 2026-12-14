# Materials Project test fixtures

All data comes from the Materials Project REST API (api.materialsproject.org), database release
2026.09.28, API 0.88.3, fetched 2026-12-14. Materials Project data is CC BY 4.0
(A. Jain et al., APL Materials 1, 011002 (2013)).

The directory is laid out like `<cache_dir>/mp/`, so `MPIndex.load("tests/data")` returns a small
real index.

| file | content |
| --- | --- |
| `mp_summary_index.jsonl.gz` (+ `.meta.json`) | 2,654 summary rows, unmodified index format: every current material of 78 chemical systems |
| `mp_thermo_GGA_GGA+U.jsonl.gz` (+ `.meta.json`) | 2,603 `GGA_GGA+U` thermo rows of the same systems |
| `known_answers.json.gz` | 137 MP materials with structure, MP's uncorrected and corrected energy per atom and MP's `energy_above_hull` |

The 78 chemical systems are the full phase diagrams (all sub-systems) of Fe-Ti, O-Ti, N-Ti, Ga-N,
N-Si, Mg-Zn, Al-O, Mg-O, Nb-Sn, Mo-S, Al-Ni, Fe-S, O-Zn, As-Ga, Ca-F, Ba-O-S, C-Ca-O, Ca-O-Ti,
O-Sr-Ti, C-Si, S-Zn, Mn-O, Ni-O, Cr-O, O-W, Fe-O, F-Fe, Co-O, Co-Li-O, Cl-Na, Cl-Mg, O-V, F-K-Ni,
Fe-Li-O and C-Ca, plus Yb and O-Yb (present in the summary index, absent from the thermo index:
MP has no GGA/GGA+U energies for Yb).

`known_answers.json.gz` is a list of dicts: `material_id` (AlphaID), `legacy_id`, `formula_pretty`,
`chemsys`, `nsites`, `energy_type` (`GGA` or `GGA+U`), `class` (chemistry label), `kind`,
`uncorrected_energy_per_atom`, `energy_per_atom` (MP2020-corrected), `energy_above_hull` (all eV/atom,
thermo type `GGA_GGA+U`), `mp_adjustments` (names of the corrections MP applied), `structure`
(`lattice` rows in A, `species`, `frac_coords`: the structure of the MP entry the energy belongs to)
and `in_fixture_index` (true for the 57 entries whose whole chemical system is in the fixture index;
the other 80 need the full index and are used by the tests marked `slow`).
