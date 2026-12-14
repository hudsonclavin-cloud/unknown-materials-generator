# Fixtures of the novelty tests

Recorded on 2026-12-14 from the real services and trimmed to the fields the code reads.

- `recorded_databases.json`
  - `alexandria`: OPTIMADE pages of seven chemical systems (Alexandria PBE, CC BY 4.0, Cavignac et al.,
    J. Phys. Mater. 9, 025014 (2026)). `Cl-Li-Y` was recorded with `page_limit=50` so that it has two
    pages with the server's own `links.next`; the others are single pages.
  - `cod`: rows of the strict element-set query for seven systems (Crystallography Open Database, CC0),
    reduced to `file`, `formula`, `sg`, `sgNumber`, `year`, `doi`.
  - `pubchem`: answers of the formula search for five formulas (PubChem, public domain).
- `recorded_openalex.json`: four title/abstract searches (OpenAlex, CC0): `Li3YCl6` (real compound),
  `Li3YCl5` (prefix trap), `CoIn` (word collision), `Rb3TmI6` (no match). Titles of the whole sample
  are kept; abstracts only for the first five works, and for all four works of `Li3YCl5`.
- `hit_table.json`: the hit table measured by the research for 20 formulas (8 known compounds, 4
  Alexandria-only predictions, 8 nonsense formulas): the query strings that worked and the number of
  matches per source. NEMAD appears with counts only.

There are no NEMAD rows here: its terms of use forbid redistribution. The offline tests use invented
rows with the real column names (see `NEMAD_ROWS` in `tests/test_novelty.py`).
