# Unknown materials generator

A seeded random generator of hypothetical inorganic crystals of at most 50 atoms per cell. Each draw is
checked for basic physical plausibility, relaxed with a machine-learned interatomic potential, placed on
the Materials Project convex hull, and searched for in eight databases and literature indexes. What comes
out is a ranked list of compounds that **no source checked has seen** and that the potential predicts to
be stable or nearly so.

**Every entry it produces is a proposed hypothetical compound, unverified.** Nothing here has been
confirmed by DFT or by experiment. Read [What the words mean](#what-the-words-mean) before using a result.

An interactive explorer of a run lives in [`web/`](web/) (`umgen web RUN_DIR`, then serve the folder).

## Quick start

```bash
python -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build first
.venv/bin/pip install -e ".[all,dev]"
# torchvision is not needed; a torchvision built for another torch breaks the MatterSim import

umgen index                      # once: Materials Project index (~4 min, ~315 requests) + 3,000 parent structures
umgen run --n 400 --seed 0       # draw, gate, relax, place on hull, check novelty, report
umgen recheck results/seed-0     # finish the metered literature search the run's allowance did not reach
umgen check Li3YCl6 Tb2O2SO4     # novelty cascade for given formulas
umgen web results/seed-0         # export a run for the explorer page in web/
```

The Materials Project API key is read from `MP_API_KEY`. The MatterSim checkpoint is fetched with git
from github.com/microsoft/mattersim on first use. A run of 1,000 draws takes about 1.5 to 2 hours on
4 CPU cores; relaxation is most of it.

## How it works

```
draw ──► geometry gates ──► composition already in MP? ──► relax (MatterSim) ──► hull distance
                                │ yes: rejected, or kept                          │
                                ▼      as a known-answer control                  ▼
                                                                within 0.1 eV/atom? ──► second relaxation
                                                                                         │
                     novelty cascade: MP, MC3D, UCI SuperCon, Alexandria, COD, NEMAD, PubChem, OpenAlex
                                                                                         │
                                           tier A / tier B unknown, predicted elsewhere, known ──► report
```

1. **Generate.** Four arms, weighted per attempt:
   *ionic* replaces whole ions using the data-mined substitution probabilities of Hautier et al. (2011),
   sampled at temperature 1.5; *orbit* replaces one set of symmetry-equivalent sites, optionally in a
   supercell, with charge compensation; *element* swaps chemically similar elements without a charge
   model; *de novo* builds random symmetric structures with PyXtal. Parents are the 26,674
   experimentally observed Materials Project structures on or within 0.05 eV/atom of the hull, with at
   most 50 sites and 5 elements, without radioactive elements, noble gases, Yb (no MP reference energy)
   or hydrogen (`--allow-hydrogen` to include it).
2. **Gate.** Shortest contact at least 0.70 of the covalent-radius sum, every atom with a neighbour
   within 1.5 of it, 5 to 80 Å³ per atom. Charge neutrality, SMACT validity and the global instability
   index are recorded, not enforced.
3. **Screen.** A composition already in the Materials Project is rejected; a quarter of them (up to 150)
   are relaxed anyway as **controls** with a known DFT answer.
4. **Relax.** MatterSim v1.0.0-1M, FIRE with cell filter to 0.05 eV/Å, 400 steps at most, from a
   seeded 0.05 Å random displacement, in crash-isolated worker processes with hard guards (atoms too
   close, runaway volume, exploding forces, energies out of range).
5. **Hull.** The MP2020 corrections are applied to the potential's energy exactly as the Materials
   Project applies them to its own GGA/GGA+U calculations, and the energy above the hull is measured
   against the Materials Project GGA/GGA+U entries only (the mixed r2SCAN hull is not reproducible from
   the API). This reproduces the Materials Project's stored energy above hull to 1.6×10⁻¹⁴ eV/atom for
   137 of 137 test materials when given its own DFT energies.
6. **Shortlist.** Candidates within 0.1 eV/atom are relaxed a second time from a larger displacement;
   if the energy moves by more than 10 meV/atom or the structure changes, they are flagged.
7. **Novelty.** The composition is searched in the sources listed under [Coverage](#coverage). The
   verdict is the strongest evidence found: experimental > literature > computed > unknown; any source
   that fails makes the verdict *inconclusive*, never *unknown*.
8. **Tier.** An unknown candidate is tier B when a lanthanide twin (or Zr/Hf swap) or a composition
   within 0.05 atomic fraction is known, or when it was made by swapping part of a site for a similar
   ion. Tier B is the most likely to be known under another name or to be an ordered model of a known
   disordered phase. Tier A has none of these flags.
9. **Score.** `p_stable` is the probability that the true DFT hull distance is within 0.1 eV/atom,
   fitted (logistic) on the run's own known-answer cases; the 0 to 100 score multiplies it by structure
   and relaxation factors. Each atom also gets a 0 to 100 site confidence from how typical its shortest
   contacts are of 28,221 known crystals.

### The AlphaFold analogy, and where it stops

The pipeline borrows AlphaFold's *roles*, not its machinery:

| AlphaFold | Here |
|---|---|
| Templates of known folds | Known crystal structures used as parents |
| Co-evolution statistics from multiple sequence alignments | Ion-substitution statistics mined from known crystals |
| Pair representation, distogram | Library of element-pair contact distances from 28,221 crystals |
| Recycling | `--rounds N`: the best survivors become parents of the next round |
| Amber relaxation of the final model | MatterSim relaxation |
| pLDDT per residue, stored in the B-factor column | Site confidence per atom, stored in a CIF column; colour by it in the explorer |
| Agreement between samples | Second relaxation from a different random displacement |

Where it stops: AlphaFold answers "what shape does this sequence fold into", for a sequence known to
exist. The question here is "does this compound exist at all", which no structure predictor answers.
And an ordered model can hide the failure that sank most published discovery claims: the real material
is a disordered solid solution, already known.

## What the words mean

- **Physically possible** means: passes the geometry gates, relaxes without a hard failure, and is
  predicted within 0.1 eV/atom of the Materials Project hull. That is necessary, not sufficient. It
  says nothing about phonon stability (checked only for a few, with `--phonons-top`), temperature,
  magnetism, disorder or whether any synthesis route exists.
- **Unknown** means: not found in the sources listed under Coverage, by composition, on the date of the
  run. ICSD, Pauling File, OQMD, AFLOW, JARVIS, GNoME, NOMAD and patents could not be checked.
- **Honest prior.** In the literature, substitution generators like this one see about one candidate in
  ten confirmed on the hull by DFT (9.7 % for Wang, Botti and Marques 2021; 9.2 % for ion exchange in
  Szymanski and Bartel 2025, preprint). Re-analysis of a large autonomous-synthesis claim concluded that
  no new materials had been made, about two thirds of the products being known disordered phases
  (Leeman et al. 2024); see also Cheetham and Seshadri 2024.

## Validation of this machinery

Measured by the module tests and the research behind them (details in the test files):

- Hull reproduction: 137 of 137 Materials Project materials, worst difference 1.6×10⁻¹⁴ eV/atom; 600
  random chemical systems rebuilt with zero difference.
- MatterSim against Materials Project DFT, 125 known structures: energy MAE 0.014 eV/atom, hull
  distance MAE 0.016 eV/atom (0.009 without +U, 0.032 with +U); 34 of 34 known stable compounds within
  0.1 eV/atom.
- Phonon check: 32 of 34 known stable compounds called stable (exceptions: cubic SrTiO₃, tetragonal
  WO₃, both high-temperature polymorphs); cubic BaTiO₃ and fluorite ZrO₂ called unstable, as expected.
- Novelty cascade: reproduces the expected verdict for known, computed-only and nonsense formulas
  against the live services.

Each run measures itself again on its own controls and Alexandria cases; see its `REPORT.md`.

## First production run: `results/seed-1`

`umgen run --n 1000 --seed 1 --out results/seed-1 --workers 4 --phonons-top 6` (1 h 52 min on 4 CPU
cores), then `umgen recheck results/seed-1` to finish the literature search for the 120 unknown
candidates the run's 200-search OpenAlex allowance had not reached. Browse it in the explorer page.

| step | count |
|---|---|
| draws (1,762 attempts) | 1,000 |
| passed the geometry gates | 929 |
| already in Materials Project (37 kept as controls) | 114 |
| relaxed, controls included | 843 |
| new to Materials Project, placed on the hull | 807 |
| predicted within 0.10 eV/atom of the hull | 380 |
| of those, not found in any source: **tier A** (no known close relative) | **226** |
| of those, not found, but a close relative is known: tier B | 84 |
| already predicted in Alexandria | 46 |
| found in the literature or experimental lists, or the check could not decide | 24 |

How far to trust it, measured in this run:

- Known answers: on 109 Alexandria compositions absent from Materials Project, 91 % of those predicted
  within 0.10 eV/atom really are (DFT), and 67 % of the real ones are found. On 36 Materials Project
  controls: 96 % and 77 %. Mean absolute error is 0.14 and 0.12 eV/atom, but most of it comes from the
  generator not reproducing the ground-state structure: on the 7 controls where it did, the error is
  0.028 eV/atom; where it did not, the prediction is a median 0.11 eV/atom too high.
- The calibrated probability of being within 0.10 eV/atom varies little across the shortlist (about 0.78
  at 0.10 eV/atom to 0.89 at −0.06), so within the list the predicted hull distance separates good from
  bad only weakly. Expect roughly one in ten candidates to be confirmed by DFT (see the prior above);
  this run's 91 % is measured on compositions someone already thought worth computing, so it is an
  upper bound.
- 48 of the 310 unknowns are predicted below the known hull. Taken literally, each would be a new
  ground state; more often a strongly negative value is a potential error, so these need DFT first.
- 76 of the 310 have no symmetry (P1) and 41 only an inversion centre (P-1). Many are partial
  substitutions in a supercell; they may be ordered models of a disordered solid.
- Phonons were computed for the 6 unknowns lowest on the hull: CuNiSbS2O, Rb2LiTm4TlF16, LiErBr3 and
  Gd2(CN2)3 have no imaginary modes; LaSeF9 (−0.88 THz) and Rb6TeIrO9 (−0.50 THz) are dynamically
  unstable in the structure given. The top of the ranked list has no phonon check yet.
- The recheck turned 3 of 120 verdicts inconclusive (CaAlVO5, Mn3SiO5, Na2HgSeS): OpenAlex returned
  papers that could not be confirmed to name the formula.

## Coverage

Materials Project (local index of the current release), MC3D (offline list of experimentally known
stoichiometric inorganics), the UCI SuperCon list (offline), Alexandria PBE (5.8 million computed
entries), the Crystallography Open Database, NEMAD (hit or miss only; its terms forbid redistribution,
so no rows are stored), PubChem, and an OpenAlex title and abstract search (metered at 0.001 USD per
composition; the formula is also tried in oxyanion spelling, e.g. Tb2SO6 as Tb2O2SO4).

## Outputs of a run

`results/<run>/`: `REPORT.md`, `unknown_candidates.csv` (tier A first), `predicted_elsewhere.csv`,
`known_or_inconclusive.csv`, `controls.csv`, `candidates.jsonl` (every draw with its fate),
`cifs/` (one per unknown candidate, with provenance comments and a per-site confidence column),
`run.json` (configuration, versions, funnel, validation).

## Data and licences

Materials Project (CC BY 4.0), Alexandria (CC BY 4.0), Crystallography Open Database (CC0), MC3D (CC BY 4.0,
doi:10.24435/materialscloud:jn-ac), UCI SuperCon (CC BY 4.0, doi:10.24432/C53P47), OpenAlex (CC0),
PubChem, NEMAD (counts only), MatterSim (MIT). This repository has no licence file yet.

## References

- Jumper et al., Nature 2021 (AlphaFold 2), doi:10.1038/s41586-021-03819-2; Abramson et al., Nature 2024 (AlphaFold 3), doi:10.1038/s41586-024-07487-w
- Hautier et al., Inorg. Chem. 2011, doi:10.1021/ic102031h (substitution statistics)
- Merchant et al., Nature 2023 (GNoME), doi:10.1038/s41586-023-06735-9
- Cheetham and Seshadri, Chem. Mater. 2024, doi:10.1021/acs.chemmater.4c00643
- Leeman et al., PRX Energy 2024, doi:10.1103/PRXEnergy.3.011002
- Sun et al., Sci. Adv. 2016, doi:10.1126/sciadv.1600225 (metastability scale)
- Riebesell et al., Nat. Mach. Intell. 2025, doi:10.1038/s42256-025-01055-1 (Matbench Discovery)
- Wang, Botti and Marques, npj Comput. Mater. 2021, doi:10.1038/s41524-020-00481-6
- Szymanski and Bartel, arXiv:2501.02144 (2025, preprint)
- Davies et al., Chem 2016, doi:10.1016/j.chempr.2016.09.010 (SMACT)
- Cavignac et al., J. Phys. Mater. 2026, doi:10.1088/2515-7639/ae6620 (Alexandria)
- Jain et al., APL Mater. 2013, doi:10.1063/1.4812323 (Materials Project)
- Yang et al., arXiv:2405.04967 (2024) (MatterSim)
