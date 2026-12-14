# umgen run report (seed 2)

**Every entry below is a proposed hypothetical compound, unverified.** Nothing here has been confirmed by a DFT calculation or by experiment. The energies come from a machine-learned potential, and "not found" means not found in the sources listed under Coverage.

## Result

- Candidates drawn: 400 (after removing duplicates)
- Passed the geometry gates: 400
- Composition already in the Materials Project: 62 (of which 15 were relaxed anyway as known-answer controls)
- Relaxed without a hard failure: 348
- New to the Materials Project and predicted within 0.10 eV/atom of its hull: 172
- Of those, by novelty verdict: unknown 0, already computed elsewhere 83, in the literature 5, experimentally known 10, inconclusive 74

Parent set: metal, only the parents the Materials Project's GGA/GGA+U calculation calls metallic (5,629 parents in 1,337 structure types). Generator weights: element 0.7, ionic 0.15, orbit 0.15. A metallic parent does not guarantee a metallic candidate: a substitution can open a gap, so the coupling section counts the candidates the metal gate expects to be metals. Phonon checks: up to 8 unknown candidates, highest estimated Tc first among expected metals (those with a magnetic element last), then the closest to the hull.

Materials Project database version 2026.09.28; hull type MP GGA_GGA+U 2026.09.28; potential mattersim-1m; run finished 2026-12-14T19:18:47Z UTC.

## Funnel by generator arm

| arm | attempts | generated | plausible | already in MP | relaxed | within limit | unknown |
|---|---|---|---|---|---|---|---|
| element | 366 | 362 | 362 | 57 | 315 | 161 | 0 |
| ionic | 76 | 20 | 20 | 5 | 15 | 4 | 0 |
| orbit | 82 | 18 | 18 | 0 | 18 | 7 | 0 |

## How far to trust the numbers

`p_stable` calibration: **alexandria**. logistic fit on 135 known-answer cases (91 within 0.10 eV/atom of the hull)

| known-answer set | threshold eV/atom | cases | predicted within | truly within | precision | recall |
|---|---|---|---|---|---|---|
| controls (compositions in the Materials Project) | 0.05 | 13 | 12 | 12 | 1.00 | 1.00 |
| controls (compositions in the Materials Project) | 0.10 | 13 | 13 | 13 | 1.00 | 1.00 |
| Alexandria (compositions absent from MP, DFT hull distance from Alexandria) | 0.05 | 135 | 59 | 48 | 0.81 | 0.69 |
| Alexandria (compositions absent from MP, DFT hull distance from Alexandria) | 0.10 | 135 | 86 | 75 | 0.87 | 0.82 |

For the 7 controls whose relaxed structure matches a Materials Project polymorph, the mean absolute error of the predicted hull distance is 0.015 eV/atom (mean signed error 0.005).

Both known-answer sets are easier than the real task. Compositions that someone already chose to compute are more likely to be stable than a fresh random draw (selection bias), and the potential was trained on data resembling these databases. Read the precision values as upper bounds.

| predicted p_stable | cases | mean predicted | observed fraction stable |
|---|---|---|---|
| 0.0-0.2 | 8 | 0.05 | 0.12 |
| 0.2-0.4 | 19 | 0.33 | 0.21 |
| 0.4-0.6 | 21 | 0.52 | 0.48 |
| 0.6-0.8 | 29 | 0.72 | 0.76 |
| 0.8-1.0 | 58 | 0.91 | 0.93 |

## Unknown candidates, no close relative found (tier A)

Not found in any source checked, predicted within the hull-distance limit, and no lanthanide twin, near composition or similar-ion parent was flagged. Ranked by score.

| # | formula | score | p_stable | E above hull | sites | space group | arm | parent | flags |
|---|---|---|---|---|---|---|---|---|---|

## Unknown candidates with a known close relative (tier B)

The composition was not found, but a close relative was. These are the most likely to be known under another name, or to be ordered models of a known disordered compound.

| # | formula | score | p_stable | E above hull | sites | space group | arm | parent | flags | close relative |
|---|---|---|---|---|---|---|---|---|---|---|

## Estimated electron-phonon coupling (unknown candidates expected to be metals)

A surrogate of density-functional perturbation theory: what a DFPT electron-phonon calculation (Alexandria's PBEsol release) would probably give, not a calculation and not a measurement. Tc is the full Allen-Dynes equation at mu* = 0.10; the range is an 80 % interval calibrated on held-out calculations. It applies only to metals: insulators have no phonon-mediated superconductivity unless doped, so they are left out of this table.

On 3303 held-out calculations (whole element systems unseen in training): Tc mean absolute error 2.44 K (always guessing the training median: 5.38 K), rank correlation 0.88, AUC for Tc of 10 K or more 0.95, interval coverage 0.83. RT-SuperConductor's GPU network on the same split: 2.10 K, 0.90, 0.95. The metal gate classifies the Materials Project's GGA metal flag with AUC 0.95 on held-out element systems; GGA itself calls some magnetic or strongly correlated salts metals that are insulators in reality. Both scores are on small calculated cells; these candidates are larger and new, so expect worse. Magnetism is not modelled: the magnetic_elements caveat marks compounds where it may suppress superconductivity.

0 of 0 unknown candidates are expected to be metals.

## Already predicted elsewhere

These compositions are absent from the Materials Project but present in Alexandria, a database of DFT calculations of mostly hypothetical compounds. They are not new predictions. Alexandria's own DFT hull distance is shown next to this run's estimate; this is the comparison the calibration uses.

| formula | E above hull (this run) | Alexandria hull distance | sites | arm | parent |
|---|---|---|---|---|---|
| MgBF5 | -0.0217 | 0.000 | 14 | ionic | AgBF5 |
| IrBr4 | -0.0634 | 0.054 | 5 | element | OsCl4 |
| Ba(OsO3)2 | -0.0954 | 0.022 | 18 | element | K(OsO3)2 |
| SeCl6 | 0.0091 | 0.064 | 14 | element | TeBr6 |
| K3Os2O7 | -0.0197 | 0.084 | 24 | element | Sr3Ru2O7 |
| SrCu3(RhO3)4 | -0.0193 | 0.022 | 20 | element | SrCu3(RuO3)4 |
| La10Ru2Br15 | -0.0337 | 0.005 | 27 | element | La10Os2I15 |
| TiSe4 | -0.0361 | 0.668 | 10 | element | NbTe4 |
| LuCBr | -0.0552 | 0.060 | 6 | element | YCI |
| Rb2CuP2O7 | -0.0087 | 0.001 | 24 | element | Cs2CuP2O7 |
| OsBr3 | 0.0319 | 0.059 | 24 | element | RuCl3 |
| OsO3 | -0.0085 | 0.000 | 4 | element | ReO3 |
| Na2IrO4 | -0.0641 | 0.000 | 28 | element | Sr2IrO4 |
| La8C8Br5 | -0.0245 | 0.026 | 42 | element | La8C8Cl5 |
| Sr3(GaGe)2 | 0.0257 | 0.000 | 7 | element | Sr3(AlGe)2 |
| Sr2LiGa3 | 0.0264 | 0.023 | 12 | element | Sr2LiGe3 |
| CaSi2Pt3 | -0.0352 | 0.000 | 12 | element | NaSi2Pd3 |
| Ba2Sn3Pd5 | -0.0167 | 0.036 | 10 | element | K2Mg5Sn3 |
| La5Al3 | -0.0182 | 0.034 | 32 | element | La5Ga3 |
| Zr3Ta2Ga3 | -0.0005 | 0.007 | 16 | element | Zr3Ti2Ga3 |
| BaLa6RhI12 | -0.0356 | 0.009 | 20 | element | SrLa6OsI12 |
| Ti3Zn3Rh2 | 0.0056 | 0.039 | 8 | element | Ti3In3Rh2 |
| Sc5Al3 | 0.0142 | 0.026 | 16 | element | Y5Ga3 |
| Li8In3 | 0.0027 | 0.005 | 11 | element | Li8Pb3 |
| Ti5Te6 | 0.0265 | 0.197 | 33 | element | Zr5Te6 |
| Ca2Re2O7 | 0.0385 | 0.049 | 22 | element | Ca2Os2O7 |
| ZnAuF5 | 0.0283 | 0.101 | 7 | element | CuAuF5 |
| Tl(Ag3S2)2 | 0.0187 | 0.084 | 11 | element | Tl(Cu3S2)2 |
| Hf4As3 | 0.0291 | 0.093 | 28 | element | V4As3 |
| TlSbPd | 0.0701 | 0.021 | 24 | element | TlSbAu |
| Sc3Al5 | 0.0347 | 0.042 | 32 | element | Sc3Ga5 |
| LaGa6Au | -0.0065 | 0.000 | 8 | element | LaGa6Pd |
| K2La6IrI12 | -0.0158 | 0.002 | 42 | element | K2La6OsI12 |
| CuHg4 | 0.0755 | 0.144 | 5 | element | Hg4Pt |
| Ca4MgGa3 | 0.0393 | 0.027 | 32 | element | Ca4MgAl3 |
| Tl5S3 | 0.0601 | 0.066 | 32 | element | Tl5Se3 |
| Zr6Sb2Rh | 0.0174 | 0.000 | 9 | element | Zr6Sb2Pt |
| Ba3Ga5 | 0.0506 | 0.015 | 16 | element | Ba3Al5 |
| Li2OsO3 | 0.033 | 0.023 | 12 | element | Li2RuO3 |
| InSiAs2 | 0.0735 | 0.209 | 8 | element | ZnGeAs2 |

Showing 40 of 83; the full list is in `predicted_elsewhere.csv`.

## Coverage

Novelty was checked for the chemical composition only, as of 2026-12-14 (UTC), against: the Materials Project (release 2026.09.28, local index); MC3D (offline list of experimentally known stoichiometric inorganics derived from ICSD 2017.2, MPDS and COD); the UCI SuperCon list (offline); Alexandria PBE (computed structures); the Crystallography Open Database; NEMAD (literature-mined magnetic, thermoelectric and superconductor tables); PubChem; an OpenAlex title/abstract search. In this run pubchem gave no usable answer for 172 of 172 compositions; the OpenAlex search was run or reused for 0 of 172 compositions (it is metered and is skipped when stronger evidence exists). Not checked, because they cannot be reached from this program: ICSD, Pauling File, OQMD, AFLOW, JARVIS, GNoME, NOMAD, patents. "Unknown" therefore means "not found in the sources listed", not "proven to be new".

Alexandria lookups for candidates outside the shortlist: Novelty was checked for the chemical composition only, as of 2026-12-14 (UTC), against: Alexandria PBE (computed structures). Switched off for this run: mp, mc3d, uci, cod, nemad, pubchem, openalex. Not checked, because they cannot be reached from this program: ICSD, Pauling File, OQMD, AFLOW, JARVIS, GNoME, NOMAD, patents. "Unknown" therefore means "not found in the sources listed", not "proven to be new".

Literature searches completed after the run with `umgen recheck` for 0 further unknown candidates and 78 left inconclusive by a failed source: Novelty was checked for the chemical composition only, as of 2026-12-14 (UTC), against: the Materials Project (release 2026.09.28, local index); MC3D (offline list of experimentally known stoichiometric inorganics derived from ICSD 2017.2, MPDS and COD); the UCI SuperCon list (offline); Alexandria PBE (computed structures); the Crystallography Open Database; NEMAD (literature-mined magnetic, thermoelectric and superconductor tables); PubChem; an OpenAlex title/abstract search. In this run pubchem gave no usable answer for 78 of 78 compositions; openalex gave no usable answer for 4 of 78 compositions; the OpenAlex search was run or reused for 78 of 78 compositions (it is metered and is skipped when stronger evidence exists). Not checked, because they cannot be reached from this program: ICSD, Pauling File, OQMD, AFLOW, JARVIS, GNoME, NOMAD, patents. "Unknown" therefore means "not found in the sources listed", not "proven to be new".

## What was not checked

- No DFT calculation was run. All energies come from a machine-learned potential trained on DFT data.
- Dynamic stability (phonons) is only checked for candidates listed with a phonon result.
- Compositional disorder: an ordered model here may correspond in reality to a disordered solid solution or alloy that is already known. This was the main failure of published discovery claims.
- Synthesizability: no reaction pathway, precursor or kinetic consideration.
- Temperature and pressure: all energies are for zero temperature and zero pressure.
- Magnetic order: the potential is given no magnetic configuration; errors are larger for transition-metal oxides and fluorides.
- Databases that could not be reached: ICSD, Pauling File, OQMD, AFLOW, JARVIS, GNoME, NOMAD, patents.

## Files

- `unknown_candidates.csv`: the ranked list above, complete, with decomposition products and per-source results
- `predicted_elsewhere.csv`: candidates already in Alexandria
- `known_or_inconclusive.csv`: candidates found in experimental or literature sources, or whose check failed
- `controls.csv`: known-answer controls with the Materials Project value next to the prediction
- `candidates.jsonl`: every candidate drawn, including rejected ones with the reason
- `cifs/`: one structure file per unknown candidate
- `run.json`: configuration, database versions, funnel counts, validation metrics and the coupling model's scores

Reproduce with: `umgen run --n 400 --seed 2 --parents metal --exclude magnetic --out results/seed-2-metal --workers 4 --phonons-top 8`
