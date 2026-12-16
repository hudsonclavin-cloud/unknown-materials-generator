# Unknown materials generator

A seeded random generator of hypothetical inorganic crystals of at most 50 atoms per cell. Each draw is
checked for basic physical plausibility, relaxed with a machine-learned interatomic potential, placed on
the Materials Project convex hull, and searched for in eight databases and literature indexes. What comes
out is a ranked list of compounds that **no source checked has seen** and that the potential predicts to
be stable or nearly so.

**Every entry it produces is a proposed hypothetical compound, unverified.** Nothing here has been
confirmed by DFT or by experiment. Read [What the words mean](#what-the-words-mean) before using a result.

The explorer page in [`web/`](web/) runs the generator itself. Started with one of the launchers in
[Run it yourself](#run-it-yourself), it shows a set-up checklist and a **Start the run** button: choose the
parents, the number of draws and the checks, press Start, and watch each stage tick by with the time left.
The finished run opens in the same page, with buttons for the follow-up steps (literature search, phonon
checks, superconductivity estimates, a zip of everything). Opened as a plain file or as the published copy,
the page shows the finished runs only. `umgen web RUN_DIR [RUN_DIR ...]` writes that read-only copy;
`web/standalone.html` carries its data inside it, so a double-click is enough.

## Run it yourself

After the one start step below, everything happens in the page: no commands to type. The physics engine
(MatterSim) is published for Linux and for Apple-silicon Macs only, so on Windows the page's server runs
inside Linux (Windows Subsystem for Linux), and the browser stays the Windows one.

A Materials Project API key is needed once: it is free from your dashboard at
[next-gen.materialsproject.org/api](https://next-gen.materialsproject.org/api) after signing in. Paste it
into the page's set-up list; the page has a **Check** button for it.

### In the browser, nothing to install (GitHub Codespaces): recommended

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/hudsonclavin-cloud/unknown-materials-generator?quickstart=1)

1. Press the button, sign in to GitHub, and choose **Create codespace** (4 cores or more).
2. GitHub offers a box for `MP_API_KEY`. Paste the key there, or leave it empty and paste it into the page.
3. Wait for the set-up: about 5 minutes the first time. The page then opens in a new tab. If the browser
   blocked the tab, open the **Ports** panel at the bottom and click the globe beside "umgen page".
4. In the page: **Download** the Materials Project data once (about 5 minutes), then **Start the run**.

A codespace can stop itself after 30 idle minutes, which ends a run. Before a long run, set the idle timeout
to 240 minutes at [github.com/settings/codespaces](https://github.com/settings/codespaces). A stopped run is
not lost: reopen the codespace and press **Resume** on it. GitHub's free allowance is a fixed number of
core-hours a month (120 when this was written, so 30 hours on a 4-core machine); 1,000 draws take about two of those hours.

### Windows

1. On the GitHub page choose **Code**, then **Download ZIP**, and extract it (right-click, **Extract All**).
2. In the extracted folder double-click **Start umgen (Windows)**. If Windows asks whether to run it,
   choose **Run** (or **More info**, then **Run anyway**).
3. The first time, it offers to install Ubuntu, Microsoft's Linux for Windows. Type `y`, approve the
   administrator prompt, pick a Linux user name and password when Ubuntu asks, restart the computer, and
   double-click **Start umgen (Windows)** again.
4. The set-up downloads about 1 GB (2.5 GB once installed) and takes 5 to 15 minutes the first time; then the page opens in your
   browser. Later starts take seconds.

Keep the black window open while you use the page: closing it stops the server (a run in progress can be
resumed). Runs are written to the `results` folder next to the launcher, where Explorer can open them.
This launcher has been checked only on Linux so far, not yet on a Windows computer.

### Mac (Apple silicon) or Linux

```bash
git clone https://github.com/hudsonclavin-cloud/unknown-materials-generator
cd unknown-materials-generator
./start-umgen.sh
```

The script installs [uv](https://docs.astral.sh/uv/) if needed, makes `.venv` with Python 3.12 or later
(downloading one if the computer has none), installs the CPU build of PyTorch and the rest, and opens the
page. Running it again skips the install unless `pyproject.toml` changed.

### What the page does

- **Set-up list**: the Materials Project key (with a check against the API), the Materials Project data,
  the physics engine, and the optional superconductivity estimate (Alexandria's electron-phonon release,
  about 5 GB streamed and 45 minutes once). Each missing piece has its own button.
- **New run**: all, metallic or intermetallic parents; 10 to 2,000 draws with a time estimate for this
  computer; a seed (or the dice for a random one); phonon checks; no magnetic elements. **More options**:
  workers, hull limit, literature searches, rounds, atoms per cell, sources, no superconductivity estimate.
- **While it runs**: every stage with its count and time left, the log, and **Stop**. Stopping keeps what
  is saved; **Resume** continues from there.
- **After a run**: finish the literature search, retry sources that failed, phonon-check the best 8, add
  superconductivity estimates, download the run as a zip. Each candidate's panel adds **Check its
  vibrations (phonons)** and **Write the DFPT input (zip)** for Quantum ESPRESSO.

### How the local server is kept private

`umgen serve` listens on this computer only (127.0.0.1). It answers only requests addressed to it by its
own name and port, which stops a web site from reaching it by renaming itself (DNS rebinding). Every action
needs a random token that the server writes into the page it serves, so another site open in the same
browser cannot start jobs, and it refuses requests sent from other sites. It runs only the umgen commands
the page offers, with each option checked. The API key is kept in the cache folder's `settings.json`,
readable by your user only; it is never sent back to the page and is masked in the logs.

### Command line

The same steps without the page. In a terminal on Linux or a Mac, or in **Ubuntu** from the Windows Start
menu (there the program is in `~/.umgen/venv` and the cache in `~/.umgen/cache`):

```bash
source .venv/bin/activate            # Windows/Ubuntu: source ~/.umgen/venv/bin/activate
export MP_API_KEY=your-key-here      # or save it once in the page
umgen index                          # once: Materials Project index (~4 min, ~315 requests) + 3,000 parent structures
umgen run --n 400 --seed 0           # draw, gate, relax, place on hull, check novelty, report
umgen run --n 400 --seed 2 --parents metal --exclude magnetic   # only metallic parents; phonon checks by estimated Tc
umgen recheck results/seed-0         # finish the metered literature search the run's allowance did not reach
                                     #   --failed: also redo candidates a source outage left inconclusive
umgen phonons results/seed-0         # dynamic-stability checks after the run (--top 8, --by tc or hull)
umgen phonons results/seed-2-metal --cid Ta8C5   # one candidate, by id or formula
umgen check Li3YCl6 Tb2O2SO4         # novelty cascade for given formulas
umgen web results/seed-0 results/seed-2-metal    # read-only explorer data, plus web/standalone.html
umgen serve --open                   # the page with the Run button (what the launchers start)

umgen eph data                       # once: Alexandria's electron-phonon release (93 files, ~5 GB streamed, ~15 min)
umgen eph train                      # once: coupling surrogate + metal gate (~30 min on 4 cores)
umgen eph apply results/seed-0       # add superconductivity estimates to a finished run (new runs get them automatically)
umgen eph qe results/seed-2-metal s2-r1-element-00110 --out results/seed-2-metal/qe   # Quantum ESPRESSO inputs (Ta8C5)
umgen eph moments run.a2f            # lambda, omega_log, omega_2, Tc from an EPW a2F file
umgen eph lambda lambda              # Tc from matdyn.x's lambda table
```

Candidate ids (`cid`) are the second column of `unknown_candidates.csv`. The MatterSim checkpoint is
fetched with git from github.com/microsoft/mattersim on first use. A run of 1,000 draws takes about 1.5 to
2 hours on 4 CPU cores; relaxation is most of it. Windows' own PowerShell cannot run these commands:
MatterSim has no Windows build, so they run in Ubuntu.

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
   or hydrogen (`--allow-hydrogen` to include it). `--parents metal` or `intermetallic` draws only from
   the metallic ones ([Metallic parents](#metallic-parents---parents-metal-or-intermetallic)).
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
candidates the run's 200-search OpenAlex allowance had not reached, then `umgen eph apply results/seed-1`
to add superconductivity estimates (see below). Browse it in the explorer page.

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

## Superconductivity estimate (electron-phonon coupling)

Every candidate that reaches the hull also gets an estimate of whether it could be a conventional
(phonon-mediated) superconductor. The method follows the companion repository RT-SuperConductor; the
coupling data are Alexandria's PBEsol phonon and electron-phonon release (Gao et al., Nat. Commun. 2025,
CC BY 4.0).

What a candidate gets, in `unknown_candidates.csv`, `REPORT.md` and the explorer page:

1. **p(metal)**, the chance it conducts like a metal, from a classifier trained on the Materials
   Project's GGA metal flag (104,693 compositions; held-out AUC 0.946). Insulators have no
   phonon-mediated superconductivity unless they are doped, so they get no Tc.
2. **lambda, omega_log, Tc** for likely metals, with an 80 % range. These come from an ensemble of 5
   gradient-boosted tree models on 106 composition and structure descriptors, fitted on 18,119 of
   23,786 dynamically stable Alexandria calculations (the rest are held out). Tc is the full Allen-Dynes equation at mu* = 0.10, the
   same target RT-SuperConductor's network learned.
3. **Flags**: larger than any training cell, elements seldom seen in training, possibly magnetic
   elements, members disagree, the direct Tc and the Tc rebuilt from lambda and omega_log disagree, and `eph_estimate_meets_rung4_bar`
   (estimated Tc of at least 2 K at mu* = 0.13 with no imaginary mode in umgen's phonon check, the bar
   RT-SuperConductor sets before a DFPT calculation).

Held-out scores. The split is RT-SuperConductor's: a hash of each compound's element set, so whole
chemical systems are unseen. The test split was scored once, after all choices were made on the validation split.

| | this surrogate (4 CPU cores, about 30 min from scratch, 5 of them fitting) | RT-SuperConductor CGCNN ensemble (GPU, 5.75 h) |
|---|---|---|
| test rows | 3,303 | 3,303 |
| Tc mean absolute error, K (always guessing the median: 5.38) | 2.44 | 2.095 (5.376) |
| Spearman rank correlation of Tc | 0.876 | 0.895 |
| AUC, Tc of 10 K or more | 0.949 | 0.951 |
| AUC, Tc of 20 K or more | 0.953 | 0.961 |
| lambda mean absolute error | 0.124 | 0.112 |
| ln omega_log mean absolute error | 0.134 | 0.122 |
| 80 % range covers the true Tc | 83 % | n/a |

RT-SuperConductor's GPU graph network is better: its Tc error is 2.10 K against 2.44 K here, 16 %
lower, and it ranks slightly better. Its weights are not in its repository, so umgen cannot load it. The
tree ensemble trains on a CPU in about half an hour, and anyone can rebuild it with `umgen eph train`. If
the network's weights are published, swapping them in is the obvious upgrade.

On umgen's own relaxed structures, the only known answers are few. The gate called 34 of the 36
Materials Project controls right (all 7 metals; 2 insulators called metals). Only two seed-1 compositions
have an Alexandria coupling, both controls: AlC (estimated 6.4 K, range 3.0 to 12.8; DFPT 4.7 K) and
PdO (0.17 K; DFPT 0). Both are inside their ranges, but two points cannot measure the Tc error on
generated structures.

Known blind spots:
- The gate copies GGA, which calls some magnetic or strongly correlated salts (open-shell 3d halides,
  for example) metals when they are insulators in reality.
- Magnetism is not modelled. `eph_magnetic_elements` marks likely metals containing Cr, Mn, Fe, Co, Ni or
  an open-4f lanthanide; local moments usually suppress conventional superconductivity.
- The estimate assumes the structure is dynamically stable, and most candidates have no phonon check.

How far to trust it on these candidates. The scores above come from small, dynamically stable cells that
someone already chose to calculate. The training cells have a median of 6 sites, and 2 % have 20 or more.
umgen's metals have a median of 30 sites and are mostly unchecked for dynamic stability. Read a high
estimate as a reason to run the real calculation, not as a result.

Results on `results/seed-1`:
- 42 of the 310 unknown candidates are expected to be metals.
- 3 of them have an estimated Tc of 2 K or more: Be13Ni (4.3 K, 80 % range 1.9 to 9.0, 14 sites),
  La5Co2Si3 (2.7 K, 1.0 to 5.9, 20 sites) and Nd7Al7Os6 (2.0 K, 0.6 to 4.6, 40 sites). All three contain a
  possibly magnetic element (Ni, Co, Nd), and none has a phonon check.
- None meets the rung-4 bar with a completed phonon check.

This run was not aimed at superconductors: 254 of its 310 unknowns contain anions and come from
insulating parents. An estimate of a few kelvin, with that range, is not a reason to expect a
superconductor.

### The real calculation: `umgen eph qe`

`umgen eph qe RUN_DIR CID --out DIR` writes the inputs of RT-SuperConductor's DFPT chain for one
candidate: `relax.in`, then `run/scf_fit.in`, `scf.in`, `ph.in` (`electron_phonon = 'interpolated'`),
`q2r.in` and `matdyn.in` (`la2F`), with `smoke-edits.tsv`, `chain.conf`, a CIF and `package.json`
(provenance, meshes, pseudopotential checksums, notes). The settings are the repository's: 90 Ry,
Marzari-Vanderbilt smearing of 0.02 Ry, k spacing 0.15 per angstrom, q a divisor of k, matdyn's mesh
twice k. Put `--out` at RT-SuperConductor's `data/benchmarks/candidates` so `chain.conf` finds `../pp`.
The package writes `PRECHECK_FAILED.txt` when umgen's phonon check found imaginary modes or the gate
expects an insulator. Relax with `relax.in` first, then write the package again with
`--relaxed relax.out`. DFPT cost grows roughly as the cube of the atom count: the packages
RT-SuperConductor has run have 3 to 9 atoms, and seed-1's metals have 7 to 50 (median 30).

Then `umgen eph lambda lambda` reads matdyn's output and `umgen eph moments prefix.a2f` reads EPW's.

### What checking the formulas found

These checks were run against Alexandria's own numbers and RT-SuperConductor's code, and are covered by
`tests/test_eph.py`.

- **Two different "Allen-Dynes" values.** Alexandria's `TcMcMillan` is the modified McMillan equation,
  omega_log/1.2 · exp(−1.04(1+λ)/(λ−μ*(1+0.62λ))). This is what EPW prints as "Allen-Dynes Tc" and what
  RT-SuperConductor's chain report and `allen_dynes` compute (largest difference 0.0005 K). Alexandria's
  `TcAllenDynes` is the full equation, with the strong-coupling and shape factors f1·f2 (largest
  difference 0.003 K over 2,331 values). RT-SuperConductor's network learned the full equation, but its
  DFPT report uses the short one. The two differ by about 6 % at λ = 0.84 and by 30 to 80 % above
  λ = 2. umgen reports both, labelled.
- **Broadening.** Alexandria's headline λ is the 0.030 Ry electronic broadening (column `dos6`; median
  difference 0.04 %). RT-SuperConductor's chain report takes 0.020 Ry, so a DFPT value read that way
  sits higher than the surrogate's scale. `umgen eph lambda` defaults to 0.030 and prints every row.
- **Low-frequency cut.** Integrating λ = 2∫α²F/ω with a 0.2 meV cut (RT-SuperConductor's
  `epw_diagnostics moments`) agrees with Alexandria to a median 0.04 %, but on its worst spectrum it is
  94 % off: near-zero frequencies make 1/ω blow up. A 1 meV cut with the trapezoid rule brings the worst
  case to 7 %. umgen uses the 1 meV cut and reports the share of λ that the cut leaves out.

## Metallic parents (`--parents metal` or `intermetallic`)

```bash
umgen run --n 400 --seed 2 --parents metal --exclude magnetic --phonons-top 8 --out results/seed-2-metal
```

A default run draws parents from all 26,674 usable Materials Project structures, and 85 % of its draws go
to the ionic and orbit arms, which need oxidation states. Intermetallics have none, so in `results/seed-1`
only 42 of the 310 unknown candidates (14 %) are expected to be metals, the only ones a superconductivity
estimate applies to. `--parents` changes where the parents come from:

| `--parents` | parents (structure types) | which |
|---|---|---|
| `all` (default) | 26,674 (4,028) | every experimentally observed structure within 0.05 eV/atom of the hull, up to 50 sites |
| `metal` | 14,211 (1,914) | those the Materials Project's GGA/GGA+U calculation calls metallic |
| `intermetallic` | 10,875 (1,061) | those metals without H, N, O, S, Se, Te or a halogen; borides, carbides, silicides and metal pnictides stay in |

With either metallic set the run also changes four things:

* **Element arm on every metallic parent.** It replaces whole elements by similar ones and normally leaves
  parents with a charge model to the ionic and orbit arms; here it takes those too, since a metal's
  electrons are not counted per ion.
* **Its own arm weights** unless `--arms` is given: `metal` uses element 0.70, ionic 0.15, orbit 0.15;
  `intermetallic` uses the element arm alone. No de novo arm: it draws no parents.
* **Phonon checks by estimated Tc** unless `--phonons-by hull`: the `--phonons-top` places go to the unknown
  expected metals with the highest estimated Tc, those with a magnetic element last, and the rest in hull order.
* **Recycling** (`--rounds` above 1) feeds back only survivors the metal gate expects to be metals (and, for
  `intermetallic`, free of anion formers).

`--exclude magnetic` leaves out Cr, Mn, Fe, Co, Ni and the open-4f lanthanides Ce to Tm. The coupling
surrogate does not model magnetism, which usually suppresses conventional superconductivity. It also halves
the pool: 5,629 metallic parents (1,337 types) remain; 60 % of the Materials Project's metallic parents
contain one of these elements.

**How the weights were set.** Each arm made 400 seeded draws on each parent set offline. The composition-only
metal gate of the coupling model then scored the unrelaxed candidates:

| parent set | arm | draws that give a candidate | candidates expected to be metals |
|---|---|---|---|
| all | ionic / orbit / element / de novo | 58 % / 51 % / 39 % / 95 % | 17 % / 14 % / 72 % / 55 % |
| metal | ionic / orbit / element | 30 % / 31 % / 100 % | 30 % / 50 % / 74 % |
| intermetallic | ionic / orbit / element | 0 % / 0 % / 100 % | n/a / n/a / 96 % |

The ionic and orbit arms work only on metallic oxides and chalcogenides, and give fewer metals there. They
keep a 30 % share of the draws in `metal` mode, about 12 % of its candidates, for variety. With these
weights, about 70 % of `metal` candidates and 96 % of `intermetallic` ones are expected metals at the
draw, against about 23 % with all parents.

**What it does not do.** A metallic parent does not make a metallic candidate: one in four element swaps on
a metallic parent is expected to open a gap. The metallic call is the Materials Project's GGA, which calls
some magnetic or strongly correlated salts metals that are insulators in reality, so the `metal` set contains
a few of them. And a metal is not a superconductor: most metals have a Tc below 1 K, and the estimate's
typical error is 2.4 K.

### The first metallic run: `results/seed-2-metal`

`umgen run --n 400 --seed 2 --parents metal --exclude magnetic --phonons-top 8 --out results/seed-2-metal`
(30 minutes on 4 CPU cores), compared per 100 draws with `results/seed-1`:

| per 100 draws | seed-1, all parents | seed-2, metallic parents |
|---|---|---|
| within 0.1 eV/atom of the hull | 38 | 43 |
| of those, already computed in Alexandria | 4.6 | 21 |
| of those, found in no source | 31 | 18.5 (PubChem pending, see below) |
| of those, expected metals | 4.2 | 12 |
| of those, estimated Tc of 2 K or more | 0.3 | 2 |

The trade is the expected one. Metallic chemistry near known structure types is well mapped: Alexandria had
already computed 48 % of the near-hull candidates (12 % in seed-1), because its authors decorated metallic
prototypes systematically, with the same kind of element swap this mode makes. What remains is three
times richer in metals per draw and holds about seven times as many estimates of 2 K or more, and none of
them contains a magnetic element; seed-1's three all did. (Seed-2 counts are after the literature recheck
described below.)

**PubChem was down for the whole novelty stage** (HTTP 503 on every request). A failed source makes a
verdict inconclusive, never unknown, so the run reports 0 unknown and 78 inconclusive candidates, all of
them missed by the other sources that were asked (the literature search goes only to candidates that are
otherwise unknown). `umgen recheck results/seed-2-metal --failed` asks again and settles them; until then
they are listed under "Check incomplete" on the explorer page.

The run made no phonon checks, since those go to unknown candidates and there were none. `umgen phonons
results/seed-2-metal --top 8` ran them afterwards on the eight pending expected metals with the highest
estimated Tc:

| formula | parent (swap) | Tc estimate, K (80 % range) | Tc at μ* 0.13 | λ | E above hull, eV/atom | atoms | novelty |
|---|---|---|---|---|---|---|---|
| Li12Ti12SO23 | LiTiO2 (one O→S orbit) | 7.5 (3.5–14.8) | 10.5 | 0.82 | 0.047 | 48 | missed by 7 sources, PubChem pending |
| Nb4WS8 | Nb4VS8 (V→W) | 3.7 (1.5–7.7) | 2.7 | 0.57 | 0.062 | 26 | missed by 7 sources, PubChem pending |
| Ta8N | V8N (V→Ta) | 3.5 (1.4–7.5) | 2.5 | 0.58 | −0.015 | 18 | in the literature (1975) |
| Nb4GaC3 | Nb4AlC3 (Al→Ga) | 3.3 (1.3–7.0) | 2.2 | 0.49 | 0.006 | 16 | in the literature (3 works) |
| Hf9Se2 | Zr9S2 (Zr→Hf, S→Se) | 2.9 (1.1–6.3) | 1.4 | 0.53 | 0.088 | 44 | missed by 7 sources, PubChem pending |
| Ta3GaS6 | Ta3SnS6 (Sn→Ga) | 2.9 (1.1–6.3) | 2.4 | 0.59 | −0.027 | 20 | missed by 7 sources, PubChem pending |
| Ta4Ga3W | Zr4NbGa3 (Zr→Ta, Nb→W) | 2.3 (0.8–5.2) | 0.9 | 0.47 | 0.007 | 16 | missed by 7 sources, PubChem pending |
| Ta8C5 | Ti8C5 (Ti→Ta) | 2.1 (0.7–4.8) | 2.5 | 0.52 | 0.033 | 13 | missed by 7 sources, PubChem pending; a nearby Ta–C composition is known |

All eight are dynamically stable with the potential. Six meet the bar RT-SuperConductor sets for a real
DFPT calculation (stable, expected metal, Tc of 2 K or more at μ* = 0.13); seed-1 had none. The literature
search then found two of those six already published, which is what it is for. That leaves four, Li12Ti12SO23,
Nb4WS8, Ta3GaS6 and Ta8C5, as the run's best case for `umgen eph qe`. Li12Ti12SO23 carries the
`eph_members_disagree` flag and has 48 atoms, where the training set's median is 6; its estimate is the
least certain of the four. Its parent chemistry is Li–Ti–O, home of the spinel superconductor LiTi2O4
(about 11 K), which is consistent with the estimate but proves nothing about it.

`umgen recheck results/seed-2-metal --failed` (run once, PubChem still down) gave all 78 inconclusive
candidates their literature search and moved four to "in the literature": Ta8N, Nb4GaC3, Rb2(CuTe)5 and
Bi2Br9. The last is probably a false match, since Bi2Br9 is also the anion of salts like Cs3Bi2Br9; a false
literature match costs a candidate, never invents one. The other 74 wait for PubChem, after which the same
command settles them.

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
`run.json` (configuration, versions, funnel, validation, the coupling model's held-out scores). The CSVs
carry `p_metal`, `eph_lambda`, `eph_omega_log_k`, `eph_tc_k`, `eph_tc_80pct_k` and `eph_flags`; the
coupling values are filled only for candidates expected to be metals. `run.json` also records the parent set
and its size (`parent_pool`), and each phonon-checked candidate why it was picked (`meta.phonon_pick`).

## Data and licences

Materials Project (CC BY 4.0), Alexandria (CC BY 4.0), Alexandria's PBEsol phonon and electron-phonon release
(CC BY 4.0, Gao et al., Nat. Commun. 2025, doi:10.1038/s41467-025-63702-w; downloaded to the local cache, not
redistributed here; `tests/data/eph` holds three of its spectra), Crystallography Open Database (CC0), MC3D (CC BY 4.0,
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
- McMillan, Phys. Rev. 1968, doi:10.1103/PhysRev.167.331; Allen and Dynes, Phys. Rev. B 1975, doi:10.1103/PhysRevB.12.905 (Tc equations)
- Gao et al., Nat. Commun. 2025, doi:10.1038/s41467-025-63702-w (Alexandria electron-phonon data)
- Poncé et al., Comput. Phys. Commun. 2016, doi:10.1016/j.cpc.2016.07.028 (EPW); Giannozzi et al., J. Phys.: Condens. Matter 2017, doi:10.1088/1361-648X/aa8f79 (Quantum ESPRESSO)
- Wang, Botti and Marques, npj Comput. Mater. 2021, doi:10.1038/s41524-020-00481-6
- Szymanski and Bartel, arXiv:2501.02144 (2025, preprint)
- Davies et al., Chem 2016, doi:10.1016/j.chempr.2016.09.010 (SMACT)
- Cavignac et al., J. Phys. Mater. 2026, doi:10.1088/2515-7639/ae6620 (Alexandria)
- Jain et al., APL Mater. 2013, doi:10.1063/1.4812323 (Materials Project)
- Yang et al., arXiv:2405.04967 (2024) (MatterSim)
