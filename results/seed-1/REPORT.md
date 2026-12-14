# umgen run report (seed 1)

**Every entry below is a proposed hypothetical compound, unverified.** Nothing here has been confirmed by a DFT calculation or by experiment. The energies come from a machine-learned potential, and "not found" means not found in the sources listed under Coverage.

## Result

- Candidates drawn: 1000 (after removing duplicates)
- Passed the geometry gates: 929
- Composition already in the Materials Project: 114 (of which 37 were relaxed anyway as known-answer controls)
- Relaxed without a hard failure: 843
- New to the Materials Project and predicted within 0.10 eV/atom of its hull: 380
- Of those, by novelty verdict: unknown 310, already computed elsewhere 46, in the literature 14, experimentally known 5, inconclusive 5

Materials Project database version 2026.09.28; hull type MP GGA_GGA+U 2026.09.28; potential mattersim-1m; run finished 2026-12-14T07:11:22Z UTC.

## Funnel by generator arm

| arm | attempts | generated | plausible | already in MP | relaxed | within limit | unknown |
|---|---|---|---|---|---|---|---|
| denovo | 83 | 80 | 77 | 20 | 62 | 7 | 2 |
| element | 172 | 68 | 67 | 8 | 61 | 36 | 25 |
| ionic | 791 | 457 | 409 | 81 | 350 | 147 | 99 |
| orbit | 716 | 395 | 376 | 5 | 370 | 190 | 184 |

## How far to trust the numbers

`p_stable` calibration: **alexandria**. logistic fit on 109 known-answer cases (78 within 0.10 eV/atom of the hull)

| known-answer set | threshold eV/atom | cases | predicted within | truly within | precision | recall |
|---|---|---|---|---|---|---|
| controls (compositions in the Materials Project) | 0.05 | 36 | 19 | 19 | 1.00 | 0.66 |
| controls (compositions in the Materials Project) | 0.10 | 36 | 24 | 23 | 0.96 | 0.77 |
| Alexandria (compositions absent from MP, DFT hull distance from Alexandria) | 0.05 | 109 | 42 | 33 | 0.79 | 0.57 |
| Alexandria (compositions absent from MP, DFT hull distance from Alexandria) | 0.10 | 109 | 57 | 52 | 0.91 | 0.67 |

For the 7 controls whose relaxed structure matches a Materials Project polymorph, the mean absolute error of the predicted hull distance is 0.028 eV/atom (mean signed error 0.017).

Both known-answer sets are easier than the real task. Compositions that someone already chose to compute are more likely to be stable than a fresh random draw (selection bias), and the potential was trained on data resembling these databases. Read the precision values as upper bounds.

| predicted p_stable | cases | mean predicted | observed fraction stable |
|---|---|---|---|
| 0.0-0.2 | 5 | 0.09 | 0.20 |
| 0.2-0.4 | 5 | 0.29 | 0.40 |
| 0.4-0.6 | 8 | 0.50 | 0.38 |
| 0.6-0.8 | 39 | 0.72 | 0.62 |
| 0.8-1.0 | 52 | 0.85 | 0.92 |

## Unknown candidates, no close relative found (tier A)

Not found in any source checked, predicted within the hull-distance limit, and no lanthanide twin, near composition or similar-ion parent was flagged. Ranked by score.

| # | formula | score | p_stable | E above hull | sites | space group | arm | parent | flags |
|---|---|---|---|---|---|---|---|---|---|
| 1 | BaRe2F12 | 85.4 | 0.889 | -0.0595 | 15 | P1 (1) | ionic | BaSb2F12 (mp-aaabford) | none |
| 2 | Ba5HfRh4O15 | 83.4 | 0.866 | -0.0186 | 50 | P6_3/mmc (194) | ionic | Cs5CaNi4F15 (mp-aaabfruz) | none |
| 3 | Sb2TeBr14 | 82.7 | 0.858 | -0.0059 | 17 | P1 (1) | ionic | Ni(NF7)2 (mp-aaaabpdm) | none |
| 4 | B3Pb6Cl2O9F | 82.0 | 0.841 | 0.0192 | 42 | P6_3cm (185) | orbit | BPb2O3F (mp-aaacqlez) | none |
| 5 | Sc2Cu2SiGe3O13 | 81.5 | 0.836 | 0.0259 | 42 | P2_1/m (11) | orbit | Sc2Cu2Ge4O13 (mp-aaaabdnh) | none |
| 6 | ZnSi6Pb2O15 | 81.3 | 0.83 | 0.0351 | 48 | C2/c (15) | ionic | Cs2Ti(Si2O5)3 (mp-aaabfvps) | none |
| 7 | La2Pd2S4O | 81.3 | 0.823 | 0.0433 | 18 | P4_2/m (84) | orbit | La2Pd2O5 (mp-aaabfwxo) | none |
| 8 | Ba7Al6CdF34 | 80.8 | 0.856 | -0.0019 | 48 | C2/m (12) | ionic | Ba7MnFe6F34 (mp-aaaabhgu) | none |
| 9 | RbHg4(PO4)3 | 80.7 | 0.848 | 0.0101 | 40 | P1 (1) | ionic | TlNi4(PO4)3 (mp-aaaboczr) | none |
| 10 | K4TiSi12RuO30 | 80.4 | 0.843 | 0.0167 | 48 | P-1 (2) | orbit | K2Ti(Si2O5)3 (mp-aaaaakad) | none |
| 11 | KNaCa2(CO3)3 | 80.1 | 0.837 | 0.0256 | 16 | Amm2 (38) | orbit | Na2Ca2(CO3)3 (mp-aaabfsod) | none |
| 12 | RbNa2In(IO3)6 | 80.0 | 0.84 | 0.0208 | 28 | P-1 (2) | orbit | Rb3In(IO3)6 (mp-aaacpwlu) | none |
| 13 | SrPt(IO3)4 | 79.7 | 0.826 | 0.0404 | 18 | P1 (1) | ionic | BaPd(IO3)4 (mp-aaackymw) | none |
| 14 | Na2Cd2Si8O19 | 79.5 | 0.832 | 0.032 | 31 | C2 (5) | ionic | K2Zn2Si8O19 (mp-aaabfvcx) | none |
| 15 | RbBe2As(PO5)2 | 79.3 | 0.87 | -0.0253 | 32 | C2/c (15) | orbit | RbBe2P3O10 (mp-aaabfsyz) | none |
| 16 | CaP2S2(OF3)4 | 79.1 | 0.858 | -0.0057 | 42 | Fdd2 (43) | ionic | CdAs2S2(OF3)4 (mp-aaabftwq) | none |
| 17 | CsTl2AuO2 | 79.0 | 0.828 | 0.0377 | 6 | P-1 (2) | ionic | KNa2CuO2 (mp-aaabfatj) | none |
| 18 | CsKHo2Be2F12 | 78.2 | 0.853 | 0.0018 | 36 | P2_1/m (11) | orbit | KHoBeF6 (mp-aaabfuri) | none |
| 19 | BaZr(CrBr6)2 | 78.2 | 0.82 | 0.0472 | 16 | P1 (1) | orbit | CrBr3 (mp-aaaabpas) | none |
| 20 | Ca2Nd(TeO3)3 | 78.1 | 0.845 | 0.0143 | 30 | P2_1 (4) | orbit | CaTeO3 (mp-aaaaazee) | none |
| 21 | RbNaCa2(SiO3)3 | 77.9 | 0.837 | 0.0258 | 32 | Pc (7) | orbit | Rb2Ca2(SiO3)3 (mp-aaacgbvl) | none |
| 22 | Na11PbS4NO17 | 77.6 | 0.787 | 0.0874 | 34 | Amm2 (38) | orbit | Na6S2O9 (mp-aaaaaxyi) | none |
| 23 | CsPbC2O6F | 77.4 | 0.839 | 0.0218 | 22 | R-3 (148) | ionic | BaSmC2O6F (mp-aaaaawht) | none |
| 24 | RbB(CO3)2 | 77.3 | 0.837 | 0.0249 | 10 | C2 (5) | orbit | Bi(BO2)3 (mp-aaaabiob) | none |
| 25 | Li4CoSn2Se7 | 76.8 | 0.804 | 0.0679 | 28 | Cc (9) | ionic | Li4MnGe2S7 (mp-aaacpwul) | none |
| 26 | LiSmBO3F | 76.7 | 0.829 | 0.0361 | 7 | Pm (6) | ionic | BaZnBO3F (mp-aaacjimk) | none |
| 27 | KV2Sb2Br11 | 76.2 | 0.855 | -0.0018 | 32 | P2_1/m (11) | ionic | CsNb4Cl11 (mp-aaabhdeg) | none |
| 28 | KPr2Sc5Cl24 | 75.9 | 0.894 | -0.0691 | 32 | P1 (1) | orbit | ScCl3 (mp-aaaabimn) | none |
| 29 | Rb6C2SO5F2 | 75.9 | 0.829 | 0.0366 | 32 | C2 (5) | orbit | Rb3CO3F (mp-aaaaamzm) | none |
| 30 | La(BeI3)3 | 75.9 | 0.778 | 0.098 | 26 | C222_1 (20) | ionic | Nd(PO3)3 (mp-aaaaaktk) | none |
| 31 | Na3In(SeO4)3 | 75.7 | 0.851 | 0.0052 | 38 | R-3 (148) | ionic | Na3Fe(SO4)3 (mp-aaacqcni) | none |
| 32 | BaIn3Br5 | 75.7 | 0.847 | 0.0108 | 36 | P4_1 (76) | ionic | Tl3PbCl5 (mp-aaaabtdv) | none |
| 33 | Sr11Si4SO18 | 75.6 | 0.826 | 0.0406 | 34 | C2 (5) | ionic | Ca11Si4SO18 (mp-aaabfpts) | none |
| 34 | Eu2AgPtO6 | 75.6 | 0.81 | 0.0606 | 10 | P-1 (2) | ionic | Sr2NiIrO6 (mp-aaacjjlm) | none |
| 35 | Mn(ReCl6)2 | 75.1 | 0.835 | 0.0279 | 15 | P1 (1) | ionic | BaSb2F12 (mp-aaabford) | none |
| 36 | TaP3Pb4F28 | 75.0 | 0.84 | 0.0207 | 36 | P1 (1) | orbit | TaPbF7 (mp-aaabfsfj) | none |
| 37 | Tb3InHgSe7 | 74.8 | 0.801 | 0.0708 | 24 | P6_3 (173) | ionic | Tb3CuSiS7 (mp-aaabfxdt) | none |
| 38 | Nb4CrSn(PCl20)2 | 74.6 | 0.876 | -0.0346 | 48 | P1 (1) | orbit | NbPCl10 (mp-aaaabpct) | none |
| 39 | MgTe(Pb3O5)2 | 74.5 | 0.828 | 0.0373 | 36 | P2_1 (4) | ionic | CdTe(Pb3O5)2 (mp-aaacqlpp) | none |
| 40 | GdTiSiO5 | 74.5 | 0.821 | 0.0466 | 16 | P-1 (2) | ionic | CaSiSnO5 (mp-aaabkqvf) | none |
| 41 | TiP2Cl2(O3F)4 | 74.5 | 0.805 | 0.067 | 42 | C2/c (15) | orbit | Ti(ClO4)4 (mp-aaaabqdl) | none |
| 42 | Y2SiP4S2O13 | 74.3 | 0.809 | 0.0616 | 44 | P2_12_12 (18) | orbit | Y2SiP4O15 (mp-aaacgbul) | none |
| 43 | La2Ga8O15 | 74.3 | 0.781 | 0.094 | 50 | P-1 (2) | ionic | La2B8O15 (mp-aaacgasq) | none |
| 44 | K6Cd3NiSn3Se13 | 74.1 | 0.791 | 0.083 | 26 | R3m (160) | orbit | K6Cd4Sn3Se13 (mp-aaaaajie) | none |
| 45 | Li3SbSO2 | 74.0 | 0.804 | 0.0674 | 28 | P1 (1) | orbit | Li3SbS3 (mp-aaacpyud) | none |
| 46 | Rb2LiBiSe3 | 73.9 | 0.811 | 0.0594 | 28 | P2_13 (198) | orbit | Rb3BiSe3 (mp-aaaabrdw) | none |
| 47 | Na4Tm2SnO7 | 73.9 | 0.799 | 0.0737 | 28 | C2/c (15) | ionic | Li4MnSn2Se7 (mp-aaacpwkn) | none |
| 48 | Ba2Ta5TlO15 | 73.8 | 0.848 | 0.0098 | 46 | P1 (1) | orbit | Ba3Ta5O15 (mp-aaaaawft) | none |
| 49 | LiV5Se8 | 73.8 | 0.815 | 0.0537 | 14 | P1 (1) | ionic | TlV5S8 (mp-aaaabrgd) | none |
| 50 | Rb2ZnB6O11 | 73.6 | 0.825 | 0.0415 | 40 | C2/c (15) | ionic | Na2ZnB6O11 (mp-aaacqbwj) | none |

Showing 50 of 226; the full list is in `unknown_candidates.csv`.

## Unknown candidates with a known close relative (tier B)

The composition was not found, but a close relative was. These are the most likely to be known under another name, or to be ordered models of a known disordered compound.

| # | formula | score | p_stable | E above hull | sites | space group | arm | parent | flags | close relative |
|---|---|---|---|---|---|---|---|---|---|---|
| 227 | Ba7SrCa4(BO3)8 | 83.6 | 0.852 | 0.0031 | 44 | P1 (1) | orbit | Ba2Ca(BO3)2 (mp-aaabfhft) | partial_substitution_of_similar_ions | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 228 | Eu3DyO6 | 83.5 | 0.878 | -0.0389 | 40 | Ia-3 (206) | orbit | Dy2O3 (mp-aaaaadmf) | partial_substitution_of_similar_ions;lanthanide_or_zr_hf_analogue_known | the same compound with another lanthanide (or Zr and Hf swapped) is known; part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 229 | BaNbSbF12 | 83.2 | 0.867 | -0.0202 | 15 | P1 (1) | orbit | BaSb2F12 (mp-aaabford) | partial_substitution_of_similar_ions | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 230 | Li8P8Pd3PtO28 | 82.1 | 0.855 | -0.001 | 48 | C2/m (12) | orbit | Li2P2PdO7 (mp-aaabjcci) | partial_substitution_of_similar_ions | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 231 | CsRb2In(IO3)6 | 82.0 | 0.847 | 0.0107 | 28 | P-1 (2) | orbit | Rb3In(IO3)6 (mp-aaacpwlu) | partial_substitution_of_similar_ions | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 232 | Na2NbSi4O11 | 80.2 | 0.844 | 0.0158 | 36 | I4/m (87) | ionic | Na2TiSi4O11 (mp-aaabfqxn) | near_known_composition | a composition within 0.05 atomic fraction is known |
| 233 | K3Rb(TeBr6)2 | 79.5 | 0.86 | -0.0091 | 36 | P1 (1) | orbit | K2TeBr6 (mp-aaaabhzf) | partial_substitution_of_similar_ions | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 234 | CsRbTi2F8 | 79.5 | 0.859 | -0.0075 | 24 | P4/nmm (129) | orbit | CsTiF4 (mp-aaabcspp) | partial_substitution_of_similar_ions | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 235 | KRb2LiP2O7 | 78.9 | 0.862 | -0.0115 | 26 | C222_1 (20) | orbit | K3LiP2O7 (mp-aaacgaow) | partial_substitution_of_similar_ions | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 236 | La3Nd(ReO5)2 | 78.7 | 0.854 | 0.0007 | 32 | P1 (1) | orbit | La2ReO5 (mp-aaaabotf) | partial_substitution_of_similar_ions;lanthanide_or_zr_hf_analogue_known | the same compound with another lanthanide (or Zr and Hf swapped) is known; part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 237 | CsRb2(NO3)3 | 78.7 | 0.845 | 0.0138 | 45 | P3_1 (144) | orbit | RbNO3 (mp-aaaaahnd) | partial_substitution_of_similar_ions | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 238 | Ba2CdGa2AgF14 | 78.7 | 0.843 | 0.0167 | 40 | C2/c (15) | orbit | BaCdGaF7 (mp-aaabjkae) | partial_substitution_of_similar_ions | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 239 | Li2BeB2O5 | 78.6 | 0.843 | 0.0162 | 20 | C2/c (15) | ionic | Na2BeB2O5 (mp-aaaaaytt) | near_known_composition | a composition within 0.05 atomic fraction is known |
| 240 | KRbTaF7 | 78.5 | 0.847 | 0.0116 | 40 | Pnma (62) | orbit | K2TaF7 (mp-aaacqcpi) | partial_substitution_of_similar_ions | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 241 | K7RbSn4(AsS3)8 | 77.5 | 0.838 | 0.0236 | 44 | P1 (1) | orbit | K2Sn(AsS3)2 (mp-aaaaapym) | partial_substitution_of_similar_ions | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 242 | NaTl4Ag3(TeO3)4 | 77.5 | 0.814 | 0.0553 | 24 | P1 (1) | orbit | TlAgTeO3 (mp-aaacpuxk) | partial_substitution_of_similar_ions | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 243 | Ba8Cu(PdO4)3 | 77.4 | 0.858 | -0.0052 | 24 | C2/m (12) | orbit | Ba2CuO3 (mp-aaaaanac) | partial_substitution_of_similar_ions | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 244 | Sr8ZrRu7O24 | 77.3 | 0.848 | 0.0087 | 40 | P-1 (2) | orbit | SrRuO3 (mp-aaaaagsb) | partial_substitution_of_similar_ions | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 245 | MnFeCu6SnS8 | 77.3 | 0.842 | 0.0175 | 17 | P-4m2 (115) | orbit | Fe2Cu6SnS8 (mp-aaablbku) | partial_substitution_of_similar_ions | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 246 | CsRb(Ti2Cl7)2 | 77.1 | 0.832 | 0.0319 | 40 | C2/c (15) | orbit | CsTi2Cl7 (mp-aaacprax) | partial_substitution_of_similar_ions | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 247 | Ag4Pb16BrCl3O16 | 76.8 | 0.804 | 0.0679 | 40 | P2 (3) | orbit | AgPb4ClO4 (mp-aaabfxtz) | partial_substitution_of_similar_ions | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 248 | KRb2Ag6(SbS4)3 | 76.0 | 0.84 | 0.0208 | 24 | C2 (5) | orbit | RbAg2SbS4 (mp-aaaabagy) | partial_substitution_of_similar_ions | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 249 | K16Tb3Pb5O24 | 75.8 | 0.843 | 0.0162 | 48 | C2 (5) | orbit | K2PbO3 (mp-aaabfyhp) | partial_substitution_of_similar_ions | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 250 | Tl5Ag3P4(SeS5)2 | 75.7 | 0.828 | 0.0376 | 48 | P-1 (2) | orbit | Tl5Ag3(PS3)4 (mp-aaacqaoo) | partial_substitution_of_similar_ions | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 251 | BaSr2B6O11F2 | 74.6 | 0.854 | 0.0006 | 44 | P2_1 (4) | orbit | Sr3B6O11F2 (mp-aaacqlij) | partial_substitution_of_similar_ions | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 252 | La4Ir2O11 | 73.9 | 0.81 | 0.0601 | 34 | P-1 (2) | ionic | Ta2Bi4O11 (mp-aaaabrxo) | near_known_composition | a composition within 0.05 atomic fraction is known |
| 253 | ZnCu3Se3O10 | 73.6 | 0.837 | 0.0256 | 34 | P-1 (2) | orbit | Cu4Se3O10 (mp-aaabeunj) | partial_substitution_of_similar_ions | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 254 | PrEu3Tl4(MoO4)8 | 73.4 | 0.867 | -0.0194 | 48 | C222 (21) | orbit | EuTl(MoO4)2 (mp-aaabdbfv) | partial_substitution_of_similar_ions;plus_u_chemistry;lanthanide_or_zr_hf_analogue_known | the same compound with another lanthanide (or Zr and Hf swapped) is known; part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 255 | BaSrCu4(SnS4)2 | 72.7 | 0.849 | 0.0079 | 48 | P3_121 (152) | orbit | SrCu2SnS4 (mp-aaaaazqg) | partial_substitution_of_similar_ions | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 256 | Ba16InAg4(AuO8)3 | 71.0 | 0.836 | 0.0271 | 48 | Cm (8) | orbit | Ba4AgAuO6 (mp-aaabfrvc) | partial_substitution_of_similar_ions | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 257 | Tl4MoWO8 | 70.6 | 0.854 | -0.0001 | 28 | P1 (1) | orbit | Tl2MoO4 (mp-aaaabcak) | partial_substitution_of_similar_ions;plus_u_chemistry | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 258 | Sr(Ge3N4)2 | 69.8 | 0.847 | 0.0111 | 15 | Imm2 (44) | element | Ba(Si3N4)2 (mp-aaabghxj) | no_charge_model;near_known_composition | a composition within 0.05 atomic fraction is known |
| 259 | MgMn(AuF4)4 | 69.7 | 0.852 | 0.0028 | 22 | P-1 (2) | orbit | Mg(AuF4)2 (mp-aaaaamwy) | partial_substitution_of_similar_ions;plus_u_chemistry | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 260 | LiNd2HoTi4O12 | 69.0 | 0.835 | 0.0284 | 20 | Pm (6) | orbit | LiNdTi2O6 (mp-aaackxcl) | lanthanide_or_zr_hf_analogue_known | the same compound with another lanthanide (or Zr and Hf swapped) is known |
| 261 | BaCa2(BO2)6 | 68.1 | 0.803 | 0.0686 | 42 | R-3c (167) | orbit | Ba(BO2)2 (mp-aaabetup) | near_known_composition | a composition within 0.05 atomic fraction is known |
| 262 | Li12Al11NiO24 | 67.8 | 0.844 | 0.0148 | 48 | P1 (1) | orbit | LiAlO2 (mp-aaaaafbv) | partial_substitution_of_similar_ions;plus_u_chemistry | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 263 | CsRbTe(WO4)3 | 67.3 | 0.869 | -0.0226 | 36 | P6_3mc (186) | orbit | Rb2Te(WO4)3 (mp-aaabfoza) | partial_substitution_of_similar_ions;plus_u_chemistry | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 264 | LaNdTe4MoO14 | 66.3 | 0.849 | 0.0082 | 42 | P1 (1) | orbit | Nd2Te4MoO14 (mp-aaabfydw) | partial_substitution_of_similar_ions;plus_u_chemistry;lanthanide_or_zr_hf_analogue_known | the same compound with another lanthanide (or Zr and Hf swapped) is known; part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 265 | SiGe4P6O25 | 66.2 | 0.835 | 0.0281 | 36 | R-3 (148) | orbit | Si5P6O25 (mp-aaaaaevx) | near_known_composition | a composition within 0.05 atomic fraction is known |
| 266 | Bi6Se3BrClO14 | 66.2 | 0.83 | 0.0352 | 50 | P-1 (2) | orbit | Bi6Se3(BrO7)2 (mp-aaacqdlt) | partial_substitution_of_similar_ions | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 267 | Ba8Re3(IO12)2 | 65.8 | 0.832 | 0.0324 | 37 | Cm (8) | ionic | Ba8Re2(WO8)3 (mp-aaabhcdi) | near_known_composition | a composition within 0.05 atomic fraction is known |
| 268 | Mn2CoSi(O2F)2 | 65.8 | 0.826 | 0.0406 | 40 | Pnma (62) | orbit | Mn3Si(O2F)2 (mp-aaabfoef) | partial_substitution_of_similar_ions;plus_u_chemistry | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 269 | MoIrF10 | 65.7 | 0.821 | 0.0472 | 24 | C2/m (12) | orbit | MoF5 (mp-aaabcsrv) | partial_substitution_of_similar_ions;plus_u_chemistry | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 270 | NbV2Ag3(HgO4)3 | 65.0 | 0.811 | 0.0597 | 42 | C2 (5) | orbit | VAgHgO4 (mp-aaaabbyz) | partial_substitution_of_similar_ions;plus_u_chemistry | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 271 | BaLa2Ti2IrO10 | 64.7 | 0.8 | 0.0723 | 32 | Cmc2_1 (36) | orbit | BaLa2Ti3O10 (mp-aaacqobs) | partial_substitution_of_similar_ions | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 272 | Ba3CoRe2O9 | 64.7 | 0.799 | 0.0733 | 30 | P6_3mc (186) | ionic | Ba3CuSb2O9 (mp-aaaaazjl) | plus_u_chemistry;near_known_composition | a composition within 0.05 atomic fraction is known |
| 273 | BaDyMn2Fe2O7 | 64.3 | 0.824 | 0.0431 | 26 | P2_1 (4) | orbit | BaDyFe4O7 (mp-aaacpwqp) | partial_substitution_of_similar_ions;plus_u_chemistry | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 274 | CsKMn2F8 | 64.1 | 0.837 | 0.0252 | 24 | P4/n (85) | orbit | CsMnF4 (mp-aaabfodn) | plus_u_chemistry;near_known_composition | a composition within 0.05 atomic fraction is known |
| 275 | MnCu8Bi13S24 | 63.9 | 0.834 | 0.0295 | 46 | Cm (8) | orbit | Cu4Bi7S12 (mp-aaabeunl) | partial_substitution_of_similar_ions | part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |
| 276 | CeGdSeOF2 | 63.8 | 0.82 | 0.0479 | 36 | P6_3/m (176) | orbit | Gd2SeOF2 (mp-aaacpzkc) | partial_substitution_of_similar_ions;lanthanide_or_zr_hf_analogue_known | the same compound with another lanthanide (or Zr and Hf swapped) is known; part of a site was swapped for a similar ion: may be an ordered model of a known solid solution |

Showing 50 of 84; the full list is in `unknown_candidates.csv`.

## Estimated electron-phonon coupling (unknown candidates expected to be metals)

A surrogate of density-functional perturbation theory: what a DFPT electron-phonon calculation (Alexandria's PBEsol release) would probably give, not a calculation and not a measurement. Tc is the full Allen-Dynes equation at mu* = 0.10; the range is an 80 % interval calibrated on held-out calculations. It applies only to metals: insulators have no phonon-mediated superconductivity unless doped, so they are left out of this table.

On 3303 held-out calculations (whole element systems unseen in training): Tc mean absolute error 2.44 K (always guessing the training median: 5.38 K), rank correlation 0.88, AUC for Tc of 10 K or more 0.95, interval coverage 0.83. RT-SuperConductor's GPU network on the same split: 2.10 K, 0.90, 0.95. The metal gate classifies the Materials Project's GGA metal flag with AUC 0.95 on held-out element systems; GGA itself calls some magnetic or strongly correlated salts metals that are insulators in reality. Both scores are on small calculated cells; these candidates are larger and new, so expect worse. Magnetism is not modelled: the magnetic_elements caveat marks compounds where it may suppress superconductivity.

42 of 310 unknown candidates are expected to be metals.

| formula | tier | p(metal) | lambda | omega_log K | Tc K (mu* 0.10) | 80 % range K | sites | E above hull | phonons | caveats |
|---|---|---|---|---|---|---|---|---|---|---|
| Be13Ni | A | 0.998 | 0.418 | 442.4 | 4.34 | 1.86-8.98 | 14 | 0.0517 | not run | magnetic_elements:Ni;dynamic_stability_unchecked |
| La5Co2Si3 | A | 0.997 | 0.509 | 138.5 | 2.7 | 0.98-5.91 | 20 | 0.0837 | not run | magnetic_elements:Co;dynamic_stability_unchecked |
| Nd7Al7Os6 | A | 0.999 | 0.543 | 133.6 | 2.01 | 0.61-4.63 | 40 | 0.0851 | not run | magnetic_elements:Nd;dynamic_stability_unchecked |
| Li3Ta2Ti6PbS18 | A | 0.604 | 0.408 | 175.9 | 1.96 | 0.58-4.53 | 30 | 0.0844 | not run | parts_disagree_with_direct_tc;dynamic_stability_unchecked |
| Eu3DyO6 | B | 0.629 | 0.377 | 249.7 | 1.41 | 0.29-3.5 | 40 | -0.0389 | not run | elements_rare_in_training:Eu;magnetic_elements:Dy,Eu;dynamic_stability_unchecked |
| LiGe5Rh3 | A | 0.983 | 0.367 | 166.2 | 1.35 | 0.26-3.4 | 36 | 0.0768 | not run | parts_disagree_with_direct_tc;dynamic_stability_unchecked |
| Cr20SeS23 | B | 0.973 | 0.386 | 240.7 | 1.33 | 0.25-3.35 | 44 | 0.0397 | not run | magnetic_elements:Cr;dynamic_stability_unchecked |
| Dy2(FeSi3)3 | A | 0.994 | 0.352 | 259.0 | 1.2 | 0.18-3.12 | 28 | 0.0361 | not run | magnetic_elements:Dy,Fe;parts_disagree_with_direct_tc;dynamic_stability_unchecked |
| NdMn2S4O | A | 0.559 | 0.393 | 185.3 | 1.15 | 0.15-3.01 | 32 | 0.0318 | not run | magnetic_elements:Mn,Nd;members_disagree;dynamic_stability_unchecked |
| LiErBr3 | A | 0.761 | 0.356 | 117.8 | 1.1 | 0.12-2.93 | 30 | -0.4473 | no imaginary modes (min -0.00 THz) | magnetic_elements:Er;parts_disagree_with_direct_tc |
| Ba3Fe3S7 | B | 0.89 | 0.372 | 164.3 | 1.1 | 0.13-2.93 | 26 | 0.0935 | not run | magnetic_elements:Fe;members_disagree;parts_disagree_with_direct_tc;dynamic_stability_unchecked |
| Cs2Cu2SnIrF12 | A | 0.613 | 0.354 | 176.6 | 1.01 | 0.07-2.75 | 36 | 0.0643 | not run | members_disagree;parts_disagree_with_direct_tc;dynamic_stability_unchecked |
| Sr7Mn2Ga2O13 | B | 0.563 | 0.289 | 249.4 | 0.99 | 0.06-2.72 | 48 | 0.0552 | not run | magnetic_elements:Mn;dynamic_stability_unchecked |
| Tl4InSb5 | A | 0.87 | 0.496 | 104.4 | 0.97 | 0.05-2.67 | 20 | 0.0196 | not run | members_disagree;dynamic_stability_unchecked |
| Sr8ZrRu7O24 | B | 0.948 | 0.298 | 333.2 | 0.85 | 0.0-2.46 | 40 | 0.0087 | not run | dynamic_stability_unchecked |
| Dy2VSe4 | A | 0.726 | 0.364 | 145.1 | 0.79 | 0.0-2.34 | 7 | 0.0932 | not run | magnetic_elements:Dy;dynamic_stability_unchecked |
| K4La6OsBr14 | A | 0.57 | 0.285 | 132.3 | 0.78 | 0.0-2.32 | 50 | -0.0282 | not run | dynamic_stability_unchecked |
| MnFeCu6SnS8 | B | 0.813 | 0.334 | 157.8 | 0.77 | 0.0-2.31 | 17 | 0.0175 | not run | magnetic_elements:Fe,Mn;dynamic_stability_unchecked |
| LiV5Se8 | A | 0.943 | 0.357 | 163.8 | 0.72 | 0.0-2.21 | 14 | 0.0537 | not run | dynamic_stability_unchecked |
| LiNd2HoTi4O12 | B | 0.739 | 0.315 | 323.2 | 0.71 | 0.0-2.2 | 20 | 0.0284 | not run | magnetic_elements:Ho,Nd;members_disagree;dynamic_stability_unchecked |
| Tb8Cu24Sb | A | 0.996 | 0.371 | 130.5 | 0.66 | 0.0-2.11 | 33 | 0.0898 | not run | magnetic_elements:Tb;dynamic_stability_unchecked |
| BaDyMn2Fe2O7 | B | 0.589 | 0.295 | 275.7 | 0.66 | 0.0-2.11 | 26 | 0.0431 | not run | magnetic_elements:Dy,Fe,Mn;dynamic_stability_unchecked |
| Ba7Pr4Sn(IrO6)4 | A | 0.927 | 0.351 | 239.2 | 0.64 | 0.0-2.07 | 40 | 0.0693 | not run | magnetic_elements:Pr;members_disagree;dynamic_stability_unchecked |
| Ca2Ga2Pt3 | A | 0.994 | 0.349 | 123.9 | 0.63 | 0.0-2.05 | 14 | 0.0904 | not run | dynamic_stability_unchecked |
| La4Ir2O11 | B | 0.856 | 0.3 | 309.3 | 0.61 | 0.0-2.01 | 34 | 0.0601 | not run | dynamic_stability_unchecked |
| Ba3CoRe2O9 | B | 0.539 | 0.332 | 301.5 | 0.61 | 0.0-2.02 | 30 | 0.0733 | not run | magnetic_elements:Co;dynamic_stability_unchecked |
| Eu5NiSb3O16 | A | 0.924 | 0.297 | 302.3 | 0.58 | 0.0-1.96 | 25 | 0.0559 | not run | elements_rare_in_training:Eu;magnetic_elements:Eu,Ni;dynamic_stability_unchecked |
| Cd6Ge2Pd7 | A | 0.959 | 0.331 | 110.9 | 0.57 | 0.0-1.94 | 30 | 0.0884 | not run | dynamic_stability_unchecked |
| La6Zn4Au13 | A | 0.981 | 0.359 | 100.2 | 0.56 | 0.0-1.91 | 23 | -0.0267 | not run | dynamic_stability_unchecked |
| Er4Ga2Pt7 | A | 0.994 | 0.34 | 124.7 | 0.55 | 0.0-1.9 | 26 | 0.0456 | not run | magnetic_elements:Er;dynamic_stability_unchecked |
| Ho2VS3O2 | A | 0.546 | 0.324 | 207.6 | 0.54 | 0.0-1.88 | 32 | -0.0253 | not run | magnetic_elements:Ho;dynamic_stability_unchecked |
| Ni3Bi14 | A | 0.999 | 0.328 | 114.8 | 0.52 | 0.0-1.85 | 34 | 0.0999 | not run | magnetic_elements:Ni;dynamic_stability_unchecked |
| BaLa2Ti2IrO10 | B | 0.821 | 0.302 | 298.2 | 0.51 | 0.0-1.82 | 32 | 0.0723 | not run | members_disagree;dynamic_stability_unchecked |
| Tm(NiTe)3 | A | 0.818 | 0.317 | 144.1 | 0.5 | 0.0-1.81 | 28 | 0.0971 | not run | magnetic_elements:Ni,Tm;dynamic_stability_unchecked |
| Li7La4Ta8TlO28 | A | 0.595 | 0.315 | 281.0 | 0.46 | 0.0-1.73 | 48 | 0.0713 | not run | dynamic_stability_unchecked |
| Eu2AgPtO6 | A | 0.841 | 0.332 | 275.5 | 0.44 | 0.0-1.69 | 10 | 0.0606 | not run | elements_rare_in_training:Eu;magnetic_elements:Eu;dynamic_stability_unchecked |
| Ba5HfRh4O15 | A | 0.917 | 0.294 | 288.6 | 0.42 | 0.0-1.65 | 50 | -0.0186 | not run | dynamic_stability_unchecked |
| Ce6Tl5Pd12 | A | 0.993 | 0.263 | 102.0 | 0.39 | 0.0-1.59 | 46 | 0.0658 | not run | magnetic_elements:Ce;dynamic_stability_unchecked |
| CuNiSbS2O | A | 0.812 | 0.278 | 158.9 | 0.38 | 0.0-1.57 | 24 | -0.1577 | no imaginary modes (min -0.00 THz) | magnetic_elements:Ni |
| Sr12Al2Ru5WO28 | A | 0.619 | 0.28 | 298.1 | 0.26 | 0.0-1.35 | 48 | 0.0276 | not run | dynamic_stability_unchecked |

## Already predicted elsewhere

These compositions are absent from the Materials Project but present in Alexandria, a database of DFT calculations of mostly hypothetical compounds. They are not new predictions. Alexandria's own DFT hull distance is shown next to this run's estimate; this is the comparison the calibration uses.

| formula | E above hull (this run) | Alexandria hull distance | sites | arm | parent |
|---|---|---|---|---|---|
| TbPN3 | 0.032 | 0.065 | 40 | ionic | NaPO3 |
| Ba2Sr3Re3BrO15 | 0.0267 | 0.025 | 48 | orbit | Ba5Re3BrO15 |
| Ba2Hg3F10 | 0.0372 | 0.041 | 30 | ionic | Ba2Mg3F10 |
| CsDyF4 | -0.0289 | 0.018 | 24 | ionic | CsMnF4 |
| Gd(TlCl2)3 | -0.041 | 0.000 | 20 | ionic | Cs3LaI6 |
| Na2SiSe3 | 0.0123 | 0.040 | 24 | ionic | Na2SnSe3 |
| Sr(Cu3O2)2 | 0.0077 | 0.376 | 44 | ionic | Sr(Ag3O2)2 |
| K3Cd2Cl7 | 0.0215 | 0.009 | 24 | ionic | Rb3Cu2Cl7 |
| Ba3Nb2S7 | 0.0716 | 0.024 | 24 | ionic | Ba3Zr2S7 |
| YHo3N4 | 0.0028 | 0.000 | 16 | ionic | Na3SbO4 |
| K3Ga(AsO4)2 | 0.0565 | 0.000 | 42 | ionic | K3Lu(PO4)2 |
| Cs2MnFeSe4 | 0.0601 | 0.025 | 32 | ionic | TaTl2AgS4 |
| Na2Li2TiO4 | 0.0618 | 0.067 | 18 | orbit | Li4TiO4 |
| KRbHgS2 | -0.0649 | 0.006 | 20 | orbit | K2HgS2 |
| CsErHgF6 | 0.0396 | 0.044 | 18 | ionic | RbNi2F6 |
| RbNaCrCl6 | -0.0424 | 0.043 | 36 | ionic | KNaSiF6 |
| Na2Cd2Se3 | 0.0467 | 0.006 | 28 | ionic | Na2Zn2O3 |
| LiGaSnF6 | -0.0046 | 0.000 | 36 | ionic | BaLiCoF6 |
| CeNd3O6 | 0.0418 | 0.027 | 10 | denovo |  |
| V2Te3O11 | 0.0323 | 0.023 | 32 | ionic | Nb2Te3O11 |
| Al(Ga5Mo)8 | -0.0179 | 0.011 | 49 | element | Ga40SnMo8 |
| RbCuS | -0.0501 | 0.000 | 18 | ionic | BaCuN |
| Sb3(TeCl5)2 | 0.0464 | 0.023 | 30 | element | Bi3(TeCl5)2 |
| NaMnPS4 | 0.0545 | 0.063 | 28 | ionic | KNiPS4 |
| RbNbTeO5 | 0.0423 | 0.162 | 16 | ionic | VBiPbO5 |
| Tm20Os5I24 | -0.0802 | 0.000 | 49 | element | Lu20Os5I24 |
| CoSn4 | 0.0023 | 0.004 | 10 | element | Sn4Pd |
| ZnTeF6 | 0.0709 | 0.050 | 32 | ionic | BaTeF6 |
| Cs2MgI4 | 0.0522 | 0.000 | 14 | ionic | Zn(AgI2)2 |
| Tl2SO6 | 0.0214 | 0.032 | 18 | ionic | As2SO6 |
| KSc5O8 | 0.0505 | 0.053 | 14 | ionic | CsCr5S8 |
| K2FeCuCl6 | 0.0281 | 0.054 | 40 | ionic | FeAg(SeO3)2 |
| SrDyF6 | 0.0361 | 0.136 | 8 | denovo |  |
| Na3Zn2Br7 | 0.0434 | 0.059 | 24 | ionic | K3Zn2Cl7 |
| Sr4Nd3Cl16 | 0.0063 | 0.040 | 46 | element | Ba4Sm3Cl16 |
| RbScCuF6 | 0.0767 | 0.029 | 36 | orbit | Sr2CuF6 |
| Y3HoS6 | 0.041 | 0.019 | 40 | ionic | Sm3InS6 |
| Li4ZnCl6 | 0.0096 | 0.041 | 11 | ionic | K4MnCl6 |
| Tm2TlF7 | -0.3055 | 0.000 | 40 | ionic | KHo2F7 |
| Na2ScCl5 | 0.0316 | 0.035 | 32 | ionic | CeRh2O5 |

Showing 40 of 46; the full list is in `predicted_elsewhere.csv`.

## Coverage

Novelty was checked for the chemical composition only, as of 2026-12-14 (UTC), against: the Materials Project (release 2026.09.28, local index); MC3D (offline list of experimentally known stoichiometric inorganics derived from ICSD 2017.2, MPDS and COD); the UCI SuperCon list (offline); Alexandria PBE (computed structures); the Crystallography Open Database; NEMAD (literature-mined magnetic, thermoelectric and superconductor tables); PubChem; an OpenAlex title/abstract search. In this run openalex gave no usable answer for 2 of 380 compositions; the OpenAlex search was run or reused for 200 of 380 compositions (it is metered and is skipped when stronger evidence exists). Not checked, because they cannot be reached from this program: ICSD, Pauling File, OQMD, AFLOW, JARVIS, GNoME, NOMAD, patents. "Unknown" therefore means "not found in the sources listed", not "proven to be new".

Alexandria lookups for candidates outside the shortlist: Novelty was checked for the chemical composition only, as of 2026-12-14 (UTC), against: Alexandria PBE (computed structures). Switched off for this run: mp, mc3d, uci, cod, nemad, pubchem, openalex. Not checked, because they cannot be reached from this program: ICSD, Pauling File, OQMD, AFLOW, JARVIS, GNoME, NOMAD, patents. "Unknown" therefore means "not found in the sources listed", not "proven to be new".

Literature searches completed after the run with `umgen recheck` for 120 further unknown candidates: Novelty was checked for the chemical composition only, as of 2026-12-14 (UTC), against: the Materials Project (release 2026.09.28, local index); MC3D (offline list of experimentally known stoichiometric inorganics derived from ICSD 2017.2, MPDS and COD); the UCI SuperCon list (offline); Alexandria PBE (computed structures); the Crystallography Open Database; NEMAD (literature-mined magnetic, thermoelectric and superconductor tables); PubChem; an OpenAlex title/abstract search. In this run openalex gave no usable answer for 3 of 120 compositions; the OpenAlex search was run or reused for 120 of 120 compositions (it is metered and is skipped when stronger evidence exists). Not checked, because they cannot be reached from this program: ICSD, Pauling File, OQMD, AFLOW, JARVIS, GNoME, NOMAD, patents. "Unknown" therefore means "not found in the sources listed", not "proven to be new".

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

Reproduce with: `umgen run --n 1000 --seed 1 --out results/seed-1 --workers 4 --phonons-top 6`
