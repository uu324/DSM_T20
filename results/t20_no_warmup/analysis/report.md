# T20 — Revised Competition Scenarios and Conditional Gap Analysis

> What can the gap between the strongest and second-strongest rule activation tell us about ambiguous regions, errors, or future structural changes?

This analysis covers 8 SAFE and PA baseline traces at seed 42. It assesses 82,896 predictions after calibration. Each dataset and model is reported separately. The seed restriction leaves variation across synthetic streams unmeasured.
The six scenarios characterize 82,896 eligible predictions. The earlier small-gap requirement combined two questions about the strength of the rules and the margin between them. The revision estimates error and creation rates in each combination.

## Methods

The original benchmark's Min–Max transform uses each feature's minimum and maximum across the whole stream before scoring. Those bounds use future feature values relative to early predictions. SAFE and PA predict before updating from the first observation, with zero warm-up steps.

Agrawal uses 20% of the scored prefix through step 2,000 and the other streams use the first 20% of their scored observations. Quantiles were computed on the pooled absolute top-1 and top-2 activations of valid pairs. Strong requires top-2 ≥ Q75 and Weak requires top-1 ≤ Q25. Mixed covers remaining pairs, including a tie where both strength cutoffs coincide.

Same and Different use the logged preferred rule classes. SAFE uses local class probabilities and PA uses the coefficient row for the current rule. Zero activation and preference ties may leave a class undefined. The six scenarios depend on strength and agreement. Raw gap separately uses Small ≤ Q25, Medium between Q25 and Q75, and Large ≥ Q75. At coincident gap cutoffs, equality goes to Small. The raw gap depends on both activations, so strength and gap are mathematically related. Strong and Weak are relative to calibration and do not guarantee coverage or predictive confidence. Rows with incomplete pairs, undefined preferences or unavailable calibration are counted separately.

All scenario shares use eligible predictions. Global error uses every assessment prediction. Calibration predictions have retrospective labels for diagnostics and are excluded from assessment summaries. A creation attempt may be followed by immediate pruning. Retention uses the rule ID after the update. The cap status uses the rule count before the update. Empty rates are N/A, and n < 30 is marked as limited.

[Thresholds](tables/thresholds.csv) · [Coverage and exclusions](tables/coverage.csv) · [Observation logs](observation_logs/)


| Scenario | Activation strength | Rule agreement |
| --- | --- | --- |
| A — Strong / Same | Strong | Same |
| B — Strong / Different | Strong | Different |
| C — Weak / Same | Weak | Same |
| D — Weak / Different | Weak | Different |
| E — Mixed / Same | Mixed | Same |
| F — Mixed / Different | Mixed | Different |

## Predictive results by dataset and model


| Dataset | SAFE global error | PA global error | PA − SAFE (pp) |
| --- | --- | --- | --- |
| Bananas_real | 46.67% | 48.12% | +1.45 |
| ConceptDrift_Agrawal | 46.18% | 47.90% | +1.72 |
| ImageSegments_real | 86.69% | 80.36% | -6.33 |
| RandomRBFDrift_synth | 49.43% | 49.38% | -0.04 |

The share of eligible observations with agreeing top rules was 92.88%–99.69% for SAFE and 18.29%–67.51% for PA across the datasets.

## Phase 1 — The six scenarios


| Dataset | Model | Scenario | n | Eligible share | Error | Mean raw gap | Mean rules | Attempt rate | Retained rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ConceptDrift_Agrawal | Safe Baseline | A — Strong / Same | 1,355 | 6.91% | 40.37% | 1.13e-06 | 5 | 91.37% | 0.00% |
| ConceptDrift_Agrawal | Safe Baseline | B — Strong / Different | 7 | 0.04% | 28.57% | 9.77e-07 | 5 | 85.71% | 0.00% |
| ConceptDrift_Agrawal | Safe Baseline | C — Weak / Same | 912 | 4.65% | 49.01% | 0.00147 | 5 | 99.45% | 0.00% |
| ConceptDrift_Agrawal | Safe Baseline | D — Weak / Different | 3 | 0.02% | 33.33% | 0.00119 | 5 | 100.00% | 0.00% |
| ConceptDrift_Agrawal | Safe Baseline | E — Mixed / Same | 17,272 | 88.12% | 46.53% | 0.000117 | 5 | 95.96% | 0.00% |
| ConceptDrift_Agrawal | Safe Baseline | F — Mixed / Different | 51 | 0.26% | 33.33% | 5.09e-05 | 5 | 94.12% | 0.00% |
| ConceptDrift_Agrawal | PA Baseline | A — Strong / Same | 1,008 | 5.14% | 46.53% | 1.05e-05 | 5 | 91.27% | 0.00% |
| ConceptDrift_Agrawal | PA Baseline | B — Strong / Different | 354 | 1.81% | 48.59% | 9.24e-06 | 5 | 91.53% | 0.00% |
| ConceptDrift_Agrawal | PA Baseline | C — Weak / Same | 553 | 2.82% | 45.39% | 0.0161 | 5 | 99.28% | 0.00% |
| ConceptDrift_Agrawal | PA Baseline | D — Weak / Different | 362 | 1.85% | 53.59% | 0.00897 | 5 | 99.72% | 0.00% |
| ConceptDrift_Agrawal | PA Baseline | E — Mixed / Same | 11,671 | 59.55% | 47.84% | 0.00107 | 5 | 95.81% | 0.00% |
| ConceptDrift_Agrawal | PA Baseline | F — Mixed / Different | 5,652 | 28.84% | 48.12% | 0.00102 | 5 | 96.25% | 0.00% |
| RandomRBFDrift_synth | Safe Baseline | A — Strong / Same | 1,321 | 8.26% | 48.52% | 9.77e-07 | 5 | 97.73% | 0.00% |
| RandomRBFDrift_synth | Safe Baseline | B — Strong / Different | 5 | 0.03% | 40.00% | 1.03e-06 | 5 | 100.00% | 0.00% |
| RandomRBFDrift_synth | Safe Baseline | C — Weak / Same | 2,256 | 14.10% | 47.52% | 0.00218 | 5 | 99.96% | 0.00% |
| RandomRBFDrift_synth | Safe Baseline | D — Weak / Different | 6 | 0.04% | 33.33% | 0.000713 | 5 | 100.00% | 0.00% |
| RandomRBFDrift_synth | Safe Baseline | E — Mixed / Same | 12,366 | 77.29% | 49.81% | 0.000264 | 5 | 98.86% | 0.00% |
| RandomRBFDrift_synth | Safe Baseline | F — Mixed / Different | 46 | 0.29% | 69.57% | 8.94e-05 | 5 | 97.83% | 0.00% |
| RandomRBFDrift_synth | PA Baseline | A — Strong / Same | 540 | 3.38% | 45.37% | 1e-05 | 5 | 97.41% | 0.00% |
| RandomRBFDrift_synth | PA Baseline | B — Strong / Different | 786 | 4.91% | 51.53% | 9.6e-06 | 5 | 97.96% | 0.00% |
| RandomRBFDrift_synth | PA Baseline | C — Weak / Same | 1,006 | 6.29% | 51.09% | 0.0197 | 5 | 99.90% | 0.00% |
| RandomRBFDrift_synth | PA Baseline | D — Weak / Different | 1,256 | 7.85% | 48.73% | 0.0233 | 5 | 100.00% | 0.00% |
| RandomRBFDrift_synth | PA Baseline | E — Mixed / Same | 5,181 | 32.38% | 50.01% | 0.00256 | 5 | 98.71% | 0.00% |
| RandomRBFDrift_synth | PA Baseline | F — Mixed / Different | 7,231 | 45.19% | 48.87% | 0.00269 | 5 | 98.96% | 0.00% |
| ImageSegments_real | Safe Baseline | A — Strong / Same | 0 | 0.00% | N/A | N/A | N/A | N/A | N/A |
| ImageSegments_real | Safe Baseline | B — Strong / Different | 0 | 0.00% | N/A | N/A | N/A | N/A | N/A |
| ImageSegments_real | Safe Baseline | C — Weak / Same | 399 | 21.59% | 90.23% | 0.000559 | 5 | 84.46% | 0.00% |
| ImageSegments_real | Safe Baseline | D — Weak / Different | 7 | 0.38% | 85.71% | 0.000834 | 5 | 57.14% | 0.00% |
| ImageSegments_real | Safe Baseline | E — Mixed / Same | 1,430 | 77.38% | 85.73% | 0 | 5 | 28.32% | 0.00% |
| ImageSegments_real | Safe Baseline | F — Mixed / Different | 12 | 0.65% | 83.33% | 0 | 5 | 16.67% | 0.00% |
| ImageSegments_real | PA Baseline | A — Strong / Same | 0 | 0.00% | N/A | N/A | N/A | N/A | N/A |
| ImageSegments_real | PA Baseline | B — Strong / Different | 0 | 0.00% | N/A | N/A | N/A | N/A | N/A |
| ImageSegments_real | PA Baseline | C — Weak / Same | 263 | 14.23% | 53.23% | 0.0109 | 5 | 96.58% | 0.00% |
| ImageSegments_real | PA Baseline | D — Weak / Different | 143 | 7.74% | 79.02% | 0.00877 | 5 | 60.84% | 0.00% |
| ImageSegments_real | PA Baseline | E — Mixed / Same | 75 | 4.06% | 82.67% | 0 | 5 | 25.33% | 0.00% |
| ImageSegments_real | PA Baseline | F — Mixed / Different | 1,367 | 73.97% | 85.59% | 0 | 5 | 28.38% | 0.00% |
| Bananas_real | Safe Baseline | A — Strong / Same | 189 | 4.72% | 71.43% | 0.00139 | 5 | 47.09% | 0.00% |
| Bananas_real | Safe Baseline | B — Strong / Different | 12 | 0.30% | 41.67% | 0.00131 | 5 | 33.33% | 0.00% |
| Bananas_real | Safe Baseline | C — Weak / Same | 312 | 7.80% | 59.29% | 0.0702 | 5 | 100.00% | 0.00% |
| Bananas_real | Safe Baseline | D — Weak / Different | 21 | 0.53% | 52.38% | 0.0829 | 5 | 100.00% | 0.00% |
| Bananas_real | Safe Baseline | E — Mixed / Same | 3,214 | 80.35% | 43.37% | 0.0839 | 5 | 90.82% | 0.00% |
| Bananas_real | Safe Baseline | F — Mixed / Different | 252 | 6.30% | 54.37% | 0.0885 | 5 | 90.87% | 0.00% |
| Bananas_real | PA Baseline | A — Strong / Same | 79 | 1.98% | 44.30% | 0.00228 | 5 | 50.63% | 0.00% |
| Bananas_real | PA Baseline | B — Strong / Different | 122 | 3.05% | 50.82% | 0.00307 | 5 | 43.44% | 0.00% |
| Bananas_real | PA Baseline | C — Weak / Same | 92 | 2.30% | 52.17% | 0.166 | 5 | 100.00% | 0.00% |
| Bananas_real | PA Baseline | D — Weak / Different | 241 | 6.02% | 50.62% | 0.133 | 5 | 100.00% | 0.00% |
| Bananas_real | PA Baseline | E — Mixed / Same | 754 | 18.85% | 47.08% | 0.189 | 5 | 91.91% | 0.00% |
| Bananas_real | PA Baseline | F — Mixed / Different | 2,712 | 67.80% | 48.05% | 0.163 | 5 | 90.52% | 0.00% |

[Consolidated results including AUC](tables/final_results.csv) · [All scenario metrics](tables/scenarios.csv) · [Cap status and creation outcomes](tables/creation_cap_status.csv)

- **Strong.** Among 3 comparable dataset–model runs, Different had higher error in 3 and lower error in 0.
- **Weak.** Among 4 comparable dataset–model runs, Different had higher error in 2 and lower error in 2.
- **Mixed.** Among 7 comparable dataset–model runs, Different had higher error in 5 and lower error in 2.


| Dataset | Model | Strength | Same n | Different n | Different − Same (pp) |
| --- | --- | --- | --- | --- | --- |
| ConceptDrift_Agrawal | Safe Baseline | Strong | 1,355 | 7 | -11.80 * |
| ConceptDrift_Agrawal | Safe Baseline | Weak | 912 | 3 | -15.68 * |
| ConceptDrift_Agrawal | Safe Baseline | Mixed | 17,272 | 51 | -13.20 |
| ConceptDrift_Agrawal | PA Baseline | Strong | 1,008 | 354 | +2.06 |
| ConceptDrift_Agrawal | PA Baseline | Weak | 553 | 362 | +8.20 |
| ConceptDrift_Agrawal | PA Baseline | Mixed | 11,671 | 5,652 | +0.29 |
| RandomRBFDrift_synth | Safe Baseline | Strong | 1,321 | 5 | -8.52 * |
| RandomRBFDrift_synth | Safe Baseline | Weak | 2,256 | 6 | -14.18 * |
| RandomRBFDrift_synth | Safe Baseline | Mixed | 12,366 | 46 | +19.76 |
| RandomRBFDrift_synth | PA Baseline | Strong | 540 | 786 | +6.16 |
| RandomRBFDrift_synth | PA Baseline | Weak | 1,006 | 1,256 | -2.37 |
| RandomRBFDrift_synth | PA Baseline | Mixed | 5,181 | 7,231 | -1.14 |
| ImageSegments_real | Safe Baseline | Strong | 0 | 0 | N/A |
| ImageSegments_real | Safe Baseline | Weak | 399 | 7 | -4.51 * |
| ImageSegments_real | Safe Baseline | Mixed | 1,430 | 12 | -2.40 * |
| ImageSegments_real | PA Baseline | Strong | 0 | 0 | N/A |
| ImageSegments_real | PA Baseline | Weak | 263 | 143 | +25.79 |
| ImageSegments_real | PA Baseline | Mixed | 75 | 1,367 | +2.92 |
| Bananas_real | Safe Baseline | Strong | 189 | 12 | -29.76 * |
| Bananas_real | Safe Baseline | Weak | 312 | 21 | -6.91 * |
| Bananas_real | Safe Baseline | Mixed | 3,214 | 252 | +10.99 |
| Bananas_real | PA Baseline | Strong | 79 | 122 | +6.52 |
| Bananas_real | PA Baseline | Weak | 92 | 241 | -1.55 |
| Bananas_real | PA Baseline | Mixed | 754 | 2,712 | +0.96 |

An asterisk marks a group with fewer than 30 observations.
[Agreement differences in percentage points](tables/agreement_error_differences.csv)

Across runs, A had 2,072 errors and 2,420 correct predictions. Agreement can coexist with errors because both rules can support the wrong class or the final prediction can reflect the rest of the rule base. Redundancy requires additional structural evidence.


| Dataset | Model | Same error A / C / E | Different error B / D / F | Same attempts A / C / E | Different attempts B / D / F |
| --- | --- | --- | --- | --- | --- |
| Bananas_real | PA Baseline | 44.30% / 52.17% / 47.08% | 50.82% / 50.62% / 48.05% | 50.63% / 100.00% / 91.91% | 43.44% / 100.00% / 90.52% |
| Bananas_real | Safe Baseline | 71.43% / 59.29% / 43.37% | 41.67% / 52.38% / 54.37% | 47.09% / 100.00% / 90.82% | 33.33% / 100.00% / 90.87% |
| ConceptDrift_Agrawal | PA Baseline | 46.53% / 45.39% / 47.84% | 48.59% / 53.59% / 48.12% | 91.27% / 99.28% / 95.81% | 91.53% / 99.72% / 96.25% |
| ConceptDrift_Agrawal | Safe Baseline | 40.37% / 49.01% / 46.53% | 28.57% / 33.33% / 33.33% | 91.37% / 99.45% / 95.96% | 85.71% / 100.00% / 94.12% |
| ImageSegments_real | PA Baseline | N/A / 53.23% / 82.67% | N/A / 79.02% / 85.59% | N/A / 96.58% / 25.33% | N/A / 60.84% / 28.38% |
| ImageSegments_real | Safe Baseline | N/A / 90.23% / 85.73% | N/A / 85.71% / 83.33% | N/A / 84.46% / 28.32% | N/A / 57.14% / 16.67% |
| RandomRBFDrift_synth | PA Baseline | 45.37% / 51.09% / 50.01% | 51.53% / 48.73% / 48.87% | 97.41% / 99.90% / 98.71% | 97.96% / 100.00% / 98.96% |
| RandomRBFDrift_synth | Safe Baseline | 48.52% / 47.52% / 49.81% | 40.00% / 33.33% / 69.57% | 97.73% / 99.96% / 98.86% | 100.00% / 100.00% / 97.83% |

The cap was already reached on 82,896 of 82,896 assessed observations. The logs recorded 77,850 attempts and 0 retained creations. Comparisons before the cap depend on the available assessment rows. A recorded attempt is a call to the original creation routine. The capped baselines can append a rule and prune it during the same update.

## Phase 2 — Raw gap conditional on strength and agreement

All continuous evaluated gaps in each group contribute to the AUC. The positive class is prediction error and the ranking score is minus the raw gap. Ties count as half, and groups with a single outcome have undefined AUC. AUC above 0.5 points toward higher risk at smaller gaps, while AUC below 0.5 points toward higher risk at larger gaps. These subsets represent distinct populations.

| Dataset | Model | Global | A | B | C | D | E | F |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bananas_real | PA Baseline | 0.538 (n=4,000) | 0.395 (n=79) | 0.512 (n=122) | 0.555 (n=92) | 0.427 (n=241) | 0.558 (n=754) | 0.543 (n=2,712) |
| Bananas_real | Safe Baseline | 0.582 (n=4,000) | 0.547 (n=189) | 0.457 * (n=12) | 0.337 (n=312) | 0.555 * (n=21) | 0.587 (n=3,214) | 0.507 (n=252) |
| ConceptDrift_Agrawal | PA Baseline | 0.502 (n=19,600) | 0.479 (n=1,008) | 0.416 (n=354) | 0.541 (n=553) | 0.496 (n=362) | 0.511 (n=11,671) | 0.487 (n=5,652) |
| ConceptDrift_Agrawal | Safe Baseline | 0.490 (n=19,600) | 0.517 (n=1,355) | 0.400 * (n=7) | 0.508 (n=912) | 1.000 * (n=3) | 0.497 (n=17,272) | 0.465 (n=51) |
| ImageSegments_real | PA Baseline | 0.630 (n=1,848) | N/A (n=0) | N/A (n=0) | 0.441 (n=263) | 0.593 (n=143) | 0.500 (n=75) | 0.500 (n=1,367) |
| ImageSegments_real | Safe Baseline | 0.464 (n=1,848) | N/A (n=0) | N/A (n=0) | 0.418 (n=399) | 0.500 * (n=7) | 0.500 (n=1,430) | 0.500 * (n=12) |
| RandomRBFDrift_synth | PA Baseline | 0.500 (n=16,000) | 0.508 (n=540) | 0.479 (n=786) | 0.497 (n=1,006) | 0.442 (n=1,256) | 0.501 (n=5,181) | 0.509 (n=7,231) |
| RandomRBFDrift_synth | Safe Baseline | 0.506 (n=16,000) | 0.517 (n=1,321) | 0.500 * (n=5) | 0.508 (n=2,256) | 0.375 * (n=6) | 0.505 (n=12,366) | 0.545 (n=46) |

Among 12 scenario comparisons with at least 30 Small and 30 Large observations, Small had higher error in 7 and Large in 5. With strength and gap category held fixed, Different had higher error in 16 of 22 supported comparisons. Comparing these rates can help interpret competition. Assessing a new global uncertainty score would require a separate validation.

[Scenario × gap table](tables/scenario_gap.csv) · [Matched agreement contrasts](tables/matched_agreement.csv) · [AUCs, errors and correct predictions](tables/conditional_auc.csv) · [Continuous bins](tables/gap_bins.csv)

- For Bananas_real with Safe Baseline, F had 52.46% error on Small gaps (n=61) and 54.26% on Large gaps (n=94).
- For ConceptDrift_Agrawal with PA Baseline, F had 46.87% error on Small gaps (n=1,662) and 48.67% on Large gaps (n=565).
- For ConceptDrift_Agrawal with Safe Baseline, E had 46.19% error on Small gaps (n=6,252) and 46.41% on Large gaps (n=1,142).
- For RandomRBFDrift_synth with PA Baseline, D had 38.24% error on Small gaps (n=34) and 51.05% on Large gaps (n=903).
- For RandomRBFDrift_synth with Safe Baseline, C had 45.90% error on Small gaps (n=61) and 46.60% on Large gaps (n=1,646).

For Bananas SAFE, the global AUC was 0.582. In Weak / Same it was 0.337 (n=312), indicating that larger gaps ranked errors higher within that group.

## Conditional risk, frequency and contribution to eligible global error

Conditional error divides a cell's errors by its own observations. Observation distribution divides its observations by all eligible assessment observations in the run. Global error contribution divides its errors by that same eligible total, so it is measured in percentage points of global error. The 18 frequency shares sum to 100%, and their contributions sum to the eligible global error rate.

The highest conditional rate below requires at least 30 observations. Frequency and contribution rankings use all populated cells. The heatmaps include every cell. Each pair of model panels shares a color scale. Frequency and contribution limits can vary by dataset, so cross-dataset comparisons use the printed values.

| Dataset | Model | Most frequent scenario | Most frequent cell | Highest conditional risk | Largest contribution | Largest Small-gap contribution | Eligible global error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ConceptDrift_Agrawal | Safe Baseline | E · 88.12% | E / Medium · 50.40% (n=9,878) | C / Large · 49.24% (n=526) | E / Medium · 23.57% (n=9,878) | E / Small · 14.73% (n=6,252) | 46.18% |
| ConceptDrift_Agrawal | PA Baseline | E · 59.55% | E / Medium · 33.05% (n=6,478) | D / Medium · 55.71% (n=140) | E / Medium · 15.56% (n=6,478) | E / Small · 11.55% (n=4,615) | 47.90% |
| RandomRBFDrift_synth | Safe Baseline | E · 77.29% | E / Medium · 46.37% (n=7,419) | C / Medium · 50.46% (n=549) | E / Medium · 23.11% (n=7,419) | E / Small · 7.75% (n=2,485) | 49.43% |
| RandomRBFDrift_synth | PA Baseline | F · 45.19% | F / Medium · 27.10% (n=4,336) | C / Medium · 54.11% (n=231) | F / Medium · 12.97% (n=4,336) | F / Small · 4.66% (n=1,465) | 49.38% |
| ImageSegments_real | Safe Baseline | E · 77.38% | E / Small · 77.38% (n=1,430) | C / Large · 90.38% (n=395) | E / Small · 66.34% (n=1,430) | E / Small · 66.34% (n=1,430) | 86.69% |
| ImageSegments_real | PA Baseline | F · 73.97% | F / Small · 73.97% (n=1,367) | F / Small · 85.59% (n=1,367) | F / Small · 63.31% (n=1,367) | F / Small · 63.31% (n=1,367) | 80.36% |
| Bananas_real | Safe Baseline | E · 80.35% | E / Medium · 35.10% (n=1,404) | A / Small · 71.43% (n=189) | E / Medium · 15.28% (n=1,404) | E / Small · 10.62% (n=778) | 46.67% |
| Bananas_real | PA Baseline | F · 67.80% | F / Medium · 31.90% (n=1,276) | E / Small · 54.98% (n=211) | F / Medium · 15.68% (n=1,276) | F / Small · 8.18% (n=628) | 48.12% |


| Dataset | Model | Same observations | Different observations | Same contribution (pp) | Different contribution (pp) | Share of errors in Same |
| --- | --- | --- | --- | --- | --- | --- |
| ConceptDrift_Agrawal | Safe Baseline | 99.69% | 0.31% | 46.08 | 0.10 | 99.78% |
| ConceptDrift_Agrawal | PA Baseline | 67.51% | 32.49% | 32.16 | 15.74 | 67.13% |
| RandomRBFDrift_synth | Safe Baseline | 99.64% | 0.36% | 49.20 | 0.22 | 99.54% |
| RandomRBFDrift_synth | PA Baseline | 42.04% | 57.96% | 20.94 | 28.44 | 42.40% |
| ImageSegments_real | Safe Baseline | 98.97% | 1.03% | 85.82 | 0.87 | 99.00% |
| ImageSegments_real | PA Baseline | 18.29% | 81.71% | 10.93 | 69.43 | 13.60% |
| Bananas_real | Safe Baseline | 92.88% | 7.12% | 42.85 | 3.83 | 91.81% |
| Bananas_real | PA Baseline | 23.12% | 76.88% | 10.95 | 37.18 | 22.75% |

The largest contribution came from a Mixed cell in 8 of 8 runs and from a Medium gap cell in 6 of those runs. The Small-gap column shows which scenario contributed most within Small, including cases where a different gap band led overall.

For Bananas SAFE, the highest observed conditional rate was 86.96% in C / Large (n=23), contributing 0.50 percentage points. The largest contribution came from E / Medium, which covered 35.10% of the evaluation. With 43.52% conditional error, it contributed 15.28 points.

The PA agreement split was closer to 50/50 in 4 of 4 datasets. The agreement table shows how the frequency of Same can account for a large fraction of total errors even when specific Different cells have a higher conditional rate.

[All cell metrics and denominators](tables/scenario_gap.csv) · [Heatmap index](#figures)


## Same-observation comparison with the earlier taxonomy


| Dataset | Model | Legacy Other n | Legacy Other share | Revised excluded | → A | → B | → C | → D | → E | → F |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ConceptDrift_Agrawal | Safe Baseline | 18211 | 92.91% | 0 | 0 | 0 | 885 | 3 | 17272 | 51 |
| ConceptDrift_Agrawal | PA Baseline | 18211 | 92.91% | 0 | 0 | 0 | 538 | 350 | 11671 | 5652 |
| RandomRBFDrift_synth | Safe Baseline | 14613 | 91.33% | 0 | 0 | 0 | 2195 | 6 | 12366 | 46 |
| RandomRBFDrift_synth | PA Baseline | 14613 | 91.33% | 0 | 0 | 0 | 979 | 1222 | 5181 | 7231 |
| ImageSegments_real | Safe Baseline | 1848 | 100.00% | 0 | 0 | 0 | 399 | 7 | 1430 | 12 |
| ImageSegments_real | PA Baseline | 1848 | 100.00% | 0 | 0 | 0 | 263 | 143 | 75 | 1367 |
| Bananas_real | Safe Baseline | 3760 | 94.00% | 0 | 0 | 0 | 275 | 19 | 3214 | 252 |
| Bananas_real | PA Baseline | 3760 | 94.00% | 0 | 0 | 0 | 82 | 212 | 754 | 2712 |

[Counts, errors and attempts under both methods](tables/legacy_scenarios.csv) · [Transitions from earlier labels](tables/legacy_transitions.csv)

## ImageSegments diagnosis


| Model | Assessment n | Small | Strong gate | Weak gate | Strong ∩ Small | Weak ∩ Small | Overlapping gates | Equal top two | Other rule tied at top-2 | All rules equal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PA Baseline | 1848 | 1442 | 1442 | 1848 | 1442 | 1442 | 1442 | 1442 | 1 | 0 |
| Safe Baseline | 1848 | 1442 | 1442 | 1848 | 1442 | 1442 | 1442 | 1442 | 1 | 0 |


| Model | Activation low | Activation high | Gap low | Gap high |
| --- | --- | --- | --- | --- |
| Safe Baseline | 0.52777778 | 0.52777778 | 0 | 1.03e-09 |
| PA Baseline | 1 | 1 | 0 | 1.85e-08 |

- For PA Baseline, both legacy strength gates fired on every small gap. The legacy overlap rule assigned those ties to Other. All remaining rows failed the small-gap gate.
- For Safe Baseline, both legacy strength gates fired on every small gap. The legacy overlap rule assigned those ties to Other. All remaining rows failed the small-gap gate.

The revised method labels coincident-cutoff ties Mixed. The saved pre-update activations outside the top two were checked against the logged ranking. Tied top scores use rule position as the stable tie-break, so agreement reflects the two selected rules even where additional rules shared their level of activation.

[Activation distributions](tables/imagesegments_distributions.csv) · [Marginal counts and rule classes](tables/imagesegments_marginals.csv) · [Legacy gates](tables/imagesegments_legacy_gates.csv) · [Cutoffs](tables/thresholds.csv)

## Bananas SAFE diagnosis

Revised A had 189 observations and 71.43% error, compared with 71.43% under the earlier A definition and 46.67% globally. Of 135 errors in revised A, 134 occurred when both top rules supported the wrong class. 1 occurred even though both supported the true class.

| Gap | n | Error | Both support truth | Errors with true support | Errors with wrong support |
| --- | --- | --- | --- | --- | --- |
| Small | 189 | 71.43% | 54 | 1 | 134 |
| Medium | 0 | N/A | 0 | 0 | 0 |
| Large | 0 | N/A | 0 | 0 | 0 |

- The largest number of A errors by true class came from 1 (128 errors in 143 observations).
- The largest number of A errors by supported class came from 0.0 (127 errors in 167 observations).
- The largest number of A errors by 500-step block starting at came from 4501 (26 errors in 37 observations).
- The largest number of A errors by unordered rule-ID pair came from 1/6 (31 errors in 46 observations).
- Across populated 500-step blocks, the A error rate ranged from 56.00% to 88.89%.

[Class, temporal and rule-pair detail](tables/bananas_safe_strong_same.csv)

## Threshold sensitivity and drift


| Scheme | B > A | D > C | F > E | Small error > Large |
| --- | --- | --- | --- | --- |
| primary | 3 / 3 | 2 / 4 | 5 / 7 | 7 / 12 |
| alternative_a | 3 / 3 | 3 / 4 | 4 / 7 | 7 / 10 |
| alternative_b | 3 / 3 | 2 / 4 | 5 / 7 | 9 / 18 |

Counts above use groups of at least 30 observations. Changing the quantiles changes occupancy and the set of estimable comparisons. Among 14 agreement comparisons supported under all three schemes, 12 kept the same direction or stayed tied.

[Scenario sensitivity](tables/sensitivity_scenarios.csv) · [Gap sensitivity](tables/sensitivity_scenario_gap.csv) · [Agreement sensitivity](tables/sensitivity_context.csv)

Temporal plots use trailing 500-observation windows. The shaded Agrawal range is the nominal gradual transition window. RandomRBF moves centroids continuously and is described in chronological blocks. Changes in scenario shares can accompany drift, learning and changing coverage.

| Dataset | Model | Period | Global error | A | B | C | D | E | F |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ConceptDrift_Agrawal | Safe Baseline | before | 32.56% | 4.31% | 0.00% | 8.31% | 0.00% | 87.38% | 0.00% |
| ConceptDrift_Agrawal | Safe Baseline | during | 38.60% | 4.40% | 0.00% | 4.60% | 0.00% | 91.00% | 0.00% |
| ConceptDrift_Agrawal | Safe Baseline | after | 47.91% | 7.31% | 0.04% | 4.31% | 0.02% | 88.02% | 0.30% |
| ConceptDrift_Agrawal | PA Baseline | before | 39.56% | 3.69% | 0.62% | 7.06% | 1.25% | 75.19% | 12.19% |
| ConceptDrift_Agrawal | PA Baseline | during | 43.70% | 2.80% | 1.60% | 3.30% | 1.30% | 65.40% | 25.60% |
| ConceptDrift_Agrawal | PA Baseline | after | 48.94% | 5.42% | 1.93% | 2.39% | 1.94% | 57.73% | 30.59% |
| RandomRBFDrift_synth | Safe Baseline | block_1 | 49.30% | 8.40% | 0.00% | 19.70% | 0.00% | 71.70% | 0.20% |
| RandomRBFDrift_synth | Safe Baseline | block_2 | 50.00% | 8.16% | 0.06% | 15.98% | 0.08% | 75.30% | 0.42% |
| RandomRBFDrift_synth | Safe Baseline | block_3 | 49.34% | 7.96% | 0.00% | 13.20% | 0.02% | 78.58% | 0.24% |
| RandomRBFDrift_synth | Safe Baseline | block_4 | 48.96% | 8.62% | 0.04% | 12.00% | 0.02% | 79.10% | 0.22% |
| RandomRBFDrift_synth | PA Baseline | block_1 | 50.70% | 3.20% | 5.20% | 8.60% | 11.10% | 31.40% | 40.50% |
| RandomRBFDrift_synth | PA Baseline | block_2 | 48.86% | 3.32% | 4.90% | 8.04% | 8.02% | 33.56% | 42.16% |
| RandomRBFDrift_synth | PA Baseline | block_3 | 49.66% | 3.48% | 4.48% | 6.06% | 7.16% | 32.60% | 46.22% |
| RandomRBFDrift_synth | PA Baseline | block_4 | 49.36% | 3.36% | 5.30% | 4.30% | 7.72% | 31.18% | 48.14% |

Every assessed row remained eligible in every synthetic period. The fixed thresholds continued to distinguish multiple contexts, while some scenarios were absent in specific periods.


| Dataset | Model | Period | Valid gaps | Raw gap–error AUC |
| --- | --- | --- | --- | --- |
| ConceptDrift_Agrawal | Safe Baseline | before | 1,600 | 0.589 |
| ConceptDrift_Agrawal | Safe Baseline | during | 1,000 | 0.509 |
| ConceptDrift_Agrawal | Safe Baseline | after | 17,000 | 0.472 |
| ConceptDrift_Agrawal | PA Baseline | before | 1,600 | 0.547 |
| ConceptDrift_Agrawal | PA Baseline | during | 1,000 | 0.506 |
| ConceptDrift_Agrawal | PA Baseline | after | 17,000 | 0.492 |
| RandomRBFDrift_synth | Safe Baseline | block_1 | 1,000 | 0.514 |
| RandomRBFDrift_synth | Safe Baseline | block_2 | 5,000 | 0.521 |
| RandomRBFDrift_synth | Safe Baseline | block_3 | 5,000 | 0.497 |
| RandomRBFDrift_synth | Safe Baseline | block_4 | 5,000 | 0.499 |
| RandomRBFDrift_synth | PA Baseline | block_1 | 1,000 | 0.479 |
| RandomRBFDrift_synth | PA Baseline | block_2 | 5,000 | 0.503 |
| RandomRBFDrift_synth | PA Baseline | block_3 | 5,000 | 0.506 |
| RandomRBFDrift_synth | PA Baseline | block_4 | 5,000 | 0.495 |

[Temporal scenario data](tables/drift_period_scenarios.csv) · [Scenario–gap occupancy by period](tables/drift_period_scenario_gap.csv) · [Period and scenario AUCs](tables/drift_period_auc.csv)

## Conclusions for H1, H2 and H3

- **H1, agreement with small gaps.** A-Small included 2,420 correct predictions and 2,072 errors. Its contribution weights those errors by the size of each run's eligible population. Agreement can accompany either outcome. A merge decision also needs evidence about rule similarity and the effect on predictions.
- **H2, strong disagreement and higher error.** B exceeded A in 3 of 3 runs with sufficient counts for both. Within comparable strong gap bands, Different had higher error in 3 of 3 comparisons. The agreement distribution shows how rare Different is in SAFE, which limits its overall contribution there.
- **H3, weak activation and creation.** The Weak group had higher same-update attempt rates in 8 of 8 supported runs overall and 4 of 4 when restricted to Small gaps. For the next ten updates, it had a higher probability of any attempt in 2 of 8 supported overall comparisons. Across assessment there were 0 retained creations. The cap and the number of comparable strata constrain conclusions about structural change.

[Weak versus Strong or Mixed creation outcomes](tables/weak_creation_comparisons.csv)

## Limitations

The two synthetic streams have one realization each, and each real benchmark has one fixed order. Successive predictions are dependent. Sparse strata and changing occupancy limit cross-context comparisons. PA preference describes the current coefficient row. A surviving rule can shift positions after pruning, which limits a longitudinal interpretation of that coefficient as a property of the same rule. The observed associations do not establish causal effects or predictive gains.

## Implications for Phase 3

Compare potential merge candidates within the same strength and agreement context. Log the similarity and support checks and measure retained structural change alongside post-merge error. Use conditional error to audit risk in candidate contexts and global contribution to identify contexts carrying more of the observed error. High-volume Same cells warrant checking whether the rules actually cover similar inputs and whether their agreement supports the true class. Weak-pair creation attempts and retained creations remain separate outcomes for H3. The current comparisons remain descriptive, and sparse cells and one synthetic seed limit generalization.

## Figures

- **Bananas_real** · [03 prediction error by scenario](figures/Bananas_real/03_prediction_error_by_scenario.png) · [04 scenario gap global error contribution](figures/Bananas_real/04_scenario_gap_global_error_contribution.png) ([PDF](figures/Bananas_real/04_scenario_gap_global_error_contribution.pdf)) · [04 scenario gap heatmap](figures/Bananas_real/04_scenario_gap_heatmap.png) ([PDF](figures/Bananas_real/04_scenario_gap_heatmap.pdf)) · [04 scenario gap observation distribution](figures/Bananas_real/04_scenario_gap_observation_distribution.png) ([PDF](figures/Bananas_real/04_scenario_gap_observation_distribution.pdf))
- **Bananas_real / pa_baseline** · [01 activation strength and gap distributions](figures/Bananas_real/pa_baseline/01_activation_strength_and_gap_distributions.png) · [05 gap error by scenario](figures/Bananas_real/pa_baseline/05_gap_error_by_scenario.png) · [06 absolute activation space](figures/Bananas_real/pa_baseline/06_absolute_activation_space.png) · [07 gap activation heatmap](figures/Bananas_real/pa_baseline/04_gap_activation_heatmap.png) · [08 conditional raw gap error auc](figures/Bananas_real/pa_baseline/08_conditional_raw_gap_error_auc.png) · [09 rule creation by scenario](figures/Bananas_real/pa_baseline/09_rule_creation_by_scenario.png)
- **Bananas_real / safe_baseline** · [01 activation strength and gap distributions](figures/Bananas_real/safe_baseline/01_activation_strength_and_gap_distributions.png) · [05 gap error by scenario](figures/Bananas_real/safe_baseline/05_gap_error_by_scenario.png) · [06 absolute activation space](figures/Bananas_real/safe_baseline/06_absolute_activation_space.png) · [07 gap activation heatmap](figures/Bananas_real/safe_baseline/04_gap_activation_heatmap.png) · [08 conditional raw gap error auc](figures/Bananas_real/safe_baseline/08_conditional_raw_gap_error_auc.png) · [09 rule creation by scenario](figures/Bananas_real/safe_baseline/09_rule_creation_by_scenario.png)
- **ConceptDrift_Agrawal** · [03 prediction error by scenario](figures/ConceptDrift_Agrawal/03_prediction_error_by_scenario.png) · [04 scenario gap global error contribution](figures/ConceptDrift_Agrawal/04_scenario_gap_global_error_contribution.png) ([PDF](figures/ConceptDrift_Agrawal/04_scenario_gap_global_error_contribution.pdf)) · [04 scenario gap heatmap](figures/ConceptDrift_Agrawal/04_scenario_gap_heatmap.png) ([PDF](figures/ConceptDrift_Agrawal/04_scenario_gap_heatmap.pdf)) · [04 scenario gap observation distribution](figures/ConceptDrift_Agrawal/04_scenario_gap_observation_distribution.png) ([PDF](figures/ConceptDrift_Agrawal/04_scenario_gap_observation_distribution.pdf))
- **ConceptDrift_Agrawal / pa_baseline** · [01 activation strength and gap distributions](figures/ConceptDrift_Agrawal/pa_baseline/01_activation_strength_and_gap_distributions.png) · [05 gap error by scenario](figures/ConceptDrift_Agrawal/pa_baseline/05_gap_error_by_scenario.png) · [06 absolute activation space](figures/ConceptDrift_Agrawal/pa_baseline/06_absolute_activation_space.png) · [07 gap activation heatmap](figures/ConceptDrift_Agrawal/pa_baseline/04_gap_activation_heatmap.png) · [08 conditional raw gap error auc](figures/ConceptDrift_Agrawal/pa_baseline/08_conditional_raw_gap_error_auc.png) · [09 rule creation by scenario](figures/ConceptDrift_Agrawal/pa_baseline/09_rule_creation_by_scenario.png) · [10 temporal competition and drift](figures/ConceptDrift_Agrawal/pa_baseline/10_temporal_competition_and_drift.png)
- **ConceptDrift_Agrawal / safe_baseline** · [01 activation strength and gap distributions](figures/ConceptDrift_Agrawal/safe_baseline/01_activation_strength_and_gap_distributions.png) · [05 gap error by scenario](figures/ConceptDrift_Agrawal/safe_baseline/05_gap_error_by_scenario.png) · [06 absolute activation space](figures/ConceptDrift_Agrawal/safe_baseline/06_absolute_activation_space.png) · [07 gap activation heatmap](figures/ConceptDrift_Agrawal/safe_baseline/04_gap_activation_heatmap.png) · [08 conditional raw gap error auc](figures/ConceptDrift_Agrawal/safe_baseline/08_conditional_raw_gap_error_auc.png) · [09 rule creation by scenario](figures/ConceptDrift_Agrawal/safe_baseline/09_rule_creation_by_scenario.png) · [10 temporal competition and drift](figures/ConceptDrift_Agrawal/safe_baseline/10_temporal_competition_and_drift.png)
- **ImageSegments_real** · [03 prediction error by scenario](figures/ImageSegments_real/03_prediction_error_by_scenario.png) · [04 scenario gap global error contribution](figures/ImageSegments_real/04_scenario_gap_global_error_contribution.png) ([PDF](figures/ImageSegments_real/04_scenario_gap_global_error_contribution.pdf)) · [04 scenario gap heatmap](figures/ImageSegments_real/04_scenario_gap_heatmap.png) ([PDF](figures/ImageSegments_real/04_scenario_gap_heatmap.pdf)) · [04 scenario gap observation distribution](figures/ImageSegments_real/04_scenario_gap_observation_distribution.png) ([PDF](figures/ImageSegments_real/04_scenario_gap_observation_distribution.pdf))
- **ImageSegments_real / pa_baseline** · [01 activation strength and gap distributions](figures/ImageSegments_real/pa_baseline/01_activation_strength_and_gap_distributions.png) · [05 gap error by scenario](figures/ImageSegments_real/pa_baseline/05_gap_error_by_scenario.png) · [06 absolute activation space](figures/ImageSegments_real/pa_baseline/06_absolute_activation_space.png) · [07 gap activation heatmap](figures/ImageSegments_real/pa_baseline/04_gap_activation_heatmap.png) · [08 conditional raw gap error auc](figures/ImageSegments_real/pa_baseline/08_conditional_raw_gap_error_auc.png) · [09 rule creation by scenario](figures/ImageSegments_real/pa_baseline/09_rule_creation_by_scenario.png)
- **ImageSegments_real / safe_baseline** · [01 activation strength and gap distributions](figures/ImageSegments_real/safe_baseline/01_activation_strength_and_gap_distributions.png) · [05 gap error by scenario](figures/ImageSegments_real/safe_baseline/05_gap_error_by_scenario.png) · [06 absolute activation space](figures/ImageSegments_real/safe_baseline/06_absolute_activation_space.png) · [07 gap activation heatmap](figures/ImageSegments_real/safe_baseline/04_gap_activation_heatmap.png) · [08 conditional raw gap error auc](figures/ImageSegments_real/safe_baseline/08_conditional_raw_gap_error_auc.png) · [09 rule creation by scenario](figures/ImageSegments_real/safe_baseline/09_rule_creation_by_scenario.png)
- **RandomRBFDrift_synth** · [03 prediction error by scenario](figures/RandomRBFDrift_synth/03_prediction_error_by_scenario.png) · [04 scenario gap global error contribution](figures/RandomRBFDrift_synth/04_scenario_gap_global_error_contribution.png) ([PDF](figures/RandomRBFDrift_synth/04_scenario_gap_global_error_contribution.pdf)) · [04 scenario gap heatmap](figures/RandomRBFDrift_synth/04_scenario_gap_heatmap.png) ([PDF](figures/RandomRBFDrift_synth/04_scenario_gap_heatmap.pdf)) · [04 scenario gap observation distribution](figures/RandomRBFDrift_synth/04_scenario_gap_observation_distribution.png) ([PDF](figures/RandomRBFDrift_synth/04_scenario_gap_observation_distribution.pdf))
- **RandomRBFDrift_synth / pa_baseline** · [01 activation strength and gap distributions](figures/RandomRBFDrift_synth/pa_baseline/01_activation_strength_and_gap_distributions.png) · [05 gap error by scenario](figures/RandomRBFDrift_synth/pa_baseline/05_gap_error_by_scenario.png) · [06 absolute activation space](figures/RandomRBFDrift_synth/pa_baseline/06_absolute_activation_space.png) · [07 gap activation heatmap](figures/RandomRBFDrift_synth/pa_baseline/04_gap_activation_heatmap.png) · [08 conditional raw gap error auc](figures/RandomRBFDrift_synth/pa_baseline/08_conditional_raw_gap_error_auc.png) · [09 rule creation by scenario](figures/RandomRBFDrift_synth/pa_baseline/09_rule_creation_by_scenario.png) · [10 temporal competition and drift](figures/RandomRBFDrift_synth/pa_baseline/10_temporal_competition_and_drift.png)
- **RandomRBFDrift_synth / safe_baseline** · [01 activation strength and gap distributions](figures/RandomRBFDrift_synth/safe_baseline/01_activation_strength_and_gap_distributions.png) · [05 gap error by scenario](figures/RandomRBFDrift_synth/safe_baseline/05_gap_error_by_scenario.png) · [06 absolute activation space](figures/RandomRBFDrift_synth/safe_baseline/06_absolute_activation_space.png) · [07 gap activation heatmap](figures/RandomRBFDrift_synth/safe_baseline/04_gap_activation_heatmap.png) · [08 conditional raw gap error auc](figures/RandomRBFDrift_synth/safe_baseline/08_conditional_raw_gap_error_auc.png) · [09 rule creation by scenario](figures/RandomRBFDrift_synth/safe_baseline/09_rule_creation_by_scenario.png) · [10 temporal competition and drift](figures/RandomRBFDrift_synth/safe_baseline/10_temporal_competition_and_drift.png)
- **comparative** · [02 scenario distribution](figures/comparative/02_scenario_distribution.png)

[All figures by dataset and model](figures/)
