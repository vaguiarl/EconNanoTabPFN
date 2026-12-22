# One revision, four choice studies

**Revised had lower log loss than Mix in 12 of 12 matched comparisons.** It also beat the price-ratio regression in 2 of 2 spending studies. In Bangladesh, the model trained with permuted labels had lower loss than Revised on the main split. Revised had higher loss than Mix on 5 of 6 transfer tasks.

![Log loss by study and relative improvement over Mix](final.png)

## What changed

Each model reads examples and forecasts the next binary choice. Lines uses the course’s random boundaries. CES simulates spending by a consumer with constant elasticity of substitution. QRUM simulates declining both offers under quasilinear random utility. Mix uses equal numbers of CES and QRUM tables. Revised (called `adaptive` in the files) keeps that balance while adding more varied spending rules, persistent individual differences and weaker fee responses. Network size, training budget and optimizer stay fixed.

The [revision plan](../FINAL_PLAN.md) followed inspection of earlier results and survey frequencies. Training used synthetic rows only. These are exploratory results on familiar studies. The joint revision cannot tell us which ingredient helped.

## Probability forecasts

Mean log loss in nats penalizes confident mistakes. Smaller values are better. Each network score averages three separately trained models’ losses. Rate smooths the example frequency. Logit fits the two prices. Ratio logit uses just their log ratio. Permuted keeps each original QRUM training table’s event count and randomly reassigns its labels.

| Study | Lines | CES | QRUM | Mix | Revised | Rate | Logit | Extra reference | Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Choi et al. | 1.5537 | 0.8706 | 0.7554 | 0.7712 | 0.5978 | 0.6929 | 0.6457 | Ratio logit | 0.6153 |
| Drichoutis & Nayga | 1.4701 | 0.8942 | 0.7908 | 0.8159 | 0.6054 | 0.6942 | 0.6673 | Ratio logit | 0.6285 |
| Norway | 0.9770 | 0.5035 | 0.4521 | 0.4308 | 0.3564 | 0.3959 | 0.4198 | Permuted | 0.3662 |
| Bangladesh | 0.3783 | 0.2156 | 0.1715 | 0.1743 | 0.1652 | 0.1730 | 0.1716 | Permuted | 0.1649 |

In the budget studies, the event is spending more on the first account. Ten earlier decisions by the same person form the context. In the two surveys, the event is declining both offers. Each context uses five other people. Only posted costs are visible. Other attributes vary.

## Matched training seeds

Revised minus Mix in nats. Negative values favor Revised. Seeds change training randomness while the questions stay fixed.

| Study | 42 | 314 | 2718 | Mean | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Choi et al. | -0.1724 | -0.1958 | -0.1518 | -0.1733 | 22.5% |
| Drichoutis & Nayga | -0.2117 | -0.2174 | -0.2023 | -0.2105 | 25.8% |
| Norway | -0.0724 | -0.0743 | -0.0765 | -0.0744 | 17.3% |
| Bangladesh | -0.0107 | -0.0078 | -0.0087 | -0.0091 | 5.2% |

## Twenty survey redraws

Each redraw changes the five folds and the five context samples per fold. We average losses over training seeds before counting strictly lower losses. These splits reuse the same respondents. The ranges describe sensitivity to the split.

| Study | Model | Mean loss | Minimum | Maximum | Revised wins vs model |
| --- | ---: | ---: | ---: | ---: | ---: |
| Norway | Revised | 0.3623 | 0.3555 | 0.3730 | — |
| Norway | Mix | 0.4376 | 0.4231 | 0.4565 | 20/20 |
| Norway | Permuted | 0.3703 | 0.3608 | 0.3826 | 20/20 |
| Norway | Rate | 0.4026 | 0.3827 | 0.4249 | 20/20 |
| Norway | Logit | 0.4239 | 0.3977 | 0.4464 | 20/20 |
| Norway | QRUM | 0.4547 | 0.4421 | 0.4748 | 20/20 |
| Norway | Lines | 0.9809 | 0.8133 | 1.1126 | 20/20 |
| Bangladesh | Revised | 0.1675 | 0.1634 | 0.1719 | — |
| Bangladesh | Mix | 0.1793 | 0.1664 | 0.1913 | 20/20 |
| Bangladesh | Permuted | 0.1692 | 0.1616 | 0.1776 | 14/20 |
| Bangladesh | Rate | 0.1747 | 0.1666 | 0.1843 | 20/20 |
| Bangladesh | Logit | 0.1746 | 0.1665 | 0.1863 | 19/20 |
| Bangladesh | QRUM | 0.1767 | 0.1665 | 0.1874 | 20/20 |
| Bangladesh | Lines | 0.4462 | 0.3732 | 0.5340 | 20/20 |

## Calibration and accuracy

Brier score is mean squared probability error. ECE averages absolute gaps between forecasts and event rates in ten equal-width bins, weighted by bin size. Lower is better for both. Rare opt-outs make accuracy alone misleading.

| Study | Model | Brier | Accuracy | Mean forecast | Observed | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Choi et al. | Revised | 0.2027 | 69.2% | 49.41% | 50.01% | 0.0575 |
| Choi et al. | Mix | 0.2287 | 67.4% | 46.73% | 50.01% | 0.1567 |
| Choi et al. | Lines | 0.3145 | 64.0% | 47.86% | 50.01% | 0.2884 |
| Choi et al. | Rate | 0.2489 | 55.7% | 50.65% | 50.01% | 0.0809 |
| Choi et al. | Logit | 0.2160 | 67.3% | 50.22% | 50.01% | 0.0687 |
| Choi et al. | Ratio logit | 0.2097 | 67.4% | 50.20% | 50.01% | 0.0372 |
| Drichoutis & Nayga | Revised | 0.2060 | 68.8% | 52.13% | 54.51% | 0.0604 |
| Drichoutis & Nayga | Mix | 0.2351 | 68.0% | 51.65% | 54.51% | 0.1715 |
| Drichoutis & Nayga | Lines | 0.3053 | 64.5% | 49.84% | 54.51% | 0.2811 |
| Drichoutis & Nayga | Rate | 0.2464 | 57.4% | 55.22% | 54.51% | 0.0923 |
| Drichoutis & Nayga | Logit | 0.2215 | 67.0% | 55.05% | 54.51% | 0.0886 |
| Drichoutis & Nayga | Ratio logit | 0.2129 | 67.3% | 54.94% | 54.51% | 0.0691 |
| Norway | Revised | 0.0997 | 89.0% | 10.39% | 10.99% | 0.0348 |
| Norway | Mix | 0.1127 | 88.7% | 12.51% | 10.99% | 0.0948 |
| Norway | Lines | 0.2366 | 71.7% | 23.78% | 10.99% | 0.2482 |
| Norway | Rate | 0.1052 | 89.0% | 12.44% | 10.99% | 0.0803 |
| Norway | Logit | 0.1088 | 89.0% | 11.67% | 10.99% | 0.0864 |
| Norway | Permuted | 0.1016 | 89.0% | 11.97% | 10.99% | 0.0579 |
| Bangladesh | Revised | 0.0362 | 96.3% | 6.54% | 3.67% | 0.0287 |
| Bangladesh | Mix | 0.0389 | 96.3% | 5.20% | 3.67% | 0.0307 |
| Bangladesh | Lines | 0.1159 | 81.1% | 17.49% | 3.67% | 0.1588 |
| Bangladesh | Rate | 0.0363 | 96.3% | 3.86% | 3.67% | 0.0020 |
| Bangladesh | Logit | 0.0363 | 96.3% | 3.36% | 3.67% | 0.0157 |
| Bangladesh | Permuted | 0.0362 | 96.3% | 5.93% | 3.67% | 0.0226 |

## Context size and label shuffling

Each entry is log loss on the same questions. Shuffled permutes the real example labels at prediction time, keeping the event count fixed. Revised loses substantial predictive information on budgets after shuffling. Survey losses barely move, so a gain there is weak evidence of learning a relationship between fees and choices. Five examples are below the training minimum of ten.

| Study | Rows | Context | Lines | CES | QRUM | Mix | Revised | Rate | Logit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Choi et al. | 5 | size | 1.8456 | 1.2387 | 0.8375 | 1.1048 | 0.7063 | 0.7297 | 0.7987 |
| Choi et al. | 10 | main | 1.5537 | 0.8706 | 0.7554 | 0.7712 | 0.5978 | 0.6929 | 0.6457 |
| Choi et al. | 10 | shuffled | 2.1749 | 1.1473 | 0.7732 | 0.9420 | 0.7663 | 0.6929 | 0.8126 |
| Choi et al. | 15 | size | 1.4546 | 0.7425 | 0.7350 | 0.6576 | 0.5625 | 0.6802 | 0.5996 |
| Drichoutis & Nayga | 5 | size | 1.7560 | 1.2960 | 0.9021 | 1.1950 | 0.7230 | 0.7516 | 0.8276 |
| Drichoutis & Nayga | 10 | main | 1.4701 | 0.8942 | 0.7908 | 0.8159 | 0.6054 | 0.6942 | 0.6673 |
| Drichoutis & Nayga | 10 | shuffled | 2.0095 | 1.1043 | 0.8034 | 0.9606 | 0.7364 | 0.6942 | 0.7896 |
| Drichoutis & Nayga | 15 | size | 1.3570 | 0.7194 | 0.7602 | 0.6649 | 0.5576 | 0.6714 | 0.6012 |
| Norway | 16 | size | 0.9974 | 0.6531 | 0.5215 | 0.4991 | 0.4090 | 0.4615 | 0.4791 |
| Norway | 40 | main | 0.9770 | 0.5035 | 0.4521 | 0.4308 | 0.3564 | 0.3959 | 0.4198 |
| Norway | 40 | shuffled | 0.9327 | 0.4828 | 0.4511 | 0.4317 | 0.3563 | 0.3959 | 0.4180 |
| Bangladesh | 18 | size | 0.3701 | 0.2379 | 0.1802 | 0.1851 | 0.1686 | 0.1804 | 0.1754 |
| Bangladesh | 45 | main | 0.3783 | 0.2156 | 0.1715 | 0.1743 | 0.1652 | 0.1730 | 0.1716 |
| Bangladesh | 45 | shuffled | 0.3787 | 0.2227 | 0.1720 | 0.1741 | 0.1656 | 0.1730 | 0.1745 |

## Do the predictions obey the economic restrictions?

For spending, multiply both normalized prices by exp(0.25) with context fixed. Mean absolute forecast drift is measured in percentage points. A ratio-only rule is invariant by construction. The revised generator includes some preferences that permit scale effects.

| Study | Revised | Mix | CES | Ratio logit |
| --- | ---: | ---: | ---: | ---: |
| Choi et al. | 3.16 | 6.90 | 4.88 | 0.00 |
| Drichoutis & Nayga | 6.57 | 12.55 | 9.68 | 0.00 |

For opt-outs, a joint valuation distribution implies a nondecreasing probability in either fee and nonnegative probability in each rectangle. We check 24 edges and nine rectangles per four-by-four grid at tolerance 0.00001. Negative mass sums the magnitudes of all negative rectangle increments per grid and averages across contexts and seeds. It measures severity alongside violation frequency.

| Study | Model | Corner gap (pp) | Falling edges | Negative rectangles | Negative mass |
| --- | ---: | ---: | ---: | ---: | ---: |
| Norway | Revised | +1.04 | 35.6% | 52.6% | 0.02581 |
| Norway | Mix | — | 3.8% | 16.1% | 0.02301 |
| Norway | QRUM | +48.08 | 0.0% | 0.0% | 0.00000 |
| Norway | Permuted | -0.15 | 72.8% | 52.9% | 0.00099 |
| Bangladesh | Revised | +0.98 | 19.6% | 37.3% | 0.00607 |
| Bangladesh | Mix | — | 1.4% | 7.3% | 0.00305 |
| Bangladesh | QRUM | +28.95 | 0.0% | 0.0% | 0.00000 |
| Bangladesh | Permuted | -0.12 | 77.3% | 46.8% | 0.00068 |

The corner gap compares the most expensive pair with the cheapest, in percentage points. The original grid export omits Mix. Revised has a small positive gap but frequently violates the local restrictions. Some fee pairs are hypothetical. These forecasts do not identify a causal price response.

## Six transfer checks

Each model sees 40 stratified examples. Cells give **log loss / accuracy**. The first three rows reproduce course tasks. The remaining rows use two fixed features from each scikit-learn dataset. We use the first two columns for breast cancer and wine (classes 0 and 1), and upper and lower mean pixel brightness for digits 3 and 8. Logistic regression and random forest fit the 40 examples directly.

| Task | Queries | Lines | Mix | Revised | Logit | Forest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Line | 200 | 0.0944 / 95.3% | 0.4048 / 86.2% | 0.5723 / 70.0% | 0.2377 / 95.5% | 0.1995 / 92.5% |
| Sine wave | 200 | 1.1208 / 68.5% | 0.5782 / 67.3% | 0.6060 / 69.0% | 0.5199 / 70.5% | 0.6292 / 77.5% |
| Sine + fast wave | 200 | 0.8439 / 75.0% | 0.5180 / 74.3% | 0.5610 / 74.0% | 0.4799 / 76.0% | 0.6273 / 74.5% |
| Breast cancer | 529 | 1.4996 / 41.4% | 0.5257 / 74.8% | 0.5571 / 78.8% | 0.2914 / 88.1% | 0.4029 / 83.9% |
| Wine 0 vs 1 | 90 | 1.4293 / 67.8% | 0.5806 / 82.6% | 0.4939 / 81.9% | 0.2752 / 88.9% | 0.2328 / 88.9% |
| Digits 3 vs 8 | 317 | 1.5964 / 62.0% | 0.6803 / 59.1% | 0.7136 / 51.9% | 0.6605 / 59.9% | 0.8838 / 59.3% |

## Reproduce the comparison

Run `python final_report.py` from the repository root. The [original results](RESULTS.md) and [permutation control](PLACEBO.md) provide the first-round comparisons. Revised scores are in [choices](../results/adaptive.csv), [redraws](../results/adaptive_splits.csv), [control tasks](../results/adaptive_controls.csv) and [fee grids](../results/adaptive_grid.csv).
