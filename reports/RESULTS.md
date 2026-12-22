# Results on held-out choices

All scores use final checkpoints. Differences below are descriptive. Lower log loss, Brier score and calibration error are better. Percentages are displayed to one or two decimal places. See the [comparison plan](../PROTOCOL.md) for the decision rule.

## Primary log loss in nats

| Study | Lines | CES | QRUM | Mix | Rate | Logit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Choi et al. | 1.5537 | 0.8706 | 0.7554 | 0.7712 | 0.6929 | 0.6457 |
| Drichoutis & Nayga | 1.4701 | 0.8942 | 0.7908 | 0.8159 | 0.6942 | 0.6673 |
| Norway | 0.9770 | 0.5035 | 0.4521 | 0.4308 | 0.3959 | 0.4198 |
| Bangladesh | 0.3783 | 0.2156 | 0.1715 | 0.1743 | 0.1730 | 0.1716 |

Rate adds half a positive and half a negative to the observed counts. Logit uses context-standardized features, an unpenalized intercept and L2 penalty with C = 1. It uses the rate for single-class contexts.

## Paired differences from Lines

Negative values favor the alternative. Each difference uses the same seed, contexts and questions. The three seeds vary the training randomness. They share all evaluation splits.

| Study | Model | 42 | 314 | 2718 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Choi et al. | CES | -0.8886 | -0.6585 | -0.5021 | -0.6831 |
| Choi et al. | Mix | -1.0110 | -0.7356 | -0.6008 | -0.7825 |
| Drichoutis & Nayga | CES | -0.7938 | -0.5729 | -0.3608 | -0.5758 |
| Drichoutis & Nayga | Mix | -0.8877 | -0.6499 | -0.4249 | -0.6542 |
| Norway | QRUM | -0.6908 | -0.3859 | -0.4980 | -0.5249 |
| Norway | Mix | -0.7182 | -0.4048 | -0.5155 | -0.5462 |
| Bangladesh | QRUM | -0.3903 | -0.1029 | -0.1272 | -0.2068 |
| Bangladesh | Mix | -0.3866 | -0.1024 | -0.1230 | -0.2040 |

## Accuracy and calibration

ECE groups predictions into ten bins of width 0.1. It weights each absolute gap between mean probability and observed frequency by its bin share. In the surveys, all five draws enter each seed’s ECE. A high share of correct classifications can reflect a low event rate.

| Study | Model | Brier | Accuracy | Forecast | Observed | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Choi et al. | Lines | 0.3145 | 64.0% | 47.86% | 50.01% | 0.2884 |
| Choi et al. | CES | 0.2381 | 68.3% | 50.33% | 50.01% | 0.1815 |
| Choi et al. | QRUM | 0.2682 | 55.3% | 41.41% | 50.01% | 0.1367 |
| Choi et al. | Mix | 0.2287 | 67.4% | 46.73% | 50.01% | 0.1567 |
| Choi et al. | Rate | 0.2489 | 55.7% | 50.65% | 50.01% | 0.0809 |
| Choi et al. | Logit | 0.2160 | 67.3% | 50.22% | 50.01% | 0.0687 |
| Drichoutis & Nayga | Lines | 0.3053 | 64.5% | 49.84% | 54.51% | 0.2811 |
| Drichoutis & Nayga | CES | 0.2393 | 68.9% | 54.16% | 54.51% | 0.1836 |
| Drichoutis & Nayga | QRUM | 0.2777 | 55.6% | 44.91% | 54.51% | 0.1620 |
| Drichoutis & Nayga | Mix | 0.2351 | 68.0% | 51.65% | 54.51% | 0.1715 |
| Drichoutis & Nayga | Rate | 0.2464 | 57.4% | 55.22% | 54.51% | 0.0923 |
| Drichoutis & Nayga | Logit | 0.2215 | 67.0% | 55.05% | 54.51% | 0.0886 |
| Norway | Lines | 0.2366 | 71.7% | 23.78% | 10.99% | 0.2482 |
| Norway | CES | 0.1214 | 86.0% | 11.39% | 10.99% | 0.1117 |
| Norway | QRUM | 0.1177 | 87.1% | 12.53% | 10.99% | 0.1039 |
| Norway | Mix | 0.1127 | 88.7% | 12.51% | 10.99% | 0.0948 |
| Norway | Rate | 0.1052 | 89.0% | 12.44% | 10.99% | 0.0803 |
| Norway | Logit | 0.1088 | 89.0% | 11.67% | 10.99% | 0.0864 |
| Bangladesh | Lines | 0.1159 | 81.1% | 17.49% | 3.67% | 0.1588 |
| Bangladesh | CES | 0.0404 | 95.8% | 3.36% | 3.67% | 0.0307 |
| Bangladesh | QRUM | 0.0382 | 96.3% | 5.28% | 3.67% | 0.0284 |
| Bangladesh | Mix | 0.0389 | 96.3% | 5.20% | 3.67% | 0.0307 |
| Bangladesh | Rate | 0.0363 | 96.3% | 3.86% | 3.67% | 0.0020 |
| Bangladesh | Logit | 0.0363 | 96.3% | 3.36% | 3.67% | 0.0157 |

## Number of examples and shuffled context labels

Mean log loss by support size. The same query choices are scored throughout. Shuffling reassigns real labels within each main context and preserves its event count. The five-example budget task extrapolates below the pretraining minimum of ten.

| Study | Rows | Condition | Lines | CES | QRUM | Mix | Rate | Logit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Choi et al. | 5 | size | 1.8456 | 1.2387 | 0.8375 | 1.1048 | 0.7297 | 0.7987 |
| Choi et al. | 10 | main | 1.5537 | 0.8706 | 0.7554 | 0.7712 | 0.6929 | 0.6457 |
| Choi et al. | 10 | shuffled | 2.1749 | 1.1473 | 0.7732 | 0.9420 | 0.6929 | 0.8126 |
| Choi et al. | 15 | size | 1.4546 | 0.7425 | 0.7350 | 0.6576 | 0.6802 | 0.5996 |
| Drichoutis & Nayga | 5 | size | 1.7560 | 1.2960 | 0.9021 | 1.1950 | 0.7516 | 0.8276 |
| Drichoutis & Nayga | 10 | main | 1.4701 | 0.8942 | 0.7908 | 0.8159 | 0.6942 | 0.6673 |
| Drichoutis & Nayga | 10 | shuffled | 2.0095 | 1.1043 | 0.8034 | 0.9606 | 0.6942 | 0.7896 |
| Drichoutis & Nayga | 15 | size | 1.3570 | 0.7194 | 0.7602 | 0.6649 | 0.6714 | 0.6012 |
| Norway | 16 | size | 0.9974 | 0.6531 | 0.5215 | 0.4991 | 0.4615 | 0.4791 |
| Norway | 40 | main | 0.9770 | 0.5035 | 0.4521 | 0.4308 | 0.3959 | 0.4198 |
| Norway | 40 | shuffled | 0.9327 | 0.4828 | 0.4511 | 0.4317 | 0.3959 | 0.4180 |
| Bangladesh | 18 | size | 0.3701 | 0.2379 | 0.1802 | 0.1851 | 0.1804 | 0.1754 |
| Bangladesh | 45 | main | 0.3783 | 0.2156 | 0.1715 | 0.1743 | 0.1730 | 0.1716 |
| Bangladesh | 45 | shuffled | 0.3787 | 0.2227 | 0.1720 | 0.1741 | 0.1730 | 0.1745 |

## Predictions under hypothetical price changes

For budgets, drift is the mean absolute change in probability when both normalized prices rise by a factor of exp(0.25) with context fixed. For surveys, report the fraction of 24 adjacent edges on which opt-out probability decreases and of nine elementary rectangles with negative increments. An increment is the sum at the high–high and low–low corners minus the other two. Both violation counts use a tolerance of 0.00001. A flat forecast passes all three checks.

| Model | Choi drift | D&N drift | Norway edges | Bangladesh edges | Norway rect. | Bangladesh rect. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lines | 20.99% | 32.39% | 21.83% | 19.83% | 30.07% | 28.59% |
| CES | 4.88% | 9.68% | 50.78% | 48.61% | 79.41% | 87.26% |
| QRUM | 14.86% | 26.88% | 0.00% | 0.00% | 0.00% | 0.00% |
| Mix | 6.90% | 12.55% | 3.83% | 1.39% | 16.15% | 7.26% |
| Rate | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Logit | 5.45% | 10.47% | 42.00% | 8.00% | 52.00% | 12.00% |

## Transfer beyond choice experiments

Forty stratified context labels per task. The first three are the course examples. The other tasks use only two features. Breast cancer and wine use the first two columns, wine compares classes 0 and 1, and digits compares 3 and 8 through mean brightness of the top and bottom halves. These fixed test splits measure narrow transfer. The control logistic regression follows the course and uses the original feature scales.

| Task | Queries | Lines | CES | QRUM | Mix | Logit | Forest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| line | 200 | 0.0944 | 0.5147 | 0.5077 | 0.4048 | 0.2377 | 0.1995 |
| sine wave | 200 | 1.1208 | 0.7416 | 0.6567 | 0.5782 | 0.5199 | 0.6292 |
| sine + fast wave | 200 | 0.8439 | 0.5438 | 0.6855 | 0.5180 | 0.4799 | 0.6273 |
| breast_cancer | 529 | 1.4996 | 0.4518 | 1.1001 | 0.5257 | 0.2914 | 0.4029 |
| wine_0_1 | 90 | 1.4293 | 0.4832 | 1.0361 | 0.5806 | 0.2752 | 0.2328 |
| digits_3_8 | 317 | 1.5964 | 0.9497 | 0.6623 | 0.6803 | 0.6605 | 0.8838 |

## Exploratory checks added after seed 42

The [permutation experiment](PLACEBO.md) removes the price signal during QRUM training. The corner gap is the mean forecast at the highest pair of fees minus that at the lowest pair. The main QRUM rows are repeated here for comparison.

| Study | Training | Log loss | Corner gap | Edges | Rectangles |
| --- | ---: | ---: | ---: | ---: | ---: |
| Norway | QRUM | 0.4521 | +48.08% | 0.00% | 0.00% |
| Norway | Permuted | 0.3662 | -0.15% | 72.83% | 52.89% |
| Bangladesh | QRUM | 0.1715 | +28.95% | 0.00% | 0.00% |
| Bangladesh | Permuted | 0.1649 | -0.12% | 77.33% | 46.81% |

For budgets, apply the same logistic regression to one standardized feature, log(p₁/p₂). This imposes the scale restriction exactly. Compare the original two-price regression and CES at ten observations.

| Study | Ratio logit | Two-price logit | CES |
| --- | ---: | ---: | ---: |
| Choi et al. | 0.6153 | 0.6457 | 0.8706 |
| Drichoutis & Nayga | 0.6285 | 0.6673 | 0.8942 |

For surveys, redraw the five folds and five context samples per fold with 20 new split seeds (227–246). Average over the three training seeds first. Each reported range spans the minimum and maximum over these splits. The same respondents recur, so the ranges describe design sensitivity.

| Study | Model | Mean | Min | Max | Wins vs rate / 20 | Wins vs QRUM / 20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Norway | Lines | 0.9809 | 0.8133 | 1.1126 | 0 | 0 |
| Norway | CES | 0.4982 | 0.4518 | 0.5384 | 0 | 0 |
| Norway | QRUM | 0.4547 | 0.4421 | 0.4748 | 0 | — |
| Norway | Mix | 0.4376 | 0.4231 | 0.4565 | 0 | 20 |
| Norway | Rate | 0.4026 | 0.3827 | 0.4249 | — | 20 |
| Norway | Logit | 0.4239 | 0.3977 | 0.4464 | 0 | 20 |
| Norway | Permuted | 0.3703 | 0.3608 | 0.3826 | 20 | 20 |
| Bangladesh | Lines | 0.4462 | 0.3732 | 0.5340 | 0 | 0 |
| Bangladesh | CES | 0.2125 | 0.1970 | 0.2236 | 0 | 0 |
| Bangladesh | QRUM | 0.1767 | 0.1665 | 0.1874 | 2 | — |
| Bangladesh | Mix | 0.1793 | 0.1664 | 0.1913 | 1 | 1 |
| Bangladesh | Rate | 0.1747 | 0.1666 | 0.1843 | — | 18 |
| Bangladesh | Logit | 0.1746 | 0.1665 | 0.1863 | 11 | 15 |
| Bangladesh | Permuted | 0.1692 | 0.1616 | 0.1776 | 20 | 20 |

## Machine-readable results

Full precision is in [real](../results/real.csv), [controls](../results/controls.csv), [permutation](../results/placebo.csv), [ratio](../results/ratio.csv), [fee predictions](../results/fee_grid.csv) and [split sensitivity](../results/splits.csv). A blank seed denotes one deterministic reference. No personal observations appear in these tables.
