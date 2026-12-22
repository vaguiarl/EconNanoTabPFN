# Comparison plan · 22 December 2026

Written before scoring these networks, after inspecting the data, historical
TabPFN-3 results and class frequencies. This is an exploratory replication
on familiar datasets. No hyperparameter search, validation selection or
real-data weight updates. Preserve weak and negative results.

## What changes

Start from the [Prior Labs course](https://docs.priorlabs.ai/cookbook/pretrain_nanotabpfn_teaching)
small line-prior experiment. Train four models per seed (42, 314, 2718).
Only the synthetic task distribution changes. Compare all four at 750 steps
of AdamW with cosine decay, initial LR 0.001, 32 tables per step, 50 rows,
two feature columns, two blocks of width 48 with four heads, and a common
random split length of 10 to 47 per batch. Match the parameter initialization
and context-length stream across arms within seed. Use the final checkpoint.
One table represents a decision maker under CES or a population under QRUM.
The mix contains 16 whole tables from each economic prior per batch.

- Lines follows the course's first random linear classification task.
- CES uses log prices divided by budget, expressed as log(p / budget).
  The label is whether the first good gets more spending than the second.
  With elasticity s and taste weight a, log expenditure odds equal
  s log(a/(1−a)) + (1−s) log(p1/p2). Draw log s uniformly on [−1.4,1],
  taste log odds from N(0,0.75²) and two independent standard normal log prices.
  Add independent N(0,0.1²) noise to the log odds before thresholding at zero.
- QRUM assigns each offer a value relative to declining. The label is one
  if both values are at most their fees. Draw two population means from
  N(0.6,0.8²), correlation uniformly on [−0.6,0.8], unit marginal variances
  and fresh correlated normal valuations per row. Fees are independent standard
  normal deviations from reference fees. These are synthetic monetary units.
- The mixture gives the model no task ID. Each model receives the same two
  features and context labels at evaluation. The prior changes label frequencies,
  noise and input distributions along with economic structure.

## Real tests

1. **Allocation.** Choi 2014 and Drichoutis–Nayga 2020. Each person is a
   separate task. Use the first 10 presented records as context and score
   records 16 onward. Repeat with the first 5 or 15 on the same queries.
   The binary target is derived from observed allocations. Ties count as zero.
   Use offered budgets only. This tests new choices by the same person.
2. **Opt-out.** Norway cars and CHORUS facilities. Each person is queried
   against complete histories of five other people, or two for the small-context
   check. Sample without replacement from the other four folds of a fixed random
   five-fold split. Repeat the context draw five times and average losses,
   preserving all constant-label groups. Only the two posted prices or consultation
   fees enter. Nonprice characteristics vary in the real experiments. Prediction
   here does not identify the response to an intervention on price.
3. **Controls.** The three teaching examples and three standard two-feature
   classification problems are secondary transfer checks. On the primary real
   tasks shuffle labels within context to preserve prevalence and break the
   price association, without any change to query labels. Compare a smoothed
   context rate and L2 logistic regression using the same labels and features.

## Decision rule

Score mean binary log loss (nats, floor 1e-7 on both tails), lower is better.
Average query losses within person, then people, then seeds. Report the four
datasets separately. Primary differences are CES minus lines for each budget
dataset and QRUM minus lines for each survey. Ask if the mixture improves on
lines across all four. Also compare Brier score, mean forecast vs event frequency,
10 equal-width bin calibration error and accuracy. Show paired seed results and
context-size sensitivity. Repeated use of people as survey context creates
dependence. Report descriptive differences without treating individual menu
rows or draws as independent samples.

Check CES invariance under a common proportional increase of both normalized
prices (add 0.25 to both logged inputs). On the 4-by-4 fee grid check opt-out
monotonicity along each dimension and the nonnegative rectangle increments of
a joint CDF, with tolerance 1e-5. The response surface includes hypothetical
combinations. No claim of global rationality or identification follows.
