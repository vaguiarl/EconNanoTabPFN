# Can economic theory be a pretraining distribution?

**Victor Aguiar** · [Prior Labs Day 22](https://platform.priorlabs.ai/advent/day/22) · [Watch the 2-minute video](https://raw.githubusercontent.com/vaguiarl/EconNanoTabPFN/main/reports/explainer.mp4) · [Full results](reports/FINAL.md) · [Run the demo](#run-the-demo)

Imagine showing a small model thousands of shopping decisions before it ever meets a real customer. If our simulated customers are too sensitive to prices, will the model make the same mistake?

I trained the course nanoTabPFN from scratch and changed **only the prior**, the distribution of synthetic tables it learns from. The first economic model learned a striking price response. In two surveys it lost to a model trained on the same tables with the labels scrambled. That failure suggested one revision. Let people differ more and weaken the simulated fee response.

**The revised mixture reduced log loss by 5.2% to 25.8% across four choice studies** relative to the original mixture. It beat the course baseline and the original mixture for every study and training seed. It also beat a regression on the price ratio in both budget studies. The shuffled model kept a small lead on the main Bangladesh split.

![Mean log loss for the course baseline, original mix and revised model across four choice studies](reports/final.png)

## What the model sees

One training table is a small prediction problem. Some rows show two prices and a binary choice. For the remaining rows the model sees only prices and must estimate the probability of the choice. No dataset identifier or economic formula enters the network.

| Training distribution | One simulated problem |
| --- | --- |
| Lines | The course baseline classifies points around a random straight line. |
| CES | One consumer with constant elasticity of substitution allocates a budget. Does the first account get more spending? |
| QRUM | Each offer has a private value. With quasilinear random utility, the consumer declines both when neither value exceeds its fee. |
| Mix | Half of each batch contains CES tasks and half contains QRUM tasks. |
| Permuted | Reuse the exact QRUM tables and shuffle the labels inside each table. The opt-out count stays fixed. |
| **Revised** | Keep the half-and-half design. Vary preferences, allow persistent local deviations, cluster choices by respondent and use weaker price effects. |

Each of the six distributions gets three matched seeds. The model has 85,538 parameters. Every run uses 750 AdamW steps, 32 fresh tables per step and 50 rows per table. Within each seed the starting weights and sequence of context lengths match exactly. No real observation enters training. [Architecture](model.py) · [Training loop](train.py) · [Original plan](PROTOCOL.md) · [Revision plan](FINAL_PLAN.md)

## Why revisit the prior?

If two fees rise, an offer that was already too expensive stays too expensive. The original QRUM network respected this monotonicity on every tested grid. Yet in Norway its average predicted opt-out probability rose from 0.7% to 48.8% across the two extreme corners. A model with [shuffled training labels](reports/PLACEBO.md) stayed near 12% and scored better. The same qualitative result held in Bangladesh.

![Survey probabilities at every fee pair, comparing QRUM against training with shuffled labels](reports/fees.png)

## One final change to the prior

**Spending.** Mix three rules for evaluating a budget. Some consumers prefer one account, others have symmetric preferences, and some respond to the absolute scale of the stakes. A consumer who deviates from the ideal rule at one price ratio tends to do so at nearby ratios. The simulator gives each such consumer a smooth random function of the log price ratio, plus fresh noise.

**Opting out.** Some people decline repeatedly and others almost never decline. A mixed logit gives the two inside offers a common respondent-specific attraction. It persists for several choices. A new person starts on the query side of the split. The network can learn that 40 decisions by five respondents convey less information than 40 independent choices.

I chose the [revised distribution](adaptive.py) after examining the first results, the price ranges, the frequency of events and the clustering of choices. This is one exploratory revision on familiar studies. The design changes several features of the prior together. It cannot establish which ingredient explains the gain or how the result will transfer to a new study.

## How it was scored

The four studies include **2,904 participants and 38,575 distinct held-out decisions**. We score probability forecasts with binary log loss in nats. A confident mistake costs more than an uncertain one. Lower is better. We average the losses of the three seeds and keep the final checkpoint of every run.

- **Budgets.** The first 10 indexed decisions by a person form the context. Predict rounds 16 onward. The revised model scored 0.5978 and 0.6054 versus 0.6153 and 0.6285 for the price-ratio regression.
- **Surveys.** Use the histories of five other people to predict new respondents. The revised model beat shuffled training in Norway (0.3564 versus 0.3662) and narrowly lost in Bangladesh (0.1652 versus 0.1649). Over 20 additional splits it beat shuffled training 20 times in Norway and 14 times in Bangladesh. Those splits reuse respondents.
- **A trade-off.** On the price grids, the revised opt-out forecast fell on 35.6% of adjacent fee increases in Norway and 19.6% in Bangladesh. Its average change across the extreme corners was only about one percentage point in each survey. Some price pairs are hypothetical and other product characteristics are omitted. The grid measures model behavior. It cannot establish a causal price effect.
- **Transfer.** The revised network beat Lines on five of six other two-feature tasks. It lost to the original Mix on five of six. On the straight-line task the course model retained a decisive advantage.

[All final comparisons](reports/FINAL.md) · [Initial experiment and controls](reports/RESULTS.md) · [Aggregate data](results/) · [Revised weights](adaptive_weights/)

## Run the demo

Use Python 3.14.6 with the pinned dependencies. From the repository root run the following commands.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
```

The demo runs both the course baseline and the revised model on six small tasks and checks 36 scores against the saved results. It needs no downloads after installation. The following commands run the offline tests and rebuild both reports from the aggregate scores.

```sh
python -m unittest discover -s tests -v
python report.py
python final_report.py
```

## Reproduce the experiment

On an Apple M1 CPU with four training threads and PyTorch 2.10.0 the 12 original training loops took 558 seconds in total. The three permutation controls added 184 seconds. The three revised runs took 106 seconds combined, about 32–40 seconds each. These are sums of per-run timings. Some runs overlapped. Installation, data loading and scoring are separate. To train the three revised seeds without replacing supplied weights, run `python adaptive.py --out scratch/revised`.

**Full replication.** Obtain the original files in the [budget data guide](reports/CES_DATA.md) and [survey data guide](reports/QR_DATA.md). Put the four unmodified files together in a local folder. Each loader verifies SHA-256 before parsing. The package excludes the source data and individual predictions.

- `CKM_II_data.dta`
- `garp_data.dta` or the original ZIP named in the budget guide
- `Choice experiment data.xls`
- `DCE CHORUS DATA.csv`

```sh
export ECON_DATA="/absolute/path/to/the/four/files"
./reproduce.sh
```

This checks the source files and checkpoint receipts, scores all models, runs the additional controls and rebuilds both reports. To replace all 18 checkpoints and recompute the results from scratch, use `./reproduce.sh --retrain`. The runner defaults to `data/` when ECON_DATA is unset. Numerical results can vary across PyTorch builds and hardware. The Markdown interpretation and video captions describe the archived run. To render the silent video from the aggregate results, install FFmpeg with libx264 and run `python video.py`.

## Course reference and data credits

The [Prior Labs teaching course](https://docs.priorlabs.ai/cookbook/pretrain_nanotabpfn_teaching) and [pinned notebook](https://github.com/PriorLabs/tabpfn-cookbook/blob/a4414310252e97bf628ac2ee34bccdae0059aaeb/notebooks/pretrain_nanotabpfn_teaching.ipynb) define the baseline. This implementation matches the small network, line generator and training budget. It separates random streams for initialization, data and context lengths to pair comparisons. [Parity tests](tests/test_course.py) check the parameters, line draws, predictions and gradients against the reference.

The [Choi et al.](https://www.openicpsr.org/openicpsr/project/116126/version/V1/view) and [Drichoutis and Nayga](https://osf.io/6yvbf/) outcomes are derived from recorded allocations. The [Norway vehicle study](https://data.mendeley.com/datasets/m26wv676yn/1) and [BRAC University CHORUS study](https://zenodo.org/records/19478777) supply stated choices. For CHORUS the loader reconstructs the design from non-choice fields, correcting 288 consultation-fee entries. The linked data guides document the recoding, licensing, source checksums, and exact tie handling.

## Attribution and license

This project is an independent implementation of the course experiment. I used AI coding assistance for implementation, analysis and preparation of the materials. All training and evaluation ran locally. The [Apache License 2.0](LICENSE) covers the original project code. The linked third-party datasets and course materials retain their respective terms and are not distributed here.
