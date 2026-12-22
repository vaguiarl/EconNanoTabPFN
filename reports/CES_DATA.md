# Two-good budget experiments

These studies record allocations on a budget line. We derive a binary outcome by asking whether the participant spent strictly more on account x than on account y. The task measures prediction of spending direction. It cannot establish that a participant has CES preferences.

| Key | Participants | Rounds each | Decisions | x wins | Exact ties coded 0 | Constant-label panels |
|---|---:|---:|---:|---:|---:|---:|
| `choi2014` | 1,182 | 25 | 29,550 | 14,882 | 14 | 40 |
| `drichoutis2020` | 343 | 60 | 20,580 | 11,261 | 96 | 7 |

## Rebuild from the public files

Install NumPy and pandas. Place both Stata files in one directory outside Git and pass that directory to `ces_data.load`. The loader reads only local data and verifies each Stata file against its SHA-256 before parsing.

1. From [Choi, Kariv, Müller and Silverman, *Who Is (More) Rational?*, AER replication archive V1](https://www.openicpsr.org/openicpsr/project/116126/version/V1/view), use `Data_and_Code_for_AER/CKM_II_data.dta`. The similarly named `CKMS_I_data8-correctedHM.dta` lacks the trial-level fields.
2. From [Drichoutis and Nayga, *Economic Rationality under Cognitive Load*](https://osf.io/6yvbf/), [download the replication ZIP](https://osf.io/download/5v6dh/) and extract only `garp_data.dta`. Alternatively, save the ZIP as `drichoutis_nayga_cognitive_load_2020.zip` beside the Choi file. The adapter reads that member directly. Exclude the mirrored copy.

| File | SHA-256 |
|---|---|
| `CKM_II_data.dta` | `98871b6ee5d5b5d84c9fa963a18fbaadf0739e8cdb88fc101a74ecdbea0b1c37` |
| `garp_data.dta` | `13062a4617ef5895b76848c3fa29c3187e895bca516b89604de3dbe49c74b772` |
| Original OSF ZIP, for reference | `60c3fa6402444229050532b5f3c47435e9529885dd80ec8193183f5a034b8e34` |

The loader reads files directly from the specified directory. If both the ZIP and `garp_data.dta` are present, it checks the extracted file and stops on a mismatch. If only the ZIP is present, it verifies the Stata file at the archive root against the same hash.

Run from the EconNanoTabPFN project root. Point `CES_DATA_ROOT` at the directory containing the two inputs.

```sh
export CES_DATA_ROOT=/path/to/source-directory
python -m unittest discover -s tests -p 'test_ces_data.py' -v
python - <<'PY'
from pathlib import Path
import os
import ces_data
for name, participants in ces_data.load(Path(os.environ["CES_DATA_ROOT"])).items():
    print(name, len(participants), sum(len(y) for X, y in participants))
PY
```

## Measurement and ordering

The return value maps each key to a list of participant tuples `(X, y)`. Each row of float64 `X` is `[log(p_x/B), log(p_y/B)]`, with natural logarithms and offered budget B. For intercepts a and b the budget is x/a + y/b = 1, so the two normalized prices are 1/a and 1/b. Realized expenditure never enters the denominator. The int64 vector `y` equals one exactly when x·b > y·a.

- **Choi** uses source-labeled intercepts `pointx01…25` and `pointy01…25`, with demands `xc1…25` and `yc1…25` used only for labels. Sort by `new_nohhold`, `nomem` and then round index. Of 2,340 source records, 1,158 have no experimental fields and 1,182 have all 25 rounds. The round index gives canonical order.
- **Drichoutis and Nayga** uses `px` and `py`. The archive's `setup.do` sets these to 1/cutx and 1/cuty, respectively, before writing `garp_data.dta`. Invert them to recover the posted intercepts. Use `x` and `y` only for labels. Sort by `id` then `Period` 1–60 within the budget task. This order does not identify when the block occurred relative to other tasks.

Both sources record amounts and intercepts on a tenth-unit grid. After conversion to float64, the largest deviation from that grid is below 0.00001 units. The adapter checks this bound, recovers integer tenths and compares integer cross-products. Using the stored single-precision reciprocal prices directly would incorrectly turn 48 of the second study's ties into first-account wins. The maximum absolute deviation of x/a + y/b from one is 0.009392 in Choi and 0.001645 in Drichoutis and Nayga, rounded to six places. Keep these recorded choices without projecting back onto the line.

Only the two offered prices enter the model. Subject keys and trial indices determine order. Both uniform-label and mixed-label panels remain in the data. For within-person forecasting, condition on earlier rounds and evaluate later ones. Use participant-level splits for model selection and report any undefined single-class metrics separately. We inspected these data before setting the comparison plan, so the results are exploratory.
