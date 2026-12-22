# Price pairs and the decision to opt out

The two surveys ask respondents to choose between two hypothetical options or decline both. The binary target is 1 for declining both and 0 for either offered option. Each input contains two costs in the original display order. Currency units differ between surveys.

| Key | Cost per option | Respondents | Tasks per person | Opt-outs | Distinct ordered pairs |
|---|---|---:|---:|---:|---:|
| `norway` | Vehicle purchase price in NOK | 1,091 | 8 | 959 of 8,728 (10.99%) | 12 |
| `chorus` | Consultation fee in BDT | 288 | 9 | 95 of 2,592 (3.67%) | 7 |

Both columns vary within every respondent. In Norway, 763 respondents always picked a vehicle and 37 always declined. In Bangladesh, 237 always picked a facility and none always declined. Keep these respondents in scoring. Within-person AUROC is undefined for constant labels. Compare probability forecasts against a base rate estimated without held-out outcomes.

## Obtain the inputs

Place `Choice experiment data.xls` and `DCE CHORUS DATA.csv` together in any directory outside Git. Pass that directory to `qr_data.load`. Keep the original filenames, spaces, line endings and formats. The same folder can also hold the [two budget experiment files](CES_DATA.md) for a full run with `python evaluate.py --root "$QR_DATA_ROOT"`.

Both sources carry [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) attribution. The adapter reconstructs menus and recodes the choices in memory.

1. Steffen Kallbekken, William Brazil, Håkon Sælen and James Carroll, [Discreet Choice Experiment on car sales in Norway](https://data.mendeley.com/datasets/m26wv676yn/1), Mendeley Data, version 1, DOI `10.17632/m26wv676yn.1`. Select **Download All** on the linked record and extract the original workbook from the archive. The [Mendeley file record](https://data.mendeley.com/public-api/datasets/m26wv676yn/files?folder_id=root&version=1) lists the workbook size and SHA-256.
   - File `Choice experiment data.xls` (2,322,432 bytes)
   - SHA-256 `22bcd52ebdd7d308af08abb5fb0357c5f55152f3cda7d7e227edf40efe5ea6bd`
2. BRAC University, [CHORUS Bangladesh DCE Dataset](https://zenodo.org/records/19478777), Zenodo, 2026, DOI `10.5281/zenodo.19478777`. [Download CSV](https://zenodo.org/api/records/19478777/files/DCE%20CHORUS%20DATA.csv/content).
   - File `DCE CHORUS DATA.csv` (4,979,665 bytes)
   - SHA-256 `9eae85706321fac976523d575a64da58bdc93be2ba91d432792845ece66fca33`

The loader reads both files directly from the specified directory. Missing files or a checksum mismatch stop the run.

## Run and verify

Use Python with NumPy and xlrd. The adapter was checked with NumPy 2.4.3 and xlrd 2.0.2. From the repository root, run the source tests with the environment variable set. Otherwise only the unit tests run.

```sh
export QR_DATA_ROOT="/path/to/external/root"
python -m unittest discover -s tests -p test_qr_data.py -v
```

```python
import os
from pathlib import Path
from qr_data import load

panels = load(Path(os.environ["QR_DATA_ROOT"]))
X, y = panels["chorus"][0]
```

Each dictionary value is a list of respondent tuples in source order. Each tuple has a float64 matrix of shape (tasks, 2) and an int64 vector of length tasks. No identifier, task number, block or treatment indicator enters the matrix. The loader verifies each hash before parsing the corresponding source.

## Menu reconstruction

**Norway.** The numeric ID restarts in each framing arm. Pair it with `Treated` and verify one continuous block of 24 rows per person. In the workbook's original order, each triple must contain options 1, 2 and 3 with one choice. The first two rows supply vehicle prices and the third row supplies the target. Energy use, capacity, safety and framing are omitted.

**CHORUS.** The respondent key is `ID`, checked against `idno1`. The constant `Respondent_ID` is unusable. Verify all nine ordered tasks and their facility 1, facility 2 and opt-out rows. Exactly one stripped `Chosen_new` label must match its row alternative, with zero on the other rows. The deposited `Chosen` field is unreliable.

Some attribute rows in the CSV are displaced. For each of 72 block, task and facility combinations, recover the unique most frequent nonblank tuple of six attributes across the fixed survey design. This step uses all respondents' design fields and no choice labels. The winning tuple received at least 65 votes in each cell and every runner-up received at most eight. Clearing opt-out attributes and applying the recovered design changes 471 attribute rows, including 288 of the 5,184 inside consultation fees. Map free consultations to zero and retain the BDT 100, 200 and 300 levels. The matrix omits treatment cost, waiting time, service scope, referral availability, provider type and respondent demographics.

**Validation.** The source tests check reconstruction, encoding, dimensions, variation, counts and deterministic reloads. A separate checksum for each study pins all posted cost pairs and binary labels in order across 11,320 menus.

## Interpretation

These are stated choices. The fee covers only the consultation. Repeated price pairs can conceal different attributes, so these data alone cannot distinguish omitted quality from changes in preferences. A predictive comparison here cannot establish causal price effects, actual purchases or clinical utilization. Use respondent-level splits when evaluating transfer to new people. For within-person prediction, keep each target choice hidden from its context.
