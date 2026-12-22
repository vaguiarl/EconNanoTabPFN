"""Read two pinned stated-choice sources into respondent-level (prices, opt-out) arrays."""

from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
from pathlib import Path

import numpy as np
import xlrd


NORWAY = "Choice experiment data.xls"
CHORUS = "DCE CHORUS DATA.csv"
SHA256 = {
    NORWAY: "22bcd52ebdd7d308af08abb5fb0357c5f55152f3cda7d7e227edf40efe5ea6bd",
    CHORUS: "9eae85706321fac976523d575a64da58bdc93be2ba91d432792845ece66fca33",
}
ATTRS = ("MedicineTreatmentCost", "WaitingTime", "ServicesBeyondMCH",
         "ReferralServices", "ProviderType", "ConsultationFee")
ALTS = ("Facility_1", "Facility_2", "Opt-out")
FEES = {"Free": 0, "BDT 100": 100, "BDT 200": 200, "BDT 300": 300}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _read(root, name):
    path = root / name
    if not path.is_file():
        raise FileNotFoundError(f"Expected {path}. See reports/QR_DATA.md.")
    raw = path.read_bytes()
    _require(sha256(raw).hexdigest() == SHA256[name], f"SHA-256 mismatch for {path}")
    return raw


def _pack(prices, choices, n, tasks, counts):
    x = np.asarray(prices, dtype=np.float64).reshape(n, tasks, 2)
    selected = np.asarray(choices).reshape(n, tasks, 3)
    _require(np.isin(selected, (0, 1)).all() and (selected.sum(axis=2) == 1).all(),
             "Expected one binary choice per menu")
    _require(tuple(selected.sum(axis=(0, 1))) == counts, "Unexpected alternative counts")
    _require(np.isfinite(x).all() and (x >= 0).all(), "Unexpected posted price")
    return list(zip(x, selected[:, :, 2].astype(np.int64)))


def _norway(raw):
    sheet = xlrd.open_workbook(file_contents=raw).sheet_by_name("Choice experiment data")
    header = ["ID", "Cost", "Energy", "Capacity", "Safety", "Choice", "Treated", "Option "]
    _require(sheet.nrows == 26185 and sheet.row_values(0) == header, "Norway schema changed")
    keys, prices, choices = [], [], []
    for i in range(26184):
        rid, cost, _, _, _, chosen, arm, option = sheet.row_values(i + 1)
        if i % 24 == 0:
            keys.append((arm, rid))
        _require(keys[-1] == (arm, rid) and option == i % 3 + 1, "Norway block/order error")
        if option == 3:
            _require(cost == "", "Norway outside option has a price")
        else:
            _require(cost in (350000, 400000, 450000, 500000), "Unknown NOK price")
            prices.append(cost)
        choices.append(chosen)
    expected = {(arm, i) for arm in (0, 1) for i in range(1, 547 - arm)}
    _require(set(keys) == expected, "Norway compound respondent keys changed")
    return _pack(prices, choices, 1091, 8, (4007, 3762, 959))


def _mode(counts):
    ranked = counts.most_common(2)
    _require(ranked and all(ranked[0][0]), "Missing or incomplete CHORUS design")
    _require(len(ranked) == 1 or ranked[0][1] > ranked[1][1], "Ambiguous CHORUS design")
    _require(ranked[0][1] >= 65 and (len(ranked) == 1 or ranked[1][1] <= 8),
             "Unexpected CHORUS design frequencies")
    return ranked[0][0]


def _chorus(raw):
    # Recover the fixed experimental design using only attributes, never choices.
    votes = defaultdict(Counter)
    keys, rows, choices = [], [], []
    source = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    for i, row in enumerate(source):
        rid, block = int(row["ID"]), row["Block_Set"].strip()
        task, alt = row["ChoiceSet"].strip(), row["Alternative"].strip()
        _require(rid == int(row["idno1"]) and row["Respondent_ID"] == "1",
                 "CHORUS respondent check failed")
        if i % 27 == 0:
            keys.append((rid, block))
        _require(keys[-1] == (rid, block) and int(row["caseNo"]) == i + 1
                 and task == f"Choice Set_{i // 3 % 9 + 1}" and alt == ALTS[i % 3]
                 and alt == row["Alternative_slno"].strip(), "CHORUS block/order error")
        label = row["Chosen_new"].strip()
        _require(label in ("0", alt), "Invalid CHORUS choice label")
        choices.append(label == alt)
        cell = (block, task, alt)
        attrs = tuple(row[k].strip() for k in ATTRS)
        rows.append((cell, attrs))
        if alt != "Opt-out" and any(attrs):
            votes[cell][attrs] += 1
    ids = set(range(1, 127)) | set(range(141, 303))
    _require(len(rows) == 7776 and {rid for rid, _ in keys} == ids and len(votes) == 72,
             "CHORUS respondent or design counts changed")
    design = {cell: _mode(counts) for cell, counts in votes.items()}
    prices, repairs = [], 0
    for cell, attrs in rows:
        inside = cell[2] != "Opt-out"
        fixed = design[cell] if inside else ("",) * len(ATTRS)
        repairs += attrs != fixed
        if inside:
            _require(fixed[-1] in FEES, "Unknown BDT fee")
            prices.append(FEES[fixed[-1]])
    _require(repairs == 471, "CHORUS repair count changed")
    return _pack(prices, choices, 288, 9, (1370, 1127, 95))


def load(root: Path):
    """Read both files from one directory, preserving source order and NOK/BDT units."""
    root = Path(root).expanduser()
    return {"norway": _norway(_read(root, NORWAY)), "chorus": _chorus(_read(root, CHORUS))}
