"""Read two real budget experiments. See reports/CES_DATA.md for provenance."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

_CHOI = "CKM_II_data.dta"
_DN = "garp_data.dta"
_ARCHIVE = "drichoutis_nayga_cognitive_load_2020.zip"
_HASHES = {
    _CHOI: "98871b6ee5d5b5d84c9fa963a18fbaadf0739e8cdb88fc101a74ecdbea0b1c37",
    _DN: "13062a4617ef5895b76848c3fa29c3187e895bca516b89604de3dbe49c74b772",
}


def _read(root, name, columns):
    """Check the bytes actually consumed, including a single member of the OSF zip."""
    path = root / name
    if path.is_file():
        data = path.read_bytes()
    elif name == _DN and (root / _ARCHIVE).is_file():
        with ZipFile(root / _ARCHIVE) as archive:
            if archive.namelist().count(name) != 1:
                raise ValueError(f"Expected one {name} at the root of {_ARCHIVE}.")
            data = archive.read(name)
    else:
        alternative = f" or {root / _ARCHIVE}" if name == _DN else ""
        raise FileNotFoundError(f"Expected {path}{alternative}. See reports/CES_DATA.md.")
    if sha256(data).hexdigest() != _HASHES[name]:
        raise ValueError(f"Unexpected SHA-256 for {name}. See reports/CES_DATA.md.")
    return pd.read_stata(
        BytesIO(data), columns=columns, convert_categoricals=False, convert_dates=False
    )


def _tenths(values):
    # The Stata files store one-decimal experimental values in binary floating point.
    ticks = np.rint(values * 10.0)
    if not np.isfinite(values).all() or np.any(np.abs(values - ticks / 10.0) > 1e-5):
        raise ValueError("Expected finite one-decimal experimental values")
    return ticks.astype(np.int64)


def _panels(intercepts, quantities):
    """Inputs have shape (participants, rounds, 2), in original account order."""
    if (intercepts.shape != quantities.shape or intercepts.ndim != 3
            or intercepts.shape[1] < 12 or intercepts.shape[2] != 2):
        raise ValueError("Expected at least 12 two-good decisions per participant")
    limits = _tenths(intercepts)
    chosen = _tenths(quantities)
    if (limits <= 0).any() or (chosen < 0).any():
        raise ValueError("Invalid budget intercept or quantity")
    # Price divided by the offered budget is the reciprocal of the axis intercept.
    features = np.log(10.0 / limits)
    # Exact integer comparison avoids converting equal spending to a win by rounding.
    labels = (chosen[..., 0] * limits[..., 1] > chosen[..., 1] * limits[..., 0])
    return list(zip(features, labels.astype(np.int64)))


def load(root):
    """Return ordered lists of (N x 2 log normalized prices, N binary labels)."""
    root = Path(root).expanduser()
    keys = ["new_nohhold", "nomem"]
    rounds = range(1, 26)
    fields = [[f"point{g}{i:02d}" for i in rounds] for g in "xy"]
    fields += [[f"{g}c{i}" for i in rounds] for g in "xy"]
    cols = [name for field in fields for name in field]
    choi = _read(root, _CHOI, keys + cols).dropna(how="all", subset=cols).sort_values(keys)
    if len(choi) != 1182 or choi[keys].isna().any().any() or choi.duplicated(keys).any():
        raise ValueError("Unexpected Choi participant keys")
    ax, ay, x, y = [choi[names].to_numpy(dtype=np.float64) for names in fields]
    choi_panels = _panels(np.stack((ax, ay), axis=-1), np.stack((x, y), axis=-1))

    dn = _read(root, _DN, ["id", "Period", "px", "py", "x", "y"]).sort_values(["id", "Period"])
    sizes = dn.groupby("id").size()
    if (len(sizes) != 343 or not sizes.eq(60).all()
            or not np.array_equal(dn["Period"].to_numpy(), np.tile(np.arange(1, 61), 343))):
        raise ValueError("Expected 343 complete Drichoutis–Nayga panels")
    prices = dn[["px", "py"]].to_numpy(dtype=np.float64).reshape(343, 60, 2)
    amounts = dn[["x", "y"]].to_numpy(dtype=np.float64).reshape(343, 60, 2)
    return {"choi2014": choi_panels, "drichoutis2020": _panels(1.0 / prices, amounts)}
