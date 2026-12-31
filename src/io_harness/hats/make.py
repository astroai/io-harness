"""Catalogs that have no other pixels than those that were fetched, and one with what those do not have."""

import re
import shutil
from pathlib import Path

import lsdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def catalog(path, source):
    """The files are the same. Only what the catalog says about itself is new."""
    path = Path(path)
    shutil.copytree(source, path)
    places = [(int(p.parent.parent.name[7:]), int(p.stem[5:]), p) for p in path.glob("dataset/Norder=*/Dir=*/Npix=*")]
    lines = [f"{order},{pixel}\n" for order, pixel, _ in sorted(places)]
    (path / "partition_info.csv").write_text("Norder,Npix\n" + "".join(lines))
    rows = sum(pq.read_metadata(place).num_rows for *_, place in places)
    about = path / "hats.properties"
    about.write_text(re.sub(r"(?m)^hats_nrows=.*$", f"hats_nrows={rows}", about.read_text()))


def corners(path):
    """1000 rows with all types of numbers, missing values, texts, days, and lists of the same length."""
    n, chance = 1000, np.random.default_rng(3)
    is_missing = chance.random(n) < 0.2
    columns = {
        "id": pa.array(chance.permutation(n) * 7 - 50),
        "ra": pa.array(chance.uniform(0, 360, n)),
        "dec": pa.array(np.degrees(np.arcsin(chance.uniform(-1, 1, n)))),
    }
    for kind in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"):
        limits = np.iinfo(kind)
        most = min(limits.max, 2**63 - 1)  # lsdb 0.12 cannot write the statistics of larger ones
        numbers = chance.integers(limits.min, most, n, kind, endpoint=True)
        columns[kind] = pa.array(numbers)
        columns[f"{kind}-missing"] = pa.array(numbers, mask=is_missing)
    for kind in ("float32", "float64"):
        numbers = chance.normal(size=n).astype(kind)
        numbers[::50] = np.nan
        columns[kind] = pa.array(numbers)
        columns[f"{kind}-missing"] = pa.array(numbers, mask=is_missing)
    words = np.array(["", "a", "zwölf", "星", "a longer text, with a comma"], object)[chance.integers(0, 5, n)]
    columns |= {
        "bool": pa.array(numbers > 0),
        "bool-missing": pa.array(numbers > 0, mask=is_missing),
        "words": pa.array(words),
        "words-missing": pa.array(words, mask=is_missing),
        "times": pa.array(chance.integers(0, 2**50, n), pa.timestamp("us")),
        "days": pa.array(chance.integers(-10_000, 30_000, n).astype("i4"), pa.date32()),
        "vectors": pa.FixedSizeListArray.from_arrays(pa.array(chance.normal(size=8 * n).astype("f4")), 8),
    }
    table = pa.table(columns)
    frame = pd.DataFrame(
        {name: pd.Series(column, dtype=pd.ArrowDtype(column.type)) for name, column in columns.items()}
    )
    made = lsdb.from_dataframe(frame, highest_order=3, partition_rows=100, margin_threshold=None, schema=table.schema)
    made.write_catalog(path, catalog_name="corners", as_collection=False, progress_bar=False, should_write_skymap=False)


if __name__ == "__main__":
    import sys

    globals()[sys.argv[1]](*sys.argv[2:])
