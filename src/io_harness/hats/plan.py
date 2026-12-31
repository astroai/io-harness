"""What can be asked about any catalog in HATS, see io_harness/sweep.py: all of its columns, and the rows with certain
numbers or in certain places. The catalog should be so small that all of it fits into memory.
"""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from io_harness.hats.contract import INDEX
from io_harness.hats.readers.truth import Reader, _field, catalog

TOGETHER = 40  # columns that one question asks for
MOST = 300_000  # rows of a catalog that is matched with another one, or written
# Catalogs with some of the same stars. Others, and those whose partner is not there, are matched with themselves.
PARTNERS = {
    "Movers": "RR-Lyrae",
    "Companions": "Orbits",
    "Spectroscopic": "Flares",
    "Multiple-orbits": "Orbits",
    "Flares": "Young-stars",
    "Young-stars": "Flares",
    "RR-Lyrae": "Movers",
    "Orbits": "Multiple-orbits",
}


def questions(path, chance):
    for one in _questions(path, chance):
        yield {"rule": "named"} | one  # as those of what is nested come in any order


def _questions(path, chance):
    yield {"title": "columns and pixels", "ask": "about"}
    _, said = catalog(path)
    names = [name for name in Reader().about(path)["columns"] if name != INDEX]
    found = Reader()._read(path, names)
    different = [name for name in names if pa.types.is_integer(found[name].type) and _all_differ(found[name])]
    different += [name for name in names if pa.types.is_floating(found[name].type) and _all_differ(found[name])]
    if not different or not len(found):
        return
    key = said.get("hats_cols_sort", "").split()
    key = key[0] if key and key[0] in different else different[0]
    columns = list(_columns(found.schema, names))
    fill = {name: 77 for name in columns if _needs_fill(_field(found, name))}
    others = [name for name in columns if name != key]
    for i in range(0, len(others), TOGETHER):
        some = [key, *others[i : i + TOGETHER]]
        given = {"columns": some, "fill": {name: fill[name] for name in some if name in fill} or None}
        yield {"title": f"all rows of {others[i]} and {len(some) - 2} more", "ask": "rows", "given": given}
    whole = [name for name in others if name not in fill]
    some = [key, *chance.sample(whole, min(6, len(whole)))]
    given = {"columns": some, "size": chance.randint(100, 5000), "seed": chance.randrange(1000), "fill": None}
    yield {"title": "a training over some columns", "ask": "epoch", "given": given}

    floats = [name for name in names if pa.types.is_floating(found[name].type) and found[name].null_count < len(found)]
    for name in chance.sample(floats, min(2, len(floats))):
        limit = pc.quantile(found[name].cast("f8"), chance.random())[0].as_py()
        if np.isfinite(limit):
            given = {"column": name, "limit": limit, "columns": some}
            yield {"title": f"rows with {name} below {limit:.4g}", "ask": "below", "given": given}
    if pa.types.is_integer(found[key].type):
        ids = [found[key][chance.randrange(len(found))].as_py() for _ in range(5)] + [1]
        yield {"title": "rows by their ids", "ask": "with_ids", "given": {"column": key, "ids": ids, "columns": some}}
    for radius in (0.01, 1.0, 20.0):
        row = chance.randrange(len(found))
        ra, dec = (float(found[said[name]][row].as_py()) for name in ("hats_col_ra", "hats_col_dec"))
        ra, dec = ra + chance.uniform(-0.3, 0.3) * radius, max(-90, min(90, dec + chance.uniform(-0.3, 0.3) * radius))
        given = {"ra": ra % 360, "dec": dec, "radius": radius, "columns": some}
        yield {"title": f"rows within {radius} degrees", "ask": "cone", "given": given}
        ends = [max(0.0, ra - radius), min(360.0, ra + radius)], [max(-90.0, dec - radius), min(90.0, dec + radius)]
        given = {"ra": ends[0], "dec": ends[1], "columns": some}
        yield {"title": f"rows in a box of {2 * radius} degrees", "ask": "box", "given": given}
        if abs(dec) + radius < 85:
            corners = [(ra - radius, dec - radius), (ra + radius, dec - radius / 2), (ra, dec + radius)]
            given = {"corners": [(a % 360, b) for a, b in corners], "columns": some}
            yield {"title": f"rows in a triangle of {2 * radius} degrees", "ask": "polygon", "given": given}
    if len(found) <= MOST and pa.types.is_integer(found[key].type):
        yield from _two_catalogs(path, key, columns, chance)
        size = max(100, len(found) // chance.choice((2, 10, 40)))
        given = {"size": size, "margin": chance.choice([5.0, 60.0]), "key": key}
        written = [key, *chance.sample(others, min(20, len(others)))]
        look = ["look", {"columns": written, "fill": {name: fill[name] for name in written if name in fill} or None}]
        yield {"title": "another catalog with all of its rows", "ask": "rewrite", "given": given, "look": look}


def _two_catalogs(path, key, columns, chance):
    other = Path(path).parent / PARTNERS.get(Path(path).name, "")
    other = str(other) if (other / "hats.properties").exists() and other != Path(path).parent else path
    said = catalog(other)[1]
    names = [key, key if other == path else said["hats_cols_sort"].split()[0]]
    given = {"other": other, "names": names}
    what = "itself" if other == path else Path(other).name
    radius = chance.uniform(1, 20) if other == path else chance.uniform(20, 200)  # they have few stars in common
    for how in ("inner", "left", "outer"):
        more = {"radius": radius, "how": how}
        yield {"title": f"pairs with {what}, {how}", "ask": "pairs", "given": given | more, "rule": "near"}
    more = {"radius": 10 * radius, "count": 3}
    yield {"title": f"3 neighbours in {what}", "ask": "neighbours", "given": given | more, "rule": "near"}

    found = Reader()._read(other, Reader().about(other)["columns"])
    if not _all_differ(found[names[1]]):
        return
    theirs = [name for name in _columns(found.schema, found.schema.names) if name != names[1]]
    some = [names[1], *chance.sample(theirs, min(10, len(theirs)))]
    fill = {name: 77 for name in some if _needs_fill(_field(found, name))}
    more = {"columns": some, "fill": fill or None}
    yield {"title": f"rows of {what} that it has too", "ask": "joined", "given": given | more}
    both = [name for name in some if name in columns]
    if both[:1] != [key]:
        return
    fill = {name: 77 for name in both if name in fill or _needs_fill(_field(Reader()._read(path, [name]), name))}
    given = {"other": other, "columns": both, "fill": fill or None}
    yield {"title": f"its rows and those of {what} in one", "ask": "both", "given": given}


def _all_differ(column):
    return not column.null_count and pc.count_distinct(column).as_py() == len(column)


def _columns(schema, names):
    """Those that the contract has words for, and the fields of nested ones."""
    for name in names:
        kind = schema.field(name).type
        if _is_plain(kind):
            yield name
        elif pa.types.is_struct(kind):
            yield from (f"{name}.{field.name}" for field in kind if _is_plain(field.type))


def _is_plain(kind):
    if pa.types.is_list(kind) or pa.types.is_large_list(kind):
        return _is_number(kind.value_type)
    return _is_number(kind) or pa.types.is_string(kind) or pa.types.is_large_string(kind)


def _is_number(kind):
    return any(ask(kind) for ask in (pa.types.is_integer, pa.types.is_floating, pa.types.is_timestamp))


def _needs_fill(column):
    if pa.types.is_list(column.type) or pa.types.is_large_list(column.type):
        column = column.flatten()
    return column.null_count and (pa.types.is_integer(column.type) or pa.types.is_timestamp(column.type))
