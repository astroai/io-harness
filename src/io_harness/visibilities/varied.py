"""Observations that are right but unlike the real ones, in versions 2 and 4 of the Measurement Set, in the many ways
that casacore and Zarr can store them.
"""

import math
from types import SimpleNamespace

import numpy as np
import zarr
from casacore import tables
from zarr import codecs

from io_harness.noise import varied

LARGEST = 1 << 19  # visibilities of a part
MANY, CHANNELS = 18_290, 64  # rows and channels of the VLA in questions.py, whose questions draw rows up to there
POLARIZATIONS = {5: "RR", 6: "RL", 7: "LR", 8: "LL", 9: "XX", 10: "XY", 11: "YX", 12: "YY", 1: "I", 2: "Q"}
SETUPS = ((9, 10, 11, 12), (5, 6, 7, 8), (9, 12), (5, 8), (9,), (1,), (1, 2), (8, 5))
START = 5.0e9  # seconds since the Modified Julian Day 0
UNIX = 40_587 * 86_400
SUBTABLES = ("ANTENNA", "DATA_DESCRIPTION", "FEED", "FIELD", "FLAG_CMD", "HISTORY", "OBSERVATION", "POINTING")
SUBTABLES += ("POLARIZATION", "PROCESSOR", "SPECTRAL_WINDOW", "STATE")


def write(folder, chance):
    """The parts share antennas and fields. Rows are all pairs at all times, which version 4 asks for."""
    is_large = chance.random() < 0.25
    antennas = 60 if is_large else chance.randint(2, 40)
    first, second = np.triu_indices(antennas, 0 if is_large else chance.choice((0, 1)))
    if is_large:  # 1829 pairs at 10 times
        first, second = first[:1829], second[:1829]
    names = [f"{chance.choice(('A', 'ea', 'CS00', 'Ant '))}{i}" for i in range(antennas)]
    seen = SimpleNamespace(names=names, first=first, second=second, fields=chance.randint(1, 4), about="")
    seen.parts = [_part(chance, seen, is_large and not i) for i in range(chance.choice((1, 2)))]
    version = chance.choice((2, 4))
    path, about = (_version_2 if version == 2 else _version_4)(folder, seen, chance)
    shapes = " and ".join("x".join(map(str, part.vis.shape)) for part in seen.parts)
    one, last = f"{'VLBA' if len(seen.parts) == 2 else 'GMRT'}{'-v4' * (version == 4)}", len(seen.parts) - 1
    asked = [f"{one}: what is in it", *(f"{one}: all of part {i}" for i in range(last + 1))]
    asked += [f"{one}: {what} of part {i}" for what in ("directions", "times and antennas") for i in {0, last}]
    large = f"VLA{'-v4' * (version == 4)}"
    asked.append(f"{large}: which data it has")
    if is_large:
        asked += [
            f"{large}: {what}" for what in ("4096 neighbouring rows", "1024 random rows", "8 channels of all rows")
        ]
    return path, f"version {version}, {shapes}, {about}", asked


def _part(chance, seen, is_large):
    pairs, setup = len(seen.first), chance.choice(SETUPS)
    times = MANY // pairs if is_large else chance.randint(1, min(30, max(1, MANY // pairs)))
    most = max(1, LARGEST // (times * pairs * len(setup)))
    channels = CHANNELS if is_large else max(1, int(min(most, 4096) ** chance.random()))
    shape, some = (times, pairs, channels, len(setup)), np.random.default_rng(chance.getrandbits(64))
    numbers, about = varied(chance, (*shape, 2), "f4")
    seen.about = about
    flags = some.random(shape) < chance.choice((0, 0, 0.01, 0.5))
    if chance.random() < 0.5:  # interference takes whole channels, and an antenna is away for some time
        flags[:, :, chance.randrange(channels) :: chance.randint(1, 20)] = True
        flags[: chance.randint(0, times), seen.first == chance.randrange(len(seen.names))] = True
    return SimpleNamespace(
        vis=np.ascontiguousarray(numbers).view("c8")[..., 0],
        flags=flags,
        weights=some.random((*shape[:2], shape[3]), "f4"),
        spectrum=some.integers(0, 9, shape).astype("f4"),
        uvw=some.normal(0, 1000, (times, pairs, 3)),
        times=START + chance.randrange(10**6) + np.cumsum(some.uniform(0.1, 10, times)),
        fields=np.sort(some.integers(0, seen.fields, times)),
        frequencies=1e9
        + chance.randrange(10**9)
        + chance.choice((-1, 1)) * chance.uniform(1, 1e6) * np.arange(channels),
        setup=setup,
    )


# Version 2: tables of casacore. Its storage managers put the same column into a file in five ways, and most programs
# leave the choice to CASA, or have habits of their own.


def _version_2(folder, seen, chance):
    path, endian = folder / "varied.ms", chance.choice(("little", "little", "big"))
    names = chance.choice((("DATA",), ("DATA",), ("DATA", "CORRECTED_DATA", "MODEL_DATA"), ("CORRECTED_DATA",)))
    is_same = len({part.vis.shape[2:] for part in seen.parts}) == 1
    has_spectrum = chance.choice(("no", "yes", "empty"))
    is_small = sum(part.vis.shape[0] * part.vis.shape[1] for part in seen.parts) < 5000  # or it takes too long
    described, managers, how = tables.required_ms_desc(), {}, []

    def column(name, value, cell, is_fixed):
        """`cell` is the shape in one row, in the order of NumPy."""
        kinds = ["TiledShapeStMan", "TiledShapeStMan", "StandardStMan", "IncrementalStMan"]
        kinds += ["TiledColumnStMan"] * is_fixed + ["TiledCellStMan"] * (is_small and is_same)
        kind = chance.choice(kinds)
        spec = {}
        if kind.startswith("Tiled"):
            tile = [chance.randint(1, 2 * size) for size in reversed(cell)]
            tile += [chance.choice((1, 7, 64, 1024))] * (kind != "TiledCellStMan")
            while math.prod(tile) * 8 < 256:  # smaller ones only make the files slow to write
                tile[-1] *= 2
            spec = {"DEFAULTTILESHAPE": np.array(tile, "i4")}
        elif chance.random() < 0.5:
            spec = {"BUCKETSIZE": chance.choice((2048, 32_768, 300_000))}
        options = {}
        if is_fixed:
            is_beside = math.prod(cell) * 8 < 1000 and not kind.startswith("Tiled")  # the other numbers of the row
            options = {"shape": list(cell), "options": 5 if is_beside else 4}
        one = tables.makearrcoldesc(name, value, ndim=len(cell), datamanagergroup=f"{name} manager", **options)
        one["desc"] |= {"dataManagerType": kind} | {
            key: said for key, said in described.get(name, {}).items() if key in ("keywords", "comment")
        }
        described.update(tables.maketabdesc(one))
        managers[f"*{len(managers) + 1}"] = {"TYPE": kind, "NAME": f"{name} manager", "SPEC": spec, "COLUMNS": [name]}
        how.append(f"{name} {'fixed ' * is_fixed}{kind} {list(map(int, spec.get('DEFAULTTILESHAPE', []))) or spec}")

    cell = seen.parts[0].vis.shape[2:]
    is_fixed = is_same and chance.random() < 0.6
    for name in names:
        column(name, 0j, cell, is_fixed)
        described[name]["valueType"] = "complex"
    column("FLAG", True, cell, is_fixed)
    column("WEIGHT", 0.0, cell[1:], is_fixed)
    column("UVW", 0.0, (3,), True)
    described["WEIGHT"]["valueType"] = "float"
    if has_spectrum != "no":
        column("WEIGHT_SPECTRUM", 0.0, cell, is_fixed and has_spectrum == "yes")
        described["WEIGHT_SPECTRUM"]["valueType"] = "float"
    scalars = [name for name, one in described.items() if "ndim" not in one and not name.startswith("_")]
    slow = [name for name in scalars if chance.random() < 0.5]
    for i, (kind, some) in enumerate(
        (("IncrementalStMan", slow), ("StandardStMan", [n for n in scalars if n not in slow]))
    ):
        for name in some:
            described[name] |= {"dataManagerType": kind, "dataManagerGroup": f"scalars {i}"}
        spec = {"BUCKETSIZE": chance.choice((512, 4096, 65_536))} if chance.random() < 0.5 else {}
        if some:
            managers[f"*{len(managers) + 1}"] = {"TYPE": kind, "NAME": f"scalars {i}", "SPEC": spec, "COLUMNS": some}

    rows, steps = _rows(seen, chance), chance.choice((1, 1, 2, 5))
    main = tables.table(str(path), described, nrow=0, dminfo=managers, endian=endian, ack=False)
    main.putkeyword("MS_VERSION", 2.0)
    for name in SUBTABLES:
        tables.table(f"{path}/{name}", tables.required_ms_desc(name), nrow=0, endian=endian, ack=False).close()
        main.putkeyword(name, f"Table: {path}/{name}")
    _beside(path, seen, chance)
    is_row_flagged = chance.choice((0, 0, 0.05))
    for some in np.array_split(rows, steps):
        start = main.nrows()
        main.addrows(len(some))
        breaks = np.flatnonzero(np.diff(some[:, 0])) + 1  # one call for neighbouring rows of the same shape
        for few in np.split(some, breaks) if len(some) else ():
            part, at = seen.parts[few[0, 0]], (few[:, 1], few[:, 2])
            where = {"startrow": start, "nrow": len(few)}
            arrays = {name: part.vis[at] if name != "MODEL_DATA" else part.vis[at] * 2 for name in names}
            arrays |= {"FLAG": part.flags[at], "WEIGHT": part.weights[at], "UVW": part.uvw[at]}
            arrays |= {"WEIGHT_SPECTRUM": part.spectrum[at]} if has_spectrum == "yes" else {}
            for name, array in arrays.items():
                if described[name]["dataManagerType"] != "TiledCellStMan":
                    main.putcol(name, array, **where)
                    continue
                for row, one in enumerate(array, start):  # casacore refuses many rows of these at once
                    main.putcell(name, row, one)
            main.putcol("FLAG_ROW", np.array([chance.random() < is_row_flagged for _ in few]), **where)
            for name in ("TIME", "TIME_CENTROID"):
                main.putcol(name, part.times[at[0]], **where)
            main.putcol("FIELD_ID", part.fields[at[0]].astype("i4"), **where)
            main.putcol("ANTENNA1", seen.first[at[1]].astype("i4"), **where)
            main.putcol("ANTENNA2", seen.second[at[1]].astype("i4"), **where)
            main.putcol("DATA_DESC_ID", np.full(len(few), seen.described[few[0, 0]], "i4"), **where)
            start += len(few)
    main.close()
    return path, f"{endian} endian, WEIGHT_SPECTRUM {has_spectrum}, {steps} steps, {rows.how}, {'; '.join(how)}"


class _Rows(np.ndarray):
    how = ""


def _rows(seen, chance):
    """[(part, time, pair), ...] in the order of the file."""
    count = [part.vis.shape[:2] for part in seen.parts]
    found = np.concatenate([[(i, *at) for at in np.ndindex(*shape)] for i, shape in enumerate(count)])
    how = chance.choice(("one part after the other", "by time", "by blocks of pairs", "missing rows"))
    if how == "by time":
        found = found[np.lexsort((found[:, 2], found[:, 0], found[:, 1]))]
    elif how == "by blocks of pairs":
        found = found[np.lexsort((found[:, 1], found[:, 0], found[:, 2] // 50))]
    elif how == "missing rows" and len(found) < MANY:
        found = np.delete(found, chance.sample(range(1, len(found)), len(found) // 10), axis=0)
    rows = found.view(_Rows)
    rows.how = how
    return rows


def _beside(path, seen, chance):
    """The tables that say what the numbers in the main one mean. Not all that they describe is used."""

    def fill(name, rows, **columns):
        with tables.table(f"{path}/{name}", readonly=False, ack=False) as table:
            table.addrows(rows)
            for column, values in columns.items():
                for row, value in enumerate(values):
                    if value is not None:
                        table.putcell(column, row, value)

    n = len(seen.names)
    fill("ANTENNA", n, NAME=seen.names, STATION=[f"S{i}" for i in range(n)], POSITION=np.random.rand(n, 3) * 6e6)
    unused = chance.randint(0, 2)  # descriptions before the first one that has rows
    seen.described = [i + unused for i in range(len(seen.parts))]
    parts = [seen.parts[0]] * unused + seen.parts
    width = [np.abs(np.gradient(p.frequencies)) if len(p.frequencies) > 1 else np.array([1e6]) for p in parts]
    order = chance.sample(range(len(parts)), len(parts))  # windows and setups have numbers of their own
    place = [order.index(i) for i in range(len(parts))]
    fill("DATA_DESCRIPTION", len(parts), SPECTRAL_WINDOW_ID=place, POLARIZATION_ID=place, FLAG_ROW=[False] * len(parts))
    fill(
        "SPECTRAL_WINDOW",
        len(parts),
        NUM_CHAN=[len(parts[i].frequencies) for i in order],
        CHAN_FREQ=[parts[i].frequencies for i in order],
        **{name: [width[i] for i in order] for name in ("CHAN_WIDTH", "EFFECTIVE_BW", "RESOLUTION")},
        REF_FREQUENCY=[parts[i].frequencies[0] for i in order],
        TOTAL_BANDWIDTH=[float(width[i].sum()) for i in order],
        NAME=[f"window {i}" for i in order],
    )
    setups = [parts[i].setup for i in order]
    products = [np.array([((c - 1) % 4 // 2, (c - 1) % 4 % 2) for c in setup], "i4") for setup in setups]
    fill(
        "POLARIZATION",
        len(parts),
        NUM_CORR=[len(setup) for setup in setups],
        CORR_TYPE=[np.array(setup, "i4") for setup in setups],
        CORR_PRODUCT=products,
    )
    directions = [np.random.default_rng(i).uniform(-1.5, 1.5, (1, 2)) for i in range(seen.fields)]
    said = dict.fromkeys(("PHASE_DIR", "DELAY_DIR", "REFERENCE_DIR"), directions)
    fill("FIELD", seen.fields, NAME=[f"field {i}" for i in range(seen.fields)], NUM_POLY=[0] * seen.fields, **said)


# Version 4: groups of Zarr, format 2 or 3, with any chunks, shards, codecs and orders of bytes and axes.


def _version_4(folder, seen, chance):
    path, form = folder / "varied.ps.zarr", chance.choice((2, 3, 3))
    root = zarr.open_group(path, mode="w", zarr_format=form)
    root.attrs["type"] = "processing_set"
    texts, how = chance.choice(("fixed", "variable")), []
    numbers = sorted(chance.sample(range(12), len(seen.parts)))  # their order is not that of the letters
    for number, part in zip(numbers, seen.parts, strict=True):
        _member(root.create_group(f"varied_{number}"), seen, part, chance, texts, how)
    if together := chance.random() < 0.5:
        zarr.consolidate_metadata(path, zarr_format=form)
    return path, f"Zarr {form}, {texts} texts{', consolidated' * together}, {'; '.join(how)}"


def _member(group, seen, part, chance, texts, how):
    fields, times = [f"field {i}" for i in range(seen.fields)], len(part.times)
    base = {"flag": "FLAG", "weight": "WEIGHT", "uvw": "UVW", "field_and_source": "field_and_source_base_xds"}
    base |= {"description": "random", "date": "2026-12-27T00:00:00+00:00"}
    kinds = {"base": {"correlated_data": "VISIBILITY"}}
    if chance.random() < 0.3:
        kinds["corrected"] = {"correlated_data": "VISIBILITY_CORRECTED"}
        if chance.random() < 0.5:
            kinds["corrected"]["weight"] = "WEIGHT_CORRECTED"
    group.attrs.update(
        schema_version="4.0.2",
        type="visibility",
        creator={"software_name": "io-harness", "version": "0"},
        creation_date="2026-12-27T00:00:00+00:00",
        data_groups={kind: base | said for kind, said in kinds.items()},
        observation_info={"observer": ["nobody"], "release_date": "2026-12-27T00:00:00", "project_UID": ""},
        processor_info={"type": "", "sub_type": ""},
    )
    here = "baseline_antenna1_name baseline_antenna2_name field_name scan_name"
    axes = "time", "baseline_id", "frequency", "polarization"
    is_away = np.random.default_rng(chance.getrandbits(32)).random((times, len(seen.first))) < chance.choice(
        (0, 0, 0.1)
    )

    def large(name, values, axes=axes, empty=None, **attributes):
        how.append(f"{name}: {_array(group, name, values, axes, chance, empty, attributes | {'coordinates': here})}")

    def absent(values):  # as xradio does for pairs that have no row at a time
        found = values.copy()
        found[is_away] = True if found.dtype == bool else np.nan
        return found

    for said in kinds.values():
        name = said["correlated_data"]
        values = part.vis if name == "VISIBILITY" else part.vis * 2
        large(name, absent(values), type="quantity", units="Jy")
    large("FLAG", absent(part.flags), empty=False)
    has_axis = chance.random() < 0.8
    for name in {"WEIGHT"} | {said["weight"] for said in kinds.values() if "weight" in said}:
        weights = part.spectrum if name == "WEIGHT" else part.spectrum + 1
        large(name, absent(weights if has_axis else weights[..., 0]), axes[: 4 if has_axis else 3], np.nan)
    large("UVW", absent(part.uvw), (*axes[:2], "uvw_label"), np.nan, type="uvw", units="m", frame="fk5")
    lasted = {"type": "quantity", "units": "s"}
    large("EFFECTIVE_INTEGRATION_TIME", absent(np.full(is_away.shape, 2.0)), axes[:2], np.nan, **lasted)

    def small(to, name, values, axes, **attributes):
        values = np.asarray(values)
        if values.dtype.kind == "U" and texts == "variable":
            made = to.create_array(name, shape=values.shape, dtype=str, **_named(to, axes))
            made[...] = values.astype(object)
        else:
            made = to.create_array(name, shape=values.shape, dtype=values.dtype, **_named(to, axes))
            made[...] = values
        made.attrs.update(attributes, **_dimensions(to, axes))

    seconds = {"units": "s", "type": "quantity"}
    when = {"type": "time", "units": "s", "scale": "utc", "format": "unix"}
    lasts = {"integration_time": {"data": 2.0, "dims": [], "attrs": seconds}}
    small(group, "time", part.times - UNIX, ("time",), **when, **lasts)
    small(group, "baseline_id", np.arange(len(seen.first)), ("baseline_id",))
    for i, which in ((1, seen.first), (2, seen.second)):
        small(group, f"baseline_antenna{i}_name", [seen.names[j] for j in which], ("baseline_id",))
    unit = {"type": "spectral_coord", "units": "Hz", "observer": "TOPO"}
    width = float(np.diff(part.frequencies[:2])[0]) if len(part.frequencies) > 1 else 1e6
    more = {"reference_frequency": {"attrs": unit, "data": float(part.frequencies[0]), "dims": []}}
    more["channel_width"] = {"attrs": {"type": "quantity", "units": "Hz"}, "data": abs(width), "dims": []}
    more |= {"spectral_window_name": "window", "spectral_window_intents": ["UNSPECIFIED"]}
    small(group, "frequency", part.frequencies, ("frequency",), **unit, **more)
    small(group, "polarization", [POLARIZATIONS[code] for code in part.setup], ("polarization",))
    small(group, "uvw_label", ["u", "v", "w"], ("uvw_label",))
    small(group, "field_name", [fields[i] for i in part.fields], ("time",))
    small(group, "scan_name", ["1"] * times, ("time",), scan_intents=["None"])
    antennas = group.create_group("antenna_xds")
    antennas.attrs.update(type="antenna", relocatable_antennas=False, overall_telescope_name="none")
    small(antennas, "antenna_name", seen.names, ("antenna_name",))
    small(antennas, "cartesian_pos_label", ["x", "y", "z"], ("cartesian_pos_label",))
    where = {"type": "location", "units": "m", "frame": "ITRS", "coordinate_system": "geocentric"}
    places = np.random.default_rng(0).uniform(-6e6, 6e6, (len(seen.names), 3))
    small(antennas, "ANTENNA_POSITION", places, ("antenna_name", "cartesian_pos_label"), **where)
    field = group.create_group("field_and_source_base_xds")
    field.attrs["type"] = "field_and_source"
    small(field, "field_name", fields, ("field_name",))
    small(field, "sky_dir_label", ["ra", "dec"], ("sky_dir_label",))
    centres = np.random.default_rng(1).uniform(-1.5, 1.5, (seen.fields, 2))
    frame = {"type": "sky_coord", "units": "rad", "frame": "fk5"}
    small(field, "FIELD_PHASE_CENTER_DIRECTION", centres, ("field_name", "sky_dir_label"), **frame)


def _named(group, axes):
    return {"dimension_names": axes} if group.metadata.zarr_format == 3 else {}


def _dimensions(group, axes):
    return {} if group.metadata.zarr_format == 3 else {"_ARRAY_DIMENSIONS": list(axes)}


def _array(group, name, values, axes, chance, empty, attributes):
    """Write it, and say how. A chunk full of `empty`, or of zeros, is not in the store. Some go past the end of the
    array, and far past it when the store has none of them.
    """
    form, shape = group.metadata.zarr_format, values.shape
    pieces = [max(1, round(size / 2 ** chance.uniform(0, 3))) for size in shape]
    while math.prod(-(-a // b) for a, b in zip(shape, pieces, strict=True)) > 300:
        pieces = [min(2 * b, a) for a, b in zip(shape, pieces, strict=True)]
    order, level = chance.choice("<<<>"), chance.randint(1, 9)
    missing = (
        None if form == 2 and not empty else values.dtype.type(empty or 0)
    )  # xarray would hide all zeros in format 2
    is_empty = missing is not None and bool((values == missing).all())
    if chance.random() < (0.7 if is_empty else 0.2):
        axis = chance.randrange(len(pieces))
        pieces[axis] = 2**40 if is_empty else chance.randint(shape[axis], 3 * shape[axis])
    more = {"chunks": tuple(pieces), "fill_value": missing, "attributes": attributes | _dimensions(group, axes)}
    if form == 2:
        from numcodecs import LZ4, Blosc, GZip, Shuffle, Zlib, Zstd

        packers = [None, Blosc("lz4", level, chance.randrange(3)), Blosc("zstd", level, chance.randrange(3))]
        packers += [Zlib(level), GZip(level), Zstd(level), LZ4()]
        packer = chance.choice(packers)
        size = values.dtype.itemsize
        filters = [Shuffle(size)] if packer and size > 1 and chance.random() < 0.2 else None
        more |= {"compressors": packer, "order": chance.choice("CCF"), "filters": filters}
        dtype = values.dtype.newbyteorder(order)
        said = f"{packer}, order {more['order']}{', shuffle' * bool(filters)}, {dtype.str}"
    else:
        blosc = {"clevel": level, "shuffle": chance.choice(("noshuffle", "shuffle", "bitshuffle"))}
        packers = [(), codecs.BloscCodec(cname=chance.choice(("lz4", "lz4hc", "zstd", "zlib", "blosclz")), **blosc)]
        packers += [codecs.ZstdCodec(level=level, checksum=chance.random() < 0.5), codecs.GzipCodec(level=level)]
        packer = chance.choice(packers)
        checked = [codecs.Crc32cCodec()] if chance.random() < 0.2 else []
        packed = [*([packer] if packer else []), *checked]
        turned = chance.sample(range(len(shape)), len(shape)) if chance.random() < 0.2 else None
        byte_order = {"endian": "big" if order == ">" and values.dtype != bool else "little"}
        more |= {
            "compressors": packed or None,
            "serializer": codecs.BytesCodec(**byte_order),
            "filters": [codecs.TransposeCodec(order=turned)] if turned else None,
        }
        if chance.random() < 0.3:
            more["shards"] = tuple(
                b * chance.randint(1, max(1, -(-a // b))) for a, b in zip(shape, pieces, strict=True)
            )
        dtype = values.dtype
        said = f"{packed}, {byte_order['endian']}, turned {turned}, shards {more.get('shards')}"
    made = group.create_array(name, shape=shape, dtype=dtype, **_named(group, axes), **more)
    if not is_empty:
        made[...] = values
    return f"chunks {'x'.join(map(str, pieces))}, {said}"
