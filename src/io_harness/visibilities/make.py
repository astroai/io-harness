"""Observations that are made from those of the archives."""

from pathlib import Path

LARGE = ("VISIBILITY", "SPECTRUM", "FLAG", "WEIGHT", "UVW")  # arrays of the standard that have most of the bytes


def version_4(path, source):
    """The Measurement Set of version 2 as a processing set, with as few parts as there can be. xradio writes Zarr 3."""
    from xradio.measurement_set import convert_msv2_to_processing_set

    convert_msv2_to_processing_set(source, path, partition_scheme=[])
    Path(f"{path}.ps.zarr").replace(path)  # it insists on this ending


def shards(path, source):
    """A processing set with many chunks in one file, as stores in a cloud have them."""

    def encode(array):
        chunks = tuple(-(-length // 6) for length in array.shape)
        return {"chunks": chunks, "shards": tuple(3 * chunk for chunk in chunks)}

    _again(path, source, encode)


def unusual(path, source):
    """The same with what the standard also allows: another order of the axes in memory, of the bytes, and checksums."""
    from zarr import codecs

    def encode(array):
        order = tuple(reversed(range(array.ndim)))
        return {
            "chunks": array.chunks,
            "filters": [codecs.TransposeCodec(order=order)],
            "serializer": codecs.BytesCodec(endian="big"),
            "compressors": [codecs.GzipCodec(), codecs.Crc32cCodec()],
        }

    _again(path, source, encode)


def _again(path, source, encode):
    """All arrays of a store in a new one. `encode` says how for the large ones."""
    import zarr

    old, new = zarr.open_group(source, mode="r"), zarr.create_group(path)
    new.attrs.update(old.attrs)
    for name, one in sorted(old.members(max_depth=None)):
        if isinstance(one, zarr.Group):
            new.require_group(name).attrs.update(one.attrs)
            continue
        how = {"chunks": one.chunks, "compressors": one.compressors, "filters": one.filters}
        how |= {"serializer": one.serializer} if name.split("/")[-1] not in LARGE else encode(one)
        about = {"attributes": dict(one.attrs), "dimension_names": one.metadata.dimension_names}
        made = new.create_array(name, shape=one.shape, dtype=one.dtype, fill_value=one.fill_value, **about, **how)
        made[...] = one[...]
    zarr.consolidate_metadata(path)
