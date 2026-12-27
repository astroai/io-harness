"""Observations that are made from those of the archives."""

from pathlib import Path


def version_4(path, source):
    """The Measurement Set of version 2 as a processing set, with as few parts as there can be. xradio writes Zarr 3."""
    from xradio.measurement_set import convert_msv2_to_processing_set

    convert_msv2_to_processing_set(source, path, partition_scheme=[])
    Path(f"{path}.ps.zarr").replace(path)  # it insists on this ending
