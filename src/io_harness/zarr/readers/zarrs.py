"""zarr-python with zarrs, which finds and unpacks the chunks in Rust."""

import zarr

from io_harness.zarr.readers.zarr import Reader as Zarr


class Reader(Zarr):
    libraries = ("zarrs", "zarr", "numpy")

    def threads(self, n):
        zarr.config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline", "threading.max_workers": n})
        zarr.config.set({"codec_pipeline.chunk_concurrent_maximum": n})
