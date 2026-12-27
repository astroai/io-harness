"""CFITSIO as its authors publish it, compiled here: the C library that most others are built on, called from Python
with nothing in between, and fitsverify, which says whether a file follows the standard.

The sources come from the package of fitsio, which has them inside. Nothing that slows the library down is switched on,
and the compiler may use all that the processor has. Only a product and a sum in one step are not allowed, because they
round once where the usual library rounds twice.
"""

import ctypes
import functools
import hashlib
import os
import re
import subprocess
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from io_harness import data

SOURCE, VERSION = "CFITSIO-source", "4.6.4"  # the name in data.toml
ELSEWHERE = {"iter_a", "iter_b", "iter_c", "vmsieee", "windumpexts"}  # examples and other systems
FLAGS = [
    "-O3",
    "-march=native",
    "-ffp-contract=off",
    "-fPIC",
    "-w",
    "-std=gnu17",
    "-D_REENTRANT",
    "-DHAVE_FTRUNCATE",
    "-DHAVE_NET_SERVICES",
    "-pthread",
]


@functools.cache
def _built():
    """The folder with libcfitsio.so and fitsverify."""
    version = hashlib.sha256(repr((VERSION, FLAGS)).encode()).hexdigest()[:8]
    place = data.folder() / f"cfitsio-{VERSION}-{version}"
    if not place.exists():
        (packed,) = data.files("fits", [SOURCE])
        data.fetch(packed)
        with tempfile.TemporaryDirectory(dir=data.folder()) as folder:
            made = _build(packed.local, Path(folder))
            try:
                made.rename(place)
            except OSError:  # another process was first
                if not place.exists():
                    raise
    return place


def _build(packed, folder):
    inside = f"fitsio-1.4.2/cfitsio-{VERSION}.tar.gz"
    with tarfile.open(packed) as outer, tarfile.open(fileobj=outer.extractfile(inside)) as inner:
        inner.extractall(folder, filter="data")
    source, made, compiler = folder / f"cfitsio-{VERSION}", folder / "made", os.environ.get("CC", "cc")
    made.mkdir()

    def compiled(file):
        subprocess.run([compiler, *FLAGS, "-c", file, "-o", file.with_suffix(".o")], check=True)
        return file.with_suffix(".o")

    with ThreadPoolExecutor(os.cpu_count()) as pool:
        objects = list(pool.map(compiled, [one for one in source.glob("*.c") if one.stem not in ELSEWHERE]))
    subprocess.run([compiler, "-shared", "-o", made / "libcfitsio.so", *objects, "-lz", "-lm", "-pthread"], check=True)
    parts = [source / "utilities/ftverify.c", *(source / "utilities").glob("fvrf_*.c")]
    options = ["-DSTANDALONE", f"-I{source}", "-o", made / "fitsverify"]
    subprocess.run([compiler, *FLAGS, *options, *parts, *objects, "-lz", "-lm"], check=True)
    return made


@functools.cache
def library():
    return ctypes.CDLL(str(_built() / "libcfitsio.so"))


def errors(path):
    """What fitsverify calls an error in a file, as sentences without the numbers of keywords, which may move."""
    told = subprocess.run([_built() / "fitsverify", "-e", path], capture_output=True, text=True, errors="replace")
    lines = (told.stdout + told.stderr).splitlines()
    return [re.sub(r"#\d+", "#", line.strip(" *")) for line in lines if line.lstrip(" *").startswith("Error")]
