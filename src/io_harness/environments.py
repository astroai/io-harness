"""An environment for every reader, so that two versions of a library, or two that do not get along, can compete.

`readers.toml` in the folder of a family lists the readers that anybody can install:

    [torchfits-141]
    reader = "torchfits"                       # readers/torchfits.py of the family
    requires = ["torchfits==1.4.1", "torch"]   # what uv installs into a new environment

[make] has only `requires`, for the functions in make.py of the family. Without it they run where the harness does.

On the command line a reader is NAME, one of that list, or NAME=READER@PYTHON: a name for the report, a reader (a name
or the path of a Python file), and the interpreter of an environment that exists. NumPy has to be installed there.
"""

import fcntl
import hashlib
import os
import shutil
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

from io_harness import data
from io_harness import family as families

PYTHON = "3.13"
INDEXES = ["--extra-index-url", "https://download.pytorch.org/whl/cpu", "--index-strategy", "unsafe-best-match"]


@dataclass(frozen=True)
class Competitor:
    name: str
    reader: str  # as reader.load takes it
    python: str


def find(family, text):
    """The competitor that a word on the command line means. Installs it if it has to."""
    if "=" in text:
        name, _, rest = text.partition("=")
        reader, at, python = rest.rpartition("@")
        if not at or not Path(python).expanduser().is_file():
            raise ValueError(f"{text}: expected NAME=READER@PYTHON, with a Python interpreter that exists")
        if reader.endswith(".py"):
            reader = str(Path(reader).expanduser().resolve(strict=True))
        # Not resolve(): the interpreter of an environment is a link, and what it points to knows no packages.
        return Competitor(name, reader, str(Path(python).expanduser().absolute()))
    known = tomllib.loads((families.folder(family) / "readers.toml").read_text())
    known.pop("make", None)
    if text not in known:
        raise ValueError(f"no reader {text} for {family}. There are: {', '.join(known)}")
    return Competitor(text, known[text]["reader"], _install(text, known[text]["requires"]))


def for_making(family):
    """The interpreter for the functions in make.py of a family."""
    known = tomllib.loads((families.folder(family) / "readers.toml").read_text())
    return _install("make", known["make"]["requires"]) if "make" in known else sys.executable


def _install(name, requires):
    if not (uv := shutil.which("uv")):
        raise ValueError("uv is needed to install readers")
    requires = ["numpy", *requires]
    version = hashlib.sha256(repr((PYTHON, requires)).encode()).hexdigest()[:8]
    folder = data.folder() / "environments" / f"{name}-{version}"
    python = folder / "bin/python"
    folder.parent.mkdir(parents=True, exist_ok=True)
    with open(folder.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # another run may be installing the same
        if not (folder / "complete").exists():
            subprocess.run([uv, "venv", "--quiet", "--clear", "--python", PYTHON, folder], check=True)
            subprocess.run([uv, "pip", "install", "--quiet", "--python", python, *INDEXES, *requires], check=True)
            (folder / "complete").touch()
    return str(python)


def variables(threads=1):
    """The environment variables of a worker."""
    limits = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    source = str(Path(__file__).parents[1])
    return os.environ | dict.fromkeys(limits, str(threads)) | {"PYTHONPATH": source, "PYTHONNOUSERSITE": "1"}
