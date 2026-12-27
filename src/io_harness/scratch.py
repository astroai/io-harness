"""Folders for the files of one run."""

import contextlib
import fcntl
import shutil
import tempfile
from pathlib import Path

NAME = "io-harness-"
HELD = ".held"  # a file in the folder that the run keeps locked, so that others see that it still goes on


@contextlib.contextmanager
def scratch(parent=None):
    """A new folder in `parent`, or in the usual place for temporary files, that goes with the run.

    A run that is killed cannot clean up, and what it leaves can be gigabytes. So the next one does it.
    """
    parent = Path(parent or tempfile.gettempdir())
    for left in parent.glob(f"{NAME}*/{HELD}"):
        with contextlib.suppress(OSError), open(left, "r+") as file:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            shutil.rmtree(left.parent)
    folder = Path(tempfile.mkdtemp(prefix=NAME, dir=parent))
    with open(folder / "new", "w") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        Path(file.name).rename(folder / HELD)  # only now, as others remove a folder whose file is not locked
        try:
            yield folder
        finally:
            shutil.rmtree(folder)
