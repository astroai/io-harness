"""What every reader has in common, whatever its format. A reader is a thin layer over one library.

The contract of a family, for example `io_harness.fits.contract`, says which methods there are and what they return. A
reader implements those that its library can do in one or a few calls, in the way that the manual of the library
recommends for speed. It must not repair wrong answers.
"""

import hashlib
import importlib.metadata
import importlib.util
import itertools
import json
import sys
from pathlib import Path

from io_harness import family as families


def _commit(name):
    """The commit from which a library was installed, if pip or uv took it from a repository. While somebody works on a
    library, many states of it have the same version.
    """
    source = importlib.metadata.distribution(name).read_text("direct_url.json")
    return json.loads(source or "{}").get("vcs_info", {}).get("commit_id", "")[:8]


def _build(name):
    """The first letters of a hash of the code of a package, or None if there is no such package."""
    if not (spec := importlib.util.find_spec(name)) or not spec.submodule_search_locations:
        return None
    code = hashlib.sha256()
    folder = Path(spec.submodule_search_locations[0])
    for file in sorted(folder.rglob("*")):
        if file.suffix in (".py", ".so", ".pyd", ".dylib"):
            code.update(str(file.relative_to(folder)).encode() + hashlib.sha256(file.read_bytes()).digest())
    return code.hexdigest()[:8]


class Reader:
    libraries: tuple = ()  # the packages whose versions belong into the report
    builds: tuple = ()  # packages of which many builds have the same version, so the report names a hash of their code

    def versions(self):
        found = {"python": sys.version.split()[0]}
        for name in self.libraries:
            try:
                found[name] = importlib.metadata.version(name)
                if commit := _commit(name):
                    found[name] += f" at {commit}"
            except importlib.metadata.PackageNotFoundError:
                found[name] = "unknown"
        for name in self.builds:
            if build := _build(name):
                found[name] = f"{found.get(name, '')} (build {build})".strip()
        return found

    def threads(self, n):
        """Use at most `n` threads from now on. The harness also sets OMP_NUM_THREADS and its relatives."""

    def take(self, array):
        """An array of NumPy, which the harness gives as an argument, as the kind of array that the library is for. This
        happens before the clock starts.
        """
        return array

    def take_rows(self, rows):
        """The same for the `Rows` of question.py."""
        ends = [0, *rows.lengths.cumsum().tolist()]
        if rows.arrow:
            import pyarrow as pa

            return pa.ListArray.from_arrays(pa.array(ends, pa.int32()), pa.array(rows.values))
        return [self.take(rows.values[first:end]) for first, end in itertools.pairwise(ends)]

    def finish(self, ask, answer):
        """What the library returned, in the words of the contract. This happens after the clock has stopped, so only
        for what a user would not do, such as leaving out comments. Decoding, copying and converting belong into the
        method.
        """
        return answer

    def forget(self):
        """Close files and empty caches that the library keeps between calls, so that a disk can be cold."""


def load(family, name):
    """The reader in `readers/NAME.py` of a family, or in any other Python file if `name` is its path."""
    if name.endswith(".py"):
        families.module(family, "contract")  # so that the file can import from a family that is not in this package
        spec = importlib.util.spec_from_file_location(f"reader_{Path(name).stem}", name)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        module = families.module(family, f"readers.{name}")
    return module.Reader()


def offers(reader, family):
    """The names of the questions that a reader answers: the methods that it has of its own."""
    contract = families.module(family, "contract").Reader
    asked = [name for name in vars(contract) if not name.startswith("_")]
    return [name for name in asked if getattr(type(reader), name, None) is not vars(contract)[name]]
