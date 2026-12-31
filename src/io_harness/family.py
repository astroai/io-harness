"""A family is a kind of files, with the questions about them: a folder with

    __init__.py    TRUTH, the name of the reader whose answers count
    contract.py    Reader, whose methods say what can be asked, and what the answers have to be
    questions.py   questions(), which yields a question.Question for each of them
    data.toml      the real files that the questions need, see data.py
    readers.toml   the readers that anybody can install, see environments.py
    readers/       a file with a class Reader for each library
    more.toml      many more real files, about which nobody wrote questions, see sweep.py. May be missing
    plan.py        questions(path, chance), what can be asked about any file, see sweep.py. May be missing
    varied.py      write(folder, chance), which writes a file that no archive has, see vary.py. May be missing
    damage.py      places(content), where damage hurts, see damage.py. May be missing

On the command line a family is the name of a folder in this package, or the path of a folder anywhere else.
"""

import importlib
import sys
from pathlib import Path


def folder(family):
    here = Path(__file__).parent
    return Path(family).expanduser().resolve() if "/" in family else here / family


def module(family, name=""):
    """The package of a family, or a module in it."""
    package = f"io_harness.{family}"
    if "/" in family:
        place = folder(family)
        package = place.name
        if str(place.parent) not in sys.path:
            sys.path.append(str(place.parent))  # at the end, so that nothing there hides a library
    return importlib.import_module(f"{package}.{name}" if name else package)


def exists(family):
    return (folder(family) / "questions.py").is_file()


def names():
    """The families in this package."""
    return sorted(path.parent.name for path in Path(__file__).parent.glob("*/questions.py"))
