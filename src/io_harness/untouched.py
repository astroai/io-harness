"""Which public functions of a library no question calls, and so nobody checks here.

    io-harness untouched FAMILY READER PACKAGE

All questions are asked once. Meanwhile the process of the reader writes down what the reader itself calls, by itself
or with an object of the library. What only other functions of the library call counts as untouched.
"""

import contextlib
import os
import sys
import tempfile
from pathlib import Path

from io_harness import names
from io_harness.process import Died, Process

PLACE = "IO_HARNESS_USED"  # the environment variable with the folder for the notes
CALLABLE = ("function", "method", "class")


def watch(reader):
    """From now on, note in that folder what the methods of a reader call."""
    if not (folder := os.environ.get(PLACE)):
        return
    monitoring, seen = sys.monitoring, set()
    notes = Path(folder) / str(os.getpid())

    def note(_code, _place, called, _first):
        with contextlib.suppress(Exception):  # whatever an object does when it is asked for its name
            if (origin := names.origin(called)) not in seen:
                seen.add(origin)
                with open(notes, "a") as file:  # at once, because a signal ends the process
                    file.write(origin + "\n")

    monitoring.use_tool_id(monitoring.COVERAGE_ID, "io-harness")
    monitoring.register_callback(monitoring.COVERAGE_ID, monitoring.events.CALL, note)
    for module in {base.__module__ for base in type(reader).__mro__ if base is not object}:
        for code in _codes(sys.modules[module]):
            monitoring.set_local_events(monitoring.COVERAGE_ID, code, monitoring.events.CALL)


def _codes(module):
    """All code in the functions and classes of a module."""
    left = [thing for thing in vars(module).values() if getattr(thing, "__module__", None) == module.__name__]
    while left:
        thing = left.pop()
        if isinstance(thing, type):
            left += vars(thing).values()
        elif hasattr(thing, "co_consts"):
            yield thing
            left += [one for one in thing.co_consts if hasattr(one, "co_consts")]
        elif hasattr(thing, "__code__"):
            left.append(thing.__code__)


def find(family, competitor, package, questions):
    """(all public names that one can call, those of them that no question calls)

    What has several names counts once. Methods for operators such as [] do not count, because Python does not tell when
    they are called.
    """
    known = {}
    for name, about in names.ask(competitor.python, package).items():
        if about["kind"] in CALLABLE and not name.endswith("__"):
            known.setdefault(about["origin"], name)
    with tempfile.TemporaryDirectory(prefix="io-harness-") as place:
        folder, notes = Path(place), Path(place) / "notes"
        notes.mkdir()
        os.environ[PLACE] = str(notes)
        try:
            with Process(family, competitor, folder) as process:
                for question in questions:
                    with contextlib.suppress(Died):
                        process.ask("answer", question=question.name, seed=0, path=str(folder / "answer.npz"))
        finally:
            del os.environ[PLACE]
        used = {line for file in notes.iterdir() for line in file.read_text().splitlines()}
    return list(known.values()), [name for origin, name in known.items() if origin not in used]
