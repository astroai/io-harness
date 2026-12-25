"""The command `io-harness`.

    io-harness data fetch FAMILY                          download the files that the questions need
    io-harness parity FAMILY READER ...                   compare answers with those of the truth reader
    io-harness speed FAMILY NEW OLD [READER ...]          race NEW against OLD, and against others
    io-harness show FILE ...                              the tables of runs that were saved. Parts of a run are joined

A FAMILY is fits, hdf5 or visibilities. A READER is a name in readers.toml of the family, or NAME=READER@PYTHON.
"""

import argparse
import fnmatch
import importlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from io_harness import data, environments, parity, report, speed
from io_harness.machine import describe


def main(arguments=None):
    arguments = sys.argv[1:] if arguments is None else arguments
    if arguments[:1] == ["data"]:
        return data.main(arguments[1:])
    parser = argparse.ArgumentParser(
        prog="io-harness", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, about in (("parity", "compare answers"), ("speed", "compare times")):
        command = commands.add_parser(name, help=about)
        command.add_argument("family")
        command.add_argument("reader", nargs="+", help="NAME, or NAME=READER@PYTHON")
        command.add_argument("-q", "--questions", action="append", metavar="PATTERN", default=[])
        command.add_argument("-o", "--output", type=Path, help="save the results in this file, as JSON")
        if name == "parity":
            command.add_argument("-j", "--jobs", type=int, default=1, help="share the work among so many processes")
        else:
            command.add_argument("--seconds", type=float, default=1.0, help="for each reader and question")
            command.add_argument("--target", type=float, default=2.0, help="how many times as fast NEW should be")
    command = commands.add_parser("show", help="print saved results")
    command.add_argument("file", nargs="+", type=Path)
    asked = parser.parse_args(arguments)
    if asked.command == "show":
        for result in report.merge(json.loads(file.read_text()) for file in asked.file):
            print(report.render(result))
        return 0
    try:
        competitors = [environments.find(asked.family, reader) for reader in asked.reader]
        chosen = choose(asked.family, asked.questions)
    except (ValueError, KeyError) as error:
        parser.error(error.args[0])
    result = {
        "command": asked.command,
        "family": asked.family,
        "when": datetime.now(UTC).isoformat(timespec="seconds"),
        "machine": describe(),
        "readers": [one.name for one in competitors],
    }

    def progress(line):
        print(line, file=sys.stderr, flush=True)

    try:
        failed = run(asked, competitors, chosen, result, progress)
    except ValueError as error:
        parser.error(error.args[0])
    result["questions"] = {q.name: {"group": q.group, "share": q.share, "threads": q.threads} for q in chosen}
    if asked.output:
        asked.output.parent.mkdir(parents=True, exist_ok=True)
        asked.output.write_text(json.dumps(result))
    print(report.render(result))
    return int(failed)


def run(asked, competitors, chosen, result, progress):
    """Add answers or times to the result. Returns whether an answer is wrong."""
    if asked.command == "parity":
        truth = environments.find(asked.family, importlib.import_module(f"io_harness.{asked.family}").TRUTH)
        result["truth"] = truth.name
        result["answers"], result["versions"] = parity.compare(
            asked.family, truth, competitors, chosen, asked.jobs, progress
        )
        return any(entry["verdict"] not in ("equal", "not offered") for entry in result["answers"])
    result["target"] = asked.target
    timed = [question for question in chosen if question.timed]
    result["times"], result["versions"] = speed.race(asked.family, competitors, timed, asked.seconds, progress)
    return False


def choose(family, patterns):
    """The questions whose group or name fits one of the patterns, and whose files are here."""
    everything = list(importlib.import_module(f"io_harness.{family}.questions").questions())
    names = [name for question in everything for name in (question.name, question.group)]
    for pattern in patterns:
        if not any(fnmatch.fnmatchcase(name, pattern) for name in names):
            raise ValueError(f"no question or group is like {pattern!r}")
    here = {file.name for file in data.files(family) if file.is_here}
    chosen, missing = [], set()
    for question in everything:
        if patterns and not any(fnmatch.fnmatchcase(n, p) for p in patterns for n in (question.name, question.group)):
            continue
        if set(question.files) <= here:
            chosen.append(question)
        else:
            missing |= set(question.files) - here
    if missing:
        print(f"left out what needs {', '.join(sorted(missing))}: io-harness data fetch {family}", file=sys.stderr)
    return chosen


if __name__ == "__main__":
    sys.exit(main())
