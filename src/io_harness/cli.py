"""The command `io-harness`.

    io-harness data fetch FAMILY                          download the files that the questions need
    io-harness parity FAMILY READER ...                   compare answers with those of the truth reader
    io-harness speed FAMILY NEW OLD [READER ...]          race NEW against OLD, and against others
    io-harness names PACKAGE OLD_PYTHON NEW_PYTHON        compare the public names of two versions, and their arguments
    io-harness show FILE ...                              the tables of runs that were saved. Parts of a run are joined

A FAMILY is a kind of files, such as fits, or the path of a folder that describes another kind. A READER is a name in
readers.toml of the family, or NAME=READER@PYTHON.
"""

import argparse
import fnmatch
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from io_harness import data, environments, names, parity, report, speed
from io_harness import family as families
from io_harness.machine import describe


def main(arguments=None):
    arguments = sys.argv[1:] if arguments is None else arguments
    if arguments[:1] == ["data"]:
        return data.main(arguments[1:])
    parser = _parser()
    asked = parser.parse_args(arguments)
    if "family" in asked and not families.exists(asked.family):
        parser.error(f"no family {asked.family}. There are: {', '.join(families.names())}, and paths of folders")
    try:
        return int(asked.do(asked))
    except ValueError as error:
        parser.error(error.args[0])


def _parser():
    parser = argparse.ArgumentParser(
        prog="io-harness", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name, do, about):
        command = commands.add_parser(name, help=about)
        command.set_defaults(do=do)
        return command

    parity_ = add("parity", _run, "compare answers")
    parity_.add_argument("-j", "--jobs", type=int, default=1, help="share the work among so many processes")
    parity_.add_argument("--truth", metavar="READER", help="whose answers count, instead of the one the family names")
    speed_ = add("speed", _run, "compare times")
    speed_.add_argument("--seconds", type=float, default=1.0, help="for each reader and question")
    speed_.add_argument("--target", type=float, default=2.0, help="how many times as fast NEW should be")
    for command in parity_, speed_:
        command.add_argument("family")
        command.add_argument("reader", nargs="+", help="NAME, or NAME=READER@PYTHON")
        command.add_argument("-q", "--questions", action="append", metavar="PATTERN", default=[])
        command.add_argument("-o", "--output", type=Path, help="save the results in this file, as JSON")
    command = add("names", _names, "compare the public names of two versions")
    command.add_argument("package")
    command.add_argument("python", nargs=2, metavar="PYTHON", help="of the old version, and of the new")
    command.add_argument("--gone", type=Path, metavar="FILE", help="lists names that are gone or different on purpose")
    command = add("show", _show, "print saved results")
    command.add_argument("file", nargs="+", type=Path)
    return parser


def _show(asked):
    for result in report.merge(json.loads(file.read_text()) for file in asked.file):
        print(report.render(result))
    return False


def _names(asked):
    old, new = (names.ask(python, asked.package) for python in asked.python)
    gone = set(asked.gone.read_text().split()) if asked.gone else ()
    wrong = [f"{name} {what}" for name, what in names.compare(old, new) if name not in gone]
    print(f"{len(old)} public names, {len(wrong)} differences", *wrong, sep="\n")
    return bool(wrong)


def _run(asked):
    """Ask for answers or times. Returns whether an answer is wrong."""
    competitors = [environments.find(asked.family, reader) for reader in asked.reader]
    chosen = choose(asked.family, asked.questions)
    result = {
        "command": asked.command,
        "family": Path(asked.family).name,
        "when": datetime.now(UTC).isoformat(timespec="seconds"),
        "machine": describe(),
        "readers": [one.name for one in competitors],
        "questions": {q.name: {"group": q.group, "share": q.share, "threads": q.threads} for q in chosen},
    }

    def progress(line):
        print(line, file=sys.stderr, flush=True)

    failed = False
    if asked.command == "parity":
        truth = environments.find(asked.family, asked.truth or families.module(asked.family).TRUTH)
        result["truth"] = truth.name
        result["answers"], result["versions"] = parity.compare(
            asked.family, truth, competitors, chosen, asked.jobs, progress
        )
        failed = any(entry["verdict"] not in ("equal", "not offered") for entry in result["answers"])
    else:
        result["target"] = asked.target
        timed = [question for question in chosen if question.timed]
        result["times"], result["versions"] = speed.race(asked.family, competitors, timed, asked.seconds, progress)
    if asked.output:
        asked.output.parent.mkdir(parents=True, exist_ok=True)
        asked.output.write_text(json.dumps(result))
    print(report.render(result))
    return failed


def choose(family, patterns):
    """The questions whose group or name fits one of the patterns, and whose files are here."""
    everything = list(families.module(family, "questions").questions())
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
