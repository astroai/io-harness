"""The command `io-harness`.

    io-harness data fetch FAMILY                          download the files that the questions need
    io-harness parity FAMILY READER ...                   compare answers with those of the truth reader
    io-harness speed FAMILY NEW OLD [READER ...]          race NEW against OLD, and against others
    io-harness gate FAMILY NEW OLD                        pass or fail: NEW is nowhere wrong or slower where OLD was not
    io-harness damage FAMILY READER ...                   give readers damaged files. They must not crash or hang
    io-harness vary FAMILY READER ...                     give them new files that are right but unlike the real ones
    io-harness sweep FAMILY READER [OTHER ...]            ask everything about the many real files in more.toml
    io-harness names PACKAGE OLD_PYTHON NEW_PYTHON        compare the public names of two versions, and their arguments
    io-harness untouched FAMILY READER PACKAGE            list the public names that no question calls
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

from io_harness import damage, data, environments, gate, names, parity, report, speed, sweep, untouched, vary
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
    parity_.add_argument(
        "--way", choices=parity.WAYS, default="alone", help="how to ask: many times, from many threads, or after a fork"
    )
    speed_ = add("speed", _run, "compare times")
    speed_.add_argument("--seconds", type=float, default=1.0, help="for each reader and question")
    speed_.add_argument("--passes", type=int, default=2, help="ask all questions so many times")
    speed_.add_argument("--target", type=float, default=2.0, help="how many times as fast NEW should be")
    gate_ = add("gate", _gate, "tell whether a new build may take the place of the last one")
    gate_.add_argument("-j", "--jobs", type=int, default=1, help="share the work about answers among so many processes")
    gate_.add_argument("--seconds", type=float, default=0.2, help="for each build and question")
    gate_.add_argument("--slower", type=float, default=1.1, help="how many times as long it may take")
    gate_.add_argument("family")
    gate_.add_argument("reader", nargs=2, metavar="READER", help="the new build and the last, NAME=READER@PYTHON")
    damage_ = add("damage", _damage, "give them damaged files")
    damage_.add_argument("-j", "--jobs", type=int, default=1, help="share the work among so many processes")
    damage_.add_argument("--tries", type=int, default=200, help="so many damaged files")
    damage_.add_argument("--first", type=int, default=0, metavar="N", help="the number of the first one")
    damage_.add_argument("--largest", type=float, default=20, metavar="MB", help="take only files up to this size")
    damage_.add_argument("--keep", type=Path, metavar="FOLDER", help="save files there that make a reader fail")
    damage_.add_argument("--more", action="store_true", help="damage the files of more.toml that are here")
    damage_.add_argument("--live", action="store_true", help="change the files while they are read")
    damage_.add_argument(
        "--kind", choices=damage.KINDS, action="append", help="with --live, only change them like this"
    )
    vary_ = add("vary", _vary, "give them files that are right but unlike the real ones")
    vary_.add_argument("-j", "--jobs", type=int, default=1, help="share the work among so many processes")
    vary_.add_argument("--tries", type=int, default=200, help="so many files")
    vary_.add_argument("--first", type=int, default=0, metavar="N", help="the number of the first file")
    vary_.add_argument("--keep", type=Path, metavar="FOLDER", help="save files there that make a reader fail")
    sweep_ = add("sweep", _sweep, "ask everything about many real files")
    sweep_.add_argument("-j", "--jobs", type=int, default=1, help="share the files among so many processes")
    sweep_.add_argument("-f", "--files", action="append", metavar="PATTERN", default=[], help="only these files")
    sweep_.add_argument("--drop", action="store_true", help="delete each file afterwards that was not there before")
    sweep_.add_argument("--seed", type=int, default=0, help="another number draws other parts of the files")
    for command in parity_, gate_, damage_, vary_, sweep_:
        command.add_argument("--truth", metavar="READER", help="whose answers count, instead of whom the family names")
    for command in parity_, speed_, damage_, vary_, sweep_:
        command.add_argument("family")
        command.add_argument("reader", nargs="+", help="NAME, or NAME=READER@PYTHON")
        command.add_argument("-o", "--output", type=Path, help="save the results in this file, as JSON")
    for command in parity_, speed_, gate_, damage_:
        command.add_argument("-q", "--questions", action="append", metavar="PATTERN", default=[])
    command = add("names", _names, "compare the public names of two versions")
    command.add_argument("package")
    command.add_argument("python", nargs=2, metavar="PYTHON", help="of the old version, and of the new")
    command.add_argument("--gone", type=Path, metavar="FILE", help="lists names that are gone or different on purpose")
    command = add("untouched", _untouched, "list the public names that no question calls")
    command.add_argument("family")
    command.add_argument("reader", help="NAME, or NAME=READER@PYTHON")
    command.add_argument("package")
    command = add("show", _show, "print saved results")
    command.add_argument("file", nargs="+", type=Path)
    command.add_argument("--short", action="store_true", help="only one line for each pair of readers")
    command.add_argument("--since", type=Path, metavar="FILE", help="what got faster or slower since this older result")
    return parser


def _show(asked):
    results = report.merge(json.loads(file.read_text()) for file in asked.file)
    if asked.since:
        (after,) = results
        print("\n".join(report.changes(json.loads(asked.since.read_text()), after)))
        return False
    if asked.short:
        print("\n".join(report.summary(results)))
    for result in results if not asked.short else ():
        print(report.render(result))
    return False


def _truth(asked):
    return environments.find(asked.family, asked.truth or families.module(asked.family).TRUTH)


def _damage(asked):
    competitors = [environments.find(asked.family, reader) for reader in asked.reader]
    truth = _truth(asked)
    if asked.more and asked.live:
        raise ValueError("--live is only about the files of data.toml")
    if asked.more:
        chosen = damage.plans(asked.family, truth, sweep.chosen(asked.family, []), asked.largest * 1e6)
        wanted = asked.questions or ["*"]
        chosen = [one for one in chosen if any(fnmatch.fnmatchcase(one.name, pattern) for pattern in wanted)]
    else:
        chosen = damage.suited(asked.family, choose(asked.family, asked.questions), asked.largest * 1e6)
    if not chosen:
        raise ValueError("no question is about a file that is small enough")
    tries = range(asked.first, asked.first + asked.tries)
    more = tries, asked.jobs, asked.keep, _progress, asked.live
    kinds = dict.fromkeys(asked.kind, 1) if asked.kind else damage.KINDS
    found = damage.run(asked.family, truth, competitors, chosen, *more, kinds)
    if asked.output:
        _save({"command": "damage", "family": Path(asked.family).name, "entries": found}, asked.output)
    print("\n".join(report.damage([one.name for one in competitors], found, asked.live)))
    return any(entry["verdict"] in damage.FAILURES for entry in found)


def _vary(asked):
    competitors = [environments.find(asked.family, reader) for reader in asked.reader]
    questions = families.module(asked.family, "questions").questions()
    tries = range(asked.first, asked.first + asked.tries)
    more = tries, asked.jobs, asked.keep, _progress
    found = vary.run(asked.family, _truth(asked), competitors, list(questions), *more)
    if asked.output:
        _save({"command": "vary", "family": Path(asked.family).name, "entries": found}, asked.output)
    print("\n".join(report.vary([one.name for one in competitors], found)))
    return any(entry["verdict"] not in vary.RIGHT for entry in found)


def _sweep(asked):
    competitors = [environments.find(asked.family, reader) for reader in asked.reader]
    more = asked.jobs, asked.drop, asked.seed, _progress
    found = sweep.run(asked.family, _truth(asked), competitors, sweep.chosen(asked.family, asked.files), *more)
    if asked.output:
        _save({"command": "sweep", "family": Path(asked.family).name, "entries": found}, asked.output)
    print("\n".join(sweep.render([one.name for one in competitors], found)))
    return any(not sweep.is_right(entry) for entry in found)


def _progress(line):
    print(line, file=sys.stderr, flush=True)


def _save(result, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{path.name}.part")  # whoever is stopped while writing leaves the last results whole
    part.write_text(json.dumps(result))
    part.replace(path)


def _names(asked):
    old, new = (names.ask(python, asked.package) for python in asked.python)
    gone = set(asked.gone.read_text().split()) if asked.gone else ()
    wrong = [f"{name} {what}" for name, what in names.compare(old, new) if name not in gone]
    print(f"{len(old)} public names, {len(wrong)} differences", *wrong, sep="\n")
    return bool(wrong)


def _gate(asked):
    new, old = (environments.find(asked.family, reader) for reader in asked.reader)
    chosen = choose(asked.family, asked.questions)
    wrong = gate.answers(asked.family, _truth(asked), new, old, chosen, asked.jobs, _progress)
    slow = gate.times(asked.family, new, old, chosen, asked.seconds, asked.slower, _progress)
    print(f"{'FAIL' if wrong or slow else 'PASS'}: of {len(chosen)} questions, {len(wrong)} wrong, {len(slow)} slower")
    print(*(f"- {name}: {what}" for name, what in wrong + slow), sep="\n")
    return bool(wrong or slow)


def _untouched(asked):
    questions = families.module(asked.family, "questions").questions()
    known, left = untouched.find(asked.family, environments.find(asked.family, asked.reader), asked.package, questions)
    print(f"{len(known)} public names that one can call, no question calls {len(left)} of them", *left, sep="\n")
    return False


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

    failed = False
    if asked.command == "parity":
        truth = _truth(asked)
        result["truth"] = truth.name
        result["answers"], result["versions"] = parity.compare(
            asked.family, truth, competitors, chosen, asked.jobs, _progress, asked.way
        )
        failed = any(entry["verdict"] not in ("equal", "not offered") for entry in result["answers"])
    else:
        result["target"] = asked.target
        timed = [question for question in chosen if question.timed]
        how = asked.seconds, _progress, asked.passes
        for result["times"], result["versions"] in speed.race(asked.family, competitors, timed, *how):
            if asked.output:  # so that a run that is stopped was not in vain
                _save(result, asked.output)
    if asked.output:
        _save(result, asked.output)
    print(report.render(result))
    return failed


def choose(family, patterns):
    """The questions whose group or name fits one of the patterns, and whose files are here."""
    everything = list(families.module(family, "questions").questions())
    names = [name for question in everything for name in (question.name, question.group)]
    for pattern in patterns:
        if not any(fnmatch.fnmatchcase(name, pattern) for name in names):
            raise ValueError(f"no question or group is like {pattern!r}")
    files = data.files(family)
    here = {file.name for file in files if file.is_here}
    chosen, missing = [], set()
    for question in everything:
        if patterns and not any(fnmatch.fnmatchcase(n, p) for p in patterns for n in (question.name, question.group)):
            continue
        if set(question.files) <= here:
            chosen.append(question)
        else:
            missing |= set(question.files) - here
    if missing := missing - {file.name for file in files if file.large and not patterns}:
        print(f"left out what needs {', '.join(sorted(missing))}: io-harness data fetch {family}", file=sys.stderr)
    return chosen


if __name__ == "__main__":
    sys.exit(main())
