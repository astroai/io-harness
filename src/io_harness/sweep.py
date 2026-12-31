"""Ask everything about many real files, to find what no question was made for.

    io-harness sweep FAMILY READER [OTHER ...] [-f FILE ...] [-j JOBS] [--drop]

A question in questions.py is about one file that somebody knows well. Here a file needs nothing but a place in
`more.toml` of the family, which has the fields of data.toml. The family's plan.py looks into it, in the environment of
the reader that is the truth, and has `questions(path, chance)`, which yields what can be asked about just this file:

    {"title": "a box of science/image", "ask": "box", "given": {...}, "opened": ["open", {...}], "rule": "exact"}

`given` lacks the path, which every method gets unless something is `opened`, or a list of paths if the question says
that it is about `several`. The fields after `given` may be missing. A question about writing has `"look": [method,
{...}]`, which is how the truth reader reads what the readers have written to the path `new`.

Everything is asked twice, because a library may remember the file, or what was in it. Where the first reader takes much
longer than the best of the others, it is asked some more times, and called slow if that does not help.
"""

import contextlib
import fnmatch
import queue
from concurrent.futures import ThreadPoolExecutor

from io_harness import answers, data
from io_harness import family as families
from io_harness.process import Died, Process
from io_harness.question import PLANNED
from io_harness.scratch import scratch

LIST = "more.toml"
PATIENCE = 300  # seconds for an answer
SLOWER, LEAST = 1.5, 3e-3  # times as long as the best of the others, and seconds more, that are worth a line
TRIES = 5  # that a slow one gets


def run(family, truth, competitors, files, jobs=1, drop=False, seed=0, report=print):
    """[{file, question, reader, verdict, detail, seconds, slower}, ...], with the verdicts of parity.py, and "no file"
    for one that does not come. `slower` is how many times as long the first reader takes as the best of the others.
    """
    if not (families.folder(family) / "plan.py").exists():
        raise ValueError(f"{family} has no plan.py, which would say what to ask")
    left = queue.SimpleQueue()
    for file in files:
        left.put(file)
    given = family, truth, competitors, left, drop, seed, report
    with ThreadPoolExecutor(jobs) as pool:
        parts = [pool.submit(_run, *given) for _ in range(min(jobs, len(files)))]
        found = [entry for part in parts for entry in part.result()]
    order = {file.name: i for i, file in enumerate(files)}
    return sorted(found, key=lambda entry: order[entry["file"]])


def _run(family, truth, competitors, left, drop, seed, report):
    found = []
    with contextlib.ExitStack() as stack:
        folder = stack.enter_context(scratch())
        judge, *others = [stack.enter_context(Process(family, one, folder, PATIENCE)) for one in (truth, *competitors)]
        while True:
            try:
                file = left.get_nowait()
            except queue.Empty:
                return found
            was_here = file.is_here
            try:
                data.fetch(file)
            except (OSError, ValueError) as error:
                found.append(
                    {"file": file.name, "question": "", "reader": "", "verdict": "no file", "detail": str(error)}
                )
                report(f"{file.name}: {error}")
                continue
            entries = _ask_all(judge, others, file, folder, seed, report)
            found += entries
            wrong = sum(entry["verdict"] not in ("equal", "not offered") for entry in entries)
            report(f"{file.name}: {len(entries)} answers, {wrong} to look at")
            if drop and not was_here:
                data.remove(file)


def _ask_all(judge, others, file, folder, seed, report):
    path, found = str(file.local), []

    def entry(question, reader, verdict, detail="", **more):
        found.append({"file": file.name, "question": question, "reader": reader, "verdict": verdict} | more)
        found[-1]["detail"] = detail
        if verdict not in ("equal", "not offered"):
            report(f"{file.name}: {question}: {reader}: {verdict}: {detail}")

    try:
        reply = judge.ask("plan", path=path, seed=f"{seed} {file.name}")
    except Died as death:
        reply = {"error": str(death)}
    if "error" in reply:
        entry("", judge.competitor.name, "no truth", reply["error"])
        return found
    questions = reply["questions"]
    for one in questions:
        title, rule = one["title"], one.get("rule", "exact")
        expected, why, _ = _ask(judge, judge, one, path, folder / "truth.npz")
        times = {}
        for process in others:
            name = process.competitor.name
            for time in "first", "second":
                got, reply, seconds = _ask(process, judge, one, path, folder / "answer.npz")
                if got is None:
                    verdict, detail = reply
                    if verdict != "not offered" and expected is None:  # both refuse, and nobody knows who is right
                        verdict, detail = "no truth", f"{why[1]}; it says {detail}"
                elif expected is None:
                    verdict, detail = "no truth", why[1]
                else:
                    wrong = answers.difference(expected, got, rule)
                    verdict, detail = ("different", f"{wrong}, the {time} time") if wrong else ("equal", "")
                if verdict != "equal":
                    break
                times[process] = min(seconds, times.get(process, seconds))
            entry(title, name, verdict, detail, seconds=times.get(process), ask=one["ask"], given=one.get("given"))
        if others[0] in times and (slower := _slower(others[0], times, judge, one, path, folder)):
            mine = found[-len(others)]
            mine["slower"], mine["seconds"] = slower, times[others[0]]
            report(
                f"{file.name}: {title}: {mine['reader']}: {slower:.1f} times as long, {1e3 * mine['seconds']:.1f} ms"
            )
    return found


def _slower(mine, times, judge, one, path, folder):
    """How many times as long it takes as the best of the others, or None if that is not worth a line."""

    def share():
        best = min((seconds for process, seconds in times.items() if process is not mine), default=None)
        is_slow = best is not None and times[mine] > max(SLOWER * best, best + LEAST)
        return times[mine] / best if is_slow else None

    for _ in range(TRIES):
        if not share():
            return None
        for process in times:
            _, _, seconds = _ask(process, judge, one, path, folder / "again.npz")
            times[process] = min(times[process], seconds or times[process])
    return share()


def _ask(process, judge, one, path, place):
    """(the plain answer, None, seconds), or (None, (verdict, detail), None) when there is no answer."""
    place.unlink(missing_ok=True)
    try:
        reply = process.ask("answer_planned", question=one, file=path, path=str(place))
    except Died as death:
        return None, ("died", str(death)), None
    if "not_offered" in reply:
        return None, ("not offered", ""), None
    if "error" in reply:
        return None, ("refused", reply["error"]), None
    if "written" in reply:
        try:  # the judge was the first who got this question, and still has it
            seen = judge.ask("look", question=PLANNED, written=reply["written"], path=str(place))
        except Died as death:
            return None, ("different", f"the truth reader {death} on the written file"), None
        if "error" in seen:
            return None, ("different", f"the truth reader refuses the written file: {seen['error']}"), None
        if "not_offered" in seen:
            return None, ("not offered", ""), None
    return answers.load(place), None, reply["seconds"]


def chosen(family, patterns):
    """The files of more.toml whose names fit one of the patterns, or all, but for those that nobody can read."""
    files = [file for file in data.files(family, listed=LIST) if not file.material]
    for pattern in patterns:
        if not any(fnmatch.fnmatchcase(file.name, pattern) for file in files):
            raise ValueError(f"no file in {LIST} is like {pattern!r}")
    return [file for file in files if not patterns or any(fnmatch.fnmatchcase(file.name, p) for p in patterns)]


def render(competitors, found):
    """The lines of a report."""
    files = {entry["file"] for entry in found}
    yield f"{len(files)} files."
    yield ""
    verdicts = ("equal", "different", "refused", "died", "not offered", "no truth")
    yield f"| reader | {' | '.join(verdicts)} | slow |"
    yield f"| --- |{' --- |' * (len(verdicts) + 1)}"
    for name in competitors:
        mine = [entry for entry in found if entry["reader"] == name]
        counts = [sum(entry["verdict"] == verdict for entry in mine) for verdict in verdicts]
        yield f"| {name} | {' | '.join(map(str, counts))} | {sum('slower' in entry for entry in mine)} |"
    if missing := [entry for entry in found if entry["verdict"] == "no file"]:
        yield ""
        yield from (f"- no file {entry['file']}: {entry['detail']}" for entry in missing)
    if bad := [entry for entry in found if entry["verdict"] in ("different", "refused", "died", "no truth")]:
        yield ""
        yield from (
            f"- {entry['file']}: {entry['question']}: {entry['reader']}: {entry['verdict']}: {entry['detail'][:300]}"
            for entry in bad
        )
    if slow := sorted((entry for entry in found if "slower" in entry), key=lambda entry: -entry["slower"]):
        yield ""
        yield "Slow, in times as long as the best of the others:"
        yield ""
        yield from (
            f"- {entry['file']}: {entry['question']}: {entry['slower']:.1f}, {1e3 * entry['seconds']:.1f} ms"
            for entry in slow
        )


def is_right(entry):
    return entry["verdict"] in ("equal", "not offered", "no truth")
