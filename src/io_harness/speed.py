"""Time several readers with the same questions, in turns.

A round asks every reader for one batch of calls, and the next round begins with another reader. So whatever else
happens on the machine hits all of them alike, and `stats.speedup` compares them round by round. The arguments of the
calls are drawn before the clock starts, and they are the same for all readers and new in each round.
"""

import contextlib
import fcntl
import tempfile
import time
from pathlib import Path

from io_harness import stats
from io_harness.process import Died, Process

LOCK = "/tmp/bolide-timing.lock"  # that all projects on this machine hold while they measure
BATCH = 0.02  # seconds that a batch should take, so that quick calls are not lost in the noise of the clock
FEWEST, MOST = 5, 60  # rounds
SLOW = 15  # seconds. A reader that needs longer for its first call is not asked again
CLOSE = 0.03  # the range of the times, relative to the time, at which it is known well enough


def race(family, competitors, questions, seconds=1.0, report=print):
    """[{question, reader, times: a list for each round, cpu: the same, ...}] with about `seconds` for each reader and
    question.
    """
    found = []
    with contextlib.ExitStack() as stack:
        folder = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="io-harness-", dir=_disk())))
        processes = [stack.enter_context(Process(family, one, folder)) for one in competitors]
        for process in processes:
            process.start()
        for question in questions:
            with open(LOCK, "a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                entries = _race(processes, question, seconds)
            found += entries
            shown = ", ".join(
                f"{e['reader']} {show(stats.by_round(e['times']).mean() / question.share)}"
                if "times" in e
                else f"{e['reader']} {e['failed']}"
                for e in entries
            )
            report(f"{question.name}: {shown}")
        versions = {one.competitor.name: one.about["versions"] for one in processes}
    return found, versions


def _disk():
    """Where copies of files and new files go: the disk of the data, and not /tmp, which can be in memory."""
    from io_harness import data

    folder = data.folder() / "scratch"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _race(processes, question, seconds):
    runners, entries, calls = [], [], {}
    for process in processes:
        entry = {"question": question.name, "reader": process.competitor.name}
        entries.append(entry)
        first = _time(process, question, ["warm up"])
        if "times" in first and first["times"][0] > SLOW:
            first = {"failed": f"one call took {first['times'][0]:.0f} s"}
        if "times" in first:
            entry |= {"times": [], "cpu": []}
            calls[process] = max(1, min(1000, round(BATCH / max(first["times"][0], 1e-7))))
            runners.append((process, entry))
        else:
            entry["failed"] = first["failed"]
    start, n = time.monotonic(), 0
    while runners and n < MOST:
        turn = n % len(runners)
        for process, entry in runners[turn:] + runners[:turn]:
            # Whoever is quicker gets more calls. The first ones are the same for all.
            took = _time(process, question, [f"{n}.{i}" for i in range(calls[process])])
            if "failed" in took:
                entry.clear()
                entry |= {"question": question.name, "reader": process.competitor.name, "failed": took["failed"]}
            else:
                entry["times"].append(took["times"])
                entry["cpu"].append(took["cpu"])
        runners = [(process, entry) for process, entry in runners if "times" in entry]
        n += 1
        spent = time.monotonic() - start > seconds * len(processes)
        if n >= FEWEST and (spent or all(_is_known(entry["times"]) for _, entry in runners)):
            break
        if n >= 3 and time.monotonic() - start > 3 * seconds * len(processes):  # calls that take seconds each
            break
    for process, _ in runners:
        with contextlib.suppress(Died):
            process.ask("close", question=question.name)
    return entries


def _time(process, question, seeds):
    try:
        reply = process.ask("time", question=question.name, seeds=seeds)
    except Died as death:
        return {"failed": str(death)}
    if "not_offered" in reply:
        return {"failed": "not offered"}
    return {"failed": reply["error"]} if "error" in reply else reply


def _is_known(times):
    ratio, low, high = stats.speedup(times, [[1.0]] * len(times))
    return (high - low) / ratio < CLOSE


def show(seconds):
    """A time with a unit that suits it."""
    for unit, size in (("s", 1), ("ms", 1e-3), ("µs", 1e-6)):
        if seconds >= size:
            return f"{seconds / size:.3g} {unit}"
    return f"{seconds * 1e9:.3g} ns"
