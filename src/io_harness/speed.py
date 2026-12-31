"""Time several readers with the same questions, in turns.

A round asks every reader for one batch of calls, and the next round begins with another reader. So whatever else
happens on the machine hits all of them alike, and `stats.speedup` compares them round by round. The arguments of the
calls are drawn before the clock starts, and they are the same for all readers and new in each round.

The machine also has its phases, of minutes, in which memory or the other processors are slower, and not all readers
suffer alike. So all questions are asked in several passes, and the range of a result covers what lies between them.
"""

import contextlib
import fcntl
import math
import threading
import time

from io_harness import stats
from io_harness.process import Died, Process
from io_harness.scratch import scratch

LOCK = "/tmp/bolide-timing.lock"  # that all projects on this machine hold while they measure
PATIENCE = 60  # seconds without the lock after which somebody should know
BATCH = 0.02  # seconds that a batch should take, so that quick calls are not lost in the noise of the clock
TRIES = 3  # calls that tell how many a batch should have
PREPARED = 0.5  # seconds that a batch of cold calls may take to get its files ready
LONG = 0.2  # seconds of a call for which the caches do not matter
FEWEST, MOST = 5, 60  # rounds, in all passes and in one
SLOW = 15  # seconds. A reader that needs longer for its first call is not asked again
CLOSE = 0.03  # the range of the times, relative to the time, at which it is known well enough


def race(family, competitors, questions, seconds=1.0, report=print, passes=1, every=60):
    """After each pass, and `every` so many seconds, what is known up to then: [{question, reader, times: a list for
    each round, cpu: the same}, ...] and the versions of the libraries. All passes together take about `seconds` for
    each reader and question.
    """
    found = {}
    with contextlib.ExitStack() as stack:
        folder = stack.enter_context(scratch(_disk()))
        processes = [stack.enter_context(Process(family, one, folder)) for one in competitors]
        for process in processes:
            process.start()
        versions = {one.competitor.name: one.about["versions"] for one in processes}
        told = time.monotonic()
        for number in range(passes):
            for question in questions:
                earlier = found.get(question.name, {})
                with _alone(report):
                    able = [one for one in processes if "failed" not in earlier.get(one.competitor.name, {})]
                    now = _race(able, question, seconds / passes, number * MOST, math.ceil(FEWEST / passes))
                entries = earlier | {name: _join(earlier.get(name), entry) for name, entry in now.items()}
                found[question.name] = entries
                shown = ", ".join(
                    f"{name} {show(stats.by_round(e['times']).mean() / question.share)}"
                    if "times" in e
                    else f"{name} {e['failed']}"
                    for name, e in entries.items()
                )
                report(f"{question.name}: {shown}")
                if time.monotonic() - told > every:
                    yield [entry for entries in found.values() for entry in entries.values()], versions
                    told = time.monotonic()
            yield [entry for entries in found.values() for entry in entries.values()], versions


@contextlib.contextmanager
def _alone(report):
    """Nothing else on this machine is measured meanwhile, if it takes the same lock. Other races have it for one
    question at a time. If it takes longer, say so, because whoever holds it around a whole race waits for ever.
    """
    what = f"waits for {LOCK}. Another program measures, or this command runs under flock with that file and never ends"
    late = threading.Timer(PATIENCE, report, [what])
    late.daemon = True
    with open(LOCK, "a") as lock:
        late.start()
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
        finally:
            late.cancel()
        yield


def _disk():
    """Where copies of files and new files go: the disk of the data, and not /tmp, which can be in memory."""
    from io_harness import data

    folder = data.folder() / "scratch"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _join(before, now):
    """What a reader did in one pass after what it did in those before."""
    if before is None or "failed" in now:
        return now
    return now | {key: before[key] + now[key] for key in ("times", "cpu")}


def _race(processes, question, seconds, begin, fewest):
    """One pass over a question: {name of a reader: entry}. Its rounds count from `begin`, so that all are new."""
    runners, entries, calls = [], [], {}
    for process in processes:
        entry = {"question": question.name, "reader": process.competitor.name}
        entries.append(entry)
        first = _time(process, question, ["warm up"])
        if question.cold and first.get("times", [0])[0] > SLOW:  # the first one may have waited for a distant disk
            first = _time(process, question, ["warm up"])
        if "times" in first and first["times"][0] > SLOW:
            first = {"failed": f"one call took {first['times'][0]:.0f} s"}
        if "times" in first:
            entry |= {"times": [], "cpu": []}
            calls[process] = _calls(process, question, first)
            runners.append((process, entry))
        else:
            entry["failed"] = first["failed"]
            _close([process], question)  # what it opened before it failed would keep the disk warm for the others
    start, n = time.monotonic(), 0
    while runners and n < MOST:
        turn = n % len(runners)
        for process, entry in runners[turn:] + runners[:turn]:
            # Whoever is quicker gets more calls. The first ones that count are the same for all.
            count, extra = calls[process]
            took = _time(process, question, [f"{begin + n}.{i}" for i in range(-extra, count)], begin + n)
            if "failed" in took:
                entry.clear()
                entry |= {"question": question.name, "reader": process.competitor.name, "failed": took["failed"]}
            else:
                entry["times"].append(took["times"][extra:])
                entry["cpu"].append(took["cpu"][extra:])
        runners = [(process, entry) for process, entry in runners if "times" in entry]
        n += 1
        spent = time.monotonic() - start > seconds * len(processes)
        if n >= fewest and (spent or all(_is_known(entry["times"]) for _, entry in runners)):
            break
        if n >= min(3, fewest) and time.monotonic() - start > 3 * seconds * len(processes):  # each call takes seconds
            break
    _close(processes, question)
    return {entry["reader"]: entry for entry in entries}


def _close(processes, question):
    for process in processes:
        with contextlib.suppress(Died):
            process.ask("close", question=question.name)


def _calls(process, question, first):
    """How many calls of a batch count, and how many come before those. One slow moment must not decide the first. The
    others find in the caches of the processor what the readers before them have left, and are up to a quarter slower.
    Whoever makes few calls would suffer more from that. It makes no difference to a call that takes long.
    """
    prepared, first = first["prepared"], first["times"][0]
    if question.cold:
        return max(1, round(min(BATCH / max(first, 1e-7), PREPARED / max(prepared, 1e-7)))), 0
    if first < LONG:
        again = _time(process, question, [f"count {i}" for i in range(TRIES)], 0)
        first = min([first, *again.get("times", [])])
    count = max(1, min(1000, round(BATCH / max(first, 1e-7))))
    return count, (count + 1) // 2 if first < LONG else 0


def _time(process, question, seeds, turn=None):
    try:
        reply = process.ask("time", question=question.name, seeds=seeds, turn=turn)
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
