"""One reader in a process of its own, in the environment that its library is installed in.

    python -P -m io_harness.worker FAMILY READER FOLDER MEMORY

It reads requests from its standard input, one JSON object per line, and answers in the same way. FOLDER is where it
may write. MEMORY is how many bytes of address space it may use, or 0. What libraries print goes to the standard error.
"""

import contextlib
import ctypes
import gc
import json
import os
import random
import re
import resource
import signal
import statistics
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from io_harness import answers, data, reader, untouched
from io_harness import family as families
from io_harness.question import Draw, Listed, NotOffered, Question, Rows, Silent, cached, drop, fill

CROWD = 6  # threads that ask at the same moment
SHARE = 12  # sizes of an answer that must be free for each of them: what they compare, for 4 such processes at once
OFTEN = 1.5  # seconds in which something is asked again and again, by one thread and then by several
MANY = 1000  # between the seeds of two of them
PLANNED = "planned"  # the name of whatever question of plan.py is asked just now
DRAWS, KEPT = 8, 1 << 28  # different things to ask for in that time, if their answers do not take more bytes than that


class Worker:
    def __init__(self, family, name, folder):
        self.family, self.folder = family, Path(folder)
        self.reader = reader.load(family, name)
        untouched.watch(self.reader)
        self.offered = reader.offers(self.reader, family)
        self.questions = {q.name: q for q in families.module(family, "questions").questions()}
        self.opened = {}
        self.warm = set()  # files that are in the page cache since the question began
        self.rows = {}  # those of question.py in the form of the library
        self.paths = []  # of the files of the last draw
        self.threads = None
        self.cores = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [0]

    def hello(self):
        return {"versions": self.reader.versions(), "offers": self.offered}

    def answer(self, question, seed, path, instead=None):
        """Answer once and keep the answer in a file. Also tells how much memory it took at most. `instead` says which
        other files to take, {name: path}.
        """
        if instead:
            self.opened.pop(question, None)
        question, work = self._prepare(question, seed, instead or {})
        before = _reset_peak()
        start = time.perf_counter()
        got = work()
        seconds = time.perf_counter() - start
        peak = _memory("VmHWM") - before if before is not None else None
        if isinstance(got, Silent):
            raise NotOffered("it does the work without an answer")
        if question.look:  # the answer is the path of a file, which the truth reader will look at
            return {"seconds": seconds, "peak": peak, "written": str(got)}
        answers.save(path, self.reader.finish(question.ask, got))
        return {"seconds": seconds, "peak": peak}

    def answer_on(self, question, seed, instead, seconds, accepted=(), pipe=None, pause=0, least=1):
        """Answer `least` times, and again for so many seconds, while somebody changes the file. Tells how often that
        failed, and whether an answer had other numbers than the first one, although nothing else about it was
        different. If files with `accepted` answers are given, each answer has to be one of these. A `pipe` gets a line
        at the beginning of each call, with the seconds that it will take, and there is a pause before.
        """
        question, work = self._prepare(question, seed, instead)
        asked, failed, first, wrong = 0, 0, None, None
        accepted = [answers.load(path) for path in accepted]
        if accepted:
            self._refuse_copies()
        took, start, until = [], time.perf_counter(), time.perf_counter() + seconds
        while asked < least or time.perf_counter() < until:
            asked += 1
            if pipe:
                time.sleep(pause)
                Path(pipe).write_text(f"{statistics.median(took or [0])}\n")
                start = time.perf_counter()
            try:
                got = self.reader.finish(question.ask, work())
                took.append(time.perf_counter() - start)
                got = answers.plain(got)
            except Exception:
                failed += 1
                continue
            first = first or got
            if accepted:
                differences = [answers.difference(one, got, question.rule) for one in accepted]
                wrong = wrong or ("; and ".join(differences) if all(differences) else None)
            elif answers.are_alike(first, got):
                wrong = wrong or answers.difference(first, got, question.rule)
        return {"asked": asked, "failed": failed, "wrong": wrong}

    def hold(self, question, seed, path, instead):
        """Answer, and keep what is open for `answer_held`."""
        self.opened.pop(question, None)
        question, work = self._prepare(question, seed, instead)
        self._refuse_copies()
        answers.save(path, self.reader.finish(question.ask, work()))
        self.held = question, work
        return {}

    def _refuse_copies(self):
        """For a question about a file that somebody changes. A copy of it can be a mix, or what it was before."""
        if any(Path(path).is_relative_to(self.folder) for path in self.paths):
            raise NotOffered("it reads copies")

    def answer_held(self, path):
        """The same call once more, with what has been open since `hold`."""
        question, work = self.held
        answers.save(path, self.reader.finish(question.ask, work()))
        return {}

    def edit(self, seed, path):
        """Change a file with the library that it belongs to, as the damage.py of the family does. Tells what is new."""
        return {"done": families.module(self.family, "damage").edit(Path(path), random.Random(seed))}

    def answer_threads(self, question, seed, path):
        """The same, but several threads ask for it at the same moment, and all have to get the same."""
        question, work = self._prepare_reading(question, seed)
        start = threading.Barrier(CROWD)

        def ask():
            start.wait()
            return work()

        with ThreadPoolExecutor(CROWD) as pool:
            asked = [pool.submit(ask) for _ in range(CROWD)]
            found = [self.reader.finish(question.ask, one.result()) for one in asked]
        first, *others = map(answers.plain, found)
        for other in others:
            if wrong := answers.difference(first, other):
                raise RuntimeError(f"threads that ask at the same time get different answers: {wrong}")
        answers.save(path, found[0])
        return {}

    def answer_often(self, question, seed, path):
        """The same again and again, and in between other things from the same file, as in a training: first from one
        thread, then from several. What a library keeps from one call for the next must never change an answer.
        """
        found, works, order = {}, {}, random.Random(seed)

        def ask(which):
            answer = answers.plain(self.reader.finish(self.questions[question].ask, works[which]()))
            if wrong := answers.difference(found.setdefault(which, answer), answer):
                raise RuntimeError(f"another answer than the first time: {wrong}")

        def ask_until(until, chance):
            while time.perf_counter() < until:
                for which in chance.sample(sorted(works), len(works)):
                    ask(which)

        for which in range(DRAWS):
            works[which] = self._prepare_reading(question, seed + which * MANY)[1]
            ask(which)
            size = sum(value.nbytes for one in found.values() for value in one.values() if hasattr(value, "nbytes"))
            if size > KEPT or any(Path(one).is_relative_to(self.folder) for one in self.paths):
                break  # the next draw would replace a file that was made for this one
        ask_until(time.perf_counter() + OFTEN / 2, order)
        crowd = min(CROWD, max(2, _free() // (SHARE * size + 1)))
        with ThreadPoolExecutor(crowd) as pool:
            chances = [random.Random(order.random()) for _ in range(crowd)]
            list(pool.map(ask_until, [time.perf_counter() + OFTEN / 2] * crowd, chances))
        for which in works:
            ask(which)
        answers.save(path, self.reader.finish(self.questions[question].ask, works[0]()))
        return {}

    def answer_fork(self, question, seed, path):
        """The same from a process that was forked after the library had been used, as the data loader of PyTorch does.
        Its threads and locks do not come along.
        """
        question, work = self._prepare_reading(question, seed)
        work()
        said = Path(f"{path}.txt")
        said.unlink(missing_ok=True)
        if child := os.fork():
            code = os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
            if code < 0:
                raise RuntimeError(f"the forked process crashed with {signal.Signals(-code).name}")
            if code:
                raise RuntimeError(f"in the forked process: {said.read_text()}")
            return {}
        code = 1
        try:
            answers.save(path, self.reader.finish(question.ask, work()))
            code = 0
        except BaseException as error:
            said.write_text(f"{type(error).__name__}: {error}")
        finally:
            os._exit(code)

    def _prepare_reading(self, name, seed):
        question, work = self._prepare(name, seed)
        if question.look or self.made:  # it writes a file, and only one can do that
            raise NotOffered(question.ask)
        return question, work

    def look(self, question, written, path):
        """Read what another reader has written, and keep that as its answer."""
        answers.save(path, self.questions[question].look(self.reader, written))
        return {}

    def vary(self, seed, folder):
        """Write a file that the family's varied.py draws. Tells what it is, and for which questions it can stand in."""
        path, about, questions = families.module(self.family, "varied").write(Path(folder), random.Random(seed))
        return {"path": str(path), "about": about, "questions": questions}

    def plan(self, path, seed):
        """What sweep.py can ask about a file, as the family's plan.py says."""
        return {"questions": list(families.module(self.family, "plan").questions(path, random.Random(seed)))}

    def answer_planned(self, question, file, path):
        """Answer a question that is not one of questions.py but comes from there."""
        given, opened = question.get("given", {}), question.get("opened")

        def whole(draw):
            path = draw.file("file")
            return ({} if opened else {"paths": [path]} if question.get("several") else {"path": path}) | given

        first = opened and (opened[0], lambda draw: {"path": draw.file("file")} | opened[1])
        self.questions[PLANNED] = Question(PLANNED, "", question["ask"], whole, first, files=("file",))
        return self.answer(PLANNED, 0, path, {"file": file})

    def time(self, question, seeds, turn=None):
        """Seconds and seconds of all processors for one call with each seed. Preparations are told apart.

        A question for one thread gets one core, or a library that starts more threads would win with them. `turn` says
        which core, the same for all readers. None is for the first call, with all cores: a library that counts them
        when it starts its threads would keep a single one for the questions about several.
        """
        one = turn is not None and self.questions[question].threads == 1
        _settle({self.cores[turn % len(self.cores)]} if one else set(self.cores))
        times, cpu, prepared = [], [], 0
        gc.collect()
        gc.disable()
        try:
            for seed in seeds:
                began = time.perf_counter()
                _, work = self._prepare(question, seed, timed=True)
                prepared += time.perf_counter() - began
                began, start = time.process_time(), time.perf_counter()
                got = work()
                times.append(time.perf_counter() - start)
                cpu.append(time.process_time() - began)
                del got, work
        finally:
            gc.enable()
        if self.questions[question].cold:
            self.reader.forget()  # a file that is mapped here would stay in the cache for the next reader
        return {"times": times, "cpu": cpu, "prepared": prepared}

    def close(self, question):
        self.opened.pop(question, None)
        self.warm.clear()
        self.reader.forget()  # a file that stays mapped here would never be cold for the others
        gc.collect()
        return {}

    def _prepare(self, name, seed, instead=(), timed=False):
        question = self.questions[name]
        if question.ask not in self.offered:
            raise NotOffered(question.ask)
        if self.threads != question.threads:
            self.reader.threads(question.threads)
            self.threads = question.threads

        def find(name):
            return Path(instead[name]) if name in instead else data.path(self.family, name)

        draw = Draw(find, self.folder, (name, seed))
        self.paths, self.made = draw.paths, draw.made
        first = []
        if question.cold:
            self.opened.pop(name, None)  # what a library keeps for an open file would not come from a cold disk
        if question.opened:
            if name not in self.opened:
                method, given = question.opened
                if method not in self.offered:
                    raise NotOffered(method)
                self.opened[name] = getattr(self.reader, method)(**given(draw))
            first = [self.opened[name]]
        method, given = getattr(self.reader, question.ask), self._take(question.given(draw))
        if question.cold:
            self.reader.forget()
            gc.collect()
            _cool(draw.paths, timed)
        elif timed:  # a cold question before this one has dropped them, and whoever comes first would pay for that
            for path in set(draw.paths) - self.warm:
                if not Path(path).is_relative_to(self.folder):
                    fill(path)
                    self.warm.add(path)
        for _ in range(question.before):
            method(*first, **given)
        return question, lambda: method(*first, **given)

    def _take(self, given):
        """The same with arrays as the library wants them."""
        if isinstance(given, dict):
            return {name: self._take(value) for name, value in given.items()}
        if isinstance(given, list) and given and (isinstance(given[0], dict) or type(given[0]).__name__ == "ndarray"):
            return [self._take(one) for one in given]
        if isinstance(given, Rows | Listed):
            if given not in self.rows:
                self.rows[given] = given.values.tolist() if isinstance(given, Listed) else self.reader.take_rows(given)
            return self.rows[given]
        return self.reader.take(given) if type(given).__module__ == "numpy" else given


def _cool(paths, timed, tries=8):
    """Get files out of the page cache. What was read ahead of the last call can still arrive from distant storage, and
    then it takes more than one try.
    """
    for again in range(tries):
        drop(paths)
        if not timed:  # for an answer it does not matter if others use the file as well
            return
        shares = {path: cached(path) for path in paths}
        if None in shares.values():
            raise RuntimeError(f"this system does not tell whether {paths[0]} is in the page cache")
        if not (warm := {path: share for path, share in shares.items() if share > 0.001}):
            return
        time.sleep(0.01 * 2**again)
    path, share = next(iter(warm.items()))
    raise RuntimeError(f"{share:.1%} of {path} stays in the page cache. Something may have it mapped")


def _settle(cores):
    """Let this process, with the threads that it already has, run on these cores only. Only Linux can do that."""
    if hasattr(os, "sched_setaffinity"):
        for thread in Path("/proc/self/task").iterdir():
            with contextlib.suppress(ProcessLookupError):  # it has ended
                os.sched_setaffinity(int(thread.name), cores)


def _free():
    """Bytes of memory that programs can still get. Only Linux tells."""
    try:
        return int(re.search(r"MemAvailable: +(\d+)", Path("/proc/meminfo").read_text())[1]) * 1024
    except OSError:
        return sys.maxsize


def _memory(name):
    found = re.search(rf"{name}:\s+(\d+) kB", Path("/proc/self/status").read_text())
    return int(found[1]) * 1024


def _reset_peak():
    """Let the kernel measure the peak of the memory anew. Returns what is in use now, or None where that fails."""
    gc.collect()
    with contextlib.suppress(AttributeError):  # what earlier answers left behind would hide what this one takes
        ctypes.CDLL(None).malloc_trim(0)
    with contextlib.suppress(OSError, TypeError):
        Path("/proc/self/clear_refs").write_text("5")
        return _memory("VmRSS")
    return None


def _obey(memory):
    """Keep to the limit, and end with the harness. A worker that is stopped would otherwise wait for ever."""
    if memory:
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    if sys.platform == "linux":
        PR_SET_PDEATHSIG = 1
        ctypes.CDLL(None).prctl(PR_SET_PDEATHSIG, signal.SIGKILL)


def main(family, name, folder, memory):
    # Libraries that print to the standard output must not disturb the answers.
    replies = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    _obey(int(memory))
    try:
        worker = Worker(family, name, folder)
        reply = {"ok": True, **worker.hello()}
    except Exception as error:
        traceback.print_exc()
        reply = {"error": f"{type(error).__name__}: {error}"}
    replies.write(json.dumps(reply) + "\n")
    for line in sys.stdin:
        request = json.loads(line)
        try:
            reply = {"ok": True, **getattr(worker, request.pop("do"))(**request)}
        except (NotOffered, NotImplementedError) as error:
            reply = {"not_offered": str(error)}
        except Exception as error:
            traceback.print_exc()
            reply = {"error": f"{type(error).__name__}: {error}"}
        replies.write(json.dumps(reply) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
