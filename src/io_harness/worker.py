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
import re
import resource
import signal
import sys
import time
import traceback
from pathlib import Path

from io_harness import answers, data, reader
from io_harness import family as families
from io_harness.question import Draw, NotOffered, cached, drop


class Worker:
    def __init__(self, family, name, folder):
        self.family, self.folder = family, Path(folder)
        self.reader = reader.load(family, name)
        self.offered = reader.offers(self.reader, family)
        self.questions = {q.name: q for q in families.module(family, "questions").questions()}
        self.opened = {}
        self.threads = None

    def hello(self):
        return {"versions": self.reader.versions(), "offers": self.offered}

    def answer(self, question, seed, path, instead=None):
        """Answer once and keep the answer in a file. Also tells how much memory it took at most. `instead` says which
        other files to take, {name: path}.
        """
        if instead:
            self.opened.pop(question, None)
        question, work = self._prepare(question, seed, instead or {})
        if question.ask in self.reader.silent:
            raise NotOffered(question.ask)
        before = _reset_peak()
        start = time.perf_counter()
        got = work()
        seconds = time.perf_counter() - start
        peak = _memory("VmHWM") - before if before is not None else None
        if question.look:  # the answer is the path of a file, which the truth reader will look at
            return {"seconds": seconds, "peak": peak, "written": str(got)}
        answers.save(path, self.reader.finish(question.ask, got))
        return {"seconds": seconds, "peak": peak}

    def look(self, question, written, path):
        """Read what another reader has written, and keep that as its answer."""
        answers.save(path, self.questions[question].look(self.reader, written))
        return {}

    def time(self, question, seeds):
        """Seconds and seconds of all processors for one call with each seed. Preparations do not count."""
        times, cpu = [], []
        gc.collect()
        gc.disable()
        try:
            for seed in seeds:
                _, work = self._prepare(question, seed, timed=True)
                began, start = time.process_time(), time.perf_counter()
                got = work()
                times.append(time.perf_counter() - start)
                cpu.append(time.process_time() - began)
                del got, work
        finally:
            gc.enable()
        if self.questions[question].cold:
            self.reader.forget()  # a file that is mapped here would stay in the cache for the next reader
        return {"times": times, "cpu": cpu}

    def close(self, question):
        self.opened.pop(question, None)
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
        first = []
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
            drop(draw.paths)
            for path in draw.paths if timed else ():  # for an answer it does not matter if others use the file as well
                if (share := cached(path)) is None:
                    raise RuntimeError(f"this system does not tell whether {path} is in the page cache")
                if share:
                    raise RuntimeError(f"{share:.1%} of {path} stays in the page cache. Something may have it mapped")
        return question, lambda: method(*first, **given)

    def _take(self, given):
        """The same with arrays as the library wants them."""
        if isinstance(given, dict):
            return {name: self._take(value) for name, value in given.items()}
        return self.reader.take(given) if type(given).__module__ == "numpy" else given


def _memory(name):
    found = re.search(rf"{name}:\s+(\d+) kB", Path("/proc/self/status").read_text())
    return int(found[1]) * 1024


def _reset_peak():
    """Let the kernel measure the peak of the memory anew. Returns what is in use now, or None where that fails."""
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
