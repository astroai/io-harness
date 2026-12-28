"""The other end of worker.py: ask a reader in its own process, and survive when it crashes or hangs."""

import contextlib
import json
import os
import selectors
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path

from io_harness import environments


class Died(Exception):
    """The process of a reader ended or had to be stopped."""


class Process:
    """A reader in its own process, which is started when it is needed. It is stopped while nobody asks it, so that its
    threads cannot disturb the others. It gets `patience` seconds for a reply, and `memory` bytes of address space, or
    as much as there is.
    """

    def __init__(self, family, competitor, folder, patience=300, memory=0):
        self.family, self.competitor, self.patience, self.memory = family, competitor, patience, memory
        self.folder = Path(tempfile.mkdtemp(prefix=f"{competitor.name}-", dir=folder))
        self.log = self.folder / "log"
        self.about = None
        self._process = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.end()
        shutil.rmtree(self.folder, ignore_errors=True)

    def ask(self, do, patience=None, **request):
        """The reply of the worker, a dictionary with `ok`, `not_offered` or `error`. Raises Died."""
        if not self._process:
            self.start()
        self._signal(signal.SIGCONT)
        try:
            self._process.stdin.write(json.dumps({"do": do, **request}).encode() + b"\n")
            self._process.stdin.flush()
        except BrokenPipeError:
            raise self._death() from None
        reply = self._reply(patience or self.patience)
        self._signal(signal.SIGSTOP)
        return reply

    def start(self):
        """Start the process, or a new one after the last one has died. Raises ValueError when that is impossible."""
        command = [self.competitor.python, "-P", "-m", "io_harness.worker"]
        with open(self.log, "ab") as log:
            self._process = subprocess.Popen(
                [*command, self.family, self.competitor.reader, str(self.folder), str(self.memory)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                cwd=self.folder,
                env=environments.variables(),
                start_new_session=True,
            )
        self.about = self._reply(self.patience)
        if "error" in self.about:
            self.end()
            raise ValueError(f"{self.competitor.name} does not start: {self.about['error']}")
        self._signal(signal.SIGSTOP)

    def _reply(self, patience):
        with selectors.DefaultSelector() as ready:
            ready.register(self._process.stdout, selectors.EVENT_READ)
            if not ready.select(patience):
                self.end()
                raise Died(f"no answer in {patience} s")
        if line := self._process.stdout.readline():
            return json.loads(line)
        raise self._death()

    def _death(self):
        code = self._process.wait()
        self._process = None
        if code < 0:
            return Died(f"crashed with {signal.Signals(-code).name}")
        # For instance a panic of a library in Rust, which is no Exception for Python. The last line says what it was.
        last = self.log.read_text(errors="replace").strip().rpartition("\n")[2]
        return Died(f"ended with status {code}" + (f": {last[:300]}" if last else ""))

    def _signal(self, number):
        """To the worker and to what it has started."""
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self._process.pid, number)

    def end(self):
        if self._process:
            self._signal(signal.SIGKILL)
            self._process.wait()
            for pipe in self._process.stdin, self._process.stdout:
                with contextlib.suppress(BrokenPipeError):
                    pipe.close()
            self._process = None
