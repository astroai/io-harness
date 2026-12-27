"""A server for the files of the data folder, as far away, as slow and as unreliable as a question wants it.

    python -m io_harness.server

It says on its standard output which port it has, and ends when its standard input does. An address is

    http://127.0.0.1:PORT/WAY/N/PATH

with a name from WAYS and any number N, so that every call can ask for an address that nobody has asked for before. The
same serves as S3, with WAY as the bucket, because reading an object is the same request there.

Only what a client on one connection sees of a distance is imitated: each new connection and each request waits for the
time that a signal takes there and back, and all connections together get no more than so many bytes in a second.
"""

import contextlib
import email.utils
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
from collections import Counter
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from io_harness import data

PIECE = 1 << 17


@dataclass(frozen=True)
class Way:
    """How a server behaves. The troubles happen to the first `times` requests for the content of an address."""

    wait: float = 0  # seconds for a signal there and back
    rate: float = float("inf")  # bytes in a second
    ranges: bool = True  # whether a part of a file can be had
    times: int = 0
    status: int = 0  # refuse with it
    after: int | None = None  # break the connection after so many bytes
    says_length: bool = True


WAYS = {
    "near": Way(wait=0.001, rate=1e9),  # in the same building
    "far": Way(wait=0.03, rate=1e8),  # on the other side of a continent
    "plain": Way(),
    "whole": Way(ranges=False),
    "busy": Way(times=1, status=503),
    "limited": Way(times=1, status=429),
    "failing": Way(times=1, status=500),
    "breaking": Way(times=1, after=100_000),
    "silent": Way(ranges=False, says_length=False),  # about how long the file is
}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version, sys_version = "io-harness", ""

    def setup(self):
        super().setup()
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.is_new = True

    def log_message(self, *_):
        pass

    def do_HEAD(self):
        self._serve(with_content=False)

    def do_GET(self):
        self._serve(with_content=True)

    def _serve(self, with_content):
        path = urllib.parse.unquote(urllib.parse.urlsplit(self.path).path)
        name, _, rest = path.lstrip("/").partition("/")
        file = data.folder() / rest.partition("/")[2]
        way = WAYS.get(name)
        if way is None or ".." in file.parts or not file.is_file():
            return self._refuse(404)
        time.sleep(way.wait * (2 if self.is_new else 1))
        self.is_new = False
        in_trouble = with_content and self.server.count(path) <= way.times
        if in_trouble and way.status:
            return self._refuse(way.status)
        about = file.stat()
        tag, size = f'"{about.st_mtime_ns:x}-{about.st_size:x}"', about.st_size
        if self.headers.get("If-None-Match") == tag:
            return self._refuse(304)
        if (wanted := self.headers.get("If-Match")) and tag not in wanted and wanted != "*":
            return self._refuse(412)
        start, stop = 0, size
        is_part = way.ranges and self.headers.get("If-Range", tag) == tag
        asked = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", "")) if is_part else None
        if asked and any(asked.groups()):
            first, last = asked.groups()
            start = int(first) if first else max(0, size - int(last))
            stop = min(size, int(last) + 1) if first and last else size
            if start >= stop:
                return self._refuse(416, {"Content-Range": f"bytes */{size}"})
        self.send_response(206 if asked else 200)
        if asked:
            self.send_header("Content-Range", f"bytes {start}-{stop - 1}/{size}")
        if way.says_length:
            self.send_header("Content-Length", str(stop - start))
        else:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.send_header("Accept-Ranges", "bytes" if way.ranges else "none")
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("ETag", tag)
        self.send_header("Last-Modified", email.utils.formatdate(about.st_mtime, usegmt=True))
        self.end_headers()
        if with_content:
            if in_trouble and way.after is not None and stop - start > way.after:
                stop, self.close_connection = start + way.after, True
            self._send(file, start, stop, way.rate)

    def _refuse(self, status, more=()):
        self.send_response(status)
        for name, value in dict(more).items():
            self.send_header(name, value)
        if status in (429, 503):
            self.send_header("Retry-After", "0")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _send(self, path, start, stop, rate):
        self.wfile.flush()
        with open(path, "rb") as file, contextlib.suppress(ConnectionError):
            while start < stop:
                n = min(PIECE, stop - start)
                self.server.take_turn(n / rate)
                self.connection.sendfile(file, start, n)
                start += n


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 256

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.lock, self.counts, self.free = threading.Lock(), Counter(), 0

    def count(self, address):
        """How often the content of an address was asked for, this time included."""
        with self.lock:
            self.counts[address] += 1
            return self.counts[address]

    def take_turn(self, seconds):
        """Wait until the line has been free for so long. All connections share it."""
        if not seconds:
            return
        with self.lock:
            self.free = max(self.free, time.monotonic()) + seconds
            until = self.free
        if (left := until - time.monotonic()) > 0:
            time.sleep(left)

    def handle_error(self, *_):
        """A client that goes away is no news."""


_running = {}


def address():
    """That of a server in another process, which is started when somebody first asks for it."""
    if os.getpid() not in _running:
        path = str(Path(__file__).parents[1])  # of this package, which need not be installed
        more = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "text": True}
        more["env"] = os.environ | {"PYTHONPATH": path}
        process = subprocess.Popen([sys.executable, "-P", "-m", "io_harness.server"], **more)
        _running[os.getpid()] = process, f"http://127.0.0.1:{int(process.stdout.readline())}"
    return _running[os.getpid()][1]


def local(url):
    """The path of the file that an address is for."""
    parts = urllib.parse.urlsplit(url)
    path = parts.path if parts.scheme == "http" else f"/{parts.netloc}{parts.path}"
    _, _, _, name = urllib.parse.unquote(path).split("/", 3)
    return str(data.folder() / name)


def main():
    if hasattr(os, "sched_setaffinity"):  # the clients may be kept on one core, but not their server
        os.sched_setaffinity(0, range(os.cpu_count()))
    server = Server()
    print(server.server_port, flush=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    sys.stdin.read()


if __name__ == "__main__":
    main()
