"""The real files behind the questions: where they lie, where they come from, and whether they are still the same.

`data.toml` in the folder of a family lists them. They are looked up below $IO_HARNESS_DATA, by default
~/.cache/io-harness, in a folder for each family. The fields of an entry:

name     how questions refer to the file
path     where it lies below the folder of the family
address  where it comes from. https only
link     the address answers with JSON, and this field of it holds the link to the file
size     bytes that are kept. When the archive's file is longer, only its first `size` bytes are fetched
whole    the length of the archive's file, when only a part is kept
sha256   of what is kept
unpack   the download is a tar or zip archive, and `path` a folder with its content, or with that of the folder
         `inside` it
large    it has some GB, so it is fetched only with --large or by its name, and questions about it wait until then
make     instead of an address: the function of the family's `make.py` that writes the file, from the files in `of`
tests    what a careless reader gets wrong here
"""

import argparse
import contextlib
import fcntl
import hashlib
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import tomllib
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from io_harness import family as families

CHUNK = 1 << 20
TRIES = 4


@dataclass(frozen=True)
class File:
    family: str
    name: str
    path: str
    tests: str
    address: str | None = None
    size: int | None = None
    sha256: str | None = None
    link: str | None = None
    whole: int | None = None
    unpack: bool = False
    inside: str = "."
    large: bool = False
    make: str | None = None
    of: tuple = ()

    @property
    def local(self):
        return folder() / Path(self.family).name / self.path

    @property
    def is_here(self):
        """Whether the file is there in full. Only `check` reads its content."""
        if self.make or self.unpack:
            return self.local.exists()
        return self.local.is_file() and self.local.stat().st_size == self.size


def folder():
    return Path(os.environ.get("IO_HARNESS_DATA") or Path.home() / ".cache/io-harness")


def files(family, names=None):
    """The files of a family with these names, or all of them."""
    listed = tomllib.loads((families.folder(family) / "data.toml").read_text()).get("file", [])
    known = {entry["name"]: File(family, **{**entry, "of": tuple(entry.get("of", ()))}) for entry in listed}
    if unknown := sorted(set(names or ()) - set(known)):
        raise KeyError(f"not among the files of {family}: {', '.join(unknown)}")
    return [known[name] for name in (known if names is None else names)]


def path(family, name):
    (file,) = files(family, [name])
    if not file.is_here:
        raise FileNotFoundError(f"{name} is missing, `io-harness data fetch {family} {name}` gets it")
    return file.local


def check(file):
    """Raise an error unless the local copy has the right content."""
    if not file.is_here:
        raise FileNotFoundError(f"it is not at {file.local}")
    if not (file.make or file.unpack) and _sha256(file.local) != file.sha256:
        raise OSError(f"{file.local} is not the file that data.toml describes")


def fetch(file):
    """Download or make a file unless it is there. An interrupted download goes on where it stopped."""
    if file.is_here:
        return
    file.local.parent.mkdir(parents=True, exist_ok=True)
    with open(folder() / f".{Path(file.family).name}-{file.name}.lock".replace("/", "_"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if file.is_here:  # another process fetched it while this one waited
            return
        part = file.local.with_name(file.local.name + ".part")
        if file.make:
            for source in files(file.family, file.of):
                fetch(source)
            _make(file, part)
        else:
            _download(file, part)
            if file.sha256 is None:
                raise OSError(
                    f"data.toml has no hash for it. Of what came it is {_sha256(part)}, {part.stat().st_size}"
                )
            if (found := _sha256(part)) != file.sha256:
                part.unlink()
                raise OSError(f"{file.address} does not send the file that data.toml describes, but {found}")
            if file.unpack:
                (_unpack(part) / file.inside).replace(file.local)
                shutil.rmtree(part.with_name(part.name + ".d"), ignore_errors=True)
                return
        part.replace(file.local)


def _make(file, part):
    """Let the function of the family write it, in the environment that readers.toml names for that."""
    from io_harness import environments

    python = environments.for_making(file.family)
    sources = [str(source.local) for source in files(file.family, file.of)]
    run = "import sys; from io_harness import family; name, make, *paths = sys.argv[1:]; "
    run += "getattr(family.module(name, 'make'), make)(*paths)"
    command = [python, "-P", "-c", run, file.family, file.make, str(part), *sources]
    done = subprocess.run(command, env=environments.variables(), stderr=subprocess.PIPE, text=True)
    if done.returncode:
        raise OSError(f"{file.make} failed: {done.stderr.strip().rpartition(chr(10))[2]}")


def _unpack(archive):
    """The folder with the content of an archive. When everything in it is in one folder, it is that folder. What
    macOS adds to archives does not count.
    """
    target = archive.with_name(archive.name + ".d")
    shutil.rmtree(target, ignore_errors=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as pack:
            pack.extractall(target)
    else:
        with tarfile.open(archive) as pack:
            pack.extractall(target, filter="data")
    archive.unlink()
    inside = [one for one in target.iterdir() if one.name not in ("__MACOSX", ".DS_Store")]
    return inside[0] if len(inside) == 1 and inside[0].is_dir() else target


def _download(file, part):
    """Append what is missing to `part`, and try again when the connection breaks or the server is in trouble."""
    for left in reversed(range(TRIES)):
        try:
            return _append(file, part)
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError) as error:
            refused = isinstance(error, urllib.error.HTTPError) and error.code < 500
            if refused or not left:
                raise
            time.sleep(2 ** (TRIES - left))


def _append(file, part):
    have = part.stat().st_size if part.exists() else 0
    if file.size and have >= file.size:
        return
    address = file.address
    if file.link:
        with _open(address) as answer:
            address = json.load(answer)[file.link]
    with _open(address, f"bytes={have}-{file.size - 1 if file.size else ''}" if have or file.size else None) as answer:
        if answer.status == 206:
            sent = re.fullmatch(r"bytes (\d+)-\d+/(\d+|\*)", answer.headers.get("Content-Range", ""))
            if not sent or int(sent[1]) != have:
                raise OSError(f"asked for the bytes from {have}, got {sent and sent[0]}")
            if file.size and sent[2] not in ("*", str(file.whole or file.size)):
                raise OSError(f"the archive's file has {sent[2]} bytes now, and not {file.whole or file.size}")
        else:  # the server knows no ranges and sends everything from the start
            have = 0
        with open(part, "r+b" if have else "wb") as out:
            out.seek(have)
            left = file.size - have if file.size else sys.maxsize
            while left and (piece := answer.read(min(CHUNK, left))):
                left -= out.write(piece)
    if file.size and left:
        raise ConnectionError(f"the connection ended {left} bytes before the end")


def _open(address, byte_range=None):
    if not address.startswith("https://"):
        raise ValueError(f"not an https address: {address}")
    headers = {"User-Agent": "io-harness", "Accept-Encoding": "identity"}
    if byte_range:
        headers["Range"] = byte_range
    return urllib.request.urlopen(urllib.request.Request(address, headers=headers), timeout=60)


def _sha256(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main(arguments=None):
    """`io-harness data list|fetch|check FAMILY [NAME ...]`. Returns the exit status."""
    parser = argparse.ArgumentParser(prog="io-harness data", description="The real files behind the questions.")
    parser.add_argument("action", choices=("list", "fetch", "check"))
    parser.add_argument("family")
    parser.add_argument("name", nargs="*", help="only these files")
    parser.add_argument("--large", action="store_true", help="also those with several GB")
    asked = parser.parse_args(arguments)
    try:
        chosen = files(asked.family, asked.name or None)
        if asked.action != "list" and not asked.name:
            chosen = [file for file in chosen if asked.large or not file.large]
    except KeyError as error:
        parser.error(error.args[0])

    def act(file):
        try:
            if asked.action == "list":
                return "here" if file.is_here else "missing", file.tests
            {"fetch": fetch, "check": check}[asked.action](file)
            return "ok", file.tests
        except (OSError, ValueError, KeyError, http.client.HTTPException, ImportError) as error:
            return "FAILED", f"{type(error).__name__}: {error}"

    # Archives are asked side by side, but each of them for one file at a time.
    hosts = {}
    for file in chosen:
        hosts.setdefault(urlsplit(file.address).netloc if file.address else "", []).append(file)
    made, results = hosts.pop("", []), {}

    def act_on(several):
        for file in several:
            results[file.name] = act(file)
            with contextlib.suppress(OSError):
                size = file.size or (file.local.stat().st_size if file.is_here else 0)
                state, about = results[file.name]
                print(f"{file.name:24}{size / 1e6:9.1f} MB  {state:8}{about}", flush=True)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(act_on, hosts.values()))
    act_on(made)
    return int(any(state == "FAILED" for state, _ in results.values()))
