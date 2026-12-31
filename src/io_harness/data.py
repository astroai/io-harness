"""The real files behind the questions: where they lie, where they come from, and whether they are still the same.

`data.toml` in the folder of a family lists them. They are looked up below $IO_HARNESS_DATA, by default
~/.cache/io-harness, in a folder for each family. The fields of an entry:

name     how questions refer to the file
path     where it lies below the folder of the family
address  where it comes from. https only, or http where an archive has nothing else and there is a `sha256`
link     the address answers with JSON, and this field of it holds the link to the file
size     bytes that are kept. When the archive's file is longer, only its first `size` bytes are fetched
whole    the length of the archive's file, when only a part is kept
sha256   of what is kept
unpack   the download is a tar or zip archive, and `path` a folder with its content, or with that of the folder
         `inside` it
parts    the address is a folder, and these files of it are kept, such as the chunks of an array: "t/{0..47}.0.0" are
         48 of them. Their size is that of all together, and their hash that of the list of their names and hashes
large    it has some GB, so it is fetched only with --large or by its name, and questions about it wait until then
make     instead of an address: the function of the family's `make.py` that writes the file, from the files in `of`
material  true for what others are made of and nobody can read by itself
tests    what a careless reader gets wrong here
"""

import argparse
import contextlib
import dataclasses
import fcntl
import hashlib
import http.client
import itertools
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
from urllib.parse import quote, urlsplit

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
    parts: tuple = ()
    large: bool = False
    make: str | None = None
    of: tuple = ()
    material: bool = False
    listed: str = "data.toml"  # where it and those that it is made of are

    @property
    def local(self):
        return folder() / Path(self.family).name / self.path

    @property
    def is_here(self):
        """Whether the file is there in full. Only `check` reads its content."""
        if self.make or self.unpack or self.parts:
            return self.local.exists()
        return self.local.is_file() and self.local.stat().st_size == self.size


def folder():
    return Path(os.environ.get("IO_HARNESS_DATA") or Path.home() / ".cache/io-harness")


def files(family, names=None, listed="data.toml"):
    """The files of a family with these names, or all of them. `listed` is "more.toml" for those of sweep.py."""
    entries = tomllib.loads((families.folder(family) / listed).read_text()).get("file", [])

    def one(entry):
        entry = {key: tuple(value) if key in ("of", "parts") else value for key, value in entry.items()}
        return File(family, listed=listed, **entry)

    known = {entry["name"]: one(entry) for entry in entries}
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
    if not (file.make or file.unpack) and _hash(file, file.local) != file.sha256:
        raise OSError(f"{file.local} is not the file that data.toml describes")


def remove(file):
    """Delete the local copy."""
    shutil.rmtree(file.local) if file.local.is_dir() else file.local.unlink()


def add(family, name, address, tests, listed="more.toml", **more):
    """Fetch a file that no list has yet, and write its size and hash into the list. Returns the new entry."""
    path = families.folder(family) / listed
    if path.exists() and name in {file.name for file in files(family, listed=listed)}:
        raise ValueError(f"{listed} has a file {name} already")
    file = File(family, name, more.pop("path", None) or f"more/{Path(urlsplit(address).path).name}", tests, address)
    file = dataclasses.replace(file, **{key: value for key, value in more.items() if value})
    file.local.parent.mkdir(parents=True, exist_ok=True)
    part = file.local.with_name(file.local.name + ".part")
    (_download_parts if file.parts else _download)(file, part)
    kept = file.size or _size(part)
    file = dataclasses.replace(file, size=kept, sha256=_hash(file, part))
    if file.unpack:
        (_unpack(part) / file.inside).replace(file.local)
        shutil.rmtree(part.with_name(part.name + ".d"), ignore_errors=True)
    else:
        part.replace(file.local)
    fields = ("name", "path", "address", "link", "size", "whole", "sha256", "unpack", "inside", "parts", "tests")
    defaults = File(family, name, "", "")
    said = {key: getattr(file, key) for key in fields if getattr(file, key) != getattr(defaults, key) or key == "tests"}
    said = {key: list(value) if isinstance(value, tuple) else value for key, value in said.items()}
    said = {"name": name} | said
    lines = [f"{key} = {json.dumps(value, ensure_ascii=False)}" for key, value in said.items()]
    entry = "\n".join(["[[file]]", *lines, ""])
    with open(path, "a") as out:
        fcntl.flock(out, fcntl.LOCK_EX)
        out.write(("\n" if out.tell() else "") + entry)
    return entry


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
            for source in files(file.family, file.of, file.listed):
                fetch(source)
            _make(file, part)
        else:
            (_download_parts if file.parts else _download)(file, part)
            if file.sha256 is None:
                raise OSError(f"data.toml has no hash for it. Of what came it is {_hash(file, part)}, {_size(part)}")
            if (found := _hash(file, part)) != file.sha256:
                shutil.rmtree(part) if file.parts else part.unlink()
                raise OSError(f"{file.address} does not send the file that data.toml describes, but {found}")
            if file.unpack:
                (_unpack(part) / file.inside).replace(file.local)
                shutil.rmtree(part.with_name(part.name + ".d"), ignore_errors=True)
                return
        part.replace(file.local)


def _make(file, part):
    """Let the function of the family write it, in the environment that readers.toml names for that."""
    from io_harness import environments

    if part.is_dir():  # what is left of a time when it failed
        shutil.rmtree(part)
    part.unlink(missing_ok=True)
    python = environments.for_making(file.family)
    sources = [str(source.local) for source in files(file.family, file.of, file.listed)]
    run = "import sys; from io_harness import family; name, make, *paths = sys.argv[1:]; "
    run += "getattr(family.module(name, 'make'), make)(*paths)"
    command = [python, "-P", "-c", run, file.family, file.make, str(part), *sources]
    done = subprocess.run(command, env=environments.variables(), capture_output=True, text=True)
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


def _download_parts(file, part):
    """Those that are there already are whole, because they get their names last."""

    def get(name):
        path = part / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            new = path.with_name(f"{path.name}.new")
            new.unlink(missing_ok=True)  # nobody knows how long it has to be
            _download(dataclasses.replace(file, address=f"{file.address}/{quote(name)}", size=None, parts=()), new)
            new.replace(path)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(get, names(file.parts)))


def names(patterns):
    """The names that patterns such as "t/{0..47}.0" stand for."""
    found = []
    for pattern in patterns:
        texts = re.split(r"\{(\d+)\.\.(\d+)\}", pattern)
        ranges = [range(int(first), int(last) + 1) for first, last in zip(texts[1::3], texts[2::3], strict=True)]
        for numbers in itertools.product(*ranges):
            found.append(texts[0] + "".join(f"{n}{text}" for n, text in zip(numbers, texts[3::3], strict=True)))
    return found


def _download(file, part):
    """Append what is missing to `part`, and try again when the connection breaks or the server is in trouble."""
    for left in reversed(range(TRIES)):
        try:
            return _append(file, part)
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError) as error:
            status = error.code if isinstance(error, urllib.error.HTTPError) else 500
            if (status < 500 and status != 429) or not left:
                raise
            later = error.headers.get("Retry-After", "") if status == 429 else ""  # some archives count the requests
            time.sleep(min(int(later), 300) if later.isdecimal() else 2 ** (TRIES - left))


def _append(file, part):
    have = part.stat().st_size if part.exists() else 0
    if file.size and have >= file.size:
        return
    address = _allowed(file, file.address)
    if file.link:
        with _open(address) as answer:
            address = json.load(answer)[file.link]
    wanted = f"bytes={have}-{file.size - 1 if file.size else ''}" if have or file.size else None
    with _open(_allowed(file, address), wanted) as answer:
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


def _allowed(file, address):
    if not address.startswith("https://") and not (file.sha256 and address.startswith("http://")):
        raise ValueError(f"not an https address, and no hash that could tell whether it is the file: {address}")
    return address


def _open(address, byte_range=None):
    headers = {"User-Agent": "io-harness", "Accept-Encoding": "identity"}
    if byte_range:
        headers["Range"] = byte_range
    return urllib.request.urlopen(urllib.request.Request(address, headers=headers), timeout=60)


def _hash(file, path):
    if not file.parts:
        return _sha256(path)
    with ThreadPoolExecutor(4) as pool:
        some = sorted(names(file.parts))
        hashes = pool.map(_sha256, [path / name for name in some])
        text = "".join(f"{name} {one}\n" for name, one in zip(some, hashes, strict=True))
    return hashlib.sha256(text.encode()).hexdigest()


def _size(path):
    return sum(one.stat().st_size for one in path.rglob("*") if one.is_file()) if path.is_dir() else path.stat().st_size


def _sha256(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _main_add(arguments):
    parser = argparse.ArgumentParser(prog="io-harness data add", description="Write a new file into more.toml.")
    for name, about in (
        ("family", None),
        ("name", "how reports call it"),
        ("address", "https only"),
        ("tests", "what it has that others do not"),
    ):
        parser.add_argument(name, help=about)
    parser.add_argument("--path", help="where to keep it, by default more/ and the last part of the address")
    parser.add_argument("--size", type=int, help="keep only so many bytes from the beginning")
    parser.add_argument("--whole", type=int, help="with --size, how long the file is")
    parser.add_argument("--link", help="the address answers with JSON, whose field with this name has the link")
    parser.add_argument("--unpack", action="store_true", help="it is a tar or zip archive")
    parser.add_argument("--inside", help="with --unpack, the folder in it that is wanted")
    parser.add_argument("--parts", nargs="+", type=str, help="only these files of a folder")
    asked = vars(parser.parse_args(arguments))
    asked["parts"] = tuple(asked["parts"] or ())
    print(add(**asked))
    return 0


def main(arguments=None):
    """`io-harness data list|fetch|check FAMILY [NAME ...]`, or `io-harness data add`. Returns the exit status."""
    arguments = sys.argv[2:] if arguments is None else arguments
    if arguments[:1] == ["add"]:
        return _main_add(arguments[1:])
    parser = argparse.ArgumentParser(prog="io-harness data", description="The real files behind the questions.")
    parser.add_argument("action", choices=("list", "fetch", "check"))
    parser.add_argument("family")
    parser.add_argument("name", nargs="*", help="only these files")
    parser.add_argument("--large", action="store_true", help="also those with several GB")
    parser.add_argument("--more", action="store_true", help="those of more.toml, which `sweep` reads")
    asked = parser.parse_args(arguments)
    try:
        chosen = files(asked.family, asked.name or None, "more.toml" if asked.more else "data.toml")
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
                size = file.size or (_size(file.local) if file.is_here else 0)
                state, about = results[file.name]
                print(f"{file.name:24}{size / 1e6:9.1f} MB  {state:8}{about}", flush=True)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(act_on, hosts.values()))
    act_on(made)
    return int(any(state == "FAILED" for state, _ in results.values()))
