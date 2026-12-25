"""Give readers damaged copies of real files. They have to refuse them or answer, and must not crash, hang or take all
memory.

    io-harness damage FAMILY READER ... [--tries N] [--largest MB] [--keep FOLDER]

The damage is drawn with a seed, so the same try damages the same file in the same way, and it goes where it hurts: into
headers, sizes and indexes. A family can say where those are with `places(data)` in its damage.py. What the reader that
is the truth makes of the file is told too, but another answer is not a failure: nobody knows what a damaged file means.
"""

import random
import re
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from io_harness import answers, data
from io_harness import family as families
from io_harness.process import Died, Process

PATIENCE = 20  # seconds for an answer that otherwise takes a fraction of one
MEMORY = 12 << 30  # bytes of address space for a process, of which libraries such as PyTorch take several
ROOM = 1 << 30  # bytes that an answer may take beyond ten times those that it takes when the file is whole
FAILURES = ("crashed", "hung", "memory")
NUMBERS = (0, 1, 2, 0x7F, 0x80, 0xFF, 0x7FFF, 0xFFFF, 1 << 31, (1 << 31) - 1, (1 << 32) - 1, 1 << 62, (1 << 63) - 1, -1)


def damage(content, chance, places=()):
    """Another content, and what was done to it."""
    content, done = bytearray(content), []
    for _ in range(chance.choice((1, 1, 1, 2, 4, 16))):
        if not content:
            break
        at = _place(content, chance, places)
        kind = chance.choice(("bit", "byte", "number", "number", "digits", "digits", "zeros", "copy", "cut"))
        if kind == "bit":
            content[at] ^= 1 << chance.randrange(8)
        elif kind == "byte":
            content[at] = chance.randrange(256)
        elif kind == "number":
            size = chance.choice((1, 2, 4, 8))
            at -= at % size
            number = chance.choice((*NUMBERS, len(content), len(content) + 1)) % (1 << 8 * size)
            content[at : at + size] = number.to_bytes(size, chance.choice(("little", "big")))[: len(content) - at]
        elif kind == "digits":
            found = re.compile(rb"\d+").search(content, at, at + 4096)
            if not found:
                continue
            at, size = found.start(), len(found[0])
            text = chance.choice((b"0", b"-1", b"1", b"9" * size, b"1" + b"0" * (size - 1), found[0][1:] + b"7"))
            content[at : at + size] = text[:size].rjust(size)
        elif kind == "zeros":
            size = min(chance.choice((8, 512, 4096)), len(content) - at)
            content[at : at + size] = bytes(size)
        elif kind == "copy":
            start = chance.randrange(len(content))
            block = content[start : start + min(chance.choice((8, 80, 512, 4096)), len(content) - at)]
            content[at : at + len(block)] = block
        else:
            del content[at:]
        done.append(f"{kind} at {at}")
    return bytes(content), ", ".join(done)


def _place(content, chance, places):
    where = chance.random()
    if places and where < 0.6:
        first, last = chance.choice(places)
        return min(chance.randrange(first, max(last, first + 1)), len(content) - 1)
    return chance.randrange(min(4096, len(content)) if where < 0.8 else len(content))


def _copy(source, folder, chance, places):
    """The path of a damaged copy of a file, or of a folder in which one file is damaged, and what was done."""
    target = folder / f"damaged{source.suffix}"
    if source.is_file():
        content, done = damage(source.read_bytes(), chance, places(source))
        target.write_bytes(content)
        return target, done
    shutil.copytree(source, target)
    victim = chance.choice(sorted(file for file in target.rglob("*") if file.is_file() and file.stat().st_size))
    content, done = damage(victim.read_bytes(), chance, places(victim))
    victim.write_bytes(content)
    return target, f"{done} in {victim.relative_to(target)}"


def run(family, truth, competitors, questions, tries, jobs=1, keep=None, report=print):
    """[{question, reader, try, verdict, detail, damage}, ...], where the verdict is "refused", "same", "another" or
    "alone" for an answer that is that of the truth, another one, or given where the truth has none, or one of FAILURES.
    """
    with ThreadPoolExecutor(jobs) as pool:
        parts = [
            pool.submit(_run, family, truth, competitors, questions, range(i, tries, jobs), keep, report)
            for i in range(jobs)
        ]
        return [entry for part in parts for entry in part.result()]


def suited(family, questions, largest):
    """The questions about one file that is not larger than so many bytes, without those that need the disk to be cold,
    or that only differ in the number of threads.
    """

    def size(name):
        path = data.path(family, name)
        return sum(file.stat().st_size for file in path.rglob("*")) if path.is_dir() else path.stat().st_size

    def fits(question):
        is_other = question.cold or question.look or len(question.files) != 1
        return not is_other and size(question.files[0]) <= largest

    return [question for question in questions if fits(question)]


def _places(family):
    if not (families.folder(family) / "damage.py").exists():
        return lambda path: ()
    find, known = families.module(family, "damage").places, {}

    def places(path):
        key = path.name, path.stat().st_size
        if key not in known:
            known[key] = find(path.read_bytes())
        return known[key]

    return places


def _agree(one, other, rule):
    """Whether two results of `_ask` are the same answer."""
    return one[0] == other[0] == "answered" and not answers.difference(one[2], other[2], rule)


def _run(family, truth, competitors, questions, tries, keep, report):
    found, places = [], _places(family)
    with tempfile.TemporaryDirectory(prefix="io-harness-") as folder:
        folder = Path(folder)
        processes = [Process(family, one, folder, PATIENCE, MEMORY) for one in (truth, *competitors)]
        try:
            usual = {}
            for number in tries:
                chance = random.Random(number)
                question = chance.choice(questions)
                (name,) = question.files
                place = folder / str(number)
                place.mkdir()
                path, done = _copy(data.path(family, name), place, chance, places)
                expected = None
                for process in processes:
                    key = process.competitor.name, question.name
                    if key not in usual:
                        usual[key] = _ask(process, question, folder / "whole.npz", {})
                    if usual[key][0] == "not offered":
                        continue
                    verdict, detail, answer, peak = _ask(process, question, folder / "answer.npz", {name: str(path)})
                    if process is processes[0]:
                        expected = answer
                        continue
                    if verdict == "answered":
                        if peak and peak > 10 * (usual[key][3] or 0) + ROOM:
                            verdict, detail = "memory", f"{peak / 1e9:.1f} GB"
                        elif expected is None:
                            verdict = "alone"
                        elif not _agree(usual[truth.name, question.name], usual[key], question.rule):
                            continue  # not even about the whole file, which is for `parity` to tell
                        else:
                            detail = answers.difference(expected, answer, question.rule) or ""
                            verdict = "another" if detail else "same"
                    entry = {"question": question.name, "reader": process.competitor.name, "try": number}
                    found.append(entry | {"verdict": verdict, "detail": detail, "damage": done})
                    if verdict in FAILURES:
                        report(f"{process.competitor.name}: {verdict}: try {number}, {question.name}: {detail}. {done}")
                        if keep:
                            _keep(path, keep, f"{Path(family).name}-{number}{path.suffix}")
                shutil.rmtree(place)
        finally:
            for process in processes:
                process.end()
    return found


def _keep(path, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / name).exists():
        (shutil.copytree if path.is_dir() else shutil.copyfile)(path, folder / name)


def _ask(process, question, path, instead):
    """(verdict, detail, answer, peak of the memory)"""
    path.unlink(missing_ok=True)
    try:
        reply = process.ask("answer", question=question.name, seed=0, path=str(path), instead=instead)
    except Died as death:
        return "hung" if "no answer" in str(death) else "crashed", str(death), None, None
    if "not_offered" in reply:
        return "not offered", "", None, None
    if "error" in reply:
        return "refused", reply["error"], None, None
    return "answered", "", answers.load(path), reply.get("peak")
