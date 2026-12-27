"""Give readers damaged copies of real files. They have to refuse them or answer, and must not crash, hang or take all
memory.

    io-harness damage FAMILY READER ... [--tries N] [--largest MB] [--keep FOLDER] [--live]

The damage is drawn with a seed, so the same try damages the same file in the same way, and it goes where it hurts: into
headers, sizes and indexes. A family can say where those are with `places(data)` in its damage.py. What the reader that
is the truth makes of the file is told too, but another answer is not a failure: nobody knows what a damaged file means.

With --live the files are whole when a reader opens them, and change afterwards: another program cuts them off, and in
every second try it then writes the same content anew, as programs do that replace a file in its place. That happens
between two requests or in the middle of one. The system kills whoever reads through a mapping without care there. A
reader has to live, and to find the old answer once the content is back.
"""

import mmap
import random
import re
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from io_harness import answers, data
from io_harness import family as families
from io_harness.process import Died, Process

PATIENCE = 20  # seconds for an answer that otherwise takes a fraction of one
MEMORY = 12 << 30  # bytes of address space for a process, of which libraries such as PyTorch take several
ROOM = 1 << 30  # bytes that an answer may take beyond ten times those that it takes when the file is whole
FAILURES = ("crashed", "killed", "hung", "memory", "stale", "torn")
NEAR = 1 << 20  # bytes at the end of a file, where it is cut off again and again
LIVE = 0.15  # seconds for which a reader is asked again and again while its file changes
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


def run(family, truth, competitors, questions, tries, jobs=1, keep=None, report=print, live=False):
    """[{question, reader, try, verdict, detail, damage}, ...], where the verdict is "refused", "same", "another" or
    "alone" for an answer that is that of the truth, another one, or given where the truth has none, or one of FAILURES.
    With `live` it is about the answer after the change, "stale" is a wrong one although the content is back, and
    "killed" is a crash because of a change in the middle of a request, and "torn" an answer with wrong numbers then.
    """
    work = _run_live if live else _run
    with ThreadPoolExecutor(jobs) as pool:
        parts = [
            pool.submit(work, family, truth, competitors, questions, range(i, tries, jobs), keep, report)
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
    """Whether two results of `ask` are the same answer."""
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
                        usual[key] = ask(process, question, folder / "whole.npz", {})
                    if usual[key][0] == "not offered":
                        continue
                    verdict, detail, answer, peak = ask(process, question, folder / "answer.npz", {name: str(path)})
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
                            keep_file(path, keep, f"{Path(family).name}-{number}{path.suffix}")
                shutil.rmtree(place)
        finally:
            for process in processes:
                process.end()
    return found


def keep_file(path, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / name).exists():
        (shutil.copytree if path.is_dir() else shutil.copyfile)(path, folder / name)


def _run_live(family, _, competitors, questions, tries, keep, report):
    found = []
    with tempfile.TemporaryDirectory(prefix="io-harness-") as folder:
        folder = Path(folder)
        processes = [Process(family, one, folder, PATIENCE, MEMORY) for one in competitors]
        try:
            for number in tries:
                for process in processes:
                    chance = random.Random(number)
                    question = chance.choice(questions)
                    place = folder / str(number)
                    place.mkdir()
                    entry = _live(process, question, data.path(family, question.files[0]), place, chance)
                    shutil.rmtree(place)
                    if entry["verdict"] != "not offered":
                        found.append(
                            {"question": question.name, "reader": process.competitor.name, "try": number} | entry
                        )
                    if entry["verdict"] in FAILURES:
                        about = f"{entry['detail']}. {entry['damage']}"
                        report(f"{process.competitor.name}: {entry['verdict']}: try {number}, {question.name}: {about}")
        finally:
            for process in processes:
                process.end()
    return found


def _live(process, question, source, place, chance):
    """{verdict, detail, damage} for one reader and one file that changes."""
    path = place / f"changing{source.suffix}"
    (shutil.copytree if source.is_dir() else shutil.copyfile)(source, path)
    files = sorted(file for file in path.rglob("*") if file.is_file() and file.stat().st_size)
    victim = chance.choice(files) if files else path
    content = victim.read_bytes()
    at, is_back, is_between = chance.randrange(len(content)), chance.random() < 0.5, chance.random() < 0.5
    if chance.random() < 0.3:  # behind the end of a file, its last page is full of zeros in a mapping, without a signal
        at = max(0, len(content) - chance.randrange(1, mmap.PAGESIZE))
    done = f"cut at {at} of {len(content)}{', then written anew' * is_back}"
    done += f", {'between two requests' if is_between else 'in a request'}"
    if source.is_dir():
        done += f" in {victim.relative_to(path)}"

    again = random.Random(chance.random())  # for the other thread

    def change():
        """In a request, a file that comes back is cut off again and again: few reads take place at that very moment."""
        place, until = at, time.monotonic() + (LIVE if is_back and not is_between else 0)
        with open(victim, "r+b", buffering=0) as file:
            while True:
                file.truncate(place)
                if is_back:
                    file.seek(place)
                    file.write(content[place:])
                if time.monotonic() >= until:
                    return
                place = again.randrange(max(0, len(content) - NEAR), len(content))
                time.sleep(3e-5)

    instead = {question.files[0]: str(path)}
    before = ask(process, question, place / "before.npz", instead)
    if before[0] != "answered":
        return {"verdict": before[0], "detail": before[1], "damage": "nothing yet"}
    other = threading.Timer(chance.random() * LIVE, change)
    if is_between:
        change()
    else:
        other.start()
    try:
        seconds = 0 if is_between else LIVE * 2.2
        during = process.ask("answer_on", question=question.name, seed=0, instead=instead, seconds=seconds)
    except Died as death:
        verdict = "hung" if "no answer" in str(death) else "crashed" if is_between else "killed"
        return {"verdict": verdict, "detail": str(death), "damage": done}
    finally:
        if not is_between:
            other.join()
    if during.get("wrong"):
        return {"verdict": "torn", "detail": during["wrong"], "damage": done}
    verdict, detail, answer, _ = ask(process, question, place / "after.npz", instead)
    if verdict == "answered":
        detail = answers.difference(before[2], answer, question.rule) or ""
        verdict = ("stale" if is_back else "another") if detail else "same"
    elif verdict == "refused" and is_back:
        verdict = "stale"
    return {"verdict": verdict, "detail": detail, "damage": done}


def ask(process, question, path, instead):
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
