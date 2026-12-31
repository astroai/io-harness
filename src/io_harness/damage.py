"""Give readers damaged copies of real files. They have to refuse them or answer, and must not crash, hang or take all
memory.

    io-harness damage FAMILY READER ... [--tries N] [--first N] [--largest MB] [--keep FOLDER] [--more] [--live]

The damage is drawn with a seed, so the same try damages the same file in the same way, and it goes where it hurts: into
headers, sizes and indexes. A family can say where those are with `places(data)` in its damage.py. What the reader that
is the truth makes of the file is told too, but another answer is not a failure: nobody knows what a damaged file means.

With --more it is about the many files of `more.toml` that are here, and what sweep.py asks about them.

With --live the files are whole when a reader opens them, and change afterwards: another program cuts them off, and in
every second try it then writes the same content anew, as programs do that replace a file in its place. That happens
between two requests or in the middle of one. The system kills whoever reads through a mapping without care there. A
reader has to live, and to find the old answer once the content is back.

In other tries the file stays whole, and another program writes other numbers over it, and the old ones again: without a
pause, or once in each reading, at any moment of it. No answer may be a mix of the two. And in some, a file is changed
between two requests by the library that it belongs to, which moves things around, while the reader still has it open.
Then the old answer is right, and the new one.
"""

import functools
import itertools
import mmap
import os
import random
import re
import select
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from io_harness import answers, data
from io_harness import family as families
from io_harness.process import Died, Process
from io_harness.question import Draw, Planned, planned
from io_harness.scratch import scratch

PATIENCE = 20  # seconds for an answer that otherwise takes a fraction of one
MEMORY = 12 << 30  # bytes of address space for a process, of which libraries such as PyTorch take several
ROOM = 1 << 30  # bytes that an answer may take beyond ten times those that it takes when the file is whole
FAILURES = ("crashed", "killed", "hung", "memory", "stale", "torn", "mixed")
NOTHING = {"verdict": "not offered", "detail": "", "damage": ""}  # for a file or a reader that a try is not about
NEAR = 1 << 20  # bytes at the end of a file, where it is cut off again and again
LIVE = 0.15  # seconds for which a reader is asked again and again while its file changes
MIDST = 0.5  # the same if a file gets other numbers once in each call
LEAST = 6  # calls then, for readings that take longer
KINDS = {"cut": 6, "overwritten": 2, "midst": 2, "edited": 2}  # what happens to files that change, and how often
EACH = 8  # questions about a file of more.toml
CHOICES = 12  # places where a file may get other numbers, until it is a good file with another answer
ANEW = 0.6  # part of them in which the library of the format makes the other numbers
TICK = 0.02  # seconds after which the time of a file is surely another one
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


def _concerned(question, folder, chance):
    """The files in a folder, or most often only those that a question is about, as far as its arguments tell: a path
    in the folder, or the name of something there.
    """
    files = [file for file in _files(folder) if file.stat().st_size]
    draw = Draw(lambda name: folder, folder.parent)
    given = (question.opened[1](draw) if question.opened else {}) | question.given(draw)
    names = [given.get("name"), given.get("path"), *given.get("paths", ())]
    places = {folder / name for name in names if isinstance(name, str)} - {folder}
    near = [file for file in files if places & {file, *file.parents}]
    return near if near and chance.random() < 0.8 else files or [folder]


def _copy(source, question, folder, chance, places):
    """The path of a damaged copy of a file, or of a folder in which one file is damaged, and what was done."""
    target = folder / f"damaged{source.suffix}"
    if source.is_file():
        content, done = damage(source.read_bytes(), chance, places(source))
        target.write_bytes(content)
        return target, done
    shutil.copytree(source, target)
    victim = chance.choice(_concerned(question, target, chance))
    content, done = damage(victim.read_bytes(), chance, places(victim))
    victim.write_bytes(content)
    return target, f"{done} in {victim.relative_to(target)}"


def run(family, truth, competitors, questions, tries, jobs=1, keep=None, report=print, live=False, kinds=KINDS):
    """[{question, reader, try, verdict, detail, damage}, ...], where the verdict is "refused", "same", "another" or
    "alone" for an answer that is that of the truth, another one, or given where the truth has none, or one of FAILURES.
    With `live` it is about the answer after the change, "stale" is a wrong one although the content is back, and
    "killed" is a crash because of a change in the middle of a request, and "torn" an answer with wrong numbers then.
    `kinds` says what happens to the files then, and how often.
    """
    work = functools.partial(_run_live, kinds) if live else _run
    with ThreadPoolExecutor(jobs) as pool:
        parts = [
            pool.submit(work, family, truth, competitors, questions, tries[i::jobs], keep, report) for i in range(jobs)
        ]
        return [entry for part in parts for entry in part.result()]


def suited(family, questions, largest):
    """The questions about one file that is not larger than so many bytes, without those that need the disk to be cold,
    or a server, which has only the files as they are.
    """

    def fits(question):
        is_other = question.cold or question.look or question.ask == "distant" or len(question.files) != 1
        return not is_other and _size(data.path(family, question.files[0])) <= largest

    return [question for question in questions if fits(question)]


def plans(family, truth, files, largest):
    """Some questions about each of the files that is here and not larger than so many bytes, from the plan.py of the
    family.
    """
    files, found = [file for file in files if file.is_here and _size(file.local) <= largest], []
    with scratch() as folder, Process(family, truth, folder, 300) as judge:
        for file in files:
            reply = judge.ask("plan", path=str(file.local), seed=file.name)
            said = [one for one in reply.get("questions", []) if "look" not in one]
            for one in random.Random(file.name).sample(said, min(EACH, len(said))):
                found.append(planned(one, f"{file.name}: {one['title']}", file.name, file.local))
    return found


def _size(path):
    return sum(file.stat().st_size for file in path.rglob("*")) if path.is_dir() else path.stat().st_size


def _source(family, question):
    return Path(question.path) if isinstance(question, Planned) else data.path(family, question.files[0])


def _places(family):
    module = families.module(family, "damage") if (families.folder(family) / "damage.py").exists() else None
    if not hasattr(module, "places"):
        return lambda path: ()
    find, known = module.places, {}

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
    with scratch() as folder:
        processes = [Process(family, one, folder, PATIENCE, MEMORY) for one in (truth, *competitors)]
        try:
            usual = {}
            for number in tries:
                chance = random.Random(number)
                question = chance.choice(questions)
                (name,) = question.files
                place = folder / str(number)
                place.mkdir()
                path, done = _copy(_source(family, question), question, place, chance, places)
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


def _run_live(kinds, family, truth, competitors, questions, tries, keep, report):
    found, steps = [], getattr(families.module(family, "contract"), "IN_STEPS", ())
    if "cut" not in kinds:  # the others are about answers of a single request
        questions = [question for question in questions if question.ask not in steps] or questions
    with scratch() as folder, Process(family, truth, folder, PATIENCE) as editor:
        processes = [Process(family, one, folder, PATIENCE, MEMORY) for one in competitors]
        try:
            for number in tries:
                for process in processes:
                    chance = random.Random(number)
                    question = chance.choice(questions)
                    place = folder / str(number)
                    place.mkdir()
                    (kind,) = random.Random(f"how {number}").choices(list(kinds), kinds.values())
                    source = _source(family, question)
                    if kind == "cut" or question.ask in steps:
                        entry = _live(process, question, source, place, chance)
                    elif kind == "edited":
                        entry = _edited(process, editor, question, source, place, chance)
                    else:
                        entry = _overwritten(process, editor, question, source, place, chance, kind == "midst")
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


def _copied(source, place):
    """The path of a copy of a file or a folder."""
    path = place / f"changing{source.suffix}"
    (shutil.copytree if source.is_dir() else shutil.copyfile)(source, path)
    return path


def _victim(source, question, place, chance):
    """The same, and the path of a file in it."""
    path = _copied(source, place)
    return path, chance.choice(_concerned(question, path, chance)) if path.is_dir() else path


def _live(process, question, source, place, chance):
    """{verdict, detail, damage} for one reader and one file that gets shorter."""
    path, victim = _victim(source, question, place, chance)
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
        return NOTHING if before[0] == "refused" else {"verdict": before[0], "detail": before[1], "damage": "none yet"}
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


def _overwritten(process, editor, question, source, place, chance, is_once):
    """The same for a file that another program writes over with other numbers, and back, again and again. Each of these
    is a single long write, during which the time of the file stays what it was at the beginning. An answer has to
    come from one of the two versions, and not from both. With `is_once` there is one write in each call.
    """
    path = _copied(source, place)
    instead, accepted = {question.files[0]: str(path)}, [str(place / "first.npz"), str(place / "other.npz")]
    first = ask(process, question, Path(accepted[0]), instead)
    if first[0] != "answered":
        return NOTHING
    for _ in range(CHOICES):
        versions, done = (_anew if chance.random() < ANEW else _flipped)(path, question, place, editor, chance)
        _put(versions, 1)
        second = ask(process, question, Path(accepted[1]), instead)
        if second[0] == "answered" and answers.difference(first[2], second[2], question.rule):
            break  # else the question is not about these bytes, or they are packed numbers and headers
        _put(versions, 0)
    else:
        return NOTHING
    _put(versions, 0)

    def change():
        until = time.monotonic() + LIVE
        while time.monotonic() < until:
            _put(versions, 1, 0)
            _put(versions, 0, 0)
        _put(versions, 1)
        _put(versions, 0)

    def change_once():
        which = itertools.cycle((1, 0))
        while not is_over.is_set():
            if select.select([pipe], [], [], 0.05)[0]:
                seconds = float(os.read(pipe, 4096).split()[-1])
                _put(versions, next(which), chance.uniform(0, 1.1 * seconds))
        _put(versions, 0)

    more = {"seconds": LIVE * 0.9}
    if is_once:
        done += " once in each call"
        os.mkfifo(place / "calls")
        pipe, is_over = os.open(place / "calls", os.O_RDWR), threading.Event()
        more = {"seconds": MIDST, "pipe": str(place / "calls"), "pause": TICK, "least": LEAST}
    writer = threading.Thread(target=change_once if is_once else change)
    writer.start()
    try:
        during = process.ask("answer_on", question=question.name, seed=0, instead=instead, accepted=accepted, **more)
    except Died as death:
        return {"verdict": "hung" if "no answer" in str(death) else "killed", "detail": str(death), "damage": done}
    finally:
        if is_once:
            is_over.set()
        writer.join()
        if is_once:
            os.close(pipe)
    if "not_offered" in during:
        return NOTHING
    if during.get("wrong"):
        return {"verdict": "mixed", "detail": during["wrong"], "damage": done}
    verdict, detail, answer, _ = ask(process, question, place / "after.npz", instead)
    if verdict == "answered":
        detail = answers.difference(first[2], answer, question.rule) or ""
    verdict = verdict if verdict in ("crashed", "hung") else "stale" if detail else "same"
    done += f", asked {during['asked']} times, {during['failed']} of them refused"
    return {"verdict": verdict, "detail": detail, "damage": done}


def _files(path):
    return [file for file in sorted(path.rglob("*")) if file.is_file()] if path.is_dir() else [path]


def _flipped(path, question, place, editor, chance):
    """({file: (its content, another one)}, what is new) with one bit of each byte changed, somewhere in the file."""
    files = _concerned(question, path, chance) if path.is_dir() else [path]
    (victim,) = chance.choices(files, [file.stat().st_size for file in files])
    content = victim.read_bytes()
    at, end = sorted((chance.randrange(len(content)), chance.choice((len(content), chance.randrange(len(content))))))
    other = content[:at] + (np.frombuffer(content[at:end], "u1") ^ 1).tobytes() + content[end:]
    where = f" in {victim.relative_to(path)}" if path.is_dir() else ""
    return {victim: (content, other)}, f"{end - at} of {len(content)} bytes written over{where}"


def _anew(path, question, place, editor, chance):
    """The same with what the library of the format makes of the file when it changes something."""
    other = place / f"other{path.suffix}"
    (shutil.copytree if path.is_dir() else shutil.copyfile)(path, other)
    try:
        done = editor.ask("edit", seed=chance.randrange(1 << 32), path=str(other)).get("done")
    except Died:
        done = None
    pairs = zip(_files(path), _files(other), strict=False) if done else ()
    versions = {one: (one.read_bytes(), another.read_bytes()) for one, another in pairs}
    (shutil.rmtree if path.is_dir() else Path.unlink)(other)
    changed = [one for one, both in versions.items() if both[0] != both[1]]
    if len(changed) > 1:  # between two writes, the files themselves are a mix, and nobody can see that
        changed = [chance.choice(changed)]
        done += f", of which only {changed[0].relative_to(path)}"
    return {one: versions[one] for one in changed}, f"{done}, written over the file"


def _put(versions, which, pause=TICK):
    """Write one of the two contents into the file, with a single write."""
    time.sleep(pause)
    for path, contents in versions.items():
        file = os.open(path, os.O_WRONLY)
        os.pwrite(file, contents[which], 0)
        if len(contents[0]) != len(contents[1]):
            os.ftruncate(file, len(contents[which]))
        os.close(file)


def _edited(process, editor, question, source, place, chance):
    """The same for a file that its own library changes between two requests. `editor` is a process that has it."""
    path = _copied(source, place)
    instead = {question.files[0]: str(path)}
    before = _reply(process, "hold", place / "held.npz", question=question.name, seed=0, instead=instead)
    if before[0] != "answered":
        return NOTHING if before[0] == "refused" else {"verdict": before[0], "detail": before[1], "damage": "none yet"}
    time.sleep(TICK)
    try:
        edited = editor.ask("edit", seed=chance.randrange(1 << 32), path=str(path))
    except Died as death:
        edited = {"error": str(death)}
    if not edited.get("done"):
        return NOTHING
    done = f"{edited['done']}, with its own library, between two requests"
    now = _reply(process, "answer_held", place / "now.npz")
    if now[0] == "refused":  # then it has to be right at least for whoever opens the file anew
        now = ask(process, question, place / "now.npz", instead)
    if now[0] != "answered":
        return {"verdict": now[0], "detail": now[1], "damage": done}
    if not answers.difference(before[2], now[2], question.rule):
        return {"verdict": "same", "detail": "", "damage": done}
    new = ask(editor, question, place / "new.npz", instead)
    if new[0] != "answered":
        return {"verdict": "another", "detail": new[1], "damage": done}
    detail = answers.difference(new[2], now[2], question.rule) or ""
    return {"verdict": "mixed" if detail else "another", "detail": detail, "damage": done}


def ask(process, question, path, instead):
    """(verdict, detail, answer, peak of the memory)"""
    if isinstance(question, Planned):
        file = instead.get(question.files[0], question.path)
        return _reply(process, "answer_planned", path, question=question.said, file=file)
    return _reply(process, "answer", path, question=question.name, seed=0, instead=instead)


def _reply(process, do, path, **request):
    path.unlink(missing_ok=True)
    try:
        reply = process.ask(do, path=str(path), **request)
    except Died as death:
        return "hung" if "no answer" in str(death) else "crashed", str(death), None, None
    if "not_offered" in reply:
        return "not offered", "", None, None
    if "error" in reply:
        return "refused", reply["error"], None, None
    return "answered", "", answers.load(path), reply.get("peak")
