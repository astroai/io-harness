"""Give readers files that are right but unlike those of the archives, and compare their answers with the truth.

    io-harness vary FAMILY READER ... [--tries N] [--first N] [--keep FOLDER]

A real file shows how a library does with what people have. It does not show the rare case in a decoder, which one block
in a million needs. So here a family writes as many files as somebody asks for: its varied.py has
`write(folder, chance)`, which draws the numbers and the way to store them, and returns the path, a line about the file,
and the names of the questions that can be asked about it. Those are questions about other files, for which this one
stands in. It runs in the environment of the reader that is the truth. The same try always writes the same file.
"""

import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from io_harness import answers
from io_harness import family as families
from io_harness.damage import PATIENCE, ask, keep_file
from io_harness.process import Died, Process

RIGHT = ("equal", "not offered", "no truth")  # everything else is a failure


def run(family, truth, competitors, questions, tries, jobs=1, keep=None, report=print):
    """[{question, reader, try, verdict, detail, file}, ...], with the verdicts of parity.py."""
    if not (families.folder(family) / "varied.py").exists():
        raise ValueError(f"{family} has no varied.py, which would write the files")
    rules = {question.name: question for question in questions}
    with ThreadPoolExecutor(jobs) as pool:
        parts = [
            pool.submit(_run, family, truth, competitors, rules, tries[i::jobs], keep, report) for i in range(jobs)
        ]
        return sorted((entry for part in parts for entry in part.result()), key=lambda entry: entry["try"])


def _run(family, truth, competitors, rules, tries, keep, report):
    found = []
    with tempfile.TemporaryDirectory(prefix="io-harness-") as folder:
        folder = Path(folder)
        judge, *others = processes = [Process(family, one, folder, PATIENCE) for one in (truth, *competitors)]
        try:
            for number in tries:
                place = folder / str(number)
                place.mkdir()
                try:
                    made = judge.ask("vary", seed=number, folder=str(place))
                except Died as death:
                    made = {"error": str(death)}
                if "error" in made:  # the library that writes the files has faults of its own
                    report(f"no file for try {number}: {made['error']}")
                for name in made.get("questions", ()):
                    question = rules[name]
                    instead = {question.files[0]: made["path"]}
                    told, why, expected, _ = ask(judge, question, folder / "truth.npz", instead)
                    if told != "answered":
                        report(f"{truth.name}: {told}: try {number}: {why}. {made['about']}")
                    for process in others:
                        for time in "first", "second":  # a library may remember the file, or what was in it
                            verdict, detail, got, _ = ask(process, question, folder / "answer.npz", instead)
                            if verdict == "answered":
                                wrong = expected is not None and answers.difference(expected, got, question.rule)
                                detail = f"{wrong}, the {time} time" if wrong else ""
                                verdict = "no truth" if expected is None else "different" if wrong else "equal"
                            if verdict != "equal":
                                break
                        entry = {"question": name, "reader": process.competitor.name, "try": number}
                        found.append(entry | {"verdict": verdict, "detail": detail, "file": made["about"]})
                        if verdict not in RIGHT:
                            report(f"{process.competitor.name}: {verdict}: try {number}: {detail}. {made['about']}")
                            if keep:
                                path = Path(made["path"])
                                keep_file(path, keep, f"{Path(family).name}-{number}{''.join(path.suffixes)}")
                shutil.rmtree(place)
        finally:
            for process in processes:
                process.end()
    return found
