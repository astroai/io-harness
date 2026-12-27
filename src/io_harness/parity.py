"""Ask several readers the same questions, and compare their answers with those of the reader that is the truth."""

import contextlib
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from io_harness import answers
from io_harness.process import Died, Process

WAYS = ("alone", "often", "threads", "fork")  # how the readers are asked. The worker says what they mean
PATIENCE = 60  # seconds for an answer in one of the other ways, in which a library may wait for itself


def compare(family, truth, competitors, questions, jobs=1, report=print, way="alone"):
    """[{question, reader, draw, verdict, detail, seconds, peak, bytes}, ...], and the versions of the libraries. `peak`
    is the memory that the process took at most beyond what it had before, and `bytes` the size of the answer.

    `jobs` sets of processes share the questions, and each needs memory for the largest answers.

    The verdicts: "equal", "different", "refused" (an exception), "died" (a crash, or no answer in time), "not offered",
    and "no truth" where the truth reader itself has no answer.
    """
    order = {question.name: i for i, question in enumerate(questions)}
    with ThreadPoolExecutor(jobs) as pool:
        given = family, truth, competitors
        parts = [pool.submit(_compare, *given, questions[i::jobs], report, way) for i in range(jobs)]
        found = [part.result() for part in parts]
    entries = [entry for some, _ in found for entry in some]
    return sorted(entries, key=lambda entry: order[entry["question"]]), found[0][1]


def _compare(family, truth, competitors, questions, report, way):
    found = []
    with contextlib.ExitStack() as stack:
        folder = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="io-harness-")))
        judge = stack.enter_context(Process(family, truth, folder))
        others = [stack.enter_context(Process(family, one, folder)) for one in competitors if one != truth]
        for process in (judge, *others):
            process.start()
        for question in questions:
            for draw in range(question.draws):
                expected, why = _answer(judge, judge, question, draw, folder / "truth.npz")
                for process in others:
                    entry = {"question": question.name, "reader": process.competitor.name, "draw": draw}
                    got, reply = _answer(process, judge, question, draw, folder / "answer.npz", way)
                    if got is None:
                        entry |= reply
                    elif expected is None:
                        entry |= {"verdict": "no truth", "detail": why["detail"]}
                    else:
                        wrong = answers.difference(expected, got, question.rule)
                        entry |= {"verdict": "different" if wrong else "equal", "detail": wrong or ""}
                        entry |= {key: reply.get(key) for key in ("seconds", "peak")}
                        entry["bytes"] = sum(value.nbytes for value in got.values() if hasattr(value, "nbytes"))
                    found.append(entry)
                    if draw == 0 and entry["verdict"] not in ("equal", "not offered"):
                        report(f"{entry['reader']}: {question.name}: {entry['verdict']}: {entry['detail']}")
        versions = {one.competitor.name: one.about["versions"] for one in (judge, *others)}
    return found, versions


def _answer(process, judge, question, draw, path, way="alone"):
    """(the plain answer, the reply), or (None, the verdict) when there is no answer."""
    path.unlink(missing_ok=True)
    try:
        do, patience = ("answer", None) if way == "alone" else (f"answer_{way}", PATIENCE)
        reply = process.ask(do, patience, question=question.name, seed=draw, path=str(path))
    except Died as death:
        return None, {"verdict": "died", "detail": str(death)}
    if "not_offered" in reply:
        return None, {"verdict": "not offered", "detail": ""}
    if "error" in reply:
        return None, {"verdict": "refused", "detail": reply["error"]}
    if "written" in reply:
        try:
            seen = judge.ask("look", question=question.name, written=reply["written"], path=str(path))
        except Died as death:
            return None, {"verdict": "different", "detail": f"the truth reader {death} on the written file"}
        if "error" in seen:
            return None, {"verdict": "different", "detail": f"the truth reader refuses the file: {seen['error']}"}
    return answers.load(path), reply
