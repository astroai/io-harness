"""Ask several readers the same questions, and compare their answers with those of the reader that is the truth."""

import contextlib
import tempfile
from pathlib import Path

from io_harness import answers
from io_harness.process import Died, Process


def compare(family, truth, competitors, questions, report=print):
    """[{question, reader, verdict, detail, seconds, peak}]

    The verdicts: "equal", "different", "refused" (an exception), "died" (a crash, or no answer in time), "not offered",
    and "no truth" where the truth reader itself has no answer.
    """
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
                    got, reply = _answer(process, judge, question, draw, folder / "answer.npz")
                    if got is None:
                        entry |= reply
                    elif expected is None:
                        entry |= {"verdict": "no truth", "detail": why["detail"]}
                    else:
                        wrong = answers.difference(expected, got, question.rule)
                        entry |= {"verdict": "different" if wrong else "equal", "detail": wrong or ""}
                        entry |= {key: reply.get(key) for key in ("seconds", "peak")}
                    found.append(entry)
                    if draw == 0 and entry["verdict"] not in ("equal", "not offered"):
                        report(f"{entry['reader']}: {question.name}: {entry['verdict']}: {entry['detail']}")
        versions = {one.competitor.name: one.about["versions"] for one in (judge, *others)}
    return found, versions


def _answer(process, judge, question, draw, path):
    """(the plain answer, the reply), or (None, the verdict) when there is no answer."""
    path.unlink(missing_ok=True)
    try:
        reply = process.ask("answer", question=question.name, seed=draw, path=str(path))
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
