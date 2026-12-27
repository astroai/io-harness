"""Whether a new build may take the place of the last one: no answer has become wrong, and no question slower.

    io-harness gate FAMILY NEW OLD

What seems slower in a short race is asked again in a longer one, and only that one counts. So chance has to strike
twice, as it does with a few of some hundred questions, before it stops a build.
"""

from io_harness import parity, speed, stats

LONGER = 4  # times as long is the second race


def answers(family, truth, new, old, questions, jobs, report):
    """[(question, what is wrong), ...] where the old build was right."""
    entries, _ = parity.compare(
        family, truth, [new, old], questions, jobs, report
    )  # `old` is not in it if it is `truth`
    was = {(one["question"], one["draw"]): one["verdict"] for one in entries if one["reader"] == old.name}
    return [
        (one["question"], f"{one['verdict']}: {one['detail']}")
        for one in entries
        if one["reader"] == new.name
        and one["verdict"] != "equal"
        and was.get((one["question"], one["draw"]), "equal") == "equal"
    ]


def times(family, new, old, questions, seconds, slower, report):
    """[(question, what is wrong), ...] where the new build takes more than `slower` times as long as the old one."""
    questions = [question for question in questions if question.timed]
    for again in (1, LONGER):
        gains = _race(family, new, old, questions, seconds * again, report)
        questions = [question for question in questions if gains.get(question.name, (1, 1, 1))[0] < 1 / slower]
        if not questions:
            return []
    return [
        (question.name, f"takes {1 / gain:.2f} times as long ({1 / high:.2f} to {1 / low:.2f})")
        for question in questions
        for gain, low, high in [gains[question.name]]
        if high < 1
    ]


def _race(family, new, old, questions, seconds, report):
    """{question: how many times as fast the new build is, with the ends of the range}"""
    for entries, _ in speed.race(family, [new, old], questions, seconds, report):
        found = {(one["question"], one["reader"]): one["times"] for one in entries if "times" in one}
    return {
        name: stats.speedup(found[name, old.name], took)
        for (name, reader), took in found.items()
        if reader == new.name and (name, old.name) in found
    }
