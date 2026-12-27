"""Results as tables in Markdown."""

from collections import Counter

import numpy as np

from io_harness import stats
from io_harness.speed import show

LIMIT = "machine"  # the reader that does only what no reader can avoid
NEAR = 1.25  # a reader that needs at most so many times the time of the machine cannot get much faster
BEATEN = 0.75  # below that, the machine reader itself is not as quick as it could be, and says nothing about a limit
BUSY = 1.2  # processors for each thread that a question allows. More than that is worth a remark


def merge(results):
    """Join the parts of a run: results of the same command, with the same readers, on the same machine."""
    joined = {}
    for result in results:
        kind = ["command", "family", "readers", "machine", "versions", "target", "truth"]
        first = joined.setdefault(repr([result.get(key) for key in kind]), result)
        if first is not result:
            first["questions"] |= result["questions"]
            entries = "answers" if result["command"] == "parity" else "times"
            again = set(result["questions"])  # a question that was asked again replaces what was there
            first[entries] = [e for e in first[entries] if e["question"] not in again] + result[entries]
    return list(joined.values())


def render(result):
    title = f"# {result['family']}: {'answers' if result['command'] == 'parity' else 'times'}, {result['when'][:16]}\n"
    machine = result["machine"]
    about = f"{machine['processor']}, {machine['cores']} cores, {machine.get('memory_gb', '?')} GB, {machine['system']}"
    versions = [
        f"- {name}: {', '.join(f'{library} {version}' for library, version in found.items())}"
        for name, found in result["versions"].items()
    ]
    body = answers(result) if result["command"] == "parity" else times(result)
    return "\n".join([title, f"{about}.\n", *versions, "", *body, ""])


def _line(text, longest=300):
    """A message of an error as a cell of a table."""
    text = " ".join(text.split()).replace("|", "\\|")
    return text if len(text) <= longest else f"{text[:longest]} ..."


def table(heads, rows):
    return ["| " + " | ".join(row) + " |" for row in (heads, ["---"] * len(heads), *rows)]


def answers(result):
    verdicts = ("equal", "different", "refused", "died", "not offered", "no truth")
    counts = {name: Counter() for name in result["readers"]}
    for entry in result["answers"]:
        counts[entry["reader"]][entry["verdict"]] += 1
    yield f"{len(result['questions'])} questions. The answers were compared with those of {result['truth']}.\n"
    yield from table(["reader", *verdicts], [[name, *(str(n[v]) for v in verdicts)] for name, n in counts.items() if n])
    yield from _memory(result)
    wrong = [entry for entry in result["answers"] if entry["verdict"] not in ("equal", "not offered")]
    if wrong:
        yield ""
        seen = {(entry["question"], entry["reader"]): entry for entry in reversed(wrong)}  # the first of each
        rows = [[e["question"], e["reader"], e["verdict"], _line(e["detail"])] for e in seen.values()]
        yield from table(["question", "reader", "verdict", "why"], rows[::-1])


def _memory(result, least=10_000_000):
    """How much memory the readers took for large answers: for each file, the answer for which they took the most.
    A later answer from the same file often takes less, as the library still holds something of the one before.
    """
    rows = []
    for name in result["readers"]:
        files = {}
        for entry in result["answers"]:
            if entry["reader"] == name and entry.get("peak") and entry.get("bytes", 0) >= least:
                file = entry["question"].partition(":")[0]
                files[file] = max(files.get(file, (0, "")), (entry["peak"] / entry["bytes"], entry["question"]))
        if files:
            most, where = max(files.values())
            rows.append([name, f"{np.median([times for times, _ in files.values()]):.2f}", f"{most:.2f}, {where}"])
            rows[-1].append(str(len(files)))
    if rows:
        yield f"\nMemory at its peak, in sizes of the answer, from {least // 10**6} MB on. Mapped files count.\n"
        yield from table(["reader", "median of the files", "most", "files"], rows)


def damage(readers, entries, live=False):
    """What readers did with damaged files, or with files that changed."""
    if live:
        heads = {"refused": "refused", "same": "the same answer as before", "another": "another"}
        heads |= {"stale": "wrong although the content is back", "torn": "wrong numbers during the change"}
        heads |= {"mixed": "a mix of two versions"}
        heads |= {"killed": "crashed by a change in a request"}
    else:
        heads = {"refused": "refused", "same": "the same answer as the truth", "another": "another"}
        heads |= {"alone": "one where the truth has none", "memory": "too much memory"}
    heads |= {"crashed": "crashed", "hung": "hung"}
    counts = {name: Counter(entry["verdict"] for entry in entries if entry["reader"] == name) for name in readers}
    rows = [[name, *(str(n[verdict]) for verdict in heads)] for name, n in counts.items()]
    yield from table(["reader", *heads.values()], rows)


def vary(readers, entries):
    """What readers made of files that are right but unlike the real ones."""
    verdicts = ("equal", "different", "refused", "crashed", "hung", "not offered", "no truth")
    counts = {name: Counter(entry["verdict"] for entry in entries if entry["reader"] == name) for name in readers}
    yield f"{len({entry['try'] for entry in entries})} files.\n"
    yield from table(["reader", *verdicts], [[name, *(str(n[v]) for v in verdicts)] for name, n in counts.items()])


def times(result):
    """NEW against OLD, the first two readers, with the verdict about the target, and then against all others."""
    questions, groups = result["questions"], {}
    for entry in result["times"]:
        group = groups.setdefault(questions[entry["question"]]["group"], {})
        group.setdefault(entry["question"], {})[entry["reader"]] = entry
    new, *others = [name for name in result["readers"] if name != LIMIT]
    limit = [LIMIT] * (LIMIT in result["readers"])
    parts, verdicts, gains = [], Counter(), {name: {} for name in others}
    for group, by_question in groups.items():
        rows = []
        for question, entries in by_question.items():
            about = questions[question]
            row = [question, said(entries[new], about)]
            for name in others:
                row.append(said(entries[name], about))
                if "times" in entries[new] and "times" in entries[name]:
                    gain, low, high = compare(entries[name], entries[new])
                    gains[name].setdefault(group, []).append(gain)
                    row.append(f"{gain:.2f} ({low:.2f} to {high:.2f})")
                else:
                    row.append("")
            row += [said(entries[name], about) if "times" in entries.get(name, {}) else "" for name in limit]
            if others:
                verdict = judge(entries, new, others[0], result["target"])
                verdicts[verdict.partition(",")[0]] += 1
                row.append(verdict)
            rows.append(row)
        heads = ["question", new] + [head for name in others for head in (name, "times as fast")]
        parts += [
            f"\n## {group}\n",
            *table(heads + ["the machine alone"] * len(limit) + ["verdict"] * bool(others), rows),
        ]
    if others:
        yield f"The target: {new} is {result['target']:g} times as fast as {others[0]}. Of {verdicts.total()} questions"
        yield "it is " + ", ".join(f"{what} in {n}" for what, n in verdicts.most_common()) + ".\n"
        yield f"How many times as fast {new} is, as the geometric mean, with the number of questions:\n"
        rows = []
        for name, by_group in gains.items():
            cells = [by_group.get(group, []) for group in groups]
            cells.append([gain for some in cells for gain in some])
            rows.append([name, *(f"{stats.geometric_mean(some):.2f} ({len(some)})" if some else "" for some in cells)])
        yield from table(["as", *groups, "all"], rows)
    yield from parts


def summary(results):
    """One line for each pair of readers in some results about times, and all questions in which the first is slower."""
    rows, behind = [], []
    for result in results:
        if result["command"] != "speed":
            continue
        new, *others = [name for name in result["readers"] if name != LIMIT]
        by_question = {}
        for entry in result["times"]:
            by_question.setdefault(entry["question"], {})[entry["reader"]] = entry
        for old in others:
            both = [e for e in by_question.values() if "times" in e.get(new, {}) and "times" in e.get(old, {})]
            found = [compare(entries[old], entries[new]) for entries in both]
            gains = [gain for gain, _, _ in found]
            slower = [
                [new, old, entries[new]["question"], f"{gain:.2f} ({low:.2f} to {high:.2f})"]
                for entries, (gain, low, high) in zip(both, found, strict=True)
                if high < 1
            ]
            behind += slower
            verdicts = Counter(judge(entries, new, old, result["target"]) for entries in both)
            if gains:
                counts = verdicts["at the target"], verdicts["at the limit of the machine"], len(slower)
                machine = f"{result['machine']['processor']}, {result['machine']['cores']} cores"
                mean = f"{stats.geometric_mean(gains):.2f}"
                rows.append([result["family"], machine, new, old, mean, str(len(both)), *map(str, counts)])
    heads = ["files", "machine", "reader", "against", "times as fast", "questions"]
    yield from table([*heads, "at the target", "at the limit of the machine", "slower"], rows)
    if behind:
        yield "\nSlower, for certain:\n"
        yield from table(["reader", "than", "question", "times as fast"], behind)


def changes(before, after):
    """The questions in which the first reader seems to have become faster or slower from one result to another. That is
    judged against a library that is in both, because the machine may be quicker on one day than on another. A machine
    can also be slower for one of them alone, so only a race between both builds can tell for certain.
    """
    known, now = ([name for name in result["readers"] if name != LIMIT] for result in (before, after))
    if not (common := [name for name in now[1:] if name in known[1:]]):
        raise ValueError("the two results have no other library in common")
    other, rows = common[0], []
    runs = [
        (reader, {(e["question"], e["reader"]): e for e in result["times"] if "times" in e})
        for reader, result in ((known[0], before), (now[0], after))
    ]
    for name, about in after["questions"].items():
        pairs = [(entries.get((name, other)), entries.get((name, reader))) for reader, entries in runs]
        if not all(map(all, pairs)):
            continue
        old, new = (compare(*pair) for pair in pairs)
        if new[2] < old[1] or new[1] > old[2]:
            took = [said(entry, about) for _, entry in pairs]
            gains = [f"{gain:.2f} ({low:.2f} to {high:.2f})" for gain, low, high in (old, new)]
            rows.append((new[0] / old[0], [name, *took, *gains]))
    yield f"Changes of {now[0]}, judged against {other}. It seems slower where the change is below 1.\n"
    heads = ["question", "before", "now", "times as fast before", "now", "change"]
    yield from table(heads, [[*row, f"{change:.2f}"] for change, row in sorted(rows)])


def said(entry, about):
    """The time of one thing, and the processors that were busy, if they were more than the question allows."""
    if "times" not in entry:
        return entry["failed"][:60].replace("|", "\\|")
    text = show(float(np.median(stats.by_round(entry["times"]))) / about["share"])
    busy = float(np.median([sum(cpu) / sum(took) for cpu, took in zip(entry["cpu"], entry["times"], strict=True)]))
    return f"{text}, {busy:.1f} cores" if busy > BUSY * about["threads"] else text


def compare(old, new):
    """The times of two readers in the rounds that both have."""
    rounds = min(len(old["times"]), len(new["times"]))
    return stats.speedup(old["times"][:rounds], new["times"][:rounds])


def judge(entries, new, old, target):
    """Whether `new` reached the target, and if it did not, whether the machine is the reason."""
    if "times" not in entries[new]:
        return "without an answer"
    if "times" not in entries[old]:
        return "alone"
    if compare(entries[old], entries[new])[0] >= target:
        return "at the target"
    if "times" not in entries.get(LIMIT, {}) or (above := compare(entries[new], entries[LIMIT])[0]) < BEATEN:
        return "short"
    if above <= NEAR:
        return "at the limit of the machine"
    return f"short, the machine allows {compare(entries[old], entries[LIMIT])[0]:.1f} times"
