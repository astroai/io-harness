"""Results as tables in Markdown."""

from collections import Counter

from io_harness import stats
from io_harness.speed import show

LIMIT = "machine"  # the reader that does only what no reader can avoid
NEAR = 1.25  # a reader that needs at most so many times the time of the machine cannot get much faster
THREADS = 1.2  # processors that a question for one thread may keep busy


def render(result):
    title = f"# {result['family']}: {'answers' if result['command'] == 'parity' else 'times'}, {result['when'][:16]}\n"
    machine = result["machine"]
    about = f"{machine['processor']}, {machine['cores']} cores, {machine.get('memory_gb', '?')} GB, {machine['system']}"
    versions = "; ".join(
        f"{name}: {', '.join(f'{library} {version}' for library, version in found.items())}"
        for name, found in result["versions"].items()
    )
    body = answers(result) if result["command"] == "parity" else times(result)
    return "\n".join([title, f"{about}. {versions}\n", *body])


def table(heads, rows):
    return ["| " + " | ".join(row) + " |" for row in (heads, ["---"] * len(heads), *rows)]


def answers(result):
    verdicts = ("equal", "different", "refused", "died", "not offered", "no truth")
    counts = {name: Counter() for name in result["readers"]}
    for entry in result["answers"]:
        counts[entry["reader"]][entry["verdict"]] += 1
    yield f"Answers compared with those of {result['truth']}.\n"
    yield from table(
        ["reader", *verdicts], [[name, *(str(n[v]) for v in verdicts)] for name, n in counts.items() if n]
    )
    wrong = [entry for entry in result["answers"] if entry["verdict"] not in ("equal", "not offered")]
    if wrong:
        yield ""
        seen = {(entry["question"], entry["reader"]): entry for entry in reversed(wrong)}  # the first of each
        rows = [[e["question"], e["reader"], e["verdict"], e["detail"].replace("|", "\\|")] for e in seen.values()]
        yield from table(["question", "reader", "verdict", "why"], rows[::-1])


def times(result):
    """NEW against OLD, the first two readers, with the verdict about the target, and then against all others."""
    by_question = {}
    for entry in result["times"]:
        by_question.setdefault(entry["question"], {})[entry["reader"]] = entry
    new, *others = [name for name in result["readers"] if name != LIMIT]
    old = others[0] if others else None
    with_limit = LIMIT in result["readers"]
    rows, verdicts, gains = [], Counter(), {name: [] for name in others}
    for question, entries in by_question.items():
        share = result["shares"][question]

        def time(name, entries=entries, share=share):
            entry = entries[name]
            return stats.by_round(entry["times"]) / share if "times" in entry else None

        def said(name, entries=entries, time=time):
            return show(float(stats.np.median(time(name)))) if time(name) is not None else entries[name]["failed"][:60]

        row = [question, said(new)]
        for name in others:
            row.append(said(name))
            if time(new) is not None and time(name) is not None:
                gain, low, high = compare(entries[name], entries[new])
                gains[name].append(gain)
                row.append(f"{gain:.2f} ({low:.2f} to {high:.2f})")
            else:
                row.append("")
        if with_limit:
            row.append(said(LIMIT) if "times" in entries[LIMIT] else "")
        if old:
            verdict = judge(entries, new, old, result["target"])
            verdicts[verdict.partition(",")[0]] += 1
            row.append(verdict)
        rows.append(row)
    target = f"{result['target']:g} times"
    if old:
        yield f"{new} against {old}: " + ", ".join(f"{n} {what}" for what, n in verdicts.most_common()) + ".\n"
        for name, gained in gains.items():
            if gained:
                yield f"- {stats.geometric_mean(gained):.2f} times as fast as {name}, the mean of {len(gained)}"
        yield ""
    heads = [f"question, with {target} as the target", new]
    heads += [head for name in others for head in (name, "times as fast")]
    heads += ["the machine alone"] * with_limit + ["verdict"] * bool(old)
    yield from table(heads, rows)


def compare(old, new):
    """The times of two readers in the rounds that both have."""
    rounds = min(len(old["times"]), len(new["times"]))
    return stats.speedup(old["times"][:rounds], new["times"][:rounds])


def judge(entries, new, old, target):
    if "times" not in entries[new]:
        return "no answer"
    if "times" not in entries[old]:
        return "nothing to compare with"
    gain, low, _ = compare(entries[old], entries[new])
    if gain >= target:
        verdict = "reached"
    elif LIMIT in entries and "times" in entries[LIMIT]:
        left = 1 / compare(entries[LIMIT], entries[new])[0]  # how many times the time of the machine alone
        most = compare(entries[old], entries[LIMIT])[0]
        if left <= NEAR:
            verdict = f"at the limit, which is {most:.2f} times"
        else:
            verdict = f"short, the machine allows {most:.1f} times"
    else:
        verdict = "short"
    return verdict if low < 1 or gain >= 1 else verdict
