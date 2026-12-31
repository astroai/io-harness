"""Readers that are wrong, crash or hang, in processes of their own."""

import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from io_harness import cli, environments, report, speed
from io_harness.environments import Competitor
from io_harness.process import Died, Process

RIGHT, WRONG = f"right=right@{sys.executable}", f"wrong=wrong@{sys.executable}"


@pytest.fixture
def wrong(toy, tmp_path):
    with Process(toy, Competitor("wrong", "wrong", sys.executable), tmp_path, patience=2) as process:
        yield process


def test_parity(toy, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("io_harness.process.Process.__init__.__defaults__", (2, 0))
    output = tmp_path / "answers.json"
    failed = cli.main(["parity", toy, f"again={RIGHT.partition('=')[2]}", WRONG, "--truth", RIGHT, "-o", str(output)])
    assert failed
    found = {(e["question"], e["reader"]): e for e in json.loads(output.read_text())["answers"]}
    assert {e["verdict"] for (_, reader), e in found.items() if reader == "again"} == {"equal"}
    assert "1 of 1,000 differ, the first at (7,)" in found["all", "wrong"]["detail"]
    assert "SIGABRT" in found["all, cold", "wrong"]["detail"]
    assert found["part", "wrong"]["verdict"] == "died"
    assert found["write", "wrong"]["verdict"] == "not offered"
    assert "| again | 6 | 0 | 0 | 0 | 0 | 0 |" in capsys.readouterr().out


def test_speed(toy, tmp_path, capsys):
    again = f"again=right@{sys.executable}"
    output = tmp_path / "times.json"
    assert not cli.main(["speed", toy, RIGHT, again, "--seconds", "0.1", "-q", "reads", "-o", str(output)])
    result = json.loads(output.read_text())
    assert [e["question"] for e in result["times"]] == ["all", "all", "all, cold", "all, cold", "part", "part"]
    assert all(min(map(min, e["times"])) > 0 for e in result["times"])
    assert "as fast" in capsys.readouterr().out
    assert len(report.merge([result, json.loads(output.read_text())])) == 1


COUNTING = """
import os, threading
from toy.readers import right

class Reader(right.Reader):
    def __init__(self):
        super().__init__()
        ready, self.known = threading.Event(), []

        def wait():
            self.known.append(threading.get_native_id())
            ready.set()
            threading.Event().wait()

        threading.Thread(target=wait, daemon=True).start()  # it is there before the first question
        ready.wait()

    def numbers(self, path):
        cores = [len(os.sched_getaffinity(thread)) for thread in (0, *self.known)]
        with open("PLACE", "a") as file:
            print(*cores, file=file)
        return super().numbers(path)
"""


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="only Linux can choose cores")
def test_one_thread_gets_one_core(toy, tmp_path):
    (tmp_path / "counting.py").write_text(COUNTING.replace("PLACE", str(tmp_path / "cores")))
    counting = f"counting={tmp_path / 'counting.py'}@{sys.executable}"
    assert not cli.main(["speed", toy, counting, RIGHT, "--seconds", "0.05", "-q", "all"])
    first, *others = (tmp_path / "cores").read_text().splitlines()
    every = len(os.sched_getaffinity(0))
    assert first == f"{every} {every}"  # so that a library which counts them starts as many threads as elsewhere
    assert others.count("1 1") > 10 and set(others) <= {"1 1", first}


def test_passes_ask_everything_again(toy, monkeypatch):
    questions = [question for question in cli.choose(toy, ["reads"]) if question.timed]
    names, able = [question.name for question in questions], []
    whole = speed._race

    def only(processes, *more):
        able.append([one.competitor.name for one in processes])
        entries = whole(processes, *more)
        return entries | {name: {"failed": "no"} for name in entries if name == "bad"}

    monkeypatch.setattr(speed, "_race", only)
    readers = [environments.find(toy, f"{name}=right@{sys.executable}") for name in ("good", "bad")]
    lines = []
    first, (found, _) = speed.race(toy, readers, questions, 0.05, lines.append, passes=2)
    assert len(first[0]) == 2 * len(names)
    assert [line.partition(":")[0] for line in lines] == names * 2
    assert able == [["good", "bad"]] * len(names) + [["good"]] * len(names)
    good = [entry for entry in found if "times" in entry]
    assert len(good) == len(names) and all(len(e["times"]) == len(e["cpu"]) >= 6 for e in good)
    parts = [len(found) for found, _ in speed.race(toy, readers, questions, 0.05, lines.append, every=0)]
    assert parts == [2 * n for n in range(1, len(names) + 1)] + [2 * len(names)]


def test_whoever_waits_long_for_another_measurement_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(speed, "LOCK", str(tmp_path / "lock"))
    lines, others = [], open(speed.LOCK, "a")  # noqa: SIM115  # what waits for it closes it
    fcntl.flock(others, fcntl.LOCK_EX)

    def report(line):
        lines.append(line)
        others.close()

    monkeypatch.setattr(speed, "PATIENCE", 0.1)
    with speed._alone(report):
        assert len(lines) == 1 and speed.LOCK in lines[0]
    monkeypatch.setattr(speed, "PATIENCE", 60)
    with speed._alone(report):  # nobody has it
        pass
    assert len(lines) == 1


def test_a_slow_first_call_neither_counts_nor_changes_the_number_of_calls(monkeypatch):
    def time_(process, question, seeds, turn=None):
        times = [0.015, 0.002] + [0.001] * (len(seeds) - 2)  # as if others had left the caches of the processor cold
        return {"times": times, "cpu": times, "prepared": 0}

    monkeypatch.setattr(speed, "_time", time_)
    process, question = Mock(), SimpleNamespace(name="quick", cold=False)
    process.competitor.name = "one"
    entry = speed._race([process], question, 0.01, 0, 5)["one"]
    assert entry["times"] == [[0.001] * 20] * len(entry["times"])


def test_a_reader_that_fails_closes_its_files_before_the_others_go_on(monkeypatch):
    seen, bad, good = [], Mock(), Mock()
    bad.competitor.name, good.competitor.name = "bad", "good"
    bad.ask.side_effect = lambda *_, **__: seen.append("bad closes")

    def time_(process, question, seeds, turn=None):
        seen.append(process.competitor.name)
        return (
            {"failed": "no"}
            if process is bad
            else dict.fromkeys(("times", "cpu"), [1.0] * len(seeds)) | {"prepared": 9}
        )

    monkeypatch.setattr(speed, "_time", time_)
    entries = speed._race([bad, good], SimpleNamespace(name="cold", cold=True), 0.01, 0, 5)
    assert entries["bad"]["failed"] == "no" and "times" in entries["good"]
    assert seen[:3] == ["bad", "bad closes", "good"]


LEAVING = """
from toy.readers import right


class Panic(BaseException):
    pass


class Reader(right.Reader):
    def numbers(self, path):
        raise Panic("at 4096")
"""


def test_a_reader_works_again_after_its_death(wrong):
    with pytest.raises(Died, match="no answer in 2 s"):
        wrong.ask("answer", question="part", seed=0, path=str(wrong.folder / "x"))
    assert "seconds" in wrong.ask("answer", question="all", seed=0, path=str(wrong.folder / "x"))


def test_a_reader_that_leaves_says_why(toy, tmp_path):
    (tmp_path / "leaving.py").write_text(LEAVING)
    leaving = Competitor("leaving", str(tmp_path / "leaving.py"), sys.executable)
    with (
        Process(toy, leaving, tmp_path) as process,
        pytest.raises(Died, match=r"^ended with status 1: .*Panic: at 4096$"),
    ):
        process.ask("answer", question="all", seed=0, path=str(tmp_path / "x"))


def test_a_reader_is_stopped_while_nobody_asks(wrong):
    wrong.start()
    until = time.monotonic() + 5  # the signal needs a moment on a busy machine
    while state(wrong._process.pid) != "T":
        assert time.monotonic() < until


def state(pid):
    return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0]


def test_workers_end_with_the_harness(toy, tmp_path):
    code = (
        "import sys; from io_harness.process import Process; from io_harness.environments import Competitor\n"
        f"p = Process({toy!r}, Competitor('wrong', 'wrong', sys.executable), {str(tmp_path)!r}); p.start()\n"
        "print(p._process.pid, flush=True); input()"
    )
    harness = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    worker = int(harness.stdout.readline())
    harness.kill()
    harness.communicate()
    for _ in range(50):
        try:
            os.kill(worker, 0)
            if state(worker) == "Z":
                return
        except (ProcessLookupError, FileNotFoundError):
            return
        time.sleep(0.1)
    os.kill(worker, signal.SIGKILL)
    pytest.fail("the worker is still there")


def test_an_unknown_question_or_family_is_an_error(toy):
    for words in (["parity", toy, RIGHT, "--truth", RIGHT, "-q", "nothing"], ["parity", "nothing", "x"]):
        with pytest.raises(SystemExit):
            cli.main(words)


HASTY = """
import os
from toy.readers import right

class Reader(right.Reader):
    def numbers(self, path):
        try:
            return super().numbers(path)
        except Exception:
            os.abort()
"""


def test_damage(toy, tmp_path):
    (tmp_path / "hasty.py").write_text(HASTY)
    hasty = f"hasty={tmp_path / 'hasty.py'}@{sys.executable}"
    output, keep = tmp_path / "damage.json", tmp_path / "kept"
    asked = ["damage", toy, f"again={RIGHT.partition('=')[2]}", hasty, "--truth", RIGHT, "-q", "all"]
    failed = cli.main([*asked, "--tries", "25", "--keep", str(keep), "-o", str(output)])
    assert failed
    found = json.loads(output.read_text())["entries"]
    verdicts = {name: [e["verdict"] for e in found if e["reader"] == name] for name in ("again", "hasty")}
    assert set(verdicts["again"]) == {"refused", "same"}
    # The two see the same files, and the hasty one falls over those that the other refuses.
    assert verdicts["hasty"] == [{"refused": "crashed"}.get(verdict, verdict) for verdict in verdicts["again"]]
    assert len(list(keep.iterdir())) == verdicts["hasty"].count("crashed")


def test_vary(toy, tmp_path, capsys):
    hasty = f"hasty={Path(__file__).parent / 'toy' / 'readers' / 'wrong.py'}@{sys.executable}"
    output, keep = tmp_path / "vary.json", tmp_path / "kept"
    asked = ["vary", toy, f"again={RIGHT.partition('=')[2]}", hasty, "--truth", RIGHT, "--tries", "8", "--first", "3"]
    assert cli.main([*asked, "-j", "2", "--keep", str(keep), "-o", str(output)])
    found = json.loads(output.read_text())["entries"]
    assert [entry["try"] for entry in found[::2]] == [4, 5, 6, 7, 8, 9, 10]  # the library cannot write the first one
    assert "no file for try 3: OSError" in capsys.readouterr().err
    assert {entry["verdict"] for entry in found if entry["reader"] == "again"} == {"equal"}
    assert "different" in {entry["verdict"] for entry in found if entry["reader"] == "hasty"}
    assert all(path.suffix == ".npy" for path in keep.iterdir())


LATE = """
import time
from toy.readers import right

class Reader(right.Reader):
    def part(self, opened, start, stop):
        time.sleep(0.03)
        return super().part(opened, start, stop)
"""


def test_sweep(toy, tmp_path, capsys):
    (tmp_path / "slow.py").write_text(LATE)
    slow, again = f"slow={tmp_path / 'slow.py'}@{sys.executable}", f"again={RIGHT.partition('=')[2]}"
    output = tmp_path / "sweep.json"
    assert not cli.main(["sweep", toy, slow, again, "--truth", RIGHT, "-j", "2", "--drop", "-o", str(output)])
    found = json.loads(output.read_text())["entries"]
    assert [entry["file"] for entry in found] == ["another"] * 6 + ["one more"] * 6
    assert {entry["verdict"] for entry in found} == {"equal"}
    assert {(e["question"], e["reader"]) for e in found if "slower" in e} == {("a part", "slow")}
    assert not list((tmp_path / "data").rglob("more/*.npy"))
    assert "| slow | 6 | 0 | 0 | 0 | 0 | 0 | 2 |" in capsys.readouterr().out


def test_sweep_finds_faults(toy, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("io_harness.sweep.PATIENCE", 2)
    assert cli.main(["sweep", toy, WRONG, "--truth", RIGHT, "-f", "ano*"])
    printed = capsys.readouterr()
    assert "- another: all numbers: wrong: different" in printed.out
    assert "1 of 1,000 differ, the first at (7,)" in printed.out
    assert "- another: a part: wrong: died" in printed.out
    assert "- another: another file with them: wrong: different: numbers: " in printed.out
    assert "another: 3 answers, 3 to look at" in printed.err
    with pytest.raises(SystemExit):
        cli.main(["sweep", toy, WRONG, "--truth", RIGHT, "-f", "nobody"])
    assert "no file in more.toml is like 'nobody'" in capsys.readouterr().err


def test_damage_of_many_files(toy, tmp_path):
    output, again = tmp_path / "damage.json", f"again={RIGHT.partition('=')[2]}"
    asked = ["damage", toy, again, "--truth", RIGHT, "--more", "--tries", "12", "-o", str(output)]
    cli.main(["sweep", toy, again, "--truth", RIGHT])  # which fetches them
    assert not cli.main(asked)
    found = json.loads(output.read_text())["entries"]
    assert {entry["question"].partition(":")[0] for entry in found} == {"another", "one more"}
    assert {entry["verdict"] for entry in found} <= {"refused", "same"}
    with pytest.raises(SystemExit):
        cli.main([*asked, "--live"])


MAPPED = """
import numpy as np
from toy.readers import right

class Reader(right.Reader):
    def open(self, path):
        return np.load(path, mmap_mode="r")

    def part(self, opened, start, stop):
        return np.array(opened[start:stop])
"""


def test_files_that_change(toy, tmp_path):
    (tmp_path / "mapped.py").write_text(MAPPED)
    again, mapped = f"again={RIGHT.partition('=')[2]}", f"mapped={tmp_path / 'mapped.py'}@{sys.executable}"
    output = tmp_path / "live.json"
    asked = ["--truth", RIGHT, "--live", "-o", str(output)]
    cli.main(["damage", toy, again, *asked, "-q", "all", "-q", "part", "--tries", "12"])
    found = json.loads(output.read_text())["entries"]
    found = [entry for entry in found if entry["damage"].startswith("cut")]  # NumPy may mix two versions
    assert {"refused", "same"} == {entry["verdict"] for entry in found}
    assert all(entry["verdict"] == "same" for entry in found if "written anew" in entry["damage"])
    assert cli.main(["damage", toy, mapped, *asked, "-q", "part", "--tries", "40"])
    fates = [entry["verdict"] for entry in json.loads(output.read_text())["entries"]]
    assert "crashed" in fates


CARELESS = """
import numpy as np
from toy.readers import right

class Reader(right.Reader):
    def numbers(self, path):
        with open(path, "rb") as file:
            shape = self.shape = getattr(self, "shape", None) or np.load(path).shape
            data = bytearray(int(np.prod(shape)) * 8)
            file.seek(128)
            file.readinto(data)  # whatever is missing stays 0
        return np.frombuffer(data).reshape(shape)
"""


def test_wrong_numbers_while_a_file_changes(toy, tmp_path):
    (tmp_path / "careless.py").write_text(CARELESS)
    output = tmp_path / "live.json"
    careless = f"careless={tmp_path / 'careless.py'}@{sys.executable}"
    asked = ["--truth", RIGHT, "--live", "-o", str(output), "-q", "all", "--tries", "12"]
    assert cli.main(["damage", toy, careless, *asked])
    assert "torn" in [entry["verdict"] for entry in json.loads(output.read_text())["entries"]]


SLOW = """
import time
import numpy as np
from toy.readers import right

class Reader(right.Reader):
    def numbers(self, path):
        whole = np.load(path)
        first = whole[: len(whole) // 2].copy()
        time.sleep(0.01)
        return np.concatenate([first, np.load(path)[len(whole) // 2 :]])
"""


KEEPING = """
import numpy as np
from toy.readers import right

class Reader(right.Reader):
    def numbers(self, path):
        now = np.load(path)
        self.first = getattr(self, "first", now[: len(now) // 2])
        return np.concatenate([self.first, now[len(now) // 2 :]])
"""


@pytest.mark.parametrize(("code", "kind"), [(SLOW, "overwritten"), (SLOW, "midst"), (KEEPING, "edited")])
def test_a_mix_of_two_versions(toy, tmp_path, code, kind):
    (tmp_path / "mixing.py").write_text(code)
    output = tmp_path / "live.json"
    mixing = f"mixing={tmp_path / 'mixing.py'}@{sys.executable}"
    asked = ["--truth", RIGHT, "--live", "--kind", kind, "-o", str(output), "-q", "all", "--tries", "6"]
    assert cli.main(["damage", toy, mixing, *asked])
    assert "mixed" in [entry["verdict"] for entry in json.loads(output.read_text())["entries"]]


def test_a_file_that_its_own_library_changes(toy, tmp_path):
    again, output = f"again={RIGHT.partition('=')[2]}", tmp_path / "live.json"
    asked = ["--truth", RIGHT, "--live", "--kind", "edited", "-o", str(output), "-q", "all", "--tries", "3"]
    assert not cli.main(["damage", toy, again, *asked])
    (entry, *_) = json.loads(output.read_text())["entries"]
    assert entry["verdict"] == "another"
    assert entry["damage"].startswith("one more everywhere")


LONELY = """
import os, threading, time
from toy.readers import right

class Reader(right.Reader):
    numbers_of, busy = None, 0

    def numbers(self, path):
        self.pid = getattr(self, "pid", os.getpid())
        if self.pid != os.getpid():
            raise RuntimeError("my threads are gone")
        self.busy += 1
        time.sleep(0.05)
        numbers = super().numbers(path) + (self.busy - 1)
        self.busy -= 1
        return numbers
"""


@pytest.mark.parametrize(("way", "why"), [("threads", "get different answers"), ("fork", "my threads are gone")])
def test_other_ways_to_ask(toy, tmp_path, way, why):
    (tmp_path / "lonely.py").write_text(LONELY)
    lonely, output = f"lonely={tmp_path / 'lonely.py'}@{sys.executable}", tmp_path / "answers.json"
    again = f"again={RIGHT.partition('=')[2]}"
    asked = ["parity", toy, again, lonely, "--truth", RIGHT, "-q", "all", "-q", "write", "-o", str(output)]
    assert not cli.main(asked)
    assert cli.main([*asked, "--way", way])
    found = {(e["question"], e["reader"]): e for e in json.loads(output.read_text())["answers"]}
    assert found["all", "again"]["verdict"] == "equal" and found["write", "again"]["verdict"] == "not offered"
    assert found["all", "lonely"]["verdict"] == "refused" and why in found["all", "lonely"]["detail"]


FORGETFUL = """
from toy.readers import right

class Reader(right.Reader):
    asked = 0

    def part(self, *asked, **named):
        self.asked += 1
        return super().part(*asked, **named) + (self.asked == 30)
"""


def test_a_wrong_answer_among_many(toy, tmp_path):
    (tmp_path / "forgetful.py").write_text(FORGETFUL)
    forgetful, output = f"forgetful={tmp_path / 'forgetful.py'}@{sys.executable}", tmp_path / "answers.json"
    again = f"again={RIGHT.partition('=')[2]}"
    asked = ["parity", toy, again, forgetful, "--truth", RIGHT, "-o", str(output)]
    assert not cli.main([*asked, "-q", "part"])
    assert cli.main([*asked, "--way", "often"])
    found = {(e["question"], e["reader"]): e for e in json.loads(output.read_text())["answers"] if not e["draw"]}
    assert "another answer than the first time" in found["part", "forgetful"]["detail"]
    assert {e["verdict"] for (question, reader), e in found.items() if reader == "again"} == {"equal", "not offered"}
    assert found["write", "again"]["verdict"] == "not offered"


SLOWER = """
import time
from toy.readers import right

class Reader(right.Reader):
    def numbers(self, path):
        time.sleep(0.002)
        return super().numbers(path)
"""


def test_gate(toy, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("io_harness.process.Process.__init__.__defaults__", (2, 0))
    reader = tmp_path / "slower.py"
    reader.write_text(SLOWER)
    short = ["-q", "all", "--seconds", "0.05", "--truth", RIGHT]
    assert not cli.main(["gate", toy, f"again={RIGHT.partition('=')[2]}", RIGHT, "--slower", "3", *short])
    assert "PASS: of 1 questions" in capsys.readouterr().out
    assert cli.main(["gate", toy, f"slower={reader}@{sys.executable}", RIGHT, *short])
    assert "FAIL: of 1 questions, 0 wrong, 1 slower" in capsys.readouterr().out
    assert cli.main(["gate", toy, WRONG, RIGHT, *short])
    assert "all: different" in capsys.readouterr().out


def test_untouched(toy, capsys):
    cli.main(["untouched", toy, RIGHT, "numpy"])
    count, *names = capsys.readouterr().out.splitlines()
    assert "public names that one can call" in count
    assert "numpy:nextafter" in names and not {"numpy:load", "numpy:save"} & set(names)
