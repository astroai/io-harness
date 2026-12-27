"""The server that is far away, slow, or in trouble."""

import time
import urllib.error
import urllib.request

import pytest

from io_harness import server

CONTENT = bytes(range(256)) * 1000


@pytest.fixture
def ask(tmp_path, monkeypatch):
    monkeypatch.setenv("IO_HARNESS_DATA", str(tmp_path))
    (tmp_path / "some").mkdir()
    (tmp_path / "some/file name").write_bytes(CONTENT)
    monkeypatch.setattr(server, "_running", {})

    def ask(way, **headers):
        request = urllib.request.Request(f"{server.address()}/{way}/7/some/file%20name", headers=headers)
        with urllib.request.urlopen(request, timeout=10) as answer:
            return answer.status, answer.read()

    yield ask
    for process, _ in server._running.values():
        process.stdin.close()  # which is what ends it
        assert process.wait(5) == 0


def test_parts(ask):
    assert ask("plain") == (200, CONTENT)
    assert ask("plain", Range="bytes=5-9") == (206, CONTENT[5:10])
    assert ask("plain", Range="bytes=-3") == (206, CONTENT[-3:])
    assert ask("plain", Range="bytes=255990-") == (206, CONTENT[255990:])
    assert ask("whole", Range="bytes=5-9") == (200, CONTENT)
    assert ask("silent") == (200, CONTENT)
    with pytest.raises(urllib.error.HTTPError, match="416"):
        ask("plain", Range="bytes=256000-")


def test_troubles_happen_once(ask):
    for way, status in (("busy", "503"), ("limited", "429"), ("failing", "500")):
        with pytest.raises(urllib.error.HTTPError, match=status):
            ask(way)
        assert ask(way) == (200, CONTENT)
    with pytest.raises(Exception, match="100000 bytes read"):
        ask("breaking")
    assert ask("breaking") == (200, CONTENT)


def test_distance(ask):
    ask("plain")
    start = time.monotonic()
    ask("far")
    assert time.monotonic() - start > 0.06  # to connect, and to ask


def test_which_file(tmp_path, monkeypatch):
    monkeypatch.setenv("IO_HARNESS_DATA", str(tmp_path))
    for url in "http://127.0.0.1:80/far/7/a/b%20c", "s3://far/7/a/b%20c":
        assert server.local(url) == str(tmp_path / "a/b c")
