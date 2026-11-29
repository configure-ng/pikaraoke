"""Tests for the server's side of the model workers' JSON-lines protocol."""

import io
import json

import pytest

from pikaraoke.pipeline.workers.protocol import (
    Worker,
    WorkerCancelled,
    WorkerDied,
    WorkerError,
    WorkerJob,
)


class _Process:
    """A worker process that answers with the replies given, then exits."""

    def __init__(self, replies, logs=()):
        self.stdin = io.StringIO()
        self.stdout = io.StringIO("".join(json.dumps(r) + "\n" for r in replies))
        self.stderr = io.StringIO("".join(line + "\n" for line in logs))
        self.code = None

    def poll(self):
        return self.code

    def wait(self, timeout=None):
        self.code = 0
        return 0

    def sent(self):
        return [json.loads(line) for line in self.stdin.getvalue().splitlines()]


def _worker(*replies, logs=()):
    process = _Process([{"ready": True}, *replies], logs)
    started = []

    def popen(cmd, **kwargs):
        started.append(cmd)
        return process

    lines = []
    return (
        Worker("pikaraoke.pipeline.workers.stem_worker", ["/models"], lines.append, popen),
        process,
        started,
        lines,
    )


def test_a_job_is_sent_and_its_result_returned():
    worker, process, started, _ = _worker({"ok": {"vocals_db": -3.8}})

    assert worker.call("separate", wav="/tmp/song.wav") == {"vocals_db": -3.8}
    assert process.sent() == [{"op": "separate", "wav": "/tmp/song.wav"}]
    assert started[0][1:] == ["-m", "pikaraoke.pipeline.workers.stem_worker", "/models"]


def test_a_cancelled_job_and_a_failed_job_are_told_apart():
    worker, _, _, _ = _worker({"cancelled": True}, {"error": "bad audio"})

    with pytest.raises(WorkerCancelled):
        worker.call("separate")
    with pytest.raises(WorkerError, match="bad audio"):
        worker.call("separate")


def test_a_worker_that_exits_mid_job_died():
    worker, _, _, _ = _worker()

    with pytest.raises(WorkerDied):
        worker.call("separate")
    assert not worker.is_alive()


def test_a_cancel_reaches_only_the_job_running():
    worker, process, _, _ = _worker({"ok": None})
    job = WorkerJob(worker)

    def cancel_while_running(job_id):
        job.started(job_id)
        job.cancel()

    worker.call("pitch", on_started=cancel_while_running)
    job.cancel()  # finished: nothing to stop

    assert [m["op"] for m in process.sent()] == ["pitch", "cancel"]


def test_shutting_down_kills_a_job_running():
    worker, process, _, _ = _worker({"ok": None})
    killed = []
    process.kill = lambda: killed.append(True)

    with pytest.raises(WorkerDied):
        worker.call("pitch", on_started=lambda job_id: worker.stop(wait=False))

    assert killed == [True] and not worker.is_alive()
