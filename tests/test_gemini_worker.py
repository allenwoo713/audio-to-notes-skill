"""Offline integration with real codec and Google API-shaped test doubles."""

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import wave
from unittest.mock import Mock
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "cloud/gemini")]
pytest.importorskip(
    "google.cloud.storage",
    reason="Install cloud/gemini/requirements.txt for worker tests",
)
import worker
import gemini_job as gj
from gemini_meeting import assemble

FOLDER = "folder-0001"
AUDIO = "audio-00001"
FAKE = "dummy-value-for-tests"


class Blob:
    def __init__(self, d, name):
        self.d, self.name = d, name
        self.generation = 0

    def exists(self):
        return self.name in self.d

    def upload_from_string(self, data, if_generation_match):
        assert if_generation_match == self.generation
        self.data = data
        self.updated = datetime.now(timezone.utc)
        self.generation += 1
        self.d[self.name] = self

    def download_as_text(self, if_generation_match):
        assert if_generation_match == self.generation
        return self.data

    def download_as_bytes(self):
        return self.data.encode()

    def delete(self, if_generation_match):
        assert if_generation_match == self.generation
        del self.d[self.name]


class Bucket(dict):
    def blob(self, name):
        return self.get(name, Blob(self, name))

    def get_blob(self, name):
        return self.get(name)


def test_private_quota_and_lock():
    ledger = worker.Ledger(Bucket(), 1)
    lock = ledger.acquire()
    assert lock and ledger.acquire() is None
    ledger.reserve(40)
    ledger.reserve(20)
    with pytest.raises(worker.Failure, match="DAILY_LIMIT"):
        ledger.reserve(1)
    lock.delete(if_generation_match=lock.generation)
    assert ledger.acquire()


def test_no_arbitrary_urls_or_callback_targets():
    with pytest.raises(ValueError):
        gj.task("https://elsewhere/", "a" * 64)
    with pytest.raises(worker.Failure):
        worker.Queue(None, "invalid' or trashed")
    q = worker.Queue(Mock(), FOLDER)
    q.get = Mock(return_value=Mock(**{"json.return_value": {"parents": ["external"]}}))
    with pytest.raises(worker.Failure, match="OUTSIDE_QUEUE"):
        q.metadata(AUDIO)
    q.metadata = Mock(return_value={"version": "2"})
    with pytest.raises(worker.Failure, match="TASK_CHANGED"):
        q.reply({"id": "job", "version": "1"}, dict(status="done"))
    q.session.patch.assert_not_called()


def test_pending_filter_and_same_file_reply():
    task = gj.task(AUDIO, "b" * 64)
    name = gj.filename(task)
    files = [
        dict(
            id=k,
            name=name,
            parents=[FOLDER],
            version="1",
            mimeType="application/json",
            size="202",
        )
        for k in ("extra-field", "ok")
    ]

    def get(path, **kwargs):
        result = Mock()
        if path == "/" + FOLDER:
            result.json.return_value = {
                "mimeType": "application/vnd.google-apps.folder",
                "capabilities": {"canEdit": True},
            }
        elif path == "":
            result.json.return_value = {"files": files}
        elif kwargs.get("alt") == "media":
            data = task if path == "/ok" else dict(task, model="not-allowed")
            result.raw.read.return_value = json.dumps(data).encode()
        else:
            result.json.return_value = files[1]
        return result

    session = Mock()
    session.patch.return_value.status_code = 200
    queue = worker.Queue(session, FOLDER)
    queue.get = get
    assert list(queue.pending()) == [(files[1], task)]
    queue.reply(files[1], dict(status="done"))
    assert session.patch.call_args.args[0].endswith("/ok")
    assert not session.patch.call_args.kwargs["allow_redirects"]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Requires system ffmpeg")
def test_worker_to_box_no_network_and_reuse(monkeypatch, tmp_path, capsys):
    original = tmp_path / "fixture.wav"
    with wave.open(str(original), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(bytes(32000))
    job = gj.task(AUDIO, gj.sha256(original))
    ledger = worker.Ledger(Bucket(), 10)
    queue = Mock()
    queue.pending.return_value = [({"id": "only-job"}, job)]
    queue.download.side_effect = lambda j, dest: shutil.copyfile(original, dest)
    response = Mock(status_code=200)
    response.json.return_value = {
        "candidates": [
            {
                "finishReason": "STOP",
                "content": {
                    "parts": [
                        {
                            "audioTranscription": {
                                "text": "对。",
                                "speakerLabel": "spk:0",
                                "words": [
                                    dict(word="对", startOffset="0s", endOffset="1s")
                                ],
                            }
                        }
                    ]
                },
            }
        ]
    }
    post = Mock(return_value=response)
    monkeypatch.setattr(worker.requests, "post", post)
    worker.run(queue, ledger, FAKE)
    worker.run(queue, ledger, FAKE)
    assert post.call_count == 1
    assert post.call_args.args == (worker.API,)
    kwargs = post.call_args.kwargs
    assert not kwargs["allow_redirects"] and kwargs["headers"] == {
        "x-goog-api-key": FAKE
    }
    cfg = kwargs["json"]["generationConfig"]["audioTranscriptionConfig"]
    assert cfg == {"mode": "VERBATIM", "diarization": True, "wordTimestamp": True}
    assert FAKE not in json.dumps(kwargs["json"])
    packet = queue.reply.call_args.args[1]
    assert packet["status"] == "done"
    result = tmp_path / "done.json"
    result.write_text(json.dumps(packet))
    rows, _ = assemble(
        result, gj.sha256(original), 16000, [dict(start=0, end=1, speaker="发言人1")]
    )
    assert rows[0]["speaker"] == "发言人1" and rows[0]["text"] == "对。"
    assert FAKE not in result.read_text() + capsys.readouterr().out


def test_prepaid_balance_error_stops_at_first_chunk(monkeypatch, capsys):
    job = gj.task(AUDIO, "a" * 64)
    queue = Mock()
    meta = {"id": "first-job"}
    queue.pending.return_value = [(meta, job)]

    def decode(raw, dest):
        dest.write_bytes(bytes(4 * worker.RATE))
        return 2 * worker.RATE

    monkeypatch.setattr(worker, "decode", decode)
    monkeypatch.setattr(worker, "encode", lambda pcm: ("audio/wav", b"fixture"))
    monkeypatch.setattr(worker, "plan", lambda n: [(0, n // 2), (n // 2, n)])
    post = Mock(return_value=Mock(status_code=402, text=FAKE))
    monkeypatch.setattr(worker.requests, "post", post)
    worker.run(queue, worker.Ledger(Bucket(), 10), FAKE)
    post.assert_called_once()
    queue.reply.assert_called_once_with(
        meta, dict(job, status="error", code="GEMINI_HTTP_402")
    )
    assert FAKE not in capsys.readouterr().out


def test_error_does_not_echo_secrets(capsys):
    queue = Mock()
    queue.pending.return_value = [({}, gj.task(AUDIO, "c" * 64))]
    queue.download.side_effect = RuntimeError("transport diagnostic " + FAKE)
    worker.run(queue, worker.Ledger(Bucket(), 10), FAKE)
    assert queue.reply.call_args.args[1]["code"] == "WORKER_ERROR"
    assert FAKE not in str(queue.reply.call_args) + capsys.readouterr().out
