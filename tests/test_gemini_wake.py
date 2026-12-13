"""Offline checks for the per-file trigger. No credentials, HTTP or paid operations."""

from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import MagicMock, Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "cloud/gemini")]
pytest.importorskip("google.cloud.storage")
from google.api_core.exceptions import PreconditionFailed
import gemini_job as gj
import gemini_wake as client
import wake
import worker

FOLDER = "private-queue-1234"
FILE = "job-file-000001"
JOB = "projects/fixture/locations/us-central1/jobs/a2n-gemini"
URL = "https://a2n-wake-123457.us-central1.run.app"


@pytest.fixture
def pending(tmp_path):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"simulated audio")
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/gemini_job.py"),
            "--input",
            str(audio),
            "--drive-id",
            "recording-id",
            "--workdir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    path = Path(result.stdout.strip())
    d = gj.sha256(path)
    meta = dict(
        id=FILE,
        version="1",
        name=path.name,
        parents=[FOLDER],
        size=str(path.stat().st_size),
        mimeType="application/json",
        createdTime=datetime.now(timezone.utc).isoformat(),
        sha256Checksum=d,
    )
    return path, meta


@pytest.fixture
def https_transport(monkeypatch):
    # Exercise the real opener and handlers without opening a socket.
    response = MagicMock(status=202, code=202)
    response.__enter__.return_value = response
    transport = Mock(return_value=response)
    monkeypatch.setattr(client.urllib.request.HTTPSHandler, "https_open", transport)
    return transport


def test_on_demand_handshake_without_api_key(pending, https_transport, monkeypatch):
    path, meta = pending
    payload = json.loads(path.read_bytes())
    assert len(payload["nonce"]) == 64
    monkeypatch.setenv("https_proxy", "http://proxy.invalid:8080")
    monkeypatch.setenv("no_proxy", "")
    client.wake(URL + "/", FILE, path)
    https_transport.assert_called_once()
    request = https_transport.call_args.args[0]
    assert request.host == "proxy.invalid:8080"
    assert request.timeout == 60
    assert (request.get_method(), request.full_url) == ("POST", URL + "/wake")
    assert request.get_header("Content-type") == "application/json"
    body = request.data.decode()
    assert json.loads(body) == {"id": FILE, "sha256": gj.sha256(path)}
    assert payload["nonce"] not in body and payload["file_id"] not in body
    drive, cloud, bucket = Mock(), Mock(), Mock()
    drive.get.return_value.status_code = 200
    drive.get.return_value.json.return_value = meta
    cloud.post.return_value.status_code = 200
    code = wake.launch(FILE, gj.sha256(path), drive, cloud, bucket, FOLDER, JOB)
    assert code.startswith("202")
    cloud.post.assert_called_once_with(
        "https://run.googleapis.com/v2/" + JOB + ":run",
        json={},
        timeout=20,
        allow_redirects=False,
    )
    marker = gj.ticket(FILE, gj.sha256(path))
    bucket.blob.assert_called_once_with(marker)
    assert (
        bucket.blob.return_value.upload_from_string.call_args.kwargs[
            "if_generation_match"
        ]
        == 0
    )
    bucket.blob.return_value.upload_from_string.side_effect = PreconditionFailed(
        "duplicate"
    )
    assert wake.launch(
        FILE, gj.sha256(path), drive, cloud, bucket, FOLDER, JOB
    ).startswith("409")
    assert cloud.post.call_count == 1


@pytest.mark.parametrize("code", [200, 302, 307, 403, 409, 503])
def test_wake_does_not_redirect_or_retry(pending, https_transport, code):
    path, meta = pending
    response = https_transport.return_value
    response.code = response.status = code
    response.info.return_value = {"location": "https://other.invalid/"}
    with pytest.raises(RuntimeError, match=f"Wake HTTP {code}") as exc:
        client.wake(URL, FILE, path)
    https_transport.assert_called_once()
    assert meta["sha256Checksum"] not in str(exc.value)
    assert FILE not in str(exc.value)


@pytest.mark.parametrize(
    "bad",
    [
        {"parents": ["foreign-folder"]},
        {"trashed": True},
        {"name": "recording.wav"},
        {"mimeType": "application/vnd.google-apps.shortcut"},
        {"size": "1025"},
        {"sha256Checksum": "f" * 64},
        {"createdTime": "2001-01-01T00:00:01Z"},
        {"createdTime": "not-a-date"},
    ],
)
def test_refuse_invalid_or_expired_proof_before_launch(pending, bad):
    path, meta = pending
    drive, cloud, bucket = Mock(), Mock(), Mock()
    drive.get.return_value.status_code = 200
    drive.get.return_value.json.return_value = dict(meta, **bad)
    assert wake.launch(
        FILE, gj.sha256(path), drive, cloud, bucket, FOLDER, JOB
    ).startswith("403")
    cloud.post.assert_not_called()
    bucket.blob.assert_not_called()


def test_only_exact_submitted_bytes_can_be_transcribed(pending):
    path, meta = pending
    queue = worker.Queue(Mock(), FOLDER)

    def get(key, **params):
        r = Mock()
        if key == "/" + FOLDER:
            r.json.return_value = {
                "mimeType": "application/vnd.google-apps.folder",
                "capabilities": {"canEdit": True},
            }
        elif not key:
            r.json.return_value = {"files": [meta]}
        else:
            r.raw.read.return_value = path.read_bytes()
        return r

    queue.get = get
    bucket = Mock()
    marker = gj.ticket(FILE, gj.sha256(path))
    current = Mock(updated=datetime.now(timezone.utc))
    bucket.get_blob.side_effect = lambda k: current if k == marker else None
    authorized = list(queue.pending(bucket))
    assert len(authorized) == 1 and "nonce" not in authorized[0][1]
    current.updated -= timedelta(seconds=601)
    assert list(queue.pending(bucket)) == []
    current.updated += timedelta(seconds=601)
    path.write_bytes(path.read_bytes() + b"\n")
    assert list(queue.pending(bucket)) == []
    assert len(list(queue.pending())) == 1  # owner-only manual fallback


def test_reject_urls_and_payload_overrides(pending):
    path, meta = pending
    for bad in [
        "http://a2n-wake-test.run.app",
        "https://wrong.run.app",
        URL + "/other",
        URL + "@evil.example",
    ]:
        with pytest.raises(ValueError):
            client.wake(bad, FILE, path)
    body = json.dumps({"id": FILE, "sha256": gj.sha256(path), "job": "other"}).encode()
    env = {
        "PATH_INFO": "/wake",
        "REQUEST_METHOD": "POST",
        "CONTENT_TYPE": "application/json",
        "CONTENT_LENGTH": str(len(body)),
        "wsgi.input": io.BytesIO(body),
    }
    assert wake.handle(env).startswith("400")
    assert wake.handle(dict(env, REQUEST_METHOD="GET")).startswith("404")
