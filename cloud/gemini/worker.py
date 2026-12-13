"""Private Cloud Run Job. Only small, explicitly queued requests can trigger ASR."""

import base64
import hashlib
from datetime import datetime, timezone
import sys
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

import requests
from gemini_job import (
    MODEL,
    RATE,
    VERSION,
    filename,
    parse_response,
    plan,
    sha256,
    task,
    ticket,
)

API = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
DRIVE = "https://www.googleapis.com/drive/v3/files"
FIELDS = "id,name,parents,mimeType,size,trashed,version,sha256Checksum,headRevisionId"
MAX_BYTES = 512 * 1024 * 1024
MAX_SECONDS = 4 * 3600


class Failure(Exception):
    """Only static codes are safe to report to Drive or to the job log."""


def encode(pcm):
    def convert(codec):
        return subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-f",
                "s16le",
                "-ar",
                str(RATE),
                "-ac",
                "1",
                "-i",
                "pipe:0",
                *codec,
                "pipe:1",
            ],
            input=pcm,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=120,
        ).stdout

    flac = convert(["-f", "flac"])
    if len(flac) <= 14_000_000:
        return "audio/flac", flac
    return "audio/mp3", convert(["-b:a", "96k", "-f", "mp3"])


def decode(source, dest):
    # Only local audio containers. No network protocols, playlists or child credentials.
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            "mp3,mov,flac,ogg,wav,aac,matroska",
            "-i",
            str(source),
            "-vn",
            "-map",
            "0:a:0",
            "-ar",
            str(RATE),
            "-ac",
            "1",
            "-t",
            str(MAX_SECONDS + 1),
            "-f",
            "s16le",
            str(dest),
        ],
        env={"PATH": os.defpath},
        check=True,
        stderr=subprocess.DEVNULL,
        timeout=600,
    )
    size = dest.stat().st_size // 2
    if not 0 < size <= MAX_SECONDS * RATE:
        raise Failure("DURATION_LIMIT")
    return size


def recognize(pcm, key):
    mime, audio = encode(pcm)
    body = {
        "contents": [
            {
                "parts": [
                    {
                        "inlineData": {
                            "mimeType": mime,
                            "data": base64.b64encode(audio).decode("ascii"),
                        }
                    }
                ]
            }
        ],
        "generationConfig": {
            "audioTranscriptionConfig": {
                "mode": "VERBATIM",
                "diarization": True,
                "wordTimestamp": True,
            }
        },
    }
    # No arbitrary endpoint, redirects, caller-provided headers or request logging.
    response = requests.post(
        API,
        headers={"x-goog-api-key": key},
        json=body,
        timeout=(10, 420),
        allow_redirects=False,
    )
    if response.status_code != 200:
        raise Failure(f"GEMINI_HTTP_{int(response.status_code)}")
    try:
        return parse_response(response.json(), len(pcm) / (2 * RATE))
    except (ValueError, TypeError, KeyError, AttributeError):
        raise Failure("INVALID_TRANSCRIPTION") from None


class Ledger:
    """Only the private worker can write cache entries or change daily reservations."""

    def __init__(self, bucket, minutes):
        self.bucket = bucket
        self.cap = minutes * 60

    def reserve(self, seconds):
        from google.api_core.exceptions import PreconditionFailed

        day = datetime.now(timezone.utc).date().isoformat()
        blob = self.bucket.blob("usage/" + day)
        for _ in range(6):
            try:
                obj = self.bucket.get_blob(blob.name)
                n = (
                    int(obj.download_as_text(if_generation_match=obj.generation))
                    if obj
                    else 0
                )
                if n + seconds > self.cap:
                    raise Failure("DAILY_LIMIT")
                blob.upload_from_string(
                    str(n + seconds), if_generation_match=obj.generation if obj else 0
                )
                return
            except PreconditionFailed:
                continue
        raise Failure("BUSY")

    def acquire(self, audio_hash=None):
        from google.api_core.exceptions import PreconditionFailed

        blob = self.bucket.blob("locks/" + audio_hash if audio_hash else "poll.lock")
        try:
            old = self.bucket.get_blob(blob.name)
            if old and time.time() - old.updated.timestamp() < 3900:
                return None
            blob.upload_from_string(
                "busy", if_generation_match=old.generation if old else 0
            )
            return blob
        except PreconditionFailed:
            return None

    def transcribe(self, path, samples, job, key):
        parts = []
        last = -100.0
        windows = list(plan(samples))
        with path.open("rb") as src:
            for index, (start, end) in enumerate(windows, 1):
                name = f"parts/{MODEL}/v{VERSION}/{job['audio_sha256']}/{start}-{end}"
                blob = self.bucket.blob(name)
                if blob.exists():
                    words = json.loads(blob.download_as_bytes())
                    source = "CACHED"
                else:
                    src.seek(start * 2)
                    pcm = src.read((end - start) * 2)
                    if len(pcm) != (end - start) * 2:
                        raise Failure("SHORT_AUDIO")
                    # Pace long chunks. Reserve cost before every attempted API call.
                    time.sleep(max(0, 22 - (time.monotonic() - last)))
                    self.reserve(math.ceil((end - start) / RATE))
                    last = time.monotonic()
                    words = recognize(pcm, key)
                    blob.upload_from_string(
                        json.dumps(words, ensure_ascii=False), if_generation_match=0
                    )
                    source = "SAVED"
                print(f"PART {index}/{len(windows)} {source}", flush=True)
                parts.append(dict(start=start, end=end, words=words))
        return dict(job, status="done", model=MODEL, samples=samples, parts=parts)


def drive_session():
    import google.auth
    from google.auth import impersonated_credentials
    from google.auth.transport.requests import AuthorizedSession

    source, _ = google.auth.default(
        scopes=["https://www.googleapis.com/auth/cloud-platform"]
    )
    token = impersonated_credentials.Credentials(
        source_credentials=source,
        target_principal=os.environ["DRIVE_ACCOUNT"],
        target_scopes=["https://www.googleapis.com/auth/drive"],
        lifetime=1800,
    )
    return AuthorizedSession(token)


def checked(response):
    if not 200 <= response.status_code < 300:
        raise Failure(f"DRIVE_HTTP_{int(response.status_code)}")
    return response


class Queue:
    def __init__(self, session, folder):
        if not re.fullmatch(r"[\w-]{10,180}", folder, re.ASCII):
            raise Failure("INVALID_FOLDER")
        self.folder = folder
        self.session = session

    def get(self, path, **params):
        return checked(
            self.session.get(
                DRIVE + path,
                params=params,
                allow_redirects=False,
                timeout=(10, 120),
                stream=True,
            )
        )

    def metadata(self, file_id):
        meta = self.get("/" + file_id, fields=FIELDS).json()
        if meta.get("trashed") or meta.get("parents") != [self.folder]:
            raise Failure("OUTSIDE_QUEUE")
        return meta

    def pending(self, authorized_bucket=None):
        folder = self.get(
            "/" + self.folder, fields="mimeType,trashed,capabilities(canEdit)"
        ).json()
        if (
            folder.get("trashed")
            or folder.get("mimeType") != "application/vnd.google-apps.folder"
            or not folder.get("capabilities", {}).get("canEdit")
        ):
            raise Failure("QUEUE_NOT_EDITABLE")
        token = None
        while True:
            page = self.get(
                "",
                q=f"'{self.folder}' in parents and trashed = false and name contains 'a2n-'",
                pageToken=token,
                orderBy="createdTime",
                fields=f"nextPageToken,files({FIELDS})",
            ).json()
            for meta in page.get("files", []):
                if not re.fullmatch(r"a2n-[0-9a-f]{24}\.json", meta["name"]):
                    continue
                if (
                    meta.get("parents") != [self.folder]
                    or int(meta.get("size", 0)) > 1024
                    or meta["mimeType"]
                    not in (
                        "application/json",
                        "text/plain",
                        "application/octet-stream",
                    )
                ):
                    continue
                raw = self.get("/" + meta["id"], alt="media").raw.read(
                    1025, decode_content=True
                )
                try:
                    job = json.loads(raw)
                    if (
                        job
                        != task(job["file_id"], job["audio_sha256"], job.get("nonce"))
                        or filename(job) != meta["name"]
                    ):
                        continue
                except (ValueError, KeyError, TypeError):
                    continue
                # Bind the reply to the exact bytes read, including the one-use
                # nonce. The metadata in the earlier list response can be stale.
                task_digest = hashlib.sha256(raw).hexdigest()
                if authorized_bucket is not None:
                    # Bind to the exact bytes uploaded by Box, not just a Drive file name.
                    if not job.get("nonce"):
                        continue
                    marker = authorized_bucket.get_blob(ticket(meta["id"], task_digest))
                    if marker is None or time.time() - marker.updated.timestamp() > 600:
                        continue
                job.pop("nonce", None)
                yield dict(meta, _task_digest=task_digest), job
            token = page.get("nextPageToken")
            if not token:
                break

    def download(self, job, dest):
        meta = self.metadata(job["file_id"])
        if not meta["mimeType"].startswith(
            ("audio/", "video/", "application/octet-stream")
        ):
            raise Failure("NOT_AUDIO")
        if not 0 < int(meta.get("size", 0)) <= MAX_BYTES:
            raise Failure("SIZE_LIMIT")
        with self.get("/" + job["file_id"], alt="media") as response, dest.open(
            "wb"
        ) as f:
            for block in response.iter_content(1024 * 1024):
                f.write(block)
                if f.tell() > MAX_BYTES:
                    raise Failure("SIZE_LIMIT")
        if sha256(dest) != job["audio_sha256"]:
            raise Failure("AUDIO_CHANGED")

    def reply(self, meta, data):
        # Update only the pending JSON itself. Works with personal Drive storage.
        payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
        if len(payload) > 5_000_000:
            payload = json.dumps(
                {"status": "error", "code": "RESULT_TOO_LARGE"}
            ).encode()
        # Drive's version also changes for server-side metadata updates.
        # Fail closed on an actual revision, missing digest or changed task.
        fresh = self.metadata(meta["id"])
        digest = meta.get("_task_digest")
        if (
            not digest
            or fresh.get("sha256Checksum") != digest
            or any(fresh.get(k) != meta[k] for k in ("id", "name", "mimeType"))
            or (
                meta.get("headRevisionId")
                and fresh.get("headRevisionId") != meta["headRevisionId"]
            )
        ):
            raise Failure("TASK_CHANGED")
        if fresh["version"] != meta["version"]:
            print("TASK_METADATA_UPDATED_CONTENT_VERIFIED", flush=True)
        checked(
            self.session.patch(
                "https://www.googleapis.com/upload/drive/v3/files/" + meta["id"],
                params={"uploadType": "media"},
                data=payload,
                headers={"Content-Type": "application/json"},
                timeout=(10, 120),
                allow_redirects=False,
            )
        )


def run(queue, ledger, key, require_ticket=True):
    for meta, job in queue.pending(ledger.bucket if require_ticket else None):
        # One lock per recording. A concurrent launch for another file must not be lost.
        lock = ledger.acquire(job["audio_sha256"])
        if lock is None:
            continue
        try:
            try:
                with tempfile.TemporaryDirectory() as folder:
                    raw = Path(folder) / "original"
                    pcm = Path(folder) / "audio.pcm"
                    queue.download(job, raw)
                    size = decode(raw, pcm)
                    data = ledger.transcribe(pcm, size, job, key)
            except Failure as exc:
                data = dict(job, status="error", code=str(exc))
            except subprocess.SubprocessError:
                data = dict(job, status="error", code="AUDIO_CODEC")
            except Exception:
                data = dict(job, status="error", code="WORKER_ERROR")
            queue.reply(meta, data)
            print(data.get("code", "DONE"), flush=True)
            return
        finally:
            lock.delete(if_generation_match=lock.generation)
    print("NO_ELIGIBLE_TASK", flush=True)


def main():
    from google.cloud import storage

    try:
        queue = Queue(drive_session(), os.environ["QUEUE_FOLDER"])
        ledger = Ledger(
            storage.Client().bucket(os.environ["STATE_BUCKET"]),
            int(os.environ["DAILY_MINUTES"]),
        )
        key = Path("/secrets/gemini").read_text().strip()
        if sys.argv[1:] == ["check"]:
            next(queue.pending(), None)
            ledger.bucket.blob("poll.lock").exists()
            response = requests.get(
                API.rsplit(":", 1)[0],
                headers={"x-goog-api-key": key},
                allow_redirects=False,
                timeout=30,
            )
            if response.status_code != 200:
                raise Failure(f"MODEL_CHECK_HTTP_{int(response.status_code)}")
            print("QUEUE_AND_MODEL_READY", flush=True)
            return 0
        if sys.argv[1:] not in ([], ["manual"]):
            raise Failure("UNEXPECTED_ARGUMENTS")
        run(queue, ledger, key, require_ticket=sys.argv[1:] != ["manual"])
    except Exception as exc:
        print(
            str(exc) if isinstance(exc, Failure) else "CHECK_WORKER_CONFIGURATION",
            flush=True,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
