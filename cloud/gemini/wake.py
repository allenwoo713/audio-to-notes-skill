"""Small WSGI entrypoint. No Gemini key, transcript access, or client-specified URLs."""

from datetime import datetime, timezone
import hmac
import json
import os
import re

import google.auth
from google.auth import impersonated_credentials
from google.auth.transport.requests import AuthorizedSession
from google.api_core.exceptions import PreconditionFailed
from google.cloud import storage

from gemini_job import ticket

DRIVE = "https://www.googleapis.com/drive/v3/files/"
SCOPE = "https://www.googleapis.com/auth/cloud-platform"


def valid(meta, folder, checksum, now):
    try:
        age = (
            now - datetime.fromisoformat(meta["createdTime"].replace("Z", "+00:00"))
        ).total_seconds()
        return bool(
            0 <= age <= 600
            and not meta.get("trashed")
            and meta.get("parents") == [folder]
            and re.fullmatch(r"a2n-[0-9a-f]{24}\.json", meta["name"])
            and meta["mimeType"]
            in ("application/json", "text/plain", "application/octet-stream")
            and 0 < int(meta["size"]) <= 1024
            and hmac.compare_digest(meta["sha256Checksum"], checksum)
        )
    except (KeyError, TypeError, ValueError):
        return False


def launch(file_id, digest, drive, cloud, bucket, folder, job):
    name = ticket(file_id, digest)
    response = drive.get(
        DRIVE + file_id,
        params={
            "fields": "parents,name,trashed,createdTime,mimeType,size,sha256Checksum"
        },
        timeout=12,
        allow_redirects=False,
    )
    if response.status_code != 200 or not valid(
        response.json(), folder, digest, datetime.now(timezone.utc)
    ):
        return "403 Forbidden"
    # Atomic creation admits each Drive ID + immutable task digest only once.
    try:
        bucket.blob(name).upload_from_string(
            b"1", if_generation_match=0, timeout=10, retry=None
        )
    except PreconditionFailed:
        return "409 Conflict"
    # Only run.jobs.run on this single job. No argument or environment overrides.
    r = cloud.post(
        "https://run.googleapis.com/v2/" + job + ":run",
        json={},
        timeout=20,
        allow_redirects=False,
    )
    if not 200 <= r.status_code < 300:
        return "503 Service Unavailable"
    return "202 Accepted"


def handle(env):
    if env.get("REQUEST_METHOD") != "POST" or env.get("PATH_INFO") != "/wake":
        return "404 Not Found"
    try:
        length = int(env.get("CONTENT_LENGTH") or 0)
        if not 0 < length <= 512 or env.get("CONTENT_TYPE") != "application/json":
            return "400 Bad Request"
        data = json.loads(env["wsgi.input"].read(length))
        file_id, digest = data["id"], data["sha256"]
        if set(data) != {"id", "sha256"}:
            return "400 Bad Request"
        ticket(file_id, digest)
    except (TypeError, ValueError, KeyError):
        return "400 Bad Request"
    source, _ = google.auth.default(scopes=[SCOPE])
    viewer = impersonated_credentials.Credentials(
        source_credentials=source,
        target_principal=os.environ["VIEW_ACCOUNT"],
        target_scopes=["https://www.googleapis.com/auth/drive.metadata.readonly"],
        lifetime=600,
    )
    with AuthorizedSession(viewer) as drive, AuthorizedSession(source) as cloud:
        return launch(
            file_id,
            digest,
            drive,
            cloud,
            storage.Client().bucket(os.environ["STATE_BUCKET"]),
            os.environ["QUEUE_FOLDER"],
            os.environ["JOB_RESOURCE"],
        )


def app(env, start_response):
    try:
        status = handle(env)
    except Exception:
        # Do not expose or log URLs, proofs, Drive metadata or provider diagnostics.
        status = "503 Service Unavailable"
    start_response(status, [("Content-Length", "0"), ("Cache-Control", "no-store")])
    return [b""]
