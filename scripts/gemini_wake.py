"""Notify the administrator-provided Cloud Run URL once, after Drive upload."""

import argparse
import http.client
import json
from pathlib import Path
import re

from gemini_job import filename, sha256, task, ticket


def wake(url, file_id, path):
    # Only use the URL from the administrator's deployment, never from Drive data.
    match = re.fullmatch(r"https://(a2n-wake-[a-z0-9.-]+\.run\.app)/?", url)
    if not match:
        raise ValueError("Expected the administrator's a2n-wake Cloud Run URL")
    job = json.loads(path.read_bytes())
    if (
        not job.get("nonce")
        or job != task(job["file_id"], job["audio_sha256"], job["nonce"])
        or path.name != filename(job)
    ):
        raise ValueError("Generate a fresh pending task using gemini_job.py")
    digest = sha256(path)
    ticket(file_id, digest)
    # Never put the proof in a URL or CLI argument, never follow redirects.
    conn = http.client.HTTPSConnection(match[1], timeout=60)
    try:
        conn.request(
            "POST",
            "/wake",
            json.dumps({"id": file_id, "sha256": digest}),
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        if response.status != 202:
            raise RuntimeError(
                f"Wake HTTP {response.status}. Check the Drive task before retrying."
            )
    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--task", type=Path, required=True)
    args = parser.parse_args()
    try:
        wake(args.url, args.task_id, args.task)
    except (
        ValueError,
        RuntimeError,
        OSError,
        KeyError,
        http.client.HTTPException,
    ) as e:
        parser.exit(
            2,
            f"Could not confirm launch ({type(e).__name__}). Check Drive first.\n"
            + (str(e) + "\n" if isinstance(e, RuntimeError) else ""),
        )
    print("Wake request accepted. Check this same Drive task ID for the transcription.")
