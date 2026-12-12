"""Shared wire format. Box creates a tiny Drive task, never a Gemini credential."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import secrets

MODEL = "gemini-transcribe-1"
RATE = 16000
SIZE, OVERLAP = 840 * RATE, 10 * RATE
VERSION = 1


def plan(samples):
    if type(samples) is not int or samples <= 0:
        raise ValueError("Empty recording")
    for start in range(0, samples, SIZE - OVERLAP):
        end = min(samples, start + SIZE)
        yield start, end
        if end == samples:
            return


def ticket(file_id, checksum):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{10,180}", file_id) or not re.fullmatch(
        "[a-f0-9]{64}", checksum
    ):
        raise ValueError("Invalid task ID or digest")
    return "wake/" + hashlib.sha256(f"{file_id}:{checksum}".encode()).hexdigest()


def task(file_id, sha, nonce=None):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{10,180}", file_id) or not re.fullmatch(
        "[a-f0-9]{64}", sha
    ):
        raise ValueError("Expected the ID of the queue copy and the original SHA-256")
    result = dict(version=VERSION, status="pending", file_id=file_id, audio_sha256=sha)
    if nonce is not None:
        if not re.fullmatch("[a-f0-9]{64}", nonce):
            raise ValueError("Invalid one-use nonce")
        result["nonce"] = nonce
    return result


def filename(job):
    return "a2n-" + job["audio_sha256"][:24] + ".json"


def sha256(path):
    with open(path, "rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
        return h.hexdigest()


def parse_response(payload, seconds):
    """Compact rows [relative start, end, local speaker, word, formatted fragment]."""
    candidates = payload.get("candidates", [])
    if len(candidates) != 1 or candidates[0].get("finishReason") != "STOP":
        raise ValueError("Missing or truncated Gemini response")
    rows = []
    for part in candidates[0]["content"]["parts"]:
        t = part["audioTranscription"]
        speaker = t.get("speakerLabel", "")
        if not isinstance(speaker, str) or len(speaker) > 64:
            raise ValueError("Invalid label")
        text = t.get("text", "")
        words = t.get("words", [])
        if text.strip() and not words:
            raise ValueError("Missing word timestamps")
        # Preserve original punctuation and spaces if word boundaries can be located.
        positions = []
        pos = 0
        for word in words:
            token = word["word"]
            if not token.strip():
                raise ValueError("Blank word")
            i = text.find(token, pos)
            if i < 0:
                positions = []
                break
            positions.append(i)
            pos = i + len(token)
        for i, w in enumerate(words):
            a, b = [float(w[k].removesuffix("s")) for k in ("startOffset", "endOffset")]
            if not 0 <= a <= b <= seconds + 0.25:
                raise ValueError("Invalid word offsets")
            word = w["word"]
            if positions:
                fragment = text[
                    positions[i] if i else 0 : (
                        positions[i + 1] if i + 1 < len(words) else None
                    )
                ]
            else:
                fragment = word + (" " if word.isascii() else "")
            rows.append(
                [round(a, 4), round(min(seconds, b), 4), speaker, word, fragment]
            )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--drive-id", required=True, help="Drive copy inside the queue")
    p.add_argument("--workdir", type=Path, required=True)
    args = p.parse_args()
    job = task(args.drive_id, sha256(args.input), secrets.token_hex(32))
    args.workdir.mkdir(parents=True, exist_ok=True)
    path = args.workdir / filename(job)
    with path.open("x", encoding="utf-8") as out:
        json.dump(job, out)
    print(path)
