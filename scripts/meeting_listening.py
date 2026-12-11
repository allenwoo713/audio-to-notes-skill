"""Prepare time-preserving ASR inputs independently of speaker attribution."""

import subprocess

import numpy as np


# Gently reduce rumble, lift the presence band, and limit local amplification.
FILTERS = "highpass=f=75,equalizer=f=2400:t=q:w=0.9:g=3,dynaudnorm=f=200:g=7:p=0.90:m=8:r=0.12:b=1"


def enhance(ffmpeg, original, target, sample_count):
    # Padding lets the normalizer flush even on sub-second inputs.
    subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(original),
            "-af",
            f"apad=pad_dur=2,{FILTERS},atrim=end_sample={sample_count}",
            "-c:a",
            "pcm_s16le",
            str(target),
        ],
        check=True,
    )


def windows(detectors, spans, duration):
    """Use both detectors. Pad short replies and coalesce close activity for ASR."""
    intervals = []
    for rows in (*detectors, spans):
        for row in rows:
            if row["end"] <= row["start"]:
                continue
            start = max(0, min(duration - 0.5, row["start"] - 0.24))
            end = min(duration, max(start + 0.5, row["end"] + 0.24))
            intervals.append((start, end))
    intervals.sort()
    out = []
    for start, end in intervals:
        if out and start <= out[-1]["end"] + 0.25:
            if end <= out[-1]["end"]:
                continue
            if end - out[-1]["start"] <= 18:
                out[-1]["end"] = end
                continue
            # Prefer the next natural boundary; never decode overlapping text twice.
            start = max(start, out[-1]["end"])
        while end - start > 18:
            out.append({"start": start, "end": start + 18})
            start += 18
        if end > start:
            out.append({"start": start, "end": end})
    # A split at the end of a long interval can leave a very short final window.
    for left, right in zip(out, out[1:]):
        if (
            right["start"] == left["end"]
            and right["end"] - right["start"] < 0.5
            and left["end"] - left["start"] > 1
        ):
            boundary = right["end"] - 0.5
            left["end"] = right["start"] = boundary
    return out


def quiet(samples):
    if not len(samples):
        return False
    # About -26 dBFS RMS. The model can also request a second pass after a disagreement.
    return float(np.mean(samples**2)) < 0.05**2


def select_hypotheses(raw, enhanced, normalize):
    """Retain both readings. Prefer corroborated enhanced text or recover a blank."""
    raw_words = [normalize(v["text"]) for v in raw.values()]
    new_words = [normalize(v["text"]) for v in enhanced.values()]
    consensus = len(new_words) > 1 and all(new_words) and len(set(new_words)) == 1
    prefer = consensus and (not all(raw_words) or len(set(raw_words)) > 1)
    primary = {}
    for key, old in raw.items():
        primary[key] = enhanced[key] if (prefer or not old["text"].strip()) else old
    return primary
