"""Keep conversational ASR context and project its text onto acoustic speaker changes."""

from bisect import bisect_left, bisect_right
from difflib import SequenceMatcher
import re
import numpy as np


def speech_windows(audio, model):
    import sherpa_onnx as sh

    cfg = sh.VadModelConfig()
    cfg.sample_rate = 16000
    cfg.silero_vad.model = str(model)
    cfg.silero_vad.min_silence_duration = 0.25
    cfg.silero_vad.min_speech_duration = 0.25
    cfg.silero_vad.max_speech_duration = 20
    vad = sh.VoiceActivityDetector(cfg, buffer_size_in_seconds=100)
    windows = []

    def drain():
        while not vad.empty():
            seg = vad.front
            windows.append(
                {
                    "start": seg.start / 16000,
                    "end": min(len(audio), seg.start + len(seg.samples)) / 16000,
                }
            )
            vad.pop()

    for start in range(0, len(audio), 512):
        vad.accept_waveform(audio[start : start + 512])
        drain()
    vad.flush()
    drain()
    return windows


def boundary_map(reference, text, boundaries):
    positions = [i for i, c in enumerate(text) if c.isalnum()]
    plain = [text[i].lower() for i in positions]
    seq = SequenceMatcher(None, reference, plain, autojunk=False)
    operations = seq.get_opcodes()
    cuts = [0]
    uncertain = set()
    for k, boundary in enumerate(boundaries):
        if any(kind == "insert" and a == boundary for kind, a, _, _, _ in operations):
            uncertain.update((k, k + 1))
        if boundary == len(reference):
            cuts.append(len(text))
            continue
        op = next((o for o in operations if o[1] <= boundary < o[2]), None)
        if not op:
            cuts.append(len(text))
            uncertain.update((k, k + 1))
            continue
        kind, a, b, c, d = op
        mapped = c + round((boundary - a) * (d - c) / (b - a))
        cuts.append(positions[mapped] if mapped < len(positions) else len(text))
        if kind != "equal":
            uncertain.update((k, k + 1))
    cuts.append(len(text))
    return [text[a:b].strip() for a, b in zip(cuts, cuts[1:])], uncertain


def align(window, variants, spans, starts):
    first, last = window["start"], window["end"]
    sense = variants["sensevoice"]
    chars = []
    times = []
    tokens, offsets = sense.get("tokens", []), sense.get("timestamps", [])
    if len(tokens) == len(offsets):
        for token, off in zip(tokens, offsets):
            if token.startswith("<") or not np.isfinite(off):
                continue
            t = max(times[-1] if times else first, min(last, first + off))
            letters = [c.lower() for c in token if c.isalnum()]
            chars.extend(letters)
            times.extend([t] * len(letters))
    left = max(0, bisect_right(starts, first) - 1)
    right = bisect_left(starts, last)
    texts = {k: v["text"] for k, v in variants.items()}
    if not chars:
        present = {s["speaker"] for s in spans[left:right] if s["end"] > first}
        return [
            dict(
                start=first,
                end=last,
                speaker=present.pop() if len(present) == 1 else "待确认",
                variants=texts,
                alignment_review=True,
            )
        ]
    # Keep acoustic boundaries even when the recognizer misses an entire reply.
    # Long gaps that contain emitted words are left without an attribution.
    groups = []
    t_bounds = []
    prev_end = first
    for span in spans[left:right]:
        if span["end"] <= first:
            continue
        start = max(first, span["start"])
        if start - prev_end > 0.5 and bisect_left(times, start) > bisect_left(
            times, prev_end
        ):
            if not groups or groups[-1] != "待确认":
                groups.append("待确认")
                t_bounds.append(prev_end)
        if not groups or groups[-1] != span["speaker"]:
            groups.append(span["speaker"])
            t_bounds.append(start if len(groups) > 1 else first)
        prev_end = min(last, span["end"])
    if not groups or (
        last - prev_end > 0.5 and bisect_left(times, prev_end) < len(times)
    ):
        if not groups or groups[-1] != "待确认":
            groups.append("待确认")
            t_bounds.append(prev_end if len(groups) > 1 else first)
    t_bounds.append(last)
    bounds = [bisect_left(times, cut) for cut in t_bounds[1:-1]]
    divided = {}
    uncertain = set()
    for key, text in texts.items():
        divided[key], flags = boundary_map(chars, text, bounds)
        uncertain.update(flags)
    result = []
    for i, lab in enumerate(groups):
        wordings = {k: parts[i] for k, parts in divided.items()}
        result.append(
            dict(
                start=round(t_bounds[i], 3),
                end=round(t_bounds[i + 1], 3),
                speaker=lab,
                variants=wordings,
                alignment_review=i in uncertain or not any(wordings.values()),
            )
        )
    return result or [
        dict(
            start=first,
            end=last,
            speaker="待确认",
            variants=texts,
            alignment_review=True,
        )
    ]


def outside_windows(spans, windows):
    """Retain acoustic activity filtered out by VAD as untranscribed, reviewable spans."""
    out = []
    ends = [w["end"] for w in windows]
    for span in spans:
        start, end = span["start"], span["end"]
        i = bisect_right(ends, start)
        while i < len(windows) and windows[i]["start"] < end:
            window = windows[i]
            if window["start"] > start:
                out.append(dict(span, start=start, end=min(window["start"], end)))
            start = max(start, window["end"])
            i += 1
        if start < end:
            out.append(dict(span, start=start, end=end))
    return out


# These hints queue differences for review; they never choose a wording.
POLARITY = re.compile(
    r"无需|不必|不需要|不得|不要|不行|不能|不|没|無|无|唔|冇|未|"
    r"\b(?:not|never|cannot|no|without)\b|n['’]t\b",
    re.I | re.ASCII,
)
QUANTITY = re.compile(
    r"百分之[零〇一二两兩三四五六七八九十百千万萬亿億点點\d.]+|"
    r"[零〇一二两兩三四五六七八九十百千万萬亿億点點\d.]+"
    r"(?:万|萬|亿|億|元|块|塊|港币|美元|人|位|份|张|張|天|小时|小時|分[钟鐘]|年|月|日|号|號|%|％)|"
    r"(?:周|星期|礼拜|禮拜)[一二三四五六日天1-7]|"
    r"\d+(?:[.,]\d+)*[%％]?"
)


def priority_reviews(issues):
    """Find potential changes of meaning within the two readings of one turn."""
    selected = []
    for row in issues:
        variants = row.get("variants", {})
        pairs = [
            (
                "sensevoice",
                variants.get("sensevoice"),
                "qwen3-asr",
                variants.get("qwen3-asr"),
            )
        ]
        primary = "gemini-transcribe-1"
        if primary in variants:
            for other in ("sensevoice", "qwen3-asr"):
                pairs.append((primary, variants[primary], other, variants.get(other)))
        inputs = row.get("input_readings", {})
        for engine, original in inputs.get("original", {}).items():
            boosted = inputs.get("enhanced", {}).get(engine)
            pairs.append((f"原音 {engine}", original, f"增强 {engine}", boosted))
        for label_a, a, label_b, b in pairs:
            if a is None or b is None or a == b:
                continue
            # A lone reading has no independent cross-model confirmation. Preserve
            # the existing cross-model rule; for signal processing compare omissions too.
            if label_a == "sensevoice" and (not a or not b):
                continue
            reasons = []
            if POLARITY.findall(a.casefold()) != POLARITY.findall(b.casefold()):
                reasons.append("否定表达不同")
            if QUANTITY.findall(a) != QUANTITY.findall(b):
                reasons.append("数量、单位或日期写法不同")
            if "gemini-transcribe-1" in (label_a, label_b):
                attendance = (
                    r"出席|到场|参加|參加|能来|能去|会来|会去|答应|承诺|attend|commit"
                )
                if re.findall(attendance, a, re.I) != re.findall(attendance, b, re.I):
                    reasons.append("出席或承诺表述不同")
            if reasons:
                selected.append(
                    dict(
                        index=row["index"],
                        start=row["start"],
                        end=row["end"],
                        speaker=row["speaker"],
                        reasons=reasons,
                        variants={label_a: a, label_b: b},
                    )
                )
    return selected
