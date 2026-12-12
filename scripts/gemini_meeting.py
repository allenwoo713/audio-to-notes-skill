"""Join time-coded Gemini windows to a whole-recording acoustic timeline on Box."""

from bisect import bisect_right
from collections import Counter, defaultdict
import json
import math
import re
from statistics import median

from gemini_job import MODEL, RATE, VERSION, plan
import meeting_words
from meeting import decode_channels, digest, normalized

UNKNOWN = {"待确认", "重叠"}


def unpack(path, sha, samples):
    result = json.loads(path.read_text(encoding="utf-8"))
    if (
        result.get("status") != "done"
        or result.get("model") != MODEL
        or result.get("version") != VERSION
        or result.get("audio_sha256") != sha
    ):
        raise ValueError("Require a completed Gemini job for this exact audio file")
    if abs(result["samples"] - samples) > RATE * 0.1:
        raise ValueError("Audio duration mismatch")
    windows = list(plan(result["samples"]))
    if [(p["start"], p["end"]) for p in result["parts"]] != windows:
        raise ValueError("Missing, reordered or unexpected Gemini chunks")
    chunks = []
    for i, part in enumerate(result["parts"]):
        offset = part["start"] / RATE
        seconds = (part["end"] - part["start"]) / RATE
        rows = []
        for a, b, label, word, frag in part["words"]:
            if (
                not 0 <= a <= b <= seconds + 0.01
                or not word.strip()
                or not frag.strip()
                or not isinstance(label, str)
                or len(label) > 64
            ):
                raise ValueError("Invalid Gemini word")
            start = round(offset + a, 4)
            end = min(samples / RATE, round(offset + max(b, a + 0.01), 4))
            if start >= end:
                raise ValueError("Word outside audio")
            rows.append(
                dict(
                    start=start,
                    end=end,
                    local=(i, label),
                    token=word,
                    text=frag,
                    flags=[] if label else ["缺少分人标签"],
                )
            )
        chunks.append(sorted(rows, key=lambda w: w["start"]))
    return chunks, [[a / RATE, b / RATE] for a, b in windows]


def anchor(chunks, spans):
    """Per-word acoustic votes plus per-chunk label agreement. Never assume label continuity."""
    ends = [s["end"] for s in spans]
    votes = defaultdict(Counter)
    for words in chunks:
        for w in words:
            a, b = w["start"], w["end"]
            scores = Counter()
            j = bisect_right(ends, a)
            while j < len(spans) and spans[j]["start"] < b:
                s = spans[j]
                scores[s["speaker"]] += min(b, s["end"]) - max(a, s["start"])
                j += 1
            lab, t = scores.most_common(1)[0] if scores else ("待确认", 0)
            if t < (b - a) * 0.6:
                lab = "待确认"
            w["direct"] = lab
            if lab not in UNKNOWN and w["local"][1]:
                votes[w["local"]][lab] += min(t, 1.0)
    strong = {}
    inverse = defaultdict(list)
    for local, counts in votes.items():
        winner, n = counts.most_common(1)[0]
        if n >= 0.6 and n >= sum(counts.values()) * 0.72:
            strong[local] = winner
            inverse[local[0], winner].append(local)
    collisions = set()
    for labels in inverse.values():
        if len(labels) > 1:
            # Two Gemini voices mapped to one global cluster. Do not fuse them.
            collisions.update(labels)
    for words in chunks:
        for w in words:
            lab, local = w["direct"], w["local"]
            suggested = strong.get(local)
            if lab == "重叠":
                w["flags"].append("重叠")
            elif local in collisions or (
                lab not in UNKNOWN and suggested and lab != suggested
            ):
                w["flags"].append("分人冲突")
                lab = "待确认"
            elif lab == "待确认":
                lab = suggested or lab
                w["flags"].append("缺少对应声学轮次")
            w["speaker"] = lab


def seam(left, right, origin, limit):
    """Pair repeated words one-to-one. Retain one-sided speech and flag conflicting readings."""
    cut = (origin + limit) / 2
    old = [w for w in left if w["end"] >= origin - 0.15]
    new = [w for w in right if w["start"] <= limit + 0.15]
    dropped = set()
    pairs = []
    bridges = defaultdict(Counter)
    for w in new:
        possible = []
        for v in old:
            if id(v) in dropped or v.get("paired"):
                continue
            delta = abs((v["start"] + v["end"] - w["start"] - w["end"]) / 2)
            overlap = min(v["end"], w["end"]) - max(v["start"], w["start"])
            same = (normalized(v["token"]) or v["token"]) == (
                normalized(w["token"]) or w["token"]
            )
            if (same and (overlap > 0 or delta <= 0.16)) or (
                overlap > 0 and delta < 0.15
            ):
                possible.append((not same, delta, len(possible), v))
        if not possible:
            w["flags"].append("衔接处单侧识别")
            continue
        mismatch, _, _, v = min(possible)
        v["paired"] = True
        pairs.append((v, w, mismatch))
        if (
            not mismatch
            and v["speaker"] not in UNKNOWN
            and w["speaker"].startswith("临时发言人")
        ):
            bridges[w["speaker"]][v["speaker"]] += 1
    # If whole-file clustering missed a voice, link its local ID only on
    # multiple unambiguous, time-matched words and no competing local voice.
    moves = {
        k: next(iter(c))
        for k, c in bridges.items()
        if len(c) == 1 and sum(c.values()) >= 2
    }
    occupied = {w["speaker"] for w in right}
    counts = Counter(moves.values())
    for w in right:
        lab = moves.get(w["speaker"])
        if lab and counts[lab] == 1 and lab not in occupied:
            w["speaker"] = lab
    for v, w, mismatch in pairs:
        keep, drop = (v, w) if (w["start"] + w["end"]) / 2 < cut else (w, v)
        dropped.add(id(drop))
        if mismatch or v["speaker"] != w["speaker"]:
            keep["flags"].append("切段分歧")
            keep["other"] = drop["text"]
            if v["speaker"] != w["speaker"]:
                keep["speaker"] = "待确认"
    for w in old:
        if not w.get("paired") and w["start"] >= origin:
            w["flags"].append("衔接处单侧识别")
    return sorted(
        (w for w in left + right if id(w) not in dropped), key=lambda w: w["start"]
    )


def group_words(words):
    rows = []
    for w in words:
        prev = rows[-1] if rows else None
        i, label = w["local"]
        if (
            prev
            and prev["gemini_label"] == [i, label]
            and prev["speaker"] == w["speaker"]
            and w["start"] - prev["end"] < 0.24
            and w["end"] - prev["start"] <= 15
            and not re.search(r"[。！？!?]\s*$", prev["text"])
        ):
            row = prev
            row["end"] = max(row["end"], w["end"])
        else:
            row = dict(
                start=w["start"],
                end=w["end"],
                speaker=w["speaker"],
                gemini_label=[i, label],
                text="",
                flags=[],
                alternatives=[],
            )
            rows.append(row)
        row["text"] += w["text"]
        row["flags"] = sorted(set(row["flags"] + w["flags"]))
        if "other" in w:
            row["alternatives"].append(
                dict(start=w["start"], end=w["end"], text=w["other"])
            )
    for row in rows:
        row["text"] = row["text"].strip()
    return rows


def gaps(words, spans, seconds):
    """Flag missed speech even inside a Gemini turn, and long gaps even without VAD."""
    covered = []
    for w in words:
        a, b = w["start"], w["end"]
        if covered and a <= covered[-1]["end"] + 0.18:
            covered[-1]["end"] = max(covered[-1]["end"], b)
        else:
            covered.append(dict(start=a, end=b))
    missing = []
    for s in meeting_words.outside_windows(spans, covered):
        if s["end"] - s["start"] >= 0.24:
            missing.append(dict(s, text="", flags=["声学分人检测到发言，主稿无文字"]))
    union = []
    for s in sorted(covered + missing, key=lambda x: x["start"]):
        if union and s["start"] <= union[-1]["end"]:
            union[-1]["end"] = max(union[-1]["end"], s["end"])
        else:
            union.append(dict(s))
    for s in meeting_words.outside_windows(
        [dict(start=0, end=seconds, speaker="待确认")], union
    ):
        if s["end"] - s["start"] >= 30:
            missing.append(dict(s, text="", flags=["长时间无文字，未确认静音"]))
    return missing


def voice_match(matches, threshold):
    """Conservative evidence gates. Cosine scores are not probabilities."""
    values = defaultdict(list)
    for s in matches:
        if (
            s["score"] is not None
            and math.isfinite(s["score"])
            and s["speaker"] not in UNKNOWN
        ):
            values[s["speaker"]].append(s["score"])
    stats = {
        k: dict(count=len(v), median=median(v), above=sum(x > threshold for x in v))
        for k, v in values.items()
    }
    winners = sorted(stats, key=lambda k: stats[k]["median"], reverse=True)
    if winners:
        k = winners[0]
        s = stats[k]
        if (
            s["count"] >= 3
            and s["above"] >= max(3, 0.75 * s["count"])
            and s["median"] > threshold
            and (len(winners) == 1 or s["median"] - stats[winners[1]]["median"] >= 0.07)
        ):
            return k, stats
    return None, stats


def assemble(path, sha, samples, spans):
    chunks, windows = unpack(path, sha, samples)
    anchor(chunks, spans)
    tentative = {}
    for chunk in chunks:
        for word in chunk:
            if word["speaker"] == "待确认" and word["local"][1]:
                word["speaker"] = tentative.setdefault(
                    word["local"], f"临时发言人{len(tentative)+1}"
                )
    words = chunks[0]
    for i, chunk in enumerate(chunks[1:], 1):
        words = seam(words, chunk, windows[i][0], windows[i - 1][1])
    rows = group_words(words) + gaps(words, spans, samples / RATE)
    rows.sort(key=lambda r: r["start"])
    for i, r in enumerate(rows):
        r.update(
            index=i,
            variants={MODEL: r["text"]},
            alignment_review=bool(r["flags"]),
            disagreement=False,
        )
    return rows, windows


def enrich(
    rows, audio, enhanced, enhanced_digest, args, scripts, work, engines, fingerprints
):
    """Original audio only for speaker identity. ASR fallback may use enhancement."""
    if not engines:
        return
    selected = []
    targets = []
    for r in rows:
        text = r["text"]
        if (
            r["flags"]
            or r["speaker"] in UNKNOWN
            or meeting_words.QUANTITY.search(text)
            or meeting_words.POLARITY.search(text)
            or re.search(
                "出席|到场|參加|参加|会去|会来|能来|能去|答应|承诺|attend|commit",
                text,
                re.I,
            )
        ):
            # Avoid very long windows and avoid treating a gap as proven silence.
            a = r["start"]
            while a < r["end"]:
                b = min(a + 15, r["end"])
                selected.append(dict(start=a, end=b))
                targets.append(r)
                a = b
    for (window, hyp), r in zip(
        decode_channels(
            audio,
            enhanced,
            enhanced_digest,
            selected,
            args,
            scripts,
            work,
            engines,
            fingerprints,
        ),
        targets,
    ):
        for e in engines:
            r["variants"][e] = r["variants"].get(e, "") + hyp[e]["text"]
        if "original/" + engines[0] in hyp:
            for chan in ("original", "enhanced"):
                v = r.setdefault("input_readings", {}).setdefault(chan, {})
                for e in engines:
                    v[e] = v.get(e, "") + hyp[chan + "/" + e]["text"]
        if not r["variants"][MODEL] and any(hyp[e]["text"] for e in engines):
            r["fallback_segments"] = r.get("fallback_segments", []) + [
                dict(window, variants={e: hyp[e]["text"] for e in engines})
            ]
    for r in rows:
        if len(r["variants"]) > 1:
            r["disagreement"] = (
                len(set(normalized(t) for t in r["variants"].values())) > 1
            )
            if not r["text"]:
                r["text"] = r["variants"]["qwen3-asr"] or r["variants"]["sensevoice"]


def process(
    audio,
    spans,
    args,
    scripts,
    work,
    signature,
    engines,
    fingerprints,
    enhanced,
    enhanced_digest,
):
    from meeting import publish
    from context_review import prepare, finalize, signature as checksum

    rows, windows = assemble(
        args.gemini_result, signature["audio_sha256"], len(audio), spans
    )
    if engines:
        sliced = []
        for row in rows:
            if not row["text"] and row["end"] - row["start"] > 15:
                a = row["start"]
                while a < row["end"]:
                    b = min(a + 15, row["end"])
                    sliced.append(dict(row, start=a, end=b, variants={MODEL: ""}))
                    a = b
            else:
                sliced.append(row)
        rows = sliced
        for i, row in enumerate(rows):
            row["index"] = i
    voice = None
    if args.self_reference:
        from self_voice import match_reference

        matches = match_reference(
            work,
            audio,
            spans,
            0,
            args,
            source_hash=checksum(dict(signature, spans=spans)),
        )
        scores = json.loads(matches.read_text())["spans"]
        winner, stats = voice_match(scores, args.self_threshold)
        voice = dict(
            evidence=matches.name,
            winner=winner,
            stats=stats,
            reference_name=args.self_name,
        )
        if winner and args.self_name:
            for r in rows:
                if r["speaker"] == winner and not r["flags"] and r["text"]:
                    if any(
                        s["speaker"] == winner
                        and s["score"] is not None
                        and s["score"] <= args.self_threshold
                        and s["end"] > r["start"]
                        and s["start"] < r["end"]
                        for s in scores
                    ):
                        r["flags"].append("该段声纹低于门槛")
                        r["alignment_review"] = True
                        continue
                    r["voice_candidate"] = args.self_name
                    r["voice_cluster"] = winner
                    r["speaker"] = args.self_name
    enrich(
        rows,
        audio,
        enhanced,
        enhanced_digest,
        args,
        scripts,
        work,
        engines,
        fingerprints,
    )
    source = dict(
        signature,
        output_format=1,
        primary=MODEL,
        gemini_sha256=digest(args.gemini_result),
        engines=fingerprints,
        voice=voice,
        enhancement=args.speech_enhancement,
        enhanced_audio_sha256=enhanced_digest,
        source_range=[0, len(audio) / RATE],
        recognition_windows=windows,
        turns_digest=checksum(rows),
    )
    out = work / "gemini" / checksum(source)[:16]
    issues = [
        r for r in rows if r["flags"] or r["disagreement"] or r["speaker"] in UNKNOWN
    ]
    publish(out, rows, issues, source)
    directory = prepare(out / "turns.json", args.main_speaker)
    print(f"[meeting] Context review: {directory}", flush=True)
    if args.review_command:
        print(
            finalize(directory, directory / "responses", args.review_command)
            / "reading.md"
        )
    else:
        print(out / "transcript.md")
