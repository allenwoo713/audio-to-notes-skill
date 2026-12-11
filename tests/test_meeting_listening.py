import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.io import wavfile
from scipy.signal import correlate, correlation_lags

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import context_review
import meeting
import meeting_listening
import meeting_reading


def test_enhancement_preserves_timing_and_quiet_speech(tmp_path):
    rng = np.random.default_rng(17)
    raw = np.zeros(39427, np.int16)
    raw[8000:32000] = rng.normal(0, 250, 24000).astype(np.int16)
    path = tmp_path / "raw.wav"
    wavfile.write(path, 16000, raw)
    dest = tmp_path / "enhanced.wav"
    meeting_listening.enhance(meeting.transcribe.find_ffmpeg(), path, dest, len(raw))
    rate, result = wavfile.read(dest)
    assert rate == 16000 and result.shape == raw.shape and result.dtype == raw.dtype
    assert np.max(np.abs(result)) < 32000 and result.std() > 2 * raw.std()
    lags = correlation_lags(len(raw), len(result))
    assert abs(lags[np.argmax(correlate(raw.astype(float), result.astype(float)))]) <= 1


def test_window_union_covers_short_reply_clips_at_ends_without_repeated_audio():
    voice = [{"start": 3, "end": 22}, {"start": 1, "end": 2}]
    other = [{"start": 7, "end": 8}, {"start": 22.9, "end": 22.95}]
    spans = [{"start": 0, "end": 0.06}, {"start": 45.94, "end": 46}]
    wins = meeting_listening.windows([voice, other], spans, 46)
    for w in wins:
        assert 0 <= w["start"] < w["end"] <= 46 and w["end"] - w["start"] <= 18.000001
    assert all(l["end"] <= r["start"] for l, r in zip(wins, wins[1:]))
    assert (
        meeting.meeting_words.outside_windows(
            sorted(voice + other + spans, key=lambda x: x["start"]), wins
        )
        == []
    )


def test_missed_reply_is_really_decoded_and_original_is_used_for_speaker_matching(
    tmp_path, monkeypatch
):
    raw = np.full(16000 * 6, 0.01, dtype=np.float32)
    enhanced = raw * 5
    spans = [dict(start=1.0, end=1.15, speaker="发言人3")]
    cache = tmp_path / "acoustic.json"
    cache.write_text(json.dumps(dict(spans=spans)))
    monkeypatch.setattr(meeting.meeting_words, "speech_windows", lambda *args: [])
    called = []

    def decode(audio, windows, args, scripts, work, engine, fingerprint, **kwargs):
        assert len(windows) == 1 and windows[0]["start"] < 1 < windows[0]["end"]
        called.append((engine, audio is raw))
        return [{"text": "不" if audio is enhanced else ""}]

    monkeypatch.setattr(meeting, "decode", decode)
    import self_voice

    seen = []
    monkeypatch.setattr(
        self_voice,
        "match_reference",
        lambda out, audio, *args: seen.append(audio is raw),
    )
    args = SimpleNamespace(
        backend="both",
        speech_enhancement="auto",
        self_reference=True,
        main_speaker=[],
        review_command=None,
    )
    meeting.run(
        raw,
        args,
        None,
        tmp_path,
        cache,
        None,
        None,
        {"audio_sha256": "x", "source_interval_samples": [160000, 256000]},
        ["sensevoice", "qwen3-asr"],
        {"sensevoice": "a", "qwen3-asr": "b"},
        cache,
        enhanced,
    )
    assert len(called) == 4 and seen == [True]
    out = next(tmp_path.glob("both/*/turns.json"))
    (row,) = json.loads(out.read_text())
    assert row["text"] == "不" and row["speaker"] == "发言人3"
    assert (
        row["input_readings"]["original"]["sensevoice"] == ""
        and row["input_disagreement"]
    )
    assert 10 < row["start"] < 11 < row["end"] < 12
    packet = json.loads(next(out.parent.glob("context-*/packet-*.json")).read_text())
    assert packet["rows"][0]["input_readings"] == row["input_readings"]


def test_disagreement_about_negation_survives_preprocessing():
    old = {"sensevoice": {"text": "我不参加"}, "qwen3-asr": {"text": "我不参加"}}
    new = {k: {"text": "我参加"} for k in old}
    assert meeting_listening.select_hypotheses(old, new, meeting.normalized) == old
    row = dict(
        index=0,
        start=0,
        end=2,
        text="我不参加",
        speaker="发言人1",
        variants={k: v["text"] for k, v in old.items()},
        input_readings={
            "original": {k: v["text"] for k, v in old.items()},
            "enhanced": {k: v["text"] for k, v in new.items()},
        },
    )
    packet = dict(packet_id="p", first=0, last=0, source={"main_participants": []})
    response = dict(
        packet_id="p",
        groups=[
            dict(
                first=0,
                last=0,
                text="我参加",
                speaker="发言人1",
                reason="两种输入不同",
                basis="context",
                needs_review=False,
            )
        ],
    )
    (g,) = context_review.validate(packet, response, [row])
    assert g["needs_review"] and "我不参加" in context_review.conflict_line(
        g["source_conflicts"][0]
    )


def test_reading_moves_empty_fragments_out_of_dialogue_and_preserves_short_words():
    def group(i, text):
        return dict(
            start=i,
            end=i + 0.15,
            text=text,
            speaker="发言人1",
            reason="test",
            needs_review=not text,
        )

    rows = [group(i, t) for i, t in enumerate(["准备", "", "", "不", "来", "", ""])]
    gaps = meeting_reading.gap_ranges(
        dict(source_range=[0, 60], recognition_windows=[[0, 8]])
    )
    report = meeting_reading.quality(rows, gaps)
    view = meeting_reading.reading(rows, report, context_review.conflict_line)
    assert view.count("**发言人1**") == 2 and "不来" in view
    assert "00:00:01.000–00:00:02.150" in view and "00:00:08.000–00:01:00.000" in view
    assert "未识别出文字" not in view and report["status"] == "待复核"
    assert (
        meeting_reading.replay(rows, context_review.conflict_line).count("未辨清") == 4
    )
    assert meeting_reading.gap_ranges({}) is None


def test_review_export_keeps_short_reply_between_speakers_and_collapses_placeholders(
    tmp_path,
):
    groups = [("发言人1", "可以吗？"), ("发言人2", "不。"), ("发言人1", "好。")]
    groups += [("待确认", "")] * 12
    rows = [
        dict(
            start=i / 4,
            end=(i + 1) / 4,
            speaker=sp,
            text=t,
            variants={"sensevoice": t, "qwen3-asr": t},
        )
        for i, (sp, t) in enumerate(groups)
    ]
    source = tmp_path / "turns.json"
    source.write_text(json.dumps(rows))
    source.with_name("source.json").write_text(json.dumps(dict(audio_sha256="test")))
    directory = context_review.prepare(source, [])
    packet = json.loads((directory / "packet-0001.json").read_text())
    answers = tmp_path / "responses"
    answers.mkdir()
    reply = dict(
        packet_id=packet["packet_id"],
        groups=[
            dict(
                first=i,
                last=i,
                text=t or "〔未识别出文字〕",
                speaker=sp,
                needs_review=not t,
                basis="asr",
                reason="两稿核对",
            )
            for i, (sp, t) in enumerate(groups)
        ],
    )
    (answers / "packet-0001.json").write_text(json.dumps(reply))
    edition = context_review.finalize(directory, answers)
    body = (edition / "reading.md").read_text()
    assert "（待复核）" in body and "未识别出文字" not in body
    assert body.index("可以吗？") < body.index("不。") < body.index("好。")
    assert "00:00:00.750–00:00:03.750" in body
    assert (edition / "replay.md").read_text().count("未辨清") == 12
    assert len(json.loads((edition / "audit.json").read_text())["groups"]) == len(rows)


def test_context_cannot_hide_a_short_negative_reply_inside_one_anonymous_turn():
    import pytest

    words = ["可以来吗？", "不。", "好。"]
    rows = [
        dict(start=i, end=i + 0.3, speaker=s, text=t, variants={"sensevoice": t})
        for i, (s, t) in enumerate(zip(["A", "B", "A"], words))
    ]
    packet = dict(packet_id="p", first=0, last=2, source={"main_participants": []})
    bad = dict(
        first=0,
        last=2,
        text="可以来吗？好。",
        speaker="待确认",
        needs_review=True,
        basis="context",
        reason="合并",
    )
    with pytest.raises(ValueError, match="short reply"):
        context_review.validate(packet, dict(packet_id="p", groups=[bad]), rows)
