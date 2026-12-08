import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import meeting
from apply_meeting_edits import apply


def test_anonymous_clustering_uses_voices_not_a_fixed_meeting_size():
    rng = np.random.default_rng(19)
    for k in (1, 2, 4):
        anchors = np.eye(12)[:k]
        vectors = np.repeat(anchors, 16, axis=0) + rng.normal(0, 0.018, (16 * k, 12))
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        labels = meeting.cluster_voices(vectors)
        assert len(np.unique(labels)) == k
        for group in np.array_split(labels, k):
            assert len(set(group)) == 1


def test_do_not_merge_uncertain_interruptions_or_change_raw_timestamps():
    raw = [
        {"start": 0.0, "end": 0.28, "speaker": "待确认"},
        {"start": 0.28, "end": 0.55, "speaker": "待确认"},
        {"start": 0.55, "end": 2.0, "speaker": "发言人1"},
        {"start": 2.0, "end": 3.0, "speaker": "发言人1"},
        {"start": 3.0, "end": 4.0, "speaker": "重叠"},
        {"start": 4.0, "end": 5.0, "speaker": "发言人1"},
    ]
    result = meeting.recognition_turns(raw)
    assert len(result) == 5
    assert result[2]["end"] == 3
    assert raw[2]["end"] == 2
    assert meeting.timestamp(59.9998) == "00:01:00.000"


def test_review_edits_preserve_unchanged_text_and_reject_stale_or_duplicate_edits():
    turns = [{"start": 1.0, "end": 2.0, "speaker": "发言人1", "text": "旧词"}]
    correction = {
        "index": 0,
        "start": 1.0,
        "original": "旧词",
        "text": "候选词",
        "reason": "两个转写版本不同",
        "needs_review": True,
    }
    assert apply(turns, [correction])[0]["text"] == "候选词〔待回听〕"
    assert turns[0]["text"] == "旧词"
    with pytest.raises(ValueError):
        apply(turns, [dict(correction, original="另一份")])
    with pytest.raises(ValueError):
        apply(turns, [correction, correction])


def test_atomic_final_publication(tmp_path):
    t = [{"start": 0.0, "end": 1.0, "speaker": "待确认", "text": ""}]
    out = tmp_path / "out" / "generation"
    meeting.publish(out, t, t, {"backend": "test"})
    assert json.loads((out / "turns.json").read_text()) == t
    assert "未识别" in (out / "transcript.md").read_text()
    meeting.publish(out, t, t, {"backend": "test"})
    assert sorted(x.name for x in out.iterdir()) == [
        "edits-template.json",
        "review-first.json",
        "review.json",
        "source.json",
        "transcript.md",
        "turns.json",
    ]


def test_two_people_in_one_vad_phrase_keep_their_words_and_order():
    import meeting_words

    window = {"start": 10.0, "end": 13.0}
    spans = [
        {"start": 10.0, "end": 11.4, "speaker": "发言人1"},
        {"start": 11.45, "end": 13.0, "speaker": "发言人2"},
    ]
    hyp = {
        "sensevoice": {
            "text": "可以吗可以",
            "tokens": list("可以吗可以"),
            "timestamps": [0.1, 0.4, 0.9, 1.7, 2.2],
        },
        "qwen3-asr": {"text": "可以吗？可以。"},
    }
    rows = meeting_words.align(window, hyp, spans, [10.0, 11.45])
    assert [r["speaker"] for r in rows] == ["发言人1", "发言人2"]
    assert [r["variants"]["qwen3-asr"] for r in rows] == ["可以吗？", "可以。"]
    assert rows[0]["start"] == 10 and rows[-1]["end"] == 13
    assert rows[0]["end"] == rows[1]["start"]


def test_missing_token_times_do_not_invent_a_speaker_or_drop_text():
    import meeting_words

    spans = [
        {"start": 3.0, "end": 4.0, "speaker": "发言人1"},
        {"start": 4.0, "end": 5.0, "speaker": "发言人2"},
    ]
    (row,) = meeting_words.align(
        {"start": 3.0, "end": 5.0},
        {"sensevoice": {"text": "thank you"}},
        spans,
        [3.0, 4.0],
    )
    assert row["speaker"] == "待确认" and row["alignment_review"]
    assert row["variants"]["sensevoice"] == "thank you"


def test_acoustic_reply_without_text_is_kept_and_insertion_is_flagged():
    import meeting_words

    spans = [
        {"start": 0.0, "end": 0.9, "speaker": "A"},
        {"start": 0.9, "end": 1.1, "speaker": "B"},
        {"start": 1.1, "end": 2.0, "speaker": "A"},
    ]
    variants = {
        "sensevoice": {
            "text": "甲乙",
            "tokens": ["甲", "乙"],
            "timestamps": [0.5, 1.5],
        },
        "qwen3-asr": {"text": "甲嗯乙"},
    }
    rows = meeting_words.align(
        {"start": 0.0, "end": 2.0}, variants, spans, [0.0, 0.9, 1.1]
    )
    assert [r["speaker"] for r in rows] == ["A", "B", "A"]
    assert rows[1]["start"] == 0.9 and rows[1]["alignment_review"]
    assert "".join(r["variants"]["qwen3-asr"] for r in rows) == "甲嗯乙"
    assert meeting_words.outside_windows(spans, [{"start": 0.8, "end": 1.2}]) == [
        dict(spans[0], end=0.8),
        dict(spans[2], start=1.2),
    ]


def test_local_three_voice_evidence_on_short_audio():
    labels = meeting.cluster_voices(np.tile(np.eye(3), (2, 1)), lower=3)
    assert len(set(labels)) == 3


def test_prioritize_reversal_and_amount_without_rewriting_same_phonetic_input():
    from meeting_words import priority_reviews

    def sample(i, first, second):
        return dict(
            index=i,
            start=i,
            end=i + 1,
            speaker="S",
            variants={"sensevoice": first, "qwen3-asr": second},
        )

    variants = [
        sample(0, "不用发货", "要发货"),
        sample(1, "星期四两万元", "星期五三万元"),
        sample(2, "订单，到了。", "订单到了"),
        sample(3, "", "可行"),
    ]
    found = priority_reviews(variants)
    assert [x["index"] for x in found] == [0, 1]
    assert found[0]["variants"] == variants[0]["variants"]
    assert found[0]["reasons"] == ["否定表达不同"]
    assert found[1]["reasons"] == ["数量、单位或日期写法不同"]


def test_render_marks_short_unattributed_interjection_without_assigning_it():
    rows = [
        dict(start=0.0, end=2.0, speaker="发言人1", text="准备"),
        dict(start=2.0, end=2.4, speaker="重叠", text="对"),
        dict(start=2.4, end=4.0, speaker="发言人1", text="发货"),
        dict(start=4.0, end=4.4, speaker="待确认", text="嗯"),
        dict(start=4.4, end=6.0, speaker="发言人2", text="好的"),
    ]
    md = meeting.render(rows)
    assert md.count("**发言人1**") == 1 and md.count("**发言人2**") == 1
    assert "〔重叠 00:00:02.000｜对〕" in md and "**待确认**" in md
