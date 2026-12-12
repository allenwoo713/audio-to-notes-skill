import json
from pathlib import Path
import sys
import wave
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import context_review
import gemini_job as job
import gemini_meeting as gm
import meeting
import meeting_words
import self_voice


def word(a, b, s, t):
    return [a, b, "spk:" + str(s), t, t]


def segment(a, b, s):
    return dict(start=a, end=b, speaker=f"发言人{s}")


def bundle(tmp_path, seconds, words, sha="a" * 64):
    n = round(seconds * job.RATE)
    bounds = list(job.plan(n))
    assert len(bounds) == len(words)
    parts = [dict(start=a, end=b, words=w) for (a, b), w in zip(bounds, words)]
    raw = dict(
        version=1,
        status="done",
        model=job.MODEL,
        samples=n,
        parts=parts,
        audio_sha256=sha,
    )
    path = tmp_path / "result.json"
    path.write_text(json.dumps(raw))
    return path, sha, n


def test_sample_plan_and_exact_boundaries():
    bounds = list(job.plan(round(4719.276 * 16000)))
    assert [a / 16000 for a, b in bounds] == [0, 830, 1660, 2490, 3320, 4150]
    assert sum(b - a for a, b in bounds) / 16000 == 4769.276
    assert len(list(job.plan(840 * 16000))) == 1
    assert len(list(job.plan(1670 * 16000))) == 2


def test_swapped_local_labels_with_visitor_and_one_sided_no(tmp_path):
    chunks = [
        [word(1, 2, 0, "早"), word(831, 832, 0, "去吗"), word(836, 837, 1, "等等")],
        [
            word(1, 2, 1, "去吗"),
            word(3, 3.3, 0, "不"),
            word(6, 7, 0, "等等"),
            word(14, 15, 2, "慢走"),
            word(18, 19, 1, "好"),
        ],
    ]
    spans = [
        segment(1, 2, 1),
        segment(831, 832, 1),
        segment(833, 833.3, 2),
        segment(836, 837, 2),
        segment(844, 845, 3),
        segment(848, 849, 1),
    ]
    rows, _ = gm.assemble(*bundle(tmp_path, 850, chunks), spans)
    spoken = [r for r in rows if r["text"]]
    assert [r["text"] for r in spoken] == ["早", "去吗", "不", "等等", "慢走", "好"]
    assert [r["speaker"] for r in spoken] == [s["speaker"] for s in spans]
    assert spoken[2]["start"] == 833 and spoken[2]["flags"]
    assert spoken[-1]["start"] == 848


def test_fallback_anonymous_identity_and_repeated_words(tmp_path):
    chunks = [
        [
            word(831, 831.3, 1, "嗯"),
            word(831.4, 831.8, 1, "嗯"),
            word(832, 833, 2, "Hi"),
        ],
        [
            word(1, 1.3, 0, "嗯"),
            word(1.4, 1.8, 0, "嗯"),
            word(2, 3, 3, "Hi"),
            word(15, 16, 0, "啊"),
        ],
    ]
    rows, _ = gm.assemble(*bundle(tmp_path, 850, chunks), [])
    spoken = [r for r in rows if r["text"]]
    assert "".join(r["text"] for r in spoken) == "嗯嗯Hi啊"
    assert spoken[0]["speaker"] == spoken[-1]["speaker"] != spoken[1]["speaker"]
    assert all(r["flags"] for r in rows)


def test_seam_alternative_kept_and_empty_tail_visible(tmp_path):
    chunks = [[word(835, 836, 0, "能来")], [word(5, 6, 0, "不来")]]
    rows, _ = gm.assemble(
        *bundle(tmp_path, 921, chunks), [segment(835, 836, 1), segment(837, 837.4, 2)]
    )
    main = next(r for r in rows if r["text"])
    assert main["text"] == "不来" and main["alternatives"][0]["text"] == "能来"
    assert "切段分歧" in main["flags"]
    assert any(r["start"] == 837 and not r["text"] for r in rows)
    assert rows[-1]["end"] == 921 and "未确认静音" in rows[-1]["flags"][0]


def test_reject_wrong_audio_and_incomplete_jobs(tmp_path):
    path, sha, n = bundle(tmp_path, 912, [[], []])
    with pytest.raises(ValueError):
        gm.unpack(path, "b" * 64, n)
    with pytest.raises(ValueError):
        gm.unpack(path, sha, n + job.RATE)
    data = json.loads(path.read_text())
    data["parts"].pop()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        gm.unpack(path, sha, n)


def test_match_refuses_one_off_or_ambiguous_voice():
    def match(seq):
        rows = [
            dict(speaker=i, score=x) for i, scores in enumerate(seq, 1) for x in scores
        ]
        return gm.voice_match(rows, 0.5)[0]

    assert match([[0.89]]) is None
    assert match([[0.49, 0.49, 0.49], [0.3, 0.2]]) is None
    assert match([[0.62, 0.66, 0.63], [0.60, 0.62, 0.64]]) is None
    assert match([[None, 0.63, 0.80, 0.66], [0.33, 0.28]]) == 1


def test_secondary_only_on_selected_windows(monkeypatch, tmp_path):
    rows, _ = gm.assemble(
        *bundle(tmp_path, 3, [[word(0, 1, 0, "好。"), word(1, 2, 0, "会来")]]),
        [segment(0, 3, 1)],
    )

    def decode(a, b, c, windows, *rest):
        assert windows == [dict(start=1, end=2), dict(start=2, end=3)]
        for w in windows:
            yield w, {"sensevoice": {"text": "不来"}, "qwen3-asr": {"text": "不来"}}

    monkeypatch.setattr(gm, "decode_channels", decode)
    gm.enrich(rows, None, None, None, None, None, None, ["sensevoice", "qwen3-asr"], {})
    assert rows[1]["text"] == "会来" and rows[1]["disagreement"]
    assert rows[2]["text"] == "不来" and rows[2]["flags"]
    assert "否定表达不同" in meeting_words.priority_reviews(rows)[0]["reasons"]


def test_official_rest_shape_and_fail_closed():
    t = {
        "text": "Hello world!",
        "speakerLabel": "spk:0",
        "words": [
            dict(word="Hello", startOffset="0.100s", endOffset="0.400s"),
            dict(word="world", startOffset="0.500s", endOffset="0.800s"),
        ],
    }
    payload = {
        "candidates": [
            dict(content={"parts": [dict(audioTranscription=t)]}, finishReason="STOP")
        ]
    }
    output = job.parse_response(payload, 1)
    assert "".join(w[4] for w in output) == t["text"]
    assert output[0][:3] == [0.1, 0.4, "spk:0"]
    payload["candidates"][0]["finishReason"] = "MAX_TOKENS"
    with pytest.raises(ValueError):
        job.parse_response(payload, 1)
    payload["candidates"][0]["finishReason"] = "STOP"
    t["words"] = []
    with pytest.raises(ValueError):
        job.parse_response(payload, 1)


def test_meeting_cli_through_markdown(monkeypatch, tmp_path):
    wav = tmp_path / "sound.wav"
    with wave.open(str(wav), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(bytes(12 * 32000))
    words = [
        [
            word(0, 3, 0, "一。"),
            word(3, 6, 0, "二。"),
            word(6, 9, 0, "三。"),
            word(9, 12, 1, "再见。"),
        ]
    ]
    path, _, _ = bundle(tmp_path, 12, words, job.sha256(wav))
    spans = [segment(i, i + 3, 1 if i < 9 else 2) for i in range(0, 12, 3)]
    monkeypatch.setattr(meeting, "detect", lambda *a: [])
    monkeypatch.setattr(meeting, "label_audio", lambda *a: spans)

    def reference(*args, **kwargs):
        out = tmp_path / "profile.json"
        out.write_text(
            json.dumps(
                dict(
                    spans=[
                        dict(s, score=0.75 if s["start"] < 9 else 0.15) for s in spans
                    ]
                )
            )
        )
        return out

    monkeypatch.setattr(self_voice, "match_reference", reference)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "meeting",
            "--backend",
            "gemini",
            "--input",
            str(wav),
            "--workdir",
            str(tmp_path),
            "--gemini-result",
            str(path),
            "--seg-model",
            str(wav),
            "--emb-model",
            str(wav),
            "--main-speaker",
            "甲",
            "--main-speaker",
            "乙",
            "--self-name",
            "甲",
            "--self-reference",
            str(wav),
            "--speechbrain-dir",
            str(tmp_path),
        ],
    )
    meeting.main()
    directory = next(tmp_path.rglob("context-*"))
    dest = directory / "responses"
    dest.mkdir()
    packet = next(directory.glob("packet-*.json"))
    content = json.loads(packet.read_text())
    assert [r["speaker"] for r in content["rows"]] == ["甲"] * 3 + ["发言人2"]
    groups = [
        dict(
            first=r["index"],
            last=r["index"],
            text=r["text"],
            speaker=r["speaker"],
            basis="asr",
            reason="原文",
            needs_review=False,
        )
        for r in content["rows"]
    ]
    (dest / packet.name).write_text(
        json.dumps(dict(packet_id=content["packet_id"], groups=groups))
    )
    final = context_review.finalize(directory, dest)
    text = (final / "reading.md").read_text()
    assert "甲" in text and "乙" not in text and "发言人2" in text
    assert (final / "replay.md").exists() and (final / "audit.json").exists()
