import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from context_review import finalize, prepare, validate


@pytest.fixture
def recording(tmp_path):
    rows = [
        dict(
            start=1000.0 + i,
            end=1001.0 + i,
            speaker=f"发言人{i + 1}",
            text=word,
            variants={"sensevoice": word, "qwen3-asr": word},
        )
        for i, word in enumerate(["one", "two", "three", "four", ""])
    ]
    turns = tmp_path / "turns.json"
    turns.write_text(json.dumps(rows, ensure_ascii=False))
    turns.with_name("source.json").write_text(
        json.dumps({"audio_sha256": "test-audio"})
    )
    return rows, turns


def response(packet):
    return dict(
        packet_id=packet["packet_id"],
        groups=[
            dict(
                first=r["index"],
                last=r["index"],
                text=r["text"],
                speaker=r["speaker"] if r["text"] else "待确认",
                basis="asr",
                reason="Compared two ASRs",
                needs_review=not r["text"],
            )
            for r in packet["rows"]
            if packet["first"] <= r["index"] <= packet["last"]
        ],
    )


def test_three_hint_names_leave_four_voices_and_an_unrecognized_interval(recording):
    rows, turns = recording
    directory = prepare(turns, ["A", "B", "C"], window=2.0, halo=1.0)
    answers = directory / "responses"
    answers.mkdir()
    for path in sorted(directory.glob("packet-*.json")):
        packet = json.loads(path.read_text())
        if packet["first"] == 2:
            assert [r["index"] for r in packet["rows"]] == [1, 2, 3, 4]
        (answers / path.name).write_text(json.dumps(response(packet)))
    edition = finalize(directory, answers)
    audit = json.loads((edition / "audit.json").read_text())
    assert [g["speaker"] for g in audit["groups"][:4]] == [
        r["speaker"] for r in rows[:4]
    ]
    assert [(g["start"], g["end"]) for g in audit["groups"]] == [
        (r["start"], r["end"]) for r in rows
    ]
    assert "00:16:44.000" in (edition / "reading.md").read_text()
    assert finalize(directory, answers) == edition


@pytest.mark.parametrize(
    "change",
    [
        {"speaker": "A"},
        {"speaker": "发言人8"},
        {"text": ""},
        {"first": 1},
        {"last": 1},
    ],
)
def test_reject_an_invented_speaker_dropped_or_mixed_speech(recording, change):
    rows, turns = recording
    directory = prepare(turns, ["A"])
    packet = json.loads((directory / "packet-0001.json").read_text())
    answer = response(packet)
    answer["groups"][0].update(change)
    with pytest.raises(ValueError):
        validate(packet, answer, rows)


def test_reviewer_resumes_and_rejects_changed_origins(recording):
    rows, turns = recording
    directory = prepare(turns, [], window=3, halo=1)
    answers = directory / "responses"
    answers.mkdir()
    packets = sorted(directory.glob("packet-*.json"))
    first, second = [response(json.loads(p.read_text())) for p in packets]
    (answers / packets[0].name).write_text(json.dumps(first))
    with pytest.raises(ValueError, match="Missing model response"):
        finalize(directory, answers)
    assert not list(directory.glob("reviewed-*"))
    # The external reviewer only receives the missing packet.
    code = "import sys,json; p=json.load(sys.stdin); assert p['first']==3; print(sys.argv[1])"
    edition = finalize(
        directory, answers, [sys.executable, "-c", code, json.dumps(second)]
    )
    assert (edition / "reading.md").is_file()
    assert json.loads((answers / packets[0].name).read_text()) == first
    turns.write_text(json.dumps(rows[:-1]))
    with pytest.raises(ValueError, match="Source transcript has changed"):
        finalize(directory, answers)
