import json
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import meeting_notes
import context_review


def test_cloud_notes_bind_source_times_and_require_all_reviewed_packets(tmp_path):
    g = dict(
        start=932,
        end=934,
        speaker="发言人2",
        text="如果通过，才可能出席。",
        needs_review=True,
    )
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"groups": [g] * 41}))
    dest = meeting_notes.prepare(audit, tmp_path / "work", "出席承诺")
    resp = tmp_path / "replies"
    resp.mkdir()
    paths = sorted(dest.glob("packet-*.json"))

    def reply(path, ids):
        (resp / path.name).write_text(
            json.dumps(
                dict(packet_id=json.loads(path.read_text())["packet_id"], groups=ids)
            )
        )

    reply(paths[0], [1])
    out = tmp_path / "notes.md"
    with pytest.raises(FileNotFoundError):
        meeting_notes.publish(audit, dest, resp, out)
    assert not out.exists()
    reply(paths[1], [])
    meeting_notes.publish(audit, dest, resp, out)
    prev = out.read_bytes()
    assert (
        "00:15:32.000" in out.read_text()
        and g["text"] + "〔待回听〕" in out.read_text()
    )
    reply(paths[1], [1])
    with pytest.raises(ValueError):
        meeting_notes.publish(audit, dest, resp, out)
    assert out.read_bytes() == prev
    audit.write_text(json.dumps({"groups": []}))
    with pytest.raises(ValueError, match="different audit"):
        meeting_notes.publish(audit, dest, resp, out)


def test_cloud_reviewer_cannot_clear_text_only_negation_dispute():
    row = dict(
        start=1.0,
        end=2.0,
        speaker="发言人1",
        text="我不来",
        variants={"sensevoice": "我会来", "qwen3-asr": "我不来"},
    )
    packet = dict(packet_id="p", first=0, last=0, source={"main_participants": []})
    group = dict(
        first=0,
        last=0,
        speaker="发言人1",
        text="我会来",
        needs_review=False,
        basis="context",
        reason="上下文推断",
    )
    (checked,) = context_review.validate(
        packet, dict(packet_id="p", groups=[group]), [row]
    )
    assert checked["needs_review"]
    assert "00:00:01.000" in context_review.conflict_line(
        checked["source_conflicts"][0]
    )
    assert all(
        v in context_review.conflict_line(checked["source_conflicts"][0])
        for v in row["variants"].values()
    )
