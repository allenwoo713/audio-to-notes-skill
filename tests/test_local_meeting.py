import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import context_review
import local_acoustics
import local_notes
import meeting


def test_overlaps_clipping_and_repeated_tracks():
    rows = local_acoustics.spans_from_tracks(
        [(-1, 4, "a"), (1, 2, "a"), (2, 3, "b"), (4.5, 7, "b")], 6
    )
    assert [(x["start"], x["end"], x["speaker"]) for x in rows] == [
        (0, 2, "发言人1"),
        (2, 3, "重叠"),
        (3, 4, "发言人1"),
        (4.5, 6, "发言人2"),
    ]


def test_mlx_requires_apple_silicon(monkeypatch):
    monkeypatch.setattr(local_acoustics.platform, "system", lambda: "Linux")
    with pytest.raises(ValueError, match="Apple Silicon"):
        local_acoustics.mlx_fingerprint(None, None)


def test_external_decoder_weights_affect_cache(tmp_path):
    (tmp_path / "tokenizer").mkdir()
    for name in (
        "conv_frontend.onnx",
        "encoder.int8.onnx",
        "decoder.int8.onnx",
        "tokenizer/vocab.json",
        "tokenizer/merges.txt",
        "tokenizer/tokenizer_config.json",
    ):
        (tmp_path / name).write_bytes(b"a")
    external = tmp_path / "decoder.int8.onnx.data"
    external.write_bytes(b"first")
    args = SimpleNamespace(qwen_runtime="onnx", qwen_model_dir=str(tmp_path))
    first = meeting.model_fingerprint(args, None, "qwen3-asr")
    external.write_bytes(b"other")
    assert first != meeting.model_fingerprint(args, None, "qwen3-asr")


def test_local_choices_keep_source_turns_and_flag_conflicts(monkeypatch, capsys):
    rows = []
    for i, (a, b) in enumerate([("我来", "我不来"), ("听到了", "听到了"), ("", "")]):
        rows.append(
            dict(
                index=i,
                speaker="发言人1",
                start=i,
                end=i + 1,
                text=b,
                variants={"sensevoice": a, "qwen3-asr": b},
            )
        )
    packet = dict(
        first=0, last=2, rows=rows, packet_id="p", source={"main_participants": []}
    )
    monkeypatch.setattr(local_notes.sys, "stdin", io.StringIO(json.dumps(packet)))
    monkeypatch.setattr(local_notes, "completion", lambda *args: {"T0": "甲"})
    local_notes.review(SimpleNamespace(model="local", port=8080))
    groups = context_review.validate(packet, json.loads(capsys.readouterr().out), rows)
    assert [(g["text"], g["needs_review"]) for g in groups] == [
        ("〔待回听〕SenseVoice「我来」／Qwen「我不来」", True),
        ("听到了", False),
        ("", True),
    ]
    assert groups[-1]["speaker"] == "待确认"


def test_viewpoints_copy_conditions_and_reject_missing_choices(tmp_path, monkeypatch):
    audit = tmp_path / "audit.json"
    text = "如果测试通过，才可能下周上线。"
    audit.write_text(
        json.dumps(
            {
                "groups": [
                    dict(text=text, start=1, end=5, speaker="未知", needs_review=True)
                ]
            }
        )
    )
    out = tmp_path / "notes.md"
    args = SimpleNamespace(model="local", port=8080, audit=audit, out=out)
    monkeypatch.setattr(local_notes, "completion", lambda *a: {"T0": "保留"})
    local_notes.notes(args)
    assert text + "〔待回听〕" in out.read_text() and "00:00:01.000" in out.read_text()
    previous = out.read_bytes()
    monkeypatch.setattr(local_notes, "completion", lambda *a: {})
    with pytest.raises(ValueError):
        local_notes.notes(args)
    assert out.read_bytes() == previous


def test_community_adapter_retains_overlapping_annotation_and_open_count(
    monkeypatch, tmp_path
):
    import types
    import numpy as np

    calls = []
    annotation = SimpleNamespace(
        itertracks=lambda **kwargs: [
            (SimpleNamespace(start=0.0, end=0.8), 0, "a"),
            (SimpleNamespace(start=0.5, end=1.0), 1, "b"),
        ]
    )

    class Pipeline:
        @staticmethod
        def from_pretrained(folder):
            assert folder == str(tmp_path)

            def infer(data, **kwargs):
                assert data["sample_rate"] == 16000
                calls.append(kwargs)
                return SimpleNamespace(speaker_diarization=annotation)

            return infer

    parent = types.ModuleType("pyannote")
    module = types.ModuleType("pyannote.audio")
    module.Pipeline = Pipeline
    monkeypatch.setitem(sys.modules, "pyannote", parent)
    monkeypatch.setitem(sys.modules, "pyannote.audio", module)
    tensor = SimpleNamespace(unsqueeze=lambda dim: object())
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(set_num_threads=lambda n: None, from_numpy=lambda arr: tensor),
    )
    for count in (None, 2):
        rows = local_acoustics.community_spans(np.zeros(16000), tmp_path, count, 2)
        assert [(r["speaker"], r["end"]) for r in rows] == [
            ("发言人1", 0.5),
            ("重叠", 0.8),
            ("发言人2", 1.0),
        ]
    assert calls == [{}, {"num_speakers": 2}]
