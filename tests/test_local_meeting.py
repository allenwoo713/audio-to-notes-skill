import sys
from pathlib import Path
from types import SimpleNamespace


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import local_acoustics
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
    args = SimpleNamespace(qwen_model_dir=str(tmp_path))
    first = meeting.model_fingerprint(args, None, "qwen3-asr")
    external.write_bytes(b"other")
    assert first != meeting.model_fingerprint(args, None, "qwen3-asr")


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
