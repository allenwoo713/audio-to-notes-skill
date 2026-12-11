"""Optional diarization backends for a managed meeting worker."""

from collections import Counter, defaultdict
from pathlib import Path
import os


def snapshot(folder, digest):
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f"Expected a downloaded model directory: {folder}")
    files = sorted(
        p
        for p in folder.rglob("*")
        if p.is_file()
        and not any(s.startswith(".") for s in p.relative_to(folder).parts)
        and p.suffix.lower() not in {".md", ".txt~"}
    )
    return [(p.relative_to(folder).as_posix(), digest(p)) for p in files]


def spans_from_tracks(tracks, duration):
    """Convert overlapping annotation tracks to disjoint anonymous/overlap spans."""
    events = defaultdict(Counter)
    for start, end, speaker in tracks:
        start, end = round(max(0.0, start), 3), round(min(duration, end), 3)
        if end > start:
            events[start][speaker] += 1
            events[end][speaker] -= 1
    active, names, spans = Counter(), {}, []
    previous = 0.0
    for time, changes in sorted(events.items()):
        if active and time > previous:
            if len(active) == 1:
                key = next(iter(active))
                label = names.setdefault(key, f"发言人{len(names) + 1}")
            else:
                label = "重叠"
            if spans and spans[-1]["end"] == previous and spans[-1]["speaker"] == label:
                spans[-1]["end"] = time
            else:
                spans.append(dict(start=previous, end=time, speaker=label))
        active.update(changes)
        active = +active
        previous = time
    return spans


def sherpa_spans(audio, seg, emb, count, threads):
    import sherpa_onnx
    from diarize import sherpa_config

    cfg = sherpa_config(str(seg), str(emb), threads, count or -1, 0.5)
    if not cfg.validate():
        raise ValueError("Invalid sherpa-onnx diarization configuration")
    engine = sherpa_onnx.OfflineSpeakerDiarization(cfg)
    result = engine.process(audio[:]).sort_by_start_time()
    tracks = ((r.start, r.end, r.speaker) for r in result)
    return spans_from_tracks(tracks, len(audio) / 16000)


def community_spans(audio, folder, count, threads):
    os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from pyannote.audio import Pipeline

    torch.set_num_threads(threads)
    pipeline = Pipeline.from_pretrained(str(Path(folder).resolve()))
    waveform = torch.from_numpy(audio[:]).unsqueeze(0)
    kwargs = {"num_speakers": count} if count is not None else {}
    result = pipeline({"waveform": waveform, "sample_rate": 16000}, **kwargs)
    # The exclusive annotation would overwrite simultaneous speech with one label.
    tracks = (
        (turn.start, turn.end, speaker)
        for turn, _, speaker in result.speaker_diarization.itertracks(yield_label=True)
    )
    return spans_from_tracks(tracks, len(audio) / 16000)
