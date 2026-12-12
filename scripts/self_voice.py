"""Score isolated speech against a supplied reference without naming whole clusters."""

import os
from pathlib import Path
import tempfile

from meeting import atomic_text, digest, json_text
from local_acoustics import snapshot
import transcribe


def match_reference(out, audio, spans, offset, args, source_hash=None):
    from importlib.metadata import version

    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from speechbrain.inference.speaker import SpeakerRecognition
    from meeting import PcmAudio
    from context_review import signature

    folder = args.speechbrain_dir.resolve()
    if not (folder / "hyperparams.yaml").is_file():
        raise ValueError("Expected the downloaded SpeechBrain ECAPA VoxCeleb snapshot")
    minimum = 2.0
    config = dict(
        source_sha256=source_hash or digest(out / "turns.json"),
        reference_sha256=digest(args.self_reference),
        model=snapshot(folder, digest),
        speechbrain=version("speechbrain"),
        threshold=args.self_threshold,
        minimum_seconds=minimum,
        format=1,
    )
    dest = out / ("self-voice-" + signature(config)[:16] + ".json")
    if dest.is_file():
        return dest

    torch.set_num_threads(args.threads)
    with tempfile.TemporaryDirectory() as temp, torch.inference_mode():
        wav = Path(temp) / "reference.wav"
        transcribe.to_wav(str(args.self_reference), str(wav), transcribe.find_ffmpeg())
        reference = PcmAudio(wav)
        try:
            if len(reference) < 3 * 16000:
                raise ValueError(
                    "Supply at least three seconds of isolated reference speech"
                )
            model = SpeakerRecognition.from_hparams(
                source=str(folder),
                savedir=str(Path(temp) / "model"),
                overrides={"pretrained_path": str(folder)},
                run_opts={"device": "cpu"},
            )

            def encode(samples):
                return model.encode_batch(
                    torch.from_numpy(samples).unsqueeze(0), normalize=False
                )

            profile = encode(reference[:])
        finally:
            reference.close()
        rows = []
        for span in spans:
            a, b = span["start"], span["end"]
            row = dict(
                speaker=span["speaker"],
                start=round(offset + a, 3),
                end=round(offset + b, 3),
            )
            if span["speaker"] in {"重叠", "待确认"} or b - a < minimum:
                row.update(status="insufficient_evidence", score=None)
            else:
                samples = audio[round(a * 16000) : round(b * 16000)]
                score = float(model.similarity(profile, encode(samples)).item())
                row.update(
                    status="self_candidate"
                    if score > args.self_threshold
                    else "no_match",
                    score=round(score, 6),
                )
            rows.append(row)
    atomic_text(dest, json_text(dict(config=config, spans=rows)))
    return dest
