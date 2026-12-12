#!/usr/bin/env python3
"""Turn-level, audio-only meeting transcript. Local CPU, anonymous within one file."""

import argparse
import errno
from contextlib import ExitStack
import hashlib
import itertools
import threading
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import tempfile
import shutil
from pathlib import Path

import numpy as np

import diarize
import transcribe
import meeting_words
import meeting_listening
import local_acoustics


def atomic_text(path, text):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as f:
        temp = Path(f.name)
        try:
            f.write(text)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    os.replace(temp, path)


def json_text(obj):
    return json.dumps(obj, ensure_ascii=False, indent=1) + "\n"


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def detect(audio, model_path, threads):
    import onnxruntime as rt

    rt.disable_telemetry_events()
    options = rt.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = rt.InferenceSession(
        str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    meta = session.get_modelmeta().custom_metadata_map
    if (
        meta.get("model_type") != "pyannote-segmentation-3.0"
        or meta.get("num_classes") != "7"
    ):
        raise ValueError(
            "Expected the seven-class pyannote segmentation-3.0 ONNX export"
        )
    win, shift, receptive = (
        int(meta[k])
        for k in ("window_size", "receptive_field_shift", "receptive_field_size")
    )
    rate = int(meta["sample_rate"])
    context = rate
    step = win - 2 * context
    spans = []
    window_counts = []
    exchanges = set()
    for origin in range(0, len(audio), step):
        end = min(origin + step, len(audio))
        window = np.zeros(win, np.float32)
        first, last = max(0, origin - context), min(len(audio), origin - context + win)
        offset = first - origin + context
        window[offset : offset + last - first] = audio[first:last]
        (scores,) = session.run(
            None, {session.get_inputs()[0].name: window[None, None]}
        )
        classes = scores[0].argmax(axis=1)
        centers = origin - context + receptive / 2 + np.arange(len(classes)) * shift
        keep = (centers >= origin) & (centers < end)
        centers, classes = centers[keep], classes[keep]
        if not len(classes):
            continue
        # Only isolated speech counts toward this lower bound; overlap and
        # isolated one-frame activations must not create fictitious participants.
        counts = np.bincount(classes, minlength=7)[1:4]
        local_count = int(np.sum(counts * shift >= 0.50 * rate))
        window_counts.append(local_count)
        bounds = np.r_[origin, (centers[1:] + centers[:-1]) / 2, end]
        index = 0
        for label, sequence in itertools.groupby(classes.tolist()):
            length = sum(1 for _ in sequence)
            a, b = bounds[index] / rate, bounds[index + length] / rate
            index += length
            if label:
                # Seven powerset classes: silence, three singletons, three pairs.
                # Slots reset in each window; never use the local slot as a person ID.
                if local_count >= 2:
                    exchanges.add(len(spans))
                spans.append((a, b, label >= 4))
        if origin and (origin // step) % 120 == 0:
            print(f"[meeting] speech boundaries {end / rate / 60:.0f} min", flush=True)
    # Repeated independent windows must support a lower bound. The global
    # clustering may still find more than the number heard in any one window.
    minimum_support = max(2, int(np.ceil(len(window_counts) * 0.005)))
    lower = max(
        (k for k in (1, 2, 3) if sum(x >= k for x in window_counts) >= minimum_support),
        default=1,
    )
    return spans, lower, exchanges


def embedding(model, samples):
    stream = model.create_stream()
    stream.accept_waveform(16000, samples)
    stream.input_finished()
    if not model.is_ready(stream):
        return None
    v = np.asarray(model.compute(stream), dtype=np.float32)
    norm = np.linalg.norm(v)
    return v / norm if np.isfinite(norm) and norm > 0 else None


def cluster_voices(vectors, count=None, lower=1):
    """Estimate speaker count from gaps in a nearest-neighbor graph spectrum."""
    from scipy.cluster.hierarchy import cut_tree, linkage
    from scipy.linalg import eigh

    n = len(vectors)
    if count is not None and (count < 1 or count > n):
        raise ValueError("Requested speaker count exceeds the available voice samples")
    if n == 1 or count == 1:
        return np.zeros(n, dtype=int)
    affinity = np.clip(vectors @ vectors.T, -1, 1)
    if count is None and lower == 1 and np.quantile(affinity, 0.05) > 0.80:
        return np.zeros(n, dtype=int)
    if n < 6:
        if count is None:
            from scipy.cluster.hierarchy import fcluster

            return (
                fcluster(
                    linkage(vectors, method="average", metric="cosine"),
                    0.60,
                    criterion="distance",
                )
                - 1
            )
        return cut_tree(
            linkage(vectors, method="average", metric="cosine"), n_clusters=[count]
        ).ravel()
    rank = np.argsort(-affinity, axis=1, kind="stable")
    limit = min(n - 1, max(lower, 2, int(np.sqrt(n))), 32)
    if count:
        limit = min(n - 1, max(limit, count))
    best = None
    for neighbors in np.unique(
        np.clip(
            np.rint(n * np.array([0.02, 0.04, 0.06, 0.08, 0.10, 0.15])).astype(int),
            3,
            n,
        )
    ):
        graph = np.zeros_like(affinity, dtype=np.float64)
        np.put_along_axis(graph, rank[:, :neighbors], 1.0, axis=1)
        graph = (graph + graph.T) / 2
        lap = np.diag(graph.sum(axis=1)) - graph
        eig, basis = eigh(lap, subset_by_index=[0, limit])
        gap = np.diff(eig)
        k = count or (int(np.argmax(gap[lower - 1 :])) + lower)
        strength = gap[min(k, len(gap)) - 1] / max(float(graph.sum(axis=1).max()), 1.0)
        cost = neighbors / max(strength, 1e-8)
        if best is None or cost < best[0]:
            best = (cost, k, basis)
    _, k, basis = best
    if k == 1:
        return np.zeros(n, dtype=int)
    if k == n:
        return np.arange(n)
    points = basis[:, :k]
    points /= np.maximum(np.linalg.norm(points, axis=1, keepdims=True), 1e-8)
    return cut_tree(linkage(points, method="ward"), n_clusters=[k]).ravel()


def label_audio(audio, detection, model_path, count, threads):
    spans, lower, exchanges = detection
    import sherpa_onnx

    extract = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(model_path), num_threads=threads
        )
    )
    vectors = {}
    for i, (a, b, overlap) in enumerate(spans):
        if overlap or b - a < 0.50:
            continue
        pad = min(0.12, (b - a) * 0.05)
        v = embedding(extract, audio[int((a + pad) * 16000) : int((b - pad) * 16000)])
        if v is not None:
            vectors[i] = v
    reliable = [i for i in vectors if spans[i][1] - spans[i][0] >= 1.5]
    if not reliable or (count and len(reliable) < count):
        reliable = list(vectors)
    if count and len(reliable) < count:
        print(
            "[meeting] Insufficient speech to support the supplied speaker count",
            file=sys.stderr,
        )
    chosen = np.linspace(
        0, len(reliable) - 1, min(max(500, count or 0), len(reliable)), dtype=int
    )
    selected = [reliable[k] for k in chosen]
    alternating = [
        i for i in vectors if i in exchanges and spans[i][1] - spans[i][0] >= 0.85
    ]
    if alternating:
        supplement = np.linspace(
            0, len(alternating) - 1, min(160, len(alternating)), dtype=int
        )
        selected = sorted(set(selected) | {alternating[k] for k in supplement})
    profiles = []
    if selected:
        training = np.array([vectors[k] for k in selected])
        labels = cluster_voices(
            training,
            min(count, len(training)) if count else None,
            min(lower, max(1, len(training) - 1)),
        )
        profiles = [training[labels == k] for k in np.unique(labels)]
    names, result = {}, []
    for i, (a, b, overlap) in enumerate(spans):
        label = "重叠" if overlap else "待确认"
        if i in vectors and profiles:
            scores = []
            for group in profiles:
                nearest = np.sort(group @ vectors[i])[-5:]
                scores.append(float(nearest.mean()))
            best = int(np.argmax(scores))
            runner_up = sorted(scores)[-2] if len(scores) > 1 else -1.0
            if scores[best] >= 0.32 and scores[best] - runner_up >= 0.04:
                if best not in names:
                    names[best] = f"发言人{len(names) + 1}"
                label = names[best]
        result.append({"start": round(a, 3), "end": round(b, 3), "speaker": label})
    return result


def recognition_turns(spans):
    """Preserve changes of speaker, including overlap, before recognizing text."""
    turns = []
    for s in spans:
        if (
            turns
            and s["speaker"] not in {"待确认", "重叠"}
            and s["speaker"] == turns[-1]["speaker"]
            and s["start"] - turns[-1]["end"] <= 0.6
            and s["end"] - turns[-1]["start"] <= 18
        ):
            turns[-1]["end"] = s["end"]
        else:
            turns.append(s.copy())
    return turns


def timestamp(t):
    ms = round(t * 1000)
    seconds, millis = divmod(ms, 1000)
    return f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}.{millis:03d}"


def model_fingerprint(args, scripts, backend):
    if backend == "sensevoice":
        files = [
            transcribe._find_file(
                arg,
                "A2N_SENSEVOICE_DIR",
                str(scripts),
                "sherpa-onnx-sense-voice",
                filename,
            )
            for arg, filename in [
                (args.sensevoice_model, "model.int8.onnx"),
                (args.sensevoice_tokens, "tokens.txt"),
            ]
        ]
    else:
        folder = Path(transcribe.qwen_model_dir(args))
        files = [
            folder / name
            for name in ("conv_frontend.onnx", "encoder.int8.onnx", "decoder.int8.onnx")
        ]
        files += sorted(folder.glob("*.onnx.data*"))
        required = ("vocab.json", "merges.txt", "tokenizer_config.json")
        if not all((folder / "tokenizer" / f).is_file() for f in required):
            raise SystemExit("Missing Qwen tokenizer. See references/transcription.md")
        files += sorted(p for p in (folder / "tokenizer").glob("*") if p.is_file())
    if any(f is None or not Path(f).is_file() for f in files):
        raise SystemExit(f"Missing {backend} weights. See references/transcription.md")
    return [(Path(f).name, digest(f)) for f in files]


def decode(
    audio, turns, args, scripts, work, backend, fingerprint, input_key="original"
):
    import sherpa_onnx

    signature = {
        "version": 3,
        "input": input_key,
        "backend": backend,
        "turns": hashlib.sha256(json_text(turns).encode()).hexdigest(),
        "models": fingerprint,
    }
    cache = (
        work / "recognition" / hashlib.sha256(json_text(signature).encode()).hexdigest()
    )
    cache.mkdir(parents=True, exist_ok=True)
    local = threading.local()

    def group(index):
        part = cache / f"{index:06d}.json"
        if part.exists():
            return json.loads(part.read_text(encoding="utf-8"))
        if not hasattr(local, "recognizer"):
            local.recognizer = (
                transcribe.make_sensevoice_recognizer(args, str(scripts), sherpa_onnx)
                if backend == "sensevoice"
                else transcribe.make_qwen_recognizer(args, sherpa_onnx)
            )
        texts = []
        for turn in turns[index : index + 16]:
            samples = audio[round(turn["start"] * 16000) : round(turn["end"] * 16000)]
            # Very short fragments are retained for review, not expanded into adjoining speakers.
            if len(samples) < 4000:
                texts.append({"text": ""})
                continue
            stream = local.recognizer.create_stream()
            stream.accept_waveform(16000, samples)
            local.recognizer.decode_stream(stream)
            result = stream.result
            record = {"text": result.text.strip()}
            if backend == "sensevoice":
                record.update(tokens=result.tokens, timestamps=result.timestamps)
            texts.append(record)
        atomic_text(part, json_text(texts))
        return texts

    values = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for texts in pool.map(group, range(0, len(turns), 16)):
            values.extend(texts)
            if len(values) % 128 == 0:
                print(f"[meeting] {backend} {len(values)}/{len(turns)}", flush=True)
    return values


def decode_channels(
    audio,
    enhanced,
    enhanced_digest,
    windows,
    args,
    scripts,
    work,
    engines,
    fingerprints,
):
    """Decode original windows, then compare enhanced audio where it can help."""
    variants = {
        engine: decode(
            audio, windows, args, scripts, work, engine, fingerprints[engine]
        )
        for engine in engines
    }
    retry_indices = []
    if enhanced is not None:
        for i, window in enumerate(windows):
            texts = {normalized(variants[e][i]["text"]) for e in engines}
            if (
                args.speech_enhancement == "always"
                or "" in texts
                or len(texts) > 1
                or meeting_listening.quiet(
                    audio[round(window["start"] * 16000) : round(window["end"] * 16000)]
                )
            ):
                retry_indices.append(i)
    retry_windows = [windows[i] for i in retry_indices]
    retry = {}
    if retry_windows:
        for engine in engines:
            readings = decode(
                enhanced,
                retry_windows,
                args,
                scripts,
                work,
                engine,
                fingerprints[engine],
                input_key=enhanced_digest or meeting_listening.FILTERS,
            )
            retry[engine] = dict(zip(retry_indices, readings))
    for i, window in enumerate(windows):
        hypotheses = {k: v[i] for k, v in variants.items()}
        if retry and i in retry[engines[0]]:
            raw = hypotheses
            boosted = {e: retry[e][i] for e in engines}
            hypotheses = meeting_listening.select_hypotheses(raw, boosted, normalized)
            for e in engines:
                hypotheses["original/" + e] = raw[e]
                hypotheses["enhanced/" + e] = boosted[e]
        yield window, hypotheses


def normalized(text):
    return "".join(c.casefold() for c in text if c.isalnum())


def render(turns):
    lines = [
        "# 会议逐字稿",
        "",
        "编号在本场内有效。段内方括号标出插话的时间和归属；同一段内的待确认片段可能来自不同人。",
        "",
    ]
    omitted = sum(not row["text"] for row in turns)
    if omitted:
        lines.extend(
            [f"{omitted} 个声学区间未识别出文字，详细时间保存在 turns.json。", ""]
        )
    uncertain = {"重叠", "待确认"}
    voiced = [r for r in turns if r["text"].strip()]
    paragraphs = []
    i = 0
    while i < len(voiced):
        row = voiced[i]
        speaker = row["speaker"]
        prev = paragraphs[-1] if paragraphs else None
        nearby = (
            prev is not None
            and row["start"] - prev["end"] <= 1.2
            and row["end"] - prev["start"] <= 40
        )
        if nearby and speaker == prev["speaker"]:
            # An unresolved paragraph may contain multiple people. Give each
            # further fragment its own listening time even inside this block.
            marker = f"〔{timestamp(row['start'])}〕" if speaker in uncertain else ""
            prev["text"] += " " + marker + row["text"]
            prev["end"] = row["end"]
        elif nearby and prev["speaker"] not in uncertain and speaker in uncertain:
            # Print a brief unresolved interruption inline only if the same
            # known voice immediately resumes. The interjection keeps its label.
            j = i
            while j < len(voiced) and voiced[j]["speaker"] in uncertain:
                if voiced[j]["end"] - row["start"] > 1.5:
                    break
                j += 1
            if (
                j < len(voiced)
                and voiced[j]["speaker"] == prev["speaker"]
                and voiced[j]["start"] - prev["end"] <= 2.7
                and voiced[j]["start"] - voiced[j - 1]["end"] <= 1.2
                and voiced[j]["end"] - prev["start"] <= 40
            ):
                for aside in voiced[i:j]:
                    prev["text"] += (
                        f" 〔{aside['speaker']} {timestamp(aside['start'])}｜"
                        f"{aside['text']}〕"
                    )
                prev["end"] = voiced[j - 1]["end"]
                i = j
                continue
            paragraphs.append(dict(row))
        else:
            paragraphs.append(dict(row))
        i += 1
    if not paragraphs:
        lines.append("未识别出可发布的语句。")
    for row in paragraphs:
        lines.extend(
            [
                f"**{row['speaker']}** `{timestamp(row['start'])}–{timestamp(row['end'])}`",
                row["text"],
                "",
            ]
        )
    return "\n".join(lines)


class PcmAudio:
    """Convert only the requested span of memory-mapped mono PCM to float32."""

    def __init__(self, path):
        from scipy.io import wavfile

        rate, self.samples = wavfile.read(path, mmap=True)
        if rate != 16000 or self.samples.ndim != 1 or self.samples.dtype != np.int16:
            raise ValueError("Expected 16 kHz mono 16-bit PCM from ffmpeg")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, span):
        return self.samples[span].astype(np.float32) / 32768

    def close(self):
        self.samples._mmap.close()


def publish(out, turns, issues, provenance):
    # The directory appears only after all artifacts are complete.
    if out.is_dir():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(dir=out.parent))
    try:
        (temp / "turns.json").write_text(json_text(turns), encoding="utf-8")
        (temp / "transcript.md").write_text(render(turns), encoding="utf-8")
        (temp / "source.json").write_text(json_text(provenance), encoding="utf-8")
        (temp / "edits-template.json").write_text(
            json_text({"source_sha256": digest(temp / "turns.json"), "changes": []}),
            encoding="utf-8",
        )
        if issues is not None:
            (temp / "review.json").write_text(json_text(issues), encoding="utf-8")
            (temp / "review-first.json").write_text(
                json_text(meeting_words.priority_reviews(issues)), encoding="utf-8"
            )
        try:
            temp.rename(out)
        except OSError as error:
            if (
                error.errno not in {errno.EEXIST, errno.ENOTEMPTY, errno.EACCES}
                or not out.is_dir()
            ):
                raise
    finally:
        shutil.rmtree(temp, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--workdir", required=True)
    parser.add_argument(
        "--backend",
        choices=("sensevoice", "qwen3-asr", "both", "gemini"),
        default="sensevoice",
    )
    parser.add_argument(
        "--num-speakers",
        type=int,
        help="Exact total only when everyone in the recording is known",
    )
    parser.add_argument(
        "--main-speaker",
        action="append",
        default=[],
        help="Possible main participant; repeatable, never sets the cluster count",
    )
    parser.add_argument(
        "--start-seconds",
        type=float,
        default=0.0,
        help="Start of excerpt on the original audio clock",
    )
    parser.add_argument(
        "--end-seconds",
        type=float,
        help="Exclusive end of excerpt on the original audio clock",
    )
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    engines_group = parser.add_mutually_exclusive_group()
    engines_group.add_argument(
        "--diarizer",
        choices=("spectral", "sherpa"),
        help="ONNX acoustic clustering (default: spectral)",
    )
    engines_group.add_argument(
        "--pyannote-dir",
        type=Path,
        help="Use a local Community-1 pipeline for diarization",
    )
    parser.add_argument(
        "--self-reference",
        type=Path,
        help="Reference recording of yourself for local candidate matching",
    )
    parser.add_argument(
        "--speechbrain-dir",
        type=Path,
        help="Downloaded SpeechBrain ECAPA VoxCeleb directory",
    )
    parser.add_argument(
        "--self-threshold",
        type=float,
        default=0.50,
        help="Minimum cosine score for a candidate",
    )
    parser.add_argument(
        "--speech-enhancement",
        choices=("auto", "always", "off"),
        default="auto",
        help="Compare original and enhanced speech for ASR (auto targets weak or disputed windows)",
    )
    parser.add_argument("--vad-model")
    parser.add_argument("--seg-model")
    parser.add_argument("--emb-model")
    parser.add_argument("--qwen-model-dir")
    parser.add_argument("--sensevoice-model")
    parser.add_argument("--sensevoice-tokens")
    parser.add_argument(
        "--review-command",
        nargs=argparse.REMAINDER,
        help="Run a JSON stdin/stdout context reviewer after dual ASR or Gemini; specify last",
    )
    parser.add_argument(
        "--gemini-result",
        type=Path,
        help="Completed Drive job from the private Gemini worker",
    )
    parser.add_argument(
        "--gemini-recheck",
        action="store_true",
        help="Run SenseVoice + Qwen on flagged or critical Gemini spans",
    )
    parser.add_argument(
        "--self-name", help="Identity of the supplied clean reference in Gemini mode"
    )
    args = parser.parse_args()
    if args.backend == "gemini":
        if not args.gemini_result or args.start_seconds or args.end_seconds is not None:
            parser.error("Gemini requires --gemini-result and the full original file")
        if args.self_name and (
            not args.self_reference
            or not args.self_name.strip()
            or len(args.self_name) > 64
        ):
            parser.error("--self-name needs a clean --self-reference and a name")
    elif args.gemini_result or args.gemini_recheck or args.self_name:
        parser.error("Gemini options require --backend gemini")
    if bool(args.self_reference) != bool(args.speechbrain_dir):
        parser.error("--self-reference and --speechbrain-dir are used together")
    if not -1 <= args.self_threshold <= 1:
        parser.error("--self-threshold must be a cosine score between -1 and 1")
    if args.pyannote_dir and not (args.pyannote_dir / "config.yaml").is_file():
        parser.error(
            "--pyannote-dir requires a downloaded Community-1 pipeline with config.yaml"
        )
    if args.review_command is not None and (
        not args.review_command or args.backend not in {"both", "gemini"}
    ):
        parser.error(
            "--review-command requires --backend both or gemini and a reviewer executable"
        )
    if args.threads < 1 or (args.num_speakers is not None and args.num_speakers < 1):
        parser.error("threads and known speaker count must be positive")
    if (
        not np.isfinite(args.start_seconds)
        or args.start_seconds < 0
        or (
            args.end_seconds is not None
            and (
                not np.isfinite(args.end_seconds)
                or args.end_seconds <= args.start_seconds
            )
        )
    ):
        parser.error("Invalid source interval")
    scripts = Path(__file__).resolve().parent
    model_dir = str(scripts.parent / "models" / "diar")
    seg = diarize._resolve(
        args.seg_model,
        "A2N_DIAR_SEG_MODEL",
        ["model.onnx", "model.int8.onnx"],
        [model_dir],
    )
    emb = diarize._resolve(
        args.emb_model,
        "A2N_DIAR_EMB_MODEL",
        ["3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"],
        [model_dir],
    )
    if not args.pyannote_dir and (not seg or not emb):
        parser.error(
            "Set up acoustic models with scripts/download_models.sh or supply --seg-model and --emb-model."
        )
    engines = ["sensevoice", "qwen3-asr"] if args.backend == "both" else [args.backend]
    if args.backend == "gemini":
        engines = ["sensevoice", "qwen3-asr"] if args.gemini_recheck else []
    fingerprints = {
        engine: model_fingerprint(args, scripts, engine) for engine in engines
    }
    vad = transcribe._find_file(
        args.vad_model, "A2N_VAD_MODEL", str(scripts), "silero-vad", "silero_vad.onnx"
    )
    if args.backend != "gemini" and "sensevoice" in engines and not vad:
        parser.error(
            "Missing Silero VAD. Run scripts/download_models.sh or set --vad-model"
        )
    signature = {
        "pipeline": 4,
        "audio_sha256": digest(args.input),
    }
    if args.pyannote_dir:
        from importlib.metadata import version

        signature["community1"] = {
            "version": version("pyannote.audio"),
            "files": local_acoustics.snapshot(args.pyannote_dir, digest),
        }
    else:
        signature.update(seg_sha256=digest(seg), emb_sha256=digest(emb))
    signature["num_speakers"] = args.num_speakers
    if args.diarizer == "sherpa":
        from importlib.metadata import version

        signature["sherpa_clustering"] = version("sherpa-onnx")
    if args.start_seconds or args.end_seconds is not None:
        signature["source_interval_samples"] = [
            round(args.start_seconds * 16000),
            round(args.end_seconds * 16000) if args.end_seconds is not None else None,
        ]
    # Independent inputs and clustering options cannot collide in the shared cache.
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    work = Path(args.workdir) / "meeting" / key
    work.mkdir(parents=True, exist_ok=True)
    cache = work / "acoustic.json"
    with ExitStack() as resources:
        temp = resources.enter_context(tempfile.TemporaryDirectory())
        wav = str(Path(temp) / "audio.wav")
        transcribe.to_wav(args.input, wav, transcribe.find_ffmpeg())
        audio = PcmAudio(wav)
        resources.callback(audio.close)
        enhanced = None
        enhanced_digest = None
        if args.speech_enhancement != "off" and engines:
            processed = Path(temp) / "enhanced.wav"
            meeting_listening.enhance(
                transcribe.find_ffmpeg(), wav, processed, len(audio)
            )
            enhanced_digest = digest(processed)
            enhanced = PcmAudio(processed)
            resources.callback(enhanced.close)
            if len(enhanced) != len(audio):
                raise ValueError(
                    "Enhanced audio does not match the original sample count"
                )
        if "source_interval_samples" in signature:
            start, end = signature["source_interval_samples"]
            if start >= len(audio) or (
                end is not None and (end <= start or end > len(audio))
            ):
                parser.error("Excerpt outside decoded source audio")
            audio.samples = audio.samples[start:end]
            if enhanced is not None:
                enhanced.samples = enhanced.samples[start:end]
        run(
            audio,
            args,
            scripts,
            work,
            cache,
            seg,
            emb,
            signature,
            engines,
            fingerprints,
            vad,
            enhanced,
            enhanced_digest,
        )


def run(
    audio,
    args,
    scripts,
    work,
    cache,
    seg,
    emb,
    signature,
    engines,
    fingerprints,
    vad,
    enhanced=None,
    enhanced_digest=None,
):
    if cache.exists():
        spans = json.loads(cache.read_text())["spans"]
    else:
        print("[meeting] finding speaker changes from audio", flush=True)
        if args.pyannote_dir:
            spans = local_acoustics.community_spans(
                audio, args.pyannote_dir, args.num_speakers, args.threads
            )
        elif args.diarizer == "sherpa":
            spans = local_acoustics.sherpa_spans(
                audio, seg, emb, args.num_speakers, args.threads
            )
        else:
            spans = label_audio(
                audio,
                detect(audio, seg, args.threads),
                emb,
                args.num_speakers,
                args.threads,
            )
        atomic_text(cache, json_text({"source": signature, "spans": spans}))
    if args.backend == "gemini":
        from gemini_meeting import process

        return process(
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
        )
    contextual = "sensevoice" in engines
    if contextual:
        detections = [meeting_words.speech_windows(audio, vad)]
        if enhanced is not None:
            detections.append(meeting_words.speech_windows(enhanced, vad))
        windows = meeting_listening.windows(detections, spans, len(audio) / 16000)
    else:
        windows = recognition_turns(spans)
    starts = [s["start"] for s in spans]
    turns = []
    enhanced_windows = 0
    for window, hypotheses in decode_channels(
        audio,
        enhanced,
        enhanced_digest,
        windows,
        args,
        scripts,
        work,
        engines,
        fingerprints,
    ):
        if "original/" + engines[0] in hypotheses:
            enhanced_windows += 1
        if contextual:
            rows = meeting_words.align(window, hypotheses, spans, starts)
        else:
            rows = [
                dict(
                    window,
                    variants={k: v["text"] for k, v in hypotheses.items()},
                    alignment_review=False,
                )
            ]
        for row in rows:
            words = row["variants"]
            if "original/" + engines[0] in words:
                row["input_readings"] = {
                    channel: {e: words.pop(channel + "/" + e) for e in engines}
                    for channel in ("original", "enhanced")
                }
                row["input_disagreement"] = any(
                    normalized(row["input_readings"]["original"][e])
                    != normalized(row["input_readings"]["enhanced"][e])
                    for e in engines
                )
            row["index"] = len(turns)
            row["text"] = words.get("qwen3-asr") or words.get("sensevoice") or ""
            row["disagreement"] = len(set(normalized(t) for t in words.values())) > 1
            turns.append(row)
    offset = signature.get("source_interval_samples", [0])[0] / 16000
    if offset:
        for row in turns:
            row["start"] = round(row["start"] + offset, 3)
            row["end"] = round(row["end"] + offset, 3)
    provenance = dict(
        signature,
        engines=fingerprints,
        output_format=8,
        enhancement=args.speech_enhancement,
        enhancement_filter=meeting_listening.FILTERS if enhanced is not None else None,
        enhanced_audio_sha256=enhanced_digest,
        enhanced_windows=enhanced_windows,
        source_range=[offset, offset + len(audio) / 16000],
        recognition_windows=[
            [round(offset + w["start"], 3), round(offset + w["end"], 3)]
            for w in windows
        ],
        vad_sha256=digest(vad) if contextual else None,
    )
    generation = hashlib.sha256(json_text(provenance).encode()).hexdigest()[:16]
    out = work / args.backend / generation
    issues = None
    if args.backend == "both":
        issues = [
            s
            for s in turns
            if s["alignment_review"]
            or s.get("input_disagreement")
            or s["disagreement"]
            or s["speaker"] in {"待确认", "重叠"}
            or not s["text"]
        ]
    publish(out, turns, issues, provenance)
    if args.self_reference:
        from self_voice import match_reference

        matches = match_reference(out, audio, spans, offset, args)
        print(f"[meeting] Local voice candidates: {matches}", flush=True)
    if args.backend == "both":
        from context_review import finalize, prepare

        directory = prepare(out / "turns.json", args.main_speaker)
        print(
            f"[meeting] Machine draft ready; review context packets in {directory}",
            flush=True,
        )
        if args.review_command:
            edition = finalize(directory, directory / "responses", args.review_command)
            print(edition / "reading.md", flush=True)
            return
    print(out / "transcript.md", flush=True)


if __name__ == "__main__":
    main()
