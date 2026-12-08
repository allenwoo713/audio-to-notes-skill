#!/usr/bin/env python3
"""Local speech-to-text. No API key required. Three pluggable backends:

  --backend sensevoice  (default)  sherpa-onnx SenseVoice (ONNX, CPU, no torch).
                                   Stronger on Chinese / zh-en code-switch;
                                   ~13x faster than whisper-small on the same 15-min
                                   clip in our local benchmark (RTF 0.04 vs 0.52).
  --backend qwen3-asr              Qwen3-ASR 0.6B INT8 with the same local VAD.
  --backend whisper                faster-whisper (CPU int8). Transformer ASR,
                                   self-segmenting, strong on English.
                                   segments via silero-VAD. NOTE: sherpa-onnx strips
                                   the model's emotion/event tags in post-processing
                                   (the token table still contains <|HAPPY|> etc., but
                                   there is no API flag to keep them -- verified on
                                   sherpa-onnx 1.13.4). For emotion, use --with-emotion
                                   (lazy funasr, reuses the decoded waveform) or run
                                   scripts/emotion.py separately.

Pipeline:
  input audio/video -> ffmpeg -> 16kHz mono WAV -> <backend> -> transcripts

Outputs (identical schema for both backends, under <workdir>/transcripts/):
  segments.json        : [{"start":float,"end":float,"text":str}, ...]
  transcript_full.txt  : plain full text
  transcript_timed.txt : "[mm:ss - mm:ss] text" per segment

Model locations are resolved from CLI flags -> env vars -> skill 'models/' ->
project cache. NO machine-specific absolute paths are hardcoded (portability rule).
See references/transcription.md for how to fetch each model with curl.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import wave

AUDIO_EXTS = {"mp3", "m4a", "wav", "ogg", "aac", "flac", "webm", "mp4", "mkv", "mov", "avi"}


# --------------------------------------------------------------------------- #
# shared helpers
# --------------------------------------------------------------------------- #
def find_ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    raise RuntimeError("ffmpeg not found. Install `imageio-ffmpeg` (pip) or system ffmpeg.")


def to_wav(src, dst, ffmpeg):
    cmd = [ffmpeg, "-y", "-i", src, "-ar", "16000", "-ac", "1", "-f", "wav", dst]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def read_wav_f32(path):
    """Read a 16k mono PCM16 wav into a float32 numpy array in [-1, 1]."""
    import numpy as np
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        raw = w.readframes(n)
    data = np.frombuffer(raw, dtype=np.int16).astype("float32") / 32768.0
    return data, sr


def fmt_ts(sec):
    m = int(sec // 60)
    s = int(sec % 60)
    return f"{m:02d}:{s:02d}"


def _dir_candidates(arg_dir, env_name, skill_dir, subname):
    """Ordered directories to probe for a model folder named <subname>."""
    cands = []
    if arg_dir:
        cands.append(arg_dir)
    env = os.environ.get(env_name)
    if env:
        cands.append(env)
    # 模型放在 skill 根目录的 models/ 下（scripts/ 的上一级）
    cands.append(os.path.join(os.path.dirname(skill_dir), "models", subname))
    # a sibling project cache (e.g. <project>/_asr_models/<subname>)
    proj = os.path.abspath(os.path.join(skill_dir, "..", "..", "..", "..", "_asr_models", subname))
    cands.append(proj)
    cands.append(os.path.expanduser(f"~/.cache/audio-to-notes/{subname}"))
    return cands


# --------------------------------------------------------------------------- #
# backend: faster-whisper
# --------------------------------------------------------------------------- #
def _whisper_model_dir(size, arg_dir, skill_dir):
    for c in _dir_candidates(arg_dir, "A2N_MODEL_DIR", skill_dir, f"faster-whisper-{size}"):
        # arg/env may point directly at the model dir, or at a parent containing it
        for p in (c, os.path.join(c, f"faster-whisper-{size}")):
            if os.path.isfile(os.path.join(p, "model.bin")):
                return p
    # also reuse legacy project cache _whisper_models/
    legacy = os.path.abspath(os.path.join(skill_dir, "..", "..", "..", "..", "_whisper_models", f"faster-whisper-{size}"))
    if os.path.isfile(os.path.join(legacy, "model.bin")):
        return legacy
    try:
        from faster_whisper import download_model
        target = os.path.join(os.path.expanduser("~/.cache/audio-to-notes"), f"faster-whisper-{size}")
        download_model(size, target)
        return target
    except Exception as e:
        sys.stderr.write(
            f"\n[transcribe] 无法定位/下载 faster-whisper-{size}：{e}\n"
            f"[transcribe] 请按 references/transcription.md 用 curl 下载模型，或设置 A2N_MODEL_DIR。\n"
        )
        sys.exit(1)


def run_whisper(args, wav_path, skill_dir):
    from faster_whisper import WhisperModel
    model_dir = _whisper_model_dir(args.model, args.model_dir, skill_dir)
    print(f"[transcribe] backend=whisper 模型：{model_dir}", flush=True)
    model = WhisperModel(model_dir, device=args.device, compute_type=args.compute_type,
                         cpu_threads=max(1, os.cpu_count() or 4))
    print(f"[transcribe] 开始听译（language={args.language}）...", flush=True)
    segments = []
    try:
        seg_gen, _ = model.transcribe(wav_path, language=args.language, beam_size=5,
                                      vad_filter=True, condition_on_previous_text=True)
    except Exception:
        seg_gen, _ = model.transcribe(wav_path, language=args.language, beam_size=5,
                                      vad_filter=False, condition_on_previous_text=True)
    for i, seg in enumerate(seg_gen):
        segments.append({"start": round(seg.start, 2), "end": round(seg.end, 2), "text": seg.text.strip()})
        if (i + 1) % 50 == 0:
            print(f"[transcribe] {i + 1} 段 ...", flush=True)
    return segments


# --------------------------------------------------------------------------- #
# backend: sherpa-onnx SenseVoice (+ silero VAD)
# --------------------------------------------------------------------------- #
def _find_file(arg_val, env_name, skill_dir, subname, filename):
    """Resolve a single model file path across candidate dirs."""
    if arg_val and os.path.isfile(arg_val):
        return arg_val
    for c in _dir_candidates(arg_val, env_name, skill_dir, subname):
        p = c if os.path.isfile(c) else os.path.join(c, filename)
        if os.path.isfile(p):
            return p
    return None


QWEN_PACK = "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"


def qwen_model_dir(args):
    override = args.qwen_model_dir or os.environ.get("A2N_QWEN_MODEL_DIR")
    default = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", QWEN_PACK)
    return os.path.realpath(os.path.expanduser(override or default))


def make_qwen_recognizer(args, sherpa):
    folder = qwen_model_dir(args)
    files = ["conv_frontend.onnx", "encoder.int8.onnx", "decoder.int8.onnx",
             "tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/tokenizer_config.json"]
    missing = [name for name in files if not os.path.isfile(os.path.join(folder, name))]
    if missing:
        raise SystemExit(f"[transcribe] Qwen3-ASR 模型不完整（{folder}）：{', '.join(missing)}。"
                         "请按 references/transcription.md 下载模型。")
    if not hasattr(sherpa.OfflineRecognizer, "from_qwen3_asr"):
        raise SystemExit("[transcribe] Qwen3-ASR 需要支持此模型的 sherpa-onnx，已验证版本为 1.13.8。")
    return sherpa.OfflineRecognizer.from_qwen3_asr(
        conv_frontend=os.path.join(folder, "conv_frontend.onnx"),
        encoder=os.path.join(folder, "encoder.int8.onnx"),
        decoder=os.path.join(folder, "decoder.int8.onnx"),
        tokenizer=os.path.join(folder, "tokenizer"), num_threads=getattr(args, "threads", min(4, os.cpu_count() or 1)),
        max_total_len=1024, max_new_tokens=256)


def make_sensevoice_recognizer(args, skill_dir, sherpa):
    sv_model = _find_file(args.sensevoice_model, "A2N_SENSEVOICE_DIR", skill_dir,
                          "sherpa-onnx-sense-voice", "model.int8.onnx")
    sv_tokens = _find_file(args.sensevoice_tokens, "A2N_SENSEVOICE_DIR", skill_dir,
                           "sherpa-onnx-sense-voice", "tokens.txt")
    if not sv_model or not sv_tokens:
        sys.stderr.write("[transcribe] 缺少 SenseVoice 模型或 tokens.txt。请按 references/transcription.md 下载。\n")
        sys.exit(2)
    return sherpa.OfflineRecognizer.from_sense_voice(
        model=sv_model, tokens=sv_tokens, use_itn=True,
        num_threads=getattr(args, "threads", max(1, os.cpu_count() or 4)))


def run_sherpa_asr(args, wav_path, skill_dir):
    try:
        import sherpa_onnx
    except ImportError as exc:
        sys.stderr.write(f"[transcribe] sherpa-onnx 不可用：{exc}\n")
        sys.exit(2)
    vad_model = _find_file(args.vad_model, "A2N_VAD_MODEL", skill_dir, "silero-vad", "silero_vad.onnx")
    if not vad_model:
        sys.stderr.write("[transcribe] 缺少 silero_vad.onnx，请下载后设置 --vad-model。\n")
        sys.exit(2)
    print(f"[transcribe] backend={args.backend} vad={vad_model}", flush=True)
    if args.backend == "qwen3-asr":
        recognizer = make_qwen_recognizer(args, sherpa_onnx)
    else:
        recognizer = make_sensevoice_recognizer(args, skill_dir, sherpa_onnx)
    audio, sr = read_wav_f32(wav_path)
    if sr != 16000:
        sys.stderr.write(f"[transcribe] 期望 16k，实际 {sr}Hz；请确认 ffmpeg 转码。\n")

    vad_cfg = sherpa_onnx.VadModelConfig()
    vad_cfg.silero_vad.model = vad_model
    vad_cfg.silero_vad.min_silence_duration = 0.25
    vad_cfg.silero_vad.min_speech_duration = 0.25
    if args.backend == "qwen3-asr":
        vad_cfg.silero_vad.max_speech_duration = 20
    vad_cfg.sample_rate = 16000
    vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=100)

    segments = []
    window = 512  # silero frame
    i = 0
    n = len(audio)
    count = 0

    def drain():
        nonlocal count
        while not vad.empty():
            seg = vad.front
            start = seg.start / 16000.0
            samples = seg.samples
            end = start + len(samples) / 16000.0
            st = recognizer.create_stream()
            st.accept_waveform(16000, samples)
            recognizer.decode_stream(st)
            text = st.result.text.strip()
            if text:
                segments.append({"start": round(start, 2), "end": round(end, 2), "text": text})
                count += 1
                if count % 50 == 0:
                    print(f"[transcribe] {count} 段 ...", flush=True)
            vad.pop()

    while i < n:
        chunk = audio[i:i + window]
        vad.accept_waveform(chunk)
        i += window
        drain()
    vad.flush()
    drain()
    segments.sort(key=lambda s: s["start"])
    return segments


# --------------------------------------------------------------------------- #
# cache manifest (prevents silently reusing stale segments.json across inputs)
# --------------------------------------------------------------------------- #
def _manifest_entry(args, input_path):
    """Describe this transcription run so we can detect stale cache reuse."""
    exists = os.path.isfile(input_path)
    entry = {
        "input": os.path.abspath(input_path),
        "input_size": os.path.getsize(input_path) if exists else None,
        "input_mtime": os.path.getmtime(input_path) if exists else None,
        "backend": args.backend,
        "model": args.model,
        "language": args.language,
        "with_emotion": bool(args.with_emotion),
        "emotion_model": args.emotion_model,
    }
    if args.backend == "qwen3-asr":
        entry["qwen_model_dir"] = qwen_model_dir(args)
    return entry


def _manifest_matches(manifest_path, args, input_path):
    if not os.path.isfile(manifest_path):
        return False
    try:
        m = json.load(open(manifest_path, encoding="utf-8"))
    except Exception:
        return False
    cur = _manifest_entry(args, input_path)
    return all(m.get(k) == cur.get(k) for k in cur)


def _run_inline_emotion(args, segments, wav_path, skill_dir, out_dir):
    """Optional SER: reuse the already-decoded waveform, lazy-import funasr."""
    try:
        sys.path.insert(0, skill_dir)
        from emotion import load_emotion_model, classify_emotions
        audio_emo, sr_emo = read_wav_f32(wav_path)
        model_emo = load_emotion_model(args.emotion_model)
        n_cls = classify_emotions(segments, audio_emo, sr_emo, model_emo)
        json.dump(segments, open(os.path.join(out_dir, "segments_emotion.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        with open(os.path.join(out_dir, "transcript_timed_emotion.txt"), "w", encoding="utf-8") as f:
            for s in segments:
                f.write(f"[{s.get('emotion', 'unknown')}] [{fmt_ts(s['start'])} - {fmt_ts(s['end'])}] {s['text']}\n")
        print(f"[transcribe] 情绪标注完成（{n_cls}/{len(segments)} 段有效）"
              f" -> {out_dir}/segments_emotion.json", flush=True)
    except ImportError as e:
        sys.stderr.write(
            f"\n[transcribe] funasr 未安装，跳过情绪标注：{e}\n"
            f"[transcribe] 启用：pip install -U funasr modelscope\n")
    except Exception as e:
        sys.stderr.write(f"\n[transcribe] 情绪标注失败（已保留转写结果）：{e}\n")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Local speech-to-text (pluggable backend)")
    ap.add_argument("--input", required=True, help="audio/video file path")
    ap.add_argument("--workdir", required=True, help="transcripts go to <workdir>/transcripts/")
    ap.add_argument("--backend", default="sensevoice", choices=["whisper", "sensevoice", "qwen3-asr"],
                    help="sensevoice (default) | qwen3-asr (local INT8) | whisper (faster-whisper)")
    ap.add_argument("--model", default="small", help="faster-whisper size (whisper backend only)")
    ap.add_argument("--language", default="zh", help="ISO code, e.g. zh / en (whisper backend)")
    ap.add_argument("--model-dir", default=None, help="explicit faster-whisper model dir")
    ap.add_argument("--sensevoice-model", default=None, help="SenseVoice model.int8.onnx path (or its dir)")
    ap.add_argument("--sensevoice-tokens", default=None, help="SenseVoice tokens.txt path (or its dir)")
    ap.add_argument("--qwen-model-dir", help="extracted Qwen3-ASR INT8 directory")
    ap.add_argument("--with-speakers", action="store_true", help="run local acoustic diarization after ASR")
    ap.add_argument("--num-speakers", type=int, help="known speaker count for --with-speakers; omit to estimate")
    ap.add_argument("--vad-model", default=None, help="silero_vad.onnx path (sensevoice and qwen3-asr)")
    ap.add_argument("--device", default="cpu", help="whisper: cpu (default) / cuda")
    ap.add_argument("--compute-type", default="int8", help="whisper: int8 (default) / float16 / float32")
    ap.add_argument("--force", action="store_true", help="re-transcribe even if segments.json exists")
    ap.add_argument("--with-emotion", action="store_true",
                    help="(optional) 转写同时复用已解码波形跑 emotion2vec+ 打情绪标签。"
                         "惰性 import funasr，默认路径仍零 torch。")
    ap.add_argument("--emotion-model", default="iic/emotion2vec_plus_large",
                    help="--with-emotion 时使用的 emotion2vec+ 模型 id（默认 _large ~1.94GB；可选 _base ~1.12GB / _seed）。"
                         "运行时间相近，large 情绪分布更合理（见 compare_emotion.py）。")
    args = ap.parse_args()
    if args.num_speakers is not None and (not args.with_speakers or args.num_speakers < 1):
        ap.error("--num-speakers requires --with-speakers and a positive speaker count")

    skill_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(args.workdir, "transcripts")
    os.makedirs(out_dir, exist_ok=True)
    seg_path = os.path.join(out_dir, "segments.json")
    manifest_path = os.path.join(out_dir, "manifest.json")

    # ---- reuse or re-run? ----
    # 防止跨输入静默复用旧的 segments.json：复用前必须校验 --input 存在且
    # manifest 记录的 input/backend/model/language/emotion 参数全匹配。
    segments = None
    if os.path.isfile(seg_path) and not args.force:
        if not os.path.isfile(args.input):
            sys.stderr.write(
                f"[transcribe] 复用失败：--input 不存在（{args.input}）。\n"
                f"[transcribe] 无法确认旧 segments.json 属于当前输入；请重新提供输入，或用 --force 强制重跑。\n"
            )
            sys.exit(1)
        if _manifest_matches(manifest_path, args, args.input):
            print(f"[transcribe] 复用已有 {seg_path}（manifest 匹配，--force 可强制重跑）", flush=True)
            segments = json.load(open(seg_path, encoding="utf-8"))
        else:
            print("[transcribe] 输入或参数与旧缓存不符，重新转写...", flush=True)

    if segments is None:
        # 任务隔离的临时目录：进程唯一，退出（含异常）自动清理，避免并发互相覆盖。
        with tempfile.TemporaryDirectory() as td:
            ffmpeg = find_ffmpeg()
            wav_path = os.path.join(td, "input.wav")
            print("[transcribe] 转码为 16kHz 单声道 WAV ...", flush=True)
            to_wav(args.input, wav_path, ffmpeg)

            if args.backend in ("sensevoice", "qwen3-asr"):
                segments = run_sherpa_asr(args, wav_path, skill_dir)
            else:
                segments = run_whisper(args, wav_path, skill_dir)

            json.dump(segments, open(seg_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            print(f"[transcribe] 完成 {len(segments)} 段 -> {seg_path}", flush=True)

            if args.with_emotion:
                _run_inline_emotion(args, segments, wav_path, skill_dir, out_dir)

            json.dump(_manifest_entry(args, args.input), open(manifest_path, "w", encoding="utf-8"),
                      ensure_ascii=False, indent=1)
        # TemporaryDirectory 退出时自动清理 wav

    elif args.with_emotion and not os.path.isfile(os.path.join(out_dir, "segments_emotion.json")):
        # 复用路径但本次要求情绪且尚未生成：重新解码一次（仍用隔离临时目录）
        with tempfile.TemporaryDirectory() as td:
            wav_path = os.path.join(td, "input.wav")
            to_wav(args.input, wav_path, find_ffmpeg())
            _run_inline_emotion(args, segments, wav_path, skill_dir, out_dir)

    full = "\n".join(s["text"] for s in segments)
    with open(os.path.join(out_dir, "transcript_full.txt"), "w", encoding="utf-8") as f:
        f.write(full)
    with open(os.path.join(out_dir, "transcript_timed.txt"), "w", encoding="utf-8") as f:
        for s in segments:
            f.write(f"[{fmt_ts(s['start'])} - {fmt_ts(s['end'])}] {s['text']}\n")

    total = segments[-1]["end"] if segments else 0
    print(f"[transcribe] 全文约 {len(full)} 字，时长约 {fmt_ts(total)}。"
          f" 产物：{out_dir}/{{segments.json, transcript_full.txt, transcript_timed.txt}}", flush=True)

    if args.with_speakers:
        speaker_out = os.path.join(out_dir, "transcript_timed_speaker.txt")
        command = [sys.executable, os.path.join(skill_dir, "diarize.py"),
                   "--segments", seg_path, "--audio", args.input, "--out", speaker_out]
        if args.num_speakers is not None:
            command.extend(["--num-speakers", str(args.num_speakers)])
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
