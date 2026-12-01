#!/usr/bin/env python3
"""Local transcription with faster-whisper (CTranslate2 Whisper). Writes .txt, .srt and .vtt.

    pip install faster-whisper
    python3 scripts/transcribe_faster_whisper.py talk.mp3 --model turbo --language en
    python3 scripts/transcribe_faster_whisper.py talk.mp3 --model large-v3 --device cuda --compute-type float16

On CPU, int8 is the usual compute type. faster-whisper decodes audio with PyAV, so a
system ffmpeg install is not required.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from stt import Segment, split_long_segments, to_srt, to_vtt  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Transcribe with faster-whisper")
    p.add_argument("audio")
    p.add_argument("--model", default="turbo", help="tiny, base, small, medium, large-v3, turbo, distil-large-v3, ...")
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    p.add_argument("--compute-type", default="default", help="int8 (CPU), float16 or int8_float16 (GPU)")
    p.add_argument("--language", default=None, help="skip auto-detection, e.g. en")
    p.add_argument("--beam-size", type=int, default=5)
    p.add_argument("--initial-prompt", default=None, help="names and jargon to bias spelling")
    p.add_argument("--no-vad", action="store_true", help="disable the Silero VAD silence filter")
    p.add_argument("--batched", action="store_true", help="use BatchedInferencePipeline (faster on GPU)")
    p.add_argument("--out-dir", default=".")
    a = p.parse_args(argv)

    try:
        from faster_whisper import BatchedInferencePipeline, WhisperModel
    except ImportError:
        print("Install first: pip install faster-whisper", file=sys.stderr)
        return 2

    model = WhisperModel(a.model, device=a.device, compute_type=a.compute_type)
    kwargs = dict(language=a.language, beam_size=a.beam_size, initial_prompt=a.initial_prompt,
                  vad_filter=not a.no_vad, word_timestamps=True)
    if a.batched:
        segments_iter, info = BatchedInferencePipeline(model=model).transcribe(a.audio, batch_size=16, **kwargs)
    else:
        segments_iter, info = model.transcribe(a.audio, **kwargs)
    print(f"language={info.language} p={info.language_probability:.2f} duration={info.duration:.1f}s", file=sys.stderr)

    segs = []
    for s in segments_iter:  # transcription happens lazily while iterating
        words = [(w.start, w.end, w.word) for w in (s.words or [])]
        segs.append(Segment(s.start, s.end, s.text.strip(), words))
        print(f"[{s.start:7.2f} -> {s.end:7.2f}] {s.text.strip()}", file=sys.stderr)

    base = os.path.join(a.out_dir, os.path.splitext(os.path.basename(a.audio))[0])
    os.makedirs(a.out_dir, exist_ok=True)
    subs = split_long_segments(segs)
    with open(base + ".txt", "w", encoding="utf-8") as f:
        f.write(" ".join(s.text for s in segs).strip() + "\n")
    with open(base + ".srt", "w", encoding="utf-8") as f:
        f.write(to_srt(subs))
    with open(base + ".vtt", "w", encoding="utf-8") as f:
        f.write(to_vtt(subs))
    print(f"wrote {base}.txt, .srt, .vtt", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
