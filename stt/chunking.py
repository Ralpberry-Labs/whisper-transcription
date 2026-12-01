"""Plan overlapping chunks for long recordings and stitch the transcripts back together.

Cloud APIs cap upload size (for example 25 MB) and some engines degrade on very long
inputs. Split into overlapping windows, transcribe each, then remove the duplicated
words in the overlaps.
"""

from __future__ import annotations

import shlex
from typing import List, Sequence, Tuple


def plan_chunks(duration: float, chunk_len: float = 600.0, overlap: float = 5.0) -> List[Tuple[float, float]]:
    """Return (start, end) windows covering [0, duration] with `overlap` seconds shared."""
    if duration <= 0:
        return []
    if chunk_len <= overlap:
        raise ValueError("chunk_len must be larger than overlap")
    out = []
    start = 0.0
    while True:
        end = min(start + chunk_len, duration)
        out.append((round(start, 3), round(end, 3)))
        if end >= duration:
            return out
        start = end - overlap


def ffmpeg_chunk_commands(src: str, chunks: Sequence[Tuple[float, float]], prefix: str = "chunk",
                          bitrate: str = "64k") -> List[str]:
    """ffmpeg commands that cut mono 16 kHz MP3 chunks (small files, fine for speech)."""
    cmds = []
    for i, (s, e) in enumerate(chunks):
        out = f"{prefix}_{i:03d}.mp3"
        cmds.append(
            f"ffmpeg -hide_banner -loglevel error -y -ss {s:.3f} -to {e:.3f} -i {shlex.quote(src)} "
            f"-ac 1 -ar 16000 -c:a libmp3lame -b:a {bitrate} {shlex.quote(out)}"
        )
    return cmds


def _norm(w: str) -> str:
    return "".join(ch for ch in w.lower() if ch.isalnum())


def stitch_texts(texts: Sequence[str], max_overlap_words: int = 30) -> str:
    """Join chunk transcripts, dropping the longest run of words at the start of each chunk
    that repeats the end of the previous text (compared case- and punctuation-insensitively)."""
    result: List[str] = []
    for t in texts:
        words = t.split()
        if not result:
            result.extend(words)
            continue
        best = 0
        limit = min(max_overlap_words, len(words), len(result))
        for k in range(limit, 0, -1):
            if [_norm(w) for w in result[-k:]] == [_norm(w) for w in words[:k]]:
                best = k
                break
        result.extend(words[best:])
    return " ".join(result)
