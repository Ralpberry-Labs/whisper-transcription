"""Turn transcript segments into SRT or WebVTT subtitles."""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple


@dataclass
class Segment:
    start: float  # seconds
    end: float
    text: str
    words: List[Tuple[float, float, str]] = field(default_factory=list)  # optional word timings
    speaker: Optional[str] = None


def format_timestamp(seconds: float, sep: str = ",") -> str:
    """SRT uses HH:MM:SS,mmm; WebVTT uses HH:MM:SS.mmm."""
    if seconds < 0:
        raise ValueError("timestamp must be >= 0")
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def wrap_text(text: str, width: int = 42, max_lines: int = 2) -> str:
    """Wrap to at most `max_lines` lines of about `width` characters (a common subtitle guideline).
    If the text is longer, lines are allowed to grow rather than dropping words."""
    text = " ".join(text.split())
    lines = textwrap.wrap(text, width=width)
    if len(lines) <= max_lines:
        return "\n".join(lines)
    # rebalance into max_lines lines
    words = text.split()
    per = -(-len(words) // max_lines)
    return "\n".join(" ".join(words[i:i + per]) for i in range(0, len(words), per))


def split_long_segments(
    segments: Sequence[Segment], max_chars: int = 84, max_duration: float = 7.0
) -> List[Segment]:
    """Split segments that are too long to read comfortably.

    Uses word timings when present; otherwise splits text evenly and interpolates time
    proportionally to character count.
    """
    out: List[Segment] = []
    for seg in segments:
        text = " ".join(seg.text.split())
        if len(text) <= max_chars and (seg.end - seg.start) <= max_duration:
            out.append(Segment(seg.start, seg.end, text, seg.words, seg.speaker))
            continue
        if seg.words:
            cur: List[Tuple[float, float, str]] = []
            for w in seg.words:
                candidate = " ".join(x[2].strip() for x in cur + [w])
                too_long = len(candidate) > max_chars or (cur and w[1] - cur[0][0] > max_duration)
                if cur and too_long:
                    out.append(Segment(cur[0][0], cur[-1][1], " ".join(x[2].strip() for x in cur), cur, seg.speaker))
                    cur = []
                cur.append(w)
            if cur:
                out.append(Segment(cur[0][0], cur[-1][1], " ".join(x[2].strip() for x in cur), cur, seg.speaker))
            continue
        words = text.split()
        pieces: List[str] = []
        buf: List[str] = []
        for w in words:
            if buf and len(" ".join(buf + [w])) > max_chars:
                pieces.append(" ".join(buf))
                buf = []
            buf.append(w)
        if buf:
            pieces.append(" ".join(buf))
        n_by_time = int(-(-(seg.end - seg.start) // max_duration))
        if len(pieces) < n_by_time:  # short text but long duration: split by time too
            per = -(-len(words) // n_by_time)
            pieces = [" ".join(words[i:i + per]) for i in range(0, len(words), per)]
        total = sum(len(p) for p in pieces) or 1
        t = seg.start
        for p in pieces:
            dur = (seg.end - seg.start) * len(p) / total
            out.append(Segment(round(t, 3), round(t + dur, 3), p, speaker=seg.speaker))
            t += dur
        out[-1].end = seg.end
    return out


def _label(seg: Segment) -> str:
    return f"[{seg.speaker}] " if seg.speaker else ""


def to_srt(segments: Sequence[Segment], width: int = 42) -> str:
    blocks = []
    for i, seg in enumerate(segments, start=1):
        blocks.append(
            f"{i}\n{format_timestamp(seg.start)} --> {format_timestamp(seg.end)}\n"
            f"{wrap_text(_label(seg) + seg.text, width)}\n"
        )
    return "\n".join(blocks)


def to_vtt(segments: Sequence[Segment], width: int = 42) -> str:
    blocks = ["WEBVTT\n"]
    for seg in segments:
        blocks.append(
            f"{format_timestamp(seg.start, '.')} --> {format_timestamp(seg.end, '.')}\n"
            f"{wrap_text(_label(seg) + seg.text, width)}\n"
        )
    return "\n".join(blocks)
