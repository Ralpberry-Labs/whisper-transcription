"""Small, dependency-free helpers for speech-to-text work: accuracy metrics,
subtitle formatting and long-audio chunk planning."""

from .wer import normalize, align, wer, cer, WERResult
from .subtitles import Segment, format_timestamp, to_srt, to_vtt, wrap_text, split_long_segments
from .chunking import plan_chunks, ffmpeg_chunk_commands, stitch_texts

__all__ = [
    "normalize", "align", "wer", "cer", "WERResult",
    "Segment", "format_timestamp", "to_srt", "to_vtt", "wrap_text", "split_long_segments",
    "plan_chunks", "ffmpeg_chunk_commands", "stitch_texts",
]
