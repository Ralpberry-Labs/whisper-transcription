#!/usr/bin/env python3
"""Compare one or more transcripts against a reference and print WER/CER.

    python3 scripts/wer_report.py reference.txt whisper_turbo.txt deepgram.txt parakeet.txt
    python3 scripts/wer_report.py reference.txt hyp.txt --show-errors
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from stt import cer, wer  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="WER/CER report")
    p.add_argument("reference")
    p.add_argument("hypotheses", nargs="+")
    p.add_argument("--show-errors", action="store_true", help="list substitutions/deletions/insertions")
    a = p.parse_args(argv)
    ref = open(a.reference, encoding="utf-8").read()
    print(f"{'file':40} {'WER':>7} {'CER':>7} {'sub':>5} {'del':>5} {'ins':>5} {'ref words':>9}")
    for h in a.hypotheses:
        hyp = open(h, encoding="utf-8").read()
        w, c = wer(ref, hyp), cer(ref, hyp)
        print(f"{os.path.basename(h):40} {w.wer:7.2%} {c.wer:7.2%} {w.substitutions:5d} "
              f"{w.deletions:5d} {w.insertions:5d} {w.ref_len:9d}")
        if a.show_errors:
            for op, r, hy in w.ops:
                if op != "ok":
                    print(f"    {op:3}  ref={r!r:20} hyp={hy!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
