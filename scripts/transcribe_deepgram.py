#!/usr/bin/env python3
"""Transcribe a local file with Deepgram's pre-recorded API (standard library only).

    export DEEPGRAM_API_KEY=...
    python3 scripts/transcribe_deepgram.py call.wav --model nova-3 --diarize

Prints the transcript, or speaker-labelled utterances with --diarize.
Check Deepgram's docs for current model names and parameters.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
import urllib.parse
import urllib.request


def transcribe(path: str, api_key: str, model: str = "nova-3", language: str = "",
               diarize: bool = False, base_url: str = "https://api.deepgram.com", timeout: float = 600) -> dict:
    params = {"model": model, "smart_format": "true", "punctuate": "true"}
    if language:
        params["language"] = language
    if diarize:
        params.update(diarize="true", utterances="true")
    url = f"{base_url.rstrip('/')}/v1/listen?{urllib.parse.urlencode(params)}"
    with open(path, "rb") as f:
        data = f.read()
    req = urllib.request.Request(url, data=data, method="POST", headers={
        "Authorization": f"Token {api_key}",
        "Content-Type": mimetypes.guess_type(path)[0] or "application/octet-stream",
    })
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def to_text(res: dict, diarize: bool = False) -> str:
    if diarize and res.get("results", {}).get("utterances"):
        return "\n".join(
            f"[{u['start']:.1f}s] Speaker {u.get('speaker', '?')}: {u['transcript']}"
            for u in res["results"]["utterances"]
        )
    return res["results"]["channels"][0]["alternatives"][0]["transcript"]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Deepgram pre-recorded transcription")
    p.add_argument("audio")
    p.add_argument("--model", default="nova-3")
    p.add_argument("--language", default="")
    p.add_argument("--diarize", action="store_true")
    p.add_argument("--base-url", default="https://api.deepgram.com")
    a = p.parse_args(argv)
    key = os.environ.get("DEEPGRAM_API_KEY")
    if not key:
        print("Set DEEPGRAM_API_KEY", file=sys.stderr)
        return 2
    print(to_text(transcribe(a.audio, key, a.model, a.language, a.diarize, a.base_url), a.diarize))
    return 0


if __name__ == "__main__":
    sys.exit(main())
