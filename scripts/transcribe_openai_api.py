#!/usr/bin/env python3
"""Transcribe a file with the OpenAI audio transcription API (standard library only).

    export OPENAI_API_KEY=...
    python3 scripts/transcribe_openai_api.py meeting.m4a --model gpt-transcribe --language en

Files over the upload limit (25 MB at the time of writing) must be compressed or split;
see `stt.chunking` and the README. Model names change: check the provider docs and pass
--model accordingly. --base-url lets you target any OpenAI-compatible endpoint
(for example a self-hosted server or another provider that offers this API shape).
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
import urllib.error
import urllib.request
import uuid
from typing import Dict, Optional


def build_multipart(fields: Dict[str, str], file_field: str, path: str):
    boundary = uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
        )
    name = os.path.basename(path)
    ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
    with open(path, "rb") as f:
        data = f.read()
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; filename="{name}"\r\n'
        f"Content-Type: {ctype}\r\n\r\n".encode() + data + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def transcribe(path: str, model: str, api_key: str, base_url: str = "https://api.openai.com/v1",
               language: Optional[str] = None, prompt: Optional[str] = None,
               response_format: str = "json", timeout: float = 600) -> dict:
    fields = {"model": model, "response_format": response_format}
    if language:
        fields["language"] = language
    if prompt:
        fields["prompt"] = prompt
    body, ctype = build_multipart(fields, "file", path)
    req = urllib.request.Request(
        base_url.rstrip("/") + "/audio/transcriptions",
        data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": ctype},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        raise SystemExit(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:500]}")
    if response_format in ("json", "verbose_json", "diarized_json"):
        return json.loads(raw)
    return {"text": raw}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("audio")
    p.add_argument("--model", default=os.environ.get("STT_MODEL", "gpt-transcribe"))
    p.add_argument("--language", help="ISO-639-1 code, e.g. en; improves accuracy and speed")
    p.add_argument("--prompt", help="vocabulary or context hint (names, jargon)")
    p.add_argument("--response-format", default="json")
    p.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    p.add_argument("--json", action="store_true", help="print the full JSON response")
    a = p.parse_args(argv)
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        print("Set OPENAI_API_KEY", file=sys.stderr)
        return 2
    if os.path.getsize(a.audio) > 25 * 1024 * 1024:
        print("warning: file is larger than 25 MB; the API may reject it. Split or compress first.", file=sys.stderr)
    res = transcribe(a.audio, a.model, key, a.base_url, a.language, a.prompt, a.response_format)
    print(json.dumps(res, indent=2, ensure_ascii=False) if a.json else res.get("text", ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
