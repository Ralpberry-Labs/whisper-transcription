"""Word error rate (WER) and character error rate (CER).

WER = (S + D + I) / N, where S, D, I are substitutions, deletions and insertions in
the minimum edit alignment and N is the number of reference words. It can exceed 1.0
when the hypothesis has many insertions.

Always normalize both texts the same way before scoring; otherwise casing and
punctuation differences dominate the number.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

_PUNCT = re.compile(r"[^\w\s']", re.UNICODE)
_SPACES = re.compile(r"\s+")

# Light, opinionated expansions so "don't" and "do not" are not both errors.
# Extend for your domain, and apply the same table to references and hypotheses.
DEFAULT_REPLACEMENTS = {
    "ok": "okay",
    "%": " percent",
    "&": " and ",
}


def normalize(text: str, replacements=DEFAULT_REPLACEMENTS, keep_apostrophes: bool = True) -> str:
    """Lowercase, Unicode-normalize, strip punctuation and collapse whitespace."""
    t = unicodedata.normalize("NFKC", text).lower()
    t = t.replace("’", "'")
    for k in ("%", "&"):
        if k in replacements:
            t = t.replace(k, replacements[k])
    t = _PUNCT.sub(" ", t)
    if not keep_apostrophes:
        t = t.replace("'", "")
    else:
        t = re.sub(r"(?<!\w)'|'(?!\w)", " ", t)  # drop quote marks, keep don't / it's
    words = [replacements.get(w, w) for w in t.split()]
    return _SPACES.sub(" ", " ".join(words)).strip()


@dataclass
class WERResult:
    wer: float
    substitutions: int
    deletions: int
    insertions: int
    hits: int
    ref_len: int
    ops: List[Tuple[str, str, str]] = field(default_factory=list)  # (op, ref, hyp)


def align(ref: Sequence[str], hyp: Sequence[str]) -> List[Tuple[str, str, str]]:
    """Levenshtein alignment. Returns ops: ('ok'|'sub'|'del'|'ins', ref_token, hyp_token)."""
    n, m = len(ref), len(hyp)
    # dp[i][j] = edit distance between ref[:i] and hyp[:j]
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    ops: List[Tuple[str, str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            ops.append(("ok" if ref[i - 1] == hyp[j - 1] else "sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", ref[i - 1], ""))
            i -= 1
        else:
            ops.append(("ins", "", hyp[j - 1]))
            j -= 1
    ops.reverse()
    return ops


def _score(ref_tokens: Sequence[str], hyp_tokens: Sequence[str]) -> WERResult:
    ops = align(ref_tokens, hyp_tokens)
    s = sum(1 for o in ops if o[0] == "sub")
    d = sum(1 for o in ops if o[0] == "del")
    ins = sum(1 for o in ops if o[0] == "ins")
    h = sum(1 for o in ops if o[0] == "ok")
    n = len(ref_tokens)
    rate = (s + d + ins) / n if n else (0.0 if not hyp_tokens else float(len(hyp_tokens)))
    return WERResult(rate, s, d, ins, h, n, ops)


def wer(reference: str, hypothesis: str, normalize_text: bool = True) -> WERResult:
    if normalize_text:
        reference, hypothesis = normalize(reference), normalize(hypothesis)
    return _score(reference.split(), hypothesis.split())


def cer(reference: str, hypothesis: str, normalize_text: bool = True) -> WERResult:
    """Character error rate; useful for languages written without spaces (Chinese, Japanese, Thai)."""
    if normalize_text:
        reference, hypothesis = normalize(reference), normalize(hypothesis)
    return _score(list(reference.replace(" ", "")), list(hypothesis.replace(" ", "")))
