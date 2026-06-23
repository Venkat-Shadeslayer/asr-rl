"""Word-level edit-distance alignment and text normalization.

This module is dependency-free (pure Python) so it can be unit-tested without
torch / transformers installed.
"""

from __future__ import annotations

import re
import string
import unicodedata
from dataclasses import dataclass
from typing import List

__all__ = [
    "normalize_text",
    "AlignmentResult",
    "word_edit_distance",
    "compute_wer",
]


# Characters that we strip out before scoring. We keep apostrophes by default so
# that contractions ("don't") are treated as a single token, matching common
# ASR scoring conventions. Set ``keep_apostrophe=False`` to drop them too.
_PUNCT_NO_APOS = "".join(c for c in string.punctuation if c != "'")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str, keep_apostrophe: bool = True) -> str:
    """Normalize text for WER/CER scoring.

    Steps:
      * Unicode NFKC normalization
      * lowercase
      * remove punctuation (optionally keeping apostrophes)
      * collapse/normalize whitespace
    """
    if text is None:
        text = ""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.lower()
    punct = _PUNCT_NO_APOS if keep_apostrophe else string.punctuation
    # Replace punctuation with a space so "a,b" -> "a b" (not "ab").
    table = {ord(ch): " " for ch in punct}
    text = text.translate(table)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


@dataclass
class AlignmentResult:
    """Result of a word-level alignment between reference and hypothesis."""

    substitutions: int
    deletions: int
    insertions: int
    reference_length: int  # N = number of reference words (tokens)

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def wer(self) -> float:
        if self.reference_length == 0:
            # No reference words: WER is 0 if hypothesis is also empty,
            # otherwise it is the number of insertions (per-insertion penalty).
            return 0.0 if self.insertions == 0 else float(self.insertions)
        return self.errors / self.reference_length


def word_edit_distance(reference: List[str], hypothesis: List[str]) -> AlignmentResult:
    """Levenshtein alignment over token lists, returning S, D, I, N.

    Uses the standard dynamic-programming edit distance with unit costs for
    substitution / deletion / insertion, then backtraces to count each error
    type. Reference is the "ground truth"; deletions are reference words missing
    from the hypothesis, insertions are extra hypothesis words.
    """
    n = len(reference)
    m = len(hypothesis)

    # dp[i][j] = edit distance between reference[:i] and hypothesis[:j]
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i  # delete all i reference words
    for j in range(1, m + 1):
        dp[0][j] = j  # insert all j hypothesis words

    for i in range(1, n + 1):
        ref_w = reference[i - 1]
        for j in range(1, m + 1):
            if ref_w == hypothesis[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                sub = dp[i - 1][j - 1] + 1
                dele = dp[i - 1][j] + 1
                ins = dp[i][j - 1] + 1
                dp[i][j] = min(sub, dele, ins)

    # Backtrace to count S / D / I.
    i, j = n, m
    s = d = ins = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and reference[i - 1] == hypothesis[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            s += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            d += 1
            i -= 1
        else:  # j > 0 and dp[i][j] == dp[i][j - 1] + 1
            ins += 1
            j -= 1

    return AlignmentResult(substitutions=s, deletions=d, insertions=ins, reference_length=n)


def compute_wer(reference: str, hypothesis: str, keep_apostrophe: bool = True) -> AlignmentResult:
    """Normalize, tokenize on whitespace, and align two strings."""
    ref_tokens = normalize_text(reference, keep_apostrophe).split()
    hyp_tokens = normalize_text(hypothesis, keep_apostrophe).split()
    return word_edit_distance(ref_tokens, hyp_tokens)
