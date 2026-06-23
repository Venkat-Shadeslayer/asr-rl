"""Unit tests for text normalization and word-level edit-distance alignment."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from asr_grpo_baseline.alignment import (  # noqa: E402
    normalize_text,
    word_edit_distance,
    compute_wer,
)


def test_normalize_lowercase_punct_whitespace():
    assert normalize_text("Hello,  WORLD!!") == "hello world"
    assert normalize_text("  multiple   spaces ") == "multiple spaces"
    assert normalize_text("It's a test.") == "it's a test"


def test_normalize_drop_apostrophe():
    assert normalize_text("don't", keep_apostrophe=False) == "don t"


def test_perfect_match():
    res = compute_wer("the cat sat", "the cat sat")
    assert (res.substitutions, res.deletions, res.insertions) == (0, 0, 0)
    assert res.reference_length == 3
    assert res.wer == 0.0


def test_single_substitution():
    res = compute_wer("the cat sat", "the dog sat")
    assert res.substitutions == 1
    assert res.deletions == 0
    assert res.insertions == 0
    assert res.reference_length == 3
    assert abs(res.wer - 1 / 3) < 1e-9


def test_deletion():
    res = compute_wer("the cat sat", "the sat")
    assert res.deletions == 1
    assert res.substitutions == 0
    assert res.insertions == 0
    assert abs(res.wer - 1 / 3) < 1e-9


def test_insertion():
    res = compute_wer("the cat sat", "the big cat sat")
    assert res.insertions == 1
    assert res.substitutions == 0
    assert res.deletions == 0
    assert abs(res.wer - 1 / 3) < 1e-9


def test_mixed_errors():
    # ref: a b c d   hyp: a x c d e
    # b->x substitution, e insertion
    res = word_edit_distance("a b c d".split(), "a x c d e".split())
    assert res.substitutions == 1
    assert res.insertions == 1
    assert res.deletions == 0
    assert res.reference_length == 4
    assert abs(res.wer - 2 / 4) < 1e-9


def test_empty_reference_nonempty_hyp():
    res = compute_wer("", "hello world")
    assert res.reference_length == 0
    assert res.insertions == 2
    # WER with empty reference: per-insertion penalty.
    assert res.wer == 2.0


def test_empty_both():
    res = compute_wer("", "")
    assert res.errors == 0
    assert res.wer == 0.0


def test_punctuation_ignored_in_scoring():
    res = compute_wer("Hello, world.", "hello world")
    assert res.errors == 0
    assert res.wer == 0.0
