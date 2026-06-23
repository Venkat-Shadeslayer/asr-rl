"""Sequence-level WER reward for GRPO.

The reward for a transcript is simply the negative WER::

    R = -WER = -(S + D + I) / N

where S/D/I/N come from a word-level edit-distance alignment (see
``alignment.py``). Dependency-free so it can be unit-tested standalone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .alignment import compute_wer

__all__ = ["RewardResult", "wer_reward", "group_advantages"]


@dataclass
class RewardResult:
    reward: float          # -WER
    wer: float
    substitutions: int
    deletions: int
    insertions: int
    reference_length: int


def wer_reward(reference: str, hypothesis: str, keep_apostrophe: bool = True) -> RewardResult:
    """Compute the sequence-level WER reward for a single (ref, hyp) pair."""
    res = compute_wer(reference, hypothesis, keep_apostrophe=keep_apostrophe)
    wer = res.wer
    return RewardResult(
        reward=-wer,
        wer=wer,
        substitutions=res.substitutions,
        deletions=res.deletions,
        insertions=res.insertions,
        reference_length=res.reference_length,
    )


def group_advantages(rewards: List[float], eps: float = 1e-6) -> List[float]:
    """Group-relative advantage: A_i = (R_i - mean) / (std + eps).

    This is the GRPO normalization applied within the group of K samples drawn
    for one prompt. With a single sample the advantage is 0.
    """
    k = len(rewards)
    if k == 0:
        return []
    mean = sum(rewards) / k
    var = sum((r - mean) ** 2 for r in rewards) / k
    std = var ** 0.5
    return [(r - mean) / (std + eps) for r in rewards]
