"""Unit tests for the WER reward and group-relative advantages."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from asr_grpo_baseline.rewards import wer_reward, group_advantages  # noqa: E402


def test_perfect_reward_is_zero():
    r = wer_reward("the cat sat", "the cat sat")
    assert r.wer == 0.0
    assert r.reward == 0.0
    assert r.substitutions == r.deletions == r.insertions == 0
    assert r.reference_length == 3


def test_reward_is_negative_wer():
    r = wer_reward("the cat sat", "the dog sat")
    assert abs(r.wer - 1 / 3) < 1e-9
    assert abs(r.reward + 1 / 3) < 1e-9
    assert r.substitutions == 1


def test_worse_hyp_has_lower_reward():
    good = wer_reward("the cat sat on the mat", "the cat sat on the mat")
    bad = wer_reward("the cat sat on the mat", "a dog ran")
    assert good.reward > bad.reward


def test_reward_fields_present():
    r = wer_reward("hello world", "hello there")
    for field in ("reward", "wer", "substitutions", "deletions",
                  "insertions", "reference_length"):
        assert hasattr(r, field)


def test_group_advantages_zero_mean_unit_scale():
    rewards = [-0.1, -0.2, -0.3, -0.4]
    advs = group_advantages(rewards)
    assert abs(sum(advs)) < 1e-6  # mean-centered
    # Higher reward -> higher advantage.
    assert advs[0] > advs[-1]


def test_group_advantages_identical_rewards():
    advs = group_advantages([-0.5, -0.5, -0.5])
    # std ~ 0 -> advantages ~ 0 (no division blow-up thanks to eps).
    for a in advs:
        assert abs(a) < 1e-3


def test_group_advantages_empty():
    assert group_advantages([]) == []
