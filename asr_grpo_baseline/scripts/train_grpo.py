#!/usr/bin/env python
"""Train a baseline GRPO-WER LoRA on granite-speech.

Example:
    python scripts/train_grpo.py --config configs/baseline_grpo_wer.yaml \
        --run_name grpo_wer_v1 --max_steps 200 --output_dir outputs/run1
"""

from __future__ import annotations

import argparse

from asr_grpo_baseline.config import load_config
from asr_grpo_baseline.modeling import build_trainable_model
from asr_grpo_baseline.trainer import SpeechGRPOTrainer
from asr_grpo_baseline.utils import set_seed, get_logger
from asr_grpo_baseline import wandb_utils

logger = get_logger("train_grpo")


def parse_args():
    p = argparse.ArgumentParser(description="Baseline GRPO-WER training for ASR.")
    p.add_argument("--config", required=True)
    p.add_argument("--run_name", default=None)
    p.add_argument("--hf_username", default=None)
    p.add_argument("--hub_repo_id", default=None)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--max_train_samples", type=int, default=None)
    p.add_argument("--output_dir", default=None)
    p.add_argument("--push_to_hub", action="store_true")
    # Convenience overrides (used by smoke_test.sh).
    p.add_argument("--num_generations", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)

    # CLI overrides.
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    if args.max_train_samples is not None:
        cfg.max_train_samples = args.max_train_samples
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.hf_username is not None:
        cfg.hf_username = args.hf_username
    if args.hub_repo_id is not None:
        cfg.hub_repo_id = args.hub_repo_id
    if args.push_to_hub:
        cfg.push_to_hub = True
    if args.num_generations is not None:
        cfg.num_generations = args.num_generations

    set_seed(cfg.seed)
    wandb_utils.init(cfg, run_name=args.run_name)

    logger.info("Building model + LoRA ...")
    bundle = build_trainable_model(cfg)

    trainer = SpeechGRPOTrainer(bundle, cfg)
    logger.info("Starting GRPO training for %d steps ...", cfg.max_steps)
    try:
        trainer.train()
    finally:
        wandb_utils.finish()

    logger.info("Done. Final adapter under: %s/final_adapter", cfg.output_dir)


if __name__ == "__main__":
    main()
