#!/usr/bin/env python
"""Evaluate a base or LoRA-adapted granite-speech model on the ASR eval sets.

Examples:
    # base model
    python scripts/eval_model.py --config configs/baseline_grpo_wer.yaml \
        --model_id ibm-granite/granite-speech-3.3-2b --output_json base.json

    # trained LoRA adapter
    python scripts/eval_model.py --config configs/baseline_grpo_wer.yaml \
        --adapter_path_or_repo outputs/run1/final_adapter --output_json trained.json
"""

from __future__ import annotations

import argparse
import json

from asr_grpo_baseline.config import load_config
from asr_grpo_baseline.modeling import load_for_eval
from asr_grpo_baseline.eval import evaluate_all, print_report, results_to_dict
from asr_grpo_baseline.utils import set_seed, get_logger

logger = get_logger("eval_model")


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate base or trained ASR model.")
    p.add_argument("--config", required=True)
    p.add_argument("--model_id", default=None, help="Base model id (defaults to config).")
    p.add_argument("--adapter_path_or_repo", default=None,
                   help="Optional LoRA adapter path or HF repo id.")
    p.add_argument("--max_eval_samples", type=int, default=None)
    p.add_argument("--output_json", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.max_eval_samples is not None:
        cfg.max_eval_samples = args.max_eval_samples

    set_seed(cfg.seed)

    bundle = load_for_eval(cfg, model_id=args.model_id,
                           adapter_path_or_repo=args.adapter_path_or_repo)

    tag = "trained LoRA" if args.adapter_path_or_repo else "base"
    logger.info("Evaluating %s model ...", tag)
    results = evaluate_all(bundle, cfg, max_samples=cfg.max_eval_samples)
    title = f"{tag} model ({args.model_id or cfg.model_id})"
    print_report(results, title=title)

    if args.output_json:
        payload = {
            "model_id": args.model_id or cfg.model_id,
            "adapter": args.adapter_path_or_repo,
            "max_eval_samples": cfg.max_eval_samples,
            "results": results_to_dict(results),
        }
        with open(args.output_json, "w") as f:
            json.dump(payload, f, indent=2)
        logger.info("Wrote metrics to %s", args.output_json)


if __name__ == "__main__":
    main()
