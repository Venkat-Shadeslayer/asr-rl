#!/usr/bin/env bash
# Tiny end-to-end smoke test: a few samples, 1 training step, K=2 generations.
# Verifies the full pipeline wiring (data -> rollout -> reward -> GRPO -> eval)
# without needing a long run. Still requires GPU + model download.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

CONFIG="${CONFIG:-configs/baseline_grpo_wer.yaml}"
MODEL_ID="${MODEL_ID:-ibm-granite/granite-speech-3.3-2b}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/smoke_test}"

mkdir -p logs "${OUTPUT_DIR}"

echo "==> [smoke 0/3] Unit tests (alignment + rewards, no GPU needed)"
python -m pytest -q tests/ || { echo "Unit tests failed"; exit 1; }

echo "==> [smoke 1/3] Eval BASE model (4 samples)"
python scripts/eval_model.py --config "${CONFIG}" --model_id "${MODEL_ID}" \
    --max_eval_samples 4 --output_json "${OUTPUT_DIR}/metrics_base.json"

echo "==> [smoke 2/3] Train GRPO LoRA (max_steps=1, K=2, 4 train samples)"
python scripts/train_grpo.py --config "${CONFIG}" --run_name smoke_test \
    --max_steps 1 --max_train_samples 4 --num_generations 2 \
    --output_dir "${OUTPUT_DIR}"

echo "==> [smoke 3/3] Eval TRAINED LoRA model (4 samples)"
python scripts/eval_model.py --config "${CONFIG}" --model_id "${MODEL_ID}" \
    --adapter_path_or_repo "${OUTPUT_DIR}/final_adapter" \
    --max_eval_samples 4 --output_json "${OUTPUT_DIR}/metrics_trained.json"

echo "==> Smoke test complete."
