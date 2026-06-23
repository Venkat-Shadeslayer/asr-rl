#!/usr/bin/env bash
# Full pipeline: eval base model -> train GRPO LoRA -> eval trained LoRA.
# All values are overridable via environment variables.
set -euo pipefail

# Resolve project root (parent of this script's dir) and run from there.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

CONFIG="${CONFIG:-configs/baseline_grpo_wer.yaml}"
MODEL_ID="${MODEL_ID:-ibm-granite/granite-speech-3.3-2b}"
RUN_NAME="${RUN_NAME:-grpo_wer_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/${RUN_NAME}}"
MAX_STEPS="${MAX_STEPS:-200}"
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-}"
MAX_EVAL_SAMPLES="${MAX_EVAL_SAMPLES:-}"

mkdir -p logs "${OUTPUT_DIR}"
TS="$(date +%Y%m%d_%H%M%S)"
EVAL_BASE_LOG="logs/eval_base_${TS}.log"
TRAIN_LOG="logs/train_grpo_${TS}.log"
EVAL_TRAINED_LOG="logs/eval_trained_${TS}.log"

EVAL_ARGS=(--config "${CONFIG}")
[ -n "${MAX_EVAL_SAMPLES}" ] && EVAL_ARGS+=(--max_eval_samples "${MAX_EVAL_SAMPLES}")

TRAIN_ARGS=(--config "${CONFIG}" --run_name "${RUN_NAME}" \
            --max_steps "${MAX_STEPS}" --output_dir "${OUTPUT_DIR}")
[ -n "${MAX_TRAIN_SAMPLES}" ] && TRAIN_ARGS+=(--max_train_samples "${MAX_TRAIN_SAMPLES}")

echo "==> [1/3] Evaluating BASE model -> ${EVAL_BASE_LOG}"
python scripts/eval_model.py "${EVAL_ARGS[@]}" \
    --model_id "${MODEL_ID}" \
    --output_json "${OUTPUT_DIR}/metrics_base.json" 2>&1 | tee "${EVAL_BASE_LOG}"

echo "==> [2/3] Training GRPO LoRA -> ${TRAIN_LOG}"
python scripts/train_grpo.py "${TRAIN_ARGS[@]}" 2>&1 | tee "${TRAIN_LOG}"

echo "==> [3/3] Evaluating TRAINED LoRA model -> ${EVAL_TRAINED_LOG}"
python scripts/eval_model.py "${EVAL_ARGS[@]}" \
    --model_id "${MODEL_ID}" \
    --adapter_path_or_repo "${OUTPUT_DIR}/final_adapter" \
    --output_json "${OUTPUT_DIR}/metrics_trained.json" 2>&1 | tee "${EVAL_TRAINED_LOG}"

echo "==> Done. Base metrics: ${OUTPUT_DIR}/metrics_base.json"
echo "==> Trained metrics:    ${OUTPUT_DIR}/metrics_trained.json"
