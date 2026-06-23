# asr_grpo_baseline

**Part 1** of an ASR RL project: baseline **GRPO-style RL fine-tuning** for
speech-to-text using a **sequence-level WER reward**, plus evaluation of both the
**untrained base model** and the **GRPO-trained LoRA model**.

- Model: `ibm-granite/granite-speech-3.3-2b` (LoRA/PEFT only, base frozen).
- Reward: `R = -WER = -(S + D + I) / N` from word-level edit-distance alignment.
- Rollout backend: `transformers_colocated` (local `model.generate`; no vLLM yet).
- Custom `SpeechGRPOTrainer` (no stock TRL `GRPOTrainer`).

> Scope note: this part implements **only** the baseline GRPO-WER objective and
> evaluation. Dense token rewards, return-to-go, and hybrid rewards are **not**
> included here.

## GRPO objective

For each audio sample we draw `K` transcripts, score each with WER, and compute
group-relative advantages:

```
A_i = (R_i - mean(R_group)) / (std(R_group) + eps)
```

`A_i` is broadcast to every generated token of transcript `i`, and we optimize
the clipped surrogate:

```
L = - sum_t min( ratio_t * A_i, clip(ratio_t, 1-eps, 1+eps) * A_i )
ratio_t = pi_theta(y_t | audio, y_<t) / pi_old(y_t | audio, y_<t)
```

`pi_old` is the policy at rollout time (logprobs captured under `no_grad`).

## Layout

```
configs/baseline_grpo_wer.yaml      # all tunables
scripts/                            # train / eval / pipeline / smoke entrypoints
src/asr_grpo_baseline/              # library code
  alignment.py  rewards.py  data.py  modeling.py  prompting.py
  rollout.py    trainer.py  eval.py  wandb_utils.py  config.py  utils.py
tests/                              # alignment + reward unit tests
```

## Install

```bash
# Python 3.10+ environment (conda/venv/uv – your choice)
python -m venv .venv && source .venv/bin/activate    # example
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .                                      # exposes the package on sys.path
```

> `transformers>=4.52` is required for granite-speech support. If model loading
> raises an "incompatible API" error, upgrade `transformers`/`torchaudio`.

## Authentication

```bash
# Hugging Face (needed to download the model / datasets and to push adapters)
huggingface-cli login            # or: export HF_TOKEN=hf_xxx

# Weights & Biases (training logs)
wandb login                      # or: export WANDB_API_KEY=...
# To run without W&B: set report_to_wandb: false (or export WANDB_MODE=offline)
```

No tokens or user paths are hard-coded — everything is read from the standard
HF/W&B environment or CLI flags.

## Commands

**Smoke test** (tiny end-to-end: unit tests + 4 samples + 1 step + K=2):

```bash
bash scripts/smoke_test.sh
```

**Evaluate the base model** (before training):

```bash
python scripts/eval_model.py \
  --config configs/baseline_grpo_wer.yaml \
  --model_id ibm-granite/granite-speech-3.3-2b \
  --output_json outputs/metrics_base.json
```

**Train the GRPO LoRA**:

```bash
python scripts/train_grpo.py \
  --config configs/baseline_grpo_wer.yaml \
  --run_name grpo_wer_v1 \
  --max_steps 200 \
  --output_dir outputs/grpo_wer_v1
# optional: --push_to_hub --hf_username <you> --hub_repo_id <you>/asr-grpo-wer
```

**Evaluate the trained LoRA model** (after training):

```bash
python scripts/eval_model.py \
  --config configs/baseline_grpo_wer.yaml \
  --adapter_path_or_repo outputs/grpo_wer_v1/final_adapter \
  --output_json outputs/metrics_trained.json
```

**Full pipeline** (eval base → train → eval trained, with timestamped logs under
`logs/`):

```bash
bash scripts/eval_base_and_trained.sh
# Overridable env vars: CONFIG, MODEL_ID, RUN_NAME, OUTPUT_DIR,
#   MAX_STEPS, MAX_TRAIN_SAMPLES, MAX_EVAL_SAMPLES
```

Logs are written to:
`logs/eval_base_<timestamp>.log`, `logs/train_grpo_<timestamp>.log`,
`logs/eval_trained_<timestamp>.log`.

## Datasets

- **Train:** LibriSpeech `train-clean-100` — `openslr/librispeech_asr`, config
  `clean`, split `train.100`.
- **Eval:** LibriSpeech `test-clean` (`clean`/`test`), `test-other`
  (`other`/`test`), and FLEURS English `google/fleurs` config `en_us` split
  `test`.

Audio is cast to 16 kHz at load time. Use `max_train_samples` / `max_eval_samples`
(config or CLI) to subsample.

## Metrics

Evaluation prints a table with: **WER, CER, substitution_rate, deletion_rate,
insertion_rate, exact_match, num_samples, mean_predicted_length** for each eval
dataset, and writes the same to `--output_json`.

## Tests

```bash
python -m pytest tests/ -q
```

Covers text normalization, S/D/I/N edit-distance alignment, and the WER reward /
group-advantage math.

## CUDA / MIG troubleshooting

If `nvidia-smi` shows GPUs but `torch.cuda.is_available()` is `False` and CUDA
init fails with `cuInit(0) = 100` (`CUDA_ERROR_NO_DEVICE`), the GPUs likely have
**MIG enabled without any MIG instances created**. In that state PyTorch sees no
usable device. Ask your cluster admin to either:

- create MIG instances (e.g. a full `7g.80gb` profile per A100/H100 80 GB GPU), or
- disable MIG: `sudo nvidia-smi -mig 0` (followed by a GPU reset / node reboot).

Verify afterward with:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
nvidia-smi -L
```
