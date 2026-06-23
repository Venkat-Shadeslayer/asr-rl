"""Typed configuration objects loaded from YAML.

All tunable values live here so nothing is hard-coded in the scripts. CLI flags
in ``train_grpo.py`` / ``eval_model.py`` override the loaded YAML.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import List, Optional, Any, Dict

import yaml

__all__ = ["DatasetSpec", "Config", "load_config"]


@dataclass
class DatasetSpec:
    """One dataset to load. ``name`` is a short label used in reports."""

    name: str
    hf_path: str
    config: Optional[str] = None
    split: str = "test"
    audio_column: str = "audio"
    text_column: str = "text"
    trust_remote_code: bool = False


@dataclass
class Config:
    # --- model ---
    model_id: str = "ibm-granite/granite-speech-3.3-2b"
    target_sampling_rate: int = 16000
    bf16: bool = True
    attn_implementation: Optional[str] = None  # e.g. "sdpa" / "flash_attention_2"
    gradient_checkpointing: bool = False

    # --- LoRA ---
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )

    # --- prompt ---
    instruction: str = "Transcribe the following audio into English text."
    system_prompt: str = "You are Granite, developed by IBM. You are a helpful AI assistant."

    # --- generation / rollout ---
    num_generations: int = 4
    temperature: float = 1.0
    top_p: float = 0.95
    max_new_tokens: int = 128

    # --- training ---
    learning_rate: float = 1e-5
    batch_size: int = 1                 # audio samples per optimization group
    gradient_accumulation_steps: int = 8
    max_steps: int = 200
    clip_epsilon: float = 0.2
    ppo_epochs: int = 1                 # inner optimization passes per rollout
    advantage_eps: float = 1e-6
    max_grad_norm: float = 1.0
    kl_beta: float = 0.0                # optional KL-to-old penalty; 0 = disabled
    warmup_steps: int = 0
    seed: int = 42
    log_every: int = 1
    save_every: int = 0                 # 0 = only save final adapter
    keep_apostrophe: bool = True

    # --- data ---
    train_dataset: DatasetSpec = field(
        default_factory=lambda: DatasetSpec(
            name="librispeech_train_clean_100",
            hf_path="openslr/librispeech_asr",
            config="clean",
            split="train.100",
            audio_column="audio",
            text_column="text",
            trust_remote_code=True,
        )
    )
    eval_datasets: List[DatasetSpec] = field(
        default_factory=lambda: [
            DatasetSpec("librispeech_test_clean", "openslr/librispeech_asr", "clean",
                        "test", "audio", "text", True),
            DatasetSpec("librispeech_test_other", "openslr/librispeech_asr", "other",
                        "test", "audio", "text", True),
            DatasetSpec("fleurs_en_us_test", "google/fleurs", "en_us",
                        "test", "audio", "transcription", True),
        ]
    )
    max_train_samples: Optional[int] = None
    max_eval_samples: Optional[int] = None
    eval_batch_size: int = 1
    eval_max_new_tokens: int = 200

    # --- output / hub / logging ---
    output_dir: str = "outputs/asr_grpo_baseline"
    report_to_wandb: bool = True
    wandb_project: str = "asr_grpo_baseline"
    wandb_entity: Optional[str] = None
    push_to_hub: bool = False
    hub_repo_id: Optional[str] = None
    hf_username: Optional[str] = None


def _spec_from_dict(d: Dict[str, Any]) -> DatasetSpec:
    fields = {f.name for f in dataclasses.fields(DatasetSpec)}
    unknown = set(d) - fields
    if unknown:
        raise ValueError(f"Unknown dataset spec keys: {sorted(unknown)}")
    return DatasetSpec(**d)


def load_config(path: str) -> Config:
    """Load a Config from a YAML file, validating keys."""
    with open(path, "r") as f:
        raw = yaml.safe_load(f) or {}

    raw = dict(raw)
    if "train_dataset" in raw and raw["train_dataset"] is not None:
        raw["train_dataset"] = _spec_from_dict(raw["train_dataset"])
    if "eval_datasets" in raw and raw["eval_datasets"] is not None:
        raw["eval_datasets"] = [_spec_from_dict(d) for d in raw["eval_datasets"]]

    valid = {f.name for f in dataclasses.fields(Config)}
    unknown = set(raw) - valid
    if unknown:
        raise ValueError(f"Unknown config keys in {path}: {sorted(unknown)}")

    return Config(**raw)
