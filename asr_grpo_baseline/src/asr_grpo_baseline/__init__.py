"""asr_grpo_baseline: baseline GRPO-WER RL fine-tuning for speech-to-text ASR.

Part 1: sequence-level WER reward + custom SpeechGRPOTrainer with the
``transformers_colocated`` rollout backend.
"""

__version__ = "0.1.0"

from .config import Config, DatasetSpec, load_config  # noqa: F401
