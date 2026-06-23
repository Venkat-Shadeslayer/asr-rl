"""Model + processor loading and LoRA application for granite-speech.

granite-speech-3.3-2b is a multimodal causal LM: a speech encoder + projector
produce audio embeddings that are spliced into the LLM token stream at the
``<|audio|>`` positions. We load it with ``AutoModelForSpeechSeq2Seq`` (the class
granite-speech registers) and attach a PEFT LoRA on the language-model linear
projections. The speech encoder / projector stay frozen.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from .config import Config
from .utils import resolve_dtype, get_logger

logger = get_logger(__name__)

__all__ = ["load_processor", "load_base_model", "apply_lora", "load_for_eval",
           "build_trainable_model", "print_trainable_parameters", "ModelBundle"]


@dataclass
class ModelBundle:
    model: object
    processor: object
    tokenizer: object


def load_processor(model_id: str):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise RuntimeError(
            f"Processor for {model_id} has no .tokenizer attribute; the expected "
            "granite-speech processor API is not available."
        )
    return processor, tokenizer


def load_base_model(cfg: Config, device_map: Optional[str] = "auto"):
    """Load the base granite-speech model in eval-ready form."""
    import torch
    from transformers import AutoModelForSpeechSeq2Seq

    dtype = resolve_dtype(cfg.bf16)
    kwargs = dict(trust_remote_code=True, torch_dtype=dtype)
    if cfg.attn_implementation:
        kwargs["attn_implementation"] = cfg.attn_implementation
    if device_map is not None and torch.cuda.is_available():
        kwargs["device_map"] = device_map

    logger.info("Loading base model %s (dtype=%s)", cfg.model_id, dtype)
    try:
        model = AutoModelForSpeechSeq2Seq.from_pretrained(cfg.model_id, **kwargs)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            f"Failed to load {cfg.model_id} with AutoModelForSpeechSeq2Seq. "
            "The model/audio API may be incompatible with the installed "
            f"transformers version. Original error: {e}"
        ) from e

    if device_map is None and torch.cuda.is_available():
        model = model.to("cuda")
    return model


def print_trainable_parameters(model) -> Tuple[int, int]:
    """Print and return (trainable, total) parameter counts."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    pct = 100.0 * trainable / total if total else 0.0
    print(f"Trainable params: {trainable:,} || All params: {total:,} || "
          f"Trainable%: {pct:.4f}")
    return trainable, total


def apply_lora(model, cfg: Config):
    """Attach a PEFT LoRA to the language-model projections and freeze the rest."""
    from peft import LoraConfig, get_peft_model, TaskType

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules,
        bias="none",
    )
    try:
        model = get_peft_model(model, lora_config)
    except ValueError as e:
        raise RuntimeError(
            "PEFT could not match the configured lora_target_modules "
            f"{cfg.lora_target_modules} against this model. Inspect the module "
            "names and update 'lora_target_modules' in the config. "
            f"Original error: {e}"
        ) from e

    print_trainable_parameters(model)
    return model


def build_trainable_model(cfg: Config) -> ModelBundle:
    """Load base model + processor and wrap with LoRA for training."""
    processor, tokenizer = load_processor(cfg.model_id)
    # For training we keep a single device placement; device_map="auto" can split
    # modules across devices which complicates manual loss/backward, so place on
    # one device when training.
    model = load_base_model(cfg, device_map=None)
    model = apply_lora(model, cfg)
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    model.config.use_cache = not cfg.gradient_checkpointing
    return ModelBundle(model=model, processor=processor, tokenizer=tokenizer)


def load_for_eval(cfg: Config, model_id: Optional[str] = None,
                  adapter_path_or_repo: Optional[str] = None) -> ModelBundle:
    """Load a model for evaluation.

    * ``adapter_path_or_repo=None`` -> plain base model.
    * otherwise -> base model + the given PEFT LoRA adapter merged in.
    """
    mid = model_id or cfg.model_id
    processor, tokenizer = load_processor(mid)
    base_cfg = cfg
    if model_id and model_id != cfg.model_id:
        base_cfg = Config(**{**cfg.__dict__, "model_id": model_id})
    model = load_base_model(base_cfg)

    if adapter_path_or_repo:
        from peft import PeftModel

        logger.info("Loading LoRA adapter from %s", adapter_path_or_repo)
        model = PeftModel.from_pretrained(model, adapter_path_or_repo)
        # Merge for faster inference; safe because we only evaluate afterward.
        try:
            model = model.merge_and_unload()
        except Exception as e:  # noqa: BLE001
            logger.warning("Could not merge_and_unload adapter (%s); using as-is.", e)

    model.eval()
    return ModelBundle(model=model, processor=processor, tokenizer=tokenizer)
