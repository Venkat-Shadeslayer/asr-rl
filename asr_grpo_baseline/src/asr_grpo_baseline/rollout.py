"""Rollout backend: ``transformers_colocated``.

Generation is done with the local Transformers ``model.generate`` (no vLLM in
Part 1). For a single audio sample we draw K transcripts and return both the
decoded text and the generated token ids so the trainer can recompute logprobs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .config import Config
from .prompting import build_prompt_text
from .utils import get_logger

logger = get_logger(__name__)

__all__ = ["RolloutResult", "prepare_inputs", "generate_transcripts"]


@dataclass
class RolloutResult:
    transcripts: List[str]          # K decoded transcripts
    generated_ids: List["object"]   # K 1-D LongTensors of generated token ids
    prompt_inputs: dict             # the (un-expanded) model inputs for the prompt
    prompt_len: int                 # number of prompt tokens


def _to_audio_tensor(audio_array, sampling_rate: int, target_sr: int):
    """Return a 1-D float32 numpy array at the target sampling rate."""
    arr = np.asarray(audio_array, dtype=np.float32)
    if arr.ndim > 1:
        # Collapse channels to mono.
        arr = arr.mean(axis=0) if arr.shape[0] < arr.shape[-1] else arr.mean(axis=-1)
    if sampling_rate != target_sr:
        raise ValueError(
            f"Audio sampling rate {sampling_rate} != target {target_sr}. "
            "Datasets should be cast to the target rate at load time (see data.py)."
        )
    return arr


def prepare_inputs(model, processor, tokenizer, audio_array, sampling_rate: int, cfg: Config):
    """Build model inputs for one audio sample. Returns (inputs_on_device, prompt_len)."""
    import torch

    prompt_text = build_prompt_text(
        processor, instruction=cfg.instruction, system_prompt=cfg.system_prompt,
    )
    wav = _to_audio_tensor(audio_array, sampling_rate, cfg.target_sampling_rate)
    wav_t = torch.from_numpy(wav)

    try:
        inputs = processor(prompt_text, wav_t, return_tensors="pt")
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            "granite-speech processor failed on (text, audio) inputs. The audio "
            "processor API may be incompatible with the installed transformers "
            f"version. Original error: {e}"
        ) from e

    device = next(model.parameters()).device
    inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
    prompt_len = int(inputs["input_ids"].shape[-1])
    return inputs, prompt_len


def generate_transcripts(model, processor, tokenizer, audio_array, sampling_rate: int,
                         cfg: Config, num_generations: Optional[int] = None,
                         do_sample: bool = True) -> RolloutResult:
    """Generate K transcripts for one audio sample via model.generate."""
    import torch

    k = num_generations if num_generations is not None else cfg.num_generations
    inputs, prompt_len = prepare_inputs(model, processor, tokenizer,
                                        audio_array, sampling_rate, cfg)

    gen_kwargs = dict(
        max_new_tokens=cfg.max_new_tokens,
        num_return_sequences=k,
        return_dict_in_generate=True,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    if do_sample:
        gen_kwargs.update(do_sample=True, temperature=cfg.temperature, top_p=cfg.top_p)
    else:
        gen_kwargs.update(do_sample=False, num_beams=1)

    was_training = model.training
    model.eval()
    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)
    if was_training:
        model.train()

    sequences = out.sequences if hasattr(out, "sequences") else out  # [K, total_len]
    gen_ids = sequences[:, prompt_len:]

    transcripts: List[str] = []
    generated_ids: List[object] = []
    for i in range(gen_ids.shape[0]):
        ids = gen_ids[i]
        # Trim trailing pad tokens for decoding/logprob bookkeeping.
        text = tokenizer.decode(ids, skip_special_tokens=True).strip()
        transcripts.append(text)
        generated_ids.append(ids.detach())

    return RolloutResult(
        transcripts=transcripts,
        generated_ids=generated_ids,
        prompt_inputs=inputs,
        prompt_len=prompt_len,
    )
