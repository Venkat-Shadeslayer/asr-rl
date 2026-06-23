"""Dataset loading for LibriSpeech and FLEURS.

Each loaded example is normalized into a common dict::

    {
        "audio": np.ndarray (float32, mono, target sampling rate),
        "sampling_rate": int,
        "reference": str,
        "id": str,
    }

We resample audio to ``target_sampling_rate`` (16 kHz for granite-speech) via the
HF ``Audio`` feature so the model always receives consistent input.
"""

from __future__ import annotations

from typing import Optional, List, Dict, Any, Iterator

from .config import DatasetSpec
from .utils import get_logger

logger = get_logger(__name__)

__all__ = ["load_asr_dataset", "iter_examples"]


def load_asr_dataset(spec: DatasetSpec, target_sampling_rate: int = 16000,
                     max_samples: Optional[int] = None, streaming: bool = False):
    """Load a single dataset described by ``spec`` and cast its audio column.

    Returns a HF ``Dataset`` (or ``IterableDataset`` if streaming). The audio
    column is cast to the target sampling rate so decoding yields the right rate.
    """
    from datasets import load_dataset, Audio

    logger.info("Loading dataset %s (path=%s config=%s split=%s)",
                spec.name, spec.hf_path, spec.config, spec.split)

    ds = load_dataset(
        spec.hf_path,
        spec.config,
        split=spec.split,
        streaming=streaming,
        trust_remote_code=spec.trust_remote_code,
    )

    if not streaming and spec.audio_column not in ds.column_names:
        raise KeyError(
            f"Audio column '{spec.audio_column}' not found in {spec.name}. "
            f"Available columns: {ds.column_names}"
        )

    ds = ds.cast_column(spec.audio_column, Audio(sampling_rate=target_sampling_rate))

    if max_samples is not None and not streaming:
        n = min(max_samples, len(ds))
        ds = ds.select(range(n))
        logger.info("Truncated %s to %d samples", spec.name, n)

    return ds


def _extract_reference(example: Dict[str, Any], text_column: str) -> str:
    if text_column in example:
        return example[text_column]
    # Common fallbacks across ASR datasets.
    for alt in ("text", "transcription", "sentence", "normalized_text"):
        if alt in example:
            return example[alt]
    raise KeyError(
        f"Could not find a transcript column ('{text_column}' or fallbacks) "
        f"in example keys: {list(example.keys())}"
    )


def iter_examples(ds, spec: DatasetSpec, max_samples: Optional[int] = None
                  ) -> Iterator[Dict[str, Any]]:
    """Yield normalized examples from a loaded dataset (streaming-safe)."""
    count = 0
    for ex in ds:
        if max_samples is not None and count >= max_samples:
            break
        audio = ex[spec.audio_column]
        # HF Audio feature decodes to {"array": np.ndarray, "sampling_rate": int}.
        array = audio["array"]
        sr = audio["sampling_rate"]
        reference = _extract_reference(ex, spec.text_column)
        yield {
            "audio": array,
            "sampling_rate": sr,
            "reference": reference,
            "id": str(ex.get("id", ex.get("file", count))),
        }
        count += 1
