"""Evaluation: greedy-decode each eval dataset and report ASR metrics.

Metrics (corpus-level, aggregated over all samples):
  WER, CER, substitution_rate, deletion_rate, insertion_rate,
  exact_match, num_samples, mean_predicted_length (words).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Any

from .alignment import normalize_text, word_edit_distance
from .config import Config
from .data import load_asr_dataset, iter_examples
from .rollout import generate_transcripts
from .utils import get_logger, format_table

logger = get_logger(__name__)

__all__ = ["DatasetMetrics", "evaluate_dataset", "evaluate_all", "print_report"]


@dataclass
class DatasetMetrics:
    name: str
    wer: float
    cer: float
    substitution_rate: float
    deletion_rate: float
    insertion_rate: float
    exact_match: float
    num_samples: int
    mean_predicted_length: float


def _accumulate(reference: str, hypothesis: str, keep_apostrophe: bool):
    ref_tokens = normalize_text(reference, keep_apostrophe).split()
    hyp_tokens = normalize_text(hypothesis, keep_apostrophe).split()
    word = word_edit_distance(ref_tokens, hyp_tokens)

    ref_chars = list(normalize_text(reference, keep_apostrophe).replace(" ", ""))
    hyp_chars = list(normalize_text(hypothesis, keep_apostrophe).replace(" ", ""))
    char = word_edit_distance(ref_chars, hyp_chars)

    exact = 1 if ref_tokens == hyp_tokens else 0
    return word, char, exact, len(hyp_tokens)


def evaluate_dataset(bundle, spec, cfg: Config,
                     max_samples: Optional[int] = None) -> DatasetMetrics:
    model, processor, tokenizer = bundle.model, bundle.processor, bundle.tokenizer
    limit = max_samples if max_samples is not None else cfg.max_eval_samples
    ds = load_asr_dataset(spec, cfg.target_sampling_rate, max_samples=limit)

    tot_s = tot_d = tot_i = tot_n = 0
    tot_cs = tot_cd = tot_ci = tot_cn = 0
    tot_exact = 0
    tot_pred_len = 0
    n = 0

    # Use a larger max_new_tokens for eval to avoid truncating full utterances.
    eval_cfg = Config(**{**cfg.__dict__, "max_new_tokens": cfg.eval_max_new_tokens})

    for ex in iter_examples(ds, spec, max_samples=limit):
        roll = generate_transcripts(model, processor, tokenizer, ex["audio"],
                                    ex["sampling_rate"], eval_cfg,
                                    num_generations=1, do_sample=False)
        hyp = roll.transcripts[0]
        word, char, exact, pred_len = _accumulate(ex["reference"], hyp, cfg.keep_apostrophe)
        tot_s += word.substitutions; tot_d += word.deletions
        tot_i += word.insertions; tot_n += word.reference_length
        tot_cs += char.substitutions; tot_cd += char.deletions
        tot_ci += char.insertions; tot_cn += char.reference_length
        tot_exact += exact
        tot_pred_len += pred_len
        n += 1
        if n % 50 == 0:
            logger.info("  %s: %d samples, running WER %.4f", spec.name, n,
                        (tot_s + tot_d + tot_i) / max(1, tot_n))

    wer = (tot_s + tot_d + tot_i) / tot_n if tot_n else 0.0
    cer = (tot_cs + tot_cd + tot_ci) / tot_cn if tot_cn else 0.0
    return DatasetMetrics(
        name=spec.name,
        wer=wer,
        cer=cer,
        substitution_rate=tot_s / tot_n if tot_n else 0.0,
        deletion_rate=tot_d / tot_n if tot_n else 0.0,
        insertion_rate=tot_i / tot_n if tot_n else 0.0,
        exact_match=tot_exact / n if n else 0.0,
        num_samples=n,
        mean_predicted_length=tot_pred_len / n if n else 0.0,
    )


def evaluate_all(bundle, cfg: Config,
                 max_samples: Optional[int] = None) -> List[DatasetMetrics]:
    results = []
    for spec in cfg.eval_datasets:
        logger.info("Evaluating on %s ...", spec.name)
        results.append(evaluate_dataset(bundle, spec, cfg, max_samples=max_samples))
    return results


def print_report(results: List[DatasetMetrics], title: str = "Evaluation") -> str:
    headers = ["dataset", "WER", "CER", "sub", "del", "ins", "exact", "n", "pred_len"]
    rows = []
    for m in results:
        rows.append([
            m.name,
            f"{m.wer:.4f}", f"{m.cer:.4f}",
            f"{m.substitution_rate:.4f}", f"{m.deletion_rate:.4f}",
            f"{m.insertion_rate:.4f}", f"{m.exact_match:.4f}",
            m.num_samples, f"{m.mean_predicted_length:.2f}",
        ])
    table = format_table(rows, headers)
    print(f"\n===== {title} =====")
    print(table)
    print()
    return table


def results_to_dict(results: List[DatasetMetrics]) -> Dict[str, Any]:
    return {m.name: asdict(m) for m in results}
