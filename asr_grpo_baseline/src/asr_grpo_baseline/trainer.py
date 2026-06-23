"""Custom SpeechGRPOTrainer.

Implements a minimal, readable GRPO/PPO-style RL loop for ASR:

  1. sample a batch of (audio, reference) examples
  2. generate K transcripts per audio (rollout, transformers_colocated)
  3. score each transcript with the sequence-level WER reward R = -WER
  4. compute group-relative advantages  A_i = (R_i - mean) / (std + eps)
  5. broadcast A_i to every generated token of transcript i
  6. optimize the clipped GRPO objective on the LoRA parameters

We deliberately do NOT use TRL's GRPOTrainer: granite-speech's audio inputs and
multimodal forward signature are not cleanly supported there, so a small custom
trainer is clearer and easier to verify.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

from .config import Config
from .data import load_asr_dataset, iter_examples
from .rewards import wer_reward, group_advantages
from .rollout import generate_transcripts
from .utils import get_logger
from . import wandb_utils

logger = get_logger(__name__)

__all__ = ["SpeechGRPOTrainer"]


@dataclass
class _Rollout:
    prompt_inputs: Dict[str, Any]
    prompt_len: int
    generated_ids: List[Any]      # K tensors
    advantages: List[float]       # K scalars
    old_logprobs: List[Any]       # K tensors (detached)
    masks: List[Any]              # K bool tensors
    rewards: List[float]
    wers: List[float]
    transcripts: List[str]
    reference: str


def _token_logprobs(model, prompt_inputs: Dict[str, Any], prompt_len: int, gen_ids,
                    pad_token_id: int):
    """Compute per-token logprobs and a validity mask for one generated sequence.

    Returns (logprobs[G], mask[G]) where logprobs[j] = log pi(gen_ids[j] | ...).
    """
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    gen_ids = gen_ids.to(device).long()
    prompt_ids = prompt_inputs["input_ids"].to(device)
    full_ids = torch.cat([prompt_ids, gen_ids.unsqueeze(0)], dim=1)  # [1, P+G]

    fwd_kwargs: Dict[str, Any] = {"input_ids": full_ids}
    attn = prompt_inputs.get("attention_mask")
    if attn is not None:
        gen_attn = torch.ones((1, gen_ids.shape[0]), dtype=attn.dtype, device=device)
        fwd_kwargs["attention_mask"] = torch.cat([attn.to(device), gen_attn], dim=1)
    # Pass through the audio features so the multimodal forward matches generation.
    for key in ("input_features", "input_features_mask", "audio_values",
                "audio_attention_mask", "input_audio_embeds"):
        if key in prompt_inputs and prompt_inputs[key] is not None:
            v = prompt_inputs[key]
            fwd_kwargs[key] = v.to(device) if hasattr(v, "to") else v

    outputs = model(**fwd_kwargs)
    logits = outputs.logits  # [1, P+G, V]
    g = gen_ids.shape[0]
    # logits at position P-1 .. P+G-2 predict the G generated tokens.
    pred_logits = logits[0, prompt_len - 1: prompt_len - 1 + g, :]
    log_probs = F.log_softmax(pred_logits.float(), dim=-1)
    token_lp = log_probs.gather(-1, gen_ids.unsqueeze(-1)).squeeze(-1)  # [G]

    # Validity mask: keep tokens up to and including the first eos/pad.
    mask = torch.ones(g, dtype=torch.bool, device=device)
    pad_positions = (gen_ids == pad_token_id).nonzero(as_tuple=True)[0]
    if pad_positions.numel() > 0:
        first_pad = int(pad_positions[0].item())
        if first_pad + 1 < g:
            mask[first_pad + 1:] = False
    return token_lp, mask


class SpeechGRPOTrainer:
    def __init__(self, bundle, cfg: Config):
        self.model = bundle.model
        self.processor = bundle.processor
        self.tokenizer = bundle.tokenizer
        self.cfg = cfg
        self.pad_token_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id

        import torch

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        if not trainable:
            raise RuntimeError("No trainable parameters found; LoRA was not applied.")
        self.optimizer = torch.optim.AdamW(trainable, lr=cfg.learning_rate)

        total_updates = max(1, cfg.max_steps)
        if cfg.warmup_steps > 0:
            from torch.optim.lr_scheduler import LambdaLR

            def lr_lambda(step):
                if step < cfg.warmup_steps:
                    return float(step + 1) / float(cfg.warmup_steps)
                return 1.0

            self.scheduler = LambdaLR(self.optimizer, lr_lambda)
        else:
            self.scheduler = None
        self._total_updates = total_updates

    # ---- rollout + scoring ----------------------------------------------
    def _build_rollout(self, example: Dict[str, Any]) -> Optional[_Rollout]:
        import torch

        reference = example["reference"]
        roll = generate_transcripts(
            self.model, self.processor, self.tokenizer,
            example["audio"], example["sampling_rate"], self.cfg,
            num_generations=self.cfg.num_generations, do_sample=True,
        )

        rewards, wers = [], []
        for hyp in roll.transcripts:
            r = wer_reward(reference, hyp, keep_apostrophe=self.cfg.keep_apostrophe)
            rewards.append(r.reward)
            wers.append(r.wer)

        advs = group_advantages(rewards, eps=self.cfg.advantage_eps)

        # Old (behavior) logprobs: detached forward under no_grad.
        old_lps, masks = [], []
        self.model.eval()
        with torch.no_grad():
            for gen_ids in roll.generated_ids:
                lp, mask = _token_logprobs(self.model, roll.prompt_inputs,
                                           roll.prompt_len, gen_ids, self.pad_token_id)
                old_lps.append(lp.detach())
                masks.append(mask)
        self.model.train()

        return _Rollout(
            prompt_inputs=roll.prompt_inputs,
            prompt_len=roll.prompt_len,
            generated_ids=roll.generated_ids,
            advantages=advs,
            old_logprobs=old_lps,
            masks=masks,
            rewards=rewards,
            wers=wers,
            transcripts=roll.transcripts,
            reference=reference,
        )

    # ---- loss ------------------------------------------------------------
    def _grpo_loss_for_rollout(self, roll: _Rollout):
        """Return (loss, stats) for one rollout. loss is a grad-carrying scalar."""
        import torch

        clip = self.cfg.clip_epsilon
        losses = []
        ratios_log = []
        total_tokens = 0
        for gen_ids, adv, old_lp, mask in zip(
            roll.generated_ids, roll.advantages, roll.old_logprobs, roll.masks
        ):
            new_lp, _ = _token_logprobs(self.model, roll.prompt_inputs,
                                        roll.prompt_len, gen_ids, self.pad_token_id)
            mask_f = mask.float()
            ratio = torch.exp(new_lp - old_lp.to(new_lp.device))
            adv_t = torch.as_tensor(adv, device=ratio.device, dtype=ratio.dtype)
            unclipped = ratio * adv_t
            clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv_t
            per_token = -torch.min(unclipped, clipped)
            if self.cfg.kl_beta > 0:
                # k3 KL estimator between new and old policies.
                kl = (old_lp.to(new_lp.device) - new_lp)
                approx_kl = torch.exp(kl) - 1.0 - kl
                per_token = per_token + self.cfg.kl_beta * approx_kl
            losses.append((per_token * mask_f).sum())
            total_tokens += int(mask_f.sum().item())
            ratios_log.append(float((ratio * mask_f).sum().item()))

        if total_tokens == 0:
            return None, {}
        loss = torch.stack(losses).sum() / total_tokens
        stats = {
            "loss": float(loss.item()),
            "mean_reward": sum(roll.rewards) / len(roll.rewards),
            "mean_wer": sum(roll.wers) / len(roll.wers),
            "reward_std": (sum((r - sum(roll.rewards) / len(roll.rewards)) ** 2
                               for r in roll.rewards) / len(roll.rewards)) ** 0.5,
            "mean_gen_len": sum(len(t.split()) for t in roll.transcripts) / len(roll.transcripts),
            "tokens": total_tokens,
        }
        return loss, stats

    # ---- main loop -------------------------------------------------------
    def train(self):
        import torch

        cfg = self.cfg
        ds = load_asr_dataset(cfg.train_dataset, cfg.target_sampling_rate,
                              max_samples=cfg.max_train_samples)
        data_iter = _cycle(iter_examples(ds, cfg.train_dataset, cfg.max_train_samples))

        self.model.train()
        global_step = 0
        for step in range(cfg.max_steps):
            # Collect grad_accum rollouts for this optimizer step.
            rollouts = []
            for _ in range(cfg.gradient_accumulation_steps):
                for _ in range(cfg.batch_size):
                    example = next(data_iter)
                    roll = self._build_rollout(example)
                    if roll is not None:
                        rollouts.append(roll)
            if not rollouts:
                logger.warning("No valid rollouts at step %d; skipping.", step)
                continue

            for _ppo in range(max(1, cfg.ppo_epochs)):
                self.optimizer.zero_grad(set_to_none=True)
                agg = {"loss": 0.0, "mean_reward": 0.0, "mean_wer": 0.0,
                       "reward_std": 0.0, "mean_gen_len": 0.0}
                n = 0
                for roll in rollouts:
                    loss, stats = self._grpo_loss_for_rollout(roll)
                    if loss is None:
                        continue
                    (loss / len(rollouts)).backward()
                    for k in agg:
                        agg[k] += stats[k]
                    n += 1
                if n == 0:
                    continue
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.requires_grad],
                    cfg.max_grad_norm,
                )
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()

            global_step += 1
            for k in agg:
                agg[k] /= max(1, n)
            lr = self.optimizer.param_groups[0]["lr"]
            metrics = {
                "train/loss": agg["loss"],
                "train/mean_reward": agg["mean_reward"],
                "train/mean_wer": agg["mean_wer"],
                "train/reward_std": agg["reward_std"],
                "train/mean_gen_len": agg["mean_gen_len"],
                "train/grad_norm": float(grad_norm),
                "train/lr": lr,
                "train/step": global_step,
            }
            if global_step % cfg.log_every == 0:
                logger.info(
                    "step %d/%d | loss %.4f | reward %.4f | wer %.4f | grad_norm %.3f",
                    global_step, cfg.max_steps, agg["loss"], agg["mean_reward"],
                    agg["mean_wer"], float(grad_norm),
                )
                wandb_utils.log(metrics, step=global_step)

            if cfg.save_every and global_step % cfg.save_every == 0:
                self._save_checkpoint(global_step)

        self.save_final()

    # ---- saving ----------------------------------------------------------
    def _save_checkpoint(self, step: int):
        ckpt_dir = os.path.join(self.cfg.output_dir, "checkpoint")
        # Keep only one local checkpoint.
        if os.path.isdir(ckpt_dir):
            shutil.rmtree(ckpt_dir, ignore_errors=True)
        os.makedirs(ckpt_dir, exist_ok=True)
        self.model.save_pretrained(ckpt_dir)
        logger.info("Saved checkpoint at step %d -> %s", step, ckpt_dir)

    def save_final(self, push: Optional[bool] = None):
        cfg = self.cfg
        final_dir = os.path.join(cfg.output_dir, "final_adapter")
        os.makedirs(final_dir, exist_ok=True)
        self.model.save_pretrained(final_dir)
        try:
            self.processor.save_pretrained(final_dir)
        except Exception as e:  # noqa: BLE001
            logger.warning("Could not save processor: %s", e)
        logger.info("Saved final LoRA adapter -> %s", final_dir)

        do_push = cfg.push_to_hub if push is None else push
        if do_push:
            repo_id = cfg.hub_repo_id
            if not repo_id and cfg.hf_username:
                repo_id = f"{cfg.hf_username}/{cfg.wandb_project}"
            if not repo_id:
                logger.warning("push_to_hub requested but no hub_repo_id/hf_username; skipping.")
                return final_dir
            try:
                self.model.push_to_hub(repo_id)
                self.processor.push_to_hub(repo_id)
                logger.info("Pushed final adapter to hub: %s", repo_id)
            except Exception as e:  # noqa: BLE001
                logger.error("push_to_hub failed: %s", e)
        return final_dir


def _cycle(iterable):
    """Infinitely cycle through a (possibly small) iterable of examples."""
    cache = []
    for item in iterable:
        cache.append(item)
        yield item
    if not cache:
        raise RuntimeError("Training dataset produced no examples.")
    while True:
        for item in cache:
            yield item
