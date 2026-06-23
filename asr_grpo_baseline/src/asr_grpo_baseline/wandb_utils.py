"""Thin Weights & Biases wrappers that degrade gracefully when W&B is absent
or disabled, so the training loop never crashes on logging.
"""

from __future__ import annotations

from typing import Optional, Dict, Any

from .utils import get_logger

logger = get_logger(__name__)

_RUN = None
_ENABLED = False


def init(cfg, run_name: Optional[str] = None) -> bool:
    """Initialize a W&B run if enabled in the config and importable."""
    global _RUN, _ENABLED
    if not getattr(cfg, "report_to_wandb", False):
        _ENABLED = False
        return False
    try:
        import wandb
    except ImportError:
        logger.warning("report_to_wandb=True but wandb is not installed; disabling.")
        _ENABLED = False
        return False
    try:
        _RUN = wandb.init(
            project=cfg.wandb_project,
            entity=cfg.wandb_entity,
            name=run_name,
            config=_config_to_dict(cfg),
        )
        _ENABLED = True
        logger.info("W&B run initialized: %s", run_name or "(auto)")
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning("Failed to init W&B (%s); continuing without logging.", e)
        _ENABLED = False
        return False


def log(metrics: Dict[str, Any], step: Optional[int] = None) -> None:
    if not _ENABLED or _RUN is None:
        return
    try:
        import wandb

        wandb.log(metrics, step=step)
    except Exception as e:  # noqa: BLE001
        logger.debug("wandb.log failed: %s", e)


def finish() -> None:
    global _RUN, _ENABLED
    if _ENABLED and _RUN is not None:
        try:
            import wandb

            wandb.finish()
        except Exception:  # noqa: BLE001
            pass
    _RUN = None
    _ENABLED = False


def _config_to_dict(cfg) -> Dict[str, Any]:
    import dataclasses

    try:
        return dataclasses.asdict(cfg)
    except Exception:  # noqa: BLE001
        return {k: str(v) for k, v in vars(cfg).items()}
