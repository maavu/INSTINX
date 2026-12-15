"""EttinSetNet: Hypothesis-First Shared-Prefix Encoding for Set-Level Decisions."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from .configs import SCALING_PRESETS, ScalingPreset
from .engine import DecisionEngine
from .model_runtime import DecisionNet, ModelConfig

EttinSetNet = DecisionNet


def from_pretrained(
    repo_id: str = "msvishnu/ettin-setnet-48m",
    device: Optional[str] = None,
    max_context_tokens: int = 7999,
    strict_no_truncate: bool = True,
    revision: Optional[str] = None,
) -> DecisionEngine:
    """Download (or load local) EttinSetNet weights and return a ready DecisionEngine."""
    local = Path(repo_id)
    if local.exists():
        model_dir = str(local)
    else:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(repo_id=repo_id, revision=revision)
    return DecisionEngine(
        model_dir=model_dir,
        device=device,
        max_context_tokens=max_context_tokens,
        strict_no_truncate=strict_no_truncate,
    )


__all__ = [
    "DecisionEngine",
    "EttinSetNet",
    "ModelConfig",
    "SCALING_PRESETS",
    "ScalingPreset",
    "from_pretrained",
]
