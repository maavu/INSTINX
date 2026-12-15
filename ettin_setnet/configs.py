"""Official EttinSetNet scaling presets (48M -> 1.2B parameters).

These presets map standard ModernBERT / Ettin bidirectional encoder backbones
to matched-capacity Rubric-Aware Set-Deliberation heads so researchers and
community contributors can scale EttinSetNet cleanly across 1x-8x GPUs.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict

from .model_runtime import ModelConfig


@dataclass(frozen=True)
class ScalingPreset:
    name: str
    hf_backbone: str
    approx_total_params: str
    hidden_size: int
    num_backbone_layers: int
    num_heads: int
    backbone_inter_size: int
    num_delib_layers: int
    delib_inter_size: int
    rope_theta: float = 160000.0
    local_window: int = 128
    vocab_size: int = 50368
    recommended_gpu: str = "1x T4 / L4 (16-24 GB)"
    recommended_bb_lr: float = 5e-5
    recommended_head_lr: float = 3e-4

    def to_model_config(self, dropout: float = 0.05) -> ModelConfig:
        return ModelConfig(
            hidden_size=self.hidden_size,
            num_backbone_layers=self.num_backbone_layers,
            num_heads=self.num_heads,
            backbone_inter_size=self.backbone_inter_size,
            vocab_size=self.vocab_size,
            rope_theta=self.rope_theta,
            local_window=self.local_window,
            num_delib_layers=self.num_delib_layers,
            delib_inter_size=self.delib_inter_size,
            dropout=dropout,
        )

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


SCALING_PRESETS: Dict[str, ScalingPreset] = {
    "48m": ScalingPreset(
        name="ettin-setnet-48m",
        hf_backbone="cross-encoder/ettin-reranker-32m-v1",
        approx_total_params="48.0M (28.7M active)",
        hidden_size=384,
        num_backbone_layers=10,
        num_heads=6,
        backbone_inter_size=576,
        num_delib_layers=6,
        delib_inter_size=1280,
        recommended_gpu="1x T4 / L4 / RTX 3090 (16-24 GB)",
        recommended_bb_lr=5e-5,
        recommended_head_lr=3e-4,
    ),
    "100m": ScalingPreset(
        name="ettin-setnet-100m",
        hf_backbone="jhu-clsp/ettin-encoder-68m",
        approx_total_params="~96M",
        hidden_size=512,
        num_backbone_layers=16,
        num_heads=8,
        backbone_inter_size=768,
        num_delib_layers=6,
        delib_inter_size=1536,
        recommended_gpu="1x L4 / A10G (24 GB)",
        recommended_bb_lr=4e-5,
        recommended_head_lr=2.5e-4,
    ),
    "210m": ScalingPreset(
        name="ettin-setnet-210m",
        hf_backbone="jhu-clsp/ettin-encoder-150m",
        approx_total_params="~205M",
        hidden_size=768,
        num_backbone_layers=22,
        num_heads=12,
        backbone_inter_size=1152,
        num_delib_layers=6,
        delib_inter_size=2048,
        recommended_gpu="1x-4x A100-40GB / L40S",
        recommended_bb_lr=3e-5,
        recommended_head_lr=2e-4,
    ),
    "520m": ScalingPreset(
        name="ettin-setnet-520m",
        hf_backbone="jhu-clsp/ettin-encoder-400m",
        approx_total_params="~510M",
        hidden_size=1024,
        num_backbone_layers=28,
        num_heads=16,
        backbone_inter_size=2624,
        num_delib_layers=6,
        delib_inter_size=3072,
        recommended_gpu="4x-8x A100-80GB / H100",
        recommended_bb_lr=2e-5,
        recommended_head_lr=1.5e-4,
    ),
    "1.2b": ScalingPreset(
        name="ettin-setnet-1.2b",
        hf_backbone="jhu-clsp/ettin-encoder-1b",
        approx_total_params="~1.2B",
        hidden_size=1536,
        num_backbone_layers=32,
        num_heads=24,
        backbone_inter_size=4096,
        num_delib_layers=8,
        delib_inter_size=4096,
        recommended_gpu="8x H100-80GB (DDP / FSDP)",
        recommended_bb_lr=1.5e-5,
        recommended_head_lr=1e-4,
    ),
}
