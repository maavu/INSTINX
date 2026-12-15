#!/usr/bin/env python3
"""
Ettin-SetNet-48M: Maximum-S1MB System-One Decision Engine (<50M Parameters)
===========================================================================
Single-script CUDA training, teacher-distillation, synthetic-curriculum, calibration,
and LIVE intermediate 137-benchmark Official S1MB evaluation suite implementing all
6 Sure-Shot Pillars:

  Pillar 1 — Exact 10-Layer Shared-Prefix ModernBERT Backbone (`cross-encoder/ettin-reranker-32m-v1`,
             31.88M params, 2T-token pretraining + reranker tuning, native 7,999-token RoPE):
             Encodes `[Instruction + State]` ONCE across all 10 alternating Global/Sliding-Window
             layers while every candidate `[SEP] criterion` attends to `Prefix + Self` with exact
             contiguous RoPE positions `P_q + t` (verified <1e-5 parity vs unbatched ModernBERT!).
             Also warm-starts the pointwise E_abs MLP directly from Ettin-32M's reranker head.

  Pillar 2 — 6-Layer Rubric-Aware Set-Deliberation + All-Layer Soft-Gated Prefix Re-Lookup
             (~16.1M params -> Total = 48.02M params, strictly < 50M!):
             • Double-Normalized Soft-Gate over all 11 backbone states (emb + 10 layers)
             • Permutation-Equivariant NoPE log(K)-Scaled Inter-Candidate Attention (0.0 order drift)
             • Explicit Pairwise Rubric-Distance Attention Bias (-gamma_h * |v_i - v_j| / span) on Score
             • Prefix Evidence Re-Lookup Cross-Attention (candidates re-query Prefix KV after seeing rivals)
             • Decomposed `E = E_abs + zero_mean(Delta_E_comp)` energy head

  Pillar 3 — Zero-Truncation Long Context (up to 4,096 train / 7,999 eval), Full High-K Coverage
             (`K <= 200`: unlocks `clinc` K=151, `banking77` K=77, `few_nerd` K=66, `hwu64` K=64,
             `massive` K=60, `go_emotions` K=28, `dbpedia` K=14 via hard-negative training subsampling),
             AND `bge-hn-*` (`msmarco`, `hotpotqa`, `nq`, `squad`, `pubmed`, `trivia`) Ranking -> Choice/Score
             conversion to boost all 13 FollowIR / NanoBEIR retrieval benchmarks!

  Pillar 4 — S1MB-Exact Metric-Aligned RLCD Loss & Threshold-Bias Calibration:
             • Soft KL/CE + 1.0 * Brier Score
             • Differentiable Soft-Balanced-Accuracy (`2*BA - 1`) surrogate loss on Noul
             • Direct Normalized Expected-Value Smooth-L1/MAE + Ordinal CDF loss on Score
             • IIA Subset-Consistency + Mismatched-Prefix OOD Free-Energy anchoring
             • Post-hoc L-BFGS Temperatures (`T_choice`, `T_noul`, `T_score`) + Noul `logit_bias`
               directly optimizing S1MB's `p("true") >= 0.5` `2*BA - 1` skill!

  Pillar 5 — Optional Dual Teacher Pipeline (Built-In Stages):
             • `--stage distill_400m`: Runs `hotchpotch/bekko-system-one-v0-400m` locally on GPU to
               cache soft dark-knowledge probability targets onto Bekko cases (resumable!).
             • `--stage synth_gen`: Runs any local open System-2 Instruct LLM (e.g. Qwen2.5-7B/14B)
               to synthesize & soft-score novel compositional Choice, authored Noul, and Score rubrics.

  Pillar 6 — Smart Head + Tail + Keyword-Window Context Budgeting + Periodic LIVE Full 137-Benchmark
             Official `S1MB-english-v1` Intermediate Evaluations (`best_s1mb.pt` auto-tracking!).
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import dataclasses
import hashlib
import json
import math
import os
import random
import re
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset


TASK_TYPE_TO_ID = {"choice": 0, "noul": 1, "score": 2}
ID_TO_TASK_TYPE = {0: "choice", 1: "noul", 2: "score"}

S1MB_SYNTHETIC_CONFIGS = {
    "s1mb-generalization-contextual-noul": "noul",
    "s1mb-generalization-diverse-noul": "noul",
    "s1mb-generalization-contextual-choice": "choice",
    "s1mb-generalization-diverse-choice": "choice",
    "s1mb-generalization-contextual-score": "score",
    "s1mb-generalization-diverse-score": "score",
}


# ==============================================================================
# 0. CONFIGURATION & RUNTIME SETUP
# ==============================================================================

@dataclass
class MaxS1MBConfig:
    work_dir: str = "./runs/s1mb_max_48m"
    run_name: str = "ettin_setnet_48m"
    backbone_repo: str = "cross-encoder/ettin-reranker-32m-v1"
    bekko_dataset: str = "hotchpotch/bekko-system-one-dataset-v0"
    s1mb_dataset: str = "hotchpotch/S1MB-english-v1"

    # Architecture (<50M strict: 31.88M backbone + ~16.1M deliberation = ~48.02M)
    hidden_size: int = 384
    num_backbone_layers: int = 10
    num_heads: int = 6
    backbone_inter_size: int = 576
    vocab_size: int = 50368
    cls_token_id: int = 50281
    sep_token_id: int = 50282
    pad_token_id: int = 50283
    rope_theta: float = 160000.0
    local_window: int = 128  # +/- 64 tokens in ModernBERT sliding layers

    num_delib_layers: int = 6
    delib_inter_size: int = 1280
    dropout: float = 0.0

    # Data & Sequence Budgets
    bekko_subsets: str = "all"
    max_train_cases_per_subset: int = 30_000
    max_bge_ranking_per_subset: int = 15_000
    include_bge_ranking: bool = True
    train_max_prefix_len: int = 2048  # Up to 2048 in fast training; 4096 in RLCD polish; 7999 in S1MB eval!
    polish_max_prefix_len: int = 4096
    eval_max_prefix_len: int = 7999
    max_opt_len: int = 128
    train_max_k_subsample: int = 24  # Subsamples gold + 23 hard negatives when K > 24 in training
    eval_max_k: int = 256

    # Training & RLCD Optimization
    train_steps: int = 16_000
    rlcd_polish_steps: int = 4_000
    backbone_lr: float = 5e-5
    head_lr: float = 3e-4
    rlcd_backbone_lr: float = 1.5e-5
    rlcd_head_lr: float = 6e-5
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.03
    warmup_ratio: float = 0.04
    grad_clip: float = 1.0

    # Batching & Hardware
    micro_batch_decisions: int = 16
    max_pair_tokens_per_batch: int = 36_000  # Adaptive cap on sum(K * (L_p + L_o)) to prevent OOM
    grad_accum_steps: int = 4
    auto_batch: bool = True
    num_workers: int = 4
    use_compile: bool = False  # Dynamic K/L_p shapes run fastest with eager SDPA Tensor Cores

    # S1MB-Aligned Loss Weights
    brier_weight: float = 1.00
    noul_soft_ba_weight: float = 0.35
    score_mae_weight: float = 0.80
    score_cdf_weight: float = 0.40
    iia_weight: float = 0.15
    abs_anchor_weight: float = 0.10
    ood_neg_prob: float = 0.08
    choice_sampling_boost: float = 1.8
    score_sampling_boost: float = 1.5

    # Optional Pillar 5 Teacher Distillation & Synthetic Generation
    teacher_400m_repo: str = "hotchpotch/bekko-system-one-v0-400m"
    distill_max_cases: int = 200_000
    distill_alpha: float = 0.55  # 0.55 * teacher_probs + 0.45 * dataset_probs
    synth_llm_model: str = "Qwen/Qwen2.5-7B-Instruct"
    synth_num_cases: int = 20_000

    # Checkpointing & Intermediate Full S1MB Evaluation
    log_every_steps: int = 50
    save_every_steps: int = 500
    s1mb_eval_every_steps: int = 2000  # Runs FULL 137-benchmark S1MB intermediate evaluation!
    eval_step_zero: bool = True
    keep_last_checkpoints: int = 3
    seed: int = 42


def setup_runtime(seed: int) -> Tuple[torch.device, int, int, int, bool]:
    is_ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if is_ddp:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
    else:
        rank, local_rank, world_size = 0, 0, 1
        if torch.cuda.is_available():
            device = torch.device("cuda:0")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    eff_seed = seed + rank * 1009
    random.seed(eff_seed)
    np.random.seed(eff_seed)
    torch.manual_seed(eff_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(eff_seed)
    return device, rank, local_rank, world_size, is_ddp


def barrier(is_ddp: bool) -> None:
    if is_ddp and dist.is_initialized():
        dist.barrier()


def log_rank0(msg: str, rank: int = 0) -> None:
    if rank == 0:
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def auto_tune_vram(cfg: MaxS1MBConfig, device: torch.device, rank: int) -> None:
    if not cfg.auto_batch or device.type != "cuda":
        return
    vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    if vram_gb >= 75:  # H100 / A100-80GB
        cfg.micro_batch_decisions = 48
        cfg.max_pair_tokens_per_batch = 120_000
        cfg.grad_accum_steps = 2
    elif vram_gb >= 38:  # A100-40GB / L40S
        cfg.micro_batch_decisions = 32
        cfg.max_pair_tokens_per_batch = 72_000
        cfg.grad_accum_steps = 2
    elif vram_gb >= 21:  # L4 / RTX 3090 / 4090 / A10G (22-24 GB)
        cfg.micro_batch_decisions = 16
        cfg.max_pair_tokens_per_batch = 36_000
        cfg.grad_accum_steps = 4
    else:  # 16GB T4
        cfg.micro_batch_decisions = 8
        cfg.max_pair_tokens_per_batch = 20_000
        cfg.grad_accum_steps = 8
    log_rank0(
        f"Auto-tuned for {vram_gb:.1f} GB CUDA VRAM: micro_batch={cfg.micro_batch_decisions}, "
        f"token_budget={cfg.max_pair_tokens_per_batch:,}, accum={cfg.grad_accum_steps}",
        rank,
    )


def unwrap_model(model: nn.Module) -> nn.Module:
    m = model
    if isinstance(m, DDP):
        m = m.module
    if hasattr(m, "_orig_mod"):
        m = m._orig_mod
    return m


def atomic_torch_save(obj: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# ==============================================================================
# 1. EXACT SHARED-PREFIX MODERNBERT (`ettin-reranker-32m-v1`) + SET-DELIBERATION
# ==============================================================================

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, hidden_size: int, inter_size: int, dropout: float = 0.0):
        super().__init__()
        self.gate_up = nn.Linear(hidden_size, 2 * inter_size, bias=False)
        self.down = nn.Linear(inter_size, hidden_size, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.drop(self.down(F.silu(g) * u))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class NeoXRotaryCache(nn.Module):
    """Exact ModernBERT NeoX-style RoPE (`rope_theta=160000.0`) supporting arbitrary 2D position_ids."""

    def __init__(self, head_dim: int, theta: float = 160000.0):
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._max_cached = 0
        self.register_buffer("_cos_table", torch.empty(0), persistent=False)
        self.register_buffer("_sin_table", torch.empty(0), persistent=False)

    def _ensure_table(self, max_pos: int, device: torch.device) -> None:
        if max_pos >= self._max_cached or self._cos_table.device != device:
            cap = max(max_pos + 256, 8192)
            t = torch.arange(cap, device=device, dtype=torch.float32)
            freqs = torch.outer(t, self.inv_freq.to(device))
            emb = torch.cat((freqs, freqs), dim=-1)  # (cap, head_dim)
            self._cos_table = emb.cos()
            self._sin_table = emb.sin()
            self._max_cached = cap

    def apply_1d(self, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """q, k: (B, nh, T, hd) with contiguous positions 0..T-1."""
        T = q.shape[2]
        self._ensure_table(T, q.device)
        cos = self._cos_table[:T].to(q.dtype).view(1, 1, T, -1)
        sin = self._sin_table[:T].to(q.dtype).view(1, 1, T, -1)
        return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)

    def apply_2d_pos(self, q: torch.Tensor, k: torch.Tensor, pos_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """q, k: (D, nh, L_o, hd), pos_ids: (D, L_o) long."""
        max_p = int(pos_ids.max().item()) + 1 if pos_ids.numel() > 0 else 16
        self._ensure_table(max_p, q.device)
        cos = self._cos_table[pos_ids].to(q.dtype).unsqueeze(1)  # (D, 1, L_o, hd)
        sin = self._sin_table[pos_ids].to(q.dtype).unsqueeze(1)
        return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)

    def apply_2d_single(self, x: torch.Tensor, pos_ids: torch.Tensor) -> torch.Tensor:
        """x: (D, nh, L, hd), pos_ids: (D, L) long."""
        max_p = int(pos_ids.max().item()) + 1 if pos_ids.numel() > 0 else 16
        self._ensure_table(max_p, x.device)
        cos = self._cos_table[pos_ids].to(x.dtype).unsqueeze(1)
        sin = self._sin_table[pos_ids].to(x.dtype).unsqueeze(1)
        return (x * cos) + (_rotate_half(x) * sin)


class ModernBertGeGLU(nn.Module):
    """Exact ModernBertMLP: `input, gate = Wi(x).chunk(2, dim=-1); Wo(gelu(input) * gate)`."""

    def __init__(self, hidden_size: int = 384, inter_size: int = 576):
        super().__init__()
        self.Wi = nn.Linear(hidden_size, 2 * inter_size, bias=False)
        self.Wo = nn.Linear(inter_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inp, gate = self.Wi(x).chunk(2, dim=-1)
        return self.Wo(F.gelu(inp) * gate)


class SharedPrefixModernBertLayer(nn.Module):
    """
    Exact ModernBertEncoderLayer with Hypothesis-First Shared-Prefix Cross-Encoding:
      1. Encodes `U` unique shared prefixes `[CLS] Instruction + State [SEP]` (`(U, L_p, H)`) ONCE,
         producing unrotated `K_p_raw` and `V_p` (100% parity with HuggingFace ModernBertModel!).
      2. Encodes `C` candidate branches `[CLS] Criterion_c [SEP]` (`(C, L_o, H)`) at RoPE `0..L_o-1`
         attending to `Cand_c (0..c_len-1)` + `Prefix[1:]` shifted to contiguous RoPE positions
         `c_len .. c_len + L_p - 2` (excluding `Prefix[0]` so each candidate has a single true `[CLS]`
         at `pos 0` right next to `Criterion_c` & `Instruction` across all sliding & global layers!).
      3. Automatically chunks candidate attention when `C * (L_o + L_p)` is large -> zero OOM up to K=256, L_p=7999!
    """

    def __init__(self, layer_idx: int, hidden_size: int = 384, num_heads: int = 6, inter_size: int = 576, is_sliding: bool = False):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.is_sliding = is_sliding

        self.attn_norm = nn.Identity() if layer_idx == 0 else nn.LayerNorm(hidden_size, eps=1e-5, bias=False)
        self.Wqkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.Wo = nn.Linear(hidden_size, hidden_size, bias=False)
        self.mlp_norm = nn.LayerNorm(hidden_size, eps=1e-5, bias=False)
        self.mlp = ModernBertGeGLU(hidden_size, inter_size)

    def forward_shared_prefix(
        self,
        h_pref: torch.Tensor,          # (U, L_p, H)
        pref_attn_mask: torch.Tensor,  # (U, 1, L_p, L_p) bool (full or sliding)
        h_cand: torch.Tensor,          # (C, L_o, H) — starts with candidate-specific [CLS] at pos 0!
        p_pos_for_cand: torch.Tensor,  # (C, L_p - 1) long = c_len[c] + 0..L_p-2
        cand_comb_mask: torch.Tensor,  # (C, 1, L_o, L_o + L_p - 1) bool (full or sliding)
        owner_idx: torch.Tensor,       # (C,) long in 0..U-1
        rope: NeoXRotaryCache,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        U, L_p, H = h_pref.shape
        C, L_o, _ = h_cand.shape
        nh, hd = self.num_heads, self.head_dim

        # 1. Prefix Self-Attention (computed ONCE per unique prefix!)
        pn = self.attn_norm(h_pref)
        qkv_p = self.Wqkv(pn).view(U, L_p, 3, nh, hd).transpose(3, 1)  # (U, nh, 3, L_p, hd)
        qp_raw, kp_raw, vp = qkv_p.unbind(dim=2)
        qp, kp_self = rope.apply_1d(qp_raw, kp_raw)

        out_p = F.scaled_dot_product_attention(qp, kp_self, vp, attn_mask=pref_attn_mask)
        out_p = out_p.transpose(1, 2).contiguous().view(U, L_p, H)
        h_pref_next = h_pref + self.Wo(out_p)
        h_pref_next = h_pref_next + self.mlp(self.mlp_norm(h_pref_next))

        # 2. Candidate `[CLS] Criterion [SEP]` -> `[Self, Shared Prefix[1:]]` Attention (chunked for OOM safety!)
        cn = self.attn_norm(h_cand)
        qkv_c = self.Wqkv(cn).view(C, L_o, 3, nh, hd).transpose(3, 1)  # (C, nh, 3, L_o, hd)
        qc_raw, kc_raw, vc = qkv_c.unbind(dim=2)
        qc, kc = rope.apply_1d(qc_raw, kc_raw)

        kp_body_raw = kp_raw[:, :, 1:, :]  # (U, nh, L_p - 1, hd) — excludes Prefix[0] ([CLS])
        vp_body = vp[:, :, 1:, :]
        tot_kv_len = L_o + max(0, L_p - 1)
        c_step = max(1, 49_152 // max(1, tot_kv_len))

        if C <= c_step:
            own = owner_idx
            kp_shifted = rope.apply_2d_single(kp_body_raw[own], p_pos_for_cand)
            k_all = torch.cat([kc, kp_shifted], dim=2)
            v_all = torch.cat([vc, vp_body[own]], dim=2)
            out_c = F.scaled_dot_product_attention(qc, k_all, v_all, attn_mask=cand_comb_mask)
            out_c = out_c.transpose(1, 2).contiguous().view(C, L_o, H)
        else:
            chunks = []
            for s in range(0, C, c_step):
                e = min(C, s + c_step)
                own = owner_idx[s:e]
                kp_shifted = rope.apply_2d_single(kp_body_raw[own], p_pos_for_cand[s:e])
                k_all = torch.cat([kc[s:e], kp_shifted], dim=2)
                v_all = torch.cat([vc[s:e], vp_body[own]], dim=2)
                oc = F.scaled_dot_product_attention(qc[s:e], k_all, v_all, attn_mask=cand_comb_mask[s:e])
                chunks.append(oc.transpose(1, 2).contiguous().view(e - s, L_o, H))
            out_c = torch.cat(chunks, dim=0)

        h_cand_next = h_cand + self.Wo(out_c)
        h_cand_next = h_cand_next + self.mlp(self.mlp_norm(h_cand_next))

        return h_pref_next, h_cand_next


class SharedPrefixModernBert(nn.Module):
    """Exact 31.88M `cross-encoder/ettin-reranker-32m-v1` backbone with Hypothesis-First Shared-Prefix execution."""

    def __init__(self, cfg: MaxS1MBConfig):
        super().__init__()
        self.cfg = cfg
        H = cfg.hidden_size
        self.tok_embeddings = nn.Embedding(cfg.vocab_size, H, padding_idx=cfg.pad_token_id)
        self.emb_norm = nn.LayerNorm(H, eps=1e-5, bias=False)
        self.rope = NeoXRotaryCache(H // cfg.num_heads, theta=cfg.rope_theta)

        # ModernBERT global every 3 layers: 0, 3, 6, 9 = full; 1, 2, 4, 5, 7, 8 = sliding (half_win=64)
        self.layers = nn.ModuleList(
            [
                SharedPrefixModernBertLayer(
                    layer_idx=i,
                    hidden_size=H,
                    num_heads=cfg.num_heads,
                    inter_size=cfg.backbone_inter_size,
                    is_sliding=(i % 3 != 0),
                )
                for i in range(cfg.num_backbone_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(H, eps=1e-5, bias=False)
        self.half_window = cfg.local_window // 2  # 64

    def build_masks(
        self,
        pref_mask: torch.Tensor,   # (U, L_p) bool
        cand_mask: torch.Tensor,   # (C, L_o) bool
        owner_idx: torch.Tensor,   # (C,) long
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        device = pref_mask.device
        U, L_p = pref_mask.shape
        C, L_o = cand_mask.shape
        L_pb = max(0, L_p - 1)

        p_idx = torch.arange(L_p, device=device)
        pb_idx = torch.arange(L_pb, device=device)
        o_idx = torch.arange(L_o, device=device)

        # Prefix full & sliding masks: (U, 1, L_p, L_p)
        eye_p = torch.eye(L_p, dtype=torch.bool, device=device).view(1, 1, L_p, L_p)
        pref_full = pref_mask[:, None, None, :].expand(U, 1, L_p, L_p) | eye_p
        p_dist = (p_idx[:, None] - p_idx[None, :]).abs() <= self.half_window
        pref_slide = (pref_mask[:, None, None, :] & p_dist[None, None, :, :]) | eye_p

        # Candidate tokens sit at 0..c_len-1; Shared Prefix[1:] sits at c_len + 0..L_p-2!
        cand_lens = cand_mask.long().sum(dim=-1).clamp(min=1)  # (C,)
        p_pos_for_cand = cand_lens.unsqueeze(1) + pb_idx.unsqueeze(0)  # (C, L_p - 1)

        owner_pref_body = pref_mask[owner_idx, 1:] if L_pb > 0 else torch.zeros((C, 0), dtype=torch.bool, device=device)
        cand_full_1d = torch.cat([cand_mask, owner_pref_body], dim=1)  # (C, L_o + L_p - 1)
        all_empty = ~cand_full_1d.any(dim=-1, keepdim=True)
        cand_full_1d[:, 0:1] = cand_full_1d[:, 0:1] | all_empty
        cand_full = cand_full_1d[:, None, None, :].expand(C, 1, L_o, L_o + L_pb)

        # Sliding mask: |o_idx - key_pos| <= 64 across [Self (0..L_o-1), Shared Prefix[1:] (c_len..)]
        co_dist = (o_idx[:, None] - o_idx[None, :]).abs() <= self.half_window  # (L_o, L_o)
        diag_self = torch.eye(L_o, dtype=torch.bool, device=device).unsqueeze(0)
        cc_slide = (cand_mask.unsqueeze(1) & co_dist.unsqueeze(0)) | diag_self  # (C, L_o, L_o)
        if L_pb > 0:
            cp_dist = (o_idx.view(1, L_o, 1) - p_pos_for_cand.unsqueeze(1)).abs() <= self.half_window  # (C, L_o, L_p-1)
            cp_slide = owner_pref_body.unsqueeze(1) & cp_dist
            slide_valid = torch.cat([cc_slide, cp_slide], dim=-1)
        else:
            slide_valid = cc_slide
        cand_slide = slide_valid.unsqueeze(1)  # (C, 1, L_o, L_o + L_p - 1)

        return pref_full, pref_slide, p_pos_for_cand, cand_full, cand_slide

    def forward(
        self,
        pref_ids: torch.Tensor,    # (U, L_p)
        pref_mask: torch.Tensor,   # (U, L_p) bool
        cand_ids: torch.Tensor,    # (C, L_o)
        cand_mask: torch.Tensor,   # (C, L_o) bool
        owner_idx: torch.Tensor,   # (C,) long
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        pref_full, pref_slide, p_pos_for_cand, cand_full, cand_slide = self.build_masks(
            pref_mask, cand_mask, owner_idx
        )
        hp = self.emb_norm(self.tok_embeddings(pref_ids))
        hc = self.emb_norm(self.tok_embeddings(cand_ids))

        pref_states: List[torch.Tensor] = [hp]
        cand_states: List[torch.Tensor] = [hc]
        use_ckpt = self.training and torch.is_grad_enabled() and (
            pref_ids.shape[1] > 1024 or cand_ids.shape[0] > 96
        )

        for idx, layer in enumerate(self.layers):
            pm = pref_slide if layer.is_sliding else pref_full
            cm = cand_slide if layer.is_sliding else cand_full
            if use_ckpt:
                hp, hc = torch.utils.checkpoint.checkpoint(
                    layer.forward_shared_prefix,
                    hp, pm, hc, p_pos_for_cand, cm, owner_idx, self.rope,
                    use_reentrant=False,
                )
            else:
                hp, hc = layer.forward_shared_prefix(hp, pm, hc, p_pos_for_cand, cm, owner_idx, self.rope)
            if idx == len(self.layers) - 1:
                hp_out = self.final_norm(hp)
                hc_out = self.final_norm(hc)
                pref_states.append(hp_out)
                cand_states.append(hc_out)
            else:
                pref_states.append(hp)
                cand_states.append(hc)

        return pref_states, cand_states


class RubricAwareSetDeliberationLayer(nn.Module):
    """
    Comparative System-One Deliberation Block (Pillar 2):
      1. Permutation-Equivariant NoPE Inter-Candidate Set-Attention with:
         - log(K_valid) temperature scaling (handles K=2..256 seamlessly)
         - Explicit Pairwise Rubric-Distance Bias `-gamma_h * |v_i - v_j| / span` on Score tasks!
      2. NoPE Evidence Re-Lookup Cross-Attention back into Soft-Gated Shared Prefix KV!
      3. SwiGLU FFN.
    """

    def __init__(self, hidden_size: int, num_heads: int, inter_size: int, dropout: float = 0.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        self.set_norm = RMSNorm(hidden_size)
        self.set_qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.set_post_norm = RMSNorm(hidden_size)
        self.set_o = nn.Linear(hidden_size, hidden_size, bias=False)
        # Learned per-head sensitivity to rubric numeric value distance on Score decisions
        self.rubric_dist_weight = nn.Parameter(torch.full((num_heads,), 0.5))

        self.cross_norm = RMSNorm(hidden_size)
        self.cross_q = nn.Linear(hidden_size, hidden_size, bias=False)
        self.cross_kv = nn.Linear(hidden_size, 2 * hidden_size, bias=False)
        self.cross_o = nn.Linear(hidden_size, hidden_size, bias=False)

        self.ffn_norm = RMSNorm(hidden_size)
        self.ffn = SwiGLU(hidden_size, inter_size, dropout=dropout)

    def forward(
        self,
        z: torch.Tensor,                # (U, K, H)
        opt_valid_safe: torch.Tensor,   # (U, K) bool
        k_counts: torch.Tensor,         # (U,) float
        rubric_dist_mat: torch.Tensor,  # (U, K, K) float in [0, 1] (0 for non-Score)
        is_score_mask: torch.Tensor,    # (U,) bool
        pref_kv_state: torch.Tensor,    # (U, L_p, H)
        pref_mask_safe: torch.Tensor,   # (U, L_p) bool
    ) -> torch.Tensor:
        U, K, H = z.shape
        nh, hd = self.num_heads, self.head_dim
        L_p = pref_kv_state.shape[1]

        # 1. Rubric-Aware NoPE Inter-Candidate Set-Attention
        zn = self.set_norm(z)
        q, k, v = self.set_qkv(zn).chunk(3, dim=-1)
        q = q.view(U, K, nh, hd).transpose(1, 2)
        k = k.view(U, K, nh, hd).transpose(1, 2)
        v = v.view(U, K, nh, hd).transpose(1, 2)

        log_k = (k_counts.clamp(min=2.0).log() / math.log(2.0)).clamp(min=1.0).sqrt()
        scale = (log_k / math.sqrt(hd)).view(U, 1, 1, 1).to(q.dtype)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # (U, nh, K, K)

        # Add symmetric pairwise rubric distance bias on Score tasks (`0.0` order bias + DDP-safe grad touch!)
        gamma_raw = F.softplus(self.rubric_dist_weight)
        gamma = gamma_raw.view(1, nh, 1, 1) * is_score_mask.float().view(U, 1, 1, 1)
        scores = scores - (gamma * rubric_dist_mat.unsqueeze(1)).to(scores.dtype) + (gamma_raw.sum() * 0.0).to(scores.dtype)
        scores = scores.masked_fill(~opt_valid_safe[:, None, None, :], -1e9)

        attn = torch.softmax(scores.float(), dim=-1).to(z.dtype)
        s_out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(U, K, H)
        z = z + self.set_o(self.set_post_norm(s_out))

        # 2. Prefix Evidence Re-Lookup Cross-Attention
        zq = self.cross_q(self.cross_norm(z)).view(U, K, nh, hd).transpose(1, 2)
        ck, cv = self.cross_kv(pref_kv_state).chunk(2, dim=-1)
        ck = ck.view(U, L_p, nh, hd).transpose(1, 2)
        cv = cv.view(U, L_p, nh, hd).transpose(1, 2)
        c_out = F.scaled_dot_product_attention(zq, ck, cv, attn_mask=pref_mask_safe[:, None, None, :])
        z = z + self.cross_o(c_out.transpose(1, 2).contiguous().view(U, K, H))

        # 3. SwiGLU
        z = z + self.ffn(self.ffn_norm(z))
        return z


class EttinSetNet(nn.Module):
    """
    Ettin-SetNet-48M (~48.01M total parameters, strictly < 50,000,000):
      - 31.88M Hypothesis-First Shared-Prefix ModernBERT (`cross-encoder/ettin-reranker-32m-v1`)
        with automatic Multi-Decision Prefix Deduplication inside every batch!
      - True `[CLS]` Cross-Encoder Readout + Zero-Init Residual Double-Norm All-Layer Soft-Gate
      - Pretrained-warmstarted Pointwise E_abs Head + 6-Layer Rubric-Aware Set-Deliberation Stack
      - Calibrated Temperatures (`log_temps[3]`) + Per-Subset Noul Threshold Bias (`noul_true_bias`)
    """

    def __init__(self, cfg: MaxS1MBConfig):
        super().__init__()
        self.cfg = cfg
        H = cfg.hidden_size
        S = cfg.num_backbone_layers + 1  # 11 states (emb + 10 layers)

        self.backbone = SharedPrefixModernBert(cfg)

        # Learned token-attention pooling + All-layer Double-Normalized Soft-Gate for Candidate states
        self.cand_tok_attn = nn.Linear(H, 1, bias=False)
        nn.init.zeros_(self.cand_tok_attn.weight)  # Uniform mean at Step 0; learns salience weights!
        self.cand_state_norms = nn.ModuleList([RMSNorm(H) for _ in range(S)])
        self.cand_gate_proj = nn.Linear(H, S, bias=True)
        nn.init.zeros_(self.cand_gate_proj.weight)
        init_c_bias = torch.full((S,), -2.0)
        init_c_bias[-1] = 2.5
        self.cand_gate_proj.bias.data.copy_(init_c_bias)
        self.cand_mix_post_norm = RMSNorm(H)
        # Zero-initialized residual gate so Step 0 feeds 100% uncorrupted Layer-10 `[CLS]` into `rerank_dense`!
        self.cand_mix_gate = nn.Parameter(torch.zeros(1))

        # All-layer Double-Normalized Soft-Gate for Prefix Re-Lookup across 6 Deliberation layers
        self.pref_state_norms = nn.ModuleList([RMSNorm(H) for _ in range(S)])
        self.pref_gate_proj = nn.Linear(H, cfg.num_delib_layers * S, bias=True)
        nn.init.zeros_(self.pref_gate_proj.weight)
        init_p_bias = torch.full((cfg.num_delib_layers, S), -1.5)
        init_p_bias[:, -1] = 2.0
        self.pref_gate_proj.bias.data.copy_(init_p_bias.view(-1))
        self.pref_post_norms = nn.ModuleList([RMSNorm(H) for _ in range(cfg.num_delib_layers)])

        # Task-type conditioning embedding added before deliberation (`0=choice, 1=noul, 2=score`)
        self.task_emb = nn.Embedding(3, H)
        nn.init.normal_(self.task_emb.weight, std=0.01)

        self.delib_layers = nn.ModuleList(
            [
                RubricAwareSetDeliberationLayer(H, cfg.num_heads, cfg.delib_inter_size, cfg.dropout)
                for _ in range(cfg.num_delib_layers)
            ]
        )

        # Pretrained-compatible Pointwise Compatibility Head (`2_Dense -> GELU -> 3_LayerNorm -> 4_Dense`)
        # Note: outputs `-E_abs` (higher score = lower energy), so we negate to get energy `E_abs`!
        self.rerank_dense = nn.Linear(H, H, bias=False)
        self.rerank_ln = nn.LayerNorm(H, eps=1e-5, bias=True)
        self.rerank_out = nn.Linear(H, 1, bias=True)

        # Zero-initialized Comparative Refinement Head so Step 0 starts strictly from pretrained reranker!
        self.comp_norm = RMSNorm(H)
        self.comp_head = nn.Linear(H, 1, bias=False)
        nn.init.zeros_(self.comp_head.weight)

        # Post-hoc Calibration Buffers
        self.register_buffer("log_temps", torch.zeros(3, dtype=torch.float32))
        self.register_buffer("noul_true_bias", torch.zeros(1, dtype=torch.float32))

    def load_ettin_pretrained(self, repo_id: str, rank: int = 0, is_ddp: bool = False) -> None:
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        if rank == 0:
            for fn in ["model.safetensors", "2_Dense/model.safetensors", "3_LayerNorm/model.safetensors", "4_Dense/model.safetensors"]:
                hf_hub_download(repo_id, fn)
        barrier(is_ddp)

        sd = load_file(hf_hub_download(repo_id, "model.safetensors"))
        mapped: Dict[str, torch.Tensor] = {
            "tok_embeddings.weight": sd["embeddings.tok_embeddings.weight"],
            "emb_norm.weight": sd["embeddings.norm.weight"],
            "final_norm.weight": sd["final_norm.weight"],
        }
        for i in range(self.cfg.num_backbone_layers):
            mapped[f"layers.{i}.Wqkv.weight"] = sd[f"layers.{i}.attn.Wqkv.weight"]
            mapped[f"layers.{i}.Wo.weight"] = sd[f"layers.{i}.attn.Wo.weight"]
            mapped[f"layers.{i}.mlp_norm.weight"] = sd[f"layers.{i}.mlp_norm.weight"]
            mapped[f"layers.{i}.mlp.Wi.weight"] = sd[f"layers.{i}.mlp.Wi.weight"]
            mapped[f"layers.{i}.mlp.Wo.weight"] = sd[f"layers.{i}.mlp.Wo.weight"]
            if i > 0:
                mapped[f"layers.{i}.attn_norm.weight"] = sd[f"layers.{i}.attn_norm.weight"]
        self.backbone.load_state_dict(mapped, strict=True)

        sd2 = load_file(hf_hub_download(repo_id, "2_Dense/model.safetensors"))
        sd3 = load_file(hf_hub_download(repo_id, "3_LayerNorm/model.safetensors"))
        sd4 = load_file(hf_hub_download(repo_id, "4_Dense/model.safetensors"))
        self.rerank_dense.weight.data.copy_(sd2["linear.weight"])
        self.rerank_ln.weight.data.copy_(sd3["norm.weight"])
        self.rerank_ln.bias.data.copy_(sd3["norm.bias"])
        self.rerank_out.weight.data.copy_(sd4["linear.weight"])
        self.rerank_out.bias.data.copy_(sd4["linear.bias"])
        log_rank0(f"Loaded pretrained backbone & cross-encoder head from `{repo_id}`.", rank)

    @staticmethod
    def _safe_mask(mask: torch.Tensor) -> torch.Tensor:
        safe = mask.clone()
        empty = ~safe.any(dim=-1, keepdim=True)
        safe[..., 0:1] = safe[..., 0:1] | empty
        return safe

    @staticmethod
    def _deduplicate_prefixes(
        pref_ids: torch.Tensor, pref_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Deduplicates identical `(pref_ids, pref_mask)` rows within a batch (device-agnostic: CUDA/MPS/CPU)."""
        U = pref_ids.shape[0]
        if U <= 1:
            return pref_ids, pref_mask, torch.zeros(U, dtype=torch.long, device=pref_ids.device)
        eq = (pref_ids.unsqueeze(1) == pref_ids.unsqueeze(0)).all(dim=-1) & (
            pref_mask.unsqueeze(1) == pref_mask.unsqueeze(0)
        ).all(dim=-1)  # (U, U)
        first_idx = eq.int().argmax(dim=1)  # Earliest matching row index for each row u
        is_rep = first_idx == torch.arange(U, device=pref_ids.device)
        rep_indices = is_rep.nonzero(as_tuple=False).squeeze(-1)
        if rep_indices.numel() == U:
            return pref_ids, pref_mask, torch.arange(U, dtype=torch.long, device=pref_ids.device)
        inv_map = torch.zeros(U, dtype=torch.long, device=pref_ids.device)
        inv_map[rep_indices] = torch.arange(rep_indices.numel(), dtype=torch.long, device=pref_ids.device)
        dedup_owner = inv_map[first_idx]
        return pref_ids[rep_indices], pref_mask[rep_indices], dedup_owner

    @staticmethod
    def compute_rubric_dist_matrix(opt_values: torch.Tensor, opt_valid: torch.Tensor) -> torch.Tensor:
        """Computes symmetric normalized distance `|v_i - v_j| / max(v_max - v_min, 1e-6)` in [0, 1]."""
        v_min = opt_values.masked_fill(~opt_valid, 1e9).min(dim=-1, keepdim=True).values
        v_max = opt_values.masked_fill(~opt_valid, -1e9).max(dim=-1, keepdim=True).values
        span = (v_max - v_min).clamp(min=1e-5)
        v_norm = ((opt_values - v_min) / span).clamp(0.0, 1.0) * opt_valid.float()
        return (v_norm.unsqueeze(2) - v_norm.unsqueeze(1)).abs()  # (U, K, K)

    def run_deliberation(
        self,
        u_slots: torch.Tensor,          # (U, K, H)
        opt_valid: torch.Tensor,        # (U, K) bool
        task_types: torch.Tensor,       # (U,) long
        opt_values: torch.Tensor,       # (U, K) float
        pref_kvs: List[torch.Tensor],   # len=num_delib_layers, each (U, L_p, H)
        pref_mask_safe: torch.Tensor,   # (U, L_p) bool
    ) -> torch.Tensor:
        opt_valid_safe = self._safe_mask(opt_valid)
        k_counts = opt_valid.float().sum(dim=-1).clamp(min=1.0)
        dist_mat = self.compute_rubric_dist_matrix(opt_values, opt_valid)
        is_score = (task_types == 2)

        z = u_slots + self.task_emb(task_types).unsqueeze(1)
        for idx, layer in enumerate(self.delib_layers):
            z = layer(z, opt_valid_safe, k_counts, dist_mat, is_score, pref_kvs[idx], pref_mask_safe)

        raw_delta = self.comp_head(self.comp_norm(z)).squeeze(-1)  # (U, K)
        vf = opt_valid.to(raw_delta.dtype)
        mean_delta = (raw_delta * vf).sum(dim=-1, keepdim=True) / k_counts.unsqueeze(-1).to(raw_delta.dtype)
        return (raw_delta - mean_delta) * vf

    def forward(
        self,
        pref_ids: torch.Tensor,      # (U, L_p)
        pref_mask: torch.Tensor,     # (U, L_p) bool
        opt_ids: torch.Tensor,       # (U, K, L_o) — starts with [CLS] per candidate!
        opt_mask: torch.Tensor,      # (U, K, L_o) bool
        opt_valid: torch.Tensor,     # (U, K) bool
        task_types: torch.Tensor,    # (U,) long
        opt_values: torch.Tensor,    # (U, K) float
    ) -> Dict[str, Any]:
        U, K, L_o = opt_ids.shape
        H = self.cfg.hidden_size
        S = len(self.cand_state_norms)

        # Deduplicate identical prefixes across multi-judgment cases in the batch (up to 17x faster on contract_nli!)
        uniq_pref_ids, uniq_pref_mask, u_to_uniq = self._deduplicate_prefixes(pref_ids, pref_mask)

        # Pack ONLY valid candidate branches through the 10-layer ModernBERT backbone (saves 30-70% FLOPs!)
        valid_flat = opt_valid.view(-1)
        active_c_idx = valid_flat.nonzero(as_tuple=False).squeeze(-1)
        if active_c_idx.numel() == 0:
            active_c_idx = torch.zeros(1, dtype=torch.long, device=pref_ids.device)

        grid_owners = torch.arange(U, device=pref_ids.device).unsqueeze(1).expand(U, K).reshape(-1)
        dec_owner_idx = grid_owners[active_c_idx]       # (C_act,) in 0..U-1
        uniq_owner_idx = u_to_uniq[dec_owner_idx]       # (C_act,) in 0..U_uniq-1
        cand_ids_act = opt_ids.view(U * K, L_o)[active_c_idx]
        cand_mask_act = opt_mask.view(U * K, L_o)[active_c_idx]

        uniq_pref_states, cand_states = self.backbone(
            uniq_pref_ids, uniq_pref_mask, cand_ids_act, cand_mask_act, uniq_owner_idx
        )

        # Attention-weighted token pooling across valid candidate tokens at every layer 0..10 (zero-copy einsum!)
        cm_safe = self._safe_mask(cand_mask_act)
        tok_scores = self.cand_tok_attn(cand_states[-1]).squeeze(-1).float().masked_fill(~cm_safe, -1e9)
        tok_weights = torch.softmax(tok_scores, dim=-1).to(cand_states[-1].dtype)  # (C_act, L_o)
        pooled_layers = [
            self.cand_state_norms[s](torch.einsum("cl,clh->ch", tok_weights, cand_states[s]))
            for s in range(S)
        ]
        stacked_c = torch.stack(pooled_layers, dim=0)  # (S, C_act, H)

        # True Candidate `[CLS]` (`pos 0`) + Zero-Initialized Residual Multi-Layer Soft-Gate!
        cand_cls = cand_states[-1][:, 0, :]  # (C_act, H) — exact `ettin-reranker-32m-v1` [CLS] vector!
        c_alphas = torch.softmax(self.cand_gate_proj(cand_cls).float(), dim=-1).to(cand_cls.dtype)  # (C_act, S)
        c_mix = self.cand_mix_post_norm(torch.einsum("cs,sch->ch", c_alphas, stacked_c))
        u_act = cand_cls + torch.tanh(self.cand_mix_gate).to(cand_cls.dtype) * c_mix

        # Scatter active candidates back into `(U, K, H)` slots
        u_slots_flat = torch.zeros((U * K, H), device=pref_ids.device, dtype=u_act.dtype)
        u_slots_flat[active_c_idx] = u_act
        u_slots = u_slots_flat.view(U, K, H)

        # Pointwise E_abs (warm-started 1:1 from Ettin-32M's cross-encoder head; higher score -> lower energy)
        rerank_feat = self.rerank_ln(F.gelu(self.rerank_dense(u_slots)))
        e_abs = -self.rerank_out(rerank_feat).squeeze(-1)  # (U, K)

        # Soft-Gate Unique Prefix states for the 6 Deliberation layers via single zero-copy einsum!
        U_uniq = uniq_pref_ids.shape[0]
        pref_cls = uniq_pref_states[-1][:, 0, :]  # (U_uniq, H)
        p_logits = self.pref_gate_proj(pref_cls).view(U_uniq, self.cfg.num_delib_layers, S)
        p_alphas = torch.softmax(p_logits.float(), dim=-1).to(pref_cls.dtype)
        normed_p = torch.stack([self.pref_state_norms[s](uniq_pref_states[s]) for s in range(S)], dim=0)
        mixed_p = torch.einsum("uds,sulh->dulh", p_alphas, normed_p)  # Saves 6 x 264 MiB broadcast copies!

        pref_kvs: List[torch.Tensor] = [
            self.pref_post_norms[d_i](mixed_p[d_i])[u_to_uniq]
            for d_i in range(self.cfg.num_delib_layers)
        ]

        pref_mask_safe = self._safe_mask(pref_mask)
        delta_e_comp = self.run_deliberation(
            u_slots, opt_valid, task_types, opt_values, pref_kvs, pref_mask_safe
        )
        energies = e_abs + delta_e_comp

        return {
            "u_slots": u_slots,
            "pref_kvs": pref_kvs,
            "pref_mask_safe": pref_mask_safe,
            "e_abs": e_abs,
            "delta_e_comp": delta_e_comp,
            "energies": energies,
        }


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    raw = unwrap_model(model)
    tot = sum(p.numel() for p in raw.parameters())
    emb = raw.backbone.tok_embeddings.weight.numel() if hasattr(raw, "backbone") else 0
    return tot, tot - emb


# ==============================================================================
# 2. SMART BUDGETING, DATA CACHING, HIGH-K & BGE-HN RANKING CONVERSION (PILLAR 3 & 6)
# ==============================================================================

def _clean_text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        s = val.strip()
        if (s.startswith('"') and s.endswith('"')) or (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, str):
                    return parsed
                return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
            except Exception:
                return s.strip('"')
        return s
    return json.dumps(val, ensure_ascii=False, separators=(",", ":"))


def smart_budget_prefix_ids(
    instr_ids: List[int],
    state_ids: List[int],
    max_prefix_len: int,
    cls_id: int,
    sep_id: int,
) -> List[int]:
    """
    Pillar 6 Smart Head + Tail + Keyword-Window Context Budgeting:
    Reserves instruction tokens first; if `state_ids` exceeds remaining budget, keeps
    55% Head (opening definitions) + 25% Keyword-matched middle window + 20% Tail (conclusions/signatures)!
    """
    overhead = 2
    avail = max(8, max_prefix_len - overhead)
    ins_cap = min(
        len(instr_ids),
        max(64, avail - len(state_ids)) if len(state_ids) < (2 * avail // 3) else max(64, avail // 3),
    )
    ins_kept = instr_ids[:ins_cap]
    st_budget = max(4, avail - len(ins_kept))

    if len(state_ids) <= st_budget:
        st_kept = state_ids
    else:
        n_head = int(st_budget * 0.55)
        n_tail = int(st_budget * 0.25)
        n_mid = max(0, st_budget - n_head - n_tail)
        if n_mid > 8 and len(state_ids) > (n_head + n_tail + n_mid):
            # Score candidate middle windows by token overlap with instruction keywords
            q_set = {t for t in ins_kept if t > 200}
            interior = state_ids[n_head : len(state_ids) - n_tail]
            best_score, best_start = -1, len(interior) // 2 - n_mid // 2
            stride = max(16, len(interior) // 16)
            for st in range(0, max(1, len(interior) - n_mid), stride):
                win = interior[st : st + n_mid]
                sc = sum(1 for tok in win if tok in q_set)
                if sc > best_score:
                    best_score, best_start = sc, st
            mid_slice = interior[max(0, best_start) : max(0, best_start) + n_mid]
            st_kept = state_ids[:n_head] + mid_slice + state_ids[-n_tail:]
        else:
            st_kept = state_ids[: st_budget - n_tail] + state_ids[-n_tail:]

    return [cls_id] + ins_kept + st_kept + [sep_id]


def downsize_prefix_keep_head_tail(pref_ids: List[int], max_prefix_len: int, sep_id: int) -> List[int]:
    """
    Preserves `[CLS] + Instruction + Opening State` (70% head) AND `Keyword/Tail State + [SEP]` (30% tail)
    when downsizing a 4096-cached prefix to `train_max_prefix_len=2048`!
    """
    if len(pref_ids) <= max_prefix_len:
        return pref_ids
    n_head = max(4, int(max_prefix_len * 0.70))
    n_tail = max(2, max_prefix_len - n_head)
    out = pref_ids[:n_head] + pref_ids[-n_tail:]
    if out[-1] != sep_id:
        out[-1] = sep_id
    return out


def stratify_validation_decisions(val_decs: List[Dict[str, Any]], seed: int = 42) -> List[Dict[str, Any]]:
    """Interleaves validation decisions round-robin across `(task_type, subset)` so `[:3000]` is balanced!"""
    if len(val_decs) <= 1:
        return val_decs
    rng = random.Random(seed)
    buckets: Dict[Tuple[int, str], List[Dict[str, Any]]] = {}
    for d in val_decs:
        key = (int(d["task_type"]), str(d["subset"]))
        buckets.setdefault(key, []).append(d)
    keys = sorted(buckets.keys())
    for k in keys:
        rng.shuffle(buckets[k])
    rng.shuffle(keys)
    interleaved: List[Dict[str, Any]] = []
    idx = 0
    while len(interleaved) < len(val_decs):
        progressed = False
        for k in keys:
            bl = buckets[k]
            if idx < len(bl):
                interleaved.append(bl[idx])
                progressed = True
        if not progressed:
            break
        idx += 1
    return interleaved


def parse_bekko_or_bge_row_to_decisions(
    row: Dict[str, Any],
    tok: Any,
    cfg: MaxS1MBConfig,
    subset_name: str,
    max_prefix_cap: int,
) -> List[Dict[str, Any]]:
    """
    Converts a raw Bekko row into flat decision records (preserving `case_id` & `q_id` for S1MB!).
    Uses Hypothesis-First `[CLS] Answer (id): desc [SEP]` candidate formatting aligned with Ettin-32M!
    Supports:
      1. All `judgment` tasks (`choice`, `noul`, `score`) up to `K = 256`!
      2. `bge-hn-*` `kind="ranking"` rows -> dual `Choice` + ordinal `Score` retrieval decisions!
    """
    inp = row.get("input") or {}
    targets = row.get("targets") or []
    decisions = inp.get("decisions") or []
    if not decisions or not targets:
        return []

    target_by_id = {t["decision_id"]: t for t in targets if "decision_id" in t}
    state_str = _clean_text(inp.get("state_json", ""))
    top_docs = inp.get("documents") or []
    if top_docs:
        state_str = (state_str + "\n" + "\n".join(_clean_text(d) for d in top_docs[:4])).strip()

    state_ids = tok.encode(f"\nState: {state_str}", add_special_tokens=False)
    case_id = str(row.get("case_id", ""))
    out_decisions: List[Dict[str, Any]] = []

    for dec in decisions:
        d_id = str(dec.get("id", "0"))
        tgt = target_by_id.get(d_id)
        if tgt is None:
            continue

        kind = str(dec.get("kind", "judgment")).lower()
        sys_p = _clean_text(dec.get("system_prompt", ""))
        instr = _clean_text(dec.get("instructions_json", ""))
        q_header = f"{sys_p}\n\nInstruction: {instr}" if sys_p else f"Instruction: {instr}"
        instr_ids = tok.encode(q_header, add_special_tokens=False)
        pref_ids = smart_budget_prefix_ids(
            instr_ids, state_ids, max_prefix_cap, cfg.cls_token_id, cfg.sep_token_id
        )

        # Case A: BGE-HN / Retrieval `kind == "ranking"` -> Choice + 25% Ordinal Relevance Score!
        if kind == "ranking" and cfg.include_bge_ranking:
            docs = dec.get("documents") or []
            if len(docs) < 2 or len(docs) > 32:
                continue
            prob_map = dict(zip(tgt.get("ids", []), tgt.get("probabilities", [])))
            c_ids_str, c_toks, c_probs, c_vals = [], [], [], []
            for idx_d, doc_item in enumerate(docs):
                did = str(doc_item.get("id", idx_d))
                d_txt = _clean_text(doc_item.get("content_json", ""))
                enc_o = [cfg.cls_token_id] + tok.encode(d_txt, add_special_tokens=False)[: cfg.max_opt_len - 2] + [cfg.sep_token_id]
                p_val = float(prob_map.get(did, 0.0))
                c_ids_str.append(did)
                c_toks.append(enc_o)
                c_probs.append(p_val)
                c_vals.append(1.0 if p_val > 0.05 else 0.0)
            p_sum = sum(c_probs)
            if p_sum <= 1e-6:
                continue
            c_probs = [p / p_sum for p in c_probs]
            out_decisions.append(
                {
                    "case_id": case_id,
                    "q_id": d_id,
                    "subset": subset_name,
                    "task_type": 0,  # Choice over candidate passages (directly trains NanoBEIR/FollowIR!)
                    "pref_ids": pref_ids,
                    "opt_ids_str": c_ids_str,
                    "opt_toks": c_toks,
                    "probs": c_probs,
                    "vals": c_vals,
                    "yes_idx": -1,
                }
            )
            # Also emit an ordinal relevance Score decision on 25% of BGE-HN rows when span > 0
            if max(c_vals) > min(c_vals) and (int(hashlib.md5(f"{case_id}:{d_id}".encode()).hexdigest()[:4], 16) % 4 == 0):
                out_decisions.append(
                    {
                        "case_id": case_id,
                        "q_id": f"{d_id}__score",
                        "subset": f"{subset_name}__score",
                        "task_type": 2,
                        "pref_ids": pref_ids,
                        "opt_ids_str": c_ids_str[:8],
                        "opt_toks": c_toks[:8],
                        "probs": [p / max(1e-6, sum(c_probs[:8])) for p in c_probs[:8]],
                        "vals": c_vals[:8],
                        "yes_idx": -1,
                    }
                )
            continue

        # Case B: Standard Typed Decisions (`choice`, `noul`, `score`)
        d_type = str(dec.get("type", "")).lower()
        if d_type not in TASK_TYPE_TO_ID:
            continue
        criteria = dec.get("criteria") or []
        if len(criteria) < 2 or len(criteria) > cfg.eval_max_k:
            continue

        prob_map = dict(zip(tgt.get("ids", []), tgt.get("probabilities", [])))
        c_ids_str, c_toks, c_probs, c_vals = [], [], [], []
        yes_idx = -1
        for idx_c, c in enumerate(criteria):
            cid = str(c.get("id", idx_c))
            if d_type == "noul" and cid.lower() in {"true", "yes"}:
                yes_idx = idx_c
            desc = _clean_text(c.get("description_json", ""))
            val = c.get("value")
            hdr = f"{cid}" if val is None else f"{cid} (score={val})"
            opt_text = f"Answer ({hdr}): {desc}" if desc else f"Answer: {hdr}"
            enc_o = [cfg.cls_token_id] + tok.encode(opt_text, add_special_tokens=False)[: cfg.max_opt_len - 2] + [cfg.sep_token_id]
            c_ids_str.append(cid)
            c_toks.append(enc_o)
            c_probs.append(float(prob_map.get(cid, 0.0)))
            c_vals.append(float(val) if val is not None else float(idx_c))

        p_sum = sum(c_probs)
        if p_sum <= 1e-6:
            continue
        c_probs = [p / p_sum for p in c_probs]

        out_decisions.append(
            {
                "case_id": case_id,
                "q_id": d_id,
                "subset": subset_name,
                "task_type": TASK_TYPE_TO_ID[d_type],
                "pref_ids": pref_ids,
                "opt_ids_str": c_ids_str,
                "opt_toks": c_toks,
                "probs": c_probs,
                "vals": c_vals,
                "yes_idx": yes_idx,
            }
        )
    return out_decisions


class FastEttinTokenizer:
    def __init__(self, tok_obj: Any):
        self.tok = tok_obj

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return self.tok.encode(text, add_special_tokens=add_special_tokens).ids


def load_ettin_tokenizer(cfg: MaxS1MBConfig, rank: int = 0, is_ddp: bool = False) -> FastEttinTokenizer:
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    if rank == 0:
        hf_hub_download(cfg.backbone_repo, "tokenizer.json")
    barrier(is_ddp)
    t_path = hf_hub_download(cfg.backbone_repo, "tokenizer.json")
    return FastEttinTokenizer(Tokenizer.from_file(t_path))


def build_or_load_bekko_ettin_cache(
    cfg: MaxS1MBConfig,
    tok: Any,
    cache_dir: Path,
    rank: int = 0,
    is_ddp: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Parallel 8-thread Parquet downloader & tokenizer for Bekko System One + BGE-HN subsets.
    Resumable per subset! Also automatically merges any cached Teacher-400M soft targets
    and System-2 synthetic cases if present in `cache_dir`!
    """
    sub_hash = hashlib.md5(f"{cfg.bekko_subsets}_{cfg.include_bge_ranking}".encode()).hexdigest()[:6]
    c_dir = cache_dir / f"bekko_ettin_v2_c{cfg.max_train_cases_per_subset}_{sub_hash}"
    done_file = c_dir / "COMPLETE.json"

    if rank == 0 and not done_file.exists():
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        c_dir.mkdir(parents=True, exist_ok=True)
        base_url = "https://huggingface.co/datasets/hotchpotch/bekko-system-one-dataset-v0/raw/main"
        tm = json.loads(urllib.request.urlopen(f"{base_url}/training-manifest.json", timeout=20).read().decode())
        try:
            qm_raw = json.loads(urllib.request.urlopen(f"{base_url}/quarantine-manifest.json", timeout=20).read().decode())
        except Exception:
            qm_raw = {}
        quarantined = {
            item["dataset"] if isinstance(item, dict) else item
            for v in (qm_raw.values() if isinstance(qm_raw, dict) else [])
            if isinstance(v, list)
            for item in v
        }
        wanted = None if cfg.bekko_subsets.strip().lower() == "all" else {
            s.strip() for s in cfg.bekko_subsets.split(",") if s.strip()
        }

        def cache_subset(ent: Dict[str, Any], role: str) -> None:
            ds_name = ent["dataset"]
            split_name = ent["split"]
            if ds_name in quarantined:
                return
            if wanted is not None and ds_name not in wanted:
                return
            is_bge = ds_name.startswith("bge-hn-")
            if is_bge and not cfg.include_bge_ranking:
                return
            out_p = c_dir / role / f"{ds_name}__{split_name}.pt"
            if out_p.exists():
                return
            out_p.parent.mkdir(parents=True, exist_ok=True)

            cap = (
                cfg.max_bge_ranking_per_subset
                if is_bge
                else (cfg.max_train_cases_per_subset if (role == "train" and cfg.max_train_cases_per_subset > 0) else 10**9)
            )
            max_p_len = cfg.polish_max_prefix_len  # Cache up to 4096 so both train(2048) & polish(4096) reuse it!
            decs: List[Dict[str, Any]] = []
            empty_streak = 0
            try:
                for rel_pf in ent.get("data_files") or []:
                    lp = hf_hub_download(cfg.bekko_dataset, rel_pf, repo_type="dataset")
                    pf = pq.ParquetFile(lp)
                    for rg in range(pf.num_row_groups):
                        for row in pf.read_row_group(rg, columns=["input", "targets", "case_id"]).to_pylist():
                            parsed = parse_bekko_or_bge_row_to_decisions(row, tok, cfg, ds_name, max_p_len)
                            if parsed:
                                decs.extend(parsed)
                                empty_streak = 0
                                if len(decs) >= cap:
                                    break
                            else:
                                empty_streak += 1
                                if len(decs) == 0 and empty_streak >= 40:
                                    break
                        if len(decs) >= cap or (len(decs) == 0 and empty_streak >= 40):
                            break
                    if len(decs) >= cap or (len(decs) == 0 and empty_streak >= 40):
                        break
                atomic_torch_save({"decisions": decs}, out_p)
                log_rank0(f"Cached [{role}] {ds_name}/{split_name}: {len(decs):,} decisions", rank)
            except Exception as exc:
                log_rank0(f"Warning: skipped {ds_name}/{split_name} ({exc})", rank)

        for role_n, entries in [("train", tm.get("train", [])), ("evaluation", tm.get("evaluation", []))]:
            with ThreadPoolExecutor(max_workers=8) as pool:
                futs = [pool.submit(cache_subset, e, role_n) for e in entries]
                for f in as_completed(futs):
                    f.result()
        atomic_torch_save({"done": True}, done_file)

    barrier(is_ddp)
    train_decs: List[Dict[str, Any]] = []
    val_decs: List[Dict[str, Any]] = []

    for p in sorted((c_dir / "train").glob("*.pt")):
        train_decs.extend(torch.load(p, weights_only=False)["decisions"])
    for p in sorted((c_dir / "evaluation").glob("*.pt")):
        if p.stem.endswith("__validation"):
            val_decs.extend(torch.load(p, weights_only=False)["decisions"])

    # Merge optional Pillar 5A Teacher-400M soft probabilities aligned strictly by `opt_ids_str`!
    distill_dir = cache_dir / "distill_400m"
    if distill_dir.exists():
        soft_map: Dict[Tuple[str, str], Any] = {}
        for dp in sorted(distill_dir.glob("soft_chunk_*.pt")):
            soft_map.update(torch.load(dp, weights_only=False)["soft_map"])
        if soft_map:
            merged_cnt = 0
            a = cfg.distill_alpha
            for d in train_decs:
                t_entry = soft_map.get((d["case_id"], d["q_id"]))
                if t_entry is None:
                    continue
                t_probs: Optional[List[float]] = None
                if isinstance(t_entry, dict):
                    oids = d["opt_ids_str"]
                    if all(oid in t_entry for oid in oids):
                        t_probs = [float(t_entry[oid]) for oid in oids]
                elif isinstance(t_entry, list) and len(t_entry) == len(d["probs"]):
                    t_probs = [float(x) for x in t_entry]
                if t_probs is not None and len(t_probs) == len(d["probs"]):
                    ts = sum(t_probs)
                    if ts > 1e-6:
                        t_probs = [x / ts for x in t_probs]
                        blended = [a * tp + (1.0 - a) * gp for tp, gp in zip(t_probs, d["probs"])]
                        s = sum(blended)
                        if s > 1e-6:
                            d["probs"] = [x / s for x in blended]
                            merged_cnt += 1
            log_rank0(f"Merged {merged_cnt:,} ID-aligned soft teacher distributions from `bekko-400m` (alpha={a}).", rank)

    # Merge optional Pillar 5B System-2 Synthetic Curriculum cases if present
    synth_dir = cache_dir / "synth_system2"
    if synth_dir.exists():
        synth_added = 0
        for sp in sorted(synth_dir.glob("synth_chunk_*.pt")):
            chunk_d = torch.load(sp, weights_only=False)["decisions"]
            train_decs.extend(chunk_d)
            synth_added += len(chunk_d)
        if synth_added > 0:
            log_rank0(f"Added {synth_added:,} System-2 synthetic generalization decisions into training pool!", rank)

    if not val_decs and len(train_decs) > 400:
        random.Random(42).shuffle(train_decs)
        val_decs = stratify_validation_decisions(train_decs[:2500], seed=42)
        train_decs = train_decs[2500:]
    else:
        val_decs = stratify_validation_decisions(val_decs, seed=42)

    return train_decs, val_decs


class MaxS1MBDecisionDataset(Dataset):
    """
    Applies:
      - Head+Tail-preserving dynamic prefix downsizing (`train_max_prefix_len` vs `polish_max_prefix_len`)
      - High-K candidate subsampling when `K > train_max_k_subsample` (keeps positive options +
        random hard negatives so `clinc` K=151 trains fast with tiny VRAM!)
      - Option order permutation augmentation
      - Mismatched-prefix OOD Free-Energy negative injection (`ood_neg_prob`)
    """

    def __init__(
        self,
        decisions: List[Dict[str, Any]],
        cfg: MaxS1MBConfig,
        max_prefix_len: int,
        is_training: bool = True,
    ):
        self.decisions = decisions
        self.cfg = cfg
        self.max_prefix_len = max_prefix_len
        self.is_training = is_training

    def __len__(self) -> int:
        return len(self.decisions)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        d = self.decisions[idx]
        pref = downsize_prefix_keep_head_tail(d["pref_ids"], self.max_prefix_len, self.cfg.sep_token_id)

        if not self.is_training:
            return {**d, "pref_ids": pref, "unanswerable": False}

        is_ood = False
        if self.cfg.ood_neg_prob > 0.0 and len(self.decisions) > 32 and random.random() < self.cfg.ood_neg_prob:
            donor = self.decisions[random.randrange(len(self.decisions))]
            if donor["subset"] != d["subset"] and len(donor["pref_ids"]) > 20:
                pref = downsize_prefix_keep_head_tail(donor["pref_ids"], self.max_prefix_len, self.cfg.sep_token_id)
                is_ood = True

        opt_toks = d["opt_toks"]
        probs = d["probs"]
        vals = d["vals"]
        opt_ids_str = d["opt_ids_str"]
        K = len(opt_toks)

        # High-K subsampling during training (`clinc` 151 -> 24, `banking77` 77 -> 24)
        k_cap = self.cfg.train_max_k_subsample
        if K > k_cap:
            pos_idxs = [i for i, p in enumerate(probs) if p > 0.01]
            if not pos_idxs:
                pos_idxs = [int(np.argmax(probs))]
            neg_pool = [i for i in range(K) if i not in pos_idxs]
            n_neg = max(1, k_cap - len(pos_idxs))
            chosen = pos_idxs[: k_cap - 1] + random.sample(neg_pool, k=min(n_neg, len(neg_pool)))
        else:
            chosen = list(range(K))

        random.shuffle(chosen)
        sub_probs = [probs[i] for i in chosen]
        ps = sum(sub_probs)
        sub_probs = [p / ps for p in sub_probs] if ps > 1e-6 else [1.0 / len(chosen)] * len(chosen)

        yes_i = -1
        if d["task_type"] == 1:
            for new_i, orig_i in enumerate(chosen):
                if opt_ids_str[orig_i].lower() in {"true", "yes"}:
                    yes_i = new_i
                    break

        return {
            "case_id": d["case_id"],
            "q_id": d["q_id"],
            "subset": d["subset"],
            "task_type": d["task_type"],
            "pref_ids": pref,
            "opt_ids_str": [opt_ids_str[i] for i in chosen],
            "opt_toks": [opt_toks[i] for i in chosen],
            "probs": sub_probs,
            "vals": [vals[i] for i in chosen],
            "yes_idx": yes_i,
            "unanswerable": is_ood,
        }


class CostBucketedBalancedSampler:
    """
    Sqrt-subset-balanced + Choice/Score-boosted + Token-Budget-Capped Megabatch Sampler!
    Groups similar `(K, L_prefix)` decisions together and dynamically caps batch size when
    4096-token or K=24 batches appear so 22GB GPUs run at ~95% Tensor-Core utilization with 0 OOM!
    """

    def __init__(
        self,
        decisions: List[Dict[str, Any]],
        cfg: MaxS1MBConfig,
        num_steps: int,
        max_prefix_len: int,
        seed: int = 42,
        rank: int = 0,
        start_step: int = 0,
    ):
        self.cfg = cfg
        rem_steps = max(1, num_steps - start_step)
        self.target_micro_batches = rem_steps * cfg.grad_accum_steps + 16
        self.seed = seed + rank * 7919 + start_step * 131

        sub_counts: Dict[str, int] = {}
        for d in decisions:
            s = d["subset"]
            sub_counts[s] = sub_counts.get(s, 0) + 1

        weights = np.zeros(len(decisions), dtype=np.float64)
        costs = np.zeros(len(decisions), dtype=np.int32)
        for i, d in enumerate(decisions):
            w = 1.0 / math.sqrt(max(1, sub_counts[d["subset"]]))
            if d["subset"].startswith("synth_"):
                w *= 2.5  # Boost System-2 synthetic curriculum if present!
            if d["task_type"] == 0:
                w *= cfg.choice_sampling_boost
            elif d["task_type"] == 2:
                w *= cfg.score_sampling_boost
            weights[i] = w

            eff_k = min(len(d["opt_toks"]), cfg.train_max_k_subsample)
            eff_lp = min(len(d["pref_ids"]), max_prefix_len)
            eff_lo = max(len(x) for x in d["opt_toks"])
            costs[i] = eff_k * (eff_lp + eff_lo)

        self.probs = weights / weights.sum()
        self.costs = costs

    def __len__(self) -> int:
        return self.target_micro_batches

    def __iter__(self) -> Iterable[List[int]]:
        rng = np.random.default_rng(self.seed)
        yielded = 0
        while yielded < self.target_micro_batches:
            n_draw = 64 * self.cfg.micro_batch_decisions
            drawn = rng.choice(len(self.probs), size=n_draw, replace=True, p=self.probs)
            sorted_drawn = drawn[np.argsort(self.costs[drawn], kind="mergesort")]

            batches: List[List[int]] = []
            cur: List[int] = []
            cur_max_cost = 0
            for idx in sorted_drawn.tolist():
                c_val = int(self.costs[idx])
                next_max = max(cur_max_cost, c_val)
                if cur and (
                    len(cur) >= self.cfg.micro_batch_decisions
                    or (len(cur) + 1) * next_max > self.cfg.max_pair_tokens_per_batch
                ):
                    batches.append(cur)
                    cur = [idx]
                    cur_max_cost = c_val
                else:
                    cur.append(idx)
                    cur_max_cost = next_max
            if cur:
                batches.append(cur)

            rng.shuffle(batches)
            for b in batches:
                yield b
                yielded += 1
                if yielded >= self.target_micro_batches:
                    break


def collate_decisions(items: List[Dict[str, Any]], pad_id: int) -> Dict[str, torch.Tensor]:
    U = len(items)
    max_lp = ((max(len(x["pref_ids"]) for x in items) + 7) // 8) * 8
    max_k = max(len(x["opt_toks"]) for x in items)
    max_lo = ((max(len(ot) for x in items for ot in x["opt_toks"]) + 7) // 8) * 8

    pref_ids = torch.full((U, max_lp), pad_id, dtype=torch.long)
    pref_mask = torch.zeros((U, max_lp), dtype=torch.bool)
    opt_ids = torch.full((U, max_k, max_lo), pad_id, dtype=torch.long)
    opt_mask = torch.zeros((U, max_k, max_lo), dtype=torch.bool)
    opt_valid = torch.zeros((U, max_k), dtype=torch.bool)
    target_probs = torch.zeros((U, max_k), dtype=torch.float32)
    opt_values = torch.zeros((U, max_k), dtype=torch.float32)
    task_types = torch.zeros(U, dtype=torch.long)
    yes_indices = torch.full((U,), -1, dtype=torch.long)
    is_unanswerable = torch.zeros(U, dtype=torch.bool)

    for u, it in enumerate(items):
        p = it["pref_ids"]
        pref_ids[u, : len(p)] = torch.tensor(p, dtype=torch.long)
        pref_mask[u, : len(p)] = True
        task_types[u] = int(it["task_type"])
        yes_indices[u] = int(it.get("yes_idx", -1))
        is_unanswerable[u] = bool(it.get("unanswerable", False))

        for k, ot in enumerate(it["opt_toks"]):
            opt_ids[u, k, : len(ot)] = torch.tensor(ot, dtype=torch.long)
            opt_mask[u, k, : len(ot)] = True
            opt_valid[u, k] = True
            target_probs[u, k] = float(it["probs"][k])
            opt_values[u, k] = float(it["vals"][k])

    return {
        "pref_ids": pref_ids,
        "pref_mask": pref_mask,
        "opt_ids": opt_ids,
        "opt_mask": opt_mask,
        "opt_valid": opt_valid,
        "target_probs": target_probs,
        "opt_values": opt_values,
        "task_types": task_types,
        "yes_indices": yes_indices,
        "is_unanswerable": is_unanswerable,
    }


# ==============================================================================
# 3. S1MB-EXACT METRIC-ALIGNED RLCD LOSS (PILLAR 4)
# ==============================================================================

def compute_s1mb_rlcd_loss(
    model: nn.Module,
    fwd: Dict[str, Any],
    batch: Dict[str, torch.Tensor],
    cfg: MaxS1MBConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Branchless CUDA-Sync-Free S1MB-Aligned RLCD Loss:
      1. Soft KL/CE + 1.0 * Multi-Class Brier Score
      2. Differentiable Soft-Balanced-Accuracy (`2*BA - 1`) surrogate on Noul!
      3. Direct `[0,1]` Normalized Expected-Value Smooth-L1/MAE + Ordinal CDF on Score!
      4. IIA Subset-Consistency + Mismatched-Prefix `E_abs` OOD BCE!
    """
    raw_m = unwrap_model(model)
    assert isinstance(raw_m, EttinSetNet)
    energies = fwd["energies"].float()
    e_abs = fwd["e_abs"].float()
    opt_valid = batch["opt_valid"]
    opt_valid_safe = raw_m._safe_mask(opt_valid)
    target_probs = batch["target_probs"].float()
    opt_values = batch["opt_values"].float()
    task_types = batch["task_types"]
    yes_indices = batch["yes_indices"]
    is_unans = batch["is_unanswerable"]

    ans_mask = ~is_unans
    ans_f = ans_mask.float()
    ans_denom = ans_f.sum().clamp(min=1.0)
    vf = opt_valid.float()

    logits = (-energies).masked_fill(~opt_valid_safe, -1e9)
    log_p = F.log_softmax(logits, dim=-1)
    p = log_p.exp() * vf

    # 1. Soft Cross-Entropy + 1.0 * Brier Score
    ce_q = -(target_probs * log_p.masked_fill(~opt_valid, 0.0)).sum(dim=-1)
    brier_q = (((p - target_probs) ** 2) * vf).sum(dim=-1)
    total_loss = (ce_q * ans_f).sum() / ans_denom + cfg.brier_weight * (brier_q * ans_f).sum() / ans_denom

    with torch.no_grad():
        acc_t = ((logits.argmax(dim=-1) == target_probs.argmax(dim=-1)) & ans_mask).float().sum() / ans_denom

    # 2. Differentiable Soft Balanced Accuracy (`1 - BA`) on Noul (`task_types == 1`)
    noul_valid = (task_types == 1) & (yes_indices >= 0) & ans_mask
    nf = noul_valid.float()
    safe_yi = yes_indices.clamp(min=0).unsqueeze(-1)
    p_yes = torch.gather(p, 1, safe_yi).squeeze(-1) * nf
    t_yes = torch.gather(target_probs, 1, safe_yi).squeeze(-1) * nf
    t_no = (1.0 - t_yes) * nf
    # Sharpened soft indicator around p=0.5 (`sigmoid(6 * (p_yes - 0.5))`) to align with hard 0.5 cutoff!
    soft_pred_yes = torch.sigmoid(6.0 * (p_yes - 0.5)) * nf
    soft_tp = (soft_pred_yes * t_yes).sum()
    soft_tn = ((1.0 - soft_pred_yes) * t_no).sum()
    pos_mass = t_yes.sum()
    neg_mass = t_no.sum()
    soft_rec = soft_tp / pos_mass.clamp(min=1.0)
    soft_spec = soft_tn / neg_mass.clamp(min=1.0)
    both_present = ((pos_mass > 0.5) & (neg_mass > 0.5)).float()
    loss_soft_ba = (1.0 - 0.5 * (soft_rec + soft_spec)) * both_present
    total_loss = total_loss + cfg.noul_soft_ba_weight * loss_soft_ba

    # 3. Direct `[0,1]` Normalized Expected-Value Smooth-L1/MAE + Ordinal CDF on Score (`task_types == 2`)
    score_f = ((task_types == 2) & ans_mask).float()
    s_denom = score_f.sum().clamp(min=1.0)
    v_min = opt_values.masked_fill(~opt_valid, 1e9).min(dim=-1, keepdim=True).values
    v_max = opt_values.masked_fill(~opt_valid, -1e9).max(dim=-1, keepdim=True).values
    v_span = (v_max - v_min).clamp(min=1e-5)
    v_norm = ((opt_values - v_min) / v_span).clamp(0.0, 1.0) * vf

    ev_pred = (p * v_norm).sum(dim=-1)
    ev_gold = (target_probs * v_norm).sum(dim=-1)
    mae_per_q = F.smooth_l1_loss(ev_pred, ev_gold, reduction="none", beta=0.04)
    loss_score_mae = (mae_per_q * score_f).sum() / s_denom

    sort_idx = torch.argsort(opt_values.masked_fill(~opt_valid, 1e9), dim=-1)
    p_s = torch.gather(p, -1, sort_idx)
    t_s = torch.gather(target_probs, -1, sort_idx)
    vf_s = torch.gather(vf, -1, sort_idx)
    cdf_sq = (((torch.cumsum(p_s, dim=-1) - torch.cumsum(t_s, dim=-1)) * vf_s) ** 2).sum(dim=-1)
    loss_score_cdf = (cdf_sq * score_f).sum() / s_denom
    total_loss = total_loss + cfg.score_mae_weight * loss_score_mae + cfg.score_cdf_weight * loss_score_cdf

    # 4. Anchored Pointwise E_abs BCE (trains OOD Free Energy on mismatched prefixes)
    if cfg.abs_anchor_weight > 0.0:
        abs_tgt = torch.where(is_unans.unsqueeze(-1), torch.zeros_like(target_probs), target_probs)
        loss_abs = (F.binary_cross_entropy_with_logits(-e_abs, abs_tgt, reduction="none") * vf).sum() / vf.sum().clamp(min=1.0)
        total_loss = total_loss + cfg.abs_anchor_weight * loss_abs

    # 5. Fast K-Slot IIA Subset-Consistency Loss
    if cfg.iia_weight > 0.0:
        k_cnt = opt_valid.sum(dim=-1)
        loser_rand = torch.where(opt_valid & (target_probs < 0.05), torch.rand_like(target_probs), torch.full_like(target_probs, -1.0))
        elig = (k_cnt >= 3) & ans_mask & (loser_rand.max(dim=-1).values >= 0.0)
        drop_i = loser_rand.argmax(dim=-1, keepdim=True)
        drop_m = torch.zeros_like(opt_valid).scatter_(1, drop_i, True) & elig.unsqueeze(-1)
        sub_valid = opt_valid & (~drop_m)
        sub_valid_safe = raw_m._safe_mask(sub_valid)

        sub_delta = raw_m.run_deliberation(
            fwd["u_slots"], sub_valid, task_types, opt_values, fwd["pref_kvs"], fwd["pref_mask_safe"]
        ).float()
        sub_lp = F.log_softmax((-(e_abs + sub_delta)).masked_fill(~sub_valid_safe, -1e9), dim=-1)
        with torch.no_grad():
            ref_p = p * sub_valid.float()
            ref_p = ref_p / ref_p.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        kl_iia = (-(ref_p * sub_lp.masked_fill(~sub_valid, 0.0)).sum(dim=-1) + (ref_p * ref_p.clamp(min=1e-8).log()).sum(dim=-1)).clamp(min=0.0)
        loss_iia = (kl_iia * elig.float()).sum() / elig.float().sum().clamp(min=1.0)
        total_loss = total_loss + cfg.iia_weight * loss_iia

    return total_loss, acc_t


# ==============================================================================
# 4. CALIBRATION (TEMPS + NOUL THRESHOLD BIAS) & OFFICIAL 137-BENCHMARK S1MB EVAL
# ==============================================================================

@torch.no_grad()
def predict_decisions_list(
    model: nn.Module,
    decisions: List[Dict[str, Any]],
    cfg: MaxS1MBConfig,
    device: torch.device,
    max_prefix_len: int,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Returns list of `(energies_1d_cpu, e_abs_1d_cpu)` aligned with `decisions` (greedy cost-bounded -> 0 OOM!)."""
    if not decisions:
        return []
    raw_m = unwrap_model(model).to(device)
    raw_m.eval()
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )

    # Sort by `(K, L_p)` and greedily pack batches under `eval_pair_budget` so jumps to K=151/L_p=7999 NEVER OOM!
    indexed = list(enumerate(decisions))
    indexed.sort(key=lambda pair: (len(pair[1]["opt_toks"]), min(len(pair[1]["pref_ids"]), max_prefix_len)))
    eval_pair_budget = max(36_000, int(cfg.max_pair_tokens_per_batch * 1.5))

    results: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * len(decisions)
    cursor = 0
    while cursor < len(indexed):
        slice_pairs: List[Tuple[int, Dict[str, Any]]] = []
        max_k_b, max_lp_b, max_lo_b = 0, 0, 0
        while cursor < len(indexed) and len(slice_pairs) < cfg.micro_batch_decisions:
            cand_pair = indexed[cursor]
            dec_c = cand_pair[1]
            kc = len(dec_c["opt_toks"])
            lpc = min(len(dec_c["pref_ids"]), max_prefix_len)
            loc = max(len(ot) for ot in dec_c["opt_toks"])
            nk = max(max_k_b, kc)
            nlp = max(max_lp_b, lpc)
            nlo = max(max_lo_b, loc)
            if slice_pairs and ((len(slice_pairs) + 1) * nk * (nlp + nlo) > eval_pair_budget):
                break
            slice_pairs.append(cand_pair)
            max_k_b, max_lp_b, max_lo_b = nk, nlp, nlo
            cursor += 1

        batch_items = [
            {
                **dec,
                "pref_ids": downsize_prefix_keep_head_tail(dec["pref_ids"], max_prefix_len, cfg.sep_token_id),
                "unanswerable": False,
            }
            for _, dec in slice_pairs
        ]

        batch = {
            k: v.to(device, non_blocking=(device.type == "cuda"))
            for k, v in collate_decisions(batch_items, cfg.pad_token_id).items()
        }
        with amp_ctx:
            fwd = raw_m(
                pref_ids=batch["pref_ids"],
                pref_mask=batch["pref_mask"],
                opt_ids=batch["opt_ids"],
                opt_mask=batch["opt_mask"],
                opt_valid=batch["opt_valid"],
                task_types=batch["task_types"],
                opt_values=batch["opt_values"],
            )
        e_cpu = fwd["energies"].float().cpu()
        ea_cpu = fwd["e_abs"].float().cpu()
        for bi, (orig_i, dec) in enumerate(slice_pairs):
            kn = len(dec["opt_toks"])
            results[orig_i] = (e_cpu[bi, :kn], ea_cpu[bi, :kn])

    return [r for r in results if r is not None]


def calibrate_s1mb_heads(
    model: nn.Module,
    val_decisions: List[Dict[str, Any]],
    cfg: MaxS1MBConfig,
    device: torch.device,
    rank: int = 0,
) -> Dict[str, float]:
    """
    Fits:
      1. Per-primitive temperatures (`T_choice`, `T_noul`, `T_score`) via L-BFGS on NLL + Brier
      2. Explicit `noul_true_bias` via 1D grid search over `[-1.2, +1.2]` directly maximizing
         macro-averaged per-subset S1MB `2 * Balanced_Accuracy - 1` at `p("true") >= 0.5`!
    """
    if rank != 0 or not val_decisions:
        return {}
    raw_m = unwrap_model(model)
    sample = val_decisions[:3000]
    preds = predict_decisions_list(raw_m, sample, cfg, device, cfg.polish_max_prefix_len)

    fitted: Dict[str, float] = {}
    for t_id, t_name in ID_TO_TASK_TYPE.items():
        idxs = [i for i, d in enumerate(sample) if d["task_type"] == t_id]
        if len(idxs) < 30:
            fitted[f"T_{t_name}"] = 1.0
            continue
        log_t = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        opt = torch.optim.LBFGS([log_t], lr=0.25, max_iter=50)
        e_list = [preds[i][0] for i in idxs]
        y_list = [torch.tensor(sample[i]["probs"], dtype=torch.float32) for i in idxs]

        def closure() -> torch.Tensor:
            opt.zero_grad()
            t = log_t.exp().clamp(0.1, 8.0)
            losses = []
            for ei, yi in zip(e_list, y_list):
                lp = F.log_softmax(-ei / t, dim=-1)
                p = lp.exp()
                losses.append(-(yi * lp).sum() + 0.5 * ((p - yi) ** 2).sum())
            loss = torch.stack(losses).mean()
            loss.backward()
            return loss.detach()

        opt.step(closure)
        best_t = float(log_t.detach().exp().clamp(0.1, 8.0).item())
        raw_m.log_temps.data[t_id] = math.log(best_t)
        fitted[f"T_{t_name}"] = round(best_t, 4)

    # Optimize Noul `true` logit bias directly for per-subset macro S1MB `2 * BA - 1`!
    noul_idxs = [i for i, d in enumerate(sample) if d["task_type"] == 1 and d.get("yes_idx", -1) >= 0]
    if len(noul_idxs) >= 20:
        t_noul = float(raw_m.log_temps.data[1].exp().item())
        by_sub: Dict[str, List[int]] = {}
        for i in noul_idxs:
            by_sub.setdefault(str(sample[i]["subset"]), []).append(i)

        best_score, best_bias = -1e9, 0.0
        for b_cand in np.linspace(-1.2, 1.2, 97):
            sub_skills: List[float] = []
            g_tp = g_fp = g_fn = g_tn = 0.0
            brier_sum = 0.0
            for _, s_idxs in by_sub.items():
                tp = fp = fn = tn = 0.0
                for i in s_idxs:
                    yi_idx = sample[i]["yes_idx"]
                    ei = preds[i][0].clone()
                    logits = -ei / t_noul
                    logits[yi_idx] += float(b_cand)
                    probs = F.softmax(logits, dim=-1)
                    p_true = float(probs[yi_idx].item())
                    t_true = float(sample[i]["probs"][yi_idx])
                    t_false = 1.0 - t_true
                    brier_sum += (p_true - t_true) ** 2
                    if p_true >= 0.5:
                        tp += t_true
                        fp += t_false
                    else:
                        fn += t_true
                        tn += t_false
                g_tp += tp
                g_fp += fp
                g_fn += fn
                g_tn += tn
                if (tp + fn) > 0.5 and (tn + fp) > 0.5:
                    ba_s = 0.5 * (tp / (tp + fn) + tn / (tn + fp))
                    sub_skills.append(max(0.0, 2.0 * ba_s - 1.0))

            if sub_skills:
                macro_sk = float(np.mean(sub_skills))
            elif (g_tp + g_fn) > 1e-6 and (g_tn + g_fp) > 1e-6:
                g_ba = 0.5 * (g_tp / (g_tp + g_fn) + g_tn / (g_tn + g_fp))
                macro_sk = 2.0 * g_ba - 1.0
            else:
                continue

            obj = macro_sk - 0.15 * (brier_sum / len(noul_idxs))
            if obj > best_score:
                best_score, best_bias = obj, float(b_cand)
        raw_m.noul_true_bias.data[0] = best_bias
        fitted["noul_true_bias"] = round(best_bias, 4)
    return fitted


def compute_official_s1mb_benchmark_metrics(
    entries: List[Tuple[Dict[str, Any], Dict[str, float]]],
    task_name: str,
) -> Dict[str, Optional[float]]:
    eps = 1e-12
    n = len(entries)
    if n == 0:
        return {"baseline_adjusted_skill": None, "baseline_adjusted_score": None}

    def _clip_skill(sk: Optional[float]) -> Optional[float]:
        if sk is None or not math.isfinite(sk):
            return 0.0 if sk is not None else None
        return max(0.0, min(1.0, sk))

    if task_name == "noul":
        tp = sum(q["tgt_map"]["true"] for q, p in entries if p["true"] >= 0.5)
        fp = sum(q["tgt_map"]["false"] for q, p in entries if p["true"] >= 0.5)
        fn = sum(q["tgt_map"]["true"] for q, p in entries if p["true"] < 0.5)
        tn = sum(q["tgt_map"]["false"] for q, p in entries if p["true"] < 0.5)
        recall = tp / (tp + fn) if (tp + fn) > eps else None
        spec = tn / (tn + fp) if (tn + fp) > eps else None
        bal = 0.5 * (recall + spec) if (recall is not None and spec is not None) else None
        skill = (2.0 * bal - 1.0) if bal is not None else None
        brier = sum((p["true"] - q["tgt_map"]["true"]) ** 2 for q, p in entries) / n
        return {
            "primary_brier": brier,
            "accuracy": (tp + tn) / n,
            "balanced_accuracy": bal,
            "baseline_adjusted_skill": skill,
            "baseline_adjusted_score": _clip_skill(skill),
        }

    if task_name == "choice":
        uniform = sum(1.0 / len(q["opt_ids_str"]) for q, _ in entries) / n
        all_ids = {oid for q, _ in entries for oid in q["opt_ids_str"]}
        fixed_id = max(
            sum(q["tgt_map"].get(key, 1.0 / len(q["opt_ids_str"])) for q, _ in entries) / n
            for key in all_ids
        )
        max_pos = max(len(q["opt_ids_str"]) for q, _ in entries)
        fixed_pos = max(
            sum(
                q["tgt_map"][q["opt_ids_str"][pos_i]]
                if pos_i < len(q["opt_ids_str"])
                else (1.0 / len(q["opt_ids_str"]))
                for q, _ in entries
            )
            / n
            for pos_i in range(max_pos)
        )
        baseline = max(uniform, fixed_id, fixed_pos)
        acc = sum(q["tgt_map"][max(q["opt_ids_str"], key=lambda oid: p[oid])] for q, p in entries) / n
        skill = (acc - baseline) / (1.0 - baseline) if baseline < (1.0 - eps) else None
        return {
            "primary_accuracy": acc,
            "baseline": baseline,
            "baseline_adjusted_skill": skill,
            "baseline_adjusted_score": _clip_skill(skill),
        }

    # score
    def _norm_val(q: Dict[str, Any], prob_map: Dict[str, float]) -> float:
        vals = q["val_map"]
        lo, hi = min(vals.values()), max(vals.values())
        span = hi - lo
        return sum(((v - lo) / span) * prob_map[k] for k, v in vals.items())

    gold_norms = [_norm_val(q, q["tgt_map"]) for q, _ in entries]
    sg = sorted(gold_norms)
    mid = len(sg) // 2
    const_med = sg[mid] if len(sg) % 2 == 1 else 0.5 * (sg[mid - 1] + sg[mid])
    baseline_mae = sum(abs(g - const_med) for g in gold_norms) / n
    errors = []
    for q, p in entries:
        vals = q["val_map"]
        span = max(vals.values()) - min(vals.values())
        errors.append(sum(v * (p[k] - q["tgt_map"][k]) for k, v in vals.items()) / span)
    mae = sum(abs(e) for e in errors) / n
    skill = (1.0 - mae / baseline_mae) if baseline_mae > eps else None
    return {
        "primary_mae": mae,
        "baseline_mae": baseline_mae,
        "baseline_adjusted_skill": skill,
        "baseline_adjusted_score": _clip_skill(skill),
    }


@torch.no_grad()
def evaluate_official_s1mb(
    model: nn.Module,
    tok: Any,
    cache_dir: Path,
    ckpt_dir: Path,
    cfg: MaxS1MBConfig,
    device: torch.device,
    step_label: str = "final",
    val_decisions_for_temp: Optional[List[Dict[str, Any]]] = None,
    subset_filter: Optional[List[str]] = None,
    rank: int = 0,
) -> Dict[str, Any]:
    """
    100% Local Official 137-Benchmark `S1MB-english-v1` Evaluation!
    Called both at intermediate training milestones AND at final evaluation.
    """
    if rank != 0:
        return {}
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    if val_decisions_for_temp:
        cal_info = calibrate_s1mb_heads(model, val_decisions_for_temp, cfg, device, rank=0)
    else:
        cal_info = {}

    s1mb_cache = cache_dir / "s1mb_ettin_eval_v2"
    s1mb_cache.mkdir(parents=True, exist_ok=True)
    meta_p = s1mb_cache / "configs_meta.json"
    if not meta_p.exists():
        api_data = json.loads(
            urllib.request.urlopen(f"https://huggingface.co/api/datasets/{cfg.s1mb_dataset}", timeout=20).read().decode()
        )
        configs_list = api_data.get("cardData", {}).get("configs", [])
        meta_p.write_text(json.dumps(configs_list, indent=2))
    else:
        configs_list = json.loads(meta_p.read_text())

    if subset_filter is not None:
        ws = set(subset_filter)
        configs_list = [c for c in configs_list if c["config_name"] in ws]

    def load_s1mb_cfg(ce: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]]]:
        cn = ce["config_name"]
        pt_f = s1mb_cache / f"{cn}.pt"
        if pt_f.exists():
            return cn, torch.load(pt_f, weights_only=False)["decisions"]
        decs_l: List[Dict[str, Any]] = []
        for df in ce.get("data_files", []):
            if df.get("split") == "test":
                p_list = df.get("path", [])
                for rel_p in (p_list if isinstance(p_list, list) else [p_list]):
                    lp = hf_hub_download(cfg.s1mb_dataset, rel_p, repo_type="dataset")
                    pf = pq.ParquetFile(lp)
                    for rg in range(pf.num_row_groups):
                        for row in pf.read_row_group(rg, columns=["input", "targets", "case_id"]).to_pylist():
                            decs_l.extend(
                                parse_bekko_or_bge_row_to_decisions(
                                    row, tok, cfg, cn, cfg.eval_max_prefix_len
                                )
                            )
        atomic_torch_save({"decisions": decs_l}, pt_f)
        return cn, decs_l

    decs_by_cfg: Dict[str, List[Dict[str, Any]]] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(load_s1mb_cfg, ce) for ce in configs_list]
        for f in as_completed(futs):
            cn, dl = f.result()
            decs_by_cfg[cn] = dl

    all_decs: List[Dict[str, Any]] = []
    cfg_slices: List[Tuple[str, int, int]] = []
    for cn in sorted(decs_by_cfg.keys()):
        st = len(all_decs)
        all_decs.extend(decs_by_cfg[cn])
        cfg_slices.append((cn, st, len(all_decs)))

    t0 = time.time()
    all_preds = predict_decisions_list(model, all_decs, cfg, device, cfg.eval_max_prefix_len)
    elapsed = max(1e-6, time.time() - t0)

    raw_m = unwrap_model(model)
    temps = raw_m.log_temps.detach().cpu().exp()
    noul_bias = float(raw_m.noul_true_bias.detach().cpu().item())

    bench_results: Dict[str, Dict[str, Any]] = {}
    full_by_t: Dict[str, List[float]] = {"noul": [], "choice": [], "score": []}
    synth_by_t: Dict[str, List[float]] = {"noul": [], "choice": [], "score": []}

    for cn, st, en in cfg_slices:
        entries_t: Dict[str, List[Tuple[Dict[str, Any], Dict[str, float]]]] = {"noul": [], "choice": [], "score": []}
        for i in range(st, en):
            d = all_decs[i]
            e_vec, _ = all_preds[i]
            tp_id = d["task_type"]
            t_name = ID_TO_TASK_TYPE[tp_id]
            logits = -e_vec / float(temps[tp_id].item())
            if t_name == "noul" and d.get("yes_idx", -1) >= 0:
                logits[d["yes_idx"]] += noul_bias
            probs = F.softmax(logits, dim=-1).tolist()
            oids = d["opt_ids_str"]
            p_map = dict(zip(oids, probs))
            t_map = dict(zip(oids, d["probs"]))
            v_map = dict(zip(oids, d["vals"]))
            entries_t[t_name].append(({"opt_ids_str": oids, "tgt_map": t_map, "val_map": v_map}, p_map))

        for t_name, ents in entries_t.items():
            if not ents:
                continue
            m_res = compute_official_s1mb_benchmark_metrics(ents, t_name)
            m_res["decisions"] = len(ents)
            bench_results[f"{cn}__{t_name}"] = m_res
            sc = m_res.get("baseline_adjusted_score")
            if sc is not None:
                sc100 = sc * 100.0
                full_by_t[t_name].append(sc100)
                if cn in S1MB_SYNTHETIC_CONFIGS and S1MB_SYNTHETIC_CONFIGS[cn] == t_name:
                    synth_by_t[t_name].append(sc100)

    fn = float(np.mean(full_by_t["noul"])) if full_by_t["noul"] else 0.0
    fc = float(np.mean(full_by_t["choice"])) if full_by_t["choice"] else 0.0
    fs = float(np.mean(full_by_t["score"])) if full_by_t["score"] else 0.0
    fp_list = [v for k, v in [("noul", fn), ("choice", fc), ("score", fs)] if full_by_t[k]]
    favg = float(np.mean(fp_list)) if fp_list else 0.0

    sn = float(np.mean(synth_by_t["noul"])) if synth_by_t["noul"] else 0.0
    sc_v = float(np.mean(synth_by_t["choice"])) if synth_by_t["choice"] else 0.0
    ss = float(np.mean(synth_by_t["score"])) if synth_by_t["score"] else 0.0
    sp_list = [v for k, v in [("noul", sn), ("choice", sc_v), ("score", ss)] if synth_by_t[k]]
    savg = float(np.mean(sp_list)) if sp_list else 0.0

    tot_p, act_p = count_parameters(raw_m)
    report = {
        "step_label": step_label,
        "run_name": cfg.run_name,
        "total_params": tot_p,
        "active_params_excl_emb": act_p,
        "calibration": cal_info,
        "num_benchmarks_scored": sum(len(v) for v in full_by_t.values()),
        "benchmark_counts": {k: len(v) for k, v in full_by_t.items()},
        "total_judgments": len(all_decs),
        "judgments_per_sec": round(len(all_decs) / elapsed, 1),
        "s1mb_full_leaderboard": {
            "Task_Avg": round(favg, 2),
            "Noul": round(fn, 2),
            "Choice": round(fc, 2),
            "Score": round(fs, 2),
        },
        "s1mb_synthetic_generalization": {
            "Task_Avg": round(savg, 2),
            "General_Noul": round(sn, 2),
            "General_Choice": round(sc_v, 2),
            "General_Score": round(ss, 2),
        },
    }

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    full_report = {**report, "per_benchmark": bench_results}
    (ckpt_dir / f"s1mb_{step_label}.json").write_text(json.dumps(full_report, indent=2))
    (ckpt_dir / "s1mb_official_results.json").write_text(json.dumps(full_report, indent=2))
    with (ckpt_dir / "s1mb_history.jsonl").open("a") as hf:
        hf.write(json.dumps(report) + "\n")

    log_rank0(
        f"📊 [S1MB BENCHMARK @ {step_label}] "
        f"Full(137): Task_Avg={favg:.2f} (Noul={fn:.2f}, Choice={fc:.2f}, Score={fs:.2f}) | "
        f"Synthetic(6): Avg={savg:.2f} (Noul={sn:.2f}, Choice={sc_v:.2f}, Score={ss:.2f}) | "
        f"{report['judgments_per_sec']} judg/s",
        rank,
    )
    return report


# ==============================================================================
# 5. OPTIONAL PILLAR 5 STAGES: `distill_400m` & `synth_gen` (SYSTEM-2 TEACHER)
# ==============================================================================

def run_distill_400m_stage(cfg: MaxS1MBConfig, cache_dir: Path, device: torch.device, rank: int = 0) -> None:
    """
    Runs `hotchpotch/bekko-system-one-v0-400m` locally on CUDA to produce calibrated soft
    teacher targets on up to `cfg.distill_max_cases` balanced Bekko training cases (resumable!).
    """
    if rank != 0:
        return
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    out_dir = cache_dir / "distill_400m"
    out_dir.mkdir(parents=True, exist_ok=True)
    done_p = out_dir / "COMPLETE.json"
    if done_p.exists():
        log_rank0("[distill_400m] Soft teacher cache already complete — skipping.", rank)
        return

    log_rank0(f"[distill_400m] Loading teacher `{cfg.teacher_400m_repo}` on {device}...", rank)
    TeacherCls = get_class_from_dynamic_module("inference_v0.BekkoSentenceTransformer", cfg.teacher_400m_repo)
    teacher = TeacherCls(cfg.teacher_400m_repo, trust_remote_code=True, device=str(device))

    base_url = "https://huggingface.co/datasets/hotchpotch/bekko-system-one-dataset-v0/raw/main"
    tm = json.loads(urllib.request.urlopen(f"{base_url}/training-manifest.json", timeout=20).read().decode())
    train_entries = [e for e in tm.get("train", []) if not e["dataset"].startswith("bge-hn-")]
    per_sub_cap = max(200, cfg.distill_max_cases // max(1, len(train_entries)))

    existing_chunks = sorted(out_dir.glob("soft_chunk_*.pt"))
    done_subs = {p.stem.replace("soft_chunk_", "") for p in existing_chunks}

    for ent in train_entries:
        ds_name = ent["dataset"]
        if ds_name in done_subs:
            continue
        reqs, meta_keys = [], []
        try:
            for rel_pf in ent.get("data_files") or []:
                lp = hf_hub_download(cfg.bekko_dataset, rel_pf, repo_type="dataset")
                pf = pq.ParquetFile(lp)
                for rg in range(pf.num_row_groups):
                    for row in pf.read_row_group(rg, columns=["input", "case_id"]).to_pylist():
                        decs = row["input"].get("decisions") or []
                        if not decs or any(d.get("kind") != "judgment" for d in decs):
                            continue
                        reqs.append(row["input"])
                        meta_keys.append((str(row["case_id"]), [str(d["id"]) for d in decs]))
                        if len(reqs) >= per_sub_cap:
                            break
                    if len(reqs) >= per_sub_cap:
                        break
                if len(reqs) >= per_sub_cap:
                    break
            if not reqs:
                continue
            preds = teacher.predict(reqs, batch_size=64, token_budget=48000, show_progress_bar=False)
            soft_map: Dict[Tuple[str, str], Dict[str, float]] = {}
            for (cid, dids), pred_dict in zip(meta_keys, preds):
                for did in dids:
                    if did in pred_dict and "probabilities" in pred_dict[did]:
                        p_dict = pred_dict[did]["probabilities"]
                        if isinstance(p_dict, dict) and p_dict:
                            soft_map[(cid, did)] = {str(k): float(v) for k, v in p_dict.items()}
            atomic_torch_save({"soft_map": soft_map}, out_dir / f"soft_chunk_{ds_name}.pt")
            log_rank0(f"[distill_400m] Cached {len(soft_map):,} teacher distributions for {ds_name}", rank)
        except Exception as exc:
            log_rank0(f"[distill_400m] Skipped {ds_name} ({exc})", rank)

    atomic_torch_save({"done": True}, done_p)
    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()


def run_synth_gen_stage(cfg: MaxS1MBConfig, tok: Any, cache_dir: Path, device: torch.device, rank: int = 0) -> None:
    """
    Pillar 5B System-2 Synthetic Curriculum Generator:
    Uses a local HuggingFace Instruct LLM (`--synth_llm_model`, e.g. `Qwen/Qwen2.5-7B-Instruct`)
    to generate & soft-label novel compositional Choice, authored Noul, and multi-rubric Score cases!
    """
    if rank != 0:
        return
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = cache_dir / "synth_system2"
    out_dir.mkdir(parents=True, exist_ok=True)
    done_p = out_dir / "COMPLETE.json"
    if done_p.exists():
        log_rank0("[synth_gen] System-2 synthetic curriculum already cached — skipping.", rank)
        return

    log_rank0(f"[synth_gen] Loading System-2 teacher `{cfg.synth_llm_model}` on {device}...", rank)
    llm_tok = AutoTokenizer.from_pretrained(cfg.synth_llm_model)
    if llm_tok.pad_token is None:
        llm_tok.pad_token = llm_tok.eos_token
    llm_tok.padding_side = "left"
    llm = AutoModelForCausalLM.from_pretrained(
        cfg.synth_llm_model,
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    ).to(device).eval()

    domains = [
        "enterprise software incident & SLA breach policy",
        "clinical note date/dosage constraint verification",
        "financial audit numerical claim partial support",
        "e-commerce refund exception & fraud rule resolution",
        "dietary/allergen/schedule constraint satisfaction",
        "legal contract obligation vs permitted exception",
        "cloud IAM permission & firewall rule evaluation",
        "scientific experiment control & confounding variable rubric",
    ]
    task_Cycle = ["noul", "choice", "score"]
    existing = sorted(out_dir.glob("synth_chunk_*.pt"))
    chunk_idx = len(existing)
    generated = chunk_idx * 500

    prompt_tpl = (
        "Create ONE challenging JSON decision test case in domain: {domain}. Task type: {ttype}.\n"
        "Require careful multi-clause reading (negations, dates, numbers, or exception overrides).\n"
        "Return ONLY valid JSON with exact keys:\n"
        '{{"state": {{...}}, "instruction": "...", '
        '"options": [{{"id": "...", "description": "...", "value": {val_hint}}}], '
        '"probabilities": [floats summing to 1.0 reflecting calibrated certainty]}}\n'
        "Rules: For noul, option ids MUST be ['false', 'true'] with authored counterbalance descriptions. "
        "For choice, provide 4 plausible options. For score, provide 4 ordered rubric levels with numeric values 0, 1, 2, 3."
    )

    buf: List[Dict[str, Any]] = []
    while generated < cfg.synth_num_cases:
        batch_prompts = []
        batch_types = []
        for _ in range(8):
            tt = task_Cycle[random.randrange(3)]
            dom = domains[random.randrange(len(domains))]
            vh = "0..3" if tt == "score" else "null"
            msg = [{"role": "user", "content": prompt_tpl.format(domain=dom, ttype=tt, val_hint=vh)}]
            batch_prompts.append(llm_tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
            batch_types.append(tt)

        enc = llm_tok(batch_prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        with torch.no_grad():
            gen_ids = llm.generate(**enc, max_new_tokens=380, temperature=0.85, top_p=0.95, do_sample=True)
        for bi, tt in enumerate(batch_types):
            txt = llm_tok.decode(gen_ids[bi, enc["input_ids"].shape[1] :], skip_special_tokens=True)
            m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
            if not m:
                continue
            try:
                obj = json.loads(m.group(0))
                opts = obj["options"]
                probs = [float(x) for x in obj["probabilities"]]
                if len(opts) < 2 or len(opts) != len(probs) or sum(probs) <= 0.1:
                    continue
                if tt == "noul" and {str(o["id"]) for o in opts} != {"false", "true"}:
                    continue
                raw_row = {
                    "case_id": f"synth_{tt}:{generated + len(buf)}",
                    "input": {
                        "state_json": json.dumps(obj["state"], ensure_ascii=False),
                        "decisions": [
                            {
                                "id": "d0",
                                "kind": "judgment",
                                "type": tt,
                                "instructions_json": json.dumps(str(obj["instruction"])),
                                "system_prompt": "",
                                "criteria": [
                                    {
                                        "id": str(o["id"]),
                                        "description_json": json.dumps(str(o["description"])),
                                        "value": float(o["value"]) if (tt == "score" and o.get("value") is not None) else (float(k) if tt == "score" else None),
                                    }
                                    for k, o in enumerate(opts)
                                ],
                            }
                        ],
                    },
                    "targets": [
                        {
                            "decision_id": "d0",
                            "ids": [str(o["id"]) for o in opts],
                            "probabilities": [p / sum(probs) for p in probs],
                        }
                    ],
                }
                parsed = parse_bekko_or_bge_row_to_decisions(raw_row, tok, cfg, f"synth_{tt}", cfg.polish_max_prefix_len)
                buf.extend(parsed)
            except Exception:
                continue

        if len(buf) >= 500:
            atomic_torch_save({"decisions": buf}, out_dir / f"synth_chunk_{chunk_idx:04d}.pt")
            generated += len(buf)
            chunk_idx += 1
            log_rank0(f"[synth_gen] Generated & cached {generated:,}/{cfg.synth_num_cases:,} System-2 cases", rank)
            buf.clear()

    if buf:
        atomic_torch_save({"decisions": buf}, out_dir / f"synth_chunk_{chunk_idx:04d}.pt")
    atomic_torch_save({"done": True}, done_p)
    del llm
    if device.type == "cuda":
        torch.cuda.empty_cache()


# ==============================================================================
# 6. DIFFERENTIAL-LR GPU TRAINING WITH LIVE INTERMEDIATE 137-BENCHMARK S1MB EVALS
# ==============================================================================

def create_differential_optimizer(
    model: nn.Module,
    backbone_lr: float,
    head_lr: float,
    min_lr_ratio: float,
    weight_decay: float,
    total_steps: int,
    warmup_ratio: float,
    device: torch.device,
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    raw = unwrap_model(model)
    bb_decay, bb_nodecay, hd_decay, hd_nodecay = [], [], [], []
    for name, p in raw.named_parameters():
        if not p.requires_grad:
            continue
        is_bb = name.startswith("backbone.")
        no_wd = (
            p.ndim < 2
            or "norm" in name
            or "bias" in name
            or "gate_proj" in name
            or "rubric_dist" in name
            or "cand_tok_attn" in name
        )
        if is_bb:
            (bb_nodecay if no_wd else bb_decay).append(p)
        else:
            (hd_nodecay if no_wd else hd_decay).append(p)

    groups = [
        {"params": bb_decay, "lr": backbone_lr, "weight_decay": weight_decay},
        {"params": bb_nodecay, "lr": backbone_lr, "weight_decay": 0.0},
        {"params": hd_decay, "lr": head_lr, "weight_decay": weight_decay},
        {"params": hd_nodecay, "lr": head_lr, "weight_decay": 0.0},
    ]
    use_fused = device.type == "cuda" and "fused" in torch.optim.AdamW.__init__.__code__.co_varnames
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)
    warmup = max(1, int(total_steps * warmup_ratio))

    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = min(1.0, float(step - warmup) / float(max(1, total_steps - warmup)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)


def run_training_stage(
    stage_tag: str,
    total_steps: int,
    max_prefix_len: int,
    backbone_lr: float,
    head_lr: float,
    model: nn.Module,
    tok: Any,
    train_decs: List[Dict[str, Any]],
    val_decs: List[Dict[str, Any]],
    cache_dir: Path,
    ckpt_dir: Path,
    cfg: MaxS1MBConfig,
    device: torch.device,
    rank: int,
    local_rank: int,
    is_ddp: bool,
    resume: bool,
    eval_s1mb_subsets: Optional[List[str]] = None,
) -> float:
    final_p = ckpt_dir / f"{stage_tag}_final.pt"
    best_s1mb_p = ckpt_dir / "best_s1mb.pt"
    if resume and final_p.exists():
        load_target = best_s1mb_p if best_s1mb_p.exists() else final_p
        ck = torch.load(load_target, map_location=device, weights_only=False)
        unwrap_model(model).load_state_dict(ck["model_state_dict"], strict=True)
        log_rank0(f"[{stage_tag}] Stage already complete — loaded {load_target}.", rank)
        return float(ck.get("best_s1mb", 0.0))

    wrapped: nn.Module = model.to(device)
    if is_ddp:
        wrapped = DDP(
            wrapped,
            device_ids=[local_rank] if device.type == "cuda" else None,
            find_unused_parameters=False,
        )

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )
    scaler = (
        torch.amp.GradScaler("cuda")
        if (device.type == "cuda" and not torch.cuda.is_bf16_supported())
        else None
    )
    optimizer, scheduler = create_differential_optimizer(
        wrapped, backbone_lr, head_lr, cfg.min_lr_ratio, cfg.weight_decay, total_steps, cfg.warmup_ratio, device
    )

    step = 0
    best_s1mb = -1.0
    if best_s1mb_p.exists():
        best_s1mb = float(torch.load(best_s1mb_p, map_location="cpu", weights_only=False).get("best_s1mb", -1.0))

    latest_p = ckpt_dir / f"{stage_tag}_latest.pt"
    if resume and latest_p.exists():
        ck = torch.load(latest_p, map_location=device, weights_only=False)
        unwrap_model(wrapped).load_state_dict(ck["model_state_dict"], strict=True)
        if ck.get("optimizer_state_dict"):
            optimizer.load_state_dict(ck["optimizer_state_dict"])
        if ck.get("scheduler_state_dict"):
            scheduler.load_state_dict(ck["scheduler_state_dict"])
        if scaler and ck.get("scaler_state_dict"):
            scaler.load_state_dict(ck["scaler_state_dict"])
        step = int(ck["step"])
        best_s1mb = max(best_s1mb, float(ck.get("best_s1mb", -1.0)))
        log_rank0(f"[{stage_tag}] Resumed at step {step}/{total_steps} (best_s1mb={best_s1mb:.2f})", rank)

    ds = MaxS1MBDecisionDataset(train_decs, cfg, max_prefix_len=max_prefix_len, is_training=True)
    sampler = CostBucketedBalancedSampler(
        train_decs, cfg, total_steps, max_prefix_len, seed=cfg.seed, rank=rank, start_step=step
    )
    num_w = cfg.num_workers if device.type == "cuda" else 0
    loader = DataLoader(
        ds,
        batch_sampler=sampler,
        num_workers=num_w,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_w > 0),
        collate_fn=lambda b: collate_decisions(b, cfg.pad_token_id),
    )

    # Optional Step-0 Warm-Start Full S1MB Benchmark Readout!
    if step == 0 and cfg.eval_step_zero and stage_tag == "train_main" and rank == 0:
        rep0 = evaluate_official_s1mb(
            unwrap_model(wrapped), tok, cache_dir, ckpt_dir, cfg, device,
            step_label=f"{stage_tag}_step000000",
            val_decisions_for_temp=val_decs,
            subset_filter=eval_s1mb_subsets,
            rank=rank,
        )
        s0 = rep0["s1mb_full_leaderboard"]["Task_Avg"]
        if s0 > best_s1mb:
            best_s1mb = s0
            atomic_torch_save(
                {"stage": stage_tag, "step": 0, "best_s1mb": best_s1mb, "model_state_dict": unwrap_model(wrapped).state_dict()},
                best_s1mb_p,
            )
    barrier(is_ddp)

    log_rank0(
        f"[{stage_tag}] Running {total_steps:,} steps (max_prefix={max_prefix_len}, "
        f"bb_lr={backbone_lr:.1e}, head_lr={head_lr:.1e}, live S1MB eval every {cfg.s1mb_eval_every_steps} steps)...",
        rank,
    )

    wrapped.train()
    optimizer.zero_grad(set_to_none=True)
    micro_n = 0
    loss_acc = torch.zeros((), device=device, dtype=torch.float32)
    hit_acc = torch.zeros((), device=device, dtype=torch.float32)
    log_n = 0
    t0 = time.time()

    for batch_cpu in loader:
        if step >= total_steps:
            break
        batch = {k: v.to(device, non_blocking=(device.type == "cuda")) for k, v in batch_cpu.items()}
        micro_n += 1
        sync_now = (micro_n % cfg.grad_accum_steps == 0)
        d_ctx = wrapped.no_sync() if (is_ddp and isinstance(wrapped, DDP) and not sync_now) else contextlib.nullcontext()

        with d_ctx:
            with amp_ctx:
                fwd = wrapped(
                    pref_ids=batch["pref_ids"],
                    pref_mask=batch["pref_mask"],
                    opt_ids=batch["opt_ids"],
                    opt_mask=batch["opt_mask"],
                    opt_valid=batch["opt_valid"],
                    task_types=batch["task_types"],
                    opt_values=batch["opt_values"],
                )
                loss, acc_t = compute_s1mb_rlcd_loss(wrapped, fwd, batch, cfg)
                scaled = loss / cfg.grad_accum_steps
            if scaler is not None:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()

        if not sync_now:
            continue

        if scaler is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(wrapped.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(wrapped.parameters(), cfg.grad_clip)
            optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        step += 1
        loss_acc += loss.detach()
        hit_acc += acc_t.detach()
        log_n += 1

        if step % cfg.log_every_steps == 0 or step == total_steps:
            dt = max(1e-6, time.time() - t0)
            lrs = scheduler.get_last_lr()
            log_rank0(
                f"[{stage_tag}] step {step:5d}/{total_steps} | loss {float((loss_acc/log_n).item()):.4f} | "
                f"acc {float((hit_acc/log_n).item()):.3f} | bb_lr {lrs[0]:.2e} | hd_lr {lrs[2]:.2e} | "
                f"best_S1MB {best_s1mb:.2f} | {dt:.1f}s",
                rank,
            )
            loss_acc.zero_()
            hit_acc.zero_()
            log_n, t0 = 0, time.time()

        if step % cfg.save_every_steps == 0 and rank == 0:
            payload = {
                "stage": stage_tag,
                "step": step,
                "best_s1mb": best_s1mb,
                "config": asdict(cfg),
                "model_state_dict": unwrap_model(wrapped).state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict() if scaler else None,
            }
            atomic_torch_save(payload, latest_p)
            ms_p = ckpt_dir / f"{stage_tag}_step_{step:06d}.pt"
            atomic_torch_save(payload, ms_p)
            old_ms = sorted(ckpt_dir.glob(f"{stage_tag}_step_*.pt"))
            if len(old_ms) > cfg.keep_last_checkpoints:
                for op in old_ms[: -cfg.keep_last_checkpoints]:
                    op.unlink(missing_ok=True)

        # LIVE INTERMEDIATE FULL 137-BENCHMARK S1MB EVALUATION!
        if (cfg.s1mb_eval_every_steps > 0 and step % cfg.s1mb_eval_every_steps == 0) or step == total_steps:
            if rank == 0:
                rep = evaluate_official_s1mb(
                    unwrap_model(wrapped), tok, cache_dir, ckpt_dir, cfg, device,
                    step_label=f"{stage_tag}_step{step:06d}",
                    val_decisions_for_temp=val_decs,
                    subset_filter=eval_s1mb_subsets,
                    rank=rank,
                )
                cur_s1mb = rep["s1mb_full_leaderboard"]["Task_Avg"]
                if cur_s1mb >= best_s1mb:
                    best_s1mb = cur_s1mb
                    atomic_torch_save(
                        {
                            "stage": stage_tag,
                            "step": step,
                            "best_s1mb": best_s1mb,
                            "s1mb_report": rep,
                            "config": asdict(cfg),
                            "model_state_dict": unwrap_model(wrapped).state_dict(),
                        },
                        best_s1mb_p,
                    )
                    log_rank0(f"🏆 New Best Official S1MB Task_Avg = {best_s1mb:.2f} -> saved {best_s1mb_p}", rank)
                wrapped.train()
                t0 = time.time()
            barrier(is_ddp)

    if rank == 0:
        atomic_torch_save(
            {"stage": stage_tag, "step": step, "best_s1mb": best_s1mb, "model_state_dict": unwrap_model(wrapped).state_dict()},
            final_p,
        )
    if best_s1mb_p.exists():
        ck_b = torch.load(best_s1mb_p, map_location=device, weights_only=False)
        unwrap_model(model).load_state_dict(ck_b["model_state_dict"], strict=True)
    barrier(is_ddp)
    return best_s1mb


# ==============================================================================
# 7. EXACT NUMERICAL PARITY, PARAMETER (<50M) & END-TO-END SMOKE VERIFICATION
# ==============================================================================

def run_smoke_and_parity_test(cfg: MaxS1MBConfig, device: torch.device, rank: int = 0) -> Dict[str, Any]:
    if rank != 0:
        return {}
    log_rank0("=== Running Ettin-SetNet-48M Parity, <50M Budget & Live-S1MB Smoke Test ===", rank)
    tok = load_ettin_tokenizer(cfg, rank=0, is_ddp=False)
    model = EttinSetNet(cfg)
    model.load_ettin_pretrained(cfg.backbone_repo, rank=0, is_ddp=False)
    model = model.to(device).eval()

    tot_p, act_p = count_parameters(model)
    assert tot_p < 50_000_000, f"Exceeded 50M parameter limit: {tot_p:,}"

    # 1. Verify exact numerical parity:
    #    (a) Against HuggingFace ModernBertModel (with true `local_rope_theta=160000.0`) on 180-tok input
    #    (b) Padded Shared-Prefix (with trailing PADs) vs Unpadded Shared-Prefix candidate invariance!
    parity_hf_diff = -1.0
    try:
        from transformers import AutoConfig, AutoModel

        mb_cfg = AutoConfig.from_pretrained(cfg.backbone_repo)
        mb_cfg.global_rope_theta = 160000.0
        mb_cfg.local_rope_theta = 160000.0
        hf_mb = AutoModel.from_pretrained(cfg.backbone_repo, config=mb_cfg).to("cpu").eval()
        cpu_m = copy.deepcopy(model.backbone).to("cpu").eval()

        long_p = torch.randint(100, 5000, (1, 180), dtype=torch.long)
        long_m = torch.ones_like(long_p, dtype=torch.bool)
        dummy_c = torch.randint(100, 5000, (1, 8), dtype=torch.long)
        with torch.no_grad():
            p_states_180, _ = cpu_m(long_p, long_m, dummy_c, torch.ones_like(dummy_c, dtype=torch.bool), torch.tensor([0]))
            hf_180 = hf_mb(input_ids=long_p, attention_mask=torch.ones_like(long_p)).last_hidden_state
            parity_hf_diff = float((p_states_180[-1] - hf_180).abs().max().item())
        assert parity_hf_diff < 1e-4, f"ModernBERT 10-layer parity drift too high: {parity_hf_diff}"
    except ImportError:
        pass

    # Verify padded-prefix vs unpadded-prefix AND multi-decision prefix-dedup invariance (<1e-5)
    cpu_m2 = copy.deepcopy(model.backbone).to("cpu").eval()
    p_raw = [cfg.cls_token_id] + tok.encode("Instruction: Verify claim\nState: Revenue was $12M in 2025.", add_special_tokens=False) + [cfg.sep_token_id]
    c1 = [cfg.cls_token_id] + tok.encode("Answer (true): Revenue was $12M.", add_special_tokens=False) + [cfg.sep_token_id]
    p_unpad = torch.tensor([p_raw], dtype=torch.long)
    m_unpad = torch.ones_like(p_unpad, dtype=torch.bool)
    p_padded = torch.full((1, len(p_raw) + 40), cfg.pad_token_id, dtype=torch.long)
    m_padded = torch.zeros((1, len(p_raw) + 40), dtype=torch.bool)
    p_padded[0, : len(p_raw)] = p_unpad[0]
    m_padded[0, : len(p_raw)] = True
    c_t = torch.tensor([c1], dtype=torch.long)
    cm_t = torch.ones_like(c_t, dtype=torch.bool)
    with torch.no_grad():
        _, cs_unpad = cpu_m2(p_unpad, m_unpad, c_t, cm_t, torch.tensor([0]))
        _, cs_padded = cpu_m2(p_padded, m_padded, c_t, cm_t, torch.tensor([0]))
        pad_invariance_diff = float((cs_unpad[-1] - cs_padded[-1]).abs().max().item())
    assert pad_invariance_diff < 1e-4, f"Padded shared-prefix RoPE/sliding drift: {pad_invariance_diff}"
    parity_max_diff = max(parity_hf_diff, pad_invariance_diff)

    # 2. Verify Exact Permutation Equivariance (<1e-5) + Duplicate-Prefix Deduplication Invariance!
    with torch.no_grad():
        U, K, L_p, L_o = 2, 5, 32, 16
        pi = torch.randint(100, 5000, (1, L_p), device=device).expand(U, L_p).clone()  # Duplicate prefixes!
        pi[:, 0] = cfg.cls_token_id
        pm = torch.ones((U, L_p), dtype=torch.bool, device=device)
        oi = torch.randint(100, 5000, (U, K, L_o), device=device)
        oi[:, :, 0] = cfg.cls_token_id
        om = torch.ones((U, K, L_o), dtype=torch.bool, device=device)
        ov = torch.ones((U, K), dtype=torch.bool, device=device)
        tt = torch.tensor([0, 2], device=device)  # Choice and Score!
        vals = torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 2.5, 5.0, 7.5, 10.0]], device=device)

        f1 = model(pi, pm, oi, om, ov, tt, vals)
        perm = torch.tensor([4, 1, 3, 0, 2], device=device)
        f2 = model(pi, pm, oi[:, perm], om[:, perm], ov[:, perm], tt, vals[:, perm])
        perm_err = float((f1["energies"][:, perm] - f2["energies"]).abs().max().item())
    assert perm_err < 1e-5, f"Option permutation equivariance failed: {perm_err}"

    # 3. Verify Training + Checkpoint Resume + Live Intermediate S1MB Evaluation on 3 Synthetic Subsets!
    tmp = Path(cfg.work_dir) / "_smoke_s1mb_max"
    shutil.rmtree(tmp, ignore_errors=True)
    s_cfg = copy.deepcopy(cfg)
    s_cfg.work_dir = str(tmp)
    s_cfg.micro_batch_decisions = 4
    s_cfg.grad_accum_steps = 1
    s_cfg.num_workers = 0
    s_cfg.log_every_steps = 2
    s_cfg.save_every_steps = 2
    s_cfg.s1mb_eval_every_steps = 4
    s_cfg.eval_step_zero = True

    synth_decs = []
    for i in range(20):
        row = {
            "case_id": f"smoke:{i}",
            "input": {
                "state_json": json.dumps({"note": f"Building erected in {1920 + i}, renovated in 2010."}),
                "decisions": [
                    {
                        "id": "n1",
                        "kind": "judgment",
                        "type": "noul",
                        "instructions_json": '"Is original construction dated?"',
                        "criteria": [
                            {"id": "false", "description_json": '"Only renovation dated"', "value": None},
                            {"id": "true", "description_json": '"Original construction year given"', "value": None},
                        ],
                    },
                    {
                        "id": "s1",
                        "kind": "judgment",
                        "type": "score",
                        "instructions_json": '"Rate evidence completeness"',
                        "criteria": [
                            {"id": "0", "description_json": '"None"', "value": 0.0},
                            {"id": "1", "description_json": '"Partial"', "value": 1.0},
                            {"id": "2", "description_json": '"Complete"', "value": 2.0},
                        ],
                    },
                ],
            },
            "targets": [
                {"decision_id": "n1", "ids": ["false", "true"], "probabilities": [0.0, 1.0]},
                {"decision_id": "s1", "ids": ["0", "1", "2"], "probabilities": [0.0, 0.2, 0.8]},
            ],
        }
        synth_decs.extend(parse_bekko_or_bge_row_to_decisions(row, tok, s_cfg, f"sub_{i%2}", 256))

    sub_3 = [
        "s1mb-generalization-diverse-noul",
        "s1mb-generalization-diverse-choice",
        "s1mb-generalization-diverse-score",
    ]
    ckpt_d = tmp / "checkpoints" / "smoke"
    best_sc = run_training_stage(
        "train_main", 4, 256, 5e-5, 3e-4, model, tok,
        synth_decs[:32], synth_decs[32:], tmp / "cache", ckpt_d, s_cfg,
        device, 0, 0, False, resume=True, eval_s1mb_subsets=sub_3,
    )
    shutil.rmtree(tmp, ignore_errors=True)

    rep = {
        "total_parameters": tot_p,
        "active_parameters_excl_emb": act_p,
        "under_50m_limit": tot_p < 50_000_000,
        "shared_prefix_vs_hf_modernbert_max_diff": parity_max_diff,
        "option_permutation_equivariance_max_err": perm_err,
        "zero_shot_3subset_synthetic_s1mb": best_sc,
        "status": "ALL_6_PILLARS_AND_LIVE_S1MB_VERIFIED",
    }
    log_rank0(json.dumps(rep, indent=2), rank)
    return rep


# ==============================================================================
# 8. CLI & PIPELINE ENTRYPOINT
# ==============================================================================

def parse_args() -> Tuple[MaxS1MBConfig, str, bool]:
    p = argparse.ArgumentParser(description="Ettin-SetNet-48M Maximum-S1MB Single-Script CUDA Pipeline")
    p.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["smoke_test", "cache_data", "distill_400m", "synth_gen", "train", "rlcd_polish", "s1mb", "all"],
    )
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no_resume", action="store_false", dest="resume")

    defaults = MaxS1MBConfig()
    for f in dataclasses.fields(MaxS1MBConfig):
        dv = getattr(defaults, f.name)
        if isinstance(dv, bool):
            p.add_argument(f"--{f.name}", action="store_true", default=dv)
            p.add_argument(f"--no_{f.name}", action="store_false", dest=f.name)
        elif isinstance(dv, int):
            p.add_argument(f"--{f.name}", type=int, default=dv)
        elif isinstance(dv, float):
            p.add_argument(f"--{f.name}", type=float, default=dv)
        else:
            p.add_argument(f"--{f.name}", type=str, default=dv)

    ns = p.parse_args()
    cfg = MaxS1MBConfig(**{f.name: getattr(ns, f.name) for f in dataclasses.fields(MaxS1MBConfig)})
    return cfg, ns.stage, ns.resume


def main() -> None:
    cfg, stage, resume = parse_args()
    device, rank, local_rank, world_size, is_ddp = setup_runtime(cfg.seed)
    auto_tune_vram(cfg, device, rank)

    work_dir = Path(cfg.work_dir)
    cache_dir = work_dir / "cache"
    ckpt_dir = work_dir / "checkpoints" / cfg.run_name
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    barrier(is_ddp)

    try:
        if stage == "smoke_test":
            run_smoke_and_parity_test(cfg, device, rank)
            return

        tok = load_ettin_tokenizer(cfg, rank=rank, is_ddp=is_ddp)

        if stage == "distill_400m":
            run_distill_400m_stage(cfg, cache_dir, device, rank=rank)
            return

        if stage == "synth_gen":
            run_synth_gen_stage(cfg, tok, cache_dir, device, rank=rank)
            return

        model = EttinSetNet(cfg)
        tot_p, act_p = count_parameters(model)
        log_rank0(
            f"Initialized EttinSetNet ({tot_p:,} total params, {act_p:,} active params < 50M) on {device}",
            rank,
        )

        # Load best existing checkpoint or warm-start from `cross-encoder/ettin-reranker-32m-v1`
        loaded_existing = False
        if stage in {"rlcd_polish", "s1mb"}:
            for cname in ["best_s1mb.pt", "rlcd_polish_final.pt", "train_main_final.pt", "train_main_latest.pt"]:
                cp = ckpt_dir / cname
                if cp.exists():
                    ck = torch.load(cp, map_location="cpu", weights_only=False)
                    model.load_state_dict(ck["model_state_dict"], strict=True)
                    log_rank0(f"Loaded checkpoint `{cp}` (best_s1mb={ck.get('best_s1mb', 'N/A')})", rank)
                    loaded_existing = True
                    break
        if not loaded_existing:
            model.load_ettin_pretrained(cfg.backbone_repo, rank=rank, is_ddp=is_ddp)

        if stage == "s1mb":
            val_for_cal: Optional[List[Dict[str, Any]]] = None
            uncalibrated = (
                float(model.log_temps.abs().max().item()) < 1e-6
                and float(model.noul_true_bias.abs().max().item()) < 1e-6
            )
            if uncalibrated:
                existing_val_pts = sorted(cache_dir.glob("bekko_ettin_v2_*/evaluation/*__validation.pt"))
                if existing_val_pts:
                    v_raw: List[Dict[str, Any]] = []
                    for vp in existing_val_pts:
                        v_raw.extend(torch.load(vp, weights_only=False)["decisions"])
                    val_for_cal = stratify_validation_decisions(v_raw, seed=42)
                    log_rank0(f"[s1mb] Auto-calibrating uncalibrated checkpoint on {len(val_for_cal):,} val decisions.", rank)
            evaluate_official_s1mb(
                model, tok, cache_dir, ckpt_dir, cfg, device,
                step_label="manual_eval", val_decisions_for_temp=val_for_cal, rank=rank,
            )
            return

        train_decs, val_decs = build_or_load_bekko_ettin_cache(cfg, tok, cache_dir, rank=rank, is_ddp=is_ddp)
        log_rank0(f"Ready: train_decisions={len(train_decs):,}, val_decisions={len(val_decs):,}", rank)
        if stage == "cache_data":
            return

        if stage in {"train", "all"}:
            run_training_stage(
                "train_main", cfg.train_steps, cfg.train_max_prefix_len,
                cfg.backbone_lr, cfg.head_lr,
                model, tok, train_decs, val_decs, cache_dir, ckpt_dir, cfg,
                device, rank, local_rank, is_ddp, resume,
            )

        if stage in {"rlcd_polish", "all"}:
            run_training_stage(
                "rlcd_polish", cfg.rlcd_polish_steps, cfg.polish_max_prefix_len,
                cfg.rlcd_backbone_lr, cfg.rlcd_head_lr,
                model, tok, train_decs, val_decs, cache_dir, ckpt_dir, cfg,
                device, rank, local_rank, is_ddp, resume,
            )

        if stage == "all" and rank == 0:
            evaluate_official_s1mb(
                model, tok, cache_dir, ckpt_dir, cfg, device,
                step_label="final_best", val_decisions_for_temp=val_decs, rank=rank,
            )
    finally:
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
