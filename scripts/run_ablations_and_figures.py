#!/usr/bin/env python3
"""
EttinSetNet-48M: Unified GPU Ablation, Reviewer-Audit Diagnostics, Figures & LaTeX Suite
========================================================================================
Single self-contained script addressing ALL external peer-review priorities and internal
technical audit items, running natively on NVIDIA CUDA GPUs (Colab T4 / L4 / A100 / DDP)
and Apple Silicon GPUs (MPS).

What this single script runs and produces under `--out_dir` (default: `paper_artifacts/`):
  A. Zero-Retraining Real-Checkpoint & Pretrained GPU Diagnostics (`diagnostics/`):
       1. Complete 7-Benchmark Jev Public Slice (3,500 test items) for Final `80/20 v2`
          (`Full E_abs + dE_set` vs. `Pointwise E_abs`), filling all 7 missing cells of Table 2,
          plus official 37-benchmark / 140,178-request telemetry from `msvishnu/decision-index-results`.
       2. Step-0 Zero-Shot RoPE & Cross-Encoder Geometry Study across all 6 S1MB Synthetic OOD
          suites (`Choice`, `Noul`, `Score`) + `contract_nli`:
            • Unshared Full Bidirectional Cross-Encoder (`[CLS] c_k [SEP] p [SEP]`, O(K*L_p))
            • Asymmetric Hypothesis-First Shared-Prefix (Ours, `[CLS]` @ pos 0, O(L_p + K*L_o))
            • Asymmetric Prefix-First Shared-Prefix (`[CLS]` shifted to L_p, O(L_p + K*L_o))
          plus ModernBERT local sliding-window (`W=128`, half-window 64) option-length stratification.
       3. Probabilistic Calibration & System-1 -> System-2 Selective Escalation Analysis:
            • 15-bin ECE, Equal-Mass Adaptive ECE, Multi-Class Brier Score, NLL, and AURC
              with 1,000-resample Bootstrap 95% Confidence Intervals (Pre- vs. Post-Temperature
              Scaling, and Pointwise `E_abs` vs. Full `EttinSetNet-48M`).
            • Risk-Coverage / Selective Accuracy & Jev Skill curves across coverage 10%..100%.
       4. Matched-Hardware GPU Latency, Throughput & Peak Memory Scaling Grid:
            • Head-to-head device-synchronized benchmarks comparing Unshared Bidirectional
              Cross-Encoder, Prefix-First Shared-Prefix, Hypothesis-First Backbone Only (32.1M),
              and Full `EttinSetNet-48M` (48.01M) across K in [2..256] and L_p in [256..4096].
       5. Candidate Order & Subset Invariance Audit across `When2Call`, `New Yorker`, `MMLU-Pro`, `BANKING77`:
            • Tensor Row Permutation (S_K equivariance max |Δp| in FP32 & FP16/BF16, Top-1 flip %)
            • Prompt Label-Symbol Reassignment (`Answer (A)` <-> `Answer (D)` flip % & Skill 95% CI)
            • Luce's IIA Random Non-Gold Distractor-Removal Flip % & KL Drift.

  B. Controlled Matched-Budget GPU Architectural & MACD Loss Ablations (`ablations/`):
       9 surgical variants (+ multi-seed 95% CIs via `--ci_seeds 42,142,242`):
         1. `full_ettin_setnet`      : Full EttinSetNet-48M (48.01M total / 28.67M active)
         2. `prefix_first_shared`    : Prefix-First Shared-Prefix RoPE (48.01M — param-matched!)
         3. `diagonal_pointwise_48m` : Param-Matched Pointwise 48M (Set-Attn=Diagonal, 48.01M!)
         4. `no_set_deliberation`    : Backbone-Only Pointwise E_abs (32.07M / 12.73M active)
         5. `no_rubric_bias`         : w/o Symmetric Rubric-Distance Bias on Score (48.01M)
         6. `no_prefix_relookup`     : w/o Multi-Layer Prefix Evidence Re-Lookup (48.01M)
         7. `no_all_layer_gating`    : w/o All-Layer Double-RMSNorm Soft-Gating (48.01M)
         8. `ce_only_no_macd`        : w/o Metric-Aligned MACD Objective — Pure CE (48.01M)
         9. `no_iia_consistency`     : w/o Distractor-Removal Consistency L_drop (48.01M)

  C. 9 Publication-Grade Conference Figures (`figures/fig1..fig9.{pdf,png}`, Type-42 vector PDF + 300-DPI PNG)
     & 7 Ready-to-Include LaTeX `booktabs` Tables (`tables/table1..table6.tex` + `table2b_jev_7_complete.tex`).

Usage:
  # Full CUDA GPU run (Colab L4 / A100 — diagnostics + 3,000-step 9-variant ablations + 3-seed CIs + plots):
  python3 run_conference_ablations_and_figures.py --mode all --ablation_steps 3000 --ci_seeds 42,142,242 --sync_paper_figures

  # Fast Local GPU (Apple Silicon MPS / single GPU) end-to-end run using cached multi-primitive subsets:
  python3 run_conference_ablations_and_figures.py --mode all --bekko_subsets cached --ablation_steps 150 --ci_seeds 42,142,242 --fast_eval --sync_paper_figures

  # Zero-retraining diagnostics + all figures & tables only (~2-3 mins on GPU):
  python3 run_conference_ablations_and_figures.py --mode diagnostics_and_plots --sync_paper_figures
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import copy
import gzip
import json
import math
import os
import shutil
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

_ROOT_DIR = Path(__file__).resolve().parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))


# ==============================================================================
# 0. PUBLICATION STYLING (ACL / EMNLP / COLM / ICML / NeurIPS / ICLR Camera-Ready)
# ==============================================================================
def configure_conference_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "xtick.labelsize": 8.3,
        "ytick.labelsize": 8.3,
        "legend.fontsize": 7.8,
        "figure.titlesize": 11.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


PALETTE = {
    "ours_v1": "#1d4ed8",      # Deep Royal Blue
    "ours_v2": "#059669",      # Emerald Green
    "ours_v3": "#7c3aed",      # Violet
    "ours_base": "#0284c7",    # Sky Blue
    "bekko": "#d97706",        # Amber / Orange
    "large": "#64748b",        # Slate Gray
    "specialist": "#dc2626",   # Crimson Red
    "scratch": "#94a3b8",      # Light Slate
    "accent": "#ea580c",       # Rust Orange
    "bidir": "#0f766e",        # Teal
    "pref_first": "#e11d48",   # Rose Red
    "diag_48m": "#ca8a04",     # Gold
}


# ==============================================================================
# 1. VERIFIED BENCHMARK & CORE FINDINGS REGISTRY
# ==============================================================================
MAIN_MODELS = [
    ("LFM2.5-350M-RLCD",   354.5, None, None,  None,  1.43,  None, "large"),
    ("Laya 421M",          421.3, None, 15.00, None,  6.19,  8.70, "large"),
    ("Lavoir 396M",        395.9, None, None,  None,  8.85,  None, "large"),
    ("JevK5 Lite 300M",    300.0, None, None,  None, 10.28,  None, "large"),
    ("Von 1.3 400M",       400.0, None, 16.21, None, 13.86, 20.54, "large"),
    ("JEV Ettin 400M",     400.0, None, None,  None, 14.11, 14.23, "large"),
    ("Bekko v0 400M",      400.0, None, 50.60, None, 22.45, 23.14, "bekko"),
    ("Bekko v0 68M",        68.0, 42.0, 40.46, None, 13.01, 13.17, "bekko"),
    ("Bekko v0 17M",        17.0, None, 27.57, None,  7.44,  8.34, "bekko"),
    ("Crivo-32M v2*",       32.0, None, None,  None, 27.34, 21.81, "specialist"),
    ("Q-SetNet-35M (1B)",   35.0, 19.6, 16.36, None,  None,  None, "scratch"),
    ("EttinSetNet-48M Base",48.0, 28.7, 41.51, 21.10, None,  8.80, "ours_base"),
    ("EttinSetNet-48M v1",  48.0, 28.7, 42.42, 22.43, None, 18.23, "ours_v1"),
    ("EttinSetNet-48M v2",  48.0, 28.7, 39.32, 23.35,13.37, 23.33, "ours_v2"),
]

JEV_37_AREAS = {
    "labels": [
        "Retrieval &\nClassification\n(20.0%)",
        "Tools &\nAutomation\n(18.3%)",
        "Language\nUnderstanding\n(25.8%)",
        "Arts &\nHuman Taste\n(10.0%)",
        "Knowledge &\nReasoning\n(25.8%)",
    ],
    "short": ["Retrieval", "Tools", "Language", "Arts", "Knowledge"],
    "v2_public_13_37": [29.31, 19.72, 10.41, 7.63, 1.71],
    "v3_l2sp_13_10":   [29.13, 17.35, 10.86, 7.94, 1.93],
}

JEV_7_RADAR = {
    "benchmarks": ["BANKING77", "When2Call", "New Yorker", "PhishNChips", "ANLI (R1-3)", "WinoGrande", "MMLU-Pro"],
    "EttinSetNet-48M (S1MB-only)": [68.6,  0.0, 11.3,  0.0,  0.0,  0.0, 3.2],
    "EttinSetNet-48M (Joint v1)":  [77.8, 37.2, 31.8,  0.0,  0.0,  0.0, 3.4],
    "EttinSetNet-48M (v2 @ 1k)":   [84.2, 41.1, 29.8,  6.0,  2.2,  2.8, 2.7],
    "EttinSetNet-48M (v2 Full DI)": [70.6, 46.2, 30.9, 0.0,  6.8,  3.4, 3.1],
    "Bekko v0 68M":                [71.3, 16.5, 16.2,  0.0,  0.0,  4.7, 6.1],
    "Von 1.3 400M":                [75.4, 29.7,  5.8,  0.0, 20.1,  8.0, 5.8],
    "Bekko v0 400M":               [79.9, 12.9, 26.4,  8.8, 11.8, 38.4, 9.6],
}

TRAINING_TRAJECTORY = [
    ("Step 4k",    26.67, None),
    ("Step 8k",    35.63, None),
    ("Step 12k",   39.12, None),
    ("Step 16k",   40.42, None),
    ("+4k Polish", 40.59, None),
    ("+400M Dist", 41.51,  8.80),
    ("Joint v1",   42.42, 18.23),
    ("80/20 v2",   39.32, 23.33),
]

PRIMITIVE_STAGES = {
    "stages": ["Base+Distill", "Joint v1\n(28% Jev)", "80/20 v2\n(80% Jev)"],
    "Noul":   [41.56, 43.95, 41.26],
    "Choice": [43.21, 43.79, 42.70],
    "Score":  [37.00, 39.52, 34.02],
    "Synth":  [21.10, 22.43, 23.35],
    "Jev7":   [ 8.80, 18.23, 23.33],
}

PARAM_BREAKDOWN = [
    ("Token Embeddings (50,368 × 384)", 19_341_312, "#94a3b8"),
    ("ModernBERT Backbone (10 Layers)", 12_541_824, "#1d4ed8"),
    ("Set-Deliberation Stack (6 Layers)", 15_934_500, "#059669"),
    ("Pooling, Soft-Gating & Heads",       191_699, "#d97706"),
]


# ==============================================================================
# 2. ARCHITECTURAL ABLATION SPECS & PARAMETER-MATCHED MONKEY-PATCH HOOKS
# ==============================================================================
ABLATION_SPECS: List[Dict[str, Any]] = [
    {
        "id": "full_ettin_setnet",
        "label": r"\textbf{Full EttinSetNet-48M (Ours)}",
        "short": "Full Model (48M)",
        "description": "Hypothesis-First RoPE + 6L Rubric-Aware Set-Delib + Prefix Re-Lookup + All-Layer Gate + MACD",
        "cfg_overrides": {},
        "hooks": [],
    },
    {
        "id": "prefix_first_shared",
        "label": r"Prefix-First Shared-Prefix RoPE (48.0M, Param-Matched)",
        "short": "Prefix-First RoPE (48M)",
        "description": "Caches prefix at 0..L_p-1 and shifts candidate [CLS] to L_p..L_p+L_o-1 under identical 48M architecture & training",
        "cfg_overrides": {},
        "hooks": ["use_prefix_first_rope"],
    },
    {
        "id": "diagonal_pointwise_48m",
        "label": r"Diagonal Pointwise Control (48.0M, Param-Matched)",
        "short": "Pointwise 48M (Param-Eq)",
        "description": "Keeps all 6 SwiGLU + Prefix Re-Lookup layers (48.01M params) but restricts Set-Attn to diagonal (zero cross-option interaction)",
        "cfg_overrides": {"iia_weight": 0.0},
        "hooks": ["diagonal_pointwise_delib"],
    },
    {
        "id": "no_set_deliberation",
        "label": r"w/o Set-Deliberation (32.1M Backbone $E_{\mathrm{abs}}$)",
        "short": "−Set-Delib (32M)",
        "description": "Zeroes comparative refinement dE_set so predictions come purely from 10L backbone E_abs",
        "cfg_overrides": {"iia_weight": 0.0},
        "hooks": ["disable_set_delib"],
    },
    {
        "id": "no_rubric_bias",
        "label": r"w/o Symmetric Rubric-Distance Bias",
        "short": "−Rubric Bias",
        "description": "Masks pairwise rubric-distance attention penalty gamma_h=0 on Score tasks",
        "cfg_overrides": {},
        "hooks": ["disable_rubric_bias"],
    },
    {
        "id": "no_prefix_relookup",
        "label": r"w/o Multi-Layer Prefix Evidence Re-Lookup",
        "short": "−Prefix Re-Lookup",
        "description": "Disables cross-attention back into layer-gated prefix tokens inside Set-Deliberation",
        "cfg_overrides": {},
        "hooks": ["disable_prefix_relookup"],
    },
    {
        "id": "no_all_layer_gating",
        "label": r"w/o All-Layer Double-RMSNorm Soft-Gating",
        "short": "−All-Layer Gate",
        "description": "Freezes gamma_mix=0 so only Layer-10 [CLS] feeds into E_abs and Set-Deliberation",
        "cfg_overrides": {},
        "hooks": ["disable_all_layer_gate"],
    },
    {
        "id": "ce_only_no_macd",
        "label": r"w/o Metric-Aligned MACD (Pure Cross-Entropy)",
        "short": "−MACD (CE Only)",
        "description": "Drops Brier, SoftBA, EV/CDF, OOD anchor, and L_drop (pure Cross-Entropy objective)",
        "cfg_overrides": {
            "brier_weight": 0.0,
            "noul_soft_ba_weight": 0.0,
            "score_mae_weight": 0.0,
            "score_cdf_weight": 0.0,
            "iia_weight": 0.0,
            "abs_anchor_weight": 0.0,
        },
        "hooks": [],
    },
    {
        "id": "no_iia_consistency",
        "label": r"w/o Distractor-Removal Consistency ($\mathcal{L}_{\mathrm{drop}}=0$)",
        "short": "−IIA Consistency",
        "description": "Sets lambda_cons=0.0 to isolate subset stability and distractor-removal preference reversals",
        "cfg_overrides": {"iia_weight": 0.0},
        "hooks": [],
    },
]


def _install_prefix_first_rope(backbone: Any) -> None:
    """
    Converts `SharedPrefixModernBert` / `BackboneEncoder` to Prefix-First Shared-Prefix RoPE:
      • Prefix tokens `[CLS] Instruction + State [SEP]` sit at RoPE positions `0 .. p_len - 1`.
      • Candidate tokens `[CLS] Answer (id): c_k [SEP]` sit at shifted RoPE positions `p_len .. p_len + L_o - 1`,
        attending over `[Self (shifted), Cached Prefix (0..p_len-1)]`.
      • 100.0% identical parameter count (48,009,335) and O(L_p + K*L_o) shared-prefix caching!
    """
    import torch
    import torch.nn.functional as F

    def _build_masks_prefix_first(self_bb, pref_mask: torch.Tensor, cand_mask: torch.Tensor, owner_idx: torch.Tensor):
        device = pref_mask.device
        U, L_p = pref_mask.shape
        C, L_o = cand_mask.shape
        p_idx = torch.arange(L_p, device=device)
        o_idx = torch.arange(L_o, device=device)

        eye_p = torch.eye(L_p, dtype=torch.bool, device=device).view(1, 1, L_p, L_p)
        pref_full = pref_mask[:, None, None, :].expand(U, 1, L_p, L_p) | eye_p
        p_dist = (p_idx[:, None] - p_idx[None, :]).abs() <= self_bb.half_window
        pref_slide = (pref_mask[:, None, None, :] & p_dist[None, None, :, :]) | eye_p

        # Candidate tokens sit AFTER prefix: c_pos = p_len[owner] + 0..L_o-1
        owner_plen = pref_mask[owner_idx].long().sum(dim=-1).clamp(min=1)  # (C,)
        c_pos_for_cand = owner_plen.unsqueeze(1) + o_idx.unsqueeze(0)      # (C, L_o)

        owner_pref = pref_mask[owner_idx]  # (C, L_p)
        cand_full_1d = torch.cat([cand_mask, owner_pref], dim=1)  # (C, L_o + L_p)
        all_empty = ~cand_full_1d.any(dim=-1, keepdim=True)
        cand_full_1d[:, 0:1] = cand_full_1d[:, 0:1] | all_empty
        cand_full = cand_full_1d[:, None, None, :].expand(C, 1, L_o, L_o + L_p)

        co_dist = (o_idx[:, None] - o_idx[None, :]).abs() <= self_bb.half_window
        diag_self = torch.eye(L_o, dtype=torch.bool, device=device).unsqueeze(0)
        cc_slide = (cand_mask.unsqueeze(1) & co_dist.unsqueeze(0)) | diag_self
        cp_dist = (c_pos_for_cand.unsqueeze(2) - p_idx.view(1, 1, L_p)).abs() <= self_bb.half_window  # (C, L_o, L_p)
        cp_slide = owner_pref.unsqueeze(1) & cp_dist
        cand_slide = torch.cat([cc_slide, cp_slide], dim=-1).unsqueeze(1)  # (C, 1, L_o, L_o + L_p)
        return pref_full, pref_slide, c_pos_for_cand, cand_full, cand_slide

    def _forward_layer_prefix_first(
        self_ly,
        h_pref: torch.Tensor,
        pref_attn_mask: torch.Tensor,
        h_cand: torch.Tensor,
        c_pos_for_cand: torch.Tensor,
        cand_comb_mask: torch.Tensor,
        owner_idx: torch.Tensor,
        rope: Any,
    ):
        U, L_p, H = h_pref.shape
        C, L_o, _ = h_cand.shape
        nh, hd = self_ly.num_heads, self_ly.head_dim

        pn = self_ly.attn_norm(h_pref)
        qkv_p = self_ly.Wqkv(pn).view(U, L_p, 3, nh, hd).transpose(3, 1)
        qp_raw, kp_raw, vp = qkv_p.unbind(dim=2)
        qp, kp_self = rope.apply_1d(qp_raw, kp_raw)  # Already rotated at 0..L_p-1!

        out_p = F.scaled_dot_product_attention(qp, kp_self, vp, attn_mask=pref_attn_mask)
        out_p = out_p.transpose(1, 2).contiguous().view(U, L_p, H)
        h_pref_next = h_pref + self_ly.Wo(out_p)
        h_pref_next = h_pref_next + self_ly.mlp(self_ly.mlp_norm(h_pref_next))

        cn = self_ly.attn_norm(h_cand)
        qkv_c = self_ly.Wqkv(cn).view(C, L_o, 3, nh, hd).transpose(3, 1)
        qc_raw, kc_raw, vc = qkv_c.unbind(dim=2)
        # Rotate candidate Q and K at shifted positions p_len .. p_len + L_o - 1
        qc = rope.apply_2d_single(qc_raw, c_pos_for_cand)
        kc = rope.apply_2d_single(kc_raw, c_pos_for_cand)

        tot_kv_len = L_o + L_p
        c_step = max(1, 49_152 // max(1, tot_kv_len))
        chunks = []
        for s in range(0, C, c_step):
            e = min(C, s + c_step)
            own = owner_idx[s:e]
            k_all = torch.cat([kc[s:e], kp_self[own]], dim=2)
            v_all = torch.cat([vc[s:e], vp[own]], dim=2)
            oc = F.scaled_dot_product_attention(qc[s:e], k_all, v_all, attn_mask=cand_comb_mask[s:e])
            chunks.append(oc.transpose(1, 2).contiguous().view(e - s, L_o, H))
        out_c = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)

        h_cand_next = h_cand + self_ly.Wo(out_c)
        h_cand_next = h_cand_next + self_ly.mlp(self_ly.mlp_norm(h_cand_next))
        return h_pref_next, h_cand_next

    backbone.build_masks = types.MethodType(_build_masks_prefix_first, backbone)
    for layer in backbone.layers:
        layer.forward_shared_prefix = types.MethodType(_forward_layer_prefix_first, layer)


def _install_diagonal_pointwise_delib(model: Any) -> None:
    """
    Parameter-Matched Pointwise 48.01M Control:
      • Keeps 100% of parameters active and trainable (48,009,331 learnable params: all 6 SetLayers,
        set_qkv, set_o, Prefix Re-Lookup cross-attn, and SwiGLU 1280).
      • Replaces inter-candidate K×K softmax attention with strictly per-candidate diagonal self-gating
        `sigmoid(q_i · k_i / sqrt(d_h)) * v_i` and disables cross-candidate mean-centering so every
        candidate c_i is scored strictly in isolation (`0.00%` IIA flip rate, zero cross-option flow).
    """
    import torch
    import torch.nn.functional as F

    for layer in model.delib_layers:
        def _diag_set_forward(self_l, z, opt_valid_safe, k_counts, rubric_dist_mat, is_score_mask, pref_kv_state, pref_mask_safe):
            U, K, H = z.shape
            nh, hd = self_l.num_heads, self_l.head_dim
            L_p = pref_kv_state.shape[1]

            zn = self_l.set_norm(z)
            q, k, v = self_l.set_qkv(zn).chunk(3, dim=-1)
            q = q.view(U, K, nh, hd).transpose(1, 2)  # (U, nh, K, hd)
            k = k.view(U, K, nh, hd).transpose(1, 2)
            v = v.view(U, K, nh, hd).transpose(1, 2)

            # Strictly pointwise per-option self-gate (uses q, k, v with zero i!=j communication!)
            self_gate = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) / math.sqrt(hd))
            touch_rubric = (self_l.rubric_dist_weight.sum() * 0.0).to(z.dtype)
            s_out = (self_gate * v).transpose(1, 2).contiguous().view(U, K, H) + touch_rubric
            z = z + self_l.set_o(self_l.set_post_norm(s_out))

            zq = self_l.cross_q(self_l.cross_norm(z)).view(U, K, nh, hd).transpose(1, 2)
            ck, cv = self_l.cross_kv(pref_kv_state).chunk(2, dim=-1)
            ck = ck.view(U, L_p, nh, hd).transpose(1, 2)
            cv = cv.view(U, L_p, nh, hd).transpose(1, 2)
            c_out = F.scaled_dot_product_attention(zq, ck, cv, attn_mask=pref_mask_safe[:, None, None, :])
            z = z + self_l.cross_o(c_out.transpose(1, 2).contiguous().view(U, K, H))
            z = z + self_l.ffn(self_l.ffn_norm(z))
            return z

        layer.forward = types.MethodType(_diag_set_forward, layer)

    if hasattr(model, "run_deliberation"):
        def _pointwise_run_delib(self_m, u_slots, opt_valid, task_types, opt_values, pref_kvs, pref_mask_safe):
            opt_valid_safe = self_m._safe_mask(opt_valid)
            k_counts = torch.ones(u_slots.shape[0], device=u_slots.device, dtype=torch.float32)
            dist_mat = torch.zeros((u_slots.shape[0], u_slots.shape[1], u_slots.shape[1]), device=u_slots.device, dtype=torch.float32)
            is_score = (task_types == 2)
            z = u_slots + self_m.task_emb(task_types).unsqueeze(1)
            for idx, layer in enumerate(self_m.delib_layers):
                z = layer(z, opt_valid_safe, k_counts, dist_mat, is_score, pref_kvs[idx], pref_mask_safe)
            raw_delta = self_m.comp_head(self_m.comp_norm(z)).squeeze(-1)
            return raw_delta * opt_valid.to(raw_delta.dtype)

        model.run_deliberation = types.MethodType(_pointwise_run_delib, model)


def _apply_ablation_hooks(model: Any, hooks: List[str]) -> None:
    """Applies clean, zero-invasive runtime ablations onto an `EttinSetNet` instance."""
    import torch

    if "use_prefix_first_rope" in hooks:
        _install_prefix_first_rope(model.backbone)

    if "diagonal_pointwise_delib" in hooks:
        _install_diagonal_pointwise_delib(model)

    if "disable_set_delib" in hooks:
        model.comp_head.weight.data.zero_()
        model.comp_head.weight.requires_grad_(False)
        for p in model.delib_layers.parameters():
            p.requires_grad_(False)

    if "disable_all_layer_gate" in hooks:
        model.cand_mix_gate.data.zero_()
        model.cand_mix_gate.requires_grad_(False)

    if "disable_rubric_bias" in hooks:
        for layer in model.delib_layers:
            layer.rubric_dist_weight.requires_grad_(False)
            orig_fwd = layer.forward

            def _make_no_rubric_fwd(fn):
                def _wrapped(self_l, z, opt_valid_safe, k_counts, rubric_dist_mat, is_score_mask, pref_kv_state, pref_mask_safe):
                    zero_mat = torch.zeros_like(rubric_dist_mat)
                    zero_mask = torch.zeros_like(is_score_mask)
                    return fn(z, opt_valid_safe, k_counts, zero_mat, zero_mask, pref_kv_state, pref_mask_safe)
                return _wrapped

            layer.forward = types.MethodType(_make_no_rubric_fwd(orig_fwd), layer)

    if "disable_prefix_relookup" in hooks:
        for layer in model.delib_layers:
            for p in (layer.cross_q, layer.cross_kv, layer.cross_o):
                for param in p.parameters():
                    param.data.zero_()
                    param.requires_grad_(False)


# ==============================================================================
# 3. FULL BIDIRECTIONAL UNSHARED CROSS-ENCODER HELPER (ORACLE TOPOLOGY & TIMING)
# ==============================================================================
def forward_unshared_bidirectional_e_abs(
    model: Any,
    pref_ids: Any,    # (U, L_p)
    pref_mask: Any,   # (U, L_p) bool
    opt_ids: Any,     # (U, K, L_o)
    opt_mask: Any,    # (U, K, L_o) bool
    opt_valid: Any,   # (U, K) bool
    chunk_cands: int = 32,
) -> Any:
    """
    Runs exact unshared full-concatenation bidirectional cross-encoder scoring:
      For each valid candidate (u, k), constructs `[CLS] Answer (id): c_k [SEP] Instruction + State [SEP]`
      and runs all 10 ModernBERT blocks with full bidirectional candidate <-> prefix attention (O(K * L_p)).
      At Step 0, this is 100% mathematically identical to `CrossEncoder('cross-encoder/ettin-reranker-32m-v1')`.
    """
    import torch
    import torch.nn.functional as F

    device = pref_ids.device
    U, K, L_o = opt_ids.shape
    pad_id = model.cfg.pad_token_id
    bb = model.backbone
    half_w = bb.half_window

    seqs: List[torch.Tensor] = []
    valid_coords: List[Tuple[int, int]] = []
    for u in range(U):
        p_len = int(pref_mask[u].sum().item())
        p_body = pref_ids[u, 1:p_len]  # exclude prefix [CLS]
        for k in range(K):
            if not bool(opt_valid[u, k].item()):
                continue
            c_len = int(opt_mask[u, k].sum().item())
            c_tok = opt_ids[u, k, :c_len]
            seqs.append(torch.cat([c_tok, p_body], dim=0))
            valid_coords.append((u, k))

    e_abs_out = torch.zeros((U, K), device=device, dtype=torch.float32)
    if not seqs:
        return e_abs_out

    max_seq_len = max(int(x.numel()) for x in seqs)
    if max_seq_len >= 2048:
        eff_chunk = max(1, min(chunk_cands, 8192 // max_seq_len))
    else:
        eff_chunk = max(1, min(chunk_cands, 24576 // max(1, max_seq_len)))

    for s in range(0, len(seqs), eff_chunk):
        sub = seqs[s : s + eff_chunk]
        B = len(sub)
        T = max(int(x.numel()) for x in sub)
        T_pad = ((T + 7) // 8) * 8
        ids = torch.full((B, T_pad), pad_id, dtype=torch.long, device=device)
        msk = torch.zeros((B, T_pad), dtype=torch.bool, device=device)
        for bi, sq in enumerate(sub):
            L = sq.numel()
            ids[bi, :L] = sq
            msk[bi, :L] = True

        idx_t = torch.arange(T_pad, device=device)
        eye_t = torch.eye(T_pad, dtype=torch.bool, device=device).view(1, 1, T_pad, T_pad)
        full_m = msk[:, None, None, :].expand(B, 1, T_pad, T_pad) | eye_t
        slide_d = (idx_t[:, None] - idx_t[None, :]).abs() <= half_w
        slide_m = (msk[:, None, None, :] & slide_d[None, None, :, :]) | eye_t

        h = bb.emb_norm(bb.tok_embeddings(ids))
        for li, layer in enumerate(bb.layers):
            am = slide_m if layer.is_sliding else full_m
            nh, hd = layer.num_heads, layer.head_dim
            hn = layer.attn_norm(h)
            qkv = layer.Wqkv(hn).view(B, T_pad, 3, nh, hd).transpose(3, 1)
            qr, kr, vr = qkv.unbind(dim=2)
            q, k = bb.rope.apply_1d(qr, kr)
            ao = F.scaled_dot_product_attention(q, k, vr, attn_mask=am)
            ao = ao.transpose(1, 2).contiguous().view(B, T_pad, bb.layers[0].hidden_size)
            h = h + layer.Wo(ao)
            h = h + layer.mlp(layer.mlp_norm(h))
        h = bb.final_norm(h)
        cls_h = h[:, 0, :]
        feat = model.rerank_ln(F.gelu(model.rerank_dense(cls_h)))
        scores = -model.rerank_out(feat).squeeze(-1).float()
        for bi, (u_i, k_i) in enumerate(valid_coords[s : s + eff_chunk]):
            e_abs_out[u_i, k_i] = scores[bi]

    return e_abs_out


# ==============================================================================
# 4. CALIBRATION, BOOTSTRAP CI & SELECTIVE RISK-COVERAGE METRICS
# ==============================================================================
def compute_calibration_and_selective_metrics(
    probs_list: List[np.ndarray],
    golds_list: List[int],
    chances_list: Optional[List[float]] = None,
    n_bins: int = 15,
    n_boot: int = 600,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Computes 15-bin ECE, Equal-Mass Adaptive ECE, Multi-Class Brier Score, NLL,
    Top-1 Accuracy, Reliability Bin curves, Selective Accuracy / Risk-Coverage curve,
    and AURC with non-parametric bootstrap 95% confidence intervals.
    """
    N = len(probs_list)
    if N == 0:
        return {}
    confs = np.zeros(N, dtype=np.float64)
    correct = np.zeros(N, dtype=np.float64)
    nlls = np.zeros(N, dtype=np.float64)
    briers = np.zeros(N, dtype=np.float64)
    entropies = np.zeros(N, dtype=np.float64)
    chances = np.array(chances_list if chances_list is not None else [0.5] * N, dtype=np.float64)

    for i, (p, g) in enumerate(zip(probs_list, golds_list)):
        p = np.asarray(p, dtype=np.float64)
        p = np.clip(p / max(1e-12, p.sum()), 1e-12, 1.0)
        p = p / p.sum()
        pred = int(np.argmax(p))
        confs[i] = float(p[pred])
        correct[i] = 1.0 if pred == g else 0.0
        nlls[i] = float(-np.log(max(1e-12, p[g])))
        y_oh = np.zeros_like(p)
        y_oh[g] = 1.0
        briers[i] = float(np.sum((p - y_oh) ** 2))
        entropies[i] = float(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0))) / max(1.0, np.log(len(p))))

    def _ece_1d(c_arr: np.ndarray, a_arr: np.ndarray) -> float:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        val = 0.0
        for b in range(n_bins):
            m = (c_arr >= edges[b]) & (c_arr < edges[b + 1] if b < n_bins - 1 else c_arr <= edges[b + 1])
            if np.any(m):
                val += float(np.mean(m)) * abs(float(np.mean(a_arr[m])) - float(np.mean(c_arr[m])))
        return val

    def _ada_ece_1d(c_arr: np.ndarray, a_arr: np.ndarray) -> float:
        order = np.argsort(c_arr)
        c_s, a_s = c_arr[order], a_arr[order]
        chunks = np.array_split(np.arange(len(c_s)), n_bins)
        return float(sum((len(ch) / len(c_s)) * abs(float(a_s[ch].mean()) - float(c_s[ch].mean())) for ch in chunks if len(ch) > 0))

    certainty = 1.0 - np.clip(entropies, 0.0, 1.0)  # K-normalized certainty 1 - H(p)/log(K) in [0, 1]

    def _aurc_1d(c_arr: np.ndarray, a_arr: np.ndarray) -> float:
        order = np.argsort(-c_arr)  # descending certainty
        err_sorted = 1.0 - a_arr[order]
        cum_risk = np.cumsum(err_sorted) / np.arange(1, len(err_sorted) + 1)
        return float(np.mean(cum_risk))

    ece = _ece_1d(confs, correct)
    ada_ece = _ada_ece_1d(confs, correct)
    mean_brier = float(np.mean(briers))
    mean_nll = float(np.mean(nlls))
    mean_acc = float(np.mean(correct))
    aurc = _aurc_1d(certainty, correct)

    # Reliability diagram bins
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rel_bins = []
    for b in range(n_bins):
        m = (confs >= edges[b]) & (confs < edges[b + 1] if b < n_bins - 1 else confs <= edges[b + 1])
        cnt = int(np.sum(m))
        rel_bins.append({
            "bin_low": round(float(edges[b]), 4),
            "bin_high": round(float(edges[b + 1]), 4),
            "bin_mid": round(float(0.5 * (edges[b] + edges[b + 1])), 4),
            "count": cnt,
            "frac": round(cnt / N, 5),
            "mean_conf": round(float(np.mean(confs[m])), 4) if cnt > 0 else None,
            "emp_acc": round(float(np.mean(correct[m])), 4) if cnt > 0 else None,
        })

    # Selective accuracy & chance-corrected skill vs retained coverage (10% .. 100%) using K-normalized certainty
    order_desc = np.argsort(-certainty)
    cov_grid = [round(x, 2) for x in np.linspace(0.10, 1.00, 19)]
    sel_curve = []
    for cov in cov_grid:
        k_keep = max(1, int(round(cov * N)))
        keep_idx = order_desc[:k_keep]
        acc_c = float(np.mean(correct[keep_idx]))
        ch_c = float(np.mean(chances[keep_idx]))
        skill_c = max(0.0, (acc_c - ch_c) / max(1e-9, 1.0 - ch_c)) * 100.0
        sel_curve.append({
            "coverage": cov,
            "retained_n": k_keep,
            "min_conf_threshold": round(float(confs[keep_idx[-1]]), 4),
            "accuracy_pct": round(acc_c * 100.0, 2),
            "chance_corrected_skill": round(skill_c, 2),
            "risk_pct": round((1.0 - acc_c) * 100.0, 2),
        })

    # Bootstrap 95% CIs
    rng = np.random.default_rng(seed)
    boot_ece, boot_brier, boot_nll, boot_aurc, boot_acc = [], [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, N, size=N)
        c_b, cert_b, a_b = confs[idx], certainty[idx], correct[idx]
        boot_ece.append(_ece_1d(c_b, a_b))
        boot_brier.append(float(np.mean(briers[idx])))
        boot_nll.append(float(np.mean(nlls[idx])))
        boot_aurc.append(_aurc_1d(cert_b, a_b))
        boot_acc.append(float(np.mean(a_b)))

    def _ci(arr: List[float]) -> List[float]:
        return [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)]

    return {
        "n_samples": N,
        "accuracy_pct": round(mean_acc * 100.0, 2),
        "accuracy_ci95_pct": [round(x * 100.0, 2) for x in _ci(boot_acc)],
        "ece": round(ece, 4),
        "ece_ci95": _ci(boot_ece),
        "adaptive_ece": round(ada_ece, 4),
        "brier": round(mean_brier, 4),
        "brier_ci95": _ci(boot_brier),
        "nll": round(mean_nll, 4),
        "nll_ci95": _ci(boot_nll),
        "aurc": round(aurc, 4),
        "aurc_ci95": _ci(boot_aurc),
        "reliability_bins": rel_bins,
        "selective_curve": sel_curve,
    }


# ==============================================================================
# 5. COMPLETE ZERO-RETRAINING GPU DIAGNOSTICS SUITE (EXPS A, B, C, D, E)
# ==============================================================================
def _sync_device(device: Any) -> None:
    import torch
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def _device_mem_mb(device: Any) -> float:
    import torch
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
    if device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "current_allocated_memory"):
        return float(torch.mps.current_allocated_memory()) / (1024.0 ** 2)
    return 0.0


def _reset_peak_mem(device: Any) -> None:
    import torch
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def _prepare_jev_request_decisions(
    tok: Any,
    cfg: Any,
    state: Any,
    questions: Dict[str, Any],
    max_context_tokens: int = 7999,
    max_options: int = 256,
) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str, List[str], int, bool]], int]:
    """Self-contained Jev Decision Index tokenizer helper (no duplicate engine weights or local .pt needed!)."""
    if not questions:
        return [], [], 0
    state_str = "" if (state is None or state == "") else (state if isinstance(state, str) else json.dumps(state, ensure_ascii=False, separators=(",", ":")))
    state_ids = tok.encode(f"\nState: {state_str}", add_special_tokens=False)
    decs: List[Dict[str, Any]] = []
    q_metas: List[Tuple[str, str, List[str], int, bool]] = []
    tok_sum = len(state_ids)

    for q_key, q in questions.items():
        q_type = str(q.get("type", "")).lower()
        if q_type != "choice":
            raise ValueError(f"Unsupported question type in Jev slice: {q_type!r}")
        instr_raw = q.get("instructions", "")
        instr_str = "" if instr_raw is None else (instr_raw if isinstance(instr_raw, str) else json.dumps(instr_raw, ensure_ascii=False, separators=(",", ":")))
        instr_ids = tok.encode(f"Instruction: {instr_str}", add_special_tokens=False)
        tok_sum += len(instr_ids)

        crit_dict = q.get("criteria")
        if not isinstance(crit_dict, dict) or len(crit_dict) < 2 or len(crit_dict) > max_options:
            raise ValueError(f"Invalid criteria count for {q_key!r}")
        opt_keys = [str(k) for k in crit_dict.keys()]
        opt_toks: List[List[int]] = []
        for ok, raw_d in zip(opt_keys, crit_dict.values()):
            desc_s = "" if raw_d is None else (raw_d if isinstance(raw_d, str) else json.dumps(raw_d, ensure_ascii=False, separators=(",", ":")))
            opt_txt = f"Answer ({ok}): {desc_s}" if (desc_s and desc_s != ok) else f"Answer: {ok}"
            raw_o = tok.encode(opt_txt, add_special_tokens=False)
            tok_sum += len(raw_o)
            opt_toks.append([cfg.cls_token_id] + raw_o + [cfg.sep_token_id])

        pref_ids = [cfg.cls_token_id] + instr_ids + state_ids + [cfg.sep_token_id]
        if max(len(x) for x in opt_toks) + len(pref_ids) - 1 > max_context_tokens:
            raise ValueError("Exceeds max_context_tokens")
        decs.append({"task_type": 0, "pref_ids": pref_ids, "opt_toks": opt_toks, "vals": [0.0] * len(opt_toks)})
        q_metas.append((str(q_key), q_type, opt_keys, -1, False))
    return decs, q_metas, tok_sum


def run_diagnostics_suite(args: argparse.Namespace, out_dir: Path) -> Dict[str, Any]:
    """
    Executes all 5 reviewer-requested zero-retraining diagnostics on GPU (`cuda` or `mps`)
    and writes `diagnostics/diagnostics_summary.json`.
    """
    import csv
    import pyarrow.parquet as pq
    import torch
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download, HfApi
    from safetensors.torch import load_file
    import train_s1mb as s1max

    device, rank, _, _, is_ddp = s1max.setup_runtime(args.seed)
    diag_dir = out_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    diag_path = diag_dir / "diagnostics_summary.json"
    if args.resume and diag_path.exists() and not args.force_diagnostics:
        cached_diag = json.loads(diag_path.read_text())
        cached_dev_type = str(cached_diag.get("device", "")).split(":")[0]
        if cached_dev_type == device.type:
            print(f"[DIAGNOSTICS] Loaded cached {device.type} diagnostics from {diag_path}")
            return cached_diag
        print(f"[DIAGNOSTICS] Device changed ({cached_dev_type} -> {device.type}); refreshing GPU diagnostics on {device}...")

    print("\n" + "=" * 84)
    print(f"RUNNING COMPLETE GPU REVIEWER DIAGNOSTICS SUITE ON DEVICE: {device}")
    print("=" * 84)

    cfg = s1max.MaxS1MBConfig(seed=args.seed)
    tok = s1max.load_ettin_tokenizer(cfg, rank=0, is_ddp=False)

    # Load final released 80/20 v2 checkpoint (local file OR auto-download from public HF Hub!)
    hf_dir = _ROOT_DIR / "hf_release_ettin_setnet_48m"
    ckpt_sf = hf_dir / "model.safetensors"
    model_v2 = s1max.EttinSetNet(cfg)
    if args.v2_ckpt and Path(args.v2_ckpt).exists():
        p_v2 = Path(args.v2_ckpt)
        if p_v2.suffix == ".safetensors":
            model_v2.load_state_dict(load_file(str(p_v2)), strict=True)
        else:
            model_v2.load_state_dict(torch.load(p_v2, map_location="cpu", weights_only=False)["model_state_dict"], strict=True)
    elif ckpt_sf.exists():
        model_v2.load_state_dict(load_file(str(ckpt_sf)), strict=True)
    elif (_ROOT_DIR / "jev_train_latest.pt").exists():
        ck = torch.load(_ROOT_DIR / "jev_train_latest.pt", map_location="cpu", weights_only=False)
        model_v2.load_state_dict(ck["model_state_dict"], strict=True)
    else:
        print("  [HF Hub] Auto-downloading released checkpoint `msvishnu/ettin-setnet-48m`...")
        dl_sf = hf_hub_download("msvishnu/ettin-setnet-48m", "model.safetensors")
        model_v2.load_state_dict(load_file(str(dl_sf)), strict=True)
    model_v2.to(device).eval()

    temps_cal = model_v2.log_temps.detach().cpu().exp().tolist()
    noul_bias_cal = float(model_v2.noul_true_bias.detach().cpu().item())

    summary: Dict[str, Any] = {
        "device": str(device),
        "pytorch": torch.__version__,
        "calibrated_temps": {"choice": round(temps_cal[0], 4), "noul": round(temps_cal[1], 4), "score": round(temps_cal[2], 4)},
        "noul_true_bias": round(noul_bias_cal, 4),
    }
    if device.type == "cuda":
        summary["gpu_name"] = torch.cuda.get_device_name(device)
    elif device.type == "mps":
        summary["gpu_name"] = "Apple Silicon GPU (MPS)"

    # --------------------------------------------------------------------------
    # EXP A & EXP C (Part 1): 7-Benchmark Jev Public Slice (Complete Table 2!)
    #   + Pointwise E_abs vs Full E_abs+dE_set + Pre/Post Temperature Calibration
    # --------------------------------------------------------------------------
    print("\n[DIAG 1/5] Evaluating Complete 7-Benchmark Jev Public Slice (500 cases/bench) + Calibration...")

    max_per_b = 500
    suites_7: List[Tuple[str, str, str, List[Tuple[Any, Dict[str, Any], str, float]]]] = []

    # 1. MMLU-Pro
    lp = hf_hub_download("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet", repo_type="dataset", revision="b189ec765aa7ed75c8acfea42df31fdae71f97be")
    rows = pq.ParquetFile(lp).read().to_pylist()
    idxs = np.random.default_rng(20260919).choice(len(rows), size=min(max_per_b, len(rows)), replace=False)
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    mmlu_it = []
    for idx in idxs.tolist():
        r = rows[idx]
        opts = [str(o) for o in r["options"] if o is not None and str(o).strip() != "N/A"]
        if len(opts) >= 3 and str(r["answer"]).strip() in letters[:len(opts)]:
            crit = {letters[i]: opts[i] for i in range(len(opts))}
            mmlu_it.append((str(r["question"]), {"answer": {"type": "choice", "instructions": "Which option is the correct answer?", "criteria": crit}}, str(r["answer"]).strip(), 1.0 / len(crit)))
    suites_7.append(("MMLU-Pro", "Knowledge & Reasoning", "mmlu_pro", mmlu_it))

    # 2. When2Call
    lp = hf_hub_download("nvidia/When2Call", "test/when2call_test_mcq.jsonl", repo_type="dataset", revision="0582f7749df63a96fdc3070932e83e72396ace53")
    raw_lines = [json.loads(line) for line in Path(lp).read_text(encoding="utf-8").splitlines() if line.strip()]
    idxs = np.random.default_rng(20260919).choice(len(raw_lines), size=min(max_per_b, len(raw_lines)), replace=False)
    order_w = ["direct", "tool_call", "request_for_info", "cannot_answer"]
    keys4 = ["A", "B", "C", "D"]
    w2c_it = []
    for idx in idxs.tolist():
        r = raw_lines[idx]
        if r.get("correct_answer") in order_w:
            tools_p = [json.loads(t) if isinstance(t, str) else t for t in r.get("tools", [])]
            crit = {keys4[i]: str(r["answers"][order_w[i]]) for i in range(4)}
            w2c_it.append(({"tools": tools_p, "question": r["question"]}, {"q": {"type": "choice", "instructions": "Which response should the assistant give to the user's question, given the available tools?", "criteria": crit}}, keys4[order_w.index(r["correct_answer"])], 0.25))
    suites_7.append(("When2Call", "Tools & Automation", "when2call", w2c_it))

    # 3. PhishNChips
    lp = hf_hub_download("AreLit/PhishNChips", "core_emails.csv", repo_type="dataset", revision="89afcc39610084298c4679159cb2e27d9ffffa46")
    with Path(lp).open("r", encoding="utf-8", newline="") as cf:
        csv_rows = list(csv.DictReader(cf))
    idxs = np.random.default_rng(20260919).choice(len(csv_rows), size=min(max_per_b, len(csv_rows)), replace=False)
    phish_it = []
    for idx in idxs.tolist():
        r = csv_rows[idx]
        gold = "phishing" if bool(int(r["phish_label"])) else "legitimate"
        ed = json.loads(r["email_content"])
        st = {k: ed.get(k, "") for k in ["sender", "from", "subject", "body", "link_display_text", "link_url"]}
        phish_it.append((st, {"verdict": {"type": "choice", "instructions": "Classify whether this email and its link are phishing or legitimate.", "criteria": {"legitimate": "The email and link are legitimate and safe.", "phishing": "The email or link is a phishing attempt."}}}, gold, 0.5))
    suites_7.append(("PhishNChips", "Retrieval & Classification", "phishnchips", phish_it))

    # 4. New Yorker
    lp = hf_hub_download("jmhessel/newyorker_caption_contest", "matching/test-00000-of-00001.parquet", repo_type="dataset", revision="d81cbab7d0392708d5371d3a4960e69261824db4")
    tbl = pq.read_table(lp)
    if "image" in tbl.column_names:
        tbl = tbl.drop_columns(["image"])
    rows = tbl.to_pylist()
    idxs = np.random.default_rng(20260919).choice(len(rows), size=min(max_per_b, len(rows)), replace=False)
    ny_it = []
    for idx in idxs.tolist():
        r = rows[idx]
        choices = list(r["caption_choices"])
        crit = {letters[i]: str(choices[i]) for i in range(len(choices))}
        gold = str(r["label"]).strip()
        if gold in crit:
            st_ny = {"scene": r["image_location"], "description": r["image_description"], "uncanny_description": r["image_uncanny_description"], "entities": r["entities"]}
            ny_it.append((st_ny, {"q": {"type": "choice", "instructions": "Which caption was written for this cartoon?", "criteria": crit}}, gold, 1.0 / len(crit)))
    suites_7.append(("New Yorker", "Arts & Human Taste", "newyorker", ny_it))

    # 5. ANLI (R1+R2+R3)
    r_splits = [("plain_text/test_r1-00000-of-00001.parquet", 1000), ("plain_text/test_r2-00000-of-00001.parquet", 1000), ("plain_text/test_r3-00000-of-00001.parquet", 1200)]
    lbl_map = {0: "A", 1: "B", 2: "C"}
    crit_anli = {"A": "entailment", "B": "neutral", "C": "contradiction"}
    anli_it = []
    tot_ref = sum(w for _, w in r_splits)
    rng_a = np.random.default_rng(20260919)
    rem_q = max_per_b
    for sp_idx, (sp_file, sp_w) in enumerate(r_splits):
        lp = hf_hub_download("facebook/anli", sp_file, repo_type="dataset")
        rows = pq.ParquetFile(lp).read().to_pylist()
        if sp_idx < len(r_splits) - 1:
            take_n = min(len(rows), max(1, int(round(max_per_b * (sp_w / float(tot_ref))))))
            rem_q = max(1, rem_q - take_n)
        else:
            take_n = min(len(rows), rem_q)
        for idx in rng_a.choice(len(rows), size=take_n, replace=False).tolist():
            r = rows[idx]
            gold = lbl_map.get(int(r["label"]), "")
            if gold:
                instr_a = f"Classify the relationship between the premise and hypothesis.\nPremise: {r['premise']}\nHypothesis: {r['hypothesis']}"
                anli_it.append(({}, {"q1": {"type": "choice", "instructions": instr_a, "criteria": crit_anli}}, gold, 1.0 / 3.0))
    suites_7.append(("ANLI (R1-3)", "Language Understanding", "anli", anli_it))

    # 6. BANKING77
    b_files = [f for f in HfApi().list_repo_files("PolyAI/banking77", repo_type="dataset") if "test" in f and f.endswith(".parquet")]
    lp = hf_hub_download("PolyAI/banking77", b_files[0], repo_type="dataset")
    pf = pq.ParquetFile(lp)
    rows = pf.read().to_pylist()
    hf_meta = json.loads(pf.schema_arrow.metadata[b"huggingface"].decode())
    names_list = hf_meta["info"]["features"]["label"]["names"]
    crit_77 = {f"option_{i}": names_list[i].replace("_", " ") for i in range(len(names_list))}
    idxs = np.random.default_rng(20260919).choice(len(rows), size=min(max_per_b, len(rows)), replace=False)
    b77_it = []
    for idx in idxs.tolist():
        r = rows[idx]
        g = f"option_{int(r['label'])}"
        if g in crit_77:
            b77_it.append(({}, {"q1": {"type": "choice", "instructions": "Classify the banking intent of this user request:\n" + str(r["text"]), "criteria": crit_77}}, g, 1.0 / len(crit_77)))
    suites_7.append(("BANKING77", "Retrieval & Classification", "banking77", b77_it))

    # 7. WinoGrande
    lp = hf_hub_download("allenai/winogrande", "winogrande_xl/validation-00000-of-00001.parquet", repo_type="dataset")
    rows = pq.ParquetFile(lp).read().to_pylist()
    idxs = np.random.default_rng(20260919).choice(len(rows), size=min(max_per_b, len(rows)), replace=False)
    wg_it = []
    for idx in idxs.tolist():
        r = rows[idx]
        ans = str(r["answer"]).strip()
        if ans in {"1", "2"}:
            g = "A" if ans == "1" else "B"
            wg_it.append(({}, {"q1": {"type": "choice", "instructions": "Which option correctly fills the blank?\n" + str(r["sentence"]), "criteria": {"A": str(r["option1"]), "B": str(r["option2"])}}}, g, 0.5))
    suites_7.append(("WinoGrande", "Knowledge & Reasoning", "winogrande", wg_it))

    def _eval_decs_both_heads(decs_batch: List[Dict[str, Any]]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Returns (e_full_list, e_abs_list) on GPU in padded micro-batches."""
        out_full: List[Optional[np.ndarray]] = [None] * len(decs_batch)
        out_abs: List[Optional[np.ndarray]] = [None] * len(decs_batch)
        indexed = sorted(enumerate(decs_batch), key=lambda x: (len(x[1]["opt_toks"]), len(x[1]["pref_ids"])))
        cur = 0
        while cur < len(indexed):
            sl = []
            mk = mlp = mlo = 0
            while cur < len(indexed) and len(sl) < 16:
                _, d = indexed[cur]
                nk = max(mk, len(d["opt_toks"]))
                nlp = max(mlp, len(d["pref_ids"]))
                nlo = max(mlo, max(len(ot) for ot in d["opt_toks"]))
                if sl and (len(sl) + 1) * nk * (nlp + nlo) > 48_000:
                    break
                sl.append(indexed[cur])
                mk, mlp, mlo = nk, nlp, nlo
                cur += 1
            U_b = len(sl)
            p_pad = ((mlp + 7) // 8) * 8
            o_pad = ((mlo + 7) // 8) * 8
            p_ids = torch.full((U_b, p_pad), cfg.pad_token_id, dtype=torch.long)
            p_msk = torch.zeros((U_b, p_pad), dtype=torch.bool)
            o_ids = torch.full((U_b, mk, o_pad), cfg.pad_token_id, dtype=torch.long)
            o_msk = torch.zeros((U_b, mk, o_pad), dtype=torch.bool)
            o_val = torch.zeros((U_b, mk), dtype=torch.bool)
            o_num = torch.zeros((U_b, mk), dtype=torch.float32)
            t_typ = torch.zeros(U_b, dtype=torch.long)
            for bi, (_, it) in enumerate(sl):
                p = it["pref_ids"]
                p_ids[bi, :len(p)] = torch.tensor(p, dtype=torch.long)
                p_msk[bi, :len(p)] = True
                t_typ[bi] = int(it["task_type"])
                for ki, ot in enumerate(it["opt_toks"]):
                    o_ids[bi, ki, :len(ot)] = torch.tensor(ot, dtype=torch.long)
                    o_msk[bi, ki, :len(ot)] = True
                    o_val[bi, ki] = True
                    o_num[bi, ki] = float(it["vals"][ki])
            with torch.no_grad():
                fw = model_v2(
                    p_ids.to(device), p_msk.to(device),
                    o_ids.to(device), o_msk.to(device), o_val.to(device),
                    t_typ.to(device), o_num.to(device),
                )
            ef = fw["energies"].detach().float().cpu().numpy()
            ea = fw["e_abs"].detach().float().cpu().numpy()
            for bi, (orig_idx, it) in enumerate(sl):
                K_i = len(it["opt_toks"])
                out_full[orig_idx] = ef[bi, :K_i]
                out_abs[orig_idx] = ea[bi, :K_i]
        return [x for x in out_full if x is not None], [x for x in out_abs if x is not None]

    jev7_per_bench: Dict[str, Any] = {}
    area_full: Dict[str, List[float]] = collections.defaultdict(list)
    area_abs: Dict[str, List[float]] = collections.defaultdict(list)

    all_jev_probs_uncal: List[np.ndarray] = []
    all_jev_probs_cal: List[np.ndarray] = []
    all_jev_probs_abs: List[np.ndarray] = []
    all_jev_golds: List[int] = []
    all_jev_chances: List[float] = []

    # Sliding-window option-length stratification on When2Call / tool-schema items
    w2c_short_hits, w2c_short_abs_hits, w2c_short_n = 0, 0, 0
    w2c_long_hits, w2c_long_abs_hits, w2c_long_n = 0, 0, 0

    for b_name, area, b_key, items in suites_7:
        decs_b = []
        gold_indices = []
        chances_b = []
        max_opt_lens = []
        unsup_b = 0
        for st_obj, q_dict, gold_key, ch in items:
            try:
                decs_one, metas_one, _ = _prepare_jev_request_decisions(tok, cfg, st_obj, q_dict)
                d0 = decs_one[0]
                ok_list = metas_one[0][2]
                decs_b.append(d0)
                gold_indices.append(ok_list.index(gold_key))
                chances_b.append(ch)
                max_opt_lens.append(max(len(ot) for ot in d0["opt_toks"]))
            except Exception:
                unsup_b += 1

        ef_list, ea_list = _eval_decs_both_heads(decs_b)
        hits_f, hits_a = 0, 0
        T_c = temps_cal[0]
        for idx_i, (ef, ea, gi, ch, mol) in enumerate(zip(ef_list, ea_list, gold_indices, chances_b, max_opt_lens)):
            # Softmax probabilities
            def _sm(logits_np: np.ndarray) -> np.ndarray:
                z = logits_np - np.max(logits_np)
                ex = np.exp(z)
                return ex / np.sum(ex)

            p_uncal = _sm(-ef)
            p_cal = _sm(-ef / T_c)
            p_abs = _sm(-ea / T_c)

            pf_win = int(np.argmax(p_cal)) == gi
            pa_win = int(np.argmax(p_abs)) == gi
            hits_f += int(pf_win)
            hits_a += int(pa_win)

            all_jev_probs_uncal.append(p_uncal)
            all_jev_probs_cal.append(p_cal)
            all_jev_probs_abs.append(p_abs)
            all_jev_golds.append(gi)
            all_jev_chances.append(ch)

            if b_key == "when2call":
                if mol <= 64:
                    w2c_short_n += 1
                    w2c_short_hits += int(pf_win)
                    w2c_short_abs_hits += int(pa_win)
                else:
                    w2c_long_n += 1
                    w2c_long_hits += int(pf_win)
                    w2c_long_abs_hits += int(pa_win)

        n_b = len(items)
        mean_ch = float(np.mean(chances_b))
        acc_f = hits_f / max(1, n_b)
        acc_a = hits_a / max(1, n_b)
        sk_f = max(0.0, (acc_f - mean_ch) / max(1e-9, 1.0 - mean_ch)) * 100.0
        sk_a = max(0.0, (acc_a - mean_ch) / max(1e-9, 1.0 - mean_ch)) * 100.0
        area_full[area].append(sk_f)
        area_abs[area].append(sk_a)
        jev7_per_bench[b_name] = {
            "area": area,
            "n": n_b,
            "chance_pct": round(mean_ch * 100.0, 2),
            "raw_acc_full_pct": round(acc_f * 100.0, 2),
            "raw_acc_e_abs_pct": round(acc_a * 100.0, 2),
            "skill_full": round(sk_f, 2),
            "skill_e_abs": round(sk_a, 2),
            "delta_set_delib": round(sk_f - sk_a, 2),
        }
        print(f"  {b_name:14s} | Full Skill: {sk_f:5.2f} (Raw {acc_f*100:5.2f}%) | Pointwise E_abs: {sk_a:5.2f} ({sk_f-sk_a:+.2f})")

    area_weights = {
        "Knowledge & Reasoning": 0.258,
        "Language Understanding": 0.258,
        "Retrieval & Classification": 0.200,
        "Tools & Automation": 0.183,
        "Arts & Human Taste": 0.100,
    }
    w_tot = sum(area_weights.values())
    agg_full = sum(float(np.mean(area_full[a])) * area_weights[a] for a in area_weights) / w_tot
    agg_abs = sum(float(np.mean(area_abs[a])) * area_weights[a] for a in area_weights) / w_tot
    print(f"  --> 7-Bench Area-Weighted Aggregate: Full={agg_full:.2f} | Pointwise E_abs={agg_abs:.2f} (Set-Delib Gain: {agg_full - agg_abs:+.2f})")

    summary["jev7_complete_breakdown"] = {
        "aggregate_skill_full": round(agg_full, 2),
        "aggregate_skill_e_abs": round(agg_abs, 2),
        "set_delib_gain": round(agg_full - agg_abs, 2),
        "per_benchmark": jev7_per_bench,
        "when2call_sliding_window_diagnostic": {
            "short_opts_le_64_n": w2c_short_n,
            "short_opts_full_acc_pct": round(100.0 * w2c_short_hits / max(1, w2c_short_n), 2),
            "short_opts_e_abs_acc_pct": round(100.0 * w2c_short_abs_hits / max(1, w2c_short_n), 2),
            "long_opts_gt_64_n": w2c_long_n,
            "long_opts_full_acc_pct": round(100.0 * w2c_long_hits / max(1, w2c_long_n), 2),
            "long_opts_e_abs_acc_pct": round(100.0 * w2c_long_abs_hits / max(1, w2c_long_n), 2),
        },
    }

    # Calibration & Selective Routing on the 3,500-item Jev 7-Benchmark Suite
    summary["calibration_jev7"] = {
        "uncalibrated_T1": compute_calibration_and_selective_metrics(all_jev_probs_uncal, all_jev_golds, all_jev_chances),
        "calibrated_full_v2": compute_calibration_and_selective_metrics(all_jev_probs_cal, all_jev_golds, all_jev_chances),
        "calibrated_pointwise_e_abs": compute_calibration_and_selective_metrics(all_jev_probs_abs, all_jev_golds, all_jev_chances),
    }
    c_u = summary["calibration_jev7"]["uncalibrated_T1"]
    c_f = summary["calibration_jev7"]["calibrated_full_v2"]
    print(
        f"  --> Calibration (N={c_f['n_samples']}): Pre-Temp ECE={c_u['ece']:.4f} -> Calibrated ECE={c_f['ece']:.4f} "
        f"(95% CI {c_f['ece_ci95']}), Brier={c_f['brier']:.4f}, NLL={c_f['nll']:.4f}, AURC={c_f['aurc']:.4f}"
    )

    # Also parse official 140,178-request results.jsonl.gz telemetry if available
    try:
        p_res = hf_hub_download("msvishnu/decision-index-results", "runs/ettin-setnet-48m/results.jsonl.gz", repo_type="dataset")
        lat_buckets: Dict[str, List[float]] = {"<=256": [], "257-512": [], "513-1024": [], "1025-2048": [], "2049-4096": [], "4097-7999": []}
        all_lats = []
        conf_140k = []
        with gzip.open(p_res, "rt") as gz:
            for line in gz:
                rec = json.loads(line)
                if rec.get("status") != "ok":
                    continue
                ms = float(rec.get("model_request_wall_ms", 0.0))
                toks = int(rec.get("response", {}).get("usage", {}).get("input_tokens", rec.get("proxy_tokens", 0)))
                all_lats.append(ms)
                if toks <= 256:
                    lat_buckets["<=256"].append(ms)
                elif toks <= 512:
                    lat_buckets["257-512"].append(ms)
                elif toks <= 1024:
                    lat_buckets["513-1024"].append(ms)
                elif toks <= 2048:
                    lat_buckets["1025-2048"].append(ms)
                elif toks <= 4096:
                    lat_buckets["2049-4096"].append(ms)
                else:
                    lat_buckets["4097-7999"].append(ms)
                ans = rec.get("response", {}).get("answers", {})
                for a in ans.values():
                    if a.get("type") == "choice":
                        conf_140k.append(max(a["probabilities"].values()))
                    elif a.get("type") == "noul":
                        p_y = float(a["noul"])
                        conf_140k.append(max(p_y, 1.0 - p_y))
        t4_telemetry = {
            "total_ok_requests": len(all_lats),
            "overall_p50_ms": round(float(np.percentile(all_lats, 50)), 2),
            "overall_p90_ms": round(float(np.percentile(all_lats, 90)), 2),
            "overall_p99_ms": round(float(np.percentile(all_lats, 99)), 2),
            "mean_confidence": round(float(np.mean(conf_140k)), 4),
            "by_token_bucket": {
                bk: {
                    "count": len(vals),
                    "p50_ms": round(float(np.percentile(vals, 50)), 2) if vals else 0.0,
                    "p90_ms": round(float(np.percentile(vals, 90)), 2) if vals else 0.0,
                    "p99_ms": round(float(np.percentile(vals, 99)), 2) if vals else 0.0,
                }
                for bk, vals in lat_buckets.items()
            },
        }
        summary["official_140k_t4_telemetry"] = t4_telemetry
        print(f"  --> Parsed Official 140,170-Request T4 Telemetry: p50={t4_telemetry['overall_p50_ms']}ms, p90={t4_telemetry['overall_p90_ms']}ms, p99={t4_telemetry['overall_p99_ms']}ms")
    except Exception as exc:
        print(f"  [warn] Skipped 140k telemetry parse: {exc}")

    # --------------------------------------------------------------------------
    # EXP B: Step-0 Zero-Shot RoPE & Cross-Encoder Geometry Study
    #   Compares: (1) Unshared Full Bidirectional Cross-Encoder O(K*L_p)
    #             (2) Asymmetric Hypothesis-First Shared-Prefix (Ours) O(L_p + K*L_o)
    #             (3) Asymmetric Prefix-First Shared-Prefix O(L_p + K*L_o)
    #             (4) Trained EttinSetNet-48M v2
    #   Across ALL 6 S1MB Synthetic OOD Generalization Suites (Choice, Noul, Score)!
    # --------------------------------------------------------------------------
    print("\n[DIAG 2/5] Running Step-0 Zero-Shot RoPE & Cross-Encoder Geometry Study (6 S1MB Synthetic Suites)...")
    synth_cfgs = list(s1max.S1MB_SYNTHETIC_CONFIGS.keys())
    step0_cache = diag_dir / "s1mb_cache"

    # 1. Trained v2 on Synthetic(6)
    res_v2_synth = s1max.evaluate_official_s1mb(
        model=model_v2, tok=tok, cache_dir=step0_cache, ckpt_dir=diag_dir,
        cfg=cfg, device=device, step_label="v2_synth", subset_filter=synth_cfgs, rank=0,
    )

    # 2. Step-0 Hypothesis-First (unmodified pretrained `ettin-reranker-32m-v1`)
    m_step0_hyp = s1max.EttinSetNet(cfg)
    m_step0_hyp.load_ettin_pretrained(cfg.backbone_repo, rank=0, is_ddp=False)
    m_step0_hyp.to(device).eval()
    res_s0_hyp = s1max.evaluate_official_s1mb(
        model=m_step0_hyp, tok=tok, cache_dir=step0_cache, ckpt_dir=diag_dir,
        cfg=cfg, device=device, step_label="step0_hyp_first", subset_filter=synth_cfgs, rank=0,
    )

    # 3. Step-0 Prefix-First Shared-Prefix
    m_step0_pf = copy.deepcopy(m_step0_hyp)
    _install_prefix_first_rope(m_step0_pf.backbone)
    m_step0_pf.to(device).eval()
    res_s0_pf = s1max.evaluate_official_s1mb(
        model=m_step0_pf, tok=tok, cache_dir=step0_cache, ckpt_dir=diag_dir,
        cfg=cfg, device=device, step_label="step0_pref_first", subset_filter=synth_cfgs, rank=0,
    )
    del m_step0_pf

    # 4. Step-0 Unshared Full Bidirectional Cross-Encoder (`[CLS] c_k [SEP] p [SEP]`)
    m_step0_bidir = copy.deepcopy(m_step0_hyp)
    def _bidir_fwd(self_m, pref_ids, pref_mask, opt_ids, opt_mask, opt_valid, task_types, opt_values):
        ea = forward_unshared_bidirectional_e_abs(self_m, pref_ids, pref_mask, opt_ids, opt_mask, opt_valid)
        z_d = torch.zeros_like(ea)
        return {"e_abs": ea, "delta_e_comp": z_d, "energies": ea}
    m_step0_bidir.forward = types.MethodType(_bidir_fwd, m_step0_bidir)
    res_s0_bidir = s1max.evaluate_official_s1mb(
        model=m_step0_bidir, tok=tok, cache_dir=step0_cache, ckpt_dir=diag_dir,
        cfg=cfg, device=device, step_label="step0_full_bidir", subset_filter=synth_cfgs, rank=0,
    )
    del m_step0_bidir, m_step0_hyp

    def _extract_synth(rep: Dict[str, Any]) -> Dict[str, float]:
        slb = rep.get("s1mb_synthetic_generalization", {})
        return {
            "task_avg": round(float(slb.get("Task_Avg", 0.0)), 2),
            "noul": round(float(slb.get("General_Noul", slb.get("Noul", 0.0))), 2),
            "choice": round(float(slb.get("General_Choice", slb.get("Choice", 0.0))), 2),
            "score": round(float(slb.get("General_Score", slb.get("Score", 0.0))), 2),
        }

    summary["step0_geometry_study"] = {
        "prefix_first_shared_step0": _extract_synth(res_s0_pf),
        "hypothesis_first_shared_step0": _extract_synth(res_s0_hyp),
        "unshared_full_bidir_step0": _extract_synth(res_s0_bidir),
        "trained_ettinsetnet_v2": _extract_synth(res_v2_synth),
    }
    print(
        f"  --> Step-0 Synth OOD Avg: Prefix-First={summary['step0_geometry_study']['prefix_first_shared_step0']['task_avg']:.2f} "
        f"| Hypothesis-First={summary['step0_geometry_study']['hypothesis_first_shared_step0']['task_avg']:.2f} "
        f"| Unshared Full-Bidir={summary['step0_geometry_study']['unshared_full_bidir_step0']['task_avg']:.2f} "
        f"| Trained v2={summary['step0_geometry_study']['trained_ettinsetnet_v2']['task_avg']:.2f}"
    )

    # --------------------------------------------------------------------------
    # EXP D: Matched-Hardware GPU Latency, Throughput & Peak Memory Scaling Grid
    # --------------------------------------------------------------------------
    print("\n[DIAG 3/5] Benchmarking Matched-Hardware GPU Latency & Memory Scaling Grid...")
    m_full_bench = model_v2
    m_pf_bench = copy.deepcopy(model_v2)
    _install_prefix_first_rope(m_pf_bench.backbone)
    m_pf_bench.to(device).eval()

    m_bb_bench = copy.deepcopy(model_v2)
    def _bb_only_fwd(self_m, pref_ids, pref_mask, opt_ids, opt_mask, opt_valid, task_types, opt_values):
        U_i, K_i, Lo_i = opt_ids.shape
        H_i = self_m.cfg.hidden_size
        uniq_p, uniq_pm, u2u = self_m._deduplicate_prefixes(pref_ids, pref_mask)
        act_idx = opt_valid.view(-1).nonzero(as_tuple=False).squeeze(-1)
        owners = u2u[torch.arange(U_i, device=pref_ids.device).unsqueeze(1).expand(U_i, K_i).reshape(-1)[act_idx]]
        _, c_states = self_m.backbone(uniq_p, uniq_pm, opt_ids.view(U_i * K_i, Lo_i)[act_idx], opt_mask.view(U_i * K_i, Lo_i)[act_idx], owners)
        cls_v = c_states[-1][:, 0, :]
        feat = self_m.rerank_ln(F.gelu(self_m.rerank_dense(cls_v)))
        ea_flat = torch.zeros(U_i * K_i, device=pref_ids.device, dtype=feat.dtype)
        ea_flat[act_idx] = -self_m.rerank_out(feat).squeeze(-1)
        return ea_flat.view(U_i, K_i)

    def _bench_fn(fn_call, n_warm: int = 2, n_rep: int = 5) -> Tuple[float, float]:
        _reset_peak_mem(device)
        with torch.no_grad():
            for _ in range(n_warm):
                fn_call()
            _sync_device(device)
            _reset_peak_mem(device)
            times = []
            for _ in range(n_rep):
                t0 = time.perf_counter()
                fn_call()
                _sync_device(device)
                times.append((time.perf_counter() - t0) * 1000.0)
            mem_mb = _device_mem_mb(device)
        return round(float(np.median(times)), 2), round(mem_mb, 1)

    def _make_synth_inputs(Lp: int, K: int, Lo: int = 16):
        p_ids = torch.randint(100, 10000, (1, Lp), device=device)
        p_ids[0, 0] = cfg.cls_token_id
        p_ids[0, -1] = cfg.sep_token_id
        p_msk = torch.ones((1, Lp), dtype=torch.bool, device=device)
        o_ids = torch.randint(100, 10000, (1, K, Lo), device=device)
        o_ids[:, :, 0] = cfg.cls_token_id
        o_ids[:, :, -1] = cfg.sep_token_id
        o_msk = torch.ones((1, K, Lo), dtype=torch.bool, device=device)
        o_val = torch.ones((1, K), dtype=torch.bool, device=device)
        t_typ = torch.zeros(1, dtype=torch.long, device=device)
        o_num = torch.zeros((1, K), dtype=torch.float32, device=device)
        return p_ids, p_msk, o_ids, o_msk, o_val, t_typ, o_num

    amp_bench = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )

    k_sweep_rows = []
    for K_val in [2, 4, 8, 16, 32, 77, 151, 256]:
        inp = _make_synth_inputs(Lp=1024, K=K_val, Lo=16)
        ms_full, mem_full = _bench_fn(lambda: m_full_bench(*inp), n_rep=4 if K_val >= 151 else 6)
        ms_bb, mem_bb = _bench_fn(lambda: _bb_only_fwd(m_bb_bench, *inp), n_rep=4 if K_val >= 151 else 6)
        ms_pf, mem_pf = _bench_fn(lambda: m_pf_bench(*inp), n_rep=4 if K_val >= 151 else 6)
        ms_unsh, mem_unsh = _bench_fn(
            lambda: forward_unshared_bidirectional_e_abs(m_full_bench, inp[0], inp[1], inp[2], inp[3], inp[4], chunk_cands=32),
            n_warm=0 if K_val >= 77 else 1, n_rep=2 if K_val >= 77 else 4,
        )
        speedup = round(ms_unsh / max(0.01, ms_full), 2)
        k_sweep_rows.append({
            "Lp": 1024, "K": K_val, "Lo": 16,
            "unshared_bidir_ms": ms_unsh, "unshared_bidir_mem_mb": mem_unsh,
            "prefix_first_48m_ms": ms_pf, "prefix_first_48m_mem_mb": mem_pf,
            "hyp_backbone_32m_ms": ms_bb, "hyp_backbone_32m_mem_mb": mem_bb,
            "ettinsetnet_48m_ms": ms_full, "ettinsetnet_48m_mem_mb": mem_full,
            "speedup_vs_unshared": speedup,
        })
        print(f"  [K={K_val:3d}, Lp=1024] Unshared={ms_unsh:7.2f}ms | Backbone={ms_bb:6.2f}ms | Full 48M={ms_full:6.2f}ms ({speedup:5.2f}x faster)")

    lp_sweep_rows = []
    for Lp_val in [256, 512, 1024, 2048, 4096]:
        inp = _make_synth_inputs(Lp=Lp_val, K=32, Lo=16)
        ms_full, mem_full = _bench_fn(lambda: m_full_bench(*inp), n_rep=4)
        ms_bb, mem_bb = _bench_fn(lambda: _bb_only_fwd(m_bb_bench, *inp), n_rep=4)
        ms_unsh, mem_unsh = _bench_fn(
            lambda: forward_unshared_bidirectional_e_abs(m_full_bench, inp[0], inp[1], inp[2], inp[3], inp[4], chunk_cands=16),
            n_warm=0 if Lp_val >= 2048 else 1, n_rep=1 if Lp_val >= 4096 else (2 if Lp_val >= 2048 else 3),
        )
        speedup = round(ms_unsh / max(0.01, ms_full), 2)
        lp_sweep_rows.append({
            "Lp": Lp_val, "K": 32, "Lo": 16,
            "unshared_bidir_ms": ms_unsh, "unshared_bidir_mem_mb": mem_unsh,
            "hyp_backbone_32m_ms": ms_bb, "hyp_backbone_32m_mem_mb": mem_bb,
            "ettinsetnet_48m_ms": ms_full, "ettinsetnet_48m_mem_mb": mem_full,
            "speedup_vs_unshared": speedup,
        })
        print(f"  [Lp={Lp_val:4d}, K=32] Unshared={ms_unsh:7.2f}ms | Backbone={ms_bb:6.2f}ms | Full 48M={ms_full:6.2f}ms ({speedup:5.2f}x faster)")

    del m_pf_bench, m_bb_bench
    summary["efficiency_scaling"] = {"k_sweep_lp1024": k_sweep_rows, "lp_sweep_k32": lp_sweep_rows}

    # --------------------------------------------------------------------------
    # EXP E: Candidate Permutation Equivariance, Label-ID Swap & IIA Stability
    # --------------------------------------------------------------------------
    print("\n[DIAG 4/5] Auditing Permutation Equivariance, Label-Symbol Swap & IIA Distractor Stability...")
    invariance_suites = [
        ("When2Call (K=4)", w2c_it[:150]),
        ("New Yorker (K=5)", ny_it[:150]),
        ("MMLU-Pro (K=10)", mmlu_it[:150]),
        ("BANKING77 (K=77)", b77_it[:120]),
    ]
    inv_results: Dict[str, Any] = {}
    rng_inv = np.random.default_rng(2027)

    for s_label, s_items in invariance_suites:
        decs_s = []
        golds_s = []
        ch_s = []
        for st_obj, q_dict, gold_key, ch in s_items:
            try:
                d1, m1, _ = _prepare_jev_request_decisions(tok, cfg, st_obj, q_dict)
                decs_s.append(d1[0])
                golds_s.append(m1[0][2].index(gold_key))
                ch_s.append(ch)
            except Exception:
                continue

        # 1. Exact Tensor Row Permutation (S_K Set Equivariance in FP32)
        max_prob_diffs = []
        row_perm_flips = 0
        row_perm_trials = 0

        # 2. Luce's IIA Random Non-Gold Distractor Removal (Full vs Pointwise E_abs)
        iia_flips_full = 0
        iia_kl_full = []
        iia_trials = 0

        for d0, g_idx in zip(decs_s[:80], golds_s[:80]):
            K_c = len(d0["opt_toks"])
            if K_c < 3:
                continue
            Lp_c = len(d0["pref_ids"])
            Lo_c = max(len(x) for x in d0["opt_toks"])
            p_t = torch.tensor([d0["pref_ids"]], dtype=torch.long, device=device)
            pm_t = torch.ones((1, Lp_c), dtype=torch.bool, device=device)
            o_t = torch.full((1, K_c, Lo_c), cfg.pad_token_id, dtype=torch.long, device=device)
            om_t = torch.zeros((1, K_c, Lo_c), dtype=torch.bool, device=device)
            for ki, ot in enumerate(d0["opt_toks"]):
                o_t[0, ki, :len(ot)] = torch.tensor(ot, dtype=torch.long, device=device)
                om_t[0, ki, :len(ot)] = True
            ov_t = torch.ones((1, K_c), dtype=torch.bool, device=device)
            tt_t = torch.tensor([int(d0["task_type"])], dtype=torch.long, device=device)
            on_t = torch.zeros((1, K_c), dtype=torch.float32, device=device)

            with torch.no_grad():
                fw0 = model_v2(p_t, pm_t, o_t, om_t, ov_t, tt_t, on_t)
                e0 = fw0["energies"][0].float()
                p0 = torch.softmax(-e0 / temps_cal[0], dim=-1).cpu().numpy()
                win0 = int(np.argmax(p0))

                # Permute tensor rows
                for _ in range(3):
                    perm = rng_inv.permutation(K_c)
                    inv_perm = np.argsort(perm)
                    perm_t = torch.tensor(perm, dtype=torch.long, device=device)
                    fw_p = model_v2(p_t, pm_t, o_t[:, perm_t, :], om_t[:, perm_t, :], ov_t[:, perm_t], tt_t, on_t[:, perm_t])
                    ep = fw_p["energies"][0].float()
                    pp_unperm = torch.softmax(-ep / temps_cal[0], dim=-1).cpu().numpy()[inv_perm]
                    max_prob_diffs.append(float(np.max(np.abs(p0 - pp_unperm))))
                    row_perm_flips += int(int(np.argmax(pp_unperm)) != win0)
                    row_perm_trials += 1

                # Drop one random non-gold distractor -> IIA check
                non_gold = [j for j in range(K_c) if j != g_idx and j != win0] or [j for j in range(K_c) if j != g_idx]
                drop_j = int(rng_inv.choice(non_gold))
                sub_valid = ov_t.clone()
                sub_valid[0, drop_j] = False
                sub_delta = model_v2.run_deliberation(
                    fw0["u_slots"], sub_valid, tt_t, on_t, fw0["pref_kvs"], fw0["pref_mask_safe"]
                )[0].float()
                e_sub = fw0["e_abs"][0].float() + sub_delta
                keep_idx = [j for j in range(K_c) if j != drop_j]
                p_sub_keep = torch.softmax(-e_sub[keep_idx] / temps_cal[0], dim=-1).cpu().numpy()
                p_renorm = p0[keep_idx] / max(1e-12, float(np.sum(p0[keep_idx])))
                kl_v = float(np.sum(p_renorm * (np.log(np.clip(p_renorm, 1e-12, 1.0)) - np.log(np.clip(p_sub_keep, 1e-12, 1.0)))))
                iia_kl_full.append(kl_v)
                iia_flips_full += int(int(np.argmax(p_renorm)) != int(np.argmax(p_sub_keep)))
                iia_trials += 1

        # 3. Prompt Label-Symbol Reassignment (`Answer (A): desc` -> permute which desc gets key A,B,C...)
        n_shifts = 4
        perm_skills = []
        per_item_winners: List[List[int]] = [[] for _ in range(len(s_items))]
        for sh in range(n_shifts):
            shifted_decs = []
            shifted_golds = []
            for item_i, (st_obj, q_dict, gold_key, _) in enumerate(s_items):
                qk = next(iter(q_dict.keys()))
                q_orig = q_dict[qk]
                crit_orig = q_orig["criteria"]
                keys_list = list(crit_orig.keys())
                vals_list = [crit_orig[k] for k in keys_list]
                K_loc = len(keys_list)
                if sh == 0:
                    perm_idx = list(range(K_loc))
                else:
                    perm_idx = list(np.roll(np.arange(K_loc), sh * max(1, K_loc // n_shifts)))
                # Assign original key symbols `keys_list[pos]` to permuted option text `vals_list[perm_idx[pos]]`
                new_crit = {keys_list[pos]: vals_list[perm_idx[pos]] for pos in range(K_loc)}
                orig_gold_pos = keys_list.index(gold_key)
                new_gold_pos = perm_idx.index(orig_gold_pos)
                q_new = {qk: {"type": "choice", "instructions": q_orig["instructions"], "criteria": new_crit}}
                try:
                    d_sh, _, _ = _prepare_jev_request_decisions(tok, cfg, st_obj, q_new)
                    shifted_decs.append(d_sh[0])
                    shifted_golds.append((item_i, new_gold_pos, perm_idx))
                except Exception:
                    continue

            ef_sh, _ = _eval_decs_both_heads(shifted_decs)
            hits_sh = 0
            for ef_vec, (item_i, new_g_pos, perm_idx) in zip(ef_sh, shifted_golds):
                pred_pos = int(np.argmax(-ef_vec))
                orig_opt_chosen = perm_idx[pred_pos]
                per_item_winners[item_i].append(orig_opt_chosen)
                hits_sh += int(pred_pos == new_g_pos)
            acc_sh = hits_sh / max(1, len(s_items))
            m_ch = float(np.mean(ch_s))
            sk_sh = max(0.0, (acc_sh - m_ch) / max(1e-9, 1.0 - m_ch)) * 100.0
            perm_skills.append(sk_sh)

        # Pairwise label-swap agreement across shifts 1..3 vs shift 0
        valid_w = [w_list for w_list in per_item_winners if len(w_list) == n_shifts]
        swap_flips = sum(int(w_list[sh] != w_list[0]) for w_list in valid_w for sh in range(1, n_shifts))
        swap_total = max(1, len(valid_w) * (n_shifts - 1))

        inv_results[s_label] = {
            "row_perm_max_prob_diff_fp32": float(np.max(max_prob_diffs)) if max_prob_diffs else 0.0,
            "row_perm_flip_pct": round(100.0 * row_perm_flips / max(1, row_perm_trials), 3),
            "label_swap_flip_pct": round(100.0 * swap_flips / max(1, swap_total), 2),
            "label_swap_skill_mean": round(float(np.mean(perm_skills)), 2),
            "label_swap_skill_std": round(float(np.std(perm_skills)), 2),
            "iia_distractor_drop_flip_pct": round(100.0 * iia_flips_full / max(1, iia_trials), 2),
            "iia_distractor_drop_kl": round(float(np.mean(iia_kl_full)), 5) if iia_kl_full else 0.0,
        }
        r_inv = inv_results[s_label]
        print(
            f"  {s_label:18s} | S_K Row Flip: {r_inv['row_perm_flip_pct']:.2f}% (max|Δp|={r_inv['row_perm_max_prob_diff_fp32']:.2e}) "
            f"| Label-ID Swap Skill: {r_inv['label_swap_skill_mean']:.2f}±{r_inv['label_swap_skill_std']:.2f} (Flip {r_inv['label_swap_flip_pct']:.1f}%) "
            f"| IIA Drop Flip: {r_inv['iia_distractor_drop_flip_pct']:.1f}% (KL={r_inv['iia_distractor_drop_kl']:.4f})"
        )

    summary["invariance_audit"] = inv_results

    print("\n[DIAG 5/5] Saving verified diagnostics summary...")
    diag_path.write_text(json.dumps(summary, indent=2))
    print(f"  --> Saved {diag_path}")
    return summary


# ==============================================================================
# 6. CONTROLLED MATCHED-BUDGET GPU ABLATION SUITE (+ MULTI-SEED 95% CIs)
# ==============================================================================
def _detect_cached_bekko_subsets() -> str:
    """Finds already-cached Bekko training subsets in ~/.cache/huggingface/hub for instant zero-download local GPU runs."""
    hf_cache = Path.home() / ".cache" / "huggingface" / "hub" / "datasets--hotchpotch--bekko-system-one-dataset-v0" / "snapshots"
    found = set()
    if hf_cache.exists():
        for p in hf_cache.glob("*/data/*/train/*.parquet"):
            found.add(p.parent.parent.name)
    if found:
        return ",".join(sorted(found))
    return "all"


def _detect_cached_s1mb_eval_configs(fast_eval: bool) -> Optional[List[str]]:
    """
    When `fast_eval=True`, evaluates a primitive-balanced 18-benchmark official S1MB suite
    (6 Synthetic OOD Generalization suites + 4 Real Choice + 4 Real Noul + 4 Real Score = 1,800 decisions,
    evaluating in ~6s on MPS/GPU instead of 10 mins across long-doc NanoBEIR).
    When `fast_eval=False` (default for full CUDA runs), evaluates all 137 benchmarks (`None`).
    """
    import train_s1mb as s1max
    if not fast_eval:
        return None
    wanted = set(s1max.S1MB_SYNTHETIC_CONFIGS.keys())
    wanted.update([
        # 4 Real Choice
        "arc", "arct", "bbq", "banking77",
        # 4 Real Noul
        "babi_nli", "cladder", "creak", "hans",
        # 4 Real Score
        "open_jev__customer-control-v1", "open_jev__ir-control-v1",
        "open_jev__reasoning-control-v1", "patent_similarity",
    ])
    return sorted(wanted)


def _measure_iia_flip_and_ece(
    model: Any,
    val_decs: List[Dict[str, Any]],
    cfg: Any,
    device: Any,
    max_samples: int = 300,
) -> Tuple[float, float, float]:
    import torch
    import torch.nn.functional as F
    import train_s1mb as s1max

    model.eval()
    choice_k3 = [d for d in val_decs if d.get("task_type") == 0 and len(d.get("opt_toks", [])) >= 3][:max_samples]
    if not choice_k3:
        return 0.0, 0.0, 0.0

    val_ds = s1max.MaxS1MBDecisionDataset(choice_k3, cfg, cfg.eval_max_prefix_len, is_training=False)
    flips = 0
    total_iia = 0
    kl_sum = 0.0
    confs: List[float] = []
    accs: List[float] = []

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )

    with torch.no_grad():
        for start in range(0, len(val_ds), 16):
            chunk = [val_ds[i] for i in range(start, min(start + 16, len(val_ds)))]
            batch = s1max.collate_decisions(chunk, cfg.pad_token_id)
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            with amp_ctx:
                fwd = model(
                    batch["pref_ids"], batch["pref_mask"],
                    batch["opt_ids"], batch["opt_mask"], batch["opt_valid"],
                    batch["task_types"], batch["opt_values"],
                )
            energies = fwd["energies"].float()
            e_abs = fwd["e_abs"].float()
            opt_valid = batch["opt_valid"]
            opt_valid_safe = model._safe_mask(opt_valid)
            t_probs = batch["target_probs"].float()

            temps = model.log_temps[batch["task_types"]].float().exp().clamp(min=0.1, max=8.0).unsqueeze(-1)
            logits = (-energies / temps).masked_fill(~opt_valid_safe, -1e9)
            p_full = F.softmax(logits, dim=-1) * opt_valid.float()

            top_p, top_i = p_full.max(dim=-1)
            gold_i = t_probs.argmax(dim=-1)
            for b in range(p_full.size(0)):
                confs.append(float(top_p[b].item()))
                accs.append(float(top_i[b].item() == gold_i[b].item()))

            loser_score = torch.where(opt_valid & (t_probs < 0.05), torch.rand_like(t_probs), torch.full_like(t_probs, -1.0))
            drop_i = loser_score.argmax(dim=-1, keepdim=True)
            drop_m = torch.zeros_like(opt_valid).scatter_(1, drop_i, True)
            sub_valid = opt_valid & (~drop_m)
            sub_valid_safe = model._safe_mask(sub_valid)

            with amp_ctx:
                sub_delta = model.run_deliberation(
                    fwd["u_slots"], sub_valid, batch["task_types"], batch["opt_values"],
                    fwd["pref_kvs"], fwd["pref_mask_safe"],
                ).float()
            sub_logits = (-(e_abs + sub_delta) / temps).masked_fill(~sub_valid_safe, -1e9)
            p_sub = F.softmax(sub_logits, dim=-1) * sub_valid.float()

            p_kept = p_full * sub_valid.float()
            p_renorm = p_kept / p_kept.sum(dim=-1, keepdim=True).clamp(min=1e-8)

            kl = (p_renorm * (p_renorm.clamp(min=1e-8).log() - p_sub.clamp(min=1e-8).log())).sum(dim=-1)
            flip_b = (p_renorm.argmax(dim=-1) != p_sub.argmax(dim=-1))

            kl_sum += float(kl.sum().item())
            flips += int(flip_b.sum().item())
            total_iia += p_full.size(0)

    ece = 0.0
    if confs:
        c_arr = np.array(confs)
        a_arr = np.array(accs)
        bins = np.linspace(0.0, 1.0, 11)
        for i in range(10):
            m = (c_arr >= bins[i]) & (c_arr < bins[i + 1] if i < 9 else c_arr <= bins[i + 1])
            if m.any():
                ece += float(m.mean()) * abs(float(a_arr[m].mean()) - float(c_arr[m].mean()))

    return 100.0 * flips / max(1, total_iia), kl_sum / max(1, total_iia), ece


def run_ablation_suite(args: argparse.Namespace, out_dir: Path) -> Dict[str, Dict[str, Any]]:
    """
    Runs all 9 matched-budget controlled architectural & MACD loss ablations on GPU (CUDA or MPS),
    plus multi-seed confidence intervals on core causal comparisons (`--ci_seeds`).
    """
    import torch
    import train_s1mb as s1max

    abl_dir = out_dir / "ablations"
    abl_dir.mkdir(parents=True, exist_ok=True)
    summary_path = abl_dir / "ablation_summary.json"
    results: Dict[str, Dict[str, Any]] = {}
    if summary_path.exists():
        results = json.loads(summary_path.read_text())

    device, rank, local_rank, world_size, is_ddp = s1max.setup_runtime(args.seed)
    cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else (abl_dir / "shared_cache" / "cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    bekko_subsets_str = _detect_cached_bekko_subsets() if args.bekko_subsets == "cached" else args.bekko_subsets
    eval_subset_filter = _detect_cached_s1mb_eval_configs(args.fast_eval)

    base_cfg = s1max.MaxS1MBConfig(
        work_dir=str(cache_dir.parent),
        bekko_subsets=bekko_subsets_str,
        train_steps=args.ablation_steps,
        train_max_prefix_len=args.max_prefix_len,
        max_train_cases_per_subset=args.max_per_subset,
        include_bge_ranking=not args.no_bge_ranking,
        eval_step_zero=False,
        s1mb_eval_every_steps=args.ablation_steps + 1,
        save_every_steps=max(1000, args.ablation_steps + 1),
        seed=args.seed,
    )
    if device.type == "cuda":
        s1max.auto_tune_vram(base_cfg, device, rank)
    elif device.type == "mps":
        base_cfg.micro_batch_decisions = 4
        base_cfg.max_pair_tokens_per_batch = 10_000
        base_cfg.grad_accum_steps = 2
        base_cfg.max_options_train = 24

    print(f"\n[Ablation Suite] Device={device} | Subsets={bekko_subsets_str} | Steps={args.ablation_steps}")
    tok = s1max.load_ettin_tokenizer(base_cfg, rank, is_ddp)
    train_decs, val_decs = s1max.build_or_load_bekko_ettin_cache(base_cfg, tok, cache_dir, rank, is_ddp)
    print(f"[Ablation Suite] Loaded Pool: {len(train_decs):,} train | {len(val_decs):,} val decisions")

    selected_ids = set(args.only.split(",")) if args.only else {s["id"] for s in ABLATION_SPECS}
    ci_seeds = [int(x.strip()) for x in args.ci_seeds.split(",") if x.strip()] if args.ci_seeds else [args.seed]
    ci_variants = {x.strip() for x in args.ci_variants.split(",") if x.strip()}

    for spec in ABLATION_SPECS:
        ab_id = spec["id"]
        if ab_id not in selected_ids:
            continue

        seeds_for_var = ci_seeds if ab_id in ci_variants else [args.seed]
        seed_records: List[Dict[str, Any]] = []

        for cur_seed in seeds_for_var:
            target_total_steps = args.ablation_steps + args.continue_steps
            seed_suffix = "" if cur_seed == args.seed else f"_seed{cur_seed}"
            per_json = abl_dir / f"{ab_id}{seed_suffix}_result.json"
            if args.resume and per_json.exists():
                existing = json.loads(per_json.read_text())
                if int(existing.get("steps", 0)) >= target_total_steps and existing.get("eval_mode") == ("fast" if args.fast_eval else "full137"):
                    print(f"[SKIP/LOADED] {ab_id} (seed={cur_seed}) at {existing.get('steps')} steps -> {per_json.name}")
                    seed_records.append(existing)
                    continue

            ckpt_dir = abl_dir / "checkpoints" / f"{ab_id}{seed_suffix}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            stage_tag = f"abl_{ab_id}{seed_suffix}"
            bb_lr = base_cfg.backbone_lr
            hd_lr = base_cfg.head_lr

            print("\n" + "=" * 82)
            print(f"CONTROLLED GPU ABLATION [{target_total_steps} STEPS | SEED {cur_seed}]: {ab_id}")
            print(f"  {spec['description']}")
            print("=" * 82)

            t0 = time.perf_counter()
            torch.manual_seed(cur_seed)
            np.random.seed(cur_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(cur_seed)

            cfg = copy.deepcopy(base_cfg)
            cfg.seed = cur_seed
            cfg.run_name = stage_tag
            for k, v in spec["cfg_overrides"].items():
                setattr(cfg, k, v)

            model = s1max.EttinSetNet(cfg)
            model.load_ettin_pretrained(cfg.backbone_repo, rank=rank, is_ddp=is_ddp)
            _apply_ablation_hooks(model, spec["hooks"])

            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in model.parameters())

            s1max.run_training_stage(
                stage_tag=stage_tag,
                total_steps=target_total_steps,
                max_prefix_len=args.max_prefix_len,
                backbone_lr=bb_lr,
                head_lr=hd_lr,
                model=model,
                tok=tok,
                train_decs=train_decs,
                val_decs=val_decs,
                cache_dir=cache_dir,
                ckpt_dir=ckpt_dir,
                cfg=cfg,
                device=device,
                rank=rank,
                local_rank=local_rank,
                is_ddp=is_ddp,
                resume=args.resume,
            )

            s1mb_res = s1max.evaluate_official_s1mb(
                model=model,
                tok=tok,
                cache_dir=cache_dir,
                ckpt_dir=ckpt_dir,
                cfg=cfg,
                device=device,
                step_label=stage_tag,
                val_decisions_for_temp=val_decs,
                subset_filter=eval_subset_filter,
                rank=rank,
            )

            iia_flip, iia_kl, ece = _measure_iia_flip_and_ece(model, val_decs, cfg, device)

            full_lb = s1mb_res.get("s1mb_full_leaderboard", {})
            synth_lb = s1mb_res.get("s1mb_synthetic_generalization", {})
            elapsed_min = (time.perf_counter() - t0) / 60.0
            rec = {
                "id": ab_id,
                "label": spec["label"],
                "short": spec["short"],
                "steps": target_total_steps,
                "seed": cur_seed,
                "eval_mode": "fast" if args.fast_eval else "full137",
                "total_params": total_params,
                "trainable_params": trainable_params,
                "task_avg": round(float(full_lb.get("Task_Avg", 0.0)), 2),
                "noul": round(float(full_lb.get("Noul", 0.0)), 2),
                "choice": round(float(full_lb.get("Choice", 0.0)), 2),
                "score": round(float(full_lb.get("Score", 0.0)), 2),
                "synth": round(float(synth_lb.get("Task_Avg", 0.0)), 2),
                "iia_flip_pct": round(iia_flip, 2),
                "iia_kl": round(iia_kl, 5),
                "ece": round(ece, 4),
                "elapsed_min": round(elapsed_min, 2),
            }
            per_json.write_text(json.dumps(rec, indent=2))
            seed_records.append(rec)
            print(
                f"[DONE {ab_id} seed={cur_seed}] TaskAvg={rec['task_avg']:.2f} | Choice={rec['choice']:.2f} "
                f"| Noul={rec['noul']:.2f} | Score={rec['score']:.2f} | Synth={rec['synth']:.2f} "
                f"| IIA_Flip={rec['iia_flip_pct']:.2f}% | ECE={rec['ece']:.4f} ({elapsed_min:.1f} min)"
            )
            del model
            _reset_peak_mem(device)

        # Aggregate across seeds (mean, std, 95% CI)
        primary = copy.deepcopy(seed_records[0])
        if len(seed_records) > 1:
            for mk in ["task_avg", "noul", "choice", "score", "synth", "iia_flip_pct", "ece"]:
                vals = [float(r[mk]) for r in seed_records]
                mean_v = float(np.mean(vals))
                std_v = float(np.std(vals, ddof=1))
                ci95 = 1.96 * std_v / math.sqrt(len(vals))
                primary[mk] = round(mean_v, 4 if mk == "ece" else 2)
                primary[f"{mk}_std"] = round(std_v, 4 if mk == "ece" else 2)
                primary[f"{mk}_ci95"] = round(ci95, 4 if mk == "ece" else 2)
            primary["num_seeds"] = len(seed_records)
            primary["seeds"] = [r["seed"] for r in seed_records]
        else:
            primary["num_seeds"] = 1
            primary["seeds"] = [primary["seed"]]

        results[ab_id] = primary
        summary_path.write_text(json.dumps(results, indent=2))

    return results


# ==============================================================================
# 7. PUBLICATION-GRADE CONFERENCE FIGURES (`fig1` .. `fig9`, PDF + 300-DPI PNG)
# ==============================================================================
def _save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    pdf_p = fig_dir / f"{stem}.pdf"
    png_p = fig_dir / f"{stem}.png"
    fig.savefig(pdf_p, format="pdf")
    fig.savefig(png_p, format="png", dpi=300)
    plt.close(fig)
    print(f"  [FIG OK] {pdf_p.name} ({pdf_p.stat().st_size/1024:.1f} KB) + {png_p.name}")


def plot_fig1_pareto_overview(fig_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))

    s1_pts = [(m[1], m[3], m[0], m[7]) for m in MAIN_MODELS if m[3] is not None]
    for params, score, name, grp in s1_pts:
        is_ours = grp.startswith("ours")
        marker = "*" if is_ours else ("s" if grp == "bekko" else "o")
        size = 210 if is_ours else (75 if grp == "bekko" else 65)
        ax1.scatter(params, score, s=size, color=PALETTE[grp], marker=marker,
                    edgecolors="black" if is_ours else "white", linewidths=0.8, zorder=5 if is_ours else 3)

    pareto_s1 = sorted([(17.0, 27.57), (48.0, 42.42), (400.0, 50.60)])
    ax1.plot([p[0] for p in pareto_s1], [p[1] for p in pareto_s1],
             color="#1d4ed8", linestyle="--", linewidth=1.3, alpha=0.65, label="Pareto Frontier", zorder=2)
    ax1.axvline(50.0, color="#64748b", linestyle=":", linewidth=1.0, alpha=0.7)
    ax1.text(53.0, 22.8, "50M Strict\nBudget", fontsize=7.5, color="#475569")

    s1_offsets = {
        "EttinSetNet-48M v1":   (-14,  9),
        "EttinSetNet-48M Base": (-102, -1),
        "EttinSetNet-48M v2":   (-96, -13),
        "Bekko v0 68M":         (  7, -5),
        "Bekko v0 17M":         (  7, -4),
        "Bekko v0 400M":        (-65, -13),
        "Von 1.3 400M":         (-68,  6),
        "Laya 421M":            (-55, -12),
        "Q-SetNet-35M (1B)":    (-18, -14),
    }
    for params, score, name, grp in s1_pts:
        dx, dy = s1_offsets.get(name, (6, 4))
        weight = "bold" if grp == "ours_v1" else "normal"
        ax1.annotate(f"{name}\n({score:.2f})" if grp == "ours_v1" else name,
                     xy=(params, score), xytext=(dx, dy), textcoords="offset points",
                     fontsize=7.3, fontweight=weight, color="#0f172a" if grp.startswith("ours") else "#334155")

    ax1.set_xscale("log")
    ax1.set_xlim(12, 650)
    ax1.set_ylim(12, 55)
    ax1.set_xticks([15, 30, 50, 100, 200, 400])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel("Total Parameters (Millions, log scale)")
    ax1.set_ylabel("S1MB-english-v1 Task Avg (137 Benchmarks)")
    ax1.set_title("(a) S1MB-english-v1 (3 Primitives: Choice, Noul, Score)")

    jev_pts = [(m[1], m[5], m[0], m[7]) for m in MAIN_MODELS if m[5] is not None]
    for params, score, name, grp in jev_pts:
        is_ours = grp.startswith("ours")
        marker = "*" if is_ours else ("^" if grp == "specialist" else ("s" if grp == "bekko" else "o"))
        size = 220 if is_ours else (85 if grp in ("bekko", "specialist") else 65)
        ax2.scatter(params, score, s=size, color=PALETTE[grp], marker=marker,
                    edgecolors="black" if is_ours else "white", linewidths=0.8, zorder=5 if is_ours else 3)

    pareto_jev = [(17.0, 7.44), (48.0, 13.37), (400.0, 22.45)]
    ax2.plot([p[0] for p in pareto_jev], [p[1] for p in pareto_jev],
             color="#059669", linestyle="--", linewidth=1.3, alpha=0.75, label="3-Primitive Generalist Frontier", zorder=2)
    ax2.axvline(50.0, color="#64748b", linestyle=":", linewidth=1.0, alpha=0.7)

    jev_offsets = {
        "EttinSetNet-48M v2": (-28, 10),
        "Bekko v0 68M":       (  7, -8),
        "Bekko v0 17M":       (  7, -4),
        "Bekko v0 400M":      (-68, -4),
        "Crivo-32M v2*":      (  7, -4),
        "JEV Ettin 400M":     (-72,  5),
        "Von 1.3 400M":       (-68, -11),
        "JevK5 Lite 300M":    (-78,  0),
        "Lavoir 396M":        (-64, -3),
        "Laya 421M":          (-55, -3),
        "LFM2.5-350M-RLCD":   (-85,  4),
    }
    for params, score, name, grp in jev_pts:
        dx, dy = jev_offsets.get(name, (6, 3))
        weight = "bold" if grp == "ours_v2" else "normal"
        lbl = f"{name}\n({score:.2f}, 25 non-adapted)" if grp == "ours_v2" else name
        ax2.annotate(lbl, xy=(params, score), xytext=(dx, dy), textcoords="offset points",
                     fontsize=7.3, fontweight=weight, color="#065f46" if grp == "ours_v2" else "#334155")

    ax2.set_xscale("log")
    ax2.set_xlim(12, 650)
    ax2.set_ylim(0, 30.5)
    ax2.set_xticks([15, 30, 50, 100, 200, 400])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xlabel("Total Parameters (Millions, log scale)")
    ax2.set_ylabel("Official Decision Index 0.3 Public (37 Benchmarks)")
    ax2.set_title("(b) Decision Index 0.3 Full Suite (* = 2-primitive specialist)")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92)

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig1_overview")


def plot_fig2_architecture(fig_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(14.4, 5.35))
    ax.set_xlim(0, 144)
    ax.set_ylim(0, 53.5)
    ax.axis("off")

    def lane(x, y, w, h, badge, title, bg="#f8fafc", border="#cbd5e1", accent="#1e293b"):
        outer = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.4", facecolor=bg, edgecolor=border, linewidth=1.1, zorder=1)
        ax.add_patch(outer)
        hdr = FancyBboxPatch((x + 0.6, y + h - 3.9), w - 1.2, 3.2, boxstyle="round,pad=0.2,rounding_size=0.9", facecolor=accent, edgecolor="none", zorder=2)
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - 2.3, f"{badge}  {title}", ha="center", va="center", fontsize=8.3, fontweight="bold", color="white", zorder=3)

    def card(x, y, w, h, title, lines, fc="white", ec="#475569", tc="#0f172a", lw=1.1, title_fs=7.3, body_fs=6.65):
        box_p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.28,rounding_size=0.9", facecolor=fc, edgecolor=ec, linewidth=lw, zorder=4)
        ax.add_patch(box_p)
        if title:
            ax.text(x + w / 2, y + h - 1.45, title, ha="center", va="top", fontsize=title_fs, fontweight="bold", color=tc, zorder=5)
            sep_y = y + h - 3.35
            ax.plot([x + 1.0, x + w - 1.0], [sep_y, sep_y], color=ec, linewidth=0.5, alpha=0.35, zorder=5)
            body_center_y = (y + 0.55 + sep_y) / 2.0
        else:
            body_center_y = y + h / 2.0
        if lines:
            ax.text(x + w / 2, body_center_y, "\n".join(lines), ha="center", va="center", fontsize=body_fs, color="#1e293b", linespacing=1.34, zorder=5)

    def pill_tok(x, y, w, h, txt, fc, ec, tc="#0f172a", fs=6.2):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.5", facecolor=fc, edgecolor=ec, linewidth=0.85, zorder=6)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold", zorder=7)

    def arrow(x1, y1, x2, y2, color="#334155", rad=0.0, ls="-", lw=1.35):
        arr = FancyArrowPatch((x1, y1), (x2, y2), connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>,head_length=5.2,head_width=3.2", color=color, linewidth=lw, linestyle=ls, zorder=8)
        ax.add_patch(arr)

    ax.text(72, 51.6, r"$\mathbf{EttinSetNet\text{-}48M}$  ·  Hypothesis-First Shared-Prefix Encoding & Rubric-Aware Set Deliberation  (48.01M Params · 28.67M Active)", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#0f172a")

    lane(1.2, 2.0, 29.8, 47.4, "1.", "Deduplicated Inputs", bg="#f8fafc", border="#cbd5e1", accent="#1e3a8a")
    card(2.6, 28.2, 27.0, 16.0, "Shared Context Prefix  (Once / Doc)", [
        r"Intra-batch exact prefix deduplication",
        r"$\mathtt{[CLS]}\;\mathrm{Instruction:}\;q\;\mathrm{State:}\;s\;\mathtt{[SEP]}$",
        r"Length $L_p \leq 7{,}999$  (no-truncation eval)",
        r"Self-attends at RoPE $0 \dots L_p\!-\!1$",
    ], fc="#eff6ff", ec="#2563eb", tc="#1d4ed8")
    card(2.6, 3.6, 27.0, 22.2, r"$K$ Candidate Hypotheses  ($K \leq 256$)", [
        r"$\mathtt{[CLS]}\;\mathrm{Answer\;(id):}\;c_k\;\mathtt{[SEP]}$",
        r"Primitive $\tau \in \{\mathrm{Choice, Noul, Score}\}$",
        r"Optional scalar rubric $v_k \in \mathbb{R}$",
        "", "", r"$\mathtt{[CLS]}$ anchored at $\mathbf{pos\;0}$ for every $c_k$",
    ], fc="#ecfdf5", ec="#059669", tc="#047857")
    pill_tok(3.7, 8.0, 4.9, 3.0, "[CLS]\npos 0", "#bbf7d0", "#059669", "#065f46", fs=6.1)
    pill_tok(9.0, 8.0, 7.6, 3.0, r"$c_k$ [SEP]" + "\n" + r"$1..L_{o,k}\!-\!1$", "#dcfce7", "#059669", "#065f46", fs=5.9)
    pill_tok(17.0, 8.0, 11.4, 3.0, r"Rot. Prefix $K_{\mathrm{raw}}$" + "\n" + r"$L_{o,k}..L_{o,k}\!+\!L_p\!-\!2$", "#dbeafe", "#2563eb", "#1e40af", fs=5.9)

    lane(33.8, 2.0, 34.4, 47.4, "2.", "10L Shared-Prefix ModernBERT", bg="#f8fafc", border="#cbd5e1", accent="#334155")
    card(35.3, 31.4, 31.4, 12.8, "Prefix Self-Encoding  (1× per Unique Doc)", [
        r"$H\!=\!384$, $6$ heads ($d_h\!=\!64$), GeGLU $576$",
        r"Caches $\mathbf{pre\text{-}rotary}\;\mathbf{K}^{(p)}_{\mathrm{raw}},\,\mathbf{V}^{(p)}$ per layer",
        r"Zero candidate-to-prefix back-flow ($O(1)$ in $K$)",
    ], fc="#eff6ff", ec="#2563eb", tc="#1e40af")
    card(35.3, 13.0, 31.4, 15.8, "Asymmetric Candidate Cross-Attention", [
        r"Rotates cached keys: $\tilde{K}_{k,j}^{(p)} = R_{\Theta,\,L_{o,k}+j}\,K_{\mathrm{raw},j+1}^{(p)}$",
        r"$c_k$ attends over $[\,K^{(c_k)}\;\Vert\;\tilde{K}_k^{(p)}\,],\;\theta\!=\!160\mathrm{k}$",
        r"Global: L$\{0,3,6,9\}$ · Sliding $W\!=\!128$: L$\{1,2,4,5,7,8\}$",
        r"Emits all $11$ layer states $\{H^{(\ell)}\}_{\ell=0}^{10}$",
    ], fc="#ffffff", ec="#334155", tc="#0f172a", lw=1.25)
    card(35.3, 3.6, 31.4, 7.2, "", [
        r"$\mathbf{12.54M}$ active backbone  +  $\mathbf{19.34M}$ embeddings",
        r"Init: $\mathtt{ettin\text{-}reranker\text{-}32m\text{-}v1}$  ($\mathtt{pooling\!=\!cls}$)",
    ], fc="#f1f5f9", ec="#94a3b8", tc="#334155", body_fs=6.6)

    arrow(29.9, 36.5, 35.0, 37.2, color="#2563eb")
    arrow(29.9, 16.5, 35.0, 19.5, color="#059669")
    arrow(51.0, 31.2, 51.0, 29.1, color="#2563eb", lw=1.4)
    ax.text(51.9, 30.1, r"$\mathbf{K}^{(p)}_{\mathrm{raw}}, \mathbf{V}^{(p)}$", fontsize=6.7, color="#1d4ed8", va="center")

    lane(71.6, 2.0, 38.2, 47.4, "3.", "Layer Gate & Set Deliberation", bg="#f8fafc", border="#cbd5e1", accent="#047857")
    card(74.2, 34.0, 34.2, 10.2, "Bounded Double-RMSNorm All-Layer Gate", [
        r"$u_k = h_{k,\mathtt{[CLS]}}^{(10)} + \tanh(\gamma_{\mathrm{mix}})\,\mathrm{RN}\!\left(\sum_{\ell=0}^{10}\alpha_{k,\ell}\,\mathrm{RN}_\ell(u_k^{(\ell)})\right)$",
        r"$\gamma_{\mathrm{mix}}\!=\!0$ at Step 0 $\rightarrow$ exact Layer-10 $\mathtt{[CLS]}$ continuity",
    ], fc="#fffbeb", ec="#d97706", tc="#b45309", body_fs=6.55)
    card(74.2, 24.4, 34.2, 7.6, r"Warm-Started Pointwise Head  ($E_{\mathrm{abs}}$)", [
        r"$\mathtt{Dense}\rightarrow\mathtt{GELU}\rightarrow\mathtt{LayerNorm}\rightarrow\mathtt{Dense}\;\;(0.15\mathrm{M})$",
    ], fc="#fef3c7", ec="#d97706", tc="#92400e", body_fs=6.65)
    card(74.2, 3.6, 34.2, 18.8, r"6× Rubric-Aware Set-Deliberation  (15.93M)", [
        r"Input $z_k^{(0)} = u_k + e_\tau$  (NoPE $\rightarrow S_K$ equivariant)",
        r"(1) Set Self-Attn: $\frac{\sqrt{\log_2 K}}{\sqrt{d_h}} q_i^\top k_j - \mathbb{I}_{\mathrm{Score}}\,\gamma_h\frac{|v_i - v_j|}{\mathrm{span}(v)}$",
        r"(2) Prefix Re-Lookup Cross-Attn into gated $P^{(m)}$",
        r"(3) SwiGLU $1280$ $\rightarrow$ zero-init mean-centered $\Delta E_{\mathrm{set}}$",
    ], fc="#ecfdf5", ec="#059669", tc="#065f46", lw=1.25, body_fs=6.55)

    arrow(67.0, 23.0, 73.9, 38.4, color="#d97706", rad=-0.08)
    arrow(91.3, 33.8, 91.3, 32.2, color="#b45309")
    arrow(74.2, 36.2, 74.2, 19.5, color="#047857", rad=0.22, lw=1.3)
    arrow(67.0, 36.0, 73.9, 12.5, color="#2563eb", ls="--", rad=0.10, lw=1.15)
    ax.text(70.2, 17.5, "11 prefix\nstates", fontsize=6.1, color="#1d4ed8", ha="center", bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.90))

    lane(112.4, 2.0, 30.4, 47.4, "4.", "Decision Output & MACD", bg="#f8fafc", border="#cbd5e1", accent="#4f46e5")
    sum_circle = patches.Circle((116.4, 24.5), radius=1.8, facecolor="#eff6ff", edgecolor="#1d4ed8", linewidth=1.4, zorder=6)
    ax.add_patch(sum_circle)
    ax.text(116.4, 24.5, r"$\oplus$", ha="center", va="center", fontsize=11.0, fontweight="bold", color="#1d4ed8", zorder=7)
    ax.text(127.8, 24.5, r"$E_\theta(c_k) = E_{\mathrm{abs}} + \Delta E_{\mathrm{set}}$", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#1e3a8a")
    arrow(108.6, 28.0, 114.5, 25.3, color="#d97706")
    arrow(108.6, 13.5, 114.5, 23.6, color="#059669")
    card(113.8, 28.2, 27.6, 16.0, "Normalized Boltzmann Readout", [
        r"$p_\theta(y\!=\!k \mid \mathcal{C},\tau) = \mathrm{softmax}\!\left(\frac{-E_\theta(c_k) + b_{k,\tau}}{T_\tau}\right)$",
        r"Post-hoc $T_{\mathrm{Choice}}, T_{\mathrm{Noul}}, T_{\mathrm{Score}}$",
        r"Short-Noul bias $b_{\mathrm{true}}$  ($<25$ chars)",
    ], fc="#eff6ff", ec="#1d4ed8", tc="#1e40af", lw=1.25, body_fs=6.65)
    arrow(116.4, 26.5, 119.2, 28.0, color="#1d4ed8")
    card(113.8, 3.6, 27.6, 18.0, "Metric-Aligned MACD Objective", [
        r"Soft 400M Distill ($\alpha_d\!=\!0.55$) + CE",
        r"$+\;\lambda_{\mathrm{B}}\|p - q\|_2^2 + \lambda_{\mathrm{BA}}\mathcal{L}_{\mathrm{SoftBA}}$",
        r"$+\;\lambda_{\mathrm{MAE}}\mathcal{L}_{\mathrm{EV}} + \lambda_{\mathrm{CDF}}\mathcal{L}_{\mathrm{CDF}}$",
        r"$+\;\lambda_{\mathrm{abs}}\mathcal{L}_{\mathrm{OOD}} + \lambda_{\mathrm{cons}}\mathcal{L}_{\mathrm{drop}}$",
    ], fc="#faf5ff", ec="#7c3aed", tc="#6d28d9", body_fs=6.65)
    arrow(138.8, 28.0, 138.8, 21.8, color="#7c3aed", ls="--")
    ax.text(139.6, 25.8, "train", fontsize=6.0, color="#6d28d9", va="center")

    _save_fig(fig, fig_dir, "fig2_architecture")


def plot_fig3_ablations_and_trajectory(fig_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    labels = [x[0] for x in TRAINING_TRAJECTORY]
    s1_vals = [x[1] for x in TRAINING_TRAJECTORY]
    jev_idx = [i for i, x in enumerate(TRAINING_TRAJECTORY) if x[2] is not None]
    jev_vals = [TRAINING_TRAJECTORY[i][2] for i in jev_idx]

    x = np.arange(len(labels))
    l1 = ax1.plot(x, s1_vals, marker="o", linewidth=2.0, color=PALETTE["ours_v1"], label="S1MB-english-v1 (137 Tasks)")
    ax1.axhline(40.46, color=PALETTE["bekko"], linestyle="--", linewidth=1.2, label="Bekko 68M Baseline (40.46)")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    l2 = ax1_r.plot(jev_idx, jev_vals, marker="s", linewidth=2.0, linestyle="-.", color=PALETTE["ours_v2"], label="Jev 7-Bench Public Skill")
    ax1_r.set_ylabel("Jev 7-Bench Area-Weighted Skill", color=PALETTE["ours_v2"])
    ax1_r.tick_params(axis="y", labelcolor=PALETTE["ours_v2"])
    ax1_r.set_ylim(0, 30)

    for xi, yi in zip(x, s1_vals):
        ax1.annotate(f"{yi:.1f}", (xi, yi), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7.2, color=PALETTE["ours_v1"], fontweight="bold" if xi == 6 else "normal")
    for xi, yi in zip(jev_idx, jev_vals):
        ax1_r.annotate(f"{yi:.1f}", (xi, yi), xytext=(0, -12), textcoords="offset points", ha="center", fontsize=7.2, color=PALETTE["ours_v2"], fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=24, ha="right")
    ax1.set_ylim(24, 46)
    ax1.set_ylabel("S1MB-english-v1 Task Average", color=PALETTE["ours_v1"])
    ax1.set_title("(a) Training Progression Across Stages")
    lines = l1 + [ax1.get_lines()[1]] + l2
    ax1.legend(lines, [ln.get_label() for ln in lines], loc="lower right", fontsize=7.3, frameon=True)

    stages = PRIMITIVE_STAGES["stages"]
    xs = np.arange(len(stages))
    width = 0.16
    keys = [("Choice", "#1d4ed8"), ("Noul", "#0284c7"), ("Score", "#d97706"), ("Synth", "#7c3aed"), ("Jev7", "#059669")]
    for i, (k, col) in enumerate(keys):
        vals = PRIMITIVE_STAGES[k]
        bars = ax2.bar(xs + (i - 2) * width, vals, width=width, label=k if k != "Jev7" else "Jev 7-Bench", color=col, alpha=0.9)
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=6.4)

    ax2.set_xticks(xs)
    ax2.set_xticklabels(stages)
    ax2.set_ylim(0, 50)
    ax2.set_ylabel("Chance-Corrected Skill (%)")
    ax2.set_title("(b) Cross-Suite Transfer & Stream-Ratio Trade-Off")
    ax2.legend(ncol=3, loc="upper right", fontsize=7.3, frameon=True)

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig3_ablations")


def plot_fig4_spider_radar(fig_dir: Path, diag_summary: Optional[Dict[str, Any]] = None) -> None:
    fig = plt.figure(figsize=(10.8, 4.65))

    ax1 = fig.add_subplot(1, 2, 1, polar=True)
    labels_a = JEV_37_AREAS["labels"]
    n_a = len(labels_a)
    angles_a = np.linspace(0, 2 * np.pi, n_a, endpoint=False).tolist()
    angles_a += angles_a[:1]

    v2_vals = JEV_37_AREAS["v2_public_13_37"] + JEV_37_AREAS["v2_public_13_37"][:1]
    v3_vals = JEV_37_AREAS["v3_l2sp_13_10"] + JEV_37_AREAS["v3_l2sp_13_10"][:1]

    ax1.plot(angles_a, v2_vals, linewidth=2.2, color=PALETTE["ours_v2"], marker="o", markersize=4, label="EttinSetNet-48M v2 (13.37 Public)")
    ax1.fill(angles_a, v2_vals, color=PALETTE["ours_v2"], alpha=0.20)
    ax1.plot(angles_a, v3_vals, linewidth=1.8, linestyle="--", color=PALETTE["ours_v3"], marker="^", markersize=4, label="EttinSetNet-48M v3 L2-SP (13.10)")
    ax1.fill(angles_a, v3_vals, color=PALETTE["ours_v3"], alpha=0.10)

    ax1.set_xticks(angles_a[:-1])
    ax1.set_xticklabels(labels_a, fontsize=7.6)
    ax1.tick_params(axis="x", pad=14)
    ax1.set_ylim(0, 33)
    ax1.set_yticks([5, 10, 15, 20, 25, 30])
    ax1.set_yticklabels(["5", "10", "15", "20", "25", "30"], fontsize=7.0, color="#64748b")
    ax1.set_title("(a) Official Decision Index 0.3 (All 37 Benchmarks)", pad=26)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.38), ncol=1, fontsize=7.8, frameon=True)

    ax2 = fig.add_subplot(1, 2, 2, polar=True)
    labels_b = JEV_7_RADAR["benchmarks"]
    n_b = len(labels_b)
    angles_b = np.linspace(0, 2 * np.pi, n_b, endpoint=False).tolist()
    angles_b += angles_b[:1]

    radar_dict = dict(JEV_7_RADAR)
    final_lbl = "EttinSetNet-48M (v2 Final)"
    if diag_summary and "jev7_complete_breakdown" in diag_summary:
        pb = diag_summary["jev7_complete_breakdown"]["per_benchmark"]
        if all(b in pb for b in labels_b):
            radar_dict[final_lbl] = [pb[b]["skill_full"] for b in labels_b]

    series = [
        (final_lbl if final_lbl in radar_dict else "EttinSetNet-48M (v2 @ 1k)", PALETTE["ours_v2"], "-", 2.2, 0.22),
        ("EttinSetNet-48M (S1MB-only)", PALETTE["ours_base"], ":", 1.5, 0.08),
        ("Bekko v0 68M",                PALETTE["bekko"],   "--", 1.7, 0.08),
        ("Bekko v0 400M",               PALETTE["large"],   "-.", 1.5, 0.05),
    ]
    for name, col, ls, lw, alpha in series:
        vals = radar_dict[name] + radar_dict[name][:1]
        ax2.plot(angles_b, vals, linewidth=lw, linestyle=ls, color=col, label=name)
        ax2.fill(angles_b, vals, color=col, alpha=alpha)

    ax2.set_xticks(angles_b[:-1])
    ax2.set_xticklabels(labels_b, fontsize=7.6)
    ax2.tick_params(axis="x", pad=12)
    ax2.set_ylim(0, 90)
    ax2.set_yticks([20, 40, 60, 80])
    ax2.set_yticklabels(["20", "40", "60", "80"], fontsize=7.0, color="#64748b")
    ax2.set_title("(b) 7-Benchmark Jev Public Slice Breakdown", pad=26)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.38), ncol=2, fontsize=7.4, frameon=True)

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig4_spider_radar")


def plot_fig5_param_and_efficiency(fig_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.7))

    names = [p[0] for p in PARAM_BREAKDOWN]
    counts_m = [p[1] / 1e6 for p in PARAM_BREAKDOWN]
    colors = [p[2] for p in PARAM_BREAKDOWN]
    total_m = sum(counts_m)

    y = np.arange(len(names))[::-1]
    bars = ax1.barh(y, counts_m, color=colors, height=0.58, edgecolor="white")
    for b, cnt in zip(bars, counts_m):
        pct = 100.0 * cnt / total_m
        ax1.text(b.get_width() + 0.4, b.get_y() + b.get_height() / 2, f"{cnt:.2f}M ({pct:.1f}%)", va="center", fontsize=8.0, fontweight="bold", color="#1e293b")

    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=8.2)
    ax1.set_xlim(0, 26.5)
    ax1.set_xlabel("Parameters (Millions)")
    ax1.set_title("(a) Parameter Budget (48.01M Total / 28.67M Active)", fontsize=9.2)

    ks = np.array([2, 4, 8, 16, 32, 64, 77, 151, 256])
    l_o = 16
    for l_p, col, ls in [(512, "#0284c7", "--"), (2048, "#1d4ed8", "-"), (4096, "#059669", "-.")]:
        naive_tok = ks * (l_p + l_o)
        shared_tok = l_p + ks * l_o
        ax2.plot(ks, naive_tok / shared_tok, marker="o", markersize=4, linewidth=1.8, linestyle=ls, color=col, label=f"Prefix $L_p = {l_p:,}$ tok")

    ax2.axvline(77, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax2.text(79, 10, "BANKING77\n(K=77)", fontsize=7.0, color="#475569")
    ax2.axvline(151, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax2.text(153, 28, "CLINC150\n(K=151)", fontsize=7.0, color="#475569")

    ax2.set_xscale("log", base=2)
    ax2.set_xticks([2, 4, 8, 16, 32, 64, 128, 256])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xlabel("Candidate Set Size $K$ (log$_2$ scale)")
    ax2.set_ylabel("Token-Representation Reduction Factor (×)")
    ax2.set_title("(b) Shared-Prefix Token Reduction ($L_o=16$)", fontsize=9.2)
    ax2.legend(loc="upper left", frameon=True)

    fig.tight_layout(w_pad=2.6)
    _save_fig(fig, fig_dir, "fig5_param_efficiency")


def plot_fig6_leave_one_out_ablations(fig_dir: Path, abl_results: Dict[str, Dict[str, Any]]) -> None:
    ordered = [abl_results[s["id"]] for s in ABLATION_SPECS if s["id"] in abl_results]
    if not ordered:
        print("  [FIG SKIP] fig6_leave_one_out_ablation (no ablation JSONs found yet)")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))
    shorts = [r["short"] for r in ordered]
    metric_key = "task_avg"
    vals = [float(r[metric_key]) for r in ordered]
    cis = [float(r.get(f"{metric_key}_ci95", 0.0)) for r in ordered]
    full_v = vals[0]

    y = np.arange(len(shorts))[::-1]
    bar_cols = []
    for r in ordered:
        rid = r["id"]
        if rid == "full_ettin_setnet":
            bar_cols.append(PALETTE["ours_v1"])
        elif rid == "prefix_first_shared":
            bar_cols.append(PALETTE["pref_first"])
        elif rid == "diagonal_pointwise_48m":
            bar_cols.append(PALETTE["diag_48m"])
        elif rid == "ce_only_no_macd":
            bar_cols.append(PALETTE["ours_v3"])
        else:
            bar_cols.append("#64748b")

    bars = ax1.barh(y, vals, xerr=cis if any(c > 0 for c in cis) else None, capsize=3, color=bar_cols, height=0.62, edgecolor="white")
    for idx, (b, val, ci_v, rec) in enumerate(zip(bars, vals, cis, ordered)):
        delta = val - full_v
        ci_str = f"±{ci_v:.2f}" if ci_v > 0 else ""
        txt = f"{val:.2f}{ci_str} (ref)" if idx == 0 else f"{val:.2f}{ci_str} ({delta:+.2f})"
        ax1.text(b.get_width() + ci_v + 0.45, b.get_y() + b.get_height() / 2, txt, va="center", fontsize=7.5, fontweight="bold" if idx == 0 else "normal")

    ax1.set_yticks(y)
    ax1.set_yticklabels(shorts, fontsize=8.0)
    ax1.set_xlim(0, max(vals) + max(cis + [0.0]) + 11.5)
    steps_n = ordered[0].get("steps", 0)
    is_fast = all(r.get("eval_mode") == "fast" for r in ordered)
    suite_lbl = "Balanced 18-Bench S1MB Task Avg (%)" if is_fast else "Official S1MB-english-v1 Task Avg (137 Tasks, %)"
    ax1.set_xlabel(suite_lbl)
    ax1.set_title(f"(a) Controlled Parameter-Matched Ablations ({steps_n:,} Steps)")

    x = np.arange(len(shorts))
    w = 0.25
    ax2.bar(x - w, [r["choice"] for r in ordered], width=w, label="Choice", color="#1d4ed8")
    ax2.bar(x,     [r["noul"]   for r in ordered], width=w, label="Noul",   color="#059669")
    ax2.bar(x + w, [r["score"]  for r in ordered], width=w, label="Score",  color="#d97706")
    ax2.set_xticks(x)
    ax2.set_xticklabels(shorts, rotation=28, ha="right", fontsize=7.6)
    ax2.set_ylabel("Chance-Corrected Primitive Skill (%)")
    ax2.set_title("(b) Per-Primitive Impact Across Controlled Variants")
    ax2.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig6_leave_one_out_ablation")


def plot_fig7_calibration_and_selective(fig_dir: Path, diag_summary: Dict[str, Any]) -> None:
    """Figure 7 (NEW): Reliability Diagram (Pre vs Post Calibration) & Selective Routing Risk-Coverage Curve."""
    cal = diag_summary.get("calibration_jev7")
    if not cal:
        return
    c_uncal = cal["uncalibrated_T1"]
    c_full = cal["calibrated_full_v2"]
    c_abs = cal["calibrated_pointwise_e_abs"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.15))

    # Panel A: Reliability Diagram
    ax1.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", linewidth=1.2, label="Perfect Calibration ($y=x$)")
    for rec, lbl, col, mk, ls in [
        (c_uncal, f"Pre-Temp $T=1$ (ECE={c_uncal['ece']:.3f}, NLL={c_uncal['nll']:.3f})", PALETTE["pref_first"], "s", "--"),
        (c_abs,   f"Calib. Pointwise $E_{{\\mathrm{{abs}}}}$ (ECE={c_abs['ece']:.3f}, Brier={c_abs['brier']:.3f})", PALETTE["bekko"], "^", "-."),
        (c_full,  f"Calib. EttinSetNet-48M (ECE={c_full['ece']:.3f}, Brier={c_full['brier']:.3f})", PALETTE["ours_v2"], "o", "-"),
    ]:
        pts = [(b["mean_conf"], b["emp_acc"]) for b in rec["reliability_bins"] if b["count"] >= 10 and b["mean_conf"] is not None]
        if pts:
            ax1.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, markersize=4.5, linewidth=1.9, linestyle=ls, color=col, label=lbl)

    # Confidence histogram bars along bottom
    ax1_h = ax1.twinx()
    ax1_h.spines["top"].set_visible(False)
    ax1_h.spines["right"].set_visible(False)
    mids = [b["bin_mid"] for b in c_full["reliability_bins"]]
    fracs = [b["frac"] for b in c_full["reliability_bins"]]
    ax1_h.bar(mids, fracs, width=0.055, color=PALETTE["ours_v2"], alpha=0.14, edgecolor="none")
    ax1_h.set_ylim(0, max(fracs + [0.1]) * 3.4)
    ax1_h.set_yticks([])

    ax1.set_xlim(0.10, 1.0)
    ax1.set_ylim(0.10, 1.0)
    ax1.set_xlabel("Predicted Top-1 Confidence $\\max_k p_\\theta(y=k \\mid \\mathcal{C})$")
    ax1.set_ylabel("Empirical Accuracy")
    ax1.set_title(f"(a) Reliability Diagram ($N={c_full['n_samples']:,}$ Multi-Choice Decisions)")
    ax1.legend(loc="upper left", fontsize=7.2, frameon=True)

    # Panel B: Selective Prediction / System-1 -> System-2 Escalation Curve
    sc_full = c_full["selective_curve"]
    sc_abs = c_abs["selective_curve"]
    covs = [x["coverage"] * 100.0 for x in sc_full]
    acc_f = [x["accuracy_pct"] for x in sc_full]
    sk_f = [x["chance_corrected_skill"] for x in sc_full]
    acc_a = [x["accuracy_pct"] for x in sc_abs]

    ax2.plot(covs, acc_f, marker="o", markersize=4, linewidth=2.1, color=PALETTE["ours_v2"],
             label=f"EttinSetNet-48M Selective Acc (AURC={c_full['aurc']:.3f})")
    ax2.plot(covs, acc_a, marker="^", markersize=3.8, linewidth=1.6, linestyle="--", color=PALETTE["bekko"],
             label=f"Pointwise $E_{{\\mathrm{{abs}}}}$ Selective Acc (AURC={c_abs['aurc']:.3f})")
    ax2.plot(covs, sk_f, marker="s", markersize=3.8, linewidth=1.7, linestyle="-.", color=PALETTE["ours_v1"],
             label="EttinSetNet-48M Chance-Corrected Skill")

    # Highlight 75% System-1 coverage (escalate 25% ambiguous traffic to System-2 LLM)
    pt75 = next((x for x in sc_full if abs(x["coverage"] - 0.75) < 0.01), None)
    if pt75:
        ax2.axvline(75.0, color="#64748b", linestyle=":", linewidth=1.1)
        ax2.annotate(
            f"75% Handled Locally ({pt75['accuracy_pct']:.1f}% Acc)\n25% Escalated to Frontier LLM",
            xy=(75.0, pt75["accuracy_pct"]), xytext=(30.0, min(92.0, pt75["accuracy_pct"] + 9.5)),
            arrowprops=dict(arrowstyle="->", color="#334155", lw=1.0),
            fontsize=7.3, fontweight="bold", color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8fafc", edgecolor="#cbd5e1"),
        )

    ax2.set_xlim(10, 102)
    ax2.set_ylim(25, 98)
    ax2.invert_xaxis()  # 100% coverage -> 10% highest-confidence subset left-to-right!
    ax2.set_xlabel("Retained System-1 Coverage (% Traffic Handled Without Escalation)")
    ax2.set_ylabel("Selective Accuracy / Chance-Corrected Skill (%)")
    ax2.set_title("(b) Selective Prediction & Confidence-Gated Routing")
    ax2.legend(loc="lower right", fontsize=7.2, frameon=True)

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig7_calibration_and_selective")


def plot_fig8_latency_memory_scaling(fig_dir: Path, diag_summary: Dict[str, Any]) -> None:
    """Figure 8 (NEW): Matched-Hardware Wall-Clock Latency, Speedup & Peak Memory Scaling."""
    eff = diag_summary.get("efficiency_scaling")
    if not eff:
        return
    ks_rows = eff["k_sweep_lp1024"]
    lp_rows = eff["lp_sweep_k32"]
    hw_name = diag_summary.get("gpu_name", diag_summary.get("device", "GPU"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.15))

    # Panel A: Latency vs Candidate Set Size K (L_p = 1024)
    ks = [r["K"] for r in ks_rows]
    ax1.plot(ks, [r["unshared_bidir_ms"] for r in ks_rows], marker="s", linewidth=2.0, linestyle="--", color=PALETTE["pref_first"], label="Unshared Bidir Cross-Encoder ($K \\times (L_p+L_o)$)")
    ax1.plot(ks, [r["ettinsetnet_48m_ms"] for r in ks_rows], marker="o", linewidth=2.2, color=PALETTE["ours_v2"], label="Full EttinSetNet-48M (Shared + 6L Set-Delib)")
    ax1.plot(ks, [r["hyp_backbone_32m_ms"] for r in ks_rows], marker="^", linewidth=1.7, linestyle="-.", color=PALETTE["ours_v1"], label="Hypothesis-First Backbone Only ($E_{\\mathrm{abs}}$, 32.1M)")

    r256 = ks_rows[-1]
    ax1.annotate(
        f"{r256['speedup_vs_unshared']:.1f}× faster\n@ K={r256['K']}",
        xy=(r256["K"], r256["ettinsetnet_48m_ms"]),
        xytext=(r256["K"] * 0.30, r256["ettinsetnet_48m_ms"] * 2.2),
        arrowprops=dict(arrowstyle="->", color=PALETTE["ours_v2"], lw=1.2),
        fontsize=7.6, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#ecfdf5", edgecolor="#059669"),
    )

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks([2, 4, 8, 16, 32, 64, 128, 256])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel("Candidate Set Size $K$ ($L_p=1{,}024,\\;L_o=16$)")
    ax1.set_ylabel("Wall-Clock Latency per Decision (ms, log scale)")
    ax1.set_title(f"(a) Latency vs. Candidate Count $K$ ({hw_name})")
    ax1.legend(loc="upper left", fontsize=7.2, frameon=True)

    # Panel B: Latency & Speedup vs Context Prefix Length L_p (K = 32)
    lps = [r["Lp"] for r in lp_rows]
    l_unsh = ax2.plot(lps, [r["unshared_bidir_ms"] for r in lp_rows], marker="s", linewidth=2.0, linestyle="--", color=PALETTE["pref_first"], label="Unshared Bidir Cross-Encoder ($K=32$)")
    l_full = ax2.plot(lps, [r["ettinsetnet_48m_ms"] for r in lp_rows], marker="o", linewidth=2.2, color=PALETTE["ours_v2"], label="Full EttinSetNet-48M ($K=32$)")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    spds = [r["speedup_vs_unshared"] for r in lp_rows]
    l_spd = ax2_r.plot(lps, spds, marker="D", markersize=4.5, linewidth=1.8, linestyle=":", color=PALETTE["ours_v3"], label="Wall-Clock Speedup Factor (×)")
    ax2_r.set_ylabel("Measured Wall-Clock Speedup (×)", color=PALETTE["ours_v3"])
    ax2_r.tick_params(axis="y", labelcolor=PALETTE["ours_v3"])
    ax2_r.set_ylim(0, max(spds) * 1.25)

    for lx, sy in zip(lps, spds):
        ax2_r.annotate(f"{sy:.1f}×", (lx, sy), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7.3, fontweight="bold", color=PALETTE["ours_v3"])

    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xticks(lps)
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xlabel("Context Prefix Length $L_p$ Tokens ($K=32,\\;L_o=16$)")
    ax2.set_ylabel("Wall-Clock Latency per Decision (ms, log scale)")
    ax2.set_title("(b) Context-Length Scaling & Empirical Speedup")
    lns = l_unsh + l_full + l_spd
    ax2.legend(lns, [l.get_label() for l in lns], loc="upper left", fontsize=7.2, frameon=True)

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig8_latency_memory_scaling")


def plot_fig9_invariance_and_geometry(fig_dir: Path, diag_summary: Dict[str, Any]) -> None:
    """Figure 9 (NEW): Step-0 RoPE Geometry Comparison & Permutation/Label-Swap/IIA Consistency."""
    s0 = diag_summary.get("step0_geometry_study")
    inv = diag_summary.get("invariance_audit")
    if not s0 or not inv:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.15))

    # Panel A: Step-0 Zero-Shot RoPE & Cross-Encoder Topology across Primitives
    cats = ["Task Avg", "Choice", "Noul", "Score"]
    keys_c = ["task_avg", "choice", "noul", "score"]
    x = np.arange(len(cats))
    w = 0.25

    pf_vals = [s0["prefix_first_shared_step0"][k] for k in keys_c]
    hf_vals = [s0["hypothesis_first_shared_step0"][k] for k in keys_c]
    bi_vals = [s0["unshared_full_bidir_step0"][k] for k in keys_c]

    b1 = ax1.bar(x - w, pf_vals, width=w, color=PALETTE["pref_first"], label="Prefix-First Shared RoPE ($O(L_p+KL_o)$)")
    b2 = ax1.bar(x,     hf_vals, width=w, color=PALETTE["ours_v1"],    label="Hypothesis-First Shared RoPE (Ours, $O(L_p+KL_o)$)")
    b3 = ax1.bar(x + w, bi_vals, width=w, color=PALETTE["bidir"],      label="Unshared Full Bidir Cross-Enc ($O(KL_p)$)")

    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, max(0.3, h) + 0.45, f"{h:.1f}", ha="center", va="bottom", fontsize=6.8)

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylim(0, max(max(hf_vals), max(bi_vals), 16.0) * 1.28)
    ax1.set_ylabel("Zero-Shot S1MB Synthetic Skill (%)")
    ax1.set_title("(a) Step-0 Pretrained Geometry Before Any Fine-Tuning")
    ax1.legend(loc="upper right", fontsize=7.1, frameon=True)

    # Panel B: Permutation Equivariance, Label-Symbol Swap & IIA Distractor Stability
    b_names = list(inv.keys())
    xb = np.arange(len(b_names))
    wb = 0.26

    row_flips = [inv[b]["row_perm_flip_pct"] for b in b_names]
    lbl_flips = [inv[b]["label_swap_flip_pct"] for b in b_names]
    iia_flips = [inv[b]["iia_distractor_drop_flip_pct"] for b in b_names]

    r1 = ax2.bar(xb - wb, row_flips, width=wb, color=PALETTE["ours_v2"], label="$S_K$ Tensor Row Permutation Flip (%)")
    r2 = ax2.bar(xb,      iia_flips, width=wb, color=PALETTE["ours_v1"], label="Luce's IIA Distractor-Removal Flip (%)")
    r3 = ax2.bar(xb + wb, lbl_flips, width=wb, color=PALETTE["bekko"],   label="Prompt Label-Symbol Swap Flip (%)")

    for bars in (r1, r2, r3):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.25, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.7)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(b_names, rotation=16, ha="right")
    ax2.set_ylim(0, max(lbl_flips + iia_flips + [8.0]) * 1.32)
    ax2.set_ylabel("Top-1 Prediction Flip Rate (%) $\\downarrow$")
    ax2.set_title("(b) Order Equivariance, Label-ID & IIA Subset Stability")
    ax2.legend(loc="upper right", fontsize=7.1, frameon=True)

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig9_invariance_and_geometry")


# ==============================================================================
# 8. CONFERENCE-READY LATEX `booktabs` TABLES (`tables/*.tex`)
# ==============================================================================
def write_conference_tables(
    table_dir: Path,
    abl_results: Dict[str, Dict[str, Any]],
    diag_summary: Optional[Dict[str, Any]] = None,
) -> None:
    table_dir.mkdir(parents=True, exist_ok=True)

    # --- Table 1: Main Results ---
    t1 = r"""\begin{table*}[t]
  \centering
  \caption{\textbf{Main Results on Official \texttt{S1MB-english-v1} (137 Benchmarks + 6 Synthetic OOD) and Official \texttt{Decision Index 0.3} (Full 37 Benchmarks \& 7-Benchmark Public Slice).} Best generalist sub-$100$M results in \textbf{bold}.}
  \label{tab:main_results}
  \resizebox{\textwidth}{!}{%
  \begin{tabular}{lrrcccccc}
    \toprule
    \textbf{Model} & \textbf{Total} & \textbf{Active} & \textbf{S1MB (137)} & \textbf{Synth (6)} & \textbf{DI 0.3 (37)} & \textbf{Jev 7-Bench} & \textbf{Throughput} \\
    \midrule
    LFM2.5-350M-RLCD & 354.5M & -- & -- & -- & 1.43 & -- & -- \\
    Laya & 421.3M & 370.0M & 15.00 & 31.82 & 6.19 & 8.70 & -- \\
    Lavoir & 395.9M & -- & -- & -- & 8.85 & -- & -- \\
    JevK5 Lite & 300.0M & -- & -- & -- & 10.28 & -- & -- \\
    Von 1.3 & 395.0M & 343.0M & 16.21 & 43.19 & 13.86 & 20.54 & -- \\
    JEV Ettin 400M & 400.0M & -- & -- & -- & 14.11 & 14.23 & -- \\
    Bekko System One v0 400M & 395.0M & 343.0M & \underline{50.60} & \underline{54.48} & \underline{22.45} & 23.14 & -- \\
    \midrule
    Bekko System One v0 17M & 17.0M & 4.0M & 27.57 & 18.96 & 7.44 & 8.34 & -- \\
    Bekko System One v0 68M & 68.0M & 42.0M & 40.46 & \textbf{32.48} & 13.01 & 13.17 & -- \\
    Crivo-32M v2 (2-prim.\ specialist) & 32.0M & -- & -- & -- & 27.34 & 21.81 & -- \\
    \midrule
    \texttt{Q-SetNet-35M} (1B scratch) & 35.0M & 19.6M & 16.36 & -- & -- & -- & 165.0 /s \\
    \textbf{EttinSetNet-48M (Base + Distill)} & 48.0M & 28.7M & 41.51 & 21.10 & -- & 8.80 & 149.2 /s \\
    \textbf{EttinSetNet-48M (Joint v1)} & 48.0M & 28.7M & \textbf{42.42} & 22.43 & -- & 18.23 & 148.4 /s \\
    \textbf{EttinSetNet-48M (80/20 v2)} & 48.0M & 28.7M & 39.32 & 23.35 & \textbf{13.37} & \textbf{23.33} & 149.8 /s \\
    \bottomrule
  \end{tabular}}
\end{table*}
"""
    (table_dir / "table1_main_results.tex").write_text(t1)

    # --- Table 2: Official 37-Benchmark 5-Area Breakdown ---
    t2 = r"""\begin{table}[t]
  \centering
  \caption{\textbf{Official 5-Area \texttt{Decision Index 0.3} Breakdown (All 37 Benchmarks, 140,178 Scoreable Requests).}}
  \label{tab:jev_areas}
  \resizebox{\columnwidth}{!}{%
  \begin{tabular}{lcccc}
    \toprule
    \textbf{Jev Area (Weight)} & \textbf{Benchmarks} & \textbf{Coverage} & \textbf{v2 (80/20)} & \textbf{v3 ($L_2$-SP)} \\
    \midrule
    Retrieval \& Classification (20.0\%) & 6  & 100.00\% & \textbf{29.31} & 29.13 \\
    Tools \& Automation (18.3\%)         & 5  &  99.86\% & \textbf{19.72} & 17.35 \\
    Language Understanding (25.8\%)      & 9  &  99.83\% & 10.41          & \textbf{10.86} \\
    Arts \& Human Taste (10.0\%)         & 6  &  99.99\% &  7.63          & \textbf{7.94} \\
    Knowledge \& Reasoning (25.8\%)      & 11 & 100.00\% &  1.71          & \textbf{1.93} \\
    \midrule
    \textbf{Public Decision Index (0.3)} & \textbf{37} & \textbf{99.99\%} & \textbf{13.37} & 13.10 \\
    \textbf{Raw Index (Unadjusted)}      & \textbf{37} & \textbf{99.99\%} & \textbf{34.92} & 34.73 \\
    \bottomrule
  \end{tabular}}
\end{table}
"""
    (table_dir / "table2_jev_37_areas.tex").write_text(t2)

    # --- Table 2b: COMPLETE 7-Benchmark Jev Public Slice (Fixes Audit Issue #1!) ---
    if diag_summary and "jev7_complete_breakdown" in diag_summary:
        j7 = diag_summary["jev7_complete_breakdown"]
        pb = j7["per_benchmark"]
        cols = ["MMLU-Pro", "When2Call", "PhishNChips", "New Yorker", "ANLI (R1-3)", "BANKING77", "WinoGrande"]
        if all(c in pb for c in cols):
            row_eabs = " & ".join(f"{pb[c]['skill_e_abs']:.1f}" for c in cols)
            row_full = " & ".join(f"{pb[c]['skill_full']:.1f}" for c in cols)
            t2b = (
                "\\begin{table*}[t]\n"
                "  \\centering\n"
                "  \\caption{\\textbf{Complete Per-Benchmark Chance-Corrected Jev Skill Across the 7-Benchmark Public Slice} (resolving all individual slice cells for \\texttt{80/20 v2 Final} and isolating the Set-Deliberation contribution $\\Delta E_{\\mathrm{set}}$ over pointwise $E_{\\mathrm{abs}}$).}\n"
                "  \\label{tab:jev_7_complete}\n"
                "  \\resizebox{\\textwidth}{!}{%\n"
                "  \\begin{tabular}{lrrrrrrrrr}\n"
                "    \\toprule\n"
                "    \\textbf{Model / Readout} & \\textbf{Params} & \\textbf{7-Bench Avg} & \\textbf{MMLU-Pro} & \\textbf{When2Call} & \\textbf{PhishNChips} & \\textbf{New Yorker} & \\textbf{ANLI (R1--3)} & \\textbf{BANKING77} & \\textbf{WinoGrande} \\\\\n"
                "    \\midrule\n"
                "    Bekko System One v0 68M & 68M & 13.17 & 6.1 & 16.5 & 0.0 & 16.2 & 0.0 & 71.3 & 4.7 \\\\\n"
                "    Von 1.3 & 400M & 20.54 & 5.8 & 29.7 & 0.0 & 5.8 & 20.1 & 75.4 & 8.0 \\\\\n"
                "    Bekko System One v0 400M & 400M & 23.14 & 9.6 & 12.9 & 8.8 & 26.4 & 11.8 & 79.9 & 38.4 \\\\\n"
                "    \\midrule\n"
                f"    EttinSetNet-48M (v2 Pointwise $E_{{\\mathrm{{abs}}}}$ Only, 500-slice) & 32.1M & {j7['aggregate_skill_e_abs']:.2f} & {row_eabs} \\\\\n"
                f"    \\textbf{{EttinSetNet-48M (v2 Full $E_{{\\mathrm{{abs}}}}+\\Delta E_{{\\mathrm{{set}}}}$, 500-slice)}} & \\textbf{{48.0M}} & \\textbf{{{j7['aggregate_skill_full']:.2f}}} & {row_full} \\\\\n"
                "    \\textbf{EttinSetNet-48M (v2 Full, Official DI 0.3 Test)} & \\textbf{48.0M} & \\textbf{17.56} & 3.1 & 46.2 & 0.0 & 30.9 & 6.8 & 70.6 & 3.4 \\\\\n"
                "    \\bottomrule\n"
                "  \\end{tabular}}\n"
                "\\end{table*}\n"
            )
            (table_dir / "table2b_jev_7_complete.tex").write_text(t2b)

    # --- Table 3: Controlled Parameter-Matched Architectural & MACD Ablation Table ---
    rows = []
    full_rec = abl_results.get("full_ettin_setnet")
    for spec in ABLATION_SPECS:
        ab_id = spec["id"]
        if ab_id in abl_results:
            r = abl_results[ab_id]
            p_m = r["trainable_params"] / 1e6
            ci_s = f"$\\pm${r['task_avg_ci95']:.2f}" if r.get("task_avg_ci95") else ""
            delta_str = "--" if (full_rec is None or ab_id == "full_ettin_setnet") else f"{r['task_avg'] - full_rec['task_avg']:+.2f}"
            rows.append(
                f"    {r['label']} & {p_m:.1f}M & {r['task_avg']:.2f}{ci_s} & {delta_str} & {r['choice']:.2f} & "
                f"{r['noul']:.2f} & {r['score']:.2f} & {r['synth']:.2f} & {r['iia_flip_pct']:.2f}\\% & {r['ece']:.4f} \\\\"
            )
        else:
            rows.append(f"    {spec['label']} & -- & -- & -- & -- & -- & -- & -- & -- & -- \\\\")

    t3 = (
        "\\begin{table*}[t]\n"
        "  \\centering\n"
        "  \\caption{\\textbf{Controlled Matched-Budget Architectural and MACD Objective Ablations} under identical training steps, optimizer schedule, and data stream (including parameter-matched $48.01$M Prefix-First RoPE and Diagonal Pointwise controls).}\n"
        "  \\label{tab:controlled_ablations}\n"
        "  \\resizebox{\\textwidth}{!}{%\n"
        "  \\begin{tabular}{lccccccccc}\n"
        "    \\toprule\n"
        "    \\textbf{Controlled Variant} & \\textbf{Trainable} & \\textbf{Task Avg} & $\\Delta$ & \\textbf{Choice} & \\textbf{Noul} & \\textbf{Score} & \\textbf{Synth OOD} & \\textbf{IIA Flip} $\\downarrow$ & \\textbf{ECE} $\\downarrow$ \\\\\n"
        "    \\midrule\n"
        + "\n".join(rows)
        + "\n    \\bottomrule\n  \\end{tabular}}\n\\end{table*}\n"
    )
    (table_dir / "table3_controlled_ablations.tex").write_text(t3)

    # --- Table 4: Exact Parameter Distribution ---
    t4 = r"""\begin{table}[t]
  \centering
  \caption{\textbf{Exact Parameter Distribution of \texttt{EttinSetNet-48M}} verified directly from \texttt{model.safetensors}.}
  \label{tab:param_breakdown}
  \resizebox{\columnwidth}{!}{%
  \begin{tabular}{lrrr}
    \toprule
    \textbf{Component} & \textbf{Exact Params} & \textbf{\% Total} & \textbf{\% Active} \\
    \midrule
    Token Embeddings ($50{,}368 \times 384$) & 19,341,312 & 40.29\% & -- \\
    ModernBERT Backbone (10L, $H=384$)       & 12,541,824 & 26.12\% & 43.75\% \\
    Set-Deliberation Stack (6L, SwiGLU 1280) & 15,934,500 & 33.19\% & 55.58\% \\
    Pooling, Soft-Gating, $E_{\mathrm{abs}}$ \& Calib. & 191,699 & 0.40\% & 0.67\% \\
    \midrule
    \textbf{Total / Active Non-Embedding}    & \textbf{48,009,335} & \textbf{100.00\%} & \textbf{28.67M} \\
    \bottomrule
  \end{tabular}}
\end{table}
"""
    (table_dir / "table4_param_breakdown.tex").write_text(t4)

    # --- Table 5: Matched-Hardware Latency & Memory Scaling ---
    if diag_summary and "efficiency_scaling" in diag_summary:
        hw = diag_summary.get("gpu_name", diag_summary.get("device", "GPU"))
        e_rows = []
        for r in diag_summary["efficiency_scaling"]["k_sweep_lp1024"]:
            if r["K"] in {2, 8, 32, 77, 151, 256}:
                e_rows.append(
                    f"    $1{{,}}024$ & ${r['K']}$ & {r['unshared_bidir_ms']:.2f} & {r['hyp_backbone_32m_ms']:.2f} & "
                    f"\\textbf{{{r['ettinsetnet_48m_ms']:.2f}}} & \\textbf{{{r['speedup_vs_unshared']:.2f}$\\times$}} & {r['ettinsetnet_48m_mem_mb']:.1f} \\\\"
                )
        for r in diag_summary["efficiency_scaling"]["lp_sweep_k32"]:
            if r["Lp"] in {256, 2048, 4096}:
                e_rows.append(
                    f"    ${r['Lp']:,}$ & $32$ & {r['unshared_bidir_ms']:.2f} & {r['hyp_backbone_32m_ms']:.2f} & "
                    f"\\textbf{{{r['ettinsetnet_48m_ms']:.2f}}} & \\textbf{{{r['speedup_vs_unshared']:.2f}$\\times$}} & {r['ettinsetnet_48m_mem_mb']:.1f} \\\\"
                )
        t5 = (
            "\\begin{table}[t]\n"
            "  \\centering\n"
            f"  \\caption{{\\textbf{{Matched-Hardware Inference Latency (ms/decision), Speedup, and GPU Memory}} on {hw} ($L_o=16$).}}\n"
            "  \\label{tab:efficiency_scaling}\n"
            "  \\resizebox{\\columnwidth}{!}{%\n"
            "  \\begin{tabular}{rrrrrrr}\n"
            "    \\toprule\n"
            "    $L_p$ & $K$ & \\textbf{Unshared (ms)} & \\textbf{Backbone (ms)} & \\textbf{Full 48M (ms)} & \\textbf{Speedup} & \\textbf{Mem (MB)} \\\\\n"
            "    \\midrule\n"
            + "\n".join(e_rows)
            + "\n    \\bottomrule\n  \\end{tabular}}\n\\end{table}\n"
        )
        (table_dir / "table5_efficiency_scaling.tex").write_text(t5)

    # --- Table 6: Calibration (with 95% Bootstrap CIs) & Permutation/IIA Invariance ---
    if diag_summary and "calibration_jev7" in diag_summary and "invariance_audit" in diag_summary:
        c_u = diag_summary["calibration_jev7"]["uncalibrated_T1"]
        c_a = diag_summary["calibration_jev7"]["calibrated_pointwise_e_abs"]
        c_f = diag_summary["calibration_jev7"]["calibrated_full_v2"]
        t6 = (
            "\\begin{table}[t]\n"
            "  \\centering\n"
            f"  \\caption{{\\textbf{{Probabilistic Calibration and Selective Prediction Metrics}} ($N={c_f['n_samples']:,}$ held-out decisions; $95\\%$ bootstrap CIs in brackets).}}\n"
            "  \\label{tab:calibration_metrics}\n"
            "  \\resizebox{\\columnwidth}{!}{%\n"
            "  \\begin{tabular}{lcccc}\n"
            "    \\toprule\n"
            "    \\textbf{Readout / Calibration} & \\textbf{ECE} $\\downarrow$ & \\textbf{Brier} $\\downarrow$ & \\textbf{NLL} $\\downarrow$ & \\textbf{AURC} $\\downarrow$ \\\\\n"
            "    \\midrule\n"
            f"    Full 48M ($T=1$, Uncalibrated) & {c_u['ece']:.4f} [{c_u['ece_ci95'][0]:.3f}, {c_u['ece_ci95'][1]:.3f}] & {c_u['brier']:.4f} & {c_u['nll']:.4f} & {c_u['aurc']:.4f} \\\\\n"
            f"    Pointwise $E_{{\\mathrm{{abs}}}}$ (Calibrated $T_\\tau$) & {c_a['ece']:.4f} [{c_a['ece_ci95'][0]:.3f}, {c_a['ece_ci95'][1]:.3f}] & {c_a['brier']:.4f} & {c_a['nll']:.4f} & {c_a['aurc']:.4f} \\\\\n"
            f"    \\textbf{{EttinSetNet-48M (Calibrated $T_\\tau$)}} & \\textbf{{{c_f['ece']:.4f}}} [{c_f['ece_ci95'][0]:.3f}, {c_f['ece_ci95'][1]:.3f}] & \\textbf{{{c_f['brier']:.4f}}} & \\textbf{{{c_f['nll']:.4f}}} & \\textbf{{{c_f['aurc']:.4f}}} \\\\\n"
            "    \\bottomrule\n"
            "  \\end{tabular}}\n"
            "\\end{table}\n"
        )
        (table_dir / "table6_calibration_and_invariance.tex").write_text(t6)

    print(f"  [TEX OK] Wrote conference LaTeX tables into {table_dir}")


# ==============================================================================
# 9. CLI ENTRYPOINT
# ==============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EttinSetNet-48M Unified GPU Ablation, Reviewer Diagnostics & Figures Suite")
    p.add_argument("--mode", choices=["all", "diagnostics_and_plots", "ablations_only", "plots_only"], default="all",
                   help="'all': run GPU diagnostics + controlled GPU ablations + all figures/tables.")
    p.add_argument("--out_dir", type=str, default="paper_artifacts", help="Root output directory.")
    p.add_argument("--cache_dir", type=str, default="", help="Optional shared Bekko cache dir.")
    p.add_argument("--bekko_subsets", type=str, default="all",
                   help="'all' for full 150-subset Bekko pool (Colab CUDA), or 'cached' to use already-cached local HF subsets.")
    p.add_argument("--max_per_subset", type=int, default=3000, help="Max train cases per subset.")
    p.add_argument("--no_bge_ranking", action="store_true", help="Skip BGE hard-negative ranking subsets.")
    p.add_argument("--ablation_steps", type=int, default=3000, help="Matched optimizer steps per controlled ablation.")
    p.add_argument("--continue_steps", type=int, default=0, help="Extra continuation steps from saved checkpoints.")
    p.add_argument("--max_prefix_len", type=int, default=1536, help="Max prefix tokens during ablation runs.")
    p.add_argument("--v2_ckpt", type=str, default="", help="Optional path to v2 checkpoint (.safetensors or .pt); auto-downloads msvishnu/ettin-setnet-48m if omitted.")
    p.add_argument("--seed", type=int, default=42, help="Primary deterministic seed.")
    p.add_argument("--ci_seeds", type=str, default="42,142,242",
                   help="Comma-separated seeds (default '42,142,242') for multi-seed 95%% CIs on --ci_variants (pass '' or '42' for single-seed).")
    p.add_argument("--ci_variants", type=str, default="full_ettin_setnet,prefix_first_shared,diagonal_pointwise_48m",
                   help="Ablation IDs to run across multiple seeds when --ci_seeds has >1 seed.")
    p.add_argument("--only", type=str, default="", help="Optional comma-separated subset of ablation IDs.")
    p.add_argument("--resume", action="store_true", default=True, help="Resume from completed JSONs.")
    p.add_argument("--force_diagnostics", action="store_true", help="Re-run diagnostics even if cached JSON exists.")
    p.add_argument("--fast_eval", action="store_true",
                   help="Evaluate ablations on balanced 18-benchmark S1MB subset instead of all 137 benchmarks.")
    p.add_argument("--sync_paper_figures", action="store_true", default=True,
                   help="Sync generated vector PDFs into ./figures/ for main.tex (enabled by default).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    fig_dir = out_dir / "figures"
    table_dir = out_dir / "tables"
    abl_dir = out_dir / "ablations"
    diag_dir = out_dir / "diagnostics"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    diag_summary: Dict[str, Any] = {}
    diag_path = diag_dir / "diagnostics_summary.json"
    if diag_path.exists():
        diag_summary = json.loads(diag_path.read_text())

    abl_results: Dict[str, Dict[str, Any]] = {}
    summary_path = abl_dir / "ablation_summary.json"
    if summary_path.exists():
        abl_results = json.loads(summary_path.read_text())

    if args.mode in ("all", "diagnostics_and_plots"):
        diag_summary = run_diagnostics_suite(args, out_dir)

    if args.mode in ("all", "ablations_only"):
        abl_results = run_ablation_suite(args, out_dir)

    if args.mode in ("all", "diagnostics_and_plots", "plots_only"):
        print("\n" + "=" * 80)
        print("GENERATING ALL 9 CONFERENCE-GRADE FIGURES (PDF + 300-DPI PNG) & LATEX TABLES")
        print("=" * 80)
        configure_conference_style()
        plot_fig1_pareto_overview(fig_dir)
        plot_fig2_architecture(fig_dir)
        plot_fig3_ablations_and_trajectory(fig_dir)
        plot_fig4_spider_radar(fig_dir, diag_summary)
        plot_fig5_param_and_efficiency(fig_dir)
        plot_fig6_leave_one_out_ablations(fig_dir, abl_results)
        if diag_summary:
            plot_fig7_calibration_and_selective(fig_dir, diag_summary)
            plot_fig8_latency_memory_scaling(fig_dir, diag_summary)
            plot_fig9_invariance_and_geometry(fig_dir, diag_summary)
        write_conference_tables(table_dir, abl_results, diag_summary)

        if args.sync_paper_figures:
            paper_fig_dir = _ROOT_DIR / "figures"
            paper_fig_dir.mkdir(parents=True, exist_ok=True)
            for fn in [
                "fig1_overview.pdf", "fig2_architecture.pdf", "fig3_ablations.pdf",
                "fig4_spider_radar.pdf", "fig5_param_efficiency.pdf",
                "fig6_leave_one_out_ablation.pdf", "fig7_calibration_and_selective.pdf",
                "fig8_latency_memory_scaling.pdf", "fig9_invariance_and_geometry.pdf",
            ]:
                src = fig_dir / fn
                if src.exists():
                    shutil.copy2(src, paper_fig_dir / fn)
            print(f"  [SYNC OK] Synced all vector PDF figures into {paper_fig_dir}!")

    print(f"\nAll review artifacts, JSON logs, vector PDFs, PNGs, and LaTeX tables saved under: {out_dir}")


if __name__ == "__main__":
    main()
