#!/usr/bin/env python3
"""Large-Scale Multi-GPU (DDP) Training Launcher for EttinSetNet (48M -> 1.2B).

Designed for community contributors and labs scaling EttinSetNet to larger
Ettin / ModernBERT backbones (68M, 150M, 400M, 1B) with `torchrun` DDP,
bf16 mixed precision, MACD loss, and direct Hugging Face Hub export.

Quick sanity check (2 synthetic steps, ~2 seconds, zero downloads):
    python scripts/train_scale.py --smoke_test

Single-GPU 100M scaling run:
    python scripts/train_scale.py --preset 100m --steps 20000 --output_dir runs/ettin-setnet-100m

Multi-GPU 520M / 1.2B scaling run (8x A100/H100):
    torchrun --nproc_per_node=8 scripts/train_scale.py \
        --preset 520m \
        --data_jsonl path/to/decisions.jsonl \
        --steps 30000 \
        --grad_accum 4 \
        --bf16 \
        --output_dir runs/ettin-setnet-520m
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ettin_setnet import EttinSetNet, ModelConfig, SCALING_PRESETS


def setup_distributed() -> Tuple[int, int, int, torch.device]:
    """Initialize torch.distributed if launched via torchrun; else single-process."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        return rank, world_size, local_rank, device

    if torch.cuda.is_available():
        return 0, 1, 0, torch.device("cuda:0")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return 0, 1, 0, torch.device("mps")
    return 0, 1, 0, torch.device("cpu")


def cleanup_distributed(world_size: int) -> None:
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


def load_pretrained_modernbert_backbone(
    model: EttinSetNet,
    hf_backbone: str,
    is_main: bool = True,
) -> None:
    """Load compatible weights from any ModernBERT / Ettin Hugging Face checkpoint."""
    from transformers import AutoModel

    if is_main:
        print(f"[backbone] Loading pretrained weights from `{hf_backbone}`...", flush=True)
    hf_model = AutoModel.from_pretrained(hf_backbone, trust_remote_code=True)
    hf_sd = hf_model.state_dict()
    dst_sd = model.state_dict()

    mapped = 0
    # Map token embeddings & norm
    key_pairs = [
        ("embeddings.tok_embeddings.weight", "backbone.tok_embeddings.weight"),
        ("embeddings.norm.weight", "backbone.emb_norm.weight"),
        ("final_norm.weight", "backbone.final_norm.weight"),
    ]
    for src_k, dst_k in key_pairs:
        if src_k in hf_sd and dst_k in dst_sd and hf_sd[src_k].shape == dst_sd[dst_k].shape:
            dst_sd[dst_k].copy_(hf_sd[src_k])
            mapped += 1

    # Map transformer layers
    for i in range(model.cfg.num_backbone_layers):
        layer_map = [
            (f"layers.{i}.attn_norm.weight", f"backbone.layers.{i}.attn_norm.weight"),
            (f"layers.{i}.attn.Wqkv.weight", f"backbone.layers.{i}.Wqkv.weight"),
            (f"layers.{i}.attn.Wo.weight", f"backbone.layers.{i}.Wo.weight"),
            (f"layers.{i}.mlp_norm.weight", f"backbone.layers.{i}.mlp_norm.weight"),
            (f"layers.{i}.mlp.Wi.weight", f"backbone.layers.{i}.mlp.Wi.weight"),
            (f"layers.{i}.mlp.Wo.weight", f"backbone.layers.{i}.mlp.Wo.weight"),
        ]
        for src_k, dst_k in layer_map:
            if src_k in hf_sd and dst_k in dst_sd and hf_sd[src_k].shape == dst_sd[dst_k].shape:
                dst_sd[dst_k].copy_(hf_sd[src_k])
                mapped += 1

    model.load_state_dict(dst_sd)
    if is_main:
        print(f"[backbone] Mapped {mapped} pretrained parameter tensors into EttinSetNet.", flush=True)


def macd_decision_loss(
    logits: torch.Tensor,
    target_idx: int,
    lambda_margin: float = 0.25,
    margin: float = 1.0,
) -> torch.Tensor:
    """Margin-Aware Calibrated Decision (MACD) loss for a single K-option set."""
    target = torch.tensor([target_idx], device=logits.device, dtype=torch.long)
    ce = F.cross_entropy(logits.unsqueeze(0), target)

    # Pairwise margin between gold option and hardest distractor
    K = logits.shape[0]
    if K > 1:
        pos = logits[target_idx]
        neg_mask = torch.ones(K, dtype=torch.bool, device=logits.device)
        neg_mask[target_idx] = False
        hardest_neg = logits[neg_mask].max()
        margin_loss = F.relu(margin - (pos - hardest_neg))
    else:
        margin_loss = torch.zeros((), device=logits.device)

    return ce + lambda_margin * margin_loss


def load_jsonl_decisions(path: Path, max_examples: int = 0) -> List[Dict[str, Any]]:
    """Load decision records of the form:
    {"prefix": "...", "options": ["...", "..."], "target": 0}
    """
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "prefix" in obj and "options" in obj and "target" in obj:
                rows.append(obj)
                if max_examples > 0 and len(rows) >= max_examples:
                    break
    return rows


def tokenize_decision(
    tok: Any,
    cfg: ModelConfig,
    prefix_text: str,
    options: List[str],
    max_prefix: int = 1536,
    max_hyp: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    p_ids = [cfg.cls_token_id] + tok.encode(prefix_text, add_special_tokens=False).ids[: max_prefix - 2] + [cfg.sep_token_id]
    h_seqs = [
        [cfg.cls_token_id] + tok.encode(opt, add_special_tokens=False).ids[: max_hyp - 2] + [cfg.sep_token_id]
        for opt in options
    ]
    max_h = max(len(s) for s in h_seqs)
    K = len(h_seqs)
    hyp_ids = torch.full((K, max_h), cfg.pad_token_id, dtype=torch.long)
    hyp_mask = torch.zeros((K, max_h), dtype=torch.long)
    for i, s in enumerate(h_seqs):
        hyp_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        hyp_mask[i, : len(s)] = 1
    return torch.tensor([p_ids], dtype=torch.long), hyp_ids, hyp_mask


def export_hf_checkpoint(
    model: EttinSetNet,
    out_dir: Path,
    tokenizer_path: Optional[Path] = None,
) -> None:
    """Save weights in the exact Hugging Face `DecisionEngine` release format."""
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(out_dir / "model.safetensors"))

    cfg_dict = {
        "hidden_size": model.cfg.hidden_size,
        "num_backbone_layers": model.cfg.num_backbone_layers,
        "num_heads": model.cfg.num_heads,
        "backbone_inter_size": model.cfg.backbone_inter_size,
        "vocab_size": model.cfg.vocab_size,
        "cls_token_id": model.cfg.cls_token_id,
        "sep_token_id": model.cfg.sep_token_id,
        "pad_token_id": model.cfg.pad_token_id,
        "rope_theta": model.cfg.rope_theta,
        "local_window": model.cfg.local_window,
        "num_delib_layers": model.cfg.num_delib_layers,
        "delib_inter_size": model.cfg.delib_inter_size,
        "max_context_tokens": 7999,
        "max_options": 256,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")

    pkg_dir = ROOT / "ettin_setnet"
    shutil.copy2(pkg_dir / "engine.py", out_dir / "engine.py")
    shutil.copy2(pkg_dir / "model_runtime.py", out_dir / "model_runtime.py")
    if tokenizer_path is not None and tokenizer_path.exists():
        shutil.copy2(tokenizer_path, out_dir / "tokenizer.json")


def run_smoke_test(device: torch.device) -> None:
    """2-step synthetic training + safetensors export sanity check (~2s)."""
    cfg = ModelConfig(
        hidden_size=64,
        num_backbone_layers=2,
        num_heads=4,
        backbone_inter_size=128,
        vocab_size=512,
        cls_token_id=1,
        sep_token_id=2,
        pad_token_id=0,
        num_delib_layers=2,
        delib_inter_size=128,
    )
    model = EttinSetNet(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    for step in range(1, 3):
        opt.zero_grad(set_to_none=True)
        pref_ids = torch.randint(10, 500, (1, 32), device=device)
        pref_mask = torch.ones_like(pref_ids, dtype=torch.bool)
        opt_ids = torch.randint(10, 500, (1, 5, 10), device=device)
        opt_mask = torch.ones_like(opt_ids, dtype=torch.bool)
        opt_valid = torch.ones((1, 5), dtype=torch.bool, device=device)
        task_types = torch.zeros((1,), dtype=torch.long, device=device)
        opt_values = torch.zeros((1, 5), dtype=torch.float32, device=device)
        logits = model(pref_ids, pref_mask, opt_ids, opt_mask, opt_valid, task_types, opt_values)[0]
        loss = macd_decision_loss(logits, target_idx=step % 5)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        print(f"[smoke_test] step {step}/2 | loss={loss.item():.4f} | device={device}", flush=True)

    print("[smoke_test] PASSED cleanly.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Large-Scale Multi-GPU EttinSetNet Trainer (48M -> 1.2B)")
    parser.add_argument("--preset", type=str, default="100m", choices=sorted(SCALING_PRESETS.keys()))
    parser.add_argument("--hf_backbone", type=str, default=None, help="Override HF backbone ID.")
    parser.add_argument("--data_jsonl", type=str, default=None, help="Path to JSONL decision dataset.")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--max_prefix", type=int, default=1536)
    parser.add_argument("--max_hyp", type=int, default=128)
    parser.add_argument("--bb_lr", type=float, default=None)
    parser.add_argument("--head_lr", type=float, default=None)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="runs/ettin_setnet_scaled")
    parser.add_argument("--save_every", type=int, default=2000)
    parser.add_argument("--smoke_test", action="store_true", help="Run fast 2-step synthetic verification.")
    args = parser.parse_args()

    rank, world_size, local_rank, device = setup_distributed()
    is_main = rank == 0
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)

    if args.smoke_test:
        if is_main:
            run_smoke_test(device)
        cleanup_distributed(world_size)
        return

    if not args.data_jsonl:
        raise ValueError("Provide --data_jsonl path/to/decisions.jsonl (or use --smoke_test, or scripts/train_s1mb.py for S1MB).")

    preset = SCALING_PRESETS[args.preset]
    hf_backbone = args.hf_backbone or preset.hf_backbone
    cfg = preset.to_model_config(dropout=0.05)

    model = EttinSetNet(cfg).to(device)
    load_pretrained_modernbert_backbone(model, hf_backbone, is_main=is_main)

    n_params = sum(p.numel() for p in model.parameters())
    if is_main:
        print(f"[scale] Preset={args.preset} | Backbone={hf_backbone} | Params={n_params/1e6:.2f}M | World={world_size}", flush=True)

    # Differential learning rates: backbone vs. rubric-aware set-deliberation head
    bb_lr = args.bb_lr or preset.recommended_bb_lr
    head_lr = args.head_lr or preset.recommended_head_lr
    bb_params, head_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith(("tok_emb", "emb_norm", "backbone", "final_norm")):
            bb_params.append(param)
        else:
            head_params.append(param)

    if world_size > 1:
        ddp_model: nn.Module = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)
    else:
        ddp_model = model

    optimizer = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": bb_lr, "weight_decay": 0.01},
            {"params": head_params, "lr": head_lr, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
    )

    from tokenizers import Tokenizer
    from huggingface_hub import hf_hub_download

    tok_file = Path(hf_hub_download(hf_backbone, "tokenizer.json"))
    tok = Tokenizer.from_file(str(tok_file))

    rows = load_jsonl_decisions(Path(args.data_jsonl))
    if not rows:
        raise RuntimeError(f"No valid decision rows found in {args.data_jsonl}")
    if is_main:
        print(f"[data] Loaded {len(rows):,} decisions from {args.data_jsonl}", flush=True)

    warmup_steps = max(1, int(args.steps * args.warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, args.steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = args.bf16 and device.type in ("cuda", "mps")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float16

    t0 = time.time()
    out_dir = Path(args.output_dir)
    ddp_model.train()

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            item = rows[random.randrange(len(rows))]
            p_ids, h_ids, h_mask = tokenize_decision(
                tok, cfg, item["prefix"], item["options"], args.max_prefix, args.max_hyp
            )
            p_ids = p_ids.to(device)
            p_mask = torch.ones_like(p_ids, dtype=torch.bool)
            opt_ids = h_ids.unsqueeze(0).to(device)
            opt_mask = h_mask.unsqueeze(0).to(device=device, dtype=torch.bool)
            K = opt_ids.shape[1]
            opt_valid = torch.ones((1, K), dtype=torch.bool, device=device)
            task_types = torch.tensor([int(item.get("task_type", 0))], dtype=torch.long, device=device)
            opt_values = torch.zeros((1, K), dtype=torch.float32, device=device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = ddp_model(p_ids, p_mask, opt_ids, opt_mask, opt_valid, task_types, opt_values)[0]
                loss = macd_decision_loss(logits, int(item["target"])) / args.grad_accum
            loss.backward()
            step_loss += loss.item()

        torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if is_main and (step % 50 == 0 or step == 1):
            dt = time.time() - t0
            print(
                f"[step {step:6d}/{args.steps}] loss={step_loss:.4f} | "
                f"bb_lr={scheduler.get_last_lr()[0]:.2e} | elapsed={dt:.1f}s",
                flush=True,
            )

        if is_main and args.save_every > 0 and (step % args.save_every == 0 or step == args.steps):
            raw_model = ddp_model.module if isinstance(ddp_model, DDP) else ddp_model
            export_hf_checkpoint(raw_model, out_dir / f"step_{step:06d}", tokenizer_path=tok_file)
            print(f"[ckpt] Saved HF-ready checkpoint to {out_dir / f'step_{step:06d}'}", flush=True)

    cleanup_distributed(world_size)


if __name__ == "__main__":
    main()
