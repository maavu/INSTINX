#!/usr/bin/env python3
"""Quick inference demo for EttinSetNet-48M across choice, noul, and score primitives.

Usage:
    python scripts/quick_demo.py
    python scripts/quick_demo.py --model_dir path/to/local/model
    python scripts/quick_demo.py --offline_smoke   # zero-download random-weights sanity check
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from ettin_setnet import EttinSetNet, ModelConfig, from_pretrained


def run_offline_smoke() -> None:
    """Fast 1-second forward pass on tiny random weights to verify architecture."""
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
    model = EttinSetNet(cfg).eval()
    pref_ids = torch.randint(10, 500, (1, 24))
    pref_mask = torch.ones_like(pref_ids, dtype=torch.bool)
    opt_ids = torch.randint(10, 500, (1, 4, 8))
    opt_mask = torch.ones_like(opt_ids, dtype=torch.bool)
    opt_valid = torch.ones((1, 4), dtype=torch.bool)
    task_types = torch.zeros((1,), dtype=torch.long)
    opt_values = torch.zeros((1, 4), dtype=torch.float32)
    with torch.no_grad():
        logits = model(pref_ids, pref_mask, opt_ids, opt_mask, opt_valid, task_types, opt_values)
        probs = torch.softmax(logits[0], dim=-1).tolist()
    print("[offline_smoke] OK | logits shape:", tuple(logits.shape), "| probs:", [round(p, 4) for p in probs])


def main() -> None:
    parser = argparse.ArgumentParser(description="EttinSetNet-48M Inference Demo")
    parser.add_argument("--model_dir", type=str, default="msvishnu/ettin-setnet-48m")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--offline_smoke", action="store_true", help="Run zero-download architecture smoke check.")
    args = parser.parse_args()

    if args.offline_smoke:
        run_offline_smoke()
        return

    engine = from_pretrained(args.model_dir, device=args.device)
    engine.warmup()

    resp, meta = engine(
        state="User: Can you check if flight BA-284 to London is delayed, and summarize the policy?",
        questions={
            "tool": {
                "type": "choice",
                "instructions": "Which tool should be called next?",
                "criteria": {
                    "book_hotel": "book_hotel(city, checkin, checkout)",
                    "get_flight_status": "get_flight_status(flight_number, date)",
                    "reply_direct": "Reply directly without calling a tool",
                },
            },
            "needs_realtime_data": {
                "type": "noul",
                "instructions": "Does answering this request require live external data?",
            },
            "urgency": {
                "type": "score",
                "instructions": "Rate the urgency of this user request from 1 (low) to 5 (critical).",
                "criteria": {"1": "Low", "2": "Normal", "3": "Moderate", "4": "High", "5": "Critical"},
            },
        },
    )
    print(json.dumps({"answers": resp["answers"], "meta": meta}, indent=2))


if __name__ == "__main__":
    main()
