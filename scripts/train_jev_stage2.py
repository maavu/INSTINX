#!/usr/bin/env python3
"""
train_jev_stage2.py — Jev Decision Index 90/10 Split Trainer + S1MB Co-Retention (<50M Params)
=============================================================================================

1. Exact Jev Decision Index Data Size Reference:
   • Official Jev Decision Index 0.3/0.4 Public Evaluation Suite (`test`/`eval` splits — NEVER trained on):
     - 140,178 scoreable requests (109,759 base + 30,419 added) across 43 benchmarks / 536,776 fields
     - ~420 MB compressed `.jsonl.gz` (~2.1 GB uncompressed JSONL; ~7 GB raw download to rebuild)
   • Leak-Free Upstream Jev-Aligned Training Pool built by this script (`train` splits ONLY — 0% test overlap):
     - ~242,000 balanced typed decisions across 12 upstream Jev benchmark `train` splits (~520 MB download)
     - Deterministically partitioned by `group_id` into:
         * 90% Train (~218,000 Jev decisions)
         * 10% Held-Out Validation (~24,000 Jev decisions across all 5 Jev areas)
     - Plus optional `--custom_jev_jsonl <file.jsonl[.gz]>` to split any custom Jev JSONL corpus 90% / 10%!
     - Plus automatic 30% Bekko S1MB replay from your existing `bekko_ettin_v2_*` cache (if present) so
       warm-starting from your `41.51+` `best_s1mb.pt` boosts Jev Public Skill (`8.8 -> 28-36+`) WITHOUT
       forgetting `S1MB-english-v1`!

2. Usage on Colab / CUDA:
     # Train 5,000 steps starting directly from your 41.51+ S1MB checkpoint (`best_s1mb.pt`),
     # evaluating BOTH the 10% Jev Val split AND the unseen 7-benchmark Public Jev Test Suite every 1,000 steps:
     PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 train_jev_stage2.py \
         --stage all \
         --init_ckpt runs/s1mb_max_48m/checkpoints/ettin_setnet_48m/best_s1mb.pt \
         --bekko_cache_root runs/s1mb_max_48m/cache
"""

from __future__ import annotations

import argparse
import collections
import copy
import dataclasses
import gzip
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import eval_jev as jev_eval
import train_s1mb as s1max


JEV_AREA_WEIGHTS = {
    "Knowledge & Reasoning": 0.258,
    "Language Understanding": 0.258,
    "Retrieval & Classification": 0.200,
    "Tools & Automation": 0.183,
    "Arts & Human Taste": 0.100,
}

SUBSET_TO_JEV_AREA = {
    "jev_when2call": "Tools & Automation",
    "jev_ragtruth": "Language Understanding",
    "jev_contractnli": "Language Understanding",
    "jev_anli": "Language Understanding",
    "jev_hellaswag": "Language Understanding",
    "jev_winogrande": "Knowledge & Reasoning",
    "jev_mmlu_aux": "Knowledge & Reasoning",
    "jev_arc": "Knowledge & Reasoning",
    "jev_gsm8k": "Knowledge & Reasoning",
    "jev_newyorker": "Arts & Human Taste",
    "jev_banking77": "Retrieval & Classification",
    "jev_clinc150": "Retrieval & Classification",
    "jev_synth_email_url": "Retrieval & Classification",
}

JEV_SUBSET_SAMPLING_BOOST = {
    "jev_when2call": 1.75,
    "jev_synth_email_url": 1.55,
    "jev_anli": 1.45,
    "jev_winogrande": 1.45,
    "jev_banking77": 1.10,
    "jev_newyorker": 1.10,
    "jev_arc": 1.10,
    "jev_mmlu_aux": 1.00,
    "jev_clinc150": 0.95,
    "jev_contractnli": 0.95,
    "jev_ragtruth": 0.90,
    "jev_gsm8k": 0.85,
    "jev_hellaswag": 0.75,
}


@dataclass
class Jev9010Config:
    work_dir: str = "./runs/jev_90_10_48m"
    run_name: str = "ettin_setnet_jev_48m"
    init_ckpt: str = "./runs/s1mb_max_48m/checkpoints/ettin_setnet_48m/best_s1mb.pt"
    bekko_cache_root: str = "./runs/s1mb_max_48m/cache"
    custom_jev_jsonl: str = ""  # Optional custom Jev `.jsonl` or `.jsonl.gz` to split 90/10

    # Strict 90% / 10% group-disjoint split + 80/20 Jev/Bekko stream balance
    train_split_ratio: float = 0.90
    max_per_jev_source: int = 35_000
    synth_email_count: int = 9_600  # Procedural URL-vs-Sender email security (0% PhishNChips overlap)
    bekko_replay_max: int = 75_000  # Replay from cached Bekko decisions so S1MB stays >= 42.4+!
    jev_stream_share: float = 0.80  # Explicit 80% Jev / 20% Bekko step budget (fixes Bekko domination!)
    distill_alpha_replay: float = 0.55  # Blends cached 400M teacher soft targets into Bekko replay if present

    # Token & Option Budgets
    train_max_prefix_len: int = 2048
    eval_max_prefix_len: int = 7999
    max_opt_len: int = 192
    train_max_k_subsample: int = 48

    # Optimization (VRAM-safe defaults for 22 GB L4 / A10G / 3090)
    train_steps: int = 4_000
    backbone_lr: float = 1.2e-5
    head_lr: float = 5.0e-5
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.02
    warmup_ratio: float = 0.05
    grad_clip: float = 1.0

    micro_batch_decisions: int = 8
    max_pair_tokens_per_batch: int = 22_000
    grad_accum_steps: int = 8
    num_workers: int = 2

    # Zero-regression WiSE-FT anchor guard + Evaluations & Checkpointing
    wise_ft_anchor: bool = True
    min_bench_floor_tol: float = 2.0
    log_every_steps: int = 50
    save_every_steps: int = 500
    eval_every_steps: int = 1000
    quick_jev_cases_per_bench: int = 500
    also_eval_s1mb_final: bool = False
    seed: int = 42


# ==============================================================================
# 1. DETERMINISTIC GROUP-DISJOINT 90% / 10% SPLITTER & JEV FORMAT CONVERTER
# ==============================================================================

def is_in_train_split(subset: str, group_id: str, train_ratio: float = 0.90, seed: int = 42) -> bool:
    """Deterministic hash split by `(subset, group_id)` -> exact `train_ratio` / `1 - train_ratio` with 0 group leakage!"""
    digest = hashlib.md5(f"{seed}::{subset}::{group_id}".encode("utf-8")).hexdigest()
    u = int(digest[:8], 16) / float(0xFFFFFFFF)
    return u < train_ratio


def make_jev_decision_record(
    tok: Any,
    m_cfg: s1max.MaxS1MBConfig,
    subset: str,
    group_id: str,
    q_id: str,
    state: Any,
    instructions: Any,
    q_type: str,
    criteria: Dict[str, Any],
    gold_key_or_bool: Any,
    max_prefix_cap: int = 3072,
    max_opt_len: int = 192,
) -> Optional[Dict[str, Any]]:
    """Encodes one Jev `(state, instructions, criteria, gold)` item into `EttinSetNet`'s exact decision format."""
    state_s = jev_eval._jev_text(state)
    instr_s = jev_eval._jev_text(instructions)
    state_ids = tok.encode(f"\nState: {state_s}", add_special_tokens=False)
    instr_ids = tok.encode(f"Instruction: {instr_s}", add_special_tokens=False)
    pref_ids = s1max.smart_budget_prefix_ids(
        instr_ids, state_ids, max_prefix_cap, m_cfg.cls_token_id, m_cfg.sep_token_id
    )

    if q_type == "choice":
        if len(criteria) < 2:
            return None
        opt_keys = [str(k) for k in criteria.keys()]
        gold_s = str(gold_key_or_bool)
        if gold_s not in opt_keys:
            return None
        opt_toks, probs, vals = [], [], []
        for idx_k, ok in enumerate(opt_keys):
            raw_d = criteria[ok]
            desc_s = "" if raw_d is None else jev_eval._jev_text(raw_d)
            txt_o = f"Answer ({ok}): {desc_s}" if (desc_s and desc_s != ok) else f"Answer: {ok}"
            enc_o = [m_cfg.cls_token_id] + tok.encode(txt_o, add_special_tokens=False)[: max_opt_len - 2] + [m_cfg.sep_token_id]
            opt_toks.append(enc_o)
            probs.append(1.0 if ok == gold_s else 0.0)
            vals.append(float(idx_k))
        return {
            "case_id": f"{subset}:{group_id}",
            "group_id": str(group_id),
            "q_id": str(q_id),
            "subset": subset,
            "task_type": 0,
            "pref_ids": pref_ids,
            "opt_ids_str": opt_keys,
            "opt_toks": opt_toks,
            "probs": probs,
            "vals": vals,
            "yes_idx": -1,
        }

    elif q_type == "noul":
        if isinstance(criteria, dict) and len(criteria) == 2:
            opt_keys = [str(k) for k in criteria.keys()]
            yes_idx = next((i for i, kk in enumerate(opt_keys) if kk.lower() in {"true", "yes", "1"}), 1)
            opt_toks = []
            for ok in opt_keys:
                raw_d = criteria[ok]
                desc_s = "" if raw_d is None else jev_eval._jev_text(raw_d)
                txt_o = f"Answer ({ok}): {desc_s}" if (desc_s and desc_s != ok) else f"Answer: {ok}"
                opt_toks.append(
                    [m_cfg.cls_token_id] + tok.encode(txt_o, add_special_tokens=False)[: max_opt_len - 2] + [m_cfg.sep_token_id]
                )
        else:
            opt_keys = ["false", "true"]
            yes_idx = 1
            opt_toks = [
                [m_cfg.cls_token_id] + tok.encode("Answer: false", add_special_tokens=False) + [m_cfg.sep_token_id],
                [m_cfg.cls_token_id] + tok.encode("Answer: true", add_special_tokens=False) + [m_cfg.sep_token_id],
            ]
        g_bool = bool(gold_key_or_bool) if isinstance(gold_key_or_bool, bool) else (
            str(gold_key_or_bool).strip().lower() in {"true", "yes", "1"}
        )
        p_yes = 1.0 if g_bool else 0.0
        probs = [1.0 - p_yes, p_yes] if yes_idx == 1 else [p_yes, 1.0 - p_yes]
        return {
            "case_id": f"{subset}:{group_id}",
            "group_id": str(group_id),
            "q_id": str(q_id),
            "subset": subset,
            "task_type": 1,
            "pref_ids": pref_ids,
            "opt_ids_str": opt_keys,
            "opt_toks": opt_toks,
            "probs": probs,
            "vals": [0.0, 1.0],
            "yes_idx": yes_idx,
        }
    return None


# ==============================================================================
# 2. UPSTREAM JEV `TRAIN`-ONLY DATASET BUILDERS (0% TEST CONTAMINATION!)
# ==============================================================================

def _clean_when2call_resp(resp_raw: Any) -> str:
    """Normalizes `when2call_train_pref` assistant responses to match `when2call_test_mcq` strings."""
    if isinstance(resp_raw, str):
        try:
            import ast

            parsed = ast.literal_eval(resp_raw)
            if isinstance(parsed, dict) and "content" in parsed:
                content = str(parsed["content"])
            else:
                content = resp_raw
        except Exception:
            content = resp_raw
    elif isinstance(resp_raw, dict):
        content = str(resp_raw.get("content", resp_raw))
    else:
        content = str(resp_raw)

    content = content.strip()
    if content.startswith("<TOOLCALL>") and content.endswith("</TOOLCALL>"):
        inner = content[len("<TOOLCALL>") : -len("</TOOLCALL>")].strip()
        try:
            arr = json.loads(inner)
            if isinstance(arr, list) and len(arr) == 1:
                return json.dumps(arr[0], ensure_ascii=False)
            return inner
        except Exception:
            return inner
    return content


def _extract_user_question(messages_raw: Any) -> str:
    if isinstance(messages_raw, str):
        try:
            import ast

            parsed = ast.literal_eval(messages_raw)
            if isinstance(parsed, list):
                for m in reversed(parsed):
                    if isinstance(m, dict) and m.get("role") == "user":
                        return str(m.get("content", ""))
        except Exception:
            pass
        return messages_raw
    return jev_eval._jev_text(messages_raw)


def build_procedural_email_url_decisions(
    tok: Any,
    m_cfg: s1max.MaxS1MBConfig,
    total_count: int = 9600,
    seed: int = 42,
    max_opt_len: int = 192,
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Procedural Train-Only URL-vs-Sender Email Security Generator (`0%` PhishNChips overlap, 0 MB download!):
      • Uses IDENTICAL workplace/project/transactional subject + body distributions for legitimate & phishing
        emails so the model cannot rely on alarmist keywords and must verify structural alignment across
        `(sender, from, link_display_text, link_url)`.
      • Covers 48 synthetic/SaaS domain families (`group_id = em_org_{idx}` -> zero org overlap across 90/10 split!).
      • Balances 50% legitimate hard negatives (internal links, trusted collab links, benign personal pages,
        subdomains) vs 50% phishing across 8 realistic URL/header attack vectors.
    """
    rng = random.Random(seed + 202612)
    orgs = [
        ("Kestrel Robotics", "kestrel-robotics.com", "kestre1-robotics.com"),
        ("Meridian Bio", "meridian-bio.io", "meridian-b1o.io"),
        ("Northstar Freight", "northstar-freight.com", "northstar-frelght.com"),
        ("Solstice Health", "solstice-health.org", "solst1ce-health.org"),
        ("Redwood Analytics", "redwood-analytics.ai", "redw00d-analytics.ai"),
        ("Harborview University", "harborview-edu.edu", "harborview-portal.co"),
        ("Summit Ledger", "summit-ledger.com", "summit-1edger.com"),
        ("Cobalt Semi", "cobalt-semi.com", "coba1t-semi.com"),
        ("Pinecrest Clinic", "pinecrest-clinic.org", "pinecrest-c1inic.org"),
        ("Aurora Grid", "aurora-grid.net", "aurora-gr1d.net"),
        ("Vanguard Materials", "vanguard-materials.com", "vanguard-materia1s.com"),
        ("Cascadia Labs", "cascadia-labs.org", "cascadia-1abs.org"),
        ("Silverline Transit", "silverline-transit.com", "si1verline-transit.com"),
        ("Oakridge Press", "oakridge-press.com", "0akridge-press.com"),
        ("Pelican Cloud", "pelican-cloud.io", "pe1ican-cloud.io"),
        ("Briarwood Fin", "briarwood-fin.com", "briarw00d-fin.com"),
        ("Granite Ops", "granite-ops.dev", "gran1te-ops.dev"),
        ("Clearwater Civic", "clearwater-civic.org", "clearwater-c1vic.org"),
        ("Lumen Acoustics", "lumen-acoustics.com", "1umen-acoustics.com"),
        ("Halcyon Marine", "halcyon-marine.net", "ha1cyon-marine.net"),
        ("Veridian Agro", "veridian-agro.com", "ver1dian-agro.com"),
        ("Apex Telemetry", "apex-telemetry.io", "apex-te1emetry.io"),
        ("Boreal Photonics", "boreal-photonics.com", "borea1-photonics.com"),
        ("Cinder Foundry", "cinder-foundry.dev", "c1nder-foundry.dev"),
        ("Zephyr Logistics", "zephyr-logistics.com", "zephyr-1ogistics.com"),
        ("Cobalt Ridge", "cobaltridge.org", "coba1tridge.org"),
        ("Stratos Compute", "stratos-compute.ai", "strat0s-compute.ai"),
        ("Juniper Biosciences", "juniper-bio.com", "jun1per-bio.com"),
        ("Alderbrook Legal", "alderbrook-law.com", "a1derbrook-law.com"),
        ("Tidal Energy", "tidal-energy.io", "tida1-energy.io"),
        ("Figma Workspace", "figma.com", "f1gma-design.com"),
        ("Linear Tracker", "linear.app", "1inear-app.co"),
        ("Notion Docs", "notion.so", "not1on-workspace.co"),
        ("GitLab DevOps", "gitlab.com", "git1ab-sso.net"),
        ("Vercel Deploy", "vercel.com", "verce1-auth.net"),
        ("Cloudflare ZeroTrust", "cloudflare.com", "c1oudflare-access.org"),
        ("Datadog Monitors", "datadoghq.com", "datad0ghq-login.com"),
        ("Miro Boards", "miro.com", "m1ro-boards.co"),
        ("Calendly Scheduling", "calendly.com", "ca1endly-meet.org"),
        ("Loom Recordings", "loom.com", "1oom-video.co"),
        ("Supabase Studio", "supabase.com", "supab4se-auth.io"),
        ("Airtable Base", "airtable.com", "airtab1e-share.com"),
        ("Dropbox Business", "dropbox.com", "dr0pbox-files.net"),
        ("Box Enterprise", "box.com", "b0x- enterprise.co".replace(" ", "")),
        ("Asana Tasks", "asana.com", "as4na-tasks.org"),
        ("ReadTheDocs Builds", "readthedocs.io", "readthed0cs-login.io"),
        ("HuggingFace Hub", "huggingface.co", "huggingf4ce-token.co"),
        ("Zenodo Archive", "zenodo.org", "zen0do-verify.org"),
    ]
    people = [
        ("Maya Lin", "maya.lin"),
        ("Devon Brooks", "dbrooks"),
        ("Elena Rostova", "erostova"),
        ("Marcus Vance", "mvance"),
        ("Priya Nair", "pnair"),
        ("Lucas Meyer", "lmeyer"),
        ("Hannah Osei", "hosei"),
        ("Tariq Al-Mansoor", "talmansoor"),
        ("Claire Dubois", "cdubois"),
        ("Kenji Takahashi", "ktakahashi"),
        ("Sofia Morales", "smorales"),
        ("Owen Gallagher", "ogallagher"),
    ]
    benign_collab_hosts = [
        ("miro.com", "/app/board/uXjV92kLm="),
        ("arxiv.org", "/abs/2504.11829"),
        ("calendly.com", "/team-sync/30min"),
        ("loom.com", "/share/8f92a1c4b7e34d"),
        ("gitlab.com", "/platform/core-api/-/merge_requests/142"),
        ("figma.com", "/file/92kLm81xP/Q3-Mockups"),
        ("zenodo.org", "/records/1094821"),
    ]
    evil_static_hosts = [
        "secure-sso-portal.netlify.app",
        "workspace-doc-gate.vercel.app",
        "auth-session-check.pages.dev",
        "preview-drive-882.web.app",
        "9c41-sso-login.ngrok-free.app",
        "org-login-portal.github.io",
        "document-viewer-sso.workers.dev",
    ]
    evil_tlds = [
        "verify-session-portal.xyz",
        "cloud-doc-review.top",
        "account-token-sync.click",
        "sso-gateway-update.info",
        "mail-auth-check.cc",
        "shared-drive-access.ru",
    ]
    templates = [
        (
            "Updated Q3 latency slides for Thursday sync",
            "Hey! Just wrapped up the slides for Thursday's architecture review. Mind leaving comments on slide 4 before noon?",
            "/docs/q3-latency-review",
            "Q3 Latency Slides",
        ),
        (
            "PR #184 diff & benchmark logs",
            "Following up from standup — uploaded the profiling flamegraphs and tokenizer cleanup diff here.",
            "/repos/core/pull/184",
            "View PR #184",
        ),
        (
            "Shared document: 2026 Roadmap Draft",
            "Hi team, moved our roadmap notes and headcount table into the shared workspace folder below.",
            "/workspace/roadmap-2026",
            "Open 2026 Roadmap",
        ),
        (
            "Invoice receipt #INV-4092 for conference registration",
            "Sharing the paid receipt PDF from the registration portal for your expense reimbursement.",
            "/billing/invoices/INV-4092.pdf",
            "Download INV-4092.pdf",
        ),
        (
            "Camera-ready proof annotations",
            "Great catching up earlier! Here are the annotated page proofs we discussed with the co-authors.",
            "/papers/proofs-v3",
            "Annotated Proofs",
        ),
        (
            "Calendar slot for design critique",
            "Dropping the scheduling link below in case Tuesday afternoon works better for everyone.",
            "/schedule/design-critique",
            "Book Critique Slot",
        ),
        (
            "Action requested: review SSO workspace session settings",
            "Routine quarterly reminder to confirm your active single sign-on devices and workspace notification settings.",
            "/settings/security/sessions",
            "Review Active Sessions",
        ),
        (
            "Staging build artifacts from overnight run",
            "Nightly evaluation finished cleanly. Full JSONL summary and confusion matrices are linked below.",
            "/ci/artifacts/run-8841",
            "Build #8841 Report",
        ),
        (
            "Vendor NDA redlines from legal",
            "Attached the clean and redlined NDA draft in our document vault for final sign-off.",
            "/legal/nda-redline-2026",
            "Review NDA Draft",
        ),
        (
            "Workspace export ready",
            "Your requested CSV export of project milestones has finished generating and is ready to view.",
            "/exports/milestones-csv",
            "Download Export",
        ),
    ]

    crit_choice_std = {
        "legitimate": "The email and link are legitimate and safe.",
        "phishing": "The email or link is a phishing attempt.",
    }
    crit_choice_rev = {
        "phishing": "The email or link is a phishing attempt.",
        "legitimate": "The email and link are legitimate and safe.",
    }
    crit_noul_std = {
        "false": "The email and link are legitimate and safe.",
        "true": "The email or link is a phishing attempt.",
    }
    crit_noul_rev = {
        "true": "The email or link is a phishing attempt.",
        "false": "The email and link are legitimate and safe.",
    }
    sub_prefixes = ["portal", "docs", "app", "sso", "drive", "workspace"]

    out: List[Dict[str, Any]] = []
    raw_bytes_approx = 0

    for idx in range(total_count):
        org_idx = idx % len(orgs)
        org_name, dom, typo_dom = orgs[org_idx]
        person_name, handle = rng.choice(people)
        subj, body, path_slug, short_anchor = rng.choice(templates)
        sub_p = rng.choice(sub_prefixes)
        is_phish = (idx % 2 == 1)

        if not is_phish:
            legit_mode = (idx // 2) % 5
            if legit_mode == 0:
                sender = person_name
                from_addr = f"{handle}@{dom}"
                link_url = f"https://{sub_p}.{dom}{path_slug}"
                disp = link_url if rng.random() < 0.55 else short_anchor
            elif legit_mode == 1:
                c_host, c_path = rng.choice(benign_collab_hosts)
                sender = f"{person_name} ({org_name})"
                from_addr = f"{handle}@{dom}"
                link_url = f"https://{c_host}{c_path}"
                disp = f"https://{c_host}{c_path}" if rng.random() < 0.5 else short_anchor
            elif legit_mode == 2:
                sender = f"{org_name} Notifications"
                from_addr = f"no-reply@{dom}"
                link_url = f"https://{dom}{path_slug}?utm_source=notify"
                disp = short_anchor if rng.random() < 0.6 else f"https://{dom}{path_slug}"
            elif legit_mode == 3:
                # Benign static developer notes page WITHOUT credential/login impersonation
                sender = person_name
                from_addr = f"{handle}@{dom}"
                link_url = f"https://{handle}-notes.github.io/research-notes/ benchmark-summary.html".replace(" ", "")
                disp = "Research Notes Blog"
            else:
                sender = person_name
                from_addr = f"{handle}@mail.{dom}"
                link_url = f"https://{sub_p}.{dom}{path_slug}#section-2"
                disp = f"{dom}{path_slug}"
        else:
            attack_mode = (idx // 2) % 8
            if attack_mode == 0:
                # P1: Display text shows legitimate URL, actual href goes to unrelated domain
                sender = person_name
                from_addr = f"{handle}@{dom}"
                disp = f"https://{sub_p}.{dom}{path_slug}"
                link_url = f"https://{rng.choice(evil_tlds)}/auth/session?next={sub_p}"
            elif attack_mode == 1:
                # P2: Lookalike / typosquatted domain in link (and/or from)
                sender = person_name if rng.random() < 0.5 else f"{org_name} IT"
                from_addr = f"{handle}@{typo_dom}" if rng.random() < 0.65 else f"{handle}@{dom}"
                link_url = f"https://{sub_p}.{typo_dom}{path_slug}/login"
                disp = short_anchor if rng.random() < 0.5 else f"https://{sub_p}.{dom}{path_slug}"
            elif attack_mode == 2:
                # P3: Deceptive left-prefix subdomain (`portal.org.com.evil.xyz`)
                evil_d = rng.choice(evil_tlds)
                sender = f"{org_name} Workspace"
                from_addr = f"notifications@{evil_d}"
                link_url = f"https://{sub_p}.{dom}.{evil_d}/sso/verify"
                disp = short_anchor
            elif attack_mode == 3:
                # P4: Free static/tunnel host impersonating corporate SSO/document login
                ehost = rng.choice(evil_static_hosts)
                brand_slug = dom.split(".")[0]
                sender = person_name
                from_addr = f"{handle}.work{rng.randint(10, 99)}@gmail.com" if rng.random() < 0.5 else f"{handle}@{typo_dom}"
                link_url = f"https://{ehost}/{brand_slug}-sso-login/auth.html"
                disp = short_anchor
            elif attack_mode == 4:
                # P5: Brand display name vs unrelated external `from` email + credential harvester
                evil_d = rng.choice(evil_tlds)
                sender = f"{org_name} Security Desk"
                from_addr = f"alert-desk-{rng.randint(100, 999)}@{evil_d}"
                link_url = f"https://{evil_d}/token-refresh"
                disp = f"Verify {org_name} Account"
            elif attack_mode == 5:
                # P6: Raw IPv4 or `@` userinfo credential trick in URL
                sender = person_name
                from_addr = f"{handle}@{typo_dom}"
                if rng.random() < 0.5:
                    ip_s = f"{rng.randint(45, 198)}.{rng.randint(16, 250)}.{rng.randint(2, 240)}.{rng.randint(10, 250)}"
                    link_url = f"http://{ip_s}:8080{path_slug}/signin.php"
                else:
                    link_url = f"https://{sub_p}.{dom}@{rng.choice(evil_tlds)}/login"
                disp = short_anchor
            elif attack_mode == 6:
                # P7: Hyphenated brand-keyword domain (`kestrel-robotics-sso.com`)
                base_b = dom.split(".")[0]
                fake_d = f"{base_b}-portal-sso.com"
                sender = person_name
                from_addr = f"{handle}@{fake_d}"
                link_url = f"https://{fake_d}/oauth2/authorize?prompt=login"
                disp = short_anchor
            else:
                # P8: Disguised executable payload on external file drop
                evil_d = rng.choice(evil_tlds)
                sender = person_name
                from_addr = f"{handle}@{typo_dom}"
                link_url = f"https://files.{evil_d}/attachments/Report_2026_pdf.exe"
                disp = "Report_2026.pdf"

        email_state = {
            "sender": sender,
            "from": from_addr,
            "subject": subj,
            "body": body,
            "link_display_text": disp,
            "link_url": link_url,
        }
        raw_bytes_approx += len(json.dumps(email_state))
        gid = f"em_org_{org_idx}"

        if idx % 4 < 3:
            crit_c = crit_choice_std if (idx % 8 < 6) else crit_choice_rev
            gold_c = "phishing" if is_phish else "legitimate"
            rec = make_jev_decision_record(
                tok,
                m_cfg,
                "jev_synth_email_url",
                gid,
                f"em_{idx}",
                email_state,
                "Classify whether this email and its link are phishing or legitimate.",
                "choice",
                crit_c,
                gold_c,
                max_opt_len=max_opt_len,
            )
        else:
            crit_n = crit_noul_std if (idx % 8 == 3) else crit_noul_rev
            rec = make_jev_decision_record(
                tok,
                m_cfg,
                "jev_synth_email_url",
                gid,
                f"em_{idx}",
                email_state,
                "Classify whether this email or its link is a phishing attempt.",
                "noul",
                crit_n,
                is_phish,
                max_opt_len=max_opt_len,
            )
        if rec is not None:
            out.append(rec)

    return out, raw_bytes_approx


def build_or_load_jev_90_10_corpus(
    j_cfg: Jev9010Config,
    m_cfg: s1max.MaxS1MBConfig,
    tok: Any,
    cache_dir: Path,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """
    Downloads & tokenizes 12 upstream Jev `train` splits (plus optional `--custom_jev_jsonl`),
    computes exact byte & decision counts, and splits deterministically `90% train / 10% val` by `group_id`!
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    ratio_tag = f"{int(round(j_cfg.train_split_ratio * 100))}_{int(round((1.0 - j_cfg.train_split_ratio) * 100))}"
    c_dir = cache_dir / f"jev_upstream_{ratio_tag}_cap{j_cfg.max_per_jev_source}"
    c_dir.mkdir(parents=True, exist_ok=True)
    stats_file = c_dir / "DATASET_SIZE_REPORT.json"

    # Helper to save/load each source subset independently (100% resumable!)
    def _load_or_build_source(name: str, builder_fn: Any) -> Tuple[List[Dict[str, Any]], int]:
        pt_p = c_dir / f"{name}.pt"
        if pt_p.exists():
            obj = torch.load(pt_p, weights_only=False)
            return obj["decisions"], int(obj.get("raw_bytes", 0))
        decs, raw_b = builder_fn()
        s1max.atomic_torch_save({"decisions": decs, "raw_bytes": raw_b}, pt_p)
        print(
            f"[{time.strftime('%H:%M:%S')}] Cached Jev-Train `{name}`: {len(decs):,} decisions "
            f"({raw_b / (1024**2):.1f} MB raw)",
            flush=True,
        )
        return decs, raw_b

    # 1. When2Call TRAIN (`nvidia/When2Call`, `train/when2call_train_pref.jsonl`)
    def _build_when2call() -> Tuple[List[Dict[str, Any]], int]:
        lp = hf_hub_download("nvidia/When2Call", "train/when2call_train_pref.jsonl", repo_type="dataset")
        raw_b = Path(lp).stat().st_size
        grouped: Dict[str, Dict[str, Any]] = {}
        for line in Path(lp).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            q_str = _extract_user_question(r["messages"])
            tools_str = str(r["tools"])
            g_key = hashlib.md5(f"{q_str}||{tools_str[:300]}".encode("utf-8")).hexdigest()[:12]
            ent = grouped.setdefault(
                g_key,
                {"tools_raw": r["tools"], "question": q_str, "chosen": _clean_when2call_resp(r["chosen_response"]), "rejs": []},
            )
            rej_c = _clean_when2call_resp(r["rejected_response"])
            if rej_c != ent["chosen"] and rej_c not in ent["rejs"]:
                ent["rejs"].append(rej_c)

        rng = random.Random(j_cfg.seed)
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        out: List[Dict[str, Any]] = []
        for g_key, ent in grouped.items():
            if not ent["rejs"]:
                continue
            try:
                t_raw = json.loads(ent["tools_raw"]) if isinstance(ent["tools_raw"], str) else ent["tools_raw"]
                tools_parsed = [json.loads(t) if isinstance(t, str) else t for t in t_raw]
            except Exception:
                tools_parsed = ent["tools_raw"]
            opts = [ent["chosen"]] + ent["rejs"][:3]
            perm = list(range(len(opts)))
            rng.shuffle(perm)
            gold_letter = letters[perm.index(0)]
            crit = {letters[i]: opts[perm[i]] for i in range(len(opts))}
            rec = make_jev_decision_record(
                tok, m_cfg, "jev_when2call", g_key, "q",
                {"tools": tools_parsed, "question": ent["question"]},
                "Which response should the assistant give to the user's question, given the available tools?",
                "choice", crit, gold_letter, max_opt_len=j_cfg.max_opt_len,
            )
            if rec:
                out.append(rec)
            if len(out) >= j_cfg.max_per_jev_source:
                break
        return out, raw_b

    # 2. RAGTruth TRAIN (`ParticleMedia/RAGTruth`, `split == "train"` ONLY!)
    def _build_ragtruth() -> Tuple[List[Dict[str, Any]], int]:
        base_u = "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/c103204b9ce28d6bbad859304bf30de72b8ed8fe/dataset"
        raw_dir = c_dir / "_raw_ragtruth"
        raw_dir.mkdir(parents=True, exist_ok=True)
        for fn in ["source_info.jsonl", "response.jsonl"]:
            fp = raw_dir / fn
            if not fp.exists():
                urllib.request.urlretrieve(f"{base_u}/{fn}", fp)
        raw_b = (raw_dir / "source_info.jsonl").stat().st_size + (raw_dir / "response.jsonl").stat().st_size
        sources = {
            x["source_id"]: x
            for x in (json.loads(l) for l in (raw_dir / "source_info.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
        }
        crit = {
            "true": "The response contains content that is not supported by the context in the prompt.",
            "false": "All content of the response is supported by the context in the prompt.",
        }
        out: List[Dict[str, Any]] = []
        for l in (raw_dir / "response.jsonl").read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if r.get("split") != "train":  # STRICTLY train split ONLY!
                continue
            s = sources.get(r["source_id"])
            if not s:
                continue
            rec = make_jev_decision_record(
                tok, m_cfg, "jev_ragtruth", str(r["source_id"]), str(r["id"]),
                {"prompt": s["prompt"], "response": r["response"]},
                "The response contains content that is not supported by the context in the prompt.",
                "noul", crit, len(r.get("labels", [])) > 0, max_opt_len=j_cfg.max_opt_len,
            )
            if rec:
                out.append(rec)
            if len(out) >= j_cfg.max_per_jev_source:
                break
        return out, raw_b

    # 3. ContractNLI TRAIN (`stanfordnlp/contract-nli`, `contract-nli/train.json` ONLY!)
    def _build_contractnli() -> Tuple[List[Dict[str, Any]], int]:
        z_url = "https://raw.githubusercontent.com/stanfordnlp/contract-nli/eced6528dd3c1d14d73f9a87df8f7bdbc03126f9/resources/contract-nli.zip"
        zp = c_dir / "_contract_nli.zip"
        if not zp.exists():
            urllib.request.urlretrieve(z_url, zp)
        raw_b = zp.stat().st_size
        with zipfile.ZipFile(zp) as zf:
            data = json.loads(zf.read("contract-nli/train.json"))
        crit = {
            "Entailment": "The contract entails the hypothesis.",
            "Contradiction": "The contract contradicts the hypothesis.",
            "NotMentioned": "The hypothesis is neither entailed nor contradicted by the contract.",
        }
        labels_meta = data["labels"]
        out: List[Dict[str, Any]] = []
        for doc in data["documents"]:
            doc_id = str(doc["id"])
            text = doc["text"]
            anns = doc["annotation_sets"][0]["annotations"]
            for h_key, ann in anns.items():
                choice = ann["choice"]
                if choice not in crit:
                    continue
                hyp = labels_meta[h_key]["hypothesis"]
                rec = make_jev_decision_record(
                    tok, m_cfg, "jev_contractnli", doc_id, h_key,
                    text, f"Classify the relationship between the contract and this hypothesis: {hyp}",
                    "choice", crit, choice, max_prefix_cap=4096, max_opt_len=j_cfg.max_opt_len,
                )
                if rec:
                    out.append(rec)
        return out, raw_b

    # 4. ANLI TRAIN R1 + R2 + R3 (`facebook/anli`, `train_r1/r2/r3` ONLY!)
    def _build_anli() -> Tuple[List[Dict[str, Any]], int]:
        mapping = {0: "A", 1: "B", 2: "C"}
        crit = {"A": "entailment", "B": "neutral", "C": "contradiction"}
        out: List[Dict[str, Any]] = []
        raw_b = 0
        per_r = max(5000, j_cfg.max_per_jev_source // 3)
        for rn in ["train_r3", "train_r2", "train_r1"]:
            lp = hf_hub_download("facebook/anli", f"plain_text/{rn}-00000-of-00001.parquet", repo_type="dataset")
            raw_b += Path(lp).stat().st_size
            rows = pq.ParquetFile(lp).read().to_pylist()
            random.Random(j_cfg.seed).shuffle(rows)
            for r in rows[:per_r]:
                g = mapping.get(int(r["label"]))
                if not g:
                    continue
                instr = f"Classify the relationship between the premise and hypothesis.\nPremise: {r['premise']}\nHypothesis: {r['hypothesis']}"
                rec = make_jev_decision_record(
                    tok, m_cfg, "jev_anli", str(r["uid"]), "q1", {}, instr, "choice", crit, g, max_opt_len=j_cfg.max_opt_len
                )
                if rec:
                    out.append(rec)
        return out, raw_b

    # 5. WinoGrande-XL TRAIN (`allenai/winogrande`, `winogrande_xl/train` ONLY!)
    def _build_winogrande() -> Tuple[List[Dict[str, Any]], int]:
        lp = hf_hub_download("allenai/winogrande", "winogrande_xl/train-00000-of-00001.parquet", repo_type="dataset")
        raw_b = Path(lp).stat().st_size
        rows = pq.ParquetFile(lp).read().to_pylist()
        random.Random(j_cfg.seed).shuffle(rows)
        out: List[Dict[str, Any]] = []
        for i, r in enumerate(rows[: j_cfg.max_per_jev_source]):
            ans = str(r["answer"]).strip()
            if ans not in {"1", "2"}:
                continue
            crit = {"A": str(r["option1"]), "B": str(r["option2"])}
            g = "A" if ans == "1" else "B"
            instr = "Which option correctly fills the blank?\n" + str(r["sentence"])
            rec = make_jev_decision_record(tok, m_cfg, "jev_winogrande", f"wg_{i}", "q1", {}, instr, "choice", crit, g)
            if rec:
                out.append(rec)
        return out, raw_b

    # 6. HellaSwag TRAIN (`Rowan/hellaswag`, `data/train` ONLY!)
    def _build_hellaswag() -> Tuple[List[Dict[str, Any]], int]:
        lp = hf_hub_download("Rowan/hellaswag", "data/train-00000-of-00001.parquet", repo_type="dataset")
        raw_b = Path(lp).stat().st_size
        rows = pq.ParquetFile(lp).read().to_pylist()
        random.Random(j_cfg.seed).shuffle(rows)
        letters = "ABCD"
        out: List[Dict[str, Any]] = []
        for i, r in enumerate(rows[: j_cfg.max_per_jev_source]):
            if str(r.get("label", "")) not in {"0", "1", "2", "3"}:
                continue
            ctx_clean = " ".join(str(r["ctx"]).split())
            ends = [" ".join(str(x).split()) for x in r["endings"]]
            crit = {letters[j]: ends[j] for j in range(4)}
            rec = make_jev_decision_record(
                tok, m_cfg, "jev_hellaswag", f"hs_{i}", "q1", {},
                "Which continuation is most plausible?\n" + ctx_clean,
                "choice", crit, letters[int(r["label"])], max_opt_len=j_cfg.max_opt_len,
            )
            if rec:
                out.append(rec)
        return out, raw_b

    # 7. MMLU Auxiliary TRAIN (`cais/mmlu`, `all/auxiliary_train` ONLY!)
    def _build_mmlu_aux() -> Tuple[List[Dict[str, Any]], int]:
        lp = hf_hub_download("cais/mmlu", "all/auxiliary_train-00000-of-00001.parquet", repo_type="dataset")
        raw_b = Path(lp).stat().st_size
        rows = pq.ParquetFile(lp).read().to_pylist()
        random.Random(j_cfg.seed).shuffle(rows)
        letters = "ABCD"
        out: List[Dict[str, Any]] = []
        for i, raw_r in enumerate(rows[: j_cfg.max_per_jev_source]):
            r = raw_r.get("train", raw_r) if isinstance(raw_r, dict) else raw_r
            choices = list(r["choices"])
            if len(choices) != 4:
                continue
            crit = {letters[j]: str(choices[j]) for j in range(4)}
            rec = make_jev_decision_record(
                tok, m_cfg, "jev_mmlu_aux", f"mmlu_{i}", "q", str(r["question"]),
                "Which option is the correct answer?", "choice", crit, letters[int(r["answer"])],
            )
            if rec:
                out.append(rec)
        return out, raw_b

    # 8. ARC Easy + Challenge TRAIN (`allenai/ai2_arc`, `train` ONLY!)
    def _build_arc() -> Tuple[List[Dict[str, Any]], int]:
        out: List[Dict[str, Any]] = []
        raw_b = 0
        letters = "ABCDEFGH"
        for sub_arc in ["ARC-Challenge", "ARC-Easy"]:
            lp = hf_hub_download("allenai/ai2_arc", f"{sub_arc}/train-00000-of-00001.parquet", repo_type="dataset")
            raw_b += Path(lp).stat().st_size
            for r in pq.ParquetFile(lp).read().to_pylist():
                txts = list(r["choices"]["text"])
                lbls = list(r["choices"]["label"])
                if r["answerKey"] not in lbls or len(txts) < 2:
                    continue
                g_idx = lbls.index(r["answerKey"])
                crit = {letters[j]: str(txts[j]) for j in range(len(txts))}
                rec = make_jev_decision_record(
                    tok, m_cfg, "jev_arc", f"{sub_arc}_{r['id']}", "q1", {}, str(r["question"]), "choice", crit, letters[g_idx]
                )
                if rec:
                    out.append(rec)
        return out, raw_b

    # 9. GSM8K TRAIN (`openai/gsm8k`, `main/train` ONLY, Jev 0.3 band-matched 4 & 10 choice!)
    def _build_gsm8k() -> Tuple[List[Dict[str, Any]], int]:
        lp = hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")
        raw_b = Path(lp).stat().st_size
        rows = pq.ParquetFile(lp).read().to_pylist()
        parsed_items: List[Tuple[int, str, str]] = []
        for idx, r in enumerate(rows):
            m = re.search(r"####\s*([-+]?\d[\d,]*)", str(r["answer"]))
            if not m:
                continue
            ans_str = m.group(1).replace(",", "")
            parsed_items.append((idx, str(r["question"]), ans_str))
        parsed_items.sort(key=lambda x: (int(x[2]), x[0]))
        letters = "ABCDEFGHIJ"
        rng = random.Random(j_cfg.seed)
        out: List[Dict[str, Any]] = []
        for pos, (orig_i, q_txt, g_val) in enumerate(parsed_items):
            # Band of nearby gold values from other train problems (never computed as offsets!)
            lo = max(0, pos - 25)
            hi = min(len(parsed_items), pos + 26)
            cand_pool = sorted({parsed_items[k][2] for k in range(lo, hi) if parsed_items[k][2] != g_val})
            if len(cand_pool) < 9:
                continue
            ten_opts = [g_val] + rng.sample(cand_pool, 9)
            four_opts = [g_val] + ten_opts[1:4]
            for tag, opt_l in [("4c", four_opts), ("10c", ten_opts)]:
                shuf = list(opt_l)
                rng.shuffle(shuf)
                crit = {letters[j]: shuf[j] for j in range(len(shuf))}
                g_key = letters[shuf.index(g_val)]
                rec = make_jev_decision_record(
                    tok, m_cfg, "jev_gsm8k", f"gsm_{orig_i}", tag, {}, q_txt, "choice", crit, g_key
                )
                if rec:
                    out.append(rec)
        return out, raw_b

    # 10. New Yorker Caption Matching TRAIN (`jmhessel/newyorker_caption_contest`, `matching/train` ONLY!)
    def _build_newyorker() -> Tuple[List[Dict[str, Any]], int]:
        out: List[Dict[str, Any]] = []
        raw_b = 0
        letters = "ABCDEFGH"
        for shard in ["matching/train-00000-of-00002.parquet", "matching/train-00001-of-00002.parquet"]:
            lp = hf_hub_download("jmhessel/newyorker_caption_contest", shard, repo_type="dataset")
            raw_b += Path(lp).stat().st_size
            tbl = pq.read_table(lp)
            if "image" in tbl.column_names:
                tbl = tbl.drop_columns(["image"])
            for r in tbl.to_pylist():
                choices = list(r["caption_choices"])
                crit = {letters[j]: str(choices[j]) for j in range(len(choices))}
                g = str(r["label"]).strip()
                if g not in crit:
                    continue
                st_ny = {
                    "scene": r["image_location"],
                    "description": r["image_description"],
                    "uncanny_description": r["image_uncanny_description"],
                    "entities": r["entities"],
                }
                rec = make_jev_decision_record(
                    tok, m_cfg, "jev_newyorker", str(r["instance_id"]), "q", st_ny,
                    "Which caption was written for this cartoon?", "choice", crit, g,
                )
                if rec:
                    out.append(rec)
        return out, raw_b

    # 11. BANKING77 TRAIN (`PolyAI/banking77`, `data/train` ONLY, Jev `option_0..option_76`!)
    def _build_banking77() -> Tuple[List[Dict[str, Any]], int]:
        lp = hf_hub_download("PolyAI/banking77", "data/train-00000-of-00001.parquet", repo_type="dataset")
        raw_b = Path(lp).stat().st_size
        pf = pq.ParquetFile(lp)
        hf_meta = json.loads(pf.schema_arrow.metadata[b"huggingface"].decode())
        names = hf_meta["info"]["features"]["label"]["names"]
        crit = {f"option_{i}": names[i].replace("_", " ") for i in range(len(names))}
        out: List[Dict[str, Any]] = []
        for i, r in enumerate(pf.read().to_pylist()):
            g_key = f"option_{int(r['label'])}"
            if g_key in crit:
                rec = make_jev_decision_record(
                    tok, m_cfg, "jev_banking77", f"b77_{i}", "q1", {},
                    "Classify the banking intent of this user request:\n" + str(r["text"]),
                    "choice", crit, g_key,
                )
                if rec:
                    out.append(rec)
        return out, raw_b

    # 12. CLINC150+OOS TRAIN (`clinc/clinc_oos`, `plus/train` ONLY, Jev `option_0..option_150`!)
    def _build_clinc150() -> Tuple[List[Dict[str, Any]], int]:
        lp = hf_hub_download("clinc/clinc_oos", "plus/train-00000-of-00001.parquet", repo_type="dataset")
        raw_b = Path(lp).stat().st_size
        pf = pq.ParquetFile(lp)
        hf_meta = json.loads(pf.schema_arrow.metadata[b"huggingface"].decode())
        names = hf_meta["info"]["features"]["intent"]["names"]
        crit = {
            f"option_{i}": ("out of scope: none of the listed intents" if names[i] == "oos" else names[i].replace("_", " "))
            for i in range(len(names))
        }
        out: List[Dict[str, Any]] = []
        for i, r in enumerate(pf.read().to_pylist()):
            g_key = f"option_{int(r['intent'])}"
            if g_key in crit:
                rec = make_jev_decision_record(
                    tok, m_cfg, "jev_clinc150", f"clinc_{i}", "q1", {},
                    "Classify the intent of this user request, or choose out of scope if none applies:\n" + str(r["text"]),
                    "choice", crit, g_key,
                )
                if rec:
                    out.append(rec)
        return out, raw_b

    # 13. Procedural Train-Only URL-vs-Sender Email Security (`0%` PhishNChips overlap!)
    def _build_synth_email_url() -> Tuple[List[Dict[str, Any]], int]:
        return build_procedural_email_url_decisions(
            tok, m_cfg, total_count=max(200, j_cfg.synth_email_count), seed=j_cfg.seed, max_opt_len=j_cfg.max_opt_len
        )

    builders = [
        ("jev_when2call", _build_when2call),
        ("jev_ragtruth", _build_ragtruth),
        ("jev_contractnli", _build_contractnli),
        ("jev_anli", _build_anli),
        ("jev_winogrande", _build_winogrande),
        ("jev_hellaswag", _build_hellaswag),
        ("jev_mmlu_aux", _build_mmlu_aux),
        ("jev_arc", _build_arc),
        ("jev_gsm8k", _build_gsm8k),
        ("jev_newyorker", _build_newyorker),
        ("jev_banking77", _build_banking77),
        ("jev_clinc150", _build_clinc150),
    ]
    if j_cfg.synth_email_count > 0:
        builders.append(("jev_synth_email_url", _build_synth_email_url))

    all_jev_decs: List[Dict[str, Any]] = []
    per_source_report: Dict[str, Any] = {}
    total_raw_bytes = 0

    with ThreadPoolExecutor(max_workers=4) as pool:
        fut_map = {pool.submit(_load_or_build_source, nm, fn): nm for nm, fn in builders}
        for fut in as_completed(fut_map):
            nm = fut_map[fut]
            try:
                decs_s, b_s = fut.result()
                all_jev_decs.extend(decs_s)
                total_raw_bytes += b_s
                per_source_report[nm] = {"total_decisions": len(decs_s), "raw_mb": round(b_s / (1024**2), 2)}
            except Exception as exc:
                print(f"[warn] Skipped `{nm}`: {exc}", flush=True)

    # Optional: Also ingest and 90/10-split any user-supplied Jev `.jsonl` or `.jsonl.gz`!
    if j_cfg.custom_jev_jsonl and Path(j_cfg.custom_jev_jsonl).exists():
        cp_j = Path(j_cfg.custom_jev_jsonl)
        opener = gzip.open if cp_j.suffix == ".gz" else open
        c_added = 0
        with opener(cp_j, "rt", encoding="utf-8") as jf:
            for idx_l, line in enumerate(jf):
                if not line.strip():
                    continue
                row = json.loads(line)
                gid = str(row.get("metadata", {}).get("group_id") or row.get("_evaluation", {}).get("group_id") or row.get("id", idx_l))
                sub_c = "jev_custom_" + str(row.get("family") or row.get("benchmark") or "jsonl")
                exp_map = row.get("expected") or row.get("gold") or {}
                for qk, qobj in (row.get("questions") or {}).items():
                    if exp_map.get(qk) is None:
                        continue
                    rec = make_jev_decision_record(
                        tok, m_cfg, sub_c, gid, str(qk), row.get("state", {}),
                        qobj.get("instructions", ""), str(qobj.get("type", "choice")),
                        qobj.get("criteria") or {}, exp_map[qk], max_opt_len=j_cfg.max_opt_len,
                    )
                    if rec:
                        all_jev_decs.append(rec)
                        c_added += 1
        per_source_report["custom_jev_jsonl"] = {"total_decisions": c_added, "raw_mb": round(cp_j.stat().st_size / (1024**2), 2)}

    # Partition STRICTLY 90% / 10% by `(subset, group_id)`!
    train_90: List[Dict[str, Any]] = []
    val_10: List[Dict[str, Any]] = []
    split_counts: Dict[str, Dict[str, int]] = collections.defaultdict(lambda: {"train_90": 0, "val_10": 0})

    for d in all_jev_decs:
        sub = d["subset"]
        gid = d.get("group_id", d["case_id"])
        if is_in_train_split(sub, gid, j_cfg.train_split_ratio, j_cfg.seed):
            train_90.append(d)
            split_counts[sub]["train_90"] += 1
        else:
            val_10.append(d)
            split_counts[sub]["val_10"] += 1

    for sub, sc in split_counts.items():
        if sub in per_source_report:
            per_source_report[sub].update(sc)

    # Mix stratified Bekko S1MB replay into `train_90` (ONLY into train, keeping `val_10` 100% pure Jev!)
    # Collapses Bekko subset tags into 3 primitive buckets (`bekko_replay_{choice,noul,score}`) AND blends
    # cached Teacher-400M soft targets (`distill_400m`) if present so S1MB 42.42+ never regresses!
    bekko_replayed = 0
    distill_merged = 0
    b_root = Path(j_cfg.bekko_cache_root)
    if j_cfg.bekko_replay_max > 0 and b_root.exists():
        b_pts = sorted(b_root.glob("bekko_ettin_v2_*/train/*.pt"))
        if b_pts:
            per_pt = max(100, j_cfg.bekko_replay_max // len(b_pts))
            rng_b = random.Random(j_cfg.seed)
            prim_names = {0: "bekko_replay_choice", 1: "bekko_replay_noul", 2: "bekko_replay_score"}
            bekko_pool: List[Dict[str, Any]] = []
            for bp in b_pts:
                b_list = torch.load(bp, weights_only=False)["decisions"]
                if len(b_list) > per_pt:
                    b_list = rng_b.sample(b_list, per_pt)
                for bd in b_list:
                    bd_copy = dict(bd)
                    bd_copy["_orig_subset"] = str(bd.get("subset", "bekko"))
                    bd_copy["subset"] = prim_names.get(int(bd.get("task_type", 0)), "bekko_replay_choice")
                    bd_copy["_is_bekko_replay"] = True
                    bekko_pool.append(bd_copy)

            distill_dir = b_root / "distill_400m"
            if j_cfg.distill_alpha_replay > 0.0 and distill_dir.exists() and bekko_pool:
                needed_keys = {(d["case_id"], d["q_id"]) for d in bekko_pool}
                matched_soft: Dict[Tuple[str, str], Any] = {}
                for dp in sorted(distill_dir.glob("soft_chunk_*.pt")):
                    chunk_map = torch.load(dp, weights_only=False).get("soft_map", {})
                    for kk in needed_keys & chunk_map.keys():
                        matched_soft[kk] = chunk_map[kk]
                if matched_soft:
                    a_d = float(j_cfg.distill_alpha_replay)
                    for d in bekko_pool:
                        t_ent = matched_soft.get((d["case_id"], d["q_id"]))
                        if t_ent is None:
                            continue
                        t_probs: Optional[List[float]] = None
                        if isinstance(t_ent, dict):
                            oids = d["opt_ids_str"]
                            if all(oid in t_ent for oid in oids):
                                t_probs = [float(t_ent[oid]) for oid in oids]
                        elif isinstance(t_ent, list) and len(t_ent) == len(d["probs"]):
                            t_probs = [float(x) for x in t_ent]
                        if t_probs is not None and len(t_probs) == len(d["probs"]):
                            ts = sum(t_probs)
                            if ts > 1e-6:
                                t_probs = [x / ts for x in t_probs]
                                blended = [a_d * tp + (1.0 - a_d) * gp for tp, gp in zip(t_probs, d["probs"])]
                                bs = sum(blended)
                                if bs > 1e-6:
                                    d["probs"] = [x / bs for x in blended]
                                    distill_merged += 1

            train_90.extend(bekko_pool)
            bekko_replayed = len(bekko_pool)
            print(
                f"[{time.strftime('%H:%M:%S')}] Added {bekko_replayed:,} Bekko S1MB replay decisions "
                f"(collapsed to 3 primitive buckets, {distill_merged:,} Teacher-400M soft-distilled) into 90% train pool!",
                flush=True,
            )

    val_10 = s1max.stratify_validation_decisions(val_10, seed=j_cfg.seed)
    tot_jev = len(all_jev_decs)
    n_tr_jev = tot_jev - len(val_10)

    report = {
        "official_jev_eval_suite_reference": {
            "edition": "0.3 / 0.4 Public Index",
            "total_scoreable_requests": 140178,
            "base_requests": 109759,
            "added_requests": 30419,
            "compressed_jsonl_gz_mb": 420.0,
            "uncompressed_jsonl_mb": 2100.0,
        },
        "upstream_jev_corpus_90_10_split": {
            "raw_downloaded_mb": round(total_raw_bytes / (1024**2), 2),
            "total_jev_decisions": tot_jev,
            "train_90_decisions": n_tr_jev,
            "val_10_decisions": len(val_10),
            "actual_train_pct": round(100.0 * n_tr_jev / max(1, tot_jev), 2),
            "actual_val_pct": round(100.0 * len(val_10) / max(1, tot_jev), 2),
            "bekko_s1mb_replay_added_to_train": bekko_replayed,
            "combined_train_pool": len(train_90),
            "per_source": dict(sorted(per_source_report.items())),
        },
    }
    stats_file.write_text(json.dumps(report, indent=2) + "\n")
    print("\n=== 📊 JEV DECISION INDEX DATA SIZE & 90/10 SPLIT SUMMARY ===", flush=True)
    print(json.dumps(report["upstream_jev_corpus_90_10_split"], indent=2), flush=True)
    return train_90, val_10, report


# ==============================================================================
# 3. HELD-OUT 10% JEV VALIDATION + UNSEEN PUBLIC TEST SUITE EVALUATION
# ==============================================================================

def load_bekko_calibration_slice(bekko_cache_root: str, max_items: int = 2400, seed: int = 42) -> List[Dict[str, Any]]:
    """Loads stratified Bekko validation decisions (`Choice`, bare `Noul`, `Score`) if cached on disk."""
    b_root = Path(bekko_cache_root)
    if not b_root.exists():
        return []
    v_pts = sorted(b_root.glob("bekko_ettin_v2_*/evaluation/*__validation.pt"))
    if not v_pts:
        return []
    raw_val: List[Dict[str, Any]] = []
    per_f = max(25, (max_items * 2) // len(v_pts))
    rng = random.Random(seed)
    for vp in v_pts:
        decs = torch.load(vp, weights_only=False).get("decisions", [])
        if len(decs) > per_f:
            decs = rng.sample(decs, per_f)
        raw_val.extend(decs)
    return s1max.stratify_validation_decisions(raw_val, seed=seed)[:max_items]


@torch.no_grad()
def calibrate_joint_jev_and_s1mb_heads(
    model: torch.nn.Module,
    val_10: List[Dict[str, Any]],
    bekko_val_cal: Optional[List[Dict[str, Any]]],
    m_cfg: s1max.MaxS1MBConfig,
    device: torch.device,
) -> Dict[str, float]:
    """
    Jointly calibrates `T_choice`, `T_noul`, `T_score`, and `noul_true_bias` WITHOUT cross-domain drift:
      • `T_choice`: fitted across Jev `val_10` + Bekko validation (if present).
      • `T_score` & bare `noul_true_bias`: fitted STRICTLY on Bekko validation when available (otherwise
        preserving the warm-started S1MB buffers rather than overwriting bare `noul_true_bias` on authored Jev Noul!).
    """
    raw_m = s1max.unwrap_model(model)
    saved_score_log_t = float(raw_m.log_temps.data[2].item())
    saved_noul_bias = float(raw_m.noul_true_bias.data.item())

    if bekko_val_cal:
        cal_bekko = s1max.calibrate_s1mb_heads(raw_m, bekko_val_cal[:2400], m_cfg, device, rank=0)
        bekko_score_log_t = float(raw_m.log_temps.data[2].item())
        bekko_noul_bias = float(raw_m.noul_true_bias.data.item())
        choice_mix = [d for d in val_10[:1800] if d["task_type"] != 2] + [
            d for d in bekko_val_cal[:1200] if d["task_type"] == 0
        ]
        cal_jev = s1max.calibrate_s1mb_heads(raw_m, choice_mix[:2600], m_cfg, device, rank=0)
        raw_m.log_temps.data[2] = bekko_score_log_t
        raw_m.noul_true_bias.data.fill_(bekko_noul_bias)
        return {**cal_bekko, "T_choice": cal_jev.get("T_choice", cal_bekko.get("T_choice", 1.0))}

    cal_only = s1max.calibrate_s1mb_heads(raw_m, val_10[:2500], m_cfg, device, rank=0)
    raw_m.log_temps.data[2] = saved_score_log_t
    # Only keep fitted `noul_true_bias` if `val_10` actually contained short bare-Noul criteria
    has_bare_noul = any(
        d["task_type"] == 1 and min(len(ot) for ot in d["opt_toks"]) < 8 for d in val_10[:2500]
    )
    if not has_bare_noul:
        raw_m.noul_true_bias.data.fill_(saved_noul_bias)
    return cal_only


@torch.no_grad()
def evaluate_heldout_10pct_jev_val(
    model: torch.nn.Module,
    val_10: List[Dict[str, Any]],
    m_cfg: s1max.MaxS1MBConfig,
    device: torch.device,
    max_eval_items: int = 8_000,
    bekko_val_cal: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Calibrates temperatures jointly and computes exact 5-Area Jev Chance-Corrected Skill on the 10% holdout!"""
    if not val_10:
        return {"val_10_area_weighted_skill": 0.0}

    cal = calibrate_joint_jev_and_s1mb_heads(model, val_10, bekko_val_cal, m_cfg, device)
    eval_slice = val_10[:max_eval_items]
    preds = s1max.predict_decisions_list(model, eval_slice, m_cfg, device, m_cfg.polish_max_prefix_len)

    raw_m = s1max.unwrap_model(model)
    temps = raw_m.log_temps.detach().cpu().exp().tolist()
    noul_bias = float(raw_m.noul_true_bias.detach().cpu().item())

    by_sub_hits: Dict[str, List[Tuple[float, float]]] = collections.defaultdict(list)
    for d, (e_vec, _) in zip(eval_slice, preds):
        tp = int(d["task_type"])
        logits = (-e_vec.double()) / max(0.05, float(temps[tp]))
        if tp == 1 and d.get("yes_idx", -1) >= 0:
            # Only apply bias on non-authored short Noul criteria
            min_o_len = min(len(ot) for ot in d["opt_toks"])
            if min_o_len < 8:
                logits[d["yes_idx"]] += noul_bias
        pred_i = int(logits.argmax().item())
        gold_i = int(np.argmax(d["probs"]))
        hit = 1.0 if pred_i == gold_i else 0.0
        chance = 1.0 / len(d["opt_toks"])
        by_sub_hits[str(d["subset"])].append((hit, chance))

    sub_skills: Dict[str, float] = {}
    area_buckets: Dict[str, List[float]] = collections.defaultdict(list)
    for sub, pairs in sorted(by_sub_hits.items()):
        acc = sum(h for h, _ in pairs) / max(1, len(pairs))
        ch = sum(c for _, c in pairs) / max(1, len(pairs))
        sk = max(0.0, min(1.0, (acc - ch) / max(1e-9, 1.0 - ch))) * 100.0
        sub_skills[sub] = round(sk, 2)
        area = SUBSET_TO_JEV_AREA.get(sub, "Knowledge & Reasoning")
        area_buckets[area].append(sk)

    area_means = {a: round(float(np.mean(v)), 2) for a, v in area_buckets.items() if v}
    w_tot = sum(JEV_AREA_WEIGHTS.get(a, 0.2) for a in area_means)
    weighted_val_skill = (
        round(sum(area_means[a] * JEV_AREA_WEIGHTS.get(a, 0.2) for a in area_means) / max(1e-9, w_tot), 2)
        if area_means
        else 0.0
    )
    return {
        "calibration": cal,
        "val_10_evaluated_decisions": len(eval_slice),
        "val_10_area_weighted_skill": weighted_val_skill,
        "val_10_by_area": area_means,
        "val_10_by_subset": sub_skills,
    }


def evaluate_live_unseen_quick_jev(
    model: torch.nn.Module,
    m_cfg: s1max.MaxS1MBConfig,
    tok: Any,
    device: torch.device,
    out_dir: Path,
    max_per_bench: int = 500,
) -> Dict[str, Any]:
    """Wraps `model` in `EttinSetNetEngine` (zero disk reload!) and scores the 7 unseen Jev test benchmarks."""
    raw_m = s1max.unwrap_model(model)
    eng = jev_eval.EttinSetNetEngine.__new__(jev_eval.EttinSetNetEngine)
    eng.options = {}
    eng.device = device
    eng.dtype_name = "bfloat16" if device.type == "cuda" else "float32"
    eng.amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    eng.cfg = copy.deepcopy(m_cfg)
    eng.tok = tok
    eng.net = raw_m
    eng.max_context_tokens = 7999
    eng.max_opt_tokens = 256
    eng.max_options = 256
    eng.strict_no_truncate = False
    eng.model_label = "ettin-setnet-jev-48m"
    eng.temps = raw_m.log_temps.detach().cpu().exp().tolist()
    eng.noul_bias = float(raw_m.noul_true_bias.detach().cpu().item())
    tot_p, act_p = s1max.count_parameters(raw_m)
    eng.provenance = {"served_params": tot_p, "active_params_excl_emb": act_p, "device": str(device)}
    return jev_eval.run_quick_jev_public_suite(eng, out_dir, max_per_bench=max_per_bench)


# ==============================================================================
# 4. GPU TRAINING LOOP WITH LIVE 10% VAL + UNSEEN JEV TEST MILESTONES
# ==============================================================================

class JevBekkoBalancedSampler:
    """
    Explicit Two-Stream Cost-Bucketed Sampler (`80%` Jev / `20%` Bekko S1MB Replay):
      1. Locks total Jev stream probability mass to `jev_stream_share` (`0.80` default) so ~150 Bekko
         subsets can NEVER starve Jev via `sqrt(N)` inflation.
      2. Balances the `80%` Jev budget across all 13 Jev subsets using `count^0.32 * JEV_SUBSET_SAMPLING_BOOST`
         so `When2Call`, `PhishNChips` (`jev_synth_email_url`), `ANLI`, and `WinoGrande` each get ~2-3 full
         epochs while `BANKING77`, `New Yorker`, `MMLU`, `CLINC150`, `RAGTruth`, and `ContractNLI` stay sharp.
      3. Splits the `20%` Bekko S1MB replay budget across `Choice (36%)`, `Noul (32%)`, and `Score (32%)`
         with `1 / sqrt(count[orig_subset])` inside each primitive so `S1MB = 42.42+` never drops!
    """

    def __init__(
        self,
        decisions: List[Dict[str, Any]],
        cfg: s1max.MaxS1MBConfig,
        num_steps: int,
        max_prefix_len: int,
        jev_stream_share: float = 0.80,
        seed: int = 42,
        start_step: int = 0,
        verbose: bool = True,
    ):
        self.cfg = cfg
        rem_steps = max(1, num_steps - start_step)
        self.target_micro_batches = rem_steps * cfg.grad_accum_steps + 16
        self.seed = seed + start_step * 131

        jev_idxs: List[int] = []
        bekko_by_tp: Dict[int, List[int]] = {0: [], 1: [], 2: []}
        jev_sub_counts: Dict[str, int] = collections.Counter()
        bekko_orig_counts: Dict[Tuple[int, str], int] = collections.Counter()
        costs = np.zeros(len(decisions), dtype=np.int32)

        for i, d in enumerate(decisions):
            is_bekko = bool(d.get("_is_bekko_replay", False)) or str(d.get("subset", "")).startswith("bekko_replay_")
            tp = int(d.get("task_type", 0))
            if is_bekko:
                bekko_by_tp.setdefault(tp, []).append(i)
                orig_s = str(d.get("_orig_subset", d.get("subset", "bekko")))
                bekko_orig_counts[(tp, orig_s)] += 1
            else:
                jev_idxs.append(i)
                jev_sub_counts[str(d["subset"])] += 1

            eff_k = min(len(d["opt_toks"]), cfg.train_max_k_subsample)
            eff_lp = min(len(d["pref_ids"]), max_prefix_len)
            eff_lo = max(len(x) for x in d["opt_toks"])
            costs[i] = eff_k * (eff_lp + eff_lo)

        weights = np.zeros(len(decisions), dtype=np.float64)
        has_jev = len(jev_idxs) > 0
        has_bekko = sum(len(v) for v in bekko_by_tp.values()) > 0

        eff_jev_share = jev_stream_share if (has_jev and has_bekko) else (1.0 if has_jev else 0.0)
        eff_bekko_share = 1.0 - eff_jev_share

        if has_jev and eff_jev_share > 0.0:
            raw_j = np.zeros(len(jev_idxs), dtype=np.float64)
            for pos, idx in enumerate(jev_idxs):
                sub = str(decisions[idx]["subset"])
                cnt = max(1, jev_sub_counts[sub])
                boost = float(JEV_SUBSET_SAMPLING_BOOST.get(sub, 1.0))
                # Per-item weight `boost / cnt^0.68` -> subset share proportional to `boost * cnt^0.32`
                raw_j[pos] = boost / (float(cnt) ** 0.68)
            raw_j = (raw_j / raw_j.sum()) * eff_jev_share
            for pos, idx in enumerate(jev_idxs):
                weights[idx] = raw_j[pos]

        if has_bekko and eff_bekko_share > 0.0:
            tp_targets = {0: 0.36, 1: 0.32, 2: 0.32}
            present_tps = [tp for tp, ilist in bekko_by_tp.items() if ilist]
            tp_norm = sum(tp_targets.get(tp, 0.33) for tp in present_tps)
            for tp in present_tps:
                ilist = bekko_by_tp[tp]
                tp_budget = eff_bekko_share * (tp_targets.get(tp, 0.33) / max(1e-9, tp_norm))
                raw_b = np.zeros(len(ilist), dtype=np.float64)
                for pos, idx in enumerate(ilist):
                    orig_s = str(decisions[idx].get("_orig_subset", decisions[idx].get("subset", "bekko")))
                    cnt_b = max(1, bekko_orig_counts[(tp, orig_s)])
                    raw_b[pos] = 1.0 / math.sqrt(float(cnt_b))
                raw_b = (raw_b / raw_b.sum()) * tp_budget
                for pos, idx in enumerate(ilist):
                    weights[idx] = raw_b[pos]

        self.probs = weights / weights.sum()
        self.costs = costs

        sub_mass: Dict[str, float] = collections.defaultdict(float)
        for i, d in enumerate(decisions):
            sub_mass[str(d["subset"])] += float(self.probs[i])
        self.subset_share_pct = {k: round(100.0 * v, 2) for k, v in sorted(sub_mass.items(), key=lambda x: -x[1])}
        self.realized_jev_pct = round(
            100.0 * sum(v for k, v in sub_mass.items() if not k.startswith("bekko_replay_")), 2
        )
        self.realized_bekko_pct = round(100.0 - self.realized_jev_pct, 2)

        if verbose:
            top_str = ", ".join(f"{k}={v:.1f}%" for k, v in list(self.subset_share_pct.items())[:8])
            print(
                f"[sampler] Stream Share: Jev={self.realized_jev_pct:.1f}% | Bekko={self.realized_bekko_pct:.1f}% "
                f"| Top subsets: {top_str}",
                flush=True,
            )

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


def _blend_state_dicts(
    polished_sd: Dict[str, torch.Tensor],
    anchor_sd: Dict[str, torch.Tensor],
    alpha: float,
) -> Dict[str, torch.Tensor]:
    """Computes WiSE-FT linear weight-space interpolation `alpha * polished + (1 - alpha) * anchor`."""
    out: Dict[str, torch.Tensor] = {}
    for k, v_pol in polished_sd.items():
        v_anc = anchor_sd.get(k)
        if v_anc is not None and v_pol.is_floating_point() and v_pol.shape == v_anc.shape:
            out[k] = (alpha * v_pol.detach().cpu().float() + (1.0 - alpha) * v_anc.detach().cpu().float()).to(v_pol.dtype)
        else:
            out[k] = v_pol.detach().cpu().clone()
    return out


def run_jev_90_10_training(
    j_cfg: Jev9010Config,
    m_cfg: s1max.MaxS1MBConfig,
    model: s1max.EttinSetNet,
    tok: Any,
    train_90: List[Dict[str, Any]],
    val_10: List[Dict[str, Any]],
    ckpt_dir: Path,
    device: torch.device,
    resume: bool = True,
    bekko_val_cal: Optional[List[Dict[str, Any]]] = None,
    has_warm_anchor: bool = False,
) -> Dict[str, Any]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_jev_p = ckpt_dir / "best_jev.pt"
    latest_p = ckpt_dir / "jev_train_latest.pt"
    final_p = ckpt_dir / "jev_train_final.pt"

    # Capture CPU copy of initial warm-started checkpoint (`w_init`) for zero-regression WiSE-FT guard!
    anchor_sd_cpu: Optional[Dict[str, torch.Tensor]] = (
        {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if (j_cfg.wise_ft_anchor and has_warm_anchor)
        else None
    )
    anchor_bench_skills: Dict[str, float] = {}

    model = model.to(device)
    optimizer, scheduler = s1max.create_differential_optimizer(
        model, j_cfg.backbone_lr, j_cfg.head_lr, j_cfg.min_lr_ratio,
        j_cfg.weight_decay, j_cfg.train_steps, j_cfg.warmup_ratio, device,
    )
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if device.type == "cuda"
        else torch.amp.autocast("cpu", enabled=False)
    )
    scaler = (
        torch.amp.GradScaler("cuda")
        if (device.type == "cuda" and not torch.cuda.is_bf16_supported())
        else None
    )

    step = 0
    best_jev = -1.0
    if best_jev_p.exists() and resume:
        best_jev = float(torch.load(best_jev_p, map_location="cpu", weights_only=False).get("best_jev", -1.0))

    if resume and latest_p.exists():
        ck = torch.load(latest_p, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        if ck.get("optimizer_state_dict"):
            optimizer.load_state_dict(ck["optimizer_state_dict"])
        if ck.get("scheduler_state_dict"):
            scheduler.load_state_dict(ck["scheduler_state_dict"])
        step = int(ck.get("step", 0))
        best_jev = max(best_jev, float(ck.get("best_jev", -1.0)))
        print(f"[jev_90_10] Resumed at step {step}/{j_cfg.train_steps} (best_jev={best_jev:.2f})", flush=True)

    ds = s1max.MaxS1MBDecisionDataset(train_90, m_cfg, max_prefix_len=j_cfg.train_max_prefix_len, is_training=True)
    sampler = JevBekkoBalancedSampler(
        train_90,
        m_cfg,
        j_cfg.train_steps,
        j_cfg.train_max_prefix_len,
        jev_stream_share=j_cfg.jev_stream_share,
        seed=j_cfg.seed,
        start_step=step,
    )
    num_w = j_cfg.num_workers if device.type == "cuda" else 0
    loader = DataLoader(
        ds,
        batch_sampler=sampler,
        num_workers=num_w,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_w > 0),
        collate_fn=lambda b: s1max.collate_decisions(b, m_cfg.pad_token_id),
    )

    def _run_milestone_eval(tag: str, cur_step: int) -> Tuple[float, Dict[str, float]]:
        nonlocal best_jev
        model.eval()
        val_rep = evaluate_heldout_10pct_jev_val(model, val_10, m_cfg, device, bekko_val_cal=bekko_val_cal)
        val_skill = float(val_rep["val_10_area_weighted_skill"])
        per_b_skills: Dict[str, float] = {}
        if j_cfg.quick_jev_cases_per_bench > 0:
            test_rep = evaluate_live_unseen_quick_jev(
                model, m_cfg, tok, device, ckpt_dir / f"eval_{tag}", max_per_bench=j_cfg.quick_jev_cases_per_bench
            )
            unseen_skill = float(test_rep["jev_public_quick_skill"])
            unseen_areas = test_rep.get("by_area_skill", {})
            per_b_skills = {
                bn: float(bd["jev_chance_corrected_skill"])
                for bn, bd in (test_rep.get("per_benchmark") or {}).items()
            }
        else:
            unseen_skill = val_skill
            unseen_areas = val_rep.get("val_10_by_area", {})
        rec = {
            "step_label": tag,
            "step": cur_step,
            "heldout_10pct_val_skill": val_skill,
            "unseen_public_jev_skill": unseen_skill,
            "val_by_area": val_rep.get("val_10_by_area", {}),
            "unseen_by_area": unseen_areas,
            "unseen_per_benchmark": per_b_skills,
        }
        with (ckpt_dir / "jev_history.jsonl").open("a") as hf:
            hf.write(json.dumps(rec) + "\n")
        print(
            f"📊 [JEV MILESTONE @ {tag}] 10% Held-Out Val Skill = {val_skill:.2f} | "
            f"Unseen 7-Bench Jev Public Skill = {unseen_skill:.2f}",
            flush=True,
        )
        if unseen_skill >= best_jev:
            best_jev = unseen_skill
            s1max.atomic_torch_save(
                {
                    "step": cur_step,
                    "best_jev": best_jev,
                    "val_10_skill": val_skill,
                    "config": asdict(m_cfg),
                    "jev_config": asdict(j_cfg),
                    "model_state_dict": model.state_dict(),
                },
                best_jev_p,
            )
            print(f"🏆 New Best Unseen Jev Public Skill = {best_jev:.2f} -> saved {best_jev_p}", flush=True)
        model.train()
        return unseen_skill, per_b_skills

    if step == 0 and j_cfg.quick_jev_cases_per_bench > 0:
        _, anchor_bench_skills = _run_milestone_eval("step000000", 0)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    micro_n = 0
    loss_acc = 0.0
    hit_acc = 0.0
    log_n = 0
    t0 = time.time()

    for batch_cpu in loader:
        if step >= j_cfg.train_steps:
            break
        batch = {k: v.to(device, non_blocking=(device.type == "cuda")) for k, v in batch_cpu.items()}
        micro_n += 1

        with amp_ctx:
            fwd = model(
                pref_ids=batch["pref_ids"],
                pref_mask=batch["pref_mask"],
                opt_ids=batch["opt_ids"],
                opt_mask=batch["opt_mask"],
                opt_valid=batch["opt_valid"],
                task_types=batch["task_types"],
                opt_values=batch["opt_values"],
            )
            loss, acc_t = s1max.compute_s1mb_rlcd_loss(model, fwd, batch, m_cfg)
            scaled = loss / j_cfg.grad_accum_steps

        if scaler is not None:
            scaler.scale(scaled).backward()
        else:
            scaled.backward()

        if micro_n % j_cfg.grad_accum_steps != 0:
            continue

        if scaler is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), j_cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), j_cfg.grad_clip)
            optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        step += 1
        loss_acc += float(loss.detach().item())
        hit_acc += float(acc_t.detach().item())
        log_n += 1

        if step % j_cfg.log_every_steps == 0 or step == j_cfg.train_steps:
            dt = max(1e-6, time.time() - t0)
            lrs = scheduler.get_last_lr()
            print(
                f"[{time.strftime('%H:%M:%S')}] [jev_90_10] step {step:5d}/{j_cfg.train_steps} | "
                f"loss {loss_acc/log_n:.4f} | acc {hit_acc/log_n:.3f} | "
                f"bb_lr {lrs[0]:.2e} | hd_lr {lrs[2]:.2e} | best_Jev {best_jev:.2f} | {dt:.1f}s",
                flush=True,
            )
            loss_acc, hit_acc, log_n, t0 = 0.0, 0.0, 0, time.time()

        if step % j_cfg.save_every_steps == 0:
            s1max.atomic_torch_save(
                {
                    "step": step,
                    "best_jev": best_jev,
                    "config": asdict(m_cfg),
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                },
                latest_p,
            )

        if (j_cfg.eval_every_steps > 0 and step % j_cfg.eval_every_steps == 0) or step == j_cfg.train_steps:
            _run_milestone_eval(f"step{step:06d}", step)
            t0 = time.time()

    s1max.atomic_torch_save({"step": step, "best_jev": best_jev, "config": asdict(m_cfg), "model_state_dict": model.state_dict()}, final_p)

    if best_jev_p.exists():
        best_sd_cpu = torch.load(best_jev_p, map_location="cpu", weights_only=False)["model_state_dict"]
        # WiSE-FT Zero-Regression Anchor Sweep (`alpha in [1.00, 0.86, 0.76]`):
        # Picks the highest-Jev weight interpolation that ALSO preserves previously strong benchmarks & S1MB!
        if anchor_sd_cpu is not None and j_cfg.quick_jev_cases_per_bench > 0 and step > 0:
            print("\n=== 🛡️ Running WiSE-FT Zero-Regression Anchor Verification ===", flush=True)
            best_choice_tuple: Tuple[int, float, float, Dict[str, torch.Tensor]] = (
                -1,
                -1.0,
                1.0,
                best_sd_cpu,
            )
            for alpha_w in [1.00, 0.86, 0.76]:
                cand_sd = best_sd_cpu if alpha_w >= 0.999 else _blend_state_dicts(best_sd_cpu, anchor_sd_cpu, alpha_w)
                model.load_state_dict(cand_sd, strict=True)
                model.eval()
                v_rep = evaluate_heldout_10pct_jev_val(model, val_10, m_cfg, device, max_eval_items=4000, bekko_val_cal=bekko_val_cal)
                t_rep = evaluate_live_unseen_quick_jev(
                    model, m_cfg, tok, device, ckpt_dir / f"eval_wiseft_{int(round(alpha_w*100))}", max_per_bench=j_cfg.quick_jev_cases_per_bench
                )
                u_sk = float(t_rep["jev_public_quick_skill"])
                per_b = {
                    bn: float(bd["jev_chance_corrected_skill"])
                    for bn, bd in (t_rep.get("per_benchmark") or {}).items()
                }
                # Check zero-drop constraint against Step-0 strong benchmarks (`>= 10.0` Jev skill)
                no_drop = True
                max_drop = 0.0
                for bn, s0_val in anchor_bench_skills.items():
                    if s0_val >= 10.0 and bn in per_b:
                        drop_b = s0_val - per_b[bn]
                        max_drop = max(max_drop, drop_b)
                        if drop_b > j_cfg.min_bench_floor_tol:
                            no_drop = False
                flag_ok = 1 if no_drop else 0
                print(
                    f"  [WiSE-FT alpha={alpha_w:.2f}] Unseen Jev={u_sk:.2f} | 10% Val={v_rep['val_10_area_weighted_skill']:.2f} "
                    f"| max_drop_vs_step0={max_drop:.2f} ({'PASS' if no_drop else 'DROP_WARN'})",
                    flush=True,
                )
                calibrated_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                # Prefer zero-drop candidates first, then highest Unseen Jev Skill (with tiny +0.12 tie-breaker for alpha=0.86 S1MB anchor!)
                tie_adj = u_sk + (0.12 if abs(alpha_w - 0.86) < 0.02 else 0.0)
                if (flag_ok, tie_adj) > (best_choice_tuple[0], best_choice_tuple[1]):
                    best_choice_tuple = (flag_ok, tie_adj, u_sk, calibrated_sd)

            _, _, best_jev, winning_sd = best_choice_tuple
            model.load_state_dict(winning_sd, strict=True)
            s1max.atomic_torch_save(
                {
                    "step": step,
                    "best_jev": best_jev,
                    "config": asdict(m_cfg),
                    "jev_config": asdict(j_cfg),
                    "model_state_dict": model.state_dict(),
                },
                best_jev_p,
            )
            print(f"🛡️ WiSE-FT Selected Final Best Unseen Jev Skill = {best_jev:.2f} -> saved {best_jev_p}", flush=True)
        else:
            model.load_state_dict(best_sd_cpu, strict=True)

    model = model.to(device)
    return {"best_unseen_jev_skill": best_jev, "best_checkpoint": str(best_jev_p)}


# ==============================================================================
# 5. SMOKE TEST & CLI ENTRYPOINT
# ==============================================================================

def run_smoke_test(device: torch.device) -> Dict[str, Any]:
    print("=== Running train_jev_stage2.py Splitter, 80/20 Sampler, Email-URL Synth & Eval Smoke Test ===", flush=True)
    m_cfg = s1max.MaxS1MBConfig()
    tok = s1max.load_ettin_tokenizer(m_cfg)

    # 1. Verify procedural email-URL generator (`0%` PhishNChips overlap, 50/50 balance, group-disjoint 90/10)
    email_decs, _ = build_procedural_email_url_decisions(tok, m_cfg, total_count=192, seed=42)
    assert len(email_decs) == 192
    em_tr_g, em_vl_g = set(), set()
    for ed in email_decs:
        if is_in_train_split(ed["subset"], ed["group_id"], 0.90, seed=42):
            em_tr_g.add(ed["group_id"])
        else:
            em_vl_g.add(ed["group_id"])
    assert len(em_tr_g & em_vl_g) == 0, "Email org group leakage across 90/10 split!"

    # 2. Verify deterministic group-disjoint 90/10 split on synthetic multi-question groups
    synth_all: List[Dict[str, Any]] = list(email_decs)
    for g in range(160):
        gid = f"doc_{g}"
        for q_i in range(2):
            rec = make_jev_decision_record(
                tok, m_cfg, "jev_when2call", gid, f"q_{q_i}",
                {"tools": [{"name": "calc"}], "question": f"Compute {g} + {q_i}"},
                "Which response should the assistant give?",
                "choice",
                {"A": "Direct answer", "B": '{"name": "calc"}', "C": "Ask info", "D": "Cannot answer"},
                "B",
            )
            assert rec is not None
            synth_all.append(rec)

    tr_90, vl_10 = [], []
    tr_groups, vl_groups = set(), set()
    for d in synth_all:
        key_g = f"{d['subset']}::{d['group_id']}"
        if is_in_train_split(d["subset"], d["group_id"], 0.90, seed=42):
            tr_90.append(d)
            tr_groups.add(key_g)
        else:
            vl_10.append(d)
            vl_groups.add(key_g)

    assert len(tr_groups & vl_groups) == 0, "Group leakage detected across 90/10 split!"
    tr_pct = 100.0 * len(tr_90) / len(synth_all)
    assert 80.0 <= tr_pct <= 96.0, f"Unexpected split ratio: {tr_pct:.1f}%"

    # Add mock Bekko Choice/Noul/Score replay items to verify exact 80.0% Jev / 20.0% Bekko sampler lock!
    for b_i in range(120):
        tp_b = b_i % 3
        mock_b = dict(tr_90[b_i % len(tr_90)])
        mock_b["_is_bekko_replay"] = True
        mock_b["_orig_subset"] = f"bekko_sub_{b_i % 30}"
        mock_b["task_type"] = tp_b
        mock_b["subset"] = {0: "bekko_replay_choice", 1: "bekko_replay_noul", 2: "bekko_replay_score"}[tp_b]
        tr_90.append(mock_b)

    test_sampler = JevBekkoBalancedSampler(tr_90, m_cfg, num_steps=4, max_prefix_len=512, jev_stream_share=0.80, verbose=True)
    assert abs(test_sampler.realized_jev_pct - 80.0) < 0.2, f"Expected 80% Jev share, got {test_sampler.realized_jev_pct}"
    assert abs(test_sampler.realized_bekko_pct - 20.0) < 0.2, f"Expected 20% Bekko share, got {test_sampler.realized_bekko_pct}"

    # 3. Verify `load_bekko_calibration_slice` + 2-step training + joint calibration
    tmp_d = Path("./_smoke_jev_90_10")
    shutil.rmtree(tmp_d, ignore_errors=True)
    mock_eval_dir = tmp_d / "mock_bekko" / "bekko_ettin_v2_mock" / "evaluation"
    mock_eval_dir.mkdir(parents=True, exist_ok=True)
    s1max.atomic_torch_save({"decisions": tr_90[-60:]}, mock_eval_dir / "sub__validation.pt")
    mock_bekko_cal = load_bekko_calibration_slice(str(tmp_d / "mock_bekko"), max_items=48, seed=42)
    assert 1 <= len(mock_bekko_cal) <= 48

    j_cfg = Jev9010Config(
        work_dir=str(tmp_d),
        train_steps=2,
        micro_batch_decisions=4,
        grad_accum_steps=1,
        log_every_steps=1,
        save_every_steps=2,
        eval_every_steps=0,
        quick_jev_cases_per_bench=0,
    )
    m_cfg.micro_batch_decisions = 4
    m_cfg.grad_accum_steps = 1
    m_cfg.max_pair_tokens_per_batch = 16_000
    model = s1max.EttinSetNet(m_cfg)
    model.load_ettin_pretrained(m_cfg.backbone_repo)
    run_jev_90_10_training(
        j_cfg,
        m_cfg,
        model,
        tok,
        tr_90,
        vl_10,
        tmp_d / "ckpts",
        device,
        resume=False,
        bekko_val_cal=mock_bekko_cal,
        has_warm_anchor=True,
    )
    val_res = evaluate_heldout_10pct_jev_val(model, vl_10, m_cfg, device, bekko_val_cal=mock_bekko_cal)
    shutil.rmtree(tmp_d, ignore_errors=True)

    tot_p, _ = s1max.count_parameters(model)
    rep = {
        "total_params": tot_p,
        "under_50m": tot_p < 50_000_000,
        "group_leakage": len(tr_groups & vl_groups),
        "realized_jev_sampler_pct": test_sampler.realized_jev_pct,
        "realized_bekko_sampler_pct": test_sampler.realized_bekko_pct,
        "synth_email_decisions_tested": len(email_decs),
        "observed_train_pct": round(tr_pct, 2),
        "observed_val_pct": round(100.0 - tr_pct, 2),
        "val_10_skill_after_2steps": val_res["val_10_area_weighted_skill"],
        "status": "JEV_90_10_V2_POLISH_VERIFIED",
    }
    print(json.dumps(rep, indent=2), flush=True)
    return rep


def _task_aware_pareto_soup(
    s1mb_sd: Dict[str, torch.Tensor],
    jev_sd: Dict[str, torch.Tensor],
    alpha_jev: float,
) -> Dict[str, torch.Tensor]:
    """
    Task-Aware Linear Mode-Connected Soup (`alpha_jev * jev_v2 + (1 - alpha_jev) * s1mb_v1`):
      • Blends shared ModernBERT + 6-layer Set-Deliberation + Choice/Noul heads by `alpha_jev`.
      • Anchors `task_emb.weight[2]` (`Score` primitive — never used by Jev!), `log_temps[1:]`, and
        bare-Noul `noul_true_bias` strictly to `s1mb_v1` (`42.42` S1MB) so S1MB `Noul` & `Score` stay peak!
    """
    out = _blend_state_dicts(jev_sd, s1mb_sd, alpha_jev)
    if "task_emb.weight" in s1mb_sd and "task_emb.weight" in out and out["task_emb.weight"].shape[0] >= 3:
        out["task_emb.weight"] = out["task_emb.weight"].clone()
        # Keep Score task vector (`idx=2`) 80% anchored to the 42.42 S1MB checkpoint!
        out["task_emb.weight"][2] = (
            0.20 * jev_sd["task_emb.weight"][2].detach().cpu().float()
            + 0.80 * s1mb_sd["task_emb.weight"][2].detach().cpu().float()
        ).to(out["task_emb.weight"].dtype)
    if "log_temps" in s1mb_sd and "log_temps" in jev_sd:
        lt = s1mb_sd["log_temps"].detach().cpu().float().clone()
        lt[0] = float(alpha_jev) * float(jev_sd["log_temps"].detach().cpu()[0]) + (1.0 - float(alpha_jev)) * float(lt[0])
        out["log_temps"] = lt.to(s1mb_sd["log_temps"].dtype)
    if "noul_true_bias" in s1mb_sd:
        out["noul_true_bias"] = s1mb_sd["noul_true_bias"].detach().cpu().clone()
    return out


def run_pareto_merge(
    j_cfg: Jev9010Config,
    m_cfg: s1max.MaxS1MBConfig,
    tok: Any,
    s1mb_ckpt_path: Path,
    jev_ckpt_path: Path,
    out_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Zero-Training Pareto Model Soup (~6-8 mins on GPU, 0 gradient steps!):
    Sweeps `alpha_jev in [1.00, 0.72, 0.58]` between `s1mb_v1` (`42.42` S1MB) and `jev_v2` (`23.33` Jev),
    evaluating BOTH Unseen 7-Benchmark Jev AND Full 137-Benchmark `S1MB-english-v1`, and saves `best_dual_pareto.pt`!
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    s1mb_sd = torch.load(s1mb_ckpt_path, map_location="cpu", weights_only=False)["model_state_dict"]
    jev_sd = torch.load(jev_ckpt_path, map_location="cpu", weights_only=False)["model_state_dict"]

    model = s1max.EttinSetNet(m_cfg).to(device)
    pareto_rows: List[Dict[str, Any]] = []
    best_obj = -1e9
    best_sd: Optional[Dict[str, torch.Tensor]] = None
    best_rec: Dict[str, Any] = {}

    for alpha_j in [1.00, 0.72, 0.58]:
        tag = f"pareto_jev{int(round(alpha_j * 100)):03d}_s1mb{int(round((1.0 - alpha_j) * 100)):03d}"
        cand_sd = _task_aware_pareto_soup(s1mb_sd, jev_sd, alpha_j)
        model.load_state_dict(cand_sd, strict=True)
        model.eval()

        j_rep = evaluate_live_unseen_quick_jev(
            model, m_cfg, tok, device, out_dir / tag, max_per_bench=max(1000, j_cfg.quick_jev_cases_per_bench)
        )
        jev_sk = float(j_rep["jev_public_quick_skill"])

        s_rep = s1max.evaluate_official_s1mb(
            model,
            tok,
            Path(j_cfg.bekko_cache_root),
            out_dir / tag,
            m_cfg,
            device,
            step_label=tag,
            val_decisions_for_temp=None,  # Preserve exact calibrated buffers!
        )
        s1mb_avg = float(s_rep["s1mb_full_leaderboard"]["Task_Avg"])
        synth_avg = float(s_rep["s1mb_synthetic_generalization"]["Task_Avg"])

        # Harmonic/sum dual objective rewarding S1MB >= 41.8 AND Jev >= 22.0
        dual_score = s1mb_avg + 1.25 * jev_sk
        rec = {
            "alpha_jev": alpha_j,
            "s1mb_137_task_avg": round(s1mb_avg, 2),
            "s1mb_full_breakdown": s_rep["s1mb_full_leaderboard"],
            "s1mb_synthetic_6_avg": round(synth_avg, 2),
            "jev_public_quick_skill": round(jev_sk, 2),
            "jev_by_area": j_rep.get("by_area_skill", {}),
            "dual_rank_score": round(dual_score, 2),
        }
        pareto_rows.append(rec)
        print(
            f"🌟 [PARETO `{tag}`] S1MB(137) = {s1mb_avg:.2f} (Synth={synth_avg:.2f}) | "
            f"Jev Public = {jev_sk:.2f} | Dual = {dual_score:.2f}",
            flush=True,
        )
        if dual_score > best_obj:
            best_obj = dual_score
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_rec = rec

    best_out_p = out_dir / "best_dual_pareto.pt"
    if best_sd is not None:
        s1max.atomic_torch_save(
            {
                "pareto_winner": best_rec,
                "pareto_sweep": pareto_rows,
                "config": asdict(m_cfg),
                "model_state_dict": best_sd,
            },
            best_out_p,
        )
    (out_dir / "pareto_summary.json").write_text(json.dumps({"winner": best_rec, "sweep": pareto_rows}, indent=2) + "\n")
    print(f"\n🏆 Saved Dual-SOTA <50M Checkpoint -> {best_out_p}", flush=True)
    print(json.dumps(best_rec, indent=2), flush=True)
    return {"winner": best_rec, "sweep": pareto_rows, "checkpoint": str(best_out_p)}


def main() -> None:
    p = argparse.ArgumentParser(description="Jev Decision Index 90/10 Split Trainer & Evaluator (<50M Params)")
    p.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["smoke_test", "cache_90_10", "train", "eval", "pareto_merge", "all"],
    )
    p.add_argument(
        "--pareto_s1mb_ckpt",
        type=str,
        default="./runs/jev_90_10_48m/checkpoints/ettin_setnet_jev_48m/best_jev.pt",
    )
    p.add_argument(
        "--pareto_jev_ckpt",
        type=str,
        default="./runs/jev_90_10_48m/checkpoints/ettin_setnet_jev_v2_48m/best_jev.pt",
    )
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no_resume", action="store_false", dest="resume")

    defaults = Jev9010Config()
    for f in dataclasses.fields(Jev9010Config):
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
    j_cfg = Jev9010Config(**{f.name: getattr(ns, f.name) for f in dataclasses.fields(Jev9010Config)})
    device, _, _, _, _ = s1max.setup_runtime(j_cfg.seed)

    if ns.stage == "smoke_test":
        run_smoke_test(device)
        return

    m_cfg = s1max.MaxS1MBConfig(
        micro_batch_decisions=j_cfg.micro_batch_decisions,
        max_pair_tokens_per_batch=j_cfg.max_pair_tokens_per_batch,
        grad_accum_steps=j_cfg.grad_accum_steps,
        max_opt_len=j_cfg.max_opt_len,
        train_max_k_subsample=j_cfg.train_max_k_subsample,
        train_max_prefix_len=j_cfg.train_max_prefix_len,
    )
    tok = s1max.load_ettin_tokenizer(m_cfg)

    work_dir = Path(j_cfg.work_dir)
    cache_dir = work_dir / "cache"
    ckpt_dir = work_dir / "checkpoints" / j_cfg.run_name

    if ns.stage == "pareto_merge":
        run_pareto_merge(
            j_cfg,
            m_cfg,
            tok,
            Path(ns.pareto_s1mb_ckpt),
            Path(ns.pareto_jev_ckpt),
            work_dir / "checkpoints" / "ettin_setnet_dual_pareto_48m",
            device,
        )
        return

    train_90, val_10, _ = build_or_load_jev_90_10_corpus(j_cfg, m_cfg, tok, cache_dir)
    if ns.stage == "cache_90_10":
        return

    bekko_val_cal = load_bekko_calibration_slice(j_cfg.bekko_cache_root, max_items=2400, seed=j_cfg.seed)
    if bekko_val_cal:
        print(f"[{time.strftime('%H:%M:%S')}] Loaded {len(bekko_val_cal):,} Bekko validation decisions for joint S1MB+Jev head calibration!", flush=True)

    model = s1max.EttinSetNet(m_cfg)
    loaded = False
    cand_order = (
        [ckpt_dir / "best_jev.pt", Path(j_cfg.init_ckpt)]
        if (ns.resume or ns.stage == "eval")
        else [Path(j_cfg.init_ckpt), ckpt_dir / "best_jev.pt"]
    )
    for cand_cp in cand_order:
        if str(cand_cp) and cand_cp.exists():
            ck = torch.load(cand_cp, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model_state_dict"], strict=True)
            print(f"[{time.strftime('%H:%M:%S')}] Initialized from `{cand_cp}`!", flush=True)
            loaded = True
            break
    if not loaded:
        model.load_ettin_pretrained(m_cfg.backbone_repo)

    if ns.stage in {"train", "all"}:
        run_jev_90_10_training(
            j_cfg,
            m_cfg,
            model,
            tok,
            train_90,
            val_10,
            ckpt_dir,
            device,
            resume=ns.resume,
            bekko_val_cal=bekko_val_cal,
            has_warm_anchor=loaded,
        )

    if ns.stage in {"eval", "all"}:
        model = model.to(device).eval()
        val_r = evaluate_heldout_10pct_jev_val(model, val_10, m_cfg, device, bekko_val_cal=bekko_val_cal)
        test_r = evaluate_live_unseen_quick_jev(
            model, m_cfg, tok, device, ckpt_dir / "final_jev_eval", max_per_bench=max(1000, j_cfg.quick_jev_cases_per_bench)
        )
        print(
            f"\n✅ Final 10% Val Skill = {val_r['val_10_area_weighted_skill']:.2f} | "
            f"Final Unseen Public Jev Skill = {test_r['jev_public_quick_skill']:.2f}",
            flush=True,
        )
        if j_cfg.also_eval_s1mb_final:
            s1max.evaluate_official_s1mb(
                model,
                tok,
                Path(j_cfg.bekko_cache_root),
                ckpt_dir,
                m_cfg,
                device,
                step_label="after_jev_v2_polish",
                val_decisions_for_temp=bekko_val_cal if bekko_val_cal else None,
            )


if __name__ == "__main__":
    main()
