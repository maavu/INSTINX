# INSTINX (`EttinSetNet-48M`)

[![Live Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20Demo-INSTINX%20Space-brightgreen)](https://huggingface.co/spaces/msvishnu/INSTINX)
[![GitHub Repo](https://img.shields.io/badge/GitHub-maavu%2FINSTINX-black?logo=github)](https://github.com/maavu/INSTINX)
[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-msvishnu%2Fettin--setnet--48m-yellow)](https://huggingface.co/msvishnu/ettin-setnet-48m)
[![Zenodo Preprint](https://img.shields.io/badge/Zenodo%20DOI-10.5281%2Fzenodo.25130953-blue)](https://doi.org/10.5281/zenodo.25130953)
[![Eval Artifacts](https://img.shields.io/badge/%F0%9F%A4%97%20Eval%20Logs-decision--index--results-orange)](https://huggingface.co/datasets/msvishnu/decision-index-results/tree/main/runs/ettin-setnet-48m)
[![License](https://img.shields.io/badge/License-Apache--2.0-green)](LICENSE)

**System-One Instinct for AI: Hypothesis-First Shared-Prefix Encoding for Efficient Set-Level Decisions.**

> **Try it live in your browser (zero install, no API key):** [Hugging Face Space Demo (`msvishnu/INSTINX`)](https://huggingface.co/spaces/msvishnu/INSTINX) — runs `EttinSetNet-48M` 100% client-side via ONNX Runtime Web (WebAssembly).

`EttinSetNet-48M` (`28.7M` active parameters) is a System-One decision model that scores up to **`256` candidates** in a single non-autoregressive forward pass across **`7,999` tokens** (strict zero truncation), supporting **`choice`**, **`noul`** (yes/no verification), and **`score`** (rubric grading) primitives. On Decision Index 0.3, it outperforms `68M–421M` baselines while running **`4.6×–7.6×` faster** than an unshared bidirectional cross-encoder on matched CUDA hardware.

<p align="center">
  <img src="assets/fig2_architecture.png" width="92%" alt="EttinSetNet-48M Architecture"/>
</p>

---

## Results

### Official Decision Index 0.3 (37 benchmarks, 140,178 requests)

| Model | Params | Public Index | Raw Index | 7-Bench Slice |
|---|---:|---:|---:|---:|
| LFM2.5-350M-RLCD | 354.5M | 1.43 | -- | -- |
| Laya | 421.3M | 6.19 | -- | 8.70 |
| Bekko v0 17M | 17.0M | 7.44 | -- | 8.34 |
| Lavoir | 395.9M | 8.85 | -- | -- |
| JevK5 Lite | 300.0M | 10.28 | -- | -- |
| Bekko v0 68M | 68.0M | 13.01 | 33.88 | 13.17 |
| **EttinSetNet-48M (ours)** | **48.0M** | **13.37** | **34.92** | **23.33** |
| Von 1.3 | 400.0M | 13.86 | 34.91 | 20.54 |

- **Coverage:** `140,170 / 140,178` supported (`99.994%`), `8` unsupported (`>7,999` tokens, zero truncation), `0` errors.
- **Official T4 Telemetry (`140,170` requests):** `p50 = 12.76 ms`, `p90 = 196.4 ms`, `p99 = 681.23 ms`.
- **S1MB-english-v1 (137 tasks + 6 synthetic OOD):** `39.32` Full (137 tasks), `23.36` Synthetic OOD.
- **Per-Area Highlights:** Retrieval & Classification `29.31` (CLINC150 `81.6`, BANKING77 `70.6`), Tools & Automation `19.72` (When2Call `46.2`, ToolRet `24.8`, API-Bank `21.6`), Language Understanding `10.41` (ContractNLI `48.3`, RAGTruth `25.4`), Arts & Human Taste `7.63` (New Yorker `30.9`).

### Matched-Hardware CUDA Latency & Speedup (NVIDIA L4, 22 GB VRAM, `bf16`)

| Regime | Unshared Cross-Encoder | EttinSetNet Backbone (32M) | Full EttinSetNet-48M | Speedup |
|---|---:|---:|---:|---:|
| `Lp = 1024, K = 16` | 101.97 ms | 25.15 ms | 39.71 ms | **2.57×** |
| `Lp = 1024, K = 77` | 513.25 ms | 115.00 ms | 128.59 ms | **3.99×** |
| `Lp = 1024, K = 256` | 1,739.14 ms | 363.41 ms | 378.32 ms | **4.60×** |
| `Lp = 2048, K = 32` | 539.32 ms | 105.81 ms | 119.19 ms | **4.52×** |
| `Lp = 4096, K = 32` | 1,926.17 ms | 241.17 ms | 252.84 ms | **7.62×** |

- **Exact Set Equivariance (`bf16`):** **`0.00%`** candidate row-permutation flip rate across When2Call, New Yorker, MMLU-Pro, and BANKING77 (`max |Δp| ≤ 1.35e-4`), and `0.0%–2.5%` IIA distractor-removal flip rate.
- **Calibration (`N = 3,500`, 7-bench slice):** Pre-Temp `ECE = 0.1933` → Calibrated **`ECE = 0.1287`** (`95% CI [0.1186, 0.1469]`), `AURC = 0.3969`.

<p align="center">
  <img src="assets/fig4_spider_radar.png" width="48%" alt="Area Radar"/>
  <img src="assets/fig8_latency_memory_scaling.png" width="48%" alt="Latency Scaling"/>
</p>

---

## Quickstart

### Install

```bash
git clone https://github.com/maavu/INSTINX.git
cd INSTINX
pip install -r requirements.txt
pip install -e .
```

### Inference (`choice`, `noul`, `score`)

```python
from ettin_setnet import from_pretrained

engine = from_pretrained("msvishnu/ettin-setnet-48m")
engine.warmup()

resp, _ = engine(
    state="User: Can you check if flight BA-284 to London is delayed?",
    questions={
        "tool": {
            "type": "choice",
            "instructions": "Which tool should be called?",
            "criteria": {
                "book_hotel": "book_hotel(city, checkin, checkout)",
                "get_flight_status": "get_flight_status(flight_number, date)",
                "reply_direct": "Reply directly without calling a tool",
            },
        },
        "needs_live_data": {
            "type": "noul",
            "instructions": "Does this request require live external data?",
        },
    },
)
print(resp["answers"])
```

Run the included demo script:

```bash
python scripts/quick_demo.py
# Or zero-download architecture sanity check (~1s):
python scripts/quick_demo.py --offline_smoke
```

---

## Large-Scale Training & Scaling Roadmap (48M → 1.2B)

We open-source the full architecture and multi-GPU DDP trainer (`scripts/train_scale.py`) to collaborate with the community on scaling `EttinSetNet` to larger ModernBERT / Ettin backbones.

### Built-in Scaling Presets (`ettin_setnet/configs.py`)

| Preset | HF Backbone | Total Params | Hidden / Layers | Set-Delib | Target Hardware | Status |
|---|---|---:|---|---|---|---:|
| `48m` | `cross-encoder/ettin-reranker-32m-v1` | `48.0M` | `384 / 10L` | `6L` | `1× T4 / L4 (16–24 GB)` | **Released** |
| `100m` | `jhu-clsp/ettin-encoder-68m` | `~96M` | `512 / 16L` | `6L` | `1× L4 / A10G (24 GB)` | Open for collab |
| `210m` | `jhu-clsp/ettin-encoder-150m` | `~205M` | `768 / 22L` | `6L` | `1×–4× A100-40GB / L40S` | Open for collab |
| `520m` | `jhu-clsp/ettin-encoder-400m` | `~510M` | `1024 / 28L` | `6L` | `4×–8× A100-80GB / H100` | Open for collab |
| `1.2b` | `jhu-clsp/ettin-encoder-1b` | `~1.2B` | `1536 / 32L` | `8L` | `8× H100-80GB (DDP/FSDP)` | Open for collab |

### Launch a Multi-GPU Scaling Run

```bash
# 1. Fast 2-step local/CI sanity check (no downloads, ~2s)
python scripts/train_scale.py --smoke_test

# 2. Single-GPU 100M run
python scripts/train_scale.py \
  --preset 100m \
  --data_jsonl path/to/decisions.jsonl \
  --steps 20000 \
  --bf16 \
  --output_dir runs/ettin-setnet-100m

# 3. Multi-GPU 520M / 1.2B DDP run (8x A100/H100)
torchrun --nproc_per_node=8 scripts/train_scale.py \
  --preset 520m \
  --data_jsonl path/to/decisions.jsonl \
  --steps 30000 \
  --grad_accum 4 \
  --bf16 \
  --output_dir runs/ettin-setnet-520m
```

Checkpoints are exported automatically in Hugging Face `DecisionEngine` format (`model.safetensors`, `config.json`, `tokenizer.json`, `engine.py`, `model_runtime.py`).

### Reproduce Stage-1 S1MB, Stage-2 Jev, & Controlled Ablations

```bash
# Stage-1 S1MB training (137 tasks)
python scripts/train_s1mb.py --help

# Stage-2 80/20 Jev + S1MB alignment
python scripts/train_jev_stage2.py --help

# Decision Index 0.3 evaluation
python scripts/eval_jev.py --help

# Full diagnostics + 9-variant controlled ablation suite + paper figures/tables
python scripts/run_ablations_and_figures.py \
  --mode all \
  --ablation_steps 3000 \
  --output_dir paper_artifacts
```

---

## Call for Collaborators

We welcome PRs, compute partnerships, and benchmark contributions in:
1. **Scaling Runs:** Training and releasing `EttinSetNet-100M`, `210M`, `520M`, and `1.2B` checkpoints on S1MB + Decision Index mixtures.
2. **Fused Kernels & Deployment:** Triton / FlashAttention kernel for hypothesis-first pre-rotary key caching, plus ONNX / TensorRT / INT8 quantization.
3. **Multilingual & Long-Context (>8K):** Extending to multilingual ModernBERT/mmBERT backbones and `32K` shared prefixes.

Open an issue or discussion to coordinate compute and checkpoints!

---

## Citation

```bibtex
@misc{mohan2026ettinsetnet48m,
  title   = {EttinSetNet-48M: Hypothesis-First Shared-Prefix Encoding for Efficient Set-Level Decisions},
  author  = {Mohan M S, Vishnu},
  year    = {2026},
  doi     = {10.5281/zenodo.25130953},
  url     = {https://doi.org/10.5281/zenodo.25130953}
}
```
