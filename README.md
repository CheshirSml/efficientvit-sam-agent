# Efficient Visual Agent Workflows with EfficientViT-SAM & Qwen3.5

> **Project Context:** Implementation of **Project 3 (Build efficient agent workflows with EfficientViT-SAM)** from the [MIT EfficientML.ai](https://efficientml.ai) curriculum.  
> **Goal:** Integrate `EfficientViT-SAM` as a high-speed visual segmentation tool inside a stateful **LangGraph** agent powered by a local **hybrid VLM planner** — `WeVisOne-VL-2B` (NF4) for precise multi-instance detection plus `Qwen3.5-2B` (NF4) for action/label extraction and visual self-verification — with two-level caching (encoder embeddings + IoU-aware masks) inside a strict **8 GB VRAM** budget.

---

## 🏗 Target Architecture

```text
[User Image + Multi-Step Task]
              │
              ▼
┌───────────────────────────┐  1. Extract action+labels (Qwen NF4)   ┌──────────────────────────────┐
│  LangGraph Node 1:        │  2. Detect instances (WeVisOne NF4) ─► │  LangGraph Node 2:           │
│  vlm_planner_node         │                                        │  efficientvit_sam_tool       │
│  (Hybrid: WeVisOne-VL-2B  │ ◄── retry (max 1, with verifier ────── │  (Cached Image Encoder +     │
│   + Qwen3.5-2B, both NF4) │      feedback) ─────────────────────── │   Fast Mask Decoder)         │
└───────────────────────────┘                                        └──────────────────────────────┘
              ▼
┌───────────────────────────┐
│  LangGraph Node 3:        │ ──► Visual Verification & Final Answer (Gradio + MLflow Telemetry)
│  visual_verifier_node     │      conditional edge: retry | finish
└───────────────────────────┘
```

### Core Engineering Objectives
1. **Autonomous Grounding -> Segmentation Pipeline (hybrid):** `Qwen3.5-2B` (NF4) extracts the action and target categories from the instruction, then `WeVisOne-VL-2B` (NF4, Tencent, planner-only) performs precise multi-instance detection (`<ref>/<box>` tokens, [0..1000] normalized) and `EfficientViT-SAM` produces the pixel-accurate instance masks.
2. **Intermediate Feature Reuse (Two-Level Cache):**
   - **L1 — encoder embeddings:** compute the `EfficientViT-SAM` image encoder once per image hash (`sha256`) and reuse it across multi-turn prompts and multi-object queries.
   - **L2 — IoU-aware mask cache:** finished masks are keyed by `(image_hash, box)` and matched with **Box IoU >= 0.90** instead of exact tuple equality, so repeated queries with a few pixels of box drift still hit the `0.0 ms` cache.
3. **Agentic Self-Correction Loop (max 1 retry):** a conditional edge after the verifier routes back to the planner when any target has `sam_iou_score < 0.70` or the verifier flags `"verified": false`. The verifier returns a structured verdict (`verified` / `feedback` / user-facing `answer`), and its spatial feedback is injected into the retry grounding prompt. On retry the L2 mask cache is invalidated so masks are re-segmented from scratch instead of reusing rejected entries.
4. **End-to-End Benchmarks in MLflow:** compare end-to-end multi-step latency, throughput, mask quality, and peak VRAM across:
   - `EfficientViT-SAM` without feature reuse
   - `EfficientViT-SAM` **with two-level caching** (our full LangGraph pipeline)
   - planner variants: pure `Qwen3.5-2B` grounding (Run 3) vs the **hybrid WeVisOne planner** (Run 4)

---

## 📊 Verified Results (MLflow, `sqlite:///mlflow.db`, experiment `EfficientML_EfficientViT_SAM_Agent`)

### Stage 1 — SAM micro-benchmark (`baseline_sam_bench.py`, synthetic 1024×1024 scene, 10 box queries, L0)

| Run (12-26) | First step (cold) | Subsequent steps (avg) | Total 10 steps | Encoder hit rate | Box-IoU sanity | Peak VRAM |
|---|---|---|---|---|---|---|
| Baseline_1_SAM_No_Cache | 46.58 ms | 41.63 ms | 446.02 ms | 0% | 0.884 | 0.21 GB |
| Baseline_2_SAM_Cached_Embeddings | 44.49 ms | **13.57 ms (×3.1)** | **188.68 ms (×2.4)** | 90% | 0.884 | 0.27 GB |

### Stage 2 — End-to-End agent (`run_agent_eval.py`, 3-turn dialogue over an 800×600 5-shape scene)

| Run | Cache | SAM total (3 turns) | Encoder hit rate | Mask cache hits | Detected targets | Planner retries | Min SAM IoU score | Peak VRAM |
|---|---|---|---|---|---|---|---|---|
| Agent_Run_1_No_SAM_Cache (12-26) | off | 504.35 ms | 0% | 0 | 8 | — | — | 4.489 GB |
| Agent_Run_2_Cached_Embeddings_And_Masks (12-26) | on | **101.09 ms (×5.0)** | 87.5% | 0 | 8 | — | — | 4.49 GB |
| Agent_Run_3_NativeGrounding_And_IoUCache (12-27, run `24bbf305`) | on | 103.35 ms* | 93.8% | 0 | 8 | 3 | 0.302 | 4.514 GB |
| **Agent_Run_4_WeVisOne_Hybrid_Planner (12-27, run `f54bc4ad`)** | on | 304.53 ms* | 80.0% | **3 (turn 3 fully cache-served)** | 8 | **0** | **0.774** | **4.231 GB** |

\* Run 3/4 differ in planner design (see the planner benchmark below); Run 4's higher SAM total is a first-pass accounting artifact: turn 3 was served entirely from the Level-2 mask cache (0.04 ms executor), while turns 1–2 re-encoded after fresh model loads.

**Latency breakdown (Run 4):** planner ≈ 4.0 s/turn (labels ~1.5 s + WeVisOne detection ~2.5 s), verifier ≈ 8.6 s/turn, SAM ≈ 13–280 ms/step.

### 🧪 Planner benchmark (controlled probe, 27.12 — box IoU vs ground truth on the 800×600 scene)

| Planner | mean IoU | min IoU | avg latency/call | Peak VRAM (planner-only) | Notes |
|---|---|---|---|---|---|
| Qwen3.5-2B bfloat16 (was Run 1–3) | 0.605–0.723 | 0.21 | ~6.8 s | ~4.0 GB | deterministic tiling bias, cross-turn drift |
| Qwen3.5-4B NF4 | 0.920 | 0.882 | ~12.0 s | 3.37 GB | NF4 dequant is slow on RTX 3050 |
| **WeVisOne-VL-2B bfloat16** | 0.991 | 0.981 | **~1.5 s** | 4.68 GB | specialist grounding model (Tencent, 10.2026) |
| **WeVisOne-VL-2B NF4 (adopted)** | **0.989** | **0.980** | **~2.0 s** | **2.19 GB** | quantization-free quality, frees VRAM for the verifier |

WeVisOne is used **planner-only**: on free-form prompts it deterministically reverts to its trained grounding format (JSON verdict compliance 0/3 in probe), so the verifier stays on Qwen3.5-2B (NF4). Real-photo control (`coco_sample.png`, 640×480): 2 cats + 2 remotes detected in 2.2 s, multi-instance per category works.

### ⚠️ Known Limitations

- **Generalist 2B grounding ceiling (resolved by the hybrid):** the pure Qwen3.5-2B planner is deterministic but systematically biased (edge tiling, cross-turn box drift); probe evidence retained in Run 3 and the table above.
- WeVisOne-VL is planner-only here; its own pixel decoder could replace SAM entirely, but the project thesis (EfficientViT-SAM segmentation + two-level cache) intentionally stays.
- Verifier honesty depends on the VLM: a flawed overlay test case (mask covering ~89% of the object) is legitimately accepted — verdict quality should keep being audited on artifacts.

---

## 🖼️ Interactive Demo (`app.py`)

```powershell
.venv\Scripts\activate.ps1
python app.py            # http://127.0.0.1:7860
python app.py --smoke-test   # headless: launch + pipeline + VRAM assert (< 7.0 GB) + clean shutdown
```

- Loads the **hybrid planner** (`WeVisOne-VL-2B` NF4 detection + `Qwen/Qwen3.5-2B` NF4 extraction/verification) and `EfficientViT-SAM-L0` **once at startup** as module-level singletons; peak VRAM ≈ **4.2 GB** (< 7.0 GB budget).
- Pre-loaded multi-shape sample, custom image upload, preset multi-step instructions, and a `Enable Two-Level Embedding & Mask Cache` toggle.
- Side-by-side Original vs Segmented output, JSON grounding plan, live telemetry (Planner/SAM/Verifier ms, encoder cache hit rate, mask cache hits, retries, peak VRAM) and the verified final answer.
- Interactive demo runs are **not** logged to MLflow (telemetry is in-UI only, so benchmark history stays clean).

![Gradio demo](docs/screenshots/app_demo.png)

---

## 🚀 Setup (Windows 10 / PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\activate.ps1

# 1. Install PyTorch with CUDA support first
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132

# 2. Install project dependencies (including MIT EfficientViT)
pip install -r requirements.txt

# 3. Create local weights directory (ignored by git).
#    First run downloads ~9 GB: Qwen3.5-2B, tencent/WeVisOne-VL-2B (planner)
#    and efficientvit_sam_l0.pt — all stored locally under ./models
mkdir models -Force


# 4. Launch MLflow UI (use --workers 1 on Windows to avoid uvicorn WinError 10022 socket sharing crash)
mlflow ui --backend-store-uri sqlite:///mlflow.db --workers 1 --port 5001
```

---


## 🤖 AI Assistant Context & Constraints (For Hermes / Coding Agents)

When assisting with code generation, refactoring, or debugging in this repository, strictly adhere to the following constraints:

1. **Hardware & VRAM Ceiling (RTX 3050 — 8 GB VRAM, Windows 10 Pro):**
   - Keep peak VRAM strictly **under 7.0 GB** (leaving ~1.0–1.5 GB for Windows OS and CUDA allocator headroom).
   - Production (hybrid) co-location: `tencent/WeVisOne-VL-2B` (NF4, ~2.2 GB) + `Qwen/Qwen3.5-2B` (NF4, ~1.5 GB) + `EfficientViT-SAM-L0` (bfloat16, ~0.2 GB) — measured pipeline peak ≈ **4.2–4.5 GB**.
   - Historical single-planner configs: `Qwen/Qwen3.5-2B` bfloat16 (~4.4 GB) or `Qwen/Qwen3.5-4B` NF4 (~3.8 GB) alongside `EfficientViT-SAM-L0`/`L1` (~0.2 GB) — Run 1–3 evidence.
2. **Windows & HuggingFace `transformers >= 5.0` Rules:**
   - Pass `use_kernels=False` in `from_pretrained(...)` on Windows to avoid missing Linux-only `triton` dependencies in Hub kernels.
   - Inject a `sys.modules` stub for `efficientvit.models.nn.triton_rms_norm` before importing efficientvit on Windows to bypass unused Linux-only triton imports.
   - Always call `dotenv.load_dotenv()` at entrypoints to pick up `HF_TOKEN`.
   - Use `pathlib.Path` for all file paths.
   - 4-bit loads (bitsandbytes NF4) require `device_map={"": 0}` — plain `.to(device)` does not work on quantized models.
3. **Grounding Planner (hybrid) Rules:**
   - `src/vision/wevisone_runtime.py` vendors the minimal detection pipeline from Tencent/WeVisOne-VL (Apache-2.0). Do NOT add the `wevisone_vl` package as a dependency: it pins `transformers==5.12.1` and would downgrade the environment.
   - WeVisOne is planner-only (detection). It reverts to grounding-format output on any free-form prompt — never use it as the verifier.
   - Both VLMs run 4-bit NF4; the mask-decoder sidecar path of WeVisOne is intentionally unused (EfficientViT-SAM stays the segmentation tool).
4. **EfficientViT-SAM Caching Invariant:**
   - Always hash incoming PIL images (`sha256` of bytes/shape) in `SegmentedMemoryCache` so `predictor.set_image(image)` is skipped on cache hits, directly reusing precomputed image features for subsequent box/point prompts.
   - The Level-2 mask cache (`IoUAwareMaskCache` in `src/graph/vision_agent.py`) matches by Box IoU >= 0.90 and **must be invalidated when a self-correction retry re-runs the planner**, otherwise deterministic grounding reuses rejected masks and the retry becomes a no-op.
5. **MLflow & Repo Hygiene (Windows Socket Rule):**
   - Log all benchmark runs (`latency_ms`, `encoder_cache_hit_rate`, `peak_vram_gb`, `task_success_rate`) to `sqlite:///mlflow.db`.
   - On Windows, whenever starting or documenting the MLflow tracking server, **always** pass `--workers 1` (e.g., `mlflow ui --backend-store-uri sqlite:///mlflow.db --workers 1 --port 5001`) because Uvicorn multi-worker socket sharing triggers `OSError: [WinError 10022]` on Windows.
   - Exclude `models/`, `mlflow.db`, `mlruns/`, `eval_outputs/`, `.env`, and `.venv/` via `.gitignore`.
   - Do NOT log interactive Gradio demo clicks to MLflow — telemetry is computed in-process and rendered in the UI only.
   
6. **Local Model Storage Rule (`./models`):**
   - **Never** download model checkpoints to the global user cache (`~/.cache/huggingface` or `~/.cache/torch`). All model weights must be stored locally inside `<project_root>/models/`.
   - **HuggingFace (`Qwen3.5` + `tencent/WeVisOne-VL-2B`):** Set `os.environ["HF_HOME"] = str(Path(__file__).resolve().parent / "models" / "hf_cache")` **before** importing `transformers` / `huggingface_hub` (or pass `cache_dir=MODELS_DIR / "hf_cache"` explicitly in `from_pretrained(...)`). First run downloads **~9 GB** total: `Qwen3.5-2B` (~4.4 GB), `WeVisOne-VL-2B` (~4.4 GB, includes the mask-decoder sidecar which stays unused) and `efficientvit_sam_l0.pt` (~133 MB).
   - **EfficientViT-SAM Checkpoints:** Download and load `.pt` weights explicitly from `MODELS_DIR / "efficientvit_sam"` (e.g., `models/efficientvit_sam/efficientvit_sam_l0.pt`).
   - **Git Hygiene:** Ensure `models/` is listed in `.gitignore` alongside `mlflow.db`, `mlruns/`, `.env`, and `.venv/`.
