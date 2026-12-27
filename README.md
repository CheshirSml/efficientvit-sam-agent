# Efficient Visual Agent Workflows with EfficientViT-SAM & Qwen3.5

> **Project Context:** Implementation of **Project 3 (Build efficient agent workflows with EfficientViT-SAM)** from the [MIT EfficientML.ai](https://efficientml.ai) curriculum.  
> **Goal:** Integrate `EfficientViT-SAM` as a high-speed visual segmentation tool inside a stateful **LangGraph** agent powered by a local **Qwen3.5** multimodal model, featuring intermediate image-embedding caching and visual self-verification within a strict **8 GB VRAM** budget.

---

## 🏗 Target Architecture

```text
[User Image + Multi-Step Task]
              │
              ▼
┌───────────────────────────┐      1. Detect & Plan (bbox_2d)          ┌──────────────────────────────┐
│  LangGraph Node 1:        │ ───────────────────────────────────────► │  LangGraph Node 2:           │
│  vlm_planner_node         │                                          │  efficientvit_sam_tool       │
│  (Qwen3.5-2B / 4B-4bit)   │ ◄──── retry (max 1, with verifier ────── │  (Cached Image Encoder +     │
└───────────────────────────┘        feedback) ───────────────────────  │   Fast Mask Decoder)         │
              │                                                          └──────────────────────────────┘
              ▼
┌───────────────────────────┐
│  LangGraph Node 3:        │ ──► Visual Verification & Final Answer (Gradio + MLflow Telemetry)
│  visual_verifier_node     │      conditional edge: retry | finish
└───────────────────────────┘
```

### Core Engineering Objectives
1. **Autonomous Grounding -> Segmentation Pipeline:** `Qwen3.5` locates target objects via native 2D bounding boxes (`bbox_2d`, [0..1000] normalized) and invokes `EfficientViT-SAM` to generate pixel-accurate instance masks.
2. **Intermediate Feature Reuse (Two-Level Cache):**
   - **L1 — encoder embeddings:** compute the `EfficientViT-SAM` image encoder once per image hash (`sha256`) and reuse it across multi-turn prompts and multi-object queries.
   - **L2 — IoU-aware mask cache:** finished masks are keyed by `(image_hash, box)` and matched with **Box IoU >= 0.90** instead of exact tuple equality, so repeated queries with a few pixels of box drift still hit the `0.0 ms` cache.
3. **Agentic Self-Correction Loop (max 1 retry):** a conditional edge after the verifier routes back to the planner when any target has `sam_iou_score < 0.70` or the verifier flags `"verified": false`. The verifier returns a structured verdict (`verified` / `feedback` / user-facing `answer`), and its spatial feedback is injected into the retry grounding prompt. On retry the L2 mask cache is invalidated so masks are re-segmented from scratch instead of reusing rejected entries.
4. **End-to-End Benchmarks in MLflow:** compare end-to-end multi-step latency, throughput, mask quality, and peak VRAM across:
   - `EfficientViT-SAM` without feature reuse
   - `EfficientViT-SAM` **with two-level caching** (our full LangGraph pipeline)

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

\* Run 3 re-segments targets during self-correction retries (2 planner passes per turn), so total SAM time includes both passes; per-pass latency stays in the same range as Run 2.

**Latency breakdown (Run 3):** planner ≈ 6.8 s/turn, verifier ≈ 8.0 s/turn (512-token budget), SAM ≈ 12–39 ms/turn.

### ⚠️ Known Limitations (verified via controlled probe, 4 prompt variants × deterministic decoding)

- `Qwen3.5-2B` grounding on this scene is **deterministic but systematically biased**: box IoU vs ground truth reaches only ~0.60–0.86, with an edge-tiling bias (the green circle's box chains to the neighboring red rectangle's right edge), and cross-turn box drift keeps IoU below the 0.90 L2-cache threshold for re-queried objects.
- Consequence: SAM predicted IoU scores land in 0.30–0.70 instead of the >0.85 target on some shapes, even though the native `bbox_2d` prompt, cardinality rules and few-shot example cut the worst degenerate boxes.
- **Candidate next steps:** (a) switch the planner to `Qwen/Qwen3.5-4B` (4-bit NF4, ~3.8 GB VRAM — fits the budget and is already a documented configuration); (b) deterministic color-snap box refinement between planner and SAM (cheap classical CV step on synthetic/flat-color scenes); (c) larger few-shot sets or multi-sample consensus grounding.

---

## 🖼️ Interactive Demo (`app.py`)

```powershell
.venv\Scripts\activate.ps1
python app.py            # http://127.0.0.1:7860
python app.py --smoke-test   # headless: launch + pipeline + VRAM assert (< 7.0 GB) + clean shutdown
```

- Loads `Qwen/Qwen3.5-2B` (bfloat16) + `EfficientViT-SAM-L0` **once at startup** as module-level singletons; peak VRAM ≈ **4.5 GB** (< 7.0 GB budget).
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

# 3. Create local weights directory (ignored by git)
mkdir models -Force


# 4. Launch MLflow UI (use --workers 1 on Windows to avoid uvicorn WinError 10022 socket sharing crash)
mlflow ui --backend-store-uri sqlite:///mlflow.db --workers 1 --port 5001
```

---


🤖 AI Assistant Context & Constraints (For Hermes / Coding Agents)

When assisting with code generation, refactoring, or debugging in this repository, strictly adhere to the following constraints:

1. **Hardware & VRAM Ceiling (RTX 3050 — 8 GB VRAM, Windows 10 Pro):**
   - Keep peak VRAM strictly **under 7.0 GB** (leaving ~1.0–1.5 GB for Windows OS and CUDA allocator headroom).
   - Co-locate `Qwen/Qwen3.5-2B` (`bfloat16`, ~4.4 GB VRAM) or `Qwen/Qwen3.5-4B` (`4-bit NF4`, ~3.8 GB VRAM) alongside `EfficientViT-SAM-L0` / `L1` (~0.2 GB VRAM) on `cuda`. Total footprint stays comfortably around **~4.5–5.2 GB VRAM**.
2. **Windows & HuggingFace `transformers >= 5.0` Rules:**
   - Pass `use_kernels=False` in `from_pretrained(...)` on Windows to avoid missing Linux-only `triton` dependencies in Hub kernels.
   - Inject a `sys.modules` stub for `efficientvit.models.nn.triton_rms_norm` before importing efficientvit on Windows to bypass unused Linux-only triton imports.
   - Always call `dotenv.load_dotenv()` at entrypoints to pick up `HF_TOKEN`.
   - Use `pathlib.Path` for all file paths.
3. **EfficientViT-SAM Caching Invariant:**
   - Always hash incoming PIL images (`sha256` of bytes/shape) in `SegmentedMemoryCache` so `predictor.set_image(image)` is skipped on cache hits, directly reusing precomputed image features for subsequent box/point prompts.
   - The Level-2 mask cache (`IoUAwareMaskCache` in `src/graph/vision_agent.py`) matches by Box IoU >= 0.90 and **must be invalidated when a self-correction retry re-runs the planner**, otherwise deterministic grounding reuses rejected masks and the retry becomes a no-op.
4. **MLflow & Repo Hygiene (Windows Socket Rule):**
   - Log all benchmark runs (`latency_ms`, `encoder_cache_hit_rate`, `peak_vram_gb`, `task_success_rate`) to `sqlite:///mlflow.db`.
   - On Windows, whenever starting or documenting the MLflow tracking server, **always** pass `--workers 1` (e.g., `mlflow ui --backend-store-uri sqlite:///mlflow.db --workers 1 --port 5001`) because Uvicorn multi-worker socket sharing triggers `OSError: [WinError 10022]` on Windows.
   - Exclude `models/`, `mlflow.db`, `mlruns/`, `eval_outputs/`, `.env`, and `.venv/` via `.gitignore`.
   - Do NOT log interactive Gradio demo clicks to MLflow — telemetry is computed in-process and rendered in the UI only.
   
5. **Local Model Storage Rule (`./models`):**
   - **Never** download model checkpoints to the global user cache (`~/.cache/huggingface` or `~/.cache/torch`). All model weights must be stored locally inside `<project_root>/models/`.
   - **HuggingFace (`Qwen3.5`):** Set `os.environ["HF_HOME"] = str(Path(__file__).resolve().parent / "models" / "hf_cache")` **before** importing `transformers` / `huggingface_hub` (or pass `cache_dir=MODELS_DIR / "hf_cache"` explicitly in `from_pretrained(...)`).
   - **EfficientViT-SAM Checkpoints:** Download and load `.pt` weights explicitly from `MODELS_DIR / "efficientvit_sam"` (e.g., `models/efficientvit_sam/efficientvit_sam_l0.pt`).
   - **Git Hygiene:** Ensure `models/` is listed in `.gitignore` alongside `mlflow.db`, `mlruns/`, `.env`, and `.venv/`.
