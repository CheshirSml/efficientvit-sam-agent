# Efficient Visual Agent Workflows with EfficientViT-SAM & Qwen3.5

> **Project Context:** Implementation of **Project 3 (Build efficient agent workflows with EfficientViT-SAM)** from the [MIT EfficientML.ai](https://efficientml.ai) curriculum.  
> **Goal:** Integrate `EfficientViT-SAM` as a high-speed visual segmentation tool inside a stateful **LangGraph** agent powered by a local **Qwen3.5** multimodal model, featuring intermediate image-embedding caching and visual self-verification within a strict **8 GB VRAM** budget.

---

## 🏗 Target Architecture

```text
[User Image + Multi-Step Task]
              │
              ▼
┌───────────────────────────┐      1. Detect & Plan (BBoxes/Points)      ┌──────────────────────────────┐
│  LangGraph Node 1:        │ ─────────────────────────────────────────► │  LangGraph Node 2:           │
│  vlm_planner_node         │                                            │  efficientvit_sam_tool       │
│  (Qwen3.5-2B / 4B-4bit)   │ ◄───────────────────────────────────────── │  (Cached Image Encoder +     │
└───────────────────────────┘      2. Masks + Area/Crop Overlay          │   Fast Mask Decoder)         │
              │                                                          └──────────────────────────────┘
              ▼
┌───────────────────────────┐
│  LangGraph Node 3:        │ ──► Visual Verification & Final Answer (Gradio + MLflow Telemetry)
│  visual_verifier_node     │
└───────────────────────────┘
```

### Core Engineering Objectives
1. **Autonomous Grounding -> Segmentation Pipeline:** `Qwen3.5` locates target objects via 2D bounding boxes/points and invokes `EfficientViT-SAM` to generate pixel-accurate instance masks.
2. **Intermediate Feature Reuse (Embedding Cache):** Compute the `EfficientViT-SAM` image encoder once per image hash (`~15 ms`) and reuse cached embeddings across multi-turn prompts and multi-object queries (`~2–3 ms` per mask decode).
3. **End-to-End Benchmarks in MLflow:** Compare end-to-end multi-step latency, throughput, mask quality, and peak VRAM across:
   - Standard `SAM` vs. `EfficientViT-SAM` (no feature reuse)
   - `EfficientViT-SAM` **with intermediate embedding caching** (our full LangGraph pipeline)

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
4. **MLflow & Repo Hygiene (Windows Socket Rule):**
   - Log all benchmark runs (`latency_ms`, `encoder_cache_hit_rate`, `peak_vram_gb`, `task_success_rate`) to `sqlite:///mlflow.db`.
   - On Windows, whenever starting or documenting the MLflow tracking server, **always** pass `--workers 1` (e.g., `mlflow ui --backend-store-uri sqlite:///mlflow.db --workers 1 --port 5001`) because Uvicorn multi-worker socket sharing triggers `OSError: [WinError 10022]` on Windows.
   - Exclude `models/`, `mlflow.db`, `mlruns/`, `eval_outputs/`, `.env`, and `.venv/` via `.gitignore`.
   
5. **Local Model Storage Rule (`./models`):**
   - **Never** download model checkpoints to the global user cache (`~/.cache/huggingface` or `~/.cache/torch`). All model weights must be stored locally inside `<project_root>/models/`.
   - **HuggingFace (`Qwen3.5`):** Set `os.environ["HF_HOME"] = str(Path(__file__).resolve().parent / "models" / "hf_cache")` **before** importing `transformers` / `huggingface_hub` (or pass `cache_dir=MODELS_DIR / "hf_cache"` explicitly in `from_pretrained(...)`).
   - **EfficientViT-SAM Checkpoints:** Download and load `.pt` weights explicitly from `MODELS_DIR / "efficientvit_sam"` (e.g., `models/efficientvit_sam/efficientvit_sam_l0.pt`).
   - **Git Hygiene:** Ensure `models/` is listed in `.gitignore` alongside `mlflow.db`, `mlruns/`, `.env`, and `.venv/`.
   
