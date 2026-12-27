import argparse
import gc
import os
import sys
import time
from pathlib import Path

# Настраиваем локальный кэш ./models ДО импорта transformers/huggingface
PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
os.environ["HF_HOME"] = str(MODELS_DIR / "hf_cache")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# Позволяет запускать `python app.py` из любого каталога
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import gradio as gr
from PIL import Image
from dotenv import load_dotenv

from src.vision.sam_engine import CachedEfficientViTSAM
from src.vision.vlm_backbone import Qwen35VisionPlanner
from src.vision.hybrid_planner import HybridVisionPlanner
from src.vision.wevisone_runtime import load_wevisone_planner
from src.graph.vision_agent import build_efficient_vision_agent, IoUAwareMaskCache
from run_agent_eval import create_multi_object_test_scene

load_dotenv()

VRAM_BUDGET_GB = 7.0

PRESET_INSTRUCTIONS = [
    "Find all red rectangles and the green circle, segment them, and highlight them.",
    "Find the blue rectangle and the yellow circle, and blur the background around them.",
    "Measure the exact area of all red rectangles and the green circle again.",
]

# Модульные синглтоны: модели грузятся РОВНО один раз за жизненный цикл приложения
_vlm: HybridVisionPlanner | None = None
_sam_engine: CachedEfficientViTSAM | None = None
_mask_cache: IoUAwareMaskCache | None = None
_agent_app = None


def load_models_once(
    vlm_model_name: str = "Qwen/Qwen3.5-2B",
    sam_model_name: str = "efficientvit-sam-l0",
):
    """
    Singleton-загрузка гибридного планировщика (WeVisOne-VL-2B NF4 детекция +
    Qwen3.5-2B NF4 extraction/verification) и EfficientViT-SAM-L0 один раз на весь
    жизненный цикл приложения; повторные вызовы бесплатны.
    """
    global _vlm, _sam_engine, _mask_cache, _agent_app
    if _agent_app is not None:
        return _vlm, _sam_engine, _mask_cache, _agent_app

    device = "cuda" if torch.cuda.is_available() else "cpu"
    qwen_vlm = Qwen35VisionPlanner(model_name=vlm_model_name, device=device, quantize_4bit=True)
    wv_model, wv_processor = load_wevisone_planner(device=device)
    _vlm = HybridVisionPlanner(qwen_vlm, wv_model, wv_processor)
    _sam_engine = CachedEfficientViTSAM(
        model_name=sam_model_name, device=device, enable_cache=True
    )
    _mask_cache = IoUAwareMaskCache()
    _agent_app = build_efficient_vision_agent(
        vlm=_vlm, sam_engine=_sam_engine, mask_cache=_mask_cache
    )
    return _vlm, _sam_engine, _mask_cache, _agent_app


def ensure_sample_assets() -> list[Path]:
    """Готовит assets/sample_scene.png (многофигурная сцена) для пресетов и Examples."""
    assets_dir = PROJECT_ROOT / "assets"
    assets_dir.mkdir(exist_ok=True)
    sample_path = assets_dir / "sample_scene.png"
    if not sample_path.exists():
        create_multi_object_test_scene().save(sample_path)
    return [sample_path]


def run_agent_pipeline(image, instruction, enable_cache):
    """
    Один шаг интерактивного демо: полный проход LangGraph-агента.
    Телеметрия считается в процессе и показывается в UI — интерактивные клики
    демо НЕ логируются в MLflow, чтобы не загрязнять историю бенчмарков.
    """
    if image is None:
        raise gr.Error("Upload an image first.")
    if not instruction or not instruction.strip():
        raise gr.Error("Enter an instruction.")

    vlm, sam_engine, mask_cache, agent_app = load_models_once()

    # Переключатель двухуровневого кэша: L1 (эмбеддинги энкодера) + L2 (маски по IoU)
    sam_engine.enable_cache = bool(enable_cache)
    if not enable_cache:
        sam_engine.reset_stats()
        mask_cache.clear()

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    state_in = {
        "image": image,
        "user_query": instruction,
        "plan": {},
        "planner_latency_ms": 0.0,
        "segmented_image": image,
        "segmentation_stats": [],
        "sam_total_latency_ms": 0.0,
        "sam_cache_hits": 0,
        "sam_cache_misses": 0,
        "mask_cache_hits": 0,
        "final_answer": "",
        "verifier_latency_ms": 0.0,
        "verifier_verdict": {},
        "verifier_feedback": "",
        "retry_count": 0,
        "plan_pass_count": 0,
    }

    t0 = time.perf_counter()
    out_state = agent_app.invoke(state_in)
    wall_ms = (time.perf_counter() - t0) * 1000.0

    emb_calls = out_state["sam_cache_hits"] + out_state["sam_cache_misses"]
    emb_hit_rate = out_state["sam_cache_hits"] / max(1, emb_calls)
    peak_vram_gb = (
        torch.cuda.max_memory_allocated() / (1024 ** 3)
        if torch.cuda.is_available()
        else 0.0
    )
    verdict = out_state.get("verifier_verdict", {})

    telemetry_md = (
        f"**Planner:** {out_state['planner_latency_ms']:.1f} ms  |  "
        f"**SAM:** {out_state['sam_total_latency_ms']:.2f} ms  |  "
        f"**Verifier:** {out_state['verifier_latency_ms']:.1f} ms  |  "
        f"**Wall:** {wall_ms:.0f} ms\n\n"
        f"**Encoder Cache Hit Rate:** {emb_hit_rate * 100:.1f}%  |  "
        f"**Mask Cache Hits:** {out_state['mask_cache_hits']}  |  "
        f"**Planner Retries:** {out_state['retry_count']}  |  "
        f"**Verified:** {verdict.get('verified', 'n/a')}\n\n"
        f"**Peak VRAM:** {peak_vram_gb:.3f} / {VRAM_BUDGET_GB:.1f} GB — "
        f"{'✅ within budget' if peak_vram_gb < VRAM_BUDGET_GB else '⚠️ OVER BUDGET'}"
    )

    plan_json = {k: v for k, v in out_state["plan"].items() if k != "raw_vlm_output"}
    return (
        image,
        out_state["segmented_image"],
        plan_json,
        telemetry_md,
        out_state["final_answer"],
    )


def build_ui():
    sample_paths = ensure_sample_assets()
    default_image = sample_paths[0] if sample_paths else None

    with gr.Blocks(title="EfficientViT-SAM Vision Agent") as demo:
        gr.Markdown("# 🖼️ Efficient Visual Agent — Qwen3.5 + EfficientViT-SAM")
        gr.Markdown(
            "LangGraph pipeline: VLM grounding (`bbox_2d`, [0..1000]) → EfficientViT-SAM "
            "segmentation (two-level cache: encoder embeddings + IoU-aware mask cache) → "
            "VLM self-verification with max 1 self-correction retry."
        )

        with gr.Row():
            with gr.Column(scale=1):
                image_in = gr.Image(
                    type="pil", label="Input image", value=str(default_image) if default_image else None
                )
                instruction_in = gr.Textbox(
                    label="Instruction",
                    value=PRESET_INSTRUCTIONS[0],
                    lines=2,
                )
                preset_dd = gr.Dropdown(
                    choices=PRESET_INSTRUCTIONS,
                    label="Preset multi-step instructions",
                )
                cache_cb = gr.Checkbox(
                    value=True,
                    label="Enable Two-Level Embedding & Mask Cache",
                )
                run_btn = gr.Button("Run agent", variant="primary")
            with gr.Column(scale=1):
                orig_out = gr.Image(label="Original Image")
                seg_out = gr.Image(label="Segmented Output")

        with gr.Row():
            with gr.Column():
                gr.Markdown("### JSON Grounding Plan")
                plan_out = gr.JSON()
            with gr.Column():
                gr.Markdown("### Live Telemetry")
                telemetry_out = gr.Markdown()

        answer_out = gr.Textbox(label="Verified Final Answer", lines=3)

        preset_dd.change(lambda p: p, inputs=preset_dd, outputs=instruction_in)
        run_btn.click(
            run_agent_pipeline,
            inputs=[image_in, instruction_in, cache_cb],
            outputs=[orig_out, seg_out, plan_out, telemetry_out, answer_out],
        )
        if sample_paths:
            gr.Examples(
                examples=[[str(p), PRESET_INSTRUCTIONS[0], True] for p in sample_paths],
                inputs=[image_in, instruction_in, cache_cb],
            )

    return demo


def smoke_test(port: int) -> None:
    """
    Headless smoke test: поднимаем UI без блокировки, прогоняем пайплайн напрямую
    для пресетов, проверяем бюджет VRAM и чисто закрываемся.
    """
    demo = build_ui()
    demo.launch(
        server_name="127.0.0.1",
        server_port=port,
        prevent_thread_lock=True,
        quiet=True,
    )
    print(f"[SMOKE] Gradio UI listening on http://127.0.0.1:{port}", flush=True)

    load_models_once()
    sample = Image.open(ensure_sample_assets()[0]).convert("RGB")

    for instr in PRESET_INSTRUCTIONS[:2]:
        print(f"[SMOKE] Running preset: {instr}", flush=True)
        _, seg, plan, telemetry, answer = run_agent_pipeline(
            sample.copy(), instr, enable_cache=True
        )
        print(f"[SMOKE]   plan targets: {len(plan.get('targets', []))}", flush=True)
        print(f"[SMOKE]   answer: {answer[:160]}", flush=True)

    if torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"[SMOKE] Peak VRAM: {peak:.3f} / {VRAM_BUDGET_GB:.1f} GB", flush=True)
        assert peak < VRAM_BUDGET_GB, "VRAM budget exceeded!"
    else:
        print("[SMOKE] CUDA недоступна — VRAM-чек пропущен", flush=True)

    demo.close()
    print("[SMOKE] OK — launch, pipeline, VRAM budget and shutdown verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gradio demo for the EfficientViT-SAM agent")
    parser.add_argument("--smoke-test", action="store_true", help="Headless smoke test and exit")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    if args.smoke_test:
        smoke_test(args.port)
    else:
        build_ui().launch(server_name="127.0.0.1", server_port=args.port)
