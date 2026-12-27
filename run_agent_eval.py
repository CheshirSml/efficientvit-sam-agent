import argparse
import os
from pathlib import Path

# Настраиваем локальный кэш ./models ДО импорта huggingface/transformers
PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
os.environ["HF_HOME"] = str(MODELS_DIR / "hf_cache")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import gc
import time
import json
import torch
import mlflow
from PIL import Image, ImageDraw
from dotenv import load_dotenv

from src.vision.sam_engine import CachedEfficientViTSAM
from src.vision.vlm_backbone import Qwen35VisionPlanner
from src.vision.hybrid_planner import HybridVisionPlanner
from src.vision.wevisone_runtime import load_wevisone_planner
from src.graph.vision_agent import build_efficient_vision_agent

load_dotenv()

def create_multi_object_test_scene(width: int = 800, height: int = 600) -> Image.Image:
    """
    Создает четкую визуальную сцену 800x600 с несколькими контрастными объектами
    разных цветов и форм для проверки 2D grounding (Qwen3.5) + сегментации (EfficientViT-SAM).
    """
    img = Image.new("RGB", (width, height), color=(240, 242, 245))
    draw = ImageDraw.Draw(img)

    # Легкая фоновая сетка для проверки размытия фона (blur_background)
    for x in range(0, width, 40):
        draw.line([(x, 0), (x, height)], fill=(215, 220, 228), width=1)
    for y in range(0, height, 40):
        draw.line([(0, y), (width, y)], fill=(215, 220, 228), width=1)

    # 1. Красный прямоугольник (слева вверху)
    draw.rectangle([70, 70, 260, 230], fill=(220, 50, 50), outline=(120, 20, 20), width=3)
    # 2. Зеленый круг (по центру вверху)
    draw.ellipse([340, 65, 500, 225], fill=(45, 185, 85), outline=(20, 100, 40), width=3)
    # 3. Синий прямоугольник (справа вверху)
    draw.rectangle([570, 80, 740, 240], fill=(50, 115, 225), outline=(20, 55, 130), width=3)
    # 4. Второй красный прямоугольник (слева внизу)
    draw.rectangle([110, 340, 310, 510], fill=(220, 50, 50), outline=(120, 20, 20), width=3)
    # 5. Желтый круг (справа внизу)
    draw.ellipse([480, 330, 660, 510], fill=(235, 185, 35), outline=(140, 105, 15), width=3)

    return img

def run_agent_evaluation(
    vlm_model_name: str = "Qwen/Qwen3.5-2B",
    sam_model_name: str = "efficientvit-sam-l0",
    only_runs: set[int] | None = None,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "CUDA GPU не обнаружена!"

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("EfficientML_EfficientViT_SAM_Agent")

    print("[Init] Планировщики собираются по-ран внутри цикла конфигураций (qwen / hybrid).")

    scene_image = create_multi_object_test_scene()
    artifacts_dir = PROJECT_ROOT / "eval_outputs"
    artifacts_dir.mkdir(exist_ok=True)
    orig_path = artifacts_dir / "input_scene.png"
    scene_image.save(orig_path)

    # Многошаговый диалог из 3 запросов по одной картинке
    conversation_queries = [
        "Find all red rectangles and the green circle, segment them, and highlight them.",
        "Find the blue rectangle and the yellow circle, and blur the background around them.",
        "Measure the exact area of all red rectangles and the green circle again.",
    ]

    configs = [
        ("Agent_Run_1_No_SAM_Cache", False, "qwen"),
        ("Agent_Run_2_Cached_Embeddings_And_Masks", True, "qwen"),
        ("Agent_Run_3_NativeGrounding_And_IoUCache", True, "qwen"),
        ("Agent_Run_4_WeVisOne_Hybrid_Planner", True, "hybrid"),
    ]

    for run_idx, (run_name, enable_cache, planner_mode) in enumerate(configs, start=1):
        if only_runs and run_idx not in only_runs:
            continue
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        print(f"\n{'='*70}")
        print(f"Запуск End-to-End оценки: {run_name} (enable_cache={enable_cache}, planner={planner_mode})")
        print(f"{'='*70}")

        # Планировщик собирается по-ран: bf16- и NF4-модели не держим в VRAM одновременно
        if planner_mode == "hybrid":
            qwen_vlm = Qwen35VisionPlanner(model_name=vlm_model_name, device=device, quantize_4bit=True)
            wv_model, wv_processor = load_wevisone_planner(device=device)
            vlm = HybridVisionPlanner(qwen_vlm, wv_model, wv_processor)
            planner_desc = f"hybrid: WeVisOne-VL-2B NF4 (detection) + {vlm_model_name} NF4 (labels+verify)"
            dtype_desc = "NF4 + bfloat16 SAM"
        else:
            vlm = Qwen35VisionPlanner(model_name=vlm_model_name, device=device)
            planner_desc = f"{vlm_model_name} bfloat16 (grounding + verify)"
            dtype_desc = "bfloat16"

        sam_engine = CachedEfficientViTSAM(
            model_name=sam_model_name,
            device=device,
            enable_cache=enable_cache,
        )
        agent_app = build_efficient_vision_agent(vlm=vlm, sam_engine=sam_engine)

        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({
                "vlm_model": vlm_model_name,
                "sam_model": sam_model_name,
                "planner_mode": planner_mode,
                "planner": planner_desc,
                "dtype": dtype_desc,
                "sam_cache_enabled": enable_cache,
                "num_turns": len(conversation_queries),
            })
            mlflow.log_artifact(str(orig_path))

            total_sam_ms = 0.0
            total_planner_ms = 0.0
            total_verifier_ms = 0.0
            total_detected_targets = 0
            total_mask_cache_hits = 0
            total_planner_retries = 0
            min_sam_iou_score = 1.0

            for turn_idx, query in enumerate(conversation_queries, start=1):
                print(f"\n--- Шаг диалога {turn_idx}/{len(conversation_queries)} ---")
                print(f"Запрос: {query}")

                state_in = {
                    "image": scene_image,
                    "user_query": query,
                    "plan": {},
                    "planner_latency_ms": 0.0,
                    "segmented_image": scene_image,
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

                out_state = agent_app.invoke(state_in)

                targets_found = len(out_state["segmentation_stats"])
                total_detected_targets += targets_found
                total_planner_ms += out_state["planner_latency_ms"]
                total_sam_ms += out_state["sam_total_latency_ms"]
                total_verifier_ms += out_state["verifier_latency_ms"]
                total_mask_cache_hits += out_state["mask_cache_hits"]
                total_planner_retries += out_state["retry_count"]
                for t in out_state["segmentation_stats"]:
                    min_sam_iou_score = min(min_sam_iou_score, float(t["sam_iou_score"]))

                print(
                    f"План VLM ({out_state['planner_latency_ms']:.1f} мс): "
                    f"action={out_state['plan'].get('action')}, найдено объектов={targets_found}"
                )
                print(
                    f"SAM Executor ({out_state['sam_total_latency_ms']:.2f} мс): "
                    f"emb_hits={out_state['sam_cache_hits']}, emb_misses={out_state['sam_cache_misses']}, "
                    f"mask_hits={out_state['mask_cache_hits']}"
                )
                verdict = out_state.get("verifier_verdict", {})
                retries_note = f", retry={out_state['retry_count']}" if out_state["retry_count"] else ""
                print(
                    f"Ответ верификатора ({out_state['verifier_latency_ms']:.1f} мс, "
                    f"verified={verdict.get('verified')}{retries_note}): {out_state['final_answer']}"
                )

                step_img_path = artifacts_dir / f"{run_name}_step_{turn_idx}.png"
                out_state["segmented_image"].save(step_img_path)
                mlflow.log_artifact(str(step_img_path))
                mlflow.log_text(
                    json.dumps(out_state["plan"], ensure_ascii=False, indent=2),
                    f"plan_step_{turn_idx}.json",
                )
                mlflow.log_text(
                    json.dumps(
                        {
                            "verdict": {k: v for k, v in verdict.items() if k != "raw_vlm_output"},
                            "retry_count": out_state["retry_count"],
                            "mask_cache_hits": out_state["mask_cache_hits"],
                            "segmentation_stats": out_state["segmentation_stats"],
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    f"verdict_step_{turn_idx}.json",
                )

            peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            total_sam_calls = sam_engine.cache_hits + sam_engine.cache_misses
            emb_hit_rate = sam_engine.cache_hits / max(1, total_sam_calls)

            print(f"\n>>> ИТОГИ {run_name} <<<")
            print(f"Суммарное время SAM за 3 шага: {total_sam_ms:.2f} мс")
            print(f"Encoder Cache Hit Rate: {emb_hit_rate*100:.1f}% | Mask Cache Hits: {total_mask_cache_hits}")
            print(
                f"Всего сегментировано объектов: {total_detected_targets} | "
                f"Пик VRAM: {peak_vram_gb:.3f} ГБ | "
                f"Planner retries: {total_planner_retries} | "
                f"Min SAM IoU score: {min_sam_iou_score:.3f}"
            )

            mlflow.log_metrics({
                "peak_vram_gb": round(peak_vram_gb, 3),
                "total_sam_latency_ms": round(total_sam_ms, 2),
                "avg_planner_latency_ms": round(total_planner_ms / len(conversation_queries), 2),
                "avg_verifier_latency_ms": round(total_verifier_ms / len(conversation_queries), 2),
                "encoder_cache_hit_rate": round(emb_hit_rate, 3),
                "mask_cache_hits": total_mask_cache_hits,
                "total_detected_targets": total_detected_targets,
                "min_sam_iou_score": round(min_sam_iou_score, 3),
                "planner_retries_total": total_planner_retries,
            })

        # Освобождаем VRAM перед следующей конфигурацией (bf16/NF4 не совмещаются)
        del agent_app, sam_engine, vlm
        if planner_mode == "hybrid":
            del qwen_vlm, wv_model, wv_processor
        gc.collect()
        torch.cuda.empty_cache()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="End-to-end evaluation of the EfficientViT-SAM + Qwen3.5 LangGraph agent"
    )
    parser.add_argument(
        "--runs",
        type=str,
        default="all",
        help="Which agent configs to run: 'all' or comma-separated indices (e.g. '3' or '1,3')",
    )
    args = parser.parse_args()

    if args.runs.strip().lower() == "all":
        only_runs = None
    else:
        only_runs = {int(v) for v in args.runs.split(",") if v.strip()}

    run_agent_evaluation(only_runs=only_runs)
