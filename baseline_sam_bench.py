import os
from pathlib import Path

# Настраиваем локальный кэш ./models ДО импорта huggingface/transformers
PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
os.environ["HF_HOME"] = str(MODELS_DIR / "hf_cache")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import time
import numpy as np
import torch
import mlflow
from PIL import Image, ImageDraw
from dotenv import load_dotenv

from src.vision.sam_engine import CachedEfficientViTSAM

load_dotenv()

def create_synthetic_scene(width: int = 1024, height: int = 1024) -> tuple[Image.Image, list[list[float]]]:
    """
    Генерирует тестовую сцену 1024x1024 с 10 геометрическими объектами и их ground-truth боксами
    для воспроизводимого замера задержки и точности масок.
    """
    img = Image.new("RGB", (width, height), color=(30, 35, 45))
    draw = ImageDraw.Draw(img)

    boxes = []
    colors = [
        (220, 60, 60), (60, 200, 90), (70, 130, 230), (235, 190, 50), (180, 80, 220),
        (60, 210, 210), (240, 120, 50), (140, 220, 70), (220, 90, 160), (110, 160, 240),
    ]

    for i in range(10):
        col = i % 5
        row = i // 5
        x1 = 60 + col * 185
        y1 = 120 + row * 420
        x2 = x1 + 140
        y2 = y1 + 260

        if i % 2 == 0:
            draw.rectangle([x1, y1, x2, y2], fill=colors[i], outline=(255, 255, 255), width=3)
        else:
            draw.ellipse([x1, y1, x2, y2], fill=colors[i], outline=(255, 255, 255), width=3)

        boxes.append([float(x1), float(y1), float(x2), float(y2)])

    return img, boxes

def run_sam_baseline(model_name: str = "efficientvit-sam-l0", num_queries: int = 10):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "CUDA GPU не обнаружена!"

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("EfficientML_EfficientViT_SAM_Agent")

    scene_img, boxes = create_synthetic_scene()
    # Прогрев CUDA, чтобы первый замер не искажался инициализацией cuDNN
    warmup_engine = CachedEfficientViTSAM(model_name=model_name, device=device, enable_cache=True)
    _ = warmup_engine.segment_box(scene_img, boxes[0])
    torch.cuda.synchronize()
    del warmup_engine
    torch.cuda.empty_cache()

    modes = [
        ("Baseline_1_SAM_No_Cache", False),
        ("Baseline_2_SAM_Cached_Embeddings", True),
    ]

    for run_name, enable_cache in modes:
        torch.cuda.reset_peak_memory_stats()

        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({
                "sam_model": model_name,
                "image_resolution": "1024x1024",
                "num_agent_steps": num_queries,
                "embedding_cache_enabled": enable_cache,
            })

            engine = CachedEfficientViTSAM(
                model_name=model_name,
                device=device,
                enable_cache=enable_cache,
            )

            step_latencies_ms = []
            ious = []

            t_total_start = time.perf_counter()
            for idx in range(num_queries):
                box = boxes[idx % len(boxes)]

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                res = engine.segment_box(scene_img, box)
                torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                step_latencies_ms.append(dt_ms)

                # Оцениваем согласованность маски с боксом (IoU с областью бокса как sanity-check)
                x1, y1, x2, y2 = map(int, box)
                gt_mask = np.zeros((1024, 1024), dtype=bool)
                gt_mask[y1:y2, x1:x2] = True
                inter = np.logical_and(res["mask"], gt_mask).sum()
                union = np.logical_or(res["mask"], gt_mask).sum()
                ious.append(inter / max(1, union))

            total_time_ms = (time.perf_counter() - t_total_start) * 1000.0
            first_step_ms = step_latencies_ms[0]
            subsequent_avg_ms = float(np.mean(step_latencies_ms[1:])) if len(step_latencies_ms) > 1 else first_step_ms
            mean_iou = float(np.mean(ious))
            peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            hit_rate = engine.cache_hits / max(1, (engine.cache_hits + engine.cache_misses))

            print(f"\n{'='*65}")
            print(f"Прогон: {run_name} (enable_cache={enable_cache})")
            print(f"{'='*65}")
            print(f"Шаг 1 (Cold Start / Encoder + Decoder): {first_step_ms:.2f} мс")
            print(f"Шаги 2..{num_queries} (Среднее на шаг):       {subsequent_avg_ms:.2f} мс")
            print(f"Суммарное время 10 шагов агента:        {total_time_ms:.2f} мс")
            print(f"Cache Hit Rate: {hit_rate*100:.1f}% | Mean Box-IoU: {mean_iou:.3f} | Пик VRAM: {peak_vram_gb:.3f} ГБ")

            mlflow.log_metrics({
                "total_workflow_ms": round(total_time_ms, 2),
                "first_step_ms": round(first_step_ms, 2),
                "subsequent_step_avg_ms": round(subsequent_avg_ms, 2),
                "encoder_cache_hit_rate": round(hit_rate, 3),
                "mean_box_iou": round(mean_iou, 4),
                "peak_vram_gb": round(peak_vram_gb, 3),
            })

if __name__ == "__main__":
    run_sam_baseline()
