import time
import hashlib
from typing import TypedDict
import numpy as np
import cv2
import torch
from PIL import Image
from langgraph.graph import StateGraph, END

from src.vision.sam_engine import CachedEfficientViTSAM
from src.vision.vlm_backbone import Qwen35VisionPlanner

class VisionAgentState(TypedDict):
    """Состояние визуального агента LangGraph."""
    image: Image.Image
    user_query: str

    # Результаты узла 1 (VLM Grounding Planner)
    plan: dict
    planner_latency_ms: float

    # Результаты узла 2 (EfficientViT-SAM Executor + Mask Cache)
    segmented_image: Image.Image
    segmentation_stats: list[dict]
    sam_total_latency_ms: float
    sam_cache_hits: int
    sam_cache_misses: int
    mask_cache_hits: int

    # Результаты узла 3 (Visual Self-Verifier)
    final_answer: str
    verifier_latency_ms: float

def render_segmentation_overlay(
    image: Image.Image,
    results: list[dict],
    action: str = "highlight",
) -> Image.Image:
    """
    Визуализирует маски SAM на изображении в зависимости от выбранного действия:
    - highlight: полупрозрачная цветная заливка масок + контуры + подписи
    - blur_background: размытие фона (GaussianBlur) с сохранением четкости выделенных объектов
    - measure: контуры и подписи с площадью в пикселях
    """
    rgb = np.array(image.convert("RGB"))
    if not results:
        return image.copy()

    palette = [
        (235, 64, 52),
        (52, 168, 83),
        (66, 133, 244),
        (251, 188, 5),
        (171, 71, 188),
        (0, 172, 193),
    ]

    combined_mask = np.zeros((rgb.shape[0], rgb.shape[1]), dtype=bool)
    for item in results:
        combined_mask = np.logical_or(combined_mask, item["mask"])

    if action == "blur_background":
        blurred = cv2.GaussianBlur(rgb, (31, 31), 0)
        canvas = np.where(combined_mask[:, :, None], rgb, blurred)
    else:
        canvas = rgb.copy()

    for idx, item in enumerate(results):
        mask = item["mask"]
        color = np.array(palette[idx % len(palette)], dtype=np.uint8)

        if action != "blur_background":
            canvas[mask] = (0.55 * canvas[mask] + 0.45 * color).astype(np.uint8)

        # Рисуем четкий контур вокруг маски
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(canvas, contours, -1, tuple(int(c) for c in color), 2)

        x1, y1, _, _ = map(int, item["box_xyxy"])
        label_text = f"{item['label']} ({item['area_ratio']*100:.1f}%)"
        cv2.putText(
            canvas,
            label_text,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return Image.fromarray(canvas)

def build_efficient_vision_agent(
    vlm: Qwen35VisionPlanner,
    sam_engine: CachedEfficientViTSAM,
):
    """Собирает 3-узловой визуальный граф на базе LangGraph с двухуровневым кешированием."""

    # Кэш второго уровня: хранит готовые маски по ключу (image_hash, box_rounded)
    mask_result_cache: dict[tuple[str, tuple[int, int, int, int]], dict] = {}

    def _get_image_hash(img: Image.Image) -> str:
        arr = np.array(img.convert("RGB"))
        h = hashlib.sha256()
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
        return h.hexdigest()

    def vlm_grounding_planner(state: VisionAgentState) -> dict:
        plan, latency_ms = vlm.plan_and_ground(
            image=state["image"],
            user_query=state["user_query"],
        )
        return {
            "plan": plan,
            "planner_latency_ms": latency_ms,
        }

    def efficientvit_sam_executor(state: VisionAgentState) -> dict:
        image = state["image"]
        plan = state["plan"]
        targets = plan.get("targets", [])
        action = plan.get("action", "highlight")

        img_hash = _get_image_hash(image)
        hits_before = sam_engine.cache_hits
        misses_before = sam_engine.cache_misses
        mask_hits = 0

        raw_results = []
        serializable_stats = []

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        for target in targets:
            box = target["box_xyxy"]
            box_key = (img_hash, tuple(int(round(v)) for v in box))

            if box_key in mask_result_cache:
                seg_out = mask_result_cache[box_key]
                mask_hits += 1
            else:
                seg_out = sam_engine.segment_box(image=image, box_xyxy=box)
                mask_result_cache[box_key] = seg_out

            raw_results.append({
                "label": target["label"],
                "box_xyxy": box,
                "mask": seg_out["mask"],
                "area_ratio": seg_out["area_ratio"],
            })
            serializable_stats.append({
                "id": target["id"],
                "label": target["label"],
                "box_xyxy": box,
                "area_px": seg_out["area_px"],
                "area_percent": round(seg_out["area_ratio"] * 100.0, 2),
                "sam_iou_score": round(seg_out["score"], 3),
            })

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        sam_ms = (time.perf_counter() - t0) * 1000.0

        overlay_img = render_segmentation_overlay(
            image=image,
            results=raw_results,
            action=action,
        )

        return {
            "segmented_image": overlay_img,
            "segmentation_stats": serializable_stats,
            "sam_total_latency_ms": round(sam_ms, 2),
            "sam_cache_hits": sam_engine.cache_hits - hits_before,
            "sam_cache_misses": sam_engine.cache_misses - misses_before,
            "mask_cache_hits": mask_hits,
        }

    def visual_verifier_responder(state: VisionAgentState) -> dict:
        answer, latency_ms = vlm.verify_and_respond(
            original_image=state["image"],
            segmented_image=state["segmented_image"],
            user_query=state["user_query"],
            segmentation_stats=state["segmentation_stats"],
        )
        return {
            "final_answer": answer,
            "verifier_latency_ms": latency_ms,
        }

    workflow = StateGraph(VisionAgentState)
    workflow.add_node("vlm_grounding_planner", vlm_grounding_planner)
    workflow.add_node("efficientvit_sam_executor", efficientvit_sam_executor)
    workflow.add_node("visual_verifier_responder", visual_verifier_responder)

    workflow.set_entry_point("vlm_grounding_planner")
    workflow.add_edge("vlm_grounding_planner", "efficientvit_sam_executor")
    workflow.add_edge("efficientvit_sam_executor", "visual_verifier_responder")
    workflow.add_edge("visual_verifier_responder", END)

    return workflow.compile()
