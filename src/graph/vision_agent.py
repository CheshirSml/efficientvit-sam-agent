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

# Self-correction: retry планировщика, если SAM-скор ниже порога уверенности
# или верификатор не подтвердил качество масок. Максимум 1 повтор.
SAM_IOU_RETRY_THRESHOLD = 0.70
MASK_CACHE_IOU_THRESHOLD = 0.90
MAX_PLANNER_RETRIES = 1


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
    verifier_verdict: dict
    verifier_feedback: str

    # Self-correction loop: сколько раз планировщик уже перезапускался с feedback
    retry_count: int
    plan_pass_count: int


def box_iou(box_a, box_b) -> float:
    """Стандартный Box IoU для боксов [x1, y1, x2, y2]."""
    ax1, ay1, ax2, ay2 = map(float, box_a)
    bx1, by1, bx2, by2 = map(float, box_b)

    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


class IoUAwareMaskCache:
    """
    Кэш второго уровня: хранит готовые маски по ключу (image_hash, box).
    VLM-боксы могут дрейфовать на несколько пикселей между репликами диалога,
    поэтому входящий запрос матчится с кэшем по Box IoU >= threshold,
    а не по точному целочисленному равенству кортежей.
    """

    def __init__(self, iou_threshold: float = MASK_CACHE_IOU_THRESHOLD):
        self.iou_threshold = float(iou_threshold)
        # image_hash -> [(cached_box_xyxy, seg_out), ...]
        self._store: dict[str, list[tuple[list[float], dict]]] = {}

    def get(self, image_hash: str, box_xyxy) -> dict | None:
        best_seg = None
        best_iou = 0.0
        for cached_box, seg_out in self._store.get(image_hash, []):
            iou = box_iou(box_xyxy, cached_box)
            if iou > best_iou:
                best_iou = iou
                best_seg = seg_out
        return best_seg if best_iou >= self.iou_threshold else None

    def put(self, image_hash: str, box_xyxy, seg_out: dict) -> None:
        self._store.setdefault(image_hash, []).append(
            ([float(v) for v in box_xyxy], seg_out)
        )

    def clear(self) -> None:
        self._store.clear()

    def __len__(self) -> int:
        return sum(len(entries) for entries in self._store.values())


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
    vlm,
    sam_engine: CachedEfficientViTSAM,
    mask_cache: IoUAwareMaskCache | None = None,
):
    """
    Собирает визуальный граф на базе LangGraph с двухуровневым кешированием и
    self-correction петлей: после верификатора условное ребро может вернуть
    управление в планировщик (максимум 1 retry) с пространственным feedback.
    vlm — любой планировщик с duck-type интерфейсом
    (plan_and_ground / verify_and_respond): Qwen35VisionPlanner или HybridVisionPlanner.
    """
    if mask_cache is None:
        mask_cache = IoUAwareMaskCache()

    def _get_image_hash(img: Image.Image) -> str:
        arr = np.array(img.convert("RGB"))
        h = hashlib.sha256()
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
        return h.hexdigest()

    def vlm_grounding_planner(state: VisionAgentState) -> dict:
        feedback = state.get("verifier_feedback") or ""
        # Считаем каждый запуск планировщика: retry_count = число выполненных повторов.
        # Считаем проходы, а не наличие feedback: retry может быть вызван низким
        # SAM-score при verified=True, когда feedback пуст.
        plan_pass_count = int(state.get("plan_pass_count", 0)) + 1

        if feedback:
            # Retry-проход: боксы пересчитываются заново. Инвалидируем L2-кэш масок,
            # иначе детерминированный планировщик вернёт те же боксы, IoU-матчинг
            # подтянет отклонённые маски из кэша и self-correction станет no-op.
            mask_cache.clear()

        plan, latency_ms = vlm.plan_and_ground(
            image=state["image"],
            user_query=state["user_query"],
            refine_feedback=feedback or None,
        )
        return {
            "plan": plan,
            "planner_latency_ms": latency_ms,
            "retry_count": plan_pass_count - 1,
            "plan_pass_count": plan_pass_count,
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

            # L2-кэш: матчинг по Box IoU >= 0.90 вместо точного равенства,
            # чтобы повторные запросы с дрейфом боксов на пиксели попадали в кэш.
            cached_seg = mask_cache.get(img_hash, box)
            if cached_seg is not None:
                seg_out = cached_seg
                mask_hits += 1
            else:
                seg_out = sam_engine.segment_box(image=image, box_xyxy=box)
                mask_cache.put(img_hash, box, seg_out)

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
        verdict, latency_ms = vlm.verify_and_respond(
            original_image=state["image"],
            segmented_image=state["segmented_image"],
            user_query=state["user_query"],
            segmentation_stats=state["segmentation_stats"],
        )
        return {
            "final_answer": verdict["final_answer"],
            "verifier_latency_ms": latency_ms,
            "verifier_verdict": verdict,
            "verifier_feedback": verdict.get("feedback", ""),
        }

    def route_after_verifier(state: VisionAgentState) -> str:
        """
        Условное ребро self-correction: если SAM-уверенность упала ниже порога
        или верификатор отклонил маски — возврат в планировщик с feedback
        (не более MAX_PLANNER_RETRIES повторов).
        """
        verdict = state.get("verifier_verdict") or {}
        stats = state.get("segmentation_stats") or []
        min_sam_score = min(
            (float(t.get("sam_iou_score", 1.0)) for t in stats),
            default=1.0,
        )
        needs_fix = (
            min_sam_score < SAM_IOU_RETRY_THRESHOLD
            or not verdict.get("verified", True)
        )
        # Проход 1..MAX_PLANNER_RETRIES ещё может породить повтор,
        # проход MAX_PLANNER_RETRIES + 1 — финальный.
        plan_pass_count = int(state.get("plan_pass_count", 1))
        if needs_fix and plan_pass_count <= MAX_PLANNER_RETRIES:
            return "retry"
        return "finish"

    workflow = StateGraph(VisionAgentState)
    workflow.add_node("vlm_grounding_planner", vlm_grounding_planner)
    workflow.add_node("efficientvit_sam_executor", efficientvit_sam_executor)
    workflow.add_node("visual_verifier_responder", visual_verifier_responder)

    workflow.set_entry_point("vlm_grounding_planner")
    workflow.add_edge("vlm_grounding_planner", "efficientvit_sam_executor")
    workflow.add_edge("efficientvit_sam_executor", "visual_verifier_responder")
    workflow.add_conditional_edges(
        "visual_verifier_responder",
        route_after_verifier,
        {"retry": "vlm_grounding_planner", "finish": END},
    )

    return workflow.compile()
