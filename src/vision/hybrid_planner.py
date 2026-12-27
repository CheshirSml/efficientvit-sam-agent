"""Гибридный визуальный планировщик: WeVisOne-VL (детекция) + Qwen3.5 (действие/лейблы + верификация).

Разделение ролей (обосновано probe'ами 27.12, см. README):
  - WeVisOne-VL-2B (NF4): точная мульти-инстанс детекция боксов по категориальным
    лейблам (box IoU vs GT ~0.99 на тестовой сцене; reliable rejection для
    отсутствующих объектов). На произвольный vision-промпт отвечает только
    своим grounding-форматом — поэтому НЕ используется как верификатор.
  - Qwen3.5-2B (NF4): извлечение действия и категорий из инструкции
    (короткий JSON) + визуальная самопроверка масок (структурный вердикт).

Класс реализует duck-type интерфейс Qwen35VisionPlanner
(plan_and_ground / verify_and_respond), поэтому граф LangGraph не меняется.
"""
from __future__ import annotations

import time

from src.vision.vlm_backbone import Qwen35VisionPlanner
from src.vision.wevisone_runtime import detect_instances


class HybridVisionPlanner:
    def __init__(
        self,
        qwen_planner: Qwen35VisionPlanner,
        wevisone_model,
        wevisone_processor,
    ):
        self.qwen = qwen_planner
        self.wv_model = wevisone_model
        self.wv_processor = wevisone_processor

    def plan_and_ground(self, image, user_query: str, refine_feedback: str | None = None):
        """
        1) Qwen-верификатор извлекает {"action", "labels"} из инструкции (короткий JSON);
        2) WeVisOne детектирует все инстансы запрошенных категорий (боксы в пикселях).
        Возвращает план того же формата, что и Qwen35VisionPlanner.plan_and_ground:
        {"action": str, "targets": [{"id": int, "label": str, "box_xyxy": [x1, y1, x2, y2]}]}
        """
        action, labels, extract_ms = self.qwen.extract_action_and_labels(
            image, user_query, refine_feedback=refine_feedback
        )

        detections: list[tuple[str, list[float]]] = []
        detect_ms = 0.0
        if labels:
            detections, detect_ms = detect_instances(
                self.wv_model, self.wv_processor, image, labels
            )

        total_ms = round(extract_ms + detect_ms, 2)

        targets = [
            {"id": idx, "label": label, "box_xyxy": [round(v, 1) for v in box]}
            for idx, (label, box) in enumerate(detections, start=1)
        ]
        plan = {
            "action": action,
            "targets": targets,
            "labels_requested": labels,
        }
        return plan, total_ms

    def verify_and_respond(self, original_image, segmented_image, user_query, segmentation_stats):
        return self.qwen.verify_and_respond(
            original_image=original_image,
            segmented_image=segmented_image,
            user_query=user_query,
            segmentation_stats=segmentation_stats,
        )
