import os
import re
import json
import time
from pathlib import Path

# Настраиваем локальный кэш ./models/hf_cache ДО импорта transformers
PROJECT_ROOT = Path(__file__).resolve().parents[2]
HF_CACHE_DIR = PROJECT_ROOT / "models" / "hf_cache"
os.environ["HF_HOME"] = str(HF_CACHE_DIR)
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import torch
from PIL import Image
from dotenv import load_dotenv
from transformers import AutoProcessor, AutoModelForImageTextToText

load_dotenv()

class Qwen35VisionPlanner:
    """
    Локальный мультимодальный планировщик и верификатор на базе Qwen/Qwen3.5-2B (bfloat16).
    Выполняет 2D grounding (поиск объектов и их bounding boxes) и визуальную самопроверку масок.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3.5-2B",
        device: str = "cuda",
    ):
        self.model_name = model_name
        self.device = device
        HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)

        print(f"[VLM Backbone] Загрузка {model_name} (bfloat16) в {HF_CACHE_DIR}...")
        self.processor = AutoProcessor.from_pretrained(
            model_name,
            cache_dir=str(HF_CACHE_DIR),
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
            device_map=device,
            use_kernels=False,
            attn_implementation="sdpa",
            cache_dir=str(HF_CACHE_DIR),
        )
        self.model.eval()

    @staticmethod
    def _extract_json_payload(raw_text: str) -> dict:
        """Безопасно извлекает JSON из ответа модели (убирая markdown-обертки)."""
        cleaned = raw_text.strip()
        # Убираем <think>...</think> блоки, если модель включила рассуждения
        cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()

        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
        if fenced:
            cleaned = fenced.group(1)
        else:
            brace_match = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
            if brace_match:
                cleaned = brace_match.group(1)

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            return {"action": "highlight", "targets": [], "parse_error": raw_text}

    @staticmethod
    def _normalize_box_to_pixels(box: list[float], width: int, height: int) -> list[float]:
        """
        Конвертирует бокс из сетки Qwen [0..1000] в абсолютные пиксели [x1, y1, x2, y2].
        Если координаты уже > 1000 или явно в пикселях, аккуратно ограничивает по границам кадра.
        """
        if len(box) != 4:
            return [0.0, 0.0, float(width), float(height)]

        x1, y1, x2, y2 = map(float, box)
        # Стандартный формат Qwen-VL / Qwen3.5 grounding — [0..1000]
        if max(x1, y1, x2, y2) <= 1000.0 and (width > 1000 or height > 1000 or max(x1, y1, x2, y2) <= 1000.0):
            px_x1 = (x1 / 1000.0) * width
            px_y1 = (y1 / 1000.0) * height
            px_x2 = (x2 / 1000.0) * width
            px_y2 = (y2 / 1000.0) * height
        else:
            px_x1, px_y1, px_x2, px_y2 = x1, y1, x2, y2

        px_x1 = max(0.0, min(float(width - 1), min(px_x1, px_x2)))
        px_y1 = max(0.0, min(float(height - 1), min(px_y1, px_y2)))
        px_x2 = max(px_x1 + 1.0, min(float(width), max(px_x1, px_x2)))
        px_y2 = max(px_y1 + 1.0, min(float(height), max(px_y1, px_y2)))

        return [round(px_x1, 1), round(px_y1, 1), round(px_x2, 1), round(px_y2, 1)]

    @torch.inference_mode()
    def plan_and_ground(self, image: Image.Image, user_query: str) -> tuple[dict, float]:
        """
        Анализирует изображение и запрос пользователя, возвращая план действий
        и список целевых объектов с координатами в пикселях:
        {"action": "highlight"|"blur_background"|"measure", "targets": [{"label": str, "box_xyxy": [x1,y1,x2,y2]}]}
        """
        width, height = image.size
        system_prompt = (
            "You are a precise visual grounding planner for a segmentation tool (EfficientViT-SAM). "
            "Given an image and a user instruction, identify all target objects mentioned in the instruction. "
            "Output ONLY valid JSON with no extra text in the following schema:\n"
            '{"action": "highlight" | "blur_background" | "measure", '
            '"targets": [{"label": "object name", "box_2d": [x1, y1, x2, y2]}]}\n'
            "Use normalized coordinates in the [0, 1000] range where [0, 0] is top-left and [1000, 1000] is bottom-right."
        )

        messages = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": f"Instruction: {user_query}"},
                ],
            },
        ]

        t0 = time.perf_counter()
        text_input = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.processor(
            text=[text_input],
            images=list((image,)),
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
        )
        trimmed_ids = generated_ids[:, inputs.input_ids.shape[1] :]
        raw_output = self.processor.batch_decode(trimmed_ids, skip_special_tokens=True)[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        parsed = self._extract_json_payload(raw_output)
        action = parsed.get("action", "highlight")
        if action not in {"highlight", "blur_background", "measure"}:
            action = "highlight"

        pixel_targets = []
        for idx, item in enumerate(parsed.get("targets", [])):
            raw_box = item.get("box_2d") or item.get("bbox") or item.get("box_xyxy")
            if raw_box and len(raw_box) == 4:
                px_box = self._normalize_box_to_pixels(raw_box, width=width, height=height)
                pixel_targets.append({
                    "id": idx + 1,
                    "label": str(item.get("label", f"object_{idx + 1}")),
                    "box_xyxy": px_box,
                })

        plan = {
            "action": action,
            "targets": pixel_targets,
            "raw_vlm_output": raw_output,
        }
        return plan, round(latency_ms, 2)

    @torch.inference_mode()
    def verify_and_respond(
        self,
        original_image: Image.Image,
        segmented_image: Image.Image,
        user_query: str,
        segmentation_stats: list[dict],
    ) -> tuple[str, float]:
        """
        Визуальная самопроверка: VLM сравнивает оригинал и результат сегментации SAM,
        учитывает точные замеры площади и формирует финальный ответ пользователю.
        """
        stats_summary = json.dumps(segmentation_stats, ensure_ascii=False, indent=2)
        prompt = (
            f"User request: {user_query}\n\n"
            f"Computed segmentation metrics from EfficientViT-SAM:\n{stats_summary}\n\n"
            "Image 1 is the original image. Image 2 shows the generated segmentation masks overlaid.\n"
            "Verify whether the masks accurately cover the requested objects, report the exact measurements "
            "if requested, and provide a clear, concise final answer."
        )

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": original_image},
                    {"type": "image", "image": segmented_image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        t0 = time.perf_counter()
        text_input = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.processor(
            text=[text_input],
            images=[original_image, segmented_image],
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
        )
        trimmed_ids = generated_ids[:, inputs.input_ids.shape[1] :]
        answer = self.processor.batch_decode(trimmed_ids, skip_special_tokens=True)[0].strip()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return answer, round(latency_ms, 2)
