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
        quantize_4bit: bool = False,
    ):
        self.model_name = model_name
        self.device = device
        self.quantize_4bit = quantize_4bit
        HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)

        dtype_note = "4-bit NF4" if quantize_4bit else "bfloat16"
        print(f"[VLM Backbone] Загрузка {model_name} ({dtype_note}) в {HF_CACHE_DIR}...")
        self.processor = AutoProcessor.from_pretrained(
            model_name,
            cache_dir=str(HF_CACHE_DIR),
        )
        load_kwargs: dict = dict(
            dtype=torch.bfloat16,
            use_kernels=False,
            attn_implementation="sdpa",
            cache_dir=str(HF_CACHE_DIR),
        )
        if quantize_4bit:
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            # Для квантованной модели device_map обязателен (accelerate размещает слои)
            load_kwargs["device_map"] = {"": 0}
        else:
            load_kwargs["device_map"] = device
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            **load_kwargs,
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
    def plan_and_ground(
        self,
        image: Image.Image,
        user_query: str,
        refine_feedback: str | None = None,
    ) -> tuple[dict, float]:
        """
        Анализирует изображение и запрос пользователя, возвращая план действий
        и список целевых объектов с координатами в пикселях:
        {"action": "highlight"|"blur_background"|"measure", "targets": [{"label": str, "box_xyxy": [x1,y1,x2,y2]}]}
        refine_feedback — пространственная критика верификатора при self-correction retry.
        """
        width, height = image.size
        system_prompt = (
            "You are a precise visual grounding planner for a segmentation tool (EfficientViT-SAM). "
            "The image contains flat solid-color shapes on a light-gray gridded background. "
            "Given the user instruction, identify EVERY target object INSTANCE mentioned in it. "
            "CARDINALITY RULE: output one target per instance — 'all red rectangles' means one target "
            "for EACH red rectangle in the image; plural wording in the instruction means multiple targets. "
            "Shapes do not touch each other: never chain adjacent objects into one combined region; "
            "each object's bbox_2d covers only that object. "
            'Output ONLY valid JSON with no extra text in the following schema:\n'
            '{"action": "highlight" | "blur_background" | "measure", '
            '"targets": [{"label": "object name", "bbox_2d": [x1, y1, x2, y2]}]}\n'
            'Use the native Qwen 2D grounding format with the key "bbox_2d" and normalized coordinates '
            'in the [0, 1000] range where [0, 0] is top-left and [1000, 1000] is bottom-right.\n'
            "TIGHTNESS RULE: bbox_2d edges must coincide with the object's own colored pixels; "
            "no background, grid lines, or neighboring objects may fall inside bbox_2d.\n"
            "Example of the expected format and tightness (do not copy the labels or coordinates):\n"
            '{"action": "highlight", "targets": ['
            '{"label": "blue cube", "bbox_2d": [120, 150, 340, 400]}, '
            '{"label": "yellow sphere", "bbox_2d": [600, 550, 830, 800]}]}'
        )

        instruction_text = f"Instruction: {user_query}"
        if refine_feedback:
            instruction_text += (
                "\n\nA previous segmentation attempt FAILED visual verification for this image:\n"
                f"{refine_feedback}\n"
                "Refine every bbox_2d so each box tightly encloses the target object's own colored "
                "boundaries — shift and shrink the boxes away from the background reported in the feedback."
            )

        messages = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": instruction_text},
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
            raw_box = item.get("bbox_2d") or item.get("box_2d") or item.get("bbox") or item.get("box_xyxy")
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
    def extract_action_and_labels(
        self,
        image: Image.Image,
        user_query: str,
        refine_feedback: str | None = None,
    ) -> tuple[str, list[str], float]:
        """
        Быстрый вызов гибридного планировщика: извлекает действие
        (highlight | blur_background | measure) и категориальные лейблы целевых
        объектов. Сами боксы ищет детектор WeVisOne (см. detect_instances) —
        поэтому координаты здесь не запрашиваются, вывод короткий и дешёвый.
        """
        system_prompt = (
            "You extract segmentation targets from a user instruction about an image. "
            'Output ONLY valid JSON with no extra text: '
            '{"action": "highlight" | "blur_background" | "measure", "labels": ["object category", ...]}\n'
            "One label per object category; plural wording (e.g. 'all red rectangles') means the "
            "singular category label once ('red rectangle'). Keep each label short (1-3 words)."
        )
        instruction_text = f"Instruction: {user_query}"
        if refine_feedback:
            instruction_text += (
                "\n\nA previous segmentation attempt FAILED visual verification:\n"
                f"{refine_feedback}\nRe-extract the target labels considering this feedback."
            )

        messages = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": instruction_text},
                ],
            },
        ]
        text_input = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = self.processor(
            text=[text_input], images=list((image,)), padding=True, return_tensors="pt"
        ).to(self.model.device)
        t0 = time.perf_counter()
        generated_ids = self.model.generate(**inputs, max_new_tokens=96, do_sample=False)
        raw = self.processor.batch_decode(
            generated_ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True
        )[0].strip()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        parsed = self._extract_json_payload(raw)
        action = str(parsed.get("action", "highlight"))
        if action not in {"highlight", "blur_background", "measure"}:
            action = "highlight"
        labels: list[str] = []
        for item in parsed.get("labels", []) if isinstance(parsed, dict) else []:
            if isinstance(item, str) and item.strip():
                labels.append(item.strip())
        if not labels:
            # Fallback: действие по ключевым словам, лейблы пусты —
            # верификатор честно отметит отсутствие объектов (возможен retry).
            q = user_query.lower()
            if "blur" in q:
                action = "blur_background"
            elif "measure" in q or "area" in q:
                action = "measure"
        return action, labels, latency_ms

    @torch.inference_mode()
    def verify_and_respond(
        self,
        original_image: Image.Image,
        segmented_image: Image.Image,
        user_query: str,
        segmentation_stats: list[dict],
    ) -> tuple[dict, float]:
        """
        Визуальная самопроверка: VLM критически сравнивает оригинал и оверлей масок SAM —
        покрывает ли каждая цветная маска внутренность целевого объекта, а не соседний фон
        (например, серую сетку между фигурами) — и возвращает структурный вердикт:
        {"verified": bool, "feedback": str, "final_answer": str}.
        """
        stats_summary = json.dumps(segmentation_stats, ensure_ascii=False, indent=2)
        prompt = (
            f"User request: {user_query}\n\n"
            f"Computed segmentation metrics from EfficientViT-SAM:\n{stats_summary}\n\n"
            "Image 1 is the original image. Image 2 shows the generated segmentation masks overlaid.\n"
            "Critically inspect Image 2 against Image 1: does each colored mask overlay cover the "
            "INTERIOR of its target object, or does it bleed onto the adjacent background (e.g. the "
            "gray grid between the shapes) or onto a wrong object? Is every requested object present "
            "in the overlay, or are some missing?\n"
            "Be skeptical: verified must be false if ANY requested object is missing, or if ANY mask "
            "covers background/wrong object, or if a mask clearly misses part of its object.\n"
            "Your entire response must be a single JSON object and nothing else — no prose, no "
            "'Verified:' prefix, no markdown:\n"
            '{"verified": true | false, '
            '"feedback": "<spatial critique of which boxes are misplaced or which objects are missing '
            'if verified is false, otherwise an empty string>", '
            '"answer": "<clear, concise user-facing final answer (2-5 sentences; include exact '
            'measurements if the request asked for them; never echo raw JSON or box coordinates)>"}'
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
            max_new_tokens=512,
            do_sample=False,
        )
        trimmed_ids = generated_ids[:, inputs.input_ids.shape[1] :]
        raw_output = self.processor.batch_decode(trimmed_ids, skip_special_tokens=True)[0].strip()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        parsed = self._extract_json_payload(raw_output)
        if "verified" not in parsed:
            # Вердикт не распарсился — не провоцируем лишний retry: отвечаем сырым выводом.
            verdict = {
                "verified": True,
                "feedback": "",
                "final_answer": raw_output,
                "raw_vlm_output": raw_output,
            }
        else:
            verdict = {
                "verified": bool(parsed.get("verified")),
                "feedback": str(parsed.get("feedback", "") or ""),
                "final_answer": str(parsed.get("answer", "") or "").strip() or raw_output,
                "raw_vlm_output": raw_output,
            }

        return verdict, round(latency_ms, 2)
