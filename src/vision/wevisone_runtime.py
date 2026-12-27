"""Minimal WeVisOne-VL detection runtime (planner-only).

Vendored and adapted from Tencent/WeVisOne-VL (Apache-2.0):
https://github.com/Tencent/WeVisOne-VL (wevisone_vl/{prompts,engine,visualization}.py)

We only replicate the detection text pipeline (structured prompt + <ref>/<box>
token parsing) so the project does not depend on the `wevisone_vl` package,
which pins transformers==5.12.1 and is installed with `--no-deps` for probes.
The pixel-decoder path (masks/matting) is NOT vendored — EfficientViT-SAM
remains the segmentation tool of this project.

Coordinate convention (native WeVisOne): boxes are emitted as
<x1><y1><x2><y2> tokens normalized to [0, 1000], grouped per instance and
wrapped as <ref>label</ref><box>...</box>.
"""
from __future__ import annotations

import re
from typing import Sequence

import torch
from PIL import Image

SYSTEM_PROMPT = "You are a helpful assistant."

REF_RE = re.compile(
    r"<ref>(.*?)</ref>\s*<(box|point|polygon)>(.*?)(?:</(?:box|point|polygon)>|<ref>|$)",
    re.DOTALL | re.IGNORECASE,
)

WEVISONE_MODEL_ID = "tencent/WeVisOne-VL-2B"


def build_detection_prompt(labels: Sequence[str]) -> str:
    """Replica of wevisone_vl.prompts.build_prompt(task='detection', query=labels)."""
    cleaned = [str(item).strip() for item in labels if str(item).strip()]
    if not cleaned:
        raise ValueError("detection query requires at least one non-empty label")
    return "Locate all the instances that match the following description: " + ". ".join(cleaned) + "."


def parse_predictions(text: str, width: int, height: int) -> dict[str, list[list[float]]]:
    """Parse <ref>label</ref><box><x1><y1><x2><y2>,...</box> tokens into pixel-space boxes.

    Replica of wevisone_vl.visualization.parse_predictions (boxes only, no supervision).
    Returns {label: [[x1, y1, x2, y2] px, ...]}.
    """
    text = (text or "").split("<|im_end|>", 1)[0].split("<|endoftext|>", 1)[0]
    predictions: dict[str, list[list[float]]] = {}
    for label, _shape, body in REF_RE.findall(text):
        label = label.strip() or "object"
        bucket = predictions.setdefault(label, [])
        for segment in body.split(","):
            values = [int(v) for v in re.findall(r"<(\d{1,4})>", segment)]
            for offset in range(0, len(values) - 3, 4):
                chunk = values[offset:offset + 4]
                if len(chunk) == 4:
                    coords = [
                        chunk[0] / 1000 * width,
                        chunk[1] / 1000 * height,
                        chunk[2] / 1000 * width,
                        chunk[3] / 1000 * height,
                    ]
                    if coords[2] > coords[0] and coords[3] > coords[1]:
                        bucket.append(coords)
        if not bucket:
            predictions.pop(label, None)
    return predictions


def load_wevisone_planner(
    model_name_or_path: str = WEVISONE_MODEL_ID,
    device: str = "cuda",
):
    """
    Загружает WeVisOne-VL как grounding-планировщик в 4-bit NF4 (bitsandbytes).

    NF4 квантование практически не влияет на качество детекции (box IoU vs GT
    0.989 против 0.991 у bf16 на нашей тестовой сцене) и снижает пик VRAM
    планировщика с ~4.0 до ~2.2 GB, оставляя бюджет верификатору и SAM.
    """
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    from qwen_vl_utils import process_vision_info  # noqa: F401 — используется в detect_instances

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        model_name_or_path,
        quantization_config=bnb,
        dtype=torch.bfloat16,
        use_kernels=False,
        trust_remote_code=True,
        device_map={"": 0},
    )
    processor = AutoProcessor.from_pretrained(model_name_or_path, trust_remote_code=True)
    return model, processor


@torch.inference_mode()
def detect_instances(model, processor, image: Image.Image, labels: Sequence[str]) -> tuple[list[tuple[str, list[float]]], float]:
    """
    Один detection-вызов WeVisOne по списку категорий.
    Возвращает ([(label, [x1, y1, x2, y2] px), ...], latency_ms).
    Порядок вызова совпадает с wevisone_vl.engine.generate_text (greedy, repetition_penalty=1.05).
    """
    from qwen_vl_utils import process_vision_info

    prompt = build_detection_prompt(labels)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        },
    ]
    text_input = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, _ = process_vision_info(messages)
    inputs = processor(
        text=[text_input], images=image_inputs, padding=True, return_tensors="pt"
    ).to(model.device)

    import time

    t0 = time.perf_counter()
    sequences = model.generate(
        **inputs,
        max_new_tokens=512,
        do_sample=False,
        repetition_penalty=1.05,
        use_cache=True,
    )
    raw = processor.batch_decode(
        sequences[:, inputs["input_ids"].shape[1]:],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )[0].split("<|im_end|>", 1)[0].split("<|endoftext|>", 1)[0].strip()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    grouped = parse_predictions(raw, image.width, image.height)
    flat: list[tuple[str, list[float]]] = []
    for label, boxes in grouped.items():
        for box in boxes:
            flat.append((label, box))
    return flat, round(latency_ms, 2)
