import sys
import types
import hashlib
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from huggingface_hub import hf_hub_download

# Windows compatibility shim: efficientvit imports triton_rms_norm at package init,
# which is unused by EfficientViT-SAM but requires Linux-only `triton`.
if "efficientvit.models.nn.triton_rms_norm" not in sys.modules:
    _shim = types.ModuleType("efficientvit.models.nn.triton_rms_norm")
    _shim.TritonRMSNorm2dFunc = None
    sys.modules["efficientvit.models.nn.triton_rms_norm"] = _shim

from efficientvit.sam_model_zoo import create_efficientvit_sam_model
from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor

# Строгое правило хранения весов в ./models внутри проекта
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAM_MODELS_DIR = PROJECT_ROOT / "models" / "efficientvit_sam"

MODEL_REGISTRY = {
    "efficientvit-sam-l0": "efficientvit_sam_l0.pt",
    "efficientvit-sam-l1": "efficientvit_sam_l1.pt",
    "efficientvit-sam-l2": "efficientvit_sam_l2.pt",
}

def ensure_sam_checkpoint(model_name: str = "efficientvit-sam-l0") -> Path:
    """Скачивает веса EfficientViT-SAM в локальную папку ./models/efficientvit_sam."""
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unsupported model: {model_name}. Choose from {list(MODEL_REGISTRY.keys())}")

    SAM_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    filename = MODEL_REGISTRY[model_name]
    local_path = SAM_MODELS_DIR / filename

    if not local_path.exists():
        print(f"[SAM Engine] Скачивание {filename} в {SAM_MODELS_DIR}...")
        downloaded = hf_hub_download(
            repo_id="mit-han-lab/efficientvit-sam",
            filename=filename,
            local_dir=str(SAM_MODELS_DIR),
        )
        local_path = Path(downloaded)

    return local_path

class CachedEfficientViTSAM:
    """
    Обертка над EfficientViT-SAM с кешированием промежуточных эмбеддингов изображения.
    Позволяет агенту выполнять многошаговую сегментацию без повторного прогона энкодера.
    """

    def __init__(
        self,
        model_name: str = "efficientvit-sam-l0",
        device: str = "cuda",
        enable_cache: bool = True,
    ):
        self.model_name = model_name
        self.device = device
        self.enable_cache = enable_cache

        ckpt_path = ensure_sam_checkpoint(model_name)
        sam_model = create_efficientvit_sam_model(
            name=model_name,
            pretrained=True,
            weight_url=str(ckpt_path),
        )
        self.sam_model = sam_model.to(device).eval()
        self.predictor = EfficientViTSamPredictor(self.sam_model)

        self.cached_image_hash: str | None = None
        self.cache_hits: int = 0
        self.cache_misses: int = 0

    @staticmethod
    def _hash_image(image_np: np.ndarray) -> str:
        hasher = hashlib.sha256()
        hasher.update(str(image_np.shape).encode("utf-8"))
        hasher.update(image_np.tobytes())
        return hasher.hexdigest()

    def reset_stats(self):
        self.cached_image_hash = None
        self.cache_hits = 0
        self.cache_misses = 0
        self.predictor.reset_image()

    @torch.inference_mode()
    def segment_box(
        self,
        image: Image.Image | np.ndarray,
        box_xyxy: list[float] | np.ndarray,
        multimask_output: bool = False,
    ) -> dict:
        """
        Выполняет сегментацию объекта по bounding box [x1, y1, x2, y2].
        При включенном кэше и совпадении хэша изображения пропускает тяжелый энкодер.
        """
        if isinstance(image, Image.Image):
            image_np = np.array(image.convert("RGB"))
        else:
            image_np = image

        img_hash = self._hash_image(image_np)

        if self.enable_cache and self.cached_image_hash == img_hash and self.predictor.is_image_set:
            self.cache_hits += 1
            cache_hit = True
        else:
            self.cache_misses += 1
            cache_hit = False
            self.predictor.set_image(image_np)
            self.cached_image_hash = img_hash if self.enable_cache else None

        box_np = np.array(box_xyxy, dtype=np.float32)
        masks, scores, _ = self.predictor.predict(
            box=box_np,
            multimask_output=multimask_output,
        )

        best_idx = int(np.argmax(scores))
        best_mask = masks[best_idx].astype(bool)
        area_px = int(best_mask.sum())
        area_ratio = area_px / float(image_np.shape[0] * image_np.shape[1])

        return {
            "mask": best_mask,
            "score": float(scores[best_idx]),
            "area_px": area_px,
            "area_ratio": round(area_ratio, 4),
            "cache_hit": cache_hit,
        }
