from pathlib import Path
from urllib.request import urlretrieve

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

from faceswapx.conf.settings import settings
from faceswapx.shared import SingletonBase, SharedModelKeyMixin


def _resolve_model_path() -> Path:
    model_dir = Path(settings.IMAGE_SAFETY_MODEL_DIR)
    model_dir.mkdir(parents=True, exist_ok=True)
    local_path = model_dir / settings.IMAGE_SAFETY_MODEL_DOWNLOAD_NAME

    if not local_path.is_file():
        tmp_path = local_path.with_suffix(local_path.suffix + ".part")
        urlretrieve(settings.IMAGE_SAFETY_MODEL_URL, tmp_path)
        tmp_path.replace(local_path)

    return local_path


def prepare_image_for_classifier(
    image: np.ndarray | Image.Image,
    *,
    input_is_bgr: bool = True,
) -> np.ndarray:
    """
    Converts an input image (defaulting to BGR NumPy array at original resolution)
    into the NCHW float32 RGB 224x224 tensor expected by the ONNX classifier.
    """
    if isinstance(image, Image.Image):
        rgb_image = image.convert("RGB")
    else:
        arr = np.asarray(image)
        if arr.ndim == 2:
            rgb_arr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_GRAY2RGB)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            code = cv2.COLOR_BGRA2RGB if input_is_bgr else cv2.COLOR_RGBA2RGB
            rgb_arr = cv2.cvtColor(arr.astype(np.uint8), code)
        elif arr.ndim == 3 and arr.shape[2] == 3:
            arr_u8 = arr.astype(np.uint8) if arr.dtype != np.uint8 else arr
            rgb_arr = cv2.cvtColor(arr_u8, cv2.COLOR_BGR2RGB) if input_is_bgr else arr_u8
        else:
            raise ValueError(f"Unsupported image shape for classifier: {arr.shape}")
        rgb_image = Image.fromarray(rgb_arr)

    resized = rgb_image.resize((224, 224), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32).transpose(2, 0, 1)[np.newaxis]


class ImageSafetyClassifierCache(SingletonBase, SharedModelKeyMixin):
    """Lazy-loads the ONNX image-safety-classifier model based on settings."""

    def get_model(self) -> ort.InferenceSession:
        instance = self._instances.get(self.__class__)
        model = getattr(instance, "model", None)
        if model is None:
            model_path = _resolve_model_path()
            providers = getattr(settings, "PROVIDERS", ["CPUExecutionProvider"])
            instance.model = ort.InferenceSession(str(model_path), providers=providers)
        return instance.model


image_safety_cache = ImageSafetyClassifierCache()

# Class order must match the model output
SAFETY_CLASSES = ["NSFL", "NSFW", "SFW"]
BLOCKED_CLASSES = ["NSFL", "NSFW"]


class GoreOrSafetyDetectedError(Exception):
    pass


def is_gore_or_unsafe(
    image: np.ndarray | Image.Image,
    threshold: float = 0.5,
    block_nsfw: bool = False,
    *,
    input_is_bgr: bool = True,
) -> bool:
    """
    Returns True if the model predicts NSFL or NSFW with probability >= threshold.
    """
    sess = image_safety_cache.get_model()
    pixels = prepare_image_for_classifier(image, input_is_bgr=input_is_bgr)

    input_name = sess.get_inputs()[0].name
    probs = sess.run(None, {input_name: pixels})[0][0]
    prob_map = dict(zip(SAFETY_CLASSES, probs))

    blocked = set(BLOCKED_CLASSES)
    if block_nsfw:
        blocked.add("NSFW")

    return any(prob_map[c] >= threshold for c in blocked)


__all__ = [
    "GoreOrSafetyDetectedError",
    "ImageSafetyClassifierCache",
    "SAFETY_CLASSES",
    "BLOCKED_CLASSES",
    "image_safety_cache",
    "prepare_image_for_classifier",
    "is_gore_or_unsafe",
]
