import numpy as np

from faceswapx import settings
from faceswapx.filtering.detectors.nudity import is_nude
from faceswapx.filtering.detectors.safety import is_gore_or_unsafe


def is_nsfw(
    image: np.ndarray,
    nudenet_threshold: float = 0.8,
    safety_threshold: float = 0.5,
    *,
    input_is_bgr: bool = True,
) -> bool:
    if not settings.BLOCK_NSFW:
        return False

    if is_nude(image, threshold=nudenet_threshold):
        return True

    return is_gore_or_unsafe(
        image,
        threshold=safety_threshold,
        block_nsfw=False,  # ignore NSFW since the model is too sensitive
        input_is_bgr=input_is_bgr,
    )
