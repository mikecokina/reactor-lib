[![GitHub version](https://img.shields.io/badge/version-0.1.dev0-yellow.svg)](https://github.com/mikecokina/reactor-lib)
[![Licence GPLv3](https://img.shields.io/badge/license-GNU/GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0.html)
[![Python version](https://img.shields.io/badge/python-3.10|3.11-orange.svg)](https://www.python.org/doc/versions/)
[![OS](https://img.shields.io/badge/os-Linux-magenta.svg)](https://www.gnu.org/gnu/linux-and-gnu.html)


# <img src="assets/logo_teal.svg" width="150" align="middle"> FaceSwap-X

FaceSwap-X is a powerful Python library for face swapping, face enhancement, and image upscaling. It provides both a code-based API and a user-friendly UI built with Gradio for easy interaction.

### ✨ Features 

- Face Swapping

    - Swap faces in images and videos.
    - Supports `Inswapper` and `ReSwapper` for high-quality results.

- Face Enhancement

    - Enhance entire cropped face images or just the face region.
    - Uses BiSeNet or BiRefNet for accurate face segmentation.
    - Models:
      - CodeFormer
      - GFPGAN

- Image Upscaling
    - Improve image quality with Real-ESRGAN or SwinIR.
    
- Flexible Usage

    - Use via Python code for automation.
    - Use via Gradio UI for an intuitive experience.

## Licence

- All repo code is published under GPLv3 Licence
- When using `FaceSwapper.inswapper_<128|256|512>` setting, please follow these  [licence conditions](https://github.com/deepinsight/insightface?tab=readme-ov-file#license).
- If you are using any ReSwapper models, please follow these [licence conditions](https://github.com/somanchiu/ReSwapper)

## Acknowledgement
- *sd-webui-reactor*: https://github.com/Gourieff/sd-webui-reactor
- *inswapper*: https://github.com/haofanwang/inswapper
- *ReSwapper*: https://github.com/somanchiu/ReSwapper
- *BiRefNet*: https://github.com/ZhengPeng7/BiRefNet
- *RealESRGAN*: https://github.com/xinntao/Real-ESRGAN
- *SwinIR*: https://github.com/JingyunLiang/SwinIR
- *CodeFormer*: https://github.com/sczhou/CodeFormer
- *GFPGAN*: https://github.com/TencentARC/GFPGAN

## Examples

### InSwapper
| Target                      | Source                      | InSwapper 128 (native)             | InSwapper 256 (pixel-shifting)     | InSwapper 512 (pixel-shifting)     | 
|-----------------------------|-----------------------------|------------------------------------|------------------------------------|------------------------------------|
| ![image](assets/target.jpg) | ![image](assets/source.jpg) | ![image](assets/inswapper_128.jpg) | ![image](assets/inswapper_256.jpg) | ![image](assets/inswapper_512.jpg) |

### ReSwapper
| Target                      | Source                      | ReSwapper 128 (native)          | ReSwapper 256_1567500 (native)             | 
|-----------------------------|-----------------------------|---------------------------------|--------------------------------------------|
| ![image](assets/target.jpg) | ![image](assets/source.jpg) | ![image](assets/reswapper_128.jpg) | ![image](assets/reswapper_256_1567500.jpg) |

### CodeFormer

| InSwapper 128 (native)             | CodeFormer (full restoration)        | CodeFormer (face only restoration)   | 
|------------------------------------|--------------------------------------|--------------------------------------|
| ![image](assets/inswapper_128.jpg) | ![image](assets/codeformer_full.jpg) | ![image](assets/codeformer_face.jpg) |

## Install

`pip install git+https://github.com/mikecokina/reactor-lib.git@master`

### Video editing

For video editing is recommended to install 

```
sudo apt update
sudo apt install libavcodec-dev libavformat-dev libswscale-dev ffmpeg
```

or packages related to your OS

### onnxruntime for CUDA 12.X
pip install --pre --index-url https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/ORT-Nightly/pypi/simple/ onnxruntime-gpu

## Example for single image

### User Interface

A simple image-to-image swap interface is provided in the file `ui/img2img.py`.
A simple image-to-video swap interface is provided in the file `ui/img2vid.py`.
Run it as a Python script. First, install `gradio==5.47.2`.

> __NOTE__: If you see `Waiting for file(s) to finish uploading, please retry.` when reuploading an image, you can ignore it — this is just an annoying Gradio bug.

Example: run from console with command:

```shell
PYTHONPATH="<path/to/src>" python img2img.py 
```

### Code

```python
from faceswapx import (
  settings, swap, DetectionOptions, EnhancementOptions,
  FaceBlurOptions, FaceEnhancementOptions, FaceSwapper, FaceMasker
)


def main():
  settings.configure(**{
    'DEVICE': 'CUDA',
    # "MODELS_PATH": "/absolute/path/to/models/directory",
    "FACE_SWAPPER": FaceSwapper.reswapper_256_1567500,
    "FACE_MASKER": FaceMasker.birefnet_large
  })

  enhancement_options = EnhancementOptions(
    face_enhancement_options=FaceEnhancementOptions(
      do_enhancement=True,
      enhance_target=False,
      restorer_visibility=1.0,
      restorer_weight=0.5,
      restore_face_only=False,
      # Face enhancer detection options for BiseNet
      face_detection_options=DetectionOptions(
        det_thresh=0.25,
        det_maxnum=0
      )
    )
  )
  # Face swapper detection options
  detection_options = DetectionOptions(det_thresh=0.65, det_maxnum=0)
  face_blur_options = FaceBlurOptions(
    do_face_blur=False,
    do_video_noise=False,
    blur_radius=2,
    blur_strength=0.2,
    noise_pixel_size=1
  )

  result_image, n_swapped = swap(
    source_image="/absolute/path/to/source/image.<ext>",
    target_image="/absolute/path/to/target/image.<ext>",
    target_faces_index=[0],
    source_faces_index=[0],
    enhancement_options=enhancement_options,
    detection_options=detection_options,
    face_blur_options=face_blur_options
  )


if __name__ == "__main__":
  main()
```


## Example for batch processing from single source image

```python
from faceswapx import settings, swap, DetectionOptions, EnhancementOptions, FaceBlurOptions, FaceEnhancementOptions


def main():
  settings.configure(**{
    'DEVICE': 'CUDA',
  })

  enhancement_options = EnhancementOptions(
    face_enhancement_options=FaceEnhancementOptions(
      do_enhancement=True,
      enhance_target=False,
      restorer_visibility=1.0,
      restorer_weight=0.5,
      restore_face_only=False,
      # Face enhancer detection options for face masking 
      face_detection_options=DetectionOptions(
        det_thresh=0.25,
        det_maxnum=0
      )
    )
  )
  detection_options = DetectionOptions(det_thresh=0.65, det_maxnum=0)
  face_blur_options = FaceBlurOptions(
    do_face_blur=False,
    do_video_noise=False,
    blur_radius=2,
    blur_strength=0.2,
    noise_pixel_size=1
  )

  _, n_swapped = swap(
    source_image="/absolute/path/to/source/image.<ext>",
    target_faces_index=[0],
    source_faces_index=[0],
    input_directory="/absolute/path/to/target/images",
    output_directory="/absolute/path/to/store/results",
    enhancement_options=enhancement_options,
    detection_options=detection_options,
    face_blur_options=face_blur_options,
    face_mask_correction=True,
    face_mask_correction_size=10,
    skip_if_exists=False,
    progressbar=False,
  )


if __name__ == '__main__':
  main()
```

## Example of video processing

```python
from faceswapx import (
  settings, DetectionOptions, EnhancementOptions,
  FaceBlurOptions, FaceEnhancementOptions, video_swap
)


def main():
  settings.configure(**{
    'DEVICE': 'CUDA',
  })

  enhancement_options = EnhancementOptions(
    face_enhancement_options=FaceEnhancementOptions(
      do_enhancement=True,
      enhance_target=False,
      restorer_visibility=0.5,
      restorer_weight=0.5,
      restore_face_only=True,
      face_detection_options=DetectionOptions(
        det_thresh=0.25,
        det_maxnum=0
      )
    ),
  )
  detection_options = DetectionOptions(det_thresh=0.65, det_maxnum=0)
  face_blur_options = FaceBlurOptions(
    do_face_blur=False,
    do_video_noise=False,
    blur_radius=2,
    blur_strength=0.2,
    noise_pixel_size=1
  )

  video_swap(
    source_image="</path/to/image.ext>",
    target_video="</path/to/video.mp4>",
    source_faces_index=[0],
    target_faces_index=[0],
    output_directory="/absolute/path/to/store/results",
    enhancement_options=enhancement_options,
    detection_options=detection_options,
    face_blur_options=face_blur_options,
    progressbar=True,
    face_mask_correction_size=10,
    high_quality=False,
    keep_frames=False,
    desired_fps=25.0
  )


if __name__ == '__main__':
  main()
```
    
## Example for CodeFormer (solves issues with hair - enhances face only if needed!)

```python
import PIL.Image
from faceswapx import EnhancementOptions, DetectionOptions, enhance_face, settings, FaceEnhancementOptions


def main():
  settings.configure(**{
    'DEVICE': 'CUDA',
  })

  image = PIL.Image.open("</path/to/image.ext>")
  enhancement_options = EnhancementOptions(
    face_enhancement_options=FaceEnhancementOptions(
      do_enhancement=True,
      restorer_visibility=1.0,
      restorer_weight=0.5,
      restore_face_only=True,  # this does the job
      face_detection_options=DetectionOptions(
        det_thresh=0.25,
        det_maxnum=0
      )  # this plays role in face mask detection
    )
  )
  result = enhance_face(image, enhancement_options)


if __name__ == '__main__':
  main()
```

Models are downloaded automatically. Approximately 1.5 GB of free space is required.

## Example of image upscalers

```python
import PIL.Image
from faceswapx import settings, ImageUpscalerOptions
from faceswapx.upscalers import (
    UpscalerNone, UpscalerLanczos, UpscalerNearest,
    UpscalerRealESRGAN, UpscalerSwinIRSmall, UpscalerSwinIRLarge
)

settings.configure(**{
    "DEVICE": "cuda"
})


def main():
    # For RealESRGAN scale 2 or 4 is accepted
    # For SwinIR any scale is accepted, but 4 is actually used
    options = ImageUpscalerOptions(scale=4, tile=32, tile_pad=32)
    image = PIL.Image.open("</path/to/image.ext>")

    # processor = UpscalerNone(options)
    # processor = UpscalerLanczos(options)
    # processor = UpscalerNearest(options)
    # processor = UpscalerRealESRGAN(options)
    # processor = UpscalerSwinIRLarge(options)

    processor = UpscalerSwinIRSmall(options)
    result = processor.upscale(image)


if __name__ == '__main__':
    main()
```


# Disclaimer
This software is provided for ethical and lawful use only. It is intended primarily for creative, educational, and entertainment purposes, such as animation, artistic projects, or authorized media production.

- No Endorsement of Misuse

I as developer do not endorse or support the use of this software for unethical or illegal activities, including but not limited to creating deceptive content, infringing on personal privacy, or disseminating false or harmful information.

- Respect for Rights and Consent

Please ensure you have obtained all necessary consents from individuals appearing in any content you create or modify using this software. Unauthorized use of someone’s likeness may infringe on personal rights and violate local laws or regulations.

- Compliance with Local Laws

Users of this software assume full responsibility for understanding and complying with all applicable laws and regulations in their jurisdiction. Any misuse of the software is solely the responsibility of the user.

- Content Filtering

The software includes an NSFW filter that is enabled by default. Additional safeguards against abusive use are under development and are not yet fully implemented. Users must not circumvent available safeguards and are responsible for their use of the software. To the extent permitted by applicable law, the developer(s) disclaim liability arising from users' circumvention of safeguards or misuse of the software.

- No Liability

The developer(s) will not be held liable for any damages, claims, or legal actions arising from the misuse of this software. By using this software, you agree to indemnify and hold harmless the developer(s) from any resulting liability.

- Educational and Demonstration Purposes

This software, including its source code and any related documentation, is provided for demonstration, research, and educational purposes. It is not intended to enable malicious activities or to violate anyone’s rights.
By using or modifying this software, you acknowledge that you have read and understood this disclaimer and agree to use the software in a manner that respects the rights, privacy, and dignity of others.