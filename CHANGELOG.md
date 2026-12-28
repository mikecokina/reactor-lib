# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Image upscaling with RealESRGAN x2 and x4, SwinIR Real x4, and SwinIR Real Large x4.
- Image-to-image face swapping:
  - One source face to multiple targets or a single target.
  - Multiple source faces to multiple targets using index mapping.
  - Bulk swapping from one source image to images in a target directory.
  - Support for `.jpg`, `.jpeg`, and `.png` files.
- Image-to-video face swapping.
- Face enhancement for swapped faces with CodeFormer or GFPGAN.
- Face-only enhancement using segmentation with BiSeNet or BiRefNet.
- Face swapping with InSwapper 128 and ReSwapper 128 and 256.
