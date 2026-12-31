"""psa: Particle Size Analyzer.

Stage 1: image I/O helpers (psa.io). Stage 2: pre-processing (psa.preprocess).
Stage 3: thresholding into a binary mask (psa.segment).
Stage 4: morphological clean-up of the mask (psa.segment.refine_mask).
Stage 5: particles, contours and areas (psa.measure), overlays (psa.visualize),
and the one-call pipeline (psa.pipeline.analyze_image).
Later stages add mask clean-up, watershed and measurement modules.
"""

from .io import image_info, load_image, to_display_uint8, to_rgb

__all__ = ["load_image", "to_rgb", "to_display_uint8", "image_info"]
__version__ = "0.5.0"
