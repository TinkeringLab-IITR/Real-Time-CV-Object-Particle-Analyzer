"""psa: Particle Size Analyzer.

Stage 1: image I/O helpers (psa.io). Stage 2: pre-processing (psa.preprocess).
Later stages add segmentation and measurement modules.
"""

from .io import image_info, load_image, to_display_uint8, to_rgb

__all__ = ["load_image", "to_rgb", "to_display_uint8", "image_info"]
__version__ = "0.2.0"
