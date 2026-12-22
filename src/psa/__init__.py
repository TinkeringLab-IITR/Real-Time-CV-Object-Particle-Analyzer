"""psa: Particle Size Analyzer.

Stage 1 exposes the image I/O helpers. Later stages add pre-processing,
segmentation and measurement modules.
"""

from .io import image_info, load_image, to_display_uint8, to_rgb

__all__ = ["load_image", "to_rgb", "to_display_uint8", "image_info"]
__version__ = "0.1.0"
