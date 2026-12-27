"""All settings in one place, so the scripts, the tests and (later) the dashboard share them."""
from dataclasses import dataclass, asdict


@dataclass
class Config:
    # --- segmentation -------------------------------------------------
    method: str = "watershed"      # "contours" (touching particles stay merged) | "watershed" (splits them)
    threshold: str = "otsu"        # "otsu" | "adaptive" (for uneven lighting)
    polarity: str = "auto"         # "auto" | "dark" | "light": colour of the particles
    blur_ksize: int = 5            # Gaussian blur window (odd number); 1 = no blur
    adaptive_block: int = 51       # adaptive threshold: neighbourhood size (odd)
    adaptive_c: int = 5            # adaptive threshold: margin
    open_iter: int = 1             # morphological opening passes (noise removal)
    split_ratio: float = 0.65      # watershed: seed = pixels >= ratio * the blob's own peak
    # --- filtering ----------------------------------------------------
    min_area_px: int = 30          # drop anything smaller than this
    max_area_frac: float = 0.5     # drop blobs larger than this fraction of the image
    exclude_border: bool = False   # drop particles touching the image edge
    # --- calibration --------------------------------------------------
    um_per_px: float = 1.0         # real size of one pixel
    unit: str = "px"               # "px" | "nm" | "um" | "mm"
    # --- speed --------------------------------------------------------
    max_side: int = 1600           # bigger images are shrunk to this many pixels on the long side

    def to_dict(self):
        return asdict(self)