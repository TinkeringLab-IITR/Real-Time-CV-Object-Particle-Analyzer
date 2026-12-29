"""Session 8: use the package. 07_measure.py needed far more code for the same job."""
import sys
import pathlib

import cv2

from particle_analyzer import Config, analyze

path = sys.argv[1] if len(sys.argv) > 1 else "samples/02_touching_overlapping.png"
um_per_px = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0

img = cv2.imread(path)
if img is None:
    raise SystemExit(f"Could not read {path}")

cfg = Config(um_per_px=um_per_px, unit="um" if um_per_px != 1.0 else "px")
result = analyze(img, cfg)

print(f"blobs (plain contours would count): {result.n_blobs}")
print(f"particles after watershed:          {len(result.table)}   (split {result.n_split} extra)")
print(result.table.head(5).to_string(index=False))

out = pathlib.Path("results")
out.mkdir(exist_ok=True)
result.table.to_csv(out / "08_particles.csv", index=False)
cv2.imwrite(str(out / "08_overlay.png"), result.overlay)
cv2.imshow("result", result.overlay)
cv2.waitKey(0)
cv2.destroyAllWindows()