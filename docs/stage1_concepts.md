# Stage 1 concepts: what an image really is

## 1. Pixels, NumPy arrays, shape and dtype

A digital image is a grid of numbers. Each cell of the grid is a **pixel**, and each number says how bright that pixel is. In Python we hold that grid in a **NumPy array**, so everything you know about arrays (slicing, `.mean()`, boolean masks) works on images.

| Kind | Shape | Example |
|---|---|---|
| Grayscale | `(H, W)` | `(512, 512)`: 512 rows, 512 columns, one number per pixel |
| Colour | `(H, W, C)` | `(480, 640, 3)`: 3 numbers per pixel (one per colour channel) |
| Colour + transparency | `(H, W, 4)` | PNG with an alpha channel |

Key points:

- **Rows first.** `img[y, x]`, not `img[x, y]`. `img.shape[0]` is the height. This trips everyone once; OpenCV *drawing* functions such as `cv2.circle(img, (x, y), ...)` take `(x, y)`, while array indexing takes `[y, x]`.
- **dtype** is the type of each number:
  - `uint8`: unsigned 8-bit integer, values **0..255**. The normal format for photos, PNG and JPEG.
  - `uint16`: values **0..65535**. Scientific cameras and microscope TIFFs.
  - `float32` / `float64`: any real number. By convention images in float are scaled to **0.0..1.0**.
- **Integer overflow.** `np.uint8(250) + 10` gives `4`, not `260`, because it wraps around. Before doing maths (subtracting backgrounds, averaging), convert: `img.astype(np.float32)`.
- **Mixing conventions.** A float image with values 0..255 will look white in matplotlib (which expects 0..1 for floats). Always know which range you are in; `image_info()` tells you.

## 2. BGR vs RGB, and the classic bug

Colour pixels store three channels. **OpenCV stores them as B, G, R**; almost everything else (matplotlib, PIL, scikit-image, the web) uses **R, G, B**.

Why? Historical: when OpenCV started (Intel, ~1999), BGR was the common byte order in camera drivers and Windows bitmaps (BMP), so OpenCV adopted it and kept it for compatibility.

**The classic bug:** `img = cv2.imread("photo.jpg")` then `plt.imshow(img)`. Red and blue swap: skin looks blue, sky looks orange. Nothing crashes, so it can go unnoticed into a report.

**Rule for this project:** inside the code every colour image is BGR (because all processing uses OpenCV). Convert with `to_rgb(img)` only at the moment you display or hand the image to an RGB library. Grayscale images have no channel order, so they are immune, which is one reason particle analysis usually works in grayscale.

## 3. Bit depth: 8-bit vs 16-bit microscope TIFFs

**Bit depth** is how many bits store one channel value. 8 bits give 2^8 = 256 grey levels; 16 bits give 65,536. Many microscope cameras capture 10, 12 or 14 bits and save them in a 16-bit container (so a 12-bit camera's maximum is 4095, not 65535; an image can look very dark at first for that reason).

Why it matters for particles:

- **Faint particles and edges.** Size is measured at the particle edge, where intensity ramps from background to particle. More grey levels in that ramp means a more precise threshold and a more accurate diameter. In the notebook, the darkest 20% of the synthetic 16-bit image holds ~4,400 distinct levels; squashed to 8-bit it holds ~29.
- **Dynamic range.** A single image can contain a bright big particle and dim small ones. 8-bit forces you to saturate the bright one or lose the dim ones.
- **Silent conversion is the danger.** `cv2.imread(path)` with no flag converts to 8-bit 3-channel BGR. Your measurements then run on degraded data with no warning. `load_image` uses `cv2.IMREAD_UNCHANGED` to keep the original depth.
- **Display vs measurement.** To *look* at a 16-bit image, stretch it to 8-bit (`to_display_uint8`). To *measure*, always use the original array.

## 4. Python packages and the `src/` layout

A **package** is a folder of `.py` files with an `__init__.py`, which you import by name (`import psa`). A `pyproject.toml` describes it, so `pip install -e .` installs it in "editable" mode: Python imports straight from your folder, and edits show up without reinstalling.

The **src layout** puts the package one level down, in `src/psa/`, instead of at the repo root.

Why it helps:

- **Tests test what users get.** With the package at the root, `import psa` might pick up the local folder by accident (because the current directory is on `sys.path`), hiding packaging mistakes like a forgotten file. With `src/`, the import only works if the package is properly installed.
- **Colab-friendly.** In Colab you `git clone` then `pip install -e .`, and every notebook can `from psa.io import load_image`, wherever the notebook lives. No more copy-pasting functions into cells or `sys.path` hacks scattered around.
- **Notebooks stay thin.** Logic lives in tested modules; notebooks only call them and show results. When you fix a bug in `io.py`, every notebook gets the fix.
- **Clear separation.** `src/` = code you ship; `tests/`, `notebooks/`, `scripts/`, `data/` = everything else.
