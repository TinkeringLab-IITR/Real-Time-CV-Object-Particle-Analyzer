# Stage 3 concepts: thresholding an image into a binary mask

Stage 2 cleaned the image. Stage 3 makes the first real decision of the pipeline: for every pixel, **is it particle or background?** The answer is stored in a *binary mask*, and every number the analyzer reports later is computed from that mask.

Code: `src/psa/segment.py`. Notebook: `notebooks/03_threshold.ipynb`.

## 1. What a binary mask is, and why everything depends on it

A **binary mask** is an image the same size as the original, with only two values:

| value | meaning |
|---|---|
| **255** | this pixel belongs to a particle (foreground) |
| **0** | background |

We store it as `uint8` with 0/255 rather than `bool` or 0/1 because you can save it as a PNG and look at it, and because OpenCV's contour, connected-component and morphology functions expect exactly that.

Later stages never look at the grey image again. They find the connected white blobs in the mask (each blob = one particle) and measure their area, diameter and shape. So any mistake in the mask becomes a measurement mistake:

| Mask error | What the analyzer then reports |
|---|---|
| Boundary 1 px too far out | Every particle too big. Diameter is about `sqrt(area)`, so for a 10 px particle the diameter becomes 12 px: **+20 % diameter, +44 % area**. For a 30 px particle the same 1 px is +7 %. Small particles suffer most. |
| Noise specks counted as foreground | Many fake tiny "particles": the D10 (small end of the size distribution) collapses. |
| Holes inside particles | Area too small, and the shape looks like a ring (bad circularity). |
| Two touching particles joined | One fake large particle instead of two medium ones: the D90 grows. (A later stage: watershed.) |
| Particle cut by the image edge | Measured too small (only part of it is visible). |

**The threshold decides where the edge is.** A real edge is blurred over a few pixels (the optics and the Stage 2 smoothing both do this). Pixels on that ramp are partly particle and partly background. A threshold halfway between the background and particle levels puts the edge where the true edge is. A threshold close to the background level makes every particle fatter, close to the particle level makes it thinner. That is why "a mask that looks fine" is not good enough for sizing: the notebook scores every mask against the exact answer key with **IoU** (intersection over union, `mask_iou`: 1.0 = identical).

## 2. Global thresholding

The simplest rule uses **one number T for the whole image**:

```
particle  if  pixel > T        (bright particles on a dark background)
```

This is OpenCV's `THRESH_BINARY`, and it is what `threshold(img, "manual", value=T)` does. It works when the **histogram** (count of pixels at each grey level) has two humps, one for background and one for particles, with a valley between them. T goes in the valley.

Picking T by hand is fine for one image, but it breaks for a batch: exposure changes a bit between images, and a T that was in the valley for image 1 is on the side of a hump for image 7. So we want T computed **from each image's own histogram**. Otsu and the triangle method are two recipes for that.

## 3. Otsu's method

### The idea

Try every possible T. Each one splits the pixels into two classes: class 0 (grey ≤ T) and class 1 (grey > T). A good split makes each class **tight** (pixels in it are similar) and the two classes **far apart**. Otsu (1979) picks the T that does this best.

### The maths

Let the histogram have levels `i = 0 … L−1`, with `n_i` pixels at level `i` and `N` pixels in total. Turn counts into probabilities `p_i = n_i / N`. For a split at T:

```
ω0 = Σ_{i≤T} p_i                ω1 = 1 − ω0                 (class weights: fraction of pixels)
μ0 = Σ_{i≤T} i·p_i / ω0         μ1 = Σ_{i>T} i·p_i / ω1      (class means)
μT = Σ_i i·p_i                                               (mean of the whole image)
```

Variance measures spread. The total variance of the image splits exactly into two parts:

```
σ_T²  =  σ_W²(T)  +  σ_B²(T)

σ_W² = ω0·σ0² + ω1·σ1²             within-class variance  (how spread each class is)
σ_B² = ω0·(μ0 − μT)² + ω1·(μ1 − μT)²  =  ω0·ω1·(μ0 − μ1)²   between-class variance (how far apart)
```

`σ_T²` does not depend on T (it is just the image's variance). So **making σ_W² as small as possible is the same as making σ_B² as large as possible**. Otsu's threshold is

```
T* = argmax_T  σ_B²(T)  =  argmax_T  ω0·ω1·(μ0 − μ1)²
```

Maximising σ_B² is the cheaper of the two, because it only needs class weights and means, not class variances. With running (cumulative) sums `ω0(T)` and `μ(T) = Σ_{i≤T} i·p_i` you get every T in one pass:

```
σ_B²(T) = (μT·ω0(T) − μ(T))² / (ω0(T)·(1 − ω0(T)))
```

That is exactly what `between_class_variance(hist)` computes with two `np.cumsum` calls. Note how the formula behaves: `(μ0 − μ1)²` rewards classes that are far apart, and `ω0·ω1` (largest when the classes are equal size) penalises splits that cut off just a few pixels.

### Worked example by hand

A tiny "image" of 20 pixels with 7 grey levels (0 = black … 6 = white). Background is levels 0–2, particles 5–6:

```
level i     0  1  2  3  4  5  6
count n_i   2  4  2  1  1  4  6      N = 20
```

Try **T = 3** (class 0 = levels 0..3, class 1 = levels 4..6):

```
n0 = 2+4+2+1 = 9            ω0 = 9/20  = 0.45
n1 = 1+4+6   = 11           ω1 = 11/20 = 0.55
μ0 = (0·2 + 1·4 + 2·2 + 3·1) / 9  = 11/9  = 1.222
μ1 = (4·1 + 5·4 + 6·6) / 11       = 60/11 = 5.455
σ_B² = 0.45 · 0.55 · (5.455 − 1.222)²  = 0.2475 · 17.91 = 4.433
```

The same for every T:

| T | n0 | n1 | μ0 | μ1 | σ_B² |
|---|---|---|---|---|---|
| 0 | 2 | 18 | 0.000 | 3.944 | 1.400 |
| 1 | 6 | 14 | 0.667 | 4.786 | 3.563 |
| 2 | 8 | 12 | 1.000 | 5.250 | 4.335 |
| **3** | **9** | **11** | **1.222** | **5.455** | **4.433** ← max |
| 4 | 10 | 10 | 1.500 | 5.600 | 4.203 |
| 5 | 14 | 6 | 2.500 | 6.000 | 2.573 |

(T = 6 puts every pixel in class 0, which is not a split, so σ_B² = 0.)

So **T\* = 3**: levels 0–3 are background, 4–6 are particle. Check with the decomposition: the image's total variance is `σ_T² = 353/20 − 3.55² = 5.048`, so at T = 3 the within-class variance is only `5.048 − 4.433 = 0.614`. Notice that T = 2, 3 and 4 score almost the same: the valley is flat, so the exact pick there matters little. The unit test `test_otsu_worked_example_from_the_notes` and the notebook both reproduce this table.

### When Otsu fails

* **One class is tiny.** If particles cover 1 % of the image, the `ω0·ω1` term favours splits that cut the large background hump in two, and T lands inside the background noise. In the notebook a noisy image with 6 particles gets T = 85 and an IoU of 0.03 (almost everything wrong). Denoising first (Stage 2) narrows the background hump and fixes it; the triangle method is the other fix.
* **The histogram has one hump, or three.** Otsu always returns *some* T, even when there is no valley. Always look at the histogram.
* **Uneven lighting.** The background in a bright corner can be brighter than a particle in a dark corner. Then the two humps overlap and no single T works (section 5).

## 4. The triangle method (skewed histograms)

Zack et al. (1977) designed it for images where the background makes one **big peak** and the objects make a **long, low tail**, the typical histogram of a few small particles, cells or nuclei on a large background.

Geometry, step by step:

1. Find the peak (the tallest bin) and the two ends of the histogram (first and last non-empty level, widened by one).
2. Pick the end **farther** from the peak; that is the side the tail is on.
3. Draw a straight line from the top of the peak to that end.
4. For every level between them, measure how far the histogram lies **below** the line. The level with the biggest gap is the "knee", where the steep side of the background peak ends and the flat tail begins.
5. OpenCV then moves T one level further into the tail. `psa` copies this exactly so both give the same number.

Tiny example, levels 0–9 (peak of 12 at level 2, tail to the right):

```
level      0   1   2   3   4   5   6   7   8   9
count      0   2  12   6   3   2   1   1   1   0
line           (from 12 at level 2 down to 0 at level 9: 12·(9−i)/7)
line height        12 10.3 8.6 6.9 5.1 3.4 1.7  0
gap (line − count)     4.3 5.6 4.9 4.1 2.4 0.7
```

The biggest gap is at level 4, so T = 4 + 1 = **5**: levels 6, 7, 8 are particle. (The vertical gap is used instead of the true perpendicular distance because, for one fixed line, the two are proportional.)

Strengths and limits:

* It ignores how many pixels are in the tail, so it works with 1 % of particles, where Otsu fails.
* Because T sits at the **foot of the background peak**, it includes more of each particle's blurred edge: masks come out a bit fat. Good for *finding* particles, slightly worse for *sizing* them. On a clean, balanced image Otsu wins (notebook: IoU 0.997 vs 0.856).
* The tail side is found automatically, so it works for bright *and* dark particles.

## 5. Adaptive (local) thresholding

### Why

Global methods assume "particle" means the same grey level everywhere. With vignetting or a lamp to one side, a particle in a dark corner can be darker than background in the bright centre. Then the problem is not *which* T, it is that **no single T exists**. The fix is a threshold that changes across the image: compare each pixel with **its own neighbourhood**.

### How

For each pixel, take a `block_size` × `block_size` window around it and compute its local mean `m(x, y)`. Then

```
bright particles:  particle if  pixel > m(x, y) + C
dark particles:    particle if  pixel ≤ m(x, y) − C      (invert=True)
```

`local_threshold_map()` returns that surface `T(x, y)` so you can plot it.

* **Mean** (`adaptive_method="mean"`): every pixel in the window counts the same (a box filter).
* **Gaussian** (`adaptive_method="gaussian"`, default): a Gaussian-weighted mean, so nearer pixels count more. The surface is smoother and has fewer blocky artefacts; it is usually the better choice.

### The two parameters

**`block_size`** (odd, in pixels): how big "local" is.

* Too small (smaller than a particle): inside a big particle, the window sees only particle, so the local mean *is* the particle level and the centre is not "brighter than its surroundings". Big particles turn into **hollow rings**. The notebook shows IoU dropping from 0.97 to about 0.3.
* Too big: the window spans the lighting change again and you are back to a global threshold.
* Rule of thumb: **2–3× the largest particle diameter**, and smaller than the distance over which the lighting changes noticeably.

**`C`** (image units, e.g. grey levels): how much a pixel must stand out from its neighbourhood.

* `C = 0` means "brighter than average", and in a flat background half the pixels are brighter than average because of noise. Background turns into speckle.
* Bigger C removes speckle but also eats faint particle edges.
* Rule of thumb: a few times the background noise standard deviation, and well below the particle–background contrast. Default: 2 % of the range (5 for `uint8`).

**Sign convention.** In `cv2.adaptiveThreshold` the rule is `pixel > mean − C`, so for bright particles you must pass a *negative* C. That surprises everyone once. In `psa`, C always means "stands out by more than C" in the direction set by `invert`, so a **larger C is always stricter**. For `uint8` our mask matches OpenCV's (exactly for `"mean"`, on all but about 0.1 % of pixels for `"gaussian"`).

### When you need it, and when you don't

* Use it when the lighting varies across the image *and* you cannot flatten it first (Stage 2 `correct_background`), for example a live webcam where the light keeps changing.
* Its weakness: in a crowded image the local mean is pulled up by the particles themselves, and every pixel needs a well-chosen C. In the notebook, **background correction followed by Otsu** beats adaptive on the shaded image (IoU 0.986 vs 0.971). Flatten-then-global is usually the more accurate route; adaptive is the quick, robust one.

## 6. Polarity: dark on light vs light on dark

| Image type | Particles are | Use |
|---|---|---|
| Fluorescence, dark-field, our synthetic images | brighter than background | `invert=False` (default) |
| Bright-field microscope, powder on white paper, coins on a light table | darker than background | `invert=True` |

The thresholds themselves (Otsu, triangle, manual) do not depend on polarity; only the comparison flips (`> T` vs `≤ T`). So one flag covers it, and the mask always comes out as **particles = 255**, which is what every later stage expects.

If you forget the flag on dark particles, the whole background becomes one giant "particle" with holes: the IoU drops to almost 0, and the particle count is 1. `guess_invert(img)` uses a rule of thumb, *the background is the larger class*: split with Otsu, and if most pixels are on the bright side the particles are dark. It fails when particles cover more than half the image, so check it once per series of images rather than trusting it blindly.

## 7. Failure cases

### Transparent crystals (and bubbles, vesicles)

A transparent particle bends light at its edge but lets it through in the middle. It shows up as a **dark (or bright) rim with a centre about as grey as the background**. Any threshold picks up the rim only, so the mask is a ring: area far too small.

* `fill_holes(mask)` fills background regions that are completely enclosed by particle pixels. It rescues closed rings. It cannot rescue a rim with a gap (the "hole" then leaks to the outside), so a small morphological closing (next stage) is often run first.
* Better fixes are optical: darker field, crossed polarisers for crystals, slight defocus to make the rim continuous.

### Halos

Phase-contrast microscopes and over-sharpened images put a **bright halo around dark particles** (or a dark one around bright ones). The halo is another class in the histogram that sits on the *other* side of the background:

* With the right polarity, the halo is simply background-ish and usually harmless.
* With the wrong polarity the background *and* the halo become "particle". With a threshold that lands in the valley between background and halo, only the halo rings are picked up; filling them gives particle + halo, so every particle is measured too big (the notebook shows both).
* Blur-based background correction (Stage 2 `method="blur"`) can *create* halos around large particles. Prefer `method="opening"`.
* Halos also bias Otsu, since they add pixels on one side of the background hump. Check the histogram: a third small hump is the giveaway.

### Particles touching the image border

A particle cut by the frame is measured smaller than it is, and big particles are more likely to be cut. Keeping them biases the size distribution toward small sizes.

* `clear_border(mask)` removes every particle that touches the edge (or comes within `buffer` pixels of it).
* That in turn slightly under-counts big particles (they hit the border more often). For accurate statistics there are corrections (the Miles–Lantuéjoul "guard frame" weighting), which we will look at in the measurement stage. For now: drop them, and image enough fields.

### Others to keep in mind

* **Touching or overlapping particles** form one blob. Thresholding cannot separate them; that is the watershed's job later.
* **Glare** from Stage 2 is saturated (255) and passes any threshold. Remove it after segmentation with size/shape filters.
* **Very low contrast**: if the two humps overlap even after Stage 2, no threshold separates them. Improve the lighting.

## 8. Choosing a method

| Situation | Start with |
|---|---|
| Even lighting, particles cover 5–60 % of the image | `otsu` |
| Few, small particles (histogram = one peak + tail) | `triangle` (or denoise harder and use `otsu`) |
| Uneven lighting you can flatten | Stage 2 `correct_background`, then `otsu` |
| Uneven or changing lighting you can't flatten (live camera) | `adaptive`, block 2–3× the largest particle |
| A fixed, calibrated setup where you know the levels | `manual` |
| Dark particles on light background | any of the above with `invert=True` |

## 9. API summary

```python
from psa.segment import threshold, fill_holes, clear_border, guess_invert, mask_iou

mask, t = threshold(img)                                     # Otsu, bright particles
mask, t = threshold(img, "triangle", invert=True)            # dark particles, skewed histogram
mask, _ = threshold(img, "adaptive", block_size=101, C=10, adaptive_method="gaussian")
mask, t = threshold(img, "manual", value=120)

mask = fill_holes(mask)        # rings -> filled discs
mask = clear_border(mask)      # drop particles cut by the frame
```

* `threshold(img, method, invert=False, **params) -> (mask, T or None)`; mask is `uint8` 0/255, T is in image units (None for adaptive).
* `otsu_threshold(img)`, `triangle_threshold(img)`: just the number. Exactly equal to OpenCV's for `uint8`; also work on `uint16` and float.
* `between_class_variance(hist)`: Otsu's σ_B² for every split (for plots and for the worked example).
* `local_threshold_map(img, block_size, C, adaptive_method, invert)`: the adaptive threshold surface.
* `guess_invert(img)`, `fill_holes(mask)`, `clear_border(mask, buffer=0)`, `mask_iou(a, b)`.

## References

* N. Otsu, "A threshold selection method from gray-level histograms", *IEEE Trans. Systems, Man, and Cybernetics* 9(1), 1979.
* G. W. Zack, W. E. Rogers, S. A. Latt, "Automatic measurement of sister chromatid exchange frequency", *J. Histochem. Cytochem.* 25(7), 1977 (the triangle method).
* OpenCV tutorial "Image Thresholding" (`cv2.threshold`, `cv2.adaptiveThreshold`).
