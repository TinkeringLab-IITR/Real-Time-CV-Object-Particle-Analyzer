# Stage 5 concepts: contours, counting and area

Stages 1–4 produced a clean binary mask. A mask is still only pixels: it does not know that *these* 500 white pixels are one particle and *those* 300 another. Stage 5 turns the mask into a list of **particles**, numbers them, outlines them and takes the first measurements: area, perimeter, position. From here on the analyzer's output is a table with one row per particle.

Code: `src/psa/measure.py`, `src/psa/visualize.py`, `src/psa/pipeline.py`. Notebook: `notebooks/05_contours.ipynb`.

## 1. What this stage solves

| Question | Needs |
|---|---|
| How many particles? | separate the white pixels into groups, one per particle |
| How big is each one? | count each group's pixels, or measure its outline |
| Where is it, which one is it in the picture? | a position and an id that the overlay and the table share |

Without this stage you can only report "the image is 12 % particle", which says nothing about the size distribution.

## 2. Connected components and labelled images

### Neighbours: 4 or 8

Two particle pixels belong to the same particle if you can walk from one to the other through particle pixels. What counts as a step?

```
4-connectivity      8-connectivity
  . N .               N N N
  N P N               N P N
  . N .               N N N
```

Example (`1` = particle):

```
1 . . . . . . .
. 1 . . . 1 1 1
. . 1 . 1 . . .
```

* 4-connected: 5 particles (the three diagonal pixels are separate, the lone pixel next to the block is separate).
* 8-connected: 2 particles (a diagonal line and a block).

`psa` uses **8** by default: a thin particle drawn at an angle has pixels that touch only at corners, and it must stay one particle. The price: two separate particles that touch at a single corner pixel merge. Stage 4's opening usually cuts such one-pixel contacts.

**The connectivity paradox.** If both particles *and* background were 8-connected, a closed diagonal ring of particle pixels would have its inside "leak" through the diagonal gaps to the outside, so the ring would both enclose and not enclose its centre. The fix used everywhere (and by OpenCV's contour tracing): 8-connectivity for the foreground, 4 for the background.

### The algorithm in two sentences

Scan the image row by row; give each particle pixel the smallest label of its already-visited neighbours, or a new label if it has none, and note every time two different labels meet. A second pass replaces every label by the smallest label it is equivalent to (a "union–find" structure). OpenCV's `connectedComponents` does this in one pass over the image with a smarter block-based variant (Grana's BBDT / Spaghetti algorithms).

### The label map

The output is a **label map**: an `int32` image of the same size where

* 0 = background,
* k = every pixel of particle k.

Why it is worth keeping:

* **areas and centroids for free**: `np.bincount(labels.ravel())` is the pixel area of every particle at once;
* **overlays**: colour each label, or highlight the particle a user clicks on in the web app (Stage 8);
* **watershed** (Stage 9) produces a label map directly, because touching particles share no background between them, so a mask cannot represent them.

## 3. Contours

A **contour** is a particle's outline: the ordered list of the centres of its boundary pixels, as `(x, y)` points. OpenCV stores it as an array of shape `(N, 1, 2)`.

### How `cv2.findContours` works: border following

Suzuki & Abe (1985), in words:

1. Scan the image row by row.
2. When you step from a background pixel onto a particle pixel that is not on an already traced border, a new outer border starts here.
3. Walk around that border, always keeping the particle on the same side (checking the 8 neighbours in a fixed rotating order), recording each pixel, until you are back at the start.
4. Continue the scan. A step from a particle pixel onto an enclosed background pixel starts a **hole** border, traced the same way.
5. Keep track of which border lies inside which, giving a parent/child **hierarchy**.

### Retrieval modes

| Mode | Returns | Use |
|---|---|---|
| `RETR_EXTERNAL` | only outer borders | particle sizing: a particle's size is its outer outline (**`psa` uses this**) |
| `RETR_LIST` | all borders, no hierarchy | counting all edges |
| `RETR_CCOMP` | two levels: outer borders and their holes | particles with holes |
| `RETR_TREE` | full nesting (particle in a hole in a particle…) | rings, porous material, nested structures |

The hierarchy is an array of `[next, previous, first_child, parent]` per contour (−1 = none). For a particle with one hole: the hole's `parent` is the particle.

### Approximation

| Method | Keeps | Effect |
|---|---|---|
| `CHAIN_APPROX_NONE` | every boundary pixel | exact pixel chain; needed for Pick's theorem below |
| `CHAIN_APPROX_SIMPLE` | only the end points of horizontal, vertical and diagonal runs | same polygon, far fewer points (a rectangle: 4 instead of ~100). **`psa` uses this** |
| `approxPolyDP(c, eps)` | a simplified polygon within `eps` px of the original | smooths the outline; changes area and perimeter |

Because SIMPLE only removes points that lie on a straight line between their neighbours, the polygon is identical: area and perimeter do not change (the tests check this).

### Speed note

`find_particles` labels the mask once, then runs `findContours` on a small crop around each particle. That guarantees `contours[i]` belongs to `labels == i + 1`, even for particles nested inside another's hole, and it is fast because each crop is tiny.

## 4. Area: pixel counting vs contour area

### Pixel counting

The area is simply the number of pixels with that label. One pixel = one unit of area.

### Contour area: the shoelace formula

For a polygon with vertices `(x₀, y₀) … (x_{n−1}, y_{n−1})`, going around once:

```
A = ½ | Σ_{i=0}^{n−1} (xᵢ · y_{i+1} − x_{i+1} · yᵢ) |        (indices wrap: x_n = x₀)
```

Why it works: Green's theorem turns the area integral ∬ dA into a line integral around the boundary, `A = ½ ∮ (x dy − y dx)`. For straight segments that integral is exactly the sum above. Each term is twice the signed area of the triangle (origin, vertex i, vertex i+1); triangles outside the polygon are counted once positive and once negative and cancel.

**Worked example.** Rectangle (0,0) → (4,0) → (4,3) → (0,3):

| i | xᵢ·yᵢ₊₁ | xᵢ₊₁·yᵢ | difference |
|---|---|---|---|
| 0 | 0·0 = 0 | 4·0 = 0 | 0 |
| 1 | 4·3 = 12 | 4·0 = 0 | 12 |
| 2 | 4·3 = 12 | 0·3 = 0 | 12 |
| 3 | 0·0 = 0 | 0·3 = 0 | 0 |

A = ½ · 24 = **12** ✔. The triangle (0,0), (4,0), (0,3) gives ½ · |0 + 12 + 0| = **6** ✔.

`psa.measure.contour_area_shoelace` is this formula in NumPy; it agrees exactly with `cv2.contourArea`.

### Why the two areas differ

The contour runs through the **centres** of the boundary pixels, so it cuts every boundary pixel roughly in half. A 3×3 block has 9 pixels but its contour is a 2×2 square: area 4.

**Pick's theorem** makes this exact. For a polygon whose corners are on integer points (pixel centres), with *I* points strictly inside and *B* points on the boundary:

```
A_polygon = I + B/2 − 1
```

The pixel count is `I + B` (inside plus boundary pixels), so

```
pixels = A_contour + B/2 + 1
```

with B = number of points of the `CHAIN_APPROX_NONE` contour. 3×3 block: 4 + 8/2 + 1 = 9 ✔. The notebook checks it on all 60 synthetic particles: exact for every one.

How big is the gap? B is about the perimeter, so for a disc of diameter d:

```
(pixels − contour) / pixels ≈ (π d / 2) / (π d² / 4) = 2 / d
```

20 % at d = 10 px, 4 % at d = 50 px. **Small particles depend strongly on which definition you use.**

### Which one `psa` reports

`area_px` = **pixel count**. Reasons: it is exactly what the threshold selected; it matches the synthetic answer key with zero error; it includes holes the way the mask does; and every later number (equivalent diameter, volume weighting) is built on it. `contour_area_px` stays in the table so you can see the difference. Never mix the two within one analysis.

## 5. Perimeter, centroid, bounding box

* **Perimeter** (`perimeter_px`, `cv2.arcLength`): length of the contour polygon. Horizontal/vertical steps count 1, diagonal steps √2. It *overestimates* the true perimeter of a smooth curve on jagged pixel edges (Stage 6 discusses this and what it does to circularity).
* **Centroid** (`centroid_x`, `centroid_y`): the mean position of the particle's pixels, `x̄ = Σx / N`. Computed for all particles at once with `np.bincount` weights. (From contour moments when no label map is given: `x̄ = m10 / m00`.)
* **Bounding box** (`bbox_x, bbox_y, bbox_w, bbox_h`): the smallest upright rectangle around the particle. Used to crop it.

## 6. The pipeline function

`psa.pipeline.analyze_image(image, config)` chains everything:

```
load → preprocess (denoise, background) → threshold → refine (morphology) → find_particles → basic_measurements → draw_overlay
```

Design decisions that matter later:

* **One config dict, JSON-compatible.** Every parameter of every stage is in it, with defaults in `DEFAULT_CONFIG`; you only pass what you change. `make_config` merges your dict onto the defaults and rejects unknown keys (a typo like `open_size` would otherwise be silently ignored). The full config used is returned in `res.config`: save it next to your CSV and the result is reproducible.
* **One polarity switch.** `"polarity": "bright" | "dark" | "auto"` sets both the background-correction polarity (Stage 2) and the threshold's `invert` (Stage 3), so they cannot disagree.
* **CLAHE off by default.** Contrast enhancement amplifies noise and moves edges, which changes measured sizes; it is there if you need it.
* **A named result.** `AnalysisResult` is a `NamedTuple`. Use `res.df`, `res.overlay`, `res.mask`: Stages 6–7 add fields, and code that uses names keeps working.
* **No CV logic outside `psa`.** The web app (Stage 8) will only call `analyze_image`.

## 7. Alternatives

| Method | Gives | Pick it when |
|---|---|---|
| `cv2.connectedComponentsWithStats` | labels + area + bbox + centroid in one call | you only need counts and areas (fastest) |
| `cv2.findContours` | outlines | you need perimeter, shape, drawing |
| `skimage.measure.label` + `regionprops` | labels + ~40 properties | rich shape properties with little code (Stage 6 compares) |
| `scipy.ndimage.label` | labels | already using SciPy; arbitrary connectivity structures |

`psa` combines the first two: labels for pixel areas and centroids, contours for outlines.

## 8. Failure cases

| Image | What goes wrong | How you notice |
|---|---|---|
| Touching particles | one blob = one "particle", count too low, sizes too big | 8- or snowman-shaped outlines; very large rows in the table; Stage 9 fixes it |
| Particles touching at a corner | merge under 8-connectivity | count changes when you switch to 4 |
| Fragmented particles (uneven brightness inside) | one particle = several rows | tiny areas in the table; several ids on one object (the split coin in the notebook) |
| Particles with real holes | pixel area excludes holes, contour area includes them | `area_px` much smaller than `contour_area_px` |
| Very small particles | the two area definitions differ by ~2/d | rows with area < ~20 px; set `min_area_px` |
| Background region selected as a particle | one huge "particle" | `max_area_px`, or check polarity |

## 9. API summary

```python
from psa.measure import label_mask, find_particles, basic_measurements, contour_area_shoelace
from psa.visualize import draw_overlay
from psa.pipeline import analyze_image, make_config, DEFAULT_CONFIG

n, labels = label_mask(mask, connectivity=8)
contours, labels = find_particles(mask, min_area_px=20, max_area_px=None, connectivity=8)
df = basic_measurements(contours, labels)          # id, area_px, contour_area_px, perimeter_px, centroid_x/y, bbox_*
overlay = draw_overlay(image, contours, labels=True)   # RGB uint8

res = analyze_image("data/samples/synthetic_circles.png", {"polarity": "auto", "refine": {"open_ksize": 5}})
res.df, res.overlay, res.mask, res.labels, res.contours, res.threshold, res.config
```

## 10. Self-check questions

1. A 5×5 square of pixels: what are its pixel area, its contour area and its number of boundary points? Check Pick's formula.
2. Your table has 312 rows, but 40 of them have `area_px` below 10 while all others are above 200. What are they likely to be, and which parameter fixes it?
3. Why does the web app need the label map and not only the contours?

<details>
<summary>Answers (try first)</summary>

1. Pixels 25. Contour: a 4×4 square through the boundary pixel centres, area 16. Boundary points: 16. Pick: 16 + 16/2 + 1 = 25 ✔.
2. Fragments or noise that survived Stage 4 (the real particles are 20× bigger). Raise `particles.min_area_px` (or `refine.min_area_px`) to about 50–100, in the gap between the two groups.
3. To answer "which particle is under this pixel?" in one array lookup (`labels[y, x]`), to colour particles, and because watershed (Stage 9) gives a label map in which touching particles have no background between them, which a mask cannot represent.

</details>

## References

* S. Suzuki, K. Abe, "Topological structural analysis of digitized binary images by border following", *CVGIP* 30(1), 1985 (the algorithm behind `cv2.findContours`).
* C. Grana, D. Borghesani, R. Cucchiara, "Optimized block-based connected components labeling with decision trees", *IEEE TIP* 19(6), 2010.
* G. Pick, "Geometrisches zur Zahlenlehre", 1899 (Pick's theorem).
* OpenCV tutorials: "Contours: Getting Started", "Contour Features", "Contours Hierarchy".
