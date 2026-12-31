# Stage 4 concepts: morphological clean-up of the mask

Stage 3 turned the grey image into a binary mask. On a real image that mask is never perfect: noise specks become fake particles, pinholes appear inside real ones, transparent crystals come out as rings, and particles cut by the frame look smaller than they are. Stage 4 fixes the mask using **mathematical morphology**: operations that look only at the *shape* of the white regions, never at grey levels again.

Code: `src/psa/segment.py` (Stage 4 section). Notebook: `notebooks/04_morphology.ipynb`.

## 1. What problem this solves, and what goes wrong without it

The particle counter in Stage 5 will call every connected white blob "one particle". So every defect of the mask becomes a wrong number:

| Mask defect | What the analyzer reports without clean-up |
|---|---|
| 1–3 px noise specks | Thousands of fake particles. In the notebook: **2,541 blobs for 60 real particles**. D10 ≈ 1 px. |
| Pinholes inside particles | Area slightly too small, perimeter far too large (every hole has its own edge), circularity wrong. |
| Ring-shaped particles (transparent crystals) | Area of the rim only, maybe 30 % of the real area. |
| Thin bridges between neighbours (from blur) | Two particles counted as one big one. |
| Particles cut by the frame | Too small. In the notebook the cut ones average 16.6 px against 27.0 px for complete ones. |

Morphology fixes all of these, but **every fix changes sizes a little**. Knowing *how much* is the difference between a pretty mask and a measurement you can trust.

## 2. Structuring elements

Every morphological operation slides a small binary stencil over the mask, the **structuring element** (SE, or *kernel*). Its centre visits every pixel; its shape says which neighbours count.

```
ellipse (disc), 7x7       rect, 7x7               cross, 7x7
0 0 0 1 0 0 0             1 1 1 1 1 1 1           0 0 0 1 0 0 0
0 1 1 1 1 1 0             1 1 1 1 1 1 1           0 0 0 1 0 0 0
0 1 1 1 1 1 0             1 1 1 1 1 1 1           0 0 0 1 0 0 0
1 1 1 1 1 1 1             1 1 1 1 1 1 1           1 1 1 1 1 1 1
0 1 1 1 1 1 0             1 1 1 1 1 1 1           0 0 0 1 0 0 0
0 1 1 1 1 1 0             1 1 1 1 1 1 1           0 0 0 1 0 0 0
0 0 0 1 0 0 0             1 1 1 1 1 1 1           0 0 0 1 0 0 0
29 pixels (π·3² = 28.3)   49 pixels               13 pixels
```

| Shape | Reach | Effect on a round particle | Use it for |
|---|---|---|---|
| **ellipse / disc** | about the same in every direction | grows or shrinks evenly, stays round | particles (the default) |
| **rect** | √2 ≈ 1.41× further along diagonals | becomes slightly square | speed; rectangular objects; text |
| **cross** | only along rows and columns | becomes slightly diamond-shaped | the gentlest 1-step clean-up |

**Why the disc suits round particles.** Opening a disc of radius R with a disc of radius r < R gives back exactly the same disc (in continuous space): the small disc can roll everywhere inside the big one and reach every point. A square SE cannot reach the edge of a disc the same way in every direction, so it shaves the disc unevenly.

**A detail that matters.** OpenCV's `cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))` is not symmetric: its top and bottom rows have one pixel, its left and right columns three, so it is wider than tall. It would stretch particles sideways. `psa.segment.make_kernel` therefore builds its own disc, `x² + y² ≤ r²` with `r = ksize // 2` (the same rule as `skimage.morphology.disk`). Note that for `ksize = 3` the disc and the cross are the same 5 pixels.

`ksize` must be **odd** so the kernel has a centre pixel. `ksize = 1` is a single pixel, which changes nothing (useful as "off" in sweeps).

## 3. Erosion and dilation

### As set operations

Think of the mask as a set **X** of white pixels and the kernel as a small set **B** centred at the origin. Write `B_p` for B moved so its centre is at pixel p.

* **Erosion**: `X ⊖ B = { p : B_p ⊆ X }` — keep p only if the **whole** kernel fits inside the white region when centred at p.
* **Dilation**: `X ⊕ B = { p : B_p ∩ X ≠ ∅ }` — make p white if the kernel **touches** any white pixel when centred at p.

### As min / max filters

For a 0/255 mask the same thing is:

* erosion = **minimum** of the pixels under the kernel,
* dilation = **maximum** of the pixels under the kernel.

That is how OpenCV computes them, and the notebook checks it with plain NumPy.

### A worked example by hand

9×9 grid, 3×3 square kernel. A 5×5 particle with a pinhole at its centre, and one lonely speck:

```
mask (25 white px)         eroded (0 px)              dilated (56 px)
. . . . . . . . .          . . . . . . . . .          . . . . . . 1 1 1
. . . . . . . 1 .          . . . . . . . . .          1 1 1 1 1 1 1 1 1
. 1 1 1 1 1 . . .          . . . . . . . . .          1 1 1 1 1 1 1 1 1
. 1 1 1 1 1 . . .          . . . . . . . . .          1 1 1 1 1 1 1 . .
. 1 1 . 1 1 . . .          . . . . . . . . .          1 1 1 1 1 1 1 . .
. 1 1 1 1 1 . . .          . . . . . . . . .          1 1 1 1 1 1 1 . .
. 1 1 1 1 1 . . .          . . . . . . . . .          1 1 1 1 1 1 1 . .
. . . . . . . . .          . . . . . . . . .          1 1 1 1 1 1 1 . .
. . . . . . . . .          . . . . . . . . .          . . . . . . . . .
```

Take pixel (row 3, col 2) in the mask. Its 3×3 neighbourhood contains the pinhole at (4, 3), so the minimum is 0: eroded. A 5×5 square eroded by a 3×3 square should leave a 3×3 square, but every one of those 9 centre pixels has the pinhole somewhere in its 3×3 window, so the particle **disappears completely**. Dilation grows the speck into a 3×3 block (merged here with the grown particle) and fills the pinhole.

Lessons:

* **Erosion** removes everything the kernel does not fit into (specks, thin bridges), *and* it shrinks every particle by about the kernel radius r on each side, *and* it makes holes bigger.
* **Dilation** fills holes and gaps smaller than the kernel, *and* grows every particle by about r on each side, *and* grows the specks too.

Neither alone is usable before measuring. Combining them is.

### Borders

At the image edge the kernel sticks out of the image. OpenCV treats outside pixels as "neutral": as white for erosion and black for dilation. So a particle touching the frame is not eroded from the outside. That is the sensible choice here, because Stage 4 removes border particles separately anyway (section 7).

### Iterations

`iterations=2` repeats the step: erode, erode. For a square kernel two 3×3 erosions are *exactly* one 5×5 erosion (the tests check this). For a disc, repeated small discs give a slightly polygonal larger shape, so prefer a larger `ksize` over more iterations when you want a round result.

## 4. Opening and closing

* **Opening**: `X ∘ B = (X ⊖ B) ⊕ B`, erode then dilate.
  Everything the kernel does not fit into is deleted by the erosion and cannot come back. Everything the kernel does fit into is restored by the dilation. Result: **specks, spurs and thin bridges removed**, sizes nearly unchanged.
* **Closing**: `X • B = (X ⊕ B) ⊖ B`, dilate then erode.
  It is opening applied to the background. Holes, cracks and gaps the kernel does not fit into are filled and stay filled. Result: **pinholes, cracks and small gaps closed**, sizes nearly unchanged.

Useful properties (all tested in `tests/test_morphology.py`):

* opening ⊆ X ⊆ closing: opening only removes pixels, closing only adds them;
* both are **idempotent**: opening twice with the same kernel changes nothing the second time;
* erosion and dilation are **dual**: eroding the particles is dilating the background.

**Order matters: open first, then close.** If you close first, a noise speck next to a particle gets glued onto it before opening can remove it, and it becomes a permanent bump. `clean_mask` always opens first.

| Problem in the mask | Use | Kernel size |
|---|---|---|
| Specks, salt noise, hair-thin bridges | opening | wider than the specks, narrower than the smallest particle |
| Pinholes, cracks, a gap in a rim | closing | wider than the gap (a disc seals gaps up to about `ksize − 3` px) |
| Both | opening, then closing | as above |

## 5. The size bias that morphology introduces

This is the part that matters for a *measuring* tool. The notebook applies each operation to the perfect answer-key mask of 60 discs (10.6–47 px across), so every change is pure bias:

| kernel (disc) | erode area | dilate area | open area | open count | close area | close count |
|---|---|---|---|---|---|---|
| 3 | −12.3 % | +13.0 % | −0.1 % | 60 | 0.0 % | 60 |
| 5 | −23.9 % | +26.7 % | −0.3 % | 60 | 0.0 % | 59 |
| 7 | −35.8 % | +44.0 % | −0.3 % | 60 | +0.3 % | 57 |
| 11 | −56.3 % | +80.4 % | −1.2 % | 59 | +1.9 % | 48 |

Why the numbers look like this:

* **Erosion/dilation** move every outline by r. For a disc of diameter d, the area changes from π d²/4 to π (d ∓ 2r)²/4. Worked example: d = 20 px, 5 px kernel (r = 2): eroded area = π·16²/4 = 201 px against 314 px, **−36 %**. The table's −24 % is the average over all sizes, smaller for big particles.
* **Opening** keeps the area of every particle the kernel fits into, so the total barely moves. But it **deletes every particle narrower than the kernel**: at 11 px the smallest particle (10.6 px) is gone. Opening truncates the *small* end of the PSD, so D10 goes up.
* Opening also **rounds corners**. A disc of radius r cannot reach into a corner with angle θ; it loses a small curved triangle there. Sharper corners lose more. Crystals with sharp tips (needles, plates) are measured slightly smaller. For a square of side a and disc radius r, the lost area is 4·(r² − π r²/4) = (4 − π) r² ≈ 0.86 r²: for a 40 px square and r = 7 that is 42 px of 1,600, −2.6 %.
* **Closing** fills notches and concavities, and, critically, **bridges any gap narrower than the kernel**. Our synthetic particles are only 3 px apart, so from 5 px on, neighbours merge: the count drops and fake large particles appear. Closing inflates the *large* end of the PSD, so D90 goes up.

So the rule is: **both kernels must be well below the smallest particle and below the smallest gap between separate particles.** Start with 3 px and go up only while the count stays on its plateau (section 8).

## 6. Hole filling and removing small objects

### Hole filling (flood fill)

`fill_holes` (from Stage 3) flood-fills the background from the image border. Whatever background the flood cannot reach is enclosed by particle pixels, so it is a hole, and it becomes particle.

* It needs **closed** rims. One gap and the flood leaks in. That is why `refine_mask` runs closing *before* `fill_holes`.
* It also fills real holes (porous particles, rings, hollow spheres). If your particles really have holes and you want their solid area, that is fine; if you want the material area, set `fill=False`.

### Removing small objects by area

`remove_small_objects(mask, min_area_px)` labels the blobs (Stage 5 explains connected components in detail), counts the pixels of each, and deletes the blobs below the cut-off. Unlike opening:

* it **never changes the shape** of what it keeps (no corner rounding, no shrinking);
* it can remove compact noise clumps that are wider than the opening kernel;
* it does nothing about pinholes or thin bridges.

How to choose `min_area_px`:

1. Plot a histogram of blob areas on a log x-axis (notebook section 8). Noise sits at 1–10 px, particles at hundreds. Put the cut-off in the empty valley.
2. Never put it above the smallest particle you need to measure.
3. Rule of thumb from pixelation (Stage 6 has the details): particles below about 5 px across cannot be sized well anyway. A disc of d = 5 px has π·25/4 ≈ 20 px, hence the default `min_area_px = 20`.

In the notebook, `remove_small_objects(raw, 20)` alone gives the correct 60 blobs: 2,481 noise blobs are below 20 px and all 60 particles above.

## 7. Particles touching the image border

A particle crossing the frame is only partly in the image. Its measured area is too small, and its shape (half a disc) is wrong. `clear_border` (Stage 3) deletes every blob with a pixel on the edge.

**Why it biases the PSD, both ways:**

* *Keeping* cut particles adds fake small sizes: in the notebook's crop, the mean equivalent diameter drops from 27.0 px to 23.1 px.
* *Removing* them is not perfectly fair either. A particle of diameter d touches the edge whenever its centre is within d/2 of it, so big particles are removed more often than small ones. In a W × W field the chance of touching is about 1 − (W − d)²/W². For W = 512: a 10 px particle is removed 3.9 % of the time, a 50 px one 18.6 %.

Practical answer: remove them (wrong sizes are worse than slightly fewer large particles), and keep the field of view large compared with the biggest particles. Stage 6 can add the standard correction (weighting each particle by W²/(W − d)²) if you need it. `border_buffer` removes blobs within N px of the edge as well, for images with a dark vignette rim.

## 8. Choosing the parameters: the plateau

Plot the particle count against the kernel size (notebook section 6):

* too small: noise survives, count far too high;
* a **plateau**: a range of sizes where the count does not change; pick a value at the *low* end of it (less size bias);
* too large: real particles are deleted (opening) or merged (closing), count drops.

A wide plateau means the result is robust. No plateau means the mask is too noisy and the fix belongs earlier: better denoising (Stage 2) or a better threshold (Stage 3). Denoising and opening do overlapping jobs: after a 3 px median filter the mask was already at 60 blobs before any morphology.

## 9. Alternatives and when to use them

| Method | What it does | Pick it when |
|---|---|---|
| opening / closing with a disc (`clean_mask`) | removes specks / fills gaps, keeps round sizes | the default for round-ish particles |
| `remove_small_objects` | deletes whole blobs below an area | noise is compact; particles are angular (no corner rounding) |
| median filter on the mask | a 3×3 majority vote | very fast single-pixel clean-up |
| area opening / closing (`skimage.morphology.area_opening`) | removes bright/dark regions below an area, any shape | thin real particles (fibres) that a disc opening would delete |
| reconstruction (opening by reconstruction) | erode to find "seeds", then regrow original shapes exactly | you want opening's noise removal with *zero* shape change |
| bigger fixes earlier (denoise, threshold) | stop noise reaching the mask at all | the count has no plateau |

## 10. Failure cases and how you would notice

| Image | What breaks | How you notice |
|---|---|---|
| Very small particles (< 3× the kernel) | opening deletes them, D10 jumps | count falls as soon as `open_ksize` > 1; check the area histogram |
| Densely packed particles, gaps of 1–3 px | closing merges them | count drops with `close_ksize`; overlays show blobs spanning two particles |
| Needles, fibres, thin plates | opening cuts them into pieces or deletes them | one needle becomes several blobs; use `remove_small_objects` or area opening instead |
| Porous or hollow particles | `fill_holes` fills real holes | area higher than expected; set `fill=False` |
| Touching particles | morphology cannot split them (opening only cuts thin necks) | blobs shaped like 8s and snowmen; Stage 9 (watershed) |
| Particles close to the frame | closing grows them to the edge, `clear_border` drops them | a particle disappears only when `close_ksize` grows (the bottom-right coin in the notebook) |

## 11. API summary

```python
from psa.segment import (make_kernel, morph, clean_mask, remove_small_objects,
                         count_components, refine_mask, REFINE_DEFAULTS)

k = make_kernel(5, "ellipse")                 # uint8 0/1 disc
m = morph(mask, "open", 5)                    # "erode" | "dilate" | "open" | "close"
m = clean_mask(mask, open_ksize=3, close_ksize=3, iterations=1, kernel_shape="ellipse")
m = remove_small_objects(mask, min_area_px=20)
n = count_components(mask)                    # quick blob count, 8-connected
m = refine_mask(mask)                         # open -> close -> fill holes -> size filter -> clear border
m = refine_mask(mask, open_ksize=5, close_ksize=0, min_area_px=50, drop_border=False)
```

All functions take a 2D mask (0/255, 0/1 or bool) and return a new `uint8` 0/255 mask. Every parameter is an argument with a default; `REFINE_DEFAULTS` holds the defaults of `refine_mask` in one dict so the pipeline and the web app (Stages 5 and 8) can reuse them.

## 12. Self-check questions

1. You open a mask with a 9 px disc. A particle of 12 px diameter and one of 8 px diameter: what happens to each?
2. Why must closing come *after* opening in `clean_mask`?
3. Your count is 412 at `close_ksize = 3` and 388 at `close_ksize = 5`. What happened, and which way did D90 move?
4. Why does `clear_border` remove large particles more often than small ones?

<details>
<summary>Answers (try first)</summary>

1. The 12 px particle survives with nearly the same area (the 9 px disc fits inside it). The 8 px one is deleted: the disc does not fit, the erosion removes it completely, and dilation has nothing to regrow.
2. Closing first would dilate noise specks and glue the ones near a particle onto it; opening afterwards could no longer remove them because they are now part of a big blob. Opening first deletes the specks while they are still separate.
3. 24 pairs (or groups) of neighbours that were 3–4 px apart got bridged and merged. Each merge replaces two medium particles with one large one, so the large end grows: D90 goes **up**. Use the lower setting.
4. A particle touches the edge when its centre is within d/2 of it, so the "danger strip" is wider for big particles. In a 512 px image a 50 px particle touches the edge about 19 % of the time, a 10 px one about 4 %.

</details>

## References

* J. Serra, *Image Analysis and Mathematical Morphology*, Academic Press, 1982.
* P. Soille, *Morphological Image Analysis: Principles and Applications*, 2nd ed., Springer, 2003.
* R. C. Gonzalez, R. E. Woods, *Digital Image Processing*, 4th ed., chapter 9 (morphological image processing).
* OpenCV tutorial "Morphological Transformations" (`cv2.erode`, `cv2.dilate`, `cv2.morphologyEx`).
* scikit-image docs: `skimage.morphology` (`disk`, `remove_small_objects`, `area_opening`, `reconstruction`).
