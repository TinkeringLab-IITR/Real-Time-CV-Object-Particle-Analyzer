# Stage 2 concepts: cleaning up a particle image

Stage 3 will separate particles from background with a threshold: "every pixel brighter than T is particle". That only works when the histogram has two separate humps (background and particles) and the same T is right everywhere in the image. Pre-processing exists to make that true.

## 1. Why raw particle images are hard

| Defect | Where it comes from | What it does to the histogram | Fix (this stage) |
|---|---|---|---|
| **Noise** | Sensor read noise and photon shot noise (grainy, Gaussian-like); dead/hot pixels and dust (isolated black/white dots, "salt and pepper") | Both humps get wider and start to overlap; spikes at 0 and max | `denoise` |
| **Uneven illumination** | Lens **vignetting** (corners darker), an off-centre lamp, a tilted slide, a gradient from a window | The background hump smears into a long ramp. Background in the bright centre can be brighter than particles in a dark corner, so **no single threshold works** | `correct_background` |
| **Low contrast** | Thin or transparent particles, under-exposure, a camera set to a high black level | Both humps squeezed close together; few grey levels between them | `enhance_contrast` |
| **Glare** | Specular reflections on crystals, metal or wet droplets | Small saturated (255) blobs that look like extra particles, or that hide a particle's real edge | Partly `denoise` + good lighting. Usually removed *after* segmentation by size/shape filters (later stages) |

Fixing the light at capture time always beats fixing it in software: diffuse lighting, a polariser against glare, and a flat-field reference image taken with no sample are worth more than any filter.

## 2. Convolution and kernels

A **kernel** (filter, mask) is a small grid of weights, for example 3×3. To filter an image:

1. Put the kernel's centre on a pixel.
2. Multiply each kernel weight with the pixel under it.
3. Add the products. The sum is the new value of the centre pixel.
4. Repeat for every pixel (edge pixels need a rule for the missing neighbours; we use `BORDER_REFLECT`, which mirrors the image).

### Worked example by hand

Image patch (a bright noise spike of 250 at the centre, a particle edge of 50s at the lower right) and the 3×3 Gaussian-like kernel:

```
patch around the centre        kernel (÷16)
 10   10   10                   1  2  1
 10  250   10                   2  4  2
 10   10   50                   1  2  1
```

Multiply position by position:

```
 10·1   10·2   10·1        10    20   10
 10·2  250·4   10·2   =    20  1000   20
 10·1   10·2   50·1        10    20   50
```

Sum = 10+20+10+20+1000+20+10+20+50 = **1160**, and 1160 / 16 = **72.5**. The spike drops from 250 to 72.5. Notice what happened: the spike was *spread* into its neighbours (they rise from 10 to 25–47), not removed. The notebook checks this number against `cv2.filter2D`.

Things to remember:

- **Weights summing to 1** keep the overall brightness (a smoothing kernel). Weights summing to 0 (for example `[-1, 0, 1]`) respond only to *change*, which is how edge detectors work.
- **Bigger kernel = more neighbours = stronger effect**, and more work: a k×k kernel costs k² multiplications per pixel.
- Strictly, convolution flips the kernel first; OpenCV's `filter2D` does not (that is called correlation). For symmetric kernels, which is all we use, there is no difference.

## 3. The three denoising filters

### Gaussian blur

The kernel weights follow a 2D bell curve:

$$G(x, y) = \frac{1}{2\pi\sigma^2}\, e^{-\frac{x^2 + y^2}{2\sigma^2}}$$

where *x, y* are offsets from the centre in pixels. **σ (sigma)** is the width of the bell:

- Small σ (0.5–1): neighbours get little weight, mild smoothing, edges almost untouched.
- Large σ (3+): wide average, noise gone, but sharp particle edges become ramps, and a particle's measured size starts to depend on where you threshold that ramp.
- Rule of thumb: kernel size ≈ 6σ + 1 (covers ±3σ, 99.7 % of the weight). In OpenCV, pass `sigma=0` and it derives σ from the kernel size.

It is fast because it is **separable**: a 2D Gaussian equals a 1D blur along rows followed by one along columns, so cost grows with k, not k².

Best for: Gaussian-like sensor noise. Bad for: salt and pepper (it smears each dot into a grey blotch, see the worked example).

### Median blur

Replace each pixel with the **median** of its k×k window (sort the values, take the middle one). For the window above, sorted: 10, 10, 10, 10, 10, 10, 10, 50, 250 → median **10**. The spike is simply gone and nothing was smeared.

Why it is ideal for salt and pepper: an isolated outlier is at the very end of the sorted list, so it can never be the middle value (as long as fewer than half the window are outliers). It also keeps step edges sharp, because at an edge the median picks a value from one side or the other, never an in-between grey. Downside: it rounds off sharp corners and erases features smaller than about half the window. In OpenCV, kernels larger than 5 work only on `uint8`.

### Bilateral filter

A Gaussian blur where each neighbour's weight is multiplied by a second Gaussian on the **brightness difference**:

$$w = \exp\!\left(-\frac{\text{distance}^2}{2\sigma_{space}^2}\right) \cdot \exp\!\left(-\frac{(I_{neighbour} - I_{centre})^2}{2\sigma_{color}^2}\right)$$

Neighbours on the same side of an edge (similar brightness) are averaged; neighbours across the edge (very different) get almost zero weight. So plateaus become smooth while edges stay steep, which is nice for measuring size.

Its costs:

- **Speed.** The weights depend on the pixel values, so it is not separable: k² work per pixel. In the notebook it is 5× to 15× slower than a Gaussian of the same size, and the gap grows with the window.
- **Two parameters to tune.** If `sigma_color` is too small nothing gets smoothed; if it is too large it becomes an ordinary Gaussian.
- **Useless against salt and pepper.** A 255 spike differs a lot from all its neighbours, so the filter "protects" it like an edge. Run a median first.

## 4. Histograms, equalisation and CLAHE

A **histogram** counts how many pixels have each grey level. For particle images you want two humps (background, particles) with a valley between them; Stage 3's automatic threshold (Otsu) looks for that valley.

The **CDF** (cumulative distribution function) is the running sum of the histogram, divided by the number of pixels: `CDF(v)` = fraction of pixels with value ≤ v. It rises from 0 to 1.

### Histogram equalisation

Map every grey level v to

$$v' = \operatorname{round}\!\left(\frac{CDF(v) - CDF_{min}}{1 - CDF_{min}} \times 255\right)$$

Where the CDF is steep (many pixels crowded into a few grey levels) neighbouring levels get pushed far apart, so contrast goes up. Where it is flat (few pixels) levels get squeezed together. The output's CDF is close to a straight line, so the histogram is roughly flat and uses the whole 0..255 range. `psa.preprocess._equalize_numpy` implements this formula (it gives exactly the same result as `cv2.equalizeHist`, and also works on 16-bit images).

Problems: it uses **one mapping for the whole image**, so it cannot fix a dark corner, and the most common grey levels get the most contrast. In particle images the most common pixels are usually *background*, so background noise gets amplified the most.

### CLAHE (Contrast Limited Adaptive Histogram Equalisation)

- **Adaptive:** the image is cut into tiles (`tile_grid_size`, 8×8 by default) and each tile gets its own equalisation. Pixels are mapped with a blend of the four nearest tiles' mappings, so there are no visible tile borders.
- **Contrast limited:** before computing a tile's CDF, its histogram is **clipped** at `clip_limit` × the average bin height, and the clipped excess is spread evenly over all bins. The slope of the mapping is proportional to the histogram height, so capping the height caps the slope, which caps how much any grey-level difference can be stretched. Without the clip, a flat, noisy background tile (all pixels in a few bins → very tall peak → very steep mapping) would turn its noise into speckle. `clip_limit=1` is almost no change; 2–4 is typical; the notebook shows background noise growing as it rises.

Tile size should be a few particles across: too small and the tile may contain only one particle (its histogram has no background to compare against).

Caution: equalisation and CLAHE change grey levels non-linearly. They are fine before *size* measurement, but never measure *intensity* (brightness, fluorescence amount) on an enhanced image. `method="stretch"` is the linear alternative: it just maps the 1st percentile to black and the 99th to white.

## 5. Background correction

Model the image as particles sitting on a slowly varying background *B(x, y)*. Estimate B, then remove it.

### Estimating the background

**Heavy blur.** Blur with a kernel much larger than any particle (for example 101 px). Particles are averaged away and the slow trend remains. Simple and fast, but the particles still contribute to the average: the estimate bulges up under big or crowded particles, which after subtraction leaves dark halos and dims those particles.

**Morphological opening ("rolling ball").** An opening is an *erosion* (each pixel becomes the minimum of a disc around it) followed by a *dilation* (the maximum over the same disc). Picture rolling a ball of that diameter *underneath* the intensity surface: it cannot go up into peaks narrower than itself, so the surface it traces is the background without the bright particles. This is the idea behind ImageJ's "Subtract Background (rolling ball)".

- The disc (`kernel_size`) must be **larger than the largest particle**; otherwise it fits inside particles and treats them as background (the notebook shows particles turning into hollow rings).
- For dark particles on a bright background, use a *closing* (dilate then erode), which rolls the ball over the top: `particles="dark"`.
- An erosion picks the darkest pixel it sees, which on a noisy image is a noise pixel, not the background level. So `correct_background` smooths slightly before the opening, and smooths the blocky result afterwards.

### Removing it

- **Subtract:** `img − B + mean(B)`. Right for an additive offset (stray light, a camera black level). Adding back the mean keeps the image in its usual brightness range and dtype.
- **Divide:** `img / B × mean(B)`. Right for **multiplicative** shading such as vignetting or an uneven lamp: a particle in a corner that only gets 50 % of the light is both dimmer *and* has half the contrast, and dividing restores both. This is the same idea as flat-field correction with a blank reference image.
- For fluorescence, where the background is close to 0, division amplifies noise, so subtract (the `DEFAULT_CONFIG` setting).

## 6. Order of the pipeline

`preprocess()` always runs **gray → denoise → background → contrast**:

1. **Gray first:** particle size does not need colour, and every later step is simpler on one channel.
2. **Denoise before anything that stretches contrast:** CLAHE and equalisation amplify whatever is there, noise included. It also makes the opening's minimum filter reliable.
3. **Background before contrast:** a global histogram of a shaded image mixes the bright centre with the dark corners; flatten first.
4. Any step can be switched off. In the notebook's synthetic example, background correction gave the biggest gain (wrong pixels after an automatic threshold went from 3.1 % to 0.5 %) and CLAHE added nothing. On a faint real image it may be the other way round, so look at the histograms.
