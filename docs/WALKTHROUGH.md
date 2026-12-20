# Particle Size Analyzer — Design Notes & Code Walkthrough

These notes explain *what* each part does and *why* it was designed that way.
Each day's work adds a section. The "Interview questions" at the end of each section
are the questions you should be able to answer from memory.

The whole project is one pipeline. Each day builds the next box:

```
image ──▶ mask ──▶ separate particles ──▶ sizes in pixels ──▶ sizes in µm ──▶ distribution
        (Day 3)      (Days 4 and 5)          (Day 4)            (Day 6)         (Day 6)
   ▲
   └── test images with known sizes (Day 2) check every box
```

---

## Day 2 — Test images where we know the answer

(Day 1 was only the repository and the roadmap.)

### What was built

A function that draws a fake microscope image and also returns the truth about it:

```python
from particle_analyzer.synthetic import SyntheticSettings, make_image

result = make_image(SyntheticSettings(particle_count=40, uneven_light=0.5), seed=1)
result.image       # what the camera would see
result.labels      # 0 = background, 1 = first particle, 2 = second particle, ...
result.particles   # exact position, length, width and angle of each one
```

### Why start here, and not with real photos?

Suppose the finished program says a particle in a real photo is 41.3 µm. Is that right? Nobody knows.
Measuring by hand under the microscope has its own error. In an image we drew ourselves, the true size
is known exactly. This is called **ground truth**. It turns "the mask looks good" into "the area is
0.3% too small", and Day 3 shows how much difference that makes.

### Files

| File | What it does |
|---|---|
| `particle_analyzer/synthetic.py` | `make_image` and its three steps: place the particles, draw them, photograph them. |
| `tests/test_synthetic.py` | Checks the checker: areas, positions, angles, gaps and sizes are what was asked for. |
| `pyproject.toml`, `requirements*.txt`, `.github/workflows/tests.yml` | Tool settings, packages, and tests on every push. |

### How it works

**1. `_place_particles`** gives each particle a random size and looks for a free place by trying random
positions until one fits. Large ones go first, like packing a suitcase: small ones still fit in the
gaps afterwards, but not the other way round.

**2. `_draw_labels`** decides for every pixel whether it is inside an ellipse. For an ellipse lying
flat with its centre at (0, 0), that is the school formula

```
(x / a)² + (y / b)² ≤ 1        a, b = half the length, half the width
```

A tilted ellipse is the same thing after turning the axes to line up with it. That is what `along` and
`across` are.

**3. `_photograph`** makes the perfect picture realistic, in the order it happens in a microscope:
the **lamp** (one side can be dimmer), then the **lens** (blur), then the **camera** (noise, and whole
numbers from 0 to 255). The order matters: the lens can't blur noise that the camera adds afterwards.

### Two ideas to know

**Equivalent circular diameter.** Particles aren't circles, so what is "the" size of one? The standard
answer is the diameter of the circle with the same area: `d = 2·√(A/π)`. An ellipse of 16 × 4 has the
same area as a circle of diameter 8.

**Log-normal sizes.** Real powders usually have many small particles and a few much larger ones, and
no negative sizes. A normal (bell) curve doesn't fit that. But the *logarithm* of the size does follow
a bell curve. That is what log-normal means. It comes from processes that multiply: each time grains
are broken, their size changes by a *factor*.

### Why it was designed this way

**A random seed.** The same settings and seed always give the same image. Without it, a test could fail
today and pass tomorrow, and the failing image would be lost.

**The drawing is done with the formula, not with `cv2.ellipse`.** OpenCV's drawing functions are made
for looks and round positions. Here accuracy is the point. The test compares every drawn area with
`π/4 · length · width`.

**One number controls touching.** `min_gap=4` keeps particles apart, `0` lets them touch and a negative
number lets them overlap. Day 5 needs overlapping particles.

**The gap check uses the circle around each particle.** Exact distances between tilted ellipses are
hard to calculate. Comparing circles is slightly too strict, but simple and never wrong.

### Known limits (be honest about these if asked)

- Real particles have corners, texture and shadows. These are smooth ellipses of one brightness, so
  good results here are necessary but not enough. Real images are used from Day 7.
- Positions are found by trial and error, so a very full image gives a clear error, not a result.

### Interview questions for Day 2
1. **What is ground truth, and why use synthetic images to get it?**
   The known correct answer. In a synthetic image we chose the sizes ourselves, so the error can be
   calculated exactly. In a real image even the hand measurement is uncertain.
2. **What is the equivalent circular diameter?**
   The diameter of the circle with the same area: `2·√(A/π)`. It gives one number for any shape.
3. **Why log-normal and not normal sizes?**
   Sizes can't be negative, and real samples have a long tail of large particles. Breaking and growing
   multiply sizes, and repeated multiplying leads to a log-normal.
4. **Why does the order lamp, lens, camera matter?**
   Noise is made in the sensor, after the light has passed the lens. Blurring it would make it smoother
   than in reality, and the test images too easy.
5. **Could the test images themselves be wrong?**
   Yes, so they have tests too: the drawn areas are compared with the formula, and positions and angles
   with OpenCV's independent calculation (image moments).

---

## Day 3 — Preprocessing: from photo to mask

### What was built

`make_mask(image)` takes a photo and returns a **mask**: an image of the same size in which 255 means
particle and 0 means background.

| Step | Function | What it removes |
|---|---|---|
| 1 | `to_grayscale` | colour, and 16-bit camera formats |
| 2 | `denoise` | camera noise |
| 3 | `has_dark_particles` | the question "dark on bright, or bright on dark?" |
| 4 | `flatten_light` | uneven lighting |
| 5 | `otsu_threshold` | all grey levels except two |
| 6 | `clean_mask` | specks and holes |

![The same image with three methods](images/preprocessing.png)

### Files

| File | What it does |
|---|---|
| `particle_analyzer/preprocessing.py` | The six steps, one function each, and `make_mask`, which runs them. |
| `scripts/compare_thresholds.py` | Makes the picture above and the table below. |
| `tests/test_preprocessing.py` | The whole pipeline against the known answer in 10 kinds of scene, then single steps. |

### The steps

**Denoise with a median, not an average.** Take the brightness values 90, 90, 90, 200, 200 across an
edge. The average is 134, a new in-between grey, so the edge becomes a slope. The median is 90, so the
edge stays sharp. We are about to measure where the edges are, so this matters.

**Threshold with Otsu's method.** A threshold says: darker than this is particle. Otsu finds it
automatically. It tries every value from 0 to 255, splits the pixels into two groups, and keeps the
value where each group is as uniform as possible inside (the smallest variance within the groups).

**Clean up.** *Opening* shrinks everything by a pixel and grows it back. A speck vanishes while
shrinking and has nothing to grow back from; a particle returns to its size. Then holes are filled by
finding the outer outlines and painting them solid, because clear crystals often have a bright spot in
the middle.

### The main decision: what to do about uneven light

One threshold for the whole image fails if one side is darker: in the picture above, the whole left
part counts as "dark". The textbook answer is an **adaptive threshold**, which compares each pixel with
the average around it. We measured both, and a third way, on images with known areas:

| Area error | Plain Otsu | Adaptive | Flatten + Otsu |
|---|---|---|---|
| Easy | -0.3% | +9.6% | -0.3% |
| Noisy | -0.2% | +11.5% | -0.2% |
| Low contrast | -0.5% | +0.5% | -0.5% |
| Out of focus | +1.2% | +23.4% | +1.1% |
| Uneven light | **+351.0%** | +8.0% | -0.3% |
| Bright particles, uneven light | -1.6% | +8.9% | -1.3% |

(Average of 5 images each. `python -m scripts.compare_thresholds` makes this table.)

The adaptive mask *looks* perfect, and it finds every particle. But it draws them too large. An edge is
always a little blurred, a slope from bright to dark. The true edge is half-way down. The adaptive
threshold sits just below the background, near the top of the slope, so it includes the outer ring. For
counting, that is fine. For a program whose whole job is size, it is not. Without ground truth we would
never have noticed.

So we fix the light first, and then use Otsu.

**How `flatten_light` works.** Light *multiplies*: where the lamp gives half the light, background and
particles both look half as bright. If we know the light at every pixel, dividing by it undoes it. To
find it, we look only at the background and fit a smooth surface through it, a polynomial in x and y up
to the third power, by **least squares** (the same idea as a best-fit line, in two dimensions).

There is a chicken-and-egg problem. Fitting needs to know which pixels are background. Finding the
background needs even light. The answer is to alternate:

```
guess: everything is background
repeat:  fit the surface to the background ──▶ divide by it ──▶ Otsu gives a better background
until nothing changes
```

### What didn't work (more interesting than what did)

- **First version of the lighting estimate.** It painted over the particles with a large *closing*
  filter. It passed the normal tests but failed on harder ones: on an *empty* image with uneven light it
  marked up to a quarter of the pixels as particles, because the filter can't follow a slope right up to
  the edge of the image. It also needed a window larger than the largest particle. The fitted surface has
  neither problem. With large particles cut off by the edge, the overlap with the truth went from 0.83
  to 1.00.
- **Dark or bright particles?** Two simple rules were tried: "compare the mean with the median", and
  "the border is background". The second one was right every time, until it was clear why: our test
  images never had particles at the border. On cropped images with uneven light it was right only about
  half of the time, no better than tossing a coin. The rule we use compares each pixel with its own neighbourhood, and was
  right in every case tried. **A test can only find the problems it contains.**

### Other choices

**An empty image gives an empty mask.** Otsu always finds two groups, even in pure noise, which it
splits in half. So if the two groups differ by less than 10 grey levels, the answer is "no particles".

**16-bit images are stretched, not divided.** Many scientific cameras store 12-bit numbers in 16-bit
files. Dividing by 256 would make them almost black.

**The light is worked out on a small copy** (256 pixels on the shorter side). Light changes slowly, so
nothing is lost, and a 12-megapixel image takes about 0.4 seconds.

**Adaptive stays available** as `PreprocessSettings(method=ThresholdMethod.ADAPTIVE)`, for images whose
lighting has sharp changes that no smooth surface can follow.

### How the tests build confidence

Every scene must give the exact number of particles, an overlap (IoU) with the truth above 97%, and an
area within 2.5%. Twenty lines were also broken on purpose, one at a time. Nineteen were caught. The
twentieth, the protection against dividing by zero, had no test, so one was added.

### Known limits (be honest about these if asked)

- **Small particles.** Median and opening nibble at anything only a few pixels wide. Area is 2–3% low at
  15 pixels across and 7–10% low at 8–10 pixels. Use enough magnification for at least 15.
- **Crowded images.** Background must fill more than half of the image, or the dark/bright question is
  answered wrongly. It can be set by hand with `dark_particles`.
- **Bright particles with very uneven light (80%).** The dim side is lost. At 50% it works.
- **Empty and very noisy images** can still show false particles.
- **Holes between particles.** A gap completely surrounded by touching particles is filled in too. To be
  looked at on Day 5.
- Touching particles come out as one blob. Separating them is also Day 5.

### Try it

```bash
pip install -r requirements-dev.txt
pytest -q
python -m scripts.compare_thresholds     # then open docs/images/preprocessing.png
```

Then change `uneven_light` in `CASES` to `0.8` and look at the picture again.

### Interview questions for Day 3
1. **How does Otsu's method choose the threshold?**
   It tries all 256 values and keeps the one with the smallest variance inside the two groups, which is
   the same as the largest difference between them. It works best when the histogram has two hills.
2. **Why not use an adaptive threshold? It handles uneven light.**
   It finds the particles but in most scenes makes them too large: 8–12% in area, and 23% out of focus. Its cut-off
   is close to the background and not half-way down the blurred edge. We measure sizes, so that matters.
3. **Why divide by the lighting, and not subtract it?**
   Light multiplies brightness. Where it is half as strong, the difference between particle and
   background is also halved. Subtracting would leave that; dividing restores it.
4. **Median or Gaussian blur for noise?**
   Median. It removes noise and keeps edges sharp, and ignores single wild pixels completely. A Gaussian
   turns edges into slopes.
5. **What do opening and closing do?**
   Opening is shrink, then grow: it removes small white specks. Closing is grow, then shrink: it fills
   small black gaps. We don't close, because that could join two neighbouring particles into one.

---

## Day 4 — From mask to measurements

### What was built

```python
labels = label_blobs(mask)                # every particle gets its own number
particles = measure_particles(labels)     # a list with the size and shape of each one
particles[0].diameter, particles[0].aspect_ratio, particles[0].circularity
```

| Number | Meaning | Circle | Square |
|---|---|---|---|
| `area` | pixels inside the particle | | |
| `diameter` | of the circle with the same area (Day 2) | | |
| `aspect_ratio` | length divided by width | 1 | 1 |
| `circularity` | how close the outline is to a circle: `4π · area / perimeter²` | 1 | 0.79 |
| `length`, `width` | axes of the ellipse with the same area and aspect ratio | | |

### Files

| File | What it does |
|---|---|
| `particle_analyzer/segmentation.py` | `label_blobs`: a mask becomes a **label image**. |
| `particle_analyzer/measurement.py` | `measure_particles`: a label image becomes a list of `Measurement`s. |
| `scripts/compare_formulas.py` | Tests the formulas on drawn shapes. Makes the tables below. |
| `tests/test_measurement.py` | Known shapes, tiny pictures that can be checked by hand, and whole photos. |

### How it works

**1. Number the particles.** `cv2.connectedComponents` starts at a white pixel, spreads to all white
pixels connected to it, and calls that particle 1. Then it looks for the next white pixel.

**2. Cut out each one.** `find_objects` gives the box around each number, so a particle is measured in its
own small piece and not in the whole image. `labels[box] == label` matters: a neighbour can reach into
the same box.

**3. Leave out the ones at the edge.** If the box touches the edge of the image, we may see only half
of the particle. Half of a 40 px particle isn't a 28 px particle.

**4. Measure.**

### The main lesson: the usual OpenCV functions are not accurate enough

`contourArea`, `arcLength` and `minAreaRect` are the standard tutorial answer. We tried them on shapes
with known values, 200 drawings each:

| Shape | Area: pixels | Area: contour | Circularity: true | crossings | contour |
|---|---|---|---|---|---|
| Circle, 10 px | -0.2% | **-18.1%** | 1.00 | 1.00 | 0.89 |
| Circle, 30 px | +0.0% | -6.0% | 1.00 | 1.00 | 0.90 |
| Circle, 80 px | +0.0% | -2.2% | 1.00 | 1.00 | 0.90 |
| Ellipse, 60 x 20 px | +0.0% | -6.4% | 0.66 | 0.66 | 0.58 |
| Square, 30 px | +0.0% | -5.9% | 0.79 | 0.80 | 0.71 |

**Area: count the pixels.** A contour runs through the *centres* of the outermost pixels, so half a
pixel is missing all around. For small particles that is a lot.

**Perimeter: count crossings.** Walking from pixel to pixel along a curved edge makes a staircase, which
is longer than the curve, and a better camera doesn't help: the steps get smaller but there are more of
them. That is why a perfect circle scores only 0.90. **Crofton's formula** takes another route. Lay
parallel lines over the shape and count how often they cross its outline. A longer outline is crossed
more often, and the geometry gives the exact factor. In pixels, a crossing is simply two neighbours
where one is inside and the other is outside. We use lines in four directions.

**Aspect ratio: how far the pixels spread.** Fitting the smallest rectangle fails for particles that are
nearly round. Many rectangles have almost the same area then, so one stray pixel decides which is
smallest, and it can be one turned by 45°:

| True aspect ratio | Largest error: spread | Largest error: rectangle |
|---|---|---|
| 1.0 | 2% | 4% |
| 1.1 | 2% | 9% |
| 1.2 | 2% | 17% |
| 1.5 | 2% | 15% |
| 2.0 | 1% | 9% |

In real photos, with noise, the rectangle was off by up to 30%. Instead we look at *all* pixels. The
**covariance matrix** says how far they spread in x and y. Its two **eigenvalues** are the spread along
the particle's own long and short axis, whichever way it is turned. The square root of their ratio is the
aspect ratio.

### Results on whole photos

80 synthetic photos (normal, noisy, uneven light, out of focus), 3200 particles:

- 20 pixels and larger: every diameter within **2.0%**. The average error is between −0.2% and +0.6%.
- Smaller than 20 pixels: within 5.3%, and about 1% too small on average.

### Why it was designed this way

**Everything goes through a label image.** Day 5's watershed and Day 8's YOLO will give the same kind of
result, so they can all use the same measuring code and be compared fairly. The synthetic truth is a
label image too.

**`diameter`, `length` and `width` are calculated, not stored.** They follow from the area and the aspect
ratio, so they can never contradict them.

**Cut-off particles are left out by default.** Someone who forgets about the edge should get right
sizes, not wrong ones. `include_cut_off=True` brings them back.

### Known limits (be honest about these if asked)

- **Circularity depends a little on the angle.** With only four directions, a flat side that lies exactly
  along one of them is seen 5% too short. A square scores between 0.77 and 0.89 depending on how it is
  turned, and the right 0.79 on average.
- **`length` is for ellipses.** A rectangle of 60 × 30 gets 68 × 34, because that is the ellipse with the
  same area and aspect ratio. Its `diameter` and `aspect_ratio` are right.
- **Leaving out the edge favours small particles**, because a large one touches the edge more often. In an
  image of 640 × 480, about 11% of the 30 px particles are cut off, and 21% of the 60 px ones. This
  matters when particles are large compared with the image.
- Particles that touch are still measured as one. That is Day 5.

### Try it

```bash
pip install -r requirements-dev.txt        # SciPy is new
python -m scripts.compare_formulas
```

### Interview questions for Day 4
1. **Why not use `cv2.contourArea`?**
   The contour goes through the centres of the edge pixels, so half a pixel is lost all around. At 10
   pixels across that is 18% of the area. Counting pixels has no such bias.
2. **What is circularity, and what is difficult about it?**
   `4π · area / perimeter²`: 1 for a circle, less for everything else. The difficulty is the perimeter.
   Following pixels gives a staircase that is too long at any resolution, so we count line crossings.
3. **How do you get the aspect ratio of a tilted particle?**
   From the covariance matrix of its pixel positions. The eigenvalues are the spread along its own two
   axes, so the angle doesn't matter. The ratio is the square root, because spread is a variance.
4. **Why leave out particles at the edge, and what does that cost?**
   Their real size is unknown. The cost is a small bias: large particles are cut off more often, so they
   are slightly under-counted.
5. **How do you know that your measurements are right?**
   They are compared with shapes whose size is known from the formula they were drawn with, first as
   perfect drawings and then as noisy photos.
