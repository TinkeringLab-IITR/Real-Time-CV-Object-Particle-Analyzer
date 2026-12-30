# Particle Size Analyzer — Design Notes & Code Walkthrough

These notes explain *what* each part does and *why* it was designed that way. There is one section per day of work, in
the order in which the project grew. Test counts in a section are from that day.

## Start here

### The whole project in one picture

```
                 ┌─ Classical: mask (Day 3) ─▶ split what touches (Day 5) ─┐
photo or frame ──┤                                                         ├──▶ label image
                 └─ YOLOv8-seg: neural network (Day 8, 25 December) ───────┘        │
                                                                                    ▼
D10 / D50 / D90 ± ◀── sizes in µm (Day 6) ◀── sizes in pixels, cut-off ones left out (Day 4)
```

The **label image** in the middle is the most important idea. It has the size of the photo. Each pixel holds 0 for
background, or the number of the particle it belongs to. Both methods end there, and everything after it is the same.

### One photo, from upload to result

Open these files in this order, and you have followed a photo through the whole program:

| Step | Function | File |
|---|---|---|
| 1. The page asks for a photo and settings | `photo_page` | `ui/photo_page.py`, `ui/inputs.py` |
| 2. The file becomes a grey photo | `read_photo` | `particle_analyzer/images.py` |
| 3. A large photo is shrunk, and the chosen method runs | `segment_photo` | `particle_analyzer/backends.py` |
| 4a. Classical: a mask, then a watershed | `make_mask`, `split_touching` | `preprocessing.py`, `segmentation.py` |
| 4b. Or the neural network | `YoloBackend.segment` | `yolo.py` |
| 5. Decide which particles count, and measure them | `analyze`, `measure_particles` | `analysis.py`, `measurement.py` |
| 6. Pixels become µm | `Calibration.length` | `calibration.py` |
| 7. D10, D50, D90 and their ± | `summarize`, `percentile_uncertainty` | `distribution.py` |
| 8. Outlines, charts, CSV and PDF | `draw_overlay`, `distribution_figure`, `to_csv`, `make_pdf` | `overlay.py`, `charts.py`, `export.py`, `report.py` |

### How to study it

1. Use the app once with both examples, then read the README.
2. Read the files of the table above, with the section of the day next to each one.
3. Cover the answers of the interview questions, and say each answer aloud.
4. Do the *Try it* parts. Changing a number and seeing what breaks teaches more than reading.

**If you have only one hour:** Day 3 (Otsu, uneven light), Day 5 (watershed), Day 6 (D values, bootstrap), Day 9 (fair
comparison) and Day 17 (what is proven and what isn't).

### Words you must be able to explain

| Word | In one sentence | Day |
|---|---|---|
| Ground truth | The known right answer that a result is compared with | 2 |
| Equivalent circular diameter | Diameter of the circle with the same area: `2·√(A/π)` | 2 |
| Otsu's method | Finds the grey level that splits the pixels into the two most uniform groups | 3 |
| Watershed | Floods each particle from its deepest point, and puts the border where the waters meet | 5 |
| IoU | Shared pixels divided by all pixels of two particles; above 0.5 they are the same one | 5 |
| Recall, precision | Share of the real ones that were found; share of the found ones that are real | 5, 9 |
| D50 | Half of the particles (or of the volume) are smaller than this | 6 |
| Bootstrap | Draw again from your own particles to see how much the answer varies | 6 |
| Fine-tuning | Training a finished network further on your own photos | 8 |
| Non-maximum suppression | Removes the doubles when a network finds a particle several times | 25 Dec |
| Coverage | How often the truth lies within the ± | 17 |

### Numbers to remember

| Number | What it is |
|---|---|
| within 1% | D values on drawn images, 600 particles, classical method |
| 2.8% | D50 error of YOLO in a typical real photo (25 photos of metal powder) |
| 94% / 52% | Particles found on those photos: YOLO / classical |
| 85% | How narrow a neck must be, compared with the particle, to cut there |
| 0.5 | Overlap (IoU) above which two outlines are the same particle |
| 102 / 25 | Photos for training / for testing |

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
shrinking and has nothing to grow back from; a particle returns to its size. Then holes are filled,
because clear crystals often have a bright spot in the middle. A hole is a black area that doesn't reach
the edge of the photo. (Since 30 December there is one more step, `find_view`, for photos with a black
surround: see *Day 19, part 4*.)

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
files. Dividing by 256 would make them almost black. Single stuck pixels are left out of the stretching (Day 19, part 2).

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
- **Holes between particles.** A gap completely surrounded by touching particles is filled in too.
  Day 5 adds a setting for that, `fill_holes`.
- Touching particles come out as one blob. Day 5 separates them.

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

**Everything goes through a label image.** Day 5's watershed and Day 8's YOLO give the same kind of
result, so they all use the same measuring code and can be compared fairly. The synthetic truth is a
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
pip install -r requirements-dev.txt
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

---

## Day 5 — Separating particles that touch

### What was built

```python
labels = split_touching(mask)     # used instead of label_blobs(mask)
```

![Before and after splitting](images/splitting.png)

This image has 90 particles. Counting white areas gives 74; after splitting it is 88. (Look in the middle:
the orange shape is three particles that overlap so much that they stay together.)

### Files

| File | What it does |
|---|---|
| `particle_analyzer/segmentation.py` | `split_touching`, and `_lake_centres`, which decides how many particles there are. |
| `particle_analyzer/evaluation.py` | `compare_labels`: scores a result against the truth. Day 9 uses it to compare with YOLO. |
| `particle_analyzer/preprocessing.py` | New setting `fill_holes`, explained below. |
| `scripts/compare_splitting.py` | Makes the table and the picture. |
| `tests/test_segmentation.py`, `tests/test_evaluation.py` | Two discs, where geometry gives the answer; then whole photos. |

### How the watershed works

**1. Depth.** For every white pixel, the **distance transform** gives the distance to the nearest black
pixel. In the middle of a particle that is half of its width. At the neck between two touching particles it
is only half of the width of the neck. So the mask becomes a landscape of lakes: deep in the middle of
each particle, shallow at the necks.

**2. Starting points.** One per particle, at the deepest place. This is the difficult step.

**3. Flood.** Water rises from all the starting points at once. Where two waters meet, there is the
border. That is the **watershed**.

### The difficult step: how many particles are there?

The number of starting points decides everything. Too few, and particles stay merged. Too many, and
single particles are cut up, because a slightly bumpy outline creates several local maxima of depth.

**The textbook recipe** uses one cut-off: everything deeper than half of the *largest* depth in the image is
a starting point. One large particle then sets the standard for all, and every particle less than half its
size simply disappears.

**Ours** asks about each maximum separately: *to get from here to a deeper place, how narrow is the neck
on the way?* It only counts as a particle if the neck is narrower than **85%** of its own width. That is a
ratio, so it means the same for a 10 px particle and a 200 px one.

**How the code does it** (`_lake_centres`):

1. Take the logarithm of the depth. Then "85% of" turns into "lower by a fixed step", because
   `log(0.85 · d) = log(d) + log(0.85)`.
2. Lower the whole landscape by that step.
3. Let it grow back up, but a place can only get as high as the route to it allows
   (*morphological reconstruction*). A small bump next to a higher peak drowns: the higher peak's level
   spreads over it. A real particle behind a narrow neck keeps its own peak.
4. The maxima that are left are the starting points.

### Results

Each cell: true particles found / found particles that are real / typical (median) error of the diameter.
8 images per row; the particles are about 30 px across.

| Scene | One blob, one particle | Textbook watershed | `split_touching` |
|---|---|---|---|
| Apart | 100.0% / 100.0% / 0.1% | 75.9% / 100.0% / 5.9% | 100.0% / 100.0% / 0.1% |
| Apart, long (3 : 1) | 100.0% / 100.0% / 0.2% | 66.7% / 91.4% / 6.3% | 100.0% / 100.0% / 0.2% |
| Touching | 97.4% / 99.7% / 0.1% | 64.2% / 97.5% / 5.6% | 100.0% / 100.0% / 0.1% |
| Overlap up to 6 px | 81.4% / 97.3% / 0.2% | 62.5% / 97.8% / 5.6% | 99.9% / 100.0% / 0.2% |
| Same, round only | 70.6% / 94.1% / 0.2% | 63.2% / 98.5% / 5.8% | 96.8% / 99.4% / 0.3% |
| Same, noisy | 79.2% / 96.3% / 0.4% | 62.2% / 98.2% / 5.7% | 99.7% / 100.0% / 0.4% |
| Same, mixed sizes | 78.9% / 97.5% / 0.3% | 18.4% / 96.7% / 3.5% | 97.8% / 100.0% / 0.3% |
| Overlap up to 10 px | 68.8% / 93.4% / 0.2% | 60.8% / 95.8% / 5.8% | 94.6% / 99.4% / 0.3% |

With this cut-off the textbook recipe is worse than doing nothing. It loses small particles, and OpenCV
draws a line of "border" pixels around every particle, which takes about 6% off each diameter.

To be fair to it, we also tried other cut-offs, from 10% to 70% of the largest depth. The best one for
overlapping particles, 30%, finds 92%. But the same 30% finds only 53% when sizes are mixed, and there no
value does better than 81%. One cut-off can't suit all sizes, and that is the real problem.

**Why 85%?** Ratios from 60% to 90% were tried. Lower ones left more particles merged. At 90%, single
particles began to be cut up. We also tried single grains that are not ellipses: at 85%, slightly lumpy
ones were never cut, but 2% of the very lumpy ones were, and 4% of tiny grains with corners (16 px).

### Filling holes: a question the program can't answer

Day 3 fills every hole in the mask, because clear crystals often have a bright spot. But in a crowded
image a hole can also be a **gap** between three particles that touch. When half of the image is
covered, filling the gaps hurts:

| Crowded image | Found | Correct |
|---|---|---|
| `fill_holes=True` | 86.0% | 97.4% |
| `fill_holes=False` | 94.6% | 99.3% |

We tried to tell the two apart automatically: by the shape of the hole, and by whether several particles
meet there. Small gaps are as round as bright spots, and the second idea needs the answer (which
particles are there?) before the question. Nothing worked for both kinds of image. A person sees at a
glance whether the particles are clear or solid, so it is a setting. Filling is the default.

### A trap worth remembering

scikit-image has a ready-made function, `h_maxima`, for the "stands out by at least h" step. With decimal
numbers it gave 97 starting points for 90 particles, with no error or warning. The version written out
here gave 90 on the same image. Testing against ground truth is what showed it.

### How `compare_labels` scores a result

A found particle is correct if its **IoU** with a true one is above 0.5: pixels in both, divided by pixels
in either. Above one half, it can only match one true particle, so nothing is counted twice. Then:

- **recall** = correct / true particles. Falls when particles are missed or merged.
- **precision** = correct / found particles. Falls when particles are invented or cut up.

### Known limits (be honest about these if asked)

- **Deep overlaps stay merged.** For two equal discs the neck is 85% wide when the centres are about one
  radius apart. Closer than that, it counts as one particle.
- **Overlapped particles are measured too small**, because the covered part can't be seen.
- **Particles with a real waist**, like a peanut, are cut in two. Lower `neck_ratio` for those.
- **Very small particles** (under about 15 px) are drawn with so few pixels that the neck ratio is rough.
- **Speed.** 640 × 480 takes 0.04 s, 1920 × 1440 takes 0.8 s and 12 megapixels takes 5 s.
  Since Day 15, large photos are split on a smaller copy, which is much faster.

### Try it

```bash
pip install -r requirements-dev.txt
python -m scripts.compare_splitting
```

Change `NECK_RATIO` in `segmentation.py` to `0.6`, then to `0.95`, and look at the picture each time.

### Interview questions for Day 5
1. **Explain the watershed algorithm.**
   Turn the mask into a landscape with the distance transform, deep in the middle of each particle. Let
   water rise from one starting point per particle. Where two waters meet is the border.
2. **What is over-segmentation, and how do you prevent it?**
   One particle being cut into several, because a bumpy outline gives several local maxima. We only keep
   a maximum if the neck to a deeper one is narrower than 85% of its own width.
3. **Why a ratio, and not a fixed number of pixels?**
   A 3 px dent is a lot for a 10 px particle and nothing for a 200 px one. A ratio works for both, and the
   logarithm turns it into a simple subtraction.
4. **What are precision and recall here?**
   Recall is the part of the true particles that we found; merging lowers it. Precision is the part of our
   particles that are real; cutting up lowers it. You need both, because each is easy to get alone.
5. **What is IoU, and why 0.5?**
   Intersection over union: shared pixels divided by all pixels of the two. Above 0.5 a found particle can
   match only one true particle, so the matching is never ambiguous.

---

## Day 6 — From pixels to microns, and from a list of sizes to a distribution

### What was built

```python
from particle_analyzer.calibration import Calibration
from particle_analyzer.distribution import histogram, percentile_uncertainty, summarize

calibration = Calibration.from_scale_bar(bar_pixels=200, bar_microns=100)   # 0.5 µm per pixel, ±0.7%
diameters = calibration.length([p.diameter for p in particles])               # now in µm

summary = summarize(diameters, "volume")       # count, D10, D50, D90, mean, span
bars = histogram(diameters, bins=20)            # share of particles in each size bin
d50_error = percentile_uncertainty(diameters, 50, "volume", calibration.relative_uncertainty)
d50_error.sampling, d50_error.scale, d50_error.total
```

### Files

| File | What it does |
|---|---|
| `particle_analyzer/calibration.py` | `Calibration`: µm per pixel, and how sure we are of it. Made from a scale bar, or from the two ends of one. |
| `particle_analyzer/distribution.py` | D values, span, means, histogram, cumulative curve, and the uncertainty of a D value. |
| `scripts/size_distribution.py` | Runs the whole pipeline on 10 synthetic images and compares with the truth. |
| `tests/test_calibration.py`, `tests/test_distribution.py` | Small examples worked out by hand, a theory check, and the whole pipeline. |

### Calibration

An image has no units. Photograph something of known length (the scale bar the microscope software
draws, or a **stage micrometer**: a glass slide with lines exactly 10 µm apart), count how many pixels it
covers, and divide: 100 µm over 200 pixels is **0.5 µm per pixel**.

Lengths scale by that number, areas by its square: one pixel is a square of 0.5 × 0.5 = 0.25 µm².

**How sure are we of the scale?** Each end of the bar is read to about one pixel, because its edges are
blurred. The two ends are read independently, so the errors don't simply add: they add like the sides
of a right triangle (**in quadrature**), √(1² + 1²) = 1.4 pixels. On a 200 px bar that is **0.7%**. If the
bar itself has a tolerance (a micrometer's certificate might say ±1 µm per 100 µm), that is a second,
independent error and is added in quadrature too: 3% and 4% make 5%.

Two lessons follow from the formula `1.4 / bar length`:

- **Use the longest bar you can.** A bar 10 times longer gives a 10 times smaller error.
- **It is systematic.** A wrong scale makes *every* particle too large by the same factor. Measuring
  1000 particles instead of 100 doesn't help at all. That is why it is reported separately.

### D10, D50, D90 and span

Sort the particles by size. **D50** is the size that half of them are below; D10 and D90 the same for
10% and 90%. **Span** = (D90 − D10) / D50 says how wide the distribution is compared with its middle:
about 1 for a typical powder, small for a very uniform one.

The span has no unit, and that gives a useful fact: a wrong scale multiplies D10, D50 and D90 by the
same factor, so **the span doesn't change at all**. There is a test for that.

**How exactly is a percentile read?** With 4 particles, each one covers 25% of the stack. We say a
particle sits in the *middle* of its step (12.5%, 37.5%, 62.5%, 87.5%) and draw straight lines in between.
So D50 of 1, 2, 3, 4 is 2.5. With equal weights this is a known rule, the **Hazen** percentile
`(i − ½) / n`, and a test checks our answer against `np.percentile(..., method="hazen")`. It treats the
smallest and the largest particle the same way, and it works unchanged when particles have different
weights, which is what we need next.

### Number-weighted or volume-weighted?

| Weighting | Each particle counts | D50 means | Mean |
|---|---|---|---|
| number | once | half of the **particles** are smaller | D[1,0] = Σd / n |
| volume | by its volume, d³ | half of the **material** is in smaller particles | D[4,3] = Σd⁴ / Σd³ |

(For a sphere the volume is π/6 · d³, but π/6 is the same for every particle and cancels out.)

The difference is large. 99 particles of 10 µm and one of 100 µm: the number D50 is 10 µm, but the big
one holds 1000 / 1099 = 91% of the volume, so the volume D50 is near 100 µm. A chemist cares about the
material (how fast it dissolves, how it flows), and **laser diffraction**, the usual lab instrument,
reports volume. A microscope naturally counts particles. So we give both, and say which one we mean.

**A theory check.** For log-normal sizes there is an exact formula (the **Hatch–Choate** relation): if the
number median is m and the spread of ln d is s, the volume median is `m · exp(3s²)`. A test draws 200 000
log-normal sizes and checks our volume D50 against the formula, to 1%. This checks the code with
something that doesn't use the code.

### Histogram

`histogram` gives the share of particles (or of volume) in each size bin, adding up to 100%. The bins
are **logarithmic** by default: each one is the same *factor* wider than the one before (10, 12.6, 15.8,
20 ...), not the same number of µm. Sizes spread over factors, so a log-normal powder gives a symmetric
bell, and the small particles aren't squeezed into the first bar. ISO 9276-1 draws it this way too.

You can also pass the bin edges yourself, to put two samples on the same bins. Particles outside those
edges still count in the total, so the bars then add up to less than 100%. That is on purpose: the
missing part stays visible instead of being spread over the other bars.

`cumulative_curve` gives the staircase that the D values are read from. Day 11 plots both.

### Uncertainty of a D value: the bootstrap

We measured a few hundred particles, not all the billions in the jar. Another photo of the same powder
would give a slightly different D50. How different?

There is a formula for the median of normal data, but not for a volume-weighted D90 of a log-normal
powder. The **bootstrap** needs no formula: from our n particles, draw n at random *with repeats*,
work out D50 again, and do that 500 times. The spread (standard deviation) of those 500 answers shows
how much the result depends on which particles we happened to catch. A test checks it against the
known formula for the median, `√(π/2) · σ / √n`, where that formula exists: they agree to 15%.

The two uncertainties are independent, so the total is again in quadrature:
`total = √(sampling² + scale²)`.

### Results

`python -m scripts.size_distribution`: 10 images, 600 particles of 15 µm median, touching allowed, scale
read from a 200 px bar.

| Weighting | Value | True | Measured | ± sampling | ± scale | Error |
|---|---|---|---|---|---|---|
| number | D10 | 9.59 µm | 9.51 µm | 0.23 | 0.07 | -0.9% |
| number | D50 | 14.74 µm | 14.70 µm | 0.26 | 0.10 | -0.2% |
| number | D90 | 23.18 µm | 23.18 µm | 0.78 | 0.16 | -0.0% |
| number | span | 0.922 | 0.930 | | | +0.8% |
| volume | D10 | 13.64 µm | 13.61 µm | 0.20 | 0.10 | -0.2% |
| volume | D50 | 21.08 µm | 21.11 µm | 0.65 | 0.15 | +0.1% |
| volume | D90 | 33.50 µm | 33.54 µm | 2.77 | 0.24 | +0.1% |
| volume | span | 0.942 | 0.944 | | | +0.2% |

Every error is well inside the uncertainty we report, which is what an honest ± should do. (One lucky sample proves
little. Day 17 repeats this 400 times, and finds that the ± of the volume D90 is too small.) Two more
things to notice: the sampling error is larger than the scale error here, and the volume D90 is the
least certain number, because it is decided by the few largest particles.

How many particles do you need? The sampling uncertainty of D50 falls like 1 / √n:

| Particles | Number D50 ± | Volume D50 ± |
|---|---|---|
| 25 | 11.9% | 10.0% |
| 100 | 4.1% | 6.2% |
| 400 | 2.1% | 4.4% |

So one photo with 25 particles is a rough guess. For a volume D50 within a few percent you need several
hundred particles, which means several photos. The video mode on Day 13 helps exactly with that.

### Why it was designed this way

**Calibration is its own small class.** The scale and its uncertainty always travel together. The app
(Day 11) makes one with `from_scale_bar`. `from_points` does the same for a bar that lies at an angle. The app
doesn't use it, because microscopes draw the bar horizontally.

**The distribution functions don't know about pixels or µm.** They take any list of diameters. So they
can be tested with small numbers worked out by hand, and used before and after calibration.

**One percentile rule for both weightings.** "Each particle sits in the middle of its step" works for
equal and unequal weights alike, so number and volume D values come from the same ten lines.

**Sampling and scale uncertainty are kept apart.** They behave differently: more particles shrink one
and not the other. A user who sees which one dominates knows what to improve.

### Known limits (be honest about these if asked)

- **Volume from a 2-D picture is a guess.** We see an outline and assume a sphere with the same area. For
  flat or needle-like crystals the real volume is different, so compare volume D values with laser
  diffraction with care.
- **The bootstrap assumes the particles in the photo are a fair sample of the powder.** If big particles
  settle at the bottom of the slide, or the edge rule leaves out more large ones (Day 4), no statistics
  can see that.
- **A scale bar drawn by software** is only as right as the microscope's own calibration. A stage
  micrometer is better.

### Try it

```bash
python -m scripts.size_distribution
```

Change `size_spread` in `SCENE` to `0.6` and see how much further apart the number and volume D values
move, and how much less certain the volume D90 becomes.

### Interview questions for Day 6
1. **How do you convert pixels to microns, and what is the uncertainty?**
   Divide the bar's length in µm by its length in pixels. Each end is read to about a pixel, so the error is
   √2 pixels over the bar length: 0.7% for a 200 px bar. Areas use the square of the scale.
2. **What are D10, D50, D90 and span?**
   The sizes below which 10%, 50% and 90% of the particles (or volume) lie. Span = (D90 − D10) / D50,
   the width of the distribution compared with its middle. It has no unit, so a wrong scale doesn't change it.
3. **Number-weighted versus volume-weighted: which one and why?**
   Number counts particles; volume counts material, d³ each. A few large particles hardly change the
   first but dominate the second. Laser diffraction reports volume, so we give both and say which.
4. **How do you know how certain your D50 is?**
   Two parts. Sampling, by the bootstrap: resample our particles with repeats 500 times and look at the
   spread of D50. Scale: the calibration's relative error times D50. They are independent, so add in quadrature.
5. **Why can't measuring more particles fix a calibration error?**
   It is systematic: every particle is wrong by the same factor, so averaging doesn't cancel it. Only a
   better calibration does: a longer bar, a certified micrometer.

---

## Day 7 — Reading a real, hand-labelled dataset

### What was built

```python
from particle_analyzer.dataset import load_dataset

for sample in load_dataset("data/raw/my-dataset", split="valid"):
    sample.image       # the photo, as stored
    sample.outlines    # the particles a person outlined, as polygons in pixels
    sample.labels      # the same as a label image: 0 = background, 1, 2, 3 ... = particles
```

The label image is exactly the kind that `split_touching` makes and that the synthetic images give. So
on Day 9 the same `compare_labels` scores the classical method and YOLO against a person's outlines.

How to choose and download a dataset, and what its licence asks of us, is in
[DATASET.md](DATASET.md).

### Files

| File | What it does |
|---|---|
| `particle_analyzer/dataset.py` | Reads and writes the YOLO segmentation format: photos, outline files and `data.yaml`. |
| `particle_analyzer/synthetic.py` | New: `Particle.outline()` gives a 64-corner polygon around each drawn ellipse. |
| `scripts/dataset_summary.py` | Prints what is in a downloaded dataset: photos, particles, sizes, overlaps. |
| `scripts/make_synthetic_dataset.py` | Writes synthetic photos in the same format, to try everything without a download. |
| `docs/DATASET.md` | What to look for on Roboflow Universe, how to export, and the licence table. |
| `tests/test_dataset.py` | Small files written by hand, and a round trip: synthetic photo → dataset → back. |

### The format

Roboflow's "YOLOv8" export, and what Ultralytics trains on:

```
data.yaml                 class names
train/images/a.jpg        a photo
train/labels/a.txt        its outlines: same name, .txt
valid/...  test/...
```

One line per particle: the class number, then the corners of the outline as `x y` pairs.

```
0 0.412 0.300 0.418 0.296 0.425 0.301 ...
```

The numbers are **fractions** of the image width and height, not pixels, so the labels stay right if the
photo is resized.

### How it works

**1. Find the photos.** `find_images` looks in `valid/images` (Roboflow's layout) and in `images/val`
(Ultralytics' own). Roboflow says "valid" and Ultralytics "val", so both names are accepted. The photos
are sorted by name, so the order is the same on every computer.

**2. Find each photo's labels.** `label_path` replaces the *last* folder called `images` with `labels`
and the ending with `.txt`. That is the rule Ultralytics uses. "Last" matters if a folder higher up is
also called `images`. A photo with no label file is a photo with no particles, which is allowed.

**3. Read the outlines.** `read_outlines` turns each line into an `Outline`: fractions times the width
and height, minus half a pixel (see below). It refuses lines that are boxes (exactly 4 numbers) or that
don't form x y pairs of at least 3 corners, and says which file and line. Corners a hair outside the image
(hand-drawn outlines often are) are moved onto the edge.

**4. Paint them.** `outlines_to_labels` gives every pixel whose *centre* is inside outline number k the
value k, using scikit-image's `polygon`. Where two outlines overlap, the later one wins, like a particle
lying on top of another.

**5. One photo at a time.** `load_dataset` is a **generator** (it uses `yield`): each photo is loaded when
the loop asks for it. A dataset of 2000 photos doesn't have to fit in memory.

### Half a pixel

In this project, (0, 0) is the **centre** of the top left pixel: that is what `np.indices` and the mean of
pixel positions give. The YOLO fractions measure from the **outer edge** of the image: 0 is the left side
of the first pixel. The centre of the first pixel is half a pixel in from that edge. So

```
x in our pixels = fraction × width − 0.5
```

Without the 0.5, every outline would be painted half a pixel off. That doesn't change sizes, but it does
change which pixels count as inside, and so the IoU on Day 9. A test checks it with numbers worked out
by hand, and the round trip (below) checks that writing and reading undo each other.

### The shoelace formula

The true size of an outlined particle could be read from the painted pixels. But the polygon itself has
an exact area, without pixels: walk round the corners and add up `x₁·y₂ − x₂·y₁` for every side. Half of
the total is the area. (Each term is twice the area of the triangle between that side and the point (0, 0).
Going round the polygon, the triangles outside it are counted once forwards and once backwards and
cancel.) The absolute value makes the direction of the walk not matter. `Outline.diameter` then uses
the same `2·√(A/π)` as everything else.

### The round trip test

The best test of a reader is a writer. `save_labelled_image` writes a photo and its outlines in the same
format, and `Particle.outline()` gives each synthetic ellipse as a 64-corner polygon. The test writes
four synthetic photos as a dataset, reads them back, and compares with the original truth:

- every particle is found again (recall and precision 100%), each diameter within 2%;
- the polygon diameters agree with the drawn ellipses to 0.1%. A polygon with 64 corners has 0.16% less
  area than the ellipse around it, which is 0.08% in diameter.

So when Day 9 finds an error on a real dataset, it is the method's error, not the reader's.

### Why it was designed this way

**Turn outlines into a label image, the same as everything else.** Then one scoring function compares
every method with every kind of truth: synthetic, hand-labelled, and later YOLO's own.

**Keep the outlines too.** The polygon gives the exact area the person drew, and Day 8 needs outlines to
train YOLO.

**Refuse box labels loudly.** A box gives no size. Quietly turning boxes into rectangles would produce
numbers that look like results and aren't.

**`data.yaml` with paths next to it.** We write `train: train/images`, relative to the folder that holds
`data.yaml`. Ultralytics then finds the photos wherever the folder is moved. (Roboflow's own exports often
say `../train/images`, which works only from one particular folder.)

**Datasets stay out of git.** They are large, and many licences don't allow re-publishing the photos.
`data/raw/` is in `.gitignore`; DATASET.md says where to put the files and how to credit them.
(The one exception is the dataset of part 2, whose licence allows it.)

### Known limits (be honest about these if asked)

- **Stretched photos.** Many Roboflow versions resize every photo to 640 × 640 by *stretching* it. Circles
  become ellipses and sizes change. DATASET.md says how to avoid it; it can't be undone afterwards.
- **A person's outline is not the truth either.** It is usually a pixel or two too large or too small, and
  different people draw differently. On real data we measure agreement with a person, not accuracy.
- **Overlaps lose information.** Where two outlines overlap, the covered part of the lower one is lost in
  the label image. `Outline.area` still has the full drawn area.
- **The tests use synthetic photos** that they write themselves. The real dataset comes in part 2.

### Try it

```bash
python -m scripts.make_synthetic_dataset data/raw/synthetic --images 40
python -m scripts.dataset_summary data/raw/synthetic
```

Open one of the `.txt` files in `data/raw/synthetic/train/labels/` and find a particle's corners by hand.

### Interview questions for Day 7
1. **What does a YOLO segmentation label file contain?**
   One line per object: the class number, then the outline's corners as x y pairs, as fractions of the
   image width and height between 0 and 1. The file has the same name as the photo.
2. **Why convert the outlines to a label image?**
   It is the same form as the watershed's result and the synthetic truth, so one scoring function
   (IoU matching, recall, precision, size error) compares everything fairly.
3. **What is the shoelace formula?**
   The area of a polygon from its corners: half the absolute sum of x₁·y₂ − x₂·y₁ over all sides. It is
   exact, so the true size doesn't depend on how the outline is painted into pixels.
4. **Why the half-pixel shift?**
   YOLO measures from the outer edge of the image, our code from the centre of the first pixel. Without
   the shift, every outline is painted half a pixel off, which changes the IoU.
5. **What must you check before using a Roboflow dataset?**
   That it has outlines and not only boxes, that every particle is outlined, that the version doesn't
   stretch the photos, and the licence: CC BY needs credit, a link to the licence and a note of changes;
   no licence means we may not use it.

## Day 7, part 2 — The real dataset arrives (in COCO format)

### What was built

The dataset is **particleSegmentation** by particleResearch (Roboflow Universe, CC BY 4.0): 127
scanning electron microscope (SEM) photos of metal powders, with **7086 particles outlined by hand**.
Some powders are smooth spheres, some are spheres with small "satellite" particles stuck on, some are
jagged flakes: a good mix for testing.

Roboflow offered "YOLOv8" for this project only under *Convert To Object Detection*, which replaces
every outline with a box, and a box tells you nothing about size. So it was exported as **COCO
Segmentation**, which keeps the outlines, and a converter turns it into the YOLO layout that the rest of
the project (and YOLOv8-seg training on Day 8) already reads.

```bash
python -m scripts.convert_coco data/powder-sem/train/_annotations.coco.json data/raw/powder-sem --valid 0.2
python -m scripts.dataset_summary data/raw/powder-sem
```

```
Classes: ['Powder']
train: 102 photos, 5337 particles     diameter in pixels: D10 22.2, D50 71.8, D90 140.0
valid: 25 photos, 1749 particles      diameter in pixels: D10 27.2, D50 70.7, D90 133.0
```

### Files

| File | What it does |
|---|---|
| `particle_analyzer/coco.py` | `read_coco` reads the JSON; `convert_coco_to_yolo` writes the YOLO layout. |
| `particle_analyzer/dataset.py` | `write_label_file` split out of `save_labelled_image`, so both writers share it. |
| `scripts/convert_coco.py` | The command above. |
| `data/powder-sem/` | The export exactly as downloaded, plus `ATTRIBUTION.md`. |
| `tests/test_coco.py` | 10 tests, below. |
| `docs/DATASET.md` | The dataset table filled in, the COCO route, and the known problems. |

### How COCO stores outlines

One JSON file with three lists that point at each other by number:

```json
"categories":  [{"id": 0, "name": "particle-XSeX"}, {"id": 1, "name": "Powder"}]
"images":      [{"id": 0, "file_name": "Cu-Ni-Powder_250x_6....jpg", "width": 1024, "height": 768}]
"annotations": [{"image_id": 0, "category_id": 1, "segmentation": [[784.0, 306.0, 790.5, 301.0, ...]]}]
```

Two differences from YOLO's label files:

| | YOLO `.txt` | COCO `.json` |
|---|---|---|
| Corners in | fractions of the image size (0 to 1) | pixels |
| Classes | numbered 0, 1, 2, ... | any ids, with names |
| Where | one text file per photo | one file for all photos |

Both measure from the outer top left corner of the image, so a COCO corner becomes one of our points by
subtracting **half a pixel** (our (0, 0) is the centre of the first pixel, as on Day 7). The overlay
check below shows the outlines sit exactly on the particle edges.

### Design choices

**Convert once, instead of teaching every function two formats.** After conversion, the loader, the
summary script, the evaluation and the YOLO training all see one format. A second format is one module,
not a change everywhere.

**Only categories that are used become classes.** Roboflow adds a category named after the project
("particle-XSeX") that no outline uses. Keeping it would make "Powder" class 1 and add an empty class
0 that YOLO would try to learn. So used categories are numbered from 0, in id order: "Powder" is 0.

**An outline in pieces keeps its largest piece.** COCO allows one particle to be several polygons (when
something lies across it). Our label image has one polygon per particle, so we keep the largest piece and
*count* how often it happened, so it is reported rather than hidden. In this dataset: never.

**Masks without polygons ("RLE") are refused** with a message saying what to export instead, rather than
silently giving a particle with no shape.

**Photos are copied byte for byte.** Decoding a JPEG and saving it again would compress it a second time
and change pixel values a little. `shutil.copyfile` keeps the file exactly as labelled.

**A fixed-seed split: 102 train, 25 valid.** The export had every photo in "train". A random choice with
`seed=0` picks the same 25 photos on every computer, so results stay comparable from day to day.

**The export is kept in git** (16 MB). CC BY 4.0 allows sharing with credit, so `ATTRIBUTION.md` sits next
to it and the README carries the credit line. Without it, the scheduled builds, CI and the deployed app
could never reach the photos. `data/raw/` (the converted copy) stays out of git, since it can always be
made again.

### Checking it is right

- **By eye:** outlines drawn over two validation photos lie exactly on the particle edges, on both the
  jagged and the round powders. A half-pixel or x/y mix-up would show at once.
- **By test:** squares written as COCO, converted and loaded again come back with exactly the right area
  and corner positions; class numbering, grouping by photo, sorting, pieces, refused masks, the split
  and the byte-for-byte copy each have a test. 234 tests pass in total.

### Known limits (be honest about these if asked)

- No µm per pixel is stored. Comparing methods in pixels doesn't need it; sizes in µm need the scale bar
  read with the Day 6 calibration.
- 36 outlines are under 5 pixels and 307 under 15. The classical pipeline ignores specks that small on
  purpose, so Day 9 reports results with and without them.
- Particles cut by the photo edge are outlined; our measurement drops them, so Day 9 must drop them
  from the hand labels too.
- Photos come in series of the same powder, so a random split puts similar photos in both parts and
  makes a trained model look slightly better than on a truly new powder.

### Interview questions for Day 7, part 2
1. **Why export COCO Segmentation instead of YOLOv8?**
   For this project Roboflow listed YOLOv8 only as "Convert To Object Detection", which turns outlines
   into boxes. Boxes give position, not size. COCO kept the polygons; we convert them ourselves.
2. **How do you turn a COCO corner into the project's pixel coordinates?**
   COCO measures in pixels from the image's outer corner; we measure from the centre of the first
   pixel. Subtract 0.5 from x and y.
3. **Why drop unused categories when numbering classes?**
   Roboflow adds a project-name category with no outlines. Keeping it creates an empty class 0 and makes
   the real class 1; YOLO would waste effort on a class that never appears.
4. **Why a fixed random seed for the train/validation split?**
   So everyone, and every later run, gets the same 25 validation photos. Otherwise scores change just
   because different photos were chosen.
5. **Is it allowed to put the dataset in a public repository?**
   Yes for CC BY 4.0, if we credit the creator, link the licence and say what we changed. That is in
   `ATTRIBUTION.md`, the README and `DATASET.md`. Without a licence it would not be allowed.

## Day 8 — A second way to find particles: YOLOv8-seg

### What was built

A neural network that finds particles in SEM powder photos, behind **the same interface** as the classical
way. Both are called a *backend*: photo in, label image out.

```python
from particle_analyzer.backends import ClassicalBackend
from particle_analyzer.yolo import YoloBackend

labels = ClassicalBackend().segment(image)     # threshold + watershed (Days 3 and 5)
labels = YoloBackend.load().segment(image)     # neural network
particles = measure_particles(labels)          # the same from here on
```

The network is YOLOv8n-seg, the smallest of its family (3.4 million weights). It was published trained on
everyday photos (people, cars, cups), and has never seen a powder. We trained it further on our 102
training photos. That is called **fine-tuning**: it already knows edges, curves and textures, and only has to
learn which ones make a particle.

### Files

| File | What it does |
|---|---|
| `particle_analyzer/backends.py` | `Backend`, the interface, and `ClassicalBackend`. |
| `particle_analyzer/yolo.py` | `YoloBackend`: runs the network and turns its masks into a label image. Rewritten on 25 Dec, see [YOLO without PyTorch](#25-december--yolo-without-pytorch-so-that-it-runs-online). |
| `scripts/train_yolo.py` | The fine-tuning. |
| `models/powder-yolov8n-seg.pt` | The trained weights (7 MB), in git so that the app can use them. |
| `requirements-yolo.txt` | Ultralytics and PyTorch, only for training. |
| `tests/test_backends.py` | 15 tests, most of them with a pretend network. |

### How YOLOv8-seg finds particles

1. **One look.** The photo is scaled to 640 pixels and goes through the network once. (YOLO = "You Only Look
   Once". Older methods looked at thousands of small crops.)
2. **Many proposals.** For thousands of places in the photo, the network predicts: is there a particle here,
   how sure am I (the *confidence*), and which box is around it?
3. **Masks from building blocks.** The network also draws 32 rough pictures of the whole photo, called
   *prototypes*. For each proposal it predicts 32 numbers: how much of each prototype to add up. The sum, cut
   off at the box, is the mask of that particle. That is much cheaper than drawing every mask on its own.
4. **Removing doubles.** Several places propose the same particle. *Non-maximum suppression* keeps the most
   confident one and drops the others whose boxes overlap it too much.

### From masks to a label image

`segment` gives each mask a number. Two masks may overlap, but a pixel in a label image has one number,
so the **more confident** particle gets it. The masks are painted from the least to the most confident, and
later ones cover earlier ones.

Three settings that matter:

- `MAX_PARTICLES = 1000`. The usual limit is 300 objects. One of our photos has 351 particles, and the rest would
  be missing without any warning.
- The masks are drawn in the size of the photo, not of the 640 pixel copy. We measure areas, so the edge matters.
- `confidence=0.25`. The usual value. It was not adjusted on the validation photos.

### Why it was designed this way

**An interface instead of `if method == "yolo"` everywhere.** `Backend` is a `Protocol`: any class with a `name`
and a `segment` method fits, without inheriting from anything. The app (Day 10) shows a list of backends and
the rest of the code never asks which one it is.

**The network never judges itself.** Ultralytics normally checks the validation photos after each epoch and
keeps the epoch that did best on them. But then those photos helped to choose the model, and a score on them
is too good. So we switched that off (`val=False`), fixed the number of epochs beforehand and kept the last
one.

**Mirrored photos as extra training material.** 102 photos are few. Mirroring them left-right and upside-down is
honest extra variety here, because a powder has no "up". (For street photos, upside-down cars would hurt.)

**PyTorch is only for training.** It is over 1 GB. At first it was also needed to use the network, so YOLO was an
optional extra. Since 25 December it isn't (see that section).

**A pretend network in the tests.** `YoloBackend` receives its model from outside, so a test can hand it a small
fake that returns known masks. The tests then check *our* code (numbering, overlaps, 16-bit photos, nothing
found) in milliseconds. One more test runs the real network.

**The weights are in git.** 7 MB, and without them neither the app nor the next build could run YOLO. Other
`.pt` files are still ignored.

### Try it

```bash
pip install -r requirements-yolo.txt
python -m scripts.convert_coco data/powder-sem/train/_annotations.coco.json data/raw/powder-sem --valid 0.2
python -m scripts.train_yolo data/raw/powder-sem      # optional: about an hour without a graphics card
```

### Known limits

- Trained on one kind of picture: bright metal powders in an electron microscope. For dark crystals under an
  optical microscope it would need its own training photos.
- Photos are scaled to 640 pixels, so in a 1024 pixel photo a 15 pixel particle is only 9 pixels wide for the
  network.
- **Licence:** Ultralytics YOLOv8 and its published weights are under AGPL-3.0. Fine for an open project like
  this one; a company using it in a closed product would need their paid licence.

### Interview questions for Day 8
1. **What is fine-tuning, and why not train from zero?**
   Start from weights that already recognise edges and textures, and train further on your own photos. From
   zero, 102 photos would be far too few.
2. **How does YOLOv8-seg make a mask?**
   It draws 32 prototype pictures once per photo, and predicts 32 weights for each particle. The weighted sum,
   cut off at the particle's box, is its mask.
3. **What does the confidence setting do?**
   It is the lowest certainty at which a proposal counts. Lower finds more particles but also more false ones.
4. **Why did you turn off validation during training?**
   It would pick the best epoch using the validation photos, and those must judge the result later. A judge
   shouldn't help to choose the winner.
5. **How do you test code around a neural network without the network?**
   Pass the model in from outside. A test passes a fake with known masks and checks our own code exactly. How
   good the network itself is, is a separate measurement on real photos (Day 9).

## Day 9 — Classical against YOLO, on real photos

### What was built

Both backends measured the 25 validation photos, and the results were compared with the hand-drawn outlines.

```bash
python -m scripts.tune_classical data/raw/powder-sem      # best classical settings, on training photos
python -m scripts.compare_backends data/raw/powder-sem    # the tables below, on validation photos
```

*(These are the results of Day 9. A repair on Day 10 changed the YOLO numbers a little; see there.)*

**1283 particles of at least 15 pixels, in 25 photos:**

| Method | Found | Correct | F1 | Size error | Count error | D50 error | Time |
|---|---|---|---|---|---|---|---|
| Classical, default | 22.8% | 21.0% | 0.22 | 16.3% | 50.0% | 60.3% | 0.46 s |
| Classical, tuned | 51.9% | 56.5% | 0.54 | 5.0% | 36.6% | 34.1% | 0.39 s |
| YOLOv8-seg | 94.1% | 87.0% | 0.90 | 2.5% | 10.8% | 2.3% | 0.19 s |

- **Found** (recall): the share of hand-drawn particles that were found, with more than half overlap (IoU).
- **Correct** (precision): the share of found particles that match a hand-drawn one.
- **F1**: both in one number. It is only high if both are.
- **Size error**: diameter error of a typical matched particle.
- **Count error**, **D50 error**: for a typical photo, how far off the number of particles and the median size
  are. This is what somebody using the app would notice.
- **Time**: per photo, on two processor cores without a graphics card.

"Typical" is the median of the errors without their sign: half are smaller, half are larger.

**All 1348 particles, including those under 15 pixels:**

| Method | Found | Correct | F1 | Size error | Count error | D50 error |
|---|---|---|---|---|---|---|
| Classical, default | 21.7% | 5.3% | 0.09 | 16.3% | 395.4% | 91.5% |
| Classical, tuned | 49.9% | 36.1% | 0.42 | 5.0% | 63.6% | 56.7% |
| YOLOv8-seg | 90.2% | 82.9% | 0.86 | 2.5% | 12.0% | 3.0% |

![The two methods on three validation photos](images/backends.png)

### Why the classical way struggles here

It assumes that a particle has *one* brightness and the background another. In an electron microscope that
isn't true: edges shine, the side facing away from the detector is as dark as the background, and rough
surfaces are full of small shadows. The threshold cuts the dark side off (the "crescents" in the picture)
and turns rough particles into confetti. Splitting can't repair that, because the mask is already wrong.

With default settings there is a second problem. The program decides for itself whether particles are dark or
bright, assuming that background fills most of the photo. In crowded photos particles do, so it often
measured the gaps. Telling it "particles are bright" was the largest single improvement.

### And the other way round

The same two methods on synthetic images (found / correct):

| Scene | Classical, default | YOLOv8-seg |
|---|---|---|
| Dark particles, apart | 100.0% / 100.0% | 47.2% / 100.0% |
| Dark particles, crowded | 99.8% / 100.0% | 68.4% / 100.0% |
| Bright particles, crowded | 99.8% / 100.0% | 96.4% / 99.1% |

The network only ever saw bright particles, and misses many dark ones. So the honest conclusion is not "YOLO
is better" but:

| Your photos | Use |
|---|---|
| Even, clear brightness difference (backlit crystals, optical microscope) | Classical: nearly perfect, and needs no training |
| Rough or shaded particles in an electron microscope | YOLO |
| Something else entirely | Try both and look at the overlay. For YOLO, outline some of your own photos and train on them |

### Files

| File | What it does |
|---|---|
| `scripts/compare_backends.py` | Runs all methods on `valid/`, prints the tables, saves the picture. |
| `scripts/tune_classical.py` | Tries 18 classical settings on `train/` and ranks them by F1. |
| `particle_analyzer/evaluation.py` | `compare_labels` can now leave out small and cut-off particles. Adds `f1`. |
| `tests/test_evaluation.py`, `tests/test_compare_backends.py` | 14 new tests. |

### Making the comparison fair

**Both methods may learn from the training photos, neither from the validation photos.** YOLO learned from the 102
training photos, so the classical way got its settings from the same 102: bright particles, no light
correction, a 9 pixel median filter and a neck ratio of 0.7. Comparing a trained network with untuned
defaults would have made YOLO look better than it deserves. The defaults are in the table too, because that is
what a user gets without tuning.

**Particles that don't count are ignored, not punished.** Cut-off and very small particles are left out of the
score. The subtle case is a true particle of 15.2 pixels that is measured as 14.8. If each side were
filtered on its own, it would be "missed". So matching comes first, and then **the true particle decides for
both**: if it counts, its match counts too; if it doesn't, its match is left out as well.

**The three photos in the picture are evenly spaced through the list**, not chosen for looking good.

### How sure are we?

- **Similar powders in both parts.** The validation photos are different photos, but many show the same powders
  as the training photos. On a powder it has never seen, YOLO will probably do worse. Testing that needs
  photos of another powder.
- **The hand-drawn outlines aren't perfect.** Some small particles in the background were not outlined. If a
  method finds one of those, it counts as a mistake here.
- **25 photos are few.** Differences of a few percent would mean nothing. These differences are much larger.
- YOLO's masks sometimes have a straight cut where the box ends, or a small stray piece inside a neighbour. Both
  are visible in the top right picture.

### Interview questions for Day 9
1. **What are recall and precision here?**
   Recall: which share of the real particles was found. Precision: which share of the found ones is real. Merging
   two particles lowers recall, cutting one into pieces lowers precision.
2. **When does a found particle count as correct?**
   When its overlap with a hand-drawn one is more than half of their combined area (IoU > 0.5). Above half, it
   can match only one, so nothing is counted twice.
3. **Why did you tune the classical method before comparing?**
   YOLO learned from the training photos. Giving the classical way the same chance makes the comparison fair.
   Neither was adjusted on the validation photos.
4. **Why does a simple threshold fail on SEM photos?**
   A particle's shaded side is as dark as the background, and rough surfaces have dark spots. There is no single
   brightness that separates particle from background.
5. **YOLO has an F1 of 0.90. Would you always use it?**
   No. On dark particles, which it never saw in training, it found only about half, where the classical way found
   all of them. A trained model is only reliable on photos like the ones it learned from.

## Day 10 — The app: upload a photo, see the outlines

### What was built

```bash
streamlit run app.py
```

A web page. On the left you choose a photo (two examples, or your own) and how to find the particles. On the
right you see how many were measured and the photo with an outline around each one: **blue** if it was
measured, **orange** if it was left out.

### Files

| File | What it does |
|---|---|
| `app.py` | The page. It only asks for settings and shows results; all the work is done in `particle_analyzer/`. (Since Day 13, the pages are in `ui/`, and `app.py` only opens the chosen one.) |
| `particle_analyzer/images.py` | `read_photo`: from the bytes of an uploaded file to a grey photo, or a readable error. |
| `particle_analyzer/analysis.py` | `analyze`: decides which particles count, measures them, and counts the others. |
| `particle_analyzer/overlay.py` | Draws the outlines. |
| `particle_analyzer/backends.py` | `CLASSICAL_PRESETS`: the settings behind the "Kind of photo" menu. |
| `particle_analyzer/yolo.py` | `close_edge_gap`: a repair for a mistake the app made visible (below). |
| `samples/` | One of the validation photos, with its credit. |

### How Streamlit works

Streamlit has no separate web page and server code. **Every time you change anything, it runs `app.py` again
from top to bottom.** `st.sidebar.slider(...)` draws the slider *and* returns its current value, so the code
reads like an ordinary script.

Finding particles again on every click would be slow. So the slow functions have a cache:

| Decorator | For | Used on |
|---|---|---|
| `@st.cache_data` | Results. The same inputs give the saved answer, and each visitor gets a copy. | the drawn example, the ± of the D values |
| `@st.cache_resource` | Things that exist once and are shared, without copying. | the loaded neural network, and since Day 15 the finished measurement |

So changing the scale, for example, doesn't find the particles again. Changing the method or the smallest size does.

### How the outlines are drawn

For each pixel, look at the small square around it. If the largest and the smallest label number in that square
are the same, the pixel is deep inside one particle or in the background. If not, a border runs through the
square. `cv2.dilate` gives the largest number and `cv2.erode` the smallest, for the whole photo at once.

Only pixels *inside* a particle are painted. So two particles that touch get one line each, and you can see
whether they were separated.

The colours come from a small table with one row per particle number: `colors[labels[line]]` looks up all of them
in one step, without a loop.

### A mistake that only the picture showed

On the SEM example, a large particle at the left edge had a blue outline, although the photo clearly cuts it off.
The network's mask stopped a pixel before the edge, so our check "does it touch the edge?" said no. Such a
particle was measured as if it were whole, and came out too small.

How often does that happen? Counted on the 102 **training** photos (not the validation photos, which must stay
unseen), comparing with the hand-drawn outlines:

| Gap between mask and edge | Really cut off | Really whole |
|---|---|---|
| 1 pixel | 263 | 45 |
| 2 pixels | 34 | 22 |
| 3 pixels | 15 | 12 |
| 4 pixels | 5 | 20 |

So `close_edge_gap` extends masks that end within 2 pixels of the edge up to the edge. The Day 9 comparison on the
25 validation photos, run again:

| YOLOv8-seg, particles of at least 15 pixels | Found | Correct | Count error | D50 error |
|---|---|---|---|---|
| Day 9 | 94.1% | 87.0% | 10.8% | 2.3% |
| With the repair | 94.1% | 87.3% | 6.1% | 2.8% |

The number of particles is clearly better. The D50 error is a little worse, half a percentage point on 25 photos,
which is too small a difference to mean much. We keep the repair because its reason is sound, and we show both
numbers. The README has the new ones.

### Why it was designed this way

**The page contains no calculations.** Everything worth testing is in plain functions. The video page of Day 13 uses
the same ones.

**What is left out is shown, not hidden.** If half of the particles are cut off, you should know that before you
trust a result. The three numbers at the top always add up to everything that was found.

**A missing package doesn't break the app.** If the network can't be loaded, choosing YOLO shows what to install, and
the classical way still works.

### How the tests build confidence

- `test_images.py` (8), `test_overlay.py` (6): file types, 16-bit photos, broken files; which particle gets
  which colour, touching particles, line thickness.
- `test_app.py` (9): **the real app**, run by Streamlit's `AppTest` without a browser. It uploads files, moves
  settings and reads the numbers. One test uses the real network.
- `test_backends.py` (4 new): the gap at each of the four edges.
- The page was also opened in a real browser with both methods. That is how the mistake above was found.

### Known limits

- Very large photos were slow. Day 15 solved that.
- A whole particle that really ends 1 or 2 pixels before the edge is now left out too.

### Interview questions for Day 10
1. **What happens when a user moves a slider?**
   Streamlit runs the whole script again. The slider call returns the new value. Cached functions whose inputs
   didn't change return their saved results.
2. **What is the difference between `cache_data` and `cache_resource`?**
   `cache_data` saves results and gives everyone a copy. `cache_resource` keeps one shared object, such as a
   loaded network, which is too large to copy.
3. **Why are cut-off particles left out, and how did YOLO break that?**
   We can't see their full size, so they would make the result too small. YOLO's masks often stopped a pixel
   before the edge, so those particles looked whole.
4. **Why did you count the gaps on the training photos?**
   The limit of 2 pixels is a setting, and settings must not be chosen on the photos that judge the result.
5. **How do you find the outline of a particle in a label image?**
   A pixel is on the outline if its neighbourhood contains another number. Compare the largest and smallest
   number around each pixel, which dilation and erosion give for the whole photo at once.

## Day 11 — Microns, the distribution charts and the statistics

### What was built

Below the photo, the app now shows the answer people came for:

- **Scale:** type the µm per pixel, or use a scale bar in the photo. Without a scale, sizes stay in pixels.
- **D10, D50, D90, mean and span**, by number or by volume, each D value with its uncertainty.
- **Two charts:** the histogram, and below it the cumulative curve with D10, D50 and D90 marked on it.
- A table with every particle, in the same unit.

Everything updates at once when you change a setting.

![The app](images/app.png)

### Files

| File | What it does |
|---|---|
| `particle_analyzer/charts.py` | `distribution_figure` draws both charts with Plotly. `size_text` writes sizes with three digits. |
| `ui/inputs.py`, `ui/photo_page.py`, `ui/results.py` | `choose_calibration`, `show_scale_bar_finder` and `show_distribution`, one in each. |
| `.streamlit/config.toml` | A light page, because the chart colours were chosen for one. |

No new mathematics: `Calibration`, `summarize` and `percentile_uncertainty` are from Day 6.

### Finding the scale bar

Streamlit can't tell us where someone clicks in a picture. But a Plotly chart shows the position of the mouse and
can zoom, so the photo is shown *as a chart*. Point at the left end of the bar, read x; point at the right end,
read x. The app takes the difference and `Calibration.from_scale_bar` does the rest, including the uncertainty
from reading each end one pixel wrong.

### The charts

**Two charts below each other, not one chart with two axes.** Many PSD plots put the percentages of the bars on the
left and those of the curve on the right. Then it is easy to read a bar on the wrong scale. Here both charts
share the size axis, so what belongs together is still in one vertical line.

**The size axis is logarithmic**, because the bins grow by the same factor (Day 6). On this axis all bars are
equally wide.

**The curve is a staircase.** Each step is one particle. With few particles you can see the steps, which says
honestly how little data there is.

**The number of bins** is about the square root of the number of particles, between 5 and 25. Too many bins show
noise; too few hide the shape.

### Why it was designed this way

**The scale boxes start empty.** A default such as 1.0 µm per pixel would give believable, wrong microns to anyone
who forgets it. While something is missing, sizes stay in pixels and a note says so.

**Three digits, two for the uncertainty.** "15.1 ± 0.58 µm" is honest. "15.1384 µm" would claim an accuracy that
nobody has.

**The text under the charts says what ± does not contain.** The bootstrap only knows the particles that were found.
If the method missed the small ones, D10 is wrong by more than its ±. Only looking at the outlines shows that.

**A warning below 30 particles.** Then D10 and D90 depend on about three particles each.

### How the tests build confidence

- `test_charts.py` (18): the bars add up to 100% and touch each other, the marked points are the same numbers as in
  `summarize`, one single particle still gives a chart.
- `test_app.py` (8 new): half the scale gives half the D50 and the same span; a bar read from right to left works;
  a bar of zero length gives a message; volume gives a larger D50 than number.
- In a real browser: the position of the mouse over the photo, and the text when pointing at a bar.

### Known limits

- The scale bar must be horizontal, as microscopes draw it.
- The smallest size to measure is still given in pixels, because it depends on the photo and not on the powder.
- Several photos of one sample can't be combined. A video of the sample can do that (Day 13).

### Interview questions for Day 11
1. **What does D50 = 15.1 µm mean by number, and by volume?**
   By number: half of the particles are smaller than that. By volume: half of the material is in particles smaller
   than that. The volume value is larger, because large particles hold most of the material.
2. **Which one do you compare with a laser diffraction instrument?**
   The one by volume, because that is what such an instrument reports.
3. **Why no second axis for the cumulative curve?**
   Two scales in one plot are easily mixed up. Two plots with the same size axis show the same thing without that
   risk.
4. **The app says ± 0.58 µm. Is the true D50 surely within that?**
   No. It is one standard deviation, so even in the best case only about two times out of three. And it doesn't
   include particles that were missed or outlined wrongly.
5. **Why doesn't the span change when you change the scale?**
   It is (D90 − D10) / D50. The scale multiplies all three by the same factor, which cancels.

## Day 12 — The CSV file and the one-page report

### What was built

Two buttons at the bottom of the app:

- **Every particle (CSV):** one row per particle with its position, size and shape, for Excel or Python.
- **The report (PDF):** one A4 page with the outlined photo, both charts, the D values by number *and* by volume with
  their uncertainty, how many particles were left out, and every setting that was used.

![The report](images/report.png)

### Files

| File | What it does |
|---|---|
| `particle_analyzer/export.py` | `particle_table` makes the table, `to_csv` the file. The table on the page uses it too. |
| `particle_analyzer/report.py` | `Report` holds everything that goes on the page. `make_pdf` draws it. |
| `ui/results.py` | `make_report` collects the settings, `show_table_and_downloads` offers the two buttons. |

### How the page is drawn

`make_pdf` works like a pin board. The page is a matplotlib `Figure` in the size of A4, and every part gets a fixed
place, given as fractions of the page: 0 is the left or bottom edge, 1 the right or top edge. `_add_picture`,
`_add_charts`, `_add_table` and `_add_settings` each pin one thing. `savefig` with `format="pdf"` writes the file into
memory (`BytesIO`), so nothing is stored on the server.

**Why matplotlib, when the app uses Plotly?** To turn a Plotly chart into a PDF you need a whole Chrome browser on the
server. Matplotlib writes PDF by itself. The price is that the two charts are described twice. The numbers in them are
not: both use `histogram`, `cumulative_curve` and `summarize`.

### Why it was designed this way

**The settings belong to the result.** "D50 = 15.1 µm" can't be checked without the method, the scale and the smallest
size. With them, someone else can repeat the measurement and should get the same numbers.

**Both weightings in the table.** By number and by volume, D50 can differ a lot. A report with one unlabelled D50 is a
common source of confusion, so the page always has both, with their names.

**The warning goes along.** A PDF is passed on without the app around it. So the note about what ± doesn't cover, and
the one about too few particles, are printed on the page.

**The PDF is only made when you click.** Streamlit runs the whole script after every change, and drawing the page takes
about a second. The button gets a *function* instead of the finished file, and calls it on a click.

**Six digits that matter, not three decimals.** With three decimals a particle of 0.0004 µm would become 0.000. The
format `%.6g` keeps six digits whatever the size.

**The font is fixed.** The first version looked different on another computer, because matplotlib took the font from
there. DejaVu Sans comes with matplotlib, so the page is now the same everywhere.

### How the tests build confidence

- `test_export.py` (6): scale, reading the file back, very small sizes, no particles.
- `test_report.py` (14): the PDF is **opened again with another program** (`pypdf`). It must be one A4 page with the same
  D values that `summarize` gives. Also: one single particle, a file name with `$` signs (matplotlib would read those
  as a formula), a 12 megapixel photo.
- `test_app.py` (2 new): the buttons are there, and gone when nothing was found.
- Both files were downloaded in a real browser, and the page was looked at.

### Known limits

- File names in Hindi or Chinese show as boxes in the PDF: DejaVu Sans doesn't have those letters.
- One report describes one photo.

### Interview questions for Day 12
1. **Why does the report contain the settings?**
   So that the result can be repeated. The same photo with another method or scale gives other numbers.
2. **Why use a second plotting library for the PDF?**
   Plotly needs a browser to make a PDF, and matplotlib doesn't. The calculations are shared, so the numbers can't
   differ.
3. **How do you test a PDF?**
   Open it with another library, and check the page size, the number of pages and the text. Whether it looks good
   still needs a person.
4. **What does the ± in the report leave out?**
   Particles that were missed or outlined wrongly. That is why the photo with the outlines is on the same page.
5. **Why does the button get a function and not the file?**
   The script runs again after every change on the page. The PDF would be drawn each time, although hardly anyone
   downloads it each time.

## Day 13 — Video and live camera

### What was built

At the top left you now choose **Photo**, **Video** or **Live camera**. For a video or a camera, the app looks at a
frame every half second, measures its particles, and adds them to the distribution while you watch. **Stop** ends it and
keeps everything counted so far. At the end come the same charts, table and downloads as for a photo.

![The live view](images/video.png)

Why is this useful? One photo shows perhaps 50 particles, and D10 then rests on 5 of them. A video of the sample moving
under the microscope shows hundreds.

### Files

| File | What it does |
|---|---|
| `particle_analyzer/video.py` | Reads frames (`video_frames`, `camera_frames`), recognises repeated views, adds up the particles. |
| `particle_analyzer/charts.py` | New: `convergence_figure`, D50 against the number of particles so far. |
| `ui/video_page.py` | The two new pages. |
| `ui/photo_page.py`, `ui/inputs.py`, `ui/results.py` | The old `app.py`, split up, so that all pages share the left panel and the results. |
| `scripts/compare_views.py` | How similar the same view and different views are. This is where `SAME_VIEW` comes from. |
| `scripts/make_sample_video.py` | Makes the example video, and measures it against the truth. |

### The main problem: not counting the same particle twice

If the sample stands still for 10 seconds, 20 frames show the same 40 particles. Counting them all would give 800
"particles". D50 would hardly change, but the ± would become far too small: it would promise an accuracy that isn't
there.

So each frame is compared with the last one that was counted (`view_similarity`):

1. Make a small black-and-white picture of where the particles are. Light and noise no longer matter.
2. Cut the new picture into four quarters.
3. Slide each quarter over the old picture, and calculate the correlation at every position (`cv2.matchTemplate`).
   1 means "exactly this pattern is here".
4. If any quarter is found with 0.9 or more, old particles are still in view, and the frame is skipped.

Why quarters? If the sample moved to the side by 40%, the whole pictures don't match any more, but one quarter of the new
one is still completely inside the old one.

Where does 0.9 come from? `python -m scripts.compare_views`:

| Same sample, still visible | Lowest similarity | | Different samples, particles in view | Wrongly "the same" |
|---|---|---|---|---|
| 100% | 1.00 | | 2 | 18% |
| 60% | 1.00 | | 5 | 8% |
| 50% | 1.00 | | 10 | 0% |
| 40% | 0.28 | | 30 | 0% |

The two cases are far apart, as long as there are about 10 particles in view. With only a few, different places really do
look alike. For that case there is a tick box to switch the skipping off.

### Does it work?

The example video is drawn, so the truth is known: 260 particles pass by, with a 3-second stop in between.

| | Frames counted | Particles | D10 | D50 | D90 |
|---|---|---|---|---|---|
| Truth | | 260 | 18.3 | 28.4 | 44.7 |
| Repeated views skipped | 9 | 377 | 18.2 | 28.2 | 45.2 |
| Every frame counted | 26 | 1024 | 17.8 | 28.0 | 46.4 |

The sizes are right. The count is not exact: 377 instead of 260, because a frame counts as new once *less than half* of the
old view is left, and that rest is counted again. So the ± in a video is still somewhat too small. It is much better
than 1024, and the page never calls this number "particles in the sample".

### Reading frames

- **Files:** go through every frame, but only decode the ones we want (`grab` is quick, `retrieve` is slow). Jumping
  would be quicker still, but most videos store only what changed since the frame before, so jumps are inexact.
- **Cameras:** read all the time and throw most frames away. A camera keeps a few frames waiting, so after a pause of
  half a second we would get old ones.
- Both are **generators**: functions that hand out one frame with `yield` and then wait. So only one frame is in
  memory. The `finally` block switches the camera off, even if somebody stops in the middle.

### Stop, without any code for stopping

In Streamlit every click runs the script again from the top, and that ends the loop that is running. So the Stop button
does nothing itself. The results survive because they are in `st.session_state`, which is kept between runs. Each frame
is added there at once, and not only at the end.

Sizes are stored in pixels. So you can fill in the scale afterwards, without measuring again.

### Was the video long enough?

The last chart shows D50 after each counted frame. While it still moves, the result depends on the next few particles. When
it stays level, more frames would not change much.

### How the tests build confidence

- `test_video.py` (18): a small video in which each frame has its own brightness, so the test knows exactly which frames
  were taken. A pretend camera with a pretend clock. Views that moved by 0 to 200%.
- `test_app.py` (6 new): the example video, filling in the scale afterwards, Stop, a broken file, a camera, no camera.
- In a real browser: Stop in the middle of a run kept the 122 particles counted until then.

**Not tested yet: a real camera or microscope, and a real video of particles.** There was no camera where this was built,
and the example is drawn. The neural network runs on the video page too (tried on 27 December), but it is the wrong choice
for the example: its particles are dark. YOLO finds 238 there, with a D50 21% too large.

### Known limits

- A live camera must be connected to the computer that runs the app. In the online version that is a server, so record a
  video and upload it.
- Repeated views are recognised if everything moves together, like a sample on a microscope stage. Particles that
  swim past each other in a liquid change the pattern, and would be counted again.
- Only the last counted view is remembered. If you go back to an earlier place, it is counted again.
- Large particles touch the edge more often and are then left out, so they are a little under-represented. That is
  true for photos as well.
- A frame of the example takes about a quarter of a second with the classical method.

### Interview questions for Day 13
1. **Why not simply measure every frame of the video?**
   The same particles would be counted again and again. The ± would shrink although nothing new was measured, because
   it assumes that all particles are different ones.
2. **How do you recognise that a frame shows the same particles?**
   Slide each quarter of the new particle mask over the old one and take the highest correlation. At 0.9 or more, part
   of the old view is still there.
3. **How did you choose 0.9?**
   From an experiment with drawn samples: the same view gave 1.00 and different views with 10 or more particles at most
   0.84. The limit lies between them.
4. **What is a generator, and why use one for video?**
   A function that gives its results one by one with `yield`. A video as a list of frames would need gigabytes. A
   camera never ends, so a list would never be finished.
5. **What does it tell you when the D50 line becomes level?**
   That new frames bring the same distribution as before, so there are enough particles for D50. It says nothing about
   whether the particles are found correctly.

---

## 25 December — YOLO without PyTorch, so that it runs online

### What was built

The online app offered YOLO but couldn't run it: that needed Ultralytics and PyTorch, over 1 GB of packages, on a small
free server. Now the same trained network runs with **ONNX Runtime**, a small package that only does the arithmetic of a
finished network.

**ONNX** is a file format for neural networks, a bit like PDF for documents: one program writes it, many can open it.
Training still uses PyTorch. At the end, `scripts/train_yolo.py` saves the network as `.onnx`, and the app uses that file.

### What our code does now

Ultralytics did some work before and after the network. `particle_analyzer/yolo.py` does it now, in four steps:

| Step | Where | What happens |
|---|---|---|
| 1. Prepare | `fit_photo` | Scale the longer side to 640 pixels. Add grey on both sides of the shorter one until it is a multiple of 32, because the network halves the photo five times (2 x 2 x 2 x 2 x 2 = 32). |
| 2. Run | `segment` | The network returns thousands of candidates (box, confidence, 32 weights) and 32 basic shapes. Unsure candidates are dropped. |
| 3. Remove doubles | `drop_duplicates` | Take the surest box, drop the ones that overlap it by more than half, repeat. This is non-maximum suppression. |
| 4. Draw | `draw_mask` | Mix the 32 shapes with the weights of one particle. Above 0 is particle. Only the inside of its box counts. |

Overlap means the shared area divided by the total area of both boxes ("intersection over union"). Two equal boxes have
1, two that don't touch have 0.

### Is it still the same network?

Both versions ran on the 25 validation photos:

| | PyTorch | ONNX Runtime |
|---|---|---|
| Particles found | 1870 | 1870 |
| Time for all photos | 13.1 s | 5.8 s |
| Pixels that differ | | 0.2% |

The pixels that differ come from how the edges are scaled. Against the hand-drawn outlines it still finds 94.1% of the
particles, and 87.5% of what it finds is correct (87.3% before). The typical size error is 2.6% (2.5%) and the typical
count error 7.4% (6.1%). The README shows the new numbers; the tables of Day 9 are from the PyTorch version. The whole
test program used about 280 MB of memory.

**A mistake on the way:** the first version found 1963 particles instead of 1870. The overlap limit was 0.7, but the one
used by Ultralytics here is 0.5, so 93 particles were counted twice. Comparing with the old version on real photos
showed it at once. The pictures alone looked fine.

### Known limits

- Everything in Day 8 and 9 about the quality still holds: trained on bright metal powders, weaker on dark particles.
- After training again, both files in `models/` must be committed, because the app uses the `.onnx` one.

### Interview questions for YOLO without PyTorch
1. **What is ONNX, and why did you use it?**
   A common file format for trained networks. The app only has to run the network, not train it, so a small runtime
   replaces over 1 GB of packages and it fits on a free server.
2. **How did you check that the conversion was right?**
   Ran both versions on the same 25 photos: the same 1870 particles, 0.2% of the pixels different, and the same share of
   true particles found.
3. **Why is grey added to the photo?**
   The network halves the photo five times, so both sides must be multiples of 32. Stretching the photo instead would
   change the shape of the particles.
4. **What is non-maximum suppression?**
   The network proposes the same particle several times. Keep the surest box, drop those that overlap it too much, and
   repeat with what is left.
5. **What happens if the overlap limit is too high or too low?**
   Too high: particles are counted twice. Too low: two real particles that lie close together become one.

---

## Day 14 — Difficult photos: where the methods stop working

### What was built

- `scripts/stress_test.py`: ten kinds of difficult photo, each measured with both methods.
- For YOLO, a tick box: **"The particles are darker than the background"**.
- **Two warnings** in the app: when most particles are less than 10 pixels wide, and when more are cut off by the edge than
  were measured.

### The result

"Found" is the share of the true particles, "correct" the share of the found ones that are real, and D50 the error of
the middle size. Each drawn kind is five images, each real one a single photo.

| What is difficult | Classical: found | correct | D50 | YOLO: found | correct | D50 |
|---|---|---|---|---|---|---|
| Nothing (for comparison) | 100% | 100% | -0.2% | 100% | 100% | +4.7% |
| Very noisy | 100% | 100% | +0.1% | 2% | 100% | +81.6% |
| Out of focus | 100% | 100% | +8.8% | 0% | - | - |
| Hardly any contrast | 100% | 100% | +1.2% | 0% | - | - |
| Dark on one side | 100% | 100% | -0.3% | 59% | 100% | +4.1% |
| Overlapping a lot | 83% | 97% | +8.1% | 73% | 87% | +10.3% |
| Needles | 100% | 98% | -0.3% | 98% | 100% | +6.4% |
| Tiny, 8 pixels | 97% | 99% | -6.1% | 1% | 100% | - |
| Real: AA_Cu_1250_14 | 13% | 4% | -78.4% | 80% | 92% | +2.1% |
| Real: MW_FeMnAl_500_22-11 | 56% | 75% | +6.4% | 96% | 87% | -1.1% |
| Real: S02_03_SE1_1000X24 | 54% | 30% | -76.1% | 100% | 87% | -0.3% |

![Ten difficult photos](images/stress.jpg)

**What this means**

- **The two methods fail in opposite places.** The classical way needs particles that are evenly dark or bright. Noise, weak
  contrast and uneven light don't disturb it. Real powder grains with bright and dark sides do: it cuts them to pieces.
- **YOLO** knows such grains. It fails on photos that look different from its training photos: noisy, blurred, pale.
- **A blurred photo gives sizes that are too large**, 9% here, although every particle is found. The picture looks fine, so
  this is easy to miss.
- **100% in the drawn images is not a promise for real photos.** The classical way was built and tested on such drawings.

### Why it is done this way

**One difficulty at a time.** If a photo is noisy *and* blurred, one can't tell which of the two caused the mistake.

**Where the real photos come from.** They are the 1st, 9th and 17th of the 25 validation photos. Choosing them by eye would
make it easy to pick the ones that look good. Neither method has seen them.

**The tick box.** The network learned from bright powder on a dark background. With the tick it gets the negative of
the photo. In the drawn images without any difficulty, it then finds 100% of the particles instead of 47%.

**Why doesn't the app find that out by itself?** There is code for it (`has_dark_particles`), and it was tried on the 25
validation photos. It was wrong on 8 of them, probably because grains fill most of the picture there. A wrong guess is
expensive: on the negatives of all 25 photos, YOLO's F1 score fell from 0.91 to 0.71. So a person decides.

### How the tests build confidence

- `test_analysis.py` (6): the two warnings, and no warning when everything is fine.
- `test_stress_test.py` (3): an easy image gives a good result, and a method that finds nothing gets dashes, not numbers.
- `test_app.py` (2 new): the tick box finds more dark particles, and tiny ones give the warning.

### Known limits

- The seven drawn difficulties are simple versions of real ones. No photo came from a user's own microscope.
- The app doesn't notice blur or strong noise. Look at the outlines before you trust the numbers.

### Interview questions for Day 14
1. **When would you use which method?**
   Classical for evenly dark or bright particles on a plain background, also with noise. YOLO for SEM photos of powder,
   like the ones it was trained on.
2. **Why did YOLO fail on noisy images that look easy to us?**
   It learned from clean SEM photos. A network is only reliable on pictures like its training pictures. Training with noisy
   and blurred copies ("augmentation") would help.
3. **Why does blur make particles larger?**
   The edge becomes a wide slope from dark to bright, and the noise filter and the cut-off then place the outline a
   little too far outside.
4. **What is the danger of testing only on synthetic images?**
   They contain only the difficulties we thought of. On the real photo with rough copper grains, the classical way fell from
   100% to 13%.
5. **Why is a warning better than a corrected number?**
   We know that sizes below 10 pixels are uncertain, but not by how much in this photo. A correction would only look exact.

---

## Day 15 — Large photos: faster, and without filling the memory

### What was built

- Particles are looked for in a copy with at most 2048 pixels on the longer side. The results are still in the pixels of
  the original photo.
- The app remembers the finished measurement. Changing the scale or the weighting no longer measures again.
- Files with more than 40 megapixels are refused before they are unpacked.
- YOLO crashed on photos less than 3 pixels high or wide. That is fixed.

### The result

| Photo | Method | Original size | Shrunk | Particles | D50 changes by |
|---|---|---|---|---|---|
| 1280 x 960 | Classical | 0.4 s | 0.3 s | 70 / 70 | 0.0% |
| 1280 x 960 | YOLOv8-seg | 0.3 s | 0.3 s | 68 / 68 | 0.0% |
| 2592 x 1944 | Classical | 1.4 s | 0.9 s | 70 / 70 | +0.1% |
| 2592 x 1944 | YOLOv8-seg | 0.6 s | 0.5 s | 68 / 69 | -0.1% |
| 5184 x 3888 | Classical | 9.9 s | 1.7 s | 70 / 70 | 0.0% |
| 5184 x 3888 | YOLOv8-seg | 2.4 s | 0.8 s | 68 / 69 | -0.7% |

From `scripts/measure_speed.py`, on the computer where this was built (2 processor cores). The free server may be slower.
Photos up to 2048 pixels aren't shrunk, so the first two rows only show how much the timing varies.

The memory matters even more: for the largest photo, the classical method needed 1.1 GB on top of the photo itself. The
shrunken copy needs so little that it didn't raise the highest use of the test program at all.

### How each part works

- **`segment_photo`** in `backends.py` shrinks the photo, lets either method find the particles, and enlarges the label image to the
  original size. The rest of the app doesn't notice.
  - Shrinking uses `INTER_AREA`, the average of all the pixels that become one. That also removes noise.
  - Enlarging uses `INTER_NEAREST`, which only copies. An average of particle 1 and particle 3 would be particle 2.
- **`measure`** in `ui/photo_page.py` holds the slow part of the page and is cached.
- **`_pixel_count`** in `images.py` reads only the width and height at the start of the file.
- **`draw_overlay`** draws large photos smaller as well, because a screen can't show 5000 pixels.

### Why it is done this way

**Why not simply make the photo smaller at the start?** Then "0.5 µm per pixel", as written by the microscope, would no longer
be true. The user would have to know about the shrinking.

**What does it cost?** Very small particles. In a photo 5184 pixels wide, a particle of 20 pixels has only 8 in the copy. The
new warning from Day 14 takes the shrinking into account.

**`cache_resource` and not `cache_data`.** `cache_data` makes a copy for every click, to be safe. For large photos that costs
time and memory. In return, nobody may change the saved result, and no code does.

**Why refuse 40 megapixels?** A PNG of one colour is tiny as a file and gigantic when it is unpacked. The test makes a
picture of 20,000 x 20,000 pixels in a file of less than 1 MB. This trick is called a decompression bomb, and a server with
little memory would go down.

### How the tests build confidence

- `test_backends.py` (29 new): a large photo gives the right particles in its original size, and photos of 1 x 1, 2 x 3 or
  2 x 5000 pixels don't crash any method.
- `test_images.py` (2 new): two gigantic pictures are refused. `test_overlay.py` (1 new): the smaller picture has its outlines
  in the right place.
- In a real browser, a photo of 20 megapixels: 4 seconds from choosing the file to the result, and 0.3 seconds for the next
  click.

**Not checked:** the online app with a large photo.

### Interview questions for Day 15
1. **What was slow, and how did you find out?**
   Measuring first: finding the particles took 9 of 10 seconds for a large photo. Measuring and drawing took half a second.
2. **Does shrinking change the results?**
   The same particles were found, and D50 changed by less than 1%. Only particles of a few pixels suffer, and then there
   is a warning.
3. **Why must a label image be enlarged with "nearest"?**
   Its numbers are names, not brightness. An average of two names is the name of something else.
4. **What is a cache, and what is its danger?**
   Saved answers for the same question. They use memory, so only the last three are kept, for at most an hour.
5. **What is a decompression bomb?**
   A small file that becomes gigantic when it is unpacked. The size is read from the start of the file and checked first.

---

## Day 17 — The README as a report, and two checks that were missing

### What was built

- **The README** is now a report to a lab: summary, problem, method, validation, limitations, and how to get a good result.
- **`scripts/validate_sizes.py`** answers two questions such a lab would ask, and which no earlier day had answered.
- **A note in the app and in the PDF:** below 1,000 particles, the volume D90 is less certain than its ± says.

### Question 1: are D10 and D90 right on real photos?

Day 9 only compared D50. Now all three D values, on the same 25 validation photos, by number and by volume. "Middle" is the
median with its sign: far from zero, it means that the method is always wrong in the same direction.

| Method | Weighting | Value | Typical error | Middle | Worst photo | Within 10% |
|---|---|---|---|---|---|---|
| Classical, tuned | number | D10 | 55.2% | -55.2% | -85.7% | 4 of 25 |
| Classical, tuned | number | D50 | 34.1% | -34.1% | -90.1% | 6 of 25 |
| Classical, tuned | number | D90 | 20.6% | -14.0% | -83.9% | 6 of 25 |
| Classical, tuned | volume | D10 | 20.7% | -15.2% | -43.8% | 5 of 25 |
| Classical, tuned | volume | D50 | 15.7% | -8.0% | +76.7% | 7 of 25 |
| Classical, tuned | volume | D90 | 14.9% | -4.3% | +92.9% | 8 of 25 |
| YOLOv8-seg | number | D10 | 9.2% | -3.5% | -75.6% | 14 of 25 |
| YOLOv8-seg | number | D50 | 2.8% | +0.2% | -47.6% | 21 of 25 |
| YOLOv8-seg | number | D90 | 1.6% | -0.9% | -24.0% | 23 of 25 |
| YOLOv8-seg | volume | D10 | 2.3% | +0.6% | +32.4% | 22 of 25 |
| YOLOv8-seg | volume | D50 | 3.0% | +0.6% | -13.6% | 23 of 25 |
| YOLOv8-seg | volume | D90 | 1.2% | +0.5% | +8.2% | 25 of 25 |

![D50 by hand and measured](images/validation.png)

**What this means**

- **The classical way gives sizes that are too small.** It cuts grains to pieces, and pieces are small. The middle error shows
  the direction, which "typical error" hides.
- **YOLO has no such direction**, but its D10 by number is weak. Only the smallest particles decide it, so a few that are
  missed or invented are enough.
- **By volume, YOLO's D10 is much better** (2.3% against 9.2%): there a small particle hardly counts.
- **The worst photo for D50 (-48%) has 4 whole particles.** One particle measured as 176 instead of 280 pixels is enough to
  move the middle. With so few, a D50 means little, whatever the method.

### Question 2: is the ± honest?

"±0.6 µm" is a promise: about 68% of the time, the truth lies inside. A single sample can't test a promise like that. So:

1. Invent a powder whose D values are known (read from a million sizes).
2. Draw a small sample from it, and calculate the D value and its ± as the app does.
3. Is the truth within the ±? Repeat 400 times, and count.

This is called the **coverage**. Within ± / within 2 x ±, which should be 68% / 95%:

| Particles | number D10 | number D50 | number D90 | volume D10 | volume D50 | volume D90 |
|---|---|---|---|---|---|---|
| 30 | 65% / 92% | 67% / 94% | 65% / 89% | 64% / 92% | 61% / 88% | **31% / 48%** |
| 100 | 63% / 90% | 66% / 92% | 68% / 93% | 67% / 93% | 69% / 92% | **46% / 74%** |
| 400 | 71% / 95% | 65% / 94% | 66% / 93% | 70% / 94% | 64% / 94% | **59% / 86%** |

With 400 repeats, these shares are themselves uncertain by about 2 percentage points.

**Five of the six are fine. The volume D90 is not.** A particle twice as wide has eight times the volume, so a few of the
largest decide this value. In a small sample they are often missing. The **bootstrap** only draws again from the particles it
has, so it can't know about large ones that were never photographed. With 30 particles the volume D90 came out too low
in 77% of the samples, by 14% in the middle one.

### What was done about it

`distribution.py` has the limit `ENOUGH_FOR_VOLUME_D90 = 1000` and the sentence `VOLUME_D90_NOTE`. `ui/results.py` shows it when
"volume" is chosen, `report.py` prints it on the PDF, which always has both columns. At 1,000 particles, a test with 200
samples gave 70% and 90%: close to right, not perfect.

**Why a note and not a larger ±?** How much larger depends on the shape of the distribution, which is unknown for a real
powder. A correction made for our invented powder would only look exact. More particles are the real cure.

### How the script works

- **`d_value_errors`** gets pairs of size lists (found, by hand), and returns one error per photo.
- **`coverage`** does the 400 repeats and returns the two shares.
- **`_draw_agreement`** draws one panel. Both axes are logarithmic, so that 10% is equally wide for small and large particles.
  That is why the grey band looks like a straight strip.

It uses `percentile_uncertainty` itself, not a copy. If somebody changes the ±, this check tests the new one.

### Why the README is written this way

- **The answers come first.** Many readers stop after the summary, so the weak points are in it too.
- **Limitations have three groups:** the photo, the evidence, the method. "Only tested on metal powder" isn't a fault of the
  program, but the lab has to know it.
- **Every number names its script.** All of them were run again for this page, and gave the same results as before.
- **The "15 to 30 minutes" by hand** is marked as an estimate from the proposal, because nobody timed it.

### How the tests build confidence

- `test_validate_sizes.py` (5): errors with their sign, photos without particles, the known D values against the Hatch–Choate
  formula of Day 6, and the coverage of the number D50 (honest) and the volume D90 (not).
- `test_app.py` and `test_report.py` (1 new each): the note appears when it should, and only then.

### Known limits

- The invented powder is log-normal with one spread. With a wider spread, expect the volume D90 to be worse.
- Coverage only tests the sampling part of the ±, not the scale and not the finding of particles.
- 25 photos are few, and many show the same powders as the training photos.

### Interview questions for Day 17
1. **How do you test whether an uncertainty is right?**
   Take many samples from something whose true value is known, and count how often the truth lies within the ±. For one
   standard deviation it should be about 68%.
2. **Why is the ± of the volume D90 too small?**
   A few of the largest particles decide it, and a small sample often has none of them. The bootstrap only reuses
   particles that were measured, so it can't notice that something is missing.
3. **Your typical error is 34%. What does the sign add?**
   The direction. The classical way is mostly too low, because it cuts grains to pieces. An error that always goes the
   same way doesn't average out with more photos.
4. **Would you call the tool validated?**
   For the arithmetic, yes. For SEM photos of metal powder, well supported by 25 photos. For other samples, no: it was never
   compared there, nor with laser diffraction.
5. **Why does a report need a limitations section?**
   So that the reader knows when not to use the result. Without it, somebody will use the tool on photos it was never
   tested on, and trust the numbers.

---

## Day 18 — The demo script, and a last check of these notes

### What was built

- **[DEMO_SCRIPT.md](DEMO_SCRIPT.md):** two minutes, step by step: what to click, what to say, and the questions that may
  follow.
- **`tests/test_demo_script.py`:** clicks through those steps, and compares the numbers on the page with the ones in the script.
- **The section *Start here*** at the top of these notes, with one photo followed through the code.
- **These notes were compared with the code of today.** About fifteen sentences were out of date, for example "Day 15 will look at
  this", or a function that has moved to `ui/`. The scripts behind the tables were run again.
- **A new screenshot for the README.** The old one was from before the video page and the downloads.

### What the rehearsal showed

Going through the steps in the real app showed two ways to embarrass oneself:

1. **The scale stays when the photo changes.** Type 0.5 µm per pixel for the drawn example, switch to the metal powder, and
   the page shows a D50 of 50.3 µm. That number means nothing, because nobody knows the scale of that photo.
2. **The method stays too.** After YOLO, the drawn video is measured with YOLO, and the result is wrong.

**Why the app wasn't changed.** Somebody who measures ten photos from the same microscope wants the scale to stay. Then
forgetting to type it again would be the mistake. The app can't know which of the two is the case, so the script says
when to change it.

### How the test works

Each check has three parts: a label on the page ("D50"), the value it must show ("15.1 µm"), and the words that must be in the
script ("D50 is 15.1 µm"). If somebody improves the splitting and D50 becomes 15.2, the test fails and names the sentence to
change. The app is opened by the same helper functions as in `test_app.py`.

### Known limits

- The test covers the numbers from the app. The 46 particles and 102 pixels by hand come from the outlines in the dataset,
  whole particles only, and were worked out once.
- The times in the script are a plan. Nobody has spoken it yet with a clock.
- Everything was tried on an ordinary computer, not on the free server, which may be slower.

### Interview questions for Day 18

These are about the whole project.

1. **Explain your project in 30 seconds.**
   A photo from a microscope goes in, a particle size distribution comes out. Particles are found by a classical method or a
   neural network, measured in pixels, converted to microns, and summarised as D10, D50 and D90, each with an uncertainty.
2. **What was the most difficult part?**
   Deciding how many particles there are when they touch. The watershed itself is one line. Choosing its starting points
   decides everything, and the textbook rule loses small particles next to large ones.
3. **Which result surprised you?**
   For example: the adaptive threshold looks best and is wrong by about 10% in area. Or: the ± of the volume D90 contains the
   truth only 31% of the time with 30 particles, instead of 68%.
4. **What is the weakest point of the project?**
   The evidence. The real photos all show metal powder, many of the same powders were in training, and no sample was
   compared with a lab instrument.
5. **Who wrote the code?**
   Most of it was written by Claude, an AI assistant, and the README says so. Then say truthfully what you did yourself: the
   choice of the project, the decisions noted in the roadmap, and what you studied. Be ready to explain any file you name.

## Day 19 — Buffer, 28 December: two bugs

This day is for looking for mistakes. Unusual files and settings were tried on purpose: photos with a rotation note, file names
with `$` and in Hindi, one particle, 40 equal particles, and extremely small scales. Two things were wrong.

### 1. Phone photos lay on their side

A phone held upright often saves the photo sideways, and writes a note into the file (EXIF orientation) on how to turn it.
`read_photo` ignored that note for JPEG and PNG. The sizes were right, because turning a photo doesn't change them. But a
horizontal scale bar stood upright, and the app asks for the *x* values of its ends, which were then the same.

The cause was one word: `cv2.IMREAD_UNCHANGED` really means unchanged, sideways included. The two flags in `HOW_TO_READ`
(`images.py`) also keep 16-bit photos and colours as they are, but follow the note. The test tries all eight possible notes
in JPEG, PNG and TIFF, and compares with Pillow, a second program that knows the rule.

`dataset.py` still reads its photos unchanged, on purpose: the outlines drawn by hand belong to the pixels as they are in the
file.

### 2. Very small particles had an area of 0

The table on the page was rounded to three decimals. At 2 nanometres per pixel, an area of 0.0029 µm² became 0.003, and
smaller ones became 0. The CSV file was always right. The table now shows six digits that matter, like the CSV.

### Known limit

A Hindi file name shows empty boxes in the PDF, because the font that comes with matplotlib has no Devanagari letters. The
report itself is complete.

### Interview questions for Day 19

1. **What is EXIF?**
   Notes that a camera writes into the photo file: date, camera, and which side is up. The pixels themselves don't know
   that.
2. **Why did no earlier test find the rotation bug?**
   All test photos were made by a program or came from a dataset, and none of them had such a note. A test only finds what
   somebody thought of.
3. **Did the first bug make the sizes wrong?**
   No. A particle has the same area and length whichever way it is turned. It only made the scale bar impossible to read off.
4. **What is the difference between three decimals and three significant digits?**
   0.00123 with three decimals is 0.001, with three significant digits it stays 0.00123. For sizes that can be nanometres or
   millimetres, only the second one works.
5. **Why compare with a second library in a test?**
   Otherwise my own understanding of the eight notes would be tested against itself. Two independent programs rarely make
   the same mistake.

---

## Day 19, part 2 — Buffer, 28 December: long videos and stuck pixels

In part 1, unusual *files* were tried. This time the code was read with one question: what happens with much more data, or
with a camera that isn't perfect? Each suspicion was first shown to be a real fault, and only then repaired.

### 1. A long video could fill the memory of the server

Two places kept far more than they needed:

| Where | Before | Now |
|---|---|---|
| `CountedFrame` (`video.py`) | The label image of every counted frame: 8 MB each in HD, so up to 4 GB for 500 frames | Only the list of measurements |
| `percentile_uncertainty` (`distribution.py`) | All 500 bootstrap draws in one table: 203 MB for 50,000 particles | One draw at a time: 3 MB |

The 4 GB is worked out (500 × 8.3 MB), the other numbers were measured. The limit of 500 frames was there to protect the
memory, but nobody had multiplied it by the size of a frame.

**No result changed.** The random generator gives the same numbers one row at a time as in one table, so every ± in the README
is still the same.

### 2. A video that was too long was cut short without a word

After 500 frames the run stopped, and the page showed a result as if that were the whole video. Now a warning says so, and
says what to do: look at a frame less often. The check is at the *start* of the loop, so that a video of exactly 500
frames gets no false warning.

### 3. Two videos with the same name

The page keeps a result while you change the scale, and used the file name to know which video it belongs to. Phones and
cameras repeat names, so a second `clip.mp4` showed the result of the first. Now each upload has its own `video_id`, which
Streamlit gives to every upload (`file_id`).

### 4. One stuck pixel made a 16-bit photo black

A 16-bit photo is stretched so that its darkest pixel becomes 0 and its brightest 255 (Day 3). A camera with a 12-bit
sensor uses values up to 4095. If one broken pixel always gives 65535, everything else is squeezed into the lowest 6%, and
the app found 0 of 70 particles. Now a small median filter (3 × 3) runs first, only to find the darkest and the brightest
value. The photo itself is not blurred by it.

### 5. Two small ones

- **`size_text` wrote 99.96 as "100.0"**, with four digits instead of three. It counted the digits before rounding. Now it
  counts them after.
- **The picture for finding the scale bar** is sent to the browser as JPEG. For a noisy photo of 40 megapixels that is 7 MB
  instead of 48 MB, and it takes 0.2 instead of 3 seconds. The particles are still measured on the original.

### How the tests build confidence

There are 10 new tests. Eight of them were also run with the old code, and failed there. A test that passes before the repair
would prove nothing about it. The other two check that nothing else changed, for example that a video which just fits
gets no warning.

Two tests are about memory. One uses `weakref`, a way to look at an object without keeping it alive: if the label image is
gone after counting, the reference is empty. The other uses `tracemalloc`, which notes the most memory that Python used.

### Known limits

- A **scale bar drawn into a 16-bit photo** at 65535 is larger than a stuck pixel, so the median keeps it, and the particles
  are squeezed as before. Save such a photo with 8 bits first.
- The new memory use was measured in the functions, not on the free server with a real long video.

### Interview questions for Day 19, part 2

1. **Why did the limit of 500 frames not protect the memory?**
   It limited the *number* of frames, not their size. 500 label images of 8 MB are 4 GB. A limit is only worth something
   if you multiply it out.
2. **How can the bootstrap use 70 times less memory and give exactly the same answer?**
   It needs only one draw at a time: draw, work out D50, keep that one number, forget the draw. The random numbers come in
   the same order, so the answers are the same.
3. **Why a median, and not simply "ignore the brightest 0.1%"?**
   In a photo with few small bright particles, those particles could *be* the brightest 0.1%. The median looks at
   neighbours instead: a single wild pixel goes, a particle of several pixels stays.
4. **Why is a silent limit worse than an error?**
   With an error you know that something is missing. A result that looks complete gets used.
5. **How do you know that a test really tests the repair?**
   Run it with the old code. It must fail there and pass with the new code.

## 29 December — A ± of exactly zero

A live test with a video of equal circles showed "D50 31.0 px ± 0.0000000000000036 px". `np.std` of 500 equal numbers isn't
always exactly 0: their average is rounded, so each number seems to be a tiny bit away from it. `percentile_uncertainty` now
returns 0 if all 500 answers are the same, apart from rounding.

The same test showed that Streamlit had downloaded the newest code but still ran the old one from its memory. After a
change, **Manage app → ⋮ → Reboot app** makes sure that the new version runs.

### Interview question
**Why is `0.1 + 0.2 == 0.3` false in Python, and what do you do about it?**
Floating-point numbers have about 16 digits, and 0.1 can't be written exactly with them. So don't compare results with
`==`, but ask whether the difference is tiny compared with the numbers themselves.

## Day 19, part 3 — Buffer, 29 December: 32-bit TIFF photos from ImageJ

This time about 30 unusual photos were tried: with a palette, one bit, transparent, CMYK, several pages, cut off in the middle,
one pixel in size, 3000 × 4 pixels. One common kind failed. ImageJ saves a photo as a **32-bit TIFF** after a calculation
such as "subtract background". The app offers TIFF, but answered "Expected a non-empty image with 8 or 16 bits per channel",
which was meant for programmers.

### How it works

An 8-bit photo has whole numbers from 0 to 255. A 32-bit photo can have any number: 0 to 1, below zero, or NaN ("not a
number"). There is no fixed "white", so `_stretch_to_16_bits` in `images.py` uses the photo's own range: the darkest value
becomes 0 and the brightest 65535. From there it is an ordinary 16-bit photo and takes the way that was tested before,
including the protection against stuck pixels. Pixels without a number count as the darkest ones.

**Why not straight to 8 bits?** With only 256 steps, one stuck pixel would squeeze everything else into a few of them, and
the detail would be gone before `to_grayscale` could help. With 65536 steps enough is left.

### How the tests build confidence

A drawn photo is saved in six ways (0 to 1, negative, tiny, whole
numbers with 16 and 32 bits ...), and each must come back as the same photo saved with 16 bits, up to 1 grey level. Three more
tests cover NaN, a photo of only NaN, and a photo of a single value. With the old code, all nine fail.

### Known limits

- **A cut-out photo with a transparent background** is read with the colour that is hidden behind the transparency, which is
  usually black. Black particles on it can't be found. Save such a photo with a white background.
- These files were made by a program for the test. No file from ImageJ itself was tried.

### Interview questions for Day 19, part 3

1. **What is the difference between an 8-bit, a 16-bit and a 32-bit photo?**
   How many brightness steps a pixel can have: 256, 65536, or practically any number, also with decimals.
2. **What is NaN, and why is it dangerous?**
   "Not a number", the result of something like 0 divided by 0. Every comparison with it is false, and the minimum of numbers
   with one NaN is NaN. So `np.isfinite` finds them first.
3. **Does stretching the brightness change the sizes?**
   No. Every pixel stays where it is, and darker stays darker. Only the contrast changes.
4. **Why `float32` and not `float64`?**
   It needs half the memory. For a photo of 40 megapixels that is 160 MB instead of 320, on a small free server.
5. **How do you look for bugs that no test has found?**
   List what a user might really do or upload, especially what the page itself offers, and try each one. Then look at the
   ones that fail, and also at the wording of the message.

## Day 19, part 4 — Buffer, 30 December: photos through an eyepiece, and three smaller faults

A phone held to a microscope takes a round picture with black around it. The app turned such a photo into **one particle of
453 pixels**, without a warning. A photo with a black frame gave no particles at all.

### 1. The black surround

It did damage in two places of the classical method:

| Step | What went wrong | Repair |
|---|---|---|
| `clean_mask` | The black ring counts as particle. The whole view inside it is then a "hole", and was filled | A hole larger than a quarter of the photo is not filled |
| `flatten_light`, `otsu_threshold` | Otsu looks for two groups, but now there are three: black, particles, background. The cut-off moves towards black | `find_view` finds the surround, and both steps only look at the rest |

**The first repair alone looked like success, and wasn't.** All particles were found again. Only a comparison with
the known sizes showed that they came out too small:

| Drawn photo (D of 123 particles, middle error) | Only the first repair | Both |
|---|---|---|
| Black frame | -4.4% | -0.1% |
| Eyepiece, whole circle visible | -8.7% | -0.1% |
| Eyepiece, circle cut by the photo | -6.2% | -0.1% |
| Eyepiece with a soft edge | not measured | +0.4 to +0.6% |

**How `find_view` works.** Black areas that are connected with a corner of the photo *may* be a surround. Three checks follow:

1. **Is it large enough to matter?** At least 2% of the photo.
2. **Is the rest a simple shape?** Stretch a rubber band around it (its *convex hull*). A disc or rectangle fills the band. Bright
   grains on a black background don't, because the background runs in between them.
3. **Does it end with a jump?** Just beside it, the photo must be twice as bright as the limit. A badly lit corner fades slowly.

The third check was added because the old tests failed: with 80% uneven light, a dark corner was taken for a surround. That is
what old tests are for.

**What still doesn't work by itself:** with *Find out automatically*, the round bright view may be taken for one large
bright particle. A bright disc on black could really be one, so the program can't know. The page now warns when one particle
covers more than a quarter of the photo, and says what to choose.

### 2. The box for the scale showed another number than you typed

`0.00125` µm per pixel (an electron microscope) was shown as `0.0013`. The calculation used the right number, but whoever checked
the box had to think that it was wrong. Now it shows six digits that matter instead of four decimals (`ui/inputs.py`).

### 3. A video result could belong to other settings

A video is only measured when you press Start. If you then changed the method or the smallest size, the old numbers stayed, next to
the new settings. Now a note says so. It compares `run.settings`, saved at the start, with what is chosen now. The scale is not part
of it, because that is applied to the finished result at once.

### 4. A video without a single picture gave no answer

Some damaged files can be opened but contain no frame. The page then showed nothing at all. Now there is a message.

### How the tests build confidence

17 new tests. Seven were also run with the code from before this part, and all seven failed there. Others check that
`find_view` stays out of the way: normal photos, a shadow in a corner, bright grains on black, and photos of a single brightness. An all-black photo
crashed the first version of `find_view`.

The table of ten difficult photos (Day 14) is exactly the same as before, and so are both rows that the README quotes from Day 9.
In the row *Classical, default* of Day 9, three numbers moved a little, and they were updated there: on a few of those photos
the automatic choice between dark and bright is wrong anyway.

### Known limits

- These photos were drawn. No real photo through an eyepiece was tried.
- A surround that is grey instead of nearly black is not recognised, and then the sizes can come out several percent too small.
  Cropping the photo to a rectangle inside the view is always the safest.
- YOLO was not changed. It was never trained with such photos.

### Interview questions for Day 19, part 4

1. **Why does a black frame make the particles smaller?**
   Otsu puts its cut-off between two groups. Black pixels pull the darker group down, and the cut-off with it. The edge of a
   particle is a slope from dark to bright, so a lower cut-off meets it further inside.
2. **What is a convex hull?**
   The shape of a rubber band stretched around something. Area divided by the area of the hull says how ragged a shape is: 1
   for a disc, much less for a star.
3. **How did you find out that the first repair wasn't enough?**
   By measuring sizes, not only counting particles. The number of particles was right, so counting alone would have
   hidden it.
4. **Why a warning, and not a better automatic choice?**
   One bright disc on black and a round view on black are the same picture. If the photo doesn't contain the answer, the user
   has to give it.
5. **You changed a central step. How do you know that you broke nothing?**
   The old tests with known answers, and a comparison of about 2,000 masks from the old and the new code. 44 differ, all from
   photos of bright grains that were treated as dark ones.

## Day 19, part 5 — Buffer, 30 December: two kinds of TIFF

Another round of unusual files, this time mostly TIFF. "TIFF" is less a format than a box in which a photo can be stored in dozens of
ways. Of about 20 ways, one gave wrong sizes, and one could have crashed the server.

### 1. Wrong sizes without any warning

A colour photo has three numbers per pixel, and a TIFF may store them in two orders:

```
pixel by pixel:   R G B  R G B  R G B ...     the usual way
plane by plane:   R R R ...  G G G ...  B B B ...
```

OpenCV reads the second one correctly with 8 bits per colour. With 16 or 32 bits it returns numbers that are not even in the file,
different ones each time, and reports no error. A drawn photo with 40 particles became one with **261**.

| Function in `images.py` | What it does |
|---|---|
| `_first_tiff_page` | Reads the description at the start of a TIFF with the small package `tifffile` |
| `_has_colour_planes` | Is this one of the files that OpenCV gets wrong? |
| `_join_colour_planes` | Reads the three planes with `tifffile` and puts them together in the order that OpenCV uses: blue, green, red |

All other files take the same way as before. `tifffile` was already installed, because scikit-image needs it. It is now also in
`requirements.txt`, because our own code uses it.

### 2. A small file that needs gigabytes

Photos above 40 megapixels are refused before they are unpacked (Day 15). The size came from Pillow. But Pillow doesn't know every
kind of TIFF, for example colour with 32 bits, and for unknown files the check was skipped. A file of 868 **kB** with 64 megapixels
got through and needed 2.5 **GB** of memory. A small free server would have run out of memory, for all visitors. Now the size of a
TIFF comes from `tifffile`, which knows these kinds too.

### How the tests build confidence

15 new tests. Twelve save the same photo in both orders (8, 16 and 32 bits, compressed or not, and with the bytes of each number in either
order) and expect the same result. The three colours are different on purpose: with three equal ones, a wrong order of the colours
would not be noticed. The others cover a fourth plane for transparency, a damaged file, and the size limit. Ten of the 15 fail with the old
code. The other five are cases that worked before and must keep working.

### Known limits

- The files were made by a program for the test. No such file from a real microscope was tried.
- Photos stored plane by plane with a rare compression are refused with the usual message. Before, they were read wrongly.
- In these files, a note that says "turn this photo" is ignored. Phones write such notes, but don't save this kind of file.

### Interview questions for Day 19, part 5

1. **Why is a wrong result worse than an error message?**
   After an error you know that you have no result. A wrong number looks like a right one and ends up in a report.
2. **Why not read every photo with `tifffile`?**
   It only reads TIFF, and OpenCV reads all formats here and turns photos the right way up. So only the files that OpenCV gets
   wrong go another way.
3. **What is a decompression bomb?**
   A small file that becomes gigantic when it is unpacked: a black photo compresses to almost nothing. So the size is checked
   first, from the description at the start of the file.
4. **The size check existed already. Why did it fail?**
   For a file that it didn't understand, it answered "0 pixels", which means "fine". A check should be tested with
   things it doesn't know, not only with things that are too large.
5. **What does the order of bytes in a number mean?**
   A 16-bit number has two bytes, and a file may store the large or the small one first. Read the wrong way round, 1 becomes
   256. TIFF says at its start which order it uses: `II` or `MM`.

## Day 19, part 6 — Buffer, 30 December: photos in which 0 means white

About 25 more kinds of files were tried, all holding the same drawn photo with 40 particles. One kind came out as its own
**negative**, without any message.

### What was wrong

A pixel is only a number. A TIFF file has a note that says what the number means:

| Note | 0 is | The highest number is |
|---|---|---|
| `MINISBLACK` (usual) | black | white |
| `MINISWHITE` | white | black |

ImageJ writes the second one for a photo with an "inverted" colour table. OpenCV follows the note for photos with up to 8 bits
per pixel. With 16 or 32 bits it ignores the note, so the dark particles came out bright. With "Find out automatically" the app
still found all 40, because it looks for itself which side is darker. With "Dark particles, bright background" it found **0**. The
neural network would have got the negative too.

### The fix, in `images.py`

- `_is_stored_as_negative` asks two things: does the file say `MINISWHITE`, and does it have more than 8 bits? Only then has OpenCV
  got it wrong. Without the second question, 8-bit photos would be turned round twice.
- `read_photo` then returns `255 - gray` as its last step. By then the photo has values from 0 to 255, so one subtraction is right
  for all kinds: 16 bits, 32 bits, whole numbers and decimals.

### How the tests build confidence

7 new tests. Six save the same numbers twice, once with each note, and expect exactly the negative. Two of them, 1 and 8 bits,
worked before and must keep working. The seventh counts particles in a 16-bit photo, as a user would. The other five fail with the
old code.

### Known limits

- The files were made by a program for the test, not saved by ImageJ itself.
- Transparent parts of a PNG are not treated specially. A particle that was cut out onto a transparent background can come out on
  black. Photos from a microscope are not transparent.

### Interview questions for Day 19, part 6

1. **How can a photo turn into its negative without an error?**
   The numbers were read correctly, but their meaning was not. The note in the file that says "0 is white" was ignored.
2. **The automatic setting still worked. Why fix it?**
   Because the other settings gave 0 particles, the neural network got a kind of photo it never learned from, and the page showed
   a wrong picture.
3. **Why check for more than 8 bits?**
   OpenCV already turns photos with up to 8 bits round. Doing it again would undo that. Two of the tests watch for this.
4. **Why subtract at the end and not at the start?**
   At the start there are many kinds of numbers, also negative ones and decimals, and each would need its own rule. At the end
   every photo has values from 0 to 255.
5. **What if a later version of OpenCV follows the note for 16 bits as well?**
   Then photos would be turned round twice, and five of these tests would fail. That is a good reason to have them.
