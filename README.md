# Real-Time CV Object & Particle Size Analyzer

Proposal for the Tinkering Lab project drive. This is an individual submission and I'm a 2nd year student, so I'm working on it independently. The plan below might change a bit as I build, but this is where I'm starting.

## What problem am I solving?
In places like crystallization, pharma, and materials labs, the size of the particles in a sample matters a lot. Right now a lot of that is measured by hand from microscope images, which takes around 15 to 30 minutes for one sample.

The part that makes this tricky is that particles touch and overlap each other. If you just count blobs in an image, two touching particles get counted as one big object, so both the count and the sizes come out wrong. I want to handle that properly.

## What I want to build
A tool that takes a microscope image (or a video), finds every particle even when they overlap, measures each one in pixels or microns, and shows the size distribution on a small interactive dashboard. You should be able to upload an image, enter a scale like `"100 microns = 200 pixels"`, and get back:

- The image with every particle outlined
- A table with the size of each particle
- A size distribution graph (histogram plus cumulative curve, with D10, D50, and D90)
- Downloadable CSV reports

## How I plan to do it
I'll start with plain OpenCV: grayscale, blur, thresholding, and some cleanup to remove noise. After that comes the main part, which is splitting overlapping particles. The idea I'll use is the **distance transform with watershed**. In the distance map every round particle has a peak at its centre, so if I start flooding from those peaks, the boundary ends up exactly where two particles touch.

For each particle I'll then work out the area, the equivalent diameter (the diameter of a circle with the same area), the aspect ratio, and how circular it is. Converting to microns is just multiplying by the scale. The dashboard will be built with **Streamlit** and the graphs with **Plotly**.

The brief also mentions YOLOv8 segmentation. I'll try that as a comparison if I have time, but watershed will be the main method since it needs no training data and I can explain exactly how it works.

## Plan
- [ ] **Week 1:** Set up the tools and Git workflow, learn the OpenCV basics (thresholding, morphology, contours). Goal is a script that counts objects in a clean image and draws a box and the pixel area on each one.
- [ ] **Week 2:** The core version. Watershed for overlapping particles, then size measurements for every particle and the pixel-to-micron conversion. Goal is an accurate count and a size table for the sample images.
- [ ] **Week 3:** The Streamlit dashboard with image and video upload, the scale input, the overlay, the live size distribution graph, and CSV export. I also want to add something of my own here—right now I'm thinking of a live webcam mode, but I'll decide once I see how Week 2 goes.
- [ ] **Week 4:** Test on 5 to 10 different images including noisy and overlapping ones, fix bugs, write down the limitations honestly, finish this README, deploy on Streamlit Cloud, and record the 2-minute demo video.

## How I'll check it works
I don't want to just trust the output, so I'll make synthetic test images where I already know the right answer (for example, 40 particles of a known size) and check that the program gives the same count and sizes. I'll write a few automated tests with `pytest` so that if I break something later I find out quickly. In Week 4 I'll also try some real microscope photos, since those will be messier than my own test images, and note where it struggles.

## What I'll submit
- The Python pipeline (segmentation and size measurement) as a modular codebase
- The deployed Streamlit dashboard with the size distribution curve and CSV download
- This GitHub repo with a proper README
- A 2-minute demo video
- Short notes on the tools I used, what broke, and what I learned

## Tools
Python, OpenCV, NumPy, SciPy, pandas, Plotly, Streamlit, pytest, Git, and GitHub. YOLOv8 (`ultralytics`) as an optional comparison.

## How I'm working
I'm building this in weekly stages with small commits, and I test each stage before moving to the next one.