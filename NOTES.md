# Short notes

## Tools
Python, OpenCV, NumPy, SciPy, pandas, Plotly, Streamlit, pytest, Git and GitHub, Streamlit Cloud,
and AI assistants (Claude and Gemini).

## What broke
- My first virtual environment picked up the old system Python 3.9. I rebuilt it with Python 3.13.
- The script couldn't find my test image because the file extension didn't match the name in the code.
- Otsu failed on my coin photo. The histogram didn't have two clear groups and the lighting was uneven.
- Adaptive thresholding made big coins hollow with a small block size, and filled textured paper with speckle.
- Contours counted 32 particles where there were 40, because touching ones merge.
- Watershed still struggles with real coins because of reflections and stacking.
- The normal OpenCV package isn't suited to a server, so the deployed app uses the headless one.

## What I learned
- Thresholding and morphology decide most of the result. Watershed can't fix a bad mask.
- A ratio that is too high in seed selection swallows small neighbours, and one global cutoff loses small particles.
- Watershed marks boundaries with -1. Dropping those pixels shrinks every particle.
- Lengths scale with the calibration factor, areas with its square.
- The same data gives very different D50 by number and by volume, so the basis has to be stated.
- Testing against known answers is much more reliable than looking at the picture.