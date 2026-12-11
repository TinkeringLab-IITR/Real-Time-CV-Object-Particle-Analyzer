Real-Time CV Object and Particle Analyzer
I plan to build a Python and OpenCV tool that counts visible objects or particles in a video frame and estimates their size in pixels. My first test will use a recorded clip of rice grains spread across a dark sheet. This gives me a known count and lets me replay the same frames while tuning the detector.
Proposed approach
1. Convert each frame to grayscale and apply a threshold to separate the grains from the background. If shadows cause missed detections, I’ll compare a global threshold with an adaptive one.
2. Label the connected regions in the resulting mask and filter out small specks by area. For each remaining region, draw its outline and centroid, then display the frame’s count and each region’s area in pixels squared.
3. Check a few frames by hand and record missed grains, false detections, and cases where touching grains merge into one region. If merging is a frequent error, I’ll try watershed segmentation on those frames.
4. Run the same pipeline on a webcam feed and measure the processed frames per second at a fixed resolution.
My first milestone is a short annotated clip with a count I can verify by hand. Once that works, I’ll try other objects and lighting conditions to see where the approach needs to change.