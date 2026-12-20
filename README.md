# Particle size analyzer

## Goal

I want to build a tool that takes a microscope or camera image of particles, finds each one (including ones that touch or overlap), measures its size, and shows the size distribution on a dashboard. A user uploads an image, enters a pixel-to-micron scale, and gets back the segmented image, a size histogram with a cumulative curve, and a CSV they can download.

## Method

I'll start with classical OpenCV: grayscale, thresholding, morphological cleanup, then a distance transform and watershed to split touching particles. From each contour I compute area, equivalent diameter and aspect ratio. This works on clean images and gives me a baseline to beat.

For overlapping or noisy cases I'll add YOLOv8-seg from ultralytics. The pretrained segmentation weights come from COCO, which is everyday objects, so they won't recognise particles out of the box. I'll fine-tune the small model on a public particle dataset from Roboflow Universe (after checking its license) and train on Google Colab. If there's time I'll also try Segment Anything zero-shot, since recent papers use it on nanoparticle images.

To compare the methods I'll measure 5-10 images by hand in ImageJ and check each method's particle count, mean diameter and median size against my numbers.

On the distribution itself: an image gives a number-based distribution, where every particle counts once. Lab instruments such as laser diffraction usually report volume-based distributions, and the two can give very different medians. The dashboard will show the number-based result by default, with a volume-weighted view that assumes each particle is a sphere of its equivalent diameter. It will report D10, D50, D90 and span, (D90 - D10) / D50.

The pixel-to-micron scale is entered by hand. I'll check it on an image with a known size before trusting any numbers.

The dashboard is Streamlit with Plotly charts, deployed on Streamlit Cloud. I expect to be limited to a CPU there, so I'll use the nano model and shrink large images. Video input is a stretch goal, where I'd process every few frames instead of all of them.

## Schedule

Week 1: learn OpenCV basics (thresholding, morphology, findContours) and the watershed tutorial. Write a script that counts particles in a clean image and draws boxes with pixel areas.

Week 2: build the watershed pipeline for touching particles and compute equivalent diameter, area and aspect ratio per particle. Fine-tune YOLOv8n-seg on Colab, then compare both methods against my hand measurements.

Week 3: build the Streamlit app with image upload, scale input, segmentation overlay, distribution plots and CSV export.

Week 4: test on 5-10 different images, including noisy and overlapping ones, and write down where it fails. Deploy, clean up the repo and record the 2-minute demo video.

## Evaluation

Count error, mean diameter error and D50 error against the hand-measured images, for the watershed pipeline and the fine-tuned model. I'll also keep a list of the cases that break each method.

## Risks

Heavily overlapping particles will be measured too small, because the hidden part isn't visible, so I'll state that limit in the README. A public dataset may not look like the images I test on, which would hurt the fine-tuned model. In that case I'll lean on the watershed baseline and say so. Free hosting may be too slow for large images, so I'll cap the image size. If fine-tuning takes too long, the classical pipeline alone still meets the project goals.

## Deliverables

A modular Python pipeline for segmentation and size calculation, a deployed Streamlit dashboard with the distribution curve and CSV export, a GitHub repo, and a 2-minute demo video.

