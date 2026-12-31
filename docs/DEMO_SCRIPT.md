# Demo script: 2 minutes

What to click and what to say, for the video and for showing the app live. Every number below comes from the built-in
examples, so it is the same each time. `tests/test_demo_script.py` clicks through the same steps and fails if a number
on the page and a number here stop being equal.

## Before you start

1. **Open https://particle-size-analyzer.streamlit.app 5 minutes early.** The free server sleeps when nobody uses it. If
   the page offers a button to wake the app up, click it.
2. Click through all the steps once. The first YOLO run also loads the network, so it is the slowest.
3. **Reload the page**, so that all settings are back at the start.
4. Browser zoom at 80%, so that the numbers and the charts fit on the screen together.
5. Plan B if the internet fails: `streamlit run app.py` on your own computer shows the same app.

## The script

The words are a suggestion. Say them in your own way, and leave out anything you couldn't explain if asked.

| Time | Click | Say |
|---|---|---|
| 0:00 | Nothing yet. The page shows the drawn example. | "Labs measure particle sizes by hand from microscope photos. It is slow, so few particles get measured. This tool turns a photo into a size distribution." |
| 0:15 | Point at **70** and at the blue outlines. | "This picture is drawn by the program, with 70 particles. It found all 70, and you can check every outline by eye." |
| 0:25 | *Scale* → **I know the µm per pixel** → type `0.5`, press Enter. Scroll to the charts. | "Say one pixel is half a micron. Now the sizes are in microns: D50 is 15.1 µm: half of the particles are smaller. The ± says how uncertain that is, with only 70 particles." |
| 0:40 | *Weigh by* → **volume**, then back to **number**. | "By volume, D50 is 18.5 µm, because large particles hold most of the material. A laser diffraction instrument reports this one." |
| 0:50 | *Scale* → **Unknown: sizes in pixels**. *Photo* → **Example: metal powder (SEM)**. | "Now a real photo from an electron microscope. The classical method cuts the grains to pieces: 85 particles, and a D50 of 20.8 pixels." |
| 1:05 | *How to find the particles* → **YOLOv8-seg**. | "This is a neural network, trained further on 102 photos of metal powder. It finds 45 particles with a D50 of 101 pixels. A person who outlined this photo by hand got 46 and 102. The network never saw this photo in training." |
| 1:25 | Scroll down. Click **Download the report (PDF)** and open it. | "The report has the picture, both distributions and all settings, so somebody else can repeat the measurement." |
| 1:40 | Open the README at *Limitations*. | "On 25 real photos, D50 was off by 2.8% in a typical one. But the only real photos tested were metal powder, and it was never compared with a lab instrument. The limits are written down here." |
| 1:52 | Stay on the README. | "I chose this project and directed the work. Claude, an AI assistant, wrote most of the code, and the README says so. Thank you." |

## With one more minute: the video page

Do this **before** the metal powder, while the method is still *Classical* and the scale is still 0.5.

| Click | Say |
|---|---|
| *What to measure* → **Video** → **Start**. It runs for about 6 seconds, longer on the free server. | "One photo has few particles, a video has hundreds. It looked at 26 frames and counted 9. The others showed particles that were already counted." |
| Point at **377** and the last chart. | "377 is not the number of particles in the sample: some are still counted twice. The sizes are right, and D50 stops moving, so the video was long enough." |

Then go back with *What to measure* → **Photo**.

## Three traps

- **The scale stays when you change the photo.** The metal powder photo has no known scale. With 0.5 still filled in, the
  page would show microns that mean nothing. That is why the script goes back to pixels first.
- **The method stays too.** With YOLO still on, the drawn video gives 238 particles and sizes that are too large, because
  its particles are dark and the network learned from bright ones.
- **Don't say "it is 97% accurate"** or anything like it. Say which number, on which photos: "D50 off by 2.8% in a
  typical photo, on 25 photos of metal powder".

## Questions you may get

Short answers are here, the reasons are in the section of [WALKTHROUGH.md](WALKTHROUGH.md) in brackets.

1. **Is the network your own?** No. YOLOv8 comes from Ultralytics and was trained on everyday photos. It was trained
   further here, on 102 outlined photos from a public dataset. (Day 8)
2. **Why keep the classical method, if YOLO is better?** It is only better on photos like its training photos. On noisy,
   blurred or pale ones it finds almost nothing, and the classical method finds nearly everything. (Day 14)
3. **How do you know that the sizes are right?** Three checks: drawn images with known sizes, outlines drawn by a person,
   and 400 repeats to see whether the ± is honest. (Days 6, 9 and 17)
4. **What is new here, compared with ImageJ?** Finding particles with a threshold and a watershed is standard, and ImageJ
   does it too. Here each D value has an uncertainty that was tested, a video doesn't count the same view twice, and two
   methods can be compared in one click. (Days 6, 13 and 17)
5. **What did the AI do, and what did you do?** Answer this one truthfully and in your own words. The section *AI use* in
   the README is the starting point.
6. **What would you do next?** Outline photos of another material, train on them, and compare one sample with a laser
   diffraction instrument.
