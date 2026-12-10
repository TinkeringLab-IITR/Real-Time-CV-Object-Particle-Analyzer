# Initial Proposal: Calibrated Object Sizing with a Fixed Camera



## Problem

A camera can show that one object looks bigger than another, but pixel width alone does not tell us the real size. I want to build a tool that estimates the length and width of flat objects in millimetres and shows how close those estimates are to measurements taken by hand.



## Proposed approach

I will place a ruler and the objects on the same flat surface, with the camera fixed directly above them. I will use two ruler marks to calculate the scale. For example, if 50 mm spans 200 pixels, the scale is 0.25 mm per pixel. If the camera moves or its resolution changes, I will recalibrate before reporting measurements.



I will use Python and OpenCV to separate the objects from a contrasting background and find their outlines. For each object, I will fit a rotated rectangle around its outline so that turning a flat rectangular object on the table does not inflate its measured width. I will convert the two side lengths from pixels to millimetres and display them on the image. I will start with a still photo and add live webcam measurements once that works.



## Validation

I will measure the length and width of three flat objects by hand, then compare those measurements with the program's estimates. I will repeat the test with each object turned at a different angle on the table and report the mean absolute error in millimetres. For the webcam version, I will also measure processing time per frame on my laptop and note how a lighting change affects the results.



## Demo and limitations

The demo will show a known-size object, its estimated dimensions, and the ruler measurement side by side. The first version will focus on separated objects on a flat surface. Touching objects, tilted camera views, and objects at different heights are outside the initial scope because they can make the measurements unreliable.

