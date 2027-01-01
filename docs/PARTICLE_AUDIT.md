# Particle audit

Run `python -m streamlit run app.py` from the project root in the app environment. Open **Particle Audit** in the left navigation. This page runs the existing trained YOLOv8s model in its own Python environment. Run YOLO starts one local process per click. The current result stays in that Streamlit session. Changing the score threshold or inspecting particles needs no new inference.

## First demonstration

Choose EMPS validation image `f3b36fb2ab` and confidence 0.35. Click Run YOLO. The earlier validation recorded 243 reference particles, 244 predictions, 233 matches, 10 misses and 11 extras. These are comparison values. The dashboard calculates all values from live predictions. Small numerical differences can occur across devices. Toggle **Show only missed and extra particles** to expose the discrepancies. In the inspector, compare crops and look at the overlap of a matched particle. Changing the confidence threshold recomputes one-to-one matching.

The image count difference is extras minus misses. The number of unmatched instances is extras plus misses. A misplaced prediction can contribute to both totals. A red region is a reference with no qualifying match. An orange region is an unmatched prediction. They can overlap. The inspector separates individual masks. Predictions on unlabelled uploads appear in blue. No detection accuracy is inferred for them.

## Measurement and matching

The model runs at 640 px with native-size masks, NMS IoU 0.70, a 600-detection ceiling and confidence floor 0.05. We retain nonempty masks scoring at least the slider threshold. The existing benchmark computes a maximum-cardinality one-to-one assignment at mask IoU of at least 0.50. IoU is the intersection area divided by the union area. The default confidence 0.35 was selected on validation. Equivalent diameter is the diameter of a circle with the same foreground pixel count. All lengths here are in pixels. Confidence is a model score. A shape warning is a prompt to inspect a particle.

Use only the validation subset for development. The EMPS selector takes IDs from the committed conversion manifest. Keep the 83 test images out of manual uploads until final evaluation.

## Local setup

The application environment needs the existing app dependencies. The worker uses the separate YOLO environment with the existing trained model, using CUDA when available and CPU otherwise. The defaults assume these sibling folders beside the project.

| Setting | Default path relative to the project's parent |
|---|---|
| PARTICLELENS_PYTHON | particle-yolo-env/Scripts/python.exe on Windows or particle-yolo-env/bin/python elsewhere |
| PARTICLELENS_WEIGHTS | particle-yolo-runs/emps_yolov8s/weights/best.pt |
| PARTICLELENS_EMPS | emps-source |

If needed set the environment variables to absolute paths before launching Streamlit. The worker checks the validated checkpoint digest before loading. This preview supports local use and uploads of PNG or JPEG images up to 2048 pixels per side. Keep the model weights and dataset outside Git. For validation use the original images and integer segmentation maps. To run the audit tests use `python -m unittest discover -s tests -p test_particle_audit.py -v`.
