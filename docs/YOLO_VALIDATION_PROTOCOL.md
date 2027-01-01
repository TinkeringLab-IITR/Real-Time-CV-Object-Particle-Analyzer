# Validation-only model and confidence selection

The model resolution sweep using converted YOLO labels gave 72.63% mask mAP50–95 for YOLOv8n at 960 pixels, compared with 68.56% at 640. The 960-pixel YOLOv8s obtained 69.56%. This is useful preliminary evidence, not a final measurement accuracy study.

The original 55 validation images must come from the published training split. The script checks split separation and 1,346 reference instances, predicts per-instance masks at original image dimensions, and uses the same one-to-one IoU matcher as the classical benchmark. It never reads the final 83 test masks or images. It evaluates 11 confidence thresholds without re-running inference at each threshold. Existing NMS IoU (0.7) and maximum detections (600) remain fixed.

Run both checkpoints at 640 and 960. Inspect micro and macro F1, matched IoU, count bias and MAE, matched diameter MAE/MAPE, D10/D50/D90 errors, and prediction time. Matched-only size errors must be interpreted with recall; distribution errors exclude empty distributions and report coverage. Empty predicted masks are excluded as unmeasurable and counted separately. Latency measures inference plus mask transfer/extraction at the lowest confidence, not full app latency nor threshold-specific latency.

Ranking is by micro F1, then count MAE, then matched diameter MAE; actual model selection also considers size-distribution error, latency and intended deployment. All model and threshold experiments remain on validation. Freeze a checkpoint, inference resolution, threshold, NMS and mask extraction settings before final independent evaluation. Reuse these masks and IoU matches for the upcoming interactive Audit Mode. Develop Trust Map stability scoring using validation only; confidence is a ranking baseline, not measured probability or physical uncertainty.

## Comparing the candidates

The current run checks each split against the exact ID lists in docs/EMPS_YOLO_DATASET_SUMMARY.json and checks the 16 previously examined IDs against the published test list. This detects ID swaps even if counts are unchanged. ID disjointness cannot exclude near-duplicates or multiple images of the same specimen.

Use model_comparison.csv for the main validation comparison. Each of the 55 images gets a threshold fitted on the other 54 images for that configuration. The weights are fixed, and checkpoint selection has already used validation. This addresses optimism from choosing a threshold on the same image, while the final 83 images remain reserved for the frozen pipeline. Use leaderboard.csv to pick a fixed operating threshold on all 55 images after choosing the configuration. Rows are sorted by F1 for convenience. A small difference in F1 alone is insufficient to declare a winner.

Read micro F1 alongside image-averaged macro F1 and F1 at IoU 0.75, where masks must overlap more closely. Compare count MAE, diameter bias and MAE on matches, and D10, D50 and D90 errors across complete predicted distributions. Check how many images contributed to each distribution metric. With few particles in an image a single miss may strongly affect the median. Report sizes in pixels unless calibrated.

paired_differences.csv shows A minus B on the same 55 images, with percentile ranges for 2,000 paired resamples of fixed fold results. Positive F1 favors A, negative count MAE favors A. Treat these as sensitivity checks only. They omit threshold refitting and checkpoint selection variability. Avoid interpreting small gaps or ranges spanning zero as clear wins.

detections.csv logs confidence, size, location and candidate matches at IoU >= 0.5 before threshold selection. A candidate edge is a possible association, not a confirmed one-to-one match. To render audit overlays, rerun the chosen checkpoint on a labelled sample at the fixed settings and apply the same matcher. Mask arrays are not saved. The data does not establish prediction stability under perturbations, which needs a separate Trust Map experiment.
