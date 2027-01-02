import cv2
import math
import numpy as np
import pandas as pd
import streamlit as st

from src.segmentation import segment_particles, METHOD_NAMES
from src.measurements import measure_particles
from src.particle_stats import calculate_statistics
from src.visualization import create_overlay


def flag_split_regions(contours, binary, measurements):
    _, labels = cv2.connectedComponents(binary)

    groups = {}

    for particle in measurements:
        contour = contours[particle["particle_id"] - 1]
        x, y = contour[0, 0]

        component = int(labels[y, x])

        if component > 0:
            groups.setdefault(component, []).append(particle)

    for group in groups.values():
        if len(group) > 1:
            for particle in group:
                warning = "Separated region - overlap may bias size"

                if particle["quality_warning"] == "No warnings":
                    particle["quality_warning"] = warning
                else:
                    particle["quality_warning"] += "; " + warning

    return measurements


def create_case(name, particles, polarity="dark", noise=0, gradient=0):
    background = 240 if polarity == "dark" else 20
    foreground = 30 if polarity == "dark" else 230

    image = np.full((600, 800), background, dtype=np.uint8)
    truth = []

    for particle_id, (x, y, rx, ry) in enumerate(particles, start=1):
        if rx == ry:
            cv2.circle(image, (x, y), rx, foreground, -1)
        else:
            cv2.ellipse(
                image, (x, y), (rx, ry),
                0, 0, 360, foreground, -1
            )

        truth.append({
            "id": particle_id,
            "x": x,
            "y": y,
            "diameter": 2 * math.sqrt(rx * ry)
        })

    if noise or gradient:
        rng = np.random.default_rng(42)

        image = image.astype(float)
        image += rng.normal(0, noise, image.shape)
        image += np.linspace(-gradient, gradient, image.shape[1])
        image = np.clip(image, 0, 255).astype(np.uint8)

    return {
        "name": name,
        "image": cv2.cvtColor(image, cv2.COLOR_GRAY2BGR),
        "truth": truth,
        "polarity": polarity
    }


def create_low_contrast_case(polarity):
    height, width = 280, 400
    gray = np.tile(
        np.linspace(70, 210, width, dtype=np.float32), (height, 1)
    )
    particles = [
        (55, 60, 10), (160, 60, 14), (280, 70, 12),
        (100, 185, 16), (310, 195, 11)
    ]
    mask = np.zeros((height, width), dtype=np.uint8)
    truth = []

    for particle_id, (x, y, radius) in enumerate(particles, start=1):
        cv2.circle(mask, (x, y), radius, 255, -1)
        truth.append({
            "id": particle_id,
            "x": x,
            "y": y,
            "diameter": 2 * radius
        })

    gray[mask > 0] -= 45
    gray = gray.astype(np.uint8)
    if polarity == "light":
        gray = 255 - gray

    return {
        "name": f"Low contrast on strong gradient ({polarity})",
        "image": cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
        "truth": truth,
        "polarity": polarity
    }


def build_cases():
    clean = [
        (120, 130, 30, 30),
        (300, 150, 45, 45),
        (530, 130, 60, 60),
        (220, 390, 75, 75),
        (570, 400, 90, 90)
    ]

    overlap = [
        (170, 150, 55, 55),
        (250, 150, 55, 55),
        (510, 170, 65, 65),
        (610, 170, 65, 65),
        (400, 410, 60, 60)
    ]

    return [
        create_case("Clean circles", clean),
        create_case("Overlapping circles", overlap),
        create_case("Gaussian noise", clean, noise=25),
        create_case("Bright particles", clean, polarity="light"),
        create_case("Uneven illumination", clean, noise=8, gradient=65),
        create_case("Unequal overlapping particles", [
            (200, 200, 75, 75),
            (285, 200, 35, 35),
            (570, 350, 55, 55)
        ]),
        create_case("Irregular elliptical particles", [
            (150, 150, 70, 30),
            (400, 150, 45, 85),
            (250, 400, 60, 40),
            (600, 400, 80, 50)
        ]),
        create_case("Boundary-clipped particles", [
            (15, 150, 55, 55),
            (330, 200, 60, 60),
            (570, 400, 75, 75)
        ]),
        create_low_contrast_case("dark"),
        create_low_contrast_case("light")
    ]


def evaluate_measurements(truth, measurements):
    candidates = []

    for ti, original in enumerate(truth):
        for mi, measured in enumerate(measurements):
            distance = math.hypot(
                original["x"] - measured["centroid_x"],
                original["y"] - measured["centroid_y"]
            )

            if distance <= original["diameter"] / 2:
                candidates.append((distance, ti, mi))

    used_truth = set()
    used_measured = set()
    comparisons = []

    for distance, ti, mi in sorted(candidates):
        if ti in used_truth or mi in used_measured:
            continue

        used_truth.add(ti)
        used_measured.add(mi)

        expected = truth[ti]["diameter"]
        actual = measurements[mi]["diameter_px"]
        error = abs(actual - expected)

        comparisons.append({
            "Reference ID": truth[ti]["id"],
            "Detected ID": measurements[mi]["particle_id"],
            "Reference diameter (px)": expected,
            "Measured diameter (px)": actual,
            "Absolute error (px)": error,
            "Error (%)": error / expected * 100
        })

    errors = [row["Error (%)"] for row in comparisons]

    summary = {
        "Reference count": len(truth),
        "Detected count": len(measurements),
        "Matched": len(comparisons),
        "Missed": len(truth) - len(used_truth),
        "Unmatched detections": len(measurements) - len(used_measured),
        "Precision (%)": 100 * len(comparisons) / len(measurements) if measurements else None,
        "Recall (%)": 100 * len(comparisons) / len(truth) if truth else None,
        "F1-score (%)": 200 * len(comparisons) / (len(truth) + len(measurements)) if truth or measurements else None,
        "Mean diameter error (%)": float(np.mean(errors)) if errors else None
    }

    return summary, comparisons


def render_sensitivity(image, settings):
    st.subheader("Watershed Sensitivity Analysis")

    rows = []
    scale = settings["scale"]

    for threshold in [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]:
        contours, _, instances = segment_particles(
            image,
            method="watershed",
            min_area=settings["min_area"],
            seed_ratio=threshold,
            polarity=settings["polarity"],
            repair_mask=settings.get("repair_mask", False),
            enhance_contrast=settings.get("enhance_contrast", False),
            threshold_method=settings.get("threshold_method", "otsu"),
            adaptive_block_size=settings.get("adaptive_block_size", 51),
            adaptive_offset=settings.get("adaptive_offset", 5),
            blur_sigma=settings.get("blur_sigma", 0.0), return_instances=True
        )

        measurements = measure_particles(
            contours, image.shape, scale,
            settings.get("shape_profile", "rounded"), instances=instances
        )
        stats = calculate_statistics(measurements, scale is not None)

        rows.append({
            "Seed threshold": threshold,
            "Particle count": len(measurements),
            "D50": stats.get("d50")
        })

    table = pd.DataFrame(rows)

    left, right = st.columns(2)

    with left:
        st.write("Particle count vs. threshold")
        st.line_chart(table.set_index("Seed threshold")[["Particle count"]])

    with right:
        unit = "µm" if scale is not None else "px"
        st.write(f"D50 vs. threshold ({unit})")
        if table["D50"].notna().any():
            st.line_chart(table.set_index("Seed threshold")[["D50"]])
        else:
            st.info("No particles detected at these thresholds.")

    st.dataframe(table.round(3), hide_index=True, width="stretch")

    st.caption(
        "Stable results across thresholds indicate parameter robustness, "
        "but do not guarantee measurement accuracy."
    )


def render_reliability_lab(settings):
    st.header("Accuracy & Reliability Lab")

    st.caption(
        "Ten reproducible synthetic test images with known geometry. "
        "Diameter errors use the nominal full particle dimensions, "
        "including particles partially hidden by overlap or clipping. "
        "Benchmark polarity follows each test case; diameter errors use pixels."
    )

    threshold_method = settings.get("threshold_method", "otsu")
    threshold_description = f"Selected threshold method: {threshold_method}"
    if threshold_method == "adaptive":
        threshold_description += (
            f" | Window: {settings.get('adaptive_block_size', 51)} px"
            f" | Contrast offset: {settings.get('adaptive_offset', 5)}"
        )
    st.caption(threshold_description)

    cases = build_cases()
    results = []
    detailed = {}

    for case in cases:
        for method in METHOD_NAMES:
            contours, binary, instances = segment_particles(
                case["image"],
                method=method,
                min_area=settings["min_area"],
                seed_ratio=settings["seed_ratio"],
                polarity=case["polarity"],
                repair_mask=settings.get("repair_mask", False),
                enhance_contrast=settings.get("enhance_contrast", False),
                threshold_method=settings.get("threshold_method", "otsu"),
                adaptive_block_size=settings.get("adaptive_block_size", 51),
                adaptive_offset=settings.get("adaptive_offset", 5),
                blur_sigma=settings.get("blur_sigma", 0.0),
                peak_prominence=settings.get("peak_prominence", 3.0),
                edge_sigma=settings.get("edge_sigma", 2.5),
                edge_prominence=settings.get("edge_prominence", 4.0),
                edge_quantile=settings.get("edge_quantile", 0.9),
                edge_support=settings.get("edge_support", 0.7), return_instances=True
            )

            measurements = measure_particles(
                contours, case["image"].shape,
                shape_profile=settings.get("shape_profile", "rounded"), instances=instances
            )

            if method in ("watershed", "peak_watershed"):
                flag_split_regions(contours, binary, measurements)

            summary, comparisons = evaluate_measurements(
                case["truth"], measurements
            )

            results.append({
                "Test case": case["name"],
                "Algorithm": METHOD_NAMES[method],
                "Threshold method": "Not applicable" if method == "edge_watershed" else threshold_method,
                **summary
            })

            detailed[(case["name"], method)] = {
                "image": case["image"],
                "contours": contours,
                "instances": instances,
                "measurements": measurements,
                "comparisons": comparisons
            }

    table = pd.DataFrame(results)

    st.subheader("Benchmark Results")
    st.dataframe(table.round(3), hide_index=True, width="stretch")

    st.caption(
        "Diameter errors are calculated for centroid-matched detections only. "
        "Precision, recall and F1-score use the same one-to-one "
        "centroid matching rule. Missed and unmatched particles are reported separately."
    )

    st.download_button(
        "Download benchmark report",
        data=table.to_csv(index=False),
        file_name="particlelens_benchmark.csv",
        mime="text/csv",
        on_click="ignore"
    )

    st.subheader("Inspect Test Results")

    name = st.selectbox(
        "Test image",
        [case["name"] for case in cases]
    )

    method = st.selectbox(
        "Benchmark algorithm",
        ["watershed", "contours", "peak_watershed", "edge_watershed"],
        format_func=METHOD_NAMES.get
    )

    selected = detailed[(name, method)]

    left, right = st.columns(2)

    left.image(
        selected["image"],
        caption="Ground-truth test image",
        channels="BGR",
        width="stretch"
    )

    right.image(
        create_overlay(
            selected["image"],
            selected["contours"],
            selected["measurements"],
            show_ids=settings.get("show_ids", True), instances=selected["instances"]
        ),
        caption="Detected particles",
        channels="BGR",
        width="stretch"
    )

    st.dataframe(
        pd.DataFrame(selected["comparisons"]).round(3),
        hide_index=True,
        width="stretch"
    )

    case = next(case for case in cases if case["name"] == name)

    if st.checkbox("Run sensitivity analysis"):
        case_settings = {
            **settings,
            "polarity": case["polarity"],
            "scale": None
        }

        render_sensitivity(case["image"], case_settings)
