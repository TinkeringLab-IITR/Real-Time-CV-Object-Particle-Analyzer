"""Planar calibration and shape analysis. World dimensions are in mm."""
from dataclasses import dataclass
import math

import cv2 as cv
import numpy as np

DICT = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
PARAMS = cv.aruco.DetectorParameters()
PARAMS.cornerRefinementMethod = cv.aruco.CORNER_REFINE_SUBPIX
DETECTOR = cv.aruco.ArucoDetector(DICT, PARAMS)
# Centres of four upright 20 mm markers on a 260 x 200 mm page.
CENTRES = np.float32([[20, 20], [240, 20], [240, 180], [20, 180]])
OFFSETS = np.float32([[-10, -10], [10, -10], [10, 10], [-10, 10]])
PLANE = np.float32([[0, 0], [800, 0], [800, 560], [0, 560]])
SCALE = 0.25


def board(ppm=4):
    page = np.full((200*ppm, 260*ppm), 255, np.uint8)
    for i, (x, y) in enumerate(CENTRES.astype(int)):
        page[(y-10)*ppm:(y+10)*ppm, (x-10)*ppm:(x+10)*ppm] = (
            cv.aruco.generateImageMarker(DICT, i, 20*ppm))
    return cv.cvtColor(page, cv.COLOR_GRAY2BGR)


def corners(image, with_error=False):
    marks, ids, _ = DETECTOR.detectMarkers(image)
    found = {} if ids is None else dict(zip(ids.flatten(), marks))
    if len(found) != 4 or len(marks) != 4 or set(found) != set(range(4)):
        raise ValueError("Show all four upright board markers, IDs 0 through 3.")
    src = np.vstack([found[i][0] for i in range(4)])
    dst = (CENTRES[:, None] + OFFSETS).reshape(-1, 2)
    matrix, _ = cv.findHomography(dst, src, 0)
    if matrix is None:
        raise ValueError("Degenerate marker geometry")
    projected = cv.perspectiveTransform(dst[None], matrix)[0]
    residual = float(np.max(np.linalg.norm(projected-src, axis=1)))
    if residual > 3:
        raise ValueError("Board alignment error exceeds 3 px. Check lens and marker layout.")
    quad = cv.perspectiveTransform((PLANE/4+30)[None], matrix)[0]
    return (quad, residual) if with_error else quad


def rectify(image, points):
    quad = np.float32(points)
    if (quad.shape != (4, 2) or not np.isfinite(quad).all()
            or not cv.isContourConvex(quad) or cv.contourArea(quad, True) < 10000
            or min(np.linalg.norm(quad-np.roll(quad, 1, axis=0), axis=1)) < 80):
        raise ValueError("Use four clockwise corners of a clear 200 x 140 mm region.")
    return cv.warpPerspective(image, cv.getPerspectiveTransform(quad, PLANE), (800, 560))


def fit_lens(images):
    grid = np.zeros((54, 3), np.float32)
    grid[:, :2] = np.mgrid[:9, :6].T.reshape(-1, 2)
    views = []
    size = None
    for image in images:
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        if size and size != gray.shape[::-1]:
            raise ValueError("All lens calibration images must have identical dimensions.")
        size = gray.shape[::-1]
        ok, pts = cv.findChessboardCornersSB(gray, (9, 6))
        if ok and all(np.mean(np.abs(pts-old)) > 5 for old in views):
            views.append(pts)
    if len(views) < 8:
        raise ValueError("Need 8 distinct views of a 9 x 6 inner-corner chessboard.")
    rms, k, dist, _, _ = cv.calibrateCamera([grid]*len(views), views, size, None, None)
    if not np.isfinite(rms) or rms > 1 or not np.isfinite(k).all():
        raise ValueError("Poor lens fit. Retake sharper views at varied angles.")
    return dict(size=size, k=k, dist=dist, rms=rms)


def lens_maps(profile):
    return cv.initUndistortRectifyMap(profile['k'], profile['dist'], None,
                                      profile['k'], tuple(profile['size']), cv.CV_16SC2)


@dataclass
class Shape:
    contour: np.ndarray
    centre: np.ndarray
    sides: np.ndarray
    area: float
    circularity: float
    reason: str
    uid: int = 0

    @property
    def diameter(self):
        return math.sqrt(4*self.area/math.pi)


def analyze(image, mode="Otsu", particles=False, light=False, factor=SCALE, minimum=80):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    if light:
        gray = cv.bitwise_not(gray)
    gray = cv.GaussianBlur(gray, (5, 5), 0)
    if mode == "Balanced":
        # Estimate the illumination plane from the empty border of the workspace.
        h, w = gray.shape
        xs, ys = np.meshgrid(np.linspace(3, w-4, 30).astype(int),
                             np.linspace(3, h-4, 24).astype(int))
        edge = (xs == 3) | (xs == w-4) | (ys == 3) | (ys == h-4)
        x, y = xs[edge], ys[edge]
        design = np.column_stack((x, y, np.ones_like(x)))
        a, b, offset = np.linalg.lstsq(design, gray[y, x], rcond=None)[0]
        field = a*np.arange(w, dtype=np.float32) + b*np.arange(h, dtype=np.float32)[:, None] + offset
        gray = np.clip(gray.astype(np.float32)-field+220, 0, 255).astype(np.uint8)
        if gray.min() > 190:
            return [], np.zeros_like(gray)
    if mode == "Adaptive":
        mask = cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv.THRESH_BINARY_INV, 101, 7)
    elif mode == "Canny":
        mask = cv.Canny(gray, 40, 120)
    else:
        _, mask = cv.threshold(gray, 0, 255, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)
    if mode != "Canny":
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    shapes = []
    for c in contours:
        area = cv.contourArea(c)
        if area < minimum:
            continue
        centre, dims, _ = cv.minAreaRect(c)
        short, long = sorted(dims)
        x, y, w, h = cv.boundingRect(c)
        why = ""
        if min(x, y, gray.shape[1]-x-w, gray.shape[0]-y-h) < 3:
            why = "border"
        elif short < 6 or area > 0.75*gray.size:
            why = "size"
        elif area < 0.95*cv.contourArea(cv.convexHull(c)):
            why = "merged?"
        elif not particles and (area < 0.88*short*long or
                                len(cv.approxPolyDP(c, 0.025*cv.arcLength(c, True), True)) != 4):
            why = "shape"
        shapes.append(Shape(c, np.array(centre), np.array([long, short])*factor,
                            area*factor**2, 4*math.pi*area/cv.arcLength(c, True)**2, why))
    return shapes, mask


class Tracker:
    """Greedy one-to-one association in the rectified plane, with short dropout tolerance."""
    def __init__(self):
        self.tracks = {}
        self.counter = 0

    def update(self, shapes):
        valid = [s for s in shapes if not s.reason]
        pairs = []
        for key, (prev, age) in self.tracks.items():
            for i, shape in enumerate(valid):
                distance = np.linalg.norm(prev.centre-shape.centre)
                if distance < 55 and np.all(abs(shape.sides/prev.sides-1) < 0.25):
                    pairs.append((distance, key, i))
        used = set()
        for _, key, i in sorted(pairs):
            shape = valid[i]
            if key in used or shape.uid:
                continue
            used.add(key)
            shape.uid = key
            shape.sides = .65*self.tracks[key][0].sides + .35*shape.sides
        self.tracks = {k: (s, age+1) for k, (s, age) in self.tracks.items() if age < 4}
        for shape in valid:
            if not shape.uid:
                self.counter += 1
                shape.uid = self.counter
            self.tracks[shape.uid] = (shape, 0)
