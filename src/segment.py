"""Instance segmentation on individual foreground components."""
import cv2
import numpy as np


def find_objects(mask, min_area=5):
    """One external outline per connected silhouette, including enclosed holes."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c for c in contours if cv2.contourArea(c) >= max(0.5, min_area)]


def _fit_arc(points, tolerance=0.025):
    """Least-squares circle fit. Reject short arcs and non-circular boundaries."""
    if len(points) < 10:
        return None
    xy = points.astype(float)
    a = np.column_stack((2 * xy, np.ones(len(xy))))
    x, y, k = np.linalg.lstsq(a, (xy ** 2).sum(axis=1), rcond=None)[0]
    r = np.sqrt(max(0, k + x*x + y*y))
    if r < 3 or len(points) < 1.18 * r:
        return None
    error = np.hypot(xy[:, 0] - x, xy[:, 1] - y) - r
    if np.mean(error**2) > max(0.60, tolerance * r)**2:
        return None
    return x, y, r


def _round_cluster(region, gap):
    """Use inward corners to break a silhouette into arcs, then check their union.

    Fitted disks may share pixels. This lets two round particles keep their full
    diameters. An unsupported fit falls back to a split of the visible area.
    """
    contour = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0]
    pts = contour[:, 0]
    epsilon = max(1.05, min(region.shape) * 0.018)
    poly = cv2.approxPolyDP(contour, epsilon, True)[:, 0]
    if len(poly) < 5 or len(poly) > 150:
        return None
    # OpenCV external contours run clockwise in Cartesian coordinates.
    v = poly - np.roll(poly, 1, axis=0)
    w = np.roll(v, -1, axis=0)
    corners = poly[v[:, 0] * w[:, 1] > v[:, 1] * w[:, 0]]
    if not 2 <= len(corners) <= 32:
        return None
    cuts = sorted(np.argmin(((pts - p)**2).sum(axis=1)) for p in corners)
    arcs = []
    for start, end in zip(cuts, cuts[1:] + [cuts[0] + len(pts)]):
        points = pts[np.arange(start, end + 1) % len(pts)]
        fit = _fit_arc(points)
        if fit:
            arcs.append(fit)
        elif len(points) >= 32:
            # Two very close circles can meet at a shallow, smoothed corner.
            # Prefer the split with the lowest total radial error.
            best_error, best = np.inf, None
            for cut in np.linspace(12, len(points) - 12, 17, dtype=int):
                halves = points[:cut], points[cut:]
                fits = [_fit_arc(part) for part in halves]
                if None in fits:
                    continue
                error = sum(np.sum((np.hypot(p[:, 0]-x, p[:, 1]-y)-r)**2)
                            for p, (x, y, r) in zip(halves, fits))
                if error < best_error:
                    best_error, best = error, fits
            if best:
                arcs.extend(best)
            else:
                relaxed = _fit_arc(points, tolerance=0.045)
                if relaxed:
                    arcs.append(relaxed)

    disks, union, centers = [], np.zeros_like(region), []
    for x, y, r in sorted(arcs, key=lambda arc: -arc[2]):
        if any(np.hypot(x - cx, y - cy) < max(gap, 0.48 * r) for cx, cy in centers):
            continue
        if not (r - 1 <= x <= region.shape[1] - r and r - 1 <= y <= region.shape[0] - r):
            continue
        theta = np.linspace(0, 2 * np.pi, max(32, int(2 * np.pi * r)), endpoint=False)
        disk = np.rint(np.column_stack((x + r*np.cos(theta), y + r*np.sin(theta))))
        disk = disk.astype(np.int32).reshape(-1, 1, 2)
        fill = cv2.drawContours(np.zeros_like(region), [disk], 0, 255, -1)
        area = cv2.countNonZero(fill)
        if cv2.countNonZero(cv2.subtract(fill, region)) > 0.045 * area:
            continue
        if cv2.countNonZero(cv2.subtract(fill, union)) < 0.08 * area:
            continue
        disks.append(disk)
        centers.append((x, y))
        union |= fill
    if len(disks) >= 2 and cv2.countNonZero(cv2.absdiff(region, union)) < 0.07 * cv2.countNonZero(region):
        return disks
    return None


def _watershed(region, gap):
    # Padding gives even a particle at the image edge a well-defined distance map.
    dist = cv2.distanceTransform(region, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    dist = cv2.GaussianBlur(dist, (0, 0), 1.1)
    window = 2 * max(1, gap) + 1
    peaks = (dist >= cv2.dilate(dist, np.ones((window, window), np.uint8))) & (dist > 1.6)
    n, seeds, stats, _ = cv2.connectedComponentsWithStats(peaks.astype(np.uint8))
    if n <= 2:
        return None
    # Collapse each flat peak to one seed and suppress nearby maxima on ridges.
    markers = np.zeros_like(seeds)
    centers = []
    maxima = []
    for label, (x, y, w, h, _) in enumerate(stats[1:], 1):
        ys, xs = np.nonzero(seeds[y:y+h, x:x+w] == label)
        maxima.append((int(y + ys[len(ys)//2]), int(x + xs[len(xs)//2])))
    for y, x in sorted(maxima, key=lambda p: -dist[p]):
        r = dist[y, x]
        if markers[y, x] or any(np.hypot(x - a, y - b) < max(gap, 0.9 * r) for a, b in centers):
            continue
        centers.append((x, y))
        cv2.circle(markers, (int(x), int(y)), max(1, int(r * 0.42)), len(centers) + 1, -1)
    if len(centers) <= 1:
        return None
    markers[region == 0] = 1
    flat = cv2.cvtColor(region, cv2.COLOR_GRAY2BGR)
    cv2.watershed(flat, markers)
    # Assign watershed ridges once, without dilating both neighbours into each other.
    ridge = (markers == -1) & (region != 0)
    markers[ridge] = cv2.dilate(markers.astype(np.float32), None)[ridge]
    pieces = []
    for label in range(2, len(centers) + 2):
        cs = find_objects(np.uint8(markers == label), 0)
        if cs:
            pieces.append(max(cs, key=cv2.contourArea))
    return pieces


def watershed_split(img, mask, min_distance=5, min_area=5, fit_round=True, round_only=False):
    """Split only non-convex blobs. Process local crops to avoid a full scan per particle."""
    contours = []
    for c in find_objects(mask, min_area):
        area = cv2.contourArea(c)
        if area < 2 * min_area or area >= 0.975 * cv2.contourArea(cv2.convexHull(c)):
            contours.append(c)
            continue
        x, y, w, h = cv2.boundingRect(c)
        offset = np.array([x - 2, y - 2], dtype=np.int32)
        region = np.zeros((h + 4, w + 4), np.uint8)
        cv2.drawContours(region, [c - offset], 0, 255, -1)
        gap = max(1, int(min_distance))
        pieces = _round_cluster(region, gap) if fit_round else None
        if not pieces and not round_only:
            pieces = _watershed(region, gap)
        kept = [p + offset for p in pieces or [] if cv2.contourArea(p) >= min_area]
        contours.extend(kept if len(kept) >= 2 else [c])
    return contours
