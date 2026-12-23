from __future__ import annotations

import math
import heapq

import cv2
import numpy as np


def build_fracture_semantic_labels(
    parameters: dict[str, object],
) -> dict[str, str | None]:
    """Map the four retained fracture parameters to categorical semantics.

    Direction sectors are 45-degree octants centred on the named direction,
    so both 0 and 360 degrees are north. Width thresholds match the prompt
    project's normal-width semantic bins.
    """

    width = parameters.get("normal_mean_width_px")
    if isinstance(width, (int, float)) and math.isfinite(float(width)):
        width_px = float(width)
        if width_px < 4.0:
            width_label = "narrow"
        elif width_px < 10.0:
            width_label = "medium"
        else:
            width_label = "wide"
    else:
        width_label = None

    dip = parameters.get("apparent_dip_px_deg")
    if isinstance(dip, (int, float)) and math.isfinite(float(dip)):
        dip_deg = float(dip)
        if dip_deg < 5.0:
            dip_label = "horizontal_fracture"
        elif dip_deg <= 45.0:
            dip_label = "low_angle_fracture"
        else:
            dip_label = "high_angle_fracture"
    else:
        dip_label = None

    direction = parameters.get("relative_dip_direction_deg")
    if isinstance(direction, (int, float)) and math.isfinite(float(direction)):
        octants = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
        direction_label = octants[int(((float(direction) % 360.0) + 22.5) // 45.0) % 8]
    else:
        direction_label = None

    continuity = parameters.get("continuity")
    continuity_label = (
        continuity.strip().lower().replace("-", "_").replace(" ", "_")
        if isinstance(continuity, str) and continuity.strip()
        else None
    )

    return {
        "normal_mean_width_px": width_label,
        "apparent_dip_px_deg": dip_label,
        "relative_dip_direction_deg": direction_label,
        "continuity": continuity_label,
    }


def fracture_width_profiles_px(binary: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return vertical-column and centerline-normal width profiles in pixels.

    A pixel interval is inclusive, so both measurements use ``end - start + 1``.
    The normal at each occupied column is derived from a smoothed, interpolated
    per-column midpoint centerline.  Its intersection with the mask is sampled
    at sub-pixel resolution; only the contiguous interval containing the
    centerline point is measured, avoiding unrelated components on the same
    normal.
    """
    height_px, width_px = binary.shape
    occupied_columns: list[int] = []
    midpoints: list[float] = []
    vertical_widths: list[float] = []
    for x in range(width_px):
        occupied = np.flatnonzero(binary[:, x])
        if occupied.size:
            occupied_columns.append(x)
            midpoints.append(float(occupied[0] + occupied[-1]) / 2.0)
            vertical_widths.append(float(occupied[-1] - occupied[0] + 1))

    if not occupied_columns:
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64)

    xs = np.asarray(occupied_columns, dtype=np.int32)
    centers = np.asarray(midpoints, dtype=np.float64)
    # Interpolation prevents the derivative from treating gaps in x as adjacent
    # samples. Smoothing stabilizes normals against one-pixel mask stair-steps.
    full_x = np.arange(xs[0], xs[-1] + 1, dtype=np.float64)
    centerline = np.interp(full_x, xs, centers)
    if centerline.size >= 3:
        # OpenCV keeps this shared utility free of an additional scipy import.
        centerline = cv2.GaussianBlur(
            centerline.reshape(1, -1), (0, 0), sigmaX=3.0, borderType=cv2.BORDER_REPLICATE
        ).reshape(-1)
        slopes = np.gradient(centerline)
    else:
        slopes = np.zeros_like(centerline)

    max_distance = float(np.hypot(height_px, width_px))
    sample_step = 0.25
    distances = np.arange(-max_distance, max_distance + sample_step, sample_step)
    zero_index = int(np.argmin(np.abs(distances)))
    normal_widths: list[float] = []
    for x, center_y in zip(xs, centers):
        slope = float(slopes[x - xs[0]])
        scale = math.hypot(slope, 1.0)
        normal_x, normal_y = -slope / scale, 1.0 / scale
        sample_x = np.rint(x + distances * normal_x).astype(np.int32)
        sample_y = np.rint(center_y + distances * normal_y).astype(np.int32)
        inside_image = (
            (sample_x >= 0)
            & (sample_x < width_px)
            & (sample_y >= 0)
            & (sample_y < height_px)
        )
        inside_mask = np.zeros(distances.size, dtype=bool)
        inside_mask[inside_image] = binary[sample_y[inside_image], sample_x[inside_image]] > 0
        if not inside_mask[zero_index]:
            # Rounding can move a half-pixel midpoint off a very thin mask.
            candidates = np.flatnonzero(inside_mask)
            if not candidates.size:
                continue
            center_index = int(candidates[np.argmin(np.abs(candidates - zero_index))])
        else:
            center_index = zero_index
        left = center_index
        right = center_index
        while left > 0 and inside_mask[left - 1]:
            left -= 1
        while right + 1 < inside_mask.size and inside_mask[right + 1]:
            right += 1
        # Measure between the centers of the two endpoint pixels and include
        # both endpoints (+1), exactly like the vertical-column definition.
        run_x = sample_x[left : right + 1]
        run_y = sample_y[left : right + 1]
        endpoint_projection = (
            (run_x.astype(np.float64) - x) * normal_x
            + (run_y.astype(np.float64) - center_y) * normal_y
        )
        normal_widths.append(
            float(endpoint_projection.max() - endpoint_projection.min() + 1.0)
        )

    return (
        np.asarray(vertical_widths, dtype=np.float64),
        np.asarray(normal_widths, dtype=np.float64),
    )


def _fracture_widths_px(binary: np.ndarray) -> tuple[float, float]:
    """Return vertical-column and centerline-normal mean widths in pixels."""
    vertical_widths, normal_widths = fracture_width_profiles_px(binary)
    vertical_mean = float(np.mean(vertical_widths)) if vertical_widths.size else 0.0
    normal_mean = float(np.mean(normal_widths)) if normal_widths.size else 0.0
    return vertical_mean, normal_mean


def analyze_all_fracture_parameters(
    mask: np.ndarray,
    borehole_diameter_mm: float = 215.0,
    depth_interval_m: float = 6.0,
    azimuth_ref: float = 0.0,
) -> dict[str, float | int | None]:
    """Compute the complete canonical parameter set for one fracture mask.

    ``analyze_fracture_local.py`` is the project reference.  Keeping this thin
    adapter in the shared attribute module gives dataset builders one stable
    entry point while preserving the exact reference implementation.
    """
    from analyze_fracture_local import analyze_fracture

    result = analyze_fracture(
        mask,
        borehole_diameter_mm=borehole_diameter_mm,
        depth_interval_m=depth_interval_m,
        azimuth_ref=azimuth_ref,
        show_width_plot=False,
    )
    return {
        key: value.item() if isinstance(value, np.generic) else value
        for key, value in result.items()
    }


def analyze_pixel_fracture_parameters(mask: np.ndarray) -> dict[str, float | int | None]:
    """Compute the reference sinusoid parameters using pixel coordinates only.

    The fit follows ``analyze_fracture_local.py`` (per-column crack midpoint,
    one period across the image).  ``apparent_dip_px_deg`` is the maximum fitted
    sine slope angle: atan(2*pi*abs(A_px)/image_width_px).  It is a shape
    descriptor, not a calibrated geological dip.
    """
    from analyze_fracture_local import fit_sine_to_mask

    binary = (np.asarray(mask) > 0).astype(np.uint8)
    if binary.ndim != 2:
        raise ValueError(f"Expected a 2-D mask, got shape {binary.shape}")
    height_px, width_px = binary.shape
    if height_px == 0 or width_px == 0:
        raise ValueError("Mask dimensions must be non-zero")

    area_px = int(np.count_nonzero(binary))
    area_ratio = round(area_px / float(height_px * width_px), 6)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fracture_count = len(contours)
    contour_length_px = (
        float(cv2.arcLength(max(contours, key=cv2.contourArea), True)) if contours else 0.0
    )

    vertical_mean_width_px, normal_mean_width_px = _fracture_widths_px(binary)

    A, B, C, D = fit_sine_to_mask(binary, width_px)
    if A is None:
        fit_values: dict[str, float | None] = {
            "A_px": None,
            "B_rad_per_px": None,
            "C_rad": None,
            "D_px": None,
            "apparent_dip_px_deg": None,
            "relative_dip_direction_deg": None,
            "relative_strike_deg": None,
            "fitted_curve_length_px": None,
        }
    else:
        x_min = ((-math.pi / 2.0 - C) / B) % width_px
        # Preserve the reference code's 180-degree trough adjustment, but make
        # the relative (image-coordinate) nature explicit in the field name.
        dip_direction = ((x_min / width_px) * 360.0 + 180.0) % 360.0
        x_vals = np.linspace(0, width_px - 1, max(200, width_px))
        y_vals = A * np.sin(B * x_vals + C) + D
        fitted_length = float(np.sum(np.hypot(np.diff(x_vals), np.diff(y_vals))))
        fit_values = {
            "A_px": round(float(A), 2),
            "B_rad_per_px": round(float(B), 6),
            "C_rad": round(float(C), 6),
            "D_px": round(float(D), 2),
            "apparent_dip_px_deg": round(
                math.degrees(math.atan(2.0 * math.pi * abs(float(A)) / width_px)), 2
            ),
            "relative_dip_direction_deg": round(dip_direction, 2),
            "relative_strike_deg": round((dip_direction + 90.0) % 360.0, 2),
            "fitted_curve_length_px": round(fitted_length, 2),
        }

    return {
        "image_height_px": height_px,
        "image_width_px": width_px,
        "area_px": area_px,
        "area_ratio": area_ratio,
        "contour_length_px": round(contour_length_px, 2),
        "vertical_mean_width_px": round(vertical_mean_width_px, 3),
        "normal_mean_width_px": round(normal_mean_width_px, 3),
        "fracture_count": fracture_count,
        **fit_values,
    }


def polygon_mask(poly: list[list[float]], h: int, w: int) -> np.ndarray:
    """Rasterize a polygon into a binary uint8 mask."""
    m = np.zeros((h, w), dtype=np.uint8)
    if not poly:
        return m
    pts = np.array(poly, dtype=np.float32)
    pts[:, 0] = np.clip(pts[:, 0], 0, max(w - 1, 0))
    pts[:, 1] = np.clip(pts[:, 1], 0, max(h - 1, 0))
    cv2.fillPoly(m, [pts.astype(np.int32).reshape(-1, 1, 2)], 1)
    return m


def centerline_from_mask(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract a 1D centerline y(x) by median y in each occupied x column."""
    ys, xs = np.where(mask > 0)
    if xs.size < 8:
        return np.array([]), np.array([])
    uniq_x = np.unique(xs)
    x_list: list[float] = []
    y_list: list[float] = []
    for x in uniq_x:
        y_col = ys[xs == x]
        if y_col.size == 0:
            continue
        x_list.append(float(x))
        y_list.append(float(np.median(y_col)))
    if len(x_list) < 8:
        return np.array([]), np.array([])
    return np.array(x_list, dtype=np.float64), np.array(y_list, dtype=np.float64)


def fit_angle_deg_from_mask(mask: np.ndarray) -> float | None:
    """Fit sinusoid centerline and compute tangent angle at center x.

    Model on normalized x: y = A*sin(w x) + B*cos(w x) + C.
    w is selected by grid search, and A/B/C are solved by least squares.
    """
    x_raw, y = centerline_from_mask(mask)
    if x_raw.size == 0:
        return None

    x_min, x_max = float(x_raw.min()), float(x_raw.max())
    span = x_max - x_min
    if span < 5.0:
        return None
    x = (x_raw - x_min) / span

    best_sse = float("inf")
    best_w = None
    best_coef = None
    ws = np.linspace(2 * np.pi * 0.5, 2 * np.pi * 4.0, 64, dtype=np.float64)
    for w in ws:
        design = np.stack([np.sin(w * x), np.cos(w * x), np.ones_like(x)], axis=1)
        try:
            coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        except np.linalg.LinAlgError:
            continue
        pred = design @ coef
        sse = float(np.mean((pred - y) ** 2))
        if sse < best_sse:
            best_sse = sse
            best_w = float(w)
            best_coef = coef
    if best_coef is None or best_w is None:
        return None

    a, b, _c = [float(v) for v in best_coef]
    ys_m, xs_m = np.where(mask > 0)
    if xs_m.size == 0:
        return None
    x_center = float(np.mean(xs_m))
    x_center_n = float(np.clip((x_center - x_min) / span, 0.0, 1.0))

    r = float(np.hypot(a, b))
    if r < 1e-8:
        return None
    phi = float(np.arctan2(b, a))
    k_min = int(np.floor(phi / np.pi)) - 2
    k_max = int(np.ceil((best_w + phi) / np.pi)) + 2
    candidates = []
    for k in range(k_min, k_max + 1):
        xk = (k * np.pi - phi) / best_w
        if 0.0 <= xk <= 1.0:
            candidates.append(float(xk))
    x0 = min(candidates, key=lambda t: abs(t - x_center_n)) if candidates else x_center_n

    dy_dx_norm = best_w * (a * np.cos(best_w * x0) - b * np.sin(best_w * x0))
    dy_dx = dy_dx_norm / span
    angle = float(np.degrees(np.arctan2(dy_dx, 1.0)))
    if angle < 0:
        angle += 180.0
    return round(angle, 3)


def estimate_resistivity_type(gray: np.ndarray, inst_mask: np.ndarray) -> str:
    """Estimate conductive/resistive response from inner-vs-ring gray contrast."""
    inner = gray[inst_mask > 0]
    if inner.size == 0:
        return "unknown"
    kernel = np.ones((5, 5), dtype=np.uint8)
    dil = cv2.dilate(inst_mask.astype(np.uint8), kernel, iterations=1)
    ring = dil.copy()
    ring[inst_mask > 0] = 0
    ring_vals = gray[ring > 0]
    if ring_vals.size == 0:
        return "unknown"
    delta = float(inner.mean() - ring_vals.mean())
    if delta >= 8.0:
        return "high_resistive"
    if delta <= -8.0:
        return "high_conductive"
    return "unknown"


def estimate_elongation_class(inst_mask: np.ndarray) -> str:
    """Legacy bbox-shape class; retained for migration and diagnostics."""
    ys, xs = np.where(inst_mask > 0)
    if xs.size < 5:
        return "discontinuous"
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw, bh = max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)
    aspect = max(bw / bh, bh / bw)
    area = float(xs.size)
    fill_ratio = area / float(bw * bh)
    if aspect >= 3.0 and fill_ratio <= 0.45:
        return "continuous"
    if aspect >= 2.0:
        return "semi_continuous"
    return "discontinuous"


def _morphological_skeleton(binary: np.ndarray) -> np.ndarray:
    """Return a one-pixel morphological skeleton without extra dependencies."""
    work = (binary > 0).astype(np.uint8) * 255
    skeleton = np.zeros_like(work)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while cv2.countNonZero(work):
        opened = cv2.morphologyEx(work, cv2.MORPH_OPEN, kernel)
        skeleton = cv2.bitwise_or(skeleton, cv2.subtract(work, opened))
        work = cv2.erode(work, kernel)
    return skeleton > 0


def _longest_skeleton_path(skeleton: np.ndarray) -> np.ndarray:
    """Approximate the longest geodesic path in the largest skeleton component."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        skeleton.astype(np.uint8), connectivity=8
    )
    if count <= 1:
        return np.empty((0, 2), dtype=np.float64)
    component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    points = [tuple(p) for p in np.argwhere(labels == component)]
    if len(points) < 2:
        return np.asarray(points, dtype=np.float64)
    point_set = set(points)
    offsets = [
        (-1, -1, math.sqrt(2.0)), (-1, 0, 1.0), (-1, 1, math.sqrt(2.0)),
        (0, -1, 1.0), (0, 1, 1.0),
        (1, -1, math.sqrt(2.0)), (1, 0, 1.0), (1, 1, math.sqrt(2.0)),
    ]

    def farthest(start: tuple[int, int], keep_parent: bool = False):
        distances = {start: 0.0}
        parents: dict[tuple[int, int], tuple[int, int]] = {}
        queue = [(0.0, start)]
        while queue:
            distance, point = heapq.heappop(queue)
            if distance != distances.get(point):
                continue
            for dy, dx, weight in offsets:
                neighbor = (point[0] + dy, point[1] + dx)
                if neighbor not in point_set:
                    continue
                candidate = distance + weight
                if candidate < distances.get(neighbor, float("inf")):
                    distances[neighbor] = candidate
                    parents[neighbor] = point
                    heapq.heappush(queue, (candidate, neighbor))
        endpoint = max(distances, key=distances.get)
        return endpoint, parents if keep_parent else {}

    endpoint, _ = farthest(points[0])
    other, parents = farthest(endpoint, keep_parent=True)
    path = [other]
    while path[-1] != endpoint:
        parent = parents.get(path[-1])
        if parent is None:
            return np.empty((0, 2), dtype=np.float64)
        path.append(parent)
    path.reverse()
    return np.asarray(path, dtype=np.float64)


def _resample_path(path_yx: np.ndarray, spacing_px: float = 2.0) -> np.ndarray:
    if len(path_yx) < 2:
        return path_yx.astype(np.float64)
    lengths = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path_yx, axis=0), axis=1))]
    if lengths[-1] <= 0:
        return path_yx[:1].astype(np.float64)
    samples = np.arange(0.0, lengths[-1] + spacing_px * 0.5, spacing_px)
    return np.column_stack(
        [np.interp(samples, lengths, path_yx[:, axis]) for axis in range(2)]
    )


def _fill_short_false_runs(values: np.ndarray, max_length: int) -> np.ndarray:
    result = values.copy()
    index = 0
    while index < len(result):
        if result[index]:
            index += 1
            continue
        end = index
        while end < len(result) and not result[end]:
            end += 1
        if index > 0 and end < len(result) and end - index <= max_length:
            result[index:end] = True
        index = end
    return result


def _longest_false_run(values: np.ndarray) -> int:
    longest = current = 0
    for value in values:
        current = 0 if value else current + 1
        longest = max(longest, current)
    return longest


def _classify_internal_gray(
    values: np.ndarray,
) -> tuple[np.ndarray, float | None, dict[str, float | bool]]:
    """Conditionally split polygon gray values into dark response and weakness."""
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    effective = np.zeros(values.shape, dtype=bool)
    measured = values[finite]
    diagnostics: dict[str, float | bool] = {
        "otsu_separability": 0.0,
        "strong_pixel_ratio_raw": 1.0,
        "weak_pixel_ratio_raw": 0.0,
        "strong_weak_median_gap": 0.0,
        "weak_class_accepted": False,
    }
    if not measured.size:
        return effective, None, diagnostics
    ordered = np.sort(measured)
    if len(ordered) < 6 or float(np.percentile(ordered, 95) - np.percentile(ordered, 5)) < 3.0:
        effective[finite] = True
        return effective, float(ordered[-1]), diagnostics
    clipped = np.clip(np.rint(measured), 0, 255).astype(np.uint8).reshape(-1, 1)
    threshold, _ = cv2.threshold(clipped, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    threshold = float(threshold)
    strong = measured <= threshold
    weak = ~strong
    strong_ratio = float(strong.mean())
    weak_ratio = float(weak.mean())
    median_gap = (
        float(np.median(measured[weak]) - np.median(measured[strong]))
        if np.any(strong) and np.any(weak) else 0.0
    )
    total_variance = float(np.var(measured))
    if total_variance > 1e-12 and np.any(strong) and np.any(weak):
        mean_total = float(np.mean(measured))
        between_variance = (
            strong_ratio * (float(np.mean(measured[strong])) - mean_total) ** 2
            + weak_ratio * (float(np.mean(measured[weak])) - mean_total) ** 2
        )
        separability = float(np.clip(between_variance / total_variance, 0.0, 1.0))
    else:
        separability = 0.0
    accepted = (
        separability >= 0.55
        and weak_ratio >= 0.03
        and strong_ratio >= 0.10
        and median_gap >= 8.0
    )
    diagnostics.update({
        "otsu_separability": separability,
        "strong_pixel_ratio_raw": strong_ratio,
        "weak_pixel_ratio_raw": weak_ratio,
        "strong_weak_median_gap": median_gap,
        "weak_class_accepted": accepted,
    })
    effective[finite] = strong if accepted else True
    return effective, threshold, diagnostics


def classify_full_skeleton_response(
    gray: np.ndarray,
    inst_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project polygon weak-response pixels to its medial skeleton."""
    details = _analyze_polygon_response(gray, inst_mask)
    return (
        details["skeleton"],
        details["strong_skeleton"],
        details["weak_pixel_mask"].astype(np.float32),
    )


def _skeleton_graph_length(skeleton: np.ndarray) -> float:
    """Return 8-neighbor Euclidean edge length of a skeleton."""
    total = 0.0
    for y, x in np.argwhere(skeleton):
        for dy, dx, length in ((0, 1, 1.0), (1, -1, math.sqrt(2.0)),
                               (1, 0, 1.0), (1, 1, math.sqrt(2.0))):
            ny, nx = y + dy, x + dx
            if 0 <= ny < skeleton.shape[0] and 0 <= nx < skeleton.shape[1] and skeleton[ny, nx]:
                total += length
    return total


def _skeleton_length_ratio(skeleton: np.ndarray, weak: np.ndarray) -> float:
    """Return weak length / total length using 8-neighbor Euclidean edges."""
    total = weak_length = 0.0
    for y, x in np.argwhere(skeleton):
        for dy, dx, length in ((0, 1, 1.0), (1, -1, math.sqrt(2.0)),
                               (1, 0, 1.0), (1, 1, math.sqrt(2.0))):
            ny, nx = y + dy, x + dx
            if 0 <= ny < skeleton.shape[0] and 0 <= nx < skeleton.shape[1] and skeleton[ny, nx]:
                total += length
                weak_length += length * (float(weak[y, x]) + float(weak[ny, nx])) / 2.0
    if total <= 0:
        count = int(np.count_nonzero(skeleton))
        return float(np.count_nonzero(weak) / count) if count else 1.0
    return float(weak_length / total)


def _analyze_polygon_response(gray: np.ndarray, inst_mask: np.ndarray) -> dict[str, object]:
    """Classify all polygon pixels, then project their states to the skeleton."""
    from scipy.ndimage import distance_transform_edt

    image = np.asarray(gray, dtype=np.float32)
    binary = np.asarray(inst_mask) > 0
    if image.shape != binary.shape or image.ndim != 2:
        raise ValueError("gray and inst_mask must be equally sized 2-D arrays")
    polygon_values = image[binary].astype(np.float64)
    pixel_strong, threshold, diagnostics = _classify_internal_gray(polygon_values)
    weak_pixel_mask = np.zeros_like(binary)
    weak_pixel_mask[binary] = ~pixel_strong
    polygon_area = int(np.count_nonzero(binary))
    # Remove isolated weak candidates that are too small to represent a
    # meaningful response loss along the fracture.
    min_weak_area = max(3, int(round(0.002 * polygon_area)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        weak_pixel_mask.astype(np.uint8), connectivity=8
    )
    filtered_weak = np.zeros_like(weak_pixel_mask)
    for component in range(1, count):
        if int(stats[component, cv2.CC_STAT_AREA]) >= min_weak_area:
            filtered_weak[labels == component] = True
    weak_pixel_mask = filtered_weak
    weak_area_ratio = (
        float(np.count_nonzero(weak_pixel_mask) / polygon_area) if polygon_area else 1.0
    )

    skeleton = _morphological_skeleton(binary)
    weak_skeleton = np.zeros_like(skeleton)
    if np.any(skeleton):
        _distance, nearest = distance_transform_edt(~skeleton, return_indices=True)
        nearest_flat = np.ravel_multi_index(
            (nearest[0][binary], nearest[1][binary]), binary.shape
        )
        total_counts = np.zeros(binary.size, dtype=np.int64)
        weak_counts = np.zeros(binary.size, dtype=np.int64)
        np.add.at(total_counts, nearest_flat, 1)
        np.add.at(weak_counts, nearest_flat, weak_pixel_mask[binary].astype(np.int64))
        skeleton_flat = np.flatnonzero(skeleton)
        local_weak_ratio = weak_counts[skeleton_flat] / np.maximum(
            total_counts[skeleton_flat], 1
        )
        # A skeleton location represents the cross-sectional area assigned to
        # it; it is weak when at least half of that area is weak response.
        weak_skeleton.flat[skeleton_flat] = local_weak_ratio >= 0.5
    # Ignore isolated short weak segments: they are more likely local texture
    # fluctuations than a meaningful loss of fracture response.
    total_skeleton_length = _skeleton_graph_length(skeleton)
    min_weak_skeleton_length = max(3.0, 0.03 * total_skeleton_length)
    count, labels, _stats, _ = cv2.connectedComponentsWithStats(
        weak_skeleton.astype(np.uint8), connectivity=8
    )
    filtered_weak_skeleton = np.zeros_like(weak_skeleton)
    for component in range(1, count):
        component_mask = labels == component
        component_length = _skeleton_graph_length(component_mask)
        if component_length >= min_weak_skeleton_length:
            filtered_weak_skeleton[component_mask] = True
    weak_skeleton = filtered_weak_skeleton
    strong_skeleton = skeleton & ~weak_skeleton
    weak_length_ratio = _skeleton_length_ratio(skeleton, weak_skeleton)
    strong_area_ratio = 1.0 - weak_area_ratio
    strong_length_ratio = 1.0 - weak_length_ratio
    return {
        "strong_response_area_ratio": strong_area_ratio,
        "strong_response_skeleton_length_ratio": strong_length_ratio,
        "weak_response_gray_threshold": threshold,
        "mean_fracture_gray": float(np.mean(polygon_values)) if polygon_values.size else None,
        "otsu_separability": diagnostics["otsu_separability"],
        "strong_weak_median_gap": diagnostics["strong_weak_median_gap"],
        "weak_class_accepted": diagnostics["weak_class_accepted"],
        "min_weak_component_area_px": min_weak_area,
        "min_weak_skeleton_length_px": min_weak_skeleton_length,
        "weak_pixel_mask": weak_pixel_mask,
        "skeleton": skeleton,
        "weak_skeleton": weak_skeleton,
        "strong_skeleton": strong_skeleton,
    }


def analyze_visual_continuity(
    gray: np.ndarray,
    inst_mask: np.ndarray,
    *,
    sample_spacing_px: float = 2.0,
    return_trace: bool = False,
) -> dict[str, object]:
    """Measure continuity by polygon weak area and projected weak skeleton length."""
    binary = (np.asarray(inst_mask) > 0).astype(np.uint8)
    details = _analyze_polygon_response(gray, binary)
    skeleton = details["skeleton"]
    path = _resample_path(
        _longest_skeleton_path(skeleton),
        spacing_px=sample_spacing_px,
    )
    supported = np.zeros(len(path), dtype=bool)
    if len(path):
        points = np.rint(path).astype(np.int32)
        points[:, 0] = np.clip(points[:, 0], 0, binary.shape[0] - 1)
        points[:, 1] = np.clip(points[:, 1], 0, binary.shape[1] - 1)
        supported = details["strong_skeleton"][points[:, 0], points[:, 1]]

    strong_length_ratio = float(details["strong_response_skeleton_length_ratio"])
    score = float(np.clip(strong_length_ratio, 0.0, 1.0))
    if score >= 0.85:
        label = "continuous"
    else:
        label = "discontinuous"
    result: dict[str, object] = {
        "continuity": label,
        "continuity_score": round(score, 4),
        "strong_response_area_ratio": round(float(details["strong_response_area_ratio"]), 4),
        "strong_response_skeleton_length_ratio": round(strong_length_ratio, 4),
        "trace_support_ratio": round(score, 4),
        "mean_fracture_gray": (
            round(float(details["mean_fracture_gray"]), 3)
            if details["mean_fracture_gray"] is not None else None
        ),
        "weak_response_gray_threshold": (
            round(float(details["weak_response_gray_threshold"]), 3)
            if details["weak_response_gray_threshold"] is not None else None
        ),
        "otsu_separability": round(float(details["otsu_separability"]), 4),
        "strong_weak_median_gap": round(float(details["strong_weak_median_gap"]), 3),
        "weak_class_accepted": bool(details["weak_class_accepted"]),
        "min_weak_component_area_px": int(details["min_weak_component_area_px"]),
        "min_weak_skeleton_length_px": round(
            float(details["min_weak_skeleton_length_px"]), 3
        ),
        "trace_sample_count": int(len(path)),
        "continuity_method": "conditional_otsu_filtered_strong_response_v6",
    }
    if return_trace:
        result["trace_path_yx"] = path.copy()
        result["trace_supported"] = supported.astype(bool, copy=True)
    return result


def estimate_aperture_px(inst_mask: np.ndarray) -> float | None:
    """Estimate fracture aperture by area / centerline_length in pixels."""
    x, y = centerline_from_mask(inst_mask)
    if x.size < 2:
        return None
    seg = np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2)
    centerline_len = float(np.sum(seg))
    if centerline_len <= 1e-6:
        return None
    area = float(np.count_nonzero(inst_mask))
    return round(area / centerline_len, 4)


def estimate_fracture_attrs(gray: np.ndarray, inst_mask: np.ndarray) -> dict[str, float | str | int | None]:
    """Compute the standard fracture attribute set used by labels and evaluation."""
    continuity = analyze_visual_continuity(gray, inst_mask)
    return {
        "resistivity_type": estimate_resistivity_type(gray, inst_mask),
        "fit_angle_deg": fit_angle_deg_from_mask(inst_mask),
        "elongation_class_legacy": estimate_elongation_class(inst_mask),
        "fracture_aperture_px": estimate_aperture_px(inst_mask),
        **continuity,
    }
