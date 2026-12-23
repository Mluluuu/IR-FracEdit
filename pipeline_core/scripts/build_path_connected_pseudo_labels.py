#!/usr/bin/env python3
"""Build continuous fracture masks from soft line evidence and anchor fragments."""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import splprep, splev
from scipy.spatial.distance import cdist

from build_pseudo_labels_from_generated import (
    build_bbox_union,
    build_roi_search_mask,
    choose_threshold,
    dark_ridge_response,
    find_generated_image,
    iter_pair_ids,
    load_bgr,
    postprocess_mask,
    read_json,
    resolve_path,
    rgb_denoised_diff,
    skeletonize,
    write_json,
)
from build_soft_fracture_probability import (
    color_difference_response,
    fuse_soft_evidence,
    robust_probability,
)
APERTURE_PATTERN = re.compile(r"\b(narrow|medium|wide)\s+(?:aperture|width)\b", re.IGNORECASE)


def resolve_reference_width(meta: dict) -> tuple[float | None, str | None, str | None]:
    """Resolve reference width, falling back to the prompt's aperture class.

    The prompt only specifies a category, so do not manufacture a pixel value
    from it.  Callers can use ``narrow`` as the semantic equivalent of the
    ``normal_mean_width_px < 4`` thin-fracture bin.
    """
    analysis = (meta.get("attrs") or {}).get("fracture_analysis") or {}
    if not analysis:
        instance = ((meta.get("roi") or {}).get("instances") or [{}])[0]
        analysis = instance.get("fracture_analysis") or {}

    width = analysis.get("normal_mean_width_px")
    try:
        width = float(width)
    except (TypeError, ValueError):
        width = None
    if width is not None and math.isfinite(width):
        return width, None, "fracture_analysis.normal_mean_width_px"

    semantic = analysis.get("semantic_labels") or {}
    width_class = str(semantic.get("normal_mean_width_px") or "").strip().lower()
    if width_class in {"narrow", "medium", "wide"}:
        return None, width_class, "fracture_analysis.semantic_labels.normal_mean_width_px"

    prompt = str(meta.get("edit_prompt") or meta.get("prompt") or "")
    match = APERTURE_PATTERN.search(prompt)
    if match:
        return None, match.group(1).lower(), "prompt"
    return None, None, None


def gabor_response(image_bgr: np.ndarray, region: np.ndarray, orientations: int) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    response = np.zeros_like(gray)
    for theta in np.linspace(0.0, np.pi, orientations, endpoint=False):
        for sigma, wavelength in ((1.5, 4.0), (2.5, 7.0), (3.5, 10.0)):
            kernel = cv2.getGaborKernel((15, 15), sigma, theta, wavelength, 0.5, 0, cv2.CV_32F)
            kernel -= kernel.mean()
            filtered = cv2.filter2D(gray, cv2.CV_32F, kernel)
            response = np.maximum(response, np.abs(filtered))
    response[region == 0] = 0.0
    return np.round(robust_probability(response, region) * 255.0).astype(np.uint8)


def fuse_probability(
    color: np.ndarray,
    sato: np.ndarray,
    gabor: np.ndarray,
    region: np.ndarray,
    weights: tuple[float, float, float],
) -> np.ndarray:
    cp = robust_probability(color, region)
    sp = robust_probability(sato, region)
    gp = robust_probability(gabor, region)
    wc, ws, wg = weights
    total = max(wc + ws + wg + 0.15, 1e-6)
    agreement = np.sqrt(np.maximum(cp * np.maximum(sp, gp), 0.0))
    probability = (wc * cp + ws * sp + wg * gp + 0.15 * agreement) / total
    probability = cv2.GaussianBlur(probability.astype(np.float32), (0, 0), 0.8)
    probability[region == 0] = 0.0
    return np.clip(probability, 0.0, 1.0)


def build_rgb_denoised_anchor(
    source: np.ndarray,
    generated: np.ndarray,
    bbox_mask: np.ndarray,
    search_mask: np.ndarray,
) -> np.ndarray:
    """Reproduce the rgb_denoised_final mask in memory.

    These constants are the frozen settings used to create the anchors for the
    path_sine_filtered experiment. Keeping the operation here makes the final
    pseudo-label method self-contained without changing its output.
    """
    difference = rgb_denoised_diff(
        source, generated, bbox_mask, mad_scale=0.0
    )
    threshold = choose_threshold(
        difference,
        search_mask,
        min_threshold=8,
        percentile=85.0,
        mode="percentile",
    )
    return postprocess_mask(
        diff=difference,
        bbox_mask=search_mask,
        threshold=threshold,
        min_area=24,
        min_area_ratio=0.002,
        close_kernel=9,
        open_kernel=0,
        max_components=2,
        smooth_edges=True,
        weak_threshold_ratio=0.65,
        weak_recovery_kernel=7,
        thin_mask_radius=2,
        max_mask_radius=6,
    )


def grow_anchor_support(
    anchor: np.ndarray,
    probability: np.ndarray,
    region: np.ndarray,
    support_probability: float,
    corridor_radius: int,
) -> np.ndarray:
    """Extend anchor ends through connected lower-confidence ridge evidence."""
    if not anchor.any() or support_probability <= 0:
        return anchor
    radius = max(1, int(corridor_radius))
    skeleton = skeletonize(anchor)
    neighbor_count = cv2.filter2D(
        (skeleton > 0).astype(np.uint8),
        cv2.CV_16S,
        np.ones((3, 3), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
    )
    endpoint_mask = (skeleton > 0) & (neighbor_count == 2)
    count, component_labels = cv2.connectedComponents((anchor > 0).astype(np.uint8), 8)
    endpoint_seed = np.zeros_like(anchor)
    for component_id in range(1, count):
        points = np.column_stack(np.where(endpoint_mask & (component_labels == component_id)))
        if len(points) < 2:
            points = np.column_stack(np.where(skeleton & (component_labels == component_id)))
        if len(points) == 0:
            continue
        if len(points) > 2:
            sampled = points[:: max(1, len(points) // 200)]
            distances = cdist(sampled, sampled)
            first, second = np.unravel_index(np.argmax(distances), distances.shape)
            points = sampled[[first, second]]
        endpoint_seed[points[:, 0], points[:, 1]] = 255
    corridor = cv2.dilate(
        endpoint_seed,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1)),
    ) > 0
    support = (probability >= support_probability) & corridor & (region > 0)
    # Include the original anchor locally so connected-component selection can
    # identify which low-confidence support touches a true endpoint seed.
    support |= (anchor > 0) & corridor
    count, labels = cv2.connectedComponents(support.astype(np.uint8), 8)
    touching = np.unique(labels[endpoint_seed > 0])
    touching = touching[touching > 0]
    grown = np.isin(labels, touching) if count > 1 and touching.size else np.zeros_like(support)
    return ((grown | (anchor > 0)) & (region > 0)).astype(np.uint8) * 255


def closest_points(a: np.ndarray, b: np.ndarray) -> tuple[tuple[int, int], tuple[int, int]]:
    # Subsample large contours; exact pixel-level precision is unnecessary for
    # endpoints because the probability-guided path refines the connection.
    aa = a[:: max(1, len(a) // 300)]
    bb = b[:: max(1, len(b) // 300)]
    index = np.unravel_index(np.argmin(cdist(aa, bb)), (len(aa), len(bb)))
    return tuple(aa[index[0]].tolist()), tuple(bb[index[1]].tolist())


def least_cost_path(
    probability: np.ndarray,
    region: np.ndarray,
    start_yx: tuple[int, int],
    goal_yx: tuple[int, int],
    max_expansions: int = 200000,
) -> list[tuple[int, int]]:
    h, w = probability.shape
    cost_map = 0.04 + np.power(1.0 - probability, 2.0) * 4.0
    distance = np.full((h, w), np.inf, np.float64)
    previous: dict[tuple[int, int], tuple[int, int]] = {}
    distance[start_yx] = 0.0
    queue = [(0.0, start_yx)]
    neighbors = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    expansions = 0
    while queue and expansions < max_expansions:
        dist, current = heapq.heappop(queue)
        if dist > float(distance[current]) + 1e-6:
            continue
        if current == goal_yx:
            break
        expansions += 1
        y, x = current
        for dy, dx in neighbors:
            ny, nx = y + dy, x + dx
            if not (0 <= ny < h and 0 <= nx < w) or region[ny, nx] == 0:
                continue
            step = math.sqrt(2.0) if dy and dx else 1.0
            candidate = dist + step * float((cost_map[y, x] + cost_map[ny, nx]) * 0.5)
            if candidate < distance[ny, nx]:
                distance[ny, nx] = candidate
                previous[(ny, nx)] = current
                heapq.heappush(queue, (candidate, (ny, nx)))
    if not np.isfinite(distance[goal_yx]):
        return []
    path = [goal_yx]
    while path[-1] != start_yx:
        path.append(previous[path[-1]])
    path.reverse()
    return path


def least_cost_path_curvature(
    probability: np.ndarray,
    region: np.ndarray,
    start_yx: tuple[int, int],
    goal_yx: tuple[int, int],
    start_tangent: np.ndarray,
    goal_tangent: np.ndarray,
    curvature_weight: float,
    max_expansions: int = 1000000,
) -> list[tuple[int, int]]:
    """Direction-state Dijkstra with quadratic discrete-curvature penalty."""
    directions = np.asarray(
        [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)],
        dtype=np.int8,
    )
    h, w = probability.shape
    cost_map = 0.04 + np.power(1.0 - probability, 2.0) * 4.0
    distance = np.full((h, w, 8), np.inf, np.float64)
    previous: dict[tuple[int, int, int], tuple[int, int, int]] = {}

    def nearest_direction(vector: np.ndarray) -> int:
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-6:
            return 0
        unit = vector / norm
        normalized = directions.astype(np.float32)
        normalized /= np.linalg.norm(normalized, axis=1, keepdims=True)
        return int(np.argmax(normalized @ unit))

    start_direction = nearest_direction(start_tangent)
    distance[start_yx[0], start_yx[1], start_direction] = 0.0
    queue = [(0.0, start_yx[0], start_yx[1], start_direction)]
    goal_states = []
    expansions = 0
    while queue and expansions < max_expansions:
        dist, y, x, direction_index = heapq.heappop(queue)
        if dist > distance[y, x, direction_index] + 1e-9:
            continue
        if (y, x) == goal_yx:
            goal_states.append((dist, direction_index))
            if len(goal_states) >= 8:
                break
        expansions += 1
        for next_direction, (dy, dx) in enumerate(directions.tolist()):
            ny, nx = y + dy, x + dx
            if not (0 <= ny < h and 0 <= nx < w) or region[ny, nx] == 0:
                continue
            turn_steps = abs(next_direction - direction_index)
            turn_steps = min(turn_steps, 8 - turn_steps)
            turn_angle = turn_steps * (math.pi / 4.0)
            step = math.sqrt(2.0) if dy and dx else 1.0
            candidate = dist + step * float((cost_map[y, x] + cost_map[ny, nx]) * 0.5)
            candidate += float(curvature_weight) * turn_angle * turn_angle
            if candidate < distance[ny, nx, next_direction]:
                distance[ny, nx, next_direction] = candidate
                previous[(ny, nx, next_direction)] = (y, x, direction_index)
                heapq.heappush(queue, (candidate, ny, nx, next_direction))
    if not goal_states:
        return []
    desired_goal_direction = nearest_direction(goal_tangent)
    def terminal_cost(item: tuple[float, int]) -> float:
        dist, direction_index = item
        turn_steps = abs(direction_index - desired_goal_direction)
        turn_steps = min(turn_steps, 8 - turn_steps)
        return dist + float(curvature_weight) * (turn_steps * math.pi / 4.0) ** 2
    _dist, goal_direction = min(goal_states, key=terminal_cost)
    state = (goal_yx[0], goal_yx[1], goal_direction)
    states = [state]
    while (state[0], state[1]) != start_yx:
        state = previous[state]
        states.append(state)
    states.reverse()
    return [(y, x) for y, x, _direction in states]


def curvature_aware_path(
    probability: np.ndarray,
    region: np.ndarray,
    start_yx: tuple[int, int],
    goal_yx: tuple[int, int],
    turn_weight: float,
    start_tangent: np.ndarray | None = None,
    trend_y: np.ndarray | None = None,
    trend_weight: float = 0.0,
    trend_scale: float = 12.0,
    max_expansions: int = 500000,
) -> list[tuple[int, int]]:
    if turn_weight <= 0:
        return least_cost_path(probability, region, start_yx, goal_yx, max_expansions)
    h, w = probability.shape
    directions = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))
    cost_map = 0.04 + np.power(1.0 - probability, 2.0) * 4.0
    distance = np.full((h, w, 8), np.inf, np.float64)
    previous: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    queue = []
    if start_tangent is not None and np.linalg.norm(start_tangent) > 1e-6:
        vector = start_tangent / np.linalg.norm(start_tangent)
        initial = int(np.argmax([np.dot(vector, np.asarray(direction)) / math.sqrt(direction[0] ** 2 + direction[1] ** 2) for direction in directions]))
        initial_directions = (initial,)
    else:
        initial_directions = range(8)
    for direction_index in initial_directions:
        distance[start_yx[0], start_yx[1], direction_index] = 0.0
        heapq.heappush(queue, (0.0, start_yx[0], start_yx[1], direction_index))
    goal_state = None
    expansions = 0
    while queue and expansions < max_expansions:
        dist, y, x, incoming = heapq.heappop(queue)
        if dist > distance[y, x, incoming] + 1e-9:
            continue
        if (y, x) == goal_yx:
            goal_state = (y, x, incoming)
            break
        expansions += 1
        for outgoing, (dy, dx) in enumerate(directions):
            ny, nx = y + dy, x + dx
            if not (0 <= ny < h and 0 <= nx < w) or region[ny, nx] == 0:
                continue
            turn_steps = min((outgoing - incoming) % 8, (incoming - outgoing) % 8)
            turn_cost = float(turn_weight) * (turn_steps / 4.0) ** 2
            step = math.sqrt(2.0) if dy and dx else 1.0
            candidate = dist + step * float((cost_map[y, x] + cost_map[ny, nx]) * 0.5) + turn_cost
            if trend_y is not None and 0 <= nx < len(trend_y):
                residual = (ny - float(trend_y[nx])) / max(float(trend_scale), 1e-6)
                candidate += float(trend_weight) * residual * residual
            if candidate < distance[ny, nx, outgoing]:
                distance[ny, nx, outgoing] = candidate
                state = (ny, nx, outgoing)
                previous[state] = (y, x, incoming)
                heapq.heappush(queue, (candidate, ny, nx, outgoing))
    if goal_state is None:
        return []
    states = [goal_state]
    while states[-1][:2] != start_yx:
        states.append(previous[states[-1]])
    states.reverse()
    return [(y, x) for y, x, _direction in states]


def smooth_path(path: list[tuple[int, int]], smoothing: float) -> np.ndarray:
    points = np.asarray(path, dtype=np.float32)
    if len(points) < 4:
        return points
    # Parameterize in x/y but return y/x.
    try:
        tck, _ = splprep([points[:, 1], points[:, 0]], s=smoothing * len(points), k=min(3, len(points) - 1))
        count = max(len(points), int(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()))
        x, y = splev(np.linspace(0.0, 1.0, count), tck)
        return np.column_stack([y, x]).astype(np.float32)
    except ValueError:
        return points


def connect_anchors(
    anchor: np.ndarray,
    probability: np.ndarray,
    region: np.ndarray,
    smoothing: float,
    min_component_ratio: float = 0.0,
    turn_weight: float = 0.0,
    trend_weight: float = 0.0,
    trend_scale: float = 12.0,
    trend_min_components: int = 0,
    trend_trigger_angle_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, int]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats((anchor > 0).astype(np.uint8), 8)
    components = []
    for idx in range(1, count):
        if stats[idx, cv2.CC_STAT_AREA] >= 8:
            components.append(np.column_stack(np.where(labels == idx)))
    components.sort(key=len, reverse=True)
    if components and min_component_ratio > 0:
        relative_minimum = len(components[0]) * float(min_component_ratio)
        components = [component for component in components if len(component) >= relative_minimum]
    components = components[:4]
    if len(components) < int(trend_min_components):
        turn_weight = 0.0
        trend_weight = 0.0
    selected_anchor = np.zeros_like(anchor)
    for component in components:
        selected_anchor[component[:, 0], component[:, 1]] = 255
    trend_y = None
    trend_points = np.column_stack(np.where(selected_anchor > 0))
    if trend_weight > 0 and len(trend_points) >= 6 and np.ptp(trend_points[:, 1]) >= 8:
        coefficients = np.polyfit(trend_points[:, 1], trend_points[:, 0], 2)
        trend_y = np.polyval(coefficients, np.arange(anchor.shape[1], dtype=np.float32))
    connection = np.zeros_like(anchor)
    if len(components) < 2:
        return selected_anchor, connection, 0
    connected = [components.pop(0)]
    paths = 0
    while components:
        best = None
        for ci, candidate in enumerate(components):
            for existing in connected:
                start, goal = closest_points(existing, candidate)
                distance = math.dist(start, goal)
                if best is None or distance < best[0]:
                    best = (distance, ci, start, goal)
        assert best is not None
        _, ci, start, goal = best
        tangent = endpoint_outward_tangent(selected_anchor, start)
        goal_tangent = endpoint_outward_tangent(selected_anchor, goal)
        connection_direction = np.asarray(goal, np.float32) - np.asarray(start, np.float32)
        direction_norm = float(np.linalg.norm(connection_direction))
        junction_angle = 180.0
        if direction_norm > 1e-6 and tangent.any() and goal_tangent.any():
            unit_direction = connection_direction / direction_norm
            start_angle = math.degrees(
                math.acos(float(np.clip(np.dot(tangent, unit_direction), -1.0, 1.0)))
            )
            goal_angle = math.degrees(
                math.acos(float(np.clip(np.dot(-goal_tangent, unit_direction), -1.0, 1.0)))
            )
            junction_angle = max(start_angle, goal_angle)
        path_turn_weight = turn_weight
        path_trend_weight = trend_weight
        if trend_trigger_angle_deg > 0 and junction_angle < trend_trigger_angle_deg:
            path_turn_weight = 0.0
            path_trend_weight = 0.0
        curvature_guided = path_turn_weight > 0 or path_trend_weight > 0
        if curvature_guided:
            path = curvature_aware_path(
                probability,
                region,
                start,
                goal,
                path_turn_weight,
                tangent,
                trend_y,
                path_trend_weight,
                trend_scale,
            )
        else:
            # Preserve the path_sine_filtered experiment exactly: it predates
            # curvature-aware routing and tangent spline control points.
            path = least_cost_path(probability, region, start, goal)
        if path:
            if curvature_guided:
                start_array = np.asarray(start, dtype=np.float32)
                goal_array = np.asarray(goal, dtype=np.float32)
                prefix = [
                    tuple((start_array - tangent * distance).tolist())
                    for distance in (12.0, 8.0, 4.0)
                ] if tangent.any() else []
                suffix = [
                    tuple((goal_array - goal_tangent * distance).tolist())
                    for distance in (4.0, 8.0, 12.0)
                ] if goal_tangent.any() else []
                curve = smooth_path(prefix + path + suffix, smoothing)
            else:
                curve = smooth_path(path, smoothing)
            points = np.round(curve[:, ::-1]).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(connection, [points], False, 255, 1, cv2.LINE_AA)
            paths += 1
        connected.append(components.pop(ci))
    return selected_anchor, connection, paths


def reconstruct_width(anchor: np.ndarray, connection: np.ndarray, region: np.ndarray, max_radius: int) -> np.ndarray:
    centerline = cv2.bitwise_or(skeletonize(anchor), (connection > 0).astype(np.uint8) * 255)
    radii = cv2.distanceTransform((anchor > 0).astype(np.uint8), cv2.DIST_L2, 5)
    positive = radii[centerline > 0]
    fallback = float(np.median(positive[positive > 0])) if np.any(positive > 0) else 2.0
    output = np.zeros_like(anchor)
    ys, xs = np.where(centerline > 0)
    for y, x in zip(ys.tolist(), xs.tolist()):
        radius = radii[y, x] if radii[y, x] > 0 else fallback
        cv2.circle(output, (x, y), int(np.clip(round(radius), 2, max_radius)), 255, -1, cv2.LINE_8)
    output = cv2.morphologyEx(output, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    output = cv2.GaussianBlur(output, (5, 5), 0)
    _, output = cv2.threshold(output, 127, 255, cv2.THRESH_BINARY)
    return cv2.bitwise_and(output, region)


def filter_anchors_to_main_path(
    anchor: np.ndarray,
    connection: np.ndarray,
    proximity_px: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Remove isolated anchor components and branches outside the main path."""
    combined = cv2.bitwise_or(skeletonize(anchor), (connection > 0).astype(np.uint8) * 255)
    count, labels, stats, _ = cv2.connectedComponentsWithStats((combined > 0).astype(np.uint8), 8)
    if count <= 1:
        return anchor, connection, 0
    component_id = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    points = np.argwhere(labels == component_id)
    if len(points) < 2:
        return anchor, connection, 0
    centered = points.astype(np.float64) - points.mean(axis=0)
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    projection = centered @ axes[0]
    start = tuple(points[int(np.argmin(projection))].tolist())
    goal = tuple(points[int(np.argmax(projection))].tolist())
    point_set = {tuple(point.tolist()) for point in points}
    distances = {start: 0.0}
    parents: dict[tuple[int, int], tuple[int, int]] = {}
    queue = [(0.0, start)]
    neighbors = [
        (-1, -1, math.sqrt(2.0)), (-1, 0, 1.0), (-1, 1, math.sqrt(2.0)),
        (0, -1, 1.0), (0, 1, 1.0),
        (1, -1, math.sqrt(2.0)), (1, 0, 1.0), (1, 1, math.sqrt(2.0)),
    ]
    while queue:
        distance, point = heapq.heappop(queue)
        if point == goal:
            break
        if distance != distances.get(point):
            continue
        for dy, dx, weight in neighbors:
            neighbor = (point[0] + dy, point[1] + dx)
            if neighbor not in point_set:
                continue
            candidate = distance + weight
            if candidate < distances.get(neighbor, float("inf")):
                distances[neighbor] = candidate
                parents[neighbor] = point
                heapq.heappush(queue, (candidate, neighbor))
    if goal not in distances:
        return anchor, connection, 0
    path = [goal]
    while path[-1] != start:
        path.append(parents[path[-1]])
    path_yx = np.asarray(path, dtype=np.int32)
    main_path = np.zeros_like(anchor)
    main_path[path_yx[:, 0], path_yx[:, 1]] = 255
    radius = max(0, int(proximity_px))
    corridor = main_path
    if radius:
        corridor = cv2.dilate(
            main_path,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)),
        )
    count, labels = cv2.connectedComponents((anchor > 0).astype(np.uint8), 8)
    keep = np.zeros_like(anchor)
    removed = 0
    for component_id in range(1, count):
        component = labels == component_id
        if np.any(component & (corridor > 0)):
            keep[component] = 255
        else:
            removed += 1
    return keep, main_path, removed


def bbox_from_mask(mask: np.ndarray) -> list[float] | None:
    ys, xs = np.where(mask > 0)
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())] if xs.size else None


def skeleton_length(mask: np.ndarray) -> int:
    return int((skeletonize((mask > 0).astype(np.uint8) * 255) > 0).sum())


def principal_endpoints(mask: np.ndarray) -> list[tuple[int, int]]:
    skeleton = skeletonize((mask > 0).astype(np.uint8) * 255)
    points = np.column_stack(np.where(skeleton > 0))
    if len(points) <= 2:
        return [tuple(point.tolist()) for point in points]
    min_x, max_x = int(points[:, 1].min()), int(points[:, 1].max())
    endpoints = []
    for candidates in (points[points[:, 1] <= min_x + 2], points[points[:, 1] >= max_x - 2]):
        median_y = float(np.median(candidates[:, 0]))
        chosen = candidates[int(np.argmin(np.abs(candidates[:, 0] - median_y)))]
        endpoints.append(tuple(chosen.tolist()))
    return endpoints


def endpoint_outward_tangent(
    mask: np.ndarray, endpoint: tuple[int, int], radius: int = 18
) -> np.ndarray:
    skeleton = skeletonize((mask > 0).astype(np.uint8) * 255)
    ys, xs = np.where(skeleton > 0)
    points = np.column_stack([ys, xs]).astype(np.float32)
    center = np.asarray(endpoint, dtype=np.float32)
    local = points[np.linalg.norm(points - center, axis=1) <= radius]
    if len(local) < 2:
        return np.zeros(2, dtype=np.float32)
    inward_center = local.mean(axis=0)
    tangent = center - inward_center
    norm = float(np.linalg.norm(tangent))
    return tangent / norm if norm > 1e-6 else np.zeros(2, dtype=np.float32)


def extend_to_reference_endpoints(
    mask: np.ndarray,
    reference: np.ndarray,
    probability: np.ndarray,
    region: np.ndarray,
    smoothing: float,
    min_mean_probability: float,
    min_distance: float,
    max_turn_deg: float,
) -> tuple[np.ndarray, int]:
    current_endpoints = principal_endpoints(mask)
    target_endpoints = principal_endpoints(reference)
    extension = np.zeros_like(mask)
    accepted = 0
    if len(current_endpoints) < 2 or len(target_endpoints) < 2:
        return extension, accepted
    valid_points = np.column_stack(np.where(region > 0))
    projected_targets = []
    for raw_target in target_endpoints:
        target = raw_target
        if region[target] == 0:
            nearest = int(np.argmin(np.sum((valid_points - np.asarray(target)) ** 2, axis=1)))
            target = tuple(valid_points[nearest].tolist())
        projected_targets.append(target)

    compatible_edges = []
    for target_index, target in enumerate(projected_targets):
        for start_index, point in enumerate(current_endpoints):
            tangent = endpoint_outward_tangent(mask, point)
            direction = np.asarray(target, np.float32) - np.asarray(point, np.float32)
            norm = float(np.linalg.norm(direction))
            if norm <= 1e-6 or not tangent.any():
                angle = 0.0
            else:
                cosine = float(np.clip(np.dot(tangent, direction / norm), -1.0, 1.0))
                angle = math.degrees(math.acos(cosine))
            if angle > max_turn_deg:
                continue
            distance = math.dist(point, target)
            cost = distance * (1.0 + angle / max(max_turn_deg, 1.0))
            compatible_edges.append(
                (cost, target_index, start_index, point, target, tangent, distance)
            )
    if not compatible_edges:
        return extension, accepted
    matched_pairs = []
    used_targets: set[int] = set()
    used_starts: set[int] = set()
    for _cost, target_index, start_index, point, target, tangent, distance in sorted(
        compatible_edges, key=lambda item: item[0]
    ):
        if target_index in used_targets or start_index in used_starts:
            continue
        matched_pairs.append((point, target, tangent, distance))
        used_targets.add(target_index)
        used_starts.add(start_index)

    for start, target, tangent, distance in matched_pairs:
        if distance < min_distance:
            continue
        path = least_cost_path(probability, region, start, target)
        if not path:
            continue
        path_probability = float(np.mean([probability[y, x] for y, x in path]))
        if path_probability < min_mean_probability:
            continue
        # Prepend points inside the existing mask so the fitted spline inherits
        # the outgoing tangent and cannot kink abruptly at the join.
        start_array = np.asarray(start, dtype=np.float32)
        prefix = [tuple((start_array - tangent * distance).tolist()) for distance in (12.0, 8.0, 4.0)]
        curve = smooth_path(prefix + path, smoothing)
        points = np.round(curve[:, ::-1]).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(extension, [points], False, 255, 1, cv2.LINE_AA)
        accepted += 1
    return extension, accepted


def trace_reference_span(
    reference: np.ndarray,
    probability: np.ndarray,
    region: np.ndarray,
    smoothing: float,
    min_mean_probability: float,
) -> tuple[np.ndarray, bool]:
    targets = principal_endpoints(reference)
    if len(targets) < 2:
        return np.zeros_like(reference), False
    valid_points = np.column_stack(np.where(region > 0))
    projected = []
    for target in targets[:2]:
        if region[target] == 0:
            nearest = int(np.argmin(np.sum((valid_points - np.asarray(target)) ** 2, axis=1)))
            target = tuple(valid_points[nearest].tolist())
        projected.append(target)
    path = least_cost_path(probability, region, projected[0], projected[1])
    if not path:
        return np.zeros_like(reference), False
    mean_probability = float(np.mean([probability[y, x] for y, x in path]))
    if mean_probability < min_mean_probability:
        return np.zeros_like(reference), False
    curve = smooth_path(path, smoothing)
    points = np.round(curve[:, ::-1]).astype(np.int32).reshape(-1, 1, 2)
    trace = np.zeros_like(reference)
    cv2.polylines(trace, [points], False, 255, 1, cv2.LINE_AA)
    return trace, True


def fit_sine_trace(
    anchor: np.ndarray,
    region: np.ndarray,
    frequency: float,
    max_residual: float,
) -> tuple[np.ndarray, float] | tuple[None, float]:
    skeleton = skeletonize((anchor > 0).astype(np.uint8) * 255)
    y, x = np.where(skeleton > 0)
    if len(x) < 12 or abs(frequency) < 1e-8:
        return None, float("inf")
    design = np.column_stack(
        [np.sin(frequency * x), np.cos(frequency * x), np.ones_like(x)]
    ).astype(np.float64)
    keep = np.ones(len(x), dtype=bool)
    coefficients = np.zeros(3, dtype=np.float64)
    for _ in range(3):
        coefficients, *_ = np.linalg.lstsq(design[keep], y[keep], rcond=None)
        residual = np.abs(y - design @ coefficients)
        median = float(np.median(residual[keep]))
        mad = float(np.median(np.abs(residual[keep] - median)))
        keep = residual <= max(3.0, median + 2.5 * mad)
        if int(keep.sum()) < 12:
            return None, float("inf")
    mean_residual = float(np.mean(np.abs(y[keep] - (design @ coefficients)[keep])))
    if mean_residual > max_residual:
        return None, mean_residual
    xs = np.arange(int(x[keep].min()), int(x[keep].max()) + 1)
    ys = (
        coefficients[0] * np.sin(frequency * xs)
        + coefficients[1] * np.cos(frequency * xs)
        + coefficients[2]
    )
    valid = (ys >= 0) & (ys < anchor.shape[0])
    points = np.column_stack([xs[valid], np.round(ys[valid]).astype(np.int32)])
    trace = np.zeros_like(anchor)
    if len(points) >= 2:
        cv2.polylines(trace, [points.astype(np.int32).reshape(-1, 1, 2)], False, 255, 1, cv2.LINE_AA)
    trace = cv2.bitwise_and(trace, region)
    return trace, mean_residual


def reconstruct_trace_width(
    trace: np.ndarray, width_source: np.ndarray, region: np.ndarray, max_radius: int
) -> np.ndarray:
    distance = cv2.distanceTransform((width_source > 0).astype(np.uint8), cv2.DIST_L2, 5)
    source_skeleton = skeletonize((width_source > 0).astype(np.uint8) * 255)
    values = distance[source_skeleton > 0]
    radius = float(np.median(values[values > 0])) if np.any(values > 0) else 2.0
    radius = int(np.clip(round(radius), 2, max_radius))
    output = cv2.dilate(
        (trace > 0).astype(np.uint8) * 255,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1)),
    )
    output = cv2.GaussianBlur(output, (5, 5), 0)
    _, output = cv2.threshold(output, 127, 255, cv2.THRESH_BINARY)
    return cv2.bitwise_and(output, region)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--generated_dir", type=Path, required=True)
    parser.add_argument(
        "--anchor_root",
        type=Path,
        default=None,
        help="Optional legacy precomputed anchor directory; by default RGB-denoised anchors are generated in memory.",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--split_file", default=None)
    parser.add_argument("--pair_id", default=None, help="Optionally process one pair only.")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--anchor_probability", type=float, default=0.42)
    parser.add_argument("--support_probability", type=float, default=0.0)
    parser.add_argument("--support_corridor_radius", type=int, default=24)
    parser.add_argument("--adaptive_length", action="store_true")
    parser.add_argument("--adaptive_support_levels", default="0.34,0.30,0.26")
    parser.add_argument("--adaptive_min_length_ratio", type=float, default=0.75)
    parser.add_argument("--adaptive_max_area_expansion", type=float, default=1.8)
    parser.add_argument("--adaptive_endpoint_extension", action="store_true")
    parser.add_argument("--endpoint_min_mean_probability", type=float, default=0.12)
    parser.add_argument("--endpoint_min_distance", type=float, default=16.0)
    parser.add_argument("--endpoint_max_turn_deg", type=float, default=65.0)
    parser.add_argument("--thin_trace", action="store_true")
    parser.add_argument("--thin_width_threshold", type=float, default=4.0)
    parser.add_argument("--thin_min_length_ratio", type=float, default=0.75)
    parser.add_argument("--sine_refine", action="store_true")
    parser.add_argument("--sine_min_reference_amplitude", type=float, default=20.0)
    parser.add_argument("--sine_max_fit_residual", type=float, default=12.0)
    parser.add_argument("--color_weight", type=float, default=0.45)
    parser.add_argument("--sato_weight", type=float, default=0.35)
    parser.add_argument("--gabor_weight", type=float, default=0.20)
    parser.add_argument(
        "--response_mode",
        choices=("fused", "direct_difference"),
        default="fused",
        help="Use the normal color/Sato/Gabor fusion or the direct Lab color-difference response as R_f.",
    )
    parser.add_argument(
        "--full_image_probability",
        action="store_true",
        help="Compute and normalize the fused probability over the full image; "
             "anchor/path/mask construction remains constrained by the ROI.",
    )
    parser.add_argument(
        "--full_image_processing",
        action="store_true",
        help="Run probability, anchor, path, extension, and mask reconstruction "
             "over the full image without ROI clipping.",
    )
    parser.add_argument(
        "--filter_off_path_anchors",
        action="store_true",
        help="Remove isolated anchor components not lying on the main skeleton path.",
    )
    parser.add_argument("--main_path_anchor_proximity", type=int, default=3)
    parser.add_argument("--orientations", type=int, default=12)
    parser.add_argument("--spline_smoothing", type=float, default=0.35)
    parser.add_argument("--anchor_min_component_ratio", type=float, default=0.0)
    parser.add_argument("--path_turn_weight", type=float, default=0.0)
    parser.add_argument("--path_trend_weight", type=float, default=0.0)
    parser.add_argument("--path_trend_scale", type=float, default=12.0)
    parser.add_argument("--trend_min_amplitude", type=float, default=0.0)
    parser.add_argument("--trend_spline_smoothing", type=float, default=None)
    parser.add_argument("--trend_min_components", type=int, default=0)
    parser.add_argument("--trend_trigger_angle_deg", type=float, default=0.0)
    parser.add_argument("--max_radius", type=int, default=6)
    args = parser.parse_args()
    for name in ("masks", "probability", "anchors", "paths", "qc_overlay", "labels"):
        (args.output_dir / name).mkdir(parents=True, exist_ok=True)
    records = []
    pair_ids = [args.pair_id] if args.pair_id else iter_pair_ids(args.data_dir, args.split_file)
    for pair_id in pair_ids:
        existing_label = args.output_dir / "labels" / f"{pair_id}.json"
        existing_mask = args.output_dir / "masks" / f"{pair_id}_pseudo.png"
        if args.skip_existing and existing_label.is_file() and existing_mask.is_file():
            records.append(read_json(existing_label))
            print(f"{pair_id}\tskipped_existing")
            continue
        meta = read_json(args.data_dir / "meta" / f"{pair_id}.json")
        generated_path = find_generated_image(args.generated_dir, pair_id, "output_{pair_id}.png")
        source_path = resolve_path(args.data_dir, meta.get("input_image"))
        if generated_path is None or source_path is None:
            continue
        generated = load_bgr(generated_path)
        h, w = generated.shape[:2]
        source0 = load_bgr(source_path)
        oh, ow = source0.shape[:2]
        source = cv2.resize(source0, (w, h), interpolation=cv2.INTER_LINEAR)
        roi_region, _ = build_bbox_union(meta, h, w, w / float(ow), h / float(oh))
        region = (
            np.full((h, w), 255, dtype=np.uint8)
            if args.full_image_processing else roi_region
        )
        if args.anchor_root is not None:
            anchor_path = args.anchor_root / "masks" / f"{pair_id}_pseudo.png"
            if not anchor_path.is_file():
                continue
            anchor0 = cv2.imread(str(anchor_path), cv2.IMREAD_GRAYSCALE)
            anchor0 = cv2.resize(anchor0, (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            anchor_region = region
            if not args.full_image_processing:
                roi_search = build_roi_search_mask(args.data_dir, meta, w, h, 0)
                if roi_search is not None and roi_search.any():
                    anchor_region = cv2.bitwise_and(region, roi_search)
            anchor0 = build_rgb_denoised_anchor(
                source, generated, region, anchor_region
            )
        probability_region = (
            np.full((h, w), 255, dtype=np.uint8)
            if args.full_image_probability or args.full_image_processing else region
        )
        color, _ = color_difference_response(
            source, generated, probability_region, "channel_fusion"
        )
        sato = dark_ridge_response(
            generated, probability_region, "sato", (1, 2, 3, 4)
        )
        gabor = gabor_response(generated, probability_region, args.orientations)
        if args.response_mode == "direct_difference":
            # Direct-difference control: keep all anchor/path/width steps
            # unchanged, but use only the source-vs-generated Lab difference
            # response as the fused evidence R_f. This is deliberately not
            # equivalent to (1, 0, 0), which still contains the agreement term.
            probability = robust_probability(color, probability_region)
            probability = cv2.GaussianBlur(probability.astype(np.float32), (0, 0), 0.8)
            probability[probability_region == 0] = 0.0
        else:
            probability = fuse_probability(
                color, sato, gabor, probability_region,
                (args.color_weight, args.sato_weight, args.gabor_weight),
            )
        fracture_analysis = (meta.get("attrs") or {}).get("fracture_analysis") or {}
        amplitude = abs(float(fracture_analysis.get("A_px") or 0.0))
        trend_enabled = (
            args.path_trend_weight > 0
            and amplitude >= args.trend_min_amplitude
        )
        effective_turn_weight = args.path_turn_weight if trend_enabled else 0.0
        effective_trend_weight = args.path_trend_weight if trend_enabled else 0.0
        effective_smoothing = (
            args.trend_spline_smoothing
            if trend_enabled and args.trend_spline_smoothing is not None
            else args.spline_smoothing
        )
        initial_anchor = ((anchor0 > 0) & (probability >= args.anchor_probability) & (region > 0)).astype(np.uint8) * 255
        initial_anchor = cv2.morphologyEx(initial_anchor, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

        def build_candidate(support_level: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
            candidate_anchor = grow_anchor_support(
                initial_anchor,
                probability,
                region,
                support_level,
                args.support_corridor_radius,
            )
            candidate_anchor, candidate_connection, candidate_paths = connect_anchors(
                candidate_anchor,
                probability,
                region,
                effective_smoothing,
                args.anchor_min_component_ratio,
                effective_turn_weight,
                effective_trend_weight,
                args.path_trend_scale,
                args.trend_min_components,
                args.trend_trigger_angle_deg,
            )
            if args.filter_off_path_anchors:
                candidate_anchor, candidate_connection, _ = filter_anchors_to_main_path(
                    candidate_anchor,
                    candidate_connection,
                    args.main_path_anchor_proximity,
                )
                candidate_paths = 1 if candidate_connection.any() else 0
            candidate_mask = reconstruct_width(
                candidate_anchor, candidate_connection, region, args.max_radius
            )
            return candidate_anchor, candidate_connection, candidate_mask, candidate_paths

        selected_support = args.support_probability
        anchor, connection, mask, path_count = build_candidate(selected_support)
        roi_path = resolve_path(args.data_dir, (meta.get("roi") or {}).get("path"))
        roi = cv2.imread(str(roi_path), cv2.IMREAD_GRAYSCALE) if roi_path else None
        if roi is not None:
            roi = cv2.resize(roi, (w, h), interpolation=cv2.INTER_NEAREST)
        reference_length = skeleton_length(roi) if roi is not None else 0
        baseline_length = skeleton_length(mask)
        baseline_area = max(1, int((mask > 0).sum()))
        length_ratio = baseline_length / max(reference_length, 1)
        if args.adaptive_length and reference_length > 0 and length_ratio < args.adaptive_min_length_ratio:
            best = (length_ratio, anchor, connection, mask, path_count, selected_support)
            levels = [float(value) for value in args.adaptive_support_levels.split(",") if value.strip()]
            for level in levels:
                cand_anchor, cand_connection, cand_mask, cand_paths = build_candidate(level)
                cand_area = int((cand_mask > 0).sum())
                expansion = cand_area / baseline_area
                if expansion > args.adaptive_max_area_expansion:
                    continue
                cand_ratio = skeleton_length(cand_mask) / reference_length
                if cand_ratio > best[0]:
                    best = (cand_ratio, cand_anchor, cand_connection, cand_mask, cand_paths, level)
                if cand_ratio >= args.adaptive_min_length_ratio:
                    break
            length_ratio, anchor, connection, mask, path_count, selected_support = best
            if args.adaptive_endpoint_extension and length_ratio < args.adaptive_min_length_ratio:
                endpoint_paths, endpoint_path_count = extend_to_reference_endpoints(
                    mask,
                    roi,
                    probability,
                    region,
                    args.spline_smoothing,
                    args.endpoint_min_mean_probability,
                    args.endpoint_min_distance,
                    args.endpoint_max_turn_deg,
                )
                if endpoint_path_count:
                    connection = cv2.bitwise_or(connection, endpoint_paths)
                    mask = reconstruct_width(anchor, connection, region, args.max_radius)
                    path_count += endpoint_path_count
                    length_ratio = skeleton_length(mask) / reference_length
        reference_width, reference_width_class, reference_width_source = resolve_reference_width(meta)
        is_thin_reference = (
            reference_width <= args.thin_width_threshold
            if reference_width is not None
            else reference_width_class == "narrow"
        )
        thin_trace_used = False
        if (
            args.thin_trace
            and roi is not None
            and is_thin_reference
            and length_ratio < args.thin_min_length_ratio
        ):
            span, accepted = trace_reference_span(
                roi,
                probability,
                region,
                args.spline_smoothing,
                args.endpoint_min_mean_probability,
            )
            if accepted:
                connection = cv2.bitwise_or(connection, span)
                # A prompt category has no exact pixel width. Use the configured
                # thin-bin boundary only for reconstruction radius, while
                # keeping reference_width_px null in the output metadata.
                effective_thin_width = (
                    reference_width
                    if reference_width is not None
                    else args.thin_width_threshold
                )
                thin_radius = max(1, int(round(effective_thin_width / 2.0)))
                mask = reconstruct_width(
                    anchor, connection, region, min(args.max_radius, thin_radius)
                )
                path_count += 1
                length_ratio = skeleton_length(mask) / max(reference_length, 1)
                thin_trace_used = True
        analysis = fracture_analysis
        if not analysis:
            instance = ((meta.get("roi") or {}).get("instances") or [{}])[0]
            analysis = instance.get("fracture_analysis") or {}
        reference_amplitude = float(analysis.get("A_px") or 0.0)
        reference_frequency = float(analysis.get("B_rad_per_px") or 0.0)
        sine_refine_used = False
        sine_fit_residual = None
        if args.sine_refine and abs(reference_amplitude) >= args.sine_min_reference_amplitude:
            sine_trace, residual = fit_sine_trace(
                anchor, region, reference_frequency, args.sine_max_fit_residual
            )
            sine_fit_residual = residual if np.isfinite(residual) else None
            if sine_trace is not None and sine_trace.any():
                connection = sine_trace
                mask = reconstruct_trace_width(sine_trace, anchor, region, args.max_radius)
                path_count = 1
                length_ratio = skeleton_length(mask) / max(reference_length, 1)
                sine_refine_used = True
        cv2.imwrite(str(args.output_dir / "masks" / f"{pair_id}_pseudo.png"), mask)
        cv2.imwrite(str(args.output_dir / "probability" / f"{pair_id}_prob.png"), np.round(probability * 255).astype(np.uint8))
        cv2.imwrite(str(args.output_dir / "anchors" / f"{pair_id}_anchors.png"), anchor)
        cv2.imwrite(str(args.output_dir / "paths" / f"{pair_id}_paths.png"), connection)
        overlay = generated.copy()
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(overlay, contours, -1, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(args.output_dir / "qc_overlay" / f"{pair_id}_qc.png"), overlay)
        components = max(0, cv2.connectedComponents((mask > 0).astype(np.uint8), 8)[0] - 1)
        scope = "full_image" if (args.full_image_probability or args.full_image_processing) else "roi"
        record = {"pair_id": pair_id, "pseudo_label": {"method": "direct_difference_anchor_dijkstra_bspline" if args.response_mode == "direct_difference" else "gabor_sato_soft_anchor_dijkstra_bspline", "response_mode": args.response_mode, "mask_path": f"masks/{pair_id}_pseudo.png", "probability_path": f"probability/{pair_id}_prob.png", "probability_scope": scope, "processing_scope": "full_image" if args.full_image_processing else "roi", "anchor_path": f"anchors/{pair_id}_anchors.png", "path_path": f"paths/{pair_id}_paths.png", "qc_overlay": f"qc_overlay/{pair_id}_qc.png", "bbox_xyxy": bbox_from_mask(mask), "selected_support_probability": selected_support, "thin_trace_used": thin_trace_used, "reference_width_px": reference_width, "reference_width_class": reference_width_class, "reference_width_source": reference_width_source, "sine_refine_used": sine_refine_used, "sine_fit_residual_px": sine_fit_residual}, "quality": {"mask_area_px": int((mask > 0).sum()), "component_count": components, "path_count": path_count, "skeleton_length_px": skeleton_length(mask), "reference_skeleton_length_px": reference_length, "length_ratio": length_ratio}}
        write_json(args.output_dir / "labels" / f"{pair_id}.json", record)
        records.append(record)
        print(f"{pair_id}\tarea={record['quality']['mask_area_px']}\tcomponents={components}\tpaths={path_count}")
    write_json(args.output_dir / "pseudo_index.json", records)
    write_json(args.output_dir / "build_summary.json", {"status": "ok", "written_count": len(records), "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}})


if __name__ == "__main__":
    main()
