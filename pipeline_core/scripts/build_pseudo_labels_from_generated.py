#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np


IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Dict[str, Any] | List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_bgr(path: Path, size: Optional[Tuple[int, int]] = None) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    if size is not None and image.shape[:2] != (size[1], size[0]):
        image = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
    return image


def resolve_path(root: Path, value: Optional[str]) -> Optional[Path]:
    if not value:
        return None
    path = Path(value)
    if path.is_absolute():
        return path
    return root / path


def iter_pair_ids(data_dir: Path, split_file: Optional[str]) -> List[str]:
    if split_file:
        split_path = data_dir / split_file
        return [line.strip() for line in split_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    splits = data_dir / "splits"
    for name in ("test.txt", "val.txt", "train.txt"):
        split_path = splits / name
        if split_path.is_file():
            return [line.strip() for line in split_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    pairs_index = data_dir / "pairs_index.json"
    if pairs_index.is_file():
        records = json.loads(pairs_index.read_text(encoding="utf-8"))
        return [str(item["pair_id"]) for item in records if item.get("pair_id")]

    metadata = data_dir / "metadata.csv"
    if metadata.is_file():
        with metadata.open("r", encoding="utf-8", newline="") as file:
            return [str(row["pair_id"]) for row in csv.DictReader(file) if row.get("pair_id")]

    meta_dir = data_dir / "meta"
    return [path.stem for path in sorted(meta_dir.glob("*.json"))]


def find_generated_image(generated_dir: Path, pair_id: str, pattern: str) -> Optional[Path]:
    candidates = []
    if "{pair_id}" in pattern:
        candidates.append(generated_dir / pattern.format(pair_id=pair_id))
    candidates.extend(generated_dir / f"{prefix}{pair_id}{ext}" for prefix in ("output_", "", "generated_") for ext in IMAGE_EXTS)
    for path in candidates:
        if path.is_file():
            return path
    return None


def bbox_to_mask(bbox: Iterable[float], height: int, width: int) -> np.ndarray:
    x1, y1, x2, y2 = [float(value) for value in bbox]
    x1 = max(0, min(width - 1, int(math.floor(x1))))
    y1 = max(0, min(height - 1, int(math.floor(y1))))
    x2 = max(0, min(width - 1, int(math.ceil(x2))))
    y2 = max(0, min(height - 1, int(math.ceil(y2))))
    mask = np.zeros((height, width), dtype=np.uint8)
    if x2 >= x1 and y2 >= y1:
        mask[y1 : y2 + 1, x1 : x2 + 1] = 255
    return mask


def scale_bbox(bbox: Iterable[float], sx: float, sy: float) -> List[float]:
    x1, y1, x2, y2 = [float(value) for value in bbox]
    return [x1 * sx, y1 * sy, x2 * sx, y2 * sy]


def build_bbox_union(
    meta: Dict[str, Any],
    height: int,
    width: int,
    sx: float,
    sy: float,
) -> Tuple[np.ndarray, List[List[float]]]:
    union = np.zeros((height, width), dtype=np.uint8)
    bboxes: List[List[float]] = []
    for inst in (meta.get("roi") or {}).get("instances") or []:
        bbox = inst.get("bbox_xyxy")
        if bbox:
            scaled = scale_bbox(bbox, sx, sy)
            bboxes.append(scaled)
            union = np.maximum(union, bbox_to_mask(scaled, height, width))
    return union, bboxes


def build_roi_search_mask(
    data_dir: Path,
    meta: Dict[str, Any],
    width: int,
    height: int,
    dilate_px: int,
) -> Optional[np.ndarray]:
    """Build a tolerant search corridor from the source instance ROI."""
    roi_path = resolve_path(data_dir, (meta.get("roi") or {}).get("path"))
    if dilate_px <= 0 or not roi_path or not roi_path.is_file():
        return None
    roi = cv2.imread(str(roi_path), cv2.IMREAD_GRAYSCALE)
    if roi is None:
        return None
    if roi.shape[:2] != (height, width):
        roi = cv2.resize(roi, (width, height), interpolation=cv2.INTER_NEAREST)
    roi = ((roi > 0).astype(np.uint8) * 255)
    radius = int(dilate_px)
    kernel_size = radius * 2 + 1
    return cv2.dilate(
        roi,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)),
    )


def lab_absdiff(source_bgr: np.ndarray, generated_bgr: np.ndarray) -> np.ndarray:
    source_lab = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    generated_lab = cv2.cvtColor(generated_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    delta = np.abs(generated_lab - source_lab)
    score = 0.45 * delta[:, :, 0] + 0.30 * delta[:, :, 1] + 0.25 * delta[:, :, 2]
    score = cv2.GaussianBlur(score, (3, 3), 0)
    return np.clip(score, 0, 255).astype(np.uint8)


def rgb_absdiff(source_bgr: np.ndarray, generated_bgr: np.ndarray) -> np.ndarray:
    """Per-pixel RGB Euclidean distance, normalized to the uint8 range."""
    source_rgb = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    generated_rgb = cv2.cvtColor(generated_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    delta = generated_rgb - source_rgb
    score = np.sqrt(np.sum(delta * delta, axis=2) / 3.0)
    score = cv2.GaussianBlur(score, (3, 3), 0)
    return np.clip(score, 0, 255).astype(np.uint8)


def rgb_channel_absdiff(
    source_bgr: np.ndarray, generated_bgr: np.ndarray
) -> np.ndarray:
    """Three-channel absolute RGB difference for color visualization."""
    source_rgb = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2RGB).astype(np.int16)
    generated_rgb = cv2.cvtColor(generated_bgr, cv2.COLOR_BGR2RGB).astype(np.int16)
    return np.abs(generated_rgb - source_rgb).astype(np.uint8)


def rgb_denoised_diff(
    source_bgr: np.ndarray,
    generated_bgr: np.ndarray,
    bbox_mask: np.ndarray,
    mad_scale: float,
) -> np.ndarray:
    """RGB magnitude after global color-drift correction and robust noise removal."""
    source_rgb = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    generated_rgb = cv2.cvtColor(generated_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    signed_delta = generated_rgb - source_rgb
    background = bbox_mask == 0
    if background.any():
        color_drift = np.median(signed_delta[background], axis=0)
        signed_delta = signed_delta - color_drift.reshape(1, 1, 3)
    magnitude = np.sqrt(np.sum(signed_delta * signed_delta, axis=2) / 3.0)
    magnitude = cv2.bilateralFilter(
        magnitude.astype(np.float32), d=5, sigmaColor=25, sigmaSpace=3
    )
    if background.any():
        bg_values = magnitude[background]
        bg_median = float(np.median(bg_values))
        bg_mad = float(np.median(np.abs(bg_values - bg_median)))
        noise_floor = bg_median + float(mad_scale) * bg_mad
        magnitude = np.maximum(magnitude - noise_floor, 0.0)
    return np.clip(magnitude, 0, 255).astype(np.uint8)


def _robust_u8(response: np.ndarray, region: np.ndarray) -> np.ndarray:
    values = response[(region > 0) & np.isfinite(response) & (response > 0)]
    if values.size == 0:
        return np.zeros(response.shape, dtype=np.uint8)
    scale = float(np.percentile(values, 99.0))
    if scale <= 1e-12:
        return np.zeros(response.shape, dtype=np.uint8)
    return np.clip(response / scale * 255.0, 0, 255).astype(np.uint8)


def dark_ridge_response(
    generated_bgr: np.ndarray,
    search_mask: np.ndarray,
    method: str,
    sigmas: Iterable[float],
) -> np.ndarray:
    """Multi-scale Frangi/Sato-style response for dark line structures."""
    gray = cv2.cvtColor(generated_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    best = np.zeros_like(gray, dtype=np.float32)
    for sigma in sigmas:
        sigma = max(0.5, float(sigma))
        smooth = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
        scale = sigma * sigma
        dxx = cv2.Sobel(smooth, cv2.CV_32F, 2, 0, ksize=3) * scale
        dyy = cv2.Sobel(smooth, cv2.CV_32F, 0, 2, ksize=3) * scale
        dxy = cv2.Sobel(smooth, cv2.CV_32F, 1, 1, ksize=3) * scale
        trace = dxx + dyy
        root = np.sqrt(np.maximum(0.0, (dxx - dyy) ** 2 + 4.0 * dxy ** 2))
        eig_a = 0.5 * (trace - root)
        eig_b = 0.5 * (trace + root)
        swap = np.abs(eig_a) > np.abs(eig_b)
        lambda1 = np.where(swap, eig_b, eig_a)
        lambda2 = np.where(swap, eig_a, eig_b)
        ratio = np.abs(lambda1) / (np.abs(lambda2) + 1e-8)
        positive_dark_ridge = lambda2 > 0
        if method == "frangi":
            structureness = np.sqrt(lambda1 * lambda1 + lambda2 * lambda2)
            valid_s = structureness[(search_mask > 0) & positive_dark_ridge]
            c = float(np.percentile(valid_s, 90.0)) if valid_s.size else 1.0
            c = max(c, 1e-6)
            response = np.exp(-(ratio * ratio) / (2.0 * 0.5**2))
            response *= 1.0 - np.exp(-(structureness * structureness) / (2.0 * c * c))
        elif method == "sato":
            response = np.maximum(lambda2, 0.0) * np.exp(
                -(ratio * ratio) / (2.0 * 0.5**2)
            )
        else:
            raise ValueError(f"Unknown ridge method: {method}")
        response[~positive_dark_ridge] = 0.0
        best = np.maximum(best, response.astype(np.float32))
    return _robust_u8(best, search_mask)


def fuse_diff_and_ridge(
    diff: np.ndarray,
    ridge: np.ndarray,
    search_mask: np.ndarray,
    ridge_weight: float,
) -> np.ndarray:
    diff_norm = _robust_u8(diff.astype(np.float32), search_mask).astype(np.float32) / 255.0
    ridge_norm = ridge.astype(np.float32) / 255.0
    weight = float(np.clip(ridge_weight, 0.0, 1.0))
    # Geometric fusion requires both a generated edit and a line response;
    # a small diff residual keeps weak but continuous fracture segments alive.
    joint = np.power(diff_norm + 1e-6, 1.0 - weight) * np.power(
        ridge_norm + 1e-6, weight
    )
    fused = 0.85 * joint + 0.15 * diff_norm
    fused[search_mask == 0] = 0.0
    return _robust_u8(fused, search_mask)


def choose_threshold(
    diff: np.ndarray,
    bbox_mask: np.ndarray,
    min_threshold: int,
    percentile: float,
    mode: str,
) -> int:
    values = diff[bbox_mask > 0]
    if values.size == 0:
        return 255
    values = values[values > 0]
    if values.size == 0:
        return 255
    otsu_input = values.astype(np.uint8).reshape(-1, 1)
    threshold, _ = cv2.threshold(otsu_input, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    perc = float(np.percentile(values, percentile))
    if mode == "current":
        value = min(float(threshold), perc)
    elif mode == "percentile":
        value = perc
    elif mode == "max_otsu_percentile":
        value = max(float(threshold), perc)
    else:
        raise ValueError(f"Unknown threshold mode: {mode}")
    return int(max(min_threshold, value))


def postprocess_mask(
    diff: np.ndarray,
    bbox_mask: np.ndarray,
    threshold: int,
    min_area: int,
    min_area_ratio: float,
    close_kernel: int,
    open_kernel: int,
    max_components: int,
    smooth_edges: bool,
    weak_threshold_ratio: float,
    weak_recovery_kernel: int,
    thin_mask_radius: int,
    max_mask_radius: int,
) -> np.ndarray:
    bbox_bool = bbox_mask > 0
    strong = (diff >= threshold) & bbox_bool
    weak_threshold = max(1, int(round(threshold * weak_threshold_ratio)))
    weak = (diff >= weak_threshold) & bbox_bool

    # Recover weak pixels only in a bounded neighborhood of strong seeds.
    # Unbounded weak-component propagation easily floods textured borehole
    # backgrounds because unrelated responses often touch diagonally.
    recovery_size = max(1, int(weak_recovery_kernel))
    if recovery_size % 2 == 0:
        recovery_size += 1
    support = cv2.dilate(
        strong.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (recovery_size, recovery_size)),
    ) > 0
    mask = (strong | (weak & support)).astype(np.uint8) * 255
    if close_kernel >= 3:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel, close_kernel))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    if open_kernel >= 3:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_kernel, open_kernel))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)

    bbox_area = max(1, int((bbox_mask > 0).sum()))
    min_component_area = max(min_area, int(round(bbox_area * min_area_ratio)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros_like(mask)
    components: List[Tuple[int, int]] = []
    for idx in range(1, count):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_component_area:
            continue
        x, y, w, h = [int(stats[idx, key]) for key in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT)]
        aspect = max(w, h) / max(1, min(w, h))
        if aspect < 1.2 and area < min_component_area * 4:
            continue
        components.append((area, idx))

    components.sort(reverse=True)
    if max_components > 0:
        components = components[:max_components]
    for _, idx in components:
        keep[labels == idx] = 255

    if smooth_edges and keep.any():
        keep = cv2.GaussianBlur(keep, (7, 7), 0)
        _, keep = cv2.threshold(keep, 127, 255, cv2.THRESH_BINARY)
        keep = cv2.morphologyEx(
            keep,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        )
        keep = cv2.bitwise_and(keep, bbox_mask)
    if max_components > 0 and keep.any():
        final_count, final_labels, final_stats, _ = cv2.connectedComponentsWithStats(
            (keep > 0).astype(np.uint8), connectivity=8
        )
        final_components = sorted(
            (
                (int(final_stats[idx, cv2.CC_STAT_AREA]), idx)
                for idx in range(1, final_count)
            ),
            reverse=True,
        )[:max_components]
        final_keep = np.zeros_like(keep)
        for _area, idx in final_components:
            final_keep[final_labels == idx] = 255
        keep = final_keep

    # Fractures are line-like but can have genuine variable width. Reconstruct
    # each centerline pixel using its local distance-to-boundary radius, clipped
    # to a conservative range. This retains wide fracture sections without
    # allowing broad illumination/texture changes to remain solid blobs.
    if thin_mask_radius > 0 and keep.any():
        original_keep = keep.copy()
        centerline = skeletonize(keep)
        local_radius = cv2.distanceTransform(
            (original_keep > 0).astype(np.uint8), cv2.DIST_L2, 5
        )
        min_radius = int(thin_mask_radius)
        max_radius = max(min_radius, int(max_mask_radius))
        keep = np.zeros_like(original_keep)
        ys, xs = np.where(centerline > 0)
        for y, x in zip(ys.tolist(), xs.tolist()):
            radius = int(np.clip(round(float(local_radius[y, x])), min_radius, max_radius))
            cv2.circle(keep, (x, y), radius, 255, thickness=-1, lineType=cv2.LINE_8)
        keep = cv2.morphologyEx(
            keep,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (
                    max(5, close_kernel if close_kernel % 2 == 1 else close_kernel + 1),
                    max(5, close_kernel if close_kernel % 2 == 1 else close_kernel + 1),
                ),
            ),
        )
        keep = cv2.bitwise_and(keep, bbox_mask)
        if smooth_edges:
            keep = cv2.GaussianBlur(keep, (5, 5), 0)
            _, keep = cv2.threshold(keep, 127, 255, cv2.THRESH_BINARY)
            keep = cv2.bitwise_and(keep, bbox_mask)
        if max_components > 0:
            thin_count, thin_labels, thin_stats, _ = cv2.connectedComponentsWithStats(
                (keep > 0).astype(np.uint8), connectivity=8
            )
            thin_components = sorted(
                (
                    (int(thin_stats[idx, cv2.CC_STAT_AREA]), idx)
                    for idx in range(1, thin_count)
                ),
                reverse=True,
            )[:max_components]
            thin_keep = np.zeros_like(keep)
            for _area, idx in thin_components:
                thin_keep[thin_labels == idx] = 255
            keep = thin_keep
    return keep


def skeletonize(mask: np.ndarray) -> np.ndarray:
    binary = ((mask > 0).astype(np.uint8) * 255)
    skeleton = np.zeros_like(binary)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while cv2.countNonZero(binary) > 0:
        eroded = cv2.erode(binary, element)
        opened = cv2.dilate(eroded, element)
        skeleton = cv2.bitwise_or(skeleton, cv2.subtract(binary, opened))
        binary = eroded
    return skeleton


def mask_bbox(mask: np.ndarray) -> Optional[List[float]]:
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


def bbox_iou(a: Optional[List[float]], b: Optional[List[float]]) -> float:
    if not a or not b:
        return 0.0
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1 + 1.0), max(0.0, iy2 - iy1 + 1.0)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1 + 1.0) * max(0.0, ay2 - ay1 + 1.0)
    area_b = max(0.0, bx2 - bx1 + 1.0) * max(0.0, by2 - by1 + 1.0)
    return float(inter / max(1e-6, area_a + area_b - inter))


def contour_polygons(mask: np.ndarray, epsilon_ratio: float) -> List[List[List[float]]]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: List[List[List[float]]] = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if contour.shape[0] < 3 or cv2.contourArea(contour) <= 0:
            continue
        epsilon = max(1.0, epsilon_ratio * cv2.arcLength(contour, closed=True))
        approx = cv2.approxPolyDP(contour, epsilon, closed=True)
        if approx.shape[0] >= 3:
            polygons.append([[float(x), float(y)] for [[x, y]] in approx.tolist()])
    return polygons


def pca_angle_deg(mask: np.ndarray) -> Optional[float]:
    skeleton = skeletonize(mask)
    ys, xs = np.where(skeleton > 0)
    if xs.size < 2:
        ys, xs = np.where(mask > 0)
    if xs.size < 2:
        return None
    coords = np.column_stack([xs.astype(np.float32), ys.astype(np.float32)])
    coords -= coords.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(coords, full_matrices=False)
    vx, vy = vt[0]
    return float(math.degrees(math.atan2(vy, vx)))


def count_components(mask: np.ndarray) -> int:
    count, _, _, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    return max(0, count - 1)


def inherited_bbox(meta: Dict[str, Any], sx: float, sy: float) -> Optional[List[float]]:
    boxes = []
    for inst in (meta.get("roi") or {}).get("instances") or []:
        if inst.get("bbox_xyxy"):
            boxes.append(scale_bbox(inst["bbox_xyxy"], sx, sy))
    if not boxes:
        return None
    return [
        float(min(box[0] for box in boxes)),
        float(min(box[1] for box in boxes)),
        float(max(box[2] for box in boxes)),
        float(max(box[3] for box in boxes)),
    ]


def quality_flags(
    mask: np.ndarray,
    bbox_mask: np.ndarray,
    diff: np.ndarray,
    threshold: int,
    refined_bbox: Optional[List[float]],
    base_bbox: Optional[List[float]],
    min_edit_contrast: float,
    min_mask_area: int,
    min_bbox_iou: float,
) -> Tuple[Dict[str, Any], bool]:
    bbox_region = bbox_mask > 0
    non_bbox_region = ~bbox_region
    mask_bool = mask > 0
    bbox_area = max(1, int(bbox_region.sum()))
    area = int(mask_bool.sum())
    raw_global = diff >= threshold
    outside_area = int((raw_global & non_bbox_region).sum())
    inside_raw_area = max(1, int((raw_global & bbox_region).sum()))

    bbox_diff_mean = float(diff[bbox_region].mean()) if bbox_region.any() else 0.0
    non_bbox_diff_mean = float(diff[non_bbox_region].mean()) if non_bbox_region.any() else 0.0
    edit_contrast = bbox_diff_mean / (non_bbox_diff_mean + 1e-6)
    coverage = float(area / bbox_area)
    iou = bbox_iou(refined_bbox, base_bbox)
    out_of_bbox_rate = float(outside_area / max(1, inside_raw_area + outside_area))
    components = count_components(mask)

    passed = (
        area >= min_mask_area
        and edit_contrast >= min_edit_contrast
        and (not base_bbox or iou >= min_bbox_iou)
        and components > 0
    )
    return {
        "passed": passed,
        "mask_area_px": area,
        "bbox_area_px": bbox_area,
        "bbox_coverage": coverage,
        "bbox_diff_mean": bbox_diff_mean,
        "non_bbox_diff_mean": non_bbox_diff_mean,
        "edit_contrast": edit_contrast,
        "bbox_iou_with_control": iou,
        "out_of_bbox_raw_rate": out_of_bbox_rate,
        "component_count": components,
    }, passed


def draw_qc(
    source: np.ndarray,
    generated: np.ndarray,
    diff: np.ndarray,
    bbox_mask: np.ndarray,
    pseudo_mask: np.ndarray,
    polygons: List[List[List[float]]],
    save_path: Path,
) -> None:
    # A QC overlay is deliberately just the generated image with the exact
    # final-mask boundary.  Filling the mask or drawing the control bbox can
    # obscure the generated fracture and makes visual verification ambiguous.
    overlay = generated.copy()
    mask_contours, _ = cv2.findContours(
        (pseudo_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    cv2.drawContours(overlay, mask_contours, -1, (0, 0, 255), 2, lineType=cv2.LINE_AA)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_path), overlay)


def build_one(args: argparse.Namespace, pair_id: str) -> Tuple[Optional[Dict[str, Any]], str]:
    data_dir = Path(args.data_dir)
    meta_path = data_dir / "meta" / f"{pair_id}.json"
    if not meta_path.is_file():
        return None, "missing_meta"

    generated_path = find_generated_image(Path(args.generated_dir), pair_id, args.generated_pattern)
    if not generated_path:
        return None, "missing_generated"

    meta = read_json(meta_path)
    source_path = resolve_path(data_dir, meta.get("input_image"))
    if not source_path or not source_path.is_file():
        return None, "missing_source"

    generated = load_bgr(generated_path)
    h, w = generated.shape[:2]
    source_original = load_bgr(source_path)
    oh, ow = source_original.shape[:2]
    sx, sy = w / float(ow), h / float(oh)
    source = cv2.resize(source_original, (w, h), interpolation=cv2.INTER_LINEAR)

    bbox_mask, _ = build_bbox_union(meta, h, w, sx, sy)
    if not bbox_mask.any():
        return None, "missing_bbox"
    bbox_for_diff = bbox_mask
    roi_search = build_roi_search_mask(data_dir, meta, w, h, args.roi_search_dilate)
    if roi_search is not None and roi_search.any():
        bbox_for_diff = cv2.bitwise_and(bbox_mask, roi_search)

    if args.diff_space == "lab":
        color_diff = lab_absdiff(source, generated)
    elif args.rgb_denoise:
        color_diff = rgb_denoised_diff(
            source, generated, bbox_mask, args.rgb_noise_mad_scale
        )
    else:
        color_diff = rgb_absdiff(source, generated)
    ridge = None
    diff = color_diff
    if args.ridge_filter != "none":
        sigmas = [float(value) for value in args.ridge_sigmas.split(",") if value.strip()]
        ridge = dark_ridge_response(generated, bbox_for_diff, args.ridge_filter, sigmas)
        diff = fuse_diff_and_ridge(color_diff, ridge, bbox_for_diff, args.ridge_weight)
    threshold = choose_threshold(
        diff,
        bbox_for_diff,
        args.min_threshold,
        args.threshold_percentile,
        args.threshold_mode,
    )
    pseudo_mask = postprocess_mask(
        diff=diff,
        bbox_mask=bbox_for_diff,
        threshold=threshold,
        min_area=args.min_area,
        min_area_ratio=args.min_area_ratio,
        close_kernel=args.close_kernel,
        open_kernel=args.open_kernel,
        max_components=args.max_components,
        smooth_edges=args.smooth_edges,
        weak_threshold_ratio=args.weak_threshold_ratio,
        weak_recovery_kernel=args.weak_recovery_kernel,
        thin_mask_radius=args.thin_mask_radius,
        max_mask_radius=args.max_mask_radius,
    )

    refined_bbox = mask_bbox(pseudo_mask)
    base_bbox = inherited_bbox(meta, sx, sy)
    polygons = contour_polygons(pseudo_mask, args.polygon_epsilon_ratio)
    angle = pca_angle_deg(pseudo_mask)
    skeleton = skeletonize(pseudo_mask)
    quality, passed = quality_flags(
        pseudo_mask,
        bbox_mask,
        color_diff,
        choose_threshold(
            color_diff,
            bbox_mask,
            args.min_threshold,
            args.threshold_percentile,
            args.threshold_mode,
        ),
        refined_bbox,
        base_bbox,
        args.min_edit_contrast,
        args.min_area,
        args.min_bbox_iou,
    )

    out_root = Path(args.output_dir)
    mask_rel = Path("masks") / f"{pair_id}_pseudo.png"
    diff_rel = Path("diff") / f"{pair_id}_diff.png"
    qc_rel = Path("qc_overlay") / f"{pair_id}_qc.png"
    cv2.imwrite(str(out_root / mask_rel), pseudo_mask)
    (out_root / diff_rel).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_root / diff_rel), diff)
    rgb_channels_rel = None
    if args.diff_space == "rgb":
        rgb_channels_rel = Path("diff_rgb_channels") / f"{pair_id}_diff_rgb.png"
        (out_root / rgb_channels_rel).parent.mkdir(parents=True, exist_ok=True)
        # OpenCV expects BGR when writing, while the visualization is defined
        # as the RGB tuple (|dR|, |dG|, |dB|).
        rgb_channels = rgb_channel_absdiff(source, generated)
        cv2.imwrite(
            str(out_root / rgb_channels_rel),
            cv2.cvtColor(rgb_channels, cv2.COLOR_RGB2BGR),
        )
    ridge_rel = Path("ridge") / f"{pair_id}_ridge.png" if ridge is not None else None
    if ridge is not None and ridge_rel is not None:
        (out_root / ridge_rel).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_root / ridge_rel), ridge)
    if args.save_qc:
        draw_qc(source, generated, diff, bbox_for_diff, pseudo_mask, polygons, out_root / qc_rel)

    instance = {
        "instance_id": f"{pair_id}_pseudo_000",
        "type": "generated_fracture",
        "roi": {
            "type": "polygon",
            "coord_system": "image_pixel",
            "polygon": polygons[0] if polygons else [],
            "polygons": polygons,
            "bbox_xyxy": refined_bbox or base_bbox,
            "mask_path": str(mask_rel),
        },
        "attrs": {
            "source": "generated_pseudo_label",
            "area_px": int((pseudo_mask > 0).sum()),
            "skeleton_length_px": int((skeleton > 0).sum()),
            "fit_angle_deg": angle,
            "component_count": count_components(pseudo_mask),
        },
    }
    record = {
        "pair_id": pair_id,
        "image_file": str(generated_path),
        "input_image": meta.get("input_image"),
        "edit_prompt": meta.get("edit_prompt"),
        "source_pair_meta": str(meta_path),
        "source_generated_image": str(generated_path),
        "pseudo_label": {
            "method": "registered_diff_bbox_cv",
            "diff_space": (
                f"{args.diff_space.upper()}_absdiff"
                + ("_background_MAD_denoised" if args.rgb_denoise else "")
                if args.ridge_filter == "none"
                else f"{args.diff_space.upper()}_absdiff_{args.ridge_filter}_dark_ridge_fusion"
            ),
            "rgb_denoise": args.rgb_denoise,
            "rgb_noise_mad_scale": args.rgb_noise_mad_scale,
            "ridge_filter": args.ridge_filter,
            "ridge_sigmas": args.ridge_sigmas,
            "ridge_weight": args.ridge_weight,
            "ridge_path": str(ridge_rel) if ridge_rel is not None else None,
            "threshold": threshold,
            "weak_threshold": max(1, int(round(threshold * args.weak_threshold_ratio))),
            "weak_threshold_ratio": args.weak_threshold_ratio,
            "weak_recovery_kernel": args.weak_recovery_kernel,
            "thin_mask_radius": args.thin_mask_radius,
            "max_mask_radius": args.max_mask_radius,
            "roi_search_dilate": args.roi_search_dilate,
            "mask_path": str(mask_rel),
            "diff_path": str(diff_rel),
            "rgb_channel_diff_path": (
                str(rgb_channels_rel) if rgb_channels_rel is not None else None
            ),
            "qc_overlay": str(qc_rel) if args.save_qc else None,
            "base_bbox_xyxy": base_bbox,
        },
        "quality": quality,
        "instances": [instance] if refined_bbox and polygons else [],
    }
    write_json(out_root / "labels" / f"{pair_id}.json", record)
    return record, "passed" if passed else "filtered"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build pseudo bbox/polygon/mask labels for generated fracture samples by "
            "registered input-vs-generated differencing inside bbox controls."
        )
    )
    parser.add_argument("--data_dir", required=True, help="Edit-pair dataset root containing meta/ and input_image/.")
    parser.add_argument("--generated_dir", required=True, help="Directory containing generated images.")
    parser.add_argument("--output_dir", required=True, help="Output root for pseudo labels.")
    parser.add_argument("--split_file", default=None, help="Optional split file relative to data_dir.")
    parser.add_argument(
        "--generated_pattern",
        default="output_{pair_id}.png",
        help="Generated filename pattern. Use {pair_id}; fallback names are also tried.",
    )
    parser.add_argument("--min_threshold", type=int, default=10)
    parser.add_argument(
        "--diff_space",
        choices=("lab", "rgb"),
        default="lab",
        help="Color space used for registered image differencing.",
    )
    parser.add_argument(
        "--rgb_denoise",
        action="store_true",
        help="Correct RGB color drift and suppress background noise using median + MAD.",
    )
    parser.add_argument("--rgb_noise_mad_scale", type=float, default=3.0)
    parser.add_argument(
        "--ridge_filter",
        choices=("none", "frangi", "sato"),
        default="none",
        help="Optional multi-scale dark-ridge evidence fused with Lab difference.",
    )
    parser.add_argument("--ridge_sigmas", default="1,2,3,4")
    parser.add_argument("--ridge_weight", type=float, default=0.45)
    parser.add_argument(
        "--threshold_mode",
        choices=("current", "percentile", "max_otsu_percentile"),
        default="current",
        help=(
            "current: max(min_threshold, min(Otsu, percentile)); "
            "percentile: use the bbox percentile directly; "
            "max_otsu_percentile: stricter max(Otsu, percentile)."
        ),
    )
    parser.add_argument("--threshold_percentile", type=float, default=85.0)
    parser.add_argument("--min_area", type=int, default=24)
    parser.add_argument("--min_area_ratio", type=float, default=0.002)
    parser.add_argument("--min_edit_contrast", type=float, default=1.25)
    parser.add_argument("--min_bbox_iou", type=float, default=0.05)
    parser.add_argument(
        "--roi_search_dilate",
        type=int,
        default=0,
        help=(
            "Dilate the source instance ROI by this many pixels and use it as a "
            "tolerant search corridor inside the control bbox. 0 disables it."
        ),
    )
    parser.add_argument("--close_kernel", type=int, default=5)
    parser.add_argument("--open_kernel", type=int, default=3)
    parser.add_argument(
        "--weak_threshold_ratio",
        type=float,
        default=1.0,
        help="Weak/strong threshold ratio for hysteresis connectivity recovery.",
    )
    parser.add_argument(
        "--weak_recovery_kernel",
        type=int,
        default=1,
        help="Maximum local neighborhood used to recover weak pixels around strong seeds.",
    )
    parser.add_argument(
        "--max_components",
        type=int,
        default=0,
        help="Keep only the largest N connected components after filtering. 0 keeps all.",
    )
    parser.add_argument(
        "--thin_mask_radius",
        type=int,
        default=0,
        help=(
            "If greater than 0, skeletonize accepted regions and reconstruct "
            "a continuous line-like mask with this radius in pixels."
        ),
    )
    parser.add_argument(
        "--max_mask_radius",
        type=int,
        default=6,
        help="Maximum locally reconstructed fracture half-width in pixels.",
    )
    parser.add_argument(
        "--smooth_edges",
        action="store_true",
        help="Apply a light Gaussian-threshold smoothing to the final binary mask edges.",
    )
    parser.add_argument("--polygon_epsilon_ratio", type=float, default=0.008)
    parser.add_argument(
        "--save_qc",
        action="store_true",
        help="Save generated images with the final pseudo-mask boundary overlaid.",
    )
    parser.add_argument("--max_samples", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_root = Path(args.output_dir)
    for name in ("labels", "masks", "diff"):
        (out_root / name).mkdir(parents=True, exist_ok=True)
    if args.save_qc:
        (out_root / "qc_overlay").mkdir(parents=True, exist_ok=True)

    pair_ids = iter_pair_ids(Path(args.data_dir), args.split_file)
    if args.max_samples is not None:
        pair_ids = pair_ids[: args.max_samples]

    records: List[Dict[str, Any]] = []
    stats: Dict[str, int] = {}
    kept_ids: List[str] = []
    for pair_id in pair_ids:
        record, status = build_one(args, pair_id)
        stats[status] = stats.get(status, 0) + 1
        if record is not None:
            records.append(record)
            if record.get("quality", {}).get("passed"):
                kept_ids.append(pair_id)
        print(f"{pair_id}\t{status}")

    write_json(out_root / "pseudo_index.json", records)
    write_json(
        out_root / "build_summary.json",
        {
            "status": "ok",
            "data_dir": args.data_dir,
            "generated_dir": args.generated_dir,
            "output_dir": args.output_dir,
            "sample_count": len(pair_ids),
            "written_count": len(records),
            "kept_count": len(kept_ids),
            "stats": stats,
            "args": vars(args),
        },
    )
    splits = out_root / "splits"
    splits.mkdir(parents=True, exist_ok=True)
    (splits / "pseudo_keep.txt").write_text("\n".join(kept_ids) + ("\n" if kept_ids else ""), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
