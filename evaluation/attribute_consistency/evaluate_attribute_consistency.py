#!/usr/bin/env python3
"""Evaluate fracture attribute consistency from real polygon masks and generated pseudo masks."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline_core.utils.fracture_attrs import (
    analyze_pixel_fracture_parameters,
    analyze_visual_continuity,
    polygon_mask,
)


IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
EPS = 1e-8
CONTINUITY_LABELS = ["continuous", "discontinuous"]
DIRECTION_LABELS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def read_ids(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_gray(path: Path) -> np.ndarray | None:
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return gray


def load_mask(path: Path, size_hw: tuple[int, int] | None = None) -> np.ndarray:
    mask = Image.open(path).convert("L")
    arr = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.uint8)
    if size_hw is not None and arr.shape != size_hw:
        arr = cv2.resize(arr, (size_hw[1], size_hw[0]), interpolation=cv2.INTER_NEAREST)
        arr = (arr > 0).astype(np.uint8)
    return arr


def resolve_project_path(project_root: Path, value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    if path.is_absolute():
        return path
    return project_root / path


def resolve_label_image_path(label_path: Path, label: dict[str, Any]) -> Path:
    image_file = label.get("image_file")
    if image_file:
        candidate = Path(image_file)
        if candidate.is_absolute():
            return candidate
        rel = label_path.parent / candidate
        if rel.exists():
            return rel
    stem = label_path.stem
    images_dir = label_path.parent.parent / "images"
    for suffix in IMAGE_SUFFIXES:
        candidate = images_dir / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    return images_dir / f"{stem}.jpg"


def resolve_generated_image(args: argparse.Namespace, pair_id: str, pseudo_label: dict[str, Any] | None = None) -> Path | None:
    filename = args.generated_pattern.format(pair_id=pair_id)
    candidate = args.generated_image_dir / filename
    if candidate.exists():
        return candidate
    for suffix in IMAGE_SUFFIXES:
        alt = args.generated_image_dir / f"{pair_id}{suffix}"
        if alt.exists():
            return alt
    if pseudo_label:
        for key in ("source_generated_image", "image_file"):
            value = pseudo_label.get(key)
            if value:
                path = resolve_project_path(args.project_root, value)
                if path and path.exists():
                    return path
    return None


def compute_fracture_parameters(gray: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    """Compute attributes with the same geometry used to build the dataset.

    The rebuilt instance dataset stores ``analyze_pixel_fracture_parameters``
    output under ``attrs.fracture_analysis``.  Keep the legacy evaluation keys
    as aliases so existing reports remain readable, but derive them from the
    canonical apparent dip, fitted length, and normal width.
    """
    geometry = analyze_pixel_fracture_parameters(mask)
    visual = analyze_visual_continuity(gray, mask)
    return {
        **visual,
        **geometry,
        "fit_angle_deg": geometry.get("apparent_dip_px_deg"),
        "fracture_aperture_px": geometry.get("normal_mean_width_px"),
        "centerline_length_px": geometry.get("fitted_curve_length_px"),
    }


def mask_component_count(mask: np.ndarray) -> int:
    num, _labels = cv2.connectedComponents((mask > 0).astype(np.uint8), connectivity=8)
    return max(0, int(num) - 1)


def aperture_bin(value: float | None, bins: list[float]) -> str | None:
    if value is None or not math.isfinite(float(value)):
        return None
    if value < bins[0]:
        return "narrow"
    if value < bins[1]:
        return "medium"
    return "wide"


def angle_error_deg(target: float | None, generated: float | None) -> float | None:
    if target is None or generated is None:
        return None
    if not math.isfinite(float(target)) or not math.isfinite(float(generated)):
        return None
    diff = abs(float(generated) - float(target)) % 180.0
    return float(min(diff, 180.0 - diff))


def round_angle_to_5_deg(value: float | None) -> float | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return float(math.floor(float(value) / 5.0 + 0.5) * 5.0)


def direction_error_deg(target: float | None, generated: float | None) -> float | None:
    """Return the shortest circular error for a 0--360 degree direction."""
    if target is None or generated is None:
        return None
    if not math.isfinite(float(target)) or not math.isfinite(float(generated)):
        return None
    diff = abs(float(generated) - float(target)) % 360.0
    return float(min(diff, 360.0 - diff))


def direction_octant(value: float | None) -> str | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return DIRECTION_LABELS[int(((float(value) % 360.0) + 22.5) // 45.0) % 8]


def prompt_direction_targets(prompt: str | None) -> tuple[float | None, str | None]:
    """Extract dip-direction targets without confusing them with dip angle."""
    if not isinstance(prompt, str) or not prompt.strip():
        return None, None
    text = prompt.lower()
    numeric_match = re.search(
        r"\b(?:azimuth|dip[ -]?direction)\b"
        r"(?:\s+(?:of|is|at))?\s*(?:around|approximately|about)?\s*"
        r"(-?\d+(?:\.\d+)?)\s*(?:degrees?|°)",
        text,
    )
    numeric = float(numeric_match.group(1)) % 360.0 if numeric_match else None
    names = {
        "northeast": "NE", "southeast": "SE", "southwest": "SW", "northwest": "NW",
        "north": "N", "east": "E", "south": "S", "west": "W",
    }
    octant = None
    for name, label in names.items():
        if re.search(rf"\b{name}\b", text):
            octant = label
            break
    if octant is None and numeric is not None:
        octant = direction_octant(numeric)
    return numeric, octant


def prompt_dip_angle_target(prompt: str | None) -> float | None:
    """Extract an explicit numeric dip angle, never an azimuth value."""
    if not isinstance(prompt, str) or not prompt.strip():
        return None
    match = re.search(
        r"\bdip[ -]?angle\b(?:\s+(?:of|is|at))?\s*"
        r"(?:around|approximately|about)?\s*(-?\d+(?:\.\d+)?)\s*(?:degrees?|°)",
        prompt.lower(),
    )
    return float(match.group(1)) if match else None


def relerr(target: float | None, generated: float | None) -> float | None:
    if target is None or generated is None:
        return None
    target_f = float(target)
    generated_f = float(generated)
    if not math.isfinite(target_f) or not math.isfinite(generated_f) or abs(target_f) <= EPS:
        return None
    return float(abs(generated_f - target_f) / (abs(target_f) + EPS))


def ratio(target: float | None, generated: float | None) -> float | None:
    if target is None or generated is None:
        return None
    target_f = float(target)
    generated_f = float(generated)
    if not math.isfinite(target_f) or not math.isfinite(generated_f) or abs(target_f) <= EPS:
        return None
    return float(generated_f / (target_f + EPS))


def finite_values(rows: list[dict[str, Any]], key: str) -> list[float]:
    vals = []
    for row in rows:
        value = row.get(key)
        if value is None:
            continue
        try:
            value_f = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value_f):
            vals.append(value_f)
    return vals


def summarize(values: list[float]) -> dict[str, float | None]:
    arr = np.asarray([v for v in values if math.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"mean": None, "median": None, "std": None, "min": None, "max": None, "p10": None, "p90": None}
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std(ddof=0)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "p10": float(np.percentile(arr, 10)),
        "p90": float(np.percentile(arr, 90)),
    }


def accuracy(rows: list[dict[str, Any]], key: str) -> float | None:
    vals = [row.get(key) for row in rows if row.get(key) not in ("", None)]
    if not vals:
        return None
    return float(np.mean([bool(v) for v in vals]))


def macro_f1(rows: list[dict[str, Any]], target_key: str, pred_key: str, labels: list[str]) -> float | None:
    f1s = []
    for label in labels:
        tp = sum(1 for row in rows if row.get(target_key) == label and row.get(pred_key) == label)
        fp = sum(1 for row in rows if row.get(target_key) != label and row.get(pred_key) == label)
        fn = sum(1 for row in rows if row.get(target_key) == label and row.get(pred_key) != label)
        denom = 2 * tp + fp + fn
        if denom > 0:
            f1s.append(2 * tp / denom)
    if not f1s:
        return None
    return float(np.mean(f1s))


def confusion_matrix(rows: list[dict[str, Any]], target_key: str, pred_key: str, labels: list[str]) -> list[list[int]]:
    matrix = [[0 for _ in labels] for _ in labels]
    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    for row in rows:
        target = row.get(target_key)
        pred = row.get(pred_key)
        if target not in label_to_idx or pred not in label_to_idx:
            continue
        matrix[label_to_idx[target]][label_to_idx[pred]] += 1
    return matrix


def write_confusion_csv(matrix: list[list[int]], labels: list[str], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["target\\pred", *labels])
        for label, row in zip(labels, matrix):
            writer.writerow([label, *row])


def resolve_target_instance(meta: dict[str, Any], source_label: dict[str, Any]) -> dict[str, Any] | None:
    instances = source_label.get("instances") or []
    if not instances:
        return None
    instance_ids = meta.get("instance_ids") or []
    if instance_ids:
        wanted = str(instance_ids[0])
        for inst in instances:
            if str(inst.get("instance_id")) == wanted:
                return inst
    return instances[0]


def compute_target_attrs(args: argparse.Namespace, meta: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    label_path = resolve_project_path(args.project_root, meta.get("source_patch_json"))
    if label_path is None or not label_path.exists():
        return None, "missing_source_label"
    source_label = load_json(label_path)
    image_path = resolve_label_image_path(label_path, source_label)
    gray = load_gray(image_path)
    if gray is None:
        return None, "missing_source_image"

    inst = resolve_target_instance(meta, source_label)
    if inst is None:
        return None, "missing_target_instance"
    polygon = (inst.get("roi") or {}).get("polygon") or []
    if len(polygon) < 3:
        return None, "missing_target_polygon"

    mask = polygon_mask(polygon, gray.shape[0], gray.shape[1])
    area = int(np.count_nonzero(mask))
    if area < args.min_mask_area:
        return None, "target_mask_too_small"
    attrs = compute_fracture_parameters(gray, mask)
    length = attrs.get("centerline_length_px")
    stored = inst.get("attrs") or {}
    return {
        "attrs": attrs,
        "area_px": area,
        "centerline_length_px": length,
        "component_count": mask_component_count(mask),
        "source_label": str(label_path),
        "source_image": str(image_path),
        "instance_id": inst.get("instance_id"),
        "stored_attrs": stored,
    }, None


def compute_generated_attrs(
    args: argparse.Namespace,
    pair_id: str,
    pseudo_label_obj: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    gen_path = resolve_generated_image(args, pair_id, pseudo_label_obj)
    if gen_path is None or not gen_path.exists():
        return None, "missing_generated_image"
    gray = load_gray(gen_path)
    if gray is None:
        return None, "unreadable_generated_image"

    pseudo = pseudo_label_obj.get("pseudo_label") or {}
    mask_rel = pseudo.get("mask_path")
    if not mask_rel:
        return None, "missing_mask_ref"
    mask_path = args.pseudo_root / mask_rel
    if not mask_path.exists():
        return None, "missing_mask"
    mask = load_mask(mask_path, size_hw=gray.shape[:2])
    area = int(np.count_nonzero(mask))
    if area < args.min_mask_area:
        return None, "generated_mask_too_small"

    attrs = compute_fracture_parameters(gray, mask)
    length = attrs.get("centerline_length_px")
    first_inst = (pseudo_label_obj.get("instances") or [{}])[0]
    stored = first_inst.get("attrs") or {}
    return {
        "attrs": attrs,
        "area_px": area,
        "centerline_length_px": length,
        "component_count": mask_component_count(mask),
        "generated_image": str(gen_path),
        "mask_path": str(mask_path),
        "stored_attrs": stored,
    }, None


def evaluate_sample(args: argparse.Namespace, pair_id: str) -> tuple[dict[str, Any] | None, str | None]:
    meta_path = args.data_root / "meta" / f"{pair_id}.json"
    if not meta_path.exists():
        return None, "missing_meta"
    meta = load_json(meta_path)

    pseudo_path = args.pseudo_root / "labels" / f"{pair_id}.json"
    if not pseudo_path.exists():
        return None, "missing_pseudo_label"
    pseudo_obj = load_json(pseudo_path)
    quality = pseudo_obj.get("quality") or {}
    quality_passed = bool(quality.get("passed", False))
    if args.require_quality_pass and not quality_passed:
        return None, "quality_failed"

    target, reason = compute_target_attrs(args, meta)
    if target is None:
        return None, reason
    generated, reason = compute_generated_attrs(args, pair_id, pseudo_obj)
    if generated is None:
        return None, reason

    target_attrs = target["attrs"]
    gen_attrs = generated["attrs"]
    prompt = meta.get("edit_prompt")
    target_angle = prompt_dip_angle_target(prompt)
    gen_angle = gen_attrs.get("fit_angle_deg")
    angle_error = angle_error_deg(target_angle, gen_angle)
    gen_angle_rounded_5 = round_angle_to_5_deg(gen_angle)
    angle_error_rounded_5 = angle_error_deg(target_angle, gen_angle_rounded_5)
    target_direction, target_direction_octant = prompt_direction_targets(prompt)
    gen_direction = gen_attrs.get("relative_dip_direction_deg")
    direction_error = direction_error_deg(target_direction, gen_direction)
    gen_direction_octant = direction_octant(gen_direction)
    target_aperture = target_attrs.get("fracture_aperture_px")
    gen_aperture = gen_attrs.get("fracture_aperture_px")
    target_aperture_bin = aperture_bin(target_aperture, args.aperture_bins)
    gen_aperture_bin = aperture_bin(gen_aperture, args.aperture_bins)

    target_length = target.get("centerline_length_px")
    gen_length = generated.get("centerline_length_px")
    target_area = target.get("area_px")
    gen_area = generated.get("area_px")

    target_continuity = target_attrs.get("continuity")
    gen_continuity = gen_attrs.get("continuity")
    row: dict[str, Any] = {
        "pair_id": pair_id,
        "target_angle_deg": target_angle,
        "gen_angle_deg": gen_angle,
        "angle_error_deg": angle_error,
        "gen_angle_rounded_5_deg": gen_angle_rounded_5,
        "angle_error_rounded_5_deg": angle_error_rounded_5,
        "angle_target_source": "prompt_numeric" if target_angle is not None else None,
        "target_direction_deg": target_direction,
        "gen_direction_deg": gen_direction,
        "direction_error_deg": direction_error,
        "target_direction_octant": target_direction_octant,
        "gen_direction_octant": gen_direction_octant,
        "direction_hit_22_5": direction_error <= 22.5 if direction_error is not None else None,
        "direction_octant_hit": (target_direction_octant == gen_direction_octant)
        if target_direction_octant is not None and gen_direction_octant is not None
        else None,
        "direction_target_source": "prompt_numeric" if target_direction is not None else None,
        "direction_octant_target_source": "prompt_compass" if target_direction_octant is not None else None,
        "edit_prompt": prompt,
        "target_area_px": target_area,
        "gen_area_px": gen_area,
        "area_relerr": relerr(target_area, gen_area),
        "target_centerline_length_px": target_length,
        "gen_centerline_length_px": gen_length,
        "length_relerr": relerr(target_length, gen_length),
        "length_ratio": ratio(target_length, gen_length),
        "target_aperture_px": target_aperture,
        "gen_aperture_px": gen_aperture,
        "target_aperture_bin": target_aperture_bin,
        "gen_aperture_bin": gen_aperture_bin,
        "aperture_hit": (target_aperture_bin == gen_aperture_bin)
        if target_aperture_bin is not None and gen_aperture_bin is not None
        else None,
        "aperture_relerr": relerr(target_aperture, gen_aperture),
        "target_continuity": target_continuity,
        "gen_continuity": gen_continuity,
        "continuity_hit": (target_continuity == gen_continuity)
        if target_continuity and gen_continuity
        else None,
        "quality_passed": quality_passed,
        "mask_area_px": generated.get("area_px"),
        "component_count": generated.get("component_count"),
        "target_component_count": target.get("component_count"),
        "target_attr_source": "recompute_label",
        "gen_attr_source": "recompute_pseudo_mask",
        "source_label": target.get("source_label"),
        "source_image": target.get("source_image"),
        "target_instance_id": target.get("instance_id"),
        "generated_image": generated.get("generated_image"),
        "pseudo_mask": generated.get("mask_path"),
        "stored_target_angle_deg": (target.get("stored_attrs") or {}).get("fit_angle_deg"),
        "stored_gen_angle_deg": (generated.get("stored_attrs") or {}).get("fit_angle_deg"),
    }
    for threshold in args.angle_thresholds:
        key = f"angle_hit_{int(threshold)}"
        row[key] = angle_error <= threshold if angle_error is not None else None
        rounded_key = f"angle_rounded_5_hit_{int(threshold)}"
        row[rounded_key] = (
            angle_error_rounded_5 <= threshold
            if angle_error_rounded_5 is not None
            else None
        )
    return row, None


def write_csv(rows: list[dict[str, Any]], path: Path, angle_thresholds: list[float]) -> None:
    angle_hit_fields = [f"angle_hit_{int(t)}" for t in angle_thresholds]
    rounded_angle_hit_fields = [f"angle_rounded_5_hit_{int(t)}" for t in angle_thresholds]
    fieldnames = [
        "pair_id",
        "target_angle_deg",
        "gen_angle_deg",
        "angle_error_deg",
        *angle_hit_fields,
        "gen_angle_rounded_5_deg",
        "angle_error_rounded_5_deg",
        *rounded_angle_hit_fields,
        "angle_target_source",
        "target_direction_deg",
        "gen_direction_deg",
        "direction_error_deg",
        "target_direction_octant",
        "gen_direction_octant",
        "direction_hit_22_5",
        "direction_octant_hit",
        "direction_target_source",
        "direction_octant_target_source",
        "edit_prompt",
        "target_area_px",
        "gen_area_px",
        "area_relerr",
        "target_centerline_length_px",
        "gen_centerline_length_px",
        "length_relerr",
        "length_ratio",
        "target_aperture_px",
        "gen_aperture_px",
        "target_aperture_bin",
        "gen_aperture_bin",
        "aperture_hit",
        "aperture_relerr",
        "target_continuity",
        "gen_continuity",
        "continuity_hit",
        "quality_passed",
        "mask_area_px",
        "component_count",
        "target_component_count",
        "target_attr_source",
        "gen_attr_source",
        "source_label",
        "source_image",
        "target_instance_id",
        "generated_image",
        "pseudo_mask",
        "stored_target_angle_deg",
        "stored_gen_angle_deg",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project_root", type=Path, default=Path("."))
    parser.add_argument("--data_root", type=Path, default=Path("dataset/voc_fracture_edited_pairs_lama_dilate5"))
    parser.add_argument("--split_file", type=Path, default=Path("splits/test.txt"))
    parser.add_argument("--pseudo_root", type=Path, required=True)
    parser.add_argument("--generated_image_dir", type=Path, required=True)
    parser.add_argument("--generated_pattern", default="output_{pair_id}.png")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--use_pseudo_keep", type=Path, default=None)
    parser.add_argument("--target_source", choices=["recompute_label", "recompute_label_then_prompt"], default="recompute_label")
    parser.add_argument("--match_mode", choices=["first"], default="first")
    parser.add_argument("--aperture_bins", type=float, nargs=2, default=[4.0, 10.0])
    parser.add_argument("--angle_thresholds", type=float, nargs="+", default=[10.0, 15.0, 20.0])
    parser.add_argument("--min_mask_area", type=int, default=24)
    parser.add_argument("--require_quality_pass", action="store_true")
    parser.add_argument("--max_samples", type=int, default=0)
    args = parser.parse_args()

    args.project_root = args.project_root.resolve()
    args.data_root = (args.project_root / args.data_root).resolve() if not args.data_root.is_absolute() else args.data_root
    args.split_file = args.split_file if args.split_file.is_absolute() else args.data_root / args.split_file
    args.pseudo_root = (args.project_root / args.pseudo_root).resolve() if not args.pseudo_root.is_absolute() else args.pseudo_root
    args.generated_image_dir = (
        (args.project_root / args.generated_image_dir).resolve()
        if not args.generated_image_dir.is_absolute()
        else args.generated_image_dir
    )
    args.output_dir = (args.project_root / args.output_dir).resolve() if not args.output_dir.is_absolute() else args.output_dir
    if args.use_pseudo_keep is not None and not args.use_pseudo_keep.is_absolute():
        args.use_pseudo_keep = (args.project_root / args.use_pseudo_keep).resolve()
    args.angle_thresholds = sorted(args.angle_thresholds)
    args.aperture_bins = sorted(args.aperture_bins)
    return args


def build_metrics(args: argparse.Namespace, rows: list[dict[str, Any]], sample_count: int, split_count: int, pseudo_keep_count: int | None, skipped: Counter) -> dict[str, Any]:
    angle_values = finite_values(rows, "angle_error_deg")
    rounded_angle_values = finite_values(rows, "angle_error_rounded_5_deg")
    direction_values = finite_values(rows, "direction_error_deg")
    aperture_relerr_values = finite_values(rows, "aperture_relerr")
    area_relerr_values = finite_values(rows, "area_relerr")
    length_relerr_values = finite_values(rows, "length_relerr")

    metrics: dict[str, Any] = {
        "angle_error": summarize(angle_values),
        "angle_mae": float(np.mean(angle_values)) if angle_values else None,
        "angle_median": float(np.median(angle_values)) if angle_values else None,
        "angle_rounded_5_error": summarize(rounded_angle_values),
        "angle_rounded_5_mae": float(np.mean(rounded_angle_values)) if rounded_angle_values else None,
        "angle_rounded_5_median": float(np.median(rounded_angle_values)) if rounded_angle_values else None,
        "direction_error": summarize(direction_values),
        "direction_mae": float(np.mean(direction_values)) if direction_values else None,
        "direction_median": float(np.median(direction_values)) if direction_values else None,
        "direction_acc_22_5": accuracy(rows, "direction_hit_22_5"),
        "direction_octant_acc": accuracy(rows, "direction_octant_hit"),
        "aperture_relerr": summarize(aperture_relerr_values),
        "aperture_relerr_mean": float(np.mean(aperture_relerr_values)) if aperture_relerr_values else None,
        "area_relerr": summarize(area_relerr_values),
        "length_relerr": summarize(length_relerr_values),
        "aperture_acc": accuracy(rows, "aperture_hit"),
        "continuity_acc": accuracy(rows, "continuity_hit"),
        "continuity_macro_f1": macro_f1(rows, "target_continuity", "gen_continuity", CONTINUITY_LABELS),
        "attr_valid_rate": float(len(rows) / max(sample_count, 1)),
    }
    for threshold in args.angle_thresholds:
        metrics[f"angle_acc_{int(threshold)}"] = accuracy(rows, f"angle_hit_{int(threshold)}")
        metrics[f"angle_rounded_5_acc_{int(threshold)}"] = accuracy(
            rows, f"angle_rounded_5_hit_{int(threshold)}"
        )

    counts = {
        "n_total_requested": int(sample_count),
        "n_evaluated": int(len(rows)),
        "n_angle": int(len(angle_values)),
        "n_angle_rounded_5": int(len(rounded_angle_values)),
        "n_direction": int(len(direction_values)),
        "n_direction_octant": int(
            sum(row.get("direction_octant_hit") is not None for row in rows)
        ),
        "n_aperture": int(len(aperture_relerr_values)),
        "n_area": int(len(area_relerr_values)),
        "n_length": int(len(length_relerr_values)),
        "n_continuity": int(sum(row.get("continuity_hit") is not None for row in rows)),
    }

    return {
        "metric": "attribute_consistency",
        "sample_count": int(sample_count),
        "split_count": int(split_count),
        "pseudo_keep_count": pseudo_keep_count,
        "evaluated_count": int(len(rows)),
        "metrics": metrics,
        "counts": counts,
        "skipped": dict(skipped),
        "settings": {
            "fracture_parameter_method": "analyze_pixel_fracture_parameters",
            "angle_target_parameter": "prompt dip-angle numeric value (validated as source apparent dip rounded to 5 degrees)",
            "angle_generated_parameter": "apparent_dip_px_deg",
            "direction_target_parameter": "prompt azimuth/dip-direction numeric value",
            "direction_generated_parameter": "relative_dip_direction_deg",
            "direction_octant_target": "prompt compass direction",
            "aperture_parameter": "normal_mean_width_px",
            "length_parameter": "fitted_curve_length_px",
            "target_source": args.target_source,
            "match_mode": args.match_mode,
            "aperture_bins": args.aperture_bins,
            "angle_thresholds": args.angle_thresholds,
            "min_mask_area": args.min_mask_area,
            "require_quality_pass": args.require_quality_pass,
            "generated_pattern": args.generated_pattern,
            "max_samples": args.max_samples,
        },
        "paths": {
            "data_root": str(args.data_root),
            "split_file": str(args.split_file),
            "pseudo_root": str(args.pseudo_root),
            "generated_image_dir": str(args.generated_image_dir),
            "use_pseudo_keep": str(args.use_pseudo_keep) if args.use_pseudo_keep else None,
            "per_sample_metrics": str(args.output_dir / "per_sample_metrics.csv"),
            "continuity_confusion": str(args.output_dir / "continuity_confusion.csv"),
        },
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    ids = read_ids(args.split_file)
    split_count = len(ids)
    pseudo_keep_count = None
    if args.use_pseudo_keep is not None:
        keep = set(read_ids(args.use_pseudo_keep))
        pseudo_keep_count = len(keep)
        ids = [sample_id for sample_id in ids if sample_id in keep]
    if args.max_samples:
        ids = ids[: args.max_samples]

    rows: list[dict[str, Any]] = []
    skipped: Counter = Counter()
    for pair_id in ids:
        row, reason = evaluate_sample(args, pair_id)
        if row is None:
            skipped[reason or "unknown"] += 1
            continue
        rows.append(row)

    write_csv(rows, args.output_dir / "per_sample_metrics.csv", args.angle_thresholds)
    continuity_matrix = confusion_matrix(rows, "target_continuity", "gen_continuity", CONTINUITY_LABELS)
    write_confusion_csv(continuity_matrix, CONTINUITY_LABELS, args.output_dir / "continuity_confusion.csv")
    legacy_resistivity_path = args.output_dir / "resistivity_confusion.csv"
    if legacy_resistivity_path.exists():
        legacy_resistivity_path.unlink()

    metrics = build_metrics(args, rows, sample_count=len(ids), split_count=split_count, pseudo_keep_count=pseudo_keep_count, skipped=skipped)
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
