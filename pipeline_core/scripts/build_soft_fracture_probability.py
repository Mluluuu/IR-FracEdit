#!/usr/bin/env python3
"""Build soft fracture probability maps without early binary thresholding."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from build_pseudo_labels_from_generated import (
    build_bbox_union,
    dark_ridge_response,
    find_generated_image,
    iter_pair_ids,
    lab_absdiff,
    load_bgr,
    read_json,
    resolve_path,
    write_json,
)


def robust_probability(response: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Map a response to [0, 1] using robust background/high-response anchors."""
    values = response[region > 0].astype(np.float32)
    positive = values[values > 0]
    if positive.size == 0:
        return np.zeros(response.shape, dtype=np.float32)
    low = float(np.percentile(positive, 20.0))
    high = float(np.percentile(positive, 99.0))
    scale = max(high - low, 1e-6)
    probability = np.clip((response.astype(np.float32) - low) / scale, 0.0, 1.0)
    probability[region == 0] = 0.0
    return probability


def color_difference_response(
    source: np.ndarray,
    generated: np.ndarray,
    region: np.ndarray,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a scalar color-change response and an RGB diagnostic preview."""
    source_lab = cv2.cvtColor(source, cv2.COLOR_BGR2LAB).astype(np.float32)
    generated_lab = cv2.cvtColor(generated, cv2.COLOR_BGR2LAB).astype(np.float32)
    channels = np.abs(generated_lab - source_lab)
    if mode == "weighted_lab":
        response = 0.45 * channels[:, :, 0] + 0.30 * channels[:, :, 1] + 0.25 * channels[:, :, 2]
    elif mode == "deltae":
        response = np.sqrt(np.sum(channels * channels, axis=2))
    elif mode == "channel_fusion":
        channel_probabilities = [
            robust_probability(channels[:, :, index], region) for index in range(3)
        ]
        # Retain a response that is weak globally but clear in one Lab channel.
        stacked = np.stack(channel_probabilities, axis=2)
        response = 255.0 * (
            0.45 * stacked[:, :, 0]
            + 0.20 * stacked[:, :, 1]
            + 0.20 * stacked[:, :, 2]
            + 0.15 * np.max(stacked, axis=2)
        )
    else:
        raise ValueError(f"Unknown difference mode: {mode}")
    response = cv2.GaussianBlur(response.astype(np.float32), (3, 3), 0)
    response[region == 0] = 0.0
    preview_channels = []
    for index in range(3):
        preview_channels.append(
            np.round(robust_probability(channels[:, :, index], region) * 255.0).astype(np.uint8)
        )
    # Display Lab channel evidence as RGB: R=L, G=a, B=b.
    preview = cv2.merge((preview_channels[2], preview_channels[1], preview_channels[0]))
    return response, preview


def fuse_soft_evidence(
    gray_probability: np.ndarray,
    line_probability: np.ndarray,
    gray_weight: float,
    line_weight: float,
    interaction_weight: float,
    region: np.ndarray,
) -> np.ndarray:
    """Arithmetic fusion keeps weak evidence; interaction rewards agreement."""
    total = max(gray_weight + line_weight + interaction_weight, 1e-6)
    agreement = np.sqrt(np.maximum(gray_probability * line_probability, 0.0))
    probability = (
        gray_weight * gray_probability
        + line_weight * line_probability
        + interaction_weight * agreement
    ) / total
    probability = cv2.GaussianBlur(probability.astype(np.float32), (0, 0), 0.8)
    probability = np.clip(probability, 0.0, 1.0)
    probability[region == 0] = 0.0
    return probability


def save_probability_outputs(
    probability: np.ndarray,
    generated: np.ndarray,
    pair_id: str,
    output_dir: Path,
    color_difference: np.ndarray,
) -> dict[str, str]:
    npy_rel = Path("probability_npy") / f"{pair_id}_prob.npy"
    png_rel = Path("probability_u16") / f"{pair_id}_prob.png"
    heat_rel = Path("probability_heatmap") / f"{pair_id}_heat.png"
    overlay_rel = Path("qc_soft_overlay") / f"{pair_id}_soft_overlay.png"
    difference_rel = Path("color_difference") / f"{pair_id}_lab_channels.png"
    for rel in (npy_rel, png_rel, heat_rel, overlay_rel, difference_rel):
        (output_dir / rel).parent.mkdir(parents=True, exist_ok=True)

    np.save(output_dir / npy_rel, probability.astype(np.float32), allow_pickle=False)
    cv2.imwrite(str(output_dir / png_rel), np.round(probability * 65535.0).astype(np.uint16))
    heat = cv2.applyColorMap(np.round(probability * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
    cv2.imwrite(str(output_dir / heat_rel), heat)

    alpha = (0.65 * probability)[..., None]
    overlay = np.round(generated * (1.0 - alpha) + heat * alpha).astype(np.uint8)
    cv2.imwrite(str(output_dir / overlay_rel), overlay)
    cv2.imwrite(str(output_dir / difference_rel), color_difference)
    return {
        "probability_npy": str(npy_rel),
        "probability_u16": str(png_rel),
        "probability_heatmap": str(heat_rel),
        "qc_soft_overlay": str(overlay_rel),
        "color_difference": str(difference_rel),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--generated_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--split_file", default=None)
    parser.add_argument("--generated_pattern", default="output_{pair_id}.png")
    parser.add_argument("--line_filter", choices=("frangi", "sato"), default="sato")
    parser.add_argument(
        "--difference_mode",
        choices=("weighted_lab", "deltae", "channel_fusion"),
        default="channel_fusion",
    )
    parser.add_argument("--line_sigmas", default="1,2,3,4")
    parser.add_argument("--gray_weight", type=float, default=0.45)
    parser.add_argument("--line_weight", type=float, default=0.40)
    parser.add_argument("--interaction_weight", type=float, default=0.15)
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()

    pair_ids = iter_pair_ids(args.data_dir, args.split_file)
    if args.max_samples is not None:
        pair_ids = pair_ids[: args.max_samples]
    sigmas = [float(value) for value in args.line_sigmas.split(",") if value.strip()]
    records = []
    for pair_id in pair_ids:
        meta_path = args.data_dir / "meta" / f"{pair_id}.json"
        generated_path = find_generated_image(args.generated_dir, pair_id, args.generated_pattern)
        if not meta_path.is_file() or generated_path is None:
            print(f"{pair_id}\tskipped_missing_input")
            continue
        meta = read_json(meta_path)
        source_path = resolve_path(args.data_dir, meta.get("input_image"))
        if source_path is None or not source_path.is_file():
            print(f"{pair_id}\tskipped_missing_source")
            continue

        generated = load_bgr(generated_path)
        height, width = generated.shape[:2]
        source_original = load_bgr(source_path)
        oh, ow = source_original.shape[:2]
        source = cv2.resize(source_original, (width, height), interpolation=cv2.INTER_LINEAR)
        bbox_mask, _ = build_bbox_union(meta, height, width, width / float(ow), height / float(oh))
        gray_response, color_difference = color_difference_response(
            source, generated, bbox_mask, args.difference_mode
        )
        line_response = dark_ridge_response(generated, bbox_mask, args.line_filter, sigmas)
        gray_probability = robust_probability(gray_response, bbox_mask)
        line_probability = robust_probability(line_response, bbox_mask)
        probability = fuse_soft_evidence(
            gray_probability,
            line_probability,
            args.gray_weight,
            args.line_weight,
            args.interaction_weight,
            bbox_mask,
        )
        paths = save_probability_outputs(
            probability, generated, pair_id, args.output_dir, color_difference
        )
        inside = probability[bbox_mask > 0]
        records.append(
            {
                "pair_id": pair_id,
                "generated_image": str(generated_path),
                "source_meta": str(meta_path),
                "method": "soft_lab_difference_dark_ridge_fusion",
                "difference_mode": args.difference_mode,
                "line_filter": args.line_filter,
                "line_sigmas": sigmas,
                "weights": {
                    "gray": args.gray_weight,
                    "line": args.line_weight,
                    "interaction": args.interaction_weight,
                },
                "probability_stats": {
                    "mean": float(inside.mean()) if inside.size else 0.0,
                    "p50": float(np.percentile(inside, 50)) if inside.size else 0.0,
                    "p90": float(np.percentile(inside, 90)) if inside.size else 0.0,
                    "p99": float(np.percentile(inside, 99)) if inside.size else 0.0,
                    "max": float(inside.max()) if inside.size else 0.0,
                },
                **paths,
            }
        )
        print(f"{pair_id}\twritten")

    write_json(args.output_dir / "soft_index.json", records)
    write_json(
        args.output_dir / "build_summary.json",
        {
            "status": "ok",
            "sample_count": len(pair_ids),
            "written_count": len(records),
            "binary_threshold_applied": False,
            "args": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
        },
    )
    print(json.dumps({"written": len(records), "output_dir": str(args.output_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
