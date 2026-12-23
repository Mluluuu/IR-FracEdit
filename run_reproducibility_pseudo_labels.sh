#!/usr/bin/env bash
# Reproduce the pseudo-label configuration reported in the paper appendix.
# Required environment variables: DATA_DIR, GENERATED_DIR, OUTPUT_DIR.

set -euo pipefail

ROOT_PATH="${ROOT_PATH:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
PYTHON="${PYTHON:-python}"
: "${DATA_DIR:?Set DATA_DIR to the registered edit-pair dataset}"
: "${GENERATED_DIR:?Set GENERATED_DIR to the generated PNG directory}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR for pseudo-label outputs}"
SPLIT_FILE="${SPLIT_FILE:-splits/test.txt}"

"$PYTHON" "$ROOT_PATH/pipeline_core/scripts/build_path_connected_pseudo_labels.py" \
  --data_dir "$DATA_DIR" \
  --generated_dir "$GENERATED_DIR" \
  --output_dir "$OUTPUT_DIR" \
  --split_file "$SPLIT_FILE" \
  --anchor_probability 0.38 \
  --anchor_min_component_ratio 0.05 \
  --support_probability 0 \
  --support_corridor_radius 20 \
  --adaptive_length \
  --adaptive_support_levels "" \
  --adaptive_min_length_ratio 0.70 \
  --adaptive_max_area_expansion 1.8 \
  --adaptive_endpoint_extension \
  --endpoint_min_mean_probability 0.12 \
  --endpoint_min_distance 16 \
  --endpoint_max_turn_deg 65 \
  --thin_trace \
  --thin_width_threshold 4 \
  --thin_min_length_ratio 0.75 \
  --color_weight 0.40 \
  --sato_weight 0.40 \
  --gabor_weight 0.20 \
  --orientations 12 \
  --spline_smoothing 0.25 \
  --max_radius 6
