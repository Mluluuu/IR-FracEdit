# IR-FracEdit reproducibility materials

This repository contains the reproducibility materials released with the
IR-FracEdit study: pseudo-label extraction, LLM-assisted attribute-instruction
generation, and instruction--attribute consistency evaluation.

## Included workflows

- `run_reproducibility_pseudo_labels.sh`: frozen paper configuration.
- `pipeline_core/scripts/build_path_connected_pseudo_labels.py`: color/Sato/Gabor response fusion, anchor extraction, minimum-cost paths, spline smoothing, and local-width reconstruction.
- `pipeline_core/scripts/generate_five_nomask_prompts_per_pair_llm.py`: five-candidate instruction generation and metadata-based validation.
- `evaluation/attribute_consistency/evaluate_attribute_consistency.py`: image-level attribute evaluation from generated images and pseudo masks.

Start with the [Chinese reproduction guide](docs/README_pseudo_labeling.md) or
the [English appendix](docs/SPE_J_Appendix_Reproducibility_PseudoLabels_and_Instructions.md).

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The recorded experiment environment used Python 3.10.20, PyTorch 2.6.0+cu124,
CUDA 12.4, Diffusers 0.37.1, OpenCV 4.13.0, and NumPy 1.26.4. The scripts in
this focused release do not require PyTorch or Diffusers unless the upstream
image-generation model is also executed.

## Data and credentials

Raw borehole-image data, model checkpoints, and generated datasets are not
included. Follow the documented directory schema when using authorized data.
API credentials must be supplied with `LLM_API_KEY`; never commit a real key.
`llm_api.example.json` contains non-secret fields only.

## Important interpretation

Pseudo-labels are outputs of a fixed post-processing protocol, not independent
pixel-level ground truth. Path completion can increase mask connectivity, so
continuity and structural scores characterize the full generation--extraction
pipeline.
