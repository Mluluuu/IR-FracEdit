# Appendix S. Reproducibility Details for Pseudo-Label Construction and Instruction Generation

This appendix provides the implementation details required to reproduce the
pseudo-label extraction, image generation, instruction generation, and
instruction--attribute consistency checks used in this study. Unless otherwise
specified, all images were resized to \(256\times256\) pixels and all spatial
operations were restricted to the prescribed region of interest (ROI).

## S1. Overview of the reproducible pipeline

For each editing sample, the pipeline consists of the following stages:

1. A LaMa-filled source background, a text instruction, and an ROI are prepared
   from an instance-level fracture record.
2. A conditional diffusion model generates an edited image that is registered
   with the source background.
3. The source--generated difference, Sato dark-ridge response, and
   multi-orientation Gabor response are computed inside the ROI.
4. The responses are robustly normalized and fused into a soft fracture
   probability map.
5. High-confidence response fragments are selected as anchors.
6. Isolated anchors are connected by an 8-neighbor minimum-cost path search.
7. The connected centerline is smoothed and converted into an instance mask by
   local, aperture-aware width reconstruction.
8. The resulting pseudo-label is used for subsequent attribute, geometric, and
   downstream-task evaluations.

The pseudo-label extractor is a fixed post-processing protocol, rather than an
independent pixel-level ground-truth annotator. In particular, path completion
provides a spatially complete instance support, while the original fused
response values inside that support are retained for response-based analysis.
Thus, path completion does not directly assign a high response to a newly
connected pixel.

## S2. Response fusion

Let \(R_c\), \(R_s\), and \(R_g\) denote the robust-normalized color-difference,
Sato, and Gabor responses, respectively. The fused probability is

\[
P(p)=\frac{\lambda_cR_c(p)+\lambda_sR_s(p)+\lambda_gR_g(p)
 +\lambda_a\sqrt{R_c(p)\max\{R_s(p),R_g(p)\}}}
 {\lambda_c+\lambda_s+\lambda_g+\lambda_a},
\]

where the fixed agreement weight is \(\lambda_a=0.15\). The production
configuration uses

\[
\lambda_c=0.40,\qquad \lambda_s=0.40,\qquad \lambda_g=0.20.
\]

The response-fusion sensitivity experiment varies only
\((\lambda_c,\lambda_s,\lambda_g)\), while keeping \(\lambda_a\), the ROI,
anchor parameters, path constraints, smoothing, and width reconstruction
unchanged. The evaluated sensitivity settings are listed below.

| Setting | \(\lambda_c\) | \(\lambda_s\) | \(\lambda_g\) |
|---|---:|---:|---:|
| Default production setting | 0.40 | 0.40 | 0.20 |
| Selected sensitivity setting | 0.333 | 0.333 | 0.334 |
| Color-Dominant | 0.60 | 0.20 | 0.20 |
| Sato-Dominant | 0.20 | 0.60 | 0.20 |
| Gabor-Dominant | 0.20 | 0.20 | 0.60 |
| Without-Gabor | 0.50 | 0.50 | 0.00 |
| Without-Sato | 0.50 | 0.00 | 0.50 |
| Without-Color | 0.00 | 0.50 | 0.50 |

### S2.1. Robust normalization

Each response is normalized independently within the valid ROI. The positive
response values are used to calculate the 20th and 99th percentiles,
\(q_{20}\) and \(q_{99}\). The normalized response is

\[
R(x)=\operatorname{clip}\left(\frac{x-q_{20}}
 {\max(q_{99}-q_{20},10^{-6})},0,1\right).
\]

Pixels outside the valid processing region are set to zero. The fused
probability is then smoothed using a Gaussian filter with \(\sigma=0.8\).

### S2.2. Color-difference response

The source and generated images are converted to the CIELAB color space. The
absolute channel differences are fused as

\[
D=0.45|\Delta L|+0.20|\Delta a|+0.20|\Delta b|
 +0.15\max\{R_L,R_a,R_b\},
\]

where \(R_L\), \(R_a\), and \(R_b\) are the robust-normalized responses of the
three individual Lab channels. The resulting difference response is smoothed
with a \(3\times3\) Gaussian filter before robust normalization.

### S2.3. Sato response

The Sato dark-ridge filter is evaluated at four scales:

\[
\sigma_s\in\{1,2,3,4\}\text{ pixels}.
\]

The multi-scale response is fused before robust normalization. The filter is
applied to the generated grayscale image and is restricted to the ROI.

### S2.4. Gabor response

The Gabor response uses 12 uniformly spaced orientations in the interval
\([0,\pi)\). For each orientation, the following three scale--wavelength
combinations are evaluated:

\[
(\sigma,\lambda)\in\{(1.5,4),(2.5,7),(3.5,10)\}.
\]

Each kernel has size \(15\times15\), aspect ratio \(\gamma=0.5\), and zero
phase. The filtered responses are mean-centered, converted to absolute
responses, and combined by taking the maximum over orientations and scales.

## S3. Anchor extraction and thresholding

The RGB/Lab-difference response is used to obtain high-confidence fracture
anchors. The threshold is selected from the positive difference values using
the 85th percentile, subject to a minimum threshold of 8 intensity units:

\[

T=\max\left(\operatorname{percentile}_{85}(D^+),8\right).
\]

The thresholded difference map is post-processed with the following fixed
parameters:

| Operation | Value |
|---|---:|
| Percentile threshold | 85th percentile |
| Minimum threshold | 8 |
| Minimum connected-component area | 24 pixels |
| Minimum area ratio | 0.002 |
| Closing kernel | \(9\times9\) elliptical kernel |
| Opening kernel | none |
| Maximum retained components | 2 |
| Edge smoothing | enabled |
| Weak-response recovery ratio | 0.65 of the selected threshold |
| Weak-response recovery kernel | \(7\times7\) |
| Initial thin-mask radius | 2 pixels |
| Maximum anchor radius | 6 pixels |

The resulting anchor map is intersected with the fused probability condition
\(P\geq0.38\). Anchor components smaller than 5% of the largest retained
component are removed. A \(3\times3\) elliptical opening is then applied to the
selected anchor map.

## S4. Minimum-cost path connection

The path search is performed only inside the ROI. For a pixel \(p\), the local
cost is

\[
c(p)=0.04+4(1-P(p))^2.
\]

Consequently, pixels with stronger fused fracture evidence have lower cost.
For two neighboring pixels \(p_i\) and \(p_{i+1}\), the transition cost is

\[
\Delta C(p_i,p_{i+1})=
d(p_i,p_{i+1})\frac{c(p_i)+c(p_{i+1})}{2},
\]

where \(d=1\) for horizontal or vertical neighbors and
\(d=\sqrt{2}\) for diagonal neighbors. The path is found using Dijkstra's
algorithm on the 8-neighbor grid.

Anchor components are connected from the closest compatible endpoints. The
following acceptance constraints are applied:

| Constraint | Value |
|---|---:|
| Search neighborhood | 8-connected grid |
| Support corridor radius | 20 pixels |
| Anchor probability threshold | 0.38 |
| Minimum mean probability for endpoint extension | 0.12 |
| Minimum endpoint distance | 16 pixels |
| Maximum endpoint turning angle | \(65^\circ\) |
| Minimum adaptive length ratio | 0.70 |
| Maximum adaptive area expansion | 1.8 |
| Thin-width threshold | 4 pixels |
| Thin-trace minimum length ratio | 0.75 |

The support probability is set to zero in the production configuration; the
20-pixel corridor is retained as the geometric search region. The path itself
must still satisfy the probability, endpoint, turning-angle, and length
constraints. Thus, the algorithm does not connect arbitrary anchor fragments
through the entire background.

## S5. Smoothing and width reconstruction

The discrete path is parameterized by a cubic B-spline. The spline smoothing
parameter is \(s=0.25n\), where \(n\) is the number of path points. The spline
is sampled at a density proportional to the path length and rasterized as a
one-pixel centerline.

The final mask width is not assigned from the requested aperture class over
the complete path. Instead, the Euclidean distance transform is computed on
the anchor mask. Positive distance values on the anchor skeleton are used to
estimate a local radius. The radius is rounded and clipped to

\[
r\in[2,6]\text{ pixels}.
\]

The connected centerline is reconstructed pixel by pixel with circular
structuring elements of radius \(r\), followed by a \(7\times7\) elliptical
closing operation. The mask is then smoothed with a \(5\times5\) Gaussian
filter and binarized at intensity 127. The final mask is intersected with the
ROI. This operation is therefore an anchor-supported local-width
reconstruction, not an unconditional dilation by the target aperture.

## S6. Image generation settings

The generation process uses the same registered source background, text
instruction, and ROI for the compared methods. All generated images are
256×256 pixels, generated offline with batch size 1, FP16 inference, and seed
2026.

### S6.1. IR-FracEdit

The proposed model uses the trained ControlNet-XS adapter and the checkpoint
used in the main experiment. The recorded inference settings are:

| Parameter | Value |
|---|---|
| Resolution | \(256\times256\) |
| Denoising steps | 20 |
| Precision | FP16 |
| Batch size | 1 |
| Random seed | 2026 |
| Spatial condition | Bounding-box ROI control |
| Output | Generated PNG image only |

The inference command is:

The following command is the recorded command from the full experiment
environment. The `instruct_pix2pix/` implementation and the referenced model
checkpoints are not included in this focused reproducibility repository, so
this command is a provenance record and is not directly runnable here.

```bash
python instruct_pix2pix/inference_mask_control.py \
  --model_dir runs/instruct_pix2pix/run_nomask_instances_filtered \
  --pretrained_unet_path runs/instruct_pix2pix/run_nomask_instances_filtered/checkpoint-4000/unet \
  --controlnet_adapter_path runs/instruct_pix2pix/pix2pix_ctrl_adapter_init \
  --controlnet_path runs/instruct_pix2pix/run_bbox_controlnet_instances_filtered_joint/checkpoint-8000/unet_controlnet_xs \
  --data_dir dataset/downstream_generation_inputs_lama \
  --split_file splits/downstream_generation_source.txt \
  --output_dir runs/downstream_generation_v2/ours_filtered_joint_checkpoint-8000/generated \
  --num_inference_steps 20 --resolution 256 \
  --control_mask_type bbox --save_mode output --seed 2026
```

### S6.2. SD-Inpaint baseline

SD-Inpaint uses the local Stable Diffusion Inpainting base model and the
fine-tuned U-Net checkpoint. Its recorded settings are:

| Parameter | Value |
|---|---|
| Base model | `models/pretrained/stable-diffusion-inpainting` |
| Fine-tuned U-Net | `runs/sd_inpaint/instances_analyzed_filtered_pretrained/checkpoint-6000/unet` |
| Resolution | \(256\times256\) |
| Denoising steps | 20 |
| Guidance scale | 7.5 |
| Strength | 1.0 |
| Precision variant | FP16 |
| Batch size | 1 |
| Bbox padding | 0 pixels |
| Random seed | 2026 |

## S7. LLM-based instruction generation

The attribute-conditioned instructions are generated from the instance
metadata before image generation. The current configuration records the model
identifier `moonshot-v1-8k`, accessed through a Chat-Completions-compatible API.
The provider-side dated revision was not stored in the experiment metadata;
therefore, the reproducibility record reports the model identifier exactly as
used rather than assigning an unverified release date or revision.

| Parameter | Value |
|---|---|
| Model identifier | `moonshot-v1-8k` |
| API interface | Chat-Completions-compatible endpoint |
| Temperature | 0.2 |
| Prompts per sample | 5 English prompts |
| Prompt format | One-line, no ROI/mask wording |
| Maximum CLIP length | 77 tokens |
| Selection seed | 42 |
| Maximum outer retries | 3 |
| Template fallback | Enabled when all retries fail |

The prompt generator requests five candidate instructions for each sample.
The selected instruction is randomly chosen from the validated candidates with
selection seed 42. API credentials are read from a local configuration or
environment variables and are not part of the reproducibility record.

## S8. Instruction--attribute consistency verification

The verification procedure has two distinct levels and they should not be
conflated.

### S8.1. Text-level verification before generation

Each generated instruction is compared with the source instance metadata. The
automatic validator checks:

1. the number of described fractures;
2. whether only metadata-supported attributes are used;
3. the semantic consistency of aperture, dip class, dip direction, and
   continuity;
4. the consistency of numerical dip values after rounding to the nearest 5°;
5. the use of complete direction names rather than compass abbreviations;
6. the absence of forbidden spatial terms, including `mask`, `ROI`, `marked
   region`, and equivalent expressions;
7. the absence of forbidden electrical-property terms, including
   conductivity and resistivity;
8. the absence of contradictory or duplicated attribute statements; and
9. compliance with the 77-token CLIP limit.

Invalid responses are returned to the retry loop with validation feedback. If
all configured retries fail and fallback is enabled, a deterministic template
prompt constructed from the metadata is used. Existing prompts can be audited
without making an API call by running the generator in validation-only mode.

### S8.2. Image-level verification after generation

Text-level validation only establishes that the instruction faithfully
describes the intended metadata. It does not establish that the generated
image satisfies the instruction. Image-level instruction--attribute
consistency is evaluated separately by applying the fixed pseudo-label
extraction protocol to the generated image and recomputing apparent aperture,
dip, dip direction, and continuity from the extracted fracture structure.
The recomputed values are compared with the reference attributes used to form
the instruction. The evaluation reports attribute errors or classification
accuracies, while the pseudo-label process indicators are reported separately.

## S9. Reproducibility and interpretation notes

The pseudo-label process is deterministic once the generated image and source
background are fixed; no random sampling is used during response fusion,
anchor extraction, path search, or mask reconstruction. The only stochastic
controls in the upstream pipeline are the fixed generation seed (2026) and the
prompt selection seed (42).

The resulting continuity and structural metrics should be interpreted as
properties of the complete generation--extraction pipeline. They are not
independent pixel-level ground-truth measurements of the generated image.
Minimum-cost path completion is necessary to represent one physical fracture
as one complete instance mask, as in manual instance annotation, but it can
still produce an erroneous bridge in ambiguous background texture. The
probability threshold, endpoint constraints, turning-angle limit, length
constraints, local width reconstruction, sensitivity analysis, and qualitative
failure-case inspection are therefore used to characterize and limit this
failure mode.

The software environment recorded for the main experiments is Python 3.10.20,
PyTorch 2.6.0+cu124, CUDA 12.4, Diffusers 0.37.1, OpenCV 4.13.0, and NumPy
1.26.4. API keys and other credentials must be supplied through environment
variables or a private local configuration and must not be included in a paper
supplement or public repository.

## S10. Reproduction commands and outputs

This section provides the public entry points for reproducing the fixed
pseudo-label and instruction-generation configurations described above.

### S10.1. Pseudo-label extraction

The production entry point is
`pipeline_core/scripts/build_path_connected_pseudo_labels.py`. To avoid
confusing historical script defaults with the configuration used in the
paper, run it through the fixed-configuration wrapper:

```bash
export DATA_DIR=dataset/voc_fracture_instances_analyzed_filtered_edited_pairs_lama
export GENERATED_DIR=runs/instruct_pix2pix/<run>/generated
export OUTPUT_DIR=dataset/pseudo_labels_<run>
export SPLIT_FILE=splits/test.txt
export PYTHON=python
bash run_reproducibility_pseudo_labels.sh
```

The wrapper fixes the fusion weights to `(0.40, 0.40, 0.20)`, the agreement
term to `0.15`, Sato scales to `1/2/3/4` pixels, Gabor to 12 orientations and
three scales, the anchor probability threshold to `0.38`, the path search to
8-neighbor Dijkstra, spline smoothing to `0.25`, and the local radius range to
`2--6` pixels. The actual runtime parameters are recorded in
`build_summary.json`.

The output directory contains `probability/`, `anchors/`, `paths/`, `masks/`,
`qc_overlay/`, `labels/`, `pseudo_index.json`, and `build_summary.json`.
These files allow the soft responses, anchors, connecting paths, quality
control overlays, and final masks to be inspected stage by stage.

### S10.2. Attribute-conditioned instruction generation

Instructions are generated with
`pipeline_core/scripts/generate_five_nomask_prompts_per_pair_llm.py`.
The public repository does not store API keys; provide credentials through
environment variables:

```bash
export LLM_API_KEY='<your-key>'
export LLM_API_BASE='https://api.moonshot.cn/v1'
export LLM_MODEL='moonshot-v1-8k'

python pipeline_core/scripts/generate_five_nomask_prompts_per_pair_llm.py \
  --dataset-root dataset/voc_fracture_edited_pairs_lama_dilate5 \
  --temperature 0.2 \
  --max-retries 3 \
  --selection-seed 42
```

For each sample, the script requests five English candidate prompts and
validates fracture count, supported attributes, aperture/dip/direction/
continuity semantics, numerical angles, complete direction names, forbidden
ROI/mask and electrical-property wording, and the 77-token CLIP limit. Failed
responses are retried with validation feedback. If all retries fail, the
script uses a deterministic template fallback when enabled. The final
candidate is selected with `selection-seed=42`.

Existing prompts can be audited without an API call:

```bash
python pipeline_core/scripts/generate_five_nomask_prompts_per_pair_llm.py \
  --dataset-root dataset/voc_fracture_edited_pairs_lama_dilate5 \
  --validate-only
```

The validation summary is written to
`prompt_5_nomask_validation_summary.json` in the dataset directory. Text-level
validation only establishes that the prompt is faithful to the metadata; the
generated image must be evaluated separately with the image-level procedure
in S8.2. For example:

```bash
python evaluation/attribute_consistency/evaluate_attribute_consistency.py \
  --data_root "$DATA_DIR" \
  --split_file "$SPLIT_FILE" \
  --pseudo_root "$OUTPUT_DIR" \
  --generated_image_dir "$GENERATED_DIR" \
  --output_dir runs/evaluation/attribute_consistency/<run> \
  --target_source recompute_label \
  --aperture_bins 4 10
```

### S10.3. Security and data handling

- Do not commit `llm_api.json`, API keys, restricted borehole-image data, or any
  other credentials.
- `llm_api.example.json` is illustrative only and must contain no sensitive
  values. Environment variables are preferred for real API calls.
- Pseudo-labels are outputs of a fixed post-processing protocol, not
  independent manual pixel-level ground truth. Path completion can increase
  mask connectivity; continuity results should therefore be interpreted as
  measurements of the complete generation--extraction pipeline.
