# 属性一致性评价

该目录用于评价生成裂缝与目标真实裂缝实例在可测量属性上的一致性。

评价脚本不直接使用 JSON 中已有的旧 `attrs` 字段作为主口径，而是统一调用：

```python
pipeline_core.utils.fracture_attrs
```

真实属性由真实图像灰度图和真实 polygon mask 重算，生成属性由生成图像灰度图和伪 mask 重算，保证两边计算方法一致。

## 快速测试

```bash
/home/kangmenglu/miniconda3/envs/instructIE/bin/python \
  evaluation/attribute_consistency/evaluate_attribute_consistency.py \
  --data_root dataset/voc_fracture_edited_pairs_lama_dilate5 \
  --split_file splits/test.txt \
  --pseudo_root dataset/pseudo_labels_bbox_checkpoint-8000 \
  --generated_image_dir runs/instruct_pix2pix/run_bbox_controlnet/logs/output_checkpoint-8000 \
  --output_dir runs/evaluation/attribute_consistency/smoke \
  --target_source recompute_label \
  --max_samples 8
```

## 完整评价

```bash
/home/kangmenglu/miniconda3/envs/instructIE/bin/python \
  evaluation/attribute_consistency/evaluate_attribute_consistency.py \
  --data_root dataset/voc_fracture_edited_pairs_lama_dilate5 \
  --split_file splits/test.txt \
  --pseudo_root dataset/pseudo_labels_bbox_checkpoint-8000 \
  --generated_image_dir runs/instruct_pix2pix/run_bbox_controlnet/logs/output_checkpoint-8000 \
  --output_dir runs/evaluation/attribute_consistency/bbox_checkpoint-8000 \
  --target_source recompute_label
```

## 筛选后样本评价

```bash
/home/kangmenglu/miniconda3/envs/instructIE/bin/python \
  evaluation/attribute_consistency/evaluate_attribute_consistency.py \
  --data_root dataset/voc_fracture_edited_pairs_lama_dilate5 \
  --split_file splits/test.txt \
  --pseudo_root dataset/pseudo_labels_bbox_checkpoint-8000 \
  --generated_image_dir runs/instruct_pix2pix/run_bbox_controlnet/logs/output_checkpoint-8000 \
  --output_dir runs/evaluation/attribute_consistency/bbox_checkpoint-8000_keep \
  --target_source recompute_label \
  --use_pseudo_keep dataset/pseudo_labels_bbox_checkpoint-8000/splits/pseudo_keep.txt
```

如需只统计伪标签 JSON 中 `quality.passed=true` 的样本，可增加：

```text
--require_quality_pass
```

## 输出

- `metrics.json`：汇总指标、有效样本数、跳过原因、参数；
- `per_sample_metrics.csv`：逐样本目标属性、生成属性、误差和命中情况；
- `continuity_confusion.csv`：连续性混淆矩阵；

主要指标：

| 指标 | 趋势 | 含义 |
|---|---:|---|
| `angle_mae` | ↓ | prompt 明确给出 dip-angle 数值时，与生成像素表观倾角的误差均值 |
| `angle_acc_15` | ↑ | 倾角误差不超过 15 度的比例 |
| `angle_rounded_5_mae` | ↓ | 生成像素表观倾角取整到最近 5° 后与 prompt 数值的误差均值 |
| `direction_mae` | ↓ | prompt 明确给出 azimuth/dip-direction 数值时的 360° 环形绝对误差均值 |
| `direction_acc_22_5` | ↑ | 倾向误差不超过 22.5° 的比例 |
| `direction_octant_acc` | ↑ | prompt 方位词与生成倾向的 N/NE/E/SE/S/SW/W/NW 八方位一致率 |
| `aperture_relerr_mean` | ↓ | 中心线法向平均宽度（`normal_mean_width_px`）相对误差均值 |
| `aperture_acc` | ↑ | 宽度等级一致率（默认 `<4`、`4-<10`、`>=10` px） |
| `continuity_acc` | ↑ | 连续/不连续二分类一致率 |
| `attr_valid_rate` | ↑ | 有效评价样本比例 |
