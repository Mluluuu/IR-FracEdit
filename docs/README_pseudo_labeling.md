# 伪标签与属性指令复现指南

本文档给出论文正式配置的公开入口。完整公式、参数定义和局限性见
[`SPE_J_附录_伪标签与指令生成可复现性说明.md`](SPE_J_附录_伪标签与指令生成可复现性说明.md)，
英文版见 [`SPE_J_Appendix_Reproducibility_PseudoLabels_and_Instructions.md`](SPE_J_Appendix_Reproducibility_PseudoLabels_and_Instructions.md)。

## 1. 伪标签提取

正式入口为 `pipeline_core/scripts/build_path_connected_pseudo_labels.py`。为避免脚本的历史默认值与论文配置混淆，建议通过固定参数包装脚本运行：

```bash
export DATA_DIR=dataset/voc_fracture_instances_analyzed_filtered_edited_pairs_lama
export GENERATED_DIR=runs/instruct_pix2pix/<run>/generated
export OUTPUT_DIR=dataset/pseudo_labels_<run>
export SPLIT_FILE=splits/test.txt
export PYTHON=python
bash run_reproducibility_pseudo_labels.sh
```

固定配置包括：融合权重 `(0.40, 0.40, 0.20)`、agreement 项 `0.15`、Sato 尺度 `1/2/3/4 px`、12 个方向的三尺度 Gabor、anchor 概率阈值 `0.38`、8 邻域 Dijkstra、样条平滑系数 `0.25` 以及 `2--6 px` 的局部半径约束。实际运行参数会写入 `build_summary.json`。

输出目录包含 `probability/`、`anchors/`、`paths/`、`masks/`、`qc_overlay/`、`labels/`、`pseudo_index.json` 和 `build_summary.json`，可用于逐阶段核查软响应、anchor、连接路径和最终 mask。

## 2. 属性指令生成

脚本为 `pipeline_core/scripts/generate_five_nomask_prompts_per_pair_llm.py`。公开仓库不保存 API key，凭据应通过环境变量提供：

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

脚本每个样本请求 5 条英文候选指令，逐条检查裂缝数量、允许属性、开度/倾角/倾向/连续性语义、数值角度、完整方向词、禁用的 ROI/mask 和电性词汇，以及 CLIP 77-token 限制。失败响应携带验证反馈重试；全部失败时默认使用确定性模板。最终候选按 `selection-seed=42` 选择。

已有指令可在不访问 API 的情况下审计：

```bash
python pipeline_core/scripts/generate_five_nomask_prompts_per_pair_llm.py \
  --dataset-root dataset/voc_fracture_edited_pairs_lama_dilate5 \
  --validate-only
```

验证摘要写入数据目录中的 `prompt_5_nomask_validation_summary.json`。文本级验证只证明指令忠实于元数据；生成图像是否满足指令应单独运行图像级评价：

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

## 3. 模型版本记录

实验中保存的 API 模型标识是 `moonshot-v1-8k`，生成温度为 `0.2`。服务端 revision/日期版本未被原始实验元数据记录，因此不声明未经核实的具体 revision。复现实验应保存 API 返回的模型字段、调用日期和服务商可提供的 revision；同一模型别名在不同日期不保证服务端权重完全相同。

## 4. 安全与数据说明

- 不要提交 `llm_api.json`、API key、原始受限测井数据或其他凭据。
- `llm_api.example.json` 仅展示非敏感字段；环境变量优先用于真实调用。
- 伪标签是固定后处理协议的输出，不是独立人工像素真值。路径补全可能提高 mask 连通性，因此连续性结果应解释为“生成—提取”完整流程的指标。
