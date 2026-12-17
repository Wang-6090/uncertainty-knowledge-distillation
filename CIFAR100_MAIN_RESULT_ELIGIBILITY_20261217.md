# CIFAR-100 主结果可引用性筛选（2026-12-17）

## 目的

对历史 `cluster_k=auto` 的 CIFAR-100 discovery 结果做配置层资格筛选，明确哪些记录可以进入“主结果候选”，哪些只能作诊断，避免把配置数量、共享 checkpoint 或不明来源结果误当成独立实验证据。

本轮只读取 `runs/**/discover_config.json`、训练配置、`discovery_report.json` 和 `calibration_report.json`；不加载 checkpoint、图像或标签，不重跑 discovery。

## 复算结果

| 层级 | 数量 | 资格条件 | 用途 |
|---|---:|---|---|
| 全部 Auto-K 配置 | 1,394 | `cluster_k=auto` | 仅为配置库存，不是实验数 |
| 有整数 Auto-K 输出 | 480 | 有 discovery report 且写出整数 K | 可做结果完整性核查 |
| 明确 non-joint、固定 score、非 open-label 自动选分 | 444 | `joint_discovery=false`；非 `score_mode=auto`；未标记 open-label score selection；有 calibration/report | 当前主结果候选池 |
| 严格 standard/uncertainty 配对 | 53 个配对单元 | 同 split、seed、score、selector、聚类方法、teacher 与非 KD 配置签名；只允许 KD 专属字段变化 | 历史 paired evidence，不是 53 个独立重复 |
| split-seed 块 | 32 | 配对单元按 split 与 seed 聚合 | 目前用于宏平均和方向计数的基本单位 |

444 条主结果候选全部是 CIFAR-100，包含完整字段：cluster ACC/NMI/ARI、AUROC/AUPR/FPR95、known accept rate 和 unknown reject rate。其聚类选择器为 silhouette 436 条、composite 3 条、GMM-BIC 2 条、stability 2 条、bootstrap-stability 1 条；共有 255 个 checkpoint 路径和 88 个 split 路径，因此仍存在大量共享来源。

## 配对结果的解释

在 32 个 split-seed 块内对每个条件先聚合，再等权比较 uncertainty-KD 与 standard-KD：

| 指标 | Standard | Uncertainty | 差值（U−S） | 方向 |
|---|---:|---:|---:|---|
| Auto-K 绝对误差 | 5.3906 | 5.3125 | −0.0781 类 | 15 优 / 13 劣 / 4 平 |
| 聚类 ACC | 21.42% | 21.64% | +0.23 pp | 18 优 / 14 劣 |
| 聚类 NMI | 46.33% | 46.26% | −0.06 pp | 19 优 / 13 劣 |
| 聚类 ARI | 9.30% | 9.65% | +0.35 pp | 19 优 / 13 劣 |
| 检测 AUROC | 72.81% | 72.85% | +0.04 pp | 19 优 / 13 劣 |
| AUPR | 60.51% | 60.50% | −0.01 pp | 21 优 / 11 劣 |
| FPR95 | 69.86% | 69.74% | −0.12 pp | 17 优 / 14 劣 / 1 平 |
| 未知拒绝率 | 17.59% | 17.42% | −0.17 pp | 15 优 / 17 劣 |

这些差值很小且指标方向不一致。它们支持“当前 uncertainty-KD 没有稳定的完整发现增益”，不支持显著性结论，也不能说明所有蒸馏方法都无效。

## 必须排除或降级的记录

- 28 个 `joint_discovery=true` 的来源结果：训练或共享表示可能带有预设 novel 类数，不能进入 K-free 主结果。
- 18 个缺少 `joint_discovery` 的来源结果：来源不可判定，不能默认合格。
- 8 个无训练配置可追溯的结果：即使报告完整，也不能证明 checkpoint 训练未使用 novel K。
- 使用 open-validation 标签自动选分或 `score_mode=auto` 的记录：只能作 diagnostic-only，不能作无标签主结果。
- clustering skipped、缺少完整检测/聚类字段、或只报告 known accuracy 的记录：不能支持完整新类发现结论。

## 当前主结果状态

目前可以保留一组**历史 K-free paired evidence**，但还不能称为最终确认性主结果：来源大部分合格，完整指标齐全，可追溯性较好；然而记录共享 checkpoint/seed 家族，且使用过项目历史 CIFAR 数据，不能当作新的独立泛化确认。正式论文/汇报应把它标为历史配对筛查或探索性主线证据，并同时说明没有稳定联合改善。

下一步若要新增实验，必须先指定一个与既有 uncertainty weighting 机制不同、直接针对候选覆盖/污染或新类表示的单一假设；否则继续换权重、换 MC pass 或重切同一 CIFAR 图像只会重复现有证据。新实验仍需使用相同 teacher/student 配对、K-free Auto-K、无标签候选训练和完整检测→候选→Auto-K→聚类指标。

## 复算产物

- `analysis/auto_k_eligibility_inventory_20261217.json`
- `analysis/auto_k_kd_pair_inventory_20261217.json`
- 复算入口：`scripts/audit_auto_k_historical_eligibility.py`、`scripts/audit_auto_k_historical_kd_pairs.py`

本轮未改模型、配置或默认行为，也未启动训练。
