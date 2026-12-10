# Auto-K 历史分数边界影响复核（2026-12-10）

## 目的与检查范围

在 2026-12-10 修复 Auto-K 的 checkpoint 来源和 novel-head 分数边界后，复查本地 `runs/` 中已保存的 discovery 配置，回答两个问题：历史 Auto-K 是否直接使用了 head-derived 候选分数；哪些记录需要从 K-free 结论中排除或降级。

本次只读取 `discover_config.json` 和少量对应的 `calibration_report.json`，不加载权重、不访问图像或原始标签、不重跑发现流程。配置计数是历史追溯，不替代逐 checkpoint 审计或确认性实验复现。

## 配置盘点

- 1,483 份 discovery 配置中，1,394 份写明 `cluster_k=auto`。
- 这 1,394 份中，`cluster_feature` 为 `projection_pca` 的有 1,253 份，`feature_pca` 有 139 份，`structure_pca` 有 2 份；未发现配置使用直接依赖 novel/unified 输出维度的聚类特征。
- 直接使用 `novel_msp`、`novel_entropy`、`unified_novel_mass`、`classwise_unified_novel_mass` 或 `normalized_unified_novel_mass_entropy` 的 Auto-K 配置数为 0。
- 8 份配置挂载外部 `novel_head_ckpt`，均显式使用 `normalized_entropy_min_class_knn`，没有采用自动 score selection/calibration；其中 6 份可配对配置明确标记为 joint，另外 2 份训练来源 unresolved，因此都不能作为已确认的 K-free 主协议结果。
- 2 份配置将 `score_mode` 设为 `auto`，另有 1 份打开 `auto_calibrate_score`。它们都没有挂载外部 novel head，因此现有代码的自动候选集合不会加入 novel-head 分数。`openval_local_support_s123_auto` 的校准报告确认曾使用 open-validation known/unknown 标签选择 `normalized_entropy_min_class_knn`，该结果只能作诊断，不能作为无标签选择的主结果。另一份 `full_mixed_nnpu_s42_auto_knn_detect` 缺少可据以确认实际选择过程的完整报告，维持 unresolved，不作主结果证据。

## 对历史结论的影响

结果级交叉统计由 `python scripts/audit_auto_k_historical_eligibility.py` 重现。脚本只读训练/discovery 配置与 JSON 报告，不加载 checkpoint 或标签。1,394 份配置中 480 份报告记录实际整数 K；445 份对应显式 `joint_discovery=false`，18 份对应 true，14 份来源配置缺少 joint flag，3 份无法匹配训练配置。另 901 份报告标记为跳过聚类，13 份没有写出整数 K。445 份 false 来源 K 输出中，1 份确认使用开放验证标签自动选分，归为 diagnostic-only，剩余最多 444 份进入人工协议与指标核对。当前可复现分类与更早来源审计记录的 1,335 / 30 / 29 不一致；原因未明，旧分类暂不引用。

对这 444 条固定 score、非 open-label-selection 的 K 输出做可比性概览：全部来自 CIFAR-100，且都具备 cluster ACC/NMI/ARI、AUROC/AUPR/FPR95、known accept rate 与 unknown reject rate 字段；Auto-K 选择器为 silhouette 436 条、composite 3 条、GMM-BIC 2 条、stability 2 条、bootstrap-stability 1 条。它们对应 255 个不同 checkpoint 路径和 88 个 split 路径，因此 444 行不是独立重复实验；下一步需按 split、seed、checkpoint、训练方法和 score 分组，筛出真正可配对比较的子集。

这次发现没有证据支持“此前全部 Auto-K 实验方向都错了”。本次复核识别 28 份显式 joint 来源结果；26 份来源缺失或标记不足，仍为 unresolved。新增的候选分数检查未发现显式 head-derived score 被用于历史 Auto-K 候选池。

本次计为显式 `joint_discovery=false` 的 1,340 份配置，是当前最有希望保留为历史 K-free 候选的集合，但它们仍只是配置层的合格候选：需依各自 discovery 配置确认 score/calibration 协议，再按结果文件、数据 split、checkpoint provenance 与指标完整性筛选。不能把 1,340 直接等同于 1,340 个可引用结果。

因此，下一步应做的是对最多 444 份来源 false 且已记录整数 K 的结果做协议/指标核对，并给每条记录标注 `eligible / diagnostic-only / unresolved`。本次没有改写旧结果，也没有运行新训练。

## Standard-KD 与 uncertainty-KD 的历史配对筛查

脚本 `python scripts/audit_auto_k_historical_kd_pairs.py` 在 444 条固定 score、非 open-label-selection 的候选中，按相同 CIFAR split、discovery seed、score mode、Auto-K selector、聚类方法、teacher checkpoint 和所有记录的非 KD 训练参数筛选 standard/uncertainty 配对。允许变化的只有 KD 类型及其专属权重/目标设置、student checkpoint 路径和 checkpoint-selection 结果。得到 39 个同时出现两种 KD 的协议组、53 个 score-protocol 配对单元、41 对不同 student checkpoint，覆盖 32 个 split-seed 块。所有配对记录的真实 novel 类数均为 40；该数量仅用于事后计算 Auto-K 误差，从未参与 Auto-K 选择。

下表对每个 split-seed 内的多个 score 条件先取平均，再对 32 个 split-seed 等权平均。差值为 uncertainty-KD 减 standard-KD；正负方向按原指标解释。

| 指标 | Standard-KD | Uncertainty-KD | 差值 |
|---|---:|---:|---:|
| Auto-K 绝对误差（类数） | 5.39 | 5.31 | -0.08 |
| 聚类 ACC | 21.42% | 21.64% | +0.23 pp |
| 聚类 NMI | 46.33% | 46.26% | -0.06 pp |
| 聚类 ARI | 9.30% | 9.65% | +0.35 pp |
| 检测 AUROC | 72.81% | 72.85% | +0.04 pp |
| 检测 AUPR | 60.51% | 60.50% | -0.01 pp |
| FPR95（越低越好） | 69.86% | 69.74% | -0.12 pp |
| 已知接受率 | 94.84% | 94.84% | +0.01 pp |
| 未知拒绝率 | 17.59% | 17.42% | -0.17 pp |

这组旧结果没有给出一致的 uncertainty-KD 优势：K 误差差异很小，ACC/ARI 略高而 NMI/AUPR/未知拒绝率略低，32 个 split-seed 中 K 误差方向为 15 优、13 劣、4 平。这里是历史筛查而非预注册确认性实验；多个配对单元共享 seed/checkpoint 家族，不能把 53 个单元视作独立样本，也不作显著性或因果结论。它足以说明当前不应只凭若干更好的单项结果宣称整体提升。下一步应在 fresh split 上用同一合格 teacher、同一训练预算与固定 known-only score 做成对复现，并把 Auto-K 误差和聚类/检测指标共同作为判据。
