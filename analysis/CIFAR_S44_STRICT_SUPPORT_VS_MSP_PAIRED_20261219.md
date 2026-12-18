# CIFAR-100 seed 44：support-distance 与 max-softmax 严格配对复评（2026-12-19）

## 目的

在不重训模型的前提下，确认 CUB 上观察到的 feature/support boundary 方向是否在已有 CIFAR-100 checkpoint 上可复现。此次只改变 discovery score，不把 score-only 结果解释成新的 KD 训练结果。

## 配对协议

- checkpoint：`runs/rejection_boundary_epoch_control_s44_e4_baseline/student.pt`
- split：`splits/protocols/cifar100_60_40_semantic_isolated.json`，seed=44
- 评估池：10,000 条，matched mixed pool=5,400 条，known prior=0.2
- 阈值：known-only validation 的 95% known coverage；两臂使用相同 calibration subset
- 测试标签只用于最终报告，不用于阈值、score 或候选决策；Auto-K/聚类跳过
- 校准索引 SHA：checkpoint-selection `538e882120cd940f30a5583deb5f0e08d9cdba3665890fe7551e8f1d9f3b2d2c`；threshold-calibration `7ac83826e409b4d096b1906a3e61c79feb032588e794177624494032a7c4c9e6`

逐行身份检查显示两臂的 `true_known`、`raw_labels`、`true_label` 和 `feature_norm` 完全一致，split.pt SHA 也一致：`037dcf0724f2c92dd55c4f14a55c62d55ea75db27e6e2a594371333c6a955b4d`。

## 结果

| 指标 | max-softmax | known-support | support − MSP |
|---|---:|---:|---:|
| AUROC | 0.7548 | 0.7602 | +0.0054 |
| AUPR | 0.6391 | 0.6427 | +0.0036 |
| FPR95 | 0.6740 | 0.6763 | +0.0023 |
| OSCR | 0.6012 | 0.5827 | −0.0185 |
| known accept rate | 0.9432 | 0.9382 | −0.0050 |
| unknown reject rate | 0.2328 | 0.2323 | −0.0005 |
| accepted known accuracy | 0.7401 | 0.7369 | −0.0031 |
| all-known accuracy | 0.7123 | 0.7105 | −0.0018 |
| 候选数 | 1272 | 1300 | +28 |

## 解释与决策

support-distance 在 AUROC/AUPR 上有约 0.5/0.36 个百分点的方向性优势，但未知拒绝率几乎不变，OSCR 和已知接受后准确率下降。它说明 support boundary 可能提供互补排序信息，却没有证明该分数整体优于 max-softmax，也不能据此直接修改 uncertainty-KD 损失或启动大规模重训。

这项结果是已有 CIFAR test pool 上的严格配对审计，不是独立确认集；没有运行聚类，因此不能报告 ARI/ACC/NMI。下一步优先保留 support score 作为候选入口，在新数据源或新的预注册 checkpoint 上做一次小规模确认；若没有独立确认空间，不再为这个 0.005 AUROC 差异追加调参或训练。

原始机器结果：`runs/cifar_support_vs_msp_s44_matchedcal/` 与 `runs/known_support_control_s44_full/`；结构化摘要：`analysis/cifar_s44_strict_support_vs_msp_paired_20261219.json`。
