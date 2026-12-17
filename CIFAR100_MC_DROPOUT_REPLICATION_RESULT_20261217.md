# CIFAR-100 dropout teacher seed replication 结果（2026-12-17）

## 运行范围

本轮在本机 RTX 4060 Laptop GPU 完成 seed `2197` 的 T0/T1 各 15 epoch。它是“新 seed
配方重复 + 本轮 held-out known diagnostic”，不是项目级 fresh-image 确认。上一轮 seed
2196 已使用 CIFAR-100 官方训练源中全部 60 known classes 的 30,000 张图；本轮只对
当前 run 的 train/selection/diagnostic 角色做互斥隔离。

- 代码：`codex/wxy-3407-audit`，提交 `23f3596`。
- split：`splits/semantic_hard/seed2197/cifar100_60_40_semantic_hard.json`。
- roles：train 27,000；checkpoint selection 1,500；diagnostic/monitor 1,500。
- T0/T1 唯一配方差异：训练期 feature dropout 关闭/开启；共同 ResNet-34、15 epochs、
  初始化、优化器和增强配置固定。
- 诊断：monitor role，4-pass MC，seed `2026121701/1702/1703`；不读取 test/unknown，
  不重新选 checkpoint，不启动学生 KD。

## 结果

| 指标（monitor，3 个 MC seed 均值） | T0 关闭 | T1 开启 | T1−T0 |
|---|---:|---:|---:|
| checkpoint selection accuracy | 60.07%（epoch 9） | 61.60%（epoch 14） | +1.53 pp |
| monitor accuracy | 57.80% | 60.80% | +3.00 pp |
| monitor NLL | 2.4780 | 1.7212 | −0.7568 |
| monitor Brier | 0.5913 | 0.5549 | −0.0365 |
| MI error AUROC | 0.7979 | 0.8146 | +0.0167 |
| max-softmax error AUROC | 0.8049 | 0.8413 | +0.0364 |
| MI AUROC − max-softmax AUROC | −0.0071 | −0.0267 | — |
| `exp(-MI)` ESS fraction | 0.99914 | 0.99991 | — |

在相对 2026-12-16 seed2196 pilot 的“此前 novel 类”子集（26 类、650 monitor rows）上，
T0 的 MI AUROC 均值为 0.8292、高于 max-softmax 0.7995；T1 的 MI AUROC 为 0.8243、
低于 max-softmax 0.8569。该子集仍非项目级 fresh 数据，且只是预先记录的暴露边界诊断，
不能从中挑选更有利的臂或指标。

## 结论

1. T1 在本轮 monitor 上复现了比 T0 更好的分类和 NLL/Brier，支持“训练期 dropout 可能
   改善 teacher 概率质量”的方向性证据；但只有一个新训练 seed，不能作总体结论。
2. MC MI 在全体 monitor 上仍未超过 max-softmax（T0/T1 均为负差值），且 ESS 接近 1，
   说明当前 `exp(-MI)` KD 权重仍几乎均匀。T1 的分类改善不能被解释为 uncertainty-KD
   已经有效。
3. “此前 novel 类”子集上 T0 出现 MI 正差值、T1 仍为负，表明排序优势不稳定；不能据
   T0 子集结果回选模型或启动学生实验。

**决策：暂不启动 MC-weighted student KD。** 下一步若继续，应先增加独立训练 seed，或
   获得真正未进入历史实验的外部 known 图像；学生 KD 只有在不确定性排序相对简单基线
   显示稳定、非近均匀的增量价值后再设计。

产物位于 `runs/cifar100_dropout_teacher_replication_s2197_20261217/`：两臂 checkpoint、
EMA、history、config、训练日志、本地 preflight 和 `teacher_pair_diagnostics.json`。
实际训练/诊断绑定的是 `preflight_local_final.json`；早期迭代的
`preflight_local.json` 仅作过程记录，不是训练绑定记录。由于 AutoDL 当时不可用，本轮
没有执行服务器 preflight 或在服务器训练。
