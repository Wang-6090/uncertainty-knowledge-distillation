# 组内阶段进度说明

## 我们现在做了什么

目前项目已经从老师给的方案落到了可运行代码和可复现实验上，核心流程是：

1. 数据集划分：使用 CIFAR-100 做 60/40 已知/未知类别划分。
2. 模型训练：实现 teacher / student 两阶段训练。
3. 蒸馏方式：实现普通 KL 蒸馏和不确定性加权蒸馏。
4. 不确定性建模：实现 MC Dropout，不再只看单次 softmax。
5. 开放集检测：实现 prototype / entropy / Mahalanobis 等打分。
6. 新类发现：对未知样本做聚类分析。
7. 实验管理：补了正式消融脚本、结果分析脚本和结果摘要。

## 当前已经得到的结果

我们已经跑完一轮 CIFAR-100 60/40 的正式消融，结果是单种子、同一划分、同一 teacher、同一检测策略下得到的。

| Run | AUROC | FPR95 | Known acc | Unknown reject | Cluster ACC | NMI | ARI |
|---|---:|---:|---:|---:|---:|---:|---:|
| CE | 0.5939 | 0.8812 | 0.4527 | 0.0673 | 0.1820 | 0.5127 | 0.0535 |
| Standard KD | 0.5955 | 0.8632 | 0.4093 | 0.0628 | 0.2022 | 0.5190 | 0.0571 |
| Uncertainty KD | 0.5898 | 0.8613 | 0.4290 | 0.0508 | 0.2117 | 0.5387 | 0.0628 |
| Feature KD | 0.5846 | 0.8790 | 0.4113 | 0.0653 | 0.1865 | 0.5083 | 0.0483 |
| Full model | 0.5977 | 0.8713 | 0.4375 | 0.0747 | 0.1768 | 0.4759 | 0.0398 |

## 现在能说明什么

- 普通 KD 比 CE 只有小幅提升。
- 不确定性 KD 对聚类更有帮助，对 AUROC 提升不明显。
- 当前特征蒸馏版本没有稳定收益。
- 完整模型这次 AUROC 最好，但聚类最差，说明检测和聚类目标还冲突。

## 目前还存在什么问题

- 现在还是开放集识别 + 未知聚类的两阶段流程，还不是完整端到端新类发现。
- 目前只有单种子结果，不能当最终结论。
- 对未知样本的检测仍偏弱，误接收率还比较高。
- 聚类指标有改善空间，尤其是 ARI 偏低。

## Stanford Dogs Pilot-C 训练与冻结记录（2026-12-15）

本阶段完成了 Stanford Dogs 外部验证 Pilot-C 的四臂训练。它与上面的 CIFAR-100
结果保持独立，不能合并为同一张结果表，也不能据 known-only 选点指标直接声称新类发现
效果提升。

- 运行身份：`dogs-four-arm-v1-pilot-c-tempcal`，seed `20261208`；同一冻结 manifest、
  同一通过 gate 的 teacher、同一固定温度 `T_cal=3.185532294547345`。
- 四臂均完成固定的 20 个 epoch：CE、standard-KD、head uncertainty-KD、MC epistemic-KD。
- known-selection 的 checkpoint 选点分别为：CE epoch 10（15.83%）、standard-KD epoch 15
  （21.94%）、head uncertainty-KD epoch 13（21.67%）、MC epistemic-KD epoch 7（22.36%）。
  这些数值只用于既定的 known-only checkpoint selection。
- 每个 checkpoint 的 arm、manifest SHA、teacher checkpoint SHA、协议与温度绑定均已复核。
  所有 student record 均标记 `final_evaluation_accessed=false`。
- 已生成受限的 `freeze_record.json`：它锁定四个 checkpoint、四个 recipe、teacher、manifest
  与 sealed evaluator 模块；freeze 本身未读取 final 标签。

2026-12-16 已按负责人指令完成单次 sealed final evaluation。head uncertainty-KD 相比
standard-KD 的 AUROC 为 0.5674 对 0.5487，未知覆盖为 7.40% 对 5.36%，候选纯度
为 50.70% 对 40.89%。但四臂未知覆盖都不足 8%，混合候选池 ARI 仅约 0.0025–0.0066，
尚不足以声称可靠新类发现收益。

本次发现冻结 evaluator 的 known accuracy 遗漏内部/全局标签映射，已通过独立计分
补算修正，保留原报告和冻结代码。更正 known accuracy：CE 14.24%、standard-KD
20.13%、head uncertainty-KD 19.80%、MC epistemic-KD 17.56%；四臂旧口径计数均复核一致。
完整结果、计分局限、bug 更正和实验边界见根目录
`STANFORD_DOGS_PILOT_C_EVALUATION_20261216.md`。不基于此次 final 结果回选参数或模型。

## CIFAR-100 MC dropout teacher pilot（2026-12-16）

在 AutoDL RTX 2080 Ti 上按同一配对 preflight 完成 T0/T1 各 15 epoch：训练时关闭/开启
feature dropout。T1 known-selection accuracy 为 61.17%，T0 为 59.13%；NLL/Brier 也在
该 selection role 上改善。三次固定 MC seed 的 MI 错误排序 AUROC 均值分别约为 0.795
和 0.779，但仍低于 max-softmax 基线 0.824 和 0.828；`exp(-MI)` 权重 ESS fraction
分别为 0.99996 和 0.99925，几乎均匀。

此 pilot 的 selection 用于 checkpoint 选择，且只有一个 split/训练 seed，不能当独立
泛化结论，也没有测学生 KD 或新类发现效果。当前不启动 MC-weighted student KD；先在新
训练 seed/独立 known 诊断角色复核教师收益及 MI 排序。详细结果见
[`CIFAR100_MC_DROPOUT_SERVER_PILOT_20261216.md`](../CIFAR100_MC_DROPOUT_SERVER_PILOT_20261216.md)。

## CIFAR dropout seed 2197 复核（2026-12-17）

本机完成 T0/T1 各 15 epoch，并在本轮独立于 checkpoint selection 的 1,500 known monitor
rows 上做三次 MC 诊断。T1 的 monitor accuracy/NLL/Brier 好于 T0；但两臂 MI 错误排序
AUROC 都低于 max-softmax，ESS 仍接近 1。只有一个新训练 seed，而且图像来源并非项目级
fresh，因此是配方重复/held-out-within-run diagnostic，不能称独立图像确认，也没有证明
uncertainty-KD 收益。当前不启动学生 MC-KD。完整表格与范围见
[`CIFAR100_MC_DROPOUT_REPLICATION_RESULT_20261217.md`](../CIFAR100_MC_DROPOUT_REPLICATION_RESULT_20261217.md)。

## 下一步怎么做

1. 若继续验证 dropout teacher，补独立训练 seed，并维持本轮诊断角色不参与选点；或先
   获得项目历史未使用的外部 known 图像后设计 fresh-image 确认。普通发现主线的 seed
   补充与此 teacher pilot 分开报告。
2. 决定主线版本，保留最稳的蒸馏和检测组合。
3. 增加真正的新类发现训练：无标签发现池 + 双视图一致性 + 自动估计 K。
4. 再做轻量学生实验，补参数量、推理速度和压缩收益。

## 组员怎么跟进

- 看 `README.md`：知道项目整体做到了哪一步。
- 看 `docs/revised_method.md`：知道我们当前的技术路线。
- 看 `docs/revised_experiment_plan.md`：知道下一轮实验怎么做。
- 看本文件：知道当前阶段结果和后续任务。

## 建议直接发给组员的话

> 我们已经完成了 CIFAR-100 60/40 的开放集识别和不确定性蒸馏代码，并跑完一轮正式消融。当前结论是：普通 KD 提升不大，不确定性 KD 更偏向改善聚类结构，完整模型 AUROC 最好但聚类变差。下一步要补多 seed，并把流程升级到真正的新类发现训练。
