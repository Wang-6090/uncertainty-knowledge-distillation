# CIFAR-100 dropout teacher 下一阶段设计审计（2026-12-17）

## 结论先行

目前不能诚实地把“换一个训练 seed、重新划分相同 CIFAR-100”称为完全独立的
T0/T1 确认。2026-12-16 的 pilot 使用 CIFAR-100 官方训练源中全部 60 个 known
classes 的 30,000 张图：27,000 用于 teacher fitting，3,000 用于 checkpoint
selection 和误差/MC 诊断。对应 ordered source hashes 已记录在该轮 `preflight.json`。
重新切分只会让旧图像换角色，不能令其成为未见样本。

官方 CIFAR-100 test source 也已被项目多轮 open-set/discovery 评估使用；不能只因换
一组类别或 seed 就称它为全新的锁箱确认集。启动下一轮之前，应避免再用它做模型/超参
选择。

## 已有 pilot 实际回答的问题

固定 seed 2196、60/40 semantic-hard split、15 epochs 及其余配方时，训练时启用 feature
dropout 的 T1 在该已使用的 known-selection role 上 accuracy/NLL/Brier 描述性优于 T0；
但两臂 MC MI error-ranking AUROC 均低于 max-softmax baseline，`exp(-MI)` ESS fraction
约为 1。故它没有给出足够依据启动 MC-weighted student KD。

完整数字及解释见 `CIFAR100_MC_DROPOUT_SERVER_PILOT_20261216.md`。上述 comparison 是
单 split、单训练 seed、同一 selection role 的开发结果，不是独立泛化估计。

## 现有数据下仍可做的复核（但必须降级表述）

可以在相同 CIFAR 数据上做新的训练 seed T0/T1 配对重复，并在新一轮训练内部预先固定
互斥的 train / checkpoint-selection / known-diagnostic 三个角色，例如按每类
450/25/25 划分 60 known classes（27,000 / 1,500 / 1,500）。角色种子在任何新模型
训练前固定；独立诊断 role 不用于选点，训练后只读评估 accuracy、NLL、Brier、MI 对错
误的 AUROC，以及 MI 相对 max-softmax 的差值和 `exp(-MI)` 权重 ESS。

但这只是“新 seed 的配方重复 + 对当前新 checkpoint 未参与选点的诊断”，不是 project-wide
fresh-image confirmation：新的 1,500-row diagnostic role 中的 CIFAR 官方训练图像曾在
前一轮 T0/T1 的 train/selection roles 中出现。结果可测 seed 稳定性/复现实验流程，结论
仍须标记 exploratory，不能独立证明泛化。

此外，仅两个训练 seed 时不作总体显著性结论；已完成的 seed 2196 与下一 seed 只能作为
少量配对重复的描述，不用三次 MC 推理 seed 代替独立模型 seed。

## 真正 fresh-input 确认需要什么

若要求诊断图像从未用于旧 pilot 的训练或选择，需要额外的、来源清楚且标签可核验的
known-class 图像集。它必须覆盖固定 known classes，且在预先声明的 diagnostic role 中
只用于最终 teacher 评估；不应用其结果选择 checkpoint 或调整 recipe。此时还应将分布
声明为外部/迁移诊断，而不能与 CIFAR-100 IID test 数值直接混为一谈。采集、许可、类映射、
图像去重及是否满足 60 known classes 都需要先审查；当前仓库未准备好这样的数据。

不能把本轮旧 checkpoint 的另一个随机切片包装成 fresh data，也不应为了制造“独立性”
重新抽一批同源 CIFAR 图片而省略历史暴露说明。

## 建议的下一步决策

优先选项：先完成可复现性/稳定性复核，不称独立确认。固定新训练 seed（建议 `2197`，
避免与现有 seed2196 角色冲突）、为本轮预注册 450/25/25 known roles、T0/T1 的唯一配方
差异仍为训练 feature dropout 开关，15 epochs、相同初始化与 batch/augmentation 流；
checkpoint 只由 1,500 selection rows 决定，另 1,500 diagnostic rows 完全不参与选点。
先重跑轻量 preflight，再分别训练两臂。最终只在配方重复表现可接受且 MC 至少提供稳定
的 baseline 互补价值时，重新讨论学生 KD；不得用 accuracy 提升替代 uncertainty 排序
收益判据。

正式启动前需要负责人接受该定位：它是 seed replication / held-out-within-run diagnostic，
不是全新图像的独立确认。若要求必须 fresh-image confirmation，则暂停 CIFAR 同源训练，先
找齐外部 known-class 数据与去重/类映射证据，再定协议。

## 明天开服务器后的执行准备

本文件只做本地协议边界审计；没有生成 split/config、改代码、下载新数据或启动训练。
服务器不可用时先不提交执行命令。若接受“配方重复而非独立确认”的定位，开机后还需：

1. 固定并生成新的三角色 split 与 source hash，核查 train/selection/diagnostic 两两不交。
2. 为 T0/T1 导出新的完整 configs；实验输出用新 run id，不覆盖 2026-12-16 产物。
3. 确认训练代码、预训练初始化、数据指纹、配对 batch RNG 与 checkpoint 模式 metadata。
4. 执行 preflight（0 optimizer steps），成功后再开始新 seed 的 T0/T1；固定日志输出策略，
   禁用 tqdm 以避免终端刷屏。
5. 两臂都完成后只运行一次预先固定的 known-only diagnostic；不访问 CIFAR test、unknown、
   monitor 或 Auto-K，不根据本轮诊断再调参。

