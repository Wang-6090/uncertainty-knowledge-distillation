# 不确定性来源匹配的 KD 对照合同（2026-12-12）

## 要回答的问题

在同一教师、学生初始化、数据角色和训练预算下，逐样本不确定性加权是否比普通 KD 改善新类发现；如果有差异，learned uncertainty head 与 MC-dropout epistemic uncertainty 哪种权重信号更有用？这区分“加权是否有增量”和“估计器选择是否有影响”。

## 配对组

| 组 | KD 目标 logits | 样本权重 | 用途 |
|---|---|---|---|
| CE | 无 | 无 | 无蒸馏参照 |
| standard-KD | 教师单次 eval forward logits | 等权 | 蒸馏基线 |
| head-weighted KD | 同一份教师单次 eval forward logits | learned head 的 `exp(-u)` | 项目现有默认信号对照 |
| MC-epistemic-weighted KD | 同一份教师单次 eval forward logits | MC-dropout epistemic `exp(-u)` | 只替换不确定性估计器 |

KD 组固定相同温度、KD 系数、优化器、标签 CE 和其他辅助损失。两种加权组用相同的 **mean-normalized** 权重，使每批权重均值为 1，避免把“总 KD 质量变化”误当作“样本分配变化”。因此这是对 uncertainty reweighting 机制的受控比较，不是逐字复刻历史 raw-weight recipe；历史结果仍按原配方解释，不重算或覆盖。

四组同 split、同 seed 配对。固定教师 checkpoint；学生从相同的 seed-specific 初始化开始。学生对 manifest 的 labeled-known 角色使用 CE/KD，对 unlabeled train pool 使用固定权重的双视图 NT-Xent（候选 `alpha_discovery=0.1, temperature=0.2`）；hidden 标签只提供图像，绝不读作训练 target。SupCon/prototype、rejection head/objective、候选筛选训练等额外辅助项关闭，避免扩展成多 treatment。known-only selection 规则保持一致。最终新类发现比较必须使用同一冻结输入协议、候选池/score 规则、Auto-K 与聚类器；不得使用真实 novel 数或 final 标签来选模型、定 K 或调参。核心结果同时报告 known 分类、未知检测、候选池覆盖/污染、Auto-K 误差、ACC/NMI/ARI，不能只凭一个检测分数晋级。

## 实现边界

`teacher_kd_uncertainty(..., logits_source="deterministic")` 将 KD soft target 固定为教师确定性单次 forward；`source` 只决定权重信号。训练入口用 `--kd-logits-source deterministic` 显式启用。历史默认 `logits_source="source"` 不变：head 仍用单次 logits，MC 仍用 MC 平均 logits，以便不改变既有调用语义。配对脚本把该字段写入 run config 并在复用结果时校验；历史配对审计也将其视作 KD 专属字段。MC 采样在隔离的 RNG 状态中运行，不能改变学生/数据管线后续随机序列。MC pass 数必须预先固定；当前实现默认 4，比较合同沿用 4，不做 pass 数搜索。

MC-epistemic 值按 `log(K_known)` 归一化并截断至 [0,1]，再与 head 输出走完全相同的权重映射。该归一化只匹配数值范围，不代表两种不确定性具有相同校准或语义。

## 解释规则

- head-weighted KD 对 standard-KD 的配对差值回答现有默认 uncertainty weighting 是否带来增量。
- MC-epistemic-weighted KD 对 standard-KD 的配对差值回答替代估计器是否有增量。
- MC 对 head 的差值是估计器消融，不应单独称作“MC-KD 优于标准 KD”。
- MC mean-logit KD 与 deterministic-logit KD 同时改变目标和权重来源；本合同不把它混入主比较。若以后研究 MC target averaging，应作为单独因素设计。
- 单一 split 仅为 pilot；结论须依据预先规定的多个配对 seeds/splits 和完整发现结果，不能用一次 AUROC/NMI 改善宣称有效。

## 训练前门槛

### Dogs runner 的候选训练合同

本节取代下方较早的“preflight recipe 尚不完整”概述：配方候选已补齐为可审计结构，但 Dogs trainer 仍待实现。

为保持开题中的新类发现目标，student 不采用纯闭集 CE/KD。四臂都用同一 labeled-known role 计算 CE/KD，并对无标签 train pool 做固定权重的双视图 NT-Xent（候选 `alpha_discovery=0.1, temperature=0.2`）；hidden target 不读取。SupCon/prototype、rejection head/objective、候选筛选训练等额外辅助项关闭，避免多 treatment。候选 student 为 ResNet-18 from-scratch、20 epochs、batch 32、AdamW lr `1e-3`。

Teacher 候选为 ResNet-34 from-scratch，只读 `teacher_fit` role，12 epochs、batch 32、AdamW lr `1e-3`，known CE 加 confidence uncertainty loss（`alpha_unc=0.1`），selection 只看 known accuracy。Teacher 质量门需要单独预注册具体阈值；不能因为保存了 checkpoint 就默认通过。

这些是当前可交工程实现的 candidate recipe，不是 Dogs 上验证过的最优超参。下一准备阶段将完成 Dogs roles 到 `train_one_epoch_teacher` / `train_one_epoch_student` 的最小适配，验证 hidden 图像进入 unlabeled two-view loss 时不会读取其标签，并让 dry-run 输出 teacher 与四臂归一化完整配置及唯一差异。随后补 checkpoint、known-only teacher 质量门、账本/断点和 sealed Auto-K 评价接口；届时把训练与最终评价分配给组员运行。

Stanford Dogs preflight recipe 现有四臂模板和校验器；它强制四臂共享确定性 logits、温度 2、mean-normalized 权重、MC 4 passes、seed/backbone/数据协议与 known-only 选择规则，且 standard/head/MC KD 的 `alpha_kd` 相同。允许的 treatment 字段仅包括 `alpha_kd`、`kd_mode`、`kd_uncertainty_source`，其组合被逐项校验。Dogs 专项测试 **45 passed**。这仍不是完整训练命令：模板当前的 20 epochs / batch 16 是早期 preflight 值，teacher optimizer/目标、student 的 SupCon/prototype 等辅助项、学习率与执行预算尚未从主线方案中逐项冻结；实际 Dogs trainer 也尚未实现。不得把该模板当成已注册 recipe。

继续准备时应实现 teacher/student role loader 对 `train_one_epoch_teacher` / `train_one_epoch_student` 的最小适配，并让 dry-run 显示 teacher 与四个 student arms 的完整归一化配置及逐项差异；验证 labeled-known 和 hidden 无标签图像进入双视图 loss 时不会附带/读取 hidden targets。再补 checkpoint 选择、known-only teacher 质量门、账本、断点恢复及 sealed Auto-K evaluation 接口。准备闭合后，真实训练阶段交给组员执行。当前不启动正式训练、不解封 final 评价、不推送。
