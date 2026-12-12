# 不确定性来源匹配的 KD 对照合同（2026-12-12）

> 后续审计修订：本文件中的 Dogs 配方数值均为候选，不是 Dogs 上验证过的设置；teacher gate 现只做 known-only 均匀基线 sanity check，不设无依据的绝对准确率门槛。双视图增强强度、超参依据和冻结条件见 [`stanford_dogs_setting_basis_audit_20261212.md`](stanford_dogs_setting_basis_audit_20261212.md)。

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

### Dogs runner 当前状态与候选合同

Dogs teacher/student runner、role loader、四臂 recipe validator 与 synthetic dry-run 已实现；训练尚未在真实 Dogs loader 或真实 GPU 上验证，sealed Auto-K evaluator 也尚未实现。

为保持开题中的新类发现目标，student 四臂均使用 known CE/KD，并对无标签训练池做双视图 NT-Xent；hidden target 不读取。当前 ResNet-18/34、epochs、batch、AdamW、learning rate、`alpha_unc`、`alpha_discovery`、温度及 flip-only augmentation 都是 Dogs pilot 候选，不是经 Dogs 收敛/敏感性研究确认的配方。具体清单与依据见 [`stanford_dogs_setting_basis_audit_20261212.md`](stanford_dogs_setting_basis_audit_20261212.md)。

当前 draft selection 为每类 10 张，且同一角色被反复用于逐 epoch 选最大准确率；best 指标不具独立验证意义，sanity gate 仅排除明显低于均匀基线/数值异常的情况。evaluation recipe 的 95% known coverage 尚缺精确的有限样本 quantile/ties 规则，sealed evaluator 尚待实现。旧测试数字只对应其当时 checkout，应以最新实验日志为准。

正式运行前仍须满足：负责人确认数据使用依据；角色清单冻结；负责人接受 pilot 候选及 flip-only；真实数据 loader/view smoke 通过；独立 evaluator 明确并测试 quantile 算法、标签隔离与汇总白名单。未完成这些事项不得把任务单交给组员启动正式训练，也不得解封 final 评价。