# CIFAR-100 不确定性 KD 失效原因复核（2026-12-16）

## 范围与结论

负责人明确 CIFAR-100 为主实验数据。此次核对当前实现、既有 frozen known-only JSON、
运行配置和历史确认记录；未训练、未重新遍历 CIFAR 图像、未访问新的 monitor/test。
另用随机特征和 identity encoder 检查 dropout 调用语义，不涉及真实数据或参数更新。

最强证据是：部分正式 CIFAR 实验中 teacher 显著弱于 CE 学生，KD 将其错误目标传给学生；
head uncertainty 对错误的排序弱于简单置信基线，加权也没有真正过滤错误目标；MC 权重
几乎均匀，并存在当前实现的训练/随机推理路径不匹配风险。没有证据支持把所有下降
归因于单一 bug、参数未加载或“不确定性理论无效”。

## 先纠正比较口径

此前对话引用的早期 CIFAR 约 41%–45% 是旧配置的结果，不代表目前全部 CIFAR 实验。
以下三个严格 CE/KD 配对实验在相同的每 split 3,000 张 known-validation 上：

| Seed | Teacher R34 | CE R18 | 普通 KD R18 | head uncertainty-KD R18 |
|---|---:|---:|---:|---:|
| 42 | 50.90% | 71.53% | 68.20% | 67.30% |
| 123 | 55.93% | 72.53% | 69.00% | 69.57% |
| 3407 | 51.60% | 71.60% | 70.73% | 71.93% |
| 描述性均值 | 52.81% | 71.89% | 69.31% | 69.60% |

来源：`analysis/team_a_teacher_quality_gate_s{42,123,3407}_20261126.json` 的
`splits.known_validation`。均值只概括三个历史 split，不作独立总体推断。
这些是 known-validation 诊断，不能与 Dogs final 或其它 CIFAR test 表直接相减。

所以更准确的现象是：KD 常低于 CE；uncertainty 相对普通 KD 有升有降，三 split
均值略回升 0.29 个百分点，但仍比 CE 低 2.29 个百分点，不是“所有不确定性都下降”。
既有多 split discovery 记录同样没有稳定联合改善。

## 原因一：教师目标对学生构成负迁移（证据较强）

同组 teacher 的 known-train 准确率也仅约 58%–66%，因此不能仅以验证集过拟合解释。
按教师对错分组，从原 JSON 重读得到：

| Seed | 教师出错子组的 CE 学生错误率 | 普通 KD 学生错误率 | 增量 |
|---|---:|---:|---:|
| 42 | 42.50% | 55.67% | +13.17 pp |
| 123 | 46.82% | 58.40% | +11.57 pp |
| 3407 | 41.74% | 52.69% | +10.95 pp |

KD 在教师正确子组有收益、错误子组有损害，支持错误目标迁移机制；这不是单独控制
教师质量因素的因果证明。旧 teacher-quality Markdown 对 seed42 的条件错误率叙述与
原 JSON 不一致，本记录采用 JSON，不重复旧文的 31.19%/42.50% 数值。

seed42 运行配置还显示 teacher 只训练 5 epochs、encoder LR scale=1、BN stats 未冻结；
学生 4 epochs、encoder LR scale=0.1、BN stats 冻结，二者均使用预训练权重。
这些差异可以解释为什么更大的 ResNet-34 未必更强，但不能未经对照就断言哪项是根因。

## 原因二：head 分数与“知识值得迁移”不等价（证据较强）

当前 head 用 `1-p(true class)` 的 detached 目标监督，是 learned confidence/risk proxy；
不能直接当成已验证的 aleatoric uncertainty。seed2173 已有 3,000-row known-validation
结果：head 对教师错误的 AUROC=0.7506，而简单 max-softmax error baseline=0.7903。
四个既有 split 的 head 相对 baseline 差值均为负，见 12-09 evidence alignment 记录。

同一 seed2173 的教师错误率为 44.53%；加权后错误样本仍占总 KD 权重约 39.64%。
低不确定性 quintile 也仍有约 12.67% 教师错误。因此它降低了部分错误权重，但并没有
把不可靠目标去掉；低不确定且错误的目标可能获得相对较大的权重。

当前 full-KL 使用 `w_i=exp(-u_i)/mean(exp(-u))`。当 u 在 [0,1]，任意两样本
权重比最多 e≈2.718；原始最低权重仍为 0.368。归一化保持均值约 1，只重新分配 KD
质量，不保证 KD 梯度总强度减小，也不保证其方向对学生有益。

既有五 split target-alignment 审计显示：高 u 样本的 student-to-teacher KL 都变大，
低 u 组多数变小，说明权重确实改变“跟谁学”；全体和 teacher-error 子组方向混合，
没有证明知识更正确或更利于 novel 几何。不能把机制生效等同于方法收益。

## 原因三：MC 分数弱、采样路径存在额外语义风险

已有 seeds2114–2116 的 4-pass MC full-KL 记录报告 ESS fraction 约 0.999088–0.999967，
意味着权重与均匀权重非常接近。有限次 MC 估计的波动和有限样本训练波动可能大于
重加权收益；ESS 本身不能证明噪声是某次性能下降的原因。

本次新增的当前代码检查发现：`models.py` 的普通 `forward` 默认为 `stochastic=False`，
特征 dropout 仅取决于该参数，没有随 `self.training` 启用；teacher/student 常规训练
分别调用 `model(images)` / `student(images)`。`mc_predict` 则明确传 `stochastic=True`，
对 encoder 输出特征施加随机 mask。它没有在整个 encoder 内对权重/特征做 dropout。

随机 8×512 特征、identity encoder 的无训练检查结果：普通 train-mode 两次 logits
最大差为 0；显式 stochastic 两次最大差约 0.754。此检查仅隔离上述 dropout 分支，
不讨论真实 encoder BN 随机性，也不能将当前源码语义无条件归给所有旧 release。

因此当前 MC 更贴近“对未按同一 dropout 路径训练的分类特征做随机扰动”，其预测
互信息能否作为有效 epistemic 排序需要单独验证。此项是新发现的实现/估计语义风险，
不是已经证实造成全部旧实验下降的原因。直接改为 `self.training or stochastic` 会
改变 teacher 和 CE/KD 所有臂的训练配方，必须在新配对协议中验证，不能静默修改历史实现。

## 原因四：分类迁移和新类发现的目标不一致

known-label error proxy 不能告诉模型两个未知样本是否属于同一新类。仅给 known 类
KL 降权不会自动获得未知类别结构。严格 CE/KD 组关闭 discovery；其它组有 PU/rejection
等辅助目标，不能混在一起解释。score fusion、head 训练、teacher KD 加权也不是同一因素。

这解释了为什么有些实验的拒识提高、NMI/ARI 或 known utility 却下降；不是只看一个
AUROC 或 clustering ACC 就能决定整个方法好坏。

## 已试过的解释与排除重复工作

- seed2185：CE=73.80%，普通 KD(alpha=1)=70.07%，KD(alpha=0.5)=72.07%。减小 KD
  强度能缓和损害，但未超过 CE；不能把“再扫 alpha”当成未尝试方向。
- teacher 5→15 epochs 曾提高 top-1，但 NLL 恶化，未证明解决目标质量。
- seed2183 关闭 teacher uncertainty 辅助项使 accuracy 更高，但 NLL 更差；不能认定
  删除辅助项会全面改善教师。
- seed2197 known-only sealed monitor：CE=72.00%，online KD=69.00%，EMA KD≈70.13%；
  EMA 优于 online，但仍低于 CE。该 monitor 已用，不重新加载或用于调参。
- teacher-error repair、target repair、quality-aware、UA-DKD 已有负向/混合确认记录，
  本次不重新训练这些变体。

## 下一步优先级

1. CIFAR-100 主线的报告先固定严格 CE、普通 KD、不确定性 KD 的可比账本，并区分
   known-validation、历史 test 和 sealed monitor；Dogs 仅作额外 pilot。
2. 先审查 MC 训练/推理路径一致性及低成本合成回归测试；若修复，视为新配方因素。
   对新的 teacher recipe，先在独立 known 开发角色验证分类、概率质量和相对 CE 的互补性。
3. estimator 应先与简单置信基线比较排序能力及权重对错误 KD 梯度的作用；只有提出
   尚未重复且可检验的假设，才设计单个固定改动的配对试验。
4. 新方法不能继续按已经反复使用的 CIFAR test 选点；新 semantic class split 也不自动
   使相同 test 图像成为未见样本。评估用途需重新声明。

本次只完成诊断和记录，未修改模型/损失默认值、未启动新训练、未推送。

### 后续实现阶段（同日）

随后增加了默认关闭的 `--training-feature-dropout` 新配方开关、checkpoint mode/probability
绑定与数据无关的回归测试。53 个接线/契约相关测试和 44 个既有核心选定测试通过。
历史默认训练行为保留；尚未开展真实 teacher/student 训练，也没有声称该修正能提高指标。
实现契约、测试范围和下一次 teacher-only 配对问题见根目录
`CIFAR100_MC_DROPOUT_PREPARATION_20261216.md`。

## 主要依据

- `novel_discovery/models.py`、`pipeline.py`、`uncertainty_kd.py`。
- `analysis/team_a_teacher_quality_gate_s{42,123,3407}_20261126.json`。
- `analysis/team_a_teacher_uncertainty_alignment_20261125_s2173.json`。
- `docs/team_a_representation/uncertainty_kd_evidence_alignment_20261209.md`。
- `docs/team_a_representation/kd_scale_confirmation_20261128.md`。
- `docs/team_a_representation/teacher_uncertainty_shared_encoder_ablation_protocol_20261128.md`。
- `docs/team_a_representation/ema_kd_sealed_monitor_transfer_seed2197_protocol_20261206.md`。
