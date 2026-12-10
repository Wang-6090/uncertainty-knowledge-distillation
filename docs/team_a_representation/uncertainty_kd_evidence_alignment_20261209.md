# 不确定性估计与知识蒸馏证据对齐审计（2026-12-09）

## 审计目的与范围

围绕开题题目“基于不确定性知识蒸馏的新类发现方法”，对齐现有 uncertainty-KD 实现和已完成的主要实验，回答三件事：代码里的不确定性究竟表示什么；权重是否实际改变蒸馏；这种改变是否稳定改善完整新类发现。

本次只读源代码、实验日志、已保存 Markdown/JSON 结果及两份项目材料；没有重新加载模型或图像，没有读取新的未知/测试标签，没有训练、推理、建 split、改默认配置或提交推送。历史机器结果中报告的最终测试指标仅作为既有记录复核，不重新计算或据此调参。

## 对题目与实现的解释

开题正式题目为“基于不确定性知识蒸馏的新类发现方法”。开题正文提出不确定性估计、教师—学生知识迁移、未知检测和无监督新类聚类；中期进一步把 teacher uncertainty 用于逐样本 KD 加权，并将学生 uncertainty head、分类熵和 rejection score 分开说明。因此主假设应是“不确定性估计能否识别不可靠的教师知识，并使蒸馏改善端到端新类发现”，而不是仅证明某个不确定性分数存在或 KD loss 被执行。

代码中至少有三种不可混称的信号：

1. `head`：模型 uncertainty head 的监督目标默认来自 known-label true-class confidence（约为 `1 - p(true class)`）。它是由已知类分类输出监督的风险/置信代理；当前证据不足以把它直接称为严格分离的 aleatoric uncertainty。
2. `mc_epistemic`：MC dropout 预测互信息，即 predictive entropy 减期望 entropy，是代码对 epistemic uncertainty 的估计。它依赖模型 dropout 随机路径与有限 pass 数，不应表述成不带假设的真实 epistemic uncertainty。
3. `mc_predictive_entropy`：整体预测熵，同时混合模型不确定和样本歧义，不等同于 epistemic uncertainty。

full-KL uncertainty KD 使用 detached `exp(-u)` 逐样本权重；均值归一化版本控制 batch 总体 KD 尺度。故高不确定性样本获得较小 KD 权重，低不确定性样本获得较大权重。uncertainty-decoupled KD 则只对 DKD 的 conditional non-target 项加权，target-vs-rest 项保持不加权。学生 rejection uncertainty head 的训练/输出与上述 teacher KD 权重分属不同路径，不能把一处机制的收益归给另一处。

## 已有证据对齐

| 证据组 | 不确定性信号与比较 | 机制检查 | 完整发现结果 | 审计判断 |
|---|---|---|---|---|
| seeds 2074–2076 | learned teacher uncertainty，CE/KD 消融；主要臂共同保留一组 PU/rejection 辅助目标 | 权重非均匀、KD loss 非零；不应把 no-KD 臂称为纯 CE | uncertainty-KD 相对 standard-KD 的均值 AUROC `-0.0049`、AUPR `-0.0082`、unknown rejection `-2.21 pp`；ACC/NMI/ARI 均值仅小幅正向且逐 seed 混合 | 在该完整辅助管线下没有稳定端到端增益 |
| seeds 2077–2078 | learned uncertainty KD 三臂；其总结表还包含冻结模型上的 uncertainty score fusion | 配置和隔离检查通过 | uncertainty 相对 standard 的 AUROC、unknown rejection、known utility 方向随 seed 变化；NMI 的两 seed 均值提高，但单独不足以证明联合改善 | 训练 KD 与后续 score fusion 需分开解释；不可把融合收益直接归为 uncertainty-KD |
| seed 2079 | 严格 CE-only / standard-KD / uncertainty-KD，关闭 discovery、outlier、PU、rejection 训练 | 权重路径生效、KD 非零 | uncertainty 相对 standard：AUROC `+0.000851`、unknown rejection `+1.90 pp`，但 Auto-NMI `-0.021331`；相对 CE-only unknown rejection 仍低 `2.35 pp` | 有严格纯化对照，但只有一个 split；显示检测与聚类可相反，不支持稳定收益 |
| seeds 2114–2116 | teacher 4-pass MC-mean logits；用 MC epistemic 权重比较普通 KL | 权重生效但 ESS `0.999088–0.999967`，总体重分配很弱 | 平均 unknown rejection `+3.325 pp`、NMI `-0.008623`、Auto-K 绝对误差平均恶化 `0.333` 类；至少一 seed known acceptance 下降 `2 pp` | 拒识局部改善没有转成完整 GCD 提升；该 full-KL MC 分支已有停止结论 |
| seeds 2132–2134 | standard KL / unweighted DKD / 只门控 non-target 的 uncertainty-gated DKD；teacher source 为 MC epistemic | pilot 与确认期均有 KD 梯度、学生更新；确认期 ESS 仍约 `0.99994` | pilot 2132 方向较好；2133/2134 未复现。合并三 seed 后 U 相对 standard 的 AUROC `+0.002887`、unknown reject `+1.358 pp`，但 known accuracy `-0.795 pp`、OSCR `-0.495 pp`、NMI `-0.005`、ARI `-0.790 pp`；候选纯度基本不变 | “只门控非目标知识”更贴近关系迁移机制，但确认未通过晋级条件；不可继续当作待验证正结果 |
| 冻结 KD target-alignment 审计 | 五个既有 split 的 teacher uncertainty 分位与 student→teacher KL | Q5 高不确定组的 KL delta 五 split 全为正，Q1 低不确定组四/五为负 | 全体及 teacher-error 子组 KL delta 跨 split 变号；这证实样本跟随度被重排，不证明转移更有用 | 当前核心缺口更像“被降权的教师目标如何替换、其几何如何关联 novel classes”，不是权重未进代码 |

上述 seed 不是彼此独立的图像级重复：不同 semantic-hard 划分的 known 类重合较多，且 CIFAR-100 test 图像在项目历史中多次使用。因此这些结果足以支撑“当前机制没有显示稳健收益”的内部停止判断，不足以当作独立总体确认或统计显著性结论。

## 发现的报告风险与研究空缺

- “偶然/认知不确定性已建模”应限定为代码采用的具体代理。learned confidence/error proxy 不应直接标注为已校准 aleatoric uncertainty；MC dropout MI 也应称为该模型下的 epistemic 估计。
- “不确定性 KD 有效”不成立。现有证据只确认多个实现路径确实执行；full-KL 与 uncertainty-gated DKD 均未稳定通过完整发现结果门。
- 辅助目标不同的实验不能合并成一个 treatment effect。2074–2076 的 no-KD 不是 CE-only；2079 才是严格 CE-only，但只有一个 split。2077–2078 还叠加 evaluation-time uncertainty fusion，须单列。
- 旧 CIFAR test 结果不能继续用于选择 estimator、权重函数、Auto-K 或新方法。跨 seed 的类别/图像角色重叠也限制了把三四个 split 简单当独立重复的做法。
- 题目最贴切的下一问不是再试一个权重函数，而是验证“不确定性排序是否预测教师知识在学生/类别关系迁移中的可用性”。当前 known-only validation 仅显示 uncertainty 与分类错误有一定相关；这不等于它识别了对 novel discovery 有用的知识。

## 下一步决策

**不再启动 full-KL `exp(-u)` 或 UA-DKD 的新权重/系数搜索，也不把 Dogs 训练作为此问题的替代。** 只考虑对尚未与简单置信基线做统一资格比较的 MC epistemic / predictive entropy 候选，利用隔离的 known-only roles 检查其对 teacher error 的排序、校准和跨类别稳定性；learned uncertainty head 已有四个 split 的负向基线对照，不重复筛选。主指标、最低效应、配对不确定性估计和停止条件尚需闭合。此阶段只用 known labels 评估 teacher 信号，不训练学生、不读 novel/test 标签。

### 12 月 10 日协议可行性复核

去重检查发现，learned uncertainty head 已在 seeds 2173、2176、2180、2181 的 3,000-row known-validation 上与 max-softmax error baseline 同时报过 teacher-error AUROC。四个配对描述差值（head − baseline）分别为 `−0.0397`、`−0.0551`、`−0.0686`、`−0.0256`；四次均由简单基线占优。由于 split/图像角色有重叠，这不是总体显著性检验，但足以说明重新对同类 head 开筛选会重复已有负向比较，因此从新协议候选表移除 learned head。剩余尚未做同样统一比较的只有 MC epistemic 与 MC predictive entropy；过去 MC-KD 下游 no-go 不变，本筛选不会重开其权重训练。

四份已有 JSON 仅保留 3,000-row 的 summary/AUROC/分位，没有逐样本 paired scores，因此不能事后还原按类别的 bootstrap 差值区间或可信精度/功效估计。历史 error prevalence 与每类约 50-row 规模可作为规划背景，但不能当新 qualification role。协议需先决定是否接受 CIFAR 内部筛选（不能称外部独立确认），并解决剩余 MC source 的预设最小效应、区间精度及新 teacher/known-only role 账本；在这几项闭合前，不生成 split、不训练、不推理。当前修改见 [`uncertainty_estimator_qualification_protocol_draft_20261209.md`](uncertainty_estimator_qualification_protocol_draft_20261209.md)。

随后为样本量规划在 seed `2173/2176` 既有冻结 teacher 的 known-validation 各做三次独立 MC-seed 评分，每次 4 passes。每次评分做 500 次类别及类内图像两层 bootstrap，只输出 paired AUROC 差值分布宽度/跨 MC-seed 标准差，不看/报告点估计方向：3,000 行上 MI 的平均中央 90% bootstrap 宽度为 `0.0358/0.0359`，跨 seed SD 为 `0.0057/0.0122`；predictive entropy 平均宽度 `0.0130/0.0127`，跨 seed SD `0.0020/0.0011`。这两份验证集参与过 checkpoint selection，且 MC-seed 方差每个模型仅由三次重复估计，因此只作精度量级探针，不是资格评估或覆盖率保证。评分流程显式只构造 known-filtered CIFAR train view，未实例化或遍历 unknown/test view。结果说明“3,000 rows 是否足够”依赖预设最小效应、类别/图像采样及 MC 估计波动，不能只凭总样本数下结论。协议已补充这一预算限制和候选角色分配，仍保持未注册。详细数值与边界见资格筛选协议草案。

按每类 `10–100` 行做资格样本预算精度曲线后，发现区间定义取决于目标总体：固定当前 60 个 known classes 时，50/class 的 90% 图像 bootstrap 宽度约 MI `0.023`、predictive entropy `0.008–0.009`，100/class 时约 `0.016/0.006`；连类别一起重采样时，50/class 约 `0.035/0.013`，100/class 仍约 `0.032/0.012`。因此主分析应推断本 split 固定 known classes，并单列跨类别异质性敏感性；两层区间提示类间差异，不能表述为从 CIFAR-100 任意类总体抽样的 formal CI。该曲线每预算以 400 次分层 bootstrap、三个固定 4-pass MC realization 估计；仍是旧 validation 上的规划探针，未覆盖 teacher recipe/source role 方差，也不构成功效证明。`400/25/25/50` 角色预算尚未闭合，因为 25/class selection 是否足以稳定选 teacher checkpoint 也须审查。故下一步要明确最小可解释效应和角色精度目标，重审角色分配，再决定是否只作 CIFAR 内部筛选；当前不生成 split。

只有预先指定的信号在隔离 known-only 数据上显示足够且稳定的识别能力，才注册下一阶段 CE / standard-KD / uncertainty-KD 配对实验，并将发现评价放到可用的独立评估来源。若 estimator gate 未通过，则保留“uncertainty weighting 机制已实现、但未证实能促进 GCD”的结论；主线转为完整 GCD 框架的可靠评估，不继续搜索蒸馏权重。当前 CUB 数据尚未在本机完整获取；Stanford Dogs 仍有使用条款与协议前置条件，不能立即充当确认性来源。

本审计未新增训练、推理、split 或代码；仅新增本证据对齐记录。未提交或推送。
