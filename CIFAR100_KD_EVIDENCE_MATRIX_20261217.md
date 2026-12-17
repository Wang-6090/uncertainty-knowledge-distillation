# CIFAR-100 学生级不确定性 KD 证据矩阵（2026-12-17）

## 目的与口径

本文件把已有结果按“是否直接检验不确定性知识蒸馏能否改善新类发现”分层，确定接下来是否值得再训练。它是历史结果的证据整理，不是新的统计分析计划，也不把不同配方/数据集拼成单一总效应。

证据优先级：

1. CIFAR-100 同 split/seed/teacher/训练预算的学生配对，并完成检测、候选、Auto-K、聚类评价；
2. CIFAR-100 学生级完整发现对照，但数据角色、辅助目标或配方不同，分组解释；
3. Dogs 外部 pilot 和 CIFAR teacher-only 诊断仅作边界证据，不与 CIFAR 主结果合并。

## 证据矩阵

| 证据组 | 数据与比较 | 可比性/隔离情况 | 观察结果 | 对题目能支持的结论 |
|---|---|---|---|---|
| 历史 Auto-K 配对筛查 | CIFAR-100；固定 score、Auto-K 已输出 K 的记录；standard-KD 对 uncertainty-KD；53 个 score-protocol 配对单元、41 对 student checkpoint、32 个 split-seed 块 | 只纳入可映射到 `joint_discovery=false` 的来源候选；排除已知 open-label score-selection；真实 novel 类数仅事后计 Auto-K 误差。多条共享 checkpoint/seed 家族，不是 53 个独立重复 | uncertainty−standard：Auto-K 绝对误差 −0.08 类；ACC +0.23 pp；NMI −0.06 pp；ARI +0.35 pp；AUROC +0.04 pp；AUPR −0.01 pp；FPR95 −0.12 pp；未知拒绝率 −0.17 pp。32 个块中 Auto-K 误差 15 优、13 劣、4 平 | 平均数值接近，方向分散；不支持 uncertainty-KD 有稳定整体收益。属于历史筛查，不能当预注册确认或显著性检验 |
| Learned-head uncertainty KD，seed 2074–2076 | CIFAR-100 semantic-hard；CE/KD 消融；其他 PU/rejection 辅助目标共享 | 三 seed 内配对，known-only checkpoint selection 与阈值；no-KD 臂仍保留辅助目标，不能叫纯 CE | 对 standard-KD 的平均 AUROC −0.0049、AUPR −0.0082、unknown rejection −2.21 pp；聚类指标均值略正，但逐 seed 混合 | 权重实现确实进入 KD，但完整发现端点未形成共同改善 |
| Learned-head uncertainty KD，seed 2077–2078 | CIFAR-100；standard 与 uncertainty KD，另有冻结模型 score-fusion 分析 | KD 与推理期融合是不同因素，必须分开；不能把融合收益记到训练 KD | AUROC、unknown rejection、known utility 随 seed 改变；NMI 两 seed 均值提高，但其他端点不一致 | 不足以确认端到端收益；不可将 detection fusion 结果归因于 uncertainty-KD |
| Learned-head uncertainty KD，seed 2079 | CIFAR-100；严格 CE-only / standard-KD / uncertainty-KD | 关闭 discovery、outlier、PU、rejection 训练，是较干净的 KD 消融；但只有一个 split，且完整发现能力受限 | uncertainty 相对 standard：AUROC +0.000851、unknown rejection +1.90 pp、Auto-NMI −0.021331；相对 CE-only unknown rejection 仍低 2.35 pp | 直接显示检测与聚类可反向变化；单 split 不支持稳定收益 |
| MC-epistemic full-KL KD，seed 2114–2116 | CIFAR-100；standard 对 MC-epistemic weighting，teacher 使用 4-pass MC-mean logits | 三 split 配对；Auto-K；MC 权重 ESS 约 0.999088–0.999967，权重重分配很弱 | 平均 unknown rejection +3.325 pp，但 NMI −0.008623，Auto-K 绝对误差平均恶化 0.333 类；至少一 seed known acceptance 下降 2 pp | 局部拒识提高没有转成整体聚类/Auto-K 改善；该 full-KL MC 分支已具备 no-go 证据 |
| MC-epistemic gated-DKD，seed 2132–2134 | CIFAR-100；standard KL / unweighted DKD / uncertainty-gated non-target DKD | pilot 与确认 seed 分开看；确认期有有效梯度和更新，但 ESS 仍约 0.99994 | 三 seed 合并 U−standard：AUROC +0.002887、unknown reject +1.358 pp；known accuracy −0.795 pp、OSCR −0.495 pp、NMI −0.005、ARI −0.790 pp；候选纯度基本不变 | 机制与 full-KL 不同，但确认结果未过完整发现联合晋级条件；不应仅凭 AUROC 继续推进 |
| Stanford Dogs Pilot-C 四臂 | Dogs；CE、standard-KD、head-UKD、MC-KD；单 split/seed | 外部补充 pilot；同一冻结 teacher 和 sealed final 协议。聚类对混合候选计分，不是 unknown-only；known accuracy 已有独立映射更正 | head-UKD 对 standard-KD：AUROC +0.0187、FPR95 −1.56 pp、未知覆盖 +2.04 pp、候选纯度 +9.81 pp；但候选未知覆盖仅 7.40%，混合池 ARI 约 0.0045。MC-KD 也未显示可靠聚类提升 | 有检测方向信号但发现入口/聚类效果弱；Dogs 不能替代 CIFAR 主实验，也不与 CIFAR 差值合并 |
| CIFAR feature-dropout teacher，seed 2196/2197 | T0/T1 teacher-only 配对；T1 训练期开 feature dropout | seed2196/2197 分属不同硬件/软件与 role 方案；每轮内部 T0/T1 配对有效，但跨轮不作严格同条件推断。两轮均无 student KD | T1 分类/NLL/Brier 有描述性改善；MI error-AUROC 仍低于 max-softmax，`exp(-MI)` 诊断 ESS 近 1 | 只说明 teacher 正则化与 MC 信号诊断；不证明 uncertainty-KD 或新类发现收益，暂不启 MC-weighted student KD |

## 汇总判定

- **K-free 边界：** 既有历史 Auto-K 配对筛查排除了显式 joint-discovery 来源候选与已确认的 open-label 自动选分记录；但有 unresolved 来源的结果必须继续排除。配置盘点数量不是合格实验数量。
- **训练因果证据：** 多组学生级实验已确认不确定性权重能改变 KD 样本权重/拒识行为；关键缺口不是实现没生效，而是变化没有稳定传到候选质量、Auto-K 和聚类。
- **整体收益：** 目前没有一组跨 seed 证据显示检测、候选、Auto-K 和聚类共同改善。历史筛查的宏平均近零且异向；单组局部正值不能升格为方法结论。
- **最近两轮 dropout：** 仍是 teacher-only 前置诊断。MC 指标没有胜过 max-softmax 且权重近乎均匀，当前不应启动该 MC 权重下的 student KD。
- **主题方向：** 没有证据表明研究偏题；但近期连续做 teacher-only dropout 会使工作重心离题目核心过远。 Dogs pilot 覆盖更完整链路，但只作外部辅助结果。

## 决策与下一步

**当前决定：不新增同类 uncertainty 权重、系数或 MC-pass 扫描；不因 Dogs 的局部检测改善而重跑相同四臂。** 继续训练前应先拿到一个机制上不同、且有数据依据的新信息来源，能够针对“候选池覆盖/污染或新类表征”这一瓶颈提出单一假设；训练对照必须在 CIFAR-100 主线上做 matched CE、standard-KD 与 treatment，并采用相同 K-free discovery/Auto-K 与聚类评估。若暂时没有合格新机制或未使用的评估角色，就先保留 no-go 结论，不制造新 seed 来重复同一配方。

下一项本地工作应是把已有 CIFAR 结果进一步按**同一主协议与候选/聚类端点**筛成可引用的主结果集，明确每个模型的训练来源、固定 score、候选池规则、Auto-K 输入、真实 K 的使用时点和结果文件绑定。任何来源 unresolved 或只报告分类/检测的记录均不得进入主结果表。确认这份主结果集后，再决定是否需要外部数据或重新设计发现阶段的训练目标。

本轮只读已有审计文件与记录，没有加载图像/checkpoint、没有重跑推理、没有新建 split、没有训练，也没有改模型/配置。

## 依据

- [`uncertainty_kd_evidence_alignment_20261209.md`](docs/team_a_representation/uncertainty_kd_evidence_alignment_20261209.md)
- [`auto_k_historical_score_boundary_recheck_20261210.md`](docs/team_a_representation/auto_k_historical_score_boundary_recheck_20261210.md)
- [`uncertainty_source_matched_kd_contract_20261212.md`](docs/team_a_representation/uncertainty_source_matched_kd_contract_20261212.md)
- [`CIFAR100_MC_DROPOUT_REPLICATION_RESULT_20261217.md`](CIFAR100_MC_DROPOUT_REPLICATION_RESULT_20261217.md)
- [`STANFORD_DOGS_PILOT_C_EVALUATION_20261216.md`](STANFORD_DOGS_PILOT_C_EVALUATION_20261216.md)
