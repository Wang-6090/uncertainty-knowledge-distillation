# GCD 主线候选：Reliable Confidence Alignment 文献与本地适配审查（2026-12-10）

## 目的与结论

从已停止重复搜索的 scalar uncertainty-KD 和 teacher-error 前置资格审计回到开题主线：不确定性知识迁移是否能改善完整新类发现。检索到 ICML 2026 的 Yu et al., *Reliable Confidence Alignment for Generalized Category Discovery*（RCA）。该文直接研究 GCD 中熵正则造成的 known-old 置信度压低，并用 evidential/Dirichlet 分布在 labeled anchor 与 mixed unlabeled pool 之间传递置信结构；这比继续改 `exp(-u)` 权重更贴近新类发现训练本身。

**结论：RCA 是强相关的研究候选，但论文原方法不能直接移植到本项目。** 原方法的 SimGCD 分类头将总类别数 `K_old + K_new` 作为已知值；本项目中期边界要求 novel 类数量由候选池 Auto-K 估计，不可输入训练头。把 RCA 原样用于 CIFAR-100 60/40 并设 100 个输出，等于给模型 oracle 新类数，违反当前主线协议。可以继续研究 K-free 的 RCA-inspired evidential transfer，但这属于需要单独定义的新适配；本轮没有实现或训练。

## 与已有工作的连续性和区别

现有实验大多先训练 known-only teacher/student，再冻结模型完成检测、候选和聚类。scalar teacher uncertainty、uncertainty-DKD、target repair、Born-Again KD 等方向都已执行；完整候选发现指标没有稳定共同改善。2026-12-06 的 fresh split seed 2202 显示 Born-Again KD 的检测 AUC/AUPR、FPR95 和候选纯度略升，但 candidate-only novel ACC/NMI/ARI 下降，Auto-K 绝对误差仍为 7。中期报告将当前关键问题概括为语义近邻的新类与 known 支持区域重叠、漏检/误检污染聚类；只在已知类分类分数上筛估计器不能直接解决这一段。

RCA 改变的是训练目标的作用位置：

1. **RAC（可靠置信锚点）**：在已标注 known 数据上，把分类输出映射为 Dirichlet evidence，优化已知标签期望风险及相对均匀 Dirichlet 先验的 KL 正则，形成类别预测和预测 vacuity 的联合表示。
2. **CCA（跨视图置信度对齐）**：对同一个 unlabeled 样本的 teacher/student 不同增强视图，同时匹配 Dirichlet 均值分布的一阶 KL 和浓度参数的二阶 Dirichlet KL。论文将它作为参数化 GCD 的联合训练项，目的在维持 old-class labeled 与 unlabeled 的置信结构。

RCA 的 CIFAR-100 表中，SimGCD `All/Old/New=79.4/78.4/81.6`，加入 RCA 后 `82.9/83.2/82.2`；其 ablation 中 RAC 单模块已经贡献了大部分 known 提升，CCA 再带来较小增量。此结果提示证据分布建模和跨视图传递值得研究；它不是本项目 K-free 协议的实证结果，也不是对本地 uncertainty-KD 的直接复现。

## 方法与协议核查

- **类别数假设冲突。** 论文 appendix 对 SimGCD classifier 明确采用预知的总输出类别数 `K`；其 CIFAR-100 标准设置为 80 old 类、100 total 类。RAC 的 Dirichlet head 对应 old 类数；CCA 的全类别 Dirichlet 分类输出仍依赖总 `K`。本项目已知 60 类、未知 40 类的拆分不能把 `K_new=40` 输入模型；Auto-K 必须在冻结候选之后独立估计。
- **本地训练入口具备部分基础接口。** `train_student` 可接 mixed discovery loader；mixed pool 默认只给训练器两个图像视图，不返回 known/novel metadata。已有 `alpha_discovery_known_consistency` 通过 EMA teacher 的两视图预测一致性及置信门选择伪-known anchor，再对 student 两视图施加 known pseudo-label consistency；因此 RCA 一阶伪标签一致性已有相邻实现，不能当作空白。
- **实质差异集中在 evidential 表示和二阶对齐。** 本地 `UKDNet` 输出 known logits、标量 learned uncertainty 与独立 rejection 输出，没有每类 evidence vector、Dirichlet concentration 或二阶分布 KL。RCA 的核心实现需要先定义这些量和优化器/梯度路径，不能通过把现有 scalar uncertainty 名称改成 epistemic/evidence 来冒充等价实现。
- **K-free 适配要解决语义边界。** 可研究的契约是固定 `K_known + 1` 输出：known evidence 加单个 pooled reject/novel evidence；新类细分继续完全交给冻结后的特征候选和 Auto-K。这样不输入 `K_new`，但与论文的全类别 Dirichlet CCA 不同。若在整个 mixed pool 上直接对齐 known-class Dirichlet，会把真正 novel 类压进 known 分布；若仅选择伪-known pool 行，一阶机制与现有 confidence-gated consistency 重叠。必须在方法定义中明确 evidence、pooled unknown mass、known-anchor 选择以及未知候选 feature/clustering 如何不被该目标压坏。
- **资源与训练预算不同。** 论文使用 DINO ViT-B/16、只微调末 block、batch 128、200 epochs，投影维度 65,536。本地近期 ResNet-18/CIFAR 流程的骨干、分辨率、epoch 和 K-free 检测/聚类读出不同；论文数字不能作为本地效果预期。PMLR 官方论文页没有提供方法代码入口；按精确标题检索 GitHub repository 没有结果，本轮不声称已找到官方实现。

## 下一阶段的单一研究问题

若继续这一方向，应把假设写为：**在不提供 novel 类数、且不读取 unlabeled pool 标签的前提下，K-free evidential confidence transfer 能否减少 known-old 样本被拒成 novel 的同时，维持候选池的 novel purity、候选-only 聚类和 Auto-K？**

建议从一项最小可识别的适配开始，而非复现论文整套 ViT+SimGCD：保留项目固定的已知分类、独立 rejection、feature candidate 与 Auto-K；研究 `K_known + pooled unknown` evidence 是否可以为 mixed pool 做置信迁移。处理臂应将现行 matched CE/standard-KD 与单一 evidential-transfer treatment 配对，数据角色和学生初始化一致。主端点评价应覆盖完整 detection→candidate→Auto-K→cluster，并保留 known utility；只提高旧类 accuracy 或校准不构成成功。

在起草训练协议前必须先定清：

1. `K_known+1` Dirichlet 如何由分类和 rejection 输出构造，正 evidence 约束及 scalar confidence 的训练/蒸馏目标；
2. cross-view teacher 是否是冻结 teacher 或 EMA student，以及第二阶 KL 如何 stop-gradient、避免教师和学生共同塌缩；
3. mixed unlabeled pool 上哪些 rows 可接受 known anchor 一致性，如何防止筛选门错过低置信 known 样本或把 novel pool 变成强制 known 类蒸馏；
4. 单一训练效应、参数预算、checkpoint/known-only selection 规则、sealed-label 流程与 candidate-only clustering 主终点；
5. CIFAR 仅属内部 screen：其测试图像过去已经反复用于项目分析。Stanford Dogs 的许可尚未核实，CUB 下载未完整，当前没有合格的独立确认来源。外部数据门未解决时，任何 CIFAR 运行必须标作探索，不反向挑方法或调阈值。

## 当前决定与工作记录

RCA 把主线问题从“如何更好地估计教师已知类错误”拉回到“置信度信息怎样在 GCD mixed pool 中传递，并影响 old/new 边界与候选发现”。这是有价值的方向更新。由于论文总 K 假设和本项目 Auto-K 要求冲突，且 K-free 证据映射尚未定义，当前只完成方法/接口审查；不将摘要改写成已解决方案，也不启动训练。下一阶段应先完成上述 `K_known+1` 方法合同，并和现有 `alpha_discovery_known_consistency` 做逐项去重，再决定是否写 loss/runner。

## 来源

- Yu et al., *Reliable Confidence Alignment for Generalized Category Discovery*, ICML 2026, PMLR 306, pp. 150255–150270. [Official PMLR paper page](https://proceedings.mlr.press/v306/yu26l.html).
- 本地边界与既有结论：`cpf_project_scope_kfree_integration_audit_20261207.md`、`born_again_fresh_split_gcd_confirmation_protocol_20261206_s2202.md`、中期报告的开题范围与 GCD 评价要求。

本次只读论文及本地协议/训练接口；没有读 CIFAR/Stanford Dogs 图像或 unknown/test labels，没有生成 split、改代码、训练或推理。

## 后续接口去重核查：现有损失与 RCA 的真实差别（2026-12-10）

逐行核查 `alpha_discovery_known_consistency` 后，确认它不是完整的 RCA，但不能把 RCA 的一阶部分再当作新方法：

- 当前实现只接受 `discovery_pool_mode="mixed"`。目标由冻结 teacher 或 EMA 在两增强视图产生；两视图 argmax 必须一致，均值最大 softmax 概率达到阈值，并可追加 known prototype/kNN support 门和标量 uncertainty 上限。该 mask 只用于选样；可选的 label-diagnostics 被关闭时训练 loader 不提供真实 known/novel metadata。
- 通过门控后，teacher 的共同类别作为 detached hard pseudo-label，student 两视图各自做 known-class cross-entropy，取均值。它没有 Dirichlet 参数、evidence/vacuity 变量、类别浓度监督或二阶 Dirichlet KL；也没有把 novel mass 单独建模。因此它是 pseudo-known cross-view CE，不是 RCA CCA 的二阶浓度对齐。
- 模型的 `uncertainty` 是 sigmoid 标量风险分数；可选 rejection classifier 是 `K_known` 维分类器，不是 pooled unknown logit。不能未经语义定义就把 `uncertainty` 当成第 `K_known+1` 个 Dirichlet evidence，更不能以 `1-u` 充当 novel evidence：现有训练目标并未保证它是已知/新类后验质量。

因此，一个可信的 K-free 新机制不能只在相同 pseudo-known mask 上增加另一种跨视图 CE/KL（重复已有功能）；也不能把同一个 `K_known` 分布匹配施加给全 mixed pool（会将 novel 样本拉向 known 类）。若要继续 RCA-inspired 方向，下一项必须先定义可识别的 pooled-novel mass 信号及训练监督来源，再规定其如何与 known evidence、分类 logits 和冻结候选 Auto-K 分离；否则方法层面 no-go，不加新 head、不跑 ablation。Auto-K 门控解耦已在 `run_discovery` 落地且有合成不变性回归测试：`num_novel` 已改为可选，Auto 路径不接收它；主评估调用仅在显式 oracle-K 时传值。使用 `--cluster-feature novel/unified` 或 joint novel head 的分支仍可能依赖预先构造的 novel head/K，不属于本次已证明的 K-free 主协议；当前推荐的普通 feature/projection + `cluster_k=auto` 路径才是本次验证对象。

### Auto-K 特征输入的 K-free guard（2026-12-10）

进一步沿特征生成链确认：`novel/unified` 并非普通嵌入，而是 `NovelPrototypeHead` 的类别概率输出；头部维度由训练/检查点配置决定，通常编码预设的 novel K。即便 selector 不接收整数 `num_novel`，将这些概率向量作为 Auto-K 几何仍会经特征维度泄露该先验。因此 `run_discovery` 与 `discover` CLI 已拒绝 Auto-K 搭配 `novel`、`novel_pca`、`unified`、`unified_pca`；显式 oracle-K 路径仍可用于单独诊断，但不能作为 K-free 结果。主协议候选特征限定为不依赖 novel-head 类别宽度的 `feature/projection/structure`（及 PCA 变体），且仍需按各自训练来源确认其未使用 novel K。合成回归覆盖 head-derived 输入拒绝、CLI 在数据加载前拒绝以及普通特征 Auto-K 不依赖真实 K；三个聚焦测试文件 22 passed，加 CLI 入口回归共 23 passed；DiscoveryReport/AutoClusterSelection 相关过滤测试另 11 passed。编译和 diff 检查通过，未运行训练或真实数据实验。

### 普通表示的训练来源核查（2026-12-10）

静态追踪 `UKDNet.forward` 与训练损失后，普通 `features` 是 backbone 输出；`projections` 是由固定 `proj_dim` 控制的归一化投影；`structure_features` 是独立 `structure_feature_dim` 控制的投影（未启用时回退为 backbone feature）。known classifier 仅有已知类输出；structure supervised-contrastive objective 的标签来自 known labeled batch。因此这些模块的**输出形状/相应局部目标**不需要 novel K。

但本仓库另有 `--joint-discovery`：以 `joint_num_novel` 创建 NovelPrototypeHead 并将其纳入联合优化；共享 encoder 会受该固定 novel-head 目标影响，所有上述表示均可能间接受到 K 先验。当前 student checkpoint 将 head state 存为 `joint_novel_head`；`discover` 的 Auto-K 路径现拒绝含非空此字段的 checkpoint，oracle 路径保留供诊断。新增回归验证该 guard 与 oracle 例外。

这是可检测的来源筛查，不是对历史 artifact 的完整证明：旧 checkpoint、手工导出的权重或外部 checkpoint 若缺少 `joint_novel_head` 字段，字段缺失不证明训练时没有使用 novel K，需回查对应 config/记录。故“feature/projection/structure + Auto-K”是必要输入条件之一，但 checkpoint provenance 仍是独立资格条件；当前未把任一未核实旧 checkpoint 宣告为合格。label-isolation 测试文件 11 passed，编译及 diff 检查通过；未训练或访问真实数据。

### 历史 Auto-K 来源盘点与严格 gate（2026-12-10）

对本地 `runs/` 中配置按 `student_ckpt` 路径做只读交叉索引：963 份 student configs 中 913 份显式 `joint_discovery=false`、49 份 true、1 份缺字段；1,483 份 discovery configs 中 1,394 份 Auto-K。1,365 份 Auto-K 可匹配来源，其中 1,335 份为 false、30 份为 true；剩余 29 份 unresolved。30 份 joint Auto-K 全部使用 `projection_pca`，这证实特征本身普通不代表训练来源合格。旧输出均不修改，30 份排除出 K-free 主协议，unresolved 项也不默认合格。

代码现给新 student 最终和 epoch checkpoint 嵌入 `training_provenance`。Auto-K discover 检查该字段，或回退同目录 student training config；只有显式 false 放行。显式 true 及缺失/不可判定来源都失败关闭；oracle-K 可用于历史诊断但不得作为 K-free 结果。来源未知时在数据集构造前失败；更换未知类真实标签身份不会改变 Auto-K 的所选 K 与聚类预测。另阻断 novel-head 派生拒识分数直接用于 Auto-K，以及外部 novel head 参与 Auto-K 的自动打分选择。`tests/test_discovery_label_isolation.py` 23 passed，Auto-K 三文件聚焦 suite 30 passed（1 项既有 sklearn warning），完整 `tests/test_core_behaviors.py` 338 passed（1 项既有 tensor-scalar warning），编译、diff 检查通过。完整配置盘点见 [`auto_k_checkpoint_provenance_audit_20261210.md`](auto_k_checkpoint_provenance_audit_20261210.md)。

## 历史 Auto-K 与 KD 配对证据更新（2026-12-10）

后来对 1,394 个历史 Auto-K 配置进行了可复现来源映射，得到 1,340 个明确 `joint_discovery=false`、28 个 true、18 个缺 joint flag、8 个无法映射训练配置。该结果没有复现本节上方首次盘点的 1,335/30/29；后续记录已注明差异未查明，首次统计不再作为资格计数引用。历史配置中未发现显式 novel-head score mode；唯一确认使用 open-validation 标签自动选分的 K 输出仅作 diagnostic-only。

在 444 个固定分数、Auto-K 已输出整数且来源显式 non-joint 的 CIFAR-100 结果中，按同 split、seed、score、selector、聚类方法、teacher 和非 KD 训练配置筛得 53 个 standard/uncertainty 配对单元，覆盖 32 个 split-seed。Auto-K 绝对误差宏平均为 5.39 对 5.31 类，聚类和检测次指标方向不统一。该回顾筛查不支持立即重开 scalar uncertainty-KD 调参/训练；完整方法与限制见 [`auto_k_historical_score_boundary_recheck_20261210.md`](auto_k_historical_score_boundary_recheck_20261210.md)。

## K-free RCA 候选的合同草案与准入边界（2026-12-11）

当前能提出的最低限度合同如下，仍是设计草案，不是已实现方法：

1. 模型类别维度固定为 `K_known + 1`：前 `K_known` 个是已知类别，额外一个输出只表示 pooled reject/unknown；不得创建 novel prototypes 或把 `K_new` 输入训练、候选筛选、打分选择、聚类器。
2. Dirichlet evidence/浓度只解释已知类别置信结构；pooled reject 是独立 knownness 量。不能把现有 sigmoid uncertainty 或 Dirichlet vacuity 直接叫作“新类后验概率”。若使用拒识输出训练，可评估现有 known-only calibration 与 PU 目标；必须记录已知先验来源，并避免用 unknown/test 标签确定它。
3. 任何 known-class 分布/浓度对齐只允许施加在有独立 knownness 依据的 known anchors 上；低置信 mixed 样本不得被强制拉向某个已知类。最终新类仍由冻结普通 feature/projection 候选与 Auto-K 得出。
4. 相对本地 `alpha_discovery_known_consistency` 的唯一新增假设应是“可靠性/浓度二阶对齐提供 hard pseudo-label cross-view CE 没有的信息”。实验必须让两臂共享 teacher、anchor gate、PU/rejection loss、数据、训练预算和 inference protocol，并以相同 anchors 上的 soft-logit KD 对照，才能归因到浓度对齐。

合同仍有两个未解决的准入问题：本地 teacher 输出 logits 与一个 sigmoid 风险分数，没有 Dirichlet evidence/concentration；如何从只经过 known-only 数据的 teacher 得到固定且可校准的浓度目标尚无证据。现有 learned uncertainty head 在已做的 teacher-error 比较中不如简单置信基线，因此不能直接拿它充当浓度。其次，knownness/anchor gate 必须来自独立已知数据角色，且证明不会把大量语义近邻 novel 样本错误吸进 known anchors；否则二阶对齐只是重复现有 pseudo-known CE 并可能加剧边界污染。

因此现在不写训练 loss、不生成 seed 2203、不启动 CIFAR 训练。seed 2202 已用于 fresh-split GCD 评估，seed 3407 也出现在现有 paired run 中；不能把它们或其他已有 split 当作未使用输入。当前没有文档证明存在 unused fresh split–teacher pair。Stanford Dogs 数据许可尚未完成核实，CUB 未完整获取。先解决浓度目标来源、anchor-role 隔离和外部确认数据资格，再决定是否进入 synthetic integration tests 与 fresh-split 注册。若这些条件不能满足，RCA-K-free 适配应保持 no-go，主结论保留为“已实现不确定性 KD，但尚未证明能稳定改善完整 GCD”。

## Dirichlet 浓度目标的可识别性审查（2026-12-11）

对“从现有 known-only teacher 输出构造浓度目标”做数学与数据角色审查。teacher logits 经 softmax 得到均值向量 `p` 后，所有 `alpha = S p`（任意 `S > 0`）都有相同 Dirichlet 均值；logits 本身不识别总浓度 `S = sum(alpha)`。`S` 决定 Dirichlet 方差/预测不确定性，因此不能把 `softmax(logits)` 唯一转换为完整 Dirichlet target。

可想到的 `S` 来源有三类，但都不能直接充当论文 RCA 的等价目标：

| 浓度来源 | 可得到什么 | 主要问题 | 当前判断 |
|---|---|---|---|
| 固定常数或由 max-softmax/熵映射 | 每个样本一个确定的 `S` | 是对已有 logits 置信度的重编码；没有新增 teacher 信息，映射 scale/shape 需任意设定或调参 | 不值得直接训练 |
| known-only calibration 标签拟合 `S(x)` | 预测正确率/错误风险的校准浓度 | 变成已知类错误校准器；只能在校准角色评估，不能推断 mixed unknownness；同一角色拟合并报告效能会泄漏 | 可先做只读资格核验，但现成角色已参与历史模型选择，不能充当新确认角色 |
| teacher evidence head 以 known labels 训练 | 可学习每类 evidence 与总浓度 | 属于新 teacher 训练目标，需定义 evidential risk/KL、抗过度自信正则和 checkpoint 选择；不再是“从现有 teacher 得目标”，需要新的 teacher recipe 和 split | 当前输入/预算不足，不启动 |

如果校准路线未来获准进入，最少需要训练、校准、选择、最终 known-only audit 角色分开；所有样本只来自 known training split。主要比较应是 max-softmax/温度校准与 calibrated correctness；同时报告 classwise Brier/NLL、ECE 或 reliability curve、错误排序 AUROC、concentration 与正确率的单调关系及跨类别最差/覆盖。即使这道 known-only 门通过，也只证明 `S(x)` 能描述已知预测可靠性，不证明它能识别 novel 样本或减少聚类污染。

Anchor gate 存在独立识别问题：已知校准器在 mixed pool 上给出的是“teacher 对该样本会答对的估计”，不是“该样本属于 known”的概率。语义近邻 novel 可能被高置信吸入 anchors；单靠 known-only 数据无法估计这种 contamination。必须先有预注册的候选/knownness 选择规则，再用 sealed discovery pool 一次性评估 anchor precision/coverage 与新类候选损害；这些标签不得反馈到 gate、checkpoint 或超参数选择。当前未知/测试角色已反复用于项目开发，外部未触碰评估集尚未取得，所以不能用现有 CIFAR 历史冒充确认。

因此，本轮的前置门结论是：现有 teacher logits 能给 Dirichlet mean，不能给可识别的 teacher concentration；known-only 校准浓度至多重述 classifiability，不能单独提供 unknownness。继续的第一项可执行工作应审计“是否已有完全独立且未用于 teacher/checkpoint/方法选择的 known calibration role”；若没有，停止 RCA 浓度路线，优先取得合格外部数据/新 teacher 输入，而不是添加任意公式或启动 fresh CIFAR 调参。
