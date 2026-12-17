# GCD 新方法与研究思路筛查（2026-12-17）

## 目的与结论

针对目前“uncertainty-KD 的收益未稳定传到完整新类发现、候选覆盖低且混合池污染高”的结果，检索并筛查不同机制的 GCD 方法，判断哪些值得本项目继续研究。筛选约束是：不向模型提供真实 novel 类数；novel labels 只用于最终回顾评价；数据集优先 CIFAR-100；新方向必须区别于已做的置信度加权、常规对比学习、原型/关系 KD 和候选后处理。

**本轮没有找到可以不加审查直接移植并开训的现成方法。** 多篇表面相关论文依赖 oracle 总类别数、用验证标签选择聚类数，或其主要组件已被本地工作覆盖。新发现中最有即时价值的是 FATE-GCD 的“聚类评估视图会影响方法差值”审计思想；它是实验比较方法，不是一个新 KD loss。较有研究潜力但需要重新定义 K-free 合同的方向，是把 known 类原型关系作为 unlabeled pool 的软结构信号，并由 teacher 可靠性控制信息迁移，而不是把样本硬伪标为某个 known 类。

## 文献候选筛查

| 文献 | 机制与潜在价值 | 与本项目的冲突/重叠 | 决定 |
|---|---|---|---|
| Yan et al., **FATE-GCD: Auditing How Re-Clustering Changes Method Comparisons in GCD**, arXiv:2612.24202 (2026-12-15; 页面标记 AAAI 2027 接收) | 四格 transported-evaluator 审计：分别在两个表示视图上拟合聚类 evaluator，再交叉应用到两视图；报告显示只改变拟合视图就可能改变方法差值甚至领先者。适合提醒我们把“候选池变化”和“同一批样本表征/聚类变化”拆开分析。 | 它不提出 uncertainty-KD 或候选发现训练算法；其公开摘要不能证明适用于本项目的 K-free candidate-only Auto-K。Dogs Pilot-C 已封存一次 final，不能为做此分析再次使用 sealed final 标签。 | **作为后续评估设计参考，不作为模型方法。** CIFAR 新研究中预先同时报告各臂完整 pipeline 结果和同一固定样本集合的表征条件诊断；条件诊断只解释机制，不用于选参/晋级。当前 sealed Dogs final 不重开。 |
| Choi et al., **Contrastive Mean-Shift Learning for GCD (CMS)**, CVPR 2024, arXiv:2404.09451 | Mean-shift 邻域聚合后做对比更新，直接针对聚类友好表示，论文也报告不输入真实总 K 的结果；与“只在已知分类损失上做 KD”的研究对象不同。官方仓库 `sua-choi/CMS`。 | 本地已完成 CMS 源码审计：训练中按验证集聚类 accuracy 选估计 K/checkpoint，默认路径还把 CIFAR test labels 用于这一步；没有 label-free Auto-K。与当前要求冲突，且本地已有较多邻域/KNN/对比目标，不宜复制近邻机制后称新发现。论文自述“不用 GT K”不足以证明中期的严格无标签 Auto-K 边界。 | **不复现、不移植原仓库。** 如仅保留 mean-shift 为思想，必须重写 K-free selector/选点流程并作为新方法适配，不能引用原方法的数字作为预期或复现结果。 |
| Rastegar et al., **SelEx: Self-Expertise in Fine-Grained GCD**, ECCV 2024, arXiv:2408.14371; 官方 repo 声明 MIT | 层级伪标签与 supervised/unsupervised self-expertise，目标是细粒度类间区分；可与 Dogs/CUB 的细粒度语义相关。官方 README 于 2026-11 记录修复过 hierarchical pseudo-label 的 loader-order label leak。 | 论文附录明确以 `K=|Y_U|` 构造 known+novel 聚类中心/半监督 K-means；还假设类别均衡。即使当前仓库有修 bug 的记录，核心类别数假设仍违反 K-free，且代码曾有标签顺序错误，须固定 commit 后才可审查。项目已做 SupCon、pseudo-label consistency 与类似跨视图信号。 | **不进入 CIFAR K-free 主实验。** 可列入相关工作或细粒度对照候选；若日后审查，应先从固定 commit 逐项核实代码/标签流，并去掉 oracle K 后将其视为新适配，而非官方方法复现。 |
| Xu et al., **Relational Retrieval: Leveraging Known-Novel Interactions for GCD (RPC)**, ICMR 2026, arXiv:2605.09420 | OVA known/novel 软分解、已知类别行为对齐、unlabeled 样本对 known prototypes 的关系模式一致性；概念上能把教师知识由类别 logits 扩到类别关系，和 uncertainty-KD 题目有连接。 | 论文问题定义明确假设 `K=|Y_U|` 预先已知；目前有限公开检索未定位官方代码。关系/原型/拒识和跨池一致性也与项目既有 ReLKD、relational KD、PU/rejection、`alpha_discovery_known_consistency` 有相邻重叠。 | **原方法不符合 K-free。** 只保留“novel 样本可按已知原型的关系签名获得软结构信息”作为待研究假设；需要只使用 K_known 维关系、不引入 novel 输出头，且补充来源/教师资格和数据角色后才可立项。 |
| Liu et al., **InfoSculpt**, arXiv:2601.10098 | 用已知标签上的 category-level CMI 与 mixed unlabeled pool 上 instance-level CMI 联合压缩增强噪声，直接将表示训练移到完整 GCD 数据流。 | 本地 12/05 已筛查：核心 instance-level 目标必须接触 mixed known/unlabeled pool，不能拆作 known-only teacher 试验；当前项目已有双视图 NT-Xent/一致性，复制其一般增强不变性主张会重复。该轮有限检索未找到明确官方实现。 | **不重复 Team A known-only 版本。** 若 discovery 侧负责人愿意接手，可单独评估其独有 CMI 项，且先查 K 假设、验证标签作用和实现许可；不把它说成 uncertainty-KD 已验证。 |
| Li et al., **ImbaGCD**, arXiv:2401.05353；以及 long-tailed GCD 方向 | 关注 unlabeled pool 的类别先验不均衡，用 OT/EM 与先验估计处理 head/tail 类。 | 本项目 CIFAR semantic-hard split 的主问题不是已证实的长尾分布；引入未知类频率估计会增加新假设。当前没有证据说明候选覆盖失败主要由长尾造成。 | **暂不优先。** 先从已有角色/评估报告检查类别频率与候选覆盖的对应关系；若类别频率并非瓶颈，不实现先验估计。 |

## 对下一步方法的启发

文献与本地去重后，较合理的新问题不是再选一个 uncertainty 标量，而是：

> 在不输入 novel 类数量、不读取 mixed pool 标签的前提下，教师对 unlabeled 样本相对于 **已知类原型** 的关系向量，是否包含比 hard pseudo-label 或单个 max-softmax 更适合传递给学生的结构信息？不确定性是否能识别哪些关系向量可迁移，从而改善候选覆盖/污染及 Auto-K 聚类？

可检验的最小 K-free 设计（目前只是设计草案）：

1. 用 known-labeled train role 建立并冻结 `K_known` 个原型；对每个 unlabeled image 计算其到这些原型的归一化相似度/排名向量，维度固定为 `K_known`，不创建 novel prototype/head，也不设 `K_new`。
2. student 匹配 teacher 的关系向量或排序；不将低置信样本强制拉到某个 known 类。confidence gate 必须是已通过 known-only teacher qualification 的信号；当前 MC dropout gate 没通过，不能直接拿 MC-MI 当可靠门控。
3. 对照必须至少区分 standard logits KD 与关系迁移 treatment；CE-only 作为参考。三臂使用同一 teacher、student 初始化、数据角色、预算和 discovery/Auto-K 规则。若已有关系蒸馏实现覆盖相同 unlabeled pairwise objective，则候选立即判为重复，不再写代码。
4. 首要结果仍为端到端 known accuracy、unknown detection、candidate recall/purity、Auto-K error、novel candidate-only ACC/NMI/ARI；只改善关系 loss、AUROC 或 known accuracy 不晋级。记录各臂候选样本 ID 与覆盖率，避免把候选组成变化误读成纯表征收益。

该设计与 RPC 的“关系签名”有思想联系，但刻意去掉其已知总 K 假设；因此若实施，必须称为本项目 K-free adaptation，不能称复现 RPC。现有 teacher uncertainty 是否能给关系迁移带来增量仍没有证据。此前跨 teacher/CE 排序、head vs max-softmax 和 MC-MI vs max-softmax 审计均提示可靠性门可能失败；所以训练前要先完成不依赖 test/unknown 标签的静态去重与 known-only 信号可用性审查。当前没有合格 fresh CIFAR image/teacher pair，任何同源重复仍只能标 exploratory。

### 与本地目标/损失的去重结果

逐项查了 `train.py`、`novel_discovery/pipeline.py` 与既有方法记录：

- `alpha_relational_kd` 和 `alpha_rejection_relational_kd` 都是在 labeled-known batch 上匹配 teacher/student 的 batch 内 pairwise feature distances；目标是距离几何，不是每个 unlabeled 样本到 `K_known` 个 known prototype 的 affinity/rank 向量。
- `alpha_discovery_known_consistency` 确实接入 mixed unlabeled pool，并可使用 teacher/EMA 的置信度、KNN support、uncertainty gate；但它先筛 pseudo-known anchors，再对两增强视图做 hard pseudo-label CE，不传递完整 prototype relation pattern。
- 现有 discovery KNN/prototype 边界损失主要用于候选 known/unknown 风险边界或把候选推离已知类原型；不是 teacher→student 的 soft relation distillation。故“prototype-affinity transfer on mixed pool”在实现形式上有可区分点，但会与已失败的邻域/关系 KD 和已测试的 known-consistency 家族相邻，不能仅凭形式差异就判为有价值。
- 已有 known-neighborhood 资格审计中，seed 42/123/3407 的 teacher 特征在同已知类邻居 purity/hit 上全部低于 CE student；teacher/CE rank complementarity gate 的 top-5 条件也 0/3 通过。该证据不说明所有教师均无用，但当前正式 teacher 不能作为新的关系迁移候选输入。

**去重门结论：保留为理论候选，当前 no-go 实现与训练。** 要重开须有来源合格且在 known-only local relation quality 上过门的新 teacher，或明确提出 student self-distillation 等另一种信号源；这都会是新的研究问题，并须重新做题目范围审查。仅把已有 `relational_distance_distillation_loss` 改成 prototype affinity 并在同一弱 teacher 上开训，不是当前合理的下一实验。

## 可立即采用的评估改进

FATE-GCD 提醒：不同学生产生的候选池不同，端到端聚类分数同时混合候选覆盖/污染变化与表征变化。后续新实验应预注册并分层报告：

- **主端点：** 每个方法自身 score 按固定 known-only 规则得到自己的候选池，报告全链路指标，衡量真实部署行为。
- **解释性端点：** 对同一批冻结样本 ID 使用共同候选掩码/共享已锁定的候选视图，比较表示或聚类的条件差异；同时报告该掩码的来源和 known/novel 覆盖。该端点只能解释主端点，不可用它调候选比例、阈值或晋级方法。
- **K-free 不变性：** Auto-K 只能看到普通表示/候选数据内部信息；不传真实 novel K，不用 final labels 选 score、阈值、K、checkpoint 或测试不同设计后择优。

由于 Dogs Pilot-C final 已执行一次 sealed release，本建议不授权再读 Dogs final 或对其重新聚类。新增诊断只能用未来冻结前的开发角色，或重新获批的独立评估输入。

## 下一阶段及停止规则

1. 先做**关系向量候选的代码去重**：逐项对比现有 ReLKD、relation KD、prototype/KNN support、known-consistency 和 discovery-pool objective 的输入/损失/标签路径，尤其确认是否已有 mixed-pool teacher→student prototype-affinity transfer。
2. 若完全重复或 MC/head teacher reliability gate 无增量，停止该候选，不训练。
3. 若确认存在机制增量，只写 K-free loss/interface 合同、标签隔离测试设计与单一主终点；在 fresh split/teacher/data role 不合格之前不跑确认实验。
4. 同步把 FATE-inspired shared-candidate diagnostic 加进未来 evaluation plan，但 sealed 数据不重开。

本轮没有下载或执行论文代码，没有访问 CIFAR/Dogs 图像、checkpoint 或标签，没有创建 split、改训练代码或启动训练。公开 API 对 GitHub 查询触发 rate limit，因此 SelEx 以作者公开 README/许可证文本核验；CMS 的 K/标签泄漏判断沿用本地固定 revision 源码审计，不以 GitHub 搜索失败作证据。

## 来源

- Yan et al., FATE-GCD, arXiv:2612.24202: https://arxiv.org/abs/2612.24202
- Choi et al., CMS, arXiv:2404.09451: https://arxiv.org/abs/2404.09451 ; official repository: https://github.com/sua-choi/CMS
- Rastegar et al., SelEx, arXiv:2408.14371: https://arxiv.org/abs/2408.14371 ; official repository: https://github.com/SarahRastegar/SelEx
- Xu et al., RPC, arXiv:2605.09420: https://arxiv.org/abs/2605.09420
- Liu et al., InfoSculpt, arXiv:2601.10098: https://arxiv.org/abs/2601.10098
- Li et al., ImbaGCD, arXiv:2401.05353: https://arxiv.org/abs/2401.05353
- 本地既有审计：[`cms_kfree_label_isolation_audit_20261207.md`](docs/team_a_representation/cms_kfree_label_isolation_audit_20261207.md)、[`recent_gcd_representation_literature_screen_20261205.md`](docs/team_a_representation/recent_gcd_representation_literature_screen_20261205.md)、[`reliable_confidence_alignment_mainline_screen_20261210.md`](docs/team_a_representation/reliable_confidence_alignment_mainline_screen_20261210.md)。
- 本地关系资格依据：[`rejection_relational_kd_protocol.md`](docs/team_a_representation/rejection_relational_kd_protocol.md)、[`known_class_neighborhood_quality_audit_20261203.md`](docs/team_a_representation/known_class_neighborhood_quality_audit_20261203.md)、[`teacher_ce_rank_complementarity_protocol_20261127.md`](docs/team_a_representation/teacher_ce_rank_complementarity_protocol_20261127.md)。
