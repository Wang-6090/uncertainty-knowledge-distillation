# Team C 冻结候选池接口审计（2026-12-05）

## 本阶段目标与决定

本阶段只核对 WXY 当前代码与 `origin/qiyuhan` 冻结候选池消费者之间的接口，不训练模型、不选择新阈值、不读取 discovery/test 标签来构造候选，也不移植缺少上游工件的离线聚类结果。目的是确认最小可复现闭环需要什么，避免把现有回顾性审计误当成 C 线原始 discovery 流程。

结论：**存在可复用的候选选择和表征计算，但目前不能声称 WXY 已能端到端复现 C 线冻结池实验。** 不应只复制 C 分析器，也不应把 `audit_discovery_candidate_pool.py` 的整份报告作为冻结池。下一步若实现，必须从固定 checkpoint 的原始 discovery 推理结果中独立导出无标签 NPZ，并把标签评价文件隔离到聚类完成后的单独步骤。

## 代码检查结果

- WXY 的 `scripts/audit_discovery_candidate_pool.py` 可以计算多个候选 selector，并通过 `--selection-indices-output` 写出 label-free 的 mask。它也能提取分类特征；模型 forward 另返回 `proj`，可作为投影特征来源。
- 该脚本的 audit loader 同时返回 mapped label、raw label、known 标记；`extract_deterministic_audit_outputs` 会保留这些字段，供脚本生成 contamination/purity 报告。其完整输出不是安全的冻结工件，不能直接序列化复用。
- WXY 的 `novel_discovery.data.dataset_source_keys()` 能给 CIFAR-100 样本提供源拆分、数据根和底层样本位置组成的身份键；`dataset_source_indices()` 是某个 dataset 视图内的位置，不能在不同数据源/视图间单独当全局身份。
- Team C 的 `origin/qiyuhan:scripts/analyze_frozen_candidate_pool.py` 只实现消费端。要求数组：`source_index`、`classification_feature`、`projection_feature`、`risk_score`、`candidate`、`candidate_weight`；验证 metadata 声明 `labels_exported=false`、source-index digest，并在 schema v2 校验整个 NPZ 与每个数组的 SHA-256。
- `origin/qiyuhan:docs/qiyuhan_frozen_candidate_pool.md` 中的生产命令要求 `train.py discover --save-candidate-pool`，但该分支的对应 exporter 和匹配 NPZ/metadata 不存在。因此 C 分支的分析单测通过并不等于三 seed 数字可端到端复现。

## 最小安全接口与本地实现状态

1. `train.py discover --save-candidate-pool` 已在 discovery 结果生成后接入导出。它复用相同的 `scores_test`、`pred_known`、cluster candidate ranking、purification 和 weighting 配置，不执行事后 selector sweep，也不改变候选规则。
2. 导出先验证 `dataset_source_keys(bundle.test)` 与模型输出行数一致。NPZ 的 `source_index` 是该冻结池内部的唯一行号（0..N-1），不是可跨池使用的全局样本编号；同一行号同时写入 `discovery_detail.json`，供聚类完成后的标签评价 join。metadata 记录按原顺序序列化后的 source-key SHA-256 和来源类型，供池身份校验。CIFAR/ImageFolder source keys 含本地数据根路径，因此仅在相同 root 与来源排序下跨运行稳定，不应声称跨机器可移植；generic dataset 的对象身份为进程局部。数据源键当前不逐条写入 NPZ，避免突破六数组白名单。只有在消费者确实要求跨池样本级 join 时，才需另行设计稳定 source-key→integer 映射与配套 sidecar；不得误把局部 `dataset_source_indices` 当全局身份。
3. 已新增 `novel_discovery/frozen_candidate_pool.py`：要求精确六数组白名单，拒绝标签字段与未知字段，检查对齐、特征有限值、唯一 source index、候选域和非负权重；写出 schema-v2 metadata (`labels_exported: false`) 及每数组、source index、NPZ 的 SHA-256；读取时重新校验。**此 helper 只负责序列化和校验，不会选候选、算风险、抽特征或读取数据。**
4. 合成 fixture 测试覆盖 label/extra-field 拒绝、重复身份、行对齐、非有限数值、默认及 feature-rejector candidate 构造、uncertainty weighting mask 不变性、写读/篡改哈希检查。接口和安全测试现为 9 项通过（新增 exporter report summary 候选数回归）。正式比较应在至少三个预注册 seed 的同一冻结池上单因素开展，并把已知污染/未知召回仅作为冻结后回顾性诊断。

## 导出范围与限制

- exporter 当前从 `bundle.test` 推理池导出。即使 NPZ 本身不含标签，这仍是现有评估池的派生冻结工件，不能称为独立 fresh split，也不能用其输出替代新的 teacher/fresh-split 输入。
- `outputs_test` 仍在发现流程中承载标签以支持最终 retrospective 报告；冻结构造适配器只读取 `features`、`projections` 及选择所需的无标签分数/掩码。不得将 `detail` 或整个 `outputs_test` 保存到 NPZ。
- 与 `origin/qiyuhan:scripts/analyze_frozen_candidate_pool.py` 的静态接口逐项核对：数组名/白名单、`labels_exported=false`、source-index digest、schema-v2 artifact digest 与逐数组 digest 均兼容。用临时合成 NPZ 实际调用该分支 `load_pool` 和 `main`：加载六数组成功，K=2 聚类写出 assignments/report；另提供带同一 `source_index` 的合成 evaluation detail，验证聚类后标签 join 正常，report 标记 `labels_loaded_after_clustering=true`。无标签阶段报告标记 `test_labels_used_for_clustering_or_k_selection=false`。消费端要求至少两个候选样本才会进入聚类；导出本身不会预判或保证候选数满足该条件。
- 若同时指定 `--skip-clustering`，发现报告本身不会执行候选聚类；`--save-candidate-pool` 仍按同一 candidate-selection/purification helpers 独立物化供后续分析的候选 mask。该情况下不要描述为“发现运行实际聚类使用的集合”。
- 当前实现不自动触发聚类分析器，不训练、不调参，也不导出已知/未知身份。若以后消费该池，必须先固定 exporter 所记录的 checkpoint、阈值与候选配置，并将任何标签诊断限制在候选池不可变之后。

## 真实数据接口验证（2026-12-05，非 fresh-split 确认实验）

为验证 exporter 与消费者不止在 fixture 上可运行，复用已有 semantic-hard 60/40、matched mixed pool 协议的 seed 42/43 checkpoint 和 discovery 配置；配置为 CIFAR-100、5400 条训练期 mixed pool（known prior 0.2）、`feature_rejector`、known-validation global threshold（目标 known coverage 95%）、detector candidates、无额外净化。没有训练或改动阈值。两个全新输出目录分别为 `runs/team_c_frozen_pool_real_20261205_s42/` 和 `..._s43/`，推理池均为 10,000 条 `bundle.test` 评估样本。

- 两池均通过本地 schema-v2 writer/reader 的全数组和 artifact 哈希校验，也通过 `origin/qiyuhan:scripts/analyze_frozen_candidate_pool.py` 的真实 `load_pool` 与聚类消费端；assignment 行数等于候选数，C 报告确认 `test_labels_used_for_clustering_or_k_selection=false`。聚类写完后，消费者才从 `discovery_detail.json` join 标签，`labels_loaded_after_clustering=true`。
- 固定 `projection_pca`（PCA 32、whitening）、KMeans、协议给定 K=40 的回顾性诊断：seed 42 候选 1,059、purity 0.6752、known contamination 0.3248、unknown recall 0.1788、unknown-only ACC/NMI/ARI `0.2909/0.4957/0.1564`；seed 43 候选 1,000、purity 0.7320、contamination 0.2680、recall 0.1830、ACC/NMI/ARI `0.2787/0.4806/0.1490`。
- 对相同冻结池运行固定 silhouette auto-K（K 范围 2–50），分别选择 K=35 和 K=31；unknown-only NMI/ARI 为 `0.4899/0.1754`、`0.4641/0.1585`。相较固定 K=40，NMI 下降而 ARI 上升，指标方向不一致；候选 recall 仍约 18%。这两枚 seed 仅用于接口闭环与瓶颈诊断，不能据此选择方法或宣称跨 seed 确认收益。
- 作为聚类后的诊断，40 个未知类在两 seed 均有非零候选，但 raw label `46/98/24/61` 在两 seed 的候选召回都仅约 `4%–8%`；按 40 类召回排序的跨 seed Pearson 相关为 `0.439`。这是标签可见后的探索性观察，只提示存在一定类别异质性，不能用来挑类、调阈值或证明类别条件校准有效。
- 结果不可与 `origin/qiyuhan` 已发布三 seed 汇总直接横向比较：checkpoint、score/threshold/candidate 分布与评测池协议不同；这里的池是现有 CIFAR test 评估池的派生物，不是独立 fresh split，也不能满足 A 线缺少的新 teacher/fresh-split 输入。
- 因使用 `--skip-clustering` 导出，旧版发现主报告中的 `candidate_purification.before_count/after_count` 仍为 0；该字段在 skip 分支不是冻结 exporter 的候选计数。已补充 `frozen_candidate_pool` 报告摘要（样本数、真实候选数、无标签声明和对应哈希），避免新运行把该池误读为空池。此次两组历史输出未重写；其真实候选数量应读取 NPZ 的 `candidate.sum()` 或 C 消费报告的 `candidate_count`。

## 本阶段没有做的事

- 没有训练；没有调 candidate ratio、阈值、PCA、K 或聚类算法。固定 K 和 auto-K 是同池协议对照，不是调参后回写。
- 没有移植 C 分支分析器；真实消费通过只读执行 `origin/qiyuhan` 脚本完成。没有读取标签构造候选或选择 K/聚类；标签只在聚类完成后用于报告。
- 当前 WXY worktree 中的 EMA/teacher 与 seed 2195 未提交文件属于并行中的 A 线工作；本审计没有触碰或暂存它们。

