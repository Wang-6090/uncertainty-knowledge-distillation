# 基于不确定性知识蒸馏的新类发现方法

## 2026-12-12：撤销无依据的 Dogs teacher 20% gate

更正本日早先的方案设置：我曾把 selection accuracy `>=20%` 写成 teacher gate，但该阈值既非开题/中期要求，也无 Dogs 先导数据、既有协议或文献依据；它只是未经论证的工程猜值，不应要求负责人为其背书，也不应冻结。已从 runner、任务单、handoff 和审批模板移除该绝对线。当前仅保留 known-only sanity gate：selection accuracy 高于均匀猜测 `1/K`、NLL 低于均匀预测基线 `log(K)`、selection 覆盖全部 known 类；数值异常或维度/配对错误亦停止。此 gate 只表示未明显差于均匀基线，不代表 teacher 质量充分，须同时报告 accuracy/NLL/ECE；不确定性 KD 效果仍由四臂下游新类发现结果判断。增加测试保证 2% accuracy（72 known 类时高于 `1/K`）不会因为任意 20% 线而失败，chance-level、NLL 与 coverage 失败仍被拒绝。审批字段改为 `teacher_gate_policy_approved`，只批准该 sanity 规则。此前日志中关于 20% 是“候选工程准入线、待负责人冻结”的表述由本条撤销。后续设置阈值时先给出研究目的、统计/协议依据和替代方案，再写入任务单；没有依据时不设绝对性能门槛。

修正后的 Dogs + freeze 聚焦测试 **63 passed**，KD/uncertainty 定向回归 **68 passed, 273 deselected**；相关脚本编译及 diff 检查通过。当前任务单继续要求组员记录实际 checkout 的 commit SHA，避免文档固定指向被后续修订的旧提交。修订将推送到同一共享分支。

## 2026-12-12：Manifest 冻结门与训练前职责闭合

根据组员从共享仓库复现实验的要求，新增 `freeze_stanford_dogs_manifest.py` 和空白审批模板。Freeze 工具不会替代使用许可或实验批准；它要求具名负责人、日期、数据使用依据/确认、protocol 与 teacher gate 批准，并绑定 audit report SHA-256 和基于来源/安全路径/计数的 dataset fingerprint；同时验证 audit role checks、draft source hashes、exact-content-safe 角色结构。成功时另写 frozen 文件并保留 draft，不覆盖；不满足审批记录时拒绝生成。新增合成测试覆盖成功冻结、拒绝 false/missing approvals、audit 失败/摘要错配与拒绝覆盖。

同时对 ResNet-34 teacher + ResNet-18 student 做 224×224 合成 batch CUDA smoke（RTX 4060 Laptop，峰值约 612 MiB）：CE/KD/NT-Xent 均有限，uncertainty weighting 生效。细查发现学生 pipeline 的 joint-discovery 默认权重有非零项；Dogs runner 原先未显式覆盖，现将所有 `alpha_joint_*` 明确置零，并把此要求写入 recipe、runner 与组员任务单。这是对照纯度的真实修复。没有加载真实 Dogs 图片、写 checkpoint 或运行 epoch 训练。

冻结命令脚本编译通过，Dogs + freeze 聚焦测试 **62 passed**；freeze CLI help 可运行。审批现绑定具体 draft manifest SHA、audit SHA 与数据指纹，避免同一数据源下未经批准地换 split/role。`.gitignore` 加入 Dogs 原图目录和 manifest 目录，降低日后误上传风险。尚不能替负责人确认 Stanford/ImageNet 数据再使用许可，也不能声称学校已批准；approval JSON 模板保持空/false，所以不会产出 frozen manifest。可分享代码与任务单已用仓库配置的用户身份提交并推送到 `codex/wxy-3407-audit`，commit `192ccf2`；图片和逐图 manifest 未上传。

## 2026-12-12：Dogs 训练 runner 门槛一致性与失败路径测试

审计新建的 `scripts/train_stanford_dogs.py` 后，发现 handoff 原文只说 selection accuracy 高于随机猜测，而 runner 已执行 `>=20%`、NLL `< log(K)`、所有 known 类均有 selection 样本三项联合门槛；文字与执行逻辑不一致会导致组员无法按同一协议复现。现已把这组条件写成训练前候选 gate，并明确 20% 是工程准入线、不是验证所得阈值；正式委派前须冻结，不得依据本次 selection 结果回调。脚本提取纯函数 `teacher_quality_gate` 与 `validate_teacher_checkpoint`，并增加对低准确率、高于均匀 NLL、缺失类别覆盖，以及 manifest/seed/gate/class-list 错配的拒绝测试。student 预算审计确认：`steps_per_epoch=ceil(unlabeled_role_union/batch)`，known labeled 记录循环重复到 `steps*batch`，因此每 epoch discovery pool 迭代一次、known labeled 暴露数与优化步数匹配；该策略是曝光预算对齐，不代表 known 样本恰好各出现一次。尚未执行本条新增测试；runner 仍未在真实 Dogs/GPU 运行，本阶段没有训练或推送。

## 2026-12-12：Dogs sealed Auto-K 评价合同补齐

回查既有 fresh-split GCD 正式协议，冻结 Dogs 四臂共享的发现评价参数：`max_softmax`、独立 calibration role 上的 95% known-coverage threshold、detector rejection 候选且不 purification、`projection_pca` 32 维、沿用 whitening 不额外 normalize、KMeans `n_init=10`/seed 42、silhouette K=2–50 Auto-K。该选择沿用既有 formal GCD pipeline，不看 Dogs novel 数或标签。将完整评价合同纳入 shared recipe hash 和 validator，拒绝任一 arm 偷改 K 范围/score/聚类配置；handoff 更新为一致配置。Runner 目前没有 Dogs sealed final evaluation 入口，因此训练结束也不能自行解封 final role；需由 Team C 后续实现独立 eval runner。补充 selection-only 15-bin ECE 供 known-only 质量描述，不参与 checkpoint 选择。Dogs 专项测试 **55 passed**，KD/uncertainty 定向回归 **68 passed, 273 deselected**，脚本编译和 `git diff --check` 通过。没有访问真实 Dogs 图像/final 标签，没有训练、提交或推送。

## 2026-12-12：Dogs 四臂 uncertainty-source 配方前置校验

把 Stanford Dogs preflight 配方从 CE / standard / 单一 uncertainty 三臂改为 CE、standard-KD、head-weighted KD、MC-epistemic-weighted KD 四臂；validator 锁定相同确定性 teacher logits、T=2、mean-normalized `exp(-u)`、MC=4、相同 seed/backbone/teacher/input/budget，并检查三种 KD 臂 `alpha_kd` 一致。只有 `alpha_kd`、`kd_mode`、`kd_uncertainty_source` 属于 treatment 字段，source 与 mode 组合逐项匹配。增加差异拒绝测试；完整 Dogs 专项测试 **45 passed**。审计同时发现当前 20 epochs / batch 16 仍是早期 preflight 值，optimizer、teacher 目标、student SupCon/prototype 等共享损失、学习率和完整 Dogs trainer 尚未冻结/实现；因此模板明确标为 preflight，不是可运行或已注册 recipe。更新说明见 [`uncertainty_source_matched_kd_contract_20261212.md`](docs/team_a_representation/uncertainty_source_matched_kd_contract_20261212.md)。本阶段未训练、未访问 final 标签、未推送。

## 2026-12-12：Dogs candidate teacher/student recipe 及 GCD 目标边界

按开题的新类发现目标纠正 student 预案：不能只训练 closed-set CE/KD；四臂共同对 manifest 无标签 train pool 使用 two-view NT-Xent（candidate alpha `0.1`、temperature `0.2`），同时 labeled-known role 上运行 CE/KD。hidden labels 不进 loss；SupCon/prototype/rejection/candidate-selection auxiliary 全关闭，以保持唯一区别是 KD treatment。形成待验证而非已验证的运行候选：student ResNet-18 scratch、20 epochs、batch 32、AdamW lr `1e-3`；teacher ResNet-34 scratch、teacher-fit role、12 epochs、batch 32、AdamW lr `1e-3`、CE + confidence uncertainty（alpha `0.1`），known accuracy 选 checkpoint。候选来自现有代码能力、CIFAR strict known-only 对照结构与本地 Dogs 小批量算力 smoke，不能宣称已在 Dogs 上验证；teacher quality gate 阈值、完整 role adapter、dry-run 归一化四臂差异仍待实现。dogs tests 最近一次全跑 **46 passed**；添加 recipe 固定字段后须再复跑。未训练、未访问 sealed final 标签、未推送。

用户澄清本地 Dogs 实验原则上可做；当前任务边界是继续完成实验前工程与协议，真正启动训练时交由组员。本澄清不改变“先完成 candidate recipe 与 dry-run，再交接”的顺序，也不把候选超参等同于已验证方法。按其后的候选字段补齐后，Dogs 专项测试重新全跑 **46 passed**；`test_core_behaviors.py` 定向 KD 回归 **39 passed, 302 deselected**；Python 编译和 `git diff --check` 通过。下一阶段是 runner 的最小端到端 dry-run 和 role-to-two-view batch smoke，之后整理给组员的训练任务单与冻结配置；暂不推送。

## 2026-12-12：Dogs dry-run 配置差异账与无标签双视图 role union

新增 `paired_recipe_diff_summary`：用共享配置 hash 与逐臂 treatment 表验证四臂差异，dry-run report 写入该摘要，持久化前重新计算并拒绝被篡改的比较表。新增 `build_stanford_dogs_unlabeled_two_view_dataset`，只把 labeled-known 和 hidden role 的图像传给现有 `TwoViewDataset`，batch 输出严格为 `(view_a, view_b)`；known target 和 hidden 的 `-1` sentinel 均不进入无标签 discovery loss。保留独立 labeled-known loader 供 CE/KD。测试覆盖合成 role union、batch shape/字段边界、dry-run treatment summary 和篡改拒绝。另新增组员阶段执行单，给出 teacher/student candidate recipe、known-only teacher 质量门、四臂训练、sealed Auto-K 的顺序及 A/B/C 交接建议，见 [`stanford_dogs_four_arm_pretraining_handoff_20261212.md`](docs/team_a_representation/stanford_dogs_four_arm_pretraining_handoff_20261212.md)。最新 Dogs 专项测试 **47 passed**；KD 定向回归 **39 passed, 302 deselected**；涉及模块 `py_compile`、`git diff --check` 通过。没有读取本地真实 Dogs 像素或 novel/final 标签，没有训练或推送。

## 2026-12-12：Head / MC 不确定性来源的匹配 KD 对照前置设计

为避免 head-based 与 MC-based KD 的对比同时改变不确定性权重和 KD soft target，新增显式 `kd_logits_source` / `logits_source` 选择：训练入口可固定教师 eval 单次 logits，仅让 head 或 MC epistemic 决定样本权重；默认 `source` 保持历史调用语义，旧实验不会被悄悄改写。配对脚本记录/校验目标来源，历史配对审计将其列为 KD 专属字段。MC dropout 估计包在 `torch.random.fork_rng` 中，避免采样推进后续学生/数据随机流。为只比较样本间权重分配，前置合同规定 head 与 MC 两臂都用相同 mean-normalized `exp(-u)`；这是机制受控配方，不等同于历史 raw-weight 实验。固定 CE、standard-KD、head-weighted KD、MC-epistemic-weighted KD 四臂；MC pass 数沿用 4，不扫描。新增合成测试核验 logits 与权重信号可独立指定、旧 MC 默认仍返回 mean logits、MC 采样恢复 RNG；定向测试 **39 passed, 302 deselected**，Dogs dataset/image isolation tests **19 passed**；涉及 Python 文件编译通过，`git diff --check` 通过。合同见 [`uncertainty_source_matched_kd_contract_20261212.md`](docs/team_a_representation/uncertainty_source_matched_kd_contract_20261212.md)。本阶段未读取真实图像/标签、未训练、未解封评价、未推送。Stanford Dogs 仍因 draft manifest 与许可/recipe 前置事项未闭合而不得训练。

## 2026-12-11：Stanford Dogs runner 前置阶段暂停点

本阶段未启动训练。已完成训练侧角色 loader、known/hidden pipeline batch adapter、只读 manifest preflight、CE/standard-KD/uncertainty-KD 配对 recipe validator、以及显式解封的 sealed final-evaluation view。最终评价 view 默认拒绝访问；draft manifest 即使请求解封也被拒绝，只有 frozen manifest 且 `release=True` 才可构造。recipe template 同样拒绝 non-frozen manifest，并固定 from-scratch、known-only checkpoint selection、Auto-K 与 sealed evaluation。相关 Dogs protocol/recipe/image-view/audit 测试最新为 **33 passed in 5.18s**。当前修改均保留本地、未推送；本地 `splits/stanford_dogs/` 与 `stanford_dogs_dataset/` 继续未跟踪。下次从“为 frozen manifest 增加独立 runner 的 checkpoint 选择与结果账本接口”继续，不需要重复完成现有数据隔离工作。

## 2026-12-11：Stanford Dogs 配对配置约束

在不训练、不加载真实图像的前提下，新增 `novel_discovery/stanford_dogs_recipe.py`，为未来 CE / standard-KD / uncertainty-KD 三臂配对实验定义不可绕过的配置约束：必须 from-scratch（`pretrained=false`）、checkpoint 只按 known accuracy 选择、最终评价 sealed、聚类必须 Auto-K、冻结 manifest digest 必填，且三臂的 seed、backbone、输入尺寸、epochs、batch size、student 初始化、teacher checkpoint 与上述协议字段一致。单元测试会拒绝任一臂预训练、open-AUROC 选择、oracle K、开放评价或共享预算不一致。与 Dogs 数据接口测试合计 **31 passed in 5.08s**；没有启动训练或读取真实图像。

## 2026-12-11：Stanford Dogs 独立 runner 训练侧接口预检

在不启动训练的前提下，新增 manifest-gated Dogs 训练侧 view loader 及 pipeline batch adapter。默认拒绝 draft manifest；对本地 draft 仅通过显式开发审计开关做索引级构造，得到 known `72`、teacher-fit `5,732`、selection/calibration 各 `720`、student labeled `2,858`、hidden `7,633`，且 hidden view 无 target 属性。合成 manifest/Dogs 根目录单元测试连同既有 Dogs 测试共 **23 passed in 3.28s**。过程中发现并修复两项接口问题：hidden pool 合法地含 novel 行，约束应要求 `teacher-fit - labeled` 被 hidden 覆盖而不是要求 hidden 与 labeled 等于 known fit；真实 manifest 的 hidden pool 为 `paths_only` 而非 records，现已支持。没有加载真实图片、不读取 final-evaluation 标签、不训练、不推理；详见 [`stanford_dogs_isolated_runner_preflight_20261211.md`](docs/team_a_representation/stanford_dogs_isolated_runner_preflight_20261211.md)。

## 2026-12-11：历史 Auto-K 配对审计复跑

以 `python scripts/audit_auto_k_historical_eligibility.py` 与 `python scripts/audit_auto_k_historical_kd_pairs.py` 在当前代码/历史 JSON 工件上重新执行只读审计；不加载 checkpoint、数据集、图像或标签，也不修改 run 工件。复跑仍筛得 444 条 fixed-score、non-open-label K 结果，53 个 standard/uncertainty 配对单元，32 个 split-seed block（41 组 checkpoint pair）；真实 novel count 均为 40。按 split-seed 宏平均，Auto-K absolute error 为 standard `5.390625`、uncertainty `5.3125`，差 `-0.078125`；cluster ACC 差 `+0.002273`、NMI `-0.000643`、ARI `+0.003492`、AUROC `+0.000421`、AUPR `-0.000126`、FPR95 `-0.001249`、unknown reject rate `-0.001652`，方向混合且量级很小。复跑确认审计脚本和历史结论仍可重现，但这些是已被项目方法开发使用过的 CIFAR 记录，不能作为新鲜独立确认，也不足以据此继续调参或宣称稳定提升。

## 2026-12-11：K-free Auto-K 防护回归核验

为确认近期历史审计和 RCA no-go 结论所依赖的 K-free 边界仍由代码强制执行，以 `PYTHONPATH=.` 运行 `python -m pytest -q tests/test_discovery_label_isolation.py tests/test_auto_k_uncertainty.py tests/test_auto_k_gap_synthetic.py`。结果为 **30 passed in 22.34s**；唯一 sklearn `ConvergenceWarning` 来自合成退化聚类的预期测试，不是失败。覆盖项包括：Auto-K 拒绝预设 novel-head 特征、拒绝 `novel_msp`/`novel_entropy`/`unified_novel_mass` 等 novel-head 衍生候选分数、拒绝自动分数选择或自动校准时附带外部 novel head、拒绝 joint-discovery provenance checkpoint；oracle 诊断路径仍显式区分。该回归核验不读取真实数据、不训练、不报告性能变化，证明的是协议防护仍可运行，而非不确定性 KD 已获外部性能确认。

## 2026-12-11：Stanford Dogs 标签隔离组件回归核验

为判断外部验证准备工作是否有可复用工程基础，只运行已有的单元测试，不读取真实 Dogs 图像、标签或 draft manifest，不训练也不改数据。系统 Python 直接运行 pytest 时因仓库根路径未加入 `sys.path` 而在 collection 阶段报 `ModuleNotFoundError`；以 `PYTHONPATH=.` 重新执行 `python -m pytest -q tests/test_stanford_dogs_dataset_audit.py tests/test_stanford_dogs_image_view.py` 后 **18 passed in 12.49s**。通过项覆盖角色 manifest 的重叠/泄漏拒绝、hidden/known_train/evaluation 三种标签访问策略、以及显式路径视图限制。这确认 `scripts/audit_stanford_dogs_dataset.py` 和 `novel_discovery/stanford_dogs.py` 的既有隔离契约仍可用；并不表示 CIFAR 专用 `train.py` 已能安全运行 Dogs，也不解决许可证、类别划分冻结、from-scratch teacher 或 sealed final evaluation 条件。

## 2026-12-11：外部数据准入与角色可用性盘点

随后仅对 CUB ignored 归档做格式/完整性检查：文件头为 gzip，但 `tar -tzf` 只输出 32 个成员名后因输入截断退出（需要更多 100,864 bytes 时文件已 EOF）；片段 MD5 `e1ea9d2c7258c08d6ee489cdffe0f79b` 不等于官方完整包 MD5。没有解包。若续传，须验证官方对象 Range 响应从当前偏移 1,613,408 开始且状态 206；完成后再核对官方 MD5 和长度。尚未重测传输速率，旧记录约 14–15 KB/s，故不立即重启长时间下载。

官方 CUB 记录当前入口重定向到 `65de6-vp158`；Range 检查确认本地 1,613,408-byte 片段的头部及尾部与官方对象逐字节一致，追加偏移也返回 206，故可安全续传。实际 64 KiB 探测耗时 27 秒，仅约 2.37 KiB/s，剩余数据理论需约 5.6 天且中间已有连接重置，不具备当前可用性，停止下载。该结果只解决“文件前缀是否对应官方对象”，不代表数据已取得或可用于训练；完整性、MD5、来源许可及角色隔离仍未通过。

核对本地 CIFAR-100、Stanford Dogs、CUB 文件和既有来源审计：CIFAR 虽完整，但已有 split/known 图像来源角色高度重叠、评估语料已参与方法开发；Dogs 三个 tar 均在本地并解压（images/annotation 各 20,580 项），但 exact-content-safe manifest 仍为 draft，ImageNet 来源使用条款未核实，且需 from-scratch teacher；CUB 文件 `data/cub200_2011_external/CUB_200_2011.tgz` 仅约 1.6 MB，远小于官方约 1.1 GB 归档，不能作为完整数据。当前没有可直接进行 RCA 确认实验的数据/teacher/role 组合。下一步只读检查 CUB 小文件实际格式、哈希及续传残片；若不能安全恢复则不解包、不建 split。Dogs 需先解决使用条款、类别/角色和 from-scratch 计划。该盘点未读图像/新标签、未训练、未建 split。详见 [`external_dataset_readiness_decision_20261211.md`](docs/team_a_representation/external_dataset_readiness_decision_20261211.md)。

## 2026-12-11：RCA Dirichlet 浓度目标可识别性审查

审查“能否从现有 known-only teacher 构造 Dirichlet 蒸馏目标”。若 logits softmax 为 `p`，则任意 `alpha = S p, S>0` 有相同均值；logits 不识别总浓度 `S`，而 `S` 决定 Dirichlet 方差，因此不能由现有 teacher 唯一恢复完整 concentration target。常数/熵映射只是重新编码已有置信；在 known-only 标签拟合 `S(x)` 则成为错误风险校准器，只能证明 known classifiability，不能推断 unknownness；训练 evidence head 又会变成新 teacher 方法和额外训练目标，非无损迁移 RCA。

进一步核对数据角色：seed 2202 的 known-only selection/calibration 虽分开，但 calibration role 已用于注册 screen 诊断及 detector 阈值拟合，不能作为新浓度校准+独立验证角色；seeds 2173/2176/2180/2181 的 learned uncertainty validation 已参与历史 checkpoint/method 开发；跨 split source audit 也显示 semantic-hard seeds 共享大量 CIFAR 图像来源。未发现完全未触碰的 known calibration/qualification pair。Anchor gate 也不能由 known correctness calibration 解决：高置信语义近邻 novel 仍可能进入 anchors，需在新建、隔离的 sealed discovery role 一次性评估，但当前没有合格外部评估源。因此本阶段 no-go：不造任意浓度映射、不加 evidence head、不生成 split 或训练。可识别性推导、三种浓度来源的利弊、anchor gate 边界及未来所需角色见 [`reliable_confidence_alignment_mainline_screen_20261210.md`](docs/team_a_representation/reliable_confidence_alignment_mainline_screen_20261210.md)。只读代码和既有协议/记录，无模型加载、数据读取或实验运行。

## 2026-12-11：K-free RCA 适配合同审查与实证准入门

沿着 12/10 的历史 Auto-K 配对筛查，继续评估是否应马上开启 fresh-split 确认实验。回顾结果中 53 个配对单元、32 个 split-seed 块的变化方向不一致，不能支持重新搜索 scalar uncertainty-KD 权重。进一步对照 RCA 与本地 `alpha_discovery_known_consistency` 后，形成 K-free 适配合同草案：输出维度只能是 `K_known+1`（known 类加一个 pooled reject）；Dirichlet evidence 只表述 known-class 置信，reject 是独立 knownness 量；unknown/低置信样本不得被强制蒸馏到某个 known 类；新类划分仍由冻结后的普通表示和 Auto-K 完成。唯一待验证的新增机制应是已知 anchor 上的浓度二阶对齐，并与相同 anchor 上的 soft-logit KD 比较，避免把现有 hard pseudo-label consistency 改名重复。

实证门仍未通过：本地 teacher 只有 logits 与 sigmoid 风险分数，没有可直接对齐的 Dirichlet concentration；现有 learned uncertainty 在 known teacher-error 比较中不优于简单置信基线，不能未经资格评估就充当浓度或 novel mass。还没有证明独立 knownness gate 能避免语义近邻 novel 样本混入 anchors。seed 2202 已用于 GCD 评估，seed 3407 已有实验记录；当前没有 provenance 文档确认未使用的 fresh split–teacher pair。Stanford Dogs 许可未核实，CUB 不完整。因此本阶段不实现 loss、不生成 seed 2203、不训练；先解决浓度目标来源、anchor-role 隔离与外部评估来源。完整方法合同和 gate 见 [`reliable_confidence_alignment_mainline_screen_20261210.md`](docs/team_a_representation/reliable_confidence_alignment_mainline_screen_20261210.md)。

## 2026-12-10：Auto-K 历史来源计数和结果级复核更正

将历史 checkpoint 路径本地化，并用 `scripts/audit_auto_k_historical_eligibility.py` 重新统计后，1,394 份 Auto-K 配置对应来源为：1,340 份显式 `joint_discovery=false`、28 份 true、18 份旧训练配置缺少 flag、8 份无法匹配训练配置。此结果未能复现先前记录的 1,335/30/29，原因尚未查明；前一统计暂不引用。1,394 份均有 discovery/calibration 报告，其中 480 份报告写出整数 K：445 份来源 false、18 份 true、14 份缺 flag、3 份无训练配置。445 份 false-source K 输出有 1 份明确使用开放验证标签自动选分，只能作 diagnostic-only；其余最多 444 份需继续核对协议与指标。发现的 8 份外部 novel-head 配置中，6 份来源明确为 joint、2 份来源 unresolved；全部使用 known-only 显式 score，未发现 novel-head 派生分数模式。该脚本只读 JSON 配置和报告，不加载权重、原始标签或图像，不改写结果、不训练。

## 2026-12-10：Auto-K 历史 Standard-KD/Uncertainty-KD 配对筛查

对 444 条 K-free 候选按相同 split、seed、score、Auto-K selector、聚类方法、teacher 和其他非 KD 训练配置配对；得到 53 个 score-protocol 配对单元、41 对 student checkpoint、32 个 split-seed 块。按 split-seed 等权汇总，uncertainty-KD 相对 standard-KD 的 Auto-K 绝对误差为 5.31 vs 5.39 类，差异仅 -0.08；ACC/ARI 略高，NMI/AUPR/未知拒绝率略低，整体方向混合。配对记录共享 seed/checkpoint 家族，属回顾性筛查，不作为确认性因果证据。结果表与筛选条件见 [`auto_k_historical_score_boundary_recheck_20261210.md`](docs/team_a_representation/auto_k_historical_score_boundary_recheck_20261210.md)，可用 `python scripts/audit_auto_k_historical_kd_pairs.py` 重现。

## 2026-12-10：Auto-K 历史候选分数边界影响复核

进一步对 444 条固定 score 且已输出整数 K 的 K-free 候选做可比性概览：均为 CIFAR-100，且报告中的 8 类关键聚类/检测指标字段齐全；436 条用 silhouette，另 8 条分属 composite、GMM-BIC、stability 与 bootstrap-stability。它们只有 255 个不同 checkpoint 路径和 88 个 split 路径，不可把 444 行当独立重复；后续按 split、seed、checkpoint、训练方法和 score 筛配对组。

对本地 1,394 份 `cluster_k=auto` discovery 配置复查候选分数与聚类特征：未发现 novel/unified head-derived score mode，也未发现直接使用 novel/unified head 输出作为聚类特征。8 份挂载外部 novel head 的配置均明确使用 `normalized_entropy_min_class_knn`，但它们属于 joint-pilot 来源，仍按 checkpoint provenance 规则排除。2 份 `score_mode=auto` 配置中，`openval_local_support_s123_auto` 的报告确认基于 open-validation 已知/未知标签选出分数，归为 diagnostic-only；另 1 份自动选分配置缺少足够报告，列为 unresolved。故不能把此前所有 Auto-K 工作判为错误；30 个 joint 来源结果、29 个未配对来源及自动选分记录需排除或降级，其余配置仍需逐结果核验，不能仅凭配置计数宣布合格。详细边界与计数见 [`auto_k_historical_score_boundary_recheck_20261210.md`](docs/team_a_representation/auto_k_historical_score_boundary_recheck_20261210.md)。本阶段仅读取配置和报告，没有加载权重、访问原始标签、修改旧结果或训练。

## 2026-12-07：CPF 上游数据角色/采样/恢复语义审计与真实双视图合成单步复核

本阶段的目的，是确认 CPF-GCD 原型是否已达到“可以安全进入真实数据实验”的程度；只读检查固定上游提交 `e2e54c0677584483f6039bc9ac32ddd6b7d0211e` 的 CIFAR loader、采样器和训练保存路径，并在纯合成图片上验证此前新增的真实上游双视图变换是否能与 DINO/CPF/objective/SGD 串通。未读取 CIFAR、未产生 split、未启动正式训练，也未修改默认训练器。

上游实现审计发现：官方 CIFAR-100 配方是固定 80/20 类别划分，`prop_train_labels=0.5` 形成 20k known-labeled、20k known-unlabeled、10k novel-unlabeled；`subsample_instances()` 将 NumPy seed 重置为 0，因此传入 seed 不控制该 labeled 子集；代码计算的 per-class known validation 在 `split_train_val=False` 时被丢弃。WeightedRandomSampler 以 replacement 从 labeled/unlabeled 两个来源抽样并给予总质量近似各 50%，默认每 epoch 抽 50k 再 drop 不完整 batch；这不是 unique-example 均匀遍历。训练循环每 epoch 读取并记录 mixed unlabeled train 的真标签 all/old/new accuracy，虽然展示的代码没有用它选 checkpoint，但不符合本地 sealed-label 协议，不能直接移植。checkpoint 每轮覆盖为 `{model, optimizer, epoch}`；没有保存 scheduler、AMP scaler、RNG、sampler generator、配置，也无 resume 分支，无法精确恢复。

因此，严格复现上游 protocol 与本地 sealed-label confirmatory study 是两种不同目标。未来本地 runner 需隐藏 unlabeled 标签，声明 sampling/batch-role policy，定义 known-only monitor/selection，完整保存与恢复训练状态，锁定 fresh split 和独立评估来源；这些不是本次已实现功能。本阶段只得到“真实 transform + optimizer smoke-test 通过”，不能声称完成 CPF 训练资格门。

重新运行 `python -m pytest tests/test_cpf_views.py tests/test_cpf_vit_adapter.py tests/test_compositional_primitive_field.py -q`：`27 passed`。随后用固定哈希校验通过的缓存 DINOv1 checkpoint，在 CUDA、underlying synthetic batch=2（拼接后 4 views）上跑单步：两视图输入 `[4,3,224,224]`，global feature `[4,768]`、projection `[4,256]`、logits `[4,100]`；loss `5.2537`，41,222,915 个 trainable params，55 个 optimizer-state tensors，forward/backward/SGD 状态有限且 watched 参数确实更新；峰值 allocated/reserved `1,007,772,672 / 1,124,073,472` bytes。日志仅用于验证程序链路，随机初始化 CPF 的控制差异不是方法效果。PyTorch `weight_norm` deprecation warning 非致命。

再对 synthetic underlying batch `4/8/16/32/64` 各做一次同配置单步探测，拼接后视图数为 `8/16/32/64/128`，五次均 finite。峰值 allocated/reserved 依次为 `0.943/1.031`、`0.953/1.170`、`1.204/1.396`、`1.884/2.113`、`3.258/3.682 GiB`。官方 batch=128 未运行：当时 8-GiB RTX 4060 Laptop 当前可用约 6.8 GiB，已有 batch64 保留显存约 3.68 GiB，考虑运行时工作区和桌面占用，不能在未锁正式预算前有根据地赌能否容纳完整 batch128。该说明仅是未尝试的资源风险判断，不是 batch128 OOM 结论或运行能力声明；不以 accumulation 代替，因为会改变对比损失的负样本组成。各 batch 的精确值与限制见 CPF protocol 的 synthetic batch-size probe 小节。

完整限制、采样计算、数据角色 caveat 和后续 gate 见 [`cpf_vit_paired_feasibility_protocol_draft_20261206.md`](docs/team_a_representation/cpf_vit_paired_feasibility_protocol_draft_20261206.md) 的 2026-12-07 审计节。本地工作区原本有大量未提交工作，本次继续保留且未暂存、提交或推送。

## 2026-12-06：CE encoder 学习率稳定性审计设计草案

seed 2198 的 Born-Again 筛查因 G0 和 G1-CE 的 ResNet-18 表征塌缩而失效；两者默认
encoder LR scale 为 `1.0`，此前成功的 seed 2197 known-only ResNet-18 student 使用
`0.1`。该跨 split 对照只能产生优化器假设，不能作因果结论。下一步先讨论一项独立的
CE-only 工程稳定性审计：在新 semantic-hard split 上配对检查 teacher/student 两个训练
入口的 encoder scale `1.0` 与 `0.1`，其它配方固定，且不训练 KD、不访问 unknown/test。

实现核查时发现 `--encoder-lr-scale` 同时注册在 `add_common` 与 `train_teacher` 子命令，
导致 argparse 参数冲突，所有训练命令均无法解析。已移除重复子命令定义，改为让共享参数
同时控制 teacher/student encoder 组；默认仍为历史 `1.0`、head LR 不变。增加 CLI 参数测试。
随后加入 known-selection raw feature norm、跨样本标准差/有限性指标与 opt-in 的 teacher/student
epoch-wise fail-fast；一旦特征非有限或塌缩，将保存配置与已完成历史并中止，失败记录存在时拒绝覆盖。
现在 teacher/student 均在 opt-in guard 下记录首批 CE encoder 梯度，并要求其有限且非零；此诊断通过
`autograd.grad` 计算，不写入 `.grad`、不改变正常 backward/update。raw feature norm / 跨样本标准差任一
不高于 `1e-8` 或出现非有限值也会在当 epoch 保存失败记录并停止；该数值门是全零/常量特征 detector，
不等同性能门槛。专项 guard+optimizer 测试 `18 passed`，加完整 core behaviors 后共 `356 passed`
（1 个已有 PyTorch scalar-conversion warning）；编译和 diff 检查通过。

仅形成设计草案 [`ce_encoder_lr_stability_audit_design_20261206.md`](docs/team_a_representation/ce_encoder_lr_stability_audit_design_20261206.md)。
首轮注册设计、`1e-8` collapse cutoff 的外部/独立审查与 dry-run 角色检查尚未完成，
因此草案不构成注册或训练授权；未生成 fresh split，也未加载/训练模型。此阶段未单独提交或推送，以免把同一
工作区里其他未审阅的 12/6 修改混入提交。

## 2026-12-06：Born-Again 同构学生传递筛查被训练表征塌缩否决

按预注册协议在 semantic-hard seed 2198 上进行了 known-only G0 CE 教师与 G1-CE 对照训练。
训练流程虽完成 G0、G1-CE，但审计后判定本轮**无效，不得作为方法结果引用**：两者选择集每轮准确率都
停留在 `1/60 = 0.0166667`；G1-CE 的 CE encoder 梯度范数第 2–4 轮为零。只读检查平衡选择样本时，
G0 和 G1-CE 的最终 encoder 特征均逐样本严格为零，logits 只剩分类器 bias，确认是表征塌缩而非普通的
低分波动。数据批次图像张量非恒定，已知标签映射为 `[0,59]`，角色数量正确。初审把 `proto/center/
supcon/unc` 的**原始分量 meter**误当成有效辅助损失；复核发现训练循环会在系数为零时仍报告原始值，
保存配置中 G0/G1-CE 所有辅助 `alpha_*` 均为零，因此不能据原始 meter 断言辅助目标参与优化。

识别异常后中断 G1-KD（未完成），不读取 sealed monitor，不以 seed 2198 修复重跑，也不开展下一代训练。
所有 split、G0/G1-CE checkpoint 与历史、G1-KD 部分输出均保留，仅作失败证据。下一次尝试须单独预注册
fresh split，并在全量训练前加入早期 smoke gate：检查 encoder 最终特征非零、CE encoder 梯度非零及
选择集表现脱离 `1/60`；门失败即停止且不启封 monitor。详情见
[`born_again_ce_student_teacher_protocol_20261206_s2198.md`](docs/team_a_representation/born_again_ce_student_teacher_protocol_20261206_s2198.md)。

进一步对照 seed 2197 的 known-only ResNet-18 学生配置与选择历史：其输入/优化器主体设置接近，`encoder_lr_scale=0.1`，
四轮 selection accuracy 为 `0.587/0.660/0.669/0.710`；本次 G1 未覆盖该字段，实际沿用默认 `1.0`，即 encoder 学习率
高 10 倍。这提供了 G1 collapse 的可疑解释，但尚非因果验证；G0 教师使用独立的统一 AdamW `lr=0.001`，不能直接套用该推断。
因此下一次 fresh 注册必须明示 G0/G1 各自的优化器分组及 encoder LR，并加早期表征健康门。本轮不复用 seed 2198 训练做验证。
进一步在同一已知选择样本上逐层追踪 G0：layer-4 输入与第一个 BasicBlock 输出仍非零，第二个 BasicBlock 的 post-add/ReLU 输出首次变为全零；具体参数更新机制尚未确认。G1-KD 中断前没有保存 epoch 级训练诊断。
末块分解显示，G0 BN2 后 residual branch 从预训练时均值 `+0.518` 变成 `-2.996` 且所有坐标都为负；其冻结 running-var 均值为 `0.0127`。末块 conv2 权重相对预训练权重变化范数为 `0.454`，layer-4 整体更新范数约为初值 `0.245`；G1-CE 数值近似（`0.454/0.244`）。这支持“全量 encoder 更新过大与冻结 BN 统计共同造成坍塌”的机制假设，但仍需独立 fresh 实验才能作因果确认；当前 split 禁止复用验证。

## 2026-12-05：SPRKD 弱教师候选证据与 Team A 适配筛查

针对 EMA 只带来少量 top-1 修正、未改善整体 teacher rank 的结果，检索并核对了
SPRKD（arXiv:2607.23346v1）及论文链接的官方仓库固定提交
`67f587907ace8a2e4373473ecdae648e04871a29`。该方法是 Hessian/saddle trajectory
追踪、参数区域聚合与 student 参数注入，不是新的 logits/uncertainty KD 损失。官方
README 的 errata 指出：v1 Response-KD 对照漏掉标签目标且 KD 输入已经 Softmax；原 NHE
未实际更新参数；多教师 saddle aggregation 只保留一个缩放 snapshot；论文 CIFAR-100/MNIST
补充结果没有对应代码或日志，修正版五 seed/500 epoch 复现仍未完成，当前 epoch-level
日志也未显示 SPRKD 高于 scratch control。加上该方法不直接针对 novel geometry、依赖 Hessian
轨迹与架构适配且无当前 fresh split–teacher 输入，决定不移植、不训练；这是否定当前可比性与
证据门，不是宣称修正版方法无效。来源、版本与复核限制见
[`sprkd_weak_teacher_candidate_screen_20261205.md`](docs/team_a_representation/sprkd_weak_teacher_candidate_screen_20261205.md)。
未复制代码、未加载本地数据/模型、未进行 CIFAR 或 unknown/test 评估。

## 2026-12-05：known-only SimCLR 教师候选审查；转向 EMA/KD 表征归因审计

核对了 Google Research SimCLR 论文/官方仓库、当前 NT-Xent 实现、CIFAR 增强及
近期 Team A 的监督对比/教师/学生结果。仓库 NT-Xent 只用于 discovery pool，已有
known-label SupCon 也不等同于无标签双视图预训练；因此 SimCLR 机制确实未被直接试过。
但官方单卡 CIFAR 配方是 ResNet-18、batch 512、1000 epochs、温度 0.5；论文同时指出
原始大 batch 超参不能直接迁移到小 batch。项目如改成 ImageNet-pretrained ResNet-34、
known-only 60 类子集、不同图像分辨率和较短预算，便会引入未验证优化器、增强及预算
假设；即使已知类教师筛查通过，也不能解决 EMA teacher 在学生 KD 中未优于 CE 的现有
瓶颈。故本轮不生成 split、不实现或训练 SimCLR；该判断只表示当前 Team A 屏查不具备
足够可比性，不是对 SimCLR 方法效果的否定。GPU 合成吞吐测试（不读取 CIFAR 数据）显示
ResNet-34、64px、FP16、两视图 batch 128/512 约需 `0.55/0.31` 小时完成 100 epochs，
说明主要阻碍是方法与协议适配，不是显存或算力；实测值不含真实数据增强/加载时间。
来源和边界见 [`simclr_known_only_teacher_candidate_screen_20261205.md`](docs/team_a_representation/simclr_known_only_teacher_candidate_screen_20261205.md)。

更直接的问题是 EMA 教师两 split 的 known-only 质量门均通过，但 seed 2189 的 EMA-KD
学生没有优于 online-KD，且两者都低于 CE。为区分教师表征局部类别结构与学生迁移结果，
另登记一个只读 retrospective audit：同一 semantic-hard seed 2189 的 27,000 个 known-train
样本作检索库、3,000 个 known-validation 样本作查询，对齐 online/EMA ResNet-34 与
CE/online-KD/EMA-KD ResNet-18 五个已有 checkpoint，比较已知分类、NLL、表征几何及
same-label purity@5/hit@5。该审计不训练、不重新选 checkpoint、不访问未知/测试数据，
不更改此前 EMA→student stop decision；协议先行记录于
[`ema_student_neighborhood_attribution_audit_20261205.md`](docs/team_a_representation/ema_student_neighborhood_attribution_audit_20261205.md)。

只读审计已完成：五个冻结模型均使用相同 27,000 known-train 检索库和 3,000 known-validation 查询。EMA teacher 相对 online teacher 的 known-validation accuracy `+2.47 pp`、NLL `−0.0925`、macro purity@5 `+1.61 pp`、hit@5 `+0.90 pp`；normalized within-class cosine distance `−0.0036`，between/total scatter `+0.0021`。但 EMA-KD 相对 online-KD accuracy `−0.03 pp`、NLL `−0.0084`、purity@5 `+0.18 pp`、hit@5 持平；相对 CE-only accuracy 仍低 `1.70 pp`、NLL 高 `0.0730`。因此仅能描述为 EMA teacher 的已知类邻域略好，但该结构没有显示为 EMA-KD 学生的明确收益；不能据此推断因果或新类发现表现，维持停止 EMA→student 迁移的决定。全程只读 frozen checkpoint，未构造/迭代 unknown/test；机器 JSON 为 gitignored `analysis/team_a_ema_student_neighborhood_attribution_20261205_s2189.json`。在线 teacher checkpoint 未保存 best-epoch 字段，epoch 13 由同一 config 与 history 核实；EMA checkpoint 保存 `ema_best_epoch=15`。脚本 `scripts/audit_ema_student_neighborhood_attribution.py` 编译通过，报告结构/known-only 隔离断言通过，专项测试 `2 passed`（需 `python -m pytest` 调用）；`git diff --check` 通过。

## 2026-12-05：EMA teacher known-only logit-rank 互补性探索审计

接续 EMA 教师邻域归因结果，对 seed 2189 的 frozen online/EMA teacher 与 CE-only student
做一项预先登记的只读探索审计。输入是同一 3,000 条 known-validation；以 CE 错分的 799 条
样本定义子组，计算真实类 rank、MRR、top-k 与配对 rank 优劣。EMA 相对 online teacher 在该
子组 top-1 `+4.01 pp`、MRR `+0.0241`、平均真实类 rank `6.68→6.43`，但 top-5
`66.58%`，低于 online 的 `67.21%`，更低于 CE 的 `77.22%`；top-10 也低于 CE
（`80.73%` vs `90.61%`）。EMA 对 online 的配对 rank better/equal/worse 为
`37.67%/30.66%/31.66%`，平均 rank advantage `+0.255`。结果符合“少数样本被纠正到 top-1，
但整体排序质量仍弱于 CE”的描述性解释，不证明 teacher-target transfer 有用，也不构成新类发现
证据。没有训练、校准、筛选或 unknown/test 评估；不据此开启新训练分支，维持 EMA→student
stop decision。报告为本地 gitignored `analysis/team_a_ema_teacher_rank_complementarity_20261205_s2189.json`
（SHA-256 `CA4FED381B7F521D30F5AABB59665EA0C2C1BCE4F901E2DF5319E6331FD74183`），
协议和限制见 [`ema_teacher_rank_complementarity_audit_20261205.md`](docs/team_a_representation/ema_teacher_rank_complementarity_audit_20261205.md)。
runner 编译、参数与配置/epoch 预检通过；相关专项测试 `7 passed`，`git diff --check` 通过。

## 2026-12-05：PL-KD 暗排序蒸馏文献候选筛查

继续寻找区别于换 backbone/权重及 uncertainty reweighting 的候选，审阅了
Denipitiyage et al. 的 PL-KD 论文（arXiv:2611.40337v1）。其把教师概率与
Plackett–Luce/ListMLE 式逐样本类别排序结合；本地代码无 PL-KD/ListMLE/RankOOD，
与 LUD 的 Spearman rank correlation 也非同一损失。论文在 CIFAR-10/100、ImageNet-200
ResNet-18 上使用 100 epochs，报告核心是 OOD AUROC/FPR95；其预算和 endpoint 与当前
Team A known-only 教师/表征门不同。未找到论文所指的官方开源实现，也没有可用 fresh
split–teacher 配对。故本轮仅登记为跨工作流候选，不实现、不训练、不生成 split；若后续
确认可做，先完成公式级单测，再注册 fresh-split 对照和有权限的 OOD 评估。完整审查和
边界见 [`pl_kd_dark_ranking_candidate_screen_20261205.md`](docs/team_a_representation/pl_kd_dark_ranking_candidate_screen_20261205.md)。
未使用 OOD/test 标签或指标，也未改变既有停止决策。

## 2026-12-05：RDD 表征差异蒸馏候选筛查

继续搜索不依赖混合未知池的教师/学生表示关系方法，审阅 Mugisha 与 Irakiza 的
Representational Difference Distillation（arXiv:2610.15997v1）。RDD 周期性计算
teacher/student pairwise distance ranks 的不对称差异亲和矩阵，再引导带 memory bank
的对比正负样本选择与逐样本加权；这不同于当前均匀 batch relational KD，也不同于 CRD，
但其 memory contrastive 核心与 CRD 重叠。论文只报告 ResNet-32x4→ResNet-8x4 的 CIFAR-100
单 seed、240 epoch 结果，并自述 RDD/CRD 差异小于常见 seed 波动。公开实现未找到。
关键前置门也不满足：已登记的三个 known-only split 上，当前 formal teacher 的
same-label purity@5、hit@5 都低于 CE 学生；CRD 因此已停用当前教师作为邻域锚点。没有
fresh split–matched teacher。故不实现、不训练、不重用旧 split 做 RDD 性能筛查。若未来
新教师通过 known-only 邻域门，再考虑实现，并先覆盖 rank ties、方向、self-neighbor、memory
identity/refresh 与恢复状态单测。完整审查见
[`rdd_representational_difference_candidate_screen_20261205.md`](docs/team_a_representation/rdd_representational_difference_candidate_screen_20261205.md)。
未访问 unknown/test 数据或标签。

## 2026-12-05：HACD 跨样本 logits 关系蒸馏候选筛查

审阅 Wang 与 Zhou 的 HACD（arXiv:2611.10672v1）。它先中心化并温度软化 teacher/student
logits，再将其映射成单位概率方向，用 moderate-view teacher targets 对 student 的中/强增强
视图做 batch 内双向对比匹配；不是逐样本 KL，也不是已有特征距离关系 KD。论文在 CIFAR-100
异构架构（如 Swin/ViT→ResNet）上报告优势，先将 32×32 图像上采样到 224；教师在目标数据集
上预训练后冻结，且有设置不使用学生 GT CE。官方代码称发表后开源，当前未发现源码链接。

机制上与本地实现不同，但论文主要证据来自异构迁移，而 Team A 是同家族 ResNet teacher→student；
更关键的是，HACD 将每个 teacher target 同时用于一个样本正例和其它 batch 样本负例，目标可靠性
不足会扩散为整批关系噪声。当前 teacher 的 known same-label 邻域落后 CE，且 clean-view 相对增强
view 的可靠性未在两 split 通过，故不满足前置条件；224px 与较长训练配方也会引入多因素差异。
因此保留为候选，不实现、不训练、不建 split。未来仅当新教师通过概率/可靠性门且问题明确为
跨视图 logits 关系迁移时再重审。详见
[`hacd_heterogeneous_logit_candidate_screen_20261205.md`](docs/team_a_representation/hacd_heterogeneous_logit_candidate_screen_20261205.md)。
本轮未访问 unknown/test 数据或标签。

## 2026-12-05：iBOT 候选教师资格审计

已找到并本地校验官方 iBOT ViT-S/16 ImageNet-1K checkpoint（86,710,517 bytes；SHA-256
`58BA95F2B14298C76C3DF0A24B77189714AA8076501BFF325107F28A9697A4B8`）。固定版
DINO ViT-S/16 架构可严格加载匹配张量；224×224 合成前向与线性头反向均为有限值。
这只验证 checkpoint 可用，不代表它是合格教师。iBOT masked-patch-token self-distillation
与已筛查 DINO-v1 的 global image-level self-distillation 机制不同，但当前可运行筛查仍是
同一 ViT-S/16 冻结线性头 package。DINO seed 2194 的已登记协议明确停止后续 backbone/weight
sweep，且该候选筛查的 NLL、类内距离和 between/total scatter 三门失败。为避免用换权重
追逐失败结果，本轮不生成 seed 2195、不实现 iBOT runner、不训练；保留 checkpoint 为本地
候选资产。资格审计、来源/污染证据边界与决策见
[`ibot_candidate_eligibility_audit_20261205.md`](docs/team_a_representation/ibot_candidate_eligibility_audit_20261205.md)。
未构造 CIFAR 数据或访问 unknown/test；checkpoint 单独许可尚未确认，不做分发。

## 2026-12-04：DINO-v1 冻结特征教师筛查运行器审计与预检

接续已提交的 seed `2193` known-only 候选筛查协议，先审查并修复运行器的
启动前保护：运行阶段现在必须校验登记内容、当前模型权重/源码 provenance
以及完整 60/40 类划分，避免只因登记 JSON 存在就误启动；正式登记阶段会在
目标设备重新加载固定 DINO-v1 ViT-S/16 权重并对合成 224×224 输入检查
384 维有限特征。补充了六项晋级门的边界与逐门否决测试，以及 split/登记
校验测试，专项测试 `9 passed`，脚本编译及 `git diff --check` 通过。

GPU smoke test 在 CUDA 上成功（batch 2，输出 `[2,384]`，全有限）；DINO
与 ResNet 权重、固定源码文件 SHA-256 均匹配。协议登记 JSON 已写至忽略的
`analysis/team_a_dinov1_frozen_teacher_screen_20261204_s2193_protocol.json`，
标记 known train/validation 为 `27000/3000`，unknown/test 构造及用于选择均为
false。检查确认 seed `2193` split、两臂运行目录和机器报告均不存在；截至
本记录，尚未生成 split、读取 CIFAR 图像标签或启动训练。本阶段只更新运行器
保护和测试，不改变预注册比较臂、阈值或已知/未知数据边界。

同日后续阶段：按已提交协议生成唯一的 semantic-hard seed `2193` 类别 split，
JSON SHA-256 为
`5B12A8CBF7ECD9D46AAF965B53CDD3F41775B0CADD80A5DADFDFE1D1E0E6F71A`；验证为
60 known / 40 novel，互斥且覆盖 CIFAR-100 全部类别。正式训练前又从本地
CIFAR-100 train 元数据核对：每个 known 类恰有 500 张图像、过滤结果与 split
known 类完全一致、known-to-contiguous-label 映射与 split 顺序一致；known-only
数据视图 30,000 行，训练/验证索引 27,000/3,000，无交集且完整覆盖。控制教师
`known_split_mode` 默认值已核实为 `random`，与候选使用同一
`split_known_indices` 配方。训练尚未启动；首次 split 生成命令转义曾留下字面
`\\n` 并被 JSON 解析器拒绝，修正尾行后已重新解析并完成以上校验。

## 2026-12-03：ResNet-50 已知类教师候选筛查预注册

现有 ResNet-34 教师在已知类近邻质量和标准 KD 学生迁移上均未显示可靠优势；EMA 教师的质量提升也未在 seed 2189 转化为学生准确率收益。为检验一个与旧路线不同、可证伪的教师假设，预注册在 CIFAR-100 semantic-hard 新 split seed `2192` 上比较匹配的 ImageNet-1K 预训练 ResNet-34 与 ResNet-50 教师。两臂固定 15 epochs、27,000/3,000 known train/validation、CIFAR transform、AdamW、`alpha_unc=0.1`，关闭 EMA，仅改变 backbone；unknown/test 不构造、不评估。

ResNet-50 只有同时满足 known-validation accuracy 至少 `+1 pp`、NLL 不劣于 `+0.02`、within-class cosine distance 回退不超过 `0.02`、between/total scatter 下降不超过 `0.02`，且 macro purity@5 与 hit@5 均回退不超过 `0.02`，才进入独立登记的学生迁移阶段；否则停止该候选，不扫架构或超参。协议见 [`resnet50_teacher_candidate_screen_20261203.md`](docs/team_a_representation/resnet50_teacher_candidate_screen_20261203.md)。目前仅完成最小模型支持及 focused test（`2 passed`）；split、预训练权重和 teacher 训练尚未开始。

## 2026-12-03：DIAN-KD 文献机制审计预注册

筛查新论文 DIAN-KD（arXiv:2612.03713v1）：其核心是 student 训练于增强视图、teacher
用同一样本的干净视图提供锚定软目标；完整方法还包含 logit standardization、matched
view 和 mixup 分支。仓库已有双视图 student feature consistency，但并未建立这种有方向的
clean-teacher / augmented-student 输入配对；已有 error repair、RandAugment teacher 与弱
teacher诊断也不能替代该机制。因此不直接复制论文完整配方，而预注册一个无训练的先决条件
审计：用两个已有 EMA teacher，在各自 3,000 个 known-validation 样本上比较 clean-view 与
当前训练 crop/flip 三个独立增强视图的正确率、NLL、真类概率和预测变化。

两个固定 split 的 SHA 已先行核实（seed 2188：
`9E03E7472847A69D19FE10860BB1CF0C4A245030B417AE538B7A9E6278A17823`；seed 2189：
`28E70D4F056BEBFFC6B1B0AB87462EF4BDF0ED8322F89003BE51C0E3AC65BE67`）。审计只构造
CIFAR-100 train partition 中的 known-only 数据，标签仅用于推理后度量，不读未知池或测试集。
只有 clean teacher 在两 seed 上均比增强 teacher 高至少 `1.0 pp` 且 NLL 至少低 `0.02`，
才考虑单独预注册学生实验；否则停止该候选，不实现、不训练、不作发现评估。协议详见
[`dian_kd_clean_anchor_teacher_audit_protocol_20261203.md`](docs/team_a_representation/dian_kd_clean_anchor_teacher_audit_protocol_20261203.md)。

审计已按该协议执行：seed `2188` clean 相对三视图均值准确率 `+1.88 pp`、NLL `−0.0462`
（单 split 通过）；seed `2189` 准确率仅 `+0.38 pp`、NLL 反而 `+0.0169`（未通过）。两组
clean/aug top-1 disagreement 为 `18.39%/23.51%`，说明视图不稳定存在，但 clean target 的
正确性/校准优势未跨 split 复现。预注册门未通过，按停止规则不写训练实现、不训练学生、不扫
超参、不做 unknown/discovery 评估。两份机器报告 SHA-256 分别为
`F15E9C53C9E29C0B2F7710E43AD9CEEBF88B3FFF85AFA755F9EC45F48F7DFC80` 与
`C9178B53CB942F92ABA062DE1843332ACC345266C2590B55C8F49C6F3BE3C299`。运行器只构造 CIFAR-100
train partition 的 known-only 数据，训练/测试/未知访问标志均为 false；编译、4 个专项测试、
JSON 断言及 diff 检查通过。详细结果见上文所链协议。

## 2026-12-03：启用 CUDA 确定性设置后，学生训练完全重放通过

承接 loader-only 重放失败审计，先登记单因素复现控制：保持 seed `2189`、
固定 semantic-hard split、四轮 known-only ResNet-18 CE 配置、专用 loader
generator、初始化/数据划分/增强/优化器/验证门槛不变，只启用
`torch.use_deterministic_algorithms(True)`、cuDNN deterministic、关闭
benchmark/TF32，并在启动 Python 前设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。
固定 split SHA、source config 与 teacher path 在 runner 中校验；teacher
仅为共享入口要求提供路径，`alpha_kd=0`，未训练教师。

两次独立新目录拟合均顺利完成，无不支持的非确定性算子异常。四轮
known-validation accuracy、train CE 与未加权 train-KD 诊断完全一致；最终
所有 checkpoint 张量逐元素一致（最大绝对差 `0.0`），均选择 epoch 4，
known-val accuracy `72.70%`。KD 关闭，因此其记录值不参与目标。未构造或
迭代 unknown/test 数据。实验支持确定性开关足以让该固定设备/配置精确重放；
不能据此宣称定位到唯一 CUDA 算子根因，也不能追认此前 15 轮预算筛查有效。

机器报告（git-ignored）为
`analysis/team_a_student_deterministic_replay_20261203_s2189.json`，checkpoint
与 history 保留于 `runs/team_a_student_deterministic_replay_20261203_s2189_replay_{a,b}`。
协议见
[`student_deterministic_replay_protocol_20261203.md`](docs/team_a_representation/student_deterministic_replay_protocol_20261203.md)。
代码/协议提交 `0f43451` 已推送；本次结果日志待提交。

## 2026-12-03：学生训练 loader RNG 重放审计未通过

针对 12 月 2 日 15 轮预算筛查的前四轮复现失败，按单独预注册协议，
在 CIFAR-100 semantic-hard seed `2189` 固定 split 上，对同一四轮
ResNet-18 known-only CE recipe（`alpha_kd=0`）做两次独立拟合；只增加
opt-in 的 `--dedicated-student-loader-rng`，每次使用新目录。协议先于拟合
提交，dry-run、脚本编译、`git diff --check` 与核心测试通过。

重放未通过：epoch 2 验证准确率差最大为 `0.767 pp`，四轮 CE 与未加权 KD
诊断 loss 均有偏差，最终 checkpoint 最大参数绝对差为 `0.156913`。这里
train KD 数值由公共训练 loop 作为诊断项记录；`alpha_kd=0`，没有参与 CE
目标。独立只读控制确认相同 seed 下模型初始权重、完整 27,000 行 shuffle
顺序和首个增强 batch 完全相同。运行环境未启用确定性算法（PyTorch
deterministic algorithms 与 cuDNN deterministic 均为 false）。因此 loader
generator 单独不足以保证端到端 replay；CUDA 算子非确定性或训练中的后续
RNG 消耗是可能原因，但尚未被单独证明。结论不归因于训练预算或 KD 效果。

数据隔离断言通过：未训练教师，未构造或迭代 unknown/test。机器报告及两组
checkpoint/history 保留在 git-ignored 的 `analysis/` 与 `runs/`。不据此扫
epoch、seed、KD 权重或方法；若未来重开预算比较，先另行预注册确定性 kernel
replay 控制。协议见
[`student_loader_replay_protocol_20261202.md`](docs/team_a_representation/student_loader_replay_protocol_20261202.md)。

核心测试 `338 passed`，一条既有 warning。代码及协议当前提交为 `039bacc`；
本节实验结果记录待提交。

## 2026-12-01：EMA teacher pilot 工件未完整落盘，暂不作效果结论

按预注册协议在 semantic-hard CIFAR-100 60/40 seed `2188` 上运行
known-only ResNet-34 pretrained teacher，15 epochs、`alpha_unc=0.1`，同时维护
decay `0.99` 的同轨迹 EMA checkpoint。训练 history 记录在线模型 best epoch `14`、
known-validation accuracy `61.57%`，EMA best epoch `11`、accuracy `69.70%`。但训练进程
退出后只确认到 `teacher.pt`、配置和 history；`teacher_ema.pt` 与 `split.pt` 均缺失，
因此无法用保存权重重新测量 NLL 和表征几何，也无法确认 EMA 权重身份。history 的
验证准确率不能替代 checkpoint 审计，故首轮状态为**未完成/不晋级**，不将其用于方法
结论，不训练学生、不扫描 EMA decay，也不读取 unknown/test 结果。

为降低训练结束阶段丢失关键模型的风险，修改 finalization：先保存带
`finalization_complete=false` 标记的已选 EMA 权重，再计算已知类 prototypes/Gaussian
stats；全部完成后覆盖为完整 checkpoint。只读审计器拒绝缺文件、未完成标记或缺统计量
的 checkpoint。用户随后要求继续，因此于新目录
`runs/team_a_teacher_ema_20261201_s2188_retry1` 按原 seed/配置启动一次精确重跑，并完成了
训练及独立 known-only checkpoint 审计。重跑产物齐全：在线 best epoch `11`，EMA best
epoch `6`。同一组 3,000 已知验证样本上，在线准确率/NLL 为 `62.87% / 1.5716`，EMA 为
`69.37% / 1.0896`；EMA 相对在线 `+6.50 pp` accuracy、NLL `−0.4820`、normalized
within-class cosine distance `−0.0406`、between/total scatter `+0.1070`，四项预注册
门槛全通过。split SHA 校验及 27,000/3,000 known-only 行数验证通过，未构造/迭代
unknown/test 数据。机器审计报告为 git-ignored 的
`analysis/team_a_teacher_ema_20261201_s2188_retry1_known_only.json`。

结论仅为该 seed 同一训练轨迹上的 paired checkpoint-quality pilot 通过；不能外推为
独立复现、student transfer 或新类发现收益。下一步先做另一个 semantic-hard split 的
独立确认，EMA decay 不扫描；学生对照须待确认后另行预注册。协议与详细状态见
[`teacher_ema_known_only_pilot_protocol_20261201.md`](docs/team_a_representation/teacher_ema_known_only_pilot_protocol_20261201.md)。

### EMA 独立 split 确认预注册（seed 2189）

seed 2188 配对 checkpoint pilot 通过后，为判断结果是否能跨 class split 复现，使用
仓库既有 `scripts/make_cifar100_splits.py` 生成 semantic-hard seed `2189`，SHA-256
`28E70D4F056BEBFFC6B1B0AB87462EF4BDF0ED8322F89003BE51C0E3AC65BE67`。这是独立类划分和
known-validation partition，但每个 seed 内 online/EMA 仍是同一训练轨迹配对比较。预注册
完全复用 seed 2188 的 recipe：known-only CIFAR-100、ResNet-34 pretrained、15 epochs、
batch 64、64px、AdamW `lr=0.001 / wd=0.0001`、`alpha_unc=0.1`、CIFAR transform、4 workers、
paired-loader RNG、EMA decay `0.99`；checkpoint 按各自 known-validation accuracy 选取。
新输出目录为 `runs/team_a_teacher_ema_20261201_s2189_confirmation`。沿用四个 paired
门槛（accuracy 至少 +1 pp、NLL 不恶化超过 0.02、类内距离不恶化超过 0.02、between/total
scatter 不下降超过 0.02）。训练只用 known-only 数据，不构造/遍历 unknown/test，不训练
student。通过仅支持两个 class split 上的 known-only teacher checkpoint 质量改善，随后才
能另行预注册 student transfer。详细预案见上方协议文档。此处登记完成后方开始训练。

确认训练已完成 15 epochs，在线 best epoch `13`、EMA best epoch `15`。两个 checkpoint、
`split.pt`、history 与 config 均已落盘；使用只读 known-only 审计脚本在同一 3,000 个
known-validation 样本上重载评测。在线 accuracy/NLL 为 `61.30% / 1.8120`，EMA 为
`63.77% / 1.7195`；EMA 相对在线 accuracy `+2.47 pp`、NLL `−0.0925`、normalized
within-class cosine distance `−0.0036`、between/total scatter `+0.0021`。四项预注册门槛
全部通过。split SHA、27,000/3,000 known-only 行数及 checkpoint/history/config 一致性均
通过；审计确认 unknown/test 数据集未构造、样本未迭代，且未训练 student。机器结果保留于
git-ignored 的 `analysis/team_a_teacher_ema_20261201_s2189_confirmation_known_only.json`。

因此 EMA teacher checkpoint 质量改善在 seed `2188` 和 `2189` 两个 class split 上均通过
既定 known-only 门槛，支持进入一个**另行预注册**的 student-transfer 对照；这不是 student
迁移改善或新类发现收益的证据，不得据此替换正式默认 teacher/KD 配方。decay 未扫描，
未知/测试结果未用于训练、选模或结论。

### EMA→student transfer screen 预注册（seed 2189）

EMA 教师已在两个 semantic-hard split 上通过 known-only checkpoint 质量门后，按既有教师
预算传递实验的 CE/KD-only、全 known-train、四 epoch student recipe，预注册一个 fresh-to-this-
question 的单 split 迁移筛查。固定 seed 2189，同一 27,000 known-train/3,000 known-validation
划分，三臂为 CE-only、standard KD + online teacher、standard KD + EMA teacher；两 KD 臂仅
冻结教师 checkpoint 不同。学生 architecture/初始化 seed、数据顺序、优化器、温度、known-val
accuracy 选模及训练预算相同；feature/rejection KD、辅助损失、unknown-pool training、拒识、
calibration 和 discovery 全关闭。只审计 known-validation accuracy、NLL 和表征几何，并核对
逐 epoch KD loss/gradient/分类头更新。不得构造/迭代 unknown/test，不调用 teacher fitting。

EMA-KD 相比 online-KD 的预注册 screen 要求 accuracy 至少 +1 pp、NLL delta ≤ +0.02、类内距离
delta ≤ +0.02、between/total scatter delta ≥ −0.02，且两个 KD 臂四轮机制均有效。只有 screen
通过且 EMA-KD 相对 CE 的 accuracy 不低于 1 pp 以上、NLL 不恶化超过 0.05、两几何门也不过度
退化，才另行注册下游检测/发现；否则停止，不扫 KD 权重、不更改默认。该阶段不声称发现收益。
完整协议见 [`ema_teacher_student_transfer_protocol_20261201.md`](docs/team_a_representation/ema_teacher_student_transfer_protocol_20261201.md)，
运行器为 `scripts/run_teacher_ema_student_transfer.py`。登记后再 dry-run 与训练。

## 2026-11-27：冻结教师在 CE 错误样本上的类别排序互补性未过门

为回答既有教师质量审计尚未量化的问题——CE 学生已经分错时，教师的完整类别排序
是否仍提供可蒸馏的正确类信息——对正式冻结教师与 CE-only 学生做了 known-only 配对
复核。使用 semantic-hard CIFAR-100 60/40 的 seed `42/123/3407`，每个 split 同一
3,000 个已知验证样本，类别排序按 logit 降序计算真实类 rank。标签仅在推理后用于
CE 错误分组和真实类排名；未训练、校准、选择 checkpoint，也未构造测试集或未知池。

| seed | CE 错误样本数 | 教师/CE MRR | 教师/CE top-5 | 教师 rank 更好/相同/更差 |
|---:|---:|---:|---:|---:|
| 42 | 854 | 0.4354 / 0.3521 | 64.17% / 79.16% | 42.97% / 12.41% / 44.61% |
| 123 | 824 | 0.4209 / 0.3440 | 62.50% / 77.79% | 40.78% / 13.71% / 45.51% |
| 3407 | 852 | 0.4441 / 0.3460 | 62.21% / 77.82% | 43.43% / 11.74% / 44.84% |

教师 MRR 三组高于 CE，是因为教师在 CE 错误样本中仍有 `24.9%–28.9%` 的 top-1
正确率，而 CE 在该子集的 top-1 按定义为零；但教师 top-5 三组都低于 CE，配对 rank
平均优势（`CE rank - teacher rank`）也三组均为负。预注册门要求 MRR 至少 2/3 seed
改善且 top-5 至少 2/3 seed 不退步；实际为 `3/3` 与 `0/3`，整体不通过。故不基于
现有教师再做 teacher-error / uncertainty target-repair 训练臂。可保留“教师有少量
互补 top-1 命中、但整体软目标排序不如 CE”的窄结论；三类划分有重叠，不能视为独立
统计复现，也不能据此否定强教师下的 KD。

复现协议、指标定义和停止判定见
[`docs/team_a_representation/teacher_ce_rank_complementarity_protocol_20261127.md`](docs/team_a_representation/teacher_ce_rank_complementarity_protocol_20261127.md)，
runner 为 `scripts/audit_teacher_ce_rank_complementarity.py`，测试为
`tests/test_teacher_ce_rank_complementarity.py`。三个逐样本机器报告在 git-ignored 的
`analysis/team_a_teacher_ce_rank_complementarity_s{42,123,3407}_20261127.json`。

## 2026-11-27：教师预算学生传递门未通过，停止该 pilot

在 seed `2182` 的 semantic-hard CIFAR-100 60/40 split 上完成了预注册三臂
学生对照：同一 ResNet-18 配方、四个 epoch、全部 27,000 个 known-train 样本、
3,000 个 known-validation 样本和 known-accuracy checkpoint selection。三臂只改变
KD 是否启用及 KD 教师预算（5 或 15 epoch）；未使用未知/测试标签训练或选择模型。

| 学生臂 | known-val accuracy | NLL | 相对 CE accuracy |
|---|---:|---:|---:|
| CE-only | 72.47% | 0.9629 | 基准 |
| 5 epoch teacher + standard KD | 68.77% | 1.1081 | -3.70 pp |
| 15 epoch teacher + standard KD | 69.90% | 1.0960 | -2.57 pp |

5 epoch KD 的 normalized within-class cosine distance 比 CE 低 `0.0141`，
between/total scatter ratio 高 `0.0214`；15 epoch KD 对应变化为 `-0.0014` 和
`-0.0065`。几何信号不一致，且两个 KD 臂的分类准确率和 NLL 都差于 CE，故不满足
预先规定的传递门。15 epoch 教师相对 5 epoch 教师只让学生准确率回升 `1.13 pp`，
仍低于 CE `2.57 pp`；单 split 结果不能推广为教师预算的一般效应。

随后仅对已有检查点执行 audit-only 复核，未重训。机制报告明确区分 raw KD 分量与
`alpha_kd` 加权后的有效贡献：CE 臂 `alpha_kd=0`，其 raw KD gradient 非零但有效
KD loss/gradient 为 0；两个 standard-KD 臂 `alpha_kd=1`，4/4 epoch KD loss、KD
分量梯度及学生分类头更新均非零。结论是 KD 确实进入优化，但机制生效不代表收益为正。
重算指标与旧报告逐项一致；报告标记未构造 test split、未迭代未知/测试样本。v2 结果：
`analysis/team_a_teacher_budget_transfer_full_known_20261127_s2182_v2.json`；复现实验、
限制及停止门记录于
[`docs/team_a_representation/teacher_budget_student_transfer_protocol_20261127.md`](docs/team_a_representation/teacher_budget_student_transfer_protocol_20261127.md)。

决策：不对 seed `2182` 做检测/聚类后验搜索，不调 KD 权重，也不改正式默认配置。
本实验只否定“单纯增加这位教师训练轮数即可让 standard KD 超过 CE”这一具体假设，
没有检验 uncertainty-KD，因此不能据此否定或确认不确定性加权的增量作用。

## 2026-11-27：seed 2182 教师训练预算复核完成

完成 2026-11-26 预注册 pilot 的 15 epoch 处理臂，并在同一 fresh semantic-hard
60/40 split、同一 27,000 个 known-train 样本和 3,000 个 known-validation 样本上，
对冻结的 5/15 epoch 教师做 deterministic known-only 评估。训练轮数是唯一处理因素；
未训练学生，也未创建 test dataset 或 unknown-pool loader。CIFAR train targets 仅按
预注册类别清单筛出 known 子集；未知类指标未用于选择或调参。

| 教师预算 | known-train accuracy | known-validation accuracy | known-validation NLL |
|---:|---:|---:|---:|
| 5 epochs | 59.98% | 53.30% | 1.8376 |
| 15 epochs | 79.77% | 59.33% | 1.9605 |
| 15 - 5 | +19.79 pp | +6.03 pp | +0.1229（变差）|

延长训练确实提升了 top-1，验证集提升 6.03 pp；但训练集提升远大于验证集，且
验证 NLL 恶化，说明 top-1 改善不等于概率质量全面改善。单个 fresh split 只能视为
预算 pilot，不能据此认定教师问题已解决或推广到正式 seeds。完整逐项指标见
`analysis/team_a_teacher_budget_s2182_known_metrics_20261127_v2.json`，复核脚本为
`scripts/audit_teacher_known_metrics.py`。v2 修正了先前版本通过通用 bundle 顺带构造
test/unknown dataset 的审计实现；指标在相同 known-only 样本上重算，旧 JSON 不再作为
数据隔离声明的依据。

本轮还检查了 `scripts/run_uncertainty_kd_core_pair.py`：该 runner 只会复用由
`--tag` 和 seed 推导出的 `runs/{tag}_s{seed}_teacher/teacher.pt`；如果文件不存在，
就会调用 `fit_teacher` 重新训练，且没有外部冻结教师 checkpoint 参数。因此目前
不能直接用它做 5/15 epoch 教师的学生配对实验。下一步如要测试预算改善能否传到学生，
应先给 runner 增加显式 checkpoint 输入及配置/来源校验，再 dry-run 确认不会重训教师，
然后用同一 seed/split 比较 CE、5-epoch-teacher standard-KD、15-epoch-teacher
standard-KD；只有先看到分类/表征传递，再进入未知检测与发现评价。不得用未知标签
选择 checkpoint 或方法，也不得覆盖正式结果。

学生传递阶段首次启动时发现继承配置仍保留 `matched_discovery_pool=true`，实际每轮
只有 21,600 个训练样本（338 batches），不是纯分类/KD 对照计划中的完整 27,000 个
known-train 样本。该 run 在学生 checkpoint 保存前停止；没有模型指标纳入实验结果，
原 protocol JSON 保留为中断记录。runner 已修正为关闭 matched discovery 留出，并在
dry-run 报告训练样本数和每轮 batch 数；有效重跑使用新 tag
`team_a_teacher_budget_transfer_full_known_20261127`。

## 2026-11-26：正式 KD 结果的教师质量门审计

在继续提出新的 KD 损失前，先核对正式 seed `42/123/3407` 所用教师是否具备
足以指导学生的 known-class 验证能力。下表先列出教师配置中保存的 best validation
值，直接读取已有 teacher/student `config.json`
与教师训练记录，并与 2026-11-26 的冻结学生分类影响审计交叉核对；没有重训、
改 checkpoint、加载未知标签或重新评估下游指标。

| seed | ResNet-34 教师 known-val 准确率 | CE 学生 known-val 准确率 | standard-KD 学生准确率 |
|---:|---:|---:|---:|
| 42 | 50.53% | 71.57% | 68.20% |
| 123 | 55.44% | 72.53% | 69.00% |
| 3407 | 51.89% | 71.60% | 70.73% |

进一步的 known-only 冻结评估显示，教师 known-train 准确率为
`58.19%/66.31%/58.19%`，CE 学生为 `81.81%/83.36%/80.33%`；known-validation
教师为 `50.90%/55.93%/51.60%`，CE 学生为 `71.53%/72.53%/71.60%`。教师平均
验证准确率 `52.81%`，CE 学生 `71.89%`，相差 `19.08 pp`；教师在 known
validation 的错误率为 `44.07%–49.10%`。

逐样本错误重叠进一步显示：在教师错误的验证样本上，CE 学生错误率为
`31.19%/46.82%/41.74%`，standard-KD 为 `42.50%/58.40%/52.69%`，分别上升
`11.31/11.57/10.95 pp`；在教师正确样本上，standard-KD 错误率反而下降。
这直接支持“KD 同时传递教师的正确知识和错误目标”的解释。

因此此前观察到 standard-KD 相对 CE 的分类损失和不稳定下游效果，与“蒸馏源
本身在当前 60 类任务上较弱”高度相容；这不是 KD 梯度失效，也不是继续换权重
就能自动修复的问题。
这不推翻同一 split、同一教师下 A/B/C 学生臂的配对对比，也不证明教师质量是唯一
原因；但意味着这些结果不能代表“强教师下 KD 的一般效果”，继续扫描不确定性权重
或添加新 KD 变体的预期收益很低。

决策：保留现有正式结果作为“当前教师/训练协议下”的有效配对基线，不覆盖或重跑；
停止继续扫描 uncertainty 权重、teacher-error 修正和其他 KD 损失。下一阶段先审计或
重建教师训练协议，并把教师配方作为独立因素与 KD 损失分开。只有教师在 known
validation 上明显强于当前版本且提供 CE 学生没有的互补正确性，才值得继续新的
蒸馏算法处理。详细审计见
[`docs/team_a_representation/teacher_quality_gate_audit_20261126.md`](docs/team_a_representation/teacher_quality_gate_audit_20261126.md)。

### 2026-11-26：教师训练预算 pilot 暂停记录（seed=2182）

为验证“正式教师过弱是否主要由 5 个 epoch 的训练预算造成”，注册了一个只改变
教师训练轮数的 known-only pilot：同一 fresh semantic-hard 60/40 split、同一
ResNet-34 预训练初始化、CIFAR transform、batch size、学习率、`alpha_unc=0.1`
和 `freeze_bn_stats=false`，比较 5 epoch 控制臂与 15 epoch 处理臂。没有训练学生，
没有加载未知/测试样本，也没有改变正式结果。

5 epoch 控制臂完整保存于 `runs/teacher_quality_budget_s2182_e5/`；15 epoch 处理臂
于次日完成，保存于 `runs/teacher_quality_budget_s2182_e15/`。完成结果和已知标签评估
记录见 2026-11-27 条目；在该条目写入前，本 pilot 不应被当作完整比较。

本轮新增 runner 为
`scripts/run_teacher_quality_budget_pilot.py`，fresh split 为
`splits/semantic_hard/seed2182/cifar100_60_40_semantic_hard.json`。下次继续时，
下一步不得把任一预算臂直接替换正式教师。是否进入学生实验应按 2026-11-27 条目
所述先解决冻结 checkpoint 的显式加载与来源校验，并保留相同 split 上的 CE 和两种
教师预算 standard-KD 配对对照。

## 2026-11-22：分类表征新机制阶段启动（类内中心化 feature KD）

王笑颜负责的 formal CE-only / standard-KD / uncertainty-KD 三种子审计已经
完成：standard-KD 的表征改善较弱且受 seed 影响，uncertainty-KD 没有稳定的
额外检测或新类发现收益。因此本阶段不再扫描 uncertainty 权重、拒识分数、候选
规则或聚类参数，也不重复历史的普通 feature KD、relational KD、SupCon 和
prototype 试验。

为继续研究学生表征本身，新增一个默认关闭的类内中心化 feature KD：仅对已知
训练批次中同类样本数至少为 2 的样本，分别减去教师和学生的批内类中心，再对齐
中心化特征方向；教师路径 detached，单样本类别跳过。该损失通过
`alpha_centered_feat_kd` 加入总损失，默认系数为 `0`，候选 pilot 固定为 `0.1`。
它只使用已知训练标签，不读取未知标签、discovery-pool 身份或测试标签，也不改
拒识器、候选筛选和聚类算法。

实现阶段已完成：新增损失、训练接线、逐 epoch loss/重复类比例/梯度审计字段和
三项单测；针对性测试 `18 passed`，Python 编译和 `git diff --check` 通过。下一步
先做 fresh semantic-hard seed `2135` 的 dry-run 和一批真实训练 smoke，确认
centered KD 非零进入总损失、产生 encoder 梯度且学生更新，再决定是否启动完整
三臂 pilot。协议见
[`docs/team_a_representation/centered_feature_kd_protocol.md`](docs/team_a_representation/centered_feature_kd_protocol.md)。

## 最新研究结果：late rejection-CE decay 新 split 复核（2026-11-21，seed=2160）

为检验“后期降低拒识头已知类 CE 压力”是否能同时改善检测与新类发现，
在新的 semantic-hard seed=2160 上完成了预先固定 schedule 的配对实验。static-control
全程 CE 系数为 `1.0`；late-decay 前两轮为 `1.0`，第 3/4 轮实际系数为
`0.625/0.25`。两臂共享 split、teacher、student 结构和初始化、四轮预算、5,400
样本 mixed pool（known prior `0.2`）、checkpoint 规则、拒识器、known-validation-only
95% coverage 校准和 discovery 配置。配置逐项比较除 schedule、输出路径、学生 checkpoint
以及训练后自然产生的 validation 最优值外没有意外差异。

| seed=2160 | static-control | late-decay | treatment − control |
|---|---:|---:|---:|
| AUROC | 0.798998 | 0.811941 | +0.012943 |
| AUPR | 0.699335 | 0.726373 | +0.027038 |
| FPR95 | 0.608167 | 0.634333 | +2.62 pp |
| OSCR | 0.594214 | 0.594852 | +0.06 pp |
| test known acceptance | 92.400% | 92.717% | +0.32 pp |
| accepted-known accuracy | 72.276% | 71.796% | −0.48 pp |
| unknown rejection | 33.350% | 38.050% | +4.70 pp |
| candidate purity | 74.525% | 77.693% | +3.17 pp |
| ACC / NMI / ARI | 0.344693 / 0.529303 / 0.259345 | 0.407351 / 0.561216 / 0.300579 | +6.27 / +3.19 / +4.12 pp |
| Auto-K error | 9 | 6 | −3 |

该 split 上 late-decay 同时改善了排序、固定工作点未知拒识、候选纯度和聚类指标；
候选未知召回保持 `100%`，真实未知候选数由 `1,334` 增至 `1,522`，误拒已知数由
`456` 降至 `437`。但 FPR95 恶化 `2.62` 个百分点，accepted-known accuracy 下降
`0.48` 个百分点，且目前仍只有一个新的独立 split，不能把它写成稳定收益或直接替换默认。

机制审计确认 schedule 真正进入优化：late-decay 四轮拒识 CE 梯度范数为
`13.131/13.524/7.962/2.842`，不确定性项梯度为 `0.101/0.154/0.187/0.194`，
KD 梯度仍为 `12.535/10.249/9.036/8.492`，全部有限且非零。两臂 calibration known
acceptance 均为 `94.939%`，阈值只来自 known validation，
`test_labels_used_for_training_or_calibration=false`。

结论：本次结果增强了 late-decay 作为候选训练目标的证据，但仍是“排序/工作点/聚类
改善并伴随 FPR95 与 known utility 代价”的 tradeoff，不改默认、不继续根据测试结果扫
schedule。若继续，应预注册 validation-only 的联合标准，在新的多 split 上同时检查排序、
FPR95/尾部、95% coverage 工作点和 known utility。完整报告见
[`analysis/rejection_ce_decay_s2160_20261121.md`](analysis/rejection_ce_decay_s2160_20261121.md)，
机器结果见 [`analysis/rejection_ce_decay_s2160_20261121.json`](analysis/rejection_ce_decay_s2160_20261121.json)。

## 补充审计：late CE decay 与边界不确定性修正的冻结组合（2026-11-21，seed=2160）

针对 late-decay 在 seed=2160 上 FPR95 恶化的问题，对已完成的 static-control 和
late-decay checkpoint 做了 evaluation-only 组合审计。两臂均只增加此前固定的边界不确定性
修正 `band_multiplier=1.0, alpha=0.5`，不重训、不改 checkpoint、不扫参数；阈值仍由
known validation 的 95% coverage 校准，校准子集与 checkpoint-selection 子集不重叠，
测试标签只用于最终指标。

边界修正相对各自 raw discovery 的变化如下：

| 指标 | static-control | late-decay |
|---|---:|---:|
| AUROC | +0.009318 | +0.009384 |
| AUPR | +0.022049 | +0.020483 |
| FPR95 | 0.000000 | 0.000000 |
| OSCR | +0.42 pp | +0.57 pp |
| unknown rejection | +3.98 pp | +1.23 pp |
| candidate purity | +2.16 pp | +3.75 pp |
| ACC / NMI / ARI | +3.33 / +1.13 / +1.78 pp | +2.45 / +0.99 / +1.65 pp |
| Auto-K error | 9 -> 12 | 6 -> 7 |

late-decay 的 FPR95 仍为 `0.634333`，边界修正没有改善尾部错误；同时 test known
acceptance 从 `92.717%` 升至 `94.033%`，accepted-known accuracy 从 `71.796%` 降至
`71.411%`。因此该组合只能说明边界修正与 late-decay 在排序、OSCR、候选纯度和聚类上
有部分互补，不能说明已经解决 FPR95 或 known utility 问题。

结论：保留为冻结诊断，不改默认，不在该测试 split 上扫描 alpha/band。下一步若继续，
应转向直接改善尾部排序的训练目标或 validation-only calibration，并在 fresh split 上
把 FPR95、95% coverage 工作点和 known utility 列为共同成功标准。完整报告见
[`analysis/rejection_ce_decay_boundary_combo_s2160_20261121.md`](analysis/rejection_ce_decay_boundary_combo_s2160_20261121.md)，
协议见 [`docs/team_a_representation/ce_decay_boundary_combo_protocol.md`](docs/team_a_representation/ce_decay_boundary_combo_protocol.md)。

## 最新研究结果：后期 CE 衰减模型的聚类表征审计（2026-11-10）

为定位 `late-decay` 在 seed=2125 上出现的聚类下降，使用已经完成的四组
`static-control` / `late-decay` 学生模型，固定拒识分数、阈值、候选池和自动 K，
只比较聚类输入 `feature_pca` 与 `projection_pca`。本轮没有重新训练，也没有生成新的
类别划分。

在 4 个划分、2 种训练配置共 8 个冻结对照中，`feature_pca` 的 unknown-only NMI、
ARI 和 ACC 均提高，平均分别为 `+0.0836`、`+0.1306` 和 `+12.619 pp`；检测指标
保持不变。这支持继续使用 `feature_pca` 作为聚类输入。自动 K 误差则在 5/8 对照中
变大、2/8 中变小、1/8 中不变，因此不能把聚类表征收益解释为自动 K 已经得到解决。

对 seed=2125 的候选覆盖审计显示，late-decay 相比 static-control 将未知候选数量从
`1,082` 增至 `1,364`，候选池纯度从 `79.267%` 增至 `80.330%`，但在真实 K 下候选
未知 NMI/ARI 从 `0.5904/0.3126` 降至 `0.5686/0.2841`。这说明该组下降不是自动 K
造成的，也不能只归因于候选池污染；后期衰减增加的未知候选中，仍有一部分没有保持
足够稳定的类内结构。

因此当前不继续扫描聚类输入、自动 K 或候选比例，也不修改默认训练配置。下一项训练
实验必须提出能够直接改善未知候选内部类别结构的新监督或新表征目标，并先完成训练/验证
侧机制审计。完整结果见
[`analysis/rejection_ce_decay_cluster_feature_audit_4split_20261110.md`](analysis/rejection_ce_decay_cluster_feature_audit_4split_20261110.md)，
机器结果见
[`analysis/rejection_ce_decay_cluster_feature_audit_4split.json`](analysis/rejection_ce_decay_cluster_feature_audit_4split.json)，
复现实验脚本见
[`scripts/run_rejection_ce_decay_cluster_feature_audit.py`](scripts/run_rejection_ce_decay_cluster_feature_audit.py)。

### 最新只读诊断：late-decay 的未知候选覆盖并未集中到少数类别（2026-11-10）

为进一步判断 seed=2125 的聚类下降是否由候选类别失衡造成，新增了对四组冻结配对结果的未知细类覆盖审计。该审计只在实验完成后使用原始测试标签描述错误分布，不把这些标签用于训练、模型选择、阈值校准、候选筛选或方法选择。

结果不支持“候选新增量集中到少数未知类别”的解释。以聚类下降的 seed=2125 为例，late-decay 相对 static-control 将未知拒识率从 `27.05%` 提高到 `34.10%`，40 个未知类别中有 35 个类别的拒识率提高；候选计数 Gini 系数由 `0.285` 降至 `0.250`，说明候选分布整体更均衡。其余三个划分也没有出现未知类别完全没有候选的情况。完整结果见 [`analysis/rejection_ce_decay_classwise_audit_4split_20261110.md`](analysis/rejection_ce_decay_classwise_audit_4split_20261110.md)，机器结果见 [`analysis/rejection_ce_decay_classwise_audit_4split.json`](analysis/rejection_ce_decay_classwise_audit_4split.json)，审计脚本见 [`scripts/audit_rejection_ce_decay_classwise.py`](scripts/audit_rejection_ce_decay_classwise.py)。

因此，当前不启动类别配额、候选均衡或新的阈值扫描。下一项训练实验若继续，应针对未知候选内部表征的增强视图稳定性或局部邻域结构提出单一、可验证的目标，并先完成损失参与和梯度路径审计。

### 最新只读诊断：未知候选的双视图稳定性（2026-11-10）

针对上述“候选内部几何结构不稳定”的假设，对 seed `2121、2124、2125、2127` 的
`static-control` 和 `late-decay` 共 8 个冻结模型进行了双视图审计。每个测试图像独立
采样两次 CIFAR 训练增强，拒识器仍只使用已知训练支持和混合未标注发现池拟合，阈值仍
只由已知校准数据按 95% 已知覆盖率确定；测试标签只用于最终的已知/未知分组统计。

四个划分的未知样本中，`static-control` 的拒识特征双视图余弦相似度平均为 `0.9667`，
候选状态翻转率为 `10.31%`；`late-decay` 分别为 `0.9796` 和 `10.56%`。在两次视图
至少有一次进入候选池的未知候选邻域中，拒识特征相似度进一步降至 `0.9550`（static）
和 `0.9753`（late），候选状态翻转率升至 `45.89%` 和 `42.51%`；对应的非候选未知
样本翻转率为 `0`。seed=2125 也呈现相同模式，候选邻域翻转率为 `43.25%` 和
`41.93%`。

该结果支持把下一步问题限定为候选边界样本的增强稳定性，而不是继续扫描自动 K、候选
比例或类别配额。当前不修改默认配置；若进入训练，只做一个双视图拒识表征/风险一致性
约束的单因素对照，并同时检查拒识、候选池和未知聚类指标。完整报告见
[`analysis/rejection_view_stability_4split_20261110.md`](analysis/rejection_view_stability_4split_20261110.md)，
机器结果见 [`analysis/rejection_view_stability_4split.json`](analysis/rejection_view_stability_4split.json)，
审计脚本见 [`scripts/audit_rejection_view_stability.py`](scripts/audit_rejection_view_stability.py)。

## 最新研究结果：候选池不确定性净化审计（2026-11-10）

在固定 seed=2125 的 static-control 和 late-decay 学生模型后，完成了只改变候选池后处理规则的 evaluation-only 对照：不净化候选池，或按预测类别的不确定性保留约 80% 候选。分类模型、拒识分数、已知验证集 95% 覆盖率阈值、PCA/KMeans 和自动 K 均保持不变，测试标签只用于最终审计。

两种训练设置下，候选池纯度均提高约 3.2 个百分点：static-control 为 `79.267% → 82.509%`，late-decay 为 `80.330% → 83.517%`；对应候选池中的未知召回率均由 `100%` 降至约 `83.2%`。聚类指标在该划分上小幅改善：static-control 的 ACC/NMI/ARI 为 `0.361905/0.549433/0.271039 → 0.370879/0.563778/0.276474`，late-decay 为 `0.351590/0.529921/0.243926 → 0.381898/0.547309/0.267858`。但自动 K 误差分别由 `9 → 13` 和 `9 → 14`，说明纯度改善伴随候选覆盖损失，当前只能作为聚类侧消融，不能替换默认配置。完整记录见 [`analysis/rejection_ce_decay_candidate_purification_s2125.md`](analysis/rejection_ce_decay_candidate_purification_s2125.md)，机器结果见 [`analysis/rejection_ce_decay_candidate_purification_s2125.json`](analysis/rejection_ce_decay_candidate_purification_s2125.json)。

随后在 seed=2124 进行了 90%/95% 敏感性复现，并在 seed=2121 固定 95% 继续复核；结果见下文。在纯度、未知召回、聚类和自动 K 尚未同时稳定前，不改变默认主线。

### seed=2121 的不确定性一致性候选净化复核

在 seed=2121 上进一步固定候选保留比例 `95%`，比较不净化与
`uncertainty_consensus` 候选净化。该步骤只发生在拒识阈值之后，因此两种训练条件的
AUROC、AUPR、FPR95、OSCR、已知接受率和未知拒识率均完全不变。static-control 的
候选纯度由 `77.344%` 变为 `78.043%`（`+0.699 pp`），但未知召回由 `100.000%`
降至 `95.859%`，unknown-only NMI/ARI 由 `0.597955/0.351232` 降至
`0.586607/0.329078`；late-decay 的候选纯度由 `79.530%` 变为 `79.330%`
（`-0.199 pp`），未知召回由 `100.000%` 降至 `94.783%`，unknown-only NMI/ARI
由 `0.609208/0.373830` 降至 `0.602720/0.357468`。static-control 的自动 K 误差
由 `16` 降至 `14`，late-decay 则由 `8` 增至 `10`，说明类别数估计的局部变化没有
转化为聚类质量改善。

因此，`uncertainty_consensus` 没有形成稳定的候选池或聚类收益，记录为负结果，保留
为显式诊断选项，不修改默认配置，也不继续扫描当前划分上的保留比例或权重。下一步
转向训练阶段的拒识表征改进。完整原始值、差值和分层结论见
[`analysis/rejection_uncertainty_consensus_candidate_purification_r95_s2121.md`](analysis/rejection_uncertainty_consensus_candidate_purification_r95_s2121.md)，
机器结果见
[`analysis/rejection_uncertainty_consensus_candidate_purification_r95_s2121.json`](analysis/rejection_uncertainty_consensus_candidate_purification_r95_s2121.json)，
可复现实验脚本见
[`scripts/run_rejection_uncertainty_consensus_candidate_purification_r95_s2121.py`](scripts/run_rejection_uncertainty_consensus_candidate_purification_r95_s2121.py)。

### seed=2124 的 90%/95% 保留比例复现

在独立 semantic-hard seed=2124 上复现了同一 evaluation-only 规则。静态控制的无净化基线为：候选池 `1,426` 个、纯度 `75.806%`、未知召回 `100.000%`、ACC/NMI/ARI 为 `0.346424/0.537716/0.248692`，自动 K 误差为 `11`；late-decay 基线为：候选池 `1,525` 个、纯度 `79.607%`、未知召回 `100.000%`、ACC/NMI/ARI 为 `0.377705/0.550364/0.257578`，自动 K 误差为 `7`。

保留 90% 后，static-control 的纯度/未知召回/ACC/NMI/ARI/自动 K 误差变为
`77.103%/91.582%/0.386293/0.562355/0.277438/7`，相对基线分别为
`+1.294 pp/-8.418 pp/+0.039869/+0.024639/+0.028747/-4`；late-decay 变为
`80.772%/91.351%/0.378733/0.577094/0.276545/4`，变化为
`+1.165 pp/-8.649 pp/+0.001028/+0.026730/+0.018968/-3`。

保留 95% 后，static-control 变为
`76.605%/96.022%/0.360148/0.560558/0.271574/4`，变化为
`+0.800 pp/-3.978 pp/+0.013724/+0.022842/+0.022883/-7`；late-decay 变为
`80.124%/95.634%/0.399586/0.566540/0.283765/7`，变化为
`+0.518 pp/-4.366 pp/+0.021881/+0.016176/+0.026187/0`。

该复现说明：在新的类别划分中，候选池净化仍能提高纯度和聚类指标，但代价是未知候选覆盖率下降；95% 相比 90% 保留更多未知样本，且 static-control 的自动 K 误差明显下降，late-decay 的 K 误差保持不变。由于不同训练臂和指标的收益仍不完全一致，95% 暂保留为显式候选配置，不修改默认主线。拒识层指标没有因后处理改变。完整记录见 [`analysis/rejection_ce_decay_candidate_purification_sensitivity_s2124.md`](analysis/rejection_ce_decay_candidate_purification_sensitivity_s2124.md)，机器结果见 [`analysis/rejection_ce_decay_candidate_purification_sensitivity_s2124.json`](analysis/rejection_ce_decay_candidate_purification_sensitivity_s2124.json)，可复现实验脚本见 [`scripts/run_rejection_ce_decay_candidate_purification_sensitivity_s2124.py`](scripts/run_rejection_ce_decay_candidate_purification_sensitivity_s2124.py)。

seed=2124 与 seed=2125 的结果共同支持继续研究 95% 保留比例，但尚不足以把它写入默认配置；下一步需要在预先固定的另一组独立划分上复现，并采用同时考察候选召回、候选纯度、聚类质量和自动 K 误差的联合判据。

### seed=2121 的第三组固定比例复现

在第三组独立划分 seed=2121 上固定 95% 保留比例后，结果转为负向：static-control 的候选池纯度由 `77.344%` 变为 `77.878%`（`+0.535 pp`），但未知召回由 `100.000%` 降至 `95.657%`，ACC/NMI/ARI 由 `0.352344/0.560632/0.262042` 变为 `0.348684/0.548459/0.250896`；late-decay 的纯度由 `79.530%` 变为 `79.767%`（`+0.237 pp`），未知召回由 `100.000%` 降至 `95.304%`，ACC/NMI/ARI 由 `0.386584/0.573187/0.293436` 变为 `0.381368/0.562778/0.276661`。两种训练设置的自动 K 误差均未改变。

因此，95% 净化在 seed=2121 上没有转化为聚类收益，说明前两组划分中观察到的改善具有划分依赖性。三组结果共同支持保留该规则作为显式诊断选项，但不修改默认配置，也不继续根据测试集聚类指标选择新的保留比例。下一步应转向候选排序信号或特征表示本身的改进，而不是继续调节候选数量。完整记录见 [`analysis/rejection_ce_decay_candidate_purification_r95_s2121.md`](analysis/rejection_ce_decay_candidate_purification_r95_s2121.md)，机器结果见 [`analysis/rejection_ce_decay_candidate_purification_r95_s2121.json`](analysis/rejection_ce_decay_candidate_purification_r95_s2121.json)，可复现实验脚本见 [`scripts/run_rejection_ce_decay_candidate_purification_r95_s2121.py`](scripts/run_rejection_ce_decay_candidate_purification_r95_s2121.py)。

### seed=2121 的已知邻域支持排序尝试

作为替代方案，使用已知训练特征库的 kNN 类别支持度对拒识候选重新排序，并与同样启用 kNN 特征库但不净化的条件配对。固定 `k=10` 和 95% 保留比例后，static-control 的候选纯度由 `79.116%` 降至 `78.911%`，未知召回由 `100.000%` 降至 `94.768%`，ACC/NMI/ARI 由 `0.370649/0.582808/0.262101` 变为 `0.343564/0.562788/0.243922`，自动 K 误差由 `1` 增至 `10`；late-decay 的纯度仅由 `78.589%` 增至 `78.622%`，未知召回降至 `95.085%`，ACC/NMI 下降，ARI 仅增加 `0.001845`，自动 K 误差由 `12` 降至 `11`。因此该已知邻域排序信号也未形成稳定的候选池或聚类收益，记录为负结果，不加入默认流程。完整记录见 [`analysis/rejection_knn_candidate_purification_r95_s2121.md`](analysis/rejection_knn_candidate_purification_r95_s2121.md)，机器结果见 [`analysis/rejection_knn_candidate_purification_r95_s2121.json`](analysis/rejection_knn_candidate_purification_r95_s2121.json)。

## 最新研究结果：拒识分支已知类损失后期衰减复现（2026-11-10）

为检验拒识分支在训练后期持续接受较强已知类监督是否限制未知边界学习，完成了
semantic-hard 划分 seed=2121、2124、2125 和 2127 的四组同协议配对实验。control
保持拒识分支已知类交叉熵权重不变；treatment 只在最后两个 epoch 将该权重从 1.0
逐步衰减到 0.25。教师、学生配置、mixed-pool NNPU、shared-backbone 拒识编码器、
已知验证集 95% 覆盖率标定、候选筛选、自动 K 和聚类规则均保持一致。

四组的原始结果和差值如下，均按“control → late-decay（差值）”记录：

| 指标 | control 平均 | late-decay 平均 | 平均差值 |
|---|---:|---:|---:|
| AUROC | 0.798642 | 0.820291 | +0.021649 |
| AUPR | 0.701079 | 0.731503 | +0.030425 |
| FPR95 | 60.279% | 57.700% | -2.579 个百分点 |
| OSCR | 0.582547 | 0.597719 | +0.015172 |
| 已知类别接受率 | 95.075% | 95.167% | +0.092 个百分点 |
| 接受样本已知类准确率 | 70.018% | 70.418% | +0.400 个百分点 |
| 全部已知样本准确率 | 68.596% | 68.954% | +0.358 个百分点 |
| 未知类别拒识率 | 26.275% | 30.350% | +4.075 个百分点 |
| 候选池数量 | 1346.5 | 1504.0 | +157.5 |
| 候选池纯度 | 78.085% | 80.802% | +2.717 个百分点 |
| 候选未知召回率 | 100.000% | 100.000% | 0 |
| 整体聚类 ACC | 36.536% | 38.643% | +2.107 个百分点 |
| 整体聚类 NMI | 0.553677 | 0.562339 | +0.008662 |
| 整体聚类 ARI | 0.268317 | 0.280587 | +0.012270 |
| 仅真实未知 NMI | 0.590160 | 0.595085 | +0.004924 |
| 仅真实未知 ARI | 0.355410 | 0.352370 | -0.003040 |
| 自动 K 绝对误差 | 13.00 | 8.25 | -4.75 |

逐组看，AUROC、AUPR、OSCR、FPR95 和未知类别拒识率均在 4/4 组中改善，候选池纯度
也在 4/4 组中提高；已知类别接受率和分类准确率总体保持稳定。说明该方法对未知检测
和候选池质量具有较稳定的作用。

聚类端的证据不同：整体聚类指标在 3/4 组中改善，但 seed=2125 的整体 NMI/ARI 和
仅真实未知 NMI/ARI 同时下降；仅真实未知 ARI 只有 2/4 组提高。由此可见，候选池变
得更纯并不自动保证未知类别内部已经形成更适合 PCA/KMeans 的结构。完整误差传递分析见
[`analysis/rejection_ce_decay_error_propagation_20261110.md`](analysis/rejection_ce_decay_error_propagation_20261110.md)，
seed=2127 的完整配对记录见
[`analysis/rejection_ce_decay_s2127_20261110.md`](analysis/rejection_ce_decay_s2127_20261110.md)，
四组机器结果分别保存在 `analysis/rejection_ce_decay_full_s*.json`。

当前决策是将 `late-decay` 作为有依据的显式实验配置保留，但不替换默认训练配置，
也不继续扫描更多衰减比例。下一步先进行只读误差定位；只有形成新的单一、可检验假设
后，才启动下一项训练实验。

## 近期修改总览（2026-10-26）

近期工作围绕“基于不确定性知识蒸馏的新类发现”这一核心问题，重点完成了实验协议、标签隔离、拒识表征和负结果审计的系统整理。当前阶段的核心结论是：semantic-near novel 与 known 在共享分类表征、独立 rejection 表征以及最终拒识分数上仍存在明显重叠；训练期 uncertainty-KD 尚未形成稳定的新类发现增益，因此不作为默认方法启用。

近期代码和实验层面的主要修改如下：

1. 将 standard logits-KD 固定为默认对照，训练期 uncertainty-KD 改为显式 opt-in；补充了 uncertainty 信号、权重、梯度和 loss participation 的审计。
2. 完善 shared-backbone independent rejection encoder、feature-rejector score、mixed-pool NNPU 和 known-validation-only 95% coverage calibration 的协议记录，明确禁止使用 mixed/test 真值参与训练、checkpoint、阈值、候选规则或方法选择。
3. 增加并修正多组 fresh semantic-hard 配对 runner、候选池审计、拒识表征审计、Auto-K/聚类诊断和中期材料生成工具；实验结果同时保存协议、配置、训练历史和机器可读 JSON。
4. 对近期方法进行了联合指标复核：feature_pca 主要改善聚类表征，不能单独视为拒识提升；prototype-boundary、MC-epistemic logits-KD 和外部 uniform-logit OE 均未通过完整新类发现联合门槛。
5. 最新的 CIFAR-10 外部 OE 配对实验（seed=2120）中，AUROC 从 `0.812349` 升至 `0.816958`，但固定 known coverage 下 unknown rejection 从 `33.825%` 降至 `32.350%`（`-1.475 pp`），因此不修改默认配置、不继续扫描该权重，并将其保留为正式负结果。

6. 对 seed=2120 两个已冻结 OE checkpoint 做了 evaluation-only 的聚类输入复核。将
   `cluster_feature` 从 `projection_pca` 换为 `feature_pca` 不改变候选池、拒识分数、
   known-validation-only 阈值或任何检测指标，但 control 的 overall novel NMI/ARI
   从 `0.500282/0.193262` 提升到 `0.540059/0.278414`，treatment 从
   `0.489998/0.206493` 提升到 `0.540717/0.256511`；treatment Auto-K 误差由 `5`
   降至 `2`。结合此前多个独立 fresh split 的一致聚类收益，现将 `feature_pca`
   设为默认聚类输入，保留 `projection_pca` 作为控制消融。该修改只针对聚类质量，
   不代表 semantic-near unknown 拒识问题已经解决。

7. 在同一 seed=2120 冻结模型上复核了已有的 validation-calibrated uncertainty
   fusion。该固定 `0.5/0.5` 规则在 margin+uniform treatment 上将 unknown rejection
   从 `32.350%` 提升到 `37.675%`，AUROC `+0.011835`、FPR95 `-2.850 pp`；但在
   margin-only control 上 unknown rejection 下降 `0.850 pp`，且两臂 Auto-K 都从
   `37/38` 降至 `28`，绝对误差增加 `9/10` 类。因此这是“条件性改善拒识、明显损害
   自动类别数估计”的结果，继续保持显式 opt-in，不修改默认配置。对 treatment
   进一步比较 silhouette、composite、stability 和 GMM-BIC 四种已有无标签 K 准则，
   最佳 Auto-K 误差仍为 `12`，没有找到可晋升的 K 机制。详见
   [`analysis/rejection_oe_uncertainty_fusion_s2120_20261026.md`](analysis/rejection_oe_uncertainty_fusion_s2120_20261026.md)
   和 [`analysis/rejection_oe_fusion_k_audit_s2120_20261026.md`](analysis/rejection_oe_fusion_k_audit_s2120_20261026.md)。

8. 对冻结的 seed=2120 和 seed=2118 student 做了 rejection 特征表征复核。直接把
   uncertainty 拼接到 shared embedding 没有收益；独立 rejection 表征相对
   `support_augmented` 可复现地改善 AUROC/AUPR/FPR95 和候选纯度，但两个 split 的
   unknown rejection 都下降，且 unknown-only 聚类指标没有稳定改善。将 uncertainty
   接入独立 rejection 表征只在部分聚类指标或 Auto-K 指标上改善，跨 split 方向不一致。
   因此不修改默认配置，仅保留为显式 opt-in 消融。固定候选数量的
   `feature_rejector_rank` 控制在 seed=2120 上与 detector 模式产生完全相同的结果，
   未发现可利用的后处理收益。详见
   [`analysis/rejection_feature_mode_extended_20261026.md`](analysis/rejection_feature_mode_extended_20261026.md)。

当前默认主线保持为：standard logits-KD、shared-backbone independent rejection encoder、mixed-pool NNPU、known-validation-only checkpoint/95% coverage calibration；`feature_pca` 为默认聚类组件，`projection_pca` 为控制消融，uncertainty fusion 和 uncertainty-KD 均为显式 opt-in。后续优先研究 semantic-near hard-unknown 覆盖和 support-aware rejection 表征，并继续同时报告排序、固定 coverage 拒识、known utility、分数重叠、Auto-K 与 NMI/ARI。

### 划分文件目录

所有数据划分文件统一收纳在 [`splits/`](splits/) 下，实验脚本和文档均应使用这些新路径：

```text
splits/
├── default.json                         # 默认划分
├── cifar100_60_40.json                  # 主 CIFAR-100 60/40 划分
├── toy_10_90.json                       # toy 数据集划分
├── protocols/                           # 固定协议划分
│   ├── cifar100_60_40_random.json
│   ├── cifar100_60_40_semantic_hard.json
│   └── cifar100_60_40_semantic_isolated.json
├── semantic_hard/                       # 按 seed 固定的 semantic-hard 划分
│   └── seedXXXX/*.json
└── legacy/                              # 仅保存历史异常文件，不作为默认输入
```

例如，主实验使用 `splits/cifar100_60_40.json`；seed=2123 的 semantic-hard
协议使用 `splits/semantic_hard/seed2123/cifar100_60_40_semantic_hard.json`。
新生成的协议划分默认输出到 `splits/protocols/`，按 seed 生成的文件应放入对应的
`splits/semantic_hard/seedXXXX/`，避免在项目根目录产生新的 `splits_*` 文件夹。

方法筛选遵循已有研究中的可解释机制：Outlier Exposure 参考 Hendrycks、Mazeika
和 Dietterich（2019）的外部异常暴露思想；mixed-pool 风险使用 Kiryo 等（2017）
的 non-negative PU risk 思路；能量/置信度拒识分别对应 Liu 等（2020）和
Hendrycks 与 Gimpel（2017）的经典 OOD 基线；新类聚类单独评估，避免把 OOD
排序指标直接等同于新类发现。上述文献只用于限定候选方法族，具体权重、阈值和
checkpoint 仍按本项目预注册协议确定，不能根据测试标签反向调整。

### 2026-10-26：seed=2120 外部 OE 后候选池机制审计

在最新 CIFAR-10 外部 rejection uniform-logit OE 配对的两个冻结模型上，
对固定 25% 候选预算运行了确定性候选池审计，并同时复核 rejection-support、
MC epistemic+head uncertainty、validation classwise q95 等规则。该步骤是事后
机制诊断，不重新训练；mixed/test 真值只用于计算 contamination、unknown recall
和逐类召回，不参与候选选择、阈值、checkpoint 或方法选择。

OE treatment 相对 margin-only control 的默认 entropy+uncertainty 候选池，
unknown recall 为 `29.12%` 对 `29.21%`，known contamination 为 `6.81%` 对
`6.52%`；rejection-support distance 的 unknown recall 为 `28.03%` 对 `28.47%`，
contamination 为 `10.30%` 对 `8.89%`。MC epistemic+head uncertainty 在这一个
配对上仅带来 `+0.07 pp` unknown recall 和 `−0.22 pp` contamination，且最差类
召回下降 `3.55 pp`，不足以证明选择机制有效。validation classwise q95 的中位
逐类召回虽然提高 `5.01 pp`，但其选择量不是固定 25%，且此前跨 split 证据不稳定。

因此本轮不修改默认候选规则、不组合 OE 与 MC weighting，也不在 seed=2120 上
继续扫描；下一步仍优先处理 semantic-near 表征重叠和无标签 hard-unknown 覆盖。
完整审计见 [`analysis/candidate_pool_audit_s2120_20261026.md`](analysis/candidate_pool_audit_s2120_20261026.md)，
机器结果见 [`analysis/candidate_pool_audit_s2120_margin_only.json`](analysis/candidate_pool_audit_s2120_margin_only.json)
和 [`analysis/candidate_pool_audit_s2120_margin_plus_uniform.json`](analysis/candidate_pool_audit_s2120_margin_plus_uniform.json)。


## 最新研究决策：prototype-boundary weighted rejector 新 split 复核（2026-10-25，seed=2119）

为检验此前 prototype-boundary 排序信号能否真正改善未知类覆盖，在新的
semantic-hard CIFAR-100 60/40 split=`2119` 上完成了预注册配对复核。两臂只训练一份
split-matched teacher 和一份 shared-backbone student，并共用同一个冻结 student
checkpoint；control 为 `all_pool`，treatment 为固定的
`weighted_boundary + prototype_boundary`，候选比例 `0.25`、权重 `2.0`。两臂均使用
feature rejector、mixed unlabeled NNPU 和 known-validation-only 95% coverage 校准；
clustering 关闭，因此这不是端到端聚类实验。配置审计确认除候选池规则和输出目录外
没有差异，test/mixed 标签没有进入训练、checkpoint、校准、候选选择或方法选择。

| 指标 | all-pool control | prototype-boundary treatment | treatment − control |
|---|---:|---:|---:|
| AUROC | 0.778810 | 0.789709 | +0.010899 |
| AUPR | 0.671914 | 0.681410 | +0.009497 |
| FPR95 | 64.717% | 58.750% | −5.967 pp |
| OSCR | 0.583718 | 0.594945 | +0.011227 |
| known acceptance | 94.383% | 94.350% | −0.033 pp |
| unknown rejection | 25.325% | 25.050% | **−0.275 pp** |
| accepted-known accuracy | 71.499% | 71.754% | +0.255 pp |

虽然排序指标全部改善，但预注册的核心门槛是 unknown rejection 至少提升 `2 pp`，
本次实际下降 `0.275 pp`；正确拒绝的 unknown 从 `1,013` 降到 `1,002`，false
accept 从 `2,987` 增加到 `2,998`。分数的平均 unknown-minus-known 间隔从
`4.073937` 增至 `5.152587`，但 unknown below known-q95 overlap 从 `76.225%`
恶化到 `76.900%`，说明排序改善没有转化为 calibrated unknown coverage。

结合此前固定配方的复核，工作点 unknown rejection 变化为：2026 `+2.600 pp`、
2027 `+0.625 pp`、2028 `−0.425 pp`、2119 `−0.275 pp`。因此该方向没有稳定
通过联合判据，不能改默认，也停止继续扫描 prototype-boundary 的 ratio/weight。
下一步回到训练期、可由 known train/validation 合法驱动的 class-conditional
support/outlier 表征目标；继续同时报告排序、固定 coverage 拒识、known utility
和 overlap，不把 detector-only 结果写成完整新类发现成功。

完整报告见 [`analysis/prototype_boundary_fresh_replication_s2119_20261025.md`](analysis/prototype_boundary_fresh_replication_s2119_20261025.md)，
机器结果见 [`analysis/prototype_boundary_fresh_replication_s2119.json`](analysis/prototype_boundary_fresh_replication_s2119.json)，
预注册协议见 [`analysis/prototype_boundary_fresh_replication_protocol_s2119_20261025.md`](analysis/prototype_boundary_fresh_replication_protocol_s2119_20261025.md)。

## 最新研究决策：MC-epistemic logits-KD（2026-10-25）

seed `2114–2116` 的预注册 fresh-split 配对复核已经完成。两臂共享 split-matched
teacher、4-pass MC-mean logits、4 个 student epoch、mixed discovery pool 和其余
训练条件，唯一训练因素是普通 KL 与 detached、batch-mean-normalized
`exp(-MC_epistemic)` 加权 KL；feature KD/rejection KD 关闭，checkpoint/阈值只用
known validation，mixed/test 标签未用于训练或选择。

| 指标（uncertainty − standard） | 2114 | 2115 | 2116 | 三 seed 平均 |
|---|---:|---:|---:|---:|
| AUROC | +0.000639 | +0.001159 | +0.002836 | +0.001545 |
| AUPR | +0.003511 | +0.000037 | +0.002905 | +0.002151 |
| FPR95 | +1.717 pp | −3.950 pp | −1.583 pp | −1.272 pp |
| OSCR | +0.003247 | +0.006023 | −0.005829 | +0.001147 |
| known acceptance | +0.083 pp | −0.700 pp | −2.000 pp | −0.872 pp |
| unknown rejection | +0.650 pp | +2.925 pp | +6.400 pp | +3.325 pp |
| accepted-known accuracy | +0.291 pp | +0.716 pp | −0.477 pp | +0.177 pp |
| overall NMI | +0.003532 | −0.018462 | −0.010940 | −0.008623 |
| overall ARI | +0.009277 | −0.017720 | +0.018976 | +0.003511 |
| Auto-K 绝对误差 | +1 | +2 | −2 | +0.333 |

权重路径真实生效，但样本重分配很弱：三个 seed 的平均 weight std 为
`0.010158/0.005457/0.027569`，ESS 为 `0.999852/0.999967/0.999088`。该方法未通过
预注册的整体门槛：2114 未达到 `+2 pp` unknown rejection，2116 的 known
acceptance 损失超过 `1 pp`，overall NMI 平均下降且 2115/2116 均下降，Auto-K
误差也未稳定改善。因此这只是部分 split 上的拒识 trade-off，不是整体新类发现
改进；不改默认，不继续扫描 MC 次数、系数或 weighting function。

完整条件、绝对结果、标签隔离审计和决策见
[`analysis/uncertainty_kd_mc_epistemic_s2114_s2116_20261025.md`](analysis/uncertainty_kd_mc_epistemic_s2114_s2116_20261025.md)。
下一阶段回到 semantic-near novel/known 表征重叠和 Auto-K 低估；已有 `feature_pca`
与 8 epoch 结果均显示拒识、K 估计和聚类质量之间存在权衡，后续只做预先固定的
单因素 fresh-split 实验，并同时报告拒识、known utility、Auto-K、NMI/ARI。

### 2026-10-25：feature_pca 第三个独立复核（seed=2117）

在预注册的 semantic-hard CIFAR-100 60/40 split=2117 上，使用同一个
split-matched teacher、同一个 4 epoch student checkpoint、同一个候选池和
known-validation-only 95% coverage 阈值，仅比较 `projection_pca` 与
`feature_pca`。配置审计确认除 `cluster_feature` 和输出目录外没有差异；两臂
候选池均为 1,103 个样本，候选纯度均为 77.335%。test/mixed 标签没有参与训练、
checkpoint、校准、候选选择或方法选择，只用于最终回顾性指标。

| 指标 | `projection_pca` | `feature_pca` | 变化 |
|---|---:|---:|---:|
| AUROC / AUPR | 0.799849 / 0.692041 | 0.799849 / 0.692041 | 0 / 0 |
| FPR95 / OSCR | 58.933% / 0.575753 | 58.933% / 0.575753 | 0 pp / 0 |
| known acceptance / unknown rejection | 95.833% / 21.325% | 95.833% / 21.325% | 0 pp / 0 pp |
| accepted-known accuracy | 68.904% | 68.904% | 0 pp |
| Auto-K（真 K=40，绝对误差） | 36（4） | 40（0） | 误差 -4 |
| 全体 novel NMI / ARI | 0.434485 / 0.195720 | 0.490112 / 0.258722 | +0.055627 / +0.063003 |
| 候选 novel NMI / ARI | 0.510516 / 0.188264 | 0.583006 / 0.310336 | +0.072489 / +0.122073 |
| 候选 novel ACC | 33.411% | 44.080% | +10.668 pp |

该 split 满足预注册联合门槛：NMI、ARI 全部提升，Auto-K 误差不增加且由 4
降至 0，候选纯度不变；拒识和已知类效用完全不变。因此 2117 进一步支持
`feature_pca` 是聚类质量组件，而不是拒识组件。结合 2110/2111，三次独立复核的
全体 novel NMI/ARI 平均增量约为 `+0.06896/+0.07846`，候选 novel NMI/ARI
平均增量约为 `+0.08332/+0.12392`，且三次 NMI/ARI 均同方向改善。但 Auto-K
误差在 2110、2111 分别从 4→6、9→10，2117 才从 4→0；三 split 平均误差仅从
5.67 降至 5.33，仍存在明显 split 间不稳定。因此不把该结果表述为完整新类发现
已经解决，也不继续用 2117 调 PCA/K/阈值；保持 `feature_pca` 为主分析路径、
`projection_pca` 为控制消融，并单独报告 Auto-K 误差。完整记录见
[`analysis/rejection_cluster_feature_replication_s2117_20261025.md`](analysis/rejection_cluster_feature_replication_s2117_20261025.md)，
机器结果见 [`analysis/rejection_cluster_feature_replication_s2117.json`](analysis/rejection_cluster_feature_replication_s2117.json)。

### 2026-10-25：当前完整流程 2×2 交叉实验（seed=2118）

为检查两个局部有效组件能否组合成完整收益，在新的 semantic-hard split=2118
上只训练一份 split-matched teacher 和一份 shared-backbone student，然后交叉比较
`score_mode={feature_rejector, feature_rejector_uncertainty_fusion}` 与
`cluster_feature={projection_pca, feature_pca}`。fusion 固定为已有的 `0.5/0.5`
规则，uncertainty-to-error 映射和 95% known coverage 阈值只使用 known validation；
test/mixed 标签没有参与训练、checkpoint、校准、候选选择或方法选择。

| 指标 | rejector+projection | rejector+feature | fusion+projection | fusion+feature |
|---|---:|---:|---:|---:|
| AUROC | 0.811574 | 0.811574 | 0.813532 | 0.813532 |
| AUPR | 0.718728 | 0.718728 | 0.727585 | 0.727585 |
| FPR95 / OSCR | 59.667% / 0.582323 | 59.667% / 0.582323 | 59.517% / 0.583601 | 59.517% / 0.583601 |
| known acceptance / unknown rejection | 95.450% / 25.750% | 95.450% / 25.750% | 96.200% / 25.675% | 96.200% / 25.675% |
| Auto-K（真 K=40，绝对误差） | 31（9） | 28（12） | 28（12） | 24（16） |
| 全体 novel NMI / ARI | 0.4711479 / 0.2269193 | 0.5342233 / 0.3029029 | 0.4711479 / 0.2269193 | 0.5342233 / 0.3029029 |

相对 control，`feature_pca` 保持拒识指标完全不变，但全体 novel NMI/ARI 提升
`+0.063075/+0.075984`，同时 Auto-K 误差 `9→12`；fusion 提升 AUROC `+0.001957`、
AUPR `+0.008857`、FPR95 `-0.150 pp` 和 OSCR `+0.001278`，但 unknown rejection
反而 `-0.075 pp`。完整 treatment（fusion+feature_pca）继承两类 trade-off：
unknown rejection `-0.075 pp`，Auto-K 误差 `9→16`，因此未通过预注册完整流程门槛。

结论是两个分别有局部证据的组件在 seed=2118 上没有形成正向互补，不能把它们
简单组合后称为整体有效方法。保持默认不变，不在该 split 上继续调 fusion 权重、
PCA 或 Auto-K；后续回到 semantic-near 表征重叠和无标签类别数估计这两个上游问题。
完整报告见 [`analysis/rejection_full_pipeline_factorial_s2118_20261025.md`](analysis/rejection_full_pipeline_factorial_s2118_20261025.md)，
机器结果见 [`analysis/rejection_full_pipeline_factorial_s2118.json`](analysis/rejection_full_pipeline_factorial_s2118.json)，
协议和 runner 分别见 [`analysis/rejection_full_pipeline_factorial_protocol_s2118_20261025.md`](analysis/rejection_full_pipeline_factorial_protocol_s2118_20261025.md)
和 [`scripts/run_rejection_full_pipeline_factorial.py`](scripts/run_rejection_full_pipeline_factorial.py)。

### 2026-10-25：MC epistemic logits-KD fresh-split protocol（seeds 2114–2116）

既有 logits uncertainty-KD 对照以 teacher learned uncertainty head 生成权重；直接 teacher uncertainty 回归和 rejection-feature KD 对照未带来稳定的新类拒识收益，且部分 split 上 learned head 饱和。MC epistemic weighting 已在 rejection-feature KD 路径验证为非退化，但尚未单独验证主 logits-KD。因此新增一个预注册的机制复核：两臂都使用同一 teacher 的 4-pass MC-mean logits，control 为普通 KL，treatment 仅对逐样本 KL 乘 detached、batch-mean-normalized `exp(-u)` MC epistemic weights。两臂的 teacher uncertainty source、teacher logits、数据划分、其余训练目标、known-validation checkpoint selection、feature-rejector、自动 K 和 known-validation-only 95% coverage calibration 均相同；feature/rejection KD 关闭。fresh semantic-hard split seeds 为 2114–2116，mixed/test 标签不得参与训练、校准、checkpoint 或规则选择。

预注册主门槛为 calibrated unknown rejection 至少提升 2 pp，同时 known acceptance 损失不超过 1 pp，且 OSCR、accepted-known accuracy、Auto-K 和聚类没有实质退化。三 split 即使通过也仅作为探索性证据，需另行独立确认后才能改默认。协议见 [`analysis/uncertainty_kd_mc_epistemic_protocol_s2114_2116_20261025.md`](analysis/uncertainty_kd_mc_epistemic_protocol_s2114_2116_20261025.md)；runner 新增 `--kd-uncertainty-source` 与 `--kd-mc-samples`，默认仍为原来的 learned head 和 4 次参数值，不改变历史运行行为。seed=2114、2115、2116 均已完成，最终三 split 结果未通过联合门槛，详见 [`analysis/uncertainty_kd_mc_epistemic_s2114_s2116_20261025.md`](analysis/uncertainty_kd_mc_epistemic_s2114_s2116_20261025.md)。

### 2026-10-25：MC-epistemic logits-KD 首个 fresh split 结果（seed=2114）

seed=2114 的配对已完成：两臂使用同一 4-pass MC-mean teacher logits，唯一训练变量是是否用 detached MC-epistemic `exp(-u)` 权重重分配 logits KL。相对 standard KL，MC treatment 的 AUROC `0.792826→0.793465`（`+0.000639`）、AUPR `0.682692→0.686203`（`+0.003511`）、OSCR `0.601508→0.604755`（`+0.003247`），固定 coverage unknown rejection `27.675%→28.325%`（`+0.650 pp`），accepted-known accuracy `73.074%→73.364%`（`+0.291 pp`）。但 FPR95 `59.867%→61.583%`（恶化 `1.717 pp`），Auto-K 绝对误差 `7→8`，因此未达到预注册的至少 `+2 pp` unknown rejection 门槛，不能判定有效或修改默认。整体 NMI/ARI 小幅 `+0.003532/+0.009277`，unknown-only NMI/ARI 为 `+0.009385/+0.016289`；MC 权重标准差仅约 `0.0098–0.0104`，ESS 约 `0.99985`，样本重分配很弱。完整分析见 [`analysis/uncertainty_kd_mc_epistemic_s2114_20261025.md`](analysis/uncertainty_kd_mc_epistemic_s2114_20261025.md)。2115、2116 仍按原协议继续，最终以三 split 联合结果决定是否停止该变体。

seed=2115 的配对也已完成。相对 standard KL，MC treatment 的 AUROC `0.811164→0.812323`（`+0.001159`）、AUPR `0.718851→0.718888`（`+0.000037`）、FPR95 改善 `3.950 pp`、OSCR `+0.006023`，固定 coverage unknown rejection `23.650%→26.575%`（`+2.925 pp`），known acceptance `96.167%→95.467%`（`-0.700 pp`），accepted-known accuracy `+0.716 pp`。但 Auto-K 绝对误差 `4→6`，整体 NMI/ARI 分别下降 `0.018462/0.017720`，所以拒识局部改善没有转化为完整新类发现改善，仍不晋升该方法。2115 的 MC 权重标准差仅 `0.0053–0.0056`、ESS 约 `0.99997`，样本重分配比 2114 更弱。详细结果见 [`analysis/uncertainty_kd_mc_epistemic_s2115_20261025.md`](analysis/uncertainty_kd_mc_epistemic_s2115_20261025.md)。

seed=2116 的最终配对结果为：AUROC `0.795956→0.798792`（`+0.002836`）、AUPR `0.684144→0.687049`（`+0.002905`）、FPR95 改善 `1.583 pp`、unknown rejection `22.150%→28.550%`（`+6.400 pp`），但 known acceptance `95.650%→93.650%`（`-2.000 pp`）、OSCR `-0.005829`、accepted-known accuracy `-0.477 pp`，overall NMI `-0.010940`。因此三 split 联合结果仍不支持该变体，停止继续扫描 MC 次数和权重系数。

### 2026-10-24：known-only rejection variance floor fresh 对照（seed=2093）

为直接检查 shared-backbone rejection branch 的低秩问题，完成了一个预注册单因素对照：control 使用 `alpha_rejection_variance_floor=0`，treatment 使用 `alpha_rejection_variance_floor=0.5`，两臂固定 `rejection_variance_floor=0.05`。两臂共享同一个 teacher、semantic-hard 60/40 fresh split、student recipe、4 epoch 预算、mixed-pool nnPU、known-validation checkpoint selection 和 95% known-coverage calibration；mixed pool 不使用 hard unknown 标签，测试标签不参与训练、选择或校准。协议见 [`analysis/rejection_variance_floor_protocol_s2093_20261024.md`](analysis/rejection_variance_floor_protocol_s2093_20261024.md)，runner 为 [`scripts/run_rejection_variance_floor_pair.py`](scripts/run_rejection_variance_floor_pair.py)。

该机制真实生效：treatment 的 variance-floor loss 从 epoch-1 的 `0.000698` 降到 epoch-4 的 `1.28e-5`，epoch-4 gradient audit norm 为 `0.001329`；control 全程为零。结果是 mixed/偏负：AUROC `0.799619→0.798164`、AUPR `0.685910→0.682342`、FPR95 `0.562833→0.567833`、OSCR `0.605964→0.605098`，unknown rejection 仅 `27.725%→28.050%`（`+0.325 pp`），accepted-known accuracy `73.152%→72.948%`；unknown-below-known-q95 overlap 仅 `76.350%→76.275%`，KS `0.461417→0.460000`，没有形成分离改善。因此没有通过预注册联合标准，不提升为默认，也不在该 split 上继续扫描 variance weight/floor。

post-hoc rejection 表征审计进一步显示 participation `15.865→16.056` 但 rank95 保持 `28`，shared→rejection cross-R² `0.850023→0.849811`，known-class probe accuracy `71.833%→71.500%`；它没有降低耦合或解决 semantic-near overlap。完整结果与后续决策见 [`analysis/rejection_variance_floor_s2093_20261024.md`](analysis/rejection_variance_floor_s2093_20261024.md)，机器结果见 [`analysis/rejection_variance_floor_s2093.json`](analysis/rejection_variance_floor_s2093.json) 和 [`analysis/rejection_variance_floor_representation_audit_s2093.json`](analysis/rejection_variance_floor_representation_audit_s2093.json)。

本轮回归验证：`pytest -q` 为 `311 passed`，`compileall` 和 `git diff --check` 均通过。

### 2026-10-24：uncertainty conjunction fresh-split protocol（seed=2090）

在固定 validation-calibrated uncertainty fusion 已完成四个 fresh split 复核后，新增一个预注册的单因素实验：同一 teacher、同一 shared-backbone uncertainty-KD student 和同一冻结 checkpoint，control 使用已有的 `feature_rejector_uncertainty_fusion`，treatment 使用固定的 `feature_rejector_uncertainty_conjunction`：

```text
control   = 0.5 * z(feature_rejector) + 0.5 * z(calibrated_uncertainty_error)
treatment = min(z(feature_rejector), z(calibrated_uncertainty_error))
```

两种 z-score 和 `known_coverage=0.95` threshold 均只使用 known validation；matched mixed pool 由 nnPU 按无标签方式处理，test/mixed-pool 真标签不得用于训练、校准、阈值、规则或方法选择。两臂除 `score_mode` 外必须完全一致，并导出无标签 calibration scores 供审计。预注册协议见 [`analysis/shared_rejection_uncertainty_conjunction_s2090_protocol_20261024.md`](analysis/shared_rejection_uncertainty_conjunction_s2090_protocol_20261024.md)，运行入口为 [`scripts/run_shared_rejection_conjunction_fresh.py`](scripts/run_shared_rejection_conjunction_fresh.py)。该实验不改变默认 score，也不允许根据 seed=2090 结果回头调 conjunction 规则。

### 2026-10-24：uncertainty conjunction fresh split 结果（seed=2090）

seed=2090 已完成完整配对：control 是固定 `feature_rejector_uncertainty_fusion`，treatment 是预注册的 `min(z_rejector,z_uncertainty)` conjunction；两臂使用同一个冻结 student，known-validation 校准样本为 `730`，calibration source index 和两个导出的 z-score 分量完全一致，fusion/conjunction 公式重构误差分别为 `2.22e-16/0`。两臂 discovery config 除 `score_mode` 和输出目录外无差异，协议均为 mixed nnPU、无 mixed-pool hard labels、无 test labels 参与训练或校准。

结果为有效负结果：fusion → conjunction 的 AUROC `0.813643→0.802724`、AUPR `0.730350→0.707424`、FPR95 `0.598000→0.613500`、OSCR `0.604196→0.598739`，known-validation 工作点 unknown rejection `32.925%→28.975%`（`-3.95 pp`），known acceptance `94.533%→94.700%`，accepted-known accuracy `71.527%→71.647%`。conjunction 未通过预注册联合标准，因此不提升为默认，也不在该 split 上继续扫阈值、归一化或 conjunction 变体；这说明“要求两个相关风险信号同时高”会损失 unknown 覆盖，不能解决 semantic-near overlap。完整审计见 [`analysis/shared_rejection_uncertainty_conjunction_s2090_20261024.md`](analysis/shared_rejection_uncertainty_conjunction_s2090_20261024.md)、机器结果见 [`analysis/shared_rejection_uncertainty_conjunction_fresh_s2090.json`](analysis/shared_rejection_uncertainty_conjunction_fresh_s2090.json) 和 [`analysis/shared_rejection_uncertainty_conjunction_s2090_audit.json`](analysis/shared_rejection_uncertainty_conjunction_s2090_audit.json)，审计脚本见 [`scripts/audit_shared_rejection_conjunction.py`](scripts/audit_shared_rejection_conjunction.py)。本轮新增 conjunction 回归测试后，`pytest -q` 为 `306 passed`。

### 2026-10-24：fixed uncertainty fusion fresh replication（seed=2086）

在预注册的 semantic-hard fresh split `2086` 上完成了冻结模型的
`feature_rejector` vs 固定 `0.5/0.5` `feature_rejector_uncertainty_fusion`
对照。两者共享同一个 student checkpoint；不重新训练、不替换 checkpoint，
不使用 test/mixed-pool 标签做训练、校准、阈值、权重或方法选择。结果为：
AUROC `0.806395→0.812822`、AUPR `0.703931→0.725969`、FPR95
`58.517%→57.650%`、OSCR `0.597871→0.598819`，known-validation 95%
coverage 工作点的 unknown rejection `30.175%→33.725%`（`+3.55 pp`），
accepted-known accuracy `71.819%→71.771%`（`-0.047 pp`）。自动 K 为 `31`
（真实 K=40），auto NMI/ARI 为 `0.494852/0.185172`。

需要明确聚类边界：control 在自己的校准 score 下没有形成 discovery
candidate，而 treatment 形成了 `1759` 个候选，因此该 seed 的自动 K/NMI/ARI
不是两种 score 的配对聚类比较，只作为 treatment 的回顾性结果记录，不能据此
宣称端到端新类聚类收益。

该结果满足预注册联合判据：unknown rejection 至少提升 2 pp，FPR95 不恶化
超过 1 pp，OSCR 不下降超过 0.005，accepted-known accuracy 不下降超过
0.5 pp，且融合权重未调。因此 fixed validation-calibrated fusion 从“有希望
的 opt-in”升级为“强 opt-in 候选”，但仍不改默认 score mode，也不在
2084–2086 上继续搜索融合权重；known acceptance 下降 `0.867 pp`，且前两个
fresh split 已显示 split-sensitive operating-point tradeoff。该结果不能证明
uncertainty-KD 训练有效，也不能表述为核心的 semantic-near overlap 已解决。

完整记录见 [`analysis/shared_rejection_fusion_fresh_s2086_20261024.md`](analysis/shared_rejection_fusion_fresh_s2086_20261024.md)、
机器结果见 [`analysis/shared_rejection_fusion_fresh_s2086.json`](analysis/shared_rejection_fusion_fresh_s2086.json)。
当前下一步仍是围绕 shared-backbone rejection branch 做 label-free hard-unknown
覆盖和表示几何审计，不叠加 VOS、额外 PU、uncertainty-KD 或融合权重搜索。

### 2026-10-24：fixed uncertainty fusion 三个 fresh split 汇总（2084–2086）

对 2084、2085、2086 的冻结 `feature_rejector` / 固定 `0.5/0.5`
`feature_rejector_uncertainty_fusion` 结果进行了机器汇总。fusion 相对 control
的三 split 平均变化为：AUROC `+0.009665`、AUPR `+0.020395`、FPR95
`-0.007667`、OSCR `+0.004735`、calibrated unknown rejection `+4.367 pp`，
accepted-known accuracy `+0.006 pp`。联合判据在 `2084/2085/2086` 中通过
`2/3` 个 split：2084 仅因 unknown rejection 提升 `1.80 pp` 未达到预设的
`2 pp` 门槛；2085 和 2086 完整通过。三次 known acceptance 均下降
（平均 `-0.739 pp`），说明仍有稳定的 operating-point 代价。

三次 control 都没有形成可聚类候选，而 treatment 候选数分别为 `1287/1961/1759`，
所以自动 K、NMI、ARI 不是配对聚类证据，不用于方法晋升。综合判断：fixed
validation-calibrated fusion 是有三 split 支持的强 opt-in 拒识候选，但仍不改
默认 score、不继续搜索融合权重，也不能据此宣称 uncertainty-KD 训练或
semantic-near overlap 已解决。汇总脚本为
[`scripts/summarize_shared_rejection_fusion_fresh.py`](scripts/summarize_shared_rejection_fusion_fresh.py)，
结果见 [`analysis/shared_rejection_fusion_fresh_2084_2086_summary_20261024.md`](analysis/shared_rejection_fusion_fresh_2084_2086_summary_20261024.md)
和 [`analysis/shared_rejection_fusion_fresh_2084_2086_summary.json`](analysis/shared_rejection_fusion_fresh_2084_2086_summary.json)。

### 2026-10-24：hard-unknown 候选规则三 split 审计（2084–2086）

在三个冻结 shared-backbone checkpoint 上，用完全相同的 5,400 样本 mixed
pool、25% 固定预算和 23 个候选规则做 retrospective audit。候选规则只使用
known train/validation 构造的特征、预测和不确定性信号；pool 标签只在选择
完成后用于统计 contamination 与 novel-class recall，不能进入 selector、训练
或方法选择。完整汇总见 [`analysis/semantic_hard_candidate_pool_audit_s2084_s2086_20261024.md`](analysis/semantic_hard_candidate_pool_audit_s2084_s2086_20261024.md)。

结果显示明显的 coverage—contamination tradeoff，而非稳定的 hard-unknown
解决方案：`mc_epistemic_plus_head_uncertainty` 平均 contamination 最低，约
`3.95%`，平均 unknown recall 约 `30.02%`，但平均最差 novel 类 recall 只有
`0.63%`；原始 `shared_entropy_uncertainty` 的对应数值为 `8.05%`、`28.73%`
和 `3.39%`。support boundary 的平均 contamination 为 `7.65%`，平均最差类
recall 为 `4.93%`，仍不能覆盖 semantic-near 的困难尾部。因而本轮不选择任何
selector 接入训练、不扫描 k/预算、不改变默认候选规则；下一步应继续分析困难
novel 类的来源和 rejection 表示几何，而不是把平均污染下降误写成新类发现收益。

汇总脚本为 [`scripts/summarize_candidate_pool_audits.py`](scripts/summarize_candidate_pool_audits.py)，
机器结果见 [`analysis/semantic_hard_candidate_pool_audit_s2084_s2086_summary.json`](analysis/semantic_hard_candidate_pool_audit_s2084_s2086_summary.json)。

### 2026-10-24：shared/rejection 表示几何三 split 机制审计（2084–2086）

为判断当前 shared-backbone rejection 分支究竟是独立有效表征，还是 shared
表征的低秩重参数化，使用三个冻结 student 做了 deterministic post-hoc audit。
test 的 known/unknown 标签只用于事后 probe 和描述性统计，不参与训练、checkpoint、
阈值、selector 或方法选择。三 split 的平均结果为：shared/rejection
participation `37.49/15.10`，rank95 `241.33/27.33`，top-10 邻域 Jaccard
`0.281`，shared→rejection cross-R² `0.851`，rejection→shared cross-R²
`0.620`。rejection 表征的 known/unknown probe AUROC 为 `0.812`，高于
shared feature 的 `0.769`，且三个 split 都同向；这证明 rejection 分支确实包含
额外的拒识信号，而不是完全复制 shared feature。

但 rejection 的有效秩明显更低，且 shared→rejection 可预测性仍然很高，说明它是
“有用但低秩且强耦合”的残余表征，不能据此宣称 semantic-near overlap 已解决。
结合同一 checkpoint 上 rejection-support candidate selector 没有稳定改善困难
novel 类尾部，本轮不改训练目标、不恢复已停止的 decorrelation/VOS/额外 PU，
也不改变默认 score。若继续训练，下一次只能预注册一个单因素的 rejection
representation rank/known-class retention 机制，并固定当前 shared-backbone、
known-validation-only 校准和联合评价标准。

完整记录见 [`analysis/rejection_representation_audit_s2084_s2086_20261024.md`](analysis/rejection_representation_audit_s2084_s2086_20261024.md)，
汇总脚本为 [`scripts/summarize_rejection_representation_audit.py`](scripts/summarize_rejection_representation_audit.py)，
机器结果见 [`analysis/rejection_representation_audit_s2084_s2086_summary.json`](analysis/rejection_representation_audit_s2084_s2086_summary.json)。

## 2026-10-24：整体程序审计与协议修复

围绕研究主题的整体审阅确认：当前最核心的问题仍是 semantic-near novel 与 known 在共享表征、拒识表征和最终拒识分数上的重叠；uncertainty-KD 尚未成为稳定的新类发现增益。因此当前默认主线不再隐式启用 uncertainty-KD，而是使用 standard logits-KD 作为对照，`--kd-mode uncertainty` 仅作为显式 opt-in 消融。

本轮修复了会影响实验真实性的协议问题：训练、发现和数据检查统一通过同一个数据协议构造入口，修复 `calibration_overlap_control` 在 `train_student` 中未实际生效的问题；禁止 mixed pool 将整个未标注池用 hard unknown 标签训练（strict mixed 以及默认 `rejector-pool-selection=all` 均会拒绝，只有显式候选伪标签实验例外）；将 uncertainty-KD 的 CLI 默认改为 standard。discovery calibration report 现在还会记录 rejector supervision semantics，避免把 pure-unknown hard control、mixed PU 和伪未知候选实验混为一类。新增回归测试，当前 `pytest -q` 为 `305 passed`。

完整审计、研究优先级和停止标准见 [`analysis/full_program_research_theme_audit_20261024.md`](analysis/full_program_research_theme_audit_20261024.md)。合法 hard-unknown 信号审计和独立 image-to-rejection 表征的 known-only 机制复核已完成；下一阶段只在 fresh split 上验证容量匹配/初始化或显式归一化的单因素 rejection 分支，不再在旧 split 上扫描 uncertainty weighting function 或叠加更多损失。

### 2026-10-24：独立 rejection 表征机制复核（seed 2040）

继续检查真正的 image-to-rejection 表征时，发现审计脚本原先没有根据 checkpoint 配置构造 independent rejection encoder，导致独立分支 checkpoint 不能被可靠复核。现已修复为按 case 传入并记录 `independent_rejection_encoder` 与初始化方式。

在已有 seed=2040 control/treatment checkpoint 上做了 deterministic post-hoc 机制审计。shared-feature control 的 shared→rejection cross-R² 为 `0.97650`、neighbor Jaccard@10 为 `0.52733`、rejection binary-probe AUROC 为 `0.80290`；independent image encoder 分别为 `0.69544`、`0.02491`、`0.55558`。这说明独立分支确实降低了与分类表征的耦合，但同时出现有效秩下降（participation `15.61→5.40`、rank95 `26→7`）和拒识区分能力下降。它没有解决核心重叠问题，反而提示当前独立 CNN 可能存在容量/训练利用不足或表示坍缩；不恢复默认，也不在旧 split 上调结构。完整记录见 [`analysis/rejection_representation_audit_followup_s2040_20261024.md`](analysis/rejection_representation_audit_followup_s2040_20261024.md)。

### 2026-10-24：known-only rejection 表征诊断（seed 2040）

为区分“独立 rejection 分支容量/优化失败”和“semantic-near novel 泛化失败”，新增了只使用 known train/validation 的 deterministic 诊断，并按训练协议复现 `open_val_ratio=0.1`。结果显示 independent scratch CNN 在进入 test 之前就已失去有效已知类表征：最终 rejection participation `16.473→5.379`，norm 均值 `23.580→8.523`，between/total known-class variance `0.737→0.361`；known-class probe 的 train 内准确率 `86.79%→21.51%`，train→val 准确率 `74.52%→20.59%`。进一步拆开 raw image-to-rejection encoder 与 projector 后，independent raw branch 的 norm 均值仅 `1.486`，train 内 probe `32.62%`、train→val `31.67%`，说明坍缩主要在 raw branch 已经出现，projector 还会进一步恶化。

这不是“没有训练到”：保存的训练历史中 rejection-known CE、mixed uncertainty-PU 和 outlier rejection-margin 梯度在四个 epoch 均非零。当前最合理判断是 lightweight scratch CNN 与现有四 epoch/损失配方不匹配，而不是继续堆叠 VOS、uncertainty-KD、PU 或 selector fusion。该分支不恢复为默认；后续若重启，只能在 fresh split 上做单因素的容量/初始化或显式归一化实验，并预注册 known-only 表征检查。详细记录见 [`analysis/rejection_representation_known_only_s2040_20261024.md`](analysis/rejection_representation_known_only_s2040_20261024.md)，复现工具见 [`scripts/audit_rejection_representation.py`](scripts/audit_rejection_representation.py)。

随后利用已完成的 seed=2051 scratch-CNN / random-ResNet18 / shared-pretrained-ResNet18 三臂 factorial checkpoint 做了同协议的 known-only 复核：scratch CNN 与 random ResNet 的 rejection train→val probe 分别为 `17.56%`、`28.23%`，shared pretrained ResNet 为 `70.96%`；rejection participation 分别为 `5.017`、`5.518`、`15.422`。这说明 seed=2040 的失效不是偶然 split 现象，而是当前随机初始化 rejection 分支的容量/优化问题；shared-backbone 只保留为后续 fresh-split 的候选，不据此宣称核心问题已解决。详细结果见 [`analysis/rejection_representation_known_only_s2051_20261024.md`](analysis/rejection_representation_known_only_s2051_20261024.md)。

### 2026-10-24：CE-only 三臂消融已完成（seed 2079）

为确认 logits KD 是否本身贡献了新类发现收益，已完成严格的 `CE-only / CE+standard-KD / CE+uncertainty-KD` 三臂消融。三臂共享 split-matched teacher、student seed、训练预算和 semantic-hard 60/40 split；CE-only 关闭全部数值 `alpha_*`、discovery/outlier/rejection 训练，三臂统一使用 `max_softmax`，checkpoint 和 95% known-coverage 阈值均只使用 known validation。runner 已验证三臂 epoch 数一致、KD 路径和 uncertainty 权重有效、feature KD 为零、自动 K 完成，mixed-pool/test 标签未用于训练或选择。

seed=2079 的结果为：CE-only / standard-KD / uncertainty-KD 的 AUROC 分别为 `0.703847 / 0.708586 / 0.709437`，unknown rejection 为 `14.30% / 10.05% / 11.95%`，auto NMI 为 `0.436954 / 0.485926 / 0.464595`。uncertainty-KD 相对 standard-KD 的 AUROC、AUPR、OSCR 仅小幅改善，unknown rejection 提升 `1.90 pp`，但 auto NMI 下降 `0.021331`；相对 CE-only 的 unknown rejection 仍下降 `2.35 pp`。这是协议有效的单 seed 探索性结果，不支持恢复 uncertainty-KD 默认配置，也不支持继续在旧 split 上搜索 weighting function。完整记录见 [`analysis/uncertainty_kd_ce_objective_retry_s2079_20261024.md`](analysis/uncertainty_kd_ce_objective_retry_s2079_20261024.md)。

因此当前主线继续收敛为：先验证 hard-unknown 信号覆盖和真正独立的 image-to-rejection 表征；uncertainty 仅保留为 known-validation 校准的 opt-in rejection/gating 信号，不再作为已验证的训练期核心方法。

## 2026-10-24：整体审阅结论与后续优先级

本次整体审阅把研究主题重新收敛为一个可证伪的问题：不确定性知识蒸馏是否能让
semantic-hard CIFAR-100 60/40 新类发现中的 known/novel 表征和拒识分数真正分离。
现有证据表明，最核心的瓶颈仍是 semantic-near novel 与 known 的分布重叠；teacher
uncertainty 对 known classification error 有局部排序信号，但 `exp(-u)` logits-KD
重加权没有稳定改善 novel rejection 或自动聚类。因此 uncertainty-KD 暂不作为默认方法，
也停止在旧测试 split 上继续搜索 weighting function。

当前优先级已固定为：

1. 完成严格的 `CE-only / CE+standard-KD / CE+uncertainty-KD` 三臂消融，确认 KD 本身
   是否有贡献；CE-only 关闭全部数值 `alpha_*`、discovery/outlier/rejection 训练，
   统一使用 `max_softmax` 评估。
2. 只用 known train/validation 信息审计 hard-unknown 信号的覆盖率和跨 split 稳定性，
   不使用 mixed-pool/test 真标签选规则。
3. 若继续训练期方法，只一次引入真正 image-to-rejection 的独立 encoder 或类条件边界
   监督，不与 VOS、OE、PU、candidate gating 同时叠加。
4. 所有主结果同时报告 AUROC、AUPR、FPR95、OSCR、KS、overlap、known utility、固定
   known-coverage 下的 unknown rejection、automatic K 和 ACC/NMI/ARI。

完整审阅、代码判断和修改记录见 [`analysis/research_theme_review_20261024.md`](analysis/research_theme_review_20261024.md)。

### 下一步预注册：校准不确定性拒识融合 fresh-split 复核（2077–2078）

在 2074–2076 冻结模型诊断中，validation-only 校准不确定性融合改善了拒识排序和固定工作点拒识，但自动聚类 NMI 并未稳定改善。为区分真实机制信号与单批 checkpoint 偶然性，下一轮预先固定 semantic-hard fresh split seeds `2077`、`2078`。每个 seed 训练并比较 no-KD、standard-KD、uncertainty-KD 三臂，然后对每个冻结 student 运行相同的 evaluation-only `feature_rejector_uncertainty_fusion`。

配置、评价指标、泄漏约束和复现命令见 [`analysis/uncertainty_validation_fusion_replication_protocol_20261023.md`](analysis/uncertainty_validation_fusion_replication_protocol_20261023.md)。本轮不扫描融合比例、不根据测试结果调阈值；只有同时考虑 unknown rejection、known utility、自动 K 和聚类质量，才会决定是否保留该机制。

### 2026-10-23 后续诊断：validation-only 校准不确定性拒识融合（2074–2076）

为检验“不确定性信号用于拒识/门控是否比用于 KD 重加权更合理”，本轮在已完成的 2074–2076 三臂冻结 student checkpoint 上进行了 evaluation-only 诊断。每个模型均使用同一原始 discovery 配置，仅将 score mode 改为 `feature_rejector_uncertainty_fusion`；不重新训练，不改变 checkpoint，也不使用 mixed-pool/test 标签选择融合权重或阈值。Isotonic uncertainty-to-error calibration 只用 known validation 标签拟合，阈值仍由 known-validation 95% coverage 得到，自动 K 保持开启。

相对每个原始 `feature_rejector` discovery 的 paired 差值（融合减原始；FPR95 越低越好）如下。三臂均完成 known-coverage calibration 和 automatic-K；校准报告均标记 `calibration_source=known_validation_only`、`labels_used_for_training_or_test_selection=false`。

| arm | ΔAUROC | ΔAUPR | ΔFPR95 | ΔOSCR | Δ calibrated unknown rejection | Δ cluster ACC / NMI / ARI |
|---|---:|---:|---:|---:|---:|---:|
| no-KD，3 seed 平均 | +0.0104 | +0.0238 | -0.0081 | +0.0044 | +0.0353 | -0.0012 / -0.0091 / +0.0060 |
| standard-KD，3 seed 平均 | +0.0084 | +0.0219 | +0.0074 | +0.0034 | +0.0484 | +0.0065 / -0.0106 / +0.0035 |
| uncertainty-KD，3 seed 平均 | +0.0142 | +0.0298 | -0.0146 | +0.0080 | +0.0538 | +0.0051 / -0.0115 / +0.0029 |

该结果支持一个较窄的结论：已校准的不确定性可以为现有 feature rejector 提供互补的拒识排序信号，尤其在 AUROC/AUPR 和固定工作点拒识上有跨 seed 的正向趋势；但它没有稳定改善自动聚类的 NMI，也没有证明训练阶段的不确定性 KD 有效。因此该融合只保留为显式 opt-in 的 evaluation/候选拒识机制，不改默认 score mode，不宣称核心方法已经解决。后续若要晋升为正式方法，必须在预先声明的独立 fresh split 上复核，并同时报告拒识、known utility、自动 K 和聚类质量；不得根据本轮 test 标签重新调融合比例。

完整审计见 [`analysis/uncertainty_validation_fusion_s2074_s2076_20261023.md`](analysis/uncertainty_validation_fusion_s2074_s2076_20261023.md)，运行脚本为 [`scripts/run_calibrated_uncertainty_fusion_eval.py`](scripts/run_calibrated_uncertainty_fusion_eval.py)。

### 后续实验预注册：KD 贡献三臂对照（seed 2074–2076）

上一轮 uncertainty-KD 相对 standard-KD 的结果混合，因此不在 seed 2071–2073 上调参。本轮新增 no-logit-KD 对照：`alpha_kd=0`，但保留所有当前分类、表征及 PU/rejection 辅助目标；它不是纯 CE baseline。三臂为 no-logit-KD、standard logits-KD、uncertainty-weighted logits-KD；后两者 `alpha_kd=1`。所有臂 feature KD 与 rejection-branch KD 关闭。每个新 seed 使用同一 teacher 和 split，训练其余条件相同；checkpoint 只按 known validation 选择，阈值用 known validation 校准，自动 K 为主聚类结果。预定新 seed 为 2074、2075、2076，主要比较 standard KD − no-KD 与 uncertainty KD − standard KD，完整报告全部对照，不挑选有利结果。

该实验能检验当前完整辅助损失管线中 logits KD 的增量效应，但不能回答纯 CE 对照或单独识别 PU/rejection 损失贡献。协议：[`analysis/uncertainty_kd_core_protocol_20261023.md`](analysis/uncertainty_kd_core_protocol_20261023.md)；runner：[`scripts/run_uncertainty_kd_core_pair.py`](scripts/run_uncertainty_kd_core_pair.py)。

**执行记录（2026-10-23）**：实验曾被暂停，随后通过可验证的产物复用安全续跑；没有覆盖已完成的 2074/2075 结果，最终 2074–2076 三个 seed 的三臂均完整完成。原始结果为 [`analysis/uncertainty_kd_triad_s2074.json`](analysis/uncertainty_kd_triad_s2074.json)、[`analysis/uncertainty_kd_triad_s2075.json`](analysis/uncertainty_kd_triad_s2075.json)、[`analysis/uncertainty_kd_triad_s2076.json`](analysis/uncertainty_kd_triad_s2076.json)，汇总状态为 `completed`。

### 三臂结果与真实性审计

表中差值为后者减前者；FPR95 越低越好。`no_kd` 是当前完整辅助损失管线中的 `alpha_kd=0` 控制，不是纯 CE；三臂都保留分类、表征和 PU/rejection 辅助目标。

| 指标 | no-KD，2074/2075/2076 | standard KD，2074/2075/2076 | uncertainty KD，2074/2075/2076 | standard−no-KD 均值 | uncertainty−standard 均值 |
|---|---|---|---|---:|---:|
| AUROC | 0.8000 / 0.7908 / 0.7939 | 0.7961 / 0.7878 / 0.8005 | 0.7942 / 0.7813 / 0.7942 | -0.0001 | -0.0049 |
| AUPR | 0.6957 / 0.6834 / 0.6904 | 0.6969 / 0.6790 / 0.7041 | 0.6927 / 0.6705 / 0.6921 | +0.0035 | -0.0082 |
| FPR95 | 0.5758 / 0.6092 / 0.6167 | 0.5915 / 0.5828 / 0.6013 | 0.6117 / 0.5843 / 0.6280 | -0.0087 | +0.0161 |
| OSCR | 0.5814 / 0.5918 / 0.6128 | 0.5812 / 0.5729 / 0.5935 | 0.5775 / 0.5698 / 0.5887 | -0.0128 | -0.0039 |
| known accuracy | 0.6797 / 0.6965 / 0.7267 | 0.6853 / 0.6802 / 0.6990 | 0.6868 / 0.6817 / 0.7020 | -0.0128 | +0.0020 |
| unknown rejection | 0.3268 / 0.2863 / 0.2160 | 0.2903 / 0.2483 / 0.2613 | 0.3003 / 0.2270 / 0.2063 | -0.0098 | -0.0221 |
| automatic K (error) | 34 (6) / 38 (2) / 39 (1) | 33 (7) / 36 (4) / 33 (7) | 35 (5) / 34 (6) / 39 (1) | +3.00 | -2.00 |
| auto-cluster ACC | 0.2456 / 0.2709 / 0.2653 | 0.2319 / 0.2880 / 0.2394 | 0.2505 / 0.2809 / 0.2754 | -0.0075 | +0.0158 |
| auto-cluster NMI | 0.4577 / 0.4954 / 0.4897 | 0.4594 / 0.5200 / 0.4610 | 0.4791 / 0.5041 / 0.5065 | -0.0008 | +0.0164 |
| auto-cluster ARI | 0.1373 / 0.1596 / 0.1408 | 0.1202 / 0.1922 / 0.1236 | 0.1449 / 0.1827 / 0.1543 | -0.0006 | +0.0153 |

审计结果：每个 seed 的三臂均为 4 个 epoch；no-KD 的 `alpha_kd=0`，两种 KD 的 `alpha_kd=1`；三臂 `alpha_feat_kd=0`，rejection-branch KD 关闭。standard 臂始终未应用不确定性权重，uncertainty 臂每个 epoch 都应用了非均匀权重，权重标准差约为 0.19–0.22；KD loss 路径均非零。每个 seed 使用一个共享 teacher 和同一 split；checkpoint 只按 known validation 选择，阈值只用 known validation 校准，三臂覆盖率均在 95% 目标的允许范围内；自动 K 完成，测试标签只用于最终回顾性指标。

结论：在当前 semantic-hard CIFAR-100 60/40 和完整辅助损失管线下，uncertainty-weighted logits KD 没有相对 standard KD 的稳定收益。三 seed 中 AUROC、AUPR、OSCR 和 unknown rejection 的平均差值均不利；ACC/NMI/ARI 虽平均为正，但方向并不稳定，且不能抵消拒识指标的下降。因此不将该方法提升为默认方法，也不继续在同一测试 seed 上搜索新的 uncertainty 权重函数。standard KD 相对 no-KD 同样没有稳定总体收益，说明当前结果不能把 logits KD 本身宣传为已证实的核心增益。

后续优先级改为：保留 uncertainty 的 validation-only 校准/排序诊断，转向 hard-unknown 信号覆盖和真正独立的 image-to-rejection 表征；CE-only / standard KD / uncertainty KD 消融已在 seed 2079 完成，结果不支持继续扩展 uncertainty 权重函数搜索。

### 2026-10-23：validation-only 不确定性信号诊断

为区分“信号无效”和“重加权机制无效”，在已完成的 seed=2074 三个冻结学生 checkpoint 上增加了只使用 known validation 标签的错误排序诊断。该诊断不参与训练、checkpoint 选择、阈值选择或测试评估；mixed pool 标签仍只用于回顾性候选污染审计。实现位于 [`scripts/audit_discovery_candidate_pool.py`](scripts/audit_discovery_candidate_pool.py)，诊断结果分别保存为 [`analysis/uncertainty_signal_audit_s2074_no_kd.json`](analysis/uncertainty_signal_audit_s2074_no_kd.json)、[`analysis/uncertainty_signal_audit_s2074_standard.json`](analysis/uncertainty_signal_audit_s2074_standard.json) 和 [`analysis/uncertainty_signal_audit_s2074_uncertainty.json`](analysis/uncertainty_signal_audit_s2074_uncertainty.json)。

| checkpoint | validation error AUROC | error correlation | 最高−最低不确定性五分位错误率 |
|---|---:|---:|---:|
| no-KD | 0.688 | 0.306 | 0.395 |
| standard KD | 0.675 | 0.282 | 0.342 |
| uncertainty KD | 0.695 | 0.313 | 0.390 |

三个 checkpoint 的不确定性都能在 validation 上识别已知类分类错误，说明教师/学生不确定性信号不是完全无效；但上一轮三臂实验已显示，直接把该信号用于 logits KD 的样本重加权会损害或无法稳定改善 unknown rejection。因此当前更合理的解释是“信号有局部校准价值，但 `exp(-u)` KD 重分配不是有效的核心机制”。该诊断只有一个 seed，不能作为最终性能结论，也不能据此选择新的测试配置。

下一步若继续推进，应预注册独立 seed，先在 known validation 上拟合不确定性到分类错误概率的校准关系，再把校准后的不确定性作为独立 rejection/gating 候选与当前 feature rejector 比较；同时保留 strict CE-only / standard KD / uncertainty KD 消融，以避免再次把局部信号误称为整体新类发现增益。

## 2026-10-23：uncertainty-KD 主效应的三 seed 配对复核

研究问题限定为：在当前 semantic-hard CIFAR-100 60/40 新类发现管线中，teacher 不确定性加权的 logits KL 是否优于普通 logits KL。每个 split 内两臂共享同一个 teacher、同一训练/验证/测试划分和 mixed pool；唯一训练处理变量是 `kd_mode`。`alpha_kd=1`，两臂 `alpha_feat_kd=0` 且 rejection-branch KD 关闭；PU/rejection 等其他学生目标保持一致。权重 `exp(-u)` 按 batch 均值归一到 1，控制总体 KD 尺度，比较的是样本间权重重分配。checkpoint 仅按 known-validation accuracy 选择，阈值仅用 known validation 校准到 95% 覆盖；自动 K 为主结果，oracle K 不作为主结论。协议和可复现实验 runner：[`analysis/uncertainty_kd_core_protocol_20261023.md`](analysis/uncertainty_kd_core_protocol_20261023.md)、[`scripts/run_uncertainty_kd_core_pair.py`](scripts/run_uncertainty_kd_core_pair.py)。

三组预定 seed（2071–2073）均完成。所有两臂 KD loss 非零，uncertainty 臂各 epoch 确实应用了非均匀权重（权重均值约 1、标准差约 0.20–0.22、ESS fraction 约 0.95–0.96）；feature KD 系数为零。自动 K、known-validation 阈值校准和最终测试评估均有保存产物。表中“差值”为 uncertainty − standard；FPR95 越低越好。

| 指标 | Standard KD，2071/2072/2073 | Uncertainty KD，2071/2072/2073 | 配对差值，2071/2072/2073 | 平均差值 |
|---|---|---|---|---:|
| AUROC | 0.8005 / 0.7939 / 0.8056 | 0.7987 / 0.7913 / 0.8127 | -0.0018 / -0.0026 / +0.0070 | +0.0009 |
| AUPR | 0.7038 / 0.6893 / 0.7137 | 0.6913 / 0.6880 / 0.7177 | -0.0124 / -0.0013 / +0.0041 | -0.0032 |
| FPR95 | 0.6077 / 0.6052 / 0.6148 | 0.6002 / 0.6070 / 0.5952 | -0.0075 / +0.0018 / -0.0197 | -0.0084 |
| OSCR | 0.5818 / 0.5728 / 0.6017 | 0.5897 / 0.5897 / 0.6067 | +0.0078 / +0.0168 / +0.0050 | +0.0099 |
| all-known accuracy | 0.6832 / 0.6773 / 0.7027 | 0.6900 / 0.6977 / 0.7035 | +0.0068 / +0.0203 / +0.0008 | +0.0093 |
| known acceptance @ calibrated threshold | 0.9395 / 0.9357 / 0.9482 | 0.9525 / 0.9442 / 0.9458 | +0.0130 / +0.0085 / -0.0023 | +0.0064 |
| unknown rejection @ calibrated threshold | 0.2963 / 0.3055 / 0.2895 | 0.2290 / 0.2680 / 0.2948 | -0.0673 / -0.0375 / +0.0053 | -0.0332 |
| automatic K (absolute error vs 40) | 34 (6) / 31 (9) / 36 (4) | 36 (4) / 31 (9) / 38 (2) | error: -2 / 0 / -2 | -1.33 |
| auto-cluster ACC | 0.2616 / 0.2973 / 0.2600 | 0.2390 / 0.2921 / 0.2713 | -0.0227 / -0.0052 / +0.0112 | -0.0055 |
| auto-cluster NMI | 0.4720 / 0.5009 / 0.4690 | 0.4444 / 0.5048 / 0.4818 | -0.0277 / +0.0039 / +0.0128 | -0.0037 |
| auto-cluster ARI | 0.1520 / 0.1900 / 0.1341 | 0.1140 / 0.1851 / 0.1596 | -0.0380 / -0.0049 / +0.0255 | -0.0058 |

结论仍是混合、未获稳定支持：三 seed 中 OSCR、全体 known accuracy 和自动 K 误差方向较一致地改善；但 unknown rejection 有两 seed 下降，AUPR 均值略降，聚类 ACC/NMI/ARI 平均差值均为负且逐 seed 不一致。AUROC 均值仅增加 `0.0009`，样本数也不足以支持可靠显著性推断。因此这不是已证实的新类发现增益，不应提升为默认方法或论文结论；目前最多说明 uncertainty weighting 对部分排序/综合指标有小幅信号，却未稳定转化为未知拒绝与新类聚类收益。三个 seed 全部使用同一大训练 pipeline，因此结果只识别“该固定 pipeline 条件下更换 KD 权重”的局部效应，不说明 PU/rejection 组件的独立贡献。

真实性/条件审计：split 内配置除 `kd_mode`、输出/checkpoint 路径及由训练结果产生的字段外相同；两臂都完成各自预算并按同一 known-only 规则选模。不同 seed 使用各自 split-matched teacher；阈值 target 为 95%，测试 known acceptance 因有限校准样本而不必恰好等于 95%。测试标签只用于最终回顾性指标（含聚类 ACC/NMI/ARI），不能用于训练、checkpoint 选择、阈值或自动 K 选择。保存文件包括 [`analysis/uncertainty_kd_core_s2071.json`](analysis/uncertainty_kd_core_s2071.json)、[`analysis/uncertainty_kd_core_s2072.json`](analysis/uncertainty_kd_core_s2072.json)、[`analysis/uncertainty_kd_core_s2073.json`](analysis/uncertainty_kd_core_s2073.json) 与 [`analysis/uncertainty_kd_core_summary.json`](analysis/uncertainty_kd_core_summary.json)。

下一步不在这三组测试 seed 上调权重。CE-only / standard KD / uncertainty KD 已在新的 seed 2079 完成，仍只作为单 seed 探索性消融；后续应在独立预注册 seed 上评估 uncertainty 的 validation-only 校准/排序能力，或验证真正独立的 image-to-rejection 表征，不能把单 seed 结果冒充统计确定性。

## 2026-10-20：继续检查核心重叠瓶颈——初始化三臂复核与 PU 拒识边界训练

### seed=2051：区分完整配置差异与同架构初始化

此前 seed=2050 的类别级测试集事后诊断显示，`shared_backbone` 在 40 个
novel 类中有 36 类误接收率下降、3 类上升、1 类持平，中位变化 `−12 pp`；
但总体仍有 `65.55%` novel 样本被误接收。该分析仅作最终测试描述，不用于训练、
选模或调参。随后在全新 semantic-hard seed=2051 上完成预注册三臂：
`scratch_cnn`、随机 ResNet-18 (`random_backbone`) 和复制学生训练前预训练
ResNet-18 (`shared_backbone`)。teacher、split、student 训练预算/损失、mixed
pool、detector 和 known-validation-only 95% coverage 校准相同。此设计不是完整
architecture×initialization factorial；scratch-vs-ResNet 只能比较完整配置，
random-vs-shared 才是同架构初始化对照。

| seed 2051 arm | AUROC | FPR95 | OSCR | KS | unknown below known-q95 | test known acceptance | unknown rejection | known accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| scratch CNN | 0.76745 | 0.66633 | 0.55848 | 0.39733 | 77.50% | 95.183% | 21.950% | 67.967% |
| random ResNet-18 | 0.76545 | 0.66117 | 0.56102 | 0.39683 | 78.425% | 95.433% | 20.800% |
| shared pretrained ResNet-18 | **0.78807** | **0.60683** | **0.57335** | **0.43367** | **76.600%** | 95.067% | **23.200%** | 68.000% |

Shared initialization improves ranking/overlap over both controls on this split;
relative to random ResNet-18, AUROC is `+0.02261`, FPR95 improves `5.433 pp`,
OSCR is `+0.01232`, KS is `+0.03683`, and overlap falls `1.825 pp`. The work-point
unknown rejection rises only `2.4 pp` versus random and remains low at `23.2%`;
`76.6%` of unknown scores are still below known q95. This replicates a ranking
signal, not a solution or a basis for changing defaults. Full data and protocol:
[`analysis/rejection_encoder_arch_factorial_s2051.json`](analysis/rejection_encoder_arch_factorial_s2051.json)
and [`analysis/rejection_encoder_arch_factorial_s2051_protocol.md`](analysis/rejection_encoder_arch_factorial_s2051_protocol.md).

### seed=2052：训练期 PU class-conditional rejection boundary

针对“未知样本进入已知支持边界”的重叠问题，预先固定 copied-pretrained
`shared_backbone`，只比较训练权重 `alpha_discovery_rejection_boundary=0`
与 `0.1`。使用新 semantic-hard seed=2052、同一 split-matched teacher、其余
student 配置与 4 epoch 预算、known prior `0.2` 的 mixed pool、PU risk、相同
detector 和 known-validation-only 95% coverage 校准。关闭 VOS、去相关、rejection
kNN/PU margin 和其他 boundary loss，不使用 pool 或 test 标签做逐样本训练决策。
配置审计确认训练配置除该 loss 权重、输出路径和结果元数据外一致；发现配置除
checkpoint/输出路径外一致。Treatment 的边界 loss 和对应梯度四个 epoch 均非零，
所以对比实际执行。

| seed 2052 | AUROC | FPR95 | OSCR | KS | unknown below known-q95 | test known acceptance | unknown rejection | known accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.79346 | 0.60083 | 0.59415 | 0.44067 | 76.725% | 93.667% | 27.500% | 70.300% |
| PU boundary 0.1 | **0.80065** | **0.58033** | **0.60037** | **0.45783** | **74.200%** | 94.750% | 26.775% | 70.200% |

Loss 对排序与重叠代理有小幅正向效果（AUROC `+0.00719`、FPR95 改善
`2.05 pp`、OSCR `+0.00622`、overlap 降 `2.525 pp`），已知总体准确率近似持平；
但校准工作点 unknown rejection 下降 `0.725 pp`，因此联合标准为混合结果，不能称为
有效解决核心问题，也不改默认、不在此测试 split 扫权重。已知 test acceptance
与 calibration acceptance 的差异反映泛化波动；calibration 两臂均为 `94.954%`。
下一步只值得在新独立 seed 上按原样复核固定 `0.1`，不做权重搜索；若排序信号仍
无法转化为工作点未知拒绝收益，则停止该 objective 方向，回查 semantic-near
hard-unknown 训练信号覆盖。完整记录：
[`analysis/rejection_boundary_train_s2052_20261020.md`](analysis/rejection_boundary_train_s2052_20261020.md)、
[`analysis/rejection_boundary_train_s2052.json`](analysis/rejection_boundary_train_s2052.json)。

## 2026-10-20：rejection encoder 初始化复核（semantic-hard seed=2050）

本轮围绕核心问题“已知/未知在 rejector 分数上的重叠”做初始化机制复核。修改前明确的唯一对比因素是：同一 rejection encoder 架构使用 `shared_backbone`（复制学生 backbone 的预训练初始化；复制发生在 student 训练开始前）还是 `random_backbone`（同架构随机初始化）；teacher、学生训练配置、数据划分、mixed discovery pool、损失权重、训练轮数、检测器以及 validation-only 的 95% known-coverage 校准全部固定。`alpha_rejection_decorrelation=0`，没有叠加 VOS、边界损失或新的后处理。

seed=2050 的完整结果如下：

| 初始化 | AUROC | FPR95 | OSCR | KS | unknown below known-q95 | 已知接受率 | 未知拒绝率 | 已知全体准确率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| shared backbone | 0.78795 | 0.63983 | 0.57330 | 0.42958 | 74.85% | 95.15% | 24.70% | 68.13% |
| random backbone | 0.75959 | 0.70850 | 0.55582 | 0.38492 | 77.68% | 93.27% | 27.20% | 68.65% |

shared 的预训练初始化使排序/分布指标一致改善：AUROC `+0.02836`、FPR95 `-0.06867`、OSCR `+0.01749`、KS `+0.04467`、重叠代理下降 `2.83` 个百分点。但该副本取自 student 训练前加载的预训练 backbone，并非训练后的 student 表征；不能解释成“已经对齐学生特征”。在固定校准工作点上，shared 的未知拒绝率反而低 `2.50` 个百分点，同时已知接受率高 `1.88` 个百分点，说明排序改善尚未稳定转化为开放集工作点收益，不能据此修改默认配置或宣称核心问题已解决。该结论也与 2048/2049 的同架构复核中 shared 在 AUROC/FPR95/KS/overlap 方向反复占优的信号一致，但不能排除预训练初始化之外的训练差异。

本轮有价值之处是定位了一个可解释的训练因素：rejector 初始化会影响共享表示空间中的可分性；但它还不能单独解决 hard/semantic-near unknown 的误接收。后续已完成同一 seed=2050 上的 `scratch_cnn` vs `shared_backbone` 对照。需要更正实验解释：两臂不只差初始化，`scratch_cnn` 是轻量三层 CNN，`shared_backbone` 是学生 ResNet-18 的副本，故架构/容量也不同。这是两种完整配置的比较，不能作为初始化的因果证据。shared 在该 split 的 AUROC/FPR95/OSCR/KS/overlap 及固定工作点未知拒绝率均较好，但已知测试接受率低 1.75 pp，且只有一个 split；不据此改默认。保留同架构 `shared_backbone` vs `random_backbone` 作为有效初始化对照。下一步优先评估是否值得做架构×初始化的分离式 factorial 新 split 复核；完整结果见 [`analysis/rejection_encoder_scratch_vs_shared_s2050_20261020.md`](analysis/rejection_encoder_scratch_vs_shared_s2050_20261020.md) 和 [`analysis/rejection_encoder_scratch_vs_shared_s2050_20261020.json`](analysis/rejection_encoder_scratch_vs_shared_s2050_20261020.json)。初始化复核报告仍见 [`analysis/rejection_encoder_init_s2050_s2050.md`](analysis/rejection_encoder_init_s2050_s2050.md) 与 [`analysis/rejection_encoder_init_s2050_s2050.json`](analysis/rejection_encoder_init_s2050_s2050.json)。

## 2026-10-18：边界 VOS + rejection BCE 配对复核——未获得稳定收益

为验证“困难边界虚拟未知上的 rejection-head BCE”是否真的改善核心的
已知/未知分数分离，在 seed=44 和 seed=123 分别做了配对对照。两臂均固定
CIFAR-100 semantic-isolated 60/40、4 epochs、nearest-class VOS、
`alpha_vos=0.01`、边界比例 25%、相同训练/数据协议、检测器和验证集
95% known-coverage 校准；唯一训练变量是 `alpha_vos_rejection`（0 vs 0.05）。
配置审计确认除损失权重、输出路径和随训练产生的最佳验证准确率元数据外，
其余训练参数相同；treatment 训练历史中 `vos_rejection` 非零，说明损失实际生效。

| seed | BCE | AUROC | FPR95 | OSCR | KS | unknown below known-q95 | known above unknown-q05 | 已知接受率 | 未知拒绝率 | 接受后已知准确率 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 44 | 关 | 0.89524 | 0.38033 | 0.65273 | 0.64292 | 0.54375 | 0.38033 | 93.92% | 51.45% | 72.64% |
| 44 | 0.05 | 0.90118 | 0.34583 | 0.65685 | 0.64700 | 0.51500 | 0.34583 | 94.92% | 49.08% | 72.36% |
| 123 | 关 | 0.89518 | 0.40750 | 0.64017 | 0.63950 | 0.50900 | 0.40750 | 95.18% | 48.20% | 71.00% |
| 123 | 0.05 | 0.89078 | 0.41417 | 0.63212 | 0.63025 | 0.53700 | 0.41417 | 95.73% | 42.75% | 70.40% |

seed=44 的排序与 overlap 有小幅改善，但 seed=123 反向，未知拒绝率在两个 seed
都下降（分别 −2.37、−5.45 个百分点）。因此这不是稳定有效的拒识改进，不能只
凭 seed=44 的 AUROC 或已知接受率得出正面结论。**不将该 BCE 设为默认，也不继续
对它扫权重。**保留 boundary VOS 与 rejection BCE 的区别：此前 boundary VOS
本身较有希望，但仍需独立复核；本次结果否定的是将 BCE 直接施加到合成虚拟未知上
能稳定帮助 rejector 的假设。接下来按未知细类及其最近已知类分析误接收，再设计
有可靠非测试监督依据的类条件拒识信号；所有实验仍联合考察排序、分数重叠和已知效用。

此前高风险伪未知筛选方向也仍判为无效：拒绝率提升主要来自误拒已知样本，而非分数
分离改善。 :codex-annotation{index="1"}

完整设计、逐 seed 差值和限制见
[`analysis/vos_boundary_rejection_matched_s44_s123_e4_20261018.md`](analysis/vos_boundary_rejection_matched_s44_s123_e4_20261018.md)。

### 配对实验后的误差邻域诊断（seed=123）

进一步复核了 control 与 BCE=0.05 treatment 的测试误差邻域。测试标签仅用于推理后的
描述性分组，没有参与训练、校准或方法选择。control 有 `2,072/4,000` 个未知样本被误接收
（51.80%），treatment 为 `2,290/4,000`（57.25%）；误接收样本的平均最近已知类 cosine
距离分别为 0.2090 和 0.2230。高误接收集中在 lamp、snake、clock、kangaroo 等少数未知类，
常见近邻包括 squirrel、shrew、rabbit、mouse、shark 等。也就是说，错误有局部类别/语义集中性，
但单纯更远的最近邻距离并没有对应更强拒识，不能据此直接把 kNN 距离加进默认检测分数。

这项诊断不挽救 rejection BCE：treatment 比 control 多误接收 218 个未知样本，与两 seed 配对
实验中未知拒绝率均下降的结论一致。下一步先在冻结 checkpoint 上，用**已知验证集**检查预测类
条件分数校准和局部支持量与已知误拒之间的关系；任何类别条件映射都要报告按类样本数、校准误差、
排名/重叠指标及已知效用，并与全局校准对照。验证通过后才值得设计训练期算法实验；不能按测试集
未知类别拟合阈值，也不能把测试集分组结果当作监督信号。详细统计、协议和限制见
[`analysis/vos_boundary_rejection_error_neighborhoods_s123_20261018.md`](analysis/vos_boundary_rejection_error_neighborhoods_s123_20261018.md)。

### 冻结模型的类条件阈值诊断（seed=123）

为检查类别间 rejector 分数尺度差异是否导致未知误接收，固定上述 BCE-off checkpoint、
`feature_rejector` 分数、数据划分与模型，只将全局阈值换成按预测已知类分别取已知验证分数
95 分位数的阈值（每类至少 5 个验证样本；不使用未知验证/测试标签校准）。这是校准策略诊断，
不是训练算法实验；阈值不改变分数排序，因此 AUROC 等排序指标应保持不变。

| 阈值策略 | AUROC | FPR95 | OSCR | 测试已知接受率 | 测试未知拒绝率 |
|---|---:|---:|---:|---:|---:|
| 全局 95% known-coverage（原配对基线） | 0.89518 | 0.40750 | 0.64017 | 95.18% | 48.20% |
| 按预测类条件 95 分位数 | 0.89518 | 0.40750 | 0.64017 | 88.45% | 49.65% |

类条件阈值只多拒绝 1.45 个百分点未知样本，却多误拒 6.73 个百分点已知样本；实际已知覆盖
也明显偏离名义 95%。因此它没有解决特征/分数重叠，不设为默认，也不继续用测试集选阈值或
调收缩系数。后续若要研究类条件校准，先在已知验证数据内部做独立校准/评估拆分和阈值稳定性
诊断；算法主线仍应回到能改善排序与分数重叠、同时维持已知效用的训练期方法。复现实验命令与
限制见 [`analysis/class_conditional_threshold_pilot_s123_20261011.md`](analysis/class_conditional_threshold_pilot_s123_20261011.md)
（历史阈值试验）以及本轮运行配置 `runs/vos_boundary_rejection_classcond_s123_e4_feature_rejector/`。

## 2026-10-18：候选筛选后的有效先验校正——实现正确，但未改善核心分离

上一轮审计发现：如果 kNN 边界损失只作用于候选筛选后的 mixed pool，直接使用原始已知先验可能使 PU 风险参考分布不匹配。因此新增可选开关 `--discovery-knn-selection-conditional`，按

`pi_selected = pi × P(S|known) / P(S|mixed)`

计算筛选后的有效先验，并对已知样本使用与 mixed pool 相同的单视图候选规则。该开关默认关闭，只在 mixed pool、candidate gating、`hard_nnpu/soft_nnpu`、kNN 边界损失开启且 cross-view gating 关闭时生效。训练日志新增 mixed/known selection rate 和 effective prior，合成数据审计恢复误差约为 `1.98e-7`，说明公式和 wiring 正确。

随后完成了 seed=44 的严格配对实验：CIFAR-100 semantic-isolated 60/40、4 epochs、mixed pool=5400、known prior=0.2、shared-boundary 候选空间、hard-NNPU、同一检测器和验证集 95% known-coverage 校准，唯一变量是该开关。

| 条件 | AUROC | FPR95 | OSCR | 已知接受率 | 未知拒绝率 | KS | unknown below known-q95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原始先验 | 0.90048 | 0.35550 | 0.65797 | 95.783% | 42.450% | 0.65717 | 53.600% |
| 筛选条件先验 | 0.89906 | 0.36317 | 0.65904 | 95.350% | 45.750% | 0.64725 | 51.325% |

有效先验确实恢复到 `0.2`，但 AUROC、FPR95、KS 没有改善；未知拒绝率上升伴随已知接受率下降，主要是工作点变化，而不是已知/未知分布真正分离。该方法不设为默认，也不再继续扫描先验或阈值。完整记录见 [`analysis/selection_conditional_pu_wiring_20261018.md`](analysis/selection_conditional_pu_wiring_20261018.md)，汇总见 [`analysis/selection_conditional_pu_s44_e4_summary.json`](analysis/selection_conditional_pu_s44_e4_summary.json)。

本轮还修复了实验汇总脚本在 Windows 下无法序列化 `Path` 的问题，并补充了报告字段映射，避免实验实际完成后因记录失败而被误判为未完成。当前核心问题仍是 semantic-near unknown 与已知类在共享表示和 rejector 分数上的重叠；下一步应停止调 PU 先验，转向直接的类条件拒识监督或针对 hard unknown 的表示几何约束，并继续用 AUROC、FPR95、OSCR、KS、overlap 和已知效用共同判断。

## 2026-10-18：困难边界虚拟未知（VOS）seed 复核——收益未复现

前面对 inter-class VOS 的审计表明，对所有已知样本生成虚拟未知可能扰动正常已知区域。因此本轮只使用已知分类 margin 最低的 25% 样本生成 nearest-class 虚拟未知，固定 `alpha_vos=0.01`、`alpha_vos_rejection=0`，与同脚本的 no-VOS control 配对。

| 条件 | AUROC | FPR95 | OSCR | 已知接受率 | 未知拒绝率 | KS | unknown below known-q95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| no VOS control | 0.89218 | 0.38883 | 0.65732 | 95.833% | 43.600% | 0.63058 | 53.325% |
| nearest-class + boundary 25% | **0.89919** | **0.36667** | **0.65976** | 94.133% | **52.850%** | **0.64617** | **52.800%** |

这次 AUROC、FPR95、OSCR、KS 和重叠代理均向好的方向移动，比“筛选条件先验校正”更有希望；但已知接受率下降 1.70 个百分点，仍不能只凭未知拒绝率上升判定解决核心问题。完整结果见 [`analysis/vos_boundary_fraction_control_s44_e4_20261018.md`](analysis/vos_boundary_fraction_control_s44_e4_20261018.md)。

同时修复了 VOS 的一个 wiring 问题：`vos_boundary_fraction` 原来只作用于 Energy VOS，若开启 `alpha_vos_rejection`，拒识头仍会对全部虚拟样本施加 unknown 监督。新增 `weighted_unknown_bce`，使两条分支使用相同边界 mask；默认 `alpha_vos_rejection=0`，因此不改变默认流程。对应测试验证了被屏蔽样本没有梯度。

随后在 seed=123 完成同协议复现（4 epochs、nearest-class VOS、boundary fraction=0.25、`alpha_vos=0.01`、`alpha_vos_rejection=0`，仅比较 no-VOS 与 boundary VOS）：

| seed | 条件 | AUROC | FPR95 | OSCR | 已知接受率 | 未知拒绝率 | KS | unknown below known-q95 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 123 | no VOS control | 0.90069 | 0.37983 | 0.64926 | 96.20% | 44.18% | 0.64883 | 49.65% |
| 123 | nearest-class + boundary 25% | 0.89193 | 0.40950 | 0.63662 | 96.08% | 43.08% | 0.63350 | 50.85% |

seed=123 中 treatment 相对 control 的 AUROC 下降 0.00876、FPR95 恶化 0.02967、OSCR 下降
0.01264、KS 下降 0.01533，未知拒绝率下降 1.10 个百分点。seed=44 的正向变化因此没有复现，
目前不把 boundary VOS 认定为稳定有效方法，不扩大 VOS 权重/比例搜索；它也不应与 BCE 叠加，
因为 rejection BCE 的双 seed 配对结果同样不稳定。接下来回到表示/拒识机制层：检查已知分类
margin 所选边界样本是否真对应 semantic-near unknown 的局部困难区域，以及 VOS 梯度对已知分类
边界和 rejector 分数的影响，再据此设计新的一因素训练试验。完整结果见
[`analysis/vos_boundary_vos_replication_s123_20261018.md`](analysis/vos_boundary_vos_replication_s123_20261018.md)。

### VOS source-gradient 配对实验（seed=44/123；方向未复现，停止此分支）

在梯度路径机制 smoke test 确认 detach 只切断虚拟特征构造路径之后，完成 seed=123 配对并对 seed=44 复核。两 seed 均固定相同 teacher/初始化协议、semantic-isolated 60/40 划分、nearest-class VOS、boundary 25%、`alpha_vos=0.01`、`alpha_vos_rejection=0`、mixed discovery pool、检测器与验证集 95% known-coverage 校准；唯一训练变量是是否让合成虚拟特征对源特征回传梯度。seed=123 的 detached → source-gradient：AUROC `0.88736→0.89541`、FPR95 `0.39533→0.41783`（变差）、OSCR `0.63657→0.64061`、KS `0.61783→0.63600`、unknown-below-known-q95 overlap `56.40%→47.80%`、已知接受率 `95.42%→95.77%`、未知拒绝率 `41.70%→46.80%`。seed=44 则 AUROC `0.89494→0.89261`、FPR95 `0.38033→0.37400`、OSCR `0.65610→0.65129`、KS `0.63742→0.63783`、unknown-below-known-q95 overlap `52.43%→53.58%`、已知接受率 `94.37%→95.07%`、未知拒绝率 `49.48%→46.20%`。排序、overlap 与工作点指标方向跨 seed 不一致，因此不构成可靠改进，核心分数重叠仍在。

梯度审计（每臂每 epoch 338 个 batch，跨 epoch 均值）在两 seed 都确认：detached 的 VOS 总 encoder 梯度约 `0.217–0.219`，虚拟特征构造路径为 `0`；source-gradient 的总量约 `0.209`，新增虚拟路径约 `0.286`，两路径 cosine 约 `0.66`。source-gradient 新增路径与真实已知 logits 分支存在较强部分抵消；`alpha_vos_rejection=0` 时 rejector 梯度为 `0`。机制稳定存在，但检测收益不稳定。**不改变默认 detach，停止该 source-gradient VOS 分支，不做权重扫描或与 rejection BCE 组合。**下一步回到真实 hard unknown 的类别级错误结构和训练协议可学习信号，不再把合成边界点当作主要突破口。

实验过程中发现短跑 driver 曾继承源配置中的绝对 checkpoint 输出路径，导致覆盖 seed-123 VOS treatment checkpoint；该 1-epoch/512 样本产物未用作性能证据。随后修正输出隔离，并在独立目录完成完整配对和 seed-44 复核。旧的 discovery 指标记录仍是历史结果，但原 checkpoint 文件需要重生成后才能做 checkpoint 级复分析。梯度机制 smoke-test 脚本为 [`scripts/run_vos_gradient_path_audit.py`](scripts/run_vos_gradient_path_audit.py)，完整配对脚本为 [`scripts/run_vos_source_gradient_compare.py`](scripts/run_vos_source_gradient_compare.py)；协议、逐 seed 结果、限制及事故说明见 [`analysis/vos_source_gradient_compare_s123_e4_20261018.md`](analysis/vos_source_gradient_compare_s123_e4_20261018.md)。

### VOS 梯度路径核查（2026-10-18；机制审计，非性能实验）

复查实现后确认，`detach_source=True` 只切断“虚拟特征由真实特征合成”这一条反向路径，并不会让 VOS 完全绕开 encoder：Energy margin 仍以真实已知样本 logits 作为一侧，因此 `loss_vos` 仍能经已知 logits 更新 encoder 和 classifier。此前将该项概括为“只训练分类头”不准确，现已补上训练期分模块梯度审计：记录实际加权 VOS 对 encoder、分类头的梯度范数；另以 detach 的已知 logits 单独记录虚拟特征构造路径梯度；若启用 `alpha_vos_rejection`，也单独审计 rejection 分支梯度。`alpha_vos_rejection=0` 时该拒识头项应为零。

新增确定性单元测试验证：source detach 默认确实消除虚拟构造路径的特征梯度，但完整 energy-margin 仍保留真实已知分支梯度；开启 source-gradient 时虚拟构造路径重新连通。测试通过（`224 passed`，`git diff --check` 通过）。这只是计算图机制核实，没有新训练、没有新性能数据，因此不据此声称 VOS 有效；seed=44/123 的结论仍是收益未稳定复现。下一步如再评估 VOS，先用 `--audit-loss-gradients` 在训练 batch 上查看各路径梯度范数及相对主任务的尺度，再决定是否值得做 detach/source-gradient 配对训练；对比中除梯度开关外固定训练 seed、初始化、数据与校准协议，并联合检查 AUROC、FPR95、OSCR、overlap、固定覆盖拒绝率和已知效用。

## 2026-10-17：support score 与候选池审计补充

在严格 PU-kNN wiring 复核之后，又对同一个 seed=44 学生 checkpoint 做了两项不重训审计：

1. 固定数据划分、混合池、验证集 95% known-coverage 校准和 checkpoint，只切换最终检测分数；当前 `feature_rejector` 的 AUROC 为 `0.9008`，直接 `known_support` 为 `0.7717`，`known_conformal` 为 `0.7161`。这说明简单支持半径或共形支持分数不能替代当前 mixed-pool nnPU rejector，不能把它们作为核心问题的解决方案。
2. 审计 5,400 样本混合发现池的候选质量。当前 `entropy_uncertainty` 候选池已知污染约 `4.96%`、未知纯度 `95.04%`、未知召回 `29.70%`；`distance_consensus` 的纯度最高约 `96.59%`，但未知召回仅 `30.19%`。因此候选池不是“已知污染严重”，反复更换候选 gate 预计不能单独解决分布重叠。

本轮新增报告见 [`analysis/support_score_and_candidate_audit_s44_20261017.md`](analysis/support_score_and_candidate_audit_s44_20261017.md)，审计脚本见 [`scripts/audit_discovery_candidate_pool.py`](scripts/audit_discovery_candidate_pool.py)。`train.py` 现在会把 support radius 的类数、分位数及半径统计写入 `calibration_report.json`，仅用于诊断，不改变默认训练或检测结果。

另外，按预测已知类分别校准 95% 阈值后，未知拒绝率仅由 `47.08%` 提高到 `48.53%`，但已知接受率降至 `87.95%`，AUROC 不变；这进一步说明不能继续把核心问题归因于全局阈值或简单 calibration。

按未知细类的事后统计显示，`clock`、`lamp`、`beaver`、`porcupine`、`possum` 等类别拒绝率仅约 `16%–25%`，失败集中在少数 hard/semantic-near unknown，而不是所有未知类均匀失败。后续算法实验必须增加逐未知类指标和 accepted-unknown 的最近已知类统计。

当前下一步应转向：按未知细类统计拒绝率，定位最容易被接受的 semantic-near unknown；再针对这些样本设计表示学习/类条件边界改动，并用固定验证协议做配对实验。不要把本轮 support score 或候选 gate 审计误写成算法效果。

## 2026-10-17：PU-kNN 边界损失严格 wiring 复核

本轮先审计上一轮实验的 wiring，再进行严格配对复核。原实验配置同时启用了 `alpha_discovery_rejection_boundary=0.1`，因此不能把结果归因于 pure/hard-NNPU kNN 风险形式。本轮修正脚本，显式关闭独立 rejection boundary 和 rejection-kNN boundary，只保留 `alpha_discovery_knn_boundary=0.1`。比较因素仍只有 `discovery_knn_risk=pure` 与 `hard_nnpu`；两臂固定 seed=44、CIFAR-100 semantic-isolated 60/40、4 epochs、混合池 5,400（已知先验 0.2）、共享边界候选空间、同一检测器和验证集 95% known-coverage 校准。

严格复核已完成，报告目录为 `runs/knn_pu_boundary_strict_s44_e4_pure_discover/` 和 `runs/knn_pu_boundary_strict_s44_e4_hard_nnpu_discover/`。

| seed | kNN risk | AUROC | FPR95 | OSCR | 已知接受率 | 未知拒绝率 | KS | unknown below known-q95 | 接受后已知准确率 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 44 | pure | 0.90078 | 0.36233 | 0.65830 | 95.63% | 47.08% | 0.64942 | 50.75% | 72.34% |
| 44 | hard_nnpu | 0.89380 | 0.38633 | 0.66304 | 94.33% | 51.65% | 0.63392 | 51.05% | 73.96% |

`hard_nnpu` 的未知拒绝率提高 4.58 个百分点，但已知接受率下降 1.30 个百分点；同时 AUROC、FPR95、KS 变差，overlap 也略变差，只有 OSCR 和接受后已知准确率上升。因此这不是稳定的分布分离改进，更像是工作点与选择性分类效用的 trade-off。训练日志还显示 hard-NNPU 的 `discovery_knn_boundary` 末轮约为 `0.000405`，而 pure 为 `0.023561`，说明硬截断使该项大部分时间几乎没有有效梯度；不能把更高拒绝率解释为更强的 kNN 边界学习。

代码修改位于 `novel_discovery/losses.py`、`novel_discovery/pipeline.py`、`train.py`、`tests/test_core_behaviors.py` 和 `scripts/run_knn_pu_boundary_control.py`。严格复核脚本现在会在训练和 discover 配置中显式记录四个 boundary 权重，避免历史配置污染。单元测试结果为 `206 passed`。

本轮结论：`hard_nnpu` 暂不设为默认，也不补第二个 seed 来放大一个已出现负向排序信号的方法。下一步优先审计 support radius、候选池的已知污染率/未知召回率，以及 semantic-near unknown 的误接收；若继续研究 PU-kNN，应先改进风险项的梯度有效性并用验证集预注册选择规则，而不是继续调阈值或叠加 gating。

核心判据仍是已知/未知特征与分数分布是否真正分开，而非拒绝率单项升高；当前尚无证据表明本轮 PU-kNN 改善了该问题。

## 2026-10-16：支持集上限修复（已进入默认配置）

上一轮 paired 实验发现，feature rejector 的已知支持最多使用 5,000 个样本时，类条件 support 覆盖不足会加重已知/未知分数重叠。本轮固定 student checkpoint、CIFAR-100 semantic-isolated 60/40、mixed pool=5400、`nu_corrected`、`support_augmented`、linear nnPU、MC=4 和 95% known-coverage 校准，只比较分层 5,000 样本与全部支持样本：

| seed | support | AUROC | FPR95 | OSCR | 已知接受率 | 未知拒绝率 | KS | unknown below known q95 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 44 | stratified 5000 → all | 0.88389 → **0.90342** | 0.4027 → **0.3590** | 0.65048 → 0.66667 | 93.28% → **95.37%** | 50.15% → 49.48% | 0.6098 → **0.6512** | 56.35% → **48.40%** |
| 123 | stratified 5000 → all | 0.88964 → **0.90315** | 0.4070 → **0.3812** | 0.63537 → 0.64405 | 96.65% → 95.72% | 39.40% → **50.05%** | 0.6279 → **0.6571** | 51.88% → **45.95%** |

两组 seed 都支持“使用全部已知支持样本”这一修复：排序分离、KS、重叠代理和未知拒绝率整体改善，说明这不是简单阈值调整，而是修复了 rejector 支持集覆盖不足。它仍不能说明共享表征已经完全解决重叠问题，OSCR 和已知分类效用仍需持续监控。因此 `train.py` 的 `--rejector-max-samples` 默认值已从 `5000` 改为 `0`（使用全部可用样本）；显式设置正数仍可复现旧实验或进行容量消融。完整协议与原始结果见 [`analysis/nnpu_support_size_control_20261016.md`](analysis/nnpu_support_size_control_20261016.md)，复现实验见 [`scripts/run_nnpu_support_size_control.py`](scripts/run_nnpu_support_size_control.py)。

同时完成了支持规模参数的 wiring 审计：`hard`、`soft_pu` 和 `nnpu` 三种 rejector 都统一使用 `0/None=全部支持`，并且 hard 分支现在会真正接收 `--rejector-max-samples`；此前 hard 分支忽略了该命令行参数，可能造成实验协议误判。

## 2026-10-16：类条件 support 距离不是充分检测器

为确认 full-support 的收益是否只是来自原型/支持集距离，本轮在同一 student checkpoint、同一 CIFAR-100 semantic-isolated 60/40、同一 mixed pool、同一 95% known-coverage 校准下，将最终分数改为只使用已知类条件 support 距离：

| detector | AUROC | FPR95 | OSCR | 已知接受率 | 未知拒绝率 | KS | unknown below known q95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| full-support `support_augmented` nnPU | 0.90342 | 0.3590 | 0.66667 | 95.37% | 49.48% | 0.6512 | 48.40% |
| known-only class support | 0.76023 | 0.6763 | 0.58271 | 93.82% | 23.23% | 0.3876 | 79.45% |

结论是：类条件 support 距离单独不能解决重叠问题；当前有效因素是 mixed-pool nnPU 的学习，而 `known_support_score` 更适合作为 rejector 输入或诊断量，不应替代最终检测器。完整记录见 [`analysis/known_support_vs_nnpu_s44_20261016.md`](analysis/known_support_vs_nnpu_s44_20261016.md)。下一步固定 full-support、`nu_corrected` 和其他协议，只测试 `rejection_balanced_support_augmented`，检查高维 logit 块是否造成尺度/维度捷径。

## 2026-10-16：平衡高维 logit 特征的复核

为检查 rejector 是否被 60 维分类 logits 的尺度或维度主导，本轮只将 `support_augmented` 换成已有的 `rejection_balanced_support_augmented`，对 logits 逐样本归一化；full-support、`nu_corrected`、linear nnPU、student checkpoint、mixed pool、MC=4 和 95% known-coverage 校准全部固定：

| seed | feature mode | AUROC | FPR95 | OSCR | 已知接受率 | 未知拒绝率 | KS | unknown below known q95 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 44 | support → balanced | 0.90342 → **0.90863** | 0.3590 → **0.3318** | 0.66667 → **0.67036** | 95.37% → **96.37%** | 49.48% → 42.40% | 0.6512 → **0.6685** | 48.40% → 49.75% |
| 123 | support → balanced | 0.90315 → **0.90582** | 0.3812 → **0.3488** | 0.64405 → **0.64791** | 95.72% → 94.90% | 50.05% → **52.03%** | 0.6571 → **0.6636** | 45.95% → 48.13% |

AUROC、FPR95、OSCR 和 KS 在两个 seed 都改善，说明特征尺度确实影响 rejector；但 overlap 代理在两个 seed 都变差，且 seed=44 的工作点未知拒绝率下降。因此暂不修改默认 feature mode，只保留该模式作为候选消融，避免把排序指标改善误写为核心重叠问题已经解决。完整记录见 [`analysis/nnpu_balanced_support_control_20261016.md`](analysis/nnpu_balanced_support_control_20261016.md)。

## 2026-10-16：已知支持分层抽样（历史候选，优先级已被 full-support 复核覆盖）

在 nnPU rejector 的已知支持最多抽取 5,000 个样本时，随机抽样可能使不同已知类的支持数量不均，进而加重类条件 support 覆盖不一致。本轮只打开已有的 `--rejector-stratified-known`，其余固定为 `nu_corrected`、`support_augmented`、linear nnPU、同一 mixed pool、同一 student checkpoint、MC=4 和验证集 95% known-coverage 校准。

| seed | 抽样 | AUROC | FPR95 | OSCR | 已知接受率 | 未知拒绝率 | KS | unknown below known q95 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 44 | random → stratified | 0.88225 → 0.88389 | 0.4070 → 0.4027 | 0.64918 → 0.65048 | 95.15% → 93.28% | 42.40% → 50.15% | 0.6046 → 0.6098 | 56.73% → 56.35% |
| 123 | random → stratified | 0.88326 → 0.88964 | 0.4362 → 0.4070 | 0.62922 → 0.63537 | 96.37% → 96.65% | 40.18% → 39.40% | 0.6038 → 0.6279 | 52.45% → 51.88% |

两 seed 的排序与分布分离指标均同向改善，说明该方向可能确实减少了已知支持集合的类偏差；但 seed=44 的已知接受率下降约 1.9 个百分点，seed=123 的未知拒绝率略降，因此当时没有直接设为无条件默认。随后完成的 full-support paired 复核在两个 seed 上进一步改善 AUROC、FPR95、KS 和重叠代理，因此当前优先使用全部支持样本，分层 5,000 仅保留为历史 ablation。详细记录见 [`analysis/nnpu_stratified_support_control_20261016.md`](analysis/nnpu_stratified_support_control_20261016.md)，复现实验见 [`scripts/run_nnpu_stratified_support_control.py`](scripts/run_nnpu_stratified_support_control.py)。

## 2026-10-16：nnPU 风险归一化审计（两 seed，结论为候选而非默认）

本轮先核对了 feature rejector 的 nnPU 风险实现，再做严格 paired control。修正内容是去掉历史实现中对 mixed-pool 正类风险的额外 `1/(1-已知先验)` 缩放；已知样本仍作为可靠负类，mixed pool 仍作为未标注样本，不能把这次修正误写成交换类别标签。新增 `nnpu_binary_risk` 公共函数、公式单元测试和复现实验脚本 [`scripts/run_nnpu_formula_control.py`](scripts/run_nnpu_formula_control.py)。

固定学生 checkpoint、CIFAR-100 semantic-isolated 60/40、mixed pool=5400、已知先验=0.2、`support_augmented`、linear rejector、MC=4 和验证集 95% known-coverage 校准，仅比较 `legacy` 与 `nu_corrected`：

| seed | risk | AUROC | FPR95 | OSCR | 已知接受率 | 未知拒绝率 | KS | unknown below known q95 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 44 | legacy → nu_corrected | 0.89385 → 0.89999 | 0.3720 → 0.3578 | 0.65765 → 0.66143 | 95.18% → 94.98% | 46.43% → 47.48% | 0.6283 → 0.6445 | 52.88% → 52.53% |
| 123 | legacy → nu_corrected | 0.88511 → 0.88326 | 0.4543 → 0.4362 | 0.63460 → 0.62922 | 96.13% → 96.37% | 42.60% → 40.18% | 0.6145 → 0.6038 | 52.18% → 52.45% |

结论：公式修正是有效的代码和目标审计，seed=44 的整体分离指标有改善，但 seed=123 的方向不一致。因此 `nu_corrected` 暂时作为明确的可复现实验选项保留，不能单独设为“已经解决核心重叠问题”的默认方案，也不应继续只调这个缩放项。详细公式、协议、结果和限制见 [`analysis/nnpu_formula_control_20261016.md`](analysis/nnpu_formula_control_20261016.md)。下一步优先检查 mixed pool 中已知 support 的类均衡与覆盖，而不是继续做阈值扫描。

## 2026-10-15：soft-NNPU treatment 已完成与判断

上轮中断的 `soft_nnpu` treatment 已在严格同协议下补完：服务器、数据划分、教师和学生、混合池、已知先验、4 epochs、检测器和校准方式均保持一致，唯一算法变量是 `hard_nnpu -> soft_nnpu`，边界权重为 `0.1`。训练和 discover 均已完成，完整审计见 [`analysis/rejection_boundary_soft_nnpu_audit_s44_20261015.md`](analysis/rejection_boundary_soft_nnpu_audit_s44_20261015.md)。

soft-NNPU 相对 baseline 的排序指标小幅改善：AUROC `0.8959 -> 0.9000`，FPR95 `0.3667 -> 0.3578`，OSCR `0.6534 -> 0.6614`，已知准确率 `0.7088 -> 0.7155`；但报告阈值下未知拒绝率从 `0.5100` 降至 `0.4748`。严格 95% 已知覆盖率下，paired bootstrap 的 AUROC 差异 CI 为 `[-0.00043,+0.00857]`，未知拒绝率差异 CI 为 `[-3.15,+4.35]` 个百分点，因此不足以支持稳定的总体改进。结论：实现和 wiring 正确，但 soft-NNPU 不能作为已解决核心重叠问题的证据，默认仍保持 `hard_nnpu`，停止继续扫描 risk form。

下一步回到共享 encoder 的类条件 support 几何：先用已知标签估计类内半径和边界，再只用高纯度未知候选施加局部边界约束；每次只改一个损失项，并同时检查 AUROC、FPR95、OSCR、KS、overlap、已知效用和固定覆盖率拒绝率。

## 2026-10-14：soft-NNPU rejection-boundary 复核已暂停

### 本次目的与唯一变化

此前的 PU rejection-boundary loss 使用 `hard_nnpu`：当混合池校正后的风险为负时，直接用 `clamp_min(0)` 截断，可能使部分 batch 的边界损失没有有效梯度。本次只准备比较同一 PU 边界损失的两种风险形式：

- `hard_nnpu`：非负风险硬截断，当前默认行为；
- `soft_nnpu`：用 softplus 平滑硬截断，保留较小的连续梯度。

实验脚本 [`scripts/run_rejection_boundary_epoch_control.py`](scripts/run_rejection_boundary_epoch_control.py) 新增了 `--risk-mode` 参数。除该参数外，计划固定 seed=44、CIFAR-100 semantic-isolated 60/40、相同 teacher、mixed discovery pool、known prior、4 epochs、boundary weight=0.1、相同 rejection 表征、检测器和验证校准协议。测试标签不参与训练、阈值或模型选择。

### 当前状态与可用结论

本轮在 soft-NNPU treatment 完成前被暂停：脚本只重新生成了一个 soft-NNPU 协议下的 baseline，目录为
`runs/rejection_boundary_epoch_control_s44_e4_soft_nnpu_audit_baseline/`；该 baseline 不是新的算法处理组，不能与历史 hard-NNPU 结果直接拼接，也没有产生 soft-versus-hard 的有效实验结论。未完成的 treatment 运行目录和中间 checkpoint 仅作为中止记录保留，不能用于报告或调参。

因此截至今日：

1. 没有证据表明 `soft_nnpu` 比 `hard_nnpu` 更好；默认仍保持 `hard_nnpu`。
2. 没有修改训练主流程的默认配置，也没有根据未完成实验修改 boundary 权重、阈值或 checkpoint 选择。
3. 现有最可靠的方向仍是：PU boundary loss 在严格 4-epoch、两个 seed 上改善了 AUROC/FPR95/KS 和重叠代理，但 5-epoch 延长实验未稳定复现，未知拒绝率的跨 seed 置信区间仍不稳定。因此它是候选消融，不是已经解决核心问题的方法。
4. 核心问题仍是已知/未知表征和分数分布重叠；单独提高拒绝率不能证明问题解决，必须同时观察 AUROC、FPR95、OSCR、已知准确率/接受率、KS 和 overlap。

下一次继续实验时，应先补齐同协议的 soft-NNPU treatment，并与同一 soft 协议下的 baseline 比较；如果 soft 只提高未知拒绝率而损害 AUROC、FPR95、OSCR、KS 或已知效用，就停止该方向。若实验未补齐，不应把本节写成 soft-NNPU 的正面或负面算法结果。

本次代码检查：实验脚本已通过 Python 语法检查；未改变默认训练行为。此前完整测试结果为 `236 passed`，当前新增参数只位于实验脚本，主程序默认参数仍保持兼容。

## 2026-10-13：边界损失停止调度控制实验

为检查 4 epoch 的边界损失收益是否因 5 epoch 后期继续优化而退化，新增
`--discovery-rejection-boundary-stop-epoch`，并比较了 seed=44、5 epoch 下的
baseline 与“前 4 轮使用 `alpha=0.05`、第 5 轮关闭”的版本。调度实际生效，
训练历史记录的权重为 `1,1,1,1,0`，但结果没有改善：AUROC
`0.9051→0.9024`、FPR95 `0.3395→0.3565`、OSCR `0.6649→0.6604`、已知准确率
`0.7152→0.7105`。未知拒绝率虽为 `0.5408→0.5495`，但 KS 和分布重叠代理变差，
因此不能把该调度作为默认方法，也不能把拒绝率的单点上升解读为核心问题已解决。
完整记录见 [`analysis/rejection_boundary_stop_schedule_20261013.md`](analysis/rejection_boundary_stop_schedule_20261013.md)。

本次负结果进一步说明，下一步应优先检查开放验证集上的 checkpoint 选择：当前训练
可以建立 open validation，但历史协议主要按已知准确率保存模型。应在不使用测试标签的
前提下，对比 `known_acc`、`open_auroc` 和 `open_ks` 选择规则，再决定边界损失是否
值得继续深入；暂不继续堆叠新的分数融合或阈值调整。

## 2026-10-13：PU rejection-boundary loss 的公平复核

此前 boundary-loss pilot 的两组 checkpoint 轮数不同，不能直接把差异归因于方法。本轮重新固定两组均训练 4 个 epoch，seed=123 和 seed=44 分别使用相同的数据划分、teacher、mixed discovery pool、known prior、MC 和验证/校准协议；处理组唯一新增 `alpha_discovery_rejection_boundary=0.1`，测试标签只用于事后指标和 paired bootstrap。

- seed=123：AUROC `0.8833→0.8910`，FPR95 `0.4362→0.4127`，OSCR `0.6292→0.6392`，已知准确率 `0.6938→0.6992`，KS `0.6038→0.6263`，重叠代理 `0.5245→0.5135`。
- seed=44：AUROC `0.8822→0.8982`，FPR95 `0.4070→0.3797`，OSCR `0.6492→0.6576`，已知准确率 `0.7150→0.7112`，KS `0.6046→0.6493`，重叠代理 `0.5673→0.5320`。
- 配对 bootstrap 的 AUROC 差异 CI 分别为 `[+0.00311,+0.01259]` 和 `[+0.01114,+0.02084]`；固定精确 95% 已知覆盖率下的未知拒绝率差异 CI 分别为 `[-2.05,+4.30]` 和 `[+0.57,+6.45]` 个百分点。

这次是目前最有希望的训练期改动之一：两个 seed 的 AUROC、FPR95、KS 和重叠代理都同向改善，说明它不只是调整阈值。但 seed=123 的拒绝率区间仍跨 0，不能宣称已经稳定解决核心问题，也不能立即把它写成默认方法。实现的是混合池 PU 边界损失：用已知先验校正混合池风险，并在独立 rejection 表征上约束未知样本远离类条件已知 support 边界。下一步只做预先固定的权重敏感性 `0.05/0.2`，随后再考虑更长训练和多 seed；暂不叠加新的分数融合或用测试集调阈值。完整记录见 [`analysis/rejection_boundary_epoch_control_20261013.md`](analysis/rejection_boundary_epoch_control_20261013.md)。

### boundary 权重敏感性补充

为检查 `0.1` 是否只是偶然工作点，在相同 4-epoch 协议下又测试了 `0.05` 和 `0.2`。seed=44 上，`0.05` 的 AUROC 为 `0.9007`、FPR95 为 `0.3552`、OSCR 为 `0.6638`；相对同 seed baseline 的 paired bootstrap AUROC 差异为 `+0.01846`，95% CI `[+0.01413,+0.02310]`，固定 95% known coverage 下未知拒绝率差异为 `+3.77` 个百分点，CI `[+0.63,+6.80]`。`0.2` 仍有正向信号，但 AUROC 差异为 `+0.01318`，低于 `0.05`。

seed=123 的 `0.05` 复核 AUROC 为 `0.8918`、FPR95 为 `0.4063`、OSCR 为 `0.6395`；paired bootstrap AUROC 差异为 `+0.00859`，95% CI `[+0.00344,+0.01415]`，但未知拒绝率差异 CI `[-2.87,+3.83]` 个百分点仍跨 0。因此当前结论是：`0.05` 是值得进一步研究的候选范围，且比 `0.1/0.2` 更有希望；但这些权重是用测试结果做事后比较，不能直接据此改生产默认值。下一步应在 open validation 上预先固定权重选择，或增加新的 seed 后再决定默认设置。对照产物见 `analysis/rejection_boundary_weight_s44_w005_vs_base_20261013.json`、`analysis/rejection_boundary_weight_s44_w02_vs_base_20261013.json` 和 `analysis/rejection_boundary_weight_s123_w005_vs_base_20261013.json`。

随后在 seed=44 上把 baseline 和 `boundary=0.05` 同时延长到 5 epochs，检查短训练收益是否能保持。结果为：AUROC `0.8995→0.8970`，FPR95 `0.3832→0.3740`，OSCR `0.6558→0.6628`，已知准确率 `0.7095→0.7175`；固定精确 95% known coverage 的未知拒绝率 `49.50%→48.50%`，AUROC 配对 bootstrap CI `[-0.00653,+0.00142]`，拒绝率差异 CI `[-3.73,+1.80]` 个百分点。结论是该损失存在训练预算敏感性：4 epoch 的 AUROC 正向信号不能直接推广到 5 epoch。它继续保留为候选消融，不修改默认配置；后续必须使用验证集预先选定权重和 checkpoint，并增加 seed，不能根据测试集结果继续挑选 epoch 或权重。详见 [`analysis/rejection_boundary_epoch_control_s44_e5_20261013.md`](analysis/rejection_boundary_epoch_control_s44_e5_20261013.md)。

## 2026-10-13：rejection detector 后续复核结论

本日围绕“已知/未知特征与分数重叠”继续做了三组严格对照：外部 CIFAR-10 uniform OE、rejector 与 kNN/原型分数融合、线性 nnPU 与 MLP nnPU。所有比较固定 seed=123、学生 checkpoint、CIFAR-100 semantic-isolated 60/40、mixed pool、known prior、MC=4、open validation 和 95% known-coverage 校准；测试标签只用于事后指标和 paired bootstrap。

- uniform OE 的 AUROC `0.87986→0.88071`、FPR95 `0.43817→0.43467`，但 OSCR `0.58793→0.57784`、已知准确率 `0.63833→0.62667`、KS/overlap 变差；配对 bootstrap 不支持稳定收益，保留为关闭状态消融。
- kNN+rejector 的 `w=0.75` 在普通报告中达到 AUROC `0.88064`、FPR95 `0.41733`、OSCR `0.59619`，但严格精确 95% 已知覆盖率下未知拒绝率比 rejector-only 低 `2.40` 个百分点，AUROC CI 跨 0；这是校准/工作点变化，不进入默认流程。
- MLP nnPU 的 AUROC `0.87249`、FPR95 `0.50533`，均不如 linear nnPU 的 `0.87986/0.43817`，停止增加 rejector 容量。

详细数据和判断见 [`analysis/rejection_detector_followup_20261013.md`](analysis/rejection_detector_followup_20261013.md)。该段是历史候选结论；结合 2026-10-24 的独立表征机制复核，当前不再把 independent rejection representation 作为默认或优先候选，后续只有在先解决有效秩/训练利用问题后才重新考虑。其余训练目标仍应继续同时报告 AUROC、FPR95、OSCR、已知效用、KS 和 overlap。

本轮代码检查：`python -m pytest -q` 为 `228 passed`，`compileall` 和 `git diff --check` 均通过。融合脚本初次运行曾因漏传 `--knn-ood` 暴露配置错误，已修正并重新运行；该失败不是算法结果，脚本现已通过语法检查。

补充的类别级诊断发现，未知类难度并不均匀：在 seed=123 rejection baseline 上，单个未知类的拒绝率约为 `12%--71%`，同时部分已知类也有较高误拒率。这支持下一步从类条件 support / 局部边界角度改善表征，而不是继续做全局阈值或全局 OE 调整。诊断时已确认开放集字段 `true_label=-1` 代表所有未知样本，真实类别必须读取 `raw_labels`；脚本和结果见 [`scripts/analyze_class_overlap.py`](scripts/analyze_class_overlap.py) 与 [`analysis/class_overlap_rejection_s123_20261013.json`](analysis/class_overlap_rejection_s123_20261013.json)。该诊断只用于事后分析，不参与训练或调参。

# 2026-10-13：uncertainty score 融合权重的配对复核

本轮固定学生 checkpoint、CIFAR-100 semantic-isolated 60/40 测试协议、kNN 特征库、MC=4 和验证拆分，仅比较检测分数中 head uncertainty 修正权重 `0.25 / 0.50 / 0.75`。seed 44、123 各自使用完整测试集；测试标签只用于事后指标与配对 bootstrap，不参与阈值或权重选择。

结果不支持改动默认权重：0.25 在 seed 123 的 AUROC 仅增加 `0.00054`（配对 95% CI `[-0.00039, +0.00151]`），在 seed 44 则降低 `0.00141`（CI `[-0.00226, -0.00056]`）。0.75 的 AUROC 在两个 seed 都下降；固定精确 95% 已知覆盖率下的未知拒绝率差异，四个比较的 bootstrap 区间均跨 0。部分设置下拒绝率上升不等于分布分离改善，完整指标也显示 AUROC、FPR95、OSCR、KS 与重叠率并未一致变好。**保留当前默认权重 0.50，不宣称核心问题得到解决。**

详细对照条件、六组完整测试指标、bootstrap 解释及后续方向见 [`analysis/uncertainty_score_weight_recheck_20261013.md`](analysis/uncertainty_score_weight_recheck_20261013.md)。本轮是检测器分数诊断，不改训练程序和默认算法；下一步应优先验证训练阶段对共享表征几何的改变，并继续采用新 seed、预先固定的验证协议，避免用测试集调参。

## 2026-10-12：开放验证集选 checkpoint 的严格同分数复核

本轮验证“按 open-validation AUROC 选择学生 checkpoint”是否能改善未知检测。此前一次快速比较把 `max_softmax` 选模与 kNN 最终检测混在一起，不能用于判断该方法；该比较已作废。本轮固定 CIFAR-100 semantic-hard 60/40、seed=44、ResNet-34/18、完整已知训练划分、验证集 300、发现池 1200、测试集 1000、2 epochs、`open_val_ratio=0.2`、95% 已知覆盖率阈值和跳过聚类，只比较 checkpoint 选择规则，并让选模与最终测试都使用同一个 `max_softmax` 分数。

| 选择规则 | 选中 epoch | AUROC | AUPR | FPR95 | OSCR | 已知全体准确率 | 已知接受率 | 未知拒绝率 | KS | 未知低于已知 q95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| open-val AUROC | 1 | 0.5351 | 0.4515 | 0.9350 | 0.1267 | 0.1829 | 0.9504 | 0.0530 | 0.0847 | 93.98% |
| known-val accuracy | 2 | 0.5447 | 0.4426 | 0.8752 | 0.2344 | 0.3128 | 0.9368 | 0.0723 | 0.1003 | 93.73% |

在这组严格配对实验中，known-accuracy checkpoint 在 AUROC、FPR95、OSCR、已知分类准确率、未知拒绝率和 KS 上都更好。因此开放验证集选模没有显示收益，不能作为解决“已知/未知特征与分数重叠”的算法方案；默认仍保留 `known_acc`。`open_auroc`/`open_ks` 只保留作冻结检测器后的诊断工具，并且必须同时报告已知性能保护指标。详细记录见 [`analysis/checkpoint_selection_openval_matched_s44_20261012.md`](analysis/checkpoint_selection_openval_matched_s44_20261012.md)。

随后在同一个 known-accuracy checkpoint 上比较距离型分数，固定测试集、阈值协议和 95% 已知覆盖率，只把 `max_softmax` 换成 `normalized_entropy_mahalanobis_diag`。Mahalanobis 结果为 AUROC `0.5424`、FPR95 `0.9214`、OSCR `0.2149`、已知接受率 `95.56%`、未知拒绝率 `4.34%`、KS `0.0753`；`max_softmax` 对照为 AUROC `0.5447`、FPR95 `0.8752`、OSCR `0.2344`、已知接受率 `93.68%`、未知拒绝率 `7.23%`、KS `0.1003`。因此当前表示空间下距离分数没有解决重叠，暂不继续堆叠检测器，后续优先回到直接改善共享 encoder 几何的训练目标。详细记录见 [`analysis/mahalanobis_vs_msp_same_checkpoint_s44_20261012.md`](analysis/mahalanobis_vs_msp_same_checkpoint_s44_20261012.md)。

## 2026-10-12：共享 encoder 的 nnPU 梯度机制审计（seed 44，5 epochs）

为避免继续盲目增大 mixed-pool uncertainty nnPU 权重，本轮先审计它是否真的给共享学生 encoder 提供了足够、方向稳定的更新信号。实验固定 CIFAR-100 semantic-isolated 60/40 划分、seed=44、CIFAR transform、预训练 ResNet-34/18、完整数据、5 epochs、matched mixed pool=5400、known prior=0.2、`nu_corrected` nnPU、系数 0.1，以及原有 CE/KD/feature KD/prototype/SupCon；唯一新增 `--audit-loss-gradients`，不改变优化更新。

每个 epoch 记录 raw loss 对共享 encoder 的梯度范数和余弦方向。nnPU 的实际有效范数需要再乘训练系数 0.1：

| epoch | CE | KD | SupCon | nnPU raw | nnPU 实际 | 实际 nnPU/CE | cos(CE,nnPU) | cos(KD,nnPU) | cos(SupCon,nnPU) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9.8289 | 8.5832 | 10.7239 | 1.7659 | 0.1766 | 1.80% | -0.0068 | 0.0025 | 0.0106 |
| 2 | 8.1097 | 6.2273 | 10.5547 | 3.8440 | 0.3844 | 4.74% | -0.0046 | 0.0023 | 0.0062 |
| 3 | 7.2380 | 5.4682 | 10.5484 | 3.8091 | 0.3809 | 5.26% | -0.0017 | -0.0014 | 0.0029 |
| 4 | 6.6409 | 5.0226 | 10.8721 | 3.7258 | 0.3726 | 5.61% | 0.0020 | -0.0034 | 0.0063 |
| 5 | 6.2604 | 4.8000 | 11.2437 | 3.6593 | 0.3659 | 5.85% | 0.0028 | -0.0051 | 0.0015 |

结论：nnPU 确实连接到了 encoder，但在当前系数下有效梯度明显小于 CE/KD/SupCon；其方向长期接近正交，没有发现强烈、稳定的梯度冲突。因此当前瓶颈更像是“不确定性 head 的信号没有直接形成主检测器需要的表征分离”，而不是简单的 nnPU 与分类目标互相抵消。该结果不是性能提升证据，也不支持直接把 nnPU 权重调大。历史 `0.3/0.5` 权重实验使用了不同的 teacher、数据限制和 rejector，不能与本轮 full-data 诊断直接拼接比较。

本轮还修复了诊断工具的真实边界缺陷：某个 loss 未连接某些 encoder 参数时，必须按参数位置补零；否则不同 loss 的梯度向量长度不同，余弦诊断会崩溃或失真。新增了正常梯度、未连接参数、零梯度和空参数测试；全量测试 `225 passed`，compileall 与 `git diff --check` 通过。详细记录见 [`analysis/encoder_gradient_audit_s44_20261012.md`](analysis/encoder_gradient_audit_s44_20261012.md)，原始产物在 `runs/gradient_audit_cifar_s44_20261012_5ep/`。

### feature-margin 诊断接线复核

随后对实际启用的 `discovery_uncertainty_feature_margin` 做了 1 epoch 梯度审计，修正了此前把诊断字段接到已禁用的 `discovery_feature_margin` 上的问题。修复前日志中的 feature-margin 梯度为 0 不能解释为训练没有梯度；修复后实际 raw 梯度范数为 `0.1520`，损失系数为 `0.05`，因此有效梯度约为 `0.0076`，约为 CE 梯度的 `0.08%`，与 CE 的余弦约为 `0.0025`。这证明该损失确实连接到 encoder，但当前权重下信号很弱且没有形成稳定的分离方向。详细记录见 [`analysis/feature_margin_gradient_audit_s44_20261012.md`](analysis/feature_margin_gradient_audit_s44_20261012.md)。

五轮 feature-margin 对照中，未知拒绝率由 `23.68%` 升至 `30.70%`，但 AUROC 仅由 `0.80917` 升至 `0.80981`，AUPR 反而由 `0.70519` 降至 `0.70466`；三种特征距离的 AUROC 也没有同向改善。因此这更像工作点变化，而不是已知/未知特征分布被可靠拉开。该方法保留为显式 ablation，不设为默认，也不与其他未经验证的边界损失继续叠加。

下一步不把该诊断开关或 encoder-gradient 路由设为默认，而是按同一实验协议逐项检验直接作用于共享特征几何的单一目标。每次同时报告 AUROC、AUPR、FPR95、OSCR、已知准确率/接受率、未知拒绝率、KS/overlap 和特征距离分布；只看未知拒绝率上升不能判定核心重叠问题解决。已有 feature-margin、OE、boundary、rejector 等历史方案只有在日志确认损失非零且对照协议匹配时才可继续复核，不能把多个未证实模块重新叠加。

## 2026-10-12：mixed-pool nnPU 梯度是否应进入共享 encoder（两 seed 配对复核）

### 问题与对照设计

此前的混合池 uncertainty nnPU 经由 uncertainty head 训练，但主检测分数并不直接读取该 head；它只有在梯度回传到共享 encoder 时，才可能改变检测器使用的表征。本轮因此只检验一个问题：保留相同 nnPU 目标时，是否应允许其梯度更新 encoder。对照组启用 `--discovery-uncertainty-pu-detach-features`（只训练 uncertainty head），实验组不启用（梯度可回传 encoder）。

每个 seed 内，两臂使用相同 CIFAR-100 semantic-isolated 60/40 划分、教师、预训练 ResNet-18 学生、5 epochs、matched mixed pool=5,400、已知先验 0.2、`nu_corrected` nnPU（权重 0.1）、encoder LR scale=0.1、相同的检测器 `normalized_entropy_min_class_knn`、MC=4 和独立 calibration/selection 的 95% known-coverage 阈值。官方测试标签只用于最终评估。检测阶段使用各自学生 checkpoint，但同一 seed 内校准与测试流程一致。

seed=44 复用了当日建立的 CIFAR transform、disjoint-calibration teacher；seed=123 的旧 teacher 缺少相同预处理配置，因此先按当前协议重新训练 teacher，再完成两臂复核。两 seed 学生配置核验为 `transform_profile=cifar`、`calibration_ratio=0.25`，nnPU 先验、损失权重和池大小匹配。seed=44 的 `transform_profile_requested=auto` 最终解析为 `cifar`，与 seed=123 实际使用的 `cifar` 一致。

### 官方测试结果

| seed | nnPU 梯度路由 | AUROC | AUPR | FPR95 | OSCR | 已知准确率 | 已知接受率 | 未知拒绝率 | KS | unknown below known-q95 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 44 | 进入 encoder | 0.8135 | 0.7108 | 0.5978 | 0.5315 | 58.97% | 94.60% | 28.95% | 0.4871 | 72.75% |
| 44 | 仅更新 uncertainty head | 0.8079 | 0.7023 | 0.6005 | 0.5252 | 58.80% | 94.43% | 26.80% | 0.4806 | 74.95% |
| 123 | 进入 encoder | 0.8106 | 0.7124 | 0.5955 | 0.5624 | 62.70% | 95.03% | 26.25% | 0.4861 | 73.68% |
| 123 | 仅更新 uncertainty head | 0.8154 | 0.7138 | 0.5785 | 0.5632 | 62.55% | 95.40% | 24.33% | 0.5048 | 74.23% |

差值（encoder-gradient 减 head-only）：

| seed | AUROC | AUPR | FPR95 | OSCR | 已知准确率 | 已知接受率 | 未知拒绝率 | KS | overlap |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 44 | +0.0056 | +0.0085 | -0.0027 | +0.0063 | +0.17 pp | +0.17 pp | +2.15 pp | +0.0065 | -2.20 pp |
| 123 | -0.0048 | -0.0014 | +0.0170 | -0.0008 | +0.15 pp | -0.37 pp | +1.93 pp | -0.0188 | -0.55 pp |

95% known-coverage 校准集的接受率分别为 seed 44 的 94.92% 和 seed 123 的 94.92%，两臂各自完全相同；因此测试差异不是两臂采用了不同校准集或覆盖目标造成的。测试集未知拒绝率在两 seed 都提高，但更全面的排序/分离指标没有一致改善：seed 44 略偏正向，seed 123 的 AUROC、FPR95、OSCR 和 KS 均偏向 head-only。不能把拒绝率单项上升解读成未知/已知分布已经分开。

### 结论与后续

- 允许 nnPU 梯度回传 encoder 有一个可复现但幅度有限的工作点信号：两 seed 的未知拒绝率都增加约 2 个百分点；同时已知准确率几乎不变。
- 该增益没有稳定改善整体区分能力；两 seed 的 AUROC 差异异号，FPR95、OSCR、KS 也不一致。因此目前证据不足以将 encoder-gradient 设为默认配置，更不能声称解决了核心分数/特征重叠。
- 暂时保留该参数作为可选诊断开关，不继续盲目增大 nnPU 权重。下一步优先核对训练期间 nnPU 相对分类/KD 梯度在共享 encoder 上的范数与方向（梯度冲突/余弦），以及每 epoch 的 known/unknown 代理分布指标；再决定是调整梯度系数/路由，还是停止这条支路，转向直接优化并验证表征几何。
- 这是两个 seed 的有限复核，不能据此推断广泛泛化收益。两 seed 使用相同预处理，但各自独立训练教师与学生；需要更大 seed 数和预注册的主指标后才适合做强结论。

报告与原始指标：`runs/nnpu_encoder_gradient_s44_encoder_grad_discover/discovery_report.json`、`runs/nnpu_encoder_gradient_s44_head_only_discover/discovery_report.json`、`runs/nnpu_encoder_gradient_s123_encoder_grad_discover/discovery_report.json`、`runs/nnpu_encoder_gradient_s123_head_only_discover/discovery_report.json`。复现脚本：`scripts/run_nnpu_encoder_gradient_s44.ps1` 和 `scripts/run_nnpu_encoder_gradient_s123.ps1`。

## 2026-10-12：open-validation checkpoint 选模审计

本轮没有改训练损失，而是检查“只按已知类验证准确率保存/选择 checkpoint”是否会漏掉开放集排序更好的 epoch。固定 seed=44 的 CIFAR-100 semantic-isolated 60/40 五轮训练及检测配置，逐轮计算预留 open-validation 指标；每个 epoch 都用该 epoch 自己的模型重新构建 kNN 特征库，校准子集与 checkpoint-selection 子集不重叠。

已知验证准确率选择 epoch 2（0.5741），open-val AUROC 选择 epoch 5（0.7984）。相对 epoch 2，epoch 5 的 open-val AUROC +0.0102、AUPR +0.0042、KS +0.0127，未知分数落在已知 q95 以下的比例下降 4.75 个百分点；但 FPR95 从 0.6000 升至 0.6133，open-val 已知准确率从 0.5767 降至 0.5500。因此这是有取舍的选模信号，不是整体性能已改善，也不是阈值技巧解决了特征重叠。单 seed 不足以更改默认选模规则。

本次审计还纠正了脚本中的特征库复用错误：不同 epoch 的 embedding 空间不同，必须为每个 checkpoint 单独建立 kNN bank。随后 seed=123 诊断中，已知准确率和 open-val AUROC 都选择 epoch 4（AUROC 0.7969、FPR95 0.6033、已知准确率 0.5967、KS 0.4807、未知低于已知 q95 的比例 78.55%）；并未复现 seed=44 上“两个选择规则指向不同 epoch”的现象。两个 seed 的教师 checkpoint 选择协议也不完全相同（seed44 teacher 使用 disjoint calibration，seed123 teacher 未使用），因此这只是方向性诊断，不能作为严格多 seed 结论。当前不改默认选模规则。

限制：seed44 五个 epoch 的官方 test discovery 报告在审计前已被探索性查看，因此此处不把 test 的逐 epoch 对比作为独立证据，也不据此挑选 checkpoint。seed123 的 test 未用于该选模审计。后续若研究 checkpoint 选择，应先统一教师 checkpoint 协议、冻结 open-val 目标和已知准确率保护条件，再做新 seed 复核；每个 seed 仅用 open-val 选模型，然后只评估所选模型的 official test。当前核心仍是特征/分数重叠，未知低于已知 q95 的比例约 74–79%，尚未解决。

seed44 与 seed123 的详细逐 epoch 指标、审计脚本修正过程和协议限制见 [`analysis/checkpoint_selection_openval_s44_20261012.md`](analysis/checkpoint_selection_openval_s44_20261012.md)；机器可读结果分别见 [`analysis/checkpoint_selection_openval_s44_20261012.json`](analysis/checkpoint_selection_openval_s44_20261012.json) 和 [`analysis/checkpoint_selection_openval_s123_20261012.json`](analysis/checkpoint_selection_openval_s123_20261012.json)。

## 2026-10-12：hard vs soft nnPU 拒识特征边界配对实验

核心问题仍是已知与未知分数分布重叠。此前 hard nnPU 特征边界损失在训练中持续变小，
因此本轮在其他设置固定时，仅比较非负 PU 风险的硬截断与 softplus 平滑形式。两组使用
CIFAR-100 semantic-isolated 60/40、seed=44、同一教师初始化、完整训练集、5 epochs、
`encoder_lr_scale=0.1`、5400 个 mixed discovery pool（known prior=0.2）、相同检测器与
验证集 95% known-coverage 校准；特征边界损失权重均为 0.1、softness 均为 0.05。

| 指标 | hard nnPU | soft nnPU | soft - hard |
|---|---:|---:|---:|
| AUROC | 0.8706 | 0.8742 | +0.0036，配对 95% CI [-0.0020, +0.0093] |
| AUPR | 0.7927 | 0.8013 | +0.0087 |
| FPR95 | 0.4213 | 0.4203 | -0.0010 |
| OSCR | 0.5597 | 0.5635 | +0.0037 |
| 全部已知样本分类准确率 | 0.6135 | 0.6142 | +0.0007 |
| 精确 95% 已知覆盖下未知拒绝率 | 0.3750 | 0.4008 | +0.0258，配对 95% CI [-0.0063, +0.0580] |
| KS 分数距离 | 0.5882 | 0.5935 | +0.0053 |
| 未知分数低于已知 q95 的比例 | 0.6245 | 0.5958 | -0.0288（改善）|

soft nnPU 确实使第 5 epoch 的特征边界 PU 损失保持在 0.0536，而 hard nnPU 降到
0.0181，说明损失衰减机制得到缓解。但 AUROC 和固定覆盖率未知拒绝率的配对置信区间都
跨过零；这是单 seed 的小幅、方向混合结果，不能称为已验证提升。报告中各自验证阈值在
测试集上的已知覆盖率分别是 94.10% 和 95.95%，所以其对应未知拒绝率 41.65% vs 35.40%
不能直接比较。bootstrap 的精确 95% 覆盖操作点是事后诊断，不参与阈值选择或模型选择。

随后按预先设定的 seed=123 做了第二个 seed 复核：AUROC 从 0.8827 到 0.8855
（配对 95% CI [-0.0016, +0.0071]），但 AUPR 从 0.8212 降到 0.8170；精确 95% 已知
覆盖下未知拒绝率从 0.4538 降到 0.4350（配对 95% CI [-0.0478, +0.0123]），未知尾部
重叠也变差。两个 seed 的 AUROC 点估计方向都略正，但置信区间均跨零；FPR95、AUPR、
固定覆盖拒绝率和尾部重叠并无一致方向。因此 soft nnPU 的损失机制变化确实存在，却没有
证明能可靠改善已知/未知分离。第 5 epoch 的边界 PU 损失衰减模式在两个 seed 中均被缓解
（soft 为 0.0536；hard 分别为 0.0181、0.0190），但检测收益不稳。当前保留 hard nnPU
默认，停止 softness/阈值扫描，优先转向表征几何训练信号，并保持检测协议不变。

详细协议与解释见 [`analysis/rejection_pu_margin_risk_s44_20261012.md`](analysis/rejection_pu_margin_risk_s44_20261012.md)，
seed=44/123 配对 bootstrap 分别见
`analysis/rejection_pu_margin_s44_soft_vs_hard_bootstrap_20261012.json` 和
`analysis/rejection_pu_margin_s123_soft_vs_hard_bootstrap_20261012.json`。

## 2026-10-12：拒识器已知支持来源与数据协议审计

为确认当前较高的拒识 AUROC 是否受支持样本选择或数据协议影响，本轮先审计 CIFAR-100
semantic-isolated seed=44 的实际样本索引，再在不重训模型的前提下比较拒识器支持样本。
核对了 supervised train、known/novel discovery pool、checkpoint-selection validation、阈值
calibration validation、open validation 和官方 test：样本两两互斥，matched discovery pool
共 5,400 张且 known prior 精确为 0.2；校准集与 checkpoint-selection 集不重叠，test 未用于
训练或阈值校准。

比较固定相同学生 checkpoint、测试样本、混合 PU pool、线性 `nu_corrected` nnPU 拒识器和
验证集 95% known-coverage 校准，仅改变拒识器已知支持来源；为消除先前“训练集最多 5,000
张 vs open-val 仅 300 张”的样本量混杂，所有组限制为 300 known + 300 unlabeled。另单独
比较训练样本使用训练增强还是确定性 eval transform。

| checkpoint | known 支持方式 | AUROC | FPR95 | OSCR | test known accept | test unknown reject | KS | unknown below known q95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| margin only | train + train augmentation | 0.7929 | 0.7422 | 0.4966 | 94.53% | 33.23% | 0.4513 | 68.58% |
| margin only | train + eval transform | 0.7959 | 0.6808 | 0.5040 | 94.93% | 30.48% | 0.4464 | 70.03% |
| margin only | open-val known | 0.7763 | 0.7462 | 0.4905 | 96.08% | 27.18% | 0.4133 | 70.05% |
| margin + uniform OE | train + train augmentation | 0.7840 | 0.7315 | 0.4968 | 94.65% | 29.10% | 0.4345 | 71.85% |
| margin + uniform OE | train + eval transform | 0.7778 | 0.7192 | 0.4959 | 93.83% | 30.43% | 0.4178 | 72.42% |
| margin + uniform OE | open-val known | 0.7770 | 0.7180 | 0.4920 | 94.72% | 29.83% | 0.4086 | 71.13% |

同为 300 支持样本时，open-val 支持没有带来提升；margin-only 组 AUROC 配对 bootstrap
差值为 -0.0165（95% CI [-0.0261, -0.0069]），uniform-OE 组差值 -0.0069（95% CI
[-0.0177, +0.0044]）。训练支持改用 eval transform 也没有一致改善。因此暂时保留训练集
known 支持方案，不推广 strict-mixed 支持；同时注意 300 样本诊断不能用于估计原先最多
5,000 支持样本设置的绝对效果。结论不是核心重叠已解决，而是数据泄漏/校准重叠并非当前
结果的原因，小规模独立支持可能带来较大方差。后续优先固定 `encoder_lr_scale=0.1`，继续
比较针对表征或 PU 目标的单因素修改，使用相同测试样本、固定验证 known coverage，并联合
报告 AUROC、FPR95、OSCR、分数重叠、已知分类与覆盖率；有希望的设置再用预先指定的第二个
seed 复核。完整协议、指标说明和 artifacts 见
[`analysis/rejector_support_source_s44_20261012.md`](analysis/rejector_support_source_s44_20261012.md)。

训练来源固定时的配对 bootstrap 补充显示，改用 eval transform 对 margin-only checkpoint
的 AUROC 差值 +0.0031（95% CI [-0.0025, +0.0090]），对 uniform-OE checkpoint 为
-0.0062（95% CI [-0.0120, -0.0001]）；未知拒绝率在精确 95% 已知覆盖率下均未可靠提升。
这说明特征提取变换会影响后处理拒识器，但没有证据支持它是核心重叠的主要成因。

## 2026-10-11：encoder 学习率缩放的第二个 seed 复核

前一轮 seed=42 的结果显示，将学生模型预训练 encoder 的学习率从完整值缩放到
`0.1`，可能在不改变 nnPU、蒸馏和检测器的情况下减轻已知/未知分数重叠。本轮在
seed=123 上严格复核：CIFAR-100 semantic-isolated 60/40、同一 ResNet-34 teacher、
ResNet-18 student、CIFAR transform、完整数据、5 epochs、matched mixed pool=5400、
known prior=0.2、audited nnPU、`normalized_entropy_min_class_knn`、MC=4 和验证集
95% known coverage 全部固定，只改变 `encoder_lr_scale: 1.0 -> 0.1`。

| 指标 | nnPU baseline | encoder LR 0.1 | 变化 |
|---|---:|---:|---:|
| AUROC | 0.7933 | 0.8170 | +0.0237 |
| AUPR | 0.6701 | 0.7226 | +0.0525 |
| FPR95 | 0.6088 | 0.5910 | -0.0178 |
| OSCR | 0.5349 | 0.5603 | +0.0254 |
| 已知分类准确率 | 60.73% | 62.10% | +1.37 个百分点 |
| 已知接受率 | 95.68% | 94.55% | -1.13 个百分点 |
| 未知拒绝率 | 19.78% | 29.53% | +9.75 个百分点 |
| score KS | 0.4547 | 0.4974 | +0.0427 |

seed=42 和 seed=123 的 AUROC、AUPR、FPR95、OSCR、KS 及固定工作点大体同向改善，
因此这是目前最有希望的候选方向；它改变了训练得到的连续分数分布，不是简单调阈值。
但它仍不是核心问题的最终解决方案：seed=123 仍有约 70.47% 的未知样本被接受，且已知
接受率下降约 1.1 个百分点。详细协议和限制见
[`analysis/cifar_profile_encoder_lr01_s123_20261011.md`](analysis/cifar_profile_encoder_lr01_s123_20261011.md)。

第三个 seed 的严格配对复核已经完成，结果见下方最新记录。当前暂不把
boundary loss、angular margin、distance-consensus/support 加权 PU 等已表现不稳定的
方案与 encoder 学习率缩放叠加；下一步应先在固定 `0.1` 主候选上做小型尺度消融
（`1.0/0.1/0.01`）或继续做跨 seed 稳定性与表征几何诊断。

## 2026-10-12：encoder 学习率缩放的第三个 seed 严格配对复核

为避免把旧的非配对实验误当成证据，本轮重新训练了 seed=43 的 nnPU baseline，
只比较 `encoder_lr_scale=1.0` 与 `0.1`。两组使用相同 teacher、数据划分、CIFAR
transform、5 epochs、matched mixed pool=5400、known prior=0.2、KD、prototype loss、
nnPU、检测器和验证集 95% known coverage；旧的 seed=43 baseline/treatment 目录没有
用于归因，因为它们还同时改变了 feature-margin 或检测协议。

| 指标 | scale 1.0 | scale 0.1 | 变化 |
|---|---:|---:|---:|
| AUROC | 0.7901 | 0.8228 | +0.0327 |
| AUPR | 0.6773 | 0.7241 | +0.0468 |
| FPR95 | 0.6400 | 0.5560 | -0.0840 |
| OSCR | 0.5324 | 0.5570 | +0.0246 |
| 已知分类准确率 | 60.55% | 62.12% | +1.57 个百分点 |
| 已知接受率 | 95.08% | 95.45% | +0.37 个百分点 |
| 未知拒绝率 | 21.45% | 26.25% | +4.80 个百分点 |
| score KS | 0.4527 | 0.5113 | +0.0587 |
| score 均值间隔 | 2.1084 | 2.3149 | +0.2065 |
| 未知低于已知 q95 | 0.7850 | 0.7173 | -0.0678 |

seed=42、123、43 的严格配对结果均显示同向改善。三 seed 平均值如下：

| 指标 | scale 1.0 平均 | scale 0.1 平均 | 平均变化 |
|---|---:|---:|---:|
| AUROC | 0.7913 | 0.8175 | +0.0262 |
| AUPR | 0.6744 | 0.7196 | +0.0453 |
| FPR95 | 0.6258 | 0.5727 | -0.0530 |
| OSCR | 0.5403 | 0.5570 | +0.0167 |
| 已知分类准确率 | 61.45% | 62.10% | +0.65 个百分点 |
| 已知接受率 | 95.19% | 95.04% | -0.15 个百分点 |
| 未知拒绝率 | 21.41% | 27.52% | +6.11 个百分点 |
| score KS | 0.4543 | 0.4975 | +0.0432 |

这说明 `encoder_lr_scale=0.1` 是目前最值得保留的训练主候选，且收益不只是阈值
变化：连续分数的 KS、均值间隔和 q95 overlap 同时改善。不过未知拒绝率平均仍约
27.5%，大多数未知样本仍被接受，因此不能宣称核心重叠问题已经解决。详细 seed=43
协议和结果见 [`analysis/cifar_profile_encoder_lr01_s43_20261012.md`](analysis/cifar_profile_encoder_lr01_s43_20261012.md)。

## 2026-10-12：encoder 学习率尺度 `0.01` 消融

为判断是否“越小的 encoder 学习率越能保护预训练特征”，在同一 seed=43、同一
teacher、数据、5 epochs、matched mixed pool、nnPU、检测器和验证校准下，只把
`encoder_lr_scale` 从 `0.1` 改为 `0.01`。

| 指标 | scale 0.1 | scale 0.01 | 变化 |
|---|---:|---:|---:|
| AUROC | 0.8228 | 0.7971 | -0.0257 |
| AUPR | 0.7241 | 0.6872 | -0.0369 |
| FPR95 | 0.5560 | 0.6027 | +0.0467 |
| OSCR | 0.5570 | 0.4762 | -0.0808 |
| 已知分类准确率 | 62.12% | 53.62% | -8.50 个百分点 |
| 已知接受率 | 95.45% | 94.68% | -0.77 个百分点 |
| 未知拒绝率 | 26.25% | 23.98% | -2.28 个百分点 |
| score KS | 0.5113 | 0.4584 | -0.0529 |
| score 均值间隔 | 2.3149 | 1.9600 | -0.3549 |
| 未知低于已知 q95 | 0.7173 | 0.7695 | +0.0523 |

`0.01` 全面差于 `0.1`，说明当前收益不是来自简单地冻结 encoder；`0.1` 是保护
预训练结构和适应已知类别之间更合适的折中。现在停止继续缩小统一学习率，保留
`0.1` 为主候选。若后续测试 layer-wise 或 scheduled learning rate，必须以固定
`0.1` 为单因素 baseline。详见
[`analysis/cifar_profile_encoder_lr_scale_ablation_s43_20261012.md`](analysis/cifar_profile_encoder_lr_scale_ablation_s43_20261012.md)。

## 2026-10-12：layer-wise encoder 学习率衰减的严格复核

在不改变默认训练行为的前提下，代码新增 `--encoder-lr-decay`。默认值 `1.0` 时，
encoder 仍使用原来的单一学习率；小于 `1.0` 时，按 backbone 的有序 feature stage
给浅层更小、深层相对更大的学习率，并与 `--encoder-lr-scale` 相乘。该设计用于在
当前 `scale=0.1` 的基础上进一步保护低层预训练特征，同时保留高层适应已知类别的能力。

本轮按照该单因素条件完成了 CIFAR-100 seed=43 的严格复核：固定
`encoder_lr_scale=0.1`，只比较 `encoder_lr_decay=1.0` 与 `0.8`。数据协议、teacher、
student、5 epochs、matched mixed pool=5400、nnPU、检测器和验证集 95% known coverage
均不变。

| 指标 | decay 1.0 | decay 0.8 | 变化 |
|---|---:|---:|---:|
| AUROC | 0.8228 | 0.8223 | -0.0006 |
| AUPR | 0.7241 | 0.7257 | +0.0016 |
| FPR95 | 0.5560 | 0.5823 | +0.0263 |
| OSCR | 0.5570 | 0.5440 | -0.0130 |
| 已知分类准确率 | 62.12% | 60.78% | -1.34 个百分点 |
| 已知接受率 | 95.45% | 94.95% | -0.50 个百分点 |
| 未知拒绝率 | 26.25% | 28.18% | +1.53 个百分点 |
| score KS | 0.5113 | 0.5075 | -0.0038 |

未知拒绝率虽然提高了 1.53 个百分点，但同时已知接受率下降，且 FPR95、OSCR、KS
和均值间隔没有改善。因此这主要是工作点变得更激进，不是连续分数分布真正分离，不能
认为 layer-wise decay 解决了核心的已知/未知重叠问题。当前保留
`--encoder-lr-decay` 作为可复现的可选消融开关，主线仍使用
`encoder_lr_scale=0.1, encoder_lr_decay=1.0`，停止继续扫描 decay。完整协议和产物见
[`analysis/cifar_profile_encoder_lr_decay08_s43_20261012.md`](analysis/cifar_profile_encoder_lr_decay08_s43_20261012.md)。

### 今日阶段性总结

今天完成了三项相互衔接的工作：

1. 用三个严格配对 seed 复核 `encoder_lr_scale=0.1`。相较 scale=1.0，平均 AUROC
   从 0.7913 提升到 0.8175，FPR95 从 0.6258 降到 0.5727，OSCR 从 0.5403 提升到
   0.5570，未知拒绝率从 21.41% 提升到 27.52%；这是目前最有价值的训练改动，但仍
   有多数未知样本被接受。
2. 用 seed=43 做 `encoder_lr_scale=0.01` 消融。该设置全面差于 0.1，说明简单地
   更强地冻结 encoder 不是解决方案。
3. 新增并严格测试 layer-wise `encoder_lr_decay=0.8`。它没有改善排序和分布分离，
   因此不进入默认主线。

当前结论是：应停止在统一或分层 encoder 学习率上继续盲目搜索；保留
`audited nnPU + encoder_lr_scale=0.1 + normalized_entropy_min_class_knn` 作为稳定
基线。未知/已知重叠仍是首要问题，后续若继续研究，应优先从未知证据、开放集表征
目标和数据协议审计入手，并继续使用配对 seed、固定 known coverage 以及 AUROC、
FPR95、OSCR、KS、score overlap 的联合判断。上述判断和本轮数字均记录在
[`analysis/cifar_profile_encoder_lr_decay08_s43_20261012.md`](analysis/cifar_profile_encoder_lr_decay08_s43_20261012.md)。

## 2026-10-11：按预测类别校准阈值的小实验

前一轮按类误差显示，不同未知类别会被吸收到不同已知预测类。代码已有基于已知验证样本
的 `class_conditional` 阈值策略；本轮固定同一 seed=123 的 5/10 epoch checkpoint、
检测分数与数据，只比较该策略和原有全局 95% known-coverage 阈值。类别阈值仅用已知验证
样本按“模型预测类别”估计，样本不足时回退到全局阈值，未知测试标签只用于最终报告。

5 epoch 下，按类阈值将未知拒绝率从 13.53% 提到 16.45%，但已知接受率从 95.92%
降到 94.30%；检测平衡准确率（已知接受率与未知拒绝率的平均值）增加 0.65 个百分点。
在 seed=42 的 5 epoch 模型上也复核到相同方向：未知拒绝率从 14.95% 提到 17.28%，
已知接受率从 94.43% 降到 93.48%，平衡准确率增加约 0.69 个百分点。10 epoch 下，
拒绝率从 13.60% 提到 14.98%，已知接受率从 95.07% 降到 93.68%，平衡准确率基本不变。
各比较的 AUROC/AUPR/FPR95/OSCR 均不变，因为只改变了二元决策阈值，
没有改变连续分数或特征。进一步把每个样本分数减去其预测类别的验证阈值，尝试按类中心化
后统一排序，seed=42/123 的 AUROC/AUPR/FPR95 均变差，因此拒绝该分数重排方案。
按类阈值最多是有待更多 seed 复核的可选工作点策略，不是核心重叠问题
的解决方案，也不能据此声称表征改善。测试集仍显示皮卡车、电视/公共汽车等未知类难以拒绝，
并会流向语义相近的已知类。详细协议、指标和局限见
[`analysis/class_conditional_threshold_pilot_s123_20261011.md`](analysis/class_conditional_threshold_pilot_s123_20261011.md)。

本轮也修正了按类误差脚本：现在能正确应用全局标量阈值或类别阈值数组，并输出未知类被接收后
对应的已知预测类别，避免审计 class-conditional 实验时错误地把阈值数组转成单个数。

## 2026-10-11：几何诊断与训练时长复核

本轮针对已知/未知重叠，使用 CIFAR-100 semantic-isolated 60/40、seed=123
和完整数据做了按样本配对的特征距离诊断，并在相同数据、教师、无权重
audited nnPU、检测器及验证校准下比较 5 与 10 epochs。几何诊断分别考察分类器
原型距离、经验类中心距离、最近已知训练样本距离；测试标签只用于事后分组统计。

结果没有支持“某个 PU 梯度路由全面改善表征”：直接加权 PU 的三个距离指标都变差；
detached PU 只改善原型距离，类中心和最近样本距离反而变差。延长到 10 epochs
使全部已知分类准确率从 46.58% 升至 52.13%、OSCR 从 0.3914 升至 0.4358，
但 AUROC 从 0.7180 降至 0.7156、AUPR 从 0.5938 降至 0.5824、FPR95 从
0.7635 升至 0.7685、未知拒绝率仅从 13.53% 变为 13.60%，KS 也略降。
因此，更多训练对已知分类有帮助，但没有解决开集排序和分布重叠；拒绝率的微小变化
不构成有效提升。当前不把 detached PU 或 10-epoch 训练升级为开集主方案。

按类事后审计进一步显示，误接收不是由少数未知类单独造成：5 epoch 接受了
3459/4000 个未知样本，10 epoch 接受了 3456/4000 个。皮卡车（CIFAR-100 类别 58）
在两者中都最难拒绝（误接收率均为 98%），但大量其他未知类别也有高误接收；误接收
还分散流入多个已知预测类别（5 epoch 主要流向仓鼠、沙发、摩天大楼、蘑菇、衣柜；
10 epoch 主要流向鲨鱼、沙发、仓鼠、蘑菇、松鼠）。这说明问题不只是某一个未知类别，
也可能同时受类别表征/分类混淆影响。此结果只作测试集事后诊断，不据此设置类阈值或训练。
详见 [`analysis/feature_geometry_and_training_budget_20261011.md`](analysis/feature_geometry_and_training_budget_20261011.md)
及 [`analysis/classwise_open_errors_unweighted_5vs10_s123_20261011.json`](analysis/classwise_open_errors_unweighted_5vs10_s123_20261011.json)。

按类误差审计已完成：误接收分散于多个未知类，并流入多个已知预测类；下一步应做
逐样本近邻诊断，检查已知误分类与未知误接收是否共享局部邻域，再据此区分语义相似、
类别多模态或数据/分辨率问题。测试标签只用于事后分析，不能参与训练、阈值选择或调参。
协议、全部距离结果和限制见
[`analysis/feature_geometry_and_training_budget_20261011.md`](analysis/feature_geometry_and_training_budget_20261011.md)。

## 2026-10-11：分离 nnPU 梯度路由的全量复核

前一轮 seed=123 发现，`distance_consensus` 加权 nnPU 能提高 uncertainty
head 自身排序，却损害 prototype distance、entropy 与最终检测器。本轮检验
“PU 梯度干扰共享特征表示”这一具体假设：新增默认关闭的
`--discovery-uncertainty-pu-detach-features`，让 PU loss 在 detach 后的特征上
更新 uncertainty/rejection head，但不让该项梯度回到 backbone；其余训练损失
仍按原路径更新表示。定向单测验证 head 有梯度、输入特征无梯度。

本轮在 CIFAR-100 semantic-isolated 60/40、seed=123、全量数据、同一教师、预训练
ResNet-18 学生、5 epochs、matched mixed pool=5400、known prior=0.2 下比较加权 PU
直接回传与 detached 特征；两组只差 detach 开关。检测固定为
`normalized_entropy_proto`、MC=4、验证集 95% known coverage；另列此前无权重 nnPU
模型作为参照。

| 指标 | 无权重 nnPU | 加权 PU：直接梯度 | 加权 PU：detached features |
|---|---:|---:|---:|
| AUROC | 0.7180 | 0.7012 | 0.6997 |
| AUPR | 0.5938 | 0.5716 | 0.5615 |
| FPR95 | 0.7635 | 0.7800 | 0.7832 |
| OSCR | 0.3914 | 0.3720 | 0.3639 |
| 已知接受率 | 95.92% | 94.75% | 95.47% |
| 未知拒绝率 | 13.53% | 13.18% | 11.73% |
| 全部已知分类准确率 | 46.58% | 44.78% | 43.68% |
| score KS | 0.3348 | 0.3041 | 0.3103 |

**结论：这个梯度隔离方案没有改善总体开放集表现，不应设为默认。**它比直接梯度略
多接受已知样本，但 AUROC/AUPR/OSCR 和未知拒绝率更差于无权重参照；不能把已知接受率
单项变化误判为解决了已知/未知重叠。保留为可选消融，不继续对同一开关做参数扫描。
实验协议、限制与后续诊断方向见
[`analysis/pu_detached_features_full_recheck_20261011.md`](analysis/pu_detached_features_full_recheck_20261011.md)。

## 2026-10-11：distance-consensus 全量独立 seed 复核

上一轮 seed=42 的全量实验中，`distance_consensus` 加权 mixed-pool uncertainty
nnPU 曾显示小幅正向信号，但只有一个完整 seed，不能据此设为主线。本轮按相同
协议补做 seed=123 的严格配对复核：只改变
`discovery_uncertainty_pu_weight_source`（`none` 对 `distance_consensus`），其余
教师、数据划分、ResNet-34/18、全量数据、5 epoch、matched pool=5400、known
prior=0.2、`normalized_entropy_proto` 检测器、MC=4 和 validation-only 95%
known coverage 均保持一致。

| 指标 | none 对照 | distance-consensus | treatment - baseline |
|---|---:|---:|---:|
| AUROC | 0.7180 | 0.7012 | -0.0167 |
| AUPR | 0.5938 | 0.5716 | -0.0222 |
| FPR95 | 0.7635 | 0.7800 | +0.0165 |
| OSCR | 0.3914 | 0.3720 | -0.0193 |
| 已知接受率 | 95.92% | 94.75% | -1.17 个百分点 |
| 未知拒绝率 | 13.53% | 13.18% | -0.35 个百分点 |
| score KS | 0.3348 | 0.3041 | -0.0308 |

结论：seed=42 的正向结果没有在 seed=123 复现，且 treatment 的排序指标、固定
已知覆盖率工作点和分布分离指标均变差。因此该方法只能保留为可复现实验开关和
消融/诊断项，不能设为默认，也不再继续盲目搜索 temperature 或融合比例。当前
主线应回到不加该权重的 audited nnPU，并转向直接作用于特征空间的表征学习和
数据协议审计。详细记录见
`analysis/distance_consensus_full_recheck_20261011.md`；产物见
`runs/distance_consensus_full_s123_baseline_discover/` 和
`runs/distance_consensus_full_s123_treatment_discover/`。

这次复核也再次说明：unknown reject 单独上升不能证明算法有效，必须同时检查
AUROC、FPR95、OSCR、known accept 和 score KS；如果只改变阈值附近工作点而没有
降低整体 overlap，就不能宣称核心问题得到解决。

进一步的组件诊断显示，seed=123 treatment 并非所有信号都变差：最终
`normalized_entropy_proto` 的 AUROC/KS 从 `0.7180/0.3348` 降到
`0.7012/0.3041`，prototype distance 从 `0.7042/0.3053` 降到
`0.6851/0.2812`，entropy 从 `0.6994/0.2993` 降到 `0.6863/0.2785`；只有
uncertainty head 自身从 `0.6087/0.1741` 升到 `0.6415/0.2072`。这说明该 PU
权重确实强化了 uncertainty head 的排序，却损害了最终检测器依赖的原型距离和
熵几何，属于训练目标冲突，而不是简单阈值问题。后续应优先研究如何解耦或协调
uncertainty head 与已知类表征目标，而不是继续调同一个权重来源。

## 2026-10-11：局部已知支持几何的成对复核

本轮针对“已知/未知分布重叠”测试了训练端局部支持几何。新增的
`known_support` 使用已知训练样本建立每类 leave-one-out kNN cosine 支持半径，
将混合 discovery pool 中相对远离已知支持的样本赋予更高的 nnPU 未标注项权重；
`support_consensus` 将该信号与 prototype distance、entropy、MSP 等信号等权融合；
`support_blended` 保留原 `distance_consensus` 的 75% 权重，只加入 25% 局部支持排名。
这些权重仍是启发式样本权重，不是严格无偏 nnPU 估计，也没有使用未知标签训练。

代码审计方面，支持库构建现在通过 `torch.random.fork_rng` 恢复 CPU/CUDA RNG，
避免启用支持库后改变训练增强和 batch 顺序；候选选择器 CLI 不接受这些仅属于
PU 权重的模式。全量测试为 `201 passed`。

检测协议固定为 CIFAR-100 random 60/40、seed、预训练 teacher、1200/300/1000
数据限制、2 epochs、matched mixed pool 400、known prior 0.2、
`normalized_entropy_proto`、验证集 95% known coverage。只改变 PU 权重来源：

| seed | 方法 | AUROC | FPR95 | OSCR | known accept | unknown reject | KS distance |
|---:|---|---:|---:|---:|---:|---:|---:|
| 42 | distance_consensus | 0.6331 | 0.8430 | 0.1915 | 93.22% | 8.86% | 0.2223 |
| 42 | known_support | 0.6223 | 0.8777 | 0.1732 | 96.69% | 7.34% | 0.2079 |
| 42 | support_consensus | 0.6232 | 0.8165 | 0.2111 | 93.22% | 6.84% | 0.1959 |
| 42 | support_blended | 0.6317 | 0.8132 | 0.1929 | 95.04% | 7.85% | 0.2277 |
| 123 | distance_consensus | 0.5772 | 0.8844 | 0.2588 | 95.48% | 7.94% | 0.1131 |
| 123 | support_blended | 0.5755 | 0.8878 | 0.2311 | 93.97% | 7.94% | 0.1338 |

判断：`known_support` 单独使用无效；`support_consensus` 只改善 seed=42 的
FPR95/OSCR 工作点，整体排序和未知拒绝率没有改善；`support_blended` 在 seed=42
的工作点较好，但 seed=123 未复现，两个 seed 的 AUROC 均低于对照。局部支持信号
在两 seed 上提高了 KS distance，却没有稳定提高 AUROC，说明它可能只改变分数的
局部形状或校准，而没有可靠解决已知/未知特征重叠。因此当前主线仍是
`distance_consensus`，支持几何保留为可选消融与诊断，不纳入默认配置，也不继续
盲目搜索更多融合比例。

下一步应转向更根本的表征学习/协议审计：检查 uncertainty head 的 PU 目标是否与
分类蒸馏目标冲突，并测试能直接作用于特征空间的、严格单变量的未知代理或类条件
边界目标；同时继续报告 AUROC、OSCR、known accept、unknown reject 与 score KS，
不能只依据某个阈值工作点的拒绝率判断有效。

## 2026-10-11：围绕核心重叠问题的继续审计与组合尝试

本轮继续围绕“已知/未知特征与分数分布重叠，未知拒绝率低”做小步迭代。为了避免只看 unknown reject 而误判，代码新增了 score_distribution 诊断：discover 报告现在会输出 known/unknown 分数均值、分位数、KS distance、unknown 落在 known 95% 分位以下的比例、阈值处 known/unknown 的实际拒绝比例。这个诊断不改变模型，只帮助判断方法是否真的拉开分布。

对昨天最有希望的 distance_consensus weighted nnPU 做了分布复核。结论是：weighted PU 能提高 unknown 分数均值、降低一部分阈值附近重叠，但 KS distance 没有同步明显变好，说明它还没有真正整体解决分布重叠，更像是在高分尾部和工作点附近改善。

本轮尝试的组合方法中，distance_consensus PU + consensus feature-margin 得到 AUROC 0.5956、FPR95 0.8793、unknown reject 9.11%，差于 PU alone 的 AUROC 0.6034、FPR95 0.8496、unknown reject 9.37%，所以暂不保留。teacher known-anchor consistency 的普通门控得到 AUROC 0.5708、unknown reject 6.33%，训练日志中锚点真实已知比例约 52%；更严格门控得到 AUROC 0.5954、FPR95 0.8281、unknown reject 8.10%，但锚点真实已知比例反而约 37%，说明伪已知锚点筛选仍不可靠。candidate-gated KNN boundary 修复维度错误后可以运行，但 AUROC 0.5630、AUPR 0.4230、unknown reject 4.81%，也暂不纳入主线。

本轮还发现一个代码问题：candidate-gated KNN boundary 的 soft weighting 分支在 distance_consensus 模式下错误使用了 projection 特征与 classifier prototype 相乘，出现 64x128 与 512x60 维度不匹配。现在已改为使用 backbone features，并通过测试。这个修复是必要的代码健壮性改动，但 KNN boundary 组合本身的短实验结果仍不支持纳入主线。

检测分数复核显示，同一个 distance_consensus weighted PU 模型下，不同 score-mode 差异明显。normalized_entropy_mahalanobis 为 AUROC 0.6034、AUPR 0.4808、FPR95 0.8496、OSCR 0.1732、unknown reject 9.37%；normalized_entropy_proto 提升到 AUROC 0.6331、AUPR 0.4908、FPR95 0.8430、OSCR 0.1915，是当前最强 AUROC/OSCR 检测信号；normalized_entropy_relative_mahalanobis 也达到 AUROC 0.6261、OSCR 0.1916。新增的 normalized_entropy_proto_relative_mahalanobis 为 AUROC 0.6327、AUPR 0.4913、FPR95 0.8463，与 proto 接近但没有明显超过 proto。prototype_distance 训练配合 normalized_entropy_proto 检测得到 AUROC 0.6083、FPR95 0.8083、unknown reject 10.38%，工作点更激进，但排序不如 consensus 训练。

阶段判断：训练端目前仍以 distance_consensus weighted nnPU 最值得继续；检测端应把 normalized_entropy_proto 加入主报告，因为它更能利用当前特征中的几何信号。prototype_distance 训练能提高 unknown reject/FPR95，但会牺牲 known accept 和 AUROC；更适合当作偏激进工作点的对照，而不是替代主线。

下一步建议：优先做 distance_consensus weighted nnPU + normalized_entropy_proto 的 3 seed 完整复核，并同步报告 score_distribution。如果 proto score 在多 seed 上稳定更好，后续应考虑把 prototype-distance 信号更温和地反馈到训练，而不是继续叠加当前已经验证无效的 feature-margin、known-anchor 或 KNN boundary。

## 2026-10-11：语义距离加权 mixed-pool uncertainty nnPU

本轮继续围绕核心问题“已知/未知特征与分数分布重叠，未知拒绝率低”进行修改。上一轮审计确认：直接修正 mixed-pool uncertainty nnPU 公式后，相比 baseline 有稳定提升，但三种子完整协议的 unknown reject 平均仍只有约 11.19%，说明不能继续只调阈值或简单扫全局 prior。

本轮新增一个可关闭的训练开关：--discovery-uncertainty-pu-weight-source，支持 none、prototype_distance、msp、entropy、distance_consensus。它只作用于 mixed-pool uncertainty nnPU 的 unlabeled 项：对更像未知的混合池样本赋更高软权重，对更像已知的样本赋更低权重；损失内部会把权重归一化到均值 1，避免单纯改变 loss 尺度。该方法不是严格无偏 nnPU 的新公式，而是一个受 prototype distance、MSP/entropy OOD 信号启发的语义加权启发式，用于缓解 mixed pool 中已知样本污染未知训练信号的问题。

代码验证已经完成：python -m pytest -q 通过，结果为 197 passed, 2 warnings；python -m compileall -q train.py novel_discovery tests 通过。新增测试保证全 1 unlabeled 权重与原 nnPU 等价，并检查权重形状错误会报错。

短实验协议固定为：CIFAR-100 random 60/40，seed=42，limit-train/val/test=1200/300/1000，预训练 ResNet-34 teacher / ResNet-18 student，2 epochs，matched mixed pool=400，known ratio/prior=0.2，检测器固定为 normalized_entropy_mahalanobis，阈值固定为 validation-only 95% known coverage，跳过聚类。只改变 uncertainty nnPU 的 unlabeled 权重来源。

| 配置 | AUROC | AUPR | FPR95 | OSCR | known acc all known | known accept | unknown reject | 判断 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| unweighted 当前对照 | 0.5982 | 0.4597 | 0.9273 | 0.1591 | 22.64% | 95.54% | 3.80% | 当前短实验基线 |
| prototype_distance | 0.6004 | 0.4758 | 0.8579 | 0.1704 | 25.62% | 92.73% | 12.66% | 未知拒绝提升最大，但已知接受下降明显 |
| msp | 0.6008 | 0.4759 | 0.8777 | 0.1650 | 23.80% | 94.55% | 9.87% | 有提升，但 FPR95 不如 consensus |
| distance_consensus, temperature=0.5 | 0.6034 | 0.4808 | 0.8496 | 0.1732 | 24.46% | 95.21% | 9.37% | 当前最平衡，优先保留继续验证 |
| distance_consensus, temperature=0.25 | 0.5991 | 0.4706 | 0.8595 | 0.1547 | 21.65% | 96.36% | 6.84% | 权重过尖锐后效果下降 |

阶段结论：语义加权 PU 是目前比盲目扫 prior 更有价值的方向。distance_consensus 在保住 known accept 的同时，改善 AUROC/AUPR/FPR95/OSCR 和 unknown reject；单独 prototype_distance 能更强地拒绝未知，但会误拒更多已知。下一步不建议继续扩大无目的方法搜索，而是围绕 distance_consensus 做多 seed 和更长训练验证，并检查它是否真的拉开特征/分数分布，而不只是改变阈值工作点。

后续优先事项：1）用完整测试集和 seed=42/123/3407 复核 distance_consensus；2）增加特征/分数分布诊断，比较加权前后已知/未知 overlap 是否下降；3）如果多 seed 仍有效，再考虑和已有的 uncertainty feature-margin 或 KNN support-boundary 组合；4）如果只提升 unknown reject 但不提升 AUROC/OSCR，则说明它只是改变工作点，需要转向更强的表征学习或数据划分/语义难度审计。

## 2026-10-11：不确定性 nnPU 公式审计与 warmup 小实验（重要修正）

本轮先审计了 mixed-pool 不确定性损失的标签定义，而不是继续堆叠检测分数。`nnpu_known_uncertainty_loss` 中 `u` 表示未知概率，`z = log((1-u)/u)` 表示已知性 logit；已知训练样本是正类，mixed discovery pool 是包含已知/未知样本的无标注混合分布。因此标准混合池风险中的负类项应为 `softplus(z)`。

审计发现，旧的 `nu_corrected` uncertainty-head 分支错误地对 mixed pool 使用了 `softplus(-z)`，这与当前“已知为正类”的定义相反。现在代码已修正：`legacy` 和 `nu_corrected` 两个名称都使用数学一致的风险表达式；两个名称保留是为了兼容历史配置和复现实验，不再把它们视为两个不同的 uncertainty-head 算法。注意：这项修正只针对训练时的 uncertainty head；post-hoc feature rejector 使用的是相反的“未知为正类”操作约定，未随本次修改改变。

在 CIFAR-100 random 60/40、seed=42、预训练 ResNet-34/18、matched mixed pool=400、known prior=0.2、1200/300/1000 数据限制、2 epochs、相同 `normalized_entropy_mahalanobis` 检测器和 validation-only 95% known-coverage 下进行了小规模审计：

| 配置 | AUROC | FPR95 | OSCR | known acceptance | unknown rejection |
|---|---:|---:|---:|---:|---:|
| 直接 nnPU（legacy 名称） | 0.6003 | 0.8843 | 0.1781 | 93.72% | 8.86% |
| 审计后的公式（nu_corrected 名称） | 0.6119 | 0.8760 | 0.1637 | 94.88% | 6.33% |
| 审计公式 + 1 epoch warmup/1 epoch ramp | 0.5753 | 0.8959 | 0.1652 | 95.70% | 7.09% |

这轮结果不能证明公式名称之间存在算法增益；两次训练均为独立 smoke run，修正后两个名称对应同一目标。warmup/ramp 在短训练预算下没有改善排序，暂不设为默认方案。核心问题“已知/未知特征与分数分布重叠、未知拒绝率低”仍未解决。完整公式推导、命令和结果见 `analysis/uncertainty_nnpu_formula_audit_20261011.md`。

随后完成了 CIFAR-100 random 60/40、seed=42/123/3407、完整测试集、5 epochs、预训练 ResNet-34/18、matched mixed pool、相同 `normalized_entropy_mahalanobis` 检测器和 validation-only 95% known-coverage 的三种子复核。对比变量只看训练端是否使用审计后的 mixed-pool uncertainty nnPU；旧 `treatment` 使用修正前公式，因此只能作为历史/部分审计参考。

| 方法 | AUROC | AUPR | FPR95 | OSCR | known acc | known accept | unknown reject |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline（三种子均值） | 0.5977 | 0.4623 | 0.8632 | 0.3052 | 41.28% | 94.61% | 7.11% |
| 旧 treatment（历史/部分审计） | 0.6491 | 0.5226 | 0.8272 | 0.3718 | 48.11% | 95.24% | 10.44% |
| 审计后 direct nnPU | 0.6518 | 0.5209 | 0.8160 | 0.3767 | 50.07% | 94.54% | 11.19% |

结论：审计后的 direct nnPU 相对 baseline 在三种子上稳定改善 AUROC、FPR95、OSCR、已知分类准确率和未知拒绝率，说明这个方向有继续深入价值；但未知拒绝率均值仍只有约 11.19%，大量未知样本仍被接受，不能宣称核心问题已解决。相对旧 treatment，审计版平均 FPR95、OSCR、known acc 和 unknown reject 更好，但 seed=3407 的 AUROC/AUPR 低于旧 treatment，说明仍有 seed 敏感性。

下一步不应继续只调阈值或堆叠 score fusion。更合理的改进方向是围绕 mixed-pool nnPU 本身做单变量深入：检查 known prior 与 mixed-known-pool-ratio 是否匹配真实池分布；尝试类条件/语义距离感知的 prior 或权重；把 uncertainty-head 训练诊断和特征重叠统计绑定报告；必要时重新审查 discovery pool 划分是否过于接近已知类，导致已知/未知天然难分。

补充做了一个轻量 prior sensitivity pilot：保持 seed=42、CIFAR-100 random 60/40、1200/300/1000 限制、matched pool=400、2 epochs、同一 teacher 和同一检测器，只把 matched mixed pool 的 known ratio / nnPU known prior 从 0.2 改到 0.1 或 0.3。0.1 得到 AUROC 0.6075、FPR95 0.8876、unknown reject 3.80%；0.3 得到 AUROC 0.5520、FPR95 0.9190、unknown reject 2.78%。二者都差于 0.2 smoke（AUROC 0.6119、FPR95 0.8760、unknown reject 6.33%）。因此当前不建议继续盲扫全局 prior；下一步应尝试类条件/语义距离感知的样本权重或 prior，而不是把所有 mixed-pool 样本用同一个已知比例解释。

## 2026-10-10：PU 能量边界配对实验（未纳入主线）

针对 mixed discovery pool 中“不能把全部样本都当作未知”的问题，本轮新增
`--alpha-discovery-energy-pu`。它使用已知样本提供能量参考，并按照
`known_prior=0.2` 对混合池风险进行 PU 校正；与原有的纯未知能量损失不同，
不会给 mixed pool 中每个样本硬贴未知标签。

代码接线先经过 toy smoke 检查。最初发现训练循环条件漏掉了新参数，导致参数
虽然可解析但损失没有执行；已修复并重新验证。正式实验中训练日志的
`discovery_energy_pu` 非零，说明损失确实进入反向传播。

严格配对条件为 CIFAR-100 semantic-isolated 60/40、seed=42、完整数据、
预训练 ResNet-34/ResNet-18、3 epochs、5400 张 matched mixed pool、known
prior=0.2，以及相同的 support-augmented nnPU rejector 和 95% known-coverage
校准。唯一变量是 PU-energy 权重 `0 -> 0.1`。

| 指标 | baseline | PU-energy | 变化 |
|---|---:|---:|---:|
| AUROC | 0.7703 | 0.7637 | -0.0066 |
| FPR95 | 0.6423 | 0.6483 | 变差 |
| OSCR | 0.3544 | 0.3508 | 变差 |
| 已知接受率 | 94.35% | 95.23% | +0.88 个百分点 |
| 未知拒绝率 | 20.25% | 20.43% | +0.18 个百分点 |

结论：未知拒绝率只有很小的工作点变化，但 AUROC、FPR95 和 OSCR 均变差，
不能认为该方法有效，也不进入主线。它保留为可复现实验开关，不继续盲目扫权重。
分数审计还显示 known 分布整体略向 unknown 方向移动，而 unknown 分布没有同步远离，
因此这不是形成了新的已知/未知间隔，而是检测排序变差。
详细记录见 `analysis/pu_energy_margin_paired_s42_e3_20261010.md`。

### 2026-10-12：PU-energy 在当前 LR=0.1 配方上的双 seed 复核

为确认此前 seed-42 的负向 PU-energy 结果是否依赖训练配方，本次在当前
CIFAR-100 semantic-isolated 完整数据配方上复核：固定 seed=44、5 epochs、
encoder LR scale=0.1、matched mixed pool=5400/known prior=0.2、已有
uncertainty nnPU 权重=0.1、相同检测器/MC=4/独立验证集 95% known-coverage
校准，只额外启用 `alpha_discovery_energy_pu=0.1`。保存配置核对显示有效训练变量
只有这一项；训练历史的 `discovery_energy_pu` 每个 epoch 均非零，确认损失确实接入。

| 指标 | baseline | PU-energy | 变化 |
|---|---:|---:|---:|
| AUROC / AUPR | 0.8089 / 0.7037 | 0.8152 / 0.7169 | 小幅提升 |
| FPR95 / OSCR | 0.5888 / 0.5217 | 0.5942 / 0.5204 | 均变差 |
| 已知分类准确率 | 58.10% | 57.77% | -0.33 pp |
| 已知接受率 | 93.88% | 94.82% | +0.93 pp |
| 未知拒绝率 | 30.50% | 27.85% | -2.65 pp |
| KS / unknown-below-known-q95 | 0.4807 / 0.7385 | 0.4899 / 0.7273 | 混合信号 |

结论：不能判定有效。排序 AUROC 与部分分布指标略有改善，但 FPR95、OSCR、已知分类和未知拒绝率没有共同改善，平均分数间隔也几乎不变；这更像权衡/小幅扰动，而不是稳健分离已知与未知。结合 seed-42 旧协议下 AUROC、FPR95、OSCR 均变差的结果，不把 PU-energy 纳入默认主线，也不继续盲扫其权重。后续先审查混合池 prior 假设与能量梯度作用，再做至少双 seed 配对复核，并同时报告排序、操作点和已知类代价。

随后在 seed=123 上按同样条件复核，AUROC `0.8191 -> 0.8265`、AUPR `0.7255 -> 0.7383`，但 FPR95 `0.5797 -> 0.5845`，OSCR `0.5602 -> 0.5603`（基本不变），known accuracy `62.20% -> 61.82%`，unknown rejection `25.10% -> 29.58%`。两 seed 的排序指标小幅同向，但 FPR95 都变差，unknown rejection 在 seed 44 下降 2.65 pp、seed 123 上升 4.48 pp，平均分数间隔只变化约 `+0.01`。因此双 seed 证据仍为混合结果，PU-energy 不进入默认主线，也停止权重扫描。优先回到 PU 先验/批采样假设审计及损失梯度几何诊断；不要将工作点变化表述为分布重叠已解决。

完整条件、双 seed 数值和 artifacts 见 `analysis/pu_energy_paired_s44_20261012.md`。


## 2026-10-10：rejection-PU 特征间隔配对实验结论

本轮针对“已知/未知特征和分数仍然重叠”的核心问题，在独立
`rejection_features` 分支上加入了混合池 PU 特征间隔损失。为了避免把
结构、数据或阈值差异误判成算法收益，进行了严格配对：CIFAR-100
semantic-isolated 60/40、seed=42、相同教师/学生、相同 3 epoch、相同
5400 样本 mixed discovery pool（known prior=0.2），只改变
`alpha_discovery_rejection_pu_feature_margin`（0 vs 0.1）。检测也固定为
support-augmented linear `nu_corrected` nnPU rejector、95% known-coverage
校准和 `feature_rejector` 分数。

| 指标 | baseline | PU feature-margin | 差值 |
|---|---:|---:|---:|
| AUROC | 0.7823 | 0.7762 | -0.0062 |
| FPR95（越低越好） | 0.6318 | 0.6263 | -0.0055 |
| OSCR | 0.3723 | 0.3701 | -0.0022 |
| 已知接受率 | 94.57% | 95.25% | +0.68 个百分点 |
| 未知拒绝率 | 23.15% | 21.08% | -2.08 个百分点 |

训练日志中 baseline 的新损失始终为 0，treatment 在三轮约为
`0.002105 / 0.0000045 / 0.0000050`，因此代码路径和梯度连接是有效的，
但损失很快饱和。综合指标不能支持该方法有效：它只带来很小的 FPR95
改善，同时降低 AUROC、OSCR 和未知拒绝率。本方法暂不纳入主线，也不再
仅通过调大权重或调阈值继续试验。详细记录见
`analysis/rejection_pu_feature_margin_paired_s42_e3_20261010.md`。

下一步应检查并改造 PU 特征风险本身：当前实现使用非负风险的硬
`clamp_min(0)`，混合风险减去已知校正项后可能迅速归零，导致没有持续的
未知分离梯度。后续先实现一个可记录、非饱和的 PU 风险变体，再保持同一
配对协议验证；如果仍无改善，就停止这条 rejection-margin 路线，转向
更直接的已知支持建模或训练时的能量/密度边界学习，而不是继续阈值搜索。

## 2026-10-09: uncertainty loss 2x2 component screen

To avoid attributing the previous positive signal to an inseparable loss
combination, a paired 2x2 pilot was added. It independently toggles mixed-pool
uncertainty nnPU and uncertainty-weighted feature margin while keeping the
teacher, split, matched discovery pool, rejector, and 95% known-coverage
calibration fixed. The 3-epoch seed-42 results were:

| arm | AUROC | FPR95 | OSCR | known accept | unknown reject |
|---|---:|---:|---:|---:|---:|
| baseline | 0.6758 | 0.8020 | 0.1189 | 95.51% | 8.27% |
| nnPU only | 0.7191 | 0.7072 | 0.2170 | 94.68% | 17.79% |
| feature margin only | 0.7232 | 0.7488 | 0.1821 | 97.50% | 9.52% |
| combined | 0.7126 | 0.7404 | 0.1811 | 96.01% | 13.28% |

The current evidence favors nnPU as the more useful component for the fixed
operating point: unknown rejection increases by 9.52 percentage points over
baseline. Feature margin mainly improves ranking in this pilot, while the
combined arm does not show synergy after only three epochs. This is still a
single-seed, limited-data pilot and does not prove that feature overlap is
solved. A 10-epoch paired run is being used to distinguish a short-training
optimization conflict from a genuinely weak combination. Details are in
`analysis/uncertainty_2x2_pilot_s42_20261009.md`; the runner is
`scripts/run_uncertainty_2x2_pilot.ps1`.

## 2026-10-09: 独立 rejection 表征上的 PU 特征间隔损失

### 本轮修改

针对“已知/未知共享特征和分数仍然重叠”的核心问题，本轮增加了一个独立的
`rejection_features` 分支，并在该分支上加入混合 discovery pool 的 PU 特征间隔
损失。它不把混合池全部当成未知，而是使用已知先验做风险修正：先计算混合池中
样本到已知 rejection prototypes 的相似度间隔损失，再减去估计的已知贡献，得到
未知部分的近似风险。主分类分支的 CE、KD 和原有损失保持不变。

相关实现位于 `novel_discovery/losses.py` 和 `novel_discovery/pipeline.py`，命令行入口
是 `--rejection-feature-dim`、`--alpha-discovery-rejection-pu-feature-margin` 和
`--discovery-rejection-feature-margin`。该项要求 `--discovery-pool-mode mixed`，并且
要求显式设置 `--rejection-feature-dim > 0`；默认权重为 0，因此不会改变历史配置的
行为。训练日志会记录 `discovery_rejection_pu_feature_margin`，便于确认该项是否真的
激活。

### 本轮验证与结论

已完成一轮 toy smoke：1 个 epoch、32 个训练样本、80 个 mixed discovery pool 样本、
独立 rejection 表征维度 128。训练正常保存 checkpoint，日志中的新损失为
`0.301456`，说明在该构造下损失非零并进入训练计算；此前间隔过大时损失为 0，已据此
增加日志和函数级梯度测试。该结果只证明代码路径和梯度路径可运行，不能证明未知检测
效果，也不能与 CIFAR-100 的完整实验直接比较。

当前仍没有证据表明该方法解决了核心问题。下一步应在固定 CIFAR-100 语义隔离
60/40、相同教师/学生、相同 discovery pool、训练轮数、checkpoint 选择和独立阈值校准
协议下，做 baseline 与该 rejection-PU treatment 的配对对照；至少比较 AUROC、FPR95、
OSCR、known accuracy/acceptance、unknown rejection，以及特征/分数分布重叠。只有在
多个 seed 上提升排序和未知拒绝，且不明显增加已知误拒后，才考虑保留到主线。

这一路线的思路来自 PU learning 的混合池风险分解和 open-set recognition 中显式拒绝
空间的做法，但当前实现不是某篇论文的完整复现。它暂时属于待验证实验分支，不应把
toy smoke 的非零 loss 写成算法有效性结论。

本项目面向开放场景下的图像识别问题，研究如何同时完成已知类别分类、未知样本检测和未知样本的新类聚类。

当前仓库已经实现了一套可运行的实验框架，但还不能直接宣称已经得到最终有效的新类发现方法。现阶段重点是建立公平、可复现的基线，验证不确定性知识蒸馏和 discovery pool 学习是否真正改善开放集检测与新类聚类。

## 当前流程

```text
已知类别图像
    |
    +--> 教师模型：CE + 不确定性辅助损失
    |
    +--> 学生模型：CE + KL知识蒸馏
                 + 可选不确定性加权蒸馏
                 + 可选特征蒸馏、SupCon、原型约束
                 + 可选 discovery pool 双视图学习
    |
    +--> 开放集打分：熵、MSP、ODIN、Energy、原型距离、Mahalanobis 等
    |
    +--> 阈值判断：已知样本 / 未知候选样本
    |
    +--> 未知候选样本聚类：KMeans、层次聚类或谱聚类
```

目前的测试阶段仍然是“先未知检测，再对候选样本聚类”的两阶段流程，不是完整的端到端新类发现模型。

## 2026-10-07 当前状态总览

这几天的代码和实验已经完成一次较严格的归因审计。下面的结论按“完整协议结果”和“短 pilot / 消融结果”分开，避免把不同数据规模、split、训练轮数或检测器下的数值直接混比。

### 当前保留的主线

- 训练主线：mixed discovery pool 上的 `nnPU` uncertainty loss，加上原始的 uncertainty-weighted feature-margin。
- 检测主线：学生模型的 `normalized_entropy_min_class_knn`；support-only nnPU rejector 和 `0.75` score fusion 作为可选检测器，不默认替换。
- 聚类主线：先检测未知候选，再使用 `feature_pca` / `projection_pca` 与 KMeans 等方法聚类；自动估计 K 仍单独报告，不能用 oracle K 的结果代替真实部署结果。

完整 matched 三 seed 的 nnPU + uncertainty-margin treatment 平均结果为：AUROC `0.6902`、FPR95 `0.7675`、未知拒绝率 `14.03%`。这说明该训练方向有可复现的正向信号，但未知样本仍大量被接受，不能表述为已经解决开放集检测。

在冻结学生特征上训练的 support-only nnPU rejector / score fusion 能进一步改善排序；已有三 seed 对照中 support-only AUROC 约 `0.7531`，fusion AUROC 约 `0.7595`。这属于解耦的后处理检测模块，不能误写成学生 backbone 已经完全分离了已知和未知特征。

### 最近确认的核心问题

- 已知与未知特征仍明显重叠。seed=42 的后验几何审计中，nnPU + margin 相比无 discovery treatment 的三种距离未知性 AUROC 从约 `0.569/0.534/0.575` 提升到 `0.637/0.605/0.621`，但直方图重叠仍约 `0.79–0.84`。
- 当前训练方法改善了部分表征和 uncertainty ranking，但提升没有稳定传递为高未知拒绝率；不能继续把问题归结为阈值选择。
- 当前联合 novel head、批内伪标签、uniform OE、独立 rejection branch 等方向没有形成稳定正向证据，不能因为某个指标或某个 seed 变好就吸收到主流程。

### 最近已判定为负向或暂不主推的尝试

严格对照下，uniform-only OE、Angular margin、Reciprocal Points、独立 rejection branch、soft support separation、独立 rejection + OE 组合，以及 PU-corrected uncertainty feature-margin 均未改善整体开放集效用；它们保留为关闭状态的消融记录。详细数字见对应的 `analysis/` 文件。

### 当前下一步

独立 rejection head 上的 uniform OE 已完成完整数据三随机种子配对复核。seed=42 有改善，seed=43 基本持平/部分指标下降，seed=44 的 AUROC、FPR95、OSCR 和 known accuracy 变差；因此它是效果混合的 opt-in 消融，不是已验证有效的主方法。完整结果见
`analysis/rejection_uniform_oe_full_data_s42_20261007.md`。

历史主线实验中，checkpoint 选择与阈值校准曾共用 validation split；2026-10-08 的 seed=42 配对复核已改用互斥子集，但只验证了这一组模型，不能覆盖旧实验结论。接下来应先保存并核对校准/模型选择样本索引，再用至少 3 个配对 seed 复核该训练改动；同时报告 AUROC、FPR95、OSCR、known accuracy/acceptance、unknown rejection 和 feature-overlap，聚类指标单独报告，不能根据测试集标签调参。

## 2026-10-08 独立校准集配对复核

为检查之前的训练改动是否依赖验证集阈值校准，本次在 CIFAR-100 语义隔离 60/40、seed=42 上，对 baseline 与 treatment 使用同一检测协议重新评估。检测配置固定为：完整测试集（6000 known / 4000 unknown）、matched discovery pool 5400（已知先验 0.2）、nnPU feature rejector（`support_augmented`）、独立校准比例 0.4、目标已知覆盖率 95%；聚类跳过，因此本次只评价分类与未知检测，不评价新类聚类。

训练对照为同 seed、同教师/学生架构与训练预算的配对模型。baseline 不启用 discovery uncertainty nnPU loss 与 uncertainty-weighted feature margin；treatment 启用 `alpha_discovery_uncertainty_pu=0.1`、known prior `0.2`、`nu_corrected` risk，以及 `alpha_discovery_uncertainty_feature_margin=0.05`、margin `0.2`。两者按相同验证集已知分类准确率规则选 checkpoint，baseline 选到 epoch 10，treatment 选到 epoch 8；treatment 最佳验证准确率为 0.5167，baseline 为 0.4701。检测校准集与 checkpoint 选择子集在报告中标记为互斥（1823/1177 个样本）。

| 指标 | baseline | treatment | treatment - baseline |
|---|---:|---:|---:|
| AUROC | 0.7664 | 0.7743 | +0.0079 |
| AUPR | 0.6425 | 0.6496 | +0.0070 |
| FPR95（越低越好） | 0.6357 | 0.6203 | -0.0153 |
| OSCR | 0.3842 | 0.4296 | +0.0454 |
| 已知分类准确率（全体 known） | 0.4433 | 0.4987 | +0.0553 |
| 已知接受率 | 0.9587 | 0.9542 | -0.0045 |
| 未知拒绝率 | 0.1663 | 0.1753 | +0.0090 |
| 已知误拒数量 / 6000 | 248 | 275 | +27 |
| 未知正确拒绝数量 / 4000 | 665 | 701 | +36 |

分数诊断显示，treatment 的 entropy AUROC 从 0.6746 升至 0.7010，prototype distance AUROC 从 0.6716 升至 0.7125，epistemic AUROC 从 0.6260 升至 0.6536；但单独的模型 uncertainty head AUROC 从 0.6664 变为 0.6620，没有改善。这个模式更像是分类置信度/原型几何有所改善，而不是不确定性分支本身提供了更好的未知排序。最终拒绝率虽增加约 0.9 个百分点，已知误拒也增加 27 个，因此不能把拒绝率增量单独解释为有效分离。

**结论与限制：** 这是一个完整测试集上的单 seed pilot，只有小幅正向信号，不能证明方法稳定有效，也没有验证聚类效果。未知拒绝率仍只有 17.53%，仍有 3299/4000 个未知样本被接受，核心问题没有解决。历史 JSON 只记录样本数和互斥标志；事后用保存的配置与当前确定性划分函数重建 seed=42 两臂数据划分，模型选择/校准分别为 1823/1177 个样本，实际索引交集均为 0。为后续实验增加了索引审计：新报告保存底层索引空间、数量、SHA-256 和交集计数。若多 seed 仍能提升排序且不以明显增加已知误拒为代价，再保留该训练改动；否则应回到表征/数据协议诊断，而不是继续调阈值。实验产物位于 `runs/semantic_isolated_cal40_s42_{baseline,treatment}_detect/`，训练配置与历史位于对应的 `runs/semantic_isolated_cal40_s42_{baseline,treatment}/`。

### seed=43 配对复核

沿用 seed=42 的唯一对照变量和评估协议，使用 seed=43 独立训练 baseline/treatment，并在完整 CIFAR-100 测试集上比较。两组均使用同一 seed、数据划分、教师模型、网络、训练预算、matched discovery pool（5400，known fraction/prior 均为 0.2）和独立校准比例 0.4；treatment 额外启用 uncertainty nnPU（权重 0.1、`nu_corrected`、prior 0.2）和 uncertainty-weighted feature margin（权重 0.05、margin 0.2）。两组配置差异还包括预期的输出路径和根据验证准确率选出的 checkpoint epoch（baseline 6、treatment 10）；baseline 未启用 nnPU 时其 prior 设置为 `auto`，该项不参与损失计算。校准与 checkpoint 选择子集分别为 1175/1825 个样本，报告标记为互斥，但没有保存样本 ID，因此仍未完成索引级互斥审计。

| 指标 | baseline | treatment | treatment - baseline |
|---|---:|---:|---:|
| AUROC | 0.7722 | 0.7942 | +0.0220 |
| AUPR | 0.6503 | 0.6728 | +0.0225 |
| FPR95（越低越好） | 0.6343 | 0.5717 | -0.0627 |
| OSCR | 0.3877 | 0.4363 | +0.0486 |
| 已知分类准确率（全体 known） | 0.4525 | 0.4982 | +0.0457 |
| 已知接受率 | 0.9478 | 0.9505 | +0.0027 |
| 未知拒绝率 | 0.2003 | 0.2140 | +0.0138 |
| 已知误拒数量 / 6000 | 313 | 297 | -16 |
| 未知正确拒绝数量 / 4000 | 801 | 856 | +55 |

seed=43 在排序指标、OSCR、known accuracy 和拒绝计数上均优于 baseline，方向与 seed=42 一致，是值得继续复核的正向信号。特别是已知误拒数没有随未知拒绝增加而变多，说明这次拒绝增益不只是把更多已知样本错误拒掉。但仍有 3144/4000 个未知样本被接受，AUROC/FPR95 也离理想水平较远；两个 seed 仍不足以证明稳定收益。用相同配置重建两臂的 seed=43 数据划分后，校准/选择集数量为 1175/1825，实际底层索引交集为 0。新代码会在后续运行报告里直接写入索引哈希与交集计数。该结果只支持“继续做多 seed 配对验证”，不支持把 treatment 宣称为已解决核心问题或默认主方法。下一步完成第三个配对 seed，并汇总逐 seed 差值和波动。产物位于 `runs/semantic_isolated_cal40_s43_{baseline,treatment}/` 与对应的 `_detect/` 目录。

### 校准切分审计实现

开放集评估报告新增 `validation_protocol.sample_index_audit`，解析嵌套 `Subset` 与 `ConcatDataset` 的底层位置索引，保存模型选择/阈值校准的索引数量、排序索引集合 SHA-256、交集数量及 `disjoint` 布尔值；不保存样本内容或逐条索引。该字段是审计证据，不改变训练或阈值算法。旧 seed=42/43 报告没有此字段，已用相同保存配置重建划分并确认交集为 0；未来报告可直接验证。新增单元测试覆盖嵌套子集及拼接数据集索引映射。

第三个配对随机种子可从保存配置复现：`python scripts/run_paired_seed.py --seed 44`。脚本以 seed=43 的已保存 baseline/treatment 配置为模板，生成同一个 seed=44 教师、两臂学生和两臂完整检测报告，所有产物写入新的 `runs/semantic_isolated_cal40_s44_*` 目录。当前 treatment 同时增加 nnPU 与 feature-margin 两项损失；即使第三 seed 方向一致，也只能支持“这组损失组合值得进一步验证”，不能区分两项各自的贡献。下一阶段应在固定 seed 和评估协议下做小型 2×2 消融（两项分别关闭/开启），再决定是否保留或简化组合。

## 已实现功能

### 数据与环境

- 支持 `CIFAR-100`、`ImageFolder`、`toy` 和 `fake` 数据集。
- `ImageFolder` 既支持单目录数据，也支持 `root/train`、`root/test` 双目录数据；双目录模式会自动使用训练目录划分 train/val/discovery pool，测试目录作为开放测试集。
- 支持固定已知类 / 未知类划分，例如 `splits/cifar100_60_40.json`。
- 支持训练集、验证集、开放测试集和 discovery pool。
- `--open-val-ratio` 会从训练划分中单独保留已知/未知 open-validation 样本，用于选择 OOD 分数；最终测试集不参与选择。
- 支持数据增强、归一化、样本数量限制和 `--device auto` 自动选择 CUDA 或 CPU。
- 默认将 torchvision 预训练权重缓存到项目下的 `.torch_cache`。

### 模型与损失

- 教师模型和学生模型支持 ResNet-18、ResNet-34、MobileNetV3-Small；ResNet 还支持显式启用 `--cifar-stem`，使用适合 CIFAR 小图像的 3×3、stride=1 首层并移除初始最大池化。
- 模型同时输出分类 logits、特征、投影向量和辅助不确定性。
- 支持标准温度 KL 蒸馏：

  ```text
  L_KD = KL(teacher || student) * temperature^2
  ```

- 支持不确定性加权蒸馏：

  ```text
  weight = exp(-teacher_uncertainty)
  ```

  教师越确定，蒸馏信号越强；教师越不确定，蒸馏信号越弱。

- 支持 `raw` 和 `mean_normalized` 两种蒸馏权重模式。
- 支持特征蒸馏、监督对比学习、原型约束、proxy contrastive loss 和伪未知样本损失。
- 支持可选 Energy 分离损失：约束已知样本和伪未知样本的 Energy 分数拉开间隔；通过 `--alpha-energy` 开启。
- SupCon 只对 batch 内确实存在同类正样本的 anchor 计算损失，避免单样本类别干扰训练。
- 新增 `--alpha-proxy`：参考 Proxy-NCA / Proxy Anchor / normalized softmax 思路，把分类器权重作为类别代理，让样本特征靠近自己的类代理并远离其他类代理。它不依赖 batch 内同类正样本，适合 CIFAR-100 这类类别多、batch 内正样本稀疏的快速实验。目前只完成 toy smoke test，尚未在 CIFAR 正式消融验证。

### 联合新类发现（实验版）

- 新增 NovelPrototypeHead：在学生模型特征上学习一组未知类原型，不改变原有已知分类头。
- 新增借鉴 Sinkhorn-Knopp 平衡分配思路的 balanced assignment，目标是缓解 prototype 分配塌缩；这只是局部机制借鉴，不是 UNO 完整复现。
- 新增借鉴 SimGCD/SwAV 跨视图伪标签思路的双视图 novel consistency：使用平衡分配目标约束另一增强视图的 novel prototype 预测；训练流程与 SimGCD 并不等同。
- 新增借鉴 SCAN 邻域一致性动机的 batch 内 neighbor consistency：约束当前 minibatch 特征近邻具有相似 novel prototype 分布；没有构造 SCAN 式全局近邻图。
- 通过 --joint-discovery 显式开启，默认关闭；训练后额外保存 novel_head.pt。
- `--joint-head-temperature` 与 `--joint-assignment-temperature` 分开：前者控制 cosine prototype logits，默认 `0.2`；后者控制均衡分配，默认 `1.0`。
- --joint-confidence-threshold 使用相对均匀分布的置信度，即 max softmax probability 乘以 novel 类数量。默认值 1.1，适用于 CIFAR-100 的 40 个未知类。
- `discover` 可通过 `--novel-head-ckpt` 加载 `novel_head.pt`，使用 `--score-mode novel_msp` / `novel_entropy` 做检测，或使用 `--cluster-feature novel` / `novel_pca` 评估 prototype 表示。
- 新增可选 `--joint-space unified`：把已知分类 logits 与 novel prototype logits 拼成统一的 known+novel 空间，并支持 `unified_novel_mass` 检测分数和 `unified` / `unified_pca` 聚类特征。

这一版是从两阶段“检测后聚类”走向联合新类发现的最小实验模块，还没有实现完整 UNO/SimGCD 的周期性伪标签更新、类别均衡分配优化和未知类分类评测。它目前用于验证训练期 novel prototype 是否能学习结构，不应直接作为最终论文方法。

方法实现审计补充：`--joint-novel-mass` 产生的是训练用软样本权重，公式为把 known logits 和 novel prototype logits 拼接后 softmax 并求 novel 概率总和，再乘跨视图一致性；它不是校准好的 unknown posterior。`--joint-novel-neighbor-support` 当前只在每个训练 minibatch 内做特征 top-k，不是全局 memory bank/SCAN 图。历史检测对照使用 Mahalanobis 分数时，只能说明训练变化对 Mahalanobis 检测的间接影响。此前 weighted-Sinkhorn 对照未独立隔离 transport 与 loss reweighting，因果结论已撤回；现加入 `--joint-weighted-sinkhorn` 开关进行独立对照。完整审计与修正结果见 `analysis/method_fidelity_and_sinkhorn_audit_20260929.md`。

### Discovery pool 学习

- 支持双视图 cosine consistency。
- 支持带负样本的 NT-Xent 对比损失。
- `--discovery-pool-mode unknown` 使用纯未知池，适合上限或受控实验。
- `--discovery-pool-mode mixed` 使用已知类和未知类混合池，更接近真实开放环境。
- `discovery_unknown_loss` 只允许用于纯未知池，避免把“所有 discovery 样本都是未知”的假设错误用于混合数据。
- 支持 `--alpha-discovery-energy`：在纯未知 discovery pool 上施加 Energy 间隔约束，用于验证 Outlier Exposure 风格训练是否能改善未知检测。
- 支持 mixed discovery pool 的选择性未知约束：`--alpha-discovery-selective-unknown` / `--alpha-discovery-selective-energy` 会根据熵、MSP、Energy 或熵+辅助不确定性，从无标签池中选取 top-ratio 高风险样本，再只对这些样本施加未知约束。这样不要求 mixed pool 中所有样本都是未知类，更接近真实开放场景。
- 新增 `--discovery-select-mode consensus`：分别用熵、1-MSP、Energy 和辅助不确定性给 discovery 样本投票，只有多个风险信号同时认为样本像未知时才施加 selective unknown / energy 约束。它比单一 top-ratio 筛选更保守，目标是减少 mixed discovery pool 中已知样本被错当未知样本训练的问题。
- 新增 `--discovery-selection-model ema`：参考 Mean Teacher 和 FixMatch 的 teacher-student 稳定伪标签思想，维护一个学生模型的指数滑动平均副本，只用于 discovery 候选筛选。原有固定教师模型仍用于知识蒸馏，EMA 模型不参与反向传播，也不替代最终推理模型。
- 新增选择性 discovery 预热/渐进启用：`--discovery-selective-warmup-epochs` 会在前若干轮关闭选择性未知约束，`--discovery-selective-ramp-epochs` 会在预热后线性增加约束权重。这个设计参考半监督学习和广义新类发现中“先学稳定表征，再逐步信任伪标签/高风险样本”的训练思路，用来缓解过早把混合无标签样本当作未知而损伤已知分类的问题。

### 未知检测与聚类

- 新增可选 soft candidate weighting：--discovery-soft-weighting 不再让所有初筛候选以同等强度参与 selective unknown / Energy loss，而是结合风险强度、kNN 邻域一致性和 EMA/student 一致性生成连续权重；默认关闭，以保持旧实验可复现。
- 开放集分数支持 MSP、ODIN-style MSP、Energy、predictive entropy、epistemic uncertainty、prototype distance、diagonal / shared-covariance Mahalanobis distance 及组合分数。
- ODIN-style MSP 使用温度缩放和输入微扰，在不重新训练模型的情况下作为未知检测强基线。
- MC Dropout 用于估计预测熵、数据不确定性代理和认知不确定性。
- 阈值默认只根据已知验证集分位数确定，不使用测试集未知标签。
- `discover --temperature-calibration` 支持在已知验证集上拟合温度，并输出 ECE、可靠性分箱、辅助不确定性与分类错误相关性到 `calibration_report.json`。
- 聚类支持 KMeans、Agglomerative 和 Spectral。
- 支持 projection / feature 特征、PCA、whitening 和 L2 归一化。
- auto-K 支持 silhouette、内部指标组合和稳定性分析。
- 结果中记录候选池纯度、误拒已知样本数量、真实 K、估计 K 以及 K 误差。
- 结果额外记录 `cluster_all_unknown_oracle_*` 和 `cluster_candidate_unknown_oracle_*`，用于区分“检测没筛出未知”和“真实未知特征本身不可聚类”。

## 当前阶段性结论

现有 CIFAR-100 60/40 实验表明：

- 普通 KD 相比 CE 通常只有小幅变化。
- 不确定性加权 KD 已经正确接入代码，但目前还没有通过多随机种子实验稳定证明它优于普通 KD。
- 特征蒸馏和完整表示学习可能改善特征结构，但不一定改善未知检测。
- 早期 baseline 和短 pilot 的未知检测 AUROC 约为 `0.59–0.61`、FPR95 约为 `0.86–0.89`；在完整 matched 协议下，当前 nnPU + uncertainty-margin treatment 平均达到 AUROC `0.6902`、FPR95 `0.7675`，support/fusion rejector 还能进一步改善排序，但这些结果仍不能说明特征重叠已解决。
- 最新 Energy 消融中，伪未知 Energy 训练使 AUROC 从 `0.5975` 小幅升至 `0.6036`，AUPR 从 `0.4595` 升至 `0.4677`，但 FPR95、unknown reject rate 和已知分类准确率没有改善；因此只能说明方向有信号，不能说明已经解决未知检测问题。
- 5 epoch 快速对比中，纯未知 discovery pool + Energy 约束使 AUROC 从 `0.5259` 升至 `0.5800`，FPR95 从 `0.9125` 降至 `0.8897`，known accuracy 从 `0.2719` 升至 `0.3746`，unknown reject rate 从 `0.0456` 升至 `0.0714`，候选池纯度从 `0.3426` 升至 `0.5000`。这说明“真实无标签未知样本参与训练”比伪未知样本更值得继续验证。
- 新增 ODIN-style MSP 检测后，在同一 discovery-energy 快速模型、1000 张 CIFAR 测试子集上扫描 `epsilon`：`0.0002/0.0005` 的 FPR95 从 `0.9276` 降到 `0.8964`，unknown reject rate 从 `0.0561` 升到 `0.0791`，候选池纯度从 `0.4000` 升到 `0.4306`，但 AUROC 从 `0.5505` 降到约 `0.541`。`0.005` 的 AUROC 最高约 `0.5520`，但 FPR95 仍高达 `0.9227`。因此 ODIN 目前只能作为值得纳入的检测基线，还不能单独说明未知检测已经解决。
- 参考 Lee 等人的 Mahalanobis detector，代码新增了 shared-covariance Mahalanobis 分数；但在同一快速模型和 1000 张 CIFAR 测试子集上，`normalized_entropy_mahalanobis_shared` 的 AUROC 约 `0.5207`、FPR95 约 `0.9178`、unknown reject rate 约 `0.0536`，不如原 `normalized_entropy_mahalanobis` 和 ODIN。因此它目前只作为可选对比基线，不作为下一阶段主线。
- mixed discovery pool 3 epoch 快速消融中，选择性 Energy 相比 mixed NT-Xent baseline 的 FPR95 从 `0.9276` 降到 `0.9095`，候选池纯度从 `0.4590` 升到 `0.4727`；但 AUROC 从 `0.5693` 降到 `0.5545`，known accuracy 从 `0.3158` 降到 `0.2878`，unknown reject rate 从 `0.0714` 降到 `0.0663`。因此 selective energy 有部分信号，但当前权重 `0.1` 可能损伤已知分类，不能作为默认主方法。
- 针对上述问题，代码新增了 selective discovery warmup/ramp，并完成 3 epoch 快速消融。结果显示 warmup/ramp 版本 AUROC `0.5358`、FPR95 `0.9128`、known accuracy `0.2895`、unknown reject rate `0.0587`、candidate purity `0.4107`，没有优于 mixed baseline，也没有优于不加 warmup 的 selective energy。因此该策略目前只能作为可选稳定化机制，不能作为主改进结论。
- 新增更保守的 consensus 选择后，3 epoch 快速消融结果为 AUROC `0.5575`、FPR95 `0.9095`、known accuracy `0.3372`、unknown reject rate `0.0663`、candidate purity `0.5200`。相比 mixed baseline，它牺牲少量 AUROC，但提高了 known accuracy、降低了 FPR95，并把候选池纯度从 `0.4590` 提高到 `0.5200`；相比原 selective energy，它显著缓解了已知分类下降问题。因此 consensus 筛选比 warmup/ramp 更值得继续验证。
- 在 consensus 基础上加入 EMA selection model 后，3 epoch 快速消融结果为 AUROC `0.5712`、FPR95 `0.8832`、known accuracy `0.2928`、unknown reject rate `0.0561`、candidate purity `0.5500`。它在 AUROC、FPR95 和候选池纯度上是当前 mixed discovery 相关实验中最好的，但 known accuracy 和 unknown reject rate 下降，说明 EMA 筛选方向有价值，但 selective energy 权重或筛选比例还需要降低。
 - 联合新类发现模块已经完成 toy smoke test 和小规模 CIFAR-100 GPU smoke test。CIFAR smoke 设置为 known/novel = 60/40、训练样本 1000、discovery 样本 1000、1 epoch，训练日志中 `joint_discovery=3.6891`、`joint_consistency=3.6890`、`joint_balance=0.00017`、`joint_neighbor=0.000095`，并成功保存 `novel_head.pt`。这只能证明联合损失确实参与了反向传播且代码可运行，不能证明未知检测或聚类性能已经提升。
 - 在纯未知 discovery pool、2 epoch、prototype temperature `0.2` 的快速实验中，`joint_information` 从第 1 轮约 `-0.0054` 变为第 2 轮约 `-0.0428`，说明 prototype 分配开始脱离均匀状态。使用 `novel_msp` 检测时 AUROC `0.5127`、unknown reject rate `0.0689`、candidate purity `0.4737`、candidate ARI `0.0697`；使用 `novel_entropy` 时 AUROC `0.5130`、FPR95 `0.9490`、unknown-only ARI `0.3268`。相对同规模 baseline 的 AUROC `0.4685`、unknown reject rate `0.0255`、candidate purity `0.2632`，有初步正向信号，但 FPR95 仍很差，且实验只有单 seed、2 epoch，不能作为最终结论。
 - 为控制训练轮数和 discovery pool 的影响，补充了同样为纯未知池、2 epoch 的 baseline：AUROC `0.4946`、FPR95 `0.9490`、unknown reject rate `0.0332`、candidate purity `0.3171`。因此在更公平的对照下，novel head 的 `novel_msp` / `novel_entropy` 仍有初步收益，但提升幅度有限，必须进行多 seed 和更长训练验证。
 - 目前 mixed discovery pool 上的联合 head 没有表现出同样收益，原因是当前 head 只建模 40 个未知 prototype，却把已知和未知混合样本全部送入该 head；这与 GCD/SimGCD 的统一 known+novel 类别空间设定不完全一致。后续应优先改成统一类别空间或加入可靠的未知候选门控，再做正式对比。
- 已实现统一 known+novel 空间并完成 smoke test。在 mixed discovery pool、2 epoch、60/40 划分下，`unified_novel_mass` 的 AUROC `0.5378`、FPR95 `0.9260`、unknown reject rate `0.0663`、candidate purity `0.4643`、candidate ARI `-0.0118`。相同思路在纯未知 pool 上 AUROC 仅 `0.4874`，说明统一空间更适合 mixed unlabeled pool；但 ARI 仍接近 0，prototype 尚未稳定对应真实新类，不能作为最终方法结论。
 - 新增 joint candidate gating，支持 EMA + consensus 的 hard gate 和 EMA + entropy/uncertainty 的 soft weighting。mixed pool、2 epoch 快速结果中，hard gate 为 AUROC `0.5180`、FPR95 `0.9293`、unknown reject `0.0255`、candidate purity `0.4000`；soft gate 为 AUROC `0.5157`、FPR95 `0.9424`、unknown reject `0.0816`、candidate purity `0.3902`。两者都没有超过无门控统一空间，说明当前风险分数与 novel structure 的对应关系仍弱，门控暂不作为主方法。
 - 在 consensus 基础上加入 EMA selection model 后，3 epoch 快速消融结果为 AUROC `0.5712`、FPR95 `0.8832`、known accuracy `0.2928`、unknown reject rate `0.0561`、candidate purity `0.5500`。它在 AUROC、FPR95 和候选池纯度上是当前 mixed discovery 相关实验中最好的，但 known accuracy 和 unknown reject rate 下降。
- 后续参数搜索显示：`alpha=0.03, ratio=0.15, decay=0.99` 的 AUROC `0.5276`、candidate purity `0.3864`；`alpha=0.03, ratio=0.25, decay=0.99` 的 AUROC `0.5569`、candidate purity `0.3529`；`alpha=0.05, ratio=0.25, decay=0.95` 的 AUROC `0.5656`、FPR95 `0.8947`、candidate purity `0.4902`。因此简单降低 selective energy 权重或降低筛选比例没有解决问题，`decay=0.95` 有一定折中但不如原 EMA 0.99 的候选池纯度。

- 候选池纯度大约为 `0.43–0.50`，说明候选池中混入了较多被误拒的已知样本。
 - 候选池纯度大约为 `0.35–0.55`，不同筛选策略波动较大，说明候选池仍会混入较多被误拒的已知样本，且参数选择对聚类前候选质量影响明显。
- auto-K 在当前特征空间中可能估计为 `2`，而真实未知类别数为 `40`，说明自动类别数估计仍不可靠。
- 已吸收 `lky` 分支中较有价值的诊断功能：ImageFolder 双目录支持、温度校准 / ECE、uncertainty-error correlation、真实未知 oracle 聚类诊断和多 run 均值方差汇总；未合并其中会删除 Energy / discovery-energy 的回退改动。

这些结果只能作为阶段性实验记录，不能作为最终论文结论。正式结论应在固定协议下至少运行 3 个随机种子，并报告均值和标准差。

## 2026-09-30 今日实验总结

今天停止了新的完整训练，集中复核已有尝试，并用统一的 CIFAR-100 semantic-hard 60/40 协议检查哪些方向真正改变了表征，而不是只改变了阈值。除特别说明外，测试标签只用于最终描述性统计，没有用于训练、阈值选择或模型选择。详细原始记录见 `analysis/` 目录中的同名实验报告。

### 今天尝试了什么

| 方向 | 思路来源 | 主要结果 | 判断 |
| --- | --- | --- | --- |
| CIFAR-style ResNet stem、冻结 BatchNorm running statistics | CIFAR 小图像常用网络结构和 BN 稳定化思路 | CIFAR stem：AUROC `0.5153 -> 0.4879`；冻结 BN：AUROC `0.5153 -> 0.4836`，known accuracy 明显下降 | 无效，停止作为主线 |
| 直接对 backbone feature 使用 SupCon | Khosla et al. 的 Supervised Contrastive Learning | AUROC `0.5669 -> 0.5011`，unknown rejection `6.27% -> 4.82%`，接受已知准确率下降 | 说明普通类内紧凑目标不能直接解决开放集重叠 |
| MC-Dropout 认知不确定性蒸馏 | Gal and Ghahramani 的 MC Dropout；与已有 uncertainty-head KD 对比 | MC-epistemic 加权 KD 的 AUROC、OSCR 和接受已知准确率变差 | 保留为消融，不作为默认方法；当前不确定性 KD 尚未证明优于标准 KD |
| mixed-pool nnPU 不确定性约束 | Kiryo et al. 的 nnPU 风险估计 | 单次试验 AUROC `0.5445 -> 0.5819`，但 calibrated unknown rejection 和 OSCR 没有稳定提升；干净三 seed 结果仍是混合 | 有排序信号，但没有解决工作点上的未知拒绝 |
| Gaussian class-conditional NLL、kNN/预测类局部距离等检测分数 | Lee et al. 的 Mahalanobis/OOD 建模和局部 support 思路 | NLL AUROC `0.4785 -> 0.4911`；若干 kNN 组合改善 AUROC 或候选纯度，但 FPR95、known coverage 与 unknown rejection 不稳定 | 仅改变分数，不能替代表征学习；保留为对照 |
| hybrid/local feature boundary、candidate-gated feature separation | ARPL/VOS 的类边界与异常特征动机；可靠候选后再施加表征约束 | seed 42、123、3407 的结果方向不完全一致；部分实验改善 AUROC/特征距离，但 unknown rejection 仍约 `4%–6%` | 有候选价值，暂不升为默认方法 |
| full-data 与训练轮数检查 | 排除数据量不足和欠训练造成的假象 | 使用完整已知训练集比只用 1200 张更好；但 5 -> 10 epoch 的完整测试中，KNN AUROC `0.5732 -> 0.5641`，unknown rejection `0.1140 -> 0.0585`，Mahalanobis unknown rejection `0.0903 -> 0.0588` | 数据规模重要，单纯增加 epoch 无效 |
| class-wise KNN support-boundary loss + warm-up/ramp | SCAN 的邻域一致性、局部 support 约束，以及半监督学习中先稳定表征再逐步使用伪标签的思想 | 三个 seed 的完整 10000 张测试均改善 AUROC/FPR95/OSCR；但 seed 45 的 unknown rejection 略降 | 目前最有希望的候选，但仍不是已解决方案 |

### 当前最有价值的候选结果

候选方法只相对 matched baseline 增加 `alpha_discovery_knn_boundary=0.1`、两轮 warm-up 和两轮线性 ramp，其余 teacher、student、数据划分、检测器、校准规则和测试集固定。完整测试结果如下：

| Seed | AUROC baseline -> candidate | FPR95 baseline -> candidate | Known acceptance baseline -> candidate | Unknown rejection baseline -> candidate |
| --- | --- | --- | --- | --- |
| 43 | `0.5652 -> 0.5988` | `0.8910 -> 0.8570` | `0.9212 -> 0.9458` | `0.0875 -> 0.0918` |
| 44 | `0.5584 -> 0.6016` | `0.8790 -> 0.8357` | `0.9483 -> 0.9510` | `0.0598 -> 0.0700` |
| 45 | `0.5928 -> 0.6036` | `0.8672 -> 0.8480` | `0.9255 -> 0.9327` | `0.1058 -> 0.1020` |
| mean | `0.5721 -> 0.6013` | `0.8791 -> 0.8469` | `0.9317 -> 0.9432` | `0.0844 -> 0.0879` |

这组结果的可取之处是：改进不只来自重新调阈值。全测试表征诊断中，最近已知训练样本距离和分类器原型距离的 AUROC/重叠度在多数 seed 上向正确方向变化，说明 support-boundary loss 确实影响了特征空间。它仍然不能被表述为“解决了未知检测”：AUROC 只有约 `0.60`，特征直方图重叠仍约 `0.83–0.86`，且未知拒绝率在 seed 45 没有提升。

### 今天的最终判断

1. **已经排除的方向**：只换 stem、冻结 BN、直接把 SupCon 加到 backbone、单纯增加 epoch，以及只替换 ODIN/Mahalanobis/NLL/kNN 分数，都不能稳定解决已知/未知重叠。
2. **有研究价值但不能夸大的方向**：nnPU、candidate-gated feature separation、纯未知 Energy、consensus/EMA 和局部 kNN 分数有局部信号，但跨 seed 或工作点指标不稳定；它们应继续作为消融或辅助机制。
3. **当前首选候选**：KNN support-boundary loss 的 warm-up/ramp 版本。下一步应在固定第三方 split 或更多 seed 上复核，并优先检查其对已知类误拒、类别条件 support 半径和未知类别分布的影响，而不是继续调阈值。
4. **项目状态**：代码框架、标准 KD、可选不确定性 KD、开放集检测、候选筛选和聚类流程均可运行；但“基于不确定性知识蒸馏的新类发现”仍是研究中的实验框架，不应把当前 KNN 边界候选误写成已经完成的最终算法。蒸馏和不确定性模块仍需在相同协议下做 CE / 标准 KD / uncertainty KD 的多 seed 消融，联合新类发现模块也还没有完成完整 UNO/SimGCD 式周期伪标签训练。

本节对应的详细记录：

- `analysis/knn_boundary_followup_s43_20260930.md`
- `analysis/raw_feature_supcon_pilot_s42_20260930.md`
- `analysis/mc_epistemic_kd_pilot_s42_20260930.md`
- `analysis/mixed_pool_nnpu_uncertainty_pilot_s42_20260930.md`
- `analysis/semantic_hard_gaussian_score_and_data_scale_20260930.md`
- `analysis/stem_and_bn_representation_pilots_s42_20260930.md`
- `analysis/candidate_feature_sep_recheck_s123_20260930.md`
- `analysis/candidate_feature_sep_recheck_s3407_20260930.md`

## 主要问题与处理方向

### 2026-10-01：KNN support-boundary 连续权重尝试

为处理 mixed discovery pool 中候选污染的问题，新增可选参数
`--discovery-knn-soft-weighting`。它参考 FixMatch 的置信度加权、Mean
Teacher 的稳定模型和 SCAN 的邻域一致性，只对已经通过候选门控的样本按风险、邻域一致性和 EMA/student 一致性连续加权；默认关闭，旧实验不受影响。

在 CIFAR-100 semantic-hard 60/40、seed=43、完整 10000 张测试和与现有
hard KNN warm-up/ramp 完全相同的协议下，soft 版本结果为：AUROC `0.5991`、
FPR95 `0.8582`、OSCR `0.3351`、known acceptance `0.9385`、unknown rejection
`0.0938`。hard 版本为 `0.5988 / 0.8570 / 0.3308 / 0.9458 / 0.0918`。

特征诊断显示，soft 版本的 classifier-prototype 距离 AUROC/重叠从
`0.5956/0.8555` 改善到 `0.6105/0.8187`，但最近已知训练样本距离从
`0.5990/0.8482` 变为 `0.5940/0.8490`，最终检测 AUROC 几乎不变。因此它只
改善了部分全局原型几何，未解决局部 support overlap；当前保留为可选消融，
不设为默认主方法。详细记录见
`analysis/knn_boundary_soft_weighting_pilot_s43_20261001.md`。

### 2026-10-01：所有已知类局部 support 的 kNN 检测对照

此前 `predicted_class_knn_distance` 只计算模型预测类别内的 kNN 距离；当未知样本被
高置信度错分到某个已知类时，可能漏掉它在另一个已知类 support 附近的情况。本轮新增
所有已知类别逐类计算 kNN 距离、再取最小值的检测信号：`normalized_entropy_min_class_knn`。
它只改变检测评分，不改变学生 checkpoint、数据划分、训练损失或阈值校准协议。

在 seed=43/44 的 CIFAR-100 semantic-hard 60/40、完整测试集、MC=4、95% known coverage
协议下，旧预测类 kNN 到新方法的结果如下：

| seed | AUROC | FPR95 | OSCR | known acceptance | unknown rejection | accepted-known accuracy |
|---:|---:|---:|---:|---:|---:|---:|
| 43 | 0.5991 -> **0.6042** | 0.8582 -> **0.8560** | 0.3351 -> **0.3405** | 0.9385 -> 0.9070 | 0.0938 -> **0.1468** | 0.4729 -> **0.4859** |
| 44 | 0.6016 -> **0.6061** | 0.8357 -> **0.8315** | 0.3475 -> **0.3528** | 0.9510 -> 0.9418 | 0.0700 -> **0.0878** | 0.4791 -> **0.4843** |

两个 seed 的排序指标和未知拒绝率方向一致改善，说明“只看预测类 support”确实可能造成漏检；
但提升幅度有限，seed=43 的工作点改善部分受到验证集阈值尺度变化影响，不能认为核心问题已经解决。
该方法目前作为可选评分器保留，并在 `--knn-ood` 时进入自动评分候选，不替换默认评分器。详细记录见
`analysis/min_class_knn_support_score_pilot_20261001.md`。后续重点应回到训练阶段的已知/未知表征分离
或专门开放集检测头，而不是继续堆叠检测后处理分数。

### 2026-10-01：联合新类发现权重稳定化尝试

针对 mixed discovery pool 中 novel prototype 权重快速衰减和自举错误的问题，本轮比较了
四种训练权重：原始 `joint_novel_mass`、增加 `--joint-novel-weight-floor 0.05`、使用
EMA 模型计算 novel mass，以及只使用已知分类 residual `1-max softmax(known logits)`。
floor 参数和日志 `joint_novel_weight_min` 已加入代码，但默认值仍为 `0`，不会改变历史配置。

实验固定为 CIFAR-100 semantic-hard 60/40、seed=43、预训练 ResNet-34/ResNet-18、1200/300/1200/1000
样本、2 epoch、mixed pool、相同 `unified_novel_mass` 检测和 95% known coverage 校准：

| 方法 | AUROC | FPR95 | OSCR | known acceptance | unknown rejection | accepted-known accuracy |
|---|---:|---:|---:|---:|---:|---:|
| novel mass, floor=0 | 0.5503 | 0.8976 | 0.1733 | 0.9480 | 0.0727 | 0.2521 |
| novel mass, floor=0.05 | 0.5258 | 0.8927 | 0.1729 | 0.9642 | 0.0156 | 0.2513 |
| EMA novel mass | 0.5439 | 0.9138 | 0.1658 | 0.9528 | 0.0857 | 0.2423 |
| known residual | **0.5700** | 0.9122 | 0.1642 | 0.9659 | 0.0416 | 0.2306 |

这组 2026-10-01 结果是早期探索记录，不应直接作为当前权重实现的结论：后续梯度图审计发现
当时的 residual 权重没有 detach；其中 residual 行及其结论属于旧梯度语义，不能代表修正后的
detached residual。novel-mass 的早期数值仍可作为当时配置下的历史结果，但不证明它适合与
其他损失组合。修正后的 residual 已在 2026-10-12 用两个 seed 重新配对复核，结论见本 README
后面的“Joint residual re-audit”。floor/EMA 旧结果不进入默认主方法。详细记录见
`analysis/joint_weight_stability_pilot_20261001.md`。下一步应停止叠加 novel 权重变体，转向显式的
known-vs-unknown 表征或拒绝头，并把未知检测和新类聚类分开验证。

### 1. 未知检测能力不足

原因可能包括已知分类准确率不足、已知与未知分数分布重叠、不确定性没有校准、特征空间类间分离不足以及阈值策略较简单。

建议先固定训练协议，系统比较 MSP、ODIN、Energy、熵、原型距离和 Mahalanobis 分数，并检查温度校准、ECE、可靠性图和已知 / 未知分数分布。当前代码已经提供两类 Energy 训练：一类基于已知样本生成的伪未知样本，另一类基于纯未知 discovery pool 的 `discovery_energy`。前者已经验证只有小幅 AUROC/AUPR 提升，后者更接近 Outlier Exposure 和新类发现训练设定，需要继续跑对比实验确认是否真正提升未知拒绝率。本次新增的 ODIN 分数参考 Liang 等人的 ODIN 思路，通过温度缩放和输入微扰放大已知 / 未知置信度差异，适合作为当前未知检测短板的低成本强基线。

可参考 Liang 等人的 ODIN、Lee 等人的 Mahalanobis OOD Detection、Liu 等人的 Energy-based OOD Detection、Hendrycks 等人的 Outlier Exposure，以及 Vaze 等人的 Open-Set Recognition 工作。当前实验说明：单纯替换检测分数收益有限，后续更应优先改善特征空间和训练协议。

### 2. 候选池污染严重

当前聚类对象是“被检测为未知的所有样本”，其中包括误拒的已知样本。因此聚类指标低不一定完全是聚类算法的问题。

代码已经记录 candidate purity，并同时报告整个候选池和真实未知子集的聚类结果。后续应先提升候选池纯度，再解释聚类指标；同时固定报告 oracle-K 和 auto-K，不能只报告 oracle-K。

### 3. auto-K 估计不可靠

当前 auto-K 的搜索上限已经改为命令行参数 `--max-auto-clusters`，默认值为 50，因此在 CIFAR-100 的 40 个未知类设置下，搜索范围不再被固定的 20 截断。代码和测试已验证搜索可以超过 20。

但“搜索范围允许到 40”不等于模型能够正确估计出 40。当前 auto-K 仍只依据候选池几何结构选择 K，且候选池本身可能混入误拒的已知样本；因此仍需在不使用未知标签的前提下比较 silhouette、CH、DB、稳定性和密度聚类方法。oracle-K 只能作为聚类能力上限，不能作为最终无监督结果。正式实验必须同时报告 `--cluster-k oracle` 和 `--cluster-k auto`，并记录估计 K。

### 4. 不确定性蒸馏尚未被充分验证

目前训练时使用辅助不确定性头的输出对 KL 和特征蒸馏进行加权；测试时还使用 MC Dropout 的预测熵和认知不确定性。两者是不同的不确定性信号，不能简单当作同一个量。

后续应在完全相同的设置下比较 CE、标准 KD、不确定性 KD，并比较 `raw` / `mean_normalized` 权重和 confidence / classification-error / margin 目标，至少运行 3 个随机种子。如果不确定性 KD 没有稳定提升，应如实记录为未验证，而不是强行宣称有效。

可参考 Hinton 等人的 Knowledge Distillation、Gal and Ghahramani 的 MC Dropout，以及 Kendall and Gal 关于不确定性分解的工作。

### 5. 特征空间仍不够适合开放集检测

当前检测端的 ODIN、Energy、Mahalanobis 等方法只能带来有限变化，说明已知/未知特征本身仍高度重叠。代码已经新增 proxy contrastive loss 作为特征改进方向：相比 SupCon，它不要求一个 batch 内出现同类正样本，而是使用类别代理提供稳定的类间负样本。

后续应在固定 CIFAR-100 协议下比较 `--alpha-proxy 0`、`0.05`、`0.1`、`0.2`，并同时观察 known accuracy、AUROC、FPR95、candidate purity。如果 proxy loss 只提升分类准确率但不提升未知检测，也应如实记录。

### 6. mixed discovery pool 不能直接全部当作未知

纯未知 discovery pool 上的 Energy 约束是受控上限实验，但真实无标签池可能同时包含已知和未知样本。代码现在增加了选择性未知训练：每个 discovery batch 根据当前模型的高熵 / 低置信度 / 高 Energy 样本筛选 top-ratio，只对筛出的候选施加 unknown 或 Energy 约束，并记录 `discovery_selected_ratio`。该方法参考 Outlier Exposure 的异常暴露思想、FixMatch/半监督学习的高置信筛选思想，以及 GCD 的无标签池建模思路，已通过 toy smoke test，并完成 CIFAR 快速消融；当前结果显示它能略降 FPR95、略提候选池纯度，但会降低已知分类准确率和 AUROC。

为处理“选择性样本早期不可靠”的问题，代码进一步加入了 warmup/ramp：训练前期先不启用 selective unknown/energy，等已知分类和特征空间相对稳定后再逐步增加权重。一次 CIFAR-100 快速消融表明它没有带来改善，说明当前主要瓶颈不只是“启用太早”，还包括选择规则本身不能稳定筛出未知样本。

当前更有价值的改动是 `--discovery-select-mode consensus`：它不只看一个分数，而是让熵、1-MSP、Energy 和辅助不确定性共同投票筛选疑似未知样本。快速实验中，consensus 的实际选择比例约 `0.17–0.18`，低于设定的 `0.25`，说明它确实更保守；最终 candidate purity 提升到 `0.5200`，known accuracy 提升到 `0.3372`。

进一步参考 Mean Teacher / FixMatch 的稳定教师思想后，代码新增 `--discovery-selection-model ema`。EMA+consensus 的实际选择比例约 `0.11–0.14`，候选池更小、更纯，candidate purity 提升到 `0.5500`，FPR95 降到 `0.8832`，AUROC 达到 `0.5712`；但 known accuracy 降到 `0.2928`，unknown reject rate 降到 `0.0561`。后续小网格实验表明，降低 `--alpha-discovery-selective-energy` 到 `0.03` 或把 `--discovery-select-ratio` 降到 `0.15` 并没有带来稳定提升；`--discovery-ema-decay 0.95` 可以把 known accuracy 略微拉回，但 candidate purity 降到 `0.4902`。因此下一步不应继续盲目调小权重，而应考虑更精细的动态权重、按置信度加权的 selective energy，或者加入 kNN 邻域一致性筛选。

### 7. 还不是完整端到端新类发现

目前 discovery pool 主要用于双视图表示学习，测试时仍然是检测后聚类。还没有把聚类伪标签、未知类分类头和周期性伪标签更新纳入统一训练。

后续可以参考 Deep Embedded Clustering、Deep Transfer Clustering 和 UNO 等方法，逐步加入高置信伪标签、聚类一致性损失和周期性更新，但必须先验证 discovery pool 本身确实改善检测和聚类，避免一次加入过多模块。

## 文献依据与当前实现边界

下面的文献用于确定实验设计和改进方向，不表示当前代码已经完整复现这些论文。

- Hinton et al., Distilling the Knowledge in a Neural Network (2015)：采用软化 logits、温度系数和 KL 散度作为标准知识蒸馏基线。当前代码的 distillation_loss 已实现标准 KL，并可用教师不确定性对每个样本的蒸馏权重进行调节。
- Gal and Ghahramani, Dropout as a Bayesian Approximation (ICML 2016)：使用 MC Dropout 的多次随机前向估计预测熵和认知不确定性。当前代码将它作为检测端的不确定性基线，但它和训练时的辅助不确定性头不是同一个信号，需要分开做消融。
- Kendall and Gal, What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision? (NeurIPS 2017)：区分数据噪声导致的偶然不确定性和模型未知导致的认知不确定性。当前代码有辅助 uncertainty head 和 MC Dropout 估计，但还没有完成严格的偶然 / 认知不确定性分解实验。
- Liang et al., Enhancing The Reliability of Out-of-distribution Image Detection in Neural Networks (ODIN, ICLR 2018)：温度缩放加输入微扰可以作为低成本 OOD 检测基线。当前代码已支持 odin_msp；已有快速实验显示收益有限，因此它目前是对照方法，不是主改进方向。
- Lee et al., A Simple Unified Framework for Detecting OOD Samples and Adversarial Attacks (NeurIPS 2018)：使用类别条件高斯分布和 Mahalanobis 距离建模特征空间。当前代码实现 diagonal/shared covariance 两种形式，但 shared covariance 快速实验效果较差，后续重点仍应放在特征学习和协方差估计是否可靠。
- Hendrycks et al., Deep Anomaly Detection with Outlier Exposure (ICLR 2019)：通过辅助异常数据训练模型降低异常样本置信度。它支持纯未知 discovery pool 的 Energy 约束，但不能直接证明 mixed pool 的每个样本都是未知，因此当前代码只允许对纯 unknown 池使用全量 unknown/Energy 约束。
- Han et al., Learning to Discover Novel Visual Categories via Deep Transfer Clustering (ICCV 2019)：联合利用已知类监督信号和未知类聚类结构。它说明仅在最终阶段对候选特征做 KMeans 不足以完成新类发现，后续应考虑训练期的聚类一致性和伪标签更新。
- Van Gansbeke et al., SCAN (ECCV 2020)：利用近邻一致性约束学习类别结构。当前新增的 kNN 邻域筛选直接借鉴这一思路：样本本身被多个风险指标选中后，只有其邻域也有足够候选样本时才保留。
- Han et al., AutoNovel (ICLR 2020)：强调样本对关系、排序统计和新类结构，而不是只依赖单样本置信度。它提示当前的 consensus/EMA 仍只是候选筛选机制，后续可增加样本间关系学习。
- Sohn et al., FixMatch (NeurIPS 2020)：只对高置信伪标签使用无监督损失，避免把不可靠样本强行加入训练。当前代码的 selective unknown/energy、consensus 和 EMA selection model 均属于这一思想的开放集改写，但尚未实现按置信度连续加权的 loss。
- Fini et al., A Unified Objective for Novel Class Discovery (UNO, ICCV 2021)：将已知分类、未知类伪标签学习和类别均衡放在统一目标中。当前代码还没有 UNO 式未知分类头、均衡分配和周期性伪标签更新，这也是从两阶段流程走向统一新类发现的主要缺口。
- Caron et al., Emerging Properties in Self-Supervised Vision Transformers (DINO, ICCV 2021)：teacher-student 自蒸馏可以产生更有类别结构的表征。当前项目暂不替换 backbone，仅吸收其 teacher-student 稳定表征的思路，避免一次引入过大的结构变化。
- Vaze et al., Generalized Category Discovery (CVPR 2022)：无标签池可能同时含已知类和未知类，不能把 discovery pool 全部视为未知。它是当前 mixed pool、candidate purity、consensus 和 EMA 筛选设计的主要依据。
- Wen et al., SimGCD (ICCV 2023)：通过自蒸馏、伪标签和统一分类空间在训练阶段学习 novel structure。当前代码还未实现完整 SimGCD/UNO 目标，只把 discovery pool 的双视图学习作为过渡模块。

因此，当前方法的选择依据是：KL 蒸馏用于建立可解释的 KD 基线；Energy/MSP/ODIN/Mahalanobis 用于检测对比；consensus、EMA 和 kNN 用于降低 mixed pool 的候选污染；KMeans 主要作为简单可复现的聚类基线。选择这些技术是为了逐步验证单个假设，而不是声称它们天然优于所有替代方法。

## 2026-09-29：CIFAR-style ResNet stem 尝试

### 修改内容

当前代码新增了可选参数：

```powershell
--cifar-stem
```

启用后，ResNet 使用 `3×3、stride=1、padding=1` 的首层，并移除 ImageNet ResNet 默认的初始 max-pooling。对于 CIFAR-100 的 `32×32` 原始图像，原来的 ImageNet 风格首层和池化会较早降低空间分辨率；CIFAR 风格 stem 的目的，是尽量保留局部结构，从表征学习角度缓解已知类与未知类特征重叠。

该实现仍然支持预训练权重：启用预训练时，将原首层权重插值到 `3×3` 后初始化新首层。这个初始化方式是工程适配，不是某篇论文的完整复现；原有默认配置不变，因此历史实验仍可复现。

### 已完成的检查

- `python -m compileall -q novel_discovery train.py`：通过；
- toy 数据检查和 CIFAR stem 模型前向：通过；
- 项目测试：`96 passed`；
- CIFAR-100 60/40、seed=42、预训练 ResNet-34 教师、3 epochs、1200/300/1000 样本的 CIFAR-stem 教师训练已正常完成并保存 checkpoint，best validation accuracy 为 `0.1233`。

学生训练和最终 discover 对照尚未完成，因此目前只能确认代码可运行，不能声称 CIFAR stem 已改善未知检测。下一步应在相同教师/学生结构、相同 seed、数据预算、损失、评分器和 known-only 阈值校准下，与原 ImageNet stem 做配对比较，并同时报告 AUROC、FPR95、OSCR、known accuracy、known acceptance、unknown rejection，以及 known/unknown 分数分位数。

### 相关先行对照与当前判断

在继续修改结构前，已先复核了预训练 encoder 学习率方向：

- seed=42 的 `encoder_lr_scale=0.1` pilot，相对于原始 ImageNet stem baseline，AUROC 从 `0.6026` 到 `0.6194`，FPR95 从 `0.8683` 到 `0.8512`，固定测试集 95% known coverage 的事后 unknown rejection 从 `6.65%` 到 `9.03%`；但 known accuracy 从 `0.3987` 降到 `0.3678`，OSCR 也下降；
- seed=123 的 `encoder_lr_scale=0.1` 对照，AUROC 为 `0.6309`，baseline 为 `0.6479`；FPR95 为 `0.8375`，baseline 为 `0.8268`；固定 95% known coverage 的 unknown rejection 为 `10.85%`，baseline 为 `10.60%`；known accuracy 从 `0.4750` 降到 `0.4428`；
- 完全冻结 encoder 的 seed=123 对照进一步下降到 AUROC `0.5826`、FPR95 `0.8890`、unknown rejection `6.48%`、known accuracy `0.2768`。

因此，降低或冻结 encoder 学习率目前没有稳定、无代价地解决特征重叠，不能修改为默认方案。CIFAR stem 也必须经过学生训练和检测对照后再决定是否保留为有效方法；如果它只提高已知分类而不提高固定 known coverage 下的未知拒绝，就应作为结构消融，而不是项目主方法。

## 本轮代码修改：kNN 邻域一致性筛选

本轮新增可选参数：

    --discovery-neighbor-filter
    --discovery-neighbor-k 5
    --discovery-neighbor-min-votes 2

启用后，流程变为：

    EMA 或 student 输出
        -> consensus 多指标初筛
        -> projection 特征上的 kNN 邻域一致性过滤
        -> selective unknown / selective energy

它针对的具体问题是：单个样本可能因分类器失误而被判为高风险，但真正的未知类通常会在特征空间形成局部结构。若一个初筛候选的近邻中几乎没有其他候选，则暂不把它用于 unknown/Energy 训练。该机制参考 SCAN 的近邻一致性和 AutoNovel 的样本关系建模，但目前只用于候选筛选，不使用标签，也不等于已经完成聚类伪标签学习。

训练日志新增：

- discovery_raw_selected_ratio：kNN 过滤前的候选比例；
- discovery_selected_ratio：过滤后的候选比例；
- discovery_neighbor_agreement：初筛候选的平均邻域候选比例。

该开关默认关闭，因此不改变已有实验。下一步应先用 toy 和小规模 CIFAR 做 smoke test，再比较“EMA + consensus”和“EMA + consensus + kNN”的 AUROC、FPR95、known accuracy、unknown reject rate 及 candidate purity。若 kNN 只减少候选数量却没有提高 purity，应调整 k / min-votes 或暂停该方向，而不能仅凭候选变少就判定有效。

本轮已完成 toy smoke test：1 epoch toy 教师训练、带 EMA + consensus + kNN 的学生训练、以及 discover 检测流程均可运行。学生训练日志中，discovery_raw_selected_ratio 为 0.15625，经过 kNN 过滤后的 discovery_selected_ratio 为 0.046875，说明新筛选逻辑确实生效；但 toy 数据和 1 epoch 训练不能证明指标提升，正式有效性仍需在 CIFAR-100 小规模对比和多 seed 实验中验证。

补充的小规模 CIFAR-100 对比实验设置为：known/novel = 60/40，seed = 42，limit-train = 1000，limit-val = 300，limit-test = 1000，limit-discovery = 1000，epochs = 2，teacher 使用已有 ResNet-34 checkpoint，student 为 ResNet-18，检测分数为 normalized_entropy_mahalanobis_diag，聚类特征为 projection_pca + L2 normalize。结果如下：

| 方法 | AUROC | FPR95 | known acc all known | unknown reject | candidate count | candidate purity | auto-K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EMA + consensus | 0.4854 | 0.9490 | 0.0954 | 0.0434 | 55 | 0.3091 | 20 |
| EMA + consensus + kNN | 0.4932 | 0.9441 | 0.0855 | 0.0306 | 39 | 0.3077 | 17 |

这次快速实验说明：kNN 确实让训练期 selective 样本更少，第二轮训练中 discovery_raw_selected_ratio 约为 0.115，过滤后 discovery_selected_ratio 约为 0.018；测试时候选池也从 55 个降到 39 个。但是它没有提升 candidate purity，unknown reject rate 和 known accuracy 反而下降。因此当前 kNN 版本只能说明“更保守”，不能说明“更有效”。后续若继续尝试，应优先调整 k / min-votes 或改成按邻域一致性连续加权的 selective energy；如果多组设置仍不能提升 purity，就应暂停 kNN 作为主线。

soft candidate weighting 已进一步实现为可选训练机制。它参考 FixMatch 的置信度加权、Mean Teacher 的稳定 teacher/student 预测、SCAN 的近邻一致性和 AutoNovel 的样本关系思想：初筛候选仍由风险信号决定，但 candidate_weight 会随风险、邻域一致性和 EMA/student 一致性连续变化；同时新增 weighted Energy-margin loss 和 weighted discovery unknown loss。CIFAR-100 快速实验表明它能减少候选污染，但检测排序指标没有同步提升，说明当前权重公式可能过于保守，后续需要调节邻域平滑温度或加入权重下限，不能直接作为默认方法。

soft candidate weighting 的小规模 CIFAR-100 结果为：candidate purity 从 0.3091 提升到 0.3913，unknown reject rate 从 0.0434 提升到 0.0459，但 AUROC 从 0.4854 降到 0.4805，FPR95 从 0.9490 变差到 0.9589。该结果只能说明候选池纯度有所改善，不能说明开放集检测整体改善。

## 当前三人并行算法分工

三个人同时做算法，但分别负责不同的机制，避免直接修改同一核心文件。每个人从最新 `main` 创建自己的分支，完成单元测试和轻量 smoke test 后再合并。

| 角色 | 算法方向 | 主要文件范围 | 直接对应的问题 |
| --- | --- | --- | --- |
| 负责人 | 联合新类发现与原型分配 | `novel_discovery/joint_discovery.py`、可新增 `novel_head.py`、`train.py` 的接入、独立测试 | 目前主要是检测后聚类，未知类结构没有在训练期学习 |
| 同学 1 | 不确定性感知知识蒸馏 | `novel_discovery/losses.py`、可新增 `uncertainty_kd.py`、独立测试 | 不确定性 KD 尚未证明稳定优于普通 KD，蒸馏权重还需校准 |
| 同学 2 | 未知检测与候选筛选/聚类 | 可新增 `novel_discovery/discovery_selection.py`、检测和聚类评测脚本、独立测试 | AUROC/FPR95 较差，候选池污染严重，auto-K 不可靠 |

### 负责人：联合新类发现与原型分配

负责人负责把未知类结构学习真正放进训练目标，而不是只做最后的 KMeans：

- 维护 `NovelPrototypeHead`、balanced assignment、双视图一致性和近邻一致性；
- 参考 UNO 的类别均衡分配、SimGCD 的自蒸馏、SCAN 的近邻一致性，逐步加入周期性伪标签更新和 prototype 稳定化；
- 通过 `train.py` 接入已知分类、蒸馏与 novel discovery loss，并保留 `--joint-discovery` 作为可关闭开关；
- 训练阶段只能使用 train/discovery pool，不能使用测试集未知标签；
- 对比“检测后 KMeans”与“训练期联合 novel head”，报告 AUROC、FPR95、known accuracy、candidate purity、NMI 和 ARI。

参考方法：Fini et al., UNO (ICCV 2021) 的 balanced assignment；Wen et al., SimGCD (ICCV 2023) 的 self-distillation 与统一分类空间；Van Gansbeke et al., SCAN (ECCV 2020) 的 nearest-neighbor consistency；Han et al., Deep Transfer Clustering (ICCV 2019) 的监督特征迁移；Vaze et al., GCD (CVPR 2022) 的 known/novel 混合评测协议。

当前已完成最小版本：`NovelPrototypeHead`、UNO 风格近似均衡分配、SimGCD 风格双视图 consistency、SCAN 风格 neighbor consistency，并已通过 toy 与小规模 CIFAR smoke test。尚未完成完整 UNO/SimGCD 的周期性伪标签更新和严格的 novel head 评测。

### 同学 1：不确定性感知知识蒸馏

- 在 `losses.py` 或独立 `uncertainty_kd.py` 中实现并比较标准 KL、教师不确定性加权 KL、特征蒸馏和不确定性校准；
- 参考 Hinton et al. 的温度 KL 蒸馏、Kendall and Gal 的 aleatoric/epistemic 不确定性区分、Gal and Ghahramani 的 MC Dropout、Liu et al. 的 Energy 分数；
- 检查不确定性权重的范围、归一化、截断、空 batch 和梯度传播，不改变未知检测和聚类主流程；
- 通过 CE、普通 KD、不确定性 KD 三组消融，报告 known accuracy、ECE、AUROC、FPR95 和多 seed 均值。

建议分支：`lky-uncertainty-losses`。只提交损失函数、独立模块和对应测试，不修改 `joint_discovery.py`。

### 同学 2：未知检测与候选筛选/聚类

- 新增独立的 `discovery_selection.py` 或评测脚本，改进 consensus、EMA、kNN、soft weighting 和 auto-K；
- 参考 Vaze et al. 的 GCD 混合无标签池设定、Tarvainen and Valpola 的 Mean Teacher、Sohn et al. 的 FixMatch 置信度筛选、SCAN 的邻域一致性、AutoNovel 的样本关系建模；
- 重点比较 hard filter 与 soft weight，分析候选池纯度、unknown reject rate、AUROC、FPR95、silhouette、NMI 和 ARI；
- 检查空候选、小 batch、`k > batch size` 和 auto-K 边界，默认参数保持当前行为，所有新策略都用显式开关开启；
- 不修改 `losses.py` 和 `joint_discovery.py`，如果需要训练接入，先提交独立接口，由负责人统一合并。

建议分支：`qiyuhan-discovery-selection`。只提交候选筛选、检测/聚类评测和对应测试。

### 并行协作规则

- 三个人都从最新 `main` 建分支，不提交数据集、`.pt` 权重和大型运行目录；
- 负责人拥有 `train.py` 的最终接入权；同学 1 不改 `joint_discovery.py`，同学 2 不改 `losses.py` 或 `joint_discovery.py`；
- 每个方向先提供独立函数和测试，再做主流程接入；
- 合并后统一运行 `compileall`、全量单元测试和固定协议的多 seed 消融，不能仅凭单次 smoke test 宣称有效。

## 推荐实验协议

1. 固定 CIFAR-100 60/40 划分、backbone、输入尺寸、epoch、batch size、优化器、阈值策略和评分方式。
2. 使用同一个教师模型比较 CE、标准 KD、不确定性 KD、特征 KD 和完整模型。
3. 先进行单模块消融，再测试 discovery pool；不要同时改变多个模块。
4. 每个主要实验至少运行 3 个 seed，报告 mean ± std。
5. 检测报告 AUROC、AUPR、FPR95、OSCR、known accuracy、known accept rate 和 unknown reject rate。
6. 聚类同时报告候选池纯度、candidate pool 全体聚类结果、真实未知子集结果、oracle-K 和 auto-K。
7. 记录模型参数量、推理时间；比较 ResNet-18 与 MobileNetV3-Small 时保持训练和检测协议一致。

## 运行方法

安装依赖：

```bash
pip install -r requirements.txt
```

检查数据划分：

```powershell
python train.py inspect_data --dataset cifar100 --data-root .\data --download `
  --num-known 60 --seed 42 --split-path .\splits/cifar100_60_40.json
```

如果使用本地 ImageFolder 版 CIFAR-100，可采用如下结构：

```text
CIFAR-100-dataset-main/
  train/
  test/
```

检查 ImageFolder 双目录划分：

```powershell
python train.py inspect_data --dataset imagefolder `
  --data-root .\CIFAR-100-dataset-main `
  --num-known 60 --seed 42 `
  --split-path .\splits/cifar100_60_40.json `
  --image-size 64 --num-workers 0
```

训练教师模型：

```powershell
python train.py train_teacher --dataset cifar100 --data-root .\data `
  --num-known 60 --seed 42 --split-path .\splits/cifar100_60_40.json `
  --backbone resnet34 --pretrained --image-size 64 --batch-size 64 `
  --epochs 15 --work-dir .\runs\teacher `
  --teacher-ckpt .\runs\teacher\teacher.pt --device auto
```

训练学生模型：

```powershell
python train.py train_student --dataset cifar100 --data-root .\data `
  --num-known 60 --seed 42 --split-path .\splits/cifar100_60_40.json `
  --backbone resnet18 --teacher-backbone resnet34 --student-backbone resnet18 `
  --pretrained --image-size 64 --batch-size 64 --epochs 15 `
  --teacher-ckpt .\runs\teacher\teacher.pt `
  --student-ckpt .\runs\student\student.pt `
  --work-dir .\runs\student --device auto
```

在已知数据生成的伪未知样本上启用 Energy 分离损失：

```powershell
python train.py train_student --dataset cifar100 --data-root .\data `
  --num-known 60 --seed 42 --split-path .\splits/cifar100_60_40.json `
  --backbone resnet18 --teacher-backbone resnet34 --student-backbone resnet18 `
  --pretrained --alpha-energy 0.1 --energy-margin 1.0 `
  --teacher-ckpt .\runs\teacher\teacher.pt `
  --student-ckpt .\runs\student_energy\student.pt `
  --work-dir .\runs\student_energy --device auto
```

`--alpha-energy 0` 时保持原有训练行为。该版本使用的是伪未知样本，后续还需要增加真正的辅助异常数据协议，才能严格复现 Outlier Exposure。

启用 proxy contrastive loss 改善已知类特征结构：

```powershell
python train.py train_student --dataset cifar100 --data-root .\data `
  --num-known 60 --seed 42 --split-path .\splits/cifar100_60_40.json `
  --backbone resnet18 --teacher-backbone resnet34 --student-backbone resnet18 `
  --pretrained --alpha-proxy 0.1 --proxy-temperature 0.1 `
  --teacher-ckpt .\runs\teacher\teacher.pt `
  --student-ckpt .\runs\student_proxy\student.pt `
  --work-dir .\runs\student_proxy --device auto
```

`--alpha-proxy 0` 时保持原有训练行为。该功能目前只是可选特征学习模块，需要和 CE / KD / SupCon 在同一协议下做消融对比后才能判断是否有效。

启用负责人实现的联合新类发现实验版：

```powershell
python train.py train_student --dataset cifar100 --data-root .\data `
  --num-known 60 --seed 42 --split-path .\splits/cifar100_60_40.json `
  --backbone resnet18 --teacher-backbone resnet34 --student-backbone resnet18 `
  --pretrained --discovery-pool --discovery-pool-mode mixed `
  --limit-discovery 1000 --joint-discovery --joint-num-novel 40 `
  --joint-head-temperature 0.2 `
  --alpha-joint-discovery 0.2 --joint-confidence-threshold 1.0 `
  --alpha-joint-consistency 1.0 --alpha-joint-balance 0.1 `
  --alpha-joint-neighbor 0.1 --joint-neighbor-k 5 `
  --teacher-ckpt .\runs\teacher\teacher.pt `
  --student-ckpt .\runs\student_joint\student.pt `
  --work-dir .\runs\student_joint --device auto
```

该命令必须带 `--discovery-pool`，因为 novel prototype 只在训练期的无标签 discovery pool 上学习。`--joint-confidence-threshold` 是相对均匀分布的置信度阈值，不是普通的最大 softmax 概率；当前模块只用于验证训练期 novel prototype 是否能学习结构，不能替代最终的检测和聚类评测。

如果使用 GCD/SimGCD 风格的混合无标签池，可将训练命令中的联合空间改为：

```text
--discovery-pool-mode mixed --joint-space unified
```

该模式同时学习已知和未知的统一 logits，但仍需通过消融实验确认它是否优于只学习 novel prototype 的模式。

候选门控为实验开关，当前不建议直接作为默认方法：

```text
--joint-candidate-gating
--joint-candidate-mode entropy_uncertainty
--joint-candidate-soft-weighting
--joint-candidate-weight-floor 0.05
--discovery-selection-model ema
```

hard gate 会丢弃非候选样本，soft weighting 会保留全部样本但按风险连续加权；两者都需要和无门控版本进行同协议比较。

加载联合 head 并评估 prototype 分数：

```powershell
python train.py discover --dataset cifar100 --data-root .\data `
  --num-known 60 --num-novel 40 --split-path .\splits/cifar100_60_40.json `
  --student-ckpt .\runs\student_joint\student.pt `
  --novel-head-ckpt .\runs\student_joint\novel_head.pt `
  --score-mode novel_entropy --cluster-feature novel_pca `
  --cluster-k oracle --cluster-pca-dim 16 --cluster-normalize `
  --work-dir .\runs\student_joint_detect --device auto
```

`novel_msp` 和 `novel_entropy` 只在联合 head 已经形成稳定 prototype 结构时有意义；当前它们仍是实验性分数，必须与原有 Energy、Mahalanobis 等分数做同协议消融。

启用 discovery pool 的 NT-Xent 表示学习：

```powershell
python train.py train_student --dataset cifar100 --data-root .\data `
  --num-known 60 --seed 42 --split-path .\splits/cifar100_60_40.json `
  --backbone resnet18 --teacher-backbone resnet34 --student-backbone resnet18 `
  --pretrained --discovery-pool --discovery-pool-mode mixed `
  --limit-discovery 5000 --alpha-discovery 0.1 --discovery-loss nt_xent `
  --teacher-ckpt .\runs\teacher\teacher.pt `
  --student-ckpt .\runs\student_discovery\student.pt `
  --work-dir .\runs\student_discovery --device auto
```

注意：混合 discovery pool 只能使用双视图一致性或 NT-Xent，不能启用 `--alpha-discovery-unknown` 或 `--alpha-discovery-energy`。纯未知池可以用于受控上限实验，但不能直接代表完全真实的无标签场景。

在 mixed discovery pool 上启用选择性未知 Energy 约束：

```powershell
python train.py train_student --dataset cifar100 --data-root .\data `
  --num-known 60 --seed 42 --split-path .\splits/cifar100_60_40.json `
  --backbone resnet18 --teacher-backbone resnet34 --student-backbone resnet18 `
  --pretrained --discovery-pool --discovery-pool-mode mixed `
  --limit-discovery 4000 --alpha-discovery 0.05 `
  --alpha-discovery-selective-energy 0.1 `
  --discovery-selective-warmup-epochs 1 `
  --discovery-selective-ramp-epochs 2 `
  --discovery-select-ratio 0.25 --discovery-select-mode entropy_uncertainty `
  --teacher-ckpt .\runs\teacher\teacher.pt `
  --student-ckpt .\runs\student_selective_discovery\student.pt `
  --work-dir .\runs\student_selective_discovery --device auto
```

选择性版本不会把 mixed discovery pool 的全部样本都当作未知，只会对当前模型认为最像未知的一部分样本施加约束。`warmup=1, ramp=2` 表示第 1 轮不使用 selective loss，第 2、3 轮逐步增加到完整权重。正式实验时需要和只使用 `--alpha-discovery` 的 mixed baseline，以及不加 warmup/ramp 的 selective 版本对比。

如果重点是提高候选池纯度，可以使用 consensus 筛选：

```powershell
python train.py train_student --dataset cifar100 --data-root .\data `
  --num-known 60 --seed 42 --split-path .\splits/cifar100_60_40.json `
  --backbone resnet18 --teacher-backbone resnet34 --student-backbone resnet18 `
  --pretrained --discovery-pool --discovery-pool-mode mixed `
  --limit-discovery 4000 --alpha-discovery 0.05 `
  --alpha-discovery-selective-energy 0.05 `
  --discovery-select-ratio 0.25 --discovery-select-mode consensus `
  --teacher-ckpt .\runs\teacher\teacher.pt `
  --student-ckpt .\runs\student_consensus\student.pt `
  --work-dir .\runs\student_consensus --device auto
```

consensus 不保证固定选取 ratio 比例的样本；它会根据多个风险信号的一致程度实际选取更少的候选，因此更适合优先控制候选池污染。

如果希望用更稳定的 EMA 学生模型做候选筛选，可以加入：

```powershell
python train.py train_student --dataset cifar100 --data-root .\data `
  --num-known 60 --seed 42 --split-path .\splits/cifar100_60_40.json `
  --backbone resnet18 --teacher-backbone resnet34 --student-backbone resnet18 `
  --pretrained --discovery-pool --discovery-pool-mode mixed `
  --limit-discovery 4000 --alpha-discovery 0.05 `
  --alpha-discovery-selective-energy 0.05 `
  --discovery-select-ratio 0.25 --discovery-select-mode consensus `
  --discovery-selection-model ema --discovery-ema-decay 0.99 `
  --teacher-ckpt .\runs\teacher\teacher.pt `
  --student-ckpt .\runs\student_ema_consensus\student.pt `
  --work-dir .\runs\student_ema_consensus --device auto
```

EMA+consensus 目前更适合提高候选池纯度和降低 FPR95，但会损伤已知分类准确率；正式实验应优先尝试更小的 selective energy 权重。

如果希望让候选样本按可信度参与训练，而不是所有候选等权，可以在上述命令中增加：

    --discovery-soft-weighting
    --discovery-neighbor-k 5
    --discovery-neighbor-temperature 0.5

该选项目前是实验功能。它可能提高 candidate purity，但快速实验尚未证明能同步提高 AUROC 和 FPR95。

在纯未知 discovery pool 上启用 Energy 分离约束：

```powershell
python train.py train_student --dataset cifar100 --data-root .\data `
  --num-known 60 --seed 42 --split-path .\splits/cifar100_60_40.json `
  --backbone resnet18 --teacher-backbone resnet34 --student-backbone resnet18 `
  --pretrained --discovery-pool --discovery-pool-mode unknown `
  --limit-discovery 4000 --alpha-discovery 0.05 `
  --alpha-discovery-energy 0.1 --discovery-loss nt_xent `
  --teacher-ckpt .\runs\teacher\teacher.pt `
  --student-ckpt .\runs\student_discovery_energy\student.pt `
  --work-dir .\runs\student_discovery_energy --device auto
```

运行未知检测和 auto-K 聚类：

```powershell
python train.py discover --dataset cifar100 --data-root .\data `
  --num-known 60 --num-novel 40 --seed 42 `
  --split-path .\splits/cifar100_60_40.json `
  --backbone resnet18 --student-backbone resnet18 --pretrained `
  --student-ckpt .\runs\student\student.pt `
  --work-dir .\runs\discover_auto `
  --score-mode normalized_entropy_mahalanobis `
  --temperature-calibration `
  --cluster-k auto --cluster-method kmeans `
  --cluster-feature projection_pca --cluster-selection composite `
  --cluster-pca-dim 32 --cluster-normalize `
  --mc-samples 8 --device auto
```

运行 ODIN-style MSP 检测基线：

```powershell
python train.py discover --dataset cifar100 --data-root .\data `
  --num-known 60 --num-novel 40 --seed 42 `
  --split-path .\splits/cifar100_60_40.json `
  --backbone resnet18 --student-backbone resnet18 --pretrained `
  --student-ckpt .\runs\student_discovery_energy\student.pt `
  --work-dir .\runs\discover_odin `
  --score-mode odin_msp --odin-epsilon 0.0005 --odin-temperature 1000 `
  --cluster-k auto --cluster-method kmeans `
  --cluster-feature projection_pca --cluster-selection composite `
  --cluster-pca-dim 32 --cluster-normalize `
  --mc-samples 8 --device auto
```

运行核心测试：

```bash
python -m unittest discover -s tests
```

运行已有对比脚本：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_revised_ablation.ps1
```

比较是否加入 Energy 分离损失：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_energy_compare.ps1
```

该脚本只改变 `--alpha-energy`，并复用同一个教师模型。正式实验前应确认教师权重已经存在；首次测试可以把脚本中的 epoch 和数据量改小，正式结果再恢复完整设置。

比较是否加入纯未知 discovery pool 的 Energy 约束：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_discovery_energy_compare.ps1
```

汇总多个 run 的均值和标准差：

```powershell
python aggregate_multiseed.py --root .\runs `
  --runs run_seed42_detect run_seed43_detect run_seed44_detect `
  --out .\analysis\multiseed_summary.json
```

## 文件说明

- `train.py`：训练、未知检测和聚类入口。
- `novel_discovery/data.py`：数据集、类别划分和 discovery pool。
- `novel_discovery/models.py`：教师 / 学生模型和 MC Dropout 推理。
- `novel_discovery/losses.py`：分类、蒸馏、不确定性、对比和原型损失。
- `novel_discovery/pipeline.py`：训练流程、开放集打分、阈值和聚类。
- `novel_discovery/metrics.py`：AUROC、AUPR、FPR95、OSCR 和聚类指标。
- `analyze_results.py`：多组实验结果和误差分析。
- `aggregate_multiseed.py`：把多个 `discovery_report.json` 汇总为 mean/std。
- `tests/`：核心行为测试。
- `scripts/`：消融、对比和多配置实验脚本。
- `analysis/`：阶段性实验结果和分析文档。
- `docs/`：方法说明、实验计划和组内进度。

`data/`、`runs/`、`.torch_cache/` 和模型权重不提交到仓库。正式结果应保留对应的 `config.json`、模型配置、随机种子和报告文件。

## 结果解释原则

- toy 数据和带有 `limit-*` 参数的实验只用于检查代码是否可运行。
- oracle-K 只用于聚类上限分析。
- 使用测试集未知标签选择分数、阈值或聚类配置的结果不能作为严格无监督结果。
- 目前结果属于阶段性结果，后续必须补充多随机种子实验和统一协议后，才能形成论文结论。
## Latest local validation (2026-09-20)

- Full CIFAR-100 60/40 run: ImageNet-pretrained ResNet-34 teacher, pretrained ResNet-18 student, seed 42, 10 teacher epochs and 5 unified-joint student epochs.
- Best teacher validation accuracy: 40.43%; best student validation accuracy: 49.50%.
- Full 10,000-image open-test result with `unified_novel_mass`: AUROC 0.6698, AUPR 0.5580, FPR95 0.8147, known accuracy 48.93%, unknown reject rate 14.13%.
- Candidate-pool purity was 66.00%; clustering remains the main weakness: unknown-only NMI 0.421 and ARI 0.088.
- The full run is a meaningful baseline improvement over the earlier small-data smoke experiments, but it is still one seed and is not a final paper result.

## Recent code changes

- Added `--joint-prototype-init kmeans_candidates` as an experimental option. It is not the default because the current small-data comparison did not improve AUROC.
- Fixed `--novel-known-temperature` so an explicit command-line value overrides the checkpoint value.
- Added `unified_novel_mass` to automatic score selection when a novel head is loaded.
- Added `--auto-score-fast` to skip high-dimensional Mahalanobis calibration during lightweight score comparison. This is useful for smoke tests and multi-seed iteration; it does not change the default full calibration path.
- Added the optional `classwise_unified_novel_mass` score. It calibrates the unified novel probability mass separately for each predicted known class using known validation samples, which can reduce class-dependent score bias. It is not enabled by default.
- The first controlled 2,000-image comparison did not support the classwise score: `unified_novel_mass` reached AUROC `0.6939` and FPR95 `0.8051`, while `classwise_unified_novel_mass` reached AUROC `0.6483` and FPR95 `0.8903`. It remains an explicit ablation only and is no longer included in automatic score selection.
- Added `--skip-clustering` for detection-only experiments. It avoids running KMeans and clustering diagnostics when the goal is only AUROC/FPR95 comparison.
- Fixed an efficiency bug: non-Mahalanobis scores no longer compute the high-dimensional Mahalanobis distance, and classwise novel-mass calibration no longer fits unnecessary Mahalanobis statistics.
- The current priority remains improving unknown-class feature structure and clustering, followed by 3-seed ablation experiments.

## Objectosphere 严格复核更新（2026-10-01）

- 已完成 seed=42 和 seed=123 的严格一因素对照：CIFAR-100 随机 60/40、完整数据、预训练 ResNet-34/18、5 epoch、纯未知 discovery pool、相同检测器和 95% known coverage 阈值；唯一变量是 `alpha_discovery_objectosphere=0` 或 `0.01`。
- seed=42：AUROC `0.6108 -> 0.6283`，FPR95 `0.8540 -> 0.8343`，OSCR `0.2845 -> 0.3306`，unknown rejection `7.48% -> 7.98%`。
- seed=123：AUROC `0.6065 -> 0.6245`，FPR95 `0.8598 -> 0.8268`，OSCR `0.2950 -> 0.3563`，unknown rejection `8.43% -> 9.18%`，接收后 known 分类准确率 `41.93% -> 50.35%`。
- 两个 seed 的 feature-norm histogram overlap 都下降（seed=42：`0.8202 -> 0.7853`；seed=123：`0.8148 -> 0.7714`），说明该损失确实改变了表示分布；但未知拒绝率仍然很低，不能说已经解决 known/unknown overlap。
- 当前结论：Objectosphere 有可复现的小幅正向信号，保留为可选表示消融，不设为默认方法，也不继续只调它的权重。

### Mixed pool 路径更新

- 训练代码现在支持 `--discovery-pool-mode mixed` 与 Objectosphere 联用，但必须同时开启 `--discovery-feature-candidate-gating`。
- known 项只使用有标签 known batch；unknown 项只使用两视图共同选出的高风险候选，避免把 mixed pool 中的已知样本整体当作 unknown。
- 未开启 candidate gating 时仍会主动报错，防止污染训练目标。
- toy smoke 已验证该路径能运行、候选比例和 `discovery_objectosphere` 损失均非零；这只是代码路径验证，不代表性能提升。
- 尚未完成 CIFAR-100 mixed-pool 严格对照。下一步应固定 seed、teacher、backbone、epoch、检测器和阈值，只比较 mixed baseline 与 candidate-gated Objectosphere。

### Mixed-pool pilot 结果（2026-10-01）

- 已按预先定义的协议完成 CIFAR-100 mixed-pool 对照：seed=123、相同 teacher/split/backbone、1200 train、300 val、1000 test、3 epoch、MC=4、95% known coverage；唯一训练差异是 candidate-gated Objectosphere，权重 `0.01`。
- mixed baseline -> Objectosphere：AUROC `0.5726 -> 0.5357`，FPR95 `0.8693 -> 0.9313`，OSCR `0.2360 -> 0.2038`，unknown rejection `9.43% -> 4.22%`，accepted-known accuracy `34.09% -> 34.05%`。
- feature-norm histogram overlap 虽然从 `0.8281` 降到 `0.7722`，但开放集指标全面变差，说明“范数分布变开”不等于“检测边界有效”。
- 结论：Objectosphere 的纯未知实验有小幅正向信号，但 candidate-gated mixed-pool 版本当前无效；不继续调该方向权重。代码保留为受保护的消融选项，后续优先研究更可靠的候选筛选或直接建模 mixed pool 的 PU/rejector 方法。

### Mixed candidate / feature recheck（2026-10-01）

- 新增可选 `--discovery-cross-view-gating`：mixed pool 中要求两个增强视图都独立选中候选，才施加 feature/Objectosphere 约束；默认关闭。
- 新增可选候选模式 `prototype_distance` 和 `distance_consensus`：使用候选到最近已知分类原型的余弦距离，后者再融合 entropy、max-softmax risk 和 uncertainty 的秩分数；默认仍为 `entropy_uncertainty`。
- 在相同 CIFAR-100 mixed pilot（seed=123、1200 train、300 val、1000 test、3 epoch、20% known pool、同一 teacher/检测器/95% known coverage）中：baseline 的 AUROC/FPR95/OSCR/unknown rejection 为 `0.5726/0.8693/0.2360/9.43%`；entropy + Objectosphere 为 `0.5357/0.9313/0.2038/4.22%`；entropy + cross-view 为 `0.5579/0.9229/0.2267/5.46%`；distance-consensus + cross-view + Objectosphere 为 `0.5528/0.9045/0.2285/7.20%`；distance-consensus + cross-view + feature separation 为 `0.5702/0.8710/0.2311/2.23%`。
- 结论：cross-view 和 prototype-distance 能减少候选噪声造成的损害，但没有超过 mixed baseline；Objectosphere 和局部 feature repulsion 不应作为 mixed 默认方法。完整记录见 `analysis/mixed_candidate_representation_recheck_20261001.md`。
- 有一组 feature-margin 实验的损失始终为 `0`，即没有真正参与训练，已明确标为无效证据；不能据此宣称该方法有效或无效。
- 下一步不再继续调这些候选排斥损失，先做 full-data matched protocol，判断低预算是否掩盖了表征学习效果；若 full-data 仍失败，再优先研究直接 mixed-PU/rejector 目标或更强的预训练/度量表征。

### Full-data mixed nnPU 复核（2026-10-01）

- 已完成完整训练数据的严格对照：CIFAR-100 随机 60/40、seed=123、同一 teacher、预训练 ResNet-18、5 epoch、mixed pool 实际 known fraction `0.212598`、同一检测器和 95% known coverage；唯一训练变量是 `alpha_discovery_uncertainty_pu: 0 -> 0.1`。
- baseline -> nnPU：AUROC `0.6077 -> 0.6533`，AUPR `0.4695 -> 0.5322`，FPR95 `0.8497 -> 0.8167`，OSCR `0.3137 -> 0.3728`，unknown rejection `7.88% -> 12.23%`，accepted-known accuracy `44.47% -> 50.61%`，known acceptance `94.22% -> 94.90%`。
- 这是目前 mixed pool 完整训练预算下最有希望的结果，且比 1200 样本 pilot 更好；但目前只有一个 seed，不能作为最终论文结论。
- 分布诊断并非全部改善：主 score overlap `0.8303 -> 0.7796`、entropy `0.7873 -> 0.7618`、epistemic `0.8282 -> 0.7969`，但 feature-norm overlap `0.7809 -> 0.8093` 变差，Mahalanobis overlap 仍为 `0.9165`。准确表述应是 nnPU 改善了 uncertainty/entropy 与综合 score 的排序和工作点，不是已经完全解决 embedding overlap。
- 当前决策：暂不与 Objectosphere、candidate-only feature repulsion 叠加；先用 matching teacher 重复 seed=42 的 full-data baseline/nnPU 对照。若方向重复，再做三 seed 确认并单独评估聚类。

## Latest local validation update (2026-09-20)

- The discovery pipeline now reuses the final candidate clustering result when writing per-sample assignments. This removes a duplicate PCA/KMeans pass without changing metric definitions.
- Historical note (protocol corrected below): this run used 20% of the CIFAR-100 open test pool for score selection. Its reported test metrics are not a clean held-out estimate and must not be used as a final generalization claim.
- On the same checkpoint, `projection_pca` was the strongest tested clustering representation. In a 2,000-image comparison, unknown-only ARI was `0.1639`, compared with `0.1405` for `feature_pca`, `0.0945` for `novel_pca`, and `0.0727` for `unified_pca`. On the full open-validation run, `projection_pca` reached unknown-only ARI `0.0990`, versus `0.0781` for `unified_pca`.
- With `projection_pca` fixed, KMeans still exceeded Agglomerative clustering in the 2,000-image comparison (`0.1639` vs. `0.1242` unknown-only ARI), so KMeans remains the default clustering baseline.
- Historical note: the command-line default was originally `projection_pca` based on this early single-seed comparison. It was superseded on 2026-10-26 by the multi-split `feature_pca` replications and the seed-2120 frozen-checkpoint audit; the current default is `feature_pca`, while `projection_pca` remains the controlled ablation.
- The open-validation result is only a small improvement over the earlier fixed-score baseline. Unknown detection and clustering remain the main research problems; the next formal step is a controlled multi-seed ablation.
- The classwise score passed unit-level numerical checks but performed worse in the first controlled comparison. No performance claim is made for it.

## 本次吸收 qiyuhan 分支的内容（2026-09-21）

本次没有整体合并 qiyuhan 分支，因为该分支基于较早版本，整体合并会覆盖当前 main 已有的统一 known+novel 空间、`--skip-clustering`、Mahalanobis 延迟计算和聚类结果复用等改进。当前只吸收了三个可独立验证的功能，并保持默认行为不变：

1. 不确定性感知蒸馏权重裁剪
   - 新增 `--uncertainty-weight-min` 和 `--uncertainty-weight-max`。
   - 作用于 logits KL 蒸馏和 projection 特征蒸馏，限制 `exp(-teacher_uncertainty)` 的极端值，避免少量样本过度放大或削弱蒸馏梯度。
   - 默认值为 `None`，不改变原有 `raw` / `mean_normalized` 蒸馏行为。

2. 类别条件未知检测阈值
   - `discover` 新增 `--threshold-policy {global,class_conditional}` 和 `--threshold-min-class-samples`。
   - `class_conditional` 只使用已知验证集，按照模型预测的已知类别分别计算分位数阈值；样本不足的类别回退到全局阈值。
   - 默认仍为 `global`，避免历史实验结果因阈值定义变化而失去可比性。阈值类型和具体阈值会保存到 `calibration_report.json`。

3. 聚类前候选池纯化
   - `discover` 新增 `--candidate-purify {none,open_score,entropy,head_uncertainty,uncertainty_consensus}` 和 `--candidate-keep-ratio`。
   - 纯化只改变进入聚类的候选池，不改变 AUROC、AUPR、FPR95 或 known/unknown 检测判断，因此不能把候选池纯度提升宣称为未知检测提升。
   - `discovery_report.json` 和 `discovery_detail.json` 会记录纯化前后数量、删除数量、候选池纯度和真实未知召回率。
   - 默认是 `none`、`1.0`；建议把纯化作为聚类前处理消融，而不是默认主方法。

### qiyuhan 分支已有实验的正确解读

该分支三 seed 对比中，Standard KD 的 AUROC/FPR95/NMI/ARI 为 `0.5883/0.8697/0.4677/0.0529`，Uncertainty KD 为 `0.6012/0.8720/0.4923/0.0507`。这说明不确定性蒸馏对 AUROC、AUPR 和 NMI 有初步收益，但 FPR95 略差、ARI 没有提高，不能声称它全面有效。候选纯化示例中候选纯度约从 `0.4486` 提升到 `0.4707`，同时会删除候选样本，因此必须同步报告未知召回率。

### 当前建议的验证命令

```powershell
# 保持旧实验定义：全局阈值、不过滤候选池
python train.py discover --dataset cifar100 --threshold-policy global --candidate-purify none

# 只比较类别条件阈值，不改变聚类流程
python train.py discover --dataset cifar100 --threshold-policy class_conditional --threshold-min-class-samples 5

# 只比较聚类前候选池纯化；检测指标仍按未纯化的 open score 计算
python train.py discover --dataset cifar100 --candidate-purify uncertainty_consensus --candidate-keep-ratio 0.75
```

候选纯化实验应至少同时查看 AUROC、FPR95、known accuracy、unknown reject rate、candidate purity 和 candidate unknown recall；如果只是候选数量减少而纯度或聚类 NMI/ARI没有稳定提升，就不应继续把它作为主线方法。

## 本轮新增：ReAct 特征裁剪检测基线（2026-09-26）

当前未知检测的核心问题仍是已知/未知分数分布重叠。代码新增可选 `--react-percentile` 和 `--score-mode react_energy`，参考 Sun et al., *ReAct: Out-of-distribution Detection With Rectified Activations*（NeurIPS 2021）的做法：

1. 只用已知训练集提取特征，按指定分位点估计一个激活上限；
2. 对验证集、测试集和 open-validation 样本的特征做上限裁剪；
3. 使用裁剪后的特征重新通过已训练分类器，计算 Energy 分数；
4. 仍然用已知验证集确定阈值，不使用测试集未知标签拟合裁剪值或阈值。

该方法不重新训练模型，适合作为低成本未知检测消融。默认 `--react-percentile 0`，不会改变历史实验。建议先比较：

```powershell
python train.py discover --dataset cifar100 --data-root .\data `
  --num-known 60 --seed 42 --split-path .\splits/cifar100_60_40.json `
  --student-ckpt .\runs\cifar_full_pretrained_joint_e5\student.pt `
  --score-mode react_energy --react-percentile 99.5 `
  --limit-val 300 --limit-test 1000 --skip-clustering `
  --work-dir .\runs\react_energy_smoke --device cpu
```

需要与原始 `energy` 在相同 checkpoint、相同数据子集、相同 MC 设置下比较 AUROC、AUPR、FPR95、known accuracy 和 unknown reject rate。ReAct 只改善检测分数，不应直接宣称改善蒸馏或新类聚类；若检测分数改善但候选池聚类没有改善，下一步仍应处理候选污染和未知特征结构。

相关依据还包括 Liu et al., *Energy-based Out-of-Distribution Detection*（NeurIPS 2020），其核心是用能量而非最大 softmax 概率进行 OOD 排序；ReAct 的裁剪步骤用于抑制已知类别特征中的异常高响应。两者结合适合作为当前项目的检测侧基线，但不是对不确定性知识蒸馏本身有效性的证明。

本地小规模 smoke test（同一 checkpoint、128 张测试样本、120 张验证样本、2 次 MC 采样）中，原始 Energy 的 AUROC 为 `0.4884`、FPR95 为 `0.9398`；ReAct-99.5% Energy 的 AUROC 为 `0.4916`、FPR95 仍为 `0.9398`。这只是代码和评估路径验证，提升极小且不是正式结论；正式实验需要固定完整数据规模并至少运行多个 seed。

## 本轮新增：组合分数标准化（2026-09-26）

原有 `full` 分数直接相加熵、认知不确定性、偶然不确定性和原型距离。这些量的数值尺度不同，可能导致某一个分量主导未知检测排序，因而不能公平体现各模块的贡献。现新增可选 `--score-mode normalized_full`：

- 只使用已知验证集估计每个分量的均值和标准差；
- 对 entropy、epistemic、aleatoric 和 prototype distance 分别做 z-score；
- 再按现有权重组合，默认权重仍为 `(0.5, 0.3, 0.2)`，原型距离保持单独加入；
- 不使用测试集未知标签拟合标准化参数，避免评估泄漏；
- 默认分数模式不变，因此不会破坏历史实验的可复现性。

示例：

```powershell
python train.py discover --dataset cifar100 --score-mode normalized_full `
  --student-ckpt .\runs\cifar_full_pretrained_joint_e5\student.pt `
  --limit-val 300 --limit-test 1000 --skip-clustering `
  --work-dir .\runs\normalized_full_smoke --device cpu
```

该方法解决的是组合分数的尺度不一致问题，不等同于已经解决未知检测或证明蒸馏有效。应在同一 checkpoint、数据划分和 MC 设置下，与 `full`、`entropy_proto`、`energy` 一起比较 AUROC、FPR95、AUPR、known accuracy 和 unknown reject rate。

本地轻量对比（CIFAR-100，60/40 划分，固定已有 checkpoint，验证集 120、测试集 128、MC=2、CPU、跳过聚类）如下：

| score mode | AUROC | AUPR | FPR95 | known accuracy | unknown reject rate |
|---|---:|---:|---:|---:|---:|
| `full` | 0.4597 | 0.3194 | 0.9398 | 0.4337 | 0.0444 |
| `entropy_proto` | 0.4576 | 0.3181 | 0.9157 | 0.4337 | 0.0444 |
| `normalized_full` | 0.5012 | 0.3481 | 0.9036 | 0.4578 | 0.0444 |

在这次小样本测试中，标准化组合分数相对两个基线有改善，但未知拒绝率没有改善，且样本量太小，不能作为正式结论。下一步仍应在完整测试集和多个随机种子上确认；若收益不稳定，应优先改进训练得到的特征空间，而不是继续堆叠检测分数。

## 本轮修正：open-validation 与测试集隔离（2026-09-26）

审查发现旧实现的 `--open-val-ratio` 从开放测试集拆出一部分，用于自动选择 OOD 分数，再在剩余测试样本上报告结果。虽然未直接按测试标签调阈值，但 score-mode 的选择仍接触测试分布，会使最终测试估计偏乐观。现已改为：已知 open-validation 样本从训练划分中的已知验证子集保留，未知 open-validation 样本从训练划分中的 novel pool 保留；这些样本从相应的 validation / discovery pool 中扣除。CIFAR-100 的官方 test split 完整保留作最终评估。单元测试验证了 calibration、open-validation、discovery pool 和 test 的样本 ID 互不重叠。

GPU smoke（固定旧 checkpoint，`open-val-ratio=0.2`、自动快速评分选择、验证/测试各受限为 128）中，自动选择 `novel_msp`，open-validation AUROC `0.6013`；独立测试 AUROC `0.5569`、FPR95 `0.9157`、unknown reject rate `0.1333`。本次数据量很小，仅证明新协议能运行。旧版从测试集挑选评分模式的结果（包括此前记录的 `0.6743`）不是严格 held-out 指标，不能作为最终性能结论；应按新协议重新跑正式实验。

## 本轮尝试：纯未知池的特征原型排斥（2026-09-26）

当前已有 Energy separation 和未知置信度约束，但它们主要作用在分类 logits 上；为直接检验“未知样本靠近已知特征中心”是否是检测失败原因，新增可选 `--alpha-discovery-feature-margin` 与 `--discovery-feature-margin`。做法是将 discovery 特征和已知分类器权重归一化，计算其与最近已知原型的余弦相似度，并惩罚超过 margin 的样本：

```text
L_feature_unknown = mean(relu(max_c cosine(z_unknown, w_c) - margin))
```

该损失只允许用于 `--discovery-pool-mode unknown`，不允许用于 mixed pool；默认权重为 0，不改变旧实验。实现是基于类原型/角度间隔的实验性特征排斥，不是对某篇论文算法的原样复现。相关方法背景可参考：Khosla et al., *Supervised Contrastive Learning*（NeurIPS 2020）的类内/类间对比表征思路；Hendrycks et al., *Deep Anomaly Detection with Outlier Exposure*（ICLR 2019）的辅助异常样本训练协议；Liu et al., *Energy-based Out-of-Distribution Detection*（NeurIPS 2020）的已知/异常分离目标。本文新增项需要单独消融，不能据此宣称复现了这些论文。

小规模 GPU smoke 对比（CIFAR-100，512 张已知训练样本、512 张纯未知 discovery 样本、1 epoch、同一教师权重和 seed；测试 128 张，Energy 检测、跳过聚类）中，基线 AUROC/FPR95 为 `0.4750/0.9759`，加特征排斥后为 `0.4043/0.9157`；unknown reject rate 分别为 `0.0667/0.0444`。known accuracy 只有约 `0.084/0.048`。因此目前不能说该方法有效：它降低了 FPR95，但 AUROC 和未知拒绝率变差，而且 1 epoch/小样本导致分类能力太弱，结果只用于确认代码可训练，不足以定论。**不要将该损失作为默认配置。**

后续判断顺序：先用相同 seed、完整已知训练数据和足够 epoch 做 baseline / feature-margin 配对实验，再至少用 3 个 seed 比较 AUROC、AUPR、FPR95、known accuracy、unknown reject rate 及已知/未知特征到最近原型的距离分布。若检测收益仍不稳定或损害已知分类，应放弃该项；优先回到更可靠的预训练特征和训练协议，再评估 Energy、Mahalanobis 与特征表征学习的独立贡献。

## 本轮继续尝试：KNN-OOD、open-validation 阈值和 Gaussian NLL（2026-09-26）

在上一版协议修复基础上，本轮尝试三种不同方向：

1. **KNN-OOD**：参考 Sun et al., *Out-of-Distribution Detection with Deep Nearest Neighbors*（ICML 2022），以已知训练样本的特征库为参考，按 k 近邻余弦距离评分。新增 `--knn-ood`、`--knn-k`、`--knn-bank-size`、`--knn-feature features|proj`。当前小规模同 checkpoint 测试中，projection KNN AUROC `0.4744`、FPR95 `1.0000`；backbone feature KNN AUROC `0.3360`、FPR95 `1.0000`。不支持将 KNN 作为当前模型的改进方案，说明当前表示空间的局部近邻距离也不可靠。
2. **open-validation 阈值工作点**：新增 `--threshold-policy open_balanced|open_f1`，仅用独立 open-validation 选择工作阈值。Energy + `open_balanced` 在小测试上的未知拒绝率达到 `0.7778`，但已知接受率仅 `0.2651`，AUROC 仍为 `0.4843`。这验证提高拒绝率可以靠牺牲已知覆盖率做到，但没有改善排序能力；默认仍使用已知验证阈值。该策略要求 `--open-val-ratio > 0`，只能作为已知 open-validation 标签可得时的 operating-point 校准，不是纯无监督部署方案。
3. **Gaussian NLL**：参考 Mukhoti et al., *Deep Deterministic Uncertainty: A Simple Baseline*（ECCV 2020）的类条件高斯密度思想，新增对角 Gaussian negative log-likelihood：用已知训练类均值、方差，计算到最近已知类的 NLL，加入 `--score-mode gaussian_nll` 及 `normalized_entropy_gaussian_nll`。同一 checkpoint、checkpoint 内已有 Gaussian 统计量（该 checkpoint 训练配置使用完整已知训练集）、128 张独立测试子集时，Gaussian NLL AUROC `0.6046`、AUPR `0.4456`、FPR95 `0.8554`、unknown reject rate `0.0667`；Energy 对照为 AUROC `0.4843`、AUPR `0.3392`、FPR95 `0.9398`、unknown reject rate `0.0889`。这是本轮最有希望的排序基线，但测试集只有 128 张，且单个 seed，必须用完整测试集和至少 3 seeds 复验，暂不能宣称有效。

因此本轮的判断是：KNN 和直接特征排斥未显示收益；open-validation 阈值能调工作点但会改变已知/未知错误权衡；Gaussian NLL 是当前最值得正式复验的方向。下一步优先固定 `gaussian_nll` 与 Energy / Mahalanobis 对照，完整训练特征建高斯统计量、保持测试集不参与选分数和选阈值，并报告多 seed 均值与标准差。若 Gaussian NLL 复验失败，再考虑更稳健的协方差估计（shrinkage / low-rank）或增强 backbone 预训练与分类精度，不继续盲加损失。

## 本轮后续验证：完整集对照与其他评分器（2026-09-26）

为避免只看 128 张 smoke 子集，本轮在 CIFAR-100 全部 10,000 张开放测试样本上，用同一 `cifar_full_pretrained_joint_e5/student.pt`、60/40 类别划分、`open-val-ratio=0.2`、MC=2 和 known-validation 95 分位阈值复核 Gaussian NLL 与 Energy：

| scorer | AUROC | AUPR | FPR95 | known accuracy | unknown reject rate |
|---|---:|---:|---:|---:|---:|
| Gaussian NLL | 0.6379 | 0.4963 | 0.8557 | 0.4863 | 0.0675 |
| Energy | 0.6422 | 0.5185 | 0.8310 | 0.4912 | 0.1090 |
| logit margin | 0.5954 | 0.4629 | 0.8508 | 0.4868 | 0.0858 |

结论：全量测试上 Energy 略优于 Gaussian NLL，后者未能验证为改进；logit margin 也低于 Energy。三个检测器的 unknown reject rate 都不高，当前阈值仍偏重已知接受率。另加了 `max_logit`、`logit_margin` 两种 logits 基线；小样本中 max-logit 接近随机，logit-margin 有些信号，但全量结果没有超过 Energy。

本轮还实现了 KNN-OOD（参考 Sun et al., *Out-of-Distribution Detection with Deep Nearest Neighbors*, ICML 2022）和 VIM-style 主子空间残差（参考 Ming et al., * აკეთ?* VIM: Out-of-Distribution with Virtual-logit Matching, CVPR 2023）。KNN 在 projection 与 backbone features 上的 smoke AUROC 分别为 `0.4744`、`0.3360`；VIM residual AUROC `0.4744`。它们在此 checkpoint 上都没有效果，不进入推荐主配置。Gaussian NLL 是 DDU 类条件密度建模启发的对角高斯基线，不是对 DDU 完整方法的复现。

全量 `auto` 候选扫描在高维 Mahalanobis 候选上运行数分钟并占用约 2.5 GB 内存，已中止；单个评分器全量评估均顺利完成。后续不要用昂贵的 auto 扫描代替严谨比较；先固定 Energy / Gaussian NLL / logit margin 三个候选，再在至少 3 个 seed 上做完整评估。要提高未知拒绝率而保持已知覆盖，必须改善分数排序/表征，而不是单纯移动阈值；`open_balanced` 的 smoke test 拒绝了 77.8% 未知，但只接受 26.5% 已知且 AUROC 不变，展示了这项权衡。

继续检查题目核心的不确定性分支：新增 `head_uncertainty` 和 `margin_uncertainty` 检测评分，前者直接使用训练出的 uncertainty head，后者结合 logit margin。全量 CIFAR-100 测试中，`head_uncertainty` AUROC `0.5073`、FPR95 `0.9465`、unknown reject rate `0.0660`；`margin_uncertainty` AUROC `0.5903`、FPR95 `0.8530`、unknown reject rate `0.0713`。这说明当前 auxiliary uncertainty head 单独检测未知的能力弱；margin+head 略有信号但没有超过 Energy。结论是不能声称当前不确定性分支已解决未知检测，后续应重新审视 uncertainty target 是否只学到已知分类置信度/错误，而不是未知概率。

## 本轮尝试：纯未知池监督不确定性分离（2026-09-26）

为验证上述问题，新增 `--alpha-discovery-uncertainty-separation`。在纯未知 discovery pool 上，将已知训练样本的 uncertainty 目标设为 0，将 discovery 未知样本目标设为 1，使用 BCE 直接训练 uncertainty head；mixed pool 禁止使用该损失，默认权重为 0。

同一教师模型、CIFAR-100、seed=42、512 known-train、512 pure-unknown discovery、1 epoch 的 GPU smoke 对比，使用 `head_uncertainty` 检测：普通 discovery-energy baseline 的 AUROC/FPR95/unknown reject rate 为 `0.4731/0.9759/0.0000`；加入 uncertainty separation 后为 `0.5264/0.9759/0.1111`。说明该损失确实能让 uncertainty head 对未知样本产生一些区分信号，但已知分类准确率仍很低，且 FPR95 没有改善；当前只能作为受控实验方向，不能作为最终改进结论，也不能用于真实 mixed unlabeled 场景。

下一步应使用完整训练数据、足够 epoch 和至少 3 个 seed 复验，并同时报告 uncertainty head 的已知/未知分布、AUROC、FPR95、known accuracy。若 separation 持续提高未知拒绝却损害已知分类，应降低其权重或采用 warmup/ramp；若仍不稳定，应停止把 uncertainty head 当作独立未知检测器，改为只作为蒸馏权重和组合评分的辅助信号。
## 本轮尝试：Outlier Exposure 均匀 logits 约束（2026-09-26）

为直接降低纯未知样本被某个已知类别高置信接收的问题，新增可选参数 `--alpha-discovery-uniform`。该损失参考 Hendrycks et al., *Deep Anomaly Detection with Outlier Exposure*（ICLR 2019）的异常暴露思想，但这里只实现了其中的均匀预测约束：对纯未知 discovery 样本的已知分类 logits，令 softmax 输出接近所有已知类别上的均匀分布。

实现的目标是：未知样本不应强烈偏向任何一个已知类别。该损失与 Energy 间隔、uncertainty separation 分开统计，因此可以单独做消融；只允许用于 `--discovery-pool-mode unknown`，默认权重为 0，不改变历史实验。

小规模 GPU 对照使用相同 CIFAR-100 60/40 划分、seed=42、512 个已知训练样本、512 个纯未知 discovery 样本、120 个验证样本、128 个测试样本、3 epoch、Energy 检测：

| 方法 | AUROC | FPR95 | known acc（验证集） | unknown reject rate |
| --- | ---: | ---: | ---: | ---: |
| Energy baseline | 0.409 | 0.976 | 0.308 | 0.022 |
| Energy + uncertainty separation（直接启用） | 0.506 | 0.940 | 0.233 | 0.067 |
| Energy + uncertainty separation（warmup/ramp） | 0.440 | 0.964 | 0.292 | 0.089 |
| Energy + uniform logits | **0.531** | **0.916** | 0.275 | 0.022 |

这次结果说明 uniform-logit 约束在该 smoke 配置下改善了未知/已知分数排序和 FPR95，优于本轮的 uncertainty separation 及其 warmup/ramp 版本；但阈值下 unknown reject rate 没有提升，验证集分类准确率也略有下降。因此它只能作为有希望的可选训练机制，不能据此宣称未知检测问题已经解决。下一步应在更大训练规模、完整测试集和至少 3 个随机种子上复核，并同时尝试降低权重或对该损失做渐进调度，观察能否保留 AUROC/FPR95 收益而减少已知分类损失。
补充的中等规模复核使用 1200 个已知训练样本、1200 个纯未知 discovery 样本、300 个验证样本、1000 个测试样本和 5 epoch。Energy baseline 的最佳验证 known_acc 为 `0.360`，uniform 版本为 `0.343`；在 1000 张测试子集上，baseline/uniform 的 AUROC 分别为 `0.497/0.534`，FPR95 分别为 `0.957/0.949`，unknown reject rate 分别为 `0.082/0.046`。因此 uniform 的排序收益在更大子集上仍保留，但默认 known-only 阈值下的拒绝率没有提升。对 uniform 使用独立 open-validation 的 `open_balanced` 阈值后，unknown reject rate 为 `0.240`、known accept rate 为 `0.794`，说明阈值工作点仍是独立问题。

新增 `--discovery-uniform-warmup-epochs` 和 `--discovery-uniform-ramp-epochs` 做训练时机消融。在 512/512/128、3 epoch smoke 中，warmup=1、ramp=2 的 uniform 版本 AUROC `0.501`、FPR95 `0.940`、unknown reject rate `0.044`，低于直接启用 uniform 的 AUROC `0.531`。因此 warmup/ramp 暂不推荐作为 uniform 的默认配置；后续应优先搜索较小 uniform 权重，并在多 seed 上确认排序收益是否稳定。
### 3-seed 配对复核（2026-09-27）

为检查 uniform-logit 收益是否只来自单个随机种子，在同一训练配置下补跑 seed 43、44，并与 seed 42 组成三组配对对照。每组均为 CIFAR-100 60/40、1200 已知训练样本、1200 纯未知 discovery 样本、300 验证样本、1000 测试样本、5 epoch；Energy loss 固定为 0.1，仅切换 uniform loss（0 或 0.1）。检测使用独立 open-validation 协议选择分数/阈值设置，表中是最终 1000 张测试子集指标。

| seed | 方法 | AUROC | FPR95 | known accuracy | unknown reject rate |
| ---: | --- | ---: | ---: | ---: | ---: |
| 42 | Energy baseline | 0.497 | 0.957 | 0.028 | 0.082 |
| 42 | Energy + uniform | 0.534 | 0.949 | 0.023 | 0.046 |
| 43 | Energy baseline | 0.479 | 0.955 | 0.074 | 0.045 |
| 43 | Energy + uniform | 0.533 | 0.948 | 0.029 | 0.077 |
| 44 | Energy baseline | 0.468 | 0.962 | 0.035 | 0.052 |
| 44 | Energy + uniform | 0.503 | 0.941 | 0.040 | 0.028 |
| 平均 | Energy baseline | 0.481 | 0.958 | 0.045 | 0.059 |
| 平均 | Energy + uniform | **0.523** | **0.946** | 0.030 | 0.050 |

三组中 AUROC 都有提升，平均增加约 `0.042`；FPR95 平均下降约 `0.012`。但 known accuracy 平均下降约 `0.015`，unknown reject rate 平均下降约 `0.009`，且每组拒绝率方向不一致。因此这项结果支持“uniform logits 可能改善排序”，却没有证明它改善默认阈值下的未知拒绝能力，更不能宣称整体开放识别已经改善。样本规模仍为 1000 测试图、训练仅 1200 样本且只有 3 个 seed，需在完整训练规模、完整官方测试集和更多 seed 上复核。

方法依据仍是 Hendrycks et al., *Deep Anomaly Detection with Outlier Exposure*（ICLR 2019）的辅助异常数据暴露思想；本实现是纯未知 discovery pool 上的均匀已知类预测约束，并非该论文完整复现。对于当前“AUROC 上升但阈值拒绝率未升”的情况，应分别报告排序指标与工作点指标；阈值可用独立 open-validation 做风险—覆盖率/已知接受率权衡，不能用测试集未知标签挑选阈值。下一步建议先做较小权重（例如 0.025、0.05）的配对多 seed 消融，若已知准确率与拒绝率仍不改善，则不把 uniform 作为主方法，转而优先提升表征质量与 discovery pool 的候选筛选可靠性。
## 本轮继续：较小 uniform 权重消融（2026-09-27）

在上轮 uniform 权重 `0.1` 的三 seed 结果显示“AUROC 有提升但 known accuracy / unknown reject rate 有代价”后，进一步测试权重 `0.05`，其余训练协议完全不变：CIFAR-100 60/40、seed 42/43/44、1200 known train、1200 pure-unknown discovery、300 validation、1000 test、5 epochs，Energy 权重 `0.1`。检测使用 Energy、MC=2 和从训练划分预留的独立 open-validation；最终测试集只用于报告指标。

| seed | 权重 | AUROC | FPR95 | known accuracy | unknown reject rate |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.05 | 0.487 | 0.954 | 0.044 | 0.043 |
| 43 | 0.05 | 0.538 | 0.950 | 0.040 | 0.040 |
| 44 | 0.05 | 0.506 | 0.951 | 0.056 | 0.035 |
| 平均 | 0.05 | 0.510 | 0.952 | 0.047 | 0.039 |

对照上轮权重 `0` / `0.1` 的三 seed 平均，权重 `0.05` 的 AUROC `0.510` 高于 baseline `0.481`，但低于 `0.1` 的 `0.523`；FPR95 `0.952` 略优于 baseline `0.958` 和 `0.1` 的 `0.946`；known accuracy `0.047` 接近 baseline `0.045`，而 unknown reject rate `0.039` 低于 baseline `0.059` 与 `0.1` 的 `0.050`。因此 `0.05` 减轻了部分已知分类代价，却没有改善默认阈值下的未知拒绝率，不是整体更优配置。

另在 seed 42 单独测试权重 `0.025`：AUROC `0.476`、FPR95 `0.957`、known accuracy `0.043`、unknown reject rate `0.061`。相较同 seed baseline `0.497/0.957/0.028/0.082`，AUROC 与拒绝率都没有改善；只有单 seed，作为探索结果，不扩成正式对比。

当前判断：不继续盲目细扫 uniform 权重。`0.1` 可保留为提高 AUROC 的实验性候选，`0.05` 可作为较温和的分类折中，但二者都没有解决 unknown reject rate 偏低的问题。下一步应将排序指标（AUROC/AUPR/FPR95）与工作点指标（known accept / unknown reject）分开优化：只用训练划分预留的 known+unknown open-validation 选择目标工作点，并报告 known coverage 与 unknown rejection 的完整权衡；同时检查 validation/test 分布是否一致。参考依据为 Saito et al., *OpenMatch: Open-set Consistency Regularization for Semi-supervised Learning*（NeurIPS 2021）的开放集阈值/未知样本识别思路，以及 Geifman and El-Yaniv, *Selective Classification for Deep Neural Networks*（NeurIPS 2017）的风险—覆盖率分析。当前代码已有 `open_balanced` / `open_f1` 阈值选项，但不代表已复现上述方法；必须固定 open-validation 目标和报告方式，且绝不使用测试未知标签调阈值。

## 本轮新增：固定已知覆盖率工作点验证（2026-09-27）

为避免通过“拒绝更多已知样本”制造未知检测提升，新增阈值策略：

```powershell
python train.py discover ... `
  --threshold-policy known_coverage `
  --target-known-coverage 0.95
```

该策略只使用已知验证集分数的 95% 分位数确定阈值，不使用未知测试标签。`calibration_report.json` 会记录验证集上的目标覆盖率和实际校准覆盖率；`discovery_report.json` 还会记录 `threshold_policy`、`target_known_coverage` 和 `calibration_known_accept_rate`。其中 `threshold_type: global` 仅表示最终阈值是一个标量，不能代替阈值策略名称。

在 CIFAR-100 60/40 划分、seed=42、相同 1200 张已知训练样本、300 张验证样本、1000 张测试样本、Energy、MC=2、跳过聚类的条件下，固定验证集已知覆盖率为 95%，结果为：

| 方法 | AUROC | FPR95 | 测试已知接受率 | 测试未知拒绝率 |
| --- | ---: | ---: | ---: | ---: |
| Energy baseline | 0.497 | 0.957 | 0.970 | 0.048 |
| Energy + uniform=0.05 | 0.487 | 0.954 | 0.933 | **0.087** |
| Energy + uniform=0.10 | **0.521** | **0.903** | 0.928 | 0.054 |

这里测试集已知接受率不一定恰好等于 95%，因为阈值只在验证集上校准，测试集存在分布和抽样波动；公平比较的原则是三种模型均使用同一校准规则，而不是用测试标签重新调阈值。结果说明：uniform=0.10 的排序指标最好，但未知拒绝率只略高于 baseline；uniform=0.05 在这次单 seed 工作点上未知拒绝率最高，却伴随较低 AUROC 和较低已知接受率，不能据此认定它是整体最优。

因此，uniform logits 当前只能作为“可能改善分数排序”的辅助训练消融，不能宣称已经解决未知检测。后续应报告完整的 known-coverage / unknown-rejection 曲线，并在完整训练规模和多个 seed 上复核；若模型在 90%--95% 已知覆盖率范围内仍不能稳定提高未知拒绝，就应停止继续细调 uniform 权重，转向改善 backbone 特征空间和未知候选池质量。固定覆盖率策略参考 selective classification 的风险—覆盖率评估思想；本项目代码实现的是评估协议，不是对该文方法的完整复现。

## 本轮新增：ArcFace 风格角度间隔表征约束（2026-09-27）

针对已知类和未知类特征重叠的问题，新增可选参数：

```powershell
--alpha-angular 0.1 --angular-margin 0.2 --angular-scale 16
```

该损失参考 Deng et al., *ArcFace: Additive Angular Margin Loss for Deep Face Recognition*（CVPR 2019）的核心思路：将特征和分类器权重归一化，在真实类别的角度上增加 margin，使已知类别形成更紧凑、更有间隔的特征簇。当前实现是附加在普通交叉熵、知识蒸馏和对比损失上的辅助项，不改变推理阶段的分类 logits，也不是 ArcFace 的完整复现。默认 `--alpha-angular 0`，因此历史实验仍可复现。

在 CIFAR-100 60/40、seed=42、预训练 ResNet34 教师和 ResNet18 学生、1200 张已知训练样本、1200 张纯未知 discovery 样本、5 epochs、Energy、MC=2 的配对实验中，使用固定验证集已知覆盖率 95% 的阈值策略，结果如下：

| 方法 | AUROC | FPR95 | 测试已知接受率 | 未知拒绝率 | 最佳验证 known accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原有 Energy + KD | 0.497 | 0.957 | 0.970 | 0.048 | 0.360 |
| 加入 angular margin | **0.535** | **0.901** | 0.949 | **0.056** | 0.353 |

这次结果初步支持“增强已知类角度间隔有助于未知检测排序”的判断，并且未知拒绝率有小幅提高；但已知分类准确率略降，且只有一个 seed、训练规模仍受限，不能据此确定方法有效。后续应至少用 seed=42/43/44、完整训练规模和完整测试集复验，同时报告 known coverage、unknown rejection、AUROC、FPR95、已知分类准确率以及到最近类原型的距离分布。如果多 seed 后收益不稳定，应该降低 angular loss 权重或只在训练前期使用，而不是继续叠加更多检测分数。

该方法解决的是已知特征紧凑性和类间间隔问题，与 Hendrycks et al. 的 Outlier Exposure 不同：它不直接把未知样本推向均匀 logits，也不使用未知标签，因此可以作为当前项目“已知表征增强”和“不确定性感知蒸馏”的独立消融。后续还应检查角度间隔是否会改变教师—学生 logits 的蒸馏难度，必要时分别比较 standard KD、uncertainty KD 和 angular + uncertainty KD。

## 本轮新增：OpenMax 风格 Weibull 尾部评分（2026-09-27）

在 angular checkpoint 上继续比较距离型未知检测器。新增 `--score-mode openmax`，参考 Bendale and Boult, *Towards Open Set Deep Networks*（CVPR 2016）的 OpenMax 思路：

1. 使用已知训练特征计算各类别的 mean activation vector（这里对应类中心）；
2. 统计每个已知类样本到类中心的距离；
3. 对距离尾部拟合 Weibull 分布；
4. 对测试样本计算到每个已知类中心的尾部 CDF，并以所有类别中的最小尾部概率作为未知分数。

这只是 OpenMax 的距离/极值理论部分的简化实现，没有复现原论文的完整 logit 重校准和 top-k activation 机制。它只使用已知训练数据拟合尾部分布，不使用未知测试标签，默认不改变训练流程。

同一 angular checkpoint、CIFAR-100 60/40、seed=42、1200 已知训练样本、300 验证样本、1000 测试样本、MC=2、验证集已知覆盖率 95% 的对比结果如下：

| 评分器 | AUROC | FPR95 | 测试已知接受率 | 未知拒绝率 |
| --- | ---: | ---: | ---: | ---: |
| Energy | 0.535 | 0.901 | 0.949 | 0.056 |
| 原型距离 | 0.559 | 0.893 | 0.967 | 0.036 |
| Gaussian NLL | 0.578 | 0.911 | 0.962 | 0.048 |
| OpenMax-Weibull | **0.580** | **0.891** | 0.975 | **0.064** |

在这次单 seed 实验中，OpenMax-Weibull 的排序和未知拒绝率略好于 Energy、原型距离和 Gaussian NLL，但提升幅度很小，测试已知接受率也高于目标 95%。因此它目前只能作为有希望的检测基线，不能证明核心特征重叠问题已经解决。下一步应在 3 个 seed 和完整数据规模上复验，并检查 Weibull 尾部拟合是否受每类样本数影响；如果收益消失，应优先继续改进特征学习，而不是继续修改 EVT 拟合细节。

随后用相同 angular 训练配置在 seed=43、44 上复验 OpenMax，三 seed 汇总为：AUROC `0.525 ± 0.042`、FPR95 `0.924 ± 0.023`、测试已知接受率 `0.957 ± 0.013`、未知拒绝率 `0.056 ± 0.012`。seed=42 的 AUROC 为 `0.580`，但 seed=43 只有 `0.479`，说明随机波动仍然明显。因此 OpenMax-Weibull 目前保留为检测侧候选基线，不作为核心创新或默认评分器；下一步重点仍应放在稳定改善特征空间，并用多 seed 对比 standard KD、uncertainty KD 和 angular + uncertainty KD。

### angular margin 的严格三 seed 配对结论

为排除随机波动，使用相同 teacher、数据划分、训练轮数和 discovery pool，对原有模型与 angular margin 模型分别在 seed=42/43/44 上训练，并统一用 OpenMax 和固定验证集已知覆盖率 95% 评估：

| 方法 | AUROC | FPR95 | 测试已知接受率 | 未知拒绝率 | 已知分类准确率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原有模型平均 | 0.525 | 0.937 | 0.955 | **0.067** | 0.279 |
| angular margin 平均 | 0.525 | **0.924** | 0.957 | 0.056 | **0.301** |

因此 angular margin 只稳定改善了 FPR95 和已知分类准确率，但 AUROC 基本不变，未知拒绝率反而下降。它不能作为当前主方法，保留为表征学习消融；这也说明单纯增强已知类间隔不足以解决未知特征与已知类重叠。

## 本轮尝试：Proxy Anchor 表征损失（2026-09-27）

参考 Kim et al., *Proxy Anchor Loss for Deep Metric Learning*（CVPR 2020），新增可选参数：

```powershell
--alpha-proxy-anchor 0.1 --proxy-anchor-alpha 32 --proxy-anchor-margin 0.1
```

Proxy Anchor 按类别代理聚合正样本和负样本，理论上比当前 Proxy-NCA 风格损失更适合一个 batch 中每类样本较少的情况。它只用于改善已知表征，不直接使用未知标签，默认权重为 0。

在 seed=42、其余配置与 angular/baseline 一致的 5 epoch 实验中，OpenMax + 固定 95% 已知覆盖率结果为：AUROC `0.553`、FPR95 `0.962`、测试已知接受率 `0.956`、未知拒绝率 `0.059`、已知分类准确率 `0.263`。AUROC 比同 seed 原有 OpenMax baseline 的 `0.524` 高，但 FPR95 明显变差，已知分类准确率也偏低，因此不能认定 Proxy Anchor 有效，也暂不扩展多 seed。

当前判断是：ArcFace 和 Proxy Anchor 都能改变已知特征结构，但尚未稳定改善未知检测工作点。下一步应优先研究显式未知空间建模方法（例如 ARPL 的 reciprocal points），而不是继续堆叠多个已知类度量损失。

## 本轮尝试：ARPL-inspired reciprocal points（2026-09-27）

为检验“显式建模未知空间”是否优于仅根据已知类原型/能量打分，新增可选 reciprocal points 训练项和检测分数，思路借鉴 Chen et al., *Adversarial Reciprocal Points Learning for Open Set Recognition*（ECCV 2020，ARPL）。它不是 ARPL 的完整复现：当前实现使用一组可学习向量，令已知特征远离 reciprocal points、纯未知 discovery 特征靠近 reciprocal points，同时保持其与已知分类器原型的间隔；推理阶段以特征对 reciprocal points 的最大余弦相似度作为未知分数。

训练需显式提供纯未知 discovery pool；若 discovery pool 混有已知类，不能把其中样本全部当成未知来训练。可用 `--reciprocal-points 8 --alpha-reciprocal 0.1 --reciprocal-margin 0.2` 开启训练项，再用 `--score-mode reciprocal --threshold-policy known_coverage --target-known-coverage 0.95` 检测。默认关闭，尚未验证前不建议设为默认选项。

在 CIFAR-100 60/40、seed=42/43/44、1200 个已知训练样本、1200 个纯未知 discovery 样本、5 epoch 的快速实验中，对同一 reciprocal 训练模型比较不同检测分数；阈值均按已知验证集 95% 覆盖率校准：

| 分数 | AUROC（均值±标准差） | FPR95（均值±标准差） | 测试已知接受率 | 未知拒绝率 |
| --- | ---: | ---: | ---: | ---: |
| Energy | 0.555 ± 0.010 | **0.894 ± 0.024** | 0.954 ± 0.011 | 0.053 ± 0.016 |
| OpenMax-Weibull | 0.521 ± 0.032 | 0.951 ± 0.009 | 0.956 ± 0.008 | 0.038 ± 0.009 |
| Reciprocal similarity | **0.568 ± 0.011** | 0.918 ± 0.007 | 0.947 ± 0.014 | **0.100 ± 0.024** |

Reciprocal similarity 相对同一 checkpoint 的 Energy，平均 AUROC 提高约 0.014、未知拒绝率提高约 0.047，但 FPR95 恶化约 0.024；所以它改善了部分排序/工作点指标，却没有全面优于 Energy，更不能称为解决了未知检测。三个 seed 的 reciprocal 未知拒绝率为 0.128、0.087、0.087，存在波动。不同 seed 的测试已知接受率在 0.930–0.963 之间，与校准目标 0.95 有小幅偏差；这是有限验证样本分位数阈值在独立测试样本上的泛化误差，应同时报告校准覆盖率和测试覆盖率，不应利用测试标签调阈值。

这组结果支持继续做受控消融，而不是直接扩展为完整大规模训练：先固定训练配置和 seed，比较 reciprocal points 数量（例如 1/4/8/16）与 `alpha-reciprocal` 权重，并同时报告 AUROC、AUPR、FPR95、OSCR、已知接受率及未知拒绝率；若只在某个阈值工作点有提升而 AUROC/FPR95 不稳，应保留为辅助分数/消融，不作为默认检测器。之后再用完整训练数据和至少 3 个 seed 复验。聚类评估还应分开报告候选池纯度和真实未知样本子集的聚类结果，避免检测漏检掩盖聚类本身的能力。

## 全量数据检测器复验（2026-09-27）

为验证小样本筛选结果能否复现，使用 CIFAR-100 60/40、seed=42、完整已知训练集、完整验证/测试集、ResNet-34 已有教师、ResNet-18 学生、5 epoch 训练了一个 reciprocal + discovery-energy 模型；训练使用纯未知 discovery pool。所有评分器在同一个学生 checkpoint 上比较，阈值只由已知验证样本按 95% 覆盖率校准，不用测试标签挑阈值。KNN 参考 Sun et al., *Out-of-Distribution Detection with Deep Nearest Neighbors*（ICML 2022）；ReAct 参考 Sun et al., *React: Out-of-Distribution Detection With Rectified Activations*（NeurIPS 2021）；ViM 参考 Wang et al., *ViM: Out-of-Distribution with Virtual-logit Matching*（CVPR 2022）。当前 KNN/ViM/ReAct 都是项目现有评分器的实现与对照，不代表完整复现上述论文所有设定。

| 同一全量 checkpoint 的评分器 | AUROC | AUPR | FPR95 | 测试已知接受率 | 未知拒绝率 | OSCR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Energy | 0.6491 | 0.5291 | **0.7910** | **0.9488** | 0.1070 | 0.3718 |
| Reciprocal similarity | 0.6139 | 0.5373 | 0.9047 | 0.9525 | **0.1460** | 0.3104 |
| KNN feature distance, k=10 | 0.5692 | 0.4596 | 0.9507 | 0.9495 | 0.0828 | 0.3340 |
| Entropy + KNN distance, k=10 | 0.5866 | 0.4666 | 0.8840 | 0.9485 | 0.0838 | 0.3535 |
| ReAct energy, 90th-percentile cap | **0.6544** | **0.5437** | 0.8233 | 0.9438 | 0.1198 | **0.4021** |
| ViM residual, rank=64（小样本筛查） | 0.5448 | 0.4148 | 0.9161 | 0.9145 | 0.0663 | 0.1582 |

注意：ViM 一行来自同一 seed 的 1200/300/1000 小样本筛查，而不是全量模型；仅为记录筛选结果，不能和上方全量数值直接作严格横向结论。其余行来自同一全量 checkpoint 和完整测试集。全量结果显示，KNN 在小样本上的较好表现没有复现；熵+KNN 也未超过 Energy。ReAct 在 AUROC、AUPR、OSCR 上仅有小幅优势（AUROC +0.005），但 FPR95 更差（+0.032），且测试已知接受率低于目标约 0.6 个百分点，因此目前只能作为检测侧候选，不足以替换 Energy 默认配置。reciprocal 明显提高了未知拒绝率，却损害排序与 FPR95，继续保留作训练/评分器消融，不宜单独作为主方案。

全量聚类报告使用 ReAct 分数和 composite auto-K：候选池 816 个，其中真正未知样本 479 个、被错拒的已知样本 337 个，候选池纯度 `0.587`；自动估计 `K=20`，但真实未知类别数是 40（误差 20）。候选池真实未知子集的 NMI 为 `0.429`，ARI 为 `0.196`。同一模型的 Energy + silhouette auto-K 也估计 `K=20`，候选纯度 `0.582`，未知子集 NMI `0.498`、ARI `0.237`。因此 auto-K 和混杂候选池是新类发现的主要瓶颈：不能只报告聚类准确率或 oracle-K；需分开报告候选纯度、未知召回、已知误拒、auto-K 误差、未知子集聚类，以及在 oracle-K=40 下的聚类上限。oracle-K 只能作诊断上界，不能冒充无监督真实部署结果。

当前建议：暂时保留 Energy 为强基线，并将 ReAct 加入检测消融；不要继续优先堆叠更多 OOD 分数。下一步优先改进自动估计新类数和未知候选净化/拒识边界，并确保任何 auto-K 选择只使用无标签候选特征，测试真值仅用于最终评估。对 reciprocal 和 ReAct 的结论仍是单 seed，需要至少 3 个 seed 的全量配对复验后才能确定是否稳定有效。

## auto-K 上限 bug 修复与候选净化诊断（2026-09-27）

复核上面的全量聚类诊断后发现，`evaluate_cluster_candidates` 曾把搜索上限硬编码为 `K<=20`，而 CIFAR-100 实验的未知类别数是 40。之前 silhouette/composite auto-K 都返回 20，受这个隐藏上限直接影响；因此旧版结果不能用来判断自然簇数为 20。现已删除硬编码限制，新增 `--max-auto-clusters`（默认 50），并把它和评估配置一起记录。该上限是无标签搜索的计算边界，不应根据测试集真实类数调节；实际使用时需要在独立验证/开发划分上预先设定合理范围。

相同全量 ReAct checkpoint、相同 816 个未过滤候选的重跑结果：silhouette 在 `K=2..50` 中选择 `K=38`，与评估真值 `K=40` 相差 2；candidate-pool purity 仍为 `0.587`，未知子集 NMI/ARI 为 `0.475/0.186`。对照 Rousseeuw (1987) 的 silhouette 准则，放宽搜索空间确实消除了旧版“卡在上限”的假象，但 `K=38` 只是这一候选集合和特征表示下的估计，不能据一次实验宣称 auto-K 已解决。新增对角协方差 GMM-BIC 选择（BIC 思路源自 Schwarz, 1978）在同一批候选上选 `K=21`，表现较差；这说明简单的单高斯混合假设不适配当前高维、多形状簇数据，暂时不作为默认方法。

另对 `uncertainty_consensus` 候选净化预先固定保留比例 75% 做了诊断：候选从 816 减为 612，但真正未知召回率由 `1.000` 降到 `0.691`，候选纯度反而由 `0.587` 降至 `0.541`；auto-K 变为 27，未知子集 NMI/ARI 为 `0.487/0.167`。所以当前 consensus 排名没有把未知样本可靠地排在前面，简单 top-ratio 删除不仅没净化，反而丢失约 31% 已检测出的未知样本。该策略应继续关闭，不可根据这次测试标签结果再调保留比例。

当前更合理的改进顺序是：先保留修复后的上限控制，避免人为截断；再在训练/验证开发划分上对比 silhouette、stability 和多个聚类表示，冻结选择策略后仅在测试集报告一次；候选净化需要先提升未知/误拒已知的排序能力（例如基于局部邻域一致性与已知类密度联合建模），不能靠降低保留比例制造表面纯度；若现实设定中未知类别数完全未知，应报告不同预设搜索上限的敏感性，而非用真实 `K=40` 作为算法输入。Silhouette：Rousseeuw, *A Graphical Aid to the Interpretation and Validation of Cluster Analysis*, J. Comput. Appl. Math., 1987；BIC：Schwarz, *Estimating the Dimension of a Model*, Ann. Statist., 1978。当前 GMM-BIC 只借鉴准则作对比，不是新类发现论文算法的完整复现。

## 相对密度评分与开放验证阈值尝试（2026-09-27）

针对候选池混入误拒已知样本，继续检验两条思路。第一条借鉴 Ren et al., *A Simple Fix to Mahalanobis Distance for Improving Near-OOD Detection*（NeurIPS 2021）的 relative Mahalanobis distance（RMD）：从类条件 Mahalanobis 距离中减去全局背景密度距离，避免仅因样本处在全局低密度区域就判为未知。当前实现以已知训练特征拟合类别统计，因 dense precision 求逆在本机出现明显计算阻塞，改用对角全局背景方差作为可运行的轻量近似；因此它是借鉴 RMD 机制的对角近似，不是原论文完整实现。

在同一全量 reciprocal checkpoint、CIFAR-100 完整测试集、已知验证集 95% 覆盖率下，该近似 RMD 得到 AUROC `0.5795`、FPR95 `0.9907`、已知接受率 `0.9508`、未知拒绝率 `0.0540`；相同 checkpoint 的 Energy 为 `0.6491 / 0.7910 / 0.9488 / 0.1070`。结果明显更差，因此不纳入主线；说明背景密度相减并不能自动修复当前表征重叠，协方差/距离假设也需与表示匹配。

第二条检验类条件阈值（按预测已知类分别用已知验证分数分位数校准），参考 conformal prediction 中按组校准/coverage 控制的思想（例如 Angelopoulos & Bates, *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*, 2023）。同一全量模型的 AUROC 不变（`0.6491`），测试已知接受率 `0.9275`、未知拒绝率 `0.1278`；相比全局 Energy 的 `0.9488 / 0.1070`，它只是把更多已知样本拒掉换取稍高未知拒绝，未形成更好的已知覆盖率控制。该小样本每类分位数阈值受有限校准样本和组间分布偏移影响，不能声称有严格 conformal 保证；保留为可选对照，不作为修复方案。

据此新增 `--threshold-policy open_known_coverage`：在 `--open-val-ratio` 预留的已知/未知开放验证子集上，选择满足目标已知接受率约束、同时最大化未知拒绝率的阈值。它明确需要一小份带 known/unknown 身份标签的校准数据，不属于纯无监督开放集检测；AUROC、AUPR、FPR95 等排序指标不因此改变。Energy、seed=42 的完整测试结果为 AUROC `0.6491`、FPR95 `0.7910`、测试已知接受率 `0.9463`、未知拒绝率 `0.1125`；而 open balanced 阈值曾把已知接受率压到 `0.5145` 才得到未知拒绝率 `0.7160`。在 95% known coverage 约束下，开放校准仅带来与 known-only 分位数相近的工作点，没有显著抬升未知拒绝率。这能用于有标注校准样本的部署场景，但不是模型表征本身改善。

这些尝试的文献启发与判断：RMD 通过对照背景密度来消除 Mahalanobis 的低密度偏置，但本任务当前近似结果失败；按组/类分位数有助于处理类别间置信度尺度差异，但有限样本时阈值方差较高；开放验证阈值直接利用未知校准样本，必须与不使用未知标签的主设定分开报告。核心工作仍应回到提高表示质量和候选池局部结构，而不是把阈值校准误当成模型能力提升。下一步宜在冻结 auto-K 修复后，比较候选样本的 kNN 局部密度/邻域一致性与类条件距离联合排序，并用独立开发划分选定机制，再在测试集报告候选纯度、未知召回、误拒已知及聚类指标。

## 审计后第一轮复核（2026-09-27）

本轮没有重新启动最慢的完整训练，而是使用已经完成的、相同数据划分和检测协议下的 E/F 多 seed 结果重新汇总，确认审计修改没有改变历史结果解释：

| 方法 | seed | AUROC | FPR95 | known acc | unknown reject | auto-K |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| E：完整表征 | 42, 123 | 0.6027 ± 0.0169 | 0.8655 ± 0.0255 | 0.4218 ± 0.0040 | 0.0660 ± 0.0141 | 15.0 ± 1.4 |
| F：E + 纯未知 discovery pool NT-Xent | 42, 123 | **0.6397 ± 0.0031** | **0.8413 ± 0.0016** | **0.5221 ± 0.0107** | **0.0864 ± 0.0062** | 11.5 ± 0.7 |

F 相对 E 的方向在两个 seed 上保持一致：AUROC、FPR95、已知分类准确率和未知拒绝率均改善；但这仍只是 2 个 seed，且 F 使用的是由类别划分得到的纯未知 discovery pool，只能视为受控上限实验，不能直接等同于真实无标签混合场景。F 的 oracle-K 聚类 ACC/NMI/ARI 为 `0.2058/0.5053/0.0679`，auto-K 下为 `0.1258/0.3389/0.0426`，说明检测和表征有一定改善，但聚类仍弱，且自动 K 平均只估计到约 12 个。

本轮修正的 auto-K 说明也已同步更新：搜索上限现在由 `--max-auto-clusters` 控制，默认 50；这只是消除了旧版 `K<=20` 的程序限制，不代表自动估计新类数已经可靠。当前仍应把 `oracle K` 作为诊断上限，把 `auto K` 作为真实无标签结果单独报告。

下一轮只做一个受控问题：在相同 seed、训练轮数、学生模型、检测评分器和数据规模下，对比 `discovery-pool-mode unknown` 与 `discovery-pool-mode mixed`。前者回答“纯未知池学习的上限是否真实存在”，后者回答“当无标签池含有已知/未知混合样本时，这个损失是否仍然安全”。在该对照完成前，不把 F 的收益归因于不确定性蒸馏，也不把纯未知池结果写成真实开放场景结论。

该最小对照已经完成：CIFAR-100 60/40、seed=42、预训练 ResNet-34 教师/ResNet-18 学生、2 epochs、512 张已知训练样本、128 张验证样本、512 张测试样本、512 张 discovery pool、同一 `normalized_entropy_mahalanobis` 检测器和 oracle-K 聚类。

| discovery pool | AUROC | AUPR | FPR95 | known acc | unknown reject | candidate purity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `unknown`（纯未知） | **0.5712** | **0.4187** | **0.9233** | 0.1779 | **0.0538** | 0.4545 |
| `mixed`（已知/未知混合） | 0.5158 | 0.3829 | 0.9509 | **0.1902** | 0.0484 | 0.4500 |

这次结果与已有较大规模 E/F 复核的方向一致：纯未知池学习对未知检测更有利，但它使用了类别标签筛出的未知样本，属于受控上限；mixed 池更接近真实场景，却没有在本轮小实验中获得同样收益。两种设置的候选池纯度都只有约 0.45，说明候选池污染仍是聚类瓶颈。该实验只有一个 seed、训练轮数很少，不能作为正式性能结论；它的作用是确认后续必须把 `unknown` 和 `mixed` 分开报告，并优先研究混合池中的可靠候选筛选，而不是继续把纯未知池收益直接归因于整体方法。

对应目录为 `runs/audit_pool_unknown_s42`、`runs/audit_pool_unknown_s42_detect`、`runs/audit_pool_mixed_s42` 和 `runs/audit_pool_mixed_s42_detect`。

## 蒸馏独立验证：标准 KD 与不确定性 KD（小规模，2026-09-27）

为避免把 discovery pool 的影响混入蒸馏结论，本轮关闭 discovery pool、特征蒸馏、SupCon 和原型约束，只保留 CE + KL；教师模型、数据划分、学生结构、训练轮数和检测器完全相同。实验使用 seed=42、2 epochs、512/128/512 数据规模，检测使用 `normalized_entropy_mahalanobis`，跳过聚类。

| 方法 | AUROC | AUPR | FPR95 | known acc | unknown reject | OSCR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 标准 KL KD | **0.4831** | **0.3575** | 0.9509 | 0.1626 | 0.0161 | 0.0968 |
| 不确定性加权 KL KD | 0.4658 | 0.3319 | **0.9080** | **0.1810** | **0.0376** | **0.1184** |

这次单 seed、短训练结果不能证明不确定性 KD 整体优于标准 KD：它改善了 FPR95、已知分类准确率和未知拒绝率，但 AUROC、AUPR 下降。它说明不确定性加权可能改变排序与阈值工作点之间的权衡，不能只看某一个指标；也说明此前“不确定性蒸馏有效”的说法仍未被严格验证。正式结论需要在修正后的固定协议下至少做 3 个 seed，并同时报告排序指标与工作点指标。

当前阶段性结论因此进一步明确：

- 纯未知 discovery pool 学习有较稳定的初步正向信号，但属于上限实验；
- mixed discovery pool 在小实验中没有复现同样收益；
- 不确定性 KD 目前只能作为待验证模块，不能直接称为有效创新；
- 下一步应做固定协议下的 3-seed `standard KD vs uncertainty KD`，然后再决定是否把不确定性权重纳入主模型。

## 严格三 seed 蒸馏复核：Standard KD vs Uncertainty KD（2026-09-27）

本轮补齐了完整规模 CIFAR-100 60/40 划分下的第三个 seed（`3407`），并与已有的 `42`、`123` 结果组成严格配对比较。两种方法使用相同教师模型、ResNet-18 学生模型、预训练初始化、15 个 epoch、相同数据划分和 `normalized_entropy_mahalanobis` 检测器；训练中关闭 discovery pool、特征蒸馏、SupCon、原型、VOS 等其他模块，只改变 `kd-mode`。

oracle-K 检测结果如下，数值为三个 seed 的均值 ± 样本标准差：

| 方法 | AUROC | FPR95 | known accuracy | unknown reject |
| --- | ---: | ---: | ---: | ---: |
| Standard KD | **0.5764 ± 0.0233** | **0.8826 ± 0.0174** | **0.4261 ± 0.0055** | 0.0561 ± 0.0064 |
| Uncertainty KD | 0.5737 ± 0.0340 | 0.8833 ± 0.0165 | 0.4143 ± 0.0042 | **0.0564 ± 0.0114** |

这组正式复核没有支持“不确定性 KD 整体优于标准 KD”：Uncertainty KD 的 unknown reject rate 只高 `0.0003`，同时 AUROC、FPR95、known accuracy 的均值略差，且 AUROC 和 unknown reject 的跨 seed 波动更大。因此当前更严谨的结论是：不确定性加权 KD 已经完成实现，但尚未证明能稳定解决已知/未知特征重叠，也不能直接作为默认主方法或论文创新结论。该结论与当前核心瓶颈一致：未知拒绝率仍约为 `5.6%`，大量未知样本仍被接受为已知；问题不是简单调阈值，而是学生特征和不确定性分数没有形成足够分离。

本轮还有两个实验记录问题需要修正：42/123 的旧版检测报告没有保存 AUPR 和 OSCR，只有 3407 新报告包含这两个字段，因此不能把 `0.4252` 和 `0.2962` 误写成三 seed 均值。后续补跑时必须统一保存 AUROC、AUPR、FPR95、OSCR、known accuracy、known accept rate 和 unknown reject rate。

3407 的新校准诊断中，auxiliary uncertainty head 与已知分类错误的 Pearson 相关系数为 `0.0213`，已知验证集 ECE 为 `0.2452`。但必须注意：本轮为了隔离蒸馏因素，Standard KD 与 Uncertainty KD 都设置了 `alpha_unc=0`，因此该 head 没有参与训练；这组数值不能被解读为 uncertainty target 本身失败。它只说明蒸馏独立对照没有验证 uncertainty head。下一步应单独固定 `alpha_unc>0`，再比较 confidence、classification-error、margin 等 target，并用独立验证集检查 uncertainty-error correlation、AUROC 和可靠性曲线。仅把 `exp(-u_teacher)` 乘到 KL 损失上，也不能自动得到有效的未知检测器。

对应结果目录为 `analysis/audit_kd_standard_full3`、`analysis/audit_kd_uncertainty_full3`，以及 `runs/revised_ms_s3407_B_standard_kd*` 和 `runs/revised_ms_s3407_C_uncertainty_kd*`。本轮还暴露出全量检测包含多次 MC 特征提取和 KMeans 稳定性分析，单次耗时较长；后续应增加特征缓存或快速评估模式，但这属于实验工程优化，不应改变正式评估协议。

当前决策：保留 Uncertainty KD 作为待研究模块和消融项，暂不默认启用；Standard KD 作为更稳定的蒸馏基线。下一步不再盲目调蒸馏权重，而是检查不确定性目标是否真正表示未知风险，并在统一报告协议下研究显式未知空间建模、可靠候选筛选和 mixed discovery pool。

## 本轮新增：VOS 风格虚拟未知特征实验（2026-09-27）

为直接缓解已知/未知特征重叠，新增可选的 VOS-inspired 虚拟未知训练项。当前支持两种生成方式：`batch_center` 从当前已知 batch 的类条件特征中心生成尾部特征，`gaussian` 从已知训练特征拟合的类条件对角高斯尾部采样；随后对虚拟特征施加 Energy 间隔和可选的均匀 logits 约束。该实现是轻量近似，不是 Du et al., *VOS: Learning What You Don't Know by Virtual Outlier Synthesis* 的完整复现；默认 `--alpha-vos 0`，不会改变历史实验。

可用参数：

```powershell
--alpha-vos 0.01 --vos-mode gaussian --vos-tail-scale 2.0 --vos-noise-scale 0.1 --vos-uniform-weight 0.1
```

本轮小规模 CIFAR-100 对照使用相同 seed=42、2 epochs、512/128/512 数据规模、预训练 ResNet-34 教师和 ResNet-18 学生、CE + 不确定性 KD，并使用 `normalized_entropy_mahalanobis` 检测：

| 方法 | AUROC | FPR95 | known acc | unknown reject |
| --- | ---: | ---: | ---: | ---: |
| 不确定性 KD baseline | 0.4658 | **0.9080** | **0.1810** | **0.0376** |
| 初版代理外推 VOS，alpha=0.05 | 0.4613 | 0.9417 | 0.1503 | 0.0538 |
| batch 类中心 VOS，alpha=0.01 | **0.4930** | 0.9479 | 0.1687 | 0.0215 |
| Gaussian 尾部 VOS，alpha=0.01 | 0.4589 | 0.9479 | 0.0798 | 0.0376 |

batch 类中心版本的 AUROC 有小幅提升，说明虚拟尾部特征可能包含未知分离信号；但 FPR95 和未知拒绝率没有改善，不能说明核心问题已经解决。初版代理外推的 `vos` 损失约为 19，训练扰动过强；改为类中心后损失约为 1.5，数值更稳定，但当前目标仍存在排序指标与工作点指标冲突。

当前判断：VOS 只保留为研究消融，不纳入默认主模型，也不继续盲目搜索权重。Gaussian 版本虽然实现了类条件统计量和每轮刷新，但在小规模实验中损害了已知分类，说明当前简单对角高斯尾部与学生特征空间并不匹配。除非后续有新的理论或实现依据，否则不再沿 VOS 方向扩展；下一步回到真实 mixed discovery pool 的候选质量、已知表征学习和不确定性 KD 的严格多 seed 验证。

## 数据协议审计与下一步计划（2026-09-28）

针对“未知拒绝率约为 5.6%，是否由训练集和测试集划分造成”的问题，先审计了当前 CIFAR-100 数据协议。当前流程使用官方训练集和官方测试集：训练集中的 90% 已知样本用于训练，10% 已知样本用于验证；测试集保持独立，包含 60 个已知类和 40 个未知类，每个类别各 100 张测试图像。CIFAR-100 路径没有发现训练/测试样本泄漏，因此目前不能把未知检测较弱直接归因于数据泄漏或样本划分错误。

当前 `splits/cifar100_60_40.json` 是固定的 60/40 类别划分，不是按照 coarse superclass 构造的纯随机难度控制协议。根据 CIFAR-100 的 coarse superclass 标签，40 个未知类中有 35 个与至少一个已知类属于同一 coarse superclass，另外 5 个未知类 `bed`、`chair`、`couch`、`table`、`wardrobe` 来自已知类没有覆盖的 coarse superclass。因此当前测试集混合了细粒度相似未知类和语义上未覆盖的未知类，整体指标会掩盖不同未知类型的差异。

在 `seed=3407` 的 Standard KD 全量测试中，使用相同检测器对未知类别做子集分析：与已知类共享 coarse superclass 的未知子集 AUROC 约为 `0.561`，未共享 coarse superclass 的未知子集 AUROC 约为 `0.492`。这说明类别划分会影响结果，必须报告划分敏感性；但它也没有证明重新划分就能解决特征重叠问题。当前主问题仍然是模型学习到的已知表征和开放集分数没有形成稳定分离。

因此不立即删除现有 CIFAR-100 实验，也不立即用新数据替换它。现有划分继续作为主基准，新增以下补充协议：

1. **当前混合划分**：保留现有固定 60/40 划分，用于保证历史结果连续，并作为主实验协议。
2. **语义困难划分**：尽量让每个 coarse superclass 同时包含已知类和未知类，例如每组 3 个已知类、2 个未知类，共 60/40，用于集中测试细粒度相似未知类的检测能力。
3. **语义隔离划分**：选择 12 个 coarse superclass 作为已知类、8 个 coarse superclass 作为未知类，共 60/40，只作为补充实验，不能替代困难划分或主协议。
4. **跨数据集验证**：在 CIFAR-100 协议稳定后，再使用项目计划中的 CUB-200-2011 验证细粒度新类发现；后续可再考虑 Tiny-ImageNet 或 ImageNet-100。

新的类别划分必须在训练前固定，不能根据测试结果挑选最有利的类别。每个协议应保持相同的模型、训练轮数、检测器和阈值校准规则，并至少运行 3 个随机种子。除总体 AUROC、FPR95、known accuracy 和 unknown reject rate 外，还要按未知类别类型报告结果，并分别报告 oracle-K 和 auto-K 聚类指标。

### 后续执行顺序

1. 生成并审查语义困难划分和语义隔离划分，保存为独立 JSON，不修改现有主划分。
2. 在三个划分上先做小规模 smoke 实验，检查训练、检测、聚类和指标保存是否正常。
3. 如果不同划分下的趋势一致，再进行固定协议的三 seed 完整实验。
4. 对已知/未知特征距离、分数分布、每类误拒与误接收进行分组分析，判断问题来自类别相似性、表征能力还是不确定性估计。
5. 在协议稳定后，将表现最稳定的方案迁移到 CUB-200-2011，而不是用新数据集掩盖 CIFAR-100 上尚未解释的问题。

当前判断是：需要重新划分已有数据集进行敏感性分析，但不应抛弃现有数据；暂时不需要马上下载新数据。数据协议审计是为了确认方法是否稳健，不是为了寻找一个更容易得到高指标的划分。

## 本轮代码更新：可复现的数据协议生成与校验（2026-09-28）

为把上面的数据协议审计落到代码中，本轮新增了：

- `scripts/make_cifar100_splits.py`：读取官方 CIFAR-100 的 fine/coarse 标签，生成三套固定 60/40 类别协议：
  - `random`：带随机种子的随机划分基线；
  - `semantic_hard`：每个 coarse superclass 选择 3 个已知类、2 个未知类，集中测试细粒度相似未知类；
  - `semantic_isolated`：12 个完整 coarse superclass 作为已知类、其余 8 个作为未知类，作为语义隔离补充协议。
- `novel_discovery/data.py`：加载 split JSON 时校验类别是否重复、是否交叉、是否覆盖全部类别，以及 `num_known` 是否匹配。错误协议会在训练前直接报错。
- `tests/test_core_behaviors.py`：增加协议结构和非法 split 校验测试。

生成命令：

```powershell
python scripts/make_cifar100_splits.py --data-root .\data --output-dir .\splits/protocols --seed 42
```

使用示例：

```powershell
python train.py inspect_data --dataset cifar100 --data-root .\data `
  --num-known 60 `
  --split-path .\splits/protocols\cifar100_60_40_semantic_hard.json `
  --limit-train 4 --limit-val 4 --limit-test 8 --image-size 64 --num-workers 0 --device cpu
```

本轮验证结果：三套协议均成功生成并被 `inspect_data` 读取，均为 60 个已知类和 40 个未知类；Python 编译通过，测试为 `65 passed`。这一步没有声称提升模型指标，它解决的是实验协议可控、可复现和不易误配的问题。下一步应在三套协议上运行相同设置的小规模 teacher/student/discover smoke 实验，然后再决定是否进行三 seed 正式比较。

## 本轮代码更新：已知类分层切分（2026-09-28）

审计发现，原流程按全部已知样本随机切分 train/val。在完整 CIFAR-100 上通常不会漏掉类别，但在 `limit-train`、toy smoke 或迁移到样本更少的数据集时，某些已知类可能只出现在训练集或验证集，导致实验结果混入类别覆盖差异。

现已新增：

- `--known-split-mode random`：历史默认行为，保持旧实验可复现；
- `--known-split-mode stratified`：按已知类别分层切分，尽量保证每个有多个样本的已知类同时出现在 train 和 val。

教师训练、学生训练、discover 和 `inspect_data` 都使用同一个参数，避免不同阶段读取出不一致的训练/验证协议。正式的新协议实验建议显式使用：

```powershell
--known-split-mode stratified
```

该修改只减少数据切分噪声，不直接提升未知检测 AUROC；它的作用是让后续比较更能反映算法本身，而不是某个类别是否偶然进入验证集。本轮新增测试后共 `68 passed`。下一步应在三套 CIFAR-100 类别协议上用相同参数进行小规模对照，并同时固定 `known-split-mode stratified`。

另外，`limit-train` 和 `limit-val` 的限量抽样也已接入同一分层逻辑：当样本预算不少于类别数时，会先为每个已知类保留一个样本，再补足剩余预算。若预算小于类别数，则无法保证所有类别都出现，程序会按预算尽可能保持类别覆盖。实际检查中，`limit-train 64` 在 60 个已知类协议下仍覆盖 60 类；`limit-val 32` 覆盖 32 类，符合预算约束。

标签统计对 `Subset` 和 `ConcatDataset` 使用底层索引递归获取，不读取图像、不触发随机增强，避免分层采样过程污染训练前的随机状态。

## 本轮代码更新：已知类别原型间隔约束（2026-09-28）

针对已知类特征重叠问题，在已有 prototype alignment 之外新增了可选的 `prototype_repulsion_loss`。它计算分类器原型之间的余弦相似度，只惩罚超过指定 margin 的类别对：

```text
L_repulsion = mean(ReLU(cos(w_i, w_j) - margin)), i != j
```

该方法只约束已知类别原型，不把未标注样本错误当作未知样本，因此适合作为第一步表征改进。教师和学生均支持：

```powershell
--alpha-proto-repulsion 0.05 --proto-repulsion-margin 0.0
```

默认权重仍为 `0`，历史基线不变。toy smoke 中教师和学生日志均出现非零 `proto_repulsion`，并成功保存 checkpoint；discover 入口也正常运行。但该 smoke 只有 1 个 epoch、64 个样本，不能证明 AUROC 提升。下一步应在固定 CIFAR-100 协议和相同训练设置下，与不加该项的 baseline 做小规模配对实验，再决定是否进入正式多 seed 实验。

### CIFAR-100 配对实验结果（seed=3407）

在 CIFAR-100 60/40、预训练 ResNet-34/ResNet-18、3 epochs、1200/300/1000 样本和相同 `normalized_entropy_mahalanobis` 检测器下，完成了 baseline 与 `alpha_proto_repulsion=0.05` 的配对实验：

| 方法 | AUROC | FPR95 | known accuracy | known accept | unknown reject | candidate purity | cluster ACC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.5335 | 0.9289 | 0.2264 | 0.9074 | 0.0608 | 0.3000 | 0.5500 |
| prototype repulsion, alpha=0.01 | **0.5536** | **0.9008** | **0.2529** | 0.9455 | 0.0582 | **0.4107** | 0.6250 |
| prototype repulsion | **0.5459** | **0.9041** | 0.2116 | **0.9504** | 0.0481 | **0.3878** | **0.7143** |

该结果说明原型间隔约束确实改变了特征空间。`alpha=0.01` 在本次小实验中比 `0.05` 更平衡：AUROC、FPR95、known accuracy 和候选纯度均优于 baseline，unknown reject rate 仅略低于 baseline；`alpha=0.05` 的聚类 ACC 更高，但 known accuracy 和 unknown reject rate 下降更明显。因此只能判定为“排序和聚类的局部改进”，不能宣称已经解决未知检测。完整记录见 `analysis/proto_repulsion_compare_s3407.md`。

下一步不立即继续增大权重，而是先在相同已知覆盖率下比较三种模型，再用至少两个额外 seed 优先验证 `alpha=0.01` 的稳定性。

下一步不立即继续增大权重，而是：

1. 在相同已知覆盖率下比较两种模型，区分真正的排序改善和阈值尺度变化；
2. 在相同设置下补跑至少两个 seed，并测试 `alpha=0.01/0.05`，确认收益是否稳定且不继续损害 known accuracy。

## 本轮继续审计：mixed 池 rejector 与 MC 不确定性增强（2026-09-28）

本轮围绕核心问题“已知/未知特征与分数分布重叠、未知拒绝率低”继续进行公平验证。重点不是继续移动阈值，而是检查独立 rejector 是否能够在更接近真实开放环境的 mixed 无标签池上工作。

### 1. 标准 KD + support-augmented rejector

在完整 CIFAR-100 60/40 测试协议下，使用标准 KD 学生模型、mixed discovery pool、留出的 known open-validation 样本训练 rejector，并把已知特征支持边界分数加入 rejector 输入。结果为：

| 协议 | AUROC | FPR95 | known accept | unknown reject |
| --- | ---: | ---: | ---: | ---: |
| 纯未知池，support-augmented | 0.7199 | 0.7288 | 0.9472 | 0.1638 |
| mixed 池，严格 open-validation support-augmented | 0.5108 | 0.9377 | 0.9598 | 0.0365 |

这说明纯未知池上的较好结果不能直接代表真实 mixed 场景。mixed 池中已知样本会污染 rejector 的“未知”训练侧，且当前学生特征本身没有形成稳定的已知/未知边界；继续只调阈值或只扩大 rejector 并不能解决这个问题。

### 2. MC Dropout 不确定性增强 rejector

新增了 `uncertainty_augmented` 和 `support_uncertainty_augmented` 两种特征模式，并新增 `--rejector-mc-samples`。新模式将以下信号联合输入 rejector：

- 学生特征与分类 logits；
- 辅助 uncertainty head；
- MC Dropout 的 epistemic uncertainty；
- expected entropy 与 aleatoric uncertainty；
- 可选的 class-conditional support score。

该设计参考 Gal and Ghahramani 的 MC Dropout 不确定性估计，以及 Kendall and Gal 对 epistemic / aleatoric uncertainty 的区分。它用于检验“不确定性信号是否能补足特征重叠”，并不声称已经完整实现贝叶斯模型。

在同一 mixed 协议下，`--rejector-mc-samples 4` 的结果为：

| 方法 | AUROC | FPR95 | known accept | unknown reject |
| --- | ---: | ---: | ---: | ---: |
| support-augmented | 0.5108 | 0.9377 | 0.9598 | 0.0365 |
| support + MC uncertainty augmented | 0.5084 | 0.9388 | 0.9577 | 0.0395 |

结果没有改善整体排序，未知拒绝率仅有很小变化。因此当前 MC 不确定性信号不能单独解决特征重叠问题，也不能据此宣称“不确定性建模有效提升了未知检测”。

### 3. 当前判断与修改方向

当前代码检查通过：`83 passed`，并完成 `compileall` 检查。今天的实验进一步确定：

1. 纯未知 discovery pool 是受控上限，不应作为真实 mixed 开放环境的最终结果；
2. 独立 Logistic rejector 在纯未知池有效，但在 mixed 池明显失效；
3. support boundary、虚拟未知、PU、简单伪未知筛选和 MC 不确定性增强都没有稳定解决 mixed 场景；
4. 核心瓶颈仍是学生特征空间没有把未知样本推到已知分布之外，而不是阈值或单一检测分数选择错误；
5. Standard KD 目前仍是较稳定的表示学习基线，不确定性 KD 只能保留为消融项，不能提前宣称优于 Standard KD。

后续优先方向：

- **先改训练协议**：固定 `stratified` 已知类划分，使用完整训练集、至少 3 个 seed，并分开报告 pure-unknown 与 mixed 两种协议；
- **再改表征学习**：在 Standard KD 基础上逐一验证 supervised contrastive、Proxy Anchor、prototype repulsion、特征蒸馏和 angular margin，观察最近已知原型距离与已知/未知分布重叠是否真的改善；
- **改造 mixed 学习方式**：参考 Vaze 的 GCD、Fini 的 UNO、Wen 的 SimGCD 和 FixMatch 的高置信伪标签思想，不再把 mixed 池全部当作未知，而是使用统一 known+novel 空间、周期性伪标签更新、类别均衡和双视图一致性；
- **再考虑 rejector**：若表征空间仍重叠，应停止扩展 rejector；只有在表征改善后，再比较 PU、可靠负样本、energy、Mahalanobis 和 OpenMax 等检测器；
- **严格记录失败实验**：AUROC、AUPR、FPR95、OSCR、known accuracy、known accept、unknown reject、候选纯度和 auto-K 必须同时报告，不能只挑选单个变好的指标。

本轮新增代码主要位于 `novel_discovery/pipeline.py` 和 `train.py`，默认模式保持不变；新 rejector 特征模式只通过命令行显式启用。

## 次日复核：prototype repulsion 是否稳定（2026-09-29）

昨天的待办是用额外随机种子复核 `alpha_proto_repulsion=0.01`。今天在 seed=42、123 上补跑 baseline / repulsion 配对训练与检测，并纳入昨天已有的 seed=3407 同协议小规模结果。所有配对均使用 CIFAR-100 60/40、Standard KD、相同教师、相同 1200/300/1000 数据预算、3 epochs 和 `normalized_entropy_mahalanobis`。

| seed | 方法 | AUROC | FPR95 | known accept | unknown reject | known accuracy |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 42 | baseline | 0.4698 | 0.9408 | 0.9457 | 0.0485 | 0.1464 |
| 42 | repulsion 0.01 | 0.4690 | 0.9474 | 0.9572 | 0.0281 | 0.1612 |
| 123 | baseline | 0.5210 | 0.9224 | 0.9439 | 0.0457 | 0.1766 |
| 123 | repulsion 0.01 | 0.5438 | 0.8944 | 0.9538 | 0.0330 | 0.2228 |
| 3407 | baseline | 0.5335 | 0.9289 | 0.9074 | 0.0608 | 0.2264 |
| 3407 | repulsion 0.01 | 0.5536 | 0.9008 | 0.9455 | 0.0582 | 0.2529 |

三组平均 AUROC 从 `0.5081` 到 `0.5221`，FPR95 从 `0.9307` 到 `0.9142`，有一定排序改善；但未知拒绝率在三个 seed 中都下降，平均从 `0.0516` 降至 `0.0398`。seed=42 的 AUROC 基本不变且 FPR95 变差，正向排序结果主要来自 seed=123/3407。因此它不是稳定解决核心问题的方法，不能默认启用或宣称已有效；只保留为消融候选。不同 seed 实际 known coverage 有差异，工作点均值只能作方向性参考。

这轮结果进一步说明：原型分离可能改善已知类几何结构或检测排序，但没有带来更高未知拒绝率；核心重叠仍在。完整记录见 `analysis/proto_repulsion_recheck_20260929.md`。下一步应使用完整训练数据和 stratified split 做严格多 seed 配对，报告 matched-known-coverage 下的未知拒绝率，并检查最近已知原型距离分布；若重叠仍明显，就停止搜索排斥权重，转向更强的预训练/度量表征或规范的 mixed-pool GCD 目标。

### 完整数据、相同分层协议的复核

为避免历史 baseline 的 random split 与 stratified split 不一致，补训了完整 CIFAR-100 训练集上的 Standard KD baseline，并与 `alpha_proto_repulsion=0.01` 模型进行同协议评估。两者使用相同 seed=42、教师权重、15 epoch、完整 10,000 张测试集、`normalized_entropy_mahalanobis`，并在 known coverage 95% 处比较：

| 方法 | AUROC | AUPR | FPR95 | 测试 known accept | unknown reject | known accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard KD baseline | **0.5309** | **0.4119** | **0.8987** | 0.9537 | **0.0433** | 0.4017 |
| Prototype repulsion 0.01 | 0.5167 | 0.3999 | 0.9047 | 0.9493 | 0.0380 | **0.4105** |

完整数据结果没有复现小样本实验中的排序改善：虽然 repulsion 的 known accuracy 略高，但 AUROC、AUPR、FPR95 和 unknown reject 均变差。分数中位数仍高度重叠：baseline known/unknown 为 `0.059/0.165`，repulsion 为 `0.024/0.097`；known 分数 90 分位与 unknown 分数 90 分位仍接近。这说明当前排斥项没有形成有效的已知/未知检测间隔，应保留为可选消融，不再继续搜索权重，也不作为默认方案。

完整分析见 `analysis/full_proto_repulsion_stratified_s42_20260929.md`。下一步应在固定 checkpoint 上检查最近类原型距离和逐类误差，定位哪些未知类别落入已知类簇；随后比较更强预训练表示或规范的 GCD mixed-pool 统一已知/新类目标。新的方法需使用同 split、matched known coverage，并至少三 seed 验证，避免再以单个小样本 seed 作结论。

## 方法忠实度复核：weighted Sinkhorn 与 novel-mass（2026-09-29）

重新检查训练调用链后，发现旧报告的 weighted-Sinkhorn 配对实验没有独立控制 Sinkhorn 伪标签边际：novel-mass 权重此前同时进入 Sinkhorn assignment 和 loss reduction。因此旧的“加权 vs 等权 Sinkhorn”结论撤回，只保留旧 checkpoint 数字作为探索性记录。代码现在用 `--joint-weighted-sinkhorn` / `--no-joint-weighted-sinkhorn` 将这两种作用拆开。

新增 `scripts/diagnose_novel_mass.py` 直接评估 novel-mass 分数。CIFAR-100 60/40、seed=42、小样本 3 epoch 配对实验中，等权/加权 Sinkhorn 的 novel-mass AUROC 分别为 `0.5664/0.5749`，FPR95 为 `0.8711/0.8165`；但 test-known 标签只用于事后覆盖率诊断时，两组未知拒绝率均约 `0.0608`。项目原 Mahalanobis 检测器下，加权组 AUROC 和未知拒绝率反而下降。该单 seed 结果指标冲突，尚未证明加权 Sinkhorn 能解决低拒绝率问题。

诊断脚本复用项目统一的阈值校准、FPR95 和 OSCR 实现；测试集标签只用于事后指标。测试集 known coverage 重校准是不可部署的诊断结果，不能用于模型选择。完整审计、协议和指标见 `analysis/method_fidelity_and_sinkhorn_audit_20260929.md`。下一步先用其他 seeds 复核真正单因素设置，再决定保留还是停止该方向。

## 本轮审计与 Objectosphere 表征试验（2026-10-01）

本轮先修正了 mixed discovery pool 的 nnPU 先验协议。由于 `limit-discovery` 会在 known/novel 拼接池上再次抽样，请求的 `mixed-known-pool-ratio` 不一定等于训练时实际看到的 known 比例。新增 `known_proportion(dataset)`，并支持 `--discovery-uncertainty-known-prior auto`，将抽样后的实际比例写入 `config.json` 后传入 nnPU；显式数字仍保留给真实部署场景。toy smoke 中请求比例为 `0.2`，实际抽样比例为 `0.01`；CIFAR-100 小规模协议的实际比例为 `0.210833`。

固定 CIFAR-100 60/40、seed=42、同一 teacher/student、1200/300/1000、1200 mixed discovery、3 epoch 和 `normalized_entropy_mahalanobis` 后，手动先验 `0.2` 到自动先验 `0.210833` 的变化为：AUROC `0.5337 -> 0.5492`，FPR95 `0.9391 -> 0.9112`，但 unknown reject `0.0536 -> 0.0434`，OSCR 略降。因此这是实验协议修正和有限排序信号，不是核心问题的解决方案。

随后新增可选的 `--alpha-discovery-objectosphere`。参考 Objectosphere 思路，纯未知 discovery 特征被拉向低范数，已知特征保持最小范数；同时新增 `feature_norm` 与 `normalized_entropy_feature_norm` 检测分数。该损失禁止用于 mixed pool，默认权重仍为 `0`。CIFAR-100 单 seed、3 epoch、`alpha=0.01` 的小规模结果显示，主 `normalized_entropy_mahalanobis` 的 AUROC `0.4901 -> 0.5870`、FPR95 `0.9589 -> 0.8865`，但 unknown reject `0.0510 -> 0.0281`；新范数分数有局部改善但工作点指标不一致。因此 Objectosphere 目前只保留为纯未知、可选表征消融，不能默认启用或宣称已解决已知/未知重叠。

完整协议、命令、结果和下一步要求见 `analysis/protocol_and_objectosphere_pilot_20261001.md`。后续必须使用 full-data、matched known coverage 和至少 3 个 seed 复核，同时报告分数分布重叠和 unknown reject；不能只依据单 seed 的 AUROC/FPR95 调大损失权重。
## 2026-10-01 strict Objectosphere recheck

本轮先检查了实验配置，而不是直接相信已有数字。第一次 full-data Objectosphere 运行遗漏了 baseline 的 `alpha_feat_kd=0.1` 和 `alpha_proto=0.1`，不能作为单因素对比；第二次 treatment 又与旧 baseline 的 discovery-pool 设置不同。这两次结果均保留为审计记录，但不作为方法证据。

随后重新训练了严格配对的 control/treatment：CIFAR-100 random 60/40、seed=42、完整 known 训练集、预训练 ResNet-34/ResNet-18、5 epochs、同一教师和同一 pure-unknown discovery pool，只改变 `alpha_discovery_objectosphere=0` 与 `0.01`。完整结果见 `analysis/objectosphere_full_strict_recheck_20261001.md`。

| 指标 | control | Objectosphere | 变化 |
| --- | ---: | ---: | ---: |
| AUROC | 0.6108 | 0.6283 | +0.0175 |
| FPR95 | 0.8540 | 0.8343 | -0.0197 |
| OSCR | 0.2845 | 0.3306 | +0.0461 |
| known acceptance | 95.12% | 94.65% | -0.47 pp |
| unknown rejection | 7.475% | 7.975% | +0.50 pp |
| accepted-known accuracy | 40.00% | 45.89% | +5.89 pp |

修正后的特征诊断显示 score histogram overlap 从 `0.8202` 降至 `0.7940`，feature-norm overlap 从 `0.8202` 降至 `0.7853`。因此本轮有小幅一致的正向信号，但 unknown rejection 仍然很低，而且只有一个 seed、pure-unknown discovery pool；Objectosphere 目前只能作为可选消融，不能作为已经解决核心问题的主方法。

本轮还修复了一个实验记录问题：检测过程计算了 `feature_norm`，但 `discovery_detail.json` 之前没有正确保存，导致旧的范数诊断被零值污染。现在两条 `run_discovery` 路径都会保存真实范数；toy smoke 已验证非零输出，测试为 `130 passed`。

下一步应优先在第二个固定 seed 和 mixed discovery pool 上复核 Objectosphere。如果 pure-unknown 的信号无法迁移到 mixed 场景，就停止继续调它的权重，转向可靠的 mixed-pool known/novel 统一空间训练目标。不得把本轮 pure-unknown 结果直接写成真实开放环境结论。
## 2026-10-01 full mixed-pool nnPU recheck (seed 42)

本轮严格复核 mixed discovery pool 中的 nnPU 不确定性约束。实验目的不是继续调阈值，而是验证前一轮 seed=123 的正向结果能否在独立 seed 上复现。两组实验使用相同的 CIFAR-100 random 60/40 划分、相同的 ResNet-34 teacher、预训练 ResNet-18 student、完整训练集、5 epochs、mixed pool、`normalized_entropy_mahalanobis` 检测分数、MC=4，以及只用 known validation 校准到 95% known coverage 的阈值；唯一训练变量是 `alpha_discovery_uncertainty_pu` 从 `0` 改为 `0.1`。完整记录见 `analysis/full_mixed_nnpu_recheck_s42_20261001.md`。

| 指标 | mixed baseline | mixed nnPU | 变化 |
| --- | ---: | ---: | ---: |
| AUROC | 0.5866 | 0.6498 | +0.0633 |
| AUPR | 0.4486 | 0.5189 | +0.0703 |
| FPR95 | 0.8667 | 0.8283 | -0.0383 |
| OSCR | 0.2921 | 0.3735 | +0.0814 |
| known acceptance | 94.50% | 95.45% | +0.95 pp |
| unknown rejection | 6.33% | 9.45% | +3.13 pp |
| accepted-known accuracy | 42.01% | 50.50% | +8.49 pp |

这次 seed=42 与 seed=123 的完整 mixed-pool 结果方向一致：AUROC、FPR95、OSCR、未知拒绝率和接受后已知准确率均改善，而且已知接受率没有下降。treatment 日志中 `discovery_uncertainty_pu` 为非零，说明该损失确实参与了训练；两组检测都使用相同的验证集阈值校准规则，因此不能把结果解释为单纯移动测试阈值的收益。

但目前仍不能宣称 nnPU 已经解决核心问题。当前只有两个 seed，未知拒绝率绝对值仍低，且该结果主要说明不确定性/检测排序改善，并不等价于已知和未知 embedding 已完全分离。下一步应使用第三个固定 seed 和匹配 teacher 做同样的 control/treatment 配对，报告三 seed 均值和标准差；若趋势保持，再恢复聚类评估，单独报告聚类 ACC/NMI/ARI、候选池纯度和估计类别数误差。下一轮仍不要把 nnPU 与 Objectosphere、feature repulsion、selective energy 或 candidate gating 叠加，以保持单因素归因。
## 2026-10-01：mixed-pool nnPU 三 seed 复核与组合方向

在 seed=42、123、3407 上完成了相同协议的 full-data mixed-pool baseline / nnPU 配对实验。每个 seed 使用匹配的 ResNet-34 teacher、预训练 ResNet-18 student、CIFAR-100 random 60/40 split、完整训练集、5 epochs、MC=4、`normalized_entropy_mahalanobis`，并只用 known validation 在 95% known coverage 处校准阈值；聚类暂时跳过。唯一训练变量是 `alpha_discovery_uncertainty_pu: 0 -> 0.1`，实际 mixed known prior 由程序自动测量并记录。完整复盘见 `analysis/full_mixed_nnpu_three_seed_summary_20261001.md`。

| 指标 | baseline 均值 +/- 标准差 | nnPU 均值 +/- 标准差 | 平均变化 |
| --- | ---: | ---: | ---: |
| AUROC | 0.5977 +/- 0.0106 | 0.6491 +/- 0.0047 | +0.0514 |
| FPR95 | 0.8632 +/- 0.0121 | 0.8272 +/- 0.0100 | -0.0360 |
| OSCR | 0.3052 +/- 0.0115 | 0.3718 +/- 0.0023 | +0.0666 |
| known acceptance | 94.61% +/- 0.46 pp | 95.24% +/- 0.30 pp | +0.63 pp |
| unknown rejection | 7.11% +/- 0.78 pp | 10.44% +/- 1.55 pp | +3.33 pp |
| accepted-known accuracy | 43.63% +/- 1.41 pp | 50.51% +/- 0.09 pp | +6.88 pp |

三个 seed 的所有主要指标变化方向一致，说明 nnPU 已经是当前最有价值的 mixed-pool 主候选，而不是单个 seed 的偶然结果。它仍没有解决核心重叠：平均未知拒绝率只有 10.44%，之前的表征诊断也显示 feature / Mahalanobis 分布仍有较大重叠。因此准确结论是“不确定性排序和工作点改善”，不是“已知未知 embedding 已完全分离”。

复盘后，下一种值得尝试的组合是 `nnPU + class-wise KNN support-boundary warm-up/ramp`：nnPU 作用于不确定性 head，KNN support-boundary 作用于已知类局部特征支持，两者作用位置互补。组合实验不会加入 Objectosphere、feature repulsion、selective energy 或 EMA candidate gating，因为这些方向在 mixed 场景中结果不稳定或容易受到候选污染影响。组合只与 nnPU-only 做单因素增量比较；若组合无效，就保留 nnPU 单项并停止继续堆叠损失；若有效，再做三 seed 确认。
## 2026-10-01：nnPU 与 KNN 组合复盘、min-class kNN 检测改进

在 nnPU 三 seed 复核后，先尝试了 `nnPU + class-wise KNN support-boundary warm-up/ramp`。该组合在 seed=42 中 AUROC `0.6498 -> 0.6349`、FPR95 `0.8283 -> 0.8340`、OSCR `0.3735 -> 0.3476`，未知拒绝率只从 `9.45%` 增至 `10.33%`，但接受后已知准确率从 `50.50%` 降到 `47.83%`。因此这是误伤已知样本的失败组合，不再继续叠加或调大 KNN 训练损失；完整记录见 `analysis/nnpu_knn_combo_recheck_s42_20261001.md`。

随后保持三个 nnPU student checkpoint 完全不变，只把检测分数从 `normalized_entropy_mahalanobis` 换成 `normalized_entropy_min_class_knn`：对每个样本计算到所有 60 个已知类局部支持的最小 kNN 距离，而不是只计算预测类别距离。三 seed 结果如下：

| 指标 | nnPU + Mahalanobis 均值 | nnPU + min-class kNN 均值 | 平均变化 |
| --- | ---: | ---: | ---: |
| AUROC | 0.6491 | 0.6903 | +0.0413 |
| FPR95 | 0.8272 | 0.7681 | -0.0591 |
| OSCR | 0.3718 | 0.4103 | +0.0385 |
| known acceptance | 95.24% | 95.24% | -0.01 pp |
| unknown rejection | 10.44% | 13.03% | +2.58 pp |
| accepted-known accuracy | 50.51% | 51.53% | +1.02 pp |

三个 seed 的方向全部一致，且已知接受率没有下降，说明该改进不是简单通过误拒已知样本换来的。它支持“未知样本可能被错误分类到某个已知类，预测类局部距离会漏检”的诊断。完整记录见 `analysis/full_mixed_nnpu_minclass_knn_recheck_20261001.md`。

程序现在把 raw min-class kNN 加入 `--score-mode auto` 候选，并增加了单元测试；但当前 auto 选择逻辑会利用 open validation 的已知/未知标签按 AUROC 选分数，因此只能作为分析工具，不是无标签部署规则。本次 auto 实际选中了 `full`，没有自动选到 min-class kNN。当前可复现实验应显式使用 `--score-mode normalized_entropy_min_class_knn --knn-ood`，后续再单独设计不使用未知标签的自动校准策略。
## 2026-10-01：聚类空间复核与当前推荐流程

在三个 seed 上固定 nnPU student、显式 min-class kNN 检测、oracle `K=40`、KMeans 和 normalization，只比较 `projection_pca` 与 `feature_pca`。feature_pca 的候选聚类结果在三个 seed 上全部更好：

| 指标 | projection_pca 均值 | feature_pca 均值 | 变化 |
| --- | ---: | ---: | ---: |
| 候选聚类 ACC | 0.1819 | 0.2006 | +0.0187 |
| 候选聚类 NMI | 0.3698 | 0.3975 | +0.0278 |
| 候选聚类 ARI | 0.0307 | 0.0521 | +0.0214 |
| 候选池纯度 | 0.6470 | 0.6470 | 0 |

候选池纯度不变而聚类指标提升，说明改进来自聚类表示本身。当前推荐实验流程更新为：训练使用 nnPU，检测显式使用 `--score-mode normalized_entropy_min_class_knn --knn-ood`，聚类显式使用 `--cluster-feature feature_pca`；`projection_pca` 保留为消融。完整记录见 `analysis/full_mixed_nnpu_cluster_feature_space_recheck_20261001.md`。

这仍不是最终解决方案：即使 oracle K=40，平均 NMI 只有 0.3975、ARI 只有 0.0521；auto-K 在同一 seed 上因 silhouette / composite 分别选择 K=48 / K=29，说明类别数估计不稳定。下一步应转向真正的 known+novel GCD 训练目标、周期性伪标签更新和类别均衡分配，而不是继续堆叠阈值、KMeans 或后处理分数。

## 2026-10-01：joint memory-bank 跨 batch 一致性尝试

为解决当前 joint discovery 只使用批内邻域、批间伪标签不稳定的问题，新增了可选的 FIFO memory-bank 邻域一致性损失。它保存历史 batch 的 detached feature 和 novel logits，当前样本只与全局近邻的停梯度预测对齐；mixed pool 中还会按 residual novel weight 过滤样本。该机制默认关闭，不影响历史流程。相关参数为 `--alpha-joint-memory-neighbor`、`--joint-memory-size`、`--joint-memory-k`、`--joint-memory-temperature` 和 `--joint-memory-warmup-size`。

在 CIFAR-100 random 60/40、seed=42、1200/300/1200 小规模配对实验中，固定 nnPU、`joint_mixed_residual`、预训练 ResNet、oracle `K=40`、min-class kNN 检测和 `feature_pca` 聚类，只改变 memory-bank 方案：

| 方法 | AUROC | FPR95 | OSCR | unknown reject | candidate purity | candidate NMI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| joint residual baseline | 0.59118 | 0.89091 | 0.15992 | 7.09% | 49.12% | 0.86994 |
| memory, alpha=0.1 | 0.58799 | 0.88760 | 0.15454 | 6.08% | 44.44% | 0.86889 |
| memory, alpha=0.05 + warm-up | 0.59261 | 0.88595 | 0.16142 | 6.84% | 47.37% | 0.84345 |

结果说明 memory-bank 已正确参与训练，但没有改善核心的已知/未知重叠；warm-up 版本只带来可以忽略的 AUROC/FPR95 变化，同时降低候选纯度和 NMI。因此该方向保留为默认关闭的消融选项，不再继续调大权重或继续堆叠。完整记录见 `analysis/joint_memory_bank_pilot_20261001.md`。

当前应回到真正的全局表征学习：参考 GCD/UNO/SimGCD 的 momentum teacher、周期性伪标签刷新、全局 memory queue 和类别均衡分配，但必须先实现与当前 nnPU 主流程的单因素对比。下一步不能把 stale mixed-pool 预测直接当成可靠伪标签，也不能继续只靠阈值、KMeans 或后处理分数解决核心问题。

## 2026-10-01 Angular 复盘与协议审计

当前复盘保留的主流程是 `nnPU + normalized_entropy_min_class_knn + feature_pca`。
nnPU 和 min-class kNN 已在三个 seed 上表现出一致的正向变化；直接 Angular
`alpha=0.05` 只完成了小规模单 seed 验证，暂时属于待复核候选，不应直接写成最终创新结论。

本轮新增了可选的 `--angular-correct-only`，只对当前已正确分类的已知样本施加 Angular
margin。CIFAR-100 random 60/40、seed=42 的对照中，该方法 AUROC 为 `0.5872`，
FPR95 为 `0.8959`，未知拒绝率为 `5.06%`，候选纯度为 `0.4444`；直接 Angular
对照分别为 `0.6084`、`0.8694`、`8.61%`、`0.6071`。因此该选项只保留为消融，默认关闭。

新增的 `--angular-warmup-epochs`、`--angular-ramp-epochs` 以及 uncertainty 修正分数
也已经完成小规模对照，但没有稳定改善未知检测，不能替代主流程。训练日志现在会记录
`angular_active_ratio`，用于确认 Angular 实际作用于多少样本，避免把未生效或样本覆盖率
不同的实验误判为算法改进。

seed=123 的 Angular 复核必须使用与 seed=42 匹配的 teacher：相同 backbone、训练轮数、
训练数据规模和数据协议。当前本地已有的 seed=123 teacher 是另一套 3 epoch/1200 样本
配置，不能直接用于严格对照；在匹配 teacher 生成前，不报告 seed=123 的 Angular 结论。
完整记录见 `analysis/angular_correct_only_pilot_20261001.md` 和
`analysis/angular_schedule_and_uncertainty_score_20261001.md`。

### seed=123 严格复核结果

已使用与 seed=42 相同协议重新训练匹配的 ResNet-34 teacher，并在同一
`nnPU + normalized_entropy_min_class_knn + feature_pca` 流程下比较
`alpha_angular=0` 与 `alpha_angular=0.05`。两组只改变 Angular loss 权重，
其余训练、检测和聚类条件完全一致。

| 指标 | nnPU 基线 | nnPU + Angular | 变化 |
| --- | ---: | ---: | ---: |
| AUROC | 0.5672 | 0.5470 | -0.0202 |
| AUPR | 0.4607 | 0.4379 | -0.0228 |
| FPR95 | 0.8945 | 0.8928 | -0.0017 |
| OSCR | 0.1523 | 0.1420 | -0.0103 |
| known acceptance | 94.64% | 92.46% | -2.18 pp |
| unknown rejection | 7.94% | 8.93% | +0.99 pp |
| accepted-known accuracy | 22.48% | 22.28% | -0.20 pp |
| candidate purity | 0.5000 | 0.4444 | -0.0556 |
| candidate NMI | 0.8494 | 0.8184 | -0.0310 |

这次复核说明 Angular 的拒绝率小幅增加来自更激进的拒绝，并没有形成更好的
已知/未知排序或更纯的未知候选池。因此 Angular 不进入主流程，只保留为消融。
当前更需要验证的是训练充分性：快速对比使用了 1200 个训练样本和 2 个 student
epoch，学生特征可能尚未稳定。下一步应固定 nnPU 算法，增加训练样本或 epoch，
保持检测器、阈值校准和聚类设置不变，再判断特征重叠是否主要来自欠训练。
完整记录见 `analysis/angular_strict_recheck_s123_20261001.md`。

## 2026-10-01：冻结 teacher 候选筛选器复核

为减少 mixed discovery pool 中“高熵但其实是已知类”的候选污染，新增了
`--discovery-selection-model teacher`。该模式只用冻结的 teacher 选择
candidate-gated feature separation 的候选，不参与 student 反向传播，也不会被
错误更新为 EMA；原有 `student` 和 `ema` 模式保持不变。

在 CIFAR-100 random 60/40、seed=123、完整 known training partition、5 个
student epoch、同一 teacher、同一 mixed pool、同一 nnPU 和 feature-separation
权重下，只比较候选筛选器来源。检测固定为
`normalized_entropy_min_class_knn + feature_pca`：

| 指标 | student selector | frozen teacher selector | teacher - student |
| --- | ---: | ---: | ---: |
| AUROC | 0.6899 | 0.6696 | -0.0203 |
| FPR95 | 0.7806 | 0.7722 | -0.0084 |
| OSCR | 0.4160 | 0.4226 | +0.0066 |
| known acceptance | 92.46% | 94.97% | +2.51 pp |
| unknown rejection | 19.85% | 16.38% | -3.47 pp |
| accepted-known accuracy | 53.44% | 54.32% | +0.88 pp |
| candidate purity | 0.6400 | 0.6875 | +0.0475 |
| candidate unknown NMI | 0.6941 | 0.7691 | +0.0750 |

teacher selector 确实提高了候选池纯度和聚类质量，但 validation 阈值直接迁移到
有限测试集时，student selector 的 known acceptance 只有 92.46%，因此不能直接把
它的 19.85% unknown rejection 与 teacher 的 16.38% 比较。仅作为事后诊断，将两组
测试 known score 分别校准到约 95% known acceptance 后，student selector 的未知
拒绝率为 12.16%，teacher selector 为 16.38%，接受后已知准确率分别为 52.73% 和
54.32%。该诊断使用测试 known 标签，不可部署，也不能用于选择模型，但说明 teacher
selector 在公平工作点上有进一步研究价值。

逐新类分析中，40 个未知类只有 9 个误接受率下降，16 个上升，15 个不变，平均
误接受率变化为 `+0.0357`，所以它仍没有让所有未知类整体远离已知特征空间。
该选项目前保留为有希望的候选纯度/工作点消融，不设为默认方案；需要在另一个
seed、独立 known calibration set 和独立 open-validation set 上复核后，才考虑进入
主流程。完整记录见
`analysis/candidate_selector_teacher_vs_student_classwise_s123_20261001.json`
和 `analysis/candidate_selector_teacher_vs_student_s123_20261001.md`。

### seed=42 复核与两 seed 结论

随后用完全相同的 full-data 协议在 seed=42 上复核。teacher selector 的
AUROC 从 `0.6709` 略升到 `0.6753`，FPR95 从 `0.8132` 降到 `0.8000`，但候选
纯度从 `0.7093` 降到 `0.6706`，raw unknown rejection 从 `15.44%` 降到
`14.43%`。在测试 known 标签仅用于事后诊断的 matched 95% known coverage
工作点上，student / teacher 的 unknown rejection 分别为 `16.71%` / `14.68%`。
这与 seed=123 的 teacher 优势不一致，说明 selector 来源的收益具有 seed 敏感性。

两个 seed 的 matched 工作点平均结果为：teacher selector 的 unknown rejection
`15.53%`，student selector `14.44%`；候选纯度为 `0.6790` / `0.6747`，候选
NMI 为 `0.7851` / `0.7389`。teacher 主要在候选池聚类质量上显示出较稳定的局部
价值，但 AUROC 和未知拒绝率并未稳定占优。因此：

- `teacher` 保留为稳定目标候选筛选和聚类质量消融，不设为默认主流程；
- 当前主流程仍使用 `student` selector，以保持与三 seed nnPU 主比较的一致性；
- 不再继续优先调 selector 来源或阈值，下一步应回到更强的表征学习目标，或严格
  隔离的 mixed-pool GCD 目标，直接处理已知/未知特征重叠。

完整 seed=42 记录见
`analysis/candidate_selector_teacher_vs_student_s42_20261001.md`，两 seed 综合见
`analysis/candidate_selector_teacher_vs_student_two_seed_20261001.md`。

## 2026-10-01：固定 checkpoint 的 OpenMax 检测复核

为确认问题是否只是检测器选择，保持
`candidate_sep_student_s42_full/student.pt`、完整 known train bank、random
60/40 split、验证集阈值协议和测试集完全不变，只把当前主分数
`normalized_entropy_min_class_knn` 换成已有的 OpenMax-Weibull 分数。OpenMax
参考 Bendale and Boult 的 OpenMax 思路，但当前实现是基于已知类特征距离尾部的
轻量 Weibull 评分，不是原论文完整的 top-k activation 重校准。

| 指标 | 主分数 | OpenMax-Weibull | 变化 |
| --- | ---: | ---: | ---: |
| AUROC | 0.6709 | 0.5668 | -0.1040 |
| AUPR | 0.5639 | 0.4557 | -0.1081 |
| FPR95 | 0.8132 | 0.9273 | +0.1140 |
| OSCR | 0.3702 | 0.2823 | -0.0879 |
| raw unknown rejection | 15.44% | 4.81% | -10.63 pp |

在测试 known 标签仅用于事后诊断的 matched 95% known coverage 工作点上，主分数
和 OpenMax 的 unknown rejection 分别为 `16.71%` 和 `8.86%`。因此 OpenMax
没有改善当前表征，说明继续替换 post-hoc 检测分数不能解决已知/未知重叠。OpenMax
保留为文献基线，不再作为下一轮主改进方向；后续代码修改应直接作用于表征学习或
严格隔离的 mixed-pool GCD 训练目标。

完整记录见 `analysis/openmax_fixed_checkpoint_recheck_s42_20261001.md`。

## 2026-10-01 今日尝试总结与后续方向

今天的所有对比都围绕同一个核心问题：已知与未知样本在特征和开放集分数上
重叠严重，导致未知拒绝率低。实验过程中优先检查协议一致性，raw unknown
rejection 不再单独作为结论，必要时同时报告 AUROC、FPR95、OSCR、known
acceptance、accepted-known accuracy，以及 matched known coverage 的事后诊断。

### 1. 冻结 teacher 候选筛选器

思路来自 Mean Teacher / teacher-guided pseudo-labeling：在 mixed discovery pool
中，用冻结 teacher 替代不断变化的 student 选择高风险候选，降低候选污染，再把
候选交给 feature-separation 训练。该改动已落实为
`--discovery-selection-model teacher`，并确认 teacher 不参与 student 反向传播、
也不会被错误更新为 EMA。

在 seed=123 和 seed=42 的 full-data 配对实验中，teacher selector 没有稳定改善
AUROC 或未知拒绝率。两个 seed 的 matched 工作点平均 unknown rejection 为
teacher `15.53%`、student `14.44%`，候选纯度为 `0.6790` / `0.6747`，候选 NMI
为 `0.7851` / `0.7389`。seed=123 teacher 的工作点拒绝率更好，但 seed=42
反而更差；逐类分析也显示它只改善部分未知类。

判断：该方法对候选池质量和聚类有局部价值，可以保留为稳定目标消融；不能把它
当作已知/未知特征已经分离的证据，也不设为默认主流程。下一步不再优先搜索
student/EMA/teacher selector 或继续移动阈值。

### 2. 固定 checkpoint 的 OpenMax-Weibull 检测器

思路来自 Bendale and Boult 的 OpenMax：用已知类特征到类中心的距离拟合 Weibull
尾部，作为 post-hoc 未知评分。此次严格固定同一个 student checkpoint、完整
known train bank、random 60/40 split、验证集阈值协议和测试集，只替换检测分数，
避免把训练变化误认为 OpenMax 效果。

结果为主分数 `normalized_entropy_min_class_knn` 对比 OpenMax：AUROC
`0.6709 -> 0.5668`，FPR95 `0.8132 -> 0.9273`，OSCR `0.3702 -> 0.2823`，
raw unknown rejection `15.44% -> 4.81%`；matched 95% known coverage 的
unknown rejection 为 `16.71% -> 8.86%`。

判断：当前表征不适合仅靠 EVT/Weibull 尾部建模，OpenMax 没有缓解核心重叠。
保留为文献检测基线，不再继续调 OpenMax 参数，也不纳入默认流程。

### 3. 今天的代码与质量检查

- 新增并复核 frozen teacher candidate selector 及其单元测试；
- 新增 seed=42 selector 复核、两 seed 汇总和 OpenMax 固定 checkpoint 分析文档；
- `137 passed`；`compileall` 通过；`git diff --check` 通过；
- 中途发现一次实验命令把 `limit-train=1200` 和错误 split 路径带入 OpenMax 对照，
  已将该结果作废并按 checkpoint 原始协议重跑，README 只记录修正后的结果。

### 后续推荐

1. 保持当前主流程 `nnPU + normalized_entropy_min_class_knn + feature_pca`，不要
   再叠加新的 post-hoc 分数或阈值规则。
2. 下一轮优先实现一个与当前主流程单因素隔离的 mixed-pool GCD 表征目标：明确区分
   known anchor、novel prototype 空间和未知候选权重，避免已知和新类再次被迫放入同一
   个错误的平衡 Softmax；伪标签应周期性刷新，并记录候选纯度、类别占用和跨 batch
   稳定性。
3. 对新目标先做 toy smoke 和小规模 CIFAR 配对实验，再用至少两个固定 seed、相同
   teacher、相同数据预算和 matched known coverage 判断是否有效；若没有同时改善
   排序和工作点指标，就停止该方向，不继续堆叠损失。
4. teacher selector 只作为候选池/聚类消融保留；OpenMax 只作为文献检测基线保留。

详细记录：
`analysis/candidate_selector_teacher_vs_student_s42_20261001.md`、
`analysis/candidate_selector_teacher_vs_student_two_seed_20261001.md`、
`analysis/openmax_fixed_checkpoint_recheck_s42_20261001.md`。

## 2026-10-01：轻量整体审计与下一步重点

在继续增加算法之前，对当前程序、实验协议和已有结果做了一轮轻量审计。审计原则是：
“代码里有开关”不等于“方法已经有效”，单个指标变化也不能代替 matched known
coverage 和多 seed 对照。

### 当前可以确认的内容

1. 三 seed full-data 实验支持 `nnPU` 是目前最可靠的 mixed-pool 改进：AUROC、FPR95、
   OSCR、known acceptance 和 accepted-known accuracy 均同方向改善。但平均 unknown
   rejection 仍只有 `10.44%`，所以它改善的是不确定性排序和工作点，不是完整的已知/未知
   特征分离。
2. `normalized_entropy_min_class_knn` 和 `feature_pca` 分别改善了检测排序和聚类表示，
   但二者都不能单独解决特征重叠。
3. frozen teacher selector 对候选聚类有局部价值，但两 seed 的 AUROC 和未知拒绝率不
   稳定，继续作为消融，不进入默认主流程。
4. OpenMax、Angular、memory bank、各种 candidate-only boundary loss 没有形成稳定的
   matched 工作点收益，暂不继续叠加。

### 当前最核心的四个问题

1. **已知表征和分类能力仍不足。** 当前最强 full-data nnPU 结果中，accepted-known
   accuracy 约为 `50%`。这说明很多被接受为已知的样本仍然分类错误；在已知支持没有建好
   之前，未知检测也很难可靠。
2. **mixed pool 的未知伪标签仍然会污染。** 现有 joint 代码有 novel-only、unified、
   residual、novel-mass、candidate gating 和 memory-bank 等选项，但还不是完整的
   UNO/SimGCD 训练协议；novel 权重和 Sinkhorn 分配仍可能依赖同一个正在变化的学生模型。
3. **原型和伪标签缺少稳定的全局更新。** 当前 KMeans 初始化主要是一次性的，批内邻域和
   evolving head 可能造成原型漂移、类别空置和伪标签不稳定。
4. **数据协议需要分层验证。** random 60/40 是当前主协议，semantic-hard 和
   semantic-isolated 只能作为不同协议分别报告，不能混合比较或用单一 split 宣称泛化。

### 重新确定的下一步重点

下一步只优先做“表征学习和 mixed-pool GCD 目标”，暂时停止继续寻找新的 post-hoc
检测分数。目标是形成如下可审计的单因素实验：

- known head 只用已知标签训练；
- novel prototype head 与 known head 解耦，不把所有样本强行放进同一个平衡 Softmax；
- 用 EMA 或冻结 teacher 产生伪标签目标；
- 周期性刷新 novel prototypes / 伪标签；
- 同时记录 prototype occupancy、伪标签跨 epoch 稳定性、候选纯度、accepted-known
  accuracy、AUROC、FPR95、OSCR 和 matched unknown rejection。

本轮新增的 `--joint-prototype-refresh-epochs` 是这个方向的最小实现，默认关闭。toy
smoke 已确认它会按计划执行，但目前没有 CIFAR 性能证据，不能宣称有效。

### 下一轮实验判定标准

先在相同 CIFAR split、teacher、训练数据量、epoch、检测器和阈值协议下，对比“一次性
KMeans 初始化”和“周期性 prototype refresh”。只有同时改善至少一个排序指标和一个
matched 工作点指标，且 accepted-known accuracy 没有明显下降，才保留该方向；如果只
改变 loss 或候选数量，就判定为无效。若失败，则停止继续堆叠 prototype/memory 变体，
转向完整、文献对齐的 UNO/SimGCD 式 mixed-pool GCD 目标。

详细审计见 `analysis/lightweight_project_audit_20261001.md`。

## 2026-10-05：实验协议审计与 matched split 复核

### 发现的协议问题

之前部分 `audit_current_*` 实验不能作为算法效果证据。student 使用的是
`splits/cifar100_60_40.json`，但 teacher checkpoint 来自
`splits/protocols/cifar100_60_40_random.json`。两份 split 的 known 类别不相同，
而 KD 按 logit 下标对齐，因此 teacher 的第 `i` 个 logit 与 student 的第 `i` 个 logit
可能对应不同的真实类别。这不是随机波动，而是实验协议错误。相关历史结果保留用于诊断，
但不再用于证明某个算法有效。

同学的 `quick_lky` 结果也不能直接与当前结果比较，原因包括：训练/验证/测试样本数量不同、
`discovery_pool_mode` 分别为 `unknown` 和 `mixed`、MC 次数不同，以及纯未知池属于受控上限协议。
后续比较必须同时固定 split 文件、teacher checkpoint、数据规模、训练轮数、discovery pool、
MC 次数、评分器和阈值策略。

### 代码修复

- teacher 和 student checkpoint 现在保存 `known_classes` 与 `novel_classes`。
- 加载 checkpoint 时会校验当前 split；known 类别不匹配会直接报错，避免错误语义的 logits
  静默进入 KD。
- 旧 checkpoint 如果只有 `known_classes` 仍可兼容加载，但新实验必须使用包含完整类别元数据的
  checkpoint。
- `tests/test_core_behaviors.py` 新增 split 不匹配检查；当前核心测试和编译检查已通过。

### matched split 实验

本轮重新用当前主 split `splits/cifar100_60_40.json` 训练同一个 teacher，再固定所有条件，
只改变 `alpha_discovery_uncertainty_pu`：baseline 为 `0`，nnPU 为 `0.1`。两组均为 seed 42、
完整 CIFAR-100 数据、pretrained backbone、5 个 student epochs、mixed discovery pool、
known pool ratio `0.2`、同一 teacher、同一 `normalized_entropy_mahalanobis` 评分器、MC=8、
known-only validation 95 分位阈值。

| 方法 | AUROC | FPR95 | OSCR | known acceptance | unknown rejection | accepted-known accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| matched baseline | 0.5453 | 0.8963 | 0.2478 | 94.32% | 6.18% | 38.59% |
| matched nnPU | 0.5809 | 0.8908 | 0.3399 | 95.32% | 5.90% | 50.57% |

这组结果是有效的单因素对照。nnPU 对未知/已知排序、OSCR 和已知分类有明显帮助，但
unknown rejection 从 `6.18%` 降为 `5.90%`，因此不能声称已经解决核心问题。当前核心问题仍是
已知与未知特征/分数重叠；高拒绝率如果伴随大量 known 误拒绝，也不能算真正改进。

### 下一步验证

下一步固定上述两个 checkpoint、数据协议、阈值和 MC 次数，只把检测器换成
`normalized_entropy_min_class_knn --knn-ood`。这个实验回答：当前问题主要来自训练表征，还是
Mahalanobis/entropy 评分器没有利用好已有表征。若两个 checkpoint 的 kNN 结果都同步提升，优先
改检测器；若 nnPU 仍不能超过 baseline，优先改表征学习和 mixed-pool GCD 目标；若只有拒绝率提升
而 accepted-known accuracy 明显下降，则判定为误拒绝，不保留为主方案。

本次 kNN 对照结果如下。除评分器外，其他条件与上一表完全相同：

| 方法 | AUROC | FPR95 | OSCR | known acceptance | unknown rejection | accepted-known accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| matched baseline + min-class kNN | 0.5925 | 0.8600 | 0.2908 | 95.20% | 7.53% | 39.81% |
| matched nnPU + min-class kNN | 0.6183 | 0.8430 | 0.3821 | 94.57% | 9.05% | 51.97% |

这说明 min-class kNN 比当前 Mahalanobis/entropy 评分器更能利用已知类特征库，nnPU 与该评分器
结合后是目前最有希望的工作点。相对同一 checkpoint 的 Mahalanobis/entropy，nnPU+kNN 的
AUROC 从 `0.5809` 提升到 `0.6183`，FPR95 从 `0.8908` 降到 `0.8430`，unknown rejection
从 `5.90%` 提升到 `9.05%`。但是约九成未知样本仍被接受，说明特征空间重叠依然严重；这组
结果应表述为“有效改善但未解决核心问题”。后续不能只继续调 percentile，应优先研究让未知
样本远离 known prototypes / class support 的表征目标，并继续报告 matched known coverage、
accepted-known accuracy 和多 seed 方差。

## 2026-10-05：joint discovery 与候选特征分离复核

本轮继续围绕同一个核心问题做严格单因素复核：已知与未知样本在特征和开放集分数上重叠，
导致未知拒绝率低。实验固定 CIFAR-100 random 60/40 split、teacher/student 协议、训练
数据预算、检测器、阈值校准和聚类设置；只改变 joint discovery 或候选特征分离机制。结果
不能与早期 split 不匹配的历史实验混合使用。

### 1. 无门控 `joint_mixed_residual`

该尝试的动机是让混合 discovery pool 中的样本都参与 novel head，并用 residual novel
weight 减弱低风险样本的影响。结果为：AUROC `0.5630`、FPR95 `0.8880`、OSCR `0.2257`、
unknown rejection `5.60%`。相对于当前严格基线 `nnPU + projection kNN` 的 AUROC
`0.6198`、FPR95 `0.8407`、OSCR `0.3836`、unknown rejection `9.10%`，无门控 joint
明显退化。

历史结论（旧梯度语义）：当时的实验显示该配置退化，但后续方法保真审计发现
`known_residual_weights` 实际保留了梯度，与“停梯度样本权重”的设计不符。因此这组旧实验
只能说明旧实现/旧配置表现不佳，不能证明修正后的 detached residual 无效。修正后方法已经在
2026-10-12 做了 seed 43/44 配对复核；应以本 README 后面的“Joint residual re-audit”作为
当前证据。该方法仍不进入默认主流程，因为修正后的多指标结果依然是混合而非稳定胜出。

### 2. 完整数据候选门控 joint discovery

该尝试只允许候选门控后的一部分高风险样本参与联合 novel discovery，目的是减少 known
污染。结果为：AUROC `0.6320`、FPR95 `0.8198`、OSCR `0.3735`、unknown rejection
`7.50%`、accepted-known accuracy `49.85%`。它对排序指标有局部改善，但 OSCR、未知
拒绝率和已知分类工作点仍不优于严格基线，因此不能称为核心问题已解决。

结论：候选门控可能改善候选池组成，但“高风险”并不等于“可靠未知”。它适合作为候选
纯度消融，不能直接作为 mixed-pool GCD 的完整训练目标。后续若重用，应配合冻结/EMA
教师、跨 batch 稳定性和独立 open-validation，而不是把一次筛选结果当成真伪标签。

### 3. 候选门控 feature separation

本尝试只对 mixed pool 中最高风险约 25% 的样本施加 feature separation loss，分别检查
projection 空间和实际用于 kNN 的 backbone feature 空间。结果如下：

| 方法 | AUROC | FPR95 | OSCR | unknown rejection |
| --- | ---: | ---: | ---: | ---: |
| projection kNN 基线 | 0.6198 | 0.8407 | 0.3836 | 9.10% |
| candidate separation + projection kNN | 0.6208 | 0.8543 | 0.3870 | 8.33% |
| candidate separation + feature kNN | 0.6185 | 0.8668 | 0.3846 | 8.00% |
| features kNN 基线 | 0.6183 | 0.8430 | 未单独记录 | 9.05% |

projection 结果的 AUROC/OSCR 只有极小变化，FPR95 和 unknown rejection 反而变差；
features 空间也没有改善。说明当前 separation loss 没有把未知样本整体推离 known
support，可能只是改变了少量候选样本或分数尺度，不能作为有效解决方案。

### 4. 本轮代码审计工具

训练过程新增了已知验证集表征几何诊断：`feature_within_mean`、`feature_within_q95`、
`nearest_center_distance` 和 `center_margin`。这些量只使用 known validation labels，
用于观察类内紧凑度与类中心间隔，不使用测试未知标签，也不替代开放集指标。新增可选参数
`--save-epoch-checkpoints`，可保存 `teacher_epoch_N.pt` 和 `student_epoch_N.pt`，用于
核对“最终 checkpoint 表现差”究竟来自训练不足、表征退化还是检测器问题；默认关闭，
不改变原有训练流程和模型选择。

### 当前判断与后续方向

本轮没有找到可以进入默认主流程的新方法。当前应保留的主线仍是：

```text
mixed nnPU uncertainty
+ normalized_entropy_min_class_knn
+ projection kNN
+ known-only validation threshold
```

下一步应停止继续堆叠阈值、OpenMax、残差权重和候选后处理，转向真正隔离的 mixed-pool
GCD 表征目标：known classification head 只由已知标签监督，novel prototype 空间与
known head 解耦；由 EMA/冻结 teacher 产生伪标签；周期性刷新 prototype 和伪标签；
记录 prototype occupancy、伪标签跨 epoch 稳定性、候选纯度和 matched known coverage。
先做 toy smoke 和小规模 CIFAR 单因素配对，只有排序指标与 matched 工作点至少各有一项
改善且 accepted-known accuracy 不明显下降，才进入多 seed 完整实验。

本轮三组结果均应作为“已验证但未采用”的负结果保存，不能从小幅 AUROC 变化推断未知
特征已经分离。详细实验日志见对应的 `analysis/` 记录；后续新增实验必须同时注明 split、
teacher checkpoint、数据预算、epoch、评分器、阈值协议和唯一改变因素。

### 代码验证

- `pytest -q`：`155 passed`；
- `python -m compileall -q train.py novel_discovery`：通过；
- `git diff --check`：通过；
- toy teacher/student smoke：通过，确认几何指标会输出，且 `--save-epoch-checkpoints`
  会保存每轮 checkpoint；该 smoke 只验证可运行性，不作为性能结论。

## 2026-10-05：EMA target 与 KMeans 原型同步复核

本轮发现并修复了一个会影响实验有效性的实现问题：启用
`--joint-prototype-init kmeans` 和 `--joint-pseudo-ema-target` 时，KMeans
只更新在线 `novel_head`，原 EMA novel head 仍可能保留随机原型。现在每次
初始或周期性 KMeans refresh 后，都会同步 EMA novel head；之后的参数更新仍
使用无梯度 EMA。修复后 `pytest -q` 为 `155 passed`，toy KMeans + EMA smoke
和 CUDA CIFAR smoke 均通过。

在 CIFAR-100 random 60/40、seed=42、ResNet-34 teacher / ResNet-18 student、
1200/300/1000/1200、3 epochs、mixed pool、K=40、同一检测和聚类协议下，
只比较 `joint-prototype-init=random` 与修复后的 `kmeans`：

| 方法 | AUROC | FPR95 | OSCR | known acceptance | unknown rejection | candidate purity | auto-K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random + EMA soft target | 0.5071 | 0.9260 | 0.0682 | 94.57% | 5.10% | 0.3774 | 20 |
| KMeans + EMA soft target | 0.5247 | 0.9260 | 0.0621 | 95.72% | 5.10% | 0.4348 | 29 |

结论是：KMeans 初始化能改善候选纯度、AUROC 和自动类别数估计，但没有提高
固定 95% known coverage 下的 unknown rejection，OSCR 还下降。因此它只能作为
novel 聚类初始化的可选消融，不能作为解决 known/unknown 分数重叠的主方法；不再
继续盲目增加 KMeans refresh 或调阈值。完整记录见
`analysis/ema_kmeans_sync_recheck_s42_20261005.md`。

## 2026-10-05：prototype refresh 复核

本轮先修复了 prototype refresh 的工程问题：`train.py` 的 KMeans 拟合现在使用
`threadpool_limits(limits=1)`，并支持显式 `n_init`，避免 Windows/CPU 线程过度争用导致
训练进程无输出或占用异常。修复后 `pytest -q` 为 `150 passed`，toy 函数级和 CIFAR
smoke 均能完成，日志确认 `initial` 与周期性 refresh 事件真实执行。

随后在 CIFAR-100 random 60/40、seed=42、同一 teacher、3 epoch、1200/300/1000 数据预算、
K=40 和同一 discovery 评估协议下，对比 joint random prototype、全 mixed pool KMeans
refresh、以及高风险候选子集 KMeans refresh。结果如下：

| 方法 | AUROC | FPR95 | OSCR | known acceptance | unknown rejection | candidate purity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| joint random baseline | 0.5051 | 0.9359 | 0.0648 | 97.04% | 5.61% | 55.00% |
| full-pool KMeans refresh | 0.5013 | 0.9326 | 0.0463 | 93.59% | 6.89% | 40.91% |
| candidate-only KMeans refresh | 0.4993 | 0.9326 | 0.0516 | 92.43% | 9.44% | 44.58% |

结论是：候选子集能比全池 refresh 减少一部分污染，但两种 refresh 都没有稳定改善
AUROC/OSCR，且 known acceptance 明显下降；因此暂不把它设为默认方法，也不把未知拒绝率
单独上升解释为核心问题解决。完整日志见
`analysis/prototype_refresh_recheck_s42_20261005.md`。

随后复核了 joint candidate gating。固定同一 teacher、split、seed、3 epoch、数据预算、
K=40 和检测协议，只比较 student hard gate、student soft gate、以及 frozen teacher hard
gate：

| 方法 | AUROC | FPR95 | OSCR | known acceptance | unknown rejection | candidate purity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| joint random baseline | 0.5051 | 0.9359 | 0.0648 | 97.04% | 5.61% | 55.00% |
| student hard gate | 0.4882 | 0.9326 | 0.0477 | 93.42% | 3.83% | 27.27% |
| student soft gate | 0.5031 | 0.9490 | 0.0758 | 93.91% | 6.38% | 40.32% |
| frozen teacher hard gate | 0.5046 | 0.9276 | 0.0547 | 96.55% | 4.34% | 44.74% |

student hard gate 会造成 joint 信号稀疏；soft gate 虽然 OSCR 有小幅改善，但 FPR95 和
known acceptance 变差；teacher gate 能提高候选纯度，却没有改善 AUROC 或 unknown rejection。
因此 gating 仍不能解决核心的 known/unknown 表征重叠问题。完整记录见
`analysis/joint_candidate_gate_recheck_s42_20261005.md`。结合前面的 prototype refresh 和
residual weighting 结果，下一步应停止继续堆叠 KMeans、阈值和候选门控，转向重新学习
可分的表示：known head 只接受已知监督，novel 分支使用 EMA/冻结 teacher、全局 memory
bank 和稳定伪标签更新，并记录候选纯度、prototype occupancy 和跨 epoch 一致性。

本轮还确认了两个必须遵守的实验协议：teacher backbone 必须与 checkpoint 匹配；novel head
的 `num_novel` 必须与训练 checkpoint 的 K 一致。违反这两点的命令被程序拒绝，不能作为实验
结果。mixed-pool soft residual weighting 的早期版本曾呈现误拒绝倾向，但其权重梯度语义后来被
发现不符合设计；该旧结论已由修正后审计限定，不能泛化到 detached residual。当前 detached
版本仍不进入默认流程，原因是两 seed 的排序、固定工作点与候选聚类指标没有一致改善。后续应
停止只调阈值和候选门控，继续改进 known/novel 解耦表征目标。

补充的 residual weighting 对照属于旧梯度实现。它按已知分类器的 residual weight 对 joint loss
软加权，训练日志中的平均权重从 `0.886` 降到 `0.797`，说明实现确实生效；但 AUROC 为
`0.4952`、FPR95 为 `0.9375`、OSCR 为 `0.0629`，相对 joint-random baseline 的
`0.5051/0.9359/0.0648` 没有改善，unknown rejection 的上升伴随 known acceptance 从
`97.04%` 降到 `94.24%`，属于误拒绝倾向。该方法不进入默认流程。详细记录见
`analysis/prototype_refresh_recheck_s42_20261005.md`。后续审计发现 residual weight 未 detach；
因此该结果是历史实现结果，不是当前 detached residual 的有效性证据。修正后配对实验见
`analysis/joint_residual_fidelity_recheck_20261012.md`。

补充的 assignment 诊断显示，单纯增大 discovery batch 也不能解决 novel head 未形成
稳定分配的问题：batch 64 对照的 AUROC/FPR95/OSCR/unknown rejection 为
`0.5051/0.9359/0.0648/5.61%`，batch 512 为 `0.4973/0.9161/0.0631/4.59%`，joint
loss 仍约为 `3.685`，接近 `log(40)=3.6889`。toy K=4 smoke 中 assignment entropy
为 `1.3772`（均匀上限 `1.3863`）、max probability 为 `0.2896`（均匀值 `0.25`），
active prototypes 约为 `2.75/4`，说明分配仍接近均匀且存在 prototype 使用不足。后续
应实现跨 batch 的全局 assignment/memory bank，并在实验中报告 occupancy、entropy 和
跨 epoch 稳定性，而不是继续调整 batch 或阈值。详见
`analysis/joint_assignment_diagnostic_s42_20261005.md`。
### 2026-10-05：全局 assignment 与 soft pseudo-label 复核

本轮针对 joint novel head 的两个可检验原因做了单因素实验：批内 Sinkhorn 样本太少，可能导致原型分配近似均匀；同时将 Sinkhorn 概率直接 `argmax`，可能把早期随机差异放大成 prototype collapse。所有实验固定 CIFAR-100 random 60/40、seed=42、同一 ResNet-34 teacher、ResNet-18 student、1200/300/1000/1200 数据预算、3 epoch、batch=64、mixed pool、K=40 和同一检测/聚类协议。

| 方法 | AUROC | FPR95 | OSCR | known acceptance | unknown rejection | 候选纯度 | 末轮活跃原型数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| joint random baseline | 0.5051 | 0.9359 | 0.0648 | 97.04% | 5.61% | 55.00% | 约 5 |
| global assignment，memory weight=1.0 | 0.5001 | 0.9293 | 0.0658 | 93.91% | 7.14% | 43.08% | 约 5 |
| global assignment，memory weight=0.1 | 0.5120 | 0.9359 | 0.0681 | 96.22% | 5.61% | 48.89% | 约 17 |
| hard pseudo，balance=0.1 | 0.4971 | 0.9293 | 0.0683 | 88.65% | 10.46% | 37.27% | 约 9 |
| hard pseudo，balance=1.0 | 0.4958 | 0.9095 | 0.0659 | 93.09% | 8.16% | 43.24% | 约 8 |
| soft pseudo，balance=1.0 | 0.5014 | 0.9457 | 0.0632 | 91.94% | 6.12% | 32.88% | 约 25 |

global assignment 确实改变了跨 batch 伪标签，但 memory weight=1.0 时历史队列压制当前 batch，出现原型集中；weight=0.1 能减轻集中，却没有提升 unknown rejection 或候选纯度。hard pseudo-label 会让分配变得更尖锐，但主要是误拒绝已知样本换来的；增大 balance 权重也无法恢复 40 个原型。soft pseudo-label 在训练诊断上保留了更多活跃原型，说明 `argmax` 确实是塌缩原因之一，但检测和候选纯度仍变差，表明“分配更均匀”不等于“学到了真实未知语义”。

因此这些 joint assignment/pseudo-label 选项全部保持默认关闭，不再继续在低预算 mixed pool 上调标量权重。它们只作为诊断性消融保留。完整协议和原始结果见 `analysis/joint_global_assignment_and_soft_pseudo_s42_20261005.md`。当前主候选仍是 full-data mixed-pool nnPU + min-class kNN；joint discovery 后续若继续，应加入 EMA/frozen target、prototype occupancy、跨 epoch assignment stability，并明确把 known support 与 novel partition 解耦，不能只靠 memory bank 传播受污染预测。

### 2026-10-05：nnPU warm-up/ramp 复核

为检查混合池 nnPU 是否因过早施加而放大初期错误排序，新增了默认关闭的
`--discovery-uncertainty-pu-warmup-epochs` 和
`--discovery-uncertainty-pu-ramp-epochs`。本次只改变 nnPU 的启用时序：立即启用
的 `alpha=0.1` 对比第 1 个 epoch 关闭、第 2 个 epoch 使用 0.05、第 3 个
epoch 起使用 0.1；其它训练、数据 split、teacher、检测器和阈值保持一致。

完整 CIFAR-100 seed=42 对照结果如下：

| 方法 | AUROC | FPR95 | OSCR | known acceptance | unknown rejection | accepted-known accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| immediate nnPU | 0.7009 | 0.7608 | 0.4134 | 95.83% | 12.78% | 51.32% |
| nnPU warm-up/ramp | 0.6970 | 0.7452 | 0.3987 | 94.12% | 14.40% | 50.15% |

该策略确实提高了 FPR95 和当前工作点的未知拒绝率，但 AUROC、OSCR、已知接受率
和接受后已知准确率下降，因此不能称为全面改进，也不能据此宣称表征重叠已解决。
它保留为可选消融，当前主流程仍是立即 mixed-pool nnPU + 显式 min-class kNN。
详细记录见 `analysis/nnpu_warmup_ramp_recheck_s42_20261005.md`。

## 2026-10-05：已知类几何紧凑性复核

针对已知/未知特征重叠，本轮只在可靠的已知标签上测试了三种辅助表征目标：批内 Center Loss、类内半径 hinge，以及样本到自身类中心和最近错误类中心的相对 center-margin。三组实验均固定 CIFAR-100 random 60/40、seed=42、匹配 teacher、完整数据、5 epochs、mixed-pool immediate nnPU、min-class kNN 检测和 95% known coverage 阈值。

| 方法 | AUROC | FPR95 | OSCR | known acceptance | unknown rejection | accepted-known accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| immediate nnPU baseline | 0.7009 | 0.7608 | 0.4134 | 95.83% | 12.78% | 51.32% |
| nnPU + center loss, alpha=0.05 | 0.6962 | 0.7757 | 0.4014 | 94.78% | 13.40% | 50.11% |
| nnPU + radius hinge, alpha=0.05 | 0.6875 | 0.7777 | 0.3902 | 94.72% | 14.73% | 49.39% |
| nnPU + center-margin, alpha=0.05 | 0.6941 | 0.7500 | 0.4187 | 94.00% | 14.98% | 52.84% |

结论：Center Loss 和 radius hinge 没有改善开放集排序，未知拒绝率的增加伴随已知误拒绝，因此默认关闭，仅保留消融。center-margin 改善 FPR95、OSCR 和接受后已知准确率，但 AUROC 与 known acceptance 下降，属于有局部价值但尚未稳定有效的方向，不能作为主流程。完整记录见 `analysis/known_geometry_compactness_recheck_s42_20261005.md`。

代码新增可选参数 `--alpha-center`、`--alpha-radius`、`--known-feature-radius`、`--alpha-center-margin` 和 `--center-margin`，默认均不启用；相关损失和梯度测试已加入，当前测试为 `133 passed`。下一步只做低权重 center-margin 复核；若仍是“工作点改善、整体排序下降”，就停止堆叠已知类几何损失，回到 mixed-pool 的解耦表征学习。

## 2026-10-05：不确定性加权 discovery feature-margin 三 seed 复核

针对核心的已知/未知表征重叠，本轮新增可选损失：对 mixed discovery pool 两个增强视图，按学生不确定性（detach 后作为软权重）惩罚样本与最近已知类分类器原型过于相似；没有给 discovery 样本分配硬未知标签。训练损失权重为 `--alpha-discovery-uncertainty-feature-margin 0.05`，相似度间隔为 `--discovery-uncertainty-feature-margin 0.2`，默认权重为 0。该设计是本项目的实验假设，借鉴不确定性软加权和 margin 表征学习的一般思路，不是对某篇论文算法的直接复现。

在 CIFAR-100 random 60/40、完整数据、seed 42/123、匹配预训练 ResNet-34 teacher / ResNet-18 student、5 epochs、mixed pool、`nnPU=0.1` 的配对实验中，只增加上述损失。baseline 与 treatment 均重新使用完全相同的 `normalized_entropy_min_class_knn`、feature kNN `k=10`、MC=8 和 known-validation 95% coverage 阈值评估，聚类关闭以隔离检测结果：

| Seed | 方法 | AUROC | FPR95 | OSCR | known acceptance | unknown rejection | accepted-known accuracy |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | nnPU baseline | 0.7012 | 0.7590 | 0.4110 | 95.55% | 13.40% | 51.19% |
| 42 | + uncertainty feature-margin | 0.7108 | 0.7348 | 0.4132 | 95.30% | 13.90% | 50.87% |
| 123 | nnPU baseline | 0.6830 | 0.7693 | 0.4071 | 94.48% | 14.08% | 51.91% |
| 123 | + uncertainty feature-margin | 0.7091 | 0.7282 | 0.4449 | 94.62% | 14.88% | 55.33% |
| 3407 | nnPU baseline | 0.6868 | 0.7685 | 0.4115 | 95.42% | 12.70% | 51.56% |
| 3407 | + uncertainty feature-margin | 0.6969 | 0.7595 | 0.4066 | 94.95% | 13.35% | 50.80% |

三 seed 的平均 AUROC 为 0.6903→0.7056，FPR95 为 0.7656→0.7408，OSCR 为 0.4099→0.4216，未知拒绝率为 13.39%→14.04%；AUROC、FPR95、未知拒绝率三个方向在三 seed 一致，但 OSCR 在 seed 3407 回退，且 known acceptance 平均略降（95.15%→94.96%）。全量特征诊断（27,000 张已知训练图像、10,000 张开放测试图像）中，三种距离的排序 AUROC 在每个 seed 都改善，九个直方图 overlap 都下降，支持该损失确实改变了表征几何，而不只是移动阈值；但 overlap 仍约为 0.68–0.77，核心问题并未解决。当前是值得深入验证的候选，而不是已证明最终有效的方法：仍默认关闭。随后已完成预先限定的低权重 `alpha=0.025` 对照，固定间隔 0.2 与其它全部设置，结果见下文。

低权重 `alpha=0.025` 的 seed-42 复核现已完成：AUROC/FPR95/OSCR/unknown rejection 为 `0.6934/0.7275/0.3978/12.28%`，相较 nnPU baseline 的 `0.7012/0.7590/0.4110/13.40%`，只有 FPR95 改善；known acceptance 和 accepted-known accuracy 也下降。三种全量距离几何 AUROC 均轻微下降，原型与质心 overlap 变差。因此降低权重没有保留 alpha=0.05 的几何/排序收益，停止盲目扫权重；`alpha=0.025` 记为负向消融，`alpha=0.05` 仍是有三 seed 正向排序和几何证据、但任务效用有 seed 间波动的候选。下一步优先审计不确定性软权重本身的分布及其未知纯度/已知污染，再决定是否改软门控或渐进启用。

实验完整记录、seed3407结果、低权重负向消融及协议陷阱说明见 `analysis/uncertainty_feature_margin_recheck_20261005.md`。注意：重叠诊断脚本默认是小样本预算，正式比较必须显式传 `--limit-train 0 --limit-val 0 --limit-test 0 --limit-discovery 0`；本轮误用默认值的输出只作为 pilot，不纳入全量结论。有效训练必须显式传 `--discovery-pool --teacher-backbone resnet34`；训练前被程序拒绝的命令未计入结果。当前完整测试为 `158 passed`（2 条环境/测试写法 warning）。

## 2026-10-05：不确定性软门控替代方案复核

上一轮审计发现，原 uncertainty head 在 mixed discovery pool 上的未知排序 AUROC（seed 42/123/3407 为 0.6444/0.6623/0.5876）弱于同一模型的 `1-MSP`（0.6822/0.7046/0.6891），且 uncertainty 权重 ESS 很高，接近近似均匀加权。本轮新增可选参数 `--discovery-feature-margin-weight-source`，比较原 uncertainty、`1-MSP` 以及二者乘积门控；默认仍为 `uncertainty`，不影响旧实验。

固定 CIFAR-100 seed=42、完整数据、同一 teacher、5 epochs、mixed pool、nnPU=0.1、feature-margin 权重 0.05/间隔 0.2、同一 kNN 检测器和 95% known coverage 阈值，仅改变门控来源：

| 方法 | AUROC | FPR95 | OSCR | known acceptance | unknown rejection | accepted-known accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| nnPU baseline | 0.7012 | 0.7590 | 0.4110 | 95.55% | 13.40% | 51.19% |
| uncertainty gate | 0.7108 | 0.7348 | 0.4132 | 95.30% | 13.90% | 50.87% |
| `1-MSP` gate | 0.6874 | 0.7603 | 0.3856 | 94.72% | 13.35% | 48.64% |
| uncertainty × `1-MSP` gate | 0.7010 | 0.7477 | 0.4083 | 94.92% | 13.08% | 51.01% |

结论：直接用 `1-MSP` 作为 feature-margin 权重无效，整体低于原 uncertainty gate；乘积门控能部分恢复性能，但仍未超过原方法。因此停止继续盲目尝试门控来源或权重扫描。当前更值得尝试的是用 EMA/冻结模型产生稳定门控，并配合 warm-up/ramp，检查是否是 batch 内自反馈权重导致表征更新噪声；如果仍无效，就停止堆叠 mixed-pool feature penalty，转向解耦的表征学习/拒识器目标。完整记录见 `analysis/uncertainty_gate_alternatives_s42_20261005.md`。

随后继续验证了两个时序方案。EMA uncertainty gate（decay=0.99）结果为 `AUROC/FPR95/OSCR/unknown rejection = 0.6943/0.7563/0.3888/13.73%`，低于原 uncertainty gate；这不支持“当前 student 自反馈是主要原因”的假设。当前 student 的 warmup/ramp（前 1 epoch 关闭，第 2 epoch 线性增加，第 3 epoch 达到完整权重）结果为 `0.7007/0.7550/0.4276/14.30%`，OSCR、unknown rejection 和 accepted-known accuracy（53.65%）改善，但 AUROC、FPR95 和 known acceptance 变差。全量几何诊断也是混合结果：classifier prototype 变差，centroid 和 nearest-sample 改善，不能称为稳定减少特征重叠。因此停止继续盲调 EMA decay 或 warmup/ramp；原 uncertainty gate 仍是这一族方法中最有希望的候选，但后续应转向解耦表征/拒识器目标或更可靠的不确定性监督。

本轮新增的可选参数包括 `--discovery-feature-margin-weight-source` 的 `ema_uncertainty`、`ema_msp`、`ema_product`，以及 `--discovery-uncertainty-feature-margin-warmup-epochs`、`--discovery-uncertainty-feature-margin-ramp-epochs`；默认行为不变。EMA smoke、warmup/ramp 完整训练与同协议检测均已完成，当前测试仍为 `158 passed`。完整记录见 `analysis/uncertainty_gate_alternatives_s42_20261005.md`。
## 2026-10-05: mixed-pool nnPU risk formula recheck

This round first rechecked the feature scaling protocol. The target
`support_uncertainty_augmented + nnPU` experiment already used joint
standardization inside `fit_nnpu_feature_rejector`; its recheck reproduced the
previous result exactly (AUROC `0.70094`, FPR95 `0.74933`, OSCR `0.33865`,
known acceptance `94.58%`, unknown rejection `16.23%`). It is therefore not
promoted over the simpler support-only representation.

The next code change added the opt-in `--rejector-nnpu-risk nu_corrected`.
It uses the direct non-negative negative-unlabeled risk decomposition for a
mixed pool, while `legacy` remains the default for compatibility. The change
is motivated by PU/NU risk-estimation work such as du Plessis et al. and Kiryo
et al.; this project uses a small linear rejector and does not claim to
reproduce those complete methods.

Under the same full-data CIFAR-100 random 60/40 protocol, matched checkpoint,
support-augmented features, known prior `0.2125984252`, support quantile
`0.95`, and 95% known-coverage threshold, the three-seed means were:

| Risk | AUROC | FPR95 | OSCR | Known acceptance | Unknown rejection |
| --- | ---: | ---: | ---: | ---: | ---: |
| legacy | 0.71125 | 0.73956 | 0.35414 | 95.07% | 16.19% |
| nu_corrected | 0.71411 | 0.73839 | 0.35478 | 95.02% | 16.57% |

The corrected formula is worth retaining as a candidate: AUROC and FPR95
improve in all three seeds, and the average known-acceptance change is only
`-0.04` percentage points. However, the improvement is small, OSCR and the
operating-point unknown rejection are not better in every seed, and the
unknown rejection remains low. This does not solve known/unknown feature
overlap. The main unresolved direction remains a representation or mixed-pool
rejector objective that creates a stronger boundary, rather than more
threshold tuning. Full details are in
`analysis/nnpu_risk_formula_recheck_20261005.md`.

An interaction check combined `nu_corrected` with the previously weaker
`support_uncertainty_augmented` features on seed 42. It produced
AUROC/FPR95/OSCR/known acceptance/unknown rejection of
`0.70482/0.74917/0.34007/94.52%/16.60%`, versus
`0.70697/0.74517/0.34184/94.77%/16.40%` for support-only corrected risk.
The uncertainty coordinates therefore do not complement the corrected risk;
this combination is rejected and will not become a default.

The nonlinear follow-up added an opt-in two-layer MLP nnPU rejector. It
improved AUROC/FPR95 on seeds 42 and 123, but failed severely on seed 3407
(AUROC `0.50472`, known acceptance `100%`, unknown rejection `0%`). The
three-seed MLP mean (`AUROC 0.65642`, `FPR95 0.78722`, `OSCR 0.31221`, unknown
rejection `12.30%`) is worse than corrected linear nnPU, so MLP is rejected as
a default. This exposes substantial optimization/seed sensitivity in the
nonlinear mixed-pool risk fit. Any ensemble/regularization follow-up must be
selected using a predeclared validation-only protocol, not the test set. See
`analysis/nnpu_risk_formula_recheck_20261005.md`.

## 2026-10-05: review and selective absorption of the `lky` branch

Reviewed branch head `4e0cbec` (8 commits ahead of the then-current GitHub
`main`, 19 behind; therefore not a safe whole-branch merge). The branch adds
an older standalone `discovery_selection.py`, experiment runners/reports,
ImageFolder protocol changes, and detection/clustering diagnostics. The
standalone selector overlaps with the more developed candidate gating,
neighbor filtering, EMA weighting, and multi-criterion auto-K code already in
this checkout, so it was not copied as a second implementation. The peer
branch's ImageFolder warning did expose an incomplete local fix: `ImageFolder`
has integer `targets` as well as class-name folders, and the generic metadata
helpers had been checking integer targets against a name-keyed known-class
map. `_known_labels`, `_known_flags`, and `unknown_subset` now explicitly map
ImageFolder samples by class name. A regression test checks known/unknown
labels, unknown-pool membership, known-only stratified labels, and the
mixed-pool known fraction.

### Recheck of the branch's discovery-pool NT-Xent result

Before training another model, the checked-in local E/F run artifacts were
re-analyzed from their per-run configs and detection reports. This is an audit
of existing experiments, not a fresh training run. Across seeds 42 and 123,
both used CIFAR-100 60/40, 64px inputs, 15 epochs, the same recorded KD,
feature-KD, SupCon, and prototype settings. F additionally enabled
`alpha_discovery=0.05`, NT-Xent, and `discovery_pool_mode=unknown`; this is an
unknown-only pool selected by the known/novel split, not a fully mixed,
unfiltered open-world pool. Detection used the saved oracle-K reports.

| Local run artifacts (mean ± sample std, n=2) | AUROC | FPR95 | OSCR | known acc (all known) | known acceptance | unknown rejection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E: full representation | 0.5823 ± 0.0119 | 0.8829 ± 0.0008 | 0.3118 ± 0.0124 | 0.4068 ± 0.0172 | 95.35% ± 0.59pp | 5.89% ± 0.41pp |
| F: E + unknown-only discovery NT-Xent | 0.6397 ± 0.0031 | 0.8413 ± 0.0016 | 0.4084 ± 0.0069 | 0.5221 ± 0.0107 | 95.03% ± 0.11pp | 8.64% ± 0.62pp |
| F − E | +0.0574 | −0.0416 | +0.0966 | +0.1153 | −0.32pp | +2.75pp |

The direction is favorable for all listed detection/known-class metrics in
both seeds, so discovery-pool contrastive learning merits a controlled
follow-up. It does not establish that the main mixed-pool problem is solved:
the training pool was prefiltered to unknown classes, the comparison has only
two seeds, and rejection is still low. Oracle-K candidate clustering NMI was
nearly unchanged (`0.5046` to `0.5053`); ARI rose from `0.0398` to `0.0679`.
The branch's committed aggregate reports E AUROC `0.6027 ± 0.0169`, whereas
the current local E reports recompute to `0.5823 ± 0.0119`; F agrees at
`0.6397 ± 0.0031`. Since the saved configs do not include checkpoint/source
hashes, the exact discrepancy cannot be resolved from the reports alone. Do
not quote the branch's `F − E` effect as a fully reproducible result until
both rows are rerun from hashed checkpoints and a recorded code revision.

### Verification performed

- The newly added ImageFolder regression test initially failed on the
  integer-target/name-key mismatch, then passed after the helper fix.
- Re-analysis outputs are in `analysis/lky_branch_recheck_20261005/` and are
  generated from the existing E/F reports; they do not represent new training.
- Other branch additions (temperature/ECE summaries, per-class error reports,
  and multi-seed aggregation) are already present locally in more extensive
  forms. The old selector module and its standalone relation-affinity helper
  were not absorbed because they are not wired into training and duplicate or
  lag behind current implementations.
- Next verification: run the full test suite; for a new algorithmic claim,
  compare unknown-only versus mixed-pool training on the same teacher, split,
  seeds, and budget, then report auto-K separately from oracle-K. The
  unknown-only result is an upper-bound/control setting, not the deployment
  protocol.

## 2026-10-05: sharpened uncertainty gate pilot

### Hypothesis and controlled comparison

The uncertainty-margin gate had nearly uniform weights (ESS fraction about
`0.96–0.97` in the prior three-seed audit). This pilot tested whether raising
the detached uncertainty to the fourth power focuses the margin loss on more
novel-looking samples without changing candidate order. The only intended
algorithmic change was `u -> u^4` (`power=1` remains the default and exactly
preserves the previous formula). CIFAR-100 random 60/40, seed 42, full data,
same ResNet-34 teacher, ResNet-18 student, five epochs, mixed pool,
`nnPU=0.1`, feature-margin coefficient `0.05`, margin `0.2`, optimizer and
augmentation protocol were held fixed. Detection was rerun with the same
normalized-entropy + min-class kNN (`k=10`), MC=8, full test set, and
known-validation 95% coverage policy. Clustering was skipped. The test set
was not used to select or tune the exponent.

| Seed 42 | AUROC | AUPR | FPR95 | OSCR | known acc (all known) | known acceptance | unknown rejection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Existing linear gate (`power=1`) | 0.7108 | 0.5799 | 0.7348 | 0.4132 | 0.4848 | 95.30% | 13.90% |
| Sharpened gate (`power=4`) | 0.6891 | 0.5622 | 0.7770 | 0.3983 | 0.4767 | 94.30% | 15.10% |
| Change | -0.0217 | -0.0177 | +0.0422 | -0.0149 | -0.0082 | -1.00pp | +1.20pp |

Decision: reject `power=4` as an improvement. The higher unknown rejection
came with lower known acceptance, worse AUROC/FPR95/OSCR, and lower known
accuracy; it is not evidence that the feature distributions separated
better. Keep the option for reproducible ablations, but do not use it by
default and do not sweep more exponents based on this test set. Artifacts are
in `runs/uncertainty_margin_power4_s42/` and
`runs/uncertainty_margin_power4_s42_detect/`.

### Next distinct hypothesis

Rather than make the weight sharper, test whether augmentation instability is
causing false high-uncertainty weights: use the smaller uncertainty from the
two views as a conservative cross-view gate, so a sample receives a strong
margin penalty only when both views signal uncertainty. This is motivated by
consistency-based semi-supervised learning, but is a project-specific
ablation, not a direct reproduction of a paper. Keep all other settings and
the seed-42 protocol fixed; if AUROC/OSCR or known utility degrades again,
stop adding uncertainty-gated margins and return to the stable nnPU +
min-class kNN baseline rather than tuning the test operating point.

### Cross-view gate result

The paired full-data seed-42 run completed with only the gate source changed
from single-view uncertainty to the minimum uncertainty across the two
training augmentations (`power=1`). Detection was rerun with the same full
known training bank, test set, score, MC=8, and validation-only 95% known
coverage calibration:

| Seed 42 | AUROC | AUPR | FPR95 | OSCR | known acc (all known) | known acceptance | unknown rejection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single-view uncertainty gate | 0.7108 | 0.5799 | 0.7348 | 0.4132 | 0.4848 | 95.30% | 13.90% |
| Cross-view minimum gate | 0.6894 | 0.5621 | 0.7552 | 0.4012 | 0.4768 | 95.37% | 13.03% |
| Change | -0.0214 | -0.0177 | +0.0203 | -0.0120 | -0.0080 | +0.07pp | -0.87pp |

This second gate hypothesis is also not supported: it did not reduce false
uncertainty enough to help, and worsened ranking and the unknown-rejection
operating point. Stop this family of uncertainty-gated feature-margin
variants; retain the default single-view option only as a documented
ablation, not as a promoted solution. The power-4 run likewise remains an
explicit negative ablation. Both are single-seed comparisons against a
three-seed prior candidate, so neither justifies replacing the current
full-data mixed-pool nnPU + min-class kNN baseline. Do not spend more compute
sweeping gate exponents or combining these two failed variants. Next work
should return to the best-supported representation candidate (`nnPU` plus the
original single-view uncertainty feature-margin) and assess it on an
independent class split or additional seeds with checkpoint/config hashes.
Also keep the known/unknown feature-overlap diagnostics fixed and compare them
to the operating metrics. Do not add another local-kNN score: radius and
neighborhood-vote variants have already failed replication in earlier
records, and score-only changes are not the current bottleneck.

Artifacts are in `runs/uncertainty_margin_crossview_s42/` and
`runs/uncertainty_margin_crossview_s42_detect/`.
Full protocol and both pilot tables are also recorded in
`analysis/uncertainty_margin_gate_pilots_20261005.md`.

### Independent training-seed replication (seed 2026)

After the two negative gate variants above, we returned to the only candidate
with a positive three-seed signal: the original single-view uncertainty
feature-margin (`alpha=0.05`, cosine margin `0.2`). This was a paired
replication on the *same fixed CIFAR-100 random 60/40 class split*, adding a
new training seed (2026); it is not an independent class-split test.

Both arms used the same seed-2026 ResNet-34 teacher, ResNet-18 student,
pretrained initialization, full data, five epochs, mixed unlabeled discovery
pool (known prior `0.212598`), and immediate nnPU (`alpha=0.1`). The treatment
added only the original uncertainty-weighted feature-margin loss
(`alpha=0.05`, margin `0.2`, source `uncertainty`, power `1`). Both detection
runs used the complete open test set, normalized entropy + min-class kNN
(`k=10`), MC=8, and a threshold calibrated on known validation examples only
for 95% target known coverage; clustering was skipped.

| Seed 2026 | AUROC | AUPR | FPR95 | OSCR | Known accuracy (all known) | Known acceptance | Unknown rejection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| nnPU baseline | 0.7001 | 0.5739 | 0.7405 | 0.4377 | 0.5217 | 95.55% | 12.70% |
| + uncertainty feature-margin | 0.7033 | 0.5822 | 0.7312 | 0.4297 | 0.5103 | 95.75% | 13.88% |
| Change | +0.0032 | +0.0083 | -0.0093 | -0.0080 | -0.0113 | +0.20pp | +1.18pp |

Interpretation: the added seed weakly supports better ranking (AUROC/AUPR and
FPR95 move favorably) and yields about 1.18pp more unknown rejection without
lowering measured known acceptance. However, OSCR and known classification
accuracy regress, and the AUROC gain is only `0.0032`. This is mixed, small
evidence—not a resolution of the known/unknown overlap and not sufficient to
claim a robust improvement. Across the four paired seeds now documented,
mean AUROC gain is approximately `+0.0123`, mean FPR95 reduction `0.0209`,
mean OSCR gain `+0.0068`, and mean unknown-rejection gain `+0.78pp`; the
direction is not uniformly favorable across utility metrics. For seed 2026,
all-known classification accuracy fell by `1.13pp`. Full-data geometry also
gives a mixed result: classifier-prototype AUROC/overlap changed
`0.6807/0.7211 → 0.6723/0.7402`, centroid `0.6731/0.7464 →
0.6740/0.7544`, and nearest-sample `0.6974/0.6974 → 0.7071/0.6979`.
There is no consistent overlap reduction, so this seed does not support a
general representation-separation effect.

The teacher command was initially launched with the parser's default
ResNet-18 and failed strict checkpoint loading before student training. That
invalid attempt is excluded; a matched ResNet-34 teacher was trained and used
for both valid arms. Artifacts: `runs/uncertainty_margin_replication_s2026_*`.
Full protocol, geometry details, and execution caveat are documented in
`analysis/uncertainty_margin_replication_s2026_20261006.md`. Pause gate and
exponent tuning; the next useful validation is a separately generated class
split. Do not tune detector thresholds on test labels.

### 2026-10-06: combining mixed-pool NT-Xent with feature-margin

We tested whether two apparently complementary ideas could be combined:
two-view NT-Xent consistency on the mixed unlabeled pool, inspired by the
earlier unknown-only discovery experiment, plus the original uncertainty
feature-margin. The earlier branch result was not directly reusable because it
used a different split, teacher, epoch budget and small test subset, so the
combination was rerun under the current full-data protocol. A matched
NT-Xent-only arm was also run to identify whether any effect came from NT-Xent
itself or from an interaction.

All new arms used the fixed CIFAR-100 random 60/40 split, seed 42 or 2026,
full data, the same ResNet-34 teacher/ResNet-18 student setup, five epochs,
mixed pool, nnPU `0.1`, normalized entropy + min-class kNN (`k=10`), MC=8,
and a validation-only 95% known-coverage threshold. Only the discovery loss
was changed. Test labels were not used for training, threshold fitting or
model selection.

| Seed / arm | AUROC | FPR95 | OSCR | Known accuracy | Known acceptance | Unknown rejection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42: original uncertainty margin | 0.7108 | 0.7348 | 0.4132 | 48.48% | 95.30% | 13.90% |
| 42: NT-Xent only | 0.6988 | 0.7513 | 0.4139 | 49.03% | 94.98% | 14.60% |
| 42: NT-Xent + margin | 0.7025 | 0.7500 | 0.4117 | 49.13% | 96.03% | 12.83% |
| 2026: original uncertainty margin | 0.7033 | 0.7312 | 0.4297 | 51.03% | 95.75% | 13.88% |
| 2026: NT-Xent + margin | 0.7075 | 0.7442 | 0.4308 | 51.38% | 95.82% | 14.75% |

The seed-2026 combination looked locally better than its treatment, but seed
42 did not reproduce it: AUROC, FPR95, OSCR and unknown rejection all moved
unfavorably relative to the original margin. NT-Xent-only also reduced AUROC
and worsened FPR95 on seed 42 despite increasing operating-point rejection.
Therefore direct loss addition is not a stable solution to feature overlap.
The mixed pool contains known samples, so uniform NT-Xent consistency does not
provide a reliable direction away from the known manifold. Keep both variants
as ablations, stop coefficient stacking, and prefer a separate class-split
validation or a decoupled representation/rejector objective next. Full
protocol and artifacts are recorded in
`analysis/mixed_ntxent_margin_combination_recheck_20261006.md`.

### 2026-10-06: direction audit with a pure-unknown pool

The preceding matched 10-epoch mixed-pool test showed that uncertainty-weighted
feature-margin did not improve over the nnPU baseline. We tested whether the
same soft-weighted loss has a signal when the discovery pool is oracle-filtered
to novel classes, and also included the distinct unweighted feature-margin as
a separate arm. All arms used CIFAR-100 random 60/40, seed 2026, the same
ResNet-34 teacher / ResNet-18 student, full data, 10 epochs, and the same
detector and known-validation 95%-coverage threshold. The pure pool is selected
using training labels and is an upper-bound diagnostic, not the deployment
protocol.

| Pure-unknown arm | AUROC | FPR95 | OSCR | Known acc | Known acceptance | Unknown rejection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.6891 | 0.7638 | 0.4182 | 50.48% | 95.65% | 11.18% |
| Fixed feature-margin, `0.05/0.2` | 0.6984 | 0.7565 | 0.4425 | 52.83% | 94.87% | 14.40% |
| Uncertainty-weighted margin, `0.05/0.2` | 0.7043 | 0.7332 | 0.4593 | 54.80% | 95.62% | 12.75% |

On this one seed, the uncertainty-weighted arm also improved all three
post-hoc feature-distance AUROCs and reduced histogram overlap for classifier
prototypes, empirical centroids, and nearest known training examples. This is
a meaningful signal that the loss can affect representation geometry under a
clean pool; it is not a resolution of the core problem, since unknown rejection
is still only 12.75% and the overlap remains high. Keep the loss disabled by
default pending multi-seed replication.

Important audit caveat: pure vs. mixed is not yet an isolated test of
contamination. The mixed runs use nnPU uncertainty training and reserve some
known training examples into the unlabeled pool, while the pure-pool run
correctly disables nnPU and retains a different supervised-data count. The
within-pure comparison is paired; cross-protocol differences must not be
attributed solely to pool contamination. The next experiment should match the
known supervised subset and pool sizes, compare pure vs. controlled-mixed pools
with nnPU disabled in both, and only then add nnPU as a separate factor.
Detailed protocol, results, caveats and artifacts are in
`analysis/direction_audit_pure_unknown_margin_20261006.md`.

The central issue remains overlapping known/unknown representations and score
distributions, not simply threshold selection. Continue judging any change by
ranking metrics, fixed-known-coverage utility, and independent feature-overlap
diagnostics together; a higher unknown rejection rate by itself may only mean
more known samples were rejected.

### 2026-10-06: matched 2×2 pool-composition × margin diagnostic

To resolve the protocol confound noted above, we ran a matched 2×2 diagnostic:
pure-unknown vs. 20%-known mixed discovery pools, each with a baseline and an
uncertainty-weighted feature-margin arm. All four arms used seed 2026, the same
random CIFAR-100 60/40 split and ResNet-34 teacher, pretrained ResNet-18
student, full data, 10 epochs, 25,650 known supervised examples, and a 5,400
sample discovery pool. nnPU was disabled in all arms. Treatment changed only
the feature-margin coefficient (`0.05`, cosine margin `0.2`). The pure pool is
an oracle-filtered diagnostic, not a deployable setup. Detection was identical
across arms: normalized entropy + min-class feature kNN (`k=10`), MC=8,
validation-only 95% known-coverage threshold; clustering was skipped.

| Pool | Arm | AUROC | FPR95 | OSCR | Known accuracy | Known acceptance | Unknown rejection |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure | Baseline | 0.6779 | 0.7693 | 0.3865 | 46.32% | 95.55% | 10.98% |
| Pure | + uncertainty margin | 0.7063 | 0.7373 | 0.4580 | 54.67% | 94.95% | 13.88% |
| Mixed | Baseline | 0.6718 | 0.7783 | 0.3725 | 45.47% | 95.00% | 13.88% |
| Mixed | + uncertainty margin | 0.7095 | 0.7182 | 0.4658 | 54.97% | 95.25% | 12.88% |

The margin arm improved AUROC, FPR95, OSCR, and known classification in both
pool conditions. Full-data post-hoc feature geometry also improved in all six
distance-reference comparisons (prototype, empirical centroid, nearest known
training sample; AUROC increased and histogram overlap decreased). This is a
promising single-seed representation signal, but it does not solve the core
problem: treatment overlap remains about `0.68–0.74`. Crucially, unknown
rejection increased by `2.90pp` in the pure pool but decreased by `1.00pp` in
the mixed pool, despite better ranking. Thus better AUROC/geometry does not
guarantee a better chosen operating point; do not infer success from rejection
rate alone or blame pool contamination from this one seed.

Decision: keep uncertainty feature-margin optional and default-off. Before
another loss or threshold change, replicate this 2×2 comparison on at least
two more training seeds, with paired shared initialization and controlled
data-order/augmentation RNG streams, and report the pool×loss interaction.
If geometry/ranking gains replicate but the fixed-coverage rejection effect
does not, investigate score calibration on a separate validation protocol;
otherwise deprioritize the margin and evaluate stronger GCD representation or
a separate rejector. Full protocol, metrics, geometry and caveats are in
`analysis/matched_pool_factorial_margin_s2026_20261006.md`.

### 2026-10-06: mixed-pool nnPU plus uncertainty-margin combination

The preceding matched 2x2 study disabled nnPU in every arm. This follow-up
kept the mixed discovery pool fixed and compared nnPU uncertainty learning and
uncertainty-weighted feature-margin as two factors. All four arms used the
same CIFAR-100 random 60/40 split, seed 2026, pretrained ResNet-34 teacher,
pretrained ResNet-18 student, full data, 10 epochs, a 5400-image mixed pool
with known prior 0.2, and the same normalized-entropy plus feature-kNN
detector. The threshold was fitted only on known validation data for 95%
known coverage; clustering was skipped.

| PU | Margin | AUROC | FPR95 | OSCR | Known accuracy | Known acceptance | Unknown rejection |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| off | off | 0.6718 | 0.7783 | 0.3725 | 45.47% | 95.00% | 13.88% |
| off | on | 0.7095 | 0.7182 | 0.4658 | 54.97% | 95.25% | 12.88% |
| on | off | 0.7103 | 0.7293 | 0.4647 | 55.28% | 95.25% | 13.13% |
| on | on | 0.7205 | 0.7170 | 0.4764 | 56.25% | 95.70% | 13.15% |

Within the PU-on pair, the margin improves AUROC by 1.02 percentage points,
FPR95 by 1.23 points, OSCR by 1.18 points, and known accuracy by 0.97
points. Feature diagnostics also improve: classifier-prototype distance
AUROC/overlap changes from `0.6860/0.7107` to `0.7047/0.6898`, empirical
centroid from `0.6912/0.7232` to `0.7014/0.7004`, and nearest known sample
from `0.7138/0.6743` to `0.7277/0.6534`. This is a positive representation
signal, but unknown rejection is essentially unchanged, so the core problem
is not solved. The result is single-seed evidence only; the combined method
must be replicated before being promoted.

The training log now records
`discovery_uncertainty_feature_margin_weight_mean`, which verifies the actual
average soft novelty weight used by the margin term. The full protocol,
artifacts, caveats, and next decision criteria are in
`analysis/matched_nnpu_margin_factorial_s2026_20261006.md`.

### 2026-10-06: nnPU + uncertainty-margin replication on seed 42

To test whether the promising seed-2026 combination was reproducible, the
same matched full-data protocol was repeated with seed 42. The second seed
also included a PU-only arm, allowing the incremental contribution of the
uncertainty-weighted feature-margin to be separated from nnPU itself. All
detector settings, pool size, known prior, teacher/student architecture,
training budget and validation-only threshold policy were fixed.

| Seed | PU | Margin | AUROC | FPR95 | OSCR | Known accuracy | Known acceptance | Unknown rejection |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2026 | off | off | 0.6718 | 0.7783 | 0.3725 | 45.47% | 95.00% | 13.88% |
| 2026 | on | off | 0.7103 | 0.7293 | 0.4647 | 55.28% | 95.25% | 13.13% |
| 2026 | on | on | 0.7205 | 0.7170 | 0.4764 | 56.25% | 95.70% | 13.15% |
| 42 | off | off | 0.6872 | 0.7478 | 0.4319 | 51.85% | 93.73% | 13.10% |
| 42 | on | off | 0.7152 | 0.7575 | 0.4637 | 55.40% | 95.20% | 15.75% |
| 42 | on | on | 0.7250 | 0.7233 | 0.4802 | 56.82% | 95.03% | 16.33% |

Within the PU-on condition, adding the margin improved both seeds. The mean
increment was AUROC `+0.0100`, FPR95 `-0.0233`, OSCR `+0.0141`, known
accuracy `+1.19pp`, and unknown rejection `+0.30pp`. The seed-42 treatment
also improved unknown rejection by `0.58pp` over PU-only while slightly
reducing known acceptance by `0.17pp`, so the gain is not explained by simply
rejecting many more known examples.

Post-hoc feature diagnostics on seed 42 also improved for every reference:
classifier-prototype distance AUROC/overlap changed from `0.6946/0.7016` to
`0.7002/0.6938`, empirical class centroid from `0.6918/0.7169` to
`0.7090/0.6930`, and nearest known sample from `0.7161/0.6820` to
`0.7270/0.6626`. This supports a representation effect, but large overlap
remains and the method does not yet solve the core problem. The combination
is now the leading candidate, with the third-seed replication completed. An
independent class split is still required before becoming the default. Full details are in
`analysis/nnpu_uncertainty_margin_replication_s42_s2026_20261006.md`.

### 2026-10-06: frozen-feature rejector recheck

在当前最有希望的 `mixed-pool nnPU + uncertainty-weighted feature-margin`
学生 checkpoint 上，进一步比较了两个独立 rejector。学生模型、mixed pool、
known open-validation、数据划分、阈值策略和测试集完全固定；rejector 只使用冻结
特征训练，不参与学生反向传播。详细记录见
`analysis/nnpu_margin_rejector_recheck_s42_20261006.md`。

| 检测器 | AUROC | FPR95 | OSCR | known acc | known accept | unknown reject |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原学生检测器 | 0.7250 | 0.7233 | 0.4802 | 56.82% | 95.03% | 16.33% |
| support-only nnPU rejector | 0.7529 | 0.6853 | 0.4796 | 56.00% | 94.85% | 19.73% |
| support + MC uncertainty rejector | 0.7470 | 0.6943 | 0.4739 | 55.98% | 94.93% | 20.75% |

support-only rejector 的 AUROC、FPR95 和未知拒绝率有明显改善，但 OSCR 和已知
准确率略降，因此保留为可选检测器，不替换主检测器。加入 MC uncertainty 后未知
拒绝率更高，但整体排序和 OSCR 变差，暂不吸收。后续实验继续以学生表征为主，
第三个 seed 的 PU-only / PU+margin 配对复现已完成；独立类别划分仍待验证。

### 2026-10-06: 第三个 seed、完整 overlap 复核与 rejector 复现

第三个 seed `3407` 已按与 `42/2026` 相同的 full-data、10 epoch 协议完成
PU-only / PU+margin 配对。详细记录见
`analysis/nnpu_margin_third_seed_and_rejector_20261006.md`。

| Seed | Arm | AUROC | FPR95 | OSCR | known acc | known accept | unknown reject |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2026 | nnPU | 0.7103 | 0.7293 | 0.4647 | 55.28% | 95.25% | 13.13% |
| 2026 | nnPU + margin | 0.7205 | 0.7170 | 0.4764 | 56.25% | 95.70% | 13.15% |
| 42 | nnPU | 0.7152 | 0.7575 | 0.4637 | 55.40% | 95.20% | 15.75% |
| 42 | nnPU + margin | 0.7250 | 0.7233 | 0.4802 | 56.82% | 95.03% | 16.33% |
| 3407 | nnPU | 0.7122 | 0.7357 | 0.4331 | 50.48% | 95.35% | 14.45% |
| 3407 | nnPU + margin | 0.7105 | 0.7295 | 0.4593 | 54.42% | 95.57% | 12.68% |

margin 在三个 seed 上都改善 FPR95、OSCR 和 known accuracy，AUROC 在两个
seed 上改善，三 seed 平均 AUROC 变化约 `+0.0061`；但 seed 3407 的未知拒绝
下降，三 seed 平均 unknown rejection 反而下降约 `0.39pp`。因此它是有希望的
表征/效用候选，但还不能宣称解决未知拒绝问题，也不应只根据单一指标启用为
默认方法。

完整 feature-overlap 诊断必须显式使用 `--limit-train 0 --limit-val 0
--limit-test 0`。一次初始运行使用了脚本默认的有限样本协议，输出只有 589/411
测试样本，已丢弃；纠正后的 full-data 结果显示 margin 在 3407 上只改善
classifier-prototype 距离，empirical centroid 与 nearest known support 略变差：

| 距离参考 | nnPU AUROC / overlap | nnPU + margin AUROC / overlap |
| --- | ---: | ---: |
| classifier prototype | 0.6782 / 0.7224 | 0.6857 / 0.7072 |
| empirical centroid | 0.7051 / 0.6965 | 0.7024 / 0.7056 |
| nearest known sample | 0.7212 / 0.6712 | 0.7190 / 0.6734 |

这进一步说明表征改善不是所有参考距离上的一致分离，核心重叠仍然存在。

在相同的 3407 margin checkpoint 上复现 support-only nnPU rejector 后，结果如下：

| Seed | Detector | AUROC | FPR95 | OSCR | known acc | known accept | unknown reject |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 原学生检测器 | 0.7250 | 0.7233 | 0.4802 | 56.82% | 95.03% | 16.33% |
| 42 | support-only nnPU rejector | 0.7529 | 0.6853 | 0.4796 | 56.00% | 94.85% | 19.73% |
| 3407 | 原学生检测器 | 0.7105 | 0.7295 | 0.4593 | 54.42% | 95.57% | 12.68% |
| 3407 | support-only nnPU rejector | 0.7467 | 0.6683 | 0.4607 | 53.78% | 94.75% | 19.18% |

support-only rejector 在两个 seed 上都改善 AUROC/FPR95，并将未知拒绝提升
`3.40pp/6.50pp`；代价是不到 1 个百分点的 known accuracy 和 known acceptance。
因此保留为首选的可选检测器，但必须与 student training contribution 分开报告。
support + MC uncertainty 在 seed 42 上不如 support-only，暂不继续堆叠。

The overlap diagnostic script now defaults all limit parameters to `0` for
full-data evaluation. Positive limits must be supplied explicitly for smoke
tests, so limited-sample diagnostics are not mistaken for final evidence.

另一次 rejector 命令因漏写 `--discovery-pool-mode mixed` 被程序保护性拒绝，未产生
指标，不能当作负结果；补齐参数后才得到上表结果。后续所有 full-data 实验都要从
保存的 `config.json` 回读，并显式写出数据规模参数。

## 2026-10-06: semantic-hard independent split audit

To test whether the recent detector gains depend on the random class split, an
existing semantic-hard checkpoint was evaluated with the same detector family
and fixed settings. The baseline, support-only rejector, and fixed 0.75 fusion
were evaluated on the same checkpoint; no test labels were used for fitting or
selection. The checkpoint is an older 5-epoch, limited-test artifact, so this
is an audit rather than a final paper comparison.

| Detector | AUROC | FPR95 | Known acceptance | Unknown rejection |
| --- | ---: | ---: | ---: | ---: |
| Student baseline | 0.5877 | 0.8618 | 93.33% | 8.31% |
| Support-only rejector | 0.6510 | 0.8179 | 92.52% | 14.29% |
| Fusion 0.75 | 0.6536 | 0.8065 | 93.01% | 11.69% |

The random-split fusion gains do not transfer as a uniformly better operating
point: fusion has the best ranking but support-only has higher unknown
rejection. The semantic-hard baseline is also much weaker than the recent
random-split baseline, confirming that class split and protocol materially
affect the result. The next fair comparison is a current full-data semantic-
hard student trained with the same nnPU + uncertainty-margin protocol and a
disjoint calibration subset. Full details are in
`analysis/semantic_hard_detector_audit_s43_20261006.md`.

## 2026-10-06: detector operating-point audit and metric correction

This round changed the audit protocol and reporting correctness, not the
student model. The new `scripts/audit_detector_operating_points.py` compares
the saved Student detector, support-only nnPU rejector, and 0.75-weight fusion
at common 90%, 95%, and 97% known-coverage operating points. Test labels are
used only for post-hoc diagnostics; they are not used for fitting or method
selection. Full details are in
`analysis/detector_operating_points_audit_20261006.md`.

The audit confirms that fusion improves AUROC, FPR95, and score-distribution
overlap on all three seeds, but its fixed-coverage unknown rejection is not
uniformly better than support-only nnPU: seed 3407 is slightly worse. The
remaining histogram overlap is about `0.61` for fusion. Therefore the fusion
is a promising optional ranking detector, not a solution to the known/unknown
representation-overlap problem. Further fusion-weight tuning on the final
test set is stopped.

The audit also found and fixed a metric-definition bug. Older reports stored
accepted-and-correct known samples divided by all known samples under the name
`known_class_accuracy_all_known`. New reports distinguish:

- `known_class_accuracy_all_known`: classifier accuracy over every known sample;
- `known_class_accuracy_after_accept`: classifier accuracy among accepted known samples;
- `accepted_correct_fraction_of_all_known`: accepted-and-correct known samples divided by all known samples.

New reports also expose `overall_accept_rate`; the historical `known_ratio`
field is retained only for compatibility and means the same overall accepted-
sample fraction, not known coverage.

Existing historical JSON files were not rewritten. New experiments must be
rerun after the fix before their corrected classification metrics are used in
a final table. The next high-value experiment is an independent semantic-hard
or semantic-isolated class split with a disjoint calibration subset. If the
ranking and overlap improvements replicate, restore clustering and evaluate
candidate purity, NMI, and ARI; otherwise return to the representation/data
protocol instead of adding more detector losses.

### 2026-10-06: rejector score fusion recheck

为检验 support-only rejector 与 student detector 是否提供互补信息，新增了可选的
`feature_rejector_fusion` 检测模式。它默认把当前
`normalized_entropy_min_class_knn` student 分数与 support-augmented nnPU rejector
分数分别在 known validation 上标准化，再按权重融合。测试集标签不参与拟合、标准化或
阈值选择；默认权重为 `0.5`，历史 score mode 不变。

在相同的 CIFAR-100 60/40、matched mixed pool、10 epoch、三 seed 和 95% known-coverage
协议下，进一步测试 rejector 权重 `0.75`：

| Detector | AUROC | FPR95 | OSCR | Known accuracy | Known acceptance | Unknown rejection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Student base | 0.7187 | 0.7233 | 0.4720 | 55.83% | 95.43% | 14.05% |
| Support-only nnPU | 0.7531 | 0.6797 | 0.4726 | 55.08% | 94.74% | 20.52% |
| Fusion, rejector weight 0.75 | 0.7595 | 0.6568 | 0.4863 | 55.65% | 95.22% | 20.38% |

融合在三 seed 平均 AUROC、FPR95、OSCR、known accuracy 和 known acceptance 上优于
support-only rejector，说明两路分数存在互补性；但未知拒绝率略低 `0.14pp`，且 seed 3407
上低于 support-only。因此它是当前最有希望的可选检测器，不是已经解决未知检测的证据，
也暂不改为默认方法。等权融合在 seed 3407 上较弱，说明支持边界信号不能被平均权重过度
稀释。

详细命令、逐 seed 结果、限制和后续验证要求见
`analysis/rejector_score_fusion_recheck_20261006.md`。下一步应固定 `0.75` 权重，在
独立类别划分和独立校准集上复核；通过后再恢复新类聚类，报告 candidate purity、NMI 和
ARI。核心问题仍是已知/未知表征重叠，融合主要改善排序层，不能替代训练阶段的表征分离。
### 2026-10-06: semantic-hard nnPU + uncertainty-margin paired replication

A strict seed-42 paired test compared the mixed-pool nnPU uncertainty loss plus
uncertainty-weighted feature margin against the same student with both terms
disabled. The split, teacher, pretrained backbones, full data, 10 epochs, 5,400
image mixed pool, known prior, detector, MC samples, and 95% known-coverage
calibration were fixed. Test labels were used only for final reporting.

| Arm | AUROC | FPR95 | OSCR | Known accuracy | Known acceptance | Unknown rejection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.5735 | 0.8627 | 0.3170 | 42.23% | 95.35% | 6.43% |
| nnPU + uncertainty margin | **0.6319** | **0.8430** | **0.3955** | **51.48%** | 95.62% | **9.03%** |

The post-hoc feature audit also found lower known/unknown histogram overlap for
classifier-prototype distance (`0.8805 -> 0.7079`), empirical centroid distance
(`0.9293 -> 0.8395`), and nearest-known-sample distance (`0.8765 -> 0.8208`).
This supports a real representation change rather than a threshold-only gain,
but the remaining overlap and low unknown rejection show that the core problem
is not solved. The result is currently a promising single-seed candidate, not a
final method claim. Full details are in
`analysis/semantic_hard_nnpu_margin_paired_s42_20261006.md`; seed-43 replication
is running under the same protocol before this is made a default.
### 2026-10-07: nnPU + uncertainty-margin two-seed replication

The seed-43 paired experiment reproduced the direction of the seed-42 result.
Both seeds used the same semantic-hard 60/40 protocol, full data, 10 epochs,
matched 5,400-image mixed pool, detector, and 95% known-coverage calibration.
Only the nnPU uncertainty loss and uncertainty-weighted feature margin were
enabled in the treatment.

| Seed | Arm | AUROC | FPR95 | OSCR | Known accuracy | Known acceptance | Unknown rejection |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | Baseline | 0.5735 | 0.8627 | 0.3170 | 42.23% | 95.35% | 6.43% |
| 42 | Treatment | **0.6319** | **0.8430** | **0.3955** | **51.48%** | 95.62% | **9.03%** |
| 43 | Baseline | 0.5837 | 0.8602 | 0.2955 | 39.20% | 94.93% | 6.40% |
| 43 | Treatment | **0.6260** | **0.8113** | **0.3999** | **51.88%** | 95.13% | **8.60%** |
| Mean | Baseline | 0.5786 | 0.8614 | 0.3062 | 40.72% | 95.14% | 6.41% |
| Mean | Treatment | **0.6290** | **0.8272** | **0.3977** | **51.68%** | 95.38% | **8.81%** |

The mean treatment improvement is +0.0503 AUROC, -0.0343 FPR95, +0.0915 OSCR,
and +2.40 percentage points unknown rejection, while known acceptance changes
only +0.23 points. Feature-overlap audits also improve in all six paired
comparisons across classifier-prototype, centroid, and nearest-known distances.
This is the first direction in the current project with repeated evidence of a
real representation change, not merely threshold movement. The absolute
unknown rejection remains low, so this is a partial improvement rather than a
solution to the core problem.

Decision: retain this combination as the leading optional training candidate;
do not add more detector losses or threshold variants yet. The next check is
clustering with fixed oracle K on the same two seeds, followed by candidate
purity/NMI/ARI analysis. Full details are in
`analysis/semantic_hard_nnpu_margin_two_seed_20261007.md`.

## 2026-10-07: 当前最有希望的方向——独立 feature rejector

本轮重新审查了核心问题：当前熵加 min-class kNN 主分数没有充分利用冻结
backbone 特征中的已知/未知信息。于是增加了一个不改 student checkpoint 的
后处理 rejector：已知训练特征作为可靠已知样本，mixed discovery pool 作为
无标签混合池，使用 `nnPU` 风险训练一个冻结特征上的线性 rejector。测试集
标签只用于最后统计，阈值仍只在 known validation 上按 95% known coverage
校准。

初步结果显示，这比继续调阈值或继续堆共享 backbone 损失更有价值：

| Seed | 方法 | AUROC | FPR95 | Unknown rejection |
| ---: | --- | ---: | ---: | ---: |
| 42 | 原有 entropy + min-class kNN | 0.5735 | 0.8627 | 6.43% |
| 42 | embedding feature rejector | 0.6847 | 0.7860 | 13.60% |
| 42 | uncertainty-augmented rejector | **0.6910** | **0.7743** | **15.60%** |
| 43 | 原有 entropy + min-class kNN | 0.6260 | 0.8113 | 8.60% |
| 43 | embedding feature rejector | 0.6799 | 0.7825 | 13.05% |
| 43 | uncertainty-augmented rejector | **0.6937** | **0.7670** | **13.63%** |

固定 oracle `K=40` 聚类时，uncertainty-augmented rejector 的候选池纯度为
seed=42 的 `66.88%`、seed=43 的 `65.43%`；未知-only ARI 分别为 `0.1216`
和 `0.1745`。这说明候选门控和检测排序都有稳定改善，但未知拒绝率仍然
不高，且 oracle K 不能作为无标签部署结果。完整记录见
`analysis/feature_rejector_uncertainty_augmented_two_seed_20261007.md`。

当前应区分三件事：

1. `nnPU + uncertainty margin` 仍是训练 backbone 的候选方案，但修正后的
   `nu_corrected` 风险在 seed=43 上没有优于旧 `legacy` 实现，因此暂不替换
   默认训练流程，只保留 `--discovery-uncertainty-pu-risk nu_corrected` 作对照。
2. backbone/projection consistency 只部分修复聚类，且会轻微损伤检测，保留
   为消融，不作为主方法。
3. 当前最有希望的是冻结特征上的
   `feature_rejector + uncertainty_augmented + nu_corrected`。它是解耦的
   后处理模块，还不能表述为已经完成端到端联合训练。

该方向仍需补充第三个 seed、非 oracle K、先验变化实验和独立校准协议；在
这些检查完成前，不应把测试集指标用于选阈值、选方法或调参。

### 2026-10-07: backbone feature consistency follow-up

The nnPU plus uncertainty-margin treatment improved unknown-candidate purity
but reduced novel-class NMI/ARI on seed 43. To test whether this was caused by
augmentation instability, the code now provides the opt-in
`--alpha-discovery-feature-consistency` loss. It aligns the two discovery views
in backbone feature space and does not assign pseudo labels. The default is
`0`, so existing experiments are unchanged.

Under the same seed-43 semantic-hard protocol, the new term with weight `0.1`
gave the following paired result:

| Arm | AUROC | FPR95 | OSCR | Unknown rejection | Candidate purity | Unknown-only NMI | Unknown-only ARI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| nnPU + uncertainty margin | 0.6260 | 0.8113 | 0.3999 | 8.60% | 52.86% | 0.4403 | 0.0346 |
| + backbone consistency | 0.6241 | 0.8183 | 0.3928 | 8.13% | **54.17%** | **0.4854** | **0.0565** |

The result is mixed: consistency partially restores clustering structure and
raises candidate purity, but slightly worsens detection and remains below the
baseline on NMI/ARI. It is therefore retained as an ablation option, not as a
default improvement. The broader conclusion is that the project has a real
trade-off between rejection geometry and novel-class geometry. The next major
direction should decouple the rejection representation from the generalized
category-discovery representation instead of stacking another global loss.
See `analysis/semantic_hard_feature_consistency_recheck_s43_20261007.md` for
the full protocol and artifacts.

### 2026-10-07: strict seed audit, automatic K, and nonlinear nnPU rejection

The uncertainty-augmented feature rejector was rechecked on a third seed under
the same semantic-hard CIFAR-100 protocol. An initial seed-44 command omitted
`--pretrained` and did not explicitly match the teacher backbone; that run is
marked invalid and is not used as an algorithm result. The corrected rerun used
pretrained ResNet-34/ResNet-18, full data, 10 epochs, a matched 5,400-image
mixed pool, known prior 0.2, MC=8, and 95% known-validation coverage.

| Seed | AUROC | FPR95 | Known acceptance | Unknown rejection |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 0.6910 | 0.7743 | 94.85% | 15.60% |
| 43 | 0.6937 | 0.7670 | 95.20% | 13.63% |
| 44, corrected | 0.6593 | 0.7937 | 94.97% | 10.18% |

The third valid seed remains directionally better than the historical baseline,
but is weaker than seeds 42/43 and has lower validation accuracy. The current
method is therefore promising but seed-sensitive; it is not yet a stable final
claim. Full details are in
`analysis/strict_seed44_and_nnpu_mlp_audit_20261007.md`.

The same seed-44 candidate pool was also evaluated with oracle K=40 and
label-free automatic K. Automatic silhouette selection chose K=36. Candidate
purity was 57.40% for both settings, with unknown-only NMI 0.5074 (oracle) and
0.5034 (automatic). This indicates that K selection is not the main bottleneck;
candidate contamination and student representation quality are more important.

Finally, a small MLP nnPU rejector was tested while keeping the checkpoint,
pool, prior, feature mode, calibration, and test protocol fixed. It collapsed
to an almost non-rejecting score range: AUROC 0.5268, FPR95 0.9010, and 0%
unknown rejection, compared with the same seed-42 linear nnPU result (0.6910,
0.7743, and 15.60%). The MLP variant is therefore disabled as a candidate
improvement. We will not tune its threshold on test labels. A future nonlinear
rejector would require a separately validated objective and collapse checks.

Current decision: retain linear uncertainty-augmented nnPU as an optional
detector, but prioritize stabilizing the student representation and measuring
seed variance before adding more detector losses. Oracle K remains an upper
bound; automatic K is the deployment-style result.

## 2026-10-07 protocol audit correction

The recent seed comparison contained a protocol mismatch that is now recorded
explicitly in `analysis/protocol_audit_matched_pool_20261007.md`. The saved
seed-42 and seed-43 detection runs used `matched_discovery_pool=false` and an
approximately 25,400-sample mixed pool, while seed 44 used a matched 5,400-
sample pool. In addition, the saved seed-44 student-training history had both
the nnPU and uncertainty-margin training weights set to zero, so it was not a
valid training-time treatment run. These historical results are retained, but
they must not be presented as a strict three-seed replication.

The corrected detection-only matched-pool reruns used the same semantic-hard
split, 5,400-sample pool, known fraction 0.2, linear `nu_corrected` nnPU
rejector, uncertainty-augmented features, MC=8, and 95% known-validation
coverage:

| Seed | AUROC | FPR95 | Unknown rejection |
| ---: | ---: | ---: | ---: |
| 42, matched | 0.6899 | 0.7558 | 14.58% |
| 43, matched | 0.6985 | 0.7587 | 14.45% |

The result is close to the earlier unmatched runs, so pool composition is not
the main cause of the known/unknown feature overlap. `discover` now records
the actual pool size and known fraction in `calibration_report.json` and the
run configuration, and warns when an explicit nnPU prior differs materially
from the measured pool fraction. The previously required matched seed-44
training-time treatment and third-seed detector evaluation are now complete;
their corrected results are recorded below.

An additional opt-in training option `--student-ema-decay` is now available to
test whether epoch-level exponential moving-average student weights reduce
seed-sensitive representation oscillation. Its default is `0`, so existing
experiments are unchanged. This is a stability experiment, not yet a claimed
improvement; it must use the same checkpoint, pool, detector, and calibration
protocol as the corrected treatment.

The corrected seed-44 training-time treatment is now complete. Its nnPU and
uncertainty-margin loss meters were non-zero, and the best checkpoint was epoch
8 with known validation accuracy `0.4990`. Under the same matched detector
protocol, the valid three-seed treatment results are:

| Seed | AUROC | FPR95 | Unknown rejection |
| ---: | ---: | ---: | ---: |
| 42 | 0.6899 | 0.7558 | 14.58% |
| 43 | 0.6985 | 0.7587 | 14.45% |
| 44, corrected | 0.6822 | 0.7880 | 13.08% |
| Mean | 0.6902 | 0.7675 | 14.03% |

This is valid evidence that the treatment is directionally reproducible, but
the weaker third seed confirms seed sensitivity and the low absolute unknown
rejection confirms that feature overlap remains the main unsolved problem.
Details are in `analysis/protocol_audit_matched_pool_20261007.md`.

The EMA path also passed a toy one-epoch smoke test after creating a fresh toy
teacher checkpoint (`runs/audit_ema_smoke_teacher/` and
`runs/audit_ema_smoke/`). This only verifies training and checkpoint saving;
no claim about detection improvement is made until a matched CIFAR-100 paired
EMA experiment is run. The detailed record is in
`analysis/student_ema_smoke_20261007.md`.

## 2026-10-07: 独立拒识表征的最小实现

由于当前核心问题仍是已知/未知表征重叠，本轮没有继续堆叠阈值或后处理
分数，而是实现了一个默认关闭的独立拒识分支。`UKDNet` 现在可以通过
`--rejection-feature-dim` 增加 rejection projection、已知类辅助分类头和
基于 rejection embedding 的 uncertainty head。分类器继续使用原始
backbone feature；未知候选的 feature-margin 可以通过
`--alpha-discovery-rejection-feature-margin` 作用在 rejection embedding
上。后处理 rejector 可以使用
`--rejector-feature-mode rejection_embedding`。

这次修改的目标是检验“分类表征和拒识表征解耦”是否比继续修改共享
backbone 更有希望。所有新参数默认关闭，不改变历史流程。教师和学生
必须使用相同的 `--rejection-feature-dim`，否则 checkpoint 参数不匹配，
这是有意保留的结构一致性检查。

验证结果：`py_compile` 通过，完整测试为 `172 passed, 2 warnings`；toy
训练、保存 checkpoint 和使用 `rejection_embedding` 的 discover smoke 均
通过。toy 的 AUROC `0.6339`、unknown rejection `3.57%` 只说明代码可运行，
不能说明算法有效。当前还没有 CIFAR-100 结果，因此不能把该分支列为已
验证的改进，也不替换当前 matched 三 seed 的线性 uncertainty-augmented
nnPU 结果。

随后按固定 pilot 条件完成了独立拒识分支和 Outlier Exposure 对照：
semantic-hard CIFAR-100 60/40、seed=42、pretrained ResNet-34/ResNet-18、
1200/300/1000 train/val/test、400 mixed pool、2 epochs、线性
`nu_corrected` nnPU、MC=4 和 95% known-validation calibration。结果如下，
只能作为方向筛选，不能替代完整三 seed 实验：

| 方法 | AUROC | FPR95 | Known acceptance | Unknown rejection |
| --- | ---: | ---: | ---: | ---: |
| baseline embedding rejector | 0.5723 | 0.9094 | 96.07% | 6.51% |
| independent rejection branch, margin 0.2 | 0.5319 | 0.9111 | 97.44% | 4.82% |
| independent branch, margin 0.0 | 0.5776 | 0.9607 | 95.38% | 8.19% |
| OE uniform + uncertainty + feature margin | 0.5344 | 0.9385 | 93.33% | 10.36% |
| OE uniform only | **0.5788** | 0.9128 | 95.38% | **9.64%** |

结论：独立拒识分支的思想仍有研究价值，但当前实现没有稳定改善；
margin `0.2/0.8` 时 loss 为零，原因是当前 hinge 为
`ReLU(similarity - margin)`，增大 margin 反而减少梯度。margin `0.0` 能产生
短暂梯度，但第二个 epoch 基本饱和，不能继续靠调 margin 解决。三项 OE
组合主要通过误拒已知样本提高 unknown rejection，AUROC 反而下降，应舍弃
该组合。uniform-only OE 是本轮最值得保留的候选，AUROC 和 unknown
rejection 有小幅方向改善，但 FPR95 没有改善，暂不替换主流程。

因此当前主结论仍是：已知/未知表征重叠没有被解决，不能把任何本轮 pilot
称为最终改进。下一步优先做 uniform-only OE 的完整 matched 多 seed 验证；
独立 rejection branch 暂作为次要消融，并改用不会快速饱和的 support-based
或非饱和 rejection objective，不再继续盲目调 hinge margin。详细记录见
`analysis/rejection_branch_smoke_20261007.md`。

### 严格 Angular 复核：不进入主流程

在严格 baseline 三 seed 协议下加入 ArcFace 风格角度间隔：
`alpha_angular=0.05`、margin `0.2`、scale `16`，其余 mixed-pool 辅助损失全部关闭。

| 指标 | 严格 baseline 均值 | Angular 均值 | 变化 |
| --- | ---: | ---: | ---: |
| AUROC | 0.5715 | 0.5468 | -0.0247 |
| FPR95 | 0.9206 | 0.9172 | -0.0034 |
| 已知接收率 | 95.83% | 95.32% | -0.50 个百分点 |
| 未知拒绝率 | 7.44% | 5.83% | -1.61 个百分点 |
| 候选纯度 | 55.50% | 48.47% | -7.03 个百分点 |
| 候选未知子集 NMI | 0.8420 | 0.6615 | -0.1805 |

Angular 只略微降低 FPR95，却损害 AUROC、未知拒绝率、候选纯度和聚类质量，
不解决核心表征重叠问题，仅保留为负向消融。

### 严格 Reciprocal Points 复核：有聚类信号但检测失败

使用 8 个 reciprocal points、margin `0.2`、权重 `0.1` 和纯未知 discovery pool
进行 seed 42 短协议实验。这是显式建模未知空间的方向，但不是只改变已知类几何或
logits。

| 指标 | 严格 baseline seed 42 | Reciprocal seed 42 | 变化 |
| --- | ---: | ---: | ---: |
| AUROC | 0.5725 | 0.5164 | -0.0561 |
| FPR95 | 0.9077 | 0.9487 | +0.0410 |
| 已知接收率 | 94.87% | 96.58% | +1.71 个百分点 |
| 未知拒绝率 | 6.99% | 4.82% | -2.17 个百分点 |
| 候选纯度 | 49.15% | 50.00% | +0.85 个百分点 |
| 候选未知子集 NMI | 0.8593 | 0.8927 | +0.0334 |

该方法在候选内部聚类上有小信号，但未知检测明显恶化，不能进入主流程。旧实验中
出现的 reciprocal 正向结果具有不同训练规模或协议，不能和这次严格审计直接合并。
完整结果见 `analysis/rejection_branch_smoke_20261007.md`。

### 特征重叠诊断：uniform OE 没有改善几何结构

为确认 OE 的影响不是单纯分数校准变化，使用严格 seed 42 baseline 与严格
uniform-only checkpoint 做了后验特征诊断。测试标签只用于分层统计，不参与
训练、阈值选择或模型拟合。

| 距离 | baseline 未知性 AUROC | uniform-only 未知性 AUROC | baseline 重叠度 | uniform-only 重叠度 |
| --- | ---: | ---: | ---: | ---: |
| 分类器原型距离 | 0.5636 | 0.5127 | 0.8197 | 0.8518 |
| 经验类中心距离 | 0.5006 | 0.5075 | 0.8541 | 0.8627 |
| 最近已知训练样本距离 | 0.5093 | 0.5133 | 0.8464 | 0.8385 |

这说明 uniform OE 没有改善特征几何，分类器原型距离反而变得更不可分；类中心
和最近邻距离仍接近随机。当前瓶颈确实是已知/未知表征重叠，而不是单纯阈值问题。
同时，2 epoch、1200 样本的短 pilot 本身会产生较弱表征，后续必须把短实验的
方向性结论与完整训练预算的结果分开。诊断原始数据见
`analysis/strict_uniform_feature_overlap_s42.json`。

### 重要更正：严格 uniform-only 归因复核

此前标为“uniform-only OE”的 seed 42 配置实际仍开启了
`alpha_discovery_uncertainty_feature_margin=0.05` 和
`alpha_discovery_uncertainty_pu=0.1`；此前 baseline 也开启了这两项。因此旧表只能作为历史 pilot，不能证明 uniform OE 的独立效果。

为纠正这一点，重新进行了严格三 seed 配对实验：semantic-hard CIFAR-100
60/40、seed 42/43/44、预训练 ResNet-34/18、1200/300/1000 数据、400 样本
matched mixed pool、2 epochs、MC=4、同一 `nu_corrected` nnPU rejector、95%
known-validation coverage。两组都关闭 mixed-pool uncertainty-feature-margin、
uncertainty-PU 和 independent rejection branch，唯一差异是 CIFAR-10
uniform OE 权重 0.1。

| 指标 | 严格 baseline 均值 | 严格 uniform-only 均值 | 变化 |
| --- | ---: | ---: | ---: |
| AUROC | 0.5715 | 0.5378 | -0.0337 |
| FPR95 | 0.9206 | 0.9327 | +0.0122 |
| 已知接收率 | 95.83% | 94.91% | -0.91 个百分点 |
| 未知拒绝率 | 7.44% | 5.65% | -1.78 个百分点 |
| 候选纯度 | 55.50% | 43.28% | -12.22 个百分点 |

严格配对结果否定了 uniform-only OE 作为当前主改进方向。之前的正向判断
来自实验定义混杂，而不是已确认的 uniform OE 增益；该方法保留为负向消融记录，
不再与其他拒识损失继续叠加。完整数据见
`analysis/rejection_branch_smoke_20261007.md`。

### Cleaned combination recheck

The follow-up removed both mixed-pool uncertainty terms from the combination;
the two corresponding loss meters were zero in both training epochs. The
matched detector result was:

| Method | AUROC | FPR95 | Known acceptance | Unknown rejection | Candidate purity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent rejection branch + uniform-only OE, cleaned | 0.5664 | 0.9487 | 95.38% | 7.23% | 52.63% |

This recovered part of the previous combination's degradation (`0.5445 ->
0.5664` AUROC and `42.62% -> 52.63%` purity), confirming that the mixed-pool
terms conflicted with the combined objective. It still underperformed both
single-factor references, so the combination direction is closed rather than
further tuned. The next focus is a matched multi-seed validation of
uniform-only OE by itself, with the independent branch retained only as an
ablation.
## 2026-10-07 soft support separation recheck

The new smooth-max plus softplus support-separation loss on the independent
rejection embedding was evaluated under the same semantic-hard CIFAR-100
pilot protocol. Its training loss was non-zero (`0.5609` in epoch 1 and
`0.4331` in epoch 2), confirming that the path received gradients.

| Method | AUROC | FPR95 | Known acceptance | Unknown rejection | Candidate purity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent rejection branch + soft separation | 0.5686 | 0.9128 | 96.07% | 7.95% | 58.93% |

This is below the independent-branch margin-0 result (`0.5776`) and
uniform-only OE (`0.5788`). The higher rejection rate is not a useful gain by
itself: 23 of 56 rejected candidates were known samples, so candidate purity
was only `58.93%`. This treatment is not retained as a leading method, and we
will stop tuning its margin, temperature, or coefficient. The next controlled
test combines the independent rejection representation with uniform-only OE.
Details are in `analysis/rejection_branch_smoke_20261007.md`.

## 2026-10-07: independent rejection plus uniform-only OE

The controlled combination was trained under the same semantic-hard CIFAR-100
pilot protocol. It kept the independent rejection branch and added only
CIFAR-10 uniform-logit OE (`alpha_outlier_uniform=0.1`); soft separation,
Energy OE, and uncertainty OE were disabled.

| Method | AUROC | FPR95 | Known acceptance | Unknown rejection | Candidate purity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent rejection branch + uniform-only OE | 0.5445 | 0.9453 | 94.02% | 6.27% | 42.62% |

This is worse than both single-factor references: independent branch margin-0
(`0.5776` AUROC, `8.19%` unknown rejection) and uniform-only OE (`0.5788`,
`9.64%`). The result argues against simple loss stacking. The next diagnostic
removes the mixed-pool uncertainty-feature-margin and uncertainty-PU terms while
retaining the two factors, to check whether those objectives caused the
conflict. If it also fails, this combination will be abandoned rather than
tuned further. Full details are in
`analysis/rejection_branch_smoke_20261007.md`.

## 2026-10-07: PU-corrected uncertainty feature-margin recheck

为检验 mixed discovery pool 中已知样本污染的问题，新增了可选的
`--discovery-uncertainty-feature-margin-mode pu_corrected`。它借鉴 PU 风险分解，
从 mixed-pool feature-margin 风险中扣除已知标注 batch 的估计贡献；已知校正项
detach，不直接产生排斥已知特征的梯度。默认仍为 `soft_weighted`，不会改变已有主流程。

在相同的 semantic-hard CIFAR-100 60/40、seed=42、预训练 ResNet-34/18、
1200/300/1000 数据、400 mixed pool、2 epochs、nnPU=0.1、margin=0.05、
cosine margin=0.2、min-class kNN、MC=4 和 95% known-validation coverage 条件下，
只改变 feature-margin estimator：

| 方法 | AUROC | FPR95 | OSCR | 已知接受率 | 未知拒绝率 | 候选纯度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| soft-weighted | 0.5222 | 0.9316 | 0.1280 | 95.38% | 6.51% | 50.00% |
| PU-corrected | 0.4804 | 0.9573 | 0.0915 | 93.33% | 6.02% | 39.06% |

两轮训练中的 PU margin loss 均非零，说明该分支真实参与训练；但所有主要指标均变差，
因此该方法降级为关闭状态的负向消融，不替换原 uncertainty-weighted margin，
也不继续调它的先验或系数。完整记录见
`analysis/pu_feature_margin_recheck_20261007.md`。

## 2026-10-07: semantic-isolated transfer pilot

To check whether the recent positive signal depended on the semantic-hard
class split, a matched pilot was run on the independent
`cifar100_60_40_semantic_isolated.json` split. The shared teacher, student
architecture, optimizer, pool size, mixed-pool known fraction (`0.2`), and
95% known-validation coverage calibration were fixed. The treatment alone
enabled mixed-pool `nu_corrected` nnPU uncertainty learning and the original
uncertainty-weighted feature-margin; the baseline disabled both terms. Both
training meters were checked to be nonzero in the treatment.

With the basic normalized-entropy plus min-class-kNN detector, the baseline
and treatment obtained AUROC/FPR95/unknown rejection of
`0.5928/0.8785/6.02%` and `0.6178/0.8386/10.53%`. A post-hoc support-only
linear nnPU rejector on frozen features gave `0.7004/0.7770/14.04%` for the
baseline checkpoint and `0.7469/0.7105/23.31%` for the treatment checkpoint.
This is a useful isolated-split positive signal, but the treatment's known
acceptance was `92.51%`, so the gain has a rejection trade-off and is not a
complete solution.

The feature audit remained mixed: nearest-known-sample distance AUROC changed
from `0.5816` to `0.6287` and centroid distance from `0.5796` to `0.6040`,
but classifier-prototype histogram overlap increased from `0.7813` to
`0.7908`. Thus local support geometry improved while global overlap remains.
On the treatment checkpoint, support-only rejector features were better than
support plus MC uncertainty (`0.7469` vs `0.7334` AUROC), and the 0.75 score
fusion was worse (`0.7089`); do not stack fusion or extra uncertainty features
without a new matched hypothesis.

The leading candidate is therefore the pair `nnPU + uncertainty-margin`
training plus a support-only nnPU rejector, pending multi-seed validation on
the isolated split. The exact reproducible pilot is in
`scripts/run_semantic_isolated_pilot.ps1`; full details and limitations are in
`analysis/semantic_isolated_pilot_s42_20261007.md`.

## 2026-10-07: isolated seed-43 replication and calibration check

The same short isolated pilot was rerun with only the training seed changed
to 43. With the support-only nnPU rejector, baseline versus treatment was
AUROC/FPR95/known acceptance/unknown rejection
`0.6939/0.7634/93.79%/17.57%` versus
`0.7048/0.7383/94.13%/13.86%`. Ranking still improved, but the fixed
95%-coverage work point did not. This is seed-sensitive operating behavior,
not evidence that the treatment is useless.

The feature audit was more consistent: classifier-prototype AUROC/overlap
changed `0.5156/0.8368 -> 0.5702/0.8180`, centroid distance changed
`0.4665/0.8538 -> 0.5944/0.7894`, and nearest-known-sample distance changed
`0.4984/0.8759 -> 0.6170/0.7515`. The training treatment therefore appears to
improve local geometry, while score calibration and class overlap still make
the final operating point unstable.

An isolated class-conditional 95%-coverage threshold diagnostic kept AUROC at
`0.7048`, raised unknown rejection to `22.03%`, but reduced known acceptance to
`88.93%`; it is not a valid improvement. The next priority is validation-only
rejector calibration with enough known validation data, followed by additional
independent seeds. Do not promote classwise thresholds or tune test labels.

## 2026-10-07: isolated three-seed conclusion

The isolated pilot was completed for seeds 42, 43, and 44 with identical
protocols. The mean support-only nnPU results were:

| Student | AUROC | FPR95 | Known acceptance | Unknown rejection |
| --- | ---: | ---: | ---: | ---: |
| baseline | 0.7008 | 0.7799 | 94.16% | 17.17% |
| treatment | **0.7311** | **0.7186** | 94.38% | 17.50% |

The treatment reliably improves ranking, and all three feature audits show
improved local support geometry, but the mean unknown rejection gain is only
0.33 percentage points. Therefore the method has a real but incomplete signal:
it reduces some feature overlap without producing a stable fixed-coverage
operating-point improvement. The seed-43 class-conditional threshold test was
also rejected because it raised unknown rejection to `22.03%` only by reducing
known acceptance to `88.93%`.

Do not add more global losses or continue threshold sweeps at this stage. The
next controlled experiment is a full-data semantic-isolated paired run with
the same treatment and support-only rejector. Its purpose is to determine
whether the small-pilot instability comes from only 300 validation samples and
limited rejector training data. Full details are in
`analysis/semantic_isolated_pilot_s42_20261007.md`, and the exact reproducible
script is `scripts/run_semantic_isolated_pilot.ps1` (use `-Seed 42`, `43`, or
`44`).

## 2026-10-07: full-data isolated audit and rejector support sampling

The full-data seed-42 paired run used the same semantic-isolated split,
matched mixed pool, teacher, five epochs, and 95% known-coverage calibration.
With the existing support-augmented `nu_corrected` nnPU rejector, baseline
versus treatment was:

| Student | AUROC | FPR95 | OSCR | Known acceptance | Unknown rejection |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.7541 | 0.6722 | 0.3293 | 95.22% | 18.90% |
| treatment | **0.7642** | **0.6485** | **0.3796** | 94.90% | 19.08% |

The full-data feature audit confirms a genuine representation effect:
classifier-prototype AUROC/overlap changed `0.6577/0.7552 -> 0.6792/0.7352`,
empirical-centroid distance changed `0.6253/0.8097 -> 0.6573/0.7591`, and
nearest-known-sample distance changed `0.6704/0.7440 -> 0.6954/0.6959`.
However, that geometry improvement still transfers only weakly to the fixed
coverage unknown-rejection rate. The core overlap problem remains open.

Two rejector-support controls were added. `--rejector-max-samples` controls
the known and mixed-pool fitting budget, and `--rejector-stratified-known`
selects the known side approximately equally across the 60 known classes.
On the same full-data checkpoints, stratified 5000-sample support improved
both arms relative to random 5000 sampling:

| Student | Support sampling | AUROC | FPR95 | OSCR | Unknown rejection |
| --- | --- | ---: | ---: | ---: | ---: |
| baseline | random 5000 | 0.7541 | 0.6722 | 0.3293 | 18.90% |
| baseline | stratified 5000 | **0.7677** | **0.6547** | **0.3364** | **19.70%** |
| treatment | random 5000 | 0.7642 | 0.6485 | 0.3796 | 19.08% |
| treatment | stratified 5000 | **0.7705** | **0.6070** | 0.3804 | **19.83%** |

This is a useful low-cost stability improvement, but not a solution: rejection
remains about 20%, and the single-seed result must be replicated before making
stratified support the default. Increasing the limit to 20000 was not stable:
it improved treatment to `20.05%` unknown rejection but reduced baseline to
`16.95%`. Keep the larger limit as an ablation, not a default.

A class-conditional empirical conformal support score was also implemented as
an optional negative control. On the pilot it obtained AUROC `0.5632` for
baseline and `0.5295` for treatment, well below the nnPU rejector. It should
not replace the current rejector or motivate more calibration tuning. Full
protocols and all support-sampling results are in
`analysis/semantic_isolated_full_support_sampling_20261007.md`.

The immediate next check is a second isolated seed using stratified support
sampling, with the same full-data paired protocol. If the ranking/FPR95 gain
replicates but unknown rejection remains near 20%, the next research change
should target the rejector objective or a more explicit class-boundary
representation loss, not another global threshold or score transform.

## 2026-10-07: full-data seed-43 replication

The seed-43 replication used exactly the same full-data semantic-isolated
protocol as seed 42: CIFAR-100 semantic-isolated 60/40 split, five epochs,
the same teacher and student architectures, matched mixed discovery pool of
5400 samples with known prior 0.2, support-augmented `nu_corrected` nnPU, and
known-validation calibration at 95% known coverage. The only changed factor
was the random seed.

| Student | AUROC | FPR95 | OSCR | Known acceptance | Unknown rejection |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.7707 | 0.6055 | 0.3814 | 94.87% | 19.53% |
| treatment | **0.7836** | **0.5972** | **0.3977** | 94.80% | **21.35%** |

Relative to the same-seed baseline, treatment improves AUROC by `+0.0130`,
FPR95 by `-0.0083`, OSCR by `+0.0163`, and unknown rejection by `+1.83` percentage
points. Together with seed 42, stratified support sampling improves both
baseline and treatment relative to random support sampling, so it is a
promising rejector-stability option. It should still remain opt-in until a
third full-data seed is checked.

This result does not solve the core problem. Unknown rejection is still only
about 20%, and the treatment's gain is partly a better score ranking rather
than a clean separation of known and unknown features. The training histories
also show that the discovery-specific uncertainty losses are active, while
the joint novel-head losses remain zero in this support-only audit; therefore
this experiment validates the detector/training treatment pair, not the full
end-to-end novel-class discovery claim.

The exact seed-43 reports are stored under
`runs/semantic_isolated_full_s43_baseline_rejector_support/` and
`runs/semantic_isolated_full_s43_treatment_rejector_support/`. The detailed
comparison is in `analysis/semantic_isolated_full_s43_support_sampling_20261007.md`.

## 2026-10-07: full-data seed-44 support-sampling replication

The third independent seed used the same semantic-isolated CIFAR-100 60/40
split, five-epoch teacher/student protocol, matched mixed discovery pool,
support-augmented `nu_corrected` nnPU rejector, class-stratified known support
sampling, and validation-only calibration at 95% known coverage.

| Seed 44 | AUROC | FPR95 | OSCR | Known acceptance | Unknown rejection |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.7738 | 0.6397 | 0.3575 | 95.83% | 16.70% |
| treatment | **0.7901** | **0.6118** | **0.4196** | 95.25% | **21.83%** |

The treatment changes are AUROC `+0.0163`, FPR95 `-0.0278`, OSCR `+0.0621`,
known acceptance `-0.58pp`, and unknown rejection `+5.13pp`. Across seeds
42/43/44, the mean changes are AUROC `+0.0131`, FPR95 `-0.0199`, OSCR
`+0.0429`, known acceptance `-0.32pp`, and unknown rejection `+2.38pp`.

This confirms that class-stratified support sampling is a useful stability
improvement for the decoupled rejector. It does not solve the main problem:
unknown rejection is still only `16.7%–21.8%`, so the known and unknown
representations remain substantially overlapped. We will therefore stop
tuning support size and global thresholds, and check the separate possibility
that the five-epoch student has not learned a sufficiently discriminative
representation. The next paired experiment changes only the training budget
and uses an explicit run tag; all detector and calibration settings remain
fixed.

The exact reports are under
`runs/semantic_isolated_full_s44_baseline_rejector_support/` and
`runs/semantic_isolated_full_s44_treatment_rejector_support/`. Details are in
`analysis/semantic_isolated_full_s44_support_sampling_20261007.md`.

## 2026-10-07: training-budget audit, 5 versus 10 epochs

The three-seed support audit showed a stable ranking improvement but unknown
rejection remained low. Before adding another loss, we checked whether the
five-epoch protocol itself was under-training the student. This paired seed-42
audit changed only the teacher/student training budget from 5 to 10 epochs;
the semantic-isolated split, mixed pool, uncertainty-margin treatment,
stratified 5000-sample support, `nu_corrected` nnPU rejector, detector, and
validation-only 95% known-coverage calibration were fixed.

| Budget / arm | AUROC | FPR95 | OSCR | Known accuracy | Known acceptance | Unknown rejection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 ep baseline | 0.7541 | 0.6722 | 0.3293 | 39.07% | 95.22% | 18.90% |
| 5 ep treatment | 0.7642 | 0.6485 | 0.3796 | 45.18% | 94.90% | 19.08% |
| 10 ep baseline | 0.7866 | 0.6027 | 0.3795 | 43.63% | 95.35% | 21.85% |
| 10 ep treatment | **0.8008** | **0.5518** | **0.4629** | **52.45%** | 94.18% | **23.65%** |

Ten epochs improves the baseline and treatment. Relative to five epochs, the
treatment gains AUROC `+0.0365`, reduces FPR95 by `0.0967`, improves OSCR by
`0.0834`, and raises unknown rejection by `4.57pp`. At the matched ten-epoch
budget, treatment still beats baseline by AUROC `+0.0142`, FPR95 `-0.0508`,
OSCR `+0.0834`, and unknown rejection `+1.80pp`.

This identifies under-training as a real confounding factor and makes 10
epochs the more credible budget for the next ablations. It does not solve the
core overlap: the ten-epoch treatment still accepts `76.35%` of unknown test
samples at the fixed operating point. We should therefore stop treating
training longer as the complete solution and next test one explicit
class-boundary representation objective at this fixed budget. The five-epoch
results remain useful historical comparisons but should not be compared to
ten-epoch results as if they were matched experiments.

Full details are in
`analysis/semantic_isolated_epoch_budget_s42_20261007.md`; exact artifacts are
under `runs/semantic_isolated_full_e10_s42_*`.

## 2026-10-07: known center-margin pilot

Because the core issue is class-boundary overlap, we tested a supervised
center-margin objective that uses known labels only. It compares each known
sample with its own batch class center and the nearest wrong class center; it
does not assign unknown pseudo-labels to the mixed pool. The three arms used
the same semantic-isolated seed-42 pilot protocol, mixed pool, stratified
support rejector, and validation-only calibration.

| Arm | AUROC | FPR95 | OSCR | Known accuracy | Known acceptance | Unknown rejection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.6691 | 0.8286 | 0.1571 | 20.13% | 97.17% | 7.27% |
| uncertainty treatment | **0.7206** | **0.6889** | **0.2153** | **26.62%** | 92.01% | **19.05%** |
| center-margin-only | 0.6983 | 0.8170 | 0.1673 | 20.63% | 95.34% | 12.03% |

Center-margin-only improves AUROC by `+0.0292` and unknown rejection by
`+4.76pp` over baseline in this short pilot, but its FPR95/OSCR improvement
is small and it is clearly weaker than the uncertainty treatment. The ten-
epoch confirmation subsequently scored below baseline on AUROC, FPR95, OSCR,
and unknown rejection. Center-margin is therefore retained only as a
negative boundary ablation; it is not a main component.

Details are in `analysis/center_margin_pilot_s42_20261007.md`; the script now
supports the isolated arm through `-KnownCenterMarginTreatment`.
## 2026-10-07: ten-epoch boundary and rejector audit

The three-epoch center-margin pilot was confirmed at ten epochs under the
same semantic-isolated split, matched mixed pool, stratified support, linear
`nu_corrected` rejector, and validation-only 95% known-coverage calibration.
The center-margin-only arm scored AUROC/FPR95/OSCR/unknown rejection
`0.7751/0.6375/0.3716/21.25%`, versus baseline
`0.7866/0.6027/0.3795/21.85%` and uncertainty treatment
`0.8008/0.5518/0.4629/23.65%`. The earlier short-budget positive signal did
not survive, so center-margin is now a negative ablation rather than a main
direction.

Two post-hoc rejector representations were then tested on the same ten-epoch
checkpoints. Appending per-known-class prototype similarities produced
baseline `0.7832/0.6130/0.3771/20.00%` and treatment
`0.8000/0.5490/0.4633/22.33%`; it does not improve the fixed operating point.
Replacing the linear nnPU rejector with the existing MLP version collapsed for
both arms to AUROC about `0.516`, FPR95 about `0.916`, and `0%` unknown
rejection. These are negative controls, not evidence that the underlying
student is worse.

The code now supports opt-in `prototype_augmented` and
`prototype_support_augmented` rejector features. During implementation,
compile/test checks caught and fixed detached-tensor and support-initialization
integration bugs. Verification after the fixes: `178 passed, 2 warnings`.

The main protocol remains ten-epoch uncertainty treatment with class-stratified
support and a linear `nu_corrected` rejector. The core problem is still real:
unknown rejection is only about 20%--24% at the fixed known-coverage point.
Further post-hoc feature stacking and MLP rejectors are paused. The next
controlled direction should change the training target for a dedicated
rejection representation or reformulate the PU risk with explicit score
regularization; it should not be another threshold sweep.

Full records:

- `analysis/center_margin_e10_s42_20261007.md`
- `analysis/rejector_representation_audit_s42_20261007.md`

## 2026-10-07: nnPU score-margin audit

To test whether the rejector was reaching a weakly separated score solution,
an opt-in regularizer was added. It penalizes
`relu(margin - mean(unlabeled_score) + mean(known_score))`; the default weight
is zero. With the fixed setting `weight=0.05`, `margin=0.5`, baseline changed
from `0.7866/0.6027/0.3795/21.85%` to
`0.7816/0.6165/0.3780/21.03%` for AUROC/FPR95/OSCR/unknown rejection. The
treatment changed from `0.8008/0.5518/0.4629/23.65%` to
`0.7988/0.5553/0.4634/23.00%`. Known acceptance was essentially unchanged,
but the main unknown-rejection and ranking metrics did not improve.

The scalar score-gap regularizer is therefore retained only as an ablation and
is not enabled by default. The next method must target the representation or
the class-conditional PU assumption; another global score constraint is not a
credible solution to the overlap problem. Details are in
`analysis/nnpu_score_margin_audit_s42_20261007.md`.

## 2026-10-07: rejection-feature margin wiring recheck

代码审计发现，`alpha_discovery_rejection_feature_margin` 原本只准备了
rejection 特征，真正的损失计算却错误地嵌套在
`alpha_discovery_rejection_feature_separation` 分支内。因此过去只开启
rejection margin 的实验不能作为有效结论。现在两个损失已经独立接线，并
新增回归测试确认：关闭 separation 时，单独开启 margin 会产生非零损失。

修复后的严格 pilot 固定使用 semantic-hard CIFAR-100 60/40、seed=42、
预训练 ResNet-34/18、1200/300/1000 训练/验证/测试样本、400 样本 mixed
pool（known prior=0.2）、2 epoch、rejection embedding 维度 128、同一教师
模型、同一 `nu_corrected` 线性 nnPU rejector、95% known-coverage 校准，
只改变 rejection margin 的目标余弦相似度：

| 实验 | margin 目标 | AUROC | FPR95 | OSCR | known acceptance | unknown rejection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 控制组 | 关闭 | 0.5893 | 0.8923 | 0.1388 | 96.07% | 4.34% |
| 修复后 margin | 0.2 | 0.5610 | 0.9590 | 0.1286 | 93.33% | 7.71% |
| 修复后 margin | 0.0 | 0.5208 | 0.9521 | 0.1062 | 97.61% | 6.27% |

结论是：修复后的损失确实被执行，但它提高的拒绝率伴随着已知样本误拒和
排序指标下降，不能解决已知/未知表征重叠。因此保留这次代码修复，不把
rejection-feature margin 加入主流程，也不继续围绕它调阈值或调 margin。
过去相关 margin 结果统一降级为“接线未完全核实的历史探索”，以后引用时
应以本次修复后的配对结果为准。详细记录见
`analysis/rejection_margin_wiring_recheck_s42_20261007.md`。

本轮验证：`179 passed, 2 warnings`，compileall 和 `git diff --check`
均通过。下一步应回到 mixed-pool 的 PU 假设、候选污染和类条件 known prior
审计，寻找真正改变表征学习目标的方法，而不是继续增加全局拒识约束。

## 2026-10-07：prototype similarity rejector recheck

The recently added classifier-prototype cosine similarities were tested as an
additional input to the current support-only nnPU rejector. The comparison used
the same semantic-isolated split, seed, student checkpoint, 5,400-sample mixed
pool, stratified known support, `nu_corrected` risk, and validation-only 95%
known-coverage calibration. Only the rejector feature input changed.

| Rejector input | AUROC | FPR95 | OSCR | Known acceptance | Unknown rejection |
| --- | ---: | ---: | ---: | ---: | ---: |
| `support_augmented` | 0.80078 | 0.55183 | 0.46295 | 94.18% | 23.65% |
| `prototype_support_augmented` | 0.80002 | 0.54900 | 0.46332 | 94.57% | 22.33% |

The prototype features did not improve the main ranking or rejection result;
the small FPR95/OSCR changes are not sufficient evidence of better separation.
This direction is retained only as an optional diagnostic, and is not promoted
to the main pipeline. The detailed record is
`analysis/prototype_support_rejector_recheck_s42_20261007.md`.

## 2026-10-07: candidate-gated feature-separation recheck

This paired test enabled a candidate-gated feature-separation loss on the
mixed discovery pool. The purpose was to test whether pushing selected
candidate features away from the known representation would reduce the
known/unknown overlap. Both arms used the same semantic-isolated CIFAR-100
split, seed 42, pretrained teacher, full data, three epochs, mixed pool,
support-augmented linear `nu_corrected` rejector, and validation-only 95%
known-coverage calibration. The treatment only added
`alpha_discovery_feature_separation=0.05`, candidate gating, margin `0`, and
temperature `0.1`. The training log confirmed that the separation loss was
non-zero only in the treatment.

| Student arm | AUROC | AUPR | FPR95 | OSCR | Known acceptance | Unknown rejection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.7665 | 0.6434 | 0.6630 | 0.3693 | 94.92% | 18.55% |
| candidate separation | 0.7617 | 0.6431 | 0.6497 | 0.3660 | 95.15% | 19.08% |

The treatment improved FPR95 by `0.0133` and unknown rejection by only
`0.53pp`, but reduced AUROC, AUPR, and OSCR. This is an insufficient/negative
result, not evidence that feature separation solved the core overlap. The
candidate-gated loss remains an opt-in ablation and is not added to the main
recipe. The detailed record is
`analysis/semantic_isolated_candidate_separation_recheck_s42_20261007.md`.

The next change should target the source of the representation signal rather
than add another noisy mixed-pool margin: use cleaner known-support geometry,
explicitly separate the rejector representation from the classification
embedding, or reformulate the PU objective with a validated class-conditional
assumption. Any new method must be compared against the fixed current
reference and judged jointly by AUROC, FPR95, OSCR, known acceptance, unknown
rejection, and feature-overlap diagnostics.

### Independent rejection branch plus uncertainty-PU recheck

On 2026-10-07 we completed a strict paired test of the independent rejection
branch with and without mixed-pool uncertainty nnPU training. Both arms used
the semantic-isolated CIFAR-100 60/40 split, seed 42, full data, the same
pretrained teacher, three student epochs, a matched 5,400-image mixed pool,
known prior `0.2`, a linear `nu_corrected` rejector on `rejection_embedding`,
MC=4, and validation-only 95% known-coverage calibration. The treatment only
enabled `alpha_discovery_uncertainty_pu=0.1` with the `nu_corrected` risk.

| Metric | Independent branch | Branch + uncertainty-PU |
| --- | ---: | ---: |
| AUROC | 0.7627 | 0.7178 |
| AUPR | 0.6280 | 0.5803 |
| FPR95 | 0.6327 | 0.7045 |
| OSCR | 0.3485 | 0.3141 |
| Known acceptance | 94.48% | 93.83% |
| Unknown rejection | 18.63% | 15.33% |

The PU loss was active in the treatment, but every main detection metric
became worse. This is a negative result: mixed-pool uncertainty is currently
too noisy to supervise the rejection embedding, so this loss remains opt-in
and is not promoted to the main recipe. The complete record is
`analysis/semantic_isolated_rejection_branch_nnpu_recheck_s42_20261007.md`.

The next check reuses the same checkpoints and compares the rejection embedding
with the existing uncertainty-augmented rejector feature set. That experiment
tests whether the remaining issue is the learned representation or simply
failure to use the available uncertainty signals; it changes no student
weights or evaluation protocol.

### Rejection and uncertainty feature-mode recheck

The next controlled comparison added two opt-in rejector modes:
`rejection_uncertainty_augmented` uses the independent rejection embedding
plus classifier and uncertainty summaries, while
`rejection_support_uncertainty_augmented` additionally appends the known-class
support score. The student checkpoints, mixed pool, known prior, nnPU risk,
MC=4 extraction, and validation-only 95% known-coverage calibration were all
fixed; only the rejector feature mode changed.

| Checkpoint | Feature mode | AUROC | FPR95 | OSCR | Known acceptance | Unknown rejection |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| independent branch | `rejection_embedding` | 0.7627 | 0.6327 | 0.3485 | 94.48% | 18.63% |
| independent branch | `rejection_uncertainty_augmented` | 0.7658 | 0.6150 | 0.3563 | 94.73% | 17.78% |
| independent branch | `rejection_support_uncertainty_augmented` | 0.7654 | 0.6168 | 0.3582 | 94.28% | 19.25% |
| branch + uncertainty-PU | `rejection_embedding` | 0.7178 | 0.7045 | 0.3141 | 93.83% | 15.33% |
| branch + uncertainty-PU | `rejection_uncertainty_augmented` | 0.7607 | 0.6442 | 0.3405 | 93.92% | 21.48% |
| branch + uncertainty-PU | `rejection_support_uncertainty_augmented` | 0.7636 | 0.6315 | 0.3441 | 93.73% | 21.95% |

The hybrid modes are a useful opt-in post-hoc detector ablation, but no mode
dominates all metrics and unknown rejection remains below 22%. They do not
prove that the learned feature space is separated. The feature-stacking
exploration is therefore closed for now; further work should target cleaner
training supervision or protocol validity rather than adding more correlated
post-hoc features. Full details are in
`analysis/rejection_feature_hybrid_recheck_s42_20261007.md`.

### 2026-10-07：冻结教师候选权重与 CIFAR stem 复核

本轮继续围绕“已知/未知表征重叠、未知拒绝率低”做严格单变量检查。

首先修复了一个实验入口问题：`--discovery-feature-margin-weight-source`
使用 `ema_*` 时，参数校验原来只允许 `--discovery-selection-model ema`，
导致冻结 teacher 不能作为选择模型。现在同时允许 `ema` 和 `teacher`，并新增回归测试。
修复后测试为 `182 passed`。

在 CIFAR-100 semantic-isolated 60/40、seed=42、3 epochs、1200/300/1000
训练/验证/测试限制、matched mixed pool=5400、known prior=0.2 的完全配对协议中，
冻结 teacher 的 `uncertainty × MSP-novelty` 权重得到 AUROC `0.7255`、FPR95
`0.7155`、OSCR `0.2240`、unknown rejection `16.29%`；teacher 的 MSP-novelty
单信号得到 AUROC `0.7331`、FPR95 `0.7055`、OSCR `0.2411`、unknown rejection
`13.78%`，均未超过原 student-weighted treatment（AUROC `0.7469`、OSCR
`0.2372`、unknown rejection `23.31%`）。因此“改用冻结 teacher 产生候选权重”暂不作为主方法。

随后测试了 CIFAR 风格 ResNet stem（首层 `3x3/stride=1`、取消首个 max-pool）。
其 AUROC `0.7199`、FPR95 `0.7488`、unknown rejection `18.55%` 比默认 stem pilot
baseline 的 `0.7004`、`0.7770`、`14.04%` 有所改善，但 all-known accuracy 从
`19.30%` 降到 `14.64%`，OSCR 从 `0.1543` 降到 `0.1151`。这说明它可能改变了
排序，却没有可靠提高已知分类与开放识别的综合质量，继续保留为结构消融，不设为默认。

本轮结论与完整条件记录见
`analysis/teacher_selection_and_cifar_stem_recheck_s42_20261007.md`。下一步应停止继续
堆叠 teacher selector、后处理分数或 stem 变体，转向固定检测器下的联合表征目标：同时提高
已知类闭集表示质量，并让 mixed pool 的 novel prototype 学习使用稳定的 teacher/EMA 目标和
周期性刷新；所有新方案先做单变量 pilot，再决定是否进行完整多 seed 实验。
## 2026-10-07: rejection-branch uniform OE recheck

本轮继续围绕“已知/未知表征重叠、unknown rejection 偏低”进行严格配对实验。上一轮的 rejection feature margin OE 能改善 seed=42 的排序，但固定工作点拒绝率没有提高，因此新增了 `--alpha-outlier-rejection-uniform`：对外部 CIFAR-10 OOD 样本的独立 `rejection_logits` 施加 uniform-logit OE，使其不集中到任何已知类别；原有 rejection feature margin 保持不变。该开关默认值为 `0`，不会改变历史流程。

实验协议固定为 semantic-isolated CIFAR-100 60/40、预训练 ResNet-34/18、1200/300/1000 train/val/test、2 个 student epoch、rejection embedding=128、5400 样本 mixed pool、known prior=0.2、`nu_corrected` rejector、`support_augmented` 特征和 validation-only 95% known-coverage 校准。

| Seed | 对照 | AUROC | FPR95 | OSCR | Known acceptance | Unknown rejection |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 42 | rejection margin OE | 0.7030 | 0.7720 | 0.1090 | 94.51% | 11.53% |
| 42 | margin OE + rejection uniform OE | 0.7144 | 0.7255 | 0.1203 | 95.34% | 16.29% |
| 43 | rejection margin OE | 0.6619 | 0.8188 | 0.1090 | 94.97% | 7.92% |
| 43 | margin OE + rejection uniform OE | 0.6742 | 0.8356 | 0.0969 | 95.97% | 12.62% |
| 44 | rejection margin OE | 0.6916 | 0.8073 | 0.1505 | 89.97% | 24.73% |
| 44 | margin OE + rejection uniform OE | 0.7375 | 0.6768 | 0.1743 | 93.95% | 16.67% |

两 个 seed 上 AUROC 和 unknown rejection 都提升，unknown rejection 约提升 4.7 个百分点，known acceptance 也提高约 1 个百分点；但 FPR95 与 OSCR 一好一坏，说明这是目前较有希望的候选组合，仍不能宣称解决核心问题，也暂不改为默认配置。下一步先做 `uniform-only` 消融，确认收益来自 uniform 项本身还是与 feature margin 的交互；若继续有效，再用第三个 seed 或更大训练预算复核。详细记录见 `analysis/rejection_oe_uniform_recheck_s42_s43_20261007.md`。首次 seed=42 漏传 `--alpha-rejection-known-ce 1.0` 的 smoke run 已判为无效，不纳入结果。

补充的 seed=42 `uniform-only` 消融（关闭 feature margin，只保留 uniform OE）为 AUROC `0.7180`、FPR95 `0.7438`、OSCR `0.1285`、known acceptance `96.67%`、unknown rejection `11.03%`；相同无 OE 基线为 `0.6474/0.8220/0.0800/94.01%/10.53%`。这说明 uniform OE 单独主要改善排序，几乎没有提高工作点拒绝率；目前更有价值的是 uniform OE 与 rejection feature margin 的组合，但需要第三个 seed 复核后才能考虑进入主实验配方。

补充的 seed=44 结果显示，当前 validation-calibrated unknown rejection 从 `24.73%` 降到 `16.67%`，因此不能只看验证阈值工作点；但在仅用于事后诊断的 exact-95% test-known coverage 下，三组 seed 的 margin-only -> 组合未知拒绝率分别为 `9.02% -> 16.54%`、`8.42% -> 15.35%`、`12.10% -> 15.05%`。该诊断使用测试标签，不能用于模型选择，但说明组合在匹配覆盖率的排序比较上三组均有改善。当前结论是“有希望的候选，仍不设为默认”，下一步应使用更大训练预算和独立 open-validation 校准复核。

## 2026-10-07: rejection geometry and fixed-score audit

本轮继续围绕“已知/未知表征重叠、unknown rejection 偏低”做严格小规模验证。
新增两个默认关闭的独立 rejection embedding 训练开关：

- `--alpha-rejection-supcon`：只使用已知标签，在 rejection embedding 上施加监督对比损失；
- `--alpha-rejection-center`：只使用已知标签，在 rejection embedding 上施加 batch center compactness 损失。

这两个损失都没有把 mixed discovery pool 的伪标签当作真值，因此用于检查“已知类几何质量不足”是否是主要原因。两种方法均完成 seed=42/43 的 paired pilot。SupCon 在 seed=42 的 AUROC 从 `0.6474` 提高到 `0.7317`，但 seed=43 从 `0.7287` 降到 `0.7086`；center loss 在 seed=42 从 `0.6474` 提高到 `0.6757`，但 seed=43 从 `0.7287` 降到 `0.6894`。因此两者都没有跨 seed 稳定改善，暂时只保留为消融，不改变默认配置。

同一十 epoch treatment checkpoint 的固定评分器审计也已完成：diagonal Mahalanobis 是四个评分器中最好的，AUROC `0.6924`、FPR95 `0.7820`、unknown rejection `9.77%`；classwise Mahalanobis AUROC `0.5997`，normalized classwise 版本 AUROC `0.6745`。评分器替换不能把 unknown rejection 从低水平提升起来，说明当前主要瓶颈仍在表征学习，而不是阈值或 classwise 标准化。

完整数据和结论见 `analysis/rejection_geometry_and_score_audit_s42_s43_20261007.md`。下一步应停止继续堆叠 score/threshold 或仅靠 known-only compactness，转向能在表示学习阶段提供可靠未知结构的方案：稳定的 mixed-pool target/refresh、或协议明确的外部 OOD 监督，并继续报告 feature-overlap、AUROC、FPR95、OSCR、known acceptance 和 unknown rejection。

## 2026-10-07: rejection-logit detector ablation

本轮先补齐了两个 opt-in rejector feature mode：`rejection_logit_augmented` 和 `rejection_support_logit_augmented`。它们把独立 rejection head 的 logits、softmax entropy、最大概率和 top-1/top-2 概率差纳入 detector；支持版另外加入 known-support score。由于训练时 rejection head 已接受外部 CIFAR-10 OOD 的 uniform-logit OE，原本 detector 没有直接使用这一路 logits。

代码验证通过：`python -m compileall -q train.py novel_discovery`，`python -m pytest -q` 为 `188 passed`，`git diff --check` 通过。新增 `rejection_support_augmented` 作为严格匹配的 post-hoc 对照：它与 `rejection_support_logit_augmented` 使用相同的 rejection embedding、主分类统计和 known-support score，唯一差异是是否追加 rejection logits 及其统计量。

实验目的：检查 rejection logits 是否包含超出 rejection embedding、主分类统计与 support score 的可泛化未知信息。变量仅为 rejector feature mode，不重新训练 student。固定项为 CIFAR-100 semantic-isolated 60/40、每 seed 原有 student checkpoint、1200/300/1000 train/val/test、5400 mixed pool（known prior 0.2）、linear `nu_corrected` nnPU、MC=4 和 validation-only 95% known-coverage calibration；聚类关闭。seed=42/43 checkpoint 使用 feature-margin OE，seed=44 使用 feature-margin + uniform OE，因此结论是每个既定 checkpoint 内的配对检测器消融，不把 seed 间差异归因于单一训练方法。

| Seed | Rejector features | AUROC | FPR95 | OSCR | Known acceptance | Unknown rejection |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 42 | rejection embedding + support | 0.7312 | 0.7571 | 0.1121 | 96.51% | 14.29% |
| 42 | same + rejection logits | 0.7332 | 0.7621 | 0.1114 | 95.34% | 15.54% |
| 43 | rejection embedding + support | 0.7101 | 0.7651 | 0.1193 | 95.30% | 10.89% |
| 43 | same + rejection logits | 0.7047 | 0.7869 | 0.1186 | 96.48% | 9.16% |
| 44 | rejection embedding + support | 0.7150 | 0.7484 | 0.1737 | 95.70% | 11.83% |
| 44 | same + rejection logits | 0.7132 | 0.7691 | 0.1729 | 94.43% | 14.25% |

结论：增加 rejection logits 没有跨 seed 稳定改善。seed=42/44 的 unknown rejection 有所提高，但伴随 known acceptance、FPR95 或 OSCR 的退化；seed=43 的主要指标整体变差。该后处理方向不提升为默认方法，也不支持“只要把 logits 喂给 detector 就能解决重叠”的判断。较早把新模式与旧 `support_augmented` 直接比较的 exploratory runs 同时改变了底层 embedding，属于混杂比较，不用于证明 logits 的独立贡献。

因此当前更重要的问题不是继续堆叠 rejection score，而是验证 rejection head 学到的 logits 对未知类别是否有稳定语义信息，以及训练监督是否足以让 semantic-near unknown 离开已知区域。下一步优先在固定训练 checkpoint 上分析 rejection logits/embedding 的 known-vs-unknown 分布、按语义相近类别分层的误接收率与相关性；若 logits 与 rejection embedding 高度冗余或只在少数 seed 有效，就停止该支路的特征堆叠，回到训练阶段设计有真实未知结构且不污染验证/测试的监督或 mixed-pool 目标。完整实验记录见 `analysis/rejection_logits_detector_ablation_20261007.md`。

## 2026-10-07: full-data rejection uniform-OE recheck

为判断之前的短训练/限量数据是否低估 rejection uniform-OE，先在
semantic-isolated CIFAR-100 60/40、完整数据、ResNet-34/18、5 epochs 上完成 seed=42
配对实验，再固定数据划分 seed=42，将 student 训练随机种子扩展到 43、44。三组共用
同一教师；每个 seed 内结构化比较训练配置确认，唯一算法参数差异是
`alpha_outlier_rejection_uniform: 0 -> 0.05`，rejection feature-margin OE 保持为
`0.05`。新增项在外部 CIFAR-10 样本的 rejection logits 上最小化到均匀类别分布的
交叉熵，属于 Outlier Exposure 思路在独立拒绝头上的应用。

检测端使用完全相同的完整数据协议、5400 mixed pool（known prior=0.2）、linear
`nu_corrected` nnPU、`rejection_support_augmented`、MC=4、validation-only 95%
known-coverage 校准，并关闭聚类；仅替换学生 checkpoint。

| Model seed | Arm | Known accuracy | AUROC | FPR95 | OSCR | Known acceptance | Unknown rejection |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | margin only | 0.3965 | 0.7485 | 0.6780 | 0.3392 | 95.00% | 17.15% |
| 42 | margin + uniform OE | 0.4433 | 0.7623 | 0.6323 | 0.3790 | 94.42% | 20.10% |
| 43 | margin only | 0.3905 | 0.7703 | 0.6158 | 0.3402 | 94.92% | 19.50% |
| 43 | margin + uniform OE | 0.4303 | 0.7698 | 0.6010 | 0.3742 | 94.58% | 19.13% |
| 44 | margin only | 0.4855 | 0.7808 | 0.5968 | 0.4216 | 94.38% | 19.93% |
| 44 | margin + uniform OE | 0.4307 | 0.7743 | 0.6277 | 0.3720 | 94.72% | 20.33% |

三 seed 配对差值（treatment 减 control）的均值为：AUROC `+0.0023`、FPR95
`-0.0099`、OSCR `+0.0081`、known accuracy `+0.0106`、known acceptance `-0.19` 个
百分点、unknown rejection `+0.99` 个百分点。seed=42 上未知误接收由 3314/4000 降到
3196/4000；按 40 个未知原始类别做的事后描述中，27 类接受率下降、2 类不变、11 类
上升。这一逐类分析只针对 seed=42，用于解释错误，不用于调参。

总体结论从 seed=42 的“有希望信号”更新为“三 seed 效果混合且不稳定”：seed=43 的
unknown rejection 下降，seed=44 的 AUROC、FPR95、OSCR 和 known accuracy 变差；三 seed
平均 AUROC 仅增加 `0.0023`、unknown rejection 仅增加 `0.99` 个百分点，不能认为方法
稳定有效或核心问题已解决。unknown rejection 仍约 19%--20%。因此 uniform OE 继续保持
opt-in 消融，不升为默认训练配置。完整结果见
`analysis/rejection_uniform_oe_full_data_s42_20261007.md`。

校准阈值未使用测试标签，但同一验证集既用于挑选最佳 checkpoint，也用于阈值校准，
两者并不独立。下一步先划出独立 calibration 子集、固定模型选择规则，再检查不同 seed
下 known/unknown 特征与分数分布是否一致变化；只有训练期诊断出现稳定趋势，才值得预先
设定 OE 权重做下一轮对照。不要根据测试结果选择权重或继续做阈值调整。
## 2026-10-11: rejection branch audit and balanced detector fusion

本轮先纠正了一个实验归因风险：之前的 rejection 分支 baseline 与 treatment
使用了不同 student checkpoint，不能把差异归因于 rejection 分支。重新控制
teacher、student 训练协议、mixed pool、nnPU rejector、`rejection_support_augmented`
和 95% known-coverage 校准后，只增加 `alpha_rejection_known_ce=1.0` 的处理组为
AUROC `0.7626`、FPR95 `0.6417`、OSCR `0.3351`、unknown rejection `17.23%`，低于
baseline 的 `0.7652/0.6472/0.3552/17.70%`。再加入
`alpha_rejection_supcon=0.1` 后为 `0.7496/0.6235/0.3253/16.15%`，同样没有改善。
两项损失在训练日志中均非零，因此不是参数未接入；当前不继续叠加 rejection
分支的 CE/SupCon。

随后审计发现，之前所谓的“representation-only”对照命令虽然改变了
`rejector_feature_mode`，但仍使用 `score_mode=entropy_proto`；rejector 分数没有参与
最终检测，因此那组 `0.7700/0.6332/0.3570` 结果不能归因于 balanced 特征，也不能作为
有效的算法对照。代码现在会拒绝这种“配置了非默认 rejector 特征、但最终分数完全不用
rejector”的静默错误；同时修复了 `skip_clustering` 时中间 rejector/support 分数被写成
全零的问题。

在真正使用 `score_mode=feature_rejector`、同一 seed=43 checkpoint 和同一 mixed-pool
协议下重新对照：

| rejector 特征 | AUROC | FPR95 | OSCR | known acceptance | unknown rejection |
|---|---:|---:|---:|---:|---:|
| `rejection_support_augmented` | 0.7509 | 0.6557 | 0.3151 | 94.58% | 16.43% |
| `rejection_balanced_support_augmented` | 0.7519 | 0.6512 | 0.3161 | 95.30% | 15.03% |
| balanced - support | +0.0010 | -0.0045 | +0.0011 | +0.72pp | -1.40pp |

balanced 的排序指标只有很小改善，而且固定 95% known-coverage operating point 的未知
拒绝率下降；因此它暂不升级为默认方案，只保留为轻量 detector ablation。当前结论仍是
已知/未知表征重叠没有被解决，后续应转向语义相近未知类别的分层误差与训练表征审计，
而不是继续堆叠特征拼接或阈值调节。

注意：一次较早的 SupCon 检测命令漏写 `--threshold-policy known_coverage`，实际使用
了默认 global policy；该结果不用于因果结论。完整记录见
`analysis/rejection_branch_audit_and_balanced_fusion_20261011.md`。

## 2026-10-11：seed-44 分层 known 采样复核与类别级误差审计

在 seed=44 上重新进行了严格对照。两组使用同一个 student checkpoint，
semantic-isolated CIFAR-100 60/40、5400 样本 mixed pool、known prior=0.2、
linear `nu_corrected` nnPU、MC=4、验证集 95% known-coverage 校准和关闭聚类
均保持不变；唯一变量是 rejector 拟合 known 支持样本是否按类别分层采样。
这次明确使用 `score_mode=feature_rejector`，因此 rejector 分数确实参与了检测。

| known 支持采样 | AUROC | FPR95 | OSCR | Known acceptance | Unknown rejection |
|---|---:|---:|---:|---:|---:|
| uniform | 0.7681 | 0.6137 | 0.3859 | 94.22% | 22.03% |
| class-stratified | 0.7700 | 0.6115 | 0.3837 | 94.58% | 20.25% |

seed=43 的复核也呈现相同趋势：分层采样只能带来极小排序改善，工作点未知
拒绝率反而下降。因此该选项不设为默认方法，只保留为 ablation。类别级事后
分析显示误接收并非集中在单一未知类别：uniform 支持下多个未知类别的误接收率
达到 0.87--0.97；分层采样对不同类别的影响方向相反，最大改善约 10 个百分点，
最大退化约 14 个百分点，说明它没有形成稳定的语义分离边界。

本轮进一步确认：当前核心问题仍是训练得到的已知/未知表征重叠，不能继续依靠
rejector 特征拼接、采样微调或阈值搜索解决。下一步应回到训练阶段，优先检查并
改进两点：一是提高已知类闭集表征质量（当前审计 checkpoint 的 known 分类准确率
仍偏低），二是对 mixed pool 使用不把伪标签直接当真值的稳定 teacher/EMA 目标、
周期性刷新和类别均衡约束，避免 rejector 只学习当前错误分数。新增的逐类别报告为
`analysis/classwise_rejection_stratified_s44_20261011.json`，完整记录见
`analysis/rejection_branch_audit_and_balanced_fusion_20261011.md`。

## 2026-10-11: mixed-pool PU boundary pilot

The current code now includes an opt-in `PU boundary` loss for mixed discovery
pools. The historical boundary loss treated the whole pool as pure unknown;
the new mode subtracts the estimated known contribution using the configured
known prior and uses detached class-centroid/prototype support statistics.
This directly targets feature overlap while avoiding hard unknown labels for
the mixed pool. It is enabled with `--alpha-discovery-boundary 0.05`
`--discovery-boundary-mode pu`; the default remains unchanged.

The controlled semantic-isolated CIFAR-100 pilot used the same teacher,
pretrained ResNet-18 student, 1200/300/1000 limits, 2 epochs, matched
400-sample mixed pool, known prior 0.2, `normalized_entropy_proto`, MC=4 and
validation-only 95% known-coverage calibration. Only the PU boundary term
changed:

| Seed | Arm | AUROC | FPR95 | OSCR | Known acceptance | Unknown rejection | KS |
|---:|---|---:|---:|---:|---:|---:|---:|
| 42 | baseline -> PU boundary | 0.6420 -> 0.6581 | 0.8436 -> 0.8802 | 0.1722 -> 0.1963 | 93.51% -> 95.67% | 10.53% -> 9.27% | 0.2667 -> 0.2801 |
| 43 | baseline -> PU boundary | 0.5886 -> 0.6251 | 0.9161 -> 0.8725 | 0.1861 -> 0.1904 | 96.14% -> 92.11% | 5.20% -> 10.89% | 0.1714 -> 0.2232 |
| 44 | baseline -> PU boundary | 0.5975 -> 0.6000 | 0.8774 -> 0.8519 | 0.1501 -> 0.1484 | 92.04% -> 94.27% | 13.98% -> 10.22% | 0.1835 -> 0.1548 |
| 3-seed mean | baseline -> PU boundary | 0.6094 -> 0.6277 | 0.8790 -> 0.8682 | 0.1695 -> 0.1784 | 93.90% -> 94.02% | 9.90% -> 10.13% | 0.2072 -> 0.2194 |

This is a small positive ranking signal, not a solution: the mean unknown
rejection gain is only 0.23 percentage points and seed variation remains.
Keep the method as an ablation, do not make it default, and do not stack more
losses before a full-data, longer-budget confirmation. Detailed commands and
limitations are in `analysis/pu_boundary_pilot_20261011.md`.

On the same seed-42 protocol, replacing `hard_nnpu` with `soft_nnpu` at
softness `0.05` gave AUROC `0.6457`, FPR95 `0.8552`, OSCR `0.1961`, known
acceptance `93.84%`, unknown rejection `14.54%`, and KS `0.2235`. The hard
variant gave `0.6581/0.8802/0.1963/95.67%/9.27%/0.2801`. Soft-PU is therefore
more aggressive but worse for ranking, feature separation, and known
acceptance; hard-PU remains the preferred optional variant.

## Full-data PU boundary confirmation (2026-10-11)

The new mixed-pool PU boundary loss was checked with a matched full-data
experiment. Both arms used semantic-isolated CIFAR-100 60/40, seed 42, the
same pretrained ResNet-34 teacher and ResNet-18 student, all training data,
five student epochs, a matched mixed discovery pool of 5400 samples, known
prior 0.2, the same uncertainty nnPU term, and validation-only 95% known
coverage. The only intended training difference was the PU boundary term:
weight 0 for baseline versus weight 0.05, `mode=pu`, `hard_nnpu`, margin
0.2, and prototype weight 0.5 for treatment.

| Metric | Baseline | PU boundary | Difference |
|---|---:|---:|---:|
| AUROC | 0.6993 | 0.7059 | +0.0066 |
| AUPR | 0.5666 | 0.5761 | +0.0095 |
| FPR95 | 0.8023 | 0.7715 | -0.0308 |
| OSCR | 0.3840 | 0.3808 | -0.0031 |
| Known acceptance | 94.43% | 94.95% | +0.52 pp |
| Unknown rejection | 13.58% | 14.43% | +0.85 pp |
| Score KS distance | 0.3079 | 0.3043 | -0.0036 |

The result is a small positive signal for ranking and the selected operating
point, but it does not reduce global score overlap and still accepts 3423 of
4000 unknown test samples. PU boundary therefore remains an optional ablation,
not the main solution. Further work should prioritize direct feature-space
separation, calibrated rejection modeling, and semantic split difficulty
audits instead of repeatedly tuning this boundary loss. Full reports are in
`runs/pu_boundary_full_s42_baseline_discover/discovery_report.json` and
`runs/pu_boundary_full_s42_treatment_discover/discovery_report.json`.
### Same-checkpoint detector audit

The same full-data baseline and PU-boundary checkpoints were also evaluated
with the existing class-wise kNN support detector (`normalized_entropy_min_class_knn`,
feature bank from known training data, `k=10`, MC=4). The kNN score was more
informative than the prototype score, and the boundary model improved ranking
and score KS, but not the fixed-coverage unknown-rejection rate:

| Metric | Baseline + kNN | PU boundary + kNN | Difference |
|---|---:|---:|---:|
| AUROC | 0.7053 | 0.7185 | +0.0132 |
| FPR95 | 0.7743 | 0.7473 | -0.0270 |
| OSCR | 0.3857 | 0.3838 | -0.0019 |
| Known acceptance | 94.52% | 95.25% | +0.73 pp |
| Unknown rejection | 14.05% | 13.53% | -0.53 pp |
| Score KS distance | 0.3190 | 0.3339 | +0.0149 |

This confirms that local known-support geometry is useful for detection, but
does not by itself prove that the student embedding is separated. The next
training comparison therefore returns to semantic distance-consensus weighting
inside mixed-pool nnPU, which directly addresses known-sample contamination.

## 2026-10-11 follow-up: training budget is not the main fix

The completed seed-123 5-vs-10 epoch comparison shows that longer training
improves closed-set known accuracy (`46.58% -> 52.13%`) and OSCR
(`0.3914 -> 0.4358`), but does not improve open-set score ranking: AUROC
`0.7180 -> 0.7156`, AUPR `0.5938 -> 0.5824`, FPR95
`0.7635 -> 0.7685`, and unknown rejection at the validation-calibrated
operating point `13.53% -> 13.60%`. Known acceptance also falls slightly
(`95.92% -> 95.07%`). Thus this is a known-class learning gain, not a solution
to known/unknown overlap.

A paired, stratified bootstrap over the same test examples (2,000 replicates)
estimated the AUROC change as `-0.00233`, 95% interval `[-0.01126, 0.00673]`.
The interval includes zero; this single fixed split does not establish a
reliable AUROC difference. The result is conditional on the split/checkpoints
and is not multi-seed uncertainty. A 20-epoch extension was stopped before
checkpoint creation because each full-data epoch takes about two minutes and
the 5-vs-10 comparison gives little reason to expect longer training alone to
fix rejection. The interrupted attempt is not a result.

The per-class retrospective audit already shows false accepts spread across
many unknown classes and several known predicted-class sinks; it does not
support solving the issue with one class-specific threshold. A follow-up kNN
audit on the same seed-123 checkpoints exactly reconstructed the supervised
known training subset (21,600 samples; 1,080 known samples were reserved
unlabeled in the matched 5,400-sample discovery pool), used it as a
normalized-embedding bank (`k=10`), and reused the existing validation
thresholds. Unknown false accepts were closer to known training support than
rejected unknowns (nearest cosine distance `0.0846` vs `0.1267` at 5 epochs;
`0.0936` vs `0.1367` at 10 epochs), and their top-10 predicted-class neighbor
purity was `33.3%` / `39.6%`, compared with `11.7%` / `13.3%` for rejected
unknowns. This indicates both local feature absorption and acceptance of
weak-support examples; it does not show that one threshold or one class is the
whole cause. In particular, pickup truck (class 58) is 98% falsely accepted
in both runs, but its nearest known training class differs from the most
frequent classifier prediction, so local geometry and classifier decisions
are not interchangeable.

The next step is to create a genuinely disjoint open-validation subset from
the CIFAR-100 training partition (`--open-val-ratio > 0`) and retrain under
that protocol, because the existing checkpoints did not reserve such a subset.
Only then should a hybrid detector score be selected on open-validation and
evaluated once on untouched test data. Do not tune the fusion weight on the
test results. If ranking and known-coverage operating points do not improve
together, do not turn the diagnostic into a training loss. Keep test labels
strictly post-hoc and do not tune per-class thresholds from the test class
breakdown.
Full protocol and class-level evidence are in
[`analysis/error_neighborhood_audit_s123_20261011.md`](analysis/error_neighborhood_audit_s123_20261011.md)
and [`analysis/error_neighborhoods_s123_20261011.json`](analysis/error_neighborhoods_s123_20261011.json).
# 2026-10-11 严格配对消融审计：feature KD 与 prototype loss

本轮完成了一个严格的一因素对照，用于确认“关闭 feature KD 和 prototype loss 后未知检测变好”的结论是否可靠。实验固定 CIFAR-100 semantic-isolated 60/40、seed=123、预训练 ResNet-34/18、完整数据、5 epochs、matched mixed pool=5400、known prior=0.2、MC=4、`normalized_entropy_min_class_knn`（k=10）检测器、仅用 known validation 校准到 95% known coverage，并跳过聚类。唯一改变的是训练端 `alpha_feat_kd/alpha_proto`：主线为 `0.1/0.1`，消融为 `0/0`。

结果如下：主线 AUROC/FPR95/OSCR/known acceptance/unknown rejection/known accuracy 为 `0.7273/0.7455/0.3950/95.43%/13.63%/46.58%`；关闭两项损失后为 `0.7261/0.7327/0.3955/95.47%/14.70%/46.63%`。消融的 FPR95 和未知拒绝率小幅改善，但 AUROC 略降、OSCR 基本不变，不能认定这两项损失已经解决核心问题，也不足以支持直接删除默认损失。特征几何审计显示，关闭损失后最近已知训练样本距离的 unknownness AUROC 从 `0.7203` 到 `0.7250`，直方图重叠从 `0.6678` 到 `0.6545`，但该局部几何改善没有稳定转化为最终检测收益。

因此当前结论更新为：`feature KD + prototype loss` 不是核心瓶颈的可靠解决方案，但也没有证据证明应立即删除。后续停止盲目微调这两个权重，优先设计能够跨 seed 改善已知支持边界的表征学习或独立拒绝表征，并继续使用完全相同的检测协议复核。完整记录见 [`analysis/strict_feature_proto_ablation_s123_20261011.md`](analysis/strict_feature_proto_ablation_s123_20261011.md)，原始几何数据见 [`analysis/feature_geometry_strict_pair_s123_20261011.json`](analysis/feature_geometry_strict_pair_s123_20261011.json)。

## 2026-10-11 update: stricter ablation audit and CIFAR preprocessing pilot

This round focused on the same core problem: known and unknown features/scores
still overlap heavily, so the unknown rejection rate remains low. The first
change is methodological: scripts/audit_paired_runs.py now compares two saved
training configs and lists every non-ignored difference. It caught that an
older seed-42 feature-KD/prototype ablation was not strict, because many
discovery-loss and default fields differed. Future ablations should run this
audit before being interpreted.

After retraining a strict seed-42 pair, the only differences were
alpha_feat_kd=0.1 to 0.0 and alpha_proto=0.1 to 0.0. With the same
semantic-isolated CIFAR-100 60/40 split, full data, 5 epochs, matched mixed
pool, normalized_entropy_min_class_knn, k=10, MC=4, validation-only 95%
known coverage and clustering skipped, the result was:

| Variant | AUROC | FPR95 | OSCR | known acc | known accept | unknown reject |
|---|---:|---:|---:|---:|---:|---:|
| feature KD + prototype | 0.6939 | 0.7622 | 0.3447 | 41.37% | 95.22% | 11.75% |
| both disabled | 0.6829 | 0.7680 | 0.3214 | 38.43% | 94.92% | 10.83% |

Conclusion: feature KD and prototype loss should stay in the current recipe,
but they are supporting terms rather than a solution to the overlap problem.
Do not spend more time blindly tuning their small weights. Details are in
analysis/strict_feature_proto_ablation_s42_20261011.md.

The second change adds an opt-in preprocessing switch:
--transform-profile imagenet keeps historical behavior, while
--transform-profile cifar uses CIFAR-100 mean/std and CIFAR-style
resize/crop/flip transforms. This matters because CIFAR-100 images are small,
and weak known-class representation can make unknown samples easier to absorb
into known classes. The default remains imagenet for compatibility.

A first quick check with a CIFAR-profile student and an old ImageNet-profile
teacher was rejected as a KD protocol mismatch. A stricter short paired pilot
then trained matching teachers and students for each profile, using the same
seed, split, 1,200/300 train/validation limit, 2 teacher epochs, 2 student
epochs, and full 10,000-image open test evaluation:

| Profile | teacher acc | student acc | AUROC | FPR95 | OSCR | known accept | unknown reject | score KS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ImageNet profile | 13.67% | 20.70% | 0.6062 | 0.8875 | 0.1521 | 95.27% | 7.98% | 0.1617 |
| CIFAR profile | 18.00% | 27.68% | 0.6502 | 0.8528 | 0.2253 | 94.42% | 10.23% | 0.2389 |

Conclusion: CIFAR-style preprocessing is a promising new direction because it
improves known accuracy, AUROC, FPR95, OSCR, unknown rejection and score KS in
a matched short pilot, although known acceptance drops slightly. It should be
rechecked with longer/full training and matching teachers before becoming the
recommended CIFAR-100 protocol. Details are in
analysis/cifar_transform_profile_pilot_s42_20261011.md.

## 2026-10-11 update: full CIFAR preprocessing recheck

The short CIFAR preprocessing pilot was followed by a full seed-42 recheck.
This is now the most important result from this round. The comparison uses the
same semantic-isolated CIFAR-100 60/40 split, pretrained ResNet-34/ResNet-18,
5 student epochs, matched mixed pool of 5,400 samples, feature KD + prototype
loss, the same normalized_entropy_min_class_knn detector, k=10, MC=4,
validation-only 95% known coverage and clustering skipped. The CIFAR-profile
arm retrains its own teacher, so KD is not affected by input-normalization
mismatch.

| Profile | teacher val acc | student val acc | test known acc | AUROC | FPR95 | OSCR | known accept | unknown reject | score KS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ImageNet profile | 43.87% | 40.80% | 41.37% | 0.6939 | 0.7622 | 0.3447 | 95.22% | 11.75% | 0.2893 |
| CIFAR profile | 57.33% | 56.30% | 56.65% | 0.7710 | 0.6547 | 0.4934 | 95.08% | 19.35% | 0.4173 |

Conclusion: this is a real direction change. The current bottleneck is not only
which open-set loss is used; the CIFAR-100 input/data protocol was weakening
the representation. CIFAR-style preprocessing substantially improves known
accuracy and known/unknown score separation while keeping known acceptance
almost unchanged. It still does not solve the task, because unknown rejection
is only 19.35%, but it is much more effective than the recent small loss
tweaks. The next priority should be multi-seed CIFAR-profile rechecks, not
adding another new loss immediately. Full record:
analysis/cifar_transform_profile_full_s42_20261011.md.

## 2026-10-11 update: strict seed-123 CIFAR preprocessing confirmation

After the seed-42 full recheck, we ran a stricter seed-123 comparison to avoid
mixing preprocessing effects with discovery-pool or PU-loss differences. The
student training config audit reports only one substantive difference:
`transform_profile: imagenet -> cifar`. The discovery config audit differs
only in checkpoint/output paths and `transform_profile`. This makes the result
much cleaner than several earlier historical comparisons.

Protocol: CIFAR-100 semantic-isolated 60/40, seed 123, full data, pretrained
ResNet-34 teacher / ResNet-18 student, 5 epochs, matched discovery pool 5400,
feature KD + prototype loss kept on, PU discovery losses disabled, same
`normalized_entropy_min_class_knn` detector with k=10, MC=4, validation-only
95% known coverage, clustering skipped.

| Profile | teacher val acc | student val acc | test known acc | AUROC | AUPR | FPR95 | OSCR | known accept | unknown reject | score KS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ImageNet profile | 42.00% | 42.00% | 42.37% | 0.6789 | 0.5412 | 0.7643 | 0.3511 | 95.35% | 10.73% | 0.2578 |
| CIFAR profile | 58.70% | 54.83% | 54.53% | 0.7550 | 0.6314 | 0.6793 | 0.4726 | 95.20% | 16.08% | 0.3972 |

Conclusion: CIFAR-style preprocessing is now a validated high-value direction,
not just another small detector tweak. It improves known-class representation,
AUROC/AUPR/FPR95/OSCR, unknown rejection, score KS, and score-gap diagnostics
while keeping known acceptance near 95%. The core problem is still not solved:
even the better profile rejects only about 16% of unknown samples at this
operating point. But the result shows that part of the known/unknown overlap
came from a weak CIFAR-100 input protocol.

Code update: `--transform-profile` now supports `auto` and uses it by default.
For CIFAR-100, `auto` resolves to `cifar`; for other datasets it resolves to
`imagenet`. Historical runs remain reproducible by explicitly passing
`--transform-profile imagenet`. `inspect_data` now prints both the requested
and resolved transform profile so group members can see which protocol is
actually active.

Next direction: use the CIFAR profile as the recommended CIFAR-100 protocol and
re-evaluate the most promising training-side methods under this stronger
representation baseline. Avoid continuing to tune thresholds or score fusions
on the older ImageNet-profile CIFAR runs. Full record:
analysis/cifar_transform_profile_strict_s123_20261011.md.

## 2026-10-11 update: CIFAR profile plus audited mixed-pool nnPU

After validating CIFAR-style preprocessing, we rechecked whether the audited
mixed-pool uncertainty nnPU objective still adds value on top of that stronger
representation baseline. This experiment directly targets the current core
problem: known/unknown scores still overlap, and unknown rejection remains low.

The comparison fixes CIFAR-100 semantic-isolated 60/40, seed 123, CIFAR
preprocessing, the same CIFAR-profile ResNet-34 teacher, pretrained ResNet-18
student, 5 epochs, the same `normalized_entropy_min_class_knn` detector with
k=10, MC=4, validation-only 95% known coverage, and clustering skipped. The
treatment changes the student training protocol by enabling
`alpha_discovery_uncertainty_pu=0.1` and using a matched mixed discovery pool
with known prior 0.2. The discover config audit confirms the detector settings
are unchanged; only the student checkpoint/output path changes.

| Student | val known acc | test known acc | AUROC | AUPR | FPR95 | OSCR | known accept | unknown reject | score KS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CIFAR profile baseline | 54.83% | 54.53% | 0.7550 | 0.6314 | 0.6793 | 0.4726 | 95.20% | 16.08% | 0.3972 |
| CIFAR profile + nnPU | 59.03% | 60.73% | 0.7933 | 0.6701 | 0.6088 | 0.5349 | 95.68% | 19.78% | 0.4547 |

This is a meaningful positive result. The gain is not just a threshold effect:
known accuracy, AUROC, AUPR, FPR95, OSCR, unknown rejection, score KS, and
overlap diagnostics all improve together. The mean unknown-minus-known score
gap improves from 1.7302 to 2.1143, and the unknown-below-known-q95 overlap
drops from 0.8303 to 0.7805.

Limitation: the task is still not solved. Even after this improvement, only
about 19.78% of unknown samples are rejected at the 95% known-coverage operating
point. The next step is not to tune thresholds on the test set; it is to repeat
this exact comparison on more seeds. If the gain repeats, CIFAR profile +
audited mixed-pool nnPU should become the recommended CIFAR-100 recipe, and
future feature-margin or semantic-weight variants should be tested as single
changes on top of it. Full record:
analysis/cifar_profile_nnpu_s123_20261011.md.

## 2026-10-11 update: PU class-boundary loss recheck

We tested the existing class-conditional prototype/local-centroid boundary
loss in its mixed-pool PU-corrected form. The strict baseline was CIFAR-style
preprocessing plus audited mixed-pool uncertainty nnPU (`alpha=0.1`) on the
semantic-isolated CIFAR-100 60/40 split with seed 42. The treatment changed
only `alpha_discovery_boundary=0.1` and `discovery_boundary_mode=pu`; all
training, detector, and validation-only 95% known-coverage settings were held
fixed.

| Variant | AUROC | FPR95 | OSCR | known acc | known accept | unknown reject | score KS |
|---|---:|---:|---:|---:|---:|---:|---:|
| CIFAR + nnPU | 0.7906 | 0.6285 | 0.5536 | 63.08% | 94.80% | 23.00% | 0.4554 |
| + PU boundary | 0.7829 | 0.6570 | 0.5387 | 61.65% | 94.42% | 23.30% | 0.4412 |

The boundary term is confirmed to be active, but it does not improve the
distribution-overlap problem: most ranking and separation metrics decline,
while unknown rejection rises only 0.30 percentage points. It is not part of
the recommended recipe. Full details are in
`analysis/cifar_profile_boundary_pu_s42_20261011.md`.

The current main recipe remains CIFAR preprocessing plus unweighted audited
mixed-pool nnPU at `alpha=0.1`. Angular margin has now been tested and is not
enabled in the main recipe; the next controlled experiment changes only the
pretrained encoder fine-tuning scale, with threshold tuning and score fusion
unchanged.

## 2026-10-12 update: disjoint-calibration replication of encoder LR scale

The encoder-learning-rate result was rechecked with a stricter validation
protocol. On CIFAR-100 semantic-isolated 60/40, seed 44, the known validation
set was split into a model-selection subset and a separate threshold-calibration
subset (`--calibration-ratio 0.25`). The same pretrained teacher, matched mixed
pool, audited nnPU/KD/prototype settings, detector, and 95% known-coverage rule
were used for both students. Only `encoder_lr_scale` changed.

| Variant | AUROC | AUPR | FPR95 | OSCR | known acc | known accept | unknown reject | score KS | overlap unknown below known q95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| scale 1.0 | 0.7738 | 0.6620 | 0.6870 | 0.5087 | 58.55% | 95.18% | 21.40% | 0.4147 | 0.7793 |
| scale 0.1 | 0.8089 | 0.7037 | 0.5888 | 0.5217 | 58.10% | 93.88% | 30.50% | 0.4807 | 0.7385 |

This replicates the positive direction: the continuous score ranking and score
distribution separation improve together, so the gain is not only threshold
tuning. However, 69.5% of unknown test samples are still accepted, and known
acceptance is slightly below 95% on the test distribution. Therefore
`encoder_lr_scale=0.1` is a stronger training baseline, not a solution to the
core overlap problem. Smaller uniform scales and the tested layer-wise decay
remain unpromising. The full protocol and artifacts are recorded in
[`analysis/cifar_profile_encoder_lr01_disjoint_calibration_s44_20261012.md`](analysis/cifar_profile_encoder_lr01_disjoint_calibration_s44_20261012.md).

The reproducible command sequence is in
[`scripts/run_encoder_lr_disjoint_calibration_s44.ps1`](scripts/run_encoder_lr_disjoint_calibration_s44.ps1).
The next method should act on the training-time representation/unknown signal,
use this same disjoint-calibration protocol, and change one algorithmic factor
at a time. Post-hoc threshold tuning, score fusion, and previously negative
independent-rejection-branch losses are not the next priority.

### Seed-123 strict replication: score-separation direction repeats, rejection gain does not

An earlier seed-123 LR comparison was confounded: its arms also changed the
mixed-vs-novel-only discovery pool and nnPU/prior settings, so it is excluded.
We reran seed 123 with the same teacher, full-data CIFAR-100
semantic-isolated protocol, five epochs, mixed pool size 5,400/prior 0.2,
nnPU/KD/loss settings, min-class kNN detector, and a disjoint 728-sample
known-validation threshold set; only encoder LR scale differed.

| LR scale | AUROC | AUPR | FPR95 | OSCR | Known accuracy | Test known accept | Unknown reject | KS | Unknown below known q95 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 0.7945 | 0.6871 | 0.6403 | 0.5331 | 60.35% | 94.58% | 25.18% | 0.4590 | 76.35% |
| 0.1 | **0.8191** | **0.7255** | **0.5797** | **0.5602** | **62.20%** | 95.85% | 25.10% | **0.5000** | **70.30%** |

The second seed replicates better ranking and score separation, and known
accuracy also rises; however, unknown rejection at the validation-calibrated
operating point is unchanged. Together with seed 44, this makes 0.1 a
promising working baseline, not a proven solution: continuous geometry gains
are more reproducible than thresholded rejection gains, and most unknowns are
still accepted. Next, hold LR scale 0.1 fixed and test one training-time
geometry intervention using the same disjoint calibration protocol; report
known acceptance/classification and score-tail overlap alongside AUROC. Full
protocol, artifacts, and the excluded confounded comparison are in
[`analysis/encoder_lr_scale_s123_disjoint_calibration_20261012.md`](analysis/encoder_lr_scale_s123_disjoint_calibration_20261012.md);
the exact command is
[`scripts/run_encoder_lr_disjoint_calibration_s123.ps1`](scripts/run_encoder_lr_disjoint_calibration_s123.ps1).

## 2026-10-11 update: angular-margin recheck

We also tested an ArcFace-style known-class angular margin on top of the strict
CIFAR + nnPU baseline. Only `alpha_angular=0.05` was enabled (margin `0.2`,
scale `16`); the data split, teacher, mixed pool, nnPU coefficient, detector,
and validation-only threshold rule were fixed.

| Variant | AUROC | FPR95 | OSCR | known acc | known accept | unknown reject | score KS |
|---|---:|---:|---:|---:|---:|---:|---:|
| CIFAR + nnPU | 0.7906 | 0.6285 | 0.5536 | 63.08% | 94.80% | 23.00% | 0.4554 |
| + angular margin | 0.7806 | 0.6518 | 0.5424 | 61.95% | 93.92% | 25.13% | 0.4347 |

The rejection-rate increase is accompanied by lower AUROC, AUPR, OSCR, known
accuracy, known acceptance, and score separation. It is therefore not a valid
core improvement and is not enabled in the main recipe. Details are in
`analysis/cifar_profile_angular_margin_s42_20261011.md`.

## 2026-10-11 update: preserving pretrained encoder features

The next controlled test changed only the student encoder learning-rate scale
from `1.0` to `0.1` on top of the CIFAR + audited mixed-pool nnPU recipe. The
motivation is to preserve pretrained visual structure that may help separate
unknowns from known support.

| Variant | AUROC | AUPR | FPR95 | OSCR | known acc | known accept | unknown reject | score KS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CIFAR + nnPU | 0.7906 | 0.6757 | 0.6285 | 0.5536 | 63.08% | 94.80% | 23.00% | 0.4554 |
| encoder LR scale 0.1 | 0.8128 | 0.7121 | 0.5712 | 0.5536 | 62.08% | 95.12% | 26.78% | 0.4837 |

The result is promising: ranking, FPR95, score KS, score gap, and fixed
known-coverage unknown rejection improve together, while known acceptance stays
near 95%. Known accuracy drops by about one percentage point and OSCR is
essentially unchanged, so this is not yet a final solution. The correct next
step is strict replication on seed 123, not immediate stacking of another
loss. Full details are in
`analysis/cifar_profile_encoder_lr01_s42_20261011.md`.

## 2026-10-12 update: prior-aware unified Sinkhorn pilot

The unified joint head concatenates 60 known classes and 40 novel prototypes.
The old Sinkhorn path assigned equal mass to all 100 outputs, which implies
60% total mass for known classes and 40% for novel classes. The matched mixed
discovery pool in this experiment has a known prior of 20% and a novel prior of
80%. A new opt-in flag, `--joint-prior-aware-assignments`, now assigns per-class
mass `[0.2/60]` to each known class and `[0.8/40]` to each novel prototype. The
legacy equal-mass behavior remains the default.

在 seed=44、3-epoch matched cluster-diagnostic 命令下，等质量分配与 20/80
先验分配结果分别为：AUROC `0.6977 -> 0.7159`，FPR95 `0.7962 -> 0.7627`，OSCR
`0.2434 -> 0.2748`，未知拒绝率 `6.45% -> 13.44%`。已知接受率
`98.41% -> 95.70%`，所以一部分收益也伴随更多已知误拒。候选 purity
`70.59% -> 64.94%`，候选未知-only ARI `0.1825 -> 0.0294`，聚类端恶化。
这是单 seed 的初步信号，未知拒绝率仍然很低，且不能据此宣称核心问题已解决。

Implementation audit caught two bugs before valid results were obtained: the
first pilot did not pass the marginal through the ordinary cross-view call
chain; the second had incorrect unweighted Sinkhorn normalization. Both outputs
are excluded. After fixing both, the matched seed-44 diagnostic run showed a
modest detection gain but worse candidate purity and candidate-only ARI, so the
option remains experimental and disabled by default. A follow-up attempt to
combine it with soft residual weighting was incompatible with the unified
assignment path and failed before producing a result; it is not an algorithm
ablation. Details and valid/invalid artifact paths are in
[`analysis/joint_prior_aware_sinkhorn_pilot_s44_20261012.md`](analysis/joint_prior_aware_sinkhorn_pilot_s44_20261012.md)
including the hypothesis, protocol, audit trail, results, and next step.
The paired pilot command is recorded in
[`scripts/run_joint_prior_aware_pilot_s44.ps1`](scripts/run_joint_prior_aware_pilot_s44.ps1).

### Seed-43 replication: prior-aware Sinkhorn did not robustly help

We repeated the equal-mass vs 20% known / 80% novel Sinkhorn comparison on
seed 43, holding the teacher, semantic-isolated split, student training,
matched mixed pool, detector, and validation-only 95%-known-coverage
calibration fixed. Only `--joint-prior-aware-assignments` changed. The
comparison is a limited 3-epoch/1200-example pilot, not a full-scale result.

| Metric | Equal mass | Prior-aware 20/80 |
|---|---:|---:|
| AUROC | 0.7491 | 0.7519 |
| FPR95 | 0.6963 | 0.6795 |
| OSCR | 0.3061 | 0.3045 |
| Known accuracy (all known) | 34.73% | 34.23% |
| Test known accept | 92.11% | 92.45% |
| Unknown reject | 27.97% | 24.50% |
| Score KS separation | 0.3789 | 0.3737 |
| Candidate purity | 70.63% | 68.75% |
| Candidate unknown-only ARI | 0.0455 | 0.0450 |

The small AUROC/AUPR gain is not accompanied by better OSCR, score
separation, unknown rejection, or candidate quality. About 81% of unknown
scores remain below the known-score 95th percentile. Together with the
seed-44 pilot (which had a mixed detector/clustering outcome), this makes
prior-aware group mass inconsistent and not suitable as the default; it is
not a solution to known/unknown overlap. Do not stack additional losses on it
yet. The
reproduction protocol, full metrics, calibration caveat, and artifact paths
are recorded in
[`analysis/joint_prior_aware_sinkhorn_pilot_s43_20261012.md`](analysis/joint_prior_aware_sinkhorn_pilot_s43_20261012.md),
with the command in
[`scripts/run_joint_prior_aware_pilot_s43.ps1`](scripts/run_joint_prior_aware_pilot_s43.ps1).

The current strongest independently replicated direction remains preserving
pretrained encoder features with a smaller encoder learning-rate scale, but
it still leaves substantial score overlap. Continue from that representation
finding and audit known/unknown separation directly; a threshold adjustment
or different Sinkhorn group prior is not enough. The core criterion remains
whether continuous ranking, fixed-coverage rejection, and distribution
separation improve together, without degrading known acceptance or candidate
purity.

### Seed-43 encoder LR scale 0.05 follow-up

Per-score diagnostics showed feature kNN distance was nearly as discriminative
as the fused detector score, while uncertainty-head scores were weak. We
therefore tested a representation-training change rather than adding another
detector score. Relative to the matched seed-43 equal-mass scale-0.1 student,
only `encoder_lr_scale` changed to 0.05.

| Metric | scale 0.1 | scale 0.05 |
|---|---:|---:|
| AUROC | 0.7491 | 0.7303 |
| FPR95 | 0.6963 | 0.6980 |
| Known accuracy (all known) | 34.73% | 30.70% |
| Test known accept | 92.11% | 96.64% |
| Unknown reject | 27.97% | 16.09% |
| Score KS | 0.3789 | 0.3579 |
| Candidate purity | 70.63% | 76.47% |
| Candidate unknown-only ARI | 0.0455 | 0.0227 |

The higher candidate purity is accompanied by a much smaller rejection set,
lower unknown rejection, worse ranking/separation, and lower known accuracy.
Scale 0.05 is not an improvement. Keep 0.1 as the better-supported working
point, not a proven optimum, and avoid blind LR sweeps. The per-score
diagnostic and full protocol/results are recorded in
[`analysis/encoder_lr_scale_s43_005_pilot_20261012.md`](analysis/encoder_lr_scale_s43_005_pilot_20261012.md)
and reproduced by
[`scripts/run_joint_encoder_lr_s43_lr005.ps1`](scripts/run_joint_encoder_lr_s43_lr005.ps1).

Taken together, prior-aware assignment and lower encoder LR do not remove the
large overlap. The next algorithmic investigation should target training-time
known/unknown feature geometry and evaluate multiple seeds; do not infer
success from a higher rejection rate or purity alone.

### Joint residual re-audit: detached-weight bug and corrected pilot

Revisiting the older `--joint-mixed-residual` idea under the newer matched
seed-43 recipe exposed an implementation-fidelity bug: the residual weight
was documented as detached, but previously retained gradients into known
logits. `known_residual_weights` now returns a detached tensor, and a
regression test checks that no gradient can flow through the weight. Results
from residual runs before this correction are historical exploratory results,
not validation of the detached-weight method.

| Seed / variant | AUROC | FPR95 | OSCR | Test known accept | Unknown reject | Candidate purity | Candidate unknown ARI |
|---|---:|---:|---:|---:|---:|---:|---:|
| 43 equal-mass baseline | 0.7491 | 0.6963 | 0.3061 | 92.11% | 27.97% | 70.63% | 0.0455 |
| 43 residual, detached | 0.7527 | 0.6913 | 0.3080 | 93.12% | 25.00% | 71.13% | 0.0313 |
| 44 equal-mass baseline | 0.6977 | 0.7962 | 0.2434 | 98.41% | 6.45% | 70.59% | 0.1825 |
| 44 residual, detached | 0.7208 | 0.7420 | 0.2693 | 95.38% | 15.32% | 66.28% | -0.0290 |
| 44 residual + view agreement | 0.7203 | 0.7452 | 0.2764 | 96.18% | 13.98% | 68.42% | 0.0001 |

The corrected seed-43 run has only a small ranking gain; unknown rejection and
candidate ARI decline. Corrected seed 44 improves AUROC/AUPR and FPR95, but
known accuracy, OSCR, known acceptance, candidate purity, and candidate ARI
are worse than equal-mass. The two seeds therefore show mixed tradeoffs, not
a robust overall gain. A view-agreement follow-up on seed 44 raises candidate
purity (66.28% to 68.42%) and OSCR (0.2693 to 0.2764) versus residual alone,
but lowers AUROC slightly and reduces unknown rejection (15.32% to 13.98%).
A residual-weight floor of 0.1 also failed to provide a consistent tradeoff
(AUROC 0.7502, OSCR 0.3006, unknown rejection 22.28%). Thus residual weighting
and its view-agreement variant remain experimental and off by default. The
pre-detach seed-44 run is historical only and must not be cited as evidence
for the corrected algorithm. Full protocol, metrics, artifacts, and the
gradient-graph audit are in
[`analysis/joint_residual_fidelity_recheck_20261012.md`](analysis/joint_residual_fidelity_recheck_20261012.md).

This audit changes the next step: the residual-weight gradient defect is fixed
and the corrected residual method has been evaluated on two seeds. A follow-up
autograd audit also found that novel-mass weights retained gradients when used
by `unknown_feature_margin_loss`; novel-mass and bounded weights now detach,
and that loss also detaches any supplied sample weight as a defensive boundary.
Regression tests enforce this sample-weight semantics. The stored
`joint_novel_mass_s42_e3` run does not document an active joint novel-margin
term, so this correction is not evidence that its reported metrics were wrong
or that performance improved. Re-evaluate only historical runs that used a
nonzero weighted joint-margin objective. Details are in
[`analysis/sample_weight_gradient_fidelity_audit_20261012.md`](analysis/sample_weight_gradient_fidelity_audit_20261012.md).

Do not stack the inconsistent prior-aware Sinkhorn, residual floor, or extra
candidate losses. The success criterion remains concurrent
improvement in score ranking, validation-calibrated operation, and candidate
quality, with known-class performance reported.

### Class-wise audit of the remaining overlap

After the disjoint-calibration LR comparison, I grouped the existing official
test errors by CIFAR-100 class for seeds 44 and 123. This is retrospective
error analysis only: test labels were not used to train the model, select a
score, or fit thresholds. The run `split.pt` files were checked and match the
repository's semantic-isolated class map; a separate hidden split JSON in the
workspace has a different class list and was deliberately not used.

At LR scale 0.1, seven of the ten highest-false-accept novel classes recur in
both seeds. Television is falsely accepted at 97%/94%, telephone at 94%/94%,
lamp at 92%/93%, clock at 90%/95%, bus at 89%/92%, and pickup truck at
89%/93% (seed 44 / seed 123). Yet their most frequent predicted known classes
are heterogeneous: e.g. television tends toward wardrobe, bus toward
streetcar, and pickup truck toward lawn mower/couch. This is evidence of
repeatable class-structured difficulty, not justification for a test-informed
class-specific loss or threshold. Aggregate unknown false-accept rates remain
69.50% and 74.90%, respectively.

The models used `open_val_ratio=0`; the exposed discovery pool cannot be
retrospectively split and reused as independent validation. Therefore the next
valid comparison must reserve disjoint known and novel open-validation examples
from the training partition before pool construction, freeze the selection
protocol, and then compare one training-time boundary intervention against
the LR=0.1 baseline. Open-validation can support prespecified model/score
selection, but does not itself prove better representation geometry. The
method must improve ranking/overlap and retain known performance on the
untouched official test set; a threshold-only or test-class-targeted gain is
not acceptable. Full protocol and class breakdown are in
[`analysis/classwise_encoder_lr_disjoint_20261012.md`](analysis/classwise_encoder_lr_disjoint_20261012.md),
with machine-readable outputs in
[`analysis/classwise_encoder_lr_disjoint_s44_20261012.json`](analysis/classwise_encoder_lr_disjoint_s44_20261012.json)
and
[`analysis/classwise_encoder_lr_disjoint_s123_20261012.json`](analysis/classwise_encoder_lr_disjoint_s123_20261012.json).

### Rejection-branch uniform OE on the LR-0.1 baseline

**Matched-coverage follow-up:** a paired stratified bootstrap (2,000
resamples, retrospective test-label diagnostic only) recomputed each arm's
threshold at approximately 95% test-known coverage. Unknown rejection was
`42.80%` for margin-only and `40.40%` for margin + uniform OE. The
treatment-minus-baseline mean difference was `-1.84` percentage points (95%
percentile CI `[-5.05, +1.38]` pp); only `13.25%` of paired resamples favored
the treatment. AUROC difference was `-0.00060` (95% CI `[-0.00579,
+0.00476]`). Thus the `+7.70` pp unknown-rejection change at separately
calibrated thresholds is not evidence of better ranking; at matched known
coverage it does not help. See the bootstrap report
[`analysis/rejection_uniform_lr01_openval_s44_paired_bootstrap_20261012.json`](analysis/rejection_uniform_lr01_openval_s44_paired_bootstrap_20261012.json)
and implementation
[`scripts/paired_open_score_bootstrap.py`](scripts/paired_open_score_bootstrap.py).

为了跟进此前“外部 outlier rejection-feature margin + uniform rejection logits”
在小规模多 seed pilot 中的正向信号，本轮在 seed 44 的 LR-scale `0.1`
基线上只改变 `alpha_outlier_rejection_uniform`（`0` vs `0.05`）。其余训练与
检测配置固定，并在 discovery-pool 构造前从 CIFAR-100 训练划分预留
`open_val_ratio=0.1`。外部数据使用 CIFAR-10，存在潜在语义重叠，因此只能视为
受控 OE 探针，不能当作新类泛化结论。

结果：AUROC `0.8805 -> 0.8800`、AUPR `0.8108 -> 0.8049`，基本没有提升；FPR95
略好 `0.4162 -> 0.4113`，OSCR 仅微升 `0.5592 -> 0.5616`。validation calibration
subset 的 known acceptance 两臂都是 `94.96%`，但官方 test known acceptance
从 `95.80%` 降至 `93.65%`，unknown rejection 从 `39.05%` 升至 `46.75%`。
KS 仅 `0.6008 -> 0.6041`，而 unknown 落在 known q95 以下的比例反而从
`57.15%` 增至 `59.35%`。因此拒绝率提高伴随更多已知误拒，排序和分布重叠没有
可靠改善；本轮判为“不确定/不晋升”，不作为核心算法改进，也不设为默认。

第一次检测命令因缺少显式 `--discovery-pool-mode mixed` 在拟合 rejector
前报错，没有产出有效指标；修正脚本后复用了已训练 checkpoint，最终两臂检测
均正常完成。完整协议、结果与判断见
[`analysis/rejection_uniform_lr01_openval_s44_20261012.md`](analysis/rejection_uniform_lr01_openval_s44_20261012.md)，
可复现脚本见
[`scripts/run_rejection_uniform_lr01_openval_s44.ps1`](scripts/run_rejection_uniform_lr01_openval_s44.ps1)。
如要继续此方向，应先在预先指定的第二 seed 上做同协议复核，并按共同 known
coverage 比较；否则优先探索真正改变表征的训练干预，而不是继续调 uniform 权重。

## 2026-10-12: nnPU encoder-gradient paired audit (seed 44 and 123)

This paired audit tested one mechanism: whether the mixed-pool uncertainty nnPU loss should backpropagate through the shared encoder. The head-only control used `--discovery-uncertainty-pu-detach-features`; the treatment left this flag off. Within each seed, the teacher, CIFAR semantic-isolated 60/40 split, CIFAR transform, five-epoch student training, matched 5,400-sample mixed pool, known prior 0.2, nnPU risk, detector, MC=4, and validation-only 95% known-coverage calibration were fixed.

| seed | arm | AUROC | AUPR | FPR95 | OSCR | known acc | known accept | unknown reject | KS | unknown below known-q95 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 44 | encoder gradient | 0.8135 | 0.7108 | 0.5978 | 0.5315 | 58.97% | 94.60% | 28.95% | 0.4871 | 72.75% |
| 44 | head only | 0.8079 | 0.7023 | 0.6005 | 0.5252 | 58.80% | 94.43% | 26.80% | 0.4806 | 74.95% |
| 123 | encoder gradient | 0.8106 | 0.7124 | 0.5955 | 0.5624 | 62.70% | 95.03% | 26.25% | 0.4861 | 73.68% |
| 123 | head only | 0.8154 | 0.7138 | 0.5785 | 0.5632 | 62.55% | 95.40% | 24.33% | 0.5048 | 74.23% |

The encoder-gradient arm increased unknown rejection by 2.15 and 1.93 percentage points, but AUROC, FPR95, OSCR, and KS did not improve consistently: the AUROC difference was +0.0056 for seed 44 and -0.0048 for seed 123. Calibration known acceptance was 94.92% for both arms within each seed, so this is not a threshold-calibration artifact. The result is a small, seed-sensitive diagnostic signal, not evidence that the core known/unknown overlap is solved. Keep the flag optional and do not make encoder-gradient the default yet.

The fifth-epoch raw nnPU losses were 0.1501/0.1739 (seed 44, encoder/head-only) and 0.1488/0.1783 (seed 123). After the 0.1 coefficient they are about 0.015--0.018, but scalar loss values do not determine encoder gradient norms. The next mechanism audit should record per-loss encoder gradient norms and cosine conflicts for CE, KD, SupCon, and nnPU before changing the nnPU weight or routing.

Reproduction scripts: `scripts/run_nnpu_encoder_gradient_s44.ps1` and `scripts/run_nnpu_encoder_gradient_s123.ps1`. Reports are in the four corresponding `runs/nnpu_encoder_gradient_s*_*/discovery_report.json` files.

### Uncertainty-head score-weight sweep (detector-only, two seeds)

With four nnPU checkpoints held fixed (seed 44/123, encoder-gradient/head-only),
we compared uncertainty correction weights `0.25` and `0.75` against the
existing `0.5` score. Only the detector score changed; validation normalization,
MC=4, feature bank, and validation-only 95%-known-coverage calibration were
retained. The score is entropy-z + min-class-kNN-distance-z +
weight × uncertainty-head-z.

This is not a stable fix for known/unknown overlap. Weight `0.75` raises
unknown rejection in some arms, but seed 123 encoder-gradient AUROC decreases
`0.8131 -> 0.8097`, FPR95 worsens `0.6012 -> 0.6137`, and KS decreases
`0.4886 -> 0.4819` versus weight `0.25`; across all arms, `unknown below
known-q95` remains roughly 71.5%-74.0%. The best weight depends on seed and
metric, so the default is unchanged and no weight is promoted. Full paired
table, interpretation, and artifacts are in
[`analysis/uncertainty_score_weight_s44_s123_20261012.md`](analysis/uncertainty_score_weight_s44_s123_20261012.md).

The weight is exposed for controlled ablation, and a regression test verifies
zero-weight equivalence with the original entropy+kNN detector and linear
weight behavior. Validation: `218 passed, 2 warnings`, `compileall`, and
`git diff --check` pass. The next priority remains training-time representation
separation; do not spend more runs tuning this detector weight without a
prespecified validation-only selection rule.

### MC sample-count stability check (4 vs 8)

To check whether noisy MC uncertainty estimates explain the overlap, four
student checkpoints were held fixed and detector MC samples were changed from
4 to 8; score, kNN bank, calibration protocol, and test data stayed the same.
AUROC changed by at most `0.0004` and AUPR by at most `0.0012`. FPR95 worsened
in three of four arms, and unknown rejection declined in three of four. The
unknown-below-known-q95 overlap remained about `71.5%-73.1%`, with no consistent
improvement. This does not support increasing MC count as a solution to the
core overlap; keep MC=4 for efficiency. Because dropout masks were not
explicitly paired between runs, treat tiny differences as a stability check,
not a precise causal estimate of sample-count effects. Full results and
limitations: [`analysis/mc_samples_4_vs_8_s44_s123_20261012.md`](analysis/mc_samples_4_vs_8_s44_s123_20261012.md);
reproduce with [`scripts/run_mc8_recheck_s44_s123.ps1`](scripts/run_mc8_recheck_s44_s123.ps1).

### Discovery-loader preflight wiring audit (2026-10-12)

The student-training preflight previously omitted several objectives that
consume discovery batches (`alpha-discovery`, feature/projection consistency,
rejection-branch feature losses, and reciprocal-point loss). It also did not
classify `pu_corrected` uncertainty feature-margin as requiring a mixed pool.
These checks are now centralized and covered by parameterized tests for every
currently exposed discovery objective and PU mode.

A one-epoch toy smoke test with feature consistency confirmed the loss was
actually active (`discovery_feature_consistency=0.5708`) and the checkpoint was
saved. A second pure-unknown toy smoke test confirmed reciprocal-point loss was
active (`reciprocal=0.9266`). These are loader/loss wiring checks only, not an
AUROC improvement or evidence that known/unknown overlap has been reduced. The
finding and exact verification details are in
[`analysis/discovery_loader_wiring_audit_20261012.md`](analysis/discovery_loader_wiring_audit_20261012.md).

The main unresolved problem remains known/unknown feature and score overlap.
Keep algorithm comparisons protocol-matched, confirm non-zero loss meters and
the intended active config before interpreting a result, and judge AUROC,
FPR95, OSCR, overlap, known performance, and unknown rejection together.

### 2026-10-13: strict candidate-gating check (seed 123)

The first gating run was audited and found not to be a valid comparison: it
disabled pretrained initialization, feature KD, and prototype loss, and used
legacy instead of `nu_corrected` PU risk. Its low validation accuracy cannot
be attributed to gating, so that run is labeled invalid evidence.

A corrected run changed only `discovery_feature_candidate_gating` from the
seed-123 LR-scale-0.1 baseline. Training and detection configs were checked;
the split, initialization, losses, pool, seed, epochs, score, kNN, MC samples,
and disjoint 95%-known-coverage calibration were matched. Results were mixed
in the wrong direction: AUROC `0.8191 -> 0.7985`, AUPR `0.7255 -> 0.6879`,
FPR95 `0.5797 -> 0.6328`, OSCR `0.5602 -> 0.5368`, known accuracy
`62.20% -> 60.62%`, while unknown rejection increased only
`25.10% -> 25.70%`. KS separation fell `0.5000 -> 0.4642`, and unknown-below-
known-q95 overlap increased `70.30% -> 74.93%`. Therefore gating did not
improve the core overlap and remains off by default; do not treat the small
rejection-rate increase as a success. This is a single-seed screening result,
not a universal claim. Full protocol, audit, values, and artifact paths are in
[`analysis/candidate_gating_strict_s123_20261013.md`](analysis/candidate_gating_strict_s123_20261013.md).

Next, stop tuning this gating switch and return to the training supervision
and representation protocol: audit the class-wise source and quality of
unknown candidates, preserve disjoint open validation, and require gains in
ranking/OSCR/overlap without sacrificing known utility before promoting a
method.

Final code verification for this update: `python -m pytest -q` reports
`226 passed, 2 warnings`; `python -m compileall -q train.py novel_discovery
tests` and `git diff --check` pass. The warnings are non-failing PyTorch test
and Windows CPU-core detection warnings.

### 2026-10-13: proxy-contrastive representation pilot

To address the unresolved feature-space overlap, a controlled training-time
pilot added the existing `proxy_contrastive_loss` to the student with
`alpha_proxy=0.05`. This is a normalized-softmax/Proxy-NCA-style objective:
features are pulled toward their labeled classifier-weight proxy and pushed
away from other known proxies, without requiring same-class pairs in a batch.
It changes representation learning, not the detector threshold.

The experiment retrained baseline (`alpha_proxy=0`) and treatment on seeds 123
and 44 from the same teacher, semantic-isolated split, five-epoch recipe,
matched mixed discovery pool, kNN bank, MC=4 detector, and validation-only
95%-known-coverage calibration. Results:

| seed | arm | AUROC | FPR95 | OSCR | known acc | unknown reject | KS | unknown below known-q95 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 123 | baseline | 0.8167 | 0.5865 | 0.5560 | 61.88% | 28.58% | 0.4939 | 70.98% |
| 123 | proxy 0.05 | 0.8200 | 0.5907 | 0.5628 | 62.32% | 26.78% | 0.5046 | 72.78% |
| 44 | baseline | 0.8114 | 0.5827 | 0.5276 | 58.87% | 27.40% | 0.4868 | 73.60% |
| 44 | proxy 0.05 | 0.8107 | 0.5873 | 0.5260 | 58.72% | 25.18% | 0.4885 | 73.90% |

The paired bootstrap is retrospective test-label diagnosis only. Seed 123 has
AUROC `+0.0033`, but unknown rejection at exact 95% known coverage decreases
`1.84` percentage points (95% CI `[-3.43, -0.10]` pp). Seed 44 has AUROC
difference `-0.0006` (95% CI `[-0.32, +0.19]` pp) and no reliable rejection
change. Therefore this method is mixed/negative and does not solve the core
known/unknown overlap. Keep the implementation as an ablation with default
`alpha_proxy=0`; do not stack it into the main method. Full protocol and
artifacts are in [`analysis/proxy_representation_pair_20261013.md`](analysis/proxy_representation_pair_20261013.md).

### 2026-10-13: uncertainty-weighted feature-margin recheck

The uncertainty-weighted feature-margin loss was rechecked with newly trained,
matched baseline/treatment pairs on seeds 44 and 123. The baseline was the
audited mixed-pool nnPU recipe (`alpha_discovery_uncertainty_pu=0.1`) with the
margin coefficient set to zero; the treatment added weight `0.05` and cosine
margin `0.2`. Initialization, teacher, semantic-isolated 60/40 split, five
epochs, mixed-pool prior, MC=4 detector, kNN bank, and validation-only 95%
known-coverage calibration were held fixed.

The treatment was verified to be active: its final history contains non-zero
`discovery_uncertainty_feature_margin` and uncertainty-weight means, while the
baseline contains zero. It nevertheless did not consistently improve the
target problem:

| seed | arm | AUROC | FPR95 | OSCR | known acc | unknown reject | KS | unknown below known-q95 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 44 | baseline | 0.8120 | 0.5965 | 0.5214 | 57.90% | 29.85% | 0.4843 | 73.93% |
| 44 | margin 0.05 | 0.8083 | 0.5943 | 0.5235 | 58.40% | 27.53% | 0.4869 | 74.68% |
| 123 | baseline | 0.8183 | 0.5850 | 0.5626 | 62.33% | 25.60% | 0.4962 | 72.18% |
| 123 | margin 0.05 | 0.8179 | 0.5850 | 0.5620 | 61.75% | 26.20% | 0.4971 | 70.45% |

The paired bootstrap confirms the mixed outcome: seed 44 AUROC difference is
`-0.00373` (95% CI `[-0.00620,-0.00124]`), while seed 123 difference is
`-0.00045` (95% CI `[-0.00270,0.00177]`). Unknown rejection at exact 95%
known coverage changes by `-0.00918` and `+0.01474`, respectively, with CIs
crossing zero. Therefore the loss is implemented and active, but it is not a
reliable solution to known/unknown overlap. Keep it as an ablation with
default coefficient zero; do not stack it into the main recipe.

This narrows the next direction: another local margin around known prototypes
does not supply a reliable unknown boundary. The next experiment should add a
separately routed boundary signal, such as a disjoint class-balanced open pool
or carefully controlled outlier-exposure/objectosphere supervision, while
keeping known CE/KD and the detector fixed. Candidate purity, active loss
meters, and the matched data protocol must be audited before interpreting
results. Full details and artifacts are in
[`analysis/nnpu_uncertainty_margin_recheck_20261013.md`](analysis/nnpu_uncertainty_margin_recheck_20261013.md).

### 2026-10-13: uniform Outlier Exposure pilot and preprocessing audit

After the uncertainty-margin recheck, a different boundary signal was tested:
an auxiliary CIFAR-10 stream with uniform predictive logits
(`alpha_outlier_uniform=0.1`). The matched baselines were the same mixed-pool
nnPU students on seeds 44 and 123; teacher, semantic-isolated 60/40 split,
pretrained initialization, five epochs, detector, kNN bank, MC=4, and
validation-only 95%-known-coverage calibration were fixed.

The outlier loss was verified to be active (`outlier_uniform` about 4.53 and
4.42 in the final epochs). During the audit, CIFAR-10 images were found to be
using CIFAR-100 normalization under the CIFAR transform profile. This is now
corrected in `build_outlier_dataset`, with regression tests for both CIFAR-10
and CIFAR-100 statistics.

| seed | arm | AUROC | FPR95 | OSCR | known acc | unknown reject | KS | unknown below known-q95 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 44 | nnPU baseline | 0.8120 | 0.5965 | 0.5214 | 57.90% | 29.85% | 0.4843 | 73.93% |
| 44 | + uniform OE | 0.8144 | 0.5880 | 0.5498 | 61.50% | 30.05% | 0.4923 | 74.48% |
| 123 | nnPU baseline | 0.8183 | 0.5850 | 0.5626 | 62.33% | 25.60% | 0.4962 | 72.18% |
| 123 | + uniform OE | 0.8191 | 0.5908 | 0.5448 | 60.75% | 28.80% | 0.4976 | 72.15% |

This is a mixed result: uniform OE is correctly implemented and gives a small
ranking signal, but it does not consistently reduce score overlap and it
reduces known utility/OSCR on seed 123. The exact-95%-known-coverage paired
bootstrap changes in unknown rejection are `-0.45` and `+0.07` percentage
points for seeds 44 and 123, respectively, with intervals crossing zero.
Therefore keep uniform OE as an ablation, not as the default or a component to
stack blindly. Full details are in
[`analysis/nnpu_oe_uniform_pilot_s44_s123_20261013.md`](analysis/nnpu_oe_uniform_pilot_s44_s123_20261013.md).

The next boundary experiment should use a genuinely disjoint, visually
diverse outlier source or a class-held-out CIFAR-100 boundary protocol, and
prefer routing the signal to the independent rejection representation. Input
normalization, candidate purity, active loss meters, ranking/overlap, and
known utility must all be audited before promotion.

### 2026-10-13: open-validation checkpoint audit and split-identity correction

本轮先审计 checkpoint 选择协议，没有修改默认算法。历史审计用相对位置判断 calibration 与 open-validation 是否重叠，这对 CIFAR-100 的独立 train/test 数据视图不够可靠。现在新增 dataset_source_keys()，同时记录数据源、train/test 视图和底层样本索引；修正后的真实交集为 0。该修正只影响审计证据，不改变训练和测试。

在 seed=44 的已保存五轮 checkpoint 上，用当前正式检测分数 normalized_entropy_min_class_knn、MC=4 和每轮独立 kNN bank 回放 open validation：

| epoch | open AUROC | FPR95 | known accuracy | KS | unknown below known-q95 |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.7677 | 0.6700 | 0.5767 | 0.4108 | 0.7485 |
| 2 | 0.7882 | 0.6000 | 0.5767 | 0.4687 | 0.7860 |
| 3 | 0.7872 | 0.5933 | 0.5333 | 0.4460 | 0.7425 |
| 4 | 0.7926 | 0.6067 | 0.5733 | 0.4665 | 0.8205 |
| 5 | 0.7984 | 0.6133 | 0.5500 | 0.4813 | 0.7385 |

### 2026-10-13: rejection-space candidate gating and direct rejection-space scoring audit

This round tested whether the independent rejection representation can reduce
known/unknown score overlap. The paired training protocol fixed seed, CIFAR-100
semantic-isolated 60/40 split, teacher, mixed discovery pool (5400 samples,
known prior 0.2), rejection dimension 128, boundary-loss weight 0.1,
cross-view gating, one epoch, and the 95% known-coverage evaluation rule.

The first intervention changed only the candidate-selection space used by the
rejection kNN boundary loss: `shared` versus `rejection_support`. It was not a
stable improvement:

| seed | candidate space | AUROC | FPR95 | OSCR | unknown reject |
|---:|---|---:|---:|---:|---:|
| 123 | shared | 0.7976 | 0.6275 | 0.5126 | 0.2128 |
| 123 | rejection_support | 0.8002 | 0.6190 | 0.5120 | 0.2303 |
| 44 | shared | 0.7901 | 0.6335 | 0.4946 | 0.2548 |
| 44 | rejection_support | 0.7896 | 0.6422 | 0.4926 | 0.2560 |

The direction changed across seeds, so `rejection_support` remains an ablation
option and is not the default. The change also exposed an important audit
point: changing the training loss space does not help if final detection still
uses the shared feature space.

The second intervention enabled `--knn-feature rejection_features` and used it
directly in the same normalized entropy + classwise kNN detector. On the seed
123 rejection-support checkpoint, direct rejection-space scoring reached
AUROC 0.7892, FPR95 0.6517, OSCR 0.5066, and unknown reject 0.2240, versus
shared-space scoring on the same checkpoint (AUROC 0.8002, FPR95 0.6190,
OSCR 0.5120, unknown reject 0.2303). This does not support promoting the
rejection branch as the detector yet: it currently receives training signals,
but its geometry is not more separable than the shared representation.

Code changes are limited and backward-compatible: KNN-OOD now accepts
`--knn-feature rejection_features`; the default remains `features`.
`py_compile` passed and all 232 tests passed. The next priority is therefore
not another threshold or candidate-ratio sweep. We should audit and improve
the rejection branch's actual known-vs-unknown supervision (including outlier
semantic coverage and class-conditional boundary quality), then re-test with
the same paired multi-seed protocol. These results are diagnostic and should
not be reported as a solved core problem.

因此当前检测器在 open validation 上选择 epoch 5，而历史 known_acc 选择 epoch 2。但这是单 seed、带已知/未知标签的验证诊断，不能证明它解决了核心的特征重叠问题，也不足以修改默认选择规则。当前仍保留 known_acc 默认值；后续若研究 open-set checkpoint selection，必须使用完全一致的最终检测器、预先规定规则，并在新 seed 和独立 test 上复核。

详细记录见 analysis/checkpoint_selection_openval_reaudit_20261013.md。代码检查：191 passed、py_compile 和 git diff --check 通过。
### 2026-10-13: rejection 分支梯度审计与已知 CE 配比实验

为判断独立 rejection 分支是否确实收到有效的未知监督，新增了逐损失梯度审计。小规模 CIFAR-100 smoke 中，rejection 分支梯度范数约为：已知 rejection CE `1.9179`、混合池 uncertainty PU `0.0770`、外部 outlier uncertainty `0.1227`、outlier feature margin `0.0346`。这说明当前已知 CE 更新明显更强，但这只是机制证据，不等于性能提升。

随后进行严格单因素实验：固定语义隔离 CIFAR-100 60/40 划分、teacher、预训练 ResNet、独立 rejection 表示、混合 discovery pool、5 epoch、detector、MC 和 validation-only calibration，只将 `alpha_rejection_known_ce` 从 `1.0` 降为 `0.25`。seed 123 和 seed 44 均完成了对照复核：

| seed | arm | AUROC | FPR95 | OSCR | KS | unknown below known-q95 | known accept | unknown reject |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 123 | CE=1.0 | 0.8865 | 0.4380 | 0.6389 | 0.6202 | 54.30% | 95.08% | 45.30% |
| 123 | CE=0.25 | 0.8895 | 0.4438 | 0.6463 | 0.6277 | 49.43% | 96.72% | 41.88% |
| 44 | CE=1.0 | 0.8995 | 0.3832 | 0.6558 | 0.6453 | 50.45% | 93.90% | 54.50% |
| 44 | CE=0.25 | 0.9033 | 0.3923 | 0.6609 | 0.6528 | 46.48% | 93.78% | 58.38% |

结论：CE 降权在两个 seed 上都使 KS、AUROC、OSCR 和重叠代理略有改善；seed 44 的未知拒绝率也提高，而 seed 123 的未知拒绝率下降。FPR95 在两个 seed 上都略变差，收益幅度较小，且存在指标权衡。因此它是“有希望的损失配比候选”，不是已经解决未知检测的证据；默认配置仍不修改，`0.25` 只保留作消融。实验脚本为 `scripts/run_rejection_ce_balance_pilot.py`，结果目录为 `runs/rejection_ce_balance_s123_ce0p25` 和 `runs/rejection_ce_balance_s44_ce0p25`。

下一步先检查中间权重 `0.5` 是否呈现稳定趋势；若 FPR95 和未知拒绝率仍无改善，则停止继续微调 CE，转向更直接的类条件未知边界监督，并继续使用多 seed、分数重叠和已知 utility 联合判断。任何仅提高未知拒绝率但增加已知误拒绝的方案都不作为改进。
### 2026-10-14: rejection CE 分阶段衰减实验

静态 rejection CE 权重在两个 seed 上显示了轻微但相互冲突的信号，因此新增了可选的分阶段调度：前期保持已知 rejection CE，后期线性衰减，让未知边界监督获得更大的相对影响。新增参数为 `--rejection-known-ce-decay-start-epoch`、`--rejection-known-ce-decay-epochs` 和 `--rejection-known-ce-final-scale`；默认参数下 scale 恒为 `1.0`，不会改变历史流程。

本轮固定 seed=44 的语义隔离 CIFAR-100 60/40 划分、teacher、预训练 student、rejection 表示、混合池、5 epochs、detector、MC 和 validation-only calibration，只将 CE 从 epoch 3 开始由 `1.0` 衰减到 `0.25`，实际记录的 scale 为 `[1.0, 1.0, 0.625, 0.25, 0.25]`：

| 方法 | AUROC | FPR95 | OSCR | KS | 未知低于已知 q95 | 已知接受率 | 未知拒绝率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 静态 CE=1.0 | 0.8995 | 0.3832 | 0.6558 | 0.6453 | 50.45% | 93.90% | 54.50% |
| 静态 CE=0.5 | 0.8966 | 0.3777 | 0.6599 | 0.6357 | 51.53% | 95.10% | 48.18% |
| 静态 CE=0.25 | 0.9033 | 0.3923 | 0.6609 | 0.6528 | 46.48% | 93.78% | 58.38% |
| 分阶段 1.0→0.25 | 0.8969 | 0.3968 | 0.6687 | 0.6475 | 52.63% | 94.98% | 47.45% |

结论：分阶段方案虽然 OSCR 最高，但 FPR95、分数重叠和未知拒绝率均没有改善，不能作为默认方法，也不能说明核心问题已解决。CE 调度方向暂时停止，保留为消融功能。下一步回到更直接的类条件未知边界监督，重点审查 PU rejection-boundary loss 的权重、训练 epoch 和 checkpoint 选择是否共同影响结果。完整记录见 [`analysis/rejection_ce_schedule_pilot_20261014.md`](analysis/rejection_ce_schedule_pilot_20261014.md)。
## 2026-10-15：候选空间实验的 wiring 审计与修正

上一轮 `shared` 与 `rejection_support` 候选空间实验不能作为有效算法结论。审计训练历史发现，两组每个 epoch 的 `feature_candidate_ratio` 都是 `0.0`，但 `discovery_rejection_boundary` 非零。原因是实验脚本使用了 `alpha_discovery_rejection_boundary`（完整混合池的 PU boundary loss），而当前代码中真正读取 `feature_candidate_masks` 的 rejection 边界路径是 `alpha_discovery_rejection_knn_boundary`。因此旧实验只是保留作 wiring 审计记录，不能解释为候选空间方法有效或无效。

已修正 [`scripts/run_rejection_boundary_candidate_space_control.py`](scripts/run_rejection_boundary_candidate_space_control.py)：现在只启用 `alpha_discovery_rejection_knn_boundary=0.1`，关闭独立的 PU boundary 项，并使用新的输出目录重新实验。下一次比较只改变 `discovery_feature_candidate_space`，固定 seed=44、4 epochs、CIFAR-100 semantic-isolated 60/40、matched mixed pool、known prior=0.2、teacher/student 初始化、检测器和 95% known-coverage 校准。实验必须先确认两组的 `feature_candidate_ratio` 与 `discovery_rejection_knn_boundary` 均非零，再比较 AUROC、FPR95、OSCR、已知效用、固定覆盖率未知拒绝率、KS 和 score overlap。

详细审计见 [`analysis/candidate_space_wiring_audit_20261015.md`](analysis/candidate_space_wiring_audit_20261015.md)。本次检查说明：参数出现在配置文件中不等于对应损失实际生效；以后每个算法实验都要同时核对训练历史中的激活比例和损失值。

### 2026-10-16：修正 wiring 后的候选空间配对实验

修正后的候选空间实验已经完成。两组均实际启用了 `alpha_discovery_rejection_knn_boundary=0.1`，训练历史中的 `feature_candidate_ratio` 和 `discovery_rejection_knn_boundary` 均非零，因此这次结果可以用于判断 `shared` 与 `rejection_support`，不再属于上一轮的 wiring 失效实验。

| 候选空间 | AUROC | FPR95 | OSCR | known accept | unknown reject | KS | unknown below known-q95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| shared | 0.89230 | 0.38083 | 0.65442 | 95.83% | 42.38% | 0.62450 | 52.75% |
| rejection_support | 0.89266 | 0.39783 | 0.65808 | 94.57% | 47.80% | 0.63875 | 55.13% |

`rejection_support` 虽然让报告阈值下未知拒绝率提高 5.43 个百分点，但已知接受率下降 1.27 个百分点；AUROC 几乎不变，FPR95 和 score overlap 变差，均值/中位数分数间隔缩小。因此不能把它判定为解决核心重叠问题的有效方法，也不修改默认候选空间。它最多说明 rejection-support 具有少量互补信号，后续若继续研究必须先固定独立验证集上的 support 半径和边界权重，并用多 seed 同时检查排序、分离、已知 utility 和固定覆盖率拒绝率。

本轮结论和完整协议见 [`analysis/rejection_knn_candidate_space_control_s44_20261016.md`](analysis/rejection_knn_candidate_space_control_s44_20261016.md)。当前候选空间方向暂时停止继续扫描，下一步回到共享 encoder 的类条件局部 support 几何，重点分析 semantic-near unknown 的误接收和 support 半径是否可靠。

### 2026-10-16：共享边界候选与分类共识硬交集复核

为降低 `shared_boundary` 候选中的已知样本污染，新增 `shared_boundary_consensus`：将共享特征的 kNN support 边界候选与原分类器/不确定性共识候选取交集。先在 seed=44 看机制，再使用相同 soft-NNPU 配置模板对 seed=123 做配对复核；三组均固定四轮训练、混合池（5400，已知先验 0.2）、共享特征 kNN 边界损失权重 0.1、跨视图 gate、检测器和仅用 validation 校准到 95% 已知覆盖率。不同 seed=123 的既有 hard-NNPU 记录没有混入对照。

| seed | 候选空间 | AUROC | FPR95 | OSCR | 已知接受率 | 未知拒绝率 | KS | 未知低于 known-q95 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 44 | shared | 0.89753 | 0.35867 | 0.66378 | 95.67% | 43.78% | 0.64692 | 52.20% |
| 44 | shared_boundary | 0.89467 | 0.39017 | 0.65287 | 94.18% | 51.73% | 0.63750 | 52.85% |
| 44 | shared_boundary_consensus | 0.90097 | 0.35417 | 0.65818 | 96.02% | 44.28% | 0.64617 | 50.13% |
| 123 | shared | 0.89468 | 0.40833 | 0.64609 | 95.97% | 45.03% | 0.63333 | 48.78% |
| 123 | shared_boundary | 0.89328 | 0.40050 | 0.64483 | 94.88% | 48.45% | 0.63208 | 52.80% |
| 123 | shared_boundary_consensus | 0.89436 | 0.40983 | 0.64446 | 95.80% | 46.53% | 0.63817 | 50.70% |

机制审计确认 gate 和边界损失均实际生效，但硬交集把未知候选召回从约 11%–15% 压到约 1%–5%；已知污染降低是以候选覆盖骤降为代价。seed=44 的检测改善幅度小且 OSCR 下降，seed=123 没有复现，AUROC/FPR95/OSCR 均略差于 `shared`。结论是存在 precision–recall 取舍，不能认定解决了已知/未知重叠，也不改默认配置、不再针对该硬交集扫参数。

后续候选仅作为研究假设：保留边界候选覆盖，把分类共识作为有界软损失权重，而非硬删除样本；先用预先规定的 validation 规则与 boundary-only 对照。如果排序和重叠没有跨 seed 稳定改善，停止继续叠加候选 gate，转向 support 半径校准、开放集数据划分审计及拒识分支的直接监督。完整协议、机制指标和结果见 [`analysis/shared_boundary_consensus_recheck_20261016.md`](analysis/shared_boundary_consensus_recheck_20261016.md)。

### 2026-10-16：共享边界候选的软共识权重复核

针对硬共识交集会丢失未知候选的问题，新增 `shared_boundary_soft_consensus`。它保留 `shared_boundary` 的全部跨视图候选，只用原分类器/不确定性风险产生 `[0.25, 1.0]` 的无标签损失权重。seed=44 和 seed=123 均使用同一 soft-NNPU 配置模板，固定四轮训练、混合池、kNN 边界损失、检测器和 validation-only 95% known-coverage 校准；每个 seed 只比较 boundary-only 与 soft-consensus。

| seed | 方法 | AUROC | FPR95 | OSCR | 已知接受率 | 未知拒绝率 | KS | 未知低于 known-q95 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 44 | boundary-only | 0.89964 | 0.35500 | 0.66006 | 95.48% | 46.50% | 0.64492 | 51.20% |
| 44 | soft consensus | **0.90447** | **0.34467** | **0.66855** | 94.70% | **50.95%** | **0.66783** | **50.30%** |
| 123 | boundary-only | 0.89788 | 0.39217 | 0.64421 | 95.98% | 44.95% | 0.64058 | 50.43% |
| 123 | soft consensus | **0.89914** | 0.39967 | 0.64257 | **96.68%** | 42.58% | 0.63775 | **48.00%** |

两组都确认权重路径实际生效，候选覆盖和未知召回没有像硬交集一样塌缩。但 seed=44 的多指标改善没有在 seed=123 完整复现：后者 FPR95、OSCR、KS 和固定工作点未知拒绝率变差。结论是该方向比硬交集更有价值，但仍属于有条件消融，不改默认配置，也不根据测试集挑选权重。

结果进一步提示：当前 kNN 边界损失可能把边界内的已知污染样本与真正位于已知 support 外的未知样本用相同的“向外推离”目标处理。下一步优先审计该损失的 signed/class-conditional 几何，并在保持相同多 seed 协议下尝试区分 support 内外样本，而不是继续堆叠候选 gate。完整记录见 [`analysis/shared_boundary_soft_consensus_recheck_20261016.md`](analysis/shared_boundary_soft_consensus_recheck_20261016.md)。
## 2026-10-17：soft-NNPU 对照与 kNN 边界梯度审计

本轮完成了 `pure`、`hard_nnpu`、`soft_nnpu` 三臂严格配对实验，并补齐了共享 encoder 上 `discovery_knn_boundary` 的实际梯度审计。实验固定 seed=44、CIFAR-100 semantic-isolated 60/40、mixed pool=5400、known prior=0.2、4 epochs、shared-boundary 候选空间、边界权重 0.1、同一检测器和 validation-only 95% known-coverage 校准，只有 `discovery_knn_risk` 不同。

| risk | AUROC | FPR95 | OSCR | 已知接受率 | 未知拒绝率 | KS | unknown below known-q95 | 接受后已知准确率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pure | 0.900255 | 0.364833 | 0.658245 | 94.517% | 50.800% | 0.653000 | 51.775% | 72.827% |
| hard_nnpu | 0.903022 | 0.347667 | 0.665626 | 94.367% | 52.500% | 0.656583 | 50.625% | 73.384% |
| soft_nnpu | 0.898656 | 0.360833 | 0.659466 | 93.917% | 52.125% | 0.642917 | 52.025% | 73.203% |

soft-NNPU 相对 pure 的 AUROC、KS 和 overlap 变差，因此不能判定为改善；未知拒绝率上升不能单独作为成功证据。hard-NNPU 在本次运行中较好，但与此前严格复核的负向结果不一致，暂不设为默认。

此前梯度诊断漏记了共享 encoder 上的 kNN 边界项，本轮已修正。1 epoch 机制审计显示 pure/soft 的 kNN encoder 梯度范数分别为 1.557455/1.046466，与 CE 的余弦分别为 -0.035698/-0.047631；因此该项确实参与表征学习，但方向略有冲突，soft 形式的有效梯度更弱。这解释了为什么 soft-NNPU 没有带来稳定开放集收益，但不能代替正式性能实验。

详细记录见 [`analysis/knn_pu_boundary_soft_and_gradient_audit_s44_20261017.md`](analysis/knn_pu_boundary_soft_and_gradient_audit_s44_20261017.md)，机制审计脚本为 [`scripts/run_knn_gradient_audit.py`](scripts/run_knn_gradient_audit.py)。下一步停止继续调 NNPU softness，先按未知细类、预测已知类和 kNN 支持距离审计误接收样本，再据此设计类条件表征改动。

### 2026-10-17：inter-class virtual outlier 配对策略审计

针对已知/未知分数重叠，本轮新增可选的 inter-class virtual outlier。第一轮随机选择异类样本进行特征插值，未知拒绝率提高但整体排序指标混合；随后新增 `nearest_class`，按当前 batch 中最近的异类原型选择配对，试图生成更贴近已知决策边界的虚拟未知样本。新增参数为 `--vos-interclass-pairing {random,nearest_class}`，默认仍为 `random`，不会改变历史流程。

严格匹配的 seed=44、4 epoch 对照结果如下：

| 配对策略 | AUROC | FPR95 | OSCR | 已知接受率 | 未知拒绝率 | KS |
|---|---:|---:|---:|---:|---:|---:|
| random 对照 | 0.90062 | 0.36033 | 0.66090 | 93.02% | **58.73%** | 0.65250 |
| nearest_class | **0.90495** | **0.33167** | 0.65971 | **94.90%** | 48.78% | **0.66383** |

`nearest_class` 改善了 AUROC、FPR95 和 KS，说明分数排序和整体分布分离有潜在收益；但 validation-only 校准后的测试未知拒绝率下降 9.95 个百分点，OSCR 略降，已知全体准确率也从 0.7155 降到 0.7067。因此它只能作为“有潜力但未稳定”的可选消融，不能替换默认策略，也不能仅凭未知拒绝率上升或下降判断成败。随机配对的上一轮结果与本轮绝对数值不完全一致，原因是当前 GPU 训练存在非位级确定性，已在分析文档中分开记录，不能跨运行直接合并。

完整记录见 [`analysis/interclass_virtual_outlier_pairing_s44_20261017.md`](analysis/interclass_virtual_outlier_pairing_s44_20261017.md)。下一步不继续盲目扫描配对策略，而是验证“只对高风险已知边界样本施加虚拟未知损失”是否能减少工作点误拒绝；同时保留已知分类约束，并继续使用 AUROC、FPR95、OSCR、已知接受率、未知拒绝率和 score overlap 联合判断。

### 2026-10-18: boundary candidate and class-conditional support feature recheck

本轮仍针对核心问题“已知/未知特征与分数分布重叠”，没有调整最终阈值。首先新增 `confident_boundary` 候选模式，将预测已知类的支持边界接近度与 Softmax 置信度组合，用于检验高置信 semantic-near unknown 是否能改善 rejector 训练。随后新增 `predicted_support_augmented` rejector 特征，把“最近已知支持类距离”和“模型预测类支持距离”同时输入 nnPU rejector。

代码验证：`python -m pytest -q tests/test_core_behaviors.py` 为 `218 passed`，`compileall` 通过。新增可复现实验脚本：`scripts/run_confident_boundary_compare.py` 和 `scripts/run_predicted_support_feature_compare.py`。

seed=44 的严格 paired 条件：CIFAR-100 semantic-isolated 60/40、固定 student checkpoint、mixed pool=5400、known prior=0.2、`nu_corrected` nnPU、support-augmented 主配置、MC=4、full-support、validation-only 95% known-coverage；候选实验只改变 `rejector_candidate_mode`，特征实验只改变 `rejector_feature_mode`。

| 实验 | AUROC | FPR95 | OSCR | 已知接受率 | 未知拒绝率 |
|---|---:|---:|---:|---:|---:|
| `prototype_boundary` | 0.9089 | 0.3323 | 0.6679 | 95.78% | 48.03% |
| `confident_boundary` | 0.8832 | 0.4352 | 0.6442 | 94.82% | 45.80% |
| `support_augmented` | 0.8983 | 0.3623 | 0.6617 | 94.88% | 48.33% |
| `predicted_support_augmented` | 0.8988 | 0.3682 | 0.6614 | 95.35% | 47.78% |

结论：`confident_boundary` 明显无效，不能继续采用，也不能用“已知拒绝率变化”解释为成功；简单加入置信度反而削弱了边界候选的训练方向。`predicted_support_augmented` 与现有特征几乎相当但 FPR95、OSCR 和未知拒绝率略差，当前不足以替换 `support_augmented`。这两轮结果共同说明，继续堆叠后处理候选或单个支持距离特征不是解决重叠问题的主要方向。

后续应优先转向训练阶段的类条件表示/拒绝分支监督：针对被错误接受的 semantic-near unknown 建立稳定的类条件困难负样本，同时保留已知类分类约束，避免把边界内已知样本一起推向 unknown。下一轮应先做小规模梯度与数据协议审计，再进行单因素训练实验；不能只依据未知拒绝率上升判断有效。

### 2026-10-18：候选门控后 PU 先验与风险分布审计

进一步沿训练调用链检查后发现，当前 PU-kNN 边界项可能存在先验/分布不匹配：训练先用共享边界和跨视图一致性从混合池筛出候选，再将筛选后的风险当作 `R_mix`；但修正项仍使用原始 `known_prior=0.2` 和未经相同门控筛选的整批已知样本风险。这不满足 PU 风险校正中“先验与混合风险来自同一采样分布”的前提。训练历史的标签诊断字段显示，候选中已知占比由第 1 轮的约 17% 降到后几轮约 6–9%；hard-NNPU 边界损失同期从 0.01095 降至 0.00051。该现象与过度扣除、非负截断后梯度趋近于零相符，但尚不能单独证明它解释了所有检测错误。

| 风险臂 | epoch 1 候选已知占比 | epoch 4 候选已知占比 | epoch 4 kNN loss |
|---|---:|---:|---:|
| pure | 16.67% | 6.19% | 0.02309 |
| hard-NNPU | 17.21% | 7.11% | 0.00051 |

以上候选占比仅来自训练期间的事后诊断标签，**没有进入 loss、模型选择或校准**，不能用它直接调先验。下一步应实现不使用混合池标签的 selection-conditional PU 修正：用同一候选规则测量已知训练样本的选中率与混合池整体选中率，推导筛选后的有效先验，并只用同一规则筛出的已知训练特征计算已知风险。先做已知真先验的合成混合测试，检查风险和梯度；通过后再做 seed=44、4 epoch 的 pure 对 corrected-PU 配对训练，固定其余配置和 validation-only 95% 已知覆盖率校准，联合比较 AUROC、FPR95、OSCR、KS、重叠和已知效用。

详细机制、日志数值、假设边界和参考文献见 [`analysis/selected_candidate_pu_prior_audit_s44_20261018.md`](analysis/selected_candidate_pu_prior_audit_s44_20261018.md)。这轮是机制审计和实验设计，不是性能提升结论；未改默认算法配置，也未上传仓库。
### 2026-10-18：无门控 mixed-pool PU-kNN 双 seed 配对复核

为验证“hard-NNPU 本身是否能改善已知/未知分布重叠”，本轮去掉两组实验中的候选门控和跨视图 gate，避免把候选选择造成的先验错配与 NNPU 风险形式混在一起。固定 CIFAR-100 semantic-isolated 60/40、mixed pool=5400、known prior=0.2、4 epochs、`alpha_discovery_knn_boundary=0.1`、其它 rejection-boundary 项为 0、同一检测器和 validation-only 95% known-coverage 校准；唯一改变 `discovery_knn_risk`，比较显式污染池基线 `naive_mixed` 与 `hard_nnpu`，并在 seed=44、123 各做一轮。

| seed | 风险形式 | AUROC | FPR95 | OSCR | 已知接受率 | 未知拒绝率 |
|---:|---|---:|---:|---:|---:|---:|
| 44 | `naive_mixed` | 0.902374 | 0.346500 | 0.659630 | 94.767% | 49.500% |
| 44 | `hard_nnpu` | 0.901560 | 0.347667 | 0.663014 | 94.617% | 50.700% |
| 123 | `naive_mixed` | 0.889590 | 0.420167 | 0.638726 | 95.500% | 45.475% |
| 123 | `hard_nnpu` | 0.889536 | 0.412500 | 0.634528 | 96.867% | 40.450% |

结果没有跨 seed 一致方向：seed=44 的 hard-NNPU 仅使未知拒绝率提高 1.20 个百分点，seed=123 反而下降 5.03 个百分点；AUROC 几乎不变，OSCR 一升一降。因此 hard-NNPU 没有证据能够稳定拉开已知/未知分数分布，不能设为默认，也不能继续只调先验或阈值。该结果同时说明：此前发现的“候选门控后 PU 先验/风险分布可能错配”仍是 gated 路径的真实代码问题，但不是全部重叠问题的唯一原因；即使取消门控，NNPU 本身也没有解决核心问题。

本轮完整记录见 [`analysis/knn_pu_ungated_control_s44_s123_20261018.md`](analysis/knn_pu_ungated_control_s44_s123_20261018.md)，汇总文件为 [`analysis/knn_pu_ungated_s44_e4_summary.json`](analysis/knn_pu_ungated_s44_e4_summary.json) 和 [`analysis/knn_pu_ungated_s123_e4_summary.json`](analysis/knn_pu_ungated_s123_e4_summary.json)。下一步不再扫描 NNPU softness/先验；先用合成混合数据验证 selection-conditional PU 推导和梯度，再决定是否修正 gated 路径。若推导验证通过，只做一次严格 gated paired control；若不通过，停止这条 PU 分支，转向直接的类条件表示/拒识分支监督。

随后增加了独立的 selection-conditional 先验计算函数和合成审计，但没有接入默认训练。公式为 `pi_selected = pi * s_known / s_mixed`，其中 `s_known` 是已知训练样本在同一候选规则下的选中率，`s_mixed` 是混合池整体选中率。两种不同选择率的 500,000 样本合成测试中，修正后的 PU 风险恢复未知风险的最大绝对误差约为 `1.98e-7`；这只证明公式和实现正确，不证明真实 gate 的选择率估计可靠。函数、脚本和报告分别见 [`novel_discovery/losses.py`](novel_discovery/losses.py)、[`scripts/audit_selection_conditional_pu.py`](scripts/audit_selection_conditional_pu.py) 和 [`analysis/selection_conditional_pu_synthetic_audit_20261018.json`](analysis/selection_conditional_pu_synthetic_audit_20261018.json)。在真实训练前仍需用同一无标签规则测量两种选择率、记录采样噪声和无效估计，并做一次 gated 配对实验；本轮不改变默认风险形式。
### 2026-10-18：selection-conditional PU-kNN 已严格接入（尚无性能结论）

针对前面发现的候选 gate 与 PU-kNN 先验可能不匹配的问题，已完成一个
**默认关闭的可选消融**：`--discovery-knn-selection-conditional`。它使用

```text
pi_selected = pi * P(S|known) / P(S|mixed)
```

估计候选筛选后的有效已知先验，并且只在以下条件同时满足时允许使用：混合
发现池、候选 gate、`hard_nnpu/soft_nnpu` 风险、kNN 边界损失开启，且关闭
cross-view 交集。为避免把不同采样事件混在一起，该模式将混合池和已知 batch
都按同一个单视图候选规则计算选择率；如果使用 EMA/teacher selection model，
两边的选择率都使用该模型，而实际 PU 已知风险仍取 student 的对应特征。双视图
交集模式会直接报错，不做静默近似。

这次修改的作用是修正候选筛选后先验与已知风险参考分布的不一致，**不是**直接
拉开已知/未知特征分布的算法证明。当前只完成代码和公式验证，没有把它设为默认，
也没有宣称性能提升：

- 核心测试 `221 passed`，`compileall` 和 `git diff --check` 通过；
- 合成 selection-conditional PU 审计最大风险恢复误差约 `1.98e-7`；
- 默认开关为关闭，显式参数可正确解析；
- 训练日志新增 `discovery_knn_mixed_selection_rate`、
  `discovery_knn_known_selection_rate` 和 `discovery_knn_effective_prior`，用于
  检查真实 gate 的采样率和有效先验，而不是只看未知拒绝率。

详细记录见 [`analysis/selection_conditional_pu_wiring_20261018.md`](analysis/selection_conditional_pu_wiring_20261018.md)。下一步只做一次严格配对的
gated 实验：固定 seed、数据划分、混合池、训练轮数、检测器和 validation-only
95% 已知覆盖率校准，只切换该开关，并联合比较 AUROC、FPR95、OSCR、KS、score
overlap、已知接受率、接受后已知准确率、未知拒绝率及三个选择率诊断。若只改变
工作点或跨 seed 不稳定，就停止继续调先验，转向直接的类条件拒绝分支监督。

### 2026-10-18：边界 VOS 上增加 rejection BCE 的配对实验暂停记录

本轮计划检验：在已有较有希望的 nearest-class、困难边界 25% VOS 上，增加小权重
`alpha_vos_rejection=0.05` 是否能进一步拉开已知/未知分数分布。复核后发现，最初运行的
control 是完全无 VOS，而 treatment 同时加入 VOS 和 rejection BCE，属于多因素同时变化，
因此其 `discovery_report.json` 数字只能作为探索观察，不能归因于 rejection BCE，也不能
与 boundary-only 实验作严格配对结论。

已修正 [`scripts/run_interclass_vos_control.py`](scripts/run_interclass_vos_control.py)，允许
明确配置 control 侧 VOS。修正后的设计两组都固定 seed=44、相同数据划分和训练配置、4 epochs、
nearest-class VOS、`alpha_vos=0.01`、boundary fraction=0.25、同一检测器和 validation-only
95% 已知覆盖率校准；唯一差异为 rejection BCE 权重（control=0，treatment=0.05）。

按“快速结束”要求，配对重跑已在 control 训练中途停止，treatment 尚未启动，没有完整模型或
有效比较指标。**目前不能判断 rejection BCE 有效或无效。**不得引用中间 loss 作为性能证据。
核心测试为 `222 passed`，`git diff --check` 通过。下午继续前先核查是否有完整 control checkpoint；
随后运行：

```powershell
python scripts/run_interclass_vos_control.py --tag vos_boundary_rejection_matched_s44_e4 --pairing-strategy nearest_class --boundary-fraction 0.25 --alpha-vos-rejection 0.05 --control-alpha-vos 0.01 --control-pairing-strategy nearest_class --control-boundary-fraction 0.25 --control-alpha-vos-rejection 0.0
```

完成后联合分析 AUROC、FPR95、OSCR、KS、score overlap、已知接受率、接受后已知准确率和未知拒绝率；
只有拒绝率上升不算核心问题改善。过程记录见
[`analysis/vos_boundary_rejection_matched_s44_e4_status_20261018.md`](analysis/vos_boundary_rejection_matched_s44_e4_status_20261018.md)。本轮未上传 GitHub。
### 2026-10-18：source-gradient VOS 逐未知类别误接收复核

对已有 seed=44/123、detached/source-gradient 四组 discovery detail 做了
**仅事后描述**的逐未知类别误接收审计；没有使用测试标签训练、选模型、校准或调阈值。
每组 4,000 个未知测试样本（每个未知类 100 个）。source-gradient 的未知误接收率
在 seed=123 从 58.33% 降到 53.20%，但在 seed=44 从 50.53% 升到 53.80%，仍是
seed-sensitive。四组 top-10 高误接收类别的交集只有 `bus`；类别的排名和梯度开关
带来的变化方向大多不稳定。因此不能用这些测试错误直接构造类条件训练权重，也没有
证据认为少数固定类别足以解释整体重叠。source-gradient VOS 的第二 seed 复核已完成，
不再继续该分支或扫权重，默认保留 detached 路径。

后续应只从训练/验证可合法获得的信号出发，先审计类条件边界风险代理及已知污染，再做
单因素配对实验；同时检查 mixed-pool 协议和表示学习目标，不把单点未知拒绝率作为成功标准。
完整方法、数字、限制和下一步见
[`analysis/vos_source_gradient_classwise_audit_s44_s123_20261018.md`](analysis/vos_source_gradient_classwise_audit_s44_s123_20261018.md)
及 [`analysis/vos_source_gradient_compare_s123_e4_20261018.md`](analysis/vos_source_gradient_compare_s123_e4_20261018.md)。
### 2026-10-18：匹配 teacher 的 split-protocol 对比（seed=44/123 方向复现）

前一轮因 semantic-isolated teacher 的类别头/原型不能用于 semantic-hard 而中止；之后使用同一 teacher 配置模板分别重训两种 split 的 teacher，再用同一 student/discovery 配置完成配对对比。现在已在 seed=44 和 seed=123 完成两次配对复核；各次均固定 teacher 5 epochs、student 4 epochs、同一 detached-VOS 配方和 discovery/calibration 配置；两个协议均为 60 known / 40 novel，已知验证集单独校准到约 95% coverage。每个 seed 内除类别 split 及其匹配 teacher 训练外，student/discovery 配置一致，测试标签未用于训练、选择或校准。估计量是“类别划分 + 对应 teacher 重训”的端到端协议敏感性，不是只改变 split 的因果效应；短训练预算且只有两个 seed，仍属于诊断性复核，不是最终性能结论。

| CIFAR-100 划分 | AUROC | FPR95 | OSCR | 测试已知接受率 | 测试未知拒绝率 | 接受后已知准确率 | score KS | unknown below known-q95 overlap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| semantic-isolated（coarse superclass 不共享） | 0.89186 | 0.38717 | 0.65143 | 94.20% | 49.45% | 72.61% | 0.63267 | 53.53% |
| semantic-hard（20 个 superclass 全共享） | 0.79051 | 0.60667 | 0.59306 | 93.68% | 28.23% | 72.14% | 0.43450 | 75.25% |

seed=123 的独立配对复核（相同 5/4 epoch 预算及验证集 95% known-coverage 校准）：

| CIFAR-100 划分 | AUROC | FPR95 | OSCR | 测试已知接受率 | 测试未知拒绝率 | 接受后已知准确率 | score KS | unknown below known-q95 overlap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| semantic-isolated（coarse superclass 不共享） | 0.89048 | 0.40883 | 0.63757 | 95.62% | 43.75% | 70.82% | 0.62350 | 51.98% |
| semantic-hard（20 个 superclass 全共享） | 0.78111 | 0.64683 | 0.59025 | 95.00% | 24.53% | 72.68% | 0.41825 | 75.45% |

两次配对中，semantic-hard 相较 isolated 的方向完全一致：AUROC 分别低 `0.10135/0.10937`，FPR95 高 `0.21950/0.23800`，KS 低 `0.19817/0.20525`，unknown-below-known-q95 overlap 高 `21.72/23.47` 个百分点，95% 校准工作点的未知拒绝率低 `21.22/19.23` 个百分点；接受后已知准确率没有相应下降（hard 分别高 `0.47/1.86` 个百分点）。这支持一个重要诊断：**数据协议及 known/novel 类别的语义关系显著影响检测难度，semantic-isolated 的结果不能代表同 superclass 内细粒度未知类别的难题。** 两 seed 的方向复现增加了该诊断的可信度，但这不是算法改进，也不能据短预算、两个 seed 推断普遍效应大小。

对 semantic-hard 的 discovery detail 做了额外事后错误分解（仅描述测试集，不参与训练/校准/选择）：4,000 个未知测试样本中有 2,871 个被接受为已知；40 个未知细类全部都出现误接收，各类误接收率范围为 39%–94%，中位数 74.5%。最高的几个细类也不是唯一来源，误接收分散到所有 novel 类别。误接收样本的已知预测较集中但非单一类别：排名前 5 的已知预测类覆盖 24.2%，前 10 覆盖 38.3%。因此这不只是少数异常未知类或一个已知输出类造成的局部问题，而是 semantic-hard 下较普遍的分数/表示重叠，同时存在细类难度差异。该汇总使用保存的 `raw_labels` 还原未知细类；报告中的 open-set `true_label=-1` 是未知标签占位符，不能拿它做细类分析。

seed=123 的事后细类审计与 seed=44 一致（只作测试集描述，不参与训练/校准/选择）：semantic-isolated 误接收 `2,250/4,000` 个未知样本（56.25%），semantic-hard 为 `3,019/4,000`（75.48%）；两种 split 的 40 个未知细类都全部出现误接收。各类误接收率中位数分别为 60.0% 和 75.5%（范围 17%–86%、49%–94%）。hard 条件下 top-5/top-10 已知预测类只覆盖 19.4%/33.8% 的误接收，进一步说明不是少数未知细类或单一已知输出类导致。seed=44 的对应 hard 审计为 40/40 类均有误接收，中位数 74.5%，top-5/top-10 覆盖 24.2%/38.3%。

核心问题仍未解决：semantic-hard 的已知与未知分数分布重叠明显，且在已知验证集约 95% 覆盖校准下测试未知拒绝率只有 28.23%（seed=44）/24.53%（seed=123），同时接受后已知准确率并未显著下降。因此差异主要不能用“阈值设得保守”解释；更符合细粒度语义相近未知类广泛进入已知类决策区域的表现。不要据此调阈值，也不要用测试标签选择损失。后续优先级：

1. 若需把协议效应量化为稳健估计，增加预先固定的 seed 配对复核，保持各臂训练配方、校准和预算匹配；否则不要继续重复同一类短跑。
2. 在不使用测试标签训练或选择的前提下，对 semantic-hard 的 validation/train 误差代理按未知细类语义、最近已知类及特征邻域做分析，检查模型是否学到局部近邻混淆；测试细类审计仅作最后的描述性确认。
3. 再在 semantic-hard 上开展一次只变一个因素的类条件拒识/表示间隔实验，监督信号必须来自训练集或合规验证集；按 AUROC、FPR95、OSCR、score overlap、95% known coverage 下未知拒绝率及已知效用联合评估，semantic-isolated 保留为较容易协议对照。

结果文件：seed=44 [`analysis/split_protocol_matched_teacher_s44_e4_20261018_v2_summary.json`](analysis/split_protocol_matched_teacher_s44_e4_20261018_v2_summary.json)，seed=123 [`analysis/split_protocol_matched_teacher_s123_e4_20261018_summary.json`](analysis/split_protocol_matched_teacher_s123_e4_20261018_summary.json)；配对运行脚本：[`scripts/run_split_protocol_sensitivity.py`](scripts/run_split_protocol_sensitivity.py)。可复跑的只读细类误接收审计为 [`scripts/analyze_split_protocol_errors.py`](scripts/analyze_split_protocol_errors.py)，seed=44/123 的四个输出分别为 [`analysis/split_protocol_semantic_isolated_errors_s44_20261018.json`](analysis/split_protocol_semantic_isolated_errors_s44_20261018.json)、[`analysis/split_protocol_semantic_hard_errors_s44_20261018.json`](analysis/split_protocol_semantic_hard_errors_s44_20261018.json)、[`analysis/split_protocol_semantic_isolated_errors_s123_20261018.json`](analysis/split_protocol_semantic_isolated_errors_s123_20261018.json)、[`analysis/split_protocol_semantic_hard_errors_s123_20261018.json`](analysis/split_protocol_semantic_hard_errors_s123_20261018.json)。运行示例：`python scripts/analyze_split_protocol_errors.py --detail runs/<protocol>_discover/discovery_detail.json --split splits/protocols/cifar100_60_40_<protocol>.json --output analysis/<report>.json`。上一轮中止原因与无效的部分结果仍记录在 [`analysis/split_protocol_sensitivity_pilot_20261018.md`](analysis/split_protocol_sensitivity_pilot_20261018.md)，不得将其单臂结果当作协议比较证据。

### semantic-hard 冻结 checkpoint 分数族对照（seed=123；无 score 替代方案胜出）

为避免因 semantic-isolated 上的历史结果外推到 hard split，本轮固定 seed=123 semantic-hard student checkpoint、mixed discovery pool、测试样本与聚类关闭配置，只比较现有分数族，并用已知验证集约 95% coverage 校准；没有重训 student，测试标签没有用于校准或选分数。当前 `feature_rejector` 最好：AUROC/FPR95/OSCR=`0.78111/0.64683/0.59025`，未知拒绝率 `24.53%`；normalized entropy + prototype=`0.69923/0.73950/0.55937`、拒绝率 `9.80%`；normalized entropy + diagonal Mahalanobis=`0.67227/0.82433/0.52084`、拒绝率 `12.25%`；known support=`0.69601/0.75100/0.54051`、拒绝率 `12.90%`。因此没有证据支持替换或叠加这些弱分数，继续堆分数/调阈值不是当前优先方向；但该冻结 checkpoint 分数审计也不是训练算法比较，不能据此断言其他表示或训练目标无效。semantic-hard 未知拒绝仍很低，下一步应回到训练/验证可获得信号上的局部表示几何与污染控制，再做单因素训练配对实验。完整条件和局限见 [`analysis/semantic_hard_score_audit_s123_20261018.md`](analysis/semantic_hard_score_audit_s123_20261018.md)，运行入口为 [`scripts/run_score_mode_audit.py`](scripts/run_score_mode_audit.py)，各模式结果位于 `runs/split_hard_score_audit_s123_20261018_<score>/`。

随后在 semantic-hard 的 seed=44/123 冻结 checkpoint 上探索拒识器候选加权：保持完整 mixed pool、候选比例 25%、候选权重 2、known prior 和其余设置相同，只比较 `weighted_boundary` 下 `prototype_boundary` 与 `confident_boundary`。prototype-boundary 两 seed 的 AUROC/FPR95/OSCR 均优于 confident-boundary；相对原全池 rejector，AUROC 分别 `+0.00541/+0.01290`、FPR95 分别改善 `0.01567/0.03467`，但 validation-calibrated 未知拒绝率变化为 `+2.35/-0.33` 个百分点，未稳定提升。这只是冻结 checkpoint 的 detector/rejector 对照，不是 student 表示改进或核心问题解决。

方法学自检发现：最初只覆写 `rejector_candidate_mode` 的运行保留了 `rejector_pool_selection=all`，因此候选选择逻辑完全未执行，结果与基线相同；该次运行是惰性参数 wiring 检查，不是有效实验。之后才用两臂均为 `weighted_boundary` 的配对对照。另需降低证据等级：候选池审计报告了候选后 pool-label 污染率/召回，虽然这些标签没有进入模型或自动筛选，但其结果影响了人工优先测试哪一种候选规则；因此本次测试比较属于探索性、存在人工选择路径，不能作为未触碰测试集的确认结论，也不能据此改默认。配对 bootstrap 的 AUROC 区间仅描述固定 checkpoint 的测试样本不确定性；其未知拒绝区间使用每次重采样的测试已知标签重算 95% 阈值，不代表 validation-only 部署校准，不据此声称拒识收益。

结论：prototype-boundary 是较值得独立复核的方向，但目前最多是排序指标的弱正向信号，未知拒绝率没有跨 seed 稳定改善。暂不更改默认策略，也不继续用当前测试集扫候选权重/模式。若继续，应预先固定新的 seed/split 和一项候选比较，仅依据训练/验证可获得且不含隐藏 pool 标签的规则定义实验；报告排序、验证校准工作点、known utility，并把测试集留作最终一次确认。详见 [`analysis/semantic_hard_score_audit_s123_20261018.md`](analysis/semantic_hard_score_audit_s123_20261018.md)，池审计及 bootstrap 文件链接见该报告。

### 历史记录：数据划分协议敏感性实验最初被初始化 checkpoint 阻断（后续已完成配对）

本轮想检验核心重叠是否依赖 CIFAR-100 的类别划分：对比 `semantic_isolated`
（12 个完整 coarse superclass 为已知、8 个为未知）和 `semantic_hard`
（每个 superclass 内 3 个已知细类、2 个未知细类），固定 seed=44、4 epochs、
detached-VOS 配方、mixed discovery pool、检测器和 validation-only 95% known-coverage
校准。测试标签不用于训练、选模型或校准。

在最初这次尝试中，该对比**没有完成，不能作协议效果结论**。isolated 臂完成了独立运行，但 hard 臂加载
已有 `semantic_isolated_full_s123_disjointcal_teacher/teacher.pt` 时，训练代码正确发现其
60 类分类头及原型的 `known_classes/novel_classes` 与 semantic-hard split 不匹配并报错。
绕过检查或复用该 teacher 都会造成错误的类别头映射，不能接受。虽然本地有
`semantic_hard_teacher_s44/teacher.pt`，但它的教师训练 batch size、验证/测试限制及
calibration ratio 与原 isolated teacher 不同，直接替换会引入训练处方混杂。isolated 单臂
结果不作为跨协议证据，hard 臂没有有效训练结果。

当时增加了 [`scripts/run_split_protocol_sensitivity.py`](scripts/run_split_protocol_sensitivity.py)，
用 checkpoint 元数据检查阻止了不兼容 teacher 被错误复用。随后已按同一配置模板分别重新训练
两种协议的 teacher，并完成两臂配对；最新数据及解释以本节之前的“匹配 teacher 的 split-protocol
对比完成”记录为准。该对比衡量“协议 + 相匹配 teacher 训练”的端到端差异；若要单独识别
split 的因果效应，需要预先定义不依赖类别编号的 split-agnostic 初始化。详细记录见
[`analysis/split_protocol_sensitivity_pilot_20261018.md`](analysis/split_protocol_sensitivity_pilot_20261018.md)。
最初中止轮次的部分结果不用于协议结论；后续完整配对在 seed=44/123 各完成一次，但仍是短训练预算下的两 seed 诊断结果，不据此宣称 loss 有效或算法问题已解决。

### 2026-10-19：seed=2026 prototype-boundary rejector 复核完成

为检查此前探索性 `prototype_boundary + weighted_boundary` 的排序指标改善能否在新训练 seed 上复现，预先规划了 semantic-hard seed=2026 的单模型实验：5 epoch teacher、4 epoch student；同一冻结 student、mixed discovery pool、known prior 和 validation-only 95% known-coverage 校准下，只比较 all-pool 与 prototype-boundary weighted rejector（候选比例 0.25、权重 2.0）。联合观察 AUROC、FPR95、OSCR、校准工作点未知拒绝、已知效用和分数重叠；测试集不参与训练、校准或方法选择。

此前一次运行曾在 teacher 阶段中断，未产生结果；本次从头完成 5 epoch teacher、4 epoch student，并在同一冻结 student 上运行两臂。检查保存配置后确认两臂共用 seed=2026、semantic-hard split、mixed pool（5400，known prior=0.2）、student checkpoint、`feature_rejector`/NNPU、`support_augmented` 特征和 validation-only 95% known-coverage 校准。唯一有意改变的因素是 rejector pool treatment：all pool 对比 weighted prototype-boundary（候选比例 0.25、权重 2.0）。测试集没有用于训练、校准或调参；由于候选规则曾由旧探索性测试诊断优先选出，本次仍是探索性复核，而非独立确认。

| Rejector | AUROC | FPR95 | OSCR | 已知接受率 | 未知拒绝率 | 接受后已知准确率 | KS | unknown below known-q95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all-pool | 0.78433 | 0.63783 | 0.58743 | 95.28% | 23.60% | 71.58% | 0.43133 | 75.35% |
| prototype-boundary weighted | **0.79406** | **0.59983** | **0.59312** | 95.18% | **26.20%** | 71.67% | 0.43533 | **73.05%** |

该 seed 上 prototype-boundary 方向有一致但幅度有限的正向点估计：AUROC `+0.00973`、FPR95 改善 `0.03800`、OSCR `+0.00569`、工作点未知拒绝率 `+2.60` 个百分点；已知接受率只下降 `0.10` 个百分点，接受后已知准确率 `+0.09` 个百分点。因此这次拒绝率提升不像是通过大幅误拒已知样本换来的。分数分布重叠也仅小幅缓解：KS `+0.00400`，unknown-below-known-q95 比例 `−2.30` 个百分点；仍有 73.05% 的未知分数低于已知 q95，分布仍显著重叠。校准集实际已知接受率约 94.94%，测试已知接受率约 95.18%，符合预设工作点附近的预期。

判断：这是比此前冻结 checkpoint 上的单次弱信号更有希望的复核，但只在一个新训练 seed、一个固定类别 split 上运行一次，且候选规则有历史测试诊断导致的人工优先选择，证据仍不足以改变默认设置或宣称核心问题已解决。核心的已知/未知重叠依然严重；不要继续在这份测试集上扫候选比例/权重。下一步应预注册新的训练 seed（最好再增加独立类别 split），保持相同训练/评测协议，只确认 all-pool 与此固定 prototype-boundary 配方；报告完整排序、validation-calibrated 工作点、known utility 和 overlap。若不能在独立 seed/split 复现，再停止该 rejector 方向，转向训练期 class-conditional support/outlier 表征目标，而不是再调阈值。

结果明细见 [`analysis/semantic_hard_rejector_seed2026_interrupted_20261019.md`](analysis/semantic_hard_rejector_seed2026_interrupted_20261019.md) 和机器可读汇总 [`analysis/semantic_hard_rejector_seed2026_summary.json`](analysis/semantic_hard_rejector_seed2026_summary.json)；运行入口为 [`scripts/run_semantic_hard_rejector_seed_recheck.py`](scripts/run_semantic_hard_rejector_seed_recheck.py)。

随后使用完全相同的固定配方在 seed=2027 重复一次（5/4 epoch，语义划分、pool 规格和拒识器设置不变；两臂仍共用各自 seed 的 student）。prototype-boundary 相对各 seed 内 all-pool 的差值如下：

| Seed | AUROC Δ | FPR95 Δ（负向为改善） | OSCR Δ | 未知拒绝率 Δ | 已知接受率 Δ | KS Δ | unknown below known-q95 Δ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2026 | +0.00973 | −0.03800 | +0.00569 | +2.60 pp | −0.10 pp | +0.00400 | −2.30 pp |
| 2027 | +0.00705 | −0.03150 | +0.00634 | +0.625 pp | −0.083 pp | +0.01000 | −0.525 pp |
| 2028 | +0.00805 | −0.02783 | +0.01258 | −0.425 pp | −0.383 pp | +0.01258 | +2.075 pp |
seed 2028 的配对条件、完整指标和后续判断见 [`analysis/semantic_hard_rejector_seed2028_recheck_20261019.md`](analysis/semantic_hard_rejector_seed2028_recheck_20261019.md)；机器可读汇总见 [`analysis/semantic_hard_rejector_seed2028_summary.json`](analysis/semantic_hard_rejector_seed2028_summary.json)。

**三 seed 复核后的修订结论：** AUROC/FPR95/OSCR 排序指标均同向小幅改善，但 validation-calibrated 未知拒绝变化依次为 `+2.60/+0.625/−0.425 pp`；unknown-below-known-q95 overlap 在 seed 2028 反而恶化 `+2.075 pp`。所以排序收益没有稳定转化为工作点未知拒绝收益，不能认为核心重叠已解决。三次共用 semantic-hard 类别划分，且候选方向由历史探索引出，证据仍属探索性；停止在该测试集扫参，不改默认。下一步优先做训练期 class-conditional support/outlier 表征实验：只用 known train labels 建立类别条件支持区域，以预先固定的训练/验证代理确定 hard-boundary 样本；mixed pool 伪未知须 label-free 保守筛选并报告候选污染敏感性，不得用测试标签或事后诊断挑样本、权重。训练目标与 rejector 后处理分开配对评估，联合考察局部邻域、排序、固定 coverage 下拒识、known utility。

两个 seed 的排序指标方向一致，已知接受率均约 95%，接受后已知分类准确率没有明显损失；但工作点未知拒绝率的收益从 `+2.60 pp` 缩小到 `+0.625 pp`，且两个 seed 中未知分数仍分别有 `73.05%` 和 `74.225%` 低于已知 q95。故结论是“值得继续做一次预注册多 seed/独立 split 确认，但收益幅度有限，核心重叠未解决”，而非稳健有效或可改默认。此两次复核共用固定 semantic-hard 类别划分，且方向曾被历史测试集诊断影响；它们不是完全独立的确认性证据。下一步若继续，只做固定配置的额外独立 seed/split 复核，不扫参数；若实际目标是减少重叠，应另立训练期 class-conditional support/outlier 表征实验并与此拒识器后处理分开评估。

### 2026-10-19：训练期 shared-feature kNN support-boundary 单因素筛查

为执行上述训练期 class-conditional support 方向，固定 semantic-hard split、seed=2029、4 epochs、同一 split-compatible teacher、mixed pool 5,400（known prior 0.2）、候选与 cross-view gating、feature rejector 及 known-validation-only 95% coverage 校准，只比较 `alpha_discovery_knn_boundary=0` 与 `0.1`。两臂均显式关闭独立 rejection-boundary 和 rejection-kNN loss。训练历史确认 treatment 的 kNN loss 和对应梯度均非零，因此这次确实执行了目标函数，而非仅配置开关。

结果是混合且幅度有限：AUROC `0.79636 -> 0.79578`（−0.00058），FPR95 `0.61367 -> 0.60883`（改善 0.00483），OSCR `0.58346 -> 0.59401`（+0.01055），95% validation-calibrated 工作点的未知拒绝率 `26.50% -> 27.68%`（+1.18 pp），接受后已知准确率 `70.13% -> 71.74%`（+1.61 pp）。但 KS 几乎不变（−0.00058），unknown-below-known-q95 overlap 从 `72.500%` 到 `72.525%`，没有改善；测试已知接受率为 95.23%/94.88%。因此不能把工作点拒绝率上升解读为分布重叠解决。

机制审计还显示 treatment 的 cross-view 候选 gate 最终仅选中约 17.3% 的 mixed discovery pool；训练日志中只用于审计、不会进入 loss/gate/阈值/优化器决策的池标签统计显示，入选集已知污染约 9.0%，但未知召回只有约 19.7%。`discovery_knn_*_selection_rate` 为零是因为 selection-conditional PU 开关关闭，不代表没有候选入选；本轮应看 `feature_candidate_*` 审计字段。该信号提示候选未知覆盖率可能限制训练损失效果。下一步优先研究预先固定的 label-free 候选规则如何提升未知边界覆盖，同时用训练已知样本控制误选，并严格隔离训练池诊断标签，不得使用测试标签或诊断标签进行筛选与调参。

**决策：**不改默认，不在测试集调 kNN 权重。该单 seed 结果仅为探索性混合信号；结合 kNN bank 使每 epoch 训练明显变慢、核心 overlap 完全未改善，暂不优先做同一 split 的权重扫描。后续转向训练/验证合法的局部边界样本诊断：审计候选选择稳定性、类条件 support 覆盖与 mixed-pool 污染代理，并预先固定 seed/split、校准规则及联合指标；只有排序/overlap 与 coverage-matched 拒识共同改善且 known utility 可接受，才考虑独立复核。完整条件、数值与限制见 [`analysis/semantic_hard_knn_support_train_s2029_e4.md`](analysis/semantic_hard_knn_support_train_s2029_e4.md)，机器可读结果见 [`analysis/semantic_hard_knn_support_train_s2029_e4_summary.json`](analysis/semantic_hard_knn_support_train_s2029_e4_summary.json)。

### 2026-10-19：取消候选 gate 的 full-pool soft-nnPU kNN 对照（seed=2030）

**实验问题与预设对比：**上节候选 gate 对未知样本的召回约为 19.7%，怀疑训练期 kNN 边界损失受候选覆盖不足限制。为隔离该因素，在 semantic-hard split、seed=2030、同一 teacher、4 epochs、同一 5,400 样本 mixed pool（known prior=0.2）、同一其余训练/评估配置下，比较 `alpha_discovery_knn_boundary=0` 与 `0.1`。两臂都关闭 feature/cross-view candidate gating，使用完整 mixed pool 上的 soft-nnPU kNN 边界损失（known prior=0.2、softness=0.05）；拒识器均为 `feature_rejector`，known validation-only 校准到 95% coverage。实验前固定联合观察 AUROC、FPR95、OSCR、校准工作点未知拒绝率、known utility、KS 与 overlap proxy。测试标签没有用于训练、校准或配置选择；结果仅作单 seed 机制筛查。

| full-pool kNN 边界损失 | AUROC | FPR95 | OSCR | 测试已知接受率 | 未知拒绝率（95% known coverage） | 接受后已知准确率 | score KS | unknown below known-q95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 关闭（baseline） | 0.78714 | 0.63800 | 0.58901 | 96.07% | 22.45% | 71.56% | 0.42575 | 73.75% |
| 开启（weight=0.1） | 0.77725 | 0.64617 | 0.58615 | 95.32% | 22.35% | 71.94% | 0.41792 | 76.18% |

Treatment 相对 baseline 的 AUROC `−0.00988`、FPR95 `+0.00817`（变差）、OSCR `−0.00285`，固定 coverage 的未知拒绝率 `−0.10 pp`；KS 虽提高 `0.00783`，但 overlap proxy 反而恶化 `+2.425 pp`。接受后已知准确率只增加 `0.37 pp`，无法抵消开集排序及 overlap 指标的退步。因此本次没有支持“低候选召回是唯一瓶颈”：取消 gate 并让损失接触完整 pool，没有改善核心区分能力。训练日志确认 kNN loss 在四个 epoch 都非零（约 0.057–0.112），梯度范数约 0.59–0.79，effective prior=0.2；处理确实执行，并非配置未接线。full-pool kNN 计算也显著增加时间（该 treatment 约 14 分钟），收益/成本不理想。

**关于梯度量级的补充核查：**日志中的逐损失梯度范数是未乘 loss coefficient 的 raw gradient，不能直接当作最终优化器更新强度。treatment 的 kNN raw encoder 梯度均值约 0.720，CE 均值约 12.372；乘实际 `alpha_discovery_knn_boundary=0.1` 后，kNN 梯度范数约为 CE 的 0.60%。raw kNN 梯度与 CE 的 cosine 均值约 −0.131（与 KD 约 +0.007、SupCon 约 −0.049）；正系数缩放不改变 cosine，但小的相对范数意味着本次失败还不能排除“有效梯度过弱”。这不是将结果解释为单纯调权重问题，而是一个尚待单次检验的机制假设。

**seed=2031 结果：**只改变 kNN loss 系数的配对比较如下。保存配置确认 baseline/treatment 的其余训练、pool、teacher、split 和评估协议相同；calibration 使用 known validation，测试标签未用于训练、校准或选择。

| full-pool kNN 边界损失 | AUROC | FPR95 | OSCR | 测试已知接受率 | 未知拒绝率 | 接受后已知准确率 | score KS | unknown below known-q95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 关闭（baseline） | 0.78630 | 0.63200 | 0.58618 | 93.48% | 29.50% | 71.99% | 0.43567 | 76.38% |
| 开启（weight=0.5） | 0.79365 | 0.60833 | 0.58930 | 94.77% | 26.45% | 71.44% | 0.44125 | 74.40% |

Treatment 的 AUROC `+0.00735`、FPR95 改善 `0.02367`、OSCR `+0.00312`；KS `+0.00558`，overlap proxy 下降 `1.975 pp`。但 validation-calibrated 工作点未知拒绝率下降 `3.05 pp`，已知接受率上升 `1.283 pp`，接受后已知准确率下降 `0.553 pp`。所以这是排序/分布略改善与工作点效用变差的明确权衡，不符合预设的联合成功判据。validation 校准目标是 95%，测试实际 known acceptance 并不保证恰为 95%；报告中必须保留这个泛化差异，不能把测试结果伪称为精确 coverage matching。

梯度记录 raw kNN encoder 范数约 `0.44–0.72`，raw cosine 与 CE 约 `−0.07 至 −0.14`。乘 alpha=0.5 后，加权 kNN/CE 梯度比例随 epoch 约 `1.49%–3.20%`，比 alpha=0.1 高，但仍明显小于主要监督梯度。单 seed 不能据此断言最佳权重，也不能用该测试集选择参数。按预设计划，以完全相同的 alpha=0.5 配方在 seed=2032 做一次固定复核；不扫权重。若工作点 tradeoff 或 overlap 方向不稳定，则停止此分支。结果明细见 [`analysis/semantic_hard_knn_pu_full_pool_s2031_e4_w05_summary.json`](analysis/semantic_hard_knn_pu_full_pool_s2031_e4_w05_summary.json)。

### 固定复核 seed=2032：full-pool kNN weight=0.5 未复制联合收益

严格复用 seed=2031 的 alpha=0.5 配方，只换训练 seed 为 2032，并在该 seed 内与 alpha=0 baseline 成对。split、teacher、4-epoch budget、完整 mixed pool、soft-nnPU 参数、candidate gate 关闭、score mode、known validation-only 95% coverage calibration 均保持不变。两臂训练和 discovery 均完成，保存配置相符，测试标签未进入训练、校准或选择。

| seed=2032 | AUROC | FPR95 | OSCR | 测试已知接受率 | 未知拒绝率 | 接受后已知准确率 | score KS | unknown below known-q95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.78935 | 0.62717 | 0.58806 | 95.00% | 25.95% | 71.46% | 0.43200 | 73.93% |
| full-pool kNN weight=0.5 | 0.78804 | 0.59633 | 0.58857 | 94.95% | 23.025% | 71.25% | 0.43867 | 77.15% |

相对 baseline，AUROC `−0.00131`，FPR95 改善 `0.03083`，OSCR `+0.00052`；但工作点未知拒绝率下降 `2.925 pp`，接受后已知准确率下降 `0.208 pp`，KS 提高 `0.00667`，而 overlap proxy 恶化 `3.225 pp`。保存训练历史确认 kNN 项持续产生非零梯度；乘 alpha=0.5 后，kNN/CE encoder 梯度比例约 `0.93%–3.25%`，但这仍没有转化为稳定的分布与工作点收益。

**两 seed 联合判断：**seed=2031 的 AUROC/OSCR/KS/overlap 点估计略正向，但未知拒绝率 `−3.05 pp`；seed=2032 的工作点未知拒绝率 `−2.925 pp`、overlap `+3.225 pp`，AUROC 也微降。只有 FPR95 两 seed 都改善，其他关键指标并未共同改善。因此“alpha=0.1 时梯度过弱”并不足以解释失败；增至 0.5 也没有达到预设联合成功标准。**停止 full-pool soft-nnPU kNN 权重路线，不改默认、不继续扫权重。**这是两个训练 seed 的探索性配对，不是跨 split 的确认性结论；其意义是该方法当前不值得投入更多算力，而不是证明 kNN support 方法在所有任务上都无效。

后续优先转向共享表征与拒识支路的机制审计：从保存日志核对“raw gradient × loss coefficient”的真实量级、不同目标梯度夹角，并区分梯度作用于 shared encoder、classifier 还是独立 rejection head；随后依据训练/已知验证数据可合法获得的 class-conditional support 风险，设计一个结构不同的新表征目标。先做梯度/数据流检查和便宜的 smoke test，再决定是否值得跑完整配对训练。评估仍联合报告 AUROC、FPR95、OSCR、score KS/overlap、validation-calibrated 工作点和 known utility，不以阈值或单一指标替代核心目标。

seed=2032 结果明细见 [`analysis/semantic_hard_knn_pu_full_pool_s2032_e4_w05_summary.json`](analysis/semantic_hard_knn_pu_full_pool_s2032_e4_w05_summary.json)；本轮不上传 GitHub。

结果与保存配置见 [`analysis/semantic_hard_knn_pu_full_pool_s2030_e4_summary.json`](analysis/semantic_hard_knn_pu_full_pool_s2030_e4_summary.json)；可复跑脚本为 [`scripts/run_semantic_hard_knn_pu_full_pool_compare.py`](scripts/run_semantic_hard_knn_pu_full_pool_compare.py)。首次运行在 treatment 开始前中断，只留下完整 baseline；随后脚本调整为仅复用两臂均完整的既有产物、遇到不完整目录拒绝覆盖，并安全完成 treatment，因此上表为同一 seed/配置的完整配对结果。本轮未上传 GitHub。

### 2026-10-19 semantic-hard rejection branch CE balance pilot

**实验前假设与对比：**此前 rejection 分支梯度审计显示 known rejection CE 的梯度可能显著强于若干未知侧目标；semantic-isolated 上降低该 CE 的结果有弱正向但不完整的信号。因此在 semantic-hard 上固定 seed=2029、同一 split/teacher、4 epoch、mixed pool、其余训练目标及 detector/discovery/calibration 配置，仅比较 `alpha_rejection_known_ce=1.0`（已有 baseline）与 `0.25`。拒识器为 `feature_rejector + support_augmented`，仅用 known validation 校准到 95% coverage；测试标签不参与训练、选模或校准。训练与评估均使用 RTX 4060 CUDA。依据来源及旧审计见 [`analysis/rejection_branch_gradient_audit_20261013.md`](analysis/rejection_branch_gradient_audit_20261013.md)。

| seed=2029 | AUROC | FPR95（低为好） | OSCR | 测试已知接受率 | 校准工作点未知拒绝率 | 接受后已知准确率 | 全部已知准确率 | score KS | unknown below known-q95 overlap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CE=1.0 | 0.79551 | 0.60517 | 0.59105 | 94.7667% | 25.625% | 71.1748% | 69.6000% | 0.44683 | 74.900% |
| CE=0.25 | 0.80304 | 0.60917 | 0.59326 | 94.7500% | 29.475% | 70.9235% | 69.3833% | 0.46375 | 72.000% |

seed=2029 出现值得固定复核的混合信号后，按原计划在 seed=2030 完成一次 1.0 vs 0.25 配对复核，没有扫描中间权重。结果如下（每个 seed 都只与本 seed 内的 CE=1.0 对照比较）：

| Seed / CE | AUROC | FPR95（低为好） | OSCR | 测试已知接受率 | 工作点未知拒绝率 | 接受后已知准确率 | 全部已知准确率 | KS | overlap proxy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2029 / 1.0 | 0.79551 | 0.60517 | 0.59105 | 94.7667% | 25.625% | 71.1748% | 69.6000% | 0.44683 | 74.900% |
| 2029 / 0.25 | 0.80304 | 0.60917 | 0.59326 | 94.7500% | 29.475% | 70.9235% | 69.3833% | 0.46375 | 72.000% |
| 2030 / 1.0 | 0.77163 | 0.65100 | 0.58540 | 95.4833% | 20.900% | 72.2290% | 70.9333% | 0.40242 | 77.475% |
| 2030 / 0.25 | 0.78349 | 0.63850 | 0.58853 | 94.8667% | 26.250% | 72.0309% | 70.6833% | 0.42092 | 74.350% |

在最初两个训练 seed（2029/2030）上，AUROC、OSCR、KS、overlap proxy 和 validation-calibrated 工作点未知拒绝率方向一致改善；FPR95 在 seed=2030 改善、seed=2029 略退。测试已知接受率变化较小，known accuracy 下降约 `0.2–0.25 pp`。但代码审计后来发现 semantic-hard split 生成器当时固定选取每个 superclass 排序后的前三类，因此这两个 seed **只是训练初始化不同，类别 split 并不独立**，不能把它们当作跨 split 复现。完整条件、产物位置见 [`analysis/semantic_hard_rejection_ce_balance_s2029_e4_20261019.md`](analysis/semantic_hard_rejection_ce_balance_s2029_e4_20261019.md)；运行脚本 [`scripts/run_rejection_ce_balance_pilot.py`](scripts/run_rejection_ce_balance_pilot.py)。

### semantic-hard split 生成器修复与独立类别划分复核（2026-10-19）

**审计发现：** `scripts/make_cifar100_splits.py` 原先虽然接收 `seed`，semantic-hard 却固定取每个 coarse superclass 排序后的前三个 fine class。现已修正为由独立 seeded RNG 在每个 superclass 内抽取 3/5 类；每组仍为 3 known / 2 novel，random 与 semantic-isolated 生成逻辑不变，现有 split JSON 未覆盖。新增测试确认相同 seed 可复现、不同 seed 会改变 class assignment，且每组数量仍正确。当前旧 semantic-hard 文件保留作为历史协议；新生成器创建的 seed-specific 文件构成新的、明确标记的协议版本，不应与旧版混写。

使用 seed=2040 生成独立类别 split（60 known/40 novel），其 known 类与旧 hard split 仅重合 36/60；在该 split 上重新训练匹配的 5-epoch teacher，再按预注册方案只比较 CE=1.0 与 0.25，学生 4 epochs，其余训练/拒识/验证校准配置固定。测试标签不用于训练、选模、校准或权重选择。

| seed=2040 新类别 split | AUROC | FPR95（低为好） | OSCR | 测试已知接受率 | 工作点未知拒绝率 | 接受后已知准确率 | 全部已知准确率 | KS | overlap proxy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CE=1.0 | 0.80441 | 0.61100 | 0.60227 | 95.1833% | 25.250% | 71.9664% | 70.3167% | 0.46442 | 73.725% |
| CE=0.25 | 0.81219 | 0.57067 | 0.60907 | 96.1167% | 24.025% | 72.0999% | 70.8500% | 0.47183 | 71.700% |

独立 split 上 AUROC `+0.00778`、FPR95 改善 `0.04033`、OSCR `+0.00680`、KS `+0.00742`、overlap proxy 降低 `2.025 pp`，已知效用没有下降；但校准工作点未知拒绝率反而下降 `1.225 pp`。因此跨两个类别 split，降低 known CE 的排序/分布尾部信号有一定一致性，但**不能稳定提高固定 validation-known-coverage 下的未知拒绝率**。新 split 仍有 `71.7%` 未知分数低于 known q95，核心重叠仍突出。这条方法不能宣称有效解决核心问题，不改默认、不继续用测试指标调权重；下一步应先从训练与已知验证数据分析“ranking/overlap 改善为何未转成工作点收益”，再决定是否另设预注册训练目标。详细数值、seed=2029/2030/2040 条件与产物见 [`analysis/semantic_hard_rejection_ce_balance_s2029_e4_20261019.md`](analysis/semantic_hard_rejection_ce_balance_s2029_e4_20261019.md)。新 split 文件：`splits/semantic_hard/seed2040/cifar100_60_40_semantic_hard.json`；复跑入口：[`scripts/run_semantic_hard_ce_balance_independent_split.py`](scripts/run_semantic_hard_ce_balance_independent_split.py)。本轮未上传 GitHub。

### semantic-hard 第二个独立类别 split 复核（seed=2041，2026-10-20）

针对 seed=2040 上“排序与 overlap 有改善，但工作点未知拒绝率下降”的混合结果，预先固定再做一次独立 split 配对复核：seed=2041、匹配 5-epoch teacher、学生 4 epochs、同一 mixed pool 与拒识/发现配置，唯一目标因素仍为 `alpha_rejection_known_ce=1.0 vs 0.25`，只用 known validation 校准至 95% coverage。最终测试标签只用于描述性评估。保存的训练配置核对确认除目标系数、输出路径及 validation 派生 checkpoint 字段外无其他配置差异。

| seed=2041 新类别 split | AUROC | FPR95（低为好） | OSCR | 测试已知接受率 | 工作点未知拒绝率 | 接受后已知准确率 | 全部已知准确率 | KS | overlap proxy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CE=1.0 | 0.79098 | 0.61367 | 0.58286 | 93.883% | 28.625% | 70.939% | 68.733% | 0.44192 | 75.075% |
| CE=0.25 | 0.79337 | 0.60417 | 0.58375 | 94.967% | 24.875% | 70.762% | 69.100% | 0.43983 | 75.275% |

**判断：** 排序指标仅小幅改善；KS 几乎不变，overlap proxy 反而恶化 `0.2 pp`。最重要的是工作点未知拒绝率下降 `3.75 pp`，尽管测试已知接受率增加 `1.083 pp`；两臂 validation calibration 均为 `94.977%`。因此降 CE 未通过预先设定的工作点复核标准，停止继续做该系数的测试集驱动试验，不改默认；约 `75%` 未知分数仍低于 known q95，核心重叠没有解决。后续转向训练期 class-conditional 局部几何与保守、label-free 候选选择，先审计训练/验证代理能否识别边界样本，再预注册单因素目标比较，联合看工作点拒识、known utility、排序和 overlap，并保留未触碰的最终测试协议。详细实验条件、报告路径见 [`analysis/semantic_hard_rejection_ce_balance_s2029_e4_20261019.md`](analysis/semantic_hard_rejection_ce_balance_s2029_e4_20261019.md)；split 为 `splits/semantic_hard/seed2041/cifar100_60_40_semantic_hard.json`。本轮未上传 GitHub。

### semantic-hard training-pool 候选 gate 的 fine-class 覆盖审计（seed=2041，2026-10-20）

（旧版随机 MC-dropout 审计结果，已由下方“审计更正”取代；这里只留历史上下文。）为弄清候选 gate 是否真的覆盖未知边界，而不只看总体 purity，在同一冻结 CE=1.0 student、同一 5,400 样本训练期 mixed pool（known prior=0.2）上，对七种现有 label-free selector 做事后标签审计；pool label 仅用于计算污染与 per-class recall，不参与 selector、训练、校准或方法选择，最终 test 未被访问。25% 预算的随机选择期望 novel recall 为 25%；entropy+uncertainty 为 `28.43%`，distance consensus `28.75%`，prototype/support boundary 约 `28.3–28.4%`，也只有约 `3.2–3.8 pp` 绝对提升。总体 known contamination 为 `8.0–9.85%`。按 40 个 novel fine class 分解后更明显：entropy+uncertainty 的 median recall `29.03%`，最低 class 只有 `2.63%`；consensus 最低 `0.88%`；所有 selector 最低类 recall 都低于 `5%`。因此候选的总体纯度会掩盖严重的类别覆盖不均，当前 gate 并未可靠覆盖全体 novel 类边界；但这仍是单个冻结模型的机制审计，不等价于证明 class-balanced gate 一定能提升最终测试指标。

**后续决定：** 不依据这次使用隐藏 pool 标签做过的事后审计调 selector，也不直接把标签喂入训练。下一步可研究仅按已知模型预测类别/类条件 support 形成的 label-free 候选配额；先在同一冻结训练池上核对最低分位的 per-class coverage 与 known contamination，再决定是否进行预注册的单因素训练配对。由于选样会改变 PU prior，若继续用 PU loss 必须同时审计 selection-conditional 风险校正，不能默认原先验仍适用。完整指标和限制见 [`analysis/semantic_hard_candidate_classwise_audit_s2041_20261020.md`](analysis/semantic_hard_candidate_classwise_audit_s2041_20261020.md) 与机器可读结果 [`analysis/semantic_hard_candidate_pool_audit_s2041_20261020.json`](analysis/semantic_hard_candidate_pool_audit_s2041_20261020.json)。本轮只更新审计代码和文档，未上传 GitHub。

（旧版随机 MC-dropout 结果，已作废。）随后在同一冻结 seed=2041 checkpoint 上做了固定预算的 class-balanced selector 机制筛查：按预测 known class 分 bin，每个 bin 分配相等候选配额，bin 内按 entropy+uncertainty 排序，剩余名额由全局风险分补足。选择 pool 的 25% 后，最差 novel-class recall 从 `2.63%` 升至 `4.39%`，但 median recall 从 `29.03%` 降至 `28.08%`、总体 novel recall 从 `28.43%` 降至 `27.50%`，known contamination 从 `9.04%` 升至 `12.00%`。尾部只有有限改善且污染上升 2.96 pp，未达到预设共同标准；没有接入训练，也不值得直接跑完整训练。可继续探索的不是“均匀配额”本身，而是用独立 known validation 的各预测类风险分布校准每类选择阈值/配额，目标是在控制 known false selection 下改善长尾覆盖；先做纯 label-free 候选机制筛查，之后才考虑训练配对，并正确处理选择导致的 PU prior 变化。该方向仍是假设，不是有效性结论。

（旧版随机 MC-dropout 结果，已作废。）进一步测试了一个区别于均匀配额的规则：只用 known validation 中每个预测类的 entropy+uncertainty 95 分位作为阈值（该类 validation 预测少于 20 个时回退到全局阈值），再应用于同一个 mixed training pool。选中 `15.43%` pool，known contamination `7.44%`、novel recall `17.85%`，较同预算随机选择期望 `15.43%` 高 `2.42 pp`；但 per-class median recall 仅 `17.01%`，最差类仍为 `2.63%`。known validation 各预测类实际接受率为 `91.3–95.1%`，显示 finite/discrete bin 的校准误差；两个 bin 回退到全局阈值。该法通过减少选择量降低污染，却没有修复 class-tail coverage，不接入训练。两种候选分配改动均未达到机制门槛，因此当前停止候选 selector 探索，不跑完整训练；所有 mixed-pool 标签只用于事后审计，未访问最终 test。详情见 [`analysis/semantic_hard_candidate_classwise_audit_s2041_20261020.md`](analysis/semantic_hard_candidate_classwise_audit_s2041_20261020.md)。

**审计更正（2026-10-20）：** 上面首轮候选池数字及 class-balanced/q95 结论已被后续复核取代。审计调用 `extract_outputs(..., mc_samples=1)`，但该 helper 即使只采样一次也会启用随机 MC-dropout；先前将其称为确定性提取有误，导致类别统计复跑变化。现已改为普通 eval 前向，且加入重复提取一致性测试。按两个独立 semantic-hard split 的确定性结果，validation classwise empirical-CDF top-25% 在 seed 2041 将 contamination/novel recall/最差类 recall 从 `9.19%/28.38%/1.75%` 改为 `8.81%/28.50%/4.39%`；但 seed 2040 则从 `6.37%/29.26%/2.73%` 变为 `6.89%/29.10%/2.73%`，没有复现改善。因此该方法不接入训练、不跑完整实验；下一步先审计确定性训练池信号的跨 split 稳定性。更正后报告与 JSON：[`analysis/semantic_hard_candidate_classwise_audit_s2041_20261020.md`](analysis/semantic_hard_candidate_classwise_audit_s2041_20261020.md)、[`analysis/semantic_hard_candidate_pool_audit_s2041_deterministic_20261020.json`](analysis/semantic_hard_candidate_pool_audit_s2041_deterministic_20261020.json)、[`analysis/semantic_hard_candidate_pool_audit_s2040_deterministic_20261020.json`](analysis/semantic_hard_candidate_pool_audit_s2040_deterministic_20261020.json)。旧 JSON 保留供追溯，但不得再作为确定性结果引用。

### 2026-10-20：已知邻域不确定性候选信号复核

为测试候选池中少数 novel 类覆盖过低是否可由“已知特征邻域冲突”改善，在 seed 2040/2041 的冻结 CE=1.0 模型上进行两项纯诊断：已知训练特征的 10-NN 类别投票熵，以及分类器预测类与 10-NN 已知类别投票的不一致比例。每个方法都在相同 5,400 样本 mixed pool 中固定选择 25%（1,350 个）；known 训练标签只构造邻域，pool 标签仅在 selection 完成后计算污染率、整体召回和逐 novel 类召回，不使用最终测试集。

| split | selector | 已知污染率 | novel 总召回 | novel 类召回中位数 | 最差类召回 |
|---:|---|---:|---:|---:|---:|
| 2040 | entropy+uncertainty | 6.37% | 29.26% | 32.22% | 2.73% |
| 2040 | 10-NN 投票熵 | 9.56% | 28.26% | 28.72% | 3.77% |
| 2040 | 分类器—邻域不一致 | 11.26% | 27.73% | 28.13% | 7.02% |
| 2041 | entropy+uncertainty | 9.19% | 28.38% | 26.77% | 1.75% |
| 2041 | 10-NN 投票熵 | 10.15% | 28.08% | 32.32% | 0.88% |
| 2041 | 分类器—邻域不一致 | 11.33% | 27.71% | 29.55% | 1.75% |

两种信号都未通过预设门槛（两 split 最差类都改善、median 下降不超过 1 pp、污染上升不超过 1 pp），因此不接入训练、不跑训练实验、不继续在相同 split 上扫 k 或预算。kNN 不一致信号可能找到 seed 2040 的少数极难类，但明显以更多已知污染和更低总召回/中位召回为代价；seed 2041 没有最差类收益。当前证据表明单一已知邻域模糊度不足以处理 semantic-near unknown 与 hard-known 的重叠。下一步应检查 hard semantic unknown 的数据来源与不同冻结表征下的类尾失败是否持续，而非继续堆叠后验 selector。实现、测试和四份逐样本审计 JSON 见 [`analysis/semantic_hard_knn_candidate_signal_audit_20261020.md`](analysis/semantic_hard_knn_candidate_signal_audit_20261020.md)。该轮是冻结训练池机制诊断，不是训练效果或最终性能结论。

### 2026-10-20：同一拒识 encoder 的跨表征候选覆盖诊断

基于 seed 2040/2041 已有 independent-rejection treatment checkpoint，固定模型、5,400 样本 pool、known 支持标签、cosine kNN `k=5` 与 25%（1,350 个）候选预算，只比较 shared classification features 和 rejection features 两种表征下的 support-distance 排序。pool 标签只在候选形成后计算污染率和逐类召回；没有训练、测试集调参或阈值选择。

| split | 表征 | 已知污染率 | novel 总召回 | novel 类中位召回 | 最差类召回 |
|---:|---|---:|---:|---:|---:|
| 2040 | shared classification | 7.85% | 28.80% | 24.27% | 0.00% |
| 2040 | rejection | 20.81% | 24.75% | 24.10% | 10.89% |
| 2041 | shared classification | 7.78% | 28.82% | 26.45% | 1.75% |
| 2041 | rejection | 19.93% | 25.02% | 24.18% | 10.66% |

rejection 表征确实提高了两 split 的最差类召回（`+10.89/+8.91 pp`），说明它捕捉到 shared 表征遗漏的部分类尾样本；但已知污染率增加 `+12.96/+12.15 pp`，novel 总召回下降 `−4.05/−3.80 pp`，median 也没有稳定提升。未通过预先设定的联合门槛，因此不把该表征用作训练候选 gate，也不据此追加训练。它是一个“尾类敏感但不够选择性”的机制证据，与既有独立拒识 detector 的残余重叠结果一致。停止在 seed 2040/2041 继续调候选排序；后续若有新 hard-unknown 监督，应在新的 semantic-hard split 上验证能否同时保住已知支持和提高类尾召回。详细结果：[`analysis/semantic_hard_representation_candidate_audit_20261020.md`](analysis/semantic_hard_representation_candidate_audit_20261020.md)。

随后只做两种预先固定的 shared/rejection 整合诊断，不扫描权重：50/50 rank fusion 的最差类召回升至 `2.83%/3.51%`，median 升至 `27.02%/28.00%`，但污染上升到 `10.15%/11.26%`（较 shared-only `+2.30/+3.48 pp`），仍不符合门槛。shared-support veto（先要求 shared-space support-distance 为正，再按 rejection-space 距离排序）使最差类召回升至 `11.88%/13.00%`，却将污染推至 `17.85%/17.48%`、总 novel 召回降至 `25.67%/25.79%`。硬 veto 放大了 rejection 表征的低选择性，没有解决 hard-known 混入。由此停止当前双表征 selector 路线，不跑训练，也不在相同 split 上继续融合调参。两 split 的完整方法结果已更新在上述审计报告和 [`analysis/semantic_hard_dual_representation_candidates_s2040_20261020.json`](analysis/semantic_hard_dual_representation_candidates_s2040_20261020.json)、[`analysis/semantic_hard_dual_representation_candidates_s2041_20261020.json`](analysis/semantic_hard_dual_representation_candidates_s2041_20261020.json)。

### 2026-10-20：固定 rank fusion 与 inter-class VOS 独立复核

在确定性候选池审计之后，先做了一个不训练的固定融合诊断：`0.5 × entropy+uncertainty rank + 0.5 × known-support boundary rank`，与原排序在两个相同的 5,400 样本训练池、25% 固定预算下比较。seed=2041 的最差 novel-class recall 从 `1.75%` 到 `1.75%`，seed=2040 从 `2.73%` 到 `2.83%`；同时 median recall 在两个 split 都下降，且污染至少在一个 split 上上升。因此该融合没有通过跨 split 机制门槛，不接入训练、不继续扫融合权重。实现保留在 [`scripts/audit_discovery_candidate_pool.py`](scripts/audit_discovery_candidate_pool.py)，仅用于离线诊断；对应结果为 `analysis/semantic_hard_candidate_pool_audit_s2040_fusion_20261020.json` 和 `analysis/semantic_hard_candidate_pool_audit_s2041_fusion_20261020.json`。

随后把重点转回训练期表征目标，完成了 inter-class virtual outlier（VOS）的独立 semantic-hard 配对复核。两次实验都固定 nearest-class pairing、boundary fraction `0.25`、`alpha_vos=0.01`，只比较 `alpha_vos=0` control 与 treatment；两臂均使用 split-matched teacher、4 epochs、mixed pool、validation-only 95% known coverage。seed=2040 treatment 相对 control 的 AUROC/OSCR/未知拒绝率分别为 `+0.00236/+0.00689/+3.90 pp`，overlap proxy `−2.35 pp`，但 FPR95 `+0.12 pp`、已知接受率 `−0.52 pp`；seed=2041 则 AUROC/OSCR/未知拒绝率为 `−0.00644/−0.01036/−2.40 pp`，FPR95 `+2.33 pp`，已知接受率 `+1.20 pp`，overlap proxy 仍 `−1.80 pp`。训练历史确认 treatment 的 `vos` 和 `vos_rejection` 非零、control 为零，故不是 wiring 失败。结论是：VOS 能在部分 split 上改变分数几何，但不能稳定改善排序和固定覆盖率工作点，当前 synthetic inter-class outlier 与 semantic-hard unknown 不匹配；不改默认、不叠加 rejection BCE、不继续在这两个测试 split 上扫权重。详细报告见 [`analysis/semantic_hard_vos_boundary_replication_s2040_s2041_20261020.md`](analysis/semantic_hard_vos_boundary_replication_s2040_s2041_20261020.md)。下一步停止 selector 融合和该 VOS 配方，转向有更可靠 hard-unknown 结构的训练监督或解耦 rejection representation。

**验证集 CDF 校准复核（2026-10-20）：**在冻结的 seed 2040/2041 independent-rejection checkpoint 上，固定 5,400 样本 mixed pool、25%（1,350）预算、support-distance `k=5`，比较原始 shared/rejection support distance 与按已知验证集预测类别计算的经验 CDF 排序。显式过滤 `is_known=False` 验证项；当前两次验证集均为 2,046 个已知样本、排除 0 个未知项，小于 20 个样本的预测类回退到全局 known-reference。Shared-space CDF 将 median/min novel recall 从 `24.27/0.00%` 提升至 `28.17/0.99%`（2040），从 `26.45/1.75%` 提升至 `28.57/2.63%`（2041），但 contamination 分别上升 `1.26/0.44 pp`，且 novel 总召回略降；超过预设污染上限的 seed 2040 未通过联合门槛。Rejection-space CDF 虽提高最低类召回，但相对 shared baseline 仍有 `+14.00/+11.11 pp` contamination、`−4.38/−3.47 pp` novel 总召回，未修复低选择性。因此不接入训练或默认策略，停止在旧 split 上继续校准/扫参；结论仅支持“类别尺度不均衡会影响尾部覆盖”，不是核心重叠问题的解决方案。审计与判断见 [`analysis/semantic_hard_validation_cdf_dual_representation_s2040_s2041_20261020.md`](analysis/semantic_hard_validation_cdf_dual_representation_s2040_s2041_20261020.md)，逐 seed JSON 为 `analysis/semantic_hard_cdf_candidate_audit_s2040_20261020.json`、`analysis/semantic_hard_cdf_candidate_audit_s2041_20261020.json`。

**同架构 rejection 初始化配对的类别错误诊断（2026-10-20）：**对 seed 2045/2046 已完成的 copied-pretrained/random ResNet18 四个冻结模型做纯事后分析，不改模型、阈值或训练。novel false-accept rate 分别为 `80.05%/78.80%`（seed 2045 copied/random）和 `77.10%/83.20%`（seed 2046）。错误覆盖大量 novel 类，而非稳定集中于少数类；14 个两个 split 都为 novel 的共同类别，其误接纳率跨 split 相关系数仅 copied `0.158`、random `0.001`。这不支持从测试错误派生类权重，也说明初始化的 aggregate ranking 改善并未消除广泛的 novel false acceptance。下一步不做 test-informed 类别加权；候选假设是利用训练集已知标签与 CIFAR-100 coarse taxonomy，做 superclass-aware fine-class margin。数据管线核对确认 CIFAR-100 batch 保留 `raw_labels`，semantic-hard split JSON 提供 `fine_to_coarse`，可仅在 known training rows 上构造映射；实现前仍需做梯度/known-accuracy smoke test，再在新 semantic-hard split 上预注册单因素配对。该假设尚无效果证据。明细见 [`analysis/semantic_hard_classwise_false_accept_s2045_s2046_20261020.md`](analysis/semantic_hard_classwise_false_accept_s2045_s2046_20261020.md) 和 [`analysis/semantic_hard_classwise_false_accept_s2045_s2046_20261020.json`](analysis/semantic_hard_classwise_false_accept_s2045_s2046_20261020.json)；类别映射/趋势只作诊断，绝不用于训练权重或阈值调节。

### 2026-10-20：superclass-aware rejection SupCon 实现与实现级验证

针对上述假设，新增默认关闭的 `--alpha-rejection-superclass-supcon`：在 student 的 rejection embedding 上计算已知类 supervised contrastive loss；同 fine 类是正样本，不同 fine 类是负样本，同 coarse superclass 的负样本固定乘 `2.0`（通过 logit `log(2)` 偏置强化 hard-negative 排斥）。权重 2.0 是预先固定的机制常数，不做 split/test 标签调权；control 使用系数 0，treatment 使用预先固定的非零系数。coarse map 仅由 CIFAR-100 split 的 `known_classes` 与 `fine_to_coarse` 建立，未映射 unknown/test 样本不会进入训练 loss。该选项仅支持 CIFAR-100 且要求 rejection branch 与带 taxonomy 的现存 split 文件。

实现级检查：weight=1 时与已有 SupCon 数值等价；无正样本锚点可安全忽略；unknown/负标签行不会影响 loss；新项对 embedding 有有限、非零梯度；batch/map 错误显式失败。针对性测试 3 项通过，完整 `tests/test_core_behaviors.py` 为 `252 passed`；CUDA 前向/反向 smoke 的 loss 为 `2.99839`、梯度范数 `0.24342` 且均有限，CLI 参数默认关闭。随后已完成下述 control/treatment 配对训练；实现 smoke 仅证明代码路径与梯度可运行，算法效果以配对实验结果为准。

**seed=2047 配对训练结果：**两臂使用同一 split-matched teacher、student 初始 seed、独立 rejection encoder 的 shared-backbone 初始化、mixed pool、训练/检测配置和 known-validation-only 95% coverage 校准；唯一算法变量为 loss 系数 `0` vs `0.1`，coarse hard-negative 权重固定 `2.0`。control/treatment AUROC 为 `0.79128/0.77495`，AUPR `0.69938/0.67651`，FPR95 `0.63150/0.65950`，OSCR `0.58844/0.58369`；校准阈值下 known acceptance `94.650%/94.433%`，unknown rejection `27.750%/25.125%`，unknown-below-known-q95 overlap proxy `73.325%/76.250%`。已知分类 accuracy 基本持平（`70.400%/70.450%`）。日志确认新增 loss treatment 四 epoch 均非零（`2.8387→1.9970`），control 恒为 0；故不是参数未接线。排序、FPR95、拒识工作点和 overlap 均变差，判定该配方本次无效：不设默认、不在该 split 扫权重。结论限于一个 paired seed，taxonomy-aware 已知 sibling 区分并不等价于 semantic-near unknown rejection。应重新审查训练监督是否提供了可用的 unknown-vs-known 信号，再提出不同机制的单因素配对，不把 test 标签用于训练/阈值/选择。详细设置和结果见 [`analysis/superclass_rejection_supcon_s2047_pair_20261020.md`](analysis/superclass_rejection_supcon_s2047_pair_20261020.md)。
## 2026-10-20：拒识表征机制审计——当前“独立分支”仍高度继承共享特征

为避免把 `rejection_projector` 的结构独立误认为任务上的表征独立，本轮没有重新训练或调阈值，而是对已有 semantic-hard seed=2040/2041 VOS checkpoint 做确定性后验审计。固定原 checkpoint、原数据划分和原检测报告；测试集已知/未知标签只用于描述性 probe，不参与训练、模型选择或阈值校准。

| seed | shared participation/rank95 | rejection participation/rank95 | top-10 邻域 Jaccard | shared→rejection R² | rejection→shared R² | shared probe AUC | rejection probe AUC |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2040 | 38.53/251 | 15.66/27 | 0.5320 | 0.9757 | 0.7372 | 0.8081 | 0.8027 |
| 2041 | 40.16/239 | 15.66/28 | 0.5257 | 0.9739 | 0.7444 | 0.7870 | 0.8016 |

这说明当前 `rejection_projector` 虽然参数上独立，但输入仍是共享 encoder 特征，且没有显式的解耦约束；rejection embedding 可以被 shared embedding 线性高度预测，邻域也有约一半重合。因此它更像共享表征的压缩/重参数化，而不是能够独立识别 hard unknown 的拒识空间。另一方面，rejection probe AUC 仍约为 0.80，说明该分支包含有用信息，不应直接删除。最终检测分数与保存的 `feature_rejector_score` 相关系数为 1.0，确认本审计针对的就是实际 rejector 分数。

本轮结论不是继续调阈值，也不是把高拒绝率当作成功；下一步做一个单因素训练试验：在保留 rejection known-class CE 和现有检测协议不变的前提下，加入 shared/rejection normalized feature 的 known-only cross-covariance decorrelation loss，直接测试能否减少表征复制并降低已知/未知重叠。成功必须同时满足两个预先固定 split 的排序/重叠指标改善，并且不能以降低 known acceptance 或 accepted-known accuracy 换取未知拒绝率；否则停止该方向，转向真正独立的 rejection encoder 或数据协议修正。

详细报告：[`analysis/rejection_representation_audit_s2040_s2041_20261020.md`](analysis/rejection_representation_audit_s2040_s2041_20261020.md)；复现脚本：[`scripts/audit_rejection_representation.py`](scripts/audit_rejection_representation.py)。

### 2026-10-20：拒识表征 cross-covariance 去相关配对实验

针对上面的表征复制审计，固定 semantic-hard seed=2040/2041、各自 teacher/split、4 epochs、mixed pool、rejector、known-validation-only 95% coverage 校准和其余训练配置，只比较 `alpha_rejection_decorrelation=0` 与 `0.01`。已核实 treatment 损失实际启用并产生非零梯度，保存配置除目标系数外没有其他实验条件差异（路径与运行后 checkpoint 元数据除外）。

结果不稳定且方向相反：seed 2040 的 AUROC/OSCR/KS 变差、overlap 增加 `0.75 pp`；未知拒绝率虽增加 `2.675 pp`，已知接受率下降 `1.017 pp`，不能视为纯收益。seed 2041 的 AUROC/FPR95/OSCR/KS 和 overlap 有改善（overlap 降 `1.075 pp`），但未知拒绝率反而下降 `2.575 pp`，accepted-known accuracy 小幅下降。两次都仍有约 `72–78%` 未知分数落在 known q95 以下。因此没有达到跨 split 同时改善排序/重叠与工作点效用的标准，不改默认，也停止在这两个测试 split 上继续扫去相关权重。

**下一步：**先验证真正 image-to-rejection 的 task-specific encoder。实现和单测完成后，再按下述配对协议训练，不与其他新 loss 叠加。仍需同时报告 AUROC、FPR95、OSCR、KS、overlap、known acceptance 和 accepted-known accuracy。完整配对数据、限制和判断见 [`analysis/semantic_hard_rejection_decorrelation_s2040_s2041_20261020.md`](analysis/semantic_hard_rejection_decorrelation_s2040_s2041_20261020.md)。

### 2026-10-20：独立拒识 encoder 初始化探索（seed=2042）

此前 seed 2040/2041 的小型 scratch CNN 独立拒识 encoder 均未改善核心指标。本次原本想检查从零初始化是否表征不足，对比 `scratch_cnn` 与 `shared_backbone`。当时观察到的观测值和运行条件保留在对应报告中；但后续审计确认两臂的拒识 encoder 结构/容量并不相同，且 `shared_backbone` 复制的是 student 的初始预训练 ResNet18。因此该实验不能隔离初始化效应，必须按历史探索结果解读，不能用于判断哪个因素造成性能差异。

seed 2042 的原始单 split 数值曾显示多个指标向好，见其历史报告；但这不是“backbone 初始化”的有效因果证据，因为两臂结构与容量同时变化。两臂 calibration-set known acceptance 相近也不能排除结构/容量或分类 checkpoint 差异带来的影响。

**seed 2042–2044 的旧实验仅保留为历史探索结果，不作为初始化因果证据。**后来发现这三组对照同时改变拒识 encoder 的结构/容量和权重来源，且复制的是 student 的初始预训练 ResNet18，不是训练后的 student backbone。因此此前把三组同向指标解释成“预训练初始化有效”的结论已撤回；原始观测数据仍有效，但不能分辨是结构、容量还是初始化来源导致差异。详情见 [`analysis/rejection_encoder_init_attribution_audit_20261020.md`](analysis/rejection_encoder_init_attribution_audit_20261020.md) 及各 seed 历史报告。

### 2026-10-20：独立拒识 encoder 初始化确认（seed=2043/2044）

seed 2043/2044 延续了相同的 `scratch_cnn` 与 `shared_backbone` 比较，训练协议和验证校准按各自报告记录；两臂拒识训练信号非零，确认不是空路径。但这些复核沿用了相同结构不匹配的对照，因此无论其他配置字段是否一致、指标方向是否重复，都不能把结果归因为初始化来源。

seed 2043 的历史报告记录了多项指标改善；seed 2044 的历史报告也记录到类似方向。它们是旧对照下的观测，不是独立初始化效应确认；不再据此将 `shared_backbone` 评为候选或推荐。

seed 2043/2044 的详细原始数据与限制分别见 [`analysis/rejection_encoder_init_s2043_20261020.md`](analysis/rejection_encoder_init_s2043_20261020.md) 和 [`analysis/rejection_encoder_init_s2044_20261020.md`](analysis/rejection_encoder_init_s2044_20261020.md)。归因更正见下节。

以上 seed 2043/2044 的早期“确认”表述也只描述旧配置的观测结果，不构成公平的因果确认。旧结果与更正后的解释应以 [`analysis/rejection_encoder_init_s2042_20261020.md`](analysis/rejection_encoder_init_s2042_20261020.md)、[`analysis/rejection_encoder_init_s2043_20261020.md`](analysis/rejection_encoder_init_s2043_20261020.md)、[`analysis/rejection_encoder_init_s2044_20261020.md`](analysis/rejection_encoder_init_s2044_20261020.md) 中的归因更正为准。

### 2026-10-20：独立拒识 encoder 初始化实验归因更正

**重要审计更正：**复核 seed=2042/2043/2044 的保存配置（`pretrained=true`）及模型构造顺序后，确认旧实验的 `shared_backbone` 不是从“训练后的 student backbone”复制，而是在训练开始前复制已加载预训练权重的 ResNet18；`scratch_cnn` 则是不同结构、不同参数量的小型随机 CNN。旧实验结果和数值保留，但同时改变了结构/容量与初始化，不能据此得出“预训练初始化本身有效”的因果结论。撤回此前将 `shared_backbone` 作为推荐初始化的表述；相关 seed 报告已加更正说明。

下一步只验证初始化来源：同一 ResNet18 架构、参数量、student encoder、其余 heads、teacher、split、训练和 known-validation-only 校准均匹配，唯一对照为 rejection encoder 复制 student 的预训练初值（`shared_backbone`）或同架构随机初值（`random_backbone`）。新模式在所有旧模块构造后创建，并使用 RNG 隔离；单测核对拒识 encoder 状态字典结构/参数量相同，且其余模块初值逐张量一致。新 semantic-hard seed=2045 用于独立配对；实验尚未运行，不能预判收益。实现审计与限制见 [`analysis/rejection_encoder_init_attribution_audit_20261020.md`](analysis/rejection_encoder_init_attribution_audit_20261020.md)。

### 2026-10-20：同架构 rejection encoder 初始化对照（seed=2045）

在前述归因更正后，完成了 `shared_backbone`（复制初始预训练 ResNet18）对 `random_backbone`（同架构随机权重）的单 split 配对实验。两臂参数量均为 23,023,994，student 配置无意外差异，teacher、语义 hard split、训练日程、5,400/known prior 0.2 discovery pool、验证子集划分、detector 与 known-validation-only 95% 校准相同；拒识 CE 与 uncertainty-PU 均实际激活。验证 checkpoint 选择/校准分别用 2,053/647 个互斥样本，索引 hash 完全相同。

| seed=2045 | copied pretrained | random ResNet18 | 差值 |
|---|---:|---:|---:|
| AUROC | 0.78040 | 0.76147 | +0.01893 |
| FPR95 | 0.62933 | 0.66783 | −0.03850 |
| OSCR | 0.59697 | 0.58220 | +0.01477 |
| score KS | 0.40950 | 0.39400 | +0.01550 |
| unknown below known q95 | 76.150% | 80.050% | −3.900 pp |
| test known acceptance | 96.317% | 94.600% | +1.717 pp |
| calibrated-threshold unknown rejection | 19.950% | 21.200% | −1.250 pp |
| accepted-known accuracy | 72.919% | 73.097% | −0.178 pp |

排序和 overlap 指标方向偏向 copied initialization，但固定工作点未知拒绝率下降、test known acceptance 上升，且单 seed 的 checkpoint epoch 不同。因此未达到“分离改善且工作点未知拒绝同步改善、无已知接受率代价”的联合成功标准；只能称为混合/弱正向信号，不提升为推荐配置。即使 copied arm，unknown-below-known-q95 仍有 76.15%，核心问题未解决。seed 2046 的独立复核和两 seed 综合判断见下节及 [`analysis/rejection_encoder_same_arch_s2045_20261020.md`](analysis/rejection_encoder_same_arch_s2045_20261020.md)。

### 2026-10-20：同架构初始化独立复核（seed=2046）与方向决策

完成预先约定的 seed=2046 semantic-hard 独立配对：同一 ResNet18 rejection encoder 架构，仅对比复制 student 初始预训练权重 (`shared_backbone`) 与同架构随机初始化 (`random_backbone`)。split、teacher、student 训练配置、4 epoch 日程、5,400/known prior 0.2 discovery pool、detector、验证划分和 known-validation-only 95% 校准一致。保存配置没有非预期算法字段差异；两臂 rejection CE、uncertainty-PU、outlier-margin 信号均非零，calibration known acceptance 都为 94.9074%。

seed=2046 相对 random，copied arm 的 AUROC `+0.02273`、FPR95 `−0.05817`、OSCR `+0.01916`、KS `+0.03142`、unknown-below-known-q95 overlap `−3.025 pp`；固定校准阈值 unknown rejection `+6.100 pp`，但 test known acceptance `−0.933 pp`，accepted-known accuracy `+0.996 pp`。因此本 split 的效能信号偏正，但付出了轻微已知接受率代价。

**两 split 综合判断（2045/2046）：**同架构设计排除了旧实验的结构/容量混淆。两 split 上 copied 初始化的五项 ranking/overlap 指标均改善；但工作点 unknown rejection 在 seed 2045 为 `−1.25 pp`、seed 2046 为 `+6.10 pp`，test known acceptance 分别为 `+1.72 pp`、`−0.93 pp`（均为 copied 相对 random），方向不一致。按预先约定的联合标准，不能判定为成功，也不把它设为默认；现有证据支持“score ranking/overlap 有重复改善信号”，不支持“固定 operating point 稳定改善”。copied arm 在 seed 2046 仍有 77.55% unknown score 低于 known q95，核心问题仍未解决。停止单纯追加同类 seed 来追求普遍初始化结论，下一重点转向 semantic-hard unknown supervision 与数据/分数重叠瓶颈；初始化仅留作受控 ablation。完整数值与限制见 [`analysis/rejection_encoder_same_arch_s2046_20261020.md`](analysis/rejection_encoder_same_arch_s2046_20261020.md)。

### 2026-10-20：独立图像拒识编码器实现与实验前审计

**假设与对照：**前述审计发现旧 rejection 分支仍输入共享 encoder 特征，即使 projection/head 参数独立也无法摆脱共享表征的信息瓶颈。本试验假设直接从图像提取 rejection embedding 能提供更 task-specific 的拒识表示。唯一 treatment 是 `--independent-rejection-encoder`：共享 encoder、分类头、rejection projection/head、训练损失、数据划分、teacher、rejector 与 known-validation-only 校准均固定；control 使用当前 shared-feature rejection 分支。必须在 seed=2040 与 2041 各自 split 内配对，不能跨 split 相互充当 control/treatment。

**本轮已完成的是实现审计，尚无算法效果数据。**新增轻量 CNN rejection encoder，仅在显式开关时启用；其输出参与已知类 rejection CE、伪未知 uncertainty loss 和 mixed-pool PU loss，PU detach 时仅更新 rejection head，不反向更新图像 encoder。为控制配对初始化，新增 encoder 在全部 legacy heads 初始化后创建，避免其随机数消耗改变 control/treatment 的分类头和拒识头初值。冻结 BN、EMA、优化器参数组、梯度审计和评估模型构建均包含该 encoder。

实现审计过程中发现并修复了两个接线风险：PU detach 曾检查错误的属性名，会将独立模式错误地退回共享特征；VOS 合成的是共享特征空间向量而非图像，不能据此伪造独立拒识 encoder 的未知样本信号。现 VOS 的分类/能量路径仍可运行，但不产生独立拒识不确定性训练信号；显式开启 `alpha_vos_rejection` 与独立 encoder 的组合会报不兼容错误。伪未知真实图像路径则直接扰动其 rejection embedding 后训练 rejection uncertainty head。

验证：完整 pytest `278 passed`（2 个既有 warning）；CUDA image forward/backward 冒烟通过，分类与 rejection encoder 梯度均非零；`py_compile` 与 `git diff --check` 通过。**这些只证明代码路径能运行，不证明检测指标变好。**

**配对实验结果：**seed=2040/2041 两个 treatment 均完成，训练配置已核对除结构开关和输出路径外相同，拒识 CE、PU 与 outlier-margin 梯度均非零。两 split 的 AUROC 分别下降 `0.03237/0.03604`，FPR95 恶化 `4.38/7.65 pp`，OSCR 下降 `0.02067/0.02312`，未知分数落在 known q95 以下的比例上升 `4.93/3.78 pp`；known acceptance 基本持平（下降 `0.10/0.38 pp`），因此失败不是以拒绝更多已知换得的表面提升。未知拒绝率也分别下降 `4.03/2.60 pp`。尽管 KS 下降，整体排序/重叠/校准工作点联合标准明显失败；这进一步说明不能只凭单一分布指标判定成功。停止当前轻量独立 CNN 方案，不设为默认、不在这两个测试 split 上调参。详细配对表、训练信号与限制见 [`analysis/independent_rejection_encoder_s2040_s2041_20261020.md`](analysis/independent_rejection_encoder_s2040_s2041_20261020.md)。
# 2026-10-20：复核 mixed-pool nnPU 先验是否是当前主瓶颈

**问题与审计范围：**近期的 rejection SupCon、独立 encoder 和候选表征诊断都没有解决 semantic-hard 已知/未知大幅重叠。本次先核对是否存在更基础的 PU 先验/采样定义错误，避免在错误的训练风险上继续叠加算法。只读检查 `novel_discovery/data.py` 的 pool 构造、`train.py` 的先验传递、`nnpu_binary_risk` 的风险定义，以及已有 selection-conditional 配对结果；本次没有新训练、没有测试集调参，也没有改默认配置。

**核对结果：**标准 matched mixed pool 按 `round(pool_size * known_prior)` 从与有标签训练集分离的 known pool 抽已知样本，其余由 novel pool 补足。因此 `pool_size=5,400`、`known_prior=0.2` 时构造为 1,080 已知 + 4,320 novel；训练和最终 nnPU rejector 使用的均是该混合池与同一 `0.2` 先验。`nnpu_binary_risk` 的方向也一致：已知样本是可靠负例，混合池是含已知正例的 unlabeled 正例混合，正风险校正项为 `R_U(unknown)-pi_K R_K(unknown)`。这条主拒识器路径未发现先验含义颠倒或 pool 比例不匹配的实现错误。

候选筛选之后的 kNN PU 分支确有另一类先验/风险分布错配；selection-conditional 修正已作为显式消融实现并做过 seed=44 配对。日志中 known 与 mixed 选择率都为 `0.25`，有效先验恢复为 `0.2`，说明该协议下修正没有改变实际先验。实验中 overlap 代理改善 `2.275 pp`、校准工作点未知拒绝率增加 `3.30 pp`，但 AUROC 下降 `0.00142`、FPR95 恶化 `0.00767`、KS 下降 `0.00992`，且已知接受率略降；因此是指标混合的工作点变化，不能称为整体分离改进。该结论已有完整报告 [`analysis/selection_conditional_pu_wiring_20261018.md`](analysis/selection_conditional_pu_wiring_20261018.md)，不应在相同条件上重复跑。

**决策：**不改主 nnPU 先验、不做先验扫描，也不重复 selection-conditional 配对。当前证据更支持“有效未知边界监督不足/表示对 hard known 与 semantic-near novel 缺少可分信号”，而不是标准 mixed-pool 比例写错。与此同时，候选筛选、邻域歧义、CDF、独立 rejection 表征和 taxonomy sibling SupCon 均未提供联合、可复现的改进；不能把单一阈值拒绝率上升当成解决核心问题。后续算法试验应先明确新增监督信号来自何处、训练可观测到什么、如何避免把混合池真标签或测试标签泄漏进决策；在该问题没有新依据前，不再添加近似的已知类紧致/类间分离 loss。任何后续配对需固定 split、teacher、初始化、采样池、检测器和 known-validation-only 校准，并同时报告 AUROC、FPR95、OSCR、KS、overlap、已知接受率、未知拒绝率及接受后已知准确率。

本次是代码/实验协议审计，不产生新的性能结论，也没有修改算法实现。工作区原有用户改动和实验产物均保留；未提交、未上传 GitHub。

### 2026-10-20：拒识初始化 × 去相关 2×2 配对实验（seed=2048）

**实验前假设与对比因素：**此前同架构初始化 seed 2045/2046 对排序/重叠指标有重复改善信号，但工作点结果不一致；去相关 seed 2040/2041 结果相反。本次预先固定 2×2 因子：拒识 encoder 初始化为复制预训练权重或同架构随机权重，去相关系数为 `0` 或固定 `0.01`。四组使用新 seed=2048 semantic-hard split、同一 split-matched teacher、训练/采样/发现配置及 known-validation-only 95% coverage 校准，VOS 均关闭；无中途改参。

**结果：**按（初始化，去相关系数）列出 AUROC/FPR95/OSCR/KS/unknown-below-known-q95 overlap/校准阈值下 known acceptance 与 unknown rejection：copied、0 为 `0.79979/0.60367/0.59882/0.45275/74.55%/95.03%/25.35%`；copied、0.01 为 `0.79098/0.60950/0.58744/0.43900/74.95%/94.62%/26.48%`；random、0 为 `0.76070/0.65683/0.57506/0.38800/79.60%/95.17%/20.13%`；random、0.01 为 `0.76111/0.67533/0.57017/0.39800/80.90%/95.63%/17.55%`。四组 calibration known acceptance 均为 `94.946%`。训练日志证实 treatment 的去相关 loss/梯度非零，control 为零，因素已生效。

**判断与后续：**本 split 上 copied 初始化跨两个去相关水平的平均 AUROC 为 `0.79538`，random 为 `0.76091`；平均 KS 为 `0.44588/0.39300`，支持初始化对排序/重叠有价值的信号，但目前仍只有一个新 split。去相关与初始化没有正向互补：copied 下 AUROC、FPR95、OSCR、overlap 均恶化；random 下排序收益极小，unknown rejection 还下降 `2.58 pp`。不把去相关设为默认，也不在本 split 扫权重。后续若继续，应在新 semantic-hard split 上单独复核 copied-vs-random，去相关固定关闭，同时评价校准工作点；初始化现阶段仅作为有希望的排序消融，不宣称已解决核心问题。完整数据和限制见 [`analysis/rejection_init_decor_factorial_s2048_20261020.md`](analysis/rejection_init_decor_factorial_s2048_20261020.md) 与 [`analysis/rejection_init_decor_factorial_s2048.json`](analysis/rejection_init_decor_factorial_s2048.json)。

### 2026-10-20：同架构 rejection 初始化独立复核（seed=2049）

按上一轮决定，在新 semantic-hard seed=2049 上只比较同架构 rejection encoder 的 copied-pretrained 与 random 初始化；去相关显式固定为 `0.0`，VOS 关闭。两臂共享 split-matched teacher、student 配置、4 epochs、候选池、发现配置和 known-validation-only 95% coverage 校准，验证接受率均为 `94.923%`，均选择 epoch 4。Copied/random 的 AUROC 为 `0.78429/0.75879`，FPR95 `0.61817/0.67217`，OSCR `0.61836/0.59880`，KS `0.42683/0.38067`，unknown-below-known-q95 overlap `75.075%/79.350%`；校准工作点 known acceptance `96.650%/95.783%`、unknown rejection `18.625%/17.700%`；已知分类 accuracy `73.783%/73.850%`。故 copied 在排序/重叠指标方向一致改善（AUROC `+0.02549`、FPR95 `−5.40 pp`、OSCR `+0.01955`、KS `+0.04617`、overlap `−4.275 pp`），工作点 unknown rejection 仅 `+0.925 pp`，known acceptance 同时增加 `+0.867 pp`，不是拒识能力的大幅突破。

连同 seed 2045/2046 及 seed 2048 factorial 的 decor-off 对照，copied 初始化在三次新 split 同架构比较中继续显示排序优势，值得保留为研究消融/后续实验控制条件；但工作点提升有限且跨 split 幅度不一，不宣称统计显著、不据此改项目默认，也不代表解决 semantic-hard 广泛误接纳。去相关在 2048 factorial 未显示有效互补，不再叠加。下一步把 copied 初始化固定为候选基线，将重点转向 hard-unknown 训练监督或其校准/泛化，并预先规定多 split 验证，而非继续扫初始化。完整结果见 [`analysis/rejection_encoder_init_replication_s2049_20261020.md`](analysis/rejection_encoder_init_replication_s2049_20261020.md) 和 [`analysis/rejection_encoder_init_replication_s2049.json`](analysis/rejection_encoder_init_replication_s2049.json)。

### 2026-10-20：mixed-pool 标签流与 uncertainty-PU 输入审计

继续检查训练监督是否存在逐样本真标签泄漏。`discovery_is_known` 只用于记录 pseudo-known anchor 的真实纯度，以及候选池的事后污染率/召回；一致性 loss 的 mask 在读取 metadata 之前已由模型双视图预测、置信度和可选支持度构造。uncertainty-PU loss 只接收有标签 known batch 与 mixed-pool 两视图预测，权重来自模型输出及 known support bank；pool 真标签不进入 loss、gate、采样、阈值或 checkpoint 决策。`auto` prior 从构造后的 mixed pool 比例解析。当前静态审计未发现标签泄漏或标准 PU 先验错配。

这不是性能实验，也不意味着 PU 监督足够强。旧梯度 smoke 中 known rejection CE 大于 PU 梯度约 25 倍只是机制线索；已有 semantic-hard `1.0 vs 0.25` CE 配对已表明排序/overlap 改善不能稳定转化为固定 known-validation coverage 下更高的 unknown rejection。因此本轮不重复扫 prior、不盲目增大 PU 权重，也不再叠加相似的软权重 loss。下一步应先在训练池上找出一种新的、label-safe hard-unknown 信号并量化覆盖率，再预注册 fresh semantic-hard split 的小型配对实验；若没有足够覆盖的信号，应明确记录监督限制，而不是增加弱代理目标。审计范围、数据流依据和限制见 [`analysis/mixed_pool_label_flow_audit_20261020.md`](analysis/mixed_pool_label_flow_audit_20261020.md)。本轮没有改算法实现或训练配置，没有提交或上传。
# 2026-10-21: independent boundary replication and candidate-coverage diagnosis

在全新的 semantic-hard seed=2053 上，按预先固定协议复核训练期 PU
class-conditional rejection boundary：唯一算法因素是
`alpha_discovery_rejection_boundary=0` 对 `0.1`；两臂共享 split-matched
teacher、4 epoch、mixed pool/known prior `0.2`、shared-backbone rejection
encoder、同一 detector 和 known-validation-only 95% coverage calibration。
训练日志确认 treatment 的 boundary loss 四个 epoch 都非零
(`0.24741, 0.23728, 0.23255, 0.22198`)，拒识分支梯度范数也非零
(`0.09181, 0.09095, 0.08906, 0.08974`)，不是死开关。

| seed=2053 | AUROC | FPR95 | OSCR | KS | unknown below known-q95 | unknown rejection |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.81204 | 0.54033 | 0.61848 | 0.49008 | 75.275% | 27.200% |
| PU boundary 0.1 | 0.81326 | 0.53817 | 0.61391 | 0.47983 | 74.475% | 27.950% |

Treatment 只带来 AUROC `+0.00122`、FPR95 改善 `0.22 pp`、overlap 下降
`0.80 pp`，但 OSCR 下降 `0.46 pp`、KS 下降 `0.01025`；校准工作点未知
拒绝率提高 `0.75 pp`。结合 seed=2052 的混合结果，证据不足以修改默认配置，
也不继续在测试 split 上扫描 boundary 权重。完整报告见
[`analysis/rejection_boundary_train_s2053_20261021.md`](analysis/rejection_boundary_train_s2053_20261021.md)。

本轮进一步审计了冻结 checkpoint 的 mixed discovery pool，标签只用于事后
统计。默认 entropy/uncertainty selector 对 5,400 个池样本的未知召回率为
baseline `29.51%`、treatment `29.24%`，已知污染率为 `5.56%`、`6.44%`；
shared-distance consensus 和 rejection-support selector 也都只有约
`28--30%` 未知召回。由此当前更核心的瓶颈是 semantic-near hard unknown
没有稳定进入训练信号，而不是 boundary loss 权重不足。下一步优先做
label-free、预先固定的候选池覆盖/按 novel-class 覆盖诊断与方法；先证明
覆盖率和污染率在独立 split 上改善，再考虑与 boundary loss 组合。审计原始
结果见 [`analysis/rejection_boundary_candidate_audit_s2053_baseline.json`](analysis/rejection_boundary_candidate_audit_s2053_baseline.json)
和 [`analysis/rejection_boundary_candidate_audit_s2053_pu_boundary.json`](analysis/rejection_boundary_candidate_audit_s2053_pu_boundary.json)。

另外做了冻结 checkpoint 的候选预算诊断：只把 selector budget 从 25%
提高到 50%，默认 entropy/uncertainty 的未知召回便从 `29.51%` 提高到
`57.64%`，但已知污染率也从 `5.56%` 升到 `7.78%`；distance-consensus
同样从 `29.77%/4.74%` 变为 `57.80%/7.52%`（召回/污染）。这说明
25% budget 是真实覆盖瓶颈，但不能直接把 50% 写成默认；下一步应实现
不使用 pool/test 标签、可由 known validation 审计的 coverage--contamination
权衡，再在独立 split 上做训练验证。预算审计结果见
[`analysis/rejection_boundary_candidate_audit_s2053_baseline_r050.json`](analysis/rejection_boundary_candidate_audit_s2053_baseline_r050.json)。

### 2026-10-21 补充：known-validation candidate risk budget 诊断

在同一冻结 seed=2053 baseline checkpoint 上，进一步只用 known validation
按预测类 entropy+head-uncertainty 分位数设候选阈值（90%/95%/97.5%），并在
pool 标签仅用于事后审计的前提下比较覆盖与污染。90%/95%/97.5% 目标下，
候选池分别占 `33.50%/23.54%/16.37%`，未知召回为
`38.89%/27.45%/19.33%`，known contamination 为
`7.13%/6.69%/5.54%`；实际 known false-selection rate 为
`11.94%/7.87%/4.54%`，均高于 nominal 目标对应的 `10%/5%/2.5%`，说明
每个预测类有限样本分位数存在明显离散/校准误差，不能当成风险保证。

为拆分“预算变大”与“类条件阈值”的效果，又将 90% 类条件阈值与同样选取
33.5% pool 的 entropy/uncertainty top-k 比较：两者未知召回为 `38.89%` 与
`39.10%`、污染为 `7.13%` 与 `6.63%`，类条件法没有改善总体召回或纯度；
但 novel-class 最低召回从 `3.96%` 升到 `13.16%`，median recall 从
`40.39%` 降到 `37.83%`，提示可能是长尾均衡与总体指标之间的权衡。单 split
且只做冻结模型审计，证据不足以接入训练或更改默认 selector/budget。

下一步若继续该信号，应在独立 semantic-hard split 上预先固定 90% 规则，
与匹配预算的 entropy top-k 比较 worst-class 与 median recall、known
false-selection/contamination；仅当尾类收益复现后，再考虑训练配对，并
重新核算候选筛选后的有效 known prior。本次未启动训练，也未使用最终测试标签。
详细分析与产物索引见
[`analysis/rejection_candidate_validation_risk_budget_s2053_20261021.md`](analysis/rejection_candidate_validation_risk_budget_s2053_20261021.md)。

随后用已有、类别 split 独立的 seed=2048/2049 冻结 checkpoint 做相同 q90
规则复核，并在各自实际选中数量上匹配 entropy/uncertainty top-k。seed=2048
有小幅联合正向信号：类条件规则的 unknown recall `32.36%` 对 `32.15%`、污染
`8.39%` 对 `9.04%`、worst novel-class recall `14.41%` 对 `9.40%`；seed=2049
则未复现 worst-class 收益（两者均 `5.41%`），总体 recall `28.43%` 对
`28.54%`、污染 `10.17%` 对 `9.80%`，略差。结合 seed=2053（尾类召回改善但
总体召回/污染略差），目前是 split-dependent 的混合证据。且三个 checkpoint
来自不同训练配置，这属于每个 split 内机制比较，不是严格的跨 seed 算法因果
估计。因此仅值得再做一个预先固定规则的独立 split 审计；不接入训练、不改默认，
若下一 split 仍无稳定联合收益则停止 selector 分支，转回训练期表示/候选信号覆盖。
复核详情见
[`analysis/rejection_candidate_validation_risk_budget_replication_20261021.md`](analysis/rejection_candidate_validation_risk_budget_replication_20261021.md)。

再补充一个已存在的 seed=2047 冻结 checkpoint 审计：在等预算 `30.02%` 下，
q90 类条件规则相对 entropy top-k 的 unknown recall 为 `34.14%` 对 `33.84%`、
污染 `9.01%` 对 `9.81%`、worst novel-class recall `7.14%` 对 `5.10%`，
但 median recall `32.67%` 对 `34.04%`。合并 seed=2047/2048/2049/2053 四个
split，q90 规则呈现弱且依赖 split 的尾类信号：2047、2048 的最差类提升分别
`2.04/5.01 pp`，2049 持平，2053 有提升但伴随总体召回/污染轻微变差。各
checkpoint 训练配置不完全相同，也没有运行级置信区间，因此停止在这些池上
继续扫 q 或 selector；不接入训练、不改默认。后续优先转回训练期表示与
label-free hard-unknown 信号覆盖，只有提出新机制并预注册新 split 时才重开。
seed=2047 产物见
[`analysis/rejection_candidate_validation_risk_budget_s2047_vcov090.json`](analysis/rejection_candidate_validation_risk_budget_s2047_vcov090.json)
和 [`analysis/rejection_candidate_validation_risk_budget_s2047_vcov090_matched.json`](analysis/rejection_candidate_validation_risk_budget_s2047_vcov090_matched.json)。

### 2026-10-21：known rejection CE 后期衰减配对实验（seed=2054）

随后对 seed=2054/2055 的四个**冻结** checkpoint 做了 known-only threshold-policy 审计，模型与 score 向量完全不变，只将全局 known-validation 95% coverage 阈值与已有 class-conditional known-validation q95 比较。class-conditional 在四模型上均提高测试 unknown rejection `9.58–10.65 pp`，但 known acceptance 同时降低 `5.73–7.77 pp`（降至 `88.52–89.33%`）；AUROC/FPR95/OSCR 不变。它不是整体 95% coverage 保证，也不是表征改进，只是偏保守的可选工作点。故保留为可选策略、不改默认、不用测试集继续调分位数。完整审计见 [`analysis/rejection_ce_threshold_policy_s2054_s2055_20261021.md`](analysis/rejection_ce_threshold_policy_s2054_s2055_20261021.md)，机器可读结果与逐模型配置见 [`analysis/rejection_ce_threshold_policy_s2054_s2055.json`](analysis/rejection_ce_threshold_policy_s2054_s2055.json)，运行入口为 [`scripts/audit_ce_decay_threshold_policy.py`](scripts/audit_ce_decay_threshold_policy.py)。

独立 split 复核见 [`analysis/rejection_ce_decay_s2055_replication_20261021.md`](analysis/rejection_ce_decay_s2055_replication_20261021.md)。seed=2055 沿用预先确定的末两轮线性衰减至 `0.25`，两臂均选第 4 轮且 validation calibration known acceptance 均为 94.946%。测试 AUROC `0.79382→0.80634`、OSCR `0.59451→0.60025`、KS `0.44200→0.46625`，unknown-below-known-q95 从 74.93% 降至 71.15%；固定校准阈值 unknown rejection 从 24.18% 升至 30.00%，known acceptance 为 95.27%→94.80%。但 FPR95 同时从 0.59850 恶化至 0.62850，且 seed=2054 的工作点拒识反而下降 4.88 pp。综合两 split，late decay 有排序及 overlap 代理方面的一致信号，但工作点收益不稳定且尾部指标存在代价，**属于 tradeoff，不能视为解决核心问题**。不改默认、不继续按测试结果搜 schedule；若重启，应先预注册仅依赖 validation 的目标/checkpoint 规则，再做 fresh multi-split 联合验证。原始结果：[`analysis/rejection_ce_decay_s2055_replication.json`](analysis/rejection_ce_decay_s2055_replication.json)。

从候选池覆盖转向训练目标，测试“早期保留已知类 rejection CE、后期减弱其压力”是否能改善 semantic-hard 拒识。seed=2054 两臂使用同一 split-matched teacher、student 初始化/结构、mixed pool（5,400，known prior 0.2）、PU 项、detector 和仅 known validation 的 95% coverage 校准；唯一变化是 known rejection CE schedule：control 全程系数 `1.0`，treatment 在初期保持 `1.0`，最后两轮线性衰减到 `0.25`。代码按 epoch 将 schedule scale 乘入实际 CE 系数，非仅配置记录。

| seed=2054 | static CE | late decay | treatment − control |
|---|---:|---:|---:|
| AUROC | 0.78952 | 0.81307 | +0.02356 |
| AUPR | 0.68213 | 0.71433 | +0.03220 |
| FPR95 | 0.60500 | 0.56950 | −3.55 pp |
| OSCR | 0.58722 | 0.60264 | +0.01542 |
| score KS | 0.43833 | 0.47783 | +0.03950 |
| unknown below known-score q95 | 76.30% | 72.85% | −3.45 pp |
| test known acceptance | 94.80% | 97.10% | +2.30 pp |
| calibrated-threshold unknown rejection | 24.15% | 19.28% | −4.88 pp |

结论是**排序指标有改善，但工作点拒识变差**：两臂 calibration known acceptance 均为 94.94%，然而 treatment 在测试集接受了更多 known（+2.30 pp），unknown rejection 反而降低 4.88 pp，accepted-known accuracy 也低 0.84 pp。单 seed 不能证明普遍因果，但已足以说明该 schedule 未满足“固定 known coverage 下提高 unknown rejection”的联合成功标准。不开启默认、不宣称解决核心问题，也不在该测试 split 上继续调 decay；下一步若重开，应先诊断 calibration 到测试 known coverage 的偏移，再在 fresh split 预注册温和 schedule/coverage-aware checkpoint 对照，不能用测试标签选参。完整结果与限制见 [`analysis/rejection_ce_decay_s2054_20261021.md`](analysis/rejection_ce_decay_s2054_20261021.md)，原始指标及保存配置见 [`analysis/rejection_ce_decay_s2054.json`](analysis/rejection_ce_decay_s2054.json)，runner 为 [`scripts/run_rejection_ce_decay_pair.py`](scripts/run_rejection_ce_decay_pair.py)。

进一步看 score quantile 可解释该 tradeoff：校准阈值基本不变（4.762→4.769），但 treatment 的测试 known median/q95 从 `-1.349/4.807` 下移到 `-2.572/4.099`，unknown median/q95 从 `2.794/7.465` 下移到 `2.467/6.580`。两类分数都整体落到固定阈值以下，known 尾部下移使接受率升高，同时 unknown 超阈值尾部缩小使拒绝率降低。因此相对排序/分布分离变好并不保证绝对阈值位置上的拒识变好；这些仅是最终测试集的事后解释，不用于选方法或调参。

### 2026-10-21 补充：late rejection-CE decay 第三 split 复核（seed=2056）

为确认 seed=2054/2055 上一致的排序信号并检验工作点波动，在新的 semantic-hard seed=2056 上按原协议复核，不搜索参数：仍只比较 static CE `1.0` 与最后两轮线性衰减至 `0.25`。两臂使用同一个 split-matched teacher、mixed pool（5,400，known prior 0.2）、模型/PU 配置、epoch-4 validation known-accuracy checkpoint 规则、detector 与 known-validation-only 95% coverage 校准；校准接受率均为 94.931%。配置审计确认训练差异只有预设 schedule、输出路径及其自然产生的 validation metadata。

| seed=2056 | static CE | late decay | treatment − control |
|---|---:|---:|---:|
| AUROC | 0.80332 | 0.81878 | +0.01547 |
| AUPR | 0.69849 | 0.72030 | +0.02181 |
| FPR95 | 0.59500 | 0.57550 | −1.95 pp |
| OSCR | 0.58228 | 0.58862 | +0.00634 |
| score KS | 0.46392 | 0.49433 | +0.03042 |
| unknown below known-score q95 | 74.28% | 72.50% | −1.78 pp |
| test known acceptance | 93.62% | 93.85% | +0.23 pp |
| calibrated-threshold unknown rejection | 30.50% | 31.55% | +1.05 pp |
| all-known accuracy / accepted-known accuracy | 68.15% / 69.97% | 68.02% / 69.65% | −0.13 / −0.32 pp |

三 split 汇总：late decay 对 AUROC、OSCR、KS 和 unknown-below-known-q95 overlap proxy 的方向均一致有利；固定工作点 unknown rejection 在 2055/2056 上升、2054 下降，FPR95 在 2054/2056 改善、2055 恶化。seed=2056 显示 modest joint gain，但不足以消除前两 split 的 tradeoff。结论更新为：这是值得保留的训练目标候选，尚不是稳定解决方案；不改默认、不按既有 test 结果搜 schedule。若继续，须在新 split 上预注册同一固定 schedule 和验证规则，并共同报告排序、尾部、95% known-coverage 工作点及 known utility；先做 score placement/梯度尺度诊断也可能比继续加训练项更有信息量。完整协议与限制见 [`analysis/rejection_ce_decay_s2056_replication_20261021.md`](analysis/rejection_ce_decay_s2056_replication_20261021.md)，原始配置和指标见 [`analysis/rejection_ce_decay_s2056_replication.json`](analysis/rejection_ce_decay_s2056_replication.json)。

seed=2056 的训练期逐项梯度审计显示 intervention 确实改变了 rejector 目标权衡：epoch 4 rejection-head known-CE 梯度范数 static/decay 为 `13.339/2.950`，mixed-pool uncertainty-PU 项为 `0.640/0.745`。这支持“后期降低已知专属压力、让 PU 相对占比上升”这一机制描述，但梯度范数本身不能证明它造成测试收益，也不能替代新 split 复核。

### 2026-10-21 补充：late rejection-CE decay 第四 split 复核（seed=2057）

为继续验证固定 schedule，而不是根据测试结果调参，在新的 semantic-hard seed=2057 上重复完全相同的 paired protocol：static CE 全程 `1.0`，late decay 前两轮为 `1.0`、最后两轮线性衰减至 `0.25`。两臂共享 split-matched teacher、student 初始化/结构、mixed pool（5,400，known prior 0.2）、PU 目标、epoch-4 validation known-accuracy checkpoint 规则、detector 和 known-validation-only 95% coverage 校准；两臂 calibration known acceptance 均为 94.923%。

| seed=2057 | static CE | late decay | treatment − control |
|---|---:|---:|---:|
| AUROC | 0.80632 | 0.81454 | +0.00822 |
| AUPR | 0.71442 | 0.72356 | +0.00913 |
| FPR95 | 0.58650 | 0.58033 | −0.62 pp |
| OSCR | 0.59509 | 0.59466 | −0.04 pp |
| score KS | 0.45933 | 0.48158 | +0.02225 |
| unknown below known-score q95 | 72.00% | 71.30% | −0.70 pp |
| test known acceptance | 93.15% | 92.67% | −0.48 pp |
| calibrated-threshold unknown rejection | 33.83% | 36.78% | +2.95 pp |
| all-known accuracy / accepted-known accuracy | 69.77% / 71.64% | 69.02% / 71.37% | −0.75 / −0.27 pp |

seed=2057 再次支持排序和 overlap 改善，同时工作点未知拒绝率增加；但 known acceptance 与 all-known accuracy 下降，OSCR 基本不变。因此这仍是“分离信号有益、known utility 有代价”的 tradeoff，不是无条件成功。

四个 semantic-hard split（2054–2057）的 delta 汇总为：AUROC 四次均改善，KS 四次均改善，unknown-below-known-q95 overlap proxy 四次均下降；FPR95 三次改善，固定工作点 unknown rejection 三次增加，OSCR 三次增加且一次近似持平/略降。四次平均 delta 为 AUROC `+0.01494`、FPR95 `−0.00779`、OSCR `+0.00677`、unknown rejection `+0.01238`、overlap `−0.02425`；accepted-known accuracy 平均 `−0.00300`，并非一致提升。机制审计也跨 seed 复现：第 4 轮衰减组的 known-CE rejector 梯度约为静态组的 22%，PU/CE 梯度比约升至 `0.25`，但这只能说明训练信号确实重平衡，不能证明最终收益完全由该机制导致。

结论：保留 late decay 作为有前景的训练目标候选，不改默认，不继续根据现有测试集搜索 schedule，也不宣称核心问题已解决。下一步若继续，应预先定义 validation-only 的 known utility / separation 联合 checkpoint 规则，或者用同一固定 schedule 做新的确认 split；任何新方法必须同时检查排序、尾部、固定 coverage 拒识和 known utility，不能只追求 unknown rejection。完整 seed=2057 报告见 [`analysis/rejection_ce_decay_s2057_replication_20261021.md`](analysis/rejection_ce_decay_s2057_replication_20261021.md)，原始结果见 [`analysis/rejection_ce_decay_s2057_replication.json`](analysis/rejection_ce_decay_s2057_replication.json)。

### 2026-10-21：validation-only open-KS checkpoint 选择诊断（seed=2058）

针对 late rejection-CE decay 多 split 显示“排序改善、工作点/known utility 不稳定”的现象，转而检查 checkpoint 选择是否是瓶颈。在新 semantic-hard seed=2058 上，配对比较 known-validation accuracy 选 checkpoint 与训练集内部留出的 known/novel open-validation 子集按 energy KS 选 checkpoint。两臂共享 split-matched teacher、训练划分、初始化/训练配置、mixed pool、detector 与 known-validation-only 95% coverage calibration；open-validation 占训练 partition 的 10%，最终测试标签不参与训练、选择或校准。

open-KS 规则选第 4 轮，known-accuracy 规则选第 3 轮，但前者测试 AUROC 为 `0.78453` 对 `0.80007`、FPR95 为 `0.62667` 对 `0.60550`、OSCR 为 `0.56731` 对 `0.58668`、测试 score KS 为 `0.42800` 对 `0.45442`；95% coverage 校准工作点 unknown rejection 为 `25.70%` 对 `26.08%`，accepted-known accuracy 为 `70.13%` 对 `70.74%`。该单 seed 没有发现 open-KS 选择收益，说明当前小型 open-validation 子集的 KS 排序可能不够稳定；不改默认，也暂不扩展该分支多 seed 搜索。若重启，应先研究 selection score 方差/交叉拟合或更大训练内验证子集，并预注册 fresh-split 联合评估，不能依此测试集调参。完整分析见 [`analysis/open_checkpoint_selection_s2058_20261021.md`](analysis/open_checkpoint_selection_s2058_20261021.md)，机器可读结果见 [`analysis/open_checkpoint_selection_s2058.json`](analysis/open_checkpoint_selection_s2058.json)，配对 runner 为 [`scripts/run_open_checkpoint_selection_pair.py`](scripts/run_open_checkpoint_selection_pair.py)。

### 2026-10-22：扩大 discovery 候选预算的独立配对验证（seed=2059）

> **后续 wiring 审计已推翻本节的训练效果解释。** 原实验虽然配置了
> feature-candidate gating，但候选掩码未应用到 `alpha_discovery_rejection_boundary`
> 对应的 PU loss；四组旧 run 的每轮 `feature_candidate_ratio` 都为 0。因此本节
> AUROC/工作点差异不能归因于训练期候选预算。旧候选池覆盖统计仅是描述性审计。
> 修复后的配对结果见 [`analysis/rejection_candidate_budget_wired_s2059_20261022.md`](analysis/rejection_candidate_budget_wired_s2059_20261022.md)。

checkpoint 选择方向没有改善后，转而检验更直接的候选覆盖瓶颈：固定 PU rejection-boundary loss 系数 `0.1`，只把训练期 `discovery_select_ratio` 从 `0.25` 提高至 `0.50`。两臂共用新的 semantic-hard seed=2059 split、split-matched teacher、学生结构/seed、四轮训练、mixed pool（5,400，known prior 0.2）、detector 和 known-validation-only 95% coverage calibration。最终测试标签仅作结果报告；另有冻结 pool 标签事后核验候选覆盖/污染，未参与选择。

0.50 臂候选池 unknown recall 从 `28.80%` 升至 `56.41%`，known contamination 从 `7.85%` 升至 `9.74%`；novel class 最低/中位召回从 `3.97%/27.53%` 升至 `14.14%/55.67%`。最终测试 AUROC `0.81108→0.81322`、FPR95 `0.60083→0.59150`、OSCR `0.58980→0.59001`，排序有小幅改善；95% known-validation 校准后的 unknown rejection `29.18%→35.83%`，但测试 known acceptance `94.97%→93.28%`，且正确并被接受的 known 占全部 known 比例 `66.60%→65.85%`。因此 50% 带来较强候选覆盖和工作点拒识收益，但有已知类覆盖代价，尚非联合胜出，不改默认，也不在该测试 split 上扫中间预算。

下一步应从固定预算转向预先定义、仅用 known validation 可审计的 candidate risk/coverage 规则，在 fresh split 上同时评估污染、尾类覆盖、固定覆盖拒识和 known utility；不要依据当前测试结果选择新预算。完整结果见 [`analysis/rejection_candidate_budget_s2059_20261022.md`](analysis/rejection_candidate_budget_s2059_20261022.md)，机器可读配对结果及配置见 [`analysis/rejection_candidate_budget_s2059.json`](analysis/rejection_candidate_budget_s2059.json)，两个候选审计见 `analysis/rejection_candidate_budget_s2059_candidate_audit_ratio*.json`，运行入口为 [`scripts/run_rejection_candidate_budget_pair.py`](scripts/run_rejection_candidate_budget_pair.py)。

### 2026-10-22：候选预算 fresh-split 复核（seed=2060）

> **后续 wiring 审计已推翻本节的训练效果解释。** `feature_candidate_ratio`
> 四轮均为 0，PU rejection-boundary loss 使用完整混合池，故本节不是有效的
> 0.25/0.50 训练处理复核。仅候选池覆盖/污染统计保留为事后描述，不能证明模型训练
> 获益或无效。修复后的 fresh-split 配对实验正在运行，结果将另行记录。

按 seed=2059 时预先提出的验证方案，在独立 semantic-hard seed=2060 上原样复核 `discovery_select_ratio=0.25` vs `0.50`，固定 PU rejection-boundary loss `0.1`、split-matched teacher、学生配置/seed、4 epoch、5,400 mixed pool（known prior 0.2）、detector 和 known-validation-only 95% coverage calibration。配置审计确认预期算法差异只有候选比例；测试标签仅用于最终报告，候选池标签仅用于训练后确定性覆盖/污染审计。

候选覆盖效应得到复现：unknown recall `28.01%→55.60%`、known contamination `10.37%→11.04%`，novel class 最低/中位召回 `6.32%/25.32%→21.05%/53.59%`。但这些额外候选没有转化为更好的拒识：AUROC `0.79338→0.78876`、FPR95 `0.61983→0.64817`、OSCR `0.58783→0.58533`、校准阈值 unknown rejection `30.48%→29.55%`；known utility 仅小幅改善。因此 seed=2059 的开放集指标收益未在新 split 复现，两个 seed 共同支持“加大预算确实扩大候选覆盖，但检测性能收益不可靠”的判断。保留默认 0.25，停止此预算分支，不扫中间比例。下一步回到能区分 semantic-near unknown 且保护 known utility 的训练信号/表征方向，并预先固定多 split 配对协议。完整报告、配对配置、确定性审计见 [`analysis/rejection_candidate_budget_s2060_20261022.md`](analysis/rejection_candidate_budget_s2060_20261022.md)、[`analysis/rejection_candidate_budget_s2060.json`](analysis/rejection_candidate_budget_s2060.json) 和 `analysis/rejection_candidate_budget_s2060_candidate_audit_*.json`。

### 2026-10-22 补充：修复候选预算训练接线并重跑 seed=2059

事后检查发现此前 seed=2059/2060 两组预算实验没有实际改变训练期拒识边界的候选输入：候选 gating 的激活条件漏掉了 `alpha_discovery_rejection_boundary`，而 PU rejection-boundary loss 直接使用完整混合池；旧训练历史每轮 `feature_candidate_ratio=0`。因此旧两节中的模型指标不能作为候选预算的训练因果证据，旧 candidate-pool coverage 数字仅保留为描述性审计。原报告现已显式标注 superseded。

首轮修复将候选 mask 应用到 unlabeled PU loss、按筛选后 known prior 校正；进一步审计后又补齐了 PU known-correction features/labels 的同一 known-only selector 子集化。最终 `wired3` seed=2059 两臂四轮候选比例严格记录为 0.25/0.50，有效 known prior 均为 0.20。0.50 相较 0.25：AUROC `0.80566→0.80516`、FPR95 `0.59300→0.59350`、OSCR `0.58795→0.58851`，校准工作点 unknown rejection `29.08%→32.48%`，但 known acceptance `94.62%→93.28%`，correct-and-accepted known/all-known `66.52%→66.00%`。因此这是“工作点拒识增加、known coverage/utility 付出代价”的 tradeoff，不是联合胜出；不改默认、不扫中间比例。最终报告见 [`analysis/rejection_candidate_budget_wired3_s2059_20261022.md`](analysis/rejection_candidate_budget_wired3_s2059_20261022.md)，机器结果见 [`analysis/rejection_candidate_budget_wired3_s2059.json`](analysis/rejection_candidate_budget_wired3_s2059.json)。修复代码位于 [`novel_discovery/pipeline.py`](novel_discovery/pipeline.py)，参数校验位于 [`train.py`](train.py)，配对入口为 [`scripts/run_rejection_candidate_budget_pair.py`](scripts/run_rejection_candidate_budget_pair.py)。

### 2026-10-22 补充：修复接线后的 fresh-split 复核（seed=2060）

在独立 semantic-hard seed=2060 上完成了同一 `wired3` 修复后的 0.25/0.50 配对训练。两臂均为四轮有效训练：候选率逐轮严格为 0.25/0.50，PU rejection-boundary 的 effective known prior 全程约 0.20，边界损失及其梯度均非零。0.50 相较 0.25 的 AUROC `0.77652→0.78157`、FPR95 `0.65100→0.63200`、OSCR `0.57354→0.58187`，校准工作点 unknown rejection `30.23%→31.18%`；但 known acceptance `92.90%→92.07%`，correct-and-accepted known/all-known `66.52%→66.45%`，AUPR `0.67465→0.67376`。因此该 split 上也是小幅 trade-off，而非联合胜出。

结合修复后的 seed=2059（0.50 的 AUROC/FPR95 基本持平略差、工作点拒识增加但 known coverage/utility 下降），两个独立 split 共同说明：增大预算确实让更多 unknown 候选进入训练，但拒识收益不稳定且伴随 known coverage 代价。保留默认 0.25，停止候选预算支线，不扫描中间比例，下一步回到 semantic-near unknown 的表征/训练信号。完整报告见 [`analysis/rejection_candidate_budget_wired3_s2060_20261022.md`](analysis/rejection_candidate_budget_wired3_s2060_20261022.md)，机器结果见 [`analysis/rejection_candidate_budget_wired3_s2060.json`](analysis/rejection_candidate_budget_wired3_s2060.json)。

验证：`python -m py_compile novel_discovery/pipeline.py train.py scripts/run_rejection_candidate_budget_pair.py` 通过；`python -m pytest tests/test_core_behaviors.py -q` 为 255 passed；`git diff --check` 通过。

### 2026-10-22：固定 rejection CE late-decay 第五 split 复核（seed=2061）

在独立 semantic-hard seed=2061 上复核此前预先固定的 schedule：static control 全程 CE 系数 1.0；late-decay 前两轮保持 1.0、最后两轮线性衰减至 0.25。两臂共享 split-matched teacher、模型配置/seed、5,400 mixed discovery pool（known prior 0.2）、detector、epoch-4 known-accuracy checkpoint 规则和仅 known validation 的 95% coverage 校准；配置审计确认有效训练参数差异只有 schedule。两臂均选择第 4 轮，validation calibration known acceptance 均为 94.931%，测试标签仅用于最终报告。

Late-decay 相比 static 的 AUROC `0.80223→0.81942`、AUPR `0.69222→0.72419`、FPR95 `0.57700→0.56100`、OSCR `0.57412→0.58674`、KS `0.47525→0.49275`；unknown-below-known-q95 proxy 从 `75.53%` 降至 `70.83%`。校准工作点 unknown rejection 小幅提高 `29.83%→30.13%`，测试 known acceptance 提高 `1.17 pp`，all-known accuracy 提高 `0.65 pp`，但 accepted-known accuracy 下降 `0.15 pp`。这是较全面的正向单 split 结果，但工作点拒识增益很小，且已有 split 曾出现 utility tradeoff。

截至本次，seed 2054–2057 与 2061 五次配对的 AUROC、KS、overlap proxy 均同向有利；FPR95、OSCR、固定覆盖 unknown rejection 各在五次中的四次改善。late-decay 值得保留为研究候选，仍不改默认、不按测试结果继续调 schedule，也不宣称核心问题已解决；后续若继续，应预注册同一 schedule 的 fresh-split 联合验证。完整报告与原始结果/配置见 [`analysis/rejection_ce_decay_s2061_replication_20261022.md`](analysis/rejection_ce_decay_s2061_replication_20261022.md) 和 [`analysis/rejection_ce_decay_s2061_replication.json`](analysis/rejection_ce_decay_s2061_replication.json)，运行脚本为 [`scripts/run_rejection_ce_decay_pair.py`](scripts/run_rejection_ce_decay_pair.py)。

### 2026-10-22 补充：固定 rejection CE late-decay 第六 split 复核（seed=2062）

在新的 semantic-hard seed=2062 上继续按预先固定的方案复核，而非搜索 schedule：static control 全程 CE 系数 `1.0`；late-decay 前两轮保持 `1.0`，最后两轮线性衰减至 `0.25`。两臂共享 split-matched teacher、模型与训练 seed、5,400 mixed discovery pool（known prior 0.2）、detector、known-accuracy checkpoint 规则及仅 known validation 的 95% coverage calibration；均选择第 4 轮，validation known acceptance 均为 94.923%。配置审计确认除预设 schedule 外没有有效训练参数差异；测试标签只用于最终报告。

| seed=2062 | static CE | late decay | treatment − control |
|---|---:|---:|---:|
| AUROC | 0.79130 | 0.81254 | +0.02124 |
| AUPR | 0.67962 | 0.71308 | +0.03347 |
| FPR95 | 0.59650 | 0.56067 | −3.58 pp |
| OSCR | 0.60212 | 0.61707 | +0.01496 |
| Score KS | 0.44233 | 0.47867 | +0.03633 |
| Unknown below known-score q95 | 77.10% | 71.83% | −5.28 pp |
| Test known acceptance at calibrated threshold | 95.02% | 95.08% | +0.07 pp |
| Calibrated-workpoint unknown rejection | 22.85% | 27.95% | +5.10 pp |
| All-known / accepted-known accuracy | 71.00% / 72.60% | 71.83% / 73.01% | +0.83 / +0.40 pp |

本 split 的排序、尾部、95%覆盖工作点和 known utility 均同向改善；这是有希望的独立复核，但不能单独外推为稳定收益。结合 2054–2057、2061、2062 六组配对，AUROC、KS 与 overlap proxy 六次方向一致有利；FPR95、OSCR、固定工作点 unknown rejection 各为五次改善。此前 split 的工作点回退及 utility tradeoff 仍需纳入判断，因此继续保留为研究候选，**不改默认、不宣称核心问题已解决**。后续仍需使用预先固定 schedule，在新 split 联合报告排序、尾部、校准工作点和 known utility，且不依据 test 调参。详见 [`analysis/rejection_ce_decay_s2062_replication_20261022.md`](analysis/rejection_ce_decay_s2062_replication_20261022.md)、[`analysis/rejection_ce_decay_s2062_replication.json`](analysis/rejection_ce_decay_s2062_replication.json) 与 [`scripts/run_rejection_ce_decay_pair.py`](scripts/run_rejection_ce_decay_pair.py)。

### 2026-10-22 补充：固定 rejection CE late-decay 第七 split 复核（seed=2063）

继续在独立 semantic-hard seed=2063 上按同一固定 schedule 做 paired replication，不搜索参数。配置、matched mixed pool、split-matched teacher、checkpoint 与 known-validation-only 95% coverage 校准与前述实验一致；两臂均选第 4 轮，validation known acceptance 均为 94.954%，有效训练配置差异仅为 CE 衰减 schedule。

| seed=2063 | static CE | late decay | treatment − control |
|---|---:|---:|---:|
| AUROC / AUPR | 0.81283 / 0.73181 | 0.82605 / 0.75299 | +0.01322 / +0.02117 |
| FPR95 | 0.62350 | 0.58683 | −3.67 pp |
| OSCR / KS | 0.60134 / 0.47333 | 0.60574 / 0.50175 | +0.00440 / +0.02842 |
| Unknown below known-score q95 | 68.70% | 64.78% | −3.93 pp |
| Test known acceptance at calibrated threshold | 95.67% | 97.08% | +1.42 pp |
| Calibrated-workpoint unknown rejection | 29.28% | 26.50% | −2.78 pp |
| All-known / accepted-known accuracy | 70.17% / 71.64% | 69.50% / 70.54% | −0.67 / −1.10 pp |

此 split 的排序和分布指标虽改善，但固定工作点反而少拒识 unknown，且 known utility 下降，是明确的联合目标失败案例。七组（2054–2057、2061–2063）中，late decay 的 AUROC、KS、overlap proxy 七次同向改善，FPR95 与 OSCR 六次改善，但固定工作点 unknown rejection 仅五次改善。由此应将其定位为 ranking-oriented 研究候选，而非已验证的 operating-point 方案；优先分析 calibration 到 test 的 known coverage shift 与工作点稳定性，继续保持默认不变，不据测试标签调参。完整记录见 [`analysis/rejection_ce_decay_s2063_replication_20261022.md`](analysis/rejection_ce_decay_s2063_replication_20261022.md) 和 [`analysis/rejection_ce_decay_s2063_replication.json`](analysis/rejection_ce_decay_s2063_replication.json)。

### 2026-10-22 补充：late-decay 校准工作点迁移误差汇总（描述性审计）

为明确排序收益为何没有稳定转成部署工作点收益，对七组既有 paired JSON 做统一汇总。定义 coverage error = 测试 known acceptance − validation calibration known acceptance（目标约 95%）；以下统计只是已完成实验的描述性结果，涉及 test known labels，不能用于选择阈值、schedule 或模型，也不代表 validation-only 稳定性估计。

| 汇总项（百分点） | Static control | Late decay |
|---|---:|---:|
| 平均测试 known-coverage error（相对 95% 目标） | −0.57 | +0.03 |
| 平均配对 known acceptance 变化（late − static） | — | +0.60 |
| 平均配对 unknown rejection 变化（late − static） | — | +1.08 |
| 平均配对 AUROC 变化 | — | +0.0159 |
| 平均配对 accepted-known accuracy 变化 | — | −0.29 |

late-decay 的测试 known-coverage error 绝对值中位数为 `1.15 pp`，seed 2063 为 `+2.08 pp`，恰与该 seed 的 unknown rejection 和 accepted-known accuracy 回退同时出现。七组中 late-decay 的 coverage error 绝对值大于 static 的有四组；它并未呈现更稳定地命中 95% 工作点的证据。另一方面，七组平均 unknown rejection 为正并不推翻 2063 的失败：均值掩盖了 seed 间方向波动，且排序指标的平均改善不等于在固定覆盖目标下可靠获益。

这是测试后归纳，只用于修正研究判断：当前瓶颈不能简单归结为排序能力不足，校准到新 split 的绝对分数/coverage 迁移也是独立风险。现存配对结果仅保存 validation 校准接受率和测试汇总指标，没有逐样本 validation scores，因此无法用这些产物完成诚实的 validation-only bootstrap、阈值方差或分位数不确定性分析；本轮不补造推断，也不改算法默认。后续实验应在运行前预注册并保存已知 validation 的逐样本 reject score（以及 sample id / split / checkpoint 元数据），用 validation-only bootstrap 或重复划分估计阈值与目标 coverage 的不确定性；再在完全独立 fresh split 上一次性评估 coverage error、unknown rejection 和 known utility。不能用本表中的测试结果反向挑选校正办法。

### 2026-10-22 补充：known-validation 阈值稳定性工具及 seed=2063 试运行

为补齐逐样本校准数据的缺口，`discover` 新增显式 opt-in 参数 `--save-calibration-scores`。启用后在 discovery 输出目录写入 `calibration_scores.npz`，仅含 calibration known scores、预测类、基础数据集 source index 和实际校准阈值；报告记录 score mode、policy、样本数与索引哈希，不导出标签。默认关闭，不影响模型、阈值或既有产物。配套 [`scripts/audit_validation_threshold_stability.py`](scripts/audit_validation_threshold_stability.py) 仅用这些 known scores 做 bootstrap / out-of-bag 覆盖稳定性审计；[`scripts/export_ce_decay_calibration_scores.py`](scripts/export_ce_decay_calibration_scores.py) 可对冻结 CE-decay checkpoint 重跑 discovery 并导出分数，不能覆盖已有输出目录。

在 seed 2061–2063 的六个冻结模型上重跑 discovery 导出分数；每个 static/late 配对都使用同一组 calibration known 样本（651、650、654 个，source-index SHA-256 配对一致）。每臂以相同 seed 做 5,000 次 bootstrap，得到以下 validation-only 经验诊断：

| Seed | Static / late 阈值 bootstrap SD（score 单位） | Static / late OOB known acceptance 均值 |
|---:|---:|---:|
| 2061 | 0.353 / 0.218 | 94.79% / 94.75% |
| 2062 | 0.301 / 0.229 | 94.82% / 94.82% |
| 2063 | 0.320 / 0.403 | 94.79% / 94.75% |

六个模型的 OOB known-acceptance 经验 2.5%–97.5% 分位范围约为 `90.50%–97.98%`，显示约 650 个 calibration 样本在 95% 尾部分位点仍有可见抽样波动；三个 seed 中 late-decay 阈值波动有时更小、有时更大，没有稳定优势。各模型的 score 尺度不同，阈值绝对值及 paired threshold delta 不应被解释为性能优劣。尤其这些 bootstrap/OOB 数值只描述同一 validation 样本分布内的有限样本 calibration 稳定性，**不能**解释或估计 test coverage shift，也不估计 unknown rejection。seed=2063 测试 known acceptance 的偏移仍只是独立测试集观察，不能据此修改校准算法。

可复现的 paired/static 审计结果见 [`analysis/rejection_ce_decay_validation_stability_s2061_paired.json`](analysis/rejection_ce_decay_validation_stability_s2061_paired.json)、[`analysis/rejection_ce_decay_validation_stability_s2062_paired.json`](analysis/rejection_ce_decay_validation_stability_s2062_paired.json)、[`analysis/rejection_ce_decay_validation_stability_s2063_paired.json`](analysis/rejection_ce_decay_validation_stability_s2063_paired.json)；late-decay 单臂结果见 [`analysis/rejection_ce_decay_validation_stability_s2061_late.json`](analysis/rejection_ce_decay_validation_stability_s2061_late.json)、[`analysis/rejection_ce_decay_validation_stability_s2062_late.json`](analysis/rejection_ce_decay_validation_stability_s2062_late.json)、[`analysis/rejection_ce_decay_validation_stability_s2063_late.json`](analysis/rejection_ce_decay_validation_stability_s2063_late.json)。导出的 NPZ 留在本地 `runs/` 目录，不纳入版本控制。下一步需预注册一种 validation-only coverage-risk 处理，再在独立 fresh split 一次性评估其 coverage transfer、unknown rejection 与 known utility。当前不改默认、不启用 test-based threshold correction，也不把 bootstrap 区间称为跨 split 置信区间。

### 2026-10-22 补充：class-conditional q95 的 validation OOB 复核

为检验按预测类别分别校准是否能改善 95% known-coverage 的稳定性，对 seed 2061–2063 六个冻结 static/late 模型，仅使用各自已知验证分数与预测类别运行每臂 2,000 次 bootstrap/OOB；每类 calibration 样本少于 5 时回退到该次全局 q95。没有重训模型，也没有使用未知或 test 标签。

| Seed | Arm | 全局 q95 OOB known acceptance | 类条件 q95 全量验证接受率 | 类条件 q95 OOB known acceptance |
|---:|---|---:|---:|---:|
| 2061 | static / late | 94.77% / 94.76% | 91.40% / 91.24% | 85.11% / 84.98% |
| 2062 | static / late | 94.81% / 94.77% | 90.62% / 90.77% | 84.92% / 84.42% |
| 2063 | static / late | 94.80% / 94.71% | 91.28% / 90.98% | 84.89% / 85.06% |
| 均值 | 六臂 | **94.77%** | **91.05%** | **84.90%** |

类条件 q95 的 OOB 接受率比全局规则低 9.87 pp，且在全量校准样本上也仅接受 90.62–91.40%；它不是 95% coverage 的可行替代方案。停止该校准分支，不事后降低最小类别样本数，也不按 test 结果调规则。该诊断只回答同分布已知验证样本有限样本行为，不能解释跨 split coverage shift，更没有评估 unknown rejection。全局 q95 和默认配置保持不变。下一步应预注册 label-safe coverage-transfer 方法并在独立 fresh split 联合评估 known acceptance、unknown rejection 与 accepted-known utility；训练/表征端对 hard unknown 的信号覆盖仍是核心算法方向。完整协议、局限与逐模型结果索引见 [`analysis/rejection_class_conditional_q95_oob_s2061_s2063_20261022.md`](analysis/rejection_class_conditional_q95_oob_s2061_s2063_20261022.md)。

随后仅对 known-validation OOB 做了最小类别样本数敏感性审计（5/10/20/30/50；每设置 2,000 次重抽样），用来区分“类条件规则本身无效”与“类条件尾部分位数样本太少”。六臂均值的 OOB known acceptance 依次为 `84.89%/89.72%/94.49%/94.76%/94.80%`；对应平均真正采用类条件阈值的预测类别数为 `57.8/37.2/1.2/0/0`（共 60 类）。因此 20 个样本时覆盖率接近目标，是因为几乎全部退回全局阈值；30/50 时则完全退化为全局阈值。这解释了小类别尾部估计的不稳定，但没有产生新的有益算法，不能解释跨 split shift 或 unknown rejection。类条件分支继续停止，默认不变。可复现实验脚本、机器结果与结论见 [`scripts/audit_classwise_threshold_min_samples.py`](scripts/audit_classwise_threshold_min_samples.py)、[`analysis/rejection_classwise_threshold_min_samples_s2061_s2063_20261022.json`](analysis/rejection_classwise_threshold_min_samples_s2061_s2063_20261022.json) 和 [`analysis/rejection_classwise_threshold_min_samples_s2061_s2063_20261022.md`](analysis/rejection_classwise_threshold_min_samples_s2061_s2063_20261022.md)。

### 2026-10-22 补充：candidate-gated shared-feature PU boundary 风险参考对齐

代码数据流审计发现，mixed pool 的共享特征 PU boundary 会先按候选 mask 筛选 unlabeled features，再计算 mixed risk；但它此前仍使用完整 known batch 计算 known-risk correction，并使用筛选前 known prior。对 class-dependent gate，这两个项与被筛选后的 mixed distribution 不对应。以 `pi` 表示 gate 前 known prior、`s_k=P(S|known)`、`s_m=P(S|mixed)`，筛选后应使用 `pi_S=pi*s_k/s_m`，且 known-risk reference 必须由同一规则筛选 known training samples 得到。不能通过读取 mixed-pool 真标签估计 `s_k` 或 `s_m`。

现有显式开关 `--discovery-knn-selection-conditional` 现可同时用于 shared-feature PU boundary NNPU：single-view candidate rule 在 mixed 与 known batch 上重放；shared-feature boundary 使用已筛选 known features/labels、条件先验和原有 unlabeled candidate mask。准备新配对实验时又发现该历史开关同时会把 mixed gate 从双视图均值切换为 first-view；若对照臂不固定 gate，这会混淆 prior/reference correction 与 selector event。为此另增 opt-in `--discovery-single-view-candidate-gating`，两臂可固定相同 first-view gate，仅 treatment 开启条件修正。两种 single-view 设置均与 cross-view gating 互斥，默认均关闭。训练日志额外报告 `discovery_boundary_effective_prior`。

新增合成回归测试固定已知风险差异：筛选后 known reference 的 PU 风险为 `0.40`，错用完整 known batch 会得到 `0.70`；条件先验按 `pi*s_k/s_m` 计算，梯度有限且可回传。此处测试验证的是公式和 wiring 必要性，不是性能提升。已生成独立 semantic-hard seed 2064，并新增配对 runner [`scripts/run_selection_conditional_feature_boundary_pair.py`](scripts/run_selection_conditional_feature_boundary_pair.py)：raw 与 treatment 两臂都使用相同 first-view candidate gate，唯一算法差异是是否启用条件先验和筛选后 known reference；known validation-only 做 95% coverage 校准，pool/test 标签不得参与选择率估计或配置选择。完整协议见 [`analysis/selection_conditional_feature_boundary_wiring_20261022.md`](analysis/selection_conditional_feature_boundary_wiring_20261022.md)。

seed 2064 配对实验已完成，逐臂结果和配置保存在 [`analysis/selection_conditional_feature_boundary_s2064.json`](analysis/selection_conditional_feature_boundary_s2064.json)。两臂验证集校准 known acceptance 均为 94.95%；测试集事后指标 raw→conditional：AUROC `0.78499→0.78546`、FPR95 `0.64450→0.63183`、OSCR `0.60645→0.60192`、KS `0.43842→0.43458`、unknown-below-known-q95 overlap `0.77275→0.76175`、阈值下 unknown rejection `23.70%→27.15%`、known acceptance `94.62%→94.00%`、accepted-known accuracy `74.16%→73.69%`。结果有取舍且幅度有限：拒绝率/FPR95略有改善，但 OSCR 和已知类效用下降；这是单 split 机制检查，不能据此宣称解决核心问题或调整默认值。日志中两臂边界 effective prior 均约为 `0.2`，条件臂的 known/mixed 选择率同为 `0.25`，本次没有观察到明显先验偏移。当前保留 opt-in 实现和合成 wiring 测试，暂停该分支扫参；只有之后出现独立证据支持 class-dependent selection 时再考虑 fresh-split 复现。协议及局限见 [`analysis/selection_conditional_feature_boundary_wiring_20261022.md`](analysis/selection_conditional_feature_boundary_wiring_20261022.md)。

### 2026-10-22 补充：温和 rejection-CE 衰减复核（seed=2065）

前七个 paired split 显示固定 late-decay schedule 多数改善排序指标，但 calibrated operating-point unknown rejection 并不稳定，因此在新 semantic-hard seed 2065 上只检验一个预先声明的较温和终点（epoch 3–4 衰减至 0.5），与全程 static CE=1.0 对照；不是端点扫描。两臂使用同一 split-matched teacher、初始化、四轮训练、5,400 mixed pool（known prior 0.2）、detector 和仅 known-validation 的 95% coverage 校准，配置差异仅为 CE schedule。校准 known acceptance 均为 94.977%。

| seed=2065 | static CE | moderate decay | treatment − static |
|---|---:|---:|---:|
| AUROC / AUPR | 0.76714 / 0.65063 | 0.77087 / 0.64673 | +0.00373 / −0.00391 |
| FPR95 | 0.66100 | 0.61950 | −4.15 pp |
| OSCR / score KS | 0.58119 / 0.40317 | 0.58910 / 0.41575 | +0.00792 / +0.01258 |
| Unknown below known-score q95 | 80.20% | 80.55% | +0.35 pp（重叠略差）|
| Test known acceptance | 95.20% | 95.85% | +0.65 pp |
| Calibrated-threshold unknown rejection | 19.10% | 17.08% | −2.03 pp |
| All-known / accepted-known accuracy | 70.55% / 72.13% | 71.28% / 72.60% | +0.73 / +0.47 pp |

温和衰减改善 AUROC、FPR95、OSCR、KS 和已知类效用，但 AUPR 下降、overlap proxy 略差，而且校准阈值下 unknown rejection 反而降低 2.03 pp。因此它未通过预设的联合目标；不能把排序或已知分类收益当作核心拒识问题的解决，也不据此推广 schedule、继续扫描终点或按测试集调阈值。保留现有默认配置不变，暂停 CE-decay 端点分支。下一步优先探索训练/表征端对 semantic-near hard unknown 的更有针对性监督，并同时保护 hard known；新的方法必须预先固定 paired fresh-split 协议，联合评估排序、尾部重叠、校准工作点拒识与 known utility。完整记录见 [`analysis/rejection_ce_decay_moderate_s2065_20261022.md`](analysis/rejection_ce_decay_moderate_s2065_20261022.md)、机器结果 [`analysis/rejection_ce_decay_moderate_s2065.json`](analysis/rejection_ce_decay_moderate_s2065.json) 和 runner [`scripts/run_rejection_ce_decay_pair.py`](scripts/run_rejection_ce_decay_pair.py)。

### 2026-10-22 补充：rejection feature-margin 的 soft nnPU 风险形式试验（seed=2066）

在新的 semantic-hard split 上配对比较 hard nnPU 与 soft nnPU，只改变 rejection feature-margin PU 风险形式；损失系数固定为 0.1、softness 固定为 0.05，不在此 split 上扫参。两臂共享 split-matched teacher、初始化和训练协议、5,400 样本 mixed pool、同一 feature rejector 与 known-validation-only 95% coverage 校准；mixed-pool 标签不参与训练决策，测试标签不参与训练、校准、checkpoint 或调参。

| seed=2066 | hard nnPU | soft nnPU | soft − hard |
|---|---:|---:|---:|
| AUROC / AUPR | 0.79957 / 0.70215 | 0.81187 / 0.71928 | +0.01230 / +0.01713 |
| FPR95 / OSCR | 0.60817 / 0.58200 | 0.59467 / 0.58527 | −1.35 pp / +0.00327 |
| score KS | 0.45550 | 0.47767 | +0.02217 |
| Unknown below known-score q95 | 73.58% | 69.70% | −3.88 pp（重叠减少）|
| Test known acceptance | 94.40% | 95.15% | +0.75 pp |
| Calibrated-threshold unknown rejection | 28.93% | 29.50% | +0.58 pp |
| All-known / accepted-known accuracy | 68.40% / 70.16% | 68.12% / 69.40% | −0.28 / −0.76 pp |

soft nnPU 在该 split 上改善了排序与 overlap proxy，并使校准工作点 unknown rejection 小幅增加；但拒识增益有限，accepted-known accuracy 同时下降。因此这是值得在独立 fresh split 上按同一固定协议复核的方向性信号，不是联合成功或核心问题已解决的证据。当前不改默认风险形式，不根据 seed 2066 调整 softness/系数。训练日志确认两臂的 rejection-PU feature-margin loss 均有非零训练信号，配置审计确认算法训练差异仅为风险形式；完整结果、协议与局限见 [`analysis/rejection_pu_risk_semantic_hard_s2066_20261022.md`](analysis/rejection_pu_risk_semantic_hard_s2066_20261022.md)、机器结果 [`analysis/rejection_pu_risk_semantic_hard_s2066.json`](analysis/rejection_pu_risk_semantic_hard_s2066.json) 和 runner [`scripts/run_semantic_hard_rejection_pu_risk_pair.py`](scripts/run_semantic_hard_rejection_pu_risk_pair.py)。下一步仅做固定配置 fresh-split 复核，并继续联合检查排序、尾部重叠、校准工作点拒识和 known utility。

### seed=2067：固定配置 fresh-split 复核

按 seed 2066 原样复核 hard/soft nnPU 配对，不调 softness 或系数。soft nnPU 在 seed 2067 提高 AUPR、改善 overlap proxy，并使校准工作点 unknown rejection 增加 2.80 pp；但 AUROC 基本持平、FPR95 恶化 0.42 pp、OSCR 下降，accepted-known accuracy 下降 0.92 pp。已知类效用也略降。故拒识工作点的局部收益没有伴随一致的排序/尾部改善和已知效用保持，仍未达联合成功标准。

| seed=2067 | hard nnPU | soft nnPU | soft − hard |
|---|---:|---:|---:|
| AUROC / AUPR | 0.79696 / 0.70059 | 0.79658 / 0.70736 | −0.00038 / +0.00677 |
| FPR95 / OSCR | 0.61017 / 0.58628 | 0.61433 / 0.57981 | +0.42 pp / −0.00647 |
| score KS | 0.44717 | 0.44350 | −0.00367 |
| Unknown below known-score q95 | 73.55% | 71.18% | −2.38 pp（重叠减少）|
| Test known acceptance | 94.53% | 94.35% | −0.18 pp |
| Calibrated-threshold unknown rejection | 28.63% | 31.43% | +2.80 pp |
| All-known / accepted-known accuracy | 69.22% / 71.02% | 68.98% / 70.09% | −0.23 / −0.92 pp |

结合 seed 2066，soft nnPU 对 overlap proxy 与校准点拒识有一定方向性，但多个排序指标不一致且两次 accepted-known accuracy 均下降；现有两个 split 不支持更改默认风险形式，也不支持宣称核心问题已解决。暂停该风险形式分支，不按这两个测试 split 调参。完整复核记录见 [`analysis/rejection_pu_risk_semantic_hard_s2067_20261022.md`](analysis/rejection_pu_risk_semantic_hard_s2067_20261022.md)，机器结果见 [`analysis/rejection_pu_risk_semantic_hard_s2067.json`](analysis/rejection_pu_risk_semantic_hard_s2067.json)。

**固定配置第三次复核（seed 2069）：**在新的 semantic-hard split 上维持系数 0.1、softness 0.05，仅比较 hard/soft nnPU。soft nnPU 的 AUROC/FPR95/OSCR 有轻微改善（`0.79392→0.79734`、`0.63650→0.62017`、`0.59734→0.60061`），但校准点 unknown rejection 从 `23.05%` 降至 `19.78%`；accepted-known accuracy 也由 `72.22%` 微降至 `72.02%`。因此三次配对均未形成跨 seed 一致、同时改善拒识与 known utility 的结果，**维持 hard nnPU 默认并暂停此风险形式分支**，不按测试 split 调参。报告见 [`analysis/rejection_pu_risk_semantic_hard_s2069_20261022.md`](analysis/rejection_pu_risk_semantic_hard_s2069_20261022.md)，机器结果见 [`analysis/rejection_pu_risk_semantic_hard_s2069.json`](analysis/rejection_pu_risk_semantic_hard_s2069.json)。

### seed=2067 checkpoint：训练候选池覆盖诊断

**后续 MC Dropout 信号审计（2026-10-22）：**在相同两份冻结 checkpoint、相同 50% 候选预算上，以 20 次随机前向评估 predictive entropy、epistemic mutual information（MI），并测试 MI 与 uncertainty-head 的 50/50 percentile-rank 融合。单独 MC predictive entropy/MI 在 seed 2066、2067 均未超过当前 entropy+uncertainty 基线；但 MI-head rank fusion 在两个 split 上都提高总体 unknown recall、降低 known contamination，并提升 novel-class 最差召回：2066 为 `57.52%/7.96%/20.00%`（recall/contamination/min-class recall），基线为 `56.53%/9.56%/12.10%`；2067 为 `57.50%/8.00%/19.19%`，基线为 `56.37%/9.81%/8.25%`。novel-class 中位召回在 2066 提升（`60.85%` vs `58.28%`），在 2067 仅小幅提升（`58.41%` vs `57.21%`）。这是比单一总召回更完整的正向离线信号，但只有两个 checkpoint，且 MC 随机前向的种子稳定性尚未单独复核；因此**只列为候选机制，不改默认、不宣称训练收益**。下一步先做预注册 MC seed 重复稳定性检查；若方向保持，再将该排序实现为显式实验 selector，跑 matched fresh-split 配对训练并同时检查 known utility。原始 JSON：[`analysis/rejection_pu_mc_candidate_coverage_s2066.json`](analysis/rejection_pu_mc_candidate_coverage_s2066.json)、[`analysis/rejection_pu_mc_candidate_coverage_s2067.json`](analysis/rejection_pu_mc_candidate_coverage_s2067.json)；脚本支持 `--mc-samples`。

**后续验证与决策（seed 2068）：**第二个 MC sampling stream 复核了离线候选池方向；随后在新 semantic-hard split 上，以共享 teacher、相同 student 配置和 50% 候选预算做配对训练，仅改变 selector。rank fusion 的 best validation known accuracy 为 `67.59%`（baseline `67.07%`），测试 known acceptance 为 `94.02%`（`93.93%`），accepted-known accuracy 为 `68.66%`（`68.49%`）；但 unknown rejection 降至 `28.65%`（baseline `29.78%`），AUROC 由 `0.8040` 降至 `0.7962`。因此冻结 checkpoint 上的小幅覆盖收益没有转化成最终拒识收益，**暂停 MC selector 支线，不升默认、不继续追加训练 seed**。实现保留为 opt-in 消融。配对结果、协议和限制见 [`analysis/rejection_pu_mc_candidate_coverage_20261022.md`](analysis/rejection_pu_mc_candidate_coverage_20261022.md)，机器结果见 [`analysis/rejection_mc_candidate_selector_s2068.json`](analysis/rejection_mc_candidate_selector_s2068.json)；runner 为 [`scripts/run_mc_candidate_selector_pair.py`](scripts/run_mc_candidate_selector_pair.py)。

为回到更上游的核心瓶颈，复用 seed=2067 hard-nnPU 学生 checkpoint 做冻结候选池审计；known validation 仅用于校准，pool 标签仅用于选择完成后的召回/污染统计。等预算 50%（各选 2,700/5,400）下，当前 entropy+uncertainty selector 的 unknown recall/known contamination 为 `56.37%/9.81%`；shared-distance consensus 为 `56.90%/8.96%`，rank-fused entropy+support-boundary 为 `56.74%/9.22%`。最好的等预算替代仅带来 `+0.53 pp` unknown recall 和 `−0.85 pp` contamination，单 checkpoint 证据不足以支持改 selector 或进入训练。known-validation predicted-class q95 选取比例只有 26.46%，其 contamination 较低但 recall 也降到 30.49%，不能当作等预算收益。故该审计不改变默认，也不把池标签用于任何训练决策；下一步应提出能在预先固定 fresh split 上改善固定预算覆盖/污染的新 label-free 机制，再做成对训练验证。详见 [`analysis/rejection_pu_candidate_coverage_s2067_20261022.md`](analysis/rejection_pu_candidate_coverage_s2067_20261022.md) 和原始审计 [`analysis/rejection_pu_risk_candidate_coverage_s2067.json`](analysis/rejection_pu_risk_candidate_coverage_s2067.json)。

### 2026-10-22 补充：semantic-hard proxy 表征损失配对实验（seed 2069）

在新的 semantic-hard split 上只改变 `alpha_proxy`（`0` 对 `0.05`），保持 split-matched teacher、hard nnPU、mixed discovery pool、检测器及 known-validation-only 95% coverage 校准不变。配置审计确认算法训练差异只有该系数；treatment 的 proxy loss 四轮均非零（`2.3634→1.3926`），表明损失实际参与训练。结果并非联合改善：AUROC `0.79542→0.79661`、FPR95 `65.08%→61.93%`、OSCR `0.59438→0.59995` 和 accepted-known accuracy `72.03%→72.39%` 有小幅改善；但 AUPR `0.70055→0.69346` 下降，校准工作点 unknown rejection `25.03%→24.45%` 也下降。单一 fresh split 不足以证明泛化收益，且核心工作点拒识没有改善。因此**不改默认，暂停 proxy-loss 支线，不在该测试 split 扫权重**；后续优先回到直接针对 semantic-near 边界并保护 hard-known 的训练信号。若未来重启 proxy，只在预先固定的独立 split 上原样验证 `0.05`。完整协议与结果见 [`analysis/semantic_hard_proxy_s2069_20261022.md`](analysis/semantic_hard_proxy_s2069_20261022.md)，原始结果见 [`analysis/semantic_hard_proxy_s2069.json`](analysis/semantic_hard_proxy_s2069.json)，runner 为 [`scripts/run_semantic_hard_proxy_pair.py`](scripts/run_semantic_hard_proxy_pair.py)。
### 2026-10-23: independent uncertainty-KD replication (seeds 2077/2078)

The fresh-split triad completed for both seeds: `no_kd` (`alpha_kd=0`, not pure CE), `standard` (`alpha_kd=1`, standard logits KD), and `uncertainty` (`alpha_kd=1`, uncertainty-weighted logits KD). Each seed shared one teacher, split, training configuration, mixed-pool protocol, known-validation-only checkpoint selection, and automatic-K discovery. Feature KD and rejection-branch KD were zero in all arms; the uncertainty path applied nonuniform detached weights and nonzero KD.

All six frozen students were then evaluated with fixed `0.5/0.5` validation-only uncertainty fusion. Calibration used only a disjoint known-validation subset. Every report passed `calibration_source=known_validation_only`, no label-use audit, and zero calibration-subset overlap.

Mean uncertainty-KD minus standard-KD after fusion:

| AUROC | AUPR | FPR95 | OSCR | unknown rejection | accepted-known accuracy | cluster NMI |
|---:|---:|---:|---:|---:|---:|---:|
| -0.0125 | -0.0086 | +0.0413 | -0.0084 | -0.0103 | -0.0026 | +0.0138 |

The seed directions are mixed: seed 2077 is worse on the main rejection and OSCR outcomes, while seed 2078 improves AUROC/AUPR but worsens FPR95, OSCR, and known utility. The treatment is also not a consistent improvement over no-KD. Therefore uncertainty-weighted logits KD is not promoted to the default, and weighting-function search is stopped. The validation-only fusion remains an opt-in diagnostic, not evidence that uncertainty-KD training is effective.

Machine-checked records: [`analysis/uncertainty_kd_replication_s2077_s2078_20261023.md`](analysis/uncertainty_kd_replication_s2077_s2078_20261023.md), [`analysis/uncertainty_kd_replication_s2077_s2078_summary.json`](analysis/uncertainty_kd_replication_s2077_s2078_summary.json), and [`scripts/summarize_uncertainty_kd_replication.py`](scripts/summarize_uncertainty_kd_replication.py). Any next objective ablation must use new pre-registered seeds and include a true CE-only arm; seeds 2077/2078 must not be tuned on.

### 2026-10-23 收尾验证

本轮只做结果与协议收尾，没有启动新的 GPU 训练，也没有根据 2077/2078 的测试结果继续调参。重新运行汇总脚本后，机器结果与本节结论一致；脚本会强制检查三臂的 `alpha_kd`/`kd_mode`、feature/rejection KD 开关、known-validation-only 校准、测试/混合池标签未用于选择，以及校准子集零重叠。

代码与核心行为验证结果：`python -m py_compile scripts/summarize_uncertainty_kd_replication.py` 通过；`python scripts/summarize_uncertainty_kd_replication.py` 成功重生成 JSON/Markdown；`pytest -q tests/test_core_behaviors.py` 为 `256 passed`（仅 2 个既有 warning）；`git diff --check` 未发现空白错误。当前结论保持不变：uncertainty-KD 不提升为默认方法，validation-only uncertainty fusion 仅保留为 opt-in 诊断机制，后续新消融必须使用预注册的新 seed，并加入真正的 CE-only 对照。

# 2026-10-24：fresh-split rejection 分支容量/初始化复核

本轮围绕“基于不确定性知识蒸馏的新类发现”的核心瓶颈，先完成了 LayerNorm 单因素对照，再完成了 fresh semantic-hard seed=2081 的 rejection 初始化对照。LayerNorm（seed=2080）使 known-only rejection train→val probe 从 `21.74%` 提升到 `24.70%`、输出 rank95 从 `8` 提升到 `15`，但 discovery AUROC 从 `0.7673` 降至 `0.7615`、OSCR 从 `0.5924` 降至 `0.5868`，因此只记录为“部分恢复表征、未形成方法收益”，不作为默认方案。

随后在全新的 seed=2081 semantic-hard 60/40 split 上，只改变 independent rejection encoder 的初始化：scratch CNN 对照 versus copied pretrained shared backbone。两臂共享 teacher、student/discovery 配置、四 epoch 预算、mixed nnPU、known-validation-only checkpoint/95% coverage calibration，test 标签只用于最终回顾性指标。结果显示 shared 初始化将 rejection output rank95 从 `8` 提升到 `26`，known-only train→val probe 从 `19.93%` 提升到 `73.04%`，并使 discovery AUROC `0.7762→0.8105`、FPR95 `0.6503→0.5772`、OSCR `0.5743→0.6011`，固定 coverage 下 unknown rejection `20.88%→23.13%`。这支持“scratch rejection 分支容量/初始化/优化利用不足”是当前首要问题，但仍只是单个 fresh seed 的机制复核，尚不能宣称核心问题已经解决。

详细协议、产物和边界见 [`analysis/rejection_capacity_initialization_s2081_20261024.md`](analysis/rejection_capacity_initialization_s2081_20261024.md)。下一步优先在另一个预注册 fresh split 复核 scratch/shared 初始化，不叠加新的 uncertainty-KD weighting、VOS、PU 或 selector fusion 搜参。
### 2026-10-24：第二个 fresh-split 初始化复核（seed=2082）

按 seed=2081 的预注册协议完成第二次 scratch/shared 初始化对照。shared-backbone 将 known-only rejection train→val probe 从 `17.67%` 提升到 `74.00%`、rank95 从 `8` 提升到 `27`；discovery AUROC `0.7719→0.7982`、FPR95 `0.6680→0.5955`、OSCR `0.5748→0.6052`，固定 coverage 下 unknown rejection `24.53%→28.50%`，accepted-known accuracy `71.47%→72.89%`。seed=2081 与 2082 方向一致，支持把 scratch rejection 分支的容量/初始化/优化利用不足列为当前首要瓶颈，并将 shared-backbone 提升为主线候选基线。

这仍不是核心问题已解决的证明：semantic-near novel/known overlap 仍存在，shared 初始化需要更多预注册 seed 复核；当前不叠加 uncertainty-KD weighting、VOS、PU 或 selector fusion 搜参。完整协议和边界见 [`analysis/rejection_capacity_initialization_s2082_20261024.md`](analysis/rejection_capacity_initialization_s2082_20261024.md)，机器结果见 [`analysis/rejection_encoder_init_fresh_s2082.json`](analysis/rejection_encoder_init_fresh_s2082.json)。
两次 fresh split 的汇总见 [`analysis/rejection_capacity_initialization_fresh_summary_2081_2082.md`](analysis/rejection_capacity_initialization_fresh_summary_2081_2082.md)：shared 初始化相对 scratch 平均提升 known-only train→val rejection probe `54.72 pp`、AUROC `0.0303`、AUPR `0.0370`、OSCR `0.0286`，FPR95 下降 `7.28 pp`，固定 coverage 下 unknown rejection 提升 `3.11 pp`。因此当前主线候选固定为 shared-pretrained independent rejection branch；后续只在新预注册 split 上引入一个明确的 uncertainty-aware rejection 机制，不再回到 scratch 分支或同时叠加多个损失。
### 2026-10-24：第三个 fresh-split rejection 分支复核（seed=2083）

第三个 semantic-hard fresh split 延续同一预注册协议完成：`scratch_cnn` 对照与 `shared_backbone` treatment 共享 teacher、student/discovery 配置、4 epoch 预算、mixed nnPU、known-validation-only checkpoint/95% coverage calibration；test 标签仍只用于最终回顾指标。seed=2083 中，known-only rejection train→val probe 为 `18.41%→73.04%`，rank95 为 `8→28`，AUROC `0.7544→0.7899`，FPR95 `0.7115→0.6213`，OSCR `0.5489→0.5756`，固定覆盖下 unknown rejection `19.25%→23.85%`。

seed=2081、2082、2083 的方向完全一致。三 seed treatment−control 平均变化为：known-only train→val probe `+54.69 pp`、rank95 `+19.0`、AUROC `+0.0320`、AUPR `+0.0402`、FPR95 `-7.86 pp`、OSCR `+0.0280`、固定覆盖 unknown rejection `+3.61 pp`。因此当前主线候选固定为 shared-pretrained independent rejection branch，停止继续投入 scratch、LayerNorm、uncertainty-KD weighting、VOS、PU 和 selector fusion 的无目的搜索。

需要保留因果边界：`scratch_cnn` 与 `shared_backbone` 同时改变了 rejection 分支的架构/容量和初始化，三 seed 结果证明的是“branch configuration”稳定有效，不是 initialization-only 的纯因果结论；而且 semantic-near novel/known 的最终分数重叠尚未解决。后续只在 fresh split 上设计一个单因素、明确 uncertainty-aware 的 rejection 机制，并继续遵守 test/mixed-pool 真标签不得用于训练、checkpoint、阈值或超参数选择的约束。详细结果见 [`analysis/rejection_capacity_initialization_s2083_20261024.md`](analysis/rejection_capacity_initialization_s2083_20261024.md) 和 [`analysis/rejection_encoder_init_fresh_s2083.json`](analysis/rejection_encoder_init_fresh_s2083.json)。
### 2026-10-24：shared-backbone uncertainty rejection feature-margin fresh split（seed=2084）

在 shared-backbone 主线上进行了一个严格单因素实验：baseline 为 `alpha_discovery_uncertainty_feature_margin=0`，treatment 为 `0.05`，两臂固定 margin `0.2`，其余 teacher、split、student、mixed-pool nnPU、四 epoch、known-validation-only checkpoint 和 95% coverage calibration 完全一致。treatment 的 feature-margin loss、uncertainty 权重和梯度均非零，机制真实进入训练。

seed=2084 上 treatment 的 AUROC `0.80924→0.81287`、AUPR `0.72029→0.72477`、OSCR `0.60484→0.61572`、KS `0.47000→0.48042`、all-known accuracy `70.75%→71.72%`、accepted-known accuracy `71.86%→72.75%`；unknown rejection 仅 `24.28%→24.48%`，FPR95 `0.60050→0.60183` 略差。因此这是“有希望但尚未确认”的正向机制信号，不是已经解决核心重叠问题的证据。该 loss 继续保持 opt-in，不改默认、不扫权重、不叠加其他损失；只在一个新的预注册 fresh seed 上用完全相同的 `0.05/0.2` 配置复核，若联合拒识/known utility 标准不能复现则停止该支线。协议和完整结果见 [`analysis/shared_rejection_uncertainty_margin_s2084_20261024.md`](analysis/shared_rejection_uncertainty_margin_s2084_20261024.md) 与 [`analysis/shared_rejection_uncertainty_margin_s2084_results.json`](analysis/shared_rejection_uncertainty_margin_s2084_results.json)。
### 2026-10-24：uncertainty rejection feature-margin fresh replication（seed=2085）与支线停止

按 2084 的预注册协议，在新的 semantic-hard seed=2085 上仅复核 `alpha_discovery_uncertainty_feature_margin=0.05`（margin `0.2`）对 shared-backbone rejection branch 的影响。treatment 的 loss、uncertainty 权重和梯度均非零，实验本身有效；但结果为 AUROC `0.80087→0.80612`、AUPR `0.70025→0.71517`、unknown rejection `30.35%→31.38%`、KS `0.46175→0.47292`，同时 FPR95 `0.57783→0.60533` 恶化、OSCR `0.58456→0.57720` 下降、all-known accuracy `68.97%→67.98%` 和 accepted-known accuracy `70.82%→69.51%` 下降。结合 seed=2084 的轻微正向结果，说明该 loss 带来的是 split-sensitive tradeoff，而非稳定的拒识/known utility 联合收益。

因此正式停止 uncertainty-weighted rejection feature-margin 支线：不继续扫 alpha/margin，不叠加 VOS、额外 PU、uncertainty-KD 或 selector fusion，不改默认配置。该实验属于有效的负/不确定结果，不是无效运行；下一优先级回到 semantic-near novel/known overlap 在固定 known coverage 下的 label-free hard-unknown 信号与表示几何审计。完整复核见 [`analysis/shared_rejection_uncertainty_margin_replication_2084_2085_20261024.md`](analysis/shared_rejection_uncertainty_margin_replication_2084_2085_20261024.md)、[`analysis/shared_rejection_uncertainty_margin_s2085_20261024.md`](analysis/shared_rejection_uncertainty_margin_s2085_20261024.md) 和 [`analysis/shared_rejection_uncertainty_margin_s2084_20261024.md`](analysis/shared_rejection_uncertainty_margin_s2084_20261024.md)。
### 2026-10-24：shared-backbone frozen uncertainty-fusion fresh audit（seed=2084/2085）

在已完成的 shared-backbone baseline checkpoint 上做了 evaluation-only 的 uncertainty fusion 复核：control 是原始 `feature_rejector`，treatment 是固定 0.5/0.5 的 `feature_rejector_uncertainty_fusion`；uncertainty-to-error 映射和 95% known-coverage threshold 只用 known validation 拟合。没有重训、替换 checkpoint，也没有用 test/mixed-pool 真标签选 fusion 权重或阈值。

fusion 在两个 fresh split 上都改善 AUROC/AUPR、OSCR、KS 和 calibrated unknown rejection；但 FPR95 在 2084 改善 `-2.25 pp`、在 2085 恶化 `+0.82 pp`，且 test known acceptance 分别下降 `0.38/0.97 pp`。因此它比刚停止的 training-time feature-margin 更有希望，但仍存在 split-dependent operating-point tradeoff。当前只保留为显式 opt-in 候选 score，不改默认、不在这两个 seed 上调 fusion 权重；若继续，必须在新 seed 上固定规则并联合报告 FPR95、unknown rejection、known acceptance、accepted-known accuracy、OSCR、automatic-K 和聚类质量。详细记录见 [`analysis/shared_rejection_uncertainty_fusion_fresh_s2084_s2085_20261024.md`](analysis/shared_rejection_uncertainty_fusion_fresh_s2084_s2085_20261024.md) 和 [`analysis/shared_rejection_uncertainty_fusion_fresh_s2084_s2085_20261024.json`](analysis/shared_rejection_uncertainty_fusion_fresh_s2084_s2085_20261024.json)。
### 2026-10-24：semantic-hard classwise false-accept diagnostic（seed=2084/2085）

对 shared-backbone baseline 的冻结输出做了事后 classwise/coarse false-accept 诊断，仅用于描述核心重叠结构。2084/2085 的总体 novel false-accept 分别为 `75.73%/69.65%`；people、flowers、trees 等 coarse group 在两个 split 都偏难，但 18 个共同 novel 类别的 classwise false-accept 相关仅 `r=0.453`。这说明 semantic-near overlap 确实集中在部分 coarse 结构中，却不足以支持从 test 标签导出类别权重或 selector 规则。该诊断没有改变模型、checkpoint、阈值或方法选择；下一步若做 taxonomy-aware 方法，必须只用 known train/validation 与固定 coarse metadata 预先定义信号，并联合报告 contamination、固定 coverage unknown rejection、FPR95、OSCR、known utility 和 class-tail coverage。详细记录见 [`analysis/semantic_hard_classwise_false_accept_s2084_s2085_20261024.md`](analysis/semantic_hard_classwise_false_accept_s2084_s2085_20261024.md)。

### 2026-10-24：shared-backbone rejection 输入归一化单因素复核（seed=2087）

在前三个 fresh split 已确认 `shared_backbone` rejection 分支优于 scratch 分支后，继续只检验一个因素：将 copied pretrained rejection encoder 的输出在 rejection projector 前做 `LayerNorm`。control/treatment 共享 split-matched teacher、student/discovery 配置、四 epoch、mixed-pool nnPU、known-validation-only checkpoint 选择和 95% known-coverage calibration；唯一算法差异是 `independent_rejection_input_norm=none` vs `layernorm`。VOS、rejection decorrelation、额外 PU、uncertainty-KD 和 selector fusion 均关闭，test 标签只用于最终回顾指标。

| 指标 | none | LayerNorm | treatment - control |
|---|---:|---:|---:|
| AUROC | 0.80773 | 0.80401 | -0.00373 |
| AUPR | 0.71504 | 0.70008 | -0.01496 |
| FPR95 | 0.59800 | 0.57767 | -2.03 pp |
| OSCR | 0.59779 | 0.59184 | -0.00596 |
| score KS | 0.45892 | 0.46342 | +0.00450 |
| unknown below known q95 | 70.15% | 72.90% | +2.75 pp |
| test known acceptance | 92.97% | 94.22% | +1.25 pp |
| calibrated unknown rejection | 36.28% | 29.38% | -6.90 pp |
| accepted-known accuracy | 71.96% | 70.85% | -1.11 pp |
| rejection rank95 | 28 | 29 | +1 |
| known train→validation rejection probe | 71.52% | 72.56% | +1.04 pp |

LayerNorm 只带来很小的表征变化和 FPR95 改善，却降低 AUROC/AUPR/OSCR、固定工作点 unknown rejection、分数重叠和 known utility；因此未通过预注册联合标准。该方向正式停止，不改默认配置，也不在该 split 上继续调归一化位置或强度。当前 shared-backbone 仍只是主线候选基线，semantic-near novel/known overlap 尚未解决。下一步回到 hard-unknown supervision/data protocol，仍只预注册一个 label-free 单因素机制，并联合报告候选污染、尾类覆盖、固定 coverage 拒识、排序指标和 known utility。完整记录见 [`analysis/shared_rejection_input_norm_s2087_20261024.md`](analysis/shared_rejection_input_norm_s2087_20261024.md)、[`analysis/shared_rejection_input_norm_representation_s2087.json`](analysis/shared_rejection_input_norm_representation_s2087.json) 和 [`scripts/run_shared_rejection_input_norm_pair.py`](scripts/run_shared_rejection_input_norm_pair.py)。

### 2026-10-24：semantic-hard shared-boundary selector 来源对照（seed=2088）

本轮完成了一次严格的 fresh-split 单因素配对：control 由 student 选择 shared-feature support-boundary candidates，treatment 由 split-matched frozen teacher 选择 candidates。两臂共享 teacher、shared-backbone rejection branch、mixed pool `5400`、known prior `0.2`、candidate ratio `0.25`、selection-conditional soft nnPU、standard KD、known-validation-only checkpoint 和 95% known-coverage calibration；uncertainty-KD、VOS、额外 PU、fusion 和其他 selector 均关闭。pool/test 真标签未参与训练、checkpoint、阈值或方法选择，候选污染和逐类召回仅作 mask 形成后的 retrospective audit。

| 指标 | student selector | teacher selector | teacher − student |
|---|---:|---:|---:|
| AUROC / AUPR | 0.75429 / 0.64148 | 0.75562 / 0.64354 | +0.00134 / +0.00206 |
| FPR95 / OSCR | 0.67733 / 0.55125 | 0.66200 / 0.55518 | −1.53 pp / +0.00393 |
| calibrated unknown rejection | 19.15% | 15.88% | −3.28 pp |
| test known acceptance | 95.55% | 96.27% | +0.72 pp |
| accepted-known accuracy | 70.02% | 69.60% | −0.42 pp |
| cluster NMI / ARI | 0.51560 / 0.16458 | 0.50065 / 0.13788 | −0.01495 / −0.02670 |
| candidate contamination / unknown recall | 10.88% / 27.90% | 15.37% / 26.47% | +4.49 / −1.43 pp |

两臂的 candidate ratio、effective prior、boundary loss 和 rejection-branch gradient 均通过审计，说明实验真实执行；但 teacher selector 没有改善核心 fixed-coverage 拒识，且候选污染和聚类变差。因此该方向记录为有效负结果，不改默认配置，不继续在该 split 上扫描 selector 或预算。当前核心瓶颈仍是 semantic-near novel/known 的 rejection 表征与分数重叠。完整报告见 [`analysis/semantic_hard_boundary_selector_s2088_20261024.md`](analysis/semantic_hard_boundary_selector_s2088_20261024.md)，机器结果见 [`analysis/semantic_hard_boundary_selector_s2088_retry.json`](analysis/semantic_hard_boundary_selector_s2088_retry.json)，runner 见 [`scripts/run_semantic_hard_boundary_selector_pair.py`](scripts/run_semantic_hard_boundary_selector_pair.py)。

### 2026-10-24：fixed validation-only uncertainty fusion 第四个 fresh split（seed=2089）

在 2084–2086 的固定 fusion 复核后，按原预注册规则在全新的 semantic-hard seed=2089 上继续验证：control 是 `feature_rejector`，treatment 是固定的 `0.5` feature-rejector score + `0.5` known-validation-calibrated uncertainty risk。两臂使用同一个冻结 shared-backbone student checkpoint，95% threshold 和 uncertainty-to-error 映射只使用 known validation；没有训练期 uncertainty loss，也没有使用 test/mixed-pool 真标签选择方法或权重。

| 指标 | feature rejector | fixed uncertainty fusion | treatment − control |
|---|---:|---:|---:|
| AUROC / AUPR | 0.78817 / 0.68296 | 0.79408 / 0.70571 | +0.00591 / +0.02274 |
| FPR95 / OSCR | 0.62850 / 0.58219 | 0.63233 / 0.58702 | +0.38 pp / +0.00482 |
| calibrated unknown rejection | 23.90% | 26.38% | +2.48 pp |
| test known acceptance | 95.25% | 95.50% | +0.25 pp |
| accepted-known accuracy | 70.78% | 70.68% | −0.10 pp |
| cluster K | 35 | 27 | −8 |
| cluster NMI / ARI | 0.48763 / 0.16233 | 0.47290 / 0.21278 | −0.01473 / +0.05045 |

seed=2089 满足预注册联合标准。结合 seed=2084–2086，固定 fusion 在 4 个 fresh split 中通过 `3/4`，平均 AUROC/AUPR、OSCR 和 calibrated unknown rejection 均改善；但 known acceptance 在四个 split 都下降，且聚类指标并不一致。因此它仍是目前最有希望的显式 opt-in uncertainty score，不提升为默认，也不继续在这些 split 上搜索 fusion 权重或 score mode。完整报告见 [`analysis/shared_rejection_fusion_fresh_s2089_20261024.md`](analysis/shared_rejection_fusion_fresh_s2089_20261024.md)，机器结果见 [`analysis/shared_rejection_fusion_fresh_s2089.json`](analysis/shared_rejection_fusion_fresh_s2089.json)，四 split 汇总见 [`analysis/shared_rejection_fusion_fresh_2084_2089_summary_20261024.md`](analysis/shared_rejection_fusion_fresh_2084_2089_summary_20261024.md)。

随后对 seed=2089 的冻结 checkpoint 做了 evaluation-only calibration stability audit。control/fusion 都只导出 `731` 个 known-validation score，source index 完全对齐，metadata 确认不含 test 样本且没有导出标签。2,000 次 paired bootstrap/OOB 显示 known acceptance 均值为 `94.83%/94.76%`，但 OOB 2.5–97.5% 区间分别约为 `91.13–97.99%` 和 `90.87–97.78%`。这说明 95% 尾部分位数存在明显有限样本不确定性；它是 calibration risk 诊断，不是 unknown rejection 或跨 split coverage 的证据。完整记录见 [`analysis/shared_rejection_fusion_calibration_s2089_20261024.md`](analysis/shared_rejection_fusion_calibration_s2089_20261024.md)，机器结果见 [`analysis/shared_rejection_fusion_calibration_s2089.json`](analysis/shared_rejection_fusion_calibration_s2089.json)，导出/审计脚本见 [`scripts/audit_shared_rejection_fusion_calibration.py`](scripts/audit_shared_rejection_fusion_calibration.py)。

同一 evaluation-only 审计随后扩展到 2084、2085、2086 冻结 checkpoint。四个 split 的 OOB known acceptance 均值为 control `0.9479`、fusion `0.9480`，平均 OOB 区间宽度约为 `0.0688/0.0689`；因此 validation q95 的有限样本波动具有跨 split 一致性，不能把单次命中 95% 当作稳定 coverage transfer 的证明。该审计没有产生新的性能选择，也没有使用 test/mixed-pool 标签；fusion 继续保留为 opt-in。汇总见 [`analysis/shared_rejection_fusion_calibration_2084_2089_summary_20261024.md`](analysis/shared_rejection_fusion_calibration_2084_2089_summary_20261024.md)，脚本见 [`scripts/summarize_shared_rejection_fusion_calibration.py`](scripts/summarize_shared_rejection_fusion_calibration.py)。

进一步补充了 fusion 分量导出与几何审计：seed=2089 的两个 known-validation z-score 分量完全重构最终 fusion score，Pearson 相关为 `0.6594`，约 `43.37%` 的 known validation 样本两个分量同时为正；rejector 分量连续，而 isotonic calibrated uncertainty 分量只有 `14` 个离散值。说明当前 known-acceptance trade-off 更可能来自相关风险信号的固定叠加与 uncertainty 校准的粗粒度，而不是 raw score scale 或代码接线错误。该诊断不改变固定 `0.5/0.5` 规则，也不据此调权重；若后续验证 gated/conservative fusion，必须作为新的单因素方法在 fresh split 上预注册。详细记录见 [`analysis/shared_rejection_fusion_components_s2089_20261024.md`](analysis/shared_rejection_fusion_components_s2089_20261024.md)，机器结果见 [`analysis/shared_rejection_fusion_components_s2089.json`](analysis/shared_rejection_fusion_components_s2089.json)。

### 2026-10-24：signed class-conditional support boundary fresh pair（seed=2091）

为检验“现有 PU-kNN boundary 只对混合池做向外风险、没有显式保护已知样本 support 内部”这一机制假设，新增了严格 opt-in 的 `signed_support` 目标。control 使用原有 `outward` PU-kNN 风险；treatment 在相同 nnPU 混合池风险之外，对带标签 known train batch 中落在自身类别 support 外的样本施加向内梯度。两臂共享 fresh semantic-hard split、teacher、四 epoch 预算、selection-conditional single-view shared-boundary 候选事件、kNN bank、检测器和 known-validation-only 95% coverage 校准；唯一算法因素为 `discovery_knn_boundary_objective`。

seed=2091 的目标和梯度均真实生效：两臂每个 epoch 的 boundary gradient 都非零，平均范数为 `1.465`（outward）和 `1.710`（signed）。但 treatment 的 AUROC/AUPR 仅小幅变化，FPR95 从 `0.57483` 恶化到 `0.60117`，OSCR 从 `0.58735` 降到 `0.58102`，固定 coverage 下 unknown rejection 从 `28.95%` 降到 `25.63%`，accepted-known accuracy 也下降 `0.91 pp`。因此该机制没有改善核心 fixed-coverage 拒识问题，停止 signed-kNN boundary 分支，不扫描权重、margin、radius 或 selector，不改默认；保留为有效但明确的负结果，下一步回到表示容量与 hard-unknown 信号覆盖审计。完整记录见 [`analysis/signed_knn_boundary_pair_s2091_20261024.md`](analysis/signed_knn_boundary_pair_s2091_20261024.md)，机器结果见 [`analysis/signed_knn_boundary_pair_s2091.json`](analysis/signed_knn_boundary_pair_s2091.json)，runner 和 post-run audit 分别见 [`scripts/run_signed_knn_boundary_pair.py`](scripts/run_signed_knn_boundary_pair.py) 与 [`scripts/audit_signed_knn_boundary_pair.py`](scripts/audit_signed_knn_boundary_pair.py)。
### 2026-10-24：fixed validation-only uncertainty fusion 第五个 fresh split（seed=2092）

按预注册协议完成了新的 semantic-hard seed=2092 复核。control 为
`feature_rejector`，treatment 为固定的 `0.5 × feature-rejector + 0.5 ×
known-validation-calibrated uncertainty risk`；两臂共享同一个 frozen
shared-backbone student checkpoint、mixed-pool nnPU 训练协议和
known-validation-only 95% coverage calibration。没有使用 test/mixed-pool
标签进行训练、checkpoint 选择、阈值校准、score 选择或 fusion 权重选择。

seed=2092 的结果为：AUROC `0.80063→0.81616`，AUPR
`0.70208→0.73331`，FPR95 `0.59500→0.57983`，OSCR
`0.59817→0.60692`，固定 coverage 未知拒绝 `25.30%→34.08%`，接受后
known accuracy `72.01%→72.14%`；test known acceptance 从 `95.08%` 降至
`94.22%`，该 trade-off 明确保留记录。该 split 通过预注册联合标准。

合并 2084、2085、2086、2089、2092 五个 fresh split 后，固定 fusion 在
`4/5` 个 split 通过联合标准，平均 AUROC/AUPR/OSCR/固定 coverage 未知拒绝
均改善，但 known acceptance 在五个 split 均下降（平均 `-0.57 pp`）。因此
该 score 现在是有较强复现信号的显式 opt-in 候选，仍不改默认，也不再扫描
fusion 权重、阈值或 score mode；它没有解决 semantic-near novel/known 的
核心重叠问题。完整记录见 [`analysis/shared_rejection_fusion_fresh_s2092_20261024.md`](analysis/shared_rejection_fusion_fresh_s2092_20261024.md)、
[`analysis/shared_rejection_fusion_fresh_2084_2092_summary_20261024.md`](analysis/shared_rejection_fusion_fresh_2084_2092_summary_20261024.md)
和 [`analysis/shared_rejection_fusion_fresh_s2092.json`](analysis/shared_rejection_fusion_fresh_s2092.json)。下一步回到 rejection 表征容量与
label-free hard-unknown signal coverage，不继续在 fusion 上调参。

### 2026-10-24：fixed validation-only uncertainty fusion 第六个 fresh split（seed=2098）

按预注册协议完成 seed=2098，control/treatment 共用同一新训练并冻结的 student checkpoint，仅 discovery `score_mode` 不同；协议审计确认其余 rejector 字段、threshold policy、mixed nnPU 和 known-validation-only calibration 均匹配。固定 0.5/0.5 fusion 相比 feature-rejector control：AUROC `0.79023→0.81372`、AUPR `0.68181→0.73346`、FPR95 `0.60500→0.60750`、OSCR `0.60291→0.61293`、known-validation-target 工作点 unknown rejection `23.325%→30.125%`，accepted-known accuracy `73.211%→72.813%`。因此该 split 通过全部预注册联合标准；实际 known acceptance 为 `95.45%`，仍需考虑有限验证样本带来的 coverage 波动。

六个 fresh split 合并后为 `5/6` 通过；平均 AUROC/AUPR/OSCR 与工作点 unknown rejection 均改善。known acceptance 不是每个 split 都下降（六个中四降、两升），因此将其描述为 split-dependent operating-point trade-off。固定 fusion 继续作为 opt-in 候选，不提升默认，不根据该 split 调权重，也不声称已解决 semantic-near novel/known overlap。汇总见 [`analysis/shared_rejection_fusion_fresh_2084_2098_summary_20261024.md`](analysis/shared_rejection_fusion_fresh_2084_2098_summary_20261024.md)，seed=2098 详细记录见 [`analysis/shared_rejection_fusion_fresh_s2098_20261024.md`](analysis/shared_rejection_fusion_fresh_s2098_20261024.md)，预注册协议见 [`analysis/shared_rejection_fusion_fresh_s2098_protocol_20261024.md`](analysis/shared_rejection_fusion_fresh_s2098_protocol_20261024.md)。后续优先回到 label-free hard-unknown 训练信号覆盖与已知类 support 保护，而不是继续扫描 fusion 权重。

### 2026-10-24：fixed validation-only uncertainty fusion 第七个 fresh split（seed=2103）

按预注册固定 0.5/0.5 fusion 协议完成第七个 semantic-hard split。control/treatment 共用同一冻结 student、mixed-pool nnPU 训练与 known-validation-only 95% coverage 校准；配对审计确认除 `score_mode` 外协议字段一致，阈值策略一致，验证接受率均为 94.9176%，未使用 test/mixed-pool labels。

| seed=2103 | feature-rejector control | fixed fusion | treatment - control |
|---|---:|---:|---:|
| AUROC / AUPR | 0.804584 / 0.696878 | 0.812403 / 0.707485 | +0.007820 / +0.010606 |
| FPR95 / OSCR | 0.582667 / 0.608177 | 0.563167 / 0.612898 | -1.95 pp / +0.004722 |
| Test known acceptance | 94.233% | 94.617% | +0.38 pp |
| calibrated-workpoint unknown rejection | 28.475% | 28.075% | -0.40 pp |
| accepted-known accuracy | 72.957% | 72.697% | -0.26 pp |
| accepted-correct fraction | 68.750% | 68.783% | +0.03 pp |
| automatic K / NMI / ARI | 41 / 0.48050 / 0.13902 | 36 / 0.47741 / 0.13655 | -5 / -0.00308 / -0.00247 |

**判定：未通过预注册联合标准。** 虽然 AUROC、AUPR、FPR95、OSCR 均改善，但固定校准工作点 unknown rejection 下降 0.40 pp，低于要求的至少 +2 pp。该 split 再次说明排序改善不能直接等同新类拒识成功。七个 fresh split 汇总为 `5/7` 通过，平均 paired delta：AUROC `+0.01168`、AUPR `+0.02534`、FPR95 `-0.733 pp`、OSCR `+0.00607`、unknown rejection `+4.39 pp`。固定 fusion 继续保持 opt-in，不改默认、不根据测试结果搜索权重；当前 evidence 表明有平均收益但存在明确 split-dependent operating-point trade-off。详见 [seed=2103 详细报告](analysis/shared_rejection_fusion_fresh_s2103_20261024.md)、[七 split 汇总](analysis/shared_rejection_fusion_fresh_2084_2103_summary_20261024.md) 和[预注册协议](analysis/shared_rejection_fusion_fresh_s2103_protocol_20261024.md)。

### 2026-10-24：rejection embedding 压缩 fresh 对照（seed=2099）

基于 seed=2094 中 256d 端到端变差、但 rejection rank95 仅为 32 的现象，预注册检验 128d control 对 64d treatment，测试“减少可能冗余维度是否提升泛化”。runner 最初因默认 split 路径硬编码 2094 而在训练前拒绝 seed 2099；已修正为默认按 `--seed` 生成 split 路径后，同一条件成功运行。fresh split 两臂仅 `rejection_feature_dim` 不同，使用 split-matched teacher、shared-backbone 初始化、四 epoch、mixed nnPU、known-validation checkpoint 与 known-validation-only 95% coverage calibration；test/mixed-pool 标签未用于训练或选择。

64d 未通过预注册联合标准：AUROC `0.78112→0.78023`、AUPR `0.67144→0.67099`、FPR95 `0.62167→0.63483`、OSCR `0.59059→0.58737`、校准工作点 unknown rejection `21.20%→19.63%`、accepted-known accuracy `72.02%→71.66%`。维度压缩假设在该 fresh split 上不获支持；停止维度搜索，不在 seed 2099 扫更小/中间维数，也不改默认。该负结果促使后续工作回到训练信号覆盖和 label-free known-support guard，而非继续后验容量调参。预注册协议、结果与机器记录分别见 [`analysis/rejection_embedding_compression_protocol_s2099_20261024.md`](analysis/rejection_embedding_compression_protocol_s2099_20261024.md)、[`analysis/rejection_embedding_compression_s2099_20261024.md`](analysis/rejection_embedding_compression_s2099_20261024.md) 和 [`analysis/rejection_embedding_compression_s2099.json`](analysis/rejection_embedding_compression_s2099.json)。

此前又对五个 paired discovery report 做了严格协议复核：除预注册的
`score_mode` 外，control/treatment 的 rejector supervision、mixed-pool
语义、hard-label 开关和阈值策略必须逐字段一致；汇总脚本现在会在发现任何
隐藏协议差异时直接报错，并由 [`tests/test_fresh_fusion_summary.py`](tests/test_fresh_fusion_summary.py)
覆盖该约束。2084–2086 的冻结 rejection 表征审计也已确定性复跑并与原始
JSON 完全一致；该审计仍只是机制证据，不是新的端到端方法收益。
复跑记录见 [`analysis/rejection_representation_audit_rerun_check_20261024.md`](analysis/rejection_representation_audit_rerun_check_20261024.md)。

### 2026-10-24：shared-backbone rejection embedding capacity 对照（seed=2094）

为检验 shared-backbone independent rejection branch 的低有效秩是否只是
embedding dimension 不足，完成了预注册的单因素对照：control 使用
`rejection_feature_dim=128`，treatment 使用 `256`。两臂共享同一 teacher、
semantic-hard 60/40 split、四 epoch 预算、mixed-pool nnPU、known-validation
checkpoint 选择和 known-validation-only 95% coverage 校准；runner 审计确认
除维度和输出路径外没有配置差异，test/mixed-pool 真值未用于训练、选择或校准。

| 指标 | 128 维 | 256 维 | treatment-control |
|---|---:|---:|---:|
| AUROC / AUPR | 0.80622 / 0.71190 | 0.79232 / 0.68061 | -0.01390 / -0.03129 |
| FPR95 / OSCR | 0.58417 / 0.60444 | 0.60650 / 0.59630 | +2.23 pp / -0.00814 |
| 固定 coverage 未知拒绝 | 31.43% | 22.55% | -8.88 pp |
| test known acceptance | 93.92% | 95.22% | +1.30 pp |
| accepted-known accuracy | 72.37% | 71.92% | -0.45 pp |
| score KS / unknown below known q95 | 0.45833 / 72.15% | 0.44467 / 77.08% | -0.01367 / +4.93 pp |

确定性表征审计确认 treatment 的输出形状确实为 `[10000, 256]`，但有效秩只从
`rank95=29` 增至 `32`，participation 从 `16.90` 降至 `16.59`，
rejection→shared cross-R² 从 `0.61072` 升至 `0.64721`。因此简单扩容没有产生
新的可用拒识信息，且端到端指标全面变差；该方向记录为有效负结果，不改默认配置，
也不在 seed=2094 上继续扫描维度。完整协议、机器结果和表征审计见
[`analysis/rejection_capacity_protocol_s2094_20261024.md`](analysis/rejection_capacity_protocol_s2094_20261024.md)、
[`analysis/rejection_capacity_s2094.json`](analysis/rejection_capacity_s2094.json)、
[`analysis/rejection_capacity_s2094_baseline_representation_audit.json`](analysis/rejection_capacity_s2094_baseline_representation_audit.json)
和 [`analysis/rejection_capacity_s2094_capacity_256_representation_audit.json`](analysis/rejection_capacity_s2094_capacity_256_representation_audit.json)。
下一步转向新的、明确 label-free hard-unknown signal 机制，不继续在容量或 fusion 权重上盲目搜索。

### 2026-10-24：MC-dropout selector 稳定性审计与下一步配对实验

针对此前冻结 checkpoint 上出现的 MC-dropout 候选池正向信号，固定
`shared_rejection_uncertainty_margin_s2084_baseline/student.pt`、混合池 5,400、
候选比例 0.5 和 MC=20，只改变随机前向 seed（0/1/2/3）。池标签只在选择完成后
用于 contamination、unknown recall 和尾类覆盖统计，未参与 selector、训练、阈值或方法选择。

四个随机 seed 的平均结果为：当前 entropy+uncertainty 的 contamination/unknown
recall/novel median recall 为 `9.37%/56.64%/55.91%`；MC epistemic MI 为
`11.76%/55.15%/58.14%`，selector 平均 Jaccard `0.699`；MC epistemic + head
uncertainty 为 `7.64%/57.73%/62.20%`，平均 Jaccard `0.939`；epistemic/head
rank fusion 为 `8.20%/57.37%/63.85%`，平均 Jaccard `0.802`。因此
`mc_epistemic_plus_head_uncertainty` 是较稳定的候选池诊断信号，但它仍不是端到端
训练收益；rank-fusion 的尾类最小召回更差，也不作为下一轮训练因素。

该审计只支持在全新 semantic-hard split 上做一次预注册单因素配对：control 为
`entropy_uncertainty`，treatment 为 `mc_epistemic_head_fusion`；shared-backbone
independent rejection、mixed-pool nnPU、候选比例 0.5、MC=20、known-validation-only
95% coverage calibration 以及其他训练设置全部固定。不扫描 MC 次数、候选比例或融合
权重，不改默认配置。若联合拒识与 known utility 不能改善，则关闭 MC selector 支线，
回到 label-free hard-unknown 表征机制。完整汇总见
[`analysis/mc_dropout_selector_stability_s2084_20261024.md`](analysis/mc_dropout_selector_stability_s2084_20261024.md)，
协议见 [`analysis/mc_dropout_selector_stability_protocol_20261024.md`](analysis/mc_dropout_selector_stability_protocol_20261024.md)。

**配对实验结论更正（seed=2095）：** 实际完成的 treatment 是固定 50/50 rank fusion，
不是上述审计分数更好的 raw `epistemic MI + head uncertainty`。两臂其余设置匹配；
rank fusion 的 AUROC/AUPR/OSCR 分别从 `0.80676/0.71930/0.62289` 变为
`0.80524/0.71489/0.62097`，unknown rejection 从 `28.58%` 降至 `24.55%`，
known acceptance 则升高 `1.10 pp`。因此这不是联合收益，关闭 rank-fusion 训练支线，
不扫权重或预算。raw-sum 与 rank-fusion 是不同算法；raw-sum selector 已实现为独立
opt-in 模式并加单元测试，但没有端到端结果，不能据此宣称有效。seed=2095 的详细
协议、指标和证据边界见
[`analysis/mc_candidate_selector_pair_s2095_20261024.md`](analysis/mc_candidate_selector_pair_s2095_20261024.md)。
随后按冻结协议在独立 semantic-hard seed=2096 上测试审计支持的 raw
`epistemic MI + head uncertainty` selector。AUROC/AUPR/OSCR 分别提升
`0.00342/0.00087/0.01316`，unknown rejection 提升 `1.35 pp`，known
acceptance 仅下降 `0.10 pp`，accepted-known accuracy 提升 `1.31 pp`。
这是方向一致但仅单 split 的初步正向证据，拒识绝对水平仍低；保持 opt-in，
不调权重/预算，需在另一个 untouched split 上按同条件复核后才考虑更广泛结论。
报告见 [`analysis/mc_rawsum_selector_pair_s2096_20261024.md`](analysis/mc_rawsum_selector_pair_s2096_20261024.md)。
随后按同条件在 untouched semantic-hard seed=2097 复核。配置核验确认除
`rejector_candidate_mode` 及输出路径/已选 checkpoint 统计外，训练配置没有其他差异；
两臂 discovery 配置一致，均使用 mixed-pool nnPU feature rejector，并仅用 known
validation 做 95% coverage 校准。seed=2097 的 AUROC/AUPR/FPR95 小幅改善，但 OSCR、
unknown rejection（`30.18%→29.85%`）、accepted-known accuracy
（`70.15%→69.46%`）略降，known acceptance 增加 `1.05 pp`。因此 raw-sum selector
在两次配对中只呈现不一致的探索性信号，仍不足以证明联合收益，且绝对未知拒识率
仍低；不据测试集调参、不改默认值，并停止该 selector 分支的权重/预算探索。
这项辅助候选选择实验也不等同于验证“基于不确定性知识蒸馏的新类发现”核心主张；
后续回到 semantic-near known/novel 表征与分数重叠，以及保护 hard-known 的 label-free
hard-unknown 训练信号。保留 shared-pretrained independent rejection branch 为当前基线候选；
此前 uncertainty-KD 复核方向混合，不盲目再扫不确定性权重，若改 KD 目标须预注册并与
standard KD 和当前 no-KD 参考做隔离对照。
seed=2097 详细协议和结果见
[`analysis/mc_rawsum_selector_pair_s2097_20261024.md`](analysis/mc_rawsum_selector_pair_s2097_20261024.md)。

### 2026-10-24：MC epistemic + head uncertainty raw-sum seed=2100 复核

按预注册协议在独立 semantic-hard seed=2100 完成了 raw
`epistemic MI + head uncertainty` selector 的第三次端到端配对复核。
control 为 `entropy_uncertainty`，treatment 为
`mc_epistemic_plus_head_uncertainty`；两臂共享同一 split-matched teacher、
50% 候选预算、20 次 MC、四 epoch、shared-pretrained independent rejection
branch、mixed-pool nnPU、known-validation-only checkpoint 和 95% coverage
calibration。配置和 artifact 审计通过，`hard_labels_used=false` 且
`test_labels_used_for_training_or_calibration=false`。

| 指标 | entropy control | MC raw-sum | treatment - control |
|---|---:|---:|---:|
| AUROC | 0.78725 | 0.77700 | -0.01025 |
| AUPR | 0.67502 | 0.66572 | -0.00930 |
| FPR95 | 0.59667 | 0.61017 | +1.35 pp |
| OSCR | 0.59643 | 0.58837 | -0.00806 |
| Test known acceptance | 96.03% | 95.93% | -0.10 pp |
| calibrated unknown rejection | 19.55% | 18.40% | -1.15 pp |
| accepted-known accuracy | 72.20% | 72.03% | -0.17 pp |
| correctly accepted fraction | 69.33% | 69.10% | -0.23 pp |

seed=2100 未通过预注册联合标准：排序、OSCR、固定 coverage unknown
rejection 均下降，FPR95 恶化 1.35 pp。与 seed=2096 的正向结果、seed=2097
的混合结果合并后，raw-sum selector 的跨 split 证据仍不稳定，停止候选比例、
MC 次数和 score 权重搜索，不改默认配置。该结果是有效的负配对实验，但只否定
当前 selector 支线，不能推出所有不确定性信号或 uncertainty-KD 都无效。后续回到
semantic-near known/novel 表征与分数重叠，以及 label-free hard-unknown 信号覆盖；
完整记录见 [`analysis/mc_rawsum_selector_pair_s2100_20261024.md`](analysis/mc_rawsum_selector_pair_s2100_20261024.md)。

### 2026-10-24：direct teacher uncertainty transfer seed=2101

为补上当前 uncertainty-KD 实现中的机制缺口，在独立 semantic-hard seed=2101
上比较了原有 student confidence target 与直接回归 frozen teacher uncertainty
head 的 `teacher` target；teacher 本身没有 independent rejection branch，
该标量被传给 student rejection-uncertainty head。两臂共享 teacher、shared-pretrained
independent rejection branch、mixed-pool nnPU、四 epoch、known-validation-only
checkpoint 和 95% coverage calibration；配置审计仅发现 target mode、路径和
validation-selected checkpoint 字段差异。treatment 的 uncertainty loss 四个
epoch 均非零：`0.10910, 0.09345, 0.08793, 0.08549`，因此实验真实执行了直接
teacher uncertainty 蒸馏。

| 指标 | confidence target | teacher target | treatment - control |
|---|---:|---:|---:|
| AUROC | 0.79122 | 0.79483 | +0.00361 |
| AUPR | 0.68374 | 0.67594 | -0.00780 |
| FPR95 | 0.60633 | 0.59400 | -1.23 pp |
| OSCR | 0.59700 | 0.60812 | +0.01112 |
| calibrated unknown rejection | 26.15% | 19.90% | -6.25 pp |
| accepted-known accuracy | 72.89% | 73.52% | +0.62 pp |
| correctly accepted fraction | 68.62% | 70.23% | +1.62 pp |
| automatic K / NMI / ARI | 35 / 0.49603 / 0.16340 | 32 / 0.51229 / 0.15693 | -3 / +0.01626 / -0.00647 |

该 treatment 未通过联合标准：虽然 AUROC、FPR95、OSCR 和 known utility 部分改善，
但核心 fixed-coverage unknown rejection 下降 `6.25 pp`，AUPR 也下降。因此“学生
学到了教师 uncertainty 数值”已被确认，但标量 uncertainty 一致性没有转化为新类
拒识收益；停止该直接 target 变体，不调 MSE 系数、不替换 teacher score、不改默认。
这不等于否定所有 uncertainty distillation，后续继续围绕 semantic-near novel/known
分数重叠和 hard-unknown 信号覆盖。完整报告见
[`analysis/teacher_uncertainty_transfer_s2101_20261024.md`](analysis/teacher_uncertainty_transfer_s2101_20261024.md)。

### 2026-10-24：rejection-feature KD fresh split seed=2102

为直接测试“基于不确定性知识蒸馏”是否能改善 rejection 表征而不是只匹配标量
uncertainty，在 fresh semantic-hard seed=2102 上比较了 `alpha_rejection_feat_kd=0`
与 `0.1`。两臂共享带 128 维 rejection embedding 的冻结 teacher、shared-pretrained
independent rejection branch、四 epoch、mixed-pool nnPU、known-validation checkpoint
selection 和 95% known-coverage calibration。新增的
`teacher_rejection_feature_dim=128` 只用于保证两臂加载同一个 teacher 架构；配置审计
确认除该单因素、路径和 validation-selected checkpoint 字段外没有训练配置差异，且
没有使用 mixed-pool/test labels。

该路径真实生效：treatment rejection-feature KD loss 为
`0.227385, 0.165860, 0.144463, 0.133811`，对应 rejection 梯度范数为
`0.056047, 0.037592, 0.032083, 0.028235`；control 全程为零。结果为 AUROC
`0.800266→0.806794`、AUPR `0.697525→0.704745`、FPR95
`59.03%→58.63%`、OSCR `0.612721→0.624250`，但 calibrated unknown rejection
`31.275%→25.025%`，下降 `6.25 pp`；accepted-known accuracy 仅
`74.491%→74.630%`。因此它与 direct teacher-uncertainty transfer 一样，改善了
排序/表征诊断却没有改善核心 fixed-coverage unknown rejection，未通过联合标准。
停止该 KD 目标和系数在此 split 上的继续搜索，不改默认；保留显式 teacher rejection
维度参数以保证后续实验可复现。完整记录见
[`analysis/rejection_feature_kd_s2102_20261024.md`](analysis/rejection_feature_kd_s2102_20261024.md)。

### 2026-10-25：rejection-feature KD weighting mechanism split seed=2104

seed=2102 的 no-KD vs uncertainty-weighted KD 对照无法区分 feature KD 本身与
teacher-uncertainty weighting 的影响。因此在 fresh semantic-hard seed=2104 固定
`alpha_rejection_feat_kd=0.1`，只比较 rejection-feature KD 的 uniform weighting 与
detached teacher-uncertainty weighting；两臂共享同一 split-matched teacher、student
recipe、四 epoch、mixed-pool nnPU、known-validation checkpoint 和 95% coverage
calibration。主 logits KD 的 uncertainty weighting 在两臂中保持不变。配置、标签隔离、
非零 loss/梯度及 discovery 均通过审计，没有使用 mixed-pool hard labels 或 test labels。

不确定性加权相对均匀权重的变化为：AUROC `0.792513→0.781977`（`-0.010536`）、
AUPR `0.693633→0.674539`（`-0.019094`）、FPR95 `61.97%→63.30%`
（恶化 `1.33 pp`）、OSCR `0.586225→0.578877`，固定 known-validation 95% coverage
下 unknown rejection `26.50%→21.95%`（下降 `4.55 pp`），accepted-known accuracy
`71.13%→70.67%`。自动聚类 NMI `0.47619→0.47428`、ARI
`0.15111→0.13029`，也未见改善。两臂 feature-KD loss 四 epoch 均非零；uniform 为
`0.437950, 0.300136, 0.258880, 0.235789`，uncertainty-weighted 为
`0.255388, 0.198873, 0.172720, 0.157698`，对应 rejection 梯度也非零，因此这是
真实执行的机制负结果，而非未生效路径。

结论：seed=2104 上 uncertainty weighting 相较 uniform 有害，未通过预注册联合标准；
停止该 weighting 变体，不改默认。这个配对不能单独证明 uniform feature KD 优于 no-KD，
也不能据一个 split 推广到所有 uncertainty KD。runner 首次完成训练和 discovery 后曾因
收尾代码硬编码 arm 名称而在汇总阶段失败；修复 arm 映射和完整产物的 summary-only
路径后，已从现存产物成功审计并写出最终结果。报告和机器结果分别见
[`analysis/rejection_feature_kd_weighting_s2104_20261025.md`](analysis/rejection_feature_kd_weighting_s2104_20261025.md)
与 [`analysis/rejection_feature_kd_weighting_s2104.json`](analysis/rejection_feature_kd_weighting_s2104.json)。

**机制解释更正：** 后续核验 seed=2104 split-matched teacher 的 known-validation
uncertainty 输出发现，head uncertainty 对抽查样本全部精确饱和为 `1.0`；seed=2102/2104
训练日志中的 `exp(-u)` 权重标准差约为 `2e-8/4e-9`，即近似常数 `e^-1`，而非有意义的
样本级重加权。故前述 endpoint 数值仍是实际结果，但不能据此断言“uncertainty weighting
有害”；更准确的解释是该 teacher head 在此设定下退化，实验比较近似常数缩放的 feature-KD。
已停止用这两轮结果推断样本级 uncertainty weighting 的因果效果，并补做非退化 MC epistemic
权重对照。

### 2026-10-25：rejection-feature KD 的非退化 MC uncertainty weighting（seed=2105）

为修复上述归因缺口，在 fresh semantic-hard split seed=2105 固定 rejection-feature KD
系数 `0.1`，比较 uniform weighting 与 MC epistemic uncertainty weighting；两臂 main logits
KD 均固定为 standard，其他训练、teacher、student、mixed-pool nnPU、checkpoint 和 95%
known-validation coverage calibration 条件一致。MC uncertainty 由 teacher 的 stochastic
dropout passes 计算。runner 逐 epoch 检查权重标准差，确保不是退化常数；uncertainty 臂的
四个 epoch 标准差为 `0.01448, 0.01474, 0.01456, 0.01467`，feature-KD loss 和 rejection
梯度均非零。

MC 加权相对 uniform 的变化：AUROC `0.777539→0.779926`（`+0.002388`）、AUPR
`0.682091→0.684291`（`+0.002201`）、FPR95 改善 `0.15 pp`、OSCR `+0.000248`；但
fixed-coverage unknown rejection `29.75%→28.50%`（下降 `1.25 pp`），自动聚类 NMI/ARI
分别下降 `0.00214/0.00765`。因此未达到预注册的至少 `+2 pp` unknown rejection 联合门槛，
不晋升为有效方法，也不在 seed=2105 调 MC 次数或系数。该结论仅针对当前 MC-epistemic
rejection-feature weighting 变体；uniform feature KD 相对 no-KD 仍未由本实验回答。

详细报告与机器结果分别见
[`analysis/rejection_feature_kd_mc_epistemic_s2105_20261025.md`](analysis/rejection_feature_kd_mc_epistemic_s2105_20261025.md)
和 [`analysis/rejection_feature_kd_mc_epistemic_s2105.json`](analysis/rejection_feature_kd_mc_epistemic_s2105.json)。

### 2026-10-25：uniform rejection-feature KD 相对 no-KD 的归因复核（seed=2106）

seed=2105 的 uniform feature-KD vs MC uncertainty weighting 不能回答
feature-KD 本身相对 no-KD 是否有效，因此在新的 semantic-hard seed=2106 上补做
了单因素配对。control 关闭 `alpha_rejection_feat_kd`，treatment 固定为
`0.1` 且使用 uniform weighting；两臂共享同一个 split-matched teacher、student
配方、standard logits KD、四 epoch、mixed-pool nnPU、known-validation checkpoint
选择、feature-rejector 评分和 95% known-coverage 校准。没有使用 mixed-pool/test
真标签进行训练、选择或校准。

| 指标 | no feature KD | uniform feature KD | treatment - control |
|---|---:|---:|---:|
| AUROC | 0.797788 | 0.789474 | -0.008313 |
| AUPR | 0.697152 | 0.681160 | -0.015992 |
| FPR95 | 59.867% | 60.933% | +1.067 pp |
| OSCR | 0.573681 | 0.568502 | -0.005179 |
| known acceptance | 95.917% | 95.683% | -0.233 pp |
| calibrated unknown rejection | 22.200% | 21.925% | -0.275 pp |
| accepted-known accuracy | 68.341% | 68.333% | -0.008 pp |
| automatic K / NMI / ARI | 32 / 0.495570 / 0.163382 | 33 / 0.475731 / 0.141455 | +1 / -0.019838 / -0.021927 |

treatment 的 feature-KD loss 四个 epoch 为 `0.428973, 0.289000, 0.247891,
0.230172`，rejection feature-KD 梯度均非零；control 的该项全程为零，说明
机制真实生效。结果在排序、固定 coverage 拒识、OSCR、候选纯度和聚类质量上均未
改善，未通过预注册门槛。该 fresh split 回答了此前的归因缺口：uniform
rejection-feature KD 本身没有得到支持，因此停止该确切配方，不改默认配置，也不
继续扫描系数或 weighting。完整协议、运行时恢复说明和结果见
[`analysis/rejection_feature_kd_uniform_vs_none_protocol_s2106_20261025.md`](analysis/rejection_feature_kd_uniform_vs_none_protocol_s2106_20261025.md)
与
[`analysis/rejection_feature_kd_uniform_vs_none_s2106.json`](analysis/rejection_feature_kd_uniform_vs_none_s2106.json)。

### 2026-10-25：shared-backbone rejection training budget 对照（seed=2107）

在停止 rejection-feature KD 后，针对当前核心瓶颈“shared-backbone rejection
分支可能在四轮训练下尚未充分优化”做了新的单因素 fresh-split 实验。control
使用 4 个 student epoch，treatment 使用 8 个 epoch；两臂共享同一
split-matched teacher、shared-backbone independent rejection branch、训练目标、
mixed-pool nnPU、checkpoint 规则、feature-rejector 评分和 known-validation-only
95% coverage calibration。没有加入任何新的 uncertainty-KD、VOS、boundary、selector
或 fusion，mixed/test 真标签没有参与训练、选择或校准。

| 指标 | 4 epochs | 8 epochs | treatment - control |
|---|---:|---:|---:|
| AUROC | 0.782367 | 0.811315 | +0.028947 |
| AUPR | 0.677964 | 0.714516 | +0.036552 |
| FPR95 | 64.933% | 58.783% | -6.150 pp |
| OSCR | 0.570402 | 0.606348 | +0.035946 |
| known acceptance | 95.133% | 95.667% | +0.533 pp |
| calibrated unknown rejection | 23.500% | 25.600% | +2.100 pp |
| accepted-known accuracy | 69.516% | 71.446% | +1.930 pp |
| automatic K / NMI / ARI | 35 / 0.491531 / 0.153857 | 38 / 0.486975 / 0.140670 | +3 / -0.004556 / -0.013187 |
| candidate purity before purification | 76.299% | 79.751% | +3.452 pp |

seed=2107 的 8 epoch 相对 4 epoch 改善 AUROC `+0.028947`、AUPR `+0.036552`、
FPR95 `-6.150 pp`、OSCR `+0.035946`、calibrated unknown rejection `+2.100 pp`，
accepted-known accuracy `+1.930 pp`；但 NMI/ARI 略降。随后在 seed=2108 原样复核，
AUROC `+0.031401`、AUPR `+0.049057`、FPR95 `-3.283 pp`、OSCR `+0.048989`、
unknown rejection `+13.375 pp`、accepted-known accuracy `+4.163 pp`，候选纯度
`+2.415 pp`；但测试 known acceptance 下降 `1.783 pp`，NMI/ARI 分别下降
`0.035410/0.006973`。第三个 fresh split seed=2109 中，AUROC `+0.018197`、AUPR
`+0.023756`、FPR95 `-4.833 pp`、OSCR `+0.030156`、accepted-known accuracy
`+1.529 pp`，但 unknown rejection 下降 `1.175 pp`，NMI/ARI 分别下降
`0.006324/0.014407`。三 split 平均变化：AUROC `+0.02618`、AUPR `+0.03645`、
FPR95 `-4.756 pp`、OSCR `+0.03836`、unknown rejection `+4.767 pp`（仅 2/3
split 改善）、accepted-known accuracy `+2.540 pp`、NMI `-0.01543`、ARI
`-0.01152`。因此 8 epoch 稳定改善排序和已知类 utility，但 novel rejection 不稳定、
聚类下降；维持 opt-in 并停止继续扫预算，不修改默认。seed=2107 协议/结果见
[`analysis/rejection_epoch_budget_protocol_s2107_20261025.md`](analysis/rejection_epoch_budget_protocol_s2107_20261025.md)
和 [`analysis/rejection_epoch_budget_s2107.json`](analysis/rejection_epoch_budget_s2107.json)，
seed=2108 见 [`analysis/rejection_epoch_budget_protocol_s2108_20261025.md`](analysis/rejection_epoch_budget_protocol_s2108_20261025.md)
和 [`analysis/rejection_epoch_budget_s2108.json`](analysis/rejection_epoch_budget_s2108.json)。运行入口为
以及 seed=2109 的 [`analysis/rejection_epoch_budget_protocol_s2109_20261025.md`](analysis/rejection_epoch_budget_protocol_s2109_20261025.md)
和 [`analysis/rejection_epoch_budget_s2109.json`](analysis/rejection_epoch_budget_s2109.json)。运行入口为
[`scripts/run_rejection_epoch_budget_pair.py`](scripts/run_rejection_epoch_budget_pair.py)。

### 2026-10-25：拒识校准稳定性与聚类表征诊断（seeds=2107–2109）

对已有 4/8-epoch checkpoint 做 known-validation-only OOB/bootstrap 审计（每臂 1000 次），三 split 的
OOB known acceptance 均约 `94.7%–94.8%`，与目标 `95%` 接近；因此目前没有看到“校准样本有限导致阈值接受率明显不稳”的证据。
但这是已知类 validation 的有限样本稳定性检查，不估计测试集 coverage transfer、unknown rejection 或跨 split/domain shift。
seed=2108 的 8 epoch 阈值较 4 epoch 低约 `1.152` 分数单位，尽管 OOB acceptance 基本不变；这与其测试 known
acceptance 下降 `1.783 pp` 同时出现，但不能据此断言阈值平移导致覆盖迁移变化。完整机器审计见
[`analysis/rejection_epoch_calibration_oob_s2107.json`](analysis/rejection_epoch_calibration_oob_s2107.json)、
[`analysis/rejection_epoch_calibration_oob_s2108.json`](analysis/rejection_epoch_calibration_oob_s2108.json)、
[`analysis/rejection_epoch_calibration_oob_s2109.json`](analysis/rejection_epoch_calibration_oob_s2109.json)。

另对相同 frozen checkpoint 比较聚类输入 `projection_pca` 与 `feature_pca`，训练、评分器与阈值均不变；六组比较中
拒识/coverage 指标完全相同，NMI/ARI 均上升。8 epoch 三 split 的 NMI 增量为 `+0.07559/+0.04666/+0.08229`，
ARI 增量为 `+0.11160/+0.05122/+0.15338`，自动 K 分别从 `38→41、39→40、37→37`。但该诊断使用测试标签计算
事后聚类指标，只能视为探索性线索，不据此更改默认值或宣称新类发现方法已验证；已锁定 seed=2110 的独立复核，协议见
[`analysis/rejection_cluster_feature_replication_protocol_s2110_20261025.md`](analysis/rejection_cluster_feature_replication_protocol_s2110_20261025.md)，
运行入口见 [`scripts/run_rejection_cluster_feature_replication.py`](scripts/run_rejection_cluster_feature_replication.py)。

seed=2110 独立复核已完成：在同一个四 epoch checkpoint、同一个 feature-rejector 分数和 known-validation-only 95%
校准下，仅切换聚类输入。两臂 AUROC `0.789447`、AUPR `0.685280`、FPR95 `62.817%`、OSCR `0.569943`、
测试 known acceptance `95.617%`、固定阈值 unknown rejection `22.625%` 与 accepted-known accuracy `69.078%`
完全一致；真实 K=40，自动 K 从 `36` 变为 `34`，故 K 绝对误差从 4 增至 6。全体 novel 样本聚类 NMI/ARI 从 `0.456326/0.213457` 升至
`0.547689/0.319961`（`+0.091362/+0.106505`）；候选 novel 子集 NMI/ARI 从 `0.520367/0.214286`
升至 `0.603958/0.333923`，候选聚类 ACC 提升 `11.713 pp`。即 `feature_pca` 改善聚类但不改变拒识/已知类效用，
独立复核方向与探索性结果一致。因本次只有一个确认 split，且前述三个 split 已用于提出假设，仍不修改默认；需更多预注册
独立 split 才能判断稳定性。结果与边界说明见
[`analysis/rejection_cluster_feature_replication_s2110_20261025.md`](analysis/rejection_cluster_feature_replication_s2110_20261025.md)，
机器结果见 [`analysis/rejection_cluster_feature_replication_s2110.json`](analysis/rejection_cluster_feature_replication_s2110.json)。

第二个独立 split=2111 复核也已完成：`feature_pca` 相对 `projection_pca` 的全体 novel NMI/ARI 从
`0.429551/0.195642` 升至 `0.489437/0.261508`（`+0.059886/+0.065867`）；候选 novel NMI/ARI
提升 `+0.093887/+0.130051`，候选聚类 ACC 提升 `11.216 pp`；真实 K=40，自动 K 从 31 变为 30，K 绝对误差从 9 增至 10。AUROC `0.801594`、
AUPR `0.700395`、FPR95 `59.517%`、OSCR `0.583340`、测试 known acceptance `95.467%`、unknown rejection
`23.850%`、accepted-known accuracy `70.059%` 均逐项完全一致。2110/2111 两个独立复核的全体 novel 平均 NMI/ARI
增量为 `+0.07562/+0.08619`，候选 novel 平均增量为 `+0.08874/+0.12484`。因此该变化稳定作用于聚类阶段，未改善
拒识，且自动 K 误差在两 split 都略有增加，体现簇一致性与类别数估计间的权衡。因此不能据此声称完整新类发现算法整体改善；默认仍保持不变。详见
[`analysis/rejection_cluster_feature_replication_s2111_20261025.md`](analysis/rejection_cluster_feature_replication_s2111_20261025.md)、
[`analysis/rejection_cluster_feature_replication_protocol_s2111_20261025.md`](analysis/rejection_cluster_feature_replication_protocol_s2111_20261025.md)
和 [`analysis/rejection_cluster_feature_replication_s2111.json`](analysis/rejection_cluster_feature_replication_s2111.json)。

### 2026-10-25：feature_pca 上四种既有无标签 Auto-K 准则对照（seed=2112）

针对新类聚类一致性提高、但自动 K 低估的问题，在新 semantic-hard split=2112 上固定同一模型、`feature_pca`、拒识分数、候选池、KMeans 和 known-validation-only 95% 校准，只比较既有的 silhouette、composite、stability、diagonal-GMM BIC 四种 K 准则。候选池 1,362 个样本，事后 purity 为 78.49%（1,069 个真实 novel）；这些真值仅用于最终报告。测试/混合池标签没有进入训练、checkpoint 选择、校准或 K/准则选择。

| K 准则 | Auto K（真实 K=40） | K 绝对误差 | unknown-only NMI / ARI / ACC |
|---|---:|---:|---:|
| silhouette | 26 | 14 | 0.589488 / 0.354387 / 45.837% |
| composite | 20 | 20 | 0.569246 / 0.321009 / 44.153% |
| stability | 20 | 20 | 0.569246 / 0.321009 / 44.153% |
| diagonal-GMM BIC | 20 | 20 | 0.569246 / 0.321009 / 44.153% |

Silhouette 在这四者中聚类指标最好，但仍低估 14 类；其余三种均选 K=20，低估 20 类。四臂拒识和已知类效用严格相同：AUROC `0.807539`、AUPR `0.709452`、FPR95 `57.983%`、OSCR `0.605835`、测试 known acceptance `95.117%`、unknown rejection `26.725%`、accepted-known accuracy `71.964%`。本实验没有找到解决 K 估计的有效准则，因此不改默认，也不依据本 split 测试指标继续调参。结论是 feature_pca 对簇一致性有帮助，但不能单独修复自动类别数估计；下一步应提出新的、预注册且跨 split 检验的无标签类别粒度信号。详细结果见 [`analysis/auto_k_selector_s2112_20261025.md`](analysis/auto_k_selector_s2112_20261025.md)、机器结果见 [`analysis/auto_k_selector_s2112.json`](analysis/auto_k_selector_s2112.json)，runner 为 [`scripts/run_auto_k_selector_sweep.py`](scripts/run_auto_k_selector_sweep.py)。

### 2026-10-25：feature_pca 下 4-vs-8 epoch 独立交互复核（seed=2113）

旧 seed=2107–2109 的测试集事后诊断提示 `feature_pca` 下 8 epoch 可能同时降低 K 误差，因此在新 seed=2113 锁定同一 teacher/student recipe、feature-rejector、`feature_pca`、silhouette Auto-K 和 known-validation-only 95% 校准，只比较 4 与 8 个 student epoch。配置审计确认除 epoch/checkpoint 路径元数据外无其他变化；test/mixed 标签未用于训练、checkpoint 选择或校准。

| 指标 | 4 epoch | 8 epoch | 变化 |
|---|---:|---:|---:|
| AUROC / AUPR | 0.799805 / 0.700038 | 0.825805 / 0.731109 | +0.026000 / +0.031071 |
| FPR95 / OSCR | 59.000% / 0.589808 | 54.933% / 0.625881 | -4.067 pp / +0.036073 |
| known acceptance / unknown rejection | 95.367% / 24.825% | 94.200% / 32.375% | -1.167 pp / +7.550 pp |
| accepted-known accuracy | 70.814% | 73.496% | +2.682 pp |
| Auto-K / 绝对 K 误差（真 K=40） | 35 / 5 | 37 / 3 | 误差 -2 |
| unknown-only NMI / ARI / ACC | 0.566624 / 0.301486 / 45.720% | 0.530119 / 0.257946 / 40.154% | -0.036504 / -0.043541 / -5.566 pp |

8 epoch 提升拒识、排序、known utility 和 K 估计，但 unknown-only NMI/ARI 同时下降，known acceptance 下降 1.167 pp，因此未通过预注册联合门槛，不晋升为整体有效方法，也不在该 split 上继续调参或改默认。结论是训练预算改善了拒识和 K 估计，却牺牲簇一致性；需要未来跨 split 研究多目标权衡。详细报告、协议和机器结果见 [`analysis/rejection_epoch_feature_pca_replication_s2113_20261025.md`](analysis/rejection_epoch_feature_pca_replication_s2113_20261025.md)、[`analysis/rejection_epoch_feature_pca_replication_protocol_s2113_20261025.md`](analysis/rejection_epoch_feature_pca_replication_protocol_s2113_20261025.md)、[`analysis/rejection_epoch_feature_pca_s2113_v2.json`](analysis/rejection_epoch_feature_pca_s2113_v2.json)。

把旧的 exploratory seeds=2107–2109 与 seed=2113 独立复核作描述性汇总：AUROC 四 split 全提升，平均 `+0.02614`；unknown rejection 三 split 提升、平均 `+5.463 pp`；Auto-K 绝对误差四 split 全下降、平均减少 `6.25` 类。但 unknown-only NMI/ARI 只有 1/4 split 同时改善，平均分别下降 `0.01796/0.03167`；known acceptance 两 split 下降。前三个 split 曾用于提出假设，不能作为确认性重复，因此当前证据说明 8 epoch 是稳定的排序/K 估计与簇一致性之间的权衡，不是整体新类发现提升；维持四 epoch 默认。逐 split 数据和证据等级见 [`analysis/rejection_epoch_feature_pca_four_split_summary_20261025.md`](analysis/rejection_epoch_feature_pca_four_split_summary_20261025.md)。
### 2026-10-26：外部 CIFAR-10 Outlier Exposure 对 semantic-hard rejection 的配对复核（seed=2120）

本实验只改变 rejection 分支的 `alpha_outlier_rejection_uniform`：control 使用 CIFAR-10 feature-margin exposure（权重 `0.05`），treatment 在此基础上增加 uniform-logit OE（权重 `0.05`）。两臂共享 fresh semantic-hard 60/40 split、teacher、shared-backbone independent rejection encoder、standard logits KD、mixed-pool NNPU、known-validation-only checkpoint 和 95% known-coverage calibration；test/mixed 标签未用于训练、checkpoint、校准或方法选择。treatment 的 uniform 项四个 epoch 均真实非零（`5.494114/5.494877/5.420017/5.350533`），control 全程为 `0`。

| 指标 | margin-only | margin+uniform | 变化 |
|---|---:|---:|---:|
| AUROC / AUPR | 0.812349 / 0.718763 | 0.816958 / 0.720796 | +0.004608 / +0.002033 |
| FPR95 / OSCR | 57.183% / 0.605984 | 57.233% / 0.609894 | +0.050 pp / +0.003910 |
| known acceptance / unknown rejection | 93.383% / 33.825% | 94.050% / 32.350% | +0.667 pp / **-1.475 pp** |
| accepted-known accuracy | 72.461% | 72.461% | +0.0003 pp |
| candidate purity / count | 77.314% / 1,750 | 78.377% / 1,651 | +1.063 pp / -99 |
| Auto-K（真 K=40） | 37（误差 3） | 35（误差 5） | 误差 +2 |
| all-unknown NMI / ARI | 0.451151 / 0.211137 | 0.441755 / 0.209432 | -0.009396 / -0.001705 |

uniform-logit OE 小幅改善排序指标和 candidate purity，但固定 known coverage 下 unknown rejection 下降 `1.475 pp`，且 Auto-K 与部分聚类指标变差，未通过预注册联合门槛。因此不修改默认配置，不继续扫描该权重；该方向保留为正式负结果。详细结果、完整分数重叠指标、标签隔离审计和可复现路径见 [`analysis/rejection_oe_semantic_hard_s2120_20261026.md`](analysis/rejection_oe_semantic_hard_s2120_20261026.md)、[`analysis/rejection_oe_semantic_hard_s2120.json`](analysis/rejection_oe_semantic_hard_s2120.json) 和 [`scripts/run_rejection_oe_semantic_hard_pair.py`](scripts/run_rejection_oe_semantic_hard_pair.py)。
### 2026-10-26：无标签候选池净化审计（seed=2120）

在冻结的 `margin+uniform` treatment checkpoint 上，固定 validation-calibrated `feature_rejector_uncertainty_fusion`、`feature_pca`、silhouette Auto-K 和 known-validation-only 95% coverage，仅改变聚类前的候选池净化排序。`keep_ratio=0.8` 在读取最终测试标签前固定，与 mixed pool 的名义 known prior `0.2` 对应；测试/mixed 标签只用于事后统计。

不净化时候选池为 `1904` 个样本，纯度 `79.149%`，unknown-only NMI/ARI `0.567769/0.358902`，Auto-K 为 `28`（误差 `12`）。`open_score` 将纯度提高到 `81.824%`、NMI/ARI 提高到 `0.598782/0.388847`、K 误差降到 `10`；`head_uncertainty` 的聚类质量最好，纯度 `81.102%`、NMI/ARI `0.605796/0.391267`、K 误差 `8`。但候选 unknown recall 同时由 `100%` 降至 `82.017%`，说明这是纯度与覆盖率的权衡，不是无条件改进。`entropy` 虽将 K 误差降到 `4`，却使 NMI/ARI 降至 `0.535864/0.276035`，再次说明不能只用 Auto-K 选择方法。所有条件 AUROC `0.828792`、unknown rejection `37.675%` 完全不变，因为净化只作用于聚类。

本轮仅形成筛选证据，不修改默认配置。下一步在新 semantic-hard split 上预先固定 `head_uncertainty + keep_ratio=0.8` 进行独立复核；若跨 split 同时改善候选覆盖、聚类质量和 K 估计，才考虑将其保留为显式 opt-in。详细报告见 [`analysis/rejection_oe_candidate_purification_s2120_20261026.md`](analysis/rejection_oe_candidate_purification_s2120_20261026.md)，机器结果见 [`analysis/rejection_oe_candidate_purification_s2120.json`](analysis/rejection_oe_candidate_purification_s2120.json)，运行脚本见 [`scripts/run_rejection_oe_candidate_purification_audit.py`](scripts/run_rejection_oe_candidate_purification_audit.py)。

在独立冻结的 seed=2118 fusion checkpoint 上复核同一固定规则：候选纯度由 `81.833%` 提高到 `83.964%`（`+2.131 pp`），unknown-only NMI/ARI 由 `0.623799/0.387602` 提高到 `0.657396/0.439983`，Auto-K 误差由 `16` 降到 `14`；但候选 unknown recall 由 `100%` 降到 `82.084%`。AUROC、unknown rejection 和 known acceptance 完全不变。两个 split 的共同结果支持它作为聚类阶段的显式 opt-in 候选，但不支持修改默认，也不能宣称端到端新类发现已解决。复核详情见 [`analysis/rejection_candidate_purification_fresh_s2118_20261026.md`](analysis/rejection_candidate_purification_fresh_s2118_20261026.md)，机器结果见 [`analysis/rejection_candidate_purification_fresh_s2118.json`](analysis/rejection_candidate_purification_fresh_s2118.json)，脚本见 [`scripts/run_rejection_candidate_purification_fresh_s2118.py`](scripts/run_rejection_candidate_purification_fresh_s2118.py)。

在第三个独立 split=2117 的主线 `feature_rejector` 上，硬净化将候选纯度由 `73.551%` 提高到 `76.576%`，unknown-only NMI/ARI 由 `0.558055/0.335227` 提高到 `0.567255/0.340327`，但 unknown recall 由 `100%` 降至 `83.318%`，Auto-K 误差由 `7` 变为 `8`。随后尝试保留全部候选、仅使用 `0.25 + 0.75 × uncertainty-head rank` 的软 KMeans 权重；recall 保持 `100%`，但 ARI 下降到 `0.308530`、unknown-only ACC 下降到 `43.095%`。因此软加权当前实现记录为无效负结果，不继续扫描权重函数；硬净化仍只作为显式 opt-in，不修改默认。详见 [`analysis/rejection_candidate_purification_fresh_s2117_20261026.md`](analysis/rejection_candidate_purification_fresh_s2117_20261026.md)、[`analysis/rejection_candidate_purification_fresh_s2117.json`](analysis/rejection_candidate_purification_fresh_s2117.json) 和 [`scripts/run_rejection_candidate_purification_fresh_s2117.py`](scripts/run_rejection_candidate_purification_fresh_s2117.py)。

### 2026-10-26：修正版 classwise 候选池净化跨 split 复核（2117/2118/2120）

对 `head_uncertainty_classwise` 进行了实现更正：旧版错误地在整个 evaluation pool 内计算类内 rank，修正版只在拒识候选池内部、按预测 known 类计算 rank。三组实验均使用冻结模型、相同的 known-validation-only 校准和预先固定的 `keep_ratio=0.8`；测试/mixed 标签只用于最终统计。

修正版相对 `none` 的 unknown-only NMI/ARI 分别为：2117 `0.558055/0.335227 → 0.580094/0.351256`，2118 `0.623799/0.387602 → 0.652719/0.422315`，2120 `0.567769/0.358902 → 0.598996/0.403132`。但 unknown recall 分别从 `100%` 降至 `83.318%`、`82.278%`、`81.486%`。与全局 `head_uncertainty` 相比，2117 改善、2118 的 NMI/ARI 下降、2120 的 NMI 下降而 ARI 上升，说明 classwise 规则存在 split-dependent 波动。

该步骤不改变 AUROC、known acceptance 或 unknown rejection，只改变聚类输入，因而不能宣称端到端拒识性能得到改善。结论是：修正版 classwise 仅保留为显式 opt-in 消融，不修改默认配置，也不继续根据测试标签扫描保留比例或权重。完整汇总见 [`analysis/rejection_candidate_purification_classwise_2117_2118_2120_20261026.md`](analysis/rejection_candidate_purification_classwise_2117_2118_2120_20261026.md)，机器结果见三个对应 JSON 文件。

### 2026-10-26：检测分数与聚类候选池解耦审计（seed=2120）

针对 uncertainty fusion 改善拒识排序但使 Auto-K 明显低估的问题，新增了显式关闭的 `cluster_candidate_mode=feature_rejector_rank`。该模式保持 fusion 阈值产生的候选数量不变，仅用 raw feature-rejector 分数对整个无标签 evaluation pool 重新排序；训练、拒识分数、阈值、`feature_pca` 和 silhouette Auto-K 均不变。

结果显示 detector 模式与解耦模式的 AUROC、known acceptance、unknown rejection 和候选 recall 完全一致，但候选纯度由 `79.149%` 降至 `76.891%`，unknown-only NMI/ARI 由 `0.567769/0.358902` 降至 `0.558123/0.344103`，ACC 由 `48.374%` 降至 `44.945%`。Auto-K 误差虽由 `12` 降至 `10`，但仍低估 10 类，且聚类质量整体退化。因此该后处理解耦机制记录为负结果，默认仍为 `cluster_candidate_mode=detector`，不继续扫描候选排序方式。完整报告见 [`analysis/rejection_cluster_candidate_decoupling_s2120_20261026.md`](analysis/rejection_cluster_candidate_decoupling_s2120_20261026.md)。

### 2026-10-26：后期 rejection-known CE 衰减的完整指标复现（semantic-hard seed=2121）

在新的 semantic-hard 60/40 split 上完成了 static control 与 late-decay treatment 的严格配对。两臂共享 split-matched teacher、4 epoch student 预算、shared-backbone independent rejection encoder、standard logits KD、mixed-pool `nu_corrected` NNPU、`feature_rejector`、`feature_pca`、Auto-K 和 known-validation-only 95% coverage calibration；唯一算法因素是 rejection-known CE schedule。control 全程系数为 `1.0`，treatment 在前两轮为 `1.0`，第 3/4 轮线性降至 `0.625/0.25`。审计显示 treatment 第 4 轮 rejection-CE 梯度为 `2.873`，control 为 `12.848`，说明该机制真实参与训练。

| 指标 | static control | late decay | treatment-control |
|---|---:|---:|---:|
| AUROC / AUPR | 0.79520 / 0.69149 | 0.81439 / 0.71853 | +0.01919 / +0.02704 |
| FPR95 / OSCR | 59.933% / 0.58707 | 56.733% / 0.59875 | −3.200 pp / +0.01169 |
| known acceptance / unknown rejection | 95.167% / 24.750% | 95.067% / 28.750% | −0.100 pp / **+4.000 pp** |
| accepted-known accuracy | 70.806% | 70.775% | −0.031 pp |
| candidate purity / count | 77.344% / 1,280 | 79.530% / 1,446 | +2.186 pp / +166 |
| unknown-only NMI / ARI | 0.59796 / 0.35123 | 0.60921 / 0.37383 | +0.01125 / +0.02260 |
| Auto-K / K absolute error（true K=40） | 24 / 16 | 32 / 8 | error −8 |

本 split 中该策略同时改善排序、固定覆盖率拒识、分数 KS、候选纯度、unknown-only 聚类和 K 误差，而已知类效用变化很小；但 candidate oracle NMI 略降，且此前 2054–2057 四 split 汇总显示 accepted-known accuracy 平均变化为 `−0.30 pp`，因此尚不足以修改默认配置或声称已经解决 semantic-near overlap。late decay 保留为有依据的 opt-in 候选，默认仍使用 static rejection CE；后续若继续验证，必须在预先固定的新 split 上复核联合指标，不在当前测试结果上扫描 schedule。

完整报告见 [`analysis/rejection_ce_decay_full_s2121_20261026.md`](analysis/rejection_ce_decay_full_s2121_20261026.md)，机器结果见 [`analysis/rejection_ce_decay_full_s2121.json`](analysis/rejection_ce_decay_full_s2121.json)，可复现实验脚本见 [`scripts/run_rejection_ce_decay_full_pair_s2121.py`](scripts/run_rejection_ce_decay_full_pair_s2121.py)。

### 2026-11-10：不确定性加权拒识特征蒸馏成对实验（semantic-hard seed=2126）

本轮只比较 `alpha_rejection_feat_kd=0` 与 `0.1`。treatment 使用冻结教师的 `mc_epistemic` 不确定性对拒识特征蒸馏加权；两臂共享 CIFAR-100 semantic-hard 60/40 划分、ResNet-34 教师、ResNet-18 学生、标准 logits 蒸馏、学生主干初始化的独立拒识编码器、mixed-pool nnPU、已知验证集 95% 覆盖率校准以及 PCA+KMeans 发现流程。未知标签没有参与训练、checkpoint 选择、阈值校准或方法选择，仅用于最终指标和事后分析。

机制审计确认 treatment 的拒识特征蒸馏损失四轮为 `0.442063/0.288909/0.249534/0.229480`，损失和梯度均非零；control 的该项损失为 0，因此机制真实参与优化。原始对照结果如下：

| 指标 | control | uncertainty-weighted feature KD | 变化 |
|---|---:|---:|---:|
| AUROC / AUPR | 0.794342 / 0.688864 | 0.793063 / 0.677991 | -0.001279 / -0.010873 |
| FPR95 / OSCR | 58.867% / 0.580734 | 58.017% / 0.578250 | -0.850 pp / -0.002484 |
| 已知接受率 / 未知拒识率 | 94.050% / 26.900% | 94.483% / 25.225% | +0.433 pp / **-1.675 pp** |
| 已知类全体准确率 / 接受样本已知准确率 | 68.333% / 70.264% | 68.183% / 69.748% | -0.150 pp / -0.516 pp |
| 候选池数量 / 纯度 | 1433 / 75.087% | 1340 / 75.299% | -93 / +0.211 pp |
| Auto-K（真实 K=40）/ K 绝对误差 | 38 / 2 | 36 / 4 | 误差 +2 |
| 聚类 ACC / NMI / ARI | 27.983% / 0.511963 / 0.187991 | 28.731% / 0.511450 / 0.178326 | +0.748 pp / -0.000512 / -0.009666 |

FPR95、候选池纯度和聚类 ACC 有局部改善，但 AUROC、AUPR、OSCR、未知类别拒识率、已知类准确率、聚类 NMI/ARI 和自动 K 误差没有形成一致改善。尤其未知类别拒识率从 `26.900%` 降至 `25.225%`，下降 `1.675` 个百分点，未达到预设的至少 `+2 pp` 门槛。因此本轮不通过联合标准，记录为“机制真实生效，但整体无效且存在局部权衡”，不修改默认配置，也不把局部指标改善表述为完整新类发现已经解决。

该结果与 seed=2102、2104、2105、2106 的拒识特征蒸馏实验一致：此前分别出现 AUROC 改善但未知拒识下降、不确定性加权整体恶化、MC 不确定性加权仅有小幅排序变化但未知拒识下降 `1.25 pp`，以及均匀特征蒸馏相较无特征蒸馏 AUROC 下降 `0.008313`、未知拒识下降 `0.275 pp`。当前证据不支持继续在本轮划分上调蒸馏系数或不确定性权重；后续应在新的预注册划分上分析固定工作点拒识与候选聚类之间的权衡。

详细报告见 [`analysis/rejection_feature_kd_presence_s2126_20261110.md`](analysis/rejection_feature_kd_presence_s2126_20261110.md)，机器结果见 [`analysis/rejection_feature_kd_presence_s2126.json`](analysis/rejection_feature_kd_presence_s2126.json)，可复现实验脚本见 [`scripts/run_rejection_feature_kd_pair.py`](scripts/run_rejection_feature_kd_pair.py)。

### 2026-11-11：拒识特征双视图一致性 pilot（semantic-hard seed=2125）

针对候选边界样本增强视图下拒识状态翻转率较高的问题，完成了 `alpha_discovery_rejection_consistency=0` 与 `0.5` 的成对对照。treatment 中一致性损失非零并进入总损失，说明机制真实生效；但 AUROC 由 `0.8257` 降至 `0.8168`，未知类别拒识率由 `36.28%` 降至 `34.75%`，FPR95 由 `0.5717` 升至 `0.5980`。候选池纯度仅由 `81.47%` 升至 `81.57%`，unknown-only NMI 由 `0.5572` 升至 `0.5714`，但 ARI 由 `0.3189` 降至 `0.3023`；自动聚类数由 `35` 变为 `41`，真实类别数为 `40`。因此本轮判定为“机制生效但整体无效”，不修改默认配置，也不继续扫描该损失权重。旧结果未包含专门的一致性梯度范数字段，不能据此声称完成了该项梯度审计。

详细报告见 [`analysis/rejection_view_consistency_pilot_s2125.md`](analysis/rejection_view_consistency_pilot_s2125.md)，机器结果见 [`analysis/rejection_view_consistency_pilot_s2125.json`](analysis/rejection_view_consistency_pilot_s2125.json)，可复现实验脚本见 [`scripts/run_rejection_view_consistency_pilot.py`](scripts/run_rejection_view_consistency_pilot.py)。

### 2026-11-14：六组拒识机制审计字段修正与全量验证（非训练实验）

本轮没有重新训练模型、重新选择 checkpoint、扫描阈值或生成新的类别划分。工作目标是复核上一轮六组冻结 paired runs 的后验机制报告，修正候选池字段的含义，避免把候选池纯度、未知类别拒识率和候选类别集中度混为同一个指标。

审计报告现在分别记录：候选池纯度（候选样本中真实未知样本的比例）、候选池中预测类别前十类的样本占比，以及未知类别覆盖率。六组结果中，uncertainty-band 相对 baseline 的 AUROC 平均变化为 `+0.009030`，未知类别拒识率平均变化为 `+1.3083` 个百分点，候选池纯度和聚类 ACC 也呈平均上升；但聚类 NMI、ARI 只有 `4/6` 个划分同向，未知类别覆盖率六组均已为 `100%`，候选类别集中度变化方向不稳定。因此，本轮没有形成新的训练方法或默认配置调整依据。

同时修正了 [`scripts/audit_cross_split_rejection_mechanisms.py`](scripts/audit_cross_split_rejection_mechanisms.py) 中 `candidate_purity_delta` 的计算和运行级表头，并重新生成 [`analysis/cross_split_rejection_mechanisms_20261114.json`](analysis/cross_split_rejection_mechanisms_20261114.json) 与 [`analysis/cross_split_rejection_mechanisms_20261114.md`](analysis/cross_split_rejection_mechanisms_20261114.md)。JSON 已检查无 `NaN` 或无穷值，六组纯度变化均与原始候选池计数重新计算结果一致；`python -m py_compile scripts/audit_cross_split_rejection_mechanisms.py` 通过。

最后运行完整测试集 `python -m pytest -q`，结果为 `346 passed, 1 warning`。本轮属于报告与代码审计，不产生新的算法效果结论；已有实验结果、模型参数和默认配置均未改变。基于当前证据，不继续扫描阈值、融合权重或测试集类别加权；后续若提出新训练机制，仍需先完成已知训练/验证数据上的信号、标签隔离、对照因素和梯度路径检查。

### 2026-11-14：uncertainty-band 六组候选池后验归因审计（不启动新实验）

本轮研究问题是：uncertainty-band 增加候选样本后，候选增量是否稳定地改善了原本覆盖不足的未知类别，还是只改变了候选池的类别组成。该问题需要先进行后验归因，避免在没有明确机制和验证集规则的情况下继续扫描阈值、融合权重或类别加权。

分析使用六组已经冻结的 paired runs（split=2121、2122、2123、2124、2125、2127）的类别组成数据 [`analysis/candidate_pool_class_composition_6split.json`](analysis/candidate_pool_class_composition_6split.json)，由 [`scripts/audit_candidate_pool_posthoc.py`](scripts/audit_candidate_pool_posthoc.py) 生成。未知类别标签只用于两组实验完成后的描述性统计，不参与训练、checkpoint 选择、阈值校准、候选规则选择或方法选择。

主要数据变化如下：uncertainty-band 相对对照平均使约 23.2 个类别的候选数增加、约 13.0 个类别的候选数减少；新增候选中，基线候选数排名前十的类别平均占 36.4%，但六组 split 的变化范围较大。类别覆盖变化与基线覆盖的相关性在不同 split 间方向不一致，候选池 top-10 集中度与纯度的关系也只有六个配对点，不能据此认定存在稳定的类别均衡改善。

与此前直接比较整体拒识指标的分析相比，本轮进一步检查了候选增量发生在哪些类别，结果没有形成新的有效方法，也没有理由修改默认配置。当前结论是：uncertainty-band 会改变候选池组成，但尚不能证明它稳定提升低覆盖类别；继续扫描阈值、融合权重或测试集类别加权缺乏依据。

后续只有在能够预先定义、且完全基于已知验证集的候选覆盖控制规则时，才考虑开展单因素实验。实验前需审计代码、配置与 checkpoint 匹配关系、标签隔离、唯一输出目录和 smoke test；若无法提出这样的验证集规则，则停止在该方向继续实验，仅保留本轮分析记录。

详细分析见 [`analysis/candidate_pool_posthoc_attribution_6split.md`](analysis/candidate_pool_posthoc_attribution_6split.md)，机器可读结果见 [`analysis/candidate_pool_posthoc_attribution_6split.json`](analysis/candidate_pool_posthoc_attribution_6split.json)。

### 2026-11-14：当前代码与测试验证（不启动实验）

本轮没有提出新的算法假设，也没有启动训练、拒识或聚类实验。原因是前一轮已经完成了数据协议、标签隔离、阈值来源和配置路径审计；在没有新机制的情况下继续训练只会重复已有工作。因此先验证当前工作区是否具备继续研究的运行条件。

执行了 `python -m compileall -q train.py novel_discovery scripts tests`，训练入口、核心模块、审计脚本和测试文件均通过 Python 语法编译。随后执行完整测试集 `python -m pytest -q`，结果为 `346 passed, 1 warning`，没有测试失败。唯一警告来自测试代码将带梯度张量直接转换为标量，不影响本轮测试通过，也没有触发训练逻辑。

本轮没有生成新的 AUROC、AUPR、未知拒识率、候选池纯度或聚类指标，因而不形成新的算法效果结论；已有模型结果和默认配置均未改变。下一步只有在提出能够直接改善候选边界表征、且可由已知训练/验证数据定义的单因素机制后，才进入配置审计、smoke test 和正式实验流程。

### 2026-11-14：结构表征替代实验审计（s2128/s2129；负结果）

本轮研究问题是：将候选样本用于聚类的输入表征从学生分类特征改为结构表征，是否能够缓解语义相近未知类别与已知类别之间的表征重叠，并改善新类别聚类。该假设只作用于发现阶段的聚类输入，因此先冻结上游训练和拒识流程，再比较两种表征；没有继续扫描结构损失权重、聚类维度或候选阈值，避免把同一方向的负结果扩展成重复搜索。

实验审计确认，两组对照只改变聚类输入：control 使用学生分类特征经过 PCA 得到的 `feature_pca`，treatment 使用结构表征经过 PCA 得到的 `structure_pca`。两臂共享同一类别划分、教师模型、学生模型、拒识器、拒识分数、已知验证集阈值、候选池和聚类评价流程；训练阶段、模型选择、阈值校准和方法选择均未使用测试标签。上游指标和候选池完全一致，说明本轮观察到的差异来自聚类输入表征，而不是拒识器或候选池变化。

#### s2128：自动选择聚类数

| 指标 | `feature_pca` | `structure_pca` | treatment-control |
|---|---:|---:|---:|
| AUROC | 0.790912 | 0.790912 | 0.000000 |
| 未知类别拒识率 | 27.150% | 27.150% | 0.000 pp |
| 候选池纯度 | 76.157% | 76.157% | 0.000 pp |
| 聚类 ACC | 45.12% | 34.99% | -10.13 pp |
| 聚类 NMI | 0.5776 | 0.5152 | -0.0624 |
| 聚类 ARI | 0.3245 | 0.2122 | -0.1123 |
| 自动选择 K | 32 | 36 | +4 |

#### s2129：自动选择聚类数

| 指标 | `feature_pca` | `structure_pca` | treatment-control |
|---|---:|---:|---:|
| AUROC | 0.807775 | 0.807775 | 0.000000 |
| 未知类别拒识率 | 27.325% | 27.325% | 0.000 pp |
| 候选池纯度 | 80.015% | 80.015% | 0.000 pp |
| 聚类 ACC | 53.89% | 34.03% | -19.86 pp |
| 聚类 NMI | 0.6316 | 0.5179 | -0.1137 |
| 聚类 ARI | 0.4265 | 0.2343 | -0.1922 |
| 自动选择 K | 34 | 31 | -3 |

两个独立类别划分中，`structure_pca` 都没有改变 AUROC、未知类别拒识率或候选池纯度，但聚类 ACC、NMI 和 ARI 均低于 `feature_pca`。s2128 中 ACC/NMI/ARI 分别下降 `10.13` 个百分点、`0.0624` 和 `0.1123`；s2129 中分别下降 `19.86` 个百分点、`0.1137` 和 `0.1922`。自动 K 的变化方向也不一致，因此不能把聚类数变化解释为唯一原因。

#### s2128：固定真实类别数的诊断

为排除自动选择 K 造成的干扰，在同一 s2128 候选池上将两臂的聚类数都固定为真实未知类别数 `K=40`。`feature_pca` 的 ACC/NMI/ARI 为 `43.65%/0.5855/0.3090`，`structure_pca` 为 `34.35%/0.5145/0.2060`；treatment 相对 control 分别下降 `9.30` 个百分点、`0.0710` 和 `0.1030`。固定 K 后优劣关系仍然不变，说明负结果不能归因于 silhouette 自动选 K。

综合判断：结构表征机制可以参与训练和后续聚类计算，但在两个独立划分以及固定 K 诊断中都没有改善聚类，且没有改善上游未知检测或候选池质量。本方向判定为“机制可运行但当前无效”，不修改默认配置，继续使用学生分类特征进行 PCA 和 KMeans；不再围绕同一结构表征方案重复扫描权重、K 值或其他后处理参数。机器结果见 [`analysis/structure_representation_pilot_s2128.json`](analysis/structure_representation_pilot_s2128.json)、[`analysis/structure_representation_pilot_s2129.json`](analysis/structure_representation_pilot_s2129.json) 和 [`analysis/structure_representation_fixed_k_oracle40_s2128.json`](analysis/structure_representation_fixed_k_oracle40_s2128.json)，固定 K 的运行说明见 [`analysis/structure_representation_fixed_k_s2128_status.md`](analysis/structure_representation_fixed_k_s2128_status.md)。

### 2026-11-14：教师—学生已知验证集特征几何诊断（s2128/s2129；描述性结果）

为判断学生分类主干与教师表征之间的差异是否提供了新的算法假设，本轮仅在 CIFAR-100 已知类别验证样本上比较两者的分类特征几何。由于教师校准比例为 0.25、学生为 0，验证数据严格取教师用于模型选择的子集，并剔除教师校准留出部分；两模型使用相同图像和顺序。未读取未知测试集、开放验证集或 discovery pool，未使用未知标签，也没有训练模型、选择阈值或检查测试指标。

| 类别划分 | 样本数 | 成对余弦距离 Spearman 相关 | 线性 CKA | kNN 邻居重合率 k=5 / 10 / 20 |
|---|---:|---:|---:|---:|
| s2128 | 2,275 | 0.6422 | 0.7641 | 27.60% / 35.75% / 43.88% |
| s2129 | 2,276 | 0.6425 | 0.7379 | 23.82% / 30.65% / 37.76% |

两组结果显示，教师与学生特征保留了一定的全局几何一致性（Spearman 约 0.642、CKA 约 0.738–0.764），但局部近邻一致性较低（k=5 重合约 23.82%–27.60%）。这说明仅用全局相关性不能代表局部邻域被充分迁移，因而“在分类主干特征上直接传递教师样本间关系”可以作为待检验假设；但本诊断本身是已知验证集上的描述统计，不证明关系蒸馏能改善拒识或聚类。

代码审计发现，当前 `alpha_feat_kd` 对齐的是 128 维投影特征，损失为逐样本余弦特征蒸馏；常用训练配方还可能同时启用投影特征监督对比损失。新增关系目标若直接叠加而不隔离已有特征 KD，会造成损失重复与归因混淆。后续若实现，应把“逐样本投影特征 KD”替换为“分类主干批内成对距离关系 KD”，其余分类损失、数据、训练轮数、模型选择和下游拒识流程保持一致，并先做梯度/数值单测与小规模运行检查；只有在损失确实进入优化且对照条件严格匹配时，才进入配对完整实验。该方向的文献依据为 Park 等人的 Relational Knowledge Distillation（CVPR 2019，https://openaccess.thecvf.com/content_CVPR_2019/html/Park_Relational_Knowledge_Distillation_CVPR_2019_paper.html）。

本轮没有产生新的 AUROC、未知类别拒识率、候选池或聚类结果，因此不对任务性能作提升判断，也不修改默认训练配置。原始结果保存在 [`analysis/teacher_student_known_val_geometry_20261114.json`](analysis/teacher_student_known_val_geometry_20261114.json)，诊断脚本为 [`scripts/diagnose_teacher_student_geometry.py`](scripts/diagnose_teacher_student_geometry.py)。

### 2026-11-14：mixed-pool PU 先验标签隔离复核

复核训练入口时发现，历史参数 `--discovery-uncertainty-known-prior auto` 会调用 discovery pool 的逐样本 known/unknown 标记计算先验，再用于 nnPU 训练目标。虽然该流程没有读取最终测试集标签，但它使用了混合训练池的身份标签，因此不符合本项目“未知身份标记不参与训练目标”的严格隔离协议。此前 2026-10-20 记录中“自动先验只按构造比例取得”的描述不适用于现有实现；该记录保留为历史实验事实，不应作为严格标签隔离的证据。

已将自动推断改为禁用：启用 mixed-pool PU 目标时必须显式给出来自预先规定实验协议的已知类先验，缺省、`auto`、非数值或范围不在 `(0, 1)` 的值均会报错。团队复现配置使用显式先验 `0.2`，且 `joint_prior_aware_assignments` 关闭，因此这一修正不改变该配置的训练目标。`known_proportion` 仍被用于运行报告、数据检查和拒识先验偏差诊断；这些读取不参与学生模型损失，但如需执行“运行期间完全不读取混合池身份标签”的更严格审计，需另行隔离这些诊断路径。

新增先验解析单测覆盖显式合法值、缺省值、`auto`、非法字符串和边界值。本次是协议与实现一致性修复，没有启动模型训练，也没有新的 AUROC、FPR95、OSCR、拒识率、候选池或聚类数据；因此没有证据表明算法性能发生变化。
### 2026-11-14：关系蒸馏单因素配对 pilot 汇总（semantic-hard seed 2109）

本轮检验的假设是：在现有逐样本特征蒸馏之外，增加教师与学生分类特征之间的批内成对距离关系约束，能否改善开放集拒识及后续新类聚类。关系损失对批内样本两两距离进行归一化后匹配；权重在查看下游测试结果前，依据已知训练数据上的梯度尺度诊断固定为 `3.34`。该诊断中，关系损失梯度与原有特征蒸馏梯度的平均余弦相似度为 `0.225`，因此将其作为独立信号进行一次配对检验有机制依据，但并不预设其必然增益。

两组都使用 semantic-hard seed 2109、同一教师、四轮训练、相同数据与下游流程，并保留 `alpha_feat_kd=0.1`；唯一人为改变的训练因素是 `alpha_relational_kd`（对照为 `0`，实验组为 `3.34`）。复核配置时发现，保存配置还包含验证集准确率和 checkpoint 选择分数；它们是训练产生的观测结果，并非实验配置差异。汇总逻辑已将这些结果字段与处理因素分开，新增的只读汇总脚本不会重新启动训练。代码路径确认关系损失乘以该系数后加入总损失并执行反向传播；实验组四轮的原始关系损失约为 `0.00365–0.00566`，对应关系项梯度范数约为 `0.0931–0.1851`，对照组该损失为零，支持机制确实参与优化。逐轮梯度诊断还显示，关系项与分类 CE 梯度余弦相似度从 `0.045` 降到 `−0.205`，与 logit KD 的相似度则从 `0.503` 升至 `0.583`；这提示关系约束后期可能与分类目标形成梯度竞争，是后续若复核时应重点观察的机制，而不是据此立即改变权重。两组阈值均由已知验证集校准，校准已知接受率均为 `94.91%`，最终测试标签未用于训练或校准。

| 指标 | 对照：关系权重 0 | 关系蒸馏：权重 3.34 | 变化（实验组−对照） |
|---|---:|---:|---:|
| AUROC | 0.80658 | 0.80251 | −0.00407 |
| FPR95 | 0.54717 | 0.58300 | +0.03583（变差） |
| 未知类别拒识率 | 22.275% | 25.300% | +3.025 个百分点 |
| 候选池样本数 | 1,144 | 1,327 | +183 |
| 候选池中未知样本数 | 891 | 1,012 | +121 |
| 候选池中误拒已知样本数 | 253 | 315 | +62 |
| 候选池纯度 | 77.88% | 76.26% | −1.62 个百分点 |
| 聚类 ACC | 27.71% | 26.90% | −0.81 个百分点 |
| 聚类 NMI | 0.4927 | 0.4984 | +0.0057 |
| 聚类 ARI | 0.1466 | 0.1578 | +0.0111 |
| 自动选择聚类数 K | 33 | 34 | +1（真实未知类别数为 40） |

拒识率上升伴随 FPR95 恶化、误拒已知样本增加和候选池纯度下降；聚类 ACC 也下降，NMI/ARI 仅有小幅上升。总体证据是指标间存在权衡，不能认定该方法改善完整新类发现流程，也不据此修改默认配置。当前只是一个类别划分上的单次四轮 pilot，不能估计跨划分稳定性。已有结果值得作为负向/混合结果保留；暂不重复该划分或扫描同一损失权重。若后续有独立类别划分资源，可在预先冻结同一权重和流程后进行一次独立复核，再判断是否扩展。机器可读汇总见 [`analysis/relational_kd_paired_pilot_s2109_20261114.json`](analysis/relational_kd_paired_pilot_s2109_20261114.json)，只读汇总脚本见 [`scripts/summarize_relational_kd_paired_pilot_s2109.py`](scripts/summarize_relational_kd_paired_pilot_s2109.py)。

### 2026-11-15：关系蒸馏梯度诊断口径复核（不启动实验）

复核前一条 pilot 记录中的梯度解释，避免将局部诊断过度解读为完整优化目标的冲突证据。代码确认关系损失以 `alpha_relational_kd=3.34` 加入总损失；关系蒸馏梯度诊断脚本则只比较学生分类 encoder 参数上的单项梯度。该诊断不是总损失梯度，也没有执行优化器更新。

pilot 训练还包含其他目标项，包括分类交叉熵、logit KD、`alpha_feat_kd=0.1` 的逐样本特征蒸馏、`alpha_supcon=0.1` 的监督对比项，以及配置中启用的不确定性、原型和 discovery PU 相关项。因此，“关系项与 CE 的余弦相似度均值从 0.045 变为 -0.205”只表示：分别计算每个 batch 的关系项与 CE 项 encoder 梯度夹角余弦，再对每轮 338 个 batch 等权取算术平均后，均值出现上述变化。它不等价于完整目标的梯度方向，也不能单独证明训练发生了有害冲突。

此外，实际训练使用 AdamW，并对 encoder 学习率乘以 `encoder_lr_scale=0.1`。上述原始梯度余弦没有纳入其他损失项的合成、AdamW 的动量与自适应缩放或权重衰减，故不能直接解释为参数更新方向。此前 pilot 记录中“后期可能与分类目标形成梯度竞争”应限定为一个待验证的局部信号，不作为已确认机制结论；本次复核不改变 pilot 指标、默认配置或已有实验判断。

本轮只做代码与记录口径审计，没有新训练、优化器步骤或新性能数据。AUROC、FPR95、未知拒识率、候选池和聚类结果均保持前一条记录中的数值；关系蒸馏仍是单个类别划分上的混合结果，暂无依据开展同划分权重扫描。代码位置：[`novel_discovery/pipeline.py`](novel_discovery/pipeline.py)、[`train.py`](train.py)；已知训练集梯度尺度诊断结果：[`analysis/relational_kd_gradient_scale_s2109_20261114.json`](analysis/relational_kd_gradient_scale_s2109_20261114.json)。

### 2026-11-15：边界不确定性六组归因结果与配置复核（不启动实验）

本轮完成此前未收尾的配对审计，检查六组类别划分（2121、2122、2123、2124、2125、2127）中 boundary-uncertainty 处理是否只改变目标机制，并复核“排序增益”和“阈值重校准增益”各自来自哪里。没有重新训练或改动已有运行结果；使用已冻结的逐样本分数、验证校准结果和类别标签，只在最终测试指标计算时读取测试标签。

配置复核发现，处理组显式写出的 `rejector_class_holdout_max_classes=0`、`structure_feature_dim=0` 和 `threshold_shrinkage_kappa=20` 与当前 `train.py` 的默认值一致；`save_calibration_scores` 只导出验证校准分数用于审计，不改变模型或预测分数。六组的测试样本顺序、已知/未知掩码一致，学生检查点和类别划分文件内容此前已通过哈希核对；本轮再核对逐样本 baseline 原始分数与处理组记录的 raw score，最大绝对差均为 `0`。代码中不确定性残差只作用于距原阈值不超过验证集分数标准差倍数的样本；边界由各自样本的原始分数和冻结基准阈值计算。处理组先用已知验证集调整后的分数重新校准阈值，再以相同规则处理测试样本，没有用测试标签选择边界、分数或阈值。归因脚本重算的 full AUROC 与冻结运行报告逐组完全一致。

| 指标 | 基线：原始分数 + 基线阈值 | 仅分数重排：调整分数 + 基线阈值 | 完整处理：调整分数 + 重新校准阈值 | 完整处理相对基线 |
|---|---:|---:|---:|---:|
| AUROC | 0.7972 | 0.8062 | 0.8062 | +0.0090（6/6 划分上升） |
| AUPR | 0.7017 | 0.7191 | 0.7191 | +0.0174（6/6 划分上升） |
| 已知类别接受率 | 94.87% | 84.64% | 95.21% | +0.34 个百分点（6/6 上升） |
| 未知类别拒识率 | 27.33% | 56.31% | 28.64% | +1.31 个百分点（6/6 上升） |
| 候选池纯度 | 78.05% | 71.01% | 79.93% | +1.88 个百分点（6/6 上升） |

该对照把作用拆开后可见：分数重排本身贡献了 AUROC/AUPR 的排序改善，但若保持旧阈值，已知接受率平均下降约 `10.24` 个百分点；处理组用已知验证集重新校准阈值后，接受率回到与基线相近水平，未知拒识率相对基线只提高 `1.31` 个百分点。因而该方法对排序指标有一致的跨划分证据，完整操作点上的增益较小，且依赖同步重校准；不应把“固定阈值时未知拒识率提高约 28.98 个百分点”表述成没有代价的综合收益。聚类 ACC 虽在六组中都上升，但 NMI 与 ARI 各有两组下降，当前不足以判断新类聚类稳定改善。

综合判断：边界不确定性残差对未知/已知排序有稳定但幅度有限的证据；阈值重校准主要抵消已知误拒成本，完整流程的未知拒识率和候选纯度仅小幅改善。此结果支持继续研究“在匹配已知接受率的工作点下，残差对未知类排序是否仍稳定”的预注册式独立验证，但不支持再扫描现有 alpha、阈值或边界宽度，也不据此修改默认配置。本轮是冻结结果的归因复核，不产生新实验性能数据。机器结果见 [`analysis/rejection_uncertainty_band_attribution_6split.json`](analysis/rejection_uncertainty_band_attribution_6split.json)，归因实现见 [`scripts/audit_rejection_uncertainty_band_attribution.py`](scripts/audit_rejection_uncertainty_band_attribution.py)，相关计算逻辑见 [`train.py`](train.py)。

### 2026-11-15：边界不确定性修正幅度的重叠划分配对复核（不启动实验）

为判断将边界不确定性修正幅度从 `alpha=0.5` 提高到 `alpha=1.0` 是否带来稳定收益，本轮仅对已有冻结结果中共同的四组划分（2121、2124、2125、2127）作逐组配对比较。没有重新训练、重新校准或读取新的测试结果；每组均比较完整流程指标，且两种幅度都按各自已知验证校准子集的 95% 已知接受率目标重新设阈值。

相较 `alpha=0.5`，`alpha=1.0` 的四组平均变化为：AUROC `+0.00124`、AUPR `+0.00382`、已知接受率 `+0.02` 个百分点、未知拒识率 `+0.76` 个百分点、候选池纯度 `+0.45` 个百分点。逐组方向并不完全一致：AUROC 3/4 组上升，未知拒识率 3/4 组上升，已知接受率 2/4 组上升，候选池纯度 3/4 组上升。相比之下，`alpha=0.5` 在六组冻结划分上的完整流程 AUROC、AUPR、已知接受率、未知拒识率和候选池纯度均高于各自基线（6/6），但这些结果仍来自同一批既有研究运行，不能当作新的独立复现。

判断：增大修正幅度带来的平均改善较小，且逐组方向有波动；现有证据不足以认定 `alpha=1.0` 优于 `alpha=0.5`，也不足以支持继续进行幅度扫描。保留 `alpha=0.5` 作为已分析设置，不据此调整默认值。后续若安排独立复核，应优先验证预先固定修正幅度后在独立类别划分上的排序收益，并按相同的已知接受率工作点比较；在获得独立资源前不重复运行已有划分。机器结果分别见 [`analysis/rejection_uncertainty_band_attribution_6split.json`](analysis/rejection_uncertainty_band_attribution_6split.json) 与 [`analysis/rejection_uncertainty_band_attribution_alpha1_4split.json`](analysis/rejection_uncertainty_band_attribution_alpha1_4split.json)。

### 2026-11-15：边界不确定性 s2129 冻结配对复核（不启动训练）

为补充此前六组归因结果，本轮核对了 s2129 类别划分上的既有基线和边界不确定性处理组。两组类别划分及学生检查点哈希一致；逐样本原始拒识分数、样本顺序和已知/未知掩码完全一致。配置除边界修正的 `alpha`、边界带倍数、校准分数导出选项及输出目录外一致。边界处理组依照已知验证集统计量调整边界带内分数，再按已知验证集 95% 已知覆盖目标校准阈值；逐样本公式重算结果与保存分数误差为 0。未知标签仅用于最终测试指标。

基线到处理组的 AUROC 为 `0.80777→0.81611`（`+0.00834`），AUPR 为 `0.71827→0.73838`（`+0.02011`），FPR95 为 `0.60483→0.60467`（变化很小）。已知接受率由 `95.45%` 升至 `96.10%`，未知拒识率由 `27.325%` 升至 `28.025%`；候选池由 `1,366` 个样本变为 `1,355` 个，纯度由 `80.01%` 升至 `82.73%`，其中误拒已知样本减少 `39` 个、未知候选增加 `28` 个。聚类 ACC/NMI/ARI 分别提高 `0.00794/0.00742/0.00801`。结果为一个额外类别划分上的一致但幅度有限的补充证据，不构成稳定增益结论；本轮不改默认值、不扫描参数、不重训。详细记录见 [`docs/rejection_uncertainty_band_s2129_paired_recheck.md`](docs/rejection_uncertainty_band_s2129_paired_recheck.md)；`analysis/` 下的原件保留不动。

### 2026-11-15：双视图全局分配先验边际一致性修复（不启动训练）

代码审计发现，`joint_discovery_loss()` 的全局 Sinkhorn 分配在第一视图使用已知/新类先验边际，而第二视图此前遗漏了同一参数，导致双视图目标约束不一致。现已让两次全局分配都接收相同的 `class_marginal`；默认未启用先验边际时行为不变。

新增回归测试以已知类先验 `0.2` 和两类已知、两类新类构造期望边际 `[0.1, 0.1, 0.4, 0.4]`，并断言两视图的分配函数调用都收到该边际；另以零 logits 验证直接分配及带 memory queue 的全局分配，其输出列均值符合指定边际。先验协议专项测试 6 项通过，随后完整测试套件 `python -m unittest discover -s tests -v` 共 353 项全部通过；`train.py`、`novel_discovery/joint_discovery.py` 和测试文件的 `py_compile` 检查通过。完整测试中有一条既存的 PyTorch 张量标量转换警告，不影响测试结果。

本次修复的是启用 prior-aware global assignment 时的实现一致性问题，不是算法性能改进。没有运行训练实验，因此 AUROC、未知拒识率、候选池和聚类指标均无新数据，不能判断该修复带来性能收益；需要在该选项实际启用的后续实验中再评估其作用。

### 2026-11-15：关系蒸馏独立类别划分复核（semantic-hard seed 2130）

本轮在新的 semantic-hard 类别划分上复核前一日 seed 2109 的关系蒸馏 pilot，检验固定权重 `alpha_relational_kd=3.34` 是否能稳定改善开放集拒识及后续聚类。两组均使用同一划分、匹配教师、相同四轮学生训练配方、保留 `alpha_feat_kd=0.1`，并使用相同拒识、已知验证集 95% 接受率校准和聚类流程。代码审计确认训练前参数差异为空、发现阶段参数差异为空；训练后除关系蒸馏权重外，其余差异仅为检查点路径及由已知验证集模型选择产生的结果字段。checkpoint 选择未使用未知类别标签，未知身份标签仅用于最终测试指标。关系项在处理组实际参与训练，损失和梯度记录非零；对照组关系权重为 0。

| 指标 | 对照：关系权重 0 | 关系蒸馏：权重 3.34 | 变化（处理组−对照） |
|---|---:|---:|---:|
| AUROC | 0.77494 | 0.79161 | +0.01667 |
| FPR95 | 0.66017 | 0.62617 | −0.03400（改善） |
| 未知类别拒识率 | 28.825% | 33.600% | +4.775 个百分点 |
| 测试已知类别接受率 | 92.950% | 92.200% | −0.750 个百分点 |
| 候选池样本数 | 1,576 | 1,812 | +236 |
| 候选池中的未知样本 / 误拒已知样本 | 1,153 / 423 | 1,344 / 468 | +191 / +45 |
| 候选池纯度 | 73.160% | 74.172% | +1.012 个百分点 |
| 聚类 ACC / NMI / ARI | 24.175% / 0.47654 / 0.14154 | 23.675% / 0.46188 / 0.13419 | −0.500 个百分点 / −0.01465 / −0.00735 |
| 自动选择 K（真实未知类别数 40） | 31 | 34 | 绝对误差由 9 降至 6 |

两组阈值在各自独立的已知校准子集上都达到 94.91% 接受率；测试已知接受率仍有差异，说明阈值校准目标不等于测试集覆盖率保证。与 seed 2109 pilot 并列看，关系蒸馏对 AUROC 的变化方向分别为 −0.00407 和 +0.01667，FPR95 分别恶化 +0.03583 和改善 −0.03400；未知拒识率则分别提高 3.025 和 4.775 个百分点。聚类 ACC 在两组均下降；NMI、ARI 的方向在两组间不一致。因而关系蒸馏呈现可重复的“候选拒识更多”倾向，但排序指标并不稳定，新增候选也未转化为稳定的聚类质量改善。不能据此更改默认配置。

下一步不做权重扫描，也不重复已有类别划分。考虑到 2109 与 2130 的排序指标方向相反，而未知拒识率均上升、聚类 ACC 均下降，再做一组预先冻结权重和分析口径的独立 semantic-hard 划分，能够检验这几种相反趋势是否持续；该复核只有在数据划分、训练配方、检查点选择、阈值校准和评测路径均通过运行前审计后才启动。若第三组仍表现为指标权衡，则停止该方向的继续调参，并将关系蒸馏保留为非默认探索结果。机器结果见 [`analysis/relational_kd_independent_replication_s2130_20261115.json`](analysis/relational_kd_independent_replication_s2130_20261115.json)，运行与对照审计见 [`scripts/run_relational_kd_replication_s2130.py`](scripts/run_relational_kd_replication_s2130.py)。

### 2026-11-15：关系蒸馏第三组独立划分复核及三组汇总（semantic-hard seed 2131）

本轮完成预先提出的第三组独立划分复核，权重固定为 `alpha_relational_kd=3.34`，不做权重扫描。对照与处理组使用同一类别划分、教师模型、四轮学生训练配方、拒识流程、已知验证集阈值校准和聚类流程；训练及发现阶段配置除关系蒸馏权重外相同，未知类别标签未用于训练、模型选择或阈值校准，仅用于最终指标计算。关系蒸馏损失和梯度在处理组均非零，确认该项进入了训练优化。

在 seed 2131 上，关系蒸馏使 AUROC 从 `0.79594` 降至 `0.79084`（−`0.00510`），未知类别拒识率从 `21.43%` 降至 `19.53%`（−`1.90` 个百分点）；FPR95 从 `0.61217` 降至 `0.60800`。候选池由 `1,094` 个缩至 `992` 个，其中未知候选由 `857` 降至 `781` 个、误拒已知样本由 `237` 降至 `211` 个，候选池纯度从 `78.34%` 小幅升至 `78.73%`（+`0.39` 个百分点）。聚类 ACC 从 `30.44%` 降至 `29.84%`，NMI 从 `0.53446` 降至 `0.53037`，ARI 从 `0.19701` 降至 `0.17084`；自动选择的聚类数从 `37` 变为 `41`，与真实未知类别数 `40` 的绝对误差由 `3` 降至 `1`。

将 2109、2130、2131 三组独立类别划分作描述性配对汇总后，AUROC 平均变化为 +`0.00250`，但仅 `1/3` 组提高、`2/3` 组下降；未知拒识率平均提高 `1.97` 个百分点（`2/3` 组提高）；聚类 ACC 平均下降 `0.64` 个百分点，且三组均下降。聚类 NMI、ARI 平均分别下降 `0.00435` 和 `0.00746`。候选池纯度平均变化约为 −`0.07` 个百分点，方向为 `2/3` 组提高。自动聚类数与真实类别数的绝对误差在三组中均减小，但这一变化没有转化为聚类指标的稳定改善。

综合判断：关系蒸馏在三组数据上呈现拒识候选数量和拒识率变化不一致、排序指标方向不稳定、聚类 ACC 持续下降的结果，不支持其带来稳定的端到端新类发现收益。因此不修改默认方法、不继续扫描该权重，也不重复既有划分。当前逐样本结果没有保存聚类实际使用的 PCA 特征，无法进一步通过固定候选池或固定特征的成对分析，将聚类差异单独归因于候选组成或表示变化；不以拒识编码器输入替代 PCA 特征进行事后重跑。三组汇总仅用于描述现有独立划分结果，不据此宣称统计显著性。机器结果见 [`analysis/relational_kd_independent_replication_s2131_20261115.json`](analysis/relational_kd_independent_replication_s2131_20261115.json) 与 [`analysis/relational_kd_three_split_summary_20261115.json`](analysis/relational_kd_three_split_summary_20261115.json)；汇总脚本见 [`scripts/summarize_relational_kd_three_split.py`](scripts/summarize_relational_kd_three_split.py)。

### 2026-11-15：边界不确定性 s2131 样本对归因与重校准复核（冻结分数，不训练）

在 s2131 冻结配对结果上，对前述 bootstrap 分析补做 AUROC 样本对分层，检查排序差值由哪些样本对构成。分层依据是未知样本与已知样本各自的原始分数是否落入校准阈值附近的预定边界带；逐层计算未知分数高于已知分数的比例，再按该层样本对占比加权。此分析只读取既有分数和测试标签做最终归因，不训练模型、不改阈值、不搜索边界宽度或修正系数。

边界带覆盖 `5,304/10,000` 个测试样本，其中未知样本 `3,170/4,000`（`79.25%`），已知样本 `2,134/6,000`（`35.57%`）。控制与修正组 AUROC 为 `0.795939→0.803073`（差值 `+0.007134`）；配对 bootstrap 的 AUROC 差值中位数为 `+0.007305`，95% 百分位区间为 `[+0.005578,+0.009080]`。样本对分解显示，双方均处于边界带的样本对占总数 `28.19%`，该层 AUC 从 `0.653558` 升至 `0.678505`，对总体 AUROC 差值贡献 `+0.007032`；未知在带内、已知在带外的样本对占 `51.06%`，贡献 `−0.000128`；未知在带外、已知在带内占 `7.38%`，贡献 `+0.000231`；双方均在带外占 `13.37%`，AUC 不变。四层加权贡献重建总体 AUROC 差值的误差为 `4.2×10⁻¹⁷`。因此，该单划分的排序变化主要出现在双方都落入所定义边界带的配对中；此分层为事后描述，不能解释为独立因果验证。

阈值交叉结果也表明，不能把沿用旧阈值时未知拒识率从 `21.43%` 升至 `53.18%` 当作无代价的收益：同一设置下已知接受率由 `96.05%` 降至 `85.13%`。使用修正分数重新按已知校准集设阈值后，已知接受率为 `95.52%`、未知拒识率为 `26.88%`。因此本次结果更准确的解释是：分数排序有小幅改善，工作点表现需在匹配校准后评估。详细数值与可复核代码见 [`analysis/boundary_uncertainty_s2131_bootstrap.md`](analysis/boundary_uncertainty_s2131_bootstrap.md)、[`analysis/boundary_uncertainty_s2131_bootstrap.json`](analysis/boundary_uncertainty_s2131_bootstrap.json) 和 [`scripts/audit_boundary_uncertainty_s2131_bootstrap.py`](scripts/audit_boundary_uncertainty_s2131_bootstrap.py)。本轮没有新增训练实验或独立类别划分，不据此改变默认配置；若无新的、预先固定的验证假设，本阶段不再对该单划分重复归因。

### 2026-11-15：边界不确定性 s2129 局部分数置换 placebo 复核（冻结结果，不训练）

为检查 s2129 上 AUROC 的正向变化是否仅由边界样本整体平移或任意不确定性赋值造成，本轮对既有基线和处理组的冻结分数执行局部分数置换 placebo。运行前核对了配置引用的类别划分文件、两组归档 `split.pt`、学生检查点哈希，以及逐样本原始分数、已知/未知掩码、标签和不确定性值。两组发现阶段配置仅在边界修正参数、校准分数导出选项和输出目录上有差异；用保存的验证集统计量重算修正分数，与归档分数一致。测试集标签只用于 AUROC 计算，不参与分箱或置换。

s2129 基线 AUROC 为 `0.807775`，启用边界不确定性修正后为 `0.816110`，变化 `+0.008335`。测试集有 `4,859/10,000` 个样本落在定义的修正带中；若只给修正带内样本施加同一平均偏移，AUROC 变化为 `−0.000027`。每种分箱设置均在原始分数等频区间内置换不确定性与样本的对应关系，执行 `2,000` 次：

| 原始分数分箱数 | placebo AUROC 变化均值 | 2,000 次中的最大变化 | 达到/超过实际变化次数 |
|---:|---:|---:|---:|
| 5 | −0.002806 | −0.000255 | 0/2,000 |
| 10 | −0.002811 | −0.000616 | 0/2,000 |
| 20 | −0.002766 | −0.000347 | 0/2,000 |

观测变化高于三种分箱各自有限次置换的最大值；这只表示在本次事后构造的 placebo 中没有置换达到观测变化，不能解释为统计显著性、因果效应或独立复现。该结果为 s2129 单一类别划分上的机制诊断，不并入此前六组汇总，不据此调整默认配置，也不继续对同一划分重复扫描。脚本为 [`scripts/audit_uncertainty_band_placebo_s2129.py`](scripts/audit_uncertainty_band_placebo_s2129.py)，详细 Markdown/JSON 输出位于本地 `analysis/uncertainty_band_placebo_s2129.md` 与 `analysis/uncertainty_band_placebo_s2129.json`（`analysis/` 受仓库忽略规则排除）。

### 2026-11-15：semantic-hard 类别划分独立性口径审计（只读，不运行实验）

核对 `scripts/make_cifar100_splits.py` 与 seed 2109、2121–2125、2127–2129、2130、2131 的协议 JSON：每个划分都从 CIFAR-100 的 20 个粗类别中各选 3 个细类别作为已知类，其余 2 个作为未知类，共 60/40 类。不同 seed 生成的是不同细类别组合，并非不同数据集或互不重叠的图像样本。边界不确定性汇总使用的六组划分，已知类别集合两两交集为 32–40/60；s2131 与 s2129 的交集为 34/60。

因此，既有同一划分内的配对对照仍可用于比较处理差异；跨划分结果应称为“不同类别组合上的描述性复核”，不把这些结果当作独立数据集样本或据其作显著性推断。此次只澄清划分结构与结论口径，没有新实验、模型修改或指标变化；此前记录的 AUROC、未知拒识率及聚类数值均未改动。依据文件：[`scripts/make_cifar100_splits.py`](scripts/make_cifar100_splits.py)、`splits/semantic_hard/seed2121/` 至 `seed2129/` 下的协议 JSON，以及 s2130、s2131 运行目录中的 `protocol/cifar100_60_40_semantic_hard.json`。

### 2026-11-15：边界不确定性六组类别对粗类别分层（冻结结果，不训练）

为判断六组冻结结果中的 AUROC 变化是否特别集中于语义层级较接近的类别组合，按 CIFAR-100 官方 `fine_to_coarse` 映射，将已知细类别与未知细类别配对分为同粗类别、跨粗类别两组。运行前确认各协议映射包含 100 个细类别及 20 个粗类别，并验证每个粗类别均由 3 个已知类和 2 个未知类构成；因此每组划分应有 120 个同粗类别对和 2,280 个跨粗类别对。脚本同时检查两组加权贡献之和能否逐组还原总体 AUROC 差值。分析仅读取冻结分数、类别标签及划分协议，不训练、校准、选参或调整预测。

六组同粗类别配对的平均单对 AUROC 变化为 `+0.008833`，跨粗类别配对为 `+0.009041`，两者接近。对总体 AUROC 变化的平均加权贡献分别为 `+0.000442` 和 `+0.008589`；跨粗类别对占全部类别对的 `95%`，因此其总体加权贡献较大主要反映配对数量更多，不能解读为每一对跨粗类别样本获得了更强改善。六组内两种配对的平均方向均为正，但此事后汇总不提供显著性或因果证据。

| 划分 | 同粗类别对 ΔAUROC / 对 | 同粗加权贡献 | 跨粗类别对 ΔAUROC / 对 | 跨粗加权贡献 | 总体 ΔAUROC |
|---:|---:|---:|---:|---:|---:|
| 2121 | +0.004260 | +0.000213 | +0.003551 | +0.003374 | +0.003587 |
| 2122 | +0.008713 | +0.000436 | +0.008248 | +0.007836 | +0.008272 |
| 2123 | +0.008370 | +0.000419 | +0.009218 | +0.008757 | +0.009175 |
| 2124 | +0.012194 | +0.000610 | +0.011923 | +0.011327 | +0.011936 |
| 2125 | +0.013095 | +0.000655 | +0.014118 | +0.013412 | +0.014067 |
| 2127 | +0.006363 | +0.000318 | +0.007186 | +0.006827 | +0.007145 |

表中每组“同粗/跨粗加权贡献”之和在数值精度内等于总体 ΔAUROC。逐组两类配对方向均为正，但单对变化并非每个类别对都为正；总体提升仍是正负类别对贡献相抵后的净结果。

该分层没有显示边界不确定性收益特别集中于共享 CIFAR-100 粗类别标签的细类别配对。粗类别标签也只是语义层级的粗略代理，并不等同于图像级视觉相似度，故不能据此断言对语义近邻类别无效。此结果不支持类别定向调参，也不改变默认配置；停止对同一批冻结结果继续做粗类别子组切分。复核脚本为 [`scripts/audit_uncertainty_band_class_pair_contributions_6split.py`](scripts/audit_uncertainty_band_class_pair_contributions_6split.py)，本地机器结果为 `analysis/uncertainty_band_class_pair_contributions_6split.json` 与 `.md`（`analysis/` 由仓库忽略规则排除）。

### 2026-11-15：边界不确定性 s2131 类别条件置换复核（冻结分数，不训练）

此前六组类别组合的观测 AUROC 变化均高于按“预测类别＋原始分数区间”分层的 2,000 次置换最大值。为确认这项诊断不只出现在原六组，本轮使用已有的 s2131 冻结配对结果，预先固定 10 个原始分数区间，并保留仅按分数分层的对照。运行前核对了两组的类别划分、学生检查点、逐样本预测及校准数据；重建的边界掩码、校准阈值和修正分数均与归档值一致。未训练、搜索参数或改动既有校准结果；校准计算仅用于一致性核验。测试标签不参与分层，只用于最终 AUROC 计算。

s2131 原始 AUROC 为 `0.795939`，边界不确定性修正后为 `0.803073`，变化 `+0.007134`。两种各执行 2,000 次的置换结果如下：

| 置换条件 | placebo AUROC 变化均值 | 95% 分位区间 | 最大变化 | 达到/超过实际变化次数 |
|---|---:|---:|---:|---:|
| 仅按原始分数分层 | −0.002712 | [−0.004206, −0.001286] | −0.000185 | 0/2,000 |
| 按预测类别与原始分数共同分层 | −0.000774 | [−0.002021, +0.000542] | +0.001625 | 0/2,000 |

加入预测类别条件后，观测变化仍高于本轮所有置换结果；类别与分数分层中的单例样本占边界样本 `0.339%`，另有 `50/591` 个分层包含少于 3 个样本，因此置换对照仍受粗粒度分层及小组限制。把 s2131 与此前六组的 10 区间结果作描述性汇总，七组 AUROC 变化均值为 `+0.008759`（此前六组均值 `+0.009030`）；七组类别组合有重叠，这个均值不作为独立样本推断。该诊断不能证明统计显著性或因果关系，也不能据此认定性能增益已稳定泛化；不据此更改默认配置，并停止对同一冻结划分重复置换。复现脚本及完整报告见 [`scripts/audit_uncertainty_band_class_score_placebo_s2131.py`](scripts/audit_uncertainty_band_class_score_placebo_s2131.py)、[`analysis/uncertainty_band_class_score_placebo_s2131.md`](analysis/uncertainty_band_class_score_placebo_s2131.md) 和 [`analysis/uncertainty_band_class_score_placebo_s2131.json`](analysis/uncertainty_band_class_score_placebo_s2131.json)。

### 2026-11-16：类别条件阈值 s2129 pilot 结果复核（单一类别划分）

为检验按预测类别分别校准拒识阈值能否缓解类别间分数尺度差异，本轮只改变阈值策略：对照使用全局已知覆盖率阈值，处理组使用已知校准子集上的类别条件 95 分位数；类别校准样本不足时沿用全局阈值。两组共用 semantic-hard seed 2129、学生检查点、逐样本拒识分数、候选池及聚类配置。阈值校准子集与模型选择子集分离，校准仅用已知样本；未知标签只用于最终测试指标。未训练模型或扫描参数。

AUROC、AUPR、FPR95 和 OSCR 均不变，符合该实验只改变决策阈值、不改变分数排序的预期。工作点上，未知拒识率由 `27.33%` 升至 `36.58%`（`+9.25` 个百分点），但已知接受率由 `95.45%` 降至 `90.92%`（`−4.53` 个百分点）。候选池从 `1,366` 增至 `2,008` 个样本（`+642`），其中误拒已知样本从 `273` 增至 `545`，候选纯度由 `80.01%` 降至 `72.86%`。未知样本上的聚类 ACC/NMI/ARI 分别由 `53.89%/0.6316/0.4265` 降至 `50.31%/0.6174/0.4015`。

判断：类别条件阈值只是提高拒识力度，代价是已知类别误拒和候选池污染增加；它没有改善排序能力或端到端聚类质量。结合此前多组类别条件阈值审计中已知接受率损失和校准有限样本不稳定的结果，不继续该阈值分支的参数扫描，不改默认策略。该 pilot 仅覆盖一个类别组合，作为工作点权衡诊断，不视为算法增益或独立复现。结果见 [`analysis/class_conditional_threshold_pilot_s2129.json`](analysis/class_conditional_threshold_pilot_s2129.json)；运行及配置审计见 [`scripts/run_class_conditional_threshold_pilot_s2129.py`](scripts/run_class_conditional_threshold_pilot_s2129.py)。
### 2026-11-18：Team A seed 3407 补齐与 A/B/C 兼容性、蒸馏机制审计

本轮目标是补齐共同 CIFAR-100 random 60/40 协议中缺失的 A（CE-only），并确认它能否与已有 B（CE+standard logits-KD）、C（CE+uncertainty-weighted logits-KD）比较。运行前核对了分工文档、42/123 的 A/B 配置、3407 的 B/C 配置、教师/学生检查点及评测参数。`runs/audit_kd_*_s3407` 是 512/128/512 样本、2 轮的 smoke 运行，未用于正式比较；正式 B/C 在 `runs/revised_ms_s3407_*`，已使用完整数据训练 15 轮，故没有重复训练 B/C。

仅在全新目录 `runs/revised_ms_s3407_A_ce` 按正式 runner 的 A 配方训练一次：seed 3407、ResNet-34 教师/预训练 ResNet-18 学生、完整 CIFAR-100 60/40、15 epochs、batch size 64、学习率 `0.001`、weight decay `0.0001`，`alpha_kd=0`，其余记录的训练损失系数为 0；checkpoint 仅按 known validation accuracy 选择，最佳轮次 14，known-val accuracy `0.6357`。`alpha_joint_*` 虽在新配置中为非零值，但 `joint_discovery=false`，逐轮相关损失为 0，未进入目标。训练历史每轮都记录 `kd_uncertainty_weight_applied=false`；因此 KD meter 中的 KL 数值只是监控量，不代表 KD 参与优化。数据划分固定为 60 known/40 novel；未知类训练标签未用于 A 的训练或 checkpoint 选择。

评测前检查发现当前 CLI 的聚类特征默认值已与 3407 B/C 保存值不同。第一轮 A 评测使用了默认 `feature_pca`，只保留在 `runs/revised_ms_s3407_A_ce_detect_auto` 和 `runs/revised_ms_s3407_A_ce_detect_oracle` 作为非匹配诊断，不用于比较。随后在全新评测目录用 B/C 相同的 `projection_pca`、KMeans、32 维 PCA、silhouette Auto-K、MC=8、`normalized_entropy_mahalanobis`、global known-validation threshold 重新评估 A 的三个冻结 checkpoint；另报 oracle-K 作为聚类上限参照。测试标签只用于最终指标计算，未用于训练、阈值校准或 Auto-K 选择。

A 的匹配评测原始指标如下；括号内为 3 seed 均值 ± 样本标准差。三种子类别划分并非独立数据集，统计仅作描述性汇总。

| Seed | AUROC | AUPR | FPR95 | OSCR | known accuracy | known accept | unknown reject | 候选数 / 纯度 | Auto-K | Auto ACC / NMI / ARI |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.573339 | 0.440661 | 0.912500 | 0.404618 | 0.622333 | 0.951167 | 0.051000 | 497 / 0.4105 | 48 | 0.3260 / 0.6222 / 0.1967 |
| 123 | 0.547681 | 0.426425 | 0.920667 | 0.374708 | 0.607333 | 0.948167 | 0.054500 | 529 / 0.4121 | 48 | 0.2703 / 0.5793 / 0.1073 |
| 3407 | 0.587688 | 0.461592 | 0.908667 | 0.403791 | 0.612667 | 0.946833 | 0.079000 | 635 / 0.4976 | 43 | 0.2079 / 0.5092 / 0.0599 |
| 均值 ± SD | 0.569569 ± 0.020268 | 0.442893 ± 0.017689 | 0.913944 ± 0.006129 | 0.394372 ± 0.017035 | 0.614111 ± 0.007604 | 0.948722 ± 0.002219 | 0.061500 ± 0.015256 | 553.7 ± 72.2 / 0.4401 ± 0.0499 | 46.33 ± 2.89 | 0.2681 ± 0.0591 / 0.5702 ± 0.0571 / 0.1213 ± 0.0694 |

3407 同 seed 的 A/B/C 匹配检测与 Auto-K 结果：

| 方法 | AUROC | AUPR | FPR95 | OSCR | known accuracy | known accept | unknown reject | 候选数 / 纯度 | Auto-K | Auto ACC / NMI / ARI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A：CE-only | 0.587688 | 0.461592 | 0.908667 | 0.403791 | 0.612667 | 0.946833 | 0.079000 | 635 / 0.4976 | 43 | 0.2079 / 0.5092 / 0.0599 |
| B：standard-KD | 0.552374 | 0.425206 | 0.900333 | 0.296197 | 0.430333 | 0.948000 | 0.050000 | 512 / 0.3906 | 44 | 0.2715 / 0.5585 / 0.0918 |
| C：uncertainty-KD | 0.535086 | 0.412703 | 0.902333 | 0.281314 | 0.410500 | 0.952833 | 0.044000 | 459 / 0.3834 | 39 | 0.2266 / 0.5617 / 0.0772 |

该 seed 上 A 的分类准确率、AUROC、OSCR、未知拒识率和候选纯度优于 B/C，但 A 的 Auto-K 聚类 ACC 低于 B，NMI/ARI 也没有一致排序；单个 seed 不足以认定 CE-only 整体优越。B/C 的正式三 seed 汇总已经存在，但旧 42/123 detection reports 缺 AUPR、OSCR、候选池明细等字段；其 Auto-K/K 指标也受旧版评测配置影响。因此不把 A 的新聚类值与旧 B/C 聚类值伪装成完全统一的三方法三种子完整主表。旧 A 的自动 K 约为 2，而按 B/C 保存的 `projection_pca` 配置重评后为 43–48，已确认旧 A 聚类结果不可与当前口径混用。

机制审计方面，3407 B/C 配置唯一声明的训练处理差异是 `kd_mode`（standard vs uncertainty），其余已保存核心设置相同：同一 CIFAR-100 60/40 划分、同一 seed-matched ResNet-34 teacher、预训练 ResNet-18 student、完整数据、15 epochs、batch size/优化器/温度相同、`alpha_kd=1`、`alpha_unc=0`，feature KD、SupCon、prototype 系数为 0。known-validation checkpoint selection 分别选到 B epoch 15（0.4433）与 C epoch 14（0.4197）；检测配置除 student checkpoint 和输出目录外一致。KD loss 在当前训练代码中是逐样本 KL，经系数 `alpha_kd` 加入总损失；uncertainty 模式用 detached 教师不确定性生成 `exp(-u)` 权重，再参与逐样本 KL 均值。

历史 B/C config 没有保存 `kd_uncertainty_source`，结合旧代码默认、既有历史证据审计及项目记录，来源为教师 learned uncertainty head；学生 uncertainty head 的辅助监督因 `alpha_unc=0` 关闭。该来源判断有配置默认值和历史文档支持，但运行目录未保存当时源码 commit/hash。更关键的是，3407 B/C 的 `train_history.json` 只有原始 KD loss 与其他损失，没有 `kd_weight_mean/std/ESS`、KD 专项梯度或参数更新审计；所以无法从该次历史运行直接报告其权重分布或逐项梯度。当前新 A 的同教师训练批次上，未应用的诊断权重均值约 `0.825`、标准差约 `0.114`、ESS fraction 约 `0.981`，显示这个教师信号在该训练数据视图上接近均匀；这是本轮对教师输出的诊断，不冒充历史 C 的逐 epoch 权重记录。loss 的静态调用路径证明当前实现会把加权 KD 纳入总目标，但没有历史梯度日志便不能宣称已对这次 B/C checkpoint 做过独立的 KD-only 参数更新验证。教师蒸馏权重、学生不确定性 head、拒识分数和分类熵仍需分别解释。

当前判断：A 已按可核验的 CE-only 配方补齐并完成三种子统一检测评测；同 seed 3407 中 uncertainty-KD 没有胜过 standard-KD，且两者都没有胜过 A 的多项检测指标，但聚类指标存在权衡，不能据此得出整体方法排序。已有 uncertainty-KD 三种子证据仍不支持其成为默认方法。暂不扫权重，也不重复旧 B/C 训练；下一步若要把机制审计补到强证据，应在新预注册划分上启用显式训练诊断，记录 source、每轮权重均值/标准差/ESS、KD 梯度及 optimizer step 前后学生参数变化，并同步保存统一评测参数和所有报告字段。

### 2026-11-18：Team A/B/C 三种子冻结检查点统一评测补齐

本轮只重评已有冻结 checkpoint，不重训模型。必要性在于旧 seed 42/123 的 B/C 报告缺少与新 A 评测一致的检测字段和聚类明细；重训会增加成本且不是形成可比结果的必要条件。评测前逐目录核对配置，三种子 A/B/C 均使用相同的 `normalized_entropy_mahalanobis` 分数、MC=8、`projection_pca`、KMeans、32 维 PCA、silhouette Auto-K 和 known-validation global threshold。seed 3407 的 A 同时存在旧默认聚类报告，已明确排除并采用 `detect_matched_auto`；3407 B/C 既有报告的这些核心评测配置与匹配口径一致。其余 seed 42/123 的 B/C 使用新建的 `detect_matched_auto` 评测目录。seed 42/123 新评测报告显式记录阈值来自 known validation、测试标签未用于训练或校准；seed 3407 B/C 是较早的报告格式，没有 `effective_score_protocol` 标签使用标志，但其配置与 `calibration_report.json` 明确记录 `known_val_global`、95% known coverage。故 3407 的阈值来源有保存产物支持，测试标签仅用于最终评测的合规性则依赖既有评测流程审计，不能说成由旧报告标志直接证明。每个 seed/method 另有 oracle-K 报告，仅作为已知真实新类数条件下的聚类参照，不与 Auto-K 主表混合。

以下为逐 seed 原始指标。检测指标与聚类指标分表呈现；比率均为 0–1。`known acc` 是测试集全部已知样本分类准确率，`known accept` 和 `unknown reject` 分别为已知接受率、未知拒识率；候选池 purity 是最终候选池中真实未知样本比例（标签只用于此项最终审计）。

| Seed | 方法 | AUROC | AUPR | FPR95 | OSCR | known acc | known accept | unknown reject | 候选数 | 候选 purity |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | A: CE-only | 0.573339 | 0.440661 | 0.912500 | 0.404618 | 0.622333 | 0.951167 | 0.051000 | 497 | 0.410463 |
| 42 | B: standard-KD | 0.552586 | 0.428441 | 0.916333 | 0.375915 | 0.602167 | 0.947500 | 0.054000 | 531 | 0.406780 |
| 42 | C: uncertainty-KD | 0.565803 | 0.433160 | 0.908333 | 0.393201 | 0.610167 | 0.953333 | 0.041500 | 446 | 0.372197 |
| 123 | A: CE-only | 0.547681 | 0.426425 | 0.920667 | 0.374708 | 0.607333 | 0.948167 | 0.054500 | 529 | 0.412098 |
| 123 | B: standard-KD | 0.559588 | 0.433590 | 0.913167 | 0.390006 | 0.612333 | 0.955167 | 0.047250 | 458 | 0.412664 |
| 123 | C: uncertainty-KD | 0.577400 | 0.449893 | 0.907833 | 0.401589 | 0.616167 | 0.953500 | 0.056500 | 505 | 0.447525 |
| 3407 | A: CE-only | 0.587688 | 0.461592 | 0.908667 | 0.403791 | 0.612667 | 0.946833 | 0.079000 | 635 | 0.497638 |
| 3407 | B: standard-KD | 0.552374 | 0.425206 | 0.900333 | 0.296197 | 0.430333 | 0.948000 | 0.050000 | 512 | 0.390625 |
| 3407 | C: uncertainty-KD | 0.535086 | 0.412703 | 0.902333 | 0.281314 | 0.410500 | 0.952833 | 0.044000 | 459 | 0.383442 |

| Seed | 方法 | Auto-K | Cluster ACC | NMI | ARI |
|---:|---|---:|---:|---:|---:|
| 42 | A: CE-only | 48 | 0.325956 | 0.622228 | 0.196670 |
| 42 | B: standard-KD | 48 | 0.256121 | 0.570346 | 0.088930 |
| 42 | C: uncertainty-KD | 48 | 0.286996 | 0.615541 | 0.103464 |
| 123 | A: CE-only | 48 | 0.270321 | 0.579331 | 0.107322 |
| 123 | B: standard-KD | 47 | 0.312227 | 0.619458 | 0.129663 |
| 123 | C: uncertainty-KD | 38 | 0.251485 | 0.547001 | 0.085298 |
| 3407 | A: CE-only | 43 | 0.207874 | 0.509168 | 0.059920 |
| 3407 | B: standard-KD | 44 | 0.271484 | 0.558512 | 0.091800 |
| 3407 | C: uncertainty-KD | 39 | 0.226580 | 0.561692 | 0.077187 |

| 方法 | AUROC | AUPR | FPR95 | OSCR | known acc | known accept | unknown reject | Auto-K | Cluster ACC | NMI | ARI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A: CE-only | 0.569569 ± 0.020268 | 0.442893 ± 0.017689 | 0.913944 ± 0.006129 | 0.394372 ± 0.017035 | 0.614111 ± 0.007604 | 0.948722 ± 0.002219 | 0.061500 ± 0.015256 | 46.33 ± 2.89 | 0.2681 ± 0.0591 | 0.5702 ± 0.0571 | 0.1213 ± 0.0694 |
| B: standard-KD | 0.554850 ± 0.004109 | 0.429079 ± 0.004195 | 0.909944 ± 0.008501 | 0.354039 ± 0.050627 | 0.548278 ± 0.102302 | 0.950222 ± 0.004254 | 0.050417 ± 0.003375 | 46.33 ± 2.08 | 0.2799 ± 0.0290 | 0.5828 ± 0.0323 | 0.1035 ± 0.0227 |
| C: uncertainty-KD | 0.559430 ± 0.021911 | 0.431918 ± 0.018635 | 0.906167 ± 0.003251 | 0.358701 ± 0.067166 | 0.545611 ± 0.116956 | 0.953222 ± 0.000265 | 0.047333 ± 0.008003 | 41.67 ± 5.51 | 0.2550 ± 0.0304 | 0.5747 ± 0.0361 | 0.0886 ± 0.0135 |

均值 ± 样本标准差仅为描述性统计：三个 seed 的类别集合重叠，不能按三个独立数据集解释，也不构成显著性检验。A 的 AUROC、AUPR、OSCR、known accuracy 和 unknown reject 描述性均值高于 B/C；B 的聚类 ACC 均值最高，而 A 的 NMI/ARI 均值高于 B/C。C 相对 B 的均值只有小幅 AUROC/OSCR 改善，unknown reject、cluster ACC/ARI 更低，且结果受 seed 影响。尤其 seed 3407 的 B/C known accuracy 仅 0.4303/0.4105，远低于其余种子约 0.60–0.62；该差异来自冻结模型表现而非评测口径，需保留为重要异质性，不能用三种子均值掩盖。现有结果不支持 uncertainty-KD 稳定优于 standard-KD，也不支持一个方法在所有检测/聚类指标上占优；不继续对这批冻结结果做事后调参或重复切分。

### 2026-11-18：Team A 新算法方向——uncertainty-gated decoupled KD（阶段一）

**为什么启动：**此前 full-KL uncertainty weighting 在 semantic-hard fresh split 中反复呈现接近 1 的 ESS、很弱的样本质量重分配以及混合的拒识/聚类结果。继续扫描 `exp(-u)` 的系数或同类变换缺乏必要性。本阶段转而检验蒸馏信息的结构：目标类监督与非目标类别间的 dark knowledge 是否应由同一种可靠性门控。

**文献启发及边界：**Zhao 等人的 *Decoupled Knowledge Distillation*（CVPR 2022，DOI `10.1109/CVPR.2022.01165`）将目标类相对其余类别的 transfer 与非目标类别条件分布的 transfer 解耦。我们据此提出一个尚待实验验证的 UA-DKD 变体：已知标签 CE 和 target-vs-rest 蒸馏不加权，只用 detached teacher epistemic uncertainty 对 conditional non-target KD 做 batch-mean-normalized 权重。该引用是损失分解的研究启发，不表示原文提出或验证了不确定性门控，也不表示其对新类发现有效。协议、公式、比较设计和晋级条件见 [`docs/team_a_representation/ua_dkd_protocol.md`](docs/team_a_representation/ua_dkd_protocol.md)。

**实现及预检查：**新增显式 `--kd-mode uncertainty_decoupled`，不改默认 `standard`，也不改变原 `uncertainty` 分支。新 loss 对 logits 以 float32 计算，检查 batch/类别/标签形状，对 target-vs-rest 与 conditional non-target KL 分项计算；teacher uncertainty 与 teacher logits 均 detach。训练总目标仍由 CE、`alpha_kd * loss_kd` 和原有其余项组成。focused tests 覆盖有限值、student-only 梯度、teacher/uncertainty 无梯度和非法标签。首轮测试发现 `-inf` 屏蔽 target 类会在 KL 的零概率位置形成 NaN；已改为 float32 有限最小值并通过测试。此修复说明在运行训练前做数值检查是必要的。

本阶段不是性能实验，没有训练新 checkpoint，也没有宣称方法有效。下一阶段先实现不可覆盖的三臂 fresh-split runner：B=shared-MC-mean standard KL、D=unweighted DKD、U=uncertainty-gated DKD；预定 pilot seed 2132（启动前再次检查 split/run 目录）。runner 必须逐 epoch 保存 target/non-target KD loss、uncertainty 权重均值/标准差/ESS、KD 梯度和 optimizer 更新证据，并验证配置唯一差异。pilot 只作筛查；只有预注册条件通过，才在两个额外全新 semantic-hard split 上确认。当前标准默认和既有实验结论不变。

**阶段二预检完成：**三臂 runner 已接入 `scripts/run_uncertainty_kd_core_pair.py --objective-profile ua_dkd`。它定义 `standard`、`decoupled`、`uncertainty_decoupled` 三个训练臂，要求各臂只在 `kd_mode` 上不同，并拒绝不完整或不匹配的旧目录；`--dry-run` 不训练、不写结果汇总。训练历史现在额外保存 target KD、non-target KD、实际加权 non-target KD、KD 梯度范数和学生分类头参数更新范数。seed 2132 的 dry-run 预检通过：本地 CIFAR-100 可用、GPU 为 RTX 4060 Laptop、semantic-hard 60/40 split 已生成，三臂 `alpha_kd=1`、known-validation checkpoint selection 和梯度审计均已确认。正式 pilot 尚未开始，当前没有性能结论。

随后启动了 seed 2132 正式 pilot，但因需要关闭电脑在 teacher 训练约 45%（约第 191/422 个 batch）处手动中止。检查未发现可完成复用的 teacher/student checkpoint、训练历史或 discovery report，因此本次不产生任何性能结果，也不把中间状态纳入比较。下次继续前应重新执行同一命令；runner 会先检查现有目录，避免把不完整产物当作已完成实验。

### 2026-11-18：UA-DKD seed 2132 pilot 完成及阶段筛查

本轮从头重新执行此前中止的正式 pilot，使用同一个 semantic-hard CIFAR-100 60/40 seed `2132`。三臂共用同一 teacher、同一 MC-mean logits、同一学生初始化和训练/评测协议：`standard` 为普通 KL，`decoupled` 为无权重 DKD，`uncertainty_decoupled`（U）只对 DKD 的 conditional non-target 项使用教师 `mc_epistemic` 不确定性权重，MC 次数为 4。feature KD、rejection-branch KD 和其他辅助系数保持关闭；checkpoint 只按 known validation accuracy 选择；阈值校准只用 known validation；自动 K 只用候选池几何；未知标签只用于最终指标。结果写入 `analysis/team_a_ua_dkd_s2132_s2132.json`，未覆盖已有运行目录。

运行前和运行中均检查了三臂的配置、目录、检查点与落盘历史。三臂均成功完成 4 轮训练和 discovery；训练历史包含 target/non-target KD 分项、加权 non-target KD、KD 梯度范数和学生分类头参数更新范数。U 的 `kd_uncertainty_weight_applied` 每轮均为 true，KD 梯度和学生分类头更新均为非零，说明蒸馏项确实进入总损失并产生了学生更新。教师权重均值约为 `1.0`，标准差约 `0.0112`，ESS fraction 约 `0.99984`；因此本轮不确定性重加权的幅度很小，不能把结果解释为强烈的样本筛选效应。

检测指标与聚类指标分开报告如下；括号内为相对 `standard` 的变化：

| 方法 | AUROC | AUPR | FPR95 | OSCR | known acc | known accept | unknown reject | 候选纯度 | Auto-K | Cluster ACC / NMI / ARI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| standard | 0.785963 | 0.675934 | 0.624667 | 0.583288 | 0.692500 | 0.948833 | 0.236000 | 0.754596 | 32 | 0.243006 / 0.471349 / 0.143704 |
| decoupled | 0.784961 (-0.001002) | 0.684005 (+0.008071) | 0.637500 (+0.012833) | 0.576920 (-0.006368) | 0.689500 (-0.003000) | 0.945667 (-0.003167) | 0.261750 (+0.025750) | 0.762564 (+0.007967) | 33 | 0.272396 / 0.501989 / 0.164903 |
| U: uncertainty-decoupled | 0.791363 (+0.005401) | 0.690929 (+0.014994) | 0.625667 (+0.001000) | 0.584779 (+0.001490) | 0.691167 (-0.001333) | 0.955833 (+0.007000) | 0.240500 (+0.004500) | 0.784026 (+0.029430) | 35 | 0.260799 / 0.495793 / 0.151343 |

DKD 的机制分解给出一个有用的归因线索：`decoupled` 相对 `standard` 的 AUROC 略降，但 AUPR、unknown reject、候选纯度和三项聚类指标提高；U 在此基础上进一步改善 AUROC、AUPR、OSCR、候选纯度、Cluster ACC/NMI/ARI，同时 known accuracy 仅下降 `0.133` 个百分点，known accept 上升 `0.700` 个百分点。U 的 FPR95 相对 standard 上升 `0.100` 个百分点，属于本轮需要保留的轻微代价。单个 seed 不能证明稳定泛化，也不能把 DKD 结构收益与不确定性权重收益完全分开；由于 ESS 接近 1，当前证据更支持“解耦蒸馏是主要候选机制，不确定性门控作用尚弱”的工作假设。

按预注册 pilot 筛查规则，U 同时改善了至少一个排序指标（AUROC/OSCR）和至少一个下游指标（候选纯度、Auto-K NMI/ARI），known accuracy 和 known acceptance 均未超过 1 个百分点的下降阈值，未出现需要淘汰该方向的主要指标恶化。因此本 pilot 记为“通过筛查，允许进入阶段三”，下一步在两个全新的 semantic-hard seed 上复现三臂协议；不在 seed 2132 上继续扫权重或调参，也不修改默认 `standard`。阶段三仍需逐 seed 报告原始指标、均值/标准差及完整机制审计；若确认阶段失败，则保留本 pilot 作为探索性结果，不晋升 UA-DKD 为默认方法。

### 2026-11-18：UA-DKD 两个新 seed 确认实验及阶段结论

为检验 seed 2132 pilot 的方向是否能在独立新类别组合上复现，本轮严格按预注册方案完成 seed `2133`、`2134` 两个全新的 semantic-hard CIFAR-100 60/40 三臂实验。每个 seed 的 `standard`、`decoupled`、`uncertainty_decoupled` 共用同一 teacher、MC-mean teacher logits、学生初始化、数据顺序、训练预算、辅助损失、known-validation checkpoint selection、known-only 95% coverage calibration、自动 K 和最终评测流程；三臂唯一声明的训练差异是 `kd_mode`。未知标签没有进入训练、checkpoint 选择、阈值校准或 Auto-K，只用于最终指标。运行前检查了 split、teacher checkpoint、输出目录和配置一致性；不覆盖 seed 2132 或旧实验产物。

逐 seed 原始结果如下。检测指标和聚类指标分开列出，候选池 purity 只作为最终评价指标。

| Seed | 方法 | AUROC | AUPR | OSCR | known acc | known accept | unknown reject | 候选 purity |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 2133 | standard | 0.804280 | 0.714698 | 0.594533 | 0.697167 | 0.956000 | 0.262250 | 0.798934 |
| 2133 | decoupled | 0.806381 | 0.713853 | 0.599136 | 0.697833 | 0.937333 | 0.304750 | 0.764263 |
| 2133 | uncertainty-decoupled | 0.810056 | 0.714712 | 0.590554 | 0.685833 | 0.946000 | 0.283500 | 0.777778 |
| 2134 | standard | 0.796547 | 0.702785 | 0.602091 | 0.712333 | 0.954000 | 0.248000 | 0.782334 |
| 2134 | decoupled | 0.791163 | 0.695409 | 0.589817 | 0.704667 | 0.938500 | 0.296500 | 0.762701 |
| 2134 | uncertainty-decoupled | 0.794031 | 0.696086 | 0.589722 | 0.701167 | 0.949167 | 0.263000 | 0.775239 |

| Seed | 方法 | Auto-K | Cluster ACC | NMI | ARI |
|---:|---|---:|---:|---:|---:|
| 2133 | standard | 32 | 0.322925 | 0.529585 | 0.215458 |
| 2133 | decoupled | 32 | 0.299687 | 0.501091 | 0.187008 |
| 2133 | uncertainty-decoupled | 33 | 0.320302 | 0.521222 | 0.196014 |
| 2134 | standard | 32 | 0.281546 | 0.525302 | 0.175111 |
| 2134 | decoupled | 33 | 0.277814 | 0.505334 | 0.165535 |
| 2134 | uncertainty-decoupled | 37 | 0.284451 | 0.509066 | 0.163233 |

将 pilot seed 2132 与两个确认 seed 合并，三 seed 的均值 ± 样本标准差为：

| 方法 | AUROC | AUPR | OSCR | known acc | known accept | unknown reject | 候选 purity | Cluster ACC | NMI | ARI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| standard | 0.795596 ± 0.009195 | 0.697806 ± 0.019856 | 0.593304 ± 0.009461 | 0.700667 ± 0.010370 | 0.952944 ± 0.003698 | 0.248750 ± 0.013141 | 0.778621 ± 0.022401 | 0.282492 ± 0.039968 | 0.508745 ± 0.032457 | 0.178091 ± 0.035970 |
| decoupled | 0.794168 ± 0.011022 | 0.697756 ± 0.015062 | 0.588624 ± 0.011156 | 0.697333 ± 0.007596 | 0.940500 ± 0.004512 | 0.287667 ± 0.022820 | 0.763176 ± 0.000944 | 0.283299 ± 0.014448 | 0.502805 ± 0.002236 | 0.172482 ± 0.012584 |
| uncertainty-decoupled | 0.798483 ± 0.010111 | 0.700576 ± 0.012511 | 0.588352 ± 0.003122 | 0.692722 ± 0.007784 | 0.950333 ± 0.005019 | 0.262333 ± 0.021508 | 0.779014 ± 0.004522 | 0.288517 ± 0.029959 | 0.508694 ± 0.012719 | 0.170196 ± 0.023135 |

确认阶段没有通过晋级条件。U 相对 `standard` 的 AUROC 在 2133 上提高、在 2134 上下降；OSCR 只有 2133 提高，2134 下降；候选 purity 在两个确认 seed 都下降。三 seed 汇总中，U 的 known accuracy 低于 standard，ARI 也低于 standard，聚类 ACC/NMI 的小幅变化不足以证明稳定收益。`decoupled` 虽然两个确认 seed 的 unknown reject 均提高，但候选 purity、聚类指标和 known acceptance 没有同步改善，因此也不能直接晋升。确认结果说明 seed 2132 的正向 pilot 不能扩展为稳定的端到端方法收益；保留全部原始结果，不继续在这批 seed 上扫描权重、系数或事后调参，默认方法继续使用 `standard`。

机制审计进一步显示，U 的不确定性权重仍接近均匀：seed 2133 的权重标准差约 `0.0068`、ESS fraction 约 `0.99995`，seed 2134 分别约 `0.0073`、`0.99994`。每轮记录的 KD 梯度和学生分类头更新均为非零，说明蒸馏损失进入总目标并更新学生；这项机制证据用于确认实现有效，不等于性能晋级证据。完整结果见 `analysis/team_a_ua_dkd_confirm_s2133.json`、`analysis/team_a_ua_dkd_confirm_s2134.json` 和 `analysis/team_a_ua_dkd_confirm_summary.json`；协议输入为 `splits/semantic_hard/seed2133/`、`seed2134/`。

下一阶段暂停 UA-DKD 的继续训练和参数搜索，先围绕当前暴露的问题分析 student/teacher 表征、候选池污染、known accuracy 异常下降及 Auto-K 偏差，设计新的独立小规模实验。新方向必须先写清单一机制假设、匹配对照、未知标签隔离方式和晋级条件，再运行实验；不把本轮失败结论解释成所有蒸馏方法无效。

### 2026-11-18：UA-DKD 冻结结果失败模式诊断（下一阶段第一步）

确认阶段结束后，先对 seed `2132`、`2133`、`2134` 的九个冻结 discovery 结果做只读归因，目的是判断下一步应该改蒸馏目标、拒识表征还是候选池规则。诊断读取已有 `discovery_detail.json` 和 `feature_rejector_inputs.npz`，不重训、不改阈值、不用测试标签反向选择方法；未知标签只用于运行完成后的错误、覆盖和分数排序描述。

| Seed | 方法 | 已知误拒 | 候选数 / purity | 未知类覆盖中位数 | 覆盖低于 20% 的未知类数 | Auto-K |
|---:|---|---:|---:|---:|---:|---:|
| 2132 | standard | 5.12% | 1,251 / 75.46% | 20.50% | 18 | 32 |
| 2132 | decoupled | 5.43% | 1,373 / 76.26% | 23.50% | 17 | 33 |
| 2132 | uncertainty-decoupled | 4.42% | 1,227 / 78.40% | 22.00% | 17 | 35 |
| 2133 | standard | 4.40% | 1,313 / 79.89% | 21.50% | 17 | 32 |
| 2133 | decoupled | 6.27% | 1,595 / 76.43% | 27.00% | 13 | 32 |
| 2133 | uncertainty-decoupled | 5.40% | 1,458 / 77.78% | 25.00% | 13 | 33 |
| 2134 | standard | 4.60% | 1,268 / 78.23% | 24.50% | 14 | 32 |
| 2134 | decoupled | 6.15% | 1,555 / 76.27% | 28.50% | 10 | 33 |
| 2134 | uncertainty-decoupled | 5.08% | 1,357 / 77.52% | 25.00% | 11 | 37 |

U 没有稳定降低已知误拒或提高候选纯度；它在两个确认 seed 上比 decoupled 少一些候选污染，但仍低于对应的 standard purity。未知类覆盖的中位数和低覆盖类别数有局部改善，却没有传递成稳定的 NMI/ARI。三个 seed 的 Auto-K 都低估真实新类数 40，U 的 K 分别为 35、33、37，说明候选池数量或几何结构仍不足以让自动聚类恢复完整新类数。

组件审计显示，九个结果的最终 `score` 与 `feature_rejector_score` 一致，当前 discovery 主分数实际由独立 rejection feature 的 rejector 决定；`head_uncertainty` 对未知样本的 AUROC 约为 `0.771–0.809`，但没有进入主分数。由此得到的下一步机制假设是：UA-DKD 只改变分类 logits 的蒸馏，未直接约束下游 rejection representation，因而即使分类侧不确定性有效，也不能稳定改善候选池和聚类。这个判断不是把 head uncertainty 当作已验证算法，而是说明改进方向应先对齐蒸馏信号与拒识表征。

本轮诊断脚本为 [`scripts/audit_ua_dkd_failure_modes.py`](scripts/audit_ua_dkd_failure_modes.py)，机器结果保存在本地 `analysis/team_a_ua_dkd_failure_modes.json`。下一阶段拟先设计一个单因素的 rejection-representation 对照：固定 standard logits-KD、teacher、split、训练预算、拒识器、阈值和 Auto-K，只改变是否将 teacher 分类表征的批内关系传递给 student rejection representation；先做一个 fresh semantic-hard pilot，并预先规定 known accuracy、固定覆盖率 unknown reject、候选 purity 和 Auto-K NMI/ARI 的联合晋级条件。由于已有 seed 2105 曾显示 uncertainty-weighted rejection-feature KD 的固定覆盖率下降，这个新实验必须明确改变的是“表征对齐位置/目标”，不能重复原来的 feature-KD weighting 扫描。

### 2026-11-19：关系型拒识表征蒸馏实现阶段（尚无性能结论）

根据上述诊断，新增了一个明确的 opt-in 训练项 `alpha_rejection_relational_kd`，默认值为 `0`。它使用已有的归一化批内关系损失，但把 teacher 的分类 backbone features 与 student 的独立 rejection features 对齐；它不要求两者逐点复制坐标，也不依赖 teacher rejection head。该项只在已知训练 batch 上计算，teacher 特征 detached，未知标签、mixed pool 和测试标签均不进入损失。

实现前检查了现有 pointwise rejection-feature KD 记录，确认新项不是重复开启旧的 `alpha_rejection_feat_kd` 或重新扫描 MC 权重。代码同时加入独立 rejection 分支的 loss meter 和梯度审计字段，若未启用 rejection branch 会显式报错。默认配置和既有训练路径不变。

实现验证已通过：关系损失有限、student rejection branch 梯度非零、teacher 无梯度；命令行默认值为 0，传入 `--alpha-rejection-relational-kd 0.25` 能正确进入训练配置；聚焦测试 `3 passed`，相关 Python 编译检查和 `git diff --check` 通过。下一步先按 [`docs/team_a_representation/rejection_relational_kd_protocol.md`](docs/team_a_representation/rejection_relational_kd_protocol.md) 做 fresh split smoke，确认完整 runner 的配置唯一差异和训练历史落盘，再决定是否启动正式 pilot。本阶段没有性能结论。

### 2026-11-19：关系型拒识表征蒸馏 smoke4 完成（实现验证，不作为性能证据）

按协议在全新的 semantic-hard CIFAR-100 60/40 seed `2140` 上完成了 control/treatment 配对 smoke。两臂共用同一 teacher、split、学生初始化、数据顺序、训练预算、已有损失、known-validation checkpoint selection、matched mixed discovery pool、拒识器、known-only 95% coverage calibration 和 Auto-K 流程；唯一训练差异为 `alpha_rejection_relational_kd=0` 与固定 pilot 值 `1.0`。训练和 discovery 使用完整 train/validation/matched pool，仅将最终 test 限制为 256 个样本以缩短 smoke 时间，因此本轮不能用于正式性能比较。

实现审计通过。control 的 `rejection_relational_kd` 为 `0.0`、rejection 分支对应梯度范数为 `0.0`；treatment 的关系损失为 `0.012881`、对应梯度范数为 `0.149851`，teacher 特征保持 detached。两臂 known validation accuracy 均为 `0.6400`。runner 报告的配置差异只有蒸馏系数及其派生的 checkpoint/work directory；结果中的 `pool_or_test_labels_used_for_training_or_selection` 为 `false`，rejector 和 calibration 字段也确认测试标签未参与训练或选择。

smoke 的原始检测结果为：control AUROC/AUPR/OSCR `0.700119/0.602255/0.418554`，treatment `0.710845/0.620623/0.437998`；unknown reject 分别为 `0.158879/0.149533`。由于 test 只有 256 个样本，treatment 候选数只有 `23` 且 Auto-K 从 `3` 变为 `15`，聚类指标方差会被极少量候选和自动选 K 放大，不能把这些数值解释成算法收益。该 smoke 只证明新损失能正确进入总损失并更新 rejection 表征，未触发正式 pilot 的性能晋级判断。

结果记录在 `analysis/rejection_relational_kd_s2140_smoke4.json`，运行目录为 `runs/rejection_relational_kd_s2140_smoke4_*`。下一步才考虑使用同一 seed 的完整 test 规模启动 formal pilot；在此之前不扫描系数，也不修改默认配置 `alpha_rejection_relational_kd=0`。

### 2026-11-19：正式 pilot 因关机中止（无性能结论）

在 smoke4 通过并完成代码推送后，启动了 seed `2140` 的 full-test formal pilot，输出标签为 `rejection_relational_kd_s2140_formal`。运行前确认 teacher、control、treatment 和汇总结果目录均不存在，避免覆盖已有 smoke 或旧实验。正式运行使用完整 test 规模和默认训练预算；共享 teacher 已完成并落盘，但 control student 训练约在中途因准备关电脑而手动中止，未完成配对 discovery，也没有可用的 formal 汇总结果。

本次中间 checkpoint、历史和目录不纳入结果比较；下次继续前先按 runner 的完整性检查处理现有目录，确认是否只能从头重跑。该次中止不改变默认配置、不产生性能结论，也不触发阶段晋级判断。

### 2026-11-19：关系型拒识表征蒸馏 seed 2140 formal pilot 完成

在复用已验证完整的 teacher 后，重新完成了 seed `2140` 的 full-test formal pilot。control 与 treatment 共用同一 teacher、semantic-hard CIFAR-100 60/40 split、学生初始化、训练预算、已有损失、known-validation checkpoint selection、feature-rejector、known-only 95% coverage calibration 和 Auto-K 流程；唯一训练差异为 `alpha_rejection_relational_kd=0` 与 `1.0`。两臂均完成 4 个 epoch，测试标签没有进入训练、校准或方法选择。

检测指标和聚类指标分开报告：

| 方法 | AUROC | AUPR | FPR95 | OSCR | known acc | known accept | unknown reject | 候选 purity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| control | 0.774642 | 0.663769 | 0.628500 | 0.581415 | 0.710000 | 0.956333 | 0.204250 | 0.757183 |
| relational KD | 0.790870 | 0.684929 | 0.612500 | 0.606399 | 0.723500 | 0.942000 | 0.274750 | 0.759502 |

相对 control，relational KD 的 AUROC/AUPR/OSCR 分别提高 `0.016228/0.021160/0.024984`，FPR95 下降 `0.016000`，unknown reject 提高 `7.050` 个百分点；known accuracy 提高 `1.350` 个百分点，但 known accept 下降 `1.433` 个百分点。候选池 purity 仅提高 `0.232` 个百分点，候选数从 `1079` 增至 `1447`，两臂候选 unknown recall 均为 `1.0`。

聚类结果为 control 的 `ACC/NMI/ARI=0.266914/0.500963/0.153697`，relational KD 为 `0.255010/0.470694/0.135041`；两臂 Auto-K 均为 `33`，真实新类数为 `40`。因此本 seed 同时呈现检测收益和聚类下降，不能把它解释为已经解决新类发现问题。

机制审计通过：treatment 每个 epoch 的 `rejection_relational_kd` 为 `0.012966/0.008497/0.007688/0.007332`，对应 rejection 分支梯度范数为 `0.154755/0.073382/0.060518/0.054073`；control 对应损失和梯度均为 `0`。配置差异审计只保留蒸馏系数、工作目录、checkpoint 路径和由验证集选择产生的 best epoch/score 差异。

按预注册 pilot 筛查规则，本轮允许进入两个全新 semantic-hard seed 的确认实验：排序指标和候选 purity 均有改善，known accuracy 未下降，unknown reject 未恶化，候选 purity 未出现实质下降。但由于聚类三项均下降，下一阶段必须重点检验“检测收益能否稳定传递到聚类”，不在 seed 2140 上继续调权重或调参，也不修改默认配置 `alpha_rejection_relational_kd=0`。正式结果保存在 `analysis/rejection_relational_kd_s2140_formal.json`，运行目录为 `runs/rejection_relational_kd_s2140_formal_*`。
### 2026-11-19：关系型拒识表征蒸馏 seed 2141 确认实验完成

按预注册确认协议，在全新的 semantic-hard CIFAR-100 60/40 seed `2141` 上完成 control 与 relational KD 配对实验。两臂共用同一 teacher、split、训练预算、已启用损失、known-validation checkpoint selection、matched mixed discovery pool、feature-rejector、known-only 95% coverage calibration 和 Auto-K 流程；唯一预设训练差异仍为 `alpha_rejection_relational_kd=0` 与 `1.0`。训练和 discovery 均完整结束，测试标签未用于训练、校准或方法选择。

检测与聚类结果分开报告：

| 方法 | AUROC | AUPR | OSCR | known acc | known accept | unknown reject | 候选 purity | Cluster ACC | NMI | ARI | Auto-K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| control | 0.801642 | 0.701288 | 0.585018 | 0.684333 | 0.930833 | 0.321750 | 0.756169 | 0.273208 | 0.487051 | 0.159997 | 39 |
| relational KD | 0.791087 | 0.684044 | 0.593145 | 0.687000 | 0.933000 | 0.294500 | 0.745570 | 0.270253 | 0.495870 | 0.149555 | 43 |

相对 control，relational KD 的 AUROC/AUPR 分别下降 `0.010555/0.017244`，OSCR 提高 `0.008127`；known accuracy 提高 `0.267` 个百分点，known accept 提高 `0.217` 个百分点，但 unknown reject 下降 `2.725` 个百分点，候选 purity 下降 `1.060` 个百分点。聚类 ACC/ARI 分别下降 `0.002955/0.010442`，NMI 提高 `0.008819`；Auto-K 从 `39` 变为 `43`，真实新类数为 `40`，绝对误差从 `1` 变为 `3`。因此本 seed 没有显示稳定的端到端收益，局部 OSCR/NMI 改善也没有传递到拒识和聚类整体表现。

机制审计仍然通过：treatment 每个 epoch 的 `rejection_relational_kd` 为 `0.012829/0.008983/0.008376/0.007924`，对应 rejection 分支梯度范数为 `0.131355/0.073777/0.063875/0.056478`；control 对应项为 `0`。配置差异审计保留了蒸馏系数、工作目录、checkpoint 路径及由验证集选择导致的 best score 差异，关系损失确实进入总损失并更新学生 rejection 表征。

本结果只作为确认阶段证据，未据此调参、扫描权重或修改默认值 `alpha_rejection_relational_kd=0`。按照预注册方案，仍完成最后一个新 seed `2142` 的确认实验后再汇总三组结果；若总体仍无一致端到端改善，则冻结该方向并转向候选池污染/Auto-K 偏差的机制改进。正式结果保存在 `analysis/rejection_relational_kd_s2141_confirm.json`，运行目录为 `runs/rejection_relational_kd_s2141_confirm_*`。
### 2026-11-19：关系型拒识表征蒸馏三 seed 确认阶段完成

在 seed `2142` 上完成最后一个预注册确认实验。control 与 relational KD 共用 semantic-hard CIFAR-100 60/40 split、同一配对 teacher、训练预算、已有损失、known-validation checkpoint selection、matched mixed discovery pool、feature-rejector、known-only 95% coverage calibration 和 Auto-K 流程；唯一预设训练差异为 `alpha_rejection_relational_kd=0` 与 `1.0`。三组确认结果的训练历史完整，测试标签均未进入训练、校准或方法选择；每个 treatment epoch 的关系损失和 rejection 分支梯度均为非零。

三 seed 的原始结果及 treatment-control 配对变化如下。检测与聚类指标分开列出，均值和标准差为三个 seed 间的描述性统计：

| 指标 | control 均值 ± SD | relational KD 均值 ± SD | 配对变化（2140 / 2141 / 2142） |
|---|---:|---:|---:|
| AUROC | 0.793554 ± 0.016435 | 0.797367 ± 0.011065 | +0.016228 / -0.010555 / +0.005765 |
| AUPR | 0.695355 ± 0.029077 | 0.699305 ± 0.025671 | +0.021160 / -0.017244 / +0.007935 |
| OSCR | 0.574270 ± 0.015600 | 0.586690 ± 0.023607 | +0.024984 / +0.008127 / +0.004150 |
| known accuracy | 0.684833 ± 0.024920 | 0.694167 ± 0.032854 | +0.013500 / +0.016000 / -0.001500 |
| known accept | 0.942000 ± 0.013042 | 0.942222 ± 0.009335 | -0.014333 / +0.002167 / +0.012833 |
| unknown reject | 0.282833 ± 0.068056 | 0.292000 ± 0.016146 | +0.070500 / -0.027250 / -0.015750 |
| 候选 purity | 0.763956 ± 0.012619 | 0.771302 ± 0.033241 | +0.002320 / -0.010600 / +0.030318 |

| 聚类指标 | control 均值 ± SD | relational KD 均值 ± SD | 配对变化均值 ± SD |
|---|---:|---:|---:|
| Cluster ACC | 0.266945 ± 0.006248 | 0.270012 ± 0.014883 | +0.003067 ± 0.018723 |
| Cluster NMI | 0.488125 ± 0.012336 | 0.483079 ± 0.012593 | -0.005046 ± 0.021880 |
| Cluster ARI | 0.154942 ± 0.004561 | 0.148540 ± 0.013021 | -0.006403 ± 0.014695 |
| Auto-K 绝对误差 | 5.333 ± 3.786 | 6.333 ± 3.055 | +1.000 ± 1.000 |

seed `2142` 的 control/relational 原始结果分别为 `AUROC/AUPR/OSCR=0.804378/0.721009/0.556376` 与 `0.810143/0.728943/0.560527`，unknown reject 为 `0.322500/0.306750`，候选 purity 为 `0.778515/0.808833`，Cluster `ACC/NMI/ARI=0.260712/0.476361/0.151134` 与 `0.284773/0.482674/0.161024`，Auto-K 为 `32/31`（真实新类数为 40）。该 seed 的局部检测和聚类结果较好，但 unknown reject 下降，且前两个 seed 的方向并不一致。

综合三 seed，relational KD 的 OSCR 平均改善，但 AUROC/AUPR、unknown reject、候选 purity 和聚类指标均存在明显的跨划分波动；NMI/ARI 平均没有改善，Auto-K 误差平均增加。确认阶段不满足稳定端到端收益条件，不能晋升为默认方法，也不继续扫描 `alpha_rejection_relational_kd`。机制结论保留：关系损失确实进入总损失、产生 rejection 分支梯度并更新学生；性能结论为：将教师分类几何直接传给 rejection 表征不足以稳定改善新类发现。

正式结果分别保存在 `analysis/rejection_relational_kd_s2140_formal.json`、`analysis/rejection_relational_kd_s2141_confirm.json` 和 `analysis/rejection_relational_kd_s2142_confirm.json`，运行目录为对应的 `runs/rejection_relational_kd_*`。下一阶段转向候选池污染和 Auto-K 偏差的冻结结果审计，先寻找不依赖测试标签的方法改进点，再设计新的单因素实验。
### 2026-11-19：关系型蒸馏后的 oracle-K 失败模式审计

为区分“自动 K 选择错误”和“候选/表征本身不足”，对已冻结的三组 relational-KD 配对结果做只读分解。该审计不重训、不改阈值、不使用测试标签选择方法；测试标签只用于完成后的 oracle-K 与未知子集指标描述。

relational KD 的 candidate unknown recall 在三个 seed 的两臂均为 `1.0`，因此它没有通过提高未知覆盖解决聚类问题。固定真实 `K=40` 的全体未知 oracle 聚类相对 control 的 ACC/NMI/ARI 变化为：seed `2140` `-0.012500/-0.014501/-0.016242`，seed `2141` `+0.014500/+0.006999/+0.002376`，seed `2142` `+0.006250/+0.001271/+0.003884`，均值为 `+0.002750/-0.002077/-0.003327`。candidate unknown oracle NMI/ARI 的三 seed 平均变化为 `-0.010786/-0.004033`，unknown-only NMI/ARI 平均变化为 `-0.003777/-0.006421`。

这说明当前瓶颈不只是 silhouette Auto-K：即使给定真实类别数，relational KD 也没有稳定改善未知样本的几何分离。Auto-K 误差增加是结果之一，但不是唯一根因。下一阶段不再围绕 K 准则或 relational KD 系数重复扫描，而是重新设计“哪些教师关系应该传给 rejection 表征”的机制。

基于三 seed 中关系 KD 对边界和语义相近样本可能过度施加几何约束的风险，下一候选假设是“置信度门控的关系蒸馏”：仅在教师对已知训练样本具有较高分类置信度时传递分类几何，降低教师边界样本把 rejection 表征拉向已知类结构的影响。该方向只使用训练批中的教师 logits/不确定性，不使用未知标签；先实现为独立 opt-in 项并做有限性、梯度和门控覆盖率单元测试，再在新的 semantic-hard split 上做一次 paired pilot。若门控 pilot 不能同时改善 rejection/聚类中的至少一个端到端指标，立即停止该变体，不继续扫描门控比例。
### 2026-11-19：置信度门控关系蒸馏实现与 smoke 验证

在三 seed relational-KD 确认阶段结束后，新增默认关闭的 `alpha_rejection_confidence_relational_kd`。该项从教师训练批 logits 计算 detached max-softmax confidence，按固定 `rejection_relational_kd_drop_quantile=0.25` 排除最低置信度的 25% 样本，只在保留样本的教师分类特征与学生 rejection 特征之间计算已有的归一化批内关系损失。若门控后少于两个样本，保留 confidence 最高的两个样本，以保证损失有限。低置信度样本仍参与原有 CE、KD、拒识 CE 和其他损失；未知标签、mixed discovery pool、测试标签、阈值和聚类均不进入门控。

实现验证包括：命令行参数解析、Python 编译、门控损失有限性、学生梯度、教师无梯度、相同 confidence 时的最小样本保护和非法分位数检查。完整测试套件为 `366 passed, 1 warning`。一轮小规模真实 `fit_student` smoke 使用 seed `2142` 的已有 teacher、128 个训练样本和 1 个 epoch，仅用于接线验证；结果为门控覆盖率 `0.75`、门控关系损失 `0.009672`、对应 rejection 分支梯度范数 `0.123124`，未门控旧 relational 项为 `0`。该 smoke 没有 discovery/test 性能含义，不进入正式结果汇总。

正式协议见 `docs/team_a_representation/confidence_gated_relational_kd_protocol.md`。下一步如果继续，只在新的 semantic-hard split 上按协议做一次 paired pilot；不扫描门控比例、不修改默认配置，也不把 smoke 结果解释为算法收益。
### 2026-11-19：置信度门控关系蒸馏 seed 2143 pilot 完成

在新的 semantic-hard CIFAR-100 60/40 split `2143` 上完成 confidence-gated relational KD paired pilot。control 与 treatment 共用 split-matched teacher、学生初始化、训练预算、已有损失、known-validation checkpoint selection、feature-rejector、known-only 95% calibration 和 Auto-K；唯一训练差异为 `alpha_rejection_confidence_relational_kd=0` 与 `1.0`，固定排除每个训练批中最低置信度的 25% 样本。旧的未门控 `alpha_rejection_relational_kd` 在两臂均为 `0`。

| 方法 | AUROC | AUPR | FPR95 | OSCR | known acc | known accept | unknown reject | 候选 purity | Cluster ACC | NMI | ARI | Auto-K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| control | 0.807478 | 0.710145 | 0.571833 | 0.597396 | 0.693833 | 0.956167 | 0.249750 | 0.791601 | 0.280507 | 0.504286 | 0.168664 | 34 |
| confidence-gated | 0.807574 | 0.714467 | 0.573167 | 0.592472 | 0.690333 | 0.950833 | 0.282500 | 0.792982 | 0.270877 | 0.497496 | 0.152804 | 35 |

相对 control，confidence-gated treatment 的 AUROC/AUPR 为 `+0.000096/+0.004322`，unknown reject 提高 `3.275` 个百分点，候选 purity 提高 `0.138` 个百分点，Auto-K 绝对误差从 `6` 降至 `5`；但 FPR95 上升 `0.133` 个百分点，OSCR 下降 `0.492` 个百分点，known accuracy 下降 `0.350` 个百分点，Cluster ACC/NMI/ARI 分别下降 `0.009630/0.006790/0.015860`。固定真实 K 的全体未知 oracle NMI/ARI 也从 `0.451471/0.198271` 降至 `0.446202/0.187632`，说明当前 pilot 的下游收益只体现在候选 purity 和 K 误差，尚未改善未知表征几何。

机制审计通过：treatment 四个 epoch 的门控覆盖率均为 `0.75`，门控关系损失为 `0.013858/0.009116/0.008381/0.008124`，对应 rejection 分支梯度范数为 `0.163788/0.081591/0.069799/0.064665`；control 的门控损失和梯度均为 `0`。配置差异中除门控系数、工作目录、checkpoint 路径及验证集 best score 外没有其他训练差异，测试标签未用于训练、校准或选择。

该 pilot 的结果混合，不能作为性能结论。按预注册筛查条件，它因 AUROC 和候选 purity/Auto-K 方向改善且 known accuracy、unknown reject、候选 purity 未超过限制，允许进入两个全新 seed 的确认实验；不扫描 25% 门控比例、不修改默认配置，确认阶段若聚类或排序收益不能稳定复现则冻结该变体。结果见 `analysis/confidence_gated_relational_kd_s2143_pilot.json`，运行目录为 `runs/confidence_gated_relational_kd_s2143_pilot_*`。

### 2026-11-19：置信度门控关系蒸馏两 seed 确认与三 seed 汇总

按 pilot 预注册规则，在全新 semantic-hard CIFAR-100 60/40 split `2144`、`2145` 上各完成一次完整 paired confirmation。两组均使用 split-matched teacher、同一训练/评测协议、固定 `alpha_rejection_confidence_relational_kd=1.0` 和最低置信度剔除比例 `0.25`；control 该项为 `0`，旧的未门控关系项两臂均为 `0`。known-validation accuracy 选 checkpoint，feature-rejector 以独立 known-only calibration 子集校准到 95% known coverage，Auto-K 使用相同流程。两个 runner 均通过完整性检查；训练配置差异仅有蒸馏系数、运行/检查点路径及由此产生的 best validation score。未知测试标签没有用于训练、阈值校准、checkpoint 选择或参数调整；标签仅用于各臂完成后的最终检测/聚类评价，以及按预注册规则决定是否推进和是否冻结该变体。

| Seed | 方法 | AUROC | AUPR | FPR95 | OSCR | Known acc | Known accept | Unknown reject | 候选 purity | Cluster ACC | NMI | ARI | Oracle-K NMI/ARI | Auto-K (绝对误差) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2143 | control | 0.807478 | 0.710145 | 0.571833 | 0.597396 | 0.693833 | 0.956167 | 0.249750 | 0.791601 | 0.280507 | 0.504286 | 0.168664 | 0.451471/0.198271 | 34 (6) |
| 2143 | confidence-gated | 0.807574 | 0.714467 | 0.573167 | 0.592472 | 0.690333 | 0.950833 | 0.282500 | 0.792982 | 0.270877 | 0.497496 | 0.152804 | 0.446201/0.187632 | 35 (5) |
| 2144 | control | 0.790444 | 0.688747 | 0.626500 | 0.593317 | 0.709333 | 0.951000 | 0.236000 | 0.762520 | 0.267367 | 0.504947 | 0.171529 | 0.457072/0.218476 | 31 (9) |
| 2144 | confidence-gated | 0.783890 | 0.676173 | 0.625833 | 0.588224 | 0.703833 | 0.948500 | 0.226750 | 0.745888 | 0.265625 | 0.504225 | 0.165091 | 0.458554/0.216343 | 32 (8) |
| 2145 | control | 0.787765 | 0.693200 | 0.619667 | 0.567499 | 0.674833 | 0.957167 | 0.249500 | 0.795219 | 0.315538 | 0.525286 | 0.202602 | 0.466936/0.219734 | 32 (8) |
| 2145 | confidence-gated | 0.787885 | 0.693498 | 0.639500 | 0.564798 | 0.674167 | 0.948167 | 0.275250 | 0.779745 | 0.296034 | 0.514967 | 0.183869 | 0.460690/0.218504 | 38 (2) |

下表是 treatment-control 的逐 seed 配对差，末列为三个 split 的差值均值及样本标准差（`mean ± SD`）。因此它反映的是这些类别划分上的描述性复核，不应解释成独立同分布重复的显著性检验。

| 指标差 | Seed 2143 | Seed 2144 | Seed 2145 | 配对差均值 ± SD |
|---|---:|---:|---:|---:|
| AUROC | +0.000096 | -0.006554 | +0.000121 | -0.002112 ± 0.003847 |
| AUPR | +0.004322 | -0.012574 | +0.000298 | -0.002651 ± 0.008826 |
| FPR95 (越低越好) | +0.001333 | -0.000667 | +0.019833 | +0.006833 ± 0.011303 |
| OSCR | -0.004924 | -0.005092 | -0.002701 | -0.004239 ± 0.001334 |
| Known accuracy | -0.003500 | -0.005500 | -0.000667 | -0.003222 ± 0.002429 |
| Known acceptance | -0.005333 | -0.002500 | -0.009000 | -0.005611 ± 0.003259 |
| Unknown rejection | +0.032750 | -0.009250 | +0.025750 | +0.016417 ± 0.022502 |
| Candidate purity | +0.001382 | -0.016632 | -0.015474 | -0.010241 ± 0.010083 |
| Cluster ACC | -0.009630 | -0.001742 | -0.019504 | -0.010292 ± 0.008900 |
| Cluster NMI | -0.006790 | -0.000721 | -0.010319 | -0.005944 ± 0.004855 |
| Cluster ARI | -0.015860 | -0.006438 | -0.018733 | -0.013677 ± 0.006432 |
| Oracle-K NMI | -0.005270 | +0.001482 | -0.006245 | -0.003345 ± 0.004208 |
| Oracle-K ARI | -0.010639 | -0.002133 | -0.001231 | -0.004668 ± 0.005191 |
| Auto-K absolute error | -1 | -1 | -6 | -2.667 ± 2.887 |

候选未知召回三 seed 的两臂均为 `1.0`。机制审计中，门控覆盖率三个 seed、每个 epoch 均严格为 `0.75`；2144 treatment 的逐 epoch 关系损失为 `0.012159/0.007676/0.006946/0.006381`，rejection 梯度范数为 `0.145017/0.075825/0.062595/0.054813`；2145 对应为 `0.013048/0.008298/0.007418/0.006928` 和 `0.144742/0.077049/0.063171/0.055067`。2143 的数值见上节。两组 control 的门控关系损失和梯度均为零，证实处理变量实际接入训练目标。

综合判断：三组中 OSCR、known accuracy、Cluster ACC/NMI/ARI 均为负向变化；FPR95 平均恶化 `0.006833`，候选 purity 平均下降 `0.010241`。unknown rejection 平均提高 `0.016417`，Auto-K 误差平均减少 `2.667`，但两项的逐 seed 变化不一致，且 oracle-K NMI/ARI 均值也下降。蒸馏机制确实有效执行，却没有转化为稳定的新类发现收益。按预注册失败条件，冻结 confidence-gated relational KD，不再扫描比例或系数；`alpha_rejection_confidence_relational_kd` 和旧 `alpha_rejection_relational_kd` 均保持默认关闭。原始完整 JSON 和运行产物保留在本地 `analysis/confidence_gated_relational_kd_s214{3,4,5}_*` 与对应 `runs/` 目录；三份 split 定义随本次记录纳入版本控制。

### 2026-11-19：confidence-gated 三 seed 冻结输出的类别错误诊断

为确定候选 purity 下降是否来自少数固定类别，对 seed `2143/2144/2145` 的冻结 `discovery_detail.json` 和已知验证阈值做逐类别回顾性统计；不重训、不改阈值、不改变方法选择。未知类标签只用于最终测试结果的分组说明。control 到 treatment 的未知类平均 false-accept 率变化分别为 `-3.275/+0.925/-2.575` 个百分点，与总体 unknown rejection 的变化相反，说明方向仍跨 split 不一致。各 split 内 40 个未知类的 false-accept 变化标准差为 `0.0918/0.0763/0.0752`，单类变化分散；常见的误拒升高类也未形成稳定的同一组。known-class accept 的最大下降在 seed `2143` 出现在 raw class `71`（`-9 pp`），seed `2144` 为 class `59`（`-11 pp`），seed `2145` 为 class `35`（`-10 pp`），不是同一类别驱动总体差异。

该诊断没有支持利用测试类别构造类定向 loss 或阈值规则，也不能证明类别条件错误不存在。它只说明当前 confidence gate 对已知/未知类别的影响有明显 split 异质性，不足以据此设计一个稳健的类别特定补丁。脚本为已有的 [`scripts/analyze_classwise_open_errors.py`](scripts/analyze_classwise_open_errors.py)，本地结果为 `analysis/classwise_confidence_gated_s2143.json`、`s2144.json`、`s2145.json`。下一阶段若继续，应先只用 known train/validation 输出检验类别条件置信度或错误风险信号是否跨 split 稳定，再决定是否提出新的、独立预注册训练机制；不在这些测试类结果上做规则或参数选择。

### 2026-11-19：known-validation 类别分数尺度跨 split 稳定性审计

为落实上一节提出的 known-only 检查，本轮只读取 confidence-gated 三 seed 的冻结 `feature_rejector_scores.npz`、logits、已知校准子集协议和全局阈值；不重训、不改模型、不重新拟合阈值，也不读取 mixed pool/test 标签。审计脚本 [`scripts/audit_known_validation_classwise_scale.py`](scripts/audit_known_validation_classwise_scale.py) 同时修正并核对了导出 `source_index` 与 `bundle.calibration` 的底层 CIFAR 索引，六个 run 均完成对齐；脚本编译检查和真实运行均通过。

单个 run 中，全局 known acceptance 为 `94.90%–94.92%`，但按预测已知类统计的 q95 标准差为 `1.69–2.22`，q95 极差为约 `8.82–12.38`，说明全局阈值下确实存在类别间分数尺度差异。该现象本身不能证明类别条件阈值有效，因此进一步比较相同 raw CIFAR 类别在不同 semantic-hard split 的 q95 排名稳定性。control 的三个 seed 对之间 Spearman 相关为 `0.037/-0.176/-0.319`；gated 为 `-0.088/0.077/0.052`，均值接近零且没有稳定正方向。各 pair 的 q95 平均绝对差为 `1.97–2.47`。完整机器结果和表格见 [`analysis/known_validation_classwise_scale_confidence_gated.json`](analysis/known_validation_classwise_scale_confidence_gated.json) 与 [`analysis/known_validation_classwise_scale_confidence_gated.md`](analysis/known_validation_classwise_scale_confidence_gated.md)，后两项为本地 `.gitignore` 忽略产物。

综合既有 seed 2061–2063 的 OOB known coverage 审计、seed 2054/2055 的工作点权衡，以及本轮跨 split 排名不稳定证据，当前类别条件 q95、预测类归一化和类别特定阈值都缺少可迁移依据。停止该方向，不启动重复的阈值扫描或训练实验；默认仍使用全局 known-validation 阈值。当前结果只能说明存在 split-specific 的尺度异质性，不能把它解释为稳定的类别偏差，也不能据此设计类别定向 loss。后续若继续优化，应回到能够在 known-only 协议下定义、并在全新配对 split 上直接验证的 rejection representation 或不确定性机制。

### 2026-11-19：下一阶段候选机制筛选（仅代码/实验记录审计）

在选择新训练方向前，检索现有日志与代码：普通及 confidence-gated rejection relational KD、双视图标量一致性、pairwise rank consistency、superclass-aware rejection SupCon、structure representation、VOS/inter-class virtual outlier、外部 Outlier Exposure、NNPU 和候选门控均已有实现或明确结果，不再以更换系数/名称重复启动。当前明确的 rejection 主线仍是 shared-backbone independent rejection representation；已知验证类别分数尺度也没有跨 split 稳定次序，因此暂不设计类别特定阈值或类别权重。

筛选出的新候选是 **episode-conditioned pseudo-novel rejection**：只用 CIFAR-100 已知训练类别标签构造 episode，在每个 episode 内将一部分类别从 rejection support 集排除，仅把这些类别的训练图像作为该 episode 的 pseudo-novel query；其余类别构成 known support。它与 VOS 的特征空间合成及 mixed-pool 伪标签门控不同，目标是直接测试 rejection 表征能否迁移到“当前 support 未覆盖、但语义相近”的类别。此处仅是待审假设，不是已经实现或验证的方法。

训练前必须先解决一个关键正确性问题：不能在同一 episode 把 pseudo-novel query 同时作为普通 known rejection CE 正样本，否则监督自相矛盾；也不能因此丢弃 CIFAR 训练集的分类监督。实现应将 episode 标签/损失限制在 rejection 分支的 episode objective，分类主干仍使用标准训练标签，未知真实类别标签和 test/mixed-pool 标签完全不进入 episode 构造。先用小型合成 batch 验证 support/query 类别互斥、episode 重采样可复现、query 只作用于 rejection 项、known 分类 CE 不变及 finite/nonzero 梯度；再用 known-only 留出类别验证跨 episode 的风险排序和已知覆盖，不满足预注册门槛则不进入 GPU paired pilot。任何 pilot 均需在新的 semantic-hard split 上与当前 shared-backbone 主线单因素配对，并以 known-validation checkpoint/全局 95% coverage calibration 处理；test labels 只在流程完成后用于完整检测与聚类指标。

### 2026-11-20：episode-conditioned pseudo-novel rejection 实现与 smoke 验证

今天开始执行上一节筛选出的新机制，但只完成实现级验证，没有启动正式 CIFAR 训练。新增默认关闭的 `--alpha-rejection-episode-pseudonovel`，固定支持 `--rejection-episode-holdout-fraction` 和 `--rejection-episode-uncertainty-weight`。每个 known training batch 内按已知标签随机留出完整类别作为 episode query；主分类 CE、logits KD 和分类表征仍使用原标签，只有 rejection 分支将留出类别视为相对当前 support 的 pseudo-novel。query 行被排除出 rejection known CE，并接收 uniform rejection logits 与 uncertainty=1 目标；support 行保留普通 rejection CE/uncertainty calibration。这避免同一训练样本同时接收 known 与 pseudo-novel rejection 标签。

代码审计确认该 loss 不读取 raw unknown、mixed-pool 或 test 标签，且通过总损失进入 rejection branch。新增 [`docs/team_a_representation/episode_pseudonovel_rejection_protocol.md`](docs/team_a_representation/episode_pseudonovel_rejection_protocol.md) 固定了机制、标签隔离、正式 paired screening 和停止条件。新增单测覆盖完整类别留出、query-only 梯度、非法比例和 one-epoch 训练接线；结果为 `4 passed`（episode 相关测试）。针对训练入口的相关回归筛选为 `85 passed, 1 warning`，`train_student --help` 已显示三个新参数，Python 编译检查通过。

当前没有 AUROC、未知拒识率、候选纯度或聚类性能结论；默认配置和已有实验均未改变。下一步应先运行完整测试套件，并检查一个真实训练配置的保存 history/config 是否正确记录 episode 字段；只有这些检查通过，才在全新 semantic-hard split 上做预先固定的 paired smoke，随后再决定是否进入正式 screening。

随后审计发现，初版实现用全局 PyTorch RNG 选择 episode 留出类别；这会消耗数据增强或 dropout 共享的随机流，破坏后续 paired control/treatment 的单因素条件。已改为可选独立 CPU generator，并在 `train_student` 中按 `seed + 1000003 * epoch` 固定每轮 episode 抽样；默认关闭时不创建该 generator，历史路径不变。新增 generator 可复现性测试，episode 相关筛选为 `19 passed`，编译检查和 `git diff --check` 通过。该修复仍未产生任务指标，下一步先在修复后的实现上重跑隔离 toy smoke，再运行完整测试并提交推送。

在进入 semantic-hard screening 前，固定 treatment 系数为 `alpha_rejection_episode_pseudonovel=0.1`，holdout fraction 保持 `0.25`、uncertainty weight 保持 `1.0`，不根据 toy smoke 调参。新增 `scripts/run_episode_pseudonovel_pair.py`：生成新 seed 的 semantic-hard 60/40 split，复用同一 teacher，拒绝覆盖已有输出，审计 control/treatment 仅有 episode 系数差异，并将 discovery 的 `open_val_ratio` 显式设为 `0.0`，确保 checkpoint/95% coverage calibration 只依赖 known validation。下一步先以新 seed 做低预算 paired smoke，检查配置和流程；smoke 不作为算法效果结论。

第一次 smoke 在 teacher 完成后于 student 数据构建阶段被现有 matched-pool 参数校验阻止：`limit_discovery=256` 与源配置 `matched_pool_size=5400` 不兼容，未进入学生训练，也未产生任务指标。该失败说明 runner 的低预算参数需要同步缩小 matched pool；已修复为在 smoke 中将两臂共同的 `matched_pool_size` 设为 `256`、`limit_discovery=0`，不改变正式协议逻辑。原失败目录保留且不覆盖，重试使用新 tag。

重试 smoke 使用 seed `2150`、共同 teacher、1 epoch、训练/验证/测试/匹配发现池规模 `256/128/256/256`，control 的 episode 系数为 `0`，treatment 为预先固定的 `0.1`。两臂配置核对通过，训练和 discovery 均完成，报告确认 `threshold_policy=known_val_known_coverage`、`target_known_coverage=0.95`、`test_labels_used_for_training_or_calibration=false`、`hard_labels_used=false`。treatment 训练 history 中 episode loss 为 `4.7365`、留出比例 `0.2617`、episode rejection 梯度范数 `0.1917`，说明新损失真实进入优化。低预算测试结果 control/treatment 的 AUROC 为 `0.4959/0.4817`，AUPR 为 `0.4127/0.4014`，未知拒识率均为 `6.06%`，已知接受率为 `96.82%/95.54%`；1 epoch、256 个测试样本且跳过聚类，结果仅作流程 smoke，不能作为方法收益或劣势结论。runner 同步修正了已知准确率字段，下一步再运行完整测试并提交这阶段 runner、日志和 split 记录。

正式 screening 前再次检查 runner：源 discovery 配置的 `skip_clustering=true` 只适合早期 smoke，若原样沿用会漏掉聚类结果。已将 runner 固定为 `skip_clustering=false`、`cluster_k=auto`，并在结果读取时拒绝聚类被跳过、拒绝非 known-validation 阈值和任何 test/mixed-pool hard label 使用。seed 2150 的历史 smoke 不重跑；下一次正式 screening 将按该修正版 runner 执行。

### 2026-11-20：episode-conditioned pseudo-novel rejection seed 2151 正式 screening 完成

按修正版正式协议，在新的 semantic-hard CIFAR-100 60/40 split `2151` 上完成 control 与 treatment 的完整配对实验。两臂共用同一 teacher、split、学生初始化、训练预算、已有损失、known-validation checkpoint selection、matched mixed discovery pool、feature-rejector、known-only 95% coverage calibration 和 Auto-K；唯一预设训练差异为 `alpha_rejection_episode_pseudonovel=0` 与 `0.1`。`holdout_fraction=0.25`、episode uncertainty weight `1.0` 固定不变，`open_val_ratio=0.0`，聚类强制开启且使用 `cluster_k=auto`。测试标签没有用于训练、checkpoint 选择、阈值校准或参数选择，仅用于流程完成后的最终检测和聚类评价。

| 方法 | AUROC | AUPR | FPR95 | OSCR | Known acc | Known accept | Unknown reject | Cluster ACC | NMI | ARI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| control | 0.788320 | 0.677180 | 0.612333 | 0.581533 | 0.695333 | 0.937667 | 0.277000 | 0.269906 | 0.502959 | 0.158946 |
| episode pseudo-novel | 0.774224 | 0.662766 | 0.655000 | 0.581582 | 0.703333 | 0.945500 | 0.240250 | 0.239907 | 0.476790 | 0.126787 |

相对 control，treatment 的 AUROC/AUPR 分别下降 `0.014096/0.014414`，FPR95 上升 `0.042667`，OSCR 仅提高 `0.000049`；known accuracy 提高 `0.800` 个百分点、known accept 提高 `0.783` 个百分点，但 unknown reject 下降 `3.675` 个百分点。聚类 ACC/NMI/ARI 分别下降 `0.030`、`0.026` 和 `0.032`。因此该 seed 没有显示检测或新类发现收益，已知分类准确率的改善也伴随明显的未知拒识和聚类退化，不能作为方法改进。

机制审计通过：control 四个 epoch 的 episode loss、留出比例和 episode rejection 梯度均为 `0`；treatment 的 episode loss 为 `5.951904/6.581804/6.733679/6.840358`，留出比例为 `0.261065/0.263194/0.260926/0.260463`，对应 rejection 分支梯度范数为 `1.938851/2.402320/2.499891/2.576594`。这证明 pseudo-novel loss 进入总损失并产生有效梯度；它没有改变主分类标签，也没有读取未知测试标签。完整原始报告保存在本地 `analysis/episode_pseudonovel_screening_s2151.json`，训练与 discovery 产物在对应的 `runs/episode_pseudonovel_screening_s2151_*` 目录中；这些运行产物按仓库规则被忽略，split 定义纳入版本控制。

按预先固定的筛选条件，本 pilot 因排序指标和聚类指标均未改善，冻结 episode-conditioned pseudo-novel rejection，不启动 `2152/2153` 确认实验，不扫描系数、留出比例或 uncertainty weight，也不修改默认关闭配置。下一阶段转向新的、已知标签可定义且不重复 relational KD/类别阈值方向的机制假设；先做代码和协议审计，再决定是否值得启动新的单因素实验。

### 2026-11-20：拒识梯度冲突投影机制实现与验证

在冻结 episode-conditioned pseudo-novel rejection 后，针对当前独立 rejection 分支中“已知支持目标”和开放集辅助目标可能产生反向梯度”的具体训练问题，设计了新的 opt-in 梯度路由机制 `rejection_gradient_conflict_mode=project_auxiliary`。该机制不是新的不确定性信号，也不改变教师不确定性、学生不确定性头、分类熵或最终拒识分数；它只在独立 rejection 分支的参数上处理两个已加权目标组的梯度。

其中 `g_known` 包含已知不确定性、rejection known CE、rejection SupCon/ superclass SupCon、center、decorrelation 和 variance-floor；`g_aux` 包含 episode/拒识 KD、关系 KD、rejection discovery margin/separation/kNN/PU/boundary、uncertainty 辅助项、outlier rejection 和 VOS rejection 等开放集辅助项。若 `g_known·g_aux<0`，按

```text
g_aux' = g_aux - (g_known·g_aux / (||g_known||² + eps)) g_known
```

将辅助梯度投影到不再与已知目标冲突的半空间；无冲突或已知梯度为零时保持原梯度。默认模式仍为 `off`，且只有配置独立 rejection encoder 时允许启用。训练 history 新增模式、冲突批次比例和被移除的辅助梯度比例，便于确认机制真实执行。

本阶段只做实现与正确性验证，没有产生任务性能结论。新增单元测试覆盖冲突投影、非冲突保持、禁用损失无梯度处理和真实 one-batch independent rejection training 接线；完整测试套件为 `375 passed, 1 warning`，Python 编译检查和 `git diff --check` 均通过。低预算 smoke 已确认 checkpoint 可保存、history 字段正常记录，并观察到非零冲突率和投影比例；该 smoke 的低预算 detection 数值不进入方法比较。

正式实验协议见 `docs/team_a_representation/rejection_gradient_conflict_protocol.md`。下一阶段只在新的 semantic-hard CIFAR-100 60/40 split（建议 seed `2152`）上做一次 paired screening：control 为 `off`，treatment 为 `project_auxiliary`，两臂关闭 episode pseudo-novel，其他训练、校准、检测和聚类流程完全一致。正式运行前必须重新审计 teacher、student 初始化、配置差异和标签隔离；若 detection 与 clustering 没有同时出现预设的正向证据，则冻结该机制，不扫描投影系数或冲突阈值。

### 2026-11-20：拒识梯度冲突投影 paired smoke 完成

为验证正式 runner 的完整接线，在新 semantic-hard split `2152` 上运行了 1 epoch、训练/验证/测试/匹配 discovery pool 为 `256/128/256/256` 的 paired smoke。runner 为 [`scripts/run_rejection_gradient_conflict_pair.py`](scripts/run_rejection_gradient_conflict_pair.py)，先通过 `--preflight-only` 审计了 materialized training config；control/treatment 唯一训练差异为 `rejection_gradient_conflict_mode=off/project_auxiliary`，两臂均使用独立 rejection encoder，episode pseudo-novel 系数均为 `0`。输出目录拒绝覆盖，teacher、student 和 discovery 分别使用同一 split、同一 seed 和同一 teacher。

流程完整执行了训练、known-validation checkpoint selection、known-only 95% coverage calibration、feature-rejector 和 Auto-K 聚类。两臂 discovery report 均为 `threshold_policy=known_val_known_coverage`、target coverage `0.95`、`hard_labels_used=false`、`test_labels_used_for_training_or_calibration=false`，聚类没有被跳过。treatment history 记录 `rejection_gradient_conflict_rate=0.25`、`rejection_gradient_conflict_projection_fraction=0.008368`，control 的模式为 `off`；这证明路由在真实训练链路中触发并被保存。

smoke 的 control/treatment 检测 AUROC 为 `0.607734/0.609217`，AUPR 为 `0.548852/0.570770`，unknown reject 为 `10.526%/17.544%`；但 1 epoch 小样本 known accuracy 仅约 `0.704%`，Cluster ACC/NMI/ARI 为 `0.200000/0.415624/0.009664` 对 `0.137931/0.413865/-0.042880`。这些数值只用于确认流程和产物，不具备方法比较意义，也不据此启动确认实验。正式 screening 仍需使用完整预算；本阶段已新增 runner 和 seed 2152 split，待提交推送。

### 2026-11-20：拒识梯度冲突投影 seed 2152 正式 screening 完成

按正式协议在 semantic-hard CIFAR-100 60/40 split `2152` 上完成完整预算 paired screening。两臂共用同一 split-matched teacher、学生初始化、4 epoch 训练预算、mixed discovery pool、known-validation checkpoint selection、feature-rejector、known-only 95% coverage calibration 和 Auto-K；唯一训练差异为 `rejection_gradient_conflict_mode=off` 与 `project_auxiliary`。两臂均关闭 episode pseudo-novel rejection，配置审计没有发现额外 loss 系数差异。两份 discovery report 均确认 `threshold_policy=known_val_known_coverage`、target `0.95`、`hard_labels_used=false`、`test_labels_used_for_training_or_calibration=false`，聚类均已执行。

| 指标 | control | project_auxiliary | treatment-control |
|---|---:|---:|---:|
| AUROC | 0.774804 | 0.781140 | +0.006336 |
| AUPR | 0.664592 | 0.668892 | +0.004299 |
| FPR95 | 0.642000 | 0.631833 | -0.010167 |
| OSCR | 0.578220 | 0.572823 | -0.005396 |
| Known accuracy | 0.697500 | 0.685500 | -1.200 pp |
| Known acceptance | 0.940667 | 0.953000 | +1.233 pp |
| Unknown rejection | 0.242500 | 0.210250 | -3.225 pp |
| Candidate purity | 0.731523 | 0.748887 | +1.736 pp |
| Candidate unknown recall | 1.000000 | 1.000000 | 0.000 pp |
| Auto-K (absolute error) | 9 | 8 | -1 |
| Cluster ACC | 0.255656 | 0.307213 | +0.051557 |
| Cluster NMI | 0.502476 | 0.522902 | +0.020426 |
| Cluster ARI | 0.175486 | 0.206756 | +0.031270 |

检测与聚类分开看：路由改善了 AUROC/AUPR/FPR95 和三项聚类指标，候选 purity 也提高；但 OSCR、95% known coverage 下 unknown rejection 和 known accuracy 下降，接受后 known accuracy 也从 `0.714210` 降至 `0.700000`。因此它没有形成完整的开放集检测收益，不能把聚类改善解释为整体方法改进。

机制审计通过：control 四轮的冲突率和投影比例均为 `0`；treatment 每轮冲突率为 `0.36/0.33/0.32/0.31`，投影比例约为 `0.03/0.02/0.02/0.02`。这说明投影确实只在部分冲突批次触发，并没有把所有 auxiliary gradient 默认削弱。该结果是单一 semantic-hard split 上的描述性证据；因 fixed-coverage unknown rejection 和 known utility 同时退化，按协议冻结 `project_auxiliary`，不启动确认 seed，不扫描投影系数、冲突阈值或损失权重，也不修改默认 `off`。正式机器结果见 `analysis/rejection_gradient_conflict_formal_s2152.json`，训练与 discovery 产物保留在对应 `runs/rejection_gradient_conflict_formal_s2152_*` 目录。

随后做了只读的分数与校准归因，不重训、不改阈值、不使用测试标签选择方法。treatment 的 known-validation calibrated threshold 从 `4.946689` 提高到 `5.225995`，验证集实际 known acceptance 两臂均为 `94.9106%`，说明阈值校准流程本身一致；treatment 测试 known/unknown 分数均值分别为 `-1.2395/2.8071`，control 为 `-1.4267/2.7682`，均值间隔由 `4.1949` 变为 `4.0466`。因此 unknown rejection 下降不是报告字段错误或 test-driven 阈值，而是路由后 rejection 分数分布和 known-only 校准工作点的真实 trade-off。与此同时候选数从 `1326` 降至 `1123`、purity 从 `73.152%` 升至 `74.889%`、Auto-K 绝对误差从 `9` 降至 `8`，解释了聚类指标改善：当前路由更偏向保守、纯度更高的候选池，但牺牲未知实例覆盖。下一阶段若继续，只研究能把候选纯度和未知覆盖分开的结构性机制；不在当前 split 上继续调 projection 参数。
## 2026-11-20：分量级拒识梯度路由实现审计与 smoke

今天继续围绕前一阶段的结构性问题推进。`project_auxiliary` 把所有拒识辅助损失先求和再投影，可能让不同分量之间的抵消掩盖真实冲突；因此实现了新的 opt-in 模式 `project_auxiliary_componentwise`，对每个非零权重且确实有 autograd 路径的加权辅助项分别计算梯度、相对同一个 known-support 梯度独立投影，最后再求和。已启用项数量和每项冲突率/投影比例分别记录。默认 `off` 和已冻结的 `project_auxiliary` 路径保留，教师、拒识分数、校准、聚类和标签使用规则均未改变。

实现审计中发现 CLI 参数最初只接到了 `train_teacher`，无法被实际的 `train_student` 命令解析，已补齐并增加命令行回归测试。另确认新模式的辅助项分组与旧聚合模式完全一致；拒识 consistency 项继续留在普通残差损失路径中，避免把“改变分组”和“改变路由顺序”混在同一实验里。

正确性验证通过：核心测试 `319 passed, 1 warning`，全量测试 `378 passed, 1 warning`，Python 编译和 `git diff --check` 通过。seed 2153 的 CIFAR-100 semantic-hard 60/40 划分已生成，preflight 确认 control/treatment 唯一物质差异为 `off` 与 `project_auxiliary_componentwise`，输出目录采用拒绝覆盖策略。

随后完成一轮低预算 paired smoke（两臂共用 seed-matched teacher、split、配置、1 epoch、训练/验证/测试/发现样本上限；固定 known-validation 95% coverage 校准；未知标签只在最终评价使用）。control 和 treatment 的训练、已知校准、Auto-K 与聚类链路均完成。treatment 的逐批诊断显示平均启用辅助分量数 `2.0`：`outlier_margin` 冲突率 `1.0`、平均投影比例 `0.01211`，`uncertainty_pu` 冲突率 `0`、投影比例 `0`。这证明分量级路由确实运行并保留了逐项差异；smoke 规模过小且只有 1 epoch，不报告其检测或聚类数值，也不据此选择方法。

当前决策：实现和协议门禁通过，可以进入 seed 2153 的正式 paired screening；正式实验仍需按协议同时报告检测、固定覆盖拒识、候选池和聚类，并在已知效用或未知覆盖继续退化时冻结，不扫描投影参数或损失权重。

正式 seed 2153 paired screening 已完成。两臂共用同一教师、类别划分、学生初始化、训练预算、发现池、known-validation 95% coverage 校准和聚类流程；control 为 `off`，treatment 为 `project_auxiliary_componentwise`。两臂校准集实际 known acceptance 均为 `94.9246%`，说明本轮阈值工作点一致；配置中的测试标签隔离审计通过。

| 指标 | control | componentwise | 变化 |
|---|---:|---:|---:|
| AUROC | 0.796823 | 0.795798 | -0.001025 |
| AUPR | 0.709135 | 0.702102 | -0.007033 |
| FPR95 | 0.623167 | 0.624000 | +0.000833 |
| OSCR | 0.574622 | 0.569060 | -0.005563 |
| Known accuracy | 0.681500 | 0.674000 | -0.007500 |
| Known acceptance | 0.964833 | 0.951333 | -1.350 pp |
| Unknown rejection | 0.231250 | 0.266500 | +3.525 pp |
| Candidate count | 1136 | 1358 | +222 |
| Candidate purity | 0.814261 | 0.784978 | -2.928 pp |
| Candidate unknown recall | 1.000000 | 1.000000 | 0.000 pp |
| Auto-K absolute error | 7 | 5 | -2 |
| Cluster ACC | 0.285211 | 0.268778 | -0.016434 |
| Cluster NMI | 0.507751 | 0.492774 | -0.014977 |
| Cluster ARI | 0.173408 | 0.154268 | -0.019140 |

机制统计显示 componentwise treatment 四轮总冲突率为 `0.6746/0.6627/0.6450/0.6361`，总投影比例为 `0.04422/0.03476/0.03452/0.02790`；每轮平均启用分量数均为 `2.0`。`outlier_margin` 的冲突率为 `0.4704/0.5059/0.5059/0.4379`，投影比例为 `0.05959/0.04554/0.04759/0.03343`；`uncertainty_pu` 的冲突率为 `0.3698/0.3314/0.3077/0.3462`，投影比例为 `0.02885/0.02397/0.02144/0.02237`。control 四轮冲突率和投影比例均为 `0`，说明 treatment 的新路由确实执行了分量级投影，而非日志字段误报。

本轮结果与 seed 2152 的旧聚合路由不同：componentwise 在 seed 2153 上提高了固定 coverage 下未知拒识，但 AUROC/AUPR 没有提高，候选池变大且纯度下降，三项聚类指标也下降；known accuracy、known acceptance 和 OSCR 同时下降。因此它没有形成稳定的端到端新类发现收益，不能据此替换默认 `off`，也不启动确认 seed、投影强度扫描或损失权重扫描。该候选按协议冻结。正式汇总见 `analysis/rejection_gradient_componentwise_formal_s2153.json`，训练和 discovery 产物保留在 `runs/rejection_gradient_componentwise_formal_s2153_*`。

## 2026-11-20：冻结 checkpoint 的组合评分审计

梯度路由候选冻结后，转向当前更直接的结构性矛盾：拒识评分如果只依赖 feature rejector，未知覆盖和候选纯度可能随工作点一起变化。仓库已有两个固定的拒识器与学生不确定性组合评分，因此在不重训教师/学生的前提下做了冻结评分审计。四个 discovery 运行只改变 `score_mode`，均使用相同的正式 seed 2153 control/treatment checkpoint、matched mixed discovery pool、NNPU rejector、独立 known-validation 95% coverage 校准和 Auto-K 聚类；没有测试标签调权或扫描融合权重。

相对同一 checkpoint 的原始 `feature_rejector`，固定 `feature_rejector_uncertainty_conjunction` 的结果为：control 的 AUROC/AUPR/FPR95/OSCR 分别变化 `+0.004905/-0.000376/-0.028833/+0.007118`，unknown rejection `+7.275 pp`，candidate purity `-0.575 pp`，Cluster ACC/NMI/ARI 变化 `+0.468/-2.242/+1.240 pp`；componentwise treatment 的 AUROC/AUPR/FPR95/OSCR 分别变化 `+0.013638/+0.022607/-0.013000/+0.007538`，unknown rejection `+3.725 pp`，candidate purity `+4.664 pp`，Cluster ACC/NMI/ARI 变化 `+1.733/+0.921/+2.268 pp`。两臂 known accuracy 均保持原 checkpoint 的值，校准集 acceptance 均为 `94.9246%`。

固定 0.5/0.5 `feature_rejector_uncertainty_fusion` 也改善了两臂的排序指标和固定覆盖拒识，但聚类变化不如 conjunction 一致。conjunction 更符合当前问题的目标：要求 rejector 风险和不确定性风险同时支持未知判断，减少单一信号放宽候选池造成的污染。审计报告和标签隔离字段均通过，脚本为 `scripts/run_frozen_score_mode_audit.py`，协议见 `docs/team_a_representation/frozen_score_mode_audit_protocol.md`，汇总保存在 `analysis/frozen_score_audit_s2153.json`。

当前判断：conjunction 是值得进入下一阶段确认的候选，但 seed 2153 冻结 checkpoint 的结果仍属于单 seed 探索，不能修改默认 score mode。下一阶段只在新的独立 seed 上复核这一预先固定的 conjunction 规则；不先扫描阈值、融合权重或候选比例。

随后在已有独立 seed 2152 的 control/treatment checkpoint 上做了第二次冻结复核，仍只改变 discovery-time score mode，没有重训。相对各自原始 `feature_rejector`，conjunction 在 control 上将 AUROC/AUPR/FPR95/OSCR 变化为 `+0.011579/+0.025265/+0.005500/+0.005513`，unknown rejection `+0.525 pp`，candidate count `-59`，candidate purity `+5.901 pp`，Cluster ACC/NMI/ARI `+3.479/+2.969/+2.192 pp`；在 treatment 上将 AUROC/AUPR/FPR95/OSCR 变化为 `+0.013018/+0.029452/-0.032500/+0.008695`，unknown rejection `+6.025 pp`，candidate count `+253`，candidate purity `+3.745 pp`，Cluster ACC/NMI/ARI `+1.619/-0.159/+1.212 pp`。两臂 candidate unknown recall 均为 `1.0`，known accuracy 保持不变。

两 seed 的 conjunction 结果都改善排序和至少部分聚类/候选池指标，且不需要改变训练；但 2152 treatment 的 NMI 略降，两个 seed 的 checkpoint 又来自前面不同的梯度路由实验，因此仍不能把它当作最终算法收益。该方法从“探索性评分审计”升级为“值得进入正式 A/B/C 复核的固定候选”，规则冻结为 conjunction，不扫描阈值、分量权重或候选比例。第二次汇总见 `analysis/frozen_score_confirmation_s2152.json`，协议文档已更新。

### 2026-11-21：最近修改综合审计

对 11 月 18–20 日的 UA-DKD、关系蒸馏、confidence-gated 关系蒸馏、episode pseudo-novel rejection、两种拒识梯度投影和冻结评分审计做了统一复核。完整记录见 [`analysis/recent_modification_audit_20261121.md`](analysis/recent_modification_audit_20261121.md)。

审计结论是：训练端新增机制都已确认真实接入损失或梯度路径，但没有一种在固定 known-validation 95% coverage 下同时稳定改善检测与聚类；它们分别暴露了未知覆盖、候选纯度和聚类质量之间的 trade-off，因此全部冻结，默认配置不变。当前唯一值得推进的是 discovery-time 固定 conjunction：`min(z_feature_rejector, z_calibrated_uncertainty_error)`。2152/2153 相对 raw `feature_rejector` 有较多正向变化，但证据来自不同训练机制的冻结 checkpoint，仍不能改默认。

需要特别区分历史 seed 2090：它比较的是 fusion 到 conjunction，而近期 2152/2153 比较的是 raw feature rejector 到 conjunction，control 不同，不能合并成一个 treatment effect。下一阶段只做固定 conjunction 对 raw feature rejector 的正式 42/123/3407 复核；运行前补齐 split、checkpoint、预算、rejector、discovery pool 和聚类配置的兼容性 preflight，不扫描阈值、分量权重或候选比例。

## 2026-11-21：正式 A/B/C 三种子 conjunction 复核

今天完成了上一阶段预先固定的 `feature_rejector_uncertainty_conjunction` 正式复核。目标是确认它相对同一冻结 checkpoint 的 raw `feature_rejector`，能否在共同 CIFAR-100 60/40 协议下同时改善未知检测和新类聚类。为避免把训练机制差异混入评分实验，A（CE-only）、B（standard KD）、C（uncertainty KD）均直接读取已有 student checkpoint，没有重训；每个 seed 内 control/treatment 只改变 discovery-time `score_mode`。

运行前 preflight 对 seed、`splits/cifar100_60_40.json`、checkpoint、模型字段和输出覆盖风险进行了检查，seed `42/123/3407` 全部通过。三组运行均 materialize 为 matched mixed pool（5400，known prior 0.2）、NNPU `nu_corrected`、embedding rejector、known-validation 95% coverage、Auto-K 和聚类；历史 source config 中的 unknown/hard/global 协议没有被静默复用。新增审计脚本还增加了运行后门禁：必须是 known-validation threshold、rejector 不得报告 test-label 使用、effective threshold source 必须为 known validation。

### 检测结果

相对 raw `feature_rejector`，三种子均出现一致的检测退化：

| 臂 | AUROC 变化均值 ± sd | AUPR 变化均值 ± sd | FPR95 变化均值 ± sd | OSCR 变化均值 ± sd | unknown rejection 变化均值 |
|---|---:|---:|---:|---:|---:|
| A CE-only | `-0.054018 ± 0.011008` | `-0.066570 ± 0.013946` | `+0.115222 ± 0.024129` | `-0.036856 ± 0.008169` | `-17.008 pp` |
| B standard KD | `-0.069140 ± 0.005629` | `-0.081142 ± 0.022514` | `+0.197944 ± 0.053658` | `-0.046678 ± 0.008598` | `-17.150 pp` |
| C uncertainty KD | `-0.093852 ± 0.033671` | `-0.092942 ± 0.013196` | `+0.228611 ± 0.006124` | `-0.061248 ± 0.023763` | `-16.575 pp` |

known 分类准确率在每个臂内保持不变，因为两种 score mode 共用同一 checkpoint；但 conjunction 的最终 known acceptance 变为 A/B 三个 seed 均 `1.0`，C 为 `0.987833/0.999000/1.000000`。也就是说，conjunction 在这些正式 checkpoint 上几乎不拒识未知样本，不能解释为有效的开放集检测改进。

### 聚类结果

A、B 的三个 seed 在 conjunction 下候选池都为空，无法执行 Auto-K/KMeans。C 只有 seed 42 和 123 产生候选，候选数为 `158/18`，seed 3407 仍为空；这两个极小候选池上的 Cluster ACC 分别为 `0.379747/0.388889`，但 Auto-K 绝对误差为 `9/36`，NMI 为 `0.720855/0.381958`，ARI 为 `0.090936/-0.041391`，没有稳定方向。聚类局部 ACC 上升来自候选池骤减，不能当作端到端收益。

### 校准与机制判断

公式、标签隔离和阈值方向审计均通过：conjunction 确实使用 `min(z_feature_rejector, z_calibrated_uncertainty_error)`，未知标签只参与最终评价。问题是 isotonic uncertainty calibration 产生大量并列高分，`min` 后 known-validation 95% 分位数落在并列最大值，使 realized coverage 偏离目标。这是固定方法的校准退化，不能在看到测试结果后修改阈值、融合权重或分位数。

正式逐 seed 原始值、均值、样本标准差和检测/聚类分开汇总见 [`analysis/formal_conjunction_audit_20261121.md`](analysis/formal_conjunction_audit_20261121.md)，机器结果见 `analysis/formal_conjunction_audit_20261121_s42.json`、`s123.json`、`s3407.json`。本阶段结论是：conjunction 在共同正式协议下为稳定负结果，冻结为 opt-in 之外的候选，不修改默认 `feature_rejector`，也不继续重复扫描当前规则。

## 2026-11-21：质量感知 logits-KD 原型接入与 smoke 验证

在冻结 rank fusion 和 conjunction 负结果后，转向训练机制中更直接的失败原因：当前 uncertainty-KD 用教师不确定性对整条样本 KL 做 `exp(-u)` 缩放，但审计显示该权重接近均匀，且教师不确定性没有被证明等价于教师分类错误率。继续扫描同一不确定性权重没有必要，因此新增一个独立的 opt-in 机制：用已知训练标签验证教师真类概率 `q=p_teacher(y|x)`，对软标签 KL 进行质量加权；硬标签 CE、不确定性头、拒识分数和测试标签保持分离。

新增 `kd_mode=quality_aware` 及 `kd-quality-floor/power/weight-mode` 参数。质量权重 detached，并支持 batch mean normalization；训练统计增加 `kd_quality_weight_applied`、权重均值、标准差和 ESS fraction。默认仍为 `kd_mode=standard`，不会改变既有实验。

实现门禁通过：质量权重显式公式、非法标签、有限损失、学生梯度和教师无梯度测试均通过，`pytest tests/test_uncertainty_kd.py` 为 `15 passed`；Python 编译检查和 CLI 参数解析通过。一次 toy teacher/student smoke 也真实跑通并保存 checkpoint。quality-aware student 的关键统计为 `kd=2.8597`、`kd_quality_weight_applied=true`、权重均值约 `1.0000`、标准差 `0.5627`、ESS fraction `0.7353`，说明该机制产生了实际的样本重加权；这只是接线与梯度证据，不是性能证据。

协议见 `docs/team_a_representation/quality_aware_kd_protocol.md`。下一阶段只做一个新的 semantic-hard 单 seed 小预算三臂 pilot：standard logits-KD、unweighted DKD、quality-aware logits-KD；固定教师、数据顺序、训练预算、辅助损失、校准、拒识和 Auto-K，不扫描 floor/power。只有 pilot 同时改善检测/固定覆盖指标和候选或聚类指标，且 known accuracy 与 candidate purity 没有实质下降，才进入新 seed 复核；否则冻结该方向。

### 2154 pilot 运行状态

已在新 split `seed2154` 上通过 dry-run 并启动正式三臂运行。split、teacher 和输出目录均采用新路径，standard/decoupled/quality-aware 共享同一 split-matched teacher；当前 standard student 已保存，best known-validation accuracy 为 `0.6750`，其 discovery 已进入流程，decoupled student 随后开始训练。正式指标和晋级判断必须等三臂 discovery、自动 K 与标签隔离门禁全部完成后再记录；当前不把中间状态解释为方法效果。

### 2026-11-21：quality-aware KD seed 2154 pilot 完成

三臂正式运行已完成，runner 最初在汇总门禁中暴露了 profile arm 名称硬编码 bug：quality-aware 臂名称为 `quality_aware`，旧代码仍查找 `uncertainty_decoupled`。该 bug 只发生在汇总阶段，没有影响训练或 discovery 产物；修复后 runner 复用已有 checkpoint/report 成功完成汇总，没有重训。修复已加入 `scripts/run_uncertainty_kd_core_pair.py`。

机制审计确认 quality-aware 的四个 epoch 均实际应用质量权重，末 epoch 权重标准差为 `0.50859`、ESS fraction 为 `0.79435`，KD 梯度和学生分类头更新均非零。standard 与 decoupled 的对应权重诊断为 `0.20195/0.96067`，该字段只是统一诊断，不代表它们应用了质量权重；两臂的 `kd_quality_weight_applied` 均为 false。三臂均使用 known-validation 95% coverage，realized calibration acceptance 为 `0.949384`，test labels 未进入训练或校准。

相对 standard KD，quality-aware 的 AUROC/AUPR/FPR95/OSCR 变化为 `-0.00080/+0.01223/+0.01300/+0.00549`；known accuracy `+0.883 pp`，unknown rejection `-1.725 pp`，candidate purity `+4.948 pp`，NMI `+2.234 pp`，ARI `-2.275 pp`，Auto-K absolute error 从 `8` 降到 `0`。这说明质量权重确实改变了训练信号，并带来候选质量和自动 K 的积极信号，但检测与聚类并非所有指标同步改善，不能修改默认 standard-KD。

本 pilot 按预注册规则进入两个 fresh semantic-hard seed 的确认阶段；不扫描 quality floor、power、temperature 或 loss coefficient。完整逐臂结果见 [`analysis/team_a_quality_kd_s2154.md`](analysis/team_a_quality_kd_s2154.md)，机器结果见 `analysis/team_a_quality_kd_s2154.json`。

### 2026-11-21：quality-aware KD fresh confirmation 启动

依据 2154 pilot 的预注册晋级规则，启动 fresh semantic-hard seeds `2155/2156` 的三臂确认：standard logits-KD、unweighted DKD 和 quality-aware logits-KD。运行前 dry-run 已通过；两组 seed 使用独立 split 和独立 teacher 输出目录，训练预算固定为 4 epoch，known-validation checkpoint selection、gradient audit、detector、calibration、candidate pool、Auto-K 和聚类流程保持一致，不扫描任何质量权重参数，也不覆盖 2154 或历史结果。

正式运行已开始。teacher 阶段和 student/discovery 流程均按 seed 顺序执行；中间日志已确认控制臂 `kd_quality_weight_applied=false`，quality-aware 臂出现 `kd_quality_weight_applied=true` 且 KD target/non-target 项均为非零，说明新机制实际进入 KD 计算。最终结论必须等 `2155/2156` 三臂全部完成、标签隔离门禁和汇总门禁通过后再记录；当前中间指标不作为方法效果证据。

### 2026-11-21：历史运行产物清理计划

盘点显示 `runs/` 占用约 `85.03 GB`，而 `analysis/` 约 `34 MB`；主要空间来自已完成旧运行的训练 checkpoint。为保留结论可追溯性，本轮只处理 checkpoint 文件，不删除代码、`EXPERIMENT_LOG.md`、`analysis/`、split 文件、配置、训练历史、JSON 报告或其他审计元数据。

清理范围固定为：`runs/` 下目录时间早于 `2026-11-10` 的 `.pt/.pth/.ckpt`，并排除当前 quality-aware 确认实验 `2155/2156`、已完成的 `2154` pilot、近期正式梯度/关系蒸馏实验、正式 conjunction 审计和已有无效运行归档目录。清理前候选为 `3,125` 个 checkpoint、约 `69.86 GB`，分布在 `2,727` 个目录；每个候选目录均仍保留至少一个非 checkpoint 元数据文件。清理后结论仍以实验记录和分析报告为准；若未来需要旧模型，只能依据保留的配置重新运行，不能再直接加载这些旧 checkpoint。

### 2026-11-21：低影响 checkpoint 清理候选

为降低清理风险，进一步把范围收窄到路径明确包含 `smoke`、旧实验归档 `runs/archive_old/` 或已确认无效归档 `runs/_archive_confirmed_invalid_20261024/` 的 checkpoint。预览得到 `324` 个文件、约 `9.334 GB`，对应 210 个目录；这些运行只用于接线、梯度/流程验证、历史 toy/旧归档或已明确排除的失败执行。配置、训练历史、报告、分析记录和无效原因均保留，正式 baseline、正式对照、近期实验和当前 quality-aware 确认实验不在候选范围内。脚本 [`scripts/cleanup_low_impact_checkpoints.ps1`](scripts/cleanup_low_impact_checkpoints.ps1) 默认只预览，执行时会先生成 `analysis/cleanup_low_impact_manifest_20261121.csv`。

随后按该清单完成清理：实际删除 `324` 个 checkpoint，释放约 `9.334 GB`；删除后 `runs/` 占用约 `75.99 GB`，低影响候选路径下不再有 checkpoint。清单保留在 `analysis/cleanup_low_impact_manifest_20261121.csv`，当前 quality-aware 确认实验目录仍存在，训练进程继续运行。该清理只影响这些 smoke/旧归档模型的直接加载，不改变已记录结论、配置、训练历史或分析报告。

### 2026-11-21：quality-aware KD fresh confirmation 完成

完成预先固定的 semantic-hard CIFAR-100 60/40 fresh seeds `2155/2156` 三臂确认：standard logits-KD、unweighted decoupled KD 和 quality-aware logits-KD。每个 seed 内三臂共用 split-matched teacher、学生初始化、数据顺序、4 epoch 预算、辅助损失、known-validation checkpoint selection、matched mixed discovery pool、rejector、95% known-coverage calibration、Auto-K 和聚类流程；feature KD 与 rejection-branch KD 关闭。两组结果的 `test_labels_used_for_training_or_calibration` 均为 `false`，实际 calibration acceptance 分别为 `0.949176` 和 `0.949384`，标签隔离与汇总门禁通过。

机制审计确认 quality-aware 权重在两个 seed 的 4 个 epoch 均实际应用，教师质量权重使用 detached true-class probability，固定 `floor=0.25`、`power=1.0` 和 batch mean normalization。末 epoch 的权重标准差/ESS fraction 为：2155 `0.541676/0.773068`，2156 `0.512310/0.791916`；KD 梯度与学生分类头更新均非零，教师参数未参与更新。standard 和 decoupled 的 `kd_quality_weight_applied` 均为 `false`，没有把教师蒸馏权重与学生不确定性头、分类熵或最终拒识分数混用。

相对同 seed 的 standard KD，quality-aware 的 paired 变化如下：

| 指标 | seed 2155 | seed 2156 | 均值 ± 样本标准差 |
|---|---:|---:|---:|
| AUROC | -0.008288 | +0.020908 | +0.006310 ± 0.020645 |
| AUPR | -0.026399 | +0.035464 | +0.004533 ± 0.043744 |
| FPR95 | -1.667 pp | -0.967 pp | -1.317 ± 0.495 pp |
| OSCR | +0.024564 | +0.015777 | +0.020170 ± 0.006213 |
| 已知准确率 | +2.683 pp | +1.117 pp | +1.900 ± 1.108 pp |
| 未知拒识率 | -7.200 pp | +8.750 pp | +0.775 ± 11.278 pp |
| 候选池纯度 | -1.792 pp | +3.681 pp | +0.945 ± 3.870 pp |
| Auto-K 绝对误差 | +7 | -7 | 0 ± 9.899 |
| 聚类 ACC / NMI / ARI | -0.040531 / -0.044604 / -0.042205 | +0.044436 / +0.037641 / +0.071881 | +0.001952 / -0.003481 / +0.014838 |

结果具有明显 seed 敏感性：2155 上未知拒识、候选纯度和三项聚类指标均下降；2156 上检测、未知拒识、候选纯度和聚类多数指标改善。均值增益小于或接近跨 seed 波动，NMI、未知拒识和 Auto-K 没有稳定联合改善。因此按预注册晋级规则，quality-aware KD **冻结为 opt-in 诊断机制**，默认仍为 `kd_mode=standard`；不继续扫描 quality floor、power、temperature 或 loss coefficient，也不把该方向写成已确认的算法增益。逐 seed 报告和汇总见 `analysis/team_a_quality_kd_confirm_s2155.md`、`analysis/team_a_quality_kd_confirm_s2156.md` 和 `analysis/team_a_quality_kd_confirm_summary.md`，机器结果仍为对应 JSON 文件。

下一次工作从新的候选机制筛选或正式 A/B/C 汇总规划开始；不重复 2155/2156 训练，也不覆盖已有结果。

### 2026-11-21：canonical empirical rank fusion pilot 结束

在正式 conjunction 复核暴露 isotonic calibration 大量并列、导致 `min`
融合工作点退化后，先对一个固定的连续秩融合候选做冻结数据复核，不启动新训练。候选分数为
`0.5 × rank(feature_rejector_score) + 0.5 × rank(raw head_uncertainty)`；两个经验秩都只以
known-validation 参考分布计算，阈值仍使用 known-validation 95% coverage，未知标签只用于最终
评价，不扫描权重、阈值或候选比例。

审计同时把 runner 统一到主 pipeline 的 canonical mid-rank 实现，避免脚本与正式代码各自定义秩函数。
在既有冻结 formal conjunction A/B/C artifacts 的 `42/123/3407`、共 9 个 arm/seed 配对上，rank
fusion 相对同一 checkpoint 的 raw `feature_rejector` 全面退化：AUROC 平均 `-0.069463`、AUPR
`-0.071072`、FPR95 `+0.102204`、OSCR `-0.049257`、未知拒识 `-4.103 pp`、候选纯度
`-6.475 pp`；AUROC/AUPR/OSCR/未知拒识均为 `0/9` 组改善，FPR95 为 `9/9` 组变差。

因此该候选没有通过预先固定的检测与候选池门槛，不进入正式 fresh-seed 训练，不修改默认
`feature_rejector`，也不继续进行 rank 权重或阈值扫描。实现、信息边界和结果见
[`docs/team_a_representation/rank_fusion_protocol.md`](docs/team_a_representation/rank_fusion_protocol.md)，
canonical runner 为 [`scripts/run_rank_fusion_pilot.py`](scripts/run_rank_fusion_pilot.py)，机器结果保留在
本地 `analysis/rank_fusion_pilot_canonical_20261121.json`。

### 2026-11-22：连续无标签风险加权 mixed-pool nnPU 复核

针对 seed 2160 FPR95 尾部审计暴露的 unknown 低分尾部问题，新增了一个独立的 opt-in 拒识训练候选
`rejector_pool_selection=weighted_risk`。它保留全部 mixed discovery pool 样本，不生成 hard pseudo-label；
样本权重来自 detached 的连续无标签风险（entropy、MSP、classifier prototype distance 和学生不确定性），
按 `1 + (max_weight - 1) * risk` 限幅，默认 `max_weight=2.0`。control 为等权 `all_pool`，两臂共用
semantic-hard seed 2161 的 teacher、student、预算、`nu_corrected` nnPU、独立 rejection encoder、known-validation
95% coverage 校准、候选池和 Auto-K/聚类流程；测试标签只用于最终评价。配置差异门禁、标签隔离门禁和运行完整性检查均通过。

| 指标 | all_pool | weighted_risk | 变化 |
|---|---:|---:|---:|
| AUROC | 0.792361 | 0.797080 | +0.004719 |
| AUPR | 0.688500 | 0.692223 | +0.003722 |
| FPR95 | 0.623500 | 0.609167 | -0.014333 |
| OSCR | 0.580128 | 0.586364 | +0.006236 |
| Known acceptance | 0.947167 | 0.947333 | +0.017 pp |
| Accepted-known accuracy | 0.704381 | 0.704258 | -0.012 pp |
| Unknown rejection | 0.260750 | 0.261250 | +0.050 pp |
| Candidate count | 1360 | 1361 | +1 |
| Candidate purity | 0.766912 | 0.767818 | +0.091 pp |
| Candidate unknown recall | 1.000000 | 1.000000 | 0.000 pp |
| Auto-K absolute error | 10 | 17 | +7 |
| Cluster ACC | 0.347794 | 0.314475 | -3.332 pp |
| Cluster NMI | 0.545028 | 0.493569 | -5.146 pp |
| Cluster ARI | 0.254434 | 0.220561 | -3.387 pp |

检测与聚类必须分开解释：weighted risk 在一个 fresh semantic-hard seed 上改善了排序指标，固定 coverage 下未知拒识
只增加 `0.050` 个百分点，candidate purity 基本不变；但 Auto-K 绝对误差扩大，ACC/NMI/ARI 均明显下降，
因此没有形成端到端的新类发现收益。FPR95 尾部诊断进一步显示，known q95 为 `5.1229 -> 5.1510`、
unknown q05 为 `-2.2665 -> -3.0504`；FPR95 前缀中的 known 误拒为 `3741 -> 3655`，unknown 误接收均为 `200`。
也就是说检测小幅改善主要来自 known 高分尾部收缩，unknown 低分尾部没有得到修复，不能把该结果解释为解决 hard unknown 学习问题。

当前决策：`weighted_risk` 冻结为 opt-in 研究候选，不修改默认 `all`，不在 seed 2161 上扫描权重或阈值，
也不重复训练同一协议。代码、协议文档、paired runner 和尾部审计工具分别见
[`train.py`](train.py)、[`docs/team_a_representation/rejector_continuous_risk_weight_protocol.md`](docs/team_a_representation/rejector_continuous_risk_weight_protocol.md)、
[`scripts/run_rejector_continuous_risk_pair.py`](scripts/run_rejector_continuous_risk_pair.py) 和
[`scripts/audit_fpr95_tail_pair.py`](scripts/audit_fpr95_tail_pair.py)；机器汇总与审计见
`analysis/rejector_continuous_risk_s2161.json`、`analysis/fpr95_tail_audit_rejector_continuous_risk_s2161.md`。

### 2026-11-22：邻域风险一致性候选实现与 seed 2162 暂停

针对 seed 2161 中“检测小幅改善但聚类退化”的现象，新增独立 opt-in
`rejector_pool_selection=weighted_neighbor_risk`。该机制保留全部 mixed pool 样本，先计算原有
entropy/MSP/prototype-distance/student-uncertainty 的 pointwise consensus，再在 detached normalized
student feature 上计算固定 `k=10` 的邻域风险均值，使用 `0.75 * pointwise + 0.25 * neighbor` 作为权重风险。
它只改变 nnPU 的 unlabeled sample weight，不改变最终 detector、known-validation 阈值或 clustering；
默认 `all` 和已有 `weighted_risk` 行为保持不变。新增单测验证输出有限、有界，CLI、编译和核心测试门禁均通过。

随后在全新 semantic-hard seed `2162` 启动 paired formal screening：control=`all`，treatment=`weighted_neighbor_risk`，
固定 `max_weight=2.0`、`k=10`、邻域系数 `0.25`，不扫描任何参数。教师训练已完整完成并保存于
`runs/rejector_neighbor_risk_s2162_teacher/teacher.pt`；学生训练在第一轮约 `41%` 时因本次暂停被
`KeyboardInterrupt` 中断，尚未生成完整 student checkpoint、discovery report 或性能汇总。因此本轮没有
可报告的检测、候选池或聚类结果，也不把中间 loss 当作证据。seed split、教师 checkpoint 和未完成目录均保留，
下次应先检查是否实现了断点续跑；若不能可靠续跑，应使用新输出目录并复用已验证教师，而不是把部分学生产物当作正式结果。
### 2026-11-22：王笑颜负责方向的 A/B/C 兼容性与表征审计

本轮严格限定在分类表征与不确定性知识蒸馏：standard-KD 是否改善学生表征、uncertainty-KD 是否有额外稳定收益、权重是否进入 KD 并更新学生，以及收益是否传递到未知检测和新类发现。没有继续修改拒识器、风险加权、候选筛选、评分融合或聚类算法。

先审计 `42/123/3407` 的 A/B/C checkpoint。`42/123` 已保存训练配置主要只改变 `alpha_kd/kd_mode`，但历史检测口径较旧；`3407` 的 A checkpoint 是近期完整配置，而 B/C 是较早兼容配置，字段和 discovery pool 语义不一致。因此旧结果保留为历史证据，不合并成当前正式三种子主结果，也没有覆盖任何 checkpoint 或报告。

随后对现有 A/B/C checkpoint 做 known-validation-only 的共享分类表征审计。每个 seed 使用 3000 个已知验证样本，未知标签不参与分析。shared feature 的 between/total 均值为 CE-only `0.468696`、standard-KD `0.473258`、uncertainty-KD `0.458129`；已知类线性 probe 均值为 `0.621481/0.626667/0.634444`。standard-KD 相对 CE-only 的 probe 平均变化 `+0.005185`，但三 seed 方向不一致；uncertainty-KD 相对 standard-KD 的 probe 三 seed 均上升，但 between/total 两个 seed 下降。该结果支持“表征存在局部信号”，不支持“稳定改善”的强结论。详细结果见 `analysis/team_a_representation/formal_shared_features_20261122.json` 和 `analysis/team_a_kd_scope_audit_20261122.md`。

严格 CE-only 三臂的现有结果仍只有 seed 2079：standard-KD 相对 CE-only 的 AUROC/AUPR/Auto-NMI 有局部提升，但 unknown rejection 下降 `4.25` 个百分点；uncertainty-KD 相对 standard-KD 的 AUROC 仅 `+0.000851`、unknown rejection `+1.90` 个百分点，而 Auto-NMI 下降 `0.021331`。2074–2076 的 no-KD 臂保留辅助目标，不能当作纯 CE 对照；该协议下 uncertainty-KD 相对 standard-KD 的 AUROC、AUPR 和 unknown rejection 均值分别下降 `0.004897/0.008241/2.208` 个百分点。

代码审计确认教师输出在 no-grad 上下文中生成，uncertainty 权重 detached 后乘逐样本 logits KL 并进入总损失，未与学生不确定性头或最终拒识分数混用。针对性测试 `78 passed, 260 deselected`，编译和 diff 检查通过。历史 2071–2079 JSON 保存了非均匀权重和非零 KD loss，但没有逐 epoch KD 梯度及学生更新范数；该缺口已记录，不能补写成“运行级梯度已验证”。

当前阶段不修改默认配置，也不继续扫描旧 split 的 weighting function。下一步只在新 tag 和新输出目录中，用当前 `ce_only` runner 对 `42/123/3407` 做严格 A/B/C，并补齐运行级权重、KD 梯度、学生分类头更新和教师冻结日志；三种子结果仍不支持联合改善时，停止该方向的继续搜索。

### 2026-11-22：正式 CE-only A/B/C 三种子复核完成

按照上一条记录的计划，使用新 tag `team_a_formal_ce_kd_20261122` 完成 semantic-hard CIFAR-100 60/40、seed `42/123/3407` 的严格三臂复核：CE-only、CE+standard-KD、CE+uncertainty-KD。每个 seed 共享 split-matched teacher、训练预算、known-validation checkpoint selection 和发现评测流程；feature KD、rejection-branch KD、discovery、outlier、PU 目标关闭。测试标签只用于最终检测和聚类评价。

运行过程中修复了 runner 的一处汇总门禁 bug：CE-only 的 `alpha_kd=0` 相对 standard-KD 的 `alpha_kd=1` 是预定义处理差异，旧门禁误报为意外配置差异。修复只对白名单中的 CE-only `alpha_kd` 生效，其他配置差异仍会阻止汇总。修复后 seed 42 产物复用成功，seed 123/3407 重新生成完整 teacher、student 和 discovery 报告，汇总状态为 completed；全套测试为 `385 passed, 1 warning`，Python 编译检查通过。

冻结表征审计使用 9 个正式 checkpoint 的 test known-class probe 和方差分解，test labels 只用于事后描述。standard-KD 相对 CE-only 的 between/total 均值变化为 `+0.012289`，probe 均值变化为 `+0.003333`，但 probe 只有 `2/3` 个 seed 上升；uncertainty-KD 相对 standard-KD 的 between/total 和 probe 变化分别为 `-0.003001/-0.006667`，三组 probe 均下降。因此没有证据支持稳定表征改善或 uncertainty-KD 的额外稳定表征收益。

正式三种子检测均值为：CE-only 的 AUROC/AUPR/unknown rejection 为 `0.693465/0.551462/11.675%`，standard-KD 为 `0.685469/0.542830/10.517%`，uncertainty-KD 为 `0.690256/0.548927/10.275%`。standard-KD 相对 CE-only 的 AUROC、AUPR 和 unknown rejection 分别变化 `-0.007996/-0.008632/-1.158` 个百分点；uncertainty-KD 相对 standard-KD 的 AUROC/AUPR 小幅变化 `+0.004787/+0.006098`，但 unknown rejection 变化 `-0.242` 个百分点。聚类 ACC/NMI/ARI 均值分别为 CE-only `0.169319/0.437508/0.047261`、standard-KD `0.176173/0.440403/0.044854`、uncertainty-KD `0.166327/0.433850/0.047904`，没有形成一致端到端收益。

机制审计得到运行级证据：uncertainty 臂 12/12 个 epoch 应用 detached 教师不确定性权重，batch 权重均值约 `1.0`，标准差跨 epoch/seed 均值 `0.200781`，最小 ESS fraction `0.953333`；KD loss、KD encoder gradient norm、学生分类头 update norm 的最小值分别为 `0.981682`、`10.606258`、`0.025887`。教师在 no-grad 上下文生成，optimizer 只包含学生参数；权重、学生 uncertainty head、分类熵和最终拒识分数保持分离。

阶段结论：standard-KD 保留为对照基线，uncertainty-KD 保留为机制已验证但性能未确认的显式消融；不修改默认配置，不继续在同一协议上扫描 weighting function、阈值、拒识器或聚类组件。详细报告见 `analysis/team_a_formal_ce_kd_20261122.md`，正式原始 JSON 和表征审计 JSON 按仓库忽略规则保留在本地输出目录。

### 2026-11-22：类内中心化 feature KD pilot 完成并冻结

为直接验证“logits-KD 没有稳定改善表征”这一问题，新增一个只作用于已知训练批次的类内中心化 feature KD：对每个批内重复类别减去类别中心，再对齐教师与学生的中心化特征方向；singleton 类别跳过，教师特征 detached。三臂为 `standard`、`centered_feature`（固定 `alpha_centered_feat_kd=0.1`）和现有 `uncertainty`，使用全新 semantic-hard seed `2135`，CE/KD-only 训练，所有 discovery/rejection 辅助损失关闭。

首次运行在 discovery 初始化阶段暴露了 runner 协议 bug：CE/KD-only profile 的训练 checkpoint 不含 rejection encoder，但 discovery 配置仍请求该模块。该次产物没有作为结果使用；原始报告和 discovery 目录已移入 `runs/archive_invalid_discovery/` 与 `analysis/archive_invalid_discovery/` 供追溯。随后修复 runner，使 `ce_centered_feature_kd` 与 `ce_only` 一样使用无 rejection encoder 的 `max_softmax` 评测，并复用已完成的三份 student checkpoint 重新生成 discovery。回归测试、编译和完整流程均通过，最终三臂报告的 `feature_rejector_active` 均为 `false`。

机制门禁通过：centered arm 四个 epoch 的 centered KD loss 为 `0.976781/0.968026/0.961273/0.954542`，重复类别行比例为 `0.6561/0.6507/0.6533/0.6507`，对应 encoder gradient norm 为 `0.098509/0.088617/0.086119/0.084853`，说明新损失确实进入总损失并更新学生；standard 和 uncertainty 臂的 centered KD 均为零。训练完成四个 epoch，三臂 calibration acceptance 均为 `0.948966`，测试标签未参与训练或校准。

相对 standard-KD，centered arm 的检测与聚类均退化：AUROC/AUPR/FPR95 分别变化 `-0.008495/-0.010817/+0.002833`，unknown rejection `-2.700` 个百分点，candidate purity `-2.798` 个百分点，Cluster ACC/NMI/ARI 分别变化 `-1.122/-1.612/-0.228` 个百分点，Auto-K absolute error `-2`（单项变化不能抵消整体退化）。known-only validation geometry 也没有改善：末 epoch feature within mean `0.213106` 对 standard `0.213759` 略低，但 nearest-center distance `0.172413` 对 `0.176464` 下降，center margin `-0.040693` 对 `-0.037295` 变差；known accuracy `0.697333` 对 `0.700000` 下降。

同一新 split 上 uncertainty-KD 相对 standard-KD 的 AUROC/AUPR/unknown rejection 变化为 `-0.006549/-0.004570/-1.125` 个百分点，而 Cluster ACC/NMI/ARI 变化为 `+0.541/+1.689/+1.352` 个百分点，仍不足以说明稳定端到端收益。按预设 pilot gate，类内中心化 feature KD 没有同时改善已知表征和下游指标，因此冻结为 opt-in 研究候选，不扫描其权重、不复用 seed2135 做确认，也不修改默认 standard-KD 或 uncertainty-KD。协议见 `docs/team_a_representation/centered_feature_kd_protocol.md`，机器结果见 `analysis/team_a_centered_feature_kd_20261122_s2135.json`。

### 2026-11-22：类中心 feature KD pilot 完成并冻结

为继续针对“logits-KD 是否改善学生表征”这一负责范围内的问题，新增了与前一轮类内中心化 feature KD 不同的候选：只对已知训练批次按类别计算教师与学生 backbone 的批内类中心，并对齐类中心方向，避免强制学生复制教师的样本级类内变化。三臂为 `standard`、`class_center_feature`（CE + standard logits-KD + 固定 `alpha_class_center_feat_kd=0.1`）和 `uncertainty`；使用全新 semantic-hard CIFAR-100 60/40 seed `2137`。三臂共享 teacher、学生初始化、四个 epoch、known-validation checkpoint selection、max-softmax 评测、known-validation 95% coverage 校准和自动 K；未知标签只用于最终评价。该方法没有修改拒识器、候选筛选或聚类流程。

机制门禁通过：class-center KD loss 四个 epoch 为 `0.655439/0.650050/0.648794/0.645664`，有效已知样本比例均为 `1.0`，对应 encoder gradient norm 为 `0.082992/0.064009/0.062849/0.062762`；standard 与 uncertainty 臂的该损失和梯度均为零。教师特征与类中心 detached，单测验证学生获得梯度且教师无梯度，说明该项确实进入总损失并更新学生。

相对 standard-KD，class-center arm 的 AUROC/AUPR/FPR95 变化为 `-0.005571/-0.007130/-0.000833`，已知接受率变化 `-2.017` 个百分点，accepted-known accuracy 变化 `+1.351` 个百分点，未知拒识率变化 `+3.250` 个百分点，候选池纯度变化 `-1.741` 个百分点，Auto-K 绝对误差从 `4` 增加到 `8`，Cluster ACC/NMI/ARI 变化为 `-0.361/-3.580/+1.585` 个百分点。known-validation 末 epoch 的 feature within mean `0.226133→0.219553`、nearest-center distance `0.171792→0.162457` 略有变化，但 center margin `-0.054341→-0.057095`，known accuracy 仅 `0.705667→0.706000`，没有形成一致的表征几何改善。

阶段结论：类中心 feature KD 的实现和梯度路径真实有效，但在一个 fresh split 上没有同时改善已知表征、未知检测、候选纯度和新类聚类，冻结为 opt-in 候选；不扫描权重、不复用 seed2137 做确认、不修改默认 standard-KD 或 uncertainty-KD。详细报告见 `analysis/team_a_class_center_feature_kd_20261122.md`，协议见 `docs/team_a_representation/class_center_feature_kd_protocol.md`，机器结果见 `analysis/team_a_class_center_feature_kd_20261122_s2137.json`。

### 2026-11-22：teacher-correct selective logits KD 阶段启动

前面的 formal CE-only A/B/C、类内中心化 feature KD 和类中心 feature KD 均没有证明 standard-KD 或 uncertainty-KD 能稳定改善学生表征及新类发现；quality-aware KD 也已作为连续教师质量权重完成确认。因此本阶段不再重复权重函数或 feature geometry 扫描，转而检验一个不同的失败原因：教师预测错误的样本，其 soft target 可能把学生表征带偏。

新增默认关闭的 `kd_mode=selective`：只在教师 top-1 预测与已知训练标签一致的样本上计算 standard logits-KD，未被选中的样本仍保留普通分类 CE。它使用已知训练标签进行训练门控，不读取未知标签、mixed pool、测试标签、学生不确定性头或最终拒识分数。runner 的新 profile 为 `ce_selective_kd`，三臂为 `standard`、`selective` 和既有 `uncertainty`，固定 seed `2138`、四个 epoch、known-validation checkpoint selection、max-softmax、95% known coverage 和自动 K。协议、机制门禁和停止条件见 `docs/team_a_representation/selective_kd_protocol.md`。

代码预检已通过：selective loss 的正确样本选择、教师无梯度、无正确样本时有限零损失的单测 `22 passed`，Python 编译通过；2138 fresh split 的 runner dry-run 通过，三臂配置和标签隔离条件符合要求。正式性能结论等待三臂训练、发现、聚类及机制门禁全部完成后再记录。

### 2026-11-22：teacher-correct selective logits KD pilot 完成

seed `2138` 的三臂正式运行已完成且进程正常退出：standard logits-KD、teacher-correct selective logits-KD 和既有 uncertainty-KD。三臂共用 semantic-hard CIFAR-100 60/40 split、split-matched teacher、学生初始化、4 epoch 预算、known-validation checkpoint selection、max-softmax、known-validation 95% coverage calibration、matched discovery pool、Auto-K 和聚类流程；feature KD、rejection-branch KD 和 discovery/PU 训练目标均关闭。结果文件为 `analysis/team_a_selective_kd_20261122_s2138.json`，汇总为 `analysis/team_a_selective_kd_20261122_summary.json`，详细报告为 `analysis/team_a_selective_kd_20261122.md`。

机制门禁通过。selective arm 四个 epoch 的 teacher-correct active fraction 为 `0.578287/0.576435/0.579630/0.578241`；KD loss、KD gradient norm 和 student classifier update norm 均为非零。standard arm 的 selective activity 始终为 `false/0`。uncertainty arm 四个 epoch 均应用独立的 uncertainty KD weight，末 epoch 权重标准差为 `0.185878`、ESS fraction 为 `0.966473`。教师输出保持无梯度，权重与学生不确定性头、分类熵和最终拒识分数分离。

相对同 seed 的 standard-KD，selective arm 的 AUROC/AUPR 变化为 `+0.002764/+0.009023`，unknown rejection `+1.700` 个百分点，candidate purity `+3.589` 个百分点，known accuracy `+1.683` 个百分点，Cluster ACC/ARI 变化为 `+0.472/+1.591` 个百分点，但 Cluster NMI `-1.175` 个百分点；FPR95 上升 `1.900` 个百分点。验证集表征几何中 feature within mean 从 `0.227453` 降到 `0.215512`，center margin 从 `-0.067853` 改善到 `-0.056426`。uncertainty arm 相对 standard 的 AUROC `-0.001877`、Cluster NMI `-3.701` 个百分点，未显示额外稳定收益。

按预先固定的 promotion rule，selective pilot 因同时改善排序指标和 candidate purity、且机制真实接入，进入两个全新 semantic-hard seed 的确认阶段；但单 seed 的 NMI 下降和 uncertainty-KD 的负向结果都不支持修改默认 `kd_mode=standard`。下一阶段固定 selective gate 和其余协议，不扫描门控比例、蒸馏系数、温度或拒识评分规则；若确认阶段不能复现检测加下游收益，则冻结为 opt-in 诊断机制，不重复 2138 训练。

### 2026-11-22：teacher-correct selective logits KD 确认完成

按 pilot 阶段预先固定的协议，在全新 semantic-hard CIFAR-100 60/40 seed `2163/2164` 上完成了
standard logits-KD、teacher-correct selective logits-KD 和既有 uncertainty-KD 三臂确认。每个 seed
共享 split-matched teacher、学生初始化、四个 epoch、known-validation checkpoint selection、
max-softmax、known-validation 95% coverage、matched mixed discovery pool、Auto-K 和聚类流程；
feature KD、拒识分支 KD、discovery/PU 训练目标和 rejector training 均关闭。没有扫描门控比例、
蒸馏系数、温度或评分规则，未知/测试标签只用于最终评价。

机制审计全部通过。selective arm 的 teacher-correct active fraction：`2163` 为
`0.6494/0.6475/0.6509/0.6475`，`2164` 为 `0.6386/0.6344/0.6403/0.6358`；两个 seed 的四个
epoch 均有非零 selective KD loss、KD gradient 和 student classifier update。standard arm 两个 seed
均未应用 uncertainty weight；uncertainty arm 两个 seed 均四个 epoch 应用独立非均匀权重，权重标准差
约为 `0.1814–0.2024`，ESS fraction 约为 `0.9605–0.9680`。教师输出 detached，优化器只更新学生，
没有混入学生 uncertainty head、分类熵或最终拒识分数。

相对同 seed 的 standard-KD，selective arm 的变化如下：

| 指标 | seed 2163 | seed 2164 | 均值 ± 样本标准差 |
|---|---:|---:|---:|
| AUROC | -0.002593 | +0.020465 | +0.008936 ± 0.016305 |
| AUPR | -0.006328 | +0.009173 | +0.001423 ± 0.010961 |
| FPR95 | -0.433 pp | -4.067 pp | -2.250 ± 2.569 pp |
| 已知准确率 | +0.717 pp | +3.667 pp | +2.192 ± 2.086 pp |
| 未知拒识率 | -1.275 pp | -0.225 pp | -0.750 ± 0.742 pp |
| 候选池纯度 | -1.599 pp | -0.580 pp | -1.089 ± 0.721 pp |
| Cluster ACC/NMI/ARI | +3.789/+6.603/+0.672 pp | +1.011/+1.011/+0.690 pp | +2.400/+3.807/+0.681 pp |
| Auto-K 绝对误差 | -6 | -6 | -6 ± 0 |

因此，selective KD 的机制真实有效，也在两个 seed 上改善了已知准确率、聚类指标和 Auto-K 误差；但两个 seed
的 unknown rejection 与 candidate purity 都下降，AUROC/AUPR 方向也不一致，没有形成“表征改善传递到
未知检测和新类发现”的端到端稳定证据。按预先固定的晋级规则，selective KD 冻结为 opt-in 诊断机制，默认
仍为 `kd_mode=standard`；uncertainty-KD 也没有显示额外稳定收益。详细逐 seed 原始指标和机制字段见
`docs/team_a_representation/selective_kd_confirmation_20261122.md` 及对应 JSON，后续不重复训练 `2138/2163/2164`，
也不继续扫描 selective gate 或 uncertainty weighting。

**审计更正（2026-11-23）：**上面的 feature-overlap 数字来自错误的默认 ImageNet transform，而正式 CIFAR-100
实验配置要求 `transform_profile=cifar`。因此该轮四个 JSON 与据此写入的 AUROC 差值、几何解释全部作废，不得用于
方法判断；原始文件保留作审计痕迹，不覆盖。对应报告已撤下，待修正脚本以显式 CIFAR transform 重跑后再记录有效结果。
后续 teacher/student geometry 检查也将逐项校验 teacher、student、discovery 的数据协议与完整样本数。

修正后用显式 CIFAR transform 重跑冻结 checkpoint，不涉及训练。脚本与协议检查确认两个 seed 均使用 27,000 known
train、6,000 known test、4,000 unknown test，teacher/student/discovery split 与 transform 一致。selective 相对
standard 的 classifier-prototype、经验类中心、最近 known-train 距离 AUROC 在 seed2163 分别 `+0.000918 / +0.003257 /
+0.002489`，seed2164 分别 `+0.019160 / +0.004402 / +0.006106`；uncertainty-KD 分别为
`-0.000112 / +0.008686 / +0.010429` 与 `+0.006348 / +0.009257 / +0.009092`。这表明冻结学生的部分支持几何
在两 seed 有改善，但只是诊断性距离排序，不能当作部署检测指标。正确 transform 下 teacher 的 prototype/centroid
距离 AUROC 为 seed2163 `0.613330/0.626661`、seed2164 `0.626217/0.609799`，均低于 standard student 的
`0.673140/0.662513` 与 `0.679708/0.676212`。因此 teacher 不具备支持几何优势，不开展拟议的 support-distance
transfer loss pilot；修正分析本身也没有改变默认 KD。正式 max-softmax 和下游指标仍按
[`docs/team_a_representation/selective_kd_confirmation_20261122.md`](docs/team_a_representation/selective_kd_confirmation_20261122.md)
单独判断：selective/uncertainty 的下游收益仍不足以证明稳定新类发现增益。细节、逐 seed 表和原始文件清单见
[`docs/team_a_representation/selective_kd_feature_overlap_20261123.md`](docs/team_a_representation/selective_kd_feature_overlap_20261123.md)。

### 2026-11-23：SRD cross-network KD pilot 预注册与预检

在 standard/uncertainty-KD、quality-aware、selective-KD 及 feature-geometry 多轮结果仍缺少稳定端到端收益后，本阶段不再重复调整 uncertainty 权重或特征距离；改测语义表示蒸馏（SRD）的不同路径：将学生 backbone feature 输入冻结教师分类器，以教师语义空间的 KL 监督学生表示。固定 seed `2170`、semantic-hard CIFAR-100 60/40、三臂 `standard / srd / uncertainty`、split-matched teacher、4 epoch 学生训练、known-validation checkpoint selection、max-softmax、known-validation 95% coverage、Auto-K 和聚类；CE-only profile 关闭 SupCon、prototype、PU/rejection 及其他辅助目标。三臂之外无超参扫描，未知/测试标签仅用于最终评价。协议见 [`docs/team_a_representation/srd_kd_protocol_20261123.md`](docs/team_a_representation/srd_kd_protocol_20261123.md)。

实现审计确认 SRD 教师 logits 与 teacher classifier 参数均 detach，KD 经 `alpha_kd` 进入总损失，梯度审计统计 student encoder 参数上的 KD 梯度；ResNet-34/18 当前 CIFAR profile pooled feature 均为 512 维。新增公式/梯度/维度单测与 split dry-run 无写入回归测试，`tests/test_uncertainty_kd.py` 为 `25 passed`。预检同时发现原 runner dry-run 在缺失 split 时会写 split，已修正为内存构造，并允许复用已有协议匹配 split；seed `2170` 的 runner dry-run 通过，输出目标为新路径 `team_a_srd_20261123`，本机 CIFAR-100 与 RTX 4060 Laptop GPU 可用。

三臂正式训练、known-only checkpoint 选择、max-softmax 检测、known-validation 95% calibration、candidate pool、Auto-K 与聚类全部完成。标准与 SRD 配置唯一训练差异是 `kd_mode`；standard 与 uncertainty 也仅该字段不同。三臂 calibration acceptance 都为 `0.949176`，rejector inactive。SRD 四 epoch KD loss 为 `2.059221/0.937482/0.760278/0.674810`，student encoder KD gradient norm 为 `14.7992/10.6942/9.2230/8.2236`，分类头更新每 epoch 非零。uncertainty 权重四 epoch 均应用，weight SD `0.22545-0.22596`、ESS fraction `0.95126-0.95149`。

相对 standard-KD，SRD 的 AUROC/AUPR 为 `+0.002328/+0.002088`，FPR95 `-3.467 pp`，unknown rejection `+0.375 pp`，candidate purity `+1.971 pp`；Cluster ACC/ARI `+0.263/+0.823 pp`，NMI `-1.531 pp`，Auto-K error 从 4 降到 2。known-validation within-class cosine distance `0.214449→0.174222`，nearest-center cosine distance `0.176697→0.136102`，center margin `-0.037752→-0.038120` 基本持平且略差；known accuracy `0.705333→0.704667`。因此类内紧致度提升没有伴随局部最近类中心间隔改善。uncertainty-KD 相对 standard 的 AUROC `+0.002022`，但 unknown rejection `-2.775 pp`；NMI `+4.718 pp` 与其余指标未形成足够稳定的联合证据。

随后用新脚本 `scripts/audit_srd_scale_geometry.py` 对 standard/SRD checkpoint 做只读 CIFAR-transform known-validation 审计，3000 个相同验证样本，未使用未知/test 标签。raw feature norm 均值 `30.0581→40.2028`（`+33.7%`），q05/median/q95 均上升；L2 normalized between/total scatter `0.469358→0.492839`（`+0.023481`），与 normalized within-distance 下降同时出现。此结果表明 SRD 的表示信号并非 raw feature norm 缩小，而是 raw magnitude 增长、角向类内紧致度提高、整体 between/total scatter 提高；局部 center margin 仍无改善。该已知验证信号加上 seed2170 多数检测/候选/聚类指标改善、NMI 一项退化，达到“值得确认但不 promotion”的门槛。SRD 不改默认，进入固定 fresh semantic-hard seeds `2171/2172` 确认；规则见 [`srd_kd_protocol_20261123.md`](docs/team_a_representation/srd_kd_protocol_20261123.md)。只确认、不扫描参数；若表示或下游 gate 不通过即冻结。

**跨方法复盘：**近期多种方法的损失确实进入训练并产生 student gradient/update，因此反复无稳定收益主要不是“代码没跑到”。更一致的解释是：这些方法仍在已知类上复制 teacher 预测或改变已知类紧致度，没有直接提供 40 个未知语义类的支持边界/聚类结构；已更正 CIFAR transform 的 teacher 支持几何 AUROC（约 `0.61-0.63`）还低于 student（约 `0.67-0.68`），削弱了 teacher feature geometry 必然可迁移的前提。多个实验呈现排序、固定 coverage 拒识、candidate purity、Auto-K 与 ACC/NMI/ARI 各自变化，说明小的表征位移未必通过整个发现链路。uncertainty 权重有效但 ESS 约 `0.95`，实际重分配温和，而且未被证明与有益 transfer/error 对齐。quality-aware 与 selective confirmation 均体现 seed 敏感；经典 KD 在闭集分类上有效不等于适合 semantic-hard 新类发现。更完整证据、解释边界和下一步建议见 [`kd_method_retrospective_20261123.md`](docs/team_a_representation/kd_method_retrospective_20261123.md)。

按 SRD 固定确认协议，fresh seeds `2171/2172` 的三臂流程已通过 dry-run。运行前核对 output targets 均不存在、CIFAR-100 本地数据可用、GPU 可用、60/40 semantic-hard split 可独立构造；三臂只改变 `kd_mode`，训练预算/known-only checkpoint/calibration/max-softmax/Auto-K/聚类固定，未知标签只用于最终评价。现在启动两 seed 的完整 teacher/student/discovery 运行；不扫描参数，也不覆盖 seed2170 pilot。

### 2026-11-24：SRD cross-network KD 固定确认完成

`2171/2172` 的 standard、SRD、uncertainty 三臂训练、known-only checkpoint、max-softmax 评测、95% known-coverage calibration、候选池、Auto-K 和聚类均正常完成。SRD 机制门通过：两个 seed 每个 epoch 的 KD loss、student encoder KD gradient 和 student update 均为正；教师 logits 与 teacher classifier detach；专项测试 `25 passed`，compileall 通过。逐 seed 原始指标和机器结果见 [`docs/team_a_representation/srd_kd_confirmation_20261124.md`](docs/team_a_representation/srd_kd_confirmation_20261124.md) 与本地 gitignored JSON。

相对同 seed standard-KD，SRD 两 seed 均提升 known-validation normalized between/total scatter（`+0.016440/+0.015459`），表示几何门通过。下游均值差为 AUROC `+0.011523 +/- 0.015905`、unknown rejection `+0.1375 +/- 0.4419 pp`、candidate purity `+0.0251 +/- 0.8087 pp`、Cluster ACC `-0.9304 +/- 1.4824 pp`、NMI `+1.7193 +/- 0.6754 pp`、ARI `-0.6565 +/- 1.3569 pp`；known accuracy 未下降。由于 ACC/NMI/ARI 中只有 NMI 平均非负，未达到预注册的“至少两个聚类指标不下降”确认门。SRD 因此冻结为 opt-in ablation，不改 `kd_mode=standard` 默认，不重复 `2170/2171/2172`，不继续扫 SRD 或 uncertainty 权重。

本阶段结论进一步支持此前复盘：KD 机制可以真实改变学生表示，但已知类紧致度和整体 scatter 的改善并不保证传递到未知候选分区。下一阶段应转向直接约束 known-only 支持边界/分区结构的新假设，并保留 standard-KD、uncertainty-KD 和 SRD 的机制审计边界；未知标签仅用于最终评价。

### 2026-11-24：class-holdout support proxy 预注册与预检

针对近期方法共同的目标错位问题，本阶段尝试把“未知支持边界”转化为 known-only 的训练代理：在每个已知标签 batch 中随机留出 25% 的类别作为 pseudo-novel，仅用其余类别构造 detached cosine support prototypes，并对留出类特征施加 `ReLU(max_similarity - 0.2)` 边界损失。留出类仍由普通 CE 和 standard logits KD 监督；代理只作用于共享 student features，不改 rejector、学生 uncertainty head、最终拒识分数、候选池或聚类算法，也不使用 discovery/test 标签。固定 `alpha_class_holdout_proxy=0.1`、`holdout_fraction=0.25`、`margin=0.2`，不扫描参数。协议见 [`docs/team_a_representation/class_holdout_proxy_protocol_20261124.md`](docs/team_a_representation/class_holdout_proxy_protocol_20261124.md)。

实现新增 shape/比例/边界检查、少于三类时零损失、学生 feature 梯度和 detached support prototype 单测；专项测试 `28 passed`，compileall 通过。runner 新增独立 `ce_class_holdout_proxy` 三臂 profile，并在 dry-run 中核对 standard / class_holdout / uncertainty 只有 treatment coefficient 和 `kd_mode` 发生预期变化。seed `2173` fresh output targets 预检通过，下一步运行单 seed screening pilot；不改默认 `kd_mode=standard`，不覆盖历史实验。

### 2026-11-25：class-holdout support proxy screening pilot 完成

seed `2173` 的 `standard / class_holdout / uncertainty` 三臂已完整完成训练、known-only checkpoint 选择、max-softmax 检测、95% known-coverage calibration、matched candidate pool、Auto-K 和聚类。三臂共用 split-matched teacher、数据划分、训练预算和评测流程；唯一预设训练差异是 `class_holdout` 臂的 `alpha_class_holdout_proxy=0.1`，或 `uncertainty` 臂的 `kd_mode=uncertainty`。未知/test 标签只用于最终评价，未用于训练、checkpoint 选择、阈值校准或参数选择。原始结果保留在 `analysis/team_a_class_holdout_proxy_20261124_s2173.json`，汇总见 [`docs/team_a_representation/class_holdout_proxy_pilot_20261125.md`](docs/team_a_representation/class_holdout_proxy_pilot_20261125.md)。

机制审计通过：standard 与 uncertainty 的 proxy loss、active fraction 和 proxy gradient 全为 0；class-holdout 四个 epoch 的 proxy loss 为 `0.497184/0.430094/0.401969/0.378516`，active fraction 为 `0.2620/0.2579/0.2570/0.2568`，proxy gradient norm 为 `0.173408/0.168570/0.169200/0.168451`，学生更新均非零。因此新增项确实进入共享 student feature objective 并产生梯度，但该事实不等于性能改善。

相对同 seed standard-KD，class-holdout 的 AUROC `+0.000202`、AUPR `-0.000797`、unknown rejection `+0.500 pp`，但 known accuracy `-0.733 pp`、candidate purity `-0.307 pp`，Auto-K 绝对误差 `2→7`；Cluster ACC/NMI/ARI 分别 `+1.600/+0.435/+0.937 pp`，但这组聚类提升伴随候选池纯度下降和错误的 K 估计，不能视为端到端成功。相对 standard，uncertainty 的 AUROC/AUPR `+0.001498/+0.003601`、unknown rejection `+1.025 pp`、candidate purity `+1.029 pp`，但 Cluster ACC/NMI/ARI 为 `-0.476/-2.212/+0.284 pp`，仍未形成稳定新类发现收益。

本轮结论是“机制门通过、效果晋级门未通过”：class-holdout 只在 sampled known support 上施加局部排斥，不能直接定义 40 个未知类的分区，还带来 known accuracy 和 Auto-K 风险；按预注册规则停止参数扫描，不启动 fresh seed `2174`，不改变 `standard-KD` 默认。该方法保留为 opt-in 诊断。下一阶段应研究训练目标与部署 unknown score 的对齐，仍只围绕 standard-KD 表征、uncertainty-KD 额外收益、权重梯度/学生更新和向未知检测/新类发现的传递，不修改其他同学负责的 rejector/聚类算法。

### 2026-11-25：uncertainty-KD score alignment 冻结 checkpoint 审计

为确认此前所有正式运行使用 `max_softmax` 是否掩盖了 uncertainty-KD 的可部署收益，对 class-holdout pilot 中已经完成的 seed `2173` standard-KD 与 uncertainty-KD 学生做只读评分审计。没有重训模型；固定同一 CIFAR transform、split、matched mixed pool、95% known-coverage calibration 和 `open_val_ratio=0`，逐一比较已有 `max_softmax`、`entropy_only`、`energy`、`head_uncertainty` 四种 score mode。该轮跳过聚类，只审计评分通道；所有报告的 `test_labels_used_for_training_or_calibration` 均为 `false`。协议和结果见 [`uncertainty_kd_score_alignment_audit_20261125.md`](docs/team_a_representation/uncertainty_kd_score_alignment_audit_20261125.md) 与 [`uncertainty_kd_score_alignment_audit_20261125_result.md`](docs/team_a_representation/uncertainty_kd_score_alignment_audit_20261125_result.md)。

相对同一 score mode 的 standard-KD，uncertainty-KD 的 AUROC/AUPR、FPR95、known accuracy、unknown rejection 变化分别为：`max_softmax` `+0.001498/+0.003601/-0.300 pp/-0.133 pp/+1.025 pp`；`entropy_only` `+0.001744/+0.005193/-0.017 pp/-0.133 pp/+1.425 pp`；`energy` `+0.001212/+0.003375/+0.833 pp/-0.133 pp/-0.025 pp`；`head_uncertainty` `+0.006369/+0.001191/-0.317 pp/-0.133 pp/+0.025 pp`。当前 head uncertainty 作为独立 unknown score 的绝对效果很弱：standard AUROC `0.476618`、unknown rejection `2.925%`，uncertainty-KD AUROC `0.482987`、unknown rejection `2.950%`。

结论是：没有证据表明 uncertainty-KD 的此前失败主要由 `max_softmax` 评测通道造成；小幅 ranking 改善在 max-softmax 和 entropy-only 下都出现，但 energy 与 head-uncertainty 没有形成一致的下游收益。该轮不晋级任何 score、权重或训练系数，不修改默认 score 或 `standard-KD`；uncertainty-KD 继续作为 opt-in comparison。后续若研究目标对齐，只允许设计 known-only、validation-auditable 的训练目标，并保留 standard-KD/uncertainty-KD 配对控制，先通过梯度门和下游门再考虑 fresh seed。

### 2026-11-25：uncertainty target-repair KD pilot 完成

教师 uncertainty alignment 审计显示，seed `2173` validation 上 uncertainty 对教师分类错误的 AUROC 为 `0.7506`，说明它具有一定质量信号；但既有 `exp(-u)` uncertainty-KD 的有效样本量约为 `0.95`，仅改变 KD 样本总权重，未修正教师错误的软目标。基于此，本轮提出并固定了 target-repair：对已知训练标签 `y` 使用 detached `q=(1-u)p_teacher+u·one_hot(y)`，再计算 `T^2 KL(q||p_student)`；不改变 KD 样本总权重，不把教师 uncertainty、学生 uncertainty、分类熵和最终拒识分数混成一个信号。实现为 opt-in `kd_mode=uncertainty_target_repair`，standard-KD 默认路径不变。机制协议见 [`docs/team_a_representation/uncertainty_target_repair_protocol_20261125.md`](docs/team_a_representation/uncertainty_target_repair_protocol_20261125.md)。

seed `2175` 使用 semantic-hard CIFAR-100 60/40、三臂 `standard / target_repair / uncertainty`、split-matched teacher、四 epoch、known-validation checkpoint selection、known-validation 95% coverage、`max_softmax`、matched discovery pool、Auto-K 和聚类。第一次冻结评测误继承了 `feature_rejector`，已定位为 profile 映射问题并修正；没有重训，复用同一 checkpoint 按正确协议重跑。旧结果保留为审计痕迹，不能用于结论；正确结果见 [`analysis/team_a_uncertainty_target_repair_20261125_s2175_corrected.json`](analysis/team_a_uncertainty_target_repair_20261125_s2175_corrected.json)，汇总见 [`docs/team_a_representation/uncertainty_target_repair_pilot_20261125.md`](docs/team_a_representation/uncertainty_target_repair_pilot_20261125.md)。

target-repair 相对 standard-KD 的 AUROC/AUPR 为 `+0.010968/+0.018895`，未知拒识率 `+3.650 pp`，候选池纯度 `+4.173 pp`，Cluster ACC/NMI/ARI `+1.514/+1.928/+1.752 pp`，已知准确率 `+3.717 pp`；uncertainty-KD 相对 standard 的 AUROC/AUPR 为 `+0.004598/+0.007146`，但未知拒识率下降 `1.850 pp`。target-repair 的四个 epoch repair mean 为 `0.343359/0.343883/0.343901/0.343539`，KD gradient 和 student update 每个 epoch 均非零，机制门通过。

本轮不能只按正向指标晋级：target-repair 的 Auto-K 为 `49`，standard 为 `43`，真实未知类数为 `40`，Auto-K 绝对误差从 `3` 增加到 `9`。因此当前判断为“机制门通过、单 seed 下游信号积极但 Auto-K 风险未解决”：不改默认、不扫描 repair strength，也不重复 `2175`。按照预先固定的门槛，只启动一个新的 semantic-hard seed 做 confirmation，继续保留 standard-KD 与 uncertainty-KD 对照；确认实验必须把 Auto-K 作为明确的端到端门，重复出现数量估计退化则冻结该方法。target-repair 详细协议、结果和限制见 [`docs/team_a_representation/uncertainty_target_repair_pilot_20261125.md`](docs/team_a_representation/uncertainty_target_repair_pilot_20261125.md)。

### 2026-11-25：uncertainty target-repair fresh-seed confirmation 完成

按 pilot 固定门槛，在全新 semantic-hard CIFAR-100 60/40 seed `2176` 完成 `standard / target_repair / uncertainty` 三臂确认。复用匹配的 teacher/student/discovery 配置模板，重新训练 seed-matched teacher 和三臂学生；4 epoch、CE/KD-only、known-validation checkpoint selection、known-validation 95% coverage、`max_softmax`、matched 5400-item pool、Auto-K 和聚类固定。仅 `kd_mode` 不同，未知/test 标签没有用于训练、checkpoint 选择、校准或参数选择。dry-run 验证通过；训练与评估完整结束。全仓测试 `402 passed`，仅一条既有 warning。机器结果保存在本地 gitignored `analysis/team_a_uncertainty_target_repair_confirm_20261125_s2176.json`，逐项机制和评估结果见 [`docs/team_a_representation/uncertainty_target_repair_confirmation_20261125.md`](docs/team_a_representation/uncertainty_target_repair_confirmation_20261125.md)。

target-repair 机制门通过：四 epoch repair mean `0.345782/0.345296/0.344003/0.344693`，KD gradient norm `19.5956/17.0138/15.6579/14.6644`，student classifier update norm `0.03975/0.03026/0.02949/0.02869`；标准与 uncertainty 臂 repair strength 为 0。相对 standard，target-repair 的 AUROC/AUPR `+0.020785/+0.031379`，FPR95 `-1.750 pp`，known accuracy `+2.050 pp`，unknown rejection `+2.475 pp`，候选数 `684→770`、候选纯度 `+6.260 pp`，Auto-K candidate clustering ACC/NMI/ARI `+3.623/+4.455/+5.163 pp`。uncertainty-KD 在此 seed 的 AUROC/AUPR、已知准确率、候选纯度及聚类指标相对 standard 均下降。

进一步的只读 oracle-K 诊断帮助限定了改进边界：target-repair 的 candidate-only oracle ACC/NMI/ARI 优于 standard，但 all-unknown oracle ACC/NMI/ARI `0.435250/0.503920/0.269534→0.421750/0.504103/0.268665` 基本持平或略低。Auto-K 从 `43` 变为 `47`，真实 K=40，绝对误差 `3→7`。结合 seed `2175`，target-repair 在两组划分都提高检测/候选纯度/候选子集聚类，但 Auto-K 误差都变差（`3→9`、`3→7`），而全未知 oracle 聚类没有稳定提升。结论是：uncertainty target repair 的有益作用集中在生成更纯、更易聚类的候选子集；它没有解决未知类覆盖与数量估计，因此未达到端到端晋级门。作为 Team A 分工内的研究结论，target-repair 保留 opt-in ablation，不改默认、不扫系数、不再为相同假设启动更多 seed；Auto-K/聚类算法保持其他组件边界不动。下一阶段需继续寻找能在已知监督下提升学生对未知分布泛化、且不只是扩大候选集的方法，并继续以 standard-KD 与 uncertainty-KD 作匹配对照。完整逐 seed 比较见 [`uncertainty_target_repair_confirmation_20261125.md`](docs/team_a_representation/uncertainty_target_repair_confirmation_20261125.md)。

### 2026-11-25：teacher-error-only target repair 预注册与预检

2175/2176 的 target-repair 都提高了候选纯度但造成 Auto-K 高估，因此本阶段不重复全量 target-repair，也不扫描 repair strength。对 seed `2176` 的冻结 teacher 只读审计显示 uncertainty validation error AUROC `0.7561`，而 true-class confidence AUROC `0.8112`；据此提出更窄的 error-only target repair：teacher-correct 行保留 detached soft target，只对 teacher argmax 错误行使用已知 label 修正。新增 `teacher_error_repair`（错误行 hard repair）和 `uncertainty_error_repair`（错误行 uncertainty-scaled repair）两个 opt-in KD mode，均不改变 KD 样本总权重，不触碰 rejector/Auto-K/聚类。协议见 [`docs/team_a_representation/uncertainty_error_repair_pilot_20261125.md`](docs/team_a_representation/uncertainty_error_repair_pilot_20261125.md)。

在全新 semantic-hard seed `2177` 上预注册四臂 `standard / hard_error_repair / error_repair / uncertainty`。dry-run 已确认四臂、4 epoch、known-only checkpoint selection、梯度审计和统一评测路径；seed split、runs 与 analysis 目标此前均不存在。机制门要求两个 repair 臂每 epoch 都有 teacher-error active fraction、repair mean、KD gradient 和 student update；效果门要求至少一个 ranking/固定 coverage 指标和一个 candidate/cluster 指标改善，同时不能重复两 seed Auto-K 退化。未知/test 标签只用于最终评价。

四臂训练与评测均以退出码 0 完成。机制审计通过：两个 repair 臂每 epoch teacher-error active fraction 均约 `0.332-0.335`；hard repair mean 同值，uncertainty-scaled repair mean 约 `0.110-0.111`；KD gradient 和学生分类头 update 全部非零，uncertainty-KD 权重也逐 epoch 实际应用。完整指标、协议和限制见 [`docs/team_a_representation/uncertainty_error_repair_pilot_results_20261125.md`](docs/team_a_representation/uncertainty_error_repair_pilot_results_20261125.md)，机器 JSON 本地保留于 gitignored `analysis/team_a_uncertainty_error_repair_pilot_20261125_s2177.json`。

相对 standard，hard error-repair 的 AUROC `+0.003487`、unknown rejection `+2.775 pp`、all-unknown oracle ACC/NMI/ARI `+6.675/+2.819/+4.949 pp`，但 known acceptance `-1.700 pp`、候选纯度 `-2.114 pp`，Auto-K 误差 `1→7`。uncertainty-scaled error-repair 的 AUROC/AUPR `+0.002892/+0.008319`、unknown rejection `+4.300 pp`，candidate-only oracle ACC/NMI/ARI `+3.974/+1.041/+4.925 pp`；同时 known acceptance `-2.167 pp`、候选纯度 `-1.362 pp`、Auto-K 误差 `1→4`。相较 hard repair，uncertainty scaling 没有一致优势。结合此前 target-repair seeds `2175/2176` 的 Auto-K 误差分别增加 `6/4`，teacher-error gating 仍未通过端到端门槛。两种 mode 仅保留为 opt-in ablation，不改默认、不扫系数、不重复该假设。该轮支持更窄的结论：检测与候选子集聚类的改善未解决 known coverage、candidate purity 与未知类数量估计之间的冲突；后续只在 Team A 范围内寻找能先由 known-only 表征诊断验证、再进入下游筛选的训练目标。

### 2026-11-25：class-balanced uncertainty-KD 权重机制筛查

此前冻结 teacher 审计发现 uncertainty 与教师错误在类内也有关联，因此先评估“batch 内按已知类别归一化 `exp(-u)`”是否值得进入训练对照。没有启动新训练：对 seed `2173/2176` 冻结 teacher 的 known train/validation 做确定性前向，并按 batch=64、四轮随机重排，比较当前 batch-mean-normalized 权重与候选 class-balanced 权重；unknown/test 标签未参与。新增诊断脚本与单测，不改训练 loss/default KD、拒识分数或其他同学模块。专项测试 `4 passed`。

两 seed 的 within-class error AUROC 分别为 train/validation `0.701/0.711` 和 `0.673/0.688`，说明 uncertainty 除了类别难度差异外也有类内信号；但类别平均 uncertainty 与类别错误率 Spearman 为 `0.723/0.690`、`0.833/0.844`，且 train-validation 类错误排序稳定（`0.947/0.961`）。模拟中约 `34-35%` 的样本曝光所在 batch 对应类别只有单例。当前权重的 batch SD/ESS 为 `0.225/0.951`、`0.189/0.965`（2173/2176 train）；class-balanced 候选变为 `0.111/0.987`、`0.092/0.991`。验证集方向相同。候选会明显抹平权重差异；而本 CIFAR-100 协议的已知类别均衡，没有需要纠正的类别频数不平衡，类别难度本身又与教师错误相关。故不接入训练、不做性能宣称，停止这一候选；保留现有 uncertainty-KD opt-in 规则不变。逐 seed 数值及限制见 [`docs/team_a_representation/class_balanced_uncertainty_weight_audit_20261125.md`](docs/team_a_representation/class_balanced_uncertainty_weight_audit_20261125.md)，原始逐样本审计 JSON 在本地 gitignored `analysis/` 下。

### 2026-11-25：known-label classification view-stability 审计

为判断下一步是否有必要引入新的分类表征目标，先对已有冻结 student 做只读 known-validation 双增强审计。对同一图像独立采样两次仓库现有 CIFAR train transform，记录 shared classification feature cosine、logit 的对称 JS divergence、预测翻转，并按两视图都正确/至少一视图错误分组；unknown/test 标签未加载，未用于训练、校准、checkpoint 或方法选择。新增脚本与单测，专项测试 `2 passed`，没有启动新训练。

错误相关的不稳定性在两个 seed 重复：standard-KD 的 feature cosine 在“至少一视图错误”组相对“两视图正确”组为 `0.9325 vs 0.9560`（2173）和 `0.9285 vs 0.9567`（2176），logit JS 为 `0.0534 vs 0.0178` 和 `0.0529 vs 0.0171`。uncertainty-KD 没有稳定修复该现象：2173 的全体 cosine `0.9475→0.9488` 但预测翻转 `16.10%→17.57%`，2176 的 cosine `0.9457→0.9450`；两 seed 的 JS 都上升。2176 target-repair 的翻转率降至 `16.57%`，但错误组 feature cosine 降至 `0.9222`、JS 升至 `0.0840`，说明其已知准确率/候选改善不是增强不变性改善。

本阶段只得到机制线索，不作下游性能结论。下一阶段可在 Team A 范围内实现一个 default-off 的 known-label classification-view consistency 候选：standard 与 treatment 必须消费完全相同的双视图增强流，唯一新增项是 shared student classification feature 一致性；CE、standard/uncertainty logits KD、teacher detach、checkpoint、拒识和新类发现评测全部固定。先通过 finite loss、student-only gradient、双视图对齐和 coefficient=0 行为的实现门，再决定是否做一个 fresh semantic-hard pilot；不能直接把已有 discovery/mixed-pool consistency 分支当作本问题的答案。

### 2026-11-25：classification-view consistency 实现门

依据双增强审计，新增 default-off 的 `alpha_classification_view_consistency`，只对 known training 的 shared student classification features 计算两视图 cosine consistency；不使用 teacher uncertainty、student uncertainty、unknown/test 标签或 discovery/mixed-pool 标签。新增 `--paired-classification-views`，要求 control 与 treatment 都使用同一 paired augmentation stream，避免 treatment 单独消耗额外随机增强；系数为 0 时保留 paired forward 但一致性项不产生梯度，默认不开启时历史单视图路径不变。

实现门覆盖有限值、shape、zero-batch、student-only gradient、paired epoch 统计和 coefficient=0 inactive 行为，专项测试 `5 passed`，相关 Python 编译通过。训练统计单独记录 `classification_view_consistency`、`classification_view_consistency_applied` 和 `paired_classification_views`，并将实际加权项纳入 encoder gradient audit。当前只完成实现验证，尚未启动正式训练；协议见 [`docs/team_a_representation/classification_view_consistency_protocol_20261125.md`](docs/team_a_representation/classification_view_consistency_protocol_20261125.md)。

随后用已有 seed `2173` teacher 做独立 1-epoch CUDA fit smoke，输出写入新目录 `runs/team_a_classification_view_consistency_smoke_20261125`，未覆盖正式实验。训练和 checkpoint 保存均成功，history 记录 consistency loss `0.050933`、`applied=true`、`paired=true`，best epoch 为 1；该 smoke 未开启 `--audit-loss-gradients`，因此不从它宣称运行时梯度数值，梯度有效性以专项 paired epoch 测试为准。该结果仅证明真实 fit_student 接线可运行，不是性能证据。

### 2026-11-26：classification-view consistency seed2178 screening pilot

为将已知双增强 instability 线索推进到下游验证，runner 增加独立 `ce_classification_view_consistency` profile。seed `2178` dry-run 确认三臂 `standard / view_consistency / uncertainty` 均采用 paired augmentation；仅 `view_consistency` 臂使用固定 `alpha_classification_view_consistency=0.1`。训练为 CE/KD-only、4 epoch、known-validation checkpoint selection；评测为 max-softmax、known-validation 95% coverage、matched 5400 pool、Auto-K 与聚类，未扫描系数。全仓测试 `416 passed`，1 条既有 warning；runner 编译、dry-run 和三臂训练/评测均成功。

机制门通过：view-consistency 每 epoch loss `0.064517/0.055497/0.054377/0.053666`，对应 student feature gradient norm `0.058804/0.047559/0.045826/0.044378`；4/4 epoch 应用 consistency 且 paired-view active。standard/uncertainty 系数保持 0。known-validation 冻结双增强诊断（同一 3000 样本）显示 feature cosine `0.942850→0.946353`、q05 `0.860547→0.869643`，logit JS `0.034074→0.033460`；但 prediction flip `17.833%→18.067%`，未改善预测稳定性。

相对 standard，view-consistency 的 AUROC/AUPR `-0.002791/-0.005211`，FPR95 `+0.283 pp`，known evaluation acceptance `-0.250 pp`，unknown rejection `-0.200 pp`，candidate purity `-1.701 pp`，候选数 `728→735`；Auto-K absolute error `11→2`、NMI `+2.827 pp`，但 clustering ACC/ARI `-0.437/-1.955 pp`，best known-validation accuracy `-0.933 pp`。这是单 seed 混合证据，不改默认。因表示相似度与 Auto-K/NMI 两项信号改善且 known utility 降幅不足 1 pp，依预注册门槛进入一个 fresh seed `2179` 固定系数确认；不扫描 alpha，seed2179 仅作 stop/go，不能回调参数。具体数值、协议和局限见 [`docs/team_a_representation/classification_view_consistency_pilot_20261126.md`](docs/team_a_representation/classification_view_consistency_pilot_20261126.md)；方法协议见 [`classification_view_consistency_protocol_20261125.md`](docs/team_a_representation/classification_view_consistency_protocol_20261125.md)。机器结果保留在本地 gitignored `analysis/team_a_viewconsistency_20261126_s2178.json` 与 `_stability.json`。

### 2026-11-26：classification-view consistency seed2179 confirmation 与停止决定

固定 `alpha=0.1` 的 seed2179 confirmation 已完成，三臂均成功训练、评测并生成机器汇总；没有扫描系数，也没有用未知标签参与训练、校准、checkpoint 选择或方法选择。机制审计通过：view-consistency 每 epoch loss `0.066775/0.056525/0.053023/0.053675`，对应 student-feature gradient norm `0.062176/0.049901/0.046056/0.045331`，4/4 epoch 应用；standard/uncertainty consistency loss 与梯度均为 0，paired views 三臂均启用。

2179 的冻结 known-validation 双增强诊断重复了小幅表征改善：feature cosine `0.943799→0.946012`，q05 `0.859641→0.867986`，prediction flip `18.333%→18.000%`，但 logit JS `0.033808→0.033930` 略差。相对 standard，AUROC/AUPR/FPR95 `+0.002706/+0.001555/-0.600 pp`，unknown rejection `+0.075 pp`，但 candidate purity `-0.114 pp`、best known accuracy `-0.517 pp`；Auto-K error `2→0`，同时 clustering ACC/NMI/ARI `-0.678/-1.612/-0.328 pp`。结合 2178 中检测、候选纯度、ACC/ARI 下降的混合结果，结论是“机制真实生效，但没有稳定端到端收益”。因此 view-consistency 保持 default-off，停止继续扫系数或重复该假设；代码保留作为 opt-in 机制审计工具。详细记录见 [`docs/team_a_representation/classification_view_consistency_pilot_20261126.md`](docs/team_a_representation/classification_view_consistency_pilot_20261126.md)，机器结果为本地 gitignored `analysis/team_a_viewconsistency_confirm_20261126_s2179.json` 与 `_stability.json`。

### 2026-11-26：uncertainty-KD target-alignment 冻结审计

为进一步回答 uncertainty-KD 相对 standard-KD 到底改变了哪些学生表征训练信号，对已有正式 CE-only `42/123/3407` 和本轮 `2178/2179` 的冻结 teacher/student checkpoint 做了只读 known-validation 审计。没有重训；每个 seed 使用相同 3000 个已知验证样本和 CIFAR transform，温度为 2.0，计算逐样本 student-to-detached-teacher logits KL，并按 teacher uncertainty 五分位及 teacher 正确/错误分组。标签只用于事后分组，未用于训练、校准、checkpoint 或参数选择，unknown/test 标签未加载。

相对 standard-KD，uncertainty-KD 的全体 KL 变化在五个 seed 分别为 `-0.00642/+0.16625/+0.08350/-0.00089/+0.02832`，说明没有稳定的全局 target alignment 改善；teacher-error 组变化为 `-0.01070/+0.26661/+0.16092/-0.01617/+0.05559`，同样随 seed 改变。更稳定的模式是按 uncertainty 重分配了目标跟随程度：最高 uncertainty 五分位的 KL delta 在五个 seed 都为正（`+0.05911/+0.27231/+0.22076/+0.08501/+0.12443`），最低五分位在 `4/5` 个 seed 为负。也就是说，当前 `exp(-u)` mean-normalized 权重确实让学生更少跟随高不确定性 teacher target，但没有给出替代目标或未知类分区；它是有效的重加权机制，不是稳定的表征改善机制。

该结果解释了为什么此前反复观察到“KD 梯度非零、权重非均匀，但下游收益不稳定”：主要限制在 target definition 与向未知类发现的迁移，而不是代码未生效或权重没有进入总损失。结合 target-repair/teacher-error-repair 已分别在部分 seed 改善候选质量但重复造成 Auto-K 退化，本轮不再扫描 weighting function，不修改 standard-KD 默认，也不启动新的无明确目标的训练。完整审计见 [`docs/team_a_representation/uncertainty_kd_target_alignment_audit_20261126.md`](docs/team_a_representation/uncertainty_kd_target_alignment_audit_20261126.md)，机器结果为本地 gitignored `analysis/team_a_formal_ce_kd_s42_kd_alignment_20261126.json`、`s123`、`s3407` 及 `team_a_viewconsistency_2178/2179_kd_alignment.json`。

### 2026-11-26：teacher-confidence target-repair KD screening

针对当前 KD 的核心问题不是“权重是否生效”，而是高不确定/低可信 teacher target 缺少替代目标，本轮筛选一个与 uncertainty-weighting 不同的 known-label target correction：`q=p_teacher(y|x)*p_teacher_T+(1-p_teacher(y|x))*one_hot(y)`。teacher 的真实类置信度和软目标均 detach；该方法改 KD target、不改样本权重，不涉及拒识器、候选规则或聚类算法。实现为 default-off 的 `confidence_target_repair`，标准 `standard-KD` 路径和默认值不变。固定协议与结果见 [`docs/team_a_representation/confidence_target_repair_pilot_20261126.md`](docs/team_a_representation/confidence_target_repair_pilot_20261126.md)。

seed `2180` 的 fresh semantic-hard CIFAR-100 60/40 screening 完成，三臂为 standard / confidence-repair / uncertainty；split-matched teacher、4 epoch CE/KD-only、known-validation checkpoint、max-softmax、95% known coverage、matched 5400 pool、Auto-K 与聚类匹配。配置门检查只有 `kd_mode` treatment 差异，以及路径和结果派生的检查点字段。未知/test 标签未用于训练、选点、校准或 treatment selection。confidence-repair 四 epoch 均实际应用，硬标签混合系数均值约 `0.421`，KD gradient norm `27.0108/26.1421/24.5654/23.4550`，学生分类器更新范数 `0.040738/0.030968/0.030424/0.029520`；standard/uncertainty 的 repair 系数为零。全仓测试 `419 passed`，仅一条既有 warning。

相对 standard，confidence-repair 的已知准确率 `+0.650 pp`、未知拒识率 `+2.750 pp`、Auto-K 绝对误差 `3→2`，Auto-K 候选聚类 ACC/NMI/ARI `+2.070/+1.665/+2.980 pp`，all-unknown oracle ACC/NMI/ARI `+0.725/+1.203/+2.531 pp`；但 AUROC/AUPR `-0.008467/-0.012578`、FPR95 `+1.150 pp`、候选纯度 `-1.956 pp`，候选数 `740→944`。uncertainty-KD 的 AUROC/AUPR 略好，拒识率基本相当，confidence-repair 的候选聚类 ACC/NMI/ARI 较高。单 seed 的结论是“机制真实生效，发现端存在积极信号，但检测排序与候选纯度退化”，不能宣称方法全面有效，也不改默认或扫描系数。由于 Auto-K/三项候选聚类均改善且 known accuracy 未降，进行一次固定 fresh-seed confirmation；若联合发现信号不能复现，或检测/纯度出现实质回退，则停止该假设。具体门槛和限制见阶段报告。机器 JSON 位于 gitignored `analysis/team_a_confidence_target_repair_20261126_s2180.json`，原始训练历史与 checkpoint 位于 gitignored `runs/team_a_confidence_target_repair_20261126_s2180_*`。

按固定规则完成 fresh seed `2181` confirmation；协议和逐 seed 结果追加于同一阶段报告。confidence-repair 机制再次通过：硬标签系数 `0.427448/0.429332/0.428607/0.427599`，KD gradient `28.6109/26.1303/24.9846/23.9036`，classifier update `0.040138/0.030589/0.029762/0.029922`。但相对 standard，AUROC `-0.002716`、FPR95 `+3.533 pp`、unknown rejection `-0.600 pp`、candidate purity `-0.227 pp`，候选聚类 ACC/NMI/ARI `-0.873/-0.465/-0.529 pp`；AUPR `+0.005396`，Auto-K error `6→2`。All-unknown oracle ACC/NMI/ARI `+2.750/+1.946/+2.117 pp`，与 2180 一样三项均正，但这是事后 full-unknown 诊断，并未传递到候选子集。两 seed 候选聚类只有 2180 提升，2181 三项均下降；AUROC 和 purity 均两 seed 下降。结论：存在重复的 global representation oracle 信号，但端到端传递门失败。冻结该方法为 opt-in，不再扫 strength、不再重复该假设、不改 standard 默认。下一步先围绕 Team A 的 known-only 目标与全局类结构关系做可审计诊断，再决定是否提出不同训练目标；拒识、候选、Auto-K 与聚类算法均不修改。机器 JSON 为本地 gitignored `analysis/team_a_confidence_target_repair_confirm_20261126_s2181.json`，记录见 [`docs/team_a_representation/confidence_target_repair_pilot_20261126.md`](docs/team_a_representation/confidence_target_repair_pilot_20261126.md)。

随后对 2180/2181 的 frozen teacher 做只读 true-class probability 审计，避免把 max-softmax confidence 与 confidence-repair 系数混淆。known-validation 上 `1-p_teacher(y|x)` 识别 teacher error 的 AUROC 为 `0.9945/0.9949`，而 max-softmax confidence 的对应 AUROC 为 `0.8233/0.8099`；正确/错误样本的平均 repair strength 为 `0.1777/0.9054` 与 `0.1891/0.9092`。这证明 repair coefficient 是很强的已知标签质量信号，且实现确实针对 teacher 错误行强力回归真实标签；但两 seed 下游候选 purity/cluster 仍未稳定改善，限制在 target correction 向 unknown candidate pipeline 的传递，而非信号无效。审计扩展只读、未用于训练或选择，专项测试 `6 passed`，结果为本地 gitignored `analysis/team_a_confidence_teacher_uncertainty_alignment_20261126_s2180_true_class.json` 和 `_s2181_true_class.json`。不再扫描 strength 或重复该假设。

在相同两个 seed 上补做 known-validation 全局几何审计，比较 standard / confidence-repair / uncertainty 三个冻结学生的类内余弦距离、最近类中心距离、center margin 和 between/total scatter。confidence-repair 的 raw feature norm 分别增加 `+5.083/+3.708`，但 normalized within distance 变化为 `+0.003652/-0.001323`，between/total scatter 变化为 `-0.015946/-0.003624`；uncertainty-KD 的 within distance 变化为 `-0.002274/-0.003194`，scatter 变化为 `+0.006392/+0.001671`。因此 confidence-repair 主要改变特征尺度，未稳定改善已知类全局分离；uncertainty-KD 只有小幅几何变化。该审计支持“oracle full-unknown 正向不等于 candidate pipeline 正向”的解释，不启动新的无明确目标训练。脚本 `scripts/audit_srd_scale_geometry.py` 已泛化为可审计多个 student arm，专项测试 `1 passed`；全仓测试随后为 `422 passed`，仍一条既有 warning。机器输出为本地 gitignored `analysis/team_a_confidence_geometry_20261126_s2180.json` 和 `_s2181.json`。
### 2026-11-28：teacher `alpha_unc` shared-encoder ablation

为检验 teacher uncertainty auxiliary loss 是否通过共享 encoder 损害分类能力，完成 fresh semantic-hard CIFAR-100 60/40 seed `2183` 的 `alpha_unc=0.0/0.1` 配对训练。两臂 ResNet-34、ImageNet 初始化、15 epochs、27,000 known-train rows、batch 64、AdamW、学习率 `0.001`、CIFAR transform、seed/data order 和其余损失设置匹配；配置审计仅发现 treatment、本臂输出/checkpoint 路径及派生 `best_val_known_acc` 不同。两臂均以 epoch 14 checkpoint 结束。评估脚本只实例化 known train/validation，没有迭代 unknown/test 样本，未训练学生。协议和解释见 [`teacher_uncertainty_shared_encoder_ablation_protocol_20261128.md`](docs/team_a_representation/teacher_uncertainty_shared_encoder_ablation_protocol_20261128.md)，机器结果保存在本地 gitignored `analysis/team_a_teacher_uncertainty_shared_encoder_ablation_s2183.json`。

`unc_off` 相对 `unc_on`：known-validation accuracy `+2.60 pp`，但 NLL `+0.1757`（变差）；known-train accuracy `+5.90 pp`，train NLL `+0.1895`（同样变差）。因此预注册的 accuracy 与 NLL 双改善门失败。为解释指标分歧，继续在相同冻结预测上计算 15-bin ECE、multiclass Brier 与按 top-1 正误分组 NLL，没有拟合温度或重训。验证 ECE `0.1738→0.1931`、Brier `0.5273→0.5652`，uncertainty-on 均更差；误分类比例 `35.43%→38.03%`，但错误样本 NLL `5.3277→4.5134`，正确样本 NLL `0.1291→0.1273` 基本相同。整体 NLL 变好主要对应错误时真类概率惩罚较不极端，而不是通用校准改善。训练集同样呈现错误组 NLL 降低、较差 ECE/Brier 和较低准确率。该诊断使用按同一 known-validation accuracy 选出的 checkpoint，ECE 固定分箱且单 seed，故只作描述；机器报告为本地 gitignored `analysis/team_a_teacher_uncertainty_shared_encoder_calibration_s2183_v2.json`。不据此启动 KD 或温度扫描。

### 2026-11-28：冻结预训练 teacher encoder pilot（seed 2184）

针对前序审计中 teacher 训练/验证差距大、延长训练及 KD target/weight 改动未稳定传递收益的问题，本轮没有再增加 KD 变体，而是比较 ImageNet 预训练 ResNet-34 全量微调与冻结 encoder、仅训练分类/uncertainty heads。两臂共用 semantic-hard CIFAR-100 60/40 seed `2184`，训练配置一致（15 epochs、27,000 known-train、batch 64、AdamW、相同初始化/数据顺序/损失）；配置差异仅为 `freeze_encoder` 与其必要的 `freeze_bn_stats`，另有输出路径及派生 checkpoint 指标。两臂分别在 epoch 12/13 选出 checkpoint。known-only evaluator 使用 27,000 known-train 与 3,000 known-validation 样本，没有实例化 test split、迭代 unknown/test，也没有训练学生或使用 unknown 指标选择。协议、门槛及解释见 [`teacher_frozen_encoder_pilot_20261128.md`](docs/team_a_representation/teacher_frozen_encoder_pilot_20261128.md)；逐项机器报告为本地 gitignored `analysis/team_a_teacher_frozen_encoder_s2184.json`，训练配置、历史和 checkpoint 在对应 gitignored `runs/team_a_teacher_frozen_encoder_s2184_*`。

冻结臂相对微调臂 known-validation accuracy `+0.87 pp`（`0.6080→0.6167`）、NLL `-0.2206`（`1.7387→1.5181`）、ECE `-0.0595`、Brier `-0.0331`，通过预注册 accuracy+NLL 门槛；但 known-train accuracy `-11.38 pp`，且 known-validation 类内余弦距离恶化 `0.1757→0.2975`、最近异类中心距离缩小 `0.1137→0.0922`。因此不能把结果概括为表征整体改善，更可能是训练拟合/正则化与概率质量的取舍，几何证据提示蒸馏迁移可能无益。单 split 结果只允许进入一个新的学生转移 pilot，不足以改默认 teacher 或宣称未知检测/新类发现改善；下一实验应固定学生 recipe，对照 CE、微调 teacher 的 standard KD、冻结 teacher 的 standard KD，并先报告 known-only 结果。

### 2026-11-28：冻结 teacher 到学生的 standard-KD 转移 pilot（seed 2184）

为检验冻结 teacher 的验证集优势能否传给学生，完成三臂 known-only 对照：CE-only、微调 teacher 的 standard-KD、冻结 encoder teacher 的 standard-KD。三臂共用 semantic-hard CIFAR-100 60/40 seed `2184`、27,000 known-train、3,000 known-validation、ResNet-18、4 epochs、相同初始化/数据顺序/优化器和 known-accuracy checkpoint 规则；所有其他 student auxiliary loss、feature KD、uncertainty-KD、拒识 KD 和 matched discovery pool 均关闭。teacher 不重训，runner 记录并校验两个 teacher checkpoint 的 SHA-256。未知/test 数据没有用于训练或选择，结果文件和训练目录在 gitignored 的 `analysis/team_a_frozen_encoder_student_transfer_20261128_s2184.json` 与 `runs/team_a_frozen_encoder_student_transfer_20261128_s2184_*`。

冻结 teacher KD 相对微调 teacher KD：known-validation accuracy `+0.83 pp`（`72.27%→73.10%`），NLL `-0.0408`（`0.9478→0.9070`）；但相对 CE-only 仍为 accuracy `-1.87 pp`、NLL `+0.0593`，promotion gate 失败。几何相对 CE 的变化为类内余弦距离 `+0.0140`、between/total scatter `-0.0383`，不是表征整体改善。机制审计显示两种 KD 的有效 KD loss、KD 梯度和学生分类器更新在四个 epoch 均为正；冻结 teacher KD 梯度范数为 `13.6630/10.9509/9.9577/9.4937`，因此不是 KD 未进入总损失。结论是冻结 teacher 能部分减轻 KD 伤害，但没有解决 standard-KD 低于 CE 的核心问题；停止该分支，不做未知检测、聚类、权重扫描或默认值修改。下一步只做 known-only 的 target/optimization alignment 审计，任何新 KD target 先过同一已知类迁移门。

### 2026-11-28：单点 KD 系数缩放 pilot（seed 2184）

冻结 teacher 对照的梯度审计显示 KD 与 CE 梯度余弦为正，但 KD 梯度量级持续高于 CE；此前没有 `alpha_kd=0.5` 的正式转移结果。因此本轮只增加一个预注册单点 `alpha_kd=0.5`，不扫描系数、不改 target、不使用未知/test 数据。复用 seed `2184` 的 fine-tuned teacher、semantic-hard split、ResNet-18 四 epoch 配方，以及已有 CE-only/standard-KD checkpoint 作为只读参照；新 runner 只训练一个 scaled arm，并核对 27,000/3,000 known 行、checkpoint selection 和 KD 机制。

scaled-KD 的 known-validation accuracy/NLL 为 `74.93%/0.8876`，CE-only 为 `74.97%/0.8478`，standard-KD 为 `72.27%/0.9478`。相对 standard-KD，accuracy `+2.67 pp`、NLL `-0.0603`；相对 CE，accuracy `-0.03 pp`、NLL `+0.0398`。between/total scatter 为 `0.4604`，略低于 CE 的 `0.4619`。四个 epoch 的有效 KD loss、KD 梯度和学生分类器更新均非零，KD 梯度范数为 `11.8391/10.1701/9.1022/8.5686`，不是接线失败。单 seed 结果支持“降低 KD 贡献可显著减轻 standard-KD 伤害”，但不支持立即修改默认或进行未知检测。协议和详细结果见 [`kd_scale_transfer_pilot_20261128.md`](docs/team_a_representation/kd_scale_transfer_pilot_20261128.md)，机器结果为本地 gitignored `analysis/team_a_kd_scale_transfer_20261128_s2184_alpha0.5.json`。下一步只在一个 fresh semantic-hard seed 固定复核 `alpha_kd=0.5`，不再在 2184 上调系数。

### 2026-11-28：固定 KD 系数确认（seed 2185）

为检验 `alpha_kd=0.5` 是否只是 2184 的偶然结果，按预先固定的协议在新的 semantic-hard CIFAR-100 60/40 seed `2185` 上重新训练一个 15-epoch fine-tuned ResNet-34 teacher，以及匹配的四 epoch ResNet-18 CE-only、standard-KD (`alpha=1.0`) 和 scaled-KD (`alpha=0.5`) 学生。三臂共用 27,000/3,000 known train/validation 行，使用 known-validation accuracy 选点；unknown/test 样本和标签未用于训练或选择。学生配置中除 `alpha_kd` 外一致，其他辅助损失系数均为 0。

确认结果支持降低 KD 贡献：scaled-KD 相对 standard-KD 的 known-validation accuracy `+2.00 pp`（`70.07%→72.07%`），NLL `-0.0741`（`1.0676→0.9935`）；相对 CE-only 仍低 `1.73 pp`、NLL 高 `0.0454`。scaled-KD 的 normalized within-class distance `0.2192`，nearest-center distance `0.1878`，between/total scatter `0.4533`；其中前两项优于 standard-KD，scatter 也高于 CE 和 standard-KD，但这只说明已知类表征出现积极信号，不能替代未知发现评测。

机制审计通过：scaled-KD 四个 epoch 的有效 KD loss 为 `2.0075/1.2234/1.0523/0.9307`，有效 KD gradient norm 为 `12.0049/10.6436/9.8628/8.8973`，学生分类器更新均为正；standard-KD 的对应项也均非零。结合 2184 与 2185，固定 `alpha_kd=0.5` 已从单 seed pilot 升级为两 seed known-only 候选，但仍未超过 CE，因此不修改默认、不扫描更多系数，也不进入未知检测/聚类。详细协议和结果见 [`kd_scale_confirmation_20261128.md`](docs/team_a_representation/kd_scale_confirmation_20261128.md)；机器结果在本地 gitignored `analysis/team_a_kd_scale_confirmation_20261128_s2185.json`。

### 2026-11-29：KD 缩放误差归因审计（seed 2185）

为判断 `alpha_kd=0.5` 的恢复是否来自减少错误 teacher target 的跟随，对已有 CE-only、standard-KD 和 scaled-KD 冻结 checkpoint 做 known-only 逐样本审计。使用同一 3,000 个 known-validation 样本，按 teacher-correct/error 和 teacher uncertainty 五分位分组，报告学生 accuracy、NLL、teacher-student KL 与 top-1 agreement；没有训练、调参、checkpoint 选择，也没有加载 unknown/test 数据或标签。

结果支持“减少错误 target 跟随”的解释。teacher-error 子集上，scaled-KD 相对 standard-KD accuracy `+4.39 pp`、NLL `-0.1756`；teacher-correct 子集也有 `+0.49 pp` 和 `-0.0098` 的改善。高不确定性 Q5 的 teacher error rate 为 `64.50%`，scaled-KD 相对 standard-KD accuracy `+3.33 pp`、NLL `-0.0818`。但 scaled-KD 在 teacher-error 子集仍比 CE-only 低 `6.45 pp`，说明减小系数只能缓解错误 target 的伤害，不能替代正确 target。

首次运行因复用的通用校验器错误要求 teacher/student 的 `open_val_ratio` 元数据相同而在评估前停止；修正为校验共同数据协议后成功完成。该字段差异是 teacher 与 known-only student 角色不同造成的预期差异，不改变实验结果。审计脚本和解释见 [`kd_scale_error_alignment_audit_20261129.md`](docs/team_a_representation/kd_scale_error_alignment_audit_20261129.md)，机器结果为本地 gitignored `analysis/team_a_kd_scale_error_alignment_20261129_s2185.json`。结论是不再扫描 KD 系数；下一步先审计 teacher 是否提供 CE 之外的互补排序信息，再决定是否设计新的 KD target。
# 2026-11-29：CR-KD 文献筛查与 Team A 边界判断

针对 seed 2185 的固定 `alpha_kd=0.5` 虽改善 standard-KD、但仍低于 CE，且错误 teacher 子集仍未恢复到 CE 的现状，定向核查 Gu et al. ICCV 2023《Class-relation Knowledge Distillation for Novel Class Discovery》（arXiv:2307.09158）及作者公开仓库。该方法在发现阶段保留 novel samples 对 known 类别的预测关系，并按语义相似性自适应加权；它不同于当前已覆盖的已知样本 logits/feature/center/batch-distance KD 和 teacher-error/confidence 修正。

关键范围判断：作者 README 和训练入口将该机制用于 discovery training，依赖无标签发现样本及其随训练变化的分配，故不作为 Team A 已知分类蒸馏新变体直接实现，避免侵入另一并行工作流或重复其工作。将文献候选交由 discovery 方向协调核对；作者仓库未识别到 license 元数据，不复制或 vendoring 代码。今天只进行文献/代码阅读，无本地代码、配置、模型或实验产物变化，无训练运行。

决定：不启动 CR-KD 训练。Team A 现阶段不再对相同教师/检查点重复做 KD 系数、温度、不确定性或 target-repair 扫描。若继续独立工作，先提出一个与已测因素不同、可由 known-only 门槛证伪的 teacher/representation 假设；任何教师配方变化须与匹配 CE/KD 学生分开评估，不能只凭单次 known-validation 增益宣称新类发现收益。详情见 [`literature_screen_20261129.md`](docs/team_a_representation/literature_screen_20261129.md)。

### 2026-11-29：teacher calibration KD 文献筛查与已知集诊断

继续核查 Kim et al., “The Role of Teacher Calibration in Knowledge Distillation,” IEEE Access 2025，arXiv:2508.20224。论文对 teacher logits 单独做温度缩放（CIFAR-100 固定 calibration factor 1.5，而 student KD 温度为 4），不是单纯调节 KD loss 系数；论文的闭集分类结果说明该想法值得识别，但没有证明 semantic-hard 新类发现收益。代码审计确认当前 `novel_discovery/uncertainty_kd.py` 对 teacher/student 使用共享 KD temperature=2；`train.py --temperature-calibration` 则是训练后下游分数校准，不是 teacher-target 校准。

为判断在当前教师上是否仍有明显未处理的过置信，只对冻结 seed 2185 ResNet-34 teacher 做只读 known-validation 诊断（3000 行、确定性 CIFAR transform、known-filtered 数据集；没有实例化或迭代 unknown/test 数据）。原始温度 1/论文温度 1.5/当前 KD 温度 2/若将 1.5 叠加到 2 后的有效温度 3，top-label ECE 分别为 `0.1914/0.0869/0.0370/0.2053`，NLL 为 `1.8603/1.5142/1.4618/1.6539`，Brier 为 `0.5778/0.5334/0.5245/0.5802`，top-1 均为 `61.23%`（标量温度保持 argmax 不变）；classwise ACE 的温度排序略不同（`0.00727/0.00670/0.00705/0.01058`）。该诊断没有拟合或选择温度，也未训练学生。

判断：现用温度 2 已在此 split 上大幅缓解 raw teacher 的 top-label 过置信；若把固定 1.5 再叠到 T=2，会导致明显欠置信和 NLL/Brier 恶化。单一弱教师 split、不同校准指标的分歧，以及现有“停止温度扫描”的规则，不支持机械移植论文或启动重复温度实验。因此本轮只记录筛查，不改代码/默认值、不跑训练。详细论文机制、审计边界、指标定义和限制见 [`teacher_calibration_kd_literature_screen_20261129.md`](docs/team_a_representation/teacher_calibration_kd_literature_screen_20261129.md)。

后续只读源码筛查没有发现当前 `fit_teacher` 中已实现 MixUp/CutMix 的开关。论文中 MixUp teacher 同时改变了准确率与训练 recipe，不能作为纯校准因素照搬；已有教师训练预算对照也显示延长当前 recipe 未让 KD 学生超过 CE。因此若未来考察 MixUp teacher，应先作为独立 teacher-recipe 假设通过 known-only 质量门，再测学生转移，而不是混入本次温度校准筛查。该候选当前不触发实现或训练。
# 2026-11-29：注册 MixUp teacher known-only pilot，训练尚未开始

针对当前 Team A teacher 的 known-class 能力瓶颈，完成了 MixUp teacher 单因素
候选的损失语义审计与最小实现。配对对照固定为 CE + `alpha_unc=0.1` teacher 与
MixUp soft-label CE + 相同 confidence uncertainty loss；MixUp 置信目标按两份真实类
概率的凸组合定义。为保持单因素归因，硬标签辅助损失在 MixUp 模式下会被拒绝。

特别为两臂启用 CIFAR known-only loader，避免通用 bundle 创建 unknown-pool/test 数据集。
seed `2186` 的 semantic-hard split 已生成并固定，已核对 60 known / 40 novel，known
train/validation 分别为 `27,000/3,000`。协议和晋级/停止门槛见
[`teacher_mixup_known_only_pilot_protocol_20261129.md`](docs/team_a_representation/teacher_mixup_known_only_pilot_protocol_20261129.md)。

协议注册时尚未启动 teacher 训练；当时没有学生迁移，也没有使用未知/test
指标。专项 MixUp 测试 `9 passed`，整个 `tests/test_core_behaviors.py` 测试文件
`333 passed`（一次新增预检断言在首轮测试暴露出 parser 字段边界，修正后专项测试
通过；完整文件随后复跑确认），编译和 `git diff --check` 通过。下一步仅在检查两臂
配置/输出目录后运行 known-only teacher quality pilot；未过预注册门则停止，不启动学生。

CE + confidence-uncertainty teacher 基线已完成 seed `2186` 的 15 epochs，best epoch
`13`，known-validation accuracy `65.17%`。训练配置确认 27,000 known-train / 3,000
known-validation、`alpha_unc=0.1`，MixUp 与其余辅助目标关闭。独立 checkpoint 审计只构造
known-only bundle，得到 accuracy `65.17%`、NLL `1.4946`、Brier `0.5057`、ECE15
`0.1487`；geometry 的 `feature_within_mean=0.1900`、`nearest_center_distance=0.1357`、
`center_margin=-0.0542`。这些是 MixUp 臂前的冻结参考值，不做阈值调整。

第一次启动因 teacher parser 无 `open_val_ratio` 而在分配数据/模型前失败；修正为
known-only 检查用默认值后重启，正式有效运行完成。该修复以及对照训练与 MixUp 结果
一同纳入本阶段。

### 2026-11-29：MixUp teacher known-only pilot 结果与停止决策

完成 MixUp α=`0.2` 的 15-epoch teacher 臂，最佳 epoch `11`、历史 best known-validation
accuracy `63.33%`。训练记录中的 15 个 epoch 均有 `mixup_alpha=0.2`，平均 λ 在
`0.4623–0.5251`，不存在退化到单一图像的迹象。两臂配置除 MixUp 因子及派生的路径/结果
字段外匹配；known-only 标记、confidence uncertainty 目标与硬标签辅助损失禁用均通过审计。

新增只读复现脚本 `scripts/audit_teacher_mixup_known_only.py`。它校验 split SHA-256、两边
checkpoint 类列表、训练历史、配置不变量和相同 validation row identity，然后只构造
known-filtered CIFAR-100 train-source validation subset（`include_unknown=False`）。使用与训练
验证相同的 batch size 64 得到：

| known-validation 指标 | CE + confidence-unc control | MixUp α=0.2 | MixUp − control |
|---|---:|---:|---:|
| accuracy | 0.6517 | 0.6333 | −1.83 pp |
| NLL | 1.4946 | 1.4256 | −0.0690 |
| Brier | 0.5057 | 0.4964 | −0.0093 |
| ECE15 | 0.1487 | 0.0387 | −0.1100 |
| normalized within-class cosine distance | 0.1900 | 0.2125 | +0.0225 |
| normalized between/total scatter ratio | 0.4052 | 0.3679 | −0.0373 |

NLL、Brier 和 ECE 有改善，但准确率没有达到预注册的 `+1.0 pp`，within geometry 回退
超过 `0.02`，between/total scatter 也下降超过 `0.02`；provenance 门通过，整体晋级门失败。
因此按方案停止，不启动任何学生 KD，不扫描 MixUp α，不读取/评估 unknown 或 test。校准改善
是诊断发现，不覆盖预注册主要门槛，也不说明 MixUp 在其他设置中无效。完整机器可读报告：
`analysis/team_a_teacher_mixup_pilot_20261129_s2186_known_only.json`。

### 2026-11-30：ReLKD 文献与代码去重审计

针对当前 Team A 不宜继续在相同 teacher/checkpoint 上扫描 KD 系数、温度或 target repair 的结论，筛查 Zhou et al. ECAI 2025《ReLKD: Inter-Class Relation Learning with Knowledge Distillation for Generalized Category Discovery》（arXiv:2512.07229）及作者公开 README/仓库文件树，并核对本地损失实现和 Team A 协议。ReLKD 用 coarse-grained 模块捕获层级类别关系，再向 target-grained 表征蒸馏；它不等同于本地 `relational_distance_distillation_loss` 的 batch 内 pairwise feature-distance transfer。本地已知标签 superclass SupCon 同样不是 coarse-to-target 蒸馏。

但 ReLKD 的关系机制服务于含无标签 known/novel 混合数据的 GCD 发现阶段。若将其塞入当前 known-only teacher/student 实验，必须另造 coarse relation 来源，不能视为忠实复现；若落在 discovery pipeline，则需与并行负责者协调并先排除重复。GitHub license API 未找到 license 文件（404），公开文件树亦未列出 `LICENSE`，本阶段不复制/引入其代码。

决定：不在 Team A 实现或启动 ReLKD 训练；记录为 discovery 方向候选，交由对应工作流确认是否已有层级关系机制。今天只做文献、仓库元信息与本地代码审阅，无代码/配置/模型改动、无训练运行。详细对照、边界与局限见 [`relkd_literature_screen_20261130.md`](docs/team_a_representation/relkd_literature_screen_20261130.md)。

### 2026-11-30：known-only 细类/粗类一致性冻结审计

为检验是否能从当前 teacher 得到新的粗类蒸馏信号，复用 seed `42/123/3407` 的冻结 formal teacher 与 CE-only 学生，在各自 semantic-hard known-validation 上做只读 taxonomy consistency 诊断。使用 known-only CIFAR-100 train-source validation，`include_unknown=False`，每 split 3000 条；按 split `fine_to_coarse` 将每组三个已知细类 softmax 概率求和得到 coarse 概率。没有实例化/遍历 unknown 或 test 数据，也未将标签/结果用于训练、校准、checkpoint 或方法选择。三个语义类划分互相重叠，故只视为描述性配对结果。

CE-only 的 fine/coarse accuracy 为 seed 42 `71.53%/80.60%`、123 `72.53%/80.47%`、3407 `71.60%/80.40%`。其 fine 错误中仍预测对 coarse superclass 的比例为 `33.26%/30.95%/32.16%`，相当于全部验证样本的 `9.47%/8.50%/9.13%`。Teacher coarse accuracy 仅 `59.53%/65.43%/61.07%`，coarse NLL `1.5865/1.1998/1.4134`，明显弱于 CE-only 的约 `0.63` NLL。因此拒绝从当前 teacher 蒸馏 coarse 关系。简单 coarse CE 虽可强化 superclass 归类，却没有明确路径解决 semantic-hard 的同 superclass 细类边界；本诊断不足以支持其训练 pilot。已有 rejection superclass SupCon 失败也不作为重复重跑理由。

新增只读 runner `scripts/audit_known_taxonomy_consistency.py` 和测试 `tests/test_known_taxonomy_consistency.py`，机器报告保存在 git-ignored `analysis/`。首轮单测发现 coarse NLL 布尔索引维度 bug，在报告生成前修复；随后专项测试通过。无训练代码/默认配置/checkpoint 改动。详细数值、边界与决策见 [`known_taxonomy_consistency_audit_20261130.md`](docs/team_a_representation/known_taxonomy_consistency_audit_20261130.md)。

### 2026-12-01：RandAugment teacher known-only pilot 收尾

完成预注册的 semantic-hard CIFAR-100 seed `2187` 单因素对照：control 使用原 CIFAR augmentation，treatment 使用 `RandAugment(num_ops=2, magnitude=9)`；两臂均为 known-only、27,000/3,000 train/validation、ResNet-34 pretrained、15 epochs、`alpha_unc=0.1`。控制臂 best epoch `12`，known-validation accuracy `59.77%`；RandAugment 臂 best epoch `14`，accuracy `63.87%`（`+4.10 pp`）。

只读审计报告为 `analysis/team_a_teacher_randaugment_20261130_s2187_known_only.json`，split SHA-256 为 `93B7D521DA352B6B562658B7A07D5B69B3BADF0478A431E0350DC22FD4F33BE0`。RandAugment 相对 control 的 NLL `+0.1030`、normalized within-class geometry `+0.0407`、between/total scatter `−0.0257`，均超过预注册门限；Brier/ECE 虽改善，但为描述性指标。provenance 通过，且未构造/遍历 unknown/test 数据。

按停止规则，本 recipe 不晋级：不训练 student、不扫描增强强度/操作数、不读取 unknown/test 指标，也不修改默认配置。代码、协议、审计脚本和机器报告保留，明日从此状态继续。

### 2026-12-02：EMA→student 迁移筛查完成并停止

实现迁移 runner，并给 `train_student` 增加 opt-in `--known-only-student-data`，避免通用
bundle 在 CE/KD 训练中构造 unknown pool/test。完成 Python 编译、`git diff --check` 和
`tests/test_core_behaviors.py`（336 passed）；dry-run 确认三臂、seed 2189、27,000/3,000
known train/validation、4 epochs、每轮 422 batches、零 teacher-fit calls，CUDA 可用。

首轮暂停时 CE-only 与 standard-KD/online 两臂已完成，EMA-KD 臂未完成。之后通过 runner 的
`--resume` 安全复用前两臂，仅续跑缺失 EMA-KD 臂；要求原 split、online/EMA teacher 哈希和已完成
臂配置吻合，并拒绝部分/歧义产物。三臂最终均完成四轮，checkpoint 重载审计使用同一 3,000 条
known-validation 样本。训练/审计期间 teacher-fit 调用数为零，unknown/test 数据未构造、未迭代。

结果（CE-only / online-KD / EMA-KD）：known-validation accuracy 为 `73.37% / 71.70% / 71.67%`，
NLL 为 `0.9422 / 1.0236 / 1.0152`，within-class normalized cosine distance 为
`0.2310 / 0.2303 / 0.2252`，between/total scatter 为 `0.4404 / 0.4332 / 0.4399`。EMA-KD
相对 online-KD 的 accuracy `−0.03 pp`、NLL `−0.0084`、类内距离 `−0.0051`、scatter `+0.0067`；
两个 KD 臂四轮的 KD loss、KD gradient 与 classifier update 均非零，机制门通过。预注册 screen
因未达到 accuracy `+1 pp` 失败。EMA-KD 相对 CE-only accuracy `−1.70 pp`、NLL `+0.0730`，亦
未通过 CE 性能保护门。故停止这条迁移路径，不启动下游发现、不扫 KD 权重、不改默认方法；这
只是 seed 2189 单 split screening，不代表 uncertainty-KD 或 EMA 的普遍结论。

完整协议、停止规则和结果见 [`ema_teacher_student_transfer_protocol_20261201.md`](docs/team_a_representation/ema_teacher_student_transfer_protocol_20261201.md)。本地 gitignored 报告
`analysis/team_a_ema_teacher_student_transfer_20261201_s2189.json` SHA-256 为
`46DC3ED99388E1E7F774462AF55C2B273079BBAFF7566D10309ABFF488540E5E`；学生 source config SHA-256
为 `652625664A29DD6C704D073AECAAB78FFCAE315E06B721D77A1DC361568236A4`。`train.py` 和 runner
哈希见协议。本阶段没有将机器报告或 checkpoint 加入版本控制。

### 2026-12-02：学生训练预算延长 known-only 筛查

为检验反复四轮筛查是否过早截断学生优化，预注册 seed 2189 的 15-epoch CE-only / online
standard-KD 两臂对照；固定 online teacher、split、学生架构与其余配方，仅延长学生预算并保留
KD activation 对照。首次进程被外部中断且没有任何一臂产物；核实协议与输出目录后，在同一
protocol 下补上哈希校验的安全恢复，再正式重跑。两臂最终均完成 15 轮；训练和 checkpoint
重载评估仅使用 27,000 known-train / 3,000 known-validation，teacher-fit 为零，unknown/test
数据未构造、未迭代。

最佳 checkpoint 的 CE-only / online-KD known-validation accuracy 为 `74.17% / 73.73%`，NLL
为 `0.9621 / 0.9291`；KD 相对 CE accuracy `−0.43 pp`、NLL `−0.0330`、normalized within-class
distance `−0.0072`、between/total scatter `+0.0080`。KD loss、KD 梯度与分类头更新 15 轮均非零。
但 15-epoch run 的前四轮没有复现原四轮 run：最大 validation accuracy 差异为 KD 第 2 轮
`1.43 pp`，其余差异亦超过 `1e-6` 预注册容限。因此不能把这次表现解释为“只多训练 11 轮”带来
的恢复；整体筛查门失败，不做下游发现或 epoch/学习率/KD 权重扫描。该结果指出后续预算对照
必须有确定性增强/数据顺序重放或真正 checkpoint continuation 检查，才可解释训练预算因果效应。

结果与限制见 [`student_budget_extension_protocol_20261202.md`](docs/team_a_representation/student_budget_extension_protocol_20261202.md)。gitignored 机器结果
`analysis/team_a_student_budget_extension_20261202_s2189.json` SHA-256 为
`9FC452FB0F1F6CD07A937C869BFCAC73A786CD048409FB98C9F7A9258BBEACC3`。代码编译、`git diff --check`
及 `tests/test_core_behaviors.py`（336 passed，1 条既有 warning）通过。

后续源码复核发现 `fit_student` 的 shuffled train DataLoader 未传入独立 `torch.Generator`，shuffle
与 worker base seed 因而共享 PyTorch 全局 RNG；现有训练也未启用 deterministic algorithms 或
cuDNN deterministic。该可复现性控制缺口是曲线不一致的合理候选原因，但尚未隔离 CUDA kernel
和 worker augmentation RNG 的贡献，不能宣称单一根因。预算筛查维持停止；未来先为训练 loader
加 opt-in 独立 generator，并通过同配方重复前四轮 replay 门，再考虑新的预算对照。
### 2026-12-03：学生 checkpoint 真续训可行性审计

在 deterministic replay 两臂完全重放后，只读检查学生训练 checkpoint 能否支持真正的
epoch-4 → epoch-15 续训。`fit_student` 会在本地新建 AdamW optimizer 并从 epoch 0 开始；
`--save-epoch-checkpoints` 保存的是 epoch 模型权重、类别列表、epoch 和可选辅助头，没有
optimizer、数据采样位置及 Python/NumPy/CPU/CUDA RNG 状态，训练入口也没有 resume/start-epoch
参数。因此从 `student_epoch_4.pt` 载入后继续跑属于重置优化器/数据流的微调，不是原轨迹续训。

决定：不重跑已失败的预算扩展筛查，不将 model-only warm start 宣称为 continuation，也不扫描
epoch、学习率、KD 权重或温度。若要因果检验真实预算延长，先实现并测试包含 optimizer、采样器与
随机状态的恢复格式，再做 uninterrupted-vs-resume 等价性检查；若开展固定 15 轮 CE/KD 对照，
须作为不同研究问题独立登记。此次只读审计，没有训练、调参或构造 unknown/test 数据。细节见
[`student_checkpoint_continuation_audit_20261203.md`](docs/team_a_representation/student_checkpoint_continuation_audit_20261203.md)。

### 2026-12-03：确定性固定预算 CE/KD 对照完成并停止

旧 15 轮筛查因前四轮不可重放而停止归因；之后的确定性 CE replay 已在
seed `2189` 上完全通过。为回答不同的“固定 15 轮新拟合下 CE 与标准在线 KD
如何比较”问题，登记新协议：复用通过的 CE 四轮锚点，先拟合同配方 KD 四轮锚点，
再分别新拟合 CE/KD 各 15 轮；所有新拟合启用 deterministic kernels 与专用
student loader RNG，前四轮历史须与对应锚点在 `1e-6` 内匹配，否则不解释长程差异。

这不是 checkpoint continuation，不追认旧筛查，也不构成种子总体估计。仅使用固定
semantic-hard seed `2189` 的 27,000 known-train/3,000 known-validation；没有构造或
评估 unknown/test，没有 discovery、调参扫描或教师重训。CE-only 与 standard online-KD
各完成一个新拟合 15 epoch；KD 四轮锚点与 CE 两次 replay 均通过确定性历史门，15 轮 KD
每轮的 KD loss、KD 梯度及分类头更新均非零。两臂前四轮对照锚点的 known accuracy、train CE
和未加权 train-KD 诊断全部精确一致（最大差异 `0.0`）。

最佳 known-accuracy checkpoint 的 CE/KD accuracy 为 `74.93%/73.67%`（KD `−1.27 pp`），
NLL 为 `1.0045/1.0185`（KD `+0.0140`）。KD 的 normalized within-class cosine distance
改善 `0.0016`、between/total scatter 改善 `0.0109`，但 q95 类内距离增加 `0.0046`；辅助几何
信号不抵消 primary accuracy 门失败，亦不证明新类发现收益。故停止本 seed 的固定预算
standard-KD 分支：不跑未知检测/聚类，不扫 epoch 或 KD 权重、不改默认方法。任何后续都需
单独登记并使用 fresh split；结果只代表该 split 的 exploratory screen。

完整协议、结果和停止规则见
[`student_deterministic_horizon_pair_protocol_20261203.md`](docs/team_a_representation/student_deterministic_horizon_pair_protocol_20261203.md)。
gitignored 机器结果 `analysis/team_a_student_deterministic_horizon_20261203_s2189.json` 的
SHA-256 为 `3CB5D014BFD8CB5933D559CAAF5C3D9C59EC6EE8ABA710BE5A62BA63E42E3189`；protocol JSON
SHA-256 为 `BB3E35FBE279CD4728FB156E40238175D2F5A8625E85D350F7900C88D56D8E21`。未将机器报告或
checkpoint 加入版本控制。

### 2026-12-03：known-only 学生 epoch-boundary continuation 基础设施

依据前述 checkpoint 可行性审计，补上一个严格 opt-in 的真续训路径，目标是让未来能正确检验
epoch-4→15 预算延长，而不是重复已停止的 seed 2189 实验。实现边界限定为 CIFAR-100
known-only、`num_workers=0`、专用 student DataLoader RNG、known-accuracy checkpoint selection、
关闭 student EMA/discovery/open validation/calibration 与全部辅助损失；仅允许 CE 和可选
standard logits KD。超出范围的配置会在训练状态恢复前明确报错。每个完整 epoch 后原子保存
online student、AdamW、epoch/history/best-checkpoint 状态、loader generator 以及 Python、NumPy、
Torch CPU/CUDA RNG；resume 校验 split 类别、配方指纹和运行时版本/设备/确定性后端设置。只支持
epoch-boundary resume，不支持 mid-epoch、跨设备/版本或任意复杂训练配方。

在 CPU 上新增 interruption/resume 等价性 fixture：四轮 uninterrupted 与两轮保存后重新建模、
加载 optimizer/RNG 再续两轮的每轮 loss、最终 student 参数、AdamW 状态及 loader RNG 完全一致；
六种不支持配置拒绝测试通过。另以 in-memory known-only fixture、monkeypatched tiny model/data
provider 跑过实际 `fit_student` 保存/恢复入口：两轮直跑与一轮+恢复到两轮的完整历史及最终
checkpoint 参数逐项相同。集成预检最初发现通用 CLI 默认打开多个辅助损失，显式归零后才与纯 CE
协议匹配。编译与 CLI 参数解析通过；新增两组测试共 `10 passed`，回归
`tests/test_core_behaviors.py tests/test_teacher_uncertainty_alignment.py` 为 `347 passed, 1 warning`
（既有 PyTorch requires-grad scalar 转换 warning）。本阶段没有 CIFAR 生产训练、创建 split、
构造 unknown/test 或评测发现结果；等价性只是 CPU 工程证据，不能解释成 CIFAR 学习或新类发现收益。协议见
[`student_epoch_boundary_resume_protocol_20261203.md`](docs/team_a_representation/student_epoch_boundary_resume_protocol_20261203.md)。

### 2026-12-03：Team A 后续实验输入可用性审计

为判断能否基于新实现开展独立的 continuation 实验，只读核对
`splits/semantic_hard`、Team A teacher run 目录及其配置中的 seed/split 来源，并与既有实验记录
交叉核对。当前最新 split 为 seed `2189`，没有 seed `2190` 或更晚的新 split；可见的近期
split/teacher 均已进入既有 pilot、confirmation、audit 或 seed-2189 停止分支。未找到未使用且
split 匹配的 split-teacher 输入对。故本次不生成 split、不训练 teacher/student，也不借用已有 seed
重开停止实验。续训功能目前仍只有 CPU fixture 等价性证据，不是 CIFAR 表现证据。未来若另行登记
新实验，需先获得新 split 并完成 teacher 来源和 known-only 隔离核验。完整只读审计见
[`team_a_input_availability_audit_20261203.md`](docs/team_a_representation/team_a_input_availability_audit_20261203.md)。

### 2026-12-03：fresh-split CIFAR continuation replay 协议登记

针对续训功能目前只有 CPU fixture 证据、且本地没有新 split 的限制，登记一个单独的
known-only 工程验证：为下一未用 seed `2190` 生成 semantic-hard split，训练同 split 的冻结
known-only teacher，再比较同配方 standard-KD 学生的 uninterrupted 15 epoch 与 4 epoch 保存、
新进程恢复到 15 epoch。唯一主要门是逐 epoch history、模型/AdamW/RNG/loader-generator 状态精确
一致；不把准确率解释为 KD/长训效果，不运行 unknown/test、拒识或 discovery。split、teacher、两条
学生轨迹及哈希校验通过前不进行性能解释。详细预注册协议见
[`student_resume_cifar_replay_protocol_20261203.md`](docs/team_a_representation/student_resume_cifar_replay_protocol_20261203.md)。

### 2026-12-03：fresh-split CIFAR continuation replay 完成

seed `2190` 的真实 CIFAR-100 replay 按预注册设置完成。4 epoch 保存后在新进程续训至 15 epoch，
与同 split、同 teacher、同初始化及确定性设置下的 uninterrupted 15 epoch 比较：15 轮 history
逐项完全一致，选中的 `student.pt` 张量完全一致，完整 resume-state 对象（online model、AdamW、
best-checkpoint/history、Python/NumPy/Torch RNG 与 student DataLoader generator state）也逐项精确一致；
runner `replay_pass=true`。student 配置只有 `alpha_kd=1.0` 为非零 numeric `alpha_*`，训练和验证
使用 27,000/3,000 known 样本；未构造 unknown/test dataset，也未跑 discovery。known-validation 最佳
accuracy 为 `0.738`（epoch 7），仅作描述，不作方法结论。

两个 `.pt` resume-state 文件的字节级 SHA-256 不同，但加载后 state tree/tensor 精确比较通过；序列化
容器字节 hash 不是该实验的主门，不应误读为恢复不一致。完整值保存在 gitignored 机器报告
`analysis/team_a_student_resume_replay_20261203_s2190.json`，协议及限制见
[`student_resume_cifar_replay_protocol_20261203.md`](docs/team_a_representation/student_resume_cifar_replay_protocol_20261203.md)。
结论限于该运行时/配方的 CIFAR epoch-boundary 工程恢复正确性，不证明长训、KD、表征或新类发现收益；
不重跑该 seed，不把 checkpoint 或机器报告纳入 Git。后续预算研究需另行预注册并使用 fresh split。

### 2026-12-03：谱子空间 GCD 新文献的 Team A 范围审计

在续训工程门通过后，检查了 Liu et al. 的新预印本 *When Recognition Meets Discovery: Learning
Need Not Be Entangled in One Representation Space*（arXiv:2611.28092v1，2026-11-17）全文方法段，
并与 Team A 既有 SupCon、prototype/class-center、logits/feature/relational KD 及 teacher reliability
实验去重。论文将监督对比学习送入主谱子空间、将实例对比学习送入残差子空间，再以未知候选门控和
关系聚合组织混合未标注池；其 distinctive claim 依赖 novel structure 与 discovery 训练信号，不是
可直接移植到 Team A known-only teacher/student 的新损失。已知类诊断本身不能证明 residual 保留新类结构。

决策：不在 Team A 实现 spectral routing/novelty gate/SRA，不对已停止的 seed 2189 做 post-hoc 重开，
也不把仅用于工程验证的 seed 2190 改作性能试验。将该论文作为 discovery 分工的交叉参考；只有经过明确
协调并另行预注册数据范围、基线、归属和评估门槛后才考虑复查。未运行训练、未构造或评估 unknown/test。
详细筛选及限制见
[`spectral_routing_gcd_literature_screen_20261203.md`](docs/team_a_representation/spectral_routing_gcd_literature_screen_20261203.md)。

### 2026-12-03：DINOv2 frozen-feature teacher 候选筛选

针对“更强的通用视觉预训练能否缓解教师迁移瓶颈”候选，审阅了 DINOv2 论文、官方仓库/模型卡及 HF `facebook/dinov2-base` 配置，并检查本机环境。DINOv2-S/14 为 21M 参数、B/14 为 86M；论文/官方资料称预训练使用 142M 无标签图像。进一步检查论文 Appendix C Table 18 发现 CIFAR-100 被列为预训练图像检索来源（retrieving pretraining data，而非 as-is）；论文 Section 3 说明会从未标注网页图像中检索与这些 curated 数据相似的图像。论文虽称排除 benchmark test/validation 图的近重复，但不足以证明排除了 CIFAR-100 train 图及其近邻网页图。故该方向对 CIFAR-100 known/novel 研究存在实质预训练污染风险。模型卡支持 frozen feature/linear probe；原图 32×32、ViT-S/14 还需专门固定 patch 兼容的上采样。当前机器约有 7.4GB GPU 空闲显存，但无 DINO 权重，也未安装 timm/transformers；此次未下载权重、未改数据、未训练。

该方向虽区别于已有 ImageNet-pretrained ResNet-34 冻结教师试验，但后者已显示 teacher accuracy/NLL 改善伴随较弱的训练精度和几何指标；单看 known-validation 不能证明 KD 互补性，更不能证明新类结构被保留。seed 2190 明确仅作续训工程 replay，不可改作性能 split。综合 DINOv2 明确以 CIFAR-100 为图像检索来源的预训练构造，决定不在本项目 CIFAR-100 discovery line 下载/训练 DINOv2；已撤回此前提出的候选 seed 2191 frozen-feature probe，新增 split 或 known-only loader 无法修复预训练数据污染。仅可在另行标注、容忍该污染且不作 GCD 泛化主张的工程对比中重议。详细筛选见 [`dinov2_teacher_candidate_screen_20261203.md`](docs/team_a_representation/dinov2_teacher_candidate_screen_20261203.md)。

### 2026-12-03：Contrastive Representation Distillation 候选筛选

审阅 Tian et al. 的 CRD（ICLR 2020）论文与作者 RepDistiller 仓库，并与本地实现去重。CRD 的同实例 teacher/student 正样本配对及跨 batch instance memory negatives 不同于本地当前批内距离 relational KD，故机制上不是简单重复；但论文重点是闭集压缩/CIFAR-100 分类，不直接支持 semantic-hard GCD。当前 teacher 在 rank complementarity 与两个 split 的固定 support-distance 诊断均未显示可靠优势；现有 15 轮 seed 2189 CE/KD 主门失败，seed 2190 仅是工程 replay，且无空闲 fresh split/匹配 teacher。另，续训 runner 明确不包含 CRD memory bank 的保存恢复。综合判断不实现、不训练、不复用旧 seed。若未来输入条件改变，先做已知验证集 teacher/CE 同类邻域结构只读审计；它仅筛查已知类信号，不代表新类迁移。任何 CRD 学生训练必须另行分配新 split，且 replay state 覆盖 memory bank、更新位置和随机状态。详细筛查见 [`crd_known_only_candidate_screen_20261203.md`](docs/team_a_representation/crd_known_only_candidate_screen_20261203.md)。

后续只读核对现有代码，确认还没有符合该前置条件的同类邻域质量实现：`diagnose_teacher_student_geometry.py` 使用已知验证集但仅报告 CKA、距离相关和跨模型近邻重合，且固定指向旧 structure-representation pilot 路径；类条件邻域检测脚本会构建/读取 test split，仅适合既有回顾性检测审计，不可转作 CRD 的 known-only 筛查。未运行这些脚本或读取 test 指标。

该前置审计随后在已知正式模型上完成：旧 teacher/CE 配对 `42/123/3407` 的 teacher macro same-label purity@5 和 hit@5 均逐 split 低于 CE（`0/3` 达到“不低于 CE”门槛）。据此冻结当前 teacher 上的 CRD 候选，不实现 memory bank、不在旧 split 上训练。注意该诊断使用参与 checkpoint selection 的 known-validation 行，split 类集合亦有重叠，只能作为描述性 known-only precondition，不能证明 unseen-class 迁移。详见 [`known_class_neighborhood_quality_audit_20261203.md`](docs/team_a_representation/known_class_neighborhood_quality_audit_20261203.md)。

### 2026-12-03：冻结 teacher/CE 已知类邻域质量前置审计（执行前登记）

为回答 CRD 的窄先决问题“现有教师分类表征是否比匹配 CE 学生更保留已知细类局部邻域”，登记一次只读诊断：formal semantic-hard seeds `42/123/3407`，每个 split 仅以 CIFAR-100 train partition 的 27,000 known-train 建有标签 bank，以同一 partition 的 3,000 known-validation 为 query，比较冻结 teacher 与 CE-only student 的 cosine kNN same-label purity/hit@1/5/10 和 top-10 reciprocal rank。原始验证行参与过 checkpoint selection，因此结果仅作有局限的描述性筛查，不能当独立泛化或 CRD 性能证据；split 类集合互有重叠。

程序固定运行这三组配对输入并拒绝错配、子采样、非 CE checkpoint、train/validation 样本重叠及覆盖既有报告。只构造 `train=True, include_unknown=False` 数据，不实例化 unknown/test，不做训练、校准、checkpoint/method 选择或参数扫描。预先固定筛查门：teacher 在至少 2/3 split 的 macro purity@5 和 hit@5 均不低于 CE。未过门则不优先当前 CRD 候选；过门也只允许另行预注册 fresh-split pilot，不在这些旧 split 上训练。协议与实现见 [`known_class_neighborhood_quality_audit_20261203.md`](docs/team_a_representation/known_class_neighborhood_quality_audit_20261203.md) 和 `scripts/audit_known_class_neighborhood_quality.py`。执行前先跑单元测试、编译和输入/输出路径预检。

预检修正了一个测试夹具的手算期望后，5 项专项测试通过，脚本编译、`git diff --check` 和 split/config/checkpoint/输出路径预检均通过。正式只读推理在每个 seed 上使用 27,000 known-train bank 和 3,000 known-validation query；三个报告均确认未构造/迭代 unknown/test，teacher/CE 行和标签完全对齐。macro purity@5 teacher/CE 为 `58.14/69.47%`、`60.60/70.69%`、`58.74/67.80%`，hit@5 为 `79.43/87.40%`、`80.60/86.93%`、`79.97/86.43%`；两个门均为 `0/3` 通过，且 top-1/top-10 retrieval 与 top-10 MRR 也全部低于 CE。由于三组 class split 重叠且验证集参与过 checkpoint selection，这只是旧正式模型的描述性已知类信号，不是新类表现或独立泛化估计。按预登记规则，停止当前 teacher 上的 CRD 候选，不实现 memory bank、不重用旧 seed 训练；仅在未来新 split–teacher 的前置邻域信号通过时再重议。机器 JSON 留在 gitignored `analysis/team_a_known_class_neighborhood_quality_20261203.json`。

### 2026-12-03：ResNet-50 known-only teacher candidate screen（seed 2192）

完成预登记的 ImageNet-1K 预训练 ResNet-34/ResNet-50 配对教师筛查。两臂使用相同 fresh semantic-hard 60/40 split（27,000 known-train / 3,000 known-validation）、15 epochs、64×64 CIFAR transform、batch 64、AdamW、`alpha_unc=0.1`、配对 loader RNG，关闭 teacher EMA；唯一计划 treatment 为 backbone。split SHA-256 为 `1385710C222A506D018485243FD733DBF0E82C982F02DCFED27C73E097B74214`。官方 torchvision 权重 URL 与 SHA-256、配置、checkpoint hashes 及全部机器结果写入协议文件和只读审计 JSON。两臂最佳 checkpoint 均为 epoch 15；审计确认仅实例化 known-train/known-validation，未构造或迭代 unknown/test。

冻结 checkpoint 审计（3,000 known-validation queries，27,000 known-train retrieval rows）：ResNet-34 → ResNet-50 的 accuracy 为 `61.67% → 58.63%`（−3.03 pp），NLL `2.0457 → 2.0226`（改善 0.0231），normalized within-class cosine distance `0.2063 → 0.4323`（恶化 0.2260），between/total scatter `0.3741 → 0.2303`（下降 0.1438），macro purity@5 `0.6438 → 0.6423`，hit@5 `0.8100 → 0.8173`。准确率、类内几何和 scatter 三个门失败；NLL 与两项 @5 邻域门通过，整体 `screen_pass=false`。因此拒绝该 ResNet-50 配方候选，停止后续 ResNet-50 student/KD、调参、换 backbone/weights sweep 及 unknown/test 评估；结论限于当前单 split 与配方，不能推广为更大 backbone 普遍较差或新类迁移证据。默认冻结审计 batch size 128 下，ResNet-34 accuracy 与训练配置（batch size 64）差 1 个验证样本；随后将只读审计 batch size 对齐为 64，两臂 accuracy 均精确匹配训练配置（`0.616333/0.586667`），其余指标及全部门判定不变，故该细小差异来自 batch-size-dependent inference numerics。专项审计测试 `2 passed`，脚本编译和 `git diff --check` 通过。详细协议见 [`resnet50_teacher_candidate_screen_20261203.md`](docs/team_a_representation/resnet50_teacher_candidate_screen_20261203.md)，gitignored 机器输出为 `analysis/team_a_resnet50_teacher_screen_20261203_s2192.json`，batch-64 recheck 为 `analysis/team_a_resnet50_teacher_screen_20261203_s2192_batch64_recheck.json`，模型产物留在对应 `runs/` 路径。

### 2026-12-03：CloSeR / DINO-v1 Team A 候选范围与可复现性筛查

审阅 Liu et al. CloSeR（arXiv:2608.25692v1）方法段及实验细节。其 known-label、冻结 ViT + block-wise adapters + cosine prototypes 的 CST 教师阶段可单独作为 Team A 假设；主要 URD 收益则来自 mixed known/unlabeled 池上的全局原型关系、样本局部关系和 GCD 学生训练，属于发现阶段，不能据 CloSeR 端到端结果宣称 Team A teacher-only 增益。官方项目 Code 链接指向 GitHub 仓库，但项目页与 GitHub API 均返回 404；论文为 CC BY-NC-SA 4.0，未移植不可审计代码。

进一步检查官方 DINO-v1 仓库及 ViT-S/16 权重元数据：仓库为 Apache-2.0，官方 README 给出 ViT-S/16 权重、训练参数链接与 ImageNet 数据路径；权重端点可 HEAD，文件大小 86,710,517 bytes，配置报告 patch 16、800 轮 ImageNet 风格自监督预训练。与已因明确检索 CIFAR-100 相关网页图像而排除的 DINOv2 不同，DINO-v1 未发现 CIFAR-100 retrieval 来源；但没有样本 manifest，不能证明没有 CIFAR 图像近重复，只按现有 ImageNet-1K ResNet 教师相近的来源风险处理。DINO 权重未发现单独许可说明，记录来源但不作再分发许可结论。

当前机器为 PyTorch 2.14.0+cu126、torchvision 0.29.0+cu126、RTX 4060 Laptop GPU（检查时空闲约 7.44GB），本地 CIFAR-100 train 存在，无 timm/transformers。尝试以 DINO 官方 commit `7c446df5b9f45747937fb0d72314eb9f7b66930a` 做纯合成输入 `torch.hub.load` 前向预检，约 90 秒未完成；官方 codeload 下载也停在部分临时文件后中止。没有成功实例化模型、下载权重、创建 split、读 CIFAR 标签或训练；这属于未解决的源码/网络预检，不是兼容性失败或模型实验结果。未改动仓库代码，未触及已有 cache/checkpoint。

决定：CloSeR CST 值得作为概念参考，但暂不称为复现；DINO-v1 是潜在独立 frozen-feature teacher 候选，尚未通过训练资格门。下一步须先用可验证缓存获取固定版本源码与官方权重、计算权重 SHA-256，并通过合成输入前向/反传及显存 smoke test；只有通过后才预注册 fresh-split known-only teacher 筛查。`2193` 是当前看似下一个未占用 seed，但本次未保留或生成；seed `2190` 继续仅作工程 replay，`2189/2192` 不重开。全 GCD/URD、学生传递和 unknown/test 均不在本次范围内。细节见 [`closer_dinov1_candidate_screen_20261203.md`](docs/team_a_representation/closer_dinov1_candidate_screen_20261203.md)。

### 2026-12-04：DINO-v1 frozen-feature teacher 屏查协议登记

此前阻塞的模型可行性门已通过：从官方 GitHub raw 固定 commit 获取 `hubconf.py`、`vision_transformer.py`、`utils.py` 和 `LICENSE` 到用户级 PyTorch hub cache；四个文件 SHA-256 分别为 `fa80babf82c71d2123e23b05061eb1991a1fbc9877238f250b2a25023e910f72`、`b1f998d5f49ab43666b9fc6d007c5f6540c3ead2e8645e144f74045f63ff44d7`、`962a97e1acda1c986dfd921275325e4083f9016dddadcf018f1ccf03fa600eab`、`50e6751797c50dedd75ef1b8a0d9e42f5f8472e9fbce91f34718e9f97b0c780a`。官方 ViT-S/16 checkpoint 通过 HTTPS 下载并严格加载，大小 `86,710,517` bytes，SHA-256 `1566d50496f27f52f07fea6094fa29b2fdd6fae89da65bdd3ebc3b24ef6b7eb7`。同一 RTX 4060/CUDA 环境下，batch-2、224×224 合成输入 forward 输出 `(2,384)` 且 finite；随机初始化模型的输入反向梯度 finite，峰值 allocated/reserved 显存 `241.6/276.0 MiB`。这些是部署兼容性证据，不是 CIFAR 表现证据。

据此在生成任何 split 前登记 seed `2193` 的单 split、known-only frozen DINO linear-probe teacher package 与既有完整微调 ResNet-34 teacher 对照。DINO 使用官方 linear-eval 风格 224 输入与 ImageNet normalization，冻结全部 backbone，只训练 384→60 线性头，batch64、100 epochs、SGD momentum0.9、LR0.025 按全局 batch64线性缩放、无 weight decay、cosine schedule；控制严格使用既有 ResNet-34 known-only 15 epoch 配方。两者合计是模型/预处理/训练包对比，不是单独 backbone 因果效应，也不等同 CloSeR block adapters。主要门沿用 ResNet-50 屏查：accuracy 至少 +1pp，NLL 不差于 0.02，normalized within-class distance 与 between/total scatter 回退不超过 0.02，macro purity@5 与 hit@5 各回退不超过 0.02。任一失败停止，不做学生/KD、调参、权重扫描或 unknown/test。执行及中断状态见 [`dinov1_frozen_teacher_screen_protocol_20261204.md`](docs/team_a_representation/dinov1_frozen_teacher_screen_protocol_20261204.md)。

### 2026-12-04：DINO-v1 屏查中断状态交接

seed `2193` 的 ResNet-34 control 已完成；DINO frozen linear head 在用户暂停时完成至 epoch 83/100。保留的 epoch-36 最佳头只是中间 checkpoint，不能作为完整筛查结果；训练器未保存 optimizer/scheduler 和完整 RNG/loader 状态，因此不能从它精确续训。为防止事后在同一 validation split 重启并重新选择 checkpoint，本轮不把该部分结果用于候选晋级，也不在 seed `2193` 上重复训练。checkpoint、history 与哈希均保留于 gitignored `runs/`，状态及限制写入 [`dinov1_frozen_teacher_screen_protocol_20261204.md`](docs/team_a_representation/dinov1_frozen_teacher_screen_protocol_20261204.md)，提交 `140e823` 已推送。继续 DINO 候选只能另行登记 fresh split 与独立 restart；先前 teacher/CE rank complementarity gate 已因 teacher top-5 在 `0/3` split 不及 CE 而失败，故不再从当前 teacher 派生新的 target-repair 变体。

### 2026-12-04：DINO 屏查 epoch-boundary 恢复保护

针对上次长跑中断暴露的工程缺口，runner 现于每个完整 epoch 后原子保存 head、SGD momentum、cosine scheduler、best checkpoint 状态、history、Python/NumPy/Torch CPU/CUDA RNG 与训练 DataLoader generator state。恢复时要求 seed、split SHA-256、known class 顺序、官方权重 hash、训练配方和运行设备/版本签名一致；已完成 control 可复用，部分 control 或缺少完整 epoch state 的 DINO 目录会安全拒绝覆盖。RNG 状态 round-trip 单元测试通过；专项测试 `11 passed`，脚本编译及 `git diff --check` 通过。尚未以真实中断 CIFAR 运行验证整条恢复路径。旧 seed `2193` 没有该状态文件，仍不可恢复；不得借此次 runner 改动在其上重启。后续 fresh-split restart 需另行预注册。实现见 `scripts/run_dinov1_frozen_teacher_screen.py` 和 `tests/test_dinov1_frozen_teacher_screen.py`。

### 2026-12-04：恢复回放验证及 DINO 独立 fresh-split 登记

在 CPU 小型 3 类线性分类夹具上，对比 uninterrupted 4 epochs 与 epoch 2 保存状态后重建模型/优化器等对象、恢复训练 2 epochs。固定数据及随机扰动下，两条路径的逐 batch loss、最终参数、SGD momentum buffer 与 cosine scheduler state 精确相同；runner 专项测试现为 `13 passed`。该测试验证 epoch-boundary 状态恢复机制，不是 CIFAR/DINO 性能实验，也不证明 GPU 环境逐位确定性。

为避免复用 seed `2193` 验证行，对同一已固定 DINO-v1 frozen linear-head package 单独登记 seed `2194` semantic-hard 60/40 known-only screen；原始中断 run 的任何指标不纳入 seed-2194 决策或汇总。ResNet-34 control、DINO 100-epoch 线性头、六项 frozen known-only gate、unknown/test 排除与恢复签名约束均与原登记配方一致，不做调参或学生/KD/发现阶段。独立协议见 [`dinov1_frozen_teacher_screen_protocol_20261204_s2194.md`](docs/team_a_representation/dinov1_frozen_teacher_screen_protocol_20261204_s2194.md)。runner 在 seed `2194` 上的注册前 CUDA 合成输入 smoke test 通过并写入 gitignored `analysis/team_a_dinov1_frozen_teacher_screen_20261204_s2194_protocol.json`；截至本记录，split 尚未生成，训练未开始。

**split 准入复核：** 随后生成 seed `2194` split 时，首次落盘 JSON 尾部误带字面 `\\n`，导致解析失败，训练未启动。将生成结果与本地 CIFAR-100 taxonomy 上的确定性生成字节逐项比较，确认有效 JSON 主体完全相同后，仅修正文件尾缀。JSON 解析、runner 完整 split validator、确定性重生成相等、100 类互斥且完整覆盖、每个粗类恰有 3 known / 2 novel 均通过。split SHA-256：`3AE4C63C6A44FEB252E6D847E17A6BBD6F86CE23B66337762F21D8A910756A8F`；协议状态/哈希与 seed `2194` 匹配，DINO/ResNet 权重及固定源码 provenance 校验通过，control/candidate/report 输出路径均为空。设备 NVIDIA RTX 4060 Laptop GPU，准入检查空闲显存约 `6.94 GiB`（总显存 `8.00 GiB`）。仅因新 seed 参数化后 validator 的报错提示仍硬编码 `2193`，已改为动态 seed，并更新对应测试断言；不影响既有通过/失败判定逻辑。至此可按已登记固定协议启动 seed `2194` 的 known-only 屏查，仍不得实例化 unknown/test 或启动学生/发现阶段。

**用户要求暂停后的交接（2026-12-05）：** seed `2194` ResNet-34 control 已跑完 15 轮，最佳 checkpoint 为 epoch 13，known-validation accuracy `61.23%`。DINO 线性头按固定配置完成至 epoch 55 后，应用户“等不了那么久”请求停止；中断发生在下一轮，完整 epoch-55 状态仍在。`history.json`、`latest_training_state.pt`、`linear_head.pt` 三者核验一致，resume signature 与当前 split、权重、设备（RTX 4060 Laptop GPU）、PyTorch/CUDA runtime 一致；optimizer、scheduler、RNG/DataLoader generator、latest/best head 均保留，后续可用同一 runner 原位续训。DINO 当前 best 是 epoch 45、known-validation accuracy `81.13%`，**不是最终屏查结论**：100 轮尚未完成，尚未执行固定 frozen geometry/neighbor audit 和六项门判定。未构造/读取 unknown/test，未训练学生/KD，未做发现评估。停止时不删除任何产物；该阶段至此暂停。详细状态和恢复边界见 [`dinov1_frozen_teacher_screen_protocol_20261204_s2194.md`](docs/team_a_representation/dinov1_frozen_teacher_screen_protocol_20261204_s2194.md)。

**恢复并完成该阶段（2026-12-05）：** 从经过校验的 epoch 55 状态继续至 epoch 100；best checkpoint 仍为 epoch 45，known-validation accuracy `81.13%`。随后仅用 27,000 known-train rows 建同标签检索 bank、3,000 known-validation rows 作 query，两个 package 的 query/bank 身份和映射标签一致；报告确认 `unknown_test_dataset_constructed=false`、`unknown_test_examples_iterated=false`。ResNet-34 control → DINO-v1 package：accuracy `61.23% → 81.13%`（+19.90 pp）；NLL `1.7496 → 5.5801`（恶化 3.8305）；normalized within-class cosine distance `0.1931 → 0.2491`（恶化 0.0560）；between/total scatter `0.3997 → 0.2802`（下降 0.1195）；macro same-label purity@5 `0.6578 → 0.7398`；hit@5 `0.8200 → 0.9297`。准确率及两项邻域门通过，但 NLL、within distance 和 scatter 三门失败，整体 `screen_pass=false`。按预登记停止规则，DINO-v1 此 package 不进入 student/KD；不做 adapters/调参/权重扫描，也不使用 unknown/test。结果限于一个 semantic-hard split 的整体模型/预处理/训练包对比，不能解释为单独 backbone 效应或 novel-class transfer 证据。机器报告为 gitignored `analysis/team_a_dinov1_frozen_teacher_screen_20261204_s2194.json`，SHA-256 `FFB7B7BC9D48F4C43852CCAC8E84E0A82E9C4CB0678638C06B0CD7739AFCFF35`；control checkpoint SHA-256 `8E8E05503810A61BB605A090D2076D81C4908699D3CB6CA0A928C5424967F7D1`，DINO head SHA-256 `56ECE47EA29FAB723F33C8CD86760BE8FE6962FF5CB2426893D485417101A46A`，DINO history SHA-256 `9ED42DE426DA85A81503F1533AE421A6DCE0114847CE08A2BB3AB387DAD0F630`。详细门槛、限制及表格见 [`dinov1_frozen_teacher_screen_protocol_20261204_s2194.md`](docs/team_a_representation/dinov1_frozen_teacher_screen_protocol_20261204_s2194.md)。阶段已完成并按规则停止。

### 2026-12-05：近期 GCD 表征方法 Team A 范围筛查

在 DINO-v1 package 按预登记门槛被否决后，回查已有 Team A 的 SupCon、proxy/center/prototype、feature/relational KD、CRD、ReLKD、CloSeR 与 spectral-routing 记录，避免再做相近方法。随后阅读 InfoSculpt（arXiv:2601.10098v1）及 SpectralGCD（ICLR 2026，arXiv:2602.17395v2）全文方法段；SpectralGCD 另核对作者官方仓库 README。两者各自的关键表示学习机制均使用 mixed known/unlabeled GCD 数据：InfoSculpt 的 instance-level CMI 作用于 all-data；SpectralGCD 通过 CLIP image/concept cross-modal 表示、数据集级谱筛选和双向蒸馏训练 GCD 学生。它们不构成可忠实移植到 Team A known-only teacher 屏查的独立候选；拆出 labeled-only 部分会变成未验证的新方法，并跨入发现工作流。未复制/运行代码，未生成 split、访问 unknown/test 或训练。当前没有可用 fresh split–matched teacher，因此不另起性能实验。论文范围和停止决策详见 [`recent_gcd_representation_literature_screen_20261205.md`](docs/team_a_representation/recent_gcd_representation_literature_screen_20261205.md)。

**继续筛查蒸馏候选：** 阅读 Gao et al. 的 LUD（*Scientific Reports*, 2024-12-28；DOI `10.1038/s41598-024-82647-6`）全文及其方法/实验段，并搜索本地实现。LUD 含类别置信度加权/屏蔽、category/sample 两级 Spearman logit 相关损失和动态温度；现有 Team A 有逐样本 uncertainty weighting、selective/target-repair KD 与 feature-distance relational KD，但未发现相同的 logit-rank objective，因此机制并非完全重复。不过论文是 CIFAR-100 闭集压缩、480 epoch SGD 配置，且作者明确指出其依赖 teacher quality；本地 teacher 质量及互补性前置审计未过，seed 2194 DINO package 亦已按几何/NLL 门停止，且没有 fresh split–teacher 输入。故本次不实现、不训练，不把多个 LUD 组件打包引入；仅把 logit-rank objective 作为有条件的 future hypothesis，须待新的 teacher 先过 known-only 质量门后再单独预注册组件级对照。论文筛查与限制见 [`lud_logit_uncertainty_kd_candidate_screen_20261205.md`](docs/team_a_representation/lud_logit_uncertainty_kd_candidate_screen_20261205.md)。未访问 unknown/test、未修改代码、未运行模型。

### 2026-12-05：Team B/C 分支结论吸收与本地移植审查

只读审查远端 `lky` (`fb6775f`) 与 `qiyuhan` (`575b3d6`)，当前 WXY (`codex/wxy-3407-audit`,
`16d5303`) 已包含 `origin/main` 且领先 148 commits，无需同步合并。B 线报告称
scratch/shared rejector 三种子无稳定收益（AUROC `0.5370±0.0061` vs `0.5324±0.0144`），
分数排序弱且约 13% 样本候选标记跨种子翻转；实际学生预算 16 epochs，不能和 30 epoch
历史值混表。核验发现其 formal runner 默认 dry-run 请求 teacher/student 各 60 epochs，
故报告结论无法由默认命令直接复现，必须找回实际运行配置与 checkpoint 选择/还原记录。

C 线报告定位候选池质量为主要瓶颈（纯度 `0.3482±0.0080`、未知召回 `0.0404±0.0033`），
不晋升 PCA 或某一聚类器。冻结候选池、哈希完整性、标签隔离以及 oracle-K 仅作诊断的协议
可复用；但检查到该分支文档要求 `--save-candidate-pool`，而分支代码中没有该选项/导出器，
本机也没有对应 NPZ 和 metadata，故不能复现端到端候选导出及多种子数值。

在两个 detached 临时 worktree 验证：C 冻结池专项测试 `11 passed`；B uncertainty-KD/core
测试 `283 passed`，另一个测试因临时 worktree 不含 CIFAR 数据而未能执行（排除此项后仍
283 passed）；B formal runner `--dry-run` 命令生成通过，但只验证参数拼装，不是训练或指标复现。
WXY 已有阈值稳定性、候选污染、类别组成与汇总审计，B 的主要工具已有等价/重叠实现；C 的
分析消费者若没有缺失的 exporter 无法独立落地。按此审计决定不 cherry-pick 代码，保留
B/C 的结论和协议设计要点，待 B 配置溯源、C 导出接口补齐、并与现有 WXY API 做 fixture
对比测试后再考虑移植。未训练、未合并、未提交或推送。详见
[`docs/team_bc_branch_review_20261205.md`](docs/team_bc_branch_review_20261205.md)。

### 2026-12-05：fresh split-matched EMA teacher 输入（seed 2195）

为补齐 Team A 缺少 fresh split–teacher 配对输入，先登记并按已通过的 seed 2188/2189 配方
在 semantic-hard CIFAR-100 seed 2195 上训练 15-epoch known-only ResNet-34 teacher，EMA decay
固定为 0.99；其余设置保持 CIFAR transform、64 输入尺寸、batch 64、AdamW `0.001/0.0001`、
`alpha_unc=0.1`、paired loader RNG。新 split 与此前 141 个 semantic-hard split 的已知类集合
均不重复，split SHA-256 为
`B73B9A7E78BF1E1CD9841C4F7CF97361592945B73FCAAB82FAD83593CAE80700`。训练数据构造器只生成
27,000 known-train / 3,000 known-validation 样本；unknown/test/discovery 数据集未构造、未迭代。

全部 15 epoch 完成，online/EMA 最佳 epoch 分别为 15/13。已知验证集只读审计结果 online→EMA：
accuracy `61.60%→65.63%`（`+4.03 pp`），NLL `1.8664→1.4858`（`−0.3806`），normalized
within-class cosine distance `0.21478→0.19563`（`−0.01915`），between/total scatter
`0.37249→0.40914`（`+0.03665`）；四项预登记门槛全部通过。由此 EMA checkpoint 成为同一
seed-2195 split 上后续 paired CE-only/standard-KD student-transfer 试验的合格输入；本轮未训练
学生，也没有发现/测试集指标，不能声称 KD 迁移或新类发现收益。协议、来源 hash 与限制见
[`teacher_ema_seed2195_fresh_input_protocol_20261205.md`](docs/team_a_representation/teacher_ema_seed2195_fresh_input_protocol_20261205.md)。

### 2026-12-05：seed 2195 EMA teacher 学生迁移筛查

按预登记协议完成 CE-only、standard-KD + online teacher、standard-KD + EMA
teacher 三臂，每臂 4 epoch；训练只使用 27,000 known-train rows，最终比较
使用同一组 3,000 known-validation rows。零 teacher-fit calls，未构造或迭代
unknown/test。准确率/NLL/within-class cosine distance/between-total scatter：
CE `71.03% / 0.9754 / 0.22879 / 0.45097`；online-KD
`69.27% / 1.1365 / 0.22955 / 0.43659`；EMA-KD
`70.20% / 1.0554 / 0.22205 / 0.45294`。EMA-KD 相对 online-KD 为
`+0.93 pp` accuracy、`−0.0811` NLL、`−0.00750` within 距离及 `+0.01635`
scatter；accuracy 未达到预注册 `+1 pp`，故 transfer screen 不通过。相对
CE-only accuracy 差 `−0.83 pp` 在容忍范围内，但 NLL 增加 `+0.0800`，超过
`+0.05` gate，因此 downstream registration eligibility 也不通过。两个 KD
臂均四 epoch 验证到正 KD loss、KD 梯度与分类器更新，机制审计通过。结论仅限
单 split、4-epoch known-only 筛查：EMA-KD 相对 online KD 的 NLL/几何较好但
accuracy 未达优势门；相对 CE 的 NLL 退化阻止晋级。按停止规则，不在此 split
调参/重跑，不进入 discovery，也不声称新类收益。协议及门槛详见
[`ema_teacher_student_transfer_seed2195_protocol_20261205.md`](docs/team_a_representation/ema_teacher_student_transfer_seed2195_protocol_20261205.md)，
机器报告（gitignored）为 `analysis/team_a_ema_teacher_student_transfer_20261205_s2195.json`，
SHA-256 `578F8B75CCBEBA64FF10D16815CBAC7B72D25454EC357B035F0FE36470753FD9`。

### 2026-12-05：online/EMA 固定 logits 集成只读审计

为检查 online 与 EMA teacher 的不同错误是否可能通过固定 snapshot 集成互补，
在 seed `2188/2189/2195` 各自已登记的 3,000 known-validation rows 上，只读比较
online、EMA 与未校准的 `0.5 × online logits + 0.5 × EMA logits`。不训练、不调权，
unknown/test 未构造或迭代。50/50 集成在三 split 均优于 online 的准确率/NLL；相对
EMA 则只有 seed `2189` 与 `2195` 同时改善准确率和 NLL。seed `2188` 相对 EMA
准确率下降 `0.83 pp`、NLL 增加 `0.0307`，top-5 的方向也不一致。三个验证集都曾用于
checkpoint 选择，因此只是回顾性探索；信号有互补但对 EMA 的收益不稳定，不足以批准
在这些 split 上训练学生或声称集成有效。按协议停止此 ensemble 分支，不扫描集成权重；
如未来重开，须另行预注册并使用独立 fresh split/teacher。协议与限制见
[`online_ema_logit_ensemble_audit_protocol_20261205.md`](docs/team_a_representation/online_ema_logit_ensemble_audit_protocol_20261205.md)，
runner 为 `scripts/audit_online_ema_logit_ensemble.py`，专项测试 `3 passed`。机器报告
（gitignored）：seed 2188 SHA-256 `2B4105468B8C642C044C7D9E9A87151363CA3EC7DF9BF34F8BE96B6EBDB61047`；
seed 2189 `3A41BCD315BAAD35EE8960947C11D05F9FE732463A0690A954400A99657022D8`；
seed 2195 `73CEA678D812A02E655D65CF42D8C8C1F45EFDDE5C64E27A4B18BD831A9FEBD1`。

### 2026-12-05：Team C 冻结候选池接口审计

核对 WXY 候选池审计脚本、数据源索引接口及 `origin/qiyuhan` 冻结池消费者。WXY
已有 label-free selector mask 导出及分类/投影特征计算，但现有 audit extractor
同时持有真实标签并生成回顾性 purity/recall；不能将完整输出直接当作冻结 NPZ。
C 分支消费者需要六个无标签数组和 schema-v2 哈希 metadata；其协议所需的
`train.py discover --save-candidate-pool` exporter 与匹配的冻结 NPZ/metadata 在
reviewed branch 不存在。因此当前仅能复用设计原则与本地候选选择能力，不能声称
端到端复现 C 的三 seed 数字。source identity 应基于 `dataset_source_keys` 的稳定
语义，而非可能跨数据视图碰撞的局部位置。未启动训练/聚类、未调整阈值，未移植
C 代码；未修改 `train.py`。接口审计和最小安全 exporter 要求记录于
[`frozen_candidate_pool_interface_audit_20261205.md`](docs/team_bc_branch_review/frozen_candidate_pool_interface_audit_20261205.md)。

### 2026-12-06：EMA-KD 相对 CE 的已知验证 NLL 归因（只读）

针对 seed 2195/2196 EMA-KD 学生相对 CE-only 均未通过 NLL 非劣门，复用已保存的两臂 student checkpoint，在相同的 3,000 条 known-validation 样本上作 fixed 15-bin ECE、Brier、置信度及成对错误转移审计。没有训练、checkpoint 选择、温度拟合或 unknown/test/discovery 数据构造/访问。需要特别注明：known-validation 曾参与 checkpoint 选择，因此是回顾性诊断而非独立确认。

重复信号：seed 2195/2196 EMA-KD 相对 CE 的 NLL 分别 `+0.0800/+0.0941`、ECE `+0.0286/+0.0305`、Brier `+0.0178/+0.0089`；平均 top-1 confidence 增加 `+0.0238/+0.0335`，平均预测熵下降 `−0.0977/−0.1281`。成对转移中，EMA-KD 修复 CE 错误分别 204/232 条，但将 CE 正确变错 229/224 条；两模型皆错的 665/662 条上 EMA-KD confidence 更高（`0.5701→0.6189`、`0.5827→0.6456`），NLL 代价抵消了纠错收益。四组加权 NLL 差精确还原总体差。它提示当前 student logits 更尖锐且残留/新生错误惩罚较重，但不证明唯一因果机制，也不授权后验校准或当前 split 调参。

实现 `scripts/audit_ema_kd_ce_calibration.py` 与专项测试 `tests/test_ema_kd_ce_calibration_audit.py`；测试 `2 passed`，和冻结池/集成专项测试合跑 `14 passed`，Python 编译与 `git diff --check` 通过。机器报告（gitignored）SHA-256 `877D6E5E33BD528DB4C2D9006C56DE69CA6C54C222D75A9F29959478D9A612DE`。完整指标、分组贡献及停止边界见 [`ema_kd_ce_calibration_error_attribution_20261206.md`](docs/team_a_representation/ema_kd_ce_calibration_error_attribution_20261206.md)。未提交或推送。

补充读取 2195/2196 六条学生训练历史：4 个 epoch 均仅有 `known_acc`，未记录逐 epoch NLL/ECE，因此本次无法判断概率质量差异是否与按准确率选点有关。新注册实验如继续，应将独立于 checkpoint-selection 的 known-only 子集上的 NLL/Brier/ECE 作为纯监控端点保存，不能回头用现有验证集调参。

### 2026-12-05：EMA teacher-to-student independent replication 注册（seed 2196）

seed 2195 的 EMA→学生迁移筛查未达到预登记门槛；按其停止规则，不在该 split 调参或重跑。
为判断结果是否 split-specific，另行预登记一个 semantic-hard CIFAR-100 seed 2196 的固定配方
复核，先训练 15 epoch known-only ResNet-34 EMA teacher；只有 teacher 四项质量门槛全部通过，
才按预先固定的三臂 CE-only / online-KD / EMA-KD、4 epoch 学生筛查条件运行。学生阶段仍须
同时检查 EMA-vs-online 优势门及 EMA-vs-CE 非劣门；任何门失败即停止，不做未知类/测试集或
discovery 评估，不扫描权重。完整问题、输入、门槛、停止条件和输出路径见
[`ema_teacher_transfer_independent_replication_seed2196_protocol_20261205.md`](docs/team_a_representation/ema_teacher_transfer_independent_replication_seed2196_protocol_20261205.md)。

seed 2196 semantic-hard split SHA-256：
`E53D330F0D29F4BAD7C77D1F9E0009D4F21365998AE711CFFA754AAB5C1C216D`；60/40 类列表不交叉，
每个 coarse superclass 为 3 known/2 novel，且和此前 142 个 semantic-hard split 的 known 集合
均不同。训练代码实际 known-only bundle 构造结果为 27,000 train / 3,000 validation，两个
dataset 均 `include_unknown=false`。CIFAR-100 数据、CUDA 和预训练缓存均已核实；ResNet-34
ImageNet weights SHA-256 为
`B627A593BCBE140C234610266FE4F8AE95EA42FC881D091C9B6052E6B1D0590F`。运行目录和 audit 输出
启动前不存在。运行环境 Python 3.11.7 / torch 2.14.0+cu126 / torchvision 0.29.0+cu126；
NVIDIA GeForce RTX 4060 Laptop GPU。本实验未提交或推送。

按协议完成 seed 2196 teacher 15 epoch；online/EMA 最佳 epoch 为 13/14。只读 known-only 审计的
online→EMA accuracy `59.80%→65.80%`，NLL `1.8951→1.5519`，normalized within-class cosine
distance 增加 `0.00162`，between/total scatter 增加 `0.01263`，四项 gate 全通过。机器报告
SHA-256 `2A5594C9125E77D93FCD1A61C2E14116FF7E2F0CBF599EF2495E1F6D1FE2244D`，明确无 unknown/test
构造或迭代，尚未训练学生。故按预注册条件进入学生筛查。

三臂 dry-run 核实 27,000/3,000 known-only rows、每 epoch 422 batches、4 epochs、零 teacher-fit
calls、无 unknown/test 数据集构造，且各输出路径全新。CE-only、online-KD、EMA-KD 均完整训练
四 epoch，已知验证集选择 checkpoint。结果 accuracy/NLL/within-distance/scatter：CE
`70.20% / 1.0367 / 0.22968 / 0.43467`，online-KD
`68.37% / 1.1631 / 0.22137 / 0.43766`，EMA-KD
`70.47% / 1.1307 / 0.22072 / 0.43967`。EMA-KD 相对 online-KD 的 accuracy `+2.10 pp`、
NLL `−0.0324`、within `−0.00066`、scatter `+0.00201`，transfer screen 四门通过；相对 CE-only
accuracy `+0.27 pp`、NLL `+0.0941`、within `−0.00896`、scatter `+0.00500`。NLL 超过预登记
`+0.05` 非劣界，因此尽管 online 对比 screen 通过，downstream registration eligibility 为
false。按停止规则，2196 不调参、不重跑、不进入 discovery/unknown/test 评估。此独立 split
复现了 EMA-KD 相对 online-KD 的优势，但未通过相对 CE-only 的 NLL 非劣门，仍不能宣称新类发现
收益。机器报告 SHA-256
`54BA46F8E8AC616FEA72481716BF509972DF3F1A8AB9482E2E0CFA996E04C2FD`；详细协议和结果见
[`ema_teacher_transfer_independent_replication_seed2196_protocol_20261205.md`](docs/team_a_representation/ema_teacher_transfer_independent_replication_seed2196_protocol_20261205.md)。
后续检查发现 `--skip-clustering` 会令旧版 `discovery_report.json` 的
`candidate_purification` 计数保持为 0，即使 opt-in exporter 已生成非空冻结池。已增加独立的
label-free `frozen_candidate_pool` 报告摘要，记录导出样本/候选数与 source/artifact 哈希；
没有回写本次旧输出。回归专项测试 `9 passed`，Python 编译和 `git diff --check` 通过。
后续兼容性审计静态核对了 `origin/qiyuhan` 消费端，并用临时合成 NPZ 实际调用该分支 `load_pool` 及聚类 `main`：六数组 schema-v2 加载成功，合成 K=2 聚类写出 assignment/report，报告确认选 K/聚类未使用 test labels。消费者至少需要两个 candidate 才能聚类。source identity hash 依赖按序 source keys；CIFAR/ImageFolder 的路径语义只在相同 root 和排序下跨运行稳定，generic dataset 对象身份是进程局部。若跳过正式聚类，导出仍可物化供后续分析的 mask，但不表示该次运行实际聚类了该集合。
随后补入 feature-rejector ranking 与 uncertainty-weighted candidate 的合成覆盖：确认 ranking 保留 detector 候选数、weighted mode 保留 mask 且只改权重；专项测试现为 `8 passed`，编译和 diff whitespace 检查通过。

继续审计发现 Team C 的 retrospective evaluator 通过 `source_index` 把冻结池 assignments join 到 `discovery_detail.json`；本地 detail 原先缺少该字段。现让 exporter 与 detail 共用 0..N-1 池内行号，并将 source keys 的顺序哈希保存在无标签 metadata。用临时合成池完整运行 C 分析器，先完成 K=2 聚类，再以 detail labels 做 retrospective join；source indices 对齐、candidate purity 计算成功，report 明确 `labels_loaded_after_clustering=true`，聚类前标签隔离字段为 false。专项测试 `8 passed`，编译和 whitespace 检查通过；没有真实评估数据和标签参与本次验证。
另实现了独立的 `novel_discovery/frozen_candidate_pool.py` schema-v2 写入/读取校验 helper
（不执行 selector 或特征推理），含标签字段拒绝、六数组精确白名单、对齐/唯一索引/有限值检查及
artifact/array/source-index 哈希；合成专项测试 `5 passed`，模块编译与 `git diff --check` 通过。
训练流程接线和真实 source-key 映射仍未实现，因此该 helper 不能单独构成 C 线端到端复现。

同日后续阶段：完成 `train.py discover --save-candidate-pool` opt-in 接线。候选掩码从
正式 discovery 的 `pred_known` 反转得到，复用相同的 `scores_test`、cluster candidate
ranking、purification 与 weighting 函数；池内 `source_index` 明确为 0..N-1 行号，metadata
另记按顺序序列化的 `dataset_source_keys(bundle.test)` 哈希、checkpoint SHA-256、阈值/候选
配置及特征配置。NPZ 仍严格只写六个无标签数组。专项测试已增至 `6 passed`，`py_compile`
和 `git diff --check` 通过。尚未执行真实模型推理导出或聚类；导出范围明确是当前
`bundle.test` 评估池，不能当作新的 independent fresh split 或训练输入。更新审计文档见
[`frozen_candidate_pool_interface_audit_20261205.md`](docs/team_bc_branch_review/frozen_candidate_pool_interface_audit_20261205.md)。

### 2026-12-05：Team C 冻结池真实导出与消费端闭环

为核实 fixture 之外的接口可运行性，复用既有 semantic-hard 60/40 seed 42/43 的 matched-pool
checkpoint/config，固定 `feature_rejector`、known-validation global threshold（95% known
coverage）、detector candidate、无净化；未重训、未改阈值。分别在全新目录对 10,000 条
`bundle.test` 评估样本运行 opt-in exporter，schema-v2 六数组 NPZ、逐数组/artifact/source
index 哈希校验通过；再只读执行 `origin/qiyuhan` 的消费者，assignment 数与 NPZ 候选数吻合，
聚类标签隔离字段为 false，聚类结束后 retrospective join 字段为 true。

固定 projection-PCA(32)+KMeans+K=40 后，seed42/43 候选数为 1059/1000，回顾性候选 purity
为 0.6752/0.7320，unknown recall 为 0.1788/0.1830，unknown-only ACC/NMI/ARI 为
0.2909/0.4957/0.1564 与 0.2787/0.4806/0.1490。相同冻结池按 silhouette auto-K(2..50)
分别选 K=35/31，NMI 相对 K=40 下降、ARI 上升，方向不一致；两 seed 的 unknown recall
仍约 18%，不能据此宣称聚类方案改善。此为接口闭环及候选瓶颈诊断，不是三 seed 确认实验；
checkpoint、候选协议、评分阈值及评测池与 qiyuhan 已发布三 seed 结果不同，禁止直接横向
比较。池源于既有 CIFAR test 评估集，不是 independent fresh split，也不满足 A 线新的
teacher/fresh-split 输入。运行中发现 `--skip-clustering` 下 discovery 报告的
`candidate_purification` 计数为 0，而实际 exporter NPZ 有候选；这是报告字段语义/可读性
问题，真实数应以 NPZ `candidate.sum()` 和消费者的 `candidate_count` 为准，未篡改输出。
聚类后类别召回诊断显示两 seed 的 40 个未知类均有候选，但 raw label 46/98/24/61 都重复处于
约 4%–8% 的低召回区，40 类召回相关系数为 0.439；只记为探索线索，不据此作类别特定调参。
详细协议、结果和边界见
[`frozen_candidate_pool_interface_audit_20261205.md`](docs/team_bc_branch_review/frozen_candidate_pool_interface_audit_20261205.md)。

### 2026-12-06：EMA-KD encoder 梯度相对量级只读审计

复核 seed 2195/2196 六个学生训练配置与逐 epoch 历史，确认各臂共四个 epoch、温度 2，所有数值型
`alpha_*` 除 KD 臂 `alpha_kd=1` 外均为 0；CE-only 的 `alpha_kd=0`，其单独记录的 raw KD 梯度不属于
有效优化贡献。按训练代码的 encoder `autograd.grad` 诊断，两个 seed 中 EMA-KD 和 online-KD 的 raw KD
encoder 梯度范数均在每个 epoch 大于 CE，CE-KD 梯度余弦均为正；EMA 臂相对 online 臂在两 seed 上
都呈现更高的 KD/CE 范数比与更高的平均余弦。该结果排除了“KD encoder 梯度缺失/极小”这一狭义解释，
但不是实际 AdamW 参数更新分解，不能解释或因果归因 NLL 回退。使用的训练历史和验证结果均来自已经
按 known-validation accuracy 选点的既有 runs；本审计不重新评估验证数据、不调参、不重训、不进入
unknown/test/discovery。没有发现可在旧 split 上继续的获准实验；若继续该问题，应预注册独立 split，
并用不参与 checkpoint selection 的固定 known-only 子集记录每轮概率质量诊断。详细计算与边界见
[`ema_kd_encoder_gradient_scale_audit_20261206.md`](docs/team_a_representation/ema_kd_encoder_gradient_scale_audit_20261206.md)。

后续实现交叉核验补充：训练历史中的 `kd_weight_mean/std/ess_fraction` 来自通用诊断权重计算；虽然
standard-KD 臂也记录了随教师不确定性变化的值，但 `pipeline.py` 的 standard KD 实际调用显式令
`uncertainty_weighted=false`，这些权重没有乘入蒸馏损失或其梯度。故本次 raw KD 梯度审计不代表
uncertainty-weighted KD。详细说明已补入审计文档。此次只读代码核验未训练、未评估新数据或修改模型。

下一阶段设计审查：现有 known-only teacher/student bundles 只提供 27k train + 3k checkpoint-selection
validation，transfer runner 假设完整 validation 用于按准确率选点，并禁止 calibration 保留集。直接复用
该 validation 切 monitor 会造成选择/评估重叠，不能解决 NLL 结果的独立性问题。已记录独立 monitor 方案：
按类 450/25/25 划分 27k train、1.5k selection、1.5k sealed monitor，共享数据角色并只评估最终选定
checkpoint。结合已完成的三 split fixed-logit ensemble 回顾审计，下一试验设计保留 CE、online-KD、EMA-KD
三臂；ensemble 对 EMA 的优势不稳定，按停止结论暂不纳入确认性复核。代码接口与 dry-run 尚未实现，因此
未创建 seed 2197，也未开始训练。设计细节见
[`ema_kd_independent_monitor_design_20261206.md`](docs/team_a_representation/ema_kd_independent_monitor_design_20261206.md)。

### 2026-12-06：EMA-KD sealed-monitor seed 2197 预检

完成前置实现与注册核对后，seed `2197` 通过 split/角色审计：语义难分协议 60/40 类、20 个 coarse superclass 各 3 known/2 novel；当前 144 个 semantic-hard split 中 known 集合无重复。已知训练图像固定为 27,000 train、1,500 selection、1,500 sealed monitor，角色 source-key hashes 与 teacher/student bundle 一致；monitor 不进入拟合、checkpoint selection 或校准。CIFAR-100 与 ResNet-34 预训练文件存在且其哈希匹配此前记录，RTX 4060 CUDA 可用，输出路径为空。

`git diff --check`、脚本编译和 focused tests（54 passed）通过。代码复核另发现 transfer 报告的 `screen_pass` 仅合并前五个插入顺序 gate、可能漏掉主 EMA-vs-CE gate；已修正为全部注册门槛均满足才通过。训练命令与角色 hash 见 [`ema_kd_sealed_monitor_transfer_seed2197_protocol_20261206.md`](docs/team_a_representation/ema_kd_sealed_monitor_transfer_seed2197_protocol_20261206.md)。此时仅预检完成，尚无 seed-2197 模型训练结果。

### 2026-12-06：EMA-KD sealed-monitor seed 2197 三臂筛查完成

按已注册配方完成 15 epoch known-only EMA teacher 训练，以及 CE-only、online-teacher KD、EMA-teacher KD 各 4 epoch 学生训练；学生 selection-best epoch/accuracy 为 4/0.7100、3/0.6807、4/0.7040。三个学生冻结后才首次评估 sealed monitor；仅使用 1,500 条 known train 图像保留样本，未构造/遍历 unknown 或 test，未拟合教师/校准器。split、角色 hashes 与预检一致。报告 SHA-256 `BC6CE57A69A7D561EC083C9AF3455FADC6376E7D9032F182E29F3A97DD511D70`。

Monitor accuracy/NLL/Brier/ECE：CE `72.00% / 0.95766 / 0.39696 / 0.06380`，online-KD `69.00% / 1.10580 / 0.42496 / 0.08793`，EMA-KD `70.13% / 1.04517 / 0.41050 / 0.04954`。EMA-KD 相对 online-KD 为 `+1.133 pp` accuracy、`-0.06063` NLL，online 比较四项 gate 全过；相对 CE-only 则为 `-1.867 pp` accuracy、`+0.08751` NLL，分别违反注册的最多 `1 pp` accuracy drop 与 `+0.05` NLL 非劣界，虽然两项几何 gate 通过，整体 `screen_pass=false`、`downstream_registration_eligible=false`。结论：本 split 支持 EMA teacher 优于 online teacher 的 transfer 结果，但 EMA-KD 对 CE 的概率质量退化仍未解决；不进入 discovery，不调参、不复用 monitor 做归因。停止此预注册学生线；后续须另注册假设并使用全新数据角色。详细指标、KD 机制诊断、报告和 checkpoint hashes 见 [`ema_kd_sealed_monitor_transfer_seed2197_protocol_20261206.md`](docs/team_a_representation/ema_kd_sealed_monitor_transfer_seed2197_protocol_20261206.md)。本实验未提交或推送。

### 2026-12-06：Team A KD 候选去重与下一门槛

为决定 seed 2197 后是否再启动一个 KD 变体，交叉核对了近期协议、候选文献筛查及实验日志。uncertainty-weighted KD、quality-aware KD、`alpha_kd=0.5`、confidence-target repair 与 teacher temperature 都已有实现或多 split/固定点证据，结论分别为无稳定端到端增益、seed 敏感、仍未超过 CE 或不支持额外温度处理；不得当作新方向重复搜索。LUD 的 logit-rank objective 机制有区别，但其 teacher quality 前置条件没有满足。当前结论是**不启动新 student KD 训练**；下一步先另行起草 teacher eligibility 预注册协议，明确质量、概率与互补性门槛、样本角色、失败停止规则，再做 dry-run 审核。未新建 split、读取 2197 monitor、加载模型或训练；证据表与决策见 [`team_a_kd_evidence_ledger_and_next_gate_20261206.md`](docs/team_a_representation/team_a_kd_evidence_ledger_and_next_gate_20261206.md)。未提交或推送。

按上述下一步继续写出 teacher eligibility gate protocol 草案，提出 train/selection/gate/sealed-monitor 的互斥角色（每已知类 `440/25/10/25`），固定当前 teacher recipe 与 matched CE 控制，并将 accuracy/NLL 概率质量、CE-error 子集的 teacher true-class ranking 作为资格判断。rank 数值阈值和最小子组样本数仍待设计审阅，文档明确标为 draft，不是注册或训练授权；seed 2197 monitor 未读取，未生成新 split/运行模型。草案见 [`teacher_eligibility_gate_protocol_draft_20261206.md`](docs/team_a_representation/teacher_eligibility_gate_protocol_draft_20261206.md)。

### 2026-12-06：teacher eligibility gate 草案审查与停止

审查发现当前草案不宜进入注册：固定 ResNet-34 EMA teacher recipe 已在 seeds 2195/2196/2197 的 split-matched 学生筛查中重复未通过相对 CE 的概率质量门，另有多 seed true-class rank 审计显示 CE-error 子组 broad top-5 互补性不足。新开 split 重训同一 recipe 的决策价值有限，不解决已观察的 CE-relative NLL 退化。草案的 600-row gate 对 1 pp accuracy margin 缺少精度/功效论证；按既有 seed 2189 CE-error 比例估算，600-row gate 约只有 160 条 CE-error，rank 主终点、效应门槛、最小子组和类覆盖规则也未冻结。上述区间仅为设计警示，并非正式功效分析；未使用 sealed monitor 数据估计不确定性。

决定暂停该草案：不注册、不生成新 split、不训练相同固定 teacher recipe。后续只有在提出不同且可检验的 teacher-recipe 假设、论证样本量并预先固定主终点与停止规则后，才重新设计 fresh 实证。该审查未打开或分析 seed 2197 monitor、未加载模型、未训练或推理。详见 [`teacher_eligibility_gate_design_review_20261206.md`](docs/team_a_representation/teacher_eligibility_gate_design_review_20261206.md)。本次仅本地记录，未提交或推送。

进一步去重了已有不同 teacher 候选记录：MixUp 未过准确率/几何门；RandAugment 虽提高准确率但 NLL/几何门失败；ResNet-50 未过准确率/几何门；DINOv1 虽提高准确率/邻域但 NLL/几何门失败；DINOv2 有 CIFAR-100 retrieval-pretraining 污染风险；iBOT 明确不得作为 DINO 失败后的权重 sweep；SimCLR known-only protocol 尚无适配与 compute 依据。当前没有可直接承接的合格 teacher candidate，故下一阶段不能靠换 split 或小幅改 recipe 续跑；须提出并论证一个此前未被停止规则覆盖的新 teacher/知识信号假设，否则保持停止状态。以上均为既有文档复核，没有重新运行候选试验。

### 2026-12-06：CE 学生作为下一代 teacher 候选初筛（只读）

针对“是否必须由负责人提供新 teacher 权重”的问题，完成论文与本地接口筛查，提出 Born-Again / student-as-teacher 假设：用 known-only CE ResNet-18 的 G0 checkpoint 教师化同构 G1 学生，区别于重复训练弱 ResNet-34 EMA teacher。文献源为 Furlanello et al., *Born Again Neural Networks*, ICML 2018 / arXiv:1805.04770；该 closed-set 结果仅作假设来源，不能外推 GCD。项目现有 CE 学生 checkpoint 保存 known-class metadata，`train_student` 接受外部 `--teacher-ckpt`，故接口看起来可复用，但完整结构/来源校验仍须在新 run dry-run 证明。建议后续三臂为 G0 CE teacher、配对 G1 CE control、G1 CE+standard KD；所有拟合仅 known train，checkpoint selection 与 sealed known monitor 分离。当前仅候选初筛，未生成 split、未加载模型、未训练/推理，也未打开 seed 2197 monitor。未正式注册或授权运行。详细边界及设计见 [`born_again_ce_student_teacher_candidate_screen_20261206.md`](docs/team_a_representation/born_again_ce_student_teacher_candidate_screen_20261206.md)。

### 2026-12-06：CE-only encoder LR stability screen（seed 2199）

为排查 Born-Again seed 2198 CE 表征塌缩是否与 encoder 更新尺度有关，预注册同 split 的 teacher/student 四臂 CE-only 对照，只改变 encoder LR scale（0.1 vs 1.0），head LR 均为 0.001。训练前修正 runner 的 selection/`val` role hash key 映射；专项测试 33 passed，全仓测试 536 passed（1 条既有标量转换 warning），CUDA/权重哈希/配方配对预检通过。Seed 2199 split SHA-256 为 `09A1E66E0F16B490B4D96FF07263A5209A9563C09A623FCC9FD23524AEF9FF31`，分为 27k train、1.5k selection、1.5k sealed monitor。

结果：teacher scale 0.1 与 student scale 0.1 均完成 4 epoch，selection accuracy 分别 71.67% 与 71.47%，四轮表征均 finite/non-collapsed；对应 scale 1.0 均在 epoch 1 后触发零特征范数/零跨样本标准差 guard（首批 CE encoder gradient norm 分别 16.681、16.770，说明 encoder 梯度路径非零）。在这个 seed/split 上，scale 0.1 满足预注册的“避免检测到的塌缩”窄工程结论；不能证明 LR 是 seed 2198 失效的唯一原因，也不是 LR 最优值或 GCD/KD 收益结论。由于两臂失败，sealed monitor 保持未读；没有构造/评估 unknown/test/discovery 数据，没有重跑失败臂。机器报告 SHA-256 `27564AE0014DFD63F3855E106681E3A06D695054BAF0A5EEC1F6489DE164851D`。协议、分臂结果与完整边界见 [`ce_encoder_lr_stability_protocol_20261206_s2199.md`](docs/team_a_representation/ce_encoder_lr_stability_protocol_20261206_s2199.md)。仅本地记录，未提交或推送。

### 2026-12-06：CE-only encoder LR stability independent replication（seed 2200）

为排除 seed 2199 单 split 偶然性，在冻结 seed 2200 后复跑相同四臂 CE-only 对照；配方未改变，仅 data seed/split 改变。候选 known-class 集无历史重复，split SHA-256 `6DA4CB1E42F9D878EAA1265BB376ECE431F5500CDCC3C09F5E9BACBC695F4191`；role ordered hashes（train/selection/monitor）为 `0151A80CE8379515EF452B718BBA42F2DCBB0E08294742CDAE54F9D8A3D3500D`、`2D11AFE97030C435EDCF08F59B9C62612FBA62941C8ABF837A55BF1FB4F5B5F5`、`772F004BBB250627120F1497748FABA9E02BD4E896CEA4A07B9372565C82F019`。teacher/student scale 0.1 均完成四轮，best selection accuracy 分别 71.93%、69.27%，各轮特征健康；scale 1.0 两臂均 epoch 1 表征全零后触发 guard，首批 CE encoder 梯度范数 14.876、17.050。该重复支持“scale 0.1 在两个 split 避免此检测塌缩”的窄工程结论，仍不是因果证明、最优 LR 或 GCD 结论。任一臂失败使 monitor 按协议未读；不补跑。机器报告 SHA-256 `F11D208D2233CD0E2BFE021DA0CD0C12FC7849F8DD3CF1FC9935FD6E335ECAA7`。协议和详细边界见 [`ce_encoder_lr_stability_replication_protocol_20261206_s2200.md`](docs/team_a_representation/ce_encoder_lr_stability_replication_protocol_20261206_s2200.md)。

### 2026-12-06：Born-Again fresh split seed 2201 screen

根据两 split LR 稳定性复现，将 encoder scale 0.1 和 collapse guard 固定在全新 G0 CE、G1 CE、G1+standard KD 三臂（其他原 protocol 配方不变）。seed 2201 独立 split SHA-256 `89D6F5BCD2562B32D24624EADA86F50B298720AF608B70E0DBF66130CB4C0878`，三个 known-only 数据角色 hashes 与所有训练配置一致；三臂均 4 epoch 健康完成，selection-best epoch/accuracy G0 `4/71.27%`、G1-CE `4/71.07%`、G1-KD `3/73.47%`。全部 checkpoint/config 冻结后才打开 1,500-row known sealed monitor，未构造/遍历 unknown/test/discovery。Monitor accuracy/NLL/Brier/ECE/15：G0 `70.67%/1.00272/0.40260/0.06845`，G1-CE `70.20%/0.98719/0.40626/0.06069`，G1-KD `72.40%/0.92173/0.38458/0.04606`；KD 相对 CE accuracy `+2.20 pp`、NLL `-0.06546`、Brier `-0.02168`、ECE `-0.01462`，几何门及 KD 机制均通过，registered screen pass。结果支持在新 split 上进一步预注册 downstream GCD 检验，但不能声称新类发现提升，不能复用 monitor 调参。报告 SHA-256 `87BABD702F4C29887167B3A42637F823532DD747177A62D7A5A53695A60FA9CB`；完整设计、hash 与指标见 [`born_again_ce_student_teacher_protocol_20261206_s2201.md`](docs/team_a_representation/born_again_ce_student_teacher_protocol_20261206_s2201.md)。

### 2026-12-06：Born-Again seed 2201 frozen GCD representation diagnostic

为评估 seed 2201 已通过 known-only monitor gate 的 G1-KD 是否值得做进一步 GCD 研究，先审计常规 `train.py discover`：该入口会重建通用数据 bundle，并使用 validation 校准 detector threshold；它与本次注册的 27k/1.5k/1.5k train/selection/monitor 角色不同，且 monitor 已读取，故没有直接运行默认发现入口。另写隔离 runner，只加载冻结的 G1-CE 与 G1-KD checkpoint、CIFAR-100 test images；不构造 train/selection/monitor、不计算 detector threshold，也不训练或调参。按预注册 oracle diagnostic，用语义 split 的真实 known/novel membership 选出 4,000 个 novel test rows（40 类、每类 100 张），L2-normalized backbone feature → PCA(32, whitening) → L2 normalize → KMeans(K=40, 10 restarts, seed 42)。测试类标签只用于 oracle 子集选择与最终 ACC/NMI/ARI；此流程不是可部署的 novel 候选产生方式，oracle K 也不是 Auto-K。需注意官方 CIFAR-100 test corpus 曾用于项目其他 split 的分析，因此结果是单 split 条件性探索，不视作全新外部测试集。

G1-CE oracle novel-only ACC/NMI/ARI `0.4500/0.52304/0.30002`；G1-Born-Again KD 为 `0.4900/0.54323/0.31502`，差值 `+4.00 pp/+0.02019/+0.01500`。对 4,000 novel images 的 oracle 聚类结果有正向信号，但未评测检测器、候选 recall/purity、Auto-K，也无跨 seed 复现；不得据此宣称端到端 GCD 改善或在该 test corpus 上筛选方法。结果及数据流字段见 [`born_again_oracle_novel_cluster_protocol_20261206_s2201.md`](docs/team_a_representation/born_again_oracle_novel_cluster_protocol_20261206_s2201.md) 与 `analysis/team_a_born_again_student_teacher_20261206_s2201_oracle_novel_cluster.json`（SHA-256 `E268115977FC1CDA70C70BE694823AC4B73F1BABC3EA5A7D86AB01F0ECE14282`）。新增 runner `scripts/run_born_again_oracle_novel_cluster_audit.py` 和隔离测试 3/3 通过；本次不提交、不推送。

### 2026-12-06：Born-Again fresh-split end-to-end GCD seed 2202

预注册 seed 2202 的三臂复核（G0 known-only CE teacher、配对 G1-CE、G1-Born-Again standard KD）完成。运行前修复 runner 配方校验的递归调用，并将校准角色核验改为读取 `calibration_report.json`（校准协议实际不在 `discovery_report.json`）。focused tests `3 passed`，脚本编译、`git diff --check` 和完整预检通过；seed split 与已用 semantic-hard known 集不重复，split SHA-256 `B634461F2566D0CB7ED00ED278654571C039BE4BD76CC07CA0B6A6B25F1F52A6`，训练/selection/calibration 为 27,000/1,500/1,500 且角色哈希在训练配置及发现 bundle 中一致；预训练权重哈希与 torchvision 匹配，配对初始化相同，CUDA 可用。三臂均完成四轮并通过非塌缩/梯度健康门；全部 checkpoint/config 冻结后才构造官方 test bundle。

数据角色说明更正：1,500 calibration 行在 checkpoint 冻结后，先被原 Born-Again screen runner 用于其预注册 known-only 指标/门诊断，随后又被 downstream discovery 用于拟合 95% known-coverage threshold。因此它不是 sealed monitor，发现报告中的 calibration acceptance rate 也不是独立阈值泛化估计；screen gate 仅报告，runner 未以它来选择 checkpoint 或决定是否继续。selection/calibration 在 source index 空间互斥（交集 0），每臂均为 1,500 行；threshold 仅根据已知 calibration 分数拟合，test 标签不参与训练、校准、候选产生或 Auto-K。

已知后选择诊断 G1-CE accuracy/NLL/Brier/ECE-15 为 `72.47%/0.9660/0.3895/0.05831`，G1-KD 为 `74.20%/0.8612/0.3642/0.04633`；该结果通过原 screen gate，但因与后续 calibration 共用同一角色，不称为独立 sealed-monitor 复现。

端到端 frozen pipeline（max-softmax、已知 95% coverage、detector candidates、projection-PCA(32)+KMeans silhouette Auto-K 2–50）结果为：KD 相对 CE 的 AUROC `+0.01209`、AUPR `+0.01289`、FPR95 `-0.01300`、unknown rejection `+0.70 pp`；候选数 `764→802`，purity `0.64267→0.64713`（`+0.45 pp`），unknown recall 两臂均 `1.0`。但 candidate-only unknown ACC/NMI/ARI 分别下降 `1.10/4.35/2.47 pp`；Auto-K `47→33`，两者相对真实 K=40 的绝对误差都为 7。次要 all-unknown oracle-K NMI `+0.01656` 不可部署，不能抵消 candidate-only 指标回退。注册方案虽指定了结果列表，但没有指定单一数值主终点或聚合 pass rule，因此这些配对差异按描述性证据解释；在目标 candidate-only clustering 上未见改善。该单 fresh class split、复用过的 CIFAR-100 test corpus 上的结果方向混合，不应推广、换指标、调参或启动同配方 sweep。若续做，需提出独立于该测试结果的研究理由并另行预注册。

结果与 runner/role 说明见 [`born_again_fresh_split_gcd_confirmation_protocol_20261206_s2202.md`](docs/team_a_representation/born_again_fresh_split_gcd_confirmation_protocol_20261206_s2202.md)、[`run_born_again_fresh_split_gcd_confirmation_s2202.py`](scripts/run_born_again_fresh_split_gcd_confirmation_s2202.py) 和 [`test_born_again_gcd_confirmation.py`](tests/test_born_again_gcd_confirmation.py)。机器结果 SHA-256 `00E05563911395EE814D1612C487E01DDA0E620F67F7E27B7E6C3E91283F0C98`，known-only screen report SHA-256 `B1FAA2406BDED71807C662D0CDB698A7FF22FA20D1051B9B80F3ECEF16C708C6`。本阶段仅本地修改，未提交或推送。

### 2026-12-06：Team A 候选去重审计与 no-go

针对 seed 2202 的 candidate-only clustering 未改善且下游指标方向混合，复核 KD 缩放/不确定性/repair、teacher–CE rank complementarity、类中心与关系蒸馏、superclass taxonomy、LUD/logit-rank 和 Born-Again 下游记录。类中心、taxonomy/coarse、关系蒸馏都有既有试验；teacher 排名互补性及 EMA-KD 的 CE-relative 门槛未通过；LUD 虽含不同的 logit-rank 机制，但仍依赖当前不合格 teacher；seed 2202 未设单一数值主终点，且不可用于反向选择方法。因此当前没有足够独立依据启动新的 Team A 训练，决定 no-go：不构造新损失组合、不生成新 split、不调参或重跑。下一次 fresh 实证须先有新的知识信号来源、独立于 seed 2202 的研究理由、预注册单一主终点及隔离数据角色，并通过 dry-run；若依赖 mixed-pool/novel 语义监督，先协调 B/C 的接口。完整审计见 [`team_a_candidate_dedup_and_no_go_20261206.md`](docs/team_a_representation/team_a_candidate_dedup_and_no_go_20261206.md)。本次仅本地写入，没有加载模型，未推理、训练、提交或推送。

### 2026-12-06：CPF-GCD 与相邻 ViT/GCD 文献可行性筛查

为响应“不局限于 A/B/C 分工”并寻找区别于已有 teacher/KD 的知识信号，复核 CPF-GCD、Dual-Space Spectral Routing 和 SubViT 的 arXiv 全文/摘要及公开代码，再与本地模型接口比对。CPF-GCD 用低秩可组合 primitive field 改写 ViT patch tokens，官方仓库含 CIFAR-100 SimGCD 集成，因此通过机制独立性与数据集相关性初筛；其 CIFAR-100 配方加载 DINOv1 ViT-B/16，使用 224px 输入和 SimGCD 混合 known/unlabeled 目标，训练 200 epoch。相对地，本地模型仅有 ResNet/MobileNet 全局向量，当前注册 CIFAR 配方为 64px，且无 DINOv1/ViT 权重缓存，不能直接把官方方法作为当前 CNN 的 drop-in。公平验证至少要有相同 ViT/backbone/pretrain/transform/horizon 的无 CPF 对照，且需确认 standalone 模块许可范围及 checkpoint provenance。Dual-Space 与已有 12/3 文献筛查重叠，本轮不重复复核；其官方代码仍未定位。SubViT 面向 CUB/飞机/汽车细粒度 GCD，链接仓库暂为空，不作为当前实现候选。

决策：CPF 进入无训练的架构可行性 dry-run 候选，不启动性能实验、不下载大 checkpoint、不改主模型或默认配置；若检查发现不能获得兼容预训练/公平 ViT 对照，则 no-go。本轮仅引用既有文档中的 seed 2202 结论，没有二次分析其机器输出，也没有据此选择 CPF 的结构、阈值或超参；未构造新 split、未加载模型或数据、未训练/推理/提交/推送。详细实现需求和来源见 [`cpf_gcd_candidate_feasibility_screen_20261206.md`](docs/team_a_representation/cpf_gcd_candidate_feasibility_screen_20261206.md)。

### 2026-12-06：CPF token 原型合成张量 dry-run

为验证候选模块而不污染现有 CNN trainer，新增独立 token prototype `novel_discovery/compositional_primitive_field.py` 和测试 `tests/test_compositional_primitive_field.py`。模块接受 `[B,N,D]` patch tokens，保留残差输出及可选 assignment/attention 诊断；尚未连入 `UKDNet`、checkpoint 工厂、teacher/student trainer 或 discovery pipeline。实现参考论文机制，并用官方仓库确认归一化轴；没有复制或执行上游文件。首轮测试抓到的是我写错的 `data_assignment` 测试归一化轴（应沿 patch 维对每个原语求和），修正测试断言后，focused tests `14 passed`，模块与测试编译通过。

另用随机权重 torchvision ViT-B/16 做合成 GPU 结构测试：224 输入产生 `[2,196,768]` patch tokens，接 CPF 和 100 类线性头，前向/反向 finite，RTX 4060 peak allocated CUDA memory `0.999 GiB`。随后从固定 revision `facebookresearch/dino:7c446df5b9f45747937fb0d72314eb9f7b66930a` 成功加载官方 `dino_vitb16(pretrained=True)` checkpoint；该 revision 的官方 `hubconf.py` 指向 `dl.fbaipublicfiles.com/dino/` 并以 `strict=True` 加载。权重文件 343,242,485 bytes，本机计算 SHA-256 `bf34ad0f424b9029b593e8dc3ed553bf26e88bcba0d32bf3e62a6209cb64c85e`（仅本机身份记录，未与独立上游 checksum 对照）。在随机合成 `[2,3,224,224]` 输入上得到含 CLS 的 `[2,197,768]` tokens，CPF 与合成 100 类头完成 finite forward/backward，CPF 参数梯度均 finite，RTX 4060 peak allocated memory `0.992 GiB`。这证明 pinned 官方预训练入口与 CPF patch-token 接口兼容，不证明训练吞吐/含 optimizer 的完整显存预算或方法收益。额外 trainer 接口审计发现现有 `UKDNet` 仅支持 ResNet/MobileNet，训练器也依赖 CNN feature/optimizer 约定，不能直接用 `train_student` 跑 ViT；当前 CIFAR transform profile 虽可 resize 到 224，但不是上游 CPF recipe 的自动等价物。因此仅 checkpoint/API gate 通过，暂不改主模型/默认配置；下一步必须先独立注册 ViT-only CPF/无 CPF 配对协议、数据角色/主终点，并完成 optimizer-state/memory dry-run。未读 CIFAR-100、未构造 split、未训练/评估、未提交/推送。详细记录见 [`cpf_gcd_candidate_feasibility_screen_20261206.md`](docs/team_a_representation/cpf_gcd_candidate_feasibility_screen_20261206.md)。

随后完成独立 ViT adapter 和合成两视图 optimizer dry-run：新增 `DinoCpfFeatureAdapter`，CPF/无 CPF 两臂共用 DINO intermediate-token contract 与 `CLS + mean(patches)` readout，可选按官方约定只解冻最后 transformer block；不接 `UKDNet`。审计确认本地现成 NT-Xent 与 SupCon 可复用，但没有 CPF 所需跨视图 self-distillation 和 mean-entropy，因此新增隔离 `SimGCDTwoViewObjective` 组合现成 SupCon/NT-Xent 并实现这两项。测试直接对照 pinned upstream 训练公式、温度 schedule、loss weighting、两视图 shape 和梯度；曾有 6 个 fixture 因 warmup horizon 设置不合法失败，按上游要求令小 epoch 测试明确传入合法 warmup 后，focused suite `36 passed`。Fake-backbone tests 也验证两臂 shape/配对权重/最后 block 梯度/state-dict round-trip/非法 token contract。再以缓存 DINO-B/16 权重、合成 `[2,3,224,224]` 底图生成两组小噪声 view（模型实际输入 `[4,3,224,224]`）、CPF M/H=16/16、末块解冻、上游三层 DINOHead 形状和 SimGCD objective 做一轮 SGD(momentum=0.9)。得到 41,222,915 trainable parameters、55 optimizer-state tensors、所有 loss/梯度/更新有限；首轮峰值 allocated/reserved 为 `0.940/1.047 GiB`。复测加入实际 DINO no-CPF 控制前向，控制与 CPF feature shape 均 `[4,768]` 且 finite；最终峰值 allocated/reserved 为 `1,009,869,824 / 1,124,073,472` bytes（约 `0.940/1.047 GiB`）。随机初始化 CPF 与控制的输出差异只用于确认接口路径，不是性能结果。该 dry-run 验证了合成两视图的特征/目标/优化器链路，但 Gaussian noise 不是官方增强、仅一个 underlying batch=2、没有 dataloader/scheduler/resume/evaluation，不代表官方 batch128 或完整训练预算。进一步核对 pinned upstream 的 output dimension 是 `num_labeled_classes + num_unlabeled_classes`（由 class split 给定），而本地发现流程可使用 K-free Auto-K；故 faithful SimGCD 结果会带已知总类别数先验，不能直接表述为现有 K-free workflow 的改进。协议仍标记为 draft，未注册/不授权数据训练；独立评估来源、known-K/K-free 研究范围、primary endpoint 数值 margin、正式数据角色/停机规则仍需锁定。无 CIFAR、split 或正式训练，未改默认配置、未提交/推送。详见 [`cpf_vit_paired_feasibility_protocol_draft_20261206.md`](docs/team_a_representation/cpf_vit_paired_feasibility_protocol_draft_20261206.md)。

### 2026-12-07：CPF 项目主题边界与 K-free 接口审计

为按开题/中期材料确定下一步方向，重新用 UTF-8 抽取并核对两份 DOCX 原文：项目主线是已知分类、未知检测与无监督新类聚类一体化，并以不确定性感知知识蒸馏为核心；中期明确未知类别总数由无标签数据自动估计，真实类别数只用于最终回顾性评价。因此官方 CPF-SimGCD 的 `K_labeled + K_unlabeled` 输出头与联合类别数先验不符合本项目当前 K-free 主协议，不能以其 faithful run 作为项目主结果。只读比对 `DinoCpfFeatureAdapter`、`SimGCDTwoViewObjective`、`UKDNet`、冻结候选池和 Auto-K：现有 adapter 仅输出 `[B,D]` 全局特征，没有 UKDNet 多头输出；候选导出需已知分类特征、projection、风险分数及候选 mask；现有 Auto-K 则只用候选几何和预设上界，可继续保持 K-free。故 CPF 如保留，只能作为严格匹配 ViT baseline 下、接入项目既定 K-free discovery readout 的补充表征 ablation，不能声称验证了 uncertainty-KD；官方 SimGCD loss 也不能带总 K 原样照搬。CIFAR-100 test corpus 已用于历史实验，任何新 CIFAR 结果只能作探索性 fresh-split screen；确认性研究需事前指定独立评估源。未访问数据/历史 test 输出、未建 split、未加载 checkpoint、未推理/训练；未改源代码、未提交或推送。详细边界和进入实验前五项门见 [`cpf_project_scope_kfree_integration_audit_20261207.md`](docs/team_a_representation/cpf_project_scope_kfree_integration_audit_20261207.md)。

### 2026-12-07：CMS K-free 与标签隔离审计

按 AdaGCD 筛查的下一步要求，固定审计其引用的官方 CMS 仓库 commit `3ed860eb7e1ed6879706ff6660f64be8641d52ec`，只读检查训练、`test_agglo` K 选择、mean-shift 聚类入口和 CIFAR loader。训练损失本身仅将已标注 known labels 用于 supervised contrastive；但训练结束后每 epoch 都把评估集真值传给 `test_agglo`，而该函数按评估集 old-class clustering accuracy 选择 `estimated_k`，并用其作为 `img_agglo_score` 选择 checkpoint。默认非 inductive 路径将 `train=False` 的官方 test dataset 直接设为该 loader，构成 test-label K/checkpoint selection leakage。下游聚类脚本从 checkpoint 读取已选好的 `k`，并未提供独立 label-free Auto-K。仓库名中的 mean-shift 与实际 Ward-linkage/fcluster 读出也需区分。GitHub API 未识别许可证，固定 commit tree 无 LICENSE。结论：CMS 不符合本项目中期材料的“真实 K 仅用于最终回顾评价”，不移植、不复现、不训练；本地 KNN 邻域相关实现与实验已较充分，不能重复照搬。CPF、AdaGCD、CMS 三候选目前均未通过 K-free 与可复现性/隔离门，不以候选筛查本身作为启动训练的理由。完整证据与源码链接见 [`cms_kfree_label_isolation_audit_20261207.md`](docs/team_a_representation/cms_kfree_label_isolation_audit_20261207.md)。本阶段仅联网读取固定 revision 的公开元数据/源文件并写入审计记录；未下载或执行上游代码，未访问本地数据/checkpoint，未创建 split、推理或训练。未提交或推送。

### 2026-12-07：冻结 Auto-K 曲线形态审计（seed 2112）

为落实既有 seed-2112 selector 报告建议的诊断，只读取 `analysis/auto_k_selector_s2112.json` 中 silhouette arm 的 `cluster_diagnostics[*].{k,silhouette}` 字段。K=2–50 共 49 点，峰值在 K=26 (`0.123206`)，K=50 为 `0.111586`（峰值的 90.6%）；第二高点 K=33 (`0.121272`)，仅低约 1.57%，其余高值散布在 K=28–47。故曲线不是上界处持续上升，而是中高 K 的非单调宽平台/弱峰，不能把单点 argmax 视为清晰 K 证据。此审计未读取 ground-truth K、ACC/NMI/ARI、未知标签或 purity 字段，也未重新加载特征/图像/checkpoint 或重跑聚类；不据此调整上界或默认 selector。下一步若有独立评估来源，可预注册候选池 subsample 下 silhouette-vs-K 的不确定性选择规则；它不同于已做过的随机初始化/assignment stability，但尚未证明更优，需 synthetic-only 契约测试、fresh split 与独立主终点后才可考虑实验。本地记录见 [`auto_k_s2112_curve_shape_audit_20261207.md`](docs/team_a_representation/auto_k_s2112_curve_shape_audit_20261207.md)。本阶段为冻结报告的描述性审计，无代码/数据/模型变更，无训练、推理、split 创建、提交或推送。

### 2026-12-07：重采样 silhouette 不确定性 Auto-K 合成原型

针对 seed-2112 silhouette-vs-K 弱峰，新增隔离候选实现 `novel_discovery/auto_k_uncertainty.py`：20 次无放回 subsampling，对配对的每个 K 计算 silhouette 均值/SE，按 one-SE rule 取落入峰值 1 SE 内的最小 K。原型只有 feature/max-K 输入，不接生产 pipeline、不改默认参数，返回完整逐 K 诊断。新增 `tests/test_auto_k_uncertainty.py` 用 synthetic blobs 覆盖三簇恢复、one-SE 纯函数在平台上选择最小合格 K、固定 seed 重现、非法形状和塌缩分区 fail-fast；`4 passed`，py_compile 通过。首轮测试暴露 fixture 对 4 行输入抽样下限的误解，已修正测试以直接验证重复点造成的塌缩防护。Focused 测试仍提示该边界下 sklearn 预期的 `ConvergenceWarning`，之后实现按 contract 中止，不会把无效 silhouette 静默输出。

暂不在真实候选池运行：seed 2112/2202 保存的发现产物无 candidate feature matrix；seed 2202 还使用历史已评估过的官方 CIFAR-100 test corpus。重新提取 embedding 会引入重复数据使用，而目前没有独立角色/外部池可用于验证，因此不能据合成测试声称 Auto-K 改善。完整规则、限制与实验门见 [`auto_k_subsample_silhouette_prototype_20261207.md`](docs/team_a_representation/auto_k_subsample_silhouette_prototype_20261207.md)。本阶段新增隔离代码/合成测试；无真实数据、模型 checkpoint、split、推理或训练；未改生产默认、未提交或推送。

### 2026-12-07：K-free GCD 文献候选筛查（AdaGCD）

CPF-SimGCD 的固定总类别数先验与中期材料的 Auto-K 边界不符，遂检索“无需预知未知类别数”的 GCD 候选，读取 Yan et al. 的 AdaGCD（arXiv:2507.01711）HTML 全文方法/实验段落和 API 元数据，并对 GitHub REST 做论文标题、`AdaGCD`、`AdaSlot` 仓库搜索。AdaGCD 以 DINO 局部特征、Adaptive Slot Attention、masked slot decoder 重构及图像级监督/无监督对比学习组织表征；摘要声称不需先验未知类别数，且覆盖 CIFAR-100/CUB，方向比固定总 K 的 SimGCD 更贴近项目要求。但动态 component-slot 数不等同于最终数据集 novel-cluster K 自动估计：正文仍列出 CIFAR 80 known/100 total，最终 assignment/评估是否用 oracle K、如何分配 cluster 未充分说明；`K_max=50` 只是局部 slot 容量。本次有限检索未定位到可信作者官方 repo，许可证、标签隔离与数据角色也无法审计。AdaGCD 与 CPF 同属 DINO 局部 slot/patch 结构，且其 SupCon/unsupervised contrastive 与本地已有目标有重叠；仅“用了动态 slot”不足以启动移植/训练。结论：保留为待核验候选，不实现、不训练；下一阶段只查补充材料/作者正式代码与最终 K 选择协议，并按项目 K-free Auto-K、known-only校准和 sealed-label 规则审查。若无法证明确实 K-free 或无法确认代码/许可，停止该方向。未下载代码/权重/数据，未访问项目数据或生成 split。详见 [`kfree_gcd_candidate_screen_20261207.md`](docs/team_a_representation/kfree_gcd_candidate_screen_20261207.md)。

### 2026-12-07：重采样 silhouette one-SE 合成压力测试结论

执行预注册 `scripts/run_auto_k_synthetic_stress.py`：4 种合成几何（平衡分离、不平衡分离、平衡重叠、层级配对簇），每种 10 个 seed；比较全样本 silhouette argmax 与 12 次、80% 无放回 subsampling 的 one-SE 规则，搜索 K=2–10，`n_init=5`。40/40 配对选择的 K 完全相同，配对绝对 K 误差变化为 0。两方法在分离簇上精确率均为 90%、MAE 0.2；重叠簇均为 10%、MAE 2.3；层级簇均未命中 K=6、MAE 3.1。当前原型无合成证据支持其改善，判定 no-go：不接生产 pipeline、不改默认、不在当前协议下启动真实数据实验，也不事后调节 multiplier/sample fraction。该结果仅限所测合成设定，不作为真实数据无效性的证明。机器 JSON SHA-256 `FAD0287A3F6E54D09975BCB3E9AD70FB0F85677E6343B16B83DB2560874D1295`；细节见 [`auto_k_subsample_silhouette_synthetic_protocol_20261207.md`](docs/team_a_representation/auto_k_subsample_silhouette_synthetic_protocol_20261207.md)。本阶段只使用合成矩阵、未读项目数据/checkpoint/真实标签、未创建 split、推理或训练。

### 2026-12-07：AdaGCD 端到端 K-free 与代码补充核查

按候选筛查的下一道门检查 arXiv v1 HTML/API/源包。源包没有独立补充材料；主文中的 AdaSlot 输出是每图 `K_max × D` slots，默认 `K_max=50` 是容量上界。主文评估描述为“对整个数据集聚类”并以 Hungarian matching 对真值计 All/Old/New accuracy，但没交代从表征到最终离散数据集类别分配、估计 novel cluster 数的算法；数据协议虽说明 known-label 验证集来源，也未明确其训练/模型选择角色。因此动态 per-image slots 不能证明端到端 K-free，也无法审计完整标签角色。GitHub 精确 `"AdaGCD"` repository 页面显示 0 结果，REST API 本次被 rate limit（403）；只能说有限检索未定位官方实现，不能断言不存在。维持 no-go：不实现、不训练，待最终 K-free 算法、数据角色及官方代码/许可证均可核验后再议。记录更新见 [`kfree_gcd_candidate_screen_20261207.md`](docs/team_a_representation/kfree_gcd_candidate_screen_20261207.md)。只读取论文资料和公开检索页面，未运行/下载代码、权重或数据，未读取项目图像/checkpoint/labels，未训练、推理或建 split。

### 2026-12-07：Gap Statistic Auto-K 合成筛查（no-go）

新增独立合成 runner `scripts/run_auto_k_gap_synthetic.py`，先锁定 PCA 旋转 bounding-box uniform reference、B=10、K=1–10、`n_init=5` 及 Gap 一标准误选择规则，再按既有四种几何 × 10 个生成 seed 与 silhouette argmax 配对比较。主筛查三种几何（30 seeds）Gap pooled MAE=`0.8`、silhouette=`0.9`，仅改善 `0.1 K`，未达到预注册 `0.5 K` 门槛；分离两种几何 exact rate 是 `100%` vs `90%`，通过另一门槛，但重叠几何 Gap MAE `2.4` 略差于 silhouette `2.3`，精确率 `20%` vs `10%`且波动较大。层级诊断两者都只识别出约 3 个 coarse groups。联合准入条件失败，停止该配置，不进入下一轮、真实数据或调参。结果 SHA-256 `7A74FE6D11E66DDA2E97C601F3612121554DCCCE3E5D893530859BAA122C1C52`；合并聚焦测试 `7 passed`。协议与分项见 [`auto_k_gap_synthetic_screen_protocol_20261207.md`](docs/team_a_representation/auto_k_gap_synthetic_screen_protocol_20261207.md)。仅合成数据/标签评分；未访问真实项目数据、模型 checkpoint、训练/推理、建 split 或改生产默认。

### 2026-12-07：fresh class split 跨实验图像来源重叠审计

只读比较 semantic-hard seeds 2195、2196、2197、2201、2202 的 split JSON `known_classes`。尽管每个 seed 的 known-class 列表都不同，任意两组仍共享 32–42 个 known 类，即 CIFAR-100 train 中共享 16,000–21,000 个潜在图像 ID（各自 60 known 类池的 53.3%–70.0%）。因此单次实验内部角色互斥仍成立，但不同 seed 不是图像样本独立的 replication；它们更准确是重复 class-partition/role assignment screens。例：2197–2202 有 32 个共同 known 类，按独立随机角色分配近似，monitor→另一 seed train 的跨角色重叠期望约 720 行；这不是实际逐样本交集，本审计未读取 CIFAR labels/images 来算精确值。后续不能把这些 seed 当独立样本合并推断；若需样本独立确认性复现，需要图像 ID 级不相交来源或外部数据。完整 pairwise 交集与解释见 [`cross_split_source_overlap_audit_20261207.md`](docs/team_a_representation/cross_split_source_overlap_audit_20261207.md)。本次只读取 split JSON 中 class IDs，未读 CIFAR train/test 文件或图像/标签、未加载模型、训练、推理、建 split、提交或推送。

### 2026-12-07：CUB-200-2011 官方外部数据源获取与适配初筛

为寻找独立于 CIFAR-100 的图像来源，核验 Caltech 官方 CUB 页面和 DOI `10.22002/D1.20098`。官方 `CUB_200_2011.tgz` Range GET 可访问，精确长度 `1,150,585,339` bytes；但实测吞吐约 14–15 KB/s，约 50 秒仅收取 835,584 bytes，估算完整下载需约 22 小时以上，故停止低效下载。该 ignored 路径目前只保留不可解包的续传片段，不代表数据已获取；官方源图像限非商业研究/教育，且官方警告与 ImageNet 有重叠。Hugging Face 两个候选仓库未含可核验完整数据，未采用第三方重打包。

代码审计显示通用 ImageFolder 支持按类名映射 split，要求独立 `train/`、`test/` 目录；CUB 原档需依据 `train_test_split.txt` 先做安全目录映射。普通训练/发现 CLI 可选 ImageFolder，但 A 线 known-only teacher/student runner 仍是 CIFAR-100 专用。更关键的是，原 student training loop 会将 discovery batch 中 `is_known/raw_label` 用于每 epoch 的 candidate recall、novel per-class recall 统计；虽然这些标签未入 loss/optimizer，但写进 history 会暴露未封存标签反馈。已新增默认封存行为：`train_student` 默认使用 `TwoViewDataset(include_metadata=False)`，训练器只收到 discovery 图像视图，标签派生诊断输出为 null；显式 `--allow-discovery-label-diagnostics` 才开放 metadata，并标注会破坏 sealed-label。损失、候选/梯度路径未改。回溯本机 20 个含 discovery loss 的 A 线 train history，没有发现非零 known/unknown 派生指标或非空按类召回统计；范围仅限本机匹配记录，不证明全部历史/他机情况。新增专项测试；`tests/test_core_behaviors.py tests/test_classification_view_consistency.py tests/test_discovery_label_isolation.py` 共 `349 passed`（1 条既有 tensor-to-scalar warning），py_compile 与 `git diff --check` 通过。未读取 CIFAR 图像/标签、checkpoint 或 monitor；未建 split、训练、推理、提交或推送。CUB 未完整下载；续传片段仍不可解包。详见 [`cub_external_source_accessibility_20261207.md`](docs/team_a_representation/cub_external_source_accessibility_20261207.md)。

### 2026-12-07：Stanford Dogs 数据完整性与 novel 标签屏蔽 dry-run

新增独立只读审计器 `scripts/audit_stanford_dogs_dataset.py`，核对用户本地 Stanford Dogs 官方 MAT 清单、目录/标注映射和图像可读性，并对候选 known/novel train view 执行标签屏蔽断言。结果：120 类、20,580 张图；官方 train/test 分别 12,000/8,580，互斥并覆盖全量；MAT 标签与 synset 目录一致；所有图片可读、标注齐全；train 每类 100 张，test 每类 48–152 张。为延续本项目 CIFAR-100 60/40 类别比例，seed 20261207 生成 72 known/48 novel draft（partition digest `E47372C57D3C3B8CA0039F4A9990868521D5BB0BC4FAA54BD2386451DDF45BA0`）；纯 dry-run 中训练清单被视作 7,200 known-label 与 4,800 novel-label-masked 行。该类别划分仍是 draft，不是已冻结实验 split；没有加载模型、构造 test Dataset、训练或推理。官方 Stanford 页面说明图片来自 ImageNet，但未找到明确独立的 Stanford Dogs 图片许可条款；许可仍是正式实验前置门，且为避免预训练来源重叠，若获准开展应考虑 from-scratch。

继续新增隔离 `StanfordDogsImageView`：`hidden` 视图每条只返回图像；`known_train` 仅返回 known 连续标签；`evaluation` 只允许在官方 test list 显式读取。审计器与视图测试共 `13 passed`，py_compile 及 `git diff --check` 通过。完整限制见 [`stanford_dogs_dataset_dryrun_20261207.md`](docs/team_a_representation/stanford_dogs_dataset_dryrun_20261207.md)；机器 JSON 在 gitignored `analysis/stanford_dogs_dataset_audit_20261207.json`。本阶段只新增隔离审计/视图代码与记录，不改 CIFAR runner、不接入正式训练、不提交或推送。

### 2026-12-09：Stanford Dogs 精确内容重复审计与安全子集规则

继续只读 Stanford Dogs 清单与图片 bytes，未训练或推理。发现官方 train/test 的路径互斥不等于图像内容独立：train 内有 40 条、test 内有 12 条额外 exact-byte 副本；train/test 共享 37 组内容，其中 14 组跨犬种标签，候选 72/48 known/novel 类划分中有 8 组跨角色。新增 `exact_content_safe_partition`：移除跨犬种同内容组，单类副本只留一个，test 额外移除所有与原 train 有内容重合的条目。清洗后保留 train/test `11,931/8,523` 图，并断言精确 hash 交集为零；不能据此排除视觉近重复。专项审计/视图测试 `15 passed`，编译和 `git diff --check` 通过。该规则仍是 draft 协议，不是正式 split 或训练结果；未改 CIFAR runner，未提交或推送。详见 [`stanford_dogs_dataset_dryrun_20261207.md`](docs/team_a_representation/stanford_dogs_dataset_dryrun_20261207.md)。

### 2026-12-09：Stanford Dogs draft manifest 与 sealed role 构造

在 seed `20261207` 候选划分上生成 `splits/stanford_dogs/draft_20261209_manifest.json`，保存 safe train/test 路径、known/novel 类、官方 MAT 与代码 SHA-256、角色路径 digest。safe train/test 为 `11,931/8,523`；known 类每类分层 fit/selection/calibration=`5,732/720/720`（selection/calibration 每类各 10，fit 每类 76–80）。从 fit pool 每类近似对半得到 student known-labeled `2,858`（每类 38–40）；剩余 `2,874` known-unlabeled 与 `4,759` novel-unlabeled 合为仅含路径的 hidden pool `7,633`。最终评价部分只存安全 test 路径，不带标签。

新增 manifest 完整性验证和 `StanfordDogsImageView(paths=...)` 的路径白名单；真实图像 smoke 分别从 known/hidden view 解码一张 RGB 图。torch `2.14.0+cu126`、RTX 4060 Laptop `8 GB`。专项测试 `18 passed`，编译及 `git diff --check` 通过。代码审计确认 strict A-line teacher/student runner 目前仅支持 CIFAR-100；Dogs 需要独立 runner。Stanford/ImageNet 许可仍待核实，且来源重叠要求 from-scratch；当前只验证数据读取，未跑模型、未访问终测标签。完整协议与限制见 [`stanford_dogs_dataset_dryrun_20261207.md`](docs/team_a_representation/stanford_dogs_dataset_dryrun_20261207.md)。未提交或推送。

### 2026-12-09：不确定性知识蒸馏证据对齐审计

按开题“基于不确定性知识蒸馏的新类发现方法”收紧 A 线主张，逐项对齐代码机制与既有完整发现结果。结论：learned confidence/error head 是已知标签监督的风险代理，MC dropout mutual information 是当前模型随机 dropout 路径下的 epistemic 估计，predictive entropy 混合多种不确定性；full-KL `exp(-u)` 与 uncertainty-gated DKD 均确实改变过 KD 权重并产生学生更新，但尚未在拒识、known utility、候选质量、Auto-K 与聚类结果上稳定共同改善。旧 CIFAR test 已在项目历史中重复使用，semantic-hard seeds 的图像角色也大量重叠，不适合继续选方法或冒充独立确认性重复。

### 2026-12-10：uncertainty estimator 去重与设计精度探针

停止继续扫描 `exp(-u)`、MC 次数或 UA-DKD 系数。新增 estimator qualification 协议草案，限定为尚未对 max-softmax error baseline 做统一配对资格比较的 MC epistemic / predictive entropy；learned uncertainty head 不再列为新实验候选。其四个既有 known-validation 对比（seeds 2173/2176/2180/2181）AUROC 均低于 baseline `2.56–6.86 pp`，只作为内部去重/停线证据，不作总体显著性结论。门槛只资格化 known-only 错误风险信号，不证明对学生或 novel classes 有因果蒸馏价值。历史 JSON 没有逐样本 paired scores；因此只在已有 seed 2173/2176 冻结 teacher 的 known-validation 上做设计精度探针：每 teacher 三个 MC RNG seed、每次 4-pass，按类别及类内图像两层 bootstrap 500 次，只输出宽度/波动，不报告增益方向。3,000-row 的平均中央 90% paired-AUROC bootstrap 宽度为 MI `0.0358–0.0359`、predictive entropy `0.0127–0.0130`；三次 MC realization 的 paired-delta SD 为 MI `0.0057/0.0122`、predictive entropy `0.0020/0.0011`。这些验证集参与过 checkpoint selection，且 MC-seed 方差仅由三次重复估计，不能作为资格结论。形成一个 CIFAR 内部筛选的角色预算候选：每类 `fit/selection/calibration/qualification=400/25/25/50`，合计 `24k/1.5k/1.5k/3k`；teacher fit 比既有 450/class 少 `11.1%`，且该预算尚未通过精度论证。MC 主比较固定为现有 KD 路径的 mean-logit 预测错误与 max-softmax-error 基线，4-pass MC mutual information/predictive entropy；不搜索 MC 次数。通用 `build_data_bundle` 会构造 unknown/test 对象，未来 runner 必须避免调用并从 role manifest 只读已知角色。草案仍未注册：最小效应、样本量/区间精度论证及数据来源资格尚未闭合；CIFAR 只能考虑内部筛选级别，Stanford Dogs 仍待许可/来源审查。该设计不等同于 12 月 6 日已暂停的固定 teacher recipe eligibility gate，不复用其样本量/阈值。详见 [`uncertainty_kd_evidence_alignment_20261209.md`](docs/team_a_representation/uncertainty_kd_evidence_alignment_20261209.md) 与 [`uncertainty_estimator_qualification_protocol_draft_20261209.md`](docs/team_a_representation/uncertainty_estimator_qualification_protocol_draft_20261209.md)。本次只审阅 known-only checkpoint/config 和两个已知验证集并进行只读推理；未构造/迭代 unknown pool、novel/test dataset，未训练、建 split、更改默认参数、提交或推送。

### 2026-12-10：估计器资格筛选预算曲线与推断目标修订

在已知验证图像上继续做只读精度规划，比较每类 `10/20/25/40/50/75/100` 行预算，固定 4-pass MC、三个 RNG realization；每个预算用分层有放回重采样 300–400 次。纠正了先前两个易混的方差目标：主 estimand 若是当前 split 固定的 60 个 known classes，应固定类别、仅重采样每类图像；类别与图像一起重采样只作为类间异质性敏感性指标，不将类别视作 CIFAR 任意类的随机总体。旧 validation 每类部分只有 39 行，目标大于可用数时明确用有放回抽样。

50/class（3,000 rows）固定类别的平均中央 90% paired-AUROC 区间宽度：MI `0.0227–0.0229`、predictive entropy `0.0082–0.0089`；100/class 约 `0.0155–0.0169/0.0058–0.0060`。两层类别+图像重采样下，50/class 约 `0.0349–0.0353/0.0128–0.0141`，100/class 仍约 `0.0318–0.0325/0.0116–0.0131`，说明每类继续加图不能消除固定 60 类之间的差异。数值只作旧验证集规划探针，checkpoint 参与过 selection，且 MC seed 仅 3 次；不能作为资格结论、正式覆盖率或功效证明，也未用于选择哪一分数效果更好。资格协议现规定固定类别的图像 bootstrap 为主、类别+图像 bootstrap 为敏感性分析；`400/25/25/50` 候选 role budget 仍未闭合（selection 仅 25/class 的 checkpoint 选择稳定性待审），最小 AUROC 有意义增益与角色分配精度目标仍待论证。本次只访问 CIFAR 已知训练来源中的已知验证角色和 known labels；未实例化/迭代 unknown/test，未训练、建 split、改默认、提交或推送。详见 qualification protocol 与 evidence alignment。

### 2026-12-10：GCD 主线 RCA 置信度蒸馏候选审查

为回到开题主线，定向审读 ICML 2026 *Reliable Confidence Alignment for Generalized Category Discovery*（RCA）全文及本地 mixed-pool student 入口。RCA 以已知标签 Dirichlet evidence anchor（RAC）稳定 old-class 置信度，再对 mixed unlabeled 两视图做 Dirichlet 均值 KL + 二阶浓度 KL（CCA）。论文 CIFAR-100 SimGCD 的 `All/Old/New` 从 `79.4/78.4/81.6` 提高到 `82.9/83.2/82.2`；但原方法使用已知+新类总类别数作为分类输出，标准 CIFAR100 设置为 80 known / 100 total，与本项目中期“不输入 novel K、由 Auto-K 估计类别数”的硬边界冲突，不能照搬作主结果。

本地 `train_student` 已支持 mixed discovery loader 和标签屏蔽的双视图；`alpha_discovery_known_consistency` 已实现 EMA/teacher 高置信同类锚点的第一阶伪标签一致性，说明 RCA 的一阶部分有相邻既有功能。当前 `UKDNet` 只有 K-known logits、scalar uncertainty 及独立 rejection 分支，没有 per-class evidence/Dirichlet concentration 或二阶 distribution KL；完整 RCA 需要新建 evidential head/loss。进一步适配为 `K_known + pooled unknown` 可避免提供 novel 总类数，但不再是原论文方法，且 pooled unknown 可能掩盖类内新类结构；需先把未知质量与 Auto-K 特征聚类的职责定义清楚。

当前保留为主线候选，不做前置 teacher-error 资格审计，也不立即改代码/训练。下一阶段应形成单一 K-free evidential transfer 合同：明确已知类 evidence 与 pooled novelty mass、哪些 mixed-pool 样本参与跨视图蒸馏、如何防止 novel rows 被压入 known classes，并与现有 known consistency/ rejection losses 去重；随后才决定是否写独立 runner。官方 PMLR 论文页未提供算法代码入口，GitHub 精确标题仓库搜索为 0；本次未找到可复核作者实现，故不能声称 faithful reproduction。论文训练预算为 DINO ViT-B/16、仅微调末 block、batch 128、200 epochs，不能直接外推到本地 CIFAR ResNet/Auto-K 管线。方法和接口边界见 [`reliable_confidence_alignment_mainline_screen_20261210.md`](docs/team_a_representation/reliable_confidence_alignment_mainline_screen_20261210.md)。本阶段只读论文和本地代码/协议，未访问图像/标签、生成 split、改训练代码或参数、训练、提交或推送。

### 2026-12-10：Auto-K 执行门控与真实新类数解耦

快速复核 `run_discovery` 发现：`cluster_k="auto"` 的候选评分/最终聚类器本身只使用候选特征几何，但两个聚类执行门控都额外要求 `num_novel > 0`。该条件不会改变 Auto-K 选出的 K，却会让真实新类数为 0/未提供时直接跳过 Auto-K，令接口仍对 oracle 元数据存在隐性依赖。已把门控改为候选池样本数大于 1；`num_novel` 在 API 中改为可选，只有显式 `cluster_k="oracle"` 时才要求正值并用于 oracle K；主训练评估路径在 `cluster_k="auto"` 时传 `None`。新增合成回归测试：相同输入在省略真实新类数时仍可完成 Auto-K，且与传入 `num_novel=2` 时 K 和逐样本预测一致。最终聚焦测试合计 `34 passed`，含既有退化分区测试触发的 sklearn `ConvergenceWarning`；编译和 `git diff --check` 通过。这里只改 Auto-K 执行门及回归测试，不启动训练，不触碰图像/真实 split 或未知标签，也未提交/推送。RCA 去重审计细节见对应主线候选文档的后续接口核查节。

### 2026-12-10：Auto-K 聚类特征的预设 K 边界

沿上项继续追查 K-free 特征链：虽然 Auto-K selector 不读 `num_novel`，但 `cluster_feature=novel/novel_pca/unified/unified_pca` 读取 `NovelPrototypeHead` 产生的概率向量，而该头在构造时以预设 novel 类数决定输出宽度。因此这些特征仍可能把预设 K 注入 Auto-K 几何输入，不符合中期“novel K 由 Auto-K 估计”的主协议。已在 `run_discovery` API 与 `discover` CLI 入口拒绝 `cluster_k=auto` 和这四种 head-derived 特征的组合，并给出替代特征提示；显式 oracle-K 诊断组合不受该 guard 影响。添加参数化回归测试覆盖 `novel` 与 `unified_pca` 拒绝；CLI 测试确认在加载数据前报错；上一条 label-isolation 测试继续证明普通投影/特征 Auto-K 可在不提供真实 K 下运行。验证：三个聚焦测试文件 `22 passed`，再加 CLI 入口回归共 `23 passed`，仅有既有退化聚类 warning；DiscoveryReport/AutoClusterSelection 过滤测试另 `11 passed`。编译和 `git diff --check` 通过。本次仅 synthetic/unit tests，无模型训练、无真实图像或标签读取、无提交/推送。

### 2026-12-10：普通聚类表示的训练来源 K-free 审计

> 后续复核更正：本节初次记录的 `1,335 / 30 / 29` 来源计数无法按当前 checkout 的 checkpoint 路径映射规则复现。请以本文件顶部的可复现复核（`1,340 / 28 / 26`）为准；差异来源仍待查明。

追查 `feature/projection/structure` 从构造到训练：UKDNet 的 backbone feature 与 projection 维度由 backbone/`proj_dim` 决定；structure projector 的维度由独立 `structure_feature_dim` 决定，已知分类器及 structure supervised-contrastive 目标使用 known 类标签，没有 novel K 维度。例外是可选 `--joint-discovery`：`NovelPrototypeHead` 用 `joint_num_novel` 建立固定数量原型，联合 discovery 目标回传到共享 student encoder；其影响可能进入 feature/projection/structure，因此不能因换成非 head 特征而称为 K-free。训练 checkpoint 保存 `joint_novel_head`，现已在 discover 加载 checkpoint 后增加来源 guard：Auto-K 遇到非空 joint head 报错；oracle-K 诊断仍可运行。helper 回归测试验证两种路径，完整 label-isolation 文件现 `11 passed`；编译和 diff 检查通过。

来源限制：这只能识别本仓库按当前保存格式写出的 joint-head checkpoint。无该字段的旧/外部 checkpoint 并不能由特征维数本身证明训练时没有 novel-K 监督；应结合其训练配置/实验记录核查。当前改动没有把 `structure` 默认切为主特征，也没有声称任何既有 checkpoint 自动通过来源资格；没有训练、读取真实数据、提交或推送。

继续审计 `runs/` 下 JSON 配置，交叉匹配 Auto-K discovery 的 checkpoint 路径与训练配置（包含 epoch checkpoint）。963 份 student config 中 913 份显式 `joint_discovery=false`、49 份 true、1 份缺 key。1,483 份 discovery config 中 1,394 份 Auto-K；其中 1,365 份可匹配来源：1,335 份 false、30 份 true；29 份 unresolved。30 个 joint Auto-K 均选 `projection_pca`，证明 head-derived feature guard 单独不够；这些结果不属于当前 K-free 主协议。

新 student 最终与 epoch checkpoint 内嵌 `training_provenance`；旧 checkpoint 回退读取同目录 student config。Auto-K 仅在 checkpoint 元数据或训练 config 显式标出 `joint_discovery=false` 时运行，joint 或来源缺失均拒绝；oracle 保留作历史诊断。配置追溯计数、失败关闭规则及限制见 [`auto_k_checkpoint_provenance_audit_20261210.md`](docs/team_a_representation/auto_k_checkpoint_provenance_audit_20261210.md)。

### 2026-12-10：Auto-K 候选池的 novel-head 分数泄漏边界

审计拒识分数到聚类候选池的数据流后发现：仅禁用 `novel/unified` head-derived 聚类特征不够，`novel_msp`、`novel_entropy`、`unified_novel_mass` 等分数会在聚类前改变候选样本；`score_mode=auto` 或自动校准在挂载外部 novel head 时也会把这些 K-shaped 分数纳入比较。新增 K-free 输入校验：Auto-K 拒绝 head-derived 分数，且不允许外部 novel head 参与 Auto-K 自动 score selection/calibration；known-only score 与普通聚类特征路径仍可用。直接 `run_discovery` API 也拒绝 head-derived score，避免 CLI 之外绕过。合成测试覆盖五类 head score，确认 auto-score 与 auto-calibration CLI 组合在数据构造前失败；另验证改变 novel raw-label identity 不会改变 Auto-K 所选 K 和预测。`tests/test_discovery_label_isolation.py` `23 passed`，Auto-K 三文件聚焦 suite `30 passed`（1 条既有 sklearn warning），完整 `tests/test_core_behaviors.py` `338 passed`（1 条既有 tensor-scalar warning），编译和 `git diff --check` 通过。未训练、未读取真实图像/标签、未提交或推送。

### 2026-12-11：Stanford Dogs manifest 路径角色契约

为把外部验证的标签隔离从生成脚本假设收紧为加载入口契约，新增 training manifest 结构校验：hidden pool 必须显式 `paths_only=true`、仅含路径且不含显式标签元数据；final evaluation 若存在也必须 paths-only，且不得与任一训练侧角色重叠。同步更新 manifest 生成器，使未来生成的 final evaluation 写入该声明。协议、runner、recipe、数据审计专项测试共 `36 passed`。只读校验本地 `draft_20261209_manifest.json` 时，因其属于旧格式且 final evaluation 缺少 `paths_only=true` 被预期拒绝；故该 draft 不能直接冻结，须在许可与方案边界确认后用更新生成器重建。未读取 Dogs 图像、未训练/推理、未改写 draft、未推送。详见 [`stanford_dogs_manifest_contract_audit_20261211.md`](docs/team_a_representation/stanford_dogs_manifest_contract_audit_20261211.md)。

### 2026-12-11：Stanford Dogs sealed runner 输出白名单

审计 future dry-run/pre-registration 的输出面，移除预检结果中的绝对 manifest 路径；持久化报告现只接受严格五字段结构和训练侧 readiness 白名单。任何 `novel_classes` 等未声明字段会被拒绝，recipe 也拒绝未声明参数，确保三臂仍是 from-scratch、known-only checkpoint selection、Auto-K、sealed evaluation 的配对设计。专项 suite `37 passed`。未读真实 Dogs 图像、未访问最终评价、未训练/推理或推送。详见 [`stanford_dogs_runner_output_audit_20261211.md`](docs/team_a_representation/stanford_dogs_runner_output_audit_20261211.md)。

### 2026-12-12：Stanford Dogs final evaluation 入口边界

复核训练侧 runner 与最终评价 loader 的调用链，发现 final loader 独立调用时原先未复用 paths-only 与角色互斥校验；已补齐该校验。现在 final evaluation 必须由 frozen manifest、显式 `release=True`、paths-only 元数据和与所有训练角色互斥的路径共同满足。Dogs protocol/recipe/runner 专项测试 `25 passed`；核心行为测试 `339 passed`。本阶段只使用合成 fixture 和静态代码搜索，未读取真实 Dogs 图像、未训练/推理、未推送。详见 [`stanford_dogs_final_evaluation_boundary_audit_20261212.md`](docs/team_a_representation/stanford_dogs_final_evaluation_boundary_audit_20261212.md)。

### 2026-12-12：Stanford Dogs manifest 更新生成器重验

使用更新后的数据审计器在临时目录重生成 draft manifest，并通过新结构契约。真实数据摘要为 120 类、20,580 张图，安全 train/test 为 11,931/8,523，72/48 类划分与旧 draft 的 partition digest 一致；fit/selection/calibration/hidden 行数为 5,732/720/720/7,633。新生成器自动写入 hidden 与 final evaluation 的 `paths_only=true`；旧 draft 仅缺少后者字段，因此不能直接冻结。临时输出已清理，未覆盖 ignored 数据或旧 draft；本阶段未训练、推理或使用最终评价标签。详见 [`stanford_dogs_manifest_regeneration_audit_20261212.md`](docs/team_a_representation/stanford_dogs_manifest_regeneration_audit_20261212.md)。

### 2026-12-12：Stanford Dogs dry-run 成功路径

新增 synthetic frozen-manifest 集成测试，实际调用 sealed runner 的 `dry_run`，验证 recipe digest 绑定的 run identity、训练侧 readiness 和输出白名单。Dogs runner/protocol/recipe/dataset audit 专项测试 `39 passed`。报告不含 novel 类数、final evaluation 内容或绝对 manifest 路径；未训练、推理或访问真实 Dogs 图像。详见 [`stanford_dogs_dry_run_integration_audit_20261212.md`](docs/team_a_representation/stanford_dogs_dry_run_integration_audit_20261212.md)。

### 2026-12-12：CIFAR-100 主线与 Dogs 外部验证选择理由

澄清数据方向：CIFAR-100 仍是开题/中期的主实验平台，适合方法开发和内部对照；其限制在于本项目历史实验反复复用同一图像来源，跨 seed 类别划分的 known 类重叠约 53%–70%，测试语料也被用于方法筛选/评价，故不能把这些结果当作图像级独立确认性重复。Dogs 是 CUB 官方包难以获取后的细粒度外部验证候选，非主线替换，也不意味着使用 ImageNet 预训练权重。Stanford 页面确认 Dogs 来自 ImageNet 且官方基线采用 bbox；Stanford 官方页面/README 未查到明确图片使用许可，ImageNet 条款端点仍因 TLS EOF/502 无法核验。维持候选状态，待授权、整图协议确认和 manifest 冻结后才考虑训练。详见 [`external_validation_rationale_cifar_dogs_20261212.md`](docs/team_a_representation/external_validation_rationale_cifar_dogs_20261212.md)。

### 2026-12-12：Oxford-IIIT Pet 外部候选快速复核

为比较是否有比 Stanford Dogs 条款更清楚的细粒度替代源，核对 Oxford-IIIT Pet 官方页及归档端点。官方页列出 37 类、约 200 张/类、品种/头部 ROI/trimap 标注，并声明数据集按 CC BY-SA 4.0 提供研究/商业下载，同时说明原始图像版权归图片所有者；images/annotations 官方端点 HEAD 返回 `791,918,971` 与 `19,173,078` bytes。它未被官方页描述为 ImageNet 子集，但不能据此证明无 ImageNet 重复。与 Dogs 相比，Oxford 类别更少且混合猫/狗，需 species-stratified 类划分以避免聚类只按物种分开；Dogs 则类别更多、全是犬种，但官方图片许可仍不清楚。暂不替换 Dogs 或下载；记录为条件性备选。只做网页/HEAD 核验，没有下载、建 split、训练或推理。详见 [`stanford_dogs_vs_oxford_pets_candidate_review_20261212.md`](docs/team_a_representation/stanford_dogs_vs_oxford_pets_candidate_review_20261212.md)。

### 2026-12-12：Stanford Dogs draft manifest 本地刷新

用户表示 Dogs“应该可以使用”，据此继续非破坏性准备本地候选协议；官方许可来源仍未闭合，故状态保留 draft。用更新后的审计器生成新 manifest/audit，未覆盖旧版、未加入 Git。新清单通过 `validate_training_manifest`；partition digest 与旧 draft 相同，safe train/test 为 `11,931/8,523`，known/novel 为 `72/48`，teacher fit/selection/calibration/student labeled/hidden 行数为 `5,732/720/720/2,858/7,633`；hidden 和 final roles 均为 paths-only，终测路径与训练角色互斥。未训练、推理或用终测标签选择协议。详见 [`stanford_dogs_manifest_draft_refresh_20261212.md`](docs/team_a_representation/stanford_dogs_manifest_draft_refresh_20261212.md)。

### 2026-12-12：Stanford Dogs 整图协议与 uncertainty source 决策门

按开题/中期图像级流程选择整图输入，不使用 Stanford 官方 baseline 的 bbox 标注，以免对 hidden/novel 样本引入额外定位信息；外部结果将与官方 bbox 基线分开解释。实现保持纵横比缩放并填充到 224×224、训练随机水平翻转、评估确定性、ImageNet normalization，配方 digest 绑定具体输入规范；合成图像测试通过。Dogs protocol/image-view/recipe/runner/dataset-audit 专项测试 `45 passed`，编译与 diff 检查通过。审计显示 draft roles 完整互斥；但 uncertainty-KD 的 source 尚未冻结：现有默认 learned head 历史上低于 max-softmax teacher-error 基线，而 MC source 缺少独立资格证据且既有下游结果 no-go。完整 recipe 不能留 source 隐式默认，需用户判断此次 Dogs 外部验证是忠实检验现有 head 方法，还是改用 MC uncertainty 方法；在该选择之前不冻结 manifest、不训练。详见 [`stanford_dogs_full_frame_protocol_review_20261212.md`](docs/team_a_representation/stanford_dogs_full_frame_protocol_review_20261212.md)。

### 2026-12-12：Dogs 配方相似风险复审与数据绑定加固

按“20% teacher gate 是否有依据”的问题继续审计 Dogs 四臂方案。除移除该绝对线外，识别并写清三项类似风险：当前 draft 每个 known 类仅 10 张 selection，teacher/student 跨 epoch 在同一集合选最大 accuracy 会有重复试选偏差，故 best selection 只作 pilot checkpoint 选择而非独立泛化证据；95% known coverage 目标尚未规定有限样本 quantile/order-statistic、插值及 ties 规则，sealed evaluator 未实现前不可称评价合同完整；silhouette `K=2..50` 虽继承现有 pipeline 且不读真实 novel K，但命中边界须标记为搜索窗受限。训练超参、增强与双视图 flip-only 也明确为未经 Dogs 验证的 pilot 候选；任务单要求负责人接受前不得开跑。

实现层补强：数据审计新增全图像内容 inventory digest，跨机 fingerprint 绑定相对路径与图像字节并排除机器绝对根目录；训练入口要求执行人本机 audit 与 frozen manifest fingerprint 相符。训练端校验 num_workers 与 recipe 一致，提前校验 teacher recipe，并对非有限训练/selection 标量和 logits fail-closed；teacher/student 运行记录新增 Git revision/dirty 状态、Python/PyTorch/CUDA/device 元数据。更新任务单与合同，清除旧合同中“trainer 尚未实现”、旧测试数字和“evaluation 已冻结”的过时表述。

验证：Python compile 通过；Dogs 专项测试 `68 passed`；`tests/test_uncertainty_kd.py` 与 `tests/test_teacher_uncertainty_alignment.py` 定向回归 `46 passed`；`git diff --check` 通过。首次测试命令误用了仓库不存在的旧测试文件名，未运行测试，随后按实际文件列表重跑并得到以上结果。未读取 Dogs 图像/标签，未做真实 GPU/data-loader smoke，未训练或解封 final evaluation。代码与记录本轮尚待提交推送。
### 2026-12-12：负责人批准 Dogs pilot 候选协议

负责人确认接受当前 Stanford Dogs 四臂设置作为 pilot，不视为 Dogs 最优或确认性配方；接受保留 full-frame + flip-only 增强。每类 10 张 selection 继续用于 known-accuracy checkpoint selection，best 指标只作 pilot 选择，不作独立泛化证明；全类预测覆盖改为记录性诊断，不作为 teacher hard gate。teacher sanity gate 仅检查高于均匀基线 accuracy、优于均匀 NLL 与数值/配置完整性。

负责人同时批准 pooled split-conformal 95% known-coverage 规则：非一致性 `1-max_softmax`，取 calibration 非一致性升序第 `ceil((n+1)*0.95)` 项为阈值；边界 ties 纳入并报告经验覆盖率。该规则是 exchangeability 假设下的 pooled marginal coverage，不保证逐类别覆盖。已把规则字段写入共享 discovery recipe；sealed evaluator 仍须由 Team C 实现并以合成数据测试后方可解封 final。正式 manifest 审批模板保持未填写，数据使用依据确认、manifest 冻结和真实数据 view/data-loader smoke 仍待完成；本次批准不启动训练。

验证：Dogs 专项测试 `68 passed`，Python compile 通过。未读取真实 Dogs 图像/标签，未训练/解封 final。详见设置依据审计与下一阶段执行任务单。

### 2026-12-12：负责人数据使用确认、manifest 冻结与图像 view smoke

负责人确认 Stanford Dogs 用于本项目 pilot 符合学校/项目要求，并确认已批准的 pilot protocol。按更新版 draft/audit 与负责人审批记录冻结新 manifest（未改写 draft）；冻结 manifest SHA-256 `AED0C44FEE00543CBBDECF70D65E247999BFFF2141C62E5E67D96AC6E61EA00A`，绑定 draft `83BF490991B8500E3163B358F57D4FA1F0D0ABDAC8EABE2AD645938AC6DA3AC0`、audit `7D20A1A86D1120DEBBCDEA51B719F3DEDA2DD6229008ADDCF7AE62DDB932B2E7`、dataset fingerprint `E0703082805AE88F8064F013832BB41B058B1E724B3A4BAD8DCA78FDBE1DB4C1`。freeze 脚本逐项核对审批字段、digest、源数据指纹、角色记录并通过 manifest schema 校验。

在本机以 frozen manifest 运行 read-only training protocol preflight：成功，known=72，teacher-fit=5,732、selection=720、calibration=720、student labeled=2,858、hidden=7,633；hidden view 不返回 labels/targets。再从 hidden train role 固定随机抽 100 张图像，仅读图像像素做双视图 smoke：输入 shape 全为 `3×224×224`，49 对完全相同（0.49），符合 flip-only 两次独立翻转约一半方向相同的预期。视图较弱但符合负责人批准的 pilot recipe；未改增强。

数据审计发现 raw official split 的 37 组完全相同图像内容（其中 8 组穿过候选 known/novel 边界）已由安全子集规则隔开；对当前训练角色与 safe final paths 重新逐图 SHA-256 比较，交集为 0。该项仅排除精确字节重复，未排除视觉近重复。专项 freeze/protocol/runner/recipe suite `48 passed`。没有训练、模型推理、selection/calibration/final 标签读取或 final 解封。审批 JSON、audit、draft/frozen manifest 均保留本机 gitignored 目录；代码/文档不包含逐图路径。
### 2026-12-12：Dogs 官方条款复核与负责人本机 preflight

复核可访问的 [Stanford Dogs 官方页](https://vision.stanford.edu/aditya86/ImageNetDogs/main.html) 与 [README](https://vision.stanford.edu/aditya86/ImageNetDogs/README.txt)：官方页明确 120 类、20,580 张图片，说明数据由 ImageNet 图像/标注构建，提供图片/annotation/lists 下载并要求论文引用；README 列出文件与 split 并重复引用要求。两者未发现图片再使用许可或再分发授权条款。ImageNet [官方条款页](https://image-net.org/download.php) 本次 HTTPS 握手仍失败，故不能据当前公开材料确认项目训练使用已获准。已在设置审计补充来源和未决事项，审批模板保持未填写。

重跑更新版 `audit_stanford_dogs_dataset.py`，新生成且不覆盖旧文件：`splits/stanford_dogs/draft_20261212_owner_refresh_manifest.json`、`splits/stanford_dogs/audit_20261212_owner_refresh.json`。新 draft SHA-256 `83bf490991b8500e3163b358f57d4fa1f0d0abdac8eabe2ad645938ac6da3ac0`；audit SHA-256 `7d20a1a86d1120debbcdea51b719f3deda2dd6229008addcf7ae62ddb932b2e7`；content inventory SHA-256 `6ED4880A5C3FAC1CA1C9280E08587B4D0439F7181A185BA21D4DE8BF090493B2`。class split 仍为 72/48 且与旧 draft partition digest 相同；safe train/test 11,931/8,523；所有角色隔离检查通过。

补查 raw official train/test 有 37 组完全相同文件内容，其中 8 组穿过候选 known/novel 边界。当前安全生成器已对训练侧跨类内容冲突整体剔除，并将所有与官方 train 内容重合的 test 文件排除。再直接 hash 当前所有 manifest training role 与 safe final paths：训练角色 11,931 条都属于 safe train，二者精确内容哈希交集为 0。该证据只排除 byte-identical 泄漏，不覆盖视觉近重复。

验证了本机报告的 draft 状态、角色与计数；未生成 frozen manifest、未填许可批准、未训练/推理/解封 final。负责人 pilot 接受决定及 conformal 阈值规则已在上一条日志登记。下一步仍需导师/学校确认数据使用条件，并由 Team C 完成 sealed evaluator 实现与合成测试。

### 2026-12-12：Dogs pilot-B 新 teacher-budget 配置

执行同学报告原 `dogs-four-arm-v1-pilot` 的 teacher 12 epoch 最佳 accuracy checkpoint 为 0.1250，但 selection NLL 4.3206 高于 `log(72)=4.2767`，按预注册 gate 停止；未运行 student/final。为检验“teacher 预算不足”这一独立解释，新增候选协议 `dogs-four-arm-v1-pilot-b`，配置文件为仓库根目录 `STANFORD_DOGS_PILOT_B_CONFIG.json`。

pilot-B 只将 teacher 预算改为 30 epochs；数据 manifest、72/48 split、teacher/student 架构、优化器、损失、student 20 epochs、四个 arms、确定性 teacher logits、MC 4 passes、Auto-K/KMeans 和 sealed 规则保持不变。四个 student arms 全部保留，head uncertainty 的高 ESS 作为诊断，不能看结果后删除对照。代码 recipe/runner 新增显式 `--teacher-epochs` 参数，默认仍为 12；pilot-B 的 teacher 与 student 命令必须统一传 `--teacher-epochs 30`，避免协议漂移。

验证：Dogs recipe/runner 定向测试 `30 passed`，相关脚本 py_compile 通过，JSON 配置可解析。pilot-B 仍是新的探索性 pilot，需负责人批准后再运行；不使用失败 teacher 直接启动 student，不把 pilot-B 与原 12 epoch 结果合并为同一实验。
### 2026-12-12：复核 LKY 分支并提取可复用拒识诊断

只读检查 `origin/lky`（`fb6775f`）后，没有把其整体合并到当前 `codex/wxy-3407-audit`：该分支包含大量旧协议文件重排，`discovery_selection.py` 是未接入当前 `train.py discover` 合同的独立实验 API，正式 runner 还依赖旧的 CIFAR ImageFolder、训练预算和产物布局。直接复制会形成两套候选选择语义，并不能解决 Stanford Dogs Pilot-B 的 teacher gate 问题。

保留的有效结论来自其 CIFAR-100 Team-B formal report：三 seed 下 `scratch_cnn` 与 `shared_backbone` 拒识器没有稳定优势（AUROC `0.5370 ± 0.0061` vs `0.5324 ± 0.0144`，候选池未知召回 `0.0467 ± 0.0008` vs `0.0439 ± 0.0015`）；主要瓶颈是已知/未知风险分数重叠和未知漏检，而不是候选池内聚类器。报告还区分了“阈值数值稳定”和“阈值附近样本成员稳定”，后者跨 seed 约 13% 翻转。未知标签只用于事后报告，未用于训练、阈值校准、候选选择或 Auto-K。

新建 [`docs/team_bc_branch_review/lky_formal_rejection_extract_20261212.md`](docs/team_bc_branch_review/lky_formal_rejection_extract_20261212.md) 记录来源、可复用原则、当前分支对应工具和明确不移植的文件。当前分支已有阈值 bootstrap、候选池污染审计、label-free frozen-pool schema 和 Auto-K 稳定性诊断，因此本轮不重复移植代码、不改变 Dogs Pilot-A/B 协议、不启动 student 训练。
### 2026-12-13：确定 Pilot-B 后续只读审计阶段

Pilot-B teacher gate 失败后，下一步不启动 student，也不回改 12/30 epoch 协议。根据其逐 epoch 记录，先审计 accuracy 选点与概率质量的关系：重算 known-only accuracy/NLL/ECE，比较 accuracy 最优、NLL 最优及预先冻结 accuracy 约束下的候选 epoch；若存在独立 calibration role，再做 known-only temperature scaling 诊断，否则只做描述性固定温度分析。审计禁止访问 novel/final 标签，不使用候选池、Auto-K 或聚类结果选点。

任务单见 [`docs/team_a_representation/stanford_dogs_teacher_selection_calibration_audit_20261213.md`](docs/team_a_representation/stanford_dogs_teacher_selection_calibration_audit_20261213.md)。该审计只用于决定是否值得注册新的 teacher 选模/校准 protocol，不改变 Pilot-A/B gate，也不授权 student 或 sealed evaluation。
### 2026-12-13：完成 Dogs teacher epoch 只读审计工具

当前环境尚未收到组员的 Pilot-B `runs`/checkpoint 产物，不能虚构数值或补训。因此先新增 `scripts/audit_teacher_epoch_history.py`，支持 JSON、JSONL 及常见 `validation`/`selection` 嵌套记录；只整理 known-only 每 epoch 的 accuracy、NLL、ECE、Brier、类别覆盖，标出均匀基线、各指标最优 epoch，并允许在审计前显式传入 accuracy 容差来报告约束下的 NLL 最优 epoch。工具不会读取或接受 novel/final 标签，不会拟合温度、改 checkpoint、选择阈值或启动 student。

定向测试 `tests/test_teacher_epoch_audit.py`：**3 passed**；脚本编译和 `git diff --check` 通过。拿到组员完整 `epoch_history` 后，可直接运行该工具生成审计报告；若只有汇总表，则只做可得字段审计，不补训。

### 2026-12-13：吸收 lky 的 Stanford Dogs Pilot-B 结果与评估工具

负责人澄清 `lky` 是本次组员提交分支。刷新后确认远端最新提交 `25b6146056a9d14cd3fbf2794f3dd95a6b8529dd` 已包含 Pilot-B 的完整逐 epoch history、teacher record、known-only diagnostics、GPU smoke 记录、执行报告及评估代码。注意：teacher record 显示实际运行使用 dirty 工作区 revision `47be84fc7e07a2dff1c0302d4f92aa24989951d9`；checkpoint 未入 Git，因此本地吸收的是代码和记录，不是可复现权重。

用当前审计工具重算：accuracy 最优仍为 epoch 28（0.2778），其 NLL/ECE 为 4.5585/0.3873，未过 `log(72)=4.2767` gate；NLL 最优 epoch 14（NLL 3.2783，accuracy 0.2042）。不得因有中间 epoch 同时低于均匀 NLL 而改选 checkpoint。结果及协议边界见 [`stanford_dogs_pilot_b_lky_absorption_audit_20261213.md`](docs/team_a_representation/stanford_dogs_pilot_b_lky_absorption_audit_20261213.md)。

选择性移植 sealed evaluator、teacher 诊断、GPU smoke、final freeze/release CLI、四臂顺序 runner、合成测试和 Pilot-B 执行/汇报文档。移植时修复空候选池 undefined metrics 检查；修复 final evaluator CLI 引用了未定义 `args.teacher_epochs` 的缺参问题并将默认预算对齐 Pilot-B 30 epoch；移除四臂 runner 中特定机器的数据盘和虚拟环境路径，改为显式传入依赖路径。逐图 data audit 与完整旧分支历史未复制。

Dogs sealed evaluator + runner + epoch audit 定向测试 **40 passed**；三个移植脚本 `--help` 可用；`git diff --check` 通过。没有运行训练、GPU 数据 smoke 或 final evaluation；不推送、不提交。此前日志所称“尚未收到 Pilot-B history”是当时分支缓存状态，本条记录更新为刷新后确认已收到。

### 2026-12-13：Stanford Dogs Pilot-B teacher 本机独立复现

因组员无法提供原始 teacher checkpoint 与 dirty 源码快照，按同一冻结 manifest/seed/30 epoch Pilot-B recipe，在本机做 teacher-only 独立复现。先重新运行全数据 integrity audit（20,580 images）并确认数据指纹与 frozen manifest 完全一致；角色数为 teacher_fit 5,732、selection/calibration 各 720、student_labeled 2,858、hidden 7,633；本机 RTX 4060 Laptop GPU real-data smoke 通过，训练前登记 manifest/audit hash、recipe、Git revision、dirty 状态、源码 hash 和环境。训练完成 30 epoch，按 accuracy 选出的 epoch 27：accuracy 0.2597、NLL 4.6415、ECE 0.4185，未通过 `log(72)=4.2767` NLL gate；NLL 最优 epoch 13 为 3.4393（accuracy 0.1819、ECE 0.1818，仅作描述），不得用其事后替换注册 checkpoint。报告对照显示组员原 Pilot-B 也 gate fail（原结果 accuracy 0.2778、NLL 4.5585、ECE 0.3873），独立复现方向一致，数值因代码快照不可得及硬件/软件环境不同而不完全一致。

保存失败 checkpoint、best_partial、30 epoch history、teacher record、known-only diagnostics、GPU smoke、源码快照 ZIP、pip freeze 和完整哈希；执行交接单已新增必交 checkpoint、源码差异/dirty patch、日志和哈希清单要求。teacher gate 失败，student 与 final evaluation 未运行。复现报告：[`replication_report.md`](runs/dogs_pilot_b_replication_20261213/replication_report.md)；完整 JSON：[`replication_summary.json`](runs/dogs_pilot_b_replication_20261213/replication_summary.json)。

### 2026-12-13：Pilot-B 复现后的独立 calibration 温度诊断

对 accuracy-best teacher checkpoint 固定不变，仅用 frozen manifest 的 720-row calibration known role 拟合单一温度 `T=3.0735`（bounded scalar NLL optimization，范围 0.05–20）。calibration NLL 4.6784→2.9149；在 selection role 应用后 NLL 4.6416→2.8766、ECE-15 0.4182→0.0517，accuracy 保持 0.2597。该脚本不构造 hidden pool、不访问 final、不写 checkpoint；4 个合成单测通过。完整结果见 `runs/dogs_pilot_b_replication_20261213/teacher_b/temperature_scaling_diagnostic.json`。

限制：selection 用于 checkpoint accuracy 选点，所以校准后的 selection 指标不能当作无偏泛化估计；温度拟合本身只使用与 teacher-fit/selection 隔离的 calibration role。原始 accuracy-selected checkpoint 的 Pilot-B gate 仍失败，不得据此追溯改判或启动 student。若要将校准用于后续 teacher/KD 正式对照，须新建 protocol id，并预先冻结 calibration、评估及蒸馏使用规则。

### 2026-12-13：calibration role 内三折温度校准稳定性

为避免只报告同一 calibration 样本上的拟合效果，对 720 条 calibration known logits 做三折分层交叉验证：每折 480 行拟合温度、240 行留出评估，不跨越该折边界；三个 T 均值 3.074、标准差 0.105。held-out fold NLL 均值 4.678→2.918，ECE-15 均值 0.395→0.078；accuracy 不受温度缩放影响。脚本/测试源码快照为 `runs/dogs_pilot_b_replication_20261213/temperature_diagnostic_source.zip`，定向测试 **6 passed**。

这说明 scalar temperature 对本 teacher 的 known calibration 概率改善稳定，值得作为新 protocol 候选；但没有新的独立 checkpoint-selection/校准后 gate role，不能据此重判 Pilot-B，也不能立即把结果当成 uncertainty-KD 增益。正式推进应先设计并预注册新的 known-only 校准规则及四臂对照，所有 arms 固定相同校准 teacher logits，再检验 uncertainty weighting 的边际贡献；teacher gate 失败期间仍不启动原四臂 student。

### 2026-12-13：Pilot-C 校准 teacher / uncertainty-KD 方案草案

根据 Pilot-B 复跑及 calibration 温度诊断，新增根目录 [`STANFORD_DOGS_PILOT_C_CALIBRATED_KD_DRAFT.md`](STANFORD_DOGS_PILOT_C_CALIBRATED_KD_DRAFT.md) 和 [`STANFORD_DOGS_PILOT_C_CONFIG_DRAFT.json`](STANFORD_DOGS_PILOT_C_CONFIG_DRAFT.json)。方案把标量温度校准设为三种 KD arm 的共同 teacher-logit 输入，以 standard-KD 对照分别隔离 head 与 MC uncertainty weighting 的增益；保留 CE arm，head ESS 近均匀时也不删对照。新 gate 草案为 best-accuracy selection checkpoint 的 calibration-role 三折 out-of-fold calibrated NLL `< log(72)`，同时 selection accuracy 高于均匀基线；温度不参与 checkpoint 选点。此为全新 protocol id，不追溯改写 Pilot-A/B。

为降低结果反馈，基于同一 Dogs 数据只读生成 split seed `20261208` 的新候选 draft：类别 partition digest `781E0742…D228D8`，与旧 split known 重叠 41/72、novel 重叠 17/48。复审发现初版方案让 teacher 温度拟合和 student conformal 阈值复用同一个 calibration role，已作废初版 manifest `7b220fb5…6ceccc75`。修订版从 teacher-fit 每类固定留出 10 张（720）作为 `teacher_temperature_fit`，原 720-row calibration 专供 student 最终 conformal 阈值；teacher-fit 剩 4,985、selection 720、温度拟合 720、student calibration 720、student-labeled 2,483、hidden 7,288、final 8,523。角色扩展审计全通过，read-only preflight 确认 hidden view 无 labels/targets、training 未开始。修订 draft SHA-256 `6f55910a5ffe97dec3aa8f567132f5ece9e3f90866adccc4fa212da35e23ce18`，仅在 `runs/dogs_pilot_c_design_v2_20261214/`，仍未冻结。

进一步明确温度只作用于 teacher KD soft targets，不缩放 student 推理分数；student checkpoint 仍按 selection accuracy 选取。Pilot-C 方案设计审查通过，但角色生成器、fail-closed manifest schema、OOF gate/recipe 接口与 tests 尚待实现，因此还不能冻结或训练。此轮未训练 teacher/student、未访问 final。

2026-12-14 再审查补充：四臂中没有未校准 teacher KD 对照，所以 Pilot-C 只能估计共享 calibrated-teacher 条件下 uncertainty weighting 的臂间差异，不能估计温度校准本身的因果收益，也不能与 Pilot-B 直接作性能差值比较。该解释限制已加入方案与 JSON purpose。再次检查 temp-fit、student calibration、teacher-fit、selection、student labeled/hidden 与 final 的集合交集/覆盖，candidate digest、fingerprint 和只读 preflight 一致；相关四组测试 **46 passed**。设计通过仍不等于实现完成或训练开始。

### 2026-12-14：Pilot-C 温度拟合角色合同与 OOF teacher gate 实现

将 `teacher_temperature_fit` 做成显式 known-label role：要求 label 与 frozen known-class map 一致、每个 known 类均衡覆盖、路径唯一，并与 teacher-fit、selection、student conformal calibration、student labeled/hidden、final roles 隔离；Pilot-C preflight 可用 `--require-teacher-temperature-fit` fail closed。为该角色补充可选训练 view 和协议测试。

新增 `novel_discovery.teacher_temperature` 纯函数模块，按预注册的分层三折 CV 拟合折内温度并汇总 pooled OOF NLL，另在完整温度拟合 role 上拟合最终固定 T；gate 同时检查 known selection accuracy 高于均匀基线、pooled OOF calibrated NLL 严格低于 `log(K)`、有限值和温度搜索未触边。精确均匀 logits 的数值误差曾使 `log(K)` 被误判为严格改善，现加入 `1e-12` 比较容差并有回归测试。

本地真实 Dogs draft 的只读 preflight 确认 manifest SHA-256 仍为 `6f55910a…e23ce18`，known 72 类、teacher-fit 4,985、temperature-fit 720、selection/student calibration 各 720、student-labeled 2,483、hidden 7,288；hidden view 无 targets/labels，training 未开始。Pilot-C 定向测试 **62 passed**；全量测试 **722 passed**（2 个既有 warning），全量执行中暴露的 runner readiness schema 断言已随新增字段更新。当前仍未冻结 manifest、未启动训练、未推送；temperature gate 尚未接入 Dogs teacher/student runner，KD target temperature 接口与可复现 manifest augmentation 仍待完成。

### 2026-12-14：Pilot-C 可复现角色生成与 teacher/student 温度接口

从原始 `dogs_pilot_c_design_20261213/draft_manifest.json` 新增确定性 Pilot-C role augmentation：每类固定 seed-offset 随机预留 10 张 known 训练图作 `teacher_temperature_fit`；余下 fit rows 再以另一固定 offset 派生 student labeled 与 known-hidden；novel hidden、selection、student calibration、class split 和 final safe-test 沿用源审计结果。freeze 工具现从 source audit 重新推导这些角色并核对生成器脚本 SHA、source digest、类别 partition、teacher-fit、temperature-fit、student labeled/hidden、selection/calibration/final 内容，避免把“role counts 正确”误当作逐图内容正确。

候选历经实现验证迭代至 `runs/dogs_pilot_c_design_v5_20261214/draft_manifest.json`，当前 manifest SHA-256 `3671bff32bdd2dcf3440527619f00eed37ac13ecc6366e68d906078d81d62cdf`；role 计数为 teacher-fit 4,985、temperature-fit 720、selection/calibration 各 720、student-labeled 2,483、hidden 7,288（novel hidden 4,786）。只读 preflight 逐项核对成功，hidden view 无 labels/targets，training_started=false。此 draft 仍未冻结。

teacher runner 已按 accuracy-best checkpoint 恢复权重后执行三折 pooled OOF temperature gate；仅 gate 通过后才拟合最终全 role 温度；student recipe 和训练调用已有 `teacher_target_temperature` 字段。Pipeline 在 KD teacher logits 上应用校准温度，再由原 KD temperature=2 进入 loss；uncertainty 值、student 推理 logits 与 conformal student calibration 未缩放。Pilot-B 等非 Pilot-C 协议保持默认 target temperature=1。temperature optimizer/gate 异常会写入失败记录，未通过 gate 的 teacher 无法进入 student。

审查发现旧 sealed-evaluation freeze record 会用 `T=1` 重建 recipe，已修复为读取 Pilot-C gate-passed teacher checkpoint 的固定温度并把 teacher checkpoint SHA、protocol id 与 temperature 纳入 freeze/release 验证；旧 Pilot-B version-2 freeze record 仍兼容。GPU smoke 增加 `--teacher-target-temperature`，未来可覆盖温度路径。真实 source audit 对 v5 draft 的逐图重建绑定通过，preflight 计数相符且 hidden view 无 labels/targets。全量测试 **730 passed**（2 个既有 warning）；后续小改动定向回归 **49 passed**，脚本编译、相关 CLI `--help`、JSON 检查通过。训练、冻结和 final evaluation 未开始，也未推送。

当前剩余执行前置是负责人批准精确 manifest SHA `3671bff32bdd2dcf3440527619f00eed37ac13ecc6366e68d906078d81d62cdf` 与 OOF gate 规则，完成冻结审批；随后代码进入双方约定的干净 release SHA，再执行真实数据 GPU smoke。此前 Pilot-C 已核对通过是方案/实现准备结论，不等于训练授权。

### 2026-12-14：批准冻结后的本地真实数据 GPU smoke

使用已冻结 manifest、本机数据和 source audit，在 RTX 4060 Laptop GPU 执行 `smoke_stanford_dogs_gpu.py` 的两批真实数据 teacher/student plumbing smoke。检查到官方数据 fingerprint 匹配、输入 `[32,3,224,224]`、teacher/student loss 全 finite、hidden view 无 labels/targets、无 checkpoint 保存且 `training_started=false`。第二次 smoke 设置 dummy `teacher_target_temperature=3.0`，确保 KD teacher-logit scaling 分支确实被触发；该温度只用于 smoke，不是训练得到的 `T_cal`。完整报告位于本地受限 runs 路径 `runs/dogs_pilot_c_design_v5_20261214/gpu_smoke_temperature_interface.json`，不放入 Git。工作区版本 smoke 通过；待干净 release SHA 出炉后执行人仍须在 release checkout 复跑，并记录源码 commit/环境。

另新增根目录 Pilot-C 执行交接单 [`STANFORD_DOGS_PILOT_C_HANDOFF.md`](STANFORD_DOGS_PILOT_C_HANDOFF.md)，按跨机器执行写明负责人冻结前准备、代码与数据获取、加密 manifest 交付、audit/preflight/GPU smoke 命令、teacher gate 停止条件、四臂命令、一次性 final freeze/release 边界及必须回收的 checkpoint/history/hash。交接单明确当前 manifest 为 draft、当前工作区无可发布 SHA，不能据此开跑。

负责人要求再次审查，无误后批准。对 v5 的逐图 role 重建、原始 audit source hashes/class partition、数据 fingerprint `E070…DBE1DB4C1`、训练角色不交叠/覆盖、known 标签映射、hidden label isolation、final safe-test 角色、温度 gate 阈值、accuracy-only checkpoint 选择、teacher target temperature 作用域、四臂配方和 sealed freeze/release 绑定重新核查。freeze/release 复核中发现并修复 Pilot-C 每个 student checkpoint 需额外绑定同一 teacher SHA、manifest SHA、T_cal、protocol 与 arm identity；并补回 Pilot-B version-2 recipe digest 兼容测试。全量测试 **731 passed**（2 个既有 warning），专项 freeze/role/gate 回归 **58 passed**；真实源 audit 逐图重建与只读 preflight 均通过。

按负责人“无误就批准”的明确指示，依据 2026-12-12 已记录的数据使用确认，生成绑定确切 draft SHA 和 source audit/data fingerprint 的 Pilot-C approval record：[`approval_record.json`](runs/dogs_pilot_c_design_v5_20261214/approval_record.json)，并通过正式 freeze 工具生成 [`frozen_manifest.json`](runs/dogs_pilot_c_design_v5_20261214/frozen_manifest.json)。Draft SHA `3671BFF3…D62CDF`；Frozen manifest SHA `233B97A9…00D809`。冻结后只读 preflight 再次通过：72 known classes、teacher-fit 4,985、temperature-fit 720、selection/calibration 各 720、student-labeled 2,483、hidden 7,288，hidden 无 labels/targets，未训练、未访问 final。审批和逐图 manifest 留在本地受限 runs 目录，未提交或上传。正式训练仍待干净 release commit SHA 及负责人开始通知；批准冻结不等于授权启动 teacher/GPU smoke/student。
### 2026-12-14：Pilot-C release commit 与干净版本 GPU smoke

将经全量测试通过的 Pilot-C 代码、handoff、协议/配置与 Dogs Pilot-B 可复用诊断/evaluator 文件提交至 `codex/wxy-3407-audit`。release commit：`a808249e3ed4125ed763f7a3fea06dcc13dba4bc`，已推送至远端；GitHub 分支 head 与本地一致，提交后工作区干净。`runs/` 已由 gitignore 排除，frozen manifest、审批记录、audit 和 GPU smoke 报告没有推送。

在该精确 commit 上，以 RTX 4060 Laptop GPU 对 frozen manifest 和匹配数据执行真实数据 teacher/student 两批 smoke，另用 dummy `teacher_target_temperature=3.0` 检验温度分支。结果：fingerprint 匹配；72 类；teacher-fit 4,985、temperature-fit 720、selection/calibration 各 720、student-labeled 2,483、hidden 7,288；hidden 无 labels/targets；teacher/student stats finite；双视图 64 对中 31 对相同、平均绝对差 0.3071；峰值显存约 teacher 2,334 MB、student 3,283 MB；无 checkpoint 保存、未训练。报告留在本地受限文件 `runs/dogs_pilot_c_design_v5_20261214/gpu_smoke_release_a808249.json`。这只是 plumbing smoke，不是 Pilot-C 实验结果，也没有得到正式 `T_cal`。

执行人现在可从 GitHub checkout 此 release SHA，按负责人私下发送的 encrypted manifest 包做独立数据 fingerprint/preflight；负责人另行通知后才运行正式 teacher。Teacher gate 未通过就停止，只有通过后才能跑四个 student arms。Final labels 仍保持 sealed。

已另外生成 manifest-only WinZip AES-256 加密包，受限本地文件 `runs/dogs_pilot_c_design_v5_20261214/frozen_manifest_aes256.zip`，archive SHA-256 `3193876fd8dc2cdaa42211a9c6f8f6b0e3c8cb63314cd9e66778c2609e383fce`；解密后唯一成员 `frozen_manifest.json` 的 SHA 与 frozen manifest 一致，AES-256 加密往返验证通过。密码未放入文档或 Git，负责人需私下把压缩包和另一路口令交执行人。写这条打包记录时尚未开始训练；后续训练状态见下文。

### 2026-12-15：Pilot-C student 训练中途暂停

负责人要求暂停至次日。停止前，CE 与 standard-KD 已各完成 20 epoch，checkpoint/record 已写入；standard-KD checkpoint 的 manifest SHA、teacher SHA、protocol、arm 与 `T_cal=3.185532294547345` 绑定核对一致。head uncertainty-KD 正在训练时被中断，完成 3/20 epoch：最新 selection accuracy 0.1361、NLL 3.5279，当前 best 为 epoch 3。`best_partial.pt` 与三轮 `epoch_history.jsonl` 保留；因未完成 20 epoch，没有 `student.pt` / `student_record.json`，该 arm 不是完整实验结果，不得纳入比较或 sealed final。进程已停止。明日需为 head uncertainty-KD 使用新的未占用输出目录，从头按相同 seed/recipe 重跑完整 20 epoch（不得将中断 partial 当作续训）；完成后再运行 MC epistemic-KD，最终四臂齐全并冻结前保持 final labels sealed。此次停止事实待补入提交。

### 2026-12-16：AutoDL CIFAR-100 dropout teacher 配对 pilot 完成

在负责人租用的 AutoDL RTX 2080 Ti（PyTorch 2.5.1+cu124、torchvision 0.20.1+cu124）按已通过 preflight 的提交 `d867022` 完成 T0/T1 各 15 epoch。T0 训练期 feature dropout 关闭，best epoch 15，known-selection accuracy 59.13%；T1 开启，best epoch 9，known-selection accuracy 61.17%。同一 3,000-row known-selection 上的开发性诊断：T0→T1 NLL 1.9741→1.4862、Brier 0.5998→0.5296；MI error AUROC 均值 0.7786→0.7951，但仍低于 max-softmax 基线 0.8277→0.8240。`exp(-MI)` 权重 ESS fraction 为 0.99925/0.99996，显示 MC 重加权近乎均匀。三个 MC seed 是同一 checkpoint 的重复推理，不是独立训练 seed；selection 参与 checkpoint 选择，所有指标仅作开发诊断。

结论：训练期 dropout 对这次 teacher 的已知分类/概率指标有描述性改善，但没有证明 uncertainty-KD 或新类发现收益；MC MI 尚未胜过简单 max-softmax，且权重区分度很弱，暂不启动 MC-weighted student KD。若继续，应以新训练 seed/独立 known 诊断角色复核 teacher 与 MI 排序。T0 曾残留一个暂停进程，checkpoint/history 已完整保存后清理；T1 主进程与四个 DataLoader worker 正常完成。服务器终端的 tqdm 回车刷新造成显示混乱，不影响落盘产物。完整结果、边界及 AutoDL 产物清单见 [`CIFAR100_MC_DROPOUT_SERVER_PILOT_20261216.md`](CIFAR100_MC_DROPOUT_SERVER_PILOT_20261216.md)。

### 2026-12-17：下一轮所谓“独立复核”的数据可行性审计

检查 `build_known_only_teacher_bundle` 和上一轮 preflight/source identities 后确认，旧轮已使用 CIFAR-100 官方训练源中全部 60 个 known classes 的 30,000 张图（27,000 train + 3,000 selection）。只换 seed 或重切同一批图像无法产生 project-wide fresh-image role；CIFAR 官方 test 也已有大量历史发现/评估用途，不能直接称新的独立确认集。因此没有生成新 split/config 或启动训练。

新增 [`CIFAR100_MC_DROPOUT_NEXT_REPLICATION_DESIGN_20261217.md`](CIFAR100_MC_DROPOUT_NEXT_REPLICATION_DESIGN_20261217.md)，把可做的两种问题分开：其一是在新训练 seed 下按每类 450/25/25 预留 fit/selection/diagnostic，诊断集不参与该轮选点，但只能称配方重复及 run-held-out 诊断，因图片旧轮已暴露而非独立图像确认；其二若需 fresh-image 确认，先取得覆盖 known classes、来源/标签可核验且未进入历史实验的外部图像，并声明其分布边界。当前建议先不启动 student KD；明天若负责人接受降级表述，可开服务器做 seed replication，否则先解决 fresh data 来源。此阶段只做源码/历史记录审计和设计记录，无训练、数据下载、代码改动或模型推理。

### 2026-12-17：seed2197 dropout replication 本地准备完成

按上述边界，扩展 dropout pair runner 支持 `--replication-seed 2197`：导出独立 run root、
seed2197 semantic-hard split，并启用 known train/selection/monitor 三角色；T0/T1 只在
训练期 feature dropout 开关上不同。diagnostic 脚本改为在 monitor role 上评估，并校验
其不参与 checkpoint 选点，同时记录 seed2197 known 类相对旧 pilot 的类别暴露关系。

本地真实 CIFAR/GPU preflight 通过：train 27,000、selection 1,500、diagnostic 1,500，
三角色两两不交，初始化和增强 batch 配对一致，`training_started=false`。seed2197 与旧
known 类重叠 34/60，26 类在旧 pilot 中为 novel；尚未审计项目全部历史 runs，不能声称
项目级 fresh data。专项测试 35 passed，代码、配置和交接文档已推送至
`codex/wxy-3407-audit`，提交 `6802f32`。训练尚未开始；需要运行时先提醒负责人开
AutoDL 服务器。

负责人说明 AutoDL 被他人租用后，明确要求本机先开始。复核输出目录为空、代码 head 为
`23f3596`、权重缓存可用后，在本机 RTX 4060 Laptop 顺序运行 T0→T1，关闭 tqdm 输出、
分别保存日志。两臂各完成 15 epoch，history 连续完整；T0 best epoch 9、selection acc
60.07%，T1 best epoch 14、selection acc 61.60%。随后只读运行 known monitor MC 诊断。
Monitor 三个 MC seed 的均值：T0/T1 accuracy 57.80%/60.80%，NLL 2.4780/1.7212，
Brier 0.5913/0.5549；MI 错误排序 AUROC 0.7979/0.8146，仍低于 max-softmax
0.8049/0.8413；`exp(-MI)` ESS 0.99914/0.99991，权重依旧近乎均匀。

按预登记暴露边界另报 seed2197 known split 中相对 seed2196 旧 pilot novel 的 26 类、
650 monitor rows：T0 MI-baseline AUROC 差值 +0.0297，T1 −0.0326，排序优势不稳定，
不据此挑模型。该类别子集不是项目级 fresh 数据；本轮仍只有一个新训练 seed。
结论仍是不启动 MC-weighted student KD；需要再加独立训练 seed或取得真正未进入历史
实验的外部 known 图像。完整结果见
[`CIFAR100_MC_DROPOUT_REPLICATION_RESULT_20261217.md`](CIFAR100_MC_DROPOUT_REPLICATION_RESULT_20261217.md)。

另完成最近工作审计，复核提交链、两轮配置/训练 history/checkpoint metadata/preflight hash/
诊断均值。发现 seed2197 结果清单把“服务器/本地 preflight”误写成两种都执行；实际 AutoDL
不可用，本轮只有本地 preflight 和本机训练，已修正文档并记录早期 preflight 文件为过程性
记录。审计还明确两 seed 跨不同硬件/软件、当前不确定性不应晋级学生 KD、diagnostic ESS
不是训练 batch 实际权重统计。详见
[`CIFAR100_RECENT_WORK_AUDIT_20261217.md`](CIFAR100_RECENT_WORK_AUDIT_20261217.md)。

### 2026-12-17：CIFAR-100 主结果可引用性筛选

只读复算历史 Auto-K 配置与报告：1,394 个 Auto-K 配置中 480 个写出整数 K；其中 444 个满足显式 `joint_discovery=false`、固定 score、非 open-label 自动选分并具备完整检测/聚类字段。严格按 split、seed、score、selector、聚类方法、teacher 和非 KD 配置签名匹配 standard/uncertainty-KD，得到 53 个配对单元、41 对 checkpoint、32 个 split-seed 块。宏平均差值为：Auto-K 绝对误差 -0.078 类、ACC +0.23 pp、NMI -0.06 pp、ARI +0.35 pp、AUROC +0.04 pp、AUPR -0.01 pp、FPR95 -0.12 pp、未知拒绝率 -0.17 pp；方向不一致，不能支持稳定联合收益。结果与来源分层见 `CIFAR100_MAIN_RESULT_ELIGIBILITY_20261217.md`，复算 JSON 为 `analysis/auto_k_eligibility_inventory_20261217.json` 与 `analysis/auto_k_kd_pair_inventory_20261217.json`。本轮未访问图像/checkpoint、未训练、未改模型。

### 2026-12-17：GCD 新方法文献筛查

围绕候选覆盖/污染、K-free 新类表征和 known→novel 关系迁移检索并核验 FATE-GCD、CMS、SelEx、RPC、InfoSculpt、ImbaGCD。CMS 与 SelEx/RPC 的关键协议均存在验证标签选 K 或预先给定总类别数的冲突；InfoSculpt 的 mixed-pool CMI 已有先前范围审查；ImbaGCD 的长尾先验与当前 CIFAR 主问题不匹配。FATE-GCD 提供可借鉴的候选视图/聚类器交叉审计思想，但不是训练方法，且不重开已 sealed 的 Dogs final。形成 K-free known-prototype relation transfer 的待核验假设；需先和已有 relational KD、prototype/KNN、mixed-pool consistency 去重，并通过 known-only reliability gate；当前不改代码或训练。详见 `CIFAR100_GCD_METHOD_SEARCH_20261217.md`。公开 GitHub API 搜索触发 rate limit，CMS 结论沿用本地固定 revision 审计；未执行外部代码/访问项目图像、checkpoint 或标签。

文献筛查后继续逐项审计本地 `alpha_relational_kd`、`alpha_rejection_relational_kd`、`alpha_discovery_known_consistency` 与 KNN/prototype discovery losses：前两者仅匹配已知 batch 内距离；known-consistency 在 mixed pool 上做置信门控 hard pseudo-label CE；KNN/prototype losses 是拒识边界目标，均未实现教师向 unlabeled 样本传递完整 `K_known` prototype-affinity/rank 向量。形式上存在新假设，但 teacher known-neighborhood quality 旧审计 seed 42/123/3407 均低于 CE，rank top-5 complementarity gate 0/3 通过；故当前关系向量迁移保留为理论候选，no-go 实现/训练，等待合格 teacher 信号，不在同一弱 teacher 上改名重跑。依据和筛查见 `CIFAR100_GCD_METHOD_SEARCH_20261217.md`。

### 2026-12-17：CIFAR-100 候选入口瓶颈历史配对审计

从 444 条 K-free fixed-score Auto-K 候选中排除 3 条 `archive_invalid_discovery`，并按相同训练来源、teacher、split/seed、score、selector、聚类方法及 discovery config 严格匹配，得到 52 个 standard/uncertainty 配对、41 对 checkpoint、32 个 split-seed 块。核对 unknown reject confusion counts 与候选组成计数，均无内部算术不一致；1 条报告的 overall unknown reject count 与最终 cluster candidate mask 计数相差 43，因它们表示不同边界而保留两口径，不强行混用。

32-block 宏平均：unknown candidate coverage 17.54%/17.40%（standard/uncertainty），candidate purity 66.68%/66.58%，known contamination 33.32%/33.42%；多数 novel 样本被接收为 known，且候选仍有约三分之一已知污染。混合候选 ARI 0.0922/0.0956，候选 unknown-only ARI 0.1302/0.1342，全 unknown oracle-K ARI 诊断 0.2248/0.2263；因候选集合和 K 不同，后两者只能提示入口/Auto-K/表示环节存在额外损失，不能单独归因。uncertainty-KD 没有改善 coverage/purity，少量聚类宏平均正差异亦方向混合。

score 家族分层只作线索，因训练配方、阈值政策和数据角色不同不可作 score 因果比较。当前优先级转为历史 rejection score 在相同 known-only coverage operating point 下的候选 coverage–purity 取舍审查；不据旧 test 结果调阈值或选择方法。脚本 `scripts/audit_candidate_entry_historical_pairs.py`、JSON `analysis/candidate_entry_historical_pairs_20261217.json` 与解释见 `CIFAR100_CANDIDATE_ENTRY_BOTTLENECK_AUDIT_20261217.md`。未访问图像/新标签、未训练或重跑推理。
### 2026-12-17：历史 rejection score 同 coverage 配对审计

为避免把不同 score 家族下的不同 coverage、模型和候选构造拼成比较，从已有 CIFAR-100 aggregate discovery reports 中严格筛选 `feature_rejector` 与固定 `feature_rejector_uncertainty_fusion` 配对。要求同一 student/teacher、split/seed、known-only 95% coverage policy、完全相同且 disjoint 的 calibration indices、`open_val_ratio=0`；发现配置除 `score_mode`/输出目录外完全相同，并排除 archive-invalid 结果。25 个匹配配置覆盖 24 个 checkpoint、12 个 split-seed 块；同配置重复报告先在臂内平均。只读配置/校准记录/aggregate JSON，未加载图像、标签、score arrays、checkpoint，未重跑训练或推理。

固定 0.5/0.5 standardized feature-rejector + calibrated uncertainty-error fusion 相对单独 feature-rejector 的 12-block 宏平均：unknown rejection/candidate unknown coverage `26.37%→30.49%`（+4.11 pp，10/12 blocks 提升），purification 前候选纯度 `77.04%→79.62%`（+2.59 pp，12/12 提升），mixed candidate Auto-K ARI `0.1803→0.1918`（+0.0116，9/12 提升）；但 Auto-K 绝对误差 `4.58→7.17` 类（+2.58 类，9/12 变差）。all-unknown oracle-K ARI 每个匹配配置相同，符合同一冻结 student/聚类器下 score 只改变候选入口的协议预期。

解释：fusion 是值得外部确认的入口候选，但不是综合胜者；扩大且净化候选池并未改善 K-free K 估计。进一步检查两种 score 的 312 条非归档历史记录，其中 15 条 split manifest provenance 无法从本地 seed 路径解析；已解析记录覆盖 CIFAR-100 全 100 类作为 novel 类。仅生成新 random seed 不能产生类级 fresh CIFAR 确认空间，官方测试图像也已被大量历史报告重复评价，因此不在 CIFAR-100 上仅换 seed 重训此候选。Dogs sealed final 已打开，不重测；本地 CUB 归档仅是不完整下载片段，需完整获取并完成独立数据协议适配后才可能作为开题范围内外部评估。完整结果/限制见 [`CIFAR100_HISTORICAL_SCORE_COVERAGE_MATCHED_AUDIT_20261217.md`](CIFAR100_HISTORICAL_SCORE_COVERAGE_MATCHED_AUDIT_20261217.md)，机器记录 `analysis/historical_score_coverage_matched_pairs_20261217.json`，脚本 `scripts/audit_historical_score_coverage_matched_pairs.py`。当前维持默认分数；可继续 known-only 方法资格工作，但不得冒称新类发现确认。
### 2026-12-17：CUB-200-2011 官方数据获取与角色隔离 dry-run

按开题材料的细粒度外部扩展方向，恢复并完成 Caltech 官方 CUB-200-2011 归档下载。使用官方 record `65de6-vp158` 的分段续传，最终大小 `1,150,585,339` bytes，MD5 `97eceeb196236b17998738112f37df78` 与官方值一致。归档只解出被 Git 忽略的数据目录；未上传图像。

只读结构审计确认 11,788 张 JPG、200 类、image/label/split ID 完整一致，官方 train/test 为 5,994/5,794 且 image ID 无交集。新增 `scripts/prepare_cub200_imagefolder.py`，从官方 image-level split 创建 train/test ImageFolder 视图，使用硬链接避免复制图像，拒绝覆盖并记录 ordered role/path SHA。真实数据 smoke 检查两侧各 200 类、样本数和首/中/尾图像 224×224 解码；报告为 `analysis/cub200_imagefolder_smoke_20261217.json`。

在不查看模型或类表现的前提下，用固定 seed `20261217` 生成**未冻结** 120 known / 80 novel 类别级 role draft；每 known 类按已知标签用途分配 train/selection/monitor/calibration/mixed-pool，novel train 图像只进入扁平 opaque 的 Tensor-only mixed pool；官方 test images 不进入 training manifest/loader。新增 `novel_discovery/cub_roles.py`、`scripts/create_cub200_role_manifest.py` 和 `scripts/preflight_cub_training_bundle.py`。Training manifest 不包含 novel classes/count、true K 或 test IDs；本地 `audit_private` 单独记录逐图/类别来源并受 `.gitignore` 保护。CUB 路径强制 scratch 初始化并清除不相关 `joint_num_novel` 默认值，拒绝 joint discovery/open-label validation/label diagnostics。

真实 CUB loader preflight 通过：训练/选择/monitor/calibration/mixed-pool 数量 `1916/360/360/360/2998`；已知角色 batch 均为 known，mixed batch 为 Tensor-only `[8,3,224,224]`；bundle 不含 novel classes、test 或 open-validation。合成单测 `tests/test_cub_role_loader.py` **4 passed**，ImageFolder 既有回归 **3 passed**。scratch ResNet-34 teacher 与 scratch ResNet-18 standard-KD student 的单批次 loss smoke 通过，输出 finite、无 checkpoint 保存，报告 `analysis/cub_known_only_loss_smoke_20261217.json`；该 smoke 只验证接口，不是效果实验。

另新增 `scripts/prepare_cub_gcd_arm_configs.py`，生成共享 teacher 与 CE / standard-KD / uncertainty-KD 三臂 draft；preflight 确认 student 配置除 `alpha_kd`、`kd_mode`、输出目录/文件外完全相同，训练 config 的 `num_novel` 和 `joint_num_novel` 均为 0。记录一次 smoke runner 的早期 bug：初版把完整 train DataLoader 交给 epoch helper，观察到 teacher 执行约 100 个 known batch 后停止；模型只在内存中、未保存 checkpoint，修正后每个 helper 限定恰好一个 batch，学生未受第一轮影响。角色/方法/evaluator 设计见 [`CUB200_GCD_ROLE_AND_EXPERIMENT_DESIGN_20261217.md`](CUB200_GCD_ROLE_AND_EXPERIMENT_DESIGN_20261217.md)。正式训练仍待角色 manifest 冻结、known-only teacher 质量审查和 sealed evaluator tests。

随后审计确认 v7 training manifest SHA-256 `ec9a4dcfb82503ce345367605324a9cbaf494d361fce3c6f7f6260d529686b9f` 与 private audit 绑定一致；四份 draft 配置已按 v7 路径生成。CUB role loader + ImageFolder 定向测试 **7 passed**，配置 preflight、Python 编译及 `git diff --check` 通过。将设计文档旧 v6 路径纠正为 v7，并更正 smoke 记录：单批 smoke 的 teacher/student 各执行了一次临时 optimizer update（共 2 次），参数没有保存；它不是“无参数更新”。

本轮继续审计实验定义发现两项阻塞：原三臂学生配置禁用 discovery pool 与所有 joint/SupCon loss，未使用 mixed pool；仅作检查报告不能冒称 GCD。复用项目既有 Dogs 四臂方案的 unlabeled two-view NT-Xent，现已将配置生成器更新为三臂共享 `alpha_discovery=0.1`、temperature `0.2`、mixed pool 输入，作为 CUB 待审候选（非 CUB 验证最优值、非已冻结设置），唯一 KD treatment 保持不变。为使真实路径可运行，修复 `TwoViewDataset` 对 tensor-only CUB pool 的支持，并修复 CUB loader 将 PIL RGB 经 transform 误转成 1-channel 的问题；新增合成回归测试。真实 mixed-pool 双视图 batch + teacher/student 单步 smoke finite、无 checkpoint；28 项 CUB/label-isolation tests 与 3 项 ImageFolder 回归通过。另通用 Auto-K 默认 `max_auto_clusters=50`，低于当前 draft 的 novel 类总数 80；最终 evaluator 必须选取与真实 K 无关的预注册上限并测耗时。封存评估应拆分“无标签决策”和“仅汇总指标”两阶段。本轮未启动正式训练、未冻结 split、未访问官方 test 图像标签、未推送。

继续完成 evaluator 结构前置：新增 `novel_discovery/cub_sealed_evaluation.py`，分离不接收标签/true K 的 label-free decision API 与仅汇总指标的 evaluator-label API；Auto-K 搜索上限必须显式传入，不给默认值。合成测试 **4 passed**，验证函数不接受 true K 参数，标签变换只能改变 sealed metrics 而不会改候选 mask/Auto-K/聚类输出。纯合成候选规模成本 smoke：300 个 32-D 候选、`k_max=50/n_init=2` 约 2.3 秒；随机高斯样本选 K=2 不是效果结论，不能外推数据集耗时（默认 `n_init=10`）。该模块不是解封 runner，未连模型输出、冻结 manifest 或权限闸门；真实 CUB test 未访问。K 搜索上限仍需预注册并实测预算，既有上限 50 对该 draft 可能截断；200 类数据集上界可讨论，但 2–199 搜索成本尚未验证，不据此默认采用。详见 CUB 设计文档。

新增 `novel_discovery/cub_teacher_quality.py`，将 CUB teacher known-only 质量审查独立为 accuracy/NLL/ECE、known-class coverage 报告与 fail-closed gate；仅接受 known selection/calibration 概率和标签，显式记录不使用 novel/final 标签。补测发现原 gate 漏掉“selection 是否覆盖全部 known 类”，现已加入并增加回归。合成测试 **4 passed**，连同 evaluator/role/label-isolation 定向集合共 **36 passed**；非法概率、均匀预测、缺失类覆盖和高质量样例均按预期处理。当前默认门槛（样本数 100、全类覆盖、accuracy > chance、NLL < uniform NLL、ECE <= 1）只是安全候选，未由 CUB 结果验证，正式训练前需预注册更有区分度的阈值。尚未连接真实 checkpoint、未读取 CUB test、未训练、未推送。

新增 `scripts/audit_cub_teacher_checkpoint.py`，接通真实 checkpoint 到 known-only selection/calibration quality report 的只读 runner。runner 校验 draft manifest、checkpoint known-class 元数据和模型结构，只构造 `bundle.val` 与 `bundle.calibration`，不构造/读取 discovery pool 或 final test；输出 manifest/checkpoint SHA 与 gate flags。`--help`、编译检查和已有定向测试通过。当前没有真实 CUB teacher checkpoint，因此前置工作在实验入口停止：执行人须先训练 teacher，再运行该审查；gate 未通过不得进入学生三臂。正式训练、CUB test 访问和推送均未发生。

启动前新增 `scripts/audit_cub_gcd_protocol.py`，对 teacher + CE / standard-KD / uncertainty-KD draft 做静态可比性审计。`analysis/cub_gcd_protocol_audit_20261217.json` 显示 audit_passed=true：student arm 共享数据角色、seed、scratch 初始化、输入/预算、known-accuracy selection、mixed-pool NT-Xent 和 K-free 字段，只有 KD treatment 和输出路径不同；teacher 单独为 scratch ResNet-34 known-only，不消费 mixed pool。该审计不等于训练授权：manifest 仍是 `DRAFT_NOT_FROZEN`，teacher gate 的区分性 accuracy/NLL/ECE 阈值仍未预注册，所以本轮没有启动实验。定向测试、ImageFolder 回归、编译与 diff 检查继续通过。

新增 `scripts/validate_cub_config_commands.py` 做配置到 CLI 的参数 dry-run：首次发现不能把保存 JSON 的所有字段机械作为命令行参数，teacher/student 子命令的参数空间不同；脚本已过滤派生字段和不适用字段，并确保不改变训练默认值。修正后四份 draft 均 parse 通过，报告为 `analysis/cub_config_cli_dry_run_20261217.json`；student resolved mixed-pool/NT-Xent/K-free 字段正确，teacher 不消费 discovery pool。该步骤未构造模型、未读真实图像、未训练。

新增 `scripts/prepare_cub_freeze_approval_template.py`，输出 `analysis/cub_freeze_approval_template_20261217.json`。它核对 draft 状态、audit 绑定 SHA 和未开始训练，再写出 `PENDING负责人确认` 模板；不生成 frozen manifest、不启动训练。模板绑定 v7 manifest SHA、audit SHA、角色计数、train/test 不重叠与 Auto-K true K 为空，并列出待负责人填写的 data-use/protocol/teacher-gate approvals。当前仍未访问 CUB test 标签、未训练、未推送。
新增 `scripts/freeze_cub_role_manifest.py` 作为 CUB 审批后的唯一冻结入口。工具绑定 draft/audit SHA，要求审批人、日期、数据使用确认、protocol 确认、teacher-gate 确认和数值 `selection_ece_max`；通过后只写新的 frozen manifest，不覆盖 draft。使用当前 `PENDING负责人确认` 空白模板试运行，按预期因 `approved_by` 未填写而拒绝，且没有生成 frozen 文件。当前仍未冻结、未训练。
冻结工具再次加固并测试：除审批与 SHA 绑定外，还验证五个训练 role、120 known 数、role 计数/路径 hash、label-isolation 白名单字段以及 Auto-K 没有真实 K。新增合成成功和 ECE 缺失拒绝测试；与 CUB role/teacher quality/evaluator/标签隔离测试共 **38 passed**。当前真实空白模板因没有负责人审批而拒绝冻结，临时合成数据成功路径只在系统临时目录运行并清理；没有生成正式 frozen manifest、没有训练。

继续做 frozen-to-training 续接审计：发现训练 bundle 原先只接受 draft、正式 fit 入口又没有冻结状态门，可能造成 frozen manifest 不能训练或 draft 被误训练。现 loader 支持 draft preflight 与 frozen role 两种结构，正式 `fit_teacher`/`fit_student` 在训练前强制 `FROZEN_APPROVED` 和有效 freeze record/ECE policy；新增拒绝 draft、拒绝不完整 freeze record、接受 frozen loader 的测试。teacher checkpoint 审计器现在只接受 frozen manifest，并从其中读取已批准 ECE 上限，不允许 CLI 覆盖。配置生成器接受 `--manifest` 与 `--output-dir`， frozen 配置使用独立 run root 与新目录，避免覆盖 draft。定向测试累计 **42 passed**，配置 preflight、编译、CLI 与 diff 检查通过；没有正式审批、冻结、训练或 test 访问。

### 2026-12-17：CUB teacher 正式训练与 frozen gate 审计

负责人已批准 `analysis/cub_freeze_approval_template_20261217.json` 中的数据使用、协议和 teacher gate 设置，生成 `FROZEN_APPROVED` manifest；本阶段只使用 frozen training roles，不读取 CUB final/test labels。按冻结配置训练 scratch ResNet-34 teacher 20 epochs，输出 `runs/cub200_gcd_draft_20261217_frozen/teacher/teacher.pt`，最佳 epoch=20，selection known accuracy=0.1028。

随后运行 `scripts/audit_cub_teacher_checkpoint.py`，审计结果保存为 `analysis/cub_teacher_quality_20261217.json`。selection：360 样本、120/120 known 类覆盖、accuracy=0.1000（chance=0.00833）、NLL=4.4755（uniform=4.7875）、ECE=0.1125；calibration accuracy=0.0889、NLL=4.2997、ECE=0.1125。冻结 gate（全类覆盖、accuracy 高于 chance、NLL 低于 uniform、ECE≤0.3）全部通过；审计明确 `novel_labels_used=false`、`final_test_labels_used=false`。因此允许进入共享该 teacher checkpoint 的 CE / standard-KD / uncertainty-KD 三臂 student 训练；训练前仍需保持同一 frozen manifest、同一 teacher 和三臂可比配置。

### 2026-12-18：CUB frozen CE 基线训练完成

按 frozen manifest、通过 gate 的 ResNet-34 teacher 和已审计的 CE 配置完成 CE student 20 epochs；未启动 standard-KD/uncertainty-KD。输出目录为 `runs/cub200_gcd_draft_20261217_frozen/ce/`，checkpoint `student.pt` 已生成，best epoch=19，known-only selection accuracy=0.1778。history 中 mixed-pool NT-Xent discovery loss 正常记录，KD 项为 0，符合 CE 对照定义；训练特征 finite 且未 collapsed。该结果只是三臂实验的 CE 基线，尚未访问 CUB final/test labels，也不能单独说明 KD 优劣。

### 2026-12-18：不确定性 KD 失败原因审计

在未启动新训练的前提下，复核历史三 seed standard/uncertainty-KD 配对、triad 训练权重记录和 uncertainty signal audit。结论是 uncertainty 权重确实被应用，ESS 约 0.95–0.96，不能归因于实现完全失效；但其信号主要识别 known 分类难例，不等价于 novel 类边界或 novel 聚类结构。三 seed 汇总中 uncertainty-KD 相对 standard-KD 的 known accuracy、cluster ACC/NMI/ARI 均下降，单 seed 方向不稳定。当前主要瓶颈判断为 teacher 信号错位、候选入口覆盖/污染、mixed-pool loss 稀释和 Auto-K 方差，而非单纯训练次数不足。CUB 当前只有 CE 基线，KD 两臂尚未训练，不能把历史失败直接外推为 CUB 结论。详见 `analysis/CIFAR100_UNCERTAINTY_KD_FAILURE_AUDIT_20261218.md`。

### 2026-12-18：Reliability-KD 方案边界设计

复核发现项目已有 known-only uncertainty→error Isotonic 校准接口，当前用于 rejection score，尚未接入 KD。为避免偏离题目，新增 `analysis/RELIABILITY_KD_QUALIFICATION_PROTOCOL_20261218.md`，规定先审计 calibrated reliability 的有效性和权重区分度，再考虑将其作为 KD 项权重；CE、mixed-pool discovery loss 和 Auto-K 协议保持不变。明确禁止使用 novel/test 标签校准或根据最终指标调权重。当前未改训练实现、未启动新训练。

### 2026-12-18：Reliability-KD 实验前实现检查

为修正不确定性 KD 方法链，在 `novel_discovery/uncertainty_kd.py` 增加纯函数 `calibrated_reliability_weights`：输入必须是 known-only calibration 得到的 `[0,1]` teacher error risk，输出 `1-risk` 的 KD 权重，支持 raw/mean-normalized，并拒绝非法形状、非有限值、越界风险和错误上下界。新增定向单测；`tests/test_uncertainty_kd.py -k calibrated_reliability or uncertainty_weights` 为 3 passed，Python 编译和 `git diff --check` 通过。

该函数目前未接入正式训练流程，现有 standard-KD/uncertainty-KD 配置和 CUB frozen 实验均未改变，也未启动训练。下一步接入前仍需设计 calibrator artifact 的保存/读取和 known calibration provenance，避免在 student 训练过程中重复拟合或误用 mixed/novel/test 标签。

### 2026-12-18：known-only reliability calibrator artifact 完成

新增 `novel_discovery/reliability_calibration.py`，将 known calibration 上拟合的 uncertainty→teacher error Isotonic 映射保存为可冻结 JSON artifact，并提供无标签预测、结构校验和 SHA-256 保存接口。artifact 明确记录 calibration source、样本数、阈值和 `novel_labels_used=false`、`final_test_labels_used=false`。新增 `tests/test_reliability_calibration.py`；与 reliability weight 定向测试合计 **5 passed**，Python 编译和 `git diff --check` 通过。合成检查确认风险可转换为 reliability 权重并能计算 ESS。

该 artifact 目前尚未接入正式 student training；没有使用真实 CUB novel/test 标签，也没有启动新实验。接入前仍需把 frozen teacher 在 known calibration role 上的 logits/uncertainty 导出为 artifact，并在配置中绑定 artifact SHA，确保三臂使用同一份校准结果。

### 2026-12-18：真实 CUB teacher reliability artifact 导出与资格结论

使用 frozen CUB teacher checkpoint 在独立 `known_calibration` role 上做只读推理，生成 `analysis/cub_teacher_reliability_calibration_20261218.json`。artifact SHA-256 为 `34abd4b421aa1afa91828013b258f57d1a5b82a380e171773667f732c70e2bae`，绑定 frozen manifest SHA `85a9457b...` 和 teacher checkpoint SHA `57ff0a46...`，样本数 360；明确未使用 novel/test 标签。

校准结果：known calibration observed error rate=92.22%，预测 error risk 均值和 reliability 均值显示 teacher 在该 role 上整体不可靠；risk 阈值范围约 0.857–0.926，reliability 区分度有限。该 artifact 可作为冻结审计输入，但当前不批准直接接入 reliability-KD：teacher reliability 信号没有显示出足够强的区分度，且已知校准准确率偏低。若继续，应先分析 teacher 训练/数据角色或改进 teacher 质量，而不是用低质量 reliability 强行蒸馏。

### 2026-12-18：CUB teacher 瓶颈审计

检查 frozen manifest 角色计数、teacher 配置与 20 epoch history。发现 known train 平均每类约 16 张、scratch ResNet-34 仅训练 20 epoch，selection accuracy 10.28%，calibration accuracy 约 8.89%。真实 reliability artifact 的 risk 均值约 0.919、reliability std 约 0.00066、ESS=0.99993，说明校准器得到的可靠性几乎为常数。结论：当前阻塞项是 teacher 质量，不是 reliability calibrator；不应在该 teacher 上启动 reliability-KD 或调权重制造差异。详见 `analysis/CUB_TEACHER_BOTTLENECK_AUDIT_20261218.md`。

### 2026-12-18：teacher 修正路线设计

针对 reliability artifact 几乎常数的问题，完成 teacher 上游修正方案。首选在同一 frozen manifest、scratch 模型和数据角色上把 teacher 预算预注册为 60 epoch，以区分欠训练与方法失效；不优先重分配角色，不引入预训练。新增 reliability 资格条件：校准风险必须有非零区分度、reliability std 不能近零、ESS 不能近 1，并检查 uncertainty 分位数错误率趋势。该阶段只完成设计和边界审计，未训练、未改 manifest、未访问 novel/test 标签。

### 2026-12-18：60 epoch teacher 配置草案静态检查

生成 `configs/reproducibility/team_a/cub200_gcd_frozen_20261217/TEACHER_CONFIG_60E_PREP.json`。与原 frozen teacher 配置逐字段比较，唯一变化为 `epochs: 20→60` 和独立输出目录 `runs/cub200_gcd_draft_20261217_frozen/teacher_60e_prep`；manifest、seed、backbone、scratch 初始化、损失和数据路径均一致。配置 JSON 可解析，原有配置 CLI dry-run 仍通过；该新配置尚未授权、未启动训练。

### 2026-12-18：60 epoch teacher 实际 CLI parse 检查

从已通过的 frozen teacher CLI argv 复制命令，仅将 `--epochs` 改为 60、`--work-dir` 改为 `teacher_60e_prep`，调用真实 `train.parse_args` 解析。结果 `parse_passed=true`；manifest 仍为 FROZEN_APPROVED，known=120，`num_novel`/`joint_num_novel` 没有被用于 teacher 训练，pretrained=false。没有构造模型、没有读取图像、没有启动训练。

修正：上一条 parse 检查的打印字段误用了 teacher parser 不存在的 `joint_num_novel` 属性，导致打印阶段报 AttributeError；这不是 CLI 配置解析失败。已改用 `getattr` 重跑，实际 `parse_passed=true`，epochs=60、输出目录=teacher_60e_prep、pretrained=false。未构造模型或启动训练。

### 2026-12-18：60 epoch teacher 启动前确认单

新增 `analysis/CUB_TEACHER_60E_APPROVAL_NOTE_20261218.md`，明确 60 epoch 只验证 teacher 是否欠训练；manifest、数据角色、scratch 模型、seed、损失和增强均不变，训练后只做 known-only gate/reliability 审计，不访问 novel/test、不训练 student。真实 CLI parse 已通过，尚未启动，等待负责人确认训练预算。

### 2026-12-18：60 epoch teacher 预算确认

负责人确认 60 epoch teacher remediation 合理并批准。该步骤只改变 teacher 训练预算（20→60 epoch）和输出目录，保持 frozen manifest、scratch ResNet-34、seed、优化器、增强、数据角色和 known-only checkpoint 选择不变，因此可以有效区分“teacher 欠训练”与“方法信号不足”。批准记录见 `analysis/CUB_TEACHER_60E_APPROVAL_20261218.json`。截至本记录训练尚未启动；下一 gate 为 known-only teacher quality 与 reliability 审计，未通过则不进入 student reliability-KD。

### 2026-12-18：60 epoch teacher remediation 结果

在同一 FROZEN_APPROVED manifest 上完成 60 epoch scratch ResNet-34 teacher，唯一变更为训练预算和独立输出目录。checkpoint：`runs/cub200_gcd_draft_20261217_frozen/teacher_60e_prep/teacher.pt`。

结果：selection accuracy=24.17%，calibration accuracy=24.44%，相较 20 epoch teacher 的 10.00%/8.89% 明显提高；但 selection ECE=0.364、calibration ECE=0.365，超过冻结上限 0.3，因此 `teacher_gate.gate_passed=false`。NLL 仍通过，所有 120 known 类均覆盖。60 epoch teacher 不得用于 student 或 reliability-KD，不能通过调 ECE 阈值、温度或权重解释为通过。

reliability artifact 已导出为 `analysis/cub_teacher_reliability_calibration_60e_20261218.json`，仅用于审计，未进入训练。下一步应先解决 calibration ECE/teacher calibration 问题，或按预注册方案停止该 teacher；不访问 novel/test 标签。

### 2026-12-18：60 epoch teacher 温度校准通过

新增 `scripts/audit_cub_teacher_temperature_calibration.py`，严格使用 known_calibration 拟合温度、known_monitor 独立评估。60 epoch teacher temperature=2.81359；monitor accuracy=19.17% 不变，NLL 5.055→3.381，ECE 0.403→0.0417，低于冻结上限 0.3。说明 teacher 的主要问题是过度自信，校准后满足概率质量 gate。结果见 `analysis/cub_teacher_temperature_calibration_60e_20261218.json` 和 `analysis/CUB_TEACHER_TEMPERATURE_CALIBRATION_RESULT_20261218.md`。尚未训练 student，未访问 novel/test 标签。

### 2026-12-18：校准 teacher KD 接口与配置前置完成

新增 `--teacher-target-temperature` CLI 参数，明确只对 detached teacher KD logits 做温度缩放，不改变 CE、mixed-pool discovery loss、teacher checkpoint 或 discovery score。真实 parser 解析和定向 uncertainty 测试通过。

生成 `configs/reproducibility/team_a/cub200_gcd_calibrated_prep_20261218/` 三臂配置草案：共享 60 epoch teacher checkpoint、frozen manifest 和 calibrated temperature=2.8135917；三臂仅保留 CE/standard-KD/uncertainty-KD treatment 差异。初版误把 `calibration_artifact` 元数据放进 CLI 配置，dry-run 暴露后已移除；artifact 绑定保留在审计 JSON 和日志中。修正后 CUB config CLI dry-run 通过，`formal_training_started=false`、`training_authorized=false`。

温度校准结果表明 monitor ECE=0.0417、NLL=3.3808，满足校准质量条件；但 60 epoch teacher 原始 gate 未通过，后续 student 仍不能启动，必须在训练授权时显式绑定校准 artifact/temperature 和 known-only provenance。

### 2026-12-18：校准后 teacher 正式资格审计通过

新增 `scripts/audit_cub_calibrated_teacher_checkpoint.py`，把 60 epoch checkpoint 与 known-only temperature report 作为一个整体审计：temperature=2.8135917 只来自 known_calibration；selection/calibration/monitor 均使用缩放后的概率重新计算质量指标。结果：selection accuracy=26.39%、NLL=3.238、ECE=0.067；calibration accuracy=22.78%、NLL=3.337、ECE=0.033；monitor accuracy=20.56%、NLL=3.376、ECE=0.025。冻结 gate 全部通过，120 known 类覆盖完整，novel/test labels 未使用。

因此该 teacher+temperature 组合具备进入 reliability-KD 前置配置的资格；仍未训练 student。后续 student 必须绑定 checkpoint SHA、temperature report SHA 和同一 frozen manifest，且 calibrated temperature 只作用于 KD teacher targets。

### 2026-12-18：校准 teacher student 三臂启动前审计

新增 `analysis/CUB_CALIBRATED_STUDENT_PRETRAIN_AUDIT_20261218.md`，绑定 frozen manifest、60 epoch teacher checkpoint、temperature report 的 SHA。确认 CE/standard-KD/uncertainty-KD 三臂只在 KD treatment 上不同；`teacher-target-temperature` 只作用于 detached KD targets，CE、mixed-pool NT-Xent、candidate/Auto-K 和 checkpoint selection 不受影响。三臂 CLI dry-run 已通过；正式 student 训练尚未启动，下一步先做有限 batch smoke。

### 2026-12-18：校准版三臂单批 smoke 通过

新增并运行 `scripts/smoke_cub_calibrated_kd_arms.py`，加载经 known-only gate 的 60 epoch teacher、固定 temperature=2.8135917 和同一 frozen manifest，对 CE、standard-KD、uncertainty-KD 各执行一个 known batch + 一个 mixed-pool NT-Xent batch 的临时 optimizer update。三臂所有数值统计 finite；mixed batch 是 8 条 Tensor-only 双视图；`alpha_kd` 分别为 0/1/1，KD mode 分别 standard/standard/uncertainty；三臂 discovery loss 均 finite。直接校验 teacher logits 缩放生效：同一 batch 的 mean predictive entropy 从 0.966 增至 3.577，温度只作用于 KD target。共 3 次临时内存 optimizer update，不保存 checkpoint，不创建 test/open loader，不读取 novel/test labels；`formal_training_started=false`。

首次 smoke preflight 因脚本把 CUB bundle 的空 `test=[]` 占位误判为“构造 test”而停止，发生在读取 batch/模型更新前；修正为检查 test 为空后重跑通过。该工具和结果是接口 smoke，不是效果实验，也不构成正式三臂训练授权。

### 2026-12-18：CUB K-free Auto-K 协议与预算冻结

完成 sealed evaluator 的 Auto-K 前置审计。基于公开 CUB 总类别数 200，预注册 `k_min=2, k_max=199`，不使用本次真实 novel 类数；为控制成本固定最多 1,000 个候选 selector 行、KMeans n_init=5、silhouette sample=400，最终选定 K 对全部候选拟合 n_init=10。合成 1,000×64-D 候选最坏近似约 26 秒。新增 selector 索引 SHA/预算元数据，26 项 CUB/Stanford sealed evaluator 测试通过。该阶段没有读取真实 CUB final/test 标签，也没有启动 student 训练。

### 2026-12-18：CUB label-free decision packet 入口完成

新增 `scripts/make_cub_label_free_decision_packet.py`，只接受 calibration scores、final scores、final projections 三类无标签 NPZ；显式拒绝 labels、raw_labels、is_known、num_novel、true_k 和 final_test_labels 字段。输出冻结的 threshold、candidate mask、Auto-K、cluster assignments、预算、候选 selector 索引 SHA，以及 manifest/checkpoint/source-output SHA。该入口不读取 CUB 图像或 final/test labels；合成 packet smoke 通过，CUB/Stanford sealed evaluator 测试仍为 26 passed。

当前仍没有真实 student 输出，因此只完成 runner 前置接口，不生成真实 CUB decision packet，也不启动 student 训练。正式训练前还需将三臂输出抽取格式固定为该 NPZ schema，并在所有 checkpoint 冻结后再进入 sealed metrics stage。

### 2026-12-18：校准版 student 三臂协议一致性审计

旧通用 audit 脚本将 teacher 与 student 的 epochs 强制要求相同，无法表达当前已批准的 teacher=60、student=20 协议；这属于审计规则不匹配，不是实验配置错误。新增 `scripts/audit_cub_calibrated_student_protocol.py`，分别审计 teacher 与 student 适用字段：确认 teacher 为 scratch ResNet-34/60 epochs，student 三臂共享 manifest、seed、20 epoch 预算、校准 teacher checkpoint、temperature、mixed-pool NT-Xent 和 K-free 字段；三臂只在 `alpha_kd`、`kd_mode` 和独立输出路径上不同。审计结果 `audit_passed=true`，formal_training_authorized=false。

### 2026-12-18：校准版 CUB student 三臂正式训练完成

通过 `scripts/run_cub_calibrated_student_arms.py` 按 CE → standard-KD → uncertainty-KD 顺序完成三臂 20 epoch 训练。runner 将每臂 stdout/stderr 持久化到对应 `runner.log`，并在退出后强制检查 `config.json`、`train_history.json`、`student.pt`；三臂均 returncode=0 且 artifact complete=true。此前一次非受控会话未留下产物，未计入正式结果。

三臂共享 frozen manifest、60 epoch calibrated teacher、temperature=2.813591718673706、seed=20261217、ResNet-18 scratch student、20 epoch、mixed-pool NT-Xent 和 known-only checkpoint selection。训练后协议复审 `analysis/cub_calibrated_student_protocol_posttrain_20261218.json` 为 `audit_passed=true`；审计中的 `training_started=false` 是该脚本的静态授权字段，不表示本次训练未发生，实际训练证据以 runner reports 和 checkpoint/history 为准。

初步 history 摘要（仅训练监控，不是 sealed GCD 结论）：CE best/final known selection=0.2167；standard-KD best=0.2028、final=0.1917；uncertainty-KD best=0.2083、final=0.1917。standard-KD 与 uncertainty-KD 的 KD weight mean≈0.7981、ESS≈0.9916；uncertainty-KD 的 `kd_uncertainty_weight_applied=true`，standard-KD=false；CE 的 `alpha_kd=0`。这些结果说明三臂实际走了预设 treatment，但不能据 known accuracy 宣称新类发现提升。

下一步：冻结三臂 checkpoint，按 label-free NPZ schema 抽取 calibration scores、final scores、final projections；用预注册 K-free Auto-K 生成 decision packet，最后才将锁定的 packet 交给 sealed evaluator 计算真实标签指标。当前尚未读取 final/test 标签，也未生成正式 GCD 指标。

### 2026-12-18：三臂无标签 decision packet 完成

三臂均从 frozen calibration scores、匿名 mixed-pool scores/projections 生成 label-free packet，target known coverage=0.95、k_max=199、selector budget=1000、silhouette budget=400。CE、standard-KD、uncertainty-KD 均未读取 final/test 标签，packet 明确 inal_labels_used_for_decisions=false 与 	rue_novel_k_passed_to_selector=false。当前只冻结决策，不报告 sealed 指标；下一步才可在独立 evaluator 中读取 final labels 计算 AUROC/AUPR/ACC/NMI/ARI。


### 2026-12-18：三臂 label-free packet 隔离审计完成

三份 packet 的 scores、candidate_mask、cluster_assignments 行数均为 2998，arrays 与 packet 对齐；数组不含 labels/raw_labels/is_known/true_k 等字段，packet 均标记 `final_labels_used_for_decisions=false` 与 `true_novel_k_passed_to_selector=false`。`tests/test_cub_sealed_evaluation.py` 通过（5 passed）。当前可报告：训练产物完整、协议一致、无标签 Auto-K 决策已冻结；当前不可报告：AUROC、AUPR、candidate purity/coverage、聚类 ACC/NMI/ARI，因为 frozen training manifest 不含 final evaluation role，且 final labels 尚未授权/提供。下一步需要独立 sealed final manifest/release 后，使用已冻结 packet 只做指标计算，不能回改阈值、候选池或 Auto-K。

### 2026-12-19：训练侧 packet 与 final evaluation 边界澄清

审计确认三份 `cub_calibrated_*_label_free_packet_20261218.json` 的 `final_scores` 来源是训练侧匿名 `unlabeled_mixed_pool`（2998 行），不是独立 final evaluation role。因此 packet 只证明训练侧无标签阈值/Auto-K/聚类决策链可运行，不能作为最终 GCD 指标输入，也不能与真实 novel 类数比较。新增根目录交接文件 `CUB_CALIBRATED_FINAL_EVALUATION_HANDOFF_20261218.md`，明确 sealed final manifest 所需字段、final role 与训练 role 的隔离要求，以及必须在 final role 上重新抽取 scores/projections 后再计算指标。packet 审计 `audit_passed=true`，未读取 final labels，未计算 final metrics。

### 2026-12-19：sealed final release 校验器准备完成

新增 scripts/validate_cub_final_release.py，只检查 final manifest 的显式 release 状态、known_global_class_ids、final role 非空、与训练角色路径不重叠及 training manifest SHA；不打开图像、不读取标签、不计算指标。当前没有 final manifest，因此仅完成代码编译和接口准备，未生成 final evaluation 报告。\n
### 2026-12-19：sealed final metrics runner 准备完成

新增 scripts/run_cub_sealed_final_metrics.py。该入口只接受冻结 packet、sealed final label NPZ 和 frozen known-global-ID 列表；先校验 packet 决策字段和数组对齐，再在 metrics-only 阶段读取标签，计算 known accuracy、AUROC/AUPR、候选 purity/coverage、Auto-K 误差和 ACC/NMI/ARI。标签不会回写 threshold、candidate mask、Auto-K 或聚类分配。当前没有 final label release，因此 runner 未启动。

注：sealed runner 的合成 smoke 在本机文件操作策略下未执行，未创建真实或合成评估文件；验证依据为 5 项 CUB sealed evaluator 单测、Python 编译和静态边界审计。


### 2026-12-19：CUB 校准三臂 preflight 收尾

重新运行三臂 packet 审计和 calibrated student protocol audit，均通过；CUB 相关专项测试与 uncertainty-KD 测试共 61 passed。新增根目录 `CUB_CALIBRATED_PREFLIGHT_STATUS_20261219.md`，明确已完成事项、当前 final release 阻塞、负责人需提供的 sealed final manifest 字段及收到 release 后的固定流程。当前不启动新训练、不修改冻结 packet、不计算 final 指标。

### 2026-12-19：CUB 官方 test sealed final evaluation 完成

从本地官方 CUB train_test_split 构造独立 SEALED_FINAL_RELEASE，final role 5794 张、120 个 known 全局类，与训练 role 路径不重叠；release manifest 校验通过。三臂在 final role 上只读抽取 scores/projections/predicted known indices，重新生成 final-role label-free packets；阈值、candidate mask、Auto-K 和聚类分配在读取标签前已冻结。

首次 metrics runner 暴露聚类子集长度判断 bug，导致 cluster 指标为 null；修正 summarize_sealed_metrics 后用同一冻结 packet 重算，决策未改变。结果摘要见 nalysis/cub_calibrated_sealed_metrics_summary_20261219.json。CE：known_acc=0.1957，AUROC=0.5059，AUPR=0.4000，candidate purity=0.4103，unknown coverage=0.0628，K_hat=160/K_true_candidate=58，ACC=0.3958，NMI=0.8142，ARI=0.0005。standard-KD：known_acc=0.1831，AUROC=0.4986，AUPR=0.3923，purity=0.3904，coverage=0.0706，K_hat=138/K_true_candidate=57，ACC=0.3704，NMI=0.7845，ARI=0.0303。uncertainty-KD：known_acc=0.1840，AUROC=0.4978，AUPR=0.3943，purity=0.4167，coverage=0.0588，K_hat=145/K_true_candidate=57，ACC=0.4148，NMI=0.8036，ARI=0.0411。结果显示本轮 uncertainty-KD 未改善未知检测或候选覆盖，但聚类 ACC/ARI 高于两个对照；Auto-K 明显高估，不能宣称整体方法有效，需作为当前 CUB 校准三臂结果和后续改进依据。


### 2026-12-19：CUB sealed 结果失败模式归因

分析三臂 final score 分布、候选组成和事后固定 K 诊断。三臂 known/unknown entropy 分布高度重叠（均值差约 0.01–0.03），AUROC 接近 0.5；95% known coverage threshold 正常，但候选 purity 仅 0.390–0.417、unknown coverage 仅 0.059–0.071。Auto-K=138–160，远高于候选未知真实类数 57–58；事后固定真实 K 的 ARI 仍低，说明瓶颈是候选边界和表示分离，不是简单 K 上限。uncertainty-KD 的候选 purity、cluster ACC/ARI略高，但检测 AUROC/coverage 未改善。详细归因见 `analysis/CUB_CALIBRATED_FAILURE_DIAGNOSIS_20261219.md`。下一轮应先做冻结 checkpoint 上的 score-boundary 小型 ablation，不盲目增加 uncertainty-KD 权重或训练 epoch。

### 2026-12-19：teacher-student score-boundary 诊断完成

在冻结三臂 checkpoint 和 final role 上补抽取 student logits、teacher logits，比较 teacher entropy、student entropy、JS disagreement、teacher-student KL、top-1 disagreement 和 projection statistics。所有分数 AUROC 接近随机；teacher entropy AUROC=0.4611，student entropy约0.498–0.506，JS约0.493–0.504，top-1 disagreement约0.505。JS 的 top-5% purity略高但未知覆盖仍约5.5%，不能替代正式 score。结论：当前瓶颈不是单一温度或 entropy 公式，而是 representation/support boundary 不可分。详细结果见 `analysis/CUB_SCORE_BOUNDARY_ABLATION_20261219.md`；下一步注册 feature-boundary/support-distance 小范围 ablation，不继续盲目调 KD 权重。

### 2026-12-19：support-distance boundary ablation 前置完成

复用冻结三臂 checkpoint，在 known train features 拟合 class-conditional support boundary，独立 known calibration 以 95% coverage 拟合阈值，final role 只读诊断。CE/standard-KD/uncertainty-KD AUROC 分别为 0.5327/0.5232/0.5301，高于对应 entropy baseline；candidate purity分别0.4403/0.4559/0.4384，uncertainty-KD unknown coverage=0.0697。新增 `analysis/CUB_SUPPORT_BOUNDARY_ABLATION_PROTOCOL_20261219.md`。结论：support score 方向值得正式 paired ablation；当前不需重训，因为只改变冻结表示上的检测分数。只有 support-aware loss 需要优化表示时才另行注册重训。

### 2026-12-19：support-distance 正式 paired ablation 完成

在相同 frozen checkpoint、final role、95% known coverage、Auto-K 和聚类设置下，将 entropy score 替换为 known-only class-conditional support distance。CE/standard-KD/uncertainty-KD AUROC=0.5327/0.5232/0.5301，candidate purity=0.4430/0.4556/0.4323，cluster ARI=0.0911/0.0689/0.0856；Auto-K=125/85/109，较 entropy 的160/138/145明显降低。结果支持 feature-boundary 方向，但不能单独证明 uncertainty-KD 优于对照。详细结果见 `analysis/CUB_SUPPORT_BOUNDARY_FORMAL_RESULTS_20261219.md`。当前不启动 support-aware 重训，优先做独立 seed 或 CIFAR-100 复制；只有 score 改善无法复现时才考虑让 KD 直接优化 support geometry。

### 2026-12-19：CIFAR support replication preflight

回查历史 CIFAR semantic-isolated known_support runs，AUROC约0.63–0.77，支持 support-distance 作为候选方向，但历史 seed/checkpoint/pool 设置不完全配对。尝试对同一历史 checkpoint启动 max-softmax 只读对照时，命令解析的 discovery known fraction=0.0，与历史 matched prior=0.2不一致；已在产生结果前停止，未使用部分目录。新增 `analysis/CIFAR_SUPPORT_REPLICATION_PREFLIGHT_20261219.md`。下一步必须先冻结并校验 CIFAR matched-pool manifest，再做 max-softmax/support score-only paired 复评。

### 2026-12-19：CIFAR seed 44 support-distance / max-softmax 严格配对复评

为验证 CUB 上 support-boundary 方向是否值得进入训练，复用同一 CIFAR-100 semantic-isolated seed=44 student checkpoint，仅改变 discovery score，未重训。两臂使用同一 split、同一 10,000 条评估池、同一 5,400 条 matched mixed pool（known prior=0.2）、同一 known-only 95% coverage 校准子集；校准索引 SHA 和逐行 `true_known`/`raw_labels`/`true_label`/`feature_norm` 均一致。

max-softmax vs known-support：AUROC=0.7548 vs 0.7602（+0.0054），AUPR=0.6391 vs 0.6427（+0.0036），unknown reject rate=0.2328 vs 0.2323（−0.0005），OSCR=0.6012 vs 0.5827（−0.0185），accepted-known accuracy=0.7401 vs 0.7369。候选数 1272 vs 1300；本轮跳过聚类。support-distance 的 AUROC/AUPR 只有小幅方向性优势，检测覆盖几乎不变且 OSCR 变差，不能据此声称整体方法胜出，也不启动 support-aware KD 重训。

详细记录见 `analysis/CIFAR_S44_STRICT_SUPPORT_VS_MSP_PAIRED_20261219.md` 与 `analysis/cifar_s44_strict_support_vs_msp_paired_20261219.json`。该结果复用已有 CIFAR test pool，属于严格配对审计而非独立确认集。
