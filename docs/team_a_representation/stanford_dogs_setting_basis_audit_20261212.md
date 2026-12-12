# Stanford Dogs 四臂方案设置依据审计（2026-12-12）

## 审计目的与范围

复核本次 Dogs 四臂训练准备的设置是否有来源、是否符合 K-free 新类发现边界，以及任务单、配方校验器和训练入口是否一致。这里只审代码/协议，不读取 Dogs 图像或标签，不启动真实训练，不把预注册候选值称为验证结论。

## 结论

已撤销没有依据的 20% teacher accuracy 线。仍有几类需受限解释的问题：历史设置虽有来源，却没有 Dogs 上的适用性证据；小 selection 被反复用于选模，只能支持 pilot；Auto-K 搜索上限可能截断结果。负责人已接受当前 Dogs 超参和 flip-only 作为 pilot，并预先确定 pooled 95% coverage 算法；其 evaluator 仍待实现与测试。当前方案不是 Dogs 上验证过的确认性配方。

## 按依据分类的设置

| 设置 | 当前值 | 依据与判断 | 状态 |
|---|---|---|---|
| known/novel 类别比例 | 72/48（60/40） | 沿用项目已有 known/novel 比例；具体随机类别分配和 split seed 是本次 draft 选择，不是 Dogs 结果导出的最优划分。 | 候选单 split；只够 pilot/screen。 |
| 输入 | 224 full-frame、保留纵横比居中补边、不读 bbox | 与项目图像级输入接口一致，并避免 hidden 类额外使用框标注；Stanford 原始基线使用 bbox，因此外部对比需说明协议差异。 | 有协议依据；并非与官方基线同条件。 |
| 初始化 | teacher/student 均 scratch | Dogs 图片源自 ImageNet，避免预训练权重潜在来源重叠。 | 有数据来源审计依据。 |
| Teacher / student 架构 | ResNet-34 / ResNet-18 | 复用项目已有教师/学生容量层级；没有 Dogs 上选型比较。 | 候选，不能称为更优架构。 |
| epochs、batch、AdamW、lr、weight decay、dropout | teacher 12 epochs，student 20；batch 32；lr `1e-3`、wd `1e-4`、dropout `0.2` | 取自当前代码可运行性和资源预算的候选，不是 Dogs 收敛实验或开题规定。`lr_schedule=none` 也未比较。 | 负责人已批准为 pilot 固定预算；不可看 final 后调。 |
| teacher confidence loss | `alpha_unc=0.1` | 复用现有 teacher 实现的常用量级/默认目标；没有对 Dogs 验证该强度是否改善 uncertainty calibration。 | 候选；只作为固定 teacher recipe，不作为 treatment。 |
| student unlabeled objective | 双视图 NT-Xent，`alpha_discovery=0.1`、temperature `0.2` | NT-Xent 用来让 hidden/unlabeled train pool 参与表征学习，符合 GCD 任务结构；两个具体超参在 Dogs 上未经验证，且不能从当前任务单推断是最优。 | 候选，四臂共享；若更改须重新冻结四臂 protocol。 |
| KD | `alpha_kd=1`、temperature `2`；所有臂 teacher logits deterministic；head/MC 只改权重 | 这是本次机制归因的控制设计，降低 teacher soft target 与权重来源同时变化的混杂；不表示该量级在 Dogs 上已最优。 | 研究对照定义；完整 discovery 结果才回答主问题。 |
| teacher checkpoint selection | 12 epoch 中按 selection accuracy 最大值选取；严格 `>`，并列时保留最早 epoch | 避免使用 hidden/final 标签；selection 每 known 类仅 10 个样本，且 gate 也使用同一 best selection 结果。 | 合规但噪声/多 epoch 选择偏差需报告；sanity gate 不是独立质量验证。 |
| teacher sanity gate | accuracy 高于 `1/K`、NLL `< log(K)` | 仅使用 known selection 的均匀基线 sanity 检查；已删除无依据的 20% 线。全类预测覆盖仍报告，但不作为 gate，因为 selection 每类只有 10 张且和 checkpoint selection 共用。 | 最低失败保护；不检验 uncertainty KD 假设，也不是独立质量验证。 |
| 最终检测/聚类 | max-softmax、known coverage 95%、projection PCA 32、KMeans `n_init=10` seed 42、silhouette K=2–50 | 逐项继承项目既有 Team-A formal CIFAR discovery 配置（seed 3407 系列）；不是 Dogs 上看结果后挑选。 | 有来源的协议复用；外部域表现尚未验证。结果若 K 触及搜索上界需标记边界受限。 |
| Selection 规模与重复选模 | 当前 draft 每个 known 类 10 张；teacher 12、student 20 个 epoch 均在同一 selection 上按最高 accuracy 选模 | 角色预算而非选模稳定性研究。重复比较小集合会产生选择偏差；sanity gate 也复用该集合。 | 仅可作为 pilot checkpoint 选择；报告逐 epoch 曲线与逐类计数，不把 best selection 指标当独立泛化证据。确认性设计需单独论证选模/确认数据预算。 |
| 95% coverage 实现 | pooled known coverage 目标 95% | 目标继承项目评价约定；负责人接受 split-conformal order statistic：令非一致性分数为 `1-max_softmax`，取 calibration 样本升序第 `ceil((n+1)*0.95)` 个分数为阈值；阈值相等者纳入并报告实际经验 coverage。 | 算法已写入 recipe；Dogs evaluator 尚未实现，需合成测试。覆盖目标是 pooled marginal coverage，不是逐类别保证。 |
| Auto-K 搜索上界 | silhouette 搜索 `K=2..50` | 继承现有 pipeline，不由 Dogs novel K 设定。 | K-free 但存在截断风险；命中任一边界应报告为搜索窗受限，不能称为无条件类别数估计。 |

## 发现的问题与处理

### 1. 20% teacher gate 没有依据

此前为防止“很差的 teacher”而直接写入了 `>=20%`。这既不是技术路线要求，也没有 Dogs 数据、功效分析或既有协议支持。已从 runner、任务单、handoff 和审批模板删除；回归测试覆盖 72 known 类时 2% 高于 `1/K` 可以通过，不再被绝对百分比误拒。

### 2. sanity gate 与 checkpoint selection 共用数据

Teacher 每 epoch 按 selection accuracy 选 checkpoint，之后又在该 checkpoint 的同一 selection 指标上计算 sanity gate。这会使 gate 受到对 selection 的最大值选择影响，不能当独立泛化验证。它仅用于排除 chance-level/数值错误的明显异常，不用于声称 teacher 质量充分。全类预测覆盖作为诊断报告，不再作为硬门槛。独立 calibration role 被保留给最终 95% coverage calibration，不应用它来调 teacher 或 gate。

### 3. 双视图增强可能过弱

Stanford Dogs training transform 当前只有随机水平翻转；`TwoViewDataset` 对同一图像独立调用两次 transform。在独立概率 `p=0.5` 的水平翻转下，两次方向相同的概率为 0.5，其中一半通常是完全相同的输入。其余视图只左右翻转，没有颜色、光照或尺度变化。因此 NT-Xent 被启用不代表训练池一定获得足够丰富的视图监督。

本审计不擅自加入 color jitter、random crop 或 blur，因为它们会改变输入协议/强度，且 Dogs 上尚无选参依据。负责人已接受“保留完整画面 + flip-only”作为 pilot 候选。组员开始 teacher/student 前仍需做**不训练的 view-diversity smoke**（固定若干 training-role 图像，记录同像素比例/颜色与几何变化摘要；不读取标签）；若 smoke 暴露实现错误则先修复并重新冻结，不根据 final 结果改增强。

### 4. 训练超参是候选，不是项目结论

架构、epoch、batch、optimizer、lr、dropout、`alpha_unc` 和 NT-Xent 权重/温度在 Dogs 上都没有收敛/敏感性证据。负责人已接受这些值仅作为 pilot 候选，通过数据/资源预检后按本 recipe 固定。四臂必须共享这些参数；一个 seed 的结果不能晋级为确认结论。

### 5. 数据来源指纹需要绑定实际图像内容（本轮已补强）

审计发现 freeze 工具原先只绑定 official list hashes、角色路径 hash、计数和 audit report hash；它没有直接绑定全量图像内容，且 `data_root` 绝对路径会使 audit report hash 随机器改变。仅用列表 hash/路径 hash 不能证明不同执行人下载的是完全相同的图像字节。现已在数据审计输出 `image_content_inventory_sha256`：按官方相对路径与每张图像的 SHA-256 组成稳定摘要，不包含执行机绝对路径。冻结 fingerprint 纳入此摘要，训练入口必须提供本机 audit report 并与 manifest fingerprint 比较；不同图像副本会 fail closed。审批记录仍保留原始 audit 文件 hash 作为负责人审核证据；组员跨机器时使用稳定 dataset fingerprint，不比较含本机根目录的原始 audit 文件 hash。

该增强已由合成测试覆盖：inventory 对输入顺序不敏感，对内容 digest 改变敏感；执行人绝对目录不改变 fingerprint。每位执行人仍需按 frozen manifest 指定的 split seed 和固定代码 commit 重新审计。

### 6. 日志/recipe 与真实执行环境（本轮已补强）

任务单要求记录代码 commit、软件/GPU 环境；原 runner 没有自动记录。现已给 teacher/student JSON record 增加 Git commit、dirty 状态、Python/PyTorch/CUDA、device 与 GPU 名称；训练/selection 非有限标量或 logits 现在会 fail closed。GPU smoke 只证明一个合成 batch 可运行，不证明真实 Dogs loader 的吞吐、收敛或多 epoch 稳定性。

## 当前准入判断

- 代码级：全图内容 fingerprint、训练前 audit 匹配、运行环境记录和非有限数 fail-closed 已补齐；本轮 Dogs 专项测试 68 passed，KD/uncertainty 定向回归 46 passed，编译与 diff 检查通过。仍需做真实数据 view-diversity/data-loader smoke，不得把 proposal 描述为已验证的 Dogs recipe。
- 数据级：license/学校适用条件仍待负责人确认；manifest 保持 draft。
- 训练级：负责人已接受 flip-only 与当前超参作为 pilot 候选；当前每类 10 张 selection 的重复选模只能支持 pilot。之后组员以官方数据运行真实 data-loader/view-diversity smoke，再安排 teacher pilot。
- 结论级：未经多 seed 配对和完整 K-free discovery evaluation，不得声称 uncertainty KD 提升新类发现。

另一个流程要求：负责人须公布唯一 protocol release commit SHA，所有组员在同一个 SHA 上生成 audit、dry-run 和训练；若代码改变则新开 protocol version。运行日志现在会自动记录 commit/dirty 状态，但训练流程仍依赖任务单要求组员使用同一个 release SHA。

本审计的代码/协议复核本身未训练或解封 final evaluation。20% gate 修正及本审计结论应随同一分支代码提供给组员。

## 负责人批准与本机数据复核（2026-12-12）

负责人已接受当前候选超参与 full-frame + flip-only 仅用于 pilot。sanity gate 的全类覆盖条件已降为诊断；95% pooled coverage 已按任务单定义为 `1-max_softmax` 的 split-conformal order statistic，ties 纳入并报告经验 coverage。正式数据使用依据仍未由公开条款明确确认。

按更新版审计器重新扫描本机数据，另生成、不覆盖旧文件：`splits/stanford_dogs/draft_20261212_owner_refresh_manifest.json` 和 `splits/stanford_dogs/audit_20261212_owner_refresh.json`。新 draft SHA-256 为 `83bf490991b8500e3163b358f57d4fa1f0d0abdac8eabe2ad645938ac6da3ac0`；audit SHA-256 为 `7d20a1a86d1120debbcdea51b719f3deda2dd6229008addcf7ae62ddb932b2e7`；跨机器图像内容 inventory SHA-256 为 `6ED4880A5C3FAC1CA1C9280E08587B4D0439F7181A185BA21D4DE8BF090493B2`。类别 partition 与旧 draft 一致，72/48；safe train/test 为 11,931/8,523，角色隔离检查通过。

原始官方列表的 37 组 train/test byte-identical 内容重复仍需如实记录，其中 8 组跨候选 known/novel 标签边界；但当前 safe partition 对 train 侧跨类冲突组整体剔除，并从 test 侧移除所有与官方 train 内容重复项。随后直接对当前 manifest 训练角色和 safe final paths 重新计算 SHA-256，训练角色 11,931 条均属于 safe train，train-role 与 final 的精确内容哈希交集为 0。该核查排除完全相同文件的泄漏，不能排除裁剪/重编码等视觉近重复。

官方页面与 README 仍只证实数据来源、下载内容和引用要求，没有清楚图片再使用许可；ImageNet 条款页仍不可访问。本机 draft 维持 no-training-authorized；审批模板未填写许可确认字段，未冻结 manifest，也未启动训练。

负责人随后确认本项目使用符合学校/项目要求，并批准 pilot protocol。审批记录仅在本机受控数据目录使用；据此生成 frozen manifest `splits/stanford_dogs/frozen_20261212_dogs_four_arm_v1_pilot.json`，SHA-256：`AED0C44FEE00543CBBDECF70D65E247999BFFF2141C62E5E67D96AC6E61EA00A`。其绑定 draft SHA-256 `83BF490991B8500E3163B358F57D4FA1F0D0ABDAC8EABE2AD645938AC6DA3AC0`、audit SHA-256 `7D20A1A86D1120DEBBCDEA51B719F3DEDA2DD6229008ADDCF7AE62DDB932B2E7` 和数据 fingerprint `E0703082805AE88F8064F013832BB41B058B1E724B3A4BAD8DCA78FDBE1DB4C1`。本机 `verify_dataset_fingerprint` 通过，read-only training protocol preflight 通过，确认 72 known 类、teacher-fit 5,732、selection/calibration 各 720、student labeled 2,858、hidden 7,633；未开始训练。

按负责人接受的 flip-only 设置，从 hidden train role 固定随机抽 100 张图像，只读取图片像素、不读取标签，分别独立执行两次训练 transform。所有张量均为 `3×224×224`；49/100 对视图完全相同（0.49），与两个独立 p=0.5 水平翻转理论上约一半方向相同一致。故 smoke 通过协议实现检查，但也确认视图差异偏弱；按已批准 pilot 保留该设置，后续结果须带此限制解释。该抽样 smoke 不是训练、质量评估或调参。

本机审批 JSON、audit、draft 和 frozen manifest 均未上传 Git；共享仓库只记录负责人批准、哈希摘要和 smoke 结果。组员若执行需按受控方式获取同一 frozen manifest，或由负责人分发对应安全副本，并在各自官方数据上核对 fingerprint；只拉代码分支不足以取得逐图角色清单。
