# K-free 新类发现候选筛查：AdaGCD（2026-12-07）

## 筛查目的与边界

CPF-SimGCD 使用已知+未知总类数作为输出维度，和中期材料要求的自动估计未知类别数不一致。为避免把总类数先验塞回模型，本阶段搜索并筛查一个明确声称“不预先知道未知类别数”的 GCD 候选。本阶段只读取论文公开页面/元数据和 GitHub 仓库搜索结果；没有下载数据、代码、checkpoint，不运行模型、不生成 split 或训练。

## 候选与来源

Yan et al., *Component Adaptive Clustering for Generalized Category Discovery*，arXiv:2507.01711（2025-07-02），[论文](https://arxiv.org/abs/2507.01711)。论文称其方法 AdaGCD，以 DINO ViT 的局部特征作为输入，用 Adaptive Slot Attention (AdaSlot) 动态选择 slot 数，并通过 masked slot decoder 重构局部特征；全局 DINO 表征与 slot pooled 表征拼接后，以已知类监督对比损失、无监督对比损失和重构损失训练。论文报告 CIFAR-100、CUB、Cars、Aircraft 等结果。

与 CPF 的区别：AdaGCD 强调按样本复杂度选择 slot 并重构 DINO 局部特征；CPF 用可组合 primitive field 改写 patch token。两者都在 DINO 局部/patch 表征上引入 slot/primitive 结构，机制并非完全独立。AdaGCD 与本项目“细粒度相似未知类的局部结构”和“类别数未知”问题更直接相关，但并不处理本项目的教师不确定性蒸馏、未知拒识/候选池质量，也不是 uncertainty-KD 的验证。

## K-free 主张核验状态

- 论文摘要明确声称无需预先知道未知类别数量，并将 AdaSlot 动态分配 slots 作为依据。
- 需要区分“每张图像内部使用多少个 component slots”与“下游数据集包含多少个未知类别”。前者由 AdaSlot 决定，不自动证明后者的最终聚类/评估不使用真实类别总数。
- 正文 CIFAR-100 设置列出 80 个 known、100 个 total；论文报告旧类/新类聚类指标并用 Hungarian matching 与 ground-truth labels 评价。公开正文没有充分说明最终 unlabeled category assignment 的聚类器、簇数选择是否仅靠无标签数据，也没有明确给出与本项目相同的候选池/Auto-K 过程。
- 论文写明 component slot capacity `K_max=50`，并比较其不同取值；`K_max` 是 component 容量，不应被解释为未知类别数自动估计。
- 对 GitHub REST 的精确标题、`AdaGCD`、`AdaSlot` 仓库搜索未定位到可信的作者官方实现。该结果仅说明本次有限搜索未找到，不能证明作者未发布代码。没有检查到可审查的许可证/数据-loader 标签密封实现。

因此当前状态是：**研究问题相关性通过初筛，K-free 端到端协议和可复现性未通过验证**。不能据摘要把 AdaGCD 当作本项目现成的 K-free 方法，也不能仅因其动态 slot 数就替代 Auto-K。

## 与项目材料和本地工作的适配

- 开题/中期材料同时要求未知检测与无监督新类聚类，且中期明确真实未知类数只用于最终回顾性评价。若 AdaGCD 只给出局部 slots，却仍在最终预测中使用真实总 K，则不满足本项目协议。
- 中期主线包括 ResNet 教师—学生及 uncertainty-KD；AdaGCD 依赖 DINO ViT 局部特征和混合已知/未知无标签池，是额外的 discovery 表征方法，不是 A 线蒸馏的直接改进。
- 本地模型只有全局池化 ResNet/MobileNet；CPF 的 ViT token adapter 可取 CLS 与 patch tokens，但没有二维空间 slot selection、masked slot decoder 或 reconstruction loss。因此不能把 CPF 代码改名为 AdaGCD，也不能仅替换一个 loss 就称为复现。
- AdaGCD 的 supervised/unsupervised contrastive 与 reconstruction 目标仍需对照本地 `train_student` 的 known SupCon、paired-view consistency、discovery NT-Xent 和已有 View-Consistency/SimCLR 筛查，避免重复实现相似损失。新信息若存在，应主要来自**自适应局部组件结构**，而不是复用的对比损失。

## 决策与最小后续门

暂不实现/训练。相对 CPF，AdaGCD 是更值得继续核验的 K-free 候选，但当前尚未证明论文端到端类别分配符合 K-free，且缺少可审查官方代码/许可证与标签隔离证据。下一阶段仅做只读的协议核查：

1. 查论文补充材料/作者主页/其他正式代码索引，确定最终预测是否估计 K、是否调用 oracle K，以及 CIFAR/CUB 各自的 split/monitor 标签职责；
2. 查清官方 AdaSlot 实现和许可证。若无源码，估算从论文实现 adaptive slots + masked decoder 的差距，不直接复制受许可不明的代码；
3. 把其最终预测机制映射到本地已知验证校准→候选池→固定 K-free Auto-K 接口；该比较应使用相同 DINO 权重、变换和训练数据角色的 global-only ViT 对照，并明确它只是补充 GCD 表征，不是 uncertainty-KD 主线结果；
4. 在以上前置门全通过且独立评估来源、单一主终点/数值门、算力和可恢复 runner 锁定前，不访问 CIFAR/CUB、不建 split、不训练。

若无法证明最终 K-free 且无法获得可核验实现/许可证，停止该候选，不从公开表格反推或复现其结论。

## 本次记录

- 检索：arXiv API 按 GCD/类别数关键词筛查；读取 arXiv:2507.01711 元数据、摘要及 HTML 正文中的方法、数据协议、训练与评估段落；对 GitHub REST 做精确标题、AdaGCD 和 AdaSlot repository search。
- 未将论文表格数值用于本项目方法选择或参数设置；未运行外部代码、未下载 checkpoint/data。
- 参考链接：[arXiv:2507.01711](https://arxiv.org/abs/2507.01711)。访问时间：2026-12-07。

## 后续只读协议核查（2026-12-07）

继续检查 arXiv v1 的 HTML 和源文件包（仅论文材料，不是方法代码/数据）：源包未包含单独 supplemental 文件。主文方法把每张图像的 component slots 表示为 K_max × D，称 AdaSlot 动态决定有效 slots；训练时 K_max 是最大容量（默认 50），并非数据集 novel-cluster 数的估计。实验数据段落描述将已知类一半样本作为 labeled set、其余已知样本与全部未知类样本合成 unlabeled set，并从已知类 test/validation split 形成 validation；但未明确这份 validation 在训练、选择或早停中的具体职责。

最关键的是，评估段落只写“对整个数据集聚类”，随后用 Hungarian matching 与 ground-truth labels 计算 All/Old/New accuracy；主文没有给出从 slot/image representation 到最终离散数据集类别分配的完整算法，也没有说明该步骤如何在不提供真实 novel K 的条件下产生聚类数。故摘要的“无需预知未知类别数”目前只能支持其动态 slot 容量主张，不足以验证端到端预测满足本项目 K-free 协议。不能因评估使用 Hungarian labels 就断言其训练泄漏，但也不能据此认定数据角色完全密封。

补查 GitHub 公共仓库搜索：精确 AdaGCD repository search 页面显示 0 个结果；本次 GitHub REST 查询受 403 rate limit 限制。arXiv HTML 和源包未提供作者代码链接。结论仍是“本次有限检索未定位到作者官方实现”，不把搜索失败当成代码绝对不存在，也没有可审阅许可证或 loader/checkpoint-selection 实现。

**决策保持 no-go：** AdaGCD 暂不实现或训练；其自适应局部 slot 思路可留作相关工作，但 K-free 最终聚类、数据角色及可复现代码三项门均未通过。只有作者正式补充材料/仓库明确最终聚类数由无标签数据估计、公开足以审查的实现与许可证，并能映射到项目 K-free frozen-candidate-pool 接口后，才重新评估。来源仍为 [arXiv:2507.01711](https://arxiv.org/abs/2507.01711)；本次读取其 HTML、API 元数据及源文件包，未下载或执行代码、权重或数据，未接触项目图像/checkpoint/labels，未训练、推理或创建 split。
