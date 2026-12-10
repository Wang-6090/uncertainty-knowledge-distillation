# CMS 方法的 K-free 与标签隔离审计（2026-12-07）

## 问题与审计范围

上一轮筛查 AdaGCD 时发现其引用 CMS（Contrastive Mean Shift）作为未知类别数未知场景的聚类方案。本次只读核对 CMS 官方 GitHub 仓库中的训练、聚类与 CIFAR 数据代码，判断其是否能为本项目提供合规的 K-free 流程或可移植组件。审计固定在官方仓库 `sua-choi/CMS` 的 `main` commit `3ed860eb7e1ed6879706ff6660f64be8641d52ec`（2024-04-30）；没有 clone/运行仓库代码，也没有访问本地 CIFAR、checkpoint 或训练任何模型。

## 核心结论

CMS 仓库不能作为本项目 K-free Auto-K 基线或代码移植来源。关键原因不是它训练 loss 直接使用了 unknown class labels（下面区分），而是公开实现的训练期 K 估计、checkpoint 选择和报告指标都读取传入评估集的真值；默认训练路径把官方 test dataset 作为逐 epoch 评估集。代码的 `estimated_k` 实际通过**最大化评估集 known-label clustering accuracy** 得到，不是只根据无标签几何选 K。因此它不满足中期材料“真实新类类别数仅用于最终回顾性评价”的约束，也存在明显 test-set selection leakage。

另有两项独立障碍：仓库没有声明 LICENSE（GitHub API 的 `license` 字段为空，仓库文件树也无 LICENSE 文件），故不复制/移植代码；其 KNN 特征平滑本身与本地已有邻居一致性、KNN-OOD、局部边界与候选几何工具重合度高，不构成足够新且独立的实验理由。

## 代码路径与泄漏点

### 1. 无监督训练目标与标签的实际关系

训练 batch 为 `(images, class_labels, uq_idxs, mask_lab)`。known labels 只通过 `class_labels[mask_lab]` 输入 supervised contrastive loss；unlabelled rows 的 labels 虽仍由 dataset 返回，但这里没有被用于 unlabelled contrastive loss。就训练 loss 这一窄环节而言，仓库代码没有显示直接用 novel class identity 监督表示学习。

但是这个局部观察不能证明整体标签隔离成立：同一训练函数在每个 epoch 结束后对 `test_loader` 收集特征和真实 `label`，按真实类 ID 生成 old/new mask，并将完整 targets 送入 `test_agglo` 计算 ACC。参见固定 commit 下 [`contrastive_meanshift_training.py`](https://github.com/sua-choi/CMS/blob/3ed860eb7e1ed6879706ff6660f64be8641d52ec/methods/contrastive_meanshift_training.py#L113-L148)。

### 2. K 不是由无标签内部指标自动估计

`test_agglo` 对评估集所有 feature 做 Ward linkage，并从不同切割 K 中循环；每个 K 都用 `targets` 和 `mask` 计算聚类指标。变量 `best_acc_k` 在 `old_acc_test` 创新高时保存，因此 `estimated_k` 是以**评估集已知类真值**挑出的 K。它还返回与全体 ground-truth 类别数对应的指标，但那部分主要是报告；K 选择本身已经依赖已知真值。固定 commit 源码：[`cluster_and_log_utils.py`](https://github.com/sua-choi/CMS/blob/3ed860eb7e1ed6879706ff6660f64be8641d52ec/project_utils/cluster_and_log_utils.py#L124-L153)。

### 3. 默认训练使用 test split 逐 epoch 选模型

非 inductive 分支从 `get_datasets(...)` 得到 `test_dataset`，并把它设为 `test_loader_labelled`；随后每个 epoch 在该 loader 上评估，按 `img_agglo_score`（由上一步 known-label ACC 得到的 best score）保存 `model_best.pt`。因此 test images/labels 同时参与每轮的 K 估计和 checkpoint 选择。代码路径：[`contrastive_meanshift_training.py`](https://github.com/sua-choi/CMS/blob/3ed860eb7e1ed6879706ff6660f64be8641d52ec/methods/contrastive_meanshift_training.py#L113-L148) 与 [dataset/loader 设置](https://github.com/sua-choi/CMS/blob/3ed860eb7e1ed6879706ff6660f64be8641d52ec/methods/contrastive_meanshift_training.py#L220-L252)。CIFAR loader 明确用 `train=False` 构造该 dataset，见 [`cifar.py`](https://github.com/sua-choi/CMS/blob/3ed860eb7e1ed6879706ff6660f64be8641d52ec/data/cifar.py#L134-L169)。

Inductive 分支虽将 stopping 使用的 val 与 test 分开，但其 `iterative_meanshift_inductive` 仍在 test loader 中读取并保存 test targets/mask；validation 的 old-class 真值也用于每个 K 的停止选择。该分支不能证明最终 test 标签严格密封；是否在模型选择时读取 test novel labels 和其具体暴露范围仍需要逐数据集继续追踪，不过仅训练默认路径已经足以判定仓库不适合作为本项目合规基线。

### 4. 下游脚本读取 checkpoint 中已经选好的 K

`meanshift_clustering.py` 载入 checkpoint 的 `state_dict['k']` 并赋给 `args.num_clusters`；transductive 路径再将此 K 与已知+未知总类别数 oracle 分支并列运行。该脚本并没有重新提供一个独立于标签的 Auto-K 过程。固定 commit 源码：[`meanshift_clustering.py`](https://github.com/sua-choi/CMS/blob/3ed860eb7e1ed6879706ff6660f64be8641d52ec/methods/meanshift_clustering.py#L33-L116) 与 [checkpoint K 加载](https://github.com/sua-choi/CMS/blob/3ed860eb7e1ed6879706ff6660f64be8641d52ec/methods/meanshift_clustering.py#L295-L316)。

仓库虽然名为 Contrastive Mean Shift，当前可见聚类读出使用 SciPy Ward linkage / `fcluster`。局部 neighbor embedding 的平滑是训练表征机制，不应与最终未知类别数自动估计混为一谈。

## 对本地项目的适配判断

- 真实 unknown labels 要到最后回顾性评价才可揭示。本地中期协议以及已有隔离设计均不允许用它们做逐 epoch checkpoint 选择或估 K。CMS 默认路径直接违反此边界。
- CMS 的 `estimated_k` 不是可复用的 K-free 机制；仅把其保存 K 的代码或 hierarchy cut 移植到本地不会消除标签选择。
- neighbor-smoothed representation 在机制上可独立描述，但本地已有 KNN 特征库/密度诊断、邻域一致性、signed KNN boundary 与 candidate-pool geometry 等实现和实验。不能因 CMS 命名不同再做一次同构 KNN 实验；如未来提出新邻域方法，需先证明它超出现有目标与失败记录。
- 官方 repo 无 LICENSE 文件，也没有 GitHub 检测到的 license metadata。可引用研究思路并独立设计；在许可未澄清前不复制实现代码、权重或数据资产。

## 决策

**CMS 候选 no-go：不移植、不复现、不训练。** 这是方法协议及数据隔离不合格的决定，不代表论文研究结论必然无效；论文结果可按其原始实验条件理解，但不能直接作为本项目受约束实验的合法 baseline 或性能依据。

在已筛过的 CPF、AdaGCD 与 CMS 之间，目前没有一个可直接拿来做本项目确认性 K-free 实验的外部实现：CPF/SimGCD 使用总 K 输出头；AdaGCD 的局部动态 slots 不足以证明 dataset-level K-free、且作者实现/标签协议未核实；CMS 的 K 选择与 checkpoint selection 读取评估标签。故不应以“继续尝试”作为启动新训练的理由。下一步优先回到本地既有 K-free pipeline 和报告边界：若要开展新发现算法，先从中期允许的独立无标签数据来源或候选几何失败模式提出一个与既有实验不重叠的机制假设，再预注册单一主终点与标签隔离合同；否则暂停外部 GCD 移植筛查，不重复造轮子。

## 核验记录

- GitHub repo metadata：default branch `main`，固定 revision `3ed860eb7e1ed6879706ff6660f64be8641d52ec`，GitHub API `license=null`；该 commit tree 无 `LICENSE` 文件。
- 只读取 pinned raw source 与 repository metadata；未 clone、执行、下载模型权重/数据或复制源码。
- 未访问项目本地 CIFAR 数据、历史 test 结果或训练 checkpoint；未创建 split、推理、训练、修改模型代码。
- 参考：[官方仓库](https://github.com/sua-choi/CMS/tree/3ed860eb7e1ed6879706ff6660f64be8641d52ec)、[论文 arXiv:2404.09451](https://arxiv.org/abs/2404.09451)。访问时间：2026-12-07。
