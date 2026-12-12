# CIFAR-100 主线与外部细粒度验证数据选择理由（2026-12-12）

## 方向判断

CIFAR-100 没有被判定为“不适合新类发现”，也没有从项目主线中移除。开题以来的项目材料和中期方案均把 CIFAR-100 作为主要实验平台：它支持 60/40 known/novel 类划分，成本适中，可用于建立分类、未知拒识和新类聚类的统一流程。

需要补充外部数据的原因是现有 CIFAR-100 图像来源已经反复参与方法开发和评价。不同 seed 的类别划分并不构成图像级独立重复：已有 split 审计发现多个 semantic-hard split 的 known 类重叠约 53%–70%；同一测试语料也被反复用于筛选和评价。因此现有 CIFAR 结果仍可用于内部诊断和消融，但不能简单合并或表述为独立确认性证据。

## 为什么考虑 Stanford Dogs

开题以来的材料把 CUB-200-2011 列为主线稳定后的细粒度扩展。CUB 官方归档下载长期不可用后，Stanford Dogs 成为本地可用的备选：官方页面报告 120 犬种、20,580 张图，类别细、近邻类别较多，适合检验不确定性蒸馏和拒识是否能在细粒度新类条件下维持作用。当前 72/48 known/novel 方案沿用项目 60/40 比例，是 draft，不是已冻结协议。

Dogs 不是“再使用 ImageNet 数据”或使用 ImageNet 预训练权重的决定。Stanford 官方页说明 Dogs 图像与标注来自 ImageNet；因此若正式使用，为避免预训练来源重叠，拟议模型应从头训练。官方基线只用 bounding-box 区域，而项目当前流程使用整图；若采用整图，结论应明确写成“项目协议下的细粒度外部验证”，不能与官方 bbox 基线直接比较。

## 使用条件与当前决定

检查了 [Stanford Dogs 官方数据页](https://vision.stanford.edu/aditya86/ImageNetDogs/main.html) 和其 [README](https://vision.stanford.edu/aditya86/ImageNetDogs/README.txt)：页面提供下载链接、数据集描述和引用要求，但未发现明确的图像使用许可条款。尝试访问 [ImageNet 官方下载条款页](https://image-net.org/download.php) 时，连接出现 TLS EOF/HTTP 502，无法核实上游条款。因此不能从“可下载”或“需引用”推断拟议训练已经获准。

当前决策：

- CIFAR-100 继续作为主线开发与内部对照数据；历史 CIFAR 结果按其实际重复使用范围解释。
- Stanford Dogs 仅保留为外部细粒度验证候选；不因此替换 CIFAR 主线。
- Dogs 的正式训练继续等待数据使用条件确认、整图输入方案确认及 manifest 正式冻结。此前已完成的协议与 runner 工作是准备，不是授权或实验结果。

## 来源记录

- Stanford Dogs 数据页面：120 类、20,580 张图，数据由 ImageNet 图像及标注构建，官方实验说明使用 bbox。
- README：列出文件和 split 内容，要求论文引用，但未列出图像许可条款。
- 项目内部来源重叠量化：[`cross_split_source_overlap_audit_20261207.md`](cross_split_source_overlap_audit_20261207.md)。
- 项目候选数据盘点：[`external_dataset_readiness_decision_20261211.md`](external_dataset_readiness_decision_20261211.md)。

本记录只澄清证据资格和数据选择理由，不改变既有 split，不启动训练或推理。
