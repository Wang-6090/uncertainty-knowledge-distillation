# Stanford Dogs 数据完整性与标签隔离 dry-run（2026-12-07）

## 目标与边界

确认用户下载的 Stanford Dogs 数据能够安全映射到项目的外部细粒度 GCD 候选协议，并先检查类别划分与 novel 标签屏蔽是否可实现。本阶段只做只读数据审计和纯函数级角色构造；不训练、不推理、不改动数据、不把 Dogs 结果与 CIFAR-100 混报。

## 核验结果

运行 `scripts/audit_stanford_dogs_dataset.py` 对 `D:\\dachuang\\stanford_dogs_dataset` 完整审计：

- 120 个图像类别目录与 120 个标注类别目录一一对应。
- `file_list.mat` 为 20,580 项；官方 `train_list.mat` 为 12,000 项；`test_list.mat` 为 8,580 项。路径唯一、train/test 互斥、并集等于全量清单。
- 全量 20,580 张 JPG 均存在且 Pillow `verify()` 可读；全部对应标注文件存在。MAT 中的 1-based 标签与官方 synset 目录名一致。
- 官方 train 每类恰好 100 张；test 每类 48–152 张。
- 运行中注意到此下载版本解压出的标注文件名没有 `.xml` 扩展名；审计器已按实际结构映射，不重命名任何文件。

机器报告保存在 gitignored 的 `analysis/stanford_dogs_dataset_audit_20261207.json`。类别列表 digest 为 `E47372C57D3C3B8CA0039F4A9990868521D5BB0BC4FAA54BD2386451DDF45BA0`。

## 仅供协议讨论的候选类别划分

为了与本项目当前 CIFAR-100 的 60/40 类别比例一致，审计脚本以 seed `20261207` 从 120 类生成 72 known / 48 novel 的可重复候选划分。该划分当前标记为 **draft**，尚未作为正式训练 split 冻结，也没有被任何模型或训练代码读取。

对官方 train 清单构造的只读视图包含 7,200 条 known 类记录（标签重映射为连续 known ID）和 4,800 条 novel 类记录（`known_target=None`，不暴露原始类别标签）。本次没有构造 official test Dataset 或读取 test 标签用于任何决策。要形成完整 GCD 协议，还需要确定 teacher/student 的 known-only 选择与校准角色，并确保 test 标签只在模型、检测器、候选池与 Auto-K 冻结后进入最终评价。

## 使用条件和预训练重叠

Stanford 官方页面说明图像/标注来自 ImageNet，但当前页面未给出明确、独立的 Stanford Dogs 图片许可条款。本次没有据此推断可再分发或可用于任何商业场景；正式实验前需核实 Stanford 页面及 ImageNet 使用条款，至少将数据保留在本地且不上传仓库/远端。由于可能存在 ImageNet 预训练图像重叠，外部验证若获准开展，应避免使用 ImageNet 预训练权重，并明确从头训练的算力/分辨率预算；否则结果会有来源重叠风险。

Stanford Dogs 的官方类别 train/test split 是原数据发布协议，不等于项目的 known/novel split，也不自动确保同一原始图像/近重复图不会跨角色；如之后启用正式实验，需要独立审计来源 ID 与重复图像，再固定类划分和样本角色。

## 精确内容重复审计与安全子集

补充 SHA-256 精确内容审计发现：官方清单的文件名路径虽然互斥，但图像内容并不完全独立。官方 train 内有 40 条额外的完全相同内容副本，test 内有 12 条；train/test 间有 37 组精确内容重合，其中 14 组的相同内容被放在不同犬种目录；候选 72/48 类划分中有 8 组跨 known/novel。故不能直接将官方 test 当成与训练内容完全隔离的终测集。

审计器新增保守 `exact_content_safe_partition`：任何跨犬种标签的同内容组在该侧整体移除；同一犬种内部副本只保留路径排序后的一个；test 侧移除所有与原官方 train 有内容重复的条目。真实数据经该规则保留 11,931 条训练图和 8,523 条测试图，并断言两侧精确内容 hash 的交集为零。该规则只能排除 byte-identical 文件，不能排除裁剪、压缩或视觉近重复；其产物仍是 draft 协议而非正式实验 split。

## 独立数据视图原型与验证

新增 `novel_discovery/stanford_dogs.py` 中的 `StanfordDogsImageView`，作为与 CIFAR runner 隔离的图像视图适配器：

- `hidden`：返回图像本身，不返回 target、breed 字段或全局标签映射；可用于候选无标签读取。
- `known_train`：只构造官方 train list 中显式 known 类图像，并返回连续 known ID。
- `evaluation`：仅允许读取官方 test list，是唯一暴露 120 类全局评价标签的模式。

该 adapter 还不是训练 runner；它没有选样本比例、teacher 的 train/selection/calibration 角色、student 的 known/unlabeled 联合训练调度、检测器或 Auto-K 配置。隐藏视图内部仍需保存文件相对路径以打开图片，但调用者每条样本只收到图像，不接收路径/类别/标签字段。

验证结果：

- `python -m pytest tests/test_stanford_dogs_dataset_audit.py tests/test_stanford_dogs_image_view.py -q`：`15 passed`。
- 两个新模块 `py_compile` 通过；`git diff --check` 通过（仅既有 LF→CRLF 提示）。
- synthetic fixture 覆盖 hidden view 不返回标签、known-only 过滤及连续 ID、evaluation 限定为官方 test、known_train 不可读 test 标签。

仍需在许可、重复图像审计和 teacher/student 数据角色协议完成后，才可接训练 runner；当前不启动训练。

## 可复现的 draft role manifest（2026-12-09）

`splits/stanford_dogs/draft_20261209_manifest.json` 已按固定 seed `20261207` 保存逐条 safe 路径、known/novel 类别表、known 连续标签映射、官方 MAT 清单 SHA-256、审计脚本和 image-view 源码 SHA-256，以及各角色路径 SHA-256。该 manifest 标记 `draft; no training authorized`，不代表训练批准或实验结果。

在精确内容清洗后的 known train 图像中，按类别分层切分 80/10/10：fit 5,732 行（每类 76–80）、checkpoint selection 720 行（每类 10）、calibration 720 行（每类 10）。再将 fit pool 每类近似对半，得到 student known-labeled 2,858 行（每类 38–40）；剩余 known-unlabeled 2,874 行与 novel-unlabeled 4,759 行合并成仅含路径的 hidden pool 7,633 行。最终安全评价只记录 8,523 个 test 路径，不预存目标标签；只有 checkpoint、校准、候选筛选与 Auto-K 均冻结后才可显式读取评价标签。

manifest 级断言覆盖三种 known 角色两两互斥、角色完整覆盖 safe known-train、student labeled/hidden-unlabeled 互斥且覆盖允许的训练池、selection/calibration 不进入 student training、novel 类只在 hidden pool 出现、safe train/test 路径不重叠。`StanfordDogsImageView(paths=...)` 现在要求显式路径属于对应官方 MAT split 的子集，避免默默读取未经清洗的全量官方列表。

本机 torch `2.14.0+cu126`，GPU 为 RTX 4060 Laptop 8 GB。真实图片 adapter smoke 已各读取一张 known-labeled 与 hidden-unlabeled RGB 图；视图行数分别为 2,858 与 7,633，hidden 调用者只收到图像。项目当前 strict `known-only` teacher/student runner 在 `train.py` 中限制为 CIFAR-100；Dogs 尚未接入，需要独立 runner，不能把通用 ImageFolder 可读当成算法已支持。Stanford 页面 README 要求发表时引用，但未给明确数据许可；正式 Dogs 训练/发布前需核实 Stanford/ImageNet 使用条款。因数据源自 ImageNet，若许可门通过，实验应从头初始化。当前仅完成图片 decode smoke，尚未测完整训练 batch 的吞吐/显存。

专项测试 `18 passed`，py_compile 与 `git diff --check` 通过。未训练、未推理、未读取 safe test 标签；不提交/推送，以免将本地数据或当前大量未提交改动整体上传。
