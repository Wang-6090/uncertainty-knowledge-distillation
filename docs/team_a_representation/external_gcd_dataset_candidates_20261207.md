# 细粒度新类发现外部数据集候选初筛（2026-12-07）

## 研究范围

开题报告将 CIFAR-100 与 CUB-200-2011 列为标准数据集；中期报告明确当前以 CIFAR-100 为主要实验，后续再扩展其他数据集。因此 CUB 不是主线的硬性依赖。替代数据应支持类别级 known/novel 划分、已知类别教师训练、novel 类标签封存、候选筛选与聚类的最终回顾性评价；每类应有足量、可追溯且跨角色不重复的图像，并有可靠来源、清晰使用条件及官方/可复核的样本清单。

## 候选

| 候选 | 官方体量/类别 | 官方文件与当前可访问性 | 对本项目的适配判断 |
|---|---|---|---|
| Stanford Dogs | 120 犬种、20,580 张图；图像 tar 精确长度 793,579,520 bytes，lists tar 481,280 bytes | <https://vision.stanford.edu/aditya86/ImageNetDogs/main.html>；图片和含 train/test split 的列表均可访问，Range 返回 206。官方页面称图片及标注来源于 ImageNet。 | **首选候选**。细粒度类别、类别数和样本量适合建立 known/novel 任务；图像归档比 CUB 官方 TGZ 小，官方 split 可供无泄漏检查。应训练 from scratch，避免 ImageNet 预训练可能带来的来源重叠；正式使用前确认图片许可/使用条件。GitHub loader <https://github.com/lvyilin/pytorch-fgvc-dataset> 支持该数据集，但数据仍来自 Stanford 官方源。 |
| Oxford 102 Flowers | 102 类、8,189 张；图片 344,862,509 bytes，另有 labels 与 split 文件 | <https://www.robots.ox.ac.uk/~vgg/data/flowers/102/>；图片、标签与 split 当前可访问。 | 体量最小且细粒度，但每类仅 40–258 张；官方 train/validation 数量较少。若用自定义 known/novel 划分需预先固定新协议，教师样本量与稳定性弱于 Dogs，不作为首选。 |
| FGVC-Aircraft | 102 个机型变体、10,200 张；完整包 2,753,340,328 bytes | <https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/>；官方数据、标注和评测包可访问。官方页面限制非商业研究使用。 | 学术基准匹配度高，类均衡、含层级机型标签和官方划分；但体量最大，当前短时吞吐估算下载约 7 小时，优先级低于 Dogs。 |
| Stanford Cars | 196 类 | 已查旧 Stanford AI 官方 train/test URL 当前返回 404。 | 不作为当前首选，除非能找到可核验的官方新入口或可信镜像。 |

## 访问测速（仅短 Range，不代表持续速度）

- Stanford Dogs：对官方图片 tar 并发发出 4 个各 128 KiB 的 Range 请求，合计 512 KiB，短时聚合速率约 `0.080 MiB/s`，按此估算约 2.6 小时完成图片包。
- Oxford Flowers：同样短测约 `0.052 MiB/s`，估算约 1.8 小时。
- FGVC-Aircraft：同样短测约 `0.103 MiB/s`，但归档约 2.75 GB，估算约 7 小时。
- 以上估算受线路波动影响，不是下载保证。初筛阶段没有启动完整下载或训练；用户随后从 Stanford 官方页获取 Stanford Dogs 文件，详见下节。

## 本地数据到位核验（2026-12-07）

用户下载并放置在 `D:\\dachuang\\stanford_dogs_dataset`。只读核验结果：

- `images.tar` 为 `793,579,520` bytes，`lists.tar` 为 `481,280` bytes，`annotation.tar` 为 `21,852,160` bytes；与官方页所报体量吻合。没有发现未完成的 `.crdownload` 文件。`train_data.mat`、`test_data.mat` 未下载，且本实验不需要这些预计算特征。
- `tar -tf` 对 `images.tar`、`lists.tar` 均成功（退出码 0）；图片目录下有 120 个类别目录、20,580 张 JPG，逐类图像数为 148–252。
- MAT 清单核验：`file_list.mat` 有 20,580 项；官方 `train_list.mat` 有 12,000 项，`test_list.mat` 有 8,580 项；两 split 各自唯一、彼此交集为 0、并集等于全量文件清单，120 类均覆盖，所有清单路径均能在图像目录找到。
- 官方页面没有给出本次核验可用的归档哈希，因此文件长度、tar 可读性与清单一致性通过，不等于对每个字节作官方校验。未把预计算特征用于任何环节；未开始新类训练或推理。

## 建议与下一门

优先把 **Stanford Dogs** 作为 CIFAR-100 之外的细粒度外部验证候选。基础目录和清单核验已完成；SHA-256 审计发现官方 train/test 路径互斥但有 37 组 exact-image 内容重合（14 组跨犬种标签），因此不能直接把原始官方 test 当成完全隔离终评。已生成 exact-content-safe draft manifest，过滤后的 train/test 为 11,931/8,523 张，并记录 known/novel 类别、known fit/selection/calibration 及 student labeled/hidden-pool 路径角色。正式使用前仍需确认 Stanford/ImageNet 使用条件；因图像来自 ImageNet，模型需 from-scratch。现有 strict A-line teacher/student runner 只支持 CIFAR-100，Dogs 需要独立 runner 和完整 batch/显存预检。Novel 标签必须保持 sealed，test 标签仅在 checkpoint、校准、候选与 Auto-K 规则冻结后揭示。

这是数据可行性初筛，不构成实验结果，也不改变中期材料中 CIFAR-100 为主线的定位。现有 strict known-only runner 仍是 CIFAR-100 专用，Dogs 需要单独的数据协议/runner 和测试，不能把通用 ImageFolder 可读取误称为同协议实验已就绪。
