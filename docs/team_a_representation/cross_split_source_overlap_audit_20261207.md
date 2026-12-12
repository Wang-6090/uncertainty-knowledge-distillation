# Team A cross-split source overlap audit（2026-12-07）

## 问题与边界

Team A 多份协议把不同 semantic-hard class split 描述为 fresh split/replication。本审计澄清其样本来源是否也互斥。仅读取 seed 2195、2196、2197、2201、2202 的 split JSON `known_classes`，不构造 CIFAR dataset、不读图像/样本标签、不读取 test corpus、不重算任何模型指标。

## 方法

每个 CIFAR-100 fine class 在官方训练集有 500 个图像 ID。两个 split 的 known-class 交集为 `C` 时，它们在 CIFAR-100 train 中共有 `500 × C` 个相同来源图像 ID 可进入各自 known-only 实验。此处比较的是可用图像来源池，不等于已经计算了具体 train/selection/monitor 行交集。

## 已知类与图像来源池交集

| Split pair | 共享 known 类 | 共享 CIFAR-100 train 图像来源 ID | 占每个 split 的 60 个 known 类 |
|---|---:|---:|---:|
| 2195–2196 | 41 | 20,500 | 68.3% |
| 2195–2197 | 37 | 18,500 | 61.7% |
| 2195–2201 | 40 | 20,000 | 66.7% |
| 2195–2202 | 41 | 20,500 | 68.3% |
| 2196–2197 | 34 | 17,000 | 56.7% |
| 2196–2201 | 33 | 16,500 | 55.0% |
| 2196–2202 | 42 | 21,000 | 70.0% |
| 2197–2201 | 40 | 20,000 | 66.7% |
| 2197–2202 | 32 | 16,000 | 53.3% |
| 2201–2202 | 35 | 17,500 | 58.3% |

所有 class split 的已知类列表互不相同，但其图像来源池显著重叠。对 2197/2201/2202，单个 split 内的 450/25/25 per-class train/selection/monitor 仍由隔离 helper 保证互斥；这不意味着不同 seed 之间样本隔离。若两个 seed 都把某类设为 known，具体图像会通过各自 permutation 重新分配角色。举例说，在随机独立划分这一近似下，2197 与 2202 的 32 个共同 known 类会带来约 `32 × 25 × 450 / 500 = 720` 个“某一方 monitor 图像在另一方 train 中”的跨角色重叠期望。此数是理论期望而非实际逐图交集；实际行级交集本次未计算。

## 解释与后续约束

- 以上不破坏各单次实验内部的 train/selection/monitor 隔离，也不自动使单次配对比较失效。
- 多个 seed 应描述为**重新抽取 class partition 与角色划分的重复 screen**，不能当作互相独立的图像样本 replication 或用普通独立样本思路合并误差条。
- 这些结果仍有价值，可说明同一 CIFAR-100 source universe 下，对 class partition / seed 的敏感性；其证据范围不等于新的外部数据复现。
- 2202 另有 CIFAR-100 官方 test corpus 被历史项目触及的限制；本审计没有访问该 corpus。
- 未来若要声称样本独立的确认性复现，需要图像 ID 级 disjoint 的 source partition，或独立外部数据集/数据收集。CIFAR-100 train 每类只有 500 张，在保留当前 450 train + 50 held-out 预算时，无法为多个相同 known 类实验分配多套互斥完整角色；不得通过仅换 seed 就把实验称为独立样本复现。

## 当前工作区可见来源盘点

只看目录和文件名/大小（不加载权重）：项目 `data/` 下有 CIFAR-10 与 CIFAR-100；没有已放入项目目录的第二个图像数据集。项目 `.torch_cache/hub/checkpoints/` 下可见 torchvision 的 MobileNetV3-small、ResNet-18、ResNet-34、ResNet-50 ImageNet 权重；ResNet-50 与 DINOv1 teacher 屏幕已在既有记录中审过，不能把这些已筛候选当新输入再重跑。此盘点不覆盖项目外任意路径或联网可获取的数据，只说明当前 workspace 没有一个已审查且未触碰的第二数据源/teacher artifact。

## 可复核方式

审计文件：

- `splits/semantic_hard/seed2195/cifar100_60_40_semantic_hard.json`
- `splits/semantic_hard/seed2196/cifar100_60_40_semantic_hard.json`
- `splits/semantic_hard/seed2197/cifar100_60_40_semantic_hard.json`
- `splits/semantic_hard/seed2201/cifar100_60_40_semantic_hard.json`
- `splits/semantic_hard/seed2202/cifar100_60_40_semantic_hard.json`

只需读取每个文件中的 `known_classes`，逐 pair 求 set intersection 并乘 500。未读取 `data/cifar-100-python/train`，未访问样本图像/标签或 test 文件，未加载 checkpoint、推理、训练、建 split、提交或推送。
