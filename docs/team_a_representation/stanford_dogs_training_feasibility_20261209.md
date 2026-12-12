# Stanford Dogs 外部验证训练可行性预检（2026-12-09）

## 本阶段目的与结论

在 draft role manifest 生成后，检查代码来源是否仍一致、真实图像管线能否支持拟定的 from-scratch teacher/student 规模，并核对官方数据说明。目的只是判断是否值得继续搭建独立 runner；不是正式 split 注册、方法结果或训练授权。

结论：本机算力足以开展 224 分辨率的小批量研究实现；但正式训练仍有三项前置条件未满足：Stanford Dogs/ImageNet 数据使用条款尚无明确结论；当前 CIFAR teacher/student runner 不支持此 manifest；known/novel 类别分配仍是随机 draft，需先确认与开题及中期中 GCD 评估边界一致。故本阶段不启动正式 teacher/student 训练。

## 可复核检查与结果

- `splits/stanford_dogs/draft_20261209_manifest.json` 中的审计器 SHA-256 与当前 `scripts/audit_stanford_dogs_dataset.py` 相同：`EA8AD3381917E203FE935C12A2F5C63C2FFB35AD20715A4A0A9F95E6B5683EE7`。
- manifest 中的图像视图 SHA-256 与当前 `novel_discovery/stanford_dogs.py` 相同：`05C989AA0773DD8DBA595B6EAD278BFF7A8F713F65AF1FE4D36DBA353F729686`。
- 环境：torch `2.14.0+cu126`，NVIDIA GeForce RTX 4060 Laptop GPU，报告显存 8,188 MiB。
- 训练资源 smoke 使用 manifest 的 known fit 图像、随机初始化 torchvision ResNet18/34、72 类线性分类头、224×224、FP32、SGD；每种骨干 batch 8 预热 1 step 并计时 4 step，batch 32 预热 1 step 并计时 3 step。loss 均为有限值，无 OOM。

| Backbone | Batch | 平均单步 | 图像/秒 | CUDA allocated 峰值 | reserved 峰值 |
|---|---:|---:|---:|---:|---:|
| ResNet18 | 8 | 0.0201 s | 398.2 | 0.328 GB | 0.422 GB |
| ResNet34 | 8 | 0.0333 s | 240.0 | 0.508 GB | 0.635 GB |
| ResNet18 | 32 | 0.0710 s | 450.8 | 0.89 GB | 1.29 GB |
| ResNet34 | 32 | 0.1050 s | 303.5 | 1.27 GB | 1.71 GB |

这些是单一小批量、固定 tensor 的训练步速度，不含图像解码、DataLoader 等待、验证、teacher 生成/读取软目标、保存 checkpoint 或长时间热降频。不可据此外推正式 epoch 时间。当前 32 张 batch 的显存记录显示 ResNet34 尚有空间，但还没有检查更大 batch、KD 双模型共存、CUDA 峰值碎片或长时间稳定性。

另以当前 `StanfordDogsImageView`、224 transform、`num_workers=0` 读取 256 张 known fit 图，耗时 0.804 s（约 318.5 张/秒）。这只覆盖小样本解码/CPU 增强，不包括 GPU 传输；文件可能处于系统缓存中。现有项目 Windows 配置常用 `num_workers=0`，后续 runner 需实际记录 GPU 等待与整 epoch 时间，并比较安全可用的 loader worker 设置。

本 smoke 没有构造 test view、读 test 路径图像或标签，也没有保存权重、训练结果或模型推理结果。选择的 fit 文件来自 known train，不涉及 selection/calibration 样本。

## 数据说明与方法边界

访问 [Stanford Dogs 官方页面](https://vision.stanford.edu/aditya86/ImageNetDogs/) 及该页面链接的 [`README.txt`](https://vision.stanford.edu/aditya86/ImageNetDogs/README.txt)：页面说明数据由 ImageNet 图像及标注构建，并要求发表时引用数据集论文；页面提供下载项，但检查到的页面与 README 未给出清楚、独立的图片再使用许可条款。尝试访问 [ImageNet 官方下载条款页](https://image-net.org/download.php) 时，当前网络环境下 HTTPS 握手失败、HTTP 返回 502，因而没有核实到上游图像的适用条款。因此不能从可下载或 citation 要求推断可以再分发，也不能仅据此断言当前计划的训练使用已获许可。图片继续留在本机，不添加到 Git 或远端。

官方页面的传统基线设置使用 bounding-box 区域进行训练和测试。本项目当前 GCD 输入流程以整图为输入。若 Dogs 作为外部验证，必须在方案中明确选择整图设定，并将结论描述为本项目协议下的外部验证，不与官方 bbox 基线直接比较；若要用 bbox，则需要定义隐藏无标签数据可见的框信息来源，并避免从 novel/test 标注框向训练流程泄露信息。此选择需在 runner 实现前冻结。

本地 CIFAR 参考配置为预训练 ResNet34 teacher / ResNet18 student、64 输入；它不能原样移到 Dogs：ImageNet 来源重叠意味着 Dogs 外部验证应 from-scratch，图像尺度及 transform 也不同。Dogs 需要一个独立 runner；不能因视图可读或 GPU smoke 通过而宣称现有 KD 方案已支持 Dogs。

## 后续拟议顺序与停止门

1. 对照开题及中期的研究问题，确认 Dogs 只承担细粒度外部验证；冻结整图/bbox 方案及 known/novel 划分原则。当前 manifest 的 seed `20261207` 随机 72/48 类划分继续保持 draft。
2. 记录数据条款核实来源与范围。若不能确认允许拟议的学术训练，则不做正式训练、不传播图像或权重；可继续做不依赖 Dogs 内容的 runner 设计和合成验证。
3. 条件满足后，为独立 runner 注册输入/标签隔离协议：teacher 只见 known fit；selection 与 calibration 各自封存；student 的已标注 known 与无标签 pool 按 manifest 构造；训练统计不读取 novel 原标签；safe test 仅在模型、阈值/校准、候选规则与 Auto-K 冻结后评价一次。
4. 用 CIFAR 同期流程中的 CE-only student 与 uncertainty-KD student 作配对对照，保持 split、student 初始化、已标注子集、优化步数及选择规则匹配；teacher 资格要先过 known selection 上的准确率与概率质量门。KD 若没有 CE-relative 的预设收益，不追加 Dogs 参数搜索，也不把单一 split 写成方法普遍改进。
5. 独立 runner 先做小样本 CPU/GPU dry-run、标签/路径审计、断点恢复和耗时估计；再核算全程预算。模型选择只用 known selection，校准只用 calibration；novel/test 标签只参加最后冻结评价。

本阶段不生成正式 split、不启动正式 teacher/student 训练、不提交或推送。此文与实验总记录均为本地修改。
