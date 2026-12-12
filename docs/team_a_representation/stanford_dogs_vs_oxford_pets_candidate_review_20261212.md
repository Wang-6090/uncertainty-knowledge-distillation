# Stanford Dogs 与 Oxford-IIIT Pet 外部候选对照（2026-12-12）

## 问题

Stanford Dogs 与 ImageNet 来源相关，且 Stanford 页面/README 未列明图像许可。为判断是否有更可行的细粒度外部候选，本阶段只核对 Oxford-IIIT Pet 官方页面和下载端点；没有下载数据或启动训练。

## 官方来源核验

- [Stanford Dogs 官方页](https://vision.stanford.edu/aditya86/ImageNetDogs/main.html)说明数据由 ImageNet 图像及标注构建，共 120 犬种、20,580 张；官方基线只使用 bounding-box 区域。其 [README](https://vision.stanford.edu/aditya86/ImageNetDogs/README.txt)列出文件和引用要求，但没有看到明确图像许可条款。ImageNet 官方下载条款页在本环境访问仍遇到 TLS EOF/HTTP 502。
- [Oxford-IIIT Pet 官方页](https://www.robots.ox.ac.uk/~vgg/data/pets/)说明数据有 37 类、约 200 张/类，含品种标签、头部 ROI 和像素级 trimap。该页写明数据集按 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)提供研究/商业下载，同时明确图片版权仍归原始图片所有者。
- Oxford 官方 HTTP 归档端点 HEAD 检查成功：`images.tar.gz` 为 `791,918,971` bytes，`annotations.tar.gz` 为 `19,173,078` bytes。只做 HEAD，没有下载或落盘。

## 与项目协议的适配

| 维度 | Stanford Dogs | Oxford-IIIT Pet |
|---|---|---|
| 细粒度类别 | 120 个犬种，任务纯度高 | 37 个宠物品种，含猫/狗两个物种 |
| 图像量 | 20,580 | 约 7,349 |
| 当前数据状态 | 本机已有 | 尚未下载 |
| 来源重叠 | 官方明确来自 ImageNet；预训练需回避 | 官方页未将其描述为 ImageNet 子集，但没有证明不存在 ImageNet 重复 |
| 使用条件 | 页面未给出明确图像许可，ImageNet 条款未核实 | 数据集页面给出 CC BY-SA 4.0，同时保留原图版权 |
| 方法风险 | 官方基线用 bbox；本项目整图协议需明确区分 | 37 类规模较小；猫/狗物种差异可能让新类聚类过于容易 |

Oxford 若直接按类别做约 60/40 划分，应额外做 species-stratified known/novel split，避免 novel 侧几乎由一种物种主导。若只选 25 个犬种，则任务更接近 Stanford Dogs，但 novel 类数会进一步减少。无论哪种划法，都需保持类别标签只用于最终评价，并审计图像级重复和跨角色重叠。

## 建议

Dogs 仍是类别规模和纯犬种细粒度设定更贴题的候选；Oxford-IIIT Pet 的公开条款说明更清楚，但规模小、类别含物种层级差异，且原图版权归属仍在图像所有者。现阶段不把 Oxford 自动替换为 Dogs，也不把两者称为已获准数据。若外部验证必须尽快推进，Oxford 可以作为“条款较清晰、但需核对 CC BY-SA 和原图权利”的备选；若需要更强的全犬种细粒度规模，Dogs 需先由指导教师/学校确认使用条件。

本阶段只做官方网页与 HEAD 元数据核验；未下载、训练、推理或建立 split。
