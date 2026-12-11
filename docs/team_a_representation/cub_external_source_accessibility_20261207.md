# CUB-200-2011 外部来源与本地适配审计（2026-12-07）

## 目的

为解决 CIFAR-100 不同 seed 仍共享原始图像来源的问题，核验一个与开题/中期材料中细粒度新类发现方向相符的外部候选数据集，并判断现有 loader 是否能直接承接。此项是数据可行性审计，不是方法效果实验。

## 来源核验和获取结果

- Caltech 官方数据集页：<https://www.vision.caltech.edu/datasets/cub_200_2011/>。
- 官方数据记录：<https://data.caltech.edu/records/20098>，文件链接解析为 `CUB_200_2011.tgz`。
- DOI：`10.22002/D1.20098`。记录的归档大小约 1.15 GB（Range 响应给出精确长度 `1,150,585,339` bytes）。
- 用单字节 HTTP Range GET 得到 `206 Partial Content`，并确认 `Content-Range: bytes 0-0/1150585339`；说明官方文件地址可访问。普通 HEAD 曾被对象存储拒绝，不能据此判定文件不存在。
- 实际下载约 50 秒后吞吐仅约 14–15 KB/s，累计约 0.8 MB，估算整包需要约 22 小时以上。因此中止完整下载，没有解包或读入图像。中断续传片段仍保留在 `.gitignore` 覆盖的 `data/cub200_2011_external/CUB_200_2011.tgz`（当前仅 835,584 bytes，**不是可用归档**）；若稍后需要重试，可对同一目标用 curl 续传并在完整后校验官方 MD5。不得将此片段当作已下载数据集。
- 查询到的两个 Hugging Face 候选只有说明文档/极短 README，没有发现可核验的原始数据文件；未采用第三方重打包镜像。没有发现比官方包更可信且可验证的完整来源。
- 用官方 MD5 字符串做公开网页检索，没有提取到可验证的镜像结果；这不证明镜像不存在，只是不足以替代官方源。
- 后续扩展检索发现 Hugging Face 仓库 `Mobulan/CUB-200-2011` 有单一 ZIP 文件 `CUB_200_2011.zip`，大小 `1,151,899,323` bytes；HF LFS 元数据公布 SHA-256 `8d84e15aa53c759c5a1bfab7e033477e90b6f1fed969ddffea865aa71a9e0f8e`（需在下载后实算比对）。HTTP Range 返回 206，文件末端 ZIP 目录片段能看到 `CUB_200_2011/train_test_split.txt`。这提示它很可能包含官方包结构，但仓库 README 只有 24 字节、`license: mit` 是仓库提交者声明而非 Caltech 授权证明；尚未完成解包核验，也不能声称它与官方 TGZ 字节等价或已验证完整。
- 另测得 `KAKIZHOU/CUB-200` 的 `images.zip` 为 `1,134,778,917` bytes；README 标注 train/test 为 8,855/2,933，与 CUB 官方 5,994/5,794 图像划分不同，故不用于本项目需要的官方 split 对照。HF Parquet 候选同样是重打包数据；不能凭仓库声称的 MIT 许可覆盖原始图像。
- 速度小测：同一网络环境下，对 Mobulan ZIP 并发发出 4 个各 128 KiB 的 Range 请求，合计 512 KiB、最慢请求约 4.57 秒，短时聚合速率约 `0.109 MiB/s`；此前官方源单连接约 `14–15 KiB/s`。这说明并行 Range 值得尝试，理论下载时间可从约 22 小时降至约 3 小时，但该估算仅来自半 MiB 短测，不代表持续吞吐保证。未启动大文件下载。HF 直链会重定向到 Xet/CDN，普通 HEAD 可得总大小，实际续传/分段下载需用支持 HTTP Range 的客户端。
- GitHub 检索发现完整目录仓库 [`shreyanavale/CUB_200_2011`](https://github.com/shreyanavale/CUB_200_2011)。GitHub API 的非截断 tree 显示 11,801 个文件，其中 `images/` 下恰有 11,788 张 JPG、200 个类别目录，图像原始字节合计 `1,150,650,529`；同时包含根目录 `images.txt`、`image_class_labels.txt`、`train_test_split.txt`、`classes.txt`、`bounding_boxes.txt`，README 声明官方 CUB 样式的目录和 metadata。文件名/计数结构与完整 CUB-200-2011 高度吻合，是目前 GitHub 上最佳候选。仓库没有 LICENSE，亦无 release；这只验证其树结构，不等于 Caltech 授权或对每一张图的独立字节校验。
- 另一个 GitHub 仓库 [`cyizhuo/CUB_200_2011_dataset`](https://github.com/cyizhuo/CUB_200_2011_dataset) 有 11,788 张 JPG，但只按 `test/<class_...>`、`train/<class_...>` 存图片，未见官方 metadata，README 指向 Kaggle/Baidu 来源；缺少可复核的 image-ID 映射，不作为严格确认性外部评估的首选。`BassyKuo/CUB200-2011` README 要求用户先从 Caltech 官方下载再运行 80×80 center-crop，不是镜像；其他命中主要是代码/loader。
- GitHub raw 上对 4 张大图各做 128 KiB 并发 Range 测试，聚合约 `0.066 MiB/s`，低于同环境 HF Mobulan ZIP 的短测 `0.109 MiB/s`；不是持续吞吐保证，但现有证据**不能支持 GitHub 更快**。GitHub codeload 的 HEAD 不暴露长度，Range 小测未及时返回，因此未把整份 ZIP 归档列为推荐路线。若用户偏好 GitHub，`shreyanavale` 可通过 `git clone --filter=blob:none --depth 1 --sparse` 后只 checkout `images` 和所需 manifests，避免拉取不需要的 annotations；此下载速度未实测。
- 按“更常用平台”扩展检索 Kaggle：`veeralakrishna/200-bird-species-with-11788-images` 有 `22,539` 次下载，文件清单为 `CUB_200_2011.tgz`（`1,150,585,339` bytes）和额外 `segmentations.tgz`（`39,272,883` bytes）；前者与 Caltech 官方归档长度精确一致，是目前平台成熟度与官方文件匹配度兼顾较好的候选，但还没有下载或实算 MD5，不能据长度证明字节相同。该 Kaggle 页面标注 `CC0`，这是上传者填报，不能覆盖 Caltech 对原始 CUB 图片的非商业研究/教育限制。另一个 Kaggle `xiaojiu1414/cub-200-2011` 也只含同名、同精确长度 TGZ，但下载量 `883`、许可 `Unknown`。Kaggle 下载可能需账户/API 凭据，本环境未取得登录态，也未测试其下载速度。
- 进一步筛 GitHub 高星项目：[`lvyilin/pytorch-fgvc-dataset`](https://github.com/lvyilin/pytorch-fgvc-dataset) 有 162 stars / 24 forks，是较常用的 FGVC loader，代码提供 Google Drive 文件 ID，并内置与官方相同的 TGZ MD5 `97eceeb196236b17998738112f37df78`；但它本身不托管大文件。对该 Drive ID 直接做公开页面/下载 Range 请求均返回 404（可能是该执行环境的访问限制或链接已不可用），所以没有验证它当前可下载。[`TDeVries/cub2011_dataset`](https://github.com/TDeVries/cub2011_dataset) 有 57 stars / 16 forks，但只有 loader 代码；[`ecm200/caltech_birds`](https://github.com/ecm200/caltech_birds) 有 48 stars / 11 forks，README 是教程项目，同样没有原始数据。结论：目前找到了常用、带官方 MD5 检查的 GitHub 获取入口，但没有找到一个既高关注度又直接托管全量 CUB 原包、且已验证可访问的 GitHub 镜像。
- Caltech 官方说明图像限非商业研究/教育用途，并警告 CUB 与 ImageNet 图像存在重叠。故可作为本项目非商业研究的独立图像来源候选，但不能直接用 ImageNet 预训练权重作“干净外部测试”结论；跨数据集首轮应禁用预训练，或先另行证明权重没有相关重叠。

本机 D: 盘下载前约有 219 GB 可用空间，容量足够；当前阻碍是官方端点吞吐，而非磁盘空间。数据目录受根 `.gitignore` 的 `data/` 规则忽略，不会被 Git 纳入。

## 与当前实现的适配结论

1. `OpenSetImageFolder` 已按类别目录名称映射 known/unknown 标签，不依赖目录排序后的整数标签；`build_data_bundle(dataset="imagefolder")` 也已支持 class-name split。
2. 现有 ImageFolder bundle 要求 `root/train/<class>/...` 与 `root/test/<class>/...` 分离，以防同一图像进入训练与测试。CUB 官方压缩包不是这种结构：它提供 `images/<class>/...`、`images.txt`、`image_class_labels.txt` 和 `train_test_split.txt`。需要一个可复核的准备步骤，把官方 per-image split 映射到 train/test 目录（优先硬链接或清单式 adapter，避免重复复制约 1.15 GB 图像）；不能直接把 `images/` 当 root，否则会触发数据角色不符合或测试/训练泄漏风险。
3. 普通 `train_teacher`、`train_student` 和 `discover` CLI 的 dataset choices 包含 `imagefolder`；但严格 known-only 的 `--known-only-teacher-data` 与 `--known-only-student-data` 及当前 A 线注册 runner 是 CIFAR-100 专用。因此 CUB 不能复用 CIFAR runner 声称“同协议复现”，需单独注册外部数据协议/runner，显式记录 200 类 known/novel 划分、原始图像 ID、角色哈希、transform、预训练策略与 selection/monitor 边界。
4. 官方 CUB train/test 是**图像级**划分、同一类别会同时出现在两部分；这对类别级 GCD（known/novel 由类别列表决定）可形成 train 与测试图像互斥，但不同于“新类别只在 test 出现”的 closed-set split。实验应在 CUB 官方 train 图像中建立 known-label train、known-only selection/monitor 与 novel unlabeled pool；只在冻结模型/方案后使用官方 test 图像作一次性评估。类别标签不得参与 novel pool 训练、调参或候选筛选。

## 额外发现：训练期 discovery 标签诊断越界

沿训练数据流继续审计发现，`OpenSetImageFolder` 的 batch 包含 `raw_label` 和 `is_known`；原 `train_one_epoch_student` 虽不把这两项传入 loss/optimizer，却在每轮返回 `feature_candidate_unknown_recall`、按 novel raw label 分组的召回等指标。这些统计会写进训练 history，研究者可据此在模型冻结前看到未知类反馈，因此不能满足严格 sealed-label 约束。

已作窄修复：默认 `train_student` 用 `TwoViewDataset(include_metadata=False)` 构造 discovery loader，因此 trainer 收到的 batch 只有两个图像视图；标签诊断字段写为 JSON `null`。新增显式 `--allow-discovery-label-diagnostics` 才恢复 metadata，并在帮助中警告其违反 sealed-label。没有改 loss、候选 mask、优化器或模型更新规则。

对本地近阶段 A 线历史做有限的回溯筛查：枚举 `runs/team_a*/**/train_student_config.json`，筛出 20 个至少一个 `alpha_discovery* > 0` 且有训练 history 的配置，检查每 epoch 的 known/unknown candidate metrics 和 novel per-class summary。20/20 没有非零标签派生指标，也没有非空 raw-label 类别汇总；因此当前未发现这些历史 run 通过该训练统计实际暴露有效 novel-label 信号。此结论只覆盖本机匹配到的 20 份训练 history，不证明所有旧 run/其他机器均未看过标签。将来如发现非零值或人工查看过这些字段，应把相应 run 视为用过探索性标签反馈，并从确认性指标中排除，而不是改写历史数值。

## 审计验证

- 运行 `python -m pytest tests/test_core_behaviors.py -k imagefolder -q`：`2 passed, 336 deselected`。覆盖按名字映射 known/unknown 类及要求 train/test 分离的通用行为；没有 CUB 图像可供端到端加载验证。
- 检查 teacher/student CLI 帮助：`imagefolder` 可选，但两个 known-only 开关的帮助文本明确限定 CIFAR；与上述适配边界一致。
- 新增标签隔离纯函数/CLI 测试；`python -m py_compile novel_discovery/pipeline.py novel_discovery/data.py train.py tests/test_discovery_label_isolation.py` 通过。核心套件 `tests/test_core_behaviors.py tests/test_classification_view_consistency.py tests/test_discovery_label_isolation.py`：`349 passed`，1 条既有 tensor-to-scalar warning。`git diff --check` 通过。
- 未读取现有 CIFAR 图像/标签、checkpoint 或 monitor；未创建 split、训练、推理、提交或推送。CUB 仍未完整下载。

## 决策与下一步

CUB 是方向相符且实现可行的外部候选，现阶段**通过来源/协议可行性初筛，未通过可运行数据准备门**：完整数据尚未取得，不能启动实验。若优先选较常用平台，可以尝试 Kaggle `veeralakrishna/200-bird-species-with-11788-images` 的单个 `CUB_200_2011.tgz`，下载后必须先与官方 MD5 `97eceeb196236b17998738112f37df78` 比较；匹配时才可视为与官方归档字节相同。不得因 Kaggle 页的 CC0 标签推断上游原图已转为 CC0。若该来源下载慢/无法使用 Kaggle，则 HF Mobulan ZIP 的并发 Range 短测较快，但其校验只证明文件等于该 HF 提交对象，不证明等同官方 TGZ。GitHub `shreyanavale/CUB_200_2011` 是有完整 manifest 的备选，但 stars/forks 少且未实测下载速度，不作为优先来源。若要求官方来源和正式引用/合规链路，则官方 TGZ 仍最干净。不得将“镜像能下载”误报为“已验证数据可用于实验”。

后续先尝试对官方包续传（现有文件片段可续传），完整后校验记录给出的 MD5，审查 tar 成员路径与图像/metadata 数量，再解包并验证官方 `train_test_split.txt` 的图像级不交集、200 类覆盖、每类 train/test 计数及所有路径存在。只有这些检查通过，才写入 CUB 专用 split 和 runner；先 dry-run 标签隔离/角色哈希，再预注册小规模 known-only teacher/CE/KD 对照。若官方源仍极慢，先报告吞吐并讨论网络条件，不以不明镜像替换。
