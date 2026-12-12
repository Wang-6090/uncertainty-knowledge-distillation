# 外部数据与 RCA 前置门盘点（2026-12-11）

## 目的与范围

在准备 K-free RCA 前，判断 Stanford Dogs、CUB 与 CIFAR 哪条路线能否提供尚未污染的 known-only concentration calibration / qualification 角色，以及 sealed discovery 评估。只核对本地文件清单、历史审计文档与实验角色记录；不读取图像或新标签、不训练、不生成 split。

## 盘点结果

| 数据源 | 本地状态 | 角色/使用状态 | 当前可否作 RCA 确认数据 |
|---|---|---|---|
| CIFAR-100 | 训练/测试归档与解压目录在本地 | seeds 2173–2202 等已用于训练、checkpoint selection、校准、方法开发；不同 semantic-hard split 的 known 图像来源池重叠约 53–70%。seed 2202 的校准角色已用于 screen 诊断与 detector threshold。 | 否。可做内部机制 dry-run，不能称独立确认，也不应用它继续挑方法。 |
| Stanford Dogs | 三个官方 tar 均在本地且已解压；images/annotation 各 20,580 项，lists 有 3 项。draft exact-content-safe manifest 也已存在。 | 已知精确重复污染并生成安全子集，但 manifest 仍是 draft；随机 72/48 类划分尚未冻结；图片源自 ImageNet，使用条款未核实，且预训练权重可能重叠；当前没有独立 Dogs teacher/runner。 | 暂不可。数据完整性基本通过，但许可、类别/角色协议、from-scratch teacher 与 sealed label runner 未通过。 |
| CUB-200-2011 | `data/cub200_2011_external/CUB_200_2011.tgz` 约 1.6 MB | 与官方归档预期约 1.1 GB 不符；既有审计标为下载不完整/未通过官方 MD5。没有可验证完整图像集、角色 manifest 或模型输入。 | 否。需先恢复完整官方归档并校验，再做 label isolation 与 source-role 审计。 |

## 对当前工作的判断

1. 现在没有一套可以立刻用于确认 K-free RCA 的数据/模型组合。CIFAR 源可用于工程接口与合成测试，但不应再产生声称独立的性能证据。
2. Stanford Dogs 比 CUB 更接近可行：图像包已齐、精确重复安全子集有方案、GPU 训练步 smoke 可行；但这只是工程/数据门，不能绕过使用条款和 from-scratch teacher 角色预算。继续前至少需要研究者/学校确认课程项目对该数据集本地非商业研究使用的适用条款，保留来源记录且不上传图片。
3. CUB 是更常见的细粒度基准，且与开题后续外部验证描述一致；但当前归档明显不完整。应先检查是否是可续传临时片段，核对当前文件哈希/字节数，再按已记录的官方来源恢复，完成 MD5、tar 成员、图像数、官方 split 与重复内容审计后才纳入候选。不能把小文件当作可用数据。
4. RCA 本身还缺可识别的 concentration target；即使 Dogs/CUB 数据门通过，也必须先完成 known-only evidence/concentration 目标定义和 anchor contamination 预注册。外部数据可检验泛化，不会自动解决方法识别问题。

## 下一步执行边界

当前最有效的只读推进是审计 CUB 当前小文件的实际格式、哈希、是否存在 `.part`/续传残片，并从历史下载记录确认原 URL 与续传安全性；若只是完整性问题且已知官方校验值，则恢复到临时副本、核对 MD5 后再解包。Stanford Dogs 方面整理官方页面/README/ImageNet 条款待核实事项，不解冻 split、不读取 test/novel 图片或标签。若 CUB 不可恢复，继续推进 Dogs 前需要明确使用条款与 from-scratch 方案；否则停留在方法合同和合成测试，不新开实验。

## Stanford Dogs 说明文件与上游条款复核（2026-12-11）

本轮只读访问官方 `README.txt`。该文件列出 images/annotations、`train_list.mat`/`test_list.mat` 与特征文件的内容，并要求发表时按数据集页面引用；全文没有给出图片许可、再分发授权或训练用途条款。随后尝试访问 ImageNet 的 HTTPS download/terms 页面以核对上游条件，但连接在响应传输阶段以 `unexpected EOF` 失败，故不能据此作出许可判断。结论不变：下载可达、文件完整或引用要求均不能替代对来源图片使用条件的确认；在获得项目指导教师或学校的明确确认前，Dogs 只保留为本地、未启用的外部候选，不启动真实 teacher/student 训练，也不上传图片或 manifest。

初始盘点只依据目录项、文件大小和既有文字记录，没有读取 Stanford Dogs 图像/标签，也未连接网络核验许可。下文单独记录的 CUB 检查只读了归档文件头、hash 和 tar member index，不提取图像、不构造数据集。

## CUB 续传片段格式检查（2026-12-11）

检查 CUB 文件头确认其为 gzip/TGZ 前缀；对该归档运行只列目录的 `tar -tzf`，只输出 32 个成员名后以 exit code 1 失败，错误为 `Truncated input file (needed 100864 bytes, only 0 available)`。这些成员仅包含 metadata 和第一类的一小部分图片；不是完整 tar，也不能作为可用数据集。片段 MD5 为 `e1ea9d2c7258c08d6ee489cdffe0f79b`，与官方完整包目标 MD5 `97eceeb196236b17998738112f37df78` 不同（完整长度也只有预期的 0.14%）。未解包或写入任何目录。结论确认：当前文件是可见前缀/中断片段；继续前必须从原官方对象安全续传并最终校验 MD5，不能从该片段直接开始训练。

本阶段没有拿到足够证据证明当前网络对官方对象的 Range 续传比先前更快；CUB 仍是外部候选中的实际卡点。若后续尝试续传，应先复核服务器返回的 `Content-Range` 起始字节恰好为 `1,613,408`，且响应为 206，再让客户端按 Range 追加；下载完成后检查精确字节数和官方 MD5，再解包。若源不支持该 offset 或持续吞吐仍约 14–15 KB/s，应中止大包传输并把来源可用性报告为 unresolved，而非累积多个不匹配镜像片段。

## 官方对象一致性与续传速率复核（2026-12-11）

重新访问 Caltech 当前记录页，确认其重定向至 `65de6-vp158`，公开文件链接仍是 `CUB_200_2011.tgz`。官方对象对 Range 请求返回总长度 `1,150,585,339` bytes。读取 byte ranges `0-15`、本地片段尾部 `1,613,392-1,613,407` 与下一段 `1,613,408-1,613,423`：前两段分别和本地文件头、尾部逐字节相同，第三段以 206 从正确追加偏移返回。因此现有 1,613,408-byte 文件确实是当前官方对象的连续前缀，可以安全恢复，但仍不可用于任何数据加载。

256 KiB Range 速率探测遇到一次服务器重置，未向本地写入数据；随后 64 KiB 请求成功但耗时 27.0 秒，约 `2.37 KiB/s`。在这一速率下，剩余约 1.149 GB 理论上需要约 5.6 天连续传输，且连接重置使该估算偏乐观。因当前任务不需要无边界长下载，停止继续传输。结论从“续传安全性未核验”更新为“续传来源可验证，但当前吞吐不具备实际可用性”。优先级转向等价完整包的可核验来源或 Stanford Dogs 条款核实；任何替代 CUB 文件仍必须完成完整性、上游许可和图像级角色审计。
