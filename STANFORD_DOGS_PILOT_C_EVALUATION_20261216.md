# Stanford Dogs Pilot-C 单次封存评估记录（2026-12-16）

## 目的和运行身份

按负责人 2026-12-16「现在先做评估吧」的指令，评估已冻结的 CE、standard-KD、
head uncertainty-KD、MC epistemic-KD。研究问题是：共享同一个 known-only 温度校准
teacher 时，不确定性加权蒸馏能否改善未知检测和后续新类发现。

- 分支：`codex/wxy-3407-audit`；执行时 HEAD `a24d655`。已有未提交修改为上一阶段
  `docs/group_progress.md` 的训练完成记录；本次未更改训练配方或冻结评估代码。
- 协议：`dogs-four-arm-v1-pilot-c-tempcal`；seed `20261208`；teacher 30 epochs；
  四个 student 各 20 epochs；`T_cal=3.185532294547345`。
- 运行根目录：`runs/dogs_pilot_c_design_v5_20261214`。
- manifest SHA-256：`233b97a9a7a755fe5c129b0d059269e29f17eda5563a7d58b7452d53ef00d809`。
- Teacher SHA-256：`d0b9a9f7d632e69f5220965934cae3aa456dedc4157db1d3911b0758e3d95322`。
- 入口读取既有 `freeze_record.json`，校验四臂 checkpoint、recipe、teacher、温度、manifest
  和 evaluator 模块绑定后执行 `--release`，正常退出，生成四臂报告和总表。
- 原始报告：运行根目录下 `final_evaluation/sealed_summary.json`；原始执行日志：
  `final_evaluation_release_20261216.log`。上述文件保留，不覆盖或重选。

## 冻结评估口径

在 720 张独立 known calibration 图上拟合 95% known coverage 的 split-conformal
阈值，分数为 `1-max_softmax`。每臂 calibration 经验覆盖均为 95.14%。
官方 final/test 共 8,523 张，其中 known 5,091 张、unknown 3,432 张。

候选池为超过阈值的全部拒识样本。使用其 projection 经 L2、PCA(32, whiten)、L2 后
做 KMeans；在 K=2…50 上按 silhouette 选 K，未使用真实类数选 K。

下表的聚类指标对**整个混合候选池**计分，其中包含被误拒的已知类；不能解释为
unknown-only 聚类准确率。各臂候选池也不同，指标差值同时反映候选变化和表征变化，
不能单独归因为表征改善。

## 原始检测和混合候选池结果

| Arm | AUROC | FPR95↓ | 未知覆盖率 | 候选纯度 | 候选数（未知/已知） | Auto-K | 混合池 ACC | NMI | ARI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CE | 0.5269 | 0.9246 | 6.24% | 38.70% | 553（214/339） | 31 | 10.67% | 0.4576 | 0.00466 |
| standard-KD | 0.5487 | 0.9089 | 5.36% | 40.89% | 450（184/266） | 28 | 10.89% | 0.4766 | 0.00253 |
| head uncertainty-KD | 0.5674 | 0.8933 | 7.40% | 50.70% | 501（254/247） | 30 | 11.18% | 0.4624 | 0.00450 |
| MC epistemic-KD | 0.5633 | 0.9073 | 6.59% | 45.38% | 498（226/272） | 31 | 11.45% | 0.4766 | 0.00658 |

Final known 接受率依次为 93.34%、94.78%、95.15%、94.66%。FPR95 是另一报告操作点：
以 unknown 为正类，在 unknown 检出率达 95% 时的 known 误拒率，不能与上述固定阈值
known 接受率相混淆。

原始 `auto_k.k_true` 为**候选池中实际出现的未知类别数**：CE/standard/MC 为 46，
head 为 48；原始绝对误差分别为 15、18、18、15。这不是整个 mixed pool 的类别数，
也不是对全部 48 个未知类的无条件误差；CE/standard/MC 各有两个未知类没有进入候选池。
估计值均未触及搜索上界，但这不足以说明 K 已估准。

## 已发现的已知分类标签映射错误及更正

冻结 evaluator 的 `known_classification` 直接将 `argmax` 的 0…71 内部已知类编号与
final 的 0…119 全局类编号相比较，遗漏内部编号到全局编号的映射。该字段的原始准确率
和 n_correct 不可直接作为有效结果。训练/selection 使用内部编号，未受这一计分错误影响。

检测以全局 known 集合判断 known/unknown，聚类按全局标签做置换不变的计分，因此
上述编号错误不进入检测、阈值、候选池、Auto-K 和聚类路径。

保留冻结 evaluator、freeze record、所有模型和原始报告；新增独立的
`scripts/audit_stanford_dogs_known_accuracy.py`，在单次 release 已完成后进行**分类计分更正**。
该补算重新校验 freeze 和原始报告绑定，按 checkpoint 的 `known_classes` 顺序映射到
全局编号，只推理 known final 样本并输出汇总计数；不重新计算检测/聚类、不选模型、
不拟合阈值、不改温度。独立补算应如实记作 release 后的评估缺陷修正，而不是声称
全部指标只有一次前向计算。

更正产物：`final_evaluation/known_accuracy_mapping_correction.json`，含原始报告、freeze、
审计脚本和 checkpoint 摘要；其 `legacy_count_matches_original` 用来核对旧计分与本次推理。
采用更正后的 accuracy，原始 `known_classification` 作为缺陷证据保全。

新增 5 个合成回归测试已通过：非连续全局标签、连续标签、列顺序不重排、错误长度、
重复映射。更正补算正常完成，四臂各 5,091 个已知样本；重新计算的旧口径 n_correct
均与原报告完全相同，支持错误来自标签编号映射，而不是更换了模型或数据。

| Arm | 更正 known correct / rows | 更正 known accuracy | 原始错误 correct（仅核验） |
|---|---:|---:|---:|
| CE | 725 / 5,091 | 14.24% | 94 |
| standard-KD | 1,025 / 5,091 | 20.13% | 111 |
| head uncertainty-KD | 1,008 / 5,091 | 19.80% | 103 |
| MC epistemic-KD | 894 / 5,091 | 17.56% | 81 |

原始四臂 release 约 8 分钟；加上映射问题诊断、回归测试、分类补算约 12 分钟，
10:29 启动，10:41 完成（Asia/Shanghai）。分类补算不是第二次 discovery release。
原始 frozen evaluator 的 bug 保留为证据；后续新协议应修正并覆盖非连续标签测试，
不能直接复用该旧字段。

## 当前可以和不可以说明什么

1. 与普通 KD 相比，head uncertainty-KD 的 AUROC 提高约 0.0186，未知覆盖率提高
   2.04 个百分点、候选纯度提高 9.81 个百分点；在当前协议下存在检测方向的描述性改善。
2. MC 也较普通 KD 改善未知覆盖和纯度；其混合池 ACC/ARI 数值较高，但仍很低，
   而且候选池不同，不能据此宣称稳定聚类收益。
3. 最大问题仍在候选入口：超过 92% 的未知图像没有进入发现池，候选池中仍有约
   49%（head）或更多的已知污染。ARI 接近 0，新类发现能力整体仍弱。
4. 这是一组单 split、单 seed 的外部 pilot，无显著性结论；不与 CIFAR 或 Pilot-B
   直接相减，也不能解释为温度校准的因果收益。
5. 后续应基于独立开发材料提出新的检测/表征假设，冻结新协议后再验证；不能针对
   这批 final 结果回选 checkpoint、阈值、K 或权重。本次不启动新训练。
