# 最近工作与开题主题对齐审计（2026-12-17）

## 结论

最近 CIFAR-100 dropout teacher 两轮工作**没有偏离题目**，因为它在核验不确定性估计分支
能否提供比简单置信度更有用的信号；但它属于教师端估计器诊断，不能作为“知识蒸馏有效”
或“新类发现改善”的结果。seed2197 的 T0/T1 都只训练已知类 teacher，没有训练 student
KD、未知检测、候选池或 Auto-K 聚类。因此这项工作与题目相关但覆盖范围窄，定位应是
uncertainty-KD 的前置资格检查，不是项目主结果。

最近已完成的 Stanford Dogs Pilot-C 四臂 student/KD/final evaluation 确实跨到未知检测与
聚类任务，属于完整题目的直接实验，但 Stanford Dogs 不是开题明确列出的 CIFAR-100/CUB-
200-2011；它只能作为辅助外部 pilot，不能替代 CIFAR 主结果或 CUB 计划数据。Pilot-C
候选覆盖很低、聚类 ARI 接近 0，且 known accuracy 映射 bug 需在报告中采用更正值，因此
它显示方法链路已跑通但端到端发现效果尚未成立。

整体最需要收紧的不是题目方向，而是**成果表述与技术路线完成度**：开题写“统一开放学习
框架”“端到端联合学习”；当前 README/revised method 则明确承认仍是检测后候选聚类的两阶段
流程，后续才加 discovery-pool contrastive/pseudo-label/assignment consistency。中期材料
也已经把这称作当前困难。因此现在可以说已实现开放环境 NCD 的若干衔接模块和完整评测
流程，不能说已完成开题所承诺的端到端联合 NCD 模型。

## 审计基准

开题材料《基于不确定性知识蒸馏的新类发现方法》明确列出：

1. 用 CIFAR-100、CUB-200-2011 构造 known/novel 划分；CIFAR-100 是中期确定的主要实验数据。
2. 通过原型与特征距离形成开放集拒识模块。
3. 建立不确定性估计分支，区分/建模偶然不确定性与认知不确定性。
4. 以 ResNet-34 teacher、ResNet-18 student 开展 standard-KD 与 uncertainty-KD；中期把
   分类头、不确定性头、拒识分支明确区分，并把 teacher uncertainty KD weight 与 student
   uncertainty output 区分。
5. 把已知分类、未知检测、新类聚类统一；用无标签新类样本的邻域/对比学习与聚类实现自动
   发现，不把 novel labels 用于训练、选点、阈值或 K 选择。
6. 中期材料明确 Auto-K 根据无标签候选特征内部指标估计，真实类别数/标签只供最终回顾评价；
   并要求分别报告候选覆盖、已知污染、Auto-K 误差和 ACC/NMI/ARI。

## 最近工作逐项对齐

| 开题/中期目标 | 最近实际工作 | 对齐判断 | 当前可作的结论 |
|---|---|---|---|
| 不确定性估计为 KD 提供可靠信号 | seed2196/2197 对训练期 feature dropout、MC MI、max-softmax 和 `exp(-MI)` 权重 ESS 做 teacher-only 配对诊断 | **相关的前置诊断** | 两轮 T1 分类/概率质量方向较好，但 MI 在完整诊断集均未胜过 max-softmax，ESS≈1；MC weighting 暂不具备晋级学生 KD 的证据 |
| uncertainty-KD 优于 standard-KD | 最近 dropout 两轮没有 student；历史 CIFAR 有 standard/uncertainty KD 多 seed，收益混合；Dogs Pilot-C 有四臂但弱结果 | **尚未验证稳定收益** | 不能因 dropout teacher accuracy 上升就声称 uncertainty-KD 有效。已知类分类正则化效果与 KD 增量效果是不同问题 |
| 同时分类、未知拒识、新类聚类 | Dogs Pilot-C 完成 CE/standard/head-UKD/MC-KD 与 sealed final evaluation；最新 CIFAR dropout 工作只到 teacher | **Dogs 流程相关，CIFAR 最近轮未覆盖** | Dogs 的 head-UKD 对 standard-KD 的未知检测有描述性改善，但候选池未知覆盖仅 5.36–7.40%，混合池 ARI≈0.0025–0.0066，尚无可靠新类发现收益 |
| Auto-K 不输入真实新类数 | Dogs Pilot-C 用 silhouette 在 K=2…50 选 K；CIFAR teacher dropout 诊断不触及 Auto-K | **局部满足，主数据复核缺失** | Auto-K 已出现在 Dogs pilot，但不能据单次外部 pilot 声称 CIFAR 主实验的 Auto-K 稳定或准确 |
| known/novel 隔离和无标签发现 | teacher-only CIFAR 用 known-only fit；monitor 与 selection 分开；Dogs sealed final 在冻结后评测 | **协议边界总体合理** | 未发现近期 T0/T1 使用 unknown/test 标签训练或选点；但 seed2197 不是项目级 fresh-image 数据，角色新切分不等于历史未见 |
| CIFAR-100 主数据并补充 CUB-200-2011 | CIFAR 仍是主线；CUB 获取困难后跑了 Stanford Dogs 外部 pilot | **主数据未偏离；辅助数据替代需限定** | Dogs 可作补充细粒度外部 pilot；不得替代开题列出的 CUB，也不得与 CIFAR 结果并表作直接性能差 |
| 统一/端到端新类发现 | 当前代码为 known supervised teacher/student 训练，后接拒识、候选筛选、PCA/KMeans；文档称仍为 two-stage | **与开题目标存在明确完成度差距** | 不可将模块串联的 inference pipeline 说成分类、拒识和聚类已联合端到端训练。应作为下一阶段方法实现/路线表述修订项 |

## 最近 seed2197 dropout 试验的准确定位

seed2197 使用 T0/T1 两个 ResNet-34 teacher，各 15 epoch；当前 run 内 roles 为 27,000
train、1,500 selection、1,500 monitor，preflight 通过，三角色互斥。T1 在 monitor 上
accuracy/NLL/Brier 好于 T0；但完整 monitor 的 MI AUROC 仍低于 max-softmax，`exp(-MI)`
权重几乎均匀。它支持“训练期 feature dropout 值得作为 teacher 正则化候选继续观察”，
不支持“模型不确定性估计更可靠”，更不支持“uncertainty-KD 改善 NCD”。

特别要避免两个概念混淆：

- 这次只在 encoder 最终 feature 上施加 dropout，不是整个 encoder 的 Bayesian dropout；
  teacher T1 的 accuracy 改善可能来自普通正则化，不能单独归因于认知不确定性估计更准。
- monitor 上按 `exp(-normalized MI)` 得到的 ESS 是 estimator 分布诊断，不是训练学生时
  实际 batch KD weights 的统计，也没有学生 KD 梯度或候选聚类结果。

本机 RTX 4060 的 seed2197 与 AutoDL RTX 2080 Ti 的 seed2196 在硬件、PyTorch/torchvision
版本、类别 split 和角色上不同。各自的 T0/T1 配对有效；跨两轮只能算有限方向复核，不作
显著性推断或严格同条件多 seed 结果。

## Stanford Dogs 的边界

Dogs Pilot-C 的 teacher→student 四臂、冻结后 final evaluator、候选覆盖/污染、Auto-K 与
聚类指标，覆盖的任务链比最近 CIFAR teacher-only 工作更完整，因而它确实与项目完整题目
相关。不过：

- 开题正式列的是 CIFAR-100 与 CUB-200-2011；Dogs 是后续为解决数据可获得性所选的额外
  外部 pilot，应在论文/报告中标记为补充迁移数据，不替换主数据计划。
- 单 split/单 seed、低 unknown coverage、近零 ARI 只能说明当前完整 pipeline 的发现效果
  有明显瓶颈，不能宣称达到预期性能。
- sealed final 标签映射 bug 已更正。对外表格必须使用更正后的 known accuracy，保留原始
  evaluator 计数作为缺陷记录；不能用错误 accuracy 讲结论。
- Dogs 与 CIFAR 数据源、类别定义、输入分辨率、训练流程和协议不同，不把两个数据集的
  AUROC/ACC/ARI 数值直接比较，也不把 Dogs 的有利检测差值归因于 uncertainty-KD 的普适收益。

## 主题偏移风险与建议

近期工作没有转成无关方向，但 teacher dropout 连续两轮容易让“改进 teacher 分类正则化”
暂时取代项目核心问题。继续做第三个 teacher seed 前，应先设一道题目相关的决策门：若目标
是验证 uncertainty-KD，主要终点必须是同一 teacher 下 student `CE / standard-KD /
uncertainty-KD` 的配对比较及开放新类发现结果；若 teacher 的 uncertainty 信号不能超越简单
基线或权重几乎均匀，则报告 no-go，而不是无止境增加 teacher-only 轮数。

建议按开题范围重新建立主结果闭环：

1. **主数据优先 CIFAR-100。** 维持固定 known/novel split、已知训练、未标注 discovery pool
   和隔离 final evaluation；外部 Dogs 仅作补充。CUB 仍是开题承诺的备选/扩展，不冒称已完成。
2. **回到学生 KD 因果对照。** 使用同一 teacher、学生初始化、预算和 split，配对 CE、
   standard-KD、uncertainty-KD；将 uncertainty source 明确拆为 head/aleatoric proxy 与
   MC/epistemic proxy，且先验证权重非退化、优于简单 max-softmax/entropy baseline。
3. **以端到端 NCD 的实际目标评价晋级。** 每臂报告 known accuracy、AUROC/AUPR/FPR95/OSCR、
   unknown coverage、known contamination、Auto-K 误差、ACC/NMI/ARI；按中期承诺由无标签
   候选特征选 K，真实 K 只在最终计分中使用。不能只报告 teacher accuracy 或 detection。
4. **清楚区分“模块联通”与“联合训练”。** 如果短期仍采用两阶段候选筛选+聚类，就把贡献
   如实表述为开放集筛选与新类聚类的两阶段 pipeline；若坚持开题的端到端 claim，则必须
   增加 unlabeled discovery-pool representation/assignment objective，并证明三个任务在
   联合训练/推理中的连接方式与标签隔离。
5. **更新项目进度材料。** 当前 `docs/group_progress.md` 仍保留“下一步增加真正的新类发现
   训练”等 gap；汇报时应同时说明 teacher-only dropout 是前置研究、Dogs 是补充 pilot、
   开题承诺的联合 NCD 尚未完成，避免宣称项目已达到最终方法。

## 审计结论等级

- **方向相关性：通过。** 最近 CIFAR teacher uncertainty 诊断属于题目的前置子问题；Dogs
  Pilot-C 属于完整任务的辅助验证。
- **核心命题验证：未通过/尚未完成。** 现有最近结果没有证明不确定性蒸馏提升新类发现。
- **总体技术路线完成度：部分完成。** 已有 teacher/student、检测、候选聚类和 Auto-K 模块；
  中期所述的稳定收益、主数据端到端联合学习与项目级泛化证据仍缺。
- **是否偏题：否；是否可称已完成题目：否。** 后续必须把研究资源从单独 teacher 调试重新
  连到 student uncertainty-KD 与 CIFAR 新类发现主终点。
