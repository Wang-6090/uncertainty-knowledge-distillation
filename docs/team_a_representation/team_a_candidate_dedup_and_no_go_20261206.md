# Team A 候选方法去重审计与 no-go 决策（2026-12-06）

## 审计问题与边界

在 Born-Again seed 2202 的端到端新类发现结果方向混合后，检查 Team A 是否仍有机制上独立、具备已知证据支持且不依赖该测试结果调参的下一项训练假设。本审计只复核已有方案、代码入口与已记录结果；不加载 checkpoint、不运行推理、不新建 split、不使用 seed 2202 指标选择方法或阈值，也不训练。

本地工作区已有未提交修改和未跟踪实验产物，本次均保留。仅本地更新本审计文档和 `EXPERIMENT_LOG.md`；不提交、不推送。

## 去重结果

| 看似可继续的方向 | 已有证据/重叠 | 本阶段判断 |
|---|---|---|
| 再改 KD 权重、温度、不确定性或错误 target 修复 | standard/EMA KD、`alpha_kd=0.5`、uncertainty/quality-aware weighting、selective KD、confidence/error repair、teacher-temperature 均有多 split 或固定点记录；近期证据台账判定不再扫参数 | 不是新假设；停止重复训练 |
| 加强 teacher 与 CE 的互补信息 | seeds 42/123/3407 的 CE-error rank 审计中，teacher MRR 虽更高，但 top-5 在 0/3 split 达到 CE；seed 2189 EMA top-5 也低于 CE。seed 2195–2197 的 EMA-KD 相对 CE 概率质量门未通过 | 不满足 LUD/新 target transfer 的前置条件；不重新训练同 recipe |
| 类中心、类内几何或关系蒸馏 | class-centered feature KD（seed 2137）、centered feature KD、SRD、batch-distance relational KD 已实现并评估；表现未形成稳定的检测、候选纯度与聚类联合收益 | 不能通过改名或组合已有局部几何损失形成新方向 |
| superclass/coarse taxonomy 信号 | 已有 taxonomy consistency 只读审计显示当前 teacher coarse accuracy 比 CE 低约 15–21 pp；superclass rejection SupCon 已失败，且 coarse-to-target ReLKD 属于 mixed-pool discovery 机制 | 当前 Team A known-only 迁移缺乏合格 coarse teacher target；不重复做 coarse loss |
| Born-Again / CE student-as-teacher 再调参 | seed 2201 的 known-only monitor 出现正向 transfer；seed 2202 fresh-split GCD 端点方向混合，candidate-only unknown ACC/NMI/ARI 下降，Auto-K 误差无改善；2202 协议未定义单一数值主终点/聚合 pass rule | 只能保留为已完成的探索性结果；不得由该测试结果反向选 loss、checkpoint 或超参 |
| LUD / logit-rank loss | 排序损失与本地 feature-distance relational KD 数学上不同，但论文依赖 teacher quality；当前 rank 互补性 gate 未过 | “机制不同”不足以绕过输入质量门；不实现/训练 |

## 决策

**No-go：当前没有证据充分、机制独立并且符合 Team A known-only 边界的候选，可以合理地进入下一轮训练。** 本阶段不写一个虚构的预注册方案，不生成 seed 2203，不从 seed 2202 的 mixed result 挑出更好看的次要指标，也不将已有几个弱机制叠加成多因素实验。

这不是对所有蒸馏方法的否定。更窄的结论是：现有 Team A teacher/KD 搜索已覆盖主要可复用信号；继续更换权重函数、损失名称或 seed，预期信息增益低且会增加选择偏差。seed 2202 本身也是单个 fresh class split、复用过的 CIFAR-100 test corpus，且 candidate-only clustering 目标没有改善；应只作为当前记录，不能做反向调参来源。

## 重新启动实证前的必要条件

满足以下条件后，才重新提出并审查一个预注册假设：

1. 新信号来源确实不同于已有 teacher logits、uncertainty、known-label feature/center/relations 与 taxonomy 监督，并能说明其信息为何补足 CE；
2. 不依赖 seed 2202 test 指标派生算法、阈值、子组或 checkpoint 选择；
3. 预先指定一个主终点、配对比较臂、数据角色/隔离方式、最小有意义差异及失败停止规则；
4. 有可用的 provenance-matched fresh split/teacher，且代码 dry-run 能证明仅访问获准数据角色；
5. 如候选必须使用 mixed known/novel pool 或未知语义关系，先明确与 B/C 发现阶段的接口及责任归属，不在 Team A known-only 实验中做失真的半复现。

在条件未满足前，合理后续是等待一个新的外部/跨团队信号来源，或审查 B/C 明确交付的算法接口；不是继续进行同类损失试验。文献筛查和已完成结果仍可作为下一次有新输入时的背景，不应重复复现。

## 核对依据

- `team_a_kd_evidence_ledger_and_next_gate_20261206.md`
- `teacher_eligibility_gate_design_review_20261206.md`
- `ema_teacher_rank_complementarity_audit_20261205.md`
- `teacher_ce_rank_complementarity_protocol_20261127.md`
- `class_center_feature_kd_protocol.md` 与 `kd_method_retrospective_20261123.md`
- `known_taxonomy_consistency_audit_20261130.md` 与 `relkd_literature_screen_20261130.md`
- `lud_logit_uncertainty_kd_candidate_screen_20261205.md`
- `born_again_fresh_split_gcd_confirmation_protocol_20261206_s2202.md`

## 执行记录

- 只读方法去重审计完成；未访问或重新计算 seed 2202 test 输出。
- 未创建 split、未加载 checkpoint、未推理、未训练。
- 工作区其余用户修改及运行产物保持不变；没有提交或推送。
