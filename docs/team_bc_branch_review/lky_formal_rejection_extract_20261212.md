# LKY 分支可复用结果提取（2026-12-12）

## 来源与用途

本记录提取自 `origin/lky` 的 `fb6775f`，主要来源是
`analysis/team_b_rejection/formal_20261124/CONCLUSION.md` 和对应的汇总报告。
它是 CIFAR-100 上的 Team-B 拒识/候选池实验，不能与 Stanford Dogs Pilot-A/B
的数值合并，也不能直接作为不确定性知识蒸馏的主结果。保留它的目的，是把可复用
的诊断思路和已观察到的负结果带回当前分支。

## 提取的正式结果

该分支比较了三个 seed 下的 `scratch_cnn` 与 `shared_backbone` 拒识器。报告的均值为：

| 指标 | scratch_cnn | shared_backbone |
| --- | ---: | ---: |
| AUROC | 0.5370 ± 0.0061 | 0.5324 ± 0.0144 |
| AUPR | 0.4109 ± 0.0043 | 0.4088 ± 0.0050 |
| FPR95 | 0.9113 ± 0.0062 | 0.9141 ± 0.0060 |
| OSCR | 0.2853 ± 0.0134 | 0.2745 ± 0.0123 |
| 候选池未知召回 | 0.0467 ± 0.0008 | 0.0439 ± 0.0015 |
| 候选池纯度 | 0.3540 ± 0.0025 | 0.3516 ± 0.0252 |

三 seed 的成对方向没有稳定优势：`shared_backbone` 的候选池未知召回在三个 seed
上都下降，AUROC 只有 2/3 个 seed 改善。因此该线保留 `scratch_cnn`，不把共享主干
初始化写成改进方法。

报告还指出：

- 已知/未知风险分数高度重叠，AUROC 约 0.53，瓶颈首先在排序分数，而不是聚类器；
- 已知验证集得到的全局阈值数值变化不大，但阈值附近的样本候选标记跨 seed 翻转约
  13%，所以“阈值稳定”不等于“候选成员稳定”；
- 候选池的主要损失是未知漏检，候选池内的聚类指标不能掩盖上游候选召回不足；
- pure-unknown discovery pool 下没有运行 NNPU，避免把不适用的混合池假设带入协议。

## 可直接复用的分析原则

1. 将分数排序能力（AUROC/AUPR/FPR95）与固定操作点的阈值结果分开报告。
2. 阈值只由 known-validation 估计；bootstrap 只描述阈值/覆盖率的不确定性，不用
   测试标签调阈值。
3. 把候选池未知召回、候选池纯度、已知污染和候选池内聚类指标分开，先定位损失在
   拒识阶段还是聚类阶段。
4. 成对比较必须锁定 split、seed、checkpoint 预算、分数、阈值来源和候选预算。
5. 报告中的 unknown/final 标签只用于事后评估，不能进入训练、checkpoint 选择、
   threshold calibration、candidate selection 或 Auto-K。

## 与当前分支的对应关系

当前分支已经有等价或更适合现行协议的实现，不需要复制 LKY 的旧接口：

| LKY 线思路 | 当前分支可复用文件 |
| --- | --- |
| known-only 阈值 bootstrap | `scripts/audit_validation_threshold_stability.py` |
| 候选池污染/召回审计 | `scripts/audit_discovery_candidate_pool.py`、`scripts/audit_candidate_pool_class_composition.py` |
| label-free frozen candidate pool schema | `novel_discovery/frozen_candidate_pool.py` |
| 不看真实 K 的 Auto-K 稳定性诊断 | `novel_discovery/auto_k_uncertainty.py` |

## 明确不移植的内容

- `novel_discovery/discovery_selection.py`：独立的实验性 API，使用固定比例候选选择，
  没有接入当前 `train.py discover` 的阈值、候选池和 Auto-K 合同；复制它会产生两套
  不兼容的候选选择语义。
- LKY 的正式 runner 和 `team_b_rejection` runbook：依赖旧的 CIFAR ImageFolder、旧
  的训练预算和旧的产物布局；当前 Stanford Dogs 协议不能直接执行。
- LKY 的实验数值：不能作为 Dogs 结果，也不能用来替换 Pilot-A/B 的 teacher gate。

## 对当前主线的影响

这份提取记录只支持一个设计层面的判断：下一轮若处理 Pilot-B 暴露的过度自信问题，
必须把 checkpoint 选择、known-only calibration、阈值来源和候选池诊断写成同一份新协议，
并继续保持 final/novel 标签隔离。它不授权回头改写 Pilot-A/B，也不授权直接启动
student 四臂训练。
