# Stanford Dogs Pilot-B：吸收 lky 分支与本地复核（2026-12-13）

## 来源与范围

从 `origin/lky` 的提交 `25b6146056a9d14cd3fbf2794f3dd95a6b8529dd` 选择性吸收 Pilot-B 的可复用评估实现、teacher 诊断/GPU smoke 脚本、四臂顺序 runner、合成测试，以及执行记录和致负责人报告。没有合并整个分支，也没有吸收其全量历史 `analysis/`、旧 CIFAR 工具、逐图审计明细或本机数据路径配置。

运行记录绑定 manifest SHA-256 `aed0c44fee00543cbbdecf70d65e247999bfff2141c62e5e67d96ac6e61ea00a` 和本机运行代码 revision `47be84fc7e07a2dff1c0302d4f92aa24989951d9`；运行环境记为 dirty。该 revision 不能等同于当前分支，Git 中也没有 teacher checkpoint。因此本报告用于吸收结论与复核日志，不声称从当前代码完整复现实验。

## Pilot-B 结果复核

将分支内的 30 行 known-only `epoch_history.jsonl` 输入当前 `scripts/audit_teacher_epoch_history.py` 后得到：

| 项目 | 结果 |
| --- | ---: |
| 已注册的 accuracy 选点 | epoch 28，accuracy 0.2778 |
| epoch 28 NLL / ECE | 4.5585 / 0.3873 |
| 均匀 NLL 基线 `log(72)` | 4.2767 |
| NLL 最优 epoch | epoch 14，NLL 3.2783、accuracy 0.2042、ECE 0.1476 |
| ECE 最优 epoch | epoch 2，ECE 0.0440 |
| 逐 epoch 同时通过 accuracy/NLL sanity 条件 | 2–3、6–15、17–24 |

因此应保留原协议结论：accuracy 选出的 checkpoint 未通过 NLL gate，Pilot-B 失败；不得事后改选 epoch 14 来宣称 gate 通过。epoch 14 只是 selection 上的描述性诊断，不能据此更改 checkpoint 或启动 student。报告还记录 head uncertainty 误差排序 AUROC 0.649，低于 predictive entropy 的 0.686；`exp(-u)` 权重 ESS 为 717.2/720（99.61%），说明该次 head 权重近似均匀。这些量来自 checkpoint-selection role，只能作为描述性结果。

## 移植时修复与验证

移植代码审查发现两项未被原测试覆盖的问题：

1. 候选池为空时，纯度/污染率等定义为 NaN 的指标会先被转成 JSON `null`，但随后有限值检查仍拒绝 NaN，导致 evaluator 抛错。已修正为拒绝正负无穷，同时允许 undefined 指标经 `_clean` 转为 `null`，并增加空候选池合成回归测试。
2. final-evaluation CLI 在 freeze/release 分支读取 `args.teacher_epochs`，但 parser 没有定义该参数，实际调用会触发 `AttributeError`。已补充 `--teacher-epochs` 参数，并将默认值与 Pilot-B 的 30 epoch 协议对齐；freeze record 校验仍绑定相同预算。

四臂 runner 原先写死某台执行环境的数据目录和 CUDA venv 路径。现已改成要求调用方传入 `DataRoot`、`Manifest`、`AuditReport`、`RunRoot`，并允许指定 Python 命令，避免把某个人机器的路径带入共享脚本。

验证：`tests/test_stanford_dogs_sealed_evaluation.py`、`tests/test_stanford_dogs_runner.py` 与 `tests/test_teacher_epoch_audit.py` 合计 **40 passed**；final evaluator、teacher diagnostic、GPU smoke 的 `--help` 入口均可启动；`git diff --check` 通过。未运行训练、GPU smoke 或 final evaluation。

## 协议边界与下一步

sealed evaluator 的 `auto_k_silhouette` 不接收真实 K；`k_true_novel` 只在 Auto-K 与聚类结束后用于报告 `abs_error`，不得传入 K 选择、候选池筛选、聚类或 checkpoint 选择。该字段仍与推理代码处于同一评估函数的参数表中，未来正式使用前应考虑将“无真值决策”与“事后有监督计分”拆成两层接口，以便更直接审计 K-free 边界。

当前 teacher gate 失败，所以四臂 student 训练和 sealed final 评价仍应停止。若负责人后续决定修改选模或校准规则，须建立新的 protocol id、预先规定规则并重新冻结；不得把 Pilot-B 的负结果覆盖或改写。
