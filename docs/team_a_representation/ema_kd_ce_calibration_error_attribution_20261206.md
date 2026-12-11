# EMA-KD 对 CE 的 NLL 与错误转移归因（2026-12-06）

## 问题与边界

seed 2195/2196 的 EMA-KD 学生都未通过相对 CE-only 的 NLL 非劣门。本审计只回答一个诊断问题：NLL 增量对应怎样的已知类分类置信度和 CE→EMA 正确/错误转移？不训练、不选新 checkpoint、不拟合温度或其他校准器，也不访问 unknown/test/discovery 数据。

两 split 的 3,000 条 known-validation 样本此前用于按 known accuracy 选择各臂 checkpoint。因此下面均为**回顾性描述**，不构成独立确认、显著性推断或校准收益证明；按已有停止门槛，不据此在这两 split 上调参/重训或启动 discovery。

## 方法

复用既有 CE-only 与 standard-KD + EMA teacher 学生 checkpoint，重建注册协议的 60 类 known-only CIFAR-100 训练数据视图，并按原 seed 得到相同的 3,000 条 known-validation 行。检查 CE/EMA 的行索引与映射标签一致。对 logits 计算 NLL、15-bin fixed ECE、多类 Brier、top-1 confidence、预测熵与 logit 标准差；对每一条样本按 CE/EMA 是否正确划分四种转移，并将各组 NLL 差按样本比例加权，核对其和等于总 NLL 差。未拟合任何温度或校准参数。

可复核实现：`scripts/audit_ema_kd_ce_calibration.py`；专项测试：`tests/test_ema_kd_ce_calibration_audit.py`。机器报告：`analysis/team_a_ema_kd_ce_calibration_audit_20261206.json`（gitignored），覆盖两个 split、checkpoint hashes、样本边界和全部分组数值。

## 结果

### 总体已知类分类/概率质量

| Seed | Arm | Accuracy | NLL | ECE (15 bins) | Brier | 平均 top-1 置信度 | 错误样本平均置信度 | 预测熵 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2195 | CE-only | 71.03% | 0.9754 | 0.0636 | 0.3987 | 0.7704 | 0.5628 | 0.7395 |
| 2195 | EMA-KD | 70.20% | 1.0554 | 0.0923 | 0.4165 | 0.7942 | 0.6040 | 0.6418 |
| 2196 | CE-only | 70.20% | 1.0367 | 0.0716 | 0.4138 | 0.7727 | 0.5753 | 0.7380 |
| 2196 | EMA-KD | 70.47% | 1.1307 | 0.1021 | 0.4227 | 0.8063 | 0.6242 | 0.6099 |

两 seed 均呈现同一方向：EMA-KD 的准确率仅小幅变化（2195 `−0.83 pp`，2196 `+0.27 pp`），但 NLL 分别增加 `+0.0800 / +0.0941`；15-bin ECE 增加 `+0.0286 / +0.0305`，Brier 增加 `+0.0178 / +0.0089`。同时 EMA-KD 平均 top-1 置信度增加 `+0.0238 / +0.0335`、平均熵下降 `−0.0977 / −0.1281`。这与概率分布更尖锐、当前验证集校准误差更大的现象一致；fixed-bin ECE 依赖分箱，且验证集参与 checkpoint 选择，不能作为外部校准结论。

### 按正确/错误转移分解 NLL 增量

每格贡献 = 样本比例 × 该格 EMA-KD 减 CE-only 的平均 NLL。单位为对总体 NLL 的绝对贡献：

| Seed | 同为正确 | CE 对、EMA 错 | CE 错、EMA 对 | 同为错误 | 总体 ΔNLL |
|---|---:|---:|---:|---:|---:|
| 2195 | −0.0174 (1902) | +0.1048 (229) | −0.0926 (204) | +0.0852 (665) | **+0.0800** |
| 2196 | −0.0182 (1882) | +0.1039 (224) | −0.1129 (232) | +0.1212 (662) | **+0.0941** |

括号为样本数。两个 split 都出现 EMA-KD 修复 CE 错误（204/232 条），这部分带来 NLL 收益；但 EMA-KD 也把 229/224 条 CE 正确样本变为错误，且在两模型都错误的约 22% 样本上 NLL 进一步恶化。后者平均置信度从 CE 的 `0.5701→0.6189`（2195）及 `0.5827→0.6456`（2196），使错误变得更受惩罚。两模型都正确的多数样本虽有轻微 NLL 改善，仍不足以抵消上述两类回归。

## 判断与后续

这给出一个重复出现的诊断线索：EMA teacher 能改变一部分决策、修复部分 CE 错误，但对应的标准 logits-KD 学生在残留错误及部分 CE 原正确样本上呈现更尖锐的错误分布，拉高 NLL/ECE。它不是证据证明“过度自信是唯一根因”，也不能把结果归因到教师自身 calibration；训练预算只有四个 epoch，且每 split 只有一个配对训练 seed。

补充核对了六个学生的训练历史：每轮只保存 known-validation accuracy，没有每轮 NLL/ECE，因此无法从旧日志区分“accuracy checkpoint selection 选到了更差概率质量的轮次”与“各轮都存在类似现象”。下一次若注册独立复核，应在不用于 checkpoint selection 的固定 known-only 监控/评估子集上保存 NLL、Brier/ECE（仅监控，不据此选点）；当前已选 checkpoint 的分析仍明确是验证集回顾性结果。

本轮不做后验温度缩放、KD 权重/温度扫描、不重训、不使用这些验证集寻找修正值。任何新的 student calibration/KD 方案都需作为新假设，在新的独立 split 和未参与 checkpoint 选择的独立已知类校准/评估数据上预注册评估；当前结果没有授权进入未知类或 discovery 评估。

`py_compile` 通过；专项测试 `2 passed`；相关冻结池与集成测试合并复跑 `14 passed`；`git diff --check` 通过。未提交或推送。
