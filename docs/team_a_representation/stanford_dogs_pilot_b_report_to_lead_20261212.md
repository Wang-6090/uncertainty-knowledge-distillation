# Pilot-B 汇报（致负责人）

**日期**：2026-12-12　**协议**：`dogs-four-arm-v1-pilot-b`（teacher 30 epoch）

## 一句话

Pilot-B 的 teacher 30 epoch 跑完了，**gate 仍未通过，而且比 Pilot A 更差**：最佳 selection
accuracy 0.2778（约为均匀基线的 20 倍），但该 epoch 的 selection NLL = 4.5585 > ln 72 = 4.2767，
ECE 0.387。按交接单第 5 节停止，student 四臂与 sealed 评价未执行，final 标签未读取。

## 1. 与 Pilot A 的对比（按交接单要求，两轮不可合并）

| | Pilot A（12 ep） | Pilot B（30 ep） |
| --- | ---: | ---: |
| 最佳 selection acc | 0.1250 | **0.2778** |
| 该 epoch NLL（阈值 4.2767） | 4.3206 | **4.5585** |
| 该 epoch ECE | 0.167 | **0.387** |
| gate | 失败（+0.044） | 失败（+0.282） |

**结论**：预算翻 2.5 倍确实把准确率提到 2.2 倍，但"按 accuracy 选 checkpoint"会选到
**过度自信**的后期 epoch（ECE 从 0.17 涨到 0.39–0.44），NLL 反而更差。所以
"预算不足"不是唯一原因，瓶颈在**选模准则 + 缺少校准**。

值得注意：epoch 17–20 的 NLL 是 3.32–3.67（可过线），但准确率只有 0.235–0.244；按预注册的
`checkpoint_selection = known_acc` 不能选它们。也就是说现有规则把"准确但过度自信"的 epoch
选成了交付模型。

## 2. 执行与合规情况

| 阶段 | 结果 |
| --- | --- |
| A 数据/manifest 核对 | 通过：指纹 `E0703082…DB4C1` 与 manifest 一致，5 项 source hash 全对，角色行数 5,732/720/720/2,858/7,633 与 Pilot A 相同 |
| B 30-epoch dry-run | 通过：新 run identity `dogs-aed0c44fee00-5c9ab81fa4db`，recipe teacher epochs=30、student=20，shared hash `a02ccb22…`（差异来源即预算），变化字段仍只有 3 个 treatment |
| B GPU smoke | 通过：输入 `[32,3,224,224]`，teacher 22.2 img/s、峰值 2,435 MB，student 峰值 3,370 MB，无 NaN，双视图 64 对中 29 对相同 |
| C sealed evaluator | 在新 release 上重建：阈值 `ceil((n+1)×0.95)` 阶统计量、ties 纳入、Auto-K 不接收真实 K、报告白名单、final 隔离；18 个合成测试通过，冻结记录升级为 v2 并绑定 `teacher_epochs` |
| D teacher 30 ep | **gate 未通过**（见上）；checkpoint 已作为失败证据保存 |
| E student 四臂 | 未运行（代码层 `validate_teacher_checkpoint` 直接拒绝） |
| F sealed 评价 | 未执行；final role 未构造、final 标签未读取 |

代码版本：本地 `ff5d955`，工作区干净（Pilot-B release 含 `--teacher-epochs`，我新增的 evaluator
与工具已一并提交）。Dogs 专项测试 **87 passed**。

## 3. 补充诊断（known-only，仅描述）

- head uncertainty：mean **0.137**（Pilot A 是 0.938，方向相反）→ 30 epoch 后 learned head 过度自信
- KD 权重 `exp(-u)`：0.811–1.140，**ESS = 717.2/720 = 99.61%** → head-uncertainty KD 臂仍会退化为
  standard-KD，且比 Pilot A 更退化
- 误差排序 AUROC：head **0.649** < entropy **0.686**（Pilot A 时 head 更好，现在反过来了）
- 720 行中 520 行错误

## 4. 需要您决定（这次不建议继续加 epoch）

1. **接受 Pilot-B 为负结果**：结论写成"加预算提升 accuracy 但 calibration 退化，gate 未通过"，
   暂停 student/评价，等下一轮协议。
2. **批准选模/校准层面的修订**（新 protocol id），三选一或组合：
   - 选模改成 accuracy 与 NLL 的联合准则（须预先写明规则与优先级）；
   - 在 selection 上做 temperature scaling 后再算 NLL/ECE（只用 known 数据，不碰 final）；
   - 加 label smoothing 或后期学习率衰减，抑制过度自信。
   任一改动都属于协议变更，我会重新冻结并重跑 D→F。
3. **先做 teacher-only 诊断扫描**（例如每 2 epoch 记录校准、或比 2–3 个 LR），
   只为定位过度自信的来源，不作为正式结果。

我的建议：**方案 2 中的"temperature scaling + 联合选模"**——因为 Pilot A/B 两轮都显示
准确率能上去、NLL 上不去，且 ECE 从 0.17 恶化到 0.39，问题更像是**校准与选模**而非数据或架构。

## 5. 产物（本机，未入 Git）

```text
runs/dogs_pilot_b/
  data_audit.json, gpu_smoke.json
  dogs-aed0c44fee00-5c9ab81fa4db/
    pre_registration.json
    teacher_b/{epoch_history.jsonl, teacher.pt, best_partial.pt, teacher_record.json, diagnostics.json}
```

完整记录：`docs/team_a_representation/stanford_dogs_pilot_b_execution_20261212.md`；
实验日志：`EXPERIMENT_LOG.md`（Pilot-B 条目）。
