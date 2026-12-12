# Stanford Dogs Pilot-B 执行记录（2026-12-12）

按 `STANFORD_DOGS_PILOT_B_HANDOFF.md` 与 `STANFORD_DOGS_PILOT_B_CONFIG.json` 推进到阶段 D。
**Pilot-B 的 teacher sanity gate 仍未通过**（且比 Pilot A 更差），按第 5 节停止：student 四臂
未运行，final evaluation 未解封、final 标签未读取。

## 0. 环境与代码版本

| 项 | 值 |
| --- | --- |
| 工作区 | `D:\大创\uncertainty-knowledge-distillation-main`（Pilot-B release，本地 git） |
| 代码版本 | 本地 `47be84f`（含 `--teacher-epochs` 的新 release + 本轮新增 sealed evaluator 与 smoke/diagnostic 工具），工作区干净 |
| Python / PyTorch | 3.14.3 / 2.12.1+cu130（`.venv_cuda`，CUDA 13.0） |
| 设备 | NVIDIA GeForce RTX 5060 Laptop GPU（8 GB） |
| 数据 | `D:\大创\材料`（未重新准备，与 Pilot A 同一份） |
| Frozen manifest | `frozen_20261212_dogs_four_arm_v1_pilot.json`，SHA-256 `AED0C44F…EA00A`（未重新冻结） |
| protocol id | `dogs-four-arm-v1-pilot-b`，teacher 预算 30 epoch，其余与 Pilot A 相同 |

## 1. 阶段 A：数据与 manifest 核对（通过）

| 检查 | 结果 |
| --- | --- |
| 数据规模 | 120 类 / 20,580 张；官方 train 12,000、test 8,580，不交且覆盖全量 |
| 数据指纹 | `E0703082…DB4C1`，与 frozen manifest **一致** |
| 类别划分 | `E47372C5…DDF45BA0` 一致；72 known / 48 novel |
| source hash 5 项 | 全部一致 |
| 角色行数 | teacher_fit 5,732；selection 720；calibration 720；student_labeled 2,858；hidden 7,633 |
| 角色隔离 | audit 与 manifest 的 7 项校验全部 True |
| hidden view | 无 `labels` / `targets` |
| 只读 preflight | `read_only_preflight=true`、`training_started=false`、manifest SHA 与交接单一致 |

异常记录：无。

## 2. 阶段 B：30-epoch dry-run 与真实 GPU smoke（通过）

dry-run（显式 `--teacher-epochs 30`）：

- 新 run identity：**`dogs-aed0c44fee00-5c9ab81fa4db`**（与 Pilot A 的 `…97269fe54b96` 不同，未复用旧目录）
- recipe 中 `teacher_recipe.epochs = 30`、student `epochs = 20`
- shared config hash `a02ccb22cc483945fd91eada8e927b7df7fca3e3bf15934a311e154f053d046c`
  （与 Pilot A 的 `087398b0…` 不同，差异来源正是 teacher 预算，符合"唯一 treatment"的声明）
- 变化字段仍只有 `alpha_kd` / `kd_mode` / `kd_uncertainty_source`
- 预注册文件：`runs/dogs_pilot_b/dogs-aed0c44fee00-5c9ab81fa4db/pre_registration.json`

GPU smoke（只读训练角色，不保存 checkpoint）：

| 项 | 结果 |
| --- | --- |
| 输入 shape | `[32, 3, 224, 224]` |
| 角色行数 / 指纹 | 与阶段 A 一致，指纹匹配 |
| teacher 前后向 | 2 batch、2.89 s、22.2 img/s、峰值 2,435 MB、stats 有限 |
| student 前后向（KD + NT-Xent） | 2+2 batch、1.24 s、峰值 3,370 MB、stats 有限 |
| 双视图 | 64 对中 29 对完全相同（0.4531），平均绝对差 0.3879（flip-only 预期） |
| NaN / Inf | 无 |

## 3. 阶段 C：sealed evaluator（在新 release 上重建并测试）

Pilot-B release 未包含 sealed evaluator，本轮在新代码上重新实现并适配：

| 文件 | 作用 |
| --- | --- |
| `novel_discovery/stanford_dogs_sealed_evaluation.py` | 阈值规则、Auto-K、聚类指标、白名单 |
| `scripts/run_stanford_dogs_final_evaluation.py` | `--freeze` / `--release`；`--teacher-epochs` 与冻结记录绑定 |
| `scripts/smoke_stanford_dogs_gpu.py` | 真实数据 GPU smoke |
| `scripts/diagnose_stanford_dogs_teacher.py` | known-only teacher 描述诊断 |
| `scripts/run_pilot_b_arms.ps1` | 四臂顺序训练（单进程，失败即停） |
| `tests/test_stanford_dogs_sealed_evaluation.py` | 18 个合成测试 |

适配点：`build_paired_recipe_template` 在本 release 新增 `teacher_epochs` 参数，冻结记录升级为
`freeze_version = 2`，写入 `protocol_id` 与 `teacher_epochs`，并在解封时校验预算一致；
四臂 checkpoint 路径固定在 `<run>/student_<arm>/student.pt`，teacher 路径为 `<run>/teacher_b/teacher.pt`。

测试：sealed evaluator **18 passed**；Dogs runner 专项 **17 passed**（含 `validate_teacher_checkpoint`
拒绝路径）。阈值规则仍为 `ceil((n+1)×0.95)` 阶统计量（ties 纳入并报经验覆盖率），Auto-K 不接收
真实 K、命中上界标 `search_range_limited`，报告只允许预注册标量字段。

## 4. 阶段 D：Teacher 30 epoch（gate 未通过，停止）

命令：`scripts/train_stanford_dogs.py teacher … --teacher-epochs 30 --device cuda`

逐 epoch（selection = 720 张，每类 10 张；ln 72 = 4.2767）：

| epoch | acc | NLL | ECE | | epoch | acc | NLL | ECE |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 0.0181 | 4.3176 | 0.046 | | 16 | 0.1375 | 5.1491 | 0.371 |
| 2 | 0.0319 | 4.2343 | 0.044 | | 17 | 0.2153 | 3.4474 | 0.234 |
| 3 | 0.0486 | 3.9011 | 0.049 | | 18 | 0.2389 | 3.3676 | 0.194 |
| 4 | 0.0347 | 4.9860 | 0.216 | | 19 | 0.2347 | 3.3246 | 0.219 |
| 5 | 0.0347 | 6.0509 | 0.383 | | 20 | 0.2444 | 3.6663 | 0.254 |
| 6 | 0.0764 | 3.8617 | 0.059 | | 21 | 0.1917 | 4.0147 | 0.322 |
| 7 | 0.0958 | 3.8046 | 0.069 | | 22 | 0.2292 | 4.0064 | 0.331 |
| 8 | 0.0931 | 3.7011 | 0.103 | | 23 | 0.2389 | 3.9642 | 0.348 |
| 9 | 0.0972 | 4.1444 | 0.131 | | 24 | 0.2667 | 4.0687 | 0.340 |
| 10 | 0.1403 | 3.3494 | 0.073 | | 25 | 0.2069 | 4.5981 | 0.398 |
| 11 | 0.1306 | 3.8934 | 0.184 | | 26 | 0.2597 | 4.5318 | 0.389 |
| 12 | 0.1583 | 3.4963 | 0.135 | | 27 | 0.2694 | 4.2852 | 0.380 |
| 13 | 0.1611 | 3.4880 | 0.178 | | **28** | **0.2778** | **4.5585** | 0.387 |
| 14 | 0.2042 | 3.2783 | 0.148 | | 29 | 0.2431 | 4.6780 | 0.424 |
| 15 | 0.1806 | 3.5130 | 0.184 | | 30 | 0.2458 | 4.8232 | 0.442 |

Gate 判定：

- `accuracy > 1/72 = 0.0139`：0.2778 ✅（约为均匀基线的 20 倍）
- `selection NLL < ln 72 = 4.2767`：**4.5585 ❌**（高 +0.2818，约 6.6%）

`teacher_gate.passed = false`，checkpoint 保存为失败证据，runner 抛错并阻断 student。

### 4.1 与 Pilot A 的对比（不能合并成同一组结果）

| | Pilot A（12 ep） | Pilot B（30 ep） |
| --- | ---: | ---: |
| 最佳 selection acc | 0.1250（ep12） | **0.2778**（ep28） |
| 该 epoch NLL | 4.3206 | **4.5585** |
| 该 epoch ECE | 0.167 | **0.387** |
| gate | 失败（+0.044） | 失败（+0.282，更差） |

**Pilot-B 的核心发现**：预算翻 2.5 倍确实把准确率从 12.5% 提到 27.8%，但"按 accuracy 选 checkpoint"
会选到 **过度自信**的后期 epoch（ECE 0.39–0.44），使 NLL 反而更差。也就是说，
**"预算不足"不是唯一原因**；瓶颈在"accuracy 选模 + 无校准"这一组合。

值得注意的是 epoch 17–20 的 NLL 为 3.32–3.67（可过线），但准确率只有 0.235–0.244，
按预注册规则不能选它们。

### 4.2 Known-only 描述性诊断

| 量 | Pilot B |
| --- | ---: |
| head uncertainty mean | 0.137（Pilot A 为 0.938，方向相反） |
| head q05–q95 动态范围 | 0.209 |
| KD 权重 `exp(-u)` 范围 | 0.811 – 1.140 |
| **KD 权重 ESS** | **717.2 / 720 = 99.61%** |
| 误差排序 AUROC | head **0.649** < entropy **0.686** |
| 错误样本数 | 520 / 720 |

与 Pilot A 相反：30 epoch 后 learned head 变成**过度自信**（mean 0.137），权重几乎恒定
（ESS 99.61%），head-uncertainty KD 臂依旧会退化为 standard-KD；而且这次 head 排误差的能力
还不如 entropy。

## 5. 停止与未执行事项

- Student 四臂：**未运行**（`validate_teacher_checkpoint` 会直接拒绝该 teacher）
- 四臂 checkpoint 冻结：未执行
- sealed final evaluation：未执行；final role 未构造、final 标签未读取

## 6. 需要负责人决定

Pilot-B 否定了"单纯加预算即可"的解释，因此下一步不再是继续加 epoch。可选：

1. **接受 Pilot-B 为负结果**：记录"12→30 epoch 提升 accuracy 但 calibration 退化，gate 未通过"，
   暂不进入 student/评价。
2. **批准选模或校准层面的协议修订**（新 protocol id），例如：
   - 按 `known_acc` 与 `NLL` 联合准则选 checkpoint（需预先写明规则与权重）；
   - 在 selection 上做 temperature scaling 后再算 NLL/ECE（校准只用 known 数据，不碰 final）；
   - 加 label smoothing 或降低后期学习率以抑制过度自信。
   以上任一改动都会改变预注册协议，必须负责人批准并重新冻结。
3. **批准先做 teacher-only 诊断扫描**（如每 2 epoch 记录一次校准、或比较 2–3 个 LR），
   仅用于定位"过度自信"的来源，不作为正式结果。

## 7. 产物位置（本机，未入 Git）

```text
runs/dogs_pilot_b/
  data_audit.json
  gpu_smoke.json
  dogs-aed0c44fee00-5c9ab81fa4db/
    pre_registration.json
    teacher_b/epoch_history.jsonl
    teacher_b/teacher.pt            # SHA-256 49976B6E…ED5D084，失败证据
    teacher_b/best_partial.pt
    teacher_b/teacher_record.json
    teacher_b/diagnostics.json
```
