# Stanford Dogs Pilot-C 执行交接单

**状态：方案已批准，manifest 已冻结，release commit 已发布，真实数据 GPU smoke 已通过；尚未授权开始正式训练。本交接单可用于获取和准备，正式训练须等负责人另发开始通知。**

## 实验目的

在共享的 known-only 温度校准 teacher 条件下，对比 CE、standard-KD、head uncertainty-KD、MC epistemic-KD 四臂。实验只检验 uncertainty weighting 在该条件下的臂间差异；不能将结果解释为温度校准的因果收益，也不能与 Pilot-B 直接比较性能差值。

## 当前冻结材料与正式执行前事项

负责人已完成方案及 manifest 批准、冻结。当前冻结材料为：

- Draft SHA-256：`3671bff32bdd2dcf3440527619f00eed37ac13ecc6366e68d906078d81d62cdf`
- Frozen manifest SHA-256：`233b97a9a7a755fe5c129b0d059269e29f17eda5563a7d58b7452d53ef00d809`
- Approval record：`runs/dogs_pilot_c_design_v5_20261214/approval_record.json`
- Frozen manifest：`runs/dogs_pilot_c_design_v5_20261214/frozen_manifest.json`
- 已准备 manifest-only AES-256 压缩包：`frozen_manifest_aes256.zip`；archive SHA-256：`3193876fd8dc2cdaa42211a9c6f8f6b0e3c8cb63314cd9e66778c2609e383fce`。它保存在受限运行目录，不在 GitHub；负责人需通过私下渠道发送压缩包，口令另一路发送。
- 执行代码 release SHA：`a808249e3ed4125ed763f7a3fea06dcc13dba4bc`，分支 `codex/wxy-3407-audit`

负责人在正式通知执行前还需：

1. 逐图 manifest 由负责人通过加密压缩包私下发送；压缩包仅含 frozen manifest，密码通过另一渠道发送。不要公开上传逐图 manifest、完整 audit 路径清单、checkpoint 或数据。
2. 负责人通过私下渠道发送 frozen manifest 加密压缩包，并明确正式开始时间。不得使用 draft manifest。
3. 执行人必须 checkout 上述完整 release SHA；不得用其它 seed、manifest、代码版本或 gate 替换本协议。

## 执行人获取材料

- 从负责人指定的 GitHub 仓库分支获取其指定的**完整 release commit SHA**。记录 `git rev-parse HEAD` 与 `git status --short`；工作区必须干净。
- 从负责人私下渠道接收上述加密 manifest 压缩包并使用 7-Zip 解压到安全位置；核对压缩包 SHA-256 和解压后 manifest SHA-256。只用 freeze record 所绑定的 manifest，不得使用 draft。
- 从 [Stanford Dogs 官方发布页](https://vision.stanford.edu/aditya86/ImageNetDogs/main.html)获取 `images.tar`、`annotation.tar` 和 `lists.tar`，解压后应有 `images/Images`、`annotation/Annotation`、`lists`。不需要下载预计算特征文件。
- 在执行环境运行完整数据 audit，生成本次环境自己的 audit JSON；其数据 fingerprint、官方列表、source hashes 必须与 frozen manifest 一致。audit JSON 可能含逐图路径，应按受限材料处理，不上传公开 GitHub。

## 运行前检查

冻结后负责人完成只读 preflight，role rows 与 draft 一致、hidden 无 labels/targets，且 `training_started=false`；还在 release SHA 上完成两批真实数据 teacher/student GPU smoke，包含 `teacher_target_temperature=3.0` 的接口路径，fingerprint 匹配、loss finite、无 checkpoint、无正式训练。汇总见本交接单对应实验日志。以下命令中的 `<DATA_ROOT>`、`<FROZEN_MANIFEST>`、`<AUDIT_JSON>`、`<RUN_ROOT>` 和 `<DEVICE>` 由执行人替换为执行环境对应位置；不要把负责人的本机绝对路径抄入记录。

```bash
git rev-parse HEAD
git status --short
python scripts/audit_stanford_dogs_dataset.py \
  --data-root <DATA_ROOT> --seed 20261208 --output <AUDIT_JSON>
python scripts/inspect_stanford_dogs_training_protocol.py \
  --data-root <DATA_ROOT> --manifest <FROZEN_MANIFEST> \
  --require-teacher-temperature-fit
```

Preflight 必须显示 known classes=72、teacher-fit=4,985、temperature-fit=720、selection=720、student calibration=720、student-labeled=2,483、hidden=7,288；hidden view 的 `has_labels` 和 `has_targets` 必须为 false。manifest SHA、数据 fingerprint、分配和类映射有任一不符，立即停止并联系负责人。

真实数据 GPU smoke 只验证训练 plumbing，不产生正式结果；须先完成 manifest 冻结、preflight、环境和 release SHA 记录，再执行：

```bash
python scripts/smoke_stanford_dogs_gpu.py \
  --data-root <DATA_ROOT> --manifest <FROZEN_MANIFEST> \
  --audit-report <AUDIT_JSON> --seed 20261208 --device <DEVICE> \
  --teacher-target-temperature 3.0 \
  --output <RUN_ROOT>/gpu_smoke.json
```

此 smoke 使用任意正温度 `3.0` 只检查校准缩放调用链；它不是训练所得的 `T_cal`，也不写入 teacher checkpoint。Smoke 必须报告 temperature、fingerprint 匹配、finite=true、未保存 checkpoint、未启动正式训练。任一代码/配方/隔离检查失败就停止，不训练。

## Teacher 阶段

```bash
python scripts/train_stanford_dogs.py teacher \
  --data-root <DATA_ROOT> --manifest <FROZEN_MANIFEST> \
  --audit-report <AUDIT_JSON> --output <RUN_ROOT>/teacher_c \
  --seed 20261208 --teacher-epochs 30 --device <DEVICE> \
  --execute
```

teacher checkpoint 只按 known selection accuracy 选取。训练完成后，程序恢复 accuracy-best checkpoint，只用 selection role 检查 accuracy 是否高于 `1/72`，并在独立 `teacher_temperature_fit` role 上做固定三折 stratified OOF。OOF pooled temperature-scaled NLL 必须严格低于 `log(72)`；每个优化值须有限且未触边。gate 失败时保留失败证据并停止，不运行任何 student arm。gate 通过后程序才在完整 temperature-fit role 上拟合一次固定 `T_cal`，写入 teacher checkpoint 与温度记录。

## 四个 Student 阶段

只有 teacher gate 通过后，依次执行以下四个 arm；共享同一 frozen manifest、teacher checkpoint、seed、student 初始化 seed、训练预算和 selection-only checkpoint 选择：

```bash
python scripts/train_stanford_dogs.py student --arm ce \
  --data-root <DATA_ROOT> --manifest <FROZEN_MANIFEST> \
  --audit-report <AUDIT_JSON> --teacher-checkpoint <RUN_ROOT>/teacher_c/teacher.pt \
  --output <RUN_ROOT>/student_ce --seed 20261208 --teacher-epochs 30 \
  --device <DEVICE> --execute
```

将 `--arm` 和输出目录依次改为：

- `standard_kd` → `<RUN_ROOT>/student_standard_kd`
- `head_uncertainty_kd` → `<RUN_ROOT>/student_head_uncertainty_kd`
- `mc_epistemic_kd` → `<RUN_ROOT>/student_mc_epistemic_kd`

程序从通过 gate 的 teacher checkpoint 读取同一 `T_cal`；只把 teacher KD logits 除以 `T_cal`，之后使用既定 KD temperature=2。teacher uncertainty 权重不因温度而变化；student 推理 logits 保持未缩放。student checkpoint 仍只按 known selection accuracy 选择。四臂 recipe/manifest digest、teacher checkpoint digest 或温度不一致时，停止，不拼接结果。

## Final evaluation

完成四个 arm 并保存所有 checkpoint、recipe、history 和哈希后，先用 freeze mode 生成一次性 sealed freeze record；Pilot-C 命令必须提供 gate-passed teacher checkpoint：

```bash
python scripts/run_stanford_dogs_final_evaluation.py --freeze \
  --manifest <FROZEN_MANIFEST> --run-root <RUN_ROOT> \
  --teacher-checkpoint <RUN_ROOT>/teacher_c/teacher.pt \
  --seed 20261208 --teacher-epochs 30 \
  --output <RUN_ROOT>/freeze_record.json
```

Final labels 仍保持 sealed。只有负责人另行明确安排一次 final release 后，执行人才能运行 `--release`；release 时必须传同一 `--teacher-checkpoint`、manifest、run root 和 freeze record。不得依据 final 指标改温度、选 checkpoint、调阈值、改 Auto-K、删减 arm 或重跑挑选结果。

## 必须交付与保全

执行人交付并保留：release commit 与工作区状态；manifest SHA 和数据 fingerprint；完整命令、环境依赖、GPU smoke、audit/preflight 汇总；teacher 每 epoch history、accuracy-best checkpoint、OOF 各折温度/NLL、最终 `T_cal` 及 gate；四臂逐 epoch history、checkpoint 和 SHA-256；freeze record、运行日志、失败记录（如有）及最终报告。checkpoint、逐图 manifest、含逐图路径的 audit 和 dirty patch 经负责人指定的私下渠道交回；公开仓库只放代码、配置与无敏感逐图信息的汇总记录。

## 停止条件

- 未收到负责人对确切 manifest digest、gate 和正式 release SHA 的确认：不解密后用于训练、不启动训练。
- 数据 fingerprint、manifest hash、roles、known target 映射、source audit、运行环境或 recipe 对不上：停止。
- teacher OOF gate 失败、温度优化失败/非有限/触边：保存日志与失败记录，停止 student。
- smoke、recipe、teacher checkpoint 绑定、标签隔离或 sealed evaluator 检查失败：停止，不访问 final。
