# Stanford Dogs manifest 结构契约审计（2026-12-11）

## 目的

把 Stanford Dogs 外部验证的标签隔离规则落实为训练视图加载前的结构校验。该阶段只检查 manifest JSON 与合成 fixture；不读取真实 Dogs 图像、不启动训练、不访问最终评价标签。

## 变更

- `unlabeled_train_pool` 必须显式声明 `paths_only: true`，仅提供 `paths`，且不得附带 `records`、`labels`、`targets`、类别列表等逐样本或类别标签元数据。
- `final_evaluation` 若存在，也必须是 paths-only 角色；其路径不得与 fit、selection、calibration、student labeled 或 hidden pool 重叠。
- 已知 teacher fit、selection、calibration 三角色必须互斥；student labeled 必须是 fit 的子集；fit 中未标注的已知样本必须纳入 hidden pool。
- 更新 manifest 生成器，使后续生成的 final-evaluation 自动写入 `paths_only: true`。

## 验证与结果

运行：

```powershell
python -m pytest tests/test_stanford_dogs_protocol.py tests/test_stanford_dogs_dataset_audit.py tests/test_stanford_dogs_runner.py tests/test_stanford_dogs_recipe.py -q
```

结果：`36 passed`。

随后对 `splits/stanford_dogs/draft_20261209_manifest.json` 只读取 JSON 并运行结构验证。它按预期被拒绝，原因是旧 draft 的 `final_evaluation` 缺少新要求的 `paths_only: true`。这说明旧 draft 不能直接被冻结或用于训练；它需要在数据使用条件确认、整图输入和类划分正式冻结后，由更新后的审计器重新生成。该步骤未改写 draft，也未读取任何图像。

## 边界

该校验防止正常训练入口误将显式标签字段带入隐藏角色，但不把同一受信任 Python 进程当作对抗性安全边界。实际训练仍须仅经密封 runner 启动，并保持最终评价在 checkpoint、阈值、候选规则与 Auto-K 冻结后才可显式解封。
