# Stanford Dogs manifest 重生成审计（2026-12-12）

使用当前 `scripts/audit_stanford_dogs_dataset.py` 在临时目录对本地官方 Stanford Dogs 数据做了一次只读重生成。输出没有覆盖旧的 `splits/stanford_dogs/draft_20261209_manifest.json`，完成结构检查后已清理临时目录。

重生成结果：120 类、20,580 张图；精确内容安全分区保留 train 11,931、test 8,523；候选划分仍为 72 known / 48 novel；teacher fit、selection、calibration 分别为 5,732 / 720 / 720；hidden pool 为 7,633。类别 partition digest、安全 train/test 行数均与旧 draft 一致。

更新后的 manifest 自动写入 `unlabeled_train_pool.paths_only=true` 和 `final_evaluation.paths_only=true`，并通过 `validate_training_manifest`。旧 draft 的唯一结构差异是缺少 final evaluation 的 `paths_only` 字段，因此不能直接冻结；重新生成不会改变当前 draft 的类别或安全分区摘要。

本阶段读取了本地 Dogs 图像字节用于既有精确重复审计，但没有构造模型、访问模型输出、训练、推理或读取最终评价标签用于决策。
