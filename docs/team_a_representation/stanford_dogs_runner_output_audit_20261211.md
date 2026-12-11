# Stanford Dogs sealed runner 输出面审计（2026-12-11）

## 目的

确保未来训练前的 dry-run 只写入复现实验所需的训练侧协议，不把最终评价、novel 标签、oracle-K 或不必要的机器路径保存到 pre-registration。

## 结论

- 预检输出保留 manifest SHA-256、训练侧行数、known 类数与 hidden view 的无标签断言；移除了绝对 manifest 路径。
- `write_dry_run_report` 现在只接受固定五项顶层结构：模式、training 标记、readiness、三臂 recipe 和 sealed run identity。
- readiness 采用精确白名单；插入 `novel_classes` 等字段会被拒绝。
- recipe 校验拒绝未声明字段，保持三臂仅在 KD mode/weight 上不同，且固定 from-scratch、known-only checkpoint selection、Auto-K 和 sealed evaluation。

## 验证

```powershell
python -m pytest tests/test_stanford_dogs_protocol.py tests/test_stanford_dogs_recipe.py tests/test_stanford_dogs_runner.py tests/test_stanford_dogs_dataset_audit.py -q
```

结果：`37 passed`。新增测试同时覆盖：预检输出不含 manifest 路径、dry-run 写入拒绝 novel 元数据、合法报告可一次性创建 pre-registration 文件。

本阶段未读取真实 Dogs 图像、未访问最终评价、未训练或推理。它只收紧未来 runner 的文件输出边界，不产生任何方法效果证据。
