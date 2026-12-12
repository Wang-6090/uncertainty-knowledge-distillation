# Stanford Dogs draft manifest 刷新（2026-12-12）

根据用户对“Dogs 应该可以用于研究”的初步判断，继续准备本地候选数据协议。该意见作为方向输入记录；Stanford/ImageNet 官方图片许可条款仍未从公开来源核实，因此输出维持 `draft; no training authorized by this manifest`，不视为许可证明或训练授权。

使用更新后的 `scripts/audit_stanford_dogs_dataset.py` 重新扫描本地 Dogs 图像字节并生成两个新文件，未覆盖旧 draft：

- 本地 manifest：`splits/stanford_dogs/draft_20261212_manifest.json`
- 本地 audit：`splits/stanford_dogs/audit_20261212.json`

manifest SHA-256：`e178ad03fac527856588d08f707beefd271fd95154ff7059ce67a5538a4055e3`。

验证通过 `validate_training_manifest`。新旧 draft 的 class partition digest 一致；safe train/test 行数为 `11,931 / 8,523`；known/novel 类数为 `72 / 48`；teacher fit/selection/calibration/student labeled/hidden pool 行数为 `5,732 / 720 / 720 / 2,858 / 7,633`。hidden pool 与 final evaluation 均声明 `paths_only=true`，且 final paths 不与训练角色重叠。

该步骤只做数据完整性/重复项审计、路径角色生成和 JSON 契约验证；没有训练、推理或读取终测标签来选择协议。两个生成文件保留在本地数据工作目录，没有加入 Git。
