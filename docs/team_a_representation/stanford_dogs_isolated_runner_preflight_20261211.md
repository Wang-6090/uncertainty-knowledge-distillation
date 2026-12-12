# Stanford Dogs 独立 runner 前置实现记录（2026-12-11）

## 目的与边界

为将来可能获得授权的外部细粒度验证准备可审计的数据入口，不启动任何 teacher/student 训练，也不读取真实 Dogs 的图像像素、novel 标签或最终测试标签。本阶段只实现和测试 manifest 驱动的训练侧视图构造。

## 已完成

- 新增 `novel_discovery/stanford_dogs_protocol.py`：默认拒绝非 `frozen` manifest；draft 只能通过显式 `require_frozen=False` 用于只读开发审计。
- loader 只返回 teacher-fit、known selection、known calibration、student-known-labeled 和 student-hidden 五个训练侧视图；不返回 final evaluation，也不向调用方暴露 novel class 列表。
- 支持实际 draft 的 `unlabeled_train_pool.paths_only` 格式。hidden view 没有 `targets`/`labels` 属性；pipeline adapter 对其仅填充固定 `-1` 哨兵值，绝不从路径推导 novel target。
- known adapter 输出现有 `train_one_epoch_teacher` / `train_one_epoch_student` 可接受的 `(image, target, raw_target, is_known, source_index)` 五元组。hidden adapter 也遵守元组形状，但 target/raw target 固定为 `-1`，`is_known=0`。
- 新增合成数据测试。`tests/test_stanford_dogs_protocol.py` 与既有 Dogs 审计/图像视图测试共 **23 passed**；还覆盖 draft 拒绝、角色重叠拒绝、纯路径 hidden pool 和 batch 标签边界。

## 对真实 draft 的只读兼容性核验

以显式开发审计开关构造本地 draft 的训练侧 view，未索引任何图像：known classes `72`；teacher-fit `5,732`；selection `720`；calibration `720`；student labeled `2,858`；hidden pool `7,633`；hidden view 不含 target 属性。默认加载确实拒绝该 draft，因此该核验不授予训练权限。

## 尚未完成且不能跳过的条件

1. Stanford Dogs / ImageNet 图像使用条件仍未得到可追溯的明确确认。
2. manifest 状态仍为 draft；72/48 类划分和整图输入协议尚未正式冻结。
3. 还未实现 teacher checkpoint 选择、student 配对训练、Auto-K 评价 runner 或 sealed final-evaluation loader。final evaluation 必须作为与训练侧不同的、显式解封的入口。
4. 因图像来源可能与 ImageNet 重叠，真实外部验证应使用 from-scratch teacher；不得复用 ImageNet 预训练 teacher。

结论：数据协议接口已具备继续开发的工程基础，但没有产生任何真实训练、未知检测、Auto-K 或新类聚类结果，也不应被表述为实验完成。
