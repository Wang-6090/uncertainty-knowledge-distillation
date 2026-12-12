# Stanford Dogs final evaluation 入口边界审计（2026-12-12）

本阶段检查训练侧 runner 与 final-evaluation loader 的调用边界。训练侧只构造 teacher-fit、selection、calibration、student-labeled 和 hidden views；最终评价 loader 是独立入口，要求显式 `release=True`，manifest 状态以 `frozen` 开头，并通过同一套角色校验。

本次发现并修复了一个实际绕过点：final loader 原先直接读取 `final_evaluation.paths`，没有独立执行 paths-only 和角色互斥校验。现在它会拒绝缺少 `paths_only=true` 的 final role、拒绝标签元数据，并拒绝与任一训练角色重叠的路径。

验证结果：Dogs protocol、recipe、runner 专项测试 `25 passed`；核心行为测试此前 `339 passed`，仅保留既有 tensor-to-scalar warning。测试使用合成目录和 manifest，不读取本地真实 Dogs 图像，不启动训练或推理。

本阶段结论：final evaluation 的代码入口边界已经闭合到“冻结 manifest + 显式 release + 角色互斥”三项条件。数据许可、整图输入方案和正式 manifest 冻结仍是外部验证的前置条件。
