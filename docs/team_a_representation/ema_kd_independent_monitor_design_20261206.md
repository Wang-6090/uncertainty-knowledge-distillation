# EMA-KD 学生独立监控集下一阶段设计（2026-12-06）

## 动机

seed 2195/2196 的 CE 与 EMA-KD checkpoint 均按同一 known-validation accuracy 选点；事后发现两 seed 的
EMA-KD NLL/ECE 都较高，但现有训练历史没有逐 epoch 概率质量指标。因此仅凭已选 checkpoint 无法分辨这
一概率质量回退能否在未参与选择的已知样本上复现。下一次的核心目标是检验独立泛化，而不是用 monitor
选择轮次。旧 split 已到停止门槛，
本设计不授权在其上继续训练、调参或进入 discovery。

## 后续实验建议（尚未注册/运行）

在下一组全新的 semantic-hard known/novel 类别 split 上，先将 30,000 个已知类 CIFAR-100 训练图像按类
分层，固定为 27,000 train、1,500 checkpoint-selection、1,500 sealed monitor（每已知类分别为
450/25/25）。这保留现有 27k 训练预算，并令选择集与 monitor 不重叠。teacher 和 student 共用完全相同的
图像角色；monitor 不参与 teacher/student checkpoint 选择、不参与阈值/校准拟合，所有训练结束且 checkpoint
冻结后才对最终选出的 checkpoint 作一次已知类评估。新 split、源索引列表和哈希必须在训练前注册。

建议做三臂配对复核：CE-only、standard KD + 同一 fresh teacher 轨迹中的 online checkpoint、standard KD +
该轨迹的 EMA checkpoint。固定初始化、数据顺序、增强、四轮 student budget、温度和已验证 recipe；不扫描
KD 权重或温度。最近三 split 的 fixed-logit ensemble 回顾审计对 EMA 的优势不稳定，按原停止结论暂不把
ensemble 纳入新实验，避免把未通过复现门槛的方向塞进确认性筛查。沿用已登记的 screening gates，所有
student 的 known-validation accuracy 只在 1,500 selection 样本上选点；sealed monitor 上报告各臂
accuracy、NLL、Brier、固定 15-bin ECE 与表征几何，主比较为 EMA-KD 相对 CE-only 的 NLL/accuracy/geometry，
online-KD 是机制参照。若 NLL 超过预登记非劣界，则停止 transfer，不进入 unknown/test/discovery；通过也只
表示有资格另行注册 discovery，不等于证明新类发现收益。

## 实现前置条件与阻断项

当前 `build_known_only_teacher_bundle` / `build_known_only_student_bundle` 只返回 27k/3k train/validation；
teacher/student 的 known-only guard 还明确禁止 calibration/额外保留集。现有 EMA transfer runner 假定完整
3,000 validation 用于 accuracy checkpoint selection。因此不能仅通过把现有 validation 传给 calibration
参数，就声称得到未触碰的 monitor：训练 bundle 和 runner 目前没有保存、校验三方样本角色的端到端接口。

开始新训练前需在独立、opt-in 的数据/runner 路径实现并通过 dry-run：

1. 以 CIFAR 原始 train source key 构造 train/selection/monitor 三组；验证每类计数分别为 450/25/25，三者
   source key 两两不交，组合覆盖 30,000 known 样本。
2. teacher 和三臂 student 的 train/selection/monitor source-key 哈希完全一致；selection 只被训练过程用于
   checkpoint 选择，monitor 不被任何训练、选择、阈值或 calibration 代码读取。
3. 当前主要终点只对每臂最终按 selection accuracy 选出的 checkpoint 计算一次 monitor NLL/Brier/ECE；
   不逐轮查看 monitor，不据 monitor 做早停、改配方或重选 checkpoint。若之后要研究概率质量轨迹，须另立
   明确的监控设计并承认重复观测对封存集独立性的影响。
4. 输出协议写明 monitor 首次读取时点、checkpoint-selection 指标、预注册非劣界、checkpoint 与 split/source
   hashes；对现有 2195/2196 结论只作背景，不合并计算或把它们纳入独立确认统计。

在上述接口和审计测试完成前，不创建 seed 2197、不训练新 teacher/student，也不访问 unknown/test/discovery。
这份文件是下一阶段设计说明，不是已执行实验的预注册记录。

## 本轮状态

只读代码审查确认了当前 bundle/runner 的数据边界与上述限制；未创建 split、未改变代码、未训练或评估模型。
`ema_kd_encoder_gradient_scale_audit_20261206.md` 另补充了标准 KD 中诊断性 `kd_weight_*` 与实际损失权重
不等价的实现说明。

## 后续状态更新（2026-12-06）

本设计已由 [`ema_kd_sealed_monitor_transfer_seed2197_protocol_20261206.md`](ema_kd_sealed_monitor_transfer_seed2197_protocol_20261206.md)
进入独立实现、预注册和执行阶段；seed 2197 已完成，并且未通过 EMA-KD 相对 CE-only 的 accuracy 与 NLL
非劣门。具体结果、数据隔离核验和停止结论以该执行协议为准。本设计末尾的“未创建 split/未训练”仅描述
设计文件撰写时的状态，不再代表当前实验状态。按 seed 2197 注册的停止规则，不在本 monitor 上追加诊断、
校准或训练，也不进入 discovery；新方向须有新假设、新注册和未使用的数据角色。
