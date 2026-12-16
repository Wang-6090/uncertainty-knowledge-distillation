# CIFAR-100 MC dropout 路径修正准备（2026-12-16）

**最新状态（2026-12-16 更新）：T0/T1 均已在服务器完成 15 epochs，known-only
MC 诊断也已完成。结果仅为单 split、单训练 seed 的开发性诊断；MC MI 未胜过
max-softmax 基线且 ESS 接近 1，暂不进入 MC-weighted student KD。结果与限制见
[`CIFAR100_MC_DROPOUT_SERVER_PILOT_20261216.md`](CIFAR100_MC_DROPOUT_SERVER_PILOT_20261216.md)。**

## 本阶段完成内容

承接根目录 `CIFAR100_KD_FAILURE_AUDIT_20261216.md`，先解决 MC 候选的实现语义问题。
为新实验增加显式的 `--training-feature-dropout` 开关，默认关闭。它控制普通训练时
是否使用与 MC 同一位置、同一概率的特征 dropout；这是可选的新训练配方，不是已经
验证有效的新类发现方法。未读取 CIFAR 图像、未创建 split、未访问 monitor/test、未训练。

此前的代码审计确认：历史普通 forward 的 dropout 不随 `model.train()` 激活，只在
显式 MC/随机前向激活。该事实不能独自解释所有 KD 负结果；教师质量问题的证据仍较强。

## 实现契约

模型新增 `training_feature_dropout`，`build_model` 和 CIFAR 主入口已接线。
`forward` 的随机参数现在可省略，或显式指定 True/False：

| 配方/状态 | 省略 stochastic | 显式 False | 显式 True |
|---|---|---|---|
| 历史默认，train | 关闭 | 关闭 | 开启 |
| 新开关开启，train | 开启 | 关闭 | 开启 |
| 任意配方，eval | 关闭 | 关闭 | 开启 |

这保证常规 evaluation/ODIN 可以保持确定性，MC 调用仍明确使用随机路径。该修正只涉及
特征 dropout，不宣称已实现全 encoder 的 Bayesian dropout。

主入口用法为 `train.py train_teacher ... --training-feature-dropout`，学生只有显式
添加相同开关才在普通训练时启用。传入 teacher checkpoint 时，teacher 的开关从其自身
metadata 恢复，不从学生开关猜测，所以可以在保持学生配方固定时只改变 teacher。

新 checkpoint 保存 `feature_dropout.training_enabled` 与 `feature_dropout.p`；加载时
验证 metadata 类型与概率，恢复 training mode。旧 checkpoint 没有该字段时按历史
MC-only 模式加载；有新字段的 checkpoint 若构造概率不符则拒绝加载。模型参数 key
集合没有变化。命令配置记录新开关，已有 resume 配置指纹机制会纳入该参数。

## 已完成验证

- `tests/test_feature_dropout_contract.py` 与 teacher optimizer、Dogs recipe、Dogs runner
  一起运行：53 passed。
- `tests/test_core_behaviors.py -k 'Checkpoint or UncertaintyKDTarget or Backbone'`：
  44 passed，297 deselected。
- `git diff --check` 通过。

回归内容覆盖历史普通训练不消耗 dropout RNG、新模式训练随机且保留梯度、eval 确定、
显式 False 覆盖、新旧模式 MC 正常、KD MC 保持随机流隔离与 deterministic logits、
有无独立 rejection projector、checkpoint 恢复/旧文件兼容/概率不匹配/非法 metadata、
teacher/student/discover CLI 显式开关。合成测试不证明 accuracy 或不确定性排序变好。

## 下一次实际实验应回答的问题

首先做一个固定的 **teacher-only 配对 pilot**，不是立即重跑所有 KD：

1. Teacher T0/T1 使用同一 CIFAR known 开发数据、预训练初始化、模型 seed、batch 顺序、
   增强、优化器、预算、checkpoint 选择；唯一处理因素为该 dropout 开关关闭/开启。
2. 共用一个已有固定 teacher recipe，不与 LR、BN、backbone、uncertainty loss、温度、
   EMA、输入尺寸变化一起尝试；具体配置在运行前导出并核对差异。
3. 先固定两个 teacher checkpoint，再统一评估 known 分类 accuracy/NLL/Brier、
   MC 互信息与简单 softmax baseline 的教师错误排序，以及 MC 4-pass 的重复波动。
   报告结果和配对差值，不事后选一个更有利的 MC pass 数或打分温度。
4. 教师阶段检查错误样本占据的归一化权重质量。实际 KD 梯度需要学生模型参与，留到
   后续学生阶段分析，不能宣称只训练两个教师就完成了 KD 梯度或迁移验证。
5. 若开关没有改善 MC 信号或明显损害 teacher 分类，不据此进入 student KD。若有值得
   验证的信号，再固定共享 teacher 的 CE / standard-KD / uncertainty-KD 对照。

下面“再审查”记录了准备过程中的缺项，现已由文末的配置导出和实际 preflight 补齐。
本次定位为内部开发诊断，不声称注册了统计显著性/学生晋级判据，也不设置任意
“教师必须达到某个准确率”的门槛。已经使用的 CIFAR test 和 sealed monitor 不再
用于选配方；新的类划分也不自动使旧 test 图像成为未见评估样本。

本阶段修改与记录均在本地，尚无新模型成绩。

## 再审查结论（2026-12-16）

**本节为当时的审查状态，缺项及补齐结果见文末；不作为当前未完成状态。**
前面的计划没有导出两臂完整配置、固定角色有序 hash，也没有完成数据增强随机流的
成对 preflight；因此不能因单元测试通过就声称“公平对照已得到实际验证”。

### 这一步究竟能比较什么

| 比较 | 可以回答 | 不能单独回答 |
|---|---|---|
| T0 训练 dropout 关闭 vs T1 开启，均固定 p=0.2 | 在同一训练配方下，训练时增加 feature dropout 对 teacher 分类和 MC error-ranking 的影响 | 不确定性 KD 是否优于普通 KD；新类发现是否改善 |
| 同一 teacher 的 4-pass MI vs max-softmax error score | MI 是否比简单置信度更能识别该 teacher 的 known 分类错误 | 学生学习效果、未知类聚类能力 |
| 同一 teacher 的固定 3 组 MC seed | 4-pass MI 的重复波动是否很大 | 独立模型 seed 的稳定性或总体显著性 |

Dropout 是普通正则化方法，T1 accuracy 上升也可能只是正则化收益。若要验证
“修正 MC 路径使 uncertainty-KD 更有效”，后续需要 teacher mode（T0/T1）× student
loss（standard/uncertainty）的 2×2 对照，另保留共享 CE 学生参照；学生 dropout 固定。
应比较各 teacher 内的 U−standard，以及二者差值之差，而不是只比较 T1-U 和 T0-standard。
这只是定义可识别的比较问题，当前未启动该五学生阶段，也不预先断言需要开展它。

### 候选共同设置已核对，尚未注册为执行配置

为避免“同一个已有 recipe”含糊，候选参考来源明确为
`runs/team_a_teacher_ema_20261205_s2196/train_teacher_config.json`。
其关键值为 CIFAR-100 known-only、ResNet-34、ImageNet 预训练、64px CIFAR transforms、
batch=64、workers=4、15 epochs、AdamW lr=0.001、encoder lr scale=1、weight decay=0.0001、
dropout p=0.2、alpha_unc=0.1、confidence target、BN stats 不冻结、encoder 不冻结、
paired teacher loader RNG 开启、EMA decay=0.99。共同配置中的所有其它损失权重也须一致。
如果采用该候选，主比较固定使用 online teacher 的 known-selection accuracy-best checkpoint；
EMA checkpoint 不参与选优，不能看到结果后临时切换。

这份历史配置只用于锁定共同 recipe 的候选数值，不意味着 seed2196 的旧 validation/
monitor 可直接用作新的独立确认。最终运行前仍须导出完整 T0/T1 配置，明确本次
known train/selection/diagnostic 角色和历史使用记录，并审计 ordered source hash。
若复用旧 known-development 数据，只能标注 exploratory development pilot。

### 必须补齐的配对 preflight

1. 两臂从同一初始化 state/hash 开始；数值配置差异仅有 training_feature_dropout，
   输出目录和记录标识等操作字段单列。输入尺寸、优化器、BN、EMA、alpha_unc 均不得变化。
2. 固定同一批顺序、worker seed 和增强后的输入；开启模型 dropout 会消耗额外随机数，
   “同 seed”本身不能保证所有输入相同。使用 paired loader generator 和隔离 worker，
   对若干增强后 batch 比较 hash；CPU/num_workers=0 的流程尤其不能未经核验声称成对。
3. MC 比较固定 teacher.eval()、4 passes、相同 3 个 MC seed、相同样本顺序；防止更新 BN。
   rank/weight 诊断不使用 novel/test 标签，不按结果改变 pass 数、温度或选点规则。
4. 明确 accuracy/NLL/排序指标只是开发诊断，或者事先定义有精度依据的确认判据。
   目前“明显损害”只是文字方向，不是已经定义好的数值晋级标准。

### 本次补充的真实骨干验证

此前契约测试主要使用 identity encoder，不能代替真实 ResNet 集成验证。本次增加：
无预训练、随机输入的 ResNet-18 前向/反向，实际 encoder 参数梯度有限且非零；
eval 前向确定、4-pass MC 有限、MC 不更新 BN buffers；另加 p=0 的负对照，确认
开关不改变初始化且不引入额外权重更新差异。
`tests/test_feature_dropout_contract.py` 本次 17 passed（含 2 项新增）。
这是真实计算路径验证，不涉及 CIFAR 实际成绩，不能替代上述数据配对 preflight。

## 配置及真实 preflight 补齐结果（同日）

### 已交付的文件

- 根目录 `CIFAR100_MC_DROPOUT_T0_CONFIG.json`：完整的 teacher 参数，训练 feature dropout 关闭。
- 根目录 `CIFAR100_MC_DROPOUT_T1_CONFIG.json`：完整的 teacher 参数，训练 feature dropout 开启。
- `scripts/prepare_cifar100_dropout_pair.py`：配置导出、只检查不训练的 preflight、以及显式
  `--fit-arm ... --execute` 的训练入口。配置文件是完整参数快照，不依赖执行人另找旧 runs 配置。
- 实际证据：`runs/cifar100_dropout_teacher_dev_20261216/preflight.json`。

两份配置除 `training_feature_dropout` 外，仅输出目录 `work_dir` 和输出文件
`teacher_ckpt` 不同。尤其修正了历史源配置中指向公共 `runs/teacher.pt` 的输出路径：
现在分别写入各臂目录，避免相互覆盖。没有把历史 best_epoch/准确率等结果字段复制成配置。

### 固定的数据角色和适用范围

| 项目 | 本次固定设置 |
|---|---|
| 数据 | CIFAR-100 官方 train source 中 seed2196 的 60 个已知类 |
| Class split | `splits/semantic_hard/seed2196/cifar100_60_40_semantic_hard.json` |
| 模型初始化 seed | 2196，两臂相同 |
| known train | 27,000 行，历史 random 90% 划分 |
| checkpoint selection | 3,000 行，其余 known train-source 图像；与拟合行互斥 |
| error-ranking/权重诊断 | 同一 3,000 行 selection；明确是探索性诊断，不冒充独立资格集 |
| teacher 主来源 | online teacher 的 selection accuracy-best；不按结果切换 EMA |
| 预算 | 每臂固定 15 epochs，batch64，4 workers；其它参数见完整 JSON |
| MC 评分 | 固定 4 passes；MC seed 为 2026121601、2026121602、2026121603 |
| 打分概率 | raw teacher logits，温度 1；不做温度拟合或扫描 |
| 主要诊断 | 分类 accuracy/NLL；MI 对错误的 AUROC 与 `1-max_softmax` 同样本配对比较 |
| 辅助诊断 | Brier、MC 重复波动、错误样本权重占比；不计算学生 KD 梯度 |
| 晋级 | 本次不设自动晋级学生/发现实验的规则；结果先形成开发报告 |

这些 known 数据在历史研究中使用过，selection 还参与本次选点，所以结果只能属于
内部开发 pilot。不能声称新的独立确认，也不能把 teacher-only 改善直接写成 KD 收益。
没有构造 CIFAR test、unknown view 或 sealed monitor。

### 真实执行的检查

已执行配置导出和 preflight，返回 `preflight_passed=true`：

- 两臂完整初始化 state SHA-256 一致：
  `5b6b549f354e5f11a4278785a3f7d061f7ccc57d9546ee7ea8539689049bac49`。
- train/selection 来源互斥；各自有序身份 SHA-256 为
  `0ec6b79139ce97f5165408258a94f4b55f348bcb7e69eadbb948314603133c19` 和
  `f7f8bac5d4400f8bc3b58b6f635edc1318e05176d57b17f79a2f3d2b7f999e34`。
- 在真实 4-worker loader 上，每臂模拟两次 loader 启动，每次校验 3 个增强后 batch；
  12 个 batch 记录（每臂 6 个）的同位置输入/标签/身份 hash 完全匹配。
- 两臂使用真实预训练 ResNet-34 在 RTX 4060 Laptop GPU 前向；batch 之间实际消耗
  各自的模型 dropout 随机流，输入仍匹配。logits 均有限；optimizer steps=0，无 checkpoint。
- 同时绑定了配置、split、CIFAR train 文件、预训练权重和代码摘要。训练入口发现这些
  材料改变或本臂目录已存在即拒绝，不允许悄悄混用配置或覆盖模型。

这一 preflight 验证的是有限批次的接线、初始化和增强输入配对，不是完整 15 轮的
重现证明；训练时还需要保留 history、配置、checkpoint 和运行日志。

新增配置/preflight 失败分支测试与 dropout 契约测试一起运行：**26 passed**。
涵盖额外处理因素、额外损失、公共 checkpoint 输出、旧配置覆盖、增强输入不匹配、
初始化摘要变化等。没有因此声称模型指标提高。

### 确切命令

在仓库根目录执行，只做检查的命令为：

```bash
python scripts/prepare_cifar100_dropout_pair.py --preflight
```

已生成的 preflight 证据不覆盖。若需复核，用 `--preflight-record <新的JSON路径>`
保留新证据；必须确保所用记录绑定当前配置和代码。

后续真正训练时分别执行以下命令；**本阶段没有执行这两条**：

```bash
python scripts/prepare_cifar100_dropout_pair.py --fit-arm t0 --execute
python scripts/prepare_cifar100_dropout_pair.py --fit-arm t1 --execute
```

每臂应交付 `teacher.pt`、完整 epoch history、实际命令/config、运行环境和日志；
EMA 文件只保全，不用于主比较选优。先固定两臂模型，再做已经写定的 known-only 诊断。

## 启动记录（2026-12-16 11:35，Asia/Shanghai）

收到负责人“那现在启动吧”后，复核 preflight 代码绑定与 GPU 状态，启动 T0。
当前执行队列为 T0 完整 15 轮成功退出后，再自动启动 T1 完整 15 轮；任一臂失败时
停止队列，不跳过失败继续拼接结果。此记录只表示已经启动，不表示训练或诊断完成。

日志为运行根目录中的 `t0_training.log` 和 `t1_training.log`；后者只在 T1 启动时创建。
两臂均使用已导出的配置。没有更改参数、重选数据、启动学生 KD 或访问 test/monitor。

12:21:52 按负责人要求将进程树挂起暂停；T0 已完成 13 轮，第 14 轮未结束，T1 未启动。
此为保留 RAM 的挂起，尚无磁盘续训 checkpoint；重启/结束进程会丢失未保存状态。
恢复核验顺序见根目录 `CIFAR100_TRAINING_PAUSE_20261216.md`。

16:07 检查发现此前挂起进程均丢失，无可恢复 checkpoint；保留旧日志并按原配置重跑。
17:29 再次按负责人要求停止：T0 已完整完成 15 轮、保存 online 最佳 epoch13（60.33%）
及 history；T1 已完成 3 轮，无 checkpoint，下次须从头重跑 T1。当前不再使用内存挂起。
完整比较与 MC 诊断尚未完成，细节见同一暂停记录。
