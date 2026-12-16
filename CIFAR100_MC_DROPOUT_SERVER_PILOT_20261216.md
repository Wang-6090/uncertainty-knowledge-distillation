# CIFAR-100 MC Dropout 教师配对服务器试验（2026-12-16）

## 目的和协议

验证将训练阶段特征 dropout 与 MC 推理路径对齐后，是否改善 CIFAR-100 known-only
teacher 的分类/概率质量及 MC epistemic 对分类错误的排序。该 teacher-only pilot
不直接检验学生 KD 收益或新类发现效果。

- 分支/代码：`codex/wxy-3407-audit`，提交 `d867022`。
- 环境：AutoDL，RTX 2080 Ti（容器向 PyTorch 报告 22,528 MiB），PyTorch
  `2.5.1+cu124`，torchvision `0.20.1+cu124`；12 vCPU、45 GB RAM。
- 数据角色：CIFAR-100 官方 train source 的 27,000 known-train 行及互斥的 3,000
  known-selection 行；seed/model seed `2196`，semantic-hard 60/40 split。
- 两臂共同设置：ImageNet 初始化 ResNet-34、64px CIFAR transform、batch 64、15
  epochs、相同初始化/增强顺序/优化配置。唯一配方因素为 `training_feature_dropout`：
  T0 关闭，T1 开启。配置、划分、初始化、配对增强输入的 preflight 均通过。
- 训练和 checkpoint 选择只使用 known 数据；checkpoint 按 known-selection accuracy
  选择。诊断在同一 3,000-row selection role 上固定运行 4-pass MC，使用三个随机种子
  `2026121601`、`2026121602`、`2026121603`。未构造 test/unknown/monitor view。

两臂均完成 15/15 epoch 并保存 online teacher、history 和配置。T0 best epoch 15，
selection accuracy `0.591333`；T1 best epoch 9，selection accuracy `0.611667`。
T0 有一个训练进程在 checkpoint 保存后曾被暂停；记录显示最终 checkpoint/history
完整，挂起进程后来退出。T1 一份主进程及四个 DataLoader worker 完成运行；没有证据显示
多份 T1 同时占用 GPU。服务器终端的进度条回车控制符显示混乱，不改变已落盘日志与权重。

## 结果

| Known-selection 指标 | T0：训练 dropout 关 | T1：训练 dropout 开 | T1−T0 |
|---|---:|---:|---:|
| accuracy | 59.13% | 61.17% | +2.03 pp |
| NLL | 1.9741 | 1.4862 | −0.4879 |
| Brier | 0.5998 | 0.5296 | −0.0702 |
| teacher error rate | 40.87% | 38.83% | −2.03 pp |
| MI error AUROC，3 个 MC seed 均值 | 0.7786 | 0.7951 | +0.0166 |
| max-softmax error AUROC | 0.8277 | 0.8240 | −0.0037 |
| MI AUROC − max-softmax AUROC | −0.0491 | −0.0288 | +0.0202 |
| normalized MI 均值 | 0.01451 | 0.00593 | — |
| `exp(-MI)` 权重标准差，3 个 MC seed 均值 | 0.02735 | 0.00653 | — |
| 权重 ESS fraction，3 个 MC seed 均值 | 0.99925 | 0.99996 | — |

Accuracy/NLL/Brier 在同一 selection role 上，且该 role 参与 checkpoint 选择，属于
开发性选点结果，不能作为独立泛化估计。3 个 MC seed 是对同一 checkpoint 的重复随机
推理，不是 3 个独立训练 seed。未做显著性推断。

## 解释与决策

1. 在本次单 split、单训练 seed 上，T1 的 known-selection 分类和概率质量描述性优于
   T0，说明训练期 dropout 是值得继续独立验证的 teacher 正则化候选；不能据此断言它
   改善 uncertainty-KD 或新类发现。
2. 两臂的 MC MI error AUROC 均低于简单 `1-max_softmax` 基线。T1 缩小了差距，但没有
   反超基线。当前证据不支持把 MC MI 作为比 max-softmax 更可靠的错误排序器。
3. 两臂权重 ESS fraction 都接近 1，尤其 T1 为 `0.99996`；因此 `exp(-MI)` 几乎是
   均匀权重，作为 KD 样本重加权信号很弱。训练 dropout 即使改善分类，也没有让这条
   MC-weighting 路径显出有力区分度。
4. **暂不据此启动 MC epistemic uncertainty-KD 学生实验。** 若要继续，应先用未参与
   checkpoint 选择的独立 known 角色/新训练 seed 复核 T1 分类和 MI 排序，并与
   max-softmax 等简单基线比较；在不确定性信号有可重复、非近均匀的区分度前，不投入
   成套学生臂训练。该决策是成本控制建议，不是预注册的统计 gate 或总体方法否定。

## 服务器产物和限制

服务器项目目录 `runs/cifar100_dropout_teacher_dev_20261216/` 中保留：

- `preflight.json`
- `t0/teacher.pt`、`t0/train_history.json`、`t0/train_teacher_config.json`
- `t1/teacher.pt`、`t1/train_history.json`、`t1/train_teacher_config.json`
- `t0_training.log`、`t1_training.log`
- `teacher_pair_diagnostics.json`、`teacher_pair_diagnostics.log`

后续关停/释放服务器前，应将上述复现实验材料复制回负责人保存的受控位置；权重、
日志和运行数据不提交公开 Git。诊断运行只读取 known selection，报告范围为
`known_selection_development_diagnostics_not_independent_confirmation`。PyTorch 在加载
本地 checkpoint 时输出 `weights_only=False` FutureWarning；此次本地生成的可信权重
成功加载，该提示不代表运行失败。
