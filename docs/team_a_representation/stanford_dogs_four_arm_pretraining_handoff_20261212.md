# Stanford Dogs 四臂实验训练前交接单（2026-12-12）

## 目的

在 Stanford Dogs 本地候选数据上验证“不确定性加权蒸馏是否改善新类发现”，并把 head 与 MC epistemic 权重来源放进同一可解释对照。该任务沿用开题/中期的 GCD 边界：已标注 known 监督 + 无标签训练池表征学习 + Auto-K discovery。未知类别真实标签只用于最后一次 sealed 评价。

## 四臂与唯一区别

| arm | known CE | standard logits KD | uncertainty weighting | unlabeled two-view NT-Xent |
|---|---:|---:|---|---:|
| CE | 开 | 关 | 关 | 开 |
| standard-KD | 开 | 开 | 关 | 开 |
| head uncertainty-KD | 开 | 开 | learned teacher head | 开 |
| MC epistemic-KD | 开 | 开 | 4-pass MC epistemic | 开 |

所有 KD 使用同一冻结 teacher 的确定性 logits、温度 2、相同 `alpha_kd=1`；两种 uncertainty 权重均为 mean-normalized `exp(-u)`。四臂共享 split、teacher checkpoint、seed-specific student initialization、训练预算、优化器和输入变换。MC 的随机数流与学生训练 RNG 隔离。除了 `alpha_kd`、`kd_mode`、`kd_uncertainty_source`，配置差异必须为空；dry-run 保存完整配置、共享配置 hash 和 treatment 表。

## 候选训练配置（交给执行人前需通过 dry-run）

- Teacher：ResNet-34，随机初始化，224 整图输入；仅 `teacher_fit` role；AdamW，lr `1e-3`，weight decay `1e-4`，batch 32，12 epochs；known CE + confidence uncertainty alignment（`alpha_unc=0.1`）；selection 仅用独立 known selection accuracy。Selection 720 行；calibration role 不参加训练或选模。
- Student：ResNet-18，随机初始化；known `student_known_labeled` role 上 CE/KD；`unlabeled_train_pool` 上无标签双视图 NT-Xent（`alpha_discovery=0.1`、temperature `0.2`）；AdamW，lr `1e-3`，weight decay `1e-4`，batch 32，20 epochs。关闭 rejection head/损失、SupCon、prototype、joint discovery 家族、候选筛选及其他 auxiliary，保持对照单因素。由于底层训练函数存在非零 joint-objective 默认系数，runner 必须显式传零。
- 训练 role 数量由冻结 manifest 读取；当前 draft 的 known=72、novel=48，teacher-fit=5,732、selection/calibration=720/720、student-labeled=2,858、unlabeled pool=7,633。若 manifest digest/角色数不同，必须停止并重生成配方，不可静默沿用。
- 预处理：full frame，不读 bbox；等比例缩放+居中补边至 224，训练随机水平翻转，ImageNet mean/std 归一化。
- 发现：固定 `max_softmax` 已知分类分数，使用独立 calibration role 拟合 95% known-coverage threshold；detector rejection 作为候选池，不净化；student `projection_pca`（32 维，沿用当前实现的 whitening、不额外 normalize）+ KMeans (`n_init=10`, seed 42)，silhouette 在 K=2–50 自动选 K。整个决策不读取 novel 数或 labels。结果报告 known accuracy、AUROC/AUPR/拒识率、候选覆盖与污染、Auto-K 误差、ACC/NMI/ARI。该评价 recipe 已写入四臂共享配置校验；最终 evaluation runner 尚未实现，未解封 final labels。

这些超参是负责人接受用于 pilot 的候选协议，不是 Dogs 上确认过的最优值；架构、epoch、优化器、学习率、`alpha_unc`、NT-Xent 的 `alpha_discovery/temperature` 尤其如此。训练员不得现场调参；若 known-only teacher sanity gate 或运行稳定性失败，保留失败记录并报告，不转向未知标签挑模型。负责人已接受当前 flip-only 弱增强用于 pilot；仍需真实数据上的不训练 view-diversity smoke，且不得现场替换增强。

当前 selection 是每个 known 类 10 张；teacher/student 在相同 selection 上跨多个 epoch 选最大 accuracy，best 值受重复试选影响，只能用于 pilot checkpoint selection，必须保留逐 epoch 曲线与逐类计数。sanity gate 复用该数据，不能作为独立质量验证；全类预测覆盖只作诊断。负责人已接受 pooled split-conformal 95% known-coverage 阈值规则，算法见任务单；sealed evaluator 仍须实现并通过合成测试后才能解封评价。

## 建议分阶段执行

### 阶段 1：数据与环境 preflight（不训练）

1. 核对学校/导师对本地学术训练的意见；记录 Stanford Dogs/ImageNet 来源说明。图片、checkpoint 不进 Git/远端。
2. 对最终冻结 manifest 运行审计，检查 digest、路径重叠、known/novel 划分、角色计数、hidden/final paths-only。
3. 在 GPU 上用合成 batch 运行 ResNet-34 teacher + ResNet-18 student 前向/反向，检查双模型显存、NaN、吞吐和数据 loader；真实图像最多 smoke 1–2 个训练 batch，不保存 checkpoint、不访问 selection/calibration/final 标签。
4. dry-run 必须显示 teacher 和四臂完整配置及唯一 treatment 差异；输出目录新建且由 manifest+recipe digest 命名。

通过后进入阶段 2；任一 role、digest、显存或 config 差异错误则停止修复，不开始正式训练。

### 阶段 2：Teacher fit 与质量门

只用 `teacher_fit` 训练，逐 epoch 在 `selection` 计算已知分类指标并按 known accuracy 保存 best checkpoint。训练日志不含 novel/test 标签、分数或指标。冻结后报告 selection accuracy、NLL/ECE、类别覆盖、权重动态范围与已知 teacher-error 排序诊断；后几项作为 teacher 描述诊断，不据此选择 uncertainty source。

Teacher 只设最低限度的 known-only sanity gate：selection accuracy 高于 `1/K` 均匀猜测、selection NLL `< log(K)`、selection 覆盖全部 known 类；训练/梯度非有限、head 维度不匹配、checkpoint/manifest/seed/class list 不匹配同样停止。这里不再使用 `20%` 绝对准确率线，因为该数字没有 Dogs 或项目协议依据。这个 gate 只排除未显示高于均匀基线或数值异常的 teacher，不代表“teacher 足够好”或验证不确定性有效；需报告 accuracy/NLL/ECE，不能用 novel/test 结果补救或选 teacher。

通过后将同一个 teacher checkpoint hash 用于四臂；否则四臂实验不启动。

### 阶段 3：Student 四臂训练

每个 seed 先生成四份配置并自动验证差异；同 seed 四臂初始化相同。CE/standard/head/MC 顺序固定或每 seed 随机化并预先记录。逐 epoch 记录 known selection accuracy、CE/KD/discovery loss、KD 权重均值/标准差/ESS、耗时和峰值显存。只按 known accuracy 选 student checkpoint。运行失败保留日志并换新 run-id；禁止覆盖目录或静默复用旧 checkpoint。

### 阶段 4：冻结与 sealed final evaluation

冻结四臂 checkpoint、输入、候选 score、Auto-K 搜索规则、聚类器/seed、评估指标与代码 commit 后，才由独立 evaluation entry 显式解封 final role 一次。评估脚本只输出汇总 metrics；任何基于 final labels 的 per-class 诊断必须另存隔离文件，不得回流选参。先逐 seed 报告，再做 paired delta/区间，不将单 seed pilot 称为确认结果。

## 现有代码状态与交接边界

- 已有：manifest-gated role loader、known/hidden pipeline batch adapter、hidden label isolation、full-frame transform、四臂 candidate recipe validator、KD logits/weight source 解耦和 MC RNG 隔离、dry-run arm-diff summary。
- 已完成：负责人确认本项目 pilot 使用条件，批准 pilot recipe；本机 frozen manifest 已生成且 fingerprint 与本机 audit 匹配，read-only protocol preflight 通过；真实图像 flip-only view smoke 完成。Frozen manifest SHA-256 为 `AED0C44FEE00543CBBDECF70D65E247999BFFF2141C62E5E67D96AC6E61EA00A`，但文件只在负责人本机，须受控分发给执行人。
- 尚待实现/验证：真实 GPU 合成前后向 smoke、真实训练数据 batch/GPU smoke、独立 Dogs sealed Auto-K evaluation runner。Dogs teacher/student runner 已实现且通过 synthetic 测试，尚未真实训练。
- 本轮先由一名执行人端到端完成：真实 loader/GPU smoke；训练前实现并测试 sealed evaluator；teacher pilot；四臂 student pilot；冻结模型与配置；最后经负责人确认后进行一次 sealed evaluation。任一阶段 gate 失败即暂停并报告，不自行读取 final labels 或改参数。负责人负责受控提供 frozen manifest、确认 release SHA 和最终解封。

## 当前状态

本文件是 pilot 执行交接单。真实训练仍须等负责人向执行人受控分发 frozen manifest、共同确认 release SHA，并完成真实 GPU/loader smoke；每个 run 绑定 manifest/recipe digest 并使用新 run-id。图片、逐图 manifest、审批 JSON 与 audit 不进入 Git。
