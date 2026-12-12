# Stanford Dogs 四臂 Pilot 实验交接单

**交接对象：一名执行同学，端到端完成本 pilot。** 请按阶段顺序推进；每阶段先提交结果给负责人确认，再进入下一阶段。任何 gate 未通过就暂停并报告，不要自行改数据划分、增强或超参数，也不要提前查看最终评价标签。

## 1. 这项实验要回答什么

在同一数据划分、教师、学生初始化和无标签表征学习设置下，比较不确定性加权知识蒸馏是否比 standard-KD 更有利于新类发现。四组为：

| 实验组 | 作用 |
|---|---|
| CE | 不使用蒸馏的参照组 |
| standard-KD | 等权知识蒸馏基线 |
| head uncertainty-KD | 使用教师 learned uncertainty 作蒸馏样本权重 |
| MC epistemic-KD | 使用 MC-dropout epistemic uncertainty 作蒸馏样本权重 |

四臂都使用同一教师的确定性 logits；两种不确定性臂只改变样本权重。实验采用 known 类监督、hidden 类无标签双视图表征学习和 Auto-K 聚类，训练与选模不使用 novel 类数或 final 标签。

这是**单 split、单 seed 的 pilot**，用于检查流程和初步比较，不能据此宣称方法已被确认有效。当前训练参数和 flip-only 增强是负责人批准的 pilot 配置，不是 Dogs 上验证出的最优设置。

## 新 teacher-budget pilot 配置

原 `dogs-four-arm-v1-pilot` 的 teacher 在 12 epochs 后未通过 NLL sanity gate，因此不能直接继续跑 student。新的探索协议写在仓库根目录 [`STANFORD_DOGS_PILOT_B_CONFIG.json`](STANFORD_DOGS_PILOT_B_CONFIG.json)，协议编号为 `dogs-four-arm-v1-pilot-b`。它只把 teacher 预算改为 30 epochs，其他数据角色、student 预算、四个 arm、KD treatment 和 Auto-K 规则保持不变。四个 arm 必须全部保留；head uncertainty 的 ESS 接近 1 时作为结果诊断，不事后删除该对照。

这是新一轮 pilot，不能与 12 epoch 失败记录混称。执行命令需要显式传 `--teacher-epochs 30`；teacher 和四个 student 命令必须使用同一个值。负责人批准该新 protocol 后，才可按下面阶段重新执行 A–F；不能使用失败 teacher 直接启动 student。

## 2. 负责人已完成的准备

- 确认本项目 pilot 的数据使用条件，并批准四臂配方和 full-frame + flip-only 输入方案。
- 完成 Stanford Dogs 数据审计、精确重复图像清理、72 known / 48 novel 类别划分及训练/选择/校准/隐藏/最终评价角色划分。
- 冻结了唯一 pilot manifest，并完成负责人侧的只读 preflight 与双视图 smoke。
- 预先确定 pooled 95% known-coverage 阈值规则：以 `1 - max_softmax` 为非一致性分数，按 calibration 分数的有限样本 order statistic 取阈值；阈值相同的样本按规则纳入，并报告实际经验覆盖率。该目标是 pooled coverage，不是逐类别 95% 保证。

执行同学不需要重新审批数据使用条件、重划 split 或重新冻结 manifest。

## 3. 执行前要取得什么

### 代码

从 GitHub 仓库 `Wang-6090/uncertainty-knowledge-distillation` 的 `codex/wxy-3407-audit` 分支获取代码。实验开始前请负责人指定本次统一使用的代码版本；记录实际 checkout 版本和工作区是否有未提交修改。

```bash
git clone --branch codex/wxy-3407-audit --single-branch \
  https://github.com/Wang-6090/uncertainty-knowledge-distillation.git
cd uncertainty-knowledge-distillation
git rev-parse HEAD
git status --short
```

### Frozen manifest

由负责人**私下发送加密压缩包**，其中只放 frozen manifest：

`frozen_20261212_dogs_four_arm_v1_pilot.json`

压缩包密码通过另一种渠道发送。不要把 manifest 或图片上传到公开 GitHub；不要把图片、annotation、审批记录、audit report 或 checkpoint 放进这个压缩包。执行同学解压后，将 manifest 路径作为命令参数传入。

### Dogs 数据

执行同学从 [Stanford Dogs 官方数据页](https://vision.stanford.edu/aditya86/ImageNetDogs/main.html) 获取 `images.tar`、`annotation.tar` 和 `lists.tar`，在自己的实验环境解压。无需下载预计算特征文件 `train_data.mat` / `test_data.mat`。数据目录应包含 `images/Images`、`annotation/Annotation` 和 `lists`。

图片和标注不由负责人打包发送，不进 GitHub。目录位置由执行同学自行决定，通过 `<DATA_ROOT>` 参数传入。

## 4. 按阶段完成任务

### 阶段 A：核对数据与角色清单

在自己的 Dogs 数据上运行审计，并使用收到的 frozen manifest 做只读 protocol preflight：

```bash
python scripts/audit_stanford_dogs_dataset.py \
  --data-root <DATA_ROOT> --seed 20261207 \
  --output <RUN_ROOT>/data_audit.json

python scripts/inspect_stanford_dogs_training_protocol.py \
  --data-root <DATA_ROOT> --manifest <FROZEN_MANIFEST>
```

确认审计中的数据指纹与 frozen manifest 一致，角色隔离检查通过，hidden view 不暴露标签。检查失败或数据内容不匹配时立即停止并报告；不要重建 manifest 来绕过不匹配。

**交付负责人：**审计摘要、角色行数、只读 preflight 输出、代码版本、运行环境和异常记录。报告不要包含逐图路径或 hidden/final 标签。

### 阶段 B：真实数据与 GPU smoke

先运行四臂 dry-run，确认共享配置一致，差异仅为预注册的 KD treatment。随后进行少量真实训练角色数据的 loader、双视图和 GPU 前后向 smoke；只用训练角色，不读取 selection、calibration 或 final 标签，不保存正式 checkpoint。

记录输入 shape、双视图完全相同的比例、吞吐、峰值显存、NaN/Inf、配置差异和输出目录行为。若 loader、显存或 loss 有异常，修复后重跑 smoke 并报告，不进入训练阶段。

**交付负责人：**dry-run 配置摘要、smoke 命令和结果、显存/耗时、视图差异统计、异常及处理结果。

### 阶段 C：实现并审计 sealed evaluator

在任何正式训练和 final 标签读取之前，实现独立 sealed evaluator。它需要：

- 在 calibration known 图像上按已批准规则拟合 pooled 95% coverage 阈值，并正确处理 order statistic 与 ties，同时报告实际经验 coverage。
- 使用 known-only `max_softmax` 候选分数、冻结的 PCA/KMeans 设置和 silhouette Auto-K；不得输入真实 novel 类数或标签。若所选 K 到达搜索边界，标记为搜索范围受限。
- final role 在明确解封前保持不可访问；解封后仅输出预注册汇总指标，不输出会回流调参的结果。

用 synthetic tests 测试阈值方向、有限样本边界、ties、没有真实 K 输入仍能完成 Auto-K、final 标签隔离和输出白名单。先将代码版本、测试结果交负责人审阅并冻结，再开始训练。**当前仓库尚无完整 Dogs sealed evaluation runner；此项是执行同学需要实现的交付。**

**交付负责人：**evaluator 源码、synthetic test、标签隔离说明、输出字段说明和冻结代码版本。

### 阶段 D：Teacher pilot

仅使用 manifest 的 `teacher_fit` 训练 teacher。按 known-only selection accuracy 选 checkpoint，并逐 epoch 记录 accuracy、NLL、ECE、类别覆盖诊断和训练损失。sanity gate 只检查 accuracy 是否高于均匀基线、NLL 是否优于均匀预测；类别覆盖是诊断项，不是硬门槛。该 selection 集也用于 checkpoint 选择，因此 best 指标有重复试选偏差，只作 pilot 选模依据，不是独立质量证明。

gate 失败、出现非有限 loss/logits/gradient 或 teacher 与 manifest 配置不匹配时立即停止，不运行 student 四臂，不使用 novel/final 结果补救选模。

**交付负责人：**逐 epoch teacher 记录、gate 结果、类别覆盖诊断、选择 epoch、checkpoint 标识、环境与失败记录。

### 阶段 E：Student 四臂 pilot

teacher 通过后，按同一 seed、同一 teacher、同一 student 初始化和同一训练预算运行 CE、standard-KD、head uncertainty-KD、MC epistemic-KD。hidden pool 只作为无标签双视图输入；不得读取 hidden 标签。所有 arm 使用同一发现目标和评价设置，不得按 novel/final 结果改参数或选 checkpoint。

逐 epoch 记录 known-only selection 指标、各损失、KD 权重均值/标准差/ESS、耗时、峰值显存、选择 epoch 和 checkpoint 标识。运行失败保留日志，用新 run 目录重试，不覆盖既有结果。

**交付负责人：**四臂完整配置和差异摘要、run ledger、逐 epoch 指标、checkpoint 标识、teacher 对应关系、资源/异常记录。

### 阶段 F：冻结后进行一次 final evaluation

冻结四臂 checkpoint、训练配置、阈值与 Auto-K 规则、evaluator 版本和输出字段后，交负责人审阅。得到负责人明确解封安排后，再运行一次 sealed final evaluation。报告 known 分类、未知检测、候选池覆盖/污染、Auto-K 估计误差、聚类 ACC/NMI/ARI 和异常情况。final 结果不得回流选模或调参。

**最终交付负责人：**冻结记录、一次 sealed evaluation 的汇总结果、完整实验记录、代码版本及运行环境。单 seed 结果标为 pilot，不称为确认性结论。

## 5. 必须遵守的停止条件

- 数据审计失败、角色不互斥或数据指纹不匹配：停止。
- 真实数据/GPU smoke 未通过：停止，不做长训练。
- evaluator 未实现、测试未通过或标签隔离未经审计：停止，不训练、不读取 final labels。
- teacher sanity gate 失败或出现 NaN/Inf：停止，不跑 student。
- arm 配置包含未注册差异、输出目录冲突或 checkpoint/manifest 不匹配：停止并保留记录。
- 任何人提出按 final 结果调参、改增强、改 split 或选模型：拒绝该操作并报告负责人。

## 6. 需要阅读的项目材料

- 本交接单：完整执行顺序和交付要求。
- [`stanford_dogs_four_arm_pretraining_handoff_20261212.md`](docs/team_a_representation/stanford_dogs_four_arm_pretraining_handoff_20261212.md)：四臂定义、训练配方和解释边界。
- [`stanford_dogs_setting_basis_audit_20261212.md`](docs/team_a_representation/stanford_dogs_setting_basis_audit_20261212.md)：设置依据、pilot 限制和数据审计结论。
- [`external_validation_rationale_cifar_dogs_20261212.md`](docs/team_a_representation/external_validation_rationale_cifar_dogs_20261212.md)：Dogs 在项目中的定位及数据来源背景。

实验记录按仓库根目录 `EXPERIMENT_LOG.md` 的格式补充。交付代码和无敏感摘要可推到项目分支；原始数据、逐图 manifest、审批 JSON 和逐样本 final 结果不得推送。
