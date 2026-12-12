# Stanford Dogs 下一阶段执行任务单（2026-12-12）

## 本阶段目标

把 Stanford Dogs 四臂新类发现 pilot 从准备阶段推进到可复现执行。本阶段由一名执行人按顺序完成本机数据核对、真实数据/GPU preflight、sealed evaluator 实现与冻结、teacher pilot、四臂 student pilot，最后在模型和评价规则冻结后进行一次 sealed evaluation。各阶段有明确停止条件；不得提前读取 final labels。

研究问题是：在相同的已知类监督、教师确定性 logits 和无标签双视图表征目标下，head uncertainty-KD 或 MC epistemic-KD 是否比 standard-KD 改善完整新类发现结果。四臂是一个受控候选方案，不预设不确定性蒸馏有效。

## 当前阻塞与开工条件

负责人已确认 pilot 数据使用条件、批准候选 recipe 并在本机冻结 manifest。执行人开工前仍须按下列要求拿到一致代码与冻结输入；不得通过改写 `status` 字符串绕过冻结检查。

1. 执行人 checkout 负责人发放的唯一 protocol release commit，并记录 `git rev-parse HEAD` 与 dirty 状态。Dogs 训练代码基线为 `7d4c32727aa115f56a8860c813a932d2c6dca102`；执行前若代码有变化，负责人须指定包含该实现的最新 release SHA。若训练代码/配方变化，先重新审阅并产生新 release；不能让不同 commit 混在同一配对实验中。Dogs 图片、逐图 manifest 与其他实验产物不得放入公开 GitHub 仓库。
2. 核对 Stanford Dogs 的数据来源、许可/学校要求及可用于本项目训练的条件，并记录核查结论。官方数据页与 README 当前没有给出清楚、独立的图像再使用许可，不能由“可以下载”推断训练已获准；原始图片、标注、checkpoint 不提交到 Git 或远端。
3. 每位执行人按照官方 Stanford Dogs 数据页面获取获准使用的数据包，在自己机器上解压到任意目录，并通过 `--data-root` 提供路径。需要官方图像包、annotation 包和 lists 包；本实验不需要预计算 `train_data.mat`/`test_data.mat` 特征。数据目录必须包含 `images/Images`、`annotation/Annotation`、`lists`，官方列表包括 `file_list.mat`、`train_list.mat`、`test_list.mat`。使用前运行完整性审计；如官方链接不可用，由负责人提供可信官方来源镜像及校验值，不从个人网盘或未经核验的第三方副本取代。
4. 通过仓库中的审计脚本生成新的 draft，再由负责人填写审批记录模板；用 manifest freeze 工具生成**新的 frozen manifest**，不覆盖 draft。工具逐项比较 draft 类别划分/角色路径和 audit report，并要求审批记录绑定确切的 draft SHA-256、audit SHA-256、跨机器稳定的数据指纹、具名审批人、数据使用依据、协议批准及 teacher sanity gate 定义批准。数据指纹包含所有图像内容 hash 的 inventory digest，而不包含执行机的绝对根目录。每位组员必须在自己的官方下载数据上重跑 audit；训练入口会要求本机 audit fingerprint 与 frozen manifest 匹配。记录脚本版本、official list hash、内容 inventory digest 和 manifest SHA-256；逐图路径 manifest 通过受控方式传递，不放入 Git。
5. 检查冻结 manifest 的角色隔离、重复/冲突处理和路径完整性。训练端只需看到 `teacher_fit`、`selection`、`calibration`、`student_known_labeled` 和 paths-only `unlabeled_train_pool`；hidden 图片不得伴随标签，final role 在训练阶段不得构造成带标签数据集。
6. 负责人已批准本单超参作为 **pilot 候选**，不是 Dogs 上验证过的推荐值。当前 selection 每个 known 类 10 张，teacher/student 会跨多个 epoch 在同一小集合上选最大 accuracy，best selection 指标有重复试选偏差；它只用于 pilot checkpoint 选择。逐 epoch 曲线与逐类计数都要留档，不将 best selection 指标当独立泛化证据。sanity gate 只要求 accuracy 高于 `1/K`、NLL 优于均匀预测基线；全类预测覆盖保留为诊断，不作硬门槛。该 gate 复用 selection 数据，只能作最低限度异常检查，不是 teacher 质量结论。
7. 对冻结 manifest 运行只读审计、完整四臂 dry-run、合成输入的 teacher/student 前后向 GPU smoke；检查显存、非有限 loss/gradient、配置差异和输出目录。若这些检查未通过，不得开始正式训练。
8. 负责人已接受当前 flip-only 用于 pilot。开始 teacher/student 前仍要做无标签双视图差异 smoke：记录少量 training-role 图像的同像素比例及变换摘要；若发现实现错误先修复并重新冻结，不按 final 结果更改增强。

**任何一项未完成都停在对应阶段，不启动后续长训练或解封 final。** 执行人先实现并审计 sealed evaluation runner，再开始训练；runner 只能在模型、配置和代码冻结后读取 final role 一次。

## 需要的数据与共享获取方式

| 项目 | 路径/要求 | 用途与边界 |
|---|---|---|
| 代码与配置 | GitHub 仓库 `Wang-6090/uncertainty-knowledge-distillation`，分支 `codex/wxy-3407-audit` | 执行人先拉取负责人发布的 commit SHA；如果新 runner/任务单尚未推送，先不要按旧远端代码开跑。 |
| Stanford Dogs 官方来源 | [Stanford Dogs 数据页](https://vision.stanford.edu/aditya86/ImageNetDogs/main.html) | 每位执行人按官方页面获取 `images.tar`、`annotation.tar`、`lists.tar`；项目组既不通过 GitHub 分发图片，也不以未经核验的第三方副本替换官方来源。既有归档体积记录约为 793,579,520 / 21,852,160 / 481,280 bytes，仅作下载完整性提示，官方没有提供可用的逐包校验 hash。先遵守来源方和学校的使用要求。 |
| 数据根目录 | 执行人自选位置，通过 `--data-root <DATA_ROOT>` 传入 | 目录需包含 `images/Images`、`annotation/Annotation`、`lists`；具体盘符/绝对路径不写入共享任务单。 |
| 当前 draft manifest | 维护者生成的 draft 审计产物 | 仅供协议/审计检查；不能用于训练，也不能改成 frozen 冒充已审定。组员不要假定可从 GitHub 获取该逐图清单。 |
| 新冻结 manifest | 通过审阅后的冻结流程生成 `frozen_<date>_<protocol>.json` | 训练、配方、账本均绑定其 SHA-256；逐图路径 manifest 保存在受控实验存储中，通过受控方式传递给执行人。 |
| 执行人本机数据 audit | 每位执行人对自己的官方下载数据运行完整审计 | 全图内容 inventory SHA-256 必须匹配 frozen manifest；训练脚本拒绝数据指纹不同的副本。 |
| 训练角色 | frozen manifest 内的 known roles、student known labeled、unlabeled train pool | known 图像可携带 known label；unlabeled pool 只能供双视图无标签目标使用。 |
| calibration role | frozen manifest 中独立的 known calibration 图像 | 不用于 teacher/student 训练或 checkpoint 选择；只供最终 frozen discovery protocol 拟合 95% known-coverage threshold。 |
| final evaluation role | manifest 中隔离的 paths-only role | 训练与调参阶段不可加载标签。须待模型、配方及 evaluation code 冻结后由独立 evaluation runner 显式解封。 |
| GPU 与软件环境 | PyTorch、torchvision、scipy、Pillow、scikit-learn；推荐可用 CUDA GPU | 先做合成 batch 的前后向和小 batch smoke；记录 GPU 型号、驱动/CUDA/PyTorch 版本、峰值显存。 |

每位执行人可选择自己的数据和 run 存储路径，并通过命令行参数或环境变量提供；共享任务单不依赖个人绝对路径。原始数据、annotation、checkpoint、含逐图路径的 manifest 与逐样本预测不进 Git。代码、无敏感信息的配置模板、审计/训练记录格式和本任务单应发布到共享分支，确保组员能从 GitHub 取得同一实现。

## 候选四臂设置（负责人批准并绑定 recipe hash 后冻结）

### 公共数据与预处理

- 按 frozen manifest 角色训练；不从数据目录自行重建 split，不根据 hidden/final 标签筛图。
- full-frame 输入，不读取 Dogs bounding-box 标注；等比例缩放并居中补边到 `224 x 224`。
- 训练图像随机水平翻转；验证/selection/calibration 使用无随机增强；RGB ImageNet mean/std 归一化。
- student 的无标签双视图池由 `student_known_labeled` 图像与 hidden `unlabeled_train_pool` 图像组成；已知标签及 hidden sentinel 均不传入 NT-Xent loss。known CE/KD 仍使用单独的 labeled-known loader。

### Teacher

- ResNet-34，从随机初始化训练，`pretrained=false`，分类维度只等于 manifest 的 known 类数。
- 只用 `teacher_fit`；AdamW，learning rate `1e-3`，weight decay `1e-4`，batch size `32`，最多 `12` epochs。
- 目标为 known CE + confidence uncertainty alignment，`alpha_unc=0.1`；其他 auxiliary 关闭。
- 每 epoch 在独立 `selection` role 计算 known accuracy、NLL、15-bin ECE、类别覆盖；checkpoint 只按 known selection accuracy 选择。calibration role 不参与 teacher 训练/选模。
- Teacher sanity gate 联合条件：selection accuracy 高于 `1/K`；selection NLL `< log(K)`；selection 覆盖全部 known 类。训练/梯度出现 NaN/Inf、类别维度错误、teacher/manifest/seed/class list 不匹配均停止。没有额外的绝对准确率阈值；sanity gate 不等于“teacher 质量充分”的科学证明。失败 checkpoint 只作为失败证据保存，不进入 student 阶段。

### Student 四臂

四臂同一 seed、split、teacher checkpoint、student 初始化、输入、优化器、训练预算、selection 和最终 discovery protocol。Student 使用 ResNet-18 scratch、AdamW (`lr=1e-3`, `weight_decay=1e-4`)、batch `32`、`20` epochs；known labeled role 上 CE/KD；known labeled + hidden 无标签 role union 上双视图 NT-Xent (`alpha_discovery=0.1`, temperature `0.2`)。SupCon、prototype、rejection head/objective、joint-discovery 家族、candidate-selection auxiliary 均关闭。底层 pipeline 有若干 joint loss 的非零默认系数，runner 需显式覆盖为零；不要仅依赖“未配置”推断其关闭。

| Arm | KD 系数 | KD 模式 | 不确定性权重来源 |
|---|---:|---|---|
| `ce` | 0 | off | 无 |
| `standard_kd` | 1 | standard | 无额外加权 |
| `head_uncertainty_kd` | 1 | uncertainty | teacher learned head |
| `mc_epistemic_kd` | 1 | uncertainty | 4-pass MC epistemic |

所有 KD arm 使用同一个 teacher 的 deterministic logits、temperature `2.0`、mean-normalized `exp(-u)`；MC 只改变权重信号，不改变 soft target，且 MC RNG 不推进学生训练随机流。四臂共享设置的唯一 treatment 字段是 `alpha_kd`、`kd_mode`、`kd_uncertainty_source`；dry-run 必须列出共享配置 hash 和各 arm treatment。

每个 student epoch 的步数为 `ceil(unlabeled role union rows / batch size)`；known labeled loader 循环补齐到相同 batch 数。因此每 epoch 无标签池过一遍，known labeled 的曝光量按优化步数对齐，但个别 known 样本会重复采样。逐 epoch 记录已知 selection 指标、各损失、KD 权重均值/标准差/ESS、耗时和峰值显存。只按 known selection accuracy 保存 best checkpoint。

## 训练后的固定 discovery evaluation 设置

训练四臂配置统一绑定以下评价合同；不得按 final/test 标签改动：

- score：known-only `max_softmax`；threshold 在独立 known `calibration` role 上拟合到 `95%` known coverage。
- 候选池：detector rejections；不做 candidate purification。
- 聚类表示：student `projection_pca`，PCA 维度 `32`，不额外 normalize，沿用当前 pipeline whitening。
- 聚类：KMeans，`n_init=10`，random state `42`。
- Auto-K：silhouette，搜索 `K=2..50`；范围继承项目现有 pipeline，不按本 split novel 数设定。不把 novel 类数量、标签或 per-class 结果输入候选生成、K 选择或参数选择。若所选 K 落在 2 或 50 边界，标注为搜索范围受限。
- 报告 known 分类、AUROC/AUPR/FPR95/拒识、候选数量/覆盖/污染、Auto-K 估计及事后绝对误差、候选聚类 ACC/NMI/ARI；逐 seed 报告，再做配对差异。单 seed 只能称 pilot/screen。

评价算法合同已由负责人预先确定并写入共享 recipe；当前尚无 Stanford Dogs sealed evaluation runner，因此仍未实现/验证。Team C 必须在 final role 解封前交付独立 runner、标签隔离审计和汇总输出检查。

负责人已接受用 pooled split-conformal order statistic 定义 95% known coverage：令非一致性为 `1-max_softmax`，阈值取 calibration 非一致性升序第 `ceil((n+1)*0.95)` 项，等于阈值的样本纳入，并报告实际经验 coverage。它不是逐类别 coverage 保证。Team C 实现 evaluator 时须用合成分数验证索引、方向和 ties；在测试通过前不得解封 final。`K=2..50` 虽沿用已有范围且保持 K-free，但命中任一边界只能报告为搜索窗受限。

## 执行顺序与命令模板

共享分支提供本任务所需代码。执行人应从指定分支取得代码，并把实际 checkout 的 commit SHA 写入实验记录。当前数据审计脚本生成 draft manifest；freeze 工具只有在负责人提供真实审批记录后才能生成 frozen 文件，不能替代许可判断或批准动作。训练命令仅展示 frozen manifest 和预注册配置就绪后的接口形式。

```bash
# 从共享仓库取得指定分支；负责人公布 protocol release SHA 后统一 checkout
git clone --branch codex/wxy-3407-audit --single-branch \
  https://github.com/Wang-6090/uncertainty-knowledge-distillation.git
cd uncertainty-knowledge-distillation
git checkout <protocol-release-commit-SHA>
git rev-parse HEAD

# 数据由执行人按 Stanford Dogs 官方页面获取并解压；路径通过参数提供
python scripts/audit_stanford_dogs_dataset.py \
  --data-root <DATA_ROOT> --seed <registered-split-seed> \
  --output <RUN_ROOT>/data_audit.json \
  --manifest-output <RUN_ROOT>/draft_manifest.json

# 负责人依据真实核查填写 docs/team_a_representation/stanford_dogs_freeze_approval_template.json
# 并绑定本次 audit report 后，才可执行 freeze；不能伪填或改 status 绕过
python scripts/freeze_stanford_dogs_manifest.py \
  --draft <RUN_ROOT>/draft_manifest.json \
  --audit-report <RUN_ROOT>/data_audit.json \
  --approval-record <APPROVAL_RECORD> \
  --output <RUN_ROOT>/frozen_manifest.json

# freeze 成功且审批完成后：先审计 frozen manifest，再输出完整 dry-run
python scripts/audit_stanford_dogs_dataset.py \
  --data-root <DATA_ROOT> --seed <registered-split-seed> \
  --output <RUN_ROOT>/local_data_audit.json
python scripts/inspect_stanford_dogs_training_protocol.py \
  --data-root <DATA_ROOT> --manifest <FROZEN_MANIFEST>
python scripts/run_stanford_dogs_sealed.py \
  --data-root <DATA_ROOT> --manifest <FROZEN_MANIFEST> \
  --output-dir <RUN_ROOT>/preflight/dogs-<manifest-digest>-<recipe-digest> \
  --seed <registered-seed> --teacher-checkpoint <RUN_ROOT>/teacher/teacher.pt --dry-run

# 所有 preflight/GPU smoke 通过且 gate 已冻结后，才由获派执行人运行
python scripts/train_stanford_dogs.py teacher \
  --data-root <DATA_ROOT> --manifest <FROZEN_MANIFEST> \
  --audit-report <RUN_ROOT>/local_data_audit.json \
  --output <RUN_ROOT>/teacher --seed <registered-seed> --device cuda --execute
python scripts/train_stanford_dogs.py student \
  --data-root <DATA_ROOT> --manifest <FROZEN_MANIFEST> \
  --audit-report <RUN_ROOT>/local_data_audit.json \
  --teacher-checkpoint <RUN_ROOT>/teacher/teacher.pt \
  --output <RUN_ROOT>/<arm> --seed <registered-seed> \
  --arm <ce|standard_kd|head_uncertainty_kd|mc_epistemic_kd> \
  --device cuda --execute
```

`<DATA_ROOT>`、`<RUN_ROOT>` 是执行人机器上的路径，不写死在共享配置中；每个 arm 各运行一次，运行次序在训练前写入记录，四臂使用同一个 registered seed 和完全相同的 teacher checkpoint。命令中的 `--execute` 是训练显式开关，不代表可跳过前置 gate 或启动正式确认实验。无负责人审批记录时，freeze 工具会拒绝生成 frozen manifest，实际流程止于 draft 和只读审计。

## 每个 run 必须留存的记录

1. 日期、执行人、代码 commit、运行环境、数据来源/许可核查记录。
2. frozen manifest 路径与 SHA-256、角色行数、审计报告路径/hash；不得把 hidden/final 标签或逐图标签写入日志。
3. dry-run 配方文件、recipe/shared-config digest、seed、arm 顺序、所有超参和输出 run-id。
4. Teacher 每 epoch 训练摘要和 known selection 指标、选择 epoch、teacher gate 各子条件与 pass/fail、teacher checkpoint SHA-256。
5. 每个 student 每 epoch 的 known selection 指标与训练损失、权重动态范围/ESS、选择 epoch、checkpoint SHA-256、teacher hash。
6. 所有失败、异常、重启和资源信息；失败不删除，不覆盖，不根据 final 结果返工调参。
7. 训练冻结证明和 Team C sealed evaluation runner 的独立版本/hash。只有这些冻结后才能解封 final evaluation 一次。

## 停止条件与责任边界

- **数据/负责人**：许可或数据来源未核实、manifest 仍为 draft、角色隔离审计失败、图像缺失/冲突无法解释时停止，不训练。
- **Team A/代码**：dry-run arm 差异超过三个 treatment、训练代码 smoke 出错、recipe/hash 不一致、输出目录已存在时停止并留档。
- **Team B/teacher**：teacher gate 任一项失败或出现非有限数时停止，不跑 student 四臂，不使用未知类结果挑教师。
- **Team C/evaluation**：实现 independent sealed Auto-K runner、final-label isolation audit 和只输出注册汇总的结果接口；训练完成但该 runner 未审计前不读取 final labels。
- **实验解释**：任何一个 seed 或单一指标改善都不等于“不确定性 KD 改善新类发现”；需联合审视检测、候选池、Auto-K 和聚类结果，并按配对 seed 报告。

## 单一执行人的工作顺序与验收交付

本轮先由**一名执行人端到端负责**，不拆分 B/C。执行人按以下顺序提交阶段产物给负责人审阅；阶段 gate 未过不得进入下一阶段。

1. **获取代码和冻结输入：**checkout 上述 release commit；负责人通过学校认可的受限文件共享提供 frozen manifest。执行人不得从公开 GitHub 获取逐图 manifest，也不得把数据/manifest再上传到仓库。执行人按官方来源准备自己的数据副本，运行 audit 并核对 fingerprint 与 manifest 完全一致；不一致即停止。
2. **数据与运行 smoke：**运行 read-only protocol preflight；完成真实数据短 batch loader、双视图与 GPU 前后向 smoke，不写正式 checkpoint。提交 audit 摘要、fingerprint、配置 dry-run、显存/耗时、环境和异常记录。通过后才能继续。
3. **先实现 sealed evaluator：**在不读取 final labels 的前提下完成独立 evaluation runner，落实 pooled split-conformal 95% coverage（`1-max_softmax`、order statistic、ties 归属及经验 coverage）、K-free Auto-K、边界标记、final-label 隔离和汇总白名单。用 synthetic fixtures 覆盖边界、ties、无 novel-K 输入与标签不可见；冻结 evaluator commit/hash 后交负责人审阅。此步骤必须先于训练和任何 final 解封。
4. **Teacher pilot：**只用 `teacher_fit`，按 known-only selection 选 checkpoint；记录逐 epoch accuracy/NLL/ECE、类别覆盖诊断、sanity gate、checkpoint hash 与运行环境。accuracy/NLL gate 失败或出现非有限数即停止，不运行 student。
5. **Student 四臂 pilot：**同一 frozen teacher、seed、split、初始化、预算和 discovery loss，运行 CE、standard-KD、head uncertainty-KD、MC epistemic-KD。提交完整 run ledger、逐 epoch 指标/损失/KD 权重动态范围与 ESS、checkpoint hashes、失败记录。禁止根据 novel/final 结果改参数或选 checkpoint。
6. **冻结后评价：**先冻结四臂 checkpoint、recipe、evaluator commit 和全部阈值/聚类参数；负责人确认后只运行一次 sealed final evaluation。只输出预注册汇总指标；final 结果不回流调参。

**执行人最终交付：**代码/evaluator commit、audit/fingerprint 摘要、preflight 报告、teacher/student run ledger 和 checkpoint hash、冻结证明、sealed evaluation 汇总及异常记录。图片和含逐图路径文件不进 GitHub。

## 负责人交给执行人的材料清单

通过 GitHub/仓库分支给代码，不要把图片放入仓库；给执行人指定一个明确 commit SHA。执行人需要先读：

1. 本文件 [`2026-12-12_stanford_dogs_next_stage_execution_task.md`](2026-12-12_stanford_dogs_next_stage_execution_task.md)：主操作步骤、命令、gate 和最终交付清单。
2. [`stanford_dogs_four_arm_pretraining_handoff_20261212.md`](stanford_dogs_four_arm_pretraining_handoff_20261212.md)：研究问题、四臂定义、配方和结果解释边界。
3. [`stanford_dogs_setting_basis_audit_20261212.md`](stanford_dogs_setting_basis_audit_20261212.md)：每项设置的来由、pilot 限制和已审计风险。
4. [`external_validation_rationale_cifar_dogs_20261212.md`](external_validation_rationale_cifar_dogs_20261212.md)：Dogs 相对 CIFAR/CUB 的定位、ImageNet 来源和使用条件记录。

另通过**学校认可且访问受限的文件共享**单独提供 frozen manifest：`frozen_20261212_dogs_four_arm_v1_pilot.json`，SHA-256 `AED0C44FEE00543CBBDECF70D65E247999BFFF2141C62E5E67D96AC6E61EA00A`。不要把它放进公开仓库；它包含逐图相对路径与 known 标签角色。优先让执行人自己从官方来源取得 Dogs 数据，不发图片压缩包。审批 JSON 和负责人的 audit report 不必分发；执行人需要在自己的数据上运行 audit，再与 manifest fingerprint 比对。若使用 GitHub 受限仓库/Release 附件，必须先确认仓库为 private、只有该执行人和必要成员有权限，且数据来源条款允许分享派生的路径/角色 manifest；否则用学校网盘或受限云盘。压缩包可用于传输，但应加密并通过另一渠道交付密码；压缩本身不构成访问控制。

## 当前交付状态

- 已有训练入口、teacher sanity gate/checkpoint pairing 校验、四臂 recipe validator、known-only selection 指标和候选 Auto-K evaluation contract；本轮 Dogs 专项测试 **68 passed**，KD/uncertainty 定向回归 **46 passed**。前者不覆盖真实图像/GPU训练，也不代表 evaluation runner 已完成。
- 负责人已确认数据使用符合学校/项目要求，并批准当前 recipe 与 flip-only 仅用于 pilot。已在负责人本机生成 frozen manifest：SHA-256 `AED0C44FEE00543CBBDECF70D65E247999BFFF2141C62E5E67D96AC6E61EA00A`；本机数据 fingerprint 为 `E0703082805AE88F8064F013832BB41B058B1E724B3A4BAD8DCA78FDBE1DB4C1`。审批 JSON、audit、draft 和 frozen manifest 均未上传 Git。
- 本机 frozen manifest 的 fingerprint 校验与 read-only protocol preflight 通过；100 张 hidden training-role 图像的 view smoke 输入均为 `3×224×224`，49 对双视图完全相同，和 flip-only 机制相符。尚未做真实 GPU 前后向、真实训练 batch smoke 或任何训练。
- **本轮一名执行人：**按上方六阶段顺序完成全部工作，包括 evaluator 开发、teacher 与四臂 student pilot、冻结及最后一次 sealed evaluation；每阶段向负责人交付记录并过 gate 后再继续。
- **负责人：**提供受控 frozen manifest，确认指定 release SHA 与共享 recipe；审阅 evaluator/teacher gate/四臂冻结证明，批准 final 一次性解封。执行人不自行扩大数据用途或更改实验问题。
- 当前 frozen manifest 只在负责人本机；训练和 final evaluation 均未开始。完成上述受控交接与 smoke 前，不启动长训练或解封 final。
