# Stanford Dogs Pilot-B 实验交接单

本文件是给一名执行同学的端到端交接说明。Pilot-B 是在原 12 epoch teacher pilot 未通过 known-only NLL sanity gate 后，注册的一轮新探索实验。请严格按阶段执行；每阶段完成后把记录交给负责人，再进入下一阶段。

## 一、为什么要做 Pilot-B

原 pilot 的 teacher 训练 12 epochs 后，最佳 known selection accuracy 为 12.5%，高于 72 类均匀猜测基线，但 NLL 略高于均匀预测基线，因此按预先规则停止，没有运行 student。

Pilot-B 只检验一个解释：teacher 训练预算可能不足。除 teacher 训练预算外，其他设置保持不变，便于解释预算变化是否影响后续实验。

Pilot-B 不是原 pilot 的续跑，也不是确认性实验。不得把两轮结果合并成同一组结果。

## 二、Pilot-B 固定配置

配置文件：仓库根目录的 `STANFORD_DOGS_PILOT_B_CONFIG.json`。

| 项目 | Pilot-B 设置 |
|---|---|
| 协议编号 | `dogs-four-arm-v1-pilot-b` |
| 数据 | 原 frozen Stanford Dogs manifest，72 known / 48 novel |
| 输入 | full-frame，224×224，保持纵横比并居中补边，不使用 bounding box |
| 训练增强 | 仅随机水平翻转 |
| Teacher | ResNet-34，scratch，30 epochs，batch 32 |
| Teacher 优化器 | AdamW，learning rate `1e-3`，weight decay `1e-4`，dropout `0.2` |
| Teacher 目标 | known CE + confidence uncertainty alignment，`alpha_unc=0.1` |
| Teacher 选模 | known selection accuracy 最高的 checkpoint |
| Teacher gate | accuracy 高于 `1/K`、NLL 低于 `log(K)`、无 NaN/Inf 和配置不匹配 |
| Student | ResNet-18，scratch，20 epochs，batch 32，AdamW，learning rate `1e-3`，weight decay `1e-4` |
| Student 无标签目标 | 双视图 NT-Xent，`alpha_discovery=0.1`，temperature `0.2` |
| Student arms | CE、standard-KD、head uncertainty-KD、MC epistemic-KD |
| KD | 确定性 teacher logits，temperature `2.0`，mean-normalized weights，MC 4 passes |
| Discovery | known-only max-softmax、pooled 95% coverage、projection PCA 32、KMeans、silhouette Auto-K `K=2..50` |

四个 student arms 必须全部保留。head uncertainty 的权重 ESS 如果接近 1，只作为结果诊断，不能看到结果后删除该对照。

## 三、执行前获取的材料

### 代码

从仓库的 `codex/wxy-3407-audit` 分支获取负责人指定的最新 release commit。记录实际 commit 和工作区状态；如果代码版本发生变化，先向负责人确认，不要混用不同版本。

```bash
git clone --branch codex/wxy-3407-audit --single-branch \
  https://github.com/Wang-6090/uncertainty-knowledge-distillation.git
cd uncertainty-knowledge-distillation
git rev-parse HEAD
git status --short
```

### Frozen manifest

负责人通过私下渠道发送一个**加密压缩包**，压缩包内只放：

`frozen_20261212_dogs_four_arm_v1_pilot.json`

密码通过另一种渠道发送。不要把图片、annotation、audit、审批文件、checkpoint 或完整数据集放入压缩包，也不要把 manifest 上传到公开 GitHub。

### Stanford Dogs 数据

执行人从 [Stanford Dogs 官方数据页](https://vision.stanford.edu/aditya86/ImageNetDogs/main.html)获取：

- `images.tar`
- `annotation.tar`
- `lists.tar`

解压后的数据目录需要包含 `images/Images`、`annotation/Annotation` 和 `lists`。不需要下载 `train_data.mat` 或 `test_data.mat` 预计算特征。数据路径自行选择，通过 `<DATA_ROOT>` 传给脚本。

## 四、执行阶段

### 阶段 A：数据和 manifest 核对

在自己的数据环境运行：

```bash
python scripts/audit_stanford_dogs_dataset.py \
  --data-root <DATA_ROOT> --seed 20261207 \
  --output <RUN_ROOT>/data_audit.json

python scripts/inspect_stanford_dogs_training_protocol.py \
  --data-root <DATA_ROOT> --manifest <FROZEN_MANIFEST>
```

确认角色隔离、hidden view 标签隔离和数据内容指纹匹配。不要重划类别、修改 manifest 或重新生成 frozen manifest。

**交付：**audit 摘要、角色数量、preflight 输出、代码版本、运行环境和异常记录。

### 阶段 B：真实数据 smoke 和 Pilot-B dry-run

执行人先用 30 epoch 配置生成 dry-run。teacher、student 和 dry-run 都必须显式传入同一个参数：

```bash
--teacher-epochs 30
```

dry-run 输出目录必须使用新的 run identity，不能复用原 12 epoch pilot 的目录。然后做少量真实训练角色数据的 loader、双视图和 GPU 前后向 smoke；不保存正式 checkpoint，不读取 selection、calibration 或 final 标签。

**交付：**dry-run 配置差异、loader 结果、输入 shape、view smoke、吞吐、峰值显存、NaN/Inf 检查和异常记录。

### 阶段 C：sealed evaluator

在正式训练前完成并测试 sealed evaluator。它必须：

- 使用 `1 - max_softmax` 的 pooled split-conformal 95% coverage 规则；
- 正确处理有限样本 order statistic 和 ties，并报告实际经验 coverage；
- 不接收真实 novel 类数；Auto-K 使用 silhouette 搜索 `K=2..50`；
- K 到达搜索边界时标记搜索范围受限；
- final role 在显式解封前不可访问；
- 只输出预注册汇总字段，不输出会回流调参的 per-class final 结果。

用 synthetic tests 覆盖阈值方向、边界、ties、无真实 K 输入的 Auto-K、标签隔离和输出白名单。完成后把 evaluator 代码版本和测试结果交负责人审阅。

**交付：**evaluator 源码、synthetic tests、标签隔离说明、输出字段说明和代码版本。

### 阶段 D：Teacher 30 epoch pilot

只有 A–C 通过后才能训练 teacher：

```bash
python scripts/train_stanford_dogs.py teacher \
  --data-root <DATA_ROOT> \
  --manifest <FROZEN_MANIFEST> \
  --audit-report <RUN_ROOT>/data_audit.json \
  --output <RUN_ROOT>/teacher_b \
  --seed <REGISTERED_SEED> \
  --teacher-epochs 30 \
  --device cuda --execute
```

只使用 `teacher_fit`。每个 epoch 记录 known selection accuracy、NLL、ECE、类别覆盖诊断和训练统计；checkpoint 仍按 selection accuracy 选择。若 accuracy/NLL gate 失败、出现 NaN/Inf、manifest 或 recipe 不匹配，保存失败证据并停止，不运行 student。

**交付：**teacher epoch history、teacher record、gate 结果、选择 epoch、checkpoint、环境和失败记录。

### 阶段 D 必须保全的可复现材料

训练前建立 `<RUN_ROOT>/pre_registration.json`，记录完整命令、协议编号、seed、manifest SHA-256、audit SHA-256、解析后的 teacher recipe、开始时间、Git commit、工作区 dirty 状态，以及训练脚本和关键依赖源码文件 SHA-256。不要只写分支名或短 commit。

训练结束或失败后，执行人必须把以下材料完整交给负责人：

- `teacher.pt` 与 `best_partial.pt`（gate 失败时也保存，作为失败证据），并记录各自 SHA-256；
- 完整 `epoch_history.jsonl`、`teacher_record.json`、known-only `diagnostics.json`；
- 实际执行命令、标准输出/错误日志、结束状态与异常堆栈；
- `pre_registration.json`、本机 `data_audit.json`、GPU smoke JSON；
- Python/PyTorch/CUDA/cuDNN/GPU 信息和训练脚本、关键依赖源码文件的哈希；
- 如果 Git 工作区 dirty，必须交付 `git diff --binary` 生成的 patch，并说明未跟踪且参与运行的源文件；仅提供 `git status` 截图或 commit hash 不足以还原运行代码。

checkpoint 体积过大时，使用负责人指定的私下文件传输方式发送；不要把 checkpoint、逐图 manifest、逐样本预测或 final 标签推到公开 GitHub。负责人收到后应核对 checkpoint 哈希、manifest/audit 绑定和代码差异，再进行结果复核。执行人须在结束运行前确认上述文件已复制到持久存储位置，避免临时目录清理导致权重丢失。

### 阶段 E：Student 四臂

Teacher 通过后，四个 arm 使用同一 teacher、同一 seed、同一 student 初始化、同一 frozen manifest 和同一 `--teacher-epochs 30`：

```bash
python scripts/train_stanford_dogs.py student \
  --data-root <DATA_ROOT> \
  --manifest <FROZEN_MANIFEST> \
  --audit-report <RUN_ROOT>/data_audit.json \
  --teacher-checkpoint <RUN_ROOT>/teacher_b/teacher.pt \
  --output <RUN_ROOT>/<ARM> \
  --seed <REGISTERED_SEED> \
  --teacher-epochs 30 \
  --arm <ce|standard_kd|head_uncertainty_kd|mc_epistemic_kd> \
  --device cuda --execute
```

hidden pool 只作为无标签双视图输入，不读取 hidden 标签。逐 epoch 保存 selection 指标、CE/KD/discovery loss、KD 权重均值/标准差/ESS、耗时、显存、选择 epoch 和 checkpoint 信息。不要根据 novel/final 结果调参或选 checkpoint。

**交付：**四臂配置、run ledger、逐 epoch 记录、checkpoint 信息、teacher 对应关系、资源和异常记录。

### 阶段 F：冻结并执行一次 final evaluation

冻结 teacher/student checkpoint、配置、recipe、evaluator 代码版本和输出字段后，交负责人审阅。得到负责人明确安排后，才运行一次 sealed final evaluation。报告 known 分类、未知检测、候选池覆盖/污染、Auto-K 误差和 ACC/NMI/ARI。final 结果不得回流调参。

**最终交付：**冻结记录、sealed evaluation 汇总、完整日志、代码版本和环境信息。Pilot-B 结果必须单独标记为探索性 pilot。

## 五、停止条件

- 数据审计或角色隔离失败：停止。
- manifest 与数据内容不匹配：停止，不修改 manifest 绕过。
- smoke 失败或出现 NaN/Inf：停止，不做长训练。
- evaluator 未通过 synthetic tests：停止，不训练、不读取 final labels。
- teacher gate 失败：停止，不运行 student。
- 发现 recipe 差异、输出目录冲突或 teacher budget 不一致：停止并报告。
- 不得使用 final 结果改 split、增强、epoch、超参数或 checkpoint 选择规则。

## 六、提交记录

实验记录补充到仓库根目录 `EXPERIMENT_LOG.md`。代码和无敏感摘要可以推送到项目分支；图片、逐图 manifest、审批文件、checkpoint 和逐样本 final 结果不得推送。
