# Stanford Dogs Pilot-C：校准 teacher 的不确定性知识蒸馏（方案草案）

**状态：方案审查通过；角色生成、temperature OOF gate、KD teacher-target temperature 接口及定向合成测试已实现。候选 manifest 仍未冻结，执行器集成验证及负责人审批完成前不启动训练。**

## 为什么提出 Pilot-C

原 Pilot-B 及本机独立复跑都按 known selection accuracy 选出 teacher，但原始 NLL gate 失败。本机 accuracy-best teacher 的 accuracy/NLL/ECE 为 `0.2597/4.6415/0.4185`。只用独立 calibration role 拟合标量温度后，三折校准交叉验证的留出折 NLL 均值从 `4.6784` 降至 `2.9184`，ECE 从 `0.3955` 降至 `0.0781`；温度均值 `3.074`、标准差 `0.105`。这些结果说明概率过度自信值得进一步检验，但不能追溯改变 Pilot-B gate，也不是 student uncertainty-KD 的收益证据。

本机结果还显示 head uncertainty KD 权重 ESS 约 `99.58%`，近似均匀。因此新实验把“校准 teacher 概率”作为所有 KD arms 共享的输入条件，再对比不同 uncertainty weighting；不能将校准带来的共同收益算成 uncertainty-KD 增益。Pilot-C 不包含 raw-teacher KD arm，也改变了类别 split 和 teacher-fit 样本数，所以它只估计**校准条件下各蒸馏臂之间的差异**，不估计温度校准本身的因果收益，也不能与 Pilot-B 直接作性能差值结论。

## 新 split 候选

本地只读生成的候选 draft 使用 split seed `20261208`，数据 fingerprint 与原 Dogs 数据相同，72/48 known/novel 类别划分 digest 为 `781E074255A0090D3597380E5E7F5F32698DFA21DA6CB58560DB957188D228D8`。相较 Pilot-B split，known 类有 41/72 重叠，novel 类有 17/48 重叠；它是一次新随机划分，不是完全不相交的类别集合。

首次候选把 teacher 温度拟合和 student conformal 阈值校准放在同一个 calibration role；审阅时发现这会造成间接数据复用，故已作废并重新分配角色。之后以确定性生成脚本从原始审计 draft 生成 `runs/dogs_pilot_c_design_v5_20261214/draft_manifest.json`。每类按记录的 seed offset 从原 teacher-fit 预留 10 张（共 720）作为 `teacher_temperature_fit`，再从剩余 known rows 划 teacher-fit 和 student labeled/hidden；selection、student calibration 和 final safe-test 沿用 source draft。teacher-fit 4,985、selection 720、temperature-fit 720、student calibration 720、student-labeled 2,483、hidden 7,288、final 8,523。v5 SHA-256 为 `3671bff32bdd2dcf3440527619f00eed37ac13ecc6366e68d906078d81d62cdf`。只读 preflight 通过，hidden view 无 labels/targets；它仍是 draft，不能训练。

## 预注册方案

### Teacher 训练与 checkpoint

- Protocol ID：`dogs-four-arm-v1-pilot-c-tempcal`。
- 训练/划分 seed：`20261208`；使用新冻结的 seed-20261208 manifest。
- 模型和预算保持已审查的 pilot 设置：ResNet-34、scratch、30 epochs、batch 32、AdamW、lr `1e-3`、weight decay `1e-4`、dropout `0.2`、known CE + confidence-uncertainty alignment、`alpha_unc=0.1`、full-frame 224、flip-only。
- checkpoint 仍仅按 known selection accuracy 选取；temperature 或 calibration 指标不得参与 checkpoint 排名。
- 不使用 novel/final 标签、hidden pool 伪标签或真实 novel 类数训练、选点或 gate。

### 温度拟合与 teacher gate

1. 对 accuracy-best checkpoint，仅用 manifest `teacher_temperature_fit` known role 拟合一个正标量温度 `T_cal`，目标为多类 NLL，搜索范围 `[0.05, 20]`，在 `log(T)` 空间做 bounded scalar optimization。
2. gate 估计使用 `teacher_temperature_fit` role 内固定三折分层交叉验证：`StratifiedKFold(n_splits=3, shuffle=True, random_state=42)`。每折只在两折拟合温度，在剩余一折计算温度缩放后的 NLL；汇总 720 行 out-of-fold 结果。该交叉验证不选择 checkpoint，也不访问 selection 以外的标签。
3. 新 teacher gate 预先定义为：accuracy-best selection accuracy 高于 `1/72`，且 calibration OOF temperature-scaled NLL 低于 `log(72)`；全部输入/输出有限、manifest 和 recipe 一致。原始未校准 selection NLL/ECE 仍完整报告，但不再作为 Pilot-C 的 NLL gate。**这是新协议门槛，不回写 Pilot-A/B 结果。**
4. 若 gate 通过，为 student KD 目标拟合最终 `T_cal`：在完整 `teacher_temperature_fit` role 上按相同算法拟合一次，并冻结其值与校准器来源。该 role 已参与 teacher logits 校准，之后不得用于 student 训练或 student conformal 校准。
5. manifest 的 `calibration` role 保持完全独立，专供最终 student 输出的 split-conformal 阈值拟合；不得用它拟合 teacher 温度、训练 teacher/student 或选 checkpoint。这样保留 `1-max_softmax` pooled 95% coverage 规则所需的 calibration/test 分离。

### Student 四臂与可比性

Teacher gate 未通过时停止，不运行 student。通过后运行四臂，沿用 ResNet-18 scratch、20 epochs、相同 seed、初始化、数据、增强和 NT-Xent discovery loss。Student checkpoint 仍只按 known selection accuracy 选取；四臂选点规则相同，temperature 与 calibration 指标不参与排名：

| Arm | KD | 样本权重 |
|---|---|---|
| CE | 无 | 不适用 |
| standard-KD | 是 | 均匀 |
| head uncertainty-KD | 是 | teacher learned uncertainty head |
| MC epistemic-KD | 是 | MC epistemic uncertainty |

三个 KD arms 共用同一个冻结 teacher checkpoint、同一确定性 teacher logits、同一个 `T_cal` 和同一个 KD temperature `2.0`。教师目标明确为 `softmax(logits / T_cal / 2.0)`；温度缩放只作用于 teacher 的 KD soft target，不改变不确定性权重定义。它不应用到 student 推理 logits。最终 student detection 仍用 student 原始 `1-max_softmax` 分数，并仅在独立 student `calibration` role 上拟合 conformal 阈值。所有 arm 继续记录权重标准差和 ESS；head 权重近似均匀时仍保留该预注册对照。

### 一次性 sealed evaluation

只有四个 arm、teacher、`T_cal`、recipe、evaluator 和报告 schema 全部冻结并通过 synthetic tests 后，才由负责人另行安排一次 final evaluation。Auto-K 仍不得获得真实 novel K；final labels 只用于最终汇总的事后评分，不能用于候选池、K、checkpoint、阈值或配置选择。

## 必须停止的情形

- 新 manifest 审计或数据 fingerprint 不匹配、角色交集非空、hidden view 暴露标签：停止。
- temperature optimizer 未收敛、命中边界、出现 NaN/Inf，或 OOF calibrated NLL 未过新 gate：保存失败证据并停止，不运行 student。
- 任何人试图用 Pilot-B 的 selection 温度结果改写旧 gate，或按新结果删减四臂：停止并报告。
- evaluator、四臂 recipe 或 final 隔离测试未通过：不训练 student/不解封 final。

## 执行人交付与产物保全

执行人须交付 frozen manifest 包、audit/preflight 摘要、完整命令、release commit 与 dirty 状态、dirty patch/参与运行的未跟踪源码、训练脚本哈希、环境信息、逐 epoch history、teacher/student checkpoint 及 SHA-256、OOF 温度折记录、最终 `T_cal`、四臂结果与日志。checkpoint 和逐图 manifest 通过负责人指定的私下渠道传递；GitHub 只提交代码、配置和不含逐图/私密标签的汇总记录。具体保存要求已补入根目录 Pilot-B handoff，Pilot-C 执行前需复制并更新为本协议任务单。

## 审查结论与当前状态

审阅发现并修正了 teacher temperature-fit 与 student conformal-calibration 复用同一批标签的问题；也明确了校准温度只作用于 teacher KD targets、student 推理仍用未缩放 logits，以及 student checkpoint 仍按 known selection accuracy 选取。上述规则、角色数量及候选 manifest digest 已互相核对，故**Pilot-C 方案设计审查通过**。

可复现角色生成器已被 freeze 流程绑定脚本 SHA，并从原始数据审计重新推导预留与 student pool；known temperature-fit role 的 fail-closed schema、三折 pooled OOF teacher gate、KD logits 目标温度接口和 Pilot-C freeze recipe 绑定已实现。Pilot-C teacher 选点仍仅按 selection accuracy，gate 只在恢复 accuracy-best 权重后运行；KD target 校准作用于 teacher logits，uncertainty 权重值不随其变化。失败温度拟合会保存单独失败记录；gate 失败时不会拟合最终 student target temperature，且 student/checkpoint freeze 都会 fail closed。全量测试 **730 passed**（2 个既有 warning），后续小改动的定向回归 **49 passed**；真实 draft preflight 及 generator-to-audit逐图重建通过。GPU smoke 仍需等负责人批准并冻结 manifest、发布干净 SHA 后执行。因此 manifest 未冻结，也没有训练授权；teacher 阶段只有新 OOF gate 通过后才继续 student。
