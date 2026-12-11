# 不确定性估计器资格筛选协议草案（2026-12-09）

## 状态与目的

**状态：设计草案，未注册、未执行。** 本文只把 2026-12-09 证据对齐审计提出的下一问整理成可审查流程；不授权生成 split、训练/推理或读取新标签。

研究问题是：冻结教师的候选 uncertainty source 能否在未参与教师拟合和 checkpoint 选择的 known-only 样本上识别教师分类错误，并提供超过普通 max-softmax confidence 的信息？这是 uncertainty-KD 的前置筛选，不直接检验蒸馏是否改善新类发现。

## 假设边界

- `head`：现有模型的 learned uncertainty/risk proxy。它的监督来源、输出变换和训练角色须在具体 teacher config 中核验；不预先称为 aleatoric uncertainty。
- `mc_epistemic`：按当前 inference 实现，以 MC-dropout predictive mutual information 计算的 epistemic estimate。dropout 开关、pass 数、aggregation 与随机种子须固定。
- `mc_predictive_entropy`：MC predictive distribution 的熵，作为混合型 uncertainty score 单列。
- `max_softmax_error`：`1 - max softmax probability`，是必要的简单基线。若复杂 uncertainty source 不胜过它，就没有理由仅凭其与错误相关而引入 KD 权重。
- teacher error 只代表 top-1 错误；真类概率、NLL、真类 rank/top-5 是软目标可靠性的辅助代理。它们不证明某个输出对学生或 novel classes 有因果蒸馏价值。

对 MC 候选，主 error target 必须与未来实际被蒸馏的教师输出一致：沿用 `teacher_kd_uncertainty` 的 MC mean logits，取其 argmax 定义 teacher error；基线定义为 `1 - max(softmax(mean_logits))`。MC mutual information / predictive entropy 按现有 `mc_predict` 对 dropout probabilities 的定义计算。不得把 deterministic-logit confidence 与 MC score 混用为主比较，也不在资格筛选中搜索 pass 数；若沿用当前 KD 实现，pass 数固定为 4。MC mean-probability argmax 与 mean-logit argmax 的不一致率只作实现一致性诊断。

## 设计原则与数据角色

若仍有候选 estimator 进入资格实验，使用一个全新冻结 teacher checkpoint，并为该 teacher 固定互斥的 known-class `fit`、`selection`、`calibration`、`qualification` 图像角色。所有角色在同一组已知类别中按类分层；teacher 仅用 fit 训练、只用 selection 选 checkpoint。calibration 只用于把每个 estimator 映射到 teacher-error 概率，qualification 只作一次最终评估。qualification 标签必须在所有模型、score、变换、calibrator 和分析代码冻结后才解封，并且不得回馈超参数或方法选择。

对同一 qualification 行，teacher 只运行一次确定性前向，缓存 logits/head 输出；MC source 另按已固定 pass 数执行。评分及 label mapping 必须通过样本 ID 与 teacher known-class 顺序断言一一对齐。qualification loader 只能构造 known-only 数据；测试集、unknown class、novel pool、discovery threshold 与聚类均不在本协议中出现。

当前并不具备直接注册的条件：CIFAR-100 既有图像角色在多轮实验间有大量重叠，且同一验证语料已参与方法开发；stanford_dogs 许可未核实且图像来源与 ImageNet 有重叠。若使用 CIFAR，本轮只能标为内部筛选，不能声称独立确认；若要求外部确认，必须先解决数据许可/来源与全流程数据角色。不得把 seed 号不同当作图像级独立性证明。

## 候选去重

现有 known-only uncertainty alignment 已在 seeds 2173、2176、2180、2181 把 learned head 与 max-softmax confidence 同时用于 teacher-error 排序。四份报告的 3,000-row known-validation AUROC 均显示 head 较差：

| Seed | Head AUROC | Max-softmax error AUROC | Head − baseline |
|---:|---:|---:|---:|
| 2173 | 0.7506 | 0.7903 | −0.0397 |
| 2176 | 0.7561 | 0.8112 | −0.0551 |
| 2180 | 0.7548 | 0.8233 | −0.0686 |
| 2181 | 0.7843 | 0.8099 | −0.0256 |

这四个验证集不是独立确认样本，且对应类别/角色经历过项目方法开发；故只作去重与内部停线证据，不能宣称总体显著性。但四次均未显示 head 超过简单基线，协议不再为同类 learned head 安排新的资格筛选。若以后 head 的监督目标或结构有实质改变，须形成独立假设并说明为何历史失败不适用。

`mc_epistemic` 与 `mc_predictive_entropy` 尚未在可追溯的 known-only estimator 报告中与同一 max-softmax baseline 做过统一配对、跨类别的 qualification 对比；只保留它们作为可能的剩余候选。过去 MC-KD 的端到端 no-go 仍然有效，不因本协议而重新打开；此候选最多检验排序/校准是否有增量，不可据此单独启动新 KD training。

## 冻结测量

### 主端点

对每个 source 计算 teacher-error AUROC，并报告与 `max_softmax_error` 的逐样本配对差值。source 方向在见 qualification labels 前固定为“数值越高越不确定”。主 estimand 是当前 split 固定的 60 个 known classes：用每类内分层 paired image bootstrap（类别固定、各类按原设计样本数重采样）给出差值区间，避免把语义类别误当作从自然大总体随机抽样。另报告“类别 + 类内图像”两层 bootstrap，作为对跨类别泛化的保守敏感性分析；CIFAR-100 当前 60 个 known classes 不是随机可交换的完整类别总体，因此两层区间不得单独解释为任意类别总体置信区间。需同时报告全局 AUROC 与宏平均 classwise AUROC、每类方向及有效类别数，检查总体结果是否被少数高误差类主导。

### 次要端点

- error average precision、Brier score、NLL、ECE（15 个等频箱）和 calibration slope/intercept。Brier/ECE 等概率型指标只对在独立 calibration role 拟合的同一种预先指定 logistic calibrator 评估；同时报告未校准分数的排序指标。不得在 qualification role 拟合 calibrator 或选择校准方式。
- 不确定性五分位的 teacher error rate、真类概率、真类 reciprocal rank、top-5 真类率；分位边界只在 calibration role 确定并冻结。
- 按类别的 AUROC/误差排序方向及类别 bootstrap 区间，报告不可估计的类别数与有效样本数；不以空子组的补值代替结果。
- MC 运行的重复性：预先固定 pass 数、dropout 模块集合、augmentation（关闭随机图像增强）、温度与概率聚合；记录 MC 随机种子及估计波动，不依据结果增减 pass 数。

## 数据预算可行性（候选，非注册）

CIFAR-100 每类 500 张训练图。若仅作内部资格筛选，可在每个 known class 内考虑互斥分配 `fit/selection/calibration/qualification = 400/25/25/50`，60 类合计 `24,000/1,500/1,500/3,000`。qualification 每类 50 张，和历史 known-validation 行数同量级；calibration 每类 25 张用于拟合一个预先固定的低容量 error-risk calibrator。代价是 teacher fit 比既有 450/class 配方少 3,000 张，即少约 `11.1%` known-train 图，teacher recipe/selection 噪声可能变化，须在注册时明示。

此预算只说明角色数在原 CIFAR known-train pool 内可容纳，不证明精度足够。历史 3,000-row error prevalence（约 `40%–49%`）提示总体 error 数量不会稀少，但旧文件没有逐样本配对分数，无法可靠算出 class-stratified paired-AUROC 区间宽度或 MC source 的增量功效。因此在分配外部候选前，不得把 `50/class` 当已证明合格的 qualification 样本量。需要先基于可审计的设计模拟冻结最小效应和目标区间精度；模拟输入只能来自清楚标记的 known-only 设计假设/历史汇总，不得将旧 validation 的实际效应当作资格结果。

### 已有冻结模型的设计精度探针（12 月 10 日）

为补足单纯汇总 JSON 缺少协方差的问题，只在既有 seed `2173/2176` 冻结 teacher 的 3,000-row **known-validation** 上重新推理，使用 deterministic CIFAR transform、4-pass MC；仅临时保留逐样本 known labels、MC mutual information、predictive entropy、mean-logit max-softmax error 与类别 ID。以 mean-logit top-1 定义 teacher error，按 60 类先有放回抽类别，再在抽中的每类 50 行内有放回抽图像，500 次 bootstrap；只输出配对差值 bootstrap 的标准差和中央 90% 区间宽度，不输出/使用 AUROC 差值中心或方向，不据此选 estimator。结果：

| Historical seed | Rows / classes | MI mean 90% width / MC-seed SD | Predictive-entropy mean 90% width / MC-seed SD |
|---:|---:|---:|---:|
| 2173 | 3,000 / 60 | 0.0359 / 0.0057 | 0.0130 / 0.0020 |
| 2176 | 3,000 / 60 | 0.0358 / 0.0122 | 0.0127 / 0.0011 |

这是**设计精度探针，不是资格结果**：两个 checkpoint 的 known validation 曾参与 checkpoint selection，且 CIFAR 图像角色参与过此前方法开发；本计算仅为了估计 3,000 行在当前 teacher/score 相关结构下的宽度，不能用 observed direction/gain 决定后续方法。每个 teacher 用三个固定 MC RNG seeds、每次 4 passes；每个 realization 内做 500 次类别及类内图像两层 bootstrap。表中 MC-seed SD 是三次配对 AUROC 差值估计的标准差，只汇报离散量、不报告均值方向。重复运行表明 MC-seed 波动不可忽略，尤其 MI；正式协议还需预先冻结 seed 数及综合区间方法，且 3 repeats 只够粗略规划、不构成 Monte Carlo 精度保证。初次 class-only bootstrap（无类内图像重采样）已废弃，以两层结果为准。数据访问仅包括两 split 的已知验证图像与其 known labels；未构造或迭代 unknown pool、novel/test dataset，未训练或生成 split。

进一步对每类目标样本数 `10/20/25/40/50/75/100` 做分层有放回 subsampling（每个样本数 × MC realization 400 次 bootstrap；沿用以上两个已知 validation，仅作设计 precision curve）。当类别固定时，50/class（3,000 rows）的平均中央 90% paired-AUROC bootstrap 区间宽度为 MI `0.0227–0.0229`、predictive entropy `0.0082–0.0089`；100/class 可分别收窄到约 `0.0155–0.0169`、`0.0058–0.0060`。若同时重采样类别与类内图像，50/class 的宽度约 MI `0.0349–0.0353`、entropy `0.0128–0.0141`；100/class 仍约 `0.0318–0.0325`、`0.0116–0.0131`，显示该区间主要受类别间异质性影响。前一组适合作为“给定此 60 类”的图像采样精度；后一组仅提示类间异质性风险，不能靠同一 60 类增加图像数消除。两者都不含资格实验最终需有的 teacher/source-role 变化。该曲线基于旧 validation 且用 bootstrap 模拟目标预算，不能作为正式功效证明或选择 score 的依据。

### selection role 精度审计

候选角色预算 `400/25/25/50` 中，selection 为 25/class（1,500 rows）。用 seed `2173/2176` 已有 known-validation 的 60 个类内错误率估算分层准确率抽样方差，25/class 的总体 teacher accuracy 标准误约 `1.15–1.16 pp`，正态近似 95% 半宽约 `2.26–2.28 pp`；50/class 则约 `0.81–0.82 pp`、半宽 `1.59–1.61 pp`。这只是 accuracy 均值的条件近似，不含 checkpoint 多轮择优产生的 winner's curse，也不估计相邻 epoch 差值。

现存 `train_history.json` 只保存每 epoch 总体 known accuracy，没有逐样本 epoch predictions；teacher 训练未保存 epoch checkpoints。因此不能用现有文件模拟 25/class 与 50/class 对 best-epoch 排名的配对稳定性。两个历史训练中最佳 epoch 与次佳总体 accuracy 差约 `3.8–4.6 pp`，但该单一差异不能证明新训练配方总能以 25/class 稳定选中 checkpoint。结论是 25/class selection **尚未资格化**，不能简单称充分或不充分。

预算决策应一起考虑 fit、selection、calibration、qualification，而不能只为增大资格样本把 selection 压到 25/class。至少比较两种透明方案：保留 `400/25/25/50`，并把选择噪声作为显式限制；或保留 selection `50/class`，从 calibration/qualification 角色调减样本并接受更宽的 estimator 区间。两者的适用性取决于预先确定的最小有意义估计器增益与对应精度门。当前由于该效应门缺少下游效用依据，暂不选任一分配，也不生成 split。

工程隔离要求也已具体化：不得复用 `build_data_bundle`，因为它会构造 unknown pool、open-validation pool 和 CIFAR test dataset。未来 runner 应单独构造 known-filtered CIFAR train view、从 role manifest 读取 indices，并断言只实例化 train source；qualification label 只能在 teacher/config/score/calibrator/分析配置哈希冻结后进入评分汇总。该实现仍未编写。

## 晋级门与停止规则

在实际生成 split 前，仍须用历史 **known-only** 统计完成样本量/区间精度论证，并冻结最小有意义 AUROC 增益、误差子组最低有效数、类别覆盖门、bootstrap 方案和缺失指标规则。当前不指定一个事后可调的数值门槛；这一缺口关闭前不得生成 split 或开始训练。

注册后的晋级须同时满足：

1. 至少一个预先指定 source 相对 max-softmax 的 paired AUROC 增益达到冻结的最小效应，且其 class-stratified interval 下界高于 0；
2. 该 source 的 classwise 结果不由少量类别独占，且达到冻结的类别覆盖/有效样本门；
3. calibrated error-risk 的 Brier/NLL 不劣于冻结门槛，且分位上的 error/rank 方向符合预设方向；
4. 多个 source 若均通过，按预先指定的主端点与 tie-break 规则选择一个；不得结合 qualification 表现新造融合器。

任何一项失败：估计器门 no-go，不进行新 KD 权重实验，也不从同一数据反复挖替代阈值。通过只表示“在这个 known-only teacher/error 任务上可作候选风险信号”，不表示已提升 GCD；之后必须另行注册 CE / standard-KD / 单一 uncertainty-KD 配对实验并有独立下游评估来源。

## 代码与运行前审查清单

已有 `scripts/audit_teacher_uncertainty_alignment.py` 能加载冻结 teacher、计算 head 对错误的排序、置信基线及部分分位/权重诊断；当前接口没有同时、可审计地导出三种 source 的统一 paired score、calibration-role 概率校准、类别分层 bootstrap 和角色 hash 断言。四份相关历史 JSON 仅保存总量、AUROC 和分位汇总，没有逐样本 paired score，不能从中还原 AUROC 差值的类别 bootstrap 区间或做可信的配对精度/功效分析；其中验证样本量为 3,000、60 类每类约 50 行，只可用于描述以往 error prevalence 与角色量级，不能充当新 qualification role。不得将旧输出直接视为本协议实现。正式注册前须先做只读接口/泄漏审计，并新增独立 runner 与测试覆盖：角色索引互斥、known-only loader、checkpoint/config/split digest、teacher class order、source score 方向、MC 聚合一致性、bootstrap 配对单位及禁止覆写报告。任何新 runner 不应写入默认训练/发现路径。

## 现有工作去重与当前决定

已有 seeds 2173/2176/2180/2181 的 learned-head 对比、seed 2173 uncertainty alignment、seeds 2114–2116 MC-KD 和 2132–2134 UA-DKD 结果，已经证明 learned head 未胜简单 max-softmax 排序基线；MC 权重机制实际生效，但目前没有它相对简单基线的统一跨类别 error qualification 证据，也不能证明 GCD 受益。本草案只考虑是否值得评估剩余 MC estimator 候选，不能把它改写成再做一次固定 teacher eligibility gate；12 月 6 日暂停的 teacher eligibility 草案不提供本协议的样本量、端点或阈值。

**当前决定：先不运行资格实验。** 学习得到的 uncertainty head 从剩余候选表中移除，不重复验证。历史验证上的精度探针显示：固定 60 类时 50/class 的 paired-AUROC 90% 图像 bootstrap 区间宽度 MI 约 `0.023`、predictive entropy 约 `0.008–0.009`；类别也重采样时约 `0.035` 与 `0.013`，且加到 100/class 仍由类别异质性形成明显区间下限。独立 4-pass MC realization 间的配对差值估计 SD 分别最高约 `0.012` 和 `0.002`。由于只用了两名曾参与 checkpoint selection 的教师及三个 MC seeds，这些数字只作设计提示。下一步要先解决（1）是否接受 CIFAR 内部筛选级别；（2）选择有实际依据且能由目标 precision 支持的最小 AUROC 增益；（3）冻结主推断为给定的 60 个 known classes，并将两层类别 bootstrap 作为异质性敏感性结果；（4）预先定义将图像与 MC RNG 变化纳入的不确定性区间/功效设计；（5）冻结 teacher recipe 与 source-role 账本。任何新 seed 都不能消除既有数据用于方法开发这一限制。外部数据仍须完成许可与来源审查。开题主线保持不变：uncertainty-KD 必须最终由配对下游新类发现评价证明价值。
