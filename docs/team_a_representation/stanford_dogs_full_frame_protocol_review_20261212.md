# Stanford Dogs 整图输入与配对任务前置审查（2026-12-12）

## 输入协议判断

本项目的分类、拒识和候选聚类管线以整张图像为输入。Stanford Dogs 官方传统基线使用标注 bounding box；若项目改用 bbox，需要为 hidden/novel 样本决定是否能读取 annotation 文件，容易把额外的目标定位信息带入协议，也会使结果不能与本项目现有图像级管线直接对照。因此本候选外部验证采用**整图输入**，不读 Dogs bbox 标注。结果只解释为“项目整图协议下的细粒度外部验证”，不与官方 bbox 基线横向比较。

已实现并由 recipe digest 约束的图像预处理：完整画面等比例缩放到不超过 224×224，居中填充至正方形；填充色近似 ImageNet RGB 均值；训练只做随机水平翻转，评估不作随机增强；最后按 ImageNet mean/std 归一化。这样保留完整画面且不拉伸纵横比。合成测试覆盖确定性、输入尺寸和非裁切行为。

Dogs 图片来源与 ImageNet 相关，因此预定各臂均从随机初始化训练，不加载 ImageNet 预训练权重。

## Draft manifest 的角色适配

最新 draft 72/48 类划分、safe train/test 为 11,931/8,523。Known teacher fit 有 5,732 张（每类 76–80），selection 与 calibration 各 720 张（每 known 类恰好 10 张）；student labeled 为 2,858 张（每类 38–40），hidden pool 为 7,633 张。清单审计证明 known 角色互斥、student labeled/hidden 互斥、selection/calibration 不参加 student train、student train pool 完整，safe train/test exact-content disjoint。

这些行数支持搭建 CE、standard-KD、uncertainty-KD 三臂配对实验，但不自动证明 checkpoint selection 稳定或方法有足够检验力。Selection/calibration 每类 10 张是当前分层预算；必须按 known-only 规则报告其不确定性，不能看 novel/test 结果调节模型。

## 不确定性来源的比较设计修订（2026-12-12）

uncertainty-KD recipe 目前必须显式选择不确定性来源。项目代码默认使用 learned teacher uncertainty head；历史四组 known teacher-error 配对中，该 head 的 AUROC 均低于 max-softmax error 基线（差 `−0.0256` 至 `−0.0686`），只构成内部停线证据，不是独立 Dogs 结果。另两种可选来源是 MC epistemic 与 MC predictive entropy；虽已实现，但 MC-KD 的既有下游结果未支持继续搜索，且尚无合格的独立 source 资格证据。不能在 recipe 中留下默认值，让运行时悄悄决定 treatment。

现在不必在 head 与 MC 之间提前二选一：采用 CE、standard-KD、head-weighted KD、MC-epistemic-weighted KD 四臂，同一教师确定性 logits 作为所有 KD 目标，head/MC 只改变逐样本权重信号。这样 head vs standard 检验现有默认信号的增量，MC vs standard 检验替代估计器的增量，MC vs head 则是估计器消融。为避免权重整体尺度混入，受控比较两种 uncertainty 权重都用 mean-normalized `exp(-u)`；这与历史 raw-weight 配方不同，历史数据仍单独解释。MC 次数固定为现有默认 4，不搜索。

这个设计解决了 source 与 KD soft target 同时变化的归因混杂，但尚不构成训练许可或完整 Dogs recipe。Dog manifest 仍为 draft，许可条款仍待独立核实，teacher 训练配方/质量门、student 全部共享损失参数、smoke-run 及 sealed 结果账本仍需冻结。合同详见 [`uncertainty_source_matched_kd_contract_20261212.md`](uncertainty_source_matched_kd_contract_20261212.md)。

## 训练前仍需闭合的检查

1. 用户/指导教师对 Stanford Dogs 学术训练可用性的判断记录为初步同意；公开图像许可仍未从 Stanford/ImageNet 来源条款中独立核实。
2. 用户确认 uncertainty-KD 使用的 teacher uncertainty source。
3. 固定 teacher 的 from-scratch known-only recipe、selection rule 和质量准入门；当前 manifest 的 10/class selection 需保留为事实，不得用 novel/test 指标选 teacher。
4. 在真实训练前完成训练代码的合成 smoke，验证双模型显存、resume、日志白名单和每臂 run identity。

在上述前置检查闭合之前，manifest 继续保持 draft，runner 保持 dry-run-only，不启动 teacher/student 训练。
