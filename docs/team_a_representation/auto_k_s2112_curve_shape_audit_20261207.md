# Auto-K silhouette 曲线形态审计（seed 2112，2026-12-07）

## 目的

既有 seed-2112 Auto-K selector 报告已指出 silhouette 的 K 误差较大，并建议只读查看已保存曲线，判断是搜索上界限制还是内部指标曲线本身的偏好。本次仅作冻结输出诊断，避免重新运行模型/聚类或根据 test 标签反向改 selector。

## 数据来源和审计隔离

来源为 `analysis/auto_k_selector_s2112.json` 中 silhouette arm 的 `cluster_diagnostics`。分析只提取每个候选 K 的 `k` 与无标签 silhouette 值；不读取报告里的 ground-truth K、ACC/NMI/ARI、未知类别标签或候选纯度等回顾性字段。没有重新载入特征、图片、split 或 checkpoint；未拟合新聚类器、训练或修改任何 selector/默认配置。

该历史实验本身的 selector sweep 已通过其报告的 label-flow audit；本审计只重新汇总原来保存的无标签内部指标，不构成新的性能实验或确认性结论。

## 观测

- 记录范围是 K=2…50 共 49 个点，最大 silhouette 出现在 K=26，值为 `0.123206`。
- 搜索上界 K=50 的 silhouette 为 `0.111586`，即峰值的约 `90.6%`。曲线没有在上界持续上扬，因此“真实选择只因 max-K 上界截断”不是这条曲线的直接解释。
- 紧随其后的最高点是 K=33，`0.121272`，比最大值低约 `1.57%`；此后 K=30、32、31、44、28、47 也都进入前八。高 K 区域仍有与峰值接近的局部高点。
- 从 K=2 到约 K=20，silhouette 总体上升；之后进入非单调起伏的宽平台，而不是出现一个与其他 K 明显分离、可解释为稳健类别数的尖峰。

以上只说明 silhouette 对这批候选几何给出一个弱峰值/平台，不证明 K=26 或任何其他 K 更接近语义类别数。不能据此把搜索上界加大、把平台端点当 K、或挑选某个 K 作为新默认。

## 对下一步设计的含义

seed 2112 的 selector sweep 已比较 silhouette、composite、random-initialization stability 和 diagonal-GMM BIC；seed 2120 的后续审计还比较了 bootstrap assignment stability。它们没有解决 K 偏差。本次曲线补充的不是另一个 selector 结果，而是一个机制诊断：silhouette 的单点最大值可能对小幅曲线噪声敏感。

若未来要重新研究 K 选择，应在独立 fresh split 上预先注册一种**对候选池重采样后内部指标不确定性**的规则（例如对每个 K 计算 subsample silhouette 分布，再按预先写死的保守规则选 K），并与原 silhouette 在相同冻结特征/候选池上配对；这与现有“不同随机初始化下簇分配 NMI”及 seed-2120 的“bootstrap cluster assignment NMI”不同，前者估计 metric-vs-K 曲线的抽样不确定性，后两者评价 assignment 稳定性。实验前仍须用合成数据测试边界情况、固定重采样方案/主终点/停止规则，并保留 test/unknown labels 到最终回顾评价。不能用 seed 2112 这条已看过的曲线调好阈值后再把同 seed 结果当作验证。

这只是可验证的候选设计，尚未证明优于现有 selector；若没有独立评估源或预算，不应启动新 sweep。当前不改 selector、不训练、不建 split。

## 复核记录

- 只读字段：`arms.silhouette.metrics.cluster_diagnostics[*].{k,silhouette}`。
- 关键值复算：49 个 K；峰值 K=26；K=50/峰值比 `0.90568`；第二高 K=33，与峰值相差约 `1.57%`。
- 来源报告：[`auto_k_selector_s2112_20261025.md`](../../analysis/auto_k_selector_s2112_20261025.md)；机器 JSON：`analysis/auto_k_selector_s2112.json`。
- 本次没有代码/数据/模型变更，无训练、推理、split 创建或提交推送。
