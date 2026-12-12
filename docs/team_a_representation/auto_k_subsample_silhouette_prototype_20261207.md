# 重采样 silhouette 不确定性 Auto-K 原型（2026-12-07）

## 研究问题

seed 2112 保存的 silhouette-vs-K 曲线不是搜索上界持续截断，而是 K=26/33 等中高 K 的弱峰与平台。因此尝试一个不使用真实 K/标签、只使用候选池特征的保守规则：重复对候选池无放回抽样，在每个样本子集上计算 silhouette-vs-K 曲线，以峰值均值的一个标准误为容差，选择落在容差内的最小 K（one-standard-error rule）。其目标是避免把噪声造成的单点最高 silhouette 过度解释为精确 K；是否改善 Auto-K 仍未知。

## 固定原型合同

隔离实现位于 `novel_discovery/auto_k_uncertainty.py`，未接入 `pipeline.py`，不改变现有 `silhouette`/Auto-K 默认行为。

- 输入只有二维、有限的候选特征 `features` 与预先设置的 `max_clusters`；接口不接受标签。
- 默认 20 次独立无放回 80% subsampling；每次抽出的同一行索引用于所有 K，形成配对曲线。
- 每个子集上对每个 K 运行 KMeans (`n_init=10`) 并计算同子集 silhouette；每个 K 的 SE 按跨 subsample 得分计算，固定选取规则为：`k* = argmax mean silhouette`，cutoff=`mean(k*) − SE(k*)`，返回 mean≥cutoff 的最小 K。
- 返回完整逐 K 均值、SE、是否落入 one-SE 区间、峰值 K 与 cutoff，便于复核；无效 partition、非有限输入与错误参数 fail-fast。
- 所有随机性由一个固定 seed 决定。重复 KMeans 初始化由 `n_init` 平均，随机种子对每个 K 固定，重复间变化只来自候选行子样本。

这是在同一子集上 fit 与测 silhouette 的内部几何稳定性估计，不等同于 held-out generalization estimate；one-SE 规则也不保证语义 K 一致。subsample fraction、重复数和 one-SE multiplier 都是设计参数，当前只作为原型默认值，不能事后按 CIFAR test 标签调优。

## 合成数据预检

新测试 `tests/test_auto_k_uncertainty.py` 仅用 sklearn synthetic blobs 验证：

1. 三个明显分离簇的无标签输入下，峰值均值 K 与 one-SE 输出均为 3；
2. 人工指定一条含平台的均值/SE 曲线时，纯 one-SE 选择函数确实取最小合格 K；
3. 固定输入与 seed 会返回完全一致的逐 K 诊断；
4. 非二维输入和重复点导致的塌缩 KMeans partition 会被拒绝，而不是产出无效 silhouette。

Focused tests：`4 passed`；模块/测试 `py_compile` 通过。重复点边界用例会使 sklearn 发出预期的 `ConvergenceWarning`，随后被 fail-fast 检查拦截；不影响其他测试。首轮测试暴露并纠正了一处测试假设错误：4 行数据会被实现保护下限提升到 4 个抽样行，无法作为“太小 subsample”测试；最终断言改为验证塌缩 partition 的失败处理。实现本身无需为适配错误 fixture 而改动。

## 是否进行真实候选池试验

暂不进行。seed-2112 与 seed-2202 的已保存发现目录只保留 `discovery_detail.json`/逐 K 诊断、score 和 calibration 文件，没有 candidate feature matrix；seed-2202 报告已显示官方 CIFAR-100 test corpus 被历史项目反复使用，不能拿它来调 one-SE multiplier 或挑选子样本比例。重新提取 embedding 需要重新加载模型/图像并构造数据流，当前也没有独立外部评估池或预注册的新数据角色。不能把合成测试通过误写为真实 Auto-K 改善。

## 下一道实验门

只有在下列条件满足后才值得应用于真实候选池：

1. 有独立且角色清楚的 unlabeled candidate feature artifact，标签不会进入抽样、silhouette、one-SE 计算或 selector/checkpoint 选择；
2. 事前固定 candidate source、PCA/归一化、K 范围、sample fraction、重复次数、KMeans 初始化数和 one-SE multiplier；
3. 先配对报告基线 silhouette 与 one-SE K 的 K 估计/稳定性，再用密封标签仅做最终回顾评价；至少跨预注册 fresh splits 报告，不基于单 split 调参；
4. 将 candidate-only NMI/ARI 和 Auto-K error 设为结果终点/guard，并记录候选池大小与已知误拒。若仍没有独立来源或新增表示只来自 seed-2202 旧 test pool，则停止，不启动正式实验。

本阶段产物是隔离原型与合成测试，不是方法结论，不授权改默认、不授权真实数据训练/推理。无训练、无 split 创建、无本地数据或 checkpoint 加载、无提交或推送。
