# One-SE Auto-K 合成压力测试预注册（2026-12-07）

## 目标与边界

在尝试真实数据前，用受控合成几何检验“候选池 subsampling silhouette + one-SE”是否至少有合理的边界行为，以及何种簇形态会使它系统低估/高估。合成类别标签只用于算 K 估计误差，不传入任何 selector；这不是 CIFAR/CUB 性能证据，也不能用来选择真实数据的参数。

## 预先固定的比较

- baseline：全样本 KMeans silhouette argmax，搜索 K=2…10；`n_init=5`，与 treatment 对齐。
- treatment：当前隔离 prototype；20 次 subsampling 默认被本次压力脚本显式固定为 12 次，80% 无放回、one-SE multiplier=1.0；每个 K `n_init=5`。这一预算降低只为让多 seed 合成 stress 可运行，不是推荐真实实验参数。
- 同一合成样本矩阵用于两臂；逐数据 seed 配对。真实生成 K 固定为 6，范围均包含 6。
- 每个情形使用数据 seeds 100–109，共 10 次独立生成；结果按每情形汇总 selected K 的均值/标准差、精确恢复率、K 绝对误差与 under/over 方向，并给出配对的绝对 K error 差。

## 合成几何

样本数 600、维度 8、总类别数 K=6。四种预设情形：

1. balanced separated：6 个平衡、高分离高斯簇；
2. imbalanced separated：相同分离程度，但簇大小为 200/130/100/70/60/40；
3. balanced overlap：6 个平衡、中心距离收缩且簇方差升高的高斯簇；
4. hierarchical pairs：6 个小簇分成 3 对，每对围绕一个较大 coarse center，检验多尺度结构下单一 K 的不适定性。

生成器固定，但每个 data seed 使用不同随机中心/样本；没有搜索 separation、噪声、比例、K 范围、sample fraction、one-SE multiplier 或其他 selector。

## 通过/失败如何解释

本压力测试不设“必须胜过 baseline”的阈值。若 one-SE 仅在宽平台上减小 K 波动、但也造成普遍低估，则它只能算保守选择规则，不值得直接进入数据实验。若在强分离条件都不能恢复 K=6，说明实现/契约需先查。层级结构下两方法差异被视作 ambiguity diagnostic，不从单一生成设置选胜者。无论合成结果如何，真实实验仍需独立候选池、sealed-label 角色、预注册指标和至少多 split 评估。

## 实现

可复现 runner：`scripts/run_auto_k_synthetic_stress.py`。机器结果写入被忽略的 `analysis/auto_k_subsample_silhouette_synthetic_20261207.json`；若输出已存在 runner 拒绝覆盖。实验开始前完成本协议和脚本；只生成 synthetic feature matrices，无访问项目数据或 checkpoint。

## 结果与判定

按上述冻结配置执行 40 个配对样本（4 种几何 × 10 个生成 seed）。one-SE 与全样本 silhouette argmax 在 **40/40** 个配对中选出相同 K；每个几何下配对 K 绝对误差变化均为 `0.0`，因此本测试没有显示 one-SE 的选择收益：

| 合成几何 | 两方法共同的平均 K | 精确恢复率 | 平均绝对 K 误差 | 误差方向 |
|---|---:|---:|---:|---|
| 平衡、分离 | 5.8 | 90% | 0.2 | 10% 低估 |
| 不平衡、分离 | 5.8 | 90% | 0.2 | 10% 低估 |
| 平衡、重叠 | 3.7 | 10% | 2.3 | 90% 低估 |
| 层级配对簇 | 2.9 | 0% | 3.1 | 100% 低估 |

预注册判读：当前 one-SE 原型在这些设定中未优于基线；重叠及层级几何暴露的是 silhouette 两种规则共同的低估，one-SE 没有缓解。故该原型**不进入真实数据实验、不接生产 Auto-K、不改默认参数**。不事后搜索 multiplier、抽样比例、K 范围或生成分布来制造差异；若以后有独立候选池，只能基于新的、独立预注册研究假设重启评估。此结果只描述合成生成器与所测预算，不足以推断真实数据上的等价或无效。

机器结果为 `analysis/auto_k_subsample_silhouette_synthetic_20261207.json`，SHA-256 `FAD0287A3F6E54D09975BCB3E9AD70FB0F85677E6343B16B83DB2560874D1295`。未读取真实项目数据、模型 checkpoint 或标签；未生成 split、推理或训练。
