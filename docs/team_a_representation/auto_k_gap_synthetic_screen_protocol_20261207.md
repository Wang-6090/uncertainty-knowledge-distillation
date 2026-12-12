# Gap Statistic Auto-K 合成筛查预注册（2026-12-07）

## 问题与边界

one-SE silhouette 原型未改善普通 silhouette argmax。为测试一个机制不同的、经典的 K 选择规则，在完全合成数据上做一次固定配置的 Gap Statistic screen。它仍是候选筛查，不是项目实验，不访问 CIFAR/CUB、模型或 split，不改变生产 Auto-K。

## 冻结比较

- baseline：既有全样本 KMeans silhouette argmax，K=2…10，`n_init=5`。
- candidate：Tibshirani-style Gap Statistic。先将特征 PCA 旋转到主轴，在旋转坐标的逐维 min/max box 中生成均匀 reference sets；每个 K=1…10 用 KMeans inertia 作为 within-cluster dispersion，`Gap(k)=mean(log W_ref)-log W_data`；按最小 K 满足 `Gap(k) >= Gap(k+1)-s(k+1)` 选取，其中 `s(k)=sd(log W_ref)*sqrt(1+1/B)`。
- 固定 `B=10` 个 reference sets、`n_init=5`、seed schedule、PCA/reference 采样和 K 范围；不根据结果改 B、范围或数据生成器。
- 沿用既有 4 种几何、每种 10 个生成 seed、N=600、D=8、真实生成 K=6。标签只用于事后评分，不能进入 GAP 或 silhouette 选择。

## 终点与决策

预先把平衡分离、不平衡分离、平衡重叠三类作为 K 可辨识主筛查集（30 个配对生成 seed），层级配对簇只作为歧义诊断，不纳入主筛查 MAE。报告每种几何和总体 MAE、精确率、低估/高估率、逐 seed 选择结果，并与 silhouette 同 seed 配对。

只有 Gap 相对 silhouette 的主筛查 pooled MAE 至少降低 0.5 个 K，且两个分离几何合并的精确率下降不超过 5 个百分点，才进入下一轮独立合成 stress；否则判当前 Gap 配置 no-go。无论结果如何都不进入真实数据，不对这批结果调参；重新提出的方法必须有独立动机和新预注册。

## 执行与复现

runner 为 `scripts/run_auto_k_gap_synthetic.py`，结果写入被忽略的 `analysis/auto_k_gap_synthetic_20261207.json`，拒绝覆盖已有结果。实现/选择规则测试位于 `tests/test_auto_k_gap_synthetic.py`。本实验仅能检验有限合成生成器上的规则边界，不能证明任何真实数据收益。

## 结果与判定

执行后 Gap 在主筛查三类共 30 个 seed 的 pooled MAE 为 `0.8`，silhouette 为 `0.9`，绝对改善仅 `0.1 K`，未达到预设的 `0.5 K` 门槛；分离类合并 exact rate 为 Gap `100%`、silhouette `90%`，通过第二个门槛。按联合停止规则，整体仍是 **no-go**，不进入下一轮 stress、不运行真实候选池。分项为：

| 合成几何 | Gap MAE / exact rate | silhouette MAE / exact rate | 说明 |
|---|---:|---:|---|
| 平衡、分离 | 0.0 / 100% | 0.2 / 90% | Gap 小幅更好 |
| 不平衡、分离 | 0.0 / 100% | 0.2 / 90% | Gap 小幅更好 |
| 平衡、重叠 | 2.4 / 20% | 2.3 / 10% | Gap MAE 略差且跨 seed 波动较大 |
| 层级配对簇（诊断） | 3.0 / 0% | 3.1 / 0% | 均选择约 3 个 coarse clusters；单一 K 在该结构下含混 |

分离几何的结果不抵消重叠几何上的低估/不稳定；当前配置总体证据不足，不据此挑几何或参数来推进。结果 JSON SHA-256：`7A74FE6D11E66DDA2E97C601F3612121554DCCCE3E5D893530859BAA122C1C52`。测试 `tests/test_auto_k_gap_synthetic.py` 与 one-SE contract tests 合并 `7 passed`；旧 one-SE 塌缩边界仍有 sklearn 预期 `ConvergenceWarning`。本次只使用合成矩阵和标签做事后评分，未访问项目数据、checkpoint 或真实标签，未训练、推理、建 split 或改生产默认。
