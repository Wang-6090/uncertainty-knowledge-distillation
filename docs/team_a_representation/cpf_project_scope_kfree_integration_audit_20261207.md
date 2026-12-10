# CPF 与项目主题边界及 K-free 接口审计（2026-12-07）

## 本阶段问题

判断已完成的 CPF/SimGCD 原型能否按开题与中期材料的研究目标继续推进，避免把官方方法的类别数假设、训练目标或结论直接等同于本项目方法。本阶段只核对两份项目报告、现有原型、训练模型接口和发现阶段聚类接口；没有访问数据、生成 split、加载 checkpoint、推理或训练。

## 项目材料给出的边界

- 开题材料把项目定义为开放环境下的统一流程：已知类分类、未知样本检测、无标注新类聚类，并将不确定性感知知识蒸馏列为核心技术路线之一。
- 中期材料进一步限定了当前 CIFAR-100 协议和模块职责：ResNet-34 教师向 ResNet-18 学生迁移；教师不确定性用于逐样本 KD 权重，学生不确定性/分类输出与独立拒识分支服务于不同阶段；候选池筛选后由无标签内部指标自动估计类别数。
- 中期材料明示真实新类类别数仅用于最终回顾性评价，不参与训练、候选选择或 K 选择。故不能将给定总类别数作为模型头维度或 Auto-K 输入，再将其结果宣称为符合项目现有 K-free 自动发现协议。
- 因此 CPF 不是项目核心“不确定性感知知识蒸馏”的直接替代，也不能单独验证该蒸馏贡献。它最多是一个补充的 patch-token 表征增强候选，研究问题应明确为：在固定检测/候选/Auto-K 聚类流程中，CPF 是否相对严格匹配的无 CPF ViT 改善未知候选表征。

## 当前官方方法与本地代码的关键差异

| 部分 | CPF-SimGCD 参考实现 | 本项目要求/本地实现 | 结论 |
|---|---|---|---|
| 分类输出维度 | `K_labeled + K_unlabeled`，类别划分已知总数 | 分类头只需已知类数；未知类别总数由 Auto-K 估计 | 官方 objective 不能不加修改地作为主实验 |
| 学习目标 | known SupCon/CE + unlabeled cross-view self-distillation、均衡项和对比项 | 当前流程有已知类学习、独立拒识/不确定性与候选筛选、聚类；项目另有 KD 比较 | 相似 loss 原语不等于相同方法或实验 |
| 输出/特征接口 | ViT token、投影头、已知+未知联合 logits | `DinoCpfFeatureAdapter` 只输出 `[B,D]` 全局向量；`UKDNet` 输出多头字典 | 当前只能做隔离特征原型，不能接入生产 trainer |
| 下游 Auto-K | 官方 SimGCD 使用已知总类别数先验 | `estimate_num_clusters` 根据候选几何和预先固定上界选择 K | K-free 聚类可保留，但需要新的训练头/runner 适配 |
| 数据隔离 | 上游评估循环会读取 unlabeled 数据真实标签用于诊断 | 中期协议要求未知标签密封，最终指标阶段才揭示 | 上游 loader/评估环节不能照搬 |

接口审计依据：`DinoCpfFeatureAdapter.forward()` 返回单个全局 embedding；`UKDNet.forward()` 返回 `logits/features/rejection_features/proj/uncertainty` 等字典；`build_frozen_candidate_pool_arrays()` 需要 `features`、`projections` 与外部已冻结的 risk/candidate mask；`estimate_num_clusters()` 的输入仅为候选特征及预先配置的 `max_clusters`，本身不读取真实 K。以上意味着 K-free 适配在接口上可设计，但尚未由现有原型实现或验证。

## 可继续方向与不可声称的内容

如继续 CPF，合法且可解释的候选问题是“CPF 是否改善本项目既定 K-free discovery 读出中的候选特征”。一对比较必须使用相同 DINOv1 ViT-B/16 checkpoint、图像预处理/分辨率、token 提取、`CLS + mean(patches)` readout、已知类分类头、优化器/可训练 block、epoch、known-only checkpoint/校准角色与冻结检测/候选/Auto-K/聚类配置；两臂只在是否以 CPF 变换 patch tokens 上不同。不能把 ResNet-CNN 与 ViT+CPF 的直接差异归因于 CPF。

这种适配仍是额外的 GCD 表征 ablation，不是官方 CPF-SimGCD faithful reproduction，也不验证 uncertainty-KD 的因果效果。若研究问题必须继续围绕 A 线 KD，CPF 暂不能取代不合格的 teacher/KD 搜索前置条件；应等待新的独立知识信号或协作接口，而不是把 CPF 包装成 KD 改进。

## 数据实验前仍未通过的门

1. **K-free 训练目标与输出契约**：不得把未知总类别数交给模型 head/loss；须明确已知分类、两视图/无监督表示训练与蒸馏/不确定性分支的关系，避免为了“像 CPF”而保留总 K。
2. **隔离 runner 与标签密封**：需有单独 runner，保证 mixed/unlabeled rows 的未知标签不进入 loss、monitor、checkpoint 选择、阈值拟合、Auto-K 或报告；当前两个 dry-run 只有 synthetic 输入。
3. **模型/候选接口**：补齐并测试 `[B,D]` features、known logits、projection features、拒识/风险分数及 checkpoint provenance；候选导出须和固定 discovery pipeline 连接，不能只测 adapter 形状。
4. **终点评估与来源**：主终点、最小有意义差异、非劣 guard、聚合/区间和停止规则尚未预注册。CIFAR-100 test corpus 已在旧实验中使用，因此新的 CIFAR-100 结果只能按探索性内部 fresh-split screen 描述；若要确认性结论，需在开实验前确定独立评估来源（可评估报告提到的 CUB-200-2011，但先核实数据可用性、类别协议和所有权）。
5. **资源与恢复**：合成显存探测不等于完整训练吞吐/内存；要明确 batch、epoch、checkpoint atomic save、optimizer/scheduler/RNG/sampler/config 恢复、预算与失败停止规则。

## 决策

本阶段**不授权 CIFAR/CUB 数据读取、split 创建或模型训练**。材料边界核准：官方已知+未知总 K 的 CPF-SimGCD 不能作为本项目 K-free 主结果；仅保留 CPF patch refinement 作为可选的补充表征候选。当前下一阶段应先决定研究价值：若保留，则起草严格 K-free 的隔离接口/目标合同并用 synthetic-only 契约测试验证；若目标仍限定于 uncertainty-KD 主线，则停止 CPF 实施，寻找真正独立且有来源依据的新知识信号。

## 完成本阶段检查

- 直接抽取并核对开题及中期 DOCX 中的研究目标、任务、类别数使用、评估职责；PowerShell/ Python UTF-8 原文提取成功。
- 只读检查 CPF adapter、SimGCD objective、UKDNet、frozen candidate pool 与 Auto-K 接口；没有更改这些源代码。
- 未访问 CIFAR 文件或历史 test 输出，未创建 split、加载 checkpoint、执行推理/训练；未改默认、未提交或推送。

