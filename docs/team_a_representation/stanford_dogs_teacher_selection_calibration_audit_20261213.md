# Stanford Dogs teacher 选点与概率校准只读审计（2026-12-13）

## 目的

Pilot-A/B 都按 known selection accuracy 选择 teacher checkpoint。Pilot-B 的记录显示
accuracy 在后期提高，但 NLL/ECE 恶化。本任务只审计已有 Pilot-B 产物，判断问题是否主要
来自选点规则和过度自信，不能回改 Pilot-A/B，也不能把本审计结果写成正式 teacher 或
student 结果。

## 输入

由执行人通过受限方式交付已有 Pilot-B 记录：

- 每 epoch 的 known selection accuracy、NLL、ECE、类别覆盖和 epoch 编号；
- 每个保存的 teacher checkpoint 及其对应的 checkpoint hash；
- Pilot-B 的 recipe、manifest/run identity、代码 commit 和环境摘要；
- selection role 的样本索引摘要。不得交付或读取 final/novel 标签。

如果缺少某个 epoch 的 checkpoint，只报告历史指标，不补训、不从 final role 重建。

## 审计内容

1. 重算每个 epoch 的 known-only accuracy、NLL、15-bin ECE、Brier（若记录支持）和
   类别覆盖，并与 `epoch_history` 逐项核对。
2. 并排标出三类 epoch：
   - accuracy 最优 epoch（原 Pilot-B 规则）；
   - NLL 最优 epoch；
   - 在预先定义的 accuracy 非劣约束内 NLL 最低的候选 epoch。
3. 对候选 epoch 做温度缩放诊断。温度只能在独立 known calibration role 上拟合；若
   Pilot-B 没有可用且与 selection 不重叠的 calibration role，则只做固定温度的描述性
   分析，不拟合、不选择温度。
4. 输出 accuracy、NLL、ECE、Brier 和温度的逐 epoch 表，明确哪些指标用于描述、哪些
   指标可能进入下一轮协议。不得使用 novel/final 标签、Auto-K、候选池或聚类结果来选点。
5. 计算一个预注册候选规则的敏感性，但只作为设计检查：例如先保留 accuracy 不低于
   accuracy 最优值的预设容差，再在剩余候选中取 NLL 最低者。容差必须在审计前写入，
   不能根据结果临时改变；若没有合理依据，则不设绝对性能门槛，只报告规则未冻结。

## 不做的事情

- 不修改 `STANFORD_DOGS_PILOT_B_CONFIG.json`；
- 不把 Pilot-B 失败 gate 改为通过；
- 不运行 student 四臂或 sealed evaluation；
- 不使用 final/novel 标签，不按测试结果选择 checkpoint、温度或阈值；
- 不把 CIFAR/LKY 的数值与 Stanford Dogs 合并；
- 不因单个 epoch 的回顾性优势直接注册新 protocol。

## 交付与判读

交付一份 known-only audit report，包含输入 commit/hash、epoch 表、重算一致性、缺失项、
校准数据角色和结论。结论只能属于以下三类：

1. **选点问题有证据**：存在早期 epoch 在预先冻结的 accuracy 约束下明显改善 NLL/ECE；
   下一步仅起草新 protocol，不能直接训练 student。
2. **配方概率质量整体不足**：所有 epoch 的 NLL/ECE 都不满足 sanity 方向；停止当前
   teacher 迁移，重新提出 teacher recipe 假设。
3. **证据不足**：checkpoint 或独立 calibration role 不完整；只补齐记录，不改模型。

无论哪种结论，Pilot-A/B 原结果保持独立，当前 student 训练继续停止。
