# Teacher eligibility gate 草案设计审查（2026-12-06）

## 审查问题

判断 `teacher_eligibility_gate_protocol_draft_20261206.md` 是否值得继续补阈值并注册，还是应先停止当前固定 teacher recipe 的 A 线迁移验证，避免在相同假设上再消耗一枚 fresh split。

本次只审查已记录证据和协议设计；未读取、重新加载或分析 seed 2197 sealed monitor，未加载模型、生成 split、训练或推理。未改动任何实验产物。

## 证据与去重

当前固定 known-only ResNet-34 / EMA recipe 已有 seed 2195、2196 的独立 split teacher→student 三臂筛查。两次 EMA-KD 都比 online-KD 更好，但相对 CE-only 的 NLL 分别增加 `0.0800` 与 `0.0941`，均超过现有 `+0.05` 门槛；seed 2195 的 CE-relative accuracy 为 `−0.83 pp`，seed 2196 为 `+0.27 pp`。随后 seed 2197 sealed-monitor screen 亦以 accuracy `−1.867 pp`、NLL `+0.08751` 未通过 CE-relative 门。由此，现有 recipe 的学生迁移失败已跨三个 split 重现；这不是证明所有 teacher/KD 无效，但足以说明再训练同一 recipe 的 teacher eligibility，不是当前最有信息量的下一阶段。

另有已完成的互补性审计：三个 semantic-hard seed 的 CE-error 子组中，teacher MRR 虽均高于 CE，但 teacher top-5 均更低（通过数 `0/3`）；另一项 seed 2189 EMA 排名审计中，EMA teacher 的 CE-error top-5 为 `66.58%`，CE 为 `77.22%`。这些记录是筛查/回顾性证据，不是总体统计推断，但方向与“当前固定 recipe 仍需额外资格验证”不相称。

也检查了已经立项/完成的不同 teacher 候选，避免把“换 recipe”误当成尚未尝试：MixUp teacher 未过准确率及几何门；RandAugment 准确率提高但 NLL 和几何门失败；ResNet-50 候选未过准确率/几何门；冻结 DINOv1 线性头虽准确率、邻域指标提高，但 NLL/几何门失败；DINOv2 因 CIFAR-100 retrieval-pretraining 污染风险被排除；iBOT 方案明确禁止作为 DINO screen 失败后的权重替换 sweep；SimCLR known-only 方案因 protocol/compute fit 未满足停止条件。对应审查分别见 `teacher_mixup_known_only_pilot_protocol_20261129.md`、`teacher_randaugment_known_only_pilot_protocol_20261130.md`、`resnet50_teacher_candidate_screen_20261203.md`、`dinov1_frozen_teacher_screen_protocol_20261204_s2194.md`、`dinov2_teacher_candidate_screen_20261203.md`、`ibot_candidate_eligibility_audit_20261205.md` 和 `simclr_known_only_teacher_candidate_screen_20261205.md`。这些候选不应通过再开 split、换小超参或换 checkpoint 来绕过其各自停止门。

## 草案的设计问题

1. **重复成本高、预期决策价值低。** 草案仍训练相同固定 teacher 配方，再匹配 CE student。已有三次 split-matched student-transfer 筛查及既有 rank 互补审计已经对该 recipe 提供了多 split 停止信号。若没有新的 teacher 方法/recipe 假设，仅更换 split 不会直接解决已经观察到的 CE-relative NLL 退化。
2. **600-row gate 对 1pp margin 很弱。** 每类 10 条资格样本、共 600 条。即便仅作普通二项比例的粗略精度参考，准确率在约 70% 时，独立样本 95% 区间半宽约 `3.7 pp`；配对差会受不一致比例影响，但草案并无先验方差依据证明它足以稳定判定 `1 pp` 非劣界。若把 gate 定义成点估计门槛，则应明确它是 noisy screening，而非可靠的非劣性证明。
3. **rank 规则不完整且子组更小。** seed 2189 的 CE-error 比例为 `799/3000≈26.6%`。若新 gate 的 600 样本相近，预期 CE-error 约 160 条；在 top-5 比例约 0.65 时，未经配对利用的 95% 粗略半宽约 7.4pp。rank 主终点、最小样本数、要求覆盖的类别数、效应门槛及不确定性处理都尚未规定，现阶段不满足注册条件。
4. **角色划分增加了与已有配方的训练数据差异。** `440/25/10/25` 虽逐类穷尽 500 条训练样本，但比既有 450/25/25 将每臂训练数据减少 600 条总样本。teacher 与 CE 匹配并不能消除与历史筛查的可比性损失；需明确它是否值得换取该 gate，而现有停线证据使这笔成本目前缺乏充分理由。

以上粗略区间仅作设计精度警示，不是功效分析或正式统计推断；没有用任何 sealed monitor 样本估计方差。

## 决定

**不继续补完或注册当前草案；不生成 seed 2198 或其他新 split，不训练当前固定 recipe。** 将该草案保留为未注册的设计记录，并注明它因证据重复与门槛/样本量尚未闭合而暂停，不能被当作实验授权。

A 线的下一次 fresh 实证必须有一个尚未被停止门覆盖、且真正改变前置条件的假设，并先说明相对当前 EMA recipe 的预期机制、唯一 treatment、known-only 端点与失败后停止条件。已审查的常见 teacher 替代方案均未提供可直接晋级的候选；若当前没有新的可检验假设，合理的下一阶段是暂停 teacher/KD 训练搜索并把“现有 teacher 下 KD 未能优于 CE”作为阶段结论，而不是继续尝试同一教师的损失、阈值或 split 变体。未来若确需做资格验证，应先基于预期配对不一致率做样本量/精度论证，再冻结 ranking 主终点、最小 CE-error 子组规模与完整角色隔离测试；不能从新 gate 结果反向选方法。

### 后续候选更新

随后只读筛查提出一个不同输入来源的候选：冻结 G0 known-only CE ResNet-18 作为 teacher，再训练同构 G1 student（Born-Again / student-as-teacher KD）。它回应“当前 ResNet-34 teacher 弱”这一前置问题，且本地 checkpoint/CLI 接口原则上可承接。该候选初筛记录在 [`born_again_ce_student_teacher_candidate_screen_20261206.md`](born_again_ce_student_teacher_candidate_screen_20261206.md)。它仍未完成 state-dict/dry-run 审计，不是合格 teacher 或训练授权；需先另写固定三臂和 monitor 协议，禁止复用旧 split 与 seed 2197 monitor。

## 记录边界

- 只复核了文档中已报告的 2195/2196 student-transfer 结果及非 2197 的已完成排名审计。
- seed 2197 monitor 指标仅沿用已有停止记录；本审查未打开 JSON、未推理、未分组、未补充任何新分析。
- 本地修改，无提交或推送。工作区其他既有修改均保留。
