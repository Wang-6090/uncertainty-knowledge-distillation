# Team A KD 证据收敛与下一阶段门槛（2026-12-06）

## 本阶段目的与边界

seed 2197 EMA-KD sealed-monitor screen 未通过相对 CE-only 的 accuracy/NLL 非劣门。本阶段核对已有实验记录和近期候选筛查，判断 A 线是否还有未尝试、可直接进入训练的 KD 变体。只读整理已有证据；不重新加载或读取 seed 2197 monitor、不训练、不校准、不构造 unknown/test/discovery 数据。

## 已有证据与去重判断

| 方向 | 已有证据 | 当前判断 | 是否直接重做 |
| --- | --- | --- | --- |
| Standard KD / EMA teacher | seeds 2195/2196 的 known-validation 与 seed 2197 独立 sealed monitor 均显示 EMA-KD 优于 online-KD，但相对 CE 的 NLL 增量分别约 `+0.0800`、`+0.0941`、`+0.08751`；2197 accuracy 还低 `1.867 pp` | EMA 对 online 的增益可复现；KD 相对 CE 的概率质量退化仍未通过预定门槛 | 否；2197 线停止，不复用 monitor |
| 降低 KD 系数 (`alpha_kd=0.5`) | seeds 2184/2185：降低系数能缓和 `alpha=1` 的损害，但仍未优于 CE | 梯度尺度是影响因素，但该固定点没有成为优于 CE 的方法 | 否；不扫 alpha |
| uncertainty-weighted KD | 2071–2079 等多组记录方向混合，没有稳定改善拒识/聚类；相关实现和机制已审计 | 不确定性加权机制已不是未测方向 | 否；不继续改权重函数 |
| quality-aware KD | seeds 2154–2156 已完成 pilot/fresh confirmation，候选纯度/Auto-K有局部正向，但跨 seed 不稳定，未满足联合晋级条件 | 保持 opt-in，不升为默认 | 否；不扫 floor/power |
| confidence-target repair / label repair | seeds 2180/2181 有部分 oracle 表征信号，但端到端候选聚类、检测和纯度没有稳定传递；LoCa 类方案亦已判为相邻而非空白 | 不把单项 oracle 改善当成 GCD 收益 | 否；不再调 repair strength |
| teacher temperature calibration | seed 2185 固定点诊断中，现有 KD `T=2` 已明显改善 raw teacher 过置信；将额外 factor 叠加会过软化；没有新训练证据支持改变目标温度 | 既有温度扫描停止决定仍有效 | 否；不做 temperature sweep |
| LUD / logit-rank transfer | 文献和代码筛查认为 rank objective 机制不同，但论文依赖 teacher quality；本地 teacher 互补性/质量门尚未建立，且没有 fresh matched teacher | 是未来可保留的独立假设，不是当前可直接实施的算法 | 否；先解决 teacher eligibility |

引用依据：[`ema_kd_sealed_monitor_transfer_seed2197_protocol_20261206.md`](ema_kd_sealed_monitor_transfer_seed2197_protocol_20261206.md)、[`kd_scale_confirmation_20261128.md`](kd_scale_confirmation_20261128.md)、[`quality_aware_kd_protocol.md`](quality_aware_kd_protocol.md)、[`confidence_target_repair_pilot_20261126.md`](confidence_target_repair_pilot_20261126.md)、[`teacher_calibration_kd_literature_screen_20261129.md`](teacher_calibration_kd_literature_screen_20261129.md)、[`lud_logit_uncertainty_kd_candidate_screen_20261205.md`](lud_logit_uncertainty_kd_candidate_screen_20261205.md)、[`ema_teacher_rank_complementarity_audit_20261205.md`](ema_teacher_rank_complementarity_audit_20261205.md)。

## 本次决策

**Go/no-go：不启动新的 student KD 训练。** 当前没有一个已审查过、又满足前置条件的候选可以通过“换个 loss 再跑一次”来合理推进。2197 是一组独立 known-only screen，不是证明所有蒸馏均无效；但 EMA 对 online 的收益没有达到相对 CE 的非劣标准，故不得据此进入 discovery，也不能在该 monitor 上追查原因。

更深层的瓶颈仍是 teacher 目标是否提供足够可靠且对 CE 有互补的信息。现有候选（包括 LUD）都依赖这个前置条件。接下来若继续 A 线，应先写并审查一份**全新 teacher eligibility 预注册协议**，先确定已知类准确率、概率质量/校准和相对 CE 的互补信息门槛及停止条件；通过前不训练新 KD 变体。数据应使用全新 semantic-hard split 和互斥的数据角色，teacher/学生 checkpoint 选择、资格判定与最终 monitor 评估各自边界必须预先定义，所有学生臂需在 monitor 首次评估前训练并冻结。若 teacher gate 不通过，则停止 A 线 student-transfer 搜索，转向与现有 B/C 协作接口兼容的其它研究问题，而不是继续替换 KD 权重或损失。

teacher gate 阈值、holdout 角色以及所需 teacher 候选尚未注册；本文件不授权数据生成、训练或 monitor 访问。下一步首先是审阅并写出该协议草案，再做代码/数据接口 dry-run 和独立审查，之后才能决定是否进入运行阶段。

## 阶段完成检查

- 已核实近期候选与已有结果，去掉 uncertainty-weight、quality-aware、KD scale、target repair、teacher temperature 等重复方向。
- 没有复用 seed 2197 monitor，也未新建 split、加载模型、训练或推理。
- 只新增本证据收敛文档与实验日志条目；本轮未提交或推送。

## 设计审查更新（2026-12-06）

后续审查了 eligibility gate 草案后，决定**暂停而不注册**：当前 EMA recipe 已有 2195/2196/2197 三个 split 的 CE-relative transfer 失败记录；新训练同一 recipe 的 teacher 资格试验重复度高。原 `440/25/10/25` 草案里 600-row gate 的 `1 pp` accuracy margin 缺少精度依据，CE-error rank 子组预期偏小且排名门槛未定义。当前结论仍为不启动新 KD/teacher 实验、不生成 split；只有提出真正不同且可检验的新 teacher recipe、论证样本量并冻结端点/停止规则后再重新设计。审查细节见 [`teacher_eligibility_gate_design_review_20261206.md`](teacher_eligibility_gate_design_review_20261206.md)；草案已注明暂停。

再后续的只读候选筛查提出 Born-Again / student-as-teacher：冻结新 split 上 G0 CE-only ResNet-18，蒸馏到同构 G1。该方向改变 teacher 来源，不等于现有弱 ResNet-34 EMA 的重跑；文献/本地接口与限制见 [`born_again_ce_student_teacher_candidate_screen_20261206.md`](born_again_ce_student_teacher_candidate_screen_20261206.md)。仅可继续固定协议与 dry-run 审查，目前仍未注册、未生成 split、未训练。
