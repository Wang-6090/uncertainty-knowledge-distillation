# 最近 CIFAR-100 dropout 工作审计（2026-12-17）

## 总体判断

最近工作主线一致：排查 feature-dropout MC teacher 的概率质量和 MC 错误排序是否足以
支持 uncertainty-KD。代码、配置、preflight、两轮 teacher 产物和已写结论大体互相吻合；
seed2197 的实际 run 三个角色互斥、T0/T1 唯一配方差异正确、checkpoint/history 均完整。
没有发现误用 test/unknown/Auto-K 或将学生 KD 结果虚构出来的证据。

主要结论也基本克制：T1 分类/NLL/Brier 有描述性改善，但 MI 排序仍低于 max-softmax，
`exp(-MI)` 权重近乎均匀，因此没有启动 MC-weighted student KD。需要改进一处文档中关于
是否执行服务器 preflight 的表述，已在结果记录更正。

## 时间线与提交核对

- `d867022`：增加默认关闭的 `training_feature_dropout`、checkpoint mode metadata、
  CIFAR 配置/preparation/diagnostics 脚本和测试；专项测试当时 36 passed。此后 AutoDL
  seed2196 pilot 运行在该提交对应代码上。
- `1f86b02`：记录 seed2196 AutoDL teacher pilot 结果。
- `ed3ea24`：更新准备文档、组内进度和已有 CIFAR 结果描述。
- `2099d54`：审计数据暴露，指出 seed2196 已用官方训练源中的 60 known classes 全部
  30,000 张图像，换 seed/切分不等于项目级 fresh-image confirmation。
- `6802f32` / `23f3596`：扩展 runner 支持 450/25/25 三角色，导出 seed2197 T0/T1 配置，
  增加 monitor diagnostic 与数据暴露记录，准备交接并完成本地 preflight；训练此时未开始。
- `f5dab49`：seed2197 T0/T1 训练和 known-monitor 诊断完成后，新增结果/实验日志/组进展。

当前分支与远端同为 `f5dab49`，工作区干净。seed2197 的模型代码/配置运行基于
`23f3596`；`f5dab49` 是结果文档提交，不改变已训练源码。

## seed2197 实际执行完整性

本机归档 `runs/cifar100_dropout_teacher_replication_s2197_20261217/` 的正式绑定文件为
`preflight_local_final.json`。核验如下：

- `preflight_passed=true`、`training_started=false`；train/selection/diagnostic 为
  27,000/1,500/1,500，三组两两 overlap 均为 0。
- preflight 中列出的源码 hash 与当前受版本控制源码匹配；T0/T1 配置哈希在该记录中绑定。
- 两臂 seed/model seed 均为 2197；除输出路径/checkpoint 路径和
  `training_feature_dropout` 外，配置没有其它差异。
- 两臂 history 均连续覆盖 epoch 1–15；保存的 best epoch/accuracy 与 history 最大
  selection accuracy 一致。T0 metadata 为 dropout disabled、p=0.2；T1 enabled、p=0.2；
  两个 checkpoint 均有 60 个 known classes。
- diagnostics JSON 声明范围为
  `new_seed_run_heldout_diagnostic_not_project_wide_fresh_image_confirmation`，使用
  预先固定的 monitor role/三个 MC seeds，未训练、未做 downstream promotion。
- `preflight_local.json` 是脚本迭代期间较早生成的旧记录；它不被训练/诊断命令使用。
  文档已明确它仅作过程记录。AutoDL 不可用，本轮没有服务器 preflight/服务器训练。

### 结果复算

从诊断 JSON 的三次推理记录重新算均值：

| Monitor 指标 | T0 | T1 |
|---|---:|---:|
| Accuracy | 0.5780 | 0.6080 |
| NLL | 2.4780 | 1.7212 |
| Brier | 0.5913 | 0.5549 |
| MI error AUROC | 0.7979 | 0.8146 |
| Max-softmax error AUROC | 0.8049 | 0.8413 |
| MI − baseline AUROC | −0.0071 | −0.0267 |
| `exp(-MI)` ESS fraction | 0.99914 | 0.99991 |

数值与结果文档一致。额外的 26 类“seed2196 旧 pilot 中为 novel”的 650-row 子集诊断，
T0/T1 的 MI-baseline AUROC 差值分别约 +0.0297/−0.0326，方向不同；它不能替代整体
monitor 结果，也不能据此回选 T0。

## 方法与推断边界

1. **不能称 fresh-image / 独立数据集确认。** seed2197 的当前 run roles 互斥，但官方
   CIFAR-100 数据和类别划分历史暴露跨越项目多轮；这里只证明相对当前 run 内部未参与
   选点。旧 pilot 的 novel 类未进入该 teacher-only known 训练链路，但项目所有历史
   runs 尚未逐图审计。
2. **seed2196 与 2197 不是严格的同硬件/同软件跨 seed重复。** 前者在 AutoDL RTX
   2080 Ti、torch 2.5.1/torchvision 0.20.1 完成，后者在本机 RTX 4060 Laptop 和本地
   环境完成，split/role 设计也变化。每个 seed 内 T0/T1 仍是有效配对；跨 seed 的方向
   一致只能作有限描述，不作方差/显著性推断。
3. **teacher 分类改善 ≠ uncertainty-KD 改善。** 该轮没有训练 student；MI 在完整 monitor
   上仍落后 max-softmax，重加权 ESS 近 1。当前 no-go for MC-weighted student KD 是有数据
   支持的成本决策，不是证明整个不确定性蒸馏题目无效。
4. **monitor 样本量有限。** 1,500 rows 中 MI AUROC 的数值差只作点估计；三个 MC seeds
   共用同一 checkpoint/样本，不等于三个独立实验。未计算置信区间或多 seed 推断。
5. 报告的 `diagnostic_weight_ess_fraction` 是诊断 role 上按 `exp(-normalized MI)` 计算，
   并非训练时每个 batch 实际 KD 权重的 ESS；不应写成学生优化已经采用/验证了该权重。

## 发现并修正的记录问题

seed2197 结果文档此前写“服务器/本地 preflight”，容易让人误以为 AutoDL 上也执行过
preflight。实际本轮只有本地 preflight，且训练全部在本机完成。已将
`CIFAR100_MC_DROPOUT_REPLICATION_RESULT_20261217.md` 改为准确标注正式使用的
`preflight_local_final.json`，并说明早期 `preflight_local.json` 仅作过程记录、没有服务器
preflight。该处是文档表述修正，没有改模型、配置或结果。

## 下一步建议

目前不应进入 MC-weighted student KD。若要继续这个候选，优先做第三个训练 seed 的配对
teacher replication；尽量固定机器/软件栈，继续使用独立于该轮 checkpoint selection 的
diagnostic role，并将它明确称作跨 seed 配方复核而非 fresh-image confirmation。若资源
有限，则先停止这条训练线，整理已有两 seed 的限制和 MC weighting no-go 结论，再探索
与已知类别风险互补且权重有实际区分度的不确定性估计。若要声称全新输入泛化，则必须先
准备并审查项目历史未使用的外部 known-class 图像及类映射/去重证据。

