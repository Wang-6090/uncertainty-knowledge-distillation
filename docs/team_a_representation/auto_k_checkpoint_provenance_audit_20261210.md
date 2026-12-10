# Auto-K checkpoint 来源资格审计（2026-12-10）

## 目标与边界

普通 `feature/projection/structure` 也可能来自与固定宽度 `NovelPrototypeHead` 联合训练的共享 encoder。本次检查 checkpoint 的训练来源，而不是聚类向量形状。只遍历本地 `runs/` 内 JSON 配置并按 checkpoint 路径交叉索引；不加载权重，不读取图像或标签，不修改旧结果，不训练、不推送。

## 配置盘点

- `train_student_config.json` 共 **963** 份：显式 `joint_discovery=false` 为 913 份，`true` 为 49 份；另 1 份缺少该键。
- `discover_config.json` 共 **1,483** 份，其中 **1,394** 份采用 `cluster_k=auto`。
- 按 `student_ckpt` 匹配训练目录（包括 `student_epoch_N.pt`）后，Auto-K 中 **1,365** 份有可配对训练配置：**1,335** 份显式非 joint、**30** 份 joint；剩余 **29** 份无法自动找到对应训练配置。
- 这 30 份 joint Auto-K 均使用 `projection_pca`，证明“换成普通 projection 特征”不足以消除 novel-K 联合训练影响。它们只能作为探索/历史比较，不是当前 K-free 主协议结果。
- 29 份来源 unresolved；另有一份训练配置缺失 `joint_discovery`，均不推断为 eligible。

以上是**配置追溯计数**，并非逐一读取旧 checkpoint 元数据。本次不反序列化数千个工件；未来新 checkpoint 将内嵌来源元数据。

## 代码措施与测试

1. 新 student 最终/epoch checkpoint 写入 `training_provenance`，包含 `joint_discovery`、若适用的 `joint_num_novel`、known 类数及 K-free 表示资格标记。
2. Auto-K 优先检查 checkpoint 的 provenance；旧工件回退到同目录 `train_student_config.json`，或声明 `command=train_student` 的 `config.json`。
3. 只有显式 `joint_discovery=false` 才能走 Auto-K；true 或来源缺失均拒绝。oracle-K 仍可用于历史诊断，但不能称为 K-free Auto-K。
4. 回归覆盖 false 放行、true 拒绝、head payload 拒绝、来源缺失拒绝及 oracle 例外；另验证来源不明时在数据集构造前失败，以及更换未知类真实标签身份后 Auto-K 的 K/聚类预测不变。`tests/test_discovery_label_isolation.py` **16 passed**；Auto-K 三文件聚焦 suite（该文件加 gap synthetic、uncertainty）**23 passed**，仅一条既有 sklearn 退化聚类 warning；完整 `tests/test_core_behaviors.py` **338 passed**，仅一条既有 tensor-scalar warning；编译和 `git diff --check` 通过。

## 解释

普通特征的维度不由 novel K 决定，但 checkpoint provenance 是额外必要条件。30 个可证实 joint 的 Auto-K 结果排除出主协议；29 个未映射项和缺失 flag 项维持 unresolved。本阶段只审配置，没有训练或访问真实数据。

## 候选池打分的 novel-head 边界复核（2026-12-10）

进一步追踪 `discover` 的拒识分数到候选池：虽然 head-derived 概率已禁止作为 Auto-K 聚类特征，但 `novel_msp`、`novel_entropy`、`unified_novel_mass` 等分数会先决定哪些样本进入候选池，因此仍可能把固定 novel K 间接带入 Auto-K。`score_mode=auto`/自动 score calibration 在附带外部 novel head 时也会把这些 head-based 分数加入候选比较。

现增加共用输入校验：Auto-K 拒绝 head-derived score modes；外部 novel head 与自动 score selection/calibration 组合也失败关闭。known-only 明确分数仍可与普通 feature/projection/structure 聚类特征搭配；`run_discovery` API 同样检查实际 score mode，避免绕过 CLI。合成测试覆盖五类 head score，并确认 `auto` 和 `auto-calibrate-score` CLI 组合在数据构造前报错；真实标签身份不变性测试也通过。`tests/test_discovery_label_isolation.py` **23 passed**；Auto-K 三文件聚焦 suite **30 passed**（一条既有 sklearn 退化聚类 warning）；完整 `tests/test_core_behaviors.py` **338 passed**（一条既有 tensor-scalar warning）；编译与 `git diff --check` 通过。未启动训练或加载真实图像/标签。
