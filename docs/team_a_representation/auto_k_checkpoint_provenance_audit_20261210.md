# Auto-K checkpoint 来源资格审计（2026-12-10）

## 目标与边界

普通 `feature/projection/structure` 也可能来自与固定宽度 `NovelPrototypeHead` 联合训练的共享 encoder。本次检查 checkpoint 的训练来源，而不是聚类向量形状。只遍历本地 `runs/` 内 JSON 配置并按 checkpoint 路径交叉索引；不加载权重，不读取图像或标签，不修改旧结果，不训练、不推送。

## 配置盘点

- `train_student_config.json` 共 **963** 份：显式 `joint_discovery=false` 为 913 份，`true` 为 49 份；另 1 份缺少该键。
- `discover_config.json` 共 **1,483** 份，其中 **1,394** 份采用 `cluster_k=auto`。
- 按 `student_ckpt` 路径映射到本地训练目录并要求显式来源标记后，1,394 份 Auto-K 配置中 **1,340** 份匹配到 `joint_discovery=false`，**28** 份为 `true`；另有 **18** 份只有缺少 `joint_discovery` 的旧 `config.json`，**8** 份找不到可识别的训练配置。这 26 份来源不明，均不推断为 eligible。
- 这 28 份明确 joint Auto-K 使用普通 projection 特征，证明“换成普通 projection 特征”不足以消除 novel-K 联合训练影响。它们只能作为探索/历史比较，不是当前 K-free 主协议结果。
- 18 份旧配置缺少 `joint_discovery`，另 8 份无法配对可识别的训练配置；两类都作为来源 unresolved 处理。

以上是**配置追溯计数**，并非逐一读取旧 checkpoint 元数据。本次不反序列化数千个工件；未来新 checkpoint 将内嵌来源元数据。

## 后续可复现路径复核（2026-12-10）

使用 `scripts/audit_auto_k_historical_eligibility.py` 按本地化后的 `student_ckpt` 路径重新映射训练配置。脚本要求 `train_student_config.json` 显式给出 `joint_discovery`；若只有 `config.json`，仅在 `command=train_student` 时读取，并同样要求显式 flag。重算得到 1,340 份 false、28 份 true、18 份缺少 flag、8 份无可识别训练配置。该分类与本文件上文先前记录的 1,335 / 30 / 29 不一致；差异尚未解释，上文旧数字不应作为来源资格计数引用。

脚本同时只读 discovery/calibration JSON：1,394 份都有两类报告，480 份写出整数聚类 K；其中 445 份来源显式 false、18 份来源 true、14 份缺 flag、3 份无训练配置。其余 901 份标记 clustering skipped，另有 13 份报告未写整数 K。false 来源的 K 结果中 1 份明确通过 open-validation 标签自动选分，应标为 diagnostic-only；其余 444 份仅是待核对协议和指标的上限，不等同于有效主结果。未读取标签数组或 checkpoint。

## 代码措施与测试

1. 新 student 最终/epoch checkpoint 写入 `training_provenance`，包含 `joint_discovery`、若适用的 `joint_num_novel`、known 类数及 K-free 表示资格标记。
2. Auto-K 优先检查 checkpoint 的 provenance；旧工件回退到同目录 `train_student_config.json`，或声明 `command=train_student` 的 `config.json`。
3. 只有显式 `joint_discovery=false` 才能走 Auto-K；true 或来源缺失均拒绝。oracle-K 仍可用于历史诊断，但不能称为 K-free Auto-K。
4. 回归覆盖 false 放行、true 拒绝、head payload 拒绝、来源缺失拒绝及 oracle 例外；另验证来源不明时在数据集构造前失败，以及更换未知类真实标签身份后 Auto-K 的 K/聚类预测不变。`tests/test_discovery_label_isolation.py` **16 passed**；Auto-K 三文件聚焦 suite（该文件加 gap synthetic、uncertainty）**23 passed**，仅一条既有 sklearn 退化聚类 warning；完整 `tests/test_core_behaviors.py` **338 passed**，仅一条既有 tensor-scalar warning；编译和 `git diff --check` 通过。

## 解释

普通特征的维度不由 novel K 决定，但 checkpoint provenance 是额外必要条件。按当前可复现映射，28 个明确 joint 的 Auto-K 结果排除出主协议；26 个来源缺失或标记不足的结果维持 unresolved。本阶段只审配置，没有训练或访问真实数据。此前记录的来源分类与当前脚本不一致，须以复核结果为准并继续查清差异。

## 候选池打分的 novel-head 边界复核（2026-12-10）

进一步追踪 `discover` 的拒识分数到候选池：虽然 head-derived 概率已禁止作为 Auto-K 聚类特征，但 `novel_msp`、`novel_entropy`、`unified_novel_mass` 等分数会先决定哪些样本进入候选池，因此仍可能把固定 novel K 间接带入 Auto-K。`score_mode=auto`/自动 score calibration 在附带外部 novel head 时也会把这些 head-based 分数加入候选比较。

现增加共用输入校验：Auto-K 拒绝 head-derived score modes；外部 novel head 与自动 score selection/calibration 组合也失败关闭。known-only 明确分数仍可与普通 feature/projection/structure 聚类特征搭配；`run_discovery` API 同样检查实际 score mode，避免绕过 CLI。合成测试覆盖五类 head score，并确认 `auto` 和 `auto-calibrate-score` CLI 组合在数据构造前报错；真实标签身份不变性测试也通过。`tests/test_discovery_label_isolation.py` **23 passed**；Auto-K 三文件聚焦 suite **30 passed**（一条既有 sklearn 退化聚类 warning）；完整 `tests/test_core_behaviors.py` **338 passed**（一条既有 tensor-scalar warning）；编译与 `git diff --check` 通过。未启动训练或加载真实图像/标签。
