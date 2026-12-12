# CE student-as-teacher / Born-Again KD 候选初筛（2026-12-06）

## 问题与边界

上阶段暂停了“再训练同一 ResNet-34 EMA teacher”的资格门。本筛查寻找一个真正改变 teacher 来源、且本地没有记录为已测方向的候选：把已知类 CE-only ResNet-18 的第一代学生冻结为 teacher，再以相同结构训练第二代 CE+KD student。只做论文与本地代码/记录审阅；未生成 split、加载模型、训练、推理或读取 unknown/test 数据。

## 候选假设

**假设：**第一代 CE-only ResNet-18 学生在已知类上的分类和真实类排序均明显强于现有 ResNet-34 teacher；因此，同架构第二代学生蒸馏它的软类别关系，可能比蒸馏当前弱 teacher 更少继承错误目标。检验重点不是“更大 teacher 是否更强”，而是更可靠的学生级分类器能否成为下一代有用的 teacher。

方法依据为 Furlanello et al., *Born Again Neural Networks*, ICML 2018，[arXiv:1805.04770](https://arxiv.org/abs/1805.04770)。论文研究同构学生对自身前代模型做 KD，并报告 CIFAR-100 closed-set 分类结果优于前代；这只是产生假设的文献依据，不是本项目的预期结果或可直接比较的数字。论文设置与本项目 semantic-hard 60-known、ResNet-18、4 epoch 训练/新类发现目标不同，不可据文献结果推断 GCD 增益。

## 本地证据与去重

- 三个近期 fresh split 的 CE-only 学生均是已知类分类控制；其 NLL 在三个 transfer screen 中都低于 EMA-KD 学生，accuracy 则在两组更高、seed 2196 低 `0.27 pp`。此外，formal teacher 的 CE-error true-class top-5 在既有三 seed 审计中均低于 CE。此处支持的是“CE checkpoint 值得作为更强候选 teacher 检验”，不是已证明 CE logits 可带来正向迁移；该候选可以由新 split 的 known train 从头生成，不依赖外部 CIFAR 预训练权重。
- 在本地 docs/scripts/train.py 搜索中没有发现 Born-Again、generation-1 CE teacher 或“CE student checkpoint 蒸馏到同结构新 student”的已完成实验；`classification_view_consistency` 是同一学生的双视图一致性，不等价于冻结前代 CE teacher 的 inter-generation KD。
- `train.py train_student` 已接受外部 `--teacher-ckpt`；checkpoint loader 要求 `model` 和相同 known-class 顺序。保存的 CE 学生 checkpoint 带有 `model`、`known_classes`、`novel_classes` 元信息。因此控制流看起来可以复用，但 ResNet-18 teacher/student 所有 state-dict keys、分类头和配置必须在新实验 dry-run 精确核对；目前没有运行该检查，也没有证明现成 pair-runner 可直接编排这条链。
- 该方法仍可能失败：第一代 CE 错误/过置信也会被传递；同架构 student 与 teacher 的错误高度相关；CIFAR closed-set BAN 不保证 semantic-hard GCD 收益。不能将 NLL/accuracy 的筛查通过等同为 discovery 有效。

## 候选运行设计（未注册、未授权 split/training）

若后续进入正式协议，建议一个全新 semantic-hard split 和已知训练图像互斥的 `train/selection/sealed-monitor` 角色。只做以下三个已知类分类臂：

1. **G0 CE teacher：**固定现有 CE-only ResNet-18 recipe；在 train 上训练，在 selection 上按 known accuracy 选 checkpoint；冻结它作为 G1 的 teacher，不查看 monitor。
2. **G1 matched CE control：**从新随机初始化开始，使用与 G1 KD 完全配对的初始化 seed、训练行顺序、增强、优化器和 epoch horizon，只做 CE。
3. **G1 Born-Again KD：**同样从配对的新初始化训练，CE + 对冻结 G0 输出的 standard logits KD；只用一个既有标准 KD 设置，不扫描温度/权重，不再叠 uncertainty weighting。

三臂 checkpoint 全部冻结后才一次性评估 sealed known monitor。主比较为 G1 KD 对 G1 CE 的 accuracy、NLL；同时报告 Brier、固定-bin ECE、within-class distance、between/total scatter，以及 G0 CE 对 G1 CE 的代际变化。沿用既有的单 split screening 解释边界；如要进入发现评估，必须另行注册并达到预先固定的 transfer 晋级门。unknown/test/discovery 数据不属于本候选筛查。

## 当前判断

这是**可继续协议设计的候选**，而不是已通过资格门的 teacher，也不是现在开跑的授权。它改变了 teacher 来源，且用已知类更强的 G0 CE checkpoint 针对性检验“弱 teacher 是当前 KD 停滞原因之一”这一假设，因此比再训一次同配方 ResNet-34 EMA 更有区分力。下一步应先冻结准确的三臂配方、G0/G1 数据与随机数配对、checkpoint selection/monitor 边界及筛查门，再做纯 dry-run 和 state-dict/provenance 测试；通过后再决定是否生成 fresh split。2195/2196/2197 已有 split/monitor 不得复用，尤其不得重开 seed 2197 monitor。
