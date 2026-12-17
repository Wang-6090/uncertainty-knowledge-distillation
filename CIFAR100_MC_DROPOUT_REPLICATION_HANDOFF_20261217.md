# CIFAR-100 dropout teacher seed replication 交接记录（2026-12-17）

## 当前状态

本地已完成 seed `2197` 的 T0/T1 配置导出和真实数据 GPU preflight，**尚未训练**。
运行前必须先开 AutoDL 服务器；当前没有执行训练命令，也没有生成 checkpoint。

- 配置目录：`configs/reproducibility/team_a/cifar100_dropout_replication_20261217/`
- T0/T1 工作目录：`runs/cifar100_dropout_teacher_replication_s2197_20261217/t0|t1/`
- 本地 preflight：`runs/cifar100_dropout_teacher_replication_s2197_20261217/preflight_local_final.json`
- 数据：CIFAR-100 官方 train source，`seed2197` semantic-hard 60/40 split。
- roles：train 27,000、checkpoint selection 1,500、known diagnostic/monitor 1,500，三者两两互斥。
- T0/T1 唯一处理因素：训练期 feature dropout 关闭/开启；共同 seed/model seed 2197、ResNet-34、15 epochs、其余 recipe 固定。

## 研究边界

这是一组**新训练 seed 的配方重复 + 本轮未参与选点的 known diagnostic**，不是项目级
fresh-image 独立确认。上一轮 seed2196 已使用 60 个 known classes 的 30,000 张官方
训练图像；seed2197 的类别 split 与上一轮 known 类重叠 34/60，另 26 类在上一轮是
novel。当前 preflight 记录这部分类别关系，但没有审计项目所有历史 runs，因此不能把
650 张相对上一轮 known-only teacher 未进入其 roles 的 monitor 图像宣称为全项目未见数据。

## 服务器开机后的顺序

1. 从 `codex/wxy-3407-audit` 获取包含本文件和配置的最新提交；确认工作区干净，数据路径
   为项目 `data/cifar-100-python/train`，并把服务器缓存的 ResNet-34 权重放在项目实际
   `.torch_cache/hub/checkpoints/resnet34-b627a593.pth`。
2. 在仓库根目录重新执行 preflight（会生成服务器本地证据，不能覆盖已有本地记录）：

   ```bash
   python scripts/prepare_cifar100_dropout_pair.py \
     --preflight \
     --config-dir configs/reproducibility/team_a/cifar100_dropout_replication_20261217 \
     --preflight-record runs/cifar100_dropout_teacher_replication_s2197_20261217/preflight.json
   ```

3. 只有 preflight 通过后，才分别训练 T0、T1。使用 `screen`，并关闭 tqdm 刷屏；每臂
   输出独立日志，不能同时启动同一 arm 的多个副本：

   ```bash
   screen -S cifar-repl-t0
   TQDM_DISABLE=1 python -u scripts/prepare_cifar100_dropout_pair.py \
     --fit-arm t0 --execute \
     --config-dir configs/reproducibility/team_a/cifar100_dropout_replication_20261217 \
     --preflight-record runs/cifar100_dropout_teacher_replication_s2197_20261217/preflight.json \
     > runs/cifar100_dropout_teacher_replication_s2197_20261217/t0_training.log 2>&1
   ```

   T0 完成后用同样命令把 `--fit-arm t0` 改为 `t1`，日志改为 `t1_training.log`。确认
   `teacher.pt` 和完整 15 epoch history 都存在后再运行下一臂；不要把旧 seed2196 的
   checkpoint 复制到新目录。

4. 两臂完成后运行 known-only monitor 诊断；它不读取 test/unknown/Auto-K，也不改选
   checkpoint：

   ```bash
   TQDM_DISABLE=1 python -u scripts/evaluate_cifar100_dropout_pair.py \
     --config-dir configs/reproducibility/team_a/cifar100_dropout_replication_20261217 \
     --preflight-record runs/cifar100_dropout_teacher_replication_s2197_20261217/preflight.json \
     --output runs/cifar100_dropout_teacher_replication_s2197_20261217/teacher_pair_diagnostics.json \
     > runs/cifar100_dropout_teacher_replication_s2197_20261217/teacher_pair_diagnostics.log 2>&1
   ```

5. 必须回收 `preflight.json`、两臂 checkpoint/EMA/history/config、训练日志和诊断 JSON，
   再决定是否释放服务器。结果只用于 seed replication 描述，不自动晋级 student KD。

## 本地验证证据

- 35 项 dropout/preparation/diagnostic 定向测试通过。
- 新配置导出未构造数据或模型；本地真实 preflight 返回 `preflight_passed=true`、
  `training_started=false`、初始化一致、增强 batch 一致。
- 训练前不会产生任何 accuracy 或 uncertainty 结论。

