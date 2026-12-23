# ChartQA V4 复现说明

本文件记录 ChartQA V4 六组蒸馏（E2–E7）在 node45 上的最终状态、已验证入口、数据覆盖、
测试、训练与恢复限制、评测、资源、产物位置、与原方案不同处，以及唯一一次评测失败与重评操作。
E0/E1 基线与各教师能力评测由另一路专人负责，不在本队列范围内。

## 0. 完成状态

队列共 54 个作业，全部 done（0 failed、0 pending）：18 个训练作业（6 组 × smoke10 / short100 /
full）+ 18 个 dev128 评测 + 18 个 A/B/C 全量评测。六组三个阶段均从冻结的 H3 adapter 独立开始。

| 阶段 | 训练作业 | 状态 |
| --- | --- | --- |
| smoke10（10 更新，共用前 32 样本） | 6 | 6/6 done |
| short100（100 更新，全量 8400 行） | 6 | 6/6 done |
| full（1 epoch，525 更新） | 6 | 6/6 done |
| dev128 评测 | 18 | 18/18 done |
| A/B/C 全量评测 | 18 | 18/18 done（其中 E4.full.eval.C 为审计导入的重评结果，见第 8 节） |

唯一一次异常是 E4.full.eval.C 首次评测：1948 条预测已全部生成，打分阶段因 calculator 对缺失
`<calculation>` 字段的崩溃而失败。未重跑该评测的 GPU 生成，改为用原始预测原样重放评分，并经
`--import-rescore` 审计导入。state 中该作业 `state=done`、`resolved_by=rescore-import`，原始
`exit=1`、原 failed 事件与原 result.json 全部保留（第 8 节）。

## 1. 已验证入口

~~~bash
cd /data/models2/mlm-post
source scripts/env.sh

# 队列：预览 / 正式 / 状态 / 报告 / 只准备目录与 smoke 子集
python scripts/v4_queue.py
python scripts/v4_queue.py --execute
python scripts/v4_queue.py --status
python scripts/v4_queue.py --report
python scripts/v4_queue.py --prepare
# 过滤：--stage smoke10|short100|full、--exp E2..E7、--jobs <id>、--max-parallel N
# 审计导入重评（仅 CPU，不生成 token）：--import-rescore <job> --from <replay 目录>

# 训练 worker（队列内部即按此调用）
python -m chartqa.training.gkd.worker --exp E3 --data experiments/v4/shared/train.jsonl \
    --out <本次输出目录> --steps 10        # -1 表示恰好一个 epoch

# 评测（队列在每个阶段成功后自动执行）
python -m chartqa.evaluate --config configs/experiments/v4/eval.yaml \
    --adapter <adapter 绝对路径> --split dev --limit 128 --execute
python -m chartqa.evaluate --config configs/experiments/v4/eval.yaml \
    --adapter <adapter 绝对路径> --split A --execute   # B、C 同理，不带 --limit

# 仅 CPU 的评分回放（复用原始 predictions.jsonl，写入新的独立目录）
python scripts/v4_rescore.py --job E4.full.eval.C --out experiments/v4/E4/full/eval/C-rescore
python scripts/v4_queue.py --import-rescore E4.full.eval.C --from experiments/v4/E4/full/eval/C-rescore

# 只读汇总（他人脚本，不启动 GPU、不改队列）
python scripts/v4_results.py
python scripts/v4_paired.py
~~~

## 2. 数据与覆盖

| 文件 | 行数 | sha256 |
| --- | --- | --- |
| experiments/v4/shared/train.jsonl | 8400 | 4a182ba798e49aea54fe8199fa132647246e6abdf5c78f534775806423ebc8bb |
| experiments/v4/shared/dev.jsonl | 128 | 见文件 |
| experiments/v4/shared/smoke32.jsonl | 32 | c49c755131a94e1f7392d35790bd483b06c3e43de581a738e92243f745978f76 |

- 行字段由 worker 强制校验：`sample_id, messages, images, table, evidence, expression`，并拒绝重复
  `sample_id`；`table`、`evidence`、`expression` 只供教师侧使用，学生提示始终不含。
- `smoke32.jsonl` 是 `train.jsonl` 的前 32 行（六组同一顺序），由 `python scripts/v4_queue.py --prepare`
  幂等重建：哈希不符时重写，preflight 再校验行数与 sha；来源与策略记录在
  `experiments/v4/shared/smoke32.json`（`source`、`source_sha256`、`policy`）。
- 仓库内没有独立的 V4 数据构建脚本：训练清单由数据侧准备并冻结，本队列只消费、只校验、不生成
  样本内容。数据契约测试见第 3 节。
- 覆盖口径取自 worker 的 `run/summary.json`：
  - smoke10：32 行 × 5 遍 = 160 draws（10 更新 × 每更新 16 样本），coverage 1.000；
  - short100：100 更新 × 每更新 16 样本 = **1600 draws** / 8400 行，coverage 0.190；
  - full：525 更新 × 16 = 8400 draws / 8400 行，coverage 1.000。
  六组在同一阶段使用完全相同的清单与顺序，覆盖数字逐组一致。

## 3. 测试

~~~bash
python -m unittest discover -s tests          # 全量，最近一次结果 42 tests OK
python -m unittest tests.test_v4_data         # V4 数据契约
python -m unittest tests.test_gkd_worker      # GKD worker 契约
python -m unittest tests.test_calculator_missing_fields   # calculator 缺失字段回归
~~~

- `tests/test_v4_data.py`：清单字段、样本顺序与覆盖统计。
- `tests/test_gkd_worker.py`：worker 拒绝已有输出目录、每更新 16 样本、单卡可见、H3 初始化、
  教师与学生 token 对齐等不变量。
- `tests/test_calculator_missing_fields.py`（本次新增）：`<calculation>` 重复、为空、缺失时不崩溃并走
  原有 `no_arithmetic` 分支；合法的 `none`、合法算式、非法算式与结构不完整的输出保持原有结果。
- 队列自检入口：dry-run（计划、显存门槛、preflight）与 `--status`，均不占用 GPU。

## 4. 训练与恢复限制

- worker 拒绝已存在的 `--out`（`FileExistsError`）：队列只创建父目录，输出目录由 worker 新建。
  每次尝试写入独立目录 `run/`、`run.r2/`…，任何重试都不覆盖上一次的产物。
- 每个阶段都从冻结的 H3 adapter 重新开始
  （`experiments/v3/sft_h3-a515c516aff0/checkpoints/checkpoint-750`），阶段之间不继承权重。
- 单卡单作业：`CUDA_VISIBLE_DEVICES` 与 `CHARTQA_GPU` 设为同一 UUID；worker 校验
  `torch.cuda.device_count() == 1` 与 BF16 支持，绝不使用 GPU2、GPU5。
- 固定超参：micro batch 1、梯度累积 16（每更新 16 样本）、seed 42、lr 5e-6、T=1、
  max_completion 192、冻结视觉塔、仅回答区反向 KL、teacher `no_grad`、lambda=1、beta=1、sft_alpha=0。
- 恢复语义：重跑同一条 `--execute` 即可。`state.json` + `manifest.jsonl` 判定 `done` 直接跳过；
  记录为 `running` 且进程仍存活时队列拒绝重启（先停旧进程）；进程已消失则标记 `interrupted`，
  在 `max_attempts=2` 内重试；`failed` 必须显式 `--retry-failed` 才会重试，且会作为未解决项以非零
  退出码报出，不会被参数过滤悄悄跳过。
- 只保留 LoRA adapter 与逐更新指标，不保存优化器状态：`--steps -1` 之外的续训只能从 adapter
  重新开始，无法做优化器级精确续训。

## 5. 评测

- 统一使用 `configs/experiments/v4/eval.yaml`（模型 `qwen25_vl_3b_reproduced`、数据集
  `benchmarks`、后端 `transformers`、batch 16），A/B/C 与 dev 走同一份配置。
- dev128：取 `data/chartqa-cf-v2/dev_inputs.jsonl` 前 128 行，指标为 `answer_accuracy`（raw 与 calculator）。
- A/C：走 `public_grade` 与 ChartQAPro 官方评分器，报告 overall accuracy、human/augmented 分层与
  `schema_compliance`。
- B：`fresh_rows` 配对评分，并用 `compare()` 做配对 bootstrap（seed 42、repeats 1000），指标为
  `answer_accuracy` 与 `pair_accuracy`。
- 评测产物落在 `experiments/v4/<组>/<阶段>/eval/<tag>/`（`metrics.json`、`performance.json`、
  `config.json`、`source.json`），`source.json` 指向固定评测器实际写入的
  `experiments/v3/transformers-<uuid>`，可回溯原始 predictions。
- 定位规则：队列按 adapter 绝对路径 + split + limit 唯一匹配，且要求该目录已有 `result.json` 且
  退出码为 0；匹配不唯一时记为 `ambiguous-eval` 并让该作业失败，不做猜测。

## 6. 资源

- 并行度 5（`max_parallel: 5`），始终排除 GPU2/GPU5，按空闲显存与利用率动态选卡；训练门槛
  40000 MiB、评测 31000 MiB，另加 4096 MiB 余量，利用率上限 95%；A800 80GB。
- 实测（队列 manifest，6 组累计）：
  - smoke10：6 作业合计 0.59 h，单作业峰值 14.9–30.8 GiB，耗时 342–384 s；
  - short100：6 作业合计 4.85 h，峰值 16.5–32.4 GiB，耗时 1925–3416 s；
  - full：6 作业合计 22.09 h，峰值 17.4–33.3 GiB，耗时 9394–17438 s；
  - 训练合计约 27.53 GPU·h；队列直接完成的评测 35 个共 8.01 h（单作业 55.4–3270.7 s）；
  - E4.full.eval.C 的评分回放为 CPU 计算，0.83 s，不占 GPU。
- 队列本体独立进程组（`setsid`），PID 记录在 `experiments/v4/queue.pid`，中断会话不影响作业。

## 7. 产物位置

| 内容 | 路径 |
| --- | --- |
| 队列状态与事件 | `experiments/v4/state.json`、`experiments/v4/manifest.jsonl`、`experiments/v4/queue.log` |
| 每组每阶段训练输出 | `experiments/v4/<E2..E7>/<smoke10|short100|full>/run[.rN]/`（`adapter/`、`metrics.jsonl`、`summary.json`、`status.json`、`result.json`、`run.log`） |
| 评测结果副本 | `experiments/v4/<组>/<阶段>/eval/<tag>/` |
| 固定评测器原始输出 | `experiments/v3/transformers-<uuid>/` |
| E4 C 重评输出 | `experiments/v4/E4/full/eval/C-rescore/`（`predictions.jsonl` 原样副本、`raw.jsonl`、`calculator.jsonl`、`metrics.json`、`replay.json`）与 `experiments/v4/E4/full/eval/C/import.json` |
| 汇总 | `experiments/v4/report/summary.json|md`、`experiments/v4/results.md|json`、`experiments/v4/paired.md` |
| 代码与配置 | `scripts/v4_queue.py`、`scripts/v4_rescore.py`、`configs/experiments/v4/`、`src/chartqa/tools/calculator.py`、`tests/test_calculator_missing_fields.py` |

## 8. 一次失败与重评：E4.full.eval.C

- 失败现象：原评测目录 `experiments/v3/transformers-b1ac0200afb0` 已写满 1948 条
  `predictions.jsonl`（`performance.json` 记录 requests 1948、adapter_sha256 39ca2026…、inputs_sha256
  与官方输入一致），随后在 `chartqa.tools.calculator.t1` 打分时崩溃：
  `field(completion, "calculation").strip()` 对 None 调用（样本 chartqapro_1730 写了两个
  `<calculation>` 块，而 `field()` 只在恰好一个匹配时返回值）。该次 `result.json` 为
  `exit_code: 1`；队列记为 failed，manifest 中的原 `failed` 事件保留。
- 代码修复（仅 2 行，`src/chartqa/tools/calculator.py` 的 `t1`）：
  `calculation = (field(completion, "calculation") or "").strip()`，并令
  `calculation.casefold() in ("", "none")` 时返回原有的 `{"status": "no_arithmetic", ...}` 分支。
  其余解析、评分与打分权重不变。
- 回归测试：新增 `tests/test_calculator_missing_fields.py`；`python -m unittest discover -s tests`
  结果为 42 tests OK（含原有的评分回归用例）。
- 评分回放（`scripts/v4_rescore.py`，CPU）：原样复用 `predictions.jsonl`，不重新生成 token；校验
  `sample_id` 顺序与 1948 条官方输入一致、requests=1948、adapter sha256 等于训练产出的
  E4.full adapter、inputs 哈希一致后，调用与 `chartqa.evaluate.run` 相同的 `score()` 与 `compare()`
  在独立目录 `experiments/v4/E4/full/eval/C-rescore` 重算 raw 与 calculator 两个视图，并写
  `replay.json`（来源、命令、各脚本 sha256、分母、结果）。
- 审计导入（`python scripts/v4_queue.py --import-rescore E4.full.eval.C --from
  experiments/v4/E4/full/eval/C-rescore`）：复核 replay/metrics/predictions 的 sha256、分母与配对
  分母后，写入 `experiments/v4/E4/full/eval/C/import.json`，向 `manifest.jsonl` 追加
  `rescore-import` 与 `done`（`resolved_by: rescore-import`）事件。原 `failed` 事件、原
  `result.json` / `status.json` 均不改；state 条目保留 `exit: 1` 与原 problems，只增加
  `resolved_by` 与 rescore 来源。没有手改成功状态，也没有伪造新预测。
- 结果：分母 1948（raw、calculator 的 `overall.total` 均为 1948；`paired.official_score.denominator`
  1948，clusters 1252；`text_identical.rows` 1948）。raw overall accuracy 0.257066，calculator
  0.238264，paired delta −0.018801，CI95 [−0.025357, −0.012464]。

## 9. 与原方案不同处

- **未接 `chartqa.train` / ms-swift 训练入口**：V4 用自定义 worker
  （`src/chartqa/training/gkd/worker.py`）直接构造学生与教师前向、自行实现回答区对齐与
  reverse KL 损失并手工 `backward`/梯度累积，不经 `SwiftSft` trainer，也不调用 `chartqa.train`。
  因此 `configs/training/sft.yaml` 的停止步数、加权损失、检查点策略对 V4 不适用；V4 只保存 LoRA
  adapter，不保存优化器与调度器状态。
- **教师特权是分组的、受控的**：E2 的教师提示与学生完全一致（无额外信息）；E3/E4/E7 的教师额外
  看到完整底表，E5/E6 额外看到证据，E6 另加未求值算式。学生侧在所有组都不含特权信息，元数据以
  `student_privileged: false` 与逐组 `teacher_privileged` 明确标注（E2 为 false，E3–E7 为 true）。
- **评测落点**：固定评测器把输出写到 `experiments/v3`（其目录生成是硬编码的），V4 队列不修改
  评测器，只做唯一定位、复制指标并在 `experiments/v4` 记录来源；E4 C 的重评另建独立目录，不覆盖
  原评测目录。
- **教师能力评测与 E0/E1 基线**：由另一路专人独立完成，不在本队列调度范围内，队列中已无相关作业。

## 10. 复现步骤

~~~bash
cd /data/models2/mlm-post && source scripts/env.sh
python scripts/v4_queue.py                  # 预览：54 个作业、显存门槛、preflight
python scripts/v4_queue.py --prepare        # 建目录并幂等重建 smoke32
python scripts/v4_queue.py --execute        # 全量；中断后重跑同一条即可恢复
python scripts/v4_queue.py --status         # 逐作业状态
python scripts/v4_queue.py --report         # 重新生成 experiments/v4/report
~~~