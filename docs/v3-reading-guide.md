# ChartQA V3 阅读与实验开发指南

依据 node45 的 `/data/models2/mlm-post` 工作区编写。Git 基线为 `23b2e9c`，也核对了服务器上尚未提交的复现配置、自适应工具和两轮策略代码。下文的命令都在 node45 项目根目录运行，模块路径省略了 `src/chartqa/`。

**第一次读，先追一道题，再看训练。** 这样能先分清模型答了什么、工具改了什么、最后怎么算分。已有权重和预测可以直接用，不必从造数据开始。

## 1. 用十分钟追一道真实错题

打开一次已经完成的 H3 评测。H3 是监督微调得到的一组 LoRA 权重，B 是原图和改图组成的题对。

```bash
cd /data/models2/mlm-post
source scripts/env.sh
index=experiments/v3/reproduction-uSvXwdsg
cat "$index/verified_runs.json"
run=experiments/v3/transformers-7927eefad2d9
cat "$run/result.json"
head -n 10 "$run/metrics.json"
grep -F 'v2_test_chartqa_two_col_101025_p02_original' "$run"/{predictions,raw,calculator}.jsonl
```

题目问从 2012 到 2013 的变化百分比。按下面的顺序读同一个 `sample_id`。

| 文件 | 这一步看什么 | 这道题发生了什么 |
|---|---|---|
| `predictions.jsonl` | 模型写出的证据、算式和答案 | 读到 4345 和 4034，列出 `(4034 - 4345) / 4345 * 100`，却写成了 −6.2 |
| `raw.jsonl` | 原答案的评分 | 这题错了，整对也没得分 |
| `calculator.jsonl` | 工具处理后的答案和评分 | 重算得 −7.16，这题和整对都对了 |
| `metrics.json` | 全部题的汇总 | 800 对中，原始成对准确率为 65%，用固定计算器后为 97% |

这次改变来自重算。它没有更新模型，也不能证明模型更会读图。想看另一张图，把搜索串末尾的 `_original` 去掉，按 `pair_id` 找齐两条。排查其他错题也按这个顺序来，先对图中数字，再看算式，最后看工具有没有误改。

## 2. 沿着一次评测读新架构

先看 [reproduced.yaml](../configs/experiments/reproduced.yaml)，再打开 [evaluate.py](../src/chartqa/evaluate.py)。先读 `main()` 怎么组装任务，再读 `run()` 怎么处理每道题，最后读 `score()`。遇到下面这些调用时再跳到对应文件。

| 顺序 | 打开哪里 | 做什么，下一步交给谁 |
|---|---|---|
| 1 | `infrastructure/runtime.py → resolve` | 按实验 YAML 里的名字加载模型、数据、训练或推理配置，需要时再读奖励。合并结果交给启动器。 |
| 2 | `runtime.py → launch` | 检查磁盘和显存，建独立目录，保存配置并启动子进程。子进程从 `config.json` 读取实际参数。 |
| 3 | `configs/datasets/benchmarks.yaml`、`models/registry.py → adapter_path` | 按 split 找题目和图片，按权重名找到 LoRA 目录。输入每题只含 `sample_id`、`messages`、`images`，一条用户问题配一张图。 |
| 4 | `inference/__init__.py → create` | 选择 Transformers、vLLM 或 OpenAI 兼容后端。先预热一题，再分批生成，保存原始预测和 `performance.json`。 |
| 5 | `tools/router.py → tool_outcome`、`tools/calculator.py` | 从回答中提取算式并尝试重算。保留原始回答，另存工具处理后的版本。 |
| 6 | `evaluate.py → score`、`evaluation/scoring.py` | 此时才按题号取标准答案，分别给两版回答打分。开发集用 `rewards/reward_v2.py → grade_row`。 |
| 7 | `evaluation/statistics.py → compare` | 在 A/B/C 上比较同一批题处理前后的变化。要比较两次训练，另按题号对齐两个运行的预测。 |

**先确认 H3 指哪一份权重。** `evaluation.yaml`、`grpo50.yaml` 和 `smoke_grpo.yaml` 默认用 `qwen25_vl_3b.yaml`，其中 H3 指向 V2。复现实验用 `qwen25_vl_3b_reproduced.yaml`，其中 H3 指向 `sft_h3-a515c516aff0/checkpoints/checkpoint-750`，GRPO 指向 `grpo50-aa21c4303b74/checkpoints/checkpoint-50`。新训练完成后别名不会自动更新。用 `--adapter` 指明新检查点目录，或新增模型配置。

### 评测、网页和两轮策略怎么选

| 想看什么 | 对应入口 | 怎么判断 |
|---|---|---|
| 模型自己能答多少 | 常规评测的 `raw`，API 传 `tool=false` | 先看它，确认模型本身有没有变化 |
| 固定计算器 T1 | 常规评测的 `calculator`，API 传 `tool=true` | 遇到先算数再判断是非的题，可能把 yes 改成中间数值 |
| 自适应计算器 | `tools/adaptive.py`，API 传 `"adaptive"`，网页默认选它 | 检查问题意图、答案形式和操作数，再决定是否重算 |
| 加顺序核验 | `tools/verify_order.py`，API 传 `"verified"` | 额外检查排序、极值、趋势等，证据不清时保留原答 |
| 学会何时调用工具 | `scripts/ask_tool_agent.py` | 独立的单图研究入口，训练方式见第 3 节 |

网页从 `apps/demo/index.html` 发请求给 `apps/api/main.py` 的 `POST /api/predict`。读 `predict()` 时对照原文、`tool.status` 和 `final_answer`。**常规评测只输出 raw 和 T1 两版**。想复查自适应结果，读 `scripts/audit_adaptive.py → audit`，它使用已有预测，要求题号覆盖对应整套输入。不要把 20 题预跑结果当成整套输入。

## 3. 要改模型，再往上游读

### 数据从哪里来

只换训练集，先读 [chartqa_v2.yaml](../configs/datasets/chartqa_v2.yaml)。当前 SFT 读 `data/chartqa-cf-v2/data/v2-s2/sft_train.jsonl` 和同一数据根下的 `sft_dev.jsonl`，共 8,000 条训练、600 条开发样本。GRPO 从 `grpo_root` 读单独的题目和私有标签。V3 仍使用这些已发布数据。旧目录 `chartqa-cf-v2-repair/` 留作追溯。

想新增题型才需要读构造过程。打开 `data/counterfactual/chart_build.py` 看整体流程。顶层 `data/chart_build.py` 是兼容入口。

1. `data/sources/` 读取原始表格，`data/rendering/chart_spec.py` 规定图表如何表示。
2. `counterfactual/chart_plan.py` 分配图表族和题对，`chart_questions.py` 出题并计算答案，`chart_interventions.py` 改表格单元格。检查改值后答案是否按设计变化。
3. `rendering/chart_render.py` 画图，`sources/chart_records.py` 生成训练或推理记录，`validation/` 做检查和复核。新数据另存一版，按原图或图表族分组切分，避免同源图跨训练集和测试集。
4. 新建数据 YAML，核对路径、条数、图像 token 数。GRPO 还要同步准备清单、图片校验值和采样设置。只改温度会触发采样锁检查。

### 三种训练各自改变什么

| 目标 | 先读，再读 | 跑完接着做 |
|---|---|---|
| SFT，让模型模仿示范回答 | `train.py` → `training/sft/worker.py` → `training/callbacks/budget.py` | 检查 `monitor-rank-*.jsonl` 的样本、图像和监督 token，再选 `checkpoints/checkpoint-步数` 做开发集评测 |
| 常规 GRPO，让高分回答更容易被生成 | `train.py` → `training/grpo/worker.py` → `rewards/reward_v2.py` | 从同一个 H3 初始化训练策略和冻结的参考策略。看 `online_rollouts.jsonl` 里同题多个回答的分数有没有差异，再和起点 H3 比较 |
| 两轮工具 GRPO，学习何时调用和采纳结果 | `scripts/prepare_agent.py` → `scripts/tool_grpo.py` → `training/grpo/tool_policy.py` → `scripts/report_tool_grpo.py` | 固定 H3 草稿，先选直接回答或调用，再选保留或替换。记录调用、修复、误改和采样成本，与固定规则比较 |

H3 的学习率按 **1,000 步**余弦曲线安排，回调在 **750 步**停止。复现协议取 750 步，验证损失最低的是 500 步。直接把 `max_steps` 改成 750 会改变整条曲线。新实验要提前写明按固定步数还是按开发集选点。

常规 GRPO 默认每题生成 8 份回答，按答案、证据、计算、格式打分。只调权重就新增 `configs/rewards/` 配置。新增奖励项还要同步检查 worker 的 `REWARDS`、分数计算和测试。若同题所有回答分数都一样，组内比较就分不出好坏，先查奖励和采样。

## 4. 新实验示例：只改 SFT 学习率

下面是建议的开发流程。例子要回答一个问题：同样训练到 750 步，把学习率从 0.0002 降到 0.0001，开发集原始准确率会提高吗？这个例子用于说明操作，尚未训练。

### 第一步，先验证环境和原流程

```bash
cd /data/models2/mlm-post
source scripts/env.sh
python -m chartqa.pipeline doctor
python -m unittest discover -s tests
python -m chartqa.train --config configs/experiments/smoke.yaml
python -m chartqa.evaluate --config configs/experiments/reproduced.yaml --split dev --limit 20
```

`doctor` 检查的是 `evaluation.yaml` 的路径。使用复现权重时，还要核对实际适配器目录下的 `adapter_model.safetensors`。上面最后两条只做预览，不加载模型。**这个约定只适用于这里的 train 和 evaluate**。例如 `scripts/tool_grpo.py` 不带 `--evaluate` 时默认启动训练。

### 第二步，新增一份实验配置

在 `configs/experiments/sft_lr1e4.yaml` 保存下面内容。用 [sft_h3.yaml](../configs/experiments/sft_h3.yaml) 作对照，保留公共默认值。

```yaml
model: qwen25_vl_3b
dataset: chartqa_v2
training: sft
gpus: 2
min_free_mib: 24000
min_disk_mib: 2048
override:
  learning_rate: 0.0001
```

`override` 只更新 `training.swift` 下的参数。改停止步数用实验顶层的 `stop`，改奖励用 `rewards`，改推理采样要从 `configs/training/inference.yaml` 复制新文件并在评测配置中引用。当前 `train.py` 只接受 `training: sft` 或 `training: grpo`。

```bash
python -m chartqa.train --config configs/experiments/sft_lr1e4.yaml
```

核对预览中的学习率、种子、步数和数据路径。先用 `smoke.yaml` 的 3 步设置验证流程。验证新学习率时，在单独的短跑配置里保留原有 `override` 各项，再加上 `learning_rate: 0.0001`。短跑只检查能否训练和保存。

### 第三步，正式运行并接上评测

以下命令会实际占用 GPU，逐条执行。每次启动前复查实时可用显存和负载，按实测需求设置每卡 `min_free_mib`。已有任务的卡在余量充足时可以共享。优先用余量足、负载低的卡。启动器会再次检查并隔离设备、进程组和目录。需要限定设备时，用 `CHARTQA_GPU` 填逗号分隔的 GPU UUID。只停止自己这次运行的进程组。

```bash
nvidia-smi --query-gpu=uuid,memory.free,utilization.gpu --format=csv
python -m chartqa.train --config configs/experiments/sft_lr1e4.yaml --execute
```

记下启动器打印的目录。以下把它填入 `train_run`，先确认 `result.json` 的 `exit_code` 是 0，再核对检查点。

```bash
train_run=experiments/v3/sft_lr1e4-替换为实际编号
cat "$train_run/result.json"
ckpt="$train_run/checkpoints/checkpoint-750"
ls "$ckpt/adapter_model.safetensors"
cfg=configs/experiments/reproduced.yaml
python -m chartqa.evaluate --config "$cfg" --adapter "$ckpt" --split dev --limit 20
```

先给上面最后一条加 `--execute` 做 20 题检查，确认预测条数和格式。然后分别跑完整开发集。

```bash
python -m chartqa.evaluate --config "$cfg" --adapter H3 --split dev --execute
python -m chartqa.evaluate --config "$cfg" --adapter "$ckpt" --split dev --execute
```

显式传 `--split` 会清除 YAML 默认的 100 题上限。小跑时要同时写 `--limit`。两次评测各有独立目录，比较各自 `metrics.json` 的 `raw.answer_accuracy`，再用 `sample_id` 对齐，分别数改对和改错多少题。

如果下一步要做常规 GRPO，先预览 `python -m chartqa.train --config configs/experiments/smoke_grpo.yaml --adapter "$ckpt"`，短跑通过后换 `grpo50.yaml`。这里 `--adapter` 指训练起点。中断后继续同一次训练用 `--resume`，需要优化器、调度器、训练状态和每个进程的随机数状态。

## 5. 后续开发和交付清单

**代码放哪。** 可复用逻辑放 `src/chartqa/` 对应模块，`scripts/` 负责串联任务，`configs/` 保存实验差异，`tests/` 放回归用例，`docs/` 记录结论。训练和评测产物放在 `experiments/v3/` 独立目录。保留旧配置、权重和原始预测。

| 改动 | 最小验证 | 正式比较 |
|---|---|---|
| 工具规则 | 在 `tests/test_adaptive.py` 补一条应修复、一条应保留、一条格式异常的题 | 固定同一批原始预测重放。只让工具读问题和回答，统计修复、误改、未改 |
| 评分或数据 | 参考 `tests/test_scoring_regression.py` 和 `test_arithmetic_rebalance.py`，检查题号、成对完整性和标准答案 | 固定预测重算，注明评分版本。不要把评分变化算成模型提升 |
| 训练或工具策略 | 参考 `tests/test_v3.py`、`test_tool_grpo.py`，短跑检查权重、梯度和奖励 | 保持起始权重、数据和预算一致，报告多个种子、采样量、零方差组和耗时 |

**什么时候看测试集。** 用 dev 调参，确定权重、解码、工具和评分版本后再看 A/B/C。A 看公开 ChartQA，B 同时报单题和成对准确率，两张图都答对才算一对，抽样时保留完整题对。C 走 ChartQAPro 作者评分。已有 A/B/C 错题被用来改过规则，基于这些题继续调出来的结果要标明探索性质，再用未参与开发的独立数据验证。

**怎样找失败原因。** 先看 `result.json` 和 `run.log`。没有结果文件时，先确认进程状态和启动终端报错。再查 `launch.json` 的命令和 GPU、`config.json` 的实际参数、`versions.json` 的依赖。历史复现训练的 `gpu.json` 峰值为 0，不能按零显存估算，需核对每卡监控记录。

每次结束后，把下面几行补齐。完整例子见 [复现报告](v3-reproduction.md)，环境细节见 [执行手册](v3-execution-plan.md)。

```text
问题与唯一改动：
基线目录 / 新运行目录 / 对应评测目录：
Git 提交 / 未提交改动备份 / 配置 / 数据版本 / 权重路径与校验值：
种子 / 卡数 / 步数 / 样本或采样量 / 耗时 / 峰值显存：
选点规则 / 评测集和题数 / 后端 / 工具模式 / 主指标：
基线分数 / 新分数 / 修复和退化题号 / 不确定性：
结论 / 局限 / 下一步只验证什么：
```
