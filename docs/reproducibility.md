# 复现与运行

## 数据和复核

`chartqa-cf-v1` 锁定两版数据、固定评测包及构建所用的来源文件。版本记录与校验清单位于 [发布清单](../data/chartqa-cf-v1.release.json) 和 [SHA-256 清单](../data/chartqa-cf-v1.sha256)。在 Linux 的项目根目录执行 `sha256sum --check --strict --quiet data/chartqa-cf-v1.sha256` 可复查全部文件。

在项目根目录运行。Windows 数据环境依赖锁位于 `requirements/data-windows-py313.lock.txt`。首次复现时，把以下作者发布文件放到 `data/chartqa-source`。

- `ChartQA Dataset.zip`，SHA-256 `1bf310e5a51101681495c4a24f4f29d22c4f70b52df24e2e4feb0d79cae3c160`。[ChartQA 带标注官方 ZIP](https://huggingface.co/datasets/ahmed-masry/ChartQA/resolve/af8b6f5c08c95085271561c2a3f9d15f2b5a9031/ChartQA%20Dataset.zip)
- `ChartQAPro-test.parquet`，SHA-256 `feb03a5579e49114b45350b75aed7f674e285f795a425c83e22f400095c91489`。[ChartQAPro 官方 Parquet](https://huggingface.co/datasets/ahmed-masry/ChartQAPro/resolve/e27c2874825874d6767d2bbc538ed4f0dc2c64c2/data/test-00000-of-00001.parquet)

```powershell
$chartPython = 'outputs/.chartqa-data-env/Scripts/python.exe'
& $chartPython -B scripts/chartqa_data.py ingest
& $chartPython -B scripts/chartqa_data.py build --profile pilot
& $chartPython -B scripts/chartqa_data.py build --profile formal
& $chartPython -B scripts/chartqa_data.py benchmarks
& $chartPython -B scripts/chartqa_data.py verify data/chartqa-cf-pilot
& $chartPython -B scripts/chartqa_data.py review data/chartqa-cf-pilot
& $chartPython -B scripts/chartqa_data.py grpo-original-candidates data/chartqa-cf-pilot
& $chartPython -B -m unittest discover -s tests -v
```

上面的构建命令会发布到新目录。已有数据可以用 `verify` 复验。复现到其他位置时用 `--output` 指定目录，使用 `--plan-only` 可以只检查配额与可构造性。渲染采用固定随机种子 42 和 DejaVu Sans。

`chart_specs.jsonl` 按基础图表族保存来源、数值、单位、系列、轴和渲染配置。`master.jsonl` 保存两侧问题、答案、证据、干预及原值答案。`image_index.jsonl` 绑定 PNG 字节、像素与 ChartSpec。对照图 `source_images/` 是从官方 ZIP 逐字节复制的真实图片。对完全保留类别和系列的 SFT 图表，`controls/real_vs_redraw.jsonl` 给出可比较的同题原图和重绘图。裁取类别或系列的图记录 `rendered_subset`。

`manual_review/` 逐对展示分层抽样的 300 条。复核图中证据、问题、答案和干预范围，将 `decisions.jsonl` 的 `correct` 填为 `true` 或 `false`，并记录错例。提交后运行 `chartqa_data.py report-review <manual_review>` 计算样本覆盖与准确率。判定 `null` 的样本按待审处理，列在 `manifest.json` 的 `waived_sample_ids` 中时按免复核处理。

对已有正式包可运行 `chartqa_data.py rebalance-arithmetic data/chartqa-cf-formal` 按差值 500 条、求和 500 条和平均值 600 条原地更新问答与 SFT 对照。命令复用图片并在替换前执行全量校验。已获免复核授权的修改使用 `--waive-review`，抽检包会分别保留未修改题目的人工判定和变更样本的免复核状态。

## E0–E6

| 实验 | SFT 输入 | GRPO 输入 |
| --- | --- | --- |
| E0 | 底座直接评测 | 无 |
| E1 | `experiments/E1/sft_train.jsonl`，原值 | 无 |
| E2 | `experiments/E2/sft_train.jsonl`，与 E3 同量的原值 | 无 |
| E3 | `sft_train.jsonl`，原值和改值各半 | 无 |
| E4 | E2 的权重 | `grpo_selection/original_E4_E5/grpo_train.jsonl` |
| E5 | E3 的权重 | 与 E4 同一份 GRPO 数据 |
| E6 | E3 的权重 | `grpo_selection/mixed_E6/grpo_train.jsonl`，原值和改值各半 |

E2 额外原值题匹配 E3 的基础图表族和题型。E2、E3 的训练步数、种子、解码和视觉 token 预算应一致。E4、E5 共用 E3 策略筛出的原值数据，比较时保持 GRPO 预算一致。E6 位于同一个 GRPO 候选池，原值对照另有增加候选。

训练机用已安装 ms-swift 4.6.1 的 `.venv-train`。离线安装可以运行 `scripts/install_posttrain_env.sh`，其 wheelhouse 默认是 `outputs/wheels/posttrain`。训练脚本使用数据根目录解析图片相对路径，并在 checkpoint 保存训练清单的哈希。

```bash
data="$PWD/data/chartqa-cf-pilot"
model=/path/to/Qwen2.5-VL-3B-Instruct
CHARTQA_DATA_DIR="$data" CHARTQA_EXPERIMENT=E3 bash scripts/run_chartqa_posttrain.sh sft "$model"
```

按实验预算设置 `CHARTQA_MAX_STEPS`，并给 `CUDA_VISIBLE_DEVICES` 传入分配的卡。脚本默认的 8 个 SFT 步和 5 个 GRPO 步用于短流程验证。

## GRPO 候选筛选

对新训练的 E3 SFT checkpoint 使用同一采样配置。多卡可以逐卡运行一个 `infer` 进程，分别传 `--shards`、`--shard` 和输出文件，随后把全部分片传给筛选器。

```bash
sft=/path/to/new/E3/checkpoint
python=.venv-train/bin/python
CUDA_VISIBLE_DEVICES=0 "$python" scripts/chartqa_data.py infer \
  --mode grpo --model "$model" --adapter "$sft" --inputs "$data/grpo_candidates.jsonl" \
  --image-root "$data" --output outputs/grpo-rollouts.jsonl
CUDA_VISIBLE_DEVICES=0 "$python" scripts/chartqa_data.py infer \
  --mode grpo --model "$model" --adapter "$sft" --inputs "$data/controls/grpo_original/inputs.jsonl" \
  --image-root "$data" --output outputs/grpo-original-rollouts.jsonl
"$python" scripts/chartqa_data.py select-grpo "$data" --rollouts outputs/grpo-rollouts.jsonl \
  --control-pool "$data/controls/grpo_original" --control-rollouts outputs/grpo-original-rollouts.jsonl
CHARTQA_DATA_DIR="$data" CHARTQA_EXPERIMENT=E6 bash scripts/run_chartqa_posttrain.sh grpo "$model" "$sft"
```

筛选器从八次正确性得分将 `6–7/8`、`3–5/8`、`1–2/8` 分入偏简单、中等和较难，满足 20%／50%／30% 的难度配额及七类题型配额后发布。配额缺口会报告可用样本数。奖励分别为答案、证据、计算和格式，权重为 1／0.25／0.15／0.1。计算奖励比较标准表达式的规范化形式，算术样本的计算准确率使用算术题作为分母。

## 三套测试

- **Test A** 使用 ChartQA 公开原图和问答。对 `data/chartqa-benchmarks/chartqa/inputs.jsonl` 推理，再运行 `score-chartqa` 报告 human 和 augmented 的 relaxed accuracy。[ChartQA 论文](https://aclanthology.org/2022.findings-acl.177/)
- **Test B** 对数据目录的 `test_inputs.jsonl` 推理，再用 `score-pairs` 报告原值准确率、改值准确率、成对准确率、旧答案残留率、不变性准确率、证据和计算准确率。
- **Test C** 使用 `data/chartqa-benchmarks/chartqapro/inputs.jsonl`。公开段落和对话上下文按作者题目设置传入，评分以最终问答为准。`export-chartqapro-predictions` 输出作者评分器格式。项目附带作者提交 `f0c861b` 的评分脚本，也可以使用作者推荐的 VLMEvalKit。固定发布包实测包含 1,948 条和 1,252 个唯一编码图像。[ChartQAPro 官方评测](https://github.com/vis-nlp/ChartQAPro#evaluation-instructions) · [ChartQAPro 论文](https://aclanthology.org/2025.findings-acl.978/)

```bash
CUDA_VISIBLE_DEVICES=0 "$python" scripts/chartqa_data.py infer \
  --model "$model" --adapter "$sft" --image-root "$data" --inputs "$data/test_inputs.jsonl" \
  --output outputs/test-b-predictions.jsonl
"$python" scripts/chartqa_data.py score-pairs "$data" --predictions outputs/test-b-predictions.jsonl \
  --output outputs/test-b-report.json
```

用作者脚本评分时可在独立 Python 环境中安装 `anls` 和 `pandas`。

```bash
"$python" scripts/chartqa_data.py export-chartqapro-predictions data/chartqa-benchmarks/chartqapro \
  --predictions outputs/test-c-predictions.jsonl --output outputs/test-c-author-format.json
uv run --no-project --with anls --with pandas python upstream/ChartQAPro/evaluate_predictions.py \
  --predictions-file outputs/test-c-author-format.json
```

用官方金标原字符串回放测试评分器时，总分为 99.43%。12 条受到未加引号的列表或 `nan` 解析影响。所有正式预测仍使用同一固定版本和完整的 1,948 条题目。
