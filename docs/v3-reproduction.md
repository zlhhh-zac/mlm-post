# ChartQA V3 正式复现与自适应计算器

**推荐用 H3 加自适应计算器作为默认服务。** 需要检查显式排序、极值、大小关系和趋势时可选“自适应与顺序核验”。多轮策略用于研究，当前尚未稳定超过规则方案。以下分数区分裸模型、确定性执行和学习策略。

node45 项目根目录为 `/data/models2/mlm-post`。实验索引位于 `experiments/v3/reproduction-uSvXwdsg`，其中 verified_runs.json 绑定两次训练和六次评测。comparison.json 保存逐项配对差、按图像或图表族聚类的 2,000 次 bootstrap 区间和发生变化的题号。

## 复现结果

| 固定权重及后处理 | ChartQA，2,500 题 | Fresh B，800 对 | ChartQAPro，1,948 题 |
|---|---:|---:|---:|
| H3 | 79.64% | 65.00% | 24.65% |
| H3 + T1 | 77.88% | 97.00% | 23.19% |
| H3 + 自适应 | 79.96% | 97.00% | 24.65% |
| GRPO 50 | 79.52% | 65.38% | 24.26% |
| GRPO 50 + T1 | 77.96% | 97.13% | 22.50% |
| GRPO 50 + 自适应 | 79.92% | 97.13% | 24.26% |

V2 归档的 M5–M8 共 24,192 条记录经 V3 复算，原文和逐题评分均一致。新训练为种子 42 的单次运行。H3 按 1,000 步余弦曲线在 750 步停止，双卡逐步样本数、监督及视觉 token 数和学习率匹配 V2。250、500、750 步验证损失为 0.0212944、0.01716004、0.01742572。按原协议取第 750 步，最低验证损失位于 500 步。训练进程组的显存采样记录为零，该字段无效，显存分析请使用各卡 monitor 日志。

V3 H3、GRPO 原始三项指标与 V2 的差异区间均跨零。加 T1 后 Fresh B 相对 V2 分别下降 1.25 和 1.125 个百分点，95% 区间分别为 [−2.37, −0.38] 和 [−2.25, −0.25]。新权重未逐位复现历史权重。基线 GRPO 使用新 H3，策略和参考的初始张量指纹一致，完成 50 次优化和 1,600 条在线采样。零方差组 108/200，非零优势 736 条。相对 H3 的 B 成对差为 +0.375 个百分点，95% 区间 [−0.125, +0.877]，不足以推断稳定增益。

## 为什么执行正确仍会答错

H3 在 B 的 870 道算术题中通过 T1 修复 452 题，未造成退化。公开题常要求比较、年份或标签，模型写出的等式只完成其中一步。例如两个比例相加后需要判断是否超过阈值，T1 会将 yes 覆盖为 65。A 的 55 次退化中，38 次答案非纯数值或带单位，16 次右侧与答案不一致或带单位，1 次运算意图不明。C 的 35 次逐题分下降中对应为 32、1、2 次。这是按路由顺序归因，不能据此证明公式或视觉证据正确。

自适应路由只看用户问题和原始生成，不读取数据集名、题号、金标或评分。先检查格式、纯数值答案和公式右侧，再核对运算意图与证据操作数，最后才执行有界算术。路由保留了 B 全部修复，A 保留 8/11 次，C 保留 0/5 次。C 的净收益为零。路由仍无法核验图中读数，英文意图识别也可能漏掉同义表达。A/B/C 参与过错误诊断，以上属于回顾性评测。

## 额外验证和顺序核验

在单独的 600 条同域开发题上，H3 的单题准确率从 72.00% 升至 99.67%，保留 T1 全部 166 次修复。冻结路由代码后，读取 ChartQA 原始验证集，排除与 A/B/C 图像字节重复的 2 题，保留 1,055 张图、1,918 题。H3 原始 76.33%，T1 为 74.66%，自适应为 76.33%。自适应调用 236 次，阻止全部 32 次误改，相对 T1 提高 1.67 个百分点，按图像聚类的配对区间为 [1.10, 2.26] 个百分点。未发现相对裸模型的额外增益。此验证用于评估新路由，无法排除基座曾接触公开图表。

进一步比较 V2 和 V3 的 H3 加 T1，B 有 13 题从对变错，1 题从错变对。退化中 7 道大小比较、2 道趋势、2 道最小值判断仍有正确证据。因此另加可选顺序核验，限明确的英文问法、完整一致的引号标签和无歧义的排序。并列极值或标签缺失时保留原答案。仍然只检查模型写出的数字。该扩展根据已查看的 B 错例开发，应视作探索性结果。

| 加自适应和顺序核验 | A | B 单题 | B 成对 | C |
|---|---:|---:|---:|---:|
| H3 | 79.96% | 99.44% | 792/800（99.00%） | 24.65% |
| 基线 GRPO 50 | 79.92% | 99.50% | 793/800（99.125%） | 24.26% |

H3 相对 T1 多修复 22 题，成对增量 2.00 个百分点，配对区间 [0.875, 3.246]。开发集比自适应多修复 1 题。A、C 和 ChartQA 验证集没有额外收益。API 传入 `"tool": "verified"` 选择此扩展。

## 两轮工具策略 GRPO

冻结 H3 的单图草稿，另从 H3 权重初始化语言侧 LoRA。策略先在直接回答与调用计算器之间采样，调用时由真实执行器返回结果，第二轮再选择保留或替换。无公式时直接回答。每一步只允许两个动作，训练采样温度 3，推理按概率较大的动作执行。参考策略在训练前为全部可达状态缓存两类动作的概率，结束后复查指纹。此实验只训练决策，不更新读图模型，也没有把工具轨迹计作新的视觉生成。

训练草稿来自 256 对 SFT 训练题和 512 道 ChartQA 人工训练题，配对中 192 对变答、64 对保答。过滤无公式的单题后留下 640 组。每组采样 8 条轨迹，每批 4 组。配对的基础奖励为两侧正确率均值，两个答案都正确再加 0.5。组内标准化后做单次在策略更新，精确二分类 KL 系数 0.04，学习率 2e-5。单次更新下重要性比初值为 1，不能将结果归因于裁剪。奖励不含调用次数奖励。配对两侧共享优势，组内常数偏移会被消去。

首轮动态训练遇到全零优势批次就重采，完成 50 步共用了 125 批，零方差 430/500。原提示均匀采样 154/200，去配对奖励的动态版本 344/416。原提示差异可能暴露任务来源。第二轮去掉公开集额外答题说明，限制为 50 批共 200 组，零优势批保留 KL 更新。先在训练数据比较调用与直接回答的得分，筛出 174 组有差异的候选，再按近期是否出现组内差异动态调整权重。筛选额外执行了训练集工具对照，采样组数相同并不保证总计算量相同。

| 第二轮方案 | 零方差 | A | B 成对 | C | ChartQA 验证集 |
|---|---:|---:|---:|---:|---:|
| 未筛选均匀采样 42 | 75.0% | 78.40% | 97.00% | 23.29% | 74.97% |
| 筛选后均匀采样 42 | 37.5% | 80.00% | 96.625% | 24.52% | 76.33% |
| 筛选后动态、无配对奖金 42 | 39.0% | 80.00% | 96.625% | 24.52% | 76.33% |
| 筛选后动态、配对 42 | 39.0% | 80.00% | 96.625% | 24.52% | 76.33% |
| 筛选后动态、配对 17 | 38.0% | 80.00% | 96.75% | 24.42% | 76.33% |
| 筛选后动态、配对 73 | 46.5% | 78.28% | 97.00% | 23.19% | 74.97% |

相同两轮接口下，未训练 H3 在 B 的 870 道公式题均未调用工具，成对 65.00%。种子 42 训练后在 B 调用 864 次、采纳 455 次，成对提升到 96.625%，仍略低于 T1。种子 73 在 C 的 1,023 个候选中调用 1,020 次，采纳 1,012 次，暴露过度采纳问题。三种子加自适应规则限制后，A 在 79.92%–79.96%，B 在 96.625%–97.00%，C 均恢复至 24.65%，公开验证集均为 76.33%。这些数据支持训练候选筛选的效果，未证明动态重加权或配对奖金有独立正收益。各实验用相同冻结草稿，跨种子差异仅反映策略训练。没有重新封存的新反事实测试集。

## 运行

在 node45 项目根目录使用以下命令。API 的 tool 字段支持布尔值及字符串 adaptive。默认 evaluation.yaml 继续绑定历史模型。

```bash
source scripts/env.sh
d=experiments/v3/reproduction-uSvXwdsg
python scripts/replay_v3_baseline.py "$d/replay-check.json"
OPENBLAS_NUM_THREADS=1 python scripts/compare_v3_reproduction.py "$d"
OPENBLAS_NUM_THREADS=1 python scripts/audit_adaptive.py "$d" "$d/audit-$(date +%s)"
python -m apps.api.main --config configs/experiments/reproduced.yaml
```

复用已冻结的训练草稿和评测输入，分别执行如下命令。训练会创建新目录。示例推理读取本轮种子 42 的策略，默认先做规则检查。通过 `--unguarded` 可单独观察学习策略。

```bash
source scripts/env.sh
d=experiments/v3/reproduction-uSvXwdsg
python scripts/tool_grpo.py --directory "$d" --neutral --screen --seed 42
policy=experiments/v3/tool_grpo-4efab6e78dc3
python scripts/tool_grpo.py --directory "$d" --evaluate "$policy/checkpoint-50" --neutral --splits dev val B A C
python scripts/ask_tool_agent.py data/chartqa-cf-v2/data/images/synthetic_800031/original.png \
  'What is the signed percentage change from the value for "2021 / Highland" to the value for "2023 / Highland"? Round to two decimal places if needed.' --policy "$policy"
OPENBLAS_NUM_THREADS=1 python scripts/audit_adaptive.py "$d" "$d/order-$(date +%s)" --verify-order
OPENBLAS_NUM_THREADS=1 python scripts/report_tool_grpo.py "$d" full uniform unpaired neutralUniform screenStatic screenNoPair screen42 screen17 screen73
```

单图实测中 H3 从图中读出 69 和 105，草稿增长率 52.06%，实际调用后返回 52.17%，策略采纳该值。网页的 H3 和 GRPO 选项分别加载本轮监督权重与基线 GRPO 权重，多轮策略通过上面的单图命令独立调用。

## 本地证据

- [复现与配对统计](../experiments/v3/reproduction-uSvXwdsg/comparison.json) · [历史逐题重放](../experiments/v3/reproduction-uSvXwdsg/replay.json)
- [路由诊断](../experiments/v3/reproduction-uSvXwdsg/adaptive_audit.json) · [额外验证](../experiments/v3/reproduction-uSvXwdsg/validation_report.json) · [顺序核验](../experiments/v3/reproduction-uSvXwdsg/order_audit.json)
- [九组策略与消融统计](../experiments/v3/reproduction-uSvXwdsg/tool_comparison.json) · [真实单图交互](../experiments/v3/reproduction-uSvXwdsg/agent_example.json)

本地保留上述摘要及三份 LoRA 推理权重。原始生成、训练轨迹、优化器状态与其余种子权重保留在 node45。实验目录由 Git 忽略，单独检出源码不会包含这些文件。首个工具训练启动因 ROOT 漏导入失败，修复后的九次训练均退出成功。SFT 与基线 GRPO 退出时有 NCCL 销毁警告，进程已结束并检查了实际检查点和下游推理结果。
