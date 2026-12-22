# ChartQA V3

[V3 正式复现、工具泛化与多轮 GRPO 实验报告](docs/v3-reproduction.md)

部署新权重时，在 node45 项目根目录执行 `source scripts/env.sh`，再运行 `python -m apps.api.main --config configs/experiments/reproduced.yaml`。网页默认使用自适应计算器。多轮 GRPO 策略有独立的单图入口，见报告。历史配置仍可用于对照。

用图表回答问题。ms-swift 训练 LoRA，Transformers 和 vLLM 负责推理，FastAPI 提供本机网页与接口。训练环境继续使用 PyTorch 2.10、Transformers 4.57.6 和 ms-swift 4.6.1。没有引入 verl。

## 从这里开始

在 node45 的项目根目录运行。默认命令只预览配置，带 `--execute` 才执行训练或评测。

~~~bash
cd /data/models2/mlm-post
source scripts/env.sh
python -m chartqa.pipeline doctor
python -m unittest discover -s tests
python -m chartqa.train --config configs/experiments/smoke.yaml
python -m chartqa.evaluate --config configs/experiments/evaluation.yaml
~~~

| 想做什么 | 去哪里 |
| --- | --- |
| 选模型或 LoRA | configs/models |
| 换数据或评测集 | configs/datasets |
| 调整学习率、训练步数、解码或奖励 | configs/training、configs/rewards |
| 组合一次实验 | configs/experiments |
| 改数据、训练、工具、推理或评分 | src/chartqa 下的同名功能包 |
| 改接口或网页 | apps/api、apps/demo |
| 查新实验的配置、日志、检查点和结果 | experiments/v3 下每次运行的独立目录 |

[环境、训练和部署手册](docs/v3-execution-plan.md) · [实际验收记录](docs/v3-validation.md) · [旧版数据说明](docs/v2-readme.md)

V2 的数据、实验、模型和 chartqa-cf-v2-repair 保留在原位置。历史代码不参与新模块的导入。旧版含 verl 的研究方案已归档，不用于本轮安装。
