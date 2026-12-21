# ChartQA V3 首轮验收记录

范围为 node45 的真实小规模训练、恢复、图片推理和服务。运行目录均相对 /data/models2/mlm-post/experiments/v3。训练与评测以 result.json 的退出码和实际产物为准。未启动 750 步 SFT、50 步 GRPO 或全量评测。

| 编号 | 结果 | 证据 |
| --- | --- | --- |
| 01 | 通过 | 两端 130 份核心文件、配置、清单和手册内容一致，验收记录另计。 |
| 02 | 通过 | 两端 unittest 各 14 项通过。保留旧导入和脚本，旧训练命令未另开长训。 |
| 03 | 通过 | 冻结 SHA256SUMS、标签、输入、图片索引及 A 1509、B 1201、C 1252 张图片校验通过。 |
| 04 | 通过 | replay 复算 1600 条历史回答，99 个零方差组，808 条非零优势。 |
| 05 | 通过 | smoke-ac20eab58ead 三步 LoRA 哈希均不同，末步损失 0.12271949。transformers-e85fe62a6a33 重新加载并推理两张图片。 |
| 06 | 通过 | smoke_grpo-a8e8fc27c3c2 从 H3 完成三步共 96 条。参考模型无梯度且末步指纹不变。transformers-67c21c630e50 重新加载。 |
| 07 | 通过 | 两种训练均从完整第 2 步恢复至第 3 步，细节见下文。 |
| 08 | 通过 | vllm-8faf5b4e519f 使用 H3。vllm-c2f8d7984546 直接加载新 GRPO 第 3 步 LoRA 推理两张图片。 |
| 09 | 通过 | 固定 dev 前 32 条非空解析答案 32/32 相同。未比较生成全文逐字一致性。 |
| 10 | 通过 | 同卡同配置各 100 条，结果见下表。 |
| 11 | 通过 | api-2luRVj 和 api-je71Si 的 responses.jsonl 分别记录 Transformers 和 vLLM 的 H3、GRPO 请求，支持原文和计算器开关。 |
| 12 | 通过 | docs/manifests/v2.sha256 覆盖归档 52、数据 11695、实验文件 3913，共 15660 个文件。另按冻结清单校验基座。 |
| 13 | 通过 | README.md 与 docs/v3-execution-plan.md 记录入口、安装、训练、恢复、评测和部署。 |

Chrome 无头浏览器通过本机隧道访问 demo-mQO61U，上传真实图片，切换 H3 和 GRPO，检查预览、原文与回答。两次返回 decreasing。关闭计算器得到 disabled，开启时该题无需算术，返回 no_arithmetic。实际算术修正另由批量评测和单元测试覆盖。测试服务已停止。

## 训练恢复与边界

SFT 的 smoke-097093c1d436 从 smoke-ac20eab58ead/checkpoints/checkpoint-2 恢复。末步损失相同，两份权重最大绝对差约 5.79×10⁻⁵。验证的是进度和状态恢复，未达到逐位复现。

串联验证使用本次 SFT 第 3 步作为策略起点和冻结参考。chain2-c59fdc202a62 将 smoke_grpo 的 max_steps、save_steps 设为 2，生成 64 条。smoke_grpo-9da280380025 恢复后再生成 32 条并更新策略，两次参考指纹相同。检查点完整落盘后重新启动，未模拟写盘中断。首次恢复 smoke_grpo-b2d52b28a164 错把已更新的策略与初始 SFT 比较，现分别验证检查点和原参考。训练日志中的 NCCL 退出警告未导致任务失败。

## 推理对比

同一张 A800 80GB，UUID 末段 ecdf6f3e2c9d。H3、批量 16、温度 0、最大生成 192、每端预热一条。计时包括生成和输入处理，不含模型启动、预热和评分。100 条输入的提示长度逐条一致。

| 运行 | 秒 | 请求/秒 | 输出 token/秒 | 进程组峰值 MiB | 原始答案准确率 | 计算器修正后 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| transformers-7d9863d03705 | 80.47 | 1.243 | 88.11 | 11376 | 47% | 100% |
| vllm-8faf5b4e519f | 45.59 | 2.193 | 155.80 | 26696 | 49% | 100% |

本轮请求吞吐比约 1.77。共享卡负载波动很大，早一轮 transformers-9146c4b22430 在同卡达到 2.142 请求/秒，当时评分依赖路径尚未迁移。两轮都保留，不能据此承诺固定加速比。显存由 nvidia-smi 每约半秒采样。上述准确率只代表 dev 前 100 条。三套基准另各跑 4 条，A、B、C 的目录依次为 transformers-48f9b6f6d8d0、transformers-e0f07cec1efb、transformers-1acec9538ac9。

~~~bash
source scripts/env.sh
python scripts/verify_history.py
python scripts/compare_backends.py experiments/v3/transformers-7d9863d03705 experiments/v3/vllm-8faf5b4e519f
~~~

## 资源与兼容性

.venv-vllm 约 3.1 GiB，experiments/v3 约 1.2 GiB，.cache/v3 约 31 MiB。服务独立使用 NumPy 2.2.6，复用训练环境的 PyTorch 2.10.0+cu128。vLLM 0.19.1 首次运行 vllm-a0db1b5335da 无法解析 UUID，修复后在 PCI 顺序下按物理编号加载。TRL 0.26.2 未声明兼容此 vLLM 版本，仅推理环境加载 vLLM。训练仍用 Transformers，禁止混装。外部 OpenAI 服务未测试。

根分区满载，所有新任务使用项目盘临时目录。共享盘余量变化快，正式训练前重新核对 df -h . / 和 GPU。未安装 verl、重下模型或合并权重。历史目录按只读输入使用，未修改权限。Git 标签 v2-before-refactor 用于回退核心源码，历史资产仍需原挂载。
