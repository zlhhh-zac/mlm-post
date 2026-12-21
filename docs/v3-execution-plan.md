# ChartQA V3 操作手册

## 环境

服务器从项目根目录执行以下命令。训练与 Transformers 服务共用已验证的 .venv-train。只在新机器上按 requirements/train-node45.lock 建立 Linux x86_64 Python 3.11.15 环境。使用相同 CUDA 12.8 版 PyTorch 和兼容驱动。安装前将临时目录、uv 和 pip 缓存重定向到有余量的磁盘。

~~~bash
mkdir -p .cache/v3/tmp
export TMPDIR="$PWD/.cache/v3/tmp" UV_CACHE_DIR="$PWD/.cache/v3/uv" PIP_CACHE_DIR="$PWD/.cache/v3/pip"
# 仅新机器执行下面两条
# uv venv --python 3.11.15 .venv-train
# uv pip install --python .venv-train/bin/python -r requirements/train-node45.lock
source scripts/env.sh
python -m chartqa.pipeline doctor
python -m unittest discover -s tests
python -m chartqa.rewards.replay
~~~

在 Windows 从根目录使用 Python 3.13，数据环境安装 requirements/data-windows-py313.lock.txt 和 PyYAML 6，设置 $env:PYTHONPATH="src"。两端 Git 只保存代码和配置。干净检出需挂载现有数据、基座、LoRA、评测脚本和冻结清单，具体路径见 configs/models 和 configs/datasets。ChartQAPro 使用 upstream 的官方评分器和 .cache/v3/vendor 下校验过的 ANLS 0.0.2 wheel，可从原有 experiments/phase1-20261127-235241/preflight 复制该小文件。不要把实验目录加入 Python 搜索路径。

## 训练

~~~bash
python -m chartqa.train --config configs/experiments/smoke.yaml --execute
python -m chartqa.train --config configs/experiments/smoke_grpo.yaml --execute
# 恢复示例，替换 RUN 为前一次的实际目录
python -m chartqa.train --config configs/experiments/smoke.yaml --resume "$RUN/checkpoints/checkpoint-2" --execute
# 正式配置预览，运行前另行安排磁盘和 GPU
python -m chartqa.train --config configs/experiments/sft_h3.yaml
python -m chartqa.train --config configs/experiments/grpo50.yaml --adapter "$RUN/checkpoints/checkpoint-750"
~~~

SFT 使用两卡 DDP，每卡微批 1，累积 4 次，LoRA 秩 8。正式 H3 沿用 1000 步余弦曲线，在第 750 步保存后停止。若需复现实验加权损失，修改 training/sft.yaml 的 loss 为 weighted，token_map 必须与训练数据及分词器一致。恢复需要完整检查点和原有数据、调度、卡数，只有 adapter 文件时仅可加载权重。

GRPO 默认读 H3，策略和参考模型从同一份 SFT LoRA 初始化。传入 --adapter 可串接另一份 SFT。采样温度 1.1 与数据锁绑定，4 个问题各采样 8 条，参考权重保持冻结。训练使用 Transformers 在线生成。奖励顺序为答案、证据、计算、格式，默认权重分别为 1、0.25、0.15、0.10。新训练只输出 LoRA 和恢复状态，不导出合并权重。

每次运行打印独立目录。config.json 记录展开配置，launch.json 记录分配的 GPU 和命令，versions.json 记录环境，run.log 保存完整日志，result.json 标记进程退出码。按需查看 monitor、optimizer、online_rollouts 和 checkpoints。GPU 按空闲显存和利用率选择，启动前复查。指定 CHARTQA_GPU 为 GPU UUID 可限制候选卡，仍需满足显存门槛。请在检查剩余空间后才启动正式实验。

## 评测与服务

~~~bash
python -m chartqa.evaluate --config configs/experiments/evaluation.yaml --execute
python -m chartqa.evaluate --config configs/experiments/evaluation.yaml --split B --limit 4 --adapter GRPO --execute
setsid python -m apps.api.main --port 8765
# 另一个终端进入同一环境
python scripts/verify_api.py --port 8765
~~~

默认固定 dev 前 100 条，预热一次不计时。A 为 ChartQA，B 为成对的反事实测试，C 为 ChartQAPro。显式 --split 不带 --limit 会跑完整对应集合。B 必须保留完整样本对。predictions.jsonl 保留原文，raw.jsonl 和 calculator.jsonl 分别追加评分，metrics.json 包含汇总和基准集成对统计。小样本只用于工程验证。

浏览器打开 http://127.0.0.1:8765/ 。GET /api/health 返回模型列表和加载状态。POST /api/predict 使用 JSON 字段 image_base64、question、model、tool。图片为不含前缀的 Base64，支持 PNG、JPEG、WebP，最大 8 MiB 和 2500 万像素。model 为 H3 或 GRPO，tool 为布尔值。服务按需加载，默认只监听回环地址。切换前请停止本项目的旧服务。

## vLLM 环境

在训练环境旁建立 .venv-vllm。通过 .pth 读取既有 PyTorch 和 CUDA 依赖，本环境优先使用 requirements/vllm-overlay.lock 内的增量包。训练环境不反向加载它。只在不存在该环境时执行 bash scripts/setup_vllm.sh。离线传入已经校验的 Linux cp311 增量包压缩文件作为第一个参数。用 CHARTQA_TARBALL_SHA256 指定预期哈希。本机 outputs/vllm.tgz 的 SHA-256 为 54c0f8736716979d979c3fcae81bdf624e2115ff598436b37de754234575e99d。切勿在 .venv-train 内升级 NumPy 或安装 vLLM。

~~~bash
source scripts/env.sh
.venv-vllm/bin/python -m chartqa.pipeline doctor
.venv-vllm/bin/python -m chartqa.evaluate --config configs/experiments/evaluation.yaml --backend vllm --execute
python scripts/compare_backends.py "$TRANSFORMERS_RUN" "$VLLM_RUN"
setsid .venv-vllm/bin/python -m apps.api.main --backend vllm
~~~

两次对照要指定同一 CHARTQA_GPU，保持相同配置与数据。比较脚本要求至少 100 条，检查前 32 条非空解析答案，至少 31 条相同才通过。显存为 nvidia-smi 按进程组定期采样的峰值，可能漏掉极短峰值。OpenAI 兼容客户端需要在推理配置中指定 base_url 和以适配器绝对路径为键的 served_models 映射。

## 恢复与历史核验

两端独立基线均打了 v2-before-refactor 标签。可执行 git worktree add --detach ../mlm-post-v2 v2-before-refactor 恢复源码到单独目录。历史数据和实验保持原位，按只读输入使用，不批量修改权限。服务器执行 python scripts/verify_history.py，按 docs/manifests/v2.sha256 校验历史文件并复算奖励。补充清单位于 .cache/v3/archive-overlay，保留原相对路径。
