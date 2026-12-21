# ChartQA 反事实数据与后训练

项目按基础图表族划分数据，使用统一的 Matplotlib 渲染器生成原值图和改值图。两侧问题相同，样式、画布、图例和坐标轴固定。主数据的答案、证据和计算由 ChartSpec 问题程序生成。构造目标和验收口径见 [数据集构造要求](data/数据集构造要求.md)。

## 数据规模

| 数据 | 第一阶段 | 正式版 |
| --- | ---: | ---: |
| SFT | 2,000 条，500 张基础图表 | 8,000 条，2,000 张基础图表 |
| 验证 | 200 条 | 600 条 |
| Test B 自建反事实测试 | 800 条，400 对 | 1,600 条，800 对 |
| GRPO 主候选 | 2,400 条 | 6,000 条 |
| GRPO 待筛选目标 | 800 条 | 2,000 条 |

两版沿用相同的图表族分配。正式 SFT 的 4,000 对各有一条原值和一条改值，改值侧 3,000 条答案改变，1,000 条答案保持不变。正式 Test B 有 600 对答案改变和 200 对答案保持不变。Test C 有 1,948 条评测记录和 1,252 张唯一图像。样本数、真实来源比例、筛选原因和独立对照数量记录在每份数据的清单里。

ChartQA 训练来源通过 CSV、标注、图例和原图几何／像素核验入库。密集图表可从已核验的原数据中选择连续类别窗口，保留全表与原 PNG 的来源记录。严格核验后通过入库的饼图为零，饼图配额由程序化合成满足。[ChartQA 作者仓库](https://github.com/vis-nlp/ChartQA) · [带标注官方发布](https://huggingface.co/datasets/ahmed-masry/ChartQA/tree/af8b6f5c08c95085271561c2a3f9d15f2b5a9031)

## 入口

- [第一阶段清单](data/chartqa-cf-pilot/manifest.json) · [全量自动校验](data/chartqa-cf-pilot/automatic_validation.json) · [人工抽检样本](data/chartqa-cf-pilot/manual_review/samples.jsonl)
- [正式版清单](data/chartqa-cf-formal/manifest.json) · [全量自动校验](data/chartqa-cf-formal/automatic_validation.json) · [人工抽检样本](data/chartqa-cf-formal/manual_review/samples.jsonl)
- [Test A 和 Test C 清单](data/chartqa-benchmarks/manifest.json) · [来源库和剔除原因](data/chartqa-source/library/manifest.json)
- [冻结版 chartqa-cf-v1](data/chartqa-cf-v1.release.json) · [全量 SHA-256 清单](data/chartqa-cf-v1.sha256)
- [数据复现、对照实验和训练命令](docs/reproducibility.md)

第一阶段抽检 300 条通过。正式版保存 290 条人工判定，本次改题涉及的 10 条已记录为免复核。GRPO 候选池已纳入冻结版本，训练输入待新 SFT 模型八次采样后筛选生成。
