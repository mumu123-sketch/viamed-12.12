# 复现说明

服务器 Python 文件保持原字节，包括行尾格式。configs/source_sha256.json 用于确认完整复制。

| 操作 | 所需材料 |
|---|---|
| 源码与动作对数学检查 | Python 标准库和仓库本身 |
| 重建论文 | LaTeX、参考文献和随包矢量图，TeX Live 或 Tectonic |
| 完整 SFT、RL 和模型重新推理 | 授权数据、冻结划分和状态日程、Qwen3-4B、GPU、原环境和发布清单 |

源码检查不生成医学任务分数。论文 analysis/replay.py 重放的是保存动作，重新推理还需要权重。完整训练与固定权重新评价应分别记录。

## 数据与共同起点

患者隔离划分为训练 956 人、SFT 验证 95 人、开发 300 人、封存 300 人。来源为 emergency、hospital、ICU。每位患者有相同项目、单位和标本的两个连续检验。筛选代码检查参考界限、结果到达顺序和独立生命体征证据。

共同 SFT 从 Qwen3-4B 重新训练，10,844 条去重基础流程样本，一轮 1,356 次更新。有效 batch 8，学习率 2e-5，种子 20261012，最终 checkpoint-0001356 是各 RL 起点。

当前 RL 单种子 20261091、128 次更新、每起点采样 8 条、最多 24 个新增动作、学习率 1e-6、KL 0.02、动作对权重 0.1。各组共同使用 v3 日程、状态、参考分布和评价清单。额外查询和反向计算不同，更新数匹配不表示计算量匹配。

## 路径与私有制品

原根目录为 /home/liuyuli/code-ty/6，Python 环境为 /home/liuyuli/miniconda3/envs/qwen_sft/bin/python。源码包含这些原路径和原 Hugging Face 缓存地址。在隔离环境还原路径，或建立新的迁移配置版本。改动源码后原发布清单哈希检查会失败，需要重新冻结迁移版本。应保留原版和移植版的区别。

configs/frozen 保存发布时配置。原运行代码从 outputs 路径读取相应文件。完整环境还需要本地 schedule、states、task_manifest、reference、数据 receipt 和 historical source manifest 引用的配置。这些文件可能含患者关联信息，因此不分发。原件和制品哈希用于授权环境内复现。

数据构建到训练的依赖顺序如下。

1. viamed_multisource_reassessment_v1 提取源记录。
2. viamed_crosscomplaint_evidence_subset_v1 生成隔离子集。
3. viamed_crosscomplaint_basic_flow_sft_v1/build_basic.py 创建基础流程样本。
4. 同目录 train.py 训练共同 SFT。
5. viamed_single_recovery_credit_v3_balanced/prepare.py 准备 v3，controller.py 调度训练和评价。
6. viamed_v3_matched_closeout_20261212 准备同日程 Terminal、Boundary。

prepare.py 含保护已存在制品的检查，不应在正在运行的原目录重复执行。上述顺序说明依赖关系，本次上传没有运行这些程序。

## 论文与图表

在 papers/conference 或 papers/long 运行 tectonic main.tex，或 latexmk -pdf main.tex。会议稿采用 SPS v1.1 类文件，来源见同目录 TEMPLATE.txt。

安装 Matplotlib 后，运行 python papers/conference/figures.py 可重建三张图。在长稿目录运行 python analysis/figures.py 和 python analysis/draw_training.py 可重建五张图。绘图只使用随包汇总。
