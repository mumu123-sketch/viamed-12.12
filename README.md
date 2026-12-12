# ViaMed

医疗证据复核中的可达性引导动作信用与强化学习。2026 年 12 月 12 日代码快照。

研究主线为患者条件化可达性、动作级信用和策略学习。模型处理按时间到达的检验、生命体征及检查采集信息，学习复核、修订判断、更新计划和合格结束。评价关闭推理控制器，对同一组 22 个动作打分并选择。

## 代码入口

| 内容 | 文件 |
|---|---|
| ViaMed v3 动作对与信用 | [recovery_credit.py](scripts/viamed_single_recovery_credit_v3_balanced/recovery_credit.py) |
| ViaMed 训练 | [train_recovery.py](scripts/viamed_single_recovery_credit_v3_balanced/train_recovery.py)、[runtime.py](scripts/viamed_single_recovery_credit_v3_balanced/runtime.py) |
| 共享环境与动作 | [env.py](scripts/viamed_crosscomplaint_original_recipe_v1/env.py) |
| 同起点 Terminal / Boundary | [run.py](scripts/viamed_v3_matched_closeout_20261212/run.py) |
| 全候选动作评价 | [action_policy.py](scripts/viamed_crosscomplaint_action_policy_v1/action_policy.py)、[evaluate.py](scripts/viamed_crosscomplaint_action_policy_v1/evaluate.py) |
| 基础流程 SFT | [build_basic.py](scripts/viamed_crosscomplaint_basic_flow_sft_v1/build_basic.py)、[train.py](scripts/viamed_crosscomplaint_basic_flow_sft_v1/train.py) |
| 数据筛选与划分 | [build_subset.py](scripts/viamed_crosscomplaint_evidence_subset_v1/build_subset.py) |
| 原始记录构建 | [build.py](scripts/viamed_multisource_reassessment_v1/build.py) |
| 共同实验条件 | [PROTOCOL.md](configs/frozen/viamed_v3_matched_closeout_20261212/PROTOCOL.md) |
| 运行依赖与复现边界 | [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) |
| 目录与版本关系 | [CODE_MAP.md](docs/CODE_MAP.md) |
| 六页会议论文 | [PDF](papers/conference/main.pdf)、[LaTeX](papers/conference/main.tex) |
| 二十页研究长稿 | [PDF](papers/long/main.pdf)、[LaTeX](papers/long/main.tex) |

## 已保存的开发集结果

| 模型版本 | 普通完成，300 次 | 单项补救，900 次 |
|---|---:|---:|
| 共同 SFT | 213（71.0%） | 0（0.0%） |
| 历史 Boundary | 242（80.7%） | 32（3.6%） |
| 历史 ViaMed | 253（84.3%） | 31（3.4%） |
| ViaMed v2 | 231（77.0%） | 455（50.6%） |
| ViaMed v3 | 292（97.3%） | 245（27.2%） |

单项补救是同一批 300 位开发患者的 900 次尝试。v3 成功包括计划纠错 221 次、遗漏复核补全 24 次和判断纠错 0 次。历史对照的训练日程与当前匹配对照存在差异。此快照的论文尚未包含同日程 128 步 Terminal、Boundary 完整评价。这里报告单种子开发集任务结果，封存测试未用于这些结果。

## 快速检查

在仓库根目录运行 python tools/check_snapshot.py，只需 Python 标准库。它检查来源哈希、语法、冻结导入文件和动作对梯度关系。

参考环境为 Python 3.10.18、PyTorch 2.4.0+cu121、Transformers 4.57.0。完整版本见 [environment.json](configs/environment.json)。图表生成另外需要 Matplotlib。

源码保持服务器的原始目录和字节，包含当前实现调用的历史模块及其冻结副本。机器相关路径仍指向原实验根目录，迁移要求见复现说明。

本仓库包括源码、冻结配置、来源哈希、汇总结果和论文。原始数据、患者划分清单、逐例轨迹、参考状态文件、权重、优化器状态、缓存和访问凭据不在仓库内。完整模型实验需要有权限的原始数据和本地保存的实验制品。

