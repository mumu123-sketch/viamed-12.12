# 目录与版本关系

当前方法入口是 scripts/viamed_single_recovery_credit_v3_balanced/。viamed_v3_matched_closeout_20261212/ 从相同 SFT 起点补 Terminal 和 Boundary，沿用 v3 患者日程和评价口径。

| 目录 | 用途 |
|---|---|
| viamed_crosscomplaint_evidence_subset_v1 | 可用记录筛选，患者隔离 train、valid、test |
| viamed_multisource_reassessment_v1 | emergency、hospital、ICU 记录和上下文组织 |
| viamed_crosscomplaint_basic_flow_sft_v1 | 基础流程监督，共同 SFT 构建、训练和加载评价 |
| viamed_single_recovery_credit_v3_balanced | 当前动作对、状态选择、训练、队列和回归检查 |
| viamed_v3_matched_closeout_20261212 | 同日程 Terminal、Boundary 训练与评价 |
| viamed_crosscomplaint_state_transition_rl_v1 | 当前调用的组内信用、轨迹和优化器接口 |
| viamed_crosscomplaint_action_policy_v1 | 全动作概率、合格完成和补救评价 |
| viamed_single_recovery_credit_v2_fix1 | 历史 v2，用于解释普通能力与补救能力的取舍 |
| viamed_single_recovery_safety_20261210 | 轨迹安全与结束行为统计 |
| viamed_historical_pair_reproduction_20261210/frozen | 历史实现固定副本，当前导入解析会访问 |
| viamed_v3_gpu1_recovery_v2 | 调度器引用的资源和恢复辅助代码 |
| 其他 graph、pilot、basic_flow_rl 目录 | 当前冻结模块的传递依赖 |
| 2/scripts、2/reproducibility | 复用的提示格式和冻结依赖 |
| configs/frozen | 原输出目录中协议、参数和哈希清单归档 |
| papers | 六页会议稿和二十页长稿，含矢量图和源码 |
| docs/evidence.json、docs/replay.json | 论文使用的非患者级汇总 |

文件名中的旧版本号表示依赖来源。程序通过冻结映射选择实际导入文件。仅复制 v3 的十个文件会遗漏依赖。configs/source_sha256.json 记录导出的服务器源码与配置哈希。

本次只整理目录和补充说明。训练目标、势函数、数据筛选、训练步数和服务器代码保持原状。
