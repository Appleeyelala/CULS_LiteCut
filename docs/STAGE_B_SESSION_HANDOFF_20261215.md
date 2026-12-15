# Stage B 对话交接 · 2026-12-15

**当前进度**　仓库 `/home/wushangge/CULS_LiteCut`，交接时为 `main@2da6414f`。V5 终审已结束，V6 Phase 0 已有诊断报告。用户近期不准备投稿，希望继续提升跨区域梯度联合选择的真实映射收益和 GPU 效率。

**建议接手点**　先核查 Step61 对默认提案、采样最优和排序命中的定义，再决定如何在现有四候选菜单上改进映射感知评分。现有诊断已覆盖四项探索，可从已有数据接续。以下 V5 数字来自上一轮对话的独立复算，V6 数字引自新增报告。本次交接核对了版本、脚本与文件入口，V6 逐提案结果仍待独立复核。

## 1. 阅读顺序与研究口径

1. 先读 [仓库规则](../AGENTS.md)、[README](../README.md)、[历史工作](WORK_HISTORY.md)、[已知局限](KNOWN_LIMITATIONS.md)。[项目地图](PROJECT_MAP.md) 提供代码位置。
2. 接着读 [V6 Phase 0 诊断报告](STAGE_B_V6_PHASE0_DIAGNOSTIC_REPORT.md) 和 [V6 路线图](STAGE_B_V6_RESEARCH_ROADMAP.md)。路线图中的指标是研发目标。
3. 需要追溯审稿依据时，查 [V4 独立审稿](../REVIEW_STAGE_B_V4.md)、[V5 预审](STAGE_B_V5_DAC_UPGRADE_PRE_REVIEW.md)、[V5 汇总](STAGE_B_V5_RESULTS_SUMMARY.md) 和 [V5 终审清单](STAGE_B_V5_FINAL_AUDIT_CHECKLIST.md)。清单记录项目自评，上一轮对话中的独立终审保留意见见第 3 节。

Stage B 在冲突筛选后的重写区域内联合选择等价替换。Path 1 传播到达时间和压摆，Path 2 通过稀疏 CSR 将共享驱动的扇出影响反馈到候选概率。多阈值硬选择和结构重建后检查 AIG 代理。最终按 ABC + ASAP7 的 `map; topo; stime -p` 全局关键延迟、映射面积、ADP、运行时间和映射后 `cec -n` 评价。固定 MIO 到达时间、PI/PO 对延迟、mapper 初始到达时间各有独立口径。

## 2. V6 Phase 0 已获得的线索

Job 67654 使用 Step61f，报告标注脚本基线 `6c5c4e32`，二进制来自 Step61b。DIAG24 从历史 159 例抽取，属于开发面板。报告记录提案映射 CEC 552/552、菜单容量实验 72/72。

| 问题 | 报告结果 | 下一步如何使用 |
|---|---|---|
| 排序误差集中在哪里 | 虚拟延迟与重建延迟的 Spearman 中位数为 0.9974（22 例有效），重建与映射延迟为 0.2586（21 例有效），AND 变化与映射面积变化为 0.2355 | 优先检查重建后评分能否预测映射结果。复核时保留各自有效分母。 |
| 现有菜单还有多少选择空间 | 首轮相对 noop，Full 延迟 −14.94%、面积 +11.72%。采样池映射最快方案延迟 −22.32%。限制映射面积增长 ≤5% 后，采样最优延迟 −14.58%、面积 −0.72% | 这些方案用已知映射结果事后选出。先测可部署评分能恢复多少收益，记录额外成本。 |
| 扩大菜单的表现 | 三轮 K=4、8、16 延迟 GM 依次为 −30.06%、−26.31%、−22.46%。梯度累计时间从 8.06 s 增至 35.66 s | 固定 K=4 作实验起点。K=8、16 对 K=4 的 p 为 0.663、0.178，样本尚不足以确认退化机制。 |
| 同快照数值与性能 | 四张图首轮 GPU 对单线程 CPU 的报告加速为 5.16–33.92×。mem_ctrl 最终概率最大差 0.02385，tinyRocket 的 loss 差约 0.053 | 核对初始梯度、末步概率与目标各项。Step60 的多轮累计耗时与 Step61 首轮计时要分别报告。 |

**复核 Step61 时优先看三处。** [诊断脚本](../scripts/step61_v6_phase0_diagnostics.py) 第 493–514 行按 `is_default_rank1` 选 Full，缺项回退 noop，采样池排除 No-FO。需对照重建守卫后的实际提交，核实 rank 1 与最终输出的一致性。第 547–582 行按 AIG SHA 去重，用综合分排序检索映射延迟最低者，Top-1 和 Top-3 分别为 2/24 和 4/24。建议增加同目标排序和并列最优敏感性。第 589–599 行的 39/331 与 18/19 分别以代理接受、拒绝为分母，描述时应直接写出条件和退化或改善阈值。

## 3. V5 独立终审中需要保留的结论

基线为 `a0fe936d`。推荐主配置取 Step59 的 `flow_core_only`，在 V4 锁版参数上增加 `--grad-high-theta-backup --fix-warm-best`。A1、全外层双斜率、A4 和宏算子各有独立实验。

| 方法 | 完成并通过 CEC | Delay GM | Area GM | ADP GM |
|---|---:|---:|---:|---:|
| V5-Core | 159/159 | −23.23% | +5.58% | −18.95% |
| Balance + Core | 159/159 | −23.38% | +6.12% | −18.69% |
| ABC resyn2 | 159/159 | −20.98% | −8.56% | −27.74% |
| ABC resyn2+dch | 159/159 | −24.22% | −11.56% | −32.98% |

以上相对原图，使用 159 个唯一文件 SHA。去除 ACE 与 OpenABC 的 sin、sqrt 主体重复后，157 例的 Core 延迟为 −23.28%。若恢复投稿，建议主表采用 Core 全覆盖结果，完整 Flow 用于扩展分析。上轮模拟评级为 DAC 2.5/5、ICCAD 3/5、TCAD Major Revision。

- **机制归因。** Flow Full 对 No-FO 在七组公共 133 例上为 −4.86%（p=0.00292），双方完成 152 例上为 −4.97%（p=0.00243）。Full 对 resyn2 在 133 例上为 −4.59%（p=0.0366），双方完成 154 例上为 −4.07%（p=0.0604），后者 ADP 恶化 10.37%。均为未校正的双侧配对 Wilcoxon。
- **消融。** A1 满足最终 AND 数上限，仍有 39/159 例映射面积增长超过 10%。A2 实际后备提交仅 3 例，延迟 GM 相对 V4 恶化 5.93%。另 156 例也有输出漂移。warm-best 的直接消费路径是 Menu 或 Stage A fallback。应使用真正触发机制的对照和配对重复。
- **可靠性和计时。** Step59 七组共有 28 次缺少输出，均涉及 Refactor。Job 67605 的汇总异常与算子失败需分别追查。检查 V5 的 `refactor.cu` 第 1321、1353 行连续返回 −2 的处理。Job 67606 复用 AIG 时将优化时间填零、宏算子接受标志填 false，无法据此恢复完整优化耗时和接受率。
- **数值与跨库。** Step58 的 GPU 梯度检查 12/12 通过，最坏相对 L2 为 6.014×10⁻⁵。三组小样本 CPU/GPU 输出逐字节一致，Step60 扩展面板中 5/12 个设计存在 SHA 差异。V5 CPU/GPU 梯度累加精度、损失报告和计时起点有差异，当前实现需重新对照。Nangate45 使用 V4 参数，155 条输入只有 146 个唯一 SHA。Step60 仅保存汇总，缺逐次映射及跨库 JSONL，无法独立复算其配对 p 值。

## 4. 文件与数据入口

源码位于 [rw4b.cu](../projects/culs/src/algorithms/rw4b.cu)、[rw4b_grad.cu](../projects/culs/src/algorithms/rw4b_grad.cu) 及对应头文件，CLI 位于 [command_manager.cpp](../projects/culs/src/command_manager.cpp)。V6 已改动这些文件，引用 V5 行号时按历史提交查看。

数据根目录为 `/data/wushangge/CULS_LiteCut/runs/`。下列路径相对于该目录。

| 用途 | 位置 |
|---|---|
| 原图、Stage A 和 ABC 基线 | `20261202T061901Z-step47-fast-gpu-cached-24700d1d/output/results.jsonl` |
| V5 消融及梯度检查，67598 | `20261214T054246Z-step58b-v5-phase0-phase1-c0460588/output/` |
| Flow 原始 AIG 和错误日志，67605 | `20261214T061255Z-step59-v5-flow-2x2-656f2b1a/` |
| Flow 重新映射，67606 | `20261214T063542Z-step59b-v5-flow-map-0fceffec/output/step59_flow_results.jsonl` |
| CPU/GPU、重复性与 Nangate45，67573 | `20261214T051939Z-step60-v5-phase3-2acb15c0/output/step60_phase3_summary.json` |
| V6 诊断二进制 | `20261214T084155Z-step61b-v6-phase0-diag-3de96a16/build/gpuls` |
| V6 诊断，67654 | `20261214T091300Z-step61f-v6-phase0-diag-148a8831/output/v6_phase0_diagnostic_summary.json`，同目录有报告及 `work/` |

实际跨库脚本为 [step60_v5_sys_repeat_crosslib.py](../scripts/step60_v5_sys_repeat_crosslib.py)。核对原始数据时以实际脚本输出和作业日志为准，历史部分 run.json 状态滞后。

## 5. 下一轮可直接使用的任务说明

> 请先只读核查 V6 Phase 0 的 Step61 脚本、Job 67654 汇总和现存逐提案数据。确认默认输出选择、候选去重、面积预算、排序目标和 CPU/GPU 计时范围，列出可复算结果与缺失字段。结合诊断设计一个固定 K=4、固定首轮快照的映射感知评分实验，用同一批候选比较现有评分、延迟评分和面积约束下的选择。给出最小代码改动位置及验收方法，等明确授权后再启动实验。

上段是建议的后续任务。历史审稿按只读范围开展。本次仅新增交接文档。后续计算按仓库规则使用 slurm-data-workflow、已提交源码快照和 /data 工作目录，提交前核查资源与现有作业。保留原始证据，新增结果写入独立运行目录。
