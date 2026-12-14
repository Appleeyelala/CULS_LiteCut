# Stage B v4 独立审稿报告

审核对象为 `main@cd7d07b24fe0e430d5053a640429dea973111391`。审核基于静态源码、历史数据和只读统计复核。原审核未编译、未运行 GPU 或 ABC、未提交 Slurm 作业。

## 总体判定

| 投稿目标 | 模拟评级 | 决定性理由 |
|---|---|---|
| DAC | 2/5，Weak Reject | 外部基线下的稳定优势、面积代价和 GPU 独立贡献证据不足 |
| ICCAD | 2.5/5，Borderline | 稀疏扇出伴随具有研究价值，归因与外部泛化仍需加强 |
| IEEE TCAD | Major Revision 倾向 | 需要跨工艺验证、代理误差分析、性能分解和完整复现材料 |

建议标题为 **Fanout-Coupled Differentiable AIG Rewriting via Joint Optimization of Conflict-Free Regions**。

核心贡献是固定候选菜单下的跨区域联合优化。每个活跃根提供 no-op 和紧凑 NPN 替换微子图。Path 1 传播到达时间和压摆代理，Path 2 将共享驱动的期望扇出变化通过稀疏 CSR 反馈到候选概率。阈值搜索及重建守卫将优化结果转成可安装的离散方案。活跃重写区域是经冲突筛选的候选集合。锁版流程无需 LiteCut Student 推理。[算法文档](docs/stage_b_gpu.md#L4) · [候选筛选](projects/culs/src/algorithms/rw4b.cu#L2780) · [梯度合成](projects/culs/src/algorithms/rw4b_grad.cu#L524)

与 [DAG-Aware AIG Rewriting](https://people.eecs.berkeley.edu/~alanmi/publications/2006/dac06_rwr.pdf)、[Rethinking AIG Resynthesis in Parallel](https://tefantasy.github.io/docs/dac23_gpu_logic_resyn.pdf)、[GradMap](https://ieeexplore.ieee.org/abstract/document/11240773) 和 [E-morphic](https://personal.hkust-gz.edu.cn/yuzhema/papers/DAC2025-Emorphic.pdf) 的差异，应落在映射前等价替换、跨区域负载依赖和可微联合选择的组合。避免把 GPU 重写、可微 STA 或梯度优化本身写成首创。

## 实验复核

配对百分比为逐电路比值的几何平均。p 值为未校正的双侧配对 Wilcoxon 检验。

| 比较 | Delay GM | W/L/T | p | 面积或 ADP |
|---|---:|---:|---:|---|
| 主表 v4 vs orig | −23.26% | 131/23/5 | <10⁻¹⁸ | Area +5.56%，ADP −18.99% |
| 主表 v4 vs Stage A | −2.23% | 76/80/3 | 0.617 | Area −1.78%，ADP −3.97% |
| 主表 v4 vs resyn2 | −2.89% | 79/79/1 | 0.347 | Area +15.44%，ADP +12.11% |
| 主表 v4 vs dch | −3.18% | 87/70/2 | 0.128 | Area +17.74%，ADP +14.00% |
| 主表 v4 vs resyn2+dch | +1.27% | 78/80/1 | 0.803 | Area +19.36%，ADP +20.87% |
| Step55 Full vs Menu | −6.32% | 94/58/7 | 0.000410 | ADP −6.95% |
| Step55 No-FO vs Menu | −0.72% | 69/80/10 | 0.781 | ADP −1.19% |
| Step55 Full vs No-FO | −5.64% | 93/55/11 | 0.000252 | ADP −5.83% |
| Step55 Full vs Single Slope | −1.98% | 71/69/19 | 0.291 | ADP −2.62% |

[冻结主表](docs/paper_v4_frozen/table1_all159_main.csv#L2) · [归因结果](docs/paper_v4_frozen/README.md#L107)

- **主表**。v4 相对 Stage A 的配对 Delay 中位数为 +0.11%。相对 resyn2 有 98/159 个输入的面积增加超过 10%。v4+dch 相对 Stage A+dch 的 Delay GM 恶化约 1.31%，相对 resyn2+dch 恶化约 0.50%。极端例包括 ethernet 相对原图 −81.81%、vga_lcd 相对原图 +98.44%、des_perf 相对 resyn2 约 10.59 倍。[Step47 原始结果](/data/wushangge/CULS_LiteCut/runs/20261202T061901Z-step47-fast-gpu-cached-24700d1d/output/results.jsonl#L20) · [Step51b 原始结果](/data/wushangge/CULS_LiteCut/runs/20261203T095348Z-step51b-v4-knee-lam1-all161-f060abfa/output/step51_v4_results.jsonl#L83)
- **Step55**。636 个结果均记录 post-map CEC PASS。Full 对 No-FO 在 STD4 为 −9.53%，在其余 61 个输入为 +0.96%（p=0.894）。两个 rank-2 fallback 分别在 ac97_ctrl 和 ethernet，剔除两例后 Full 对 No-FO 仍为 −4.66%（p=0.000439）。[逐电路记录](/data/wushangge/CULS_LiteCut/runs/20261210T102956Z-step55b-v4-strict-attribution-e0ebb358/output/step55_attribution_results.jsonl#L3) · [分套件报告](/data/wushangge/CULS_LiteCut/runs/20261210T102956Z-step55b-v4-strict-attribution-e0ebb358/output/step55_attribution_report.md#L35)
- **Step56**。129 个文件 SHA 中 78 个来自主表，127 个具备共同有效结果。新增且可比较的 49 个输入对 resyn2 为 Delay −0.09%、ADP +15.92%，其中 ISCAS85 的 Delay 为 +12.70%。四个结构桶允许重叠，大规模桶 12 个样本全在高扇出桶，38 个有效样本未落入任何桶。高扇出桶 Delay −0.04%，仅赢 29/66。结构优势仍属探索性观察。[Step56 报告](/data/wushangge/CULS_LiteCut/runs/20261211T053930Z-step56b-multi-dataset-survey-61b2a2a2/output/step56_multi_dataset_report.md#L5) · [分桶逻辑](scripts/step56_multi_dataset_survey.py#L486)
- **MCNC-38**。Full 对 No-FO 为 −5.97%（p=0.0387），对 Menu 为 −6.89%（p=0.123），对 resyn2 为 Delay −3.51%（p=0.576）、ADP +10.48%。五组结果逐字段复用 Step56。至少九个输入与主表同名，包括 apex1、dalu、i10、k2、pair、s298、s38417、spla、vda。功能等价关系有待核验。排除这九例的敏感性分析得到 Full 对 No-FO −6.02%（p=0.136）。建议称为锁版后外部评测及追加归因。[复用逻辑](scripts/step57_mcnc38_zero_leakage_blind.py#L88) · [MCNC 报告](/data/wushangge/CULS_LiteCut/runs/20261211T065523Z-step57-mcnc38-blind-872fc2b6/output/mcnc38_blind_report.md#L18)
- **ITC'99**。28 个输入与主表 SHA 不重叠，锁版前已有 Step48 结果，ACE 还有 b14、b17、b21 等同系列设计。v4 相对 orig 为 −9.03%，resyn2 为 −10.47%，v3 为 −11.70%，v4+dch 为 +2.66%。保留为外部检验。[历史 Step48](/data/wushangge/CULS_LiteCut/runs/20261202T092852Z-step48-pareto-itc99-blind-8afefc68/output/pareto_and_itc99_tables.md#L21) · [ITC 冻结表](docs/paper_v4_frozen/README.md#L55)
- **E-morphic**。共同完成集上 Bare v4 对 E-morphic 为 −21.87%（N=14，12/2/0，p=0.00232），同加 dch 为 −17.39%（N=14，p=0.0327）；SOP+v4 对 SOP+E-morphic 为 −20.59%（N=13，12/0/1，p=0.000488），面积 +0.62%，ADP −20.10%。SOP+v4 对 SOP Baseline 为 −11.21%（N=17）。同时报告 19 个候选输入的覆盖率、E-morphic 超时及 voter 提取失败、SOP 基线 CEC 超时、v4 sqrt 超时。原 SOP 工作目录当前缺失，保存的参考 JSON 支持表格复核。需明确本地配置与论文提取模式、ML 选项和 SOP 流程的对应关系。[共同完成集](scripts/step53_v4_dch_and_sop_sync.py#L251) · [原目录引用](scripts/step53_v4_dch_and_sop_sync.py#L37) · [冻结表](docs/paper_v4_frozen/README.md#L120)

## P0 投稿前必须解决

1. **修正独立性和覆盖率声明。** 主表从 177 条原始记录排除 3 条 hyp 超时记录、4 条 ISCAS89 ABC MAP_ERR 记录，留下 170 条、159 个文件 SHA。忽略 AIGER 尾部元数据后，ACE 和 OpenABC 的 sin、sqrt 分别主体相同，剩 157 个主体。去除此两例后 v4 对 orig 为 −23.31%，Full 对 No-FO 为 −5.73%。进一步按设计家族做敏感性分析，取消 ITC 和 Step57 的零泄漏盲测称谓。[排除清单](scripts/step51_v4_step1_full_eval.py#L34) · [主表去重](scripts/step54_build_v4_paper_bundle.py#L110) · [重复输入记录](/data/wushangge/CULS_LiteCut/runs/20261202T061901Z-step47-fast-gpu-cached-24700d1d/output/results.jsonl#L32)
2. **收窄相对基线优势与面积声明。** 目前的面积项是软惩罚，最终离散评分使用 AND 数，映射面积预算没有硬保证。主表并列报告 Delay、Area、ADP、面积超预算率和尾部退化。增加固定映射面积预算下的公平比较。[离散评分](projects/culs/src/algorithms/rw4b_grad.h#L71) · [重建提交](projects/culs/src/algorithms/rw4b.cu#L3177)
3. **限定机制归因。** No-FO 保留负载前向，仅清零伴随。Menu 用 warm-best 和统一概率，Full 使用概率排序和多阈值，后续轮次的图也随提交变化。Single Slope 同时改变前反向、硬前向和重建守卫。补同首轮菜单、同离散器的单步/多步梯度对照；双斜率收益以探索性结果表述。[No-FO](projects/culs/src/algorithms/rw4b_grad.cu#L1032) · [离散对照](projects/culs/src/algorithms/rw4b_grad.cu#L1501) · [重建模型](projects/culs/src/algorithms/rw4b.cu#L2138)
4. **补锁版梯度检查。** 历史 6/6 对应三个电路、两个温度点，使用 deterministic、面积校准和 λ=2。最差全局 L2 相对误差约 5.56×10⁻⁵。解析侧使用单精度，数值侧用双精度中心差分。默认快速 CUDA 反向路径及锁版 λ=1 仍需直接验证。[历史参数](/data/wushangge/CULS_LiteCut/runs/20261203T090408Z-step50b-v4-aligned-epfl-24885638/src/scripts/step50_v4_epfl_ablation.py#L51) · [历史日志](/data/wushangge/CULS_LiteCut/runs/20261203T080806Z-step50-v4-epfl-ablation-ef4bebc3/logs/slurm_66844.out#L40) · [误差判据](projects/culs/src/algorithms/rw4b_grad.cu#L1307)
5. **独立量化 GPU 加速。** 主表相对 resyn2 核心约 3.07×，合成至 stime 约 1.02×。相对 dch 分别约 8.47× 和 3.30×。MCNC 的 v4 全流程 126.5 秒，resyn2 为 57.8 秒。需要同算法 CPU/GPU 对照及规模、显存、各阶段耗时。当前 cpu_sel_rebuild 计时包含联合求解调用。[求解调用](projects/culs/src/algorithms/rw4b.cu#L3058) · [计时累计](projects/culs/src/algorithms/rw4b.cu#L3222)
6. **补重复性与来源清单。** Step51b 和 Step55 使用不同构建，159 个输入中 38 个输出 AIG 字节不同，27 个映射 Delay 不同。同一 Step51b 中相同 SHA 的 log2 得到 6245.46 和 6407.84 ps。浮点原子累加是可能原因，仍需控制构建和映射环境做同二进制重复。Step55、56、57 的 run.json 仍标记准备状态，Slurm 作业日志实际存在。Step52 仅落盘 summary 和 pairs，无法独立复算 GPU 逐电路配对。[原子累加](projects/culs/src/algorithms/rw4b_grad.cu#L161) · [log2 记录](/data/wushangge/CULS_LiteCut/runs/20261203T095348Z-step51b-v4-knee-lam1-all161-f060abfa/output/step51_v4_results.jsonl#L102) · [Step55 清单](/data/wushangge/CULS_LiteCut/runs/20261210T102956Z-step55b-v4-strict-attribution-e0ebb358/run.json#L5) · [ITC 落盘](scripts/step52_v4_itc99_blind.py#L210)

## P1 方法和评测边界

- **代理失配。** 连续概率先形成期望负载，再经过非线性传播。离散替换后结构哈希、级联死锥、共享及负载会变化。ABC 映射进一步改变匹配、门型、引脚和路径。重建守卫作用于 AIG 代理，容差为 10⁻³×max(1,D₀)，另要求评分改善。建议报告连续、离散、重建和实际映射之间的方向一致率与排序反转率。[微子图混合](projects/culs/src/algorithms/rw4b_grad.cu#L238) · [重建和容差](projects/culs/src/algorithms/rw4b.cu#L3156)
- **工艺泛化和两阶段模型。** F=4、低段权重 0.25 为经验参数。压摆来自负载代理，缺少 cell-specific 驱动、引脚电容、寄生和真实 transition。外层菜单及尖峰守卫采用单斜率，内层和最终代理采用双斜率。逐点负载上界无法保证筛选的候选排名。建议检查候选召回和跨库固定参数表现。[负载公式](projects/culs/src/algorithms/rw4b_grad.cu#L49) · [外层边界](docs/stage_b_gpu.md#L128)
- **统计、分母与比较公平性。** 预先指定首要假设，提供设计家族分层置信区间及多重比较校正。Step56 按方法使用不同有效集，E-morphic 有共同完成集选择风险。报告总库覆盖率、错误类别和完整计时协议。[配对统计](scripts/step57_mcnc38_zero_leakage_blind.py#L66) · [Step56 分母](scripts/step56_multi_dataset_survey.py#L430)
- **贪心对照的潜在弱化。** 删除原 warm-best wire-fold 后，代码可能退到 no-op，剩余正收益候选没有重新排序。需统计触发率并校正对照。top-k=1 保留历史兼容策略，可能跳过重建评分优于 no-op 的检查，K=1/3 比较同时改变提交政策。建议增加经过相同重排和序列化的零编辑对照。[warm-best 重映射](projects/culs/src/algorithms/rw4b.cu#L2848) · [K=1 分支](projects/culs/src/algorithms/rw4b.cu#L3156) · [最终节点重排](projects/culs/src/algorithms/rw4b.cu#L3724)

## P2 实现与文档加固

| 发现 | 定位 |
|---|---|
| 根 README 仍使用 ALL_161、盲测称谓、旧文件名和四份 CSV 说法 | [README](README.md#L7) |
| Step56 要求缓存状态 OK，882 条现有缓存均为 PASS，实际派发 489 个 ABC 子任务 | [缓存判断](scripts/step56_multi_dataset_survey.py#L331) · [日志](/data/wushangge/CULS_LiteCut/runs/20261211T053930Z-step56b-multi-dataset-survey-61b2a2a2/logs/slurm_67268.out#L13) |
| Step56 同 SHA 采用后写覆盖，与主表优先级不同；Step52 未强校验缓存 meta，当前 ABC/Liberty 哈希实际匹配 | [Step56](scripts/step56_multi_dataset_survey.py#L217) · [Step52](scripts/step52_v4_itc99_blind.py#L93) |
| SUMMARY 缺失时部分脚本用 CLI wall 补 core；Step52 的 ABC opt_wall 实为 session core | [Step51](scripts/step51_v4_step1_full_eval.py#L59) · [Step52](scripts/step52_v4_itc99_blind.py#L103) |
| gradCheckPassed 未由上层强制消费；退火前后 Loss 使用不同权重和温度 | [梯度检查状态](projects/culs/src/algorithms/rw4b_grad.cu#L1318) · [退火](projects/culs/src/algorithms/rw4b_grad.cu#L1341) |
| GWMIN 包含全局排序；TNS 使用初始近临界 PO 数归一化；命中数组超过 8 项会静默截断，实际触发尚未证实 | [排序](projects/culs/src/algorithms/rw4b.cu#L2802) · [PO 归一化](projects/culs/src/algorithms/rw4b_grad.cu#L867) · [命中数组](projects/culs/src/algorithms/rw4b.cu#L2635) |

## 源码与落盘闭环

- **功能与数值抽查。** 内部字面量 0 为 TRUE、1 为 FALSE，与 AIGER 的转换、cone truth、strash 及重建翻转一致。双斜率 SoftPlus 和 Sigmoid 导数、PI 负相位、wire-fold、根负载、Softmax Jacobian 和裁剪 Adam 的默认公式自洽。K=3 fallback 接受第一个可行且优于 no-op 的方案。静态抽查未发现已证实破坏锁版功能的缺陷。[读写极性](projects/culs/src/aig_manager.cu#L193) · [真值表](projects/culs/src/algorithms/rw4b.cu#L1784) · [常量折叠](projects/culs/src/algorithms/rw4b.cu#L1905) · [求导](projects/culs/src/algorithms/rw4b_grad.cu#L49) · [离散与提交](projects/culs/src/algorithms/rw4b.cu#L3156)
- **CEC 与终表。** 优化方法的脚本将 ABC 映射后网表 strash、写出，再与原始 AIG 执行 cec -n。orig_map 的 PASS 来自 orig_identity。评测临时产物会清理。Table 1、3、3B 共 60 行和 Table 4 的 14 行复算一致。Table 2 的 8 行与 summary 一致，ABC 缓存可独立复核，GPU 逐电路统计受落盘粒度限制。Step55、57 配对重算一致。没有发现冻结表算术错误的证据。[映射及 CEC](scripts/step47_codex_unified_eval.py#L132) · [制表脚本](scripts/step54_build_v4_paper_bundle.py#L51)
- **计时。** opt_core_s 对 GPU 使用 rw4b 内部整体计时，含 CPU 工作；ABC 使用 session flow time。GPU opt_wall_s 含完整 CLI，e2e_s 累加 GPU CLI 与 ABC session 至 stime，排除 CEC。总和是逐电路累计，和 Slurm 作业 elapsed 的含义不同。仓库参考 ABC 的 Linux 计时使用 CLOCK_MONOTONIC，打印到 0.01 秒。[汇总计时](scripts/step47_codex_unified_eval.py#L422) · [ABC 参考实现](third_party/abc/src/misc/extra/extraUtilUtil.c#L395)

## 论文蓝图

1. **总体表现。** 展示历史 ALL_159、AIGER 主体去重后的 N=157、各套件和原生 EPFL。报告所有尝试输入、完成率、CEC、Delay/Area/ADP、配对分布和三种计时。保留 Stage A、ABC 三个流程及 +dch 对照。
2. **机制消融。** 正文放 Step55 四组，至少并列 ALL、STD4、非 STD4。优先补同菜单单步/多步与代理到映射的排序一致性。双斜率、面积权重与 fallback 作为设计选择和案例。
3. **泛化。** 并列 ITC、MCNC、ISCAS85，保留负向结果及家族重叠说明。后续真正盲测事先冻结设计家族级清单、配置和排除规则。
4. **E-morphic。** 分 Bare N=14、SOP N=13、SOP Baseline N=17，展示直接配对结果与 19 个输入的处理状态。补可复现的预处理和提取配置。
5. **性能。** 同算法 CPU/GPU 逐阶段、显存与规模曲线，另报完整优化及合成至 stime。核心图建议采用共享驱动双区域交互案例、代理与映射排序反转、面积—延迟—耗时权衡。

正文的首要命题应是，跨区域负载伴随能改善固定候选框架下的联合重写选择，并在指定 ABC/ASAP7 流程中取得可测的映射延迟收益。当前收益集中于 STD4，外部套件的异质性、面积权衡以及 GPU 系统收益应在同一叙事中给出。
