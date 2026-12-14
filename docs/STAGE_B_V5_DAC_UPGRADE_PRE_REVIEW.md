# Stage B V5 升级方案预审意见

**结论为有条件通过。** 建议先实施可观测性改造、数值校验和分项试验，修订实验设计后再冻结 V5。现有方案能推进研究，但其面积保证、早停归因和 GPU 加速三项论证尚不能支撑 DAC 投稿。若以现有证据直接投稿，我仍倾向 **Weak Reject**。这是对证据成熟度的判断，V5 的实际效果尚待测量。

预审对象为工作区 [V5 计划](STAGE_B_V5_DAC_UPGRADE_PLAN.md#L1)，SHA-256 为 `6f2ce3a8f977c359fa7e441fb94c2df57db5184c11c4d776c1a22a84cc2aed27`。源码基线为 `main@cd7d07b24fe0e430d5053a640429dea973111391`。本次只读追踪源码、核对已有 JSONL 和 AIGER 头部，未编译、未运行 GPU 或 ABC、未提交 Slurm 作业。下文数字均来自 V4 或由其推算。有关阈值、消融和验收的建议均未在 V5 上验证。

## 一、对计划末尾五个问题的裁决

| [计划问题](STAGE_B_V5_DAC_UPGRADE_PLAN.md#L113) | 预审意见 | 建议优先落实 |
|---|---|---|
| 1. Core 与 Flow 分开是否足够 | 分层正确，还要控制轮数、外围算子和搜索预算。三个时序轮加一个面积轮已增加工作量。 | 保留三轮时序重写的原始输出，单列加 A4 的结果。Flow 增加相同前后处理、替换中间求解器的对照。 |
| 2. A1 选择固定或动态预算 | 首选相对入口图的统一累计 AND 上限。10% 可做试验点，无法保证映射面积。 | 分开验证结构约束与映射面积约束，按规格报告超限率。暂缓按规模或深度定制阈值。 |
| 3. A2 是否混入 Stage A | 主归因的 Full 和 No-FO 只使用各自概率生成的稀疏提案。允许单列混合版本。 | 先区分候选为空、重建拒绝与无活跃区，再为梯度提案保留独立后备队列。 |
| 4. A3、A4 能否保护时序 | A3 需贯通外层传播。A4 可能使映射后关键路径变差。当前证据无法给出安全的 slack 常数。 | 先固定 2.5 倍作为开发集试验点，逐图配对映射 A4 前后结果，测反向恶化率与尾部。 |
| 5. CPU 对照做到什么程度 | 单线程加优化过的 OpenMP 多线程可形成可信起点。仅将现有 deterministic 路径标为 CPU 会被质疑。 | 对同一问题快照做数值对齐和 1、4、8、16 物理核扩展测试，披露线程绑定、向量化、传输和全流程耗时。 |

**论文主线建议**聚焦共享驱动的扇出伴随能否改善跨区域联合选择，并在可比较的面积和时间预算下转化为映射后收益。同二进制 Full 对 No-FO 的 Delay GM 为 −5.64%（p=0.000252），对 Single Slope 为 −1.98%（p=0.291）。前者支持继续研究 Path 2，后者对特定双斜率拐点的证据较弱。STD4 之外的 61 例，Full 对 No-FO 为 +0.96%（p=0.894）。应同时呈现这一边界。[冻结归因表](paper_v4_frozen/README.md#L107) · [V4 分组复核](../REVIEW_STAGE_B_V4.md#L38)

## 二、对根因诊断的独立复核

### 2.1 面积异常与 AND 数增长的重叠很小

[计划第 11–18 行](STAGE_B_V5_DAC_UPGRADE_PLAN.md#L11) 的面积差距成立。相对原图，V4 和 resyn2 的映射面积 GM 分别为 +5.56% 和 −8.56%，相差 14.12 个百分点，二者之比约为 +15.44%。面积下降的输入分别为 64 和 112 个。七个套件的差距方向一致。**“缺少回收占 60%，暴涨占 40%”缺乏可识别的分解依据。** 同一电路可能同时受候选、共享、映射和回收算子影响。建议删除因果占比，用固定输入的分项干预测贡献。[主表](paper_v4_frozen/table1_all159_main.csv#L2) · [resyn2 展开序列](../scripts/step47_codex_unified_eval.py#L102)

以 159 个输入各自的原图为分母，对 Step51b 最终 AIG 的 AND 数和同次映射面积做交叉统计，严格按大于 10% 计数。

| 相对入口图 | 映射面积增长 ≤10% | 映射面积增长 >10% | 合计 |
|---|---:|---:|---:|
| 最终 AND 增长 ≤10% | 116 | **39** | 155 |
| 最终 AND 增长 >10% | 1 | 3 | 4 |
| 合计 | 117 | 42 | 159 |

42 个超限例中有 **32 个的 AND 数甚至没有增长**。23 个输入的映射面积增长超过 20%。因此，单看终态 AND 上限只能识别 42 例中的 3 例。逐轮守卫可能改变后续搜索轨迹，不能据此推算实施 A1 后必然保留 39 例。

| 输入 | 最终 AND 变化 | 映射面积变化 | 原始行号，依次为 Step47、51b、55b |
|---|---:|---:|---|
| OpenABC/div_orig | +38.61% | +251.82% | 55、54、54 |
| ACE/arbiter | −36.22% | +140.83% | 5、5、5 |
| EPFL/random_control/cavlc | −1.73% | +44.73% | 112、109、102 |

### 2.2 23 个零排名并不能解释对 Stage A 的大部分失利

[计划第 20–31 行](STAGE_B_V5_DAC_UPGRADE_PLAN.md#L20) 将排名零解释成三个激进提案全部被重建拒绝。代码在提案为空和有提案但全部未接受时都能输出零。后者还包括评分未改善，不能一概归为扇出导致的延迟超限。无活跃区又可在求解前退出。Step55 只保存排名序列，无法恢复三个阈值、提案总数或拒绝原因。[空活跃集](../projects/culs/src/algorithms/rw4b.cu#L2869) · [评分与日志分支](../projects/culs/src/algorithms/rw4b.cu#L3177) · [排名提取](../scripts/step55_v4_strict_attribution.py#L41)

| Step51b 与 Step55b Full 对应的排名序列 | 电路数 | 能够确认的事实 |
|---|---:|---|
| `[0]`、`[1,0]`、`[1,1,0]` | 4、10、9 | 末轮没有提交。第 3 轮出现零的 9 例已走到末轮。 |
| `[1,1,1]` | 134 | 三轮均接受第一名。 |
| `[1,1,2]` | 2 | 第三轮使用第二名。 |

145 例进入第三轮，136 例三轮均提交。按 Step51b 对 Step47 Stage A 的映射延迟配对，末轮零排名组为 **9 胜、12 负、2 平**，其余组为 **67 胜、68 负、1 平**。假定 A2 只在原来未提交的轮次改变输出，其余结果固定，即使 23 例全部变为胜出，最多也只有 **90 胜，仍有 68 负**。计划的 95 胜以上目标还依赖其他改动。不能用 Stage A 在个案上的收益估计 A2 的可回收量。[A2 预期](STAGE_B_V5_DAC_UPGRADE_PLAN.md#L60) · [阶段目标](STAGE_B_V5_DAC_UPGRADE_PLAN.md#L105)

### 2.3 结构诊断需要可证伪的对照

按胜负分组再观察门数、扇出和面积，适合产生假设。面积增幅中位数的比值不能量化求解器的“保守程度”。应按输入图预先分层，联合控制规模、最大扇出和设计家族，报告分层效应及区间。对 des_perf、sha256 等先比较单加 balance、单加 refactor 和同时加入的结果。现有跨脚本比较无法定位是哪一步造成改善。[计划第 27–40 行](STAGE_B_V5_DAC_UPGRADE_PLAN.md#L27) · [历史结构桶重叠](../REVIEW_STAGE_B_V4.md#L39)

另需收窄“全场最好”的表述。OpenABC/vga_lcd_orig 上 V4 相对原图延迟约 +98.44%，优于 Stage A 和 resyn2，但 Step47 的 Menu 与 No-FO 历史结果退化更小。这些运行配置也不适合直接归因。[Step47 第 85 行](/data/wushangge/CULS_LiteCut/runs/20261202T061901Z-step47-fast-gpu-cached-24700d1d/output/results.jsonl#L85) · [Step51b 第 83 行](/data/wushangge/CULS_LiteCut/runs/20261203T095348Z-step51b-v4-knee-lam1-all161-f060abfa/output/step51_v4_results.jsonl#L83)

## 三、P0 · 冻结实验前应修订的设计

### P0-1　A1 分开定义结构上限、映射预算和优化目标

1. **结构上限**用固定入口 AND 数 `N₀`，每次提交都检查 `N_new ≤ floor((1+b) × N₀)`。Flow 在 balance 前取入口，后续阶段不重置。三轮各放宽 4% 可累计到约 12.49%。对零门图、超限、非有限值和全部失败明确保留原状态。覆盖 K=1、fallback、rerank 和宏算子。当前 K=1 跳过多提案分支内的实际分数改善检查，需要明确是否统一。[重建循环](../projects/culs/src/algorithms/rw4b.cu#L3156)
2. **离散权重**当前已是 1，锁版 λ=1 时同步权重本身不会产生数值变化。须同时覆盖虚拟排序和重建评分，记录被 Top-K 截掉的可行项。若开启技术面积校准，连续面积量与离散 AND 量仍有差异。[数据结构与评分](../projects/culs/src/algorithms/rw4b_grad.h#L47) · [提案截断](../projects/culs/src/algorithms/rw4b_grad.cu#L1444) · [实际评分](../projects/culs/src/algorithms/rw4b.cu#L3177)
3. **映射预算**以同库同脚本的原图面积为分母，预定上限并对所有方法统一执行。单次输出表报告全体超限率、P95、最大退化和可行交集上的延迟。若主张硬约束，增加独立的映射后验收流程，向各法提供相同试探次数、相同原图回退，计入所有试映射和失败成本。超时、CEC 失败与超预算分列，不能通过回退掩盖失败。[计划 A1](STAGE_B_V5_DAC_UPGRADE_PLAN.md#L55) · [映射口径](../scripts/step47_codex_unified_eval.py#L132)

### P0-2　A2 保留原有成功路径，单独测量后备策略

现有阈值表已包含 0.92、0.96、0.985。相同选择会去重，空选择会跳过。现有 `--stageA-fallback` 取 Stage B 菜单上的 warm-best，以统一概率过守卫，再与梯度提案共用 Top-K。它可能挤出原有提案，和独立运行 Stage A 也有区别。[阈值与去重](../projects/culs/src/algorithms/rw4b_grad.cu#L1441) · [硬选择](../projects/culs/src/algorithms/rw4b_grad.cu#L1501) · [启发式入口](../projects/culs/src/algorithms/rw4b_grad.cu#L1533)

建议保留原 Top-3 排序与首个合格即接受的语义。仅主队列失败后才尝试独立保留的非空、过守卫且去重的高阈值方案。高阈值与低风险之间没有必然关系，0.995 也可能生成空集。无可行项时允许 no-op。逐轮记录活跃数、阈值、筛选前后编辑数、唯一提案数、拒绝原因、实际重建次数与时间。将局部 Top-25% 和 warm-best 各自作为混合策略单列，并给纯梯度组相同的最大重建次数。比较两组主队列成功案例的选择哈希，验证回退未提前介入。[接受顺序](../projects/culs/src/algorithms/rw4b.cu#L3185)

### P0-3　A3 必须贯通负载计算，同时隔离 warm-best 修复

只修改菜单和 `guardCb` 仍会留下旧的基准到达时间、压摆和裕量。以重建中使用的硬负载 `L(f)=w·max(f−1,0)+(1−w)·max(f−F,0)` 为参照，逐项核对 PI 负相计数、普通节点、微子图内部与复用节点、PO、required、敏感度、压摆耦合、深度和温度。连续路径仍保留平滑近似，需明确其与硬模型的区别。[外层传播](../projects/culs/src/algorithms/rw4b.cu#L149) · [反向压摆](../projects/culs/src/algorithms/rw4b.cu#L280) · [重建硬模型](../projects/culs/src/algorithms/rw4b.cu#L2138) · [温度与反传](../projects/culs/src/algorithms/rw4b.cu#L2334) · [确定性分支](../projects/culs/src/algorithms/rw4b.cu#L2416)

扇出计数保留整数，负载差 `leafDl`、`dl`、`dlU` 和守卫内增量使用浮点。F=4、w=0.25 时，1→2 的差为 0.25，3→5 的差为 1.25。要覆盖反向减少、正负 PI、跨拐点累积、共享驱动和 w=1 退化回归。另测 wire-fold 删除首选后的次优正收益、并列与无正收益。修复直接影响 Menu 和启发式后备，须独立开关。[整数负载差](../projects/culs/src/algorithms/rw4b.cu#L1439) · [复用节点](../projects/culs/src/algorithms/rw4b.cu#L1524) · [扇出守卫](../projects/culs/src/algorithms/rw4b.cu#L3004) · [warm-best 重排](../projects/culs/src/algorithms/rw4b.cu#L2853)

### P0-4　A4 与 Flow 只能承诺通过指定的代理检查

**A4** 在第三轮实际提交后的图上重算裕量与温度，写清 `tau0` 的取值时刻。对所有受影响的共享驱动累计检查扇出变化，并在重建后确认总 AND 严格下降。2.5 倍温度和相对容差 10⁻⁴ 仅作开发设置。即使代理延迟完全相同，结构哈希、超门匹配、引脚选择与再汇合路径都可能改变实际关键路径。报告 A4 前后的映射面积收益、延迟恶化比例、P95、最坏例及耗时，另加普通第四轮对照。撤下“零损失”和“削掉 4–8 pp”的保证。[计划 A4](STAGE_B_V5_DAC_UPGRADE_PLAN.md#L71) · [当前温度](../projects/culs/src/algorithms/rw4b.cu#L2339)

**Flow** 需要显式规定前后操作和回滚。旧 `conditionalBalanceV3` 采用结构统计，已有宏模式还可能后置 balance 或先评选多种预处理。逐步记录实际算子、K、是否回退及耗时。建议称为“GPU 加速的混合综合流程”，披露主机建图、守卫、重建和 ABC 映射。[结构判据](../projects/culs/src/algorithms/rw4b.cu#L1967) · [多种预处理](../projects/culs/src/algorithms/rw4b.cu#L2058) · [前置调用](../projects/culs/src/algorithms/rw4b.cu#L2203) · [后置调用](../projects/culs/src/algorithms/rw4b.cu#L3728)

**特别注意 `refactor -z`。** 本地命令默认 MFFC、K=12，`-z` 设置 `fUseZeros`。在当前 MFFC 文件中该参数只出现于函数签名，节点计数以超过上限为拒绝条件，传入上限为 `nSaved`，层数上限为 10⁹。由此无法推出严格省门或延迟不增。若 B 的目标是省门，提交前显式检查全图净 AND 减少、统一代理容差和累计预算，另记实际映射退化。[命令入口](../projects/culs/src/command_manager.cpp#L212) · [调用与溢出处理](../projects/culs/src/algorithms/refactor.cu#L1320) · [计数条件](../projects/culs/src/algorithms/refactor_mffc.cu#L211) · [传入上限](../projects/culs/src/algorithms/refactor_mffc.cu#L259) · [MFFC 接口](../projects/culs/src/algorithms/refactor_mffc.cu#L699)

## 四、P1 · 系统、数值及泛化证据

### C1　将求解器加速和整条流程收益分开测

- **同算法基线。** 现有 deterministic 路径仍用 CUDA 做前向、扇出梯度和 Adam 更新。双精度差分参考适合校验。建议给 CPU 与 GPU 相同的冻结图、菜单、微子图、CSR、初始 logits、温度、步数、PO 归一化与精度约定。先比较目标值、梯度、选择和重建结果，再测试速度。CPU 若只实现梯度循环，加速比只覆盖这一段。[GPU 前向](../projects/culs/src/algorithms/rw4b_grad.cu#L853) · [扇出与 Adam](../projects/culs/src/algorithms/rw4b_grad.cu#L1032) · [差分参考](../projects/culs/src/algorithms/rw4b_grad.cu#L1116)
- **优化程度。** 使用发布构建、适配目标处理器的向量化、连续内存、复用缓冲区和分层并行。共享驱动归约可用线程局部累加或反向索引，避免人为串行热点。按实际分配物理核数测扩展曲线，公布处理器、编译选项、线程绑定、NUMA、峰值内存与显存。分层报告门数、活跃区域数、CSR 非零项和图深，保留 GPU 较慢的小图及交叉点。CPU 版避免每轮往返 GPU。
- **时间边界。** 目前选择与重建计时包住了联合求解，单独打印内部耗时后直接相加会重复。划分菜单、构建及传输、梯度、离散搜索、重建、宏算子并保留独立总墙钟。用同步边界核验，注明重叠时间。报告优化核心、完整优化命令、从统一入口到 stime 的墙钟以及另计的 CEC。V4 主表相对 resyn2 的核心耗时比约 3.07×，至 stime 仅约 1.02×，旧口径还混用了进程墙钟和 ABC 会话计时。[联合求解](../projects/culs/src/algorithms/rw4b.cu#L3058) · [计时累计](../projects/culs/src/algorithms/rw4b.cu#L3222) · [历史定义](../scripts/step47_codex_unified_eval.py#L22) · [冻结数值](paper_v4_frozen/table1_all159_main.csv#L2)

### C2　校验失败要能阻断汇总

在实测发布参数和快速路径上检查至少两个温度点，固定数值差分与解析侧的归一化量。覆盖共享驱动、负相 PI、wire-fold、拐点附近和小梯度，保存相对 L2、最大绝对误差、采样数和最坏坐标。No-FO 人为阻断扇出反传，做该组的差分时应冻结对应负载依赖。当前判据若没有测试分量，两个平方和可能都为零。建议要求每个温度点有效样本数大于零、结果有限且达标，沿求解器、CLI 和评测脚本传递失败，缺日志同样标为未通过。[阻断分支](../projects/culs/src/algorithms/rw4b_grad.cu#L1032) · [检查与返回字段](../projects/culs/src/algorithms/rw4b_grad.cu#L1307)

同二进制至少五次重复作为初筛，快路径与 deterministic 分别实测。固定输入、硬件和映射环境，交错方法顺序，记录输出哈希、排名、Delay、Area、运行时间及波动。主分析先按电路聚合，重复次数不增加电路样本量。对第二库冻结全部超参数，尽量使用同一份输出 AIG 分别映射。至少包含 Full、No-FO、Single Slope、Stage A 与 resyn2，分开回答 Path 2 收益是否保持、双斜率是否更优。只测 Full 无法区分这两个问题。[计划 C2](STAGE_B_V5_DAC_UPGRADE_PLAN.md#L93) · [历史重复性问题](../REVIEW_STAGE_B_V4.md#L51)

### C3　按 V5 开发时已经接触的数据界定外部性

保留 159 个文件 SHA 作为 V4 可比口径，并列 157 个 AIGER 主体去重结果和按家族聚合的敏感性分析。STD4 与 EPFL 合并时按实际清单重新去重。ITC’99 在 V4 冻结前已有结果，MCNC-38 的结果已用于本次 V5 设计。两者均可作历史外部检验，不能称为 V5 未见盲测。若需要前瞻验证，应在查看新结果前锁定未用于开发的家族、排除规则、二进制和参数。[主表去重](../scripts/step54_build_v4_paper_bundle.py#L110) · [外部集历史](../REVIEW_STAGE_B_V4.md#L40) · [MCNC 复用](../scripts/step57_mcnc38_zero_leakage_blind.py#L88)

## 五、建议替换原计划的验证顺序与论文主表

[计划的阶段 1](STAGE_B_V5_DAC_UPGRADE_PLAN.md#L105) 同时打开 A1–A4，只能检验整体变化。先做低成本、可定位的配对试验，再决定保留哪些机制。下面是建议的最小对照，开发试验和冻结评测分别留档。

| 阶段 | 配对设计 | 能回答的问题 |
|---|---|---|
| 0. 可复现性 | 新二进制关闭全部新增项，核对 V4 配置、首轮菜单、结果分布、计时和 post-map CEC | 实现迁移或测量变化是否已改变基线 |
| 1. Core 三轮 | 单开 A1、A2、A3 负载和 warm-best 修复，另测 A1×A2。组合后逐项移除 | 预算是否使可行提案被截断，回退实际救回多少，菜单变化贡献多少 |
| 2. 机制主表 | Full、No-FO、Single Slope、Menu、Stage A、明确脚本与轮次的 ABC rewrite。首轮另固定菜单和离散器，比较更新一步与多步 | 分离 Path 2、拐点、局部选择与联合优化。后续轮次允许图分化并披露 |
| 3. A4 | 在同一三轮输出上比较停止、普通第四轮、A4。对 Menu 和 Stage A 同加 A4 | 额外预算、面积回收策略及其与主求解器的交互 |
| 4. Flow | 固定 Core，做有无 balance × 有无 refactor 四组。相同外围下替换为 Menu、No-FO 或 Stage A。外部列 resyn2、dch、resyn2+dch | 各外围操作的贡献，以及梯度收益在多算子中是否保持 |
| 5. 系统与外部 | 配对 CPU/GPU、同二进制重复、第二库和预留家族。历史 ITC 与 MCNC 另列 | 加速覆盖范围、结果稳定性及迁移边界 |

**主要终点**建议预先指定三轮 Full 对 No-FO 的映射延迟，以及统一映射面积预算下 Flow 对 resyn2 的延迟。各表并列面积、ADP、可行率、CEC 覆盖、W/L/T、尾部及时间。按逐电路配对 log 比值求 GM，报告按设计家族聚类重采样的 95% 区间，配对 Wilcoxon 作为补充，多重比较采用 Holm 校正。预先说明平局精度、超时与缺测处理。所有优化输出须有映射后等价性记录，完整分母与有效配对数同时展示。不能把胜数阈值直接换算为显著性。

**目标的算术校核。** 在相同配对集上，ADP 几何平均比等于 Delay 与 Area 两个几何平均比的乘积。若延迟保持 −23.26%，面积刚好回到原图，ADP 仍为 −23.26%。达到 −24% 要求面积至少降约 0.96%。即使达到 −24%，仍落后于历史 resyn2 的 −27.74%。建议把这些数作为研发目标，论文按实际差值和区间措辞。[计划目标](STAGE_B_V5_DAC_UPGRADE_PLAN.md#L107) · [冻结主表](paper_v4_frozen/table1_all159_main.csv#L2)

## 六、P2 · 实施和复核细节

- Step56 读取缓存时检查状态 OK 和 CEC PASS。修复时按缓存生产端的实际模式分别校验执行状态与等价性，禁止将缺失 CEC 填成通过。缓存键纳入输入、工具、库、脚本和参数哈希，新计时与重复性测量不得复用历史时间。清单保存实际完成状态、版本与失败原因。[缓存入口](../scripts/step56_multi_dataset_survey.py#L336) · [Step55 缺计时摘要时的回退](../scripts/step55_v4_strict_attribution.py#L68)
- 原计划 15、15、20 分钟仅可作为排期估算。历史 Job 67227 的 Full GPU 阶段约 90.5 秒，636 个映射及 CEC 任务在 32 个 worker 下约 376.7 秒。增加 CPU 版、跨库、重复和试映射后，应先抽样估算长尾再定资源。将 README 同步放在冻结清单核对之后。[历史作业日志](/data/wushangge/CULS_LiteCut/runs/20261210T102956Z-step55b-v4-strict-attribution-e0ebb358/logs/slurm_67227.out#L17) · [原排期](STAGE_B_V5_DAC_UPGRADE_PLAN.md#L106)

### 本次复核的数据索引

以 Step55b 的 159 个 cid 为索引，对齐下列记录。AND 数取 AIGER 头部第六个字段 A，输入来自 Step55b 的 aig，输出来自 Step51b 的 out_aig。映射面积、延迟和 Stage A 胜负只使用 Step51b 与 Step47。两次 Full 的排名序列逐例相同，映射数值仍各属原运行，未交叉替代。

| 来源 | 用途 |
|---|---|
| [Step47 · results.jsonl](/data/wushangge/CULS_LiteCut/runs/20261202T061901Z-step47-fast-gpu-cached-24700d1d/output/results.jsonl#L1) | orig_map、stageA_fixed、abc_resyn2 |
| [Step51b · step51_v4_results.jsonl](/data/wushangge/CULS_LiteCut/runs/20261203T095348Z-step51b-v4-knee-lam1-all161-f060abfa/output/step51_v4_results.jsonl#L1) | 冻结主表的 area、delay_ps、ranks、out_aig |
| [Step55b · step55_attribution_results.jsonl](/data/wushangge/CULS_LiteCut/runs/20261210T102956Z-step55b-v4-strict-attribution-e0ebb358/output/step55_attribution_results.jsonl#L1) | 规范输入清单、aig、v4_full.rebuild_ranks |

**最终建议**先做拒绝原因记录、A3 一致性校验与同预算对照。若在公平的面积约束下仍能复现 Path 2 的增益，就有扎实的机制主线。若优势主要来自 A4 或外围算子，应把该收益归到流程层。若只有求解阶段获得加速，论文应明确给出这一阶段在全流程中的占比。
