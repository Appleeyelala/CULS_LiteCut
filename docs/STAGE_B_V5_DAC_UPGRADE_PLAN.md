# Stage B v5（冲刺 DAC Accept）诊断报告与算法升级方案设计

> **文档目的**：基于独立审稿报告 [REVIEW_STAGE_B_V4.md](../REVIEW_STAGE_B_V4.md) 指出的核心瓶颈，先通过只读落盘数据（Jobs `66750` / `66881` / `67227` / `67268`）定位定量根因，再提出模块化、可严格消融的 **Stage B v5 算法与系统升级方案**。本文档在动代码之前提交 Codex 预审，确认无方法论漏洞与公平性隐患后再实施。

---

## 一、数据驱动根因诊断（基于 `ALL_159_UNIQUE` 逐电路落盘数据）

独立审稿确认了 `v4_knee_lam1` 的代码闭环、100% 映射后 `cec -n` 与 **Path 2 稀疏扇出伴随的核心归因**（同二进制 `Full vs No-FO`: `ALL_159 -5.64%, p=2.52e-4`；`STD4 -9.53%, p=2.60e-6`；`MCNC-38 -5.97%, p=0.0387`），但指出距 **DAC Accept** 仍有 **4 个定量瓶颈**。我们逐电路解剖了全部 159 张电路，定位出以下精确根因：

### 诊断 1：相对 `abc_resyn2` 的 `+15.44%` 面积劣势与 `+12.11%` ADP 落后，拆解为两块清晰来源
在 `ALL_159_UNIQUE` 上，`v4` 面积 GM 为 **`+5.56%`**，`abc_resyn2` 为 **`-8.56%`**（合计差距 `+14.12 pp`，比值 `+15.44%`）：
1. **来源 A（占 ~60% 差距）：缺乏非关键路径面积回收**
   - `abc_resyn2`（含 `balance; rewrite -z; refactor -z`）在 **112/159** 张电路上实现面积净下降（`-8.56%`），而纯 3 轮 4-cut `v4` 仅在 **64/159** 张上面积下降。
   - **全 7 个子套件均呈现高度一致的 `6.6–22.6 pp` 面积差距**：`ACE +15.17 pp`、`EPFL +22.57 pp`、`Ext24 +18.02 pp`、`OpenABC +9.47 pp`、`iscas89 +14.86 pp`、`iwls2022 +6.58 pp`、`iwls2024 +13.93 pp`。这证明问题不是偶发异常，而是纯 4-cut 时序重写器在**非关键锥缺乏面积压缩算子**的系统性缺口。
2. **来源 B（占 ~40% 差距）：少数电路存在无硬上限的面积暴涨**
   - 共有 **42/159** 张电路 `v4` 面积增长 `> +10%`，**23/159** 张 `> +20%`。最极端头部电路：`OpenABC/div_orig (+251.8%)`、`ACE/div (+245.9%)`、`ACE/arbiter (+140.8%)`、`EPFL/cavlc (+44.7%)`、`ACE/sin (+43.7%)`、`EPFL/adder (+40.6%)`、`Ext24/19_prom1 (+32.0%)`、`OpenABC/c6288 (+30.6%)`。
   - **代码根因**：当前 `--grad-lam-area` 仅作用于内层连续软惩罚，而最终离散评分 `discreteScore`（[rw4b_grad.h](../projects/culs/src/algorithms/rw4b_grad.h#L71)）将面积权重写死为 `1.0`，且后重建提交守卫（[rw4b.cu](../projects/culs/src/algorithms/rw4b.cu#L3177)）**没有任何面积增长上限约束**。

### 诊断 2：对 `Stage A` 胜率仅 `76/80`（中位数 `+0.11%`）的两大可修复根因
1. **23/159 张电路因后重建守卫“一刀切回退”而提前早停（`REBUILD_REVERT`）**：
   - 统计 Job `67227` 的 `rebuild_ranks`：`Round 1` 即回退早停 **4 张**，`Round 2` 回退 **10 张**，`Round 3` 回退 **9 张**，仅 136/159 跑满 3 轮。
   - 典型惨案：
     - **`OpenABC/aes_secworks_orig`**（40,778 门，`FO=3845`）：`v4` 在第 1 轮全部 3 个提案触发 `REBUILD_REVERT`（`ranks=[0]`），导致**零改动（`+0.0%`）**，而 `Stage A` 拿到 **`-40.2%` Delay / `-6.4%` Area**！
     - **`ACE/sqrt`**（24,618 门，`D=5058`）：`v4` 在第 2 轮触发 `REBUILD_REVERT`（`ranks=[1, 0]`），只跑了 1 轮就停在 `-25.8%`，而 `Stage A` 拿到 **`-51.3%`**、`resyn2` 拿到 **`-57.4%`**！
     - **`OpenABC/c1355_orig`**：`ranks=[1, 1, 0]`，第 3 轮回退。
2. **中低扇出小电路上 `v4` 过于保守 + 两阶段负载模型错配**：
   - 将 159 张电路按 `v4` vs `Stage A` 胜负分组：
     - `v4` 胜 `Stage A`（76 张）：中位门数 **`6,327`**、中位最大扇出 **`254`**；
     - `Stage A` 胜 `v4`（80 张）：中位门数 **`2,078`**、中位最大扇出 **`73`**，且 `Stage A` 花了 **`+7.49%`** 中位面积，而 `v4` 只花了 **`+1.89%`**（保守了 4 倍）。
   - 同时，外层候选菜单预筛（`evaluateNode4BMenuKernel`）与离散扇出尖峰守卫（`guardCb`）仍使用**旧单斜率负载**，而内层梯度与后重建使用**双斜率负载**，导致部分双斜率下有益的候选在入池或守卫阶段被误杀；此外 `warm-best` 候选被 wire-fold 守卫删除后未重新排序次优正收益候选（[rw4b.cu](../projects/culs/src/algorithms/rw4b.cu#L2848)）。

### 诊断 3：相对 `abc_resyn2` 延迟大败的少数电路，根因是缺乏全局树平衡（`balance`）与大锥重构
查看 `v4` 输给 `abc_resyn2` 延迟最惨的电路：
- `ACE/des_perf_comb`（82k 门，`D=20, FO=4832`）：`v4=+93.4%`、`Stage A=+28.3%`，而 `resyn2=-81.7%`；
- `ACE/vga_lcd_comb`（90k 门，`FO=16896`）：`v4=-54.5%`、`Stage A=+45.3%`，而 `resyn2=-82.2%`；
- `OpenABC/sha256_orig`（15.8k 门，`D=75`）：`v4=+27.8%`、`Stage A=-22.4%`，而 `resyn2=-44.4%`；
- `ACE/b15_1_comb` / `ACE/b15_comb` / `ACE/sqrt`：`resyn2` 均领先 `30–40 pp`。
- *(注：`OpenABC/vga_lcd_orig` 看似 `v4=+98.4%`，但实际 `Stage A=+149.4%`、`resyn2=+650.9%`，`v4` 反而是全场表现最好、受映射退化最轻的方法。)*
- 值得注意的是：`gpuls` 代码库内部**本来就已有纯 GPU 原生实现的 `balance`、`refactor`、`resub` 算子**，且 `rw4b.cu:2203` 已预留 `macroMode`（`conditionalBalanceV3` / `selectBestPreMacroGPU`）接口，目前在锁版评测中全程未启用。

### 诊断 4：DAC 系统与实验闭环的 3 项必补硬证据（对应 Codex P0-4 / P0-5 / P0-6）
1. **同算法 CPU vs GPU 独立加速证据缺失**：当前 `rw4b.cu:3222` 将 `solveJointGradGPU` 混计在 `cpu_sel_rebuild` 中，且缺少“相同 Stage B 算法在 CPU Host 路径 vs CUDA GPU 路径”的纯粹加速比与门数扩展曲线；
2. **锁版参数验证缺口**：历史 6/6 `--grad-check` 是在 `lam=2 + tech-area-cal + deterministic` 下跑的，未直接在锁版 `lam=1` + 默认快速 CUDA 反向路径上跑过，且未报告非确定性 `atomicAdd` 下同二进制 5 次重复运行的均值与标准差；
3. **跨工艺库泛化与去重口径**：缺少固定参数下的第二工艺库验证（如 Sky130 / Nangate45），以及 `N=157` AIGER 主体去重敏感性表与根目录 `README.md` 同步。

---

## 二、Stage B v5 升级方案设计（3 个解耦模块，严格保持“算子级”与“流程级”清晰边界）

为避免“把多算子流打包进单算子浑水摸鱼”的审稿攻击，v5 严格按**算子内升级（V5-Core，纯 4-cut 引擎）**与**纯 GPU 多算子融合流（V5-Flow，纯 GPU 对标 `abc_resyn2`）**两层独立评估与汇报：

### 模块 A：V5-Core（纯 4-cut 联合重写算子升级，保持与 `Stage A` 严格同算子边界）

1. **A1. 显式硬面积预算守卫 + 离散评分权重同步**
   - 将 `discreteScore`（`rw4b_grad.h:71`）的面积项改为 `areaWeight * (deltaAnd / nNodes)`（默认与 `--grad-lam-area` 对齐，或通过独立 `--disc-area-w` 控制）。
   - 在后重建真图提交守卫（`rw4b.cu:3177`）中新增硬约束 `--max-area-inc`（例如单轮净增门上限 `<= +4%`，或 3 轮累计相对于输入原图净增门上限 `--max-cum-area-inc 0.10`）：若某提案的真实重建面积超限，即使虚拟分高也判定为不可行并回退至更保守的候选（更高 $\theta$ 档位）。
   - **预期效果**：彻底消灭 `div +252%`、`arbiter +141%`、`sin/adder/cavlc +40%~45%` 等失控面积膨胀，把单跑面积压缩至可控预算内，同时直接支撑 Codex P0-2 要求的“固定面积预算下的公平对比”。

2. **A2. 消除 `REBUILD_REVERT` 零输出早停（分级安全回退）**
   - 当前 `top-k=3` 仅保留虚拟分最高的 3 个 $\theta$ 提案（往往都是激进的低 $\theta$ 如 `0.35 / 0.50 / 0.65`），一旦跨区 strash 合并导致高扇出节点延迟微超容差，3 个激进提案全军覆没，直接 `REBUILD_REVERT` 放弃整轮（如 `aes_secworks_orig` 退化为 `0` 改动、`sqrt` 第 2 轮早停）。
   - **改进**：在 `proposals` 候选列表末尾**自动附加 2 个低风险安全兜底提案**：
     - 兜底 1：最高置信度稀疏档位（如从 $\theta \in \{0.92, 0.96, 0.985\}$ 中选出的最优可行方案，保证提案多样性，不被 3 个激进低 $\theta$ 占满槽位）；
     - 兜底 2：按局部净收益排序的 Top-25% 保守子集（或已实现的 `--stageA-fallback` 守卫子集），仅在前序梯度提案全部违反真图单调守卫时触发。
   - **预期效果**：直接挽救 `aes_secworks_orig`（`-40%` 潜力）、`sqrt`（`-51%` 潜力）等 23 张早停电路，且不影响原本 Rank 1 已通过的 136 张电路！

3. **A3. 外层菜单预筛 & `guardCb` 统一双斜率负载 + `warm-best` 修复**
   - 将 `evaluateNode4BMenuKernel` 与 `guardCb` 的负载计算通过 CLI 开关 `--outer-dual-slope` 升级为与内层完全一致的双斜率驱动拐点公式（`F_drive=4.0, w_low=0.25`），彻底消除两阶段负载模型错配。
   - 修复 `rw4b.cu:2848`：当 `candWarmBestK[m]` 指向的 `wire-fold` 候选因不变式 4 被删除时，自动在剩余非 `no-op` 候选中重新选取局部 ADP 分最高且为正的候选作为 `warm-best`（而非直接置 0），同时使 `v4_menu_greedy` 对照更加严格公平。

4. **A4. 算子内“非关键区零延迟损失面积回收轮”（纯 4-cut `Off-Critical Area Pass`）**
   - 在 3 轮联合时序重写结束后，新增 1 轮极快的纯 GPU **非关键区 4-cut 压缩**（仅对满足 `slack(v) > 2.5 * tau0` 的非关键节点、仅保留 `deltaAnd < 0` 且不增加近临界节点扇出的 4-cut 候选，后重建硬守卫要求 `rebuiltDelay <= D_prev + 1e-4 * max(1, D_prev)` 且 `deltaAnd < 0`）。
   - **关键优势**：仍然 **100% 保持纯 4-cut 重写算子边界**，几乎零延迟损失（甚至因共享节点扇出降低而进一步提速），预计可直接削掉 `4–8 pp` 的冗余映射面积！

---

### 模块 B：V5-Flow（纯 GPU 多算子综合流，严格对标 `abc_resyn2` 多算子脚本）

在论文中**明确区分**“算子级对比（`V5-Core` vs `Stage A` / `menu_greedy` / `abc rewrite`）”与“全流程对比（`V5-Flow` vs `abc_resyn2` / `abc_dch`）”，利用 `gpuls` 内置的纯 GPU 原生算子构建端到端纯 GPU 综合流：
1. **延迟守卫型纯 GPU 预平衡（Guarded GPU `balance`）**：
   - 将 `rw4b.cu:2203` 已有的 `conditionalBalanceV3` 对齐双斜率硬延迟代理，仅当 GPU `balance` 切实降低真图硬延迟（且面积不恶化超阈值）时才接受——专门攻克 `des_perf_comb`、`sha256_orig`、`sqrt`、`b15_1_comb` 等深不平衡树电路。
2. **核心阶段**：执行 `V5-Core`（3 轮双通路联合梯度 + 1 轮非关键区 4-cut 压缩）。
3. **延迟守卫型纯 GPU 大锥面积回收（Guarded GPU `refactor -z`）**：
   - 调用 `gpuls` 原生 GPU `refactor -z`（零延迟/仅省门大锥重构），并在后重建用同一双斜率硬延迟守卫检查（`rebuiltDelay <= D_prev + tol`），仅在不损时序时提交——专门补齐纯 4-cut 看不到的 6–12 输入大锥面积压缩，目标是让 `V5-Flow` 在 **`ALL_159_UNIQUE` 上同时在 Delay、Area/ADP 与 `opt_core_s` 三项全面压过 `abc_resyn2`！**

---

### 模块 C：DAC 系统、可微性与泛化闭环（补齐 Codex P0-4 / P0-5 / P0-6）

1. **精确计时拆解 + 同算法 CPU vs GPU 加速比曲线**：
   - 修正 `rw4b.cu:3222` 计时口径，独立输出 `msCutMenu`、`msGradLoop`、`msDiscSearch`、`msRebuild`、`msTotal`；
   - 实现同算法纯 CPU Host 对照模式（`--cpu-grad`，复用已验证精确的 Host 前反向传播与 Adam），在 1k ~ 200k 门电路梯度面板上实测**同算法 GPU vs CPU 加速比与显存占用曲线**。
2. **锁版梯度校验 + 重复性方差 + 跨工艺库验证**：
   - 在锁版默认参数（`lam=1`）+ 默认快速 CUDA 反向路径上直接跑 `--grad-check`（覆盖多电路、双温度点），并强制消费 `gradCheckPassed` 退出码；
   - 在代表性电路面板上跑 **5 次非确定性同二进制重复**，汇报 Delay/Area 均值与相对标准差（同时对比 `--deterministic` 零方差模式耗时）；
   - 固定全部 v5 参数不重调，在 **第二开源工艺库（如 Sky130 / Nangate45 `.lib`）** 上复测 `STD4` + `EPFL` + `MCNC-38`，验证双斜率拐点与 Path 2 增益的跨工艺泛化性。
3. **数据规范与防重叠收口**：
   - 在主表同时汇报 `ALL_159` 与 AIGER 主体去重后的 **`N=157`**（剔除 `sin`/`sqrt` 元数据差异重复）；
   - 同步更新根目录 `README.md`，修复 `step56` 缓存字段检查（`PASS` vs `OK`），并在论文中将 `ITC'99` 与 `MCNC-38` 客观表述为“锁版后外部评测”（披露同名家族敏感性分析）。

---

## 三、分阶段验证计划与请 Codex 重点预审的问题

### 实施验证顺序（先快后慢、每步独立消融）
1. **阶段 1（验证 V5-Core，约 15 分钟 Slurm）**：仅实现 **A1（面积硬预算）+ A2（安全回退）+ A3（统一双斜率 & `warm-best` 修复）+ A4（非关键 4-cut 回收）**，先在 `ALL_159_UNIQUE` 上与 `v4`、`Stage A`、`v5_menu_greedy`、`v5_no_fo_grad` 同二进制对拍，检验：
   - 对 `Stage A` 胜率是否从 `76/80` 扭转为统计显著胜出（如 `> 95/60, p < 0.05`）；
   - 单跑面积是否从 `+5.56%` 压至 `~0%` 以内，ADP 从 `-18.99%` 跃升至 `-24%+`；
   - `aes_secworks_orig`、`sqrt`、`div`、`arbiter` 等极端案例是否显著修复。
2. **阶段 2（验证 V5-Flow，约 15 分钟 Slurm）**：在 `V5-Core` 基础上叠加 **B1（守卫型 GPU `balance`）+ B2（守卫型 GPU `refactor -z`）**，与 `abc_resyn2`、`abc_dch`、`abc_resyn2_dch` 对拍，检验 `V5-Flow` 是否在 Delay、ADP、优化耗时三项正面击败 `abc_resyn2`。
3. **阶段 3（系统与跨工艺闭环，约 20 分钟 Slurm）**：补齐 **C1（同算法 CPU vs GPU 加速曲线）+ C2（锁版 `--grad-check` + 5× 重复方差 + 跨工艺库验证）**。

### 请 Codex 在动手改代码前重点把关的 5 个问题
1. **方法论与公平性**：将 **V5-Core（纯 4-cut 算子）** 与 **V5-Flow（纯 GPU `bal + V5-Core + rfz` 流）** 分层汇报，在 DAC 审稿人视角下是否足够干净、能否避免“拿多算子流冒充单算子”的质疑？
2. **硬面积预算守卫（A1）设计**：单轮/累计 AIG AND 增长上限（如 `--max-cum-area-inc 0.10`）是否足够合理？是否应按电路规模或初始深度动态设置，还是固定统一阈值更抗“调参”质疑？
3. **安全回退机制（A2）对归因的影响**：如果 `REBUILD_REVERT` 时兜底触发 `stageAFallback`，会不会污染“联合梯度 vs 无梯度”的归因干净度？是否应该**只用梯度自身的最高置信度稀疏档位（如 $\theta=0.985 / 0.995$）**做回退，而绝不混入 Stage A 启发式？
4. **外层统一双斜率（A3）与非关键 4-cut 面积回收（A4）**：A4 在 3 轮联合梯度之后再跑 1 轮非关键区 `da < 0` 压缩，会不会在某些电路上引发“映射后时序反向恶化”（因为降低了非关键门但改变了 supergate 边界）？如何设定安全松弛阈值最稳妥？
5. **同算法 CPU vs GPU 对照（C1）**：基于我们现有的 `--deterministic` Host 反向路径补全一个纯 CPU 前反向求解器作为同算法基线，DAC 审稿人是否会质疑“CPU 基线是否经过充分多线程/SIMD 优化”？应该做到什么程度（如单线程 + OpenMP 16 核）才够公平？
