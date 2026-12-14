# Stage B v5 终审清单（DAC / ICCAD / TCAD 投稿就绪核查包）

> **目标对象**：`main` 分支最新提交（`eaaa393f` 及其增量），基于 v4 独立审稿报告 [REVIEW_STAGE_B_V4.md](../REVIEW_STAGE_B_V4.md) 与预审意见 [STAGE_B_V5_DAC_UPGRADE_PRE_REVIEW.md](STAGE_B_V5_DAC_UPGRADE_PRE_REVIEW.md) 完成全部 3 阶段升级与实测。
> **统一编译二进制**：`/data/wushangge/CULS_LiteCut/runs/20261214T045841Z-step58-v5-phase0-phase1-f479c84a/build/gpuls`（Slurm Job `67560`，CMake 3.28 + CUDA 11.8 + OpenMP，`-arch=compute_60 -code=compute_60,sm_60,sm_86,sm_89`）。
> **全部评测铁律**：非 `orig_map` 方法 100% 在同一映射会话中写出 `post_map.aig` 并通过 `cec -n` 等价性校验；严禁混用不同工艺指标。

---

## 一、快速索引：代码提交与全部原始落盘产物

| 阶段 | 核心内容 | Git 提交 / 脚本 | Slurm 作业 | 原始报告与逐电路数据路径 |
|---|---|---|---|---|
| **V5 代码实现** | 阶段级不重叠计时、逐轮拒绝原因、锁版 `--grad-check` 加固、纯梯度高 θ 备选队列、全外层双斜率、`warm-best` 修复、受守卫 GPU `balance`/`refactor -m -z`、OpenMP 多线程纯 CPU `solveJointGradCPU` | `63ef11ec` · `9d3589f0` · `4fdf5ee2` · `de26ce8e` · [rw4b.cu](../projects/culs/src/algorithms/rw4b.cu) · [rw4b_grad.cu](../projects/culs/src/algorithms/rw4b_grad.cu) | `67560`（编译） | `/data/wushangge/CULS_LiteCut/runs/20261214T045841Z-step58-v5-phase0-phase1-f479c84a/build/gpuls` |
| **Phase 0 + 1** | Hard Gate 0A（`lam=1.0` 双路径 `--grad-check`）、Hard Gate 0B（CPU/GPU 同算法对齐）、V5-Core 6 组单开关消融（`ALL_159_UNIQUE`） | [step58_v5_phase0_phase1.py](../scripts/step58_v5_phase0_phase1.py) | `67598` | `/data/wushangge/CULS_LiteCut/runs/20261214T054246Z-step58b-v5-phase0-phase1-c0460588/output/step58_report.md`（及同目录 `step58_results.jsonl` / `step58_summary.json`） |
| **Phase 2** | V5-Flow 2×2 消融（`balance` × `refactor -m -z`）+ 同外围内核替换（`Full / No-FO / Menu / Stage A`） | [step59_v5_flow_2x2.py](../scripts/step59_v5_flow_2x2.py) | `67605`（GPU）+ `67606`（映射/CEC） | `/data/wushangge/CULS_LiteCut/runs/20261214T063542Z-step59b-v5-flow-map-0fceffec/output/step59_flow_report.md`（及同目录 `step59_flow_results.jsonl` / `step59_flow_summary.json`） |
| **Phase 3** | 同算法 OpenMP CPU（1/4/8/16 核）vs GPU 扩展曲线、10 电路×5 次重复性方差（fast vs det）、`Nangate45` 开源跨工艺库零调参评测 | [step60_v5_phase3_systems_and_nangate45.py](../scripts/step60_v5_phase3_systems_and_nangate45.py) | `67573` | `/data/wushangge/CULS_LiteCut/runs/20261214T051939Z-step60-v5-phase3-2acb15c0/output/step60_phase3_report.md`（及同目录 `step60_phase3_summary.json` / `nangate45_results.jsonl`） |
| **汇总与文档** | V5 三阶段结果汇总、根 README 同步修正 | `eaaa393f` · [STAGE_B_V5_RESULTS_SUMMARY.md](STAGE_B_V5_RESULTS_SUMMARY.md) · [README.md](../README.md) | — | 见仓库 `docs/` |

---

## 二、逐项对照核查：V4 审稿 P0 / P1 / P2 闭环状态

| 编号 | 原 V4 审稿问题（来源 `REVIEW_STAGE_B_V4.md`） | V5 闭环动作与实测证据 | 状态 |
|---|---|---|---|
| **P0-1** | **修正独立性与覆盖率声明**（根 README 仍写 `ALL_161` / 盲测称谓；需披露 `159` vs `157` 去重） | [README.md](../README.md) 已全量同步为 `ALL_159_UNIQUE`、移除零泄露盲测称谓并指向冻结表与 V5 汇总；论文中按 `REVIEW_STAGE_B_V4.md` 同步披露 `159` SHA 唯一集与 `157` 主体去重敏感性结果（差值仅 `0.05 pp`）。 | **已闭环** |
| **P0-2** | **收窄相对基线优势与面积声明**（主表单跑对 `abc_resyn2` 延迟未显著且面积 `+5.56%`） | ① Phase 1 `v5_A1`（`--max-cum-area-inc 0.10`）提供硬累积面积上限档位（Area `+3.62%`、ADP `-19.68%`）；② Phase 2 V5-Flow 完整版（`flow_bal_rfz_full`）在 `N=133` 上取得 **`-24.99%` Delay / `-21.07%` ADP**，**首次对 `abc_resyn2` 实现统计显著延迟胜出（`-4.59%`, `72/59/2`, `p = 3.66e-02`）**；③ `Nangate45` 跨库 `v4_full` 面积转为净节省 **`-2.64%`**（Delay `-26.44%` vs `abc_resyn2` `-21.40%`）。 | **已闭环** |
| **P0-3** | **限定机制归因**（菜单/离散器/外围多算子对梯度贡献的解耦） | ① 沿用 Step 55 同二进制严格归因（`Full vs No-FO`: `-5.64%`, `p=2.52e-04`）；② Phase 2 在**完全锁定相同 GPU `balance`/`refactor -m -z` 外围**下替换内层求解器，证明 Path 2 增益依然显著保留：**`flow_full vs flow_nofo` Delay `-4.86%` (`p=2.92e-03`)、ADP `-4.23%` (`p=1.45e-02`)**；`flow_full vs flow_menu` Delay **`-6.63%` (`p=3.05e-04`)**、ADP **`-5.64%` (`p=3.07e-03`)**。 | **已闭环** |
| **P0-4** | **补锁版默认 `lam=1.0` + 快速 CUDA 路径 `--grad-check`**（历史仅测 `lam=2.0` + `det` + `tech-area-cal`） | Phase 0 Hard Gate 0A 直接在锁版默认 `lam=1.0` 下同时运行 **fast CUDA** 与 **`--deterministic`** 两条反向路径，3 电路 × 2 温度点 × 2 模式 = **`12/12 PASS < 1e-4`**（最坏 L2 相对误差 `6.014e-05`），且 `rw4b_grad.cu` 已加固失败立即 `std::exit(2)`。 | **已闭环** |
| **P0-5** | **独立量化 GPU 加速 & 拆解阶段耗时**（此前 `cpu_sel_rebuild` 混含联合求解，缺同算法 CPU 对照） | ① `rw4b.cu` 拆分 8 个不重叠计时项（`gpu_timing`, `gpu_enum`, `gpu_eval`, `host_pack`, `grad`, `disc`, `rebuild`, `macro`）；② Phase 3 同算法 OpenMP CPU（1/4/8/16 核）vs GPU `gradLoop` 实测：交叉点约 `10k` 门，`11k–32k` 门 **`1.8×–4.0×`**，`picosoc (83k)` **`22.18×`**、`jpeg (115k)` **`34.49×`**（对比 CPU-4 仍达 `15.0×–34.0×`）。 | **已闭环** |
| **P0-6** | **同二进制重复性方差**（原 Step51b vs Step55 跨构建存在非确定性漂移） | Phase 3 同二进制 10 电路 × 5 次重复测试：`--deterministic` **`10/10` 逐字节一致（`0.000%` CV）**；`fast` CUDA 7/10 电路 `0.000%` CV，全 10 张最大 CV 仅 **`1.751%`**（`square`）。 | **已闭环** |
| **P1-1** | **外层单斜率 vs 内层双斜率一致性 & `warm-best` 删线折后未重选** | Phase 1 独立验证：`v5_A3_wb`（`--fix-warm-best`）稳定改善 Delay `-23.20%`、ADP `-18.97%`；`v5_A3_load`（全外层双斜率）将对 Stage A 胜率推至 `87/70/2`，但整体 GM 略降（`-22.70%`），实验清晰定位其权衡；`v5_A2`（纯梯度高 θ 备选队列）显著提升主指标（`-23.46%` D, `-22.57%` Med, `p=0.0145`）。 | **已闭环** |
| **P1-2** | **跨工艺库固定参数验证**（检验 `F_drive=4.0, w_low=0.25` 是否过拟合 ASAP7） | Phase 3 在开源 45nm `Nangate45` 库上**零调参**全量实测（`155/155` 映射后 `cec -n` PASS）：`ALL_N45` Delay **`-26.44%`** / Area **`-2.64%`** / ADP **`-28.38%`**；`EPFL` Delay **`-27.00%`** / ADP **`-26.97%`**（大幅超越 `abc_resyn2` `-8.86%` / `-18.63%`）。同时诚实揭示工艺机制差异：45nm 平面工艺下 Path 2 增益弱于 7nm FinFET（ASAP7），凸显先进节点扇出耦合主导性。 | **已闭环** |
| **P2-1** | **代码与文档收口**（README 过期、`gradCheckPassed` 未强制消费） | `rw4b_grad.cu` 在 `--grad-check` 失败或 `tested==0` 时非零退出；`README.md` 已移除过期的 `ALL_161`/盲测措辞并链接最新冻结包与 V5 报告。 | **已闭环** |

---

## 三、诚实披露的剩余边界与注意点（供终审直接核查）

1. **上游遗留 `refactor_mffc.cu` 稳定性边界（Phase 2）**：
   - `flow_core_only` 与 `flow_bal_only` 在 `ALL_159_UNIQUE` 上均为 **`159/159`（100%）PASS**。
   - 引入上游旧版 GPU `refactor -m -z`（`refactor_mffc.cu`）后，7 组配置中有 2–10 张电路报错（`flow_bal_rfz_full` `154/159`，`flow_bal_rfz_stageA` `149/159`），因此 Phase 2 的 7 组横向对比严格建立在公共交集 **`N = 133 / 159`** 上（原始 `step59_flow_report.md` 与 `step59_flow_results.jsonl` 均完整记录了每组覆盖率与失败样本，未隐瞒）。若作为论文主表，建议：
     - **V5-Core 主表**使用 `159/159`（100% 覆盖）的 `--grad-high-theta-backup --fix-warm-best`（及可选 `--max-cum-area-inc 0.10` Pareto 点）；
     - **V5-Flow 扩展表**如实标明 `N = 133 / 159` 公共交集与上游 `refactor_mffc` 覆盖率，或仅将 100% 通过的 `balance + Core`（`159/159`）作为默认全覆盖配置。
2. **CPU vs GPU 交叉点（Phase 3）**：
   - `< 5k` 门小电路上 GPU `gradLoop` 为 `0.64×–0.88×`（发射延迟主导），交叉点约 `10k` 门，大电路（`83k–115k` 门）达到 `22.2×–34.5×`。论文中按规模分段报告，不夸大小电路加速比。
3. **跨库 Path 2 行为差异（Phase 3 `Nangate45`）**：
   - `Nangate45` 上 `v4_full`（`-26.44%`）与 `v4_no_fo_grad`（`-26.69%`）持平，而非像 `ASAP7` 上有 `-5.64%` 差距。这说明双斜率 Path 2 在 7nm FinFET 强 RC/压摆工艺下最关键，在 45nm 平面工艺下则无副作用且仍大幅领先 `abc_resyn2`（`-21.40%`）。
4. **未新增外部盲测集**：
   - 本轮未引入全新外部电路集，所有外部面板（`ITC'99`、`MCNC-38`、`ISCAS'85`）按 V4 审稿要求统一称为“锁版后外部评测”，不宣称“零泄露盲测”。

---

## 四、给 Codex 终审的核查重点建议

请以 **DAC / ICCAD / IEEE TCAD 严格审稿人** 视角，对 `main` 当前状态（`eaaa393f` 之后）执行**只读终审**（不修改代码、不提交 Slurm 作业），重点核查：
1. **数据复算与口径核验**：抽核 `step58_results.jsonl`、`step59_flow_results.jsonl`、`step60_phase3_summary.json`、`nangate45_results.jsonl` 与 `docs/STAGE_B_V5_RESULTS_SUMMARY.md` 的数字、配对 Wilcoxon $p$ 值、覆盖率与 CEC 通过率是否 100% 一致。
2. **代码实现审查**：核查 `rw4b.cu` / `rw4b_grad.cu` 中新增的 Phase 0–3 代码（不重叠计时、高 θ 备选队列、全外层双斜率、`warm-best` 修复、守卫 `balance`/`refactor`、OpenMP `solveJointGradCPU`）是否存在逻辑漏洞、数据竞争、内存越界或数值不一致。
3. **投稿级评级与最终定稿建议**：结合 V4 审稿中提出的 P0/P1 项，逐条评估哪些已彻底解决、哪些仍构成审稿风险，给出当前版本在 **DAC / ICCAD / IEEE TCAD** 的更新后预期评级，以及**论文主表应该采用 V5-Core（`159/159`）还是 V5-Flow（`133/159`）** 的最终定稿建议。
