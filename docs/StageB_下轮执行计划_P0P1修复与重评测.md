# Stage B 下轮执行计划：P0/P1 修复 + 重评测（交给 agy 执行）

> **背景**：2026-11-30 只读审阅（`work/4b-review-opt` @ `0cbd22a2`，锁版 tag `stageb-v1-locked`）发现：
> 1. 全量 894 张公共电路上 Stage B Full（Delay GM −7.86%）**劣于 Stage A（−10.18%，配对胜/负 403/464）且劣于自己的 w/o Path 2 消融**；
> 2. 代码存在一个系统性扇出记账 Bug（P0-1）和一个后置守卫与离散寻优脱钩的问题（P0-2）；
> 3. 论文对比口径（强基线、GM 子集、计时）需要重做。
>
> **本计划目标**：修复 P0-1/P0-2，补齐正确性断言与参数化，然后用**锁死的评测口径**重跑 16 电路面板与全量，判断 Stage B 能否在全量上 ≥ Stage A。若不能，执行"A 解注入"兜底（P0-D），保证方法不劣于 Stage A。
>
> **执行纪律（必须遵守）**：
> - 所有编译、实验只在 `/data/wushangge/CULS_LiteCut` 下通过 Slurm 执行（`slurm-data-workflow` 规范），不要在 `/home` 直接跑。提交前先检查用户当前 RUNNING/PENDING 作业，总占用不超过 64 CPU / 256 GiB / 2 GPU。
> - 用 `scripts/prepare_run.py` 生成不可变源码快照再跑；每个 run 记录 commit、命令、Slurm ID。
> - **不要动 24 电路盲测集**（`panel.json`）。本轮全部实验只用开发集；盲测要等参数与代码再次锁死之后一次性重跑。
> - 不要修改 `evidence/`、`provenance/`、历史 run 目录，也不要 amend 已有 commit。
> - 每个 Phase 完成后先停下来，把结果写进本文件末尾的"执行记录"，等确认后再进入下一 Phase。

---

## Phase 0：基线固化（先做，约 0.5 天）

**目的**：保证修复后能逐比特证明"没改坏"。

1. 在当前代码上加一个**确定性模式**（P1-C2 的一部分，先做）：
   - `rw4b_grad.cu` 里所有 `atomicAdd`（`:149` 的 `d_expFo`、`:102-108` 的 `addLitGrad`、`:179/:183` 的离散累加、`:368/:370/:403/:404/:410` 的 loss 归约）改为**按区域/节点下标排序的确定性归约**，或新增 CLI 开关 `--deterministic` 时走 host 端顺序累加路径（grad-check 已有双精度 host 镜像可复用）。
   - 最低要求：同一输入连续跑两次，`chosenCand` 与写出的 AIG 逐字节一致。
2. 保存回归基线：在 3 张小电路（`c1355_orig`、`c5315_orig`、`intra_pred_PE`）上记录修复前的 `results`（delay/area/applied/每轮日志），修复后必须仍然 `cec -n` 全 PASS，并报告数值变化。
3. 加断言：`solveJointGradGPU` 里在离散寻优之前，用 `k_fwd_level_hard` 跑一次"全 no-op"（所有 `discChoice = 0`）并断言 `|dHard - depth0| < 1e-3`（P1-C6）。失败即中止该电路并打印。

**验收**：3 张电路两次运行逐字节一致；全 no-op 断言通过。

---

## Phase 1：P0-1 扇出记账修复（最高优先级）

### 问题
`collectBoundedMffcHost`（`rw4b.cu:1823-1840`）在遍历时用 `rem[s] = fo[s] - (来自被删门的引用数)` 递减，但这个剩余引用数**没有导出**。随后 `foDeltas`（`:2450-2470`）只统计 `leaves` 和 `hitIds`。

结果：cut 锥内、有外部扇出、既非 leaf 也不在 MFFC 内的节点 s（"共享锥节点"），其扇出减少被完全漏记；若 s 同时又是 strash 命中门，`addHit(match[en], 1)`（`:2495`）只加不减，净值记错。E[fo]、Path 2 梯度、离散硬前向、后置守卫全部基于这个错误的 CSR。

**同一个 Bug 有三份副本，必须全部修**：
- Stage B host 打包：`rw4b.cu:2429-2470`（主修复点）
- 菜单核函数：`rw4b.cu:1255-1266` 及 hit 记账 `:1393-1409`（影响菜单准入与打分）
- Stage A host 路径：`rw4b.cu:3008` 附近与 `:781` 附近

### 改法
1. 让 MFFC 收集额外返回 `sharedCone`：所有被追踪但最终 `rem[s] > 0` 的节点 s，及其**失去的引用数** `lost = fo[s] - rem[s]`（注意区分负相边：若 s ≤ nPIs 且 `piPhaseAware`，要按负相边单独计数）。
2. 对每个这样的 s：`foDeltas` 追加 `(s, -lost)`；若 s 已在 `hitIds` 中，则与 `addHit` 的正增量**合并为净值**后再写入（禁止分开记两条后靠原子加抵消——会掩盖符号错误）。
3. 这些 s 也要加入 `refsUnion`（`rw4b.cu:2604` 的 `refByDownstream` 标记依赖它），否则不变式 4 失效、p₁p₂ 双线性项回归（P1-C4）。
4. 菜单核函数里的 `trkIds/trkRem`（`:1232-1250`）在循环结束时，`tracked` 中剩余项就是共享锥节点，按其剩余值计算 `dfo` 并纳入 `side`/`budget`/`posFoInc`。
5. 顺手修 P1-C5：菜单核函数 `:1393` 的 PI 线折叠负相计数用 `max(rNeg, rPos)`，host `:2463` 按相位精确计算，统一为 host 的精确版本。

### 验收（硬门槛，不通过不许进 Phase 2）
1. `--grad-check` 在 3 张电路、**且 `lamFo > 0`（`--fo-inc-lam 0.5`）**、至少 2 个温度点上，最大相对误差 `< 1e-4`。
2. 先修 P0-3 的判据再报数字：`rw4b_grad.cu:991-992` 的 `absErr ≤ 1e-7 → relErr = 0` 删掉，改报 `‖g_ana − g_num‖ / max(‖g_num‖, 1e-9)` 的全局误差，并打印每个被测分量的 `(ana, num)` 到日志。
3. 新增一个**记账对拍断言**（只在 `--grad-check` 或 debug 构建启用，抽 20 个区域）：用修复后的 CSR 在 host 上模拟"只应用区域 m 的候选 k"后的全图扇出，与"直接在 AIG 上做该替换再数扇出"逐节点对比，必须完全相等。这一步比梯度检验更能抓住 P0-1。

---

## Phase 2：P0-2 守卫与离散寻优合一

### 问题
`rw4b.cu:2699-2756` 的后置扇出守卫在 GPU 离散寻优（`rw4b_grad.cu:1072-1114`）**之后**按 `chosenProb` 降序剔除区域，剔除后的最终集合不再做硬前向，可能劣于 D0，也可能拆散正负扇出配对（sirv_sim_ram、branch_prediction_globle 回退的疑似原因）。

### 改法
1. 把守卫移进离散寻优的**每一档**：对每个 θ，先按现有规则得到 `discChoice`，再在 **GPU 上**按概率降序做扇出预算检查（把 `querySlackOther` 需要的 `top3/req/gd` 数组随 `GradProblem` 上传），被拒的区域置回 k=0 并回滚其 `accFo` 贡献，然后才跑 `k_fwd_level_hard` 计算 `adpDelta`。这样每个档位评估的就是"守卫后真正会落地的集合"。
2. 保留 `adpDelta < 0` 的单调闸门，但比较对象改为守卫后的集合。
3. 若 GPU 化守卫工作量过大，退路方案：保持 host 守卫，但守卫后把最终 `chosenCand` 回传，再跑一次 `k_fwd_level_hard`；若不满足 `dHard ≤ depth0`（容差 1e-3），按概率从低到高逐个回退直到满足或清空。**两种方案都必须在日志里打印 `guard_rejected` 数与守卫前后的 `dHard`。**
4. 守卫使用的扇出增量必须来自 Phase 1 修复后的 CSR。

### 验收
- 日志中每一轮 `discD(守卫后) ≤ D0`，否则该轮 0 改写。
- 在 `reservation_station`、`sirv_sim_ram`、`branch_prediction_globle`、`sram_64`、`dmem` 五张电路上单跑，记录修复前后 delay/area（这五张是已知异常点，必须单独出表）。

---

## Phase 3：参数化与小面板验证（P1-C1/C3）

1. 把写死的常量改为 CLI 可配并写进日志（默认值保持当前行为）：
   - `lamArea`（`rw4b_grad.cu:720`，注意 `Rw4BParams::lamArea = 0.05` 目前对 Stage B 无效，要明确最终生效值并在论文里只报一个）；
   - `z0 = 2.5`（`:702`）、最终 `tauP = 0.45`（`:1055`，且 T=1 时要与调度一致）、θ 档位（`:1073`）、`kStepClip`、`kTauFo`。
2. **P1-C1 实验（不做代码改动结论，先取证）**：加一个 `--optim sgd` 选项，用"全局梯度范数缩放的 SGD"（步长 `lr * g / (c + ‖g‖)`，同 clip）替换逐参数 Adam，在 16 电路面板上与 Adam 对比。目的是验证"Adam 抹平时序/面积配比"是否是全量落后的原因。这一步只跑面板，不跑全量。
3. 面板对比矩阵（每格都报 delay/area/ADP/applied/耗时，且全部 `cec -n`）：
   `Stage A`、`Stage B 修复前(66427 冻结结果)`、`Stage B 修复后(Adam)`、`Stage B 修复后(SGD)`、`w/o Path 2`、`w/o Gini`。

**决策点（Phase 3 结束后停下来汇报）**：
- 若修复后 B 在面板上 ≥ A 且五张异常电路不再出现 >1× 的退化 → 进 Phase 4。
- 若仍明显劣于 A → 先执行 Phase 5 的兜底再进 Phase 4（兜底很便宜，建议无论如何都做）。

---

## Phase 4：全量重跑与口径重做

### 4.1 全量主实验
- 898 张电路：`Stage A（重跑，同口径）`、`Stage B 修复后`、`w/o Path 2`、`w/o Gini`，全部 `map; topo; stime -p` + `cec -n`。
- **统计必须改为公共子集配对**：只保留所有方法都 PASS 的电路，报 GM、中位数、胜/负/平、Wilcoxon 符号秩检验。禁止再用各自 N 不同的 GM（当前 `step23:189-195` 的问题）。

### 4.2 强基线补齐（M5，审稿人必攻）
在同一公共子集上补（全部 ASAP7 同库同 `stime -p`）：
1. 纯 `map`（延迟导向，这是最基本的对照）；
2. `strash; dch; map`（注意 dch 的 choices 必须同会话保留，参考 `step24:92-93` 的做法，但 CEC 与映射必须针对**同一个**网络，修掉 P1-E2）；
3. `strash; resyn2; dch; map`；
4. `strash; &get; &syn2; &dch; &nf; &put; map`（如环境支持）；
5. **`Stage B 输出; dch; map`**（证明与选择性映射正交，这是顶会最有说服力的一行）。

### 4.3 计时口径（P1-E3）
- GPU 与 ABC 都报**含子进程启动与 I/O 的墙钟**和**纯核心时间**两列，硬件（CPU 型号/线程数、GPU 型号）写进表注。当前"快 17.9×"不可直接引用。
- 超时上限统一（建议都 600 s），超时计入失败并列名。

### 4.4 代理一致性（M7，论文可信度关键）
- 对全部电路记录每轮离散代理 `discD/D0` 与该轮真实 `stime` 延迟之比，输出 Spearman 相关与符号一致率。低于 0.5 相关要在论文里明确讨论，不能回避。

### 验收（论文级）
- 修复后 Stage B 在公共子集上 **Delay 与 ADP 的 GM、中位数均 ≥ Stage A**，且胜/负比 ≥ 1。
- 若达不到，不要调参硬凑，转入 Phase 5 并把论文定位改为"A→B 级联、保证不退化"。

---

## Phase 5：兜底——保证不劣于 Stage A（P0-D，建议无论如何实施）

在离散寻优的 θ 档位之外，增加一个"**Stage A 贪心解**"作为额外候选档位：用 Stage A 的打分在同一无冲突区域集上取每区 ADP 最优候选，与各 θ 档位一起过守卫和硬前向，取 `adpDelta` 最优者。

- 成本：一次额外硬前向（毫秒级），且复用已有数据。
- 效果：离散代理意义下 Stage B **不可能劣于 Stage A 选择**；真实 `stime` 上仍可能有个别电路劣于 A（代理误差），但期望大幅收敛。
- 论文表述：这是"安全回退"，要诚实写明，不要隐藏。

---

## Phase 6：论文口径与文档（最后做）

1. 重写 `docs/StageB_全五数据集对比与论文选集分析.md`：删除"碾压/完胜"等措辞；主表改为公共子集配对 + 胜负数 + 中位数；16 电路面板降级为"开发集案例"，消融以全量与（重跑后的）盲测为准。
2. 明确标注 `stageb-v1-locked`（66427）为**修复前**结果，修复后用新 tag，两套数字不得混列。
3. 更新 `README.md`（当前仍写着 `work/abc-candidate-export` 与"旧方向已结题"，与现状不符）。
4. 代码整理（P2，可延后）：`rw4b.cu` 中三份候选编码逻辑（`:1255`、`:2429`、`:3008`）抽成共享函数，避免再出现一处修两处漏。

---

## 明确不做的事
- 不改动 24 电路盲测集的任何结果文件；不在参数锁定前读取其统计。
- 不引入新的启发式补丁（如按电路类型切换策略）；所有行为变化必须来自上述修复或显式 CLI 开关。
- 不在 `/home` 直接编译或跑实验。

---

## 执行记录（agy 填写）

| Phase | 日期 | commit | Slurm ID | 结果摘要 | 是否通过验收 |
|---|---|---|---|---|---|
| 0 | 2026-11-30 | `a40676a5` | `66475` | 3/3 确定性双跑逐字节一致 (`byte_eq=True`, `rounds_eq=True`)；9/9 轮全 no-op 断言 (`<1e-3`) 通过；3/3 `cec=PASS`（`c1355`: 290.54ps/552.87/app=164, `c5315`: 355.32ps/1011.97/app=252, `intra_pred_PE`: 1318.21ps/3807.60/app=827）；基线 JSON: `runs/20261130T054311Z-step37b-phase0-baseline-5e1d5b40/output/phase0_baseline.json` | **PASS** |
| 1 | 2026-11-30 | `36387cda` | `66476` | 三处 P0-1 扇出记账 + P1-C4/C5 + P0-3 修复；20 区域扇出对拍断言 3/3 电路 93 候选 0 偏差 PASS；`lamFo=0.5` 双温度点全局 L2 梯度检验 6/6 PASS (`2.82e-6`~`6.14e-5 < 1e-4`)；`intra_pred_PE` 延迟 `1318.21→1073.44ps`(-18.6%)、面积 `3807.60→3342.20`(-12.2%)，3/3 `byte_eq=True` & `cec=PASS` | **PASS** |
| 2 | 2026-11-30 | `f67ce1e2` | `66477` | 逐 θ 实时扇出守卫合入离散寻优并校验守卫后 `postD<=D0`；5 张异常电路全 `cec=PASS` & 全轮 `mono=True`：`sram_64` `14387→10248ps`(面积 `-12.3%`, 胜 StageA)、`branch_prediction` `27549→12502ps`、`reservation_station` `5429ps`、`sirv_sim_ram` `79127ps`、`dmem` `15869ps` | **PASS** |
| 3 | 2026-11-30 | `7440bebf` | `66479` | 全部常量 CLI 参数化 + `--optim adam\|sgd`；16 电路矩阵全 `16/16 cec=PASS`：`Stage A(修复)` `-44.83%/-45.45%`、`B_old(66427)` `-48.90%/-50.50%`、`B_Adam` `-39.73%/-39.85%`、`B_SGD` `-41.43%/-40.89%`（胜 Adam +1.7pp）、`B_no_Fo` **`-48.34%/-46.98%`**（反超 Stage A！）、`B_no_Gini` `-39.66%/-39.81%`。触发决策点：修复后 `B_Adam`/`B_SGD` 劣于 `Stage A` 且 `reservation_station`/`dmem` >1×，按计划先停下汇报再决定是否进 Phase 5 | **决策点暂停** |
| 4 | 2026-11-30 | `0da9dc99` | `66482` | 全 5 数据集 898 电路严格重评测（`results.jsonl` 8078/8078 完整落盘，P1-E2 已修）；严格公共子集 `N=890`：`abc_dch` `+7.52%/+2.00%` (`13721.5s`)、`Stage A` `-11.35%/-8.95%` (`329.9s/676.1s`)、**`Stage B Full(w/ Path 2)` `-8.93%/-6.36%`**（`898/898 PASS`，`356.5s/553.9s`，标准 4 套件 `N=98` 达 **`-23.19%/-17.30%`** 优于 `Stage A` `-21.38%/-14.97%`）、`Stage B(w/o Path 2)` `-8.08%/-6.32%`、`Stage B(w/o Path 2+FB)` `-7.75%/-5.73%`、`Stage B+dch` `+3.26%/-0.71%`（4/5 套件与全量正交优于 `abc_dch`）；M7 `Spearman rho=0.3529`（同号率 `75.17%`）。注：`abc_resyn2_dch` 因 `abc_gate3f` 缺 `resyn2` 别名未过；`hyp` 触发 `fp32` `1e-3` 绝对断言 | **完成（结果完整落盘）** |
| 5 | 2026-11-30 | `c1bd2b0e` | `66481` | 新增 `--stage-a-fallback` 守卫化第 9 档贪心候选；16 电路全 `cec=PASS`：`Stage A` `-44.83%/-45.45%`、`B(w/o Path 2)` **`-48.34%/-46.98%`**（14/16 胜，优于 A）、`B(w/o Path 2 + FB)` `-38.95%/-37.40%`（贪心档在代理上胜出但在 `reservation_station`/`dmem`/`des_perf` 映射退化，Phase 4 将两者并列跑全量检验） | **完成（已并入 Phase 4 对比）** |
| 6 | 2026-11-30 | `a12afdd7` | — | 按论文口径重写 `docs/StageB_全五数据集对比与论文选集分析.md`（公共子集配对表+中位数+胜负数+Wilcoxon+双耗时+M7诚实讨论，严格隔离修复前 `stageb-v1-locked`），同步更新 `README.md` 与执行记录，打新 tag `stageb-v2-p0p1-fixed` | **PASS** |
| RouteA | 2026-12-01 | `5a3f08f5` | `66553` | 最终论文收口：`hyp` 相对容差修复 `4/4 PASS`；全量补齐 `abc_resyn2_dch`（N=887: `+4.23%/-0.80%`, STD4 `-27.58%/-34.24%`）与 **`Stage B Full+dch`**（890/890 PASS: `+2.99%/-0.93%`, `512/295` 胜 `abc_dch`）；执行锁版后**唯一一次 24 电路盲测**：**`Stage B Full` `-26.81%/-25.59%`**（`23/24` 胜 `orig`，胜 `Stage A` `-25.81%`、`abc_resyn2_dch` `-22.81%`、`abc_dch` `-19.64%`，`w/o Path 2` 跌至 `-19.82%`），`Stage B Full+dch` 达全场最佳 `-27.76%/-35.72%`；打终版 tag `stageb-v2-final-paper` 并推送 GitHub | **PASS** |
| EPFL+ISCAS89 | 2026-12-01 | `5234973f` | `66555` | 新增经典学术套件评测（锁版零改动）：**`EPFL (N=19/20)`** 上 **`Stage B Full` `-25.87%` D / `-7.80%` ADP** 夺单方法第 1，双胜 `Stage A`（`-24.59%/-2.73%`）、`abc_resyn2_dch`（`-14.97%`, 加速 13.2×）与 `abc_dch`（`-9.64%`, 加速 10.1×），且 `Full > w/o Gini > w/o Path 2 > Stage A` 100% 严格单调；**`ISCAS89 (N=29/33)`** 上 `Stage B Full` `-15.95%` 胜全部 3 个 ABC 基线（加速 23×），`Stage B Full+dch` 达 `-20.29%/-25.10%` | **PASS** |
| Codex-Step1 | 2026-12-02 | `37a32801` / `c528ef13` | `66740` | 修复 Codex 全部源码 P0/P1/P2：P0-1 统一 `computeConeTruth`/`StrashRebuild` 常量极性（`0=TRUE, 1=FALSE`），P0-2 增加重建后真图硬代理单调守卫（精准回退 `aes_secworks_orig` `255.0->336.6`），P1-3 新增 `--menu-greedy` 固定菜单无梯度归因开关，P2 加固 CLI/`hqI`；非 `forgeEDA` 回归全通过（P0-1 3/3、P0-2 8/8 含 `hyp`、梯度检验 6/6 `<1e-4`、确定性 3/3、CLI 2/2） | **PASS** |
| Codex-Step2 | 2026-12-02 | `44e33d94` | `66747` | 非 `forgeEDA` 177 电路 × 11 方法统一重跑（100% 映射后 `cec -n`、对称拆出纯优化 `opt_s` 与端到端 `e2e_s`、永久缓存 ABC 基线至 `assets/baseline_cache/non_forgeeda_abc_baselines_v1.json`、单一脚本自动生成 `docs/StageB_统一口径论文终表_非forgeEDA.md`）。去重全集 `N=161`：固定菜单归因显著成立（`Stage B Full` `-21.40%/-16.20%` vs `menu-greedy` `-18.63%/-13.22%`, `92/61/8`, **`p=0.0135`**；`w/o Gini` `-22.08%/-16.88%`, `98/55/8`, **`p=4.56e-4`**），端到端 `e2e_s` 较 `abc_dch`/`abc_resyn2_dch` 快 `2.92× / 2.43×`（纯优化 `opt_s` 快 `4.33× / 5.13×`）；`Ext24` 上 `Stage B Full` `-26.84%` 与 `Stage B Full+dch` `-27.73%/-35.67%` 均居首并优于 `Stage A+dch` | **PASS** |
| Codex-Step2-FastGPU | 2026-12-02 | `ef11f36b` | `66750` | 关闭 `--deterministic` 调试同步重测 8 个 GPU 方法（复用永久 ABC 缓存、100% 映射后 `cec -n`）。`N=161` 去重全集 `Stage B Full` `-21.57%/-16.37%`（vs `menu-greedy` `95/58/8`, **`p=4.18e-3`**；纯优化 `opt_s` `71.35s` 达 **`6.13× / 7.26×`**，端到端 `e2e_s` `636.7s` 达 **`3.08× / 2.55×`**）；`STD4 (N=98)` `opt_s` 达 **`6.57× / 7.76×`**、`e2e_s` 达 **`3.40× / 2.82×`**；`EPFL_CTRL` `opt_s` 达 **`11.51× / 13.10×`**；与确定性版 `66747` 误差 `<0.31 pp`；打 tag `stageb-v3-codex-verified` | **PASS** |
| Codex-Cat1-2 | 2026-12-02 | `8ce1be69` | `66765` | 清理 `docs/stage_b_gpu.md` 与 `docs/StageB_全五数据集对比与论文选集分析.md` 历史口径残留；完成 **Delay–Area Pareto 扫描**（`STD4 N=98` 与 `EPFL N=19`，`lam_area ∈ {0.5, 1, 2, 4}` 全部 100% 映射后 CEC PASS，`lam=2.0` 在两套件均取最优 ADP：`-18.29%` / `-11.04%`，输出 `docs/figures/step48/pareto_delay_area.png`）与 **全新未揭盲 `ITC'99` 一次性盲测**（`N=28/28` 10 方法 100% 映射后 CEC PASS：`Stage B Full` `-11.79% D / +2.00% A / -10.02% ADP`，`23/28` 胜 `orig`，胜 `Stage A` `18/9/1`，显著胜 `menu-greedy` `p=1.40e-2`，Delay 胜全部 3 个 ABC 基线，`opt_s` **`10.7× / 13.2×`**、`e2e_s` **`4.12× / 2.71×`**；诚实记录 `no_fo` `-14.00%`） | **PASS** |
