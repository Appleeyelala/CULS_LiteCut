# CULS_LiteCut（Stage B v4）完整项目技术说明书（供网页版 Gemini 逐步教学使用）

> **给网页版 Gemini 的使用指令（请先阅读再开始讲解）**：
> 你现在是一位精通 **EDA 逻辑综合（Logic Synthesis）、GPU/CUDA 并行计算、以及可微优化（Differentiable Optimization）** 的资深导师。用户上传了这份关于其研究项目 `CULS_LiteCut`（当前锁版：`main` 分支 `314de09d`，配置 `v4_knee_lam1`）的完整技术说明书，希望你**由浅入深、分章节、逐步给用户讲解整个项目**。
>
> **教学要求**：
> 1. **不要一次性输出全部内容！** 请先展示下面的“7 讲教学路线图”，然后从**第 1 讲**开始，每次只讲 **1 个模块**。
> 2. 每讲遵循 **“大白话直觉 / 生活类比 $\rightarrow$ 核心问题与为什么这么做 $\rightarrow$ 精确数学公式或算法流程 $\rightarrow$ 对应到代码的工程实现 $\rightarrow$ 审稿人/面试官常问的 1~2 个关键追问”** 的节奏。
> 3. 每讲结束后停下来，用 1~2 句提问确认用户是否听懂、是否需要展开公式推导或代码细节，等用户回复后再进入下一讲。
> 4. 严格以本文档中的数据与实现为准，**不要编造本文档未提及的模块**（例如：当前锁版 Stage B **完全没有**使用神经网络 / LiteCut Student 推理，不要误讲成 GNN/MLP 项目）。

---

## 推荐教学路线图（共 7 讲）

1. **第 1 讲：项目背景与大局观** —— 什么是 AIG 逻辑重写、工艺映射（Technology Mapping）与关键路径延迟？传统 CPU 工具（ABC）和局部贪心重写卡在哪里？我们的研究目标是什么？
2. **第 2 讲：底座 Stage A 与范式跃迁到 Stage B** —— 为什么需要“快慢双循环”？外层如何做分层预筛、4 条硬不变式无冲突区域划分（GWMIN）与帕累托菜单？
3. **第 3 讲：内层连续松弛与双斜率前向传播** —— 如何把离散的“选哪个重写模板”变成可微概率？什么是“标准单元驱动拐点”双斜率负载模型？实时微子图按层前向传播怎么算？
4. **第 4 讲：多目标 Loss 与双通路精确反向传播（核心创新）** —— ADP 无量纲归一化 Loss 长什么样？Path 1（到达时间/压摆）与 Path 2（共享扇出/PI 负相边）如何精确求导？为什么能做到 fp64 有限差分误差 $< 10^{-4}$？
5. **第 5 讲：从连续概率回到真实离散电路** —— 3 阶段退火、8 阈值硬前向线搜索、`StrashRebuild` 常量极性与跨区合并、后重建真图单调守卫与 `fallback-only` top-k=3 如何闭合“松弛 $\to$ 真图”落差？
6. **第 6 讲：CUDA GPU 工程实现与加速剖析** —— SOA 显存布局、单步 6 个轻量 CUDA 核函数流水线、为什么核心算法 `opt_core_s` 极快而端到端 `e2e_s` 受限于下游 CPU `map`？
7. **第 7 讲：实验结果全盘解读与顶会答辩防线** —— 4 张核心论文表格怎么读？为什么能稳赢 `menu-greedy`、`abc_resyn2`、`abc_dch` 和 `E-morphic (DAC'25)`？面对 `Stage A`、面积膨胀、盲测集 `ITC'99` 审稿人会怎么挑刺、我们怎么答？

---

## 一、项目定位与核心背景

### 1.1 一句话概括本项目
本项目（`CULS_LiteCut`，当前锁版 **Stage B v4 / `v4_knee_lam1`**）是一个 **GPU 原生的、端到端可微的多区域 AIG 逻辑重写引擎**。它在不调用任何神经网络推理的前提下，通过**无冲突区域划分 + 实时微子图可微时序代理 + Path 1/Path 2 双通路精确梯度反传 + 后重建真图单调守卫**，在 GPU 上让全图成百上千个重写区域联合协商，以显著降低下游真实工艺映射（ABC + ASAP7 7nm 标准单元库）后的全局关键路径延迟（Critical Delay）。

> **重要澄清（项目命名历史）**：仓库名虽保留 `CULS_LiteCut`，但最终锁版 Stage B 的候选生成与打分**100% 基于 4 输入 NPN 重写库与显式物理可微时序代理，零神经网络（未调用 LiteCut Student 推理）**。论文建议定位为：**GPU-Accelerated Differentiable Joint AIG Rewriting with Dual-Path Timing and Fanout-Load Gradients**。

### 1.2 EDA 前置概念速览
- **AIG（And-Inverter Graph，与非图）**：现代逻辑综合的标准中间表示。整个组合逻辑电路是一个有向无环图（DAG），节点只有 2 输入 AND 门，边上的标记位表示是否取反（Inverter）。
- **4-input Cut 重写（4-cut Rewriting）**：以电路中某个节点 $r$ 为根，找一个最多有 4 个输入叶子节点的局部子图（4-cut），计算它的 16 位布尔真值表，然后从预计算的 **NPN 等价类微图库** 中查找功能完全等价、但结构更浅或门数更少的新子图去替换原局部子图。
- **结构哈希（Strash，Structural Hashing）**：AIG 维护一张全局哈希表 `(fanin0, fanin1) -> node`。如果新建的 AND 门与图中已存在的某个门输入完全相同，就直接复用已有节点（称为 `strash hit`），不重复建门。
- **工艺映射（Technology Mapping）与最终真实指标**：AIG 优化完后，必须交由行业标准工具 **ABC** 映射到真实标准单元库（本项目使用 **ASAP7 7nm `.genlib` + Liberty 时序库**，执行 `map; topo; stime -p`），得到真实的：
  - **Delay（关键路径延迟，单位 ps）**：所有主输出（PO）中最慢的到达时间；
  - **Area（映射面积）**：所有映射后标准单元面积之和；
  - **ADP（Area-Delay Product）**：$\text{Area} \times \text{Delay}$，综合衡量速度与面积；
  - **100% 映射后功能等价性验证（Post-Map `cec -n`）**：把映射后的网表写出为 `post_map.aig`，与原始输入电路做组合等价性检验（Combinational Equivalence Checking），确保绝对没有改坏电路逻辑功能。

### 1.3 传统方法的痛点与我们的破局点
1. **传统 CPU 局部重写（如 ABC `rewrite` / `resyn2`）和一阶 GPU 贪心（我们的 Stage A）**：
   - 每次评估一个局部改写时，默认全图其他节点静止不动（“盲人摸象”）。
   - 当数百上千个改写同时回装时，**上游改写改变了下游多条路径的到达时间**，更致命的是**多个区域同时复用同一个共享节点（叶子或 `strash hit`）会引爆该节点的扇出负载（Fanout）和信号压摆（Slew）**，导致局部看起来提速、全局反而变慢。
2. **近期前沿全局搜索方法（如 E-graph 范式的 `E-morphic (DAC'25)`）**：
   - 虽然能跳出局部贪心，但在 CPU 上做大规模等价图饱和与 ILP/模拟退火提取耗时极长（几千秒级别，大电路频繁超时）。
3. **本项目的破局思路（Stage B）**：
   - 借鉴物理设计中的端到端可微时序优化（DAC'22）与离散连续松弛（ICCAD'24），把**“离散结构哈希耦合的 AIG 局部重写”**转化为**“外层 3 轮无冲突圈地备菜单 + 内层 GPU 25 步双通路精确可微梯度联合优化 + 多阈值硬前向与真图单调守卫”**。

---

## 二、总体架构：快慢双循环（Outer Slow Loop + Inner GPU Gradient Loop）

系统在单个 CLI 命令（`gpuls` 的 `rw4b --joint-grad`）中执行 **3 轮外层循环**（默认 `-r 3`）：

```text
[输入 AIG 电路]
       |
       v
=====================================================================================
                     外层慢循环 (Outer Loop: Round 1 -> 2 -> 3)

  [Step 1] 分层预筛 + 4 条硬不变式无冲突区域划分 (GWMIN) + 帕累托候选菜单
    * 复用 Stage A 的 GPU 12-slot 混合 4-cut 引擎与完整内部锥时序评估
    * 近临界/TNS 视野内放宽准入（允许加门提速）；深非关键区仅留省门候选 (da <= 0)
    * 用 GWMIN 独立集算法选出 M 个无冲突活跃区域 {R_1, ..., R_M}
    * 每个区域精选 2 <= K_m <= 5 个帕累托互补候选（含 k=0 no-op）
    * 一次性构建按层拓扑 DAG 与静态稀疏外部扇出增量表 (CSR)
                                       |
                                       v  (冻结活跃区域与紧凑微子图)
  +-------------------------------------------------------------------------------+
  | [Step 2] GPU 内层联合梯度循环 (Inner Loop: T = 25 steps，零动态显存分配)       |
  |   for t = 1 ... 25:                                                           |
  |     1. Softmax(z / tau_p) -> p；CSR 汇总全图期望扇出 E[fo]                    |
  |     2. 双斜率驱动拐点负载 (F_drive=4.0, w_low=0.25) + 实时微子图按层前向传播  |
  |     3. 计算 ADP 无量纲多目标 Loss (TNS + WNS + Area + Gini 离散化磁铁)        |
  |     4. 双通路精确反传: [Path 1: Arrival & Slew] + [Path 2: Dual-Slope FO/PI]  |
  |     5. Softmax Jacobian -> 单步限幅 Adam 更新 logits z + 3 阶段退火           |
  +-------------------------------------------------------------------------------+
                                       |
                                       v
  [Step 3] GPU 多阈值离散线搜索 + 真图 StrashRebuild 单调守卫 (fallback-only)
    * 扫描 8 个置信度阈值 theta in {0.35, 0.50, 0.65, 0.75, 0.85, 0.92, 0.96, 0.985}
    * 结合实时扇出尖峰守卫 (guardCb) 与硬 max 离散前向，按虚拟分保留 Top-K=3 方案
    * 依次执行真实 StrashRebuild (--fo-cap 0) 并在重建后的真图上重算硬代理延迟/门数：
      Rank 1 通过真图单调守卫且优于 no-op 则立即提交；仅当 Rank 1 失败才用 Rank 2/3 兜底
=====================================================================================
       |
       v
[输出优化后 AIG -> ABC ASAP7 工艺映射 (map; topo; stime -p) -> 映射后 cec -n 校验]
```

---

## 三、五大核心算法模块与精确数学模型

### 模块 1：外层无冲突区域划分（4 条硬不变式）与帕累托菜单

对每个候选区域 $R_m$（根节点为 $r_m$），严格区分三个节点集合：
- **严格删除内部集** $\text{remStrict}(R_m)$：改写后将被删掉的 MFFC 内部门（**不含根节点 $r_m$**）；
- **全改写集** $\text{remAll}(R_m) = \text{remStrict}(R_m) \cup \{r_m\}$；
- **外部引用集** $\text{Refs}(R_m) = \bigcup_{k=1}^{K_m-1}(\text{Leaves}_{m,k} \cup \text{Hits}_{m,k})$（所有非平凡候选用到的 4-cut 叶子与 `strash hit` 复用门）。

任意两个同时入选的活跃区域 $R_i \neq R_j$ 必须同时满足 **4 条硬性不变式**：
1. **改写区互不重叠**：$\text{remAll}(R_i) \cap \text{remAll}(R_j) = \emptyset$（特别是 $r_i \neq r_j$）。
2. **叶子与复用门双向保护**：$\text{remStrict}(R_i) \cap \text{Refs}(R_j) = \emptyset$ 且 $\text{remStrict}(R_j) \cap \text{Refs}(R_i) = \emptyset$，保证不会删掉别人要用到的叶子或复用门。
3. **同拓扑层竞态消除**：候选复用的 `strash hit` 节点 $h$ 严格满足 $\text{level}(h) < \text{level}(r_m)$，彻底消除 GPU 按层前向/反向核函数的同层读写竞态与组合环路。
4. **上下游串联与导线折叠守卫（关键硬核设计）**：允许上游活跃根 $r_1$ 作为下游活跃区域 $R_2$ 的输入叶子或复用门（实现多级路径实时联动）；但**一旦 $r_1$ 被任何下游活跃区域引用，就从 $R_1$ 的菜单中剔除 0 门“导线折叠（wire-fold）”候选**。这样就彻底消除了“扇出转移量依赖下游选择”的 $p_1 p_2$ 双线性交叉项，使静态稀疏 CSR 期望扇出表 **100% 线性精确**！

**帕累托多样化候选菜单（每区域 $2 \le K_m \le 5$ 个去重候选）**：
- $k=0$：**`no-op`**（保底不变）；
- $k=1$：**纯速项**（局部平滑降层最大）；
- $k=2$：**均衡项**（Stage A 规模无关 ADP 分最高）；
- $k=3$：**省门项**（$\Delta\text{AND}$ 最小且不显著恶化局部延迟）；
- $k=4$：**低扇出项**（对外部节点扇出正增量最小的提速候选）。

---

### 模块 2：连续松弛、双斜率驱动拐点负载与实时微子图前向传播

#### 2.1 概率松弛与防自污染期望扇出
每个区域 $R_m$ 维护连续 logits $z_{m,k}$，经温度 $\tau_p$ 的 Softmax 得到概率：
$$p_{m,k} = \frac{\exp(z_{m,k}/\tau_p)}{\sum_{j=0}^{K_m-1} \exp(z_{m,j}/\tau_p)}$$

全图期望扇出通过稀疏 CSR 表线性汇总：
$$\mathbb{E}[\text{fo}(u)] = \text{fo}_{\text{base}}(u) + \sum_{m,k} p_{m,k} \cdot \Delta\text{fo}_{m,k}(u)$$
- **相位感知统一存储（`pi_phase_aware`）**：对内部 AND 门（$u > N_{\text{PI}}$）存总扇出 $\mathbb{E}[\text{fo}(u)]$（系数 $\alpha = 0.20$）；对主输入 PI（$1 \le u \le N_{\text{PI}}$）存反相器驱动的**负相扇出** $\mathbb{E}[\text{negFo}(u)]$（系数 $\alpha_{\text{pi}} = 0.10$；正相 PI 边延迟和 Slew 恒为 $0$）。
- **防自污染记账**：$\Delta\text{fo}_{m,k}(u)$ 只统计对外部存活节点 $u \notin \text{remStrict}(R_m)$ 的净变化，绝不扣减将被删掉的内部门的扇出，防止 `no-op` 分支因为内部门扇出缩水而产生“虚假加速”。

#### 2.2 双斜率“标准单元驱动拐点”负载模型（v4 核心升级）
- **物理动机**：现代标准单元库（如 ASAP7）在名义扇出（$1 \le \text{fo} \le 4$）内可以通过倍驱单元（`x1/x2/x4`）低代价吸收负载；只有当 $\text{fo} > 4$ 时才跨越驱动拐点，触发缓冲树裂变或陡峭电容/压摆恶化。旧版 v3 用单斜率 $\text{SoftPlus}(\mathbb{E}[\text{fo}]-1)$ 把 $\text{fo}:1\to 2$ 和 $\text{fo}:6\to 7$ 等权惩罚，过度扼杀了正常的近临界重构。
- **双斜率光滑有效负载公式**（默认 $F_{\text{drive}} = 4.0,\; w_{\text{low}} = 0.25,\; \tau_{\text{fo}} = 0.10$）：
$$\text{load}_{\text{eff}}(u) = w_{\text{low}}\,\text{SoftPlus}_{\tau_{\text{fo}}}\!\big(\mathbb{E}[\text{fo}(u)] - 1\big) + (1 - w_{\text{low}})\,\text{SoftPlus}_{\tau_{\text{fo}}}\!\big(\mathbb{E}[\text{fo}(u)] - F_{\text{drive}}\big)$$
其一阶导数全程光滑有界：
$$\sigma_{\text{eff}}(u) = w_{\text{low}}\,\text{sigmoid}\!\left(\frac{\mathbb{E}[\text{fo}(u)] - 1}{\tau_{\text{fo}}}\right) + (1 - w_{\text{low}})\,\text{sigmoid}\!\left(\frac{\mathbb{E}[\text{fo}(u)] - F_{\text{drive}}}{\tau_{\text{fo}}}\right)$$
- **两阶段口径边界（诚实披露）**：外层候选菜单预筛（`evaluateNode4BMenuKernel`）和离散线搜索实时扇出尖峰守卫（`guardCb`）保持保守单斜率包络 $\max(0, \text{fo}-1)$；内层可微前反向、离散硬前向、候选微子图内部门静态负载（`SubGate.load`）及后重建真图校验（`computeHostHardDelay`）统一使用双斜率驱动拐点模型。

#### 2.3 按拓扑层实时微子图前向传播
按拓扑层 `Level 1 .. L` 逐层并行推进：
- **普通门 $v \notin \mathcal{R}$**：用光滑最大值 $\text{LSE}_\gamma$ 合并左右扇入到达时间与 Slew（$\beta = 0.005$）：
  $$a_{\text{in}}(v) = \text{LSE}_\gamma(\tilde{a}(l_0), \tilde{a}(l_1)), \qquad s_{\text{in}}(v) = \text{LSE}_{\gamma_s}(\tilde{s}(l_0), \tilde{s}(l_1))$$
  $$a(v) = a_{\text{in}}(v) + 1 + \alpha \cdot \text{load}_{\text{eff}}(v)\big(1 + \beta \cdot s_{\text{in}}(v)\big), \qquad s(v) = \text{load}_{\text{eff}}(v)$$
- **活跃区域根节点 $r_m \in \mathcal{R}$**：对每个候选 $k$ 实时遍历其紧凑 NPN 微子图（最多 `kGradMaxSubGates = 12` 个新建内部门，复用的 `strash hit` 直接读实时到达时间/Slew），得到 $(a_{m,k}, s^{\text{out}}_{m,k})$ 后做概率混合：
  $$a(r_m) = \sum_{k=0}^{K_m-1} p_{m,k}\, a_{m,k}, \qquad s(r_m) = \sum_{k=0}^{K_m-1} p_{m,k}\, s^{\text{out}}_{m,k}$$

---

### 模块 3：物理 ADP 量纲对齐的多目标 Loss 与 3 阶段退火

所有分项严格对齐 $\log(\text{ADP}) = \log D + \log A$ 的一阶无量纲尺度（跨 500 门至 30 万门电路无需重调超参）：
$$\mathcal{L}(\mathbf{z}) = \underbrace{t_1 \cdot \frac{\text{TNS}_\gamma(\mathbf{z})}{D_0} + t_2 \cdot \frac{\text{WNS}_\gamma(\mathbf{z})}{D_0}}_{\text{多路径平滑时序收益}} + \underbrace{\lambda_{\text{area}} \cdot \frac{\sum_{m,k} p_{m,k}\,\Delta\text{AND}_{m,k}}{|V_0|}}_{\text{规模无关面积代价}} + \underbrace{\frac{\lambda_{\text{disc}}}{|V_0|}\sum_{m=1}^{M}\left(1 - \sum_{k=0}^{K_m-1} p_{m,k}^2\right)}_{\text{Gini 离散化磁铁}}$$
（代码中还保留可选线性扇出净增惩罚 $\lambda_{\text{fo}}$ 与离线 ASAP7 面积标定 `--tech-area-cal`，锁版均默认关闭。）

- **WNS 与近临界归一化 TNS**：$\text{WNS}_\gamma = \text{LSE}_{\gamma_{\text{po}}}(\{a_{\text{po}}\})$；$\text{TNS}_\gamma = \frac{1}{|\text{PO}_{\text{norm}}|}\sum_{\text{po}} \text{SoftPlus}_{\gamma_{\text{po}}}(a_{\text{po}} - 0.85 D_0)$，分母固定为初始近临界 PO 数量，防止被成千上万个无关快输出稀释。
- **3 阶段退火调度（$T=25$ 步，总时序权重 $w=2.0$，锁版 $\lambda_{\text{area}}=1.0, \lambda_{\text{disc,max}}=0.30, \tau_{p,\text{final}}=0.45$）**：
  - **阶段 1（$t=1\dots 10$，全局协商期）**：$(t_1/w, t_2/w)=(0.85, 0.15)$ 重 TNS，$\tau_p=1.0,\; \lambda_{\text{disc}}=0$，自由压平多条近临界路径；
  - **阶段 2（$t=11\dots 18$，瓶颈聚焦期）**：线性过渡至 $(0.40, 0.60)$，$\tau_p\to 0.70$，磁铁渐启；
  - **阶段 3（$t=19\dots 25$，离散收网期）**：线性过渡至 $(0.25, 0.75)$ 重 WNS，$\tau_p\to 0.45,\; \lambda_{\text{disc}}\to 0.30$，将摇摆概率吸向近 one-hot。

---

### 模块 4：双通路完整精确链式法则反向传播（核心创新）

1. **Path 1（逆拓扑按层反传到达时间与 Slew 伴随梯度）**：
   - 从 PO 端计算 $\partial \mathcal{L} / \partial a_{\text{po}}$ 出发，按 `Level L .. 1` 逆序利用前向缓存的 LSE 权重，将到达时间梯度 $g_a(v)$ 与 Slew 耦合梯度 $g_s(v)$ 精确反传给普通门、活跃根微子图内部门、以及主输入负相边累加器 $(g^{\text{neg}}_a, g^{\text{neg}}_s)$。
2. **Path 2（全图共享节点期望扇出总梯度 $g_{\text{fo}}(u) = \frac{\partial \mathcal{L}}{\partial \mathbb{E}[\text{fo}(u)]}$）**：
   - **普通内部 AND 门**：$g_{\text{fo}}(u) = \sigma_{\text{eff}}(u)\big[g_a(u)\alpha(1 + \beta s_{\text{in}}(u)) + g_s(u)\big]$
   - **活跃区域根节点**（按非导线折叠候选加权）：$g_{\text{fo}}(r_m) = \sigma_{\text{eff}}(r_m)\sum_{k\notin\text{wire}} p_{m,k}\big[g_a(r_m)\alpha(1 + \beta s^{\text{in}}_{m,k}(rt)) + g_s(r_m)\big]$
   - **主输入 PI 负相边**：$g_{\text{fo}}(u) = \sigma_{\text{eff}}(u)\big[g^{\text{neg}}_a(u)\alpha_{\text{pi}} + g^{\text{neg}}_s(u)\big]$
3. **合成候选概率梯度与 Softmax Jacobian**：
   $$g_{p,m,k} = \underbrace{g_a(r_m) a_{m,k} + g_s(r_m) s^{\text{out}}_{m,k}}_{\text{Path 1 直接时序/压摆贡献}} + \underbrace{\sum_u g_{\text{fo}}(u)\Delta\text{fo}_{m,k}(u)}_{\text{Path 2 跨区共享扇出投诉反传}} + \underbrace{\frac{\lambda_{\text{area}}}{|V_0|}\Delta\text{AND}_{m,k}}_{\text{面积项}} - \underbrace{\frac{2\lambda_{\text{disc}}}{|V_0|} p_{m,k}}_{\text{Gini 磁铁}}$$
   再经 Softmax Jacobian 得 $\frac{\partial \mathcal{L}}{\partial z_{m,k}}$，并用单步硬裁剪 $|\Delta z_{m,k}| \le 0.35$ 的 Adam（`lr=0.20`，`no-op` 初始偏置 `z0=2.5`）更新。
4. **硬核数学校验**：内建双精度有限差分检验 `--grad-check`，在多电路、双温度点下覆盖全部普通门、PI 负相边、strash hit 与导线折叠，**6/6 全部通过且全局 L2 相对误差 $< 10^{-4}$**。

---

### 模块 5：从连续松弛到真实离散 AIG 的三阶闭环保障

因为连续松弛是 Mean-Field 一阶近似，且内层静态微子图未建模跨区域新建门之间的 `strash` 合并，必须通过三道闭环防线落回真实电路：
1. **8 阈值硬 $\max$ 离散线搜索 + 扇出尖峰守卫**：对每个活跃区域在**非 `no-op` 候选（$k \ge 1$）**中取概率最高者 $k^*_m$；扫描 $\theta \in \{0.35, 0.50, 0.65, 0.75, 0.85, 0.92, 0.96, 0.985\}$，仅当 $p_{m,k^*_m} \ge \theta$ 时采用 $k^*_m$，否则回退为 `no-op`，同时经 `guardCb` 拦截单节点扇出剧增，按虚拟离散 ADP 分保留最多前 `Top-K = 3` 个互异提案。
2. **干净的 `StrashRebuild (--fo-cap 0)`**：统一内部常量极性（`lit 0 = CONST_TRUE, lit 1 = CONST_FALSE`），完成跨区结构哈希合并与死锥清理，严格对齐 ABC 语义。
3. **后重建真图单调守卫 + `fallback-only` 提交**：在**实际重建后的真图**上重新计算双斜率硬延迟 `rebuiltDelay` 与真实净门数变化 $\Delta\text{AND}_{\text{real}}$。Rank 1 只要满足单调守卫（`rebuiltDelay <= D_0 + tol`）且真实分 `< -1e-7` 就立即提交；仅当 Rank 1 在真图上越界或劣于 `no-op` 时才依次用 Rank 2/3 兜底；全败则 `REBUILD_REVERT` 安全早停。

---

## 四、CUDA GPU 工程实现与代码地图

### 4.1 关键源码与脚本位置
- **C++/CUDA 核心**：
  - `projects/culs/src/algorithms/rw4b.h` / `rw4b.cu`：Stage A 与 Stage B 外层 12-slot cut 提取、GWMIN 选区、帕累托菜单、离散守卫、`StrashRebuild` 及后重建校验。
  - `projects/culs/src/algorithms/rw4b_grad.h` / `rw4b_grad.cu`：Stage B 内层 GPU 联合梯度求解器（6 核函数流水线、fp64 `--grad-check`、多阈值硬前向搜索）。
  - `projects/culs/src/aig_manager.h` / `aig_manager.cu`：GPU AIG 数据管理与 AIGER 读写。
- **评测与制表脚本**：`scripts/step47_codex_unified_eval.py`（统一评测底座）、`step51`–`step54`（v4 全集、盲测、SOP 同步与冻结总包生成）。
- **冻结论文终表**：`docs/paper_v4_frozen/README.md` 及 `table1`–`table4` CSV。

### 4.2 内层单步 6 个轻量 CUDA 核函数流水线（SOA 扁平显存布局，零动态分配）
1. `k_init_exp_fo` + `k_softmax_and_exp_fo`：算 $p_{m,k}$ 并按 CSR `atomicAdd` 汇总全图 `d_expFo`；
2. `k_fwd_level`（按 `Level 1 .. L` 启动）：普通门与活跃根微子图实时前向，缓存 LSE 权重；
3. `k_loss_and_po_grad`：归约 WNS/TNS/Loss，初始化 PO 端伴随梯度；
4. `k_bwd_level`（逆序 `Level L .. 1` 启动）：沿缓存权重精确分发 Path 1 伴随梯度；
5. `k_fanout_grad`：按三类节点公式并行计算 Path 2 全图扇出偏导 `d_gFo`；
6. `k_region_grad_and_adam`：每线程 1 个区域，收割 CSR 扇出梯度，合成完整 4 项梯度并执行限幅 Adam。

---

## 五、冻结版实验结果全览（`v4_knee_lam1`，100% 映射后 `cec -n` PASS）

所有实验均使用同一 **ASAP7 7nm 工艺映射（`map; topo; stime -p`）** 与 **100% 映射后 `post_map.aig` `cec -n` 等价验证**。
- **`opt_core_s`**：严格对称的纯优化算法耗时（GPU `rw4b SUMMARY total` [+ `dch_s`] vs ABC 会话内纯优化耗时）；
- **`e2e_s`**：完整端到端耗时（含进程启动、I/O 与下游 CPU ABC `map; topo; stime -p`）。

### 表 1：主评测套件（`ALL_159_UNIQUE` = `STD4 98` + `EPFL 19` + `ISCAS89 29` + `Ext24 24`，SHA-256 去重后 N=159 唯一 AIG）

| 套件 | N | 方法 | Delay GM | Delay Med | Area GM | ADP GM | `opt_core_s` | `e2e_s` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`ALL_159_UNIQUE`** | 159 | `abc_resyn2` | `-20.98%` | `-19.26%` | `-8.56%` | `-27.74%` | `158.4s` | `607.3s` |
| `ALL_159_UNIQUE` | 159 | `abc_dch` | `-20.75%` | `-19.36%` | `-10.34%` | `-28.94%` | `437.1s` | `1958.3s` |
| `ALL_159_UNIQUE` | 159 | `abc_resyn2_dch` | `-24.22%` | `-20.05%` | `-11.56%` | `-32.98%` | `517.9s` | `1623.0s` |
| `ALL_159_UNIQUE` | 159 | `stageA_fixed` (一阶GPU) | `-21.51%` | `-22.36%` | `+7.47%` | `-15.64%` | `36.1s` | `604.3s` |
| `ALL_159_UNIQUE` | 159 | `stageB_menu_greedy` (无梯度) | `-18.40%` | `-18.81%` | `+6.20%` | `-13.33%` | `36.8s` | `588.1s` |
| **`ALL_159_UNIQUE`** | 159 | **`stageB_v4 (locked)`** | **`-23.26%`** | `-21.71%` | `+5.56%` | **`-18.99%`** | **`51.6s`** | `593.4s` |
| `ALL_159_UNIQUE` | 159 | `stageA + dch` | `-24.83%` | `-23.11%` | `-4.42%` | `-28.15%` | `491.0s` | `2026.7s` |
| **`ALL_159_UNIQUE`** | 159 | **`stageB_v4 + dch (locked)`** | **`-23.84%`** | `-22.43%` | **`-5.82%`** | **`-28.27%`** | `503.7s` | `1982.0s` |
| `STD4` | 98 | `abc_resyn2` | `-24.92%` | `-23.43%` | `-4.72%` | `-28.46%` | `153.2s` | `534.1s` |
| `STD4` | 98 | `stageA_fixed` | `-21.30%` | `-21.55%` | `+8.14%` | `-14.89%` | `33.6s` | `519.9s` |
| **`STD4`** | 98 | **`stageB_v4 (locked)`** | **`-25.15%`** | **`-23.74%`** | `+7.26%` | **`-19.72%`** | **`48.1s`** | `520.1s` |
| `EPFL` | 19 | `abc_resyn2` | `-18.35%` | `-11.70%` | `-1.79%` | `-19.81%` | `19.9s` | `64.5s` |
| `EPFL` | 19 | `stageA_fixed` | `-24.25%` | `-19.87%` | `+29.00%` | `-2.28%` | `6.5s` | `67.4s` |
| **`EPFL`** | 19 | **`stageB_v4 (locked)`** | **`-25.42%`** | **`-23.74%`** | `+23.45%` | `-7.93%` | **`15.2s`** | `71.3s` |
| **`EPFL`** | 19 | **`stageB_v4 + dch (locked)`** | **`-25.98%`** | **`-24.65%`** | `+9.24%` | **`-19.14%`** | `75.6s` | `195.7s` |
| `ISCAS89` | 29 | `abc_resyn2` / `stageA` / **`stageB_v4`** | `-11.07%` / `-20.36%` / **`-17.48%`** | `-10.03%` / `-21.28%` / `-17.60%` | `-10.30%` / `+9.96%` / `+4.55%` | `-20.23%` / `-12.43%` / `-13.72%` | `3.0s` / `1.3s` / **`1.5s`** | `40.2s` / `40.8s` / `34.4s` |
| `Ext24` | 24 | `abc_resyn2` / `stageA` / **`stageB_v4`** | `-16.56%` / `-25.84%` / **`-24.88%`** | `-13.70%` / `-23.71%` / `-23.32%` | `-18.56%` / `+1.09%` / `+1.05%` | `-32.05%` / `-25.04%` / `-24.09%` | `1.6s` / `0.8s` / **`1.4s`** | `25.0s` / `31.3s` / `28.8s` |

> **关键配对统计**：
> - **`stageB_v4` vs 同菜单无梯度 `stageB_menu_greedy`**：Delay `-23.59%` vs `-18.68%`（W/L/T `93/61/7`, $p = 9.06 \times 10^{-4}$），严格证明增益来自**联合梯度**而非候选菜单！
> - **`stageB_v4` vs `stageA_fixed`**：`ALL_161` ADP `-19.03%` vs `-15.66%`（$p = 0.0449$）；`STD4` Delay `-25.15%` vs `-21.30%`（$+3.85\text{ pp}$），ADP $p = 0.0407$；`EPFL + dch` ADP `-19.14%` vs `-9.99%`（$p = 0.0159$）。
> - **核心加速比**：`ALL_161` `opt_core_s` 相对 `abc_resyn2` 快 **3.06×**、相对 `abc_dch` 快 **8.42×**、相对 `abc_resyn2_dch` 快 **9.98×**。

### 表 2：输入独立外部复评（`ITC'99`, N = 28/28，与 `ALL_159_UNIQUE` SHA-256 零交集）
| 方法 | Delay GM | Area GM | ADP GM | vs `orig` | `e2e_s` |
|---|---:|---:|---:|---:|---:|
| `abc_resyn2` | `-10.47%` | `-10.62%` | `-19.98%` | `22/28` | `146.9s` |
| `abc_dch` / `abc_resyn2_dch` | `+1.05%` / `-1.97%` | `-16.70%` / `-17.50%` | `-15.83%` / `-19.12%` | `12/28` / `13/28` | `597.8s` / `393.6s` |
| `stageA_fixed` | `-9.64%` | `+2.48%` | `-7.40%` | `21/28` | `151.4s` |
| `stageB_menu_greedy` | `-1.07%` | `+1.86%` | `+0.78%` | `14/28` | `138.5s` |
| `stageB_v3 (ref)` | `-11.70%` | `+2.00%` | `-9.93%` | `23/28` | `141.7s` |
| **`stageB_v4 (locked)`** | **`-9.03%`** | **`+1.08%`** | **`-8.05%`** | `22/28` | `133.6s` |
| `stageB_v4 + dch` | `+2.66%` | `-14.39%` | `-12.11%` | `16/28` | `508.0s` |

> 盲测中 `stageB_v4` 显著战胜无梯度 `menu-greedy`（ADP $p=0.0451$），面积开销仅 `+1.08%`；所有 `+dch` 流在 `ITC'99` 上均正延迟退化（连官方 `abc_dch` 也为 `+1.05%`），属于 ABC `dch+map` 在中小控制电路上的固有现象。

### 表 3：核心消融、同二进制 4 组严格归因（Job `67227`）与 Pareto 旋钮（`ALL_159_UNIQUE`）
1. **同二进制 4 组严格机制归因（完全相同的新编 `gpuls` 二进制、同菜单、同 `fallback top-k=3`、`636/636` 映射后 `cec -n` PASS）**：
   - `v4_menu_greedy`（无梯度）：Delay `-18.13%` / Area `+6.20%` / ADP `-13.05%` / `opt_core_s 29.3s`
   - `v4_no_fo_grad`（**仅 Path 1**，关闭 Path 2）：Delay `-18.72%` / Area `+5.71%` / ADP `-14.08%`（vs `menu_greedy` 仅 `-0.72%`, $p=0.781$，**单靠 Path 1 几乎打不赢贪心**）
   - `v4_single_slope`（Path 1 + 单斜率 Path 2 + 同 `fallback`）：Delay `-21.75%` / Area `+6.18%` / ADP `-16.91%`
   - **`v4_full`（完整锁版：Path 1 + 双斜率驱动拐点 Path 2 + `fallback`）**：Delay **`-23.30%`** / Area **`+5.49%`** / ADP **`-19.09%`** / `opt_core_s 55.2s`
   - **同二进制逐层配对检验**：
     - 完整联合梯度（`v4_full` vs `v4_menu_greedy`）：`ALL_159` Delay `-6.32%`（`94/58/7`, $p=4.10\times 10^{-4}$）、ADP `-6.95%`（$p=1.26\times 10^{-4}$）；`STD4` Delay `-10.18%`（$p=4.25\times 10^{-5}$）。
     - **纯 Path 2 扇出伴随（`v4_full` vs `v4_no_fo_grad`）**：`ALL_159` Delay **`-5.64%`**（`93/55/11`, **$p=2.52\times 10^{-4}$**）、ADP `-5.83%`（**$p=1.20\times 10^{-4}$**）；`STD4` Delay **`-9.53%`**（**$p=2.60\times 10^{-6}$**）——严格证明 Path 2 跨区共享扇出反传是核心胜负手！
     - **纯双斜率驱动拐点（`v4_full` vs `v4_single_slope`）**：`ALL_159` Delay `-1.98%` / ADP `-2.62%`；`STD4` ADP **`-3.75%`**（`53/41/4`, **$p=0.0404$**）。
2. **Delay–Area Pareto 旋钮**：`v4_tight (lam=2.0)` 可将 `ALL_159` 面积压至 **`+3.42%`**（Delay `-20.82%` / ADP `-18.11%`），`v4_full (lam=1.0)` 为默认主力（Delay `-23.26%~-23.30%` / Area `+5.49%~+5.56%` / ADP `-18.99%~-19.09%`）。

### 表 4：与顶会 SOTA `E-morphic (DAC'25)` 的双口径对决（`EPFL`）
1. **裸跑协议（无 SOP 预处理，严格公共 N=14/19，E-morphic 在 5 张大电路超时）**：
   - `emorphic_only`：Delay `-4.97%` / Area `+10.36%` / ADP `+4.87%` / `opt_core_s 2311.0s` / `e2e_s 2332.8s`
   - **`stageB_v4 (locked)`**：Delay **`-25.75%`** / Area `+16.92%` / ADP **`-13.19%`** / **`opt_core_s 2.2s`（快 1050×）** / **`e2e_s 24.2s`（快 96×）**
   - **`stageB_v4 + dch`**：Delay **`-28.60%`** / Area **`+3.67%`** / ADP **`-25.98%`** / `opt_core_s 11.0s` / `e2e_s 45.6s`
2. **E-morphic SOP 主场协议（严格公共 N=13/19，全部先做相同的 SOP 预处理）**：
   - `SOP_Baseline`：vs `orig` Delay `-34.40%` / ADP `-21.29%` / `e2e 92.1s`
   - `SOP + E-morphic`：相对 `SOP_Base` **退化 `+9.82%`**（vs `orig -27.96%`）/ `extra_opt_s 3008.1s`
   - **`SOP + Stage B (v4_knee_lam1)`**：相对 `SOP_Base` **再降 `-12.79%`**（W/L/T `10/2/1`, $p=3.42\times 10^{-3}$；vs `orig` 达 **`-42.79%` Delay / `-31.68%` ADP**）/ **`extra_opt_s 20.5s`（快 147×）**
3. **更大样本 `N=17/19`**：`SOP + Stage B (v4)` 相对 `SOP_Base` 稳定再降 `-11.21%` Delay、`-5.40%` Area、`-16.01%` ADP（$p=2.14\times 10^{-3}$）。

---

## 六、客观看待优势、边界与审稿人常见追问

1. **为什么定位为“纯 4-cut 重写算子引擎”而非“替代 `resyn2` 的全能流”？**
   - `resyn2` 是包含 `balance + refactor + resub + rewrite` 的 10 步异构多算子脚本，天然擅长全局面积压缩（所以 `resyn2` 面积为 `-8.45%`）；我们是**纯 3 轮 4-cut 局部重写算子**，单算子延迟压过完整 `resyn2`（`ALL_161`: `-23.59%` vs `-20.87%`；`EPFL`: `-25.42%` vs `-18.35%`），且与 `dch`、`SOP` 等粗粒度重构**高度正交互补**。
2. **为什么在 `ISCAS89` / `Ext24` / `ITC'99` 中小控制电路上与 `Stage A` 接近？**
   - 这叫 **Regime Analysis（电路规模与耦合度分域规律）**：中小控制电路活跃区冲突少，一阶单步敏感度（Stage A）已足够准，而 Stage B 的双斜率面积/扇出权衡更保守（所以 Stage B 面积膨胀始终远低于 Stage A）；到了深层高扇出拥塞的大电路（`STD4`、`EPFL`、`SOP+StageB`），多区域联合梯度才能释放出单步贪心看不到的跨区协同收益。
3. **为什么端到端 `e2e_s` 与 `abc_resyn2` 接近（`595.9s` vs `609.1s`）？**
   - 因为 161 张电路的端到端时间里，有 **86%（约 512s）耗在下游未 GPU 化的单电路 CPU ABC `map; topo; stime -p`** 上；单看优化阶段 `opt_core_s`，GPU 求解器比 `abc_resyn2` 快 **3×**、比 `abc_dch` 快 **8.4×**、比 `E-morphic` 快 **147×–1050×**。
4. **已知局限与未来工作**：
   - 工艺映射器会把跨 4-cut 边界的多个 AND 折叠进复合标准单元（`AOI21`/`OAI22`/`MAJ`），导致原始 AIG 门数与映射面积存在一定落差（我们尝试过离线 4-cut 模板面积标定 `--tech-area-cal`，但因跨 cut 边界效应收益不稳定，故锁版默认关闭，留作未来的“可微超门覆盖面积代理”方向）。
   - 当前聚焦组合锥重写（排除了 5 张基线普遍超时/退化的极端电路如 `hyp`），跨寄存器时序重定时（Sequential Retiming）留作未来工作。
