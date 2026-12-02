# CULS LiteCut 研究工作区

当前工作分支为 `work/4b-review-opt`，聚焦于 **基于 GPU 加速的全局可微时序代理与跨 MFFC 联合梯度 AIG Rewrite 优化（Stage A / Stage B）**。

## 核心文档与最新进展

- **GPU 联合梯度优化设计（Stage A & Stage B）**：[docs/stage_b_gpu.md](docs/stage_b_gpu.md)
- **Codex 审计修复后统一口径论文终表（非 `forgeEDA` 177 电路 × 11 方法，单一脚本自动生成）**：[docs/StageB_统一口径论文终表_非forgeEDA.md](docs/StageB_统一口径论文终表_非forgeEDA.md)
- **历史全 5 套件（含 `forgeEDA`）评测汇总**：[docs/StageB_全五数据集对比与论文选集分析.md](docs/StageB_全五数据集对比与论文选集分析.md)
- **P0/P1 修复与收口执行记录（Phase 0–6 & Route A）**：[docs/StageB_下轮执行计划_P0P1修复与重评测.md](docs/StageB_下轮执行计划_P0P1修复与重评测.md)
- **Phase 3 根因诊断与后续决策方案**：[docs/Phase3决策_Path2根因诊断与下轮方案.md](docs/Phase3决策_Path2根因诊断与下轮方案.md)
- **代理对齐逐轮诊断分支**：`diag/proxy-vs-real`（含 `docs/StageB_代理对齐诊断报告.md` 与 890 电路逐轮分析图）
- **历史阶段归档**：
  - AIG 层 level 加权探索：[analysis/level_weighted/](analysis/level_weighted/)
  - 早期 CPU 联合优化证据：[analysis/paper_joint_evidence/README.md](analysis/paper_joint_evidence/README.md)

## 目录说明

| 目录 / 文件 | 内容 |
|---|---|
| `projects/CULS/` | GPU AIG Rewrite 核心实现（含 `rw4b.cu`、`rw4b_grad.cu`、Stage A / Stage B 求解器与确定性/梯度检验开关） |
| `docs/` | 设计文档、评测报告、执行计划与背景说明（`WORK_HISTORY.md`、`PROJECT_MAP.md`、`KNOWN_LIMITATIONS.md`、`OPERATIONS.md`） |
| `scripts/` | 运行目录准备（`prepare_run.py`）、评测驱动（含 Phase 0–5 全量评测脚本）与基线校验（`verify_import.py`） |
| `global_timing/`、`tests/` | Python 辅助分析模块与单元测试 |
| `third_party/abc/`、`legacy/`、`history/`、`framework/` | 干净 ABC 基线及历史参考源码 |
| `evidence/`、`provenance/` | 初始 Gate1–Gate3F 历史小证据与文件哈希溯源（只读保留） |
| `config/`、`benchmark905_manifest.json` | 工作区路径/资源配置与全量电路清单 |
| `open-sourceDataset/` | 5 套件 905 个 AIG/AAG 电路数据集（Git 忽略） |

## 运行与管理规范

- **源码工作区**：`/home/wushangge/CULS_LiteCut`
- **数据与运行根目录**：`/data/wushangge/CULS_LiteCut`（编译、大规模导出、实验和输出均须通过 `scripts/prepare_run.py` 在 `/data` 下独立运行目录通过 Slurm 执行，详见 [docs/OPERATIONS.md](docs/OPERATIONS.md) 与 [AGENTS.md](AGENTS.md)）。
- **版本边界**：旧锁版 `stageb-v1-locked`（`e75624e1`）为 P0/P1 修复前基线；修复后主版本在 `work/4b-review-opt` 上以独立新 tag 标记，两套结果不混列。
- **盲测集红线**：外部 24 电路盲测集（`panel.json`）仅用于方法与参数完全冻结后的最终一次性验证，开发与调参阶段严禁读取或统计。
- **基础背景文档**：[已有科研工作整理](docs/WORK_HISTORY.md) · [代码职责与数据流](docs/PROJECT_MAP.md) · [结论边界与已知问题](docs/KNOWN_LIMITATIONS.md)
