# CULS_LiteCut — Stage B v4 (Submission-Ready)

GPU-accelerated global differentiable timing-aware AIG rewriting (`Stage B v4`, locked default `v4_knee_lam1`) with dual-slope Path 2 fanout-load coupling, post-rebuild monotonicity guard, and fallback-only discrete shortlist selection.

## Frozen Paper Results & Core Docs

- **Frozen Submission Tables (Markdown + 4 CSVs, unified `v4_knee_lam1`)**: [docs/paper_v4_frozen/README.md](docs/paper_v4_frozen/README.md)
  - Table 1 (`ALL_161_DEDUP` & 4 sub-suites, single + `+dch`): [table1_all161_main.csv](docs/paper_v4_frozen/table1_all161_main.csv)
  - Table 2 (`ITC'99` N=28 zero-leakage one-shot blind test): [table2_itc99_blind28.csv](docs/paper_v4_frozen/table2_itc99_blind28.csv)
  - Table 3 (Core ablation & Delay–Area Pareto tiers, fp64 `--grad-check` 6/6 PASS `<1e-4`): [table3_ablation_pareto.csv](docs/paper_v4_frozen/table3_ablation_pareto.csv)
  - Table 4 (`EPFL` vs `E-morphic (DAC'25)` dual-protocol showdown): [table4_epfl_emorphic_dual.csv](docs/paper_v4_frozen/table4_epfl_emorphic_dual.csv)
- **Algorithm Design & GPU Implementation**: [docs/stage_b_gpu.md](docs/stage_b_gpu.md)
- **Delay–Area Pareto Curve**: [docs/figures/step48/pareto_delay_area.png](docs/figures/step48/pareto_delay_area.png)
- **v3 Unified Baseline Tables (Reference)**: [docs/StageB_统一口径论文终表_非forgeEDA.md](docs/StageB_统一口径论文终表_非forgeEDA.md)
- **Background & Operations**: [WORK_HISTORY.md](docs/WORK_HISTORY.md) · [PROJECT_MAP.md](docs/PROJECT_MAP.md) · [KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md) · [OPERATIONS.md](docs/OPERATIONS.md)

## Locked Default Configuration (`v4_knee_lam1`)

```bash
rw4b -r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 \
     --grad-lam-area 1.0 --fo-drive-knee 4.0 --fo-low-weight 0.25 \
     --rebuild-top-k 3 --rebuild-top-k-mode fallback
```

## Repository Layout

| Path | Description |
|---|---|
| `projects/culs/` | GPU AIG Rewrite C++/CUDA core (`rw4b.cu`, `rw4b_grad.cu`, `asap7_npn_area.inc`, CLI) |
| `global_timing/` | Unified ABC Liberty (`ASAP7`) timing parser and post-map `cec -n` evaluator |
| `scripts/` | Immutable run staging (`prepare_run.py`) and final v4 evaluation & table generation pipeline (`step47`–`step54`, `calibrate_asap7_npn_area.py`) |
| `docs/paper_v4_frozen/` | Frozen paper tables (Markdown + CSV) generated directly from Slurm outputs |
| `tests/` | Unit tests |
| `evidence/`, `provenance/` | Reviewed historical baseline evidence and provenance hashes (read-only) |
| `third_party/`, `config/` | Clean ABC reference source and workspace config |

## Workspace & Slurm Rules

- Source repository: `/home/wushangge/CULS_LiteCut`
- Data & execution root: `/data/wushangge/CULS_LiteCut` (all builds, benchmarks, and experiments run in `/data` snapshots staged via `scripts/prepare_run.py` under Slurm; see [AGENTS.md](AGENTS.md)).
