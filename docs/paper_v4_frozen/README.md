# Stage B v4 Frozen Submission-Ready Paper Tables (`stageb-v4-submission-ready`)

- **Locked Default Configuration (`v4_knee_lam1`)**: `-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 --grad-lam-area 1.0 --fo-drive-knee 4.0 --fo-low-weight 0.25 --rebuild-top-k 3 --rebuild-top-k-mode fallback` (`--tech-area-cal` off by default).
- **Provenance Slurm Jobs**: `66750` (v3 & ABC/Stage A baselines), `66844`/`66879` (fp64 `--grad-check` 6/6 PASS `< 1e-4`), `66880` (`v4_step1 lam=2.0`), `66881` (`v4_knee_lam1` `ALL_161_DEDUP`), `66885` (`ITC'99` `N=28` blind), `66936` (`v4_knee_lam1 + dch` `ALL_161_DEDUP`), and Step 53b (`EPFL SOP` `v4_knee_lam1` sync).

## Table 1: Main Results on Non-`forgeEDA` Suites (`ALL_161_DEDUP` & 4 Sub-Suites, Locked `v4_knee_lam1`)

> 100% Post-Map `post_map.aig` `cec -n` PASS across all methods and all 161 deduplicated circuits (170 total). Symmetric `opt_s` & `e2e_s` (ASAP7 `map; topo; stime -p`).

| Suite | N | Method | CEC | Delay GM | Delay Med | Area GM | ADP GM | `opt_s` | `e2e_s` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `ALL_161_DEDUP` | 161 | `abc_resyn2` | `161/161` | `-20.87%` | `-19.20%` | `-8.45%` | `-27.55%` | `158.6s` | `609.1s` |
| `ALL_161_DEDUP` | 161 | `abc_dch` | `161/161` | `-20.64%` | `-19.36%` | `-10.27%` | `-28.79%` | `437.2s` | `1960.7s` |
| `ALL_161_DEDUP` | 161 | `abc_resyn2_dch` | `161/161` | `-24.16%` | `-20.04%` | `-11.20%` | `-32.65%` | `518.1s` | `1625.1s` |
| `ALL_161_DEDUP` | 161 | `stageA_fixed` | `161/161` | `-21.94%` | `-22.36%` | `+8.05%` | `-15.66%` | `109.6s` | `607.0s` |
| `ALL_161_DEDUP` | 161 | `stageB_menu_greedy` | `161/161` | `-18.68%` | `-18.82%` | `+6.65%` | `-13.27%` | `95.1s` | `591.0s` |
| `ALL_161_DEDUP` | 161 | `stageB_v4 (locked)` | `161/161` | `-23.59%` | `-21.71%` | `+5.96%` | `-19.03%` | `83.2s` | `595.9s` |
| `ALL_161_DEDUP` | 161 | `stageA + dch` | `161/161` | `-25.22%` | `-23.28%` | `-3.91%` | `-28.14%` | `564.5s` | `2029.4s` |
| `ALL_161_DEDUP` | 161 | `stageB_v4 + dch (locked)` | `161/161` | `-24.16%` | `-22.51%` | `-5.53%` | `-28.36%` | `535.4s` | `1984.8s` |
| `STD4` | 98 | `abc_resyn2` | `98/98` | `-24.92%` | `-23.43%` | `-4.72%` | `-28.46%` | `153.2s` | `534.1s` |
| `STD4` | 98 | `abc_dch` | `98/98` | `-24.02%` | `-19.90%` | `-8.68%` | `-30.62%` | `431.0s` | `1867.6s` |
| `STD4` | 98 | `abc_resyn2_dch` | `98/98` | `-27.58%` | `-22.13%` | `-9.19%` | `-34.24%` | `509.1s` | `1544.7s` |
| `STD4` | 98 | `stageA_fixed` | `98/98` | `-21.30%` | `-21.55%` | `+8.14%` | `-14.89%` | `82.4s` | `519.9s` |
| `STD4` | 98 | `stageB_menu_greedy` | `98/98` | `-16.87%` | `-18.24%` | `+6.28%` | `-11.66%` | `69.3s` | `504.9s` |
| `STD4` | 98 | `stageB_v4 (locked)` | `98/98` | `-25.15%` | `-23.74%` | `+7.26%` | `-19.72%` | `66.9s` | `520.1s` |
| `STD4` | 98 | `stageA + dch` | `98/98` | `-26.58%` | `-24.72%` | `-4.48%` | `-29.87%` | `532.2s` | `1920.1s` |
| `STD4` | 98 | `stageB_v4 + dch (locked)` | `98/98` | `-25.52%` | `-23.51%` | `-4.60%` | `-28.94%` | `514.2s` | `1891.2s` |
| `EPFL` | 19 | `abc_resyn2` | `19/19` | `-18.35%` | `-11.70%` | `-1.79%` | `-19.81%` | `19.9s` | `64.5s` |
| `EPFL` | 19 | `abc_dch` | `19/19` | `-9.64%` | `-8.43%` | `+2.18%` | `-7.67%` | `49.1s` | `158.0s` |
| `EPFL` | 19 | `abc_resyn2_dch` | `19/19` | `-14.97%` | `-16.03%` | `+3.60%` | `-11.91%` | `62.5s` | `239.4s` |
| `EPFL` | 19 | `stageA_fixed` | `19/19` | `-24.25%` | `-19.87%` | `+29.00%` | `-2.28%` | `17.6s` | `67.4s` |
| `EPFL` | 19 | `stageB_menu_greedy` | `19/19` | `-19.14%` | `-20.53%` | `+15.86%` | `-6.31%` | `15.9s` | `72.8s` |
| `EPFL` | 19 | `stageB_v4 (locked)` | `19/19` | `-25.42%` | `-23.74%` | `+23.45%` | `-7.93%` | `19.1s` | `71.3s` |
| `EPFL` | 19 | `stageA + dch` | `19/19` | `-23.76%` | `-24.00%` | `+18.06%` | `-9.99%` | `88.5s` | `202.3s` |
| `EPFL` | 19 | `stageB_v4 + dch (locked)` | `19/19` | `-25.98%` | `-24.65%` | `+9.24%` | `-19.14%` | `79.5s` | `195.7s` |
| `ISCAS89` | 29 | `abc_resyn2` | `29/29` | `-11.07%` | `-10.03%` | `-10.30%` | `-20.23%` | `3.0s` | `40.2s` |
| `ISCAS89` | 29 | `abc_dch` | `29/29` | `-11.72%` | `-15.60%` | `-12.36%` | `-22.63%` | `3.1s` | `46.1s` |
| `ISCAS89` | 29 | `abc_resyn2_dch` | `29/29` | `-14.78%` | `-17.20%` | `-13.80%` | `-26.54%` | `4.3s` | `38.1s` |
| `ISCAS89` | 29 | `stageA_fixed` | `29/29` | `-20.36%` | `-21.28%` | `+9.96%` | `-12.43%` | `12.8s` | `40.8s` |
| `ISCAS89` | 29 | `stageB_menu_greedy` | `29/29` | `-20.01%` | `-18.81%` | `+9.28%` | `-12.59%` | `11.6s` | `39.3s` |
| `ISCAS89` | 29 | `stageB_v4 (locked)` | `29/29` | `-17.48%` | `-17.60%` | `+4.55%` | `-13.72%` | `7.2s` | `34.4s` |
| `ISCAS89` | 29 | `stageA + dch` | `29/29` | `-19.56%` | `-13.19%` | `-1.61%` | `-20.86%` | `15.4s` | `51.3s` |
| `ISCAS89` | 29 | `stageB_v4 + dch (locked)` | `29/29` | `-16.94%` | `-17.71%` | `-5.30%` | `-21.34%` | `9.6s` | `41.6s` |
| `Ext24` | 24 | `abc_resyn2` | `24/24` | `-16.56%` | `-13.70%` | `-18.56%` | `-32.05%` | `1.6s` | `25.0s` |
| `Ext24` | 24 | `abc_dch` | `24/24` | `-19.64%` | `-23.00%` | `-17.56%` | `-33.75%` | `2.3s` | `32.9s` |
| `Ext24` | 24 | `abc_resyn2_dch` | `24/24` | `-22.81%` | `-23.29%` | `-19.64%` | `-37.98%` | `3.1s` | `28.4s` |
| `Ext24` | 24 | `stageA_fixed` | `24/24` | `-25.84%` | `-23.71%` | `+1.09%` | `-25.04%` | `9.2s` | `31.3s` |
| `Ext24` | 24 | `stageB_menu_greedy` | `24/24` | `-23.88%` | `-20.03%` | `+3.82%` | `-20.97%` | `9.6s` | `32.5s` |
| `Ext24` | 24 | `stageB_v4 (locked)` | `24/24` | `-24.88%` | `-23.32%` | `+1.05%` | `-24.09%` | `6.0s` | `28.8s` |
| `Ext24` | 24 | `stageA + dch` | `24/24` | `-26.24%` | `-25.00%` | `-10.99%` | `-34.35%` | `11.1s` | `39.0s` |
| `Ext24` | 24 | `stageB_v4 + dch (locked)` | `24/24` | `-25.92%` | `-24.83%` | `-11.04%` | `-34.10%` | `7.9s` | `35.9s` |

---

## Table 2: Zero-Leakage One-Shot Blind Test on `ITC'99` (`N = 28 / 28`, Job `66885`)

| Method | CEC | Delay GM | Delay Med | Area GM | ADP GM | vs `orig` | `opt_s` | `e2e_s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `abc_resyn2` | `28/28` | `-10.47%` | `-9.22%` | `-10.62%` | `-19.98%` | `22/28` | `43.4s` | `146.9s` |
| `abc_dch` | `28/28` | `+1.05%` | `+7.58%` | `-16.70%` | `-15.83%` | `12/28` | `104.2s` | `597.8s` |
| `abc_resyn2_dch` | `28/28` | `-1.97%` | `+1.00%` | `-17.50%` | `-19.12%` | `13/28` | `127.8s` | `393.6s` |
| `stageA_fixed` | `28/28` | `-9.64%` | `-11.10%` | `+2.48%` | `-7.40%` | `21/28` | `13.0s` | `151.4s` |
| `stageB_menu_greedy` | `28/28` | `-1.07%` | `+0.86%` | `+1.86%` | `+0.78%` | `14/28` | `12.8s` | `138.5s` |
| `stageB_v3 (ref)` | `28/28` | `-11.70%` | `-16.09%` | `+2.00%` | `-9.93%` | `23/28` | `14.8s` | `141.7s` |
| `stageB_v4 (locked)` | `28/28` | `-9.03%` | `-11.54%` | `+1.08%` | `-8.05%` | `22/28` | `13.5s` | `133.6s` |
| `stageB_v4 + dch (locked)` | `28/28` | `+2.66%` | `-0.94%` | `-14.39%` | `-12.11%` | `16/28` | `121.9s` | `508.0s` |

- `stageB_v4` vs `stageB_menu_greedy`: Delay `15/10/3` (`p=7.55e-02`), ADP `16/9/3` (`p=4.51e-02`)
- `stageB_v4` vs `stageA_fixed`: Delay `14/13/1` (`p=8.41e-01`), ADP `15/13/0` (`p=5.82e-01`)

---

## Table 3: Core Mechanism Ablation & Delay–Area Pareto Tiers (fp64 `--grad-check`: 6/6 PASS `< 1e-4`)

| Suite | Config | Delay GM | Delay Med | Area GM | ADP GM | `opt_s` | `e2e_s` | Role |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `ALL_161_DEDUP` | `stageB_menu_greedy` | `-18.68%` | `-18.82%` | `+6.65%` | `-13.27%` | `95.1s` | `591.0s` | Fixed Stage B menu, no gradient |
| `ALL_161_DEDUP` | `stageB_v3_full` | `-21.57%` | `-19.98%` | `+6.63%` | `-16.37%` | `134.2s` | `636.7s` | Single-slope Path 2, top-k=1, lam=1.0 |
| `ALL_161_DEDUP` | `stageB_v4_tight (lam=2.0)` | `-20.86%` | `-20.53%` | `+3.68%` | `-17.96%` | `88.5s` | `589.5s` | Dual-slope Path 2 + fallback top-k=3, tight-area Pareto |
| `ALL_161_DEDUP` | `stageB_v4 (locked, lam=1.0)` | `-23.59%` | `-21.71%` | `+5.96%` | `-19.03%` | `83.2s` | `595.9s` | Locked default: dual-slope Path 2 + fallback top-k=3 |
| `STD4` | `stageB_menu_greedy` | `-16.87%` | `-18.24%` | `+6.28%` | `-11.66%` | `69.3s` | `504.9s` | Fixed Stage B menu, no gradient |
| `STD4` | `stageB_v3_full` | `-21.84%` | `-20.34%` | `+7.68%` | `-15.83%` | `104.2s` | `548.7s` | Single-slope Path 2, top-k=1, lam=1.0 |
| `STD4` | `stageB_v4_tight (lam=2.0)` | `-23.41%` | `-22.70%` | `+5.43%` | `-19.25%` | `72.6s` | `513.9s` | Dual-slope Path 2 + fallback top-k=3, tight-area Pareto |
| `STD4` | `stageB_v4 (locked, lam=1.0)` | `-25.15%` | `-23.74%` | `+7.26%` | `-19.72%` | `66.9s` | `520.1s` | Locked default: dual-slope Path 2 + fallback top-k=3 |
| `EPFL` | `stageB_menu_greedy` | `-19.14%` | `-20.53%` | `+15.86%` | `-6.31%` | `15.9s` | `72.8s` | Fixed Stage B menu, no gradient |
| `EPFL` | `stageB_v3_full` | `-25.98%` | `-22.82%` | `+24.40%` | `-7.92%` | `24.7s` | `78.3s` | Single-slope Path 2, top-k=1, lam=1.0 |
| `EPFL` | `stageB_v4_tight (lam=2.0)` | `-21.11%` | `-22.75%` | `+12.95%` | `-10.89%` | `20.6s` | `67.9s` | Dual-slope Path 2 + fallback top-k=3, tight-area Pareto |
| `EPFL` | `stageB_v4 (locked, lam=1.0)` | `-25.42%` | `-23.74%` | `+23.45%` | `-7.93%` | `19.1s` | `71.3s` | Locked default: dual-slope Path 2 + fallback top-k=3 |

---

## Table 4: EPFL (`N = 19`) Dual-Protocol Showdown vs `E-morphic (DAC'25)` (Unified `v4_knee_lam1`)

### 4A. Bare Protocol (No SOP Preprocessing, Strict Common `N = 14 / 19`, 5 E-morphic Timeouts Excluded)

| Method | vs `orig` Delay GM | vs `orig` Area GM | vs `orig` ADP GM | `opt_s` | `e2e_s` |
|---|---:|---:|---:|---:|---:|
| `emorphic_only` | `-4.97%` | `+10.36%` | `+4.87%` | `2313.9s` | `2332.8s` |
| `emorphic + dch` | `-13.57%` | `+2.83%` | `-11.13%` | `2321.3s` | `2348.6s` |
| `stageA_fixed` | `-22.83%` | `+22.10%` | `-5.77%` | `7.8s` | `27.7s` |
| `stageB_v4 (locked)` | `-25.75%` | `+16.92%` | `-13.19%` | `5.1s` | `24.2s` |
| `stageB_v4 + dch (locked)` | `-28.60%` | `+3.67%` | `-25.98%` | `13.8s` | `45.6s` |

### 4B. E-morphic SOP Home-Turf Protocol (Strict Common `N = 13 / 19`)

| Method | vs `SOP_Base` D | vs `SOP_Base` A | vs `SOP_Base` ADP | vs `orig` D | vs `orig` A | vs `orig` ADP | vs `SOP_Base` W/L/T (p) | `extra_opt_s` | `total_e2e_s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SOP_Baseline` | `+0.00%` | `+0.00%` | `+0.00%` | `-34.40%` | `+19.99%` | `-21.29%` | `0/0/13` (`1.00e+00`) | `0.0s` | `92.1s` |
| `SOP + E-morphic` | `+9.82%` | `-1.07%` | `+8.64%` | `-27.96%` | `+18.70%` | `-14.49%` | `3/9/1` (`1.10e-01`) | `3008.1s` | `3124.6s` |
| `SOP + Stage B (v4_knee_lam1)` | `-12.79%` | `-0.47%` | `-13.20%` | `-42.79%` | `+19.43%` | `-31.68%` | `10/2/1` (`3.42e-03`) | `20.5s` | `134.3s` |
| `Bare Stage B (v4_knee_lam1) + dch` | `+8.40%` | `-11.59%` | `-4.16%` | `-28.89%` | `+6.09%` | `-24.56%` | `5/7/1` (`4.24e-01`) | `11.2s` | `37.9s` |
| `Bare Stage B (v3) + dch` | `+8.71%` | `-7.58%` | `+0.46%` | `-28.69%` | `+10.89%` | `-20.92%` | `6/6/1` (`3.80e-01`) | `0.0s` | `42.0s` |

### 4C. E-morphic SOP Protocol vs `SOP_Baseline` (`N = 17 / 19`)

| Method | vs `SOP_Base` D | vs `SOP_Base` A | vs `SOP_Base` ADP | vs `orig` D | vs `orig` A | vs `orig` ADP | vs `SOP_Base` W/L/T (p) | `extra_opt_s` | `total_e2e_s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SOP_Baseline` | `+0.00%` | `+0.00%` | `+0.00%` | `-23.96%` | `+23.40%` | `-6.17%` | `0/0/17` (`1.00e+00`) | `0.0s` | `397.7s` |
| `SOP + Stage B (v4_knee_lam1)` | `-11.21%` | `-5.40%` | `-16.01%` | `-32.49%` | `+16.73%` | `-21.20%` | `13/3/1` (`2.14e-03`) | `107.1s` | `570.8s` |
| `Bare Stage B (v4_knee_lam1) + dch` | `-2.47%` | `-15.83%` | `-17.91%` | `-25.84%` | `+3.87%` | `-22.97%` | `9/7/1` (`5.97e-01`) | `38.9s` | `123.4s` |
| `Bare Stage B (v3) + dch` | `-1.85%` | `-13.32%` | `-14.93%` | `-25.37%` | `+6.96%` | `-20.18%` | `10/6/1` (`6.32e-01`) | `0.0s` | `128.5s` |
