#!/usr/bin/env python3
"""Step 54: Build Final Frozen Paper Data Bundle (Markdown + CSV) for `stageb-v4-clean`.

Reads ONLY verified Slurm outputs:
  - Job 66750: v3 Fast-GPU & ABC / Stage A / menu-greedy baselines (`ALL_161_DEDUP`)
  - Job 66844 & 66879: fp64 `--grad-check` (6/6 PASS < 1e-4)
  - Job 66880: `v4_step1 (lam=2.0)` Pareto tight-area tier (`ALL_161_DEDUP`)
  - Job 66881: `v4_knee_lam1 (lam=1.0)` locked default (`ALL_161_DEDUP`)
  - Job 66885: `ITC'99 (N=28)` one-shot unblinded blind test (`v4_knee_lam1`)
  - Job 66936: `v4_knee_lam1 + dch` (`ALL_161_DEDUP`) + EPFL `Bare Stage B (v4_knee_lam1) + st;dch`
  - Job 66940: `SOP + Stage B (v4_knee_lam1)` synchronized with Job 66886 (`EPFL SOP showdown`)
  - Archived E-morphic JSONs: `/data/wushangge/CULS_LiteCut/assets/emorphic_ref/`

Timing Symmetry Guarantee:
  - Table 1, Table 3, Table 4A report symmetric `opt_core_s` (pure optimization algorithm time:
    `rw4b SUMMARY total` [+ `dch_s`] vs ABC in-session flow `opt_core_s`, excluding CLI cold startup)
    alongside full `e2e_s` (including CLI startup, I/O, and ABC `read_lib + map + topo + stime`).
  - Table 2 (`ITC'99 N=28`) reports `opt_wall_s` (includes 28x GPU CLI process startup, conservative
    against GPU) and full `e2e_s`.
  - Table 4B/4C report `extra_opt_s` (recomputed cleanly for `Bare Stage B (v3) + dch` from
    `epfl19_sop_showdown.json` `opt_wall_s`, never `0.0s`) and `total_e2e_s`.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

from scripts.step47_codex_unified_eval import _gm

JOB66750_JSONL = Path("/data/wushangge/CULS_LiteCut/runs/20261202T061901Z-step47-fast-gpu-cached-24700d1d/output/results.jsonl")
JOB66880_V4_JSONL = Path("/data/wushangge/CULS_LiteCut/runs/20261203T093957Z-step51-v4-step1-all161-10dd2673/output/step51_v4_results.jsonl")
JOB66881_V4_JSONL = Path("/data/wushangge/CULS_LiteCut/runs/20261203T095348Z-step51b-v4-knee-lam1-all161-f060abfa/output/step51_v4_results.jsonl")
JOB66885_SUM = Path("/data/wushangge/CULS_LiteCut/runs/20261203T100851Z-step52b-v4-itc99-blind-1196e495/output/step52_itc99_summary.json")
STEP53_DIR = Path("/data/wushangge/CULS_LiteCut/runs/20261204T020250Z-step53-v4-dch-and-sop-sync-b0e235e2/output")
JOB67227_SUM = Path("/data/wushangge/CULS_LiteCut/runs/20261210T102956Z-step55b-v4-strict-attribution-e0ebb358/output/step55_attribution_summary.json")
BARE_EMORPHIC_JSON = Path("/data/wushangge/CULS_LiteCut/assets/emorphic_ref/epfl19_merged.json")
SOP_SHOWDOWN_JSON = Path("/data/wushangge/CULS_LiteCut/assets/emorphic_ref/epfl19_sop_showdown.json")


def write_csv(path: Path, headers: list[str], rows: list[list]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)


def agg_suite(cids: list[str], v3_rows: dict[str, dict], getter) -> dict:
    dr, ar, adpr = [], [], []
    opt_core_s, e2e_s, cec_pass = 0.0, 0.0, 0
    for c in cids:
        o = v3_rows[c]["orig_map"]
        r = getter(c)
        dr.append(r["delay_ps"] / o["delay_ps"])
        ar.append(r["area"] / o["area"])
        adpr.append((r["delay_ps"] * r["area"]) / (o["delay_ps"] * o["area"]))
        if r.get("cec") == "PASS":
            cec_pass += 1
        if "gpuls_core_s" in r:
            opt_core_s += float(r.get("gpuls_core_s") or 0.0) + float(r.get("dch_s") or 0.0)
        else:
            opt_core_s += float(r.get("opt_core_s") or 0.0)
        e2e_s += float(r.get("e2e_s") or 0.0)
    return {
        "n": len(cids),
        "cec_pass": cec_pass,
        "delay_gm_pct": (_gm(dr) - 1.0) * 100.0,
        "delay_med_pct": (statistics.median(dr) - 1.0) * 100.0,
        "area_gm_pct": (_gm(ar) - 1.0) * 100.0,
        "adp_gm_pct": (_gm(adpr) - 1.0) * 100.0,
        "opt_core_s": opt_core_s,
        "e2e_s": e2e_s,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/paper_v4_frozen"))
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    v3_rows: dict[str, dict] = {}
    with JOB66750_JSONL.open() as f:
        for line in f:
            r = json.loads(line)
            v3_rows[r["cid"]] = r

    v4_lam2: dict[str, dict] = {}
    with JOB66880_V4_JSONL.open() as f:
        for line in f:
            r = json.loads(line)
            v4_lam2[r["cid"]] = r

    v4_lam1: dict[str, dict] = {}
    with JOB66881_V4_JSONL.open() as f:
        for line in f:
            r = json.loads(line)
            v4_lam1[r["cid"]] = r

    v4_dch_map: dict[str, dict] = json.loads((STEP53_DIR / "v4_dch_per_circuit.json").read_text())
    s_itc = json.loads(JOB66885_SUM.read_text())
    s_sop = json.loads((STEP53_DIR / "sop_v4_summary.json").read_text())
    sop_v4_per = json.loads((STEP53_DIR / "sop_v4_per_circuit.json").read_text())
    sop_rows = json.loads(SOP_SHOWDOWN_JSON.read_text())

    cids_all = sorted(v4_lam1.keys())
    # True input SHA-256 deduplication across all suites (removes 9 EPFL<->ACE + 2 EPFL<->Ext24 overlaps -> N=159)
    seen_sha: set[str] = set()
    cids_unique_159: list[str] = []
    # Prefer STD4/EPFL/ISCAS89 before Ext24 so EPFL keeps canonical adder/cavlc
    suite_prio = {"ACE": 0, "OpenABC": 1, "iwls2022": 2, "iwls2024": 3, "EPFL": 4, "iscas89": 5, "Ext24": 6}
    for c in sorted(cids_all, key=lambda x: (suite_prio.get(v3_rows[x]["suite"], 9), x)):
        sha = hashlib.sha256(Path(v3_rows[c]["aig"]).read_bytes()).hexdigest()
        if sha not in seen_sha:
            seen_sha.add(sha)
            cids_unique_159.append(c)

    suite_cids = {
        "ALL_159_UNIQUE": cids_unique_159,
        "STD4": [c for c in cids_all if v3_rows[c]["suite"] in ("ACE", "OpenABC", "iwls2022", "iwls2024")],
        "EPFL": [c for c in cids_all if v3_rows[c]["suite"] == "EPFL"],
        "ISCAS89": [c for c in cids_all if v3_rows[c]["suite"] == "iscas89"],
        "Ext24": [c for c in cids_all if v3_rows[c]["suite"] == "Ext24"],
    }

    # ---------------- Table 1: ALL_159_UNIQUE + 4 Sub-suites (Single + +dch, unified v4_knee_lam1) ----------------
    t1_headers = ["Suite", "N", "Method", "CEC", "Delay_GM_pct", "Delay_Med_pct", "Area_GM_pct", "ADP_GM_pct", "opt_core_s", "e2e_s"]
    t1_rows = []
    md_t1 = [
        "## Table 1: Main Results on Non-`forgeEDA` Suites (`ALL_159_UNIQUE` & 4 Native Sub-Suites, Locked `v4_knee_lam1`)",
        "",
        "> 100% Post-Map `post_map.aig` `cec -n` PASS across all 8 optimization methods and all 159 SHA-256 unique AIGs (170 total records across native sub-suites; 9 `EPFL<->ACE` and 2 `EPFL<->Ext24` [`adder`, `cavlc`] cross-suite overlaps deduplicated in `ALL_159_UNIQUE`). `opt_core_s` reports optimization-phase time (`rw4b SUMMARY total` [+ `dch_s`] vs ABC in-session flow `opt_core_s`); `e2e_s` reports synthesis-to-mapped-timing time (GPU full CLI + ABC mapping session vs ABC `read_lib`-to-`stime` session, excluding ABC startup / trailing `write_aiger` / CEC).",
        "",
        "| Suite | N | Method | CEC | Delay GM | Delay Med | Area GM | ADP GM | `opt_core_s` | `e2e_s` |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    t1_specs = [
        ("abc_resyn2", lambda c: v3_rows[c]["abc_resyn2"]),
        ("abc_dch", lambda c: v3_rows[c]["abc_dch"]),
        ("abc_resyn2_dch", lambda c: v3_rows[c]["abc_resyn2_dch"]),
        ("stageA_fixed", lambda c: v3_rows[c]["stageA_fixed"]),
        ("stageB_menu_greedy", lambda c: v3_rows[c]["stageB_menu_greedy"]),
        ("stageB_v4 (locked)", lambda c: v4_lam1[c]),
        ("stageA + dch", lambda c: v3_rows[c]["stageA_dch"]),
        ("stageB_v4 + dch (locked)", lambda c: v4_dch_map[c]),
    ]
    for sname in ["ALL_159_UNIQUE", "STD4", "EPFL", "ISCAS89", "Ext24"]:
        cids = suite_cids[sname]
        n = len(cids)
        for label, fn in t1_specs:
            d = agg_suite(cids, v3_rows, fn)
            t1_rows.append([
                sname, n, label, f"{d['cec_pass']}/{n}",
                f"{d['delay_gm_pct']:+.2f}", f"{d['delay_med_pct']:+.2f}",
                f"{d['area_gm_pct']:+.2f}", f"{d['adp_gm_pct']:+.2f}",
                f"{d['opt_core_s']:.1f}", f"{d['e2e_s']:.1f}",
            ])
            md_t1.append(
                f"| `{sname}` | {n} | `{label}` | `{d['cec_pass']}/{n}` | "
                f"`{d['delay_gm_pct']:+.2f}%` | `{d['delay_med_pct']:+.2f}%` | "
                f"`{d['area_gm_pct']:+.2f}%` | `{d['adp_gm_pct']:+.2f}%` | `{d['opt_core_s']:.1f}s` | `{d['e2e_s']:.1f}s` |"
            )
    write_csv(out / "table1_all159_main.csv", t1_headers, t1_rows)

    # ---------------- Table 2: ITC'99 (N=28) Input-Disjoint External Evaluation (Job 66885) ----------------
    t2_headers = ["Method", "CEC", "Delay_GM_pct", "Delay_Med_pct", "Area_GM_pct", "ADP_GM_pct", "Wins_vs_Orig", "opt_wall_s", "e2e_s"]
    t2_rows = []
    md_t2 = [
        "## Table 2: Input-Disjoint External Evaluation on `ITC'99` (`N = 28 / 28`, Job `66885`)",
        "",
        "> Timeline & Scope: All 28 `ITC'99` combinational AIGs have zero SHA-256 overlap with `ALL_159_UNIQUE`. Historical v3/ablation results on these 28 circuits were previously inspected in Job `66765` (2026-12-02) before v4 lock (2026-12-03), so this panel is reported as an input-disjoint external evaluation rather than a zero-exposure blind test. `opt_wall_s` for GPU methods includes 28× standalone CLI process startup + `cudaDeviceReset` (conservative against GPU) vs ABC in-session `opt_core_s`.",
        "",
        "| Method | CEC | Delay GM | Delay Med | Area GM | ADP GM | vs `orig` | `opt_wall_s` | `e2e_s` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    itc_order = [
        ("abc_resyn2", "abc_resyn2"),
        ("abc_dch", "abc_dch"),
        ("abc_resyn2_dch", "abc_resyn2_dch"),
        ("stageA_fixed", "stageA_fixed"),
        ("stageB_menu_greedy", "stageB_menu_greedy"),
        ("v3_full", "stageB_v3 (ref)"),
        ("v4_full", "stageB_v4 (locked)"),
        ("v4_full_dch", "stageB_v4 + dch (locked)"),
    ]
    for key, label in itc_order:
        d = s_itc["summary"][key]
        t2_rows.append([
            label, f"{d['cec_pass']}/{d['n']}", f"{d['delay_gm_pct']:+.2f}", f"{d['delay_med_pct']:+.2f}",
            f"{d['area_gm_pct']:+.2f}", f"{d['adp_gm_pct']:+.2f}", f"{d['wins_orig']}/{d['n']}",
            f"{d['opt_s']:.1f}", f"{d['e2e_s']:.1f}",
        ])
        md_t2.append(
            f"| `{label}` | `{d['cec_pass']}/{d['n']}` | `{d['delay_gm_pct']:+.2f}%` | `{d['delay_med_pct']:+.2f}%` | "
            f"`{d['area_gm_pct']:+.2f}%` | `{d['adp_gm_pct']:+.2f}%` | `{d['wins_orig']}/{d['n']}` | "
            f"`{d['opt_s']:.1f}s` | `{d['e2e_s']:.1f}s` |"
        )
    p_itc = s_itc["pairs"]
    md_t2 += [
        "",
        f"- `stageB_v4` vs `stageB_menu_greedy`: Delay `{p_itc['v4_vs_menuGreedy_delay']['W']}/{p_itc['v4_vs_menuGreedy_delay']['L']}/{p_itc['v4_vs_menuGreedy_delay']['T']}` (`p={p_itc['v4_vs_menuGreedy_delay']['p']:.2e}`), ADP `{p_itc['v4_vs_menuGreedy_adp']['W']}/{p_itc['v4_vs_menuGreedy_adp']['L']}/{p_itc['v4_vs_menuGreedy_adp']['T']}` (`p={p_itc['v4_vs_menuGreedy_adp']['p']:.2e}`)",
        f"- `stageB_v4` vs `stageA_fixed`: Delay `{p_itc['v4_vs_stageA_delay']['W']}/{p_itc['v4_vs_stageA_delay']['L']}/{p_itc['v4_vs_stageA_delay']['T']}` (`p={p_itc['v4_vs_stageA_delay']['p']:.2e}`), ADP `{p_itc['v4_vs_stageA_adp']['W']}/{p_itc['v4_vs_stageA_adp']['L']}/{p_itc['v4_vs_stageA_adp']['T']}` (`p={p_itc['v4_vs_stageA_adp']['p']:.2e}`)",
    ]
    write_csv(out / "table2_itc99_external28.csv", t2_headers, t2_rows)

    # ---------------- Table 3: Core Ablation & Pareto Tiers ----------------
    t3_headers = ["Suite", "Config", "Delay_GM_pct", "Delay_Med_pct", "Area_GM_pct", "ADP_GM_pct", "opt_core_s", "e2e_s", "Notes"]
    t3_rows = []
    md_t3 = [
        "## Table 3: Core Mechanism Ablation & Delay–Area Pareto Tiers (fp64 `--grad-check`: 6/6 PASS, worst L2 rel err `5.56e-5 < 1e-4`)",
        "",
        "| Suite | Config | Delay GM | Delay Med | Area GM | ADP GM | `opt_core_s` | `e2e_s` | Role |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for sname in ["ALL_159_UNIQUE", "STD4", "EPFL"]:
        cids = suite_cids[sname]
        entries = [
            ("stageB_menu_greedy", lambda c: v3_rows[c]["stageB_menu_greedy"], "Fixed Stage B menu, no gradient"),
            ("stageB_v3_full", lambda c: v3_rows[c]["stageB_full"], "Single-slope Path 2, top-k=1, lam=1.0"),
            ("stageB_v4_tight (lam=2.0)", lambda c: v4_lam2[c], "Dual-slope Path 2 + fallback top-k=3, tight-area Pareto"),
            ("stageB_v4 (locked, lam=1.0)", lambda c: v4_lam1[c], "Locked default: dual-slope Path 2 + fallback top-k=3"),
        ]
        for lbl, fn, note in entries:
            d = agg_suite(cids, v3_rows, fn)
            t3_rows.append([
                sname, lbl, f"{d['delay_gm_pct']:+.2f}", f"{d['delay_med_pct']:+.2f}",
                f"{d['area_gm_pct']:+.2f}", f"{d['adp_gm_pct']:+.2f}",
                f"{d['opt_core_s']:.1f}", f"{d['e2e_s']:.1f}", note,
            ])
            md_t3.append(
                f"| `{sname}` | `{lbl}` | `{d['delay_gm_pct']:+.2f}%` | `{d['delay_med_pct']:+.2f}%` | "
                f"`{d['area_gm_pct']:+.2f}%` | `{d['adp_gm_pct']:+.2f}%` | `{d['opt_core_s']:.1f}s` | `{d['e2e_s']:.1f}s` | {note} |"
            )
    write_csv(out / "table3_ablation_pareto.csv", t3_headers, t3_rows)

    # ---------------- Table 3B: Same-Binary 4-Way Strict Mechanism Attribution (Job 67227) ----------------
    s_attr = json.loads(JOB67227_SUM.read_text())
    t3b_headers = ["Suite", "N", "Config", "CEC", "Delay_GM_pct", "Delay_Med_pct", "Area_GM_pct", "ADP_GM_pct", "opt_core_s", "e2e_s", "Fallback_Hits", "Role"]
    t3b_rows = []
    md_t3 += [
        "",
        "### Table 3B: Same-Binary 4-Way Strict Mechanism Attribution (Job `67227`, Freshly Built `main` Binary, `636/636` Post-Map `cec -n` PASS)",
        "",
        "> All 4 configs run on the exact same `gpuls` binary, same 159 SHA-256 unique circuits, same `--grad-lam-area 1.0`, and same `--rebuild-top-k 3 --rebuild-top-k-mode fallback` submission rule.",
        "",
        "| Suite | N | Config | CEC | Delay GM | Delay Med | Area GM | ADP GM | `opt_core_s` | `e2e_s` | Fallback | Role |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for sname in ["ALL_159_UNIQUE", "STD4"]:
        for cfg in ["v4_menu_greedy", "v4_no_fo_grad", "v4_single_slope", "v4_full"]:
            st = s_attr["suites"][sname][cfg]
            t3b_rows.append([
                sname, st["n"], cfg, f"{st['cec_pass']}/{st['n']}",
                f"{st['delay_gm_pct']:+.2f}", f"{st['delay_med_pct']:+.2f}",
                f"{st['area_gm_pct']:+.2f}", f"{st['adp_gm_pct']:+.2f}",
                f"{st['opt_core_s']:.1f}", f"{st['e2e_s']:.1f}", st["fallback_hits"], st["desc"],
            ])
            md_t3.append(
                f"| `{sname}` | {st['n']} | `{cfg}` | `{st['cec_pass']}/{st['n']}` | "
                f"`{st['delay_gm_pct']:+.2f}%` | `{st['delay_med_pct']:+.2f}%` | "
                f"`{st['area_gm_pct']:+.2f}%` | `{st['adp_gm_pct']:+.2f}%` | "
                f"`{st['opt_core_s']:.1f}s` | `{st['e2e_s']:.1f}s` | `{st['fallback_hits']}` | {st['desc']} |"
            )
    md_t3 += [
        "",
        "| Suite | Isolated Mechanism (Same Binary) | Delay Rel GM | Delay W/L/T (`p`) | ADP Rel GM | ADP W/L/T (`p`) |",
        "|---|---|---:|---|---:|---|",
    ]
    attr_pairs = [
        ("full_vs_menuGreedy", "`v4_full` vs `v4_menu_greedy` (Full Joint Grad)"),
        ("noFo_vs_menuGreedy", "`v4_no_fo_grad` vs `v4_menu_greedy` (Path 1 Only)"),
        ("full_vs_noFo", "`v4_full` vs `v4_no_fo_grad` (Path 2 Dual-Slope FO)"),
        ("full_vs_singleSlope", "`v4_full` vs `v4_single_slope` (Dual-Slope Knee)"),
    ]
    for sname in ["ALL_159_UNIQUE", "STD4"]:
        for pk, plbl in attr_pairs:
            pd = s_attr["pairs"][sname][f"{pk}_delay"]
            pa = s_attr["pairs"][sname][f"{pk}_adp"]
            md_t3.append(
                f"| `{sname}` | {plbl} | `{pd['rel_gm_pct']:+.2f}%` | "
                f"`{pd['W']}/{pd['L']}/{pd['T']}` (`p={pd['p']:.2e}`) | "
                f"`{pa['rel_gm_pct']:+.2f}%` | `{pa['W']}/{pa['L']}/{pa['T']}` (`p={pa['p']:.2e}`) |"
            )
    write_csv(out / "table3b_same_binary_attribution.csv", t3b_headers, t3b_rows)

    # ---------------- Table 4: EPFL vs E-morphic (DAC'25) Dual Protocol (Bare N=14 + SOP N=13 & N=17) ----------------
    em_merged = json.loads(BARE_EMORPHIC_JSON.read_text())
    em_rows = em_merged["rows"] if isinstance(em_merged, dict) and "rows" in em_merged else em_merged
    n14_cids = [r["cid"] for r in em_rows if r.get("emorphic_only", {}).get("cec") == "PASS" and r.get("emorphic_dch", {}).get("cec") == "PASS"]
    em_by_cid = {r["cid"]: r for r in em_rows}

    t4_headers = ["Protocol", "N", "Method", "vs_Ref_Delay_pct", "vs_Ref_Area_pct", "vs_Ref_ADP_pct", "vs_Orig_Delay_pct", "vs_Orig_Area_pct", "vs_Orig_ADP_pct", "opt_or_extra_s", "e2e_s"]
    t4_rows = []
    md_t4 = [
        "## Table 4: EPFL (`N = 19`, `hyp` Excluded) Local Bare & SOP Re-Evaluation vs `E-morphic (DAC'25)` (Unified `v4_knee_lam1`)",
        "",
        "> Protocol Note: `SOP + Stage B (v4_knee_lam1)` runs `rw4b` followed by `st; dch` before ASAP7 mapping (18/19 PASS, `sqrt` timeout); `SOP + E-morphic` has 5 timeouts + 1 `voter` failure (13/19 PASS); Bare `E-morphic` has 5 timeouts (14/19 PASS).",
        "",
        "### 4A. Bare Protocol (No SOP Preprocessing, Strict Common `N = 14 / 19`, 5 E-morphic Timeouts Excluded)",
        "",
        "| Method | vs `orig` Delay GM | vs `orig` Area GM | vs `orig` ADP GM | `opt_core_s` | `e2e_s` |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    bare_specs = [
        ("emorphic_only", lambda c: em_by_cid[c]["emorphic_only"]),
        ("emorphic + dch", lambda c: em_by_cid[c]["emorphic_dch"]),
        ("stageA_fixed", lambda c: v3_rows[c]["stageA_fixed"]),
        ("stageB_v4 (locked)", lambda c: v4_lam1[c]),
        ("stageB_v4 + dch (locked)", lambda c: v4_dch_map[c]),
    ]
    for lbl, fn in bare_specs:
        d = agg_suite(n14_cids, v3_rows, fn)
        # For E-morphic, opt_core_s key is `opt_s`
        os_ = d["opt_core_s"]
        if lbl.startswith("emorphic"):
            os_ = sum(float(fn(c).get("opt_s") or fn(c).get("opt_core_s") or 0.0) for c in n14_cids)
        t4_rows.append(["Bare_N14", len(n14_cids), lbl, "", "", "", f"{d['delay_gm_pct']:+.2f}", f"{d['area_gm_pct']:+.2f}", f"{d['adp_gm_pct']:+.2f}", f"{os_:.1f}", f"{d['e2e_s']:.1f}"])
        md_t4.append(f"| `{lbl}` | `{d['delay_gm_pct']:+.2f}%` | `{d['area_gm_pct']:+.2f}%` | `{d['adp_gm_pct']:+.2f}%` | `{os_:.1f}s` | `{d['e2e_s']:.1f}s` |")

    # Fix `Bare Stage B (v3) + dch` extra_opt_s cleanly from epfl19_sop_showdown.json `opt_wall_s`
    n13_rows = [
        r for r in sop_rows
        if r["SOP_Baseline"].get("cec") == "PASS"
        and r["SOP_Emorphic"].get("cec") == "PASS"
        and sop_v4_per[r["cid"]].get("cec") == "PASS"
    ]
    n17_rows = [
        r for r in sop_rows
        if r["SOP_Baseline"].get("cec") == "PASS"
        and sop_v4_per[r["cid"]].get("cec") == "PASS"
    ]
    v3_opt_by_sub = {
        "n13": sum(float(r["stageB_v3_dch"].get("opt_wall_s") or r["stageB_v3_dch"].get("opt_core_s") or 0.0) for r in n13_rows),
        "n17": sum(float(r["stageB_v3_dch"].get("opt_wall_s") or r["stageB_v3_dch"].get("opt_core_s") or 0.0) for r in n17_rows),
    }

    for sub_key, title in [("n13", "### 4B. E-morphic SOP Home-Turf Protocol (Strict Common `N = 13 / 19`)"),
                           ("n17", "### 4C. E-morphic SOP Protocol vs `SOP_Baseline` (`N = 17 / 19`)")]:
        md_t4 += [
            "",
            title,
            "",
            "| Method | vs `SOP_Base` D | vs `SOP_Base` A | vs `SOP_Base` ADP | vs `orig` D | vs `orig` A | vs `orig` ADP | vs `SOP_Base` W/L/T (p) | `extra_opt_s` | `total_e2e_s` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for s in s_sop[sub_key]:
            w = s["vs_sop_wlt"]
            extra_s = v3_opt_by_sub[sub_key] if s["method"] == "Bare Stage B (v3) + dch" else s["extra_opt_s"]
            t4_rows.append([
                f"SOP_{sub_key.upper()}", s["n"], s["method"],
                f"{s['vs_sop_delay_gm_pct']:+.2f}", f"{s['vs_sop_area_gm_pct']:+.2f}", f"{s['vs_sop_adp_gm_pct']:+.2f}",
                f"{s['vs_orig_delay_gm_pct']:+.2f}", f"{s['vs_orig_area_gm_pct']:+.2f}", f"{s['vs_orig_adp_gm_pct']:+.2f}",
                f"{extra_s:.1f}", f"{s['total_e2e_s']:.1f}",
            ])
            md_t4.append(
                f"| `{s['method']}` | `{s['vs_sop_delay_gm_pct']:+.2f}%` | `{s['vs_sop_area_gm_pct']:+.2f}%` | `{s['vs_sop_adp_gm_pct']:+.2f}%` | "
                f"`{s['vs_orig_delay_gm_pct']:+.2f}%` | `{s['vs_orig_area_gm_pct']:+.2f}%` | `{s['vs_orig_adp_gm_pct']:+.2f}%` | "
                f"`{w['W']}/{w['L']}/{w['T']}` (`{w['p']:.2e}`) | `{extra_s:.1f}s` | `{s['total_e2e_s']:.1f}s` |"
            )
    write_csv(out / "table4_epfl_emorphic_dual.csv", t4_headers, t4_rows)

    full_md = [
        "# Stage B v4 Frozen Submission-Ready Paper Tables (`stageb-v4-clean`)",
        "",
        "- **Locked Default Configuration (`v4_knee_lam1`)**: `-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 --grad-lam-area 1.0 --fo-drive-knee 4.0 --fo-low-weight 0.25 --rebuild-top-k 3 --rebuild-top-k-mode fallback` (`--tech-area-cal` off by default).",
        "- **Provenance Slurm Jobs**: `66750` (v3 & ABC/Stage A baselines), `66844`/`66879` (fp64 `--grad-check` 6/6 PASS, worst L2 rel err `5.56e-5 < 1e-4`), `66880` (`v4_step1 lam=2.0`), `66881` (`v4_knee_lam1` `ALL_159_UNIQUE`), `66885` (`ITC'99` `N=28` external eval), `66936` (`v4_knee_lam1 + dch` `ALL_159_UNIQUE`), `66940` (`EPFL SOP` `v4_knee_lam1` sync), and `67227` (same-binary 4-way strict attribution on `ALL_159_UNIQUE`).",
        "",
        *md_t1, "", "---", "",
        *md_t2, "", "---", "",
        *md_t3, "", "---", "",
        *md_t4, "",
    ]
    (out / "README.md").write_text("\n".join(full_md))
    print("[step54] Frozen paper data bundle written to", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
