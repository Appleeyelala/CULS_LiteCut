#!/usr/bin/env python3
"""Step 59: Stage B v5 Phase 2 — V5-Flow 2x2 Ablation (balance x refactor -z)
           & Same-Outer Solver Swap (Full / No-FO / Menu / Stage A) on ALL_159_UNIQUE.

Evaluates on the exact same newly built `gpuls` binary, 100% post-map `cec -n`, symmetric `opt_core_s`:
  1. `flow_core_only`       : Core only (no pre-bal, no post-rfz)
  2. `flow_bal_only`        : + --flow-pre-bal (guarded dual-slope GPU balance)
  3. `flow_rfz_only`        : + --flow-post-rfz (guarded dual-slope GPU refactor -m -z)
  4. `flow_bal_rfz_full`    : + --flow-pre-bal --flow-post-rfz (Full Path 1+2 solver)
  5. `flow_bal_rfz_nofo`    : Same bal+rfz outer, middle solver = No-FO (Path 1 only)
  6. `flow_bal_rfz_menu`    : Same bal+rfz outer, middle solver = Menu-Greedy (no grad)
  7. `flow_bal_rfz_stageA`  : Same bal+rfz outer, middle solver = Stage A
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from scripts.step47_codex_unified_eval import (
    STAGE_A_FLAGS,
    _gm,
    _run_abc_timed_in_session,
    _wilcoxon_log_p,
)

JOB66750_JSONL = Path(
    "/data/wushangge/CULS_LiteCut/runs/20261202T061901Z-step47-fast-gpu-cached-24700d1d/output/results.jsonl"
)
JOB66881_V4_JSONL = Path(
    "/data/wushangge/CULS_LiteCut/runs/20261203T095348Z-step51b-v4-knee-lam1-all161-f060abfa/output/step51_v4_results.jsonl"
)

SUMMARY_RE = re.compile(r"rw4b SUMMARY:.*?total=([0-9.]+)ms")


def run_gpuls(gpuls: Path, aig_in: Path, aig_out: Path, flags: str) -> dict:
    aig_out.parent.mkdir(parents=True, exist_ok=True)
    cmd = f"read {aig_in}; rw4b {flags}; write {aig_out}"
    t0 = time.perf_counter()
    p = subprocess.run([str(gpuls), "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
    wall_s = time.perf_counter() - t0
    out = p.stdout or ""
    if p.returncode != 0 or not aig_out.is_file():
        return {"status": "GPU_ERR", "rc": p.returncode, "opt_wall_s": wall_s, "error": out[-300:]}
    m = SUMMARY_RE.search(out)
    return {
        "status": "OK",
        "opt_wall_s": wall_s,
        "opt_core_s": float(m.group(1)) / 1000.0 if m else wall_s,
        "bal_accepted": "flow_pre_bal]:" in out and "-> ACCEPT" in out.split("flow_pre_bal]:")[1].splitlines()[0],
        "rfz_accepted": "flow_post_rfz]:" in out and "-> ACCEPT" in out.split("flow_post_rfz]:")[1].splitlines()[0],
    }


def pair_stats(ra: list[float], rb: list[float]) -> dict:
    w = sum(1 for a, b in zip(ra, rb) if a < b * (1.0 - 1e-6))
    l = sum(1 for a, b in zip(ra, rb) if a > b * (1.0 + 1e-6))
    t = len(ra) - w - l
    return {
        "W": w, "L": l, "T": t,
        "p": _wilcoxon_log_p(ra, rb),
        "rel_gm_pct": (_gm([a / b for a, b in zip(ra, rb)]) - 1.0) * 100.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--gpuls", type=Path, required=True)
    parser.add_argument("--core-extra", type=str, default="", help="Optional winning Phase 1 flags to include in Core")
    parser.add_argument("--reuse-aig-dir", type=Path, default=None, help="Optional existing work/aigs directory to reuse")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    out_dir = args.run / "output"
    work_dir = args.run / "work"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    allowed = {json.loads(l)["cid"] for l in JOB66881_V4_JSONL.open()}
    v3_rows = {r["cid"]: r for r in (json.loads(l) for l in JOB66750_JSONL.open()) if r["cid"] in allowed}
    suite_prio = {"ACE": 0, "OpenABC": 1, "iwls2022": 2, "iwls2024": 3, "EPFL": 4, "iscas89": 5, "Ext24": 6}
    seen_sha, unique_cids = set(), []
    for c in sorted(v3_rows.keys(), key=lambda x: (suite_prio.get(v3_rows[x]["suite"], 9), x)):
        sha = hashlib.sha256(Path(v3_rows[c]["aig"]).read_bytes()).hexdigest()
        if sha not in seen_sha:
            seen_sha.add(sha)
            unique_cids.append(c)
    assert len(unique_cids) == 159

    base_core = (
        f"-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 "
        f"--grad-lam-area 1.0 --fo-drive-knee 4.0 --fo-low-weight 0.25 "
        f"--rebuild-top-k 3 --rebuild-top-k-mode fallback {args.core_extra} -v 1"
    ).strip()

    configs = [
        ("flow_core_only", base_core, "Core only (no pre-bal, no post-rfz)"),
        ("flow_bal_only", f"{base_core} --flow-pre-bal", "+ guarded GPU balance"),
        ("flow_rfz_only", f"{base_core} --flow-post-rfz", "+ guarded GPU refactor -m -z"),
        ("flow_bal_rfz_full", f"{base_core} --flow-pre-bal --flow-post-rfz", "Full Flow: bal + Full(Path1+2) + rfz"),
        ("flow_bal_rfz_nofo", f"{base_core} --no-fo-grad --flow-pre-bal --flow-post-rfz", "Same outer: bal + No-FO(Path1) + rfz"),
        ("flow_bal_rfz_menu", f"{base_core} --menu-greedy --flow-pre-bal --flow-post-rfz", "Same outer: bal + Menu-Greedy + rfz"),
        ("flow_bal_rfz_stageA", f"{STAGE_A_FLAGS} --flow-pre-bal --flow-post-rfz", "Same outer: bal + Stage A + rfz"),
    ]

    results = {tag: {} for tag, _, _ in configs}
    map_jobs = []
    for tag, flags, _ in configs:
        t0 = time.perf_counter()
        if args.reuse_aig_dir is not None:
            for cid in unique_cids:
                aig_in = Path(v3_rows[cid]["aig"])
                safe = cid.replace("/", "__")
                aig_out = args.reuse_aig_dir / tag / f"{safe}.aig"
                if aig_out.is_file() and aig_out.stat().st_size > 0:
                    results[tag][cid] = {"status": "OK", "opt_wall_s": 0.0, "opt_core_s": 0.0, "bal_accepted": False, "rfz_accepted": False}
                    map_jobs.append((tag, cid, str(aig_out), str(aig_in), "", str(work_dir / "map" / tag / safe)))
                else:
                    results[tag][cid] = {"status": "GPU_ERR", "cec": "ERROR", "opt_wall_s": 0.0, "opt_core_s": 0.0}
            print(f"[step59] Reused {tag} AIGs ({sum(1 for r in results[tag].values() if r['status']=='OK')}/159)", flush=True)
            continue
        gpu_tasks = []
        for cid in unique_cids:
            aig_in = Path(v3_rows[cid]["aig"])
            safe = cid.replace("/", "__")
            aig_out = work_dir / "aigs" / tag / f"{safe}.aig"
            gpu_tasks.append((cid, aig_in, aig_out))
        with ProcessPoolExecutor(max_workers=2) as gex:
            gfuts = {gex.submit(run_gpuls, args.gpuls, aig_in, aig_out, flags): (cid, aig_in, aig_out)
                     for cid, aig_in, aig_out in gpu_tasks}
            for f in as_completed(gfuts):
                cid, aig_in, aig_out = gfuts[f]
                res = f.result()
                results[tag][cid] = res
                if res["status"] == "OK":
                    map_jobs.append((tag, cid, str(aig_out), str(aig_in), "", str(work_dir / "map" / tag / cid.replace("/", "__"))))
        print(f"[step59] GPU {tag} (159 circuits) done in {time.perf_counter() - t0:.1f}s", flush=True)

    print(f"[step59] Running {len(map_jobs)} parallel ABC map + post-map CEC jobs...", flush=True)
    t_map = time.perf_counter()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_abc_timed_in_session, job) for job in map_jobs]
        for f in as_completed(futs):
            tag, cid, mres = f.result()
            rec = results[tag][cid]
            gpu_wall = float(rec.get("opt_wall_s") or 0.0)
            abc_e2e = float(mres.get("e2e_abc_s") or 0.0)
            rec.update({
                "delay_ps": mres.get("delay_ps"),
                "area": mres.get("area"),
                "cec": mres.get("cec", "ERROR"),
                "e2e_s": gpu_wall + abc_e2e,
            })
            done += 1
            if done % 200 == 0 or done == len(map_jobs):
                print(f"[step59] ABC map+CEC: {done}/{len(map_jobs)} ({time.perf_counter() - t_map:.1f}s)", flush=True)

    def is_pass(r: dict | None) -> bool:
        return bool(r and r.get("cec") == "PASS" and r.get("delay_ps") and r.get("area"))

    common_cids = [c for c in unique_cids if all(is_pass(results[tag].get(c)) for tag, _, _ in configs)]
    print(f"[step59] Strict common PASS subset across all 7 Flow configs: {len(common_cids)}/159", flush=True)

    res_d = [v3_rows[c]["abc_resyn2"]["delay_ps"] / v3_rows[c]["orig_map"]["delay_ps"] for c in common_cids]
    res_a = [v3_rows[c]["abc_resyn2"]["area"] / v3_rows[c]["orig_map"]["area"] for c in common_cids]
    res_adp = [x * y for x, y in zip(res_d, res_a)]

    ratios_d, ratios_adp = {}, {}
    summary = {"n_common": len(common_cids), "configs": {}, "pairs": {}}
    md = [
        f"# Step 59: Stage B v5 Phase 2 — V5-Flow 2x2 Ablation & Same-Outer Solver Swap (Strict Common `N = {len(common_cids)} / 159`)",
        "",
        "| Config | Total CEC | Common N | Delay GM | Delay Med | Area GM | ADP GM | Area >+10% | Role |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    csv_rows = []
    for tag, _, desc in configs:
        tot_pass = sum(1 for c in unique_cids if is_pass(results[tag].get(c)))
        dr, ar, adpr = [], [], []
        over10 = 0
        for c in common_cids:
            o = v3_rows[c]["orig_map"]
            r = results[tag][c]
            d_r = r["delay_ps"] / o["delay_ps"]
            a_r = r["area"] / o["area"]
            if a_r > 1.10:
                over10 += 1
            dr.append(d_r)
            ar.append(a_r)
            adpr.append(d_r * a_r)
        ratios_d[tag] = dr
        ratios_adp[tag] = adpr
        st = {
            "n_total": 159, "cec_pass_total": tot_pass, "n_common": len(common_cids),
            "delay_gm_pct": (_gm(dr) - 1.0) * 100.0,
            "delay_med_pct": (statistics.median(dr) - 1.0) * 100.0,
            "area_gm_pct": (_gm(ar) - 1.0) * 100.0,
            "adp_gm_pct": (_gm(adpr) - 1.0) * 100.0,
            "area_over10": over10, "desc": desc,
        }
        summary["configs"][tag] = st
        md.append(
            f"| `{tag}` | `{tot_pass}/159` | {len(common_cids)} | `{st['delay_gm_pct']:+.2f}%` | `{st['delay_med_pct']:+.2f}%` | "
            f"`{st['area_gm_pct']:+.2f}%` | `{st['adp_gm_pct']:+.2f}%` | `{over10}/{len(common_cids)}` | {desc} |"
        )
        csv_rows.append([
            tag, f"{tot_pass}/159", len(common_cids), f"{st['delay_gm_pct']:+.2f}", f"{st['delay_med_pct']:+.2f}",
            f"{st['area_gm_pct']:+.2f}", f"{st['adp_gm_pct']:+.2f}", over10,
        ])

    # Add abc_resyn2 reference line on exact same common subset
    md.append(
        f"| `abc_resyn2 (ref)` | `159/159` | {len(common_cids)} | `{(_gm(res_d)-1)*100:+.2f}%` | `{(statistics.median(res_d)-1)*100:+.2f}%` | "
        f"`{(_gm(res_a)-1)*100:+.2f}%` | `{(_gm(res_adp)-1)*100:+.2f}%` | `-` | ABC 10-step multi-op flow |"
    )
    # Also add full 159/159 comparison for flow_core_only vs flow_bal_only (100% coverage)
    md += ["", "### Full `159/159` Coverage (`flow_core_only` vs `flow_bal_only` vs `abc_resyn2`)", ""]
    for tag in ["flow_core_only", "flow_bal_only"]:
        dr159 = [results[tag][c]["delay_ps"] / v3_rows[c]["orig_map"]["delay_ps"] for c in unique_cids]
        ar159 = [results[tag][c]["area"] / v3_rows[c]["orig_map"]["area"] for c in unique_cids]
        adp159 = [x * y for x, y in zip(dr159, ar159)]
        md.append(f"- `{tag}` (`159/159` PASS): Delay GM `{(_gm(dr159)-1)*100:+.2f}%` (Med `{(statistics.median(dr159)-1)*100:+.2f}%`), Area GM `{(_gm(ar159)-1)*100:+.2f}%`, ADP GM `{(_gm(adp159)-1)*100:+.2f}%`")

    pair_specs = [
        ("flowFull_vs_flowNoFo", ratios_d["flow_bal_rfz_full"], ratios_d["flow_bal_rfz_nofo"], ratios_adp["flow_bal_rfz_full"], ratios_adp["flow_bal_rfz_nofo"], "Same-Outer Path 2 (`flow_full` vs `flow_nofo`)"),
        ("flowFull_vs_flowMenu", ratios_d["flow_bal_rfz_full"], ratios_d["flow_bal_rfz_menu"], ratios_adp["flow_bal_rfz_full"], ratios_adp["flow_bal_rfz_menu"], "Same-Outer Full Grad (`flow_full` vs `flow_menu`)"),
        ("flowFull_vs_flowStageA", ratios_d["flow_bal_rfz_full"], ratios_d["flow_bal_rfz_stageA"], ratios_adp["flow_bal_rfz_full"], ratios_adp["flow_bal_rfz_stageA"], "Same-Outer vs Stage A (`flow_full` vs `flow_stageA`)"),
        ("flowFull_vs_resyn2", ratios_d["flow_bal_rfz_full"], res_d, ratios_adp["flow_bal_rfz_full"], res_adp, "Flow vs `abc_resyn2` (`flow_full` vs `resyn2`)"),
    ]
    md += [
        "",
        "## 2. Exact Paired Comparisons (Phase 2 Flow)",
        "",
        "| Comparison | Delay Rel GM | Delay W/L/T (`p`) | ADP Rel GM | ADP W/L/T (`p`) |",
        "|---|---:|---|---:|---|",
    ]
    for pk, da, db, aa, ab, lbl in pair_specs:
        pd = pair_stats(da, db)
        pa = pair_stats(aa, ab)
        summary["pairs"][pk] = {"delay": pd, "adp": pa}
        md.append(
            f"| {lbl} | `{pd['rel_gm_pct']:+.2f}%` | `{pd['W']}/{pd['L']}/{pd['T']}` (`p={pd['p']:.2e}`) | "
            f"`{pa['rel_gm_pct']:+.2f}%` | `{pa['W']}/{pa['L']}/{pa['T']}` (`p={pa['p']:.2e}`) |"
        )

    with (out_dir / "step59_flow_results.jsonl").open("w") as f:
        for cid in unique_cids:
            row = {"cid": cid, "suite": v3_rows[cid]["suite"], "orig_map": v3_rows[cid]["orig_map"]}
            for tag, _, _ in configs:
                row[tag] = results[tag][cid]
            f.write(json.dumps(row) + "\n")
    with (out_dir / "step59_flow_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Config", "Total_CEC", "Common_N", "Delay_GM", "Delay_Med", "Area_GM", "ADP_GM", "Area_Over10"])
        w.writerows(csv_rows)
    (out_dir / "step59_flow_summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "step59_flow_report.md").write_text("\n".join(md) + "\n")
    print("[step59] DONE! Report at", out_dir / "step59_flow_report.md", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
