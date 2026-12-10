#!/usr/bin/env python3
"""Step 55: Same-Binary Strict Mechanism Attribution Ablation on ALL_159_UNIQUE.

Evaluates 4 strictly controlled configurations on the EXACT SAME freshly compiled
`gpuls` binary, same 159 SHA-256 unique AIGs, same `--grad-lam-area 1.0`, and same
`--rebuild-top-k 3 --rebuild-top-k-mode fallback` submission rule:

  1. `v4_menu_greedy`  : No gradient (same binary, same menu, same dual-slope post-rebuild guard)
  2. `v4_no_fo_grad`   : Path 1 timing/slew gradient ONLY (`--no-fo-grad`)
  3. `v4_single_slope` : Path 1 + single-slope Path 2 (`--fo-low-weight 1.0`) + same `fallback top-k=3`
  4. `v4_full`         : Locked v4 default (Path 1 + dual-slope Path 2 `F_drive=4.0, w_low=0.25` + `fallback top-k=3`)

All 4 configs undergo 100% post-map `post_map.aig` `cec -n` and symmetric `opt_core_s` / `e2e_s` timing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from scripts.step47_codex_unified_eval import (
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

SUMMARY_TOTAL_RE = re.compile(r"rw4b SUMMARY:.*?total=([0-9.]+)ms")
ROUND_RANK_RE = re.compile(r"rebuildRank=(\d+)")


def run_gpuls(gpuls: Path, aig_in: Path, aig_out: Path, flags: str) -> dict:
    aig_out.parent.mkdir(parents=True, exist_ok=True)
    cmd = f"read {aig_in}; rw4b {flags}; write {aig_out}"
    t0 = time.perf_counter()
    try:
        p = subprocess.run(
            [str(gpuls), "-c", cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=300,
        )
        wall_s = time.perf_counter() - t0
        out = p.stdout or ""
        if p.returncode != 0 or not aig_out.is_file():
            return {
                "status": "GPU_ERR",
                "rc": p.returncode,
                "opt_wall_s": wall_s,
                "opt_core_s": None,
                "error": out[-300:],
            }
        m = SUMMARY_TOTAL_RE.search(out)
        core_s = (float(m.group(1)) / 1000.0) if m else wall_s
        ranks = [int(x) for x in ROUND_RANK_RE.findall(out)]
        return {
            "status": "OK",
            "opt_wall_s": wall_s,
            "opt_core_s": core_s,
            "core_from_summary": bool(m),
            "rebuild_ranks": ranks,
            "used_fallback": any(r > 1 for r in ranks),
        }
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "opt_wall_s": time.perf_counter() - t0, "opt_core_s": None}


def pair_stats(r_a: list[float], r_b: list[float]) -> dict:
    w = sum(1 for a, b in zip(r_a, r_b) if a < b * (1.0 - 1e-6))
    l = sum(1 for a, b in zip(r_a, r_b) if a > b * (1.0 + 1e-6))
    t = len(r_a) - w - l
    p = _wilcoxon_log_p(r_a, r_b)
    rel_gm = (_gm([a / b for a, b in zip(r_a, r_b)]) - 1.0) * 100.0
    rel_med = (statistics.median([a / b for a, b in zip(r_a, r_b)]) - 1.0) * 100.0
    return {"W": w, "L": l, "T": t, "p": p, "rel_gm_pct": rel_gm, "rel_med_pct": rel_med}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--gpuls", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    out_dir = args.run / "output"
    work_dir = args.run / "work"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Load ALL_159_UNIQUE circuits (exact same 170-record universe & canonical priority as step54)
    allowed_cids: set[str] = set()
    with JOB66881_V4_JSONL.open() as f:
        for line in f:
            allowed_cids.add(json.loads(line)["cid"])

    v3_rows: dict[str, dict] = {}
    with JOB66750_JSONL.open() as f:
        for line in f:
            r = json.loads(line)
            if r["cid"] in allowed_cids:
                v3_rows[r["cid"]] = r

    suite_prio = {"ACE": 0, "OpenABC": 1, "iwls2022": 2, "iwls2024": 3, "EPFL": 4, "iscas89": 5, "Ext24": 6}
    seen_sha: set[str] = set()
    unique_cids: list[str] = []
    for c in sorted(v3_rows.keys(), key=lambda x: (suite_prio.get(v3_rows[x]["suite"], 9), x)):
        sha = hashlib.sha256(Path(v3_rows[c]["aig"]).read_bytes()).hexdigest()
        if sha not in seen_sha:
            seen_sha.add(sha)
            unique_cids.append(c)

    print(f"[step55] Loaded {len(unique_cids)} SHA-256 unique circuits from Job 66750", flush=True)
    assert len(unique_cids) == 159, f"Expected 159 unique circuits, got {len(unique_cids)}"

    common_base = "--grad-lam-area 1.0 --rebuild-top-k 3 --rebuild-top-k-mode fallback -v 1"
    configs = [
        (
            "v4_menu_greedy",
            f"-r 3 --joint-grad --menu-greedy --fo-drive-knee 4.0 --fo-low-weight 0.25 {common_base}",
            "Same binary, same menu & dual-slope guard, NO gradient",
        ),
        (
            "v4_no_fo_grad",
            f"-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 --fo-drive-knee 4.0 --fo-low-weight 0.25 --no-fo-grad {common_base}",
            "Path 1 timing/slew gradient ONLY (Path 2 off)",
        ),
        (
            "v4_single_slope",
            f"-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 --fo-low-weight 1.0 {common_base}",
            "Path 1 + single-slope Path 2 + fallback top-k=3",
        ),
        (
            "v4_full",
            f"-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 --fo-drive-knee 4.0 --fo-low-weight 0.25 {common_base}",
            "Locked v4 default: Path 1 + dual-slope Path 2 + fallback top-k=3",
        ),
    ]

    results: dict[str, dict[str, dict]] = {tag: {} for tag, _, _ in configs}
    map_jobs: list[tuple] = []

    for tag, flags, _ in configs:
        t0 = time.perf_counter()
        for idx, cid in enumerate(unique_cids, 1):
            aig_in = Path(v3_rows[cid]["aig"])
            safe = cid.replace("/", "__")
            aig_out = work_dir / "aigs" / tag / f"{safe}.aig"
            res = run_gpuls(args.gpuls, aig_in, aig_out, flags)
            results[tag][cid] = res
            if res["status"] == "OK":
                map_jobs.append((tag, cid, str(aig_out), str(aig_in), "", str(work_dir / "map" / tag / safe)))
            if idx % 50 == 0 or idx == len(unique_cids):
                print(f"[step55] GPU {tag}: {idx}/{len(unique_cids)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    print(f"[step55] Running {len(map_jobs)} parallel ABC map + post-map CEC jobs (workers={args.workers})...", flush=True)
    t_map = time.perf_counter()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_abc_timed_in_session, job) for job in map_jobs]
        for f in as_completed(futs):
            tag, cid, mres = f.result()
            rec = results[tag][cid]
            gpu_wall_s = float(rec.get("opt_wall_s") or 0.0)
            abc_e2e_s = float(mres.get("e2e_abc_s") or 0.0)
            rec.update({
                "delay_ps": mres.get("delay_ps"),
                "area": mres.get("area"),
                "cec": mres.get("cec", "ERROR"),
                "cec_stage": mres.get("cec_stage", "post_map"),
                "abc_e2e_s": abc_e2e_s,
                "e2e_s": gpu_wall_s + abc_e2e_s,
            })
            done += 1
            if done % 100 == 0 or done == len(map_jobs):
                print(f"[step55] ABC map+CEC: {done}/{len(map_jobs)} ({time.perf_counter() - t_map:.1f}s)", flush=True)

    # Save per-circuit JSONL
    jsonl_path = out_dir / "step55_attribution_results.jsonl"
    with jsonl_path.open("w") as f:
        for cid in unique_cids:
            row = {
                "cid": cid,
                "suite": v3_rows[cid]["suite"],
                "aig": v3_rows[cid]["aig"],
                "orig_map": v3_rows[cid]["orig_map"],
            }
            for tag, _, _ in configs:
                row[tag] = results[tag][cid]
            f.write(json.dumps(row) + "\n")

    # Aggregate across ALL_159_UNIQUE and sub-suites (unique subsets)
    suite_defs = [
        ("ALL_159_UNIQUE", unique_cids),
        ("STD4", [c for c in unique_cids if v3_rows[c]["suite"] in ("ACE", "OpenABC", "iwls2022", "iwls2024")]),
        ("EPFL_UNIQUE", [c for c in unique_cids if v3_rows[c]["suite"] == "EPFL"]),
        ("ISCAS89", [c for c in unique_cids if v3_rows[c]["suite"] == "iscas89"]),
        ("Ext24_UNIQUE", [c for c in unique_cids if v3_rows[c]["suite"] == "Ext24"]),
    ]

    summary: dict = {"gpuls": str(args.gpuls), "suites": {}, "pairs": {}}
    md = [
        "# Step 55: Same-Binary Strict Mechanism Attribution on `ALL_159_UNIQUE`",
        "",
        f"- Binary: `{args.gpuls}`",
        "- All 4 configs share `--grad-lam-area 1.0 --rebuild-top-k 3 --rebuild-top-k-mode fallback`, Fast-GPU, 100% post-map `cec -n`.",
        "",
        "## 1. Per-Suite QoR & Symmetric `opt_core_s`",
        "",
        "| Suite | N | Config | CEC | Delay GM | Delay Med | Area GM | ADP GM | `opt_core_s` | `e2e_s` | Fallback Hits |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for sname, cids in suite_defs:
        summary["suites"][sname] = {}
        ratios_d: dict[str, list[float]] = {}
        ratios_a: dict[str, list[float]] = {}
        ratios_adp: dict[str, list[float]] = {}
        for tag, _, desc in configs:
            dr, ar, adpr = [], [], []
            cec_pass, fb_hits = 0, 0
            opt_core_s, e2e_s = 0.0, 0.0
            for c in cids:
                o = v3_rows[c]["orig_map"]
                r = results[tag][c]
                if r.get("cec") == "PASS":
                    cec_pass += 1
                if r.get("used_fallback"):
                    fb_hits += 1
                dr.append(r["delay_ps"] / o["delay_ps"])
                ar.append(r["area"] / o["area"])
                adpr.append((r["delay_ps"] * r["area"]) / (o["delay_ps"] * o["area"]))
                opt_core_s += float(r.get("opt_core_s") or 0.0)
                e2e_s += float(r.get("e2e_s") or 0.0)
            ratios_d[tag] = dr
            ratios_a[tag] = ar
            ratios_adp[tag] = adpr
            st = {
                "n": len(cids),
                "cec_pass": cec_pass,
                "delay_gm_pct": (_gm(dr) - 1.0) * 100.0,
                "delay_med_pct": (statistics.median(dr) - 1.0) * 100.0,
                "area_gm_pct": (_gm(ar) - 1.0) * 100.0,
                "adp_gm_pct": (_gm(adpr) - 1.0) * 100.0,
                "opt_core_s": opt_core_s,
                "e2e_s": e2e_s,
                "fallback_hits": fb_hits,
                "desc": desc,
            }
            summary["suites"][sname][tag] = st
            md.append(
                f"| `{sname}` | {len(cids)} | `{tag}` | `{cec_pass}/{len(cids)}` | "
                f"`{st['delay_gm_pct']:+.2f}%` | `{st['delay_med_pct']:+.2f}%` | "
                f"`{st['area_gm_pct']:+.2f}%` | `{st['adp_gm_pct']:+.2f}%` | "
                f"`{opt_core_s:.1f}s` | `{e2e_s:.1f}s` | `{fb_hits}` |"
            )

        summary["pairs"][sname] = {
            "full_vs_menuGreedy_delay": pair_stats(ratios_d["v4_full"], ratios_d["v4_menu_greedy"]),
            "full_vs_menuGreedy_adp": pair_stats(ratios_adp["v4_full"], ratios_adp["v4_menu_greedy"]),
            "noFo_vs_menuGreedy_delay": pair_stats(ratios_d["v4_no_fo_grad"], ratios_d["v4_menu_greedy"]),
            "noFo_vs_menuGreedy_adp": pair_stats(ratios_adp["v4_no_fo_grad"], ratios_adp["v4_menu_greedy"]),
            "full_vs_noFo_delay": pair_stats(ratios_d["v4_full"], ratios_d["v4_no_fo_grad"]),
            "full_vs_noFo_adp": pair_stats(ratios_adp["v4_full"], ratios_adp["v4_no_fo_grad"]),
            "full_vs_singleSlope_delay": pair_stats(ratios_d["v4_full"], ratios_d["v4_single_slope"]),
            "full_vs_singleSlope_adp": pair_stats(ratios_adp["v4_full"], ratios_adp["v4_single_slope"]),
        }

    md += [
        "",
        "## 2. Exact Same-Binary Paired Comparisons (Delay & ADP)",
        "",
        "| Suite | Comparison | Delay Rel GM | Delay W/L/T (`p`) | ADP Rel GM | ADP W/L/T (`p`) |",
        "|---|---|---:|---|---:|---|",
    ]
    pair_labels = [
        ("full_vs_menuGreedy", "`v4_full` vs `v4_menu_greedy` (Full Joint Grad)"),
        ("noFo_vs_menuGreedy", "`v4_no_fo_grad` vs `v4_menu_greedy` (Path 1 Only)"),
        ("full_vs_noFo", "`v4_full` vs `v4_no_fo_grad` (Path 2 Dual-Slope FO)"),
        ("full_vs_singleSlope", "`v4_full` vs `v4_single_slope` (Dual-Slope Knee)"),
    ]
    for sname, _ in suite_defs:
        for pk, plbl in pair_labels:
            pd = summary["pairs"][sname][f"{pk}_delay"]
            pa = summary["pairs"][sname][f"{pk}_adp"]
            md.append(
                f"| `{sname}` | {plbl} | `{pd['rel_gm_pct']:+.2f}%` | "
                f"`{pd['W']}/{pd['L']}/{pd['T']}` (`p={pd['p']:.2e}`) | "
                f"`{pa['rel_gm_pct']:+.2f}%` | `{pa['W']}/{pa['L']}/{pa['T']}` (`p={pa['p']:.2e}`) |"
            )

    (out_dir / "step55_attribution_summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "step55_attribution_report.md").write_text("\n".join(md) + "\n")
    print("[step55] DONE! Report at", out_dir / "step55_attribution_report.md", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
