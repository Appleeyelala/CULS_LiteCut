#!/usr/bin/env python3
"""Step 58: Stage B v5 Phase 0 (Locked lam=1 Fast-CUDA Grad-Check + CPU/GPU Parity)
           & Phase 1 (Single-Toggle Core Ablation on ALL_159_UNIQUE).

Hard Gate 0A: Locked `lam=1.0` `--grad-check` on BOTH fast CUDA backward (`!deterministic`)
              and `--deterministic` across 3 circuits x 2 temperatures (12 checks < 1e-4).
Hard Gate 0B: CPU (`--cpu-grad`) vs GPU (`--deterministic`) numerical alignment check.
Phase 1     : Single-toggle ablation on the EXACT SAME newly built binary across ALL_159_UNIQUE:
              `v4_base`, `v5_A1`, `v5_A2`, `v5_A3_load`, `v5_A3_wb`, `v5_A4`
              with 100% post-map `cec -n`, reject-reason breakdown, and exact paired stats.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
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

V4_BASE_FLAGS = (
    "-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 "
    "--grad-lam-area 1.0 --fo-drive-knee 4.0 --fo-low-weight 0.25 "
    "--rebuild-top-k 3 --rebuild-top-k-mode fallback -v 1"
)

SUMMARY_RE = re.compile(
    r"rw4b SUMMARY: ands=(\d+) level=(\d+) applied=(\d+) \| total=([0-9.]+)ms "
    r"\(gpu_timing=([0-9.]+)ms gpu_enum=([0-9.]+)ms gpu_eval=([0-9.]+)ms "
    r"host_pack=([0-9.]+)ms grad=([0-9.]+)ms disc=([0-9.]+)ms rebuild=([0-9.]+)ms macro=([0-9.]+)ms\)"
)
CHECK_RE = re.compile(r"rw4b-grad CHECK \[([^\]]+)\] \(([^)]+)\):.*?tested=(\d+) global_l2_rel_err=([0-9.eE+-]+) max_abs_err=([0-9.eE+-]+).*?\[(PASS<1e-4|FAIL)\]")
REASON_RE = re.compile(r"reason=([A-Z_]+)")
RANK_RE = re.compile(r"rebuildRank=(\d+)")


def run_gpuls(gpuls: Path, aig_in: Path, aig_out: Path, flags: str, env_extra: dict | None = None) -> dict:
    aig_out.parent.mkdir(parents=True, exist_ok=True)
    cmd = f"read {aig_in}; rw4b {flags}; write {aig_out}"
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    t0 = time.perf_counter()
    p = subprocess.run([str(gpuls), "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300, env=env)
    wall_s = time.perf_counter() - t0
    out = p.stdout or ""
    if p.returncode != 0 or not aig_out.is_file():
        return {"status": "GPU_ERR", "rc": p.returncode, "opt_wall_s": wall_s, "error": out[-400:]}
    m = SUMMARY_RE.search(out)
    rec = {
        "status": "OK",
        "opt_wall_s": wall_s,
        "opt_core_s": float(m.group(4)) / 1000.0 if m else wall_s,
        "final_ands": int(m.group(1)) if m else None,
        "ms_grad": float(m.group(9)) if m else 0.0,
        "ms_disc": float(m.group(10)) if m else 0.0,
        "ms_rebuild": float(m.group(11)) if m else 0.0,
        "reasons": REASON_RE.findall(out),
        "ranks": [int(x) for x in RANK_RE.findall(out)],
    }
    return rec


def pair_stats(ra: list[float], rb: list[float]) -> dict:
    w = sum(1 for a, b in zip(ra, rb) if a < b * (1.0 - 1e-6))
    l = sum(1 for a, b in zip(ra, rb) if a > b * (1.0 + 1e-6))
    t = len(ra) - w - l
    return {
        "W": w, "L": l, "T": t,
        "p": _wilcoxon_log_p(ra, rb),
        "rel_gm_pct": (_gm([a / b for a, b in zip(ra, rb)]) - 1.0) * 100.0,
        "rel_med_pct": (statistics.median([a / b for a, b in zip(ra, rb)]) - 1.0) * 100.0,
    }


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

    # 1) Hard Gate 0A: Locked lam=1.0 grad-check (both fast_cuda and det)
    gc_circuits = [
        ("c1355_orig", "/data/wushangge/CULS_LiteCut/assets/inputs/paper_audit_905/OpenABC/c1355_orig.aig"),
        ("c5315_orig", "/data/wushangge/CULS_LiteCut/assets/inputs/paper_audit_905/OpenABC/c5315_orig.aig"),
        ("aes_orig", "/data/wushangge/CULS_LiteCut/assets/inputs/paper_audit_905/OpenABC/aes_orig.aig"),
    ]
    gc_records = []
    for cname, aig in gc_circuits:
        for mode, extra in [("fast_cuda", ""), ("det", "--deterministic")]:
            cmd = f"read {aig}; rw4b -r 1 {V4_BASE_FLAGS[5:]} --grad-check {extra}"
            p = subprocess.run([str(args.gpuls), "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
            out = p.stdout or ""
            hits = CHECK_RE.findall(out)
            if p.returncode != 0 or len(hits) < 2 or any(h[5] != "PASS<1e-4" for h in hits):
                print(f"[step58] FATAL GRAD-CHECK FAIL on {cname} ({mode}): rc={p.returncode}\n{out[-600:]}", flush=True)
                return 2
            for tp, mstr, tested, rel, abs_e, verdict in hits:
                gc_records.append({
                    "circuit": cname, "mode": mode, "temp": tp,
                    "tested": int(tested), "l2_rel": float(rel), "max_abs": float(abs_e), "verdict": verdict,
                })
    print(f"[step58] Hard Gate 0A PASSED: {len(gc_records)}/12 locked lam=1.0 grad-checks PASS < 1e-4 (worst={max(r['l2_rel'] for r in gc_records):.3e})", flush=True)

    # 2) Hard Gate 0B: CPU vs GPU parity on 3 circuits
    parity_rows = []
    for cname, aig in gc_circuits:
        g_out = work_dir / "parity" / f"{cname}_gpu.aig"
        c_out = work_dir / "parity" / f"{cname}_cpu8.aig"
        rg = run_gpuls(args.gpuls, Path(aig), g_out, f"{V4_BASE_FLAGS} --deterministic")
        rc = run_gpuls(args.gpuls, Path(aig), c_out, f"{V4_BASE_FLAGS} --cpu-grad", env_extra={"OMP_NUM_THREADS": "8"})
        parity_rows.append({
            "circuit": cname,
            "gpu_ands": rg.get("final_ands"), "cpu_ands": rc.get("final_ands"),
            "gpu_grad_ms": rg.get("ms_grad"), "cpu8_grad_ms": rc.get("ms_grad"),
        })
    print("[step58] Hard Gate 0B CPU vs GPU parity:", parity_rows, flush=True)

    # 3) Load ALL_159_UNIQUE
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

    # 4) Phase 1 Single-Toggle Ablation (6 configs on exact same binary)
    configs = [
        ("v4_base", V4_BASE_FLAGS, "Phase 0 parity baseline (all v5 flags OFF)"),
        ("v5_A1", f"{V4_BASE_FLAGS} --max-cum-area-inc 0.10", "+A1: entry-relative 10% AND cap"),
        ("v5_A2", f"{V4_BASE_FLAGS} --grad-high-theta-backup", "+A2: independent pure-grad high-theta backup"),
        ("v5_A3_load", f"{V4_BASE_FLAGS} --outer-dual-slope", "+A3-load: full outer dual-slope propagation"),
        ("v5_A3_wb", f"{V4_BASE_FLAGS} --fix-warm-best", "+A3-wb: warm-best re-selection after wire-fold prune"),
        ("v5_A4", f"{V4_BASE_FLAGS} --off-crit-area-pass", "+A4: 1-pass off-critical 4-cut area recovery"),
    ]

    results = {tag: {} for tag, _, _ in configs}
    map_jobs = []
    for tag, flags, _ in configs:
        t0 = time.perf_counter()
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
        print(f"[step58] GPU {tag} (159 circuits) done in {time.perf_counter() - t0:.1f}s", flush=True)

    print(f"[step58] Running {len(map_jobs)} parallel ABC map + post-map CEC jobs (workers={args.workers})...", flush=True)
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
                print(f"[step58] ABC map+CEC: {done}/{len(map_jobs)} ({time.perf_counter() - t_map:.1f}s)", flush=True)

    # 5) Aggregate & summarize
    summary = {"grad_checks": gc_records, "cpu_gpu_parity": parity_rows, "configs": {}, "pairs_vs_v4": {}, "pairs_vs_sa": {}}
    ratios_d, ratios_adp = {}, {}
    sa_d = [v3_rows[c]["stageA_fixed"]["delay_ps"] / v3_rows[c]["orig_map"]["delay_ps"] for c in unique_cids]
    sa_adp = [(v3_rows[c]["stageA_fixed"]["delay_ps"] * v3_rows[c]["stageA_fixed"]["area"]) /
              (v3_rows[c]["orig_map"]["delay_ps"] * v3_rows[c]["orig_map"]["area"]) for c in unique_cids]

    md = [
        "# Step 58: Stage B v5 Phase 0 (Grad-Check & Parity) + Phase 1 (Single-Toggle Ablation on `ALL_159_UNIQUE`)",
        "",
        f"- **Hard Gate 0A (Locked `lam=1.0` `--grad-check`)**: `{len(gc_records)}/12 PASS < 1e-4` (fast CUDA + deterministic; worst L2 rel err = `{max(r['l2_rel'] for r in gc_records):.3e}`)",
        "",
        "## 1. Phase 1 Single-Toggle Ablation (`ALL_159_UNIQUE`, N = 159, Same Binary)",
        "",
        "| Config | CEC | Delay GM | Delay Med | Area GM | ADP GM | Area >+10% | `opt_core_s` | `grad_s` | `e2e_s` | vs `v4_base` D (`p`) | vs `Stage A` W/L/T (`p`) | Role |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]

    csv_rows = []
    for tag, _, desc in configs:
        dr, ar, adpr = [], [], []
        cec_p, over10 = 0, 0
        opt_s, grad_s, e2e_s = 0.0, 0.0, 0.0
        reason_counts: dict[str, int] = {}
        for c in unique_cids:
            o = v3_rows[c]["orig_map"]
            r = results[tag][c]
            if r.get("cec") == "PASS":
                cec_p += 1
            d_r = r["delay_ps"] / o["delay_ps"]
            a_r = r["area"] / o["area"]
            if a_r > 1.10:
                over10 += 1
            dr.append(d_r)
            ar.append(a_r)
            adpr.append(d_r * a_r)
            opt_s += float(r.get("opt_core_s") or 0.0)
            grad_s += float(r.get("ms_grad") or 0.0) / 1000.0
            e2e_s += float(r.get("e2e_s") or 0.0)
            for rsn in r.get("reasons", []):
                reason_counts[rsn] = reason_counts.get(rsn, 0) + 1
        ratios_d[tag] = dr
        ratios_adp[tag] = adpr
        st = {
            "n": 159, "cec_pass": cec_p,
            "delay_gm_pct": (_gm(dr) - 1.0) * 100.0,
            "delay_med_pct": (statistics.median(dr) - 1.0) * 100.0,
            "area_gm_pct": (_gm(ar) - 1.0) * 100.0,
            "adp_gm_pct": (_gm(adpr) - 1.0) * 100.0,
            "area_over10": over10,
            "opt_core_s": opt_s, "grad_s": grad_s, "e2e_s": e2e_s,
            "reason_counts": reason_counts, "desc": desc,
        }
        summary["configs"][tag] = st

    for tag, _, desc in configs:
        st = summary["configs"][tag]
        pv4 = pair_stats(ratios_d[tag], ratios_d["v4_base"])
        psa = pair_stats(ratios_d[tag], sa_d)
        summary["pairs_vs_v4"][tag] = pv4
        summary["pairs_vs_sa"][tag] = psa
        v4_str = "ref" if tag == "v4_base" else f"`{pv4['rel_gm_pct']:+.2f}%` (`p={pv4['p']:.2e}`)"
        sa_str = f"`{psa['W']}/{psa['L']}/{psa['T']}` (`p={psa['p']:.2e}`)"
        md.append(
            f"| `{tag}` | `{st['cec_pass']}/159` | `{st['delay_gm_pct']:+.2f}%` | `{st['delay_med_pct']:+.2f}%` | "
            f"`{st['area_gm_pct']:+.2f}%` | `{st['adp_gm_pct']:+.2f}%` | `{st['area_over10']}/159` | "
            f"`{st['opt_core_s']:.1f}s` | `{st['grad_s']:.1f}s` | `{st['e2e_s']:.1f}s` | {v4_str} | {sa_str} | {desc} |"
        )
        csv_rows.append([
            tag, f"{st['cec_pass']}/159", f"{st['delay_gm_pct']:+.2f}", f"{st['delay_med_pct']:+.2f}",
            f"{st['area_gm_pct']:+.2f}", f"{st['adp_gm_pct']:+.2f}", st["area_over10"],
            f"{st['opt_core_s']:.1f}", f"{st['grad_s']:.1f}", f"{st['e2e_s']:.1f}",
        ])

    md += ["", "## 2. Per-Round Commit / Reject Reason Breakdown", ""]
    for tag, _, _ in configs:
        md.append(f"- `{tag}`: `{summary['configs'][tag]['reason_counts']}`")

    with (out_dir / "step58_results.jsonl").open("w") as f:
        for cid in unique_cids:
            row = {"cid": cid, "suite": v3_rows[cid]["suite"], "orig_map": v3_rows[cid]["orig_map"]}
            for tag, _, _ in configs:
                row[tag] = results[tag][cid]
            f.write(json.dumps(row) + "\n")
    with (out_dir / "step58_phase1_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Config", "CEC", "Delay_GM", "Delay_Med", "Area_GM", "ADP_GM", "Area_Over10", "opt_core_s", "grad_s", "e2e_s"])
        w.writerows(csv_rows)
    (out_dir / "step58_summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "step58_report.md").write_text("\n".join(md) + "\n")
    print("[step58] DONE! Report at", out_dir / "step58_report.md", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
