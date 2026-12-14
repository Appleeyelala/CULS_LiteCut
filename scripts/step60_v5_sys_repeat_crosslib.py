#!/usr/bin/env python3
"""Step 60: Stage B v5 Phase 3 — DAC Systems, Repeatability & Cross-Library Verification.

Three independent pillars:
  1. Same-Algorithm CPU (OpenMP 1 / 4 / 8 / 16 threads) vs GPU Scaling Curve:
     12 circuits spanning 500 -> 115,000 ANDs, reporting exact `grad_ms`, `disc_ms`, `total_ms`
     and pure solver speedup (`CPU_grad / GPU_grad`) across thread counts.
  2. Same-Binary 5x Repeatability Variance Study:
     10 representative circuits x 5 independent runs (fast CUDA vs deterministic),
     reporting Delay/Area mean, relative std (%), and unique output AIG SHA count.
  3. Cross-Library Fixed-Parameter Verification (Nangate45 `.lib`):
     Evaluates `orig_map`, `abc_resyn2`, `stageA_fixed`, `v4_no_fo_grad`, `v4_single_slope`,
     and `v4_full` on STD4 (98) + EPFL (19) + MCNC-38 (38) = 155 circuits using identical
     hyperparameters (`F_drive=4.0, w_low=0.25, lam=1.0`, zero retuning!) and 100% post-map `cec -n`.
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

from global_timing.evaluation import parse_timing
from scripts.step47_codex_unified_eval import (
    ABC_EVAL,
    RESYN2_EXPANDED,
    STAGE_A_FLAGS,
    TIME_RE,
    _gm,
    _wilcoxon_log_p,
)
from scripts.step56_multi_dataset_survey import parse_aig_topology

LIB_NANGATE45 = Path("/data/wushangge/CULS_LiteCut/assets/libraries/nangate45.lib")
JOB66750_JSONL = Path(
    "/data/wushangge/CULS_LiteCut/runs/20261202T061901Z-step47-fast-gpu-cached-24700d1d/output/results.jsonl"
)
JOB66881_V4_JSONL = Path(
    "/data/wushangge/CULS_LiteCut/runs/20261203T095348Z-step51b-v4-knee-lam1-all161-f060abfa/output/step51_v4_results.jsonl"
)
MCNC_DIR = Path("/data/wushangge/CULS_LiteCut/assets/inputs/extra_benchmarks/mcnc_lgsynth91/aig")

V4_FLAGS = (
    "-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 "
    "--grad-lam-area 1.0 --fo-drive-knee 4.0 --fo-low-weight 0.25 "
    "--rebuild-top-k 3 --rebuild-top-k-mode fallback -v 1"
)
SUMMARY_RE = re.compile(
    r"rw4b SUMMARY: ands=(\d+) level=(\d+) applied=(\d+) \| total=([0-9.]+)ms "
    r"\(gpu_timing=([0-9.]+)ms gpu_enum=([0-9.]+)ms gpu_eval=([0-9.]+)ms "
    r"host_pack=([0-9.]+)ms grad=([0-9.]+)ms disc=([0-9.]+)ms rebuild=([0-9.]+)ms macro=([0-9.]+)ms\)"
)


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
        return {"status": "GPU_ERR", "opt_wall_s": wall_s, "error": out[-300:]}
    m = SUMMARY_RE.search(out)
    return {
        "status": "OK",
        "opt_wall_s": wall_s,
        "opt_core_ms": float(m.group(4)) if m else wall_s * 1000.0,
        "grad_ms": float(m.group(9)) if m else 0.0,
        "disc_ms": float(m.group(10)) if m else 0.0,
        "rebuild_ms": float(m.group(11)) if m else 0.0,
        "sha": hashlib.sha256(aig_out.read_bytes()).hexdigest(),
    }


def _run_abc_nangate(job: tuple) -> tuple:
    tag, cid, in_aig, orig_aig, flow, work_dir_str = job
    w = Path(work_dir_str)
    w.mkdir(parents=True, exist_ok=True)
    post_aig = w / "post_map.aig"
    env = dict(os.environ, CULS_GLOBAL_TIMING_REPORT="1")
    if flow:
        cmd = f"read_lib {LIB_NANGATE45}; read_aiger {in_aig}; time; {flow}; time; map; topo; stime -p; time; strash; write_aiger {post_aig}"
    else:
        cmd = f"read_lib {LIB_NANGATE45}; read_aiger {in_aig}; time; map; topo; stime -p; time; strash; write_aiger {post_aig}"
    try:
        p = subprocess.run([str(ABC_EVAL), "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600, env=env)
        out = p.stdout or ""
        if p.returncode != 0 or not post_aig.is_file():
            return tag, cid, {"status": "MAP_ERR", "cec": "ERROR"}
        parsed = parse_timing(out)
        if not parsed.get("delay_ps") or not parsed.get("area"):
            return tag, cid, {"status": "PARSE_ERR", "cec": "ERROR"}
        t_marks = [(float(m.group(1)), float(m.group(2))) for m in TIME_RE.finditer(out)]
        opt_s = t_marks[1][0] if (flow and len(t_marks) >= 3) else 0.0
        e2e_abc_s = t_marks[2][1] if (flow and len(t_marks) >= 3) else (t_marks[1][1] if len(t_marks) >= 2 else 0.0)
        if tag == "orig_map":
            cec = "PASS"
        else:
            pc = subprocess.run([str(ABC_EVAL), "-c", f"cec -n {orig_aig} {post_aig}"],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)
            cec = "PASS" if (pc.returncode == 0 and "Networks are equivalent" in (pc.stdout or "")) else "FAIL"
        try:
            post_aig.unlink(missing_ok=True)
        except Exception:
            pass
        return tag, cid, {
            "status": "OK", "cec": cec,
            "delay_ps": parsed["delay_ps"], "area": parsed["area"],
            "opt_core_s": opt_s, "e2e_abc_s": e2e_abc_s,
        }
    except subprocess.TimeoutExpired:
        return tag, cid, {"status": "TO", "cec": "TO"}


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
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    out_dir = args.run / "output"
    work_dir = args.run / "work"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    # ---- Pillar 1: Same-Algorithm OpenMP CPU (1/4/8/16) vs GPU Scaling Curve ----
    scale_panel = [
        ("c1355", "/data/wushangge/CULS_LiteCut/assets/inputs/paper_audit_905/OpenABC/c1355_orig.aig"),
        ("c5315", "/data/wushangge/CULS_LiteCut/assets/inputs/paper_audit_905/OpenABC/c5315_orig.aig"),
        ("sin", "/data/wushangge/CULS_LiteCut/assets/inputs/rlo_benchmark/EPFL/arithmetic/sin.aig"),
        ("arbiter", "/data/wushangge/CULS_LiteCut/assets/inputs/rlo_benchmark/EPFL/random_control/arbiter.aig"),
        ("sha256", "/data/wushangge/CULS_LiteCut/assets/inputs/paper_audit_905/OpenABC/sha256_orig.aig"),
        ("square", "/data/wushangge/CULS_LiteCut/assets/inputs/rlo_benchmark/EPFL/arithmetic/square.aig"),
        ("multiplier", "/data/wushangge/CULS_LiteCut/assets/inputs/rlo_benchmark/EPFL/arithmetic/multiplier.aig"),
        ("log2", "/data/wushangge/CULS_LiteCut/assets/inputs/rlo_benchmark/EPFL/arithmetic/log2.aig"),
        ("mem_ctrl", "/data/wushangge/CULS_LiteCut/assets/inputs/rlo_benchmark/EPFL/random_control/mem_ctrl.aig"),
        ("tinyRocket", "/data/wushangge/CULS_LiteCut/assets/inputs/paper_audit_905/OpenABC/tinyRocket_orig.aig"),
        ("picosoc", "/data/wushangge/CULS_LiteCut/assets/inputs/paper_audit_905/OpenABC/picosoc_orig.aig"),
        ("jpeg", "/data/wushangge/CULS_LiteCut/assets/inputs/paper_audit_905/OpenABC/jpeg_orig.aig"),
    ]
    scaling_rows = []
    for cname, aig in scale_panel:
        topo = parse_aig_topology(Path(aig))
        rg = run_gpuls(args.gpuls, Path(aig), work_dir / "scale" / f"{cname}_gpu.aig", V4_FLAGS)
        row = {"circuit": cname, "ands": topo["n_ands"], "depth": topo["depth"], "gpu_grad_ms": rg["grad_ms"], "gpu_total_ms": rg["opt_core_ms"]}
        for nt in [1, 4, 8, 16]:
            rc = run_gpuls(args.gpuls, Path(aig), work_dir / "scale" / f"{cname}_cpu{nt}.aig", f"{V4_FLAGS} --cpu-grad",
                           env_extra={"OMP_NUM_THREADS": str(nt), "OMP_PROC_BIND": "close", "OMP_PLACES": "cores"})
            row[f"cpu{nt}_grad_ms"] = rc["grad_ms"]
            row[f"sp_vs_cpu{nt}"] = rc["grad_ms"] / max(rg["grad_ms"], 1e-3)
        scaling_rows.append(row)
        print(f"[step60] Scale {cname:12s} (AND={topo['n_ands']:6d}): GPU={row['gpu_grad_ms']:6.1f}ms | CPU1={row['cpu1_grad_ms']:7.1f}ms ({row['sp_vs_cpu1']:5.2f}x) | CPU16={row['cpu16_grad_ms']:7.1f}ms ({row['sp_vs_cpu16']:5.2f}x)", flush=True)

    # ---- Pillar 2: Same-Binary 5x Repeatability Variance Study (10 circuits) ----
    rep_panel = scale_panel[:10]
    rep_rows = []
    rep_map_jobs = []
    rep_meta = {}
    for cname, aig in rep_panel:
        for mode, extra in [("fast", ""), ("det", "--deterministic")]:
            for rep_i in range(5):
                tag = f"rep_{mode}_{rep_i}"
                out_aig = work_dir / "rep" / f"{cname}_{tag}.aig"
                r = run_gpuls(args.gpuls, Path(aig), out_aig, f"{V4_FLAGS} {extra}".strip())
                rep_meta[(cname, mode, rep_i)] = r
                rep_map_jobs.append((f"{mode}_{rep_i}", cname, str(out_aig), aig, "", str(work_dir / "rep_map" / f"{cname}_{tag}")))
    # Map repeatability outputs on ASAP7 (using step47 helper)
    from scripts.step47_codex_unified_eval import _run_abc_timed_in_session
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for f in as_completed([ex.submit(_run_abc_timed_in_session, j) for j in rep_map_jobs]):
            tag, cname, mres = f.result()
            mode, rep_s = tag.split("_")
            rep_meta[(cname, mode, int(rep_s))].update({"delay_ps": mres.get("delay_ps"), "area": mres.get("area"), "cec": mres.get("cec")})
    for cname, _ in rep_panel:
        for mode in ["fast", "det"]:
            ds = [rep_meta[(cname, mode, i)]["delay_ps"] for i in range(5)]
            shas = len({rep_meta[(cname, mode, i)]["sha"] for i in range(5)})
            mean_d = statistics.mean(ds)
            std_d = statistics.stdev(ds) if len(set(ds)) > 1 else 0.0
            rep_rows.append({
                "circuit": cname, "mode": mode, "unique_shas": shas,
                "delay_mean_ps": mean_d, "delay_cv_pct": (std_d / mean_d * 100.0) if mean_d > 0 else 0.0,
                "delay_min_ps": min(ds), "delay_max_ps": max(ds),
            })
    print("[step60] Pillar 2 (5x repeatability) done.", flush=True)

    # ---- Pillar 3: Cross-Library Nangate45 Verification (Fixed Params, Zero Retuning!) ----
    allowed = {json.loads(l)["cid"] for l in JOB66881_V4_JSONL.open()}
    v3_rows = {r["cid"]: r for r in (json.loads(l) for l in JOB66750_JSONL.open()) if r["cid"] in allowed}
    n45_circuits = []
    for cid in sorted(v3_rows.keys()):
        s = v3_rows[cid]["suite"]
        if s in ("ACE", "OpenABC", "iwls2022", "iwls2024"):
            n45_circuits.append(("STD4", cid, v3_rows[cid]["aig"]))
        elif s == "EPFL":
            n45_circuits.append(("EPFL", cid, v3_rows[cid]["aig"]))
    for p in sorted(MCNC_DIR.glob("*.aig")):
        n45_circuits.append(("MCNC38", f"MCNC/{p.stem}", str(p)))

    gpu_methods = [
        ("stageA_fixed", STAGE_A_FLAGS),
        ("v4_no_fo_grad", f"{V4_FLAGS} --no-fo-grad"),
        ("v4_single_slope", f"-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 --grad-lam-area 1.0 --fo-low-weight 1.0 --rebuild-top-k 3 --rebuild-top-k-mode fallback -v 1"),
        ("v4_full", V4_FLAGS),
    ]
    n45_res: dict[str, dict[str, dict]] = {m: {} for m in ["orig_map", "abc_resyn2"] + [x[0] for x in gpu_methods]}
    n45_jobs = []
    for grp, cid, aig in n45_circuits:
        safe = cid.replace("/", "__")
        n45_jobs.append(("orig_map", cid, aig, aig, "", str(work_dir / "n45" / "orig_map" / safe)))
        n45_jobs.append(("abc_resyn2", cid, aig, aig, f"strash; {RESYN2_EXPANDED}", str(work_dir / "n45" / "abc_resyn2" / safe)))
    for mtag, flags in gpu_methods:
        t0 = time.perf_counter()
        for grp, cid, aig in n45_circuits:
            safe = cid.replace("/", "__")
            out_aig = work_dir / "n45_aig" / mtag / f"{safe}.aig"
            r = run_gpuls(args.gpuls, Path(aig), out_aig, flags)
            n45_res[mtag][cid] = r
            if r["status"] == "OK":
                n45_jobs.append((mtag, cid, str(out_aig), aig, "", str(work_dir / "n45" / mtag / safe)))
        print(f"[step60] Nangate45 GPU {mtag} ({len(n45_circuits)} circuits) done in {time.perf_counter() - t0:.1f}s", flush=True)

    print(f"[step60] Running {len(n45_jobs)} parallel Nangate45 map + post-map CEC jobs...", flush=True)
    t_m = time.perf_counter()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for f in as_completed([ex.submit(_run_abc_nangate, j) for j in n45_jobs]):
            mtag, cid, mres = f.result()
            if mtag in ("orig_map", "abc_resyn2"):
                n45_res[mtag][cid] = mres
            else:
                n45_res[mtag][cid].update(mres)
            done += 1
            if done % 200 == 0 or done == len(n45_jobs):
                print(f"[step60] Nangate45 map+CEC: {done}/{len(n45_jobs)} ({time.perf_counter() - t_m:.1f}s)", flush=True)

    # Summarize all 3 pillars
    md = [
        "# Step 60: Stage B v5 Phase 3 — CPU/GPU Scaling, 5x Repeatability & Nangate45 Cross-Library Report",
        "",
        "## 1. Same-Algorithm OpenMP CPU vs GPU Scaling (Pure `gradLoop` Time)",
        "",
        "| Circuit | ANDs | Depth | GPU `grad_ms` | CPU-1 `ms` (`sp`) | CPU-4 `ms` (`sp`) | CPU-8 `ms` (`sp`) | CPU-16 `ms` (`sp`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in scaling_rows:
        md.append(
            f"| `{r['circuit']}` | {r['ands']} | {r['depth']} | `{r['gpu_grad_ms']:.1f}` | "
            f"`{r['cpu1_grad_ms']:.1f}` (`{r['sp_vs_cpu1']:.2f}x`) | `{r['cpu4_grad_ms']:.1f}` (`{r['sp_vs_cpu4']:.2f}x`) | "
            f"`{r['cpu8_grad_ms']:.1f}` (`{r['sp_vs_cpu8']:.2f}x`) | `{r['cpu16_grad_ms']:.1f}` (`{r['sp_vs_cpu16']:.2f}x`) |"
        )

    md += [
        "",
        "## 2. Same-Binary 5x Repeatability Variance (ASAP7 Mapped Delay)",
        "",
        "| Circuit | Mode | Unique SHAs / 5 | Delay Mean (ps) | CV (%) | Min / Max (ps) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in rep_rows:
        md.append(
            f"| `{r['circuit']}` | `{r['mode']}` | `{r['unique_shas']}/5` | `{r['delay_mean_ps']:.2f}` | `{r['delay_cv_pct']:.3f}%` | `{r['delay_min_ps']:.1f} / {r['delay_max_ps']:.1f}` |"
        )

    md += [
        "",
        "## 3. Cross-Library Verification on Open-Source `Nangate45` (Fixed `v4_knee_lam1`, Zero Retuning)",
        "",
        "| Suite | N | Method | CEC | Delay GM | Area GM | ADP GM | vs `v4_no_fo_grad` D (`p`) | vs `stageA_fixed` D (`p`) |",
        "|---|---:|---|---:|---:|---:|---:|---|---|",
    ]
    n45_summary = {}
    for grp_name in ["ALL_N45", "STD4", "EPFL", "MCNC38"]:
        cids = [cid for g, cid, _ in n45_circuits if grp_name == "ALL_N45" or g == grp_name]
        # Keep valid common subset
        m_order = ["abc_resyn2", "stageA_fixed", "v4_no_fo_grad", "v4_single_slope", "v4_full"]
        valid = [c for c in cids if n45_res["orig_map"].get(c, {}).get("status") == "OK" and all(n45_res[m].get(c, {}).get("cec") == "PASS" for m in m_order)]
        n45_summary[grp_name] = {"n": len(valid), "methods": {}}
        d_map = {m: [n45_res[m][c]["delay_ps"] / n45_res["orig_map"][c]["delay_ps"] for c in valid] for m in m_order}
        a_map = {m: [n45_res[m][c]["area"] / n45_res["orig_map"][c]["area"] for c in valid] for m in m_order}
        for m in m_order:
            dr, ar = d_map[m], a_map[m]
            adpr = [x * y for x, y in zip(dr, ar)]
            st = {
                "delay_gm_pct": (_gm(dr) - 1.0) * 100.0,
                "area_gm_pct": (_gm(ar) - 1.0) * 100.0,
                "adp_gm_pct": (_gm(adpr) - 1.0) * 100.0,
            }
            n45_summary[grp_name]["methods"][m] = st
            pnf = pair_stats(dr, d_map["v4_no_fo_grad"]) if m == "v4_full" else None
            psa = pair_stats(dr, d_map["stageA_fixed"]) if m == "v4_full" else None
            nf_s = f"`{pnf['rel_gm_pct']:+.2f}%` (`{pnf['W']}/{pnf['L']}/{pnf['T']}`, `p={pnf['p']:.2e}`)" if pnf else "-"
            sa_s = f"`{psa['rel_gm_pct']:+.2f}%` (`{psa['W']}/{psa['L']}/{psa['T']}`, `p={psa['p']:.2e}`)" if psa else "-"
            md.append(
                f"| `{grp_name}` | {len(valid)} | `{m}` | `{len(valid)}/{len(cids)}` | "
                f"`{st['delay_gm_pct']:+.2f}%` | `{st['area_gm_pct']:+.2f}%` | `{st['adp_gm_pct']:+.2f}%` | {nf_s} | {sa_s} |"
            )

    (out_dir / "step60_phase3_summary.json").write_text(json.dumps({"scaling": scaling_rows, "repeatability": rep_rows, "nangate45": n45_summary}, indent=2))
    (out_dir / "step60_phase3_report.md").write_text("\n".join(md) + "\n")
    print("[step60] DONE! Report at", out_dir / "step60_phase3_report.md", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
