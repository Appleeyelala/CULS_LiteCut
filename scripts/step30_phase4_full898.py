#!/usr/bin/env python3
"""Phase 4 Full 898-Circuit Evaluation with Locked Fair Methodology:
- GPU methods (standard fast GPU mode, BOTH wall_s and core_s recorded):
    1) stageA_fixed          : rw4b -r 3 --adp-w 2.0 --kappa 2.0 --fo-cap 0 -v 1
    2) stageB_no_fo          : rw4b -r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 --no-fo-grad -v 1
    3) stageB_no_fo_fb       : stageB_no_fo + --stage-a-fallback
    4) stageB_no_fo_no_gini  : stageB_no_fo with --disc-lam 0.0
    5) stageB_with_fo        : rw4b -r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 -v 1
- Strong ABC baselines (P1-E2 fixed: in-session map + strash + write_aiger + cec -n on EXACT mapped netlist; 600s timeout):
    6) orig_map              : map; topo; stime -p
    7) abc_dch               : strash; dch; map; topo; stime -p
    8) abc_resyn2_dch        : strash; resyn2; dch; map; topo; stime -p
    9) stageB_no_fo_dch      : stageB_no_fo output -> strash; dch; map; topo; stime -p (orthogonality proof)
- Statistics:
    * STRICT COMMON SUBSET (intersection where ALL methods cec=PASS)
    * GM, Median, Win/Loss/Tie vs orig and vs stageA_fixed, two-sided Wilcoxon signed-rank p-value
    * M7 Proxy Consistency: Spearman rank correlation & sign-agreement rate of proxy ratio vs real stime ratio
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from global_timing.evaluation import cec_passed, parse_timing
from scripts.step4_fanout_pilot import ABC_EVAL, LIB_ASAP7
from scripts.step5_longchain_panel import DS_ROOT
from scripts.step8_gpu_struct_full905 import STEP4_FULL905_SUMMARY
from scripts.step19_stageb_foinc_panel import _eval_aig_task, _run_gpuls_diag

GPU_METHODS = [
    ("stageA_fixed", "-r 3 --adp-w 2.0 --kappa 2.0 --fo-cap 0 -v 1"),
    ("stageB_no_fo", "-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 --no-fo-grad -v 1"),
    ("stageB_no_fo_fb", "-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 --no-fo-grad --stage-a-fallback -v 1"),
    ("stageB_no_fo_no_gini", "-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.0 --fo-inc-lam 0.0 --no-fo-grad -v 1"),
    ("stageB_with_fo", "-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 -v 1"),
]

ABC_METHODS = [
    ("orig_map", ""),
    ("abc_dch", "strash; dch"),
    ("abc_resyn2_dch", "strash; resyn2; dch"),
]


def _gm(xs: list[float]) -> float:
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def _spearman(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 3:
        return float("nan")
    def _ranks(vals: list[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: vals[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    den = math.sqrt(sum((rx[i] - mx) ** 2 for i in range(n)) * sum((ry[i] - my) ** 2 for i in range(n)))
    return num / den if den > 0 else float("nan")


def _wilcoxon_p(ratios_a: list[float], ratios_b: list[float]) -> float:
    """Two-sided Wilcoxon signed-rank p-value (normal approximation with tie correction) on log(a) - log(b)."""
    diffs = [math.log(a) - math.log(b) for a, b in zip(ratios_a, ratios_b) if abs(a - b) > 1e-12]
    n = len(diffs)
    if n < 10:
        return float("nan")
    abs_d = [abs(d) for d in diffs]
    order = sorted(range(n), key=lambda i: abs_d[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs_d[order[j + 1]] == abs_d[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    w_pos = sum(ranks[i] for i in range(n) if diffs[i] > 0)
    w_neg = sum(ranks[i] for i in range(n) if diffs[i] < 0)
    w = min(w_pos, w_neg)
    mu = n * (n + 1) / 4.0
    sigma = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    z = (w - mu) / sigma if sigma > 0 else 0.0
    return math.erfc(abs(z) / math.sqrt(2.0))


def _run_abc_in_session_task(item: tuple[str, str, str, str, str, str]) -> tuple[str, str, dict]:
    """P1-E2 fixed: run flow + map + stime -p + strash + write_aiger in ONE session,
    then cec -n against orig_aig on that EXACT mapped netlist!
    """
    tag, rel, in_aig_str, orig_aig_str, flow, w_str = item
    w = Path(w_str)
    w.mkdir(parents=True, exist_ok=True)
    post_aig = w / "post_map.aig"
    try:
        env = dict(os.environ, CULS_GLOBAL_TIMING_REPORT="1")
        flow_part = f"{flow}; " if flow else ""
        cmd = (
            f"read_lib {LIB_ASAP7}; read_aiger {in_aig_str}; {flow_part}"
            f"map; topo; stime -p; strash; write_aiger {post_aig}"
        )
        t0 = time.perf_counter()
        p_map = subprocess.run(
            [str(ABC_EVAL), "-c", cmd],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600, env=env,
        )
        wall_s = time.perf_counter() - t0
        out = p_map.stdout or ""
        if p_map.returncode != 0 or not post_aig.is_file():
            return tag, rel, {"status": "ERROR", "cec": "ERROR", "wall_s": wall_s, "error": out[-300:]}
        parsed = parse_timing(out)
        if tag == "orig_map":
            return tag, rel, {"status": "PASS", "cec": "PASS", "wall_s": wall_s, "core_s": wall_s, **parsed}
        p_cec = subprocess.run(
            [str(ABC_EVAL), "-c", f"cec -n {orig_aig_str} {post_aig}"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600,
        )
        if not cec_passed(p_cec.stdout or ""):
            return tag, rel, {"status": "FAIL", "cec": "FAIL", "wall_s": wall_s, "error": (p_cec.stdout or "")[-300:]}
        return tag, rel, {"status": "PASS", "cec": "PASS", "wall_s": wall_s, "core_s": wall_s, **parsed}
    except subprocess.TimeoutExpired:
        return tag, rel, {"status": "TIMEOUT", "cec": "TIMEOUT", "wall_s": 600.0}
    except Exception as exc:
        return tag, rel, {"status": "ERROR", "cec": "ERROR", "error": f"{type(exc).__name__}: {exc}"}
    finally:
        shutil.rmtree(w, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--gpuls", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    run = args.run.resolve()
    gpuls_bin = args.gpuls.resolve()
    out_dir = run / "output"
    work = out_dir / "work"
    work.mkdir(parents=True, exist_ok=True)

    step4_data = json.loads(STEP4_FULL905_SUMMARY.read_text())["circuits"]
    circuits = sorted(c["relative_path"] for c in step4_data if c.get("mapping", {}).get("orig", {}).get("delay_ps"))
    print(f"=== Phase 4 Full Evaluation: N={len(circuits)} circuits ===", flush=True)

    eval_res: dict[tuple[str, str], dict] = {}
    ginfo: dict[tuple[str, str], dict] = {}
    t_all0 = time.perf_counter()

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = []
        for tag, flow in ABC_METHODS:
            for rel in circuits:
                slug = rel.replace("/", "__").removesuffix(".aig")
                orig_p = str(DS_ROOT / rel)
                futs.append(pool.submit(_run_abc_in_session_task, (tag, rel, orig_p, orig_p, flow, str(work / f"{tag}__{slug}"))))
        print(f"Dispatched {len(futs)} ABC baseline tasks to {args.workers} CPU workers.", flush=True)

        for tag, flags in GPU_METHODS:
            t_g0 = time.perf_counter()
            ok_cnt = 0
            for idx, rel in enumerate(circuits, 1):
                slug = rel.replace("/", "__").removesuffix(".aig")
                cdir = work / f"{tag}__{slug}"
                cdir.mkdir(parents=True, exist_ok=True)
                out_aig = cdir / "out.aig"
                gi = _run_gpuls_diag(gpuls_bin, DS_ROOT / rel, out_aig, flags, timeout_s=600)
                ginfo[(tag, rel)] = gi
                if gi["status"] == "OK":
                    ok_cnt += 1
                    # For stageB_no_fo, also keep a copy for orthogonality test stageB_no_fo_dch!
                    if tag == "stageB_no_fo":
                        dch_dir = work / f"stageB_no_fo_dch__{slug}"
                        dch_dir.mkdir(parents=True, exist_ok=True)
                        dch_in = dch_dir / "in.aig"
                        shutil.copy2(out_aig, dch_in)
                        futs.append(pool.submit(
                            _run_abc_in_session_task,
                            ("stageB_no_fo_dch", rel, str(dch_in), str(DS_ROOT / rel), "strash; dch", str(dch_dir)),
                        ))
                    futs.append(pool.submit(_eval_aig_task, (tag, rel, str(out_aig), str(cdir))))
                else:
                    eval_res[(tag, rel)] = {"status": gi["status"], "cec": "ERROR"}
                    if tag == "stageB_no_fo":
                        eval_res[("stageB_no_fo_dch", rel)] = {"status": gi["status"], "cec": "ERROR"}
                if idx % 100 == 0 or idx == len(circuits):
                    print(f"  [GPU {tag}] {idx}/{len(circuits)} done (ok={ok_cnt}, elapsed={time.perf_counter()-t_g0:.1f}s)", flush=True)

        done_cnt = 0
        total_futs = len(futs)
        for fut in as_completed(futs):
            tag, rel, res = fut.result()
            eval_res[(tag, rel)] = res
            done_cnt += 1
            if done_cnt % 250 == 0 or done_cnt == total_futs:
                print(f"  [CPU eval] {done_cnt}/{total_futs} finished (total elapsed={time.perf_counter()-t_all0:.1f}s)", flush=True)

    all_methods = [
        "orig_map", "abc_dch", "abc_resyn2_dch",
        "stageA_fixed", "stageB_no_fo", "stageB_no_fo_fb",
        "stageB_no_fo_no_gini", "stageB_with_fo", "stageB_no_fo_dch",
    ]
    with (out_dir / "results.jsonl").open("w") as wf:
        for rel in circuits:
            row = {"relative_path": rel, "suite": rel.split("/")[0]}
            for m in all_methods:
                row[m] = eval_res.get((m, rel), {})
                if (m, rel) in ginfo:
                    gi = ginfo[(m, rel)]
                    row[f"{m}_gpu_core_s"] = gi.get("rw4b_total_s", 0.0)
                    row[f"{m}_gpu_wall_s"] = gi.get("wall_s", 0.0)
                    row[f"{m}_applied"] = gi.get("applied", 0)
                    if m == "stageB_no_fo" and gi.get("rounds"):
                        pr = 1.0
                        for rd in gi["rounds"]:
                            if rd["D0"] > 0 and rd["applied"] > 0:
                                pr *= rd["discD"] / rd["D0"]
                        row["stageB_no_fo_proxy_ratio"] = pr
            wf.write(json.dumps(row) + "\n")

    # Strict common subset (all methods cec=PASS)
    def _is_ok(m: str, rel: str) -> bool:
        r = eval_res.get((m, rel), {})
        return r.get("cec") == "PASS" and bool(r.get("delay_ps")) and bool(r.get("area"))

    core_methods = [m for m in all_methods if m != "orig_map"]
    common_all = [rel for rel in circuits if all(_is_ok(m, rel) for m in all_methods)]
    common_gpu = [rel for rel in circuits if _is_ok("orig_map", rel) and all(_is_ok(m, rel) for m, _ in GPU_METHODS)]

    print(f"\n=== PASS COUNTS (N={len(circuits)}) ===", flush=True)
    for m in all_methods:
        ok_n = sum(1 for rel in circuits if _is_ok(m, rel))
        to_n = sum(1 for rel in circuits if eval_res.get((m, rel), {}).get("status") == "TIMEOUT")
        print(f"  {m:22s} | PASS={ok_n:3d}/{len(circuits)} | TIMEOUT={to_n}", flush=True)

    summary = {"n_total": len(circuits), "n_common_all": len(common_all), "n_common_gpu": len(common_gpu), "tables": {}}

    def _print_table(title: str, rels: list[str], mlist: list[str]) -> dict:
        print(f"\n=== {title} (STRICT COMMON SUBSET N={len(rels)}) ===", flush=True)
        sa_d = [eval_res[("stageA_fixed", rel)]["delay_ps"] / eval_res[("orig_map", rel)]["delay_ps"] for rel in rels]
        sa_adp = [(eval_res[("stageA_fixed", rel)]["delay_ps"] * eval_res[("stageA_fixed", rel)]["area"]) /
                  (eval_res[("orig_map", rel)]["delay_ps"] * eval_res[("orig_map", rel)]["area"]) for rel in rels]
        t_out = {}
        for m in mlist:
            dr = [eval_res[(m, rel)]["delay_ps"] / eval_res[("orig_map", rel)]["delay_ps"] for rel in rels]
            ar = [eval_res[(m, rel)]["area"] / eval_res[("orig_map", rel)]["area"] for rel in rels]
            adpr = [d * a for d, a in zip(dr, ar)]
            w_o = sum(1 for d in dr if d < 1.0 - 1e-6)
            w_a = sum(1 for d, da in zip(dr, sa_d) if d < da - 1e-6)
            l_a = sum(1 for d, da in zip(dr, sa_d) if d > da + 1e-6)
            t_a = len(rels) - w_a - l_a
            p_d = _wilcoxon_p(dr, sa_d) if m != "stageA_fixed" else 1.0
            p_adp = _wilcoxon_p(adpr, sa_adp) if m != "stageA_fixed" else 1.0
            if m in dict(GPU_METHODS):
                core_s = sum(ginfo[(m, rel)].get("rw4b_total_s", 0.0) for rel in rels)
                wall_s = sum(ginfo[(m, rel)].get("wall_s", 0.0) for rel in rels)
            elif m == "stageB_no_fo_dch":
                core_s = sum(ginfo[("stageB_no_fo", rel)].get("rw4b_total_s", 0.0) + eval_res[(m, rel)].get("wall_s", 0.0) for rel in rels)
                wall_s = sum(ginfo[("stageB_no_fo", rel)].get("wall_s", 0.0) + eval_res[(m, rel)].get("wall_s", 0.0) for rel in rels)
            else:
                core_s = sum(eval_res[(m, rel)].get("core_s", 0.0) for rel in rels)
                wall_s = sum(eval_res[(m, rel)].get("wall_s", 0.0) for rel in rels)
            dgm, agm, adpgm = _gm(dr), _gm(ar), _gm(adpr)
            dmed, adpmed = statistics.median(dr), statistics.median(adpr)
            t_out[m] = {
                "delay_gm": dgm, "delay_med": dmed, "area_gm": agm, "adp_gm": adpgm, "adp_med": adpmed,
                "wins_orig": w_o, "vs_stageA_wlt": [w_a, l_a, t_a],
                "wilcoxon_p_delay_vs_A": p_d, "wilcoxon_p_adp_vs_A": p_adp,
                "core_s": core_s, "wall_s": wall_s,
            }
            print(
                f"  {m:22s} | D_gm={(dgm-1)*100:+6.2f}% (med {(dmed-1)*100:+6.2f}%) | A={(agm-1)*100:+6.2f}% | "
                f"ADP_gm={(adpgm-1)*100:+6.2f}% | vsA W/L/T={w_a:3d}/{l_a:3d}/{t_a:2d} (p={p_d:.2e}) | "
                f"core={core_s:6.1f}s wall={wall_s:6.1f}s",
                flush=True,
            )
        return t_out

    summary["tables"]["ALL_COMMON"] = _print_table("FULL 5-SUITE ALL METHODS", common_all, core_methods)
    by_suite = defaultdict(list)
    for rel in common_all:
        by_suite[rel.split("/")[0]].append(rel)
    for sname, srels in sorted(by_suite.items()):
        summary["tables"][f"SUITE_{sname}"] = _print_table(f"SUITE {sname}", srels, core_methods)

    # M7 Proxy consistency for stageB_no_fo
    px, rx = [], []
    for rel in common_gpu:
        gi = ginfo[("stageB_no_fo", rel)]
        if not gi.get("rounds"):
            continue
        pr = 1.0
        for rd in gi["rounds"]:
            if rd["D0"] > 0 and rd["applied"] > 0:
                pr *= rd["discD"] / rd["D0"]
        rr = eval_res[("stageB_no_fo", rel)]["delay_ps"] / eval_res[("orig_map", rel)]["delay_ps"]
        px.append(pr); rx.append(rr)
    rho = _spearman(px, rx)
    sign_agree = sum(1 for p, r in zip(px, rx) if (p < 1.0 - 1e-6) == (r < 1.0 - 1e-6)) / max(1, len(px))
    summary["proxy_consistency"] = {"n": len(px), "spearman_rho": rho, "sign_agreement": sign_agree}
    print(f"\n=== M7 PROXY CONSISTENCY (stageB_no_fo, N={len(px)}) ===", flush=True)
    print(f"  Spearman rho = {rho:.4f} | Sign agreement = {sign_agree*100:.2f}%", flush=True)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\nDONE step30_phase4_full898", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
