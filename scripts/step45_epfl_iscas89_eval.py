#!/usr/bin/env python3
"""Step 45: Evaluate locked Stage B (stageb-v2-final-paper) on EPFL (20) + ISCAS89 (34).

- EPFL: 20 combinational .aig (10 arithmetic + 10 random_control) from rlo_benchmark/EPFL/
- ISCAS89: 34 .bench from rlo_benchmark/iscas89/bench/ converted to combinational AIGs via
  ABC `read_bench X.bench; comb; strash; write_aiger X.aig` (standard combinational synthesis protocol)
- Unified fair methodology (P1-E2): ASAP7 `map; topo; stime -p; strash; write_aiger` in ONE session,
  followed by strict `cec -n` against the combinational input AIG.
- Methods: orig_map, abc_resyn2, abc_dch, abc_resyn2_dch,
           stageA_fixed, stageB_full, stageB_no_fo, stageB_no_gini, stageB_full_dch.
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

from scipy.stats import wilcoxon

from global_timing.evaluation import cec_passed, parse_timing
from scripts.step4_fanout_pilot import ABC_EVAL, LIB_ASAP7
from scripts.step19_stageb_foinc_panel import _run_gpuls_diag

RLO_ROOT = Path("/data/wushangge/CULS_LiteCut/assets/inputs/rlo_benchmark")
RESYN2_EXPANDED = "balance; rewrite; refactor; balance; rewrite; rewrite -z; balance; refactor -z; rewrite -z; balance"

STAGE_A_FLAGS = "-r 3 --adp-w 2.0 --kappa 2.0 --fo-cap 0 -v 1"
STAGE_B_FULL_FLAGS = "-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 -v 1"
STAGE_B_NO_FO_FLAGS = "-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 --no-fo-grad -v 1"
STAGE_B_NO_GINI_FLAGS = "-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.0 --fo-inc-lam 0.0 -v 1"


def _gm(xs: list[float]) -> float:
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def _wilcoxon_p(a: list[float], b: list[float]) -> float:
    diffs = [x - y for x, y in zip(a, b) if abs(x - y) > 1e-12]
    if len(diffs) < 1:
        return 1.0
    return float(wilcoxon(a, b, alternative="two-sided").pvalue)


def _run_abc_in_session(item: tuple[str, str, str, str, str, str]) -> tuple[str, str, dict]:
    tag, cid, in_aig_str, orig_aig_str, flow, w_str = item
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
            return tag, cid, {"status": "ERROR", "cec": "ERROR", "wall_s": wall_s, "error": out[-300:]}
        parsed = parse_timing(out)
        if not parsed.get("delay_ps") or not parsed.get("area"):
            return tag, cid, {"status": "PARSE_ERR", "cec": "ERROR", "wall_s": wall_s, "error": out[-300:]}
        if tag == "orig_map":
            return tag, cid, {"status": "PASS", "cec": "PASS", "wall_s": wall_s, "core_s": wall_s, **parsed}
        p_cec = subprocess.run(
            [str(ABC_EVAL), "-c", f"cec -n {orig_aig_str} {post_aig}"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600,
        )
        if not cec_passed(p_cec.stdout or ""):
            return tag, cid, {"status": "FAIL", "cec": "FAIL", "wall_s": wall_s, "error": (p_cec.stdout or "")[-300:]}
        return tag, cid, {"status": "PASS", "cec": "PASS", "wall_s": wall_s, "core_s": wall_s, **parsed}
    except subprocess.TimeoutExpired:
        return tag, cid, {"status": "TIMEOUT", "cec": "TIMEOUT", "wall_s": 600.0}
    except Exception as exc:
        return tag, cid, {"status": "ERROR", "cec": "ERROR", "error": f"{type(exc).__name__}: {exc}"}
    finally:
        shutil.rmtree(w, ignore_errors=True)


def prepare_circuits(conv_dir: Path) -> list[dict]:
    """Collect 20 EPFL .aig and convert 34 ISCAS89 .bench -> combinational .aig."""
    conv_dir.mkdir(parents=True, exist_ok=True)
    circuits = []

    # 1) EPFL (20 combinational .aig)
    for sub in ["arithmetic", "random_control"]:
        for p in sorted((RLO_ROOT / "EPFL" / sub).glob("*.aig")):
            hdr = p.open("rb").readline().decode("ascii", errors="ignore").split()
            ands = int(hdr[5]) if len(hdr) >= 6 else 0
            circuits.append({
                "cid": f"EPFL/{sub}/{p.stem}",
                "suite": "EPFL",
                "subsuite": f"EPFL_{sub}",
                "name": p.stem,
                "aig": str(p),
                "ands": ands,
            })

    # 2) ISCAS89 (34 .bench -> comb; strash -> .aig)
    for bp in sorted((RLO_ROOT / "iscas89" / "bench").glob("*.bench")):
        out_aig = conv_dir / f"{bp.stem}.aig"
        p = subprocess.run(
            [str(ABC_EVAL), "-c", f"read_bench {bp}; comb; strash; write_aiger {out_aig}"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120,
        )
        if p.returncode != 0 or not out_aig.is_file():
            print(f"  WARN: failed to convert {bp.name}: {(p.stdout or '')[-200:]}", flush=True)
            continue
        hdr = out_aig.open("rb").readline().decode("ascii", errors="ignore").split()
        ands = int(hdr[5]) if len(hdr) >= 6 else 0
        if ands == 0:
            print(f"  WARN: {bp.name} has 0 AND nodes after comb; skipping", flush=True)
            continue
        circuits.append({
            "cid": f"iscas89/{bp.stem}",
            "suite": "iscas89",
            "subsuite": "iscas89",
            "name": bp.stem,
            "aig": str(out_aig),
            "ands": ands,
        })

    return circuits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--gpuls", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    run = args.run.resolve()
    gpuls_bin = args.gpuls.resolve()
    out_dir = run / "output"
    work_dir = out_dir / "work"
    conv_dir = out_dir / "iscas89_comb_aig"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    circuits = prepare_circuits(conv_dir)
    n_epfl = sum(1 for c in circuits if c["suite"] == "EPFL")
    n_iscas = sum(1 for c in circuits if c["suite"] == "iscas89")
    print(f"=== Step 45 EPFL ({n_epfl}) + ISCAS89 ({n_iscas}) = {len(circuits)} circuits ===", flush=True)

    abc_flows = [
        ("orig_map", ""),
        ("abc_resyn2", f"strash; {RESYN2_EXPANDED}"),
        ("abc_dch", "strash; dch"),
        ("abc_resyn2_dch", f"strash; {RESYN2_EXPANDED}; dch"),
    ]
    gpu_flows = [
        ("stageA_fixed", STAGE_A_FLAGS),
        ("stageB_full", STAGE_B_FULL_FLAGS),
        ("stageB_no_fo", STAGE_B_NO_FO_FLAGS),
        ("stageB_no_gini", STAGE_B_NO_GINI_FLAGS),
    ]

    eval_res: dict[tuple[str, str], dict] = {}
    ginfo: dict[tuple[str, str], dict] = {}

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = []
        for tag, flow in abc_flows:
            for c in circuits:
                cid = c["cid"]
                slug = cid.replace("/", "__")
                futs.append(pool.submit(_run_abc_in_session, (tag, cid, c["aig"], c["aig"], flow, str(work_dir / f"{tag}__{slug}"))))

        for tag, flags in gpu_flows:
            t_g0 = time.perf_counter()
            ok_n = 0
            for c in circuits:
                cid = c["cid"]
                slug = cid.replace("/", "__")
                cdir = work_dir / f"{tag}__{slug}"
                cdir.mkdir(parents=True, exist_ok=True)
                out_aig = cdir / "out.aig"
                gi = _run_gpuls_diag(gpuls_bin, Path(c["aig"]), out_aig, flags, timeout_s=600)
                ginfo[(tag, cid)] = gi
                if gi["status"] == "OK":
                    ok_n += 1
                    if tag == "stageB_full":
                        dch_dir = work_dir / f"stageB_full_dch__{slug}"
                        dch_dir.mkdir(parents=True, exist_ok=True)
                        dch_in = dch_dir / "in.aig"
                        shutil.copy2(out_aig, dch_in)
                        futs.append(pool.submit(
                            _run_abc_in_session,
                            ("stageB_full_dch", cid, str(dch_in), c["aig"], "strash; dch", str(dch_dir)),
                        ))
                    futs.append(pool.submit(_run_abc_in_session, (tag, cid, str(out_aig), c["aig"], "", str(cdir))))
                else:
                    eval_res[(tag, cid)] = {"status": gi["status"], "cec": "ERROR"}
                    if tag == "stageB_full":
                        eval_res[("stageB_full_dch", cid)] = {"status": gi["status"], "cec": "ERROR"}
            print(f"  [GPU {tag:15s}] {ok_n}/{len(circuits)} OK ({time.perf_counter()-t_g0:.1f}s)", flush=True)

        done = 0
        total = len(futs)
        for fut in as_completed(futs):
            tag, cid, res = fut.result()
            eval_res[(tag, cid)] = res
            done += 1
            if done % 100 == 0 or done == total:
                print(f"  [CPU eval] {done}/{total} finished ({time.perf_counter()-t0:.1f}s)", flush=True)

    shutil.rmtree(work_dir, ignore_errors=True)

    all_m = ["orig_map", "abc_resyn2", "abc_dch", "abc_resyn2_dch", "stageA_fixed", "stageB_full", "stageB_no_fo", "stageB_no_gini", "stageB_full_dch"]
    with (out_dir / "results.jsonl").open("w") as wf:
        for c in circuits:
            cid = c["cid"]
            rec = dict(c)
            for m in all_m:
                rec[m] = eval_res.get((m, cid), {})
                if (m, cid) in ginfo:
                    rec[f"{m}_gpu_core_s"] = ginfo[(m, cid)].get("rw4b_total_s", 0.0)
                    rec[f"{m}_gpu_wall_s"] = ginfo[(m, cid)].get("wall_s", 0.0)
                    rec[f"{m}_applied"] = ginfo[(m, cid)].get("applied", 0)
            wf.write(json.dumps(rec) + "\n")

    def _ok(m: str, cid: str) -> bool:
        r = eval_res.get((m, cid), {})
        return r.get("status") == "PASS" and r.get("cec") == "PASS" and bool(r.get("delay_ps")) and bool(r.get("area"))

    print("\n=== PASS COUNTS ===", flush=True)
    for m in all_m:
        cnt = sum(1 for c in circuits if _ok(m, c["cid"]))
        fails = [c["cid"] for c in circuits if not _ok(m, c["cid"])]
        print(f"  {m:16s}: {cnt:2d}/{len(circuits)}" + (f" | fails={fails}" if fails else ""), flush=True)

    def _summarize(label: str, sub: list[dict], req_methods: list[str]) -> dict:
        common = [c for c in sub if all(_ok(m, c["cid"]) for m in req_methods)]
        print(f"\n=== {label} (strict common N={len(common)}/{len(sub)}) ===", flush=True)
        out = {"n_common": len(common), "n_total": len(sub), "methods": {}}
        if not common:
            return out
        sa_dr = [eval_res[("stageA_fixed", c["cid"])]["delay_ps"] / eval_res[("orig_map", c["cid"])]["delay_ps"] for c in common]
        sa_adpr = [(eval_res[("stageA_fixed", c["cid"])]["delay_ps"] * eval_res[("stageA_fixed", c["cid"])]["area"]) /
                   (eval_res[("orig_map", c["cid"])]["delay_ps"] * eval_res[("orig_map", c["cid"])]["area"]) for c in common]
        for m in req_methods:
            if m == "orig_map":
                continue
            dr, ar, adpr = [], [], []
            w_o = w_a = l_a = t_a = 0
            core_s = wall_s = 0.0
            for idx, c in enumerate(common):
                cid = c["cid"]
                orig = eval_res[("orig_map", cid)]
                r = eval_res[(m, cid)]
                d_r = r["delay_ps"] / orig["delay_ps"]
                a_r = r["area"] / orig["area"]
                adp_r = d_r * a_r
                dr.append(d_r); ar.append(a_r); adpr.append(adp_r)
                if d_r < 1.0 - 1e-6: w_o += 1
                if d_r < sa_dr[idx] - 1e-6: w_a += 1
                elif d_r > sa_dr[idx] + 1e-6: l_a += 1
                else: t_a += 1
                if m in dict(gpu_flows):
                    core_s += ginfo[(m, cid)].get("rw4b_total_s", 0.0)
                    wall_s += ginfo[(m, cid)].get("wall_s", 0.0)
                elif m == "stageB_full_dch":
                    core_s += ginfo[("stageB_full", cid)].get("rw4b_total_s", 0.0) + r.get("wall_s", 0.0)
                    wall_s += ginfo[("stageB_full", cid)].get("wall_s", 0.0) + r.get("wall_s", 0.0)
                else:
                    core_s += r.get("wall_s", 0.0)
                    wall_s += r.get("wall_s", 0.0)
            p_d = _wilcoxon_p(dr, sa_dr) if m != "stageA_fixed" else 1.0
            p_adp = _wilcoxon_p(adpr, sa_adpr) if m != "stageA_fixed" else 1.0
            ms = {
                "d_gm_pct": (_gm(dr) - 1.0) * 100.0,
                "d_med_pct": (statistics.median(dr) - 1.0) * 100.0,
                "a_gm_pct": (_gm(ar) - 1.0) * 100.0,
                "adp_gm_pct": (_gm(adpr) - 1.0) * 100.0,
                "adp_med_pct": (statistics.median(adpr) - 1.0) * 100.0,
                "wins_orig": w_o,
                "vs_stageA_wlt": [w_a, l_a, t_a],
                "p_d_vs_A": p_d,
                "p_adp_vs_A": p_adp,
                "core_s": core_s,
                "wall_s": wall_s,
            }
            out["methods"][m] = ms
            print(
                f"  {m:16s} | D={ms['d_gm_pct']:+6.2f}% (med {ms['d_med_pct']:+6.2f}%) | A={ms['a_gm_pct']:+6.2f}% | "
                f"ADP={ms['adp_gm_pct']:+6.2f}% | w_orig={w_o:2d}/{len(common)} | vsA={w_a:2d}/{l_a:2d}/{t_a:2d} (p={p_d:.2e}) | "
                f"core={core_s:6.2f}s wall={wall_s:6.2f}s",
                flush=True,
            )
        return out

    summary = {
        "n_total": len(circuits),
        "tables": {
            "EPFL_ALL": _summarize("EPFL (ALL)", [c for c in circuits if c["suite"] == "EPFL"], all_m),
            "EPFL_ARITH": _summarize("EPFL Arithmetic", [c for c in circuits if c["subsuite"] == "EPFL_arithmetic"], all_m),
            "EPFL_CTRL": _summarize("EPFL Random/Control", [c for c in circuits if c["subsuite"] == "EPFL_random_control"], all_m),
            "ISCAS89": _summarize("ISCAS89 (comb)", [c for c in circuits if c["suite"] == "iscas89"], all_m),
            "COMBINED": _summarize("EPFL + ISCAS89", circuits, all_m),
        },
        "total_wall_s": time.perf_counter() - t0,
    }
    (out_dir / "epfl_iscas89_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nDONE step45_epfl_iscas89_eval (total_wall_s={summary['total_wall_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
