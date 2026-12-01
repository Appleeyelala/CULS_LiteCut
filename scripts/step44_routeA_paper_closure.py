#!/usr/bin/env python3
"""Route A Final Paper Closure Evaluation:
Part A: Phase 4 Complement on the exact 890 common subset + hyp tolerance check:
  1) abc_resyn2_dch  : expanded resyn2 (`b; rw; rf; b; rw; rwz; b; rfz; rwz; b; dch`) in-session map + cec -n
  2) stageB_full_dch : Stage B Full (w/ Path 2) -> in-session `strash; dch; map; topo; stime -p; strash; write_aiger` + cec -n
  3) hyp check       : ACE/hyp.aig & OpenABC/hyp_orig.aig under stageB_no_fo & stageB_no_fo_no_gini (relative tolerance check)

Part B: Final One-Shot 24-Circuit Blind Test (panel.json) on the locked post-fix binary (P1-E2 in-session map + cec -n):
  - orig_map, abc_resyn2, abc_dch, abc_resyn2_dch,
  - stageA_fixed, stageB_full (w/ Path 2), stageB_no_fo (w/o Path 2), stageB_no_gini (w/o Gini), stageB_full_dch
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
from scripts.step5_longchain_panel import DS_ROOT
from scripts.step19_stageb_foinc_panel import _run_gpuls_diag

STEP42_RESULTS = Path(
    "/data/wushangge/CULS_LiteCut/runs/"
    "20261130T074357Z-step42-phase4-full898-2057ef2f/output/results.jsonl"
)
BLIND_PANEL_JSON = Path(
    "/data/wushangge/CULS_LiteCut/runs/"
    "20261119T070904Z-paper-split24-399b690c/output/data/panel.json"
)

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
    """P1-E2 fixed: flow + map + topo + stime -p + strash + write_aiger in ONE session,
    then cec -n against orig_aig on that exact mapped netlist.
    """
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


def load_common_890() -> dict[str, dict]:
    work_methods = [
        "abc_dch", "stageA_fixed", "stageB_with_fo",
        "stageB_no_fo_no_gini", "stageB_no_fo", "stageB_no_fo_fb",
        "stageB_no_fo_dch",
    ]
    def _ok(d):
        return isinstance(d, dict) and d.get("status") == "PASS" and d.get("cec") == "PASS" and d.get("delay_ps") and d.get("area")

    out = {}
    with STEP42_RESULTS.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if _ok(r.get("orig_map")) and all(_ok(r.get(m)) for m in work_methods):
                out[r["relative_path"]] = r
    return dict(sorted(out.items()))


def run_hyp_check(gpuls_bin: Path, work_dir: Path) -> dict:
    print("=== Part A.0: Verifying hyp relative tolerance fix ===", flush=True)
    hdir = work_dir / "hyp_check"
    hdir.mkdir(parents=True, exist_ok=True)
    res = {}
    for rel in ["ACE/hyp.aig", "OpenABC/hyp_orig.aig"]:
        for mname, flags in [("stageB_no_fo", STAGE_B_NO_FO_FLAGS), ("stageB_no_fo_no_gini", STAGE_B_NO_FO_FLAGS.replace("--disc-lam 0.30", "--disc-lam 0.0"))]:
            slug = f"{mname}__{rel.replace('/', '_').removesuffix('.aig')}"
            out_aig = hdir / f"{slug}.aig"
            gi = _run_gpuls_diag(gpuls_bin, DS_ROOT / rel, out_aig, flags, timeout_s=300)
            cec_ok = False
            if gi["status"] == "OK":
                p_cec = subprocess.run(
                    [str(ABC_EVAL), "-c", f"cec -n {DS_ROOT / rel} {out_aig}"],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300,
                )
                cec_ok = cec_passed(p_cec.stdout or "")
            res[f"{mname}:{rel}"] = {"status": gi["status"], "applied": gi.get("applied", 0), "wall_s": gi.get("wall_s", 0.0), "cec": "PASS" if cec_ok else "FAIL"}
            print(f"  [hyp] {mname:20s} {rel:24s} -> status={gi['status']} applied={gi.get('applied', 0)} cec={'PASS' if cec_ok else 'FAIL'}", flush=True)
    shutil.rmtree(hdir, ignore_errors=True)
    return res


def run_part_a_complement(gpuls_bin: Path, out_dir: Path, work_dir: Path, workers: int) -> dict:
    ref_map = load_common_890()
    circuits = list(ref_map.keys())
    print(f"\n=== Part A: Phase 4 Complement (abc_resyn2_dch + stageB_full_dch) on N={len(circuits)} ===", flush=True)

    t0 = time.perf_counter()
    eval_res: dict[tuple[str, str], dict] = {}
    ginfo: dict[str, dict] = {}

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = []
        # Dispatch abc_resyn2_dch immediately to 32 CPU workers
        for rel in circuits:
            slug = rel.replace("/", "__").removesuffix(".aig")
            orig_p = str(DS_ROOT / rel)
            futs.append(pool.submit(
                _run_abc_in_session,
                ("abc_resyn2_dch", rel, orig_p, orig_p, f"strash; {RESYN2_EXPANDED}; dch", str(work_dir / f"resyn2_dch__{slug}")),
            ))
        print(f"  Dispatched {len(futs)} abc_resyn2_dch tasks to {workers} CPU workers.", flush=True)

        # Run Stage B Full sequentially on GPU and dispatch stageB_full_dch immediately
        t_g0 = time.perf_counter()
        ok_cnt = 0
        for idx, rel in enumerate(circuits, 1):
            slug = rel.replace("/", "__").removesuffix(".aig")
            cdir = work_dir / f"sbf_dch__{slug}"
            cdir.mkdir(parents=True, exist_ok=True)
            out_aig = cdir / "sbf_out.aig"
            gi = _run_gpuls_diag(gpuls_bin, DS_ROOT / rel, out_aig, STAGE_B_FULL_FLAGS, timeout_s=600)
            ginfo[rel] = gi
            if gi["status"] == "OK":
                ok_cnt += 1
                futs.append(pool.submit(
                    _run_abc_in_session,
                    ("stageB_full_dch", rel, str(out_aig), str(DS_ROOT / rel), "strash; dch", str(cdir)),
                ))
            else:
                eval_res[("stageB_full_dch", rel)] = {"status": gi["status"], "cec": "ERROR"}
            if idx % 150 == 0 or idx == len(circuits):
                print(f"  [GPU stageB_full] {idx}/{len(circuits)} done (ok={ok_cnt}, elapsed={time.perf_counter()-t_g0:.1f}s)", flush=True)

        done = 0
        total = len(futs)
        for fut in as_completed(futs):
            tag, rel, res = fut.result()
            eval_res[(tag, rel)] = res
            done += 1
            if done % 200 == 0 or done == total:
                print(f"  [CPU Part A] {done}/{total} finished (elapsed={time.perf_counter()-t0:.1f}s)", flush=True)

    # Save Part A jsonl
    with (out_dir / "partA_complement.jsonl").open("w") as wf:
        for rel in circuits:
            wf.write(json.dumps({
                "relative_path": rel,
                "suite": rel.split("/")[0],
                "abc_resyn2_dch": eval_res.get(("abc_resyn2_dch", rel), {}),
                "stageB_full_dch": eval_res.get(("stageB_full_dch", rel), {}),
                "stageB_full_gpu_core_s": ginfo[rel].get("rw4b_total_s", 0.0),
                "stageB_full_gpu_wall_s": ginfo[rel].get("wall_s", 0.0),
            }) + "\n")

    def _ok(tag: str, rel: str) -> bool:
        r = eval_res.get((tag, rel), {})
        return r.get("status") == "PASS" and r.get("cec") == "PASS" and bool(r.get("delay_ps")) and bool(r.get("area"))

    pass_resyn2 = sum(1 for rel in circuits if _ok("abc_resyn2_dch", rel))
    pass_sbf_dch = sum(1 for rel in circuits if _ok("stageB_full_dch", rel))
    print(f"  [Part A PASS] abc_resyn2_dch={pass_resyn2}/{len(circuits)} | stageB_full_dch={pass_sbf_dch}/{len(circuits)}", flush=True)

    # Compute summaries for each method on its own passing subset + strict intersection with all 890
    summary = {"n_input": len(circuits), "pass_counts": {"abc_resyn2_dch": pass_resyn2, "stageB_full_dch": pass_sbf_dch}, "tables": {}}

    def _summarize(rels: list[str], tag: str) -> dict:
        dr, ar, adpr, dch_dr = [], [], [], []
        core_s = wall_s = 0.0
        for rel in rels:
            orig = ref_map[rel]["orig_map"]
            dch = ref_map[rel]["abc_dch"]
            r = eval_res[(tag, rel)]
            dr.append(r["delay_ps"] / orig["delay_ps"])
            ar.append(r["area"] / orig["area"])
            adpr.append((r["delay_ps"] * r["area"]) / (orig["delay_ps"] * orig["area"]))
            dch_dr.append(dch["delay_ps"] / orig["delay_ps"])
            if tag == "stageB_full_dch":
                core_s += ginfo[rel].get("rw4b_total_s", 0.0) + r.get("wall_s", 0.0)
                wall_s += ginfo[rel].get("wall_s", 0.0) + r.get("wall_s", 0.0)
            else:
                core_s += r.get("wall_s", 0.0)
                wall_s += r.get("wall_s", 0.0)
        return {
            "n": len(rels),
            "d_gm_pct": (_gm(dr) - 1.0) * 100.0,
            "d_med_pct": (statistics.median(dr) - 1.0) * 100.0 if dr else float("nan"),
            "a_gm_pct": (_gm(ar) - 1.0) * 100.0,
            "adp_gm_pct": (_gm(adpr) - 1.0) * 100.0,
            "adp_med_pct": (statistics.median(adpr) - 1.0) * 100.0 if adpr else float("nan"),
            "abc_dch_d_gm_pct": (_gm(dch_dr) - 1.0) * 100.0,
            "vs_dch_wins": sum(1 for a, b in zip(dr, dch_dr) if a < b - 1e-6),
            "vs_dch_losses": sum(1 for a, b in zip(dr, dch_dr) if a > b + 1e-6),
            "core_s": core_s,
            "wall_s": wall_s,
        }

    for tag in ["abc_resyn2_dch", "stageB_full_dch"]:
        ok_rels = [rel for rel in circuits if _ok(tag, rel)]
        summary["tables"][tag] = {"ALL": _summarize(ok_rels, tag)}
        std4 = [rel for rel in ok_rels if rel.split("/")[0] != "forgeEDA"]
        summary["tables"][tag]["STD4"] = _summarize(std4, tag)
        for s in ["ACE", "OpenABC", "iwls2022", "iwls2024", "forgeEDA"]:
            sub = [rel for rel in ok_rels if rel.split("/")[0] == s]
            if sub:
                summary["tables"][tag][s] = _summarize(sub, tag)

    # Strict common subset across BOTH new methods + existing 890
    common_both = [rel for rel in circuits if _ok("abc_resyn2_dch", rel) and _ok("stageB_full_dch", rel)]
    summary["n_common_all_with_resyn2"] = len(common_both)
    summary["tables"]["COMMON_STRICT"] = {
        "abc_resyn2_dch": _summarize(common_both, "abc_resyn2_dch"),
        "stageB_full_dch": _summarize(common_both, "stageB_full_dch"),
        "STD4_abc_resyn2_dch": _summarize([r for r in common_both if r.split("/")[0] != "forgeEDA"], "abc_resyn2_dch"),
        "STD4_stageB_full_dch": _summarize([r for r in common_both if r.split("/")[0] != "forgeEDA"], "stageB_full_dch"),
    }
    print(f"  [Part A Summary] strict common N={len(common_both)}:", flush=True)
    for k, v in summary["tables"]["COMMON_STRICT"].items():
        print(f"    {k:24s} (N={v['n']:3d}): D={v['d_gm_pct']:+6.2f}% (med {v['d_med_pct']:+6.2f}%) | A={v['a_gm_pct']:+6.2f}% | ADP={v['adp_gm_pct']:+6.2f}% | core={v['core_s']:7.1f}s", flush=True)
    return summary


def run_part_b_blind24(gpuls_bin: Path, out_dir: Path, work_dir: Path, workers: int) -> dict:
    panel = json.loads(BLIND_PANEL_JSON.read_text())
    rows = panel["rows"]
    print(f"\n=== Part B: Final One-Shot 24-Circuit Blind Test (panel.json, N={len(rows)}) ===", flush=True)

    circuits = []
    for idx, r in enumerate(rows, 1):
        name = Path(r["source"]).stem
        cid = f"{idx:02d}_{name}"
        circuits.append((cid, name, r["aig"], r["ands"], r["source"]))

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

    with ProcessPoolExecutor(max_workers=min(workers, 24)) as pool:
        futs = []
        for tag, flow in abc_flows:
            for cid, name, aig_str, ands, src in circuits:
                futs.append(pool.submit(_run_abc_in_session, (tag, cid, aig_str, aig_str, flow, str(work_dir / f"b24_{tag}__{cid}"))))

        for tag, flags in gpu_flows:
            for cid, name, aig_str, ands, src in circuits:
                cdir = work_dir / f"b24_{tag}__{cid}"
                cdir.mkdir(parents=True, exist_ok=True)
                out_aig = cdir / "out.aig"
                gi = _run_gpuls_diag(gpuls_bin, Path(aig_str), out_aig, flags, timeout_s=300)
                ginfo[(tag, cid)] = gi
                if gi["status"] == "OK":
                    if tag == "stageB_full":
                        dch_dir = work_dir / f"b24_stageB_full_dch__{cid}"
                        dch_dir.mkdir(parents=True, exist_ok=True)
                        dch_in = dch_dir / "in.aig"
                        shutil.copy2(out_aig, dch_in)
                        futs.append(pool.submit(
                            _run_abc_in_session,
                            ("stageB_full_dch", cid, str(dch_in), aig_str, "strash; dch", str(dch_dir)),
                        ))
                    futs.append(pool.submit(_run_abc_in_session, (tag, cid, str(out_aig), aig_str, "", str(cdir))))
                else:
                    eval_res[(tag, cid)] = {"status": gi["status"], "cec": "ERROR"}
                    if tag == "stageB_full":
                        eval_res[("stageB_full_dch", cid)] = {"status": gi["status"], "cec": "ERROR"}
            print(f"  [Blind24 GPU {tag}] 24/24 done", flush=True)

        for fut in as_completed(futs):
            tag, cid, res = fut.result()
            eval_res[(tag, cid)] = res

    all_m = ["orig_map", "abc_resyn2", "abc_dch", "abc_resyn2_dch", "stageA_fixed", "stageB_full", "stageB_no_fo", "stageB_no_gini", "stageB_full_dch"]
    with (out_dir / "blind24_results.jsonl").open("w") as wf:
        for cid, name, aig_str, ands, src in circuits:
            rec = {"id": cid, "name": name, "ands": ands, "source": src, "aig": aig_str}
            for m in all_m:
                rec[m] = eval_res.get((m, cid), {})
                if (m, cid) in ginfo:
                    rec[f"{m}_gpu_core_s"] = ginfo[(m, cid)].get("rw4b_total_s", 0.0)
                    rec[f"{m}_gpu_wall_s"] = ginfo[(m, cid)].get("wall_s", 0.0)
                    rec[f"{m}_applied"] = ginfo[(m, cid)].get("applied", 0)
            wf.write(json.dumps(rec) + "\n")

    print("\n=== BLIND 24 SUMMARY (Post-Fix Locked Version, P1-E2 In-Session Map+CEC) ===", flush=True)
    summary = {"n_total": len(circuits), "methods": {}}
    sa_dr = [eval_res[("stageA_fixed", cid)]["delay_ps"] / eval_res[("orig_map", cid)]["delay_ps"] for cid, *_ in circuits]
    sa_adpr = [(eval_res[("stageA_fixed", cid)]["delay_ps"] * eval_res[("stageA_fixed", cid)]["area"]) /
               (eval_res[("orig_map", cid)]["delay_ps"] * eval_res[("orig_map", cid)]["area"]) for cid, *_ in circuits]

    for m in all_m:
        if m == "orig_map":
            continue
        dr, ar, adpr = [], [], []
        ok_n = w_orig = w_a = l_a = t_a = 0
        core_s = wall_s = 0.0
        for idx, (cid, name, aig_str, ands, src) in enumerate(circuits):
            orig = eval_res[("orig_map", cid)]
            r = eval_res.get((m, cid), {})
            if r.get("status") == "PASS" and r.get("cec") == "PASS" and r.get("delay_ps") and r.get("area"):
                ok_n += 1
                d_r = r["delay_ps"] / orig["delay_ps"]
                a_r = r["area"] / orig["area"]
                adp_r = d_r * a_r
                dr.append(d_r); ar.append(a_r); adpr.append(adp_r)
                if d_r < 1.0 - 1e-6:
                    w_orig += 1
                if d_r < sa_dr[idx] - 1e-6:
                    w_a += 1
                elif d_r > sa_dr[idx] + 1e-6:
                    l_a += 1
                else:
                    t_a += 1
                if m in dict(gpu_flows):
                    core_s += ginfo[(m, cid)].get("rw4b_total_s", 0.0)
                    wall_s += ginfo[(m, cid)].get("wall_s", 0.0)
                elif m == "stageB_full_dch":
                    core_s += ginfo[("stageB_full", cid)].get("rw4b_total_s", 0.0) + r.get("wall_s", 0.0)
                    wall_s += ginfo[("stageB_full", cid)].get("wall_s", 0.0) + r.get("wall_s", 0.0)
                else:
                    core_s += r.get("wall_s", 0.0)
                    wall_s += r.get("wall_s", 0.0)
        p_d = _wilcoxon_p(dr, sa_dr) if (m != "stageA_fixed" and len(dr) == len(sa_dr)) else 1.0
        p_adp = _wilcoxon_p(adpr, sa_adpr) if (m != "stageA_fixed" and len(adpr) == len(sa_adpr)) else 1.0
        ms = {
            "ok": ok_n,
            "d_gm_pct": (_gm(dr) - 1.0) * 100.0,
            "d_med_pct": (statistics.median(dr) - 1.0) * 100.0 if dr else float("nan"),
            "a_gm_pct": (_gm(ar) - 1.0) * 100.0,
            "adp_gm_pct": (_gm(adpr) - 1.0) * 100.0,
            "adp_med_pct": (statistics.median(adpr) - 1.0) * 100.0 if adpr else float("nan"),
            "wins_orig": w_orig,
            "vs_stageA_wlt": [w_a, l_a, t_a],
            "p_d_vs_A": p_d,
            "p_adp_vs_A": p_adp,
            "core_s": core_s,
            "wall_s": wall_s,
        }
        summary["methods"][m] = ms
        print(
            f"  {m:16s} | ok={ok_n:2d}/24 | D={ms['d_gm_pct']:+6.2f}% (med {ms['d_med_pct']:+6.2f}%) | "
            f"A={ms['a_gm_pct']:+6.2f}% | ADP={ms['adp_gm_pct']:+6.2f}% | w_orig={w_orig:2d}/24 | "
            f"vsA={w_a:2d}/{l_a:2d}/{t_a:2d} (p={p_d:.2e}) | core={core_s:6.2f}s wall={wall_s:6.2f}s",
            flush=True,
        )
    return summary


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
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    hyp_res = run_hyp_check(gpuls_bin, work_dir)
    part_a = run_part_a_complement(gpuls_bin, out_dir, work_dir, args.workers)
    part_b = run_part_b_blind24(gpuls_bin, out_dir, work_dir, args.workers)
    shutil.rmtree(work_dir, ignore_errors=True)

    full_summary = {
        "hyp_check": hyp_res,
        "part_a_complement": part_a,
        "part_b_blind24": part_b,
        "total_wall_s": time.perf_counter() - t0,
    }
    (out_dir / "closure_summary.json").write_text(json.dumps(full_summary, indent=2))
    print(f"\nDONE step44_routeA_paper_closure (total_wall_s={full_summary['total_wall_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
