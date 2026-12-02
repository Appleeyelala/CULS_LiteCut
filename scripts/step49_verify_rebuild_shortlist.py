#!/usr/bin/env python3
"""Step 49: Verification of Stage B --rebuild-top-k 3 reranking and --grad-trace diagnostics.

Evaluates commit e18fa1f2 (work/stageb-rebuild-shortlist) against v3 baseline (--rebuild-top-k 1):
  Part 1 (N = 146 non-forgeEDA circuits: STD4 98 + EPFL 19 + ISCAS89 29; blind sets Ext24 & ITC99 untouched):
    - Runs both `--rebuild-top-k 1` (v3-equivalent) and `--rebuild-top-k 3` with `--deterministic`
      so EVERY difference between top1 and top3 is 100% attributable to reranking (zero atomicAdd drift).
    - 100% post-map `post_map.aig` `cec -n` verification + symmetric `opt_s` / `e2e_s` timing.
    - Parses every round's `rebuildRank` (0/1/2/3), `proposals`, `REBUILD_REVERT`, and per-proposal
      `rw4b-grad rebuild` lines to quantify how often reranking actually changes the chosen proposal,
      rescues an infeasible rank-1, or filters a worse-than-noop rank-1.
  Part 2 (16 representative circuits across STD4 + EPFL + ISCAS89):
    - Runs `--grad-trace` (with `--deterministic`) to analyze fixed-objective total loss and
      component trajectories (softD, nearPO, area, fanout, gini) at steps 0, 8, 16, 25, plus
      verifies zero output drift vs trace-off and measures trace timing overhead.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from scripts.step4_fanout_pilot import ABC_EVAL, LIB_ASAP7
from scripts.step47_codex_unified_eval import (
    DEFAULT_ABC_CACHE,
    STAGE_B_FULL_FLAGS,
    _gm,
    _run_abc_timed_in_session,
    _wilcoxon_log_p,
    collect_non_forgeeda_circuits,
    sha256_file,
)

EXCLUDED_CIDS = {
    "ACE/hyp",
    "OpenABC/hyp_orig",
    "EPFL/arithmetic/hyp",
    "iscas89/s13207.1",
    "iscas89/s13207",
    "iscas89/s38584.1",
    "iscas89/s38584",
}

TRACE_SAMPLE_CIDS = [
    "OpenABC/aes_secworks_orig",
    "OpenABC/c5315_orig",
    "OpenABC/picosoc_orig",
    "OpenABC/bp_be_orig",
    "OpenABC/tinyRocket_orig",
    "ACE/des_perf_comb",
    "ACE/arbiter",
    "ACE/sin",
    "ACE/multiplier",
    "EPFL/arithmetic/div",
    "EPFL/arithmetic/sqrt",
    "EPFL/random_control/priority",
    "EPFL/random_control/voter",
    "iscas89/s15850",
    "iscas89/s35932",
    "iscas89/s38417",
]

ROUND_RE = re.compile(
    r"rw4b-grad round (\d+):\s*(REBUILD_REVERT\s+)?M=(\d+)\s+applied=(\d+).*?"
    r"discD=([0-9.eE+-]+)\(D0=([0-9.eE+-]+)\)\s+rebuiltD=([0-9.eE+-]+)\s+dAND=([0-9+-]+).*?"
    r"rebuildRank=(\d+)\s+proposals=(\d+)"
)
REBUILD_CAND_RE = re.compile(
    r"rw4b-grad rebuild round=(\d+) rank=(\d+) theta=([0-9.eE+-]+) edits=(\d+) "
    r"virtualD=([0-9.eE+-]+) baseD=([0-9.eE+-]+) rebuiltD=([0-9.eE+-]+) "
    r"dAND=([0-9+-]+) score=([0-9.eE+-]+) feasible=(\d+)"
)
TRACE_RE = re.compile(
    r"rw4b-grad trace step=(\d+) loss=([0-9.eE+-]+) softD=([0-9.eE+-]+) "
    r"nearPO=([0-9.eE+-]+) area=([0-9.eE+-]+) fanout=([0-9.eE+-]+) "
    r"gini=([0-9.eE+-]+) poNorm=([0-9.eE+-]+)"
)
SUMMARY_TOTAL_RE = re.compile(r"rw4b SUMMARY:.*?total=([0-9.]+)ms")


def run_gpuls_once(gpuls: Path, aig_in: Path, aig_out: Path, flags: str, timeout_s: int = 300) -> dict:
    aig_out.parent.mkdir(parents=True, exist_ok=True)
    cmd = f"read {aig_in}; rw4b {flags}; write {aig_out}"
    t0 = time.perf_counter()
    try:
        p = subprocess.run(
            [str(gpuls), "-c", cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_s,
        )
        wall_s = time.perf_counter() - t0
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "opt_wall_s": float(timeout_s), "opt_core_s": float(timeout_s)}
    out = p.stdout or ""
    if p.returncode != 0 or not aig_out.is_file():
        return {"status": "GPULS_ERR", "rc": p.returncode, "opt_wall_s": wall_s, "error": out[-400:]}

    m_tot = SUMMARY_TOTAL_RE.search(out)
    opt_core_s = float(m_tot.group(1)) / 1000.0 if m_tot else wall_s

    rounds = []
    for m in ROUND_RE.finditer(out):
        rounds.append({
            "round": int(m.group(1)),
            "reverted": bool(m.group(2)),
            "M": int(m.group(3)),
            "applied": int(m.group(4)),
            "discD": float(m.group(5)),
            "D0": float(m.group(6)),
            "rebuiltD": float(m.group(7)),
            "dAND": int(m.group(8)),
            "rebuildRank": int(m.group(9)),
            "proposals": int(m.group(10)),
        })

    cands = []
    for m in REBUILD_CAND_RE.finditer(out):
        cands.append({
            "round": int(m.group(1)),
            "rank": int(m.group(2)),
            "theta": float(m.group(3)),
            "edits": int(m.group(4)),
            "virtualD": float(m.group(5)),
            "baseD": float(m.group(6)),
            "rebuiltD": float(m.group(7)),
            "dAND": int(m.group(8)),
            "score": float(m.group(9)),
            "feasible": bool(int(m.group(10))),
        })

    traces = []
    for m in TRACE_RE.finditer(out):
        traces.append({
            "step": int(m.group(1)),
            "loss": float(m.group(2)),
            "softD": float(m.group(3)),
            "nearPO": float(m.group(4)),
            "area": float(m.group(5)),
            "fanout": float(m.group(6)),
            "gini": float(m.group(7)),
            "poNorm": float(m.group(8)),
        })

    return {
        "status": "OK",
        "opt_wall_s": wall_s,
        "opt_core_s": opt_core_s,
        "aig_sha256": sha256_file(aig_out),
        "rounds": rounds,
        "cands": cands,
        "traces": traces,
    }


def summarize_suite(
    suite_name: str,
    cids: list[str],
    orig_map: dict[str, dict],
    top1: dict[str, dict],
    top3: dict[str, dict],
) -> dict:
    valid = [
        c for c in cids
        if c in orig_map and c in top1 and c in top3
        and top1[c].get("cec") == "PASS" and top3[c].get("cec") == "PASS"
        and top1[c].get("delay_ps") and top3[c].get("delay_ps")
    ]
    d1 = [top1[c]["delay_ps"] / orig_map[c]["delay_ps"] for c in valid]
    d3 = [top3[c]["delay_ps"] / orig_map[c]["delay_ps"] for c in valid]
    a1 = [top1[c]["area"] / orig_map[c]["area"] for c in valid]
    a3 = [top3[c]["area"] / orig_map[c]["area"] for c in valid]
    adp1 = [x * y for x, y in zip(d1, a1)]
    adp3 = [x * y for x, y in zip(d3, a3)]

    w = sum(1 for x, y in zip(d3, d1) if x < y * (1.0 - 1e-6))
    l = sum(1 for x, y in zip(d3, d1) if x > y * (1.0 + 1e-6))
    t = len(valid) - w - l
    p_d = _wilcoxon_log_p(d3, d1)

    wa = sum(1 for x, y in zip(adp3, adp1) if x < y * (1.0 - 1e-6))
    la = sum(1 for x, y in zip(adp3, adp1) if x > y * (1.0 + 1e-6))
    ta = len(valid) - wa - la
    p_adp = _wilcoxon_log_p(adp3, adp1)

    changed = [c for c in valid if top1[c]["aig_sha256"] != top3[c]["aig_sha256"]]
    return {
        "suite": suite_name,
        "n_total": len(cids),
        "n_valid": len(valid),
        "n_changed_aig": len(changed),
        "top1": {
            "delay_gm_pct": (_gm(d1) - 1.0) * 100.0,
            "delay_med_pct": (statistics.median(d1) - 1.0) * 100.0,
            "area_gm_pct": (_gm(a1) - 1.0) * 100.0,
            "adp_gm_pct": (_gm(adp1) - 1.0) * 100.0,
            "opt_core_s": sum(top1[c]["opt_core_s"] for c in valid),
            "opt_wall_s": sum(top1[c]["opt_wall_s"] for c in valid),
            "e2e_s": sum(top1[c]["e2e_s"] for c in valid),
        },
        "top3": {
            "delay_gm_pct": (_gm(d3) - 1.0) * 100.0,
            "delay_med_pct": (statistics.median(d3) - 1.0) * 100.0,
            "area_gm_pct": (_gm(a3) - 1.0) * 100.0,
            "adp_gm_pct": (_gm(adp3) - 1.0) * 100.0,
            "opt_core_s": sum(top3[c]["opt_core_s"] for c in valid),
            "opt_wall_s": sum(top3[c]["opt_wall_s"] for c in valid),
            "e2e_s": sum(top3[c]["e2e_s"] for c in valid),
        },
        "top3_vs_top1_delay": {"W": w, "L": l, "T": t, "p": p_d},
        "top3_vs_top1_adp": {"W": wa, "L": la, "T": ta, "p": p_adp},
        "changed_cids": changed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--gpuls", required=True, type=Path)
    parser.add_argument("--abc-cache", type=Path, default=DEFAULT_ABC_CACHE)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    out_dir = args.run / "output"
    work_dir = args.run / "work"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1) Load circuits (STD4 + EPFL + ISCAS89, excluding known infeasible/timeouts & keeping Ext24/ITC99 untouched)
    all_circuits = collect_non_forgeeda_circuits(work_dir / "iscas_conv")
    circuits = [
        c for c in all_circuits
        if c["suite"] in ("ACE", "OpenABC", "iwls2022", "iwls2024", "EPFL", "iscas89")
        and c["cid"] not in EXCLUDED_CIDS
    ]
    print(f"[step49] Loaded {len(circuits)} circuits (STD4+EPFL+ISCAS89, blind sets untouched)", flush=True)

    # 2) Load orig_map from permanent ABC cache
    abc_sha = sha256_file(ABC_EVAL)
    lib_sha = sha256_file(LIB_ASAP7)
    gpuls_sha = sha256_file(args.gpuls)
    cache_data = json.loads(args.abc_cache.read_text()) if args.abc_cache.is_file() else {}
    orig_map: dict[str, dict] = {}
    missing_orig = []
    for c in circuits:
        k = f"{abc_sha[:12]}:{lib_sha[:12]}:{c['sha256']}:orig_map"
        if k in cache_data and cache_data[k].get("delay_ps"):
            orig_map[c["cid"]] = cache_data[k]
        else:
            missing_orig.append(c)
    if missing_orig:
        print(f"[step49] Computing {len(missing_orig)} missing orig_map entries...", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [
                ex.submit(
                    _run_abc_timed_in_session,
                    ("orig_map", c["cid"], c["aig"], c["aig"], "", str(work_dir / "orig" / c["cid"].replace("/", "__"))),
                )
                for c in missing_orig
            ]
            for f in as_completed(futs):
                _, cid, res = f.result()
                orig_map[cid] = res

    # 3) Part 1: Run top1 vs top3 sequentially on GPU (--deterministic for noise-free attribution)
    flags_top1 = f"{STAGE_B_FULL_FLAGS} --deterministic --rebuild-top-k 1"
    flags_top3 = f"{STAGE_B_FULL_FLAGS} --deterministic --rebuild-top-k 3"

    gpu_results: dict[str, dict[str, dict]] = {"top1": {}, "top3": {}}
    map_jobs: list[tuple[str, str, str, str, str, str]] = []

    t_part1_gpu = time.perf_counter()
    for tag, flags in [("top1", flags_top1), ("top3", flags_top3)]:
        t0 = time.perf_counter()
        for idx, c in enumerate(circuits, 1):
            cid = c["cid"]
            safe = cid.replace("/", "__")
            out_aig = work_dir / "aigs" / tag / f"{safe}.aig"
            res = run_gpuls_once(args.gpuls, Path(c["aig"]), out_aig, flags)
            res["cid"] = cid
            res["suite"] = c["suite"]
            res["dup_of_ace"] = c["dup_of_ace"]
            res["out_aig"] = str(out_aig)
            gpu_results[tag][cid] = res
            if res["status"] == "OK":
                map_jobs.append((tag, cid, str(out_aig), c["aig"], "", str(work_dir / "map" / tag / safe)))
            if idx % 30 == 0 or idx == len(circuits):
                print(f"[step49] GPU {tag}: {idx}/{len(circuits)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    print(f"[step49] Part 1 GPU done in {time.perf_counter() - t_part1_gpu:.1f}s; running {len(map_jobs)} ABC map+post-map-CEC jobs...", flush=True)

    # 4) Parallel ABC mapping + 100% post-map CEC
    t_map = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_abc_timed_in_session, job) for job in map_jobs]
        done = 0
        for f in as_completed(futs):
            tag, cid, mres = f.result()
            rec = gpu_results[tag][cid]
            rec.update({
                "delay_ps": mres.get("delay_ps"),
                "area": mres.get("area"),
                "cec": mres.get("cec", "ERROR"),
                "map_e2e_s": mres.get("map_e2e_s", 0.0),
                "e2e_s": rec.get("opt_wall_s", 0.0) + mres.get("map_e2e_s", 0.0),
            })
            done += 1
            if done % 50 == 0 or done == len(map_jobs):
                print(f"[step49] ABC map+CEC: {done}/{len(map_jobs)} ({time.perf_counter() - t_map:.1f}s)", flush=True)

    # 5) Part 2: --grad-trace diagnostic on 16 representative circuits
    cid_to_c = {c["cid"]: c for c in circuits}
    trace_cids = [cid for cid in TRACE_SAMPLE_CIDS if cid in cid_to_c]
    flags_trace = f"{STAGE_B_FULL_FLAGS} --deterministic --rebuild-top-k 1 --grad-trace"
    trace_records = []
    print(f"[step49] Part 2: Running --grad-trace on {len(trace_cids)} circuits...", flush=True)
    for cid in trace_cids:
        c = cid_to_c[cid]
        safe = cid.replace("/", "__")
        out_aig = work_dir / "aigs" / "trace" / f"{safe}.aig"
        res = run_gpuls_once(args.gpuls, Path(c["aig"]), out_aig, flags_trace)
        base = gpu_results["top1"][cid]
        byte_match = (res.get("aig_sha256") == base.get("aig_sha256"))
        # Group traces into rounds (4 points per round: steps 0, 8, 16, 25)
        pts = res.get("traces", [])
        round_traces = []
        cur = []
        for pt in pts:
            if pt["step"] == 0 and cur:
                round_traces.append(cur)
                cur = []
            cur.append(pt)
        if cur:
            round_traces.append(cur)
        trace_records.append({
            "cid": cid,
            "byte_match_vs_top1": byte_match,
            "opt_core_s_trace": res.get("opt_core_s"),
            "opt_core_s_base": base.get("opt_core_s"),
            "opt_wall_s_trace": res.get("opt_wall_s"),
            "opt_wall_s_base": base.get("opt_wall_s"),
            "n_rounds_traced": len(round_traces),
            "rounds": round_traces,
        })

    # 6) Aggregate Part 1 statistics
    top1 = gpu_results["top1"]
    top3 = gpu_results["top3"]
    suite_defs = [
        ("STD4", [c["cid"] for c in circuits if c["suite"] in ("ACE", "OpenABC", "iwls2022", "iwls2024")]),
        ("EPFL", [c["cid"] for c in circuits if c["suite"] == "EPFL"]),
        ("ISCAS89", [c["cid"] for c in circuits if c["suite"] == "iscas89"]),
        ("ALL_146", [c["cid"] for c in circuits]),
        ("ALL_137_DEDUP", [c["cid"] for c in circuits if not c["dup_of_ace"]]),
    ]
    suite_summaries = [summarize_suite(name, cids, orig_map, top1, top3) for name, cids in suite_defs]

    # Detailed rerank round statistics across ALL_146
    rank_counts = Counter()
    total_rebuilds_top3 = 0
    rescued_infeasible_r1 = 0
    filtered_nonneg_r1 = 0
    rank23_beat_feasible_r1 = 0
    total_rounds_top3 = 0
    for cid, rec in top3.items():
        by_rnd: dict[int, list[dict]] = defaultdict(list)
        for cand in rec.get("cands", []):
            by_rnd[cand["round"]].append(cand)
            total_rebuilds_top3 += 1
        for rinfo in rec.get("rounds", []):
            total_rounds_top3 += 1
            rk = rinfo["rebuildRank"]
            rank_counts[rk] += 1
            rcands = sorted(by_rnd.get(rinfo["round"], []), key=lambda x: x["rank"])
            if rcands:
                c1 = rcands[0]
                if not c1["feasible"] and rk >= 2:
                    rescued_infeasible_r1 += 1
                elif c1["feasible"] and c1["score"] >= -1e-7 and rk == 0:
                    filtered_nonneg_r1 += 1
                elif c1["feasible"] and c1["score"] < -1e-7 and rk >= 2:
                    rank23_beat_feasible_r1 += 1

    # Changed circuits detail
    changed_details = []
    for c in circuits:
        cid = c["cid"]
        r1, r3 = top1[cid], top3[cid]
        if r1.get("aig_sha256") != r3.get("aig_sha256"):
            o = orig_map[cid]
            d1_pct = (r1["delay_ps"] / o["delay_ps"] - 1.0) * 100.0
            d3_pct = (r3["delay_ps"] / o["delay_ps"] - 1.0) * 100.0
            a1_pct = (r1["area"] / o["area"] - 1.0) * 100.0
            a3_pct = (r3["area"] / o["area"] - 1.0) * 100.0
            adp1_pct = ((r1["delay_ps"] * r1["area"]) / (o["delay_ps"] * o["area"]) - 1.0) * 100.0
            adp3_pct = ((r3["delay_ps"] * r3["area"]) / (o["delay_ps"] * o["area"]) - 1.0) * 100.0
            ranks3 = [x["rebuildRank"] for x in r3.get("rounds", [])]
            ranks1 = [x["rebuildRank"] for x in r1.get("rounds", [])]
            changed_details.append({
                "cid": cid,
                "suite": c["suite"],
                "top1_ranks": ranks1,
                "top3_ranks": ranks3,
                "top1_delay_pct": d1_pct,
                "top3_delay_pct": d3_pct,
                "delta_delay_pp": d3_pct - d1_pct,
                "top1_area_pct": a1_pct,
                "top3_area_pct": a3_pct,
                "top1_adp_pct": adp1_pct,
                "top3_adp_pct": adp3_pct,
                "delta_adp_pp": adp3_pct - adp1_pct,
            })

    # Trace aggregate stats
    trace_rounds_all = []
    for tr in trace_records:
        for rnd_idx, rpts in enumerate(tr["rounds"], 1):
            if len(rpts) >= 2:
                p0, pN = rpts[0], rpts[-1]
                trace_rounds_all.append({
                    "cid": tr["cid"],
                    "round": rnd_idx,
                    "loss0": p0["loss"],
                    "lossN": pN["loss"],
                    "d_loss": pN["loss"] - p0["loss"],
                    "d_softD": pN["softD"] - p0["softD"],
                    "d_nearPO": pN["nearPO"] - p0["nearPO"],
                    "d_area": pN["area"] - p0["area"],
                    "d_fanout": pN["fanout"] - p0["fanout"],
                    "d_gini": pN["gini"] - p0["gini"],
                })
    n_tr_dec = sum(1 for x in trace_rounds_all if x["d_loss"] < -1e-7)
    n_tr_inc = sum(1 for x in trace_rounds_all if x["d_loss"] > 1e-7)
    n_tr_softd_dec = sum(1 for x in trace_rounds_all if x["d_softD"] < -1e-7)
    n_tr_fo_dec = sum(1 for x in trace_rounds_all if x["d_fanout"] < -1e-7)
    n_tr_gini_dec = sum(1 for x in trace_rounds_all if x["d_gini"] < -1e-7)

    # Save JSONL, JSON, MD
    with (out_dir / "step49_results.jsonl").open("w") as f:
        for tag in ("top1", "top3"):
            for c in circuits:
                rec = dict(gpu_results[tag][c["cid"]])
                rec["tag"] = tag
                rec.pop("cands", None)  # keep jsonl compact
                f.write(json.dumps(rec) + "\n")

    summary = {
        "gpuls": str(args.gpuls),
        "gpuls_sha256": gpuls_sha,
        "cec_pass_top1": sum(1 for r in top1.values() if r.get("cec") == "PASS"),
        "cec_pass_top3": sum(1 for r in top3.values() if r.get("cec") == "PASS"),
        "n_circuits": len(circuits),
        "suites": suite_summaries,
        "rerank_stats": {
            "total_rounds": total_rounds_top3,
            "total_rebuilds": total_rebuilds_top3,
            "rank_counts": {str(k): v for k, v in sorted(rank_counts.items())},
            "rescued_infeasible_r1": rescued_infeasible_r1,
            "filtered_nonneg_r1": filtered_nonneg_r1,
            "rank23_beat_feasible_r1": rank23_beat_feasible_r1,
            "n_changed_circuits": len(changed_details),
        },
        "changed_circuits": changed_details,
        "trace_summary": {
            "n_circuits": len(trace_records),
            "all_byte_match": all(r["byte_match_vs_top1"] for r in trace_records),
            "sum_opt_core_s_base": sum(r["opt_core_s_base"] for r in trace_records),
            "sum_opt_core_s_trace": sum(r["opt_core_s_trace"] for r in trace_records),
            "sum_opt_wall_s_base": sum(r["opt_wall_s_base"] for r in trace_records),
            "sum_opt_wall_s_trace": sum(r["opt_wall_s_trace"] for r in trace_records),
            "n_rounds": len(trace_rounds_all),
            "loss_decreased": n_tr_dec,
            "loss_increased": n_tr_inc,
            "softD_decreased": n_tr_softd_dec,
            "fanout_decreased": n_tr_fo_dec,
            "gini_decreased": n_tr_gini_dec,
            "median_d_loss": statistics.median([x["d_loss"] for x in trace_rounds_all]) if trace_rounds_all else 0.0,
            "median_d_softD": statistics.median([x["d_softD"] for x in trace_rounds_all]) if trace_rounds_all else 0.0,
            "median_d_area": statistics.median([x["d_area"] for x in trace_rounds_all]) if trace_rounds_all else 0.0,
            "median_d_fanout": statistics.median([x["d_fanout"] for x in trace_rounds_all]) if trace_rounds_all else 0.0,
            "median_d_gini": statistics.median([x["d_gini"] for x in trace_rounds_all]) if trace_rounds_all else 0.0,
        },
        "trace_records": trace_records,
    }
    (out_dir / "step49_summary.json").write_text(json.dumps(summary, indent=2))

    # Generate concise markdown report
    md = [
        "# Step 49: Stage B `--rebuild-top-k 3` & `--grad-trace` Verification Report",
        "",
        f"- Binary: `{args.gpuls}` (`sha256={gpuls_sha[:12]}`)",
        f"- Post-map `post_map.aig` `cec -n`: `top1` **{summary['cec_pass_top1']}/{len(circuits)} PASS**, `top3` **{summary['cec_pass_top3']}/{len(circuits)} PASS**",
        f"- Rerank activity (`ALL_146`, `{total_rounds_top3}` rounds, `{total_rebuilds_top3}` rebuilds): "
        f"`rank_counts={dict(sorted(rank_counts.items()))}`, "
        f"`rescued_infeasible_r1={rescued_infeasible_r1}`, "
        f"`filtered_nonneg_r1={filtered_nonneg_r1}`, "
        f"`rank23_beat_feasible_r1={rank23_beat_feasible_r1}`, "
        f"`changed_circuits={len(changed_details)}/{len(circuits)}`",
        "",
        "## Part 1: Real-Mapping QoR & Timing (`--rebuild-top-k 1` vs `--rebuild-top-k 3`, `--deterministic`)",
        "",
        "| Suite | N | Changed | top1 Delay / Area / ADP | top3 Delay / Area / ADP | top3 vs top1 Delay (W/L/T, p) | top3 vs top1 ADP (W/L/T, p) | `opt_core_s` (1→3) | `e2e_s` (1→3) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in suite_summaries:
        t1, t3 = s["top1"], s["top3"]
        vd, va = s["top3_vs_top1_delay"], s["top3_vs_top1_adp"]
        md.append(
            f"| `{s['suite']}` | {s['n_valid']} | {s['n_changed_aig']} | "
            f"`{t1['delay_gm_pct']:+.2f}% / {t1['area_gm_pct']:+.2f}% / {t1['adp_gm_pct']:+.2f}%` | "
            f"`{t3['delay_gm_pct']:+.2f}% / {t3['area_gm_pct']:+.2f}% / {t3['adp_gm_pct']:+.2f}%` | "
            f"`{vd['W']}/{vd['L']}/{vd['T']}` (`{vd['p']:.2e}`) | "
            f"`{va['W']}/{va['L']}/{va['T']}` (`{va['p']:.2e}`) | "
            f"`{t1['opt_core_s']:.1f}s → {t3['opt_core_s']:.1f}s` | "
            f"`{t1['e2e_s']:.1f}s → {t3['e2e_s']:.1f}s` |"
        )

    if changed_details:
        md += [
            "",
            "### Changed Circuits Detail (`top1` vs `top3`)",
            "",
            "| Circuit | top1 ranks | top3 ranks | Delay (1→3, Δpp) | ADP (1→3, Δpp) |",
            "|---|---|---|---|---|",
        ]
        for ch in changed_details:
            md.append(
                f"| `{ch['cid']}` | `{ch['top1_ranks']}` | `{ch['top3_ranks']}` | "
                f"`{ch['top1_delay_pct']:+.2f}% → {ch['top3_delay_pct']:+.2f}%` (`{ch['delta_delay_pp']:+.2f}`) | "
                f"`{ch['top1_adp_pct']:+.2f}% → {ch['top3_adp_pct']:+.2f}%` (`{ch['delta_adp_pp']:+.2f}`) |"
            )

    ts = summary["trace_summary"]
    md += [
        "",
        "## Part 2: Fixed-Objective `--grad-trace` Diagnostic (16 Circuits)",
        "",
        f"- Byte-identity vs trace-off: **{ts['all_byte_match']}** (`{ts['n_circuits']}/{ts['n_circuits']}`)",
        f"- Timing overhead (16 circuits): `opt_core_s` `{ts['sum_opt_core_s_base']:.2f}s → {ts['sum_opt_core_s_trace']:.2f}s` "
        f"(`{ts['sum_opt_core_s_trace']/max(1e-6, ts['sum_opt_core_s_base']):.2f}×`)",
        f"- Across `{ts['n_rounds']}` traced rounds (`step 0 → 25`): "
        f"total fixed-objective `loss` decreased in **{ts['loss_decreased']}/{ts['n_rounds']}** rounds "
        f"(increased in `{ts['loss_increased']}`, median `Δloss={ts['median_d_loss']:+.4f}`), "
        f"`softD` decreased in **{ts['softD_decreased']}/{ts['n_rounds']}** (med `{ts['median_d_softD']:+.4f}`), "
        f"`fanout` decreased in **{ts['fanout_decreased']}/{ts['n_rounds']}** (med `{ts['median_d_fanout']:+.4f}`), "
        f"`gini` decreased in **{ts['gini_decreased']}/{ts['n_rounds']}** (med `{ts['median_d_gini']:+.4f}`), "
        f"median `Δarea={ts['median_d_area']:+.4f}`.",
        "",
    ]
    (out_dir / "step49_report.md").write_text("\n".join(md))
    print("[step49] DONE! Report written to", out_dir / "step49_report.md", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
