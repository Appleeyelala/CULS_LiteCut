#!/usr/bin/env python3
"""Step 51: Full Non-forgeEDA Evaluation of Locked v4_step1 Default + EPFL (N=19) v4_step1+dch.

Evaluates v4_step1 (default: --rebuild-top-k 3 --rebuild-top-k-mode fallback --grad-lam-area 2.0
--fo-drive-knee 4.0 --fo-low-weight 0.25, Fast-GPU, 100% post-map `post_map.aig` `cec -n`,
symmetric `opt_s` & `e2e_s`) on all 170 valid non-forgeEDA circuits
(STD4 98 + EPFL 19 + ISCAS89 29 + Ext24 24; ALL_161_DEDUP = 161; ITC'99 untouched),
plus `v4_step1 + dch` on EPFL (N=19).

Directly pairs against locked v3 Fast-GPU results (Job 66750) for exact W/L/T and
two-sided SciPy Wilcoxon p-values across every suite.
"""
from __future__ import annotations

import argparse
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

V3_RESULTS_JSONL = Path(
    "/data/wushangge/CULS_LiteCut/runs/20261202T061901Z-step47-fast-gpu-cached-24700d1d/output/results.jsonl"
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

V4_STEP1_FLAGS = (
    "-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 "
    "--grad-lam-area 2.0 --fo-drive-knee 4.0 --fo-low-weight 0.25 "
    "--rebuild-top-k 3 --rebuild-top-k-mode fallback -v 1"
)

SUMMARY_TOTAL_RE = re.compile(r"rw4b SUMMARY:.*?total=([0-9.]+)ms")
ROUND_RANK_RE = re.compile(r"rebuildRank=(\d+)")


def run_gpuls(gpuls: Path, aig_in: Path, aig_out: Path, flags: str) -> dict:
    aig_out.parent.mkdir(parents=True, exist_ok=True)
    cmd = f"read {aig_in}; rw4b {flags}; write {aig_out}"
    t0 = time.perf_counter()
    p = subprocess.run([str(gpuls), "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
    wall_s = time.perf_counter() - t0
    out = p.stdout or ""
    if p.returncode != 0 or not aig_out.is_file():
        return {"status": "GPULS_ERR", "opt_wall_s": wall_s, "opt_core_s": wall_s, "error": out[-300:]}
    m_tot = SUMMARY_TOTAL_RE.search(out)
    opt_core_s = float(m_tot.group(1)) / 1000.0 if m_tot else wall_s
    ranks = [int(m.group(1)) for m in ROUND_RANK_RE.finditer(out)]
    return {"status": "OK", "opt_wall_s": wall_s, "opt_core_s": opt_core_s, "ranks": ranks}


def summarize_method(cids: list[str], v3_rows: dict[str, dict], v4_map: dict[str, dict], mkey: str) -> dict:
    d_r, a_r, adp_r = [], [], []
    opt_s, e2e_s = 0.0, 0.0
    cec_pass = 0
    for c in cids:
        o = v3_rows[c]["orig_map"]
        rec = v4_map[c] if mkey == "v4_step1" else v3_rows[c][mkey]
        d_r.append(rec["delay_ps"] / o["delay_ps"])
        a_r.append(rec["area"] / o["area"])
        adp_r.append((rec["delay_ps"] * rec["area"]) / (o["delay_ps"] * o["area"]))
        if rec.get("cec") == "PASS":
            cec_pass += 1
        opt_s += float(rec.get("opt_wall_s", rec.get("opt_core_s", 0.0)) or 0.0)
        e2e_s += float(rec.get("e2e_s", 0.0) or 0.0)
    return {
        "n": len(cids),
        "cec_pass": cec_pass,
        "delay_gm_pct": (_gm(d_r) - 1.0) * 100.0,
        "delay_med_pct": (statistics.median(d_r) - 1.0) * 100.0,
        "area_gm_pct": (_gm(a_r) - 1.0) * 100.0,
        "adp_gm_pct": (_gm(adp_r) - 1.0) * 100.0,
        "opt_s": opt_s,
        "e2e_s": e2e_s,
        "_d_r": d_r,
        "_adp_r": adp_r,
    }


def pair_stats(r_m: list[float], r_ref: list[float]) -> dict:
    w = sum(1 for x, y in zip(r_m, r_ref) if x < y * (1.0 - 1e-6))
    l = sum(1 for x, y in zip(r_m, r_ref) if x > y * (1.0 + 1e-6))
    return {"W": w, "L": l, "T": len(r_m) - w - l, "p": _wilcoxon_log_p(r_m, r_ref)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--gpuls", required=True, type=Path)
    parser.add_argument("--v3-jsonl", type=Path, default=V3_RESULTS_JSONL)
    parser.add_argument("--grad-lam-area", type=float, default=2.0)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    run_flags = (
        f"-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 "
        f"--grad-lam-area {args.grad_lam_area} --fo-drive-knee 4.0 --fo-low-weight 0.25 "
        f"--rebuild-top-k 3 --rebuild-top-k-mode fallback -v 1"
    )

    out_dir = args.run / "output"
    work_dir = args.run / "work"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1) Load exact Job 66750 non-forgeEDA circuits & v3 baselines
    v3_rows: dict[str, dict] = {}
    circuits: list[dict] = []
    with args.v3_jsonl.open() as f:
        for line in f:
            row = json.loads(line)
            cid = row["cid"]
            if cid in EXCLUDED_CIDS:
                continue
            if not row.get("orig_map", {}).get("delay_ps"):
                continue
            v3_rows[cid] = row
            circuits.append(row)
    print(f"[step51] Loaded {len(circuits)} valid non-forgeEDA circuits from Job 66750 (ITC'99 untouched)", flush=True)

    # 2) Run v4_step1 on GPU for all 170 circuits
    v4_map: dict[str, dict] = {}
    v4_epfl_dch: dict[str, dict] = {}
    map_jobs = []
    t_gpu = time.perf_counter()
    for idx, c in enumerate(circuits, 1):
        cid = c["cid"]
        safe = cid.replace("/", "__")
        out_aig = work_dir / "aigs" / "v4_step1" / f"{safe}.aig"
        res = run_gpuls(args.gpuls, Path(c["aig"]), out_aig, run_flags)
        res["cid"] = cid
        res["out_aig"] = str(out_aig)
        v4_map[cid] = res
        if res["status"] == "OK":
            map_jobs.append(("v4_step1", cid, str(out_aig), c["aig"], "", str(work_dir / "map" / "v4_step1" / safe)))
            if c["suite"] == "EPFL":
                v4_epfl_dch[cid] = dict(res)
                map_jobs.append(("v4_step1_dch", cid, str(out_aig), c["aig"], "dch", str(work_dir / "map" / "v4_step1_dch" / safe)))
        if idx % 30 == 0 or idx == len(circuits):
            print(f"[step51] GPU v4_step1: {idx}/{len(circuits)} ({time.perf_counter() - t_gpu:.1f}s)", flush=True)

    # 3) Parallel ABC map + 100% post-map CEC
    print(f"[step51] Running {len(map_jobs)} ABC map + post-map CEC jobs...", flush=True)
    t_map = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_abc_timed_in_session, job) for job in map_jobs]
        done = 0
        for f in as_completed(futs):
            tag, cid, mres = f.result()
            rec = v4_map[cid] if tag == "v4_step1" else v4_epfl_dch[cid]
            abc_opt_s = float(mres.get("opt_core_s") or 0.0)
            abc_e2e_s = float(mres.get("e2e_abc_s") or 0.0)
            gpu_wall_s = float(rec.get("opt_wall_s", 0.0))
            rec.update({
                "delay_ps": mres.get("delay_ps"),
                "area": mres.get("area"),
                "cec": mres.get("cec", "ERROR"),
                "abc_opt_s": abc_opt_s,
                "abc_e2e_s": abc_e2e_s,
                "opt_wall_s": gpu_wall_s + abc_opt_s,
                "e2e_s": gpu_wall_s + abc_e2e_s,
            })
            done += 1
            if done % 50 == 0 or done == len(map_jobs):
                print(f"[step51] ABC map+CEC: {done}/{len(map_jobs)} ({time.perf_counter() - t_map:.1f}s)", flush=True)

    # 4) Aggregate across all suites
    suite_defs = [
        ("ALL_161_DEDUP", [c["cid"] for c in circuits if not c.get("dup_of_ace", False)]),
        ("STD4", [c["cid"] for c in circuits if c["suite"] in ("ACE", "OpenABC", "iwls2022", "iwls2024")]),
        ("EPFL", [c["cid"] for c in circuits if c["suite"] == "EPFL"]),
        ("ISCAS89", [c["cid"] for c in circuits if c["suite"] == "iscas89"]),
        ("Ext24", [c["cid"] for c in circuits if c["suite"] == "Ext24"]),
    ]

    compare_keys = ["abc_resyn2", "abc_dch", "abc_resyn2_dch", "stageA_fixed", "stageB_menu_greedy", "stageB_full", "v4_step1"]
    summary_out = {"suites": {}, "epfl_dch": {}}
    md = [
        "# Step 51: Locked `v4_step1` Full Non-`forgeEDA` Evaluation (`ALL_161_DEDUP` + EPFL `+dch`)",
        "",
        f"- `v4_step1` Post-Map `post_map.aig` `cec -n`: **{sum(1 for r in v4_map.values() if r.get('cec') == 'PASS')}/{len(circuits)} PASS**",
        f"- `v4_step1 + dch` (EPFL) Post-Map `cec -n`: **{sum(1 for r in v4_epfl_dch.values() if r.get('cec') == 'PASS')}/{len(v4_epfl_dch)} PASS**",
        f"- Fallback rescues (`rebuildRank in (2, 3)`): **{sum(sum(1 for rk in r.get('ranks', []) if rk >= 2) for r in v4_map.values())}** rounds across **{sum(1 for r in v4_map.values() if any(rk >= 2 for rk in r.get('ranks', [])))}** circuits",
        "",
    ]

    for sname, cids in suite_defs:
        ms = {mk: summarize_method(cids, v3_rows, v4_map, mk) for mk in compare_keys}
        v4s = ms["v4_step1"]
        pair_vs = {
            "vs_v3_delay": pair_stats(v4s["_d_r"], ms["stageB_full"]["_d_r"]),
            "vs_v3_adp": pair_stats(v4s["_adp_r"], ms["stageB_full"]["_adp_r"]),
            "vs_stageA_delay": pair_stats(v4s["_d_r"], ms["stageA_fixed"]["_d_r"]),
            "vs_stageA_adp": pair_stats(v4s["_adp_r"], ms["stageA_fixed"]["_adp_r"]),
            "vs_menuGreedy_delay": pair_stats(v4s["_d_r"], ms["stageB_menu_greedy"]["_d_r"]),
            "vs_menuGreedy_adp": pair_stats(v4s["_adp_r"], ms["stageB_menu_greedy"]["_adp_r"]),
        }
        clean_ms = {mk: {k: v for k, v in d.items() if not k.startswith("_")} for mk, d in ms.items()}
        summary_out["suites"][sname] = {"n": len(cids), "methods": clean_ms, "v4_pairs": pair_vs}

        md += [
            f"## {sname} (N = {len(cids)})",
            "",
            "| Method | CEC | Delay GM | Delay Med | Area GM | ADP GM | `opt_s` | `e2e_s` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for mk in compare_keys:
            d = clean_ms[mk]
            md.append(
                f"| `{mk}` | `{d['cec_pass']}/{d['n']}` | `{d['delay_gm_pct']:+.2f}%` | `{d['delay_med_pct']:+.2f}%` | "
                f"`{d['area_gm_pct']:+.2f}%` | `{d['adp_gm_pct']:+.2f}%` | `{d['opt_s']:.1f}s` | `{d['e2e_s']:.1f}s` |"
            )
        p_v3d, p_v3a = pair_vs["vs_v3_delay"], pair_vs["vs_v3_adp"]
        p_ad, p_aa = pair_vs["vs_stageA_delay"], pair_vs["vs_stageA_adp"]
        p_mgd, p_mga = pair_vs["vs_menuGreedy_delay"], pair_vs["vs_menuGreedy_adp"]
        md += [
            "",
            f"- `v4_step1` vs `v3 stageB_full`: Delay `{p_v3d['W']}/{p_v3d['L']}/{p_v3d['T']}` (`p={p_v3d['p']:.2e}`), ADP `{p_v3a['W']}/{p_v3a['L']}/{p_v3a['T']}` (`p={p_v3a['p']:.2e}`)",
            f"- `v4_step1` vs `stageA_fixed`: Delay `{p_ad['W']}/{p_ad['L']}/{p_ad['T']}` (`p={p_ad['p']:.2e}`), ADP `{p_aa['W']}/{p_aa['L']}/{p_aa['T']}` (`p={p_aa['p']:.2e}`)",
            f"- `v4_step1` vs `stageB_menu_greedy`: Delay `{p_mgd['W']}/{p_mgd['L']}/{p_mgd['T']}` (`p={p_mgd['p']:.2e}`), ADP `{p_mga['W']}/{p_mga['L']}/{p_mga['T']}` (`p={p_mga['p']:.2e}`)",
            "",
        ]

    # 5) EPFL +dch comparison
    epfl_cids = [c["cid"] for c in circuits if c["suite"] == "EPFL"]
    d_dch = [v4_epfl_dch[c]["delay_ps"] / v3_rows[c]["orig_map"]["delay_ps"] for c in epfl_cids]
    a_dch = [v4_epfl_dch[c]["area"] / v3_rows[c]["orig_map"]["area"] for c in epfl_cids]
    adp_dch = [x * y for x, y in zip(d_dch, a_dch)]
    v3_dch_d = [v3_rows[c]["stageB_full_dch"]["delay_ps"] / v3_rows[c]["orig_map"]["delay_ps"] for c in epfl_cids]
    v3_dch_a = [v3_rows[c]["stageB_full_dch"]["area"] / v3_rows[c]["orig_map"]["area"] for c in epfl_cids]
    v3_dch_adp = [x * y for x, y in zip(v3_dch_d, v3_dch_a)]
    summary_out["epfl_dch"] = {
        "v3_full_dch": {
            "delay_gm_pct": (_gm(v3_dch_d) - 1.0) * 100.0,
            "area_gm_pct": (_gm(v3_dch_a) - 1.0) * 100.0,
            "adp_gm_pct": (_gm(v3_dch_adp) - 1.0) * 100.0,
        },
        "v4_step1_dch": {
            "cec_pass": sum(1 for c in epfl_cids if v4_epfl_dch[c].get("cec") == "PASS"),
            "delay_gm_pct": (_gm(d_dch) - 1.0) * 100.0,
            "delay_med_pct": (statistics.median(d_dch) - 1.0) * 100.0,
            "area_gm_pct": (_gm(a_dch) - 1.0) * 100.0,
            "adp_gm_pct": (_gm(adp_dch) - 1.0) * 100.0,
            "opt_s": sum(v4_epfl_dch[c]["opt_wall_s"] for c in epfl_cids),
            "e2e_s": sum(v4_epfl_dch[c]["e2e_s"] for c in epfl_cids),
            "vs_v3_dch_delay": pair_stats(d_dch, v3_dch_d),
            "vs_v3_dch_adp": pair_stats(adp_dch, v3_dch_adp),
        },
    }
    ed = summary_out["epfl_dch"]
    md += [
        "## EPFL (N = 19) `+dch` Comparison",
        "",
        "| Method | CEC | Delay GM | Area GM | ADP GM | `opt_s` | `e2e_s` |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| `v3 stageB_full + dch` | `19/19` | `{ed['v3_full_dch']['delay_gm_pct']:+.2f}%` | `{ed['v3_full_dch']['area_gm_pct']:+.2f}%` | `{ed['v3_full_dch']['adp_gm_pct']:+.2f}%` | — | — |",
        f"| `v4_step1 + dch` | `{ed['v4_step1_dch']['cec_pass']}/19` | `{ed['v4_step1_dch']['delay_gm_pct']:+.2f}%` | `{ed['v4_step1_dch']['area_gm_pct']:+.2f}%` | `{ed['v4_step1_dch']['adp_gm_pct']:+.2f}%` | `{ed['v4_step1_dch']['opt_s']:.1f}s` | `{ed['v4_step1_dch']['e2e_s']:.1f}s` |",
        "",
    ]

    with (out_dir / "step51_v4_results.jsonl").open("w") as f:
        for c in circuits:
            f.write(json.dumps(v4_map[c["cid"]]) + "\n")
    (out_dir / "step51_summary.json").write_text(json.dumps(summary_out, indent=2))
    (out_dir / "step51_report.md").write_text("\n".join(md))
    print("[step51] DONE! Report at", out_dir / "step51_report.md", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
