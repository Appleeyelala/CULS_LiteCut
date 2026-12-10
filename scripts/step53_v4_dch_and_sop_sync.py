#!/usr/bin/env python3
"""Step 53: Final v4_knee_lam1 Synchronization for Paper Freeze (stageb-v4-submission-ready).

Modes:
  --mode cpu_dch (0 GPU, 16 CPU):
    1) ALL_161_DEDUP (170 valid non-forgeEDA circuits): reuses Job 66881 `v4_knee_lam1`
       rewritten AIGs and runs ABC `dch; map; topo; stime -p` + 100% post-map `cec -n`.
    2) EPFL (N=19) `Bare Stage B (v4_knee_lam1) + dch` under Job 66886 SOP showdown
       protocol (`st; dch; map; topo; stime -p` + post-map `cec -n`).
  --mode gpu_sop (1 GPU, 16 CPU):
    3) EPFL (N=19) `SOP + Stage B (v4_knee_lam1)`: reuses Job 66886 `pre_sop_aig/*.aig`,
       runs locked `v4_knee_lam1` on GPU + `st; dch; map; topo; stime -p` + post-map `cec -n`.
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
JOB66881_RUN = Path(
    "/data/wushangge/CULS_LiteCut/runs/20261203T095348Z-step51b-v4-knee-lam1-all161-f060abfa"
)
JOB66886_OUT = Path(
    "/data/wushangge/E-morphic/runs/20261203T0955Z-epfl19-sop-showdown/output"
)
GPULS_V4_LOCKED = Path(
    "/data/wushangge/CULS_LiteCut/runs/20261203T100539Z-step52-v4-itc99-blind-cda618de/build/gpuls"
)

V4_LOCKED_FLAGS = (
    "-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 "
    "--grad-lam-area 1.0 --fo-drive-knee 4.0 --fo-low-weight 0.25 "
    "--rebuild-top-k 3 --rebuild-top-k-mode fallback -v 1"
)

SUMMARY_TOTAL_RE = re.compile(r"rw4b SUMMARY:.*?total=([0-9.]+)ms")


def run_gpuls(gpuls: Path, aig_in: Path, aig_out: Path, flags: str) -> dict:
    aig_out.parent.mkdir(parents=True, exist_ok=True)
    cmd = f"read {aig_in}; rw4b {flags}; write {aig_out}"
    t0 = time.perf_counter()
    p = subprocess.run([str(gpuls), "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
    wall_s = time.perf_counter() - t0
    out = p.stdout or ""
    if p.returncode != 0 or not aig_out.is_file():
        return {"status": "GPULS_ERR", "gpuls_wall_s": wall_s, "gpuls_core_s": wall_s, "error": out[-300:]}
    m_tot = SUMMARY_TOTAL_RE.search(out)
    core_s = float(m_tot.group(1)) / 1000.0 if m_tot else wall_s
    return {"status": "OK", "gpuls_wall_s": wall_s, "gpuls_core_s": core_s}


def pair_stats(r_m: list[float], r_ref: list[float]) -> dict:
    w = sum(1 for x, y in zip(r_m, r_ref) if x < y * (1.0 - 1e-6))
    l = sum(1 for x, y in zip(r_m, r_ref) if x > y * (1.0 + 1e-6))
    return {"W": w, "L": l, "T": len(r_m) - w - l, "p": _wilcoxon_log_p(r_m, r_ref)}


def run_cpu_dch(out_dir: Path, work_dir: Path, workers: int) -> int:
    # 1) Load Job 66750 circuits & Job 66881 v4_knee_lam1 AIGs
    v3_rows: dict[str, dict] = {}
    with V3_RESULTS_JSONL.open() as f:
        for line in f:
            row = json.loads(line)
            v3_rows[row["cid"]] = row

    v4_base: dict[str, dict] = {}
    with (JOB66881_RUN / "output" / "step51_v4_results.jsonl").open() as f:
        for line in f:
            rec = json.loads(line)
            v4_base[rec["cid"]] = rec

    cids_all = sorted(v4_base.keys())
    print(f"[step53-cpu] Loaded {len(cids_all)} v4_knee_lam1 rewritten AIGs from Job 66881", flush=True)

    # Queue 170 `dch` jobs (ALL_161_DEDUP) + 19 `st; dch` jobs (EPFL Bare Stage B under SOP showdown protocol)
    jobs = []
    for cid in cids_all:
        aig_in = v4_base[cid]["out_aig"]
        orig_aig = v3_rows[cid]["aig"]
        safe = cid.replace("/", "__")
        jobs.append(("v4_dch", cid, aig_in, orig_aig, "dch", str(work_dir / "v4_dch" / safe)))
        if v3_rows[cid]["suite"] == "EPFL":
            jobs.append(("bare_sop_dch", cid, aig_in, orig_aig, "st; dch", str(work_dir / "bare_sop_dch" / safe)))

    res_v4_dch: dict[str, dict] = {}
    res_bare_sop: dict[str, dict] = {}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_abc_timed_in_session, j) for j in jobs]
        done = 0
        for f in as_completed(futs):
            tag, cid, mres = f.result()
            gpuls_wall_s = float(v4_base[cid].get("opt_wall_s") or 0.0)
            gpuls_core_s = float(v4_base[cid].get("opt_core_s") or 0.0)
            abc_opt_s = float(mres.get("opt_core_s") or 0.0)
            abc_e2e_s = float(mres.get("e2e_abc_s") or 0.0)
            rec = {
                "cid": cid,
                "status": mres.get("status", "OK"),
                "cec": mres.get("cec", "ERROR"),
                "delay_ps": mres.get("delay_ps"),
                "area": mres.get("area"),
                "gpuls_wall_s": gpuls_wall_s,
                "gpuls_core_s": gpuls_core_s,
                "dch_s": abc_opt_s,
                "abc_e2e_s": abc_e2e_s,
                "opt_s": gpuls_wall_s + abc_opt_s,
                "e2e_s": gpuls_wall_s + abc_e2e_s,
            }
            if tag == "v4_dch":
                res_v4_dch[cid] = rec
            else:
                res_bare_sop[cid] = rec
            done += 1
            if done % 40 == 0 or done == len(jobs):
                print(f"[step53-cpu] Done {done}/{len(jobs)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Summarize ALL_161_DEDUP & 4 sub-suites
    suite_defs = [
        ("ALL_161_DEDUP", [c for c in cids_all if not v3_rows[c].get("dup_of_ace", False)]),
        ("STD4", [c for c in cids_all if v3_rows[c]["suite"] in ("ACE", "OpenABC", "iwls2022", "iwls2024")]),
        ("EPFL", [c for c in cids_all if v3_rows[c]["suite"] == "EPFL"]),
        ("ISCAS89", [c for c in cids_all if v3_rows[c]["suite"] == "iscas89"]),
        ("Ext24", [c for c in cids_all if v3_rows[c]["suite"] == "Ext24"]),
    ]

    summary = {}
    md = [
        "# Step 53a: `v4_knee_lam1 + dch` Full Non-`forgeEDA` Summary (`ALL_161_DEDUP`)",
        "",
        f"- Post-Map `post_map.aig` `cec -n`: **{sum(1 for r in res_v4_dch.values() if r['cec'] == 'PASS')}/{len(cids_all)} PASS**",
        f"- EPFL `Bare Stage B (v4_knee_lam1) + st;dch`: **{sum(1 for r in res_bare_sop.values() if r['cec'] == 'PASS')}/{len(res_bare_sop)} PASS**",
        "",
        "| Suite | N | Method | CEC | Delay GM | Delay Med | Area GM | ADP GM | `opt_s` | `e2e_s` |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sname, scids in suite_defs:
        def _agg(src_map, is_v3=False):
            dr, ar, adpr = [], [], []
            opt_s, e2e_s, cec_ok = 0.0, 0.0, 0
            for c in scids:
                o = v3_rows[c]["orig_map"]
                r = v3_rows[c][src_map] if is_v3 else src_map[c]
                dr.append(r["delay_ps"] / o["delay_ps"])
                ar.append(r["area"] / o["area"])
                adpr.append((r["delay_ps"] * r["area"]) / (o["delay_ps"] * o["area"]))
                if r.get("cec") == "PASS":
                    cec_ok += 1
                opt_s += float(r.get("opt_s", r.get("opt_wall_s", r.get("opt_core_s", 0.0))) or 0.0)
                e2e_s += float(r.get("e2e_s", 0.0) or 0.0)
            return {
                "n": len(scids), "cec_pass": cec_ok,
                "delay_gm_pct": (_gm(dr) - 1.0) * 100.0,
                "delay_med_pct": (statistics.median(dr) - 1.0) * 100.0,
                "area_gm_pct": (_gm(ar) - 1.0) * 100.0,
                "adp_gm_pct": (_gm(adpr) - 1.0) * 100.0,
                "opt_s": opt_s, "e2e_s": e2e_s, "_dr": dr, "_adpr": adpr,
            }
        s_v4d = _agg(res_v4_dch, False)
        s_v3d = _agg("stageB_full_dch", True)
        s_ad = _agg("stageA_dch", True)
        s_rd = _agg("abc_resyn2_dch", True)
        summary[sname] = {
            "v4_knee_lam1_dch": {k: v for k, v in s_v4d.items() if not k.startswith("_")},
            "v3_full_dch": {k: v for k, v in s_v3d.items() if not k.startswith("_")},
            "stageA_dch": {k: v for k, v in s_ad.items() if not k.startswith("_")},
            "abc_resyn2_dch": {k: v for k, v in s_rd.items() if not k.startswith("_")},
            "v4d_vs_v3d_delay": pair_stats(s_v4d["_dr"], s_v3d["_dr"]),
            "v4d_vs_v3d_adp": pair_stats(s_v4d["_adpr"], s_v3d["_adpr"]),
            "v4d_vs_stageAd_delay": pair_stats(s_v4d["_dr"], s_ad["_dr"]),
            "v4d_vs_stageAd_adp": pair_stats(s_v4d["_adpr"], s_ad["_adpr"]),
        }
        for lbl, d in [("abc_resyn2_dch", s_rd), ("stageA_dch", s_ad), ("v3_full_dch", s_v3d), ("v4_knee_lam1_dch", s_v4d)]:
            md.append(
                f"| `{sname}` | {d['n']} | `{lbl}` | `{d['cec_pass']}/{d['n']}` | "
                f"`{d['delay_gm_pct']:+.2f}%` | `{d['delay_med_pct']:+.2f}%` | "
                f"`{d['area_gm_pct']:+.2f}%` | `{d['adp_gm_pct']:+.2f}%` | `{d['opt_s']:.1f}s` | `{d['e2e_s']:.1f}s` |"
            )

    (out_dir / "v4_dch_per_circuit.json").write_text(json.dumps(res_v4_dch, indent=2))
    (out_dir / "bare_sop_dch_per_circuit.json").write_text(json.dumps(res_bare_sop, indent=2))
    (out_dir / "v4_dch_summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "v4_dch_report.md").write_text("\n".join(md) + "\n")
    print("[step53-cpu] DONE! Wrote", out_dir / "v4_dch_report.md", flush=True)
    return 0


def run_gpu_sop(out_dir: Path, work_dir: Path, gpuls: Path, bare_sop_json: Path | None, workers: int) -> int:
    sop_rows = json.loads((JOB66886_OUT / "epfl19_sop_showdown.json").read_text())
    v3_rows: dict[str, dict] = {}
    with V3_RESULTS_JSONL.open() as f:
        for line in f:
            row = json.loads(line)
            v3_rows[row["cid"]] = row

    bare_sop_map = json.loads(bare_sop_json.read_text()) if bare_sop_json and bare_sop_json.is_file() else {}

    # 1) Run locked v4_knee_lam1 on all 19 pre_sop_aig files on GPU
    sop_v4_gpu: dict[str, dict] = {}
    map_jobs = []
    t_gpu = time.perf_counter()
    for row in sop_rows:
        cid = row["cid"]
        safe = cid.replace("/", "__")
        pre_aig = JOB66886_OUT / "pre_sop_aig" / f"{safe}.aig"
        out_aig = work_dir / "sop_v4_aig" / f"{safe}.aig"
        res = run_gpuls(gpuls, pre_aig, out_aig, V4_LOCKED_FLAGS)
        res["pre_sop_s"] = float(row["SOP_Baseline"].get("pre_sop_s") or 0.0)
        res["out_aig"] = str(out_aig)
        sop_v4_gpu[cid] = res
        if res["status"] == "OK":
            map_jobs.append(("sop_v4", cid, str(out_aig), v3_rows[cid]["aig"], "st; dch", str(work_dir / "sop_v4_map" / safe)))
    print(f"[step53-gpu] GPU SOP + v4_knee_lam1 (19 circuits) done in {time.perf_counter() - t_gpu:.1f}s", flush=True)

    # 2) Parallel ABC `st; dch; map; topo; stime -p` + post-map `cec -n` vs orig.aig
    t_map = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_abc_timed_in_session, j) for j in map_jobs]
        for f in as_completed(futs):
            _, cid, mres = f.result()
            rec = sop_v4_gpu[cid]
            dch_s = float(mres.get("opt_core_s") or 0.0)
            abc_e2e_s = float(mres.get("e2e_abc_s") or 0.0)
            rec.update({
                "status": mres.get("status", "OK"),
                "cec": mres.get("cec", "ERROR"),
                "delay_ps": mres.get("delay_ps"),
                "area": mres.get("area"),
                "dch_s": dch_s,
                "abc_e2e_s": abc_e2e_s,
                "extra_opt_s": rec["gpuls_wall_s"] + dch_s,
                "total_e2e_s": rec["pre_sop_s"] + rec["gpuls_wall_s"] + abc_e2e_s,
            })
    print(f"[step53-gpu] ABC map+post-map-CEC done in {time.perf_counter() - t_map:.1f}s", flush=True)

    # 3) Build updated N=13 (strict common with E-morphic) and N=17 (strict common with SOP_Baseline) tables
    n13_rows = [
        r for r in sop_rows
        if r["SOP_Baseline"].get("cec") == "PASS"
        and r["SOP_Emorphic"].get("cec") == "PASS"
        and sop_v4_gpu[r["cid"]].get("cec") == "PASS"
    ]
    n17_rows = [
        r for r in sop_rows
        if r["SOP_Baseline"].get("cec") == "PASS"
        and sop_v4_gpu[r["cid"]].get("cec") == "PASS"
    ]

    def summarize_subset(sub_rows: list[dict], include_emorphic: bool) -> list[dict]:
        methods = [("SOP_Baseline", lambda r: r["SOP_Baseline"])]
        if include_emorphic:
            methods.append(("SOP + E-morphic", lambda r: r["SOP_Emorphic"]))
        methods.append(("SOP + Stage B (v4_knee_lam1)", lambda r: sop_v4_gpu[r["cid"]]))
        if bare_sop_map:
            methods.append(("Bare Stage B (v4_knee_lam1) + dch", lambda r: bare_sop_map[r["cid"]]))
        methods.append(("Bare Stage B (v3) + dch", lambda r: r["stageB_v3_dch"]))

        base_d = [r["SOP_Baseline"]["delay_ps"] for r in sub_rows]
        base_a = [r["SOP_Baseline"]["area"] for r in sub_rows]
        orig_d = [r["orig_map"]["delay_ps"] for r in sub_rows]
        orig_a = [r["orig_map"]["area"] for r in sub_rows]

        out = []
        for name, getter in methods:
            ds = [getter(r)["delay_ps"] for r in sub_rows]
            as_ = [getter(r)["area"] for r in sub_rows]
            dr_sop = [d / b for d, b in zip(ds, base_d)]
            ar_sop = [a / b for a, b in zip(as_, base_a)]
            adp_sop = [x * y for x, y in zip(dr_sop, ar_sop)]
            dr_orig = [d / o for d, o in zip(ds, orig_d)]
            ar_orig = [a / o for a, o in zip(as_, orig_a)]
            adp_orig = [x * y for x, y in zip(dr_orig, ar_orig)]
            ps = pair_stats(dr_sop, [1.0] * len(sub_rows))
            extra_s = sum(
                float(
                    getter(r).get("extra_opt_s")
                    or getter(r).get("opt_s")
                    or getter(r).get("opt_wall_s")
                    or getter(r).get("opt_core_s")
                    or 0.0
                )
                for r in sub_rows
            )
            e2e_s = sum(float(getter(r).get("total_e2e_s", getter(r).get("e2e_s", 0.0)) or 0.0) for r in sub_rows)
            out.append({
                "method": name, "n": len(sub_rows),
                "vs_sop_delay_gm_pct": (_gm(dr_sop) - 1.0) * 100.0,
                "vs_sop_area_gm_pct": (_gm(ar_sop) - 1.0) * 100.0,
                "vs_sop_adp_gm_pct": (_gm(adp_sop) - 1.0) * 100.0,
                "vs_orig_delay_gm_pct": (_gm(dr_orig) - 1.0) * 100.0,
                "vs_orig_area_gm_pct": (_gm(ar_orig) - 1.0) * 100.0,
                "vs_orig_adp_gm_pct": (_gm(adp_orig) - 1.0) * 100.0,
                "vs_sop_wlt": ps,
                "extra_opt_s": extra_s,
                "total_e2e_s": e2e_s,
            })
        return out

    s13 = summarize_subset(n13_rows, True)
    s17 = summarize_subset(n17_rows, False)

    md = [
        "# Step 53b: EPFL SOP Showdown Synchronized to `v4_knee_lam1`",
        "",
        f"- `SOP + Stage B (v4_knee_lam1)` Post-Map `cec -n`: **{sum(1 for r in sop_v4_gpu.values() if r.get('cec') == 'PASS')}/19 PASS**",
        f"- Strict common subsets: **N = {len(n13_rows)}** (with `SOP + E-morphic`), **N = {len(n17_rows)}** (with `SOP_Baseline`)",
        "",
        f"## N = {len(n13_rows)} (Strict Common with `SOP + E-morphic`)",
        "",
        "| Method | vs `SOP_Base` D | vs `SOP_Base` A | vs `SOP_Base` ADP | vs `orig` D | vs `orig` A | vs `orig` ADP | vs `SOP_Base` W/L/T (p) | `extra_opt_s` | `total_e2e_s` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in s13:
        w = s["vs_sop_wlt"]
        md.append(
            f"| `{s['method']}` | `{s['vs_sop_delay_gm_pct']:+.2f}%` | `{s['vs_sop_area_gm_pct']:+.2f}%` | `{s['vs_sop_adp_gm_pct']:+.2f}%` | "
            f"`{s['vs_orig_delay_gm_pct']:+.2f}%` | `{s['vs_orig_area_gm_pct']:+.2f}%` | `{s['vs_orig_adp_gm_pct']:+.2f}%` | "
            f"`{w['W']}/{w['L']}/{w['T']}` (`{w['p']:.2e}`) | `{s['extra_opt_s']:.1f}s` | `{s['total_e2e_s']:.1f}s` |"
        )
    md += [
        "",
        f"## N = {len(n17_rows)} (Strict Common with `SOP_Baseline`)",
        "",
        "| Method | vs `SOP_Base` D | vs `SOP_Base` A | vs `SOP_Base` ADP | vs `orig` D | vs `orig` A | vs `orig` ADP | vs `SOP_Base` W/L/T (p) | `extra_opt_s` | `total_e2e_s` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in s17:
        w = s["vs_sop_wlt"]
        md.append(
            f"| `{s['method']}` | `{s['vs_sop_delay_gm_pct']:+.2f}%` | `{s['vs_sop_area_gm_pct']:+.2f}%` | `{s['vs_sop_adp_gm_pct']:+.2f}%` | "
            f"`{s['vs_orig_delay_gm_pct']:+.2f}%` | `{s['vs_orig_area_gm_pct']:+.2f}%` | `{s['vs_orig_adp_gm_pct']:+.2f}%` | "
            f"`{w['W']}/{w['L']}/{w['T']}` (`{w['p']:.2e}`) | `{s['extra_opt_s']:.1f}s` | `{s['total_e2e_s']:.1f}s` |"
        )

    (out_dir / "sop_v4_per_circuit.json").write_text(json.dumps(sop_v4_gpu, indent=2))
    (out_dir / "sop_v4_summary.json").write_text(json.dumps({"n13": s13, "n17": s17}, indent=2))
    (out_dir / "sop_v4_report.md").write_text("\n".join(md) + "\n")
    print("[step53-gpu] DONE! Wrote", out_dir / "sop_v4_report.md", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["cpu_dch", "gpu_sop"], required=True)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--gpuls", type=Path, default=GPULS_V4_LOCKED)
    parser.add_argument("--bare-sop-json", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    out_dir = args.run / "output"
    work_dir = args.run / "work"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "cpu_dch":
        return run_cpu_dch(out_dir, work_dir, args.workers)
    return run_gpu_sop(out_dir, work_dir, args.gpuls, args.bare_sop_json, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
