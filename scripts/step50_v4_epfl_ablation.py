#!/usr/bin/env python3
"""Step 50: Hard Gate 1 (fp64 --grad-check) + Hard Gate 2 (EPFL N=19 v4 Ablation & +dch).

Tests Stage B v4 upgrades on branch work/stageb-v4-tech-aware:
  Gate 1: Dual-temperature fp64 central FD --grad-check on 3 circuits with dual-slope Path 2
          (--fo-drive-knee 4.0 --fo-low-weight 0.25) AND --tech-area-cal --eta-cut 0.25.
          Must pass ALL 6 temperature points (< 1e-4) before running EPFL ablation.
  Gate 2: EPFL (N=19, excluding hyp) in Fast-GPU mode with 100% post-map `post_map.aig` `cec -n`
          and symmetric `opt_core_s` / `opt_wall_s` / `e2e_s`:
            - v3_ref      : --grad-lam-area 1.0 --fo-low-weight 1.0 --rebuild-top-k 1
            - v4_step1    : --rebuild-top-k 3 --rebuild-top-k-mode fallback --grad-lam-area 2.0 --fo-drive-knee 4.0 --fo-low-weight 0.25
            - v4_full     : v4_step1 + --tech-area-cal --eta-cut 0.25
            - v4_full_dch : v4_full + ABC dch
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

from scripts.step4_fanout_pilot import ABC_EVAL, LIB_ASAP7
from scripts.step5_longchain_panel import DS_ROOT
from scripts.step47_codex_unified_eval import (
    DEFAULT_ABC_CACHE,
    RLO_ROOT,
    _gm,
    _run_abc_timed_in_session,
    _wilcoxon_log_p,
    sha256_file,
)

CHECK_RE = re.compile(r"rw4b-grad CHECK \[([^\]]+)\]:.*?global_l2_rel_err=([0-9.eE+-]+).*?\[(PASS<1e-4|FAIL)\]")
SUMMARY_TOTAL_RE = re.compile(r"rw4b SUMMARY:.*?total=([0-9.]+)ms")
ROUND_RANK_RE = re.compile(r"rebuildRank=(\d+)")

BASE_B = "-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 -v 1"

METHODS = [
    ("v3_ref", f"{BASE_B} --grad-lam-area 1.0 --fo-low-weight 1.0 --rebuild-top-k 1", ""),
    ("v4_step1", f"{BASE_B} --grad-lam-area 2.0 --fo-drive-knee 4.0 --fo-low-weight 0.25 --rebuild-top-k 3 --rebuild-top-k-mode fallback", ""),
    ("v4_full", f"{BASE_B} --grad-lam-area 2.0 --fo-drive-knee 4.0 --fo-low-weight 0.25 --rebuild-top-k 3 --rebuild-top-k-mode fallback --tech-area-cal --eta-cut 0.25", ""),
    ("v4_full_dch", f"{BASE_B} --grad-lam-area 2.0 --fo-drive-knee 4.0 --fo-low-weight 0.25 --rebuild-top-k 3 --rebuild-top-k-mode fallback --tech-area-cal --eta-cut 0.25", "dch"),
]


def run_grad_check_gate(gpuls: Path, work_dir: Path) -> list[dict]:
    gate_aigs = [
        ("OpenABC/c1355_orig", DS_ROOT / "OpenABC" / "c1355_orig.aig"),
        ("OpenABC/c5315_orig", DS_ROOT / "OpenABC" / "c5315_orig.aig"),
        ("EPFL/arithmetic/sin", RLO_ROOT / "EPFL" / "arithmetic" / "sin.aig"),
    ]
    flags = (
        "-r 1 --joint-grad --steps 2 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 "
        "--grad-lam-area 2.0 --fo-drive-knee 4.0 --fo-low-weight 0.25 "
        "--tech-area-cal --eta-cut 0.25 --deterministic --grad-check -v 1"
    )
    results = []
    all_pass = True
    for name, aig in gate_aigs:
        out_aig = work_dir / "gate1" / f"{name.replace('/', '__')}.aig"
        out_aig.parent.mkdir(parents=True, exist_ok=True)
        cmd = f"read {aig}; rw4b {flags}; write {out_aig}"
        p = subprocess.run([str(gpuls), "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
        out = p.stdout or ""
        pts = [{"point": m.group(1), "rel_err": float(m.group(2)), "status": m.group(3)} for m in CHECK_RE.finditer(out)]
        ok = (p.returncode == 0 and len(pts) >= 2 and all(pt["status"] == "PASS<1e-4" for pt in pts))
        if not ok:
            all_pass = False
        results.append({"circuit": name, "rc": p.returncode, "points": pts, "passed": ok})
        print(f"[gate1] {name}: ok={ok} pts={pts}", flush=True)
        if not ok:
            print(out[-1200:], flush=True)
    if not all_pass:
        raise RuntimeError("HARD GATE 1 FAILED: --grad-check did not pass all temperature points < 1e-4")
    return results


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--gpuls", required=True, type=Path)
    parser.add_argument("--abc-cache", type=Path, default=DEFAULT_ABC_CACHE)
    parser.add_argument("--ref-summary", type=Path, default=None, help="Optional Job 66844 step50_summary.json to reuse v3_ref & v4_step1")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    out_dir = args.run / "output"
    work_dir = args.run / "work"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1) Hard Gate 1: fp64 --grad-check
    gate1 = run_grad_check_gate(args.gpuls, work_dir)
    print("[step50] HARD GATE 1 PASSED! Proceeding to EPFL (N=19) ablation...", flush=True)

    # 2) Collect EPFL N=19 (excluding hyp)
    epfl_circuits = []
    for sub in ["arithmetic", "random_control"]:
        for p in sorted((RLO_ROOT / "EPFL" / sub).glob("*.aig")):
            if p.stem == "hyp":
                continue
            epfl_circuits.append({
                "cid": f"EPFL/{sub}/{p.stem}",
                "sub": sub,
                "name": p.stem,
                "aig": str(p),
                "sha256": sha256_file(p),
            })
    print(f"[step50] Loaded {len(epfl_circuits)} EPFL circuits", flush=True)

    # 3) Load orig_map from permanent ABC cache (compute if missing)
    abc_sha = sha256_file(ABC_EVAL)
    lib_sha = sha256_file(LIB_ASAP7)
    cache_data = json.loads(args.abc_cache.read_text()) if args.abc_cache.is_file() else {}
    orig_map: dict[str, dict] = {}
    missing_orig = []
    for c in epfl_circuits:
        k = f"{abc_sha[:12]}:{lib_sha[:12]}:{c['sha256']}:orig_map"
        if k in cache_data and cache_data[k].get("delay_ps"):
            orig_map[c["cid"]] = cache_data[k]
        else:
            missing_orig.append(c)
    if missing_orig:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [
                ex.submit(_run_abc_timed_in_session, ("orig_map", c["cid"], c["aig"], c["aig"], "", str(work_dir / "orig" / c["name"])))
                for c in missing_orig
            ]
            for f in as_completed(futs):
                _, cid, res = f.result()
                orig_map[cid] = res

    # 4) Run GPU optimization (optionally reusing v3_ref & v4_step1 from --ref-summary)
    gpu_out: dict[str, dict[str, dict]] = {m[0]: {} for m in METHODS}
    reused_tags: set[str] = set()
    ref_summary_data = None
    if args.ref_summary and args.ref_summary.is_file():
        ref_summary_data = json.loads(args.ref_summary.read_text())
        per_c = {row["cid"]: row for row in ref_summary_data.get("per_circuit", [])}
        for rtag in ("v3_ref", "v4_step1"):
            if rtag in ref_summary_data.get("summaries", {}) and all(c["cid"] in per_c and rtag in per_c[c["cid"]] for c in epfl_circuits):
                for c in epfl_circuits:
                    cid = c["cid"]
                    o = orig_map[cid]
                    rr = per_c[cid][rtag]
                    gpu_out[rtag][cid] = {
                        "status": "OK",
                        "delay_ps": o["delay_ps"] * (1.0 + rr["delay_pct"] / 100.0),
                        "area": o["area"] * (1.0 + rr["area_pct"] / 100.0),
                        "cec": rr["cec"],
                        "ranks": rr.get("ranks", []),
                        "total_opt_s": 0.0,
                        "e2e_s": 0.0,
                    }
                reused_tags.add(rtag)
        print(f"[step50] Reused {sorted(reused_tags)} from {args.ref_summary}", flush=True)

    map_jobs = []
    for tag, flags, abc_flow in METHODS:
        if tag in reused_tags:
            continue
        if tag == "v4_full_dch":
            for c in epfl_circuits:
                cid = c["cid"]
                base = dict(gpu_out["v4_full"][cid])
                gpu_out[tag][cid] = base
                if base["status"] == "OK":
                    map_jobs.append((tag, cid, base["out_aig"], c["aig"], abc_flow, str(work_dir / "map" / tag / c["name"])))
            continue
        t0 = time.perf_counter()
        for c in epfl_circuits:
            cid = c["cid"]
            out_aig = work_dir / "aigs" / tag / f"{c['name']}.aig"
            res = run_gpuls(args.gpuls, Path(c["aig"]), out_aig, flags)
            res["out_aig"] = str(out_aig)
            gpu_out[tag][cid] = res
            if res["status"] == "OK":
                map_jobs.append((tag, cid, str(out_aig), c["aig"], abc_flow, str(work_dir / "map" / tag / c["name"])))
        print(f"[step50] GPU {tag} done in {time.perf_counter() - t0:.1f}s", flush=True)

    # 5) Parallel ABC map + 100% post-map CEC
    t_map = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_abc_timed_in_session, job) for job in map_jobs]
        for f in as_completed(futs):
            tag, cid, mres = f.result()
            rec = gpu_out[tag][cid]
            abc_opt_s = float(mres.get("opt_core_s") or 0.0)
            abc_e2e_s = float(mres.get("e2e_abc_s") or 0.0)
            rec.update({
                "delay_ps": mres.get("delay_ps"),
                "area": mres.get("area"),
                "cec": mres.get("cec", "ERROR"),
                "abc_opt_s": abc_opt_s,
                "abc_e2e_s": abc_e2e_s,
                "total_opt_s": rec.get("opt_wall_s", 0.0) + abc_opt_s,
                "e2e_s": rec.get("opt_wall_s", 0.0) + abc_e2e_s,
            })
    print(f"[step50] ABC map+post-map-CEC done in {time.perf_counter() - t_map:.1f}s", flush=True)

    # 6) Summarize & write report
    cids = [c["cid"] for c in epfl_circuits]
    summaries = {}
    ref_d = [gpu_out["v3_ref"][c]["delay_ps"] / orig_map[c]["delay_ps"] for c in cids]
    ref_adp = [
        (gpu_out["v3_ref"][c]["delay_ps"] * gpu_out["v3_ref"][c]["area"]) / (orig_map[c]["delay_ps"] * orig_map[c]["area"])
        for c in cids
    ]
    for tag, _, _ in METHODS:
        recs = gpu_out[tag]
        d_r = [recs[c]["delay_ps"] / orig_map[c]["delay_ps"] for c in cids]
        a_r = [recs[c]["area"] / orig_map[c]["area"] for c in cids]
        adp_r = [x * y for x, y in zip(d_r, a_r)]
        cec_ok = sum(1 for c in cids if recs[c].get("cec") == "PASS")
        wd = sum(1 for x, y in zip(d_r, ref_d) if x < y * (1.0 - 1e-6))
        ld = sum(1 for x, y in zip(d_r, ref_d) if x > y * (1.0 + 1e-6))
        wa = sum(1 for x, y in zip(adp_r, ref_adp) if x < y * (1.0 - 1e-6))
        la = sum(1 for x, y in zip(adp_r, ref_adp) if x > y * (1.0 + 1e-6))
        summaries[tag] = {
            "n": len(cids),
            "cec_pass": cec_ok,
            "delay_gm_pct": (_gm(d_r) - 1.0) * 100.0,
            "delay_med_pct": (statistics.median(d_r) - 1.0) * 100.0,
            "area_gm_pct": (_gm(a_r) - 1.0) * 100.0,
            "adp_gm_pct": (_gm(adp_r) - 1.0) * 100.0,
            "opt_s": ref_summary_data["summaries"][tag]["opt_s"] if tag in reused_tags else sum(recs[c]["total_opt_s"] for c in cids),
            "e2e_s": ref_summary_data["summaries"][tag]["e2e_s"] if tag in reused_tags else sum(recs[c]["e2e_s"] for c in cids),
            "vs_v3_delay": {"W": wd, "L": ld, "T": len(cids) - wd - ld, "p": _wilcoxon_log_p(d_r, ref_d)},
            "vs_v3_adp": {"W": wa, "L": la, "T": len(cids) - wa - la, "p": _wilcoxon_log_p(adp_r, ref_adp)},
        }

    md = [
        "# Step 50: Stage B v4 Tech-Aware & Dual-Slope Path 2 — EPFL (N=19) Ablation",
        "",
        "## Hard Gate 1: fp64 `--grad-check` (Dual-Slope Path 2 + `--tech-area-cal`)",
        "",
    ]
    for g in gate1:
        pts_s = ", ".join(f"{pt['point']}={pt['rel_err']:.2e} [{pt['status']}]" for pt in g["points"])
        md.append(f"- `{g['circuit']}`: **{pts_s}**")

    md += [
        "",
        "## Hard Gate 2: EPFL (N=19) Summary (100% Post-Map `post_map.aig` `cec -n`)",
        "",
        "| Config | CEC | Delay GM | Delay Med | Area GM | ADP GM | vs `v3_ref` Delay (W/L/T, p) | vs `v3_ref` ADP (W/L/T, p) | `opt_s` | `e2e_s` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, _, _ in METHODS:
        s = summaries[tag]
        vd, va = s["vs_v3_delay"], s["vs_v3_adp"]
        md.append(
            f"| `{tag}` | `{s['cec_pass']}/{s['n']}` | `{s['delay_gm_pct']:+.2f}%` | `{s['delay_med_pct']:+.2f}%` | "
            f"`{s['area_gm_pct']:+.2f}%` | `{s['adp_gm_pct']:+.2f}%` | "
            f"`{vd['W']}/{vd['L']}/{vd['T']}` (`{vd['p']:.2e}`) | `{va['W']}/{va['L']}/{va['T']}` (`{va['p']:.2e}`) | "
            f"`{s['opt_s']:.2f}s` | `{s['e2e_s']:.2f}s` |"
        )

    md += [
        "",
        "### Per-Circuit Comparison (EPFL N=19: Delay% / Area% / ADP% vs `orig_map`)",
        "",
        "| Circuit | `v3_ref` (D / A / ADP) | `v4_step1` (D / A / ADP) | `v4_full` (D / A / ADP) | `v4_full_dch` (D / A / ADP) |",
        "|---|---|---|---|---|",
    ]
    per_circuit = []
    for c in epfl_circuits:
        cid = c["cid"]
        o = orig_map[cid]
        row = {"cid": cid}
        cells = []
        for tag, _, _ in METHODS:
            r = gpu_out[tag][cid]
            dp = (r["delay_ps"] / o["delay_ps"] - 1.0) * 100.0
            ap = (r["area"] / o["area"] - 1.0) * 100.0
            adpp = ((r["delay_ps"] * r["area"]) / (o["delay_ps"] * o["area"]) - 1.0) * 100.0
            row[tag] = {"delay_pct": dp, "area_pct": ap, "adp_pct": adpp, "cec": r["cec"], "ranks": r.get("ranks", [])}
            cells.append(f"`{dp:+.1f}% / {ap:+.1f}% / {adpp:+.1f}%`")
        per_circuit.append(row)
        md.append(f"| `{cid}` | " + " | ".join(cells) + " |")

    (out_dir / "step50_summary.json").write_text(json.dumps({"gate1": gate1, "summaries": summaries, "per_circuit": per_circuit}, indent=2))
    (out_dir / "step50_epfl_report.md").write_text("\n".join(md) + "\n")
    print("[step50] DONE! Report at", out_dir / "step50_epfl_report.md", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
