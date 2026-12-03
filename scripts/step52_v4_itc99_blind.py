#!/usr/bin/env python3
"""Step 52: Locked Stage B v4 One-Shot Blind Test on ITC'99 (N = 28).

Evaluates locked Stage B v4 default (`--grad-lam-area 1.0 --fo-drive-knee 4.0 --fo-low-weight 0.25
--rebuild-top-k 3 --rebuild-top-k-mode fallback`, Fast-GPU, 100% post-map `post_map.aig` `cec -n`,
symmetric `opt_s` & `e2e_s`) as:
  - `v4_full`
  - `v4_full_dch`
  - `stageA_fixed` & `stageB_menu_greedy` & `v3_full` (re-evaluated on same binary/node for exact paired p-values!)
while reusing permanent ABC baselines (`orig_map`, `abc_resyn2`, `abc_dch`, `abc_resyn2_dch`) from
`/data/wushangge/CULS_LiteCut/assets/baseline_cache/non_forgeeda_abc_baselines_v1.json`.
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
from scripts.step47_codex_unified_eval import (
    DEFAULT_ABC_CACHE,
    STAGE_A_FLAGS,
    STAGE_B_MENU_GREEDY_FLAGS,
    _gm,
    _run_abc_timed_in_session,
    _wilcoxon_log_p,
    sha256_file,
)

ITC99_AIG_DIR = Path(
    "/data/wushangge/CULS_LiteCut/runs/20261202T092852Z-step48-pareto-itc99-blind-8afefc68/output/itc99_comb_aig"
)

V3_FULL_FLAGS = (
    "-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 "
    "--grad-lam-area 1.0 --fo-low-weight 1.0 --rebuild-top-k 1 -v 1"
)
V4_FULL_FLAGS = (
    "-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 "
    "--grad-lam-area 1.0 --fo-drive-knee 4.0 --fo-low-weight 0.25 "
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


def pair_stats(r_m: list[float], r_ref: list[float]) -> dict:
    w = sum(1 for x, y in zip(r_m, r_ref) if x < y * (1.0 - 1e-6))
    l = sum(1 for x, y in zip(r_m, r_ref) if x > y * (1.0 + 1e-6))
    return {"W": w, "L": l, "T": len(r_m) - w - l, "p": _wilcoxon_log_p(r_m, r_ref)}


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

    circuits = []
    for p in sorted(ITC99_AIG_DIR.glob("*.aig")):
        circuits.append({"cid": f"ITC99/{p.stem}", "name": p.stem, "aig": str(p), "sha256": sha256_file(p)})
    print(f"[step52] Loaded {len(circuits)} ITC'99 combinational circuits", flush=True)

    abc_sha = sha256_file(ABC_EVAL)
    lib_sha = sha256_file(LIB_ASAP7)
    cache_raw = json.loads(args.abc_cache.read_text()) if args.abc_cache.is_file() else {}
    cache_entries = cache_raw.get("entries", cache_raw)

    abc_tags = ["orig_map", "abc_resyn2", "abc_dch", "abc_resyn2_dch"]
    results: dict[str, dict[str, dict]] = {t: {} for t in abc_tags}
    for t in abc_tags:
        for c in circuits:
            k = f"{t}||{c['sha256']}"
            if k in cache_entries and cache_entries[k].get("delay_ps"):
                rec = dict(cache_entries[k])
                rec["opt_wall_s"] = float(rec.get("opt_core_s") or 0.0)
                rec["e2e_s"] = float(rec.get("e2e_abc_s") or rec.get("e2e_s") or 0.0)
                results[t][c["cid"]] = rec
            else:
                raise RuntimeError(f"Missing cached ABC baseline {k} for {c['cid']}")
    print("[step52] Loaded all 4 cached ABC baselines for 28/28 ITC'99 circuits", flush=True)

    gpu_specs = [
        ("stageA_fixed", STAGE_A_FLAGS, ""),
        ("stageB_menu_greedy", STAGE_B_MENU_GREEDY_FLAGS, ""),
        ("v3_full", V3_FULL_FLAGS, ""),
        ("v4_full", V4_FULL_FLAGS, ""),
        ("v4_full_dch", V4_FULL_FLAGS, "dch"),
    ]
    map_jobs = []
    for tag, flags, abc_flow in gpu_specs:
        results[tag] = {}
        if tag == "v4_full_dch":
            for c in circuits:
                cid = c["cid"]
                base = dict(results["v4_full"][cid])
                results[tag][cid] = base
                map_jobs.append((tag, cid, base["out_aig"], c["aig"], abc_flow, str(work_dir / "map" / tag / c["name"])))
            continue
        t0 = time.perf_counter()
        for c in circuits:
            cid = c["cid"]
            out_aig = work_dir / "aigs" / tag / f"{c['name']}.aig"
            res = run_gpuls(args.gpuls, Path(c["aig"]), out_aig, flags)
            res["out_aig"] = str(out_aig)
            results[tag][cid] = res
            if res["status"] == "OK":
                map_jobs.append((tag, cid, str(out_aig), c["aig"], abc_flow, str(work_dir / "map" / tag / c["name"])))
        print(f"[step52] GPU {tag} done in {time.perf_counter() - t0:.1f}s", flush=True)

    t_map = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_abc_timed_in_session, job) for job in map_jobs]
        for f in as_completed(futs):
            tag, cid, mres = f.result()
            rec = results[tag][cid]
            abc_opt_s = float(mres.get("opt_core_s") or 0.0)
            abc_e2e_s = float(mres.get("e2e_abc_s") or 0.0)
            rec.update({
                "delay_ps": mres.get("delay_ps"),
                "area": mres.get("area"),
                "cec": mres.get("cec", "ERROR"),
                "opt_wall_s": rec.get("opt_wall_s", 0.0) + abc_opt_s,
                "e2e_s": rec.get("opt_wall_s", 0.0) + abc_e2e_s,
            })
    print(f"[step52] ABC map+post-map-CEC done in {time.perf_counter() - t_map:.1f}s", flush=True)

    cids = [c["cid"] for c in circuits]
    orig = results["orig_map"]
    order = ["abc_resyn2", "abc_dch", "abc_resyn2_dch", "stageA_fixed", "stageB_menu_greedy", "v3_full", "v4_full", "v4_full_dch"]
    ratios = {}
    summary = {}
    for tag in order:
        d_r = [results[tag][c]["delay_ps"] / orig[c]["delay_ps"] for c in cids]
        a_r = [results[tag][c]["area"] / orig[c]["area"] for c in cids]
        adp_r = [x * y for x, y in zip(d_r, a_r)]
        ratios[tag] = (d_r, adp_r)
        summary[tag] = {
            "n": len(cids),
            "cec_pass": sum(1 for c in cids if results[tag][c].get("cec") == "PASS"),
            "delay_gm_pct": (_gm(d_r) - 1.0) * 100.0,
            "delay_med_pct": (statistics.median(d_r) - 1.0) * 100.0,
            "area_gm_pct": (_gm(a_r) - 1.0) * 100.0,
            "adp_gm_pct": (_gm(adp_r) - 1.0) * 100.0,
            "wins_orig": sum(1 for x in d_r if x < 1.0 - 1e-6),
            "opt_s": sum(results[tag][c]["opt_wall_s"] for c in cids),
            "e2e_s": sum(results[tag][c]["e2e_s"] for c in cids),
        }

    v4_d, v4_a = ratios["v4_full"]
    pairs = {
        "v4_vs_v3_delay": pair_stats(v4_d, ratios["v3_full"][0]),
        "v4_vs_v3_adp": pair_stats(v4_a, ratios["v3_full"][1]),
        "v4_vs_stageA_delay": pair_stats(v4_d, ratios["stageA_fixed"][0]),
        "v4_vs_stageA_adp": pair_stats(v4_a, ratios["stageA_fixed"][1]),
        "v4_vs_menuGreedy_delay": pair_stats(v4_d, ratios["stageB_menu_greedy"][0]),
        "v4_vs_menuGreedy_adp": pair_stats(v4_a, ratios["stageB_menu_greedy"][1]),
    }

    md = [
        "# Step 52: Locked Stage B v4 One-Shot Blind Test on ITC'99 (N = 28 / 28)",
        "",
        "| Method | CEC | Delay GM | Delay Med | Area GM | ADP GM | vs `orig` | `opt_s` | `e2e_s` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag in order:
        s = summary[tag]
        md.append(
            f"| `{tag}` | `{s['cec_pass']}/{s['n']}` | `{s['delay_gm_pct']:+.2f}%` | `{s['delay_med_pct']:+.2f}%` | "
            f"`{s['area_gm_pct']:+.2f}%` | `{s['adp_gm_pct']:+.2f}%` | `{s['wins_orig']}/{s['n']}` | "
            f"`{s['opt_s']:.1f}s` | `{s['e2e_s']:.1f}s` |"
        )
    md += [
        "",
        f"- `v4_full` vs `v3_full`: Delay `{pairs['v4_vs_v3_delay']['W']}/{pairs['v4_vs_v3_delay']['L']}/{pairs['v4_vs_v3_delay']['T']}` (`p={pairs['v4_vs_v3_delay']['p']:.2e}`), ADP `{pairs['v4_vs_v3_adp']['W']}/{pairs['v4_vs_v3_adp']['L']}/{pairs['v4_vs_v3_adp']['T']}` (`p={pairs['v4_vs_v3_adp']['p']:.2e}`)",
        f"- `v4_full` vs `stageA_fixed`: Delay `{pairs['v4_vs_stageA_delay']['W']}/{pairs['v4_vs_stageA_delay']['L']}/{pairs['v4_vs_stageA_delay']['T']}` (`p={pairs['v4_vs_stageA_delay']['p']:.2e}`), ADP `{pairs['v4_vs_stageA_adp']['W']}/{pairs['v4_vs_stageA_adp']['L']}/{pairs['v4_vs_stageA_adp']['T']}` (`p={pairs['v4_vs_stageA_adp']['p']:.2e}`)",
        f"- `v4_full` vs `stageB_menu_greedy`: Delay `{pairs['v4_vs_menuGreedy_delay']['W']}/{pairs['v4_vs_menuGreedy_delay']['L']}/{pairs['v4_vs_menuGreedy_delay']['T']}` (`p={pairs['v4_vs_menuGreedy_delay']['p']:.2e}`), ADP `{pairs['v4_vs_menuGreedy_adp']['W']}/{pairs['v4_vs_menuGreedy_adp']['L']}/{pairs['v4_vs_menuGreedy_adp']['T']}` (`p={pairs['v4_vs_menuGreedy_adp']['p']:.2e}`)",
        "",
    ]

    (out_dir / "step52_itc99_summary.json").write_text(json.dumps({"summary": summary, "pairs": pairs}, indent=2))
    (out_dir / "step52_itc99_report.md").write_text("\n".join(md))
    print("[step52] DONE! Report at", out_dir / "step52_itc99_report.md", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
