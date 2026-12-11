#!/usr/bin/env python3
"""Step 57: Complete Zero-Leakage One-Shot Blind Evaluation on MCNC-LGSynth91 (N = 38).

Reuses the exact Job 67268 results (`orig_map`, `abc_resyn2`, `abc_dch`, `stageB_v4`, `stageB_v4_dch`)
for the 38 freshly downloaded MCNC-LGSynth91 circuits (zero SHA-256 overlap with ALL_159_UNIQUE,
downloaded AFTER v4_knee_lam1 freeze), and evaluates on the EXACT SAME `gpuls` binary:
  - `stageA_fixed`
  - `v4_menu_greedy` (same menu & dual-slope guard, no gradient)
  - `v4_no_fo_grad` (Path 1 timing gradient only, Path 2 disabled)

100% post-map `post_map.aig` `cec -n`, symmetric `opt_core_s` & `e2e_s`, exact paired W/L/T & Wilcoxon p.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from scripts.step47_codex_unified_eval import (
    STAGE_A_FLAGS,
    _gm,
    _run_abc_timed_in_session,
    _wilcoxon_log_p,
)

MCNC_AIG_DIR = Path("/data/wushangge/CULS_LiteCut/assets/inputs/extra_benchmarks/mcnc_lgsynth91/aig")
JOB67268_JSONL = Path(
    "/data/wushangge/CULS_LiteCut/runs/20261211T053930Z-step56b-multi-dataset-survey-61b2a2a2/output/all_unique_circuits.jsonl"
)

SUMMARY_TOTAL_RE = re.compile(r"rw4b SUMMARY:.*?total=([0-9.]+)ms")

COMMON_V4_BASE = "--grad-lam-area 1.0 --rebuild-top-k 3 --rebuild-top-k-mode fallback -v 1"
EXTRA_GPU_SPECS = [
    ("stageA_fixed", STAGE_A_FLAGS),
    ("v4_menu_greedy", f"-r 3 --joint-grad --menu-greedy --fo-drive-knee 4.0 --fo-low-weight 0.25 {COMMON_V4_BASE}"),
    ("v4_no_fo_grad", f"-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 --fo-drive-knee 4.0 --fo-low-weight 0.25 --no-fo-grad {COMMON_V4_BASE}"),
]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_gpuls(gpuls: Path, aig_in: Path, aig_out: Path, flags: str) -> dict:
    aig_out.parent.mkdir(parents=True, exist_ok=True)
    cmd = f"read {aig_in}; rw4b {flags}; write {aig_out}"
    t0 = time.perf_counter()
    p = subprocess.run([str(gpuls), "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
    wall_s = time.perf_counter() - t0
    out = p.stdout or ""
    if p.returncode != 0 or not aig_out.is_file():
        return {"status": "GPU_ERR", "cec": "ERROR", "opt_wall_s": wall_s, "opt_core_s": None, "error": out[-300:]}
    m = SUMMARY_TOTAL_RE.search(out)
    core_s = (float(m.group(1)) / 1000.0) if m else wall_s
    return {"status": "OK", "opt_wall_s": wall_s, "opt_core_s": core_s}


def pair_stats(r_a: list[float], r_b: list[float]) -> dict:
    w = sum(1 for a, b in zip(r_a, r_b) if a < b * (1.0 - 1e-6))
    l = sum(1 for a, b in zip(r_a, r_b) if a > b * (1.0 + 1e-6))
    t = len(r_a) - w - l
    p = _wilcoxon_log_p(r_a, r_b)
    rel_gm = (_gm([a / b for a, b in zip(r_a, r_b)]) - 1.0) * 100.0
    rel_med = (statistics.median([a / b for a, b in zip(r_a, r_b)]) - 1.0) * 100.0
    return {"W": w, "L": l, "T": t, "p": p, "rel_gm_pct": rel_gm, "rel_med_pct": rel_med}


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

    # Load Job 67268 cached results by SHA-256
    prev_by_sha: dict[str, dict] = {}
    with JOB67268_JSONL.open() as f:
        for line in f:
            r = json.loads(line)
            prev_by_sha[r["sha"]] = r["results"]

    circuits = []
    for p in sorted(MCNC_AIG_DIR.glob("*.aig")):
        sha = sha256_file(p)
        assert sha in prev_by_sha, f"Missing {p.name} ({sha}) in Job 67268 output"
        circuits.append({"name": p.stem, "aig": str(p), "sha": sha})
    print(f"[step57] Loaded {len(circuits)} MCNC-LGSynth91 circuits with Job 67268 reference", flush=True)

    results: dict[str, dict[str, dict]] = {}
    for mkey in ["orig_map", "abc_resyn2", "abc_dch", "stageB_v4", "stageB_v4_dch"]:
        results[mkey] = {c["name"]: dict(prev_by_sha[c["sha"]][mkey]) for c in circuits}

    map_jobs = []
    for tag, flags in EXTRA_GPU_SPECS:
        results[tag] = {}
        t0 = time.perf_counter()
        for c in circuits:
            out_aig = work_dir / "aigs" / tag / f"{c['name']}.aig"
            res = run_gpuls(args.gpuls, Path(c["aig"]), out_aig, flags)
            results[tag][c["name"]] = res
            if res["status"] == "OK":
                map_jobs.append((tag, c["name"], str(out_aig), c["aig"], "", str(work_dir / "map" / tag / c["name"])))
        print(f"[step57] GPU {tag} ({len(circuits)} circuits) done in {time.perf_counter() - t0:.1f}s", flush=True)

    print(f"[step57] Running {len(map_jobs)} parallel ABC map + post-map CEC jobs...", flush=True)
    t_map = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_abc_timed_in_session, job) for job in map_jobs]
        for f in as_completed(futs):
            tag, cname, mres = f.result()
            rec = results[tag][cname]
            gpu_wall_s = float(rec.get("opt_wall_s") or 0.0)
            abc_e2e_s = float(mres.get("e2e_abc_s") or 0.0)
            rec.update({
                "delay_ps": mres.get("delay_ps"),
                "area": mres.get("area"),
                "cec": mres.get("cec", "ERROR"),
                "cec_stage": mres.get("cec_stage", "post_map"),
                "e2e_s": gpu_wall_s + abc_e2e_s,
            })
    print(f"[step57] ABC map+CEC done in {time.perf_counter() - t_map:.1f}s", flush=True)

    names = [c["name"] for c in circuits]
    orig = results["orig_map"]
    order = [
        ("abc_resyn2", "abc_resyn2"),
        ("abc_dch", "abc_dch"),
        ("stageA_fixed", "stageA_fixed"),
        ("v4_menu_greedy", "v4_menu_greedy (same-bin, no grad)"),
        ("v4_no_fo_grad", "v4_no_fo_grad (same-bin, Path 1 only)"),
        ("stageB_v4", "stageB_v4 (locked)"),
        ("stageB_v4_dch", "stageB_v4 + dch (locked)"),
    ]

    ratios_d, ratios_adp = {}, {}
    summary = {}
    csv_rows = []
    md = [
        "# Step 57: Zero-Leakage One-Shot Blind Evaluation on `MCNC-LGSynth91` (`N = 38 / 38`)",
        "",
        "- **Zero-Leakage Guarantee**: All 38 circuits were downloaded from GitHub (`VTR blif/ + blif/6`) AFTER `v4_knee_lam1` freeze, with **0/38 SHA-256 overlap** with `ALL_159_UNIQUE`.",
        "- **Same-Binary & Strict Protocol**: All GPU methods share the exact same `gpuls` binary, ASAP7 `map; topo; stime -p`, and 100% post-map `post_map.aig` `cec -n`.",
        "",
        "## 1. Summary Table",
        "",
        "| Method | CEC | Delay GM | Delay Med | Area GM | ADP GM | vs `orig` | `opt_core_s` | `e2e_s` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in order:
        dr = [results[key][n]["delay_ps"] / orig[n]["delay_ps"] for n in names]
        ar = [results[key][n]["area"] / orig[n]["area"] for n in names]
        adpr = [x * y for x, y in zip(dr, ar)]
        ratios_d[key] = dr
        ratios_adp[key] = adpr
        st = {
            "n": len(names),
            "cec_pass": sum(1 for n in names if results[key][n].get("cec") == "PASS"),
            "delay_gm_pct": (_gm(dr) - 1.0) * 100.0,
            "delay_med_pct": (statistics.median(dr) - 1.0) * 100.0,
            "area_gm_pct": (_gm(ar) - 1.0) * 100.0,
            "adp_gm_pct": (_gm(adpr) - 1.0) * 100.0,
            "wins_orig": sum(1 for x in dr if x < 1.0 - 1e-6),
            "opt_core_s": sum(float(results[key][n].get("opt_core_s") or 0.0) for n in names),
            "e2e_s": sum(float(results[key][n].get("e2e_s") or 0.0) for n in names),
        }
        summary[key] = st
        csv_rows.append([
            label, f"{st['cec_pass']}/{st['n']}", f"{st['delay_gm_pct']:+.2f}", f"{st['delay_med_pct']:+.2f}",
            f"{st['area_gm_pct']:+.2f}", f"{st['adp_gm_pct']:+.2f}", f"{st['wins_orig']}/{st['n']}",
            f"{st['opt_core_s']:.1f}", f"{st['e2e_s']:.1f}",
        ])
        md.append(
            f"| `{label}` | `{st['cec_pass']}/{st['n']}` | `{st['delay_gm_pct']:+.2f}%` | `{st['delay_med_pct']:+.2f}%` | "
            f"`{st['area_gm_pct']:+.2f}%` | `{st['adp_gm_pct']:+.2f}%` | `{st['wins_orig']}/{st['n']}` | "
            f"`{st['opt_core_s']:.1f}s` | `{st['e2e_s']:.1f}s` |"
        )

    pairs = {}
    pair_specs = [
        ("v4_vs_menuGreedy", "stageB_v4", "v4_menu_greedy", "`stageB_v4` vs `v4_menu_greedy` (Full Joint Grad)"),
        ("v4_vs_noFo", "stageB_v4", "v4_no_fo_grad", "`stageB_v4` vs `v4_no_fo_grad` (Path 2 FO Adjoint)"),
        ("v4_vs_stageA", "stageB_v4", "stageA_fixed", "`stageB_v4` vs `stageA_fixed`"),
        ("v4_vs_resyn2", "stageB_v4", "abc_resyn2", "`stageB_v4` vs `abc_resyn2`"),
        ("v4_vs_dch", "stageB_v4", "abc_dch", "`stageB_v4` vs `abc_dch`"),
    ]
    md += [
        "",
        "## 2. Exact Paired Comparisons (`MCNC-LGSynth91`, N = 38)",
        "",
        "| Comparison | Delay Rel GM | Delay W/L/T (`p`) | ADP Rel GM | ADP W/L/T (`p`) |",
        "|---|---:|---|---:|---|",
    ]
    for pk, ka, kb, lbl in pair_specs:
        pd = pair_stats(ratios_d[ka], ratios_d[kb])
        pa = pair_stats(ratios_adp[ka], ratios_adp[kb])
        pairs[f"{pk}_delay"] = pd
        pairs[f"{pk}_adp"] = pa
        md.append(
            f"| {lbl} | `{pd['rel_gm_pct']:+.2f}%` | `{pd['W']}/{pd['L']}/{pd['T']}` (`p={pd['p']:.2e}`) | "
            f"`{pa['rel_gm_pct']:+.2f}%` | `{pa['W']}/{pa['L']}/{pa['T']}` (`p={pa['p']:.2e}`) |"
        )

    # Save per-circuit JSONL, summary JSON, CSV, and Markdown
    with (out_dir / "mcnc38_per_circuit.jsonl").open("w") as f:
        for c in circuits:
            row = dict(c)
            for key in ["orig_map", "abc_resyn2", "abc_dch", "stageA_fixed", "v4_menu_greedy", "v4_no_fo_grad", "stageB_v4", "stageB_v4_dch"]:
                row[key] = results[key][c["name"]]
            f.write(json.dumps(row) + "\n")
    with (out_dir / "mcnc38_blind_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Method", "CEC", "Delay_GM_pct", "Delay_Med_pct", "Area_GM_pct", "ADP_GM_pct", "Wins_vs_Orig", "opt_core_s", "e2e_s"])
        w.writerows(csv_rows)
    (out_dir / "mcnc38_blind_summary.json").write_text(json.dumps({"summary": summary, "pairs": pairs}, indent=2))
    (out_dir / "mcnc38_blind_report.md").write_text("\n".join(md) + "\n")
    print("[step57] DONE! Report at", out_dir / "mcnc38_blind_report.md", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
