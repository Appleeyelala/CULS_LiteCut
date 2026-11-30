#!/usr/bin/env python3
"""Phase 5 Verification on 16-Circuit Panel:
Compares:
  - stageA_fixed (P0-1 fixed)
  - stageB_no_fo (w/o Path 2, P0-1 + P0-2)
  - stageB_no_fo_fb (w/o Path 2 + --stage-a-fallback, Phase 5)
"""
from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from scripts.step5_longchain_panel import DS_ROOT, TARGET_PANEL
from scripts.step8_gpu_struct_full905 import STEP4_FULL905_SUMMARY
from scripts.step19_stageb_foinc_panel import _eval_aig_task, _run_gpuls_diag

CONFIGS = [
    ("stageA_fixed", "-r 3 --adp-w 2.0 --kappa 2.0 --fo-cap 0 --deterministic -v 1"),
    ("stageB_no_fo", "-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 --no-fo-grad --deterministic -v 1"),
    ("stageB_no_fo_fb", "-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 --no-fo-grad --stage-a-fallback --deterministic -v 1"),
]


def _gm(xs: list[float]) -> float:
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--gpuls", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    run = args.run.resolve()
    gpuls_bin = args.gpuls.resolve()
    out_dir = run / "output"
    work = out_dir / "work"
    work.mkdir(parents=True, exist_ok=True)
    base_map = {c["relative_path"]: c.get("mapping", {}) for c in json.loads(STEP4_FULL905_SUMMARY.read_text())["circuits"]}

    eval_res, ginfo = {}, {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = []
        for tag, flags in CONFIGS:
            for rel in TARGET_PANEL:
                slug = rel.replace("/", "__").removesuffix(".aig")
                cdir = work / f"{tag}__{slug}"
                cdir.mkdir(parents=True, exist_ok=True)
                out_aig = cdir / "out.aig"
                gi = _run_gpuls_diag(gpuls_bin, DS_ROOT / rel, out_aig, flags, timeout_s=180)
                ginfo[(tag, rel)] = gi
                if gi["status"] == "OK":
                    futs.append(pool.submit(_eval_aig_task, (tag, rel, str(out_aig), str(cdir))))
                else:
                    eval_res[(tag, rel)] = {"status": gi["status"], "cec": "ERROR"}
            print(f"  [GPU {tag}] 16/16 done", flush=True)
        for fut in as_completed(futs):
            tag, rel, res = fut.result()
            eval_res[(tag, rel)] = res

    print("\n=== PHASE 5: 16-CIRCUIT PANEL PER-CIRCUIT DELAY (ps) ===", flush=True)
    print(f"  {'Circuit':34s} | {'orig':>8s} | {'StageA':>8s} | {'B_noFo':>8s} | {'B_noFo+FB':>9s} | fb_thetas", flush=True)
    for rel in TARGET_PANEL:
        od = base_map[rel]["orig"]["delay_ps"]
        def _d(t: str) -> str:
            r = eval_res.get((t, rel), {})
            return f"{r['delay_ps']:8.1f}" if r.get("cec") == "PASS" and r.get("delay_ps") else f"{'ERR':>8s}"
        th_str = ",".join(f"{rd['theta']:.2f}" for rd in ginfo.get(("stageB_no_fo_fb", rel), {}).get("rounds", []))
        print(f"  {rel:34s} | {od:8.1f} | {_d('stageA_fixed')} | {_d('stageB_no_fo')} | {_d('stageB_no_fo_fb'):>9s} | {th_str}", flush=True)

    print("\n=== PHASE 5: 16-CIRCUIT PANEL SUMMARY (GM vs orig) ===", flush=True)
    summary = {}
    for tag, _ in CONFIGS:
        dr, ar, adpr = [], [], []
        ok_cnt, w_orig, tot_app, tot_ms = 0, 0, 0, 0.0
        for rel in TARGET_PANEL:
            od, oa = base_map[rel]["orig"]["delay_ps"], base_map[rel]["orig"]["area"]
            r = eval_res.get((tag, rel), {})
            tot_app += ginfo.get((tag, rel), {}).get("applied", 0)
            tot_ms += ginfo.get((tag, rel), {}).get("rw4b_total_s", 0.0) * 1000.0
            if r.get("cec") == "PASS" and r.get("delay_ps") and r.get("area"):
                ok_cnt += 1
                d_rat, a_rat = r["delay_ps"] / od, r["area"] / oa
                dr.append(d_rat); ar.append(a_rat); adpr.append(d_rat * a_rat)
                if d_rat < 1.0 - 1e-6:
                    w_orig += 1
        dgm, agm, adpgm = _gm(dr), _gm(ar), _gm(adpr)
        summary[tag] = {"cec_ok": ok_cnt, "wins_orig": w_orig, "delay_gm": dgm, "area_gm": agm, "adp_gm": adpgm, "applied": tot_app, "core_ms": tot_ms}
        print(
            f"  {tag:18s} | cec={ok_cnt:2d}/16 | D={dgm:.4f}x ({(dgm-1)*100:+6.2f}%) | "
            f"A={agm:.4f}x ({(agm-1)*100:+6.2f}%) | ADP={adpgm:.4f}x ({(adpgm-1)*100:+6.2f}%) | "
            f"w_orig={w_orig:2d}/16 | app={tot_app:6d} | core={tot_ms:7.1f}ms",
            flush=True,
        )
    (out_dir / "phase5_panel_summary.json").write_text(json.dumps({"summary": summary}, indent=2))
    print("\nDONE step29_phase5_fallback_panel", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
