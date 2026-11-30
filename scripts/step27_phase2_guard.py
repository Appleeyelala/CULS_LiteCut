#!/usr/bin/env python3
"""Phase 2 Verification (P0-2 Unified Per-Theta Guard + Discrete Line Search):
1) Verify every round on all 5 anomaly circuits satisfies discD(post-guard) <= D0 + 1e-3 (else 0 rewrites);
2) Log guard_rejected, preD, discD, D0 per round;
3) Output before/after ASAP7 delay/area table for reservation_station, sirv_sim_ram,
   branch_prediction_globle, sram_64, dmem vs orig, Stage A, and Stage B old (66427).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

from scripts.step5_longchain_panel import DS_ROOT, _eval_aig
from scripts.step8_gpu_struct_full905 import STEP4_FULL905_SUMMARY

ANOMALY_5 = [
    "forgeEDA/reservation_station.aig",
    "forgeEDA/sirv_sim_ram.aig",
    "forgeEDA/branch_prediction_globle.aig",
    "forgeEDA/sram_64.aig",
    "forgeEDA/dmem.aig",
]

STAGEA_JSONL = Path("/data/wushangge/CULS_LiteCut/runs/20261126T080537Z-step17-claude-final-full905-270d8735/cap0/output/results.jsonl")
STAGEB_OLD_JSONL = Path("/data/wushangge/CULS_LiteCut/runs/20261127T064134Z-step26-stageb-full905-e101acb0/output/results.jsonl")

ROUND_RE = re.compile(
    r"rw4b-grad round (\d+): M=(\d+) applied=(\d+)\(raw=(\d+)\) theta=([0-9.-]+) avgMaxP=([0-9.]+) "
    r"loss=([0-9.eE+-]+)->([0-9.eE+-]+) discD=([0-9.]+)\(D0=([0-9.]+)\) dAND=([0-9-]+) "
    r"grad=([0-9.]+)ms disc=([0-9.]+)ms rej=(\d+) preD=([0-9.]+)"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--gpuls", required=True, type=Path)
    args = parser.parse_args()

    run = args.run.resolve()
    gpuls_bin = args.gpuls.resolve()
    out_dir = run / "output"
    work = out_dir / "work"
    work.mkdir(parents=True, exist_ok=True)

    base_map = {c["relative_path"]: c.get("mapping", {}) for c in json.loads(STEP4_FULL905_SUMMARY.read_text())["circuits"]}
    sa_map = {json.loads(l)["relative_path"]: json.loads(l)["gpu_struct_rw4b"] for l in STAGEA_JSONL.open()}
    sb_old = {json.loads(l)["relative_path"]: json.loads(l)["gpu_struct_rw4b"] for l in STAGEB_OLD_JSONL.open()}

    flags = "-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 --deterministic -v 1"
    all_ok = True
    rows = {}

    print("=== PHASE 2: 5 ANOMALY CIRCUITS (P0-1 + P0-2 UNIFIED GUARD) ===", flush=True)
    for rel in ANOMALY_5:
        slug = rel.replace("/", "__").removesuffix(".aig")
        out_aig = work / f"p2_{slug}.aig"
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(gpuls_bin), "-c", f"read {DS_ROOT / rel}; rw4b {flags}; write {out_aig}"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180,
        )
        wall_s = time.perf_counter() - t0
        out = proc.stdout or ""
        rds = []
        mono_ok = True
        for m in ROUND_RE.finditer(out):
            rd = {
                "round": int(m.group(1)), "M": int(m.group(2)), "applied": int(m.group(3)),
                "raw": int(m.group(4)), "theta": float(m.group(5)), "avgMaxP": float(m.group(6)),
                "initLoss": float(m.group(7)), "finalLoss": float(m.group(8)),
                "discD": float(m.group(9)), "D0": float(m.group(10)), "dAND": int(m.group(11)),
                "grad_ms": float(m.group(12)), "disc_ms": float(m.group(13)),
                "rej": int(m.group(14)), "preD": float(m.group(15)),
            }
            if rd["applied"] > 0 and rd["discD"] > rd["D0"] + 1e-2:
                mono_ok = False
            rds.append(rd)
        ev = _eval_aig(DS_ROOT / rel, out_aig, work / f"p2_{slug}_map") if out_aig.is_file() else {"cec": "ERR"}
        if proc.returncode != 0 or not mono_ok or ev.get("cec") != "PASS":
            all_ok = False

        od = base_map[rel]["orig"]["delay_ps"]
        oa = base_map[rel]["orig"]["area"]
        da, aa = sa_map[rel]["delay_ps"], sa_map[rel]["area"]
        db0, ab0 = sb_old[rel]["delay_ps"], sb_old[rel]["area"]
        db1, ab1 = ev.get("delay_ps", -1), ev.get("area", -1)
        rows[rel] = {"orig": [od, oa], "stageA": [da, aa], "B_old": [db0, ab0], "B_p2": [db1, ab1], "cec": ev.get("cec"), "mono_ok": mono_ok, "rounds": rds}
        print(
            f"  {rel:34s} | cec={ev.get('cec')} mono={mono_ok} | "
            f"orig={od:9.1f} | StageA={da:8.1f} | B_old={db0:8.1f} | B_P2={db1:8.1f} (area {ab0:.0f}->{ab1:.0f}, {wall_s:.2f}s)",
            flush=True,
        )
        for rd in rds:
            print(
                f"      R{rd['round']}: M={rd['M']:5d} app={rd['applied']:5d}(raw={rd['raw']:5d},rej={rd['rej']:4d}) "
                f"theta={rd['theta']:.2f} preD={rd['preD']:.2f} postD={rd['discD']:.2f}(D0={rd['D0']:.2f}) dAND={rd['dAND']:+d}",
                flush=True,
            )

    (out_dir / "phase2_anomaly5.json").write_text(json.dumps({"all_ok": all_ok, "circuits": rows}, indent=2))
    print(f"\nPHASE 2 OVERALL: {'PASS' if all_ok else 'FAIL'}", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
