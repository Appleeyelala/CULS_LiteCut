#!/usr/bin/env python3
"""Phase 1 Hard Gate Verification:
1) --grad-check with --fo-inc-lam 0.5 --fo-inc-th 6.0 at 2 temperature points (global L2 rel err < 1e-4, NO absErr<=1e-7 masking);
2) 20-region single-candidate fanout shadow-check assertion (PASS, 0 mismatches);
3) --deterministic byte-exact reproducibility + cec -n PASS + regression comparison vs Phase 0 baseline on 3 circuits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

from scripts.step5_longchain_panel import DS_ROOT, _eval_aig
from scripts.step19_stageb_foinc_panel import _run_gpuls_diag

CIRCUITS = [
    "OpenABC/c1355_orig.aig",
    "OpenABC/c5315_orig.aig",
    "forgeEDA/intra_pred_PE.aig",
]

PHASE0_JSON = Path(
    "/data/wushangge/CULS_LiteCut/runs/20261130T054311Z-step37b-phase0-baseline-5e1d5b40/output/phase0_baseline.json"
)

CHK_RE = re.compile(
    r"rw4b-grad CHECK \[([^\]]+)\]: M=(\d+) tested=(\d+) global_l2_rel_err=([0-9.eE+-]+) max_abs_err=([0-9.eE+-]+) \(([^)]+)\) \[([^\]]+)\]"
)
SHAD_RE = re.compile(r"rw4b-grad SHADOW-CHECK: checked=(\d+) candidates across (\d+) regions \[([^\]]+)\]")


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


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
    p0 = json.loads(PHASE0_JSON.read_text())["circuits"]

    all_ok = True
    print("=== 1. PHASE 1 HARD GATE: 2-TEMP GLOBAL-L2 GRAD-CHECK (lamFo=0.5) + 20-REGION SHADOW-CHECK ===", flush=True)
    for rel in CIRCUITS:
        slug = rel.replace("/", "__").removesuffix(".aig")
        out_aig = work / f"chk_{slug}.aig"
        cmd = f"read {DS_ROOT / rel}; rw4b --joint-grad --grad-check --deterministic --fo-inc-lam 0.5 --fo-inc-th 6.0 -r 1 --steps 5 -v 1; write {out_aig}"
        proc = subprocess.run([str(gpuls_bin), "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
        out = proc.stdout or ""
        (out_dir / f"gradcheck_{slug}.log").write_text(out)
        shads = SHAD_RE.findall(out)
        chks = CHK_RE.findall(out)
        ok_c = (proc.returncode == 0 and len(shads) >= 1 and shads[0][2] == "PASS" and len(chks) == 2 and all(c[6] == "PASS<1e-4" for c in chks))
        if not ok_c:
            all_ok = False
        print(f"  {rel:28s} | rc={proc.returncode} | shadow={shads[0] if shads else 'NONE'}", flush=True)
        for c in chks:
            print(f"      [{c[0]}] M={c[1]} tested={c[2]} global_l2_rel={c[3]} max_abs={c[4]} ({c[5]}) [{c[6]}]", flush=True)
        if not ok_c:
            print("      TAIL:", out[-600:], flush=True)

    print("\n=== 2. PHASE 1 REGRESSION vs PHASE 0 BASELINE (--deterministic, lamFo=0.0) ===", flush=True)
    flags = "-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 --deterministic -v 1"
    for rel in CIRCUITS:
        slug = rel.replace("/", "__").removesuffix(".aig")
        a1 = work / f"reg_{slug}_1.aig"
        a2 = work / f"reg_{slug}_2.aig"
        g1 = _run_gpuls_diag(gpuls_bin, DS_ROOT / rel, a1, flags, timeout_s=180)
        g2 = _run_gpuls_diag(gpuls_bin, DS_ROOT / rel, a2, flags, timeout_s=180)
        byte_eq = a1.is_file() and a2.is_file() and _sha256(a1) == _sha256(a2)
        ev = _eval_aig(DS_ROOT / rel, a1, work / f"reg_{slug}_map") if a1.is_file() else {"cec": "ERR"}
        b0 = p0[rel]
        if not (g1["status"] == "OK" and byte_eq and ev.get("cec") == "PASS"):
            all_ok = False
        print(
            f"  {rel:28s} | byte_eq={byte_eq} cec={ev.get('cec')} | "
            f"D: {b0['asap7']['delay_ps']:7.2f} -> {ev.get('delay_ps', -1):7.2f}ps | "
            f"A: {b0['asap7']['area']:8.2f} -> {ev.get('area', -1):8.2f} | app: {b0['applied']:4d} -> {g1.get('applied', 0):4d}",
            flush=True,
        )

    print(f"\nPHASE 1 HARD GATE OVERALL: {'PASS' if all_ok else 'FAIL'}", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
