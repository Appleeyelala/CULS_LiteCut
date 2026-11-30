#!/usr/bin/env python3
"""Phase 0 Verification:
1) Run c1355_orig, c5315_orig, intra_pred_PE TWICE consecutively with --deterministic;
2) Verify byte-for-byte identical output AIGs (sha256) and identical per-round decisions;
3) Verify all-no-op assertion (|dHardNoop - depth0| < 1e-3) passes on every round (0 aborts);
4) Verify cec -n PASS and record ASAP7 delay/area/applied/per-round logs as Phase 0 regression baseline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.step5_longchain_panel import DS_ROOT, _eval_aig
from scripts.step19_stageb_foinc_panel import _run_gpuls_diag

CIRCUITS = [
    "OpenABC/c1355_orig.aig",
    "OpenABC/c5315_orig.aig",
    "forgeEDA/intra_pred_PE.aig",
]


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

    flags = "-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 --deterministic -v 1"
    results = {}
    all_ok = True

    print("=== PHASE 0: DETERMINISM + ALL-NOOP ASSERTION + REGRESSION BASELINE ===", flush=True)
    for rel in CIRCUITS:
        slug = rel.replace("/", "__").removesuffix(".aig")
        aig1 = work / f"{slug}_run1.aig"
        aig2 = work / f"{slug}_run2.aig"
        g1 = _run_gpuls_diag(gpuls_bin, DS_ROOT / rel, aig1, flags, timeout_s=180)
        g2 = _run_gpuls_diag(gpuls_bin, DS_ROOT / rel, aig2, flags, timeout_s=180)

        h1 = _sha256(aig1) if aig1.is_file() else "MISSING"
        h2 = _sha256(aig2) if aig2.is_file() else "MISSING"
        byte_eq = (h1 == h2 and h1 != "MISSING")

        # Compare round-by-round decisions (excluding timing ms)
        def _strip_ms(rds):
            return [{k: v for k, v in r.items() if not k.endswith("_ms")} for r in rds]
        rounds_eq = (_strip_ms(g1.get("rounds", [])) == _strip_ms(g2.get("rounds", [])))

        ev = _eval_aig(DS_ROOT / rel, aig1, work / f"{slug}_map") if aig1.is_file() else {"cec": "ERR"}
        ok = (g1["status"] == "OK" and g2["status"] == "OK" and byte_eq and rounds_eq and ev.get("cec") == "PASS")
        if not ok:
            all_ok = False

        results[rel] = {
            "status_run1": g1["status"],
            "status_run2": g2["status"],
            "sha256_run1": h1,
            "sha256_run2": h2,
            "byte_identical": byte_eq,
            "rounds_identical": rounds_eq,
            "applied": g1.get("applied", 0),
            "ands": g1.get("ands", 0),
            "level": g1.get("level", 0),
            "rounds": _strip_ms(g1.get("rounds", [])),
            "asap7": ev,
        }
        print(
            f"  {rel:28s} | byte_eq={byte_eq} rounds_eq={rounds_eq} cec={ev.get('cec')} | "
            f"delay={ev.get('delay_ps', -1):7.2f}ps area={ev.get('area', -1):8.2f} app={g1.get('applied', 0):4d} | sha256={h1[:12]}",
            flush=True,
        )
        for rd in g1.get("rounds", []):
            print(
                f"      R{rd['round']}: M={rd['M']:4d} app={rd['applied']:4d}(raw={rd['raw']:4d}) "
                f"theta={rd['theta']:.2f} avgMaxP={rd['avgMaxP']:.3f} loss={rd['initLoss']:.5f}->{rd['finalLoss']:.5f} "
                f"discD={rd['discD']:.2f}(D0={rd['D0']:.2f}) dAND={rd['dAND']:+d}",
                flush=True,
            )

    (out_dir / "phase0_baseline.json").write_text(json.dumps({"all_ok": all_ok, "circuits": results}, indent=2))
    print(f"\nPHASE 0 OVERALL: {'PASS' if all_ok else 'FAIL'}", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
