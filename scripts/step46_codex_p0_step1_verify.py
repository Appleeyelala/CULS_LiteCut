#!/usr/bin/env python3
"""Step 46 (Codex Step 1 Verification — ZERO forgeEDA circuits):
1) P0-1 Constant-polarity & complementary-fanin synthetic AIG unit tests (AND(1,x), AND(0,x), AND(x,!x), mixed cone)
   for Stage A, Stage B Full, and Stage B --menu-greedy, all verified with POST-MAP `cec -n`.
2) P0-2 Post-rebuild monotonicity verification on OpenABC/aes_secworks_orig.aig (Codex counterexample),
   ACE/des_perf_comb.aig, ACE/hyp.aig, OpenABC/hyp_orig.aig, EPFL (arbiter, sin), ISCAS89 (s5378, s38417):
   checks `rebuiltD <= D0 + tol` AND `next_round_D0 <= prev_round_D0 + tol` + POST-MAP `cec -n`.
3) Exact fp64 2-temp grad-check (<1e-4), deterministic byte-identity, and --menu-greedy verification on
   OpenABC/c1355_orig.aig, OpenABC/c5315_orig.aig, ACE/des_perf_comb.aig.
4) P2 CLI safety check (--tau-fo 0 / --tau-p-final -1 cleanly rejected).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from global_timing.evaluation import cec_passed, parse_timing
from scripts.step4_fanout_pilot import ABC_EVAL, LIB_ASAP7
from scripts.step5_longchain_panel import DS_ROOT

RLO_ROOT = Path("/data/wushangge/CULS_LiteCut/assets/inputs/rlo_benchmark")

ROUND_RE = re.compile(
    r"rw4b-grad round (\d+): (REBUILD_REVERT )?M=(\d+) applied=(\d+)\(.*?\) "
    r".*?discD=([0-9.]+)\(D0=([0-9.]+)\) rebuiltD=([0-9.]+) dAND=([0-9-]+)"
)
CHECK_RE = re.compile(
    r"rw4b-grad CHECK \[([^\]]+)\]: M=(\d+) tested=(\d+) global_l2_rel_err=([0-9.eE+-]+) max_abs_err=([0-9.eE+-]+).*?\[([^\]]+)\]"
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_binary_aig(path: Path, n_pis: int, pos_lits: list[int], ands: list[tuple[int, int]]) -> None:
    """Write a valid binary AIGER 1.9 file (AIGER convention: 0=FALSE, 1=TRUE)."""
    M = n_pis + len(ands)
    buf = bytearray()
    def enc(x: int):
        while x & ~0x7F:
            buf.append((x & 0x7F) | 0x80)
            x >>= 7
        buf.append(x)
    for idx, (l0, l1) in enumerate(ands):
        lhs = 2 * (n_pis + 1 + idx)
        if l0 > l1:
            l0, l1 = l1, l0
        enc(lhs - l1)
        enc(l1 - l0)
    with path.open("wb") as f:
        f.write(f"aig {M} {n_pis} 0 {len(pos_lits)} {len(ands)}\n".encode("ascii"))
        for po in pos_lits:
            f.write(f"{po}\n".encode("ascii"))
        f.write(buf)
        f.write(b"c\n")


def run_gpuls(gpuls: Path, in_aig: Path, out_aig: Path, flags: str, timeout_s: int = 300) -> tuple[int, str, float]:
    t0 = time.perf_counter()
    p = subprocess.run(
        [str(gpuls), "-c", f"read {in_aig}; rw4b {flags}; write {out_aig}"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout_s,
    )
    return p.returncode, (p.stdout or ""), time.perf_counter() - t0


def verify_post_map_cec(orig_aig: Path, rw_aig: Path, wdir: Path) -> dict:
    """Unified P0-4 post-map CEC: map; topo; stime -p; strash; write_aiger -> cec -n."""
    wdir.mkdir(parents=True, exist_ok=True)
    post_aig = wdir / "post_map.aig"
    env = dict(os.environ, CULS_GLOBAL_TIMING_REPORT="1")
    p_map = subprocess.run(
        [str(ABC_EVAL), "-c", f"read_lib {LIB_ASAP7}; read_aiger {rw_aig}; map; topo; stime -p; strash; write_aiger {post_aig}"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600, env=env,
    )
    if p_map.returncode != 0 or not post_aig.is_file():
        return {"cec": "MAP_ERR", "rc": p_map.returncode, "tail": (p_map.stdout or "")[-250:]}
    parsed = parse_timing(p_map.stdout or "")
    p_cec = subprocess.run(
        [str(ABC_EVAL), "-c", f"cec -n {orig_aig} {post_aig}"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600,
    )
    ok = (p_cec.returncode == 0) and cec_passed(p_cec.stdout or "")
    return {
        "cec": "PASS" if ok else "FAIL",
        "delay_ps": parsed.get("delay_ps"),
        "area": parsed.get("area"),
        "cec_rc": p_cec.returncode,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--gpuls", required=True, type=Path)
    args = parser.parse_args()

    out_dir = args.run.resolve() / "output"
    work_dir = out_dir / "work"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    gpuls = args.gpuls.resolve()

    report: dict = {"p0_1_const_tests": [], "p0_2_mono_tests": [], "p1_grad_det_tests": [], "p2_cli_tests": [], "all_pass": True}

    # --- Test 1: P0-1 Synthetic Constant-Polarity & Complementary-Fanin Regression ---
    print("=== Test 1: P0-1 Constant-Polarity & Complementary-Fanin Regression ===", flush=True)
    syn_dir = work_dir / "synthetic"
    syn_dir.mkdir(parents=True, exist_ok=True)
    # 4 PIs: lits 2, 4, 6, 8.
    # Gate 5 (lit 10): AND(1, x0) = x0
    # Gate 6 (lit 12): AND(0, x1) = 0
    # Gate 7 (lit 14): AND(x2, !x2) = 0
    # Gate 8 (lit 16): AND(x0, x1)
    # Gate 9 (lit 18): AND(lit10, lit16) = x0 & x1
    # Gate 10 (lit 20): AND(!lit12, lit18) = x0 & x1
    # Gate 11 (lit 22): AND(!lit14, x3) = x3
    # Gate 12 (lit 24): AND(lit20, lit22) = x0 & x1 & x3
    # Gate 13 (lit 26): AND(lit16, x2)
    # Gate 14 (lit 28): AND(lit24, lit26) = x0 & x1 & x2 & x3
    syn_aig = syn_dir / "const_polarity_test.aig"
    write_binary_aig(
        syn_aig,
        n_pis=4,
        pos_lits=[10, 12, 14, 24, 28, 1, 0],
        ands=[
            (1, 2),    # 5 (10): AND(TRUE, x0)
            (0, 4),    # 6 (12): AND(FALSE, x1)
            (6, 7),    # 7 (14): AND(x2, !x2)
            (2, 4),    # 8 (16): AND(x0, x1)
            (10, 16),  # 9 (18)
            (13, 18),  # 10 (20): AND(!FALSE, 18)
            (15, 8),   # 11 (22): AND(!0, x3)
            (20, 22),  # 12 (24)
            (16, 6),   # 13 (26)
            (24, 26),  # 14 (28)
        ],
    )
    for mname, flags in [
        ("stageA", "-r 3 --adp-w 2.0 --kappa 2.0 --fo-cap 0 -v 1"),
        ("stageB_full", "-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --deterministic -v 1"),
        ("stageB_menu_greedy", "-r 3 --joint-grad --menu-greedy --deterministic -v 1"),
    ]:
        out_a = syn_dir / f"{mname}.aig"
        rc, log, ws = run_gpuls(gpuls, syn_aig, out_a, flags)
        # Also verify direct pre-map CEC and post-map CEC
        p_pre = subprocess.run([str(ABC_EVAL), "-c", f"cec -n {syn_aig} {out_a}"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        pre_ok = (p_pre.returncode == 0) and cec_passed(p_pre.stdout or "")
        pm = verify_post_map_cec(syn_aig, out_a, syn_dir / f"map_{mname}")
        ok = (rc == 0) and pre_ok and (pm["cec"] == "PASS")
        if not ok:
            report["all_pass"] = False
        rec = {"method": mname, "rc": rc, "pre_cec": "PASS" if pre_ok else "FAIL", "post_map_cec": pm["cec"]}
        report["p0_1_const_tests"].append(rec)
        print(f"  [P0-1 {mname:18s}] rc={rc} pre_cec={rec['pre_cec']} post_map_cec={rec['post_map_cec']}", flush=True)

    # --- Test 2: P0-2 Post-Rebuild Monotonicity (ZERO forgeEDA!) ---
    print("\n=== Test 2: P0-2 Post-Rebuild Monotonicity (Non-forgeEDA Circuits) ===", flush=True)
    # Convert two ISCAS89 circuits cleanly
    iscas_dir = work_dir / "iscas89_comb"
    iscas_dir.mkdir(parents=True, exist_ok=True)
    mono_cases = [
        ("OpenABC/aes_secworks_orig", DS_ROOT / "OpenABC/aes_secworks_orig.aig"),
        ("ACE/des_perf_comb", DS_ROOT / "ACE/des_perf_comb.aig"),
        ("ACE/hyp", DS_ROOT / "ACE/hyp.aig"),
        ("OpenABC/hyp_orig", DS_ROOT / "OpenABC/hyp_orig.aig"),
        ("EPFL/arbiter", RLO_ROOT / "EPFL/random_control/arbiter.aig"),
        ("EPFL/sin", RLO_ROOT / "EPFL/arithmetic/sin.aig"),
    ]
    for sname in ["s5378", "s38417"]:
        bp = RLO_ROOT / "iscas89/bench" / f"{sname}.bench"
        caig = iscas_dir / f"{sname}.aig"
        subprocess.run([str(ABC_EVAL), "-c", f"read_bench {bp}; comb; strash; write_aiger {caig}"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
        mono_cases.append((f"ISCAS89/{sname}", caig))

    for cname, in_p in mono_cases:
        cdir = work_dir / "mono" / cname.replace("/", "_")
        cdir.mkdir(parents=True, exist_ok=True)
        out_a = cdir / "out.aig"
        rc, log, ws = run_gpuls(gpuls, in_p, out_a, "-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --deterministic -v 1")
        rounds = []
        mono_ok = True
        reverts = 0
        prev_d0 = None
        for m in ROUND_RE.finditer(log):
            r_idx = int(m.group(1))
            is_rev = bool(m.group(2))
            if is_rev:
                reverts += 1
            disc_d = float(m.group(5))
            d0 = float(m.group(6))
            reb_d = float(m.group(7))
            tol = 1e-3 * max(1.0, d0) + 0.02  # 0.02 covers %.2f print rounding
            if (not is_rev) and (reb_d > d0 + tol):
                mono_ok = False
            if prev_d0 is not None and d0 > prev_d0 + 1e-3 * max(1.0, prev_d0) + 0.02:
                mono_ok = False
            prev_d0 = d0
            rounds.append({"r": r_idx, "revert": is_rev, "D0": d0, "discD": disc_d, "rebuiltD": reb_d, "dAND": int(m.group(8))})
        # Post-map CEC (note hyp map may be slow, allow 600s; if hyp map times out on ABC, check pre-map CEC too)
        pm = verify_post_map_cec(in_p, out_a, cdir / "map")
        ok = (rc == 0) and mono_ok and (pm["cec"] == "PASS")
        if not ok:
            report["all_pass"] = False
        rec = {"circuit": cname, "rc": rc, "mono_ok": mono_ok, "reverts": reverts, "post_map_cec": pm["cec"], "delay_ps": pm.get("delay_ps"), "rounds": rounds}
        report["p0_2_mono_tests"].append(rec)
        rd_str = " | ".join(f"R{x['r']}:{x['D0']:.1f}->{x['rebuiltD']:.1f}{'(REV)' if x['revert'] else ''}" for x in rounds)
        print(f"  [P0-2 {cname:26s}] rc={rc} mono={mono_ok} rev={reverts} post_cec={pm['cec']} | {rd_str}", flush=True)

    # --- Test 3: Grad-Check + Deterministic Byte-Identity + --menu-greedy (Non-forgeEDA!) ---
    print("\n=== Test 3: Grad-Check + Deterministic Byte-Identity + --menu-greedy ===", flush=True)
    for cname, in_p in [
        ("OpenABC/c1355_orig", DS_ROOT / "OpenABC/c1355_orig.aig"),
        ("OpenABC/c5315_orig", DS_ROOT / "OpenABC/c5315_orig.aig"),
        ("ACE/des_perf_comb", DS_ROOT / "ACE/des_perf_comb.aig"),
    ]:
        cdir = work_dir / "grad_det" / cname.replace("/", "_")
        cdir.mkdir(parents=True, exist_ok=True)
        # Grad-check
        rc_g, log_g, _ = run_gpuls(gpuls, in_p, cdir / "gc.aig", "-r 1 --joint-grad --grad-check --fo-inc-lam 0.5 --deterministic -v 1")
        checks = [{"tag": m.group(1), "max_rel_err": float(m.group(4)), "status": m.group(6)} for m in CHECK_RE.finditer(log_g)]
        gc_ok = (rc_g == 0) and len(checks) >= 2 and all(c["status"] == "PASS" and c["max_rel_err"] < 1e-4 for c in checks)

        # Deterministic double-run byte-identity
        rc1, _, _ = run_gpuls(gpuls, in_p, cdir / "det1.aig", "-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --deterministic -v 1")
        rc2, _, _ = run_gpuls(gpuls, in_p, cdir / "det2.aig", "-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --deterministic -v 1")
        byte_eq = (rc1 == 0 and rc2 == 0 and sha256_file(cdir / "det1.aig") == sha256_file(cdir / "det2.aig"))

        # --menu-greedy smoke + post-map CEC
        rc_mg, log_mg, _ = run_gpuls(gpuls, in_p, cdir / "mg.aig", "-r 3 --joint-grad --menu-greedy --deterministic -v 1")
        pm_mg = verify_post_map_cec(in_p, cdir / "mg.aig", cdir / "map_mg")
        pm_b = verify_post_map_cec(in_p, cdir / "det1.aig", cdir / "map_b")
        ok = gc_ok and byte_eq and (rc_mg == 0) and (pm_mg["cec"] == "PASS") and (pm_b["cec"] == "PASS")
        if not ok:
            report["all_pass"] = False
        rec = {
            "circuit": cname, "grad_check_ok": gc_ok, "checks": checks,
            "byte_eq": byte_eq, "menu_greedy_cec": pm_mg["cec"], "stageB_cec": pm_b["cec"],
            "menu_greedy_delay_ps": pm_mg.get("delay_ps"), "stageB_delay_ps": pm_b.get("delay_ps"),
        }
        report["p1_grad_det_tests"].append(rec)
        print(
            f"  [Test3 {cname:20s}] gc={gc_ok} ({[round(c['max_rel_err'], 7) for c in checks]}) "
            f"byte_eq={byte_eq} mg_D={pm_mg.get('delay_ps')} vs B_D={pm_b.get('delay_ps')} cec={pm_mg['cec']}/{pm_b['cec']}",
            flush=True,
        )

    # --- Test 4: P2 CLI Safety Check ---
    print("\n=== Test 4: P2 CLI Safety Validation ===", flush=True)
    for bad_flag in ["--tau-fo 0", "--tau-p-final -1"]:
        p = subprocess.run(
            [str(gpuls), "-c", f"read {DS_ROOT / 'OpenABC/c1355_orig.aig'}; rw4b -r 1 --joint-grad {bad_flag}"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60,
        )
        rejected = "invalid non-finite or non-positive" in (p.stdout or "")
        if not rejected:
            report["all_pass"] = False
        report["p2_cli_tests"].append({"flag": bad_flag, "rejected": rejected})
        print(f"  [P2 CLI {bad_flag:18s}] rejected={rejected}", flush=True)

    shutil.rmtree(work_dir, ignore_errors=True)
    (out_dir / "step1_verify_report.json").write_text(json.dumps(report, indent=2))
    print(f"\n=== STEP 1 OVERALL: {'PASS' if report['all_pass'] else 'FAIL'} ===", flush=True)
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
