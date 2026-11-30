#!/usr/bin/env python3
"""Step 43: Stage B Proxy Delay vs Real ASAP7 Mapping Delay Alignment Diagnosis.

Read-only diagnostic pipeline (NO algorithm behavior change):
1) Byte-identity verification: new --dump-round-aig binary (flag OFF) vs stageb-v2-p0p1-fixed
   reference binary on c1355_orig, c5315_orig, intra_pred_PE (--deterministic + cec -n).
2) Per-round AIG dump (round0..round3) for Stage A (fixed) & Stage B Full (w/ Path 2, --deterministic)
   across the exact step42 common subset (N = 890).
3) Parallel 32-worker ASAP7 mapping (map; topo; stime -p) + exact binary AIGER structural analysis
   (ANDs, unit-delay max level, max fanout, fanout>6 ratio, POs) + critical PO shift tracking + final cec -n.
4) Outputs per_round_metrics.csv, diag_summary.json, and diagnostic plots answering all 6 questions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

from global_timing.evaluation import cec_passed, parse_timing
from scripts.step4_fanout_pilot import ABC_EVAL, LIB_ASAP7
from scripts.step5_longchain_panel import DS_ROOT

STEP42_RESULTS = Path(
    "/data/wushangge/CULS_LiteCut/runs/"
    "20261130T074357Z-step42-phase4-full898-2057ef2f/output/results.jsonl"
)
REF_GPULS_V2 = Path(
    "/data/wushangge/CULS_LiteCut/runs/"
    "20261130T074357Z-step42-phase4-full898-2057ef2f/build/gpuls"
)

BYTE_ID_CIRCUITS = [
    "OpenABC/c1355_orig.aig",
    "OpenABC/c5315_orig.aig",
    "forgeEDA/intra_pred_PE.aig",
]

STAGE_A_FLAGS = "-r 3 --adp-w 2.0 --kappa 2.0 --fo-cap 0 -v 1"
STAGE_B_FLAGS = "-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 --deterministic -v 1"

STAGE_B_ROUND_RE = re.compile(
    r"rw4b-grad round (\d+): M=(\d+) applied=(\d+)\(raw=(\d+)\) theta=([0-9.-]+) "
    r"avgMaxP=([0-9.]+) loss=([0-9.eE+-]+)->([0-9.eE+-]+) discD=([0-9.]+)\(D0=([0-9.]+)\) "
    r"dAND=([0-9-]+) grad=([0-9.]+)ms disc=([0-9.]+)ms rej=(\d+) preD=([0-9.]+)"
)
STAGE_A_ROUND_RE = re.compile(
    r"rw4b round (\d+): tau=([0-9.]+) phi=([0-9.]+) applied=(\d+) ands=(\d+)"
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_aig_features(aig_path: Path) -> dict:
    """Fast, exact binary AIGER parser returning AND count, unit-delay max level,
    max fanout, fanout>6 node fraction (over PIs+ANDs), and PO count.
    """
    data = aig_path.read_bytes()
    nl = data.index(b"\n")
    hdr = data[:nl].decode("ascii").split()
    assert hdr[0] == "aig", f"Not binary AIGER: {hdr[0]}"
    M, I, L, O, A = map(int, hdr[1:6])
    assert L == 0, f"Sequential latches not supported: L={L}"

    pos = nl + 1
    pos_lits = []
    for _ in range(O):
        nl2 = data.index(b"\n", pos)
        pos_lits.append(int(data[pos:nl2]))
        pos = nl2 + 1

    # Decode A AND gates (LEB128 deltas)
    n_objs = I + A + 1
    levels = [0] * n_objs
    fanout = [0] * n_objs

    idx = pos
    mv = memoryview(data)
    for g in range(I + 1, I + A + 1):
        # delta0
        d0 = 0
        shift = 0
        while True:
            b = mv[idx]
            idx += 1
            d0 |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        # delta1
        d1 = 0
        shift = 0
        while True:
            b = mv[idx]
            idx += 1
            d1 |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        lit1 = (g << 1) - d0
        lit0 = lit1 - d1
        v0 = lit0 >> 1
        v1 = lit1 >> 1
        lv0 = levels[v0]
        lv1 = levels[v1]
        levels[g] = (lv0 if lv0 >= lv1 else lv1) + 1
        if v0 > 0:
            fanout[v0] += 1
        if v1 > 0:
            fanout[v1] += 1

    max_lv = 0
    for pl in pos_lits:
        v = pl >> 1
        if v > 0:
            fanout[v] += 1
            if levels[v] > max_lv:
                max_lv = levels[v]

    # Fanout stats over non-const nodes (PIs + ANDs)
    non_const = I + A
    max_fo = 0
    fo_gt6 = 0
    for u in range(1, n_objs):
        fo = fanout[u]
        if fo > max_fo:
            max_fo = fo
        if fo > 6:
            fo_gt6 += 1

    return {
        "n_pis": I,
        "n_pos": O,
        "n_ands": A,
        "max_level": max_lv,
        "max_fanout": max_fo,
        "fo_gt6_count": fo_gt6,
        "fo_gt6_ratio": (fo_gt6 / non_const) if non_const > 0 else 0.0,
    }


def run_gpuls(gpuls_bin: Path, in_aig: Path, out_aig: Path, flags: str, timeout_s: int = 600) -> dict:
    cmd = f"read {in_aig}; rw4b {flags}; write {out_aig}"
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [str(gpuls_bin), "-c", cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "wall_s": time.perf_counter() - t0, "rounds_b": {}, "rounds_a": {}}
    wall_s = time.perf_counter() - t0
    out = proc.stdout or ""
    if proc.returncode != 0 or not out_aig.is_file() or "not recognized" in out:
        return {
            "status": f"ERROR_RC_{proc.returncode}",
            "wall_s": wall_s,
            "error_tail": out[-400:],
            "rounds_b": {},
            "rounds_a": {},
        }
    rounds_b = {}
    for m in STAGE_B_ROUND_RE.finditer(out):
        r = int(m.group(1))
        rounds_b[r] = {
            "M": int(m.group(2)),
            "applied": int(m.group(3)),
            "raw": int(m.group(4)),
            "theta": float(m.group(5)),
            "avgMaxP": float(m.group(6)),
            "initLoss": float(m.group(7)),
            "finalLoss": float(m.group(8)),
            "postD": float(m.group(9)),
            "D0": float(m.group(10)),
            "dAND": int(m.group(11)),
            "grad_ms": float(m.group(12)),
            "disc_ms": float(m.group(13)),
            "rej": int(m.group(14)),
            "preD": float(m.group(15)),
        }
    rounds_a = {}
    for m in STAGE_A_ROUND_RE.finditer(out):
        r = int(m.group(1))
        rounds_a[r] = {
            "tau": float(m.group(2)),
            "phi": float(m.group(3)),
            "applied": int(m.group(4)),
            "ands": int(m.group(5)),
        }
    return {"status": "OK", "wall_s": wall_s, "rounds_b": rounds_b, "rounds_a": rounds_a}


def run_abc_map_and_optional_cec(task: tuple[str, str, str, str, bool]) -> tuple[str, dict]:
    """Map one AIG with ASAP7 `map; topo; stime -p`, extract delay/area/critical_po_indices
    and structural features, and optionally run `cec -n` against orig_aig.
    """
    key, aig_str, orig_str, work_str, do_cec = task
    aig_p = Path(aig_str)
    res: dict = {"status": "OK"}
    try:
        feats = parse_aig_features(aig_p)
        res.update(feats)
        env = dict(os.environ, CULS_GLOBAL_TIMING_REPORT="1")
        cmd = f"read_lib {LIB_ASAP7}; read_aiger {aig_str}; map; topo; stime -p"
        t0 = time.perf_counter()
        p_map = subprocess.run(
            [str(ABC_EVAL), "-c", cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=600,
            env=env,
        )
        res["map_wall_s"] = time.perf_counter() - t0
        out = p_map.stdout or ""
        if p_map.returncode != 0:
            res["status"] = f"MAP_ERR_{p_map.returncode}"
            res["error"] = out[-300:]
            return key, res
        parsed = parse_timing(out)
        res["delay_ps"] = parsed.get("delay_ps")
        res["area"] = parsed.get("area")
        res["mapped_gates"] = parsed.get("mapped_gates")
        res["critical_po_indices"] = parsed.get("critical_po_indices", [])
        if not res["delay_ps"] or not res["area"]:
            res["status"] = "PARSE_ERR"
            res["error"] = out[-300:]
            return key, res
        if do_cec:
            p_cec = subprocess.run(
                [str(ABC_EVAL), "-c", f"cec -n {orig_str} {aig_str}"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=600,
            )
            res["cec"] = "PASS" if cec_passed(p_cec.stdout or "") else "FAIL"
        else:
            res["cec"] = "SKIP"
    except subprocess.TimeoutExpired:
        res["status"] = "TIMEOUT"
        res["cec"] = "TIMEOUT"
    except Exception as exc:
        res["status"] = "ERROR"
        res["error"] = f"{type(exc).__name__}: {exc}"
    return key, res


def verify_byte_identity(new_gpuls: Path, ref_gpuls: Path, work_dir: Path, out_json: Path) -> bool:
    print("=== Step 1: Byte-Identity Verification (--dump-round-aig OFF vs stageb-v2-p0p1-fixed) ===", flush=True)
    vdir = work_dir / "byte_id_check"
    vdir.mkdir(parents=True, exist_ok=True)
    report = {"ref_gpuls": str(ref_gpuls), "new_gpuls": str(new_gpuls), "cases": [], "all_pass": True}
    for rel in BYTE_ID_CIRCUITS:
        in_p = DS_ROOT / rel
        slug = rel.replace("/", "__").removesuffix(".aig")
        for mname, flags in [("stageB_full", STAGE_B_FLAGS), ("stageA_fixed", STAGE_A_FLAGS)]:
            ref_out = vdir / f"{slug}_{mname}_ref.aig"
            new_out = vdir / f"{slug}_{mname}_new.aig"
            dump_dir = vdir / f"{slug}_{mname}_dump"
            dump_dir.mkdir(parents=True, exist_ok=True)
            dump_out = vdir / f"{slug}_{mname}_withdump.aig"

            r_ref = run_gpuls(ref_gpuls, in_p, ref_out, flags)
            r_new = run_gpuls(new_gpuls, in_p, new_out, flags)
            r_dmp = run_gpuls(new_gpuls, in_p, dump_out, f"{flags} --dump-round-aig {dump_dir}")

            h_ref = sha256_file(ref_out) if ref_out.is_file() else ""
            h_new = sha256_file(new_out) if new_out.is_file() else ""
            h_dmp = sha256_file(dump_out) if dump_out.is_file() else ""
            r3_p = dump_dir / "round3.aig"
            h_r3 = sha256_file(r3_p) if r3_p.is_file() else ""
            rounds_exist = all((dump_dir / f"round{r}.aig").is_file() for r in range(4))

            p_cec = subprocess.run(
                [str(ABC_EVAL), "-c", f"cec -n {in_p} {new_out}"],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300,
            )
            cec_ok = cec_passed(p_cec.stdout or "")
            byte_eq = bool(h_ref) and (h_ref == h_new)
            dump_eq = bool(h_ref) and (h_ref == h_dmp)
            r3_eq = bool(h_r3) and (h_r3 == h_dmp)
            ok = (r_ref["status"] == "OK" and r_new["status"] == "OK" and r_dmp["status"] == "OK"
                  and byte_eq and dump_eq and r3_eq and rounds_exist and cec_ok)
            if not ok:
                report["all_pass"] = False
            rec = {
                "circuit": rel, "method": mname,
                "byte_eq_off": byte_eq, "byte_eq_on": dump_eq, "round3_eq_out": r3_eq,
                "rounds_0_to_3_exist": rounds_exist, "cec_pass": cec_ok,
                "sha256_ref": h_ref[:16], "sha256_new": h_new[:16],
            }
            report["cases"].append(rec)
            print(
                f"  [{mname:12s}] {rel:28s} | off_eq={byte_eq} on_eq={dump_eq} r3_eq={r3_eq} "
                f"rounds={rounds_exist} cec={cec_ok} ({h_ref[:12]})",
                flush=True,
            )
    out_json.write_text(json.dumps(report, indent=2))
    shutil.rmtree(vdir, ignore_errors=True)
    return report["all_pass"]


def load_common_890() -> list[dict]:
    work_methods = [
        "abc_dch", "stageA_fixed", "stageB_with_fo",
        "stageB_no_fo_no_gini", "stageB_no_fo", "stageB_no_fo_fb",
        "stageB_no_fo_dch",
    ]
    def _ok(d):
        return isinstance(d, dict) and d.get("status") == "PASS" and d.get("cec") == "PASS" and d.get("delay_ps") and d.get("area")

    rows = [json.loads(line) for line in STEP42_RESULTS.open() if line.strip()]
    common = [r for r in rows if _ok(r.get("orig_map")) and all(_ok(r.get(m)) for m in work_methods)]
    return sorted(common, key=lambda r: r["relative_path"])


def corr_stats(xs: list[float], ys: list[float]) -> dict:
    """Compute Spearman, Pearson, sign agreement (both <0 or both >=0), and OLS slope y ~ a + b*x."""
    n = len(xs)
    if n < 3:
        return {"n": n, "spearman": None, "spearman_p": None, "pearson": None, "pearson_p": None, "sign_agree": None, "slope": None}
    xa = np.asarray(xs, dtype=np.float64)
    ya = np.asarray(ys, dtype=np.float64)
    if np.std(xa) < 1e-12 or np.std(ya) < 1e-12:
        rho = p_s = pr = p_p = slope = None
    else:
        s_res = spearmanr(xa, ya)
        p_res = pearsonr(xa, ya)
        rho, p_s = float(s_res.statistic), float(s_res.pvalue)
        pr, p_p = float(p_res.statistic), float(p_res.pvalue)
        slope = float(np.cov(xa, ya, ddof=0)[0, 1] / np.var(xa))
    # Sign agreement: improved (< -1e-6) vs non-improved (>= -1e-6)
    sa = float(np.mean((xa < -1e-6) == (ya < -1e-6)))
    return {
        "n": n,
        "spearman": rho,
        "spearman_p": p_s,
        "pearson": pr,
        "pearson_p": p_p,
        "sign_agree": sa,
        "slope": slope,
    }


def make_plots(b_cum: list[dict], b_rounds: list[dict], summary: dict, plot_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir.mkdir(parents=True, exist_ok=True)

    # Plot 1: Scatter of Cumulative Proxy Delta vs Real ASAP7 Delay Delta (colored by suite)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)
    suite_colors = {"ACE": "#1f77b4", "OpenABC": "#2ca02c", "iwls2022": "#9467bd", "iwls2024": "#8c564b", "forgeEDA": "#ff7f0e"}
    ax = axes[0]
    for s in ["forgeEDA", "ACE", "OpenABC", "iwls2022", "iwls2024"]:
        pts = [r for r in b_cum if r["suite"] == s]
        if not pts:
            continue
        ax.scatter(
            [p["proxy_cum_delta"] * 100 for p in pts],
            [p["real_cum_delta"] * 100 for p in pts],
            s=14 if s == "forgeEDA" else 24,
            alpha=0.55 if s == "forgeEDA" else 0.85,
            label=f"{s} (n={len(pts)})",
            color=suite_colors[s],
        )
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    ax.axvline(0, color="gray", lw=0.8, ls="--")
    ax.set_xlim(-70, 5)
    ax.set_ylim(-85, 100)
    ax.set_xlabel("Stage B Proxy Cumulative Δ (%)")
    ax.set_ylabel("Real ASAP7 stime Cumulative Δ (%)")
    q1 = summary["q1_overall_and_per_round"]["cumulative_proxy_vs_real"]
    ax.set_title(f"Proxy vs Real Delay (N={q1['n']}, rho={q1['spearman']:.3f}, sign={q1['sign_agree']*100:.1f}%)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)

    # Right panel: Unit-Level Cumulative Delta vs Real Delay Delta
    ax2 = axes[1]
    for s in ["forgeEDA", "ACE", "OpenABC", "iwls2022", "iwls2024"]:
        pts = [r for r in b_cum if r["suite"] == s]
        if not pts:
            continue
        ax2.scatter(
            [p["level_cum_delta"] * 100 for p in pts],
            [p["real_cum_delta"] * 100 for p in pts],
            s=14 if s == "forgeEDA" else 24,
            alpha=0.55 if s == "forgeEDA" else 0.85,
            label=s,
            color=suite_colors[s],
        )
    ax2.axhline(0, color="gray", lw=0.8, ls="--")
    ax2.axvline(0, color="gray", lw=0.8, ls="--")
    ax2.set_xlim(-70, 30)
    ax2.set_ylim(-85, 100)
    ax2.set_xlabel("Unit-Delay AIG Level Cumulative Δ (%)")
    ax2.set_ylabel("Real ASAP7 stime Cumulative Δ (%)")
    q2 = summary["q2_unit_level_baseline"]["cumulative_level_vs_real"]
    ax2.set_title(f"Unit-Level vs Real Delay (N={q2['n']}, rho={q2['spearman']:.3f}, sign={q2['sign_agree']*100:.1f}%)")
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_dir / "fig1_proxy_vs_unit_level_scatter.png")
    plt.close(fig)

    # Plot 2: Grouped Spearman & Sign Agreement by Suite / Fanout / Depth
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)
    for ax, gkey, title in [
        (axes[0], "by_suite", "By Suite"),
        (axes[1], "by_max_fanout", "By Max Fanout Bucket"),
        (axes[2], "by_depth", "By Depth (Max Level) Bucket"),
    ]:
        grp = summary["q3_grouped_bias"][gkey]
        labels = list(grp.keys())
        rhos = [grp[k]["proxy_vs_real"]["spearman"] or 0.0 for k in labels]
        lrhos = [grp[k]["level_vs_real"]["spearman"] or 0.0 for k in labels]
        x = np.arange(len(labels))
        w = 0.36
        ax.bar(x - w / 2, rhos, w, label="Stage B Proxy", color="#1f77b4")
        ax.bar(x + w / 2, lrhos, w, label="Unit Level", color="#ff7f0e")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{k}\n(n={grp[k]['proxy_vs_real']['n']})" for k in labels], fontsize=8, rotation=15)
        ax.set_ylabel("Spearman rho")
        ax.set_title(title)
        ax.axhline(0, color="black", lw=0.6)
        ax.grid(axis="y", alpha=0.25)
        if gkey == "by_suite":
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_dir / "fig2_grouped_spearman_comparison.png")
    plt.close(fig)

    # Plot 3: Per-round Spearman & False-Positive Rate (r=1,2,3)
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    rds = ["1", "2", "3"]
    p_rhos = [summary["q1_overall_and_per_round"][f"round_{r}"]["spearman"] or 0.0 for r in rds]
    l_rhos = [summary["q2_unit_level_baseline"][f"round_{r}"]["spearman"] or 0.0 for r in rds]
    fp_rates = [summary["q4_false_positives"]["per_round_fp_rate"][f"round_{r}"] * 100 for r in rds]
    x = np.arange(3)
    w = 0.25
    ax.bar(x - w, p_rhos, w, label="Proxy Spearman rho", color="#1f77b4")
    ax.bar(x, l_rhos, w, label="Unit-Level Spearman rho", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(["Round 1", "Round 2", "Round 3"])
    ax.set_ylabel("Spearman rho")
    ax.set_ylim(0, max(0.6, max(p_rhos + l_rhos) + 0.1))
    ax2 = ax.twinx()
    ax2.plot(x + w, fp_rates, "o-", color="#d62728", lw=2, label="False-Positive Rate (%)")
    ax2.set_ylabel("False-Positive Rate (%)", color="#d62728")
    ax2.set_ylim(0, 60)
    ax.set_title("Per-Round Proxy vs Unit-Level Correlation & False-Positive Rate")
    ax.grid(axis="y", alpha=0.25)
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_dir / "fig3_per_round_decay.png")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--gpuls", required=True, type=Path)
    parser.add_argument("--ref-gpuls", type=Path, default=REF_GPULS_V2)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0, help="Optional circuit limit for smoke testing")
    args = parser.parse_args()

    run = args.run.resolve()
    out_dir = run / "output"
    work_dir = out_dir / "work"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Hard byte-identity verification gate
    if not verify_byte_identity(args.gpuls.resolve(), args.ref_gpuls.resolve(), work_dir, out_dir / "byte_identity_check.json"):
        print("FATAL: Byte-identity verification FAILED! Aborting.", flush=True)
        return 1
    print("PASS: Byte-identity verification succeeded on all 3 circuits (both Stage A & Stage B).\n", flush=True)

    # Step 2: Load exact step42 common subset (N = 890)
    common_rows = load_common_890()
    if args.limit > 0:
        common_rows = common_rows[: args.limit]
    circuits = [r["relative_path"] for r in common_rows]
    print(f"=== Step 2: Running GPU round-dump & 32-worker ASAP7 mapping for N={len(circuits)} circuits ===", flush=True)

    t0_all = time.perf_counter()
    # We run GPU sequentially and submit unique round AIGs to 32 CPU workers immediately.
    # Deduplicate by (rel, sha256) so round0 (shared by A & B) and unchanged rounds aren't remapped.
    gpu_logs: dict[tuple[str, str], dict] = {}
    round_hashes: dict[tuple[str, str, int], str] = {}
    unique_map_tasks: dict[tuple[str, str], tuple[str, str, str, bool]] = {}  # (rel, sha) -> (aig_path, orig_path, work, do_cec)
    map_results: dict[str, dict] = {}

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = []
        submitted_keys: set[str] = set()

        for idx, rel in enumerate(circuits, 1):
            slug = rel.replace("/", "__").removesuffix(".aig")
            in_p = DS_ROOT / rel
            for mname, flags in [("stageB_full", STAGE_B_FLAGS), ("stageA_fixed", STAGE_A_FLAGS)]:
                cdir = work_dir / f"{mname}__{slug}"
                cdir.mkdir(parents=True, exist_ok=True)
                out_aig = cdir / "out.aig"
                gi = run_gpuls(args.gpuls.resolve(), in_p, out_aig, f"{flags} --dump-round-aig {cdir}")
                gpu_logs[(mname, rel)] = gi
                if gi["status"] != "OK":
                    continue
                for r in range(4):
                    rp = cdir / f"round{r}.aig"
                    if not rp.is_file():
                        continue
                    h = sha256_file(rp)
                    round_hashes[(mname, rel, r)] = h
                    do_cec = (r == 3)
                    mkey = f"{rel}||{h}||{'cec' if do_cec else 'no'}"
                    # Even if same hash was mapped without cec, if we need cec on r==3, submit cec-enabled or reuse
                    # Simpler: key by (rel, h) and always do cec if r == 3; if already submitted without cec, submit cec separately if needed
                    base_key = f"{rel}||{h}"
                    if base_key not in submitted_keys:
                        submitted_keys.add(base_key)
                        futs.append(pool.submit(run_abc_map_and_optional_cec, (base_key, str(rp), str(in_p), str(cdir), do_cec)))
                    elif do_cec:
                        # Ensure cec is verified for final round even if hash matched round 0/1/2
                        cec_key = f"{rel}||{h}||cec_only"
                        if cec_key not in submitted_keys:
                            submitted_keys.add(cec_key)
                            futs.append(pool.submit(run_abc_map_and_optional_cec, (cec_key, str(rp), str(in_p), str(cdir), True)))

            if idx % 100 == 0 or idx == len(circuits):
                print(
                    f"  [GPU dump] {idx}/{len(circuits)} circuits done | dispatched {len(futs)} unique ABC tasks | elapsed={time.perf_counter()-t0_all:.1f}s",
                    flush=True,
                )

        done = 0
        total_futs = len(futs)
        for fut in as_completed(futs):
            k, res = fut.result()
            map_results[k] = res
            done += 1
            if done % 250 == 0 or done == total_futs:
                print(f"  [CPU map] {done}/{total_futs} finished | elapsed={time.perf_counter()-t0_all:.1f}s", flush=True)

    # Clean up temporary .aig files now that all mappings & features are extracted
    shutil.rmtree(work_dir, ignore_errors=True)

    # Step 3: Assemble per-circuit per-round CSV rows
    csv_fields = [
        "suite", "relative_path", "method", "round",
        "status", "cec_final",
        "proxy_D0", "proxy_postD", "proxy_preD", "proxy_rel", "proxy_cum_rel",
        "proxy_dAND", "applied", "raw", "rej",
        "real_delay_ps", "real_rel", "real_cum_rel",
        "area", "area_rel", "area_cum_rel",
        "level", "level_rel", "level_cum_rel",
        "n_ands", "dAND_real", "max_fanout", "fo_gt6_ratio", "n_pos",
        "crit_pos", "crit_po_changed_vs_prev", "crit_po_changed_vs_r0",
    ]
    csv_rows: list[dict] = []
    missing_records: list[dict] = []

    for rel in circuits:
        suite = rel.split("/")[0]
        for mname in ["stageB_full", "stageA_fixed"]:
            gi = gpu_logs[(mname, rel)]
            if gi["status"] != "OK":
                missing_records.append({"relative_path": rel, "method": mname, "reason": f"GPU_{gi['status']}"})
                continue
            r0_h = round_hashes.get((mname, rel, 0))
            r0_m = map_results.get(f"{rel}||{r0_h}") if r0_h else None
            if not r0_m or r0_m.get("status") != "OK":
                missing_records.append({"relative_path": rel, "method": mname, "reason": f"R0_MAP_{r0_m.get('status') if r0_m else 'MISSING'}"})
                continue

            d0_real = r0_m["delay_ps"]
            a0_real = r0_m["area"]
            lv0 = r0_m["max_level"]
            cpo0 = set(r0_m.get("critical_po_indices", []))

            prev_d = d0_real
            prev_a = a0_real
            prev_lv = lv0
            prev_ands = r0_m["n_ands"]
            prev_cpo = cpo0
            proxy_cum = 1.0

            for r in range(4):
                rh = round_hashes.get((mname, rel, r))
                rm = map_results.get(f"{rel}||{rh}") if rh else None
                if not rm or rm.get("status") != "OK":
                    missing_records.append({"relative_path": rel, "method": mname, "round": r, "reason": f"MAP_{rm.get('status') if rm else 'MISSING'}"})
                    break
                cec_val = ""
                if r == 3:
                    cec_m = map_results.get(f"{rel}||{rh}||cec_only") or rm
                    cec_val = cec_m.get("cec", "MISSING")

                if r == 0:
                    p_d0 = p_post = p_pre = ""
                    p_rel = 1.0 if mname == "stageB_full" else ""
                    p_cum = 1.0 if mname == "stageB_full" else ""
                    p_dand = applied = raw = rej = 0
                elif mname == "stageB_full":
                    rd = gi["rounds_b"].get(r)
                    if rd:
                        p_d0 = rd["D0"]
                        p_post = rd["postD"]
                        p_pre = rd["preD"]
                        p_rel = (p_post / p_d0) if (p_d0 > 0 and rd["applied"] > 0) else 1.0
                        proxy_cum *= p_rel
                        p_cum = proxy_cum
                        p_dand = rd["dAND"]
                        applied = rd["applied"]
                        raw = rd["raw"]
                        rej = rd["rej"]
                    else:
                        p_d0 = p_post = p_pre = ""
                        p_rel = 1.0
                        p_cum = proxy_cum
                        p_dand = applied = raw = rej = 0
                else:
                    # Stage A: no per-round proxy D0/postD log
                    rd = gi["rounds_a"].get(r)
                    p_d0 = p_post = p_pre = p_rel = p_cum = p_dand = raw = rej = ""
                    applied = rd["applied"] if rd else 0

                cur_d = rm["delay_ps"]
                cur_a = rm["area"]
                cur_lv = rm["max_level"]
                cur_ands = rm["n_ands"]
                cur_cpo = set(rm.get("critical_po_indices", []))

                real_rel = cur_d / prev_d if prev_d > 0 else 1.0
                real_cum = cur_d / d0_real if d0_real > 0 else 1.0
                area_rel = cur_a / prev_a if prev_a > 0 else 1.0
                area_cum = cur_a / a0_real if a0_real > 0 else 1.0
                lv_rel = (cur_lv / prev_lv) if prev_lv > 0 else 1.0
                lv_cum = (cur_lv / lv0) if lv0 > 0 else 1.0
                dand_real = cur_ands - prev_ands

                # Critical PO changed: True if disjoint from previous/r0 critical PO set (when both non-empty)
                cpo_chg_prev = int(bool(cur_cpo and prev_cpo and cur_cpo.isdisjoint(prev_cpo))) if r > 0 else 0
                cpo_chg_r0 = int(bool(cur_cpo and cpo0 and cur_cpo.isdisjoint(cpo0))) if r > 0 else 0

                csv_rows.append({
                    "suite": suite,
                    "relative_path": rel,
                    "method": mname,
                    "round": r,
                    "status": "OK",
                    "cec_final": cec_val,
                    "proxy_D0": p_d0,
                    "proxy_postD": p_post,
                    "proxy_preD": p_pre,
                    "proxy_rel": p_rel,
                    "proxy_cum_rel": p_cum,
                    "proxy_dAND": p_dand,
                    "applied": applied,
                    "raw": raw,
                    "rej": rej,
                    "real_delay_ps": cur_d,
                    "real_rel": real_rel,
                    "real_cum_rel": real_cum,
                    "area": cur_a,
                    "area_rel": area_rel,
                    "area_cum_rel": area_cum,
                    "level": cur_lv,
                    "level_rel": lv_rel,
                    "level_cum_rel": lv_cum,
                    "n_ands": cur_ands,
                    "dAND_real": dand_real,
                    "max_fanout": rm["max_fanout"],
                    "fo_gt6_ratio": rm["fo_gt6_ratio"],
                    "n_pos": rm["n_pos"],
                    "crit_pos": ";".join(str(x) for x in sorted(cur_cpo)),
                    "crit_po_changed_vs_prev": cpo_chg_prev,
                    "crit_po_changed_vs_r0": cpo_chg_r0,
                })
                prev_d, prev_a, prev_lv, prev_ands, prev_cpo = cur_d, cur_a, cur_lv, cur_ands, cur_cpo

    csv_path = out_dir / "per_round_metrics.csv"
    with csv_path.open("w", newline="") as cf:
        w = csv.DictWriter(cf, fieldnames=csv_fields)
        w.writeheader()
        w.writerows(csv_rows)

    # Step 4: Compute comprehensive answers to all 6 questions
    by_cmr = {(row["method"], row["relative_path"], row["round"]): row for row in csv_rows}
    b_r0 = {row["relative_path"]: row for row in csv_rows if row["method"] == "stageB_full" and row["round"] == 0}
    b_r3 = [row for row in csv_rows if row["method"] == "stageB_full" and row["round"] == 3]
    a_r3 = {row["relative_path"]: row for row in csv_rows if row["method"] == "stageA_fixed" and row["round"] == 3}

    # Build enriched cumulative records for Stage B (using round 0 structural features for bucketing)
    b_cum = []
    for row in b_r3:
        rel = row["relative_path"]
        r0 = b_r0[rel]
        tot_app = sum(by_cmr[("stageB_full", rel, rr)]["applied"] for rr in (1, 2, 3))
        tot_dand_real = row["n_ands"] - r0["n_ands"]
        b_cum.append({
            "relative_path": rel,
            "suite": row["suite"],
            "proxy_cum_delta": float(row["proxy_cum_rel"]) - 1.0,
            "real_cum_delta": float(row["real_cum_rel"]) - 1.0,
            "level_cum_delta": float(row["level_cum_rel"]) - 1.0,
            "area_cum_delta": float(row["area_cum_rel"]) - 1.0,
            "dAND_real": tot_dand_real,
            "applied_total": tot_app,
            "n_ands_r0": r0["n_ands"],
            "max_level_r0": r0["level"],
            "max_fanout_r0": r0["max_fanout"],
            "fo_gt6_ratio_r0": r0["fo_gt6_ratio"],
            "n_pos_r0": r0["n_pos"],
            "crit_pos_r0": r0["crit_pos"],
            "crit_pos_r3": row["crit_pos"],
            "crit_po_changed_vs_r0": row["crit_po_changed_vs_r0"],
            "real_delay_r0": r0["real_delay_ps"],
            "real_delay_r3": row["real_delay_ps"],
            "stageA_real_cum_delta": (float(a_r3[rel]["real_cum_rel"]) - 1.0) if rel in a_r3 else None,
            "cec_final": row["cec_final"],
        })

    # Per-round Stage B records (r = 1, 2, 3)
    b_rounds_by_r = {r: [] for r in (1, 2, 3)}
    for row in csv_rows:
        if row["method"] == "stageB_full" and row["round"] in (1, 2, 3):
            b_rounds_by_r[row["round"]].append({
                "relative_path": row["relative_path"],
                "suite": row["suite"],
                "proxy_delta": float(row["proxy_rel"]) - 1.0,
                "real_delta": float(row["real_rel"]) - 1.0,
                "level_delta": float(row["level_rel"]) - 1.0,
                "applied": row["applied"],
                "dAND_real": row["dAND_real"],
                "crit_po_changed_vs_prev": row["crit_po_changed_vs_prev"],
            })

    # Q1 & Q2
    q1 = {
        "cumulative_proxy_vs_real": corr_stats([x["proxy_cum_delta"] for x in b_cum], [x["real_cum_delta"] for x in b_cum]),
        "all_rounds_pooled": corr_stats(
            [x["proxy_delta"] for r in (1, 2, 3) for x in b_rounds_by_r[r]],
            [x["real_delta"] for r in (1, 2, 3) for x in b_rounds_by_r[r]],
        ),
        "all_rounds_applied_gt0": corr_stats(
            [x["proxy_delta"] for r in (1, 2, 3) for x in b_rounds_by_r[r] if x["applied"] > 0],
            [x["real_delta"] for r in (1, 2, 3) for x in b_rounds_by_r[r] if x["applied"] > 0],
        ),
    }
    q2 = {
        "cumulative_level_vs_real": corr_stats([x["level_cum_delta"] for x in b_cum], [x["real_cum_delta"] for x in b_cum]),
        "all_rounds_pooled": corr_stats(
            [x["level_delta"] for r in (1, 2, 3) for x in b_rounds_by_r[r]],
            [x["real_delta"] for r in (1, 2, 3) for x in b_rounds_by_r[r]],
        ),
        "stageA_cumulative_level_vs_real": corr_stats(
            [float(r["level_cum_rel"]) - 1.0 for r in a_r3.values()],
            [float(r["real_cum_rel"]) - 1.0 for r in a_r3.values()],
        ),
    }
    for r in (1, 2, 3):
        rds = b_rounds_by_r[r]
        q1[f"round_{r}"] = corr_stats([x["proxy_delta"] for x in rds], [x["real_delta"] for x in rds])
        q1[f"round_{r}_applied_gt0"] = corr_stats(
            [x["proxy_delta"] for x in rds if x["applied"] > 0],
            [x["real_delta"] for x in rds if x["applied"] > 0],
        )
        q2[f"round_{r}"] = corr_stats([x["level_delta"] for x in rds], [x["real_delta"] for x in rds])

    # Q3: Grouped bias (suite, size, max_fanout, depth)
    def _group_eval(items: list[dict], key_fn, ordered_keys: list[str]) -> dict:
        buckets = defaultdict(list)
        for x in items:
            buckets[key_fn(x)].append(x)
        out = {}
        for k in ordered_keys:
            sub = buckets.get(k, [])
            fp = sum(1 for x in sub if x["proxy_cum_delta"] < -1e-6 and x["real_cum_delta"] > 1e-6)
            out[k] = {
                "proxy_vs_real": corr_stats([x["proxy_cum_delta"] for x in sub], [x["real_cum_delta"] for x in sub]),
                "level_vs_real": corr_stats([x["level_cum_delta"] for x in sub], [x["real_cum_delta"] for x in sub]),
                "fp_count": fp,
                "fp_rate": (fp / len(sub)) if sub else 0.0,
                "mean_real_delta": float(np.mean([x["real_cum_delta"] for x in sub])) if sub else None,
            }
        return out

    def _size_bucket(x):
        a = x["n_ands_r0"]
        if a < 1000: return "<1k"
        if a < 5000: return "1k-5k"
        if a < 20000: return "5k-20k"
        return ">=20k"

    def _fo_bucket(x):
        f = x["max_fanout_r0"]
        if f <= 16: return "<=16"
        if f <= 64: return "17-64"
        if f <= 256: return "65-256"
        return ">256"

    def _depth_bucket(x):
        d = x["max_level_r0"]
        if d <= 15: return "<=15"
        if d <= 30: return "16-30"
        if d <= 60: return "31-60"
        return ">60"

    q3 = {
        "by_suite": _group_eval(b_cum, lambda x: x["suite"], ["ACE", "OpenABC", "iwls2022", "iwls2024", "forgeEDA"]),
        "by_size_ands": _group_eval(b_cum, _size_bucket, ["<1k", "1k-5k", "5k-20k", ">=20k"]),
        "by_max_fanout": _group_eval(b_cum, _fo_bucket, ["<=16", "17-64", "65-256", ">256"]),
        "by_depth": _group_eval(b_cum, _depth_bucket, ["<=15", "16-30", "31-60", ">60"]),
    }

    # Q4: False positives ("proxy says better < -1e-6, real gets worse > +1e-6")
    fps_cum = [x for x in b_cum if x["proxy_cum_delta"] < -1e-6 and x["real_cum_delta"] > 1e-6]
    fps_cum_sorted = sorted(fps_cum, key=lambda x: x["real_cum_delta"] - x["proxy_cum_delta"], reverse=True)
    # Also sorted strictly by worst real_cum_delta (real degradation)
    fps_worst_real = sorted(fps_cum, key=lambda x: x["real_cum_delta"], reverse=True)
    per_round_fp = {}
    for r in (1, 2, 3):
        rds = b_rounds_by_r[r]
        fp_n = sum(1 for x in rds if x["proxy_delta"] < -1e-6 and x["real_delta"] > 1e-6)
        per_round_fp[f"round_{r}"] = fp_n / max(1, len(rds))
    q4 = {
        "cum_fp_count": len(fps_cum),
        "cum_total": len(b_cum),
        "cum_fp_rate": len(fps_cum) / max(1, len(b_cum)),
        "cum_fp_given_proxy_better": len(fps_cum) / max(1, sum(1 for x in b_cum if x["proxy_cum_delta"] < -1e-6)),
        "per_round_fp_rate": per_round_fp,
        "fp_by_suite": {
            s: {
                "fp": sum(1 for x in fps_cum if x["suite"] == s),
                "total": sum(1 for x in b_cum if x["suite"] == s),
            }
            for s in ["ACE", "OpenABC", "iwls2022", "iwls2024", "forgeEDA"]
        },
        "top30_worst_fp_by_real_degradation": fps_worst_real[:30],
        "top30_worst_fp_by_gap": fps_cum_sorted[:30],
    }

    # Q5: Stage B vs Stage A loss concentration
    paired_ba = [x for x in b_cum if x["stageA_real_cum_delta"] is not None]
    b_loses_a = [x for x in paired_ba if x["real_cum_delta"] > x["stageA_real_cum_delta"] + 1e-6]
    b_wins_a = [x for x in paired_ba if x["real_cum_delta"] < x["stageA_real_cum_delta"] - 1e-6]
    b_loses_forge = [x for x in b_loses_a if x["suite"] == "forgeEDA"]
    b_wins_forge = [x for x in b_wins_a if x["suite"] == "forgeEDA"]

    def _subset_fp_stats(sub: list[dict]) -> dict:
        fp_n = sum(1 for x in sub if x["proxy_cum_delta"] < -1e-6 and x["real_cum_delta"] > 1e-6)
        return {
            "n": len(sub),
            "fp_count": fp_n,
            "fp_rate": fp_n / max(1, len(sub)),
            "proxy_vs_real": corr_stats([x["proxy_cum_delta"] for x in sub], [x["real_cum_delta"] for x in sub]),
            "mean_proxy_delta": float(np.mean([x["proxy_cum_delta"] for x in sub])) if sub else None,
            "mean_real_delta": float(np.mean([x["real_cum_delta"] for x in sub])) if sub else None,
            "mean_stageA_real_delta": float(np.mean([x["stageA_real_cum_delta"] for x in sub])) if sub else None,
            "mean_applied": float(np.mean([x["applied_total"] for x in sub])) if sub else None,
        }

    q5 = {
        "all_B_loses_to_A": _subset_fp_stats(b_loses_a),
        "all_B_wins_vs_A": _subset_fp_stats(b_wins_a),
        "forgeEDA_B_loses_to_A": _subset_fp_stats(b_loses_forge),
        "forgeEDA_B_wins_vs_A": _subset_fp_stats(b_wins_forge),
    }

    # Q6: Critical PO shift analysis (overall + top-30 worst FP circuits)
    chg_all = [x for x in b_cum if x["crit_po_changed_vs_r0"] == 1]
    same_all = [x for x in b_cum if x["crit_po_changed_vs_r0"] == 0]
    top30_fp = fps_worst_real[:30]
    top30_chg = sum(1 for x in top30_fp if x["crit_po_changed_vs_r0"] == 1)
    q6 = {
        "all_crit_po_changed_count": len(chg_all),
        "all_crit_po_changed_rate": len(chg_all) / max(1, len(b_cum)),
        "when_crit_po_changed": {
            "n": len(chg_all),
            "fp_rate": sum(1 for x in chg_all if x["proxy_cum_delta"] < -1e-6 and x["real_cum_delta"] > 1e-6) / max(1, len(chg_all)),
            "mean_real_delta": float(np.mean([x["real_cum_delta"] for x in chg_all])) if chg_all else None,
            "proxy_vs_real": corr_stats([x["proxy_cum_delta"] for x in chg_all], [x["real_cum_delta"] for x in chg_all]),
        },
        "when_crit_po_same": {
            "n": len(same_all),
            "fp_rate": sum(1 for x in same_all if x["proxy_cum_delta"] < -1e-6 and x["real_cum_delta"] > 1e-6) / max(1, len(same_all)),
            "mean_real_delta": float(np.mean([x["real_cum_delta"] for x in same_all])) if same_all else None,
            "proxy_vs_real": corr_stats([x["proxy_cum_delta"] for x in same_all], [x["real_cum_delta"] for x in same_all]),
        },
        "top30_worst_fp_crit_po_changed": top30_chg,
        "top30_worst_fp_crit_po_same": len(top30_fp) - top30_chg,
    }

    # Final CEC summary
    cec_b_pass = sum(1 for x in b_cum if x["cec_final"] == "PASS")
    cec_a_pass = sum(1 for x in a_r3.values() if x["cec_final"] == "PASS")

    summary = {
        "n_target": len(circuits),
        "n_stageB_complete": len(b_cum),
        "n_stageA_complete": len(a_r3),
        "cec_stageB_pass": cec_b_pass,
        "cec_stageA_pass": cec_a_pass,
        "missing_records": missing_records,
        "q1_overall_and_per_round": q1,
        "q2_unit_level_baseline": q2,
        "q3_grouped_bias": q3,
        "q4_false_positives": q4,
        "q5_stageB_vs_stageA_loss_analysis": q5,
        "q6_critical_po_shift": q6,
        "total_wall_s": time.perf_counter() - t0_all,
    }
    (out_dir / "diag_summary.json").write_text(json.dumps(summary, indent=2))
    make_plots(b_cum, [x for r in (1, 2, 3) for x in b_rounds_by_r[r]], summary, out_dir / "plots")

    print("\n=== DIAGNOSTIC SUMMARY ===", flush=True)
    print(f"  Complete: Stage B={len(b_cum)}/{len(circuits)} (cec={cec_b_pass}), Stage A={len(a_r3)}/{len(circuits)} (cec={cec_a_pass})", flush=True)
    print(f"  Q1 Cum Proxy vs Real: rho={q1['cumulative_proxy_vs_real']['spearman']:.4f}, r={q1['cumulative_proxy_vs_real']['pearson']:.4f}, sign={q1['cumulative_proxy_vs_real']['sign_agree']*100:.2f}%, slope={q1['cumulative_proxy_vs_real']['slope']:.3f}", flush=True)
    print(f"  Q2 Cum Unit-Level vs Real: rho={q2['cumulative_level_vs_real']['spearman']:.4f}, r={q2['cumulative_level_vs_real']['pearson']:.4f}, sign={q2['cumulative_level_vs_real']['sign_agree']*100:.2f}%, slope={q2['cumulative_level_vs_real']['slope']:.3f}", flush=True)
    print(f"  Q4 False Positives: {q4['cum_fp_count']}/{q4['cum_total']} ({q4['cum_fp_rate']*100:.2f}%)", flush=True)
    print(f"  Q5 FP rate when B loses to A: {q5['all_B_loses_to_A']['fp_rate']*100:.2f}% vs when B wins: {q5['all_B_wins_vs_A']['fp_rate']*100:.2f}%", flush=True)
    print(f"  Q6 Critical PO changed: {q6['all_crit_po_changed_count']}/{len(b_cum)} ({q6['all_crit_po_changed_rate']*100:.2f}%), Top-30 FP: {top30_chg}/30 changed", flush=True)
    print("DONE step43_proxy_vs_real_diag", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
