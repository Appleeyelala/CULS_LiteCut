#!/usr/bin/env python3
"""Step 61: Stage B V6 Phase 0 — 4-Part Quantitative Diagnostic Suite.

Diag 1 (Fixed-Menu Solver Gap, 24 circuits, Round-1 exact snapshot):
  Compares noop, menu_greedy, nofo_default, full_default, 8 thetas, 4 high-theta
  backups, and 8 gradient-guided stochastic samples on the EXACT SAME Round-1 AIG
  and candidate menu, all mapped with ABC ASAP7 + post-map cec -n.

Diag 2 (4-Stage Proxy Mismatch Localization):
  Computes Spearman rho, Kendall tau, directional agreement, Top-1/Top-3 recall,
  False Positive rate, and False Negative rate across:
    virtual hard forward -> post-rebuild AIG hard proxy -> real ABC ASAP7 mapped Delay/Area/ADP.

Diag 3 (Candidate Menu Recall: K = 4, 8, 16 on 24 circuits, 3 full rounds):
  Measures Delay/Area/ADP GM, opt_core_s, grad_s, totalCands, peak gpuMemMB, and
  paired Wilcoxon p-values for K=8 vs 4 and K=16 vs 4.

Diag 4 (GPU Profiling & Same-Snapshot CPU/GPU Parity on mem_ctrl, tinyRocket, picosoc, jpeg):
  Records per-round M, totalCands, csrNnz, maxLv, avgLvW, gpuMemMB, msAlloc, msH2D,
  msGrad, msDisc, msD2H, and Round-1 CPU (1T/4T) vs GPU exact gradient/prob/loss parity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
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

JOB66750_JSONL = Path(
    "/data/wushangge/CULS_LiteCut/runs/20261202T061901Z-step47-fast-gpu-cached-24700d1d/output/results.jsonl"
)

V5_CORE_FLAGS = (
    "--joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 "
    "--grad-lam-area 1.0 --fo-drive-knee 4.0 --fo-low-weight 0.25 "
    "--rebuild-top-k 3 --rebuild-top-k-mode fallback "
    "--grad-high-theta-backup --fix-warm-best -v 1"
)

SUMMARY_RE = re.compile(
    r"rw4b SUMMARY: ands=(\d+) level=(\d+) applied=(\d+) \| total=([0-9.]+)ms "
    r"\(gpu_timing=([0-9.]+)ms gpu_enum=([0-9.]+)ms gpu_eval=([0-9.]+)ms "
    r"host_pack=([0-9.]+)ms grad=([0-9.]+)ms disc=([0-9.]+)ms rebuild=([0-9.]+)ms macro=([0-9.]+)ms\)"
)
PROFILE_RE = re.compile(
    r"rw4b-profile round=(\d+) nNodes=(\d+) M=(\d+) maxCands=(\d+) totalCands=(\d+) "
    r"csrNnz=(\d+) maxLv=(\d+) avgLvW=([0-9.]+) gpuMemMB=([0-9.]+) "
    r"msAlloc=([0-9.]+) msH2D=([0-9.]+) msGrad=([0-9.]+) msDisc=([0-9.]+) msD2H=([0-9.]+)"
)
PARITY_RE = re.compile(
    r"rw4b-parity round=(\d+) nNodes=(\d+) M=(\d+) "
    r"maxGradAbsErr=([0-9.eE+-]+) maxGradRelErr=([0-9.eE+-]+) "
    r"maxProbDiff=([0-9.eE+-]+) lossDiff=([0-9.eE+-]+) "
    r"msCpuGrad=([0-9.]+) msGpuGrad=([0-9.]+) speedup=([0-9.]+)x"
)


def _rankdata(xs: list[float]) -> list[float]:
    n = len(xs)
    order = sorted(range(n), key=lambda i: xs[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def spearman_rho(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    rx, ry = _rankdata(xs), _rankdata(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx < 1e-12 or dy < 1e-12:
        return None
    return num / (dx * dy)


def kendall_tau(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None
    c = d = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[i] - xs[j]
            dy = ys[i] - ys[j]
            if abs(dx) <= 1e-12 and abs(dy) <= 1e-12:
                continue
            elif abs(dx) <= 1e-12:
                tx += 1
            elif abs(dy) <= 1e-12:
                ty += 1
            elif dx * dy > 0:
                c += 1
            else:
                d += 1
    denom = math.sqrt((c + d + tx) * (c + d + ty))
    if denom < 1e-12:
        return None
    return (c - d) / denom


def run_gpuls_cmd(gpuls: Path, aig_in: Path, aig_out: Path, flags: str, env_extra: dict | None = None) -> dict:
    aig_out.parent.mkdir(parents=True, exist_ok=True)
    cmd = f"read {aig_in}; rw4b {flags}; write {aig_out}"
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    t0 = time.perf_counter()
    p = subprocess.run([str(gpuls), "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300, env=env)
    wall_s = time.perf_counter() - t0
    out = p.stdout or ""
    if p.returncode != 0 or not aig_out.is_file():
        return {"ok": False, "rc": p.returncode, "wall_s": wall_s, "tail": out[-600:]}
    m = SUMMARY_RE.search(out)
    profiles = []
    for pm in PROFILE_RE.finditer(out):
        profiles.append({
            "round": int(pm.group(1)),
            "nNodes": int(pm.group(2)),
            "M": int(pm.group(3)),
            "maxCands": int(pm.group(4)),
            "totalCands": int(pm.group(5)),
            "csrNnz": int(pm.group(6)),
            "maxLv": int(pm.group(7)),
            "avgLvW": float(pm.group(8)),
            "gpuMemMB": float(pm.group(9)),
            "msAlloc": float(pm.group(10)),
            "msH2D": float(pm.group(11)),
            "msGrad": float(pm.group(12)),
            "msDisc": float(pm.group(13)),
            "msD2H": float(pm.group(14)),
        })
    parity = None
    prm = PARITY_RE.search(out)
    if prm:
        parity = {
            "round": int(prm.group(1)),
            "nNodes": int(prm.group(2)),
            "M": int(prm.group(3)),
            "maxGradAbsErr": float(prm.group(4)),
            "maxGradRelErr": float(prm.group(5)),
            "maxProbDiff": float(prm.group(6)),
            "lossDiff": float(prm.group(7)),
            "msCpuGrad": float(prm.group(8)),
            "msGpuGrad": float(prm.group(9)),
            "speedup": float(prm.group(10)),
        }
    return {
        "ok": True,
        "wall_s": wall_s,
        "opt_core_s": float(m.group(4)) / 1000.0 if m else wall_s,
        "grad_s": float(m.group(9)) / 1000.0 if m else 0.0,
        "disc_s": float(m.group(10)) / 1000.0 if m else 0.0,
        "rebuild_s": float(m.group(11)) / 1000.0 if m else 0.0,
        "ands": int(m.group(1)) if m else -1,
        "level": int(m.group(2)) if m else -1,
        "applied": int(m.group(3)) if m else 0,
        "profiles": profiles,
        "parity": parity,
    }


def load_all159() -> list[dict]:
    by_cid = {}
    for line in JOB66750_JSONL.open():
        r = json.loads(line)
        cid = r["cid"]
        if cid not in by_cid:
            by_cid[cid] = r
    # Deduplicate by input SHA-256 (matching step54/step58 ALL_159_UNIQUE)
    seen_sha = set()
    uniq = []
    for cid, r in by_cid.items():
        if r.get("exclude_reason"):
            continue
        p = Path(r["aig_path"])
        if not p.is_file():
            continue
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if sha in seen_sha:
            continue
        seen_sha.add(sha)
        uniq.append({
            "cid": cid,
            "suite": r["suite"],
            "aig_path": str(p),
            "orig_delay": float(r["methods"]["orig_map"]["delay_ps"]),
            "orig_area": float(r["methods"]["orig_map"]["area"]),
        })
    return uniq


def select_diag24(all159: list[dict]) -> list[dict]:
    """Select 24 stratified representative circuits covering STD4, EPFL, ISCAS89, Ext24."""
    preferred = [
        # STD4 (8): industrial + large + known high-gain & mismatch cases
        "picosoc", "jpeg", "tinyRocket", "aes_secworks",
        "ethernet", "vga_lcd", "des_perf", "ac97_ctrl",
        # EPFL (6): arithmetic + random/control
        "mem_ctrl", "multiplier", "square", "log2", "sin", "arbiter",
        # ISCAS89 (5): medium/large sequential-extracted comb
        "s38417", "s15850", "s35932", "s13207", "s9234",
        # Ext24 (5): diverse external panel
        "div", "cavlc", "max", "priority", "voter",
    ]
    picked = []
    used = set()
    for kw in preferred:
        for r in all159:
            if r["cid"] in used:
                continue
            name = Path(r["aig_path"]).stem
            if kw == name or kw in r["cid"]:
                picked.append(r)
                used.add(r["cid"])
                break
    # Fill up to 24 if any keyword didn't match (e.g. s13207 excluded)
    for suite in ["ISCAS89", "Ext24", "EPFL", "STD4"]:
        for r in all159:
            if len(picked) >= 24:
                break
            if r["suite"] == suite and r["cid"] not in used:
                picked.append(r)
                used.add(r["cid"])
                break
    while len(picked) < 24:
        for r in all159:
            if r["cid"] not in used:
                picked.append(r)
                used.add(r["cid"])
                break
    return picked[:24]


def _map_one_task(args: tuple) -> dict:
    key, orig_aig, cand_aig, abc_bin, lib_path, work_dir = args
    wdir = Path(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    res = _run_abc_timed_in_session(
        abc_bin=Path(abc_bin),
        lib_path=Path(lib_path),
        orig_aig=Path(orig_aig),
        in_aig=Path(cand_aig),
        abc_opt_cmds=[],
        work_dir=wdir,
        timeout_s=180,
    )
    return {"key": key, **res}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpuls", required=True)
    ap.add_argument("--abc", default="/data/wushangge/CULS_LiteCut/assets/binaries/abc_gate3f")
    ap.add_argument("--lib", default="/data/wushangge/CULS_LiteCut/assets/libraries/asap7.lib")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gpu-workers", type=int, default=2)
    ap.add_argument("--cpu-workers", type=int, default=32)
    args = ap.parse_args()

    gpuls = Path(args.gpuls)
    abc_bin = Path(args.abc)
    lib_path = Path(args.lib)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "work"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    all159 = load_all159()
    diag24 = select_diag24(all159)
    print(f"[Step61] Loaded {len(all159)} unique circuits; selected {len(diag24)} for DIAG24:", flush=True)
    for r in diag24:
        print(f"  - {r['suite']:8s} {r['cid']} (D0={r['orig_delay']:.1f}, A0={r['orig_area']:.1f})", flush=True)

    # =========================================================================
    # DIAG 4: GPU Profiling & Same-Snapshot CPU/GPU Parity (4 roadmap circuits)
    # =========================================================================
    print("\n=== DIAG 4: GPU Profiling & CPU/GPU Parity (mem_ctrl, tinyRocket, picosoc, jpeg) ===", flush=True)
    diag4_names = ["mem_ctrl", "tinyRocket", "picosoc", "jpeg"]
    diag4_circuits = []
    for kw in diag4_names:
        for r in all159:
            if kw in r["cid"] or kw == Path(r["aig_path"]).stem:
                diag4_circuits.append((kw, r))
                break

    diag4_results = {}
    for kw, r in diag4_circuits:
        aig_out1 = tmp_dir / "diag4" / f"{kw}_1t.aig"
        res1 = run_gpuls_cmd(
            gpuls, Path(r["aig_path"]), aig_out1,
            f"-r 3 {V5_CORE_FLAGS} --gpu-profile --cpu-gpu-parity",
            env_extra={"OMP_NUM_THREADS": "1"},
        )
        aig_out4 = tmp_dir / "diag4" / f"{kw}_4t.aig"
        res4 = run_gpuls_cmd(
            gpuls, Path(r["aig_path"]), aig_out4,
            f"-r 1 {V5_CORE_FLAGS} --cpu-gpu-parity",
            env_extra={"OMP_NUM_THREADS": "4"},
        )
        diag4_results[kw] = {
            "cid": r["cid"],
            "suite": r["suite"],
            "profiles": res1.get("profiles", []),
            "parity_1t": res1.get("parity"),
            "parity_4t": res4.get("parity"),
            "opt_core_s": res1.get("opt_core_s", 0.0),
        }
        p1 = res1.get("parity") or {}
        p4 = res4.get("parity") or {}
        print(
            f"  [Diag4] {kw:12s}: M={p1.get('M')} maxGradRelErr={p1.get('maxGradRelErr')} "
            f"lossDiff={p1.get('lossDiff')} CPU1={p1.get('msCpuGrad')}ms CPU4={p4.get('msCpuGrad')}ms "
            f"GPU={p1.get('msGpuGrad')}ms",
            flush=True,
        )

    # =========================================================================
    # DIAG 1 + 2: Fixed-Menu Round-1 Proposal Dump + Real ABC Mapping (24 circuits)
    # =========================================================================
    print("\n=== DIAG 1 + 2: Round-1 Fixed-Menu Proposal Dump (24 circuits) ===", flush=True)
    diag12_meta: dict[str, list[dict]] = {}
    map_tasks = []

    def _dump_one_circuit(r: dict) -> tuple[str, list[dict]]:
        cid = r["cid"]
        safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", cid)
        ddir = tmp_dir / "diag12" / safe / "full"
        ddir.mkdir(parents=True, exist_ok=True)
        run_gpuls_cmd(
            gpuls, Path(r["aig_path"]), ddir / "out.aig",
            f"-r 1 {V5_CORE_FLAGS} --diag-dump-dir {ddir}",
        )
        props = []
        mp = ddir / "proposals.jsonl"
        if mp.is_file():
            for line in mp.open():
                props.append(json.loads(line))
        # Also run No-FO on the exact same Round-1 snapshot to get nofo_default on the same menu
        ddir_nf = tmp_dir / "diag12" / safe / "nofo"
        ddir_nf.mkdir(parents=True, exist_ok=True)
        run_gpuls_cmd(
            gpuls, Path(r["aig_path"]), ddir_nf / "out.aig",
            f"-r 1 {V5_CORE_FLAGS} --no-fo-grad --diag-dump-dir {ddir_nf}",
        )
        mp_nf = ddir_nf / "proposals.jsonl"
        if mp_nf.is_file():
            nf_rows = [json.loads(l) for l in mp_nf.open()]
            nf_def = next((x for x in nf_rows if x.get("is_default_rank1") == 1), None)
            if nf_def is None:
                nf_def = next((x for x in nf_rows if x["name"] == "noop"), None)
            if nf_def is not None:
                nf_copy = dict(nf_def)
                nf_copy["name"] = "nofo_default"
                nf_copy["is_default_rank1"] = 0
                props.append(nf_copy)
        return cid, props

    with ProcessPoolExecutor(max_workers=args.gpu_workers) as ex:
        futs = [ex.submit(_dump_one_circuit, r) for r in diag24]
        for f in as_completed(futs):
            cid, props = f.result()
            diag12_meta[cid] = props
            print(f"  [Diag1+2 dump] {cid}: {len(props)} proposals", flush=True)

    # Deduplicate identical rebuilt AIGs per circuit by SHA-256 before ABC mapping to save CPU time!
    cid_to_r = {r["cid"]: r for r in diag24}
    unique_aig_tasks = {}  # (cid, sha) -> (aig_path, [prop_idx, ...])
    for cid, props in diag12_meta.items():
        for idx, p in enumerate(props):
            ap_path = Path(p["aig_path"])
            if not ap_path.is_file():
                continue
            sha = hashlib.sha256(ap_path.read_bytes()).hexdigest()
            p["aig_sha"] = sha
            key = (cid, sha)
            if key not in unique_aig_tasks:
                unique_aig_tasks[key] = (str(ap_path), [idx])
                safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", cid)
                map_tasks.append((
                    f"{cid}||{sha}",
                    cid_to_r[cid]["aig_path"],
                    str(ap_path),
                    str(abc_bin),
                    str(lib_path),
                    str(tmp_dir / "map12" / safe / sha[:12]),
                ))
            else:
                unique_aig_tasks[key][1].append(idx)

    print(f"  [Diag1+2 map] Mapping {len(map_tasks)} unique rebuilt AIGs across {args.cpu_workers} CPU workers...", flush=True)
    mapped_by_key = {}
    with ProcessPoolExecutor(max_workers=args.cpu_workers) as ex:
        futs = [ex.submit(_map_one_task, t) for t in map_tasks]
        done = 0
        for f in as_completed(futs):
            res = f.result()
            mapped_by_key[res["key"]] = res
            done += 1
            if done % 50 == 0 or done == len(map_tasks):
                print(f"    mapped {done}/{len(map_tasks)}", flush=True)

    # Attach mapped results back to every proposal
    cec_pass_12 = 0
    cec_tot_12 = 0
    for cid, props in diag12_meta.items():
        for p in props:
            sha = p.get("aig_sha")
            mres = mapped_by_key.get(f"{cid}||{sha}")
            if mres and mres.get("status") == "OK" and mres.get("cec_passed"):
                p["mapped_delay"] = float(mres["delay_ps"])
                p["mapped_area"] = float(mres["area"])
                p["cec_passed"] = True
                cec_pass_12 += 1
            else:
                p["cec_passed"] = False
            cec_tot_12 += 1
    print(f"  [Diag1+2 CEC] {cec_pass_12}/{cec_tot_12} PASS", flush=True)

    # =========================================================================
    # DIAG 3: Candidate Menu Capacity Recall (K = 4, 8, 16 on DIAG24, 3 rounds)
    # =========================================================================
    print("\n=== DIAG 3: Candidate Menu Capacity Recall (K = 4, 8, 16 on DIAG24) ===", flush=True)
    diag3_gpu = {k: {} for k in [4, 8, 16]}
    diag3_map_tasks = []

    def _run_diag3_one(k_val: int, r: dict) -> tuple[int, str, dict, str]:
        cid = r["cid"]
        safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", cid)
        aig_out = tmp_dir / "diag3" / f"k{k_val}" / f"{safe}.aig"
        res = run_gpuls_cmd(
            gpuls, Path(r["aig_path"]), aig_out,
            f"-r 3 {V5_CORE_FLAGS} --max-cands {k_val} --gpu-profile",
        )
        return k_val, cid, res, str(aig_out)

    with ProcessPoolExecutor(max_workers=args.gpu_workers) as ex:
        futs = [ex.submit(_run_diag3_one, k_val, r) for k_val in [4, 8, 16] for r in diag24]
        for f in as_completed(futs):
            k_val, cid, res, aig_out = f.result()
            diag3_gpu[k_val][cid] = res
            if res.get("ok"):
                safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", cid)
                diag3_map_tasks.append((
                    f"k{k_val}||{cid}",
                    cid_to_r[cid]["aig_path"],
                    aig_out,
                    str(abc_bin),
                    str(lib_path),
                    str(tmp_dir / "map3" / f"k{k_val}" / safe),
                ))
    print(f"  [Diag3 map] Mapping {len(diag3_map_tasks)} K=4/8/16 outputs...", flush=True)
    diag3_mapped = {}
    with ProcessPoolExecutor(max_workers=args.cpu_workers) as ex:
        futs = [ex.submit(_map_one_task, t) for t in diag3_map_tasks]
        for f in as_completed(futs):
            res = f.result()
            diag3_mapped[res["key"]] = res

    # =========================================================================
    # AGGREGATE & GENERATE DIAGNOSTIC REPORT
    # =========================================================================
    # --- Diag 1 Aggregation ---
    d1_methods = ["menu_greedy", "nofo_default", "full_default", "oracle_unconstrained", "oracle_area_le_5pct", "oracle_area_le_0pct"]
    d1_ratios = {m: {"D": [], "A": [], "ADP": []} for m in d1_methods}
    better_in_menu_cnt = 0
    better_in_menu_area5_cnt = 0
    d1_per_circuit = []

    # --- Diag 2 Aggregation ---
    sp_v_r, sp_r_m, sp_v_m, sp_da_ma, sp_sc_adp = [], [], [], [], []
    kt_v_r, kt_r_m, kt_v_m = [], [], []
    dir_agree_tot = dir_agree_hit = 0
    top1_hit = top3_hit = top_tot = 0
    fp_num = fp_den = fn_num = fn_den = 0

    for r in diag24:
        cid = r["cid"]
        props = [p for p in diag12_meta.get(cid, []) if p.get("cec_passed")]
        noop = next((p for p in props if p["name"] == "noop"), None)
        if not noop:
            continue
        d0, a0 = noop["mapped_delay"], noop["mapped_area"]
        adp0 = d0 * a0

        def _pick(name: str):
            return next((p for p in props if p["name"] == name), noop)

        p_menu = _pick("menu_greedy")
        p_nofo = _pick("nofo_default")
        p_full = next((p for p in props if p.get("is_default_rank1") == 1), noop)
        # All candidate proposals (excluding nofo_default so oracle is strictly within Full's menu & samples)
        pool = [p for p in props if p["name"] != "nofo_default"]
        p_orc_all = min(pool, key=lambda x: x["mapped_delay"])
        pool_a5 = [p for p in pool if p["mapped_area"] <= 1.05 * a0] or [noop]
        p_orc_a5 = min(pool_a5, key=lambda x: x["mapped_delay"])
        pool_a0 = [p for p in pool if p["mapped_area"] <= 1.0001 * a0] or [noop]
        p_orc_a0 = min(pool_a0, key=lambda x: x["mapped_delay"])

        if p_orc_all["mapped_delay"] < p_full["mapped_delay"] * (1.0 - 1e-4):
            better_in_menu_cnt += 1
        if p_orc_a5["mapped_delay"] < p_full["mapped_delay"] * (1.0 - 1e-4):
            better_in_menu_area5_cnt += 1

        for m, p in [
            ("menu_greedy", p_menu),
            ("nofo_default", p_nofo),
            ("full_default", p_full),
            ("oracle_unconstrained", p_orc_all),
            ("oracle_area_le_5pct", p_orc_a5),
            ("oracle_area_le_0pct", p_orc_a0),
        ]:
            d1_ratios[m]["D"].append(p["mapped_delay"] / d0)
            d1_ratios[m]["A"].append(p["mapped_area"] / a0)
            d1_ratios[m]["ADP"].append((p["mapped_delay"] * p["mapped_area"]) / adp0)

        d1_per_circuit.append({
            "cid": cid,
            "suite": r["suite"],
            "n_props": len(pool),
            "menu_d_pct": (p_menu["mapped_delay"] / d0 - 1.0) * 100.0,
            "nofo_d_pct": (p_nofo["mapped_delay"] / d0 - 1.0) * 100.0,
            "full_d_pct": (p_full["mapped_delay"] / d0 - 1.0) * 100.0,
            "full_a_pct": (p_full["mapped_area"] / a0 - 1.0) * 100.0,
            "orc_d_pct": (p_orc_all["mapped_delay"] / d0 - 1.0) * 100.0,
            "orc_name": p_orc_all["name"],
            "orc_a5_d_pct": (p_orc_a5["mapped_delay"] / d0 - 1.0) * 100.0,
        })

        # --- Diag 2 per-circuit correlations (deduplicated by aig_sha within pool) ---
        uniq_pool = []
        seen_s = set()
        for p in pool:
            if p["aig_sha"] not in seen_s:
                seen_s.add(p["aig_sha"])
                uniq_pool.append(p)
        if len(uniq_pool) >= 4:
            vd = [p["virt_delay"] for p in uniq_pool]
            rd = [p["rebuilt_delay"] for p in uniq_pool]
            md = [p["mapped_delay"] for p in uniq_pool]
            rda = [float(p["rebuilt_dand"]) for p in uniq_pool]
            ma = [p["mapped_area"] - a0 for p in uniq_pool]
            rsc = [p["rebuilt_score"] for p in uniq_pool]
            madp = [(p["mapped_delay"] * p["mapped_area"]) / adp0 for p in uniq_pool]

            for lst, val in [
                (sp_v_r, spearman_rho(vd, rd)),
                (sp_r_m, spearman_rho(rd, md)),
                (sp_v_m, spearman_rho(vd, md)),
                (sp_da_ma, spearman_rho(rda, ma)),
                (sp_sc_adp, spearman_rho(rsc, madp)),
                (kt_v_r, kendall_tau(vd, rd)),
                (kt_r_m, kendall_tau(rd, md)),
                (kt_v_m, kendall_tau(vd, md)),
            ]:
                if val is not None:
                    lst.append(val)

            # Top-1 / Top-3 recall of true best mapped delay by rebuilt_score
            true_best = min(uniq_pool, key=lambda x: x["mapped_delay"])["aig_sha"]
            by_proxy = sorted(uniq_pool, key=lambda x: x["rebuilt_score"])
            top_tot += 1
            if by_proxy[0]["aig_sha"] == true_best:
                top1_hit += 1
            if any(x["aig_sha"] == true_best for x in by_proxy[:3]):
                top3_hit += 1

        # Directional agreement, FP, FN across non-noop unique proposals
        for p in uniq_pool:
            if p["name"] == "noop":
                continue
            proxy_imp = (p["rebuilt_delay"] < p["base_delay"] * (1.0 - 1e-4))
            real_imp = (p["mapped_delay"] < d0 * (1.0 - 1e-4))
            dir_agree_tot += 1
            if proxy_imp == real_imp:
                dir_agree_hit += 1
            if p["feasible"] == 1:
                fp_den += 1
                if p["mapped_delay"] > d0 * (1.0 + 1e-4):
                    fp_num += 1
            else:
                fn_den += 1
                if p["mapped_delay"] < d0 * (1.0 - 0.005):
                    fn_num += 1

    # --- Diag 3 Aggregation ---
    diag3_summary = {}
    for k_val in [4, 8, 16]:
        ds, as_, adps = [], [], []
        tot_core = tot_grad = 0.0
        tot_cands = 0
        max_mem = 0.0
        cec_ok = 0
        for r in diag24:
            cid = r["cid"]
            mres = diag3_mapped.get(f"k{k_val}||{cid}")
            gres = diag3_gpu[k_val].get(cid, {})
            if mres and mres.get("status") == "OK" and mres.get("cec_passed"):
                cec_ok += 1
                d_r = float(mres["delay_ps"]) / r["orig_delay"]
                a_r = float(mres["area"]) / r["orig_area"]
                ds.append(d_r)
                as_.append(a_r)
                adps.append(d_r * a_r)
            tot_core += gres.get("opt_core_s", 0.0)
            tot_grad += gres.get("grad_s", 0.0)
            for pr in gres.get("profiles", []):
                if pr["round"] == 1:
                    tot_cands += pr["totalCands"]
                if pr["gpuMemMB"] > max_mem:
                    max_mem = pr["gpuMemMB"]
        diag3_summary[k_val] = {
            "cec_ok": cec_ok,
            "delay_gm_pct": (_gm(ds) - 1.0) * 100.0 if ds else 0.0,
            "area_gm_pct": (_gm(as_) - 1.0) * 100.0 if as_ else 0.0,
            "adp_gm_pct": (_gm(adps) - 1.0) * 100.0 if adps else 0.0,
            "opt_core_s": tot_core,
            "grad_s": tot_grad,
            "r1_total_cands": tot_cands,
            "peak_gpu_mem_mb": max_mem,
            "d_ratios": ds,
            "adp_ratios": adps,
        }

    # Paired K=8 vs 4 and K=16 vs 4
    d3_pairs = {}
    for k_val in [8, 16]:
        r4_d, rk_d = [], []
        r4_adp, rk_adp = [], []
        for r in diag24:
            cid = r["cid"]
            m4 = diag3_mapped.get(f"k4||{cid}")
            mk = diag3_mapped.get(f"k{k_val}||{cid}")
            if m4 and mk and m4.get("cec_passed") and mk.get("cec_passed"):
                r4_d.append(float(m4["delay_ps"]))
                rk_d.append(float(mk["delay_ps"]))
                r4_adp.append(float(m4["delay_ps"]) * float(m4["area"]))
                rk_adp.append(float(mk["delay_ps"]) * float(mk["area"]))
        w_d = sum(1 for a, b in zip(rk_d, r4_d) if a < b * (1 - 1e-6))
        l_d = sum(1 for a, b in zip(rk_d, r4_d) if a > b * (1 + 1e-6))
        t_d = len(rk_d) - w_d - l_d
        p_d = _wilcoxon_log_p([a / b for a, b in zip(rk_d, r4_d)])
        p_adp = _wilcoxon_log_p([a / b for a, b in zip(rk_adp, r4_adp)])
        d3_pairs[f"k{k_val}_vs_k4"] = {
            "d_gm_pct": (_gm([a / b for a, b in zip(rk_d, r4_d)]) - 1.0) * 100.0,
            "wlt_d": f"{w_d}/{l_d}/{t_d}",
            "p_d": p_d,
            "adp_gm_pct": (_gm([a / b for a, b in zip(rk_adp, r4_adp)]) - 1.0) * 100.0,
            "p_adp": p_adp,
        }

    # --- Write Markdown Report ---
    lines = [
        "# Stage B V6 Phase 0 四项定量诊断报告",
        "",
        f"> **诊断面板**：`DIAG24`（从 `ALL_159_UNIQUE` 按套件与规模分层抽取 24 张代表电路：`STD4` 8 张、`EPFL` 6 张、`ISCAS89` 5 张、`Ext24` 5 张）。",
        f"> **全部评测口径**：100% 真实 ABC ASAP7 (`map; topo; stime -p`) + 映射后 `post_map.aig` `cec -n` 校验。",
        "",
        "---",
        "",
        "## 诊断 1：固定候选空间的求解差距（同一第 1 轮图快照与菜单，24 电路）",
        "",
        f"- 映射后 `cec -n` 总计：`{cec_pass_12}/{cec_tot_12}` PASS。",
        f"- 在现有 4 候选菜单内，采样/多阈值池中存在比默认 `full_default` 更优映射延迟提案的电路数：**`{better_in_menu_cnt}/24`**（面积 `<= +5%` 约束下为 **`{better_in_menu_area5_cnt}/24`**）。",
        "",
        "| Round-1 固定菜单策略（相对 `noop` 真实映射） | Delay GM | Area GM | ADP GM |",
        "|---|---:|---:|---:|",
    ]
    for m in d1_methods:
        dm = (_gm(d1_ratios[m]["D"]) - 1.0) * 100.0
        am = (_gm(d1_ratios[m]["A"]) - 1.0) * 100.0
        adpm = (_gm(d1_ratios[m]["ADP"]) - 1.0) * 100.0
        lines.append(f"| `{m}` | `{dm:+.2f}%` | `{am:+.2f}%` | `{adpm:+.2f}%` |")

    lines += [
        "",
        "### 诊断 1 代表电路拆解（Top 10 采样最优与默认输出差距最大）",
        "",
        "| Circuit | Suite | #Props | `menu_greedy` D | `nofo_def` D | `full_def` D (A) | `oracle_best` D (`name`) | `oracle_A<=5%` D |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for x in sorted(d1_per_circuit, key=lambda z: z["orc_d_pct"] - z["full_d_pct"])[:10]:
        lines.append(
            f"| `{x['cid']}` | {x['suite']} | {x['n_props']} | `{x['menu_d_pct']:+.2f}%` | "
            f"`{x['nofo_d_pct']:+.2f}%` | `{x['full_d_pct']:+.2f}%` (`{x['full_a_pct']:+.1f}%`) | "
            f"`{x['orc_d_pct']:+.2f}%` (`{x['orc_name']}`) | `{x['orc_a5_d_pct']:+.2f}%` |"
        )

    def _med(xs):
        return f"{statistics.median(xs):.4f}" if xs else "N/A"

    def _mean(xs):
        return f"{statistics.mean(xs):.4f}" if xs else "N/A"

    lines += [
        "",
        "---",
        "",
        "## 诊断 2：四级代理失配定位（虚拟硬前向 $\\to$ 重建 AIG 代理 $\\to$ 真实 ABC 映射）",
        "",
        "| 阶段对（按每张电路的唯一提案集统计） | Spearman $\\rho$ 中位数（均值） | Kendall $\\tau$ 中位数（均值） | 有效电路数 |",
        "|---|---:|---:|---:|",
        f"| 阶段 A→B：`virt_delay` vs `rebuilt_delay`（结构哈希/死锥重建偏差） | `{_med(sp_v_r)}` (`{_mean(sp_v_r)}`) | `{_med(kt_v_r)}` (`{_mean(kt_v_r)}`) | {len(sp_v_r)} |",
        f"| 阶段 B→C：`rebuilt_delay` vs `mapped_delay`（AIG 代理 vs 真实映射偏差） | `{_med(sp_r_m)}` (`{_mean(sp_r_m)}`) | `{_med(kt_r_m)}` (`{_mean(kt_r_m)}`) | {len(sp_r_m)} |",
        f"| 阶段 A→C：`virt_delay` vs `mapped_delay`（端到端代理偏差） | `{_med(sp_v_m)}` (`{_mean(sp_v_m)}`) | `{_med(kt_v_m)}` (`{_mean(kt_v_m)}`) | {len(sp_v_m)} |",
        f"| 面积 B→C：`rebuilt_dand` vs `mapped_area_delta` | `{_med(sp_da_ma)}` (`{_mean(sp_da_ma)}`) | — | {len(sp_da_ma)} |",
        f"| 综合分 B→C：`rebuilt_score` vs `mapped_adp` | `{_med(sp_sc_adp)}` (`{_mean(sp_sc_adp)}`) | — | {len(sp_sc_adp)} |",
        "",
        f"- **方向一致率**（`rebuilt_delay < D0` 与 `mapped_delay < D0` 同号）：**`{dir_agree_hit}/{dir_agree_tot}` (`{100.0*dir_agree_hit/max(1,dir_agree_tot):.1f}%`)**",
        f"- **Top-1 / Top-3 召回率**（代理评分前 1 / 前 3 命中真实映射最快提案）：Top-1 **`{top1_hit}/{top_tot}` (`{100.0*top1_hit/max(1,top_tot):.1f}%`)**，Top-3 **`{top3_hit}/{top_tot}` (`{100.0*top3_hit/max(1,top_tot):.1f}%`)**",
        f"- **假阳性率（FP）**（代理接受 `feasible=1` 但真实映射延迟反而退化）：**`{fp_num}/{fp_den}` (`{100.0*fp_num/max(1,fp_den):.1f}%`)**",
        f"- **假阴性率（FN）**（代理拒绝 `feasible=0` 但真实映射延迟实际改善 `>0.5%`）：**`{fn_num}/{fn_den}` (`{100.0*fn_num/max(1,fn_den):.1f}%`)**",
        "",
        "---",
        "",
        "## 诊断 3：候选菜单容量召回率（`K = 4, 8, 16`，24 电路 × 完整 3 轮）",
        "",
        "| 每区候选上限 `K` | CEC | Delay GM | Area GM | ADP GM | R1 总候选数 | 峰值显存 | `opt_core_s` | `grad_s` | vs `K=4` Delay (W/L/T, `p`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for k_val in [4, 8, 16]:
        s = diag3_summary[k_val]
        vs_str = "ref"
        if k_val != 4:
            pr = d3_pairs[f"k{k_val}_vs_k4"]
            vs_str = f"`{pr['d_gm_pct']:+.2f}%` ({pr['wlt_d']}, `p={pr['p_d']:.3g}`)"
        lines.append(
            f"| `K={k_val}` | `{s['cec_ok']}/24` | `{s['delay_gm_pct']:+.2f}%` | `{s['area_gm_pct']:+.2f}%` | "
            f"`{s['adp_gm_pct']:+.2f}%` | {s['r1_total_cands']} | `{s['peak_gpu_mem_mb']:.2f} MB` | "
            f"`{s['opt_core_s']:.2f}s` | `{s['grad_s']:.2f}s` | {vs_str} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 诊断 4：GPU 细粒度 Profiling 与同快照 CPU/GPU 数值对齐（`mem_ctrl` / `tinyRocket` / `picosoc` / `jpeg`）",
        "",
        "### 4A. Round-1 同快照 GPU 规模、显存与分项耗时",
        "",
        "| Circuit | `nNodes` | `M` | `totalCands` | `csrNnz` | `maxLv` | `avgLvW` | `gpuMemMB` | `msAlloc` | `msH2D` | `msGrad` | `msDisc` | `msD2H` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for kw in diag4_names:
        d = diag4_results.get(kw, {})
        p1 = next((x for x in d.get("profiles", []) if x["round"] == 1), None)
        if not p1:
            continue
        lines.append(
            f"| `{kw}` | {p1['nNodes']} | {p1['M']} | {p1['totalCands']} | {p1['csrNnz']} | "
            f"{p1['maxLv']} | {p1['avgLvW']:.1f} | {p1['gpuMemMB']:.2f} | "
            f"{p1['msAlloc']:.2f} | {p1['msH2D']:.2f} | {p1['msGrad']:.2f} | {p1['msDisc']:.2f} | {p1['msD2H']:.2f} |"
        )

    lines += [
        "",
        "### 4B. 同快照 CPU vs GPU 梯度/概率/Loss 对齐与加速比（Round 1）",
        "",
        "| Circuit | `maxGradAbsErr` | `maxGradRelErr` | `maxProbDiff` | `lossDiff` | `CPU-1T (ms)` | `CPU-4T (ms)` | `GPU (ms)` | `Speedup vs 1T` | `Speedup vs 4T` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for kw in diag4_names:
        d = diag4_results.get(kw, {})
        p1 = d.get("parity_1t")
        p4 = d.get("parity_4t")
        if not p1:
            continue
        sp4 = (p4["msCpuGrad"] / max(1e-6, p1["msGpuGrad"])) if p4 else 0.0
        lines.append(
            f"| `{kw}` | `{p1['maxGradAbsErr']:.3e}` | `{p1['maxGradRelErr']:.3e}` | "
            f"`{p1['maxProbDiff']:.3e}` | `{p1['lossDiff']:.3e}` | "
            f"`{p1['msCpuGrad']:.2f}` | `{(p4['msCpuGrad'] if p4 else 0.0):.2f}` | "
            f"`{p1['msGpuGrad']:.2f}` | **`{p1['speedup']:.2f}x`** | **`{sp4:.2f}x`** |"
        )

    rep_path = out_dir / "v6_phase0_diagnostic_report.md"
    rep_path.write_text("\n".join(lines) + "\n")
    (out_dir / "v6_phase0_diagnostic_summary.json").write_text(json.dumps({
        "diag24": diag24,
        "diag1_summary": {
            m: {
                "delay_gm_pct": (_gm(d1_ratios[m]["D"]) - 1.0) * 100.0,
                "area_gm_pct": (_gm(d1_ratios[m]["A"]) - 1.0) * 100.0,
                "adp_gm_pct": (_gm(d1_ratios[m]["ADP"]) - 1.0) * 100.0,
            } for m in d1_methods
        },
        "diag1_better_in_menu": better_in_menu_cnt,
        "diag1_better_in_menu_area5": better_in_menu_area5_cnt,
        "diag1_per_circuit": d1_per_circuit,
        "diag2_summary": {
            "spearman_virt_vs_rebuilt_med": statistics.median(sp_v_r) if sp_v_r else None,
            "spearman_rebuilt_vs_mapped_med": statistics.median(sp_r_m) if sp_r_m else None,
            "spearman_virt_vs_mapped_med": statistics.median(sp_v_m) if sp_v_m else None,
            "spearman_dand_vs_marea_med": statistics.median(sp_da_ma) if sp_da_ma else None,
            "spearman_score_vs_madp_med": statistics.median(sp_sc_adp) if sp_sc_adp else None,
            "kendall_virt_vs_rebuilt_med": statistics.median(kt_v_r) if kt_v_r else None,
            "kendall_rebuilt_vs_mapped_med": statistics.median(kt_r_m) if kt_r_m else None,
            "dir_agree": f"{dir_agree_hit}/{dir_agree_tot}",
            "top1_recall": f"{top1_hit}/{top_tot}",
            "top3_recall": f"{top3_hit}/{top_tot}",
            "fp": f"{fp_num}/{fp_den}",
            "fn": f"{fn_num}/{fn_den}",
        },
        "diag3_summary": {str(k): {kk: vv for kk, vv in v.items() if kk not in ("d_ratios", "adp_ratios")} for k, v in diag3_summary.items()},
        "diag3_pairs": d3_pairs,
        "diag4_results": diag4_results,
    }, indent=2))
    print(f"\n[Step61] Done! Report written to {rep_path}", flush=True)


if __name__ == "__main__":
    main()
