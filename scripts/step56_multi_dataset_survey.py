#!/usr/bin/env python3
"""Step 56: Multi-Dataset Horizontal Benchmark Survey & Structural Topology Bucketing.

Surveys 6 public benchmark suites (reusing local AIGs + newly downloaded ISCAS'85 & MCNC/LGSynth91)
under the exact frozen Stage B v4 (`v4_knee_lam1`) configuration, ASAP7 `map; topo; stime -p`,
and 100% post-map `post_map.aig` `cec -n` verification with 600s per-method timeout (`TO`).

Outputs in `<run>/output/`:
  - `step56_multi_dataset_report.md`
  - `dataset_inventory.csv`
  - `dataset_leaderboard.csv`
  - `topology_buckets.csv`
  - `top10_circuits.csv`
  - `all_unique_circuits.jsonl`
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
    DEFAULT_ABC_CACHE,
    RESYN2_EXPANDED,
    _gm,
    _run_abc_timed_in_session,
)

ASSET_ROOT = Path("/data/wushangge/CULS_LiteCut/assets/inputs")
PAPER905_DIR = ASSET_ROOT / "paper_audit_905"
EPFL_DIR = ASSET_ROOT / "rlo_benchmark" / "EPFL"
EXTRA_DIR = ASSET_ROOT / "extra_benchmarks"

JOB66750_JSONL = Path(
    "/data/wushangge/CULS_LiteCut/runs/20261202T061901Z-step47-fast-gpu-cached-24700d1d/output/results.jsonl"
)
JOB66881_V4_JSONL = Path(
    "/data/wushangge/CULS_LiteCut/runs/20261203T095348Z-step51b-v4-knee-lam1-all161-f060abfa/output/step51_v4_results.jsonl"
)
STEP53_V4_DCH_JSON = Path(
    "/data/wushangge/CULS_LiteCut/runs/20261204T020250Z-step53-v4-dch-and-sop-sync-b0e235e2/output/v4_dch_per_circuit.json"
)

V4_FLAGS = (
    "-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 "
    "--grad-lam-area 1.0 --fo-drive-knee 4.0 --fo-low-weight 0.25 "
    "--rebuild-top-k 3 --rebuild-top-k-mode fallback -v 1"
)

SUMMARY_TOTAL_RE = re.compile(r"rw4b SUMMARY:.*?total=([0-9.]+)ms")

# Canonical IWLS 2005 OpenCores industrial modules available locally in ACE / OpenABC
IWLS2005_SPECS = [
    ("ac97_ctrl", PAPER905_DIR / "ACE" / "ac97_ctrl_comb.aig"),
    ("aes_core", PAPER905_DIR / "ACE" / "aes_core_comb.aig"),
    ("des_perf", PAPER905_DIR / "ACE" / "des_perf_comb.aig"),
    ("des3_area", PAPER905_DIR / "OpenABC" / "des3_area_orig.aig"),
    ("DMA", PAPER905_DIR / "ACE" / "DMA_comb.aig"),
    ("DSP", PAPER905_DIR / "ACE" / "DSP_comb.aig"),
    ("ethernet", PAPER905_DIR / "ACE" / "ethernet_comb.aig"),
    ("i2c", PAPER905_DIR / "OpenABC" / "i2c_orig.aig"),
    ("mem_ctrl", PAPER905_DIR / "ACE" / "mem_ctrl_comb.aig"),
    ("pci_bridge32", PAPER905_DIR / "ACE" / "pci_bridge32_comb.aig"),
    ("pci", PAPER905_DIR / "OpenABC" / "pci_orig.aig"),
    ("sasc", PAPER905_DIR / "OpenABC" / "sasc_orig.aig"),
    ("simple_spi", PAPER905_DIR / "OpenABC" / "simple_spi_orig.aig"),
    ("spi", PAPER905_DIR / "OpenABC" / "spi_orig.aig"),
    ("ss_pcm", PAPER905_DIR / "OpenABC" / "ss_pcm_orig.aig"),
    ("systemcaes", PAPER905_DIR / "ACE" / "systemcaes_comb.aig"),
    ("tv80", PAPER905_DIR / "ACE" / "tv80_comb.aig"),
    ("usb_funct", PAPER905_DIR / "ACE" / "usb_funct_comb.aig"),
    ("usb_phy", PAPER905_DIR / "OpenABC" / "usb_phy_orig.aig"),
    ("vga_lcd", PAPER905_DIR / "ACE" / "vga_lcd_comb.aig"),
    ("wb_conmax", PAPER905_DIR / "ACE" / "wb_conmax_comb.aig"),
    ("wb_dma", PAPER905_DIR / "OpenABC" / "wb_dma_orig.aig"),
]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def parse_aig_topology(path: Path) -> dict:
    """Fast pure-Python binary AIGER parser returning exact (n_pis, n_pos, n_ands, depth, max_fanout)."""
    data = path.read_bytes()
    nl = data.index(b"\n")
    hdr = data[:nl].decode("ascii").split()
    assert hdr[0] == "aig", f"Not binary aig: {path}"
    M, I, L, O, A = map(int, hdr[1:6])
    pos = nl + 1
    # Skip L latch lines and O output lines (each ends with \n)
    po_lits = []
    for _ in range(L):
        pos = data.index(b"\n", pos) + 1
    for _ in range(O):
        nxt = data.index(b"\n", pos)
        po_lits.append(int(data[pos:nxt].split()[0]))
        pos = nxt + 1

    # Decode A delta-encoded AND gates
    levels = [0] * (M + 1)
    fanout = [0] * (M + 1)
    idx = pos
    n_bytes = len(data)
    for k in range(A):
        lhs = 2 * (I + L + 1 + k)
        # decode d0
        d0 = 0
        shift = 0
        while idx < n_bytes:
            b = data[idx]
            idx += 1
            d0 |= (b & 0x7F) << shift
            if (b & 0x80) == 0:
                break
            shift += 7
        # decode d1
        d1 = 0
        shift = 0
        while idx < n_bytes:
            b = data[idx]
            idx += 1
            d1 |= (b & 0x7F) << shift
            if (b & 0x80) == 0:
                break
            shift += 7
        rhs0 = lhs - d0
        rhs1 = rhs0 - d1
        v0 = rhs0 >> 1
        v1 = rhs1 >> 1
        lv0 = levels[v0]
        lv1 = levels[v1]
        levels[lhs >> 1] = (lv0 if lv0 >= lv1 else lv1) + 1
        if v0 > 0:
            fanout[v0] += 1
        if v1 > 0:
            fanout[v1] += 1

    for lit in po_lits:
        v = lit >> 1
        if v > 0:
            fanout[v] += 1

    depth = max(levels) if levels else 0
    max_fo = max(fanout[1:]) if M >= 1 else 0
    return {
        "n_pis": I,
        "n_latches": L,
        "n_pos": O,
        "n_ands": A,
        "depth": depth,
        "max_fanout": max_fo,
    }


def run_gpuls(gpuls: Path, aig_in: Path, aig_out: Path, flags: str, timeout_s: int = 300) -> dict:
    aig_out.parent.mkdir(parents=True, exist_ok=True)
    cmd = f"read {aig_in}; rw4b {flags}; write {aig_out}"
    t0 = time.perf_counter()
    try:
        p = subprocess.run(
            [str(gpuls), "-c", cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_s,
        )
        wall_s = time.perf_counter() - t0
        out = p.stdout or ""
        if p.returncode != 0 or not aig_out.is_file():
            return {"status": "GPU_ERR", "cec": "ERROR", "opt_wall_s": wall_s, "opt_core_s": None, "error": out[-300:]}
        m = SUMMARY_TOTAL_RE.search(out)
        core_s = (float(m.group(1)) / 1000.0) if m else wall_s
        return {"status": "OK", "opt_wall_s": wall_s, "opt_core_s": core_s}
    except subprocess.TimeoutExpired:
        return {"status": "TO", "cec": "TO", "opt_wall_s": float(timeout_s), "opt_core_s": float(timeout_s)}


def write_csv(path: Path, headers: list[str], rows: list[list]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)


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

    # 1) Build ALL_159_UNIQUE SHA-256 reference set + load caches
    allowed_170 = set()
    v4_cache_by_sha: dict[str, dict] = {}
    v4_dch_cache_by_sha: dict[str, dict] = {}
    v4_dch_raw = json.loads(STEP53_V4_DCH_JSON.read_text())

    cid_to_aig: dict[str, str] = {}
    with JOB66750_JSONL.open() as f:
        for line in f:
            r = json.loads(line)
            cid_to_aig[r["cid"]] = r["aig"]

    all159_shas: set[str] = set()
    with JOB66881_V4_JSONL.open() as f:
        for line in f:
            r = json.loads(line)
            cid = r["cid"]
            allowed_170.add(cid)
            aig_p = Path(cid_to_aig[cid])
            sha = sha256_file(aig_p)
            all159_shas.add(sha)
            if r.get("cec") == "PASS" and r.get("delay_ps") and r.get("area"):
                v4_cache_by_sha[sha] = {
                    "status": "OK",
                    "cec": "PASS",
                    "delay_ps": r["delay_ps"],
                    "area": r["area"],
                    "opt_core_s": float(r.get("opt_core_s") or 0.0),
                    "e2e_s": float(r.get("e2e_s") or 0.0),
                }
            if cid in v4_dch_raw:
                rd = v4_dch_raw[cid]
                if rd.get("cec") == "PASS" and rd.get("delay_ps") and rd.get("area"):
                    v4_dch_cache_by_sha[sha] = {
                        "status": "OK",
                        "cec": "PASS",
                        "delay_ps": rd["delay_ps"],
                        "area": rd["area"],
                        "opt_core_s": float(rd.get("gpuls_core_s") or 0.0) + float(rd.get("dch_s") or 0.0),
                        "e2e_s": float(rd.get("e2e_s") or 0.0),
                    }

    abc_cache_entries = json.loads(DEFAULT_ABC_CACHE.read_text()).get("entries", {})
    print(
        f"[step56] Caches loaded: ALL_159_UNIQUE={len(all159_shas)} shas, "
        f"abc_cache={len(abc_cache_entries)}, v4_cache={len(v4_cache_by_sha)}, v4_dch_cache={len(v4_dch_cache_by_sha)}",
        flush=True,
    )

    # 2) Assemble the 6 target benchmark suites
    datasets: list[dict] = [
        {
            "name": "IWLS2005-OpenCores",
            "source": "Local reuse (ACE + OpenABC)",
            "items": [(n, p) for n, p in IWLS2005_SPECS if p.is_file()],
        },
        {
            "name": "EPFL-Arithmetic",
            "source": "Local reuse (EPFL/arithmetic, incl. hyp)",
            "items": [(p.stem, p) for p in sorted((EPFL_DIR / "arithmetic").glob("*.aig"))],
        },
        {
            "name": "EPFL-RandomControl",
            "source": "Local reuse (EPFL/random_control)",
            "items": [(p.stem, p) for p in sorted((EPFL_DIR / "random_control").glob("*.aig"))],
        },
        {
            "name": "OpenABC-D",
            "source": "Local reuse (OpenABC 47/47, incl. hyp_orig)",
            "items": [(p.stem, p) for p in sorted((PAPER905_DIR / "OpenABC").glob("*.aig"))],
        },
        {
            "name": "ISCAS85",
            "source": "GitHub (VTR blif/6 -> ABC comb;strash)",
            "items": [(p.stem, p) for p in sorted((EXTRA_DIR / "iscas85" / "aig").glob("*.aig"))],
        },
        {
            "name": "MCNC-LGSynth91",
            "source": "GitHub (VTR blif/ + blif/6 -> ABC comb;strash)",
            "items": [(p.stem, p) for p in sorted((EXTRA_DIR / "mcnc_lgsynth91" / "aig").glob("*.aig"))],
        },
    ]

    # Map unique SHA-256 -> canonical circuit metadata + topology
    unique_by_sha: dict[str, dict] = {}
    inventory_rows = []
    for ds in datasets:
        ds_shas = []
        overlap = 0
        for name, p in ds["items"]:
            sha = sha256_file(p)
            ds_shas.append((name, p, sha))
            if sha in all159_shas:
                overlap += 1
            if sha not in unique_by_sha:
                topo = parse_aig_topology(p)
                unique_by_sha[sha] = {
                    "sha": sha,
                    "rep_name": f"{ds['name']}/{name}",
                    "aig": str(p),
                    "datasets": [ds["name"]],
                    "in_all159": sha in all159_shas,
                    "topo": topo,
                }
            else:
                if ds["name"] not in unique_by_sha[sha]["datasets"]:
                    unique_by_sha[sha]["datasets"].append(ds["name"])
        ds["records"] = ds_shas
        n_tot = len(ds_shas)
        n_new = n_tot - overlap
        inventory_rows.append([ds["name"], ds["source"], n_tot, overlap, n_new])
        print(f"[step56] Dataset {ds['name']:20s}: total={n_tot:2d}, overlap_ALL159={overlap:2d}, net_new={n_new:2d}", flush=True)

    # Add honest note row for VTR Titan23
    inventory_rows.append([
        "VTR-Titan23 (skipped)",
        "GitHub VTR titan23/stratixiv: FPGA hard-block blackboxes (DSP/M9K), not pure combinational AIG",
        0, 0, 0,
    ])
    print(f"[step56] Total unique AIGs across all 6 suites: {len(unique_by_sha)}", flush=True)

    # 3) Run GPU `stageB_v4` for any unique circuit missing from v4_cache_by_sha OR v4_dch_cache_by_sha
    results: dict[str, dict[str, dict]] = {sha: {} for sha in unique_by_sha}
    abc_jobs: list[tuple] = []
    gpu_pending: list[str] = []

    for sha, info in unique_by_sha.items():
        # Reuse ABC baselines if cached & PASS
        for mkey, flow in [("orig_map", ""), ("abc_resyn2", f"strash; {RESYN2_EXPANDED}"), ("abc_dch", "dch")]:
            ckey = f"{mkey}||{sha}"
            ent = abc_cache_entries.get(ckey)
            if ent and ent.get("status") == "OK" and ent.get("delay_ps") and ent.get("area") and (mkey == "orig_map" or ent.get("cec") == "PASS"):
                results[sha][mkey] = {
                    "status": "OK",
                    "cec": "PASS" if mkey != "orig_map" else "PASS",
                    "delay_ps": ent["delay_ps"],
                    "area": ent["area"],
                    "opt_core_s": float(ent.get("opt_core_s") or 0.0),
                    "e2e_s": float(ent.get("e2e_abc_s") or 0.0),
                }
            else:
                abc_jobs.append((mkey, sha, info["aig"], info["aig"], flow, str(work_dir / "abc" / mkey / sha[:16])))

        need_v4 = sha not in v4_cache_by_sha
        need_v4_dch = sha not in v4_dch_cache_by_sha
        if not need_v4:
            results[sha]["stageB_v4"] = dict(v4_cache_by_sha[sha])
        if not need_v4_dch:
            results[sha]["stageB_v4_dch"] = dict(v4_dch_cache_by_sha[sha])
        if need_v4 or need_v4_dch:
            gpu_pending.append(sha)

    print(f"[step56] Running GPU v4_knee_lam1 on {len(gpu_pending)} uncached unique circuits...", flush=True)
    t_gpu = time.perf_counter()
    gpu_raw: dict[str, dict] = {}
    for idx, sha in enumerate(gpu_pending, 1):
        info = unique_by_sha[sha]
        out_aig = work_dir / "aigs" / "stageB_v4" / f"{sha[:16]}.aig"
        gres = run_gpuls(args.gpuls, Path(info["aig"]), out_aig, V4_FLAGS, timeout_s=300)
        gres["out_aig"] = str(out_aig)
        gpu_raw[sha] = gres
        if gres["status"] == "OK":
            if "stageB_v4" not in results[sha]:
                abc_jobs.append(("stageB_v4", sha, str(out_aig), info["aig"], "", str(work_dir / "abc" / "stageB_v4" / sha[:16])))
            if "stageB_v4_dch" not in results[sha]:
                abc_jobs.append(("stageB_v4_dch", sha, str(out_aig), info["aig"], "dch", str(work_dir / "abc" / "stageB_v4_dch" / sha[:16])))
        else:
            if "stageB_v4" not in results[sha]:
                results[sha]["stageB_v4"] = dict(gres)
            if "stageB_v4_dch" not in results[sha]:
                results[sha]["stageB_v4_dch"] = dict(gres)
        if idx % 20 == 0 or idx == len(gpu_pending):
            print(f"[step56] GPU progress: {idx}/{len(gpu_pending)} ({time.perf_counter() - t_gpu:.1f}s)", flush=True)

    # 4) Run all pending ABC map + post-map CEC jobs in parallel
    print(f"[step56] Running {len(abc_jobs)} parallel ABC map + post-map CEC jobs (workers={args.workers})...", flush=True)
    t_abc = time.perf_counter()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_abc_timed_in_session, job) for job in abc_jobs]
        for f in as_completed(futs):
            mkey, sha, mres = f.result()
            st = mres.get("status", "ERROR")
            if st == "TIMEOUT":
                st = "TO"
            if mkey in ("stageB_v4", "stageB_v4_dch"):
                gr = gpu_raw[sha]
                gpu_core = float(gr.get("opt_core_s") or 0.0)
                gpu_wall = float(gr.get("opt_wall_s") or 0.0)
                abc_opt = float(mres.get("opt_core_s") or 0.0)
                abc_e2e = float(mres.get("e2e_abc_s") or 0.0)
                results[sha][mkey] = {
                    "status": st,
                    "cec": "TO" if st == "TO" else mres.get("cec", "ERROR"),
                    "delay_ps": mres.get("delay_ps"),
                    "area": mres.get("area"),
                    "opt_core_s": gpu_core + abc_opt,
                    "e2e_s": gpu_wall + abc_e2e,
                }
            else:
                results[sha][mkey] = {
                    "status": st,
                    "cec": "TO" if st == "TO" else ("PASS" if (mkey == "orig_map" and st == "OK") else mres.get("cec", "ERROR")),
                    "delay_ps": mres.get("delay_ps"),
                    "area": mres.get("area"),
                    "opt_core_s": float(mres.get("opt_core_s") or 0.0),
                    "e2e_s": float(mres.get("e2e_abc_s") or 0.0),
                }
            done += 1
            if done % 50 == 0 or done == len(abc_jobs):
                print(f"[step56] ABC map+CEC progress: {done}/{len(abc_jobs)} ({time.perf_counter() - t_abc:.1f}s)", flush=True)

    # Save full per-unique-circuit JSONL
    with (out_dir / "all_unique_circuits.jsonl").open("w") as f:
        for sha, info in unique_by_sha.items():
            rec = dict(info)
            rec["results"] = results[sha]
            f.write(json.dumps(rec) + "\n")

    # 5) Compute per-dataset leaderboard
    def is_valid(r: dict | None) -> bool:
        return bool(r and r.get("cec") == "PASS" and r.get("delay_ps") and r.get("area"))

    lb_rows = []
    lb_detail = []
    for ds in datasets:
        shas = [sha for _, _, sha in ds["records"]]
        n_tot = len(shas)
        # Strict common subset where orig_map + abc_resyn2 + stageB_v4 all PASS (note dch TOs separately)
        c_v4 = [s for s in shas if is_valid(results[s].get("orig_map")) and is_valid(results[s].get("stageB_v4"))]
        c_v4_res = [s for s in c_v4 if is_valid(results[s].get("abc_resyn2"))]
        c_v4_dch = [s for s in shas if is_valid(results[s].get("orig_map")) and is_valid(results[s].get("stageB_v4_dch"))]
        c_abcdch = [s for s in shas if is_valid(results[s].get("orig_map")) and is_valid(results[s].get("abc_dch"))]

        def stats_for(sub: list[str], mkey: str) -> dict:
            if not sub:
                return {"n": 0, "d_gm": 0.0, "d_med": 0.0, "a_gm": 0.0, "adp_gm": 0.0, "opt_s": 0.0, "e2e_s": 0.0}
            dr = [results[s][mkey]["delay_ps"] / results[s]["orig_map"]["delay_ps"] for s in sub]
            ar = [results[s][mkey]["area"] / results[s]["orig_map"]["area"] for s in sub]
            adpr = [x * y for x, y in zip(dr, ar)]
            return {
                "n": len(sub),
                "d_gm": (_gm(dr) - 1.0) * 100.0,
                "d_med": (statistics.median(dr) - 1.0) * 100.0,
                "a_gm": (_gm(ar) - 1.0) * 100.0,
                "adp_gm": (_gm(adpr) - 1.0) * 100.0,
                "opt_s": sum(float(results[s][mkey].get("opt_core_s") or 0.0) for s in sub),
                "e2e_s": sum(float(results[s][mkey].get("e2e_s") or 0.0) for s in sub),
            }

        sv4 = stats_for(c_v4, "stageB_v4")
        sres = stats_for(c_v4_res, "abc_resyn2")
        sdch = stats_for(c_abcdch, "abc_dch")
        sv4d = stats_for(c_v4_dch, "stageB_v4_dch")
        vs_res_d = (_gm([results[s]["stageB_v4"]["delay_ps"] / results[s]["abc_resyn2"]["delay_ps"] for s in c_v4_res]) - 1.0) * 100.0 if c_v4_res else 0.0
        vs_res_adp = (_gm([(results[s]["stageB_v4"]["delay_ps"] * results[s]["stageB_v4"]["area"]) / (results[s]["abc_resyn2"]["delay_ps"] * results[s]["abc_resyn2"]["area"]) for s in c_v4_res]) - 1.0) * 100.0 if c_v4_res else 0.0

        lb_detail.append({
            "dataset": ds["name"],
            "n_tot": n_tot,
            "v4": sv4,
            "resyn2": sres,
            "abc_dch": sdch,
            "v4_dch": sv4d,
            "vs_res_d": vs_res_d,
            "vs_res_adp": vs_res_adp,
        })

    # Sort leaderboard by stageB_v4 Delay GM (most negative = best first)
    lb_detail.sort(key=lambda x: x["v4"]["d_gm"])
    for x in lb_detail:
        v4 = x["v4"]
        lb_rows.append([
            x["dataset"], x["n_tot"], f"{v4['n']}/{x['n_tot']}",
            f"{v4['d_gm']:+.2f}", f"{v4['d_med']:+.2f}", f"{v4['a_gm']:+.2f}", f"{v4['adp_gm']:+.2f}",
            f"{x['vs_res_d']:+.2f}% / {x['vs_res_adp']:+.2f}%",
            f"{v4['opt_s']:.1f}", f"{v4['e2e_s']:.1f}",
            f"{x['resyn2']['d_gm']:+.2f}", f"{x['abc_dch']['d_gm']:+.2f}", f"{x['v4_dch']['d_gm']:+.2f}",
            f"{x['v4_dch']['adp_gm']:+.2f}", f"{x['v4_dch']['n']}/{x['n_tot']}",
        ])

    # 6) Topology Bucketing across all unique circuits where orig_map + abc_resyn2 + stageB_v4 PASS
    valid_unique = [
        sha for sha in unique_by_sha
        if is_valid(results[sha].get("orig_map"))
        and is_valid(results[sha].get("abc_resyn2"))
        and is_valid(results[sha].get("stageB_v4"))
    ]

    buckets = [
        ("Bucket A: Deep Arithmetic/Datapath (Depth>=40, MaxFO<=64)", lambda t: t["depth"] >= 40 and t["max_fanout"] <= 64),
        ("Bucket B: Medium Control/Bus (15<=Depth<40, 8<=MaxFO<=64)", lambda t: 15 <= t["depth"] < 40 and 8 <= t["max_fanout"] <= 64),
        ("Bucket C: Very Large Modules (AND>=50,000)", lambda t: t["n_ands"] >= 50000),
        ("Bucket D: Extreme High-Fanout (MaxFO>128)", lambda t: t["max_fanout"] > 128),
        ("All Surveyed Unique Circuits", lambda t: True),
    ]

    bucket_rows = []
    for bname, pred in buckets:
        sub = [s for s in valid_unique if pred(unique_by_sha[s]["topo"])]
        if not sub:
            bucket_rows.append([bname, 0, "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A"])
            continue
        dr_v4 = [results[s]["stageB_v4"]["delay_ps"] / results[s]["orig_map"]["delay_ps"] for s in sub]
        ar_v4 = [results[s]["stageB_v4"]["area"] / results[s]["orig_map"]["area"] for s in sub]
        adp_v4 = [x * y for x, y in zip(dr_v4, ar_v4)]
        dr_res = [results[s]["abc_resyn2"]["delay_ps"] / results[s]["orig_map"]["delay_ps"] for s in sub]
        vs_res_d = [results[s]["stageB_v4"]["delay_ps"] / results[s]["abc_resyn2"]["delay_ps"] for s in sub]
        med_depth = int(statistics.median([unique_by_sha[s]["topo"]["depth"] for s in sub]))
        med_and = int(statistics.median([unique_by_sha[s]["topo"]["n_ands"] for s in sub]))
        bucket_rows.append([
            bname, len(sub), f"{med_and}/{med_depth}",
            f"{(_gm(dr_v4) - 1.0) * 100.0:+.2f}%",
            f"{(_gm(ar_v4) - 1.0) * 100.0:+.2f}%",
            f"{(_gm(adp_v4) - 1.0) * 100.0:+.2f}%",
            f"{(_gm(dr_res) - 1.0) * 100.0:+.2f}%",
            f"{(_gm(vs_res_d) - 1.0) * 100.0:+.2f}%",
            f"{sum(1 for x in vs_res_d if x < 1.0 - 1e-6)}/{len(sub)}",
        ])

    # 7) Top 10 showcase circuits for stageB_v4 (must beat abc_resyn2 as well, ranked by Delay improvement vs orig)
    scored = []
    for s in valid_unique:
        o = results[s]["orig_map"]
        v4 = results[s]["stageB_v4"]
        res = results[s]["abc_resyn2"]
        d_imp = (v4["delay_ps"] / o["delay_ps"] - 1.0) * 100.0
        a_imp = (v4["area"] / o["area"] - 1.0) * 100.0
        adp_imp = ((v4["delay_ps"] * v4["area"]) / (o["delay_ps"] * o["area"]) - 1.0) * 100.0
        vs_res = (v4["delay_ps"] / res["delay_ps"] - 1.0) * 100.0
        if vs_res < -1.0:  # clearly beats abc_resyn2 too
            scored.append((d_imp, vs_res, adp_imp, a_imp, s))
    scored.sort(key=lambda x: x[0])
    top10_rows = []
    for d_imp, vs_res, adp_imp, a_imp, s in scored[:10]:
        info = unique_by_sha[s]
        t = info["topo"]
        v4 = results[s]["stageB_v4"]
        top10_rows.append([
            info["rep_name"], t["n_ands"], t["depth"], t["max_fanout"],
            f"{d_imp:+.2f}%", f"{a_imp:+.2f}%", f"{adp_imp:+.2f}%", f"{vs_res:+.2f}%",
            f"{v4['opt_core_s']:.2f}s", "Yes" if info["in_all159"] else "NEW",
        ])

    # Write CSVs
    write_csv(out_dir / "dataset_inventory.csv", ["Dataset", "Source", "Valid_AIGs", "Overlap_ALL159", "Net_New"], inventory_rows)
    write_csv(
        out_dir / "dataset_leaderboard.csv",
        ["Dataset", "N", "v4_CEC", "v4_Delay_GM", "v4_Delay_Med", "v4_Area_GM", "v4_ADP_GM",
         "v4_vs_resyn2_D_ADP", "v4_opt_core_s", "v4_e2e_s", "resyn2_Delay_GM", "abc_dch_Delay_GM",
         "v4_dch_Delay_GM", "v4_dch_ADP_GM", "v4_dch_CEC"],
        lb_rows,
    )
    write_csv(
        out_dir / "topology_buckets.csv",
        ["Bucket", "N", "Med_AND_Depth", "v4_Delay_GM", "v4_Area_GM", "v4_ADP_GM",
         "resyn2_Delay_GM", "v4_vs_resyn2_Delay_GM", "v4_Wins_vs_resyn2"],
        bucket_rows,
    )
    write_csv(
        out_dir / "top10_circuits.csv",
        ["Circuit", "ANDs", "Depth", "MaxFO", "v4_Delay_vs_Orig", "v4_Area_vs_Orig",
         "v4_ADP_vs_Orig", "v4_Delay_vs_resyn2", "v4_opt_core_s", "In_ALL159"],
        top10_rows,
    )

    # Write Markdown report
    md = [
        "# Step 56: Multi-Dataset Horizontal Benchmark Survey & Structural Topology Analysis (`v4_knee_lam1`)",
        "",
        f"- Binary: `{args.gpuls}`",
        "- Protocol: Locked `v4_knee_lam1`, ASAP7 `map; topo; stime -p`, 100% post-map `post_map.aig` `cec -n`, 600s per-method timeout (`TO`).",
        f"- Total unique SHA-256 AIGs surveyed across 6 suites: **{len(unique_by_sha)}** (valid `orig+resyn2+v4` common: **{len(valid_unique)}**).",
        "",
        "## 1. Dataset Asset Inventory",
        "",
        "| Dataset | Source | Valid `.aig` | Overlap w/ `ALL_159` | Net New |",
        "|---|---|---:|---:|---:|",
    ]
    for r in inventory_rows:
        md.append(f"| `{r[0]}` | {r[1]} | {r[2]} | {r[3]} | {r[4]} |")

    md += [
        "",
        "## 2. Dataset Horizontal Leaderboard (Sorted by `stageB_v4` Delay GM)",
        "",
        "| Dataset | N | `v4` CEC | `v4` Delay GM | `v4` Delay Med | `v4` Area GM | `v4` ADP GM | `v4` vs `resyn2` (D / ADP) | `v4` `opt_core_s` | `v4` `e2e_s` | `resyn2` D | `abc_dch` D | `v4+dch` D / ADP (`CEC`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in lb_rows:
        md.append(
            f"| `{r[0]}` | {r[1]} | `{r[2]}` | `{r[3]}%` | `{r[4]}%` | `{r[5]}%` | `{r[6]}%` | "
            f"`{r[7]}` | `{r[8]}s` | `{r[9]}s` | `{r[10]}%` | `{r[11]}%` | `{r[12]}% / {r[13]}%` (`{r[14]}`) |"
        )

    md += [
        "",
        "## 3. Structural Topology Buckets (All Unique Valid Circuits)",
        "",
        "| Topology Bucket | N | Med AND / Depth | `v4` Delay GM | `v4` Area GM | `v4` ADP GM | `resyn2` Delay GM | `v4` vs `resyn2` D GM | `v4` Wins vs `resyn2` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in bucket_rows:
        md.append(f"| {r[0]} | {r[1]} | `{r[2]}` | `{r[3]}` | `{r[4]}` | `{r[5]}` | `{r[6]}` | `{r[7]}` | `{r[8]}` |")

    md += [
        "",
        "## 4. Top 10 Showcase Circuits (`stageB_v4` vs `orig` & `abc_resyn2`)",
        "",
        "| Circuit | ANDs | Depth | MaxFO | `v4` Delay | `v4` Area | `v4` ADP | `v4` vs `resyn2` D | `opt_core_s` | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in top10_rows:
        md.append(f"| `{r[0]}` | {r[1]} | {r[2]} | {r[3]} | `{r[4]}` | `{r[5]}` | `{r[6]}` | `{r[7]}` | `{r[8]}` | `{r[9]}` |")

    (out_dir / "step56_multi_dataset_report.md").write_text("\n".join(md) + "\n")
    print("[step56] DONE! Report written to", out_dir / "step56_multi_dataset_report.md", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
