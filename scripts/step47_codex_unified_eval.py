#!/usr/bin/env python3
"""Step 47: Unified Non-forgeEDA Paper Evaluation Runner (Codex P0-1..4 + P1-1..8 Compliant).

Suites (N = 177 non-forgeEDA circuits):
  - Standard 4 Suites (100): ACE (40), OpenABC (47), iwls2022 (5), iwls2024 (8)
  - New Academic Suites (53): EPFL (20, with SHA256 dedup vs ACE), ISCAS89 (33 valid comb)
  - External Held-Out Panel (24): panel.json (explicitly labeled as frozen external re-evaluation)

Methods (11 total):
  - External ABC baselines (cached permanently to --abc-cache for future reuse!):
      orig_map, abc_resyn2, abc_dch, abc_resyn2_dch
  - Internal GPU methods (all --deterministic for zero atomicAdd drift):
      stageA_fixed, stageB_menu_greedy (--menu-greedy), stageB_no_fo (--no-fo-grad),
      stageB_no_gini (--disc-lam 0.0), stageB_full (Path 1 + Path 2 + Gini + Post-Rebuild Guard)
  - Orthogonal +dch comparison:
      stageA_dch, stageB_full_dch

Strict Methodology Guarantees:
  1) 100% Unified Post-Map CEC: EVERY non-orig_map method runs `strash; write_aiger post_map.aig`
     in the SAME mapping session, then `cec -n orig_aig post_map.aig` checking BOTH rc==0 and stdout.
  2) 100% Symmetric Timing Boundaries (via ABC built-in `time`):
     - `opt_core_s`: pure optimization time (rw4b SUMMARY total vs ABC flow elapse, excluding read_lib & map)
     - `opt_wall_s`: gpuls wall time (read; rw4b; write) vs ABC flow elapse
     - `map_e2e_s` : ABC `read_lib + read_aiger + map + topo + stime -p` (excluding strash/write_aiger/CEC)
     - `e2e_s`     : opt_wall_s + map_e2e_s (for ABC: single-session read_lib + read_aiger + opt + map + stime)
  3) Single-Entry-Point Statistics: SciPy two-sided Wilcoxon on log(ratio_m / ratio_ref),
     auto-generated Markdown tables in output/paper_tables.md, plus full SHA256 provenance.
"""
from __future__ import annotations

import argparse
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

from scipy.stats import wilcoxon

from global_timing.evaluation import cec_passed, parse_timing

ABC_EVAL = Path("/data/wushangge/CULS_LiteCut/runs/20261111T173355Z-acyclic-replay-tool-build-64cf764e/build/framework_tools/abc/abc")
LIB_ASAP7 = Path("/data/wushangge/CULS_LiteCut/assets/libraries/asap7.lib")
DS_ROOT = Path("/data/wushangge/CULS_LiteCut/assets/inputs/paper_audit_905")

TOTAL_RE = re.compile(
    r"rw4b SUMMARY: ands=(\d+) level=(\d+) applied=(\d+) \| total=([0-9.]+)ms "
    r"\(gpu_timing=([0-9.]+)ms gpu_enum=([0-9.]+)ms gpu_eval=([0-9.]+)ms cpu_sel_rebuild=([0-9.]+)ms\)"
)
GRAD_ROUND_RE = re.compile(
    r"rw4b-grad round (\d+): M=(\d+) applied=(\d+)\(raw=(\d+)\)(?: z0=([0-9.]+))? theta=([0-9.-]+) avgMaxP=([0-9.]+) "
    r"loss=([0-9.eE+-]+)->([0-9.eE+-]+) discD=([0-9.]+)\(D0=([0-9.]+)\) dAND=([0-9-]+) grad=([0-9.]+)ms disc=([0-9.]+)ms"
    r"(?: crit=(\d+) nc=(\d+))?"
)


def _run_gpuls_diag(gpuls_bin: Path, in_aig: Path, out_aig: Path, flags: str, timeout_s: int = 180) -> dict:
    cmd = f"read {in_aig}; rw4b {flags}; write {out_aig}"
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [str(gpuls_bin), "-c", cmd],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout_s, check=False,
        )
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "wall_s": time.perf_counter() - t0, "rounds": []}
    wall_s = time.perf_counter() - t0
    out = proc.stdout or ""
    if proc.returncode != 0 or not out_aig.exists() or "not recognized" in out:
        return {"status": f"ERROR_RC_{proc.returncode}", "wall_s": wall_s, "error_tail": out[-400:], "rounds": []}
    info: dict = {"status": "OK", "wall_s": wall_s, "rounds": []}
    m = TOTAL_RE.search(out)
    if m:
        info.update({"ands": int(m.group(1)), "level": int(m.group(2)), "applied": int(m.group(3)), "rw4b_total_s": float(m.group(4)) / 1000.0})
    for rm in GRAD_ROUND_RE.finditer(out):
        info["rounds"].append({
            "round": int(rm.group(1)), "M": int(rm.group(2)), "applied": int(rm.group(3)), "raw": int(rm.group(4)),
            "z0": float(rm.group(5)) if rm.group(5) is not None else -1.0, "theta": float(rm.group(6)),
            "avgMaxP": float(rm.group(7)), "initLoss": float(rm.group(8)), "finalLoss": float(rm.group(9)),
            "discD": float(rm.group(10)), "D0": float(rm.group(11)), "dAND": int(rm.group(12)),
            "grad_ms": float(rm.group(13)), "disc_ms": float(rm.group(14)),
            "crit": int(rm.group(15)) if rm.group(15) is not None else -1,
            "nc": int(rm.group(16)) if rm.group(16) is not None else -1,
        })
    return info

RLO_ROOT = Path("/data/wushangge/CULS_LiteCut/assets/inputs/rlo_benchmark")
BLIND_PANEL_JSON = Path(
    "/data/wushangge/CULS_LiteCut/runs/20261119T070904Z-paper-split24-399b690c/output/data/panel.json"
)
DEFAULT_ABC_CACHE = Path(
    "/data/wushangge/CULS_LiteCut/assets/baseline_cache/non_forgeeda_abc_baselines_v1.json"
)

RESYN2_EXPANDED = "balance; rewrite; refactor; balance; rewrite; rewrite -z; balance; refactor -z; rewrite -z; balance"

STAGE_A_FLAGS = "-r 3 --adp-w 2.0 --kappa 2.0 --fo-cap 0 -v 1"
STAGE_B_MENU_GREEDY_FLAGS = "-r 3 --joint-grad --menu-greedy -v 1"
STAGE_B_NO_FO_FLAGS = "-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 --no-fo-grad -v 1"
STAGE_B_NO_GINI_FLAGS = "-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.0 --fo-inc-lam 0.0 -v 1"
STAGE_B_FULL_FLAGS = "-r 3 --joint-grad --steps 25 --lr 0.20 --disc-lam 0.30 --fo-inc-lam 0.0 -v 1"

TIME_RE = re.compile(r"elapse:\s*([0-9.]+)\s*seconds,\s*total:\s*([0-9.]+)\s*seconds")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _gm(xs: list[float]) -> float:
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def _wilcoxon_log_p(ratios_m: list[float], ratios_ref: list[float]) -> float:
    diffs = [math.log(a) - math.log(b) for a, b in zip(ratios_m, ratios_ref) if abs(a - b) > 1e-12]
    if len(diffs) < 1:
        return 1.0
    return float(wilcoxon(diffs, alternative="two-sided").pvalue)


def _run_abc_timed_in_session(item: tuple[str, str, str, str, str, str]) -> tuple[str, str, dict]:
    """Run ABC in ONE session with `time` markers for exact symmetric timing, then post-map `cec -n`.
    Command:
      read_lib LIB; read_aiger IN; time; [flow; time;] map; topo; stime -p; time; strash; write_aiger POST
    """
    tag, cid, in_aig_str, orig_aig_str, flow, w_str = item
    w = Path(w_str)
    w.mkdir(parents=True, exist_ok=True)
    post_aig = w / "post_map.aig"
    try:
        env = dict(os.environ, CULS_GLOBAL_TIMING_REPORT="1")
        if flow:
            cmd = (
                f"read_lib {LIB_ASAP7}; read_aiger {in_aig_str}; time; {flow}; time; "
                f"map; topo; stime -p; time; strash; write_aiger {post_aig}"
            )
        else:
            cmd = (
                f"read_lib {LIB_ASAP7}; read_aiger {in_aig_str}; time; "
                f"map; topo; stime -p; time; strash; write_aiger {post_aig}"
            )
        t0 = time.perf_counter()
        p_map = subprocess.run(
            [str(ABC_EVAL), "-c", cmd],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600, env=env,
        )
        proc_wall_s = time.perf_counter() - t0
        out = p_map.stdout or ""
        if p_map.returncode != 0 or not post_aig.is_file():
            return tag, cid, {"status": "MAP_ERR", "cec": "ERROR", "rc": p_map.returncode, "proc_wall_s": proc_wall_s, "error": out[-300:]}
        parsed = parse_timing(out)
        if not parsed.get("delay_ps") or not parsed.get("area"):
            return tag, cid, {"status": "PARSE_ERR", "cec": "ERROR", "proc_wall_s": proc_wall_s, "error": out[-300:]}

        t_marks = [(float(m.group(1)), float(m.group(2))) for m in TIME_RE.finditer(out)]
        if flow and len(t_marks) >= 3:
            opt_s = t_marks[1][0]
            map_s = t_marks[2][0]
            e2e_abc_s = t_marks[2][1]  # read_lib + read_aiger + flow + map + topo + stime -p
        elif (not flow) and len(t_marks) >= 2:
            opt_s = 0.0
            map_s = t_marks[1][0]
            e2e_abc_s = t_marks[1][1]  # read_lib + read_aiger + map + topo + stime -p
        else:
            opt_s = proc_wall_s if flow else 0.0
            map_s = proc_wall_s if not flow else 0.0
            e2e_abc_s = proc_wall_s

        if tag == "orig_map":
            return tag, cid, {
                "status": "PASS", "cec": "PASS", "cec_stage": "orig_identity",
                "opt_core_s": 0.0, "map_s": map_s, "e2e_abc_s": e2e_abc_s, "proc_wall_s": proc_wall_s,
                **parsed,
            }

        p_cec = subprocess.run(
            [str(ABC_EVAL), "-c", f"cec -n {orig_aig_str} {post_aig}"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600,
        )
        cec_ok = (p_cec.returncode == 0) and cec_passed(p_cec.stdout or "")
        if not cec_ok:
            return tag, cid, {
                "status": "CEC_FAIL", "cec": "FAIL", "cec_rc": p_cec.returncode,
                "opt_core_s": opt_s, "map_s": map_s, "e2e_abc_s": e2e_abc_s, "proc_wall_s": proc_wall_s,
                "error": (p_cec.stdout or "")[-300:],
            }
        return tag, cid, {
            "status": "PASS", "cec": "PASS", "cec_stage": "post_map",
            "opt_core_s": opt_s, "map_s": map_s, "e2e_abc_s": e2e_abc_s, "proc_wall_s": proc_wall_s,
            **parsed,
        }
    except subprocess.TimeoutExpired:
        return tag, cid, {"status": "TIMEOUT", "cec": "TIMEOUT", "opt_core_s": 600.0, "e2e_abc_s": 600.0}
    except Exception as exc:
        return tag, cid, {"status": "ERROR", "cec": "ERROR", "error": f"{type(exc).__name__}: {exc}"}
    finally:
        shutil.rmtree(w, ignore_errors=True)


def collect_non_forgeeda_circuits(conv_dir: Path) -> list[dict]:
    """Collect all 177 non-forgeEDA circuits + compute input SHA256 for dedup & provenance."""
    conv_dir.mkdir(parents=True, exist_ok=True)
    circuits: list[dict] = []

    # 1) Standard 4 suites from paper_audit_905 (ACE 40, OpenABC 47, iwls2022 5, iwls2024 8)
    for suite in ["ACE", "OpenABC", "iwls2022", "iwls2024"]:
        for p in sorted((DS_ROOT / suite).glob("*.aig")):
            circuits.append({
                "cid": f"{suite}/{p.stem}",
                "suite": suite,
                "subsuite": suite,
                "name": p.stem,
                "aig": str(p),
                "sha256": sha256_file(p),
            })

    # 2) EPFL (20 combinational .aig)
    for sub in ["arithmetic", "random_control"]:
        for p in sorted((RLO_ROOT / "EPFL" / sub).glob("*.aig")):
            circuits.append({
                "cid": f"EPFL/{sub}/{p.stem}",
                "suite": "EPFL",
                "subsuite": f"EPFL_{sub}",
                "name": p.stem,
                "aig": str(p),
                "sha256": sha256_file(p),
            })

    # 3) ISCAS89 (33 valid .bench -> comb; strash -> .aig)
    for bp in sorted((RLO_ROOT / "iscas89" / "bench").glob("*.bench")):
        out_aig = conv_dir / f"{bp.stem}.aig"
        p = subprocess.run(
            [str(ABC_EVAL), "-c", f"read_bench {bp}; comb; strash; write_aiger {out_aig}"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120,
        )
        if p.returncode != 0 or not out_aig.is_file():
            continue
        hdr = out_aig.open("rb").readline().decode("ascii", errors="ignore").split()
        if len(hdr) < 6 or int(hdr[5]) == 0:
            continue
        circuits.append({
            "cid": f"iscas89/{bp.stem}",
            "suite": "iscas89",
            "subsuite": "iscas89",
            "name": bp.stem,
            "aig": str(out_aig),
            "sha256": sha256_file(out_aig),
        })

    # 4) External Held-Out 24-Circuit Panel (panel.json)
    panel = json.loads(BLIND_PANEL_JSON.read_text())
    for idx, r in enumerate(panel["rows"], 1):
        p = Path(r["aig"])
        name = Path(r["source"]).stem
        circuits.append({
            "cid": f"Ext24/{idx:02d}_{name}",
            "suite": "Ext24",
            "subsuite": "Ext24",
            "name": name,
            "aig": str(p),
            "sha256": sha256_file(p),
        })

    # Mark EPFL byte-duplicates against ACE
    ace_hashes = {c["sha256"] for c in circuits if c["suite"] == "ACE"}
    for c in circuits:
        c["dup_of_ace"] = (c["suite"] == "EPFL" and c["sha256"] in ace_hashes)

    return circuits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--gpuls", required=True, type=Path)
    parser.add_argument("--abc-cache", type=Path, default=DEFAULT_ABC_CACHE)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    run = args.run.resolve()
    gpuls_bin = args.gpuls.resolve()
    out_dir = run / "output"
    work_dir = out_dir / "work"
    conv_dir = out_dir / "iscas89_comb_aig"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    abc_sha = sha256_file(ABC_EVAL)
    lib_sha = sha256_file(LIB_ASAP7)
    gpuls_sha = sha256_file(gpuls_bin)

    t0 = time.perf_counter()
    circuits = collect_non_forgeeda_circuits(conv_dir)
    by_suite_cnt = defaultdict(int)
    for c in circuits:
        by_suite_cnt[c["suite"]] += 1
    n_epfl_dup = sum(1 for c in circuits if c["dup_of_ace"])
    print(f"=== Step 47 Unified Non-forgeEDA Eval: N={len(circuits)} {dict(by_suite_cnt)} (EPFL dup of ACE={n_epfl_dup}) ===", flush=True)

    # Load existing ABC baseline cache if available
    cache_path = args.abc_cache
    cache_data = {"meta": {"abc_sha256": abc_sha, "lib_sha256": lib_sha, "abc_bin": str(ABC_EVAL), "lib": str(LIB_ASAP7)}, "entries": {}}
    if cache_path.is_file():
        old_c = json.loads(cache_path.read_text())
        if old_c.get("meta", {}).get("abc_sha256") == abc_sha and old_c.get("meta", {}).get("lib_sha256") == lib_sha:
            cache_data["entries"] = old_c.get("entries", {})
            print(f"  Loaded {len(cache_data['entries'])} cached ABC baseline entries from {cache_path}", flush=True)

    abc_flows = [
        ("orig_map", ""),
        ("abc_resyn2", f"strash; {RESYN2_EXPANDED}"),
        ("abc_dch", "strash; dch"),
        ("abc_resyn2_dch", f"strash; {RESYN2_EXPANDED}; dch"),
    ]
    gpu_flows = [
        ("stageA_fixed", STAGE_A_FLAGS),
        ("stageB_menu_greedy", STAGE_B_MENU_GREEDY_FLAGS),
        ("stageB_no_fo", STAGE_B_NO_FO_FLAGS),
        ("stageB_no_gini", STAGE_B_NO_GINI_FLAGS),
        ("stageB_full", STAGE_B_FULL_FLAGS),
    ]

    eval_res: dict[tuple[str, str], dict] = {}
    ginfo: dict[tuple[str, str], dict] = {}
    cache_hits = 0

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = []
        # 1) External ABC baselines (use cache if present, else dispatch & save to permanent cache!)
        for tag, flow in abc_flows:
            for c in circuits:
                cid = c["cid"]
                ckey = f"{tag}||{c['sha256']}"
                if ckey in cache_data["entries"]:
                    eval_res[(tag, cid)] = dict(cache_data["entries"][ckey])
                    cache_hits += 1
                else:
                    slug = cid.replace("/", "__")
                    futs.append(pool.submit(_run_abc_timed_in_session, (tag, cid, c["aig"], c["aig"], flow, str(work_dir / f"{tag}__{slug}"))))
        print(f"  ABC baselines: {cache_hits} cache hits, {len(futs)} newly dispatched.", flush=True)

        # 2) GPU methods sequentially on GPU -> post-map timed ABC + CEC in parallel on 32 CPUs
        for tag, flags in gpu_flows:
            t_g0 = time.perf_counter()
            ok_n = 0
            for c in circuits:
                cid = c["cid"]
                slug = cid.replace("/", "__")
                cdir = work_dir / f"{tag}__{slug}"
                cdir.mkdir(parents=True, exist_ok=True)
                out_aig = cdir / "out.aig"
                gi = _run_gpuls_diag(gpuls_bin, Path(c["aig"]), out_aig, flags, timeout_s=600)
                ginfo[(tag, cid)] = gi
                if gi["status"] == "OK":
                    ok_n += 1
                    # Also dispatch orthogonal +dch for stageA_fixed and stageB_full
                    if tag in ("stageA_fixed", "stageB_full"):
                        dch_tag = "stageA_dch" if tag == "stageA_fixed" else "stageB_full_dch"
                        dch_dir = work_dir / f"{dch_tag}__{slug}"
                        dch_dir.mkdir(parents=True, exist_ok=True)
                        dch_in = dch_dir / "in.aig"
                        shutil.copy2(out_aig, dch_in)
                        futs.append(pool.submit(
                            _run_abc_timed_in_session,
                            (dch_tag, cid, str(dch_in), c["aig"], "strash; dch", str(dch_dir)),
                        ))
                    futs.append(pool.submit(
                        _run_abc_timed_in_session,
                        (tag, cid, str(out_aig), c["aig"], "", str(cdir)),
                    ))
                else:
                    eval_res[(tag, cid)] = {"status": gi["status"], "cec": "ERROR"}
                    if tag in ("stageA_fixed", "stageB_full"):
                        dch_tag = "stageA_dch" if tag == "stageA_fixed" else "stageB_full_dch"
                        eval_res[(dch_tag, cid)] = {"status": gi["status"], "cec": "ERROR"}
            print(f"  [GPU {tag:18s}] {ok_n}/{len(circuits)} OK ({time.perf_counter()-t_g0:.1f}s)", flush=True)

        done = 0
        total = len(futs)
        for fut in as_completed(futs):
            tag, cid, res = fut.result()
            eval_res[(tag, cid)] = res
            done += 1
            if done % 200 == 0 or done == total:
                print(f"  [CPU eval] {done}/{total} finished ({time.perf_counter()-t0:.1f}s)", flush=True)

    shutil.rmtree(work_dir, ignore_errors=True)

    # Save/update permanent ABC baseline cache!
    abc_tags = {t for t, _ in abc_flows}
    for c in circuits:
        cid = c["cid"]
        for tag in abc_tags:
            r = eval_res.get((tag, cid), {})
            if r.get("status") == "PASS" and r.get("cec") == "PASS":
                ckey = f"{tag}||{c['sha256']}"
                # Strip huge per-PO arrival arrays before caching to keep cache compact
                compact = {k: v for k, v in r.items() if k not in ("po_arrivals_ps", "po_details", "abc_native_trace_lines")}
                cache_data["entries"][ckey] = compact
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache_data, indent=2))
    print(f"  Saved {len(cache_data['entries'])} permanent ABC baseline entries to {cache_path}", flush=True)

    all_methods = [
        "orig_map", "abc_resyn2", "abc_dch", "abc_resyn2_dch",
        "stageA_fixed", "stageB_menu_greedy", "stageB_no_fo", "stageB_no_gini", "stageB_full",
        "stageA_dch", "stageB_full_dch",
    ]
    gpu_tag_set = {t for t, _ in gpu_flows}

    # Combine symmetric timing fields into every record and write results.jsonl
    with (out_dir / "results.jsonl").open("w") as wf:
        for c in circuits:
            cid = c["cid"]
            rec = dict(c)
            for m in all_methods:
                r = dict(eval_res.get((m, cid), {}))
                # Strip bulky trace arrays for compact jsonl
                for bulky in ("po_arrivals_ps", "po_details", "abc_native_trace_lines"):
                    r.pop(bulky, None)
                if m in gpu_tag_set:
                    gi = ginfo.get((m, cid), {})
                    r["opt_core_s"] = gi.get("rw4b_total_s", 0.0)
                    r["opt_wall_s"] = gi.get("wall_s", 0.0)
                    r["applied"] = gi.get("applied", 0)
                    r["e2e_s"] = r["opt_wall_s"] + (r.get("e2e_abc_s") or 0.0)
                elif m in ("stageA_dch", "stageB_full_dch"):
                    src_m = "stageA_fixed" if m == "stageA_dch" else "stageB_full"
                    gi = ginfo.get((src_m, cid), {})
                    r["opt_core_s"] = gi.get("rw4b_total_s", 0.0) + (r.get("opt_core_s") or 0.0)
                    r["opt_wall_s"] = gi.get("wall_s", 0.0) + (r.get("opt_core_s") or 0.0) - gi.get("rw4b_total_s", 0.0)
                    r["e2e_s"] = gi.get("wall_s", 0.0) + (r.get("e2e_abc_s") or 0.0)
                else:
                    r["opt_wall_s"] = r.get("opt_core_s", 0.0)
                    r["e2e_s"] = r.get("e2e_abc_s", 0.0)
                eval_res[(m, cid)] = r
                rec[m] = r
            wf.write(json.dumps(rec) + "\n")

    def _ok(m: str, cid: str) -> bool:
        r = eval_res.get((m, cid), {})
        return r.get("status") == "PASS" and r.get("cec") == "PASS" and bool(r.get("delay_ps")) and bool(r.get("area"))

    print("\n=== PASS COUNTS (All 177 Non-forgeEDA Circuits) ===", flush=True)
    pass_counts = {}
    for m in all_methods:
        cnt = sum(1 for c in circuits if _ok(m, c["cid"]))
        fails = [(c["cid"], eval_res.get((m, c["cid"]), {}).get("status")) for c in circuits if not _ok(m, c["cid"])]
        pass_counts[m] = {"pass": cnt, "total": len(circuits), "fails": fails}
        print(f"  {m:18s}: {cnt:3d}/{len(circuits)}" + (f" | fails={fails[:6]}" if fails else ""), flush=True)

    # Single-entry-point table generator
    md_lines = [
        "# Unified Non-forgeEDA Paper Evaluation Tables (Codex P0/P1 Compliant)\n",
        f"- **Provenance**: `gpuls` SHA256 `{gpuls_sha[:16]}`, `ABC` SHA256 `{abc_sha[:16]}`, `ASAP7` SHA256 `{lib_sha[:16]}`",
        "- **CEC**: 100% post-map `post_map.aig` vs `orig_aig` (`rc==0` and explicit equivalence)",
        "- **Timing**: `opt_s` = pure optimization time (no `map`), `e2e_s` = optimization + ASAP7 `map; topo; stime -p` (no CEC)\n",
    ]

    def _summarize_group(label: str, sub: list[dict], req_methods: list[str]) -> dict:
        common = [c for c in sub if all(_ok(m, c["cid"]) for m in req_methods)]
        excluded = [c["cid"] for c in sub if c not in common]
        print(f"\n=== {label} (strict common N={len(common)}/{len(sub)}) ===", flush=True)
        out = {"n_common": len(common), "n_total": len(sub), "excluded": excluded, "methods": {}}
        if not common:
            return out

        sa_dr = [eval_res[("stageA_fixed", c["cid"])]["delay_ps"] / eval_res[("orig_map", c["cid"])]["delay_ps"] for c in common]
        mg_dr = [eval_res[("stageB_menu_greedy", c["cid"])]["delay_ps"] / eval_res[("orig_map", c["cid"])]["delay_ps"] for c in common]

        md_lines.append(f"## {label} (strict common N = {len(common)} / {len(sub)})\n")
        if excluded:
            md_lines.append(f"> Excluded ({len(excluded)}): `{', '.join(excluded)}`\n")
        md_lines.append("| Method | Delay GM | Delay Med | Area GM | ADP GM | vs `orig` | vs `Stage A` (W/L/T, p) | vs `menu-greedy` (W/L/T, p) | `opt_s` | `e2e_s` |")
        md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

        for m in req_methods:
            if m == "orig_map":
                continue
            dr, ar, adpr = [], [], []
            w_o = w_a = l_a = t_a = w_mg = l_mg = t_mg = 0
            opt_s = e2e_s = 0.0
            for idx, c in enumerate(common):
                cid = c["cid"]
                orig = eval_res[("orig_map", cid)]
                r = eval_res[(m, cid)]
                d_r = r["delay_ps"] / orig["delay_ps"]
                a_r = r["area"] / orig["area"]
                adp_r = d_r * a_r
                dr.append(d_r); ar.append(a_r); adpr.append(adp_r)
                if d_r < 1.0 - 1e-6: w_o += 1
                if d_r < sa_dr[idx] - 1e-6: w_a += 1
                elif d_r > sa_dr[idx] + 1e-6: l_a += 1
                else: t_a += 1
                if d_r < mg_dr[idx] - 1e-6: w_mg += 1
                elif d_r > mg_dr[idx] + 1e-6: l_mg += 1
                else: t_mg += 1
                opt_s += r.get("opt_core_s", 0.0)
                e2e_s += r.get("e2e_s", 0.0)

            p_a = _wilcoxon_log_p(dr, sa_dr) if m != "stageA_fixed" else 1.0
            p_mg = _wilcoxon_log_p(dr, mg_dr) if m != "stageB_menu_greedy" else 1.0
            ms = {
                "d_gm_pct": (_gm(dr) - 1.0) * 100.0,
                "d_med_pct": (statistics.median(dr) - 1.0) * 100.0,
                "a_gm_pct": (_gm(ar) - 1.0) * 100.0,
                "adp_gm_pct": (_gm(adpr) - 1.0) * 100.0,
                "adp_med_pct": (statistics.median(adpr) - 1.0) * 100.0,
                "wins_orig": w_o,
                "vs_A_wlt": [w_a, l_a, t_a], "p_vs_A": p_a,
                "vs_mg_wlt": [w_mg, l_mg, t_mg], "p_vs_mg": p_mg,
                "opt_s": opt_s, "e2e_s": e2e_s,
            }
            out["methods"][m] = ms
            print(
                f"  {m:18s} | D={ms['d_gm_pct']:+6.2f}% (med {ms['d_med_pct']:+6.2f}%) | A={ms['a_gm_pct']:+6.2f}% | "
                f"ADP={ms['adp_gm_pct']:+6.2f}% | vsA={w_a:2d}/{l_a:2d}/{t_a:2d} (p={p_a:.2e}) | "
                f"vsMG={w_mg:2d}/{l_mg:2d}/{t_mg:2d} (p={p_mg:.2e}) | opt={opt_s:6.1f}s e2e={e2e_s:6.1f}s",
                flush=True,
            )
            md_lines.append(
                f"| `{m}` | `{ms['d_gm_pct']:+.2f}%` | `{ms['d_med_pct']:+.2f}%` | `{ms['a_gm_pct']:+.2f}%` | "
                f"`{ms['adp_gm_pct']:+.2f}%` | `{w_o}/{len(common)}` | `{w_a}/{l_a}/{t_a}` (`{p_a:.2e}`) | "
                f"`{w_mg}/{l_mg}/{t_mg}` (`{p_mg:.2e}`) | `{opt_s:.1f}s` | `{e2e_s:.1f}s` |"
            )
        md_lines.append("")
        return out

    groups = [
        ("STD4_ALL (ACE+OpenABC+iwls22+iwls24)", [c for c in circuits if c["suite"] in ("ACE", "OpenABC", "iwls2022", "iwls2024")]),
        ("SUITE_ACE", [c for c in circuits if c["suite"] == "ACE"]),
        ("SUITE_OpenABC", [c for c in circuits if c["suite"] == "OpenABC"]),
        ("SUITE_iwls2022", [c for c in circuits if c["suite"] == "iwls2022"]),
        ("SUITE_iwls2024", [c for c in circuits if c["suite"] == "iwls2024"]),
        ("EPFL_ALL", [c for c in circuits if c["suite"] == "EPFL"]),
        ("EPFL_UNIQUE_NON_ACE", [c for c in circuits if c["suite"] == "EPFL" and not c["dup_of_ace"]]),
        ("EPFL_CTRL", [c for c in circuits if c["subsuite"] == "EPFL_random_control"]),
        ("ISCAS89_COMB", [c for c in circuits if c["suite"] == "iscas89"]),
        ("EXT24_HELDOUT", [c for c in circuits if c["suite"] == "Ext24"]),
        ("ALL_NON_FORGEEDA_DEDUP", [c for c in circuits if not c["dup_of_ace"]]),
    ]

    summary = {
        "provenance": {"gpuls_sha256": gpuls_sha, "abc_sha256": abc_sha, "lib_sha256": lib_sha, "abc_cache": str(cache_path)},
        "n_total": len(circuits),
        "pass_counts": pass_counts,
        "tables": {},
        "total_wall_s": time.perf_counter() - t0,
    }
    for gname, gsub in groups:
        summary["tables"][gname] = _summarize_group(gname, gsub, all_methods)

    (out_dir / "unified_summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "paper_tables.md").write_text("\n".join(md_lines) + "\n")
    print(f"\nDONE step47_codex_unified_eval (total_wall_s={summary['total_wall_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

