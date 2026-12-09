#!/usr/bin/env python3
"""Offline ASAP7 area calibration for the 4-input NPN rewrite library (rewrite_library.inc).

Parses `projects/culs/src/algorithms/rewrite_library.inc` exactly like `CPUSolver::ReadLibrary()`,
writes a single-output 4-input AIGER for each (cls, subgr) template, maps each with
`abc_gate3f` + `asap7.lib` (`map; topo; stime -p`), normalizes by the ASAP7 2-input AND2 area,
and emits `projects/culs/src/algorithms/asap7_npn_area.inc` containing:
  - kAsap7And2RefArea
  - kAsap7NpnSubgrArea[222][20]
  - kAsap7NpnSubgrAnds[222][20]
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from global_timing.evaluation import parse_timing
from scripts.step47_codex_unified_eval import ABC_EVAL, LIB_ASAP7


def parse_rewrite_library(inc_path: Path) -> tuple[list[int], list[int], list[list[tuple[int, int, int, int]]], list[list[int]]]:
    txt = inc_path.read_text()
    m = re.search(r"LIBRARY\[\]\s*=\s*\{([^}]+)\}", txt, re.S)
    if not m:
        raise RuntimeError(f"Could not find LIBRARY[] in {inc_path}")
    vals = [int(x) for x in m.group(1).split(",") if x.strip()]
    cur = 0
    cur += 1 << 16  # pPhases
    cur += 1 << 16  # pPerms
    cur += 24 * 4   # pPerms4
    cur += 1 << 16  # pMap
    n_nodes = vals[cur : cur + 222]; cur += 222
    n_subgr = vals[cur : cur + 222]; cur += 222
    gates: list[list[tuple[int, int, int, int]]] = []
    p_subgr: list[list[int]] = []
    for cls in range(222):
        g_cls = []
        for _ in range(n_nodes[cls]):
            f0, f1, c0, c1 = vals[cur : cur + 4]
            cur += 4
            g_cls.append((f0, f1, c0, c1))
        gates.append(g_cls)
        s_cls = vals[cur : cur + n_subgr[cls]]
        cur += n_subgr[cls]
        p_subgr.append(s_cls)
    return n_nodes, n_subgr, gates, p_subgr


def _write_varint(buf: bytearray, x: int) -> None:
    while x >= 0x80:
        buf.append((x & 0x7F) | 0x80)
        x >>= 7
    buf.append(x)


def write_binary_aig(aig_path: Path, n_pis: int, ands: list[tuple[int, int]], po_lit: int) -> None:
    max_var = n_pis + len(ands)
    buf = bytearray(f"aig {max_var} {n_pis} 0 1 {len(ands)}\n{po_lit}\n".encode("ascii"))
    for idx, (l0, l1) in enumerate(ands):
        lhs = 2 * (n_pis + 1 + idx)
        if l0 < l1:
            l0, l1 = l1, l0
        _write_varint(buf, lhs - l0)
        _write_varint(buf, l0 - l1)
    aig_path.write_bytes(bytes(buf))


def write_aag_and_map(aig_path: Path, n_pis: int, ands: list[tuple[int, int]], po_lit: int) -> tuple[float, float]:
    """Write binary AIGER (.aig) and map via ABC + asap7.lib."""
    aig_path = aig_path.with_suffix(".aig")
    write_binary_aig(aig_path, n_pis, ands, po_lit)
    cmd = f"read_lib {LIB_ASAP7}; read_aiger {aig_path}; map; topo; stime -p"
    env = dict(os.environ, CULS_GLOBAL_TIMING_REPORT="1")
    p = subprocess.run([str(ABC_EVAL), "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30, env=env)
    if p.returncode != 0:
        raise RuntimeError(f"ABC failed on {aig_path}: {p.stdout[-200:]}")
    parsed = parse_timing(p.stdout or "")
    area = float(parsed.get("area") or 0.0)
    delay = float(parsed.get("delay_ps") or 0.0)
    return area, delay


def eval_batch(batch: list[tuple[int, int, int, list[tuple[int, int]], int]], work_dir: str) -> list[tuple[int, int, int, float]]:
    w = Path(work_dir)
    w.mkdir(parents=True, exist_ok=True)
    results = []
    lines = [f"read_lib {LIB_ASAP7}"]
    meta = []
    for cls, sidx, n_ands, ands, po_lit in batch:
        aig_path = w / f"c{cls}_s{sidx}.aig"
        write_binary_aig(aig_path, 4, ands, po_lit)
        lines.append(f"echo __TAG_{cls}_{sidx}__")
        lines.append(f"read_aiger {aig_path}; map; topo; stime -p")
        meta.append((cls, sidx, n_ands))

    script_path = w / "batch.abc"
    script_path.write_text("\n".join(lines) + "\n")
    env = dict(os.environ, CULS_GLOBAL_TIMING_REPORT="1")
    p = subprocess.run([str(ABC_EVAL), "-f", str(script_path)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300, env=env)
    out = p.stdout or ""
    chunks = re.split(r"__TAG_(\d+)_(\d+)__", out)
    # chunks: [pre, cls0, sidx0, body0, cls1, sidx1, body1, ...]
    parsed_map: dict[tuple[int, int], float] = {}
    for i in range(1, len(chunks) - 2, 3):
        c_i, s_i, body = int(chunks[i]), int(chunks[i + 1]), chunks[i + 2]
        pt = parse_timing(body)
        parsed_map[(c_i, s_i)] = float(pt.get("area") or 0.0)
    for cls, sidx, n_ands in meta:
        results.append((cls, sidx, n_ands, parsed_map.get((cls, sidx), 0.0)))
    shutil.rmtree(w, ignore_errors=True)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inc", type=Path, default=Path("projects/culs/src/algorithms/rewrite_library.inc"))
    parser.add_argument("--out", type=Path, default=Path("projects/culs/src/algorithms/asap7_npn_area.inc"))
    parser.add_argument("--work", type=Path, default=Path("/data/wushangge/CULS_LiteCut/tmp_asap7_cal"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    n_nodes, n_subgr, gates, p_subgr = parse_rewrite_library(args.inc)
    args.work.mkdir(parents=True, exist_ok=True)

    # 1) Measure reference 2-input AND2 area in ASAP7 (2 PIs: 2, 4 -> AND(2, 4) = 6)
    ref_area, ref_delay = write_aag_and_map(args.work / "ref_and2.aig", 2, [(2, 4)], 6)
    print(f"[cal] ASAP7 reference AND2 area = {ref_area:.6f}, delay = {ref_delay:.3f} ps", flush=True)
    if ref_area <= 0.0:
        raise RuntimeError("Invalid reference AND2 area")

    # 2) Build template list for all 222 classes x nSubgr[cls]
    area_tbl = [[0.0 for _ in range(20)] for _ in range(222)]
    ands_tbl = [[0 for _ in range(20)] for _ in range(222)]
    tasks = []
    for cls in range(222):
        for sidx in range(n_subgr[cls]):
            rt = p_subgr[cls][sidx]
            if rt < 4:
                area_tbl[cls][sidx] = 0.0
                ands_tbl[cls][sidx] = 0
                continue
            # Collect reachable internal nodes in 4..rt
            used = {rt}
            for j in range(rt, 3, -1):
                if j in used:
                    f0, f1, _, _ = gates[cls][j - 4]
                    if f0 >= 4:
                        used.add(f0)
                    if f1 >= 4:
                        used.add(f1)
            ordered = sorted(used)
            # Map library node idx -> AIGER var id (1..4 are PIs, 5.. are ANDs)
            node2var = {0: 1, 1: 2, 2: 3, 3: 4}
            ands = []
            for idx, j in enumerate(ordered):
                f0, f1, c0, c1 = gates[cls][j - 4]
                l0 = (node2var[f0] << 1) | c0
                l1 = (node2var[f1] << 1) | c1
                ands.append((l0, l1))
                node2var[j] = 5 + idx
            po_lit = node2var[rt] << 1
            tasks.append((cls, sidx, len(ands), ands, po_lit))

    print(f"[cal] Calibrating {len(tasks)} non-trivial 4-cut NPN templates across {args.workers} workers...", flush=True)
    n_batches = max(1, min(args.workers, len(tasks)))
    batches = [tasks[i::n_batches] for i in range(n_batches)]
    with ProcessPoolExecutor(max_workers=n_batches) as ex:
        futs = [ex.submit(eval_batch, b, str(args.work / f"b{i}")) for i, b in enumerate(batches)]
        for f in as_completed(futs):
            for cls, sidx, n_ands, raw_area in f.result():
                ands_tbl[cls][sidx] = n_ands
                area_tbl[cls][sidx] = raw_area / ref_area if raw_area > 0.0 else float(n_ands)

    shutil.rmtree(args.work, ignore_errors=True)

    # Report compression stats (e.g., ratio of calibrated area vs raw AND count)
    ratios = [area_tbl[c][s] / ands_tbl[c][s] for c in range(222) for s in range(n_subgr[c]) if ands_tbl[c][s] > 0]
    ratios.sort()
    print(
        f"[cal] Done! {len(ratios)} templates calibrated. "
        f"A_lib / nANDs: min={ratios[0]:.3f}, p10={ratios[len(ratios)//10]:.3f}, "
        f"median={ratios[len(ratios)//2]:.3f}, p90={ratios[9*len(ratios)//10]:.3f}, max={ratios[-1]:.3f}",
        flush=True,
    )

    # Emit C++ include header
    out_lines = [
        "// Auto-generated by scripts/calibrate_asap7_npn_area.py",
        f"// Normalized ASAP7 mapped area for 4-input NPN rewrite templates (ref AND2 area = {ref_area:.6f}).",
        "#pragma once",
        "",
        f"static constexpr float kAsap7And2RefArea = {ref_area:.6f}f;",
        "static constexpr float kAsap7NpnSubgrArea[222][20] = {",
    ]
    for cls in range(222):
        row = ", ".join(f"{area_tbl[cls][s]:.4f}f" for s in range(20))
        out_lines.append(f"    {{{row}}},")
    out_lines.append("};")
    out_lines.append("static constexpr int kAsap7NpnSubgrAnds[222][20] = {")
    for cls in range(222):
        row = ", ".join(str(ands_tbl[cls][s]) for s in range(20))
        out_lines.append(f"    {{{row}}},")
    out_lines.append("};")
    out_lines.append("")
    args.out.write_text("\n".join(out_lines))
    print(f"[cal] Wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
