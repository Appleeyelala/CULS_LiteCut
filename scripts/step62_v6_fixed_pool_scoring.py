#!/usr/bin/env python3
"""Step 62: Stage B V6 Fixed-Pool (K=4) Mapping-Aware Scoring Experiment.

Implements Codex-audited Stages 62A-62D without modifying CUDA code:
  62A: Freeze Job 67654's 24 inputs (DIAG24) & 374 unique Full Round-1 proposals,
       apply exact Python reorderDfsPostOrder() (matching rw4b.cu:1689-1733),
       verify 24/24 guard-committed proposals match historical out.aig SHA-256,
       map all unique proposals via ABC ASAP7 + post-map cec -n, persist full
       per-proposal JSONL, and measure orig-order vs DFS-order mapping delta.
  62B: Extract 13 noop-relative structural/load features (F1..F13) from rebuilt
       AIGs + proposals.jsonl; train dual no-intercept L2 Ridge regressors
       (fit_intercept=False, train-fold weighted RMS scaling, equal circuit weight,
       lambda=0.1) for y_D = log(D_map/D_noop) and y_A = log(A_map/A_noop) under
       7-fold Leave-One-Group-Out (LOGO) and 24-fold Leave-One-Circuit-Out (LOCO).
  62C: Compare B0, B1, B2, B3, M1, M2, M2-safe, O1, O2 on the exact same pool
       (plus 0% area budget & 23-circuit excluding iscas89/s13207.1 sensitivity).
  62D: Feature-group ablation: F1-F4 -> F1-F7 -> F1-F10 -> F1-F13.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from scripts.step47_codex_unified_eval import (
    _gm,
    _run_abc_timed_in_session,
    _wilcoxon_log_p,
)

JOB67654_OUT = Path(
    "/data/wushangge/CULS_LiteCut/runs/20261214T091300Z-step61f-v6-phase0-diag-148a8831/output"
)

# Pre-registered 7 functional families (Codex audit codex-261215025759-b42bc8)
FAMILY_MAP = {
    "OpenABC/picosoc_orig": "G1_ProcSoC",
    "OpenABC/tinyRocket_orig": "G1_ProcSoC",
    "OpenABC/aes_secworks_orig": "G2_Crypto",
    "ACE/des_perf_comb": "G2_Crypto",
    "OpenABC/jpeg_orig": "G3_Media",
    "ACE/vga_lcd_comb": "G3_Media",
    "ACE/ac97_ctrl_comb": "G3_Media",
    "ACE/ethernet_comb": "G4_CommMem",
    "ACE/mem_ctrl": "G4_CommMem",
    "ACE/wb_conmax_comb": "G4_CommMem",
    "ACE/multiplier": "G5_Arith",
    "ACE/square": "G5_Arith",
    "ACE/log2": "G5_Arith",
    "ACE/sin": "G5_Arith",
    "ACE/div": "G5_Arith",
    "ACE/arbiter": "G6_Control",
    "EPFL/random_control/cavlc": "G6_Control",
    "EPFL/random_control/priority": "G6_Control",
    "ACE/voter": "G6_Control",
    "ACE/s38417_comb": "G7_ISCAS89",
    "iscas89/s15850.1": "G7_ISCAS89",
    "ACE/s35932_comb": "G7_ISCAS89",
    "iscas89/s13207.1": "G7_ISCAS89",
    "iscas89/s9234.1": "G7_ISCAS89",
}

FEAT_NAMES = [
    "F1_log_Dr_ratio",
    "F2_dlog_Dr_Dv",
    "F3_dAND_ratio",
    "F4_reb_minus_virt_dAND",
    "F5_dlog_maxLv",
    "F6_dlog_top10_poLv",
    "F7_d_critCone_dens",
    "F8_d_excessFo_gt4",
    "F9_dlog_maxAndFo",
    "F10_dlog_maxPiNegFo",
    "F11_d_dualPhase_dens",
    "F12_d_sharedNode_dens",
    "F13_d_mergeAndEdge_dens",
]


# =============================================================================
# Binary AIGER Parser, Exact DFS Post-Order Reordering & Writer
# =============================================================================

def parse_binary_aig(path: Path) -> tuple[int, int, int, list[int], list[tuple[int, int]]]:
    """Parse standard binary AIGER. Returns (I, O, A, po_lits, and_fanins[(f0,f1)] with f0<=f1)."""
    data = path.read_bytes()
    nl = data.index(b"\n")
    hdr = data[:nl].decode("ascii").split()
    if len(hdr) != 6 or hdr[0] != "aig":
        raise ValueError(f"Invalid AIGER header in {path}: {hdr}")
    M, I, L, O, A = map(int, hdr[1:])
    if L != 0:
        raise ValueError(f"Non-zero latches L={L} in {path}")
    if M != I + A:
        raise ValueError(f"M={M} != I+A={I+A} in {path}")
    pos = nl + 1
    po_lits: list[int] = []
    max_lit = 2 * M + 1
    for _ in range(O):
        nl2 = data.index(b"\n", pos)
        lit = int(data[pos:nl2].decode("ascii"))
        if lit < 0 or lit > max_lit:
            raise ValueError(f"PO lit {lit} out of range [0, {max_lit}] in {path}")
        po_lits.append(lit)
        pos = nl2 + 1

    def read_varint() -> int:
        nonlocal pos
        x = 0
        shift = 0
        while True:
            if pos >= len(data):
                raise ValueError(f"Truncated varint in {path}")
            b = data[pos]
            pos += 1
            x |= (b & 0x7F) << shift
            if (b & 0x80) == 0:
                return x
            shift += 7

    and_fanins: list[tuple[int, int]] = []
    for idx in range(A):
        lhs = 2 * (I + 1 + idx)
        d0 = read_varint()
        d1 = read_varint()
        rhs0 = lhs - d0
        rhs1 = rhs0 - d1
        if rhs0 < 0 or rhs1 < 0 or rhs0 >= lhs or rhs1 > rhs0:
            raise ValueError(f"Invalid AND fanin in {path} at node {I+1+idx}: rhs0={rhs0}, rhs1={rhs1}")
        # Store as (f0, f1) with f0 <= f1 matching CULS internal ordering
        and_fanins.append((rhs1, rhs0))
    return I, O, A, po_lits, and_fanins


def reorder_dfs_post_order(
    I: int, po_lits: list[int], and_fanins: list[tuple[int, int]]
) -> tuple[list[int], list[tuple[int, int]], int]:
    """Exact Python replica of rw4b.cu:1689-1733 reorderDfsPostOrder().

    Preserves standard AIGER constant polarity (0=FALSE, 1=TRUE), preserves all PI
    IDs 1..I, drives DFS strictly from po_lits in order, pushes f1 then f0 so
    smaller fanin visits first, assigns post-order IDs, and sorts (new_f0, new_f1).
    Returns (new_po_lits, new_and_fanins, dropped_dangling_ands).
    """
    A = len(and_fanins)
    n_objs = I + 1 + A
    state = bytearray(n_objs)  # 0=unvisited, 1=visiting, 2=done
    old2new = [0] * n_objs
    for i in range(1, I + 1):
        old2new[i] = i
        state[i] = 2
    state[0] = 2

    new_and_fanins: list[tuple[int, int]] = []
    stk: list[tuple[int, int]] = []  # (node, phase: 0=enter, 1=exit)

    for lit in po_lits:
        root = lit >> 1
        if root <= I or state[root] == 2:
            continue
        stk.append((root, 0))
        while stk:
            u, ph = stk.pop()
            if ph == 0:
                if state[u] == 2:
                    continue
                if state[u] == 1:
                    raise ValueError(f"Cycle detected during DFS at node {u}")
                state[u] = 1
                stk.append((u, 1))
                f0, f1 = and_fanins[u - I - 1]
                # Push larger fanin first so smaller fanin is popped & visited first
                s1 = f1 >> 1
                s0 = f0 >> 1
                if s1 > I and state[s1] == 0:
                    stk.append((s1, 0))
                if s0 > I and state[s0] == 0:
                    stk.append((s0, 0))
            else:
                if state[u] == 2:
                    continue
                f0, f1 = and_fanins[u - I - 1]
                if state[f0 >> 1] != 2 or state[f1 >> 1] != 2:
                    raise ValueError(f"Unfinished dependency for node {u}")
                nl0 = (old2new[f0 >> 1] << 1) | (f0 & 1)
                nl1 = (old2new[f1 >> 1] << 1) | (f1 & 1)
                if nl0 > nl1:
                    nl0, nl1 = nl1, nl0
                nid = I + 1 + len(new_and_fanins)
                old2new[u] = nid
                new_and_fanins.append((nl0, nl1))
                state[u] = 2

    new_po_lits = [(old2new[lit >> 1] << 1) | (lit & 1) for lit in po_lits]
    dropped = A - len(new_and_fanins)
    return new_po_lits, new_and_fanins, dropped


def encode_binary_aig(I: int, po_lits: list[int], and_fanins: list[tuple[int, int]]) -> bytes:
    """Encode standard binary AIGER with trailing 'c\\n' matching AIGMan::saveFile."""
    A = len(and_fanins)
    O = len(po_lits)
    M = I + A
    out = bytearray(f"aig {M} {I} 0 {O} {A}\n".encode("ascii"))
    for lit in po_lits:
        out.extend(f"{lit}\n".encode("ascii"))

    def enc_u(x: int) -> None:
        while x & ~0x7F:
            out.append((x & 0x7F) | 0x80)
            x >>= 7
        out.append(x)

    for idx, (f0, f1) in enumerate(and_fanins):
        lo, hi = (f0, f1) if f0 <= f1 else (f1, f0)
        lhs = 2 * (I + 1 + idx)
        enc_u(lhs - hi)
        enc_u(hi - lo)
    out.extend(b"c\n")
    return bytes(out)


def extract_aig_raw_stats(I: int, po_lits: list[int], and_fanins: list[tuple[int, int]]) -> dict:
    """Compute structural/load statistics from a DFS-serialized AIG for F5..F13."""
    A = len(and_fanins)
    O = len(po_lits)
    n_objs = I + 1 + A
    fo = [0] * n_objs
    neg_fo = [0] * n_objs
    lv = [0] * n_objs

    for idx, (f0, f1) in enumerate(and_fanins):
        u = I + 1 + idx
        s0, c0 = f0 >> 1, f0 & 1
        s1, c1 = f1 >> 1, f1 & 1
        fo[s0] += 1
        fo[s1] += 1
        if c0:
            neg_fo[s0] += 1
        if c1:
            neg_fo[s1] += 1
        l0 = lv[s0]
        l1 = lv[s1]
        lv[u] = (l0 if l0 >= l1 else l1) + 1

    po_levels = []
    for lit in po_lits:
        s, c = lit >> 1, lit & 1
        fo[s] += 1
        if c:
            neg_fo[s] += 1
        po_levels.append(lv[s])

    max_lv = max(po_levels) if po_levels else 0
    # F6: mean of top ceil(0.1 * O) deepest PO levels (keep duplicate POs)
    k_top = max(1, math.ceil(0.1 * O)) if O > 0 else 1
    po_sorted = sorted(po_levels, reverse=True)
    top10_po_lv = sum(po_sorted[:k_top]) / max(1, len(po_sorted[:k_top]))

    # F7: unit-delay reverse propagation for slack_L(u) <= 2
    INF = 10**9
    req = [INF] * n_objs
    for lit in po_lits:
        s = lit >> 1
        if max_lv < req[s]:
            req[s] = max_lv
    for idx in range(A - 1, -1, -1):
        u = I + 1 + idx
        ru = req[u]
        if ru >= INF:
            continue
        f0, f1 = and_fanins[idx]
        s0, s1 = f0 >> 1, f1 >> 1
        if ru - 1 < req[s0]:
            req[s0] = ru - 1
        if ru - 1 < req[s1]:
            req[s1] = ru - 1

    crit_cnt = 0
    excess_fo = 0
    max_and_fo = 0
    dual_phase_cnt = 0
    shared_cnt = 0
    merge_edge_cnt = 0

    for u in range(I + 1, n_objs):
        if req[u] - lv[u] <= 2:
            crit_cnt += 1
        fu = fo[u]
        nfu = neg_fo[u]
        if fu > 4:
            excess_fo += fu - 4
        if fu > max_and_fo:
            max_and_fo = fu
        if 0 < nfu < fu:
            dual_phase_cnt += 1
        if fu >= 2:
            shared_cnt += 1

    # F13: positive AND->AND edges where upstream AND has total fanout == 1
    for f0, f1 in and_fanins:
        s0, c0 = f0 >> 1, f0 & 1
        s1, c1 = f1 >> 1, f1 & 1
        if s0 > I and c0 == 0 and fo[s0] == 1:
            merge_edge_cnt += 1
        if s1 > I and c1 == 0 and fo[s1] == 1:
            merge_edge_cnt += 1

    max_pi_neg_fo = max((neg_fo[i] for i in range(1, I + 1)), default=0)

    return {
        "n_ands": A,
        "max_lv": max_lv,
        "top10_po_lv": top10_po_lv,
        "crit_cone_dens": crit_cnt / max(1, A),
        "excess_fo_sum": excess_fo,
        "max_and_fo": max_and_fo,
        "max_pi_neg_fo": max_pi_neg_fo,
        "dual_phase_cnt": dual_phase_cnt,
        "shared_cnt": shared_cnt,
        "merge_edge_cnt": merge_edge_cnt,
    }


def compute_13_features(prop: dict, noop: dict) -> list[float]:
    """Compute exact 13-dim noop-relative feature vector (x_noop == 0 identically)."""
    eps = 1e-9
    n0 = max(1.0, float(noop["raw_stats"]["n_ands"]))
    dr = max(eps, float(prop["rebuilt_delay"]))
    dr0 = max(eps, float(noop["rebuilt_delay"]))
    dv = max(eps, float(prop["virt_delay"]))
    dv0 = max(eps, float(noop["virt_delay"]))

    rs = prop["raw_stats"]
    ns = noop["raw_stats"]

    f1 = math.log(dr / dr0)
    f2 = math.log(dr / dv) - math.log(dr0 / dv0)
    f3 = (float(rs["n_ands"]) - float(ns["n_ands"])) / n0
    f4 = ((float(prop["rebuilt_dand"]) - float(prop["virt_dand"])) -
          (float(noop["rebuilt_dand"]) - float(noop["virt_dand"]))) / n0
    f5 = math.log(1.0 + rs["max_lv"]) - math.log(1.0 + ns["max_lv"])
    f6 = math.log(1.0 + rs["top10_po_lv"]) - math.log(1.0 + ns["top10_po_lv"])
    f7 = rs["crit_cone_dens"] - ns["crit_cone_dens"]
    f8 = (rs["excess_fo_sum"] - ns["excess_fo_sum"]) / n0
    f9 = math.log(1.0 + rs["max_and_fo"]) - math.log(1.0 + ns["max_and_fo"])
    f10 = math.log(1.0 + rs["max_pi_neg_fo"]) - math.log(1.0 + ns["max_pi_neg_fo"])
    f11 = (rs["dual_phase_cnt"] - ns["dual_phase_cnt"]) / n0
    f12 = (rs["shared_cnt"] - ns["shared_cnt"]) / n0
    f13 = (rs["merge_edge_cnt"] - ns["merge_edge_cnt"]) / n0
    return [f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13]


# =============================================================================
# Statistics Helpers
# =============================================================================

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


def _map_worker(args: tuple) -> dict:
    key, cand_aig, orig_aig, work_dir = args
    _, _, res = _run_abc_timed_in_session(("step62", key, str(cand_aig), str(orig_aig), "", str(work_dir)))
    return {"key": key, **res}


# =============================================================================
# Dual No-Intercept Weighted Ridge Regression
# =============================================================================

def fit_weighted_ridge_no_intercept(
    X: np.ndarray, y: np.ndarray, sample_w: np.ndarray, lam: float = 0.1
) -> tuple[np.ndarray, np.ndarray]:
    """Minimize sum_i w_i (w^T x_scaled_i - y_i)^2 + lam ||w||_2^2 with sum_i w_i == 1.

    Scaling uses train-fold weighted RMS (no mean subtraction) so x_noop = 0 stays 0.
    Returns (w_scaled, rms_scale).
    """
    w_norm = sample_w / np.sum(sample_w)
    rms = np.sqrt(np.sum(w_norm[:, None] * (X ** 2), axis=0))
    rms = np.where(rms < 1e-9, 1.0, rms)
    Xs = X / rms[None, :]
    Xw = Xs * np.sqrt(w_norm)[:, None]
    yw = y * np.sqrt(w_norm)
    d = Xs.shape[1]
    A = Xw.T @ Xw + lam * np.eye(d)
    b = Xw.T @ yw
    w = np.linalg.solve(A, b)
    return w, rms


def predict_ridge(X: np.ndarray, w: np.ndarray, rms: np.ndarray) -> np.ndarray:
    return (X / rms[None, :]) @ w


def run_cv_predictions(
    circuits_data: dict[str, list[dict]],
    feat_indices: list[int],
    mode: str,  # "LOGO" or "LOCO"
    lam: float = 0.1,
) -> dict[str, dict[str, dict]]:
    """Out-of-fold predictions yD_hat, yA_hat, and train-fold q90 residual for M2-safe."""
    cids = sorted(circuits_data.keys())
    if mode == "LOGO":
        groups = sorted({FAMILY_MAP[c] for c in cids})
        folds = [(g, [c for c in cids if FAMILY_MAP[c] == g]) for g in groups]
    else:
        folds = [(c, [c]) for c in cids]

    preds: dict[str, dict[str, dict]] = {c: {} for c in cids}

    for _, test_cids in folds:
        test_set = set(test_cids)
        train_cids = [c for c in cids if c not in test_set]

        X_tr, yD_tr, yA_tr, sw_tr = [], [], [], []
        for c in train_cids:
            non_noop = [p for p in circuits_data[c] if not p["is_noop"]]
            if not non_noop:
                continue
            w_each = 1.0 / (len(train_cids) * len(non_noop))
            for p in non_noop:
                X_tr.append([p["features"][i] for i in feat_indices])
                yD_tr.append(p["y_D"])
                yA_tr.append(p["y_A"])
                sw_tr.append(w_each)

        X_tr_a = np.array(X_tr, dtype=np.float64)
        yD_tr_a = np.array(yD_tr, dtype=np.float64)
        yA_tr_a = np.array(yA_tr, dtype=np.float64)
        sw_tr_a = np.array(sw_tr, dtype=np.float64)

        wD, rmsD = fit_weighted_ridge_no_intercept(X_tr_a, yD_tr_a, sw_tr_a, lam=lam)
        wA, rmsA = fit_weighted_ridge_no_intercept(X_tr_a, yA_tr_a, sw_tr_a, lam=lam)

        # Inner LOCO inside train_cids to calibrate q_0.90 of area underestimation residual (y_A - yA_hat)
        inner_resids = []
        for c_val in train_cids:
            in_tr = [c for c in train_cids if c != c_val]
            Xi, yAi, swi = [], [], []
            for c in in_tr:
                nn = [p for p in circuits_data[c] if not p["is_noop"]]
                if not nn:
                    continue
                we = 1.0 / (len(in_tr) * len(nn))
                for p in nn:
                    Xi.append([p["features"][i] for i in feat_indices])
                    yAi.append(p["y_A"])
                    swi.append(we)
            if not Xi:
                continue
            wAi, rmsAi = fit_weighted_ridge_no_intercept(
                np.array(Xi, dtype=np.float64),
                np.array(yAi, dtype=np.float64),
                np.array(swi, dtype=np.float64),
                lam=lam,
            )
            for p in circuits_data[c_val]:
                if p["is_noop"]:
                    continue
                xv = np.array([[p["features"][i] for i in feat_indices]], dtype=np.float64)
                yh = float(predict_ridge(xv, wAi, rmsAi)[0])
                inner_resids.append(p["y_A"] - yh)
        q90 = float(np.quantile(inner_resids, 0.90)) if inner_resids else 0.0
        q90 = max(0.0, q90)

        for c in test_cids:
            for p in circuits_data[c]:
                if p["is_noop"]:
                    preds[c][p["dfs_sha"]] = {"yD_hat": 0.0, "yA_hat": 0.0, "q90": q90}
                else:
                    xt = np.array([[p["features"][i] for i in feat_indices]], dtype=np.float64)
                    preds[c][p["dfs_sha"]] = {
                        "yD_hat": float(predict_ridge(xt, wD, rmsD)[0]),
                        "yA_hat": float(predict_ridge(xt, wA, rmsA)[0]),
                        "q90": q90,
                    }
    return preds


def tie_aware_topk(
    pool: list[dict], score_fn, tol_opt: float = 1e-4
) -> tuple[bool, bool, bool, bool]:
    """Return (top1_pess, top1_opt, top3_pess, top3_opt) where true best includes ties within tol_opt."""
    best_d = min(p["mapped_delay"] for p in pool)
    best_shas = {p["dfs_sha"] for p in pool if p["mapped_delay"] <= best_d * (1.0 + tol_opt)}

    scored = [(score_fn(p), p["dfs_sha"]) for p in pool]
    # Pessimistic tie-break: non-best first when score tied
    pess = sorted(scored, key=lambda x: (round(x[0], 10), 1 if x[1] in best_shas else 0, x[1]))
    # Optimistic tie-break: best first when score tied
    opt = sorted(scored, key=lambda x: (round(x[0], 10), 0 if x[1] in best_shas else 1, x[1]))

    t1_p = pess[0][1] in best_shas
    t1_o = opt[0][1] in best_shas
    t3_p = any(s in best_shas for _, s in pess[:3])
    t3_o = any(s in best_shas for _, s in opt[:3])
    return t1_p, t1_o, t3_p, t3_o


def evaluate_strategy_set(
    cids: list[str],
    circuits_data: dict[str, list[dict]],
    b0_sha_map: dict[str, str],
    preds: dict[str, dict[str, dict]],
    area_budget: float = 0.05,
) -> dict:
    """Evaluate B0, B1, B2, B3, M1, M2, M2-safe, O1, O2 on exact same pool."""
    log_b = math.log(1.0 + area_budget)
    strats = ["B0", "B1", "B2", "B3", "M1", "M2", "M2_safe", "O1", "O2"]
    res = {
        s: {
            "d_ratios": [], "a_ratios": [], "adp_ratios": [],
            "viol_budget": 0, "viol_10": 0, "worst_d": -1e9, "worst_a": -1e9,
            "choices": {},
        }
        for s in strats
    }

    for cid in cids:
        pool = circuits_data[cid]
        noop = next(p for p in pool if p["is_noop"])
        d0, a0 = noop["mapped_delay"], noop["mapped_area"]
        n0 = max(1, noop["raw_stats"]["n_ands"])
        by_sha = {p["dfs_sha"]: p for p in pool}
        cp = preds[cid]

        def tie_key_pred(p: dict):
            return (cp[p["dfs_sha"]]["yA_hat"], p["raw_stats"]["n_ands"], p["dfs_sha"])

        def tie_key_struct(p: dict):
            return (p["raw_stats"]["n_ands"], p["dfs_sha"])

        # B0: actual guard-committed output
        p_b0 = by_sha[b0_sha_map[cid]]
        # B1: lowest rebuilt_score across pool
        p_b1 = min(pool, key=lambda p: (p["rebuilt_score"],) + tie_key_struct(p))
        # B2: lowest rebuilt_delay across pool
        p_b2 = min(pool, key=lambda p: (p["rebuilt_delay"],) + tie_key_struct(p))
        # B3: AND <= (1 + area_budget) * N0, then lowest rebuilt_delay
        feas_b3 = [p for p in pool if p["is_noop"] or p["raw_stats"]["n_ands"] <= (1.0 + area_budget + 1e-12) * n0]
        p_b3 = min(feas_b3, key=lambda p: (p["rebuilt_delay"],) + tie_key_struct(p))
        # M1: lowest predicted mapped delay yD_hat
        p_m1 = min(pool, key=lambda p: (cp[p["dfs_sha"]]["yD_hat"],) + tie_key_pred(p))
        # M2: yA_hat <= log(1 + budget), then lowest yD_hat
        feas_m2 = [p for p in pool if p["is_noop"] or cp[p["dfs_sha"]]["yA_hat"] <= log_b]
        p_m2 = min(feas_m2, key=lambda p: (cp[p["dfs_sha"]]["yD_hat"],) + tie_key_pred(p))
        # M2-safe: yA_hat + q90 <= log(1 + budget), then lowest yD_hat
        feas_m2s = [p for p in pool if p["is_noop"] or (cp[p["dfs_sha"]]["yA_hat"] + cp[p["dfs_sha"]]["q90"]) <= log_b]
        p_m2s = min(feas_m2s, key=lambda p: (cp[p["dfs_sha"]]["yD_hat"],) + tie_key_pred(p))
        # O1: unconstrained offline oracle
        p_o1 = min(pool, key=lambda p: (p["mapped_delay"], p["mapped_area"], p["dfs_sha"]))
        # O2: real mapped area <= (1 + budget) * A0 offline oracle
        feas_o2 = [p for p in pool if p["is_noop"] or p["mapped_area"] <= (1.0 + area_budget + 1e-12) * a0]
        p_o2 = min(feas_o2, key=lambda p: (p["mapped_delay"], p["mapped_area"], p["dfs_sha"]))

        for s, pick in [
            ("B0", p_b0), ("B1", p_b1), ("B2", p_b2), ("B3", p_b3),
            ("M1", p_m1), ("M2", p_m2), ("M2_safe", p_m2s), ("O1", p_o1), ("O2", p_o2),
        ]:
            dr = pick["mapped_delay"] / d0
            ar = pick["mapped_area"] / a0
            adpr = dr * ar
            res[s]["d_ratios"].append(dr)
            res[s]["a_ratios"].append(ar)
            res[s]["adp_ratios"].append(adpr)
            if ar > 1.0 + area_budget + 1e-9:
                res[s]["viol_budget"] += 1
            if ar > 1.10 + 1e-9:
                res[s]["viol_10"] += 1
            res[s]["worst_d"] = max(res[s]["worst_d"], (dr - 1.0) * 100.0)
            res[s]["worst_a"] = max(res[s]["worst_a"], (ar - 1.0) * 100.0)
            res[s]["choices"][cid] = pick["dfs_sha"]

    summary = {}
    for s in strats:
        r = res[s]
        summary[s] = {
            "delay_gm_pct": (_gm(r["d_ratios"]) - 1.0) * 100.0,
            "area_gm_pct": (_gm(r["a_ratios"]) - 1.0) * 100.0,
            "adp_gm_pct": (_gm(r["adp_ratios"]) - 1.0) * 100.0,
            "viol_budget": r["viol_budget"],
            "viol_10": r["viol_10"],
            "worst_d_pct": r["worst_d"],
            "worst_a_pct": r["worst_a"],
            "d_ratios": r["d_ratios"],
            "adp_ratios": r["adp_ratios"],
            "choices": r["choices"],
        }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job67654-out", default=str(JOB67654_OUT))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cpu-workers", type=int, default=32)
    ap.add_argument("--lam", type=float, default=0.1)
    args = ap.parse_args()

    t_start = time.perf_counter()
    j_out = Path(args.job67654_out)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dfs_dir = out_dir / "dfs_aigs"
    dfs_dir.mkdir(parents=True, exist_ok=True)
    map_work = out_dir / "map_tmp"
    map_work.mkdir(parents=True, exist_ok=True)

    j_sum = json.loads((j_out / "v6_phase0_diagnostic_summary.json").read_text())
    diag24 = j_sum["diag24"]
    print(f"[Step62A] Loaded {len(diag24)} circuits from Job 67654 summary.", flush=True)

    # =========================================================================
    # STAGE 62A: Reconstruct exact DFS pool, verify 24/24 out.aig SHA match
    # =========================================================================
    circuits_pool: dict[str, list[dict]] = {}
    b0_sha_map: dict[str, str] = {}
    orig_order_b0_paths: dict[str, Path] = {}
    out_aig_match = 0
    total_raw_props = 0
    total_dropped_ands = 0

    for entry in diag24:
        cid = entry["cid"]
        safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", cid)
        fdir = j_out / "work" / "diag12" / safe / "full"
        meta_path = fdir / "proposals.jsonl"
        out_aig_path = fdir / "out.aig"
        out_sha = hashlib.sha256(out_aig_path.read_bytes()).hexdigest()

        raw_rows = [json.loads(l) for l in meta_path.open()]
        total_raw_props += len(raw_rows)

        # Deduplicate by DFS-reordered SHA-256
        by_dfs_sha: dict[str, dict] = {}
        matched_out = False
        for row in raw_rows:
            orig_p = Path(row["aig_path"])
            orig_bytes = orig_p.read_bytes()
            orig_sha = hashlib.sha256(orig_bytes).hexdigest()
            I, O, A, po_lits, and_fanins = parse_binary_aig(orig_p)
            n_po, n_and, dropped = reorder_dfs_post_order(I, po_lits, and_fanins)
            total_dropped_ands += dropped
            dfs_bytes = encode_binary_aig(I, n_po, n_and)
            dfs_sha = hashlib.sha256(dfs_bytes).hexdigest()

            if dfs_sha == out_sha:
                matched_out = True
                b0_sha_map[cid] = dfs_sha
                orig_order_b0_paths[cid] = orig_p

            if dfs_sha not in by_dfs_sha:
                dfs_aig_path = dfs_dir / safe / f"{dfs_sha[:16]}.aig"
                dfs_aig_path.parent.mkdir(parents=True, exist_ok=True)
                dfs_aig_path.write_bytes(dfs_bytes)
                rstats = extract_aig_raw_stats(I, n_po, n_and)
                by_dfs_sha[dfs_sha] = {
                    "cid": cid,
                    "family": FAMILY_MAP[cid],
                    "orig_aig_input": entry["aig_path"],
                    "dfs_sha": dfs_sha,
                    "dfs_aig_path": str(dfs_aig_path),
                    "orig_shas": [orig_sha],
                    "names": [row["name"]],
                    "is_noop": (row["name"] == "noop"),
                    "base_delay": float(row["base_delay"]),
                    "base_ands": int(row["base_ands"]),
                    "virt_delay": float(row["virt_delay"]),
                    "virt_dand": int(row["virt_dand"]),
                    "rebuilt_delay": float(row["rebuilt_delay"]),
                    "rebuilt_dand": int(row["rebuilt_dand"]),
                    "rebuilt_score": float(row["rebuilt_score"]),
                    "delay_ok": int(row["delay_ok"]),
                    "feasible": int(row["feasible"]),
                    "raw_stats": rstats,
                }
            else:
                rec = by_dfs_sha[dfs_sha]
                if orig_sha not in rec["orig_shas"]:
                    rec["orig_shas"].append(orig_sha)
                rec["names"].append(row["name"])
                if row["name"] == "noop":
                    rec["is_noop"] = True

        if matched_out:
            out_aig_match += 1
        else:
            raise RuntimeError(f"out.aig SHA mismatch for {cid}! Expected {out_sha}")
        circuits_pool[cid] = list(by_dfs_sha.values())

    total_unique = sum(len(v) for v in circuits_pool.values())
    print(
        f"[Step62A] Verified: raw={total_raw_props}, unique_dfs={total_unique}, "
        f"dropped_dangling={total_dropped_ands}, out.aig_match={out_aig_match}/{len(diag24)}",
        flush=True,
    )

    # Compute 13-dim features (noop-relative)
    for cid, pool in circuits_pool.items():
        noop = next(p for p in pool if p["is_noop"])
        for p in pool:
            p["features"] = compute_13_features(p, noop)

    # Map all 374 unique DFS AIGs + 24 original-order B0 AIGs (for serialization delta test)
    map_tasks = []
    for cid, pool in circuits_pool.items():
        safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", cid)
        for p in pool:
            map_tasks.append((
                f"dfs||{cid}||{p['dfs_sha']}",
                p["dfs_aig_path"],
                p["orig_aig_input"],
                str(map_work / "dfs" / safe / p["dfs_sha"][:12]),
            ))
    for cid, orig_p in orig_order_b0_paths.items():
        safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", cid)
        orig_in = next(e["aig_path"] for e in diag24 if e["cid"] == cid)
        map_tasks.append((
            f"origb0||{cid}",
            str(orig_p),
            orig_in,
            str(map_work / "origb0" / safe),
        ))

    print(f"[Step62A] Mapping {len(map_tasks)} AIGs across {args.cpu_workers} CPU workers...", flush=True)
    t_map0 = time.perf_counter()
    mapped: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=args.cpu_workers) as ex:
        futs = [ex.submit(_map_worker, t) for t in map_tasks]
        done = 0
        for f in as_completed(futs):
            r = f.result()
            mapped[r["key"]] = r
            done += 1
            if done % 50 == 0 or done == len(map_tasks):
                print(f"  mapped {done}/{len(map_tasks)}", flush=True)
    map_wall_s = time.perf_counter() - t_map0

    # Attach mapped labels & persist full JSONL
    cec_pass = 0
    jsonl_path = out_dir / "step62_proposals_mapped.jsonl"
    with jsonl_path.open("w") as jf:
        for cid, pool in circuits_pool.items():
            for p in pool:
                mr = mapped[f"dfs||{cid}||{p['dfs_sha']}"]
                ok = (mr.get("status") == "PASS" and mr.get("cec") == "PASS")
                p["cec_passed"] = ok
                p["status"] = mr.get("status")
                p["mapped_delay"] = float(mr["delay_ps"]) if ok else float("nan")
                p["mapped_area"] = float(mr["area"]) if ok else float("nan")
                p["map_s"] = float(mr.get("map_s", 0.0))
                p["e2e_abc_s"] = float(mr.get("e2e_abc_s", 0.0))
                if ok:
                    cec_pass += 1
            noop = next(p for p in pool if p["is_noop"])
            d0, a0 = noop["mapped_delay"], noop["mapped_area"]
            for p in pool:
                p["y_D"] = math.log(p["mapped_delay"] / d0)
                p["y_A"] = math.log(p["mapped_area"] / a0)
                jf.write(json.dumps(p) + "\n")

    print(f"[Step62A] CEC PASS: {cec_pass}/{total_unique} (persisted {jsonl_path})", flush=True)

    # Measure DFS vs Original-order mapping sensitivity on the 24 B0 outputs
    ser_d_ratios, ser_a_ratios = [], []
    ser_diff_cnt = 0
    for entry in diag24:
        cid = entry["cid"]
        m_dfs = mapped[f"dfs||{cid}||{b0_sha_map[cid]}"]
        m_org = mapped[f"origb0||{cid}"]
        if m_dfs.get("status") == "PASS" and m_org.get("status") == "PASS":
            dr = float(m_dfs["delay_ps"]) / float(m_org["delay_ps"])
            ar = float(m_dfs["area"]) / float(m_org["area"])
            ser_d_ratios.append(dr)
            ser_a_ratios.append(ar)
            if abs(dr - 1.0) > 1e-6 or abs(ar - 1.0) > 1e-6:
                ser_diff_cnt += 1

    # =========================================================================
    # STAGE 62B & 62C: 7-fold LOGO & 24-fold LOCO Dual Ridge + 9-Strategy Eval
    # =========================================================================
    all24_cids = sorted(circuits_pool.keys())
    sub23_cids = [c for c in all24_cids if c != "iscas89/s13207.1"]
    all_feat_idx = list(range(len(FEAT_NAMES)))

    preds_logo = run_cv_predictions(circuits_pool, all_feat_idx, mode="LOGO", lam=args.lam)
    preds_loco = run_cv_predictions(circuits_pool, all_feat_idx, mode="LOCO", lam=args.lam)

    eval_logo_24_5pct = evaluate_strategy_set(all24_cids, circuits_pool, b0_sha_map, preds_logo, area_budget=0.05)
    eval_loco_24_5pct = evaluate_strategy_set(all24_cids, circuits_pool, b0_sha_map, preds_loco, area_budget=0.05)
    eval_logo_24_0pct = evaluate_strategy_set(all24_cids, circuits_pool, b0_sha_map, preds_logo, area_budget=0.0)
    eval_logo_23_5pct = evaluate_strategy_set(sub23_cids, circuits_pool, b0_sha_map, preds_logo, area_budget=0.05)

    # Ranking metrics (Spearman, Kendall, tie-aware Top-1 / Top-3) across all 24 circuits
    def compute_ranking_stats(preds_dict: dict) -> dict:
        scorers = {
            "rebuilt_score (B1)": lambda cid, p: p["rebuilt_score"],
            "rebuilt_delay (B2)": lambda cid, p: p["rebuilt_delay"],
            "pred_yD (M1)": lambda cid, p: preds_dict[cid][p["dfs_sha"]]["yD_hat"],
        }
        out = {}
        for sname, sfn in scorers.items():
            sps, kts = [], []
            t1p = t1o = t3p = t3o = 0
            for cid in all24_cids:
                pool = circuits_pool[cid]
                xs = [sfn(cid, p) for p in pool]
                ys = [p["mapped_delay"] for p in pool]
                sp = spearman_rho(xs, ys)
                kt = kendall_tau(xs, ys)
                if sp is not None:
                    sps.append(sp)
                if kt is not None:
                    kts.append(kt)
                a, b, c, d = tie_aware_topk(pool, lambda p: sfn(cid, p), tol_opt=1e-4)
                t1p += int(a); t1o += int(b); t3p += int(c); t3o += int(d)
            out[sname] = {
                "sp_med": statistics.median(sps) if sps else 0.0,
                "sp_mean": statistics.mean(sps) if sps else 0.0,
                "kt_med": statistics.median(kts) if kts else 0.0,
                "n_valid": len(sps),
                "top1_range": f"{t1p}-{t1o}/24",
                "top3_range": f"{t3p}-{t3o}/24",
            }
        # Area correlation: dAND vs mapped_area vs pred_yA
        sp_da, sp_ya = [], []
        for cid in all24_cids:
            pool = circuits_pool[cid]
            ys = [p["y_A"] for p in pool]
            r1 = spearman_rho([float(p["rebuilt_dand"]) for p in pool], ys)
            r2 = spearman_rho([preds_dict[cid][p["dfs_sha"]]["yA_hat"] for p in pool], ys)
            if r1 is not None:
                sp_da.append(r1)
            if r2 is not None:
                sp_ya.append(r2)
        out["area_dAND_sp_med"] = statistics.median(sp_da) if sp_da else 0.0
        out["area_pred_yA_sp_med"] = statistics.median(sp_ya) if sp_ya else 0.0
        return out

    rank_logo = compute_ranking_stats(preds_logo)
    rank_loco = compute_ranking_stats(preds_loco)

    # =========================================================================
    # STAGE 62D: Feature-Group Ablation (F1-F4 -> F1-F7 -> F1-F10 -> F1-F13)
    # =========================================================================
    ablation_groups = [
        ("F1-F4 (Base Proxy)", list(range(0, 4))),
        ("F1-F7 (+Topo Depth)", list(range(0, 7))),
        ("F1-F10 (+Load/Fanout)", list(range(0, 10))),
        ("F1-F13 (+Phase/Cover Full)", list(range(0, 13))),
    ]
    ablation_results = []
    for gname, fidx in ablation_groups:
        pl = run_cv_predictions(circuits_pool, fidx, mode="LOGO", lam=args.lam)
        ev = evaluate_strategy_set(all24_cids, circuits_pool, b0_sha_map, pl, area_budget=0.05)
        rk = compute_ranking_stats(pl)
        ablation_results.append({
            "group": gname,
            "n_feats": len(fidx),
            "M1_D": ev["M1"]["delay_gm_pct"],
            "M1_A": ev["M1"]["area_gm_pct"],
            "M1_ADP": ev["M1"]["adp_gm_pct"],
            "M2_D": ev["M2"]["delay_gm_pct"],
            "M2_A": ev["M2"]["area_gm_pct"],
            "M2_ADP": ev["M2"]["adp_gm_pct"],
            "M2_viol5": ev["M2"]["viol_budget"],
            "M2s_D": ev["M2_safe"]["delay_gm_pct"],
            "M2s_viol5": ev["M2_safe"]["viol_budget"],
            "sp_yD_med": rk["pred_yD (M1)"]["sp_med"],
            "sp_yA_med": rk["area_pred_yA_sp_med"],
            "top3_M1": rk["pred_yD (M1)"]["top3_range"],
        })

    # =========================================================================
    # Write Comprehensive Markdown Report & JSON Summary
    # =========================================================================
    lines = [
        "# Stage B V6 Step 62：固定池（K=4）首轮映射感知评分实验报告",
        "",
        f"> **数据完整性**：24/24 输入匹配，528 条 Full 原始提案经精确 DFS 后序序列化去重为 **{total_unique} 个唯一 AIG**（悬空删除 `{total_dropped_ands}`），24/24 守卫提交输出与历史 `out.aig` 逐字节一致，映射后 `cec -n` **`{cec_pass}/{total_unique}` PASS**（总映射墙钟 `{map_wall_s:.1f}s`）。",
        f"> **序列化顺序扰动检验（24 张 B0：DFS 序 vs 诊断原序）**：Delay GM 比 `{(_gm(ser_d_ratios)-1)*100:+.3f}%`，Area GM 比 `{(_gm(ser_a_ratios)-1)*100:+.3f}%`，存在数值差异电路数 `{ser_diff_cnt}/24`。",
        f"> **逐提案持久化文件**：`{jsonl_path}`。",
        "",
        "---",
        "",
        "## 一、62C 主对照结果（7 折留一功能家族 LOGO，面积预算 ≤5%，N=24）",
        "",
        "| 策略 | Delay GM | Area GM | ADP GM | 面积超 5% | 面积超 10% | 最差延迟 | 最差面积 | vs B0 Delay (`p`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    b0_dr = eval_logo_24_5pct["B0"]["d_ratios"]
    for s in ["B0", "B1", "B2", "B3", "M1", "M2", "M2_safe", "O1", "O2"]:
        r = eval_logo_24_5pct[s]
        if s == "B0":
            vs_b0 = "ref"
        else:
            p_val = _wilcoxon_log_p(r["d_ratios"], b0_dr)
            rel_d = (_gm([a / b for a, b in zip(r["d_ratios"], b0_dr)]) - 1.0) * 100.0
            vs_b0 = f"`{rel_d:+.2f}%` (`p={p_val:.3g}`)"
        lines.append(
            f"| `{s}` | `{r['delay_gm_pct']:+.2f}%` | `{r['area_gm_pct']:+.2f}%` | `{r['adp_gm_pct']:+.2f}%` | "
            f"`{r['viol_budget']}/24` | `{r['viol_10']}/24` | `{r['worst_d_pct']:+.2f}%` | `{r['worst_a_pct']:+.2f}%` | {vs_b0} |"
        )

    lines += [
        "",
        "### 补充对照 A：24 折留一电路 LOCO（面积预算 ≤5%，N=24）",
        "",
        "| 策略 | Delay GM | Area GM | ADP GM | 面积超 5% | 面积超 10% |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s in ["B0", "B2", "B3", "M1", "M2", "M2_safe", "O2"]:
        r = eval_loco_24_5pct[s]
        lines.append(
            f"| `{s}` | `{r['delay_gm_pct']:+.2f}%` | `{r['area_gm_pct']:+.2f}%` | `{r['adp_gm_pct']:+.2f}%` | "
            f"`{r['viol_budget']}/24` | `{r['viol_10']}/24` |"
        )

    lines += [
        "",
        "### 补充对照 B：严格 0% 面积预算（7 折 LOGO，N=24）与排除 `s13207.1` 敏感性（N=23，≤5%）",
        "",
        "| 策略 | 0% 预算 Delay GM | 0% 预算 Area GM | 0% 预算超 0% | N=23 Delay GM | N=23 Area GM | N=23 ADP GM |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in ["B0", "B3", "M1", "M2", "M2_safe", "O2"]:
        r0 = eval_logo_24_0pct[s]
        r23 = eval_logo_23_5pct[s]
        lines.append(
            f"| `{s}` | `{r0['delay_gm_pct']:+.2f}%` | `{r0['area_gm_pct']:+.2f}%` | `{r0['viol_budget']}/24` | "
            f"`{r23['delay_gm_pct']:+.2f}%` | `{r23['area_gm_pct']:+.2f}%` | `{r23['adp_gm_pct']:+.2f}%` |"
        )

    lines += [
        "",
        "---",
        "",
        "## 二、排序一致性与并列敏感性（全池 374 唯一提案，7 折 LOGO）",
        "",
        "| 排序依据 | Delay Spearman 中位数（均值） | Kendall 中位数 | Top-1 区间（含并列） | Top-3 区间（含并列） |",
        "|---|---:|---:|---:|---:|",
    ]
    for sname in ["rebuilt_score (B1)", "rebuilt_delay (B2)", "pred_yD (M1)"]:
        rk = rank_logo[sname]
        lines.append(
            f"| `{sname}` | `{rk['sp_med']:.4f}` (`{rk['sp_mean']:.4f}`) | `{rk['kt_med']:.4f}` | "
            f"`{rk['top1_range']}` | `{rk['top3_range']}` |"
        )
    lines += [
        "",
        f"- **面积排序 Spearman 中位数（LOGO）**：`rebuilt_dand` = **`{rank_logo['area_dAND_sp_med']:.4f}`** vs 映射感知预测 `pred_yA` = **`{rank_logo['area_pred_yA_sp_med']:.4f}`**（LOCO: `{rank_loco['area_pred_yA_sp_med']:.4f}`）。",
        "",
        "---",
        "",
        "## 三、62D 特征分组消融（7 折 LOGO，同正则化 `λ=0.1`）",
        "",
        "| 特征子集 | 维数 | `M1` Delay | `M1` ADP | `M2` Delay | `M2` Area | `M2` ADP | `M2` 超 5% | `M2_safe` Delay (超 5%) | `yD` Spearman | `yA` Spearman | `M1` Top-3 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for ab in ablation_results:
        lines.append(
            f"| `{ab['group']}` | {ab['n_feats']} | `{ab['M1_D']:+.2f}%` | `{ab['M1_ADP']:+.2f}%` | "
            f"`{ab['M2_D']:+.2f}%` | `{ab['M2_A']:+.2f}%` | `{ab['M2_ADP']:+.2f}%` | `{ab['M2_viol5']}/24` | "
            f"`{ab['M2s_D']:+.2f}%` (`{ab['M2s_viol5']}/24`) | `{ab['sp_yD_med']:.4f}` | `{ab['sp_yA_med']:.4f}` | `{ab['top3_M1']}` |"
        )

    lines += [
        "",
        "---",
        "",
        "## 四、关键异常电路逐项对比（`aes_secworks` / `des_perf` / `arbiter` / `s35932` / `div`）",
        "",
        "| Circuit | Family | `B0` D (A) | `B2` D (A) | `M1` D (A) | `M2` D (A) | `M2_safe` D (A) | `O2` D (A) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    focus_cids = [
        "OpenABC/aes_secworks_orig", "ACE/des_perf_comb", "ACE/arbiter",
        "ACE/s35932_comb", "ACE/div", "OpenABC/picosoc_orig", "ACE/mem_ctrl",
    ]
    for cid in focus_cids:
        if cid not in circuits_pool:
            continue
        pool = circuits_pool[cid]
        noop = next(p for p in pool if p["is_noop"])
        d0, a0 = noop["mapped_delay"], noop["mapped_area"]
        by_sha = {p["dfs_sha"]: p for p in pool}
        cells = []
        for s in ["B0", "B2", "M1", "M2", "M2_safe", "O2"]:
            p = by_sha[eval_logo_24_5pct[s]["choices"][cid]]
            cells.append(f"`{(p['mapped_delay']/d0-1)*100:+.1f}%` (`{(p['mapped_area']/a0-1)*100:+.1f}%`)")
        lines.append(f"| `{cid}` | {FAMILY_MAP[cid]} | " + " | ".join(cells) + " |")

    rep_path = out_dir / "step62_report.md"
    rep_path.write_text("\n".join(lines) + "\n")

    def _strip_choices(d: dict) -> dict:
        return {k: {kk: vv for kk, vv in v.items() if kk not in ("d_ratios", "adp_ratios")} for k, v in d.items()}

    (out_dir / "step62_summary.json").write_text(json.dumps({
        "total_raw_props": total_raw_props,
        "total_unique_dfs": total_unique,
        "dropped_dangling_ands": total_dropped_ands,
        "out_aig_match": out_aig_match,
        "cec_pass": cec_pass,
        "map_wall_s": map_wall_s,
        "total_wall_s": time.perf_counter() - t_start,
        "serialization_delta": {
            "delay_gm_pct": (_gm(ser_d_ratios) - 1.0) * 100.0 if ser_d_ratios else 0.0,
            "area_gm_pct": (_gm(ser_a_ratios) - 1.0) * 100.0 if ser_a_ratios else 0.0,
            "diff_cnt": ser_diff_cnt,
        },
        "eval_logo_24_5pct": _strip_choices(eval_logo_24_5pct),
        "eval_loco_24_5pct": _strip_choices(eval_loco_24_5pct),
        "eval_logo_24_0pct": _strip_choices(eval_logo_24_0pct),
        "eval_logo_23_5pct": _strip_choices(eval_logo_23_5pct),
        "rank_logo": rank_logo,
        "rank_loco": rank_loco,
        "ablation_62D": ablation_results,
    }, indent=2))
    print(f"[Step62] Done in {time.perf_counter() - t_start:.1f}s! Report: {rep_path}", flush=True)


if __name__ == "__main__":
    main()
