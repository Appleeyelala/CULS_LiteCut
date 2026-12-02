#!/usr/bin/env python3
"""Step 48: Category 2 Paper Polish — Delay-Area Pareto Sweep (P1-3) + Brand-New ITC'99 One-Shot Blind Test (P1-4).

Part A (Delay-Area Pareto Sweep on STD4 N=98 & EPFL N=19):
  - Sweeps `--grad-lam-area` in {0.5, 1.0, 2.0, 4.0} for Stage B Full (fast GPU mode, 100% post-map CEC,
    symmetric opt_s / e2e_s timing), reusing cached `orig_map` from permanent ABC baseline cache!
  - Generates `output/pareto_delay_area.png`.

Part B (Brand-New Truly Unblinded One-Shot Blind Test on ITC'99, 28 circuits):
  - Converts all 28 `rlo_benchmark/itc99/*.bench` via `read_bench; comb; strash; write_aiger`.
  - Evaluates all 10 core methods: orig_map, abc_resyn2, abc_dch, abc_resyn2_dch,
    stageA_fixed, stageB_menu_greedy, stageB_no_fo, stageB_full, stageA_dch, stageB_full_dch.
  - 100% post-map CEC (`rc==0` + `cec_passed`), symmetric `opt_s` & `e2e_s` timing, caches ITC'99 ABC baselines.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from scipy.stats import wilcoxon

from scripts.step4_fanout_pilot import ABC_EVAL, LIB_ASAP7
from scripts.step5_longchain_panel import DS_ROOT
from scripts.step19_stageb_foinc_panel import _run_gpuls_diag
from scripts.step47_codex_unified_eval import (
    DEFAULT_ABC_CACHE,
    RESYN2_EXPANDED,
    RLO_ROOT,
    STAGE_A_FLAGS,
    STAGE_B_FULL_FLAGS,
    STAGE_B_MENU_GREEDY_FLAGS,
    STAGE_B_NO_FO_FLAGS,
    _gm,
    _run_abc_timed_in_session,
    _wilcoxon_log_p,
    sha256_file,
)


def load_pareto_circuits() -> list[dict]:
    """Load STD4 (ACE+OpenABC+iwls22+iwls24, excluding hyp) + EPFL (excluding hyp)."""
    circuits = []
    for suite in ["ACE", "OpenABC", "iwls2022", "iwls2024"]:
        for p in sorted((DS_ROOT / suite).glob("*.aig")):
            if p.stem in ("hyp", "hyp_orig"):
                continue
            circuits.append({"cid": f"{suite}/{p.stem}", "group": "STD4", "aig": str(p), "sha256": sha256_file(p)})
    for sub in ["arithmetic", "random_control"]:
        for p in sorted((RLO_ROOT / "EPFL" / sub).glob("*.aig")):
            if p.stem == "hyp":
                continue
            circuits.append({"cid": f"EPFL/{sub}/{p.stem}", "group": "EPFL", "aig": str(p), "sha256": sha256_file(p)})
    return circuits


def prepare_itc99_circuits(conv_dir: Path) -> list[dict]:
    conv_dir.mkdir(parents=True, exist_ok=True)
    circuits = []
    for bp in sorted((RLO_ROOT / "itc99").glob("*.bench")):
        out_aig = conv_dir / f"{bp.stem}.aig"
        p = subprocess.run(
            [str(ABC_EVAL), "-c", f"read_bench {bp}; comb; strash; write_aiger {out_aig}"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180,
        )
        if p.returncode != 0 or not out_aig.is_file():
            print(f"  WARN: failed to convert {bp.name}", flush=True)
            continue
        hdr = out_aig.open("rb").readline().decode("ascii", errors="ignore").split()
        if len(hdr) < 6 or int(hdr[5]) == 0:
            continue
        circuits.append({"cid": f"ITC99/{bp.stem}", "name": bp.stem, "aig": str(out_aig), "ands": int(hdr[5]), "sha256": sha256_file(out_aig)})
    return circuits


def plot_pareto(pareto_summary: dict, plot_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=150)
    for ax, gkey, title in [
        (axes[0], "STD4", "Standard 4 Suites (N=98)"),
        (axes[1], "EPFL", "EPFL Suite (N=19)"),
    ]:
        pts = pareto_summary[gkey]
        lams = [0.5, 1.0, 2.0, 4.0]
        xs = [pts[f"lam_{l}"]["a_gm_pct"] for l in lams]
        ys = [pts[f"lam_{l}"]["d_gm_pct"] for l in lams]
        ax.plot(xs, ys, "o-", color="#1f77b4", lw=2, markersize=7, label="Stage B Full (--grad-lam-area sweep)")
        for l, x, y in zip(lams, xs, ys):
            ax.annotate(f"lam={l}", (x, y), textcoords="offset points", xytext=(6, 5), fontsize=9)
        ax.axhline(0, color="gray", ls="--", lw=0.7)
        ax.axvline(0, color="gray", ls="--", lw=0.7)
        ax.set_xlabel("Mapped Area GM Change vs orig (%)")
        ax.set_ylabel("Mapped Delay GM Change vs orig (%)")
        ax.set_title(f"Delay-Area Trade-off: {title}")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_path)
    plt.close(fig)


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
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    abc_sha = sha256_file(ABC_EVAL)
    lib_sha = sha256_file(LIB_ASAP7)
    gpuls_sha = sha256_file(gpuls_bin)

    cache_path = args.abc_cache
    cache_data = {"meta": {"abc_sha256": abc_sha, "lib_sha256": lib_sha}, "entries": {}}
    if cache_path.is_file():
        old_c = json.loads(cache_path.read_text())
        if old_c.get("meta", {}).get("abc_sha256") == abc_sha and old_c.get("meta", {}).get("lib_sha256") == lib_sha:
            cache_data = old_c
            print(f"Loaded {len(cache_data['entries'])} cached ABC entries from {cache_path}", flush=True)

    t0 = time.perf_counter()

    # =========================================================================
    # PART A: Delay-Area Pareto Sweep (--grad-lam-area in {0.5, 1.0, 2.0, 4.0})
    # =========================================================================
    pareto_circuits = load_pareto_circuits()
    lams = [0.5, 1.0, 2.0, 4.0]
    print(f"=== Part A: Delay-Area Pareto Sweep on N={len(pareto_circuits)} circuits x {len(lams)} lambdas ===", flush=True)

    p_eval: dict[tuple[str, str], dict] = {}
    p_ginfo: dict[tuple[str, str], dict] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = []
        # Fetch orig_map from cache (or compute if missing)
        for c in pareto_circuits:
            ckey = f"orig_map||{c['sha256']}"
            if ckey in cache_data["entries"]:
                p_eval[("orig_map", c["cid"])] = dict(cache_data["entries"][ckey])
            else:
                slug = c["cid"].replace("/", "__")
                futs.append(pool.submit(_run_abc_timed_in_session, ("orig_map", c["cid"], c["aig"], c["aig"], "", str(work_dir / f"p_orig__{slug}"))))

        for lam in lams:
            tag = f"lam_{lam}"
            flags = f"{STAGE_B_FULL_FLAGS} --grad-lam-area {lam}"
            tg0 = time.perf_counter()
            ok_n = 0
            for c in pareto_circuits:
                cid = c["cid"]
                slug = cid.replace("/", "__")
                cdir = work_dir / f"p_{tag}__{slug}"
                cdir.mkdir(parents=True, exist_ok=True)
                out_aig = cdir / "out.aig"
                gi = _run_gpuls_diag(gpuls_bin, Path(c["aig"]), out_aig, flags, timeout_s=600)
                p_ginfo[(tag, cid)] = gi
                if gi["status"] == "OK":
                    ok_n += 1
                    futs.append(pool.submit(_run_abc_timed_in_session, (tag, cid, str(out_aig), c["aig"], "", str(cdir))))
                else:
                    p_eval[(tag, cid)] = {"status": gi["status"], "cec": "ERROR"}
            print(f"  [Pareto GPU {tag}] {ok_n}/{len(pareto_circuits)} OK ({time.perf_counter()-tg0:.1f}s)", flush=True)

        for fut in as_completed(futs):
            tag, cid, res = fut.result()
            p_eval[(tag, cid)] = res

    pareto_summary = {}
    md_lines = [
        "## Delay–Area Pareto Sweep (`--grad-lam-area`, Fast GPU, 100% Post-Map CEC)\n",
    ]
    for gname in ["STD4", "EPFL"]:
        gsub = [c for c in pareto_circuits if c["group"] == gname]
        req = ["orig_map"] + [f"lam_{l}" for l in lams]
        common = [c for c in gsub if all(p_eval.get((m, c["cid"]), {}).get("status") == "PASS" and p_eval.get((m, c["cid"]), {}).get("cec") == "PASS" for m in req)]
        pareto_summary[gname] = {}
        md_lines.append(f"### Pareto: {gname} (strict common N = {len(common)} / {len(gsub)})\n")
        md_lines.append("| `--grad-lam-area` | Delay GM | Delay Med | Area GM | ADP GM | `opt_s` | `e2e_s` |")
        md_lines.append("|---:|---:|---:|---:|---:|---:|---:|")
        print(f"\n=== Pareto {gname} (N={len(common)}/{len(gsub)}) ===", flush=True)
        for lam in lams:
            tag = f"lam_{lam}"
            dr, ar, adpr = [], [], []
            opt_s = e2e_s = 0.0
            for c in common:
                o = p_eval[("orig_map", c["cid"])]
                r = p_eval[(tag, c["cid"])]
                gi = p_ginfo[(tag, c["cid"])]
                dr.append(r["delay_ps"] / o["delay_ps"])
                ar.append(r["area"] / o["area"])
                adpr.append((r["delay_ps"] * r["area"]) / (o["delay_ps"] * o["area"]))
                opt_s += gi.get("rw4b_total_s", 0.0)
                e2e_s += gi.get("wall_s", 0.0) + (r.get("e2e_abc_s") or 0.0)
            rec = {
                "n": len(common),
                "d_gm_pct": (_gm(dr) - 1.0) * 100.0,
                "d_med_pct": (statistics.median(dr) - 1.0) * 100.0,
                "a_gm_pct": (_gm(ar) - 1.0) * 100.0,
                "adp_gm_pct": (_gm(adpr) - 1.0) * 100.0,
                "opt_s": opt_s,
                "e2e_s": e2e_s,
            }
            pareto_summary[gname][tag] = rec
            print(f"  lam={lam:3.1f} | D={rec['d_gm_pct']:+6.2f}% (med {rec['d_med_pct']:+6.2f}%) | A={rec['a_gm_pct']:+6.2f}% | ADP={rec['adp_gm_pct']:+6.2f}% | opt={opt_s:5.1f}s e2e={e2e_s:5.1f}s", flush=True)
            md_lines.append(f"| `{lam}` | `{rec['d_gm_pct']:+.2f}%` | `{rec['d_med_pct']:+.2f}%` | `{rec['a_gm_pct']:+.2f}%` | `{rec['adp_gm_pct']:+.2f}%` | `{opt_s:.1f}s` | `{e2e_s:.1f}s` |")
        md_lines.append("")

    plot_pareto(pareto_summary, out_dir / "pareto_delay_area.png")

    # =========================================================================
    # PART B: Brand-New Truly Unblinded One-Shot Blind Test on ITC'99 (28 circuits)
    # =========================================================================
    itc_circuits = prepare_itc99_circuits(out_dir / "itc99_comb_aig")
    print(f"\n=== Part B: Brand-New One-Shot Blind Test on ITC'99 (N={len(itc_circuits)} comb circuits) ===", flush=True)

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
        ("stageB_full", STAGE_B_FULL_FLAGS),
    ]
    itc_eval: dict[tuple[str, str], dict] = {}
    itc_ginfo: dict[tuple[str, str], dict] = {}

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = []
        for tag, flow in abc_flows:
            for c in itc_circuits:
                cid = c["cid"]
                slug = cid.replace("/", "__")
                futs.append(pool.submit(_run_abc_timed_in_session, (tag, cid, c["aig"], c["aig"], flow, str(work_dir / f"itc_{tag}__{slug}"))))

        for tag, flags in gpu_flows:
            tg0 = time.perf_counter()
            ok_n = 0
            for c in itc_circuits:
                cid = c["cid"]
                slug = cid.replace("/", "__")
                cdir = work_dir / f"itc_{tag}__{slug}"
                cdir.mkdir(parents=True, exist_ok=True)
                out_aig = cdir / "out.aig"
                gi = _run_gpuls_diag(gpuls_bin, Path(c["aig"]), out_aig, flags, timeout_s=600)
                itc_ginfo[(tag, cid)] = gi
                if gi["status"] == "OK":
                    ok_n += 1
                    if tag in ("stageA_fixed", "stageB_full"):
                        dch_tag = "stageA_dch" if tag == "stageA_fixed" else "stageB_full_dch"
                        dch_dir = work_dir / f"itc_{dch_tag}__{slug}"
                        dch_dir.mkdir(parents=True, exist_ok=True)
                        dch_in = dch_dir / "in.aig"
                        shutil.copy2(out_aig, dch_in)
                        futs.append(pool.submit(_run_abc_timed_in_session, (dch_tag, cid, str(dch_in), c["aig"], "strash; dch", str(dch_dir))))
                    futs.append(pool.submit(_run_abc_timed_in_session, (tag, cid, str(out_aig), c["aig"], "", str(cdir))))
                else:
                    itc_eval[(tag, cid)] = {"status": gi["status"], "cec": "ERROR"}
                    if tag in ("stageA_fixed", "stageB_full"):
                        dch_tag = "stageA_dch" if tag == "stageA_fixed" else "stageB_full_dch"
                        itc_eval[(dch_tag, cid)] = {"status": gi["status"], "cec": "ERROR"}
            print(f"  [ITC99 GPU {tag:18s}] {ok_n}/{len(itc_circuits)} OK ({time.perf_counter()-tg0:.1f}s)", flush=True)

        for fut in as_completed(futs):
            tag, cid, res = fut.result()
            itc_eval[(tag, cid)] = res

    shutil.rmtree(work_dir, ignore_errors=True)

    # Save ITC99 ABC baselines to permanent cache too
    for c in itc_circuits:
        for tag, _ in abc_flows:
            r = itc_eval.get((tag, c["cid"]), {})
            if r.get("status") == "PASS" and r.get("cec") == "PASS":
                ckey = f"{tag}||{c['sha256']}"
                cache_data["entries"][ckey] = {k: v for k, v in r.items() if k not in ("po_arrivals_ps", "po_details", "abc_native_trace_lines")}
    cache_path.write_text(json.dumps(cache_data, indent=2))

    all_itc_m = [
        "orig_map", "abc_resyn2", "abc_dch", "abc_resyn2_dch",
        "stageA_fixed", "stageB_menu_greedy", "stageB_no_fo", "stageB_full",
        "stageA_dch", "stageB_full_dch",
    ]
    gpu_set = {t for t, _ in gpu_flows}

    def _ok_itc(m: str, cid: str) -> bool:
        r = itc_eval.get((m, cid), {})
        return r.get("status") == "PASS" and r.get("cec") == "PASS" and bool(r.get("delay_ps")) and bool(r.get("area"))

    for m in all_itc_m:
        cnt = sum(1 for c in itc_circuits if _ok_itc(m, c["cid"]))
        fails = [c["cid"] for c in itc_circuits if not _ok_itc(m, c["cid"])]
        print(f"  [ITC99 PASS] {m:18s}: {cnt:2d}/{len(itc_circuits)}" + (f" fails={fails}" if fails else ""), flush=True)

    common_itc = [c for c in itc_circuits if all(_ok_itc(m, c["cid"]) for m in all_itc_m)]
    excluded_itc = [c["cid"] for c in itc_circuits if c not in common_itc]

    sa_dr = [itc_eval[("stageA_fixed", c["cid"])]["delay_ps"] / itc_eval[("orig_map", c["cid"])]["delay_ps"] for c in common_itc]
    mg_dr = [itc_eval[("stageB_menu_greedy", c["cid"])]["delay_ps"] / itc_eval[("orig_map", c["cid"])]["delay_ps"] for c in common_itc]

    md_lines.append(f"## ITC'99 Brand-New Unblinded One-Shot Blind Test (strict common N = {len(common_itc)} / {len(itc_circuits)})\n")
    if excluded_itc:
        md_lines.append(f"> Excluded ({len(excluded_itc)}): `{', '.join(excluded_itc)}`\n")
    md_lines.append("| Method | Delay GM | Delay Med | Area GM | ADP GM | vs `orig` | vs `Stage A` (W/L/T, p) | vs `menu-greedy` (W/L/T, p) | `opt_s` | `e2e_s` |")
    md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    itc_summary = {"n_common": len(common_itc), "n_total": len(itc_circuits), "excluded": excluded_itc, "methods": {}}
    print(f"\n=== ITC99 ONE-SHOT BLIND TEST (strict common N={len(common_itc)}/{len(itc_circuits)}) ===", flush=True)
    for m in all_itc_m:
        if m == "orig_map":
            continue
        dr, ar, adpr = [], [], []
        w_o = w_a = l_a = t_a = w_mg = l_mg = t_mg = 0
        opt_s = e2e_s = 0.0
        for idx, c in enumerate(common_itc):
            cid = c["cid"]
            o = itc_eval[("orig_map", cid)]
            r = itc_eval[(m, cid)]
            d_r = r["delay_ps"] / o["delay_ps"]
            a_r = r["area"] / o["area"]
            adp_r = d_r * a_r
            dr.append(d_r); ar.append(a_r); adpr.append(adp_r)
            if d_r < 1.0 - 1e-6: w_o += 1
            if d_r < sa_dr[idx] - 1e-6: w_a += 1
            elif d_r > sa_dr[idx] + 1e-6: l_a += 1
            else: t_a += 1
            if d_r < mg_dr[idx] - 1e-6: w_mg += 1
            elif d_r > mg_dr[idx] + 1e-6: l_mg += 1
            else: t_mg += 1
            if m in gpu_set:
                gi = itc_ginfo[(m, cid)]
                opt_s += gi.get("rw4b_total_s", 0.0)
                e2e_s += gi.get("wall_s", 0.0) + (r.get("e2e_abc_s") or 0.0)
            elif m in ("stageA_dch", "stageB_full_dch"):
                src_m = "stageA_fixed" if m == "stageA_dch" else "stageB_full"
                gi = itc_ginfo[(src_m, cid)]
                opt_s += gi.get("rw4b_total_s", 0.0) + (r.get("opt_core_s") or 0.0)
                e2e_s += gi.get("wall_s", 0.0) + (r.get("e2e_abc_s") or 0.0)
            else:
                opt_s += r.get("opt_core_s", 0.0)
                e2e_s += r.get("e2e_abc_s", 0.0)

        p_a = _wilcoxon_log_p(dr, sa_dr) if m != "stageA_fixed" else 1.0
        p_mg = _wilcoxon_log_p(dr, mg_dr) if m != "stageB_menu_greedy" else 1.0
        ms = {
            "d_gm_pct": (_gm(dr) - 1.0) * 100.0,
            "d_med_pct": (statistics.median(dr) - 1.0) * 100.0,
            "a_gm_pct": (_gm(ar) - 1.0) * 100.0,
            "adp_gm_pct": (_gm(adpr) - 1.0) * 100.0,
            "wins_orig": w_o,
            "vs_A_wlt": [w_a, l_a, t_a], "p_vs_A": p_a,
            "vs_mg_wlt": [w_mg, l_mg, t_mg], "p_vs_mg": p_mg,
            "opt_s": opt_s, "e2e_s": e2e_s,
        }
        itc_summary["methods"][m] = ms
        print(
            f"  {m:18s} | D={ms['d_gm_pct']:+6.2f}% (med {ms['d_med_pct']:+6.2f}%) | A={ms['a_gm_pct']:+6.2f}% | "
            f"ADP={ms['adp_gm_pct']:+6.2f}% | vsA={w_a:2d}/{l_a:2d}/{t_a:2d} (p={p_a:.2e}) | "
            f"vsMG={w_mg:2d}/{l_mg:2d}/{t_mg:2d} (p={p_mg:.2e}) | opt={opt_s:5.1f}s e2e={e2e_s:6.1f}s",
            flush=True,
        )
        md_lines.append(
            f"| `{m}` | `{ms['d_gm_pct']:+.2f}%` | `{ms['d_med_pct']:+.2f}%` | `{ms['a_gm_pct']:+.2f}%` | "
            f"`{ms['adp_gm_pct']:+.2f}%` | `{w_o}/{len(common_itc)}` | `{w_a}/{l_a}/{t_a}` (`{p_a:.2e}`) | "
            f"`{w_mg}/{l_mg}/{t_mg}` (`{p_mg:.2e}`) | `{opt_s:.1f}s` | `{e2e_s:.1f}s` |"
        )
    md_lines.append("")

    full = {
        "provenance": {"gpuls_sha256": gpuls_sha, "abc_sha256": abc_sha, "lib_sha256": lib_sha},
        "pareto": pareto_summary,
        "itc99_blind": itc_summary,
        "total_wall_s": time.perf_counter() - t0,
    }
    (out_dir / "pareto_and_itc99_summary.json").write_text(json.dumps(full, indent=2))
    (out_dir / "pareto_and_itc99_tables.md").write_text("\n".join(md_lines) + "\n")
    print(f"\nDONE step48_pareto_and_itc99_blind (total_wall_s={full['total_wall_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
