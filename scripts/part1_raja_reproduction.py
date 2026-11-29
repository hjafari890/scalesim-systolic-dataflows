"""Compulsory Part 1: Reproduce Tejas Raja (arXiv:2410.22595, Oct 2024).

Runs BOTH:
  1. Tier 1A: Exact analytical Equations (1)-(3) from Raja (2024) across all
     8 extreme matrix configurations (M_R, N_R, P_R) in {5, 500}^3 for WS, IS, OS.
  2. Tier 1B: Cycle-accurate SCALE-Sim v2.0.2 GEMM simulations under:
       - Matched variable arrays (one stationary tile in SCALE-Sim row/column order)
       - Fixed 32x32 hardware array (showing how dataflow rankings change when
         array dimensions cannot resize per workload).

Also audits and quantifies discrepancies between Raja (2024) and SCALE-Sim v2.0.2.
"""

from __future__ import annotations

import csv
import itertools
import json
import math
import shutil
import time
from pathlib import Path

from scalesim.scale_sim import scalesim

BASE_DIR = Path(__file__).resolve().parents[1]
CFG_DIR = BASE_DIR / "configs" / "part1"
TOPO_DIR = BASE_DIR / "topologies" / "part1"
OUT_DIR = BASE_DIR / "outputs"
RAW_DIR = OUT_DIR / "part1_raw"

# Raja (2024) Section IV constants (He et al. Sparse-TPU, 28nm, 700 MHz, 32-bit FP MAC)
P_PE_WATTS = 2.17e-3
F_CLK_HZ = 700e6
T_CLK_SEC = 1.0 / F_CLK_HZ

# 8 extreme matrix configurations (M_R, N_R, P_R) in {5, 500}^3
CONFIGS_RAJA = list(itertools.product([5, 500], repeat=3))
DATAFLOWS = ["ws", "is", "os"]


def raja_mapping(m_r: int, n_r: int, p_r: int, df: str) -> tuple[int, int, int]:
    """Return (Sr, Sc, T) per Raja (2024) Table I for W_{M_R x N_R} * I_{N_R x P_R} = O_{M_R x P_R}."""
    if df == "ws":
        return m_r, n_r, p_r
    if df == "is":
        return n_r, p_r, m_r
    if df == "os":
        return m_r, p_r, n_r
    raise ValueError(f"Unknown dataflow: {df}")


def raja_analytical(m_r: int, n_r: int, p_r: int, df: str) -> dict:
    """Compute Raja (2024) Equations (1)-(3) analytical metrics."""
    sr, sc, t_dim = raja_mapping(m_r, n_r, p_r, df)
    n_pe = sr * sc
    n_cycles = 2 * sr + sc + t_dim - 2
    energy_j = n_pe * P_PE_WATTS * n_cycles * T_CLK_SEC
    return {
        "Sr": sr,
        "Sc": sc,
        "T": t_dim,
        "N_PE": n_pe,
        "raja_cycles": n_cycles,
        "raja_energy_uj": energy_j * 1e6,
        "raja_energy_mj": energy_j * 1e3,
    }


def write_gemm_topology(path: Path, name: str, m_r: int, n_r: int, p_r: int) -> tuple[int, int, int]:
    """Write SCALE-Sim GEMM CSV using exact bijection:
    Raja: W (M_R x N_R) * I (N_R x P_R) = O (M_R x P_R)
    SCALE-Sim GEMM: IFMAP (M_S x K_S) * Filter (K_S x N_S) = OFMAP (M_S x N_S)
    Bijection: M_S = P_R, K_S = N_R, N_S = M_R
      => Filter size = K_S * N_S = N_R * M_R (stationary in WS)
      => IFMAP  size = M_S * K_S = P_R * N_R (stationary in IS)
      => OFMAP  size = M_S * N_S = P_R * M_R (stationary in OS)
    """
    m_s, k_s, n_s = p_r, n_r, m_r
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"Layer, M, N, K,\n{name}, {m_s}, {n_s}, {k_s},\n", encoding="utf-8")
    return m_s, k_s, n_s


def write_cfg(path: Path, run_name: str, arr_h: int, arr_w: int, df: str, sram_kb: int = 102400) -> None:
    """Write SCALE-Sim configuration file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg_text = f"""[general]
run_name = {run_name}

[architecture_presets]
ArrayHeight:    {arr_h}
ArrayWidth:     {arr_w}
IfmapSramSzkB:  {sram_kb}
FilterSramSzkB: {sram_kb}
OfmapSramSzkB:  {sram_kb}
IfmapOffset:    0
FilterOffset:   100000000
OfmapOffset:    200000000
Dataflow:       {df}
Bandwidth:      100
MemoryBanks:    1
ReadRequestBuffer:  32
WriteRequestBuffer: 32

[layout]
IfmapCustomLayout: False
IfmapSRAMBankBandwidth: 100
IfmapSRAMBankNum: 10
IfmapSRAMBankPort: 2
FilterCustomLayout: False
FilterSRAMBankBandwidth: 100
FilterSRAMBankNum: 10
FilterSRAMBankPort: 2

[sparsity]
SparsitySupport: false
SparseRep: ellpack_block
OptimizedMapping: false
BlockSize: 8
RandomNumberGeneratorSeed: 40

[run_presets]
InterfaceBandwidth: CALC
UseRamulatorTrace: False
"""
    path.write_text(cfg_text, encoding="utf-8")


def run_single_scalesim(run_name: str, arr_h: int, arr_w: int, df: str, m_r: int, n_r: int, p_r: int) -> dict:
    """Execute one SCALE-Sim v2.0.2 GEMM simulation and parse compute/memory reports."""
    cfg_path = CFG_DIR / f"{run_name}.cfg"
    topo_path = TOPO_DIR / f"{run_name}.csv"
    m_s, k_s, n_s = write_gemm_topology(topo_path, f"L_{m_r}x{n_r}x{p_r}", m_r, n_r, p_r)
    write_cfg(cfg_path, run_name, arr_h, arr_w, df)

    run_out_dir = RAW_DIR / run_name
    if run_out_dir.exists():
        shutil.rmtree(run_out_dir)

    t0 = time.perf_counter()
    sim = scalesim(
        save_disk_space=True,
        verbose=False,
        config=str(cfg_path),
        topology=str(topo_path),
        input_type_gemm=True,
    )
    sim.run_scale(top_path=str(RAW_DIR))
    wall_s = time.perf_counter() - t0

    with open(run_out_dir / "COMPUTE_REPORT.csv", newline="", encoding="utf-8") as f:
        comp = next(csv.DictReader(f))
    with open(run_out_dir / "DETAILED_ACCESS_REPORT.csv", newline="", encoding="utf-8") as f:
        acc = next(csv.DictReader(f))

    # Strip whitespace from keys
    comp = {k.strip(): v.strip() for k, v in comp.items() if k}
    acc = {k.strip(): v.strip() for k, v in acc.items() if k}

    total_cycles = int(float(comp["Total Cycles"]))
    stall_cycles = int(float(comp["Stall Cycles"]))
    overall_util = float(comp["Overall Util %"])
    mapping_eff = float(comp["Mapping Efficiency %"])
    compute_util = float(comp["Compute Util %"])

    sram_ifmap = int(float(acc["SRAM IFMAP Reads"]))
    sram_filter = int(float(acc["SRAM Filter Reads"]))
    sram_ofmap = int(float(acc["SRAM OFMAP Writes"]))
    dram_ifmap = int(float(acc["DRAM IFMAP Reads"]))
    dram_filter = int(float(acc["DRAM Filter Reads"]))
    dram_ofmap = int(float(acc["DRAM OFMAP Writes"]))

    n_pe = arr_h * arr_w
    # Compute energy under Raja's constant PE power formula using SCALE-Sim's cycles
    sim_pe_const_energy_uj = (n_pe * P_PE_WATTS * total_cycles * T_CLK_SEC) * 1e6
    # Active-MAC-scaled energy (gating idle PEs): MACs * P_PE * T_CLK
    total_macs = m_r * n_r * p_r
    sim_active_mac_energy_uj = (total_macs * P_PE_WATTS * T_CLK_SEC) * 1e6

    return {
        "M_S": m_s,
        "K_S": k_s,
        "N_S": n_s,
        "arr_h": arr_h,
        "arr_w": arr_w,
        "sim_cycles": total_cycles,
        "sim_stall_cycles": stall_cycles,
        "overall_util_pct": overall_util,
        "mapping_eff_pct": mapping_eff,
        "compute_util_pct": compute_util,
        "sram_ifmap_reads": sram_ifmap,
        "sram_filter_reads": sram_filter,
        "sram_ofmap_writes": sram_ofmap,
        "sram_total_accesses": sram_ifmap + sram_filter + sram_ofmap,
        "dram_ifmap_reads": dram_ifmap,
        "dram_filter_reads": dram_filter,
        "dram_ofmap_writes": dram_ofmap,
        "dram_total_accesses": dram_ifmap + dram_filter + dram_ofmap,
        "sim_const_power_energy_uj": sim_pe_const_energy_uj,
        "sim_active_mac_energy_uj": sim_active_mac_energy_uj,
        "wall_seconds": round(wall_s, 3),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    fixed_rows = []

    print("=== Compulsory Part 1: Raja (2024) Reproduction ===")
    for m_r, n_r, p_r in CONFIGS_RAJA:
        cfg_label = f"{m_r}x{n_r}x{p_r}"
        for df in DATAFLOWS:
            ana = raja_analytical(m_r, n_r, p_r, df)
            # Matched variable array: notice in SCALE-Sim:
            #   WS: Sr = K_S = N_R, Sc = N_S = M_R  -> ArrayHeight = N_R, ArrayWidth = M_R
            #   IS: Sr = K_S = N_R, Sc = M_S = P_R  -> ArrayHeight = N_R, ArrayWidth = P_R
            #   OS: Sr = M_S = P_R, Sc = N_S = M_R  -> ArrayHeight = P_R, ArrayWidth = M_R
            if df == "ws":
                arr_h, arr_w = n_r, m_r
            elif df == "is":
                arr_h, arr_w = n_r, p_r
            else:  # os
                arr_h, arr_w = p_r, m_r

            sim_matched = run_single_scalesim(
                f"matched_{cfg_label}_{df}", arr_h, arr_w, df, m_r, n_r, p_r
            )
            cycle_delta = sim_matched["sim_cycles"] - ana["raja_cycles"]
            row = {
                "config": cfg_label,
                "M_R": m_r,
                "N_R": n_r,
                "P_R": p_r,
                "dataflow": df.upper(),
                "total_macs": m_r * n_r * p_r,
                **ana,
                **sim_matched,
                "cycle_delta_sim_minus_raja": cycle_delta,
            }
            rows.append(row)
            print(
                f"[Matched] {cfg_label:11s} {df.upper()} | arr={arr_h:3d}x{arr_w:3d} | "
                f"Raja={ana['raja_cycles']:4d} cyc ({ana['raja_energy_uj']:9.2f} uJ) | "
                f"SCALE-Sim={sim_matched['sim_cycles']:4d} cyc (delta={cycle_delta:+d}) | "
                f"SRAM={sim_matched['sram_total_accesses']:8d} | DRAM={sim_matched['dram_total_accesses']:8d} | "
                f"{sim_matched['wall_seconds']:.2f}s"
            )

            # Also run on fixed 32x32 array to expose the variable-array vs fixed-hardware contrast
            sim_32 = run_single_scalesim(
                f"fixed32_{cfg_label}_{df}", 32, 32, df, m_r, n_r, p_r
            )
            fixed_rows.append(
                {
                    "config": cfg_label,
                    "M_R": m_r,
                    "N_R": n_r,
                    "P_R": p_r,
                    "dataflow": df.upper(),
                    "total_macs": m_r * n_r * p_r,
                    **sim_32,
                }
            )

    summary_csv = OUT_DIR / "part1_summary.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fixed_csv = OUT_DIR / "part1_fixed32_contrast.csv"
    with open(fixed_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fixed_rows[0].keys()))
        writer.writeheader()
        writer.writerows(fixed_rows)

    # Discrepancy audit summary
    matched_by_cfg: dict[str, list[dict]] = {}
    for r in rows:
        matched_by_cfg.setdefault(r["config"], []).append(r)
    fixed_by_cfg: dict[str, list[dict]] = {}
    for r in fixed_rows:
        fixed_by_cfg.setdefault(r["config"], []).append(r)

    audit = {
        "raja_constants": {"P_PE_W": P_PE_WATTS, "F_clk_Hz": F_CLK_HZ},
        "ranking_comparison": [],
        "cycle_formula_differences": [
            {
                "config": r["config"],
                "dataflow": r["dataflow"],
                "raja_Sr": r["Sr"],
                "raja_Sc": r["Sc"],
                "raja_T": r["T"],
                "sim_arr_h": r["arr_h"],
                "sim_arr_w": r["arr_w"],
                "raja_cycles": r["raja_cycles"],
                "sim_cycles": r["sim_cycles"],
                "delta": r["cycle_delta_sim_minus_raja"],
            }
            for r in rows
            if r["cycle_delta_sim_minus_raja"] != 0
        ],
    }
    for cfg_label in matched_by_cfg:
        m_items = matched_by_cfg[cfg_label]
        f_items = fixed_by_cfg[cfg_label]

        def tied_winners(items: list[dict], key: str, tol: float = 1e-9) -> tuple[str, float]:
            best_val = min(float(x[key]) for x in items)
            winners = [x["dataflow"] for x in items if abs(float(x[key]) - best_val) <= tol]
            return " / ".join(winners), best_val

        raja_e_dfs, raja_e_val = tied_winners(m_items, "raja_energy_uj", tol=1e-9)
        sim_e_dfs, sim_e_val = tied_winners(m_items, "sim_const_power_energy_uj")
        sim_c_dfs, sim_c_val = tied_winners(m_items, "sim_cycles", tol=0.5)
        fix32_dfs, fix32_val = tied_winners(f_items, "sim_cycles", tol=0.5)
        dram_vals = {int(x["dram_total_accesses"]) for x in m_items}
        audit["ranking_comparison"].append(
            {
                "config": cfg_label,
                "best_raja_energy_dfs": raja_e_dfs,
                "best_raja_energy_uj": round(raja_e_val, 4),
                "best_matched_sim_energy_dfs": sim_e_dfs,
                "best_matched_sim_energy_uj": sim_e_val,
                "best_matched_sim_cycles_dfs": sim_c_dfs,
                "best_matched_sim_cycles": int(sim_c_val),
                "matched_dram_identical_across_dfs": len(dram_vals) == 1,
                "matched_dram_words": min(dram_vals),
                "best_fixed32_cycles_dfs": fix32_dfs,
                "best_fixed32_cycles": int(fix32_val),
            }
        )

    (OUT_DIR / "part1_discrepancy_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(f"\nSaved {summary_csv}, {fixed_csv}, and part1_discrepancy_audit.json")


if __name__ == "__main__":
    main()
