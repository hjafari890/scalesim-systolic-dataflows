"""Compulsory Part 2: Fixed-Hardware (32x32) Systolic Array Design Exploration.

Evaluates a single fixed 32x32 systolic array (1,024 PEs, 128 kB IFMAP / Filter / OFMAP SRAM)
across diverse GEMM shapes:
  - Approximately square matrices
  - Tall / skinny matrices (large M, small K, N)
  - Short / wide matrices (small M, large N)
  - Deep-reduction matrices (large K, small M, N)
  - Representative SmolLM2-1.7B projection shapes (prefill & single-token decode)

Compares WS, OS, and IS across execution cycles, PE utilization, SRAM accesses, and DRAM accesses
under both ideal bandwidth (CALC) and constrained bandwidth (USER, 16 words/cycle).
"""

from __future__ import annotations

import csv
import json
import shutil
import time
from pathlib import Path

from scalesim.scale_sim import scalesim

BASE_DIR = Path(__file__).resolve().parents[1]
CFG_DIR = BASE_DIR / "configs" / "part2"
TOPO_DIR = BASE_DIR / "topologies" / "part2"
OUT_DIR = BASE_DIR / "outputs"
RAW_DIR = OUT_DIR / "part2_raw"

ARRAY_H = 32
ARRAY_W = 32
SRAM_KB = 128

# Workloads in SCALE-Sim GEMM coordinates: IFMAP (M x K) * Filter (K x N) = OFMAP (M x N)
WORKLOADS = [
    ("square_256", "Square", 256, 256, 256),
    ("square_512", "Square", 512, 512, 512),
    ("tall_skinny_M", "Tall/Skinny (Large M)", 4096, 64, 64),
    ("tall_narrow_N", "Tall/Skinny (Narrow N)", 2048, 256, 16),
    ("short_wide_N", "Short/Wide (Large N)", 64, 64, 4096),
    ("short_wide_decode", "Short/Wide (Small-Batch Decode)", 16, 256, 2048),
    ("deep_reduction_K", "Deep Reduction (Large K)", 64, 4096, 64),
    ("smollm2_qproj_prefill_scaled", "SmolLM2 Prefill (Scaled 1:2 M, 1:4 K/N)", 128, 512, 512),
    ("smollm2_qproj_decode", "SmolLM2 Decode (M=1, Scaled 1:2 K/N)", 1, 1024, 1024),
]

DATAFLOWS = ["ws", "os", "is"]
BW_MODES = [
    ("CALC", 100),
    ("USER", 16),
]


def write_cfg(path: Path, run_name: str, df: str, bw_mode: str, bw_val: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg_text = f"""[general]
run_name = {run_name}

[architecture_presets]
ArrayHeight:    {ARRAY_H}
ArrayWidth:     {ARRAY_W}
IfmapSramSzkB:  {SRAM_KB}
FilterSramSzkB: {SRAM_KB}
OfmapSramSzkB:  {SRAM_KB}
IfmapOffset:    0
FilterOffset:   100000000
OfmapOffset:    200000000
Dataflow:       {df}
Bandwidth:      {bw_val}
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
InterfaceBandwidth: {bw_mode}
UseRamulatorTrace: False
"""
    path.write_text(cfg_text, encoding="utf-8")


def write_topology(path: Path, name: str, m: int, k: int, n: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"Layer, M, N, K,\n{name}, {m}, {n}, {k},\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    print("=== Compulsory Part 2: Fixed 32x32 Systolic Array DSE ===")
    for bw_mode, bw_val in BW_MODES:
        print(f"\n--- InterfaceBandwidth: {bw_mode} (Bandwidth={bw_val} words/cycle) ---")
        for w_name, category, m, k, n in WORKLOADS:
            topo_path = TOPO_DIR / f"{w_name}.csv"
            write_topology(topo_path, w_name, m, k, n)
            expected_macs = m * k * n

            for df in DATAFLOWS:
                run_name = f"{w_name}_{df}_{bw_mode.lower()}{bw_val}"
                cfg_path = CFG_DIR / f"{run_name}.cfg"
                write_cfg(cfg_path, run_name, df, bw_mode, bw_val)

                run_out_dir = RAW_DIR / run_name
                comp_csv = run_out_dir / "COMPUTE_REPORT.csv"
                acc_csv = run_out_dir / "DETAILED_ACCESS_REPORT.csv"
                bw_csv = run_out_dir / "BANDWIDTH_REPORT.csv"
                if comp_csv.exists() and acc_csv.exists() and bw_csv.exists():
                    wall_s = None
                    cached = True
                else:
                    cached = False
                    if run_out_dir.exists():
                        shutil.rmtree(run_out_dir, ignore_errors=True)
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

                with open(comp_csv, newline="", encoding="utf-8") as f:
                    comp = {k2.strip(): v2.strip() for k2, v2 in next(csv.DictReader(f)).items() if k2}
                with open(acc_csv, newline="", encoding="utf-8") as f:
                    acc = {k2.strip(): v2.strip() for k2, v2 in next(csv.DictReader(f)).items() if k2}
                with open(bw_csv, newline="", encoding="utf-8") as f:
                    bw_rep = {k2.strip(): v2.strip() for k2, v2 in next(csv.DictReader(f)).items() if k2}

                total_cycles = int(float(comp["Total Cycles"]))
                stall_cycles = int(float(comp["Stall Cycles"]))
                compute_cycles = total_cycles - stall_cycles
                overall_util = float(comp["Overall Util %"])
                mapping_eff = float(comp["Mapping Efficiency %"])
                compute_util = float(comp["Compute Util %"])

                sram_ifmap = int(float(acc["SRAM IFMAP Reads"]))
                sram_filter = int(float(acc["SRAM Filter Reads"]))
                sram_ofmap = int(float(acc["SRAM OFMAP Writes"]))
                dram_ifmap = int(float(acc["DRAM IFMAP Reads"]))
                dram_filter = int(float(acc["DRAM Filter Reads"]))
                dram_ofmap = int(float(acc["DRAM OFMAP Writes"]))

                # Cross-check overall_util / 100 * total_cycles * (ARRAY_H * ARRAY_W) against expected M*K*N MACs
                implied_macs = round(overall_util / 100.0 * total_cycles * ARRAY_H * ARRAY_W)
                assert abs(implied_macs - expected_macs) <= max(1, round(1e-4 * expected_macs)), (
                    f"MAC mismatch for {run_name}: implied={implied_macs}, expected={expected_macs}"
                )
                row = {
                    "bw_mode": bw_mode,
                    "bw_limit": bw_val,
                    "workload": w_name,
                    "category": category,
                    "M": m,
                    "K": k,
                    "N": n,
                    "total_macs": expected_macs,
                    "implied_macs_check": implied_macs,
                    "dataflow": df.upper(),
                    "total_cycles": total_cycles,
                    "compute_cycles": compute_cycles,
                    "stall_cycles": stall_cycles,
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
                    "avg_ifmap_dram_bw": float(bw_rep["Avg IFMAP DRAM BW"]),
                    "avg_filter_dram_bw": float(bw_rep["Avg FILTER DRAM BW"]),
                    "avg_ofmap_dram_bw": float(bw_rep["Avg OFMAP DRAM BW"]),
                    "cached": cached,
                    "wall_seconds": "" if wall_s is None else round(wall_s, 3),
                }
                rows.append(row)
                wall_str = "cached" if wall_s is None else f"{wall_s:.2f}s"
                print(
                    f"[{bw_mode:4s}] {w_name:28s} {df.upper()} | cyc={total_cycles:8d} (stall={stall_cycles:7d}) | "
                    f"util={overall_util:6.2f}% | map={mapping_eff:6.2f}% | "
                    f"SRAM={row['sram_total_accesses']:10d} | DRAM={row['dram_total_accesses']:10d} | {wall_str}",
                    flush=True,
                )

    summary_csv = OUT_DIR / "part2_summary.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Verify Operand Protection Invariant (<= check; IS ties WS/OS on IFMAP reads in tall_narrow_N) under CALC mode
    calc_rows = [r for r in rows if r["bw_mode"] == "CALC"]
    invariants = []
    for w_name, _, _, _, _ in WORKLOADS:
        sub = {r["dataflow"]: r for r in calc_rows if r["workload"] == w_name}
        ws_min_filt = sub["WS"]["sram_filter_reads"] <= min(sub["OS"]["sram_filter_reads"], sub["IS"]["sram_filter_reads"])
        is_min_ifmap = sub["IS"]["sram_ifmap_reads"] <= min(sub["WS"]["sram_ifmap_reads"], sub["OS"]["sram_ifmap_reads"])
        os_min_ofmap = sub["OS"]["sram_ofmap_writes"] <= min(sub["WS"]["sram_ofmap_writes"], sub["IS"]["sram_ofmap_writes"])
        min_cyc = min(r["total_cycles"] for r in sub.values())
        min_dram = min(r["dram_total_accesses"] for r in sub.values())
        best_cyc = " / ".join(df for df in ("WS", "OS", "IS") if sub[df]["total_cycles"] == min_cyc)
        best_dram = " / ".join(df for df in ("WS", "OS", "IS") if sub[df]["dram_total_accesses"] == min_dram)
        invariants.append(
            {
                "workload": w_name,
                "best_cycles_df": best_cyc,
                "best_dram_df": best_dram,
                "ws_min_filter_sram": ws_min_filt,
                "is_min_ifmap_sram": is_min_ifmap,
                "os_min_ofmap_sram": os_min_ofmap,
            }
        )

    (OUT_DIR / "part2_invariants.json").write_text(json.dumps(invariants, indent=2), encoding="utf-8")
    print(f"\nSaved {summary_csv} and part2_invariants.json")


if __name__ == "__main__":
    main()
