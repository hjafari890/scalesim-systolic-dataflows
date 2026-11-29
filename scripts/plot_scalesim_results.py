"""Generate publication-quality figures for Compulsory Parts 1 & 2."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"


def load_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_part1() -> None:
    rows = load_csv(OUT_DIR / "part1_summary.csv")
    fixed_rows = load_csv(OUT_DIR / "part1_fixed32_contrast.csv")

    configs = []
    for r in rows:
        if r["config"] not in configs:
            configs.append(r["config"])

    dfs = ["WS", "IS", "OS"]
    colors = {"WS": "#2563eb", "IS": "#16a34a", "OS": "#ea580c"}

    def by_cfg_df(data):
        return {(r["config"], r["dataflow"]): r for r in data}

    m_map = by_cfg_df(rows)
    f_map = by_cfg_df(fixed_rows)

    x = np.arange(len(configs))
    width = 0.26

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # (a) Raja Eq.(1) analytical energy (uJ, log scale)
    ax = axes[0, 0]
    for i, df in enumerate(dfs):
        vals = [float(m_map[(c, df)]["raja_energy_uj"]) for c in configs]
        ax.bar(x + (i - 1) * width, vals, width, label=df, color=colors[df])
    ax.set_yscale("log")
    ax.set_title("(a) Raja (2024) Analytical Energy (Variable Array $S_R \\times S_C$)")
    ax.set_ylabel("Energy ($\\mu$J, log scale)")
    ax.set_xticks(x)
    ax.set_xticklabels(configs, rotation=30, ha="right", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()

    # (b) SCALE-Sim matched-array cycles
    ax = axes[0, 1]
    for i, df in enumerate(dfs):
        vals = [float(m_map[(c, df)]["sim_cycles"]) for c in configs]
        ax.bar(x + (i - 1) * width, vals, width, label=df, color=colors[df])
    ax.set_title("(b) SCALE-Sim v2.0.2 Cycles (Matched Array $S_R \\times S_C$)")
    ax.set_ylabel("Execution Cycles")
    ax.set_xticks(x)
    ax.set_xticklabels(configs, rotation=30, ha="right", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()

    # (c) Same energy model as (a), using matched-array simulator cycles
    ax = axes[1, 0]
    for i, df in enumerate(dfs):
        vals = [float(m_map[(c, df)]["sim_const_power_energy_uj"]) for c in configs]
        ax.bar(x + (i - 1) * width, vals, width, label=df, color=colors[df])
    ax.set_yscale("log")
    ax.sharey(axes[0, 0])
    ax.set_title("(c) Matched Array: PE Energy from SCALE-Sim Cycles")
    ax.set_ylabel("Energy (µJ, log scale)")
    ax.set_xticks(x)
    ax.set_xticklabels(configs, rotation=30, ha="right", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()

    # (d) Fixed 32x32 array cycles (showing ranking reversal vs variable array)
    ax = axes[1, 1]
    for i, df in enumerate(dfs):
        vals = [float(f_map[(c, df)]["sim_cycles"]) for c in configs]
        ax.bar(x + (i - 1) * width, vals, width, label=df, color=colors[df])
    ax.set_yscale("log")
    ax.set_title("(d) Fixed $32\\times 32$ Array Cycles (Realistic Hardware Constraint)")
    ax.set_ylabel("Execution Cycles (log scale)")
    ax.set_xticks(x)
    ax.set_xticklabels(configs, rotation=30, ha="right", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()

    fig.suptitle("Compulsory Part 1: Reproduction & Audit of Raja (2024) Systolic Array Dataflows", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "part1_raja_energy_and_cycles.png", dpi=300)
    plt.close(fig)


def plot_part2() -> None:
    rows = load_csv(OUT_DIR / "part2_summary.csv")
    calc = [r for r in rows if r["bw_mode"] == "CALC"]
    user = [r for r in rows if r["bw_mode"] == "USER"]

    workloads = []
    for r in calc:
        if r["workload"] not in workloads:
            workloads.append(r["workload"])

    short_labels = {
        "square_256": "Square\n256x256x256",
        "square_512": "Square\n512x512x512",
        "tall_skinny_M": "Tall/Skinny\n4096x64x64",
        "tall_narrow_N": "Tall/Narrow\n2048x256x16",
        "short_wide_N": "Short/Wide\n64x64x4096",
        "short_wide_decode": "Small Decode\n16x256x2048",
        "deep_reduction_K": "Deep-K\n64x4096x64",
        "smollm2_qproj_prefill_scaled": "SmolLM2 Prefill\n(1:2 M, 1:4 K/N)\n128x512x512",
        "smollm2_qproj_decode": "SmolLM2 Decode\n(1:2 K/N)\n1x1024x1024",
    }

    dfs = ["WS", "OS", "IS"]
    colors = {"WS": "#2563eb", "OS": "#ea580c", "IS": "#16a34a"}
    c_map = {(r["workload"], r["dataflow"]): r for r in calc}
    u_map = {(r["workload"], r["dataflow"]): r for r in user}

    x = np.arange(len(workloads))
    width = 0.26

    # Figure 2A: Cycles (normalized to min per workload) & Overall PE Utilization
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
    for i, df in enumerate(dfs):
        norm_cyc = []
        utils = []
        for w in workloads:
            best = min(float(c_map[(w, d)]["total_cycles"]) for d in dfs)
            norm_cyc.append(float(c_map[(w, df)]["total_cycles"]) / best)
            utils.append(float(c_map[(w, df)]["overall_util_pct"]))
        bars1 = ax1.bar(x + (i - 1) * width, norm_cyc, width, label=df, color=colors[df])
        bars2 = ax2.bar(x + (i - 1) * width, utils, width, label=df, color=colors[df])
        for b, v in zip(bars1, norm_cyc):
            if v > 1.01:
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}x", ha="center", va="bottom", fontsize=7, rotation=90)
        for b, v in zip(bars2, utils):
            ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7, rotation=90)

    ax1.axhline(1.0, color="black", linestyle=":", linewidth=1)
    ax1.set_ylabel("Cycles Relative to Best Dataflow (1.0 = fastest)")
    ax1.set_title("(a) Execution Cycles Relative to Fastest Dataflow (Fixed $32\\times 32$ Array, CALC BW)")
    ax1.set_ylim(0, max(3.6, ax1.get_ylim()[1] * 1.15))
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend()

    ax2.set_ylabel("Overall PE Utilization (%)")
    ax2.set_title("(b) Overall PE Utilization (%) Across Matrix Shapes")
    ax2.set_ylim(0, 112)
    ax2.set_xticks(x)
    ax2.set_xticklabels([short_labels.get(w, w) for w in workloads], fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend()

    fig.suptitle("Compulsory Part 2: Fixed $32\\times 32$ Systolic Array Performance & Utilization", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "part2_cycles_and_utilization.png", dpi=300)
    plt.close(fig)

    # Figure 2B: Stacked SRAM & DRAM Accesses
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10), sharex=True)
    for ax, prefix, title in [
        (ax1, "sram", "(a) On-Chip SRAM Accesses Breakdown (IFMAP Reads / Filter Reads / OFMAP Writes)"),
        (ax2, "dram", "(b) Off-Chip DRAM Accesses Breakdown (IFMAP Reads / Filter Reads / OFMAP Writes)"),
    ]:
        for i, df in enumerate(dfs):
            ifm = np.array([float(c_map[(w, df)][f"{prefix}_ifmap_reads"]) for w in workloads])
            flt = np.array([float(c_map[(w, df)][f"{prefix}_filter_reads"]) for w in workloads])
            ofm = np.array([float(c_map[(w, df)][f"{prefix}_ofmap_writes"]) for w in workloads])
            pos = x + (i - 1) * width
            lbl_i = "IFMAP" if i == 0 else None
            lbl_f = "Filter" if i == 0 else None
            lbl_o = "OFMAP" if i == 0 else None
            ax.bar(pos, ifm, width, color="#3b82f6", edgecolor="white", linewidth=0.4, label=lbl_i)
            ax.bar(pos, flt, width, bottom=ifm, color="#10b981", edgecolor="white", linewidth=0.4, label=lbl_f)
            ax.bar(pos, ofm, width, bottom=ifm + flt, color="#f97316", edgecolor="white", linewidth=0.4, label=lbl_o)
            for p, tot in zip(pos, ifm + flt + ofm):
                ax.text(p, tot * 1.12, df, ha="center", va="bottom", fontsize=6.5, fontweight="bold")
        ax.set_yscale("log")
        ax.set_ylabel("Words Accessed (log scale)")
        ax.set_title(title)
        ax.set_ylim(top=ax.get_ylim()[1] * 3.0)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="upper left")

    ax2.set_xticks(x)
    ax2.set_xticklabels([short_labels.get(w, w) for w in workloads], fontsize=8.5)
    fig.suptitle("Compulsory Part 2: Memory Traffic Breakdown on Fixed $32\\times 32$ Array (CALC, 128 KiB per SRAM)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "part2_sram_and_dram_traffic.png", dpi=300)
    plt.close(fig)

    # Figure 2C: CALC vs USER BW=16 Slowdown (Compute vs Memory Bound)
    fig, ax = plt.subplots(figsize=(14, 5.5))
    for i, df in enumerate(dfs):
        slowdowns = [
            float(u_map[(w, df)]["total_cycles"]) / float(c_map[(w, df)]["total_cycles"])
            for w in workloads
        ]
        bars = ax.bar(x + (i - 1) * width, slowdowns, width, label=df, color=colors[df])
        for b, v in zip(bars, slowdowns):
            if v > 1.05:
                ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.1f}x", ha="center", va="bottom", fontsize=7.5)
    ax.axhline(1.0, color="black", linestyle=":", linewidth=1)
    ax.set_ylabel("Cycle Slowdown (USER BW=16 / CALC)")
    ax.set_title("Bandwidth Sensitivity on Fixed $32\\times 32$ Array (USER: 16 Words/Cycle per Interface vs CALC)")
    ax.set_xticks(x)
    ax.set_xticklabels([short_labels.get(w, w) for w in workloads], fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "part2_bw_stalls_comparison.png", dpi=300)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    if (OUT_DIR / "part1_summary.csv").exists():
        plot_part1()
        print("Generated part1_raja_energy_and_cycles.png")
    if (OUT_DIR / "part2_summary.csv").exists():
        plot_part2()
        print("Generated part2 figures")


if __name__ == "__main__":
    main()
