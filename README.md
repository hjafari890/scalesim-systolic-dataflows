# SCALE-Sim Systolic Array Dataflows (WS, IS, OS)

Compulsory project for *Efficient AI Computation on Modern Hardware*. Using **SCALE-Sim v2.0.2**, this repo reproduces Tejas Raja's 2024 systolic-array paper (`arXiv:2410.22595`) across Weight-, Input-, and Output-Stationary (WS, IS, OS) dataflows, then evaluates a fixed `32×32` array across diverse matrix shapes and DRAM bandwidth limits.

*(Companion selectable-part repo: [`Azimi2kht/QuaRot-Reproduction` (`feat/gptq2d-extension`)](https://github.com/Azimi2kht/QuaRot-Reproduction/tree/feat/gptq2d-extension).)*

---

## Part 1: Reproducing Raja (2024)

Raja's paper computes $W_{M_R \times N_R} \cdot I_{N_R \times P_R} = O_{M_R \times P_R}$ and resizes the physical array $(S_R, S_C)$ to match each stationary matrix across the eight corner shapes $(M_R, N_R, P_R) \in \{5, 500\}^3$. Since SCALE-Sim GEMM mode computes $\mathrm{IFMAP}_{M_S \times K_S} \times \mathrm{Filter}_{K_S \times N_S} = \mathrm{OFMAP}_{M_S \times N_S}$, `scripts/part1_raja_reproduction.py` uses the exact bijection $(M_S, K_S, N_S) = (P_R, N_R, M_R)$ so every operand matrix keeps the same dimensions.

**What happened:** We recover Raja's main trend—mapping the two smallest dimensions to the array cuts analytical energy by **100x–149x** (e.g., `0.040 uJ` vs. `3.98 uJ` on `5x5x500`, and `7.81 uJ` vs. `1164.8 uJ` on `5x500x500` and `500x5x500`). Exact cycle counts differ from Raja's equations for four reasons:
1. **OS has no preload phase:** Raja charges $2S_R + S_C + T - 2$ to all dataflows, whereas OS streams both operands simultaneously in $S_R + S_C + T - 3$ cycles (`1,497` vs. `1,998` on `500^3`, `-501` cycles).
2. **WS axis convention:** SCALE-Sim maps reduction depth $K_S$ to rows (`ArrayHeight`) and output channels $N_S$ to columns (`ArrayWidth`), reversing Raja's WS dimensions whenever $M_R \neq N_R$ (`+494` / `-496` cycle shifts).
3. **Off-by-1 wavefront fencepost:** SCALE-Sim uses `-3` instead of `-2` (`-1` cycle in IS and symmetric WS).
4. **Fixed vs. resizable hardware:** Raja scales silicon up to `500×500` (250,000 PEs), charges full-array power even at `0.33%` utilization, and skips memory energy. On a fixed `32×32` array, Raja's energy ties (`5x5x5`, `5x500x500`, `500x500x5`, `500x500x500`) resolve in favor of **OS** (`66`, `8,991`, `8,991`, and `143,871` cycles), while `500x5x500` is a **WS / IS tie** at `9,503` cycles vs. `17,151` OS cycles.

![Part 1 Raja reproduction and fixed 32x32 contrast](outputs/figures/part1_raja_energy_and_cycles.png)

---

## Part 2: Fixed `32×32` Array Exploration

We fixed one systolic array (`32×32`, 1,024 PEs, `128 kB` IFMAP / Filter / OFMAP double-buffered SRAMs) and swept square, tall/skinny, short/wide, deep-reduction, and downscaled `SmolLM2-1.7B` `q_proj` shapes (`2048` hidden dim scaled to `1:2 M, 1:4 K/N` prefill and `1:2 K/N` decode) under ideal (`CALC`) and capped (`USER BW=16` words/cycle) DRAM bandwidth.

| Workload $(M \times K \times N)$ | Shape | Winner (`CALC`) | Cycles (`CALC`) | Util (`CALC`) | Winner (`USER BW=16`) | Cycles (`BW=16`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `square_256` `(256×256×256)` | Approx. Square | **OS** | 20,351 | 80.51% | **OS** | 20,351 |
| `tall_skinny_M` `(4096×64×64)` | Tall / Skinny | **WS** | 16,759 | 97.76% | **WS** | 63,546 |
| `short_wide_N` `(64×64×4096)` | Short / Wide | **IS** | 16,759 | 97.76% | **IS** | 63,546 |
| `deep_reduction_K` `(64×4096×64)` | Deep Reduction $K$ | **OS** | 16,631 | 98.51% | **OS** | 63,546 |
| `smollm2_qproj_prefill_scaled` `(128×512×512)` | Scaled LLM Prefill (`1:2 M, 1:4 K/N`) | **OS** | 36,735 | 89.20% | **WS** (`3.96x` vs. OS) | 91,826 |
| `smollm2_qproj_decode` `(1×1024×1024)` | Scaled LLM Decode (`M=1, 1:2 K/N`) | **OS** | 34,751 | 2.95% | **OS / IS** (~tie) | 1,046,882 |

**Main takeaways:**
- **Operand protection (9/9 workloads via `<=`):** WS always minimizes Filter SRAM reads, IS always minimizes IFMAP SRAM reads (`IS` ties `WS` and `OS` on `tall_narrow_N`), and OS always minimizes OFMAP SRAM writes.
- **Shape decides the `CALC` winner:** Pinning the two smallest dimensions in PEs and streaming the longest axis yields 97.8%–98.5% utilization (**WS** for large $M$, **IS** for large $N$, **OS** for deep $K$, where OS cuts OFMAP SRAM writes by **120x** vs. WS/IS).
- **Bandwidth flips rankings & starves decode:** Under `BW=16`, single-token decode (`M=1`) drops below **0.1%** PE utilization (`19.6x–30.1x` slowdown, with **OS** `1,046,882` and **IS** `1,046,914` effectively tied). On `128×512×512` scaled prefill, double-buffered `128 kB` SRAM spills make **WS 3.96x faster than OS** (`91,826` vs. `363,881` cycles) because OS issues `4.4x` more Filter DRAM reads than WS (`5.77M` vs. `1.31M` words under `USER BW=16`). (DRAM counts are compared strictly within `USER` mode because `CALC` and `USER` use different DRAM accounting in SCALE-Sim v2.0.2.)

![Part 2 cycles and PE utilization](outputs/figures/part2_cycles_and_utilization.png)
![Part 2 SRAM and DRAM traffic](outputs/figures/part2_sram_and_dram_traffic.png)
![Part 2 bandwidth stall sensitivity](outputs/figures/part2_bw_stalls_comparison.png)

---

## How to run

```bash
pip install scalesim matplotlib

python scripts/part1_raja_reproduction.py
python scripts/part2_fixed_array_dse.py
python scripts/plot_scalesim_results.py
```

### Repository layout

- `scripts/` — runnable experiment and plotting scripts (`part1_raja_reproduction.py`, `part2_fixed_array_dse.py`, `plot_scalesim_results.py`)
- `configs/` & `topologies/` — generated SCALE-Sim v2.0.2 hardware configs and GEMM CSV topologies
- `outputs/` — summary CSVs (`part1_summary.csv`, `part1_fixed32_contrast.csv`, `part2_summary.csv`), audits (`part1_discrepancy_audit.json`, `part2_invariants.json`), raw logs, and plots in `outputs/figures/`
