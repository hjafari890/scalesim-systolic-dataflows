# Systolic-array dataflows in SCALE-Sim

## 1. Reproducing Raja (2024)

We evaluated all eight combinations of 5 and 500 with weight-stationary (WS), input-stationary (IS), and output-stationary (OS) dataflows. The table compares the lowest bars visible in Raja’s Figure 6 with two estimates of PE energy. Both use 2.17 mW per PE at 700 MHz. The first uses cycles from Equation 2 and geometry from Table I. The second uses SCALE-Sim 2.0.2 cycles on an array sized for one stationary tile. Memory energy is excluded. [Paper, pp. 3–4](https://arxiv.org/pdf/2410.22595#page=3) · [All 24 results](outputs/part1_summary.csv)

| Paper shape (M×N×P) | Fig. 6 minimum, by eye | Equations 1–3, minimum (µJ) | Matched SCALE-Sim, minimum (µJ) |
|---|---|---|---|
| 5×5×5 | All | All · 0.001395 | OS · 0.000930 |
| 5×5×500 | WS | WS · 0.039758 | WS · 0.039680 |
| 5×500×5 | OS | OS · 0.039758 | OS · 0.039293 |
| 5×500×500 | WS / OS | WS / OS · 7.812 | OS · 7.7655 |
| 500×5×5 | IS | IS · 0.039758 | IS · 0.039680 |
| 500×5×500 | WS / IS | IS · 7.812 | WS / IS · 7.80425 |
| 500×500×5 | OS | IS / OS · 11.64825 | OS · 7.7655 |
| 500×500×500 | All | All · 1548.45 | OS · 1160.175 |

With one long dimension, all three comparisons favor keeping the smaller pair stationary. On 5×5×500, OS finishes five cycles before WS but powers 2,500 PEs against 25 for WS. Figure 6 also puts IS near 4,000 nJ and OS near 8,000 nJ there, although the printed equations give both 3,975.75 nJ. The two differing ties above are consistent with a change in row orientation because Equation 2 counts the row dimension twice. The paper gives no raw values or simulator configuration to confirm that explanation.

SCALE-Sim computes the transpose of Raja’s product, IᵀWᵀ. In paper coordinates, its physical rows and columns are (N,M) for WS, (N,P) for IS, and (P,M) for OS. Compared with Table I, WS and OS exchange axes. In our single-tile, zero-stall runs, WS and IS report 2H+W+T−3 cycles for height H, width W, and stream length T. OS has no stationary-operand preload and reports H+W+T−3. At 500³ this gives 1,997 cycles for WS/IS and 1,497 for OS, against 1,998 from Equation 2. The 100 MiB buffers per operand and CALC bandwidth are our choices. A separate 32×32 sweep shows the effect of fixing the PE count. [Fixed-array results](outputs/part1_fixed32_contrast.csv)

![Paper-equation and simulated PE energy, matched cycles, and fixed-array cycles](outputs/figures/part1_raja_energy_and_cycles.png)

## 2. Fixed 32×32 array

All flows use 1,024 PEs and three 128 KiB double-buffered SRAMs. CALC estimates bandwidth. USER supplies 16 words/cycle to each of the input, filter, and output interfaces. The table gives the fastest flow and its reported cycles. The CSV includes all four metrics for each of the 54 runs. [Full results](outputs/part2_summary.csv)

| Workload (M×K×N) | CALC | USER |
|---|---:|---:|
| Square 256×256×256 | OS · 20,351 | OS · 20,351 |
| Square 512×512×512 | OS · 146,943 | WS / IS · 1,047,107 |
| Tall 4096×64×64 | WS · 16,759 | WS · 63,546 |
| Tall 2048×256×16 | WS · 17,135 | WS · 260,200 |
| Wide 64×64×4096 | IS · 16,759 | IS · 63,546 |
| Wide 16×256×2048 | IS · 17,135 | IS · 260,200 |
| Deep reduction 64×4096×64 | OS · 16,631 | OS · 63,546 |
| Scaled SmolLM2 prefill 128×512×512 | OS · 36,735 | WS · 91,826 |
| Scaled SmolLM2 decode 1×1024×1024 | OS · 34,751 | OS · 1,046,882 |

Square-256 and the three shapes with a dimension of 4,096 each require 16,777,216 MACs. For tall, wide, and deep products, respectively, WS reuses weights, IS reuses inputs, and OS retains partial sums. Each winner maps a 64×64 operand in four full tiles and streams 4,096 steps per tile. This spreads pipeline overhead over a long stream and gives 97.8–98.5% overall utilization in CALC. In single-token decode, OS fills only one of 32 rows and reaches 2.95%.

The bandwidth limit changes the square-512 winner to WS/IS. On prefill, OS records 5.77M filter DRAM reads and 327,146 stall cycles against 1.31M and 34,995 for WS. This supports repeated filter refills as an explanation for the 3.96× cycle difference. The experiment uses one buffer capacity, so it cannot isolate capacity as the cause.

**Metric definitions.** Total Cycles ends at the last compute-side output request and excludes the final DRAM drain. Overall PE utilization is 100 × useful MACs / (1,024 × Total Cycles). At each memory level, accesses sum input reads, filter reads, and output writes in simulator words (one byte in v2.0.2). Compare DRAM counts within a bandwidth mode. The OS SRAM-write counter includes padded tile height plus width per tile. For deep reduction it reports 4,352 writes for 4,096 output elements, against 524,288 writes for WS or IS.

[Cycles and utilization](outputs/figures/part2_cycles_and_utilization.png) · [CALC memory traffic](outputs/figures/part2_sram_and_dram_traffic.png) · [Bandwidth sensitivity](outputs/figures/part2_bw_stalls_comparison.png)

## Reproduction

The CSVs and raw reports in `outputs/` can be inspected directly. To rebuild the figures from the saved CSVs, install the dependencies and run the plot script.

```sh
python -m pip install scalesim==2.0.2 matplotlib
python scripts/plot_scalesim_results.py
```

For new simulations, run `python scripts/part1_raja_reproduction.py` and `python scripts/part2_fixed_array_dse.py`, then rebuild the figures. Part 1 replaces its reports. Part 2 reuses runs with all three report files present. Move `outputs/part2_raw/` aside before running Part 2 for a clean reproduction, including after changing a configuration or topology.

[Selectable part: QuaRot reproduction](https://github.com/Azimi2kht/QuaRot-Reproduction/tree/feat/gptq2d-extension)
