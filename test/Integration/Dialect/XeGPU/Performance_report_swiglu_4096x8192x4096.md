# SwiGLU gate Performance study on BMG B580

**Workload:** the gate of a Llama feed-forward network (FFN): two matrix
multiplications (GEMMs) that share an input
(`test/Integration/Dialect/XeGPU/WG/swiglu_4096x8192x4096.mlir`).

```
y = f16( silu(z @ w1) * (z @ w3) )      f16 inputs, f32 accumulation, f16 output
```

### Machine-specific information:
-----------------------------
**Machine:** `BMG B580`, `160` compute units, `18 MiB` L3 cache.

### Workload-specific information:
-----------------------------
**Input:** `z` random in `[-1, 1]`; `w1` and `w3` random in `[-1/32, 1/32]`. Built on
the host and copied to the device.

**Shape:** `z` is `4096 x 4096`, `w1` and `w3` are `4096 x 8192`, `y` is `4096 x 8192`.
One call is two GEMMs, `549.8 GFLOP`.

**Shipped kernel:** one kernel. Each work-group computes one `256 x 128` tile of the
output for BOTH GEMMs, with two f32 accumulators. Per K step it loads the `z` block
once and feeds it to both `dpas`. `1024` work-groups of `512` work-items, launched in
groups of 4 tile rows.

**Correctness:** the test checks 64 rows, 63 apart, against an f32 CPU reference.
The rows land on every subgroup row of a 256-row tile, and every column of each row
is checked. Every checked element must satisfy `|d| <= 1e-4 + 1e-3 * |ref|`, the
bound of `printAllcloseF32`. The worst element uses `0.46` of that bound.

### Measurement:
-----------------------------
- `IMEX_ENABLE_PROFILING=1`, `IMEX_PROFILING_WARMUPS=500`, `IMEX_PROFILING_RUNS=500`,
  `IMEX_ENABLE_CACHE_FLUSHING=1`, large register file (the test's RUN line asks
  for it).
- The cache flush fills a buffer four times the L3 size with zeros and waits for it
  before each timed run (the updated `build_tools/patches/0013`).
- Build: LLVM 34e28ef4, the `main` pin at the time, with that flush.
- Every table row is from one batch, run one job at a time. Each IMEX time is the
  median of 11 interleaved repetitions. The default-register-file row uses 5. Triton
  times are the median of 3 processes (see below). A row with several kernels is the
  sum of their medians.
- No other job ran during any of the 191 IMEX runs.
- The ladder and design rows are variants of the test's kernel, each in a harness
  with the same input ranges and the same kind of check (rows 64 apart). In the same
  batch, the test file itself measured `6.5555 ms` next to
  `6.5562 ms` for the shipped row's harness (median of 5 interleaved
  repetitions each), `0.01%` apart.
- **TFLOPS** is `549.8 GFLOP` divided by the time.

## Summary (optimization ladder)

Each of the first four rows changes one thing from the row above. The last two rows,
in italics, are kernels Xe-Forge wrote, for comparison.

| Configuration | Kernels | Median (ms) | TFLOPS | Speedup vs. baseline |
| --- | ---: | ---: | ---: | ---: |
| Baseline: Lighthouse llama3 lowering, 5 kernels | 5 | 14.4733 | 38.0 | 1.00x |
| One fused kernel: 256x128 tile per GEMM, two f32 accumulators | 1 | 7.6473 | 71.9 | 1.89x |
| + `fastmath` on the epilogue `exp` and divide | 1 | 7.4872 | 73.4 | 1.93x |
| **+ prefetch two K steps ahead (shipped)** | **1** | **6.5559** | **83.9** | **2.21x** |
| *Xe-Forge's kernel (same design, written by Xe-Forge)* | 1 | 6.7832 | 81.0 | 2.13x |
| *Epilogues fused, two GEMM kernels (an earlier Xe-Forge run)* | 3 | 8.0533 | 68.3 | 1.80x |

## Median time comparison

![Median time per configuration](swiglu_4096x8192x4096_median_ms.png)

## Optimization details

- **Baseline** — what Lighthouse's llama3 lowering produces for this computation: a
  matmul, a `silu`, a matmul, a `mul` and an f16 cast, five kernels with f32
  intermediates in memory. Two changes were needed for it to build and run at this
  shape, and the baseline includes both: the matmul accumulator hoisted out of the K
  loop (the llama3 schedule leaves it in memory), and one row per work-group for the
  elementwise kernels (64 rows do not compile at this row width).
- **One fused kernel** — the change that matters: `1.89x`. The two
  GEMMs read the same `z`, so one kernel computes both and keeps both results in
  registers until the epilogue. Each GEMM's tile is halved to `256 x 128` so that the
  two accumulators together use the registers one `256 x 256` accumulator would.
- **`fastmath`** — `2.1%` of the total time. In the shipped
  kernel, precise math is `2.4%` slower than `fastmath`,
  with the same accuracy. The shipped kernel keeps `fastmath` because Xe-Forge's kernel
  and every other design variant below were built with it.
- **Prefetch two K steps ahead** — `12.4%`. Each step prefetches the blocks
  of the step after next, not the next one. See below for why.

## Design choices

Each alternative is measured against the shipped kernel in the same session.

| Choice | Shipped | Alternative tested | Alternative vs. shipped |
| --- | --- | --- | ---: |
| Tile per GEMM | `256x128` (no spill) | `256x256` (spills 6656 bytes per thread) | +158.03% |
| Launch order | groups of 4 tile rows | groups of 2 / 8 | +1.93% / +0.57% |
| Prefetch distance | 2 K steps | 1 K step | +14.21% |
| K loop | all 128 steps, IGC unrolls it | last step peeled (prefetch 1 ahead) | +3.00% |
| | | loop not unrolled (`llvm.loop_annotation`), prefetch 1 / 2 ahead | +0.25% / +0.73% |
| Epilogue math | `fastmath` | precise `exp` and divide | +2.39% |
| Register file | large | default | +755.55% |

- **Tile per GEMM.** Two `256 x 256` accumulators need every register the large
  register file has, before any loads, and the kernel spills.
- **Why prefetch two steps ahead.** IGC unrolls the 128-step K loop (3 times with
  this build). In the unrolled loop, its scheduler issues one prefetch in three after
  the loads it should warm up, so those loads miss. With two steps of distance, every
  prefetch is still issued before its loads. This is an IGC scheduling issue.
- **The other K-loop forms.** Peeling the last step stops the unroll at this K only.
  IGC does not unroll the 127-step loop the peel leaves, but its unroll count changes
  with the trip count and the kernel size: peeling two steps (126) gives 3 times, and
  127 steps without the peeled code give 16 times. The loop annotation
  `llvm.loop_annotation<unroll = #llvm.loop_unroll<disable = true>>` stops the unroll
  for any K, but the unrolled loop with two steps of distance is faster.
- **Past the end of K.** In the last two steps the prefetch points past the matrix.
  The hardware ignores out-of-bounds parts of a 2D block prefetch
  (`SPV_INTEL_2d_block_io`, "Out-of-Bounds Behavior"), so no clamp or peel is needed.

## Comparison with Triton

Existing kernels for the same computation, on the same input distribution, with the
same flush (zero fill, four times the L3, then wait):

- **Intel fused SwiGLU** — `benchmarks/triton_kernels_benchmark/fused_gemm_benchmark.py`
  from Intel's Triton repository: both GEMMs and the epilogue in one Triton kernel,
  autotuned over its 216 settings. All 216 use the default register file and an N
  tile of 32 or 64; its autotuner picks `256x64`. Its bias was removed to match this
  computation. The last row runs the same Triton source at the IMEX tile instead.
- **Inductor** — `torch.compile(..., mode="max-autotune")`. It does NOT generate the
  GEMMs: its autotuner compared 20 Triton GEMM templates with the library call
  `aten.mm` and chose the library, the same `gemm_kernel` that PyTorch eager runs.
  Only the `silu * mul` epilogue is a Triton kernel. Per call: `gemm_kernel` 3.11 ms + `gemm_kernel` 3.10 ms + `triton_poi_fused_mul_silu_0` 0.48 ms.
- **PyTorch eager** — two library GEMMs, a `silu` kernel and a `mul` kernel.

| Kernel | Kernels | No flush (ms) | Cache flushed (ms) | TFLOPS (flushed) | Worst error / bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| **IMEX, shipped** | **1** | **6.6441** | **6.5559** | **83.9** | **0.46** |
| IMEX, Xe-Forge's kernel | 1 | 6.8421 | 6.7832 | 81.0 | 0.46 |
| Triton, Intel fused SwiGLU | 1 | 8.8514 | 8.6505 | 63.6 | 0.44 |
| Triton Inductor | 3 | 6.8617 | 6.7047 | 82.0 | 1.24 |
| *PyTorch eager* | 4 | 7.1466 | 7.0377 | 78.1 | 1.37 |
| Triton, Intel fused SwiGLU at the IMEX tile (`256x128`, large register file) | 1 | - | 6.5286 | 84.2 | 0.44 |

- **Intel's fused kernel at the IMEX tile.** At `256x128` with the large register
  file it does not spill and runs in `6.5286 ms`. This test is `0.4%` slower.
- **The shipped kernel is `2.2%` faster than Inductor with the cache flushed, and
  `3.2%` faster without a flush.** It is `1.32x` faster than Intel's fused
  kernel at its own autotuned setting.
- Inductor beats Intel's kernel at that setting because its library GEMMs are fast:
  `3.11 ms` each, `88` TFLOPS. A `256x64` tile per GEMM holds the fused
  kernel to `63.6` TFLOPS, so two GEMMs plus an epilogue win, even with the f16
  intermediates in memory.
- The `256x128` Triton row has no no-flush run.
- Inductor and eager do not pass this test's bound: their GEMMs return f16, so
  `z @ w1` and `z @ w3` are rounded to f16 before the multiply. Both IMEX kernels and
  Intel's fused kernel keep them in f32.
- Triton times are the torch XPU profiler's device time: median of 500 runs after 500
  warm-ups, median of 3 processes.
- The error column is each harness's own check on 64 rows, 64 apart: an f32 CPU
  reference for IMEX, f64 for Triton and torch. The input is drawn from the same
  ranges; the values differ from run to run.

## Known limits

- Only this shape is measured. The shipped kernel needs `M` divisible by `256 x 4`,
  `N` by `128`, and `K` by `32`.
- The test checks 64 of the 4096 rows, to keep the CPU reference short.
- The best prefetch distance depends on IGC's unrolling of the K loop. A compiler
  change could move it either way.
- Most of the rest of the gap to Triton's kernel at the same tile is the order of the
  `dpas` ops: Triton issues consecutive `dpas` on the same B block, and XeGPU's unroll
  changes the B block every time. A change to XeGPU's `dpas` unroll order is in
  progress ([llvm/llvm-project#235095](https://github.com/llvm/llvm-project/pull/235095)).

## Key observations

- **One change gives most of the speedup:** computing both GEMMs in one kernel, with
  tiles halved so both accumulators fit.
- **Close to the best Triton kernel.** Against Intel's fused Triton kernel at the
  same tile and register file, this test is `0.4%` slower. Against what Triton gives by
  default, the test is `2.2%` faster than Inductor with the cache flushed and `3.2%` faster
  without (Inductor fails the accuracy bound), and `1.32x` faster than Intel's kernel
  at its own setting.
- **Xe-Forge reached the same design** from the Lighthouse baseline, with the help of
  a knowledge-base entry on fusing two GEMMs that share an input. It found the peel
  without one (an earlier form of this test). Its kernel is `3.5%` slower
  than this test's.

## How to reproduce

```bash
# Correctness
llvm-lit -v test/Integration/Dialect/XeGPU/WG/swiglu_4096x8192x4096.mlir

# Timing, with the settings above
export IMEX_ENABLE_PROFILING=1
export IMEX_PROFILING_WARMUPS=500
export IMEX_PROFILING_RUNS=500
export IMEX_ENABLE_CACHE_FLUSHING=1
imex-opt test/Integration/Dialect/XeGPU/WG/swiglu_4096x8192x4096.mlir \
    --gpu-lower-to-xevm-pipeline="xegpu-op-level=workgroup igc-cmd-options=-ze-opt-large-register-file" \
  | mlir-runner --shared-libs=$MLIR_LEVELZERO_RUNTIME \
                --shared-libs=$MLIR_RUNNER_UTILS \
                --shared-libs=$MLIR_C_RUNNER_UTILS \
                --shared-libs=$IMEX_RUNNER_UTILS \
                --entry-point-result=void
```
