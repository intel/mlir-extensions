# RMS Norm Performance study on BMG B580

**Workload:** row-wise RMS norm over a `4096x4096` f32 matrix
(`test/Integration/Dialect/XeGPU/WG/rms_norm_4096x4096.mlir`).

```
out[i, j] = x[i, j] * rsqrt(mean_j x[i, j]^2 + eps) * w[j]
```

### Machine-specific information:
-----------------------------
**Machine:** `BMG B580`, `160` compute units, `18 MiB` L3 cache, `456 GB/s` DRAM spec peak.

### Workload-specific information:
-----------------------------
**Input:** random numbers in `[-1, 1]`, then each row is scaled by
`0.25 + (row mod 1024) / 512`, so every row has its own RMS (from `0.14` to `1.3`).
The weight is random in `[0.5, 1.5]`.

**Shape:** `4096 x 4096` f32 (64 MiB in, 64 MiB out, plus 16 KiB of weight)

**Decomposition:** one row per work-group, walked in `1x1024` chunks (4 iterations)

**Work-group size:** `512` work-items (32 subgroups). **Grid:** `4096` work-groups.

**Correctness:** max absolute error against an f64 CPU reference, bound `1e-4`. The
shipped kernel's error is `4.8e-7`.

### Measurement:
-----------------------------
- `IMEX_ENABLE_PROFILING=1`, `IMEX_PROFILING_WARMUPS=500`, `IMEX_PROFILING_RUNS=500`,
  `IMEX_ENABLE_CACHE_FLUSHING=1`, default GRF.
- The cache flush fills a buffer four times the L3 size with zeros and waits for it before each
  timed run (the updated `build_tools/patches/0013`). Flushed times are lower than
  back-to-back times here: the data is much larger than the L3, so there is no warm cache
  to lose, and a back-to-back run starts with the previous run's output still dirty in
  the cache.
- Each time is the median of 11 interleaved repetitions. All rows come from one batch,
  so they can be compared directly.
- **Effective GB/s** is `134217728 Byte` (one read and one write of the matrix) divided
  by the time.

## Summary (optimization ladder)

Each row changes one thing from the row above. The last row is a pure copy of the same
data in the same harness, for reference.

| Configuration | Median (ms) | Effective GB/s | Speedup vs. baseline |
| --- | ---: | ---: | ---: |
| Baseline: 64 rows/WG, 16-wide column tiles | 0.621816 | 215.8 | 1.00x |
| One row per WG, whole row in registers | 0.311376 | 431.0 | 2.00x |
| + `fastmath` (`native_rsqrt`) | 0.311376 | 431.0 | 2.00x |
| + L1 bypass on the input, weight cached | 0.311168 | 431.3 | 2.00x |
| **Row 4 + reduction-dim loop, `1x1024` chunks (shipped)** | **0.315640** | **425.2** | **1.97x** |
| *Reference: pure copy of the same data* | 0.312104 | 430.0 | 1.99x |

## Median time comparison

![Median kernel time per configuration](rms_norm_4096x4096_median_ms.png)

## Optimization details

- **Baseline** — the kernel the upstream Lighthouse `reduction_schedule` produces for RMS
  norm, with its default parameters. Lighthouse has no stand-alone RMS norm example, so
  the kernel comes from a copy of `examples/xegpu/layer_norm.py` with the mean removed.
  Its payload is the same two `linalg.generic` ops as the RMS norm in
  `examples/xegpu/llama3_payload.py`. The `gpu.module` is dumped at the `xegpu-wg` stage
  of Lighthouse `5e666df` and used unchanged; Lighthouse `4c48432` gives the same
  kernel. It has 64 rows per work-group in 16-wide column tiles (`sg_layout = [8, 1]`,
  `sg_data = [8, 16]`), 128 work-items, a sum-of-squares loop and then a second loop
  that re-reads the tile and normalizes.
- **One row per work-group** — the change that matters: `2.00x`.
  Each work-group loads one row as a `1x4096` tile (`sg_layout = [1, 32]`,
  `sg_data = [1, 128]`), and the grid grows from 64 to 4096 work-groups.
- **`fastmath`, cache hints** — each moves the time by `0.07%` or less. Both are
  kept; they cost nothing measurable.
- **Shipped** — walks the row in `1x1024` chunks. Pass 1 keeps a chunk-sized
  element-wise sum of squares and reduces it once, after its loop. Pass 2 re-reads the
  row, scales it and stores it.

## Design choices

Each alternative is measured against the shipped kernel in the same batch.

| Choice | Shipped | Alternative tested | Alternative vs. shipped |
| --- | --- | --- | ---: |
| Chunk size | `1024` | `2048` / `512` | -0.43% / +1.38% |
| Work-group size | `512` | `256` | -0.33% |
| Loop or whole row | loop | whole row, 512 work-items | -1.42% |
| Register file | default | large | +7.03% |
| Where the reduction runs | after the loop | inside the loop | +4.35% |

- **Chunk size.** `2048` is `0.43%` faster. The test keeps `1024`
  to match the softmax test.
- **Loop or whole row.** The whole row is `1.4%` faster. The test
  keeps the loop because its live vector size does not grow with the row length, so the
  same kernel shape works for rows that do not fit in registers.
- **Reduction inside the loop.** It passed in all 11 runs here, but the same form gives
  wrong results in the layer norm test, and it is slower. The kernel keeps the reduction
  after the loop.

## Comparison with Triton

Existing Triton kernels for this operation, on the same input. The IMEX row is from the
same session as the Triton runs:

- **Inductor** — `torch.compile(..., mode="max-autotune")`, the path Intel's Triton repository benchmarks.
  Inductor emits one fused Triton kernel.
- **Liger-Kernel** — version `0.8.4`, a hand-written Triton kernel library with XPU settings of its own.

| Kernel | No flush (ms) | Cache flushed (ms) |
| --- | ---: | ---: |
| **IMEX, this test** | **0.335608** | **0.315640** |
| Triton, Inductor | 0.337604 | 0.313229 |
| Triton, Liger-Kernel | 0.339270 | 0.316354 |
| *PyTorch eager `F.rms_norm` (6 kernels)* | 1.191664 | 1.167914 |

- **The kernels are within `1.1%` of each other.**
  Without a flush, the IMEX kernel is the fastest, by `0.6%` or more.
  With the cache flushed, Inductor is the fastest, `0.8%` ahead of IMEX.
  Which kernel is fastest changes with the cache state, so neither side is clearly ahead.
- "Same input" means the same values written the same way. The input is built on the
  host with this test's generator and copied to the device, as the test does. That
  matters on this GPU: the same layer norm values stream 17% faster when a host-to-device
  copy wrote them than when GPU kernels did.
- "Cache flushed" is the same flush on both sides: write zeros over a buffer four times
  the L3 size, and wait for it before the timed launch (torch's usual `zero_()`).
- Triton times are the torch XPU profiler's device time: median of 500 runs after 500
  warm-ups, median of 3 processes. All kernels match the f64 reference to `5e-7`.

## Known limits

- A loop that runs only once (chunk = `4096`) fails `xegpu-propagate-layout`.
- Only shapes that divide evenly into the chunk are tested.

## Key observations

- **One change gives the whole speedup:** one row per work-group. `fastmath` and the
  cache hints have no measurable effect.
- **The kernel runs close to copy speed.** It is
  `1.1%` slower than a pure copy of the same data in the same harness.
- **On par with Triton.** On the same input it is within `0.8%` of the fastest
  existing Triton kernel. Which one is ahead depends on the cache state.
- **Default GRF is the right choice.** The large register file is
  `7.0%` slower.
- **Bandwidth depends on the input values,** because the GPU compresses memory. Do not
  compare GB/s across tests that use different inputs.

## How to reproduce

```bash
# Correctness
llvm-lit -v test/Integration/Dialect/XeGPU/WG/rms_norm_4096x4096.mlir

# Timing, with the settings above
export IMEX_ENABLE_PROFILING=1
export IMEX_PROFILING_WARMUPS=500
export IMEX_PROFILING_RUNS=500
export IMEX_ENABLE_CACHE_FLUSHING=1
imex-opt test/Integration/Dialect/XeGPU/WG/rms_norm_4096x4096.mlir \
    --gpu-lower-to-xevm-pipeline="xegpu-op-level=workgroup" \
  | mlir-runner --shared-libs=$MLIR_LEVELZERO_RUNTIME \
                --shared-libs=$MLIR_RUNNER_UTILS \
                --shared-libs=$MLIR_C_RUNNER_UTILS \
                --shared-libs=$IMEX_RUNNER_UTILS \
                --entry-point-result=void
```
