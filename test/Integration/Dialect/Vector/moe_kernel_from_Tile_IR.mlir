// RUN: imex-opt %s --gpu-lower-to-xevm-pipeline="xegpu-op-level=workgroup enable-vector-to-xegpu=true igc-cmd-options=-ze-opt-large-register-file" \
// RUN: | mlir-runner \
// RUN:   --shared-libs=%mlir_levelzero_runtime \
// RUN:   --shared-libs=%mlir_runner_utils \
// RUN:   --shared-libs=%mlir_c_runner_utils \
// RUN:   --shared-libs=%irunner_utils \
// RUN:   --entry-point-result=void \
// RUN: | FileCheck %s

//
// Fused MoE (mixture-of-experts) grouped GEMM, first kernel of the Tile-IR MoE
// example, written in the vector dialect and lowered to XeVM through the
// workgroup pipeline.
//
// Problem shape (chosen so the kernel's index math has no partial blocks):
//   M      (num_tokens)   = 64
//   top_k                 = 2     -> 128 valid (token, slot) pairs
//   E      (num_experts)  = 2
//   N                     = 256
//   K                     = 128
//   EM     (padded rows)  = 256   -> sorted_token_ids length
//   BLOCK_M = BLOCK_N = 128, BLOCK_K = 64, GROUP_SIZE_M = 8
//
// The front end dropped the `positive_inf` rounding on the three `arith.divsi`
// ops that compute cdiv(EM, BLOCK_M), cdiv(N, BLOCK_N) and cdiv(K, BLOCK_K),
// so all three divisions are picked to be exact here; otherwise the kernel
// would silently drop the tail blocks.
//
// Grid mapping (single flat dimension, as in the Triton original):
//   num_pid_m = EM / 128 = 2, num_pid_n = N / 128 = 2
//   blocks_x  = num_pid_m * num_pid_n = 4
//   pid -> (pid_m, pid_n) via the GROUP_SIZE_M = 8 swizzle, which for this
//          shape degenerates to pid_m = pid % 2, pid_n = pid / 2
//   block dims -> match known_block_size = [512, 1, 1]
//
// Routing used by the host: expert 0 takes slot 0 of every token, expert 1
// takes slot 1, so the flattened (token, slot) id is 2*t for expert 0 and
// 2*t+1 for expert 1. Each expert block therefore has 64 valid rows followed
// by 64 padding rows carrying the sentinel id 128 (== M * top_k), which the
// kernel's `offs_token / top_k <u M` mask drops on the gather and the scatter.
// Every one of the 128 output rows is written exactly once.
//
// Q/K-style random fill would not survive the bf16 round-trip at the runner's
// rtol=1e-3: a single bf16 ULP is ~8e-3 relative. Instead A and B are filled
// with random *integers* in {-1, 0, 1}, so every partial product is in
// {-1, 0, 1} and every accumulated dot product is an integer of magnitude
// <= K = 128 -- exactly representable in both f32 and bf16. The comparison is
// then bit-exact regardless of the DPAS accumulation order.

#map = affine_map<(d0, d1, d2) -> (d0, d2, d1)>
#map1 = affine_map<(d0, d1, d2) -> (d0, d2)>
#map2 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map3 = affine_map<(d0, d1, d2) -> (d0, d1)>
module @moe attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @fused_moe_kernel(%arg0: memref<?xbf16, strided<[1], offset: ?>>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: memref<?x?x?xbf16, strided<[?, ?, 1], offset: ?>>, %arg5: memref<?xbf16, strided<[1], offset: ?>>, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: memref<?xi32, strided<[1], offset: ?>>, %arg10: memref<?xi32, strided<[1], offset: ?>>, %arg11: i32) kernel attributes {known_block_size = array<i32: 512, 1, 1>, "tir-dropped-optimization-hints" = {default = {}}} {
      %cst = arith.constant dense<0.000000e+00> : vector<8192xbf16>
      %c64 = arith.constant 64 : index
      %cst_0 = arith.constant 0.000000e+00 : bf16
      %c2 = arith.constant 2 : index
      %cst_1 = arith.constant dense<0.000000e+00> : vector<128x128xf32>
      %0 = ub.poison : i32
      %c128 = arith.constant 128 : index
      %c0_i32 = arith.constant 0 : i32
      %c1 = arith.constant 1 : index
      %c0 = arith.constant 0 : index
      %c128_i32 = arith.constant 128 : i32
      %c64_i32 = arith.constant 64 : i32
      %c8_i32 = arith.constant 8 : i32
      %block_id_x = gpu.block_id x
      %1 = arith.index_cast %block_id_x : index to i32
      %dim = memref.dim %arg9, %c0 : memref<?xi32, strided<[1], offset: ?>>
      %2 = arith.index_cast %dim : index to i32
      %3 = arith.divsi %2, %c128_i32 {"tir-dropped-rounding" = "positive_inf"} : i32
      %dim_2 = memref.dim %arg4, %c1 : memref<?x?x?xbf16, strided<[?, ?, 1], offset: ?>>
      %4 = arith.index_cast %dim_2 : index to i32
      %5 = arith.divsi %4, %c128_i32 {"tir-dropped-rounding" = "positive_inf"} : i32
      %6 = arith.muli %5, %c8_i32 : i32
      %7 = arith.divsi %1, %6 {"tir-dropped-rounding" = "negative_inf"} : i32
      %8 = arith.muli %7, %c8_i32 : i32
      %9 = arith.subi %3, %8 : i32
      %10 = arith.minsi %9, %c8_i32 : i32
      %11 = arith.remsi %1, %10 : i32
      %12 = arith.cmpi slt, %11, %c0_i32 : i32
      %13 = arith.cmpi slt, %10, %c0_i32 : i32
      %14 = arith.xori %12, %13 : i1
      %15 = arith.cmpi ne, %11, %c0_i32 : i32
      %16 = arith.andi %14, %15 : i1
      %17 = arith.addi %11, %10 : i32
      %18 = arith.select %16, %17, %11 : i32
      %19 = arith.addi %8, %18 : i32
      %20 = arith.remsi %1, %6 : i32
      %21 = arith.cmpi slt, %20, %c0_i32 : i32
      %22 = arith.cmpi slt, %6, %c0_i32 : i32
      %23 = arith.xori %21, %22 : i1
      %24 = arith.cmpi ne, %20, %c0_i32 : i32
      %25 = arith.andi %23, %24 : i1
      %26 = arith.addi %20, %6 : i32
      %27 = arith.select %25, %26, %20 : i32
      %28 = arith.divsi %27, %10 {"tir-dropped-rounding" = "negative_inf"} : i32
      %29 = arith.index_cast %19 : i32 to index
      %30 = arith.muli %29, %c128 overflow<nsw> : index
      %31 = vector.transfer_read %arg9[%30], %c0_i32 : memref<?xi32, strided<[1], offset: ?>>, vector<128xi32>
      %32 = vector.broadcast %arg11 : i32 to vector<128xi32>
      %33 = arith.divsi %31, %32 {"tir-dropped-rounding" = "negative_inf"} : vector<128xi32>
      %34 = vector.transfer_read %arg10[%29], %0 : memref<?xi32, strided<[1], offset: ?>>, vector<1xi32>
      %35 = vector.extract %34[0] : i32 from vector<1xi32>
      %dim_3 = memref.dim %arg4, %c2 : memref<?x?x?xbf16, strided<[?, ?, 1], offset: ?>>
      %36 = arith.index_cast %dim_3 : index to i32
      %37 = arith.divsi %36, %c64_i32 {"tir-dropped-rounding" = "positive_inf"} : i32
      %38 = vector.step : vector<64xindex>
      %39 = arith.index_castui %38 : vector<64xindex> to vector<64xi32>
      %40 = vector.shape_cast %33 : vector<128xi32> to vector<128x1xi32>
      %41 = arith.extsi %40 : vector<128x1xi32> to vector<128x1xi64>
      %42 = vector.broadcast %41 : vector<128x1xi64> to vector<128x64xi64>
      %43 = arith.extsi %arg1 : i32 to i64
      %44 = vector.broadcast %43 : i64 to vector<128x64xi64>
      %45 = arith.cmpi ult, %42, %44 : vector<128x64xi64>
      %46 = arith.extsi %arg3 : i32 to i64
      %47 = vector.broadcast %46 : i64 to vector<128x64xi64>
      %48 = arith.muli %42, %47 : vector<128x64xi64>
      %49 = arith.extsi %arg2 : i32 to i64
      %50 = vector.broadcast %49 : i64 to vector<128x64xi64>
      %51 = arith.index_cast %37 : i32 to index
      %52 = arith.muli %51, %c64 : index
      %53 = arith.index_cast %35 : i32 to index
      %54 = arith.index_cast %28 : i32 to index
      %55 = arith.muli %54, %c128 overflow<nsw> : index
      %56 = scf.for %arg12 = %c0 to %52 step %c64 iter_args(%arg13 = %cst_1) -> (vector<128x128xf32>) {
        %84 = arith.divui %arg12, %c64 : index
        %85 = arith.index_cast %84 : index to i32
        %86 = arith.muli %85, %c64_i32 : i32
        %87 = vector.broadcast %86 : i32 to vector<64xi32>
        %88 = arith.addi %87, %39 : vector<64xi32>
        %89 = vector.shape_cast %88 : vector<64xi32> to vector<1x64xi32>
        %90 = arith.extsi %89 : vector<1x64xi32> to vector<1x64xi64>
        %91 = vector.broadcast %90 : vector<1x64xi64> to vector<128x64xi64>
        %92 = arith.cmpi ult, %91, %50 : vector<128x64xi64>
        %93 = arith.andi %45, %92 : vector<128x64xi1>
        %94 = arith.addi %48, %91 : vector<128x64xi64>
        %95 = arith.index_cast %94 : vector<128x64xi64> to vector<128x64xindex>
        %96 = vector.shape_cast %95 : vector<128x64xindex> to vector<8192xindex>
        %97 = vector.shape_cast %93 : vector<128x64xi1> to vector<8192xi1>
        %98 = vector.gather %arg0[%c0] [%96], %97, %cst : memref<?xbf16, strided<[1], offset: ?>>, vector<8192xindex>, vector<8192xi1>, vector<8192xbf16> into vector<8192xbf16>
        %99 = vector.shape_cast %98 : vector<8192xbf16> to vector<128x64xbf16>
        %100 = vector.transfer_read %arg4[%53, %55, %arg12], %cst_0 {permutation_map = #map} : memref<?x?x?xbf16, strided<[?, ?, 1], offset: ?>>, vector<1x64x128xbf16>
        %101 = vector.shape_cast %100 : vector<1x64x128xbf16> to vector<64x128xbf16>
        %102 = vector.contract {indexing_maps = [#map1, #map2, #map3], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %99, %101, %arg13 : vector<128x64xbf16>, vector<64x128xbf16> into vector<128x128xf32>
        scf.yield %102 : vector<128x128xf32>
      }
      %57 = arith.muli %28, %c128_i32 : i32
      %58 = vector.step : vector<128xindex>
      %59 = arith.index_castui %58 : vector<128xindex> to vector<128xi32>
      %60 = vector.broadcast %57 : i32 to vector<128xi32>
      %61 = arith.addi %60, %59 : vector<128xi32>
      %62 = arith.truncf %56 {"tir-dropped-rounding" = "nearest_even"} : vector<128x128xf32> to vector<128x128xbf16>
      %63 = vector.shape_cast %31 : vector<128xi32> to vector<128x1xi32>
      %64 = vector.shape_cast %61 : vector<128xi32> to vector<1x128xi32>
      %65 = arith.extsi %63 : vector<128x1xi32> to vector<128x1xi64>
      %66 = vector.broadcast %65 : vector<128x1xi64> to vector<128x128xi64>
      %67 = arith.extsi %arg6 : i32 to i64
      %68 = vector.broadcast %67 : i64 to vector<128x128xi64>
      %69 = arith.cmpi ult, %66, %68 : vector<128x128xi64>
      %70 = arith.extsi %arg8 : i32 to i64
      %71 = vector.broadcast %70 : i64 to vector<128x128xi64>
      %72 = arith.muli %66, %71 : vector<128x128xi64>
      %73 = arith.extsi %64 : vector<1x128xi32> to vector<1x128xi64>
      %74 = vector.broadcast %73 : vector<1x128xi64> to vector<128x128xi64>
      %75 = arith.extsi %arg7 : i32 to i64
      %76 = vector.broadcast %75 : i64 to vector<128x128xi64>
      %77 = arith.cmpi ult, %74, %76 : vector<128x128xi64>
      %78 = arith.andi %69, %77 : vector<128x128xi1>
      %79 = arith.addi %72, %74 : vector<128x128xi64>
      %80 = arith.index_cast %79 : vector<128x128xi64> to vector<128x128xindex>
      %81 = vector.shape_cast %80 : vector<128x128xindex> to vector<16384xindex>
      %82 = vector.shape_cast %78 : vector<128x128xi1> to vector<16384xi1>
      %83 = vector.shape_cast %62 : vector<128x128xbf16> to vector<16384xbf16>
      vector.scatter %arg5[%c0] [%81], %82, %83 : memref<?xbf16, strided<[1], offset: ?>>, vector<16384xindex>, vector<16384xi1>, vector<16384xbf16>
      gpu.return
    }
  }

  // Host wrapper: copy A/B/C and the routing tables to device, launch the
  // kernel, copy C back.
  //
  // A is a flat 64x128 (M x K) buffer and C a flat 128x256 (M*top_k x N)
  // buffer, kept rank-1 on purpose: the kernel takes them as
  // memref<?xbf16, strided<[1], offset: ?>> and addresses them with a flat
  // gather/scatter, so the buffers must be genuinely rank-1.
  func.func @gpu_impl(%A: memref<8192xbf16>, %B: memref<2x256x128xbf16>,
                      %C: memref<32768xbf16>, %sorted: memref<256xi32>,
                      %expert: memref<2xi32>) -> memref<32768xbf16> {
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index    // blocks_x = num_pid_m * num_pid_n = 2 * 2
    // block dims match known_block_size = [512, 1, 1]
    %bx = arith.constant 512 : index

    %M = arith.constant 64 : i32       // arg1: A rows (num_tokens)
    %K = arith.constant 128 : i32      // arg2: A cols / reduction extent
    %stride_am = arith.constant 128 : i32  // arg3: A row stride
    %EMt = arith.constant 128 : i32    // arg6: C rows = num_tokens * top_k
    %N = arith.constant 256 : i32      // arg7: C cols
    %stride_cm = arith.constant 256 : i32  // arg8: C row stride
    %top_k = arith.constant 2 : i32    // arg11

    %A_gpu = gpu.alloc () : memref<8192xbf16>
    gpu.memcpy %A_gpu, %A : memref<8192xbf16>, memref<8192xbf16>
    %B_gpu = gpu.alloc () : memref<2x256x128xbf16>
    gpu.memcpy %B_gpu, %B : memref<2x256x128xbf16>, memref<2x256x128xbf16>
    %C_gpu = gpu.alloc () : memref<32768xbf16>
    gpu.memcpy %C_gpu, %C : memref<32768xbf16>, memref<32768xbf16>
    %sorted_gpu = gpu.alloc () : memref<256xi32>
    gpu.memcpy %sorted_gpu, %sorted : memref<256xi32>, memref<256xi32>
    %expert_gpu = gpu.alloc () : memref<2xi32>
    gpu.memcpy %expert_gpu, %expert : memref<2xi32>, memref<2xi32>

    // The kernel takes every buffer as a fully-dynamic strided memref;
    // contiguous static memrefs conform, so cast.
    %A_arg = memref.cast %A_gpu : memref<8192xbf16> to memref<?xbf16, strided<[1], offset: ?>>
    %B_arg = memref.cast %B_gpu : memref<2x256x128xbf16> to memref<?x?x?xbf16, strided<[?, ?, 1], offset: ?>>
    %C_arg = memref.cast %C_gpu : memref<32768xbf16> to memref<?xbf16, strided<[1], offset: ?>>
    %sorted_arg = memref.cast %sorted_gpu : memref<256xi32> to memref<?xi32, strided<[1], offset: ?>>
    %expert_arg = memref.cast %expert_gpu : memref<2xi32> to memref<?xi32, strided<[1], offset: ?>>

    gpu.launch_func @kernels::@fused_moe_kernel
      blocks in (%c4, %c1, %c1) threads in (%bx, %c1, %c1)
      args(%A_arg : memref<?xbf16, strided<[1], offset: ?>>,
           %M : i32,
           %K : i32,
           %stride_am : i32,
           %B_arg : memref<?x?x?xbf16, strided<[?, ?, 1], offset: ?>>,
           %C_arg : memref<?xbf16, strided<[1], offset: ?>>,
           %EMt : i32,
           %N : i32,
           %stride_cm : i32,
           %sorted_arg : memref<?xi32, strided<[1], offset: ?>>,
           %expert_arg : memref<?xi32, strided<[1], offset: ?>>,
           %top_k : i32)
    gpu.wait

    gpu.memcpy %C, %C_gpu : memref<32768xbf16>, memref<32768xbf16>
    gpu.dealloc %A_gpu : memref<8192xbf16>
    gpu.dealloc %B_gpu : memref<2x256x128xbf16>
    gpu.dealloc %C_gpu : memref<32768xbf16>
    gpu.dealloc %sorted_gpu : memref<256xi32>
    gpu.dealloc %expert_gpu : memref<2xi32>
    return %C : memref<32768xbf16>
  }

  // Scalar reference. Mirrors the kernel one (pid_m, row) pair at a time:
  //   id    = sorted_token_ids[pid_m * BLOCK_M + i]
  //   row   = id / top_k                      (index into A)
  //   valid = row <u M                        (drops the padding rows)
  //   e     = expert_ids[pid_m]
  //   C[id, n] = sum_k A[row, k] * B[e, n, k]
  //
  // Two details that matter for matching the kernel: B is indexed [e, n, k]
  // (the kernel's rank-3 transfer_read transposes the trailing two dims into
  // the [k, n] DPAS B operand), and the reference accumulates in f32 just like
  // the DPAS does. With integer-valued inputs the f32 accumulator is exact, so
  // the kernel's final f32 -> bf16 truncf is a no-op and needs no modelling.
  //
  // Only pid_m is iterated: a single (pid_m, row) pair covers all N columns,
  // which is exactly what the num_pid_n blocks jointly produce.
  func.func @cpu_impl(%A: memref<8192xbf16>, %B: memref<2x256x128xbf16>,
                      %sorted: memref<256xi32>, %expert: memref<2xi32>,
                      %O: memref<32768xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index     // num_pid_m = EM / BLOCK_M
    %c64 = arith.constant 64 : index   // M (num_tokens)
    %c128 = arith.constant 128 : index // BLOCK_M, and K
    %c256 = arith.constant 256 : index // N, and the C row stride
    %zero = arith.constant 0.0 : f32
    %top_k = arith.constant 2 : i32

    scf.for %pm = %c0 to %c2 step %c1 {
      %e_i32 = memref.load %expert[%pm] : memref<2xi32>
      %e = arith.index_cast %e_i32 : i32 to index
      %base = arith.muli %pm, %c128 : index
      scf.for %i = %c0 to %c128 step %c1 {
        %si = arith.addi %base, %i : index
        %id_i32 = memref.load %sorted[%si] : memref<256xi32>
        %row_i32 = arith.divsi %id_i32, %top_k : i32
        %row = arith.index_cast %row_i32 : i32 to index
        %valid = arith.cmpi ult, %row, %c64 : index
        scf.if %valid {
          %a_row = arith.muli %row, %c128 : index
          %id = arith.index_cast %id_i32 : i32 to index
          %c_row = arith.muli %id, %c256 : index
          scf.for %n = %c0 to %c256 step %c1 {
            %acc = scf.for %k = %c0 to %c128 step %c1 iter_args(%s = %zero) -> f32 {
              %ai = arith.addi %a_row, %k : index
              %av = memref.load %A[%ai] : memref<8192xbf16>
              %bv = memref.load %B[%e, %n, %k] : memref<2x256x128xbf16>
              %af = arith.extf %av : bf16 to f32
              %bf = arith.extf %bv : bf16 to f32
              %p = arith.mulf %af, %bf : f32
              %sn = arith.addf %s, %p : f32
              scf.yield %sn : f32
            }
            %ci = arith.addi %c_row, %n : index
            memref.store %acc, %O[%ci] : memref<32768xf32>
          }
        }
      }
    }
    return
  }

  // Build the routing tables the kernel reads.
  //
  //   expert_ids[pid_m]        -> which expert block pid_m multiplies by
  //   sorted_token_ids[...]    -> flattened (token, slot) ids, grouped by
  //                               expert and padded up to BLOCK_M
  //
  // Expert 0 gets slot 0 of every token (id = 2*t), expert 1 gets slot 1
  // (id = 2*t+1). The 64 trailing rows of each block are padding and carry the
  // sentinel id 128 == M * top_k, whose A row 128 / 2 = 64 is not <u M = 64.
  func.func @build_routing(%sorted: memref<256xi32>, %expert: memref<2xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 128 : index
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %pad = arith.constant 128 : i32    // num_tokens * top_k

    scf.for %t = %c0 to %c64 step %c1 {
      %ti = arith.index_cast %t : index to i32
      %id0 = arith.muli %ti, %c2_i32 : i32
      %id1 = arith.addi %id0, %c1_i32 : i32
      memref.store %id0, %sorted[%t] : memref<256xi32>
      %t1 = arith.addi %t, %c128 : index
      memref.store %id1, %sorted[%t1] : memref<256xi32>
    }
    scf.for %t = %c64 to %c128 step %c1 {
      memref.store %pad, %sorted[%t] : memref<256xi32>
      %t1 = arith.addi %t, %c128 : index
      memref.store %pad, %sorted[%t1] : memref<256xi32>
    }

    memref.store %c0_i32, %expert[%c0] : memref<2xi32>
    memref.store %c1_i32, %expert[%c1] : memref<2xi32>
    return
  }

  func.func @main() attributes {llvm.emit_c_interface} {
    %c0_f32 = arith.constant 0.0 : f32

    // Random integer fill: uniform_real_distribution(-2, 2) truncated toward
    // zero yields {-1, 0, 1}, keeping every dot product exact in bf16 (see the
    // header). Do NOT widen this range: products of magnitude 4 accumulated
    // over K = 128 exceed the 256 limit for exact integers in bf16 and the
    // check starts tripping over single-ULP rounding at rtol = 1e-3.
    %rand_low = arith.constant -2.0 : f32
    %rand_high = arith.constant 2.0 : f32
    %gen_int = arith.constant 1 : i1

    %A = memref.alloc() : memref<8192xbf16>          // 64 x 128   (M x K)
    %B = memref.alloc() : memref<2x256x128xbf16>     // E x N x K
    %C = memref.alloc() : memref<32768xbf16>         // 128 x 256  (M*top_k x N)
    %C_ref = memref.alloc() : memref<32768xf32>
    %sorted = memref.alloc() : memref<256xi32>       // EM
    %expert = memref.alloc() : memref<2xi32>         // num_pid_m

    %A_u = memref.cast %A : memref<8192xbf16> to memref<*xbf16>
    %B_u = memref.cast %B : memref<2x256x128xbf16> to memref<*xbf16>
    %C_u = memref.cast %C : memref<32768xbf16> to memref<*xbf16>
    %C_ref_u = memref.cast %C_ref : memref<32768xf32> to memref<*xf32>

    call @fillResource1DRandomBF16(%A_u, %rand_low, %rand_high, %gen_int) : (memref<*xbf16>, f32, f32, i1) -> ()
    call @fillResource1DRandomBF16(%B_u, %rand_low, %rand_high, %gen_int) : (memref<*xbf16>, f32, f32, i1) -> ()

    // The scatter is masked, so rows the kernel skips keep whatever was in the
    // buffer. Zero both sides so those rows compare equal. With this routing
    // every row is in fact written, but do not rely on that.
    call @fillResource1DBF16(%C_u, %c0_f32) : (memref<*xbf16>, f32) -> ()
    call @fillResource1DF32(%C_ref_u, %c0_f32) : (memref<*xf32>, f32) -> ()

    call @build_routing(%sorted, %expert) : (memref<256xi32>, memref<2xi32>) -> ()

    // GPU run
    %gpu_out = call @gpu_impl(%A, %B, %C, %sorted, %expert)
      : (memref<8192xbf16>, memref<2x256x128xbf16>, memref<32768xbf16>, memref<256xi32>, memref<2xi32>)
      -> memref<32768xbf16>

    // CPU reference
    call @cpu_impl(%A, %B, %sorted, %expert, %C_ref)
      : (memref<8192xbf16>, memref<2x256x128xbf16>, memref<256xi32>, memref<2xi32>, memref<32768xf32>) -> ()

    %gpu_out_u = memref.cast %gpu_out : memref<32768xbf16> to memref<*xbf16>

    // CHECK: [ALLCLOSE: TRUE]
    call @printAllcloseBF16(%gpu_out_u, %C_ref_u) : (memref<*xbf16>, memref<*xf32>) -> ()

    memref.dealloc %A : memref<8192xbf16>
    memref.dealloc %B : memref<2x256x128xbf16>
    memref.dealloc %C : memref<32768xbf16>
    memref.dealloc %C_ref : memref<32768xf32>
    memref.dealloc %sorted : memref<256xi32>
    memref.dealloc %expert : memref<2xi32>
    return
  }

  func.func private @printMemrefBF16(memref<*xbf16>) attributes {llvm.emit_c_interface}
  func.func private @printMemrefF32(memref<*xf32>) attributes {llvm.emit_c_interface}
  func.func private @printAllcloseBF16(memref<*xbf16>, memref<*xf32>) attributes {llvm.emit_c_interface}
  func.func private @fillResource1DRandomBF16(memref<*xbf16>, f32, f32, i1) attributes {llvm.emit_c_interface}
  func.func private @fillResource1DBF16(memref<*xbf16>, f32) attributes {llvm.emit_c_interface}
  func.func private @fillResource1DF32(memref<*xf32>, f32) attributes {llvm.emit_c_interface}
}
