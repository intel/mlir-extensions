// RUN: imex-opt %s --gpu-lower-to-xevm-pipeline="xegpu-op-level=workgroup igc-cmd-options=-ze-opt-large-register-file" \
// RUN: | mlir-runner \
// RUN:   --shared-libs=%mlir_levelzero_runtime \
// RUN:   --shared-libs=%mlir_runner_utils \
// RUN:   --shared-libs=%mlir_c_runner_utils \
// RUN:   --shared-libs=%irunner_utils \
// RUN:   --entry-point-result=void \
// RUN: | FileCheck %s

// SwiGLU gate of a Llama feed-forward network (FFN):
// out = f16(silu(z @ w1) * (z @ w3)).
// z is 4096x4096 f16, w1 and w3 are 4096x8192 f16. Both GEMMs accumulate in f32.

#a = #xegpu.layout<sg_layout = [8, 4], sg_data = [32, 32], inst_data = [8, 16]>
#b = #xegpu.layout<sg_layout = [8, 4], sg_data = [32, 32], inst_data = [16, 16]>
#c = #xegpu.layout<sg_layout = [8, 4], sg_data = [32, 32], inst_data = [8, 16]>
#a_load = #xegpu.layout<sg_layout = [8, 4], sg_data = [32, 32], inst_data = [32, 32]>
#b_load = #xegpu.layout<sg_layout = [8, 4], sg_data = [32, 32], inst_data = [32, 32]>
#a_prefetch = #xegpu.layout<sg_layout = [32, 1], sg_data = [8, 32], inst_data = [8, 32]>
#b_prefetch = #xegpu.layout<sg_layout = [8, 4], sg_data = [4, 32], inst_data = [4, 32]>
module attributes {gpu.container_module} {
  func.func @main() attributes {llvm.emit_c_interface} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c_grid = arith.constant 1024 : index
    %c_block = arith.constant 512 : index
    %cR = arith.constant 64 : index
    %cS = arith.constant 63 : index
    %cK = arith.constant 4096 : index
    %cN = arith.constant 8192 : index
    %zero = arith.constant 0.0 : f32
    %one = arith.constant 1.0 : f32
    %atol = arith.constant 1.0e-4 : f32
    %rtol = arith.constant 1.0e-3 : f32
    %c_gen_int = arith.constant 0 : i1
    %z_lo = arith.constant -1.0 : f32
    %z_hi = arith.constant 1.0 : f32
    %w_lo = arith.constant -0.03125 : f32
    %w_hi = arith.constant 0.03125 : f32

    %z = memref.alloc() : memref<4096x4096xf16>
    %w1 = memref.alloc() : memref<4096x8192xf16>
    %w3 = memref.alloc() : memref<4096x8192xf16>
    %out = memref.alloc() : memref<4096x8192xf16>
    %z_cast = memref.cast %z : memref<4096x4096xf16> to memref<*xf16>
    %w1_cast = memref.cast %w1 : memref<4096x8192xf16> to memref<*xf16>
    %w3_cast = memref.cast %w3 : memref<4096x8192xf16> to memref<*xf16>
    call @fillResource1DRandomF16(%z_cast, %z_lo, %z_hi, %c_gen_int) : (memref<*xf16>, f32, f32, i1) -> ()
    call @fillResource1DRandomF16(%w1_cast, %w_lo, %w_hi, %c_gen_int) : (memref<*xf16>, f32, f32, i1) -> ()
    call @fillResource1DRandomF16(%w3_cast, %w_lo, %w_hi, %c_gen_int) : (memref<*xf16>, f32, f32, i1) -> ()

    %z_gpu = gpu.alloc () : memref<4096x4096xf16>
    gpu.memcpy %z_gpu, %z : memref<4096x4096xf16>, memref<4096x4096xf16>
    %w1_gpu = gpu.alloc () : memref<4096x8192xf16>
    gpu.memcpy %w1_gpu, %w1 : memref<4096x8192xf16>, memref<4096x8192xf16>
    %w3_gpu = gpu.alloc () : memref<4096x8192xf16>
    gpu.memcpy %w3_gpu, %w3 : memref<4096x8192xf16>, memref<4096x8192xf16>
    %out_gpu = gpu.alloc () : memref<4096x8192xf16>

    gpu.launch_func @swiglu_kernel::@swiglu_kernel
      blocks in (%c_grid, %c1, %c1) threads in (%c_block, %c1, %c1)
      args(%out_gpu : memref<4096x8192xf16>, %z_gpu : memref<4096x4096xf16>, %w1_gpu : memref<4096x8192xf16>, %w3_gpu : memref<4096x8192xf16>)
    gpu.wait

    gpu.memcpy %out, %out_gpu : memref<4096x8192xf16>, memref<4096x8192xf16>
    gpu.dealloc %z_gpu : memref<4096x4096xf16>
    gpu.dealloc %w1_gpu : memref<4096x8192xf16>
    gpu.dealloc %w3_gpu : memref<4096x8192xf16>
    gpu.dealloc %out_gpu : memref<4096x8192xf16>

    // CPU reference in f32 on 64 rows, 63 apart: g = z @ w1 and u = z @ w3.
    // The rows land on every subgroup row of a 256-row tile; every column is checked.
    %g = memref.alloc() : memref<64x8192xf32>
    %u = memref.alloc() : memref<64x8192xf32>
    scf.for %r = %c0 to %cR step %c1 {
      scf.for %j = %c0 to %cN step %c1 {
        memref.store %zero, %g[%r, %j] : memref<64x8192xf32>
        memref.store %zero, %u[%r, %j] : memref<64x8192xf32>
      }
    }
    scf.for %r = %c0 to %cR step %c1 {
      %i = arith.muli %r, %cS : index
      scf.for %k = %c0 to %cK step %c1 {
        %zh = memref.load %z[%i, %k] : memref<4096x4096xf16>
        %zv = arith.extf %zh : f16 to f32
        scf.for %j = %c0 to %cN step %c1 {
          %ah = memref.load %w1[%k, %j] : memref<4096x8192xf16>
          %bh = memref.load %w3[%k, %j] : memref<4096x8192xf16>
          %av = arith.extf %ah : f16 to f32
          %bv = arith.extf %bh : f16 to f32
          %ga = memref.load %g[%r, %j] : memref<64x8192xf32>
          %ua = memref.load %u[%r, %j] : memref<64x8192xf32>
          %za = arith.mulf %zv, %av : f32
          %zb = arith.mulf %zv, %bv : f32
          %gn = arith.addf %ga, %za : f32
          %un = arith.addf %ua, %zb : f32
          memref.store %gn, %g[%r, %j] : memref<64x8192xf32>
          memref.store %un, %u[%r, %j] : memref<64x8192xf32>
        }
      }
    }

    // Every checked element must satisfy |d| <= 1e-4 + 1e-3 * |ref|, the bound of
    // printAllcloseF32. MAX_TOL_RATIO is the worst |d| / bound.
    %res:2 = scf.for %r = %c0 to %cR step %c1 iter_args(%e0 = %zero, %q0 = %zero) -> (f32, f32) {
      %i = arith.muli %r, %cS : index
      %row:2 = scf.for %j = %c0 to %cN step %c1 iter_args(%e1 = %e0, %q1 = %q0) -> (f32, f32) {
        %gv = memref.load %g[%r, %j] : memref<64x8192xf32>
        %uv = memref.load %u[%r, %j] : memref<64x8192xf32>
        %ng = arith.negf %gv : f32
        %ex = math.exp %ng : f32
        %den = arith.addf %ex, %one : f32
        %sig = arith.divf %one, %den : f32
        %silu = arith.mulf %gv, %sig : f32
        %ref = arith.mulf %silu, %uv : f32
        %oh = memref.load %out[%i, %j] : memref<4096x8192xf16>
        %o = arith.extf %oh : f16 to f32
        %d = arith.subf %o, %ref : f32
        %ad = math.absf %d : f32
        %ar = math.absf %ref : f32
        %rt = arith.mulf %rtol, %ar : f32
        %tol = arith.addf %atol, %rt : f32
        %q = arith.divf %ad, %tol : f32
        %e2 = arith.maximumf %e1, %ad : f32
        %q2 = arith.maximumf %q1, %q : f32
        scf.yield %e2, %q2 : f32, f32
      }
      scf.yield %row#0, %row#1 : f32, f32
    }
    vector.print str "MAX_ABS_ERROR:"
    vector.print %res#0 : f32
    vector.print str "MAX_TOL_RATIO:"
    vector.print %res#1 : f32
    %ok = arith.cmpf ole, %res#1, %one : f32
    // CHECK: [ALLCLOSE: TRUE]
    scf.if %ok {
      vector.print str "[ALLCLOSE: TRUE]"
    } else {
      vector.print str "[ALLCLOSE: FALSE]"
    }

    memref.dealloc %z : memref<4096x4096xf16>
    memref.dealloc %w1 : memref<4096x8192xf16>
    memref.dealloc %w3 : memref<4096x8192xf16>
    memref.dealloc %out : memref<4096x8192xf16>
    memref.dealloc %g : memref<64x8192xf32>
    memref.dealloc %u : memref<64x8192xf32>
    return
  }

  // One kernel for both GEMMs and the epilogue. Each work-group owns a 256x128 tile
  // of the output for both GEMMs and keeps two f32 accumulators; the z tile is loaded
  // once per K step and feeds both dpas. The tile is 256x128, not 256x256, so the two
  // accumulators fit in the large register file. The loads use 32x32 blocks
  // (#a_load, #b_load), so each K step needs few load messages; dpas takes its own
  // block shapes (#a, #b), and the pipeline inserts the layout change between them.
  // Each K step prefetches the blocks two steps ahead. IGC unrolls this loop, and in
  // the unrolled loop it can issue a prefetch after the loads it should warm up; two
  // steps of distance keep every prefetch ahead of its loads. In the last steps the
  // prefetch is past the end of K; the hardware ignores out-of-bounds prefetches.
  // See ../Performance_report_swiglu_4096x8192x4096.md.
  gpu.module @swiglu_kernel {
    gpu.func @swiglu_kernel(%out: memref<4096x8192xf16>, %z: memref<4096x4096xf16>, %w1: memref<4096x8192xf16>, %w3: memref<4096x8192xf16>) kernel attributes {known_block_size = array<i32: 512, 1, 1>, known_grid_size = array<i32: 1024, 1, 1>} {
      %c0 = arith.constant 0 : index
      %c32 = arith.constant 32 : index
      %cK = arith.constant 4096 : index
      %cTM = arith.constant 256 : index
      %cTN = arith.constant 128 : index
      // Grouped launch order: consecutive work-groups walk 4 tile rows, then
      // move to the next tile column.
      %wg_id = gpu.block_id x
      %grp_rows = arith.constant 4 : index
      %grp_size = arith.constant 256 : index
      %grp = arith.divui %wg_id, %grp_size : index
      %grp_first_row = arith.muli %grp, %grp_rows : index
      %grp_pos = arith.remui %wg_id, %grp_size : index
      %grp_row = arith.remui %grp_pos, %grp_rows : index
      %tile_m = arith.addi %grp_first_row, %grp_row : index
      %tile_n = arith.divui %grp_pos, %grp_rows : index
      %m = arith.muli %tile_m, %cTM : index
      %n = arith.muli %tile_n, %cTN : index
      %zero = arith.constant dense<0.0> : vector<256x128xf32>
      %a_ld = xegpu.create_nd_tdesc %z : memref<4096x4096xf16> -> !xegpu.tensor_desc<256x32xf16, #xegpu.block_tdesc_attr<boundary_check = false>, #a_load>
      %a_pf = xegpu.create_nd_tdesc %z : memref<4096x4096xf16> -> !xegpu.tensor_desc<256x32xf16, #xegpu.block_tdesc_attr<boundary_check = false>, #a_prefetch>
      %g_ld = xegpu.create_nd_tdesc %w1 : memref<4096x8192xf16> -> !xegpu.tensor_desc<32x128xf16, #xegpu.block_tdesc_attr<boundary_check = false>, #b_load>
      %g_pf = xegpu.create_nd_tdesc %w1 : memref<4096x8192xf16> -> !xegpu.tensor_desc<32x128xf16, #xegpu.block_tdesc_attr<boundary_check = false>, #b_prefetch>
      %u_ld = xegpu.create_nd_tdesc %w3 : memref<4096x8192xf16> -> !xegpu.tensor_desc<32x128xf16, #xegpu.block_tdesc_attr<boundary_check = false>, #b_load>
      %u_pf = xegpu.create_nd_tdesc %w3 : memref<4096x8192xf16> -> !xegpu.tensor_desc<32x128xf16, #xegpu.block_tdesc_attr<boundary_check = false>, #b_prefetch>
      xegpu.prefetch_nd %a_pf[%m, %c0] <{l1_hint = #xegpu.cache_hint<cached>, l2_hint = #xegpu.cache_hint<cached>, l3_hint = #xegpu.cache_hint<cached>, layout = #a_prefetch}> : !xegpu.tensor_desc<256x32xf16, #xegpu.block_tdesc_attr<boundary_check = false>, #a_prefetch>
      xegpu.prefetch_nd %g_pf[%c0, %n] <{l1_hint = #xegpu.cache_hint<cached>, l2_hint = #xegpu.cache_hint<cached>, l3_hint = #xegpu.cache_hint<cached>, layout = #b_prefetch}> : !xegpu.tensor_desc<32x128xf16, #xegpu.block_tdesc_attr<boundary_check = false>, #b_prefetch>
      xegpu.prefetch_nd %u_pf[%c0, %n] <{l1_hint = #xegpu.cache_hint<cached>, l2_hint = #xegpu.cache_hint<cached>, l3_hint = #xegpu.cache_hint<cached>, layout = #b_prefetch}> : !xegpu.tensor_desc<32x128xf16, #xegpu.block_tdesc_attr<boundary_check = false>, #b_prefetch>
      %cpf1 = arith.constant 32 : index
      xegpu.prefetch_nd %a_pf[%m, %cpf1] <{l1_hint = #xegpu.cache_hint<cached>, l2_hint = #xegpu.cache_hint<cached>, l3_hint = #xegpu.cache_hint<cached>, layout = #a_prefetch}> : !xegpu.tensor_desc<256x32xf16, #xegpu.block_tdesc_attr<boundary_check = false>, #a_prefetch>
      xegpu.prefetch_nd %g_pf[%cpf1, %n] <{l1_hint = #xegpu.cache_hint<cached>, l2_hint = #xegpu.cache_hint<cached>, l3_hint = #xegpu.cache_hint<cached>, layout = #b_prefetch}> : !xegpu.tensor_desc<32x128xf16, #xegpu.block_tdesc_attr<boundary_check = false>, #b_prefetch>
      xegpu.prefetch_nd %u_pf[%cpf1, %n] <{l1_hint = #xegpu.cache_hint<cached>, l2_hint = #xegpu.cache_hint<cached>, l3_hint = #xegpu.cache_hint<cached>, layout = #b_prefetch}> : !xegpu.tensor_desc<32x128xf16, #xegpu.block_tdesc_attr<boundary_check = false>, #b_prefetch>
      %acc:2 = scf.for %k = %c0 to %cK step %c32 iter_args(%ag = %zero, %au = %zero) -> (vector<256x128xf32>, vector<256x128xf32>) {
        %cpfd = arith.constant 64 : index
        %kn = arith.addi %k, %cpfd : index
        xegpu.prefetch_nd %a_pf[%m, %kn] <{l1_hint = #xegpu.cache_hint<cached>, l2_hint = #xegpu.cache_hint<cached>, l3_hint = #xegpu.cache_hint<cached>, layout = #a_prefetch}> : !xegpu.tensor_desc<256x32xf16, #xegpu.block_tdesc_attr<boundary_check = false>, #a_prefetch>
        xegpu.prefetch_nd %g_pf[%kn, %n] <{l1_hint = #xegpu.cache_hint<cached>, l2_hint = #xegpu.cache_hint<cached>, l3_hint = #xegpu.cache_hint<cached>, layout = #b_prefetch}> : !xegpu.tensor_desc<32x128xf16, #xegpu.block_tdesc_attr<boundary_check = false>, #b_prefetch>
        xegpu.prefetch_nd %u_pf[%kn, %n] <{l1_hint = #xegpu.cache_hint<cached>, l2_hint = #xegpu.cache_hint<cached>, l3_hint = #xegpu.cache_hint<cached>, layout = #b_prefetch}> : !xegpu.tensor_desc<32x128xf16, #xegpu.block_tdesc_attr<boundary_check = false>, #b_prefetch>
        %av = xegpu.load_nd %a_ld[%m, %k] <{layout = #a_load}> : !xegpu.tensor_desc<256x32xf16, #xegpu.block_tdesc_attr<boundary_check = false>, #a_load> -> vector<256x32xf16>
        %gv = xegpu.load_nd %g_ld[%k, %n] <{layout = #b_load}> : !xegpu.tensor_desc<32x128xf16, #xegpu.block_tdesc_attr<boundary_check = false>, #b_load> -> vector<32x128xf16>
        %uv = xegpu.load_nd %u_ld[%k, %n] <{layout = #b_load}> : !xegpu.tensor_desc<32x128xf16, #xegpu.block_tdesc_attr<boundary_check = false>, #b_load> -> vector<32x128xf16>
        %ag2 = xegpu.dpas %av, %gv, %ag <{layout_a = #a, layout_b = #b, layout_cd = #c}> : vector<256x32xf16>, vector<32x128xf16>, vector<256x128xf32> -> vector<256x128xf32>
        %au2 = xegpu.dpas %av, %uv, %au <{layout_a = #a, layout_b = #b, layout_cd = #c}> : vector<256x32xf16>, vector<32x128xf16>, vector<256x128xf32> -> vector<256x128xf32>
        scf.yield %ag2, %au2 : vector<256x128xf32>, vector<256x128xf32>
      }
      // silu(g) * u = g / (1 + exp(-g)) * u, in f32, then f16.
      %one = arith.constant dense<1.0> : vector<256x128xf32>
      %ng = arith.negf %acc#0 : vector<256x128xf32>
      %e = math.exp %ng fastmath<fast> : vector<256x128xf32>
      %den = arith.addf %e, %one : vector<256x128xf32>
      %silu = arith.divf %acc#0, %den fastmath<fast> : vector<256x128xf32>
      %y = arith.mulf %silu, %acc#1 : vector<256x128xf32>
      %y16 = arith.truncf %y : vector<256x128xf32> to vector<256x128xf16>
      %o_td = xegpu.create_nd_tdesc %out : memref<4096x8192xf16> -> !xegpu.tensor_desc<256x128xf16, #xegpu.block_tdesc_attr<boundary_check = false>, #c>
      xegpu.store_nd %y16, %o_td[%m, %n] <{layout = #c}> : vector<256x128xf16>, !xegpu.tensor_desc<256x128xf16, #xegpu.block_tdesc_attr<boundary_check = false>, #c>
      gpu.return
    }
  }

  func.func private @fillResource1DRandomF16(memref<*xf16>, f32, f32, i1) attributes {llvm.emit_c_interface}
}
