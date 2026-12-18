// RUN: imex-opt %s --gpu-lower-to-xevm-pipeline="xegpu-op-level=workgroup" | \
// RUN:   mlir-runner \
// RUN:     --shared-libs=%mlir_levelzero_runtime \
// RUN:     --shared-libs=%mlir_runner_utils \
// RUN:     --shared-libs=%mlir_c_runner_utils \
// RUN:     --shared-libs=%irunner_utils \
// RUN:     --entry-point-result=void \
// RUN: | FileCheck %s

// Row-wise RMS norm: x * rsqrt(mean(x^2) + eps) * w.

module attributes {gpu.container_module} {
  // One row per work-group, 512 work-items, 1x1024 chunks.
  // Keep the reduction outside the loop: an in-loop cross-subgroup reduction
  // can give wrong results.
  // See ../Performance_report_rms_norm_4096x4096.md.
  gpu.module @rms_norm [#xevm.target<O = 3>] {
    gpu.func @rms_norm(%arg0: memref<4096x4096xf32>, %arg1: memref<4096x4096xf32>, %arg2: memref<4096xf32>) kernel attributes {known_block_size = array<i32: 512, 1, 1>, known_grid_size = array<i32: 4096, 1, 1>} {
      %c0 = arith.constant 0 : index
      %row = gpu.block_id x
      %zero = arith.constant dense<0.000000e+00> : vector<1xf32>
      %inv_n = arith.constant dense<2.44140625E-4> : vector<1xf32>
      %eps = arith.constant dense<9.99999974E-6> : vector<1xf32>
      %cN = arith.constant 4096 : index
      %cC = arith.constant 1024 : index
      %zero_tile = arith.constant dense<0.000000e+00> : vector<1x1024xf32>

      %input_desc = xegpu.create_nd_tdesc %arg0 : memref<4096x4096xf32> -> !xegpu.tensor_desc<1x1024xf32, #xegpu.block_tdesc_attr<boundary_check = false>>
      %output_desc = xegpu.create_nd_tdesc %arg1 : memref<4096x4096xf32> -> !xegpu.tensor_desc<1x1024xf32, #xegpu.block_tdesc_attr<boundary_check = false>>
      %w_2d = memref.expand_shape %arg2 [[0, 1]] output_shape [1, 4096] : memref<4096xf32> into memref<1x4096xf32>
      %w_desc = xegpu.create_nd_tdesc %w_2d : memref<1x4096xf32> -> !xegpu.tensor_desc<1x1024xf32, #xegpu.block_tdesc_attr<boundary_check = false>>

      // Pass 1: sum of squares.
      %pss = scf.for %k1 = %c0 to %cN step %cC iter_args(%acc = %zero_tile) -> vector<1x1024xf32> {
        %tile = xegpu.load_nd %input_desc[%row, %k1] <{layout = #xegpu.layout<sg_layout = [1, 32], sg_data = [1, 32]>}> : !xegpu.tensor_desc<1x1024xf32, #xegpu.block_tdesc_attr<boundary_check = false>> -> vector<1x1024xf32>
        %sq = arith.mulf %tile, %tile fastmath<fast> : vector<1x1024xf32>
        %next = arith.addf %acc, %sq fastmath<fast> : vector<1x1024xf32>
        scf.yield %next : vector<1x1024xf32>
      }
      %ss = vector.multi_reduction <add>, %pss, %zero [1] : vector<1x1024xf32> to vector<1xf32>
      %ms = arith.mulf %ss, %inv_n fastmath<fast> : vector<1xf32>
      %ms_eps = arith.addf %ms, %eps fastmath<fast> : vector<1xf32>
      %inv_rms = math.rsqrt %ms_eps fastmath<fast> : vector<1xf32>
      %inv_bc = vector.broadcast %inv_rms : vector<1xf32> to vector<1x1024xf32>

      // Pass 2: normalize, scale and store.
      // Bypass L1 for the streamed input; cache the weight reused across work-groups.
      scf.for %k2 = %c0 to %cN step %cC {
        %tile = xegpu.load_nd %input_desc[%row, %k2] <{l1_hint = #xegpu.cache_hint<uncached>, l2_hint = #xegpu.cache_hint<cached>, layout = #xegpu.layout<sg_layout = [1, 32], sg_data = [1, 32]>}> : !xegpu.tensor_desc<1x1024xf32, #xegpu.block_tdesc_attr<boundary_check = false>> -> vector<1x1024xf32>
        %w = xegpu.load_nd %w_desc[%c0, %k2] <{l1_hint = #xegpu.cache_hint<cached>, l2_hint = #xegpu.cache_hint<cached>, l3_hint = #xegpu.cache_hint<cached>, layout = #xegpu.layout<sg_layout = [1, 32], sg_data = [1, 32]>}> : !xegpu.tensor_desc<1x1024xf32, #xegpu.block_tdesc_attr<boundary_check = false>> -> vector<1x1024xf32>
        %normed = arith.mulf %tile, %inv_bc fastmath<fast> : vector<1x1024xf32>
        %result = arith.mulf %normed, %w fastmath<fast> : vector<1x1024xf32>
        xegpu.store_nd %result, %output_desc[%row, %k2] <{layout = #xegpu.layout<sg_layout = [1, 32], sg_data = [1, 32]>}> : vector<1x1024xf32>, !xegpu.tensor_desc<1x1024xf32, #xegpu.block_tdesc_attr<boundary_check = false>>
      }
      gpu.return
    }
  }

  func.func @main() attributes {llvm.emit_c_interface} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cM = arith.constant 4096 : index
    %cN = arith.constant 4096 : index
    %c_grid = arith.constant 4096 : index
    %c_block = arith.constant 512 : index
    %c0_f32 = arith.constant 0.0 : f32
    %c_gen_int = arith.constant 0 : i1

    %in_lo = arith.constant -1.0 : f32
    %in_hi = arith.constant 1.0 : f32
    %w_lo = arith.constant 0.5 : f32
    %w_hi = arith.constant 1.5 : f32

    %input = memref.alloc() : memref<4096x4096xf32>
    %input_cast = memref.cast %input : memref<4096x4096xf32> to memref<*xf32>
    call @fillResource1DRandomF32(%input_cast, %in_lo, %in_hi, %c_gen_int) : (memref<*xf32>, f32, f32, i1) -> ()

    // Scale each row by 0.25 + (row mod 1024) / 512, so every row has its own RMS.
    %rs_span = arith.constant 1024 : index
    %rs_base = arith.constant 2.500000e-01 : f32
    %rs_div = arith.constant 5.120000e+02 : f32
    scf.for %rs_i = %c0 to %cM step %c1 {
      %rs_m = arith.remsi %rs_i, %rs_span : index
      %rs_mi = arith.index_cast %rs_m : index to i32
      %rs_mf = arith.sitofp %rs_mi : i32 to f32
      %rs_q = arith.divf %rs_mf, %rs_div : f32
      %rs_s = arith.addf %rs_base, %rs_q : f32
      scf.for %rs_j = %c0 to %cN step %c1 {
        %rs_v = memref.load %input[%rs_i, %rs_j] : memref<4096x4096xf32>
        %rs_w = arith.mulf %rs_v, %rs_s : f32
        memref.store %rs_w, %input[%rs_i, %rs_j] : memref<4096x4096xf32>
      }
    }

    %weight = memref.alloc() : memref<4096xf32>
    %weight_cast = memref.cast %weight : memref<4096xf32> to memref<*xf32>
    call @fillResource1DRandomF32(%weight_cast, %w_lo, %w_hi, %c_gen_int) : (memref<*xf32>, f32, f32, i1) -> ()

    %output = memref.alloc() : memref<4096x4096xf32>
    scf.for %i = %c0 to %cM step %c1 {
      scf.for %j = %c0 to %cN step %c1 {
        memref.store %c0_f32, %output[%i, %j] : memref<4096x4096xf32>
      }
    }

    %input_gpu = gpu.alloc () : memref<4096x4096xf32>
    gpu.memcpy %input_gpu, %input : memref<4096x4096xf32>, memref<4096x4096xf32>
    %output_gpu = gpu.alloc () : memref<4096x4096xf32>
    gpu.memcpy %output_gpu, %output : memref<4096x4096xf32>, memref<4096x4096xf32>
    %weight_gpu = gpu.alloc () : memref<4096xf32>
    gpu.memcpy %weight_gpu, %weight : memref<4096xf32>, memref<4096xf32>

    gpu.launch_func  @rms_norm::@rms_norm
      blocks in (%c_grid, %c1, %c1) threads in (%c_block, %c1, %c1)
      args(%input_gpu : memref<4096x4096xf32>, %output_gpu : memref<4096x4096xf32>, %weight_gpu : memref<4096xf32>)
    gpu.wait

    gpu.memcpy %output, %output_gpu : memref<4096x4096xf32>, memref<4096x4096xf32>
    gpu.dealloc %input_gpu : memref<4096x4096xf32>
    gpu.dealloc %output_gpu : memref<4096x4096xf32>
    gpu.dealloc %weight_gpu : memref<4096xf32>

    %cpu_out = memref.alloc() : memref<4096x4096xf32>
    call @cpu_reference(%input, %weight, %cpu_out) : (memref<4096x4096xf32>, memref<4096xf32>, memref<4096x4096xf32>) -> ()

    // Check max absolute error against an f64 reference.
    %err_zero = arith.constant 0.000000e+00 : f32
    %maxerr = scf.for %ei = %c0 to %cM step %c1 iter_args(%em0 = %err_zero) -> f32 {
      %em1 = scf.for %ej = %c0 to %cN step %c1 iter_args(%em2 = %em0) -> f32 {
        %eg = memref.load %output[%ei, %ej] : memref<4096x4096xf32>
        %er = memref.load %cpu_out[%ei, %ej] : memref<4096x4096xf32>
        %ed = arith.subf %eg, %er : f32
        %ea = math.absf %ed : f32
        %em = arith.maximumf %em2, %ea : f32
        scf.yield %em : f32
      }
      scf.yield %em1 : f32
    }
    vector.print str "MAX_ABS_ERROR:"
    vector.print %maxerr : f32
    %err_tol = arith.constant 1.000000e-04 : f32
    %err_ok = arith.cmpf olt, %maxerr, %err_tol : f32
    // CHECK: [ALLCLOSE: TRUE]
    scf.if %err_ok {
      vector.print str "[ALLCLOSE: TRUE]"
    } else {
      vector.print str "[ALLCLOSE: FALSE]"
    }

    memref.dealloc %input : memref<4096x4096xf32>
    memref.dealloc %output : memref<4096x4096xf32>
    memref.dealloc %weight : memref<4096xf32>
    memref.dealloc %cpu_out : memref<4096x4096xf32>
    return
  }

  // Sum of squares in f64, so the reference does not share the GPU's f32 rounding.
  func.func @cpu_reference(%input: memref<4096x4096xf32>, %weight: memref<4096xf32>, %out: memref<4096x4096xf32>) attributes {llvm.emit_c_interface} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cM = arith.constant 4096 : index
    %cN = arith.constant 4096 : index
    %zero64 = arith.constant 0.0 : f64
    %n64 = arith.constant 4096.0 : f64
    %eps64 = arith.constant 1.000000e-05 : f64
    %one64 = arith.constant 1.0 : f64

    scf.for %row = %c0 to %cM step %c1 {
      %ss = scf.for %col = %c0 to %cN step %c1 iter_args(%acc = %zero64) -> f64 {
        %v = memref.load %input[%row, %col] : memref<4096x4096xf32>
        %v64 = arith.extf %v : f32 to f64
        %sq = arith.mulf %v64, %v64 : f64
        %next = arith.addf %acc, %sq : f64
        scf.yield %next : f64
      }
      %ms = arith.divf %ss, %n64 : f64
      %ms_eps = arith.addf %ms, %eps64 : f64
      %rms = math.sqrt %ms_eps : f64
      %inv_rms = arith.divf %one64, %rms : f64
      scf.for %col = %c0 to %cN step %c1 {
        %v = memref.load %input[%row, %col] : memref<4096x4096xf32>
        %v64 = arith.extf %v : f32 to f64
        %w = memref.load %weight[%col] : memref<4096xf32>
        %w64 = arith.extf %w : f32 to f64
        %normed = arith.mulf %v64, %inv_rms : f64
        %scaled = arith.mulf %normed, %w64 : f64
        %r = arith.truncf %scaled : f64 to f32
        memref.store %r, %out[%row, %col] : memref<4096x4096xf32>
      }
    }
    return
  }

  func.func private @fillResource1DRandomF32(memref<*xf32>, f32, f32, i1) attributes {llvm.emit_c_interface}
  func.func private @printAllcloseF32(memref<*xf32>, memref<*xf32>) attributes {llvm.emit_c_interface}
  func.func private @printMemrefF32(memref<*xf32>) attributes {llvm.emit_c_interface}
}
