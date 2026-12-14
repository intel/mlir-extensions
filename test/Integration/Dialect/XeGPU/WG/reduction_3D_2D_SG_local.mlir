// RUN: imex-opt %s --gpu-lower-to-xevm-pipeline="xegpu-op-level=workgroup zebin-chip=pvc" \
// RUN: | mlir-runner \
// RUN:   --shared-libs=%mlir_levelzero_runtime \
// RUN:   --shared-libs=%mlir_runner_utils \
// RUN:   --shared-libs=%mlir_c_runner_utils \
// RUN:   --shared-libs=%irunner_utils \
// RUN:   --entry-point-result=void \
// RUN: | FileCheck %s

// Subgroup-local 3D->2D reduction.
// Input  <8x128x128xf32>, reduce over dim [0] (size 8) -> output <128x128xf32>.
// sg_layout = [1, 8, 8] => 64 subgroups; sg_data = [8, 16, 16].
// Because the reduced dim (dim 0) has sg_layout factor 1, the whole reduction
// axis lives inside a single subgroup, so no cross-subgroup communication is
// needed (hence "SG_local").
#data_layout = #xegpu.layout<sg_layout = [1, 8, 8], sg_data = [8, 16, 16]>
module attributes {gpu.container_module} {
  gpu.module @reduction {
    gpu.func @sg_local_3D_2D(%src: memref<?xf32, 1>, %dst: memref<16384xf32, 1>) kernel {
      %src1 = memref.memory_space_cast %src : memref<?xf32, 1> to memref<?xf32>
      %dst1 = memref.memory_space_cast %dst : memref<16384xf32, 1> to memref<16384xf32>

      %src_ptr_idx = memref.extract_aligned_pointer_as_index %src1 : memref<?xf32> -> index
      %src_ptr_i64 = arith.index_cast %src_ptr_idx : index to i64

      %dst_ptr_idx = memref.extract_aligned_pointer_as_index %dst1 : memref<16384xf32> -> index
      %dst_ptr_i64 = arith.index_cast %dst_ptr_idx : index to i64

      // Gather offsets for the full 8x128x128 input (row-major linear indices):
      // offset[i, j, k] = i*16384 + j*128 + k.
      // Build the 3D offset via unit-dim expansion + broadcast, as for the
      // store below, so no layout has to be collapsed onto a flat 1D vector.
      %c16384 = arith.constant dense<16384> : vector<8xindex>
      %i = vector.step : vector<8xindex>
      %i_scaled = arith.muli %i, %c16384 : vector<8xindex>
      %i_3d = vector.shape_cast %i_scaled : vector<8xindex> to vector<8x1x1xindex>
      %i_bcast = vector.broadcast %i_3d : vector<8x1x1xindex> to vector<8x128x128xindex>
      %c128_ld = arith.constant dense<128> : vector<128xindex>
      %j = vector.step : vector<128xindex>
      %j_scaled = arith.muli %j, %c128_ld : vector<128xindex>
      %j_3d = vector.shape_cast %j_scaled : vector<128xindex> to vector<1x128x1xindex>
      %j_bcast = vector.broadcast %j_3d : vector<1x128x1xindex> to vector<8x128x128xindex>
      %k = vector.step : vector<128xindex>
      %k_3d = vector.shape_cast %k : vector<128xindex> to vector<1x1x128xindex>
      %k_bcast = vector.broadcast %k_3d : vector<1x1x128xindex> to vector<8x128x128xindex>
      %offset_ld_ij = arith.addi %i_bcast, %j_bcast : vector<8x128x128xindex>
      %offset_ld = arith.addi %offset_ld_ij, %k_bcast : vector<8x128x128xindex>
      %mask_ld = arith.constant dense<1> : vector<8x128x128xi1>
      %val = xegpu.load %src_ptr_i64[%offset_ld], %mask_ld <{layout = #data_layout}> : i64, vector<8x128x128xindex>, vector<8x128x128xi1> -> vector<8x128x128xf32>

      %acc = arith.constant dense<0.0> : vector<128x128xf32>
      %res = vector.multi_reduction <add>, %val, %acc [0] : vector<8x128x128xf32> to vector<128x128xf32>

      // Scatter offsets for the 128x128 output: offset[j, k] = j*128 + k.
      // Build the 2D offset via unit-dim expansion + broadcast (rather than a
      // 1D->2D shape_cast) so layout propagation through the store's slice
      // layout never has to collapse the sliced dim.
      %c128 = arith.constant dense<128> : vector<128xindex>
      %row = vector.step : vector<128xindex>
      %row_scaled = arith.muli %row, %c128 : vector<128xindex>
      %row_2d = vector.shape_cast %row_scaled : vector<128xindex> to vector<128x1xindex>
      %row_bcast = vector.broadcast %row_2d : vector<128x1xindex> to vector<128x128xindex>
      %col = vector.step : vector<128xindex>
      %col_2d = vector.shape_cast %col : vector<128xindex> to vector<1x128xindex>
      %col_bcast = vector.broadcast %col_2d : vector<1x128xindex> to vector<128x128xindex>
      %offset_st = arith.addi %row_bcast, %col_bcast : vector<128x128xindex>
      %mask_st = arith.constant dense<1> : vector<128x128xi1>

      xegpu.store %res, %dst_ptr_i64[%offset_st], %mask_st <{layout = #xegpu.slice<#data_layout, dims = [0]>}> : vector<128x128xf32>, i64, vector<128x128xindex>, vector<128x128xi1>
      gpu.return
    }
  }

  func.func @test(%src : memref<131072xf32>, %dst : memref<16384xf32>) attributes {llvm.emit_c_interface} {
    %c1 = arith.constant 1 : index
    %c1024 = arith.constant 1024 : index
    %c131072 = arith.constant 131072 : index

    %stream0_0 = gpu.wait async

    %gpu_memref_src, %stream0_1 = gpu.alloc async [%stream0_0] (%c131072) : memref<?xf32>
    %stream0_2 = gpu.memcpy async [%stream0_1] %gpu_memref_src, %src  : memref<?xf32>, memref<131072xf32>

    %gpu_memref_dst, %stream0_3 = gpu.alloc async [%stream0_2] () : memref<16384xf32>
    %stream0_4 = gpu.memcpy async [%stream0_3] %gpu_memref_dst, %dst  : memref<16384xf32>, memref<16384xf32>

    %gpu_memref_src_casted = memref.memory_space_cast %gpu_memref_src : memref<?xf32> to memref<?xf32, 1>
    %gpu_memref_dst_casted = memref.memory_space_cast %gpu_memref_dst : memref<16384xf32> to memref<16384xf32, 1>

    %stream0_5 = gpu.launch_func async[%stream0_4] @reduction::@sg_local_3D_2D blocks in (%c1, %c1, %c1) threads in (%c1024, %c1, %c1) args(%gpu_memref_src_casted : memref<?xf32, 1>, %gpu_memref_dst_casted : memref<16384xf32, 1>)

    %stream0_6 = gpu.memcpy async [%stream0_5]  %dst, %gpu_memref_dst : memref<16384xf32>, memref<16384xf32>
    %stream0_7 = gpu.dealloc async [%stream0_6] %gpu_memref_src : memref<?xf32>
    %stream0_8 = gpu.dealloc async [%stream0_7] %gpu_memref_dst : memref<16384xf32>
    gpu.wait [%stream0_8]
    return
  }

  func.func @main() attributes {llvm.emit_c_interface} {
    %c131072 = arith.constant 131072 : index
    %src = memref.alloc() : memref<131072xf32>
    %dst = memref.alloc() : memref<16384xf32>

    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16384 = arith.constant 16384 : index

    %c0_f32 = arith.constant 0. : f32
    %c1_f32 = arith.constant 1. : f32

    // Initialize source with value 1.0 for all elements (8*128*128 = 131072).
    scf.for %i = %c0 to %c131072 step %c1 {
      memref.store %c1_f32, %src[%i] : memref<131072xf32>
    }

    // Initialize destination with 0.
    scf.for %i = %c0 to %c16384 step %c1 {
      memref.store %c0_f32, %dst[%i] : memref<16384xf32>
    }

    call @test(%src, %dst) : (memref<131072xf32>, memref<16384xf32>) -> ()

    %dst_cast = memref.cast %dst : memref<16384xf32> to memref<*xf32>

    // Each output element is the sum of 8 ones along dim 0 == 8.
    // CHECK: Unranked Memref base@ = 0x{{[0-9a-f]+}}
    // CHECK-NEXT: [8, 8, 8
    call @printMemrefF32(%dst_cast) : (memref<*xf32>) -> ()
    return
  }
  func.func private @printMemrefF32(%ptr : memref<*xf32>) attributes { llvm.emit_c_interface }
}
