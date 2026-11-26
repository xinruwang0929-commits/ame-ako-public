// Sinkhorn 候选，父版本是直接访存版（pre_big_fuse.step3_direct.mlir）。
// Sinkhorn 第 2–10 轮在 4x4 tile 上做：每次行/列归一化是 归约 → 加 eps → 取倒 → 相乘。
// 归一化顺序、轮数和 epsilon 位置与原始版相同；首轮 softmax 和第一次列归一化保持标量不变。
// 除法变为"取倒再乘"，只影响 comb_mix。
// comb 的结果在描述符为偏移 0、行步长 16、列步长 1 时用 ame.mss.st 直接写回原矩阵，
// 该 token 的一行是连续的 64 字节；其余布局保留带边界检查的标量写出。
// scale/bias tile 的打包仍每个列组一次；块内用两条指令从已打包的缓冲区载入，
// 取代后端对跨循环 tile 的 7 条溢出恢复。每个 AME 操作的 seed 只使用一次。
// pre_apply 的四个通道显式展开，pre 值不再随 hidden 元素重载；
// mul 的分片求和以分片为外循环、四个通道各一个累加器，求和顺序与原始版一致。
// 每个 token 自己的 RMS、分片归约和中间结果都保留。
// 固定 mhc_mult=4，N、H、分片数由 memref 传入。RMS/pre/Sinkhorn eps=1e-6，
// post 系数为 2，Sinkhorn 共 10 轮。残差输入和 layer_input 使用 BF16 的 i16 原始位模式。
!tile = !llvm.target<"riscv.ztt.matrix", f32, 4, 4>

module {
  // Sinkhorn 的普通归一化步骤。首轮行归一化有不同的 epsilon 位置，在主函数单独实现。
  func.func private @normalize_axis(%cm: memref<4x4xf32>, %columns: i1, %eps: f32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %zero = arith.constant 0.0 : f32
    scf.for %i = %c0 to %c4 step %c1 {
      %sum = scf.for %j = %c0 to %c4 step %c1 iter_args(%acc = %zero) -> (f32) {
        %r = arith.select %columns, %j, %i : index
        %c = arith.select %columns, %i, %j : index
        %v = memref.load %cm[%r, %c] : memref<4x4xf32>
        %next = arith.addf %acc, %v : f32
        scf.yield %next : f32
      }
      %den = arith.addf %sum, %eps : f32
      scf.for %j = %c0 to %c4 step %c1 {
        %r = arith.select %columns, %j, %i : index
        %c = arith.select %columns, %i, %j : index
        %v = memref.load %cm[%r, %c] : memref<4x4xf32>
        %q = arith.divf %v, %den : f32
        memref.store %q, %cm[%r, %c] : memref<4x4xf32>
      }
    }
    return
  }

  func.func @pre_big_fuse(
      %mul: memref<?x?x24xf32>, %sq: memref<?x?xf32>, %scale: memref<3xf32>,
      %bias: memref<24xf32>, %residual: memref<?x4x?xi16>, %post: memref<?x4xf32>,
      %comb: memref<?x16xf32>, %layer: memref<?x?xi16>) -> i32 attributes {llvm.emit_c_interface} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c10 = arith.constant 10 : index
    // 每块的 token 数。
    %block = arith.constant 4 : index
    %z = arith.constant 0.0 : f32
    %one = arith.constant 1.0 : f32
    %two = arith.constant 2.0 : f32
    %eps = arith.constant 1.0e-6 : f32
    %i0 = arith.constant 0 : i32
    %i1 = arith.constant 1 : i32
    %mask = arith.constant 1 : i64
    %zero64 = arith.constant 0 : i64
    %desc = arith.constant 540016928 : i64 // FP32，舍入到最近且偶数优先。
    %sh16 = arith.constant 16 : i32
    %round_bias = arith.constant 32767 : i32
    %inf_bits = arith.constant 2139095040 : i32
    %mag_mask = arith.constant 2147483647 : i32
    %quiet = arith.constant 64 : i16
    %splits = memref.dim %mul, %c0 : memref<?x?x24xf32>
    %tokens = memref.dim %mul, %c1 : memref<?x?x24xf32>
    %hidden = memref.dim %residual, %c2 : memref<?x4x?xi16>
    %rms_count = arith.muli %hidden, %c4 : index
    %rms_count64 = arith.index_cast %rms_count : index to i64
    %rms_count_f = arith.uitofp %rms_count64 : i64 to f32
    %rows = arith.constant false
    %cols = arith.constant true

    // comb 直接写出的合法性检查，每次调用只做一次。
    // 条件：偏移为 0，行步长为 16 个元素（64 字节），列步长为 1；元素对齐由类型保证为 4 字节。
    // 满足时第 tok 行恰好是从 base + tok*64 起的连续 64 字节，tok < tokens 由循环上界保证。
    %c16 = arith.constant 16 : index
    %comb_base, %comb_off, %comb_dim0, %comb_dim1, %comb_st0, %comb_st1 = memref.extract_strided_metadata %comb : memref<?x16xf32> -> memref<f32>, index, index, index, index, index
    %comb_off_ok = arith.cmpi eq, %comb_off, %c0 : index
    %comb_st0_ok = arith.cmpi eq, %comb_st0, %c16 : index
    %comb_st1_ok = arith.cmpi eq, %comb_st1, %c1 : index
    %comb_ok1 = arith.andi %comb_off_ok, %comb_st0_ok : i1
    %comb_direct = arith.andi %comb_ok1, %comb_st1_ok : i1
    %comb_bi = memref.extract_aligned_pointer_as_index %comb_base : memref<f32> -> index
    // 一行 16 个 FP32 的字节数，以及 mss.st 四个 16 字节段之间的字节步长。
    %comb_row_bytes = arith.constant 64 : index
    %comb_seg_stride = arith.constant 16 : i64

    // 复用四个栈 tile。s 和 b 在每个列组开头打包一次，a 和 cm 在块内使用。
    // 块内每个 token 的 RMS 和 pre 值各占一行。
    %a = memref.alloca() alignment = 64 : memref<4x4xf32>
    %s = memref.alloca() alignment = 64 : memref<4x4xf32>
    %b = memref.alloca() alignment = 64 : memref<4x4xf32>
    %cm = memref.alloca() alignment = 64 : memref<4x4xf32>
    // epsilon tile：Sinkhorn 第 2–10 轮在 tile 上使用，每次调用填充一次。
    %epb = memref.alloca() alignment = 64 : memref<4x4xf32>
    %pre = memref.alloca() alignment = 16 : memref<4x4xf32>
    %rms_blk = memref.alloca() alignment = 16 : memref<4xf32>
    %ai = memref.extract_aligned_pointer_as_index %a : memref<4x4xf32> -> index
    %si = memref.extract_aligned_pointer_as_index %s : memref<4x4xf32> -> index
    %bi = memref.extract_aligned_pointer_as_index %b : memref<4x4xf32> -> index
    %ci = memref.extract_aligned_pointer_as_index %cm : memref<4x4xf32> -> index
    %a64 = arith.index_cast %ai : index to i64
    %s64 = arith.index_cast %si : index to i64
    %b64 = arith.index_cast %bi : index to i64
    %c64 = arith.index_cast %ci : index to i64
    %ap = llvm.inttoptr %a64 : i64 to !llvm.ptr
    %sp = llvm.inttoptr %s64 : i64 to !llvm.ptr
    %bp = llvm.inttoptr %b64 : i64 to !llvm.ptr
    %cp = llvm.inttoptr %c64 : i64 to !llvm.ptr
    %epi = memref.extract_aligned_pointer_as_index %epb : memref<4x4xf32> -> index
    %ep64 = arith.index_cast %epi : index to i64
    %ep = llvm.inttoptr %ep64 : i64 to !llvm.ptr

    // 只获取一次 AME。所有权失败时返回 1，驱动不会导出输出。
    %owner = ame.acquire %zero64 : (i64) -> i64
    %bit = arith.andi %owner, %mask : i64
    %owned = arith.cmpi ne, %bit, %zero64 : i64
    %status = scf.if %owned -> (i32) {
      // epsilon tile 的 16 个元素都是 eps。
      scf.for %er = %c0 to %c4 step %c1 {
        scf.for %ec = %c0 to %c4 step %c1 {
          memref.store %eps, %epb[%er, %ec] : memref<4x4xf32>
        }
      }
      // 列组循环在最外层：scale/bias tile 只依赖列组，每个列组打包一次。
      scf.for %group = %c0 to %c3 step %c1 {
        %factor = memref.load %scale[%group] : memref<3xf32>
        %is_comb = arith.cmpi eq, %group, %c2 : index
        %base = arith.muli %group, %c4 : index

        // scale tile 的 16 个元素都是该组的系数。bias tile 在 comb 组按原始下标铺满，
        // 在 pre/post 组每行都是该组的 4 个偏置；超出 valid 的行不会被读取。
        scf.for %r = %c0 to %c4 step %c1 {
          %row_base = arith.muli %r, %c4 : index
          scf.for %c = %c0 to %c4 step %c1 {
            %col_in_group = arith.addi %row_base, %c : index
            %col = arith.select %is_comb, %col_in_group, %c : index
            %j = arith.addi %base, %col : index
            %bias_j = memref.load %bias[%j] : memref<24xf32>
            memref.store %factor, %s[%r, %c] : memref<4x4xf32>
            memref.store %bias_j, %b[%r, %c] : memref<4x4xf32>
          }
        }
        // 每块处理 4 个 token，最后一块可能只剩 1、2 或 3 个。
        scf.for %t0 = %c0 to %tokens step %block {
          %left = arith.subi %tokens, %t0 : index
          %valid = arith.minsi %left, %block : index
          scf.if %is_comb {
            // comb：块内每个 token 一个完整的 4x4 tile，16 列按原始下标铺满。
            scf.for %ti = %c0 to %valid step %c1 {
              %tok = arith.addi %t0, %ti : index
              // 该 token 自己的 RMS：分片平方和与 rsqrt(S / (4H) + eps)。
              %sumsq = scf.for %split = %c0 to %splits step %c1 iter_args(%acc = %z) -> (f32) {
                %term = memref.load %sq[%split, %tok] : memref<?x?xf32>
                %next = arith.addf %acc, %term : f32
                scf.yield %next : f32
              }
              %mean = arith.divf %sumsq, %rms_count_f : f32
              %rms_arg = arith.addf %mean, %eps : f32
              %root = llvm.intr.sqrt(%rms_arg) : (f32) -> f32
              %rms = arith.divf %one, %root : f32
              // 块内只打包输入 tile。每行四个通道各一个累加器，按分片顺序相加，
              // 每个通道的求和顺序与原始版一致。
              scf.for %r = %c0 to %c4 step %c1 {
                %row_base = arith.muli %r, %c4 : index
                %j0 = arith.addi %base, %row_base : index
                %j1 = arith.addi %j0, %c1 : index
                %j2 = arith.addi %j0, %c2 : index
                %j3 = arith.addi %j0, %c3 : index
                %s0, %s1, %s2, %s3 = scf.for %split = %c0 to %splits step %c1
                    iter_args(%a0 = %z, %a1 = %z, %a2 = %z, %a3 = %z) -> (f32, f32, f32, f32) {
                  %p0 = memref.load %mul[%split, %tok, %j0] : memref<?x?x24xf32>
                  %p1 = memref.load %mul[%split, %tok, %j1] : memref<?x?x24xf32>
                  %p2 = memref.load %mul[%split, %tok, %j2] : memref<?x?x24xf32>
                  %p3 = memref.load %mul[%split, %tok, %j3] : memref<?x?x24xf32>
                  %n0 = arith.addf %a0, %p0 : f32
                  %n1 = arith.addf %a1, %p1 : f32
                  %n2 = arith.addf %a2, %p2 : f32
                  %n3 = arith.addf %a3, %p3 : f32
                  scf.yield %n0, %n1, %n2, %n3 : f32, f32, f32, f32
                }
                %v0 = arith.mulf %s0, %rms : f32
                %v1 = arith.mulf %s1, %rms : f32
                %v2 = arith.mulf %s2, %rms : f32
                %v3 = arith.mulf %s3, %rms : f32
                memref.store %v0, %a[%r, %c0] : memref<4x4xf32>
                memref.store %v1, %a[%r, %c1] : memref<4x4xf32>
                memref.store %v2, %a[%r, %c2] : memref<4x4xf32>
                memref.store %v3, %a[%r, %c3] : memref<4x4xf32>
              }

              // 每个操作的 seed 只用一次：输入、scale、bias 各用一个新的类型 seed 载入，
              // 乘积作为加法的 seed，后端不再插入 tile 拷贝。
              %u_x = llvm.mlir.undef : !tile
              %cfg_x = ame.msettyp %u_x, %desc : (!tile, i64) -> !tile
              %x = ame.mls.rm %cfg_x, %ap : (!tile, !llvm.ptr) -> !tile
              %u_s = llvm.mlir.undef : !tile
              %cfg_s = ame.msettyp %u_s, %desc : (!tile, i64) -> !tile
              %s_tile = ame.mls.rm %cfg_s, %sp : (!tile, !llvm.ptr) -> !tile
              %u_p = llvm.mlir.undef : !tile
              %cfg_p = ame.msettyp %u_p, %desc : (!tile, i64) -> !tile
              %product = ame.mmul.ew %cfg_p, %x, %s_tile : (!tile, !tile, !tile) -> !tile
              %u_b = llvm.mlir.undef : !tile
              %cfg_b = ame.msettyp %u_b, %desc : (!tile, i64) -> !tile
              %b_tile = ame.mls.rm %cfg_b, %bp : (!tile, !llvm.ptr) -> !tile
              %affine = ame.madd.ew %product, %product, %b_tile : (!tile, !tile, !tile) -> !tile
              ame.mss.rm %affine, %cp : (!tile, !llvm.ptr) -> ()

              // Sinkhorn 首轮：稳定行 softmax 后加 epsilon，再做带 epsilon 的列归一化。
              scf.for %r = %c0 to %c4 step %c1 {
                %first_value = memref.load %cm[%r, %c0] : memref<4x4xf32>
                %max = scf.for %c = %c1 to %c4 step %c1 iter_args(%acc = %first_value) -> (f32) {
                  %v = memref.load %cm[%r, %c] : memref<4x4xf32>
                  %next = arith.maximumf %acc, %v : f32
                  scf.yield %next : f32
                }
                %sum = scf.for %c = %c0 to %c4 step %c1 iter_args(%acc = %z) -> (f32) {
                  %v = memref.load %cm[%r, %c] : memref<4x4xf32>
                  %shifted = arith.subf %v, %max : f32
                  %e = math.exp %shifted : f32
                  memref.store %e, %cm[%r, %c] : memref<4x4xf32>
                  %next = arith.addf %acc, %e : f32
                  scf.yield %next : f32
                }
                scf.for %c = %c0 to %c4 step %c1 {
                  %v = memref.load %cm[%r, %c] : memref<4x4xf32>
                  %q = arith.divf %v, %sum : f32
                  %next = arith.addf %q, %eps : f32
                  memref.store %next, %cm[%r, %c] : memref<4x4xf32>
                }
              }
              func.call @normalize_axis(%cm, %cols, %eps) : (memref<4x4xf32>, i1, f32) -> ()
              // 剩余九轮按行、列交替归一化，在 tile 上完成。epsilon 在分母内：v × 1/(sum + eps)。
              // 每个 tile 操作的 seed 只用一次；eps tile 作为操作数在九轮之间保持不变。
              %u_t = llvm.mlir.undef : !tile
              %cfg_t = ame.msettyp %u_t, %desc : (!tile, i64) -> !tile
              %m_in = ame.mls.rm %cfg_t, %cp : (!tile, !llvm.ptr) -> !tile
              %u_e = llvm.mlir.undef : !tile
              %cfg_e = ame.msettyp %u_e, %desc : (!tile, i64) -> !tile
              %eps_tile = ame.mls.rm %cfg_e, %ep : (!tile, !llvm.ptr) -> !tile
              // 第 2 轮的行归一化。
              %u_1r = llvm.mlir.undef : !tile
              %cfg_1r = ame.msettyp %u_1r, %desc : (!tile, i64) -> !tile
              %sum_1r = ame.mreduceadd.row %cfg_1r, %m_in : (!tile, !tile) -> !tile
              %den_1r = ame.madd.ew %sum_1r, %sum_1r, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_1r = ame.mrec.ew %den_1r, %den_1r : (!tile, !tile) -> !tile
              %out_1r = ame.mmul.ew %inv_1r, %m_in, %inv_1r : (!tile, !tile, !tile) -> !tile
              // 第 2 轮的列归一化。
              %u_1c = llvm.mlir.undef : !tile
              %cfg_1c = ame.msettyp %u_1c, %desc : (!tile, i64) -> !tile
              %sum_1c = ame.mreduceadd.col %cfg_1c, %out_1r : (!tile, !tile) -> !tile
              %den_1c = ame.madd.ew %sum_1c, %sum_1c, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_1c = ame.mrec.ew %den_1c, %den_1c : (!tile, !tile) -> !tile
              %out_1c = ame.mmul.ew %inv_1c, %out_1r, %inv_1c : (!tile, !tile, !tile) -> !tile
              // 第 3 轮的行归一化。
              %u_2r = llvm.mlir.undef : !tile
              %cfg_2r = ame.msettyp %u_2r, %desc : (!tile, i64) -> !tile
              %sum_2r = ame.mreduceadd.row %cfg_2r, %out_1c : (!tile, !tile) -> !tile
              %den_2r = ame.madd.ew %sum_2r, %sum_2r, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_2r = ame.mrec.ew %den_2r, %den_2r : (!tile, !tile) -> !tile
              %out_2r = ame.mmul.ew %inv_2r, %out_1c, %inv_2r : (!tile, !tile, !tile) -> !tile
              // 第 3 轮的列归一化。
              %u_2c = llvm.mlir.undef : !tile
              %cfg_2c = ame.msettyp %u_2c, %desc : (!tile, i64) -> !tile
              %sum_2c = ame.mreduceadd.col %cfg_2c, %out_2r : (!tile, !tile) -> !tile
              %den_2c = ame.madd.ew %sum_2c, %sum_2c, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_2c = ame.mrec.ew %den_2c, %den_2c : (!tile, !tile) -> !tile
              %out_2c = ame.mmul.ew %inv_2c, %out_2r, %inv_2c : (!tile, !tile, !tile) -> !tile
              // 第 4 轮的行归一化。
              %u_3r = llvm.mlir.undef : !tile
              %cfg_3r = ame.msettyp %u_3r, %desc : (!tile, i64) -> !tile
              %sum_3r = ame.mreduceadd.row %cfg_3r, %out_2c : (!tile, !tile) -> !tile
              %den_3r = ame.madd.ew %sum_3r, %sum_3r, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_3r = ame.mrec.ew %den_3r, %den_3r : (!tile, !tile) -> !tile
              %out_3r = ame.mmul.ew %inv_3r, %out_2c, %inv_3r : (!tile, !tile, !tile) -> !tile
              // 第 4 轮的列归一化。
              %u_3c = llvm.mlir.undef : !tile
              %cfg_3c = ame.msettyp %u_3c, %desc : (!tile, i64) -> !tile
              %sum_3c = ame.mreduceadd.col %cfg_3c, %out_3r : (!tile, !tile) -> !tile
              %den_3c = ame.madd.ew %sum_3c, %sum_3c, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_3c = ame.mrec.ew %den_3c, %den_3c : (!tile, !tile) -> !tile
              %out_3c = ame.mmul.ew %inv_3c, %out_3r, %inv_3c : (!tile, !tile, !tile) -> !tile
              // 第 5 轮的行归一化。
              %u_4r = llvm.mlir.undef : !tile
              %cfg_4r = ame.msettyp %u_4r, %desc : (!tile, i64) -> !tile
              %sum_4r = ame.mreduceadd.row %cfg_4r, %out_3c : (!tile, !tile) -> !tile
              %den_4r = ame.madd.ew %sum_4r, %sum_4r, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_4r = ame.mrec.ew %den_4r, %den_4r : (!tile, !tile) -> !tile
              %out_4r = ame.mmul.ew %inv_4r, %out_3c, %inv_4r : (!tile, !tile, !tile) -> !tile
              // 第 5 轮的列归一化。
              %u_4c = llvm.mlir.undef : !tile
              %cfg_4c = ame.msettyp %u_4c, %desc : (!tile, i64) -> !tile
              %sum_4c = ame.mreduceadd.col %cfg_4c, %out_4r : (!tile, !tile) -> !tile
              %den_4c = ame.madd.ew %sum_4c, %sum_4c, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_4c = ame.mrec.ew %den_4c, %den_4c : (!tile, !tile) -> !tile
              %out_4c = ame.mmul.ew %inv_4c, %out_4r, %inv_4c : (!tile, !tile, !tile) -> !tile
              // 第 6 轮的行归一化。
              %u_5r = llvm.mlir.undef : !tile
              %cfg_5r = ame.msettyp %u_5r, %desc : (!tile, i64) -> !tile
              %sum_5r = ame.mreduceadd.row %cfg_5r, %out_4c : (!tile, !tile) -> !tile
              %den_5r = ame.madd.ew %sum_5r, %sum_5r, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_5r = ame.mrec.ew %den_5r, %den_5r : (!tile, !tile) -> !tile
              %out_5r = ame.mmul.ew %inv_5r, %out_4c, %inv_5r : (!tile, !tile, !tile) -> !tile
              // 第 6 轮的列归一化。
              %u_5c = llvm.mlir.undef : !tile
              %cfg_5c = ame.msettyp %u_5c, %desc : (!tile, i64) -> !tile
              %sum_5c = ame.mreduceadd.col %cfg_5c, %out_5r : (!tile, !tile) -> !tile
              %den_5c = ame.madd.ew %sum_5c, %sum_5c, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_5c = ame.mrec.ew %den_5c, %den_5c : (!tile, !tile) -> !tile
              %out_5c = ame.mmul.ew %inv_5c, %out_5r, %inv_5c : (!tile, !tile, !tile) -> !tile
              // 第 7 轮的行归一化。
              %u_6r = llvm.mlir.undef : !tile
              %cfg_6r = ame.msettyp %u_6r, %desc : (!tile, i64) -> !tile
              %sum_6r = ame.mreduceadd.row %cfg_6r, %out_5c : (!tile, !tile) -> !tile
              %den_6r = ame.madd.ew %sum_6r, %sum_6r, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_6r = ame.mrec.ew %den_6r, %den_6r : (!tile, !tile) -> !tile
              %out_6r = ame.mmul.ew %inv_6r, %out_5c, %inv_6r : (!tile, !tile, !tile) -> !tile
              // 第 7 轮的列归一化。
              %u_6c = llvm.mlir.undef : !tile
              %cfg_6c = ame.msettyp %u_6c, %desc : (!tile, i64) -> !tile
              %sum_6c = ame.mreduceadd.col %cfg_6c, %out_6r : (!tile, !tile) -> !tile
              %den_6c = ame.madd.ew %sum_6c, %sum_6c, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_6c = ame.mrec.ew %den_6c, %den_6c : (!tile, !tile) -> !tile
              %out_6c = ame.mmul.ew %inv_6c, %out_6r, %inv_6c : (!tile, !tile, !tile) -> !tile
              // 第 8 轮的行归一化。
              %u_7r = llvm.mlir.undef : !tile
              %cfg_7r = ame.msettyp %u_7r, %desc : (!tile, i64) -> !tile
              %sum_7r = ame.mreduceadd.row %cfg_7r, %out_6c : (!tile, !tile) -> !tile
              %den_7r = ame.madd.ew %sum_7r, %sum_7r, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_7r = ame.mrec.ew %den_7r, %den_7r : (!tile, !tile) -> !tile
              %out_7r = ame.mmul.ew %inv_7r, %out_6c, %inv_7r : (!tile, !tile, !tile) -> !tile
              // 第 8 轮的列归一化。
              %u_7c = llvm.mlir.undef : !tile
              %cfg_7c = ame.msettyp %u_7c, %desc : (!tile, i64) -> !tile
              %sum_7c = ame.mreduceadd.col %cfg_7c, %out_7r : (!tile, !tile) -> !tile
              %den_7c = ame.madd.ew %sum_7c, %sum_7c, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_7c = ame.mrec.ew %den_7c, %den_7c : (!tile, !tile) -> !tile
              %out_7c = ame.mmul.ew %inv_7c, %out_7r, %inv_7c : (!tile, !tile, !tile) -> !tile
              // 第 9 轮的行归一化。
              %u_8r = llvm.mlir.undef : !tile
              %cfg_8r = ame.msettyp %u_8r, %desc : (!tile, i64) -> !tile
              %sum_8r = ame.mreduceadd.row %cfg_8r, %out_7c : (!tile, !tile) -> !tile
              %den_8r = ame.madd.ew %sum_8r, %sum_8r, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_8r = ame.mrec.ew %den_8r, %den_8r : (!tile, !tile) -> !tile
              %out_8r = ame.mmul.ew %inv_8r, %out_7c, %inv_8r : (!tile, !tile, !tile) -> !tile
              // 第 9 轮的列归一化。
              %u_8c = llvm.mlir.undef : !tile
              %cfg_8c = ame.msettyp %u_8c, %desc : (!tile, i64) -> !tile
              %sum_8c = ame.mreduceadd.col %cfg_8c, %out_8r : (!tile, !tile) -> !tile
              %den_8c = ame.madd.ew %sum_8c, %sum_8c, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_8c = ame.mrec.ew %den_8c, %den_8c : (!tile, !tile) -> !tile
              %out_8c = ame.mmul.ew %inv_8c, %out_8r, %inv_8c : (!tile, !tile, !tile) -> !tile
              // 第 10 轮的行归一化。
              %u_9r = llvm.mlir.undef : !tile
              %cfg_9r = ame.msettyp %u_9r, %desc : (!tile, i64) -> !tile
              %sum_9r = ame.mreduceadd.row %cfg_9r, %out_8c : (!tile, !tile) -> !tile
              %den_9r = ame.madd.ew %sum_9r, %sum_9r, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_9r = ame.mrec.ew %den_9r, %den_9r : (!tile, !tile) -> !tile
              %out_9r = ame.mmul.ew %inv_9r, %out_8c, %inv_9r : (!tile, !tile, !tile) -> !tile
              // 第 10 轮的列归一化。
              %u_9c = llvm.mlir.undef : !tile
              %cfg_9c = ame.msettyp %u_9c, %desc : (!tile, i64) -> !tile
              %sum_9c = ame.mreduceadd.col %cfg_9c, %out_9r : (!tile, !tile) -> !tile
              %den_9c = ame.madd.ew %sum_9c, %sum_9c, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_9c = ame.mrec.ew %den_9c, %den_9c : (!tile, !tile) -> !tile
              %out_9c = ame.mmul.ew %inv_9c, %out_9r, %inv_9c : (!tile, !tile, !tile) -> !tile
              // 最后一个 tile：%out_9c。
              scf.if %comb_direct {
                // 地址、偏移、步长、对齐和边界已在调用开始时核对：这里只写该 token 的 64 字节。
                %comb_off_bytes = arith.muli %tok, %comb_row_bytes : index
                %comb_addr = arith.addi %comb_bi, %comb_off_bytes : index
                %comb_addr64 = arith.index_cast %comb_addr : index to i64
                %comb_ptr = llvm.inttoptr %comb_addr64 : i64 to !llvm.ptr
                ame.mss.st %out_9c, %comb_ptr, %comb_seg_stride : (!tile, !llvm.ptr, i64) -> ()
              } else {
                // 其余布局：先把 tile 写回栈，再用原来带边界检查语义的标量循环写出。
                ame.mss.rm %out_9c, %cp : (!tile, !llvm.ptr) -> ()
                scf.for %r = %c0 to %c4 step %c1 {
                  %row_base = arith.muli %r, %c4 : index
                  scf.for %c = %c0 to %c4 step %c1 {
                    %j = arith.addi %row_base, %c : index
                    %v = memref.load %cm[%r, %c] : memref<4x4xf32>
                    memref.store %v, %comb[%tok, %j] : memref<?x16xf32>
                  }
                }
              }
            }
          } else {
            // pre/post：块内每个 token 自己的 RMS，按行保存。
            scf.for %r = %c0 to %valid step %c1 {
              %t = arith.addi %t0, %r : index
              %sumsq = scf.for %split = %c0 to %splits step %c1 iter_args(%acc = %z) -> (f32) {
                %term = memref.load %sq[%split, %t] : memref<?x?xf32>
                %next = arith.addf %acc, %term : f32
                scf.yield %next : f32
              }
              %mean = arith.divf %sumsq, %rms_count_f : f32
              %rms_arg = arith.addf %mean, %eps : f32
              %root = llvm.intr.sqrt(%rms_arg) : (f32) -> f32
              %rms = arith.divf %one, %root : f32
              memref.store %rms, %rms_blk[%r] : memref<4xf32>
            }

            // tile 的第 r 行是块内第 r 个 token，只使用第 base 到 base+3 列。
            // 超出 valid 的行与原始版一样填零。
            %j1 = arith.addi %base, %c1 : index
            %j2 = arith.addi %base, %c2 : index
            %j3 = arith.addi %base, %c3 : index
            scf.for %r = %c0 to %c4 step %c1 {
              %row_active = arith.cmpi slt, %r, %valid : index
              %tok = arith.addi %t0, %r : index
              %rms = memref.load %rms_blk[%r] : memref<4xf32>
              scf.if %row_active {
                %s0, %s1, %s2, %s3 = scf.for %split = %c0 to %splits step %c1
                    iter_args(%a0 = %z, %a1 = %z, %a2 = %z, %a3 = %z) -> (f32, f32, f32, f32) {
                  %p0 = memref.load %mul[%split, %tok, %base] : memref<?x?x24xf32>
                  %p1 = memref.load %mul[%split, %tok, %j1] : memref<?x?x24xf32>
                  %p2 = memref.load %mul[%split, %tok, %j2] : memref<?x?x24xf32>
                  %p3 = memref.load %mul[%split, %tok, %j3] : memref<?x?x24xf32>
                  %n0 = arith.addf %a0, %p0 : f32
                  %n1 = arith.addf %a1, %p1 : f32
                  %n2 = arith.addf %a2, %p2 : f32
                  %n3 = arith.addf %a3, %p3 : f32
                  scf.yield %n0, %n1, %n2, %n3 : f32, f32, f32, f32
                }
                %v0 = arith.mulf %s0, %rms : f32
                %v1 = arith.mulf %s1, %rms : f32
                %v2 = arith.mulf %s2, %rms : f32
                %v3 = arith.mulf %s3, %rms : f32
                memref.store %v0, %a[%r, %c0] : memref<4x4xf32>
                memref.store %v1, %a[%r, %c1] : memref<4x4xf32>
                memref.store %v2, %a[%r, %c2] : memref<4x4xf32>
                memref.store %v3, %a[%r, %c3] : memref<4x4xf32>
              } else {
                memref.store %z, %a[%r, %c0] : memref<4x4xf32>
                memref.store %z, %a[%r, %c1] : memref<4x4xf32>
                memref.store %z, %a[%r, %c2] : memref<4x4xf32>
                memref.store %z, %a[%r, %c3] : memref<4x4xf32>
              }
            }

            %u_x = llvm.mlir.undef : !tile
            %cfg_x = ame.msettyp %u_x, %desc : (!tile, i64) -> !tile
            %x = ame.mls.rm %cfg_x, %ap : (!tile, !llvm.ptr) -> !tile
            %u_s = llvm.mlir.undef : !tile
            %cfg_s = ame.msettyp %u_s, %desc : (!tile, i64) -> !tile
            %s_tile = ame.mls.rm %cfg_s, %sp : (!tile, !llvm.ptr) -> !tile
            %u_p = llvm.mlir.undef : !tile
            %cfg_p = ame.msettyp %u_p, %desc : (!tile, i64) -> !tile
            %product = ame.mmul.ew %cfg_p, %x, %s_tile : (!tile, !tile, !tile) -> !tile
            %u_b = llvm.mlir.undef : !tile
            %cfg_b = ame.msettyp %u_b, %desc : (!tile, i64) -> !tile
            %b_tile = ame.mls.rm %cfg_b, %bp : (!tile, !llvm.ptr) -> !tile
            %affine = ame.madd.ew %product, %product, %b_tile : (!tile, !tile, !tile) -> !tile
            ame.mss.rm %affine, %cp : (!tile, !llvm.ptr) -> ()

            // 保持原式 exp(-z) 和除法。pre 是内部权重，只有 post 对外写出。
            // 每个有效行对应一个 token。
            %is_pre = arith.cmpi eq, %group, %c0 : index
            scf.for %r = %c0 to %valid step %c1 {
              %tok = arith.addi %t0, %r : index
              scf.for %c = %c0 to %c4 step %c1 {
                %v = memref.load %cm[%r, %c] : memref<4x4xf32>
                %neg = arith.subf %z, %v : f32
                %e = math.exp %neg : f32
                %den = arith.addf %one, %e : f32
                %sigmoid = arith.divf %one, %den : f32
                scf.if %is_pre {
                  %p = arith.addf %sigmoid, %eps : f32
                  memref.store %p, %pre[%r, %c] : memref<4x4xf32>
                } else {
                  %q = arith.mulf %sigmoid, %two : f32
                  memref.store %q, %post[%tok, %c] : memref<?x4xf32>
                }
              }
            }

            // 对应 TileLang 的 pre_apply_mix。pre 组算出本块的 pre 后立即对块内每个 token 各做一次。
            // 每个 hidden 列按残差通道顺序累加，hidden 使用真实上界 H。
            scf.if %is_pre {
              scf.for %r = %c0 to %valid step %c1 {
                %tok = arith.addi %t0, %r : index
                // 该 token 的四个 pre 值在 h 循环外载入一次，不再随 hidden 元素重载。
                %p0 = memref.load %pre[%r, %c0] : memref<4x4xf32>
                %p1 = memref.load %pre[%r, %c1] : memref<4x4xf32>
                %p2 = memref.load %pre[%r, %c2] : memref<4x4xf32>
                %p3 = memref.load %pre[%r, %c3] : memref<4x4xf32>
                scf.for %h = %c0 to %hidden step %c1 {
                  // 四个通道显式展开，累加顺序与原始版一致。
                  %bits0 = memref.load %residual[%tok, %c0, %h] : memref<?x4x?xi16>
                  %bits1 = memref.load %residual[%tok, %c1, %h] : memref<?x4x?xi16>
                  %bits2 = memref.load %residual[%tok, %c2, %h] : memref<?x4x?xi16>
                  %bits3 = memref.load %residual[%tok, %c3, %h] : memref<?x4x?xi16>
                  %wide0 = arith.extui %bits0 : i16 to i32
                  %wide1 = arith.extui %bits1 : i16 to i32
                  %wide2 = arith.extui %bits2 : i16 to i32
                  %wide3 = arith.extui %bits3 : i16 to i32
                  // BF16 的 i16 原始位模式左移 16 位成为 FP32 的位模式。
                  %hi0 = arith.shli %wide0, %sh16 : i32
                  %hi1 = arith.shli %wide1, %sh16 : i32
                  %hi2 = arith.shli %wide2, %sh16 : i32
                  %hi3 = arith.shli %wide3, %sh16 : i32
                  %x0 = arith.bitcast %hi0 : i32 to f32
                  %x1 = arith.bitcast %hi1 : i32 to f32
                  %x2 = arith.bitcast %hi2 : i32 to f32
                  %x3 = arith.bitcast %hi3 : i32 to f32
                  %m0 = arith.mulf %p0, %x0 : f32
                  %m1 = arith.mulf %p1, %x1 : f32
                  %m2 = arith.mulf %p2, %x2 : f32
                  %m3 = arith.mulf %p3, %x3 : f32
                  %acc1 = arith.addf %z, %m0 : f32
                  %acc2 = arith.addf %acc1, %m1 : f32
                  %acc3 = arith.addf %acc2, %m2 : f32
                  %sum = arith.addf %acc3, %m3 : f32
                  // FP32 → BF16：加 0x7fff 及截断位的最低位，落实最近偶数舍入。
                  // NaN 单独保留其类别并置 quiet 位，避免截断后变成无穷。
                  %bits = arith.bitcast %sum : f32 to i32
                  %mag = arith.andi %bits, %mag_mask : i32
                  %nan = arith.cmpi ugt, %mag, %inf_bits : i32
                  %upper = arith.shrui %bits, %sh16 : i32
                  %lsb = arith.andi %upper, %i1 : i32
                  %delta = arith.addi %round_bias, %lsb : i32
                  %rounded = arith.addi %bits, %delta : i32
                  %rounded_high = arith.shrui %rounded, %sh16 : i32
                  %bf = arith.trunci %rounded_high : i32 to i16
                  %raw = arith.trunci %upper : i32 to i16
                  %qnan = arith.ori %raw, %quiet : i16
                  %out = arith.select %nan, %qnan, %bf : i16
                  memref.store %out, %layer[%tok, %h] : memref<?x?xi16>
                }
              }
            }
          }
        }
      }
      ame.release : () -> ()
      scf.yield %i0 : i32
    } else {
      scf.yield %i1 : i32
    }
    return %status : i32
  }
}
