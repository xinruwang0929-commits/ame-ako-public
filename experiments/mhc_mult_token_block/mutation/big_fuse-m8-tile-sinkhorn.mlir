// 【负对照：故意写错的实现，不参与排名】pre_big_fuse M=8：comb 按四个 4×4 象限各自做 softmax 和 Sinkhorn。
// 手写 Ztt v0.6 基线，对应 _mhc_pre_big_fuse 内核。上游 GEMM 的分片结果是输入。
// 本轮实验的 M=8 B=1 基线。父版本是 M=4 的 B=1 基线（历史原始版的逐字节拷贝）。
// 这里只做基线适配，没有优化：固定 mhc_mult=8，N、H、分片数由 memref 传入。
// RMS/pre/Sinkhorn eps=1e-6，post 系数为 2。sinkhorn_repeat=10：首轮行 softmax 加 epsilon、
// 第一次列归一化，再做 9 轮行列归一化。残差输入和 layer_input 使用 BF16 的 i16 原始位模式。
// M=8 的语义依据是 TileKernels 固定提交 36d9e45d 的 _mhc_pre_big_fuse(..., mhc_mult)，
// 上游只保证和测试 mhc_mult=4，见 results/SEMANTICS.md。
// 相对 M=4 的改动：总宽 24 → 80，残差通道 4 → 8，RMS 分母 4H → 8H，pre/post 各两组 4 列，
// comb 从一个 4×4 tile 变成 8×8 矩阵：原值用四个 4×4 tile 做仿射，结果合并进一个 8×8 缓冲，
// 之后的 softmax 和 Sinkhorn 在整个 8×8 缓冲上做，归约覆盖完整的 8 个元素。
!tile = !llvm.target<"riscv.ztt.matrix", f32, 4, 4>

module {
  // Sinkhorn 的普通归一化步骤。首轮行归一化有不同的 epsilon 位置，在主函数单独实现。
  func.func private @normalize_axis(%cm: memref<8x8xf32>, %columns: i1, %eps: f32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %zero = arith.constant 0.0 : f32
    scf.for %i = %c0 to %c8 step %c1 {
      %sum = scf.for %j = %c0 to %c8 step %c1 iter_args(%acc = %zero) -> (f32) {
        %r = arith.select %columns, %j, %i : index
        %c = arith.select %columns, %i, %j : index
        %v = memref.load %cm[%r, %c] : memref<8x8xf32>
        %next = arith.addf %acc, %v : f32
        scf.yield %next : f32
      }
      %den = arith.addf %sum, %eps : f32
      scf.for %j = %c0 to %c8 step %c1 {
        %r = arith.select %columns, %j, %i : index
        %c = arith.select %columns, %i, %j : index
        %v = memref.load %cm[%r, %c] : memref<8x8xf32>
        %q = arith.divf %v, %den : f32
        memref.store %q, %cm[%r, %c] : memref<8x8xf32>
      }
    }
    return
  }

  // 4×4 的归一化步骤（与 M=4 原始版相同），供错误的“四个 4×4 各自归一化”使用。
  func.func private @normalize_axis4(%cm: memref<4x4xf32>, %columns: i1, %eps: f32) {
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
      %mul: memref<?x?x80xf32>, %sq: memref<?x?xf32>, %scale: memref<3xf32>,
      %bias: memref<80xf32>, %residual: memref<?x8x?xi16>, %post: memref<?x8xf32>,
      %comb: memref<?x64xf32>, %layer: memref<?x?xi16>) -> i32 attributes {llvm.emit_c_interface} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c10 = arith.constant 10 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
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
    %splits = memref.dim %mul, %c0 : memref<?x?x80xf32>
    %tokens = memref.dim %mul, %c1 : memref<?x?x80xf32>
    %hidden = memref.dim %residual, %c2 : memref<?x8x?xi16>
    // RMS 分母是 mhc_mult × hidden = 8H。
    %rms_count = arith.muli %hidden, %c8 : index
    %rms_count64 = arith.index_cast %rms_count : index to i64
    %rms_count_f = arith.uitofp %rms_count64 : i64 to f32
    %rows = arith.constant false
    %cols = arith.constant true

    // 复用栈 tile：a、s、b 是乘加的输入，tile 是 AME 乘加结果（4×4），
    // cm 是合并后的 8×8 comb 缓冲，原地执行 softmax 和 Sinkhorn。
    %a = memref.alloca() alignment = 64 : memref<4x4xf32>
    %s = memref.alloca() alignment = 64 : memref<4x4xf32>
    %b = memref.alloca() alignment = 64 : memref<4x4xf32>
    %tile = memref.alloca() alignment = 64 : memref<4x4xf32>
    %cm = memref.alloca() alignment = 64 : memref<8x8xf32>
    %pre = memref.alloca() : memref<8xf32>
    %ai = memref.extract_aligned_pointer_as_index %a : memref<4x4xf32> -> index
    %si = memref.extract_aligned_pointer_as_index %s : memref<4x4xf32> -> index
    %bi = memref.extract_aligned_pointer_as_index %b : memref<4x4xf32> -> index
    %ti = memref.extract_aligned_pointer_as_index %tile : memref<4x4xf32> -> index
    %ci = memref.extract_aligned_pointer_as_index %cm : memref<8x8xf32> -> index
    %a64 = arith.index_cast %ai : index to i64
    %s64 = arith.index_cast %si : index to i64
    %b64 = arith.index_cast %bi : index to i64
    %t64 = arith.index_cast %ti : index to i64
    %c64 = arith.index_cast %ci : index to i64
    %ap = llvm.inttoptr %a64 : i64 to !llvm.ptr
    %sp = llvm.inttoptr %s64 : i64 to !llvm.ptr
    %bp = llvm.inttoptr %b64 : i64 to !llvm.ptr
    %tp = llvm.inttoptr %t64 : i64 to !llvm.ptr
    %cp = llvm.inttoptr %c64 : i64 to !llvm.ptr

    // 只获取一次 AME。所有权失败时返回 1，驱动不会导出输出。
    %owner = ame.acquire %zero64 : (i64) -> i64
    %bit = arith.andi %owner, %mask : i64
    %owned = arith.cmpi ne, %bit, %zero64 : i64
    %status = scf.if %owned -> (i32) {
      scf.for %tok = %c0 to %tokens step %c1 {
        // 对应 TileLang 的分片平方和与 rsqrt(S / (8H) + eps)。
        %sumsq = scf.for %split = %c0 to %splits step %c1 iter_args(%acc = %z) -> (f32) {
          %term = memref.load %sq[%split, %tok] : memref<?x?xf32>
          %next = arith.addf %acc, %term : f32
          scf.yield %next : f32
        }
        %mean = arith.divf %sumsq, %rms_count_f : f32
        %rms_arg = arith.addf %mean, %eps : f32
        %root = llvm.intr.sqrt(%rms_arg) : (f32) -> f32
        %rms = arith.divf %one, %root : f32

        // pre/post：8 个通道分成两组 4 列，共 4 个 4 列组。组 g 的输入列是 4g 到 4g+3，
        // scale 下标是 g / 2（组 0、1 用 scale[0]，组 2、3 用 scale[1]）。tile 只用第 0 行。
        scf.for %group = %c0 to %c4 step %c1 {
          %segment = arith.divui %group, %c2 : index
          %factor = memref.load %scale[%segment] : memref<3xf32>
          %base = arith.muli %group, %c4 : index
          scf.for %r = %c0 to %c4 step %c1 {
            %first = arith.cmpi eq, %r, %c0 : index
            scf.for %c = %c0 to %c4 step %c1 {
              %v, %weight, %offset = scf.if %first -> (f32, f32, f32) {
                %j = arith.addi %base, %c : index
                %sum = scf.for %split = %c0 to %splits step %c1 iter_args(%acc = %z) -> (f32) {
                  %partial = memref.load %mul[%split, %tok, %j] : memref<?x?x80xf32>
                  %next = arith.addf %acc, %partial : f32
                  scf.yield %next : f32
                }
                %normalized = arith.mulf %sum, %rms : f32
                %bias_j = memref.load %bias[%j] : memref<80xf32>
                scf.yield %normalized, %factor, %bias_j : f32, f32, f32
              } else {
                scf.yield %z, %z, %z : f32, f32, f32
              }
              memref.store %v, %a[%r, %c] : memref<4x4xf32>
              memref.store %weight, %s[%r, %c] : memref<4x4xf32>
              memref.store %offset, %b[%r, %c] : memref<4x4xf32>
            }
          }

          // 与 pre_split_mixes 相同的真实 Ztt 路径：配置、三次行主序载入、逐元素乘加、存储。
          %seed = llvm.mlir.undef : !tile
          %cfg = ame.msettyp %seed, %desc : (!tile, i64) -> !tile
          %x = ame.mls.rm %cfg, %ap : (!tile, !llvm.ptr) -> !tile
          %y = ame.mls.rm %cfg, %sp : (!tile, !llvm.ptr) -> !tile
          %bias_tile = ame.mls.rm %cfg, %bp : (!tile, !llvm.ptr) -> !tile
          %product = ame.mmul.ew %cfg, %x, %y : (!tile, !tile, !tile) -> !tile
          %affine = ame.madd.ew %cfg, %product, %bias_tile : (!tile, !tile, !tile) -> !tile
          ame.mss.rm %affine, %tp : (!tile, !llvm.ptr) -> ()

          // 保持原式 exp(-z) 和除法。pre 是内部权重，只有 post 对外写出。
          // 输出通道是（组号 mod 2）× 4 + c。
          %is_pre = arith.cmpi ult, %group, %c2 : index
          %sub = arith.subi %group, %c2 : index
          %half = arith.select %is_pre, %group, %sub : index
          %half_base = arith.muli %half, %c4 : index
          scf.for %c = %c0 to %c4 step %c1 {
            %v = memref.load %tile[%c0, %c] : memref<4x4xf32>
            %neg = arith.subf %z, %v : f32
            %e = math.exp %neg : f32
            %den = arith.addf %one, %e : f32
            %sigmoid = arith.divf %one, %den : f32
            %out_col = arith.addi %half_base, %c : index
            scf.if %is_pre {
              %p = arith.addf %sigmoid, %eps : f32
              memref.store %p, %pre[%out_col] : memref<8xf32>
            } else {
              %q = arith.mulf %sigmoid, %two : f32
              memref.store %q, %post[%tok, %out_col] : memref<?x8xf32>
            }
          }
        }

        // comb：每个 token 一个 8×8 原值矩阵，行主序取 z[16:80]，分成四个 4×4 象限。
        // 象限 (qa, qb) 的元素 (r, c) 是矩阵的 (4qa + r, 4qb + c)，
        // 对应输入列 16 + 32qa + 8r + 4qb + c。四个象限各做一次 tile 乘加。
        %comb_factor = memref.load %scale[%c2] : memref<3xf32>
        scf.for %qa = %c0 to %c2 step %c1 {
          %qa_col = arith.muli %qa, %c32 : index
          scf.for %qb = %c0 to %c2 step %c1 {
            %qb_col = arith.muli %qb, %c4 : index
            scf.for %r = %c0 to %c4 step %c1 {
              %row_part = arith.muli %r, %c8 : index
              %col_part = arith.addi %qa_col, %qb_col : index
              %col_base = arith.addi %col_part, %row_part : index
              scf.for %c = %c0 to %c4 step %c1 {
                %part = arith.addi %col_base, %c : index
                %j = arith.addi %c16, %part : index
                %sum = scf.for %split = %c0 to %splits step %c1 iter_args(%acc = %z) -> (f32) {
                  %partial = memref.load %mul[%split, %tok, %j] : memref<?x?x80xf32>
                  %next = arith.addf %acc, %partial : f32
                  scf.yield %next : f32
                }
                %normalized = arith.mulf %sum, %rms : f32
                %bias_j = memref.load %bias[%j] : memref<80xf32>
                memref.store %normalized, %a[%r, %c] : memref<4x4xf32>
                memref.store %comb_factor, %s[%r, %c] : memref<4x4xf32>
                memref.store %bias_j, %b[%r, %c] : memref<4x4xf32>
              }
            }

            %seed = llvm.mlir.undef : !tile
            %cfg = ame.msettyp %seed, %desc : (!tile, i64) -> !tile
            %x = ame.mls.rm %cfg, %ap : (!tile, !llvm.ptr) -> !tile
            %y = ame.mls.rm %cfg, %sp : (!tile, !llvm.ptr) -> !tile
            %bias_tile = ame.mls.rm %cfg, %bp : (!tile, !llvm.ptr) -> !tile
            %product = ame.mmul.ew %cfg, %x, %y : (!tile, !tile, !tile) -> !tile
            %affine = ame.madd.ew %cfg, %product, %bias_tile : (!tile, !tile, !tile) -> !tile
            ame.mss.rm %affine, %tp : (!tile, !llvm.ptr) -> ()

            // 错误：每个 4×4 象限各自做 softmax 和 Sinkhorn，不合并跨象限的归约。
            %qa_row = arith.muli %qa, %c4 : index
            %qa_row_flat = arith.muli %qa_row, %c8 : index
            scf.for %r = %c0 to %c4 step %c1 {
              %first_value = memref.load %tile[%r, %c0] : memref<4x4xf32>
              %max = scf.for %c = %c1 to %c4 step %c1 iter_args(%acc = %first_value) -> (f32) {
                %v = memref.load %tile[%r, %c] : memref<4x4xf32>
                %next = arith.maximumf %acc, %v : f32
                scf.yield %next : f32
              }
              %sum = scf.for %c = %c0 to %c4 step %c1 iter_args(%acc = %z) -> (f32) {
                %v = memref.load %tile[%r, %c] : memref<4x4xf32>
                %shifted = arith.subf %v, %max : f32
                %e = math.exp %shifted : f32
                memref.store %e, %tile[%r, %c] : memref<4x4xf32>
                %next = arith.addf %acc, %e : f32
                scf.yield %next : f32
              }
              scf.for %c = %c0 to %c4 step %c1 {
                %v = memref.load %tile[%r, %c] : memref<4x4xf32>
                %q = arith.divf %v, %sum : f32
                %next = arith.addf %q, %eps : f32
                memref.store %next, %tile[%r, %c] : memref<4x4xf32>
              }
            }
            func.call @normalize_axis4(%tile, %cols, %eps) : (memref<4x4xf32>, i1, f32) -> ()
            scf.for %round = %c1 to %c10 step %c1 {
              func.call @normalize_axis4(%tile, %rows, %eps) : (memref<4x4xf32>, i1, f32) -> ()
              func.call @normalize_axis4(%tile, %cols, %eps) : (memref<4x4xf32>, i1, f32) -> ()
            }
            scf.for %r = %c0 to %c4 step %c1 {
              %row_part = arith.muli %r, %c8 : index
              scf.for %c = %c0 to %c4 step %c1 {
                %j = arith.addi %qa_row_flat, %row_part : index
                %j2 = arith.addi %j, %qb_col : index
                %j3 = arith.addi %j2, %c : index
                %v = memref.load %tile[%r, %c] : memref<4x4xf32>
                memref.store %v, %comb[%tok, %j3] : memref<?x64xf32>
              }
            }
          }
        }

        // 对应 TileLang 的 pre_apply_mix。每个 hidden 列按 8 个残差通道顺序累加。
        // hidden 使用真实上界 H，因此没有额外的越界读写或输出填充。
        scf.for %h = %c0 to %hidden step %c1 {
          %sum = scf.for %k = %c0 to %c8 step %c1 iter_args(%acc = %z) -> (f32) {
            %bits = memref.load %residual[%tok, %k, %h] : memref<?x8x?xi16>
            %wide = arith.extui %bits : i16 to i32
            %high = arith.shli %wide, %sh16 : i32
            %x = arith.bitcast %high : i32 to f32
            %p = memref.load %pre[%k] : memref<8xf32>
            %product = arith.mulf %p, %x : f32
            %next = arith.addf %acc, %product : f32
            scf.yield %next : f32
          }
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
      ame.release : () -> ()
      scf.yield %i0 : i32
    } else {
      scf.yield %i1 : i32
    }
    return %status : i32
  }
}
