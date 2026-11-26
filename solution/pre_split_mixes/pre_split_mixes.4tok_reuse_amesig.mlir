// Handwritten Ztt v0.6 baseline for the TileLang FP32 specialization.
// Matrix arithmetic stays in AME. SCF/MemRef handle packing and tail bounds.
// 对应 TileLang 前向算子的 FP32 特化：mhc_mult=4、每块 4 个 token。
// 输入 24 列依次分给 pre（0–3）、post（4–7）、comb（8–23）。
// !tile 表示一个 4×4 FP32 矩阵寄存器值，暂存内存由下方 memref 表示。
// 方案 4 加局部改动 1：在方案 4（4-token 分块加 tile 复用）之上，只改 sigmoid 的计算方式。
// 第 0、1 组不再逐元素调用 expf，而是把 sigmoid 整块放到 AME 逐元素指令上：
//   t = z × (−log2 e)，e = 2^t，d = 1 + e，s = 1 / d
// 分别对应 mmul.ew、mexp2.ew、madd.ew、mrec.ew。pre 的 + epsilon 和 post 的 × 2 在标量拷贝里做。
// 数学上仍是 1 / (1 + exp(−z))，数值上与 expf 版有舍入级别的差异，由 MutaKernel 判据检验。
!tile = !llvm.target<"riscv.ztt.matrix", f32, 4, 4>

module {
  // 三个输入依次是 input_mixes、mhc_scale、mhc_base，三个输出对应 TileLang 的三组 mix。
  // 动态首维是 token 数 N。LLVM 转换根据属性生成 C 包装，i32 用于将获取 AME 的状态传给驱动。
  func.func @pre_split_mixes(
      %x: memref<?x24xf32>, %scales: memref<3xf32>, %bias: memref<24xf32>,
      %pre: memref<?x4xf32>, %post: memref<?x4xf32>,
      %comb: memref<?x16xf32>) -> i32 attributes {llvm.emit_c_interface} {
    // 索引常量用于循环、块大小和 tile 尺寸。输入 24 列按每组 4 列分为 6 组。
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c6 = arith.constant 6 : index
    // 浮点常量分别用于填零、常量 tile、post 系数及 pre 的 epsilon。
    %f0 = arith.constant 0.0 : f32
    %f1 = arith.constant 1.0 : f32
    %f2 = arith.constant 2.0 : f32
    %eps = arith.constant 1.0e-6 : f32
    // −log2(e) 的 FP32 舍入值， sigmoid 的指数换底系数。
    %flog = arith.constant -1.4426950408889634 : f32
    // i64 常量用于检查 AME 所有权位，i32 常量是返回给 C 驱动的状态。
    %zero64 = arith.constant 0 : i64
    %one64 = arith.constant 1 : i64
    %ok = arith.constant 0 : i32
    %fail = arith.constant 1 : i32
    // FP32, round-to-nearest-even descriptor, ZTT_DTYPE_FP32_RNE.
    %desc = arith.constant 540016928 : i64
    // 从输入 memref 的第 0 维读取运行时 token 数。
    %n = memref.dim %x, %c0 : memref<?x24xf32>

    // 六块 64 字节对齐的栈暂存区：输入、广播后的 scale、bias、结果，以及两个常量 tile。
    // 缓冲区在 tile 循环外分配，供各轮复用。
    %a = memref.alloca() alignment = 64 : memref<4x4xf32>
    %s = memref.alloca() alignment = 64 : memref<4x4xf32>
    %b = memref.alloca() alignment = 64 : memref<4x4xf32>
    %out = memref.alloca() alignment = 64 : memref<4x4xf32>
    %klog = memref.alloca() alignment = 64 : memref<4x4xf32>
    %kon = memref.alloca() alignment = 64 : memref<4x4xf32>
    // 取各 memref 的对齐地址，转为 RV64 的 i64，再转为 AME 载入和存储接收的裸指针。
    %ai = memref.extract_aligned_pointer_as_index %a : memref<4x4xf32> -> index
    %si = memref.extract_aligned_pointer_as_index %s : memref<4x4xf32> -> index
    %bi = memref.extract_aligned_pointer_as_index %b : memref<4x4xf32> -> index
    %oi = memref.extract_aligned_pointer_as_index %out : memref<4x4xf32> -> index
    %klogi = memref.extract_aligned_pointer_as_index %klog : memref<4x4xf32> -> index
    %koni = memref.extract_aligned_pointer_as_index %kon : memref<4x4xf32> -> index
    %a64 = arith.index_cast %ai : index to i64
    %s64 = arith.index_cast %si : index to i64
    %b64 = arith.index_cast %bi : index to i64
    %o64 = arith.index_cast %oi : index to i64
    %klog64 = arith.index_cast %klogi : index to i64
    %kon64 = arith.index_cast %koni : index to i64
    %ap = llvm.inttoptr %a64 : i64 to !llvm.ptr
    %sp = llvm.inttoptr %s64 : i64 to !llvm.ptr
    %bp = llvm.inttoptr %b64 : i64 to !llvm.ptr
    %op = llvm.inttoptr %o64 : i64 to !llvm.ptr
    %klogp = llvm.inttoptr %klog64 : i64 to !llvm.ptr
    %konp = llvm.inttoptr %kon64 : i64 to !llvm.ptr

    // 请求 AME 所有权，用返回值的最低位判断是否可以进入计算。
    %owner = ame.acquire %zero64 : (i64) -> i64
    %bit = arith.andi %owner, %one64 : i64
    %owned = arith.cmpi ne, %bit, %zero64 : i64
    %status = scf.if %owned -> (i32) {
      // 打包两个常量 tile。每个调用只做一次，所以直接写 16 个常量下标的 store，不用循环。
      memref.store %flog, %klog[%c0, %c0] : memref<4x4xf32>
      memref.store %flog, %klog[%c0, %c1] : memref<4x4xf32>
      memref.store %flog, %klog[%c0, %c2] : memref<4x4xf32>
      memref.store %flog, %klog[%c0, %c3] : memref<4x4xf32>
      memref.store %flog, %klog[%c1, %c0] : memref<4x4xf32>
      memref.store %flog, %klog[%c1, %c1] : memref<4x4xf32>
      memref.store %flog, %klog[%c1, %c2] : memref<4x4xf32>
      memref.store %flog, %klog[%c1, %c3] : memref<4x4xf32>
      memref.store %flog, %klog[%c2, %c0] : memref<4x4xf32>
      memref.store %flog, %klog[%c2, %c1] : memref<4x4xf32>
      memref.store %flog, %klog[%c2, %c2] : memref<4x4xf32>
      memref.store %flog, %klog[%c2, %c3] : memref<4x4xf32>
      memref.store %flog, %klog[%c3, %c0] : memref<4x4xf32>
      memref.store %flog, %klog[%c3, %c1] : memref<4x4xf32>
      memref.store %flog, %klog[%c3, %c2] : memref<4x4xf32>
      memref.store %flog, %klog[%c3, %c3] : memref<4x4xf32>
      memref.store %f1, %kon[%c0, %c0] : memref<4x4xf32>
      memref.store %f1, %kon[%c0, %c1] : memref<4x4xf32>
      memref.store %f1, %kon[%c0, %c2] : memref<4x4xf32>
      memref.store %f1, %kon[%c0, %c3] : memref<4x4xf32>
      memref.store %f1, %kon[%c1, %c0] : memref<4x4xf32>
      memref.store %f1, %kon[%c1, %c1] : memref<4x4xf32>
      memref.store %f1, %kon[%c1, %c2] : memref<4x4xf32>
      memref.store %f1, %kon[%c1, %c3] : memref<4x4xf32>
      memref.store %f1, %kon[%c2, %c0] : memref<4x4xf32>
      memref.store %f1, %kon[%c2, %c1] : memref<4x4xf32>
      memref.store %f1, %kon[%c2, %c2] : memref<4x4xf32>
      memref.store %f1, %kon[%c2, %c3] : memref<4x4xf32>
      memref.store %f1, %kon[%c3, %c0] : memref<4x4xf32>
      memref.store %f1, %kon[%c3, %c1] : memref<4x4xf32>
      memref.store %f1, %kon[%c3, %c2] : memref<4x4xf32>
      memref.store %f1, %kon[%c3, %c3] : memref<4x4xf32>
      // 两个常量 tile 各用一个只在此处使用的类型种子装载，之后所有组和块都复用它们。
      %seed_klog = llvm.mlir.undef : !tile
      %cfg_klog = ame.msettyp %seed_klog, %desc : (!tile, i64) -> !tile
      %klog_tile = ame.mls.rm %cfg_klog, %klogp : (!tile, !llvm.ptr) -> !tile
      %seed_kon = llvm.mlir.undef : !tile
      %cfg_kon = ame.msettyp %seed_kon, %desc : (!tile, i64) -> !tile
      %kon_tile = ame.mls.rm %cfg_kon, %konp : (!tile, !llvm.ptr) -> !tile

      // 组循环在外。tile 复用的前提：scale 广播 tile 和 bias tile 不含 token 下标。
      // Groups 0 and 1 are pre and post. Groups 2..5 cover comb.
      // 每组读 4 列。scale 下标依次为 0、1、2、2、2、2，对应 pre、post 和四组 comb。
      scf.for %group = %c0 to %c6 step %c1 {
        %base = arith.muli %group, %c4 : index
        %scale_idx = arith.minui %group, %c2 : index
        %factor = memref.load %scales[%scale_idx] : memref<3xf32>
        // 打包 scale 广播 tile 和 bias tile，整组只做一次：scale 的 16 个元素都是本组系数，
        // bias tile 的每一行都是本组的 4 个列偏置。
        scf.for %r = %c0 to %c4 step %c1 {
          scf.for %lane = %c0 to %c4 step %c1 {
            %col = arith.addi %base, %lane : index
            %d = memref.load %bias[%col] : memref<24xf32>
            memref.store %factor, %s[%r, %lane] : memref<4x4xf32>
            memref.store %d, %b[%r, %lane] : memref<4x4xf32>
          }
        }
        // 两个复用的 tile 各用一个只在此处使用的类型种子装载，后端不需要为种子做 tile 拷贝。
        %seed_s = llvm.mlir.undef : !tile
        %cfg_s = ame.msettyp %seed_s, %desc : (!tile, i64) -> !tile
        %s_tile = ame.mls.rm %cfg_s, %sp : (!tile, !llvm.ptr) -> !tile
        %seed_b = llvm.mlir.undef : !tile
        %cfg_b = ame.msettyp %seed_b, %desc : (!tile, i64) -> !tile
        %b_tile = ame.mls.rm %cfg_b, %bp : (!tile, !llvm.ptr) -> !tile

        // 每次处理最多四行。N=3 时只有一个块，有效行为 3，最后一行填零。
        scf.for %start = %c0 to %n step %c4 {
          %remaining = arith.subi %n, %start : index
          %valid = arith.minui %remaining, %c4 : index
          // 块内只打包输入 tile。有效行读取输入，无效行填零并跳过对输入的访问。
          // 无效行的 z 等于 bias 而不是零，但收尾只读取有效行。
          scf.for %r = %c0 to %c4 step %c1 {
            %active = arith.cmpi ult, %r, %valid : index
            scf.for %lane = %c0 to %c4 step %c1 {
              %col = arith.addi %base, %lane : index
              %xv = scf.if %active -> (f32) {
                %token = arith.addi %start, %r : index
                %v = memref.load %x[%token, %col] : memref<?x24xf32>
                scf.yield %v : f32
              } else {
                scf.yield %f0 : f32
              }
              memref.store %xv, %a[%r, %lane] : memref<4x4xf32>
            }
          }

          // 块内的操作与原始版相同：msettyp 配置类型，再装载输入并与两个复用的 tile 计算。
          %seed = llvm.mlir.undef : !tile
          %cfg = ame.msettyp %seed, %desc : (!tile, i64) -> !tile
          %x_tile = ame.mls.rm %cfg, %ap : (!tile, !llvm.ptr) -> !tile
          %product = ame.mmul.ew %cfg, %x_tile, %s_tile :
              (!tile, !tile, !tile) -> !tile
          %z = ame.madd.ew %cfg, %product, %b_tile :
              (!tile, !tile, !tile) -> !tile

          // 第 0、1 组进入 sigmoid 分支，第 2–5 组直接输出乘加结果。
          %sigmoid_group = arith.cmpi ult, %group, %c2 : index
          %is_pre = arith.cmpi eq, %group, %c0 : index
          scf.if %sigmoid_group {
            // 在 tile 上计算 sigmoid。每一步都用上一步的结果做类型种子，且该结果此后不再使用，
            // 所以后端可以在同一个矩阵寄存器里原地更新，不需要 tile 拷贝。
            // t = z × (−log2 e)
            %t = ame.mmul.ew %z, %z, %klog_tile :
                (!tile, !tile, !tile) -> !tile
            // e = 2^t，等价于 exp(−z)
            %e = ame.mexp2.ew %t, %t : (!tile, !tile) -> !tile
            // d = 1 + e
            %d = ame.madd.ew %e, %e, %kon_tile :
                (!tile, !tile, !tile) -> !tile
            // s = 1 / d
            %sg = ame.mrec.ew %d, %d : (!tile, !tile) -> !tile
            ame.mss.rm %sg, %op : (!tile, !llvm.ptr) -> ()
          } else {
            ame.mss.rm %z, %op : (!tile, !llvm.ptr) -> ()
          }

          // 只遍历有效行，填充行参与 tile 计算但不写入任何输出。
          scf.for %r = %c0 to %valid step %c1 {
            %token = arith.addi %start, %r : index
            scf.for %lane = %c0 to %c4 step %c1 {
              %v = memref.load %out[%r, %lane] : memref<4x4xf32>
              scf.if %sigmoid_group {
                scf.if %is_pre {
                  // pre = sigmoid(z) + epsilon，写到当前 token 对应的 4 列输出。
                  %p = arith.addf %v, %eps : f32
                  memref.store %p, %pre[%token, %lane] : memref<?x4xf32>
                } else {
                  // post = sigmoid(z) × 2，写到当前 token 对应的 4 列输出。
                  %q = arith.mulf %v, %f2 : f32
                  memref.store %q, %post[%token, %lane] : memref<?x4xf32>
                }
              } else {
                // comb 不经过 sigmoid。输出列为 (group - 2) × 4 + lane，比输入列小 8。
                %comb_group = arith.subi %group, %c2 : index
                %comb_base = arith.muli %comb_group, %c4 : index
                %col = arith.addi %comb_base, %lane : index
                memref.store %v, %comb[%token, %col] : memref<?x16xf32>
              }
            }
          }
        }
      }
      // 完成所有组后释放 AME 并返回成功。获取失败的分支直接返回 1。
      ame.release : () -> ()
      scf.yield %ok : i32
    } else {
      scf.yield %fail : i32
    }
    return %status : i32
  }
}
