// Handwritten Ztt v0.6 baseline for the TileLang FP32 specialization.
// Matrix arithmetic stays in AME. SCF/MemRef handle packing and tail bounds.
// 对应 TileLang 前向算子的 FP32 特化：mhc_mult=4、每块 2 个 token。
// 输入 24 列依次分给 pre（0–3）、post（4–7）、comb（8–23）。
// !tile 表示一个 4×4 FP32 矩阵寄存器值，暂存内存由下方 memref 表示。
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
    %c4 = arith.constant 4 : index
    %c6 = arith.constant 6 : index
    // 浮点常量分别用于填零、sigmoid 的分子和分母、post 系数及 pre 的 epsilon。
    %f0 = arith.constant 0.0 : f32
    %f1 = arith.constant 1.0 : f32
    %f2 = arith.constant 2.0 : f32
    %eps = arith.constant 1.0e-6 : f32
    // i64 常量用于检查 AME 所有权位，i32 常量是返回给 C 驱动的状态。
    %zero64 = arith.constant 0 : i64
    %one64 = arith.constant 1 : i64
    %ok = arith.constant 0 : i32
    %fail = arith.constant 1 : i32
    // ame.msettyp 的配置描述符，指定 AME/Ztt 矩阵运算的数据类型为单精度浮点（FP32）且舍入模式为向最近偶数舍入
    %desc = arith.constant 540016928 : i64
    // 从输入 memref 的第 0 维读取运行时 token 数。
    %n = memref.dim %x, %c0 : memref<?x24xf32>

    // 四块 64 字节对齐的栈暂存区，分别存输入、广播后的 scale、bias 和乘加结果。
    // 缓冲区在 tile 循环外分配，供各轮复用。
    %a = memref.alloca() alignment = 64 : memref<4x4xf32>
    %s = memref.alloca() alignment = 64 : memref<4x4xf32>
    %b = memref.alloca() alignment = 64 : memref<4x4xf32>
    %out = memref.alloca() alignment = 64 : memref<4x4xf32>
    // 取四个 memref 的对齐地址，转为 RV64 的 i64，再转为 AME 载入和存储接收的裸指针。
    %ai = memref.extract_aligned_pointer_as_index %a : memref<4x4xf32> -> index  //先把对齐基址拿到手（index）
    %si = memref.extract_aligned_pointer_as_index %s : memref<4x4xf32> -> index
    %bi = memref.extract_aligned_pointer_as_index %b : memref<4x4xf32> -> index
    %oi = memref.extract_aligned_pointer_as_index %out : memref<4x4xf32> -> index
    %a64 = arith.index_cast %ai : index to i64  //把平台无关的 index 显式转为定宽的 i64
    %s64 = arith.index_cast %si : index to i64
    %b64 = arith.index_cast %bi : index to i64
    %o64 = arith.index_cast %oi : index to i64
    %ap = llvm.inttoptr %a64 : i64 to !llvm.ptr //再把 i64 整数转成 !llvm.ptr
    %sp = llvm.inttoptr %s64 : i64 to !llvm.ptr
    %bp = llvm.inttoptr %b64 : i64 to !llvm.ptr
    %op = llvm.inttoptr %o64 : i64 to !llvm.ptr

    // 请求 AME 所有权，用返回值的最低位判断是否可以进入计算。
    %owner = ame.acquire %zero64 : (i64) -> i64  //	ame.acquire 请求 AME 所有权，把返回值放进 %owner
    %bit = arith.andi %owner, %one64 : i64       //	%owner & 1 取最低位
    %owned = arith.cmpi ne, %bit, %zero64 : i64  //`cmpi ne` 判断它是否不等于 0，得到布尔值 %owned
    %status = scf.if %owned -> (i32) {
      // 每次处理最多两行。N=3 时，start 为 0、2，有效行分别是 2、1。
      scf.for %start = %c0 to %n step %c2 {
        %remaining = arith.subi %n, %start : index
        %valid = arith.minui %remaining, %c2 : index  //%valid = min(remaining, 2)
        // Groups 0 and 1 are pre and post. Groups 2..5 cover comb.
        // 每组读 4 列。scale 下标依次为 0、1、2、2、2、2，对应 pre、post 和四组 comb。
        scf.for %group = %c0 to %c6 step %c1 {
          %base = arith.muli %group, %c4 : index         //`%base = group × 4` 得到本组第一列
          %scale_idx = arith.minui %group, %c2 : index  //`%scale_idx = min(group, 2)`得到 0,1,2,2,2,2
          %factor = memref.load %scales[%scale_idx] : memref<3xf32>
          // 打包整个 4×4 tile。有效行读取输入和 bias，并将本组 scale 广播到各列。
          // 无效行三个值都填零，跳过对输入的访问。完整的两行块也会填零后两行。
          scf.for %r = %c0 to %c4 step %c1 {
            %active = arith.cmpi ult, %r, %valid : index  //`%active = r < valid` 判断这一行能不能读输入
            scf.for %lane = %c0 to %c4 step %c1 {
              %col = arith.addi %base, %lane : index    //把组内列换成 x 的实际列
              %xv, %sv, %bv = scf.if %active -> (f32, f32, f32) {
                %token = arith.addi %start, %r : index                //得到原矩阵的真实行号
                %v = memref.load %x[%token, %col] : memref<?x24xf32>  //读 x[token,col]
                %d = memref.load %bias[%col] : memref<24xf32>         //读 bias[col]
                scf.yield %v, %factor, %d : f32, f32, f32
              } else {
                scf.yield %f0, %f0, %f0 : f32, f32, f32
              }
              // 把三个标量写到对应 tile 暂存区的同一个坐标。
              memref.store %xv, %a[%r, %lane] : memref<4x4xf32>
              memref.store %sv, %s[%r, %lane] : memref<4x4xf32>
              memref.store %bv, %b[%r, %lane] : memref<4x4xf32>
            }
          }

          // seed 提供矩阵类型的初值，msettyp 根据 FP32 RNE 描述符配置 tile。
          %seed = llvm.mlir.undef : !tile   //产生一个内容未定义的 tile 值 %seed
          %cfg = ame.msettyp %seed, %desc : (!tile, i64) -> !tile  //使用 %desc 配置 %cfg，供后面的 tile 操作使用
          // 按行主序从三个缓冲区分别装载输入、scale 和 bias。
          %x_tile = ame.mls.rm %cfg, %ap : (!tile, !llvm.ptr) -> !tile  //从 %a 的地址按行主序加载一块 tile，得到 %x_tile
          %s_tile = ame.mls.rm %cfg, %sp : (!tile, !llvm.ptr) -> !tile
          %b_tile = ame.mls.rm %cfg, %bp : (!tile, !llvm.ptr) -> !tile
          // 用两条 AME 逐元素操作依次计算 z = X × scale + bias，再把 z 存入暂存区。
          %product = ame.mmul.ew %cfg, %x_tile, %s_tile :  //逐元素乘法
              (!tile, !tile, !tile) -> !tile
          %z = ame.madd.ew %cfg, %product, %b_tile :       //对应位置相加
              (!tile, !tile, !tile) -> !tile
          ame.mss.rm %z, %op : (!tile, !llvm.ptr) -> ()    //把整块 %z 存回 %out 内存

          // 第 0、1 组进入 sigmoid 分支，第 2–5 组直接输出乘加结果。
          %sigmoid_group = arith.cmpi ult, %group, %c2 : index   //判断 group < 2，即当前是 pre 或 post
          %is_pre = arith.cmpi eq, %group, %c0 : index           //判断 group == 0，用来区分 pre 或 post
          // 只遍历有效行，填充行参与 tile 计算但不写入任何输出。
          scf.for %r = %c0 to %valid step %c1 {     //只遍历 0 ≤ r < valid，不遍历补零行
            %token = arith.addi %start, %r : index  //算真实 token 行
            scf.for %lane = %c0 to %c4 step %c1 {   //遍历组内四列
              %v = memref.load %out[%r, %lane] : memref<4x4xf32>  //从 %out 读取一个标量 %v，它就是当前元素的 z
              scf.if %sigmoid_group {  //	对 pre/post 算 sigmoid
                // 展开 TileLang 的 T.sigmoid 为 1 / (1 + exp(-z))。math.exp 降为驱动提供的 expf。
                %neg = arith.subf %f0, %v : f32  //得到 -z
                %ex = math.exp %neg : f32        //算 exp(-z)
                %denom = arith.addf %f1, %ex : f32 //1+exp(-z)
                %sigmoid = arith.divf %f1, %denom : f32  //用 1 除以分母
                scf.if %is_pre {
                  // pre = sigmoid(z) + epsilon，写到当前 token 对应的 4 列输出。
                  %p = arith.addf %sigmoid, %eps : f32
                  memref.store %p, %pre[%token, %lane] : memref<?x4xf32>
                } else {
                  // post = sigmoid(z) × 2，写到当前 token 对应的 4 列输出。
                  %q = arith.mulf %sigmoid, %f2 : f32
                  memref.store %q, %post[%token, %lane] : memref<?x4xf32>
                }
              } else {
                // comb 不经过 sigmoid。输出列为 (group - 2) × 4 + lane，比输入列小 8。
                %comb_group = arith.subi %group, %c2 : index  //`group-2` 让输入的第 2–5 组对应 comb 的第 0–3 组
                %comb_base = arith.muli %comb_group, %c4 : index  //乘 4、加 lane 得到输出列
                %col = arith.addi %comb_base, %lane : index
                memref.store %v, %comb[%token, %col] : memref<?x16xf32>
              }
            }
          }
        }
      }
      // 完成所有块后释放 AME 并返回成功。获取失败的分支直接返回 1。
      ame.release : () -> ()
      scf.yield %ok : i32
    } else {
      scf.yield %fail : i32
    }
    return %status : i32
  }
}
