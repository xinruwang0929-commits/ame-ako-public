#include <stdint.h>

#ifndef AME_TOKENS
#define AME_TOKENS 3
#endif
#ifndef AME_INPUT_PROFILE
#define AME_INPUT_PROFILE 0
#endif
#ifndef AME_MHC_MULT
#define AME_MHC_MULT 4
#endif

// mhc_mult=M：pre、post 各 M 列，comb 为 M×M 列，总宽 2M + M²。
// 输入规则与历史驱动相同，只是列数按 M 变化。
enum { tokens = AME_TOKENS, m = AME_MHC_MULT, m2 = m * m, w = m * 2 + m2 };
typedef struct { void *base, *data; int64_t offset, sizes[1], strides[1]; } Mem1;
typedef struct { void *base, *data; int64_t offset, sizes[2], strides[2]; } Mem2;

extern int32_t _mlir_ciface_pre_split_mixes(
    Mem2 *, Mem1 *, Mem1 *, Mem2 *, Mem2 *, Mem2 *);
extern long guest_write(const char *buffer, unsigned long size);

// 供 MLIR 的 math.exp 降低后调用。与历史驱动相同的标量范围缩减和级数。
float expf(float x) {
    if (x != x) return x;
    if (x >= 89.0f) return __builtin_inff();
    if (x <= -104.0f) return 0.0f;
    const double ln2 = 0.69314718055994530942;
    const double q = (double)x / ln2;
    const int k = (int)(q + (q >= 0.0 ? 0.5 : -0.5));
    const double r = (double)x - k * ln2;
    double term = 1.0, sum = 1.0;
    for (int j = 1; j <= 13; ++j) {
        term *= r / j;
        sum += term;
    }
    union { uint64_t bits; double value; } power = {
        .bits = (uint64_t)(k + 1023) << 52
    };
    return (float)(sum * power.value);
}

static Mem2 matrix(void *data, int rows, int cols) {
    return (Mem2){data, data, 0, {rows, cols}, {cols, 1}};
}

static uint32_t float_bits(float value) {
    union { float value; uint32_t bits; } word = {.value = value};
    return word.bits;
}

static int write_all(const char *first, const char *last) {
    while (first != last) {
        long written = guest_write(first, (unsigned long)(last - first));
        if (written == -4) continue;
        if (written <= 0 || written > last - first) return 1;
        first += written;
    }
    return 0;
}

// 每行输出一个 token。FP32 输出每个元素 8 个十六进制字符。
static int dump(const char *tag, const void *data, unsigned cols) {
    static const char hex[] = "0123456789abcdef";
    char text[12 + w * 9 + 1];
    for (unsigned row = 0; row < tokens; ++row) {
        char *next = text;
        for (const char *p = tag; *p; ++p) *next++ = *p;
        *next++ = ':';
        for (unsigned col = 0; col < cols; ++col) {
            uint32_t bits = float_bits(((const float *)data)[row * cols + col]);
            for (unsigned nibble = 8; nibble > 0; --nibble)
                *next++ = hex[(bits >> (4 * (nibble - 1))) & 15];
            *next++ = col + 1 == cols ? '\n' : ',';
        }
        if (write_all(text, next)) return 1;
    }
    return 0;
}

int main(void) {
    static float x[tokens][w], pre[tokens][m], post[tokens][m];
    static float comb[tokens][m2];
    static float scales[3] = AME_SCALE_VALUES;
    static float bias[w] = AME_BASE_VALUES;

    for (int r = 0; r < tokens; ++r) {
        for (int c = 0; c < w; ++c)
            if (AME_INPUT_PROFILE == 1)
                x[r][c] = (float)((r * 7 + c * 11) % 31 - 15) / 16.0f;
            else if (AME_INPUT_PROFILE == 2)
                x[r][c] = (float)((r * 17 + c * 5) % 23 - 11) * 4.0f;
            else
                x[r][c] = (float)((r * 13 + c * 3) % 29 - 14) / 8.0f;
        // 预填 NaN，使宿主侧能发现漏写的位置。
        for (int c = 0; c < m; ++c) pre[r][c] = post[r][c] = __builtin_nanf("");
        for (int c = 0; c < m2; ++c) comb[r][c] = __builtin_nanf("");
    }
    Mem2 mx = matrix(&x[0][0], tokens, w);
    Mem1 ms = {scales, scales, 0, {3}, {1}};
    Mem1 mb = {bias, bias, 0, {w}, {1}};
    Mem2 mp = matrix(&pre[0][0], tokens, m), mq = matrix(&post[0][0], tokens, m);
    Mem2 mc = matrix(&comb[0][0], tokens, m2);
    int status = _mlir_ciface_pre_split_mixes(&mx, &ms, &mb, &mp, &mq, &mc);
    if (status) return status;
    int failed = dump("pre", pre, m);
    failed |= dump("post", post, m);
    failed |= dump("comb", comb, m2);
    return failed;
}
