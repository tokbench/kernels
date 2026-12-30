#ifndef TOKBENCH_ABI_H
#define TOKBENCH_ABI_H

#include <stddef.h>
#include <stdint.h>

#define TOKBENCH_ABI_VERSION 1

#if defined(_WIN32)
#define PB_EXPORT __declspec(dllexport)
#else
#define PB_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. varint_decode — Unsigned LEB128 (Protobuf / WASM / SQLite / Git)
 * ============================================================================ */
PB_EXPORT size_t pb_varint_decode(
    const uint8_t *src,
    size_t src_len,
    uint64_t *dst,
    size_t count
);

/* ============================================================================
 * 2. u32_intersect — Sorted uint32_t Set Intersection (Lucene / DuckDB)
 * ============================================================================ */
PB_EXPORT size_t pb_u32_intersect(
    const uint32_t *a,
    size_t n,
    const uint32_t *b,
    size_t m,
    uint32_t *out
);

/* ============================================================================
 * 3. q4_gemv — Q4_0 x Q8_0 Quantized GEMV (llama.cpp / Ollama / MLX)
 * ============================================================================ */
#define PB_Q4_BLOCK_SIZE 32

#if defined(_MSC_VER) && !defined(__clang__)
#pragma pack(push, 1)
typedef struct {
    uint16_t d_f16;
    uint8_t  qs[PB_Q4_BLOCK_SIZE / 2];
} pb_q4_0_block_t;
#pragma pack(pop)
#else
typedef struct __attribute__((packed)) {
    uint16_t d_f16;
    uint8_t  qs[PB_Q4_BLOCK_SIZE / 2];
} pb_q4_0_block_t;
#endif

typedef struct {
    float  d;
    int8_t qs[PB_Q4_BLOCK_SIZE];
} pb_q8_0_block_t;

static inline float pb_fp16_to_fp32(uint16_t h) {
#if defined(__ARM_FP16_FORMAT_IEEE) || (defined(__FLT16_MANT_DIG__) && (!defined(_WIN32) || defined(__F16C__)))
    union { uint16_t u; _Float16 f; } conv;
    conv.u = h;
    return (float)conv.f;
#else
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    union { uint32_t u; float f; } out;
    out.u = bits;
    return out.f;
#endif
}

PB_EXPORT void pb_q4_gemv(
    const pb_q4_0_block_t *weights,
    const pb_q8_0_block_t *x,
    float *y,
    size_t rows,
    size_t cols
);

/* ============================================================================
 * 4. utf8_validate — Strict RFC 3629 UTF-8 Validator (Browsers / JSON / Rust)
 * Returns 1 if valid UTF-8 (empty slice len==0 is valid -> 1), else 0.
 * MUST NOT read past src + len.
 * ============================================================================ */
PB_EXPORT int pb_utf8_validate(
    const uint8_t *src,
    size_t len
);

/* ============================================================================
 * 5. lz4_block_decode — Standard Raw LZ4 Block Decode (Linux / ZFS / Chrome)
 * Decodes raw LZ4 block `src[0..src_len)` into `dst[0..dst_cap)`.
 * Returns decompressed byte count on success, or SIZE_MAX ((size_t)-1) on
 * corrupt/truncated/overflow input. MUST NOT read past src + src_len or write
 * past dst + dst_cap.
 * ============================================================================ */
#define PB_LZ4_ERR ((size_t)-1)

PB_EXPORT size_t pb_lz4_block_decode(
    const uint8_t *src,
    size_t src_len,
    uint8_t *dst,
    size_t dst_cap
);

#ifdef __cplusplus
}
#endif

#endif /* TOKBENCH_ABI_H */
