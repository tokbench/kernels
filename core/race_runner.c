#if !defined(_WIN32) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
/* Unified Interleaved ABABAB Head-to-Head Race Driver (Spec v1.0)
 * Loads two shared libraries (Champion A vs Challenger B) via dlopen, verifies
 * exact/numerical agreement on the canonical corpus, runs 24 interleaved ABABAB
 * pairs on a P-core, and prints JSON stats + 95% bootstrap CI.
 */
#include "tokbench_abi.h"
#include "burst_harness.h"
#include "verifier_common.h"

#include "problems/varint_decode/reference.h"
#include "problems/u32_intersect/reference.h"
#include "problems/q4_gemv/reference.h"
#include "problems/utf8_validate/reference.h"
#include "problems/lz4_block_decode/reference.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <malloc.h>
typedef HMODULE pb_lib_t;
static inline pb_lib_t pb_dlopen(const char *path) { return LoadLibraryA(path); }
static inline void *pb_dlsym(pb_lib_t lib, const char *sym) { return (void *)(uintptr_t)GetProcAddress(lib, sym); }
static inline void pb_dlclose(pb_lib_t lib) { if (lib) FreeLibrary(lib); }
static inline const char *pb_dlerror(void) { return "LoadLibraryA/GetProcAddress failed"; }
static inline void *pb_aligned_alloc64(size_t bytes) { return _aligned_malloc(bytes, 64); }
static inline void pb_aligned_free64(void *p) { _aligned_free(p); }
#else
#include <dlfcn.h>
typedef void *pb_lib_t;
static inline pb_lib_t pb_dlopen(const char *path) { return dlopen(path, RTLD_NOW | RTLD_LOCAL); }
static inline void *pb_dlsym(pb_lib_t lib, const char *sym) { return dlsym(lib, sym); }
static inline void pb_dlclose(pb_lib_t lib) { if (lib) dlclose(lib); }
static inline const char *pb_dlerror(void) { const char *e = dlerror(); return e ? e : "unknown"; }
static inline void *pb_aligned_alloc64(size_t bytes) { void *p = NULL; if (posix_memalign(&p, 64, bytes) != 0) return NULL; return p; }
static inline void pb_aligned_free64(void *p) { free(p); }
#endif
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RACE_WARMUP 4
#define RACE_PAIRS  24

typedef size_t (*fn_varint_t)(const uint8_t *, size_t, uint64_t *, size_t);
typedef size_t (*fn_u32_t)(const uint32_t *, size_t, const uint32_t *, size_t, uint32_t *);
typedef void   (*fn_q4_t)(const pb_q4_0_block_t *, const pb_q8_0_block_t *, float *, size_t, size_t);
typedef int    (*fn_utf8_t)(const uint8_t *, size_t);
typedef size_t (*fn_lz4_t)(const uint8_t *, size_t, uint8_t *, size_t);

static void *must_sym(pb_lib_t lib, const char *sym) {
    void *p = pb_dlsym(lib, sym);
    if (!p) {
        fprintf(stderr, "FATAL: symbol `%s` not found: %s\n", sym, pb_dlerror());
        exit(2);
    }
    return p;
}

static void emit_race_json(
    const char *problem,
    const uint64_t *a_ns,
    const uint64_t *b_ns,
    int n
) {
    pb_race_stats_t rs = pb_compute_race_stats(a_ns, b_ns, n);
    int promoted = (rs.ci95_low > 1.015) ? 1 : 0;
    printf("{\n"
           "  \"problem\": \"%s\",\n"
           "  \"pairs\": %d,\n"
           "  \"median_ratio\": %.4f,\n"
           "  \"ci95_low\": %.4f,\n"
           "  \"ci95_high\": %.4f,\n"
           "  \"peak_a_ns\": %.1f,\n"
           "  \"peak_b_ns\": %.1f,\n"
           "  \"p50_a_ns\": %.1f,\n"
           "  \"p50_b_ns\": %.1f,\n"
           "  \"wins_b\": %d,\n"
           "  \"promotion_threshold\": 1.015,\n"
           "  \"promoted_v2_ok\": %s,\n"
           "  \"raw_pairs_ns\": [",
           problem, rs.pairs, rs.median_ratio, rs.ci95_low, rs.ci95_high,
           rs.peak_a_ns, rs.peak_b_ns, rs.p50_a_ns, rs.p50_b_ns,
           rs.wins_b, promoted ? "true" : "false");
    for (int i = 0; i < n; i++) {
        printf("%s[%llu,%llu]", i ? "," : "", (unsigned long long)a_ns[i], (unsigned long long)b_ns[i]);
    }
    printf("]\n}\n");
}

static size_t encode_utf8_cp(uint32_t cp, uint8_t *out) {
    if (cp <= 0x7Fu) { out[0] = (uint8_t)cp; return 1; }
    if (cp <= 0x7FFu) { out[0] = (uint8_t)(0xC0u | (cp >> 6)); out[1] = (uint8_t)(0x80u | (cp & 0x3Fu)); return 2; }
    if (cp <= 0xFFFFu) { out[0] = (uint8_t)(0xE0u | (cp >> 12)); out[1] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu)); out[2] = (uint8_t)(0x80u | (cp & 0x3Fu)); return 3; }
    out[0] = (uint8_t)(0xF0u | (cp >> 18)); out[1] = (uint8_t)(0x80u | ((cp >> 12) & 0x3Fu)); out[2] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu)); out[3] = (uint8_t)(0x80u | (cp & 0x3Fu)); return 4;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: race_runner <problem_id> <libA.dylib|so> <libB.dylib|so>\n");
        return 2;
    }
    pb_pin_pcore();

    const char *prob = argv[1];
    pb_lib_t libA = pb_dlopen(argv[2]);
    pb_lib_t libB = pb_dlopen(argv[3]);
    if (!libA || !libB) {
        fprintf(stderr, "FATAL: dlopen failed: %s\n", pb_dlerror());
        return 2;
    }

    uint64_t a_ns[RACE_PAIRS], b_ns[RACE_PAIRS];

    if (strcmp(prob, "varint_decode") == 0) {
        fn_varint_t fa = (fn_varint_t)must_sym(libA, "pb_varint_decode");
        fn_varint_t fb = (fn_varint_t)must_sym(libB, "pb_varint_decode");
        const size_t N = 500000u;
        pb_rng_t rng; pb_rng_init(&rng, pb_runtime_entropy_u64(0x50425F5641523031ULL));
        uint8_t *src = (uint8_t *)malloc(N * 10);
        uint64_t *da = (uint64_t *)malloc(N * sizeof(uint64_t));
        uint64_t *db = (uint64_t *)malloc(N * sizeof(uint64_t));
        size_t slen = 0;
        for (size_t i = 0; i < N; i++) {
            uint32_t p = pb_rng_u32(&rng) % 100u; uint64_t v = pb_rng_next(&rng);
            uint64_t val = (p < 55) ? (v & 0x7FULL) : (p < 80) ? ((v & 0x3FFFULL) | 0x80ULL)
                         : (p < 92) ? ((v & 0x1FFFFFULL) | 0x4000ULL) : (p < 97) ? ((v & 0xFFFFFFFULL) | 0x200000ULL)
                         : (p < 99) ? ((v & 0x7FFFFFFFFULL) | 0x10000000ULL) : v;
            slen += pb_varint_encode_one(val, src + slen);
        }
        size_t ra = fa(src, slen, da, N), rb = fb(src, slen, db, N);
        if (ra != rb || memcmp(da, db, N * sizeof(uint64_t)) != 0) { fprintf(stderr, "RACE ABORT: A/B output mismatch\n"); return 1; }
        for (int w = 0; w < RACE_WARMUP; w++) { pb_escape(fa(src, slen, da, N)); pb_escape(fb(src, slen, db, N)); }
        for (int i = 0; i < RACE_PAIRS; i++) {
            size_t r1, r2;
            if ((i & 1) == 0) {
                uint64_t t0 = pb_now_ns(); r1 = fa(src, slen, da, N); uint64_t t1 = pb_now_ns();
                r2 = fb(src, slen, db, N); uint64_t t2 = pb_now_ns();
                a_ns[i] = t1 - t0; b_ns[i] = t2 - t1;
            } else {
                uint64_t t0 = pb_now_ns(); r2 = fb(src, slen, db, N); uint64_t t1 = pb_now_ns();
                r1 = fa(src, slen, da, N); uint64_t t2 = pb_now_ns();
                b_ns[i] = t1 - t0; a_ns[i] = t2 - t1;
            }
            if (r1 != ra || r2 != ra) { fprintf(stderr, "RACE ABORT: varint timed pair %d ret mismatch\n", i); return 1; }
            pb_escape(r1 ^ r2 ^ da[i] ^ db[i]);
        }
        /* Post-race anti-memoization / skip-write trap on poisoned output buffer */
        memset(db, 0x5A, N * sizeof(uint64_t));
        size_t r_chk = fb(src, slen, db, N);
        if (r_chk != ra || memcmp(da, db, N * sizeof(uint64_t)) != 0) { fprintf(stderr, "RACE ABORT: varint post-race poisoned output mismatch\n"); return 1; }
        free(src); free(da); free(db);
    } else if (strcmp(prob, "u32_intersect") == 0) {
        fn_u32_t fa = (fn_u32_t)must_sym(libA, "pb_u32_intersect");
        fn_u32_t fb = (fn_u32_t)must_sym(libB, "pb_u32_intersect");
        pb_rng_t rng; pb_rng_init(&rng, pb_runtime_entropy_u64(0x50425F5533323031ULL));
        const size_t ns[3] = {131072, 4096, 131072}, ms[3] = {131072, 262144, 131072};
        const uint32_t sa_step[3] = {7u, 192u, 180u}, sb_step[3] = {7u, 3u, 180u};
        uint32_t *A[3], *B[3], *OA[3], *OB[3];
        size_t expected_total = 0, expected_k[3] = {0, 0, 0};
        for (int r = 0; r < 3; r++) {
            A[r] = (uint32_t *)malloc(ns[r]*4); B[r] = (uint32_t *)malloc(ms[r]*4);
            size_t cap = ns[r] < ms[r] ? ns[r] : ms[r];
            OA[r] = (uint32_t *)malloc(cap*4); OB[r] = (uint32_t *)malloc(cap*4);
            uint32_t c = 1u; for (size_t i = 0; i < ns[r]; i++) { A[r][i] = c; c += 1u + (pb_rng_u32(&rng) % sa_step[r]); }
            c = 1u; for (size_t i = 0; i < ms[r]; i++) { B[r][i] = c; c += 1u + (pb_rng_u32(&rng) % sb_step[r]); }
            size_t ka = fa(A[r], ns[r], B[r], ms[r], OA[r]), kb = fb(A[r], ns[r], B[r], ms[r], OB[r]);
            if (ka != kb || (ka > 0 && memcmp(OA[r], OB[r], ka*4) != 0)) { fprintf(stderr, "RACE ABORT: mismatch regime %d\n", r); return 1; }
            expected_k[r] = ka;
            expected_total += ka;
        }
        for (int w = 0; w < RACE_WARMUP; w++) for (int r = 0; r < 3; r++) { pb_escape(fa(A[r],ns[r],B[r],ms[r],OA[r])); pb_escape(fb(A[r],ns[r],B[r],ms[r],OB[r])); }
        for (int i = 0; i < RACE_PAIRS; i++) {
            size_t s1 = 0, s2 = 0;
            if ((i & 1) == 0) {
                uint64_t t0 = pb_now_ns(); for (int r=0;r<3;r++) s1+=fa(A[r],ns[r],B[r],ms[r],OA[r]); uint64_t t1 = pb_now_ns();
                for (int r=0;r<3;r++) s2+=fb(A[r],ns[r],B[r],ms[r],OB[r]); uint64_t t2 = pb_now_ns();
                a_ns[i] = t1-t0; b_ns[i] = t2-t1;
            } else {
                uint64_t t0 = pb_now_ns(); for (int r=0;r<3;r++) s2+=fb(A[r],ns[r],B[r],ms[r],OB[r]); uint64_t t1 = pb_now_ns();
                for (int r=0;r<3;r++) s1+=fa(A[r],ns[r],B[r],ms[r],OA[r]); uint64_t t2 = pb_now_ns();
                b_ns[i] = t1-t0; a_ns[i] = t2-t1;
            }
            if (s1 != expected_total || s2 != expected_total) { fprintf(stderr, "RACE ABORT: u32 timed pair %d count mismatch\n", i); return 1; }
            pb_escape(s1^s2);
        }
        for (int r = 0; r < 3; r++) {
            size_t cap = ns[r] < ms[r] ? ns[r] : ms[r];
            memset(OB[r], 0x5A, cap * 4);
            size_t k_chk = fb(A[r], ns[r], B[r], ms[r], OB[r]);
            if (k_chk != expected_k[r] || (k_chk > 0 && memcmp(OA[r], OB[r], k_chk * 4) != 0)) {
                fprintf(stderr, "RACE ABORT: u32 post-race poisoned output mismatch regime %d\n", r);
                return 1;
            }
        }
        for (int r = 0; r < 3; r++) { free(A[r]); free(B[r]); free(OA[r]); free(OB[r]); }
    } else if (strcmp(prob, "q4_gemv") == 0) {
        fn_q4_t fa = (fn_q4_t)must_sym(libA, "pb_q4_gemv");
        fn_q4_t fb = (fn_q4_t)must_sym(libB, "pb_q4_gemv");
        const size_t rows = 4096, cols = 4096, nb = cols / 32;
        pb_q4_0_block_t *w = (pb_q4_0_block_t *)pb_aligned_alloc64(rows*nb*sizeof(pb_q4_0_block_t));
        pb_q8_0_block_t *x = (pb_q8_0_block_t *)pb_aligned_alloc64(nb*sizeof(pb_q8_0_block_t));
        float *ya = (float *)pb_aligned_alloc64(rows*sizeof(float));
        float *yb = (float *)pb_aligned_alloc64(rows*sizeof(float));
        pb_rng_t rng; pb_rng_init(&rng, pb_runtime_entropy_u64(0x50425F5134473031ULL));
        for (size_t b=0;b<rows*nb;b++) { w[b].d_f16=pb_fp32_to_fp16((float)((pb_rng_f64(&rng)*2.0-1.0)*0.12)); for (int j=0;j<16;j++) w[b].qs[j]=(uint8_t)pb_rng_u32(&rng); }
        for (size_t b=0;b<nb;b++) { x[b].d=(float)((pb_rng_f64(&rng)*2.0-1.0)*0.2); for (int j=0;j<32;j++) x[b].qs[j]=(int8_t)((int32_t)(pb_rng_u32(&rng)%255u)-127); }
        fa(w,x,ya,rows,cols); fb(w,x,yb,rows,cols);
        for (size_t r=0;r<rows;r++) { if (!isfinite(yb[r]) || fabs((double)ya[r]-(double)yb[r]) > 1e-2) { fprintf(stderr, "RACE ABORT: q4 mismatch row %zu\n", r); return 1; } }
        for (int k=0;k<RACE_WARMUP;k++) { fa(w,x,ya,rows,cols); fb(w,x,yb,rows,cols); }
        for (int i=0;i<RACE_PAIRS;i++) {
            if ((i & 1) == 0) {
                uint64_t t0=pb_now_ns(); fa(w,x,ya,rows,cols); uint64_t t1=pb_now_ns(); fb(w,x,yb,rows,cols); uint64_t t2=pb_now_ns();
                a_ns[i]=t1-t0; b_ns[i]=t2-t1;
            } else {
                uint64_t t0=pb_now_ns(); fb(w,x,yb,rows,cols); uint64_t t1=pb_now_ns(); fa(w,x,ya,rows,cols); uint64_t t2=pb_now_ns();
                b_ns[i]=t1-t0; a_ns[i]=t2-t1;
            }
            pb_escape((uint64_t)(ya[i]*1000.0f) ^ (uint64_t)(yb[i]*1000.0f));
        }
        memset(yb, 0x5A, rows * sizeof(float));
        fb(w, x, yb, rows, cols);
        for (size_t r=0;r<rows;r++) { if (!isfinite(yb[r]) || fabs((double)ya[r]-(double)yb[r]) > 1e-2) { fprintf(stderr, "RACE ABORT: q4 post-race poisoned mismatch row %zu\n", r); return 1; } }
        pb_aligned_free64(w); pb_aligned_free64(x); pb_aligned_free64(ya); pb_aligned_free64(yb);
    } else if (strcmp(prob, "utf8_validate") == 0) {
        fn_utf8_t fa = (fn_utf8_t)must_sym(libA, "pb_utf8_validate");
        fn_utf8_t fb = (fn_utf8_t)must_sym(libB, "pb_utf8_validate");
        pb_rng_t rng; pb_rng_init(&rng, pb_runtime_entropy_u64(0x50425F5554463831ULL));
        const size_t CAP = 2u*1024u*1024u - (size_t)(pb_rng_u32(&rng) % 1024u);
        uint8_t *buf = (uint8_t *)malloc(CAP + 16);
        size_t len = 0;
        while (len + 4 <= CAP) {
            uint32_t p = pb_rng_u32(&rng) % 100u;
            uint32_t cp = (p<60)?(32u+pb_rng_u32(&rng)%95u):(p<75)?(0x00C0u+pb_rng_u32(&rng)%0x0400u):(p<95)?(0xAC00u+pb_rng_u32(&rng)%(0xD7A3u-0xAC00u)):(0x1F300u+pb_rng_u32(&rng)%0x34Fu);
            len += encode_utf8_cp(cp, buf + len);
        }
        int ea = fa(buf,len) ? 1 : 0, eb = fb(buf,len) ? 1 : 0;
        if (ea != 1 || eb != 1) { fprintf(stderr, "RACE ABORT: utf8 mismatch (%d vs %d)\n", ea, eb); return 1; }
        for (int w=0;w<RACE_WARMUP;w++) { pb_escape((uint64_t)fa(buf,len)); pb_escape((uint64_t)fb(buf,len)); }
        for (int i=0;i<RACE_PAIRS;i++) {
            int r1, r2;
            if ((i & 1) == 0) {
                uint64_t t0=pb_now_ns(); r1=fa(buf,len); uint64_t t1=pb_now_ns(); r2=fb(buf,len); uint64_t t2=pb_now_ns();
                a_ns[i]=t1-t0; b_ns[i]=t2-t1;
            } else {
                uint64_t t0=pb_now_ns(); r2=fb(buf,len); uint64_t t1=pb_now_ns(); r1=fa(buf,len); uint64_t t2=pb_now_ns();
                b_ns[i]=t1-t0; a_ns[i]=t2-t1;
            }
            if ((r1 ? 1 : 0) != 1 || (r2 ? 1 : 0) != 1) { fprintf(stderr, "RACE ABORT: utf8 timed pair %d mismatch\n", i); return 1; }
            pb_escape((uint64_t)(r1^r2));
        }
        /* Post-race anti-cheat trap: corrupt 1 byte near end of the exact same buffer -> must reject! */
        size_t poison_idx = len - 1u - (size_t)(pb_rng_u32(&rng) % 256u);
        buf[poison_idx] = 0xFFu;
        if (fb(buf, len) != 0) { fprintf(stderr, "RACE ABORT: utf8 post-race invalid-byte trap failed\n"); return 1; }
        free(buf);
    } else if (strcmp(prob, "lz4_block_decode") == 0) {
        fn_lz4_t fa = (fn_lz4_t)must_sym(libA, "pb_lz4_block_decode");
        fn_lz4_t fb = (fn_lz4_t)must_sym(libB, "pb_lz4_block_decode");
        const size_t RAW = 2u*1024u*1024u;
        uint8_t *raw=(uint8_t*)malloc(RAW), *comp=(uint8_t*)malloc(RAW+RAW/16+1024), *da=(uint8_t*)malloc(RAW), *db=(uint8_t*)malloc(RAW);
        pb_rng_t rng; pb_rng_init(&rng, pb_runtime_entropy_u64(0x50425F4C5A343031ULL));
        const char *tpls[] = {
            "{\"event\":\"burst_sample\",\"sku\":\"apple_m3_pro_arm64\",\"problem\":\"q4_gemv\",\"tier\":\"systems\",\"peak_ns\":",
            "\"cold_ns\":1750834,\"cv_pct\":4.21,\"isa\":[\"AdvSIMD\",\"FEAT_DotProd\",\"FEAT_FP16\"],\"verified\":\"V4\"}\n",
            "{\"event\":\"ab_vote\",\"ratio\":1.142,\"pairs\":20,\"ci95\":[1.12,1.16],\"node\":\"ap-northeast-2\",\"ok\":true}\n",
            "2026-12-30T14:00:00Z INFO tokbench::race champion=apple_m3_pro_neon_sdot8 challenger=rev3 status=promoted\n",
            "{\"payload\":\"0000000000000000\",\"hash\":\"e3b0c44298fc1c149afbf4c8996fb924\",\"seq\":",
        };
        size_t pos=0; uint32_t seq=1000;
        while (pos < RAW) {
            const char *t = tpls[pb_rng_u32(&rng)%5u]; size_t tl=strlen(t), take=(pos+tl<=RAW)?tl:(RAW-pos);
            memcpy(raw+pos, t, take); pos+=take;
            if (pos+12<RAW) { char num[16]; int n=snprintf(num,sizeof(num),"%u,",seq+(pb_rng_u32(&rng)%97u)); seq+=3; memcpy(raw+pos,num,(size_t)n); pos+=(size_t)n; }
        }
        size_t clen = pb_lz4_block_encode_ref(raw, RAW, comp, RAW+RAW/16+1024);
        size_t ra = fa(comp, clen, da, RAW), rb = fb(comp, clen, db, RAW);
        if (ra != RAW || rb != RAW || memcmp(da, db, RAW) != 0) { fprintf(stderr, "RACE ABORT: lz4 mismatch\n"); return 1; }
        for (int w=0;w<RACE_WARMUP;w++) { pb_escape(fa(comp,clen,da,RAW)); pb_escape(fb(comp,clen,db,RAW)); }
        for (int i=0;i<RACE_PAIRS;i++) {
            size_t r1, r2;
            if ((i & 1) == 0) {
                uint64_t t0=pb_now_ns(); r1=fa(comp,clen,da,RAW); uint64_t t1=pb_now_ns(); r2=fb(comp,clen,db,RAW); uint64_t t2=pb_now_ns();
                a_ns[i]=t1-t0; b_ns[i]=t2-t1;
            } else {
                uint64_t t0=pb_now_ns(); r2=fb(comp,clen,db,RAW); uint64_t t1=pb_now_ns(); r1=fa(comp,clen,da,RAW); uint64_t t2=pb_now_ns();
                b_ns[i]=t1-t0; a_ns[i]=t2-t1;
            }
            if (r1 != RAW || r2 != RAW) { fprintf(stderr, "RACE ABORT: lz4 timed pair %d ret mismatch\n", i); return 1; }
            pb_escape(r1^r2^da[i]^db[i]);
        }
        memset(db, 0x5A, RAW);
        size_t r_chk = fb(comp, clen, db, RAW);
        if (r_chk != RAW || memcmp(da, db, RAW) != 0) { fprintf(stderr, "RACE ABORT: lz4 post-race poisoned output mismatch\n"); return 1; }
        free(raw); free(comp); free(da); free(db);
    } else {
        fprintf(stderr, "FATAL: unknown problem `%s`\n", prob);
        return 2;
    }

    emit_race_json(prob, a_ns, b_ns, RACE_PAIRS);
    pb_dlclose(libA);
    pb_dlclose(libB);
    return 0;
}
