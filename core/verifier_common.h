#ifndef TOKBENCH_VERIFIER_COMMON_H
#define TOKBENCH_VERIFIER_COMMON_H

#if !defined(_WIN32) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

typedef struct { uint64_t state; } pb_rng_t;

static inline void pb_rng_init(pb_rng_t *rng, uint64_t seed) {
    rng->state = seed ? seed : 0x9E3779B97F4A7C15ULL;
}

static inline uint64_t pb_rng_next(pb_rng_t *rng) {
    uint64_t z = (rng->state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint32_t pb_rng_u32(pb_rng_t *rng) {
    return (uint32_t)(pb_rng_next(rng) >> 32);
}

static inline double pb_rng_f64(pb_rng_t *rng) {
    return (double)(pb_rng_next(rng) >> 11) * (1.0 / 9007199254740992.0);
}

static inline uint64_t pb_parse_seed(int argc, char **argv) {
    if (argc >= 2) return strtoull(argv[1], NULL, 16);
    return 0xC0FFEE123456789BULL;
}

typedef struct {
    void  *base;
    size_t map_len;
    size_t data_offset;
    size_t data_bytes;
    void  *ptr;
    size_t size;
} pb_guarded_buf_t;

static inline uint64_t pb_runtime_entropy_u64(uint64_t salt) {
    uint64_t v = salt ^ (uint64_t)(uintptr_t)&salt;
#if defined(_WIN32)
    LARGE_INTEGER qpc;
    QueryPerformanceCounter(&qpc);
    v ^= (uint64_t)qpc.QuadPart * 0x9E3779B97F4A7C15ULL;
    v ^= ((uint64_t)GetCurrentProcessId() << 32);
#else
    v ^= ((uint64_t)getpid() << 32);
    FILE *ur = fopen("/dev/urandom", "rb");
    if (ur) {
        uint64_t r = 0;
        if (fread(&r, sizeof(r), 1, ur) == 1) v ^= r;
        fclose(ur);
    }
#endif
    pb_rng_t mix;
    pb_rng_init(&mix, v ? v : 0xA5A5A5A55A5A5A5AULL);
    return pb_rng_next(&mix);
}

static inline pb_guarded_buf_t pb_alloc_guarded_ex(size_t size, size_t align, int guard_front) {
    pb_guarded_buf_t g;
    memset(&g, 0, sizeof(g));
    if (align == 0) align = 1;

#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    size_t page_sz = (si.dwPageSize > 0) ? (size_t)si.dwPageSize : 4096;

    size_t data_pages = (size + align + page_sz - 1) / page_sz;
    if (data_pages == 0) data_pages = 1;
    size_t data_bytes = data_pages * page_sz;
    size_t front_pages = guard_front ? 1u : 0u;
    size_t data_offset = front_pages * page_sz;
    size_t total_len  = data_offset + data_bytes + page_sz;

    void *base = VirtualAlloc(NULL, total_len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!base) {
        fprintf(stderr, "FATAL: VirtualAlloc failed (%zu bytes)\n", size);
        exit(2);
    }
    DWORD old_prot = 0;
    if (guard_front) {
        if (!VirtualProtect((uint8_t *)base, page_sz, PAGE_NOACCESS, &old_prot)) {
            fprintf(stderr, "FATAL: VirtualProtect front guard page failed\n");
            VirtualFree(base, 0, MEM_RELEASE);
            exit(2);
        }
    }
    if (!VirtualProtect((uint8_t *)base + data_offset + data_bytes, page_sz, PAGE_NOACCESS, &old_prot)) {
        fprintf(stderr, "FATAL: VirtualProtect guard page failed\n");
        VirtualFree(base, 0, MEM_RELEASE);
        exit(2);
    }
#else
    long page_sz_l = sysconf(_SC_PAGESIZE);
    size_t page_sz = (page_sz_l > 0) ? (size_t)page_sz_l : 16384;

    size_t data_pages = (size + align + page_sz - 1) / page_sz;
    if (data_pages == 0) data_pages = 1;
    size_t data_bytes = data_pages * page_sz;
    size_t front_pages = guard_front ? 1u : 0u;
    size_t data_offset = front_pages * page_sz;
    size_t total_len  = data_offset + data_bytes + page_sz;

    void *base = mmap(NULL, total_len, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANON, -1, 0);
    if (base == MAP_FAILED) {
        fprintf(stderr, "FATAL: mmap failed (%zu bytes)\n", size);
        exit(2);
    }
    if (guard_front) {
        if (mprotect((uint8_t *)base, page_sz, PROT_NONE) != 0) {
            fprintf(stderr, "FATAL: mprotect front guard page failed\n");
            munmap(base, total_len);
            exit(2);
        }
    }
    if (mprotect((uint8_t *)base + data_offset + data_bytes, page_sz, PROT_NONE) != 0) {
        fprintf(stderr, "FATAL: mprotect guard page failed\n");
        munmap(base, total_len);
        exit(2);
    }
#endif

    uint8_t *data_base = (uint8_t *)base + data_offset;
    memset(data_base, 0xA5, data_bytes);
    uintptr_t start_addr;
    if (guard_front) {
        /* Place buffer immediately after front PROT_NONE page so ptr[-1] faults. */
        start_addr = (uintptr_t)data_base;
    } else {
        /* Place buffer right before back PROT_NONE page so ptr[size] faults. */
        uintptr_t guard_addr = (uintptr_t)(data_base + data_bytes);
        start_addr = (guard_addr - size) & ~(uintptr_t)(align - 1);
    }

    g.base        = base;
    g.map_len     = total_len;
    g.data_offset = data_offset;
    g.data_bytes  = data_bytes;
    g.ptr         = (void *)start_addr;
    g.size        = size;
    return g;
}

static inline pb_guarded_buf_t pb_alloc_guarded(size_t size, size_t align) {
    return pb_alloc_guarded_ex(size, align, 0);
}

static inline pb_guarded_buf_t pb_alloc_guarded_front(size_t size, size_t align) {
    return pb_alloc_guarded_ex(size, align, 1);
}

static inline void pb_free_guarded(pb_guarded_buf_t *g) {
    if (g && g->base) {
        const uint8_t *data_b = (const uint8_t *)g->base + g->data_offset;
        const uint8_t *ptr_b  = (const uint8_t *)g->ptr;
        size_t front_slack = (size_t)(ptr_b - data_b);
        for (size_t i = 0; i < front_slack; i++) {
            if (data_b[i] != 0xA5u) {
                fprintf(stderr, "FATAL: guard buffer underflow canary corrupted at offset -%zu\n",
                        front_slack - i);
                exit(1);
            }
        }
        size_t back_start = front_slack + g->size;
        for (size_t i = back_start; i < g->data_bytes; i++) {
            if (data_b[i] != 0xA5u) {
                fprintf(stderr, "FATAL: guard buffer overflow slack canary corrupted at offset +%zu\n",
                        i - back_start);
                exit(1);
            }
        }
#if defined(_WIN32)
        VirtualFree(g->base, 0, MEM_RELEASE);
#else
        munmap(g->base, g->map_len);
#endif
        memset(g, 0, sizeof(*g));
    }
}

#endif /* TOKBENCH_VERIFIER_COMMON_H */
