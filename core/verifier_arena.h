#ifndef TOKBENCH_VERIFIER_ARENA_H
#define TOKBENCH_VERIFIER_ARENA_H

/* Reusable guard-page arena for exhaustive sweeps. pb_alloc_guarded_ex() maps
 * fresh pages per call, which is too slow for 10^5..10^7 cases; the arena maps
 * once and re-places each case flush against a PROT_NONE page:
 *   mode 0: ptr[size] faults (over-read / over-write)
 *   mode 1: ptr[-1]   faults (under-read / under-write)
 * The opposite side carries a PB_ARENA_CANARY-byte write canary. */
#include "verifier_common.h"

#define PB_ARENA_CANARY 64u

typedef struct {
    pb_guarded_buf_t buf[2];
    size_t cap;
} pb_arena_t;

static inline pb_arena_t pb_arena_new(size_t max_size) {
    pb_arena_t a;
    a.cap = (max_size + PB_ARENA_CANARY + 63u) & ~(size_t)63u;
    a.buf[0] = pb_alloc_guarded_ex(a.cap, 1, 0);
    a.buf[1] = pb_alloc_guarded_ex(a.cap, 1, 1);
    return a;
}

static inline uint8_t *pb_arena_place(pb_arena_t *a, size_t size, int mode) {
    if (size + PB_ARENA_CANARY > a->cap) {
        fprintf(stderr, "INTERNAL: verifier arena too small (%zu > %zu)\n", size, a->cap);
        exit(2);
    }
    uint8_t *base = (uint8_t *)a->buf[mode].ptr;
    uint8_t *p = mode ? base : base + a->cap - size;
    memset(mode ? p + size : p - PB_ARENA_CANARY, 0xA5, PB_ARENA_CANARY);
    return p;
}

static inline int pb_arena_intact(const uint8_t *p, size_t size, int mode) {
    const uint8_t *c = mode ? p + size : p - PB_ARENA_CANARY;
    for (size_t i = 0; i < PB_ARENA_CANARY; i++) {
        if (c[i] != 0xA5u) return 0;
    }
    return 1;
}

static inline void pb_arena_free(pb_arena_t *a) {
    pb_free_guarded(&a->buf[0]);
    pb_free_guarded(&a->buf[1]);
}

#endif /* TOKBENCH_VERIFIER_ARENA_H */
