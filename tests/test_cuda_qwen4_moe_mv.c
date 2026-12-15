/* Qwen4-35B decode MoE matvec on CUDA: accuracy against a CPU reference and
 * timing.
 *
 * Synthetic Q4_K routed experts (256 x gate/up 2048->512, down 512->2048) and
 * BF16 shared experts, one copy per layer, with a rotating expert selection so
 * the working set exceeds the L2 cache as in real decode. The first launch is
 * checked against a double-precision dequantized reference; then each
 * projection is timed and its effective bandwidth printed.
 *
 * Usage: test_cuda_qwen4_moe_mv [tokens 1..4] */
#define _GNU_SOURCE
#include "ds4_gpu.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

enum { NE = 256, NS = 8, E = 2048, F = 512, LAYERS = 40, ITERS = 400, Q4K = 12, BF16 = 30,
       Q4K_BLOCK = 144, Q4K_VALUES = 256 };
/* fp32 accumulation over 2048 terms: well above rounding, well below a layout bug. */
static const double MAX_REL_ERROR = 1e-5;

static uint32_t state = 12345;
static uint32_t random_bits(void) { state = state * 1664525u + 1013904223u; return state; }

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static double half_value(const unsigned char *p) {
    const uint16_t h = (uint16_t)(p[0] | p[1] << 8);
    const int exp = (h >> 10) & 31, man = h & 1023;
    const double v = exp ? ldexp(1024 + man, exp - 25) : ldexp(man, -24);
    return h & 0x8000 ? -v : v;
}

static double bf16_value(const unsigned char *p) {
    const uint32_t bits = (uint32_t)(p[0] | p[1] << 8) << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

/* Value j of a Q4_K row, following ggml's block_q4_K layout. */
static double q4k_value(const unsigned char *row, unsigned j) {
    const unsigned char *b = row + (size_t)(j / Q4K_VALUES) * Q4K_BLOCK, *s = b + 4, *qs = b + 16;
    const unsigned i = j % Q4K_VALUES, g = i / 32;
    unsigned sc, mn;
    if (g < 4) { sc = s[g] & 63; mn = s[g + 4] & 63; }
    else { sc = (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4); mn = (s[g + 4] >> 4) | ((s[g] >> 6) << 4); }
    const unsigned q = (qs[i / 64 * 32 + i % 32] >> (4 * (g & 1))) & 15;
    return half_value(b) * sc * q - half_value(b + 2) * mn;
}

static double row_dot(const unsigned char *row, int bf16, const float *x, unsigned n) {
    double acc = 0;
    for (unsigned k = 0; k < n; k++) acc += (bf16 ? bf16_value(row + 2 * k) : q4k_value(row, k)) * x[k];
    return acc;
}

static void fill_q4k(unsigned char *p, uint64_t blocks) {
    for (uint64_t b = 0; b < blocks; b++, p += Q4K_BLOCK) {
        const uint16_t d = 0x1000u + random_bits() % 2048u, dmin = 0x0c00u + random_bits() % 2048u;
        memcpy(p, &d, 2); memcpy(p + 2, &dmin, 2);
        for (unsigned i = 4; i < Q4K_BLOCK; i++) p[i] = random_bits() >> 24;
    }
}

static void fill_bf16(unsigned char *p, uint64_t n) {
    for (uint64_t i = 0; i < n; i++) {
        const uint16_t v = (uint16_t)(0x3c00u + random_bits() % 0x200u) | (random_bits() & 0x8000u);
        memcpy(p + 2 * i, &v, 2);
    }
}

static double rel_error(const float *got, const double *ref, size_t n) {
    double err = 0, scale = 0;
    for (size_t i = 0; i < n; i++) { err = fmax(err, fabs(got[i] - ref[i])); scale = fmax(scale, fabs(ref[i])); }
    return err / scale;
}

int main(int argc, char **argv) {
    const uint32_t T = argc > 1 ? (uint32_t)atoi(argv[1]) : 1;
    CHECK(T >= 1 && T <= 4);
    const uint64_t up_bytes = (uint64_t)NE * F * (E / Q4K_VALUES) * Q4K_BLOCK;       /* gate or up */
    const uint64_t down_bytes = (uint64_t)NE * E * (F / Q4K_VALUES) * Q4K_BLOCK;
    const uint64_t shared_bytes = (uint64_t)3 * F * E * 2;                            /* gate, up, down */
    const uint64_t gate_off = 0, up_off = up_bytes, down_off = 2 * up_bytes, shared_off = down_off + down_bytes;
    const uint64_t size = shared_off + LAYERS * shared_bytes;
    unsigned char *map = malloc(size);
    CHECK(map);
    fill_q4k(map, 2 * up_bytes / Q4K_BLOCK + down_bytes / Q4K_BLOCK);
    fill_bf16(map + shared_off, LAYERS * shared_bytes / 2);
    /* Device-resident weights: the test times the kernel, not host mapping. */
    setenv("DS4_CUDA_COPY_MODEL", "1", 1);
    CHECK(ds4_gpu_init());
    CHECK(ds4_gpu_set_model_map(map, size));

    /* Distinct experts per token, rotating through all 256 across launches. */
    int *sel = malloc((size_t)ITERS * T * NS * sizeof(int));
    float *x = malloc((size_t)T * E * sizeof(float));
    CHECK(sel && x);
    for (uint32_t it = 0; it < ITERS; it++)
        for (uint32_t t = 0; t < T; t++)
            for (uint32_t s = 0; s < NS; s++)
                sel[((size_t)it * T + t) * NS + s] = (int)((it * 37u + t * 101u + s * 29u) % NE);
    for (uint32_t i = 0; i < T * E; i++) x[i] = ((int32_t)(random_bits() >> 16) - 32768) / 32768.0f;

    const size_t nm = (size_t)T * (NS + 1) * F, np = (size_t)T * (NS + 1) * E;
    ds4_gpu_tensor *gsel = ds4_gpu_tensor_alloc((uint64_t)ITERS * T * NS * 4);
    ds4_gpu_tensor *gx = ds4_gpu_tensor_alloc((uint64_t)T * E * 4);
    ds4_gpu_tensor *gmid = ds4_gpu_tensor_alloc(nm * 4);
    ds4_gpu_tensor *gpart = ds4_gpu_tensor_alloc(np * 4);
    CHECK(gsel && gx && gmid && gpart);
    CHECK(ds4_gpu_tensor_write(gsel, 0, sel, (uint64_t)ITERS * T * NS * 4));
    CHECK(ds4_gpu_tensor_write(gx, 0, x, (uint64_t)T * E * 4));
    ds4_gpu_tensor *views[ITERS];
    for (uint32_t it = 0; it < ITERS; it++) {
        views[it] = ds4_gpu_tensor_view(gsel, (uint64_t)it * T * NS * 4, (uint64_t)T * NS * 4);
        CHECK(views[it]);
    }
#define SHARED(it, m) (shared_off + (it) % LAYERS * shared_bytes + (uint64_t)(m) * F * E * 2)
#define MID(it) ds4_gpu_qwen4_moe_mid_tensor(gmid, gx, views[it], map, size, gate_off, up_off, Q4K, NE, T, NS, E, F, \
        SHARED(it, 0), SHARED(it, 1), BF16)
#define DOWN(it) ds4_gpu_qwen4_moe_down_tensor(gpart, gmid, views[it], map, size, down_off, Q4K, NE, T, NS, F, E, \
        SHARED(it, 2), BF16)

    /* Accuracy of launch 0; down is checked on the GPU's own mid values. */
    float *mid = malloc(nm * 4), *part = malloc(np * 4);
    double *rmid = malloc(nm * sizeof(double)), *rpart = malloc(np * sizeof(double));
    CHECK(mid && part && rmid && rpart);
    CHECK(MID(0) && DOWN(0) && ds4_gpu_synchronize());
    CHECK(ds4_gpu_tensor_read(gmid, 0, mid, nm * 4) && ds4_gpu_tensor_read(gpart, 0, part, np * 4));
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t s = 0; s <= NS; s++) {
            const int shared = s == NS, e = shared ? 0 : sel[t * NS + s];
            const float *mt = mid + ((size_t)t * (NS + 1) + s) * F;
            for (uint32_t f = 0; f < F; f++) {
                const unsigned char *g = shared ? map + SHARED(0, 0) + (size_t)f * E * 2
                    : map + gate_off + ((size_t)e * F + f) * (E / Q4K_VALUES) * Q4K_BLOCK;
                const unsigned char *u = shared ? map + SHARED(0, 1) + (size_t)f * E * 2
                    : map + up_off + ((size_t)e * F + f) * (E / Q4K_VALUES) * Q4K_BLOCK;
                const double a = row_dot(g, shared, x + (size_t)t * E, E), b = row_dot(u, shared, x + (size_t)t * E, E);
                rmid[((size_t)t * (NS + 1) + s) * F + f] = a / (1 + exp(-a)) * b;
            }
            for (uint32_t d = 0; d < E; d++) {
                const unsigned char *w = shared ? map + SHARED(0, 2) + (size_t)d * F * 2
                    : map + down_off + ((size_t)e * E + d) * (F / Q4K_VALUES) * Q4K_BLOCK;
                rpart[((size_t)t * (NS + 1) + s) * E + d] = row_dot(w, shared, mt, F);
            }
        }
    }
    const double em = rel_error(mid, rmid, nm), ep = rel_error(part, rpart, np);
    printf("T=%u accuracy: mid %.2e, down %.2e (max |diff| / max |ref|)\n", T, em, ep);
    CHECK(em < MAX_REL_ERROR && ep < MAX_REL_ERROR);

    /* Bytes per launch assume distinct experts per token, as generated. */
    const double mid_bytes = (double)T * NS * 2 * F * (E / Q4K_VALUES) * Q4K_BLOCK + 2.0 * F * E * 2;
    const double down_bytes_per = (double)T * NS * E * (F / Q4K_VALUES) * Q4K_BLOCK + (double)F * E * 2;
    for (int rep = 0; rep < 3; rep++) {
        CHECK(ds4_gpu_synchronize());
        const double t0 = now();
        for (uint32_t it = 0; it < ITERS; it++) CHECK(MID(it));
        CHECK(ds4_gpu_synchronize());
        const double t1 = now();
        for (uint32_t it = 0; it < ITERS; it++) CHECK(DOWN(it));
        CHECK(ds4_gpu_synchronize());
        const double t2 = now();
        const double um = (t1 - t0) / ITERS * 1e6, ud = (t2 - t1) / ITERS * 1e6;
        printf("T=%u mid %.1f us (%.0f GB/s)  down %.1f us (%.0f GB/s)\n",
               T, um, mid_bytes / um * 1e-3, ud, down_bytes_per / ud * 1e-3);
    }
    printf("CUDA Qwen4 MoE matvec T=%u: PASS\n", T);
    return 0;
}
