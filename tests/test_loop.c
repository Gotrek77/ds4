#define _POSIX_C_SOURCE 200809L   /* mkdtemp */
#include "ds4_loop.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int failures;

#define CHECK(cond) do { \
    if (!(cond)) { fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); failures++; } \
} while (0)

enum { HC = 2, D = 8, ER = 3, CORE0 = 4, CORE1 = 6, PASSES = 2, CODA = 7 };

static unsigned rng = 1u;
static float frand(void) {
    rng = rng * 1103515245u + 12345u;
    return ((float)((rng >> 8) & 0xffff) / 65535.0f - 0.5f);
}

static void put_u32(FILE *fp, uint32_t v) {
    unsigned char b[4] = {(unsigned char)v, (unsigned char)(v >> 8),
                          (unsigned char)(v >> 16), (unsigned char)(v >> 24)};
    fwrite(b, 1, 4, fp);
}

static void put_f32(FILE *fp, const float *v, size_t n) {
    fwrite(v, sizeof(float), n, fp);
}

/* Reference copies of what the file holds. */
static float gs[HC * D], gm[HC * D], ea[2 * D * ER], eb[ER * D];
typedef struct { uint32_t groups, in, rank, out; float a[2 * 6 * 2], b[2 * 2 * 5]; } ref_lora;
static ref_lora wo_a = {2, 6, 2, 5, {0}, {0}};   /* grouped site on a core layer */
static ref_lora w2 = {1, 4, 2, 3, {0}, {0}};     /* plain site on the coda layer */

static void fill(float *v, size_t n, float scale) {
    for (size_t i = 0; i < n; i++) v[i] = frand() * scale;
}

static void write_adapter(const char *path, bool zero_gates) {
    fill(gs, HC * D, 2.0f);
    fill(gm, HC * D, 2.0f);
    if (zero_gates) {
        memset(gs, 0, sizeof(gs));
        memset(gm, 0, sizeof(gm));
    }
    fill(ea, 2 * D * ER, 1.0f);
    fill(eb, ER * D, 1.0f);
    fill(wo_a.a, wo_a.groups * wo_a.in * wo_a.rank, 1.0f);
    fill(wo_a.b, wo_a.groups * wo_a.rank * wo_a.out, 1.0f);
    fill(w2.a, w2.in * w2.rank, 1.0f);
    fill(w2.b, w2.rank * w2.out, 1.0f);
    FILE *fp = fopen(path, "wb");
    fwrite(DS4_LOOP_MAGIC, 1, 8, fp);
    const uint32_t header[] = {CORE0, CORE1, PASSES, HC, D, ER, 2};
    for (size_t i = 0; i < sizeof(header) / sizeof(header[0]); i++) put_u32(fp, header[i]);
    put_f32(fp, gs, HC * D);
    put_f32(fp, gm, HC * D);
    put_f32(fp, ea, 2 * D * ER);
    put_f32(fp, eb, ER * D);
    put_u32(fp, CORE0);
    put_u32(fp, 1u << DS4_LOOP_WO_A);
    put_u32(fp, wo_a.groups); put_u32(fp, wo_a.in); put_u32(fp, wo_a.rank); put_u32(fp, wo_a.out);
    put_f32(fp, wo_a.a, wo_a.groups * wo_a.in * wo_a.rank);
    put_f32(fp, wo_a.b, wo_a.groups * wo_a.rank * wo_a.out);
    put_u32(fp, CODA);
    put_u32(fp, 1u << DS4_LOOP_W2);
    put_u32(fp, w2.groups); put_u32(fp, w2.in); put_u32(fp, w2.rank); put_u32(fp, w2.out);
    put_f32(fp, w2.a, w2.in * w2.rank);
    put_f32(fp, w2.b, w2.rank * w2.out);
    fclose(fp);
}

static double rms(const double *x, int n) {
    double s = 0;
    for (int i = 0; i < n; i++) s += x[i] * x[i];
    return sqrt(s / n + 1e-6);
}

static bool close_bf16(float got, double want) {
    /* One BF16 ulp of the result, plus float noise. */
    return fabs(got - want) <= fabs(want) / 128.0 + 1e-5;
}

static void test_bf16(void) {
    CHECK(ds4_loop_bf16(1.0f) == 1.0f);
    CHECK(ds4_loop_bf16(1.0f + 1.0f / 256.0f) == 1.0f);           /* tie -> even */
    CHECK(ds4_loop_bf16(1.0f + 3.0f / 256.0f) == 1.0f + 4.0f / 256.0f);
    CHECK(ds4_loop_bf16(-2.5f) == -2.5f);
    /* Bit patterns, not isnan/isinf: the engine and this test build with
     * -ffast-math, which may fold float classification away. */
    const uint32_t nan_bits = 0x7fc00001u, inf_bits = 0x7f800000u;
    float v;
    uint32_t u;
    memcpy(&v, &nan_bits, 4);
    v = ds4_loop_bf16(v);
    memcpy(&u, &v, 4);
    CHECK((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0);
    memcpy(&v, &inf_bits, 4);
    v = ds4_loop_bf16(v);
    memcpy(&u, &v, 4);
    CHECK(u == inf_bits);
}

static void test_entry(const ds4_loop *loop) {
    float anchor[HC * D], s[HC * D], out[HC * D];
    fill(anchor, HC * D, 4.0f);
    fill(s, HC * D, 3.0f);
    const ds4_loop_entry *e = ds4_loop_entry_for_pass(loop, 1);
    CHECK(e == ds4_loop_entry_for_pass(loop, 5));   /* deeper passes clamp */
    CHECK(ds4_loop_entry_for_pass(loop, 0) == NULL);
    ds4_loop_entry_apply(loop, e, anchor, s, out);
    for (int h = 0; h < HC; h++) {
        double a[D], sv[D], ns[D], na[D], pair[2 * D], t[ER] = {0};
        for (int i = 0; i < D; i++) { a[i] = anchor[h * D + i]; sv[i] = s[h * D + i]; }
        const double ra = rms(a, D), rs = rms(sv, D);
        for (int i = 0; i < D; i++) { ns[i] = sv[i] / rs; na[i] = a[i] / ra; }
        const double rns = rms(ns, D);
        for (int i = 0; i < D; i++) { pair[i] = ns[i]; pair[D + i] = na[i]; }
        for (int i = 0; i < 2 * D; i++) for (int k = 0; k < ER; k++) t[k] += pair[i] * ea[i * ER + k];
        for (int i = 0; i < D; i++) {
            double delta = 0;
            for (int k = 0; k < ER; k++) delta += t[k] * eb[k * D + i];
            const double want = a[i] + tanh(gs[h * D + i]) * (ns[i] * ra / rns - a[i]) +
                                gm[h * D + i] * delta;
            CHECK(close_bf16(out[h * D + i], want));
            CHECK(out[h * D + i] == ds4_loop_bf16(out[h * D + i]));
        }
    }
}

static void test_zero_entry(const ds4_loop *loop) {
    float anchor[HC * D], s[HC * D], out[HC * D];
    fill(anchor, HC * D, 4.0f);
    fill(s, HC * D, 3.0f);
    const ds4_loop_entry *e = ds4_loop_entry_for_pass(loop, 1);
    CHECK(e->zero);
    ds4_loop_entry_apply(loop, e, anchor, s, out);
    CHECK(!memcmp(out, anchor, sizeof(out)));   /* stock model, bit for bit */
}

static void test_cd(void) {
    float f[HC * D], r[HC * D], out[HC * D];
    fill(f, HC * D, 4.0f);
    fill(r, HC * D, 4.0f);
    ds4_loop_cd_apply(f, r, 0.0f, HC, D, out);
    CHECK(!memcmp(out, f, sizeof(out)));
    ds4_loop_cd_apply(f, r, 0.3f, HC, D, out);
    for (int h = 0; h < HC; h++) {
        double p[D], fd[D];
        for (int i = 0; i < D; i++) {
            fd[i] = f[h * D + i];
            p[i] = fd[i] + 0.3 * (fd[i] - r[h * D + i]);
        }
        const double scale = rms(fd, D) / rms(p, D);
        for (int i = 0; i < D; i++) CHECK(close_bf16(out[h * D + i], p[i] * scale));
    }
    /* In place. */
    float g[HC * D];
    memcpy(g, f, sizeof(g));
    ds4_loop_cd_apply(g, r, 0.3f, HC, D, g);
    CHECK(!memcmp(g, out, sizeof(g)));
}

static void check_lora(const ds4_loop *loop, const ds4_loop_lora *l, const ref_lora *ref) {
    float x[2 * 6], y[2 * 5], y0[2 * 5];
    fill(x, ref->groups * ref->in, 2.0f);
    fill(y, ref->groups * ref->out, 2.0f);
    for (uint32_t i = 0; i < ref->groups * ref->out; i++) y[i] = ds4_loop_bf16(y[i]);
    memcpy(y0, y, sizeof(y));
    ds4_loop_lora_add(loop, l, x, y);
    for (uint32_t g = 0; g < ref->groups; g++) {
        double t[2] = {0};
        for (uint32_t i = 0; i < ref->in; i++)
            for (uint32_t k = 0; k < ref->rank; k++)
                t[k] += x[g * ref->in + i] * ref->a[(g * ref->in + i) * ref->rank + k];
        for (uint32_t o = 0; o < ref->out; o++) {
            double d = 0;
            for (uint32_t k = 0; k < ref->rank; k++)
                d += t[k] * ref->b[(g * ref->rank + k) * ref->out + o];
            const float want = ds4_loop_bf16(y0[g * ref->out + o] + ds4_loop_bf16((float)d));
            CHECK(close_bf16(y[g * ref->out + o], want));
        }
    }
}

static void test_sites(const ds4_loop *loop) {
    /* Core layers adapt only on repeated passes, coda layers only when looped. */
    CHECK(ds4_loop_lora_for(loop, CORE0, 0, 2, DS4_LOOP_WO_A) == NULL);
    const ds4_loop_lora *core = ds4_loop_lora_for(loop, CORE0, 1, 2, DS4_LOOP_WO_A);
    CHECK(core != NULL);
    CHECK(ds4_loop_lora_for(loop, CORE0, 1, 2, DS4_LOOP_WQ_A) == NULL);   /* absent site */
    CHECK(ds4_loop_lora_for(loop, CODA, 0, 1, DS4_LOOP_W2) == NULL);      /* not looped */
    const ds4_loop_lora *coda = ds4_loop_lora_for(loop, CODA, 0, 2, DS4_LOOP_W2);
    CHECK(coda != NULL);
    CHECK(ds4_loop_lora_for(loop, CORE0 - 1, 1, 2, DS4_LOOP_WO_A) == NULL);  /* prelude */
    if (core) check_lora(loop, core, &wo_a);
    if (coda) check_lora(loop, coda, &w2);
}

/* The device pack holds block-diagonal A^T [groups*rank][groups*in] and
 * B^T [groups*out][groups*rank]: one product computes every group. */
static void test_pack(ds4_loop *loop) {
    CHECK(ds4_loop_pack(loop) == 0);
    CHECK(loop->pack != NULL && loop->pack_bytes > 0 && loop->max_rank == 4);
    const ds4_loop_lora *l = ds4_loop_lora_for(loop, CORE0, 1, 2, DS4_LOOP_WO_A);
    if (!loop->pack || !l) return;
    CHECK(l->a_off % 256 == 0 && l->b_off % 256 == 0);
    CHECK(l->dev_in == 12 && l->dev_rank == 4 && l->dev_out == 10);
    const float *at = (const float *)((const char *)loop->pack + l->a_off);
    const float *bt = (const float *)((const char *)loop->pack + l->b_off);
    for (uint32_t r = 0; r < l->dev_rank; r++)
        for (uint32_t c = 0; c < l->dev_in; c++) {
            const uint32_t g = r / l->rank, k = r % l->rank;
            const float want = c / l->in == g ? wo_a.a[(g * l->in + c % l->in) * l->rank + k] : 0.0f;
            CHECK(at[r * l->dev_in + c] == want);
        }
    for (uint32_t r = 0; r < l->dev_out; r++)
        for (uint32_t c = 0; c < l->dev_rank; c++) {
            const uint32_t g = r / l->out, o = r % l->out;
            const float want = c / l->rank == g ? wo_a.b[(g * l->rank + c % l->rank) * l->out + o] : 0.0f;
            CHECK(bt[r * l->dev_rank + c] == want);
        }
    /* The packed product equals the grouped host product. */
    float x[12], t[4] = {0}, y[10] = {0}, ref[10];
    fill(x, 12, 2.0f);
    for (uint32_t r = 0; r < 4; r++) for (uint32_t c = 0; c < 12; c++) t[r] += at[r * 12 + c] * x[c];
    for (uint32_t r = 0; r < 10; r++) for (uint32_t c = 0; c < 4; c++) y[r] += bt[r * 4 + c] * t[c];
    memset(ref, 0, sizeof(ref));
    ds4_loop_lora_add(loop, l, x, ref);   /* ref = bf16(0 + bf16(delta)) */
    for (uint32_t r = 0; r < 10; r++) CHECK(close_bf16(ref[r], y[r]));
}

/* Independent FNV-1a of a whole file, the identity saved loop state carries. */
static uint32_t fnv1a_file(const char *path) {
    FILE *fp = fopen(path, "rb");
    uint32_t h = 2166136261u;
    int c;
    if (!fp) return 0;
    while ((c = fgetc(fp)) != EOF) h = (h ^ (uint32_t)c) * 16777619u;
    fclose(fp);
    return h;
}

static void test_bad_files(const char *dir) {
    char path[512];
    snprintf(path, sizeof(path), "%s/bad.loop", dir);
    FILE *fp = fopen(path, "wb");
    fwrite("DS4LOOP1", 1, 8, fp);
    put_u32(fp, CORE0);
    fclose(fp);
    ds4_loop *loop = NULL;
    char err[256];
    CHECK(ds4_loop_load(&loop, path, err, sizeof(err)) != 0 && loop == NULL);
    CHECK(strstr(err, "truncated") != NULL);
    fp = fopen(path, "wb");
    fwrite("NOTALOOP", 1, 8, fp);
    fclose(fp);
    CHECK(ds4_loop_load(&loop, path, err, sizeof(err)) != 0);
    unlink(path);
}

int main(void) {
    char dir[] = "/tmp/ds4-loop-test-XXXXXX";
    if (!mkdtemp(dir)) { perror("mkdtemp"); return 1; }
    char path[512];
    snprintf(path, sizeof(path), "%s/a.loop", dir);
    test_bf16();
    uint32_t hashes[2] = {0, 0};
    for (int zero = 0; zero < 2; zero++) {
        write_adapter(path, zero != 0);
        ds4_loop *loop = NULL;
        char err[256];
        CHECK(ds4_loop_load(&loop, path, err, sizeof(err)) == 0);
        if (!loop) { fprintf(stderr, "%s\n", err); break; }
        CHECK(loop->core_start == CORE0 && loop->core_end == CORE1 && loop->passes == PASSES);
        hashes[zero] = loop->file_hash;
        CHECK(loop->file_hash == fnv1a_file(path));
        if (zero) test_zero_entry(loop);
        else test_entry(loop);
        test_cd();
        test_sites(loop);
        test_pack(loop);
        ds4_loop_free(loop);
    }
    /* Saved loop state is keyed on the file hash: different adapters differ. */
    CHECK(hashes[0] != hashes[1]);
    /* A trailing byte is refused. */
    FILE *fp = fopen(path, "ab");
    fputc(0, fp);
    fclose(fp);
    ds4_loop *loop = NULL;
    char err[256];
    CHECK(ds4_loop_load(&loop, path, err, sizeof(err)) != 0);
    unlink(path);
    test_bad_files(dir);
    rmdir(dir);
    if (failures) {
        fprintf(stderr, "test_loop: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_loop: ok\n");
    return 0;
}
