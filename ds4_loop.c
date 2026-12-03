#if !defined(_GNU_SOURCE) && !defined(_DEFAULT_SOURCE)
#define _DEFAULT_SOURCE   /* MAP_ANON */
#endif
#include "ds4_loop.h"

#include <math.h>
#include <stdarg.h>
#include <sys/mman.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The file written by gguf-tools/loop_adapter.py, all little-endian:
 *
 *   "DS4LOOP1"
 *   u32 core_start, core_end, passes, hc, hidden, entry_rank, n_layers
 *   per pass q = 1 .. passes-1:
 *       f32 gs[hc*hidden], gm[hc*hidden], a[2*hidden*entry_rank], b[entry_rank*hidden]
 *   per adapted layer:
 *       u32 layer, site_mask
 *       per site present (ds4_loop_site order):
 *           u32 groups, in, rank, out
 *           f32 a[groups*in*rank], b[groups*rank*out]   (LoRA scale folded into b)
 */

#define LOOP_EPS 1e-6

static void loop_err(char *err, size_t errlen, const char *fmt, ...) {
    if (!err || !errlen) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
}

static bool loop_read_u32(FILE *fp, uint32_t *v) {
    unsigned char b[4];
    if (fread(b, 1, 4, fp) != 4) return false;
    *v = (uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24;
    return true;
}

/* The format is little-endian, as are all hosts ds4 runs on. */
static float *loop_read_f32(FILE *fp, uint64_t n) {
    if (n == 0 || n > (UINT64_C(1) << 32)) return NULL;
    float *p = malloc((size_t)n * sizeof(float));
    if (p && fread(p, sizeof(float), (size_t)n, fp) != (size_t)n) {
        free(p);
        p = NULL;
    }
    return p;
}

void ds4_loop_free(ds4_loop *loop) {
    if (!loop) return;
    for (uint32_t q = 0; q < DS4_LOOP_MAX_PASSES; q++) {
        free(loop->entry[q].tanh_gs);
        free(loop->entry[q].gm);
        free(loop->entry[q].a);
        free(loop->entry[q].b);
    }
    for (uint32_t l = 0; l < DS4_LOOP_MAX_LAYERS; l++)
        for (uint32_t s = 0; s < DS4_LOOP_SITES; s++) {
            free(loop->layer[l].site[s].a);
            free(loop->layer[l].site[s].b);
        }
    free(loop->scratch);
    if (loop->pack) munmap(loop->pack, (size_t)loop->pack_bytes);
    free(loop);
}

int ds4_loop_pack(ds4_loop *loop) {
    if (loop->pack) return 0;
    const uint64_t align = 256;
    uint64_t bytes = 0;
    for (uint32_t il = 0; il < DS4_LOOP_MAX_LAYERS; il++)
        for (uint32_t s = 0; s < DS4_LOOP_SITES; s++) {
            ds4_loop_lora *l = &loop->layer[il].site[s];
            if (!l->a) continue;
            l->dev_in = l->groups * l->in;
            l->dev_rank = l->groups * l->rank;
            l->dev_out = l->groups * l->out;
            l->a_off = bytes;
            bytes += ((uint64_t)l->dev_rank * l->dev_in * sizeof(float) + align - 1) / align * align;
            l->b_off = bytes;
            bytes += ((uint64_t)l->dev_out * l->dev_rank * sizeof(float) + align - 1) / align * align;
            if (l->dev_rank > loop->max_rank) loop->max_rank = l->dev_rank;
        }
    const long page = sysconf(_SC_PAGESIZE) > 0 ? sysconf(_SC_PAGESIZE) : 16384;
    bytes = bytes ? (bytes + (uint64_t)page - 1) / (uint64_t)page * (uint64_t)page : (uint64_t)page;
    /* An anonymous mapping is zero-filled: the off-diagonal blocks stay zero. */
    void *map = mmap(NULL, (size_t)bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (map == MAP_FAILED) return 1;
    for (uint32_t il = 0; il < DS4_LOOP_MAX_LAYERS; il++)
        for (uint32_t s = 0; s < DS4_LOOP_SITES; s++) {
            const ds4_loop_lora *l = &loop->layer[il].site[s];
            if (!l->a) continue;
            float *at = (float *)((char *)map + l->a_off);
            float *bt = (float *)((char *)map + l->b_off);
            for (uint32_t g = 0; g < l->groups; g++) {
                const float *a = l->a + (size_t)g * l->in * l->rank;
                const float *b = l->b + (size_t)g * l->rank * l->out;
                for (uint32_t k = 0; k < l->rank; k++)
                    for (uint32_t i = 0; i < l->in; i++)
                        at[(size_t)(g * l->rank + k) * l->dev_in + g * l->in + i] = a[(size_t)i * l->rank + k];
                for (uint32_t o = 0; o < l->out; o++)
                    for (uint32_t k = 0; k < l->rank; k++)
                        bt[(size_t)(g * l->out + o) * l->dev_rank + g * l->rank + k] = b[(size_t)k * l->out + o];
            }
        }
    loop->pack = map;
    loop->pack_bytes = bytes;
    return 0;
}

/* FNV-1a over the whole file. Saved sessions carry it, so state computed
 * with one adapter is never restored under another. */
static bool loop_hash_file(FILE *fp, uint32_t *out) {
    uint32_t h = 2166136261u;
    unsigned char buf[1 << 16];
    size_t n;
    if (fseek(fp, 0, SEEK_SET) != 0) return false;
    while ((n = fread(buf, 1, sizeof(buf), fp)) > 0)
        for (size_t i = 0; i < n; i++) h = (h ^ buf[i]) * 16777619u;
    if (ferror(fp)) return false;
    *out = h;
    return true;
}

int ds4_loop_load(ds4_loop **out, const char *path, char *err, size_t errlen) {
    *out = NULL;
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        loop_err(err, errlen, "cannot open loop adapter %s", path);
        return 1;
    }
    ds4_loop *loop = calloc(1, sizeof(*loop));
    char magic[8];
    uint32_t n_layers = 0;
    const char *why = "truncated file";
    if (!loop) { why = "out of memory"; goto fail; }
    if (fread(magic, 1, 8, fp) != 8 || memcmp(magic, DS4_LOOP_MAGIC, 8) != 0) {
        why = "not a ds4 loop adapter (convert it with gguf-tools/loop_adapter.py)";
        goto fail;
    }
    if (!loop_read_u32(fp, &loop->core_start) || !loop_read_u32(fp, &loop->core_end) ||
        !loop_read_u32(fp, &loop->passes) || !loop_read_u32(fp, &loop->hc) ||
        !loop_read_u32(fp, &loop->hidden) || !loop_read_u32(fp, &loop->entry_rank) ||
        !loop_read_u32(fp, &n_layers)) goto fail;
    if (loop->core_start >= loop->core_end || loop->core_end > DS4_LOOP_MAX_LAYERS ||
        loop->passes < 2 || loop->passes > DS4_LOOP_MAX_PASSES || !loop->hc || !loop->hidden ||
        !loop->entry_rank || n_layers > DS4_LOOP_MAX_LAYERS) {
        why = "invalid header";
        goto fail;
    }
    const uint64_t streams = (uint64_t)loop->hc * loop->hidden;
    size_t scratch = 3u * (size_t)loop->hidden + loop->entry_rank;
    for (uint32_t q = 1; q < loop->passes; q++) {
        ds4_loop_entry *e = &loop->entry[q];
        float *gs = loop_read_f32(fp, streams);
        e->tanh_gs = gs;
        if (!gs || !(e->gm = loop_read_f32(fp, streams)) ||
            !(e->a = loop_read_f32(fp, 2u * (uint64_t)loop->hidden * loop->entry_rank)) ||
            !(e->b = loop_read_f32(fp, (uint64_t)loop->entry_rank * loop->hidden))) goto fail;
        e->zero = true;
        for (uint64_t i = 0; i < streams; i++) {
            if (gs[i] != 0.0f || e->gm[i] != 0.0f) e->zero = false;
            gs[i] = tanhf(gs[i]);
        }
    }
    for (uint32_t n = 0; n < n_layers; n++) {
        uint32_t layer, mask;
        if (!loop_read_u32(fp, &layer) || !loop_read_u32(fp, &mask)) goto fail;
        if (layer < loop->core_start || layer >= DS4_LOOP_MAX_LAYERS ||
            loop->layer[layer].present || mask >= (1u << DS4_LOOP_SITES)) {
            why = "invalid adapted layer";
            goto fail;
        }
        ds4_loop_layer *L = &loop->layer[layer];
        L->present = true;
        for (uint32_t s = 0; s < DS4_LOOP_SITES; s++) {
            if (!(mask & (1u << s))) continue;
            ds4_loop_lora *l = &L->site[s];
            if (!loop_read_u32(fp, &l->groups) || !loop_read_u32(fp, &l->in) ||
                !loop_read_u32(fp, &l->rank) || !loop_read_u32(fp, &l->out)) goto fail;
            if (!l->groups || !l->in || !l->rank || !l->out || l->groups > 64) {
                why = "invalid LoRA shape";
                goto fail;
            }
            if (!(l->a = loop_read_f32(fp, (uint64_t)l->groups * l->in * l->rank)) ||
                !(l->b = loop_read_f32(fp, (uint64_t)l->groups * l->rank * l->out))) goto fail;
            const size_t need = (size_t)l->groups * (l->rank + l->out);
            if (need > scratch) scratch = need;
        }
    }
    if (fgetc(fp) != EOF) {
        why = "trailing bytes";
        goto fail;
    }
    if (!(loop->scratch = malloc(scratch * sizeof(float)))) {
        why = "out of memory";
        goto fail;
    }
    loop->scratch_floats = scratch;
    if (!loop_hash_file(fp, &loop->file_hash)) {
        why = "read error";
        goto fail;
    }
    fclose(fp);
    *out = loop;
    return 0;
fail:
    loop_err(err, errlen, "loop adapter %s: %s", path, why);
    fclose(fp);
    ds4_loop_free(loop);
    return 1;
}

const ds4_loop_entry *ds4_loop_entry_for_pass(const ds4_loop *loop, uint32_t pass) {
    if (!loop || pass == 0) return NULL;
    return &loop->entry[pass < loop->passes ? pass : loop->passes - 1u];
}

const ds4_loop_lora *ds4_loop_lora_for(const ds4_loop *loop, uint32_t layer, uint32_t pass,
                                   uint32_t passes_run, ds4_loop_site site) {
    if (!loop || layer >= DS4_LOOP_MAX_LAYERS || passes_run < 2 || site >= DS4_LOOP_SITES)
        return NULL;
    if (layer < loop->core_start) return NULL;
    if (layer < loop->core_end && pass == 0) return NULL;
    const ds4_loop_lora *l = &loop->layer[layer].site[site];
    return l->a ? l : NULL;
}

/* Round to nearest even, as torch's float32 -> bfloat16 conversion. */
float ds4_loop_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u) {
        if (u & 0x007fffffu) u |= 0x00400000u;   /* keep NaN quiet */
    } else {
        u += 0x7fffu + ((u >> 16) & 1u);
    }
    u &= 0xffff0000u;
    float y;
    memcpy(&y, &u, sizeof(y));
    return y;
}

static double loop_rms(const float *x, uint32_t n) {
    double sum = 0.0;
    for (uint32_t i = 0; i < n; i++) sum += (double)x[i] * x[i];
    return sqrt(sum / n + LOOP_EPS);
}

void ds4_loop_entry_apply(const ds4_loop *loop, const ds4_loop_entry *e,
                          const float *anchor, const float *s, float *out) {
    const uint32_t D = loop->hidden, R = loop->entry_rank;
    if (e->zero) {
        if (out != anchor) memcpy(out, anchor, (size_t)loop->hc * D * sizeof(float));
        return;
    }
    float *pair = loop->scratch;          /* [ns ++ na] */
    float *t = pair + 2u * D;             /* rank */
    float *delta = t + R;                 /* hidden */
    for (uint32_t h = 0; h < loop->hc; h++) {
        const float *a = anchor + (size_t)h * D, *sv = s + (size_t)h * D;
        const double rms_a = loop_rms(a, D), rms_s = loop_rms(sv, D);
        for (uint32_t i = 0; i < D; i++) {
            pair[i] = (float)(sv[i] / rms_s);
            pair[D + i] = (float)(a[i] / rms_a);
        }
        const double s_scale = rms_a / loop_rms(pair, D);
        for (uint32_t k = 0; k < R; k++) t[k] = 0.0f;
        for (uint32_t i = 0; i < 2u * D; i++) {
            const float v = pair[i];
            const float *row = e->a + (size_t)i * R;
            for (uint32_t k = 0; k < R; k++) t[k] += v * row[k];
        }
        for (uint32_t i = 0; i < D; i++) delta[i] = 0.0f;
        for (uint32_t k = 0; k < R; k++) {
            const float v = t[k];
            const float *row = e->b + (size_t)k * D;
            for (uint32_t i = 0; i < D; i++) delta[i] += v * row[i];
        }
        const float *tg = e->tanh_gs + (size_t)h * D, *gm = e->gm + (size_t)h * D;
        float *o = out + (size_t)h * D;
        for (uint32_t i = 0; i < D; i++) {
            const double s_hat = pair[i] * s_scale;
            o[i] = ds4_loop_bf16((float)(a[i] + tg[i] * (s_hat - a[i]) + gm[i] * delta[i]));
        }
    }
}

void ds4_loop_cd_apply(const float *final, const float *ref, float omega,
                       uint32_t rows, uint32_t width, float *out) {
    for (uint32_t r = 0; r < rows; r++) {
        const float *f = final + (size_t)r * width, *rf = ref + (size_t)r * width;
        float *o = out + (size_t)r * width;
        if (omega == 0.0f) {
            if (o != f) memcpy(o, f, (size_t)width * sizeof(float));
            continue;
        }
        double sum_f = 0.0, sum_p = 0.0;
        for (uint32_t i = 0; i < width; i++) {
            const double p = f[i] + (double)omega * ((double)f[i] - rf[i]);
            sum_f += (double)f[i] * f[i];
            sum_p += p * p;
        }
        const double scale = sqrt(sum_f / width + LOOP_EPS) / sqrt(sum_p / width + LOOP_EPS);
        for (uint32_t i = 0; i < width; i++) {
            const double p = f[i] + (double)omega * ((double)f[i] - rf[i]);
            o[i] = ds4_loop_bf16((float)(p * scale));
        }
    }
}

void ds4_loop_lora_add(const ds4_loop *loop, const ds4_loop_lora *l, const float *x, float *y) {
    float *t = loop->scratch;
    float *delta = t + (size_t)l->groups * l->rank;
    for (uint32_t g = 0; g < l->groups; g++) {
        const float *xg = x + (size_t)g * l->in;
        const float *a = l->a + (size_t)g * l->in * l->rank;
        const float *b = l->b + (size_t)g * l->rank * l->out;
        float *tg = t + (size_t)g * l->rank;
        float *dg = delta + (size_t)g * l->out;
        for (uint32_t k = 0; k < l->rank; k++) tg[k] = 0.0f;
        for (uint32_t i = 0; i < l->in; i++) {
            const float v = xg[i];
            const float *row = a + (size_t)i * l->rank;
            for (uint32_t k = 0; k < l->rank; k++) tg[k] += v * row[k];
        }
        for (uint32_t o = 0; o < l->out; o++) dg[o] = 0.0f;
        for (uint32_t k = 0; k < l->rank; k++) {
            const float v = tg[k];
            const float *row = b + (size_t)k * l->out;
            for (uint32_t o = 0; o < l->out; o++) dg[o] += v * row[o];
        }
        float *yg = y + (size_t)g * l->out;
        for (uint32_t o = 0; o < l->out; o++)
            yg[o] = ds4_loop_bf16(ds4_loop_bf16(yg[o]) + ds4_loop_bf16(dg[o]));
    }
}
