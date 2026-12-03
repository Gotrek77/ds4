/* Recurrent-depth loop adapters for DeepSeek V4.1 Flash.
 *
 * A loop adapter runs a block of middle layers [core_start, core_end) more
 * than once per token, then the remaining "coda" layers once.  All base
 * weights stay frozen; the adapter adds three things:
 *
 *  - an entry mix before every repeated pass p >= 1, combining the
 *    hyper-connection streams that entered the block the first time (the
 *    anchor) with the previous pass's output s:
 *
 *        ns = s / rms(s), na = a / rms(a), s_hat = ns * rms(a) / rms(ns)
 *        out = a + tanh(gs) * (s_hat - a) + gm * ((ns ++ na) A) B
 *
 *    per stream row, with eps 1e-6 inside rms;
 *  - low-rank (LoRA) deltas on eight projections of every core layer, active
 *    on repeated passes only, and of every coda layer whenever the block is
 *    looped: wq_a, wkv, wq_b, the eight wo_a groups, wo_b and the shared
 *    expert's w1, w3 and w2;
 *  - optionally LoopCD (arXiv 2610.02185) before the coda: the last pass's
 *    output is pushed away from the previous pass's,
 *
 *        p = f + omega (f - r), out = p * rms(f) / rms(p)   per stream row.
 *
 * With zero gates and zero LoRA B the model is the stock model bit for bit.
 * The arithmetic follows the vLLM `dsv41_loop` plugin (math_ops.py): FP32
 * inside, every result rounded once to BF16, and a LoRA delta is rounded to
 * BF16 before it is added to its BF16 projection.
 *
 * This module is pure host code: it loads the converted adapter file
 * (gguf-tools/loop_adapter.py) and applies the math to host vectors.  The
 * graph integration lives in ds4.c. */
#ifndef DS4_LOOP_H
#define DS4_LOOP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define DS4_LOOP_MAGIC "DS4LOOP1"
#define DS4_LOOP_MAX_LAYERS 64
#define DS4_LOOP_MAX_PASSES 8

typedef enum {
    DS4_LOOP_WQ_A,
    DS4_LOOP_WKV,
    DS4_LOOP_WQ_B,
    DS4_LOOP_WO_A,   /* grouped: groups independent in -> out projections */
    DS4_LOOP_WO_B,
    DS4_LOOP_W1,
    DS4_LOOP_W3,
    DS4_LOOP_W2,
    DS4_LOOP_SITES,
} ds4_loop_site;

/* delta = (x A) B per group; A is [in][rank], B is [rank][out] with the
 * LoRA scale already folded into B. */
typedef struct {
    uint32_t groups, in, rank, out;
    float *a, *b;
    /* In the device pack, one matrix pair in the row-major [out][in] layout
     * of model weights: A^T [dev_rank][dev_in] at a_off and B^T
     * [dev_out][dev_rank] at b_off.  Groups are laid out block-diagonally
     * (dev_in = groups * in, dev_rank = groups * rank, dev_out = groups * out),
     * so a grouped site is two products, not two per group. */
    uint64_t a_off, b_off;
    uint32_t dev_in, dev_rank, dev_out;
} ds4_loop_lora;

typedef struct {
    bool present;
    ds4_loop_lora site[DS4_LOOP_SITES];
} ds4_loop_layer;

typedef struct {
    float *tanh_gs;   /* [hc][hidden] */
    float *gm;        /* [hc][hidden] */
    float *a;         /* [2 * hidden][rank] */
    float *b;         /* [rank][hidden] */
    bool zero;        /* gs == gm == 0: the entry returns the anchor */
} ds4_loop_entry;

typedef struct {
    uint32_t core_start, core_end;   /* the repeated block [start, end) */
    uint32_t passes;                 /* trained pass count; entries 1..passes-1 */
    uint32_t hc, hidden, entry_rank;
    ds4_loop_entry entry[DS4_LOOP_MAX_PASSES];
    ds4_loop_layer layer[DS4_LOOP_MAX_LAYERS];
    float *scratch;                  /* host work space */
    size_t scratch_floats;
    void *pack;                      /* page-aligned device pack, see ds4_loop_pack */
    uint64_t pack_bytes;
    uint32_t max_rank;
    uint32_t file_hash;              /* FNV-1a of the adapter file: identifies saved loop state */
} ds4_loop;

int ds4_loop_load(ds4_loop **out, const char *path, char *err, size_t errlen);
void ds4_loop_free(ds4_loop *loop);

/* Build the device pack: every LoRA matrix transposed to the [out][in] F32
 * layout of model weights, in one page-aligned mapping a backend can wrap
 * without copying.  Returns 0 on success. */
int ds4_loop_pack(ds4_loop *loop);

/* The entry used by pass p >= 1; deeper passes reuse the last trained one. */
const ds4_loop_entry *ds4_loop_entry_for_pass(const ds4_loop *loop, uint32_t pass);

/* LoRA site of a layer for a pass, or NULL when that pass runs the stock
 * projection: core layers adapt on passes >= 1, coda layers whenever the
 * block is looped (passes_run > 1). */
const ds4_loop_lora *ds4_loop_lora_for(const ds4_loop *loop, uint32_t layer, uint32_t pass,
                                   uint32_t passes_run, ds4_loop_site site);

float ds4_loop_bf16(float x);

/* out may alias anchor. */
void ds4_loop_entry_apply(const ds4_loop *loop, const ds4_loop_entry *e,
                          const float *anchor, const float *s, float *out);

/* rows x width; out may alias final.  omega == 0 copies final. */
void ds4_loop_cd_apply(const float *final, const float *ref, float omega,
                       uint32_t rows, uint32_t width, float *out);

/* y = bf16(bf16(y) + bf16((x A) B)) for every group; y holds groups * out
 * values and x groups * in values. */
void ds4_loop_lora_add(const ds4_loop *loop, const ds4_loop_lora *l, const float *x, float *y);

#endif
