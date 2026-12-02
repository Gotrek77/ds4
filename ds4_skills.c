#include "ds4_skills.h"

#include <ctype.h>
#include <dirent.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>

/* Front matter larger than this is not a skill header. */
#define SKILL_HEADER_MAX 8192
/* Index words shorter than this carry little meaning on their own. */
#define SKILL_TERM_MIN 3
/* Words sharing a prefix this long match ("tests" and "testing"). */
#define SKILL_STEM_MIN 5
/* Name words rank a skill above description words. */
#define SKILL_NAME_WEIGHT 3
/* A skill is relevant when the request names it in full, or matches this many
 * of its distinct index words: one word of a longer name ("message" in
 * commit-message) is too common to select it alone. */
#define SKILL_TERMS_MIN 2

static void skill_err(char *err, size_t errlen, const char *fmt, ...) {
    if (!err || errlen == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
}

static char *skill_strndup(const char *s, size_t n) {
    char *p = malloc(n + 1);
    if (!p) return NULL;
    memcpy(p, s, n);
    p[n] = '\0';
    return p;
}

static char *skill_strdup(const char *s) {
    return skill_strndup(s, strlen(s));
}

static char *skill_path_join(const char *a, const char *b) {
    const size_t la = strlen(a), lb = strlen(b);
    char *p = malloc(la + lb + 2);
    if (!p) return NULL;
    memcpy(p, a, la);
    p[la] = '/';
    memcpy(p + la + 1, b, lb + 1);
    return p;
}

/* English and Italian words that appear in almost any request. */
static bool skill_stopword(const char *w) {
    static const char *const words[] = {
        "the", "and", "for", "with", "that", "this", "from", "into", "your", "you",
        "are", "was", "how", "what", "when", "use", "using", "can", "please", "about",
        "che", "con", "per", "una", "uno", "del", "della", "delle", "dei", "degli",
        "nel", "nella", "sul", "sulla", "come", "cosa", "questo", "questa", "sono",
        "fai", "puoi", "anche", "non", "tutto", "tutti",
    };
    for (size_t i = 0; i < sizeof(words) / sizeof(words[0]); i++)
        if (!strcmp(w, words[i])) return true;
    return false;
}

/* Bytes of a word: ASCII letters and digits, plus any UTF-8 byte so accented
 * words stay whole.  ASCII is folded to lower case. */
static bool skill_word_byte(unsigned char c) {
    return isalnum(c) || c >= 0x80;
}

typedef struct {
    char **v;
    int n, cap;
} skill_words;

static bool skill_words_has(const skill_words *w, const char *s) {
    for (int i = 0; i < w->n; i++) if (!strcmp(w->v[i], s)) return true;
    return false;
}

static bool skill_words_add(skill_words *w, const char *s, size_t n) {
    if (n < SKILL_TERM_MIN || n > 64) return true;
    char buf[65];
    for (size_t i = 0; i < n; i++) buf[i] = (char)tolower((unsigned char)s[i]);
    buf[n] = '\0';
    if (skill_stopword(buf) || skill_words_has(w, buf)) return true;
    if (w->n == w->cap) {
        int cap = w->cap ? w->cap * 2 : 16;
        char **v = realloc(w->v, (size_t)cap * sizeof(*v));
        if (!v) return false;
        w->v = v;
        w->cap = cap;
    }
    if (!(w->v[w->n] = skill_strdup(buf))) return false;
    w->n++;
    return true;
}

static bool skill_words_scan(skill_words *w, const char *text) {
    const char *p = text;
    while (p && *p) {
        while (*p && !skill_word_byte((unsigned char)*p)) p++;
        const char *start = p;
        while (*p && skill_word_byte((unsigned char)*p)) p++;
        if (p > start && !skill_words_add(w, start, (size_t)(p - start))) return false;
    }
    return true;
}

static void skill_words_free(skill_words *w) {
    for (int i = 0; i < w->n; i++) free(w->v[i]);
    free(w->v);
    memset(w, 0, sizeof(*w));
}

static bool skill_terms_match(const char *a, const char *b) {
    if (!strcmp(a, b)) return true;
    const size_t la = strlen(a), lb = strlen(b);
    const size_t shorter = la < lb ? la : lb;
    return shorter >= SKILL_STEM_MIN && !strncmp(a, b, shorter);
}

/* Read up to max bytes of a file; NULL when unreadable. */
static char *skill_read_file(const char *path, size_t max, size_t *len_out) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    char *buf = malloc(max + 1);
    size_t len = buf ? fread(buf, 1, max, fp) : 0;
    fclose(fp);
    if (!buf) return NULL;
    buf[len] = '\0';
    if (len_out) *len_out = len;
    return buf;
}

/* Front matter: a first line "---", key: value lines, a closing "---".
 * Returns the offset of the body, or 0 when there is no front matter. */
static size_t skill_parse_header(const char *text, char **name, char **description,
                                 char **keywords) {
    const char *p = text;
    if (strncmp(p, "---", 3) != 0) return 0;
    p += 3;
    while (*p == ' ' || *p == '\t' || *p == '\r') p++;
    if (*p != '\n') return 0;
    p++;
    while (*p) {
        const char *eol = strchr(p, '\n');
        const char *end = eol ? eol : p + strlen(p);
        const char *line_end = end;
        while (line_end > p && (line_end[-1] == '\r' || line_end[-1] == ' ' || line_end[-1] == '\t'))
            line_end--;
        if (line_end - p == 3 && !strncmp(p, "---", 3)) return (size_t)((eol ? eol + 1 : end) - text);
        const char *colon = memchr(p, ':', (size_t)(line_end - p));
        if (colon) {
            const char *v = colon + 1;
            while (v < line_end && (*v == ' ' || *v == '\t')) v++;
            const char *ve = line_end;
            if (ve - v >= 2 && (*v == '"' || *v == '\'') && ve[-1] == *v) { v++; ve--; }
            const size_t klen = (size_t)(colon - p);
            char **slot = klen == 4 && !strncmp(p, "name", 4) ? name :
                          klen == 11 && !strncmp(p, "description", 11) ? description :
                          klen == 8 && !strncmp(p, "keywords", 8) ? keywords : NULL;
            if (slot && !*slot) *slot = skill_strndup(v, (size_t)(ve - v));
        }
        if (!eol) break;
        p = eol + 1;
    }
    return 0;   /* unterminated: not a header */
}

static void skill_free(ds4_skill *s) {
    free(s->name);
    free(s->description);
    free(s->path);
    for (int i = 0; i < s->n_terms; i++) free(s->terms[i]);
    free(s->terms);
    memset(s, 0, sizeof(*s));
}

/* Whether the skill's file is named after it: DIR/<name>/SKILL.md or
 * DIR/<name>.md, case-insensitively. */
static bool skill_named_after_file(const ds4_skill *s) {
    const size_t lp = strlen(s->path), ln = strlen(s->name);
    static const char *const tails[] = {"/SKILL.md", ".md"};
    for (size_t t = 0; t < 2; t++) {
        const size_t lt = strlen(tails[t]);
        if (lp < ln + lt + 1 || strcmp(s->path + lp - lt, tails[t])) continue;
        const char *start = s->path + lp - lt - ln;
        if (start[-1] == '/' && !strncasecmp(start, s->name, ln)) return true;
    }
    return false;
}

/* Of two skills with one name, keep the one stored under that name, then
 * the one with the smaller path. */
static bool skill_preferred(const ds4_skill *a, const ds4_skill *b) {
    const bool na = skill_named_after_file(a), nb = skill_named_after_file(b);
    if (na != nb) return na;
    return strcmp(a->path, b->path) < 0;
}

static int skill_load_file(ds4_skill_index *idx, const char *path, const char *fallback,
                           size_t fallback_len) {
    char *head = skill_read_file(path, SKILL_HEADER_MAX, NULL);
    if (!head) return 0;
    char *name = NULL, *description = NULL, *keywords = NULL;
    if (!skill_parse_header(head, &name, &description, &keywords)) {
        free(name); free(description); free(keywords);
        name = description = keywords = NULL;
    }
    free(head);
    if (!name || !name[0]) {
        free(name);
        name = skill_strndup(fallback, fallback_len);
    }
    ds4_skill s = {0};
    skill_words w = {0};
    bool ok = name && skill_words_scan(&w, name);
    s.n_name_terms = w.n;
    ok = ok && skill_words_scan(&w, description) && skill_words_scan(&w, keywords);
    if (ok) {
        ds4_skill *v = realloc(idx->v, (size_t)(idx->n + 1) * sizeof(*v));
        ok = v != NULL;
        if (ok) idx->v = v;
    }
    s.name = name;
    s.description = description ? description : skill_strdup("");
    s.path = skill_strdup(path);
    s.terms = w.v;
    s.n_terms = w.n;
    free(keywords);
    if (!ok || !s.description || !s.path) {
        skill_free(&s);
        return ok ? 0 : -1;
    }
    const int dup = ds4_skills_find(idx, s.name);
    if (dup >= 0) {
        /* readdir order is arbitrary: decide which copy wins by content. */
        if (skill_preferred(&s, &idx->v[dup])) {
            skill_free(&idx->v[dup]);
            idx->v[dup] = s;
        } else {
            skill_free(&s);
        }
        return 0;
    }
    idx->v[idx->n++] = s;
    return 1;
}

static int skill_cmp_name(const void *a, const void *b) {
    return strcmp(((const ds4_skill *)a)->name, ((const ds4_skill *)b)->name);
}

int ds4_skills_load(ds4_skill_index *idx, const char *dir, char *err, size_t errlen) {
    memset(idx, 0, sizeof(*idx));
    DIR *d = dir ? opendir(dir) : NULL;
    if (!d) {
        skill_err(err, errlen, "cannot read skills directory %s", dir ? dir : "(null)");
        return -1;
    }
    struct dirent *de;
    int rc = 0;
    while (rc >= 0 && (de = readdir(d)) != NULL) {
        const char *n = de->d_name;
        if (n[0] == '.') continue;
        char *path = skill_path_join(dir, n);
        struct stat st;
        if (!path) { rc = -1; break; }
        if (stat(path, &st) != 0) {
            free(path);
            continue;
        }
        if (S_ISDIR(st.st_mode)) {
            char *file = skill_path_join(path, "SKILL.md");
            if (!file) rc = -1;
            else if (stat(file, &st) == 0 && S_ISREG(st.st_mode))
                rc = skill_load_file(idx, file, n, strlen(n)) < 0 ? -1 : rc;
            free(file);
        } else if (S_ISREG(st.st_mode)) {
            const size_t len = strlen(n);
            if (len > 3 && !strcmp(n + len - 3, ".md"))
                rc = skill_load_file(idx, path, n, len - 3) < 0 ? -1 : rc;
        }
        free(path);
    }
    closedir(d);
    if (rc < 0) {
        ds4_skills_free(idx);
        skill_err(err, errlen, "out of memory while loading skills");
        return -1;
    }
    /* readdir order is arbitrary; keep listings and ties stable. */
    if (idx->n > 1) qsort(idx->v, (size_t)idx->n, sizeof(idx->v[0]), skill_cmp_name);
    return idx->n;
}

void ds4_skills_free(ds4_skill_index *idx) {
    if (!idx) return;
    for (int i = 0; i < idx->n; i++) skill_free(&idx->v[i]);
    free(idx->v);
    memset(idx, 0, sizeof(*idx));
}

int ds4_skills_find(const ds4_skill_index *idx, const char *name) {
    if (!idx || !name) return -1;
    for (int i = 0; i < idx->n; i++) {
        const char *a = idx->v[i].name, *b = name;
        while (*a && *b && tolower((unsigned char)*a) == tolower((unsigned char)*b)) { a++; b++; }
        if (!*a && !*b) return i;
    }
    return -1;
}

/* Ranking score of s for query, or 0 when s is not relevant. */
static int skill_score(const ds4_skill *s, const skill_words *query) {
    int score = 0;
    for (int q = 0; q < query->n; q++) {
        int best = 0;
        for (int t = 0; t < s->n_terms && best < SKILL_NAME_WEIGHT; t++) {
            if (!skill_terms_match(query->v[q], s->terms[t])) continue;
            const int weight = t < s->n_name_terms ? SKILL_NAME_WEIGHT : 1;
            if (weight > best) best = weight;
        }
        score += best;
    }
    if (score == 0) return 0;
    int matched = 0, matched_name = 0;
    for (int t = 0; t < s->n_terms; t++) {
        bool hit = false;
        for (int q = 0; q < query->n && !hit; q++)
            hit = skill_terms_match(query->v[q], s->terms[t]);
        if (!hit) continue;
        matched++;
        if (t < s->n_name_terms) matched_name++;
    }
    const bool full_name = s->n_name_terms > 0 && matched_name == s->n_name_terms;
    return full_name || matched >= SKILL_TERMS_MIN ? score : 0;
}

int ds4_skills_select(const ds4_skill_index *idx, const char *query, int *out, int cap) {
    if (!idx || !query || !out || cap <= 0 || idx->n == 0) return 0;
    skill_words words = {0};
    if (!skill_words_scan(&words, query)) {
        skill_words_free(&words);
        return 0;
    }
    int n = 0;
    int scores[64];
    if (cap > 64) cap = 64;
    for (int i = 0; i < idx->n; i++) {
        const int score = skill_score(&idx->v[i], &words);
        if (score == 0 || (n == cap && score <= scores[cap - 1])) continue;
        /* Insertion by descending score; ties keep name order. */
        int at = n < cap ? n++ : cap - 1;
        while (at > 0 && scores[at - 1] < score) {
            out[at] = out[at - 1];
            scores[at] = scores[at - 1];
            at--;
        }
        out[at] = i;
        scores[at] = score;
    }
    skill_words_free(&words);
    return n;
}

char *ds4_skills_read_body(const ds4_skill *s, size_t max_bytes) {
    if (!s || !s->path) return NULL;
    size_t len = 0;
    char *text = skill_read_file(s->path, SKILL_HEADER_MAX + max_bytes, &len);
    if (!text) return NULL;
    char *name = NULL, *description = NULL, *keywords = NULL;
    size_t body = skill_parse_header(text, &name, &description, &keywords);
    free(name); free(description); free(keywords);
    while (body < len && (text[body] == '\n' || text[body] == '\r')) body++;
    size_t n = len - body;
    if (n > max_bytes) {
        n = max_bytes;
        while (n > 0 && text[body + n - 1] != '\n') n--;
        if (n == 0) n = max_bytes;
    }
    while (n > 0 && (text[body + n - 1] == '\n' || text[body + n - 1] == '\r' ||
                     text[body + n - 1] == ' ')) n--;
    memmove(text, text + body, n);
    text[n] = '\0';
    return text;
}
