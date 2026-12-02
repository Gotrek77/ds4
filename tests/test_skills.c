#include "ds4_skills.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int failures;

#define CHECK(cond) do { \
    if (!(cond)) { fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); failures++; } \
} while (0)

static char root[256];

static void write_file(const char *rel, const char *text) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", root, rel);
    char *slash = strrchr(path, '/');
    *slash = '\0';
    mkdir(path, 0700);
    *slash = '/';
    FILE *fp = fopen(path, "wb");
    if (!fp) { perror(path); exit(1); }
    fputs(text, fp);
    fclose(fp);
}

static void make_catalog(void) {
    write_file("release-notes/SKILL.md",
        "---\n"
        "name: release-notes\n"
        "description: \"Write release notes from a git range\"\n"
        "keywords: changelog, tag\n"
        "---\n"
        "\n"
        "Step one.\nStep two.\n");
    write_file("pdf-forms.md",
        "---\r\n"
        "name: pdf-forms\r\n"
        "description: Fill PDF forms and extract fields\r\n"
        "---\r\n"
        "Use the form tool.\r\n");
    write_file("no-header.md", "Just instructions, no front matter.\n");
    write_file("nested/SKILL.md",
        "---\n"
        "description: Revisione del codice e test della sicurezza\n"
        "---\n"
        "Controlla gli input.\n");
    /* Same name as an earlier skill: ignored, not duplicated. */
    write_file("dup/SKILL.md", "---\nname: Release-Notes\ndescription: other\n---\nx\n");
    write_file("notes.txt", "not a skill\n");
    write_file(".hidden.md", "---\nname: hidden\n---\nx\n");
}

static void test_load(const ds4_skill_index *idx) {
    CHECK(idx->n == 4);
    CHECK(ds4_skills_find(idx, "release-notes") >= 0);
    CHECK(ds4_skills_find(idx, "RELEASE-NOTES") >= 0);
    CHECK(ds4_skills_find(idx, "pdf-forms") >= 0);
    CHECK(ds4_skills_find(idx, "no-header") >= 0);
    CHECK(ds4_skills_find(idx, "nested") >= 0);
    CHECK(ds4_skills_find(idx, "hidden") < 0);
    CHECK(ds4_skills_find(idx, "notes") < 0);
    for (int i = 1; i < idx->n; i++) CHECK(strcmp(idx->v[i - 1].name, idx->v[i].name) < 0);
    const int r = ds4_skills_find(idx, "release-notes");
    if (r >= 0) CHECK(!strcmp(idx->v[r].description, "Write release notes from a git range"));
    const int p = ds4_skills_find(idx, "pdf-forms");
    if (p >= 0) CHECK(!strcmp(idx->v[p].description, "Fill PDF forms and extract fields"));
}

static void test_body(const ds4_skill_index *idx) {
    char *body = ds4_skills_read_body(&idx->v[ds4_skills_find(idx, "release-notes")], 4096);
    CHECK(body && !strcmp(body, "Step one.\nStep two."));
    free(body);
    body = ds4_skills_read_body(&idx->v[ds4_skills_find(idx, "pdf-forms")], 4096);
    CHECK(body && !strcmp(body, "Use the form tool."));
    free(body);
    body = ds4_skills_read_body(&idx->v[ds4_skills_find(idx, "no-header")], 4096);
    CHECK(body && !strcmp(body, "Just instructions, no front matter."));
    free(body);
    /* Truncation keeps whole lines. */
    body = ds4_skills_read_body(&idx->v[ds4_skills_find(idx, "release-notes")], 12);
    CHECK(body && !strcmp(body, "Step one."));
    free(body);
}

static int select_one(const ds4_skill_index *idx, const char *query) {
    int out[4];
    const int n = ds4_skills_select(idx, query, out, 4);
    return n > 0 ? out[0] : -1;
}

static void test_select(const ds4_skill_index *idx) {
    const int release = ds4_skills_find(idx, "release-notes");
    const int pdf = ds4_skills_find(idx, "pdf-forms");
    const int nested = ds4_skills_find(idx, "nested");
    /* The full name is enough; one word of a longer name is not. */
    CHECK(select_one(idx, "prepare the release notes for tomorrow") == release);
    CHECK(select_one(idx, "prepare the release for tomorrow") == -1);
    /* Keywords and description words count once each. */
    CHECK(select_one(idx, "update the changelog since the last tag") == release);
    /* One description word alone is not. */
    CHECK(select_one(idx, "extract this archive") == -1);
    /* Stems: "forms" vs "form", "fields" vs "field". */
    CHECK(select_one(idx, "a pdf form with many field") == pdf);
    /* Italian description, accented and inflected words. */
    CHECK(select_one(idx, "fai una revisione della sicurezza") == nested);
    /* Common words never select. */
    CHECK(select_one(idx, "please can you use this for that") == -1);
    CHECK(select_one(idx, "") == -1);
    /* Ranking and cap. */
    int out[4];
    int n = ds4_skills_select(idx, "release notes as pdf forms", out, 4);
    CHECK(n == 2);
    n = ds4_skills_select(idx, "release notes as pdf forms", out, 1);
    CHECK(n == 1);
    n = ds4_skills_select(idx, "pdf forms fields and the release notes", out, 4);
    CHECK(n == 2 && out[0] == pdf && out[1] == release);
}

int main(void) {
    snprintf(root, sizeof(root), "/tmp/ds4-skills-test-XXXXXX");
    if (!mkdtemp(root)) { perror("mkdtemp"); return 1; }
    make_catalog();
    ds4_skill_index idx;
    char err[128];
    const int n = ds4_skills_load(&idx, root, err, sizeof(err));
    CHECK(n == 4);
    test_load(&idx);
    if (idx.n == 4) {
        test_body(&idx);
        test_select(&idx);
    }
    ds4_skills_free(&idx);
    CHECK(ds4_skills_load(&idx, "/nonexistent/ds4-skills", err, sizeof(err)) == -1);
    char cmd[300];
    snprintf(cmd, sizeof(cmd), "rm -rf '%s'", root);
    if (system(cmd) != 0) fprintf(stderr, "test_skills: could not remove %s\n", root);
    if (failures) {
        fprintf(stderr, "test_skills: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_skills: ok\n");
    return 0;
}
