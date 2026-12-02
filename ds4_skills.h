/* Skills: reusable instructions kept on disk and injected only when a request
 * needs them.
 *
 * A skill is a Markdown file with a small front matter block:
 *
 *   ---
 *   name: release-notes
 *   description: Write release notes from a git range.
 *   keywords: changelog, tag
 *   ---
 *   ...instructions...
 *
 * stored as DIR/<name>/SKILL.md or DIR/<name>.md.  Only the front matter is
 * kept in memory: it is the index used to pick skills for a request.  The body
 * is read from disk when a skill is selected, so a large catalog costs neither
 * memory nor context until a skill is used.
 *
 * Selection is lexical and deterministic: the request's words are matched
 * against each skill's name, description and keywords.  A skill is selected
 * when the request contains its whole name or two of its words; name words
 * then rank above description words, and common words are ignored.  This
 * keeps the catalog itself out of the model's context. */
#ifndef DS4_SKILLS_H
#define DS4_SKILLS_H

#include <stddef.h>

typedef struct {
    char *name;
    char *description;
    char *path;       /* the Markdown file holding the body */
    char **terms;     /* lowercase index words, name words first */
    int n_terms;
    int n_name_terms;
} ds4_skill;

typedef struct {
    ds4_skill *v;
    int n;
} ds4_skill_index;

/* Load every skill under dir.  Files without a name fall back to their file
 * or directory name.  Returns the number of skills loaded, or -1 when dir
 * cannot be read (err set). */
int ds4_skills_load(ds4_skill_index *idx, const char *dir, char *err, size_t errlen);
void ds4_skills_free(ds4_skill_index *idx);

/* Skills relevant to query, best first: at most cap indices into idx->v. */
int ds4_skills_select(const ds4_skill_index *idx, const char *query, int *out, int cap);

/* Exact name lookup (case-insensitive); -1 when absent. */
int ds4_skills_find(const ds4_skill_index *idx, const char *name);

/* The skill's instructions without the front matter, at most max_bytes
 * (truncated on a line boundary).  Caller frees; NULL when unreadable. */
char *ds4_skills_read_body(const ds4_skill *s, size_t max_bytes);

#endif
