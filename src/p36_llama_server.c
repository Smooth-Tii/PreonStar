/* p36_llama_server.c - optional `llama-server` drop-in for p36-server.
 *
 * Frontends that drive a llama.cpp build (Unsloth Studio, launchers with a
 * "custom llama.cpp folder") exec `llama-server` with llama.cpp flags.  This
 * shim rewrites those flags into p36-server's and execs it; no inference code
 * lives here.  Built only by `make llama-compat` (compat/llama-server).
 *
 * Translation rule: llama-server takes no positional arguments, so any token
 * that does not start with '-' (or is a negative number) is the value of the
 * flag before it.  That lets unknown flags be dropped with their value without
 * a table of every llama.cpp option.
 *
 * TLS flags are refused, not dropped: serving plain HTTP to a client that asked
 * for TLS would expose it.  --api-key / --api-key-file pass through.
 */
#define _DEFAULT_SOURCE
#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define LLAMA_DEFAULT_PORT "8080" /* llama-server's default; p36-server uses 8000 */

static int is_value(const char *s) {
    return s && (s[0] != '-' || (s[1] >= '0' && s[1] <= '9'));
}

static int in(const char *s, const char *const *list) {
    for (; *list; list++) if (!strcmp(s, *list)) return 1;
    return 0;
}

/* Flags p36-server takes with the same spelling and meaning (value-taking). */
static const char *const pass_val[] = {
    "-m", "--model", "--models-dir", "--models", "--host", "--port", "--api-key", "--api-key-file", "--temp", "--top-k", "--top-p",
    "--min-p", "--repeat-penalty", "--presence-penalty", "--frequency-penalty",
    "-s", "--seed", "-a", "--alias", "-np", "--parallel", "--chat-template-kwargs",
    "--reasoning-budget", 0};
/* Same, but bare switches. */
static const char *const pass_bare[] = {"--metrics", "--slots", "--no-slots", "--jinja", "--no-jinja", 0};
/* Value flags whose llama.cpp "auto/unlimited" values (<= 0) p36 rejects. */
static const char *const pass_positive[] = {
    "-c", "--ctx-size", "-n", "--n-predict", "--predict", "-t", "--threads", 0};
static const char *const kv_types[] = {"f16", "q8_0", "q4_0", 0};
static const char *const refused[] = {
    "--ssl-key-file", "--ssl-cert-file",
    "-hf", "-hfr", "--hf-repo", "-mu", "--model-url", 0};

/* A BCQ model is a directory, which UIs never hand to llama-server; they get
 * a tensor-less pointer GGUF instead (scripts/bcq_gguf_pointer.py) whose
 * FIRST key is the string p36.bcq_dir.  Returns that directory (malloc'd) or
 * NULL for any other file, so real GGUFs pass through untouched. */
static char *bcq_pointer_dir(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char magic[4], *dir = NULL;
    uint32_t ver, type;
    uint64_t n_tensors, n_kv, klen, vlen;
    char key[16];
    if (fread(magic, 1, 4, f) == 4 && !memcmp(magic, "GGUF", 4) &&
        fread(&ver, 4, 1, f) == 1 && ver >= 2 &&
        fread(&n_tensors, 8, 1, f) == 1 && fread(&n_kv, 8, 1, f) == 1 && n_kv &&
        fread(&klen, 8, 1, f) == 1 && klen == 11 && fread(key, 1, 11, f) == 11 &&
        !memcmp(key, "p36.bcq_dir", 11) &&
        fread(&type, 4, 1, f) == 1 && type == 8 /* GGUF string */ &&
        fread(&vlen, 8, 1, f) == 1 && vlen > 0 && vlen < PATH_MAX &&
        (dir = malloc(vlen + 1)) && fread(dir, 1, vlen, f) == vlen) {
        dir[vlen] = 0;
    } else {
        free(dir);
        dir = NULL;
    }
    fclose(f);
    return dir;
}

/* Rewrite llama-server argv (without argv[0]) into p36-server argv.  out must
 * hold argc + 3 entries.  Returns the new count, or -1 after printing why the
 * arguments cannot be served. */
static int translate(int argc, char **argv, const char **out, int verbose) {
    int n = 0, have_port = 0, have_model = 0, help = 0;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        const char *v = i + 1 < argc && is_value(argv[i + 1]) ? argv[i + 1] : NULL;
        if (in(a, refused)) {
            fprintf(stderr, "llama-server (p36): %s is not supported; refusing to start without it\n", a);
            return -1;
        }
        if (!strcmp(a, "-h") || !strcmp(a, "--help")) {
            out[n++] = "--help"; help = 1;
        } else if (in(a, pass_bare)) {
            out[n++] = a;
        } else if (in(a, pass_val) && v) {
            if (!strcmp(a, "--port")) have_port = 1;
            if (!strcmp(a, "-m") || !strcmp(a, "--model")) {
                have_model = 1;
                char *dir = bcq_pointer_dir(v);
                if (dir) {
                    if (verbose) fprintf(stderr, "llama-server (p36): %s -> BCQ %s\n", v, dir);
                    v = dir; /* lives until exec */
                }
            } else if (!strcmp(a, "--models-dir") || !strcmp(a, "--models")) {
                have_model = 1;
            }
            out[n++] = a; out[n++] = v; i++;
        } else if (in(a, pass_positive) && v) {
            /* -c/--ctx-size -> -c, -n/--n-predict -> -n, -t -> -t */
            const char *to = a[1] == 'c' || !strcmp(a, "--ctx-size") ? "-c"
                           : !strcmp(a, "-t") || !strcmp(a, "--threads") ? "-t" : "-n";
            if (atoi(v) > 0) { out[n++] = to; out[n++] = v; }
            else if (verbose) fprintf(stderr, "llama-server (p36): %s %s -> p36 default\n", a, v);
            i++;
        } else if ((!strcmp(a, "-ctk") || !strcmp(a, "--cache-type-k") ||
                    !strcmp(a, "-ctv") || !strcmp(a, "--cache-type-v")) && v) {
            if (in(v, kv_types)) { out[n++] = a; out[n++] = v; }
            else if (verbose) fprintf(stderr, "llama-server (p36): %s %s unsupported -> p36 default\n", a, v);
            i++;
        } else if (!strcmp(a, "--mmproj") && v) {
            out[n++] = "--vision"; out[n++] = v; i++;
        } else if (!strcmp(a, "--chat-template-file") && v) {
            out[n++] = "--chat-template"; out[n++] = v; i++;
        } else {
            /* Not meaningful here (-ngl, -fa, --jinja, --alias, -np, ...). */
            if (verbose) fprintf(stderr, "llama-server (p36): ignoring %s%s%s\n", a, v ? " " : "", v ? v : "");
            if (v) i++;
        }
    }
    /* Without -m p36-server would load its default model; refuse instead, so
     * probes such as `--list-devices` (any non-zero exit reads as "unknown")
     * never start a model load. */
    if (!have_model && !help) {
        fprintf(stderr, "llama-server (p36): no -m/--model given; nothing to serve\n");
        return -1;
    }
    if (!have_port) { out[n++] = "--port"; out[n++] = LLAMA_DEFAULT_PORT; }
    out[n] = NULL;
    return n;
}

#ifdef LLAMA_SHIM_TEST
static int same(const char *const *got, const char *const *want) {
    for (; *want; got++, want++) if (!*got || strcmp(*got, *want)) return 0;
    return *got == NULL;
}

int main(void) {
    const char *out[64];
    char *a1[] = {"-m", "x.gguf", "--ctx-size", "8192", "-ngl", "99", "-fa", "on", "--jinja",
                  "--mmproj", "mm.gguf", "-n", "-1", "-ctk", "q8_0", "-ctv", "q4_1", "--seed", "-1"};
    translate(19, a1, out, 0);
    const char *w1[] = {"-m", "x.gguf", "-c", "8192", "--jinja", "--vision", "mm.gguf", "-ctk", "q8_0",
                        "--seed", "-1", "--port", "8080", 0};
    if (!same(out, w1)) { fprintf(stderr, "FAIL translate 1\n"); return 1; }
    char *a2[] = {"-m", "x.gguf", "--port", "9000", "-fa", "--host", "0.0.0.0", "--metrics"};
    translate(8, a2, out, 0);
    const char *w2[] = {"-m", "x.gguf", "--port", "9000", "--host", "0.0.0.0", "--metrics", 0};
    if (!same(out, w2)) { fprintf(stderr, "FAIL translate 2\n"); return 1; }
    char *a3[] = {"-m", "x.gguf", "--api-key-file", "/k", "--ssl-key-file", "/s"};
    if (translate(6, a3, out, 0) != -1) { fprintf(stderr, "FAIL TLS not refused\n"); return 1; }
    char *a5[] = {"-m", "x.gguf", "--api-key-file", "/k"};
    translate(4, a5, out, 0);
    const char *w5[] = {"-m", "x.gguf", "--api-key-file", "/k", "--port", "8080", 0};
    if (!same(out, w5)) { fprintf(stderr, "FAIL api-key-file not passed\n"); return 1; }
    /* BCQ pointer: the same bytes scripts/bcq_gguf_pointer.py writes first. */
    const char *ptr = "/tmp/p36-llama-compat-test.gguf";
    FILE *pf = fopen(ptr, "wb");
    uint32_t ver = 3, ty = 8; uint64_t nt = 0, nk = 1, kl = 11, vl = 9;
    fwrite("GGUF", 1, 4, pf); fwrite(&ver, 4, 1, pf); fwrite(&nt, 8, 1, pf); fwrite(&nk, 8, 1, pf);
    fwrite(&kl, 8, 1, pf); fwrite("p36.bcq_dir", 1, 11, pf); fwrite(&ty, 4, 1, pf);
    fwrite(&vl, 8, 1, pf); fwrite("/m/bcqdir", 1, 9, pf);
    fclose(pf);
    char *a6[] = {"-m", (char *)ptr};
    translate(2, a6, out, 0);
    const char *w6[] = {"-m", "/m/bcqdir", "--port", "8080", 0};
    remove(ptr);
    if (!same(out, w6)) { fprintf(stderr, "FAIL BCQ pointer not resolved\n"); return 1; }
    char *a4[] = {"--list-devices"};
    if (translate(1, a4, out, 0) != -1) { fprintf(stderr, "FAIL no-model probe not refused\n"); return 1; }
    char *a7[] = {"--models-dir", "/m/bcq-models"};
    translate(2, a7, out, 0);
    const char *w7[] = {"--models-dir", "/m/bcq-models", "--port", "8080", 0};
    if (!same(out, w7)) { fprintf(stderr, "FAIL models-dir not passed\n"); return 1; }
    puts("llama-server shim: ok");
    return 0;
}
#else
int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "--version")) {
        /* Frontends probe this to validate the folder. */
        puts("version: 0 (p36)\nbuilt with p36-server llama-compat shim");
        return 0;
    }
    const char **out = calloc((size_t)argc + 4, sizeof(*out));
    if (!out) return 1;
    int n = translate(argc - 1, argv + 1, out + 1, 1);
    if (n < 0) return 1;

    /* P36_SERVER, else p36-server next to this binary or one level up (the
     * repo layout compat/llama-server), else PATH. */
    char self[PATH_MAX], path[PATH_MAX + 16];
    const char *env = getenv("P36_SERVER");
    ssize_t len = readlink("/proc/self/exe", self, sizeof(self) - 1);
    if (env && *env) {
        out[0] = env; execv(env, (char *const *)out);
    } else if (len > 0) {
        self[len] = 0;
        *strrchr(self, '/') = 0;
        snprintf(path, sizeof(path), "%s/p36-server", self);
        if (access(path, X_OK) != 0) snprintf(path, sizeof(path), "%s/../p36-server", self);
        if (access(path, X_OK) == 0) { out[0] = path; execv(path, (char *const *)out); }
    }
    out[0] = "p36-server";
    execvp("p36-server", (char *const *)out);
    fprintf(stderr, "llama-server (p36): cannot exec p36-server: %s (set P36_SERVER)\n", strerror(errno));
    return 127;
}
#endif
