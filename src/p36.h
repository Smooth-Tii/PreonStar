#ifndef P36_H
#define P36_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "p36_ssd.h"
#include "p36_json_mode.h"
#include "p36_json_schema.h"

#define P36_DEFAULT_MODEL_FILE "Qwen3.6-35B-A3B-AntirezExperts-IQ2XXS-gateup-Q2K-down-Q8rest.gguf"
#define P36_DEFAULT_MODEL_PATH "gguf/" P36_DEFAULT_MODEL_FILE
#define P36_DEFAULT_VISION_PATH "gguf/Qwen3.6-35B-A3B-mmproj-F16.gguf"
#define P36_DENSE_VISION_PATH "gguf/Qwen3.8-27B-mmproj-F16.gguf"
#define P36_CONTEXT_MAX 1048576
#define P36_CONTEXT_ALLOC_MAX (P36_CONTEXT_MAX + 1)

typedef enum {
    P36_BACKEND_VULKAN,
    P36_BACKEND_CPU,
    P36_BACKEND_CUDA,
} p36_backend;

typedef enum {
    P36_KV_CACHE_F16,
    P36_KV_CACHE_Q8_0,
    P36_KV_CACHE_Q4_0,
    /* SealKV (arXiv 2612.02036): RHT + 16-token block mean + L=10 trellis codes at 4 or 2
     * bits/value, Qwen4 Vulkan only, K and V both SealKV (roadmap/sealkv-plan.md). */
    P36_KV_CACHE_SEALKV4,
    P36_KV_CACHE_SEALKV2,
} p36_kv_cache_type;

typedef enum {
    P36_THINK_NONE,
    P36_THINK_HIGH,
    P36_THINK_MAX,
    P36_THINK_LOW,
    P36_THINK_MEDIUM,
    P36_THINK_XHIGH,
} p36_think_mode;

typedef enum {
    P36_LOG_DEFAULT,
    P36_LOG_PREFILL,
    P36_LOG_GENERATION,
    P36_LOG_KVCACHE,
    P36_LOG_TOOL,
    P36_LOG_WARNING,
    P36_LOG_TIMING,
    P36_LOG_OK,
    P36_LOG_ERROR,
} p36_log_type;

typedef struct {
    int *v;
    int len;
    int cap;
} p36_tokens;

typedef struct {
    int id;
    float logit;
    float logprob;
} p36_token_score;

/* OpenAI-style logit_bias: vals[i] is added to the logit of ids[i] before sampling. */
typedef struct { const int *ids; const float *vals; int n; } p36_logit_bias;

/* ds4-style sampling: untouched temperature, no fixed-mass or fixed-count
 * truncation, min-p as the only filter.  The floor scales with the top
 * token, so confident steps prune hard while flat (quant-noise) steps drop
 * the junk tail that fixed top-p/top-k let through on the Q2 expert mix. */
#define P36_DEFAULT_TEMPERATURE 1.0f
#define P36_DEFAULT_TOP_P 1.0f
#define P36_DEFAULT_MIN_P 0.05f

typedef struct p36_engine p36_engine;
typedef struct p36_session p36_session;

typedef struct {
    p36_session *session;
    int token;
} p36_decode_item;

typedef void (*p36_session_progress_fn)(void *ud, const char *event, int current, int total);
typedef bool (*p36_session_cancel_fn)(void *ud);

#define P36_SESSION_SYNC_INTERRUPTED 2

typedef struct {
    const char *model_path;
    const char *mtp_path;
    const char *vision_path;
    const char *chat_template;
    bool use_model_template;     /* llama.cpp --jinja: render with the GGUF's tokenizer.chat_template */
    bool disable_model_template; /* --no-jinja: disable auto-detected BCQ / model chat templates */
    p36_backend backend;
    int n_threads;
    int context_size;   /* Planned context per session; zero uses 4096. */
    int session_count;  /* Planned simultaneous sessions; zero uses one. */
    uint32_t prefill_chunk;
    int mtp_draft_tokens;
    float mtp_margin;
    int lookup_order;
    int lookup_k;
    const char *directional_steering_file;
    float directional_steering_attn;
    float directional_steering_ffn;
    int power_percent;
    uint32_t ssd_streaming_cache_experts;
    uint32_t ssd_streaming_full_layers;
    uint64_t ssd_streaming_cache_bytes;
    uint32_t ssd_streaming_preload_experts;
    uint64_t simulate_used_memory_bytes;
    p36_kv_cache_type cache_type_k;
    p36_kv_cache_type cache_type_v;
    bool warm_weights;
    bool quality;
    bool ssd_streaming;
    bool ssd_streaming_cold;
    bool ssd_streaming_full_layers_set;
    uint32_t stage_il_start;
    uint32_t stage_il_end;
    int cuda_device;
    uint32_t stage_il2_start;   /* optional second range (ring coordinator: the postlude), 0 and 0 = none */
    uint32_t stage_il2_end;
    bool stage_keep_head;       /* keep the final mix and LM head weights although no range reaches the last layer (head-local coordinator) */
    bool stage_drop_head;       /* drop them although a range reaches the last layer (head-local worker) */
    /* Pool client (Inkling only, docs/distributed-inference.md): run layers [0,pool_cut) plus the head here, the rest on a remote worker. */
    const char *pool_connect;     /* HOST:PORT of the worker, NULL = off */
    const char *pool_spare;       /* HOST:PORT of the spare, optional */
    const char *pool_secret_file; /* shared secret file, optional */
    int pool_budget_s;            /* recovery budget in seconds, 0 = default 120 */
    int pool_grace_s;             /* seconds before the spare is tried, -1 = default 10 */
    uint32_t pool_cut;            /* 0 = 6 */
    uint32_t pool_cut_end;        /* 0 or n_logical = single cut (the worker holds [cut,n)); a legal cut below n = ring: the master also holds [cut_end,n) and the head */
    const char *pool_ckpt_dir;    /* per-stage NVMe checkpoints of the local slice, NULL = off; the worker needs --ckpt-dir too */
    int pool_ckpt_interval;       /* tokens between checkpoints of a session, 0 = 4096 */
    double pool_ckpt_max_gb;      /* disk budget of the local checkpoint directory, 0 = no cap (soft: one checkpoint may overshoot) */
    /* Qwen4 BCQ pool coordinator (--qpool). This is NOT the Inkling pool above. NULL = off. */
    const char *qpool_addr;       /* HOST:PORT[,HOST:PORT]: the stage workers, one or two (--qpool) */
    const char *qpool_cuts;       /* "c1" (one worker) or "c1,c2" (two workers): first layer of each worker, NULL = default (--qpool-cuts) */
    int qpool_mtp;                /* --qpool-mtp on|off: 0 = not given (acts as off), 1 = off, 2 = on: a request without "mtp" runs MTP */
    int qpool_mtp_fill;           /* --qpool-mtp-fill request|always: 0 = not given (acts as request), 1 = request: fill the MTP KV only for MTP-on requests, 2 = always: fill every row */
    bool qpool_parity;            /* --parity: FP32 hop only, logits rows readable from the last stage */
    /* Adaptive-Harmonic-Inkling-2-Mini (Period-3 T in {3, 6} Orbit-2 sidecar). */
    const char *harmonic_sidecar; /* --harmonic-sidecar <file|dir> (or INKLING2_HARMONIC_SIDECAR) */
    const char *harmonic_mode;    /* --harmonic-mode stock_t3|naive_t6|fixed_t6|adaptive|adaptive_fast|adaptive_bal|phase_latch */
    float harmonic_tau3;          /* <= 0 = auto from manifest / preset */
    int harmonic_warmup;          /* <= 0 = auto (768) */
    float harmonic_ema_alpha;     /* <= 0 = auto (0.08) */
    int harmonic_hard_latch;      /* 0 = auto (2048), < 0 = disabled, > 0 = explicit steps */
    bool harmonic_share_cache;    /* --harmonic-share-cache: share 24-layer KV/conv across passes */
    uint64_t nvme_kv_ram_mib;     /* --nvme-kv-ram-mib: paged NVMe KV RAM LRU pool budget in MiB (0 = off) */
    const char *nvme_kv_path;     /* --nvme-kv-path: optional NVMe backing file path (NULL = auto temp file) */
} p36_engine_options;

typedef struct {
    float *data;
    uint32_t token_count;
    uint32_t grid_width;
    uint32_t grid_height;
    uint32_t width;
    uint32_t height;
    uint8_t fingerprint[32];
} p36_vision_embedding;

typedef struct {
    uint32_t token_start;
    p36_vision_embedding embedding;
} p36_vision_span;

typedef void (*p36_token_emit_fn)(void *ud, int token);
typedef void (*p36_generation_done_fn)(void *ud);

typedef struct {
    uint64_t total_bytes;
    uint64_t raw_bytes;
    uint64_t compressed_bytes;
    uint64_t scratch_bytes;
    uint32_t prefill_cap;
    uint32_t raw_cap;
    uint32_t comp_cap;
} p36_context_memory;

typedef struct {
    uint8_t *ptr;
    uint64_t len;
    uint64_t cap;
} p36_session_snapshot;

typedef struct {
    char *path;
    uint64_t bytes;
} p36_session_payload_file;

int p36_engine_open(p36_engine **out, const p36_engine_options *opt);
void p36_engine_close(p36_engine *e);
void p36_engine_summary(p36_engine *e);
int p36_inspect_model(const char *model_path);
int p36_engine_embd_dim(p36_engine *e);
int p36_chat_append_multimodal_message(p36_engine *e, p36_tokens *tokens,
                                       const char *role, const char **parts,
                                       p36_vision_embedding *images, size_t image_count,
                                       p36_vision_span *spans, char *err, size_t errlen);
int p36_engine_vocab_size(p36_engine *e);
int p36_engine_inkling_dims(p36_engine *e, uint32_t *n_logical, uint32_t *n_embd,
                            uint32_t *loop_start, uint32_t *loop_end, uint32_t *loop_count);
int p36_engine_power(p36_engine *e);
int p36_engine_set_power(p36_engine *e, int power_percent);
const char *p36_engine_model_name(p36_engine *e);
int p36_engine_model_id(p36_engine *e);
/* Effective prefill chunk (tokens per forward pass): chunk boundaries decide the
 * floating-point schedule, so cache checkpoints must land on multiples of it. */
uint32_t p36_engine_prefill_chunk(p36_engine *e);
p36_kv_cache_type p36_engine_cache_type_k(const p36_engine *e);
p36_kv_cache_type p36_engine_cache_type_v(const p36_engine *e);
typedef struct {
    const char *name;
    const char *arguments_json;
} p36_jinja_tool_call;

typedef struct {
    const char *role;
    const char *content;
    const char *const *parts;
    size_t image_count;
    const char *reasoning_content;
    const p36_jinja_tool_call *tool_calls;
    size_t tool_call_count;
} p36_jinja_message;

/* Extra request chat_template_kwargs forwarded verbatim as template globals
 * (e.g. a model's {"verification": true} switch). value holds "true"/"false"
 * for BOOL, the decimal literal for INT, the decoded text for STR (floats too,
 * as their literal), and the JSON text for RAW (arrays/objects; use |tojson). */
typedef enum { P36_JKW_NONE, P36_JKW_BOOL, P36_JKW_INT, P36_JKW_STR, P36_JKW_RAW } p36_jinja_kwarg_kind;
typedef struct {
    const char *name;
    p36_jinja_kwarg_kind kind;
    const char *value;
} p36_jinja_kwarg;

typedef struct {
    const p36_jinja_message *messages;
    size_t message_count;
    const char *tools_json_lines;
    bool add_generation_prompt;
    bool enable_thinking_set;
    bool enable_thinking;
    bool preserve_thinking_set;
    bool preserve_thinking;
    const char *reasoning_effort;
    const p36_jinja_kwarg *extra_kwargs;
    size_t extra_kwarg_count;
} p36_jinja_render_params;

bool p36_engine_is_qwen38(p36_engine *e);
bool p36_engine_is_kat_coder(p36_engine *e);
bool p36_engine_is_inkling2(p36_engine *e);
bool p36_engine_is_muse_glimmer(p36_engine *e);
const char *p36_engine_chat_template(p36_engine *e);
const char *p36_qwen38_effort_instruction(p36_think_mode mode);
const char *p36_jinja_effort_name(p36_think_mode mode);
char *p36_jinja_render(const char *template_src,
                       const p36_jinja_render_params *params,
                       char *err, size_t errlen);
char *p36_jinja_render_system_block(const char *template_src,
                                    const char *system_text,
                                    const char *tools_json_lines,
                                    p36_think_mode think_mode,
                                    bool thinking_enabled);
p36_think_mode p36_qwen38_mode_for_budget(int budget);
int p36_think_close_rank_limit(int think_tokens, int start_tokens);
bool p36_engine_has_vision(p36_engine *e);
int p36_engine_vision_encode_file(p36_engine *e, const char *path,
                                  p36_vision_embedding *out,
                                  char *err, size_t errlen);
int p36_engine_vision_encode_memory(p36_engine *e,
                                    const uint8_t *data, size_t len,
                                    p36_vision_embedding *out,
                                    char *err, size_t errlen);
void p36_vision_embedding_free(p36_vision_embedding *embedding);
int p36_prompt_append_vision(p36_engine *e, p36_tokens *prompt,
                             p36_vision_span *span,
                             p36_vision_embedding *embedding,
                             char *err, size_t errlen);
void p36_engine_sampling_defaults(p36_engine *e, float *temperature,
                                  int *top_k, float *top_p, float *min_p);
const char *p36_backend_name(p36_backend backend);
const char *p36_kv_cache_type_name(p36_kv_cache_type type);
bool p36_parse_kv_cache_type(const char *s, p36_kv_cache_type *out);
p36_kv_cache_type p36_default_kv_cache_type_k(p36_backend backend, bool ssd_streaming);
p36_kv_cache_type p36_default_kv_cache_type_v(p36_backend backend, bool ssd_streaming);
bool p36_think_mode_enabled(p36_think_mode mode);
const char *p36_think_mode_name(p36_think_mode mode);
const char *p36_think_max_prefix(void);
uint32_t p36_think_max_min_context(void);
p36_think_mode p36_think_mode_for_context(p36_think_mode mode, int ctx_size);
p36_context_memory p36_context_memory_estimate(p36_backend backend, int ctx_size);
p36_context_memory p36_context_memory_estimate_with_prefill(
        p36_backend backend,
        int ctx_size,
        uint32_t prefill_chunk);
/* Sets an opt-in GPU fast-path switch (see p36.c).  Front ends only. */
void p36_set_gpu_fast_path_env(const char *name, const char *value);

p36_context_memory p36_context_memory_estimate_configured(
        p36_backend backend,
        int ctx_size,
        uint32_t prefill_chunk,
        p36_kv_cache_type cache_type_k,
        p36_kv_cache_type cache_type_v);
bool p36_log_is_tty(FILE *fp);
void p36_log(FILE *fp, p36_log_type type, const char *fmt, ...);
int p36_engine_generate_argmax(p36_engine *e, const p36_tokens *prompt,
                               int n_predict, int ctx_size,
                               p36_token_emit_fn emit,
                               p36_generation_done_fn done,
                               void *emit_ud,
                               p36_session_progress_fn progress,
                               void *progress_ud);
void p36_engine_dump_tokens(p36_engine *e, const p36_tokens *tokens);
int p36_dump_text_tokenization(const char *model_path, const char *text, FILE *fp);
int p36_engine_head_test(p36_engine *e, const p36_tokens *prompt);
int p36_engine_first_token_test(p36_engine *e, const p36_tokens *prompt);
int p36_engine_vulkan_graph_test(p36_engine *e, const p36_tokens *prompt);
int p36_engine_vulkan_graph_full_test(p36_engine *e, const p36_tokens *prompt);
int p36_engine_vulkan_graph_prompt_test(p36_engine *e, const p36_tokens *prompt, int ctx_size);

void p36_tokens_push(p36_tokens *tv, int token);
void p36_tokens_free(p36_tokens *tv);
void p36_tokens_copy(p36_tokens *dst, const p36_tokens *src);
bool p36_tokens_starts_with(const p36_tokens *tokens, const p36_tokens *prefix);

void p36_tokenize_text(p36_engine *e, const char *text, p36_tokens *out);
void p36_tokenize_rendered_chat(p36_engine *e, const char *text, p36_tokens *out);
void p36_chat_apply_thinking_control(const char *content, bool *thinking);
void p36_chat_begin(p36_engine *e, p36_tokens *tokens);
void p36_encode_chat_prompt(
        p36_engine *e,
        const char *system,
        const char *prompt,
        p36_think_mode think_mode,
        p36_tokens *out);
void p36_chat_append_max_effort_prefix(p36_engine *e, p36_tokens *tokens);
void p36_chat_append_message(p36_engine *e, p36_tokens *tokens, const char *role, const char *content);
int p36_chat_append_vision_message(p36_engine *e, p36_tokens *tokens,
                                    const char *role, const char *content,
                                    p36_vision_span *span,
                                    p36_vision_embedding *embedding,
                                    char *err, size_t errlen);
void p36_chat_append_assistant_prefix(p36_engine *e, p36_tokens *tokens, p36_think_mode think_mode);

char *p36_token_text(p36_engine *e, int token, size_t *len);
int p36_token_eos(p36_engine *e);
/* p36_json_text_fn on an engine: the text of a token, NULL for a control token, whose name would pass in a JSON string. */
char *p36_engine_json_token_text(void *engine, int token, size_t *len);
int p36_token_think_end(p36_engine *e);

int p36_session_create(p36_session **out, p36_engine *e, int ctx_size);
void p36_session_free(p36_session *s);
int p36_session_power(p36_session *s);
int p36_session_set_power(p36_session *s, int power_percent);
float p36_session_directional_steering_ffn(p36_session *s);
int p36_session_set_directional_steering_ffn(p36_session *s, float scale);
void p36_session_set_progress(p36_session *s, p36_session_progress_fn fn, void *ud);
void p36_session_set_display_progress(p36_session *s, p36_session_progress_fn fn, void *ud);
void p36_session_set_cancel(p36_session *s, p36_session_cancel_fn fn, void *ud);
/* Pool client only (no effect elsewhere): the slice about to be synced is not the last of its prompt, its logits are not needed. Set before each slice, false for the last. */
void p36_session_set_prefill_more(p36_session *s, bool more);
/* Pool client only: end of the whole prompt the sliced syncs belong to (0 = unknown, then the last sync call is the end).
 * The pool takes its rollback snapshot once per prompt, at the last prefill-grid point before it. */
void p36_session_set_prefill_end(p36_session *s, int end);

typedef enum {
    P36_SESSION_REWRITE_ERROR = -1,
    P36_SESSION_REWRITE_OK = 0,
    P36_SESSION_REWRITE_REBUILD_NEEDED = 1,
} p36_session_rewrite_result;

int p36_session_sync(p36_session *s, const p36_tokens *prompt, char *err, size_t errlen);
int p36_session_sync_vision(p36_session *s, const p36_tokens *prompt,
                            const p36_vision_span *images, size_t image_count,
                            char *err, size_t errlen);
bool p36_session_vision_prefix_matches(const p36_session *s,
                                       const p36_vision_span *images, size_t count);
int p36_session_argmax_penalized_excluding(p36_session *s, int excluded_id,
                                           const int *tokens, int n_tokens,
                                           float presence, float frequency,
                                           float repeat_penalty,
                                           const p36_logit_bias *bias);
bool p36_session_has_vision_state(const p36_session *s);
/* M-RoPE position offset the session's images introduced (0 for text-only
 * sessions).  Part of the multimodal position metadata a vision-bound KV
 * checkpoint must record and verify (p36_kvstore_vision_meta). */
int32_t p36_session_rope_delta(const p36_session *s);
/* Identity metadata only; embedding data is NULL. Valid until the next sync. */
const p36_vision_span *p36_session_vision_spans(const p36_session *s, size_t *count);
bool p36_session_rewrite_requires_rebuild(int live_len, int canonical_len, int common);
p36_session_rewrite_result p36_session_rewrite_from_common(
        p36_session *s, const p36_tokens *prompt, int common,
        char *err, size_t errlen);
int p36_session_common_prefix(p36_session *s, const p36_tokens *prompt);
bool p36_session_truncate(p36_session *s, int pos);   /* Muse-Glimmer only; see core_18 */
/* Cheap rewind for a whole local Qwen4 session, vision included (core_qwen4_stage_snap.inc).  MARK snapshots the
 * state at the session position (0 or -errno; refused while an image reaches it).  ROLLBACK returns to the mark when
 * it is at or before max_pos and the session still holds its tokens: the restored position, or -errno (no mark,
 * stale, or another engine kind).  A session reset voids the mark. */
int p36_session_mark(p36_session *s, char *err, size_t errlen);
/* Pin slot 0 (pinned=true, e.g. system+tools anchor) or write the rolling ring 1..3 (pinned=false). Works for both
 * local Qwen4 and --qpool; returns 0 on success or -errno. */
int p36_session_mark_pinned(p36_session *s, bool pinned);
int p36_session_rollback_to_mark(p36_session *s, int max_pos, char *err, size_t errlen);
/* Best reusable prefix length (<= common) from live continuation, stage snapshots, or Muse-Glimmer truncation without
 * rebuilding from token 0. Returns 0 when nothing shorter than the live session is rewindable. */
int p36_session_reusable_prefix(p36_session *s, int common, int prompt_len);
int p36_session_argmax(p36_session *s);
int p36_session_argmax_excluding(p36_session *s, int excluded_id);
int p36_session_sample(p36_session *s, float temperature, int top_k, float top_p, float min_p, uint64_t *rng);
int p36_session_sample_penalized(p36_session *s,
                                 float temperature, int top_k,
                                 float top_p, float min_p,
                                 const int *tokens, int n_tokens,
                                 float presence_penalty,
                                 float frequency_penalty,
                                 float repeat_penalty,
                                 const p36_logit_bias *bias,
                                 uint64_t *rng);
#ifdef P36_TEST_HOOKS
int p36_test_sample_logits(const float *logits, uint32_t n_vocab,
                           float temperature, int top_k,
                           float top_p, float min_p, uint64_t *rng,
                           float *prob_scratch);
int p36_test_sample_logits_penalized(float *logits, uint32_t n_vocab,
                                     float temperature, int top_k,
                                     float top_p, float min_p,
                                     const int *tokens, int n_tokens,
                                     float presence_penalty,
                                     float frequency_penalty,
                                     float repeat_penalty,
                                     const p36_logit_bias *bias,
                                     uint64_t *rng, float *prob_scratch);
int p36_test_spec_reject_step(const float *target_logits, uint32_t n_vocab,
                              const int *draft_ids, const float *draft_probs, int n_draft,
                              int draft_token,
                              float temperature, int top_k, float top_p, float min_p,
                              const int *history, int n_history,
                              float presence_penalty, float frequency_penalty,
                              float repeat_penalty, const p36_logit_bias *bias,
                              uint64_t *rng, int *out_bonus);
uint32_t p36_test_kv_next_cap(uint32_t cap, uint32_t need, uint32_t limit);
void p36_test_prewarm_drop_host_pages(const void *map, bool file_backed, uint64_t offset, uint64_t bytes);
#endif
bool p36_session_in_think(p36_session *s);
/* Same, as if next_token (chosen, not yet evaluated) were already in the transcript. */
bool p36_session_in_think_with(p36_session *s, int next_token);
int p36_session_eos_to_think_close(p36_session *s, int token);
int p36_session_think_reopen_to_text(p36_session *s, int token);
int p36_session_token_rank(p36_session *s, int token, int max_rank);
/* response_format JSON mode: keep `preferred` if it extends the JSON prefix in *st, else the best valid
 * token (top 64, then the whole vocabulary, else EOS). Advances *st over the token. *how as p36_json_pick. */
int p36_session_json_pick(p36_session *s, int preferred, p36_json_state *st, int *how);
/* Strict JSON Schema mode (response_format json_schema with "strict": true): like
 * p36_session_json_pick but *st is the schema FSM of p36_json_schema.h, compiled from
 * the request's schema. Advances *st over the kept token. *how as p36_js_pick. */
int p36_session_json_schema_pick(p36_session *s, int preferred, p36_js_state *st, int *how);
int p36_session_top_logprobs(p36_session *s, p36_token_score *out, int k);
/* Teacher-forced scoring (perplexity): one batched prefill with logits for
 * every row.  For each p in [first, tokens->len), writes NLL of tokens[p]
 * given tokens[0..p) (+ optional argmax id / argmax probability) at index
 * p - first.  Vulkan only; invalidates the session before and after. */
int p36_session_score_tokens(p36_session *s, const p36_tokens *tokens, int first,
                             float *nll_out, int *argmax_out, float *pmax_out,
                             char *err, size_t errlen);
/* Same as p36_session_score_tokens, and additionally calls row_fn(ud, o, logits,
 * n_vocab) for every scored row, in ascending order, o = p - first.  The logits
 * pointer is valid only during the call.  A nonzero return aborts scoring. */
typedef int (*p36_score_row_fn)(void *ud, int o, const float *logits, int n_vocab);
int p36_session_score_tokens_rows(p36_session *s, const p36_tokens *tokens, int first,
                                  float *nll_out, int *argmax_out, float *pmax_out,
                                  p36_score_row_fn row_fn, void *row_ud,
                                  char *err, size_t errlen);
int p36_session_eval(p36_session *s, int token, char *err, size_t errlen);

/* Pipeline stage (RPC): one decode step for 1 to 4 Inkling sessions (one token each) over
 * logical layers [il_start, il_end).  il_start == 0 embeds the tokens; il_start > 0 reads the
 * boundary message in_boundary (src/core/p36_rpc_boundary.h).  il_end < n_logical_layer writes the
 * outgoing boundary to out_boundary and its size to *out_bytes; il_end == n_logical_layer writes
 * n_rows * n_vocab floats to logits_out.  Cuts inside the loop core are refused.  Every session
 * passed is advanced by its token on success.  Returns 0, or a negative errno with a message in
 * err.  Needs the Vulkan backend; returns -ENOSYS in a no-GPU build. */
int p36_inkling2_stage_run(p36_engine *e, p36_session **sessions, uint32_t n_rows,
                           const int *tokens, uint32_t il_start, uint32_t il_end,
                           const void *in_boundary, size_t in_bytes,
                           void *out_boundary, size_t out_cap, size_t *out_bytes,
                           float *logits_out, char *err, size_t errlen);

/* Prefill chunk of ONE session through layers [il_start, il_end): tokens[0..n_tok) at positions
 * checkpoint.len and up, boundary flagged as a prefill message carrying n_tok rows per vector.
 * Same cut rules and return convention as p36_inkling2_stage_run.  The session advances by n_tok
 * tokens.  On the last stage logits_out may be NULL (no LM head) or receive n_vocab floats for the
 * chunk's last token. */
int p36_inkling2_stage_prefill(p36_engine *e, p36_session *s, const int *tokens, uint32_t n_tok,
                               uint32_t il_start, uint32_t il_end,
                               const void *in_boundary, size_t in_bytes,
                               void *out_boundary, size_t out_cap, size_t *out_bytes,
                               float *logits_out, char *err, size_t errlen);
/* Head/tail split.  P36_STAGE_NO_HEAD: a stage with il_end == n_logical_layer stops before the final
 * mix and the LM head and emits the boundary at layer n_logical_layer (cur plus 4 blocks).  P36_STAGE_HEAD_ONLY: il_start ==
 * il_end == n_logical_layer, reads that boundary and runs final mix, head and softcap; it does not touch KV, positions or the
 * checkpoint of the session, which only lends its scratch.  Flags 0 is exactly p36_inkling2_stage_run / _prefill. */
#define P36_STAGE_NO_HEAD   1u
#define P36_STAGE_HEAD_ONLY 2u
/* P36_STAGE_TOP2 (decode, last or head-only stage): logits_out is an int32 array of 2 * n_rows, argmax and second best per row,
 * found on the GPU.  No logits reach the host and session logits are not valid afterwards. */
#define P36_STAGE_TOP2      4u
int p36_inkling2_stage_run_f(p36_engine *e, p36_session **sessions, uint32_t n_rows,
                             const int *tokens, uint32_t il_start, uint32_t il_end,
                             const void *in_boundary, size_t in_bytes,
                             void *out_boundary, size_t out_cap, size_t *out_bytes,
                             float *logits_out, char *err, size_t errlen, uint32_t flags);
int p36_inkling2_stage_prefill_f(p36_engine *e, p36_session *s, const int *tokens, uint32_t n_tok,
                                 uint32_t il_start, uint32_t il_end,
                                 const void *in_boundary, size_t in_bytes,
                                 void *out_boundary, size_t out_cap, size_t *out_bytes,
                                 float *logits_out, char *err, size_t errlen, uint32_t flags);
/* ---- Qwen4 BCQ pipeline stages (src/core/core_qwen4_stage.inc) ----
 * Layers [il_start, il_end) of the Qwen4 forward (40 layers).  The boundary is the 4-stream residual,
 * P36_QWEN4_BOUNDARY_DIM floats per token, in a p36_rpc_boundary v2 FP32 message with no blocks.
 * il_start == 0 embeds the tokens; il_end == 40 runs the MTP KV fill, the output mixer and the LM head.
 * Each stage owns its own session and every stage session advances by the same tokens (the PLE layer and
 * rewinds read the token history).  Run the same row chunks as the full forward (rows <= prefill cap), or
 * the logits are not bit-identical.  Token input only: vision rows are refused.  Same return convention as
 * the Inkling stage calls: 0, or a negative errno with a message in err.
 * P36_STAGE_VERIFY (stage_prefill_f): the n_tok rows (<= 16) are a speculative verify.  Each stage takes a
 *   snapshot of its layers and runs the verify kernels; the last stage writes n_tok * n_vocab logits (or
 *   2 * n_tok int32 with P36_STAGE_TOP2).  The session does not advance: p36_qwen4_stage_commit does.
 * P36_STAGE_CLOVER (stage_prefill_f): clover preview block (bidirectional), all-row logits, no advance.
 * Both modes travel on the boundary flags and a stage refuses a message whose mode differs from its call. */
#define P36_QWEN4_BOUNDARY_DIM 8192u
#define P36_STAGE_VERIFY    8u
#define P36_STAGE_CLOVER    16u
/* P36_STAGE_LOGITS_DEV (last stage, plain forward or verify, logits_out must be NULL, not with TOP2): project the logits
 * into rt->logits (verify: rt->spec_logits) and read nothing to the host.  The session sampler, the packed min-p path and
 * the verify acceptance then read the GPU tensor (the host row is fetched lazily only for penalties or bias).  Without it
 * a NULL logits_out computes no logits and a buffer forces a 993 KB readback per step. */
#define P36_STAGE_LOGITS_DEV 32u
#define P36_STAGE_BOUNDARY_F16 64u   /* pack outgoing boundary in IEEE FP16 (clamped to +-65504) */
int p36_qwen4_stage_prefill_f(p36_engine *e, p36_session *s, const int *tokens, uint32_t n_tok,
                              uint32_t il_start, uint32_t il_end,
                              const void *in_boundary, size_t in_bytes,
                              void *out_boundary, size_t out_cap, size_t *out_bytes,
                              float *logits_out, char *err, size_t errlen, uint32_t flags);
int p36_qwen4_stage_prefill_pos3_f(p36_engine *e, p36_session *s, const int *tokens,
                                   const uint32_t *positions, uint32_t n_tok,
                                   uint32_t il_start, uint32_t il_end,
                                   const void *in_boundary, size_t in_bytes,
                                   void *out_boundary, size_t out_cap, size_t *out_bytes,
                                   float *logits_out, char *err, size_t errlen, uint32_t flags);
/* Worker vision M-RoPE hook: update session vision_state, rope_delta, and optional transient QSA pre[9] positions. */
void p36_qwen4_stage_set_pos3(p36_session *s, bool vision_on, int32_t rope_delta, const uint32_t pre[9]);
/* Decode step of 1 to 4 sessions, one token each.  2-4 rows run as ONE forward of the range through the Qwen4 rows
 * driver (p36_qwen4_batch_rows) when every row allows it (no MTP fill, BCQ, ...), else
 * each row as its own single-session forward.  flags: 0, P36_STAGE_TOP2 or P36_STAGE_LOGITS_DEV. */
int p36_qwen4_stage_run_f(p36_engine *e, p36_session **sessions, uint32_t n_rows, const int *tokens,
                          uint32_t il_start, uint32_t il_end,
                          const void *in_boundary, size_t in_bytes,
                          void *out_boundary, size_t out_cap, size_t *out_bytes,
                          float *logits_out, char *err, size_t errlen, uint32_t flags);
/* Pool batch counters of this process: fwd_by_rows[k] = batched stage_run_f forwards of k rows (k < n,
 * P36_QWEN4_BATCH_HIST), *serial = multi-row calls that ran row by row (support check refused). */
#define P36_QWEN4_BATCH_HIST 5u
void p36_qwen4_stage_batch_stats(uint64_t *fwd_by_rows, uint32_t n, uint64_t *serial);
/* Accept the first commit_n rows of the pending verify on this stage's layers (no boundary traffic).
 * A failed partial replay restores the snapshot and returns -EIO: the caller replays the accepted rows
 * through every stage or invalidates the session. */
int p36_qwen4_stage_commit(p36_engine *e, p36_session *s, uint32_t il_start, uint32_t il_end,
                           const int *verify, uint32_t verify_n, uint32_t commit_n, char *err, size_t errlen);
/* Cheap rewind into the last committed verify: keep keep_n of its rows (0 = back to the snapshot). */
int p36_qwen4_stage_rewind(p36_engine *e, p36_session *s, uint32_t il_start, uint32_t il_end,
                           uint32_t keep_n, char *err, size_t errlen);
/* Hash of the settings that change kernels or numerics (KV types, GDN state precision, conv path, QSA,
 * context, quality).  All stages of one pipeline must agree.  0 for a non-Qwen4 session. */
uint64_t p36_qwen4_stage_config_hash(const p36_session *s);
/* Per-call MTP fill switch of the last stage: on = the forward and the commit fill the MTP KV (rt->mtp_enabled),
 * off = they skip it.  Returns the previous state (0 or 1), or -ENOTSUP when the engine was opened without an MTP head
 * (turning it on is refused then; turning it off is a no-op returning 0), or -EINVAL.  The caller restores the state. */
int p36_qwen4_stage_mtp_fill(p36_session *s, int on);
/* Per-stage snapshot / rollback / save / load of layers [il_start, il_end)
 * (core_qwen4_stage_snap.inc).  Same return convention as the stage calls: 0, or a negative errno + err.
 * SNAPSHOT copies the stage state at the session position (pos must equal it) into GPU slot snap_id (0 or 1):
 *   GDN conv + state, QSA raw-key tails, PLE history (layer-1 owner), and on the last stage q4_last_h, last_h,
 *   the MTP tail and the logits.  KV rows are not copied: rows >= pos are rewritten by the next forward.
 * ROLLBACK restores slot snap_id: pos must equal the slot position, the session must still hold the same first pos
 *   tokens, and the runtime must not have been reset since.  The slot stays valid.  The coordinator sends the same
 *   SNAPSHOT/ROLLBACK to every stage. */
int p36_qwen4_stage_snapshot(p36_engine *e, p36_session *s, uint32_t il_start, uint32_t il_end,
                             uint32_t snap_id, uint32_t pos, char *err, size_t errlen);
int p36_qwen4_stage_rollback(p36_engine *e, p36_session *s, uint32_t il_start, uint32_t il_end,
                             uint32_t snap_id, uint32_t pos, char *err, size_t errlen);
uint64_t p36_qwen4_stage_snapshot_bytes(p36_session *s, uint32_t il_start, uint32_t il_end);
/* SAVE writes one record (src/core/p36_q4snap_fmt.h): parts = P36_CKPT_KV (KV rows [kv_from, rows) and their QSA pool
 * blocks) and/or P36_CKPT_TAIL (GDN, QSA tails, PLE, last_h, logits).  kv_from is a multiple of 32, <= rows.
 * LOAD applies one record of exactly `bytes` bytes; apply KV parts in order, then a tail, then LOAD_FINISH(tokens).
 * A record loads only into a stage with the same range, KV types, context, prefill cap and config hash. */
int p36_qwen4_stage_save(p36_session *s, uint32_t il_start, uint32_t il_end, uint32_t kv_from, uint32_t parts,
                         FILE *fp, char *err, size_t errlen);
uint64_t p36_qwen4_stage_save_bytes(p36_session *s, uint32_t il_start, uint32_t il_end, uint32_t kv_from, uint32_t parts);
int p36_qwen4_stage_load(p36_session *s, uint32_t il_start, uint32_t il_end, FILE *fp, uint64_t bytes,
                         uint32_t *rows_out, uint32_t *parts_out, char *err, size_t errlen);
int p36_qwen4_stage_load_finish(p36_session *s, const int32_t *tokens, uint32_t n, char *err, size_t errlen);
/* Card #280: the last stage's MTP KV watermark (positions [0, end) have MTP KV rows), owned by the caller (the p36-stage
 * worker).  Set it before SNAPSHOT and SAVE; read it after ROLLBACK (the snapshot's watermark: combine with the live
 * one, qs_mtp_kv_after_rollback) and after a LOAD that ended with a tail (a version 1 record gives 0: a hole). */
void p36_qwen4_stage_set_mtp_end(p36_session *s, uint32_t end);
uint32_t p36_qwen4_stage_mtp_end(const p36_session *s);
/* p36_ckpt store wrappers with the contract of p36_inkling2_ckpt_take / _restore (below). */
struct p36_ckpt_store;
int p36_qwen4_ckpt_take(p36_session *s, struct p36_ckpt_store *st, uint32_t il_start, uint32_t il_end,
                        char *err, size_t errlen);
int p36_qwen4_ckpt_restore(p36_session *s, const char *root, uint32_t slot, uint32_t il_start, uint32_t il_end,
                           const int32_t *tokens, uint32_t n_tokens, uint32_t want_rows, bool reset,
                           uint32_t *rows_out, char *err, size_t errlen);
/* Test hooks for the stage gate: the production single-engine verify and commit. */
int p36_test_qwen4_verify(p36_session *s, const int *tokens, uint32_t n, float *logits_out,
                          char *err, size_t errlen);
int p36_test_qwen4_commit(p36_session *s, const int *verify, int verify_n, int commit_n,
                          char *err, size_t errlen);
int p36_test_qwen4_last_h(p36_session *s, float *out);
int p36_test_qwen4_mtp_draft(p36_session *s, int token, int *draft, float *margin);
/* Content hash of every tensor a BCQ engine loaded (stage gate).  Returns the count or a negative errno. */
typedef void (*p36_tensor_hash_fn)(void *ud, const char *name, uint64_t bytes, uint64_t hash);
int p36_test_bcq_tensor_hashes(p36_engine *e, p36_tensor_hash_fn fn, void *ud);
/* BCQ weight arena of this process: block bytes, used bytes (256-byte rounded), block count. */
int p36_test_bcq_arena_stats(uint64_t *alloc_bytes, uint64_t *used_bytes, uint32_t *blocks);

/* Frees the prefill slab of a stage session after its prefill is done (no-op if it has none). */
void p36_inkling2_stage_release_prefill(p36_session *s);
int p36_sessions_eval_batch(p36_decode_item *items, int count,
                            char *err, size_t errlen);

/* ---- Qwen4 BCQ pool coordinator, the p36_pool_* interface -----------------------------------------------------------
 * The server (server_15, server_16) calls these only behind `s->qpool`. Implemented in src/core/core_qwen4_pool.inc
 * A CPU-only build reports "not available".
 * Names and semantics follow an earlier pool interface, so the server code ports with few edits. Deviations: err/errlen on
 * the spec calls, and the additions marked NEW (p36_qpool_available, p36_pool_spec_supported, p36_pool_session_set_mtp,
 * p36_pool_json_supported). */

/* NEW. True when the coordinator is built in. A server started with --qpool refuses to run when this is false (the
 * engine open would otherwise ignore the option and serve on S1 alone). */
bool p36_qpool_available(void);

/* Continuous decode: submit one session's next token (local layers + send), wait for the oldest in-flight reply
 * (1 = *out ready, 0 = timeout, -1 = pool broken, every in-flight step lost), then finish that session (the step's
 * local commit and, with the head local, the logits). A step submitted by p36_pool_spec_submit is also finished here. */
bool p36_pool_decode_supported(p36_engine *e);
int p36_pool_decode_submit(p36_session *s, int token, char *err, size_t errlen);
int p36_pool_decode_wait_next(p36_engine *e, int timeout_ms, p36_session **out);
int p36_pool_decode_finish(p36_session *s, char *err, size_t errlen);
/* Pool batch: submit n plain continuous steps at once. The coordinator sends them in
 * groups (one QS_STEP_BATCH per group, sized to keep every stage busy) or one by one; each is finished through
 * wait_next / decode_finish as before. Returns the number submitted; rc[i] 0 or 1 with errs + i * errlen set. */
int p36_pool_decode_submit_many(p36_engine *e, p36_session **ss, const int *tokens, int n, int *rc, char *errs, size_t errlen);
/* Largest group the pool may form now (1 = batching off: no QS_CAP_BATCH worker, P36_QPOOL_BATCH=0, two workers). */
int p36_pool_batch_rows(p36_engine *e);
/* 1 when the server should hold `pending` posted plain steps a little longer so they join one group (a partial group is
 * in flight, whose sessions will post soon). The server bounds the hold (P36_QPOOL_BATCH_COALESCE_US). */
int p36_pool_batch_want(p36_engine *e, int pending);
/* Interleaved prefill: drop arrived prefill acks, return prefill chunks still in flight (0 = settled, -1 = broken). */
int p36_pool_prefill_settle(p36_engine *e);
/* core_qwen4_pool.inc. Roll every stage of a pool session back to its newest snapshot at or before `keep`
 * (keep < the session position). Snapshots are taken at the end of each prompt on the prefill grid. Returns the new
 * position (> 0, the caller prefills from there), 0 when the session was invalidated (restart at 0), -1 when no
 * snapshot was usable (nothing changed). p36_session_sync and p36_session_rewind call it on a pool session. */
int p36_pool_rewind(p36_session *s, int keep);
/* Capture a --qpool snapshot at the session's current position across all stages (slot 0 if pinned, else best ring
 * slot in 1..N-1). Returns 0 on success/no-op or -errno. */
int p36_pool_mark_prompt(p36_session *s, bool pinned);

/* Head and sampling on the last stage (always, for a Qwen4 pool). The engine holds no LM head: the
 * p36_session_sample / argmax / rank / logprob calls fail on its sessions, the caller samples through the calls below.
 * The request is the per-token part of the server's selection that needs the logits: think-close rank (close_limit > 0),
 * the penalized sampler, the ignore_eos EOS replacement. n_gen: the last n_gen tokens of the session are the penalty
 * history (the generated tokens). */
typedef struct {
    float temperature, top_p, min_p, presence_penalty, frequency_penalty, repeat_penalty;
    int top_k;
    int close_id, close_limit;
    int n_gen;
    bool ignore_eos;
    p36_logit_bias bias;
    uint64_t rng;
    /* response_format: json != 0 constrains this token on the last stage with the single-node pick
     * (p36_session_json_pick, after the sampler, before the ignore_eos replacement), unless the think close is taken by
     * its rank. json_st is the validator state before the token. Never with the p36_pool_spec_* calls (refused). */
    bool json;
    p36_json_state json_st;
} p36_remote_sample;
/* json_ok: the last stage ran the pick (json set, no think-close rank); json_st is then the state after the token and
 * json_how p36_json_pick's *how (3 = nothing continues the object: the token is EOS). */
typedef struct { int token, close_rank; uint64_t rng_after; bool json_ok; int json_how; p36_json_state json_st; } p36_remote_sample_result;
/* Two JSON validator states are the same state (the literal compared by its text, not its pointer). */
static inline bool p36_json_state_eq(const p36_json_state *a, const p36_json_state *b) {
    return a->st == b->st && a->depth == b->depth && a->uni_left == b->uni_left && a->str_is_key == b->str_is_key &&
           a->lit_len == b->lit_len && a->lit_pos == b->lit_pos && a->is_obj == b->is_obj &&
           ((a->lit == NULL && b->lit == NULL) || (a->lit && b->lit && !strcmp(a->lit, b->lit)));
}
bool p36_pool_head_remote(p36_engine *e);
/* NEW. True when the last stage serves JSON mode (its CREATE reply carried QS_CAP_JSON). */
bool p36_pool_json_supported(p36_engine *e);
/* Arm: the session's next evaluated token (p36_session_eval, a continuous step) also samples on the last stage;
 * p36_pool_sample_take returns that result afterwards (-1: none arrived). 0 = ok, -1 = refused. */
int p36_pool_sample_arm(p36_session *s, const p36_remote_sample *rq, char *err, size_t errlen);
int p36_pool_sample_take(p36_session *s, p36_remote_sample_result *out);
/* Sample the logits the last stage holds for the session's current position (the first token after a prefill). */
int p36_pool_sample_now(p36_session *s, const p36_remote_sample *rq, p36_remote_sample_result *out, char *err, size_t errlen);

/* Pooled MTP. NEW p36_pool_session_set_mtp: tells the coordinator whether the session's request runs
 * MTP; every STEP of an MTP-on session carries QS_F_MTP_FILL. Called by the server before the request's prefill. */
void p36_pool_session_set_mtp(p36_session *s, bool on);
/* NEW. True when the pool can run spec cycles (workers started with --mtp, protocol v3+). Engine-wide. */
bool p36_pool_spec_supported(p36_engine *e);
/* MTP by load (rebase/mtp_by_load/DESIGN.md). The verify-row cap of the session's next spec steps, sent as
 * qs_spec_req.draft_cap (k drafts = k + 1 rows; 0 = the worker's own cap, the fixed-mode path). Set per iteration. */
void p36_pool_session_set_draft_cap(p36_session *s, uint32_t verify_rows);
/* The last stage's MTP draft depth (its CREATE capability bits 8..15), 0 without an MTP worker. */
int p36_pool_mtp_draft_tokens(p36_engine *e);
/* Plain steps of MTP-fill sessions run batched (the last stage reported QS_CAP_BATCH_MTP). For the startup log. */
bool p36_pool_batch_mtp(p36_engine *e);
/* True when every worker in the pool advertised QS_CAP_RAM_CKPT (in-RAM checkpoint LRU store). */
bool p36_pool_ramkv_supported(p36_engine *e);
/* Live Qwen4 pool status snapshot for telemetry, /qpool, /props, and startup/shutdown summaries. */
typedef struct {
    int nw;
    uint32_t n_layers;
    uint32_t cuts[2];
    char addr[2][128];
    uint32_t w_caps[2];
    bool broken;
    char last_err[128];
    bool batch_on;
    uint32_t batch_max;
    uint32_t inflight_ring;
    uint32_t inflight_cont;
    uint32_t active_slots;
    uint64_t reconnects;
    uint64_t errors;
    uint64_t n_single;
    uint64_t n_groups[5];
    uint64_t prefill_chunks;
    uint64_t prefill_tokens;
    uint64_t decode_steps;
    uint64_t spec_cycles;
    uint64_t spec_draft_tokens;
    uint64_t spec_accepted_tokens;
    uint64_t spec_full_accepts;
    uint64_t spec_replays;
    uint64_t bytes_tx;
    uint64_t bytes_rx;
} p36_pool_status;
bool p36_pool_get_status(p36_engine *e, p36_pool_status *out);
void p36_pool_slot_info(p36_session *s, int *slot_out, uint32_t *remote_len_out, uint32_t *mtp_end_out);
#define P36_POOL_SPEC_MAX_DRAFT 16
#define P36_POOL_SPEC_MAX_VERIFY (1 + P36_POOL_SPEC_MAX_DRAFT)
/* Result of a sample-and-draft start or of a finished spec cycle. For a start, commit_n and accepted are unused and
 * next_t0 is the sampled token. For a cycle: accepted[0..commit_n) were committed (accepted[0] is verify[0]); next_t0 is
 * the token S_last sampled after them, with n_draft drafts for it. */
typedef struct {
    int verify_n, commit_n;
    int accepted[P36_POOL_SPEC_MAX_VERIFY];
    int next_t0, close_rank;
    int n_draft;
    int drafts[P36_POOL_SPEC_MAX_DRAFT];
    uint64_t rng_after;
    uint32_t flags;
    /* The rng after the acceptance (before next_t0 was sampled) and after the sample (before the draft). A server
     * that replaces next_t0 continues from the state a single node would have (no sample: rng_accepted; a sampled
     * token replaced afterwards: rng_sampled) and asks for a redraft. */
    uint64_t rng_accepted, rng_sampled;
} p36_pool_spec_result;
/* draft_cap (both calls): the request's token budget, the rows of this step included (max_tokens - completion).
 * S_last drafts the next t0 with budget - committed rows as the single-node max_tokens, so the draft depth matches.
 * Sample the logits S_last holds (first token after a prefill) and draft from them, synchronously. 0 = ok, -1 = failed,
 * -2 = soft refusal (MTP-KV hole: the caller decodes plain). */
int p36_pool_spec_start(p36_session *s, const p36_remote_sample *rq, uint32_t draft_cap, p36_pool_spec_result *out,
                        char *err, size_t errlen);
/* Submit verify rows [t0, d1..dk] as ONE step (n = 1 + k <= P36_POOL_SPEC_MAX_VERIFY); the reply is awaited like a decode
 * step (wait_next, finish) and read with p36_pool_spec_take. 0 = ok, -1 = failed, -2 = soft refusal. */
int p36_pool_spec_submit(p36_session *s, const int *verify, int n, const p36_remote_sample *rq, uint32_t draft_cap,
                         char *err, size_t errlen);
int p36_pool_spec_take(p36_session *s, p36_pool_spec_result *out);
/* NEW: the server replaced the token S_last drafted for (hard think close, EOS -> think close). Draft for `token`
 * at the session position instead, nothing sampled; rq->rng is the rng to draft with. out as p36_pool_spec_start
 * (next_t0 = token). 0, -1, -2 (MTP-KV hole). */
int p36_pool_spec_redraft(p36_session *s, int token, const p36_remote_sample *rq, uint32_t draft_cap,
                          p36_pool_spec_result *out, char *err, size_t errlen);
int p36_sessions_eval_batch_with_prefill(
        p36_decode_item *items, int count,
        p36_session *prefill_session, const p36_tokens *prefill_prompt,
        char *err, size_t errlen);
typedef struct {
    float temperature;
    int top_k;
    float top_p;
    float min_p;
    const int *history;
    int n_history;
    float presence_penalty;
    float frequency_penalty;
    float repeat_penalty;
    const p36_logit_bias *bias;
    uint64_t *rng;
} p36_spec_params;

int p36_session_eval_speculative(p36_session *s, int first_token,
                                 int max_tokens, int eos_token,
                                 const p36_spec_params *params,
                                 int *accepted, int accepted_cap,
                                 char *err, size_t errlen);

/* ---- Pooled MTP: Qwen4 stage additions, NEW functions only (src/core/core_qwen4_stage.inc) ----
 * p36_qwen4_stage_abort_verify: a verify of [il_start, il_end) ran (stage_prefill_f VERIFY) and will not be committed:
 *   restore the range snapshot.  0, -ESTALE (no pending verify), -EIO (restore failed, session invalidated).
 * Last stage spec driver (the single-node core_19 cycle, split at the network):
 *   p36_qwen4_stage_spec_draft: draft rows for t0 at the session position (no forward).  Returns k >= 1 draft rows in
 *     rows[] (the verify is [t0, rows[0..k)], held in st), 0 = no verify (decode t0 plainly), < 0 = -errno.
 *     max_tokens: the request's token budget from t0 on (the single-node max_tokens argument).  *n_mtp = rows drafted
 *     by the MTP head, -1 with return 0 when the margin gate took every draft (the single-node "no-draft" cycle).
 *   p36_qwen4_stage_spec_verify: forward the verify rows (a prefix of the held cycle, >= 2) on [il_start, 40), accept
 *     (greedy, penalties or rejection sampling, as a single node), p36_qwen4_stage_commit.  0 = committed *commit_n
 *     rows (a bonus token is left for p36_session_sample_penalized), -EIO = the partial replay failed: the stage is back
 *     at its snapshot and *commit_n accepted rows must be replayed; other -errno.  The held cycle is released. */
int p36_qwen4_stage_abort_verify(p36_engine *e, p36_session *s, uint32_t il_start, uint32_t il_end,
                                 char *err, size_t errlen);
typedef struct p36_stage_spec p36_stage_spec;
p36_stage_spec *p36_qwen4_stage_spec_new(void);
void p36_qwen4_stage_spec_drop(p36_session *s, p36_stage_spec *st);
void p36_qwen4_stage_spec_free(p36_session *s, p36_stage_spec *st);
int p36_qwen4_stage_spec_draft(p36_session *s, p36_stage_spec *st, int t0, int max_tokens, int accepted_cap,
                               const p36_spec_params *sp, int *rows, int *n_mtp, char *err, size_t errlen);
/* Muse-Glimmer pipeline stage forward: runs layers [stage_lo, stage_hi) of the loaded stage engine.
 * stage_lo==0 embeds tokens (h_in ignored); stage_lo>0 ingests h_in [n_tok * 6656] f32.
 * stage_hi<52 writes h_out [n_tok * 6656] f32; stage_hi==52 computes logits when compute_logits!=0,
 * writes greedy top1 token id to *top1_id_out (if non-NULL), and full V logits to logits_out (if non-NULL). */
int p36_mg_stage_forward(p36_engine *e, p36_session *s,
                         const int *tokens, uint32_t n_tok, uint32_t pos0,
                         const float *h_in, float *h_out,
                         bool compute_logits, int32_t *top1_id_out,
                         float *logits_out, char *err, size_t errlen);
int p36_mg_stage_dims(const p36_engine *e, uint32_t *n_layer, uint32_t *n_embd,
                      uint32_t *n_vocab, uint32_t *stage_lo, uint32_t *stage_hi);

int p36_qwen4_stage_spec_verify(p36_engine *e, p36_session *s, p36_stage_spec *st, const int *verify, uint32_t n,
                                uint32_t il_start, uint32_t il_end, const void *in_boundary, size_t in_bytes,
                                const p36_spec_params *sp, uint32_t *commit_out, char *err, size_t errlen);
int p36_session_eval_speculative_argmax(p36_session *s, int first_token,
                                        int max_tokens, int eos_token,
                                        int *accepted, int accepted_cap,
                                        char *err, size_t errlen);
const float *p36_session_logits(p36_session *s, int *n_vocab);
void p36_session_invalidate(p36_session *s);
void p36_session_rewind(p36_session *s, int pos);
int p36_session_pos(p36_session *s);
int p36_session_ctx(p36_session *s);
int p36_engine_routed_quant_bits(p36_engine *e);
bool p36_engine_has_mtp(p36_engine *e);
/* Qwen4 (qwen4exp, GGUF or BCQ): its session payload carries PLE/QSA/MTP state. */
bool p36_engine_is_qwen4(p36_engine *e);
int p36_engine_mtp_draft_tokens(p36_engine *e);
int p36_engine_lookup_k(p36_engine *e);
bool p36_engine_spec_enabled(p36_engine *e);
/* Process-wide speculative-decoding counters for server telemetry.  Fed by the
 * shared speculative commit funnel, so every model and draft source is covered
 * without per-model code.  Disabled unless the server turns metrics on, so the
 * opt-in configuration stays cost-free.  draft/accepted exclude each step's
 * known pending token (llama.cpp parity). */
void p36_spec_stats_set_enabled(bool on);
void p36_spec_stats_note(int draft_tokens, int accepted_tokens);
void p36_spec_stats_get(uint64_t *draft_tokens, uint64_t *accepted_tokens,
                        uint64_t *verify_steps);
const p36_tokens *p36_session_tokens(p36_session *s);
int p36_engine_debug_tensor_row(p36_engine *e, const char *tensor_name, uint64_t row, float *dst, uint32_t n);
int p36_engine_debug_first_tensor_of_type(p36_engine *e, uint32_t type, char *name, size_t name_cap, uint32_t *n);
uint32_t p36_engine_debug_count_tensors_of_type(p36_engine *e, uint32_t type);
int p36_engine_debug_tensor_of_type_at(p36_engine *e, uint32_t type, uint32_t ordinal,
                                       char *name, size_t name_cap,
                                       uint32_t *in_dim, uint32_t *out_dim);
int p36_engine_debug_tensor_row_packed(p36_engine *e, const char *tensor_name, uint64_t row,
                                       void *dst, uint64_t dst_cap,
                                       uint64_t *row_bytes, uint32_t *type, uint32_t *n);

uint64_t p36_session_payload_bytes(p36_session *s);
int p36_session_stage_payload(p36_session *s, p36_session_payload_file *out,
                              char *err, size_t errlen);
int p36_session_write_staged_payload(const p36_session_payload_file *payload,
                                     FILE *fp, char *err, size_t errlen);
void p36_session_payload_file_free(p36_session_payload_file *payload);
int p36_session_save_payload(p36_session *s, FILE *fp, char *err, size_t errlen);
int p36_session_save_payload_ram(p36_session *s, FILE *fp, char *err, size_t errlen);
int p36_session_load_payload(p36_session *s, FILE *fp, uint64_t payload_bytes, char *err, size_t errlen);
/* Per-stage checkpoint of the layers [il_start, il_end) of an Inkling session (docs/distributed-inference.md).  kv_from > 0 writes a delta: full-attention KV rows from kv_from (rounded
 * down to 32) on, SWA rings and conv state whole.  Restore applies a base (kv_from 0) then the deltas in order, then restore_finish sets the token list. */
#define P36_CKPT_KV   1u   /* full-attention KV rows [kv_from, rows): append-only part */
#define P36_CKPT_TAIL 2u   /* SWA rings + conv state of the range: replaced at every checkpoint */
/* Staging chunk for KV/session payload save and restore loops (file copy, GPU tensor <-> FILE, checkpoint CRC).
 * Heap-allocated per call, never on the stack: these run on server worker threads.  Only the chunk count changes;
 * the on-disk layout and every short-read/short-write check are the same as with the old 64 KiB buffers. */
#define P36_KV_IO_CHUNK ((size_t)2 << 20)
int p36_inkling2_stage_snapshot(p36_session *s, uint32_t il_start, uint32_t il_end, uint32_t kv_from, uint32_t parts, FILE *fp, char *err, size_t errlen);
int p36_inkling2_stage_restore(p36_session *s, uint32_t il_start, uint32_t il_end, FILE *fp, uint64_t bytes, uint32_t *rows_out, uint32_t *parts_out, char *err, size_t errlen);
int p36_inkling2_stage_restore_finish(p36_session *s, const int32_t *tokens, uint32_t n, char *err, size_t errlen);
/* Store level helpers (p36_ckpt.h).  take: checkpoint of [il_start, il_end) at the session's current position; 0 queued, 1 skipped (writer busy or nothing new), <0 error.
 * restore: apply the stored checkpoint of the slot to the session (reset: invalidate the session first, true unless more ranges follow into the same session); the stored position must equal want_rows (0 = any) and its token hash must match tokens[0..rows).
 * 0 restored (*rows_out set), 1 nothing usable stored, <0 error. */
struct p36_ckpt_store;
int p36_inkling2_ckpt_take(p36_session *s, struct p36_ckpt_store *st, uint32_t il_start, uint32_t il_end, char *err, size_t errlen);
int p36_inkling2_ckpt_restore(p36_session *s, const char *root, uint32_t slot, uint32_t il_start, uint32_t il_end, const int32_t *tokens, uint32_t n_tokens,
                              uint32_t want_rows, bool reset, uint32_t *rows_out, char *err, size_t errlen);
int p36_session_save_snapshot(p36_session *s, p36_session_snapshot *snap, char *err, size_t errlen);
int p36_session_load_snapshot(p36_session *s, const p36_session_snapshot *snap, char *err, size_t errlen);
void p36_session_snapshot_free(p36_session_snapshot *snap);

int p36_qwen35_n_layer(void);
int p36_qwen35_n_embd(void);
int p36_qwen35_n_vocab(void);
int p36_engine_prefill_layers(p36_engine *e,
                              const p36_tokens *prompt,
                              int ctx_size,
                              float *layer_out,
                              float *logits,
                              char *err,
                              size_t errlen);
int p36_compare_prefill_layers(p36_engine *p36_e,
                               p36_engine *other_e,
                               const p36_tokens *prompt,
                               int ctx_size,
                               float *p36_layer_out,
                               float *other_layer_out,
                               float *p36_logits,
                               float *other_logits,
                               char *err,
                               size_t errlen);

#endif
