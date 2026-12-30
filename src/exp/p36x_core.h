/* The hooks in src/core (p36x_hook.h) and the helpers they call. */
#ifndef P36X_CORE_H
#define P36X_CORE_H

#include "p36x_hook.h"

#ifdef P36X_ON
#include "exp/qfn/p36_trellis.h"
/* src/exp/qfn/trellis_core.inc */
static void p36x_trellis_check(const p36_model *m);
/* src/exp/qfn/qfn_model.inc */
static bool p36x_qfn_file(const p36_model *m);
static void p36x_qfn_shape(const p36_model *m);
static bool p36x_qfn_bind(p36_weights *w, const p36_model *m);
static bool p36x_not_in_stage(const p36_engine *e, const p36_tensor *t);
static bool p36x_qfn_files_refused(p36_engine *e, const p36_engine_options *o);
/* src/exp/qfn/qfn_runtime.inc */
static bool p36x_qfn_on(void);
static bool p36x_qfn_step(uint32_t *rows);
static p36_vulkan_runtime *p36x_qfn_runtime_create(int ctx_size, uint32_t lo, uint32_t hi);
static bool p36x_qfn_runtime_reset(p36_vulkan_runtime *rt);
static void p36x_qfn_runtime_free(p36_vulkan_runtime *rt);
static bool p36x_qfn_runtime_reserve(p36_vulkan_runtime *rt, uint32_t need, uint32_t limit, uint32_t keep);
/* src/exp/pool/pool_stage.inc */
static bool p36x_stage_refused(p36_engine *e, const p36_engine_options *opt);
/* src/exp/pool/pool_client.inc */
static bool p36x_chain_on(const p36_engine *e);
static bool p36x_session_on(const p36_session *s);
static bool p36x_chain_refused(p36_engine *e, const p36_engine_options *opt);
static void p36x_chain_close(p36_engine *e);
static bool p36x_session_refused(p36_engine *e, p36_session *s);
static void p36x_session_gone(p36_session *s);
static bool p36x_chain_forward(p36_session *s, const int *tokens, uint32_t n_tok, uint32_t pos0, bool compute_logits);
static bool p36x_prefill_more(p36_session *s, bool more);
static void p36x_before_sync(p36_session *s);
static bool p36x_went_back(p36_session *s, const p36_tokens *prompt);
static bool p36x_rewound(p36_session *s, p36_tokens *prefix);
static int p36x_pool_mark(p36_session *s, bool pinned);
static int p36x_pool_rewind(p36_session *s, int keep);
static int p36x_reusable_prefix(const p36_session *s, int common, int prompt_len);
static int p36x_pool_submit(p36_session *s, int token, char *err, size_t errlen);
static int p36x_pool_submit_many(p36_session **ss, const int *tokens, int n, int *rc, char *errs, size_t errlen);
static int p36x_pool_wait_next(int ms, p36_session **out);
static int p36x_pool_finish(p36_session *s, char *err, size_t errlen);
static int p36x_pool_settle(void);
static bool p36x_pool_status(p36_engine *e, p36_pool_status *o);
static bool p36x_slot_info(p36_session *s, int *slot, uint32_t *len);
#endif

#endif
