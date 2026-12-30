/* Engine calls of the experimental code that src/p36.h does not have. Only with make P36_EXPERIMENTAL_POOL=1.
 * src/exp/pool/pool_stage.inc has them for Qwen3.8-Flash-Next (QFN) on Vulkan. */
#ifndef P36X_H
#define P36X_H

#include "p36.h"

/* floats per token between two stages, and the layers of the model */
int p36_engine_stage_width(p36_engine *e);
int p36_engine_n_layer(p36_engine *e);
/* rows of the largest step. More rows in one call are cut into steps */
uint32_t p36_engine_stage_rows(p36_engine *e);

/* Before p36_engine_open: the file with the n-gram table, NULL = it is in the model file. And were -ctk and -ctv given? If not, the
 * model takes its own type. */
void p36_engine_ple_file(const char *path);
void p36_engine_kv_types_given(bool k, bool v);

/* Run layers [il0,il1) on n_tok rows from position pos0. in_hidden and out_hidden: n_tok x stage width. 0 = ok. */
int p36_qwen_stage_forward(p36_session *s, const int *tokens, uint32_t n_tok, uint32_t pos0, uint32_t il0, uint32_t il1,
                           const float *in_hidden, float *out_hidden, bool want_logits);

/* The output head on rows of the last layer. logits: n_rows x p36_engine_vocab_size, or NULL: the logits of the last row are then the
 * ones of the session, as after p36_session_eval. This part runs one row, more rows are for drafts. 0 = ok. */
int p36_qwen_head_forward(p36_session *s, const float *hidden, uint32_t n_rows, float *logits);

/* Keep the state of layers [il_lo,il_hi) at pos, and go back to it. 0 = ok. */
int p36_session_snapshot_stage(p36_session *s, uint32_t il_lo, uint32_t il_hi, uint32_t snap_id, int pos);
int p36_session_rollback_stage(p36_session *s, uint32_t il_lo, uint32_t il_hi, uint32_t snap_id, int expected_pos);

/* Draft rows: spec_snapshot before the forward of n_tok rows, spec_capture_end after it. spec_rollback then keeps the first keep_n. */
int p36_session_spec_snapshot(p36_session *s, uint32_t n_tok);
void p36_session_spec_capture_end(p36_session *s);
int p36_session_spec_rollback(p36_session *s, uint32_t keep_n);

/* The coordinator (src/exp/pool/pool_client.inc) is driven with the p36_pool_* calls of p36.h. Four more:
 * the first layers of all workers, "12,30", before p36_engine_open (pool_connect then has as many addresses, and pool_cut is the first
 * number), and the end of a running p36_pool_decode_wait_next, from any thread. p36_pool_worker: worker k, false = there is none.
 * p36_pool_turn: the token where the last question of the user begins. p36_session_mark_pinned keeps the last mark in front of it. */
void p36_pool_cuts(const char *list);
bool p36_pool_worker(p36_engine *e, int k, const char **host, int *port, uint32_t *first, uint32_t *end);
void p36_pool_decode_wake(p36_engine *e);
void p36_pool_turn(p36_session *s, int at);

#endif
