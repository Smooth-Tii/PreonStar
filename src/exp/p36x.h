/* Engine calls of the experimental code that src/p36.h does not have. Only with make P36_EXPERIMENTAL_POOL=1.
 * In this part p36-qstage is their only caller and src/exp/pool/qstage_stand_in.c their only implementation. */
#ifndef P36X_H
#define P36X_H

#include "p36.h"

/* floats per token between two stages, and the layers of the model */
int p36_engine_stage_width(p36_engine *e);
int p36_engine_n_layer(p36_engine *e);

/* Run layers [il0,il1) on n_tok rows from position pos0. in_hidden and out_hidden: n_tok x stage width. 0 = ok. */
int p36_qwen_stage_forward(p36_session *s, const int *tokens, uint32_t n_tok, uint32_t pos0, uint32_t il0, uint32_t il1,
                           const float *in_hidden, float *out_hidden, bool want_logits);

/* Keep the state of layers [il_lo,il_hi) at pos, and go back to it. 0 = ok. */
int p36_session_snapshot_stage(p36_session *s, uint32_t il_lo, uint32_t il_hi, uint32_t snap_id, int pos);
int p36_session_rollback_stage(p36_session *s, uint32_t il_lo, uint32_t il_hi, uint32_t snap_id, int expected_pos);

/* Draft rows: spec_snapshot before the forward of n_tok rows, spec_capture_end after it. spec_rollback then keeps the first keep_n. */
int p36_session_spec_snapshot(p36_session *s, uint32_t n_tok);
void p36_session_spec_capture_end(p36_session *s);
int p36_session_spec_rollback(p36_session *s, uint32_t keep_n);

#endif
