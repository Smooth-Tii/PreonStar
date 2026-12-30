/* p36.c - manifest for the core module.
 *
 * The implementation lives in ordered fragments under src/core/ so each file
 * stays navigable.  They are included into this single translation unit,
 * in this order, because the module is dense with file-scope statics:
 * splitting it into separate TUs would export those statics and cost
 * inlining on the hot paths (this build has no LTO).  Codegen is unchanged
 * by construction.
 *
 * Do not reorder these lines; the order is the program declaration order.
 */
#include "exp/p36x_hook.h"
#include "core_00_f16_to_f32.inc"
#include "exp/p36x_core.h"
#include "core_01_q8_0_row_bytes.inc"
#include "core_02_j_skip_ws.inc"
#include "core_03_j_eval_cmp.inc"
#include "core_04_think_mode_for_context.inc"
#include "core_05_get_scale_min_k4.inc"
#include "core_06_matmul_batch_worker.inc"
#include "core_07_rms_norm_rows.inc"
#include "p36_vision_resident.h"
#include "p36_vision_stream.h"
#include "core_08_model_open.inc"
#include "core_09_weights_bind.inc"
#include "core_10_hadamard_width_index.inc"
#include "core_11_hadamard_fwht_host.inc"
#include "core_12_cpu_runtime_free.inc"
#include "core_inkling2.inc"
#include "core_muse_glimmer.inc"
#include "core_13_apply_rope_axes.inc"
#include "core_14_forward_full_attn_batch.inc"
#include "core_15_forward_tokens_cpu.inc"
#include "core_16_next_pow2.inc"
#include "core_bcq.inc"
#include "core_17_sample_top_p_min_p.inc"
#include "core_18_session_free.inc"
#include "p36_payload_vision.h"       /* vision state block appended to session payloads (feature-gap #16) */
#include "core_19_mtp_timing_report.inc"
#include "core_qwen4_stage.inc"
#include "core_qwen4_stage_snap.inc"
#include "core_qwen4_pool.inc"        /* Qwen4 BCQ pool coordinator (--qpool), the p36_pool_* calls of p36.h */
#if defined(P36_EXPERIMENTAL_POOL) && !defined(P36_NO_GPU)
#include "exp/qfn/trellis_core.inc"
#include "exp/pool/pool_stage.inc"
#include "exp/pool/pool_client.inc"
#endif
