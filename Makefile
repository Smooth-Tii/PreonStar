comma := ,
CC ?= cc
CXX ?= c++
GLSLC ?= ./scripts/glslc
.DEFAULT_GOAL := all

NATIVE_CPU_FLAG ?= -march=native

CFLAGS ?= -O3 -ffast-math $(NATIVE_CPU_FLAG) -Wall -Wextra -std=c99
LLAMA_CPP_DIR ?= llama.cpp
LLAMA_BUILD_DIR ?= $(LLAMA_CPP_DIR)/build
REFERENCE_MODEL ?= gguf/Qwen3.6-35B-A3B-Q8_0.gguf
QWEN27B_MODEL ?= gguf/Qwen3.8-27B-UD-IQ3_S.gguf
QWEN27B_PROMPT ?= tests/long_context_story_prompt.txt
QWEN27B_GEN ?= 128
QWEN27B_GATE_GEN ?= 32
QWEN27B_LLAMA_PROMPT ?= 64
QWEN27B_LLAMA_BENCH ?= $(LLAMA_CPP_DIR)/build-vulkan/bin/llama-bench
SAMPLING_TEST := tests/test_sampling
WEB_STATE_TEST := tests/test_web_state
OPENROUTER_MODEL ?= qwen/qwen3.6-35b-a3b
OPENROUTER_OUT ?= tools/gguf-tools/quality-testing/local/openrouter
OPENROUTER_COUNT ?= 100
LLAMA_INCLUDE := -I"$(LLAMA_CPP_DIR)/include" -I"$(LLAMA_CPP_DIR)/ggml/include"
LLAMA_LIBS := \
	"$(LLAMA_BUILD_DIR)/src/libllama.a" \
	"$(LLAMA_BUILD_DIR)/ggml/src/libggml.a" \
	"$(LLAMA_BUILD_DIR)/ggml/src/libggml-cpu.a" \
	"$(LLAMA_BUILD_DIR)/ggml/src/libggml-base.a"
LLAMA_LDLIBS := -lstdc++ -fopenmp
# Split translation units keep their fragments under src/<module>/. The fragments
# include project headers by bare name, so the tree root and each module directory
# must be on the quoted-include search path for every compile.
SRC_INCS := -I. -Isrc -Isrc/core -Isrc/server -Isrc/agent -Isrc/vulkan -Ithird_party
CPU_CFLAGS := $(filter-out -ffast-math,$(CFLAGS)) -D_GNU_SOURCE -fno-finite-math-only -DP36_NO_GPU $(SRC_INCS)
GPU_CFLAGS := $(CFLAGS) -D_GNU_SOURCE -fno-finite-math-only $(SRC_INCS)
# `PROG --version` prints this. ponytail: objects are not rebuilt when only the version changes; release builds
# start clean, so only a local incremental build can show an older string.
P36_VERSION ?= $(shell git describe --tags --match 'v*' --always --dirty 2>/dev/null || echo unknown)
CPU_CFLAGS += -DP36_VERSION='"$(P36_VERSION)"'
GPU_CFLAGS += -DP36_VERSION='"$(P36_VERSION)"'
VULKAN_CFLAGS ?=
LDLIBS ?= -lm -pthread
GPU_LDLIBS := $(LDLIBS) -ldl -lvulkan
HAVE_LIBURING := $(shell printf '#include <liburing.h>\nint main(void){return 0;}\n' | $(CC) -x c - -luring -o /dev/null 2>/dev/null && echo 1 || echo 0)
ifeq ($(HAVE_LIBURING),1)
GPU_CFLAGS += -DP36_HAVE_LIBURING=1
GPU_LDLIBS += -luring
endif
# make WITH_CUDA=1: builds the standalone native CUDA backend (src/p36_cuda.cu, select with --cuda or P36_CUDA_BACKEND=1). Off by default.
WITH_CUDA ?= 0
CUDA_DIR ?= /opt/cuda
NVCC ?= $(CUDA_DIR)/bin/nvcc
CUDA_ARCH ?= native
ifeq ($(WITH_CUDA),1)
GPU_CFLAGS += -DP36_HAVE_CUDA=1
GPU_LDLIBS += -L$(CUDA_DIR)/lib64 -Wl,-rpath,$(CUDA_DIR)/lib64 -lcudart -lcublas -lstdc++
endif
VULKAN_SHADERS := \
	vulkan/gdn_front.spv \
	vulkan/matmul_f16.spv \
	vulkan/matmul_bf16.spv \
	vulkan/vision_matmul_f16.spv \
	vulkan/vision_attention.spv \
	vulkan/vision_attention_hd64.spv \
	vulkan/vision_attention_hd72.spv \
	vulkan/vision_attention_tiled_hd72.spv \
	vulkan/vision_attention_tiled_hd72_f32.spv \
	vulkan/vision_ops.spv \
	vulkan/matmul_f32.spv \
	vulkan/matmul_f32_fast.spv \
	vulkan/matmul_f32_fast_t8.spv \
	vulkan/matmul_f32_fast_w256.spv \
	vulkan/matmul_bf16_t8.spv \
	vulkan/add.spv \
	vulkan/hadamard_prepare.spv \
	vulkan/directional_steering.spv \
	vulkan/add_rms_norm.spv \
	vulkan/add_rms_norm_q8_k.spv \
	vulkan/rms_norm.spv \
	vulkan/swiglu.spv \
	vulkan/swiglu_q8_k.spv \
	vulkan/rope_qwen.spv \
	vulkan/rope_qwen_mrope.spv \
	vulkan/rms_norm_rope_qwen.spv \
	vulkan/rms_norm_rope_kv_qwen.spv \
	vulkan/copy_rows.spv \
	vulkan/embed_row.spv \
	vulkan/recur_window.spv \
	vulkan/conv_silu.spv \
	vulkan/recur_conv_silu_decode.spv \
	vulkan/clover_conv_silu.spv \
	vulkan/clover_bd_gdn.spv \
	vulkan/clover_bd_gdn_f16.spv \
	vulkan/clover_router_topk.spv \
	vulkan/recur_norm_gate.spv \
	vulkan/recur_norm_gate_q8_k.spv \
	vulkan/delta_qk.spv \
	vulkan/delta_qkv.spv \
	vulkan/delta_gates.spv \
	vulkan/quantize_q8_0.spv \
	vulkan/quantize_q8_k.spv \
	vulkan/predequant_b16.spv \
	vulkan/matmul_q8_0.spv \
	vulkan/matmul_q8_0_p36.spv \
	vulkan/matmul_q8_0_f32b.spv \
	vulkan/matmul_q8_0_f32b_pair.spv \
	vulkan/shared_gate_up_decode.spv \
	vulkan/shared_down_tail_decode.spv \
	vulkan/matmul_q8_0_mm.spv \
	vulkan/matmul_q8_0_mm_f16.spv \
	vulkan/matmul_q8_0_mm_f16_block.spv \
	vulkan/matmul_q8_0_mm_f16_out32.spv \
	vulkan/matmul_q8_0_f32b_nx.spv \
	vulkan/matmul_q8_0_verify.spv \
	vulkan/shared_gate_up_verify.spv \
	vulkan/shared_down_verify.spv \
	vulkan/matmul_q8_0_decode.spv \
	vulkan/matmul_q8_0_decode_p36.spv \
	vulkan/matmul_q8_0_decode_b64.spv \
	vulkan/matmul_kquant.spv \
	vulkan/matmul_kquant_mmq.spv \
	vulkan/matmul_q5k_mmq.spv \
	vulkan/matmul_q6k_mmq.spv \
	vulkan/matmul_q5k_mmq_fast.spv \
	vulkan/matmul_q6k_mmq_fast.spv \
	vulkan/delta_net.spv \
	vulkan/delta_net_fast.spv \
	vulkan/delta_net_cols.spv \
	vulkan/delta_net_cols_f16.spv \
	vulkan/delta_net_decode.spv \
	vulkan/delta_net_decode_reg.spv \
	vulkan/delta_net_decode_reg_f16.spv \
	vulkan/delta_net_decode_reg_coal_f16.spv \
	vulkan/attn_scores.spv \
	vulkan/attn_post.spv \
	vulkan/attn_reduce.spv \
	vulkan/attn_decode_fused.spv \
	vulkan/attn_decode_split.spv \
	vulkan/attn_prefill_qtile.spv \
	vulkan/attn_prefill_qtile2.spv \
	vulkan/attn_prefill_qtile2_gqa6.spv \
	vulkan/attn_prefill_fa_gqa6.spv \
	vulkan/attn_prefill_fa_gqa8.spv \
	vulkan/attn_prefill_fa_f16_gqa6.spv \
	vulkan/attn_prefill_fa_f16_gqa8.spv \
	vulkan/attn_decode_fa_gqa6.spv \
	vulkan/attn_decode_fa_gqa8.spv \
	vulkan/attn_decode_fa_f16_gqa6.spv \
	vulkan/attn_decode_fa_f16_gqa8.spv \
	vulkan/attn_combine.spv \
	vulkan/moe_gate_up.spv \
	vulkan/moe_gate_up_iq2s.spv \
	vulkan/router_topk.spv \
	vulkan/moe_tiles.spv \
	vulkan/kv_store.spv \
	vulkan/kv_store_quant.spv \
	vulkan/rms_norm_rope_kv_qwen_quant.spv \
	vulkan/top2.spv \
	vulkan/argmax_rows.spv \
	vulkan/logits_penalize_rows.spv \
	vulkan/spec_logits_pack.spv \
	vulkan/topk8.spv \
	vulkan/topk64.spv \
	vulkan/logits_minp_pack.spv \
	vulkan/moe_gate_up_f32b.spv \
	vulkan/moe_gate_up_f32b_iq2s.spv \
	vulkan/moe_down_q2k_f32b_iq2s.spv \
	vulkan/moe_gate_up_decode.spv \
	vulkan/moe_gate_up_decode_iq2s.spv \
	vulkan/moe_gate_up_decode_iq2s_r4.spv \
	vulkan/moe_gate_up_decode_iq3xxs.spv \
	vulkan/moe_gate_up_decode_iq3s.spv \
	vulkan/moe_gate_up_decode_iq3xxs_r4.spv \
	vulkan/moe_gate_up_decode_q3k.spv \
	vulkan/moe_gate_up_decode_iq2s_iq2xxs.spv \
	vulkan/moe_gate_up_decode_iq2s_iq2xxs_r4.spv \
	vulkan/moe_down_q2k_sum_decode_iq2s.spv \
	vulkan/moe_down_q2k_sum_decode_iq3s.spv \
	vulkan/moe_down_q2k_sum_decode_iq3s_r4.spv \
	vulkan/moe_down_q2k_sum_decode_iq3xxs.spv \
	vulkan/moe_down_q2k_sum_decode_iq3xxs4.spv \
	vulkan/moe_down_q2k_sum_decode_iq3xxs4r4.spv \
	vulkan/moe_down_q2k_sum_decode_q3k.spv \
	vulkan/moe_down_q2k_sum_decode_q3kr4.spv \
	vulkan/moe_down_q2k_f32b.spv \
	vulkan/moe_down_q2k_sum_decode.spv \
	vulkan/moe_gate_up_q4k_f32b.spv \
	vulkan/moe_gate_up_q4k_f32b_r4.spv \
	vulkan/moe_down_q4k_sum_decode.spv \
	vulkan/moe_down_q4k_sum_decode_split_r4.spv \
	vulkan/moe_gate_up_gemm_q2k.spv \
	vulkan/moe_gate_up_gemm_q2k_t16.spv \
	vulkan/moe_gate_up_f32b_q2k.spv \
	vulkan/moe_down_sum_decode_q2k.spv \
	vulkan/moe_gate_up_gemm_iq4nl.spv \
	vulkan/moe_gate_up_gemm_iq4nl_t16.spv \
	vulkan/moe_down_gemm_iq4nl.spv \
	vulkan/moe_down_gemm_iq4nl_t16.spv \
	vulkan/moe_gate_up_f32b_iq4nl.spv \
	vulkan/moe_down_sum_decode_iq4nl.spv \
	vulkan/moe_gate_up_gemm_iq2xs.spv \
	vulkan/moe_gate_up_gemm_iq2xs_t16.spv \
	vulkan/moe_down_gemm_iq2xs.spv \
	vulkan/moe_down_gemm_iq2xs_t16.spv \
	vulkan/moe_gate_up_f32b_iq2xs.spv \
	vulkan/moe_down_sum_decode_iq2xs.spv \
	vulkan/moe_gate_up_gemm_iq1s.spv \
	vulkan/moe_gate_up_gemm_iq1s_t16.spv \
	vulkan/moe_down_gemm_iq1s.spv \
	vulkan/moe_down_gemm_iq1s_t16.spv \
	vulkan/moe_gate_up_f32b_iq1s.spv \
	vulkan/moe_down_sum_decode_iq1s.spv \
	vulkan/moe_gate_up_f32b_iq3s.spv \
	vulkan/moe_gate_up_f32b_q5k.spv \
	vulkan/moe_down_sum_decode_q5k.spv \
	vulkan/moe_gate_up_f32b_q6k.spv \
	vulkan/moe_down_sum_decode_q6k.spv \
	vulkan/moe_gate_up_f32b_iq4xs.spv \
	vulkan/moe_down_sum_decode_iq4xs.spv \
	vulkan/moe_gate_up_f32b_iq3s_r4.spv \
	vulkan/moe_gate_up_f32b_q5k_r4.spv \
	vulkan/moe_down_sum_decode_q5k_split_r4.spv \
	vulkan/moe_gate_up_f32b_q6k_r4.spv \
	vulkan/moe_down_sum_decode_q6k_split_r4.spv \
	vulkan/moe_gate_up_f32b_q5k_r4_l16.spv \
	vulkan/moe_down_sum_decode_q5k_split_r4_l16.spv \
	vulkan/moe_gate_up_f32b_iq4xs_r4.spv \
	vulkan/moe_down_sum_decode_iq4xs_split_r4.spv \
	vulkan/moe_gate_up_f32b_q2k_r4.spv \
	vulkan/moe_down_sum_decode_q2k_split_r4.spv \
	vulkan/moe_gate_up_f32b_iq4nl_r4.spv \
	vulkan/moe_down_sum_decode_iq4nl_split_r4.spv \
	vulkan/moe_gate_up_f32b_iq2xs_r4.spv \
	vulkan/moe_down_sum_decode_iq2xs_split_r4.spv \
	vulkan/moe_gate_up_f32b_iq1s_r4.spv \
	vulkan/moe_down_sum_decode_iq1s_split_r4.spv \
	vulkan/moe_gate_up_gemm.spv \
	vulkan/moe_gate_up_gemm_iq2s.spv \
	vulkan/moe_gate_up_gemm_iq3xxs.spv \
	vulkan/moe_gate_up_gemm_iq3s.spv \
	vulkan/moe_gate_up_gemm_q3k.spv \
	vulkan/moe_gate_up_gemm_iq2s_iq2xxs.spv \
	vulkan/moe_down_gemm_iq2s.spv \
	vulkan/moe_down_gemm_iq3s.spv \
	vulkan/moe_down_gemm_iq3xxs.spv \
	vulkan/moe_down_gemm_q3k.spv \
	vulkan/moe_gate_up_gemm_q4k.spv \
	vulkan/moe_down_gemm_q4k.spv \
	vulkan/moe_gate_up_gemm_q5k.spv \
	vulkan/moe_down_gemm_q5k.spv \
	vulkan/moe_gate_up_gemm_q6k.spv \
	vulkan/moe_down_gemm_q6k.spv \
	vulkan/moe_gate_up_gemm_iq4xs.spv \
	vulkan/moe_down_gemm_iq4xs.spv \
	vulkan/moe_gate_up_gemm_q80.spv \
	vulkan/moe_down_gemm_q80.spv \
	vulkan/moe_down_gemm.spv \
	vulkan/moe_matvec.spv \
	vulkan/moe_matvec_fast.spv \
	vulkan/dense_iq3_xxs_decode.spv \
	vulkan/dense_iq3_xxs_decode_r4.spv \
	vulkan/dense_iq3_xxs_decode_nx.spv \
	vulkan/dense_iq3_xxs_decode_nx2.spv \
	vulkan/dense_iq3_xxs_decode_nx3.spv \
	vulkan/dense_iq3_xxs_decode_nx4.spv \
	vulkan/dense_iq3_xxs_mmq.spv \
	vulkan/dense_iq3_xxs_mmq_pair.spv \
	vulkan/dense_iq3_s_decode.spv \
	vulkan/dense_iq3_s_decode_full.spv \
	vulkan/dense_iq3_s_decode_r4.spv \
	vulkan/dense_iq3_s_decode_r1.spv \
	vulkan/dense_iq3_s_mmq.spv \
	vulkan/dense_iq3_s_bm64_mmq.spv \
	vulkan/dense_iq3_s_mmq_r4.spv \
	vulkan/dense_iq4_xs.spv \
	vulkan/dense_iq4_xs_decode.spv \
	vulkan/dense_iq4_xs_rows.spv \
	vulkan/dense_iq4_xs_rows2.spv \
	vulkan/dense_iq4_xs_rows3.spv \
	vulkan/dense_iq4_xs_mmq.spv \
	vulkan/dense_iq1_m.spv \
	vulkan/dense_extra_decode.spv \
	vulkan/dense_extra_decode_q2_0.spv \
	vulkan/dense_extra_decode_pq2_0.spv \
	vulkan/dense_extra_small_q2_0.spv \
	vulkan/dense_extra_small_pq2_0.spv \
	vulkan/dense_extra_mmq_pq2_0.spv \
	vulkan/dense_extra_decode_ptq1_0.spv \
	vulkan/dense_extra_decode_ptq1_0_nx.spv \
	vulkan/dense_extra_mmq_ptq1_0.spv \
	vulkan/dense_extra_decode_iq2s_pair.spv \
	vulkan/dense_extra_decode_iq2s.spv \
	vulkan/dense_extra_decode_iq2xxs.spv \
	vulkan/dense_extra_decode_iq2xs.spv \
	vulkan/dense_extra_mmq_iq2s.spv \
	vulkan/dense_extra_mmq.spv \
	vulkan/dense_extra_mmq_q2_0.spv \
	vulkan/dense_kquant_mmq.spv \
	vulkan/dense_q4k_mmq.spv \
	vulkan/dense_q5k_mmq.spv \
	vulkan/dense_q6k_mmq.spv \
	vulkan/dense_kquant_decode.spv \
	vulkan/dense_kquant_decode_f16act.spv \
	vulkan/dense_q4k_decode_f16act.spv \
	vulkan/dense_q4k_decode_r1_f16act.spv \
	vulkan/dense_q5k_decode_f16act.spv \
	vulkan/dense_q6k_decode_f16act.spv \
	vulkan/dense_q4k_decode.spv \
	vulkan/dense_q4k_decode_r1.spv \
	vulkan/dense_q5k_decode.spv \
	vulkan/dense_q5k_decode_fast.spv \
	vulkan/dense_q5k_decode_fast_r1.spv \
	vulkan/dense_q6k_decode.spv \
	vulkan/dense_q6k_decode_fast.spv \
	vulkan/dense_q6k_decode_fast_r1.spv \
	vulkan/dense_q3k_decode.spv \
	vulkan/dense_q2k_decode.spv \
	vulkan/dense_q3k_rows.spv \
	vulkan/dense_q4k_rows.spv \
	vulkan/dense_q5k_rows.spv \
	vulkan/dense_q6k_rows.spv \
	vulkan/dense_q3k_rows2.spv \
	vulkan/dense_q3k_rows3.spv \
	vulkan/dense_q4k_rows2.spv \
	vulkan/dense_q4k_rows3.spv \
	vulkan/dense_q5k_rows2.spv \
	vulkan/dense_q5k_rows3.spv \
	vulkan/dense_q6k_rows2.spv \
	vulkan/dense_q6k_rows3.spv \
	vulkan/moe_reduce.spv \
	vulkan/moe_gate_up_gemm_t16.spv \
	vulkan/moe_gate_up_gemm_iq2s_t16.spv \
	vulkan/moe_gate_up_gemm_iq3xxs_t16.spv \
	vulkan/moe_gate_up_gemm_iq3s_t16.spv \
	vulkan/moe_gate_up_gemm_q3k_t16.spv \
	vulkan/moe_gate_up_gemm_iq2s_iq2xxs_t16.spv \
	vulkan/moe_down_gemm_t16.spv \
	vulkan/moe_down_gemm_iq2s_t16.spv \
	vulkan/moe_down_gemm_iq3s_t16.spv \
	vulkan/moe_down_gemm_iq3xxs_t16.spv \
	vulkan/moe_down_gemm_q3k_t16.spv \
	vulkan/moe_gate_up_gemm_q4k_t16.spv \
	vulkan/moe_down_gemm_q4k_t16.spv \
	vulkan/moe_gate_up_gemm_q5k_t16.spv \
	vulkan/moe_down_gemm_q5k_t16.spv \
	vulkan/moe_gate_up_gemm_q6k_t16.spv \
	vulkan/moe_down_gemm_q6k_t16.spv \
	vulkan/moe_gate_up_gemm_iq4xs_t16.spv \
	vulkan/moe_down_gemm_iq4xs_t16.spv \
	vulkan/moe_gate_up_gemm_q80_t16.spv \
	vulkan/moe_down_gemm_q80_t16.spv \
	vulkan/moe_down_route_reduce.spv \
	vulkan/moe_down_route_reduce_tail.spv \
	vulkan/moe_down_route_reduce_f64.spv \
	vulkan/moe_down_route_reduce_tail_f64.spv \
	vulkan/ffn_tail.spv \
	vulkan/inkling2_mix.spv \
	vulkan/inkling2_post_attn_mix.spv \
	vulkan/inkling2_f32_gemm.spv \
	vulkan/inkling2_f32_gemm_exact.spv \
	vulkan/inkling2_control_prep.spv \
	vulkan/inkling2_control_prep_down.spv \
	vulkan/inkling2_control_prep_down_n2.spv \
	vulkan/inkling2_control_prep_down_n3.spv \
	vulkan/inkling2_control_prep_down_n4.spv \
	vulkan/inkling2_control_gate.spv \
	vulkan/inkling2_control_gate_decode.spv \
	vulkan/inkling2_control_gate_decode_n2.spv \
	vulkan/inkling2_control_gate_decode_n3.spv \
	vulkan/inkling2_control_gate_decode_n4.spv \
	vulkan/inkling2_f32_to_f16.spv \
	vulkan/inkling2_conv.spv \
	vulkan/inkling2_conv_kv_store.spv \
	vulkan/inkling2_conv_kv_store_q8.spv \
	vulkan/inkling2_conv_kv_store_q4.spv \
	vulkan/inkling2_harmonic_copy_kv.spv \
	vulkan/inkling2_harmonic_shift_conv.spv \
	vulkan/inkling2_clip_norm.spv \
	vulkan/inkling2_clip_norm_batch.spv \
	vulkan/inkling2_moe_down_reduce_conv_batch.spv \
	vulkan/inkling2_rms_norm_q8k.spv \
	vulkan/inkling2_router_topk.spv \
	vulkan/inkling2_moe_reduce.spv \
	vulkan/inkling2_softcap.spv \
	vulkan/inkling2_attn_decode.spv \
	vulkan/inkling2_attn_decode_batch.spv \
	vulkan/inkling2_attn_decode_q8.spv \
	vulkan/inkling2_attn_decode_q4.spv \
	vulkan/inkling2_attn_decode_q8_batch.spv \
	vulkan/inkling2_attn_decode_q4_batch.spv \
	vulkan/inkling2_attn_combine.spv \
	vulkan/inkling2_attn_combine_batch.spv \
	vulkan/inkling2_attn_prefill.spv \
	vulkan/inkling2_attn_prefill_q8.spv \
	vulkan/inkling2_attn_prefill_q4.spv \
	vulkan/inkling2_moe_down_decode_iq4nl.spv \
	vulkan/inkling2_moe_down_decode_iq4nl_split.spv \
	vulkan/inkling2_moe_down_decode_q5_0.spv \
	vulkan/inkling2_moe_down_decode_nvfp4.spv \
	vulkan/inkling2_moe_down_decode_q2_0.spv \
	vulkan/inkling2_moe_down_reduce_conv.spv \
	vulkan/inkling2_moe_down_gemm_iq4nl.spv \
	vulkan/inkling2_moe_down_gemm_iq4nl_split.spv \
	vulkan/inkling2_moe_down_gemm_q5_0.spv \
	vulkan/inkling2_moe_down_gemm_nvfp4.spv \
	vulkan/inkling2_moe_down_gemm_q2_0.spv \
	vulkan/inkling2_moe_gate_up_decode_iq2xxs.spv \
	vulkan/inkling2_moe_gate_up_decode_iq2xs.spv \
	vulkan/inkling2_moe_gate_up_decode_iq2s.spv \
	vulkan/inkling2_moe_gate_up_decode_iq3xxs.spv \
	vulkan/inkling2_moe_gate_up_decode_iq3xxs_sm.spv \
	vulkan/inkling2_moe_gate_up_decode_iq3s.spv \
	vulkan/inkling2_moe_gate_up_decode_iq1s.spv \
	vulkan/inkling2_moe_gate_up_decode_q4k.spv \
	vulkan/inkling2_moe_gate_up_decode_q4k_sm.spv \
	vulkan/inkling2_moe_gate_up_gemm_iq2xxs.spv \
	vulkan/inkling2_moe_gate_up_gemm_iq2xs.spv \
	vulkan/inkling2_moe_gate_up_gemm_iq2s.spv \
	vulkan/inkling2_moe_gate_up_gemm_iq3xxs.spv \
	vulkan/inkling2_moe_gate_up_gemm_iq3xxs_sm.spv \
	vulkan/inkling2_moe_gate_up_gemm_iq3s.spv \
	vulkan/inkling2_moe_gate_up_gemm_iq1s.spv \
	vulkan/inkling2_moe_gate_up_gemm_q4k.spv \
	vulkan/inkling2_moe_gate_up_gemm_q4k_sm.spv \
	vulkan/inkling2_qkv_rel_q4k_decode.spv \
	vulkan/inkling2_qkv_rel_q6k_decode.spv \
	vulkan/inkling2_wo_q4k_decode.spv \
	vulkan/inkling2_wo_q4k_decode_n2.spv \
	vulkan/inkling2_wo_q4k_decode_n3.spv \
	vulkan/inkling2_wo_q4k_decode_n4.spv \
	vulkan/inkling2_qkv_rel_q4k_decode_n2.spv \
	vulkan/inkling2_qkv_rel_q4k_decode_n3.spv \
	vulkan/inkling2_qkv_rel_q4k_decode_n4.spv \
	vulkan/matmul_q8_0_f32b_pair_n2.spv \
	vulkan/matmul_q8_0_f32b_pair_n3.spv \
	vulkan/matmul_q8_0_f32b_pair_n4.spv \
	vulkan/qwen4_hc_norm.spv \
	vulkan/qwen4_hc_lo.spv \
	vulkan/qwen4_hc_mean.spv \
	vulkan/qwen4_hc_combine.spv \
	vulkan/qwen4_hc_combine_norm.spv \
	vulkan/qwen4_sigmoid_mul.spv \
	vulkan/qwen4_ple_gate.spv \
	vulkan/qwen4_ple_conv.spv \
	vulkan/qsa_pool_qrope.spv \
	vulkan/qsa_score_m1.spv \
	vulkan/qsa_score_m8.spv \
	vulkan/qsa_topk.spv \
	vulkan/qsa_attn_sparse.spv \
	vulkan/qsa_attn_pf_gqa8.spv \
	vulkan/qsa_attn_dec_gqa8.spv \
	vulkan/qsa_attn_pf_gqa8_seal.spv \
	vulkan/qsa_attn_dec_gqa8_seal.spv \
	vulkan/qsa_attn_pf_gqa8_paged.spv \
	vulkan/qsa_attn_dec_gqa8_paged.spv \
	vulkan/sealkv_store.spv \
	vulkan/sealkv_seal4.spv \
	vulkan/sealkv_seal2.spv \
	vulkan/recur_norm_gate_sigmoid.spv \
	vulkan/recur_norm_gate_q8_k_sigmoid.spv \
	vulkan/bcq_wht32.spv \
	vulkan/bcq_dense_pv3.spv \
	vulkan/bcq_dense_pv3_m8.spv \
	vulkan/bcq_dense_pv3_m16.spv \
	vulkan/bcq_dense_pv3_mm.spv \
	vulkan/bcq_dense_nf4b.spv \
	vulkan/bcq_dense_nf4b_m8.spv \
	vulkan/bcq_dense_nf4b_m16.spv \
	vulkan/bcq_dense_nf4b_perm.spv \
	vulkan/bcq_dense_nf4b_perm_m8.spv \
	vulkan/bcq_dense_nf4b_perm_m16.spv \
	vulkan/bcq_dense_q6r.spv \
	vulkan/bcq_dense_q6r_m2.spv \
	vulkan/bcq_dense_q6r_m4.spv \
	vulkan/bcq_dense_q6r_m8.spv \
	vulkan/bcq_dense_q6r_m16.spv \
	vulkan/bcq_dense_nf4b_mm.spv \
	vulkan/bcq_mg_qk_norm_rope_kv.spv \
	vulkan/bcq_mg_attn.spv \
	vulkan/bcq_mg_attn_split.spv \
	vulkan/bcq_mg_attn_combine.spv \
	vulkan/bcq_rms_norm.spv \
	vulkan/bcq_mg_post_add_pre_norm.spv \
	vulkan/bcq_mg_logit_post.spv \
	vulkan/bcq_dense_q6r_mm.spv \
	vulkan/bcq_dense_q6r_mm_cm.spv \
	vulkan/bcq_dense_q6r_f32.spv \
	vulkan/bcq_dense_q6r_f32_w64.spv \
	vulkan/bcq_dense_q8r.spv \
	vulkan/bcq_dense_q8r_f32.spv \
	vulkan/bcq_dense_q8r_f32_w64.spv \
	vulkan/bcq_dense_q8r_f32_w64_m2.spv \
	vulkan/bcq_dense_q8r_f32_w64_m4.spv \
	vulkan/bcq_dense_q8r_f32_m2.spv \
	vulkan/bcq_dense_q8r_f32_m4.spv \
	vulkan/bcq_dense_q8r_f32_m8.spv \
	vulkan/bcq_dense_q8r_f32_m16.spv \
	vulkan/bcq_dense_q8r_mm.spv \
	vulkan/bcq_dense_q8r_mm_cm.spv \
	vulkan/bcq_dense_q8r_perm_m1.spv \
	vulkan/bcq_dense_q8r_perm_act_m1.spv \
	vulkan/bcq_dense_q8r_perm_m2.spv \
	vulkan/bcq_dense_q8r_perm_m4.spv \
	vulkan/bcq_dense_q8r_perm_m8.spv \
	vulkan/bcq_dense_q8r_perm_mm.spv \
	vulkan/bcq_hc_down_lo.spv \
	vulkan/bcq_hc_down_lo_m2.spv \
	vulkan/bcq_hc_down_lo_m4.spv \
	vulkan/bcq_hc_up_mean.spv \
	vulkan/bcq_hc_up_mean_m2.spv \
	vulkan/bcq_hc_up_mean_m4.spv \
	vulkan/bcq_dense_f16_f32.spv \
	vulkan/bcq_dense_f16_f32_m2.spv \
	vulkan/bcq_dense_f16_f32_m4.spv \
	vulkan/bcq_dense_f16_f32_m8.spv \
	vulkan/bcq_dense_f16_f32_m16.spv \
	vulkan/bcq_fh_topp.spv \
	vulkan/bcq_fh_lmhead.spv \
	vulkan/bcq_fh_top2.spv \
	vulkan/bcq_fh_topk.spv \
	vulkan/qwen4_mtp_add.spv \
	vulkan/bcq_moe_gate_up.spv \
	vulkan/bcq_moe_dedup.spv \
	vulkan/router_topk_dedup.spv \
	vulkan/bcq_moe_gate_up_dedup.spv \
	vulkan/bcq_moe_gate_up_dedup_u8.spv \
	vulkan/bcq_moe_down_dedup.spv \
	vulkan/bcq_moe_down_dedup_u8.spv \
	vulkan/bcq_moe_down.spv \
	vulkan/bcq_moe_down_tail.spv \
	vulkan/bcq_moe_down_slot.spv \
	vulkan/bcq_ink_moe_gate_up.spv \
	vulkan/bcq_ink_moe_down.spv \
	vulkan/bcq_ink_moe_down_slot.spv \
	vulkan/bcq_ink_moe_gate_up_grp.spv \
	vulkan/bcq_ink_moe_down_grp.spv \
	vulkan/bcq_ink_moe_reduce_conv.spv \
	vulkan/bcq_moe_tiles.spv \
	vulkan/bcq_moe_gate_up_grp.spv \
	vulkan/bcq_moe_gate_up_grp_cm.spv \
	vulkan/bcq_moe_down_grp.spv \
	vulkan/bcq_moe_down_grp_cm.spv \
	vulkan/bcq_moe_reduce.spv \
	vulkan/bcq_moe_reduce_tail.spv \
	vulkan/bcq_moe_gate_up_v4.spv \
	vulkan/bcq_moe_gate_up_dedup_v4.spv \
	vulkan/bcq_moe_gate_up_grp_v4.spv \
	vulkan/bcq_moe_gate_up_grp_cm_v4.spv \
	vulkan/bcq_moe_down_slot_v4.spv \
	vulkan/bcq_moe_down_dedup_v4.spv \
	vulkan/bcq_moe_down_grp_v4.spv \
	vulkan/bcq_moe_down_grp_cm_v4.spv \
	vulkan/delta_qk_hf.spv \
	vulkan/delta_qkv_hf.spv

# BCQ (BC-250-native XCOAL weight format) kernels (all require wave32).
vulkan/delta_qk_hf.spv: vulkan/delta_qk.comp
	$(GLSLC) -O -DP36_GROUP_INTERLEAVED -o $@ $<

vulkan/delta_qkv_hf.spv: vulkan/delta_qkv.comp
	$(GLSLC) -O -DP36_GROUP_INTERLEAVED -o $@ $<

vulkan/bcq_moe_gate_up_dedup_u8.spv: vulkan/bcq_moe_gate_up_dedup.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DU8_SC -o $@ $<

vulkan/bcq_moe_down_dedup_u8.spv: vulkan/bcq_moe_down_dedup.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DU8_SC -o $@ $<

# BCQ v4 (format_version 2) builds of the expert shaders. The v3 builds do not define SPINOR.
vulkan/bcq_moe_gate_up_v4.spv: vulkan/bcq_moe_gate_up.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DSPINOR -o $@ $<

vulkan/bcq_moe_gate_up_dedup_v4.spv: vulkan/bcq_moe_gate_up_dedup.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DSPINOR -DU8_SC -o $@ $<

vulkan/bcq_moe_gate_up_grp_v4.spv: vulkan/bcq_moe_gate_up_grp.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DSPINOR -o $@ $<

vulkan/bcq_moe_gate_up_grp_cm_v4.spv: vulkan/bcq_moe_gate_up_grp_cm.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DSPINOR -o $@ $<

vulkan/bcq_moe_down_slot_v4.spv: vulkan/bcq_moe_down.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DSPINOR -DSLOT_SPLIT -o $@ $<

vulkan/bcq_moe_down_dedup_v4.spv: vulkan/bcq_moe_down_dedup.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DSPINOR -DU8_SC -o $@ $<

vulkan/bcq_moe_down_grp_v4.spv: vulkan/bcq_moe_down_grp.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DSPINOR -o $@ $<

vulkan/bcq_moe_down_grp_cm_v4.spv: vulkan/bcq_moe_down_grp_cm.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DSPINOR -o $@ $<

vulkan/bcq_moe_gate_up.spv vulkan/bcq_moe_down.spv vulkan/bcq_moe_down_tail.spv vulkan/bcq_moe_down_slot.spv \
vulkan/bcq_moe_gate_up_dedup.spv vulkan/bcq_moe_gate_up_dedup_u8.spv vulkan/bcq_moe_down_dedup.spv vulkan/bcq_moe_down_dedup_u8.spv \
vulkan/bcq_moe_gate_up_grp.spv vulkan/bcq_moe_gate_up_grp_cm.spv vulkan/bcq_moe_down_grp.spv vulkan/bcq_moe_down_grp_cm.spv \
vulkan/bcq_moe_gate_up_v4.spv vulkan/bcq_moe_gate_up_dedup_v4.spv vulkan/bcq_moe_gate_up_grp_v4.spv vulkan/bcq_moe_gate_up_grp_cm_v4.spv \
vulkan/bcq_moe_down_slot_v4.spv vulkan/bcq_moe_down_dedup_v4.spv vulkan/bcq_moe_down_grp_v4.spv vulkan/bcq_moe_down_grp_cm_v4.spv: vulkan/bcq_pv.glsl

# Plain shaders "--target-env=vulkan1.3 -O", one static pattern rule (flag order kept).
SPV_VK13 := \
	vulkan/bcq_wht32.spv \
	vulkan/bcq_dense_q6r_mm.spv \
	vulkan/bcq_dense_q6r_mm_cm.spv \
	vulkan/bcq_dense_q8r_mm.spv \
	vulkan/bcq_dense_q8r_mm_cm.spv \
	vulkan/bcq_fh_topp.spv \
	vulkan/bcq_fh_lmhead.spv \
	vulkan/bcq_fh_top2.spv \
	vulkan/bcq_fh_topk.spv \
	vulkan/qwen4_mtp_add.spv \
	vulkan/bcq_moe_gate_up.spv \
	vulkan/bcq_moe_dedup.spv \
	vulkan/router_topk_dedup.spv \
	vulkan/bcq_moe_gate_up_dedup.spv \
	vulkan/bcq_moe_down_dedup.spv \
	vulkan/bcq_moe_down.spv \
	vulkan/bcq_ink_moe_gate_up.spv \
	vulkan/bcq_ink_moe_down.spv \
	vulkan/bcq_ink_moe_gate_up_grp.spv \
	vulkan/bcq_ink_moe_down_grp.spv \
	vulkan/bcq_ink_moe_reduce_conv.spv \
	vulkan/bcq_moe_tiles.spv \
	vulkan/bcq_moe_gate_up_grp.spv \
	vulkan/bcq_moe_gate_up_grp_cm.spv \
	vulkan/bcq_moe_down_grp.spv \
	vulkan/bcq_moe_down_grp_cm.spv \
	vulkan/bcq_moe_reduce.spv \
	vulkan/qwen4_hc_norm.spv \
	vulkan/qwen4_hc_lo.spv \
	vulkan/qwen4_hc_mean.spv \
	vulkan/qwen4_hc_combine.spv \
	vulkan/qwen4_hc_combine_norm.spv \
	vulkan/qwen4_sigmoid_mul.spv \
	vulkan/qwen4_ple_gate.spv \
	vulkan/qwen4_ple_conv.spv \
	vulkan/qsa_pool_qrope.spv \
	vulkan/qsa_topk.spv \
	vulkan/qsa_attn_sparse.spv \
	vulkan/inkling2_mix.spv \
	vulkan/vision_attention_hd64.spv \
	vulkan/vision_attention_hd72.spv \
	vulkan/vision_ops.spv \
	vulkan/inkling2_post_attn_mix.spv \
	vulkan/inkling2_qkv_rel_q4k_decode.spv \
	vulkan/inkling2_qkv_rel_q6k_decode.spv \
	vulkan/inkling2_wo_q4k_decode.spv \
	vulkan/inkling2_f32_gemm.spv \
	vulkan/inkling2_control_prep.spv \
	vulkan/inkling2_control_prep_down.spv \
	vulkan/inkling2_control_gate.spv \
	vulkan/inkling2_f32_to_f16.spv \
	vulkan/inkling2_conv.spv \
	vulkan/inkling2_conv_kv_store.spv \
	vulkan/inkling2_harmonic_copy_kv.spv \
	vulkan/inkling2_harmonic_shift_conv.spv \
	vulkan/inkling2_clip_norm.spv \
	vulkan/inkling2_rms_norm_q8k.spv \
	vulkan/inkling2_router_topk.spv \
	vulkan/inkling2_moe_reduce.spv \
	vulkan/inkling2_softcap.spv \
	vulkan/inkling2_attn_decode.spv \
	vulkan/inkling2_attn_combine.spv \
	vulkan/inkling2_attn_prefill.spv \
	vulkan/inkling2_moe_down_reduce_conv.spv

$(SPV_VK13): vulkan/%.spv: vulkan/%.comp
	$(GLSLC) --target-env=vulkan1.3 -O -o $@ $<

vulkan/bcq_dense_pv3.spv: vulkan/bcq_dense.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=4 -DBM=1 -o $@ $<

vulkan/bcq_dense_pv3_m8.spv: vulkan/bcq_dense.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=4 -DBM=8 -o $@ $<

vulkan/bcq_dense_pv3_m16.spv: vulkan/bcq_dense.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=4 -DBM=16 -o $@ $<

vulkan/bcq_dense_pv3_mm.spv: vulkan/bcq_dense_pv3_mm.comp
	$(GLSLC) --target-env=vulkan1.3 -O -o $@ $<

vulkan/bcq_dense_nf4b_mm.spv: vulkan/bcq_dense_nf4b_mm.comp
	$(GLSLC) --target-env=vulkan1.3 -O -o $@ $<

vulkan/bcq_mg_qk_norm_rope_kv.spv: vulkan/bcq_mg_qk_norm_rope_kv.comp
	$(GLSLC) --target-env=vulkan1.3 -O -o $@ $<

vulkan/bcq_mg_attn.spv: vulkan/bcq_mg_attn.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DMG_SPLIT_K=0 -o $@ $<

vulkan/bcq_mg_attn_split.spv: vulkan/bcq_mg_attn.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DMG_SPLIT_K=1 -o $@ $<

vulkan/bcq_mg_attn_combine.spv: vulkan/bcq_mg_attn_combine.comp
	$(GLSLC) --target-env=vulkan1.3 -O -o $@ $<

vulkan/bcq_rms_norm.spv: vulkan/bcq_rms_norm.comp
	$(GLSLC) --target-env=vulkan1.3 -O -o $@ $<

vulkan/bcq_mg_post_add_pre_norm.spv: vulkan/bcq_mg_post_add_pre_norm.comp
	$(GLSLC) --target-env=vulkan1.3 -O -o $@ $<

vulkan/bcq_mg_logit_post.spv: vulkan/bcq_mg_logit_post.comp
	$(GLSLC) --target-env=vulkan1.3 -O -o $@ $<

vulkan/bcq_dense_nf4b.spv: vulkan/bcq_dense.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=6 -DBM=1 -o $@ $<

vulkan/bcq_dense_nf4b_m8.spv: vulkan/bcq_dense.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=6 -DBM=8 -o $@ $<

vulkan/bcq_dense_nf4b_m16.spv: vulkan/bcq_dense.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=6 -DBM=16 -o $@ $<

vulkan/bcq_dense_nf4b_perm.spv: vulkan/bcq_dense.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=6 -DBM=1 -DOUT_PERM -o $@ $<

vulkan/bcq_dense_nf4b_perm_m8.spv: vulkan/bcq_dense.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=6 -DBM=8 -DOUT_PERM -o $@ $<

vulkan/bcq_dense_nf4b_perm_m16.spv: vulkan/bcq_dense.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=6 -DBM=16 -DOUT_PERM -o $@ $<

vulkan/bcq_dense_q6r.spv: vulkan/bcq_dense.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=7 -DBM=1 -o $@ $<

vulkan/bcq_dense_q6r_m2.spv: vulkan/bcq_dense.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=7 -DBM=2 -o $@ $<

vulkan/bcq_dense_q6r_m4.spv: vulkan/bcq_dense.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=7 -DBM=4 -o $@ $<

vulkan/bcq_dense_q6r_m8.spv: vulkan/bcq_dense.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=7 -DBM=8 -o $@ $<

vulkan/bcq_dense_q6r_m16.spv: vulkan/bcq_dense.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=7 -DBM=16 -o $@ $<

vulkan/bcq_dense_q6r_f32.spv: vulkan/bcq_dense_q6r_f32.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DWG_SIZE=256 -o $@ $<

vulkan/bcq_dense_q6r_f32_w64.spv: vulkan/bcq_dense_q6r_f32.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DWG_SIZE=64 -o $@ $<

vulkan/bcq_dense_q8r_perm_mm.spv: vulkan/bcq_dense_q8r_mm.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DOUT_PERM -o $@ $<

vulkan/bcq_hc_down_lo.spv: vulkan/bcq_q8r_1row.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DHC_LO -DBM=1 -o $@ $<

vulkan/bcq_hc_down_lo_m2.spv: vulkan/bcq_q8r_1row.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DHC_LO -DBM=2 -DRN=2 -o $@ $<

vulkan/bcq_hc_down_lo_m4.spv: vulkan/bcq_q8r_1row.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DHC_LO -DBM=4 -DRN=4 -o $@ $<

vulkan/bcq_hc_up_mean.spv: vulkan/bcq_hc_up_mean.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DBM=1 -o $@ $<

vulkan/bcq_hc_up_mean_m2.spv: vulkan/bcq_hc_up_mean.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DBM=2 -o $@ $<

vulkan/bcq_hc_up_mean_m4.spv: vulkan/bcq_hc_up_mean.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DBM=4 -o $@ $<

vulkan/bcq_dense_q8r.spv: vulkan/bcq_dense.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=8 -DBM=1 -o $@ $<

vulkan/bcq_dense_q8r_f32.spv: vulkan/bcq_dense_f32in.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=8 -DBM=1 -o $@ $<

vulkan/bcq_dense_q8r_f32_w64.spv: vulkan/bcq_q8r_1row.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DBM=1 -o $@ $<

vulkan/bcq_dense_q8r_f32_w64_m2.spv: vulkan/bcq_q8r_1row.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DBM=2 -DRN=2 -o $@ $<

vulkan/bcq_dense_q8r_f32_w64_m4.spv: vulkan/bcq_q8r_1row.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DBM=4 -DRN=4 -o $@ $<

vulkan/bcq_dense_q8r_f32_m2.spv: vulkan/bcq_dense_f32in.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=8 -DBM=2 -DRN=2 -o $@ $<

vulkan/bcq_dense_q8r_f32_m4.spv: vulkan/bcq_dense_f32in.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=8 -DBM=4 -DRN=4 -o $@ $<

vulkan/bcq_dense_q8r_f32_m8.spv: vulkan/bcq_dense_f32in.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=8 -DBM=8 -o $@ $<

vulkan/bcq_dense_q8r_f32_m16.spv: vulkan/bcq_dense_f32in.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=8 -DBM=16 -o $@ $<

vulkan/bcq_dense_q8r_perm_m1.spv: vulkan/bcq_dense_f32in.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=8 -DBM=1 -DOUT_PERM -o $@ $<

vulkan/bcq_dense_q8r_perm_act_m1.spv: vulkan/bcq_dense_f32in.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=8 -DBM=1 -DOUT_PERM -DACT_ROWS -o $@ $<

vulkan/bcq_dense_q8r_perm_m2.spv: vulkan/bcq_dense_f32in.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=8 -DBM=2 -DRN=2 -DOUT_PERM -o $@ $<

vulkan/bcq_dense_q8r_perm_m4.spv: vulkan/bcq_dense_f32in.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=8 -DBM=4 -DRN=4 -DOUT_PERM -o $@ $<

vulkan/bcq_dense_q8r_perm_m8.spv: vulkan/bcq_dense_f32in.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=8 -DBM=8 -DOUT_PERM -o $@ $<

vulkan/bcq_dense_f16_f32.spv: vulkan/bcq_dense_f32in.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=16 -DBM=1 -o $@ $<

vulkan/bcq_dense_f16_f32_m2.spv: vulkan/bcq_dense_f32in.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=16 -DBM=2 -o $@ $<

vulkan/bcq_dense_f16_f32_m4.spv: vulkan/bcq_dense_f32in.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=16 -DBM=4 -o $@ $<

vulkan/bcq_dense_f16_f32_m8.spv: vulkan/bcq_dense_f32in.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=16 -DBM=8 -o $@ $<

vulkan/bcq_dense_f16_f32_m16.spv: vulkan/bcq_dense_f32in.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DCODEC=16 -DBM=16 -o $@ $<

vulkan/bcq_moe_down_tail.spv: vulkan/bcq_moe_down.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DWITH_TAIL -o $@ $<

vulkan/bcq_moe_down_slot.spv: vulkan/bcq_moe_down.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DSLOT_SPLIT -o $@ $<

vulkan/bcq_ink_moe_down_slot.spv: vulkan/bcq_ink_moe_down.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DSLOT_SPLIT -o $@ $<

vulkan/bcq_moe_reduce_tail.spv: vulkan/bcq_moe_reduce.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DWITH_TAIL -o $@ $<

# Qwen4 (qwen4exp) kernels; the *_sigmoid gates are the GatedDeltaNet output gate variant.
vulkan/qsa_score_m1.spv: vulkan/qsa_score.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DBM=1 -o $@ $<

vulkan/qsa_score_m8.spv: vulkan/qsa_score.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DBM=8 -o $@ $<

vulkan/qsa_attn_pf_gqa8.spv: vulkan/qsa_attn_pf_gqa8.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DQSA_SPLIT_K=0 -o $@ $<

vulkan/qsa_attn_dec_gqa8.spv: vulkan/qsa_attn_pf_gqa8.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DQSA_SPLIT_K=1 -o $@ $<

# SealKV (-ctk sealkv4|sealkv2): attention over the sealed cache, row store, block seal.
vulkan/qsa_attn_pf_gqa8_seal.spv: vulkan/qsa_attn_pf_gqa8.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DQSA_SPLIT_K=0 -DQSA_SEALKV=1 -o $@ $<

vulkan/qsa_attn_dec_gqa8_seal.spv: vulkan/qsa_attn_pf_gqa8.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DQSA_SPLIT_K=1 -DQSA_SEALKV=1 -o $@ $<

vulkan/qsa_attn_pf_gqa8_paged.spv: vulkan/qsa_attn_pf_gqa8.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DQSA_SPLIT_K=0 -DQSA_PAGED=1 -o $@ $<

vulkan/qsa_attn_dec_gqa8_paged.spv: vulkan/qsa_attn_pf_gqa8.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DQSA_SPLIT_K=1 -DQSA_PAGED=1 -o $@ $<

vulkan/sealkv_store.spv: vulkan/sealkv_store.comp
	$(GLSLC) --target-env=vulkan1.3 -O -o $@ $<

vulkan/sealkv_seal4.spv: vulkan/sealkv_seal.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DSEAL_BITS=4 -o $@ $<

vulkan/sealkv_seal2.spv: vulkan/sealkv_seal.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DSEAL_BITS=2 -o $@ $<

vulkan/recur_norm_gate_sigmoid.spv: vulkan/recur_norm_gate.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_GATE_SIGMOID -o $@ $<

vulkan/recur_norm_gate_q8_k_sigmoid.spv: vulkan/recur_norm_gate_q8_k.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_GATE_SIGMOID -o $@ $<

# f32-accumulate builds, selected at run time by P36_VK_ACC_<KERNEL>=f32 (see
# p36_vk_acc in src/vulkan/vk_02_use_attn_qtile2.inc). Each default build X
# of a packed-f16 GEMM gets vulkan/X_f32acc.spv: same source, same flags,
# plus -DP36_ACC_F32 (vulkan/p36_acc.glsl). The default .spv do not change.
# p36_acc_rule: <spv stem>,<source stem>,<target env>,<defines>,<extra deps>
define p36_acc_rule
vulkan/$(1)_f32acc.spv: vulkan/$(2).comp vulkan/p36_acc.glsl $(5)
	$$(GLSLC) -O --target-env=$(3) $(4) -DP36_ACC_F32 -o $$@ $$<
P36_ACC_SPV += vulkan/$(1)_f32acc.spv
endef
# MoE GEMMs: <suffix>:<define> per type ("." = no suffix, "-" = no define),
# each with its _t16 twin (-DP36_SLOT_TILE=16u).
p36_acc_sfx = $(patsubst .,,$(word 1,$(subst :, ,$(1))))
p36_acc_def = $(patsubst -D-,,-D$(word 2,$(subst :, ,$(1))))
p36_acc_moe = $(foreach e,$(3),\
    $(eval $(call p36_acc_rule,$(1)$(call p36_acc_sfx,$(e)),$(2),vulkan1.1,$(call p36_acc_def,$(e)),))\
    $(eval $(call p36_acc_rule,$(1)$(call p36_acc_sfx,$(e))_t16,$(2),vulkan1.1,$(call p36_acc_def,$(e)) -DP36_SLOT_TILE=16u,)))
P36_ACC_SPV :=
$(call p36_acc_moe,moe_gate_up_gemm,moe_gate_up_gemm,.:- _iq2s:P36_MOE_IQ2S _iq3xxs:P36_MOE_IQ3XXS \
    _iq3s:P36_MOE_IQ3S _q3k:P36_MOE_Q3K _iq2s_iq2xxs:P36_MOE_MIX_IQ2S_IQ2XXS \
    _iq1s:P36_MOE_IQ1S _iq2xs:P36_MOE_IQ2XS _q2k:P36_MOE_Q2K _q4k:P36_MOE_Q4K _q5k:P36_MOE_Q5K \
    _q6k:P36_MOE_Q6K _q80:P36_MOE_Q80 _iq4xs:P36_MOE_IQ4XS _iq4nl:P36_MOE_IQ4NL)
$(call p36_acc_moe,moe_down_gemm,moe_down_gemm,.:- _iq2s:P36_MOE_IQ2S _iq3s:P36_MOE_IQ3S \
    _iq3xxs:P36_MOE_IQ3XXS _q3k:P36_MOE_Q3K \
    _iq1s:P36_MOE_IQ1S _iq2xs:P36_MOE_IQ2XS _q4k:P36_MOE_Q4K _q5k:P36_MOE_Q5K \
    _q6k:P36_MOE_Q6K _q80:P36_MOE_Q80 _iq4xs:P36_MOE_IQ4XS _iq4nl:P36_MOE_IQ4NL)
$(eval $(call p36_acc_rule,dense_q6k_mmq,dense_q6k_mmq,vulkan1.1,,))
$(eval $(call p36_acc_rule,matmul_q8_0_mm_f16,matmul_q8_0_mm_f16,vulkan1.1,,))
$(eval $(call p36_acc_rule,dense_kquant_mmq,dense_kquant_mmq,vulkan1.1,,))
$(eval $(call p36_acc_rule,dense_iq3_xxs_mmq,dense_iq3_xxs_mmq,vulkan1.1,,))
$(eval $(call p36_acc_rule,dense_iq3_xxs_mmq_pair,dense_iq3_xxs_mmq_pair,vulkan1.1,,))
$(eval $(call p36_acc_rule,dense_iq3_s_mmq,dense_iq3_s_mmq,vulkan1.1,,src/p36_iq3s_grid_values.inc))
$(eval $(call p36_acc_rule,dense_iq3_s_bm64_mmq,dense_iq3_s_mmq,vulkan1.1,-DP36_BM=64,src/p36_iq3s_grid_values.inc))
$(eval $(call p36_acc_rule,dense_iq3_s_mmq_r4,dense_iq3_s_mmq,vulkan1.1,-DP36_BM=4 -DP36_BK=64,src/p36_iq3s_grid_values.inc))
$(eval $(call p36_acc_rule,dense_iq4_xs_mmq,dense_iq4_xs_mmq,vulkan1.1,,))
$(eval $(call p36_acc_rule,dense_extra_mmq,dense_extra_mmq,vulkan1.1,,))
$(eval $(call p36_acc_rule,dense_extra_mmq_q2_0,dense_extra_mmq,vulkan1.1,-DP36_Q2_0_ONLY=1,))
$(eval $(call p36_acc_rule,dense_extra_mmq_pq2_0,dense_extra_mmq,vulkan1.1,-DP36_Q2_0_ONLY=1 -DP36_PQ2_0=1,))
$(eval $(call p36_acc_rule,dense_extra_mmq_iq2s,dense_extra_mmq,vulkan1.1,-DP36_IQ2S_ONLY=1,))
$(eval $(call p36_acc_rule,matmul_q8_0_mm_f16_out32,matmul_q8_0_mm_f16_out32,vulkan1.1,,))
$(eval $(call p36_acc_rule,inkling2_f32_gemm,inkling2_f32_gemm,vulkan1.3,,))
$(eval $(call p36_acc_rule,inkling2_control_gate,inkling2_control_gate,vulkan1.3,,))
VULKAN_SHADERS += $(P36_ACC_SPV)

# card #274: tiled flash vision attention, head_dim 72. K/V in LDS as f32 (default) or f16 (P36_VIS_ATTN_F32=0).
# The same source builds head_dim 64 with -DHD=64 (not wired yet).
vulkan/vision_attention_tiled_hd72.spv: vulkan/vision_attention_tiled.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DHD=72 -o $@ $<

vulkan/vision_attention_tiled_hd72_f32.spv: vulkan/vision_attention_tiled.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DHD=72 -DKV_F32=1 -o $@ $<

vulkan/inkling2_wo_q4k_decode_n%.spv: vulkan/inkling2_wo_q4k_decode.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_NTOK=$* -o $@ $<

vulkan/inkling2_qkv_rel_q4k_decode_n%.spv: vulkan/inkling2_qkv_rel_q4k_decode.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_NTOK=$* -o $@ $<

vulkan/matmul_q8_0_f32b_pair_n%.spv: vulkan/matmul_q8_0_f32b_pair.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_NTOK=$* -o $@ $<

vulkan/inkling2_f32_gemm_exact.spv: vulkan/inkling2_f32_gemm.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_F32_EXACT -o $@ $<

vulkan/inkling2_control_prep_down_n%.spv: vulkan/inkling2_control_prep_down.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_NTOK=$* -o $@ $<

vulkan/inkling2_control_gate_decode.spv: vulkan/inkling2_control_gate.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_DECODE -o $@ $<

vulkan/inkling2_control_gate_decode_n%.spv: vulkan/inkling2_control_gate.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_DECODE -DP36_NTOK=$* -o $@ $<

# Int8 KV cache (32-value f16 scales); P36_INK_KV_F16=1 selects the F16 variant.
vulkan/inkling2_conv_kv_store_q8.spv: vulkan/inkling2_conv_kv_store.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DKV_Q8 -o $@ $<

vulkan/inkling2_conv_kv_store_q4.spv: vulkan/inkling2_conv_kv_store.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DKV_Q4 -o $@ $<

vulkan/inkling2_clip_norm_batch.spv: vulkan/inkling2_clip_norm.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_BATCH -o $@ $<

vulkan/inkling2_moe_down_reduce_conv_batch.spv: vulkan/inkling2_moe_down_reduce_conv.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_BATCH -o $@ $<



# Int8 KV cache (32-value f16 scales); P36_INK_KV_F16=1 selects the F16 variant.
vulkan/inkling2_attn_decode_q8.spv: vulkan/inkling2_attn_decode.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DKV_Q8 -o $@ $<

vulkan/inkling2_attn_decode_q4.spv: vulkan/inkling2_attn_decode.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DKV_Q4 -o $@ $<

vulkan/inkling2_attn_decode_batch.spv: vulkan/inkling2_attn_decode.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_BATCH -o $@ $<

vulkan/inkling2_attn_decode_q8_batch.spv: vulkan/inkling2_attn_decode.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DKV_Q8 -DP36_BATCH -o $@ $<

vulkan/inkling2_attn_decode_q4_batch.spv: vulkan/inkling2_attn_decode.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DKV_Q4 -DP36_BATCH -o $@ $<

vulkan/inkling2_attn_combine_batch.spv: vulkan/inkling2_attn_combine.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_BATCH -o $@ $<

# Int8 KV cache (32-value f16 scales); P36_INK_KV_F16=1 selects the F16 variant.
vulkan/inkling2_attn_prefill_q8.spv: vulkan/inkling2_attn_prefill.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DKV_Q8 -o $@ $<

vulkan/inkling2_attn_prefill_q4.spv: vulkan/inkling2_attn_prefill.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DKV_Q4 -o $@ $<

vulkan/inkling2_moe_down_decode_q2_0.spv: vulkan/inkling2_moe_down_decode.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_MOE_Q2_0 -o $@ $<

vulkan/inkling2_moe_down_gemm_q2_0.spv: vulkan/inkling2_moe_down_gemm.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_MOE_Q2_0 -o $@ $<

vulkan/inkling2_moe_gate_up_decode_iq1s.spv: vulkan/inkling2_moe_gate_up_decode.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_MOE_IQ1S -o $@ $<

vulkan/inkling2_moe_gate_up_gemm_iq1s.spv: vulkan/inkling2_moe_gate_up_gemm.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_MOE_IQ1S -o $@ $<

vulkan/inkling2_moe_down_decode_iq4nl.spv: vulkan/inkling2_moe_down_decode.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_MOE_IQ4NL -o $@ $<

# IQ4_NL down experts in the split/step-major layout (re-laid out at upload by default; P36_INK_DOWN_SPLIT=0 disables).
vulkan/inkling2_moe_down_decode_iq4nl_split.spv: vulkan/inkling2_moe_down_decode.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_MOE_IQ4NL -DP36_DOWN_SPLIT -o $@ $<

vulkan/inkling2_moe_down_decode_q5_0.spv: vulkan/inkling2_moe_down_decode.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_MOE_Q5_0 -o $@ $<

vulkan/inkling2_moe_down_decode_nvfp4.spv: vulkan/inkling2_moe_down_decode.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_MOE_NVFP4 -o $@ $<

vulkan/inkling2_moe_down_gemm_iq4nl.spv: vulkan/inkling2_moe_down_gemm.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_MOE_IQ4NL -o $@ $<

vulkan/inkling2_moe_down_gemm_iq4nl_split.spv: vulkan/inkling2_moe_down_gemm.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_MOE_IQ4NL -DP36_DOWN_SPLIT -o $@ $<

vulkan/inkling2_moe_down_gemm_q5_0.spv: vulkan/inkling2_moe_down_gemm.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_MOE_Q5_0 -o $@ $<

vulkan/inkling2_moe_down_gemm_nvfp4.spv: vulkan/inkling2_moe_down_gemm.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_MOE_NVFP4 -o $@ $<

vulkan/inkling2_moe_gate_up_decode_iq2xxs.spv: vulkan/inkling2_moe_gate_up_decode.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_MOE_IQ2XXS -o $@ $<

vulkan/inkling2_moe_gate_up_decode_iq2xs.spv: vulkan/inkling2_moe_gate_up_decode.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_MOE_IQ2XS -o $@ $<

vulkan/inkling2_moe_gate_up_decode_iq2s.spv: vulkan/inkling2_moe_gate_up_decode.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_MOE_IQ2S -o $@ $<

# step-major gate_up layout (re-laid out at upload; P36_INK_GU_STEPMAJOR=0 disables)
vulkan/inkling2_moe_gate_up_decode_iq3xxs_sm.spv: vulkan/inkling2_moe_gate_up_decode.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_MOE_IQ3XXS -DP36_GU_STEPMAJOR -o $@ $<

vulkan/inkling2_moe_gate_up_decode_iq3xxs.spv: vulkan/inkling2_moe_gate_up_decode.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_MOE_IQ3XXS -o $@ $<

vulkan/inkling2_moe_gate_up_decode_iq3s.spv: vulkan/inkling2_moe_gate_up_decode.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_MOE_IQ3S -o $@ $<

# step-major gate_up layout (re-laid out at upload; P36_INK_GU_STEPMAJOR=0 disables)
vulkan/inkling2_moe_gate_up_decode_q4k_sm.spv: vulkan/inkling2_moe_gate_up_decode.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_MOE_Q4K -DP36_GU_STEPMAJOR -o $@ $<

vulkan/inkling2_moe_gate_up_decode_q4k.spv: vulkan/inkling2_moe_gate_up_decode.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_MOE_Q4K -o $@ $<

vulkan/inkling2_moe_gate_up_gemm_iq2xxs.spv: vulkan/inkling2_moe_gate_up_gemm.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_MOE_IQ2XXS -o $@ $<

vulkan/inkling2_moe_gate_up_gemm_iq2xs.spv: vulkan/inkling2_moe_gate_up_gemm.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_MOE_IQ2XS -o $@ $<

vulkan/inkling2_moe_gate_up_gemm_iq2s.spv: vulkan/inkling2_moe_gate_up_gemm.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_MOE_IQ2S -o $@ $<

# step-major gate_up layout (re-laid out at upload; P36_INK_GU_STEPMAJOR=0 disables)
vulkan/inkling2_moe_gate_up_gemm_iq3xxs_sm.spv: vulkan/inkling2_moe_gate_up_gemm.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_MOE_IQ3XXS -DP36_GU_STEPMAJOR -o $@ $<

vulkan/inkling2_moe_gate_up_gemm_iq3xxs.spv: vulkan/inkling2_moe_gate_up_gemm.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_MOE_IQ3XXS -o $@ $<

vulkan/inkling2_moe_gate_up_gemm_iq3s.spv: vulkan/inkling2_moe_gate_up_gemm.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_MOE_IQ3S -o $@ $<

# step-major gate_up layout (re-laid out at upload; P36_INK_GU_STEPMAJOR=0 disables)
vulkan/inkling2_moe_gate_up_gemm_q4k_sm.spv: vulkan/inkling2_moe_gate_up_gemm.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_MOE_Q4K -DP36_GU_STEPMAJOR -o $@ $<

# Temporary A/B gate P36_VK_UPSTREAM_VERIFY: exact-token-count MTP verify shared-FFN kernels (2..8 rows per
# dispatch, same per-row math as shared_gate_up_decode / shared_down_tail_decode).
vulkan/shared_gate_up_verify.spv: vulkan/shared_ffn_verify.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_GATE_UP=1 -o $@ $<

vulkan/shared_down_verify.spv: vulkan/shared_ffn_verify.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/inkling2_moe_gate_up_gemm_q4k.spv: vulkan/inkling2_moe_gate_up_gemm.comp
	$(GLSLC) --target-env=vulkan1.3 -O -DP36_MOE_Q4K -o $@ $<

# Plain shaders "-O --target-env=vulkan1.1", one static pattern rule (flag order kept).
SPV_VK11 := \
	vulkan/moe_matvec_fast.spv \
	vulkan/embed_row.spv \
	vulkan/top2.spv \
	vulkan/argmax_rows.spv \
	vulkan/logits_penalize_rows.spv \
	vulkan/spec_logits_pack.spv \
	vulkan/topk8.spv \
	vulkan/topk64.spv \
	vulkan/logits_minp_pack.spv \
	vulkan/recur_norm_gate.spv \
	vulkan/recur_norm_gate_q8_k.spv \
	vulkan/swiglu_q8_k.spv \
	vulkan/dense_iq3_xxs_decode.spv \
	vulkan/dense_iq3_xxs_decode_nx.spv \
	vulkan/dense_iq3_xxs_mmq.spv \
	vulkan/dense_iq3_xxs_mmq_pair.spv \
	vulkan/dense_iq4_xs.spv \
	vulkan/dense_iq4_xs_mmq.spv \
	vulkan/dense_iq1_m.spv \
	vulkan/dense_extra_decode.spv \
	vulkan/dense_extra_decode_ptq1_0.spv \
	vulkan/dense_extra_decode_ptq1_0_nx.spv \
	vulkan/dense_extra_decode_iq2s_pair.spv \
	vulkan/dense_extra_mmq_ptq1_0.spv \
	vulkan/dense_extra_mmq.spv \
	vulkan/predequant_b16.spv \
	vulkan/dense_kquant_mmq.spv \
	vulkan/dense_q4k_mmq.spv \
	vulkan/dense_q5k_mmq.spv \
	vulkan/dense_q6k_mmq.spv \
	vulkan/dense_kquant_decode.spv \
	vulkan/matmul_q8_0_f32b.spv \
	vulkan/matmul_q8_0_f32b_pair.spv \
	vulkan/shared_gate_up_decode.spv \
	vulkan/shared_down_tail_decode.spv \
	vulkan/matmul_q8_0_mm.spv \
	vulkan/matmul_q8_0_mm_f16.spv \
	vulkan/matmul_q8_0_mm_f16_out32.spv \
	vulkan/matmul_q8_0_f32b_nx.spv \
	vulkan/moe_gate_up_f32b.spv \
	vulkan/moe_gate_up_decode.spv \
	vulkan/moe_down_q2k_f32b.spv \
	vulkan/moe_down_q2k_sum_decode.spv \
	vulkan/moe_gate_up_q4k_f32b.spv \
	vulkan/moe_down_q4k_sum_decode.spv \
	vulkan/moe_gate_up_gemm.spv \
	vulkan/moe_down_gemm.spv \
	vulkan/delta_net_cols.spv \
	vulkan/clover_router_topk.spv \
	vulkan/attn_decode_fused.spv \
	vulkan/attn_decode_split.spv \
	vulkan/attn_prefill_qtile.spv \
	vulkan/attn_prefill_qtile2.spv \
	vulkan/attn_prefill_qtile2_gqa6.spv \
	vulkan/hadamard_prepare.spv \
	vulkan/quantize_q8_k.spv \
	vulkan/router_topk.spv \
	vulkan/gdn_front.spv \
	vulkan/matmul_f32_fast.spv \
	vulkan/matmul_q8_0.spv \
	vulkan/matmul_q5k_mmq_fast.spv \
	vulkan/matmul_q6k_mmq_fast.spv \
	vulkan/matmul_q5k_mmq.spv \
	vulkan/matmul_q6k_mmq.spv \
	vulkan/rms_norm_rope_kv_qwen_quant.spv \
	vulkan/moe_down_route_reduce.spv \
	vulkan/matmul_q8_0_verify.spv

$(SPV_VK11): vulkan/%.spv: vulkan/%.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/dense_iq3_xxs_decode_r4.spv: vulkan/dense_iq3_xxs_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_ROWS=4 -DP36_BOUNDS=0 -o $@ $<

vulkan/dense_iq3_xxs_decode_nx2.spv: vulkan/dense_iq3_xxs_decode_nx.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_NX_FIXED=1 -o $@ $<

vulkan/dense_iq3_xxs_decode_nx3.spv: vulkan/dense_iq3_xxs_decode_nx.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_NX_FIXED=1 -DP36_NX_NTOK=3u -o $@ $<

vulkan/dense_iq3_xxs_decode_nx4.spv: vulkan/dense_iq3_xxs_decode_nx.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_NX_FIXED=1 -DP36_NX_NTOK=4u -o $@ $<

vulkan/dense_iq3_s_decode.spv: vulkan/dense_iq3_s_decode.comp src/p36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/dense_iq3_s_decode_full.spv: vulkan/dense_iq3_s_decode.comp src/p36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_BOUNDS=0 -o $@ $<

vulkan/dense_iq3_s_decode_r4.spv: vulkan/dense_iq3_s_decode.comp src/p36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_ROWS=4 -DP36_BOUNDS=0 -o $@ $<

vulkan/dense_iq3_s_decode_r1.spv: vulkan/dense_iq3_s_decode.comp src/p36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_ROWS=1 -DP36_BOUNDS=0 -o $@ $<

vulkan/dense_iq3_s_mmq.spv: vulkan/dense_iq3_s_mmq.comp src/p36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/dense_iq3_s_bm64_mmq.spv: vulkan/dense_iq3_s_mmq.comp src/p36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_BM=64 -o $@ $<

vulkan/dense_iq3_s_mmq_r4.spv: vulkan/dense_iq3_s_mmq.comp src/p36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_BM=4 -DP36_BK=64 -o $@ $<

vulkan/dense_iq4_xs_decode.spv: vulkan/dense_iq4_xs_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_BOUNDS=0 -o $@ $<

vulkan/dense_iq4_xs_rows.spv: vulkan/dense_iq4_xs_rows.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_TOK=4 -DP36_BOUNDS=0 -o $@ $<

vulkan/dense_iq4_xs_rows2.spv: vulkan/dense_iq4_xs_rows.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_TOK=2 -DP36_BOUNDS=0 -o $@ $<

vulkan/dense_iq4_xs_rows3.spv: vulkan/dense_iq4_xs_rows.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_TOK=3 -DP36_BOUNDS=0 -o $@ $<

vulkan/dense_extra_decode_q2_0.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q2_0_ONLY=1 -o $@ $<

vulkan/dense_extra_decode_pq2_0.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q2_0_ONLY=1 -DP36_PQ2_0=1 -o $@ $<

vulkan/dense_extra_small_q2_0.spv: vulkan/dense_extra_small_q2.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/dense_extra_small_pq2_0.spv: vulkan/dense_extra_small_q2.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_PQ2_0=1 -o $@ $<

vulkan/dense_extra_mmq_pq2_0.spv: vulkan/dense_extra_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q2_0_ONLY=1 -DP36_PQ2_0=1 -o $@ $<

vulkan/dense_extra_decode_iq2s.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_IQ2S_ONLY=1 -o $@ $<

vulkan/dense_extra_decode_iq2xxs.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_IQ2XXS_ONLY=1 -o $@ $<

vulkan/dense_extra_decode_iq2xs.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_IQ2XS_ONLY=1 -o $@ $<

vulkan/dense_extra_mmq_iq2s.spv: vulkan/dense_extra_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_IQ2S_ONLY=1 -o $@ $<

vulkan/dense_extra_mmq_q2_0.spv: vulkan/dense_extra_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q2_0_ONLY=1 -o $@ $<

# f16-activation one-token K-quant builds (P36_VK_DECODE_F16ACT=1): the same
# defines as each default decode build plus -DP36_F16_ACT=1. Binding 1 is a
# packed f16 copy of the f32 activation instead of its Q8_K quantization.
vulkan/dense_kquant_decode_f16act.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_F16_ACT=1 -o $@ $<

vulkan/dense_q4k_decode_f16act.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q4K_ONLY=1 -DP36_BOUNDS=0 -DP36_F16_ACT=1 -o $@ $<

vulkan/dense_q4k_decode_r1_f16act.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q4K_ONLY=1 -DP36_BOUNDS=0 -DP36_ROWS=1u -DP36_F16_ACT=1 -o $@ $<

vulkan/dense_q5k_decode_f16act.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q5K_ONLY=1 -DP36_BOUNDS=0 -DP36_F16_ACT=1 -o $@ $<

vulkan/dense_q6k_decode_f16act.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q6K_ONLY=1 -DP36_F16_ACT=1 -o $@ $<

vulkan/dense_q4k_decode.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q4K_ONLY=1 -DP36_BOUNDS=0 -o $@ $<

vulkan/dense_q4k_decode_r1.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q4K_ONLY=1 -DP36_BOUNDS=0 -DP36_ROWS=1u -o $@ $<

vulkan/dense_q2k_decode.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q2K_ONLY=1 -o $@ $<

vulkan/dense_q3k_decode.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q3K_ONLY=1 -DP36_BOUNDS=0 -o $@ $<

vulkan/dense_q6k_decode.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q6K_ONLY=1 -o $@ $<

vulkan/dense_q6k_decode_fast.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q6K_ONLY=1 -DP36_Q6K_FAST=1 -DP36_BOUNDS=0 -o $@ $<

vulkan/dense_q6k_decode_fast_r1.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q6K_ONLY=1 -DP36_Q6K_FAST=1 -DP36_BOUNDS=0 -DP36_ROWS=1u -o $@ $<

vulkan/dense_q3k_rows.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q3K_ONLY=1 -DP36_BOUNDS=0 -DP36_ROWS_TOK=4 -o $@ $<

vulkan/dense_q3k_rows2.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q3K_ONLY=1 -DP36_BOUNDS=0 -DP36_ROWS_TOK=2 -o $@ $<

vulkan/dense_q3k_rows3.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q3K_ONLY=1 -DP36_BOUNDS=0 -DP36_ROWS_TOK=3 -o $@ $<

vulkan/dense_q4k_rows.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q4K_ONLY=1 -DP36_BOUNDS=0 -DP36_ROWS_TOK=4 -o $@ $<

vulkan/dense_q4k_rows2.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q4K_ONLY=1 -DP36_BOUNDS=0 -DP36_ROWS_TOK=2 -o $@ $<

vulkan/dense_q4k_rows3.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q4K_ONLY=1 -DP36_BOUNDS=0 -DP36_ROWS_TOK=3 -o $@ $<

vulkan/dense_q5k_rows.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q5K_ONLY=1 -DP36_BOUNDS=0 -DP36_ROWS_TOK=4 -o $@ $<

vulkan/dense_q5k_rows2.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q5K_ONLY=1 -DP36_BOUNDS=0 -DP36_ROWS_TOK=2 -o $@ $<

vulkan/dense_q5k_rows3.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q5K_ONLY=1 -DP36_BOUNDS=0 -DP36_ROWS_TOK=3 -o $@ $<

vulkan/dense_q6k_rows.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q6K_ONLY=1 -DP36_BOUNDS=0 -DP36_ROWS_TOK=4 -o $@ $<

vulkan/dense_q6k_rows2.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q6K_ONLY=1 -DP36_BOUNDS=0 -DP36_ROWS_TOK=2 -o $@ $<

vulkan/dense_q6k_rows3.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q6K_ONLY=1 -DP36_BOUNDS=0 -DP36_ROWS_TOK=3 -o $@ $<

vulkan/dense_q5k_decode.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q5K_ONLY=1 -DP36_BOUNDS=0 -o $@ $<

vulkan/dense_q5k_decode_fast.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q5K_ONLY=1 -DP36_Q5K_FAST=1 -DP36_BOUNDS=0 -o $@ $<

vulkan/dense_q5k_decode_fast_r1.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q5K_ONLY=1 -DP36_Q5K_FAST=1 -DP36_BOUNDS=0 -DP36_ROWS=1u -o $@ $<

vulkan/matmul_q8_0_mm_f16_block.spv: vulkan/matmul_q8_0_mm_f16.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_Q8MM_ACC=2 -o $@ $<

# IQ2_S expert variants of the small-batch (2..127 token) fused kernels, same
# sources as the IQ2_XXS/Q2_K builds which stay byte-identical.
vulkan/moe_gate_up_f32b_iq2s.spv: vulkan/moe_gate_up_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ2S -o $@ $<

vulkan/moe_down_q2k_f32b_iq2s.spv: vulkan/moe_down_q2k_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ2S -o $@ $<

# Same source as moe_gate_up.comp with IQ2_S weight decode (Qwen3.8-35B-A3B-IQ2_M
# and other IQ2_S expert files).  The IQ2_XXS build stays byte-identical.
vulkan/moe_gate_up_iq2s.spv: vulkan/moe_gate_up.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ2S -o $@ $<

vulkan/moe_gate_up_decode_iq2s.spv: vulkan/moe_gate_up_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ2S -o $@ $<

vulkan/moe_gate_up_decode_iq2s_r4.spv: vulkan/moe_gate_up_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ2S -DP36_GU_ROWS=4u -o $@ $<

vulkan/moe_gate_up_decode_iq3xxs.spv: vulkan/moe_gate_up_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ3XXS -o $@ $<

vulkan/moe_gate_up_decode_iq3s.spv: vulkan/moe_gate_up_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ3S -o $@ $<

vulkan/moe_gate_up_decode_iq3xxs_r4.spv: vulkan/moe_gate_up_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ3XXS -DP36_GU_ROWS=4u -o $@ $<

vulkan/moe_gate_up_decode_q3k.spv: vulkan/moe_gate_up_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q3K -o $@ $<

vulkan/moe_gate_up_decode_iq2s_iq2xxs.spv: vulkan/moe_gate_up_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_MIX_IQ2S_IQ2XXS -o $@ $<

vulkan/moe_gate_up_decode_iq2s_iq2xxs_r4.spv: vulkan/moe_gate_up_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_MIX_IQ2S_IQ2XXS -DP36_GU_ROWS=4u -o $@ $<

vulkan/moe_down_q2k_sum_decode_iq2s.spv: vulkan/moe_down_q2k_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ2S -o $@ $<

# IQ3_S down projection (Qwen3.8-35B-A3B-IQ2_M layers 0-2 carry IQ3_S experts
# under IQ2_S gate/up).  Same sources as the Q2_K/IQ2_S variants.
vulkan/moe_down_q2k_sum_decode_iq3s.spv: vulkan/moe_down_q2k_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ3S -o $@ $<

vulkan/moe_down_q2k_sum_decode_iq3s_r4.spv: vulkan/moe_down_q2k_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ3S -DP36_DOWN_ROWS=4u -o $@ $<

vulkan/moe_down_q2k_sum_decode_iq3xxs.spv: vulkan/moe_down_q2k_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ3XXS -o $@ $<

vulkan/moe_down_q2k_sum_decode_iq3xxs4.spv: vulkan/moe_down_q2k_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ3XXS4 -o $@ $<

vulkan/moe_down_q2k_sum_decode_iq3xxs4r4.spv: vulkan/moe_down_q2k_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ3XXS4 -DP36_DOWN_ROWS=4u -o $@ $<

vulkan/moe_down_q2k_sum_decode_q3k.spv: vulkan/moe_down_q2k_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q3K -o $@ $<

vulkan/moe_down_q2k_sum_decode_q3kr4.spv: vulkan/moe_down_q2k_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q3K -DP36_DOWN_ROWS=4u -o $@ $<

vulkan/moe_gate_up_q4k_f32b_r4.spv: vulkan/moe_gate_up_q4k_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_GU_ROWS=4u -o $@ $<

vulkan/moe_down_q4k_sum_decode_split_r4.spv: vulkan/moe_down_q4k_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_DOWN_SPLIT -DP36_DOWN_ROWS=4u -o $@ $<

# IQ2_S expert variants (Qwen3.8-35B-A3B-IQ2_M prefill).  Same sources as the
# IQ2_XXS/Q2_K kernels; the base builds stay byte-identical.
vulkan/moe_gate_up_gemm_iq2s.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ2S -o $@ $<

vulkan/moe_gate_up_gemm_iq3xxs.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ3XXS -o $@ $<

vulkan/moe_gate_up_gemm_iq3s.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ3S -o $@ $<

vulkan/moe_gate_up_gemm_q3k.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q3K -o $@ $<

vulkan/moe_gate_up_gemm_iq2s_iq2xxs.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_MIX_IQ2S_IQ2XXS -o $@ $<

vulkan/moe_down_gemm_iq2s.spv: vulkan/moe_down_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ2S -o $@ $<

vulkan/moe_down_gemm_iq3s.spv: vulkan/moe_down_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ3S -o $@ $<

vulkan/moe_down_gemm_iq3xxs.spv: vulkan/moe_down_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ3XXS -o $@ $<

vulkan/moe_down_gemm_q3k.spv: vulkan/moe_down_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q3K -o $@ $<

vulkan/delta_net_cols_f16.spv: vulkan/delta_net_cols.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_STATE_F16=1 -o $@ $<

# P36_COLS=32: a workgroup covers 32 j columns, so its state reads consume
# whole 128-byte cache lines instead of 32 bytes of each.  Must stay in step
# with the reg_cols default in p36_vulkan.c, which sizes the dispatch grid.
vulkan/delta_net_decode_reg.spv: vulkan/delta_net_decode_reg.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_COLS=32 -o $@ $<

vulkan/delta_net_decode_reg_f16.spv: vulkan/delta_net_decode_reg.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_STATE_F16=1 -DP36_COLS=32 -o $@ $<

vulkan/delta_net_decode_reg_coal_f16.spv: vulkan/delta_net_decode_reg_coal.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_STATE_F16=1 -DP36_COLS=32 -o $@ $<

vulkan/clover_bd_gdn_f16.spv: vulkan/clover_bd_gdn.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_STATE_F16=1 -o $@ $<

vulkan/attn_prefill_fa_gqa6.spv: vulkan/attn_prefill_fa.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DHQ=6 -o $@ $<

vulkan/attn_prefill_fa_gqa8.spv: vulkan/attn_prefill_fa.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DHQ=8 -o $@ $<

vulkan/attn_prefill_fa_f16_gqa6.spv: vulkan/attn_prefill_fa.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DHQ=6 -DFA_F16_K -DFA_F16_V -DFA_F16_PV -o $@ $<

vulkan/attn_prefill_fa_f16_gqa8.spv: vulkan/attn_prefill_fa.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DHQ=8 -DFA_F16_K -DFA_F16_V -DFA_F16_PV -o $@ $<

vulkan/attn_decode_fa_gqa6.spv: vulkan/attn_decode_fa.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DHQ=6 -o $@ $<

vulkan/attn_decode_fa_gqa8.spv: vulkan/attn_decode_fa.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DHQ=8 -o $@ $<

vulkan/attn_decode_fa_f16_gqa6.spv: vulkan/attn_decode_fa.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DHQ=6 -DFA_F16_K -DFA_F16_V -o $@ $<

vulkan/attn_decode_fa_f16_gqa8.spv: vulkan/attn_decode_fa.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DHQ=8 -DFA_F16_K -DFA_F16_V -o $@ $<

# Vulkan is the default backend. CORE_OBJS holds the GPU engine; CPU_CORE_OBJS
# is the -DP36_NO_GPU reference build selected by `make cpu`.
CORE_OBJS := p36_gpu_core.o p36_vulkan.o p36_image.o p36_rpc.o p36_ckpt.o p36_power_hint.o p36_expertprof.o p36_mflashkv.o
ifeq ($(WITH_CUDA),1)
CORE_OBJS += p36_cuda.o p36_mg_cuda.o
p36_cuda.o: src/p36_cuda.cu src/p36_cuda.h
	$(NVCC) -O3 --use_fast_math -arch=$(CUDA_ARCH) -Isrc -c -o $@ $<
p36_mg_cuda.o: src/p36_mg_cuda.cu src/p36_mg_cuda.h
	$(NVCC) -O3 --use_fast_math -arch=$(CUDA_ARCH) -Isrc -c -o $@ $<
tests/test_cuda: tests/test_cuda.cu src/p36_cuda.cu src/p36_cuda.h
	$(NVCC) -O3 --use_fast_math -arch=$(CUDA_ARCH) -Isrc $< -o $@ -lcublas
endif
CPU_CORE_OBJS := p36_cpu.o p36_image.o p36_power_hint.o p36_expertprof.o

# Fragment lists. These are prerequisites so that editing a fragment rebuilds the
# translation unit that #includes it; without them an incremental build silently
# links a stale object.
CORE_INCS := $(wildcard src/core/*.inc src/core/*.h)
SERVER_INCS := $(wildcard src/server/*.inc)
EVAL_INCS := $(wildcard src/eval/*.inc)
AGENT_INCS := $(wildcard src/agent/*.inc)
VK_INCS := $(wildcard src/vulkan/*.inc)

.PHONY: dist llama-compat test-llama-compat install test-rpc test-distributed test-state-machine test-mflashkv test-quality test-cli all help cpu gpu vulkan vulkan-generic vulkan-bc250 p36-quality-score test test-qwen27b-vulkan-parity test-qwen27b-llama-parity test-quick test-all test-unit test-vulkan test-streaming test-mtp test-model test-session-batch test-server-live test-server-batching test-release release-build-check benchmark-gate benchmark-session-batch benchmark-qwen27b benchmark-qwen27b-gate benchmark-qwen27b-vulkan benchmark-qwen27b-llama test-reference test-reference-local test-vectors-local reference-openrouter test-llama test-llama-long test-llama-batch test-llama-all clean

all: p36 p36-server p36-bench p36-agent p36-eval p36_test p36-stage

help:
	@echo "P36 build targets:"
	@echo "  make              Build generic Vulkan with automatic BC-250 fast-path selection (default)"
	@echo "  make vulkan-generic  Build generic Vulkan for runtime capability detection"
	@echo "  make vulkan-bc250    Build Vulkan and require an AMD BC-250 at runtime"
	@echo "  make test-qwen27b-vulkan-parity  Run short CPU/Vulkan parity for the IQ3_S 27B model"
	@echo "  make test-qwen27b-llama-parity  Run short llama.cpp/CPU parity for the IQ3_S 27B model"
	@echo "  make cpu          Build CPU-only ./p36, ./p36-server, ./p36-bench, ./p36-agent, ./p36-eval, and ./p36_test"
	@echo "  make p36-quality-score  Build the OpenRouter/P36 local scorer"
	@echo "  make llama-compat  Build optional compat/llama-server (llama.cpp drop-in for UIs)"
	@echo "  make test         Build and run tests"
	@echo "  make test-release Run the complete model, Vulkan, reference, streaming, benchmark, and build gates"
	@echo "  make benchmark-session-batch  Benchmark old, 1/2/4/8-slot, and ordered-fallback server decode"
	@echo "  make benchmark-qwen27b  Benchmark p36 at 128, 2048, and 4096 prompt tokens, then llama.cpp at its fitting context"
	@echo "  make benchmark-qwen27b-gate  Quick 128/2048 comparison gate with 32 decode tokens"
	@echo "  make test-reference       Compare P36 CPU against tracked llama.cpp results"
	@echo "  make test-reference-local Compare P36 CPU against ignored local results"
	@echo "  make test-vectors-local   Capture ignored local llama.cpp results"
	@echo "  make reference-openrouter Capture ignored official API results"
	@echo "  make test-llama           Build optional live CPU-vs-llama.cpp tests"
	@echo "  make clean        Remove build outputs"

gpu: vulkan-generic

vulkan: vulkan-generic

vulkan-generic:
	$(MAKE) -B all VULKAN_CFLAGS=

vulkan-bc250:
	$(MAKE) -B all VULKAN_CFLAGS=-DP36_VULKAN_REQUIRE_BC250

p36_power_hint.o: src/p36_power_hint.c src/p36_power_hint.h
	$(CC) $(CFLAGS) -c -o $@ src/p36_power_hint.c

p36_expertprof.o: src/p36_expertprof.c src/p36_expertprof.h
	$(CC) $(CFLAGS) -c -o $@ src/p36_expertprof.c

p36_mflashkv.o: src/p36_mflashkv.c src/p36_mflashkv.h
	$(CC) $(GPU_CFLAGS) -c -o $@ src/p36_mflashkv.c

p36: p36_cli.o p36_ssd.o p36_prompt_prefix.o linenoise.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ p36_cli.o p36_ssd.o p36_prompt_prefix.o linenoise.o $(CORE_OBJS) $(GPU_LDLIBS)

p36-server: p36_server.o rax.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ p36_server.o rax.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS) $(GPU_LDLIBS)

# Optional llama.cpp drop-in: compat/llama-server execs ../p36-server with
# translated flags.  Not part of `all`; build with `make llama-compat`.
llama-compat: compat/llama-server p36-server

compat/llama-server: src/p36_llama_server.c
	@mkdir -p compat
	$(CC) -O2 -Wall -Wextra -std=c99 -o $@ src/p36_llama_server.c

test-llama-compat:
	$(CC) -O2 -Wall -Wextra -std=c99 -DLLAMA_SHIM_TEST -o tests/test_llama_compat src/p36_llama_server.c
	./tests/test_llama_compat

p36-bench: p36_bench.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ p36_bench.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS) $(GPU_LDLIBS)

p36-agent: p36_agent.o p36_help.o p36_kvstore.o p36_ssd.o p36_prompt_prefix.o p36_web.o p36_remote.o linenoise.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ p36_agent.o p36_help.o p36_kvstore.o p36_ssd.o p36_prompt_prefix.o p36_web.o p36_remote.o linenoise.o $(CORE_OBJS) $(GPU_LDLIBS)

p36-eval: p36_eval.o p36_eval_cases.o p36_help.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ p36_eval.o p36_eval_cases.o p36_help.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS) $(GPU_LDLIBS)

# Built without -ffast-math: the KLD math relies on NaN and -inf semantics.
p36_kld.o: src/p36_kld.c src/p36_kld.h
	$(CC) -O3 -Wall -Wextra -std=c99 -D_GNU_SOURCE -c -o $@ src/p36_kld.c

p36_perplexity.o: src/p36_perplexity.c src/p36.h src/p36_kld.h src/p36_cli_args.h
	$(CC) $(GPU_CFLAGS) -c -o $@ src/p36_perplexity.c

p36-perplexity: p36_perplexity.o p36_kld.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ p36_perplexity.o p36_kld.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS) $(GPU_LDLIBS)

# KL-divergence mode math and file format: model independent unit test.
# Not part of `make test`; run with `make test-kld`.
KLD_TEST := tests/test_ppl_kld

$(KLD_TEST): tests/test_ppl_kld.c src/p36_kld.c src/p36_kld.h
	$(CC) -O3 -Wall -Wextra -std=c99 -Werror -D_GNU_SOURCE -I. -Isrc -o $@ tests/test_ppl_kld.c src/p36_kld.c -lm

.PHONY: test-kld
test-kld: $(KLD_TEST)
	./$(KLD_TEST)

# Qwen4 greedy parity probe against the llama.cpp reference (tests/qwen4_parity.py).
tests/qwen4_parity: tests/qwen4_parity.c p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -I. -o $@ tests/qwen4_parity.c p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS) $(GPU_LDLIBS)

tests/test_payload_roundtrip: tests/test_payload_roundtrip.c p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -I. -o $@ tests/test_payload_roundtrip.c p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS) $(GPU_LDLIBS)

# The test includes the core with host-backed tensor I/O. No GPU or model is required at run time.
PAYLOAD_PADDING_OBJS := p36_ssd.o p36_prompt_prefix.o $(filter-out p36_gpu_core.o,$(CORE_OBJS))
tests/test_kv_payload_padding: tests/test_kv_payload_padding.c src/p36.c src/p36.h src/p36_gpu.h $(CORE_INCS) $(PAYLOAD_PADDING_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ $< $(PAYLOAD_PADDING_OBJS) $(GPU_LDLIBS)

check: tests/test_kv_payload_padding

# Speculative snapshot test (#54). No model or device: the test supplies its own tensor ops; gc-sections drops the rest.
tests/test_qwen4_verify_snapshot: tests/test_qwen4_verify_snapshot.c src/p36.c src/p36.h $(CORE_INCS)
	$(CC) $(GPU_CFLAGS) -O1 -ffunction-sections -fdata-sections -o $@ $< -Wl,--gc-sections $(GPU_LDLIBS)

check: tests/test_qwen4_verify_snapshot

# Request loop of the server on a scripted engine. No model or device: the test supplies the session calls.
tests/test_server_decode: tests/test_server_decode.c src/p36_server.c src/p36.h $(SERVER_INCS) rax.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -Wno-unused-function -o $@ $< rax.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS) $(GPU_LDLIBS)

check: tests/test_server_decode

# Pipeline-stage worker and test coordinator (docs/distributed-inference.md).
p36_stage.o: src/p36_stage.c src/p36_cli_args.h src/p36_stage_qwen4.inc src/p36_stage_mg.inc src/core/p36_q4snap_fmt.h src/p36_qstage_proto.h src/p36_qstage_sample.h src/p36_qstage_pick.h src/p36.h src/p36_rpc.h src/p36_ckpt.h src/p36_ckpt_rep.h src/core/p36_rpc_boundary.h
	$(CC) $(GPU_CFLAGS) -I. -c -o $@ $<

p36-stage: p36_stage.o p36_ckpt_rep.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ p36_stage.o p36_ckpt_rep.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS) $(GPU_LDLIBS)

p36_test: p36_test.o rax.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ p36_test.o rax.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS) $(GPU_LDLIBS)

TOPK8_TEST := tests/test_topk8

tests/test_topk8.o: tests/test_topk8.c src/p36_gpu.h src/p36_cli_args.h
	$(CC) $(GPU_CFLAGS) -I. -c -o $@ $<

$(TOPK8_TEST): tests/test_topk8.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ $^ $(GPU_LDLIBS)

ATTN_DECODE_TEST := tests/test_attn_decode

tests/test_attn_decode.o: tests/test_attn_decode.c src/p36_gpu.h src/p36_cli_args.h
	$(CC) $(GPU_CFLAGS) -I. -c -o $@ $<

$(ATTN_DECODE_TEST): tests/test_attn_decode.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ $^ $(GPU_LDLIBS)

ATTN_PREFILL_QTILE2_TEST := tests/test_attn_prefill_qtile2

tests/test_attn_prefill_qtile2.o: tests/test_attn_prefill_qtile2.c src/p36_gpu.h src/p36_cli_args.h
	$(CC) $(GPU_CFLAGS) -I. -c -o $@ $<

$(ATTN_PREFILL_QTILE2_TEST): tests/test_attn_prefill_qtile2.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ $^ $(GPU_LDLIBS)

PQ2_SMALL_TEST := tests/test_pq2_small

tests/test_pq2_small.o: tests/test_pq2_small.c src/p36_gpu.h src/p36_cli_args.h
	$(CC) $(GPU_CFLAGS) -I. -c -o $@ $<

$(PQ2_SMALL_TEST): tests/test_pq2_small.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ $^ $(GPU_LDLIBS)

ATTN_FA_TEST := tests/test_attn_fa

tests/test_attn_fa.o: tests/test_attn_fa.c src/p36_gpu.h src/p36_cli_args.h
	$(CC) $(GPU_CFLAGS) -I. -c -o $@ $<

$(ATTN_FA_TEST): tests/test_attn_fa.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ $^ $(GPU_LDLIBS)

NORM_ROPE_KV_TEST := tests/test_norm_rope_kv

tests/test_norm_rope_kv.o: tests/test_norm_rope_kv.c src/p36_gpu.h src/p36_cli_args.h
	$(CC) $(GPU_CFLAGS) -I. -c -o $@ $<

$(NORM_ROPE_KV_TEST): tests/test_norm_rope_kv.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ $^ $(GPU_LDLIBS)

MATMUL_Q8_TEST := tests/test_matmul_q8

tests/test_matmul_q8.o: tests/test_matmul_q8.c src/p36_gpu.h src/p36_cli_args.h
	$(CC) $(GPU_CFLAGS) -I. -c -o $@ $<

$(MATMUL_Q8_TEST): tests/test_matmul_q8.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ $^ $(GPU_LDLIBS)

MOE_GATE_UP_TEST := tests/test_moe_gate_up

tests/test_moe_gate_up.o: tests/test_moe_gate_up.c src/p36_gpu.h src/p36_cli_args.h
	$(CC) $(GPU_CFLAGS) -I. -c -o $@ $<

$(MOE_GATE_UP_TEST): tests/test_moe_gate_up.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ $^ $(GPU_LDLIBS)

MOE_DOWN_TEST := tests/test_moe_down

tests/test_inkling2_batch_kernels.o: tests/test_inkling2_batch_kernels.c src/p36_gpu.h src/p36_cli_args.h
	$(CC) $(GPU_CFLAGS) -I. -c -o $@ $<

tests/test_inkling2_batch_kernels: tests/test_inkling2_batch_kernels.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ $^ $(GPU_LDLIBS)

tests/test_qwen4_kernels.o: tests/test_qwen4_kernels.c src/p36_gpu.h src/p36_cli_args.h
	$(CC) $(GPU_CFLAGS) -I. -c -o $@ $<

tests/test_qwen4_kernels: tests/test_qwen4_kernels.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ $^ $(GPU_LDLIBS)

# BCQ expert layer against the NumPy decoder (needs fixtures of a real pack, not part of check):
# tests/bcq_moe_path_parity_gen.py PACK DIR && ./tests/test_bcq_moe_path_parity DIR
tests/test_bcq_moe_path_parity: tests/test_bcq_moe_path_parity.c src/p36_gpu.h p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ $< p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS) $(GPU_LDLIBS)

# Qwen4 batched decode gate (model-backed, not part of check):
# P36_TEST_MODEL=<qwen4 dir> P36_TEST_KV=q8_0,q8_0 ./tests/test_qwen4_batched_decode --np 2,3,4
tests/test_qwen4_batched_decode.o: tests/test_qwen4_batched_decode.c src/p36.h
	$(CC) $(GPU_CFLAGS) -I. -c -o $@ $<

tests/test_qwen4_batched_decode: tests/test_qwen4_batched_decode.o rax.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ $^ $(GPU_LDLIBS)

tests/test_inkling2_stage_split.o: tests/test_inkling2_stage_split.c src/p36.h
	$(CC) $(GPU_CFLAGS) -I. -c -o $@ $<

tests/test_inkling2_stage_split: tests/test_inkling2_stage_split.o rax.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ $^ $(GPU_LDLIBS)

# Qwen4 BCQ stage gate (model-backed, not part of check): P36_TEST_MODEL=<bcq dir> ./tests/test_qwen4_stage_split --mode split|ranged|ref
tests/test_qwen4_stage_split.o: tests/test_qwen4_stage_split.c src/p36.h
	$(CC) $(GPU_CFLAGS) -I. -c -o $@ $<

tests/test_qwen4_stage_split: tests/test_qwen4_stage_split.o rax.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ $^ $(GPU_LDLIBS)

# Pool batch stage driver gate (model-backed, not part of check): two stage engines in one process, batched
# stage_run_f rows vs the single-session chain. P36_TEST_MODEL=<qwen4 BCQ dir> ./tests/test_qwen4_stage_batch --cut 21
tests/test_qwen4_stage_batch.o: tests/test_qwen4_stage_batch.c src/p36.h
	$(CC) $(GPU_CFLAGS) -I. -c -o $@ $<

tests/test_qwen4_stage_batch: tests/test_qwen4_stage_batch.o rax.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ $^ $(GPU_LDLIBS)

tests/test_ckpt_stage.o: tests/test_ckpt_stage.c src/p36.h
	$(CC) $(GPU_CFLAGS) -I. -c -o $@ $<

tests/test_ckpt_stage: tests/test_ckpt_stage.o rax.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ $^ $(GPU_LDLIBS)

tests/test_moe_down.o: tests/test_moe_down.c src/p36_gpu.h src/p36_cli_args.h
	$(CC) $(GPU_CFLAGS) -I. -c -o $@ $<

$(MOE_DOWN_TEST): tests/test_moe_down.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ $^ $(GPU_LDLIBS)

# Routed-expert quant types: CPU-reference parity per (gate/up, down) type
# pair and a throughput bench (--bench).  Needs a Vulkan device.
MOE_QUANT_TYPES_TEST := tests/test_moe_quant_types

tests/test_moe_quant_types.o: tests/test_moe_quant_types.c src/p36_gpu.h src/p36_quant.h
	$(CC) $(GPU_CFLAGS) -I. -c -o $@ $<

$(MOE_QUANT_TYPES_TEST): tests/test_moe_quant_types.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ $^ $(GPU_LDLIBS)

IQ3XXS_NX_TEST := tests/test_dense_iq3xxs_nx

tests/test_dense_iq3xxs_nx.o: tests/test_dense_iq3xxs_nx.c src/p36_gpu.h src/p36_cli_args.h
	$(CC) $(GPU_CFLAGS) -I. -c -o $@ $<

$(IQ3XXS_NX_TEST): tests/test_dense_iq3xxs_nx.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ $^ $(GPU_LDLIBS)

IQ1M_MMQ_TEST := tests/test_dense_iq1m_mmq

tests/test_dense_iq1m_mmq.o: tests/test_dense_iq1m_mmq.c src/p36_gpu.h src/p36_cli_args.h
	$(CC) $(GPU_CFLAGS) -I. -c -o $@ $<

$(IQ1M_MMQ_TEST): tests/test_dense_iq1m_mmq.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ $^ $(GPU_LDLIBS)

# Model-free state-machine regressions.  Both tests #include the engine source
# (p36.c / p36_vulkan.c) so they can reach static state; they are therefore
# linked without the matching CORE_OBJS member.
STATE_MACHINE_TEST := tests/test_state_machine
VK_STATE_TEST := tests/test_vk_state

$(STATE_MACHINE_TEST): tests/test_state_machine.c src/p36.c src/p36.h src/p36_gpu.h $(CORE_INCS) p36_ssd.o p36_prompt_prefix.o $(filter-out p36_gpu_core.o p36_expertprof.o,$(CORE_OBJS)) src/p36_expertprof.c
	$(CC) $(GPU_CFLAGS) -o $@ tests/test_state_machine.c p36_ssd.o p36_prompt_prefix.o $(filter-out p36_gpu_core.o p36_expertprof.o,$(CORE_OBJS)) src/p36_expertprof.c $(GPU_LDLIBS)

# Opens a Vulkan device for one 16-byte dispatch; skips itself when none exists.
$(VK_STATE_TEST): tests/test_vk_state.c src/p36_vulkan.c src/p36_gpu.h $(VK_INCS) p36_ssd.o p36_gpu_core.o p36_image.o p36_expertprof.o p36_mflashkv.o
	$(CC) $(GPU_CFLAGS) -o $@ tests/test_vk_state.c p36_ssd.o p36_gpu_core.o p36_image.o p36_prompt_prefix.o p36_expertprof.o p36_mflashkv.o $(GPU_LDLIBS)

test-state-machine: $(STATE_MACHINE_TEST) $(VK_STATE_TEST)
	./$(STATE_MACHINE_TEST)
	./$(VK_STATE_TEST)

# Model-free part only. VK_STATE_TEST opens a Vulkan device, so it stays manual.
check: $(STATE_MACHINE_TEST)


p36-quality-score: tools/gguf-tools/quality-testing/score_openrouter

tools/gguf-tools/quality-testing/score_openrouter: tools/gguf-tools/quality-testing/score_openrouter.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -I. -o $@ tools/gguf-tools/quality-testing/score_openrouter.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS) $(GPU_LDLIBS)

# `make cpu` rebuilds the same binary names from the -DP36_NO_GPU objects.
cpu: p36_cli_cpu.o linenoise_cpu.o p36_server_cpu.o rax_cpu.o p36_bench_cpu.o p36_agent_cpu.o p36_eval_cpu.o p36_eval_cases.o p36_help_cpu.o p36_kvstore_cpu.o p36_ssd_cpu.o p36_prompt_prefix.o p36_web_cpu.o p36_remote_cpu.o p36_test_cpu.o $(CPU_CORE_OBJS)
	$(CC) $(CPU_CFLAGS) -o p36 p36_cli_cpu.o p36_ssd_cpu.o p36_prompt_prefix.o linenoise_cpu.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CPU_CFLAGS) -o p36-server p36_server_cpu.o rax_cpu.o p36_ssd_cpu.o p36_prompt_prefix.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CPU_CFLAGS) -o p36-bench p36_bench_cpu.o p36_ssd_cpu.o p36_prompt_prefix.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CPU_CFLAGS) -o p36-agent p36_agent_cpu.o p36_help_cpu.o p36_kvstore_cpu.o p36_ssd_cpu.o p36_prompt_prefix.o p36_web_cpu.o p36_remote_cpu.o linenoise_cpu.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CPU_CFLAGS) -o p36-eval p36_eval_cpu.o p36_eval_cases.o p36_help_cpu.o p36_ssd_cpu.o p36_prompt_prefix.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CPU_CFLAGS) -o p36_test p36_test_cpu.o rax_cpu.o p36_ssd_cpu.o p36_prompt_prefix.o $(CPU_CORE_OBJS) $(LDLIBS)

# --- GPU (default) objects ---
p36_gpu_core.o: src/p36.c src/p36.h src/p36_payload_vision.h src/p36_qstage_proto.h src/p36_qstage_sample.h src/p36_rpc.h src/p36_image.h src/p36_gpu.h src/p36_quant.h src/p36_ssd.h src/p36_iq_tables.h src/p36_iq3s_grid_values.inc src/p36_streaming_hotlist.inc src/p36_mflashkv.h $(CORE_INCS)
	$(CC) $(GPU_CFLAGS) -c -o $@ src/p36.c

p36_vulkan.o: src/p36_vulkan.c src/p36_gpu.h src/p36_quant.h src/p36_iq2_tables_vulkan.inc src/p36_iq_tables.h src/p36_iq3s_grid_values.inc $(VULKAN_SHADERS) $(VK_INCS) src/vulkan/p36_q8k_stage.h src/vulkan/p36_vk_acc.h src/vulkan/p36_vk_pipeline_cache.h
	$(CC) $(GPU_CFLAGS) $(VULKAN_CFLAGS) -c -o $@ src/p36_vulkan.c

p36_cli.o: src/p36_prompt_prefix.h src/p36_cli.c src/p36.h src/p36_cli_args.h src/p36_ssd.h third_party/linenoise.h
	$(CC) $(GPU_CFLAGS) -c -o $@ src/p36_cli.c

p36_server.o: src/p36_loopguard.h src/p36_config.h src/p36_autoplan.h src/p36_server.c src/p36.h src/p36_cli_args.h third_party/rax.h src/p36_tool_text.h $(SERVER_INCS)
	$(CC) $(GPU_CFLAGS) -c -o $@ src/p36_server.c

p36_bench.o: src/p36_bench.c src/p36.h src/p36_cli_args.h
	$(CC) $(GPU_CFLAGS) -c -o $@ src/p36_bench.c

p36_agent.o: src/p36_loopguard.h src/p36_remote.h src/p36_prompt_prefix.h src/p36_agent.c src/p36.h src/p36_cli_args.h src/p36_help.h src/p36_kvstore.h src/p36_ssd.h src/p36_web.h third_party/linenoise.h src/p36_tool_text.h $(AGENT_INCS)
	$(CC) $(GPU_CFLAGS) -c -o $@ src/p36_agent.c

p36_eval.o: src/p36_eval_cases.h src/p36_eval.c src/p36.h src/p36_cli_args.h src/p36_help.h src/p36_ssd.h $(EVAL_INCS)
	$(CC) $(GPU_CFLAGS) -c -o $@ src/p36_eval.c

p36_help.o: src/p36_help.c src/p36_help.h src/p36.h
	$(CC) $(GPU_CFLAGS) -c -o $@ src/p36_help.c

p36_kvstore.o: src/p36_kvstore.c src/p36_kvstore.h src/p36.h
	$(CC) $(GPU_CFLAGS) -c -o $@ src/p36_kvstore.c

p36_ssd.o: src/p36_ssd.c src/p36_ssd.h
	$(CC) $(GPU_CFLAGS) -c -o $@ src/p36_ssd.c

p36_web.o: src/p36_web.c src/p36_web.h
	$(CC) $(GPU_CFLAGS) -c -o $@ src/p36_web.c

p36_remote.o: src/p36_remote.c src/p36_remote.h
	$(CC) $(GPU_CFLAGS) -c -o $@ src/p36_remote.c

tests/test_qwen4_scratch: tests/test_qwen4_scratch.c tests/test_qwen4_scratch_vk.c \
        src/p36.c src/p36_vulkan.c src/p36.h src/p36_gpu.h $(CORE_INCS) $(VK_INCS) \
        p36_ssd.o p36_prompt_prefix.o $(filter-out p36_gpu_core.o p36_vulkan.o,$(CORE_OBJS))
	$(CC) $(GPU_CFLAGS) -O0 -o $@ $(filter tests/%.c %.o,$^) $(GPU_LDLIBS)

check: tests/test_qwen4_scratch

tests/test_q8k_stage: tests/test_q8k_stage.c src/vulkan/p36_q8k_stage.h
	$(CC) $(CPU_CFLAGS) -o $@ tests/test_q8k_stage.c $(LDLIBS)

test-q8k-stage: tests/test_q8k_stage
	./tests/test_q8k_stage

tests/test_vk_acc: tests/test_vk_acc.c src/vulkan/p36_vk_acc.h
	$(CC) $(CPU_CFLAGS) -o $@ tests/test_vk_acc.c $(LDLIBS)

# Distributed inference (docs/distributed-inference.md): stage-to-stage RPC
# transport and per-stage checkpoint store.  Both are CPU only; `check` runs
# their loopback and crash-injection tests (test-distributed).
p36_rpc.o: src/p36_rpc.c src/p36_rpc.h src/core/p36_rpc_boundary.h
	$(CC) $(GPU_CFLAGS) -c -o $@ src/p36_rpc.c

p36_ckpt.o: src/p36_ckpt.c src/p36_ckpt.h
	$(CC) $(GPU_CFLAGS) -c -o $@ src/p36_ckpt.c

p36_ckpt_rep.o: src/p36_ckpt_rep.c src/p36_ckpt_rep.h src/p36_ckpt.h src/p36_rpc.h src/core/p36_rpc_boundary.h
	$(CC) $(GPU_CFLAGS) -c -o $@ src/p36_ckpt_rep.c

tests/test_rpc_boundary_codec: tests/test_rpc_boundary_codec.c src/core/p36_rpc_boundary.h
	$(CC) $(GPU_CFLAGS) -o $@ tests/test_rpc_boundary_codec.c $(LDLIBS)

tests/test_rpc_transport: tests/test_rpc_transport.c p36_rpc.o src/p36_rpc.h src/core/p36_rpc_boundary.h
	$(CC) $(GPU_CFLAGS) -I. -o $@ tests/test_rpc_transport.c p36_rpc.o $(LDLIBS)

tests/test_ckpt_store: tests/test_ckpt_store.c p36_ckpt.o src/p36_ckpt.h
	$(CC) $(GPU_CFLAGS) -I. -o $@ tests/test_ckpt_store.c p36_ckpt.o $(LDLIBS)

tests/test_ckpt_rep: tests/test_ckpt_rep.c p36_ckpt.o p36_ckpt_rep.o p36_rpc.o src/p36_ckpt_rep.h src/p36_ckpt.h
	$(CC) $(GPU_CFLAGS) -I. -o $@ tests/test_ckpt_rep.c p36_ckpt.o p36_ckpt_rep.o p36_rpc.o $(LDLIBS)

test-rpc: tests/test_rpc_boundary_codec tests/test_rpc_transport
	./tests/test_rpc_boundary_codec
	./tests/test_rpc_transport

# No model and no GPU needed; `check` runs it.  The model-backed stage gates
# are tests/test_inkling2_stage_split and tests/test_ckpt_stage (set
# P36_TEST_MODEL and P36_TEST_CORPUS, otherwise they print "skipped").
test-distributed: test-rpc tests/test_ckpt_store tests/test_ckpt_rep tests/test_qs_pick tests/test_qs_sample tests/test_qs_batch tests/test_qs_json tests/test_q4snap_fmt tests/test_mtp_load
	./tests/test_ckpt_store
	./tests/test_ckpt_rep
	./tests/test_qs_pick
	./tests/test_qs_sample
	./tests/test_qs_batch
	./tests/test_qs_json
	./tests/test_q4snap_fmt
	./tests/test_mtp_load

# Qwen4 BCQ stage wire: pick policy and STEP frame code, no model, no GPU.
tests/test_qs_pick: tests/test_qs_pick.c src/p36_qstage_pick.h
	$(CC) $(CPU_CFLAGS) -o $@ tests/test_qs_pick.c

tests/test_qs_sample: tests/test_qs_sample.c src/p36_qstage_proto.h src/p36_qstage_sample.h src/p36_qstage_pick.h p36_rpc.o src/p36_rpc.h src/core/p36_rpc_boundary.h
	$(CC) $(GPU_CFLAGS) -I. -o $@ tests/test_qs_sample.c p36_rpc.o $(LDLIBS)

# Pool batch: QS_STEP_BATCH frame code, group size, pick lane. No model, no GPU.
tests/test_qs_batch: tests/test_qs_batch.c src/p36_qstage_proto.h src/p36_qstage_sample.h src/p36_qstage_pick.h p36_rpc.o src/p36_rpc.h src/core/p36_rpc_boundary.h
	$(CC) $(GPU_CFLAGS) -I. -o $@ tests/test_qs_batch.c p36_rpc.o $(LDLIBS)

# --qpool JSON mode: QS_SF_JSON frame code, the state on the wire, pool pick == single-node pick. No model, no GPU.
tests/test_qs_json: tests/test_qs_json.c src/p36_qstage_proto.h src/p36_qstage_sample.h src/p36_json_mode.h p36_rpc.o src/p36_rpc.h src/core/p36_rpc_boundary.h
	$(CC) $(GPU_CFLAGS) -I. -o $@ tests/test_qs_json.c p36_rpc.o $(LDLIBS)

# MTP by load (rebase/mtp_by_load/DESIGN.md): depth table, switching, replay schedule, MTP KV fill bookkeeping over
# QS_STEP_BATCH rows (QS_BR_MTP_FILL); no model, no GPU.
tests/test_mtp_load: tests/test_mtp_load.c src/p36_mtp_load.h src/p36_qstage_proto.h src/p36_qstage_sample.h p36_rpc.o src/p36_rpc.h src/core/p36_rpc_boundary.h
	$(CC) $(GPU_CFLAGS) -I. -o $@ tests/test_mtp_load.c p36_rpc.o $(LDLIBS)

# Qwen4 stage checkpoint record format (no model, no GPU). In check via test-distributed.
tests/test_q4snap_fmt: tests/test_q4snap_fmt.c src/core/p36_q4snap_fmt.h
	$(CC) $(GPU_CFLAGS) -o $@ tests/test_q4snap_fmt.c $(LDLIBS)

# Qwen4 vision session mark/rollback model gate (not in check):
#   P36_TEST_MODEL=<bcq dir> P36_TEST_VISION=<mmproj.gguf> ./tests/test_qwen4_vision_rollback
#   P36_TEST_CTK=sealkv4 P36_TEST_CTV=sealkv2 ./tests/test_session_mark MODEL
tests/test_session_mark: tests/test_session_mark.c rax.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -I. -o $@ tests/test_session_mark.c rax.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS) $(GPU_LDLIBS)

tests/test_qwen4_vision_rollback: tests/test_qwen4_vision_rollback.c rax.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -I. -o $@ tests/test_qwen4_vision_rollback.c rax.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS) $(GPU_LDLIBS)

# Qwen4 stage snapshot model gate (not in check): P36_TEST_MODEL=<bcq dir> ./tests/test_qwen4_stage_snap [--config 0|1|2]
tests/test_qwen4_stage_snap.o: tests/test_qwen4_stage_snap.c src/p36.h
	$(CC) $(GPU_CFLAGS) -I. -c -o $@ $<

tests/test_qwen4_stage_snap: tests/test_qwen4_stage_snap.o rax.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ $^ $(GPU_LDLIBS)

tests/test_json_mode: tests/test_json_mode.c src/p36_json_mode.h
	$(CC) $(CPU_CFLAGS) -o $@ tests/test_json_mode.c

tests/test_json_schema: tests/test_json_schema.c src/p36_json_schema.h src/p36_json_mode.h
	$(CC) $(CPU_CFLAGS) -o $@ tests/test_json_schema.c

p36_test.o: tests/p36_test.c tests/p36_tool_repair_test.inc src/p36_server.c src/p36.h src/p36_cli_args.h third_party/rax.h src/p36_gpu.h src/p36_tool_text.h $(SERVER_INCS)
	$(CC) $(GPU_CFLAGS) -Wno-unused-function -c -o $@ tests/p36_test.c

tools/gguf-tools/quality-testing/score_openrouter.o: tools/gguf-tools/quality-testing/score_openrouter.c src/p36.h src/p36_cli_args.h src/p36_ssd.h src/p36_prompt_prefix.h
	$(CC) $(GPU_CFLAGS) -I. -c -o $@ tools/gguf-tools/quality-testing/score_openrouter.c

linenoise.o: third_party/linenoise.c third_party/linenoise.h
	$(CC) $(GPU_CFLAGS) -c -o $@ third_party/linenoise.c

rax.o: third_party/rax.c third_party/rax.h third_party/rax_malloc.h
	$(CC) $(GPU_CFLAGS) -c -o $@ third_party/rax.c

vulkan/%.spv: vulkan/%.comp
	$(GLSLC) -O -o $@ $<

# --- wave32 SPIR-V set (32-lane devices, for example NVIDIA) ---
# Same sources and the same per-target defines as the vulkan/ rules above,
# plus -DP36_WAVE32, which swaps each whole-workgroup subgroup reduce for the
# p36_wg_* helpers in vulkan/p36_wg_reduce.glsl. Output goes to vulkan_w32/.
# The vulkan/ blobs do not change. At runtime p36_read_file() tries
# vulkan_w32/ first only when the device reports subgroupSize == 32.
# W32_DEFS must stay equal to the defines of the matching vulkan/ rule.
W32_EXTRA := dense_extra_decode dense_extra_decode_q2_0 dense_extra_decode_pq2_0 \
	dense_extra_decode_iq2s dense_extra_decode_iq2xxs dense_extra_decode_iq2xs
W32_KQUANT := dense_kquant_decode dense_q4k_decode dense_q4k_decode_r1 dense_q2k_decode \
	dense_q3k_decode dense_q6k_decode dense_q6k_decode_fast dense_q6k_decode_fast_r1 \
	dense_q5k_decode dense_q5k_decode_fast dense_q5k_decode_fast_r1 \
	dense_q3k_rows dense_q3k_rows2 dense_q3k_rows3 dense_q4k_rows dense_q4k_rows2 dense_q4k_rows3 \
	dense_q5k_rows dense_q5k_rows2 dense_q5k_rows3 dense_q6k_rows dense_q6k_rows2 dense_q6k_rows3
VULKAN_W32_SHADERS := $(patsubst %,vulkan_w32/%.spv,$(W32_EXTRA) $(W32_KQUANT) quantize_q8_k)

vulkan_w32/dense_extra_decode_q2_0.spv: W32_DEFS := -DP36_Q2_0_ONLY=1
vulkan_w32/dense_extra_decode_pq2_0.spv: W32_DEFS := -DP36_Q2_0_ONLY=1 -DP36_PQ2_0=1
vulkan_w32/dense_extra_decode_iq2s.spv: W32_DEFS := -DP36_IQ2S_ONLY=1
vulkan_w32/dense_extra_decode_iq2xxs.spv: W32_DEFS := -DP36_IQ2XXS_ONLY=1
vulkan_w32/dense_extra_decode_iq2xs.spv: W32_DEFS := -DP36_IQ2XS_ONLY=1
vulkan_w32/dense_q4k_decode.spv: W32_DEFS := -DP36_Q4K_ONLY=1 -DP36_BOUNDS=0
vulkan_w32/dense_q4k_decode_r1.spv: W32_DEFS := -DP36_Q4K_ONLY=1 -DP36_BOUNDS=0 -DP36_ROWS=1u
vulkan_w32/dense_q2k_decode.spv: W32_DEFS := -DP36_Q2K_ONLY=1
vulkan_w32/dense_q3k_decode.spv: W32_DEFS := -DP36_Q3K_ONLY=1 -DP36_BOUNDS=0
vulkan_w32/dense_q6k_decode.spv: W32_DEFS := -DP36_Q6K_ONLY=1
vulkan_w32/dense_q6k_decode_fast.spv: W32_DEFS := -DP36_Q6K_ONLY=1 -DP36_Q6K_FAST=1 -DP36_BOUNDS=0
vulkan_w32/dense_q6k_decode_fast_r1.spv: W32_DEFS := -DP36_Q6K_ONLY=1 -DP36_Q6K_FAST=1 -DP36_BOUNDS=0 -DP36_ROWS=1u
vulkan_w32/dense_q5k_decode.spv: W32_DEFS := -DP36_Q5K_ONLY=1 -DP36_BOUNDS=0
vulkan_w32/dense_q5k_decode_fast.spv: W32_DEFS := -DP36_Q5K_ONLY=1 -DP36_Q5K_FAST=1 -DP36_BOUNDS=0
vulkan_w32/dense_q5k_decode_fast_r1.spv: W32_DEFS := -DP36_Q5K_ONLY=1 -DP36_Q5K_FAST=1 -DP36_BOUNDS=0 -DP36_ROWS=1u
vulkan_w32/dense_q3k_rows.spv: W32_DEFS := -DP36_Q3K_ONLY=1 -DP36_BOUNDS=0 -DP36_ROWS_TOK=4
vulkan_w32/dense_q3k_rows2.spv: W32_DEFS := -DP36_Q3K_ONLY=1 -DP36_BOUNDS=0 -DP36_ROWS_TOK=2
vulkan_w32/dense_q3k_rows3.spv: W32_DEFS := -DP36_Q3K_ONLY=1 -DP36_BOUNDS=0 -DP36_ROWS_TOK=3
vulkan_w32/dense_q4k_rows.spv: W32_DEFS := -DP36_Q4K_ONLY=1 -DP36_BOUNDS=0 -DP36_ROWS_TOK=4
vulkan_w32/dense_q4k_rows2.spv: W32_DEFS := -DP36_Q4K_ONLY=1 -DP36_BOUNDS=0 -DP36_ROWS_TOK=2
vulkan_w32/dense_q4k_rows3.spv: W32_DEFS := -DP36_Q4K_ONLY=1 -DP36_BOUNDS=0 -DP36_ROWS_TOK=3
vulkan_w32/dense_q5k_rows.spv: W32_DEFS := -DP36_Q5K_ONLY=1 -DP36_BOUNDS=0 -DP36_ROWS_TOK=4
vulkan_w32/dense_q5k_rows2.spv: W32_DEFS := -DP36_Q5K_ONLY=1 -DP36_BOUNDS=0 -DP36_ROWS_TOK=2
vulkan_w32/dense_q5k_rows3.spv: W32_DEFS := -DP36_Q5K_ONLY=1 -DP36_BOUNDS=0 -DP36_ROWS_TOK=3
vulkan_w32/dense_q6k_rows.spv: W32_DEFS := -DP36_Q6K_ONLY=1 -DP36_BOUNDS=0 -DP36_ROWS_TOK=4
vulkan_w32/dense_q6k_rows2.spv: W32_DEFS := -DP36_Q6K_ONLY=1 -DP36_BOUNDS=0 -DP36_ROWS_TOK=2
vulkan_w32/dense_q6k_rows3.spv: W32_DEFS := -DP36_Q6K_ONLY=1 -DP36_BOUNDS=0 -DP36_ROWS_TOK=3

$(patsubst %,vulkan_w32/%.spv,$(W32_EXTRA)): vulkan_w32/%.spv: vulkan/dense_extra_decode.comp vulkan/p36_wg_reduce.glsl
	@mkdir -p vulkan_w32
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_WAVE32 $(W32_DEFS) -o $@ $<

$(patsubst %,vulkan_w32/%.spv,$(W32_KQUANT)): vulkan_w32/%.spv: vulkan/dense_kquant_decode.comp vulkan/p36_wg_reduce.glsl
	@mkdir -p vulkan_w32
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_WAVE32 $(W32_DEFS) -o $@ $<

vulkan_w32/quantize_q8_k.spv: vulkan/quantize_q8_k.comp vulkan/p36_wg_reduce.glsl
	@mkdir -p vulkan_w32
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_WAVE32 $(W32_DEFS) -o $@ $<

# Extra prerequisites of the default goal. A separate line, because the
# "all:" rule is read before VULKAN_W32_SHADERS is defined.
all: $(VULKAN_W32_SHADERS)

vulkan/matmul_f32_fast_t8.spv: vulkan/matmul_f32_fast.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MFF_TOK=8 -o $@ $<

vulkan/matmul_bf16_t8.spv: vulkan/matmul_bf16.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_BF16_TOK=8 -o $@ $<

# Wide variant: faster but not bit-exact (router gate). Opt-in at runtime.
vulkan/matmul_f32_fast_w256.spv: vulkan/matmul_f32_fast.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MFF_LOCAL=256 -o $@ $<

# --- CPU-only objects (-DP36_NO_GPU) ---
p36_cpu.o: src/p36.c src/p36.h src/p36_payload_vision.h src/p36_qstage_proto.h src/p36_qstage_sample.h src/p36_rpc.h src/p36_image.h src/p36_gpu.h src/p36_quant.h src/p36_ssd.h src/p36_iq_tables.h src/p36_iq3s_grid_values.inc src/p36_streaming_hotlist.inc $(CORE_INCS)
	$(CC) $(CPU_CFLAGS) -c -o $@ src/p36.c

p36_image.o: src/p36_image.c src/p36_image.h third_party/iris/jpeg.h third_party/iris/png.h
	$(CC) $(GPU_CFLAGS) -c -o $@ src/p36_image.c

p36_cli_cpu.o: src/p36_prompt_prefix.h src/p36_cli.c src/p36.h src/p36_cli_args.h src/p36_ssd.h third_party/linenoise.h
	$(CC) $(CPU_CFLAGS) -c -o $@ src/p36_cli.c

p36_server_cpu.o: src/p36_loopguard.h src/p36_config.h src/p36_autoplan.h src/p36_server.c src/p36.h src/p36_cli_args.h third_party/rax.h src/p36_tool_text.h $(SERVER_INCS)
	$(CC) $(CPU_CFLAGS) -c -o $@ src/p36_server.c

p36_bench_cpu.o: src/p36_bench.c src/p36.h src/p36_cli_args.h
	$(CC) $(CPU_CFLAGS) -c -o $@ src/p36_bench.c

p36_agent_cpu.o: src/p36_loopguard.h src/p36_remote.h src/p36_prompt_prefix.h src/p36_agent.c src/p36.h src/p36_cli_args.h src/p36_help.h src/p36_kvstore.h src/p36_ssd.h src/p36_web.h third_party/linenoise.h src/p36_tool_text.h $(AGENT_INCS)
	$(CC) $(CPU_CFLAGS) -c -o $@ src/p36_agent.c

p36_eval_cpu.o: src/p36_eval_cases.h src/p36_eval.c src/p36.h src/p36_cli_args.h src/p36_help.h src/p36_ssd.h $(EVAL_INCS)
	$(CC) $(CPU_CFLAGS) -c -o $@ src/p36_eval.c

p36_help_cpu.o: src/p36_help.c src/p36_help.h src/p36.h
	$(CC) $(CPU_CFLAGS) -c -o $@ src/p36_help.c

p36_kvstore_cpu.o: src/p36_kvstore.c src/p36_kvstore.h src/p36.h
	$(CC) $(CPU_CFLAGS) -c -o $@ src/p36_kvstore.c

p36_ssd_cpu.o: src/p36_ssd.c src/p36_ssd.h
	$(CC) $(CPU_CFLAGS) -c -o $@ src/p36_ssd.c

p36_web_cpu.o: src/p36_web.c src/p36_web.h
	$(CC) $(CPU_CFLAGS) -c -o $@ src/p36_web.c

p36_remote_cpu.o: src/p36_remote.c src/p36_remote.h
	$(CC) $(CPU_CFLAGS) -c -o $@ src/p36_remote.c

p36_test_cpu.o: tests/p36_test.c tests/p36_tool_repair_test.inc src/p36_server.c src/p36.h src/p36_cli_args.h third_party/rax.h src/p36_tool_text.h $(SERVER_INCS)
	$(CC) $(CPU_CFLAGS) -Wno-unused-function -c -o $@ tests/p36_test.c

p36_sampling_test_core.o: src/p36.c src/p36.h src/p36_qstage_proto.h src/p36_qstage_sample.h src/p36_rpc.h src/p36_gpu.h src/p36_quant.h src/p36_ssd.h src/p36_iq_tables.h src/p36_iq3s_grid_values.inc src/p36_streaming_hotlist.inc $(CORE_INCS)
	$(CC) $(CPU_CFLAGS) -Wno-unused-function -DP36_TEST_HOOKS -c -o $@ src/p36.c

tests/test_sampling.o: tests/test_sampling.c src/p36.h src/p36_cli_args.h
	$(CC) $(CPU_CFLAGS) -DP36_TEST_HOOKS -I. -c -o $@ $<

$(SAMPLING_TEST): tests/test_sampling.o p36_sampling_test_core.o p36_ssd_cpu.o p36_prompt_prefix.o p36_image.o p36_expertprof.o
	$(CC) $(LDFLAGS) -o $@ $^ $(LDLIBS)

$(WEB_STATE_TEST): tests/test_web_state.c src/p36_web.c src/p36_web.h
	$(CC) $(CFLAGS) $(LDFLAGS) -D_GNU_SOURCE -I. -o $@ $< $(LDLIBS)

POWER_HINT_TEST := tests/test_power_hint

$(POWER_HINT_TEST): tests/test_power_hint.c src/p36_power_hint.c src/p36_power_hint.h
	$(CC) $(CFLAGS) $(LDFLAGS) -I. -Isrc -o $@ tests/test_power_hint.c src/p36_power_hint.c -lpthread

# Model-free unit tests for the opt-in routed-expert histogram (no model, no GPU).
tests/test_expertprof: tests/test_expertprof.c src/p36_expertprof.c src/p36_expertprof.h
	$(CC) $(CPU_CFLAGS) $(LDFLAGS) -I. -Isrc -o $@ tests/test_expertprof.c src/p36_expertprof.c -lpthread

linenoise_cpu.o: third_party/linenoise.c third_party/linenoise.h
	$(CC) $(CPU_CFLAGS) -c -o $@ third_party/linenoise.c

rax_cpu.o: third_party/rax.c third_party/rax.h third_party/rax_malloc.h
	$(CC) $(CPU_CFLAGS) -c -o $@ third_party/rax.c

test-cli: all p36_agent_test p36-quality-score $(SAMPLING_TEST) $(TOPK8_TEST) test-quality
	$(MAKE) -C gguf-tools qwen36-quantize
	python3 tests/test_cli_arguments.py

test: all p36_agent_test $(WEB_STATE_TEST) $(SAMPLING_TEST) $(TOPK8_TEST) test-quality test-cli test-download
	./$(WEB_STATE_TEST)
	./p36-eval --self-test-extractors
	./p36_agent_test
	python3 tests/test_agent_password.py ./p36_agent_test
	python3 tests/test_agent_terminal.py ./p36_agent_test
	python3 tests/test_agent_verify_watchdog.py ./p36-agent
	python3 tests/test_agent_workspace_jail.py ./p36-agent
	./tests/test_sampling
	./$(TOPK8_TEST)
	./p36_test --quant-primitives --ssd-cache-shrink --qwen-tool-call-format --tool-repair --vector-fixtures --qwen3vl-image-preprocess --server

.PHONY: test-download
test-download:
	sh -n scripts/download_model.sh
	python3 tests/test_download_model.py

test-quick: test

test-unit: test

# CI gate: builds every binary and runs only the tests that need neither a GGUF
# model nor a Vulkan device, so a red run means the tree is broken rather than
# the machine is bare.  This is what .github/workflows/ci.yml runs; the
# model-backed suites in "test" stay on a workstation.
# tiled vision flash attention (head_dim 72): host helpers + CPU emulation of the shader tiling vs a
# double reference
tests/test_vis_attn_tiled: tests/test_vis_attn_tiled.c src/p36_vis_attn_tiled.h
	$(CC) $(CPU_CFLAGS) -I. -o $@ tests/test_vis_attn_tiled.c -lm

tests/test_image_cap: tests/test_image_cap.c p36_image.o src/p36_image.h
	$(CC) $(CPU_CFLAGS) -I. -o $@ tests/test_image_cap.c p36_image.o -lm

tests/test_vision_resident: tests/test_vision_resident.c src/p36_vision_resident.h
	$(CC) $(CPU_CFLAGS) -I. -o $@ tests/test_vision_resident.c

tests/test_vision_stream: tests/test_vision_stream.c src/p36_vision_stream.h
	$(CC) $(CPU_CFLAGS) -I. -o $@ tests/test_vision_stream.c -lpthread

tests/test_bcq_ple_check: tests/test_bcq_ple_check.c src/core/p36_bcq_ple_check.h
	$(CC) $(CPU_CFLAGS) -o $@ tests/test_bcq_ple_check.c

tests/test_ple_hint: tests/test_ple_hint.c src/core/p36_ple_hint.h
	$(CC) $(CPU_CFLAGS) -o $@ tests/test_ple_hint.c

tests/test_vk_pipeline_cache: tests/test_vk_pipeline_cache.c src/vulkan/p36_vk_pipeline_cache.h
	$(CC) $(CPU_CFLAGS) -o $@ tests/test_vk_pipeline_cache.c

# Like test_state_machine, include the core to reach the session internals.
tests/test_qwen4_kv_reclaim: tests/test_qwen4_kv_reclaim.c src/p36.c src/p36.h src/p36_gpu.h $(CORE_INCS) p36_ssd.o p36_prompt_prefix.o $(filter-out p36_gpu_core.o,$(CORE_OBJS))
	$(CC) $(GPU_CFLAGS) -O0 -o $@ $< $(filter %.o,$^) $(GPU_LDLIBS)

tests/test_qwen4_gguf_mtp: tests/test_qwen4_gguf_mtp.c src/p36.c src/p36.h src/p36_gpu.h $(CORE_INCS) p36_ssd.o p36_prompt_prefix.o $(filter-out p36_gpu_core.o,$(CORE_OBJS))
	$(CC) $(GPU_CFLAGS) -O0 -o $@ $< $(filter %.o,$^) $(GPU_LDLIBS)

# The sampler test supplies the pack and tensor read. Discard unused GPU entry points.
tests/test_spec_pack: tests/test_spec_pack.c src/p36.c src/p36.h src/p36_gpu.h $(CORE_INCS)
	$(CC) $(GPU_CFLAGS) -O0 -ffunction-sections -fdata-sections -o $@ $< -Wl,--gc-sections $(LDLIBS)

tests/test_memguard: tests/test_memguard.c src/p36_memguard.h
	$(CC) $(CPU_CFLAGS) -o $@ tests/test_memguard.c

tests/test_autoplan: tests/test_autoplan.c src/p36_autoplan.h src/p36_memguard.h
	$(CC) $(CPU_CFLAGS) -o $@ tests/test_autoplan.c
tests/test_ramkv: tests/test_ramkv.c src/p36_ramkv.h
	$(CC) $(CPU_CFLAGS) -o $@ tests/test_ramkv.c

tests/test_mflashkv: tests/test_mflashkv.c src/p36_mflashkv.c src/p36_mflashkv.h
	$(CC) $(GPU_CFLAGS) -o $@ tests/test_mflashkv.c src/p36_mflashkv.c $(GPU_LDLIBS)

test-mflashkv: tests/test_mflashkv
	./tests/test_mflashkv

tests/test_config_toml: tests/test_config_toml.c src/p36_config.h
	$(CC) $(CPU_CFLAGS) -o $@ tests/test_config_toml.c $(LDLIBS)

tests/test_kvstore_vision: tests/test_kvstore_vision.c p36_kvstore.o p36_image.o src/p36_kvstore.h src/p36_image.h
	$(CC) $(GPU_CFLAGS) -I. -o $@ tests/test_kvstore_vision.c p36_kvstore.o p36_image.o $(LDLIBS)

tests/test_payload_vision: tests/test_payload_vision.c src/p36_payload_vision.h
	$(CC) $(CPU_CFLAGS) -I. -o $@ tests/test_payload_vision.c

check: tests/test_qwen4_kv_reclaim tests/test_qwen4_gguf_mtp tests/test_spec_pack
check: all $(WEB_STATE_TEST) tests/test_bcq_ple_check tests/test_ple_hint tests/test_json_mode tests/test_json_schema tests/test_expertprof $(POWER_HINT_TEST) tests/test_vis_attn_tiled tests/test_q8k_stage tests/test_vk_acc tests/test_image_cap tests/test_vision_resident tests/test_vision_stream tests/test_vk_pipeline_cache tests/test_memguard tests/test_autoplan tests/test_ramkv tests/test_config_toml tests/test_kvstore_vision tests/test_payload_vision
	./tests/test_vis_attn_tiled
	./tests/test_q8k_stage
	./tests/test_vk_acc vulkan
	./tests/test_qwen4_scratch
	./tests/test_image_cap
	./tests/test_vision_resident
	./tests/test_vision_stream
	./tests/test_bcq_ple_check
	./tests/test_ple_hint
	./tests/test_vk_pipeline_cache
	./tests/test_memguard
	./tests/test_qwen4_kv_reclaim
	./tests/test_qwen4_gguf_mtp
	./tests/test_spec_pack
	./tests/test_expertprof
	./tests/test_autoplan
	./tests/test_ramkv
	./tests/test_config_toml
	./tests/test_kvstore_vision
	./tests/test_payload_vision
	./tests/test_qwen4_verify_snapshot
	./tests/test_server_decode
	./tests/test_kv_payload_padding
	./$(STATE_MACHINE_TEST)
	@if command -v python3 >/dev/null 2>&1; then \
		python3 -m unittest discover -v -s tests -p test_router_topk_dedup.py; \
	else echo "check: SKIPPED tests/test_router_topk_dedup.py (python3 not found)"; fi
	./$(WEB_STATE_TEST)
	./tests/test_json_mode
	./tests/test_json_schema
	./$(POWER_HINT_TEST)
	./$(POWER_HINT_TEST) off
	./p36_test --quant-primitives
	./p36_test --ssd-cache-shrink
	./p36_test --qwen-tool-call-format
	./p36_test --tool-repair
	./p36_test --vector-fixtures
	./p36_test --qwen3vl-image-preprocess
	$(MAKE) test-distributed
	./p36_test --server
	@echo "check: ok"

ASAN_CFLAGS := -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g -D_GNU_SOURCE -DP36_NO_GPU -Wall -Wextra -std=c99 $(SRC_INCS)
ASAN_DIR := tests/.asan
TSAN_CFLAGS := -fsanitize=thread -fno-omit-frame-pointer -O1 -g -D_GNU_SOURCE -fno-finite-math-only -DP36_NO_GPU -Wall -Wextra -std=c99 $(SRC_INCS)
TSAN_DIR := tests/.tsan
FUZZ_SMOKE_DIR := tests/fuzz/.smoke

.PHONY: check-asan check-tsan fuzz-smoke
check-asan:
	@mkdir -p $(ASAN_DIR)
	$(CC) $(ASAN_CFLAGS) -o $(ASAN_DIR)/test_json_mode tests/test_json_mode.c
	$(CC) $(ASAN_CFLAGS) -o $(ASAN_DIR)/test_json_schema tests/test_json_schema.c
	$(CC) $(ASAN_CFLAGS) -o $(ASAN_DIR)/test_web_state tests/test_web_state.c $(LDLIBS)
	$(CC) $(ASAN_CFLAGS) -o $(ASAN_DIR)/test_bcq_ple_check tests/test_bcq_ple_check.c
	$(CC) $(ASAN_CFLAGS) -o $(ASAN_DIR)/test_ple_hint tests/test_ple_hint.c
	$(CC) $(ASAN_CFLAGS) -o $(ASAN_DIR)/test_vis_attn_tiled tests/test_vis_attn_tiled.c -lm
	$(CC) $(ASAN_CFLAGS) -o $(ASAN_DIR)/test_q8k_stage tests/test_q8k_stage.c $(LDLIBS)
	$(CC) $(ASAN_CFLAGS) -o $(ASAN_DIR)/test_vk_acc tests/test_vk_acc.c $(LDLIBS)
	$(CC) $(ASAN_CFLAGS) -o $(ASAN_DIR)/test_image_cap tests/test_image_cap.c src/p36_image.c -lm
	$(CC) $(ASAN_CFLAGS) -o $(ASAN_DIR)/test_power_hint tests/test_power_hint.c src/p36_power_hint.c -lpthread
	$(CC) $(ASAN_CFLAGS) -o $(ASAN_DIR)/test_vision_resident tests/test_vision_resident.c
	$(CC) $(ASAN_CFLAGS) -o $(ASAN_DIR)/test_vision_stream tests/test_vision_stream.c -lpthread
	$(CC) $(ASAN_CFLAGS) -o $(ASAN_DIR)/test_vk_pipeline_cache tests/test_vk_pipeline_cache.c
	$(CC) $(ASAN_CFLAGS) -o $(ASAN_DIR)/test_memguard tests/test_memguard.c -lm
	$(CC) $(ASAN_CFLAGS) -o $(ASAN_DIR)/test_expertprof tests/test_expertprof.c src/p36_expertprof.c -lpthread
	$(CC) $(ASAN_CFLAGS) -o $(ASAN_DIR)/test_autoplan tests/test_autoplan.c -lm
	$(CC) $(ASAN_CFLAGS) -o $(ASAN_DIR)/test_ramkv tests/test_ramkv.c
	$(CC) $(ASAN_CFLAGS) -o $(ASAN_DIR)/test_config_toml tests/test_config_toml.c $(LDLIBS)
	./$(ASAN_DIR)/test_json_mode
	./$(ASAN_DIR)/test_json_schema
	./$(ASAN_DIR)/test_web_state
	./$(ASAN_DIR)/test_bcq_ple_check
	./$(ASAN_DIR)/test_ple_hint
	./$(ASAN_DIR)/test_vis_attn_tiled
	./$(ASAN_DIR)/test_q8k_stage
	./$(ASAN_DIR)/test_vk_acc vulkan
	./$(ASAN_DIR)/test_image_cap
	./$(ASAN_DIR)/test_power_hint
	./$(ASAN_DIR)/test_power_hint off
	./$(ASAN_DIR)/test_vision_resident
	./$(ASAN_DIR)/test_vision_stream
	./$(ASAN_DIR)/test_vk_pipeline_cache
	./$(ASAN_DIR)/test_memguard
	./$(ASAN_DIR)/test_expertprof
	./$(ASAN_DIR)/test_autoplan
	./$(ASAN_DIR)/test_ramkv
	./$(ASAN_DIR)/test_config_toml
	@rm -rf $(ASAN_DIR)
	@echo "check-asan: ok"

TSAN_CORE_OBJS := $(TSAN_DIR)/p36_cpu.o $(TSAN_DIR)/p36_image.o $(TSAN_DIR)/p36_power_hint.o $(TSAN_DIR)/p36_expertprof.o $(TSAN_DIR)/rax_cpu.o $(TSAN_DIR)/p36_ssd_cpu.o $(TSAN_DIR)/p36_prompt_prefix.o

check-tsan:
	@mkdir -p $(TSAN_DIR)
	$(CC) $(TSAN_CFLAGS) -c -o $(TSAN_DIR)/p36_cpu.o src/p36.c
	$(CC) $(TSAN_CFLAGS) -c -o $(TSAN_DIR)/p36_image.o src/p36_image.c
	$(CC) $(TSAN_CFLAGS) -c -o $(TSAN_DIR)/p36_power_hint.o src/p36_power_hint.c
	$(CC) $(TSAN_CFLAGS) -c -o $(TSAN_DIR)/p36_expertprof.o src/p36_expertprof.c
	$(CC) $(TSAN_CFLAGS) -c -o $(TSAN_DIR)/rax_cpu.o third_party/rax.c
	$(CC) $(TSAN_CFLAGS) -c -o $(TSAN_DIR)/p36_ssd_cpu.o src/p36_ssd.c
	$(CC) $(TSAN_CFLAGS) -c -o $(TSAN_DIR)/p36_prompt_prefix.o src/p36_prompt_prefix.c
	$(CC) $(TSAN_CFLAGS) -Wno-unused-function -c -o $(TSAN_DIR)/p36_test_cpu.o tests/p36_test.c
	$(CC) $(TSAN_CFLAGS) -Wno-unused-function -c -o $(TSAN_DIR)/test_server_tsan.o tests/test_server_tsan.c
	$(CC) $(TSAN_CFLAGS) -o $(TSAN_DIR)/p36_test_tsan $(TSAN_DIR)/p36_test_cpu.o $(TSAN_CORE_OBJS) $(LDLIBS)
	$(CC) $(TSAN_CFLAGS) -o $(TSAN_DIR)/test_server_tsan $(TSAN_DIR)/test_server_tsan.o $(TSAN_CORE_OBJS) $(LDLIBS)
	$(CC) $(TSAN_CFLAGS) -o $(TSAN_DIR)/test_vision_stream tests/test_vision_stream.c -lpthread
	@TSAN_EXEC=""; \
	if command -v setarch >/dev/null 2>&1 && setarch "$$(uname -m)" -R true 2>/dev/null; then \
		TSAN_EXEC="setarch $$(uname -m) -R"; \
	fi; \
	$$TSAN_EXEC ./$(TSAN_DIR)/p36_test_tsan --server && \
	$$TSAN_EXEC ./$(TSAN_DIR)/test_server_tsan && \
	$$TSAN_EXEC ./$(TSAN_DIR)/test_vision_stream
	@rm -rf $(TSAN_DIR)
	@echo "check-tsan: ok"

fuzz-smoke:
	@mkdir -p $(FUZZ_SMOKE_DIR)
	$(CC) $(ASAN_CFLAGS) -DFUZZ_STANDALONE -o $(FUZZ_SMOKE_DIR)/fuzz_json_mode tests/fuzz/fuzz_json_mode.c
	$(CC) $(ASAN_CFLAGS) -DFUZZ_STANDALONE -o $(FUZZ_SMOKE_DIR)/fuzz_json_schema tests/fuzz/fuzz_json_schema.c
	$(CC) $(ASAN_CFLAGS) -DFUZZ_STANDALONE -o $(FUZZ_SMOKE_DIR)/fuzz_http_header tests/fuzz/fuzz_http_header.c
	$(CC) $(ASAN_CFLAGS) -DFUZZ_STANDALONE -o $(FUZZ_SMOKE_DIR)/fuzz_http_chunked tests/fuzz/fuzz_http_chunked.c
	$(CC) $(ASAN_CFLAGS) -DFUZZ_STANDALONE -o $(FUZZ_SMOKE_DIR)/fuzz_gguf_ident tests/fuzz/fuzz_gguf_ident.c
	$(CC) $(ASAN_CFLAGS) -DFUZZ_STANDALONE -o $(FUZZ_SMOKE_DIR)/fuzz_bcq_manifest tests/fuzz/fuzz_bcq_manifest.c
	$(CC) $(ASAN_CFLAGS) -DFUZZ_STANDALONE -o $(FUZZ_SMOKE_DIR)/fuzz_tool_call_xml tests/fuzz/fuzz_tool_call_xml.c
	./$(FUZZ_SMOKE_DIR)/fuzz_json_mode
	./$(FUZZ_SMOKE_DIR)/fuzz_json_schema
	./$(FUZZ_SMOKE_DIR)/fuzz_http_header
	./$(FUZZ_SMOKE_DIR)/fuzz_http_chunked
	./$(FUZZ_SMOKE_DIR)/fuzz_gguf_ident
	./$(FUZZ_SMOKE_DIR)/fuzz_bcq_manifest
	./$(FUZZ_SMOKE_DIR)/fuzz_tool_call_xml
	@rm -rf $(FUZZ_SMOKE_DIR)
	@echo "fuzz-smoke: ok"

test-qwen27b-vulkan-parity: p36_test
	./p36_test --vulkan-cpu-parity --model $(QWEN27B_MODEL) --case short

test-qwen27b-llama-parity: p36_llama_test
	./p36_llama_test --llama-parity-seq --model $(QWEN27B_MODEL) --case short

test-vulkan: p36_test tests/test_inkling2_batch_kernels tests/test_qwen4_kernels
	./p36_test --vulkan-kernels
	./tests/test_inkling2_batch_kernels
	./tests/test_qwen4_kernels

test-streaming: p36_test
	./p36_test --ssd-streaming-parity

test-mtp: p36_test
	./p36_test --mtp-verifier

test-all: test test-vulkan

test-model: p36_test
	@echo "=== Model-dependent tests (requires p36moe.gguf) ==="
	./p36_test --tool-call-quality --qwen-tool-call-quality --thinking-generation --kv-cache-save-restore --session-sync-resume --gpu-cpu-parity --vulkan-fusion-parity --vulkan-queue-parity --mtp-verifier

test-session-batch: p36_test
	./p36_test --vulkan-session-batch
	P36_TEST_BATCH_KV=f16 ./p36_test --vulkan-session-batch
	P36_TEST_BATCH_KV=ssd ./p36_test --vulkan-session-batch

test-server-live: p36-server
	./tests/server_live_smoke.sh

test-server-batching: p36-server
	./tests/server_batching.sh

benchmark-session-batch: p36-server
	./tests/benchmark_server_batching.sh

benchmark-gate: p36-bench
	./tests/release_bench_gate.sh

benchmark-qwen27b: benchmark-qwen27b-vulkan benchmark-qwen27b-llama

benchmark-qwen27b-gate: p36-bench
	./p36-bench --vulkan -m $(QWEN27B_MODEL) --prompt-file $(QWEN27B_PROMPT) --ctx-start 128 --ctx-max 128 --ctx-alloc 512 --prefill-chunk 128 --gen-tokens $(QWEN27B_GATE_GEN)
	./p36-bench --vulkan -m $(QWEN27B_MODEL) --prompt-file $(QWEN27B_PROMPT) --ctx-start 2048 --ctx-max 2048 --ctx-alloc 2304 --gen-tokens $(QWEN27B_GATE_GEN)

benchmark-qwen27b-vulkan: p36-bench
	./p36-bench --vulkan -m $(QWEN27B_MODEL) --prompt-file $(QWEN27B_PROMPT) --ctx-start 128 --ctx-max 128 --ctx-alloc 512 --prefill-chunk 128 --gen-tokens $(QWEN27B_GEN)
	./p36-bench --vulkan -m $(QWEN27B_MODEL) --prompt-file $(QWEN27B_PROMPT) --ctx-start 2048 --ctx-max 2048 --ctx-alloc 2304 --gen-tokens $(QWEN27B_GEN)
	./p36-bench --vulkan -m $(QWEN27B_MODEL) --prompt-file $(QWEN27B_PROMPT) --ctx-start 4096 --ctx-max 4096 --ctx-alloc 4352 --gen-tokens $(QWEN27B_GEN)

benchmark-qwen27b-llama:
	$(QWEN27B_LLAMA_BENCH) -m $(QWEN27B_MODEL) -p $(QWEN27B_LLAMA_PROMPT) -n 0 -r 1 -b $(QWEN27B_LLAMA_PROMPT) -ub $(QWEN27B_LLAMA_PROMPT) -fa off --no-warmup

release-build-check:
	$(MAKE) -B CFLAGS='$(CFLAGS) -Werror' VULKAN_CFLAGS= all
	$(MAKE) -B CFLAGS='$(CFLAGS) -Werror' VULKAN_CFLAGS=-DP36_VULKAN_REQUIRE_BC250 all
	$(MAKE) -B CFLAGS='$(filter-out -ffast-math,$(CFLAGS)) -Werror' cpu
	$(MAKE) -B CFLAGS='$(CFLAGS) -Werror' VULKAN_CFLAGS= all

test-release:
	$(MAKE) test
	$(MAKE) test-vulkan
	$(MAKE) test-model
	$(MAKE) test-server-live
	$(MAKE) test-reference
	$(MAKE) test-streaming
	$(MAKE) benchmark-gate
	$(MAKE) release-build-check

test-kv-cache: p36_test
	./p36_test --kv-cache-save-restore

test-thinking: p36_test
	./p36_test --thinking-generation

test-qwen-tool: p36_test
	./p36_test --qwen-tool-call-quality --qwen-tool-call-format

test-tool: p36_test
	./p36_test --tool-call-quality --qwen-tool-call-quality

test-reference: p36_reference_test
	./p36_reference_test --vector-fixtures --logprob-vectors

test-reference-local: p36_reference_test
	@test -f tests/test-vectors/local/llama.vec || { echo "missing tests/test-vectors/local/llama.vec; run make test-vectors-local"; exit 2; }
	P36_TEST_VECTOR_FILE=tests/test-vectors/local/llama.vec ./p36_reference_test --logprob-vectors

test-vectors-refresh: .opencode-tmp/llama_qwen_logprobs_capture
	python3 tests/test-vectors/fetch_llama_vectors.py --model $(REFERENCE_MODEL) --threads 8 --capture-bin .opencode-tmp/llama_qwen_logprobs_capture

test-vectors-local: .opencode-tmp/llama_qwen_logprobs_capture
	python3 tests/test-vectors/fetch_llama_vectors.py --out tests/test-vectors/local --model $(REFERENCE_MODEL) --threads 8 --capture-bin .opencode-tmp/llama_qwen_logprobs_capture

reference-openrouter:
	python3 tools/gguf-tools/quality-testing/collect_openrouter.py --model $(OPENROUTER_MODEL) --out $(OPENROUTER_OUT) --count $(OPENROUTER_COUNT) --max-tokens 24 --top-logprobs 20 --provider-order parasail/fp8 --require-parameters --reasoning-effort none

test-llama: p36_llama_test
	./p36_llama_test --llama-parity-seq

test-llama-long: p36_llama_test
	./p36_llama_test --llama-parity-seq-long

test-llama-batch: p36_llama_test
	./p36_llama_test --llama-parity-batch-loose

test-llama-all: p36_llama_test
	./p36_llama_test --llama-parity-seq --llama-parity-seq-long

test-server: p36_test
	./p36_test --server

test-long: p36_test
	./p36_test --long-context

.opencode-tmp/llama_qwen_logprobs_capture: tests/test-vectors/llama_qwen_logprobs_capture.c src/p36_cli_args.h
	@mkdir -p .opencode-tmp
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) $(LLAMA_INCLUDE) \
		-o $@ tests/test-vectors/llama_qwen_logprobs_capture.c \
		$(LLAMA_LIBS) $(LDLIBS) $(LLAMA_LDLIBS)

p36_llama_test.o: tests/p36_test.c tests/p36_tool_repair_test.inc src/p36_server.c src/p36.h third_party/rax.h src/p36_gpu.h src/p36_tool_text.h $(SERVER_INCS)
	$(CC) $(CPU_CFLAGS) $(LLAMA_INCLUDE) -DP36_WITH_LLAMA -Wno-unused-function -c -o $@ tests/p36_test.c

p36_llama_test: p36_llama_test.o rax_cpu.o p36_ssd_cpu.o p36_prompt_prefix.o $(CPU_CORE_OBJS)
	$(CC) $(CPU_CFLAGS) -o $@ p36_llama_test.o rax_cpu.o p36_ssd_cpu.o p36_prompt_prefix.o $(CPU_CORE_OBJS) $(LLAMA_LIBS) $(LDLIBS) $(LLAMA_LDLIBS)

# render a chat body with the server's prompt renderer (Qwen4 vs the built-in Qwen path), CPU build.
tests/qwen4_render_dump: tests/qwen4_render_dump.c src/p36_server.c src/p36.h src/p36_tool_text.h $(SERVER_INCS) rax_cpu.o p36_ssd_cpu.o p36_prompt_prefix.o $(CPU_CORE_OBJS)
	$(CC) $(CPU_CFLAGS) -Wno-unused-function -o $@ tests/qwen4_render_dump.c rax_cpu.o p36_ssd_cpu.o p36_prompt_prefix.o $(CPU_CORE_OBJS) $(LDLIBS)

p36_reference_test: p36_test_cpu.o rax_cpu.o p36_ssd_cpu.o p36_prompt_prefix.o $(CPU_CORE_OBJS)
	$(CC) $(CPU_CFLAGS) -o $@ p36_test_cpu.o rax_cpu.o p36_ssd_cpu.o p36_prompt_prefix.o $(CPU_CORE_OBJS) $(LDLIBS)

p36_agent_test.o: src/p36_loopguard.h src/p36_remote.h src/p36_prompt_prefix.h tests/p36_agent_test.c src/p36_agent.c src/p36.h src/p36_cli_args.h src/p36_help.h src/p36_kvstore.h src/p36_ssd.h src/p36_web.h third_party/linenoise.h src/p36_tool_text.h $(AGENT_INCS)
	$(CC) $(GPU_CFLAGS) -Wno-unused-function -c -o $@ tests/p36_agent_test.c

p36_agent_test: p36_agent_test.o p36_help.o p36_kvstore.o p36_ssd.o p36_prompt_prefix.o p36_web.o p36_remote.o linenoise.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ p36_agent_test.o p36_help.o p36_kvstore.o p36_ssd.o p36_prompt_prefix.o p36_web.o p36_remote.o linenoise.o $(CORE_OBJS) $(GPU_LDLIBS)

# make install [PREFIX=/usr/local] [DESTDIR=]: binaries and SPIR-V go to $(P36_LIBDIR) together,
# because the binaries load vulkan/ and vulkan_w32/ from their own (symlink-resolved) directory;
# $(BINDIR) gets symlinks.  P36_SHADER_DIR overrides the shader location at run time.
PREFIX ?= /usr/local
BINDIR ?= $(PREFIX)/bin
P36_LIBDIR ?= $(PREFIX)/lib/preonstar
INSTALL_BINS := p36 p36-server p36-bench p36-agent p36-eval p36-stage p36-perplexity

install: $(INSTALL_BINS) $(VULKAN_SHADERS) $(VULKAN_W32_SHADERS)
	install -d $(DESTDIR)$(P36_LIBDIR)/vulkan $(DESTDIR)$(P36_LIBDIR)/vulkan_w32 $(DESTDIR)$(BINDIR)
	install -m755 $(INSTALL_BINS) $(DESTDIR)$(P36_LIBDIR)/
	install -m644 $(VULKAN_SHADERS) $(DESTDIR)$(P36_LIBDIR)/vulkan/
	install -m644 $(VULKAN_W32_SHADERS) $(DESTDIR)$(P36_LIBDIR)/vulkan_w32/
	for b in $(INSTALL_BINS); do ln -sf $(P36_LIBDIR)/$$b $(DESTDIR)$(BINDIR)/$$b; done

# Release tarball: the binaries find vulkan/ next to themselves, so the folder runs from anywhere.
# Portable builds: make dist NATIVE_CPU_FLAG=-march=x86-64-v3 (the default -march=native is host-only).
DIST_NAME ?= preonstar-$(P36_VERSION)-linux-x86_64
dist: $(INSTALL_BINS) $(VULKAN_SHADERS) $(VULKAN_W32_SHADERS)
	rm -rf dist/$(DIST_NAME) && install -d dist/$(DIST_NAME)/vulkan dist/$(DIST_NAME)/vulkan_w32
	install -m755 $(INSTALL_BINS) dist/$(DIST_NAME)/
	install -m644 $(VULKAN_SHADERS) dist/$(DIST_NAME)/vulkan/
	install -m644 $(VULKAN_W32_SHADERS) dist/$(DIST_NAME)/vulkan_w32/
	install -m644 LICENSE NOTICE README.md dist/$(DIST_NAME)/
	install -m755 scripts/download_model.sh dist/$(DIST_NAME)/
	cd dist/$(DIST_NAME) && sha256sum $(INSTALL_BINS) vulkan/*.spv vulkan_w32/*.spv > SHA256SUMS
	tar -C dist -czf dist/$(DIST_NAME).tar.gz $(DIST_NAME)
	cd dist && sha256sum $(DIST_NAME).tar.gz > $(DIST_NAME).tar.gz.sha256

clean:
	rm -f p36 p36-server compat/llama-server tests/test_llama_compat p36-perplexity p36-stage tests/test_rpc_boundary_codec tests/test_rpc_transport tests/test_ckpt_store tests/test_ckpt_rep tests/test_inkling2_stage_split tests/test_inkling2_stage_split.o tests/test_ckpt_stage tests/test_ckpt_stage.o tests/test_qwen4_stage_split tests/test_qwen4_stage_split.o tests/test_qs_pick tests/test_qs_sample tests/test_qs_batch tests/test_qwen4_stage_batch tests/test_qwen4_stage_batch.o tests/test_q4snap_fmt tests/test_qwen4_stage_snap tests/test_qwen4_stage_snap.o p36-bench p36-agent p36-eval p36_test p36_reference_test p36_llama_test p36_agent_test $(SAMPLING_TEST) tests/test_sampling.o tests/test_prompt_prefix tests/test_quality_api tests/test_json_mode tests/test_q8k_stage tests/test_vk_acc tests/test_image_cap tests/test_vision_resident tests/test_vision_stream tests/test_bcq_ple_check tests/test_ple_hint tests/test_inkling2_batch_kernels tests/test_inkling2_batch_kernels.o tools/gguf-tools/quality-testing/score_openrouter tools/gguf-tools/quality-testing/score_openrouter.o *.o $(VULKAN_SHADERS) $(VULKAN_W32_SHADERS) tests/test_qs_json tests/test_mtp_load tests/test_vk_pipeline_cache tests/test_config_toml tests/test_memguard tests/test_expertprof tests/test_autoplan tests/test_ramkv tests/test_mflashkv tests/test_kvstore_vision tests/test_payload_vision tests/test_kv_payload_padding tests/test_json_schema tests/test_qwen4_verify_snapshot tests/test_server_decode $(STATE_MACHINE_TEST)
	rm -f tests/test_qwen4_scratch tests/test_bcq_moe_path_parity
	rm -f tests/test_qwen4_kv_reclaim tests/test_qwen4_gguf_mtp tests/test_spec_pack tests/test_cuda
	rm -rf $(ASAN_DIR) $(TSAN_DIR) $(FUZZ_SMOKE_DIR)

p36_prompt_prefix.o: src/p36_prompt_prefix.c src/p36_prompt_prefix.h src/p36.h
	$(CC) $(CPU_CFLAGS) -c -o $@ src/p36_prompt_prefix.c

tests/test_prompt_prefix: tests/test_prompt_prefix.c p36_prompt_prefix.o src/p36_cli_args.h
	$(CC) $(CPU_CFLAGS) -I. -o $@ $< p36_prompt_prefix.o $(LDLIBS)

tests/test_quality_api: tests/test_quality_api.c tools/gguf-tools/quality-testing/score_openrouter.c src/p36.h src/p36_cli_args.h
	$(CC) $(CPU_CFLAGS) -ffunction-sections -fdata-sections -I. -Wl$(comma)--gc-sections -o $@ $< $(LDLIBS)

test-quality: tests/test_prompt_prefix tests/test_quality_api
	./tests/test_prompt_prefix
	./tests/test_quality_api
	python3 -m unittest discover -s tools/gguf-tools/quality-testing/tests

p36_eval_cases.o: src/p36_eval_cases.c src/p36_eval_cases.h
	$(CC) $(CPU_CFLAGS) -c -o $@ src/p36_eval_cases.c

vulkan/moe_down_route_reduce_tail.spv: vulkan/moe_down_route_reduce.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_ROUTE_TAIL -o $@ $<

vulkan/moe_down_route_reduce_f64.spv: vulkan/moe_down_route_reduce.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_RR_LOCAL=256 -o $@ $<

vulkan/moe_down_route_reduce_tail_f64.spv: vulkan/moe_down_route_reduce.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_ROUTE_TAIL -DP36_RR_LOCAL=256 -o $@ $<

vulkan/moe_gate_up_gemm_t16.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_SLOT_TILE=16u -o $@ $<

vulkan/moe_gate_up_gemm_iq2s_t16.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ2S -DP36_SLOT_TILE=16u -o $@ $<

vulkan/moe_gate_up_gemm_iq3xxs_t16.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ3XXS -DP36_SLOT_TILE=16u -o $@ $<

vulkan/moe_gate_up_gemm_iq3s_t16.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ3S -DP36_SLOT_TILE=16u -o $@ $<

vulkan/moe_gate_up_gemm_q3k_t16.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q3K -DP36_SLOT_TILE=16u -o $@ $<

vulkan/moe_gate_up_gemm_iq2s_iq2xxs_t16.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_MIX_IQ2S_IQ2XXS -DP36_SLOT_TILE=16u -o $@ $<

vulkan/moe_down_gemm_t16.spv: vulkan/moe_down_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_SLOT_TILE=16u -o $@ $<

vulkan/moe_down_gemm_iq2s_t16.spv: vulkan/moe_down_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ2S -DP36_SLOT_TILE=16u -o $@ $<

vulkan/moe_down_gemm_iq3s_t16.spv: vulkan/moe_down_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ3S -DP36_SLOT_TILE=16u -o $@ $<

vulkan/moe_down_gemm_iq3xxs_t16.spv: vulkan/moe_down_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ3XXS -DP36_SLOT_TILE=16u -o $@ $<

vulkan/moe_down_gemm_q3k_t16.spv: vulkan/moe_down_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q3K -DP36_SLOT_TILE=16u -o $@ $<



# Priority-2 routed types: GEMM (32/16-slot) and fused decode builds.
vulkan/moe_gate_up_gemm_q2k.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q2K -o $@ $<

vulkan/moe_gate_up_gemm_q2k_t16.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q2K -DP36_SLOT_TILE=16u -o $@ $<

vulkan/moe_gate_up_f32b_q2k.spv: vulkan/moe_gate_up_kq_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q2K -o $@ $<

vulkan/moe_down_sum_decode_q2k.spv: vulkan/moe_down_kq_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q2K -o $@ $<

vulkan/moe_gate_up_gemm_iq4nl.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ4NL -o $@ $<

vulkan/moe_gate_up_gemm_iq4nl_t16.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ4NL -DP36_SLOT_TILE=16u -o $@ $<

vulkan/moe_down_gemm_iq4nl.spv: vulkan/moe_down_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ4NL -o $@ $<

vulkan/moe_down_gemm_iq4nl_t16.spv: vulkan/moe_down_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ4NL -DP36_SLOT_TILE=16u -o $@ $<

vulkan/moe_gate_up_f32b_iq4nl.spv: vulkan/moe_gate_up_kq_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ4NL -o $@ $<

vulkan/moe_down_sum_decode_iq4nl.spv: vulkan/moe_down_kq_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ4NL -o $@ $<

vulkan/moe_gate_up_gemm_iq2xs.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ2XS -o $@ $<

vulkan/moe_gate_up_gemm_iq2xs_t16.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ2XS -DP36_SLOT_TILE=16u -o $@ $<

vulkan/moe_down_gemm_iq2xs.spv: vulkan/moe_down_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ2XS -o $@ $<

vulkan/moe_down_gemm_iq2xs_t16.spv: vulkan/moe_down_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ2XS -DP36_SLOT_TILE=16u -o $@ $<

vulkan/moe_gate_up_f32b_iq2xs.spv: vulkan/moe_gate_up_kq_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ2XS -o $@ $<

vulkan/moe_down_sum_decode_iq2xs.spv: vulkan/moe_down_kq_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ2XS -o $@ $<

vulkan/moe_gate_up_gemm_iq1s.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ1S -o $@ $<

vulkan/moe_gate_up_gemm_iq1s_t16.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ1S -DP36_SLOT_TILE=16u -o $@ $<

vulkan/moe_down_gemm_iq1s.spv: vulkan/moe_down_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ1S -o $@ $<

vulkan/moe_down_gemm_iq1s_t16.spv: vulkan/moe_down_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ1S -DP36_SLOT_TILE=16u -o $@ $<

vulkan/moe_gate_up_f32b_iq1s.spv: vulkan/moe_gate_up_kq_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ1S -o $@ $<

vulkan/moe_down_sum_decode_iq1s.spv: vulkan/moe_down_kq_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ1S -o $@ $<

# Fused f32 decode pair for routed Q5_K / Q6_K / IQ4_XS (siblings of the Q4_K pair).
vulkan/moe_gate_up_f32b_iq3s.spv: vulkan/moe_gate_up_kq_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ3S_GU -o $@ $<

vulkan/moe_gate_up_f32b_q5k.spv: vulkan/moe_gate_up_kq_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q5K -o $@ $<

vulkan/moe_down_sum_decode_q5k.spv: vulkan/moe_down_kq_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q5K -o $@ $<

vulkan/moe_gate_up_f32b_q6k.spv: vulkan/moe_gate_up_kq_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q6K -o $@ $<

vulkan/moe_down_sum_decode_q6k.spv: vulkan/moe_down_kq_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q6K -o $@ $<

vulkan/moe_gate_up_f32b_iq4xs.spv: vulkan/moe_gate_up_kq_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ4XS -o $@ $<

vulkan/moe_down_sum_decode_iq4xs.spv: vulkan/moe_down_kq_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ4XS -o $@ $<

vulkan/moe_gate_up_f32b_iq3s_r4.spv: vulkan/moe_gate_up_kq_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ3S_GU -DP36_GU_ROWS=4u -o $@ $<

vulkan/moe_gate_up_f32b_q5k_r4.spv: vulkan/moe_gate_up_kq_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q5K -DP36_GU_ROWS=4u -o $@ $<

vulkan/moe_down_sum_decode_q5k_split_r4.spv: vulkan/moe_down_kq_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q5K -DP36_DOWN_SPLIT -DP36_DOWN_ROWS=4u -o $@ $<

vulkan/moe_gate_up_f32b_q6k_r4.spv: vulkan/moe_gate_up_kq_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q6K -DP36_GU_ROWS=4u -o $@ $<

vulkan/moe_down_sum_decode_q6k_split_r4.spv: vulkan/moe_down_kq_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q6K -DP36_DOWN_SPLIT -DP36_DOWN_ROWS=4u -o $@ $<

vulkan/moe_gate_up_f32b_q5k_r4_l16.spv: vulkan/moe_gate_up_kq_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q5K -DP36_GU_ROWS=4u -DP36_KQ_LANE16 -o $@ $<

vulkan/moe_down_sum_decode_q5k_split_r4_l16.spv: vulkan/moe_down_kq_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q5K -DP36_DOWN_SPLIT -DP36_DOWN_ROWS=4u -DP36_KQ_LANE16 -o $@ $<

vulkan/moe_gate_up_f32b_iq4xs_r4.spv: vulkan/moe_gate_up_kq_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ4XS -DP36_GU_ROWS=4u -o $@ $<

vulkan/moe_down_sum_decode_iq4xs_split_r4.spv: vulkan/moe_down_kq_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ4XS -DP36_DOWN_SPLIT -DP36_DOWN_ROWS=4u -o $@ $<

vulkan/moe_gate_up_f32b_q2k_r4.spv: vulkan/moe_gate_up_kq_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q2K -DP36_GU_ROWS=4u -o $@ $<

vulkan/moe_down_sum_decode_q2k_split_r4.spv: vulkan/moe_down_kq_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q2K -DP36_DOWN_SPLIT -DP36_DOWN_ROWS=4u -o $@ $<

vulkan/moe_gate_up_f32b_iq4nl_r4.spv: vulkan/moe_gate_up_kq_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ4NL -DP36_GU_ROWS=4u -o $@ $<

vulkan/moe_down_sum_decode_iq4nl_split_r4.spv: vulkan/moe_down_kq_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ4NL -DP36_DOWN_SPLIT -DP36_DOWN_ROWS=4u -o $@ $<

vulkan/moe_gate_up_f32b_iq2xs_r4.spv: vulkan/moe_gate_up_kq_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ2XS -DP36_GU_ROWS=4u -o $@ $<

vulkan/moe_down_sum_decode_iq2xs_split_r4.spv: vulkan/moe_down_kq_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ2XS -DP36_DOWN_SPLIT -DP36_DOWN_ROWS=4u -o $@ $<

vulkan/moe_gate_up_f32b_iq1s_r4.spv: vulkan/moe_gate_up_kq_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ1S -DP36_GU_ROWS=4u -o $@ $<

vulkan/moe_down_sum_decode_iq1s_split_r4.spv: vulkan/moe_down_kq_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ1S -DP36_DOWN_SPLIT -DP36_DOWN_ROWS=4u -o $@ $<

# Routed K-quant / IQ4_XS prefill GEMMs (32- and 16-slot expert tiles).
vulkan/moe_gate_up_gemm_q80.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q80 -o $@ $<

vulkan/moe_gate_up_gemm_q80_t16.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q80 -DP36_SLOT_TILE=16u -o $@ $<

vulkan/moe_down_gemm_q80.spv: vulkan/moe_down_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q80 -o $@ $<

vulkan/moe_down_gemm_q80_t16.spv: vulkan/moe_down_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q80 -DP36_SLOT_TILE=16u -o $@ $<

vulkan/moe_gate_up_gemm_q4k.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q4K -o $@ $<

vulkan/moe_gate_up_gemm_q4k_t16.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q4K -DP36_SLOT_TILE=16u -o $@ $<

vulkan/moe_down_gemm_q4k.spv: vulkan/moe_down_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q4K -o $@ $<

vulkan/moe_down_gemm_q4k_t16.spv: vulkan/moe_down_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q4K -DP36_SLOT_TILE=16u -o $@ $<

vulkan/moe_gate_up_gemm_q5k.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q5K -o $@ $<

vulkan/moe_gate_up_gemm_q5k_t16.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q5K -DP36_SLOT_TILE=16u -o $@ $<

vulkan/moe_down_gemm_q5k.spv: vulkan/moe_down_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q5K -o $@ $<

vulkan/moe_down_gemm_q5k_t16.spv: vulkan/moe_down_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q5K -DP36_SLOT_TILE=16u -o $@ $<

vulkan/moe_gate_up_gemm_q6k.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q6K -o $@ $<

vulkan/moe_gate_up_gemm_q6k_t16.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q6K -DP36_SLOT_TILE=16u -o $@ $<

vulkan/moe_down_gemm_q6k.spv: vulkan/moe_down_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q6K -o $@ $<

vulkan/moe_down_gemm_q6k_t16.spv: vulkan/moe_down_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_Q6K -DP36_SLOT_TILE=16u -o $@ $<

vulkan/moe_gate_up_gemm_iq4xs.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ4XS -o $@ $<

vulkan/moe_gate_up_gemm_iq4xs_t16.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ4XS -DP36_SLOT_TILE=16u -o $@ $<

vulkan/moe_down_gemm_iq4xs.spv: vulkan/moe_down_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ4XS -o $@ $<

vulkan/moe_down_gemm_iq4xs_t16.spv: vulkan/moe_down_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_MOE_IQ4XS -DP36_SLOT_TILE=16u -o $@ $<

