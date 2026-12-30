# Experimental pool (docs/exp/README.md). The Makefile reads this file once, after its lists of objects and source fragments.
# It only adds rules, list entries and prerequisites. No rule of the Makefile is replaced.
ifeq ($(P36_EXPERIMENTAL_POOL),1)

GPU_CFLAGS += -DP36_EXPERIMENTAL_POOL -Isrc/exp -Isrc/exp/pool
P36X_CFLAGS := $(GPU_CFLAGS)
P36X_POOL := src/exp/pool/pool_stage.inc src/exp/pool/pool_client.inc src/exp/pool/pool_chain.inc
p36_gpu_core.o: src/exp/p36x_core.h src/exp/p36x_hook.h src/exp/p36x.h src/exp/pool/p36_qstage_proto_v3.h $(P36X_POOL)
p36_server.o p36_test.o p36_llama_test.o tests/test_server_decode: src/exp/p36x_server.h src/exp/p36x_hook.h src/exp/p36x.h src/exp/pool/pool_server.inc
p36_rpc.o: src/exp/pool/pool_awake.h src/exp/pool/pool_awake.inc src/exp/p36x_hook.h
P36X_HDRS := $(wildcard src/exp/*.h src/exp/pool/*.h) src/p36.h src/p36_rpc.h src/core/p36_rpc_boundary.h src/p36_qstage_pick.h
# the kernels of the QFN layers, src/exp/qfn
P36X_SPV := $(addprefix vulkan/exp/,hadamard_f32.spv moe_tiles_512.spv pf_x16.spv moe_gate_up_tqk6_rp_decode_h32.spv \
	moe_down_tqk7_rp_decode.spv qfn_pf_expert_rows_gate_up.spv qfn_pf_expert_rows_down.spv \
	qfn_dense_decode_q5k_r4.spv qfn_dense_decode_q5k_r1.spv qfn_dense_decode_q5k_pair.spv qfn_dense_decode_q5k_swiglu.spv \
	qfn_dense_decode_q6k_r4.spv qfn_dense_decode_q6k_r1.spv matmul_q8_0_r4.spv dense_q5k_mmq_t8.spv dense_q6k_mmq_t32.spv \
	matmul_q8_0_mm_t8.spv qfn_hc.spv qfn_hc_collapse.spv qfn_ngram.spv qfn_delta_step.spv qfn_norm_gate.spv qfn_index.spv \
	qfn_index_score_1.spv qfn_index_score.spv qfn_select.spv qfn_select_radix.spv qfn_select_wide.spv kv_store_q8.spv \
	qfn_attn_split.spv qfn_attn_join.spv qfn_attn_rows.spv qfn_router_pair.spv router_topk_512.spv)
P36X_GLSL := $(wildcard vulkan/exp/*.glsl vulkan/exp/*.inc) vulkan/p36_wg_reduce.glsl
P36X_QFN := $(wildcard src/exp/qfn/*) vulkan/exp/trellis_codebook.inc
p36_gpu_core.o: $(P36X_QFN)
p36_vulkan.o: src/exp/p36x_vk.h src/exp/p36x_hook.h $(P36X_QFN) $(P36X_SPV)

vulkan/exp/qfn_pf_expert_rows_gate_up.spv: vulkan/exp/qfn_pf_expert_rows.comp $(P36X_GLSL)
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<
vulkan/exp/qfn_pf_expert_rows_down.spv: vulkan/exp/qfn_pf_expert_rows.comp $(P36X_GLSL)
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_ROWS_DOWN -o $@ $<
# name:options, several builds of one source
P36X_DENSE := q5k_r4:-DP36_ROWS=4 q5k_r1:-DP36_ROWS=1 q5k_pair:-DP36_ROWS=1,-DP36_PAIR q5k_swiglu:-DP36_SWIGLU \
	q6k_r4:-DP36_ROWS=4,-DP36_Q6K q6k_r1:-DP36_ROWS=1,-DP36_Q6K
P36X_COMMA := ,
define P36X_DENSE_RULE
vulkan/exp/qfn_dense_decode_$(1).spv: vulkan/exp/qfn_dense_decode.comp $$(P36X_GLSL)
	$$(GLSLC) -O --target-env=vulkan1.1 $(2) -o $$@ $$<
endef
$(foreach d,$(P36X_DENSE),$(eval $(call P36X_DENSE_RULE,$(word 1,$(subst :, ,$(d))),$(subst $(P36X_COMMA), ,$(word 2,$(subst :, ,$(d)))))))
vulkan/exp/qfn_select_radix.spv: vulkan/exp/qfn_select.comp $(P36X_GLSL)
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_RADIX -o $@ $<
vulkan/exp/%.spv: vulkan/exp/%.comp $(P36X_GLSL)
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

P36X_TESTS := tests/test_pool_awake tests/test_qstage_wire tests/test_qstage_worker tests/test_pool_chain

p36_qstage.o: src/exp/pool/p36_qstage.c $(P36X_HDRS)
	$(CC) $(P36X_CFLAGS) -c -o $@ $<

qstage_stand_in.o: src/exp/pool/qstage_stand_in.c $(P36X_HDRS)
	$(CC) $(P36X_CFLAGS) -c -o $@ $<

p36-qstage: p36_qstage.o p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(P36X_CFLAGS) -o $@ $^ $(GPU_LDLIBS)

# the same worker with a stand-in for the engine: no GPU and no model
tests/p36-qstage-stand-in: p36_qstage.o qstage_stand_in.o p36_rpc.o
	$(CC) $(P36X_CFLAGS) -o $@ $^ $(LDLIBS)

# they need a GPU and a model: tests/exp/pool_one_board.sh, docs/exp/README.md
tests/pool_text tests/qfn_layers: tests/%: tests/exp/%.c p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS) $(P36X_HDRS)
	$(CC) $(P36X_CFLAGS) -o $@ $(filter-out %.h,$^) $(GPU_LDLIBS)

$(P36X_TESTS): tests/%: tests/exp/%.c p36_rpc.o $(P36X_HDRS)
	$(CC) $(P36X_CFLAGS) -o $@ $(filter %.c %.o,$^) $(LDLIBS)
tests/test_pool_chain: qstage_stand_in.o src/exp/pool/pool_chain.inc

# --gpu and --speed need a GPU, no model: docs/exp/README.md
tests/test_qfn_experts: tests/exp/test_qfn_experts.c $(P36X_QFN) vulkan/exp/qfn_pf_rows_index.glsl p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(P36X_CFLAGS) -o $@ $(filter %.c %.o,$^) $(GPU_LDLIBS)
tests/test_qfn_kernels: tests/exp/test_qfn_kernels.c $(P36X_QFN) p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(P36X_CFLAGS) -o $@ $(filter %.c %.o,$^) $(GPU_LDLIBS)

tests/test_qfn_model: tests/exp/test_qfn_model.c src/p36.c $(CORE_INCS) $(wildcard src/exp/*.h src/exp/pool/*) $(P36X_QFN) p36_ssd.o p36_prompt_prefix.o $(filter-out p36_gpu_core.o,$(CORE_OBJS))
	$(CC) $(P36X_CFLAGS) -O0 -o $@ $< $(filter %.o,$^) $(GPU_LDLIBS)

all: p36-qstage
install: p36x-install
p36x-install: p36-qstage $(P36X_SPV)
	install -d $(DESTDIR)$(P36_LIBDIR)/vulkan/exp $(DESTDIR)$(BINDIR)
	install -m755 p36-qstage $(DESTDIR)$(P36_LIBDIR)/
	install -m644 $(P36X_SPV) $(DESTDIR)$(P36_LIBDIR)/vulkan/exp/
	ln -sf $(P36_LIBDIR)/p36-qstage $(DESTDIR)$(BINDIR)/p36-qstage

# make check stays with the tests of the main tree
.PHONY: check-exp p36x-clean p36x-install
check-exp: p36-qstage tests/pool_text tests/qfn_layers tests/test_qfn_experts tests/test_qfn_kernels tests/test_qfn_model tests/p36-qstage-stand-in $(P36X_TESTS)
	./tests/test_pool_awake
	./tests/test_qstage_wire
	./tests/test_qstage_worker ./tests/p36-qstage-stand-in
	./tests/test_pool_chain ./tests/p36-qstage-stand-in
	P36_RPC_SPIN_US=0 ./tests/test_pool_chain ./tests/p36-qstage-stand-in
	./tests/test_qfn_experts
	./tests/test_qfn_kernels
	./tests/test_qfn_model

clean: p36x-clean
p36x-clean:
	rm -f p36-qstage tests/p36-qstage-stand-in tests/pool_text tests/qfn_layers tests/test_qfn_experts tests/test_qfn_kernels tests/test_qfn_model $(P36X_TESTS) $(P36X_SPV)

endif
