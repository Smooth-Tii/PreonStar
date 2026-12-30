# Experimental pool (docs/exp/README.md). The Makefile reads this file once, after its lists of objects and source fragments.
# It only adds rules, list entries and prerequisites. No rule of the Makefile is replaced.
ifeq ($(P36_EXPERIMENTAL_POOL),1)

GPU_CFLAGS += -DP36_EXPERIMENTAL_POOL -Isrc/exp -Isrc/exp/pool
P36X_CFLAGS := $(GPU_CFLAGS)
P36X_HDRS := $(wildcard src/exp/*.h src/exp/pool/*.h) src/p36.h src/p36_rpc.h src/core/p36_rpc_boundary.h src/p36_qstage_pick.h
# the kernels of the Gyro experts, src/exp/qfn
P36X_SPV := $(addprefix vulkan/exp/,hadamard_f32.spv moe_tiles_512.spv pf_x16.spv moe_gate_up_tqk6_rp_decode_h32.spv \
	moe_down_tqk7_rp_decode.spv qfn_pf_expert_rows_gate_up.spv qfn_pf_expert_rows_down.spv)
P36X_GLSL := $(wildcard vulkan/exp/*.glsl vulkan/exp/*.inc)
P36X_QFN := $(wildcard src/exp/qfn/*) vulkan/exp/trellis_codebook.inc
p36_gpu_core.o: src/exp/p36x_core.h src/exp/p36x_hook.h $(P36X_QFN)
p36_vulkan.o: src/exp/p36x_vk.h src/exp/p36x_hook.h $(P36X_QFN) $(P36X_SPV)

vulkan/exp/qfn_pf_expert_rows_gate_up.spv: vulkan/exp/qfn_pf_expert_rows.comp $(P36X_GLSL)
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<
vulkan/exp/qfn_pf_expert_rows_down.spv: vulkan/exp/qfn_pf_expert_rows.comp $(P36X_GLSL)
	$(GLSLC) -O --target-env=vulkan1.1 -DP36_ROWS_DOWN -o $@ $<
vulkan/exp/%.spv: vulkan/exp/%.comp $(P36X_GLSL)
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

P36X_TESTS := tests/test_qstage_wire tests/test_qstage_worker

p36_qstage.o: src/exp/pool/p36_qstage.c $(P36X_HDRS)
	$(CC) $(P36X_CFLAGS) -c -o $@ $<

qstage_stand_in.o: src/exp/pool/qstage_stand_in.c $(P36X_HDRS)
	$(CC) $(P36X_CFLAGS) -c -o $@ $<

p36-qstage: p36_qstage.o qstage_stand_in.o p36_rpc.o
	$(CC) $(P36X_CFLAGS) -o $@ $^ $(LDLIBS)

$(P36X_TESTS): tests/%: tests/exp/%.c p36_rpc.o $(P36X_HDRS)
	$(CC) $(P36X_CFLAGS) -o $@ $< p36_rpc.o $(LDLIBS)

# --gpu and --speed need a GPU, no model: docs/exp/README.md
tests/test_qfn_experts: tests/exp/test_qfn_experts.c $(P36X_QFN) vulkan/exp/qfn_pf_rows_index.glsl p36_ssd.o p36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(P36X_CFLAGS) -o $@ $(filter %.c %.o,$^) $(GPU_LDLIBS)

all: p36-qstage

# make check stays with the tests of the main tree
.PHONY: check-exp p36x-clean
check-exp: p36-qstage tests/test_qfn_experts $(P36X_TESTS)
	./tests/test_qstage_wire
	./tests/test_qstage_worker ./p36-qstage
	./tests/test_qfn_experts

clean: p36x-clean
p36x-clean:
	rm -f p36-qstage tests/test_qfn_experts $(P36X_TESTS) $(P36X_SPV)

endif
