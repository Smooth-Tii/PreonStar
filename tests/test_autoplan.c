/* Unit tests for src/p36_autoplan.h (CPU-only, zero GPU/engine deps).
 * The Vulkan probe is compiled out under P36_NO_GPU (CPU_CFLAGS), so the
 * probe tests here cover the stub path; p36_auto_choose is pure and takes
 * fabricated hardware/plan facts. */
#define _POSIX_C_SOURCE 200809L
#include "../src/p36_autoplan.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fails, g_total;

#define CHECK(cond, msg) do { \
    g_total++; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        g_fails++; \
    } \
} while (0)

static p36_auto_hw_info make_hw_bc250(void) {
    p36_auto_hw_info hw;
    memset(&hw, 0, sizeof(hw));
    hw.gpu_probe_ok = true;
    hw.uma = true;
    hw.bc250 = true;
    hw.vram_bytes = 15ULL << 30;
    hw.has_f16 = true;
    hw.has_s8 = true;
    hw.has_int_dot = true;
    hw.subgroup_size = 32;
    snprintf(hw.device_name, sizeof(hw.device_name), "AMD BC-250");
    hw.has_mem_available = true;
    hw.mem_available_bytes = 20ULL << 30;
    hw.has_mem_total = true;
    hw.mem_total_bytes = 24ULL << 30;
    return hw;
}

/* Base input: Vulkan BC-250, Qwen4 model with an MTP shard, memory binding
 * below the trained context (max_safe_ctx 65536 < max_ctx_train 262144),
 * candidate plan verdict OK, nothing explicit. */
static void base_input(p36_auto_input *in, const p36_auto_hw_info *hw) {
    memset(in, 0, sizeof(*in));
    in->hw = hw;
    in->model_arch_name = "qwen4exp";
    in->model_has_mtp_shard = true;
    in->model_max_ctx_train = 262144;
    in->plan_has_mem = true;
    in->plan_verdict = P36_MEM_VERDICT_OK;
    in->plan_mem_available_bytes = 20ULL << 30;
    in->plan_headroom_bytes = 512ULL << 20;
    in->plan_total_estimated_bytes = 10ULL << 30;
    in->plan_max_safe_ctx = 65536;
    in->cur_kv_k = P36_MEM_KV_Q8_0;
    in->cur_kv_v = P36_MEM_KV_Q4_0;
    in->cur_mtp_draft = 1;
    in->mtp_candidate = P36_AUTO_MTP_DRAFT_CANDIDATE;
    in->ctx_size = 32768;
}

static void test_kv_sealkv_when_memory_binds(void) {
    p36_auto_hw_info hw = make_hw_bc250();
    p36_auto_input in;
    p36_auto_choices ch;
    base_input(&in, &hw);
    p36_auto_choose(&in, &ch);
    CHECK(ch.kv_k == P36_MEM_KV_SEALKV4, "memory binds: K -> sealkv4");
    CHECK(ch.kv_v == P36_MEM_KV_SEALKV2, "memory binds: V -> sealkv2");
    CHECK(ch.src_kv_k == P36_AUTO_SRC_AUTO && ch.src_kv_v == P36_AUTO_SRC_AUTO,
          "memory binds: KV src auto");

    /* No bind: max safe ctx reaches the trained context -> defaults kept. */
    base_input(&in, &hw);
    in.plan_max_safe_ctx = 262144;
    p36_auto_choose(&in, &ch);
    CHECK(ch.kv_k == P36_MEM_KV_Q8_0 && ch.kv_v == P36_MEM_KV_Q4_0,
          "no bind: default KV kept");
    CHECK(ch.src_kv_k == P36_AUTO_SRC_DEFAULT, "no bind: KV src default");

    /* Explicit K blocks the pair (SealKV needs both sides). */
    base_input(&in, &hw);
    in.kv_k_explicit = true;
    in.cur_kv_k = P36_MEM_KV_F16;
    p36_auto_choose(&in, &ch);
    CHECK(ch.kv_k == P36_MEM_KV_F16 && ch.src_kv_k == P36_AUTO_SRC_EXPLICIT,
          "explicit K honored");
    CHECK(ch.kv_v == P36_MEM_KV_Q4_0 && ch.src_kv_v == P36_AUTO_SRC_DEFAULT,
          "V stays default when K explicit");

    base_input(&in, &hw);
    in.kv_v_explicit = true;
    p36_auto_choose(&in, &ch);
    CHECK(ch.kv_k == P36_MEM_KV_Q8_0 && ch.kv_v == P36_MEM_KV_Q4_0,
          "explicit V blocks sealkv pair");
}

static void test_kv_sealkv_gates(void) {
    p36_auto_hw_info hw = make_hw_bc250();
    p36_auto_input in;
    p36_auto_choices ch;

    base_input(&in, &hw);
    in.is_cpu = true;
    p36_auto_choose(&in, &ch);
    CHECK(ch.kv_k == P36_MEM_KV_Q8_0, "CPU backend: no sealkv");

    base_input(&in, &hw);
    in.ssd_streaming = true;
    p36_auto_choose(&in, &ch);
    CHECK(ch.kv_k == P36_MEM_KV_Q8_0, "ssd streaming: no sealkv");

    base_input(&in, &hw);
    in.quality = true;
    p36_auto_choose(&in, &ch);
    CHECK(ch.kv_k == P36_MEM_KV_Q8_0, "--quality: no sealkv");

    base_input(&in, &hw);
    in.strict_parity_env = true;
    p36_auto_choose(&in, &ch);
    CHECK(ch.kv_k == P36_MEM_KV_Q8_0, "strict parity env: no sealkv");

    base_input(&in, &hw);
    hw.has_f16 = false;
    p36_auto_choose(&in, &ch);
    CHECK(ch.kv_k == P36_MEM_KV_Q8_0, "no f16 shaders: no sealkv");
    hw.has_f16 = true;

    base_input(&in, &hw);
    in.model_arch_name = "inkling2_loop";
    p36_auto_choose(&in, &ch);
    CHECK(ch.kv_k == P36_MEM_KV_Q8_0, "non-Qwen4 arch: no sealkv");

    base_input(&in, &hw);
    hw.gpu_probe_ok = false;
    p36_auto_choose(&in, &ch);
    CHECK(ch.kv_k == P36_MEM_KV_Q8_0, "probe failed: no sealkv");
    hw.gpu_probe_ok = true;

    base_input(&in, &hw);
    in.plan_has_mem = false;
    p36_auto_choose(&in, &ch);
    CHECK(ch.kv_k == P36_MEM_KV_Q8_0, "no meminfo: no sealkv");

    /* max_safe_ctx 0 (cannot fit the minimum) still counts as binding. */
    base_input(&in, &hw);
    in.plan_max_safe_ctx = 0;
    p36_auto_choose(&in, &ch);
    CHECK(ch.kv_k == P36_MEM_KV_SEALKV4, "max_safe_ctx 0: sealkv tried");

    CHECK(p36_auto_arch_is_qwen4("qwen4exp"), "arch qwen4exp");
    CHECK(p36_auto_arch_is_qwen4("qwen4_moe"), "arch qwen4_moe");
    CHECK(!p36_auto_arch_is_qwen4("qwen35moe"), "arch qwen35moe not qwen4");
    CHECK(!p36_auto_arch_is_qwen4("clover_moe"), "arch clover_moe not qwen4");
    CHECK(!p36_auto_arch_is_qwen4(NULL), "arch NULL");
    CHECK(!p36_auto_arch_is_qwen4(""), "arch empty");
}

static void test_prefill_chunk_rules(void) {
    p36_auto_hw_info hw = make_hw_bc250();
    p36_auto_input in;
    p36_auto_choices ch;

    /* Verdict OK: engine default kept (0 = engine auto-resolves). */
    base_input(&in, &hw);
    p36_auto_choose(&in, &ch);
    CHECK(ch.prefill_chunk == 0 && ch.src_prefill == P36_AUTO_SRC_DEFAULT,
          "verdict OK: prefill engine default");

    /* TIGHT / LIKELY OOM on Vulkan: 512 to halve scratch. */
    base_input(&in, &hw);
    in.plan_verdict = P36_MEM_VERDICT_TIGHT;
    p36_auto_choose(&in, &ch);
    CHECK(ch.prefill_chunk == P36_AUTO_PREFILL_CHUNK_TIGHT &&
          ch.src_prefill == P36_AUTO_SRC_AUTO, "TIGHT: prefill 512 auto");

    base_input(&in, &hw);
    in.plan_verdict = P36_MEM_VERDICT_LIKELY_OOM;
    p36_auto_choose(&in, &ch);
    CHECK(ch.prefill_chunk == P36_AUTO_PREFILL_CHUNK_TIGHT, "OOM: prefill 512 auto");

    /* Explicit wins over the pressure rule. */
    base_input(&in, &hw);
    in.plan_verdict = P36_MEM_VERDICT_TIGHT;
    in.prefill_explicit = true;
    in.cur_prefill_chunk = 1024;
    p36_auto_choose(&in, &ch);
    CHECK(ch.prefill_chunk == 1024 && ch.src_prefill == P36_AUTO_SRC_EXPLICIT,
          "explicit prefill honored under pressure");

    /* Env var wins over --auto. */
    base_input(&in, &hw);
    in.plan_verdict = P36_MEM_VERDICT_TIGHT;
    in.prefill_env_set = true;
    p36_auto_choose(&in, &ch);
    CHECK(ch.prefill_chunk == 0 && ch.src_prefill == P36_AUTO_SRC_EXPLICIT,
          "prefill env honored");

    /* CPU backend never takes the pressure rule. */
    base_input(&in, &hw);
    in.is_cpu = true;
    in.plan_verdict = P36_MEM_VERDICT_TIGHT;
    p36_auto_choose(&in, &ch);
    CHECK(ch.prefill_chunk == 0 && ch.src_prefill == P36_AUTO_SRC_DEFAULT,
          "CPU: prefill default under pressure");
}

static void test_mtp_draft_rules(void) {
    p36_auto_hw_info hw = make_hw_bc250();
    p36_auto_input in;
    p36_auto_choices ch;

    /* Shard + candidate plan OK -> adopt the candidate depth. */
    base_input(&in, &hw);
    p36_auto_choose(&in, &ch);
    CHECK(ch.mtp_draft == P36_AUTO_MTP_DRAFT_CANDIDATE && ch.src_mtp == P36_AUTO_SRC_AUTO,
          "shard + OK: mtp candidate adopted");

    /* Shard but the candidate plan is TIGHT -> stay off. */
    base_input(&in, &hw);
    in.plan_verdict = P36_MEM_VERDICT_TIGHT;
    p36_auto_choose(&in, &ch);
    CHECK(ch.mtp_draft == 1 && ch.src_mtp == P36_AUTO_SRC_DEFAULT,
          "shard + TIGHT: mtp stays off");

    /* No shard and no --mtp -> stay off even when the plan is OK. */
    base_input(&in, &hw);
    in.model_has_mtp_shard = false;
    p36_auto_choose(&in, &ch);
    CHECK(ch.mtp_draft == 1 && ch.src_mtp == P36_AUTO_SRC_DEFAULT,
          "no shard: mtp stays off");

    /* --mtp FILE counts as MTP-capable. */
    base_input(&in, &hw);
    in.model_has_mtp_shard = false;
    in.mtp_path_set = true;
    p36_auto_choose(&in, &ch);
    CHECK(ch.mtp_draft == P36_AUTO_MTP_DRAFT_CANDIDATE, "--mtp path: candidate adopted");

    /* Explicit wins. */
    base_input(&in, &hw);
    in.mtp_draft_explicit = true;
    in.cur_mtp_draft = 5;
    p36_auto_choose(&in, &ch);
    CHECK(ch.mtp_draft == 5 && ch.src_mtp == P36_AUTO_SRC_EXPLICIT,
          "explicit mtp-draft honored");
}

static void test_ctx_rules(void) {
    p36_auto_hw_info hw = make_hw_bc250();
    p36_auto_input in;
    p36_auto_choices ch;

    /* No --ctx at all: --auto resolves ctx (implies --ctx auto). */
    base_input(&in, &hw);
    p36_auto_choose(&in, &ch);
    CHECK(ch.ctx_resolve && ch.src_ctx == P36_AUTO_SRC_AUTO,
          "no --ctx: auto resolves");

    /* Explicit --ctx N: honored, not resolved. */
    base_input(&in, &hw);
    in.ctx_explicit = true;
    in.ctx_size = 8192;
    p36_auto_choose(&in, &ch);
    CHECK(!ch.ctx_resolve && ch.src_ctx == P36_AUTO_SRC_EXPLICIT && ch.ctx_resolve == false,
          "explicit --ctx N honored");

    /* Explicit --ctx auto: resolved, but the source is the explicit flag. */
    base_input(&in, &hw);
    in.ctx_explicit = true;
    in.ctx_auto = true;
    p36_auto_choose(&in, &ch);
    CHECK(ch.ctx_resolve && ch.src_ctx == P36_AUTO_SRC_EXPLICIT,
          "explicit --ctx auto resolved");
}

static void test_probe_stub(void) {
    p36_auto_hw_info hw;
    /* CPU-only build (P36_NO_GPU): a wanted GPU probe fails cleanly. */
    p36_auto_probe(&hw, true);
    CHECK(!hw.gpu_probe_ok, "P36_NO_GPU: gpu probe not ok");
    CHECK(hw.probe_err[0] != '\0', "P36_NO_GPU: probe err set");
    CHECK(!hw.is_cpu, "P36_NO_GPU: is_cpu not forced");

    /* No GPU wanted: CPU marker set, no error. */
    p36_auto_probe(&hw, false);
    CHECK(hw.is_cpu && !hw.gpu_probe_ok && hw.probe_err[0] == '\0',
          "want_gpu=false: cpu marker");

    /* Host memory is always probed from /proc/meminfo on Linux. */
    p36_mem_info mi;
    if (p36_mem_read_proc(&mi) && mi.has_mem_available) {
        /* Other processes move MemAvailable between the two reads, so look for one equal pair. */
        bool same = false;
        for (int i = 0; i < 100 && !same; i++) {
            p36_auto_probe(&hw, false);
            same = hw.has_mem_available && hw.mem_available_bytes == mi.mem_available_bytes;
            if (!same) p36_mem_read_proc(&mi);
        }
        CHECK(same, "probe fills MemAvailable");
    }
}

static void test_readout_print(void) {
    p36_auto_hw_info hw = make_hw_bc250();
    p36_auto_input in;
    p36_auto_choices ch;
    base_input(&in, &hw);
    p36_auto_choose(&in, &ch);

    p36_mem_plan final;
    memset(&final, 0, sizeof(final));
    final.has_mem = true;
    final.mem.has_mem_available = true;
    final.mem.mem_available_bytes = 20ULL << 30;
    final.resolved_ctx = 131072;
    final.total_estimated_bytes = 12ULL << 30;
    final.safety_headroom_bytes = 512ULL << 20;

    char *buf = NULL;
    size_t buflen = 0;
    FILE *fp = open_memstream(&buf, &buflen);
    CHECK(fp != NULL, "open_memstream");
    if (!fp) return;
    p36_auto_print_readout(fp, &in, &ch, &final);
    fclose(fp);

    CHECK(buf && strstr(buf, "--auto"), "readout has --auto header");
    CHECK(buf && strstr(buf, "AMD BC-250"), "readout names the GPU");
    CHECK(buf && strstr(buf, "cache-type-k"), "readout has cache-type-k");
    CHECK(buf && strstr(buf, "sealkv4"), "readout shows sealkv4");
    CHECK(buf && strstr(buf, "sealkv2"), "readout shows sealkv2");
    CHECK(buf && strstr(buf, "prefill-chunk"), "readout has prefill-chunk");
    CHECK(buf && strstr(buf, "mtp-draft"), "readout has mtp-draft");
    CHECK(buf && strstr(buf, "131072 tokens"), "readout shows resolved ctx");
    CHECK(buf && strstr(buf, "MemAvailable="), "readout shows MemAvailable");
    CHECK(buf && strstr(buf, "headroom=512 MiB)"), "readout ctx line is not truncated");
    CHECK(buf && strstr(buf, "(auto:"), "readout tags auto choices");
    free(buf);

    /* Explicit ctx readout path. */
    base_input(&in, &hw);
    in.ctx_explicit = true;
    in.ctx_size = 8192;
    p36_auto_choose(&in, &ch);
    buf = NULL;
    buflen = 0;
    fp = open_memstream(&buf, &buflen);
    CHECK(fp != NULL, "open_memstream 2");
    if (!fp) return;
    p36_auto_print_readout(fp, &in, &ch, NULL);
    fclose(fp);
    CHECK(buf && strstr(buf, "8192 tokens"), "readout shows explicit ctx");
    CHECK(buf && strstr(buf, "(explicit:"), "readout tags explicit choices");
    free(buf);

    /* Probe-failed readout path. */
    base_input(&in, &hw);
    hw.gpu_probe_ok = false;
    snprintf(hw.probe_err, sizeof(hw.probe_err), "no Vulkan physical devices");
    p36_auto_choose(&in, &ch);
    buf = NULL;
    buflen = 0;
    fp = open_memstream(&buf, &buflen);
    CHECK(fp != NULL, "open_memstream 3");
    if (!fp) return;
    p36_auto_print_readout(fp, &in, &ch, NULL);
    fclose(fp);
    CHECK(buf && strstr(buf, "probe failed"), "readout notes probe failure");
    free(buf);

    CHECK(!strcmp(p36_auto_src_name(P36_AUTO_SRC_AUTO), "auto"), "src name auto");
    CHECK(!strcmp(p36_auto_src_name(P36_AUTO_SRC_EXPLICIT), "explicit"), "src name explicit");
    CHECK(!strcmp(p36_auto_src_name(P36_AUTO_SRC_DEFAULT), "default"), "src name default");
}

int main(void) {
    test_kv_sealkv_when_memory_binds();
    test_kv_sealkv_gates();
    test_prefill_chunk_rules();
    test_mtp_draft_rules();
    test_ctx_rules();
    test_probe_stub();
    test_readout_print();
    if (g_fails) {
        fprintf(stderr, "test_autoplan: %d/%d checks FAILED\n", g_fails, g_total);
        return 1;
    }
    printf("test_autoplan: ok (%d checks)\n", g_total);
    return 0;
}
