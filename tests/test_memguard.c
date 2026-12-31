/* Unit tests for src/p36_memguard.h (CPU-only, zero GPU/engine deps). */
#define _POSIX_C_SOURCE 200809L
#include "../src/p36_memguard.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_fails, g_total;

#define CHECK(cond, msg) do { \
    g_total++; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        g_fails++; \
    } \
} while (0)

static bool write_zeros(const char *path, size_t bytes) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return false;
    if (bytes > 0) {
        if (fseek(fp, (long)(bytes - 1), SEEK_SET) != 0 || fputc(0, fp) == EOF) {
            fclose(fp);
            return false;
        }
    }
    return fclose(fp) == 0;
}

static bool write_text(const char *path, const char *text) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return false;
    size_t n = strlen(text);
    bool ok = fwrite(text, 1, n, fp) == n;
    if (fclose(fp) != 0) ok = false;
    return ok;
}

static void write_le32(FILE *fp, uint32_t v) {
    uint8_t b[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
    fwrite(b, 1, 4, fp);
}

static void write_le64(FILE *fp, uint64_t v) {
    uint8_t b[8];
    for (int i = 0; i < 8; i++) b[i] = (uint8_t)(v >> (8 * i));
    fwrite(b, 1, 8, fp);
}

static void test_meminfo_parsing(void) {
    const char *sample =
        "MemTotal:       16384000 kB\n"
        "MemFree:         1024000 kB\n"
        "MemAvailable:   12288000 kB\n"
        "Buffers:          123456 kB\n"
        "SwapTotal:       4194304 kB\n"
        "SwapFree:        3145728 kB\n";
    p36_mem_info info;
    CHECK(p36_mem_parse_meminfo(sample, &info), "parse valid /proc/meminfo");
    CHECK(info.has_mem_total && info.mem_total_bytes == 16384000ULL * 1024ULL, "MemTotal bytes");
    CHECK(info.has_mem_available && info.mem_available_bytes == 12288000ULL * 1024ULL, "MemAvailable bytes");
    CHECK(info.has_swap_total && info.swap_total_bytes == 4194304ULL * 1024ULL, "SwapTotal bytes");
    CHECK(info.has_swap_free && info.swap_free_bytes == 3145728ULL * 1024ULL, "SwapFree bytes");

    /* CRLF and missing SwapTotal */
    const char *crlf = "MemAvailable: 524288 kB\r\nMemTotal: 1048576 kB\r\n";
    CHECK(p36_mem_parse_meminfo(crlf, &info), "parse CRLF meminfo");
    CHECK(info.mem_available_bytes == 524288ULL * 1024ULL, "CRLF MemAvailable");
    CHECK(info.mem_total_bytes == 1048576ULL * 1024ULL, "CRLF MemTotal");
    CHECK(!info.has_swap_total && !info.has_swap_free, "missing swap flags false");

    /* Malformed inputs */
    CHECK(!p36_mem_parse_meminfo(NULL, &info), "NULL text rejected");
    CHECK(!p36_mem_parse_meminfo("", &info), "empty text rejected");
    CHECK(!p36_mem_parse_meminfo("MemTotal: 1000 kB\n", NULL), "NULL out rejected");
    CHECK(!p36_mem_parse_meminfo("MemTotal: 1000 kB\nMemFree: 500 kB\n", &info), "missing MemAvailable fails");
    CHECK(!p36_mem_parse_meminfo("MemAvailable: -100 kB\n", &info), "negative MemAvailable rejected");
    CHECK(!p36_mem_parse_meminfo("MemAvailable: abc kB\n", &info), "non-numeric MemAvailable rejected");
    CHECK(!p36_mem_parse_meminfo("MemAvailable: 100 bananas\n", &info), "bad unit rejected");
    CHECK(!p36_mem_parse_meminfo("MemAvailable: 100 kB extra\n", &info), "trailing garbage rejected");
    CHECK(!p36_mem_parse_meminfo("MemAvailable: 184467440737095516150 kB\n", &info), "overflow rejected");

    /* Live /proc/meminfo on Linux */
    if (access("/proc/meminfo", R_OK) == 0) {
        p36_mem_info live;
        CHECK(p36_mem_read_proc(&live), "live /proc/meminfo read succeeds");
        CHECK(live.has_mem_total && live.mem_total_bytes > 0, "live MemTotal > 0");
        CHECK(live.has_mem_available && live.mem_available_bytes > 0, "live MemAvailable > 0");
    }
}

static void test_guard_threshold_and_routes(void) {
    CHECK(p36_mem_guard_mib_from_env(NULL) == 256u, "default guard 256 MiB");
    CHECK(p36_mem_guard_mib_from_env("") == 256u, "empty env -> default 256 MiB");
    CHECK(p36_mem_guard_mib_from_env("0") == 0u, "0 disables guard");
    CHECK(p36_mem_guard_mib_from_env("512") == 512u, "512 MiB parsed");
    CHECK(p36_mem_guard_mib_from_env("-10") == 256u, "negative env -> default");
    CHECK(p36_mem_guard_mib_from_env("256mb") == 256u, "trailing chars -> default");
    CHECK(p36_mem_guard_mib_from_env("nope") == 256u, "non-numeric -> default");
    CHECK(p36_mem_guard_mib_from_env("999999999999") == 256u, "huge env -> default");

    setenv("P36_MEM_GUARD_MIB", "400", 1);
    CHECK(p36_mem_guard_resolve_mib(-1) == 400u, "env overrides default when cli=-1");
    CHECK(p36_mem_guard_resolve_mib(0) == 0u, "cli 0 overrides env to disable");
    CHECK(p36_mem_guard_resolve_mib(128) == 128u, "cli N overrides env");
    unsetenv("P36_MEM_GUARD_MIB");
    CHECK(p36_mem_guard_resolve_mib(-1) == 256u, "unset env restores 256 MiB");

    p36_mem_info low = {
        .mem_total_bytes = 16ULL << 30,
        .mem_available_bytes = 128ULL << 20,
        .has_mem_total = true,
        .has_mem_available = true,
    };
    p36_mem_info exact = low;
    exact.mem_available_bytes = 256ULL << 20;

    CHECK(!p36_mem_guard_ok(&low, 256ULL << 20), "128 MiB < 256 MiB fails");
    CHECK(p36_mem_guard_ok(&exact, 256ULL << 20), "256 MiB >= 256 MiB passes");
    CHECK(p36_mem_guard_ok(&low, 0), "guard=0 disables check");
    CHECK(!p36_mem_guard_ok(NULL, 256ULL << 20), "NULL info fails when guard > 0");

    char err[160] = {0};
    const uint64_t g256 = 256ULL << 20;
    CHECK(!p36_mem_guard_check_request("POST", "/v1/chat/completions", &low, g256, err, sizeof(err)),
          "rejects /v1/chat/completions under guard");
    CHECK(strstr(err, "128 MiB available < 256 MiB guard") != NULL, "503 message includes MiB values");
    CHECK(!p36_mem_guard_check_request("POST", "/v1/responses", &low, g256, err, sizeof(err)),
          "rejects /v1/responses under guard");
    CHECK(!p36_mem_guard_check_request("POST", "/v1/completions", &low, g256, err, sizeof(err)),
          "rejects /v1/completions under guard");
    CHECK(!p36_mem_guard_check_request("POST", "/v1/messages", &low, g256, err, sizeof(err)),
          "rejects /v1/messages under guard");
    CHECK(p36_mem_guard_check_request("POST", "/v1/chat/completions", &low, 0, err, sizeof(err)),
          "guard=0 allows /v1/chat/completions even at 128 MiB");

    /* Monitoring/health/preflight routes must NEVER be blocked even with 0 MiB available */
    p36_mem_info zero = { .mem_available_bytes = 0, .has_mem_available = true };
    CHECK(p36_mem_guard_check_request("GET", "/health", &zero, g256, err, sizeof(err)), "GET /health never blocked");
    CHECK(p36_mem_guard_check_request("GET", "/v1/health", &zero, g256, err, sizeof(err)), "GET /v1/health never blocked");
    CHECK(p36_mem_guard_check_request("GET", "/metrics", &zero, g256, err, sizeof(err)), "GET /metrics never blocked");
    CHECK(p36_mem_guard_check_request("GET", "/slots", &zero, g256, err, sizeof(err)), "GET /slots never blocked");
    CHECK(p36_mem_guard_check_request("GET", "/v1/models", &zero, g256, err, sizeof(err)), "GET /v1/models never blocked");
    CHECK(p36_mem_guard_check_request("OPTIONS", "/v1/chat/completions", &zero, g256, err, sizeof(err)), "OPTIONS never blocked");
}

static void test_bcq_and_gguf_plan(void) {
    char tmpdir[] = "/tmp/p36-memguard-test-XXXXXX";
    CHECK(mkdtemp(tmpdir) != NULL, "create temp dir");

    /* 1. Synthetic BCQ dir with ple_ngram.bin + embed_tokens + mtp.safetensors */
    char bcqdir[256], p_json[320], p_trunk[320], p_exp[320], p_head[320], p_mtp[320], p_ple[320];
    snprintf(bcqdir, sizeof(bcqdir), "%s/bcq", tmpdir);
    CHECK(mkdir(bcqdir, 0755) == 0, "mkdir bcq");
    snprintf(p_json, sizeof(p_json), "%s/bcq.json", bcqdir);
    snprintf(p_trunk, sizeof(p_trunk), "%s/trunk.safetensors", bcqdir);
    snprintf(p_exp, sizeof(p_exp), "%s/experts_00.safetensors", bcqdir);
    snprintf(p_head, sizeof(p_head), "%s/head.safetensors", bcqdir);
    snprintf(p_mtp, sizeof(p_mtp), "%s/mtp.safetensors", bcqdir);
    snprintf(p_ple, sizeof(p_ple), "%s/ple_ngram.bin", bcqdir);

    /* Create shards: trunk=4 MiB, experts_00=8 MiB, head=6 MiB (of which 4 MiB is host_only embed_tokens),
     * mtp=2 MiB, ple_ngram.bin=10 MiB (CPU-mmap'd, MUST NOT be in gpu_weight_bytes). */
    const uint64_t mib = 1024ULL * 1024ULL;
    CHECK(write_zeros(p_trunk, 4 * mib), "write trunk.safetensors");
    CHECK(write_zeros(p_exp, 8 * mib), "write experts_00.safetensors");
    CHECK(write_zeros(p_head, 6 * mib), "write head.safetensors");
    CHECK(write_zeros(p_mtp, 2 * mib), "write mtp.safetensors");
    CHECK(write_zeros(p_ple, 10 * mib), "write ple_ngram.bin");

    const char *bcq_json =
        "{\n"
        "  \"format_version\": 1,\n"
        "  \"arch\": \"qwen4_moe\",\n"
        "  \"n_layers\": 40,\n"
        "  \"ple_ngram\": {\"file\": \"ple_ngram.bin\", \"size_bytes\": 10485760},\n"
        "  \"tensors\": {\n"
        "    \"embed_tokens.weight\": {\"file\": \"head.safetensors\", \"codec\": \"bf16_u16\", \"host_only\": true, \"nbytes\": 4194304}\n"
        "  }\n"
        "}\n";
    CHECK(write_text(p_json, bcq_json), "write bcq.json");

    p36_mem_info mem16 = {
        .mem_total_bytes = 16ULL << 30,
        .mem_available_bytes = 15ULL << 30,
        .swap_total_bytes = 0,
        .swap_free_bytes = 0,
        .has_mem_total = true,
        .has_mem_available = true,
        .has_swap_total = true,
        .has_swap_free = true,
    };

    p36_mem_plan_input in = {
        .model_path = bcqdir,
        .backend_name = "vulkan",
        .cache_type_k = P36_MEM_KV_Q8_0,
        .cache_type_v = P36_MEM_KV_Q4_0,
        .ctx_size = 32768,
        .prefill_chunk = 1024,
        .slot_count = 1,
        .mtp_draft_tokens = 1,
        .guard_bytes = 256ULL * mib,
    };
    p36_mem_plan plan;
    char err[256] = {0};
    CHECK(p36_mem_build_plan(&in, &mem16, &plan, err, sizeof(err)), "build BCQ plan (MTP off)");
    CHECK(plan.model.kind == P36_MEM_MODEL_BCQ_DIR, "detected BCQ dir");
    CHECK(plan.model.arch == P36_MEM_ARCH_QWEN35_MOE, "detected qwen4_moe arch");
    /* 4 + 8 + (6 - 4) = 14 MiB GPU weights; 10 MiB PLE excluded; 2 MiB MTP excluded while draft=1 */
    CHECK(plan.model.gpu_weight_bytes == 14ULL * mib, "BCQ GPU weights exclude PLE & host embed");
    CHECK(plan.model.host_ple_bytes == 10ULL * mib, "BCQ PLE reported separately");
    CHECK(plan.model.host_embed_bytes == 4ULL * mib, "BCQ host embed reported separately");
    CHECK(plan.mtp_bytes == 0, "MTP not counted when --mtp-draft 1");
    CHECK(plan.verdict == P36_MEM_VERDICT_OK, "14 MiB + 32K ctx fits in 15 GiB");
    CHECK(plan.max_safe_ctx > 32768u, "max safe ctx > 32768");

    /* Released packs keep the shards in experts/ or layers/: same count. vision/ is not loaded with the weights. */
    const char *subs[] = { "experts", "layers", "vision" };
    for (int i = 0; i < 3; i++) {
        char sub[320], shard[384];
        snprintf(sub, sizeof(sub), "%s/%s", bcqdir, subs[i]);
        snprintf(shard, sizeof(shard), "%s/s_00.safetensors", sub);
        CHECK(mkdir(sub, 0755) == 0 && rename(p_exp, shard) == 0, "move the experts shard to a subfolder");
        CHECK(p36_mem_build_plan(&in, &mem16, &plan, err, sizeof(err)), "build BCQ plan (subfolder)");
        CHECK(plan.model.gpu_weight_bytes == (i < 2 ? 14ULL : 6ULL) * mib, "experts/ and layers/ counted, vision/ not");
        CHECK(plan.model.shard_count == (i < 2 ? 4u : 3u), "subfolder shard count");
        CHECK(rename(shard, p_exp) == 0 && rmdir(sub) == 0, "move the shard back");
    }

    /* Enable MTP draft=4 -> mtp.safetensors (2 MiB) + MTP draft KV + scratch included */
    in.mtp_draft_tokens = 4;
    CHECK(p36_mem_build_plan(&in, &mem16, &plan, err, sizeof(err)), "build BCQ plan (MTP on)");
    CHECK(plan.mtp_bytes == 2ULL * mib, "MTP shard counted when --mtp-draft > 1");
    CHECK(plan.mtp_ctx.active, "MTP draft KV active");
    CHECK(plan.mtp_ctx.kv_raw_bytes == 32768ULL * (544ULL + 288ULL), "MTP Q8/Q4 KV raw bytes at 32K");
    CHECK(plan.mtp_ctx.total_bytes > plan.mtp_ctx.kv_raw_bytes, "MTP total includes QSA + scratch");
    CHECK(plan.total_ctx_bytes == plan.per_slot_ctx.total_bytes + plan.mtp_ctx.total_bytes,
          "total_ctx_bytes includes MTP draft KV");

    /* SealKV trunk keeps Q8_0/Q4_0 MTP draft KV */
    in.cache_type_k = P36_MEM_KV_SEALKV4;
    in.cache_type_v = P36_MEM_KV_SEALKV2;
    in.mtp_draft_tokens = 5;
    p36_mem_plan plan_sealkv_mtp;
    CHECK(p36_mem_build_plan(&in, &mem16, &plan_sealkv_mtp, err, sizeof(err)), "build SealKV + MTP plan");
    CHECK(plan_sealkv_mtp.mtp_ctx.active, "SealKV + MTP active");
    CHECK(plan_sealkv_mtp.mtp_ctx.type_k == P36_MEM_KV_Q8_0, "MTP K stays q8_0 under SealKV");
    CHECK(plan_sealkv_mtp.mtp_ctx.type_v == P36_MEM_KV_Q4_0, "MTP V stays q4_0 under SealKV");
    CHECK(plan_sealkv_mtp.mtp_ctx.kv_raw_bytes == 32768ULL * 832ULL, "MTP Q8/Q4 KV 832 B/tok under SealKV");

    /* KV bytes/tok check across formats */
    CHECK(p36_mem_kv_bytes_per_tok(P36_MEM_ARCH_QWEN35_MOE, false, P36_MEM_KV_SEALKV2, P36_MEM_KV_SEALKV2) <
          p36_mem_kv_bytes_per_tok(P36_MEM_ARCH_QWEN35_MOE, false, P36_MEM_KV_SEALKV4, P36_MEM_KV_SEALKV2),
          "SealKV2 < SealKV4/2 bytes/tok");
    CHECK(p36_mem_kv_bytes_per_tok(P36_MEM_ARCH_QWEN35_MOE, false, P36_MEM_KV_SEALKV4, P36_MEM_KV_SEALKV2) <
          p36_mem_kv_bytes_per_tok(P36_MEM_ARCH_QWEN35_MOE, false, P36_MEM_KV_Q8_0, P36_MEM_KV_Q4_0),
          "SealKV4/2 < Q8/Q4 bytes/tok");
    CHECK(p36_mem_kv_bytes_per_tok(P36_MEM_ARCH_INKLING2, false, P36_MEM_KV_Q8_0, P36_MEM_KV_Q4_0) == 8ULL * 2ULL * 640ULL,
          "Inkling2 default Q4_1 1280 B/tok/layer across 8 full layers");

    /* Headroom breakdown: 256 MiB guard + 256 MiB spike cushion = 512 MiB */
    CHECK(plan_sealkv_mtp.guard_bytes == 256ULL * mib, "guard 256 MiB");
    CHECK(plan_sealkv_mtp.spike_cushion_bytes == 256ULL * mib, "spike cushion 256 MiB");
    CHECK(plan_sealkv_mtp.safety_headroom_bytes == 512ULL * mib, "total headroom 512 MiB");

    /* 2. Multi-slot & KV quant comparison on max_safe_ctx */
    p36_mem_plan plan_4slot, plan_f16, plan_sealkv;
    in.mtp_draft_tokens = 1;
    in.slot_count = 4;
    CHECK(p36_mem_build_plan(&in, &mem16, &plan_4slot, err, sizeof(err)), "build 4-slot plan");
    CHECK(plan_4slot.total_ctx_bytes == plan_4slot.per_slot_ctx.total_bytes * 4ULL, "4-slot ctx scales x4");

    in.slot_count = 1;
    in.cache_type_k = P36_MEM_KV_F16;
    in.cache_type_v = P36_MEM_KV_F16;
    CHECK(p36_mem_build_plan(&in, &mem16, &plan_f16, err, sizeof(err)), "build F16 plan");
    in.cache_type_k = P36_MEM_KV_SEALKV2;
    in.cache_type_v = P36_MEM_KV_SEALKV2;
    CHECK(p36_mem_build_plan(&in, &mem16, &plan_sealkv, err, sizeof(err)), "build SealKV2 plan");
    CHECK(plan_f16.max_safe_ctx <= plan_sealkv.max_safe_ctx, "SealKV2 allows >= max_safe_ctx vs F16");
    CHECK(plan_4slot.max_safe_ctx < plan_sealkv.max_safe_ctx, "4-slot lowers per-slot max_safe_ctx");

    /* 3. Verdict thresholds: TIGHT and LIKELY OOM */
    in.cache_type_k = P36_MEM_KV_Q8_0;
    in.cache_type_v = P36_MEM_KV_Q4_0;
    in.ctx_size = 32768;
    p36_mem_info mem_oom = mem16;
    mem_oom.mem_available_bytes = 200ULL * mib; /* smaller than ctx + guard */
    CHECK(p36_mem_build_plan(&in, &mem_oom, &plan, err, sizeof(err)), "build OOM plan");
    CHECK(plan.verdict == P36_MEM_VERDICT_LIKELY_OOM, "200 MiB avail -> LIKELY OOM");
    CHECK(plan.max_safe_ctx == 0u, "max_safe_ctx == 0 when fixed > avail");

    /* TIGHT: leave exactly guard + 100 MiB (< guard + 512 MiB headroom) */
    p36_mem_info mem_tight = mem16;
    mem_tight.mem_available_bytes = plan_f16.per_slot_ctx.total_bytes + 14ULL * mib + 256ULL * mib + 100ULL * mib;
    in.cache_type_k = P36_MEM_KV_F16;
    in.cache_type_v = P36_MEM_KV_F16;
    CHECK(p36_mem_build_plan(&in, &mem_tight, &plan, err, sizeof(err)), "build TIGHT plan");
    CHECK(plan.verdict == P36_MEM_VERDICT_TIGHT, "remaining inside safety headroom -> TIGHT");

    /* Print plan smoke check */
    FILE *tfp = tmpfile();
    CHECK(tfp != NULL, "tmpfile for print_plan");
    if (tfp) {
        p36_mem_print_plan(tfp, &in, &plan);
        fflush(tfp);
        long len = ftell(tfp);
        CHECK(len > 200, "print_plan emitted non-trivial output");
        fclose(tfp);
    }

    /* 3b. Vision / mmproj overhead accounting (auto, staged, resident) */
    char p_vis[320];
    snprintf(p_vis, sizeof(p_vis), "%s/mmproj.gguf", tmpdir);
    CHECK(write_zeros(p_vis, 500 * mib), "write synthetic mmproj.gguf");
    p36_mem_plan_input vin = {
        .model_path = bcqdir,
        .vision_path = p_vis,
        .backend_name = "vulkan",
        .cache_type_k = P36_MEM_KV_SEALKV4,
        .cache_type_v = P36_MEM_KV_SEALKV2,
        .ctx_size = 32768,
        .prefill_chunk = 1024,
        .slot_count = 1,
        .mtp_draft_tokens = 1,
        .guard_bytes = 256ULL * mib,
        .vision_mode = P36_MEM_VISION_AUTO,
    };
    p36_mem_info mem_vis = mem16;
    mem_vis.mem_available_bytes = 2ULL << 30;
    p36_mem_plan vplan_auto, vplan_staged, vplan_res;
    CHECK(p36_mem_build_plan(&vin, &mem_vis, &vplan_auto, err, sizeof(err)), "vision auto plan");
    CHECK(vplan_auto.vision_found && vplan_auto.vision_bytes == 500ULL * mib, "vision sidecar size stat");
    CHECK(vplan_auto.vision_act_bytes == P36_MEM_PLAN_VISION_ACT_BYTES, "vision transient act bytes");
    CHECK(vplan_auto.vision_budget_bytes == P36_MEM_PLAN_VISION_ACT_BYTES, "auto budgets transient act");
    vin.vision_mode = P36_MEM_VISION_STAGED;
    CHECK(p36_mem_build_plan(&vin, &mem_vis, &vplan_staged, err, sizeof(err)), "vision staged plan");
    CHECK(vplan_staged.vision_budget_bytes == P36_MEM_PLAN_VISION_ACT_BYTES, "staged budgets transient act only");
    vin.vision_mode = P36_MEM_VISION_RESIDENT;
    CHECK(p36_mem_build_plan(&vin, &mem_vis, &vplan_res, err, sizeof(err)), "vision resident plan");
    CHECK(vplan_res.vision_budget_bytes == 500ULL * mib + P36_MEM_PLAN_VISION_ACT_BYTES, "resident budgets sidecar + act");
    CHECK(vplan_res.max_safe_ctx < vplan_staged.max_safe_ctx, "resident vision lowers max_safe_ctx vs staged");

    /* 3c. --ctx auto resolution: normal fit, tight fit, cannot-fit, and cap */
    p36_mem_plan_input ain = {
        .model_path = bcqdir,
        .backend_name = "vulkan",
        .cache_type_k = P36_MEM_KV_SEALKV4,
        .cache_type_v = P36_MEM_KV_SEALKV2,
        .ctx_auto = true,
        .ctx_size = 32768,
        .prefill_chunk = 1024,
        .slot_count = 1,
        .mtp_draft_tokens = 5,
        .guard_bytes = 256ULL * mib,
    };
    p36_mem_plan aplan;
    CHECK(p36_mem_build_plan(&ain, &mem16, &aplan, err, sizeof(err)), "ctx auto normal fit");
    CHECK(!aplan.ctx_auto_failed && aplan.resolved_ctx == aplan.max_safe_ctx, "ctx auto resolves to max_safe_ctx");
    CHECK(aplan.resolved_ctx >= 2048u && (aplan.resolved_ctx % 1024u) == 0u, "ctx auto aligned >= 2048");
    CHECK(aplan.verdict == P36_MEM_VERDICT_OK, "ctx auto normal fit verdict OK");
    {
        FILE *afp = tmpfile();
        CHECK(afp != NULL, "tmpfile for ctx auto print");
        if (afp) {
            char pbuf[4096] = {0};
            p36_mem_print_plan(afp, &ain, &aplan);
            rewind(afp);
            size_t nr = fread(pbuf, 1, sizeof(pbuf) - 1, afp);
            pbuf[nr] = '\0';
            CHECK(strstr(pbuf, "resolved --ctx auto ->") != NULL, "plan output shows resolved --ctx auto ->");
            CHECK(strstr(pbuf, "spike cushion") != NULL, "plan output shows spike cushion");
            CHECK(strstr(pbuf, "mtp draft kv") != NULL, "plan output shows mtp draft kv");
            fclose(afp);
        }
    }

    /* Tight fit for --ctx auto: just enough for ~4K context + headroom */
    p36_mem_info mem_auto_tight = mem16;
    mem_auto_tight.mem_available_bytes = 14ULL * mib + 2ULL * mib + 512ULL * mib + 360ULL * mib;
    CHECK(p36_mem_build_plan(&ain, &mem_auto_tight, &aplan, err, sizeof(err)), "ctx auto tight fit");
    CHECK(!aplan.ctx_auto_failed && aplan.resolved_ctx >= 2048u && aplan.resolved_ctx < 32768u,
          "ctx auto tight fit picks clean bounded ctx >= 2048");
    CHECK(aplan.verdict == P36_MEM_VERDICT_OK, "ctx auto tight fit leaves headroom (OK)");

    /* Cannot-fit error for --ctx auto */
    CHECK(p36_mem_build_plan(&ain, &mem_oom, &aplan, err, sizeof(err)), "ctx auto cannot-fit");
    CHECK(aplan.ctx_auto_failed && aplan.resolved_ctx == 0u && aplan.max_safe_ctx == 0u,
          "ctx auto fails cleanly when minimum 2048 cannot fit");

    /* Explicit --ctx warning without shrinking */
    p36_mem_plan_input ein = ain;
    ein.ctx_auto = false;
    ein.ctx_size = 65536;
    p36_mem_plan eplan;
    char wmsg[320] = {0};
    CHECK(p36_mem_build_plan(&ein, &mem_auto_tight, &eplan, err, sizeof(err)), "explicit over-budget plan");
    CHECK(p36_mem_explicit_ctx_warning(&ein, &eplan, wmsg, sizeof(wmsg)), "explicit --ctx emits warning");
    CHECK(strstr(wmsg, "honoring explicit --ctx 65536") != NULL, "warning confirms no silent shrink");
    CHECK(ein.ctx_size == 65536, "explicit ctx_size remains authoritative (never shrunk)");
    CHECK(!p36_mem_explicit_ctx_warning(&ain, &aplan, wmsg, sizeof(wmsg)), "ctx_auto never emits explicit warning");

    /* 4. Synthetic GGUF file with general.architecture = inkling2_loop */
    char p_gguf[320];
    snprintf(p_gguf, sizeof(p_gguf), "%s/model.gguf", tmpdir);
    FILE *gfp = fopen(p_gguf, "wb");
    CHECK(gfp != NULL, "open synthetic gguf");
    if (gfp) {
        const char *k = "general.architecture";
        const char *v = "inkling2_loop";
        write_le32(gfp, 0x46554747u); /* GGUF */
        write_le32(gfp, 3u);
        write_le64(gfp, 0u);          /* n_tensors */
        write_le64(gfp, 1u);          /* n_kv */
        write_le64(gfp, strlen(k));
        fwrite(k, 1, strlen(k), gfp);
        write_le32(gfp, 8u);          /* string */
        write_le64(gfp, strlen(v));
        fwrite(v, 1, strlen(v), gfp);
        /* Pad to exactly 2 MiB */
        fseek(gfp, (long)(2 * mib - 1), SEEK_SET);
        fputc(0, gfp);
        fclose(gfp);
    }
    in.model_path = p_gguf;
    in.cache_type_k = P36_MEM_KV_Q8_0;
    in.cache_type_v = P36_MEM_KV_Q4_0;
    CHECK(p36_mem_build_plan(&in, &mem16, &plan, err, sizeof(err)), "build GGUF plan");
    CHECK(plan.model.kind == P36_MEM_MODEL_GGUF, "detected GGUF file");
    CHECK(plan.model.arch == P36_MEM_ARCH_INKLING2, "detected inkling2_loop arch from GGUF");
    CHECK(plan.model.gpu_weight_bytes == 2ULL * mib, "GGUF weight bytes == file size");
    CHECK(plan.model.host_ple_bytes == 0, "GGUF has 0 PLE bytes");

    /* 5. Nonexistent path fails cleanly */
    in.model_path = "/nonexistent/p36_does_not_exist_model.gguf";
    CHECK(!p36_mem_build_plan(&in, &mem16, &plan, err, sizeof(err)), "nonexistent model fails");
    CHECK(err[0] != '\0', "nonexistent model sets error string");

    /* Cleanup temp files */
    unlink(p_vis);
    unlink(p_gguf);
    unlink(p_ple);
    unlink(p_mtp);
    unlink(p_head);
    unlink(p_exp);
    unlink(p_trunk);
    unlink(p_json);
    rmdir(bcqdir);
    rmdir(tmpdir);
}

static void test_ram_kv_pool_accounting(void) {
    const uint64_t mib = 1024ULL * 1024ULL;
    char tmpdir[] = "/tmp/p36-memguard-ramkv-XXXXXX";
    CHECK(mkdtemp(tmpdir) != NULL, "ramkv: create temp dir");

    /* Minimal synthetic BCQ dir (same shape as test_bcq_and_gguf_plan). */
    char bcqdir[256], p_json[320], p_trunk[320], p_exp[320], p_head[320];
    snprintf(bcqdir, sizeof(bcqdir), "%s/bcq", tmpdir);
    CHECK(mkdir(bcqdir, 0755) == 0, "ramkv: mkdir bcq");
    snprintf(p_json, sizeof(p_json), "%s/bcq.json", bcqdir);
    snprintf(p_trunk, sizeof(p_trunk), "%s/trunk.safetensors", bcqdir);
    snprintf(p_exp, sizeof(p_exp), "%s/experts_00.safetensors", bcqdir);
    snprintf(p_head, sizeof(p_head), "%s/head.safetensors", bcqdir);
    CHECK(write_zeros(p_trunk, 4 * mib), "ramkv: write trunk");
    CHECK(write_zeros(p_exp, 8 * mib), "ramkv: write experts");
    CHECK(write_zeros(p_head, 6 * mib), "ramkv: write head");
    const char *bcq_json =
        "{\n"
        "  \"format_version\": 1,\n"
        "  \"arch\": \"qwen4_moe\",\n"
        "  \"n_layers\": 40,\n"
        "  \"tensors\": {\n"
        "    \"embed_tokens.weight\": {\"file\": \"head.safetensors\", \"codec\": \"bf16_u16\", \"host_only\": true, \"nbytes\": 4194304}\n"
        "  }\n"
        "}\n";
    CHECK(write_text(p_json, bcq_json), "ramkv: write bcq.json");

    p36_mem_info mem = {
        .mem_total_bytes = 16ULL << 30,
        .mem_available_bytes = 2ULL << 30,
        .has_mem_total = true,
        .has_mem_available = true,
    };
    p36_mem_plan_input in = {
        .model_path = bcqdir,
        .backend_name = "vulkan",
        .cache_type_k = P36_MEM_KV_Q8_0,
        .cache_type_v = P36_MEM_KV_Q4_0,
        .ctx_size = 32768,
        .prefill_chunk = 1024,
        .slot_count = 1,
        .mtp_draft_tokens = 1,
        .guard_bytes = 256ULL * mib,
    };
    p36_mem_plan a, b;
    char err[256] = {0};

    /* Explicit ctx: the pool bytes are added to the estimate exactly. */
    CHECK(p36_mem_build_plan(&in, &mem, &a, err, sizeof(err)), "ramkv: plan without pool");
    CHECK(a.ram_kv_pool_bytes == 0, "ramkv: no pool bytes by default");
    in.ram_kv_pool_bytes = 512ULL * mib;
    CHECK(p36_mem_build_plan(&in, &mem, &b, err, sizeof(err)), "ramkv: plan with 512 MiB pool");
    CHECK(b.ram_kv_pool_bytes == 512ULL * mib, "ramkv: plan carries the pool bytes");
    CHECK(b.total_estimated_bytes - a.total_estimated_bytes == 512ULL * mib,
          "ramkv: pool bytes added to the total estimate exactly");
    CHECK(b.total_ctx_bytes == a.total_ctx_bytes, "ramkv: pool does not change per-slot ctx");

    /* --ctx auto: the pool comes out of the ctx budget. */
    in.ctx_auto = true;
    in.ram_kv_pool_bytes = 0;
    p36_mem_plan c, d, e;
    CHECK(p36_mem_build_plan(&in, &mem, &c, err, sizeof(err)), "ramkv: ctx auto without pool");
    CHECK(!c.ctx_auto_failed && c.resolved_ctx >= P36_MEM_CTX_AUTO_MIN, "ramkv: ctx auto fits without pool");
    in.ram_kv_pool_bytes = 1ULL << 30;
    CHECK(p36_mem_build_plan(&in, &mem, &d, err, sizeof(err)), "ramkv: ctx auto with 1 GiB pool");
    CHECK(!d.ctx_auto_failed, "ramkv: ctx auto still fits with 1 GiB pool");
    CHECK(d.max_safe_ctx <= c.max_safe_ctx, "ramkv: pool never raises max_safe_ctx");
    uint32_t cap = P36_MEMGUARD_CONTEXT_MAX;
    if (c.model.max_ctx_train >= P36_MEM_CTX_AUTO_MIN && c.model.max_ctx_train < cap)
        cap = c.model.max_ctx_train;
    if (c.max_safe_ctx < cap) {
        CHECK(d.max_safe_ctx < c.max_safe_ctx, "ramkv: 1 GiB pool strictly lowers max_safe_ctx");
    }
    /* A pool larger than the whole budget makes --ctx auto fail cleanly. */
    in.ram_kv_pool_bytes = 4ULL << 30;
    CHECK(p36_mem_build_plan(&in, &mem, &e, err, sizeof(err)), "ramkv: ctx auto with huge pool");
    CHECK(e.ctx_auto_failed && e.max_safe_ctx == 0 && e.resolved_ctx == 0,
          "ramkv: huge pool fails ctx auto cleanly");

    /* The plan printout shows the pool line only when configured. */
    FILE *tfp = tmpfile();
    CHECK(tfp != NULL, "ramkv: tmpfile");
    if (tfp) {
        in.ram_kv_pool_bytes = 512ULL * mib;
        in.ctx_auto = false;
        p36_mem_build_plan(&in, &mem, &b, err, sizeof(err));
        p36_mem_print_plan(tfp, &in, &b);
        fflush(tfp);
        const long len = ftell(tfp);
        CHECK(len > 0, "ramkv: print_plan output");
        rewind(tfp);
        char *buf = (char *)malloc((size_t)len + 1);
        CHECK(buf != NULL, "ramkv: print buf");
        if (buf) {
            const size_t n = fread(buf, 1, (size_t)len, tfp);
            buf[n] = '\0';
            CHECK(strstr(buf, "ram kv pool") != NULL, "ramkv: print_plan shows the pool line");
            free(buf);
        }
        fclose(tfp);
    }

    unlink(p_json);
    unlink(p_trunk);
    unlink(p_exp);
    unlink(p_head);
    rmdir(bcqdir);
    rmdir(tmpdir);
}

typedef struct {
    uint64_t reads;
    uint64_t reclaims;
    uint64_t initial_mib;
    uint64_t post_reclaim_mib;
    bool reclaim_ok;
} mock_reclaim_ctx;

static bool mock_read_mem(p36_mem_info *out, void *ctx) {
    mock_reclaim_ctx *m = (mock_reclaim_ctx *)ctx;
    m->reads++;
    memset(out, 0, sizeof(*out));
    out->has_mem_total = true;
    out->mem_total_bytes = 16ULL << 30;
    out->has_mem_available = true;
    uint64_t mib = (m->reclaims > 0 && m->reclaim_ok) ? m->post_reclaim_mib : m->initial_mib;
    out->mem_available_bytes = mib << 20;
    return true;
}

static bool mock_reclaim(void *ctx) {
    mock_reclaim_ctx *m = (mock_reclaim_ctx *)ctx;
    m->reclaims++;
    return m->reclaim_ok;
}

static void test_guard_reclaim_retry(void) {
    const uint64_t g256 = 256ULL << 20;
    char err[160] = {0};
    bool reclaimed = false;
    uint64_t before = 0, after = 0;

    /* 1. Passes immediately without triggering reclaim. */
    mock_reclaim_ctx m1 = { .initial_mib = 400, .post_reclaim_mib = 400, .reclaim_ok = true };
    CHECK(p36_mem_guard_check_with_reclaim("POST", "/v1/chat/completions", g256,
                                           mock_read_mem, &m1, mock_reclaim, &m1,
                                           &reclaimed, &before, &after, err, sizeof(err)),
          "reclaim: passes without calling reclaim when above floor");
    CHECK(!reclaimed && m1.reads == 1 && m1.reclaims == 0, "reclaim: 1 read, 0 reclaims");
    CHECK(before == (400ULL << 20) && after == (400ULL << 20), "reclaim: before/after 400 MiB");

    /* 2. Below floor -> reclaim recovers enough memory -> retry passes. */
    mock_reclaim_ctx m2 = { .initial_mib = 187, .post_reclaim_mib = 330, .reclaim_ok = true };
    CHECK(p36_mem_guard_check_with_reclaim("POST", "/v1/chat/completions", g256,
                                           mock_read_mem, &m2, mock_reclaim, &m2,
                                           &reclaimed, &before, &after, err, sizeof(err)),
          "reclaim: passes after scratch trim recovers headroom");
    CHECK(reclaimed && m2.reads == 2 && m2.reclaims == 1, "reclaim: 2 reads, 1 reclaim");
    CHECK(before == (187ULL << 20) && after == (330ULL << 20), "reclaim: 187 -> 330 MiB");

    /* 3. Below floor -> reclaim runs but still below guard -> rejects with updated MiB. */
    mock_reclaim_ctx m3 = { .initial_mib = 150, .post_reclaim_mib = 220, .reclaim_ok = true };
    err[0] = '\0';
    CHECK(!p36_mem_guard_check_with_reclaim("POST", "/v1/messages", g256,
                                            mock_read_mem, &m3, mock_reclaim, &m3,
                                            &reclaimed, &before, &after, err, sizeof(err)),
          "reclaim: rejects when post-trim MemAvailable still < guard");
    CHECK(reclaimed && m3.reads == 2 && m3.reclaims == 1, "reclaim: attempted once");
    CHECK(strstr(err, "220 MiB available < 256 MiB guard") != NULL, "reclaim: updated error MiB");

    /* 4. Below floor -> reclaim skipped/busy -> rejects immediately with original MiB. */
    mock_reclaim_ctx m4 = { .initial_mib = 187, .post_reclaim_mib = 330, .reclaim_ok = false };
    err[0] = '\0';
    CHECK(!p36_mem_guard_check_with_reclaim("POST", "/v1/responses", g256,
                                            mock_read_mem, &m4, mock_reclaim, &m4,
                                            &reclaimed, &before, &after, err, sizeof(err)),
          "reclaim: rejects when busy/cannot trim");
    CHECK(!reclaimed && m4.reads == 1 && m4.reclaims == 1, "reclaim: 1 read when reclaim returns false");
    CHECK(strstr(err, "187 MiB available < 256 MiB guard") != NULL, "reclaim: original error MiB");

    /* 5. Non-inference routes never read or reclaim. */
    mock_reclaim_ctx m5 = { .initial_mib = 0, .post_reclaim_mib = 0, .reclaim_ok = true };
    CHECK(p36_mem_guard_check_with_reclaim("GET", "/health", g256,
                                           mock_read_mem, &m5, mock_reclaim, &m5,
                                           &reclaimed, &before, &after, err, sizeof(err)),
          "reclaim: GET /health bypassed");
    CHECK(m5.reads == 0 && m5.reclaims == 0, "reclaim: GET never reads or reclaims");
}

int main(void) {
    test_meminfo_parsing();
    test_guard_threshold_and_routes();
    test_bcq_and_gguf_plan();
    test_ram_kv_pool_accounting();
    test_guard_reclaim_retry();
    if (g_fails) {
        fprintf(stderr, "test_memguard: %d/%d check(s) failed\n", g_fails, g_total);
        return 1;
    }
    printf("test_memguard: %d/%d checks ok\n", g_total, g_total);
    return 0;
}
