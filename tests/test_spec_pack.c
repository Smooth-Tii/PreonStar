/* Model-free sampled MTP. Emulate spec_logits_pack.comp and compare each
 * accepted top-k distribution to the full row, including the float bits. */
#include "../src/p36.c"

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)
enum { VOCAB = 1024, CAP = P36_GPU_SPEC_PACK_CAP };
struct p36_gpu_tensor { void *data; };
static int pack_calls, row_reads;
static float last_cut;

int p36_gpu_spec_logits_pack(p36_gpu_tensor *out, const p36_gpu_tensor *in,
                             uint32_t rows, uint32_t count, float temp, float cut,
                             bool need_full_sum) {
    CHECK(!need_full_sum && count == VOCAB);
    pack_calls++;
    last_cut = cut;
    uint32_t *buf = out->data;
    for (uint32_t r = 0; r < rows; r++) {
        const float *x = (const float *)in->data + r * count;
        uint32_t *hdr = buf + 4 * r, *ids = buf + 4 * rows + r * CAP;
        int best = -1;
        for (int i = 0; i < VOCAB; i++)
            if (isfinite(x[i]) && (best < 0 || x[i] > x[best])) best = i;
        CHECK(best >= 0);
        memcpy(hdr, &x[best], sizeof(float));
        hdr[1] = hdr[2] = 0;
        hdr[3] = best;
        /* Reverse order so ties exercise the decoder's ID tiebreak. */
        for (int i = VOCAB - 1; i >= 0; i--) {
            if (!isfinite(x[i]) || (x[i] - x[best]) / temp <= cut) continue;
            uint32_t slot = hdr[2]++;
            if (slot >= CAP) break;
            ids[slot] = i;
            memcpy(ids + rows * CAP + slot, &x[i], sizeof(float));
        }
    }
    return 1;
}

int p36_gpu_tensor_read(const p36_gpu_tensor *t, uint64_t off, void *buf, uint64_t bytes) {
    CHECK(!off || (off == VOCAB * sizeof(float) && bytes == off));
    CHECK(bytes <= P36_GPU_SPEC_PACK_BYTES(2));
    if (bytes == VOCAB * sizeof(float)) row_reads++;
    memcpy(buf, (char *)t->data + off, bytes);
    return 1;
}

int p36_gpu_tensor_copy(p36_gpu_tensor *dst, uint64_t dst_off, const p36_gpu_tensor *src,
                        uint64_t src_off, uint64_t bytes) {
    CHECK(!dst_off && (!src_off || src_off == bytes) && bytes == VOCAB * sizeof(float));
    memcpy(dst->data, (char *)src->data + src_off, bytes);
    return 1;
}

int p36_gpu_spec_verify_tops(p36_gpu_tensor *last, p36_gpu_tensor *ids,
                             const p36_gpu_tensor *in, uint32_t rows, uint32_t count) {
    (void)last; (void)ids; (void)in; (void)rows; (void)count;
    CHECK(false); /* stochastic tests only */
    return 0;
}

/* Token 0 appears once in history and once in the verify prefix. */
int p36_gpu_logits_penalize_upload(const p36_gpu_penalty_entry *entries, uint32_t n) {
    CHECK(n == 1 && entries[0].id == 0 && entries[0].base_count == 2);
    return 1;
}

static float saved;
int p36_gpu_logits_penalize_rows_apply(p36_gpu_tensor *t, uint32_t rows, uint32_t n,
                                       uint32_t entries, float repeat, float presence,
                                       float frequency, bool penalties) {
    CHECK(rows == 1 && n == VOCAB && entries == 1);
    CHECK(repeat == 1 && presence == 0 && frequency == 0.1f && penalties);
    saved = ((float *)t->data)[0];
    ((float *)t->data)[0] -= 2.0f * frequency;
    CHECK(((float *)t->data)[0] == 0.8f);
    return 1;
}

int p36_gpu_logits_penalize_rows_restore(p36_gpu_tensor *t, uint32_t rows,
                                         uint32_t n, uint32_t entries) {
    CHECK(rows == 1 && n == VOCAB && entries == 1);
    ((float *)t->data)[0] = saved;
    return 1;
}

static void same(const p36_spec_dist *got, const p36_spec_dist *full) {
    CHECK(got->n == full->n && got->top1_id == full->top1_id);
    CHECK(!memcmp(got->ids, full->ids, got->n * sizeof(*got->ids)));
    CHECK(!memcmp(got->probs, full->probs, got->n * sizeof(*got->probs)));
}

static void fill(float *x, int row) {
    for (int i = 0; i < VOCAB; i++) {
        switch (row) {
        case 0: x[i] = i == 7 ? 50.0f : -50.0f; break;
        case 1: x[i] = 0.0f; break;
        case 2: x[i] = i < 100 ? -0.05f * i : -10.0f; break; /* broad tail */
        case 3: x[i] = i % 5 ? -20.0f : 1.0f; break;
        case 4: x[i] = i < 3 ? NAN : i == 3 ? INFINITY : i == 4 ? FLT_MAX : -FLT_MAX; break;
        case 5: x[i] = i == 0 ? 0.0f : i == 1 ? -3.0f : -20.0f; break;
        case 6: x[i] = i < CAP ? 0.0f : -9.21034f; break;
        case 7:
            /* At k=40 and T=1 the 38 additions round up. The second
             * token just survives top-p 0.95 in the full row. */
            x[i] = i == 0 ? 0.0f : i == 1 ? -3.019389f : i < 40 ? -9.21034f : -20.0f;
            break;
        case 8:
            /* The third token sits on the rounded min-p boundary. */
            x[i] = i == 0 ? 0.0f : i == 1 ? -0.745f : i == 2 ? logf(0.1f) : i < 20 ? -11.0f : -20.0f;
            break;
        case 9:
            /* The wide pack also needs a bound on sequential FP32 additions. */
            x[i] = i == 0 ? 0 : i == 1 ? -2.9562986f : i < 64 ? -11.513f : -50;
            break;
        default:
            /* Vary the leading gap and the slope of a power-law tail. */
            x[i] = i == 0 ? (row % 8) * 0.75f : -(0.5f + (row / 8) * 0.1f) * logf(i + 1.0f);
        }
    }
}

static void exercise(p36_spec_params sp) {
    float logits[VOCAB], cut;
    uint32_t words[P36_GPU_SPEC_PACK_WORDS(1)], buf[P36_GPU_SPEC_PACK_WORDS(1)];
    p36_gpu_tensor in = {logits}, pack = {words};
    p36_spec_dist full = {0}, got = {0};
    bool use, sum;
    p36_spec_pack_choose_params(NULL, sp.top_k, sp.top_p, sp.min_p, &use, &cut, &sum);
    CHECK(use && !sum);
    int old_reads = 0, reads = 0;
    for (int row = 0; row < 320; row++) {
        fill(logits, row);
        CHECK(p36_spec_dist_from_full_logits(&full, logits, VOCAB, sp.temperature, sp.top_k,
                                              sp.top_p, sp.min_p, NULL, 0, 0, 0, 1, NULL, NULL));
        float old = -11.5129f;
        if (sp.top_p == 1 && sp.min_p > 0)
            CHECK(p36_spec_retreat_minp_cutoff(sp.min_p, &old));
        CHECK(p36_gpu_spec_logits_pack(&pack, &in, 1, VOCAB, sp.temperature, old, false));
        bool before = p36_spec_dist_from_packed(&got, words, 0, 1, CAP, VOCAB, sp.temperature,
                                                 sp.top_k, sp.top_p, sp.min_p, old, false);
        if (before) same(&got, &full);
        CHECK(p36_gpu_spec_logits_pack(&pack, &in, 1, VOCAB, sp.temperature, cut, sum));
        CHECK(p36_gpu_tensor_read(&pack, 0, buf, sizeof(buf)));
        bool after = p36_spec_dist_from_packed(&got, buf, 0, 1, CAP, VOCAB, sp.temperature,
                                                sp.top_k, sp.top_p, sp.min_p, cut, sum);
        if (after) same(&got, &full);
        if (row == 6 && sp.temperature == 1 && sp.top_p <= 0.95f && cut != old) CHECK(buf[2] == CAP && after);
        if (row == 8 && sp.min_p == 0.1f) CHECK(!after);
        if (cut == old) CHECK(before == after);
        old_reads += !before;
        reads += !after;
    }
    /* Hold the decoder fixed to isolate the effect of the new cut.
     * Count both gains and losses for each parameter set. */
    if (sp.top_k <= 64 && sp.top_p <= 0.95f) CHECK(reads < old_reads);
    else if (sp.top_p == 1 && sp.min_p > 0) CHECK(reads < 320);
    else CHECK(cut == -11.5129f && reads == old_reads);
    p36_spec_dist_free(&got);
    p36_spec_dist_free(&full);
}

enum boundary { ROUNDING, FREQUENCY, BROAD_TAIL };

static void verify_boundary(enum boundary which) {
    float x[VOCAB], host[VOCAB], last[VOCAB];
    uint32_t words[P36_GPU_SPEC_PACK_WORDS(1)];
    p36_gpu_tensor in = {x}, pack = {words}, out = {last};
    p36_vulkan_runtime rt = {.spec_pack = &pack, .spec_logits = &in, .mtp_logits = &in,
                             .spec_tops = &out, .logits = &out};
    p36_session s = {.runtime = &rt, .logits = host, .mtp_logits = host};
    const int tokens[] = {0, 0};
    const bool penalty = which == FREQUENCY;
    const uint64_t seed = 35; /* Draw above 0.95 to expose a lost second token. */
    uint64_t rng = seed, ref_rng = seed;
    p36_spec_params sp = {.temperature = 1, .top_k = which == ROUNDING ? 64 : 20,
                          .top_p = 0.95f, .rng = &rng, .history = tokens, .n_history = 1,
                          .repeat_penalty = 1, .frequency_penalty = penalty ? 0.1f : 0};
    p36_spec_pen_table pt;
    CHECK(p36_spec_pen_init(&s, &sp, &pt));
    for (int i = 0; i < VOCAB; i++) {
        if (which == ROUNDING) {
            /* Repeated FP32 additions put the first token below 0.95.
             * The old wider cut's aggregate tail bound put it above. */
            x[i] = i == 0 ? 0 : i == 1 ? -2.9562986f : i < 64 ? -11.513f : -50;
        } else if (penalty) {
            x[i] = i == 0 ? 1 : i <= 20 ? 0.8f : i <= 533 ? -9 : -50;
        } else {
            x[i] = i == 0 ? 0 : i == 1 ? -3 : i <= 514 ? -10 : -50;
        }
    }
    p36_spec_dist full = {0}, draft = {0};
    CHECK(p36_spec_dist_from_full_logits(&full, x, VOCAB, 1, sp.top_k, sp.top_p, 0,
                                          tokens, 2, 0, sp.frequency_penalty, 1, NULL, NULL));
    if (which == ROUNDING) CHECK(full.n == 2);
    if (penalty) CHECK(full.top1_id == 1 && full.n == 19);
    if (which == BROAD_TAIL) CHECK(full.n == 1);
    const int expected = p36_spec_dist_sample(&full, &ref_rng);
    if (which == ROUNDING) CHECK(expected == 1);

    /* Draft fallback reads the GPU-adjusted row, unlike target verification
     * which restores raw logits before replaying the penalties on the CPU. */
    pack_calls = row_reads = 0;
    CHECK(p36_mtp_pick_spec(&s, &sp, &pt, tokens, 1, true, NULL, &draft) >= 0);
    CHECK(pack_calls == 1 && row_reads == (which != BROAD_TAIL));
    CHECK(last_cut == (penalty ? -11.5129f : -9.21034f));
    if (penalty) {
        CHECK(draft.top1_id == 0 && x[0] == 0.8f);
        x[0] = 1.0f;
    } else {
        same(&draft, &full);
    }

    CHECK(p36_spec_pen_finalize_verify(&s, &pt, tokens, 1));
    rng = seed;
    pack_calls = row_reads = 0;
    int commit, bonus;
    bool have_bonus;
    CHECK(p36_vulkan_verify_suffix_spec_post(&s, tokens, 1, -1, &sp, &pt, NULL, true,
                                              penalty, &commit, &bonus, &have_bonus));
    CHECK(commit == 1 && have_bonus && bonus == expected && rng == ref_rng);
    CHECK(pack_calls == !penalty && row_reads == (which != BROAD_TAIL));
    if (!penalty) CHECK(last_cut == -9.21034f);
    CHECK(!memcmp(last, x, sizeof(x)) && x[0] == (penalty ? 1.0f : 0.0f));
    p36_spec_pen_cleanup(&s, &pt);
    free(s.spec_pen_map);
    p36_spec_dist_free(&draft);
    p36_spec_dist_free(&full);
}

/* The GPU subtracts 2 * 0.1 once. The target uses two subtractions, so
 * token 1 wins even when the GPU pack fits or the cutoff changes. */
static void frequency_tie(void) {
    float x[VOCAB], host[VOCAB], last[VOCAB];
    uint32_t words[P36_GPU_SPEC_PACK_WORDS(1)];
    p36_gpu_tensor in = {x}, pack = {words}, out = {last};
    p36_vulkan_runtime rt = {.spec_pack = &pack, .spec_logits = &in, .spec_tops = &out, .logits = &out};
    p36_session s = {.runtime = &rt, .logits = host};
    const int tokens[] = {0, 0};
    const float ps[] = {0.95f, 0.5000005f};
    for (int i = 0; i < VOCAB; i++) x[i] = i == 0 ? 1.0f : i == 1 ? 0.8f : -50.0f;
    for (int i = 0; i < 2; i++) {
        uint64_t rng = 35, ref = rng;
        p36_spec_params sp = {.temperature = 1, .top_k = i ? 20 : 1, .top_p = ps[i], .rng = &rng,
                              .history = tokens, .n_history = 1, .repeat_penalty = 1, .frequency_penalty = 0.1f};
        p36_spec_pen_table pt;
        CHECK(p36_spec_pen_init(&s, &sp, &pt));
        CHECK(p36_spec_pen_finalize_verify(&s, &pt, tokens, 1));
        p36_spec_dist full = {0};
        CHECK(p36_spec_dist_from_full_logits(&full, x, VOCAB, 1, sp.top_k, sp.top_p, 0,
                                              tokens, 2, 0, 0.1f, 1, NULL, NULL));
        CHECK(full.top1_id == 1);
        const int expected = p36_spec_dist_sample(&full, &ref);
        int commit, bonus;
        bool have_bonus;
        pack_calls = row_reads = 0;
        CHECK(p36_vulkan_verify_suffix_spec_post(&s, tokens, 1, -1, &sp, &pt, NULL, true, true,
                                                  &commit, &bonus, &have_bonus));
        CHECK(have_bonus && bonus == expected && rng == ref);
        CHECK(commit == 1 && !memcmp(last, x, sizeof(x)));
        CHECK(row_reads == 1 && pack_calls == 0);
        p36_spec_dist_free(&full);
        p36_spec_pen_cleanup(&s, &pt);
    }
    free(s.spec_pen_map);
}

/* With k=13, the first 12 weights sum to 12. Normalizing the last
 * weight can round it up to the same probability as the min-p boundary. */
static void minp_rounding(void) {
    float x[VOCAB], cut;
    uint32_t words[P36_GPU_SPEC_PACK_WORDS(1)];
    p36_gpu_tensor in = {x}, pack = {words};
    p36_spec_dist got = {0}, full = {0};
    bool use, sum;
    for (int i = 0; i < VOCAB; i++)
        x[i] = i < 12 ? 0.0f : i == 12 ? -0.69314724f : -50.0f;
    CHECK(p36_spec_dist_from_full_logits(&full, x, VOCAB, 1, 13, 1, 0.5f,
                                          NULL, 0, 0, 0, 1, NULL, NULL));
    p36_spec_pack_choose_params(NULL, 13, 1, 0.5f, &use, &cut, &sum);
    CHECK(use && !sum);
    CHECK(p36_gpu_spec_logits_pack(&pack, &in, 1, VOCAB, 1, cut, sum));
    if (p36_spec_dist_from_packed(&got, words, 0, 1, CAP, VOCAB, 1, 13, 1, 0.5f, cut, sum))
        same(&got, &full);
    p36_spec_dist_free(&got);
    p36_spec_dist_free(&full);
}

/* A repeat already in history affects every target. A repeat in the
 * verification prefix keeps earlier rows eligible for GPU readback. */
static void frequency_prefix(void) {
    const int history[] = {2, 2}, prefix[] = {1, 3, 1}, with_history[] = {1, 2, 3};
    p36_session s = {0};
    for (int n = 2; n >= -1; n--) {
        p36_spec_pen_table pt;
        p36_spec_params sp = {.frequency_penalty = 0.1f, .history = history, .n_history = n > 0 ? n : 0};
        CHECK(p36_spec_pen_init(&s, &sp, &pt));
        CHECK(p36_spec_pen_finalize_verify(&s, &pt, n ? with_history : prefix, 3));
        CHECK(pt.first_repeat_row == (n < 0 ? P36_MTP_MAX_DRAFT : 2 - n));
        p36_spec_pen_cleanup(&s, &pt);
    }
    free(s.spec_pen_map);
}

/* The first row fits, the second crosses the nucleus boundary without the
 * omitted weights. Compare both the sampled bonus and the next RNG state. */
static void mixed_rows(void) {
    float rows[2][VOCAB], host[VOCAB], last[VOCAB];
    uint32_t words[P36_GPU_SPEC_PACK_WORDS(2)];
    p36_gpu_tensor in = {rows}, pack = {words}, out = {last};
    p36_vulkan_runtime rt = {.spec_logits = &in, .spec_tops = &out, .logits = &out};
    p36_session s = {.runtime = &rt, .logits = host};
    for (int i = 0; i < VOCAB; i++) {
        rows[0][i] = i ? -50.0f : 0.0f;
        rows[1][i] = i == 0 ? 0.0f : i == 1 ? -2.97f : i < 20 ? -10.0f : -50.0f;
    }
    p36_spec_dist draft = {0};
    CHECK(p36_spec_dist_set_onehot(&draft, 0));
    const int tokens[] = {7, 0};
    uint64_t rng, expected_rng = 0;
    int expected = -1;
    p36_spec_params sp = {.temperature = 1, .top_k = 20, .top_p = 0.95f, .rng = &rng};
    for (int packed = 0; packed <= 1; packed++) {
        rng = 35;
        row_reads = pack_calls = 0;
        rt.spec_pack = packed ? &pack : NULL;
        int commit, bonus;
        bool have_bonus;
        CHECK(p36_vulkan_verify_suffix_spec_post(&s, tokens, 2, -1, &sp, NULL, &draft,
                                                  true, false, &commit, &bonus, &have_bonus));
        CHECK(commit == 2 && have_bonus && !memcmp(last, rows[1], sizeof(last)));
        CHECK(row_reads == 2 - packed && pack_calls == packed);
        if (!packed) { expected = bonus; expected_rng = rng; }
        else CHECK(bonus == expected && rng == expected_rng);
    }
    p36_spec_dist_free(&draft);
}

int main(void) {
    g_p36_shape.n_vocab = VOCAB;
    minp_rounding();
    frequency_prefix();
    frequency_tie();
    mixed_rows();
    verify_boundary(ROUNDING);
    verify_boundary(FREQUENCY);
    verify_boundary(BROAD_TAIL);
    float cut, min_cut;
    bool use, sum;
    CHECK(p36_spec_retreat_minp_cutoff(0.05f, &min_cut));
    p36_spec_pack_choose_params(NULL, 20, 1, 0.05f, &use, &cut, &sum);
    CHECK(use && !sum && cut < min_cut);
    p36_spec_pack_choose_params(NULL, 0, 0.95f, 0, &use, &cut, &sum);
    CHECK(use && sum && cut == -9.21034f);
    const p36_spec_pen_table bias = {.active = true};
    p36_spec_pack_choose_params(&bias, 20, 0.95f, 0, &use, &cut, &sum);
    CHECK(use && !sum && cut == -11.5129f);
    const float temps[] = {0.6f, 0.8f, 1.0f};
    const int ks[] = {20, 40, 64, 1024};
    for (int t = 0; t < 3; t++) {
        for (int k = 0; k < 4; k++) {
            exercise((p36_spec_params){.temperature = temps[t], .top_k = ks[k], .top_p = 0.95f});
        }
    }
    exercise((p36_spec_params){.temperature = 1, .top_k = 20, .top_p = 0.95f, .min_p = 0.05f});
    exercise((p36_spec_params){.temperature = 1, .top_k = 20, .top_p = 0.95f, .min_p = 0.1f});
    exercise((p36_spec_params){.temperature = 1, .top_k = 1, .top_p = 0.90f});
    exercise((p36_spec_params){.temperature = 1, .top_k = 65, .top_p = 0.95f});
    exercise((p36_spec_params){.temperature = 1, .top_k = 20, .top_p = 0.99f});
    exercise((p36_spec_params){.temperature = 1, .top_k = 20, .top_p = 1});
    exercise((p36_spec_params){.temperature = 1, .top_k = 20, .top_p = 1, .min_p = 0.05f});
    exercise((p36_spec_params){.temperature = 1, .top_k = 13, .top_p = 1, .min_p = 0.5f});
    return 0;
}
