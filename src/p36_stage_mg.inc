/* p36-stage --muse-glimmer: distributed pipeline stages for Muse-Glimmer-1.5-30B BCQ.
 *
 *   worker (2-node or N-node middle/tail):
 *     p36-stage --muse-glimmer --role worker --listen IP PORT -m BCQ_DIR --range LO HI
 *       [--connect NEXT_IP NEXT_PORT] [--ctx N] [--prefill-chunk N]
 *
 *   coordinator (stage 0 [0, CUT) + TCP client to worker):
 *     p36-stage --muse-glimmer --role coordinator --connect IP PORT -m BCQ_DIR --cut C
 *       [--ctx N] [--prefill-chunk N] [-p PROMPT | --prompt-file FILE] [--raw-prompt]
 *       [--nothink | --think] [-n GEN_TOKENS] [--f16-wire] [--dump-logits FILE]
 */

#include <time.h>

enum {
    MG_OP_RESET = 0u,
    MG_OP_STEP  = 1u,
};

enum {
    MG_F_COMPUTE_LOGITS = 1u << 0,
    MG_F_WANT_LOGITS    = 1u << 1,
    MG_F_F16_WIRE       = 1u << 2,
};

typedef struct {
    uint32_t op;
    uint32_t pos0;
    uint32_t n_tok;
    uint32_t flags;
} mg_req_hdr;

typedef struct {
    int32_t  status;    /* 0 = ok */
    int32_t  top1_id;
    uint32_t n_logits;  /* 0 or n_vocab */
    uint32_t flags;
} mg_rep_hdr;

static double mg_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static uint16_t mg_f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        return (uint16_t)(sign | ((mant + (1u << (shift - 1u))) >> shift));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

static float mg_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u;
    if (exp == 0u) {
        if (mant == 0u) u = sign;
        else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            u = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static size_t mg_pack_hidden(uint8_t *dst, const float *src, size_t n, bool f16) {
    if (!f16) {
        memcpy(dst, src, n * sizeof(float));
        return n * sizeof(float);
    }
    uint16_t *p = (uint16_t *)dst;
    for (size_t i = 0; i < n; i++) p[i] = mg_f32_to_f16(src[i]);
    return n * sizeof(uint16_t);
}

static void mg_unpack_hidden(float *dst, const uint8_t *src, size_t n, bool f16) {
    if (!f16) {
        memcpy(dst, src, n * sizeof(float));
        return;
    }
    const uint16_t *p = (const uint16_t *)src;
    for (size_t i = 0; i < n; i++) dst[i] = mg_f16_to_f32(p[i]);
}

static p36_engine *mg_open_stage_engine(const char *model, uint32_t lo, uint32_t hi,
                                        int ctx, int chunk, const char *chat_tpl,
                                        bool use_cuda, int cuda_dev) {
    p36_engine_options opt;
    memset(&opt, 0, sizeof(opt));
    opt.model_path = model;
    opt.backend = use_cuda ? P36_BACKEND_CUDA : P36_BACKEND_VULKAN;
    opt.cuda_device = cuda_dev;
    opt.context_size = ctx;
    opt.session_count = 1;
    opt.prefill_chunk = chunk > 0 ? (uint32_t)chunk : 0u;
    opt.stage_il_start = lo;
    opt.stage_il_end = hi;
    opt.chat_template = chat_tpl;
#ifndef P36_HAVE_CUDA
    if (use_cuda) {
        fprintf(stderr, "p36-stage --muse-glimmer: --cuda requested but binary was built without WITH_CUDA=1\n");
        return NULL;
    }
#endif
    p36_engine *e = NULL;
    if (p36_engine_open(&e, &opt) != 0 || !e) {
        fprintf(stderr, "p36-stage --muse-glimmer: failed to open %s [%u,%u)\n", model, lo, hi);
        return NULL;
    }
    return e;
}

static int mg_run_worker(const char *model, const char *listen_ip, int listen_port,
                         const char *next_ip, int next_port,
                         uint32_t lo, uint32_t hi, int ctx, int chunk,
                         bool use_cuda, int cuda_dev) {
    p36_engine *e = mg_open_stage_engine(model, lo, hi, ctx, chunk, "off", use_cuda, cuda_dev);
    if (!e) return 1;
    uint32_t n_layer = 0, H = 0, V = 0, s_lo = 0, s_hi = 0;
    if (p36_mg_stage_dims(e, &n_layer, &H, &V, &s_lo, &s_hi) != 0) {
        fprintf(stderr, "p36-stage --muse-glimmer: model is not Muse-Glimmer\n");
        p36_engine_close(e);
        return 1;
    }
    const bool is_last = (s_hi == n_layer);
    if (!is_last && (!next_ip || next_port <= 0)) {
        fprintf(stderr, "p36-stage --muse-glimmer: non-last worker [%u,%u) needs --connect NEXT_IP NEXT_PORT\n", s_lo, s_hi);
        p36_engine_close(e);
        return 1;
    }
    p36_session *sess = NULL;
    if (p36_session_create(&sess, e, ctx) != 0 || !sess) {
        fprintf(stderr, "p36-stage --muse-glimmer: session create failed\n");
        p36_engine_close(e);
        return 1;
    }

    int next_fd = -1;
    if (!is_last) {
        fprintf(stderr, "p36-stage mg-worker [%u,%u): connecting downstream %s:%d...\n", s_lo, s_hi, next_ip, next_port);
        next_fd = p36_rpc_connect(next_ip, next_port, 30000);
        if (next_fd < 0) {
            fprintf(stderr, "p36-stage mg-worker: downstream connect failed: %s\n", p36_rpc_strerror(next_fd));
            p36_session_free(sess); p36_engine_close(e);
            return 1;
        }
        p36_rpc_tune_socket(next_fd);
    }

    int bound_port = 0;
    int lfd = p36_rpc_listen(listen_ip, listen_port, 4, &bound_port);
    if (lfd < 0) {
        fprintf(stderr, "p36-stage mg-worker: listen %s:%d failed: %s\n", listen_ip, listen_port, p36_rpc_strerror(lfd));
        if (next_fd >= 0) close(next_fd);
        p36_session_free(sess); p36_engine_close(e);
        return 1;
    }
    fprintf(stderr, "p36-stage mg-worker [%u,%u) ready on %s:%d (ctx=%d, is_last=%d)\n",
            s_lo, s_hi, listen_ip, bound_port, ctx, is_last ? 1 : 0);
    fflush(stderr);

    const uint32_t max_tok = p36_engine_prefill_chunk(e);
    const size_t max_buf = sizeof(mg_req_hdr) + (size_t)max_tok * H * sizeof(float) + 4096;
    const size_t max_rep = sizeof(mg_rep_hdr) + (size_t)V * sizeof(float);
    uint8_t *rx = malloc(max_buf);
    uint8_t *tx = malloc(max_rep > max_buf ? max_rep : max_buf);
    float *h_in = malloc((size_t)max_tok * H * sizeof(float));
    float *h_out = is_last ? NULL : malloc((size_t)max_tok * H * sizeof(float));
    float *logits_buf = is_last ? malloc((size_t)V * sizeof(float)) : NULL;

    p36_rpc_set_idle_timeout_ms(0); /* wait forever for requests */
    for (;;) {
        int cfd = p36_rpc_accept(lfd, -1);
        if (cfd < 0) continue;
        p36_rpc_tune_socket(cfd);
        fprintf(stderr, "p36-stage mg-worker [%u,%u): peer connected\n", s_lo, s_hi);
        for (;;) {
            uint32_t mtype = 0;
            size_t mlen = 0;
            int r = p36_rpc_recv(cfd, &mtype, rx, max_buf, &mlen, NULL);
            if (r != P36_RPC_OK) {
                fprintf(stderr, "p36-stage mg-worker [%u,%u): peer disconnected (%s)\n", s_lo, s_hi, p36_rpc_strerror(r));
                break;
            }
            if (mtype != P36_RPC_MSG_WORK || mlen < sizeof(mg_req_hdr)) {
                fprintf(stderr, "p36-stage mg-worker: unexpected frame type=%u len=%zu\n", mtype, mlen);
                break;
            }
            mg_req_hdr req;
            memcpy(&req, rx, sizeof(req));
            mg_rep_hdr rep;
            memset(&rep, 0, sizeof(rep));

            if (req.op == MG_OP_RESET) {
                p36_session_invalidate(sess);
                if (!is_last) {
                    if (p36_rpc_send(next_fd, P36_RPC_MSG_WORK, &req, sizeof(req), NULL) != P36_RPC_OK ||
                        p36_rpc_recv(next_fd, &mtype, tx, max_rep, &mlen, NULL) != P36_RPC_OK) {
                        rep.status = -1;
                    }
                }
                p36_rpc_send(cfd, P36_RPC_MSG_RESULT, &rep, sizeof(rep), NULL);
                continue;
            }

            if (req.op == MG_OP_STEP) {
                const bool f16 = (req.flags & MG_F_F16_WIRE) != 0u;
                const size_t n_el = (size_t)req.n_tok * H;
                const size_t need = sizeof(mg_req_hdr) + n_el * (f16 ? 2u : 4u);
                if (req.n_tok == 0u || req.n_tok > max_tok || mlen < need) {
                    rep.status = -2;
                    p36_rpc_send(cfd, P36_RPC_MSG_RESULT, &rep, sizeof(rep), NULL);
                    continue;
                }
                mg_unpack_hidden(h_in, rx + sizeof(mg_req_hdr), n_el, f16);
                char err[256] = {0};
                if (is_last) {
                    const bool comp = (req.flags & MG_F_COMPUTE_LOGITS) != 0u;
                    const bool want = (req.flags & MG_F_WANT_LOGITS) != 0u && comp;
                    int32_t top1 = -1;
                    int rc = p36_mg_stage_forward(e, sess, NULL, req.n_tok, req.pos0,
                                                  h_in, NULL, comp, comp ? &top1 : NULL,
                                                  want ? logits_buf : NULL, err, sizeof(err));
                    rep.status = rc;
                    rep.top1_id = top1;
                    rep.n_logits = (rc == 0 && want) ? V : 0u;
                    memcpy(tx, &rep, sizeof(rep));
                    size_t rep_bytes = sizeof(rep);
                    if (rep.n_logits > 0u) {
                        memcpy(tx + sizeof(rep), logits_buf, (size_t)V * sizeof(float));
                        rep_bytes += (size_t)V * sizeof(float);
                    }
                    if (rc != 0) fprintf(stderr, "p36-stage mg-worker [%u,%u) error: %s\n", s_lo, s_hi, err);
                    if (p36_rpc_send(cfd, P36_RPC_MSG_RESULT, tx, rep_bytes, NULL) != P36_RPC_OK) break;
                } else {
                    int rc = p36_mg_stage_forward(e, sess, NULL, req.n_tok, req.pos0,
                                                  h_in, h_out, false, NULL, NULL, err, sizeof(err));
                    if (rc != 0) {
                        fprintf(stderr, "p36-stage mg-worker [%u,%u) error: %s\n", s_lo, s_hi, err);
                        rep.status = rc;
                        p36_rpc_send(cfd, P36_RPC_MSG_RESULT, &rep, sizeof(rep), NULL);
                        continue;
                    }
                    memcpy(tx, &req, sizeof(req));
                    size_t pay = mg_pack_hidden(tx + sizeof(req), h_out, n_el, f16);
                    if (p36_rpc_send(next_fd, P36_RPC_MSG_WORK, tx, sizeof(req) + pay, NULL) != P36_RPC_OK ||
                        p36_rpc_recv(next_fd, &mtype, tx, max_rep, &mlen, NULL) != P36_RPC_OK) {
                        rep.status = -3;
                        p36_rpc_send(cfd, P36_RPC_MSG_RESULT, &rep, sizeof(rep), NULL);
                        break;
                    }
                    if (p36_rpc_send(cfd, P36_RPC_MSG_RESULT, tx, mlen, NULL) != P36_RPC_OK) break;
                }
            }
        }
        close(cfd);
    }
    free(logits_buf); free(h_out); free(h_in); free(tx); free(rx);
    close(lfd);
    if (next_fd >= 0) close(next_fd);
    p36_session_free(sess);
    p36_engine_close(e);
    return 0;
}

static int mg_run_coordinator(const char *model, const char *ip, int port, uint32_t cut,
                              int ctx, int chunk, const char *prompt, const char *prompt_file,
                              const char *token_ids_csv,
                              bool raw_prompt, bool nothink, int n_gen, bool f16_wire,
                              const char *chat_tpl, const char *dump_logits_path,
                              bool use_cuda, int cuda_dev) {
    p36_engine *e = mg_open_stage_engine(model, 0u, cut, ctx, chunk, chat_tpl, use_cuda, cuda_dev);
    if (!e) return 1;
    uint32_t n_layer = 0, H = 0, V = 0, s_lo = 0, s_hi = 0;
    if (p36_mg_stage_dims(e, &n_layer, &H, &V, &s_lo, &s_hi) != 0) {
        fprintf(stderr, "p36-stage --muse-glimmer: model is not Muse-Glimmer\n");
        p36_engine_close(e);
        return 1;
    }
    p36_session *sess = NULL;
    if (p36_session_create(&sess, e, ctx) != 0 || !sess) {
        fprintf(stderr, "p36-stage mg-coord: session create failed\n");
        p36_engine_close(e);
        return 1;
    }

    char *prompt_alloc = NULL;
    if (prompt_file) {
        FILE *fp = fopen(prompt_file, "rb");
        if (!fp) { fprintf(stderr, "cannot open %s\n", prompt_file); return 1; }
        fseek(fp, 0, SEEK_END);
        long sz = ftell(fp);
        fseek(fp, 0, SEEK_SET);
        prompt_alloc = malloc((size_t)sz + 1);
        if (fread(prompt_alloc, 1, (size_t)sz, fp) != (size_t)sz) { fclose(fp); return 1; }
        prompt_alloc[sz] = '\0';
        fclose(fp);
        prompt = prompt_alloc;
    }
    if (!prompt) prompt = "What is the capital of France?";

    p36_tokens toks = {0};
    if (token_ids_csv && token_ids_csv[0]) {
        const char *p = token_ids_csv;
        int cap = 64, len = 0;
        int *v = malloc((size_t)cap * sizeof(int));
        while (*p) {
            while (*p == ' ' || *p == ',') p++;
            if (!*p) break;
            char *end = NULL;
            long id = strtol(p, &end, 10);
            if (end == p) break;
            if (len >= cap) { cap *= 2; v = realloc(v, (size_t)cap * sizeof(int)); }
            v[len++] = (int)id;
            p = end;
        }
        toks.v = v; toks.len = len; toks.cap = cap;
    } else if (raw_prompt) {
        p36_tokenize_text(e, prompt, &toks);
    } else {
        p36_encode_chat_prompt(e, "", prompt, nothink ? P36_THINK_NONE : P36_THINK_HIGH, &toks);
    }
    if (toks.len <= 0) {
        fprintf(stderr, "p36-stage mg-coord: empty tokenized prompt\n");
        return 1;
    }

    fprintf(stderr, "p36-stage mg-coord [0,%u): connecting to %s:%d (prompt=%d tok, wire=%s)...\n",
            cut, ip, port, toks.len, f16_wire ? "f16" : "f32");
    int fd = p36_rpc_connect(ip, port, 30000);
    if (fd < 0) {
        fprintf(stderr, "p36-stage mg-coord: connect failed: %s\n", p36_rpc_strerror(fd));
        return 1;
    }
    p36_rpc_tune_socket(fd);

    /* Reset worker session */
    mg_req_hdr rreq = { MG_OP_RESET, 0u, 0u, 0u };
    mg_rep_hdr rrep;
    uint32_t rtype = 0;
    size_t rlen = 0;
    if (p36_rpc_send(fd, P36_RPC_MSG_WORK, &rreq, sizeof(rreq), NULL) != P36_RPC_OK ||
        p36_rpc_recv(fd, &rtype, &rrep, sizeof(rrep), &rlen, NULL) != P36_RPC_OK ||
        rrep.status != 0) {
        fprintf(stderr, "p36-stage mg-coord: worker reset failed\n");
        return 1;
    }

    const uint32_t max_tok = p36_engine_prefill_chunk(e);
    const size_t tx_cap = sizeof(mg_req_hdr) + (size_t)max_tok * H * sizeof(float);
    const size_t rx_cap = sizeof(mg_rep_hdr) + (size_t)V * sizeof(float);
    uint8_t *tx = malloc(tx_cap);
    uint8_t *rx = malloc(rx_cap);
    float *h_out = malloc((size_t)max_tok * H * sizeof(float));

    /* Async 1-in-flight chunk-pipelined prefill: overlaps coordinator chunk k with worker chunk k-1. */
    double t_pp0 = mg_now_ms();
    double pp_local_ms = 0.0, pp_remote_ms = 0.0;
    int32_t next_tok = -1;
    uint32_t pos = 0u;
    bool in_flight = false;
    while (pos < (uint32_t)toks.len) {
        uint32_t n = (uint32_t)toks.len - pos;
        if (n > max_tok) n = max_tok;
        const bool last_chunk = (pos + n == (uint32_t)toks.len);
        char err[256] = {0};
        double t0 = mg_now_ms();
        if (p36_mg_stage_forward(e, sess, toks.v + pos, n, pos, NULL, h_out, false, NULL, NULL, err, sizeof(err)) != 0) {
            fprintf(stderr, "p36-stage mg-coord prefill error: %s\n", err);
            return 1;
        }
        double t1 = mg_now_ms();
        pp_local_ms += (t1 - t0);

        if (in_flight) {
            if (p36_rpc_recv(fd, &rtype, rx, rx_cap, &rlen, NULL) != P36_RPC_OK) {
                fprintf(stderr, "p36-stage mg-coord RPC recv failed during prefill\n");
                return 1;
            }
            memcpy(&rrep, rx, sizeof(rrep));
            if (rrep.status != 0) {
                fprintf(stderr, "p36-stage mg-coord worker prefill status=%d\n", rrep.status);
                return 1;
            }
            in_flight = false;
        }

        mg_req_hdr req = {
            MG_OP_STEP, pos, n,
            (last_chunk ? MG_F_COMPUTE_LOGITS : 0u) |
            ((last_chunk && dump_logits_path) ? MG_F_WANT_LOGITS : 0u) |
            (f16_wire ? MG_F_F16_WIRE : 0u)
        };
        memcpy(tx, &req, sizeof(req));
        size_t pay = mg_pack_hidden(tx + sizeof(req), h_out, (size_t)n * H, f16_wire);
        if (p36_rpc_send(fd, P36_RPC_MSG_WORK, tx, sizeof(req) + pay, NULL) != P36_RPC_OK) {
            fprintf(stderr, "p36-stage mg-coord RPC send failed during prefill\n");
            return 1;
        }
        in_flight = true;
        double t2 = mg_now_ms();
        pp_remote_ms += (t2 - t1);
        pos += n;
    }
    if (in_flight) {
        double t1 = mg_now_ms();
        if (p36_rpc_recv(fd, &rtype, rx, rx_cap, &rlen, NULL) != P36_RPC_OK) {
            fprintf(stderr, "p36-stage mg-coord RPC final recv failed during prefill\n");
            return 1;
        }
        double t2 = mg_now_ms();
        pp_remote_ms += (t2 - t1);
        memcpy(&rrep, rx, sizeof(rrep));
        if (rrep.status != 0) {
            fprintf(stderr, "p36-stage mg-coord worker final prefill status=%d\n", rrep.status);
            return 1;
        }
        next_tok = rrep.top1_id;
        if (dump_logits_path && rrep.n_logits == V) {
            FILE *df = fopen(dump_logits_path, "wb");
            if (df) {
                fwrite(rx + sizeof(mg_rep_hdr), sizeof(float), V, df);
                fclose(df);
            }
        }
    }
    double t_pp_ms = mg_now_ms() - t_pp0;

    /* Decode */
    const int eos_id = p36_token_eos(e);
    int generated = 0;
    double tg_local_ms = 0.0, tg_remote_ms = 0.0;
    double t_tg0 = mg_now_ms();

    for (int step = 0; step < n_gen && next_tok >= 0; step++) {
        if (next_tok == eos_id) break;
        size_t plen = 0;
        char *piece = p36_token_text(e, next_tok, &plen);
        if (piece) { fwrite(piece, 1, plen, stdout); fflush(stdout); free(piece); }
        generated++;
        if (step + 1 >= n_gen) break;

        int tok_in = next_tok;
        char err[256] = {0};
        double t0 = mg_now_ms();
        if (p36_mg_stage_forward(e, sess, &tok_in, 1u, pos, NULL, h_out, false, NULL, NULL, err, sizeof(err)) != 0) {
            fprintf(stderr, "\np36-stage mg-coord decode error: %s\n", err);
            return 1;
        }
        double t1 = mg_now_ms();
        tg_local_ms += (t1 - t0);

        mg_req_hdr req = { MG_OP_STEP, pos, 1u, MG_F_COMPUTE_LOGITS | (f16_wire ? MG_F_F16_WIRE : 0u) };
        memcpy(tx, &req, sizeof(req));
        size_t pay = mg_pack_hidden(tx + sizeof(req), h_out, H, f16_wire);
        if (p36_rpc_send(fd, P36_RPC_MSG_WORK, tx, sizeof(req) + pay, NULL) != P36_RPC_OK ||
            p36_rpc_recv(fd, &rtype, rx, rx_cap, &rlen, NULL) != P36_RPC_OK) {
            fprintf(stderr, "\np36-stage mg-coord RPC failed during decode\n");
            return 1;
        }
        double t2 = mg_now_ms();
        tg_remote_ms += (t2 - t1);

        memcpy(&rrep, rx, sizeof(rrep));
        if (rrep.status != 0) {
            fprintf(stderr, "\np36-stage mg-coord worker decode status=%d\n", rrep.status);
            return 1;
        }
        next_tok = rrep.top1_id;
        pos++;
    }
    double t_tg_ms = mg_now_ms() - t_tg0;
    fputc('\n', stdout);
    int tg_steps = generated > 1 ? generated - 1 : 0;
    fprintf(stderr,
            "p36-stage mg-coord: prefill %d tok in %.1f ms (%.2f t/s; local=%.1f ms, net+worker=%.1f ms)\n"
            "p36-stage mg-coord: decode  %d tok (%d steps) in %.1f ms (%.2f t/s; avg local=%.2f ms, net+worker=%.2f ms)\n",
            toks.len, t_pp_ms, (double)toks.len * 1000.0 / (t_pp_ms > 0.001 ? t_pp_ms : 0.001),
            pp_local_ms, pp_remote_ms,
            generated, tg_steps, t_tg_ms,
            tg_steps > 0 ? (double)tg_steps * 1000.0 / (t_tg_ms > 0.001 ? t_tg_ms : 0.001) : 0.0,
            tg_steps > 0 ? tg_local_ms / tg_steps : 0.0,
            tg_steps > 0 ? tg_remote_ms / tg_steps : 0.0);

    free(h_out); free(rx); free(tx);
    free(prompt_alloc);
    p36_tokens_free(&toks);
    close(fd);
    p36_session_free(sess);
    p36_engine_close(e);
    return 0;
}

static int mg_stage_main(int argc, char **argv) {
    const char *role = NULL, *model = NULL, *listen_ip = "0.0.0.0", *connect_ip = NULL;
    const char *prompt = NULL, *prompt_file = NULL, *token_ids_csv = NULL, *dump_logits = NULL, *chat_tpl = NULL;
    int listen_port = 0, connect_port = 0, ctx = 4096, chunk = 0, n_gen = 64, cuda_dev = 0;
    uint32_t lo = 0u, hi = 52u, cut = 26u;
    bool raw_prompt = false, nothink = false, f16_wire = false, use_cuda = false;

    /* The same switches as the Qwen4 CUDA backend: --cuda or P36_CUDA_BACKEND=1, and P36_CUDA_DEVICE. */
    const char *cu_dev = getenv("P36_CUDA_DEVICE");
    use_cuda = p36_gpu_cuda_selected();
    if (cu_dev && cu_dev[0]) cuda_dev = atoi(cu_dev);
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--muse-glimmer")) continue;
        else if (!strcmp(argv[i], "--cuda")) use_cuda = true;
        else if (!strcmp(argv[i], "--cuda-dev") && i + 1 < argc) cuda_dev = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--role") && i + 1 < argc) role = argv[++i];
        else if ((!strcmp(argv[i], "-m") || !strcmp(argv[i], "--model")) && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--listen") && i + 2 < argc) { listen_ip = argv[++i]; listen_port = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--connect") && i + 2 < argc) { connect_ip = argv[++i]; connect_port = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--range") && i + 2 < argc) { lo = (uint32_t)atoi(argv[++i]); hi = (uint32_t)atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--cut") && i + 1 < argc) cut = (uint32_t)atoi(argv[++i]);
        else if ((!strcmp(argv[i], "-c") || !strcmp(argv[i], "--ctx")) && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--prefill-chunk") && i + 1 < argc) chunk = atoi(argv[++i]);
        else if ((!strcmp(argv[i], "-p") || !strcmp(argv[i], "--prompt")) && i + 1 < argc) prompt = argv[++i];
        else if (!strcmp(argv[i], "--prompt-file") && i + 1 < argc) prompt_file = argv[++i];
        else if (!strcmp(argv[i], "--token-ids") && i + 1 < argc) token_ids_csv = argv[++i];
        else if ((!strcmp(argv[i], "-n") || !strcmp(argv[i], "--tokens")) && i + 1 < argc) n_gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--raw-prompt")) raw_prompt = true;
        else if (!strcmp(argv[i], "--nothink")) nothink = true;
        else if (!strcmp(argv[i], "--think")) nothink = false;
        else if (!strcmp(argv[i], "--f16-wire")) f16_wire = true;
        else if (!strcmp(argv[i], "--chat-template") && i + 1 < argc) chat_tpl = argv[++i];
        else if (!strcmp(argv[i], "--dump-logits") && i + 1 < argc) dump_logits = argv[++i];
    }

    if (!role || !model) {
        fprintf(stderr,
                "Usage:\n"
                "  p36-stage --muse-glimmer --role worker --listen IP PORT -m BCQ_DIR --range LO HI [--connect NEXT_IP NEXT_PORT] [--ctx N]\n"
                "  p36-stage --muse-glimmer --role coordinator --connect IP PORT -m BCQ_DIR --cut C [-p PROMPT] [-n TOK] [--nothink] [--f16-wire] [--dump-logits FILE]\n");
        return 1;
    }
    if (!strcmp(role, "worker")) {
        return mg_run_worker(model, listen_ip, listen_port, connect_ip, connect_port, lo, hi, ctx, chunk, use_cuda, cuda_dev);
    }
    if (!strcmp(role, "coordinator")) {
        if (!connect_ip || connect_port <= 0) {
            fprintf(stderr, "p36-stage --muse-glimmer coordinator needs --connect IP PORT\n");
            return 1;
        }
        return mg_run_coordinator(model, connect_ip, connect_port, cut, ctx, chunk,
                                  prompt, prompt_file, token_ids_csv, raw_prompt, nothink, n_gen, f16_wire, chat_tpl, dump_logits, use_cuda, cuda_dev);
    }
    fprintf(stderr, "p36-stage --muse-glimmer: unknown --role '%s'\n", role);
    return 1;
}
