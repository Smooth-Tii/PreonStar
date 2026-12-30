#include "p36_memguard.h"
#include "p36_hud_assets.h"

static int g_mem_guard_cli_mib = -1;
static volatile sig_atomic_t g_exit_on_device_loss = 0;
static volatile sig_atomic_t g_device_lost_exit = 0;

#ifndef P36_NO_GPU
int p36_gpu_device_lost(void);
static bool server_gpu_device_lost(void) { return p36_gpu_device_lost() != 0; }
#else
static bool server_gpu_device_lost(void) { return false; }
#endif

static bool server_mem_read_proc_cb(p36_mem_info *out, void *ctx) {
    (void)ctx;
    return p36_mem_read_proc(out);
}

static bool server_mem_reclaim_cb(void *ctx) {
    return server_trim_idle_scratch((server *)ctx, false);
}

static void server_check_device_loss_exit(void) {
    if (!g_exit_on_device_loss || !server_gpu_device_lost()) return;
    if (__atomic_exchange_n(&g_device_lost_exit, 1, __ATOMIC_ACQ_REL) == 0) {
        server_log(P36_LOG_DEFAULT,
                   "p36-server: fatal: Vulkan device lost (--exit-on-device-loss); "
                   "exiting with status 75 for supervisor restart");
        g_stop_requested = 1;
        int fd = (int)g_stop_pipe_wr;
        if (fd >= 0) {
            char b = 1;
            ssize_t r = write(fd, &b, 1);
            (void)r;
        }
    }
}

static ssize_t recv_with_deadline(int fd, void *dst, size_t cap, long long deadline) {
    for (;;) {
        if (g_stop_requested) return -1;
        long long rem = deadline - wall_ms();
        if (rem <= 0) return -1;
        struct pollfd pfd = {.fd = fd, .events = POLLIN};
        int timeout = rem > 250 ? 250 : (int)rem;
        int rc = poll(&pfd, 1, timeout);
        if (rc < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (rc == 0) continue;
        ssize_t n = recv(fd, dst, cap, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        return n;
    }
}

#define P36_HTTP_KEEPALIVE_IDLE_SEC 5
#define P36_HTTP_KEEPALIVE_MAX_REQS 100
#define P36_HTTP_MAX_CLIENTS 64
#define P36_HTTP_KEEPALIVE_CLIENT_LIMIT (P36_HTTP_MAX_CLIENTS / 2)
#define P36_HTTP_MAX_HEADER (64u * 1024u)
#define P36_HTTP_MAX_BODY (64u * 1024u * 1024u)
#define P36_HTTP_MAX_CHUNK_LINE 256u
#define P36_HTTP_MAX_TRAILER_BYTES 8192u
#define P36_HTTP_MAX_TRAILER_LINES 64u

typedef struct {
    buf carry;
    int err_code;
    const char *err_msg;
    bool eof_clean;
    bool timed_out;
    bool keep_alive;
} http_conn_state;

static bool header_has_ws_before_colon(const char *line, size_t len, const char *name) {
    size_t nlen = strlen(name);
    if (len <= nlen || strncasecmp(line, name, nlen) != 0) return false;
    size_t i = nlen;
    if (line[i] != ' ' && line[i] != '\t') return false;
    while (i < len && (line[i] == ' ' || line[i] == '\t')) i++;
    return i < len && line[i] == ':';
}

static bool parse_http_request_line(const char *hdr, size_t hend, http_request *r,
                                    int *http_minor_out, int *err_code,
                                    const char **err_msg) {
    size_t line_len = 0;
    while (line_len < hend && hdr[line_len] != '\n') line_len++;
    if (line_len >= 512) {
        r->uri_too_long = true;
        *err_code = 414;
        *err_msg = "request URI too long";
        return false;
    }
    if (memchr(hdr, '\0', line_len) != NULL) {
        *err_code = 400;
        *err_msg = "bad HTTP request";
        return false;
    }
    char line[512];
    memcpy(line, hdr, line_len);
    line[line_len] = '\0';
    if (line_len > 0 && line[line_len - 1] == '\r') line[--line_len] = '\0';

    const char *p = line;
    const char *m_start = p;
    while (*p && *p != ' ' && *p != '\t') p++;
    size_t m_len = (size_t)(p - m_start);
    if (m_len == 0 || m_len >= sizeof(r->method)) {
        *err_code = 400;
        *err_msg = "bad HTTP request";
        return false;
    }
    memcpy(r->method, m_start, m_len);
    r->method[m_len] = '\0';

    while (*p == ' ' || *p == '\t') p++;
    const char *u_start = p;
    while (*p && *p != ' ' && *p != '\t') p++;
    size_t u_len = (size_t)(p - u_start);
    if (u_len == 0 || u_len >= 512) {
        if (u_len >= sizeof(r->path)) {
            r->uri_too_long = true;
            *err_code = 414;
            *err_msg = "request URI too long";
        } else {
            *err_code = 400;
            *err_msg = "bad HTTP request";
        }
        return false;
    }

    const char *q = memchr(u_start, '?', u_len);
    size_t path_len = q ? (size_t)(q - u_start) : u_len;
    size_t query_len = q ? (u_len - path_len - 1) : 0;
    if (path_len >= sizeof(r->path) || query_len >= sizeof(r->query)) {
        r->uri_too_long = true;
        *err_code = 414;
        *err_msg = "request URI too long";
        return false;
    }
    memcpy(r->path, u_start, path_len);
    r->path[path_len] = '\0';
    if (q) {
        memcpy(r->query, q + 1, query_len);
        r->query[query_len] = '\0';
    } else {
        r->query[0] = '\0';
    }

    while (*p == ' ' || *p == '\t') p++;
    if (*p == '\0') {
        *http_minor_out = 0;
        return true;
    }
    const char *v_start = p;
    while (*p && *p != ' ' && *p != '\t') p++;
    size_t v_len = (size_t)(p - v_start);
    while (*p == ' ' || *p == '\t') p++;
    if (*p != '\0') {
        *err_code = 400;
        *err_msg = "bad HTTP request";
        return false;
    }
    if (v_len == 8 && memcmp(v_start, "HTTP/1.1", 8) == 0) {
        *http_minor_out = 1;
    } else if (v_len == 8 && memcmp(v_start, "HTTP/1.0", 8) == 0) {
        *http_minor_out = 0;
    } else {
        *err_code = 400;
        *err_msg = "unsupported HTTP version";
        return false;
    }
    return true;
}

static bool header_inspect_framing(const char *h, size_t n, int http_minor,
                                   bool *is_chunked_out, bool *keep_alive_out,
                                   int *err_code, const char **err_msg) {
    bool has_te = false;
    bool has_cl = false;
    bool te_malformed = false;
    bool te_unsupported = false;
    size_t te_count = 0;
    bool conn_close = false;
    bool conn_keep_alive = false;

    const char *p = h;
    const char *end = h + n;
    while (p < end && *p != '\n') p++;
    if (p < end) p++;

    while (p < end) {
        const char *line = p;
        while (p < end && *p != '\n') p++;
        size_t len = (size_t)(p - line);
        if (len && line[len - 1] == '\r') len--;
        if (p < end) p++;
        if (len == 0) break;

        if (memchr(line, '\0', len) != NULL) {
            *err_code = 400;
            *err_msg = "bad HTTP header";
            return false;
        }
        if (header_has_ws_before_colon(line, len, "Transfer-Encoding") ||
            header_has_ws_before_colon(line, len, "Content-Length")) {
            *err_code = 400;
            *err_msg = "invalid whitespace before header colon";
            return false;
        }
        if (len >= 15 && strncasecmp(line, "Content-Length:", 15) == 0) {
            has_cl = true;
        } else if (len >= 18 && strncasecmp(line, "Transfer-Encoding:", 18) == 0) {
            has_te = true;
            const char *v = line + 18;
            const char *lend = line + len;
            for (;;) {
                const char *comma = memchr(v, ',', (size_t)(lend - v));
                const char *seg_end = comma ? comma : lend;
                const char *ts = v;
                const char *te = seg_end;
                while (ts < te && (*ts == ' ' || *ts == '\t')) ts++;
                while (te > ts && (te[-1] == ' ' || te[-1] == '\t')) te--;
                if (ts == te) {
                    te_malformed = true;
                } else {
                    te_count++;
                    size_t tlen = (size_t)(te - ts);
                    if (tlen != 7 || strncasecmp(ts, "chunked", 7) != 0 || te_count > 1) {
                        te_unsupported = true;
                    }
                }
                if (!comma) break;
                v = comma + 1;
            }
        } else if (len >= 11 && strncasecmp(line, "Connection:", 11) == 0) {
            const char *v = line + 11;
            const char *lend = line + len;
            for (;;) {
                const char *comma = memchr(v, ',', (size_t)(lend - v));
                const char *seg_end = comma ? comma : lend;
                const char *ts = v;
                const char *te = seg_end;
                while (ts < te && (*ts == ' ' || *ts == '\t')) ts++;
                while (te > ts && (te[-1] == ' ' || te[-1] == '\t')) te--;
                size_t tlen = (size_t)(te - ts);
                if (tlen == 5 && strncasecmp(ts, "close", 5) == 0) conn_close = true;
                else if (tlen == 10 && strncasecmp(ts, "keep-alive", 10) == 0) conn_keep_alive = true;
                if (!comma) break;
                v = comma + 1;
            }
        }
    }

    if (has_te && has_cl) {
        *err_code = 400;
        *err_msg = "conflicting Transfer-Encoding and Content-Length headers";
        return false;
    }
    if (has_te) {
        if (te_malformed) {
            *err_code = 400;
            *err_msg = "malformed Transfer-Encoding header";
            return false;
        }
        if (te_unsupported || te_count != 1) {
            *err_code = 501;
            *err_msg = "unsupported Transfer-Encoding; only single chunked is supported";
            return false;
        }
        *is_chunked_out = true;
    } else {
        if (header_is_chunked(h, n)) {
            *err_code = 501;
            *err_msg = "unsupported Transfer-Encoding";
            return false;
        }
        *is_chunked_out = false;
    }

    *keep_alive_out = (http_minor >= 1) ? !conn_close : (conn_keep_alive && !conn_close);
    return true;
}

static bool chunked_ensure_crlf_line(int fd, buf *b, size_t pos, size_t max_line_bytes,
                                     long long deadline, size_t *line_end_out,
                                     int *err_code, const char **err_msg) {
    size_t scanned = pos;
    for (;;) {
        while (scanned < b->len) {
            char c = b->ptr[scanned];
            if (c == '\0') {
                *err_code = 400;
                *err_msg = "invalid NUL in chunked framing";
                return false;
            }
            if (c == '\n') {
                if (scanned == pos || b->ptr[scanned - 1] != '\r') {
                    *err_code = 400;
                    *err_msg = "chunked framing requires CRLF";
                    return false;
                }
                size_t line_len = (scanned - 1) - pos;
                if (line_len > max_line_bytes) {
                    *err_code = 400;
                    *err_msg = "chunked line too long";
                    return false;
                }
                *line_end_out = scanned + 1;
                return true;
            }
            size_t cur_len = scanned - pos;
            if (cur_len > max_line_bytes) {
                *err_code = 400;
                *err_msg = "chunked line too long";
                return false;
            }
            scanned++;
        }
        if (fd < 0) {
            *err_code = 400;
            *err_msg = "truncated chunked body";
            return false;
        }
        char tmp[4096];
        ssize_t n = recv_with_deadline(fd, tmp, sizeof(tmp), deadline);
        if (n <= 0) {
            *err_code = 400;
            *err_msg = (n < 0) ? "chunked body read timeout" : "truncated chunked body";
            return false;
        }
        buf_append(b, tmp, (size_t)n);
    }
}

static bool chunked_parse_size_line(const char *line, size_t line_len,
                                    uint64_t *size_out,
                                    int *err_code, const char **err_msg) {
    if (line_len == 0) {
        *err_code = 400;
        *err_msg = "empty chunk size";
        return false;
    }
    uint64_t size = 0;
    size_t k = 0;
    while (k < line_len) {
        unsigned char c = (unsigned char)line[k];
        uint64_t d;
        if (c >= '0' && c <= '9') d = (uint64_t)(c - '0');
        else if (c >= 'a' && c <= 'f') d = (uint64_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') d = (uint64_t)(c - 'A' + 10);
        else break;
        if (size > (UINT64_MAX - d) / 16u) {
            *err_code = 400;
            *err_msg = "chunk size overflow";
            return false;
        }
        size = size * 16u + d;
        k++;
    }
    if (k == 0) {
        *err_code = 400;
        *err_msg = "invalid chunk size";
        return false;
    }
    if (k < line_len) {
        while (k < line_len && (line[k] == ' ' || line[k] == '\t')) k++;
        if (k >= line_len || line[k] != ';') {
            *err_code = 400;
            *err_msg = "invalid chunk size syntax";
            return false;
        }
        for (size_t j = k + 1; j < line_len; j++) {
            unsigned char c = (unsigned char)line[j];
            if ((c < 0x20 && c != '\t') || c == 0x7f) {
                *err_code = 400;
                *err_msg = "invalid chunk extension";
                return false;
            }
        }
    }
    *size_out = size;
    return true;
}

static bool read_http_chunked_body(int fd, buf *b, size_t pos, size_t max_body,
                                   long long body_deadline,
                                   char **body_out, size_t *body_len_out,
                                   int *err_code, const char **err_msg) {
    buf decoded = {0};
    for (;;) {
        if (pos > 65536u) {
            size_t rem = b->len - pos;
            if (rem > 0) memmove(b->ptr, b->ptr + pos, rem);
            b->len = rem;
            pos = 0;
        }
        size_t line_end = 0;
        if (!chunked_ensure_crlf_line(fd, b, pos, P36_HTTP_MAX_CHUNK_LINE,
                                      body_deadline, &line_end, err_code, err_msg)) {
            goto fail;
        }
        size_t line_len = (line_end - 2) - pos;
        uint64_t chunk_size = 0;
        if (!chunked_parse_size_line(b->ptr + pos, line_len, &chunk_size,
                                     err_code, err_msg)) {
            goto fail;
        }
        pos = line_end;

        if (chunk_size == 0) {
            size_t trailer_bytes = 0;
            size_t trailer_lines = 0;
            for (;;) {
                size_t tline_end = 0;
                if (!chunked_ensure_crlf_line(fd, b, pos,
                                              P36_HTTP_MAX_TRAILER_BYTES - trailer_bytes,
                                              body_deadline, &tline_end,
                                              err_code, err_msg)) {
                    goto fail;
                }
                size_t tline_len = (tline_end - 2) - pos;
                const char *tline = b->ptr + pos;
                pos = tline_end;
                if (tline_len == 0) break;
                trailer_lines++;
                trailer_bytes += tline_len + 2;
                if (trailer_lines > P36_HTTP_MAX_TRAILER_LINES ||
                    trailer_bytes > P36_HTTP_MAX_TRAILER_BYTES) {
                    *err_code = 400;
                    *err_msg = "chunked trailers too large";
                    goto fail;
                }
                if (!memchr(tline, ':', tline_len) ||
                    header_has_ws_before_colon(tline, tline_len, "Transfer-Encoding") ||
                    header_has_ws_before_colon(tline, tline_len, "Content-Length") ||
                    (tline_len >= 18 && strncasecmp(tline, "Transfer-Encoding:", 18) == 0) ||
                    (tline_len >= 15 && strncasecmp(tline, "Content-Length:", 15) == 0)) {
                    *err_code = 400;
                    *err_msg = "invalid chunked trailer";
                    goto fail;
                }
                for (size_t j = 0; j < tline_len; j++) {
                    unsigned char c = (unsigned char)tline[j];
                    if ((c < 0x20 && c != '\t') || c == 0x7f) {
                        *err_code = 400;
                        *err_msg = "invalid chunked trailer";
                        goto fail;
                    }
                }
            }
            if (pos < b->len) {
                *err_code = 400;
                *err_msg = "trailing bytes after chunked body";
                goto fail;
            }
            break;
        }

        if (chunk_size > (uint64_t)(max_body - decoded.len)) {
            *err_code = 413;
            *err_msg = "chunked request body too large";
            goto fail;
        }
        size_t need = (size_t)chunk_size;
        if (pos < b->len) {
            size_t avail = b->len - pos;
            size_t take = avail < need ? avail : need;
            buf_append(&decoded, b->ptr + pos, take);
            pos += take;
            need -= take;
        }
        if (pos == b->len) {
            b->len = 0;
            pos = 0;
        }
        while (need > 0) {
            if (fd < 0) {
                *err_code = 400;
                *err_msg = "truncated chunked body";
                goto fail;
            }
            char tmp[8192];
            ssize_t n = recv_with_deadline(fd, tmp, sizeof(tmp), body_deadline);
            if (n <= 0) {
                *err_code = 400;
                *err_msg = (n < 0) ? "chunked body read timeout" : "truncated chunked body";
                goto fail;
            }
            size_t got = (size_t)n;
            size_t take = got < need ? got : need;
            buf_append(&decoded, tmp, take);
            need -= take;
            if (got > take) buf_append(b, tmp + take, got - take);
        }
        while (b->len - pos < 2) {
            if (fd < 0) {
                *err_code = 400;
                *err_msg = "missing CRLF after chunk data";
                goto fail;
            }
            char tmp[256];
            ssize_t n = recv_with_deadline(fd, tmp, sizeof(tmp), body_deadline);
            if (n <= 0) {
                *err_code = 400;
                *err_msg = (n < 0) ? "chunked body read timeout" : "missing CRLF after chunk data";
                goto fail;
            }
            buf_append(b, tmp, (size_t)n);
        }
        if (b->ptr[pos] != '\r' || b->ptr[pos + 1] != '\n') {
            *err_code = 400;
            *err_msg = "missing CRLF after chunk data";
            goto fail;
        }
        pos += 2;
        if (pos == b->len) {
            b->len = 0;
            pos = 0;
        }
    }

    *body_len_out = decoded.len;
    *body_out = buf_take(&decoded);
    return true;

fail:
    buf_free(&decoded);
    return false;
}

static bool read_http_request_conn(int fd, http_request *r, http_conn_state *conn,
                                   int idle_timeout_sec) {
    memset(r, 0, sizeof(*r));
    if (conn) {
        conn->err_code = 0;
        conn->err_msg = NULL;
        conn->eof_clean = false;
        conn->timed_out = false;
        conn->keep_alive = false;
    }

    buf b = {0};
    if (conn && conn->carry.len > 0) {
        b = conn->carry;
        memset(&conn->carry, 0, sizeof(conn->carry));
    }

    ssize_t hend = b.len > 0 ? header_end(b.ptr, b.len) : -1;
    const size_t max_header = P36_HTTP_MAX_HEADER;
    const size_t max_body = P36_HTTP_MAX_BODY;
    int err_code = 400;
    const char *err_msg = "bad HTTP request";

    if (hend < 0 && b.len == 0) {
        const long long first_deadline = wall_ms() + (long long)idle_timeout_sec * 1000;
        char tmp[4096];
        ssize_t n = recv_with_deadline(fd, tmp, sizeof(tmp), first_deadline);
        if (n <= 0) {
            if (conn) {
                conn->eof_clean = true;
                conn->timed_out = (n < 0);
                conn->err_code = 400;
                conn->err_msg = (n < 0) ? "request read timeout" : "empty HTTP request";
            }
            goto fail;
        }
        buf_append(&b, tmp, (size_t)n);
        hend = header_end(b.ptr, b.len);
    }

    const long long header_deadline = wall_ms() + (long long)P36_SERVER_IO_TIMEOUT_SEC * 1000;
    while (hend < 0 && b.len < max_header) {
        char tmp[4096];
        ssize_t n = recv_with_deadline(fd, tmp, sizeof(tmp), header_deadline);
        if (n <= 0) {
            if (conn) conn->timed_out = (n < 0);
            err_code = 400;
            err_msg = (n < 0) ? "request read timeout" : "incomplete HTTP headers";
            goto fail;
        }
        buf_append(&b, tmp, (size_t)n);
        hend = header_end(b.ptr, b.len);
    }
    if (hend < 0) {
        err_code = 400;
        err_msg = "HTTP headers too large";
        goto fail;
    }

    {
        char origin[512];
        header_origin(b.ptr, (size_t)hend, origin, sizeof(origin));
        cors_set_fd_origin(fd, origin);
    }

    int http_minor = 1;
    if (!parse_http_request_line(b.ptr, (size_t)hend, r, &http_minor, &err_code, &err_msg)) {
        goto fail;
    }

    bool is_chunked = false;
    bool keep_alive = false;
    if (!header_inspect_framing(b.ptr, (size_t)hend, http_minor, &is_chunked,
                                &keep_alive, &err_code, &err_msg)) {
        if (err_code == 501) r->chunked = true;
        goto fail;
    }
    r->chunked = is_chunked;
    if (conn) conn->keep_alive = keep_alive;

    header_api_key(b.ptr, (size_t)hend, r->api_key, sizeof(r->api_key));

    const long long body_deadline = wall_ms() + 60000;
    if (is_chunked) {
        if (b.len == (size_t)hend && header_expects_continue(b.ptr, (size_t)hend)) {
            static const char cont[] = "HTTP/1.1 100 Continue\r\n\r\n";
            if (!send_all(fd, cont, sizeof(cont) - 1)) goto fail;
        }
        if (!read_http_chunked_body(fd, &b, (size_t)hend, max_body, body_deadline,
                                    &r->body, &r->body_len, &err_code, &err_msg)) {
            goto fail;
        }
        buf_free(&b);
        return true;
    }

    long clen = content_length(b.ptr, (size_t)hend);
    if (clen < 0) {
        err_code = 400;
        err_msg = "invalid Content-Length";
        goto fail;
    }
    if ((size_t)clen > max_body) {
        err_code = 413;
        err_msg = "request body too large";
        goto fail;
    }
    if (clen > 0 && b.len < (size_t)hend + (size_t)clen &&
        header_expects_continue(b.ptr, (size_t)hend)) {
        static const char cont[] = "HTTP/1.1 100 Continue\r\n\r\n";
        if (!send_all(fd, cont, sizeof(cont) - 1)) goto fail;
    }
    while (b.len < (size_t)hend + (size_t)clen) {
        char tmp[8192];
        ssize_t n = recv_with_deadline(fd, tmp, sizeof(tmp), body_deadline);
        if (n <= 0) {
            if (conn) conn->timed_out = (n < 0);
            err_code = 400;
            err_msg = (n < 0) ? "request body read timeout" : "incomplete request body";
            goto fail;
        }
        buf_append(&b, tmp, (size_t)n);
    }

    size_t consumed = (size_t)hend + (size_t)clen;
    r->body_len = (size_t)clen;
    r->body = xmalloc(r->body_len + 1);
    if (r->body_len > 0) memcpy(r->body, b.ptr + hend, r->body_len);
    r->body[r->body_len] = '\0';
    if (conn && b.len > consumed) {
        buf_append(&conn->carry, b.ptr + consumed, b.len - consumed);
    }
    buf_free(&b);
    return true;

fail:
    if (conn) {
        conn->err_code = err_code;
        conn->err_msg = err_msg;
    }
    buf_free(&b);
    return false;
}

#ifdef P36_SERVER_TEST
static bool read_http_request(int fd, http_request *r) {
    http_conn_state conn = {0};
    bool ok = read_http_request_conn(fd, r, &conn, P36_SERVER_IO_TIMEOUT_SEC);
    buf_free(&conn.carry);
    return ok;
}
#endif

/* Exact query parameter match. Values are not URL-decoded; the telemetry
 * routes only need the literal llama.cpp forms. */
static bool http_query_equals(const http_request *r, const char *key,
                              const char *value) {
    if (!r || !key || !value) return false;
    const size_t klen = strlen(key);
    const size_t vlen = strlen(value);
    const char *p = r->query;
    while (*p) {
        const char *amp = strchr(p, '&');
        size_t seglen = amp ? (size_t)(amp - p) : strlen(p);
        if (seglen == klen + 1 + vlen && !strncmp(p, key, klen) &&
            p[klen] == '=' && !strncmp(p + klen + 1, value, vlen))
            return true;
        if (!amp) break;
        p = amp + 1;
    }
    return false;
}

typedef struct {
    server *srv;
    int fd;
} client_arg;

static void append_model_json_profile(buf *b, int ctx, int default_tokens,
                                      const char *id, const char *name,
                                      bool vision, const char *status) {
    const int max_completion = default_tokens < ctx ? default_tokens : ctx;
    buf_puts(b, "{\"id\":");
    json_escape(b, id);
    buf_puts(b, ",\"object\":\"model\",\"created\":1767225600,"
                "\"owned_by\":\"p36.c\",\"name\":");
    json_escape(b, name);
    buf_printf(b,
        ","
        "\"context_length\":%d,"
        "\"meta\":{\"n_ctx\":%d,\"n_ctx_train\":%d},"
        "\"architecture\":{\"modality\":\"%s\","
            "\"input_modalities\":[%s],"
            "\"output_modalities\":[\"text\"]},"
        "\"top_provider\":{"
            "\"context_length\":%d,"
            "\"max_completion_tokens\":%d,"
            "\"is_moderated\":false},"
        "\"supported_parameters\":["
            "\"tools\","
            "\"tool_choice\","
            "\"max_tokens\","
            "\"temperature\","
            "\"top_p\","
            "\"top_k\","
            "\"min_p\","
            "\"ignore_eos\","
            "\"presence_penalty\","
            "\"frequency_penalty\","
            "\"repeat_penalty\","
            "\"stop\","
            "\"seed\","
            "\"stream\","
            "\"chat_template_kwargs\","
            "\"reasoning_effort\"]",
        ctx,
        ctx,
        ctx,
        vision ? "text+image->text" : "text->text",
        vision ? "\"text\",\"image\"" : "\"text\"",
        ctx,
        max_completion);
    if (status && status[0]) {
        buf_puts(b, ",\"status\":{\"value\":");
        json_escape(b, status);
        buf_putc(b, '}');
    }
    buf_putc(b, '}');
}

#ifdef P36_SERVER_TEST
static void append_model_json_values(buf *b, int ctx, int default_tokens) {
    append_model_json_profile(b, ctx, default_tokens,
                              "qwen3.6-35b-a3b", "Qwen 3.6 35B A3B", false, "loaded");
}
#endif

static void append_model_json(buf *b, const server *s) {
    const bool kat = p36_engine_is_kat_coder(s->engine);
    append_model_json_profile(b, p36_session_ctx(s->session), s->default_tokens,
                              server_model_id(s->engine),
                              kat ? "KAT-Coder V2.5 Dev" : "Qwen 3.6 35B A3B",
                              p36_engine_has_vision(s->engine), "loaded");
}

/* llama-server compatible /props: clients such as little-coder/pi probe it
 * for the context window and the vision modality. */
static bool send_props(server *s, int fd) {
    const bool loaded = s->engine != NULL && s->session != NULL;
    const int ctx = loaded ? p36_session_ctx(s->session)
                           : (s->base_ctx_size > 0 ? s->base_ctx_size : s->ctx_size);
    const bool vision = loaded && p36_engine_has_vision(s->engine);
    const char *id = "";
    if (s->model_count > 0) {
        if (s->model_current >= 0 && s->model_current < s->model_count)
            id = s->models[s->model_current].id;
    } else if (loaded) {
        id = server_model_id(s->engine);
    }
    buf b = {0};
    buf_printf(&b,
        "{\"default_generation_settings\":{\"n_ctx\":%d,\"params\":{\"n_predict\":%d}},"
        "\"n_ctx\":%d,\"total_slots\":%d,\"model_alias\":",
        ctx, s->default_tokens < ctx ? s->default_tokens : ctx, ctx,
        s->slot_count > 0 ? s->slot_count : 1);
    json_escape(&b, id);
    buf_puts(&b, ",\"model_path\":");
    json_escape(&b, id);
    buf_printf(&b, ",\"modalities\":{\"vision\":%s,\"audio\":false}",
               vision ? "true" : "false");
    if (s->qpool && s->engine) {
        p36_pool_status ps;
        if (p36_pool_get_status(s->engine, &ps)) {
            buf_puts(&b, ",\"qpool\":");
            append_qpool_props_json(&b, s, &ps);
        }
    }
    buf_puts(&b, "}\n");
    bool ok = http_response(fd, 200, "application/json", b.ptr);
    buf_free(&b);
    return ok;
}

static bool send_model(server *s, int fd) {
    buf b = {0};
    append_model_json(&b, s);
    buf_putc(&b, '\n');
    bool ok = http_response(fd, 200, "application/json", b.ptr);
    buf_free(&b);
    return ok;
}

static bool send_models(server *s, int fd) {
    buf b = {0};
    buf_puts(&b, "{\"object\":\"list\",\"data\":[");
    if (s->model_count == 0) {
        append_model_json(&b, s);
    } else {
        pthread_mutex_lock(&s->mu);
        const int cur = s->model_current;
        const int loading = s->model_loading;
        const int active_ctx = s->active_ctx_size > 0 ? s->active_ctx_size : s->ctx_size;
        const int base_ctx = s->base_ctx_size > 0 ? s->base_ctx_size : s->ctx_size;
        const bool cur_vis = s->active_has_vision;
        pthread_mutex_unlock(&s->mu);

        bool first = true;
        if (cur >= 0 && cur < s->model_count) {
            append_model_json_profile(&b, active_ctx, s->default_tokens,
                                      s->models[cur].id, s->models[cur].id,
                                      cur_vis, "loaded");
            first = false;
        }
        for (int i = 0; i < s->model_count; i++) {
            if (i == cur) continue;
            if (!first) buf_putc(&b, ',');
            first = false;
            const char *st = (i == loading) ? "loading" : "unloaded";
            append_model_json_profile(&b, base_ctx, s->default_tokens,
                                      s->models[i].id, s->models[i].id,
                                      s->models[i].vision != NULL, st);
        }
    }
    buf_puts(&b, "]}\n");
    bool ok = http_response(fd, 200, "application/json", b.ptr);
    buf_free(&b);
    return ok;
}

static int server_model_find(const server *s, const char *id) {
    if (!id) return -1;
    for (int i = 0; i < s->model_count; i++)
        if (!strcmp(s->models[i].id, id)) return i;
    return -1;
}

static bool send_catalog_model(server *s, int fd, const char *id) {
    int idx = server_model_find(s, id);
    if (idx < 0) return http_error(fd, 404, "unknown model");
    pthread_mutex_lock(&s->mu);
    const int cur = s->model_current;
    const int loading = s->model_loading;
    const int active_ctx = s->active_ctx_size > 0 ? s->active_ctx_size : s->ctx_size;
    const int base_ctx = s->base_ctx_size > 0 ? s->base_ctx_size : s->ctx_size;
    const bool cur_vis = s->active_has_vision;
    pthread_mutex_unlock(&s->mu);
    const char *st = (idx == cur) ? "loaded" : (idx == loading ? "loading" : "unloaded");
    buf b = {0};
    append_model_json_profile(&b, idx == cur ? active_ctx : base_ctx, s->default_tokens,
                              s->models[idx].id, s->models[idx].id,
                              idx == cur ? cur_vis : (s->models[idx].vision != NULL), st);
    buf_putc(&b, '\n');
    bool ok = http_response(fd, 200, "application/json", b.ptr);
    buf_free(&b);
    return ok;
}

/* The top-level "model" string of a request body, or NULL.  A real scan, not
 * strstr: tool schemas can carry nested "model" keys. */
static char *request_peek_model(const char *body) {
    const char *p = body;
    if (!p) return NULL;
    json_ws(&p);
    if (*p != '{') return NULL;
    p++;
    json_ws(&p);
    if (*p == '}') return NULL;
    for (;;) {
        char *key = NULL;
        if (!json_string(&p, &key)) return NULL;
        json_ws(&p);
        if (*p != ':') {
            free(key);
            return NULL;
        }
        p++;
        json_ws(&p);
        if (!strcmp(key, "model") && *p == '"') {
            char *val = NULL;
            free(key);
            return json_string(&p, &val) ? val : NULL;
        }
        free(key);
        if (!json_skip_value(&p)) return NULL;
        json_ws(&p);
        if (*p != ',') return NULL;
        p++;
    }
}

/* Validate a GGUF without risking the server: the engine's model checks
 * exit() on a mismatched shape, so they run in a child process. */
static bool server_model_probe(const char *path) {
    pid_t pid = fork();
    if (pid < 0) return false;
    if (pid == 0) {
        int nul = open("/dev/null", O_WRONLY);
        if (nul >= 0) {
            dup2(nul, STDOUT_FILENO);
            dup2(nul, STDERR_FILENO);
        }
        _exit(p36_inspect_model(path) == 0 ? 0 : 1);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

/* Identity read from a GGUF header: lowercase alphanumeric basename (or name),
 * architecture, and the width that pairs a model with a vision sidecar
 * (<arch>.embedding_length for models, clip.vision.projection_dim for clip). */
typedef struct {
    char key[128];
    char arch[64];
    uint64_t width;
} gguf_ident;

static bool gguf_rd(FILE *f, void *p, size_t n) { return fread(p, 1, n, f) == n; }

static bool gguf_skip_value_depth(FILE *f, uint32_t t, int depth) {
    static const uint8_t size[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (t > 12 || depth > 8) return false;
    if (t == 8) {
        uint64_t n;
        if (!gguf_rd(f, &n, 8) || n > (uint64_t)INT64_MAX) return false;
        return fseeko(f, (off_t)n, SEEK_CUR) == 0;
    }
    if (t == 9) {
        uint32_t et;
        uint64_t n;
        if (!gguf_rd(f, &et, 4) || !gguf_rd(f, &n, 8) || et > 12) return false;
        if (et != 8 && et != 9) {
            if (size[et] == 0 || n > (uint64_t)INT64_MAX / size[et]) return false;
            return fseeko(f, (off_t)(n * size[et]), SEEK_CUR) == 0;
        }
        if (n > 1000000u) return false;
        for (uint64_t i = 0; i < n; i++)
            if (!gguf_skip_value_depth(f, et, depth + 1)) return false;
        return true;
    }
    return fseeko(f, size[t], SEEK_CUR) == 0;
}

static bool gguf_skip_value(FILE *f, uint32_t t) {
    return gguf_skip_value_depth(f, t, 0);
}

static void gguf_norm(char *dst, size_t cap, const char *src, size_t n) {
    size_t o = 0;
    for (size_t i = 0; i < n && o + 1 < cap; i++)
        if (isalnum((unsigned char)src[i])) dst[o++] = (char)tolower((unsigned char)src[i]);
    dst[o] = 0;
}

static bool gguf_read_ident(const char *path, gguf_ident *id) {
    memset(id, 0, sizeof(*id));
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    uint32_t magic, ver;
    uint64_t nt, nk;
    bool ok = gguf_rd(f, &magic, 4) && magic == 0x46554747u && gguf_rd(f, &ver, 4) && ver >= 2 &&
              gguf_rd(f, &nt, 8) && gguf_rd(f, &nk, 8);
    char name[128] = "", base[128] = "";
    uint64_t emb = 0, proj = 0;
    char k[256];
    for (uint64_t i = 0; ok && i < nk; i++) {
        uint64_t kl;
        uint32_t t;
        if (!gguf_rd(f, &kl, 8) || kl >= sizeof(k) || !gguf_rd(f, k, kl) || !gguf_rd(f, &t, 4)) {
            ok = false;
            break;
        }
        k[kl] = 0;
        const size_t kn = strlen(k);
        char *sdst = !strcmp(k, "general.name") ? name : !strcmp(k, "general.basename") ? base
                   : !strcmp(k, "general.architecture") ? id->arch : NULL;
        if (t == 8 && sdst) {
            uint64_t n;
            char v[256];
            if (!gguf_rd(f, &n, 8) || n >= sizeof(v) || !gguf_rd(f, v, n)) { ok = false; break; }
            if (sdst == id->arch) snprintf(id->arch, sizeof(id->arch), "%.*s", (int)n, v);
            else gguf_norm(sdst, 128, v, n);
        } else if ((t == 4 || t == 10) &&
                   (!strcmp(k, "clip.vision.projection_dim") ||
                    (kn > 17 && !strcmp(k + kn - 17, ".embedding_length") && strncmp(k, "clip.", 5)))) {
            uint64_t v = 0;
            if (!gguf_rd(f, &v, t == 4 ? 4 : 8)) { ok = false; break; }
            if (k[0] == 'c') proj = v; else emb = v;
        } else {
            ok = gguf_skip_value(f, t);
        }
    }
    fclose(f);
    snprintf(id->key, sizeof(id->key), "%s", base[0] ? base : name);
    id->width = !strcmp(id->arch, "clip") ? proj : emb;
    return ok && id->arch[0];
}

static bool server_is_dir(const char *path) {
    struct stat st;
    return path && path[0] && stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}

static bool server_is_bcq_dir(const char *path) {
    if (!server_is_dir(path)) return false;
    buf mb = {0};
    buf_printf(&mb, "%s/bcq.json", path);
    struct stat st;
    bool ok = stat(mb.ptr, &st) == 0 && S_ISREG(st.st_mode);
    buf_free(&mb);
    return ok;
}

/* Read architecture and embedding width from a BCQ directory's bcq.json so
 * --vision-dir can pair clip sidecars with BCQ models too. */
static bool bcq_read_ident(const char *dir, gguf_ident *id) {
    memset(id, 0, sizeof(*id));
    if (!server_is_bcq_dir(dir)) return false;
    buf mb = {0};
    buf_printf(&mb, "%s/bcq.json", dir);
    FILE *f = fopen(mb.ptr, "rb");
    buf_free(&mb);
    if (!f) return false;
    char head[8192];
    size_t n = fread(head, 1, sizeof(head) - 1, f);
    fclose(f);
    head[n] = '\0';

    const char *p = strstr(head, "\"arch\"");
    if (p) {
        p = strchr(p + 6, ':');
        if (p) {
            p++;
            json_ws(&p);
            char *arch = NULL;
            if (json_string(&p, &arch)) {
                snprintf(id->arch, sizeof(id->arch), "%s", arch);
                free(arch);
            }
        }
    }
    p = strstr(head, "\"hidden_size\"");
    if (!p) p = strstr(head, "\"n_embd\"");
    if (p) {
        p = strchr(p, ':');
        if (p) {
            p++;
            int w = 0;
            if (json_int(&p, &w) && w > 0) id->width = (uint64_t)w;
        }
    }
    const char *end = dir + strlen(dir);
    while (end > dir && end[-1] == '/') end--;
    const char *base = end;
    while (base > dir && base[-1] != '/') base--;
    gguf_norm(id->key, sizeof(id->key), base, (size_t)(end - base));
    return id->arch[0] != '\0' && id->width > 0;
}

/* Read identity from a BCQ-native mmproj .safetensors sidecar header. */
static bool st_vision_read_ident(const char *path, gguf_ident *id) {
    memset(id, 0, sizeof(*id));
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    uint64_t hlen = 0;
    if (fread(&hlen, 8, 1, f) != 1 || hlen < 2 || hlen > (4u << 20)) {
        fclose(f);
        return false;
    }
    char *hdr = malloc((size_t)hlen + 1);
    if (!hdr) { fclose(f); return false; }
    bool ok = fread(hdr, 1, (size_t)hlen, f) == (size_t)hlen;
    fclose(f);
    if (!ok) { free(hdr); return false; }
    hdr[hlen] = '\0';
    if (!strstr(hdr, "\"bcq_vision_format\"")) { free(hdr); return false; }

    const char *p = strstr(hdr, "\"general.architecture\"");
    if (p) {
        p = strchr(p + 22, ':');
        if (p) {
            p++;
            json_ws(&p);
            char *arch = NULL;
            if (json_string(&p, &arch)) {
                snprintf(id->arch, sizeof(id->arch), "%s", arch);
                free(arch);
            }
        }
    }
    p = strstr(hdr, "\"clip.vision.projection_dim\"");
    if (p) {
        p = strchr(p + 28, ':');
        if (p) {
            p++;
            json_ws(&p);
            char *val = NULL;
            if (json_string(&p, &val)) {
                id->width = strtoull(val, NULL, 10);
                free(val);
            } else {
                int w = 0;
                if (json_int(&p, &w) && w > 0) id->width = (uint64_t)w;
            }
        }
    }
    free(hdr);

    const char *base = strrchr(path, '/');
    base = base ? base + 1 : path;
    if (!strncmp(base, "mmproj-", 7) || !strncmp(base, "mmproj_", 7)) base += 7;
    size_t blen = strlen(base);
    if (blen > 12 && !strcmp(base + blen - 12, ".safetensors")) blen -= 12;
    gguf_norm(id->key, sizeof(id->key), base, blen);
    return !strcmp(id->arch, "clip") && id->width > 0;
}

/* One prefix of the other, so "qwen36" pairs with "qwen3635ba3b". */
static bool gguf_keys_match(const char *a, const char *b) {
    size_t na = strlen(a), nb = strlen(b);
    return na >= 4 && nb >= 4 && !strncmp(a, b, na < nb ? na : nb);
}

/* Give each catalog model a vision sidecar: explicit --vision-for ID=FILE
 * first, then --vision for the startup model, then from --vision-dir a clip
 * file of the same width whose name matches, or the only one of that width.
 * Width-compatible is not proof of a real pair (fine-tunes, renamed bases):
 * ambiguous cases get no vision and need --vision-for. */
static void server_models_pair_vision(server *s, const char *const *dirs, int n_dirs,
                                      const char *const *pairs, int n_pairs,
                                      const char *startup_vision) {
    typedef struct { char *path; gguf_ident id; } vis;
    vis *v = NULL;
    int nv = 0;
    for (int di = 0; di < n_dirs; di++) {
        DIR *d = opendir(dirs[di]);
        if (!d) {
            server_log(P36_LOG_DEFAULT, "p36-server: vision: skipping directory %s: %s",
                       dirs[di], strerror(errno));
            continue;
        }
        struct dirent *de;
        while ((de = readdir(d)) != NULL) {
            size_t n = strlen(de->d_name);
            bool is_gguf = n > 5 && strcmp(de->d_name + n - 5, ".gguf") == 0;
            bool is_st = n > 12 && strcmp(de->d_name + n - 12, ".safetensors") == 0;
            if (!is_gguf && !is_st) continue;
            buf pb = {0};
            buf_printf(&pb, "%s/%s", dirs[di], de->d_name);
            gguf_ident id;
            bool ok = is_gguf ? gguf_read_ident(pb.ptr, &id) : st_vision_read_ident(pb.ptr, &id);
            if (!ok || strcmp(id.arch, "clip") || !id.width) {
                buf_free(&pb);
                continue;
            }
            v = xrealloc(v, (size_t)(nv + 1) * sizeof(*v));
            v[nv].path = buf_take(&pb);
            v[nv++].id = id;
        }
        closedir(d);
    }
    for (int i = 0; i < s->model_count; i++) {
        server_model *m = &s->models[i];
        const char *why = NULL;
        for (int p = 0; p < n_pairs && !m->vision; p++) {
            const char *eq = strchr(pairs[p], '=');
            if (eq && (size_t)(eq - pairs[p]) == strlen(m->id) &&
                !strncmp(pairs[p], m->id, (size_t)(eq - pairs[p]))) {
                m->vision = xstrdup(eq + 1);
                why = "--vision-for";
            }
        }
        if (!m->vision && s->model_initial >= 0 && i == s->model_initial && startup_vision) {
            m->vision = xstrdup(startup_vision);
            why = "--vision";
        }
        if (!m->vision && nv) {
            gguf_ident mid;
            bool got_id = server_is_bcq_dir(m->path)
                              ? bcq_read_ident(m->path, &mid)
                              : gguf_read_ident(m->path, &mid);
            if (got_id && mid.width) {
                int named = -1, fits = -1, n_fits = 0;
                for (int j = 0; j < nv; j++) {
                    if (v[j].id.width != mid.width) continue;
                    n_fits++;
                    fits = j;
                    if (named < 0 && gguf_keys_match(mid.key, v[j].id.key)) named = j;
                }
                if (named >= 0) {
                    m->vision = xstrndup(v[named].path, strlen(v[named].path));
                    why = "name match";
                } else if (n_fits == 1) {
                    m->vision = xstrndup(v[fits].path, strlen(v[fits].path));
                    why = "only sidecar of this width";
                } else if (n_fits > 1) {
                    server_log(P36_LOG_DEFAULT, "p36-server: vision: %s: %d candidate sidecars, "
                               "none by name; use --vision-for", m->id, n_fits);
                }
            }
        }
        if (m->vision)
            server_log(P36_LOG_DEFAULT, "p36-server: vision: %s -> %s (%s)", m->id, m->vision, why);
    }
    /* ponytail: matched paths were duplicated, sidecar list itself is freed;
     * the duplicates live for the process lifetime like the catalog. */
    for (int j = 0; j < nv; j++) free(v[j].path);
    free(v);
}

static int server_model_cmp(const void *a, const void *b) {
    return strcmp(((const server_model *)a)->id, ((const server_model *)b)->id);
}

/* Build the catalog from dirs (scanning both *.gguf files and BCQ model
 * directories containing bcq.json) plus an optional startup model.  When
 * initial_path is NULL, no startup model is loaded (*initial_out = -1) and
 * false is returned only if no loadable models were found.  Files or dirs that
 * resolve to the same canonical path appear once. */
static bool server_models_scan(server *s, const char *const *dirs, int n_dirs,
                               const char *initial_path, int *initial_out) {
    if (initial_out) *initial_out = -1;
    char initial_real[PATH_MAX];
    if (initial_path && !realpath(initial_path, initial_real)) return false;
    int cap = 0;
    for (int di = 0; di < n_dirs; di++) {
        const char *dir = dirs[di];
        DIR *d = opendir(dir);
        if (!d) {
            /* e.g. external drive not mounted: serve the rest. */
            server_log(P36_LOG_DEFAULT, "p36-server: models: skipping directory %s: %s",
                       dir, strerror(errno));
            continue;
        }
        struct dirent *de;
        while ((de = readdir(d)) != NULL) {
            if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
            size_t n = strlen(de->d_name);
            buf pb = {0};
            buf_printf(&pb, "%s/%s", dir, de->d_name);
            size_t id_len = 0;
            struct stat st;
            if (n > 5 && strcmp(de->d_name + n - 5, ".gguf") == 0 &&
                stat(pb.ptr, &st) == 0 && S_ISREG(st.st_mode)) {
                id_len = n - 5;
            } else if (server_is_bcq_dir(pb.ptr)) {
                id_len = n;
            } else {
                buf_free(&pb);
                continue;
            }
            /* Same id in an earlier directory: that one keeps the id. */
            bool taken = false;
            for (int j = 0; j < s->model_count && !taken; j++)
                taken = strlen(s->models[j].id) == id_len &&
                        !strncmp(s->models[j].id, de->d_name, id_len);
            if (taken) {
                server_log(P36_LOG_DEFAULT, "p36-server: models: %s/%s shadowed by an earlier directory",
                           dir, de->d_name);
                buf_free(&pb);
                continue;
            }
            if (s->model_count == cap) {
                cap = cap ? cap * 2 : 16;
                s->models = realloc(s->models, (size_t)cap * sizeof(*s->models));
                if (!s->models) die("out of memory");
            }
            memset(&s->models[s->model_count], 0, sizeof(s->models[0]));
            s->models[s->model_count].path = buf_take(&pb);
            s->models[s->model_count].id = xstrndup(de->d_name, id_len);
            s->model_count++;
        }
        closedir(d);
    }
    qsort(s->models, (size_t)s->model_count, sizeof(*s->models), server_model_cmp);

    /* Several names for one file or directory (symlinks): list it once, under
     * the non-symlink name when there is one. */
    int uniq = 0;
    for (int i = 0; i < s->model_count; i++) {
        char real[PATH_MAX];
        struct stat st;
        bool link = lstat(s->models[i].path, &st) == 0 && S_ISLNK(st.st_mode);
        int same = -1;
        if (realpath(s->models[i].path, real)) {
            for (int j = 0; j < uniq && same < 0; j++) {
                char other[PATH_MAX];
                if (realpath(s->models[j].path, other) && !strcmp(other, real)) same = j;
            }
        } else {
            link = true;  /* dangling: drop it */
            same = uniq;
        }
        if (same < 0) {
            s->models[uniq++] = s->models[i];
            continue;
        }
        struct stat kept;
        bool kept_link = same < uniq && lstat(s->models[same].path, &kept) == 0 &&
                         S_ISLNK(kept.st_mode);
        if (same < uniq && kept_link && !link) {
            server_model dropped = s->models[same];
            s->models[same] = s->models[i];
            s->models[i] = dropped;
        }
        free(s->models[i].id);
        free(s->models[i].path);
    }
    s->model_count = uniq;
    if (s->model_count > 1)
        qsort(s->models, (size_t)s->model_count, sizeof(*s->models), server_model_cmp);

    /* Probe everything except the startup model, which the real open checks. */
    int initial = -1;
    int kept = 0;
    for (int i = 0; i < s->model_count; i++) {
        char real[PATH_MAX];
        bool is_initial = initial_path && realpath(s->models[i].path, real) &&
                          !strcmp(real, initial_real);
        if (!is_initial && !server_model_probe(s->models[i].path)) {
            server_log(P36_LOG_DEFAULT, "p36-server: models: skipping %s (not loadable)",
                       s->models[i].id);
            free(s->models[i].id);
            free(s->models[i].path);
            continue;
        }
        if (is_initial) initial = kept;
        s->models[kept++] = s->models[i];
    }
    s->model_count = kept;
    if (initial_path && initial < 0) {
        /* -m lives outside the directory: add it under its own file or dir name. */
        size_t plen = strlen(initial_path);
        while (plen > 1 && initial_path[plen - 1] == '/') plen--;
        const char *base = initial_path + plen;
        while (base > initial_path && base[-1] != '/') base--;
        size_t n = (size_t)((initial_path + plen) - base);
        if (n > 5 && !strncmp(base + n - 5, ".gguf", 5)) n -= 5;
        s->models = realloc(s->models, (size_t)(s->model_count + 1) * sizeof(*s->models));
        if (!s->models) die("out of memory");
        memset(&s->models[s->model_count], 0, sizeof(s->models[0]));
        s->models[s->model_count].id = xstrndup(base, n);
        s->models[s->model_count].path = xstrdup(initial_path);
        initial = s->model_count++;
    }
    for (int i = 0; i < s->model_count; i++)
        server_log(P36_LOG_DEFAULT, "p36-server: models: %s%s", s->models[i].id,
                   i == initial ? " (loaded)" : "");
    if (initial_out) *initial_out = initial;
    return initial_path ? (initial >= 0) : (s->model_count > 0);
}

static void server_models_free(server *s) {
    for (int i = 0; i < s->model_count; i++) {
        free(s->models[i].id);
        free(s->models[i].path);
        free((void *)s->models[i].vision);
    }
    free(s->models);
    s->models = NULL;
    s->model_count = 0;
    free(s->kv_root);
    s->kv_root = NULL;
}

/* Fold the model content fingerprint into every cache key.  If the model file
 * cannot be read the cache is switched off rather than keyed by a guess. */
static void server_kv_set_identity(server *s, const char *model_path) {
    if (!s->kv.enabled) return;
    if (!kv_model_fingerprint(model_path, s->engine_opt.directional_steering_file, s->kv.ident)) {
        server_log(P36_LOG_DEFAULT,
                   "p36-server: KV disk cache disabled: cannot fingerprint model %s",
                   model_path ? model_path : "(none)");
        kv_cache_close(&s->kv);
        return;
    }
    if (s->engine && p36_engine_is_qwen4(s->engine)) {
        /* Qwen4 payloads gained PLE/QSA/MTP state (2026-12-08).  Older files
         * cannot load, and a stale file is never replaced (the store sees the
         * same text as already cached), so give the new format new keys. */
        sha1_ctx c;
        uint8_t digest[20];
        sha1_init(&c);
        sha1_update(&c, s->kv.ident, 40);
        sha1_update(&c, "qwen4-state-v1", 14);
        sha1_final(&c, digest);
        hex20(digest, s->kv.ident);
    }
    const p36_kv_cache_type cache_k = s->engine ? p36_engine_cache_type_k(s->engine) : s->engine_opt.cache_type_k;
    const p36_kv_cache_type cache_v = s->engine ? p36_engine_cache_type_v(s->engine) : s->engine_opt.cache_type_v;
    const uint32_t prefill_chunk = s->engine ? p36_engine_prefill_chunk(s->engine) : s->engine_opt.prefill_chunk;
    if (cache_k >= P36_KV_CACHE_SEALKV4) {
        /* SealKV payloads load only into the same cache types and ring (prefill chunk).  The
         * store keeps a file whose text matches, even one that cannot load, so key them apart.
         * Other cache types keep their keys. */
        char tag[96];
        sha1_ctx c;
        uint8_t digest[20];
        const int n = snprintf(tag, sizeof(tag), "sealkv-v1 %s %s chunk %u",
                               p36_kv_cache_type_name(cache_k),
                               p36_kv_cache_type_name(cache_v), prefill_chunk);
        sha1_init(&c);
        sha1_update(&c, s->kv.ident, 40);
        sha1_update(&c, tag, (size_t)n);
        sha1_final(&c, digest);
        hex20(digest, s->kv.ident);
    }
    server_log(P36_LOG_KVCACHE, "p36-server: KV cache identity %s", s->kv.ident);
}

/* RAM KV pool identity: the model content fingerprint keys every pinned
 * snapshot, independent of whether the disk cache is enabled.  Quant bits,
 * KV cache types and the prefill chunk are compared as separate key
 * components (p36_ramkv_key), so unlike the disk cache no payload-format tag
 * is folded in here: the pool lives only as long as this process.  An empty
 * s->ramkv_ident means the pool is inactive (flag off or fingerprint
 * failed); any model swap clears the snapshots whose keys no longer apply. */
static void server_ramkv_set_identity(server *s, const char *model_path,
                                      const char *steering_path) {
    if (!s || s->ramkv.budget_bytes == 0) return;
    p36_ramkv_pool_clear(&s->ramkv);
    s->ramkv_ident[0] = '\0';
    if (!kv_model_fingerprint(model_path, steering_path, s->ramkv_ident)) {
        server_log(P36_LOG_DEFAULT,
                   "p36-server: RAM KV pool inactive: cannot fingerprint model %s",
                   model_path ? model_path : "(none)");
        return;
    }
    server_log(P36_LOG_KVCACHE, "p36-server: RAM KV pool identity %s (budget %.0f MiB)",
               s->ramkv_ident, (double)s->ramkv.budget_bytes / (1024.0 * 1024.0));
}

static void server_kv_open_for_model(server *s, int idx) {
    if (!s->kv_root) return;
    buf db = {0};
    buf_printf(&db, "%s/%s", s->kv_root, s->models[idx].id);
    char *dir = buf_take(&db);
    kv_cache_open(&s->kv, dir, s->kv_budget_mb, s->kv_reject_different_quant, s->kv_opt);
    server_kv_set_identity(s, s->models[idx].path);
    free(dir);
}

/* Ban every vocab token whose decoded bytes contain a --ban-text string.
 * Whole-token matches only (a split UTF-8 byte sequence is not caught); special
 * tokens, tool tags and JSON punctuation never contain the banned text. */
static void server_scan_bans(server *s) {
    free(s->ban_ids);
    s->ban_ids = NULL;
    s->n_ban_ids = 0;
    const int nv = p36_engine_vocab_size(s->engine);
    for (int t = 0; t < s->n_ban_text; t++) {
        const size_t sl = strlen(s->ban_text[t]);
        const int before = s->n_ban_ids;
        for (int id = 0; id < nv; id++) {
            size_t n = 0;
            char *txt = p36_token_text(s->engine, id, &n);
            if (memmem(txt, n, s->ban_text[t], sl)) {
                s->ban_ids = xrealloc(s->ban_ids, (size_t)(s->n_ban_ids + 1) * sizeof(int));
                s->ban_ids[s->n_ban_ids++] = id;
            }
            free(txt);
        }
        server_log(P36_LOG_DEFAULT, "p36-server: ban-text '%s': %d tokens", s->ban_text[t],
                   s->n_ban_ids - before);
    }
}

/* Unload the currently resident model, freeing engine, session, and GPU memory.
 * Caller holds swap_lock for writing. */
static void server_model_unload(server *s) {
    if (!s->engine) {
        pthread_mutex_lock(&s->mu);
        s->model_current = -1;
        s->active_has_vision = false;
        s->active_ctx_size = s->base_ctx_size > 0 ? s->base_ctx_size : s->ctx_size;
        pthread_mutex_unlock(&s->mu);
        return;
    }
    const double t0 = now_sec();
    const char *prev_id = (s->model_current >= 0 && s->model_current < s->model_count)
                              ? s->models[s->model_current].id
                              : "(model)";
    server_log(P36_LOG_DEFAULT, "p36-server: models: unloading %s", prev_id);

    server_slot *slot = &s->slots[0];
    if (slot->session) {
        const p36_tokens *live = p36_session_tokens(slot->session);
        if (s->kv.enabled && live && live->len >= s->kv.opt.min_tokens)
            server_kv_store_current(s, slot, "evict");
    }
    kv_cache_close(&s->kv);
    if (s->ramkv.budget_bytes > 0) {
        p36_ramkv_pool_clear(&s->ramkv);
        s->ramkv_ident[0] = '\0';
    }
    const int tool_max = s->tool_mem.max_entries;
    tool_memory_free(&s->tool_mem);
    s->tool_mem.max_entries = tool_max;
    server_image_cache_clear(&s->image_cache);
    free(s->ban_ids);
    s->ban_ids = NULL;
    s->n_ban_ids = 0;
    slot_pending_clear(slot);
    slot->continued_last_store_tokens = 0;
    p36_session_free(slot->session);
    slot->session = NULL;
    s->session = NULL;
    p36_engine_close(s->engine);
    s->engine = NULL;
    s->ctx_size = s->base_ctx_size > 0 ? s->base_ctx_size : s->ctx_size;
    pthread_mutex_lock(&s->mu);
    s->model_current = -1;
    s->active_has_vision = false;
    s->active_ctx_size = s->ctx_size;
    pthread_mutex_unlock(&s->mu);
    telemetry_set_engine_speculative(s);
    server_log(P36_LOG_DEFAULT, "p36-server: models: unloaded %s in %.1f s",
               prev_id, now_sec() - t0);
}

static bool server_model_open_engine(server *s, int idx) {
    p36_engine_options opt = s->engine_opt;
    int ctx_size = s->base_ctx_size > 0 ? s->base_ctx_size : s->ctx_size;
    opt.model_path = s->models[idx].path;
    if (idx != s->model_initial) {
        /* Sidecars are built for one model; only the startup model gets them. */
        opt.mtp_path = NULL;
        opt.directional_steering_file = NULL;
    }
    opt.vision_path = s->models[idx].vision;
    if (s->plan_model_fn &&
        !s->plan_model_fn(s, opt.model_path, opt.vision_path, &opt, &ctx_size)) {
        return false;
    }
    opt.context_size = ctx_size;
    p36_engine *engine = NULL;
    if (p36_engine_open(&engine, &opt) != 0) return false;
    p36_session *session = NULL;
    if (p36_session_create(&session, engine, ctx_size) != 0) {
        p36_engine_close(engine);
        return false;
    }
    s->engine = engine;
    s->ctx_size = ctx_size;
    server_scan_bans(s);
    s->slots[0].session = session;
    s->session = session;
    pthread_mutex_lock(&s->mu);
    s->model_current = idx;
    s->active_ctx_size = ctx_size;
    s->active_has_vision = p36_engine_has_vision(engine);
    pthread_mutex_unlock(&s->mu);
    telemetry_set_engine_speculative(s);
    return true;
}

/* Load or swap the resident model.  Caller holds swap_lock for writing, so no
 * request is parsing, queued or generating and the worker is idle. */
static bool server_model_swap(server *s, int idx) {
    if (idx < 0 || idx >= s->model_count) return false;
    if (idx == s->model_current && s->engine) return true;
    const int prev = s->engine ? s->model_current : -1;
    const double t0 = now_sec();
    if (prev >= 0) {
        server_log(P36_LOG_DEFAULT, "p36-server: models: switching %s -> %s",
                   s->models[prev].id, s->models[idx].id);
    } else {
        server_log(P36_LOG_DEFAULT, "p36-server: models: loading %s", s->models[idx].id);
    }

    pthread_mutex_lock(&s->mu);
    s->model_loading = idx;
    pthread_mutex_unlock(&s->mu);

    if (s->engine) server_model_unload(s);

    bool ok = server_model_open_engine(s, idx);
    if (!ok) {
        if (prev >= 0) {
            server_log(P36_LOG_DEFAULT, "p36-server: models: failed to load %s; restoring %s",
                       s->models[idx].id, s->models[prev].id);
            if (!server_model_open_engine(s, prev)) {
                server_log(P36_LOG_DEFAULT,
                           "p36-server: could not restore previous model %s; staying unloaded",
                           s->models[prev].id);
            }
        } else {
            server_log(P36_LOG_DEFAULT, "p36-server: models: failed to load %s",
                       s->models[idx].id);
        }
    }

    pthread_mutex_lock(&s->mu);
    s->model_loading = -1;
    pthread_mutex_unlock(&s->mu);

    if (s->engine && s->model_current >= 0) {
        server_kv_open_for_model(s, s->model_current);
        server_ramkv_set_identity(s, s->models[s->model_current].path,
                                  s->model_current == s->model_initial
                                      ? s->engine_opt.directional_steering_file : NULL);
        server_log(P36_LOG_DEFAULT, "p36-server: models: %s resident after %.1f s",
                   s->models[s->model_current].id, now_sec() - t0);
    }
    return ok;
}

static bool handle_model_load(server *s, int fd, const http_request *hr) {
    if (s->model_count == 0) {
        return http_error(fd, 400, "model load requires multi-model mode (--models-dir or a folder of models)");
    }
    char *name = request_peek_model(hr->body);
    if (!name || !name[0]) {
        free(name);
        return http_error(fd, 400, "missing \"model\" field");
    }
    int idx = server_model_find(s, name);
    free(name);
    if (idx < 0) return http_error(fd, 404, "unknown model");

    pthread_rwlock_wrlock(&s->swap_lock);
    bool ok = server_model_swap(s, idx);
    pthread_rwlock_unlock(&s->swap_lock);
    if (!ok) return http_error(fd, 503, "requested model failed to load");

    buf b = {0};
    buf_puts(&b, "{\"success\":true,\"model\":");
    json_escape(&b, s->models[idx].id);
    buf_puts(&b, ",\"status\":{\"value\":\"loaded\"}}\n");
    bool sent = http_response(fd, 200, "application/json", b.ptr);
    buf_free(&b);
    return sent;
}

static bool handle_model_unload(server *s, int fd, const http_request *hr) {
    if (s->model_count == 0) {
        return http_error(fd, 400, "model unload requires multi-model mode (--models-dir or a folder of models)");
    }
    char *name = request_peek_model(hr->body);
    int target = -1;
    if (name && name[0]) {
        target = server_model_find(s, name);
        free(name);
        if (target < 0) return http_error(fd, 404, "unknown model");
    } else {
        free(name);
    }

    pthread_rwlock_wrlock(&s->swap_lock);
    if (target < 0 || s->model_current == target) {
        server_model_unload(s);
    }
    pthread_rwlock_unlock(&s->swap_lock);
    return http_response(fd, 200, "application/json",
                         "{\"success\":true,\"status\":{\"value\":\"unloaded\"}}\n");
}

static void client_done(server *s) {
    pthread_mutex_lock(&s->mu);
    if (s->clients > 0) s->clients--;
    pthread_cond_broadcast(&s->clients_cv);
    pthread_mutex_unlock(&s->mu);
}

static void set_client_socket_nonblocking(int fd);

#define P36_TOKENIZE_MAX_CONTENT (1024u * 1024u)
#define P36_TOKENIZE_MAX_BODY (8u * 1024u * 1024u)
#define P36_DETOKENIZE_MAX_TOKENS 131072
#define P36_DETOKENIZE_MAX_BODY (4u * 1024u * 1024u)
#define P36_APPLY_TEMPLATE_MAX_BODY (8u * 1024u * 1024u)

typedef struct {
    int (*vocab_size)(p36_engine *e);
    void (*chat_begin)(p36_engine *e, p36_tokens *out);
    void (*tokenize_text)(p36_engine *e, const char *text, p36_tokens *out);
    void (*tokenize_rendered)(p36_engine *e, const char *text, p36_tokens *out);
    char *(*token_text)(p36_engine *e, int token, size_t *len);
} server_tok_ops;

static const server_tok_ops server_default_tok_ops = {
    .vocab_size = p36_engine_vocab_size,
    .chat_begin = p36_chat_begin,
    .tokenize_text = p36_tokenize_text,
    .tokenize_rendered = p36_tokenize_rendered_chat,
    .token_text = p36_token_text,
};

static bool json_strict_int(const char **p, int *out) {
    double v = 0.0;
    if (!json_number(p, &v)) return false;
    if (!isfinite(v) || v != floor(v) || v < (double)INT_MIN || v > (double)INT_MAX)
        return false;
    *out = (int)v;
    return true;
}

static bool parse_tokenize_request(const char *body, size_t body_len,
                                   char **content_out, bool *add_special_out,
                                   bool *parse_special_out, bool *with_pieces_out,
                                   int *http_status_out, char *err, size_t errlen) {
    *content_out = NULL;
    *add_special_out = false;
    *parse_special_out = false;
    *with_pieces_out = false;
    *http_status_out = 400;

    if (body_len > P36_TOKENIZE_MAX_BODY) {
        *http_status_out = 413;
        snprintf(err, errlen, "request body exceeds maximum allowed size");
        return false;
    }

    const char *p = body ? body : "";
    bool got_content = false;
    char *content = NULL;
    bool add_special = false;
    bool parse_special = false;
    bool with_pieces = false;

    json_ws(&p);
    if (*p != '{') goto bad_json;
    p++;
    json_ws(&p);
    if (*p != '}') {
        for (;;) {
            char *key = NULL;
            if (!json_string(&p, &key)) goto bad_json;
            json_ws(&p);
            if (*p != ':') {
                free(key);
                goto bad_json;
            }
            p++;
            json_ws(&p);
            if (!strcmp(key, "content")) {
                if (*p != '"') {
                    free(key);
                    snprintf(err, errlen, "content must be a string");
                    goto fail;
                }
                if (!json_string_replace(&p, &content)) {
                    free(key);
                    goto bad_json;
                }
                got_content = true;
            } else if (!strcmp(key, "add_special")) {
                if (!json_bool(&p, &add_special)) {
                    free(key);
                    snprintf(err, errlen, "add_special must be a boolean");
                    goto fail;
                }
            } else if (!strcmp(key, "parse_special")) {
                if (!json_bool(&p, &parse_special)) {
                    free(key);
                    snprintf(err, errlen, "parse_special must be a boolean");
                    goto fail;
                }
            } else if (!strcmp(key, "with_pieces")) {
                if (!json_bool(&p, &with_pieces)) {
                    free(key);
                    snprintf(err, errlen, "with_pieces must be a boolean");
                    goto fail;
                }
            } else if (!json_skip_value(&p)) {
                free(key);
                goto bad_json;
            }
            free(key);
            json_ws(&p);
            if (*p == '}') break;
            if (*p != ',') goto bad_json;
            p++;
            json_ws(&p);
        }
    }
    p++;
    json_ws(&p);
    if (*p != '\0') goto bad_json;

    if (!got_content) {
        snprintf(err, errlen, "missing content");
        goto fail;
    }
    if (strlen(content) > P36_TOKENIZE_MAX_CONTENT) {
        *http_status_out = 413;
        snprintf(err, errlen, "content exceeds 1 MiB limit");
        goto fail;
    }

    *content_out = content;
    *add_special_out = add_special;
    *parse_special_out = parse_special;
    *with_pieces_out = with_pieces;
    return true;

bad_json:
    snprintf(err, errlen, "invalid JSON request");
fail:
    free(content);
    return false;
}

static bool parse_detokenize_request(const char *body, size_t body_len,
                                     int n_vocab, p36_tokens *tokens_out,
                                     int *http_status_out,
                                     char *err, size_t errlen) {
    memset(tokens_out, 0, sizeof(*tokens_out));
    *http_status_out = 400;

    if (body_len > P36_DETOKENIZE_MAX_BODY) {
        *http_status_out = 413;
        snprintf(err, errlen, "request body exceeds maximum allowed size");
        return false;
    }

    const char *p = body ? body : "";
    bool got_tokens = false;
    p36_tokens tokens = {0};

    json_ws(&p);
    if (*p != '{') goto bad_json;
    p++;
    json_ws(&p);
    if (*p != '}') {
        for (;;) {
            char *key = NULL;
            if (!json_string(&p, &key)) goto bad_json;
            json_ws(&p);
            if (*p != ':') {
                free(key);
                goto bad_json;
            }
            p++;
            json_ws(&p);
            if (!strcmp(key, "tokens")) {
                free(key);
                p36_tokens_free(&tokens);
                memset(&tokens, 0, sizeof(tokens));
                if (*p != '[') {
                    snprintf(err, errlen, "tokens must be an array of integers");
                    goto fail;
                }
                p++;
                json_ws(&p);
                if (*p != ']') {
                    for (;;) {
                        int id = 0;
                        if (!json_strict_int(&p, &id)) {
                            snprintf(err, errlen, "tokens must be an array of integers");
                            goto fail;
                        }
                        if (id < 0 || id >= n_vocab) {
                            snprintf(err, errlen,
                                     "token id %d out of vocabulary range [0, %d)",
                                     id, n_vocab);
                            goto fail;
                        }
                        if (tokens.len >= P36_DETOKENIZE_MAX_TOKENS) {
                            snprintf(err, errlen, "too many tokens; maximum is %d",
                                     P36_DETOKENIZE_MAX_TOKENS);
                            goto fail;
                        }
                        p36_tokens_push(&tokens, id);
                        json_ws(&p);
                        if (*p == ']') break;
                        if (*p != ',') goto bad_json;
                        p++;
                        json_ws(&p);
                    }
                }
                p++;
                got_tokens = true;
            } else {
                bool skipped = json_skip_value(&p);
                free(key);
                if (!skipped) goto bad_json;
            }
            json_ws(&p);
            if (*p == '}') break;
            if (*p != ',') goto bad_json;
            p++;
            json_ws(&p);
        }
    }
    p++;
    json_ws(&p);
    if (*p != '\0') goto bad_json;

    if (!got_tokens) {
        snprintf(err, errlen, "missing tokens");
        goto fail;
    }

    *tokens_out = tokens;
    return true;

bad_json:
    snprintf(err, errlen, "invalid JSON request");
fail:
    p36_tokens_free(&tokens);
    return false;
}

/* Engine vocab/tokenization/template-render calls only read immutable state set
 * during p36_engine_open and freed only under swap_lock wrlock or shutdown. */
static bool handle_tokenize_ex(p36_engine *e, const server_tok_ops *ops,
                               int fd, const http_request *hr) {
    if (!e || !ops) return http_error(fd, 503, "no model currently loaded");
    char *content = NULL;
    bool add_special = false;
    bool parse_special = false;
    bool with_pieces = false;
    int status = 400;
    char err[160];
    if (!parse_tokenize_request(hr->body, hr->body_len, &content, &add_special,
                                &parse_special, &with_pieces, &status,
                                err, sizeof(err))) {
        return http_error(fd, status, err);
    }

    p36_tokens tokens = {0};
    if (add_special && ops->chat_begin) ops->chat_begin(e, &tokens);
    if (parse_special) ops->tokenize_rendered(e, content, &tokens);
    else ops->tokenize_text(e, content, &tokens);
    free(content);

    buf b = {0};
    buf_puts(&b, "{\"tokens\":[");
    for (int i = 0; i < tokens.len; i++) {
        if (i) buf_putc(&b, ',');
        if (with_pieces) {
            size_t plen = 0;
            char *piece = ops->token_text(e, tokens.v[i], &plen);
            buf_printf(&b, "{\"id\":%d,\"piece\":", tokens.v[i]);
            json_escape_n(&b, piece ? piece : "", piece ? plen : 0);
            buf_putc(&b, '}');
            free(piece);
        } else {
            buf_printf(&b, "%d", tokens.v[i]);
        }
    }
    buf_puts(&b, "]}\n");
    p36_tokens_free(&tokens);
    bool ok = http_response(fd, 200, "application/json", b.ptr);
    buf_free(&b);
    return ok;
}

static bool handle_tokenize(server *s, int fd, const http_request *hr) {
    return handle_tokenize_ex(s ? s->engine : NULL, &server_default_tok_ops, fd, hr);
}

static bool handle_detokenize_ex(p36_engine *e, const server_tok_ops *ops,
                                 int fd, const http_request *hr) {
    if (!e || !ops) return http_error(fd, 503, "no model currently loaded");
    char err[160];
    int status = 400;
    p36_tokens tokens = {0};
    const int n_vocab = ops->vocab_size(e);
    if (!parse_detokenize_request(hr->body, hr->body_len, n_vocab,
                                  &tokens, &status, err, sizeof(err))) {
        return http_error(fd, status, err);
    }

    buf text = {0};
    for (int i = 0; i < tokens.len; i++) {
        size_t plen = 0;
        char *piece = ops->token_text(e, tokens.v[i], &plen);
        if (piece && plen) buf_append(&text, piece, plen);
        free(piece);
    }
    p36_tokens_free(&tokens);

    buf b = {0};
    buf_puts(&b, "{\"content\":");
    json_escape_n(&b, text.ptr ? text.ptr : "", text.len);
    buf_puts(&b, "}\n");
    buf_free(&text);
    bool ok = http_response(fd, 200, "application/json", b.ptr);
    buf_free(&b);
    return ok;
}

static bool handle_detokenize(server *s, int fd, const http_request *hr) {
    return handle_detokenize_ex(s ? s->engine : NULL, &server_default_tok_ops, fd, hr);
}

static bool handle_apply_template_ex(p36_engine *e, server *s, int fd,
                                     const http_request *hr) {
    if (hr->body_len > P36_APPLY_TEMPLATE_MAX_BODY) {
        return http_error(fd, 413, "request body exceeds maximum allowed size");
    }
    request req;
    char err[160];
    const int def_tokens = s ? s->default_tokens : 1024;
    const int ctx_size = s ? p36_session_ctx(s->session) : 0;
    if (!parse_chat_request_ex(e, s, hr->body, def_tokens, ctx_size,
                               true, true, &req, err, sizeof(err))) {
        return http_error(fd, 400, err);
    }
    buf b = {0};
    buf_puts(&b, "{\"prompt\":");
    json_escape(&b, req.prompt_text ? req.prompt_text : "");
    buf_puts(&b, "}\n");
    request_free(&req);
    bool ok = http_response(fd, 200, "application/json", b.ptr);
    buf_free(&b);
    return ok;
}

static bool handle_apply_template(server *s, int fd, const http_request *hr) {
    if (!s || !s->engine) return http_error(fd, 503, "no model currently loaded");
    return handle_apply_template_ex(s->engine, s, fd, hr);
}

static void *client_main(void *arg) {
    client_arg *ca = arg;
    server *s = ca->srv;
    int fd = ca->fd;
    free(ca);

    http_conn_state conn = {0};
    for (int req_count = 0; req_count < P36_HTTP_KEEPALIVE_MAX_REQS; req_count++) {
        bool model_locked = false;
        http_request hr = {0};
        const int idle_sec = (req_count == 0) ? P36_SERVER_IO_TIMEOUT_SEC
                                              : P36_HTTP_KEEPALIVE_IDLE_SEC;
        if (req_count == 1) {
            struct timeval tv;
            tv.tv_sec = P36_HTTP_KEEPALIVE_IDLE_SEC;
            tv.tv_usec = 0;
            setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        }

        if (!read_http_request_conn(fd, &hr, &conn, idle_sec)) {
            if (!(conn.eof_clean && (req_count > 0 || !conn.timed_out))) {
                http_set_fd_keepalive(fd, false);
                int code = conn.err_code ? conn.err_code : 400;
                const char *msg = conn.err_msg ? conn.err_msg : "bad HTTP request";
                http_error(fd, code, msg);
            }
            http_request_free(&hr);
            cors_clear_fd_origin(fd);
            break;
        }

        pthread_mutex_lock(&s->mu);
        bool over_limit = s->stopping || g_stop_requested ||
                          s->clients >= P36_HTTP_KEEPALIVE_CLIENT_LIMIT;
        pthread_mutex_unlock(&s->mu);
        bool keep_alive = conn.keep_alive && !over_limit &&
                          (req_count + 1) < P36_HTTP_KEEPALIVE_MAX_REQS;
        http_set_fd_keepalive(fd, keep_alive);

        if (!strcmp(hr.method, "OPTIONS")) {
            http_response(fd, 200, "text/plain", "");
            http_request_free(&hr);
            goto next_req;
        }
        /* llama.cpp-style readiness probe.  The socket is only bound after the
         * model is loaded, so reaching here means ready.  Answered before the
         * catalog swap lock so a probe never waits behind a model swap. */
        if (!strcmp(hr.method, "GET") &&
            (!strcmp(hr.path, "/health") || !strcmp(hr.path, "/v1/health"))) {
            if (server_gpu_device_lost()) {
                http_response(fd, 503, "application/json",
                              "{\"status\":\"error\",\"error\":\"vulkan device lost\"}\n");
            } else if (s->qpool && s->engine) {
                p36_pool_status ps;
                const bool qok = p36_pool_get_status(s->engine, &ps);
                http_response(fd, 200, "application/json",
                              (qok && ps.broken)
                                  ? "{\"status\":\"ok\",\"qpool\":\"broken\"}\n"
                                  : "{\"status\":\"ok\",\"qpool\":\"connected\"}\n");
            } else {
                http_response(fd, 200, "application/json", "{\"status\":\"ok\"}\n");
            }
            http_request_free(&hr);
            goto next_req;
        }
        {
            static const struct {
                const char *path;
                const char *type;
                const char *body;
            } hud_routes[] = {
                {"/hud", "text/html; charset=utf-8", P36_HUD_HTML},
                {"/hud.css", "text/css; charset=utf-8", P36_HUD_CSS},
                {"/hud.js", "application/javascript; charset=utf-8", P36_HUD_JS},
            };
            bool hud_handled = false;
            if (!strcmp(hr.method, "GET")) {
                for (size_t i = 0; i < sizeof(hud_routes) / sizeof(hud_routes[0]); i++) {
                    if (!strcmp(hr.path, hud_routes[i].path)) {
                        http_response_ex(fd, 200, hud_routes[i].type,
                                         hud_routes[i].body,
                                         P36_HUD_SECURITY_HEADERS);
                        hud_handled = true;
                        break;
                    }
                }
            }
            if (hud_handled) {
                http_request_free(&hr);
                goto next_req;
            }
        }
        /* Everything but OPTIONS, /health, and /hud* needs the key when one is set. */
        if (!api_key_ok(hr.api_key)) {
            http_error_typed(fd, 401, "authentication_error", "Invalid API Key");
            http_request_free(&hr);
            goto next_req;
        }

        /* Runtime MemAvailable OOM guard: refuse new inference POSTs before model
         * swap or prefill when host free memory is below the configured floor.
         * If below the floor, try trimming idle GPU scratch once and re-check. */
        {
            char mem_err[160];
            const uint64_t guard_bytes = p36_mem_guard_resolve_bytes(g_mem_guard_cli_mib);
            bool reclaimed = false;
            uint64_t avail_before = 0, avail_after = 0;
            if (!p36_mem_guard_check_with_reclaim(
                    hr.method, hr.path, guard_bytes,
                    server_mem_read_proc_cb, NULL,
                    server_mem_reclaim_cb, s,
                    &reclaimed, &avail_before, &avail_after,
                    mem_err, sizeof(mem_err))) {
                server_log(P36_LOG_WARNING, "p36-server: rejecting %s %s: %s%s",
                           hr.method, hr.path, mem_err,
                           reclaimed ? " (after GPU scratch trim)" : "");
                http_error(fd, 503, mem_err);
                http_request_free(&hr);
                goto next_req;
            }
            if (reclaimed) {
                const uint64_t mib = 1024ULL * 1024ULL;
                server_log(P36_LOG_DEFAULT,
                           "p36-server: mem-guard trimmed idle GPU scratch for %s %s "
                           "(MemAvailable %llu -> %llu MiB >= %llu MiB guard)",
                           hr.method, hr.path,
                           (unsigned long long)(avail_before / mib),
                           (unsigned long long)(avail_after / mib),
                           (unsigned long long)(guard_bytes / mib));
            }
        }

        /* Explicit catalog management endpoints (list, inspect, load, unload)
         * run before the inference swap lock so listing never blocks behind a
         * load and unloading works even when memory is low or no model is loaded. */
        if (!strcmp(hr.method, "POST") &&
            (!strcmp(hr.path, "/models/load") || !strcmp(hr.path, "/v1/models/load"))) {
            handle_model_load(s, fd, &hr);
            http_request_free(&hr);
            goto next_req;
        }
        if (!strcmp(hr.method, "POST") &&
            (!strcmp(hr.path, "/models/unload") || !strcmp(hr.path, "/v1/models/unload"))) {
            handle_model_unload(s, fd, &hr);
            http_request_free(&hr);
            goto next_req;
        }
        if (!strcmp(hr.method, "GET") &&
            (!strcmp(hr.path, "/v1/models") || !strcmp(hr.path, "/models"))) {
            send_models(s, fd);
            http_request_free(&hr);
            goto next_req;
        }
        if (s->model_count > 0 && !strcmp(hr.method, "GET") &&
            (!strncmp(hr.path, "/v1/models/", 11) || !strncmp(hr.path, "/models/", 8))) {
            const char *id = !strncmp(hr.path, "/v1/models/", 11) ? hr.path + 11 : hr.path + 8;
            send_catalog_model(s, fd, id);
            http_request_free(&hr);
            goto next_req;
        }

        /* With a catalog, hold the resident model (read side) from here until the
         * job completes; a request naming another catalog model loads/swaps it in first. */
        if (s->model_count > 0) {
            const bool meta_route = !strcmp(hr.method, "GET") &&
                (!strcmp(hr.path, "/props") || !strcmp(hr.path, "/v1/props") ||
                 !strcmp(hr.path, "/metrics") || !strcmp(hr.path, "/expert-profile") ||
                 !strcmp(hr.path, "/slots") || !strcmp(hr.path, "/qpool"));
            char *req_model = NULL;
            int want = -1;
            if (!strcmp(hr.method, "POST")) {
                req_model = request_peek_model(hr.body);
                want = server_model_find(s, req_model);
                if (want < 0 && (!req_model || !req_model[0]) && s->model_count == 1) {
                    /* Single-model catalog with omitted "model": auto-load it if unloaded. */
                    want = 0;
                }
            }
            for (int tries = 0;; tries++) {
                pthread_rwlock_rdlock(&s->swap_lock);
                if (meta_route) break;
                if (want >= 0 && (!s->engine || want != s->model_current)) {
                    pthread_rwlock_unlock(&s->swap_lock);
                    if (tries >= 3) {
                        free(req_model);
                        http_error(fd, 503, "model swap contention; retry request");
                        http_request_free(&hr);
                        goto next_req;
                    }
                    pthread_rwlock_wrlock(&s->swap_lock);
                    bool swapped = server_model_swap(s, want);
                    pthread_rwlock_unlock(&s->swap_lock);
                    if (!swapped) {
                        free(req_model);
                        http_error(fd, 503, "requested model failed to load");
                        http_request_free(&hr);
                        goto next_req;
                    }
                    continue;
                }
                if (!s->engine) {
                    pthread_rwlock_unlock(&s->swap_lock);
                    if (req_model && req_model[0]) {
                        free(req_model);
                        http_error(fd, 404, "unknown model");
                    } else {
                        free(req_model);
                        http_error(fd, 400, "no model currently loaded; specify \"model\" or POST /models/load");
                    }
                    http_request_free(&hr);
                    goto next_req;
                }
                break;
            }
            free(req_model);
            model_locked = true;
        }

        if (!strcmp(hr.method, "GET") &&
            (!strcmp(hr.path, "/props") || !strcmp(hr.path, "/v1/props"))) {
            send_props(s, fd);
            http_request_free(&hr);
            goto next_req;
        }
        if (!strcmp(hr.method, "GET") && !strcmp(hr.path, "/metrics")) {
            send_metrics(s, fd);
            http_request_free(&hr);
            goto next_req;
        }
        if (!strcmp(hr.method, "GET") && !strcmp(hr.path, "/expert-profile")) {
            send_expert_profile(s, fd);
            http_request_free(&hr);
            goto next_req;
        }
        if (!strcmp(hr.method, "GET") && !strcmp(hr.path, "/slots")) {
            send_slots(s, fd, http_query_equals(&hr, "fail_on_no_slot", "1"));
            http_request_free(&hr);
            goto next_req;
        }
        if (!strcmp(hr.method, "GET") && !strcmp(hr.path, "/qpool")) {
            send_qpool(s, fd);
            http_request_free(&hr);
            goto next_req;
        }
        if (s->model_count == 0 && s->engine) {
            char model_path[320];
            char short_path[320];
            const char *mid = server_model_id(s->engine);
            snprintf(model_path, sizeof(model_path), "/v1/models/%s", mid);
            snprintf(short_path, sizeof(short_path), "/models/%s", mid);
            if (!strcmp(hr.method, "GET") &&
                (!strcmp(hr.path, model_path) || !strcmp(hr.path, short_path))) {
                send_model(s, fd);
                http_request_free(&hr);
                goto next_req;
            }
        }
        if (!strcmp(hr.method, "POST") && !strcmp(hr.path, "/tokenize")) {
            handle_tokenize(s, fd, &hr);
            http_request_free(&hr);
            goto next_req;
        }
        if (!strcmp(hr.method, "POST") && !strcmp(hr.path, "/detokenize")) {
            handle_detokenize(s, fd, &hr);
            http_request_free(&hr);
            goto next_req;
        }
        if (!strcmp(hr.method, "POST") && !strcmp(hr.path, "/apply-template")) {
            handle_apply_template(s, fd, &hr);
            http_request_free(&hr);
            goto next_req;
        }

        request req;
        char err[160];
        bool ok = false;
        const int ctx_size = p36_session_ctx(s->session);
        if (!strcmp(hr.method, "POST") && !strcmp(hr.path, "/v1/messages")) {
            ok = parse_anthropic_request(s->engine, s, hr.body, s->default_tokens,
                                         ctx_size, &req, err, sizeof(err));
        } else if (!strcmp(hr.method, "POST") && !strcmp(hr.path, "/v1/responses")) {
            ok = parse_responses_request(s->engine, s, hr.body, s->default_tokens,
                                         ctx_size, &req, err, sizeof(err));
        } else if (!strcmp(hr.method, "POST") && !strcmp(hr.path, "/v1/chat/completions")) {
            ok = parse_chat_request(s->engine, s, hr.body, s->default_tokens,
                                    ctx_size, &req, err, sizeof(err));
        } else if (!strcmp(hr.method, "POST") && !strcmp(hr.path, "/v1/completions")) {
            ok = parse_completion_request(s->engine, s, hr.body, s->default_tokens,
                                          ctx_size, &req, err, sizeof(err));
        } else {
            http_error(fd, 404, "unknown endpoint");
            http_request_free(&hr);
            goto next_req;
        }
        if (ok) req.raw_body = xstrndup(hr.body, hr.body_len);
        http_request_free(&hr);
        if (!ok) {
            (void)server_trim_idle_scratch(s, true);
            http_error(fd, 400, err);
            goto next_req;
        }
        request_apply_model_sampling_defaults(s->engine, &req);
        if (request_exceeds_context(&req, ctx_size)) {
            (void)server_trim_idle_scratch(s, true);
            http_error_context_length_exceeded(fd, &req, req.prompt.len, ctx_size);
            request_free(&req);
            goto next_req;
        }

        if (req.stream) {
            keep_alive = false;
            http_set_fd_keepalive(fd, false);
        }
        set_client_socket_nonblocking(fd);
        job j;
        memset(&j, 0, sizeof(j));
        j.fd = fd;
        j.req = req;
        pthread_mutex_init(&j.mu, NULL);
        pthread_cond_init(&j.cv, NULL);

        pthread_mutex_lock(&j.mu);
        if (!enqueue(s, &j)) {
            pthread_mutex_unlock(&j.mu);
            http_error(fd, 503, "server shutting down");
            pthread_cond_destroy(&j.cv);
            pthread_mutex_destroy(&j.mu);
            request_free(&j.req);
            goto next_req;
        }
        while (!j.done) pthread_cond_wait(&j.cv, &j.mu);
        pthread_mutex_unlock(&j.mu);

        pthread_cond_destroy(&j.cv);
        pthread_mutex_destroy(&j.mu);
        request_free(&j.req);

next_req:
        if (model_locked) pthread_rwlock_unlock(&s->swap_lock);
        server_check_device_loss_exit();
        cors_clear_fd_origin(fd);

        pthread_mutex_lock(&s->mu);
        bool stop_now = s->stopping || g_stop_requested ||
                          s->clients >= P36_HTTP_KEEPALIVE_CLIENT_LIMIT;
        pthread_mutex_unlock(&s->mu);
        if (!keep_alive || !http_fd_keepalive(fd) || stop_now) break;
    }

    buf_free(&conn.carry);
    http_clear_fd_state(fd);
    close(fd);
    client_done(s);
    return NULL;
}

static int listen_on(const char *host, int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int yes = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)port);
    if (!strcmp(host, "localhost")) host = "127.0.0.1";
    if (inet_pton(AF_INET, host, &sa.sin_addr) != 1) {
        close(fd);
        errno = EINVAL;
        return -1;
    }
    if (bind(fd, (struct sockaddr *)&sa, sizeof(sa)) != 0) {
        close(fd);
        return -1;
    }
    if (listen(fd, 128) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static void configure_client_socket(int fd) {
    struct timeval tv;
    tv.tv_sec = P36_SERVER_IO_TIMEOUT_SEC;
    tv.tv_usec = 0;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

static void set_client_socket_nonblocking(int fd) {
    /* The inference worker writes streaming responses itself.  Once a request is
     * queued, a blocked socket would block every other request too, so slow
     * clients are failed instead of back-pressuring the model session. */
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags >= 0) (void)fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

typedef struct {
    p36_engine_options engine;
    const char *host;
    int port;
    int ctx_size;
    int default_tokens;
    uint64_t default_seed;
    float default_presence_penalty;
    float default_frequency_penalty;
    bool default_presence_penalty_set;
    bool default_frequency_penalty_set;
    float default_temperature;
    int default_top_k;
    float default_top_p;
    float default_min_p;
    float default_repeat_penalty;
    bool default_temperature_set;
    bool default_top_k_set;
    bool default_top_p_set;
    bool default_min_p_set;
    bool default_repeat_penalty_set;
    const char *ban_text[16];
    int n_ban_text;
    const char *trace_path;
    const char *kv_disk_dir;
    const char *models_dirs[8];
    int n_models_dirs;
    bool model_explicit;
    const char *vision_dirs[8];
    int n_vision_dirs;
    const char *vision_for[32];
    int n_vision_for;
    uint64_t kv_disk_space_mb;
    uint64_t ram_kv_pool_mib;   /* --ram-kv-pool-mib: RAM budget of pinned prefix-KV snapshots */
    kv_cache_options kv_cache;
    bool kv_cache_reject_different_quant;
    bool disable_exact_tool_replay;
    int tool_memory_max_ids;
    bool enable_cors;
    int batched_sessions;
    int llama_parallel;   /* -np/--parallel: llama.cpp splits -c across the slots */
    int mixed_prefill_quantum;
    bool enable_metrics;
    bool enable_slots;
    const char *expert_profile_path;   /* --expert-profile FILE: routed-expert histogram dump */
    bool plan_only;
    bool ctx_auto;
    bool auto_plan;             /* --auto: hardware-aware planner */
    /* Who set each planner input: explicit CLI/TOML values stay authoritative
     * over --auto choices (precedence CLI > env > TOML > --auto > defaults). */
    bool ctx_explicit;
    bool kv_k_explicit;
    bool kv_v_explicit;
    bool prefill_explicit;
    bool mtp_draft_explicit;
    int mem_guard_mib;
    bool exit_on_device_loss;
    const char *qpool_mtp_load;   /* --qpool-mtp-load TABLE|default|fixed (NULL = fixed) */
} server_config;

static int parse_int_arg(const char *s, const char *opt) {
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (!s[0] || *end || v <= 0 || v > INT_MAX) {
        server_log(P36_LOG_DEFAULT, "p36-server: invalid value for %s: %s", opt, s);
        exit(2);
    }
    return (int)v;
}

static int parse_nonneg_int_arg(const char *s, const char *opt) {
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (!s[0] || *end || v < 0 || v > INT_MAX) {
        server_log(P36_LOG_DEFAULT, "p36-server: invalid value for %s: %s", opt, s);
        exit(2);
    }
    return (int)v;
}

static float parse_float_arg(const char *s, const char *opt, float minv, float maxv) {
    char *end = NULL;
    float v = strtof(s, &end);
    if (!s[0] || *end || !isfinite(v) || v < minv || v > maxv) {
        server_log(P36_LOG_DEFAULT, "p36-server: invalid value for %s: %s", opt, s);
        exit(2);
    }
    return v;
}

static const char *need_arg(int *i, int argc, char **argv, const char *opt) {
    if (*i + 1 >= argc || p36_cli_token_is_option(argv[*i + 1])) {
        server_log(P36_LOG_DEFAULT, "p36-server: missing value for %s", opt);
        exit(2);
    }
    return argv[++(*i)];
}

static void log_context_memory(p36_backend backend, int ctx_size,
                               uint32_t prefill_chunk, int session_count,
                               p36_kv_cache_type cache_type_k,
                               p36_kv_cache_type cache_type_v) {
    p36_context_memory m = p36_context_memory_estimate_configured(
            backend, ctx_size, prefill_chunk, cache_type_k, cache_type_v);
    server_log(P36_LOG_DEFAULT,
               "p36-server: context buffers %.2f MiB (ctx=%d, backend=%s, prefill_chunk=%u, raw_kv_rows=%u, compressed_kv_rows=%u)",
               (double)m.total_bytes / (1024.0 * 1024.0),
               ctx_size,
               p36_backend_name(backend),
               m.prefill_cap,
               m.raw_cap,
               m.comp_cap);
    if (session_count > 1) {
        server_log(P36_LOG_DEFAULT,
                   "p36-server: %d resident sessions request about %.2f GiB of context buffers",
                   session_count,
                   (double)m.total_bytes * (double)session_count /
                       (1024.0 * 1024.0 * 1024.0));
    }
}

static void server_close_resources(server *s) {
    if (s->trace) {
        if (s->trace != stderr) fclose(s->trace);
        s->trace = NULL;
    }
    server_image_cache_clear(&s->image_cache);
    kv_cache_close(&s->kv);
    p36_ramkv_pool_free(&s->ramkv);
    tool_memory_free(&s->tool_mem);
    for (int i = 0; i < s->slot_count; i++) {
        slot_pending_clear(&s->slots[i]);
        p36_session_free(s->slots[i].session);
    }
    free(s->slot_threads);
    free(s->slots);
    telemetry_free(s->telemetry);
    s->telemetry = NULL;
    pthread_mutex_destroy(&s->tool_mu);
    pthread_mutex_destroy(&s->kv_mu);
    pthread_mutex_destroy(&s->inference_mu);
    pthread_mutex_destroy(&s->model_mu);
    pthread_mutex_destroy(&s->trace_mu);
    pthread_cond_destroy(&s->model_cv);
    pthread_rwlock_destroy(&s->swap_lock);
    server_models_free(s);
    free(s->ban_ids);
    pthread_cond_destroy(&s->clients_cv);
    pthread_cond_destroy(&s->cv);
    pthread_mutex_destroy(&s->mu);
    p36_engine_close(s->engine);
    memset(s, 0, sizeof(*s));
}

static void usage(FILE *fp) {
    fprintf(fp,
        "Usage: p36-server [options]\n"
        "\n"
        "Model and runtime:\n"
        "  -m, --model FILE|DIR\n"
        "      GGUF file, BCQ model directory (containing bcq.json), or a folder of models\n"
        "      (treated as --models-dir). Default: " P36_DEFAULT_MODEL_PATH "\n"
        "  --chat-template FILE|off\n"
        "      Load an external .jinja chat template file, or 'off' to disable auto-detected BCQ templates.\n"
        "  --mtp FILE\n"
        "      Optional MTP support GGUF used for draft-token probes.\n"
        "  --mtp-draft N\n"
        "      Maximum autoregressive MTP draft tokens per speculative step. Default: 1\n"
        "  --mtp-margin F\n"
        "      Minimum recursive-draft confidence for the fast N=2 verifier. Default: 3\n"
        "  -c, --ctx N|auto\n"
        "      Context size allocated at startup, or 'auto' to pick max safe --ctx from MemAvailable. Default: 32768\n"
        "  --auto\n"
        "      Hardware-aware planner: probe host memory and (on Vulkan) UMA/VRAM size and GPU features,\n"
        "      then pick the KV cache type, --prefill-chunk, --mtp-draft and --ctx from the memguard plan.\n"
        "      Prints a --plan-style readout of every choice. Explicit flags stay authoritative\n"
        "      (precedence: CLI > env > TOML > --auto > built-in defaults). Default: off\n"
        "  --pool-connect HOST:PORT\n"
        "      Run only the first layers and the LM head here and the rest on a remote worker\n"
        "      (p36-stage --role worker --head-local). Inkling only. Needs --batched-session for several\n"
        "      sessions (at most 8). Not combined with --mtp, --lookup-k, --kv-disk-dir, --models-dir.\n"
        "  --pool-spare HOST:PORT\n"
        "      Second worker address, tried after --pool-grace-s when the first does not come back.\n"
        "      P36_POOL_SPARE_START_CMD runs once at that point (on-demand spare).\n"
        "  --pool-budget-s N\n"
        "      Recovery budget in seconds, requests wait this long for a failed worker. Default: 120\n"
        "  --pool-grace-s N\n"
        "      Seconds before the spare is tried. Default: 10\n"
        "  --pool-auth-secret-file FILE\n"
        "      Shared secret for the worker handshake (file mode 600, no encryption). Both sides need it.\n"
        "  --pool-ckpt-dir DIR\n"
        "      Write per-stage checkpoints of the local slice to DIR (NVMe). The worker needs --ckpt-dir as well. After a worker loss the pool restores from them and\n"
        "      replays only the tokens after the checkpoint. Default: off\n"
        "  --pool-ckpt-max-gb G\n"
        "      Disk budget of the local checkpoint directory. Stale stores of other sessions are dropped oldest first, then checkpoints are skipped while over. Default: no cap\n"
        "  --pool-ckpt-interval N\n"
        "      Tokens between checkpoints of a session. Default: 4096\n"
        "  --pool-cut N\n"
        "      Layer where the model is cut, 6 (default) or 42.\n"
        "  --pool-cut-end N\n"
        "      42 = ring: this node also runs layers 42 to 47 and the head, the worker runs the loop core only (even weight split, needs --pool-cut 6 and\n"
        "      a worker started with --cut 6 --cut-end 42). 48 or unset = single cut. Default: single cut\n"
        P36X(P36X_POOL_HELP)
        "  --qpool HOST:PORT[,HOST:PORT]\n"
        "      Qwen4 BCQ pool coordinator: run layers [0,cut) here and the rest on one or two stage workers\n"
        "      (p36-qstage). The last worker holds the head, the sampler and MTP. Vulkan only. Not combined with\n"
        "      --kv-disk-dir, --models-dir, --vision or --pool-connect. At most 8 sessions (--batched-session).\n"
        "  --qpool-cuts C1[,C2]\n"
        "      First layer of each worker, one cut per worker, strictly increasing. Default: chosen by the coordinator.\n"
        "  --qpool-mtp on|off\n"
        "      Whether a request without an \"mtp\" field runs MTP on the last stage. Default: off\n"
        "  --qpool-mtp-fill request|always\n"
        "      Fill the MTP KV only for MTP-on requests (default) or for every row (no holes, prefill pays for it).\n"
        "  --qpool-mtp-load TABLE|default|strong|weak|fixed\n"
        "      MTP by load: an MTP-on request drafts k tokens per step, k chosen from the number of active decode\n"
        "      streams. TABLE = N:V[,N:V...], N = streams (first 1, increasing; the last holds for every larger count),\n"
        "      V = d (the worker's depth) or 0..16 (0 = plain steps, batchable; the MTP KV stays filled).\n"
        "      default = strong = " P36_MTP_LOAD_DEFAULT " (MTP at every load: a strong MTP head such as stock BCQ v3.0,\n"
        "      which beats batching even at 4 streams). weak = " P36_MTP_LOAD_WEAK " (an nf4b-class head: MTP at 1\n"
        "      stream, batched plain steps from 2). The model files carry no hint, so pick weak by hand for such a\n"
        "      model. Acts only when the last stage has an MTP head. fixed = a request is MTP or not for its whole\n"
        "      life. Default: fixed\n"
        "  --parity\n"
        "      Pool parity mode: FP32 hop only, the last stage can return logits rows. Needs --qpool.\n"
        "  -ctk, --cache-type-k TYPE\n"
        "      KV cache K type: f16, q8_0, q4_0, sealkv4 or sealkv2 (SealKV: Qwen4 Vulkan, K and V both). Default: Vulkan resident q8_0, otherwise f16\n"
        "  -ctv, --cache-type-v TYPE\n"
        "      KV cache V type: f16, q8_0, q4_0, sealkv4 or sealkv2 (SealKV: Qwen4 Vulkan, K and V both). Default: Vulkan resident q4_0, otherwise f16\n"
        "  -n, --tokens N          (alias: --default-tokens)\n"
        "      Default max output tokens when the client omits a limit. Default: 1048576 (1M)\n"
        "  --presence-penalty F    (alias: --default-presence-penalty)\n"
        "      Default presence_penalty when the client omits one. Range -2..2. Default: 0 (1.5 for KAT-Coder).\n"
        "      Guards against a request degenerating into verbatim repetition. Explicit client values win.\n"
        "  --frequency-penalty F   (alias: --default-frequency-penalty)\n"
        "      Default frequency_penalty when the client omits one. Range -2..2. Default: 0. Explicit client values win.\n"
        "  --temp F                (alias: --temperature)\n"
        "      Default temperature when the client omits one. Range 0..100. Default: model default. Explicit client values win.\n"
        "  --top-k N\n"
        "      Default top_k when the client omits one. Range 0 or more (0 = off). Default: model default. Explicit client values win.\n"
        "  --top-p F\n"
        "      Default top_p when the client omits one. Range 0..1. Default: model default. Explicit client values win.\n"
        "  --min-p F\n"
        "      Default min_p when the client omits one. Range 0..1. Default: model default. Explicit client values win.\n"
        "  --repeat-penalty F\n"
        "      Default repeat_penalty when the client omits one. Range 0.5..2.0. Default: 1 (off). Explicit client values win.\n"
        "  --ban-text STR\n"
        "      Repeatable (max 16). Ban every token whose text contains STR (logit_bias -100); a client\n"
        "      logit_bias entry for the same id wins. Example: --ban-text '—' --ban-text '–'\n"
        "  -t, --threads N\n"
        "      CPU helper threads for lightweight host-side work.\n"
        "  --prefill-chunk N\n"
        "      GPU graph prefill chunk size. Default: auto; resident GPU resolves to 1024.\n"
        "      Disk KV checkpoints land on multiples of it; 512 caches more of a short system prompt.\n"
        "  --f32-fast-wide\n"
        "      Opt-in 256-thread f32 matvec. Faster, but reassociates the MoE router gate.\n"
        "      Benchmarking only: observed to break long-context chat. See README.md.\n"
        "  --attn-span N\n"
        "      Attention split-K span in keys. Default: 512. 128 measured +2.2%% at ctx 2048 only;\n"
        "      error and combine cost both scale with context/span. Not validated for long context.\n"
        "  --quality\n"
        "      Prefer exact kernels where faster approximate paths exist; MTP uses strict verification.\n"
        "  --dir-steering-file FILE\n"
        "      Load an n_layer x n_embd f32 direction matrix for directional steering.\n"
        "  --dir-steering-ffn F\n"
        "      Apply steering after FFN outputs: y -= F*v*dot(v,y). Default with file: 1\n"
        "  --dir-steering-attn F\n"
        "      Apply steering after attention outputs. Default: 0\n"
        "  --warm-weights\n"
        "      Touch mapped tensor pages before serving. Slower startup, fewer first-use stalls.\n"
        "  --ssd-streaming\n"
        "      Keep non-routed weights resident and stream selected routed experts from SSD.\n"
        "  --ssd-streaming-cold\n"
        "      Start SSD streaming with an empty dynamic expert cache.\n"
        "  --ssd-streaming-cache-experts N|NGB\n"
        "      Dynamic expert cache as an expert count or GiB budget.\n"
        "  --ssd-streaming-full-layers N\n"
        "      Keep the first N routed layers resident. Use 0 to disable.\n"
        "  --ssd-streaming-preload-experts N\n"
        "      Override the number of dynamic expert slots preloaded at startup.\n"
        "  --nvme-kv-ram-mib N\n"
        "      RAM LRU cache budget (MiB) for paged NVMe KV cache.\n"
        "  --nvme-kv-path PATH\n"
        "      Backing file path for paged NVMe KV cache.\n"
        "  --simulate-used-memory NGB\n"
        "      Reserve memory before auto-sizing the streaming cache.\n"
        "  --vulkan | --cpu | --backend NAME\n"
        "      Select Vulkan or CPU.\n"
#if defined(P36_HAVE_CUDA) && !defined(P36_NO_GPU)
        "  --cuda\n"
        "      Select standalone native CUDA backend (BCQ models, skips Vulkan init).\n"
#endif
        "\n"
        "HTTP API:\n"
        "  --vision FILE\n"
        "      Accept PNG/JPEG images using a disk-streamed Vulkan vision sidecar.\n"
        "  --image-max-tokens N | --image-min-tokens N\n"
        "      Image token cap, 1..16384 (one token = 32x32 px). Default 8..4096. A larger image is downscaled\n"
        "      to the cap and logged. A request may lower the cap\n"
        "      with \"image_max_tokens\" in the body, never raise it above this option.\n"
        "  --host HOST\n"
        "      Bind address. Default: 127.0.0.1\n"
        "  --port N\n"
        "      Bind port. Default: 8000\n"
        "  --trace FILE\n"
        "      Write a human-readable session trace: prompts, cache decisions, output, tool calls.\n"
        "  -v, --verbose\n"
        "      Also log prefill/decode progress lines and image cache hits.\n"
        "  --debug\n"
        "      Log everything: -v, one line per generated token, and (without --trace) the\n"
        "      full trace on stderr: raw request JSON, rendered prompt, cache decisions.\n"
        "  --batched-session N\n"
        "      Keep N resident sessions and batch decode-ready GPU requests.\n"
        "  --ram-kv-pool-mib N\n"
        "      RAM budget (MiB) for up to 2 immutable pinned system+tools prefix-KV snapshots\n"
        "      shared across --batched-session slots: a slot whose prompt starts with a pinned\n"
        "      prefix (model + quant + KV type + prefix token-ID hash match) reuses the snapshot\n"
        "      instead of re-prefilling. Default: 0 (off). Bytes count against the memory plan.\n"
        "  --mixed-prefill-quantum N\n"
        "      Prefill tokens per scheduling turn while generation is active. Default: 128\n"
        "  --models DIR [DIR...], --models-dir DIR [DIR...]\n"
        "      Expose every loadable *.gguf and BCQ model directory in the DIRs on /v1/models and /models\n"
        "      (missing DIRs are skipped). Clients can load/unload via POST /models/load and POST /models/unload,\n"
        "      or request any catalog \"model\" to auto-load/swap it (one model resident at a time; starts unloaded\n"
        "      unless -m is also given). Not with --batched-session.\n"
        "  --vision-dir DIR [DIR...]\n"
        "      With --models: pair each model with a clip sidecar in DIR whose width matches and whose\n"
        "      name matches (or the only one of that width). Ambiguous models get no vision.\n"
        "  --vision-for MODEL_ID=FILE\n"
        "      With --models: explicit sidecar for one catalog id (repeatable; wins over --vision-dir).\n"
        "  --cors\n"
        "      Add Access-Control-Allow-* headers and answer browser preflight requests.\n"
        "  --cors-origin ORIGIN[,ORIGIN]\n"
        "      Allow CORS requests only from the listed origin(s) (repeatable; implies --cors).\n"
        "  --metrics\n"
        "      Enable the Prometheus-compatible /metrics endpoint. Default: disabled\n"
        "  --expert-profile FILE\n"
        "      Opt-in per-layer routed-expert histogram counters (MoE models only). Dumps a\n"
        "      documented JSON histogram of router expert-id hits and top-k mass per layer to\n"
        "      FILE on exit and serves the same document on GET /expert-profile, for offline\n"
        "      bcq-quant bit-allocation/pruning recipe generation. Default: disabled\n"
        "      (P36_EXPERT_PROFILE env var also works, for p36/p36-bench/p36-eval too).\n"
        "  --no-slots\n"
        "      Disable the llama-compatible /slots endpoint. Default: enabled\n"
        "  --slots\n"
        "      Accepted for llama.cpp command-line compatibility; /slots is already on by default.\n"
        "\n"
        "Thinking and sampling:\n"
        "  --nothink, --no-think\n"
        "      Force-disable thinking/reasoning for all models, overriding client thinking controls.\n"
        "  ignore_eos=true requires explicit temperature=0; stop strings and context limits still apply.\n"
        "  Chat requests default to thinking mode (xhigh on Qwen3.8).\n"
        "  Numeric reasoning_effort strings: 0 off; 1..33 low; 34..66 medium; 67..100 xhigh.\n"
        "  thinking.budget_tokens starts adaptive thinking closure and selects dense effort at 8k/16k/24k.\n"
        "  Agent controls on /v1/chat/completions (all optional, off unless sent):\n"
        "    thinking_budget N     hard cap: soft </think> bias from 75%%, forced at N reasoning tokens.\n"
        "    repetition_guard bool  stop repeated lines or passages in the answer (default off).\n"
        "                          Returns the partial chat answer with finish_reason=repetition.\n"
        "    action_budget N       after thinking, N content tokens with no tool call start a reasoning-leak\n"
        "                          check; a leak ends the reply with finish_reason=action_budget.\n"
        "    stop_after_tool_call  end decoding at the first complete tool call.\n"
        "  A tool call cut off by max_tokens is discarded, never returned as text: the choice gets\n"
        "  incomplete_tool_call=true (finish_reason stays length). Cut reasoning stays in reasoning_content.\n"
        "  usage adds completion_tokens_details.{reasoning_tokens,content_tokens} and\n"
        "  timings.{prefill_ms,decode_ms} (plus system_checkpoint with --kv-system-checkpoint).\n"
        "  Only reasoning_effort=max or output_config.effort=max requests Think Max.\n"
        "  Think Max requires --ctx >= 98304; smaller contexts use high.\n"
        "  thinking={type:disabled}, think=false, chat_template_kwargs.enable_thinking=false, or a -nothink model alias selects non-thinking mode.\n"
        "  Qwen and KAT-Coder preserve prior thinking by default; chat_template_kwargs.preserve_thinking=false strips it.\n"
        "  Qwen defaults are temperature=1, top_k=0, top_p=1, min_p=0.05.\n"
        "  KAT defaults are temperature=0.7, top_k=20, top_p=0.8, min_p=0.05.\n"
        "  Model defaults apply only to omitted sampling knobs; explicit client values win.\n"
        "\n"
        "Disk KV cache:\n"
        "  --kv-disk-dir DIR\n"
        "      Enable disk KV checkpoints in DIR. The directory is created if needed.\n"
        "  --kv-disk-space-mb N\n"
        "      Disk budget for checkpoint files. Default when enabled: 4096\n"
        "  --kv-system-checkpoint\n"
        "      Store the system-prompt+tools prefix once so new conversations skip its prefill.\n"
        "      Needs --kv-disk-dir. Keys include a model content fingerprint; ~80 MiB per checkpoint.\n"
        "  --kv-cache-min-tokens N\n"
        "      Do not save or load checkpoints shorter than N tokens. Default: 512\n"
        "  --kv-cache-cold-max-tokens N\n"
        "      Cold first prompts in [min,N] are saved automatically. 0 disables cold saves. Default: 30000\n"
        "  --kv-cache-continued-interval-tokens N\n"
        "      Save at absolute aligned frontiers spaced about N tokens apart. 0 disables. Default: 10000\n"
        "  --kv-cache-boundary-trim-tokens N\n"
        "      Trim this many tail tokens before cold boundary saves to avoid tokenizer boundary merges. Default: 32\n"
        "  --kv-cache-boundary-align-tokens N\n"
        "      Align cold boundary saves down to this token multiple. 0 disables alignment. Default: 2048\n"
        "  --kv-cache-reject-different-quant\n"
        "      Refuse checkpoints written by the same model with a different routed-expert quantization.\n"
        "  --disable-exact-tool-replay\n"
        "      Disable the tool-id -> exact sampled <tool_call> map. Tool history falls back to canonical JSON rendering.\n"
        "  --tool-memory-max-ids N\n"
        "      Maximum exact tool-call IDs kept in RAM for replay. Default: 100000\n"
        "\n"
        "  Cache triggers:\n"
        "      cold       save a stable prefix of a long first prompt before generation starts\n"
        "      continued  save absolute aligned restart frontiers during long prefill or generation\n"
        "      evict      save the live conversation before another request replaces it\n"
        "      shutdown   save the live conversation when the server exits cleanly\n"
        "\n"
        "Normal server command:\n"
        "  ./p36-server --ctx 100000 --kv-disk-dir /tmp/p36-kv --kv-disk-space-mb 8192\n"
        "\n"
        "Notes:\n"
        "  Use /v1/chat/completions, /v1/responses, /v1/completions, or /v1/messages.\n"
        "  Larger --ctx values allocate more KV memory at startup; the startup log prints the estimate.\n"
        "  Disk KV caching is best for agents that resend long prompts with stable prefixes.\n"
        "\n"
        "  --plan\n"
        "      Print a memory and config dry-run plan (weights, KV, scratch, host MemAvailable,\n"
        "      verdict, max safe --ctx) and exit 0 without loading the model onto GPU.\n"
        "  --mem-guard-mib N\n"
        "      Refuse inference POST requests with HTTP 503 when MemAvailable < N MiB (0 disables).\n"
        "      Overrides P36_MEM_GUARD_MIB. Default: 256\n"
        "  --exit-on-device-loss\n"
        "      Exit with status 75 (EX_TEMPFAIL) once Vulkan reports VK_ERROR_DEVICE_LOST\n"
        "      so supervisors such as systemd (Restart=on-failure) can restart the server.\n"
        "  --config FILE\n"
        "      Load defaults and [profile.<name>] settings from a TOML subset file.\n"
        "      Precedence: CLI flags > env vars > profile > [default] > built-in defaults.\n"
        "  --profile NAME\n"
        "      Select [profile.NAME] from --config FILE.\n"
        "  -h, --help\n"
        "      Show this help.\n");
}

static p36_backend parse_backend_arg(const char *s, const char *arg) {
    if (!strcmp(s, "vulkan")) return P36_BACKEND_VULKAN;
    if (!strcmp(s, "cpu")) return P36_BACKEND_CPU;
    server_log(P36_LOG_DEFAULT, "p36-server: invalid %s value: %s", arg, s);
    server_log(P36_LOG_DEFAULT, "p36-server: valid server backends are: vulkan, cpu");
    exit(2);
}

static p36_backend default_server_backend(void) {
#ifdef P36_NO_GPU
    return P36_BACKEND_CPU;
#else
    return P36_BACKEND_VULKAN;
#endif
}

