#!/usr/bin/env python3
"""Quantize & pack Qwen4-35B-A3B MTP (mtp.*) into an optional self-contained mtp.safetensors.

Pure NumPy (no PyTorch required; runs fast on BC-250 CPU):
  - Dense trunk (18 matrices): q8r (8.125 bpw, unrotated, direct F32 input)
  - Head HC mixer down/up (2 matrices): raw F16 (matches main model output_hc)
  - Norms (9 vectors): raw F32 stored as (1.0 + w) (all Qwen4MoeTextRMSNorm)
  - Routed experts (256 x gate_up + down): WHT-32 rotated + pv2 (or pv25) using
    the container's fixed Gaussian 2D codebooks + 3-iter LS scale refinement,
    XCOAL-packed into blob + expert_table[256, 8].

Total footprint with pv2 experts: ~270 MiB (~0.264 GiB).
Self-contained: writes JSON metadata into safetensors __metadata__["bcq_mtp_meta"].
"""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import math
import os
import struct
import time
import numpy as np
from safetensors.numpy import save_file as save_st_numpy

CODEC_ID = {'pv2': 2, 'pv25': 3, 'nf4b': 6, 'q6r': 7, 'q8r': 8}


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def _hadamard32():
    H = np.ones((1, 1), dtype=np.float32)
    while H.shape[0] < 32:
        H = np.block([[H, H], [H, -H]])
    return H / math.sqrt(32.0)


H32 = _hadamard32()


def make_signs(K, seed):
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=K, dtype=np.uint32)  # 1 -> +1, 0 -> -1
    words = np.bitwise_or.reduce(
        bits.reshape(K // 32, 32) << np.arange(32, dtype=np.uint32)[None, :],
        axis=1,
    ).astype(np.uint32)
    s = bits.astype(np.float32) * 2.0 - 1.0
    return s, words


def rot_wht32(W, s):
    """W [..., K] float32 -> (W * s) @ blockdiag(H32)."""
    K = W.shape[-1]
    return ((W * s).reshape(*W.shape[:-1], K // 32, 32) @ H32).reshape(W.shape)


def wpl_of(codec):
    return 32 if codec in ('nf4b', 'q6r', 'q8r') else 64


def xcoal_k_map(K, codec):
    W = wpl_of(codec)
    four = W == 32
    ppw = 4 if four else 8
    xpl = W // 8
    nl = K // W
    LPR = min(32, nl)
    xcoal = (K % (LPR * W) == 0)
    li = np.arange(nl, dtype=np.int64)[:, None, None]
    q = np.arange(4, dtype=np.int64)[None, :, None]
    p = np.arange(ppw, dtype=np.int64)[None, None, :]
    e = q if four else (2 * q + (p // 4))
    sp = p if four else (p % 4)
    G = (((li // LPR) * xpl + e) * LPR + (li % LPR)) if xcoal else (li * xpl + e)
    k0 = G * 8 + 2 * sp
    return k0, k0 + 1, (LPR if xcoal else 1)


def xcoal_groups(K, codec):
    W = wpl_of(codec)
    if codec == 'q8r' or K % W:
        return np.arange(K, dtype=np.int64) // 128
    LPR = min(32, K // W)
    if K % (LPR * W):
        return np.arange(K, dtype=np.int64) // 128
    T = K // (LPR * W)
    XPL = W // 8
    g = np.empty(K, dtype=np.int64)
    for t in range(T):
        for j in range(LPR):
            li = t * LPR + j
            for e in range(XPL):
                xg = (t * XPL + e) * LPR + j
                g[xg * 8:(xg + 1) * 8] = li * W // 128
    return g


def align_u32(arr_u32, align_words=16):
    rem = len(arr_u32) % align_words
    if rem:
        arr_u32 = np.concatenate([arr_u32, np.zeros(align_words - rem, dtype=np.uint32)])
    return arr_u32


def pack_matrix_xcoal(codes_u8, scales_f16, codec):
    N = codes_u8.shape[0]
    ng = scales_f16.shape[1]
    K = codes_u8.shape[1] * (2 if codec in ('pv2', 'pv25') else 1)
    assert scales_f16.shape == (N, max(1, (K + 127) // 128))

    sc_u16 = np.ascontiguousarray(scales_f16, dtype=np.float16).view(np.uint16).reshape(-1)
    if len(sc_u16) & 1:
        sc_u16 = np.concatenate([sc_u16, np.zeros(1, dtype=np.uint16)])
    sc_u32 = sc_u16.view(np.uint32)

    if codec == 'q8r':
        c_i8 = (codes_u8.astype(np.int16) - 128).astype(np.int8)
        raw_u8 = np.ascontiguousarray(c_i8).view(np.uint8).reshape(-1)
        if len(raw_u8) % 4:
            raw_u8 = np.concatenate([raw_u8, np.zeros(4 - len(raw_u8) % 4, dtype=np.uint8)])
        code_u32 = raw_u8.view(np.uint32)
        hi_off = len(code_u32)
        sc_off = hi_off
        blob = align_u32(np.concatenate([code_u32, sc_u32]), 16)
        return blob, int(hi_off), int(sc_off), 1

    k0, k1, lpr = xcoal_k_map(K, codec)
    nl = k0.shape[0]
    pair_idx = k0 // 2
    c_ord = codes_u8[:, pair_idx].astype(np.uint32)
    lo4 = c_ord & 15
    shifts = (np.arange(8, dtype=np.uint32) * 4)[None, None, None, :]
    w_lo = np.bitwise_or.reduce(lo4 << shifts, axis=-1)
    code_u32 = np.ascontiguousarray(w_lo, dtype=np.uint32).reshape(-1)
    hi_off = len(code_u32)
    if codec == 'pv25':
        hi1 = (c_ord >> 4) & 1
        q_s = (np.arange(4, dtype=np.uint32) * 8)[None, None, :, None]
        p_s = np.arange(8, dtype=np.uint32)[None, None, None, :]
        hi_bits = (hi1 << (q_s + p_s)).reshape(N, nl, 32)
        hi_u32 = np.bitwise_or.reduce(hi_bits, axis=-1).astype(np.uint32).reshape(-1)
        sc_off = hi_off + len(hi_u32)
        blob = align_u32(np.concatenate([code_u32, hi_u32, sc_u32]), 16)
    else:
        sc_off = hi_off
        blob = align_u32(np.concatenate([code_u32, sc_u32]), 16)
    return blob, int(hi_off), int(sc_off), int(lpr)


def quant_q8r(W):
    """Symmetric group-128 int8 RTN. W [N, K] float32 -> (codes_u8 [N, K], scales_f16 [N, ng])."""
    N, K = W.shape
    ng = K // 128
    v = W.reshape(N, ng, 128)
    s = np.maximum(np.abs(v).max(axis=-1) / 127.0, 1e-10).astype(np.float16)
    sf = s.astype(np.float32)
    q = np.clip(np.round(v / sf[:, :, None]), -127, 127).astype(np.int16)
    codes = (q + 128).astype(np.uint8).reshape(N, K)
    return codes, s


def quant_pv_expert(Wr, cb, grp_order, grp_inv, ng, gs):
    """Quantize one rotated expert matrix Wr [R, K] to pv2/pv25 with 3-iter LS scale refine.
    Returns (codes_u8 [R, K//2], scales_f16 [R, ng])."""
    R, K = Wr.shape
    # Reorder columns into contiguous XCOAL groups (preserving adjacent pairs!)
    v = Wr[:, grp_order].reshape(R, ng, gs // 2, 2)  # [R, ng, 64, 2]
    s = np.maximum(np.sqrt(np.mean(v * v, axis=(-2, -1))), 1e-10).astype(np.float32)  # [R, ng]
    cb2 = np.sum(cb * cb, axis=-1)  # [C]
    for _ in range(3):
        t = (v / s[:, :, None, None]).reshape(-1, 2)          # [R*ng*64, 2]
        # Squared Euclidean distance via |t|^2 + |c|^2 - 2 t.c -> argmin(|c|^2 - 2 t.c)
        d = cb2[None, :] - 2.0 * (t @ cb.T)
        idx = np.argmin(d, axis=1).reshape(R, ng, gs // 2)
        q = cb[idx]                                            # [R, ng, 64, 2]
        num = np.sum(v * q, axis=(-2, -1))
        den = np.maximum(np.sum(q * q, axis=(-2, -1)), 1e-20)
        s = np.maximum(num / den, 1e-10)
    s_f16 = s.astype(np.float16)
    sf = s_f16.astype(np.float32)
    t = (v / sf[:, :, None, None]).reshape(-1, 2)
    d = cb2[None, :] - 2.0 * (t @ cb.T)
    idx_grp = np.argmin(d, axis=1).astype(np.uint8).reshape(R, K // 2)
    # Map pair indices back from group-sorted order to original pair order:
    # v[:, 2*p : 2*p+2] = Wr[:, grp_order[2*p] : grp_order[2*p]+2], so original pair q
    # sits at sorted pair p = grp_inv[2*q] // 2.
    pair_src = grp_inv[0::2] // 2
    codes = np.ascontiguousarray(idx_grp[:, pair_src])
    return codes, s_f16


def _pack_one_expert(args):
    W_gu, W_dn, s_gu, s_dn, cb_gu, cb_dn, ord_gu, inv_gu, ord_dn, inv_dn, codec = args
    Wr_gu = rot_wht32(W_gu, s_gu)
    c_gu, sc_gu = quant_pv_expert(Wr_gu, cb_gu, ord_gu, inv_gu, 2048 // 128, 128)
    b_gu, hi_gu, sc_off_gu, _ = pack_matrix_xcoal(c_gu, sc_gu, codec)

    Wr_dn = rot_wht32(W_dn, s_dn)
    c_dn, sc_dn = quant_pv_expert(Wr_dn, cb_dn, ord_dn, inv_dn, 512 // 128, 128)
    b_dn, hi_dn, sc_off_dn, _ = pack_matrix_xcoal(c_dn, sc_dn, codec)
    return b_gu, hi_gu, sc_off_gu, b_dn, hi_dn, sc_off_dn


class BF16SafetensorsReader:
    """Zero-torch BF16 safetensors reader via struct + mmap/read."""

    def __init__(self, src_dir):
        self.src_dir = src_dir
        self.wmap = json.load(open(os.path.join(src_dir, 'model.safetensors.index.json')))['weight_map']
        self._hdrs = {}

    def _open_hdr(self, fn):
        if fn not in self._hdrs:
            path = os.path.join(self.src_dir, fn)
            f = open(path, 'rb')
            hlen = struct.unpack('<Q', f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            self._hdrs[fn] = (f, 8 + hlen, hdr)
        return self._hdrs[fn]

    def get_f32(self, name):
        fn = self.wmap[name]
        f, base, hdr = self._open_hdr(fn)
        info = hdr[name]
        a, b = info['data_offsets']
        f.seek(base + a)
        raw = f.read(b - a)
        dt = info['dtype']
        shape = info['shape']
        if dt == 'BF16':
            u16 = np.frombuffer(raw, dtype=np.uint16)
            return ((u16.astype(np.uint32) << 16).view(np.float32)).reshape(shape)
        elif dt == 'F32':
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        elif dt == 'F16':
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        raise ValueError(f'Unsupported dtype {dt} for {name}')


DENSE_Q8R_TENSORS = [
    'mtp.fc_embedding.weight',
    'mtp.fc_hidden.weight',
    'mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight',
    'mtp.layers.0.attn_hyper_connection.block_inject_weight.weight',
    'mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight',
    'mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight',
    'mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight',
    'mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight',
    'mtp.layers.0.self_attn.q_proj.weight',
    'mtp.layers.0.self_attn.k_proj.weight',
    'mtp.layers.0.self_attn.v_proj.weight',
    'mtp.layers.0.self_attn.o_proj.weight',
    'mtp.layers.0.self_attn.indexer.index_qk_proj.weight',
    'mtp.layers.0.mlp.gate.weight',
    'mtp.layers.0.mlp.shared_expert_gate.weight',
    'mtp.layers.0.mlp.shared_expert.gate_proj.weight',
    'mtp.layers.0.mlp.shared_expert.up_proj.weight',
    'mtp.layers.0.mlp.shared_expert.down_proj.weight',
]

RAW_F16_TENSORS = [
    'mtp.hyper_connection_mixer.input_mix_weight_down.weight',
    'mtp.hyper_connection_mixer.input_mix_weight_up.weight',
]

PLUS1_NORM_TENSORS = [
    'mtp.pre_fc_norm_embedding.weight',
    'mtp.pre_fc_norm_hidden.weight',
    'mtp.hyper_connection_mixer.hc_norm.weight',
    'mtp.layers.0.attn_hyper_connection.hc_norm.weight',
    'mtp.layers.0.mlp_hyper_connection.hc_norm.weight',
    'mtp.layers.0.self_attn.q_norm.weight',
    'mtp.layers.0.self_attn.k_norm.weight',
    'mtp.layers.0.self_attn.indexer.q_layernorm.weight',
    'mtp.layers.0.self_attn.indexer.k_layernorm.weight',
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--src', required=True, help='HF BF16 source directory (shards 31,32,33 + index)')
    ap.add_argument('--model-dir', required=True, help='Target BCQ model directory (reads codebooks from bcq.json, writes mtp.safetensors)')
    ap.add_argument('--expert-codec', choices=('pv2', 'pv25'), default='pv2', help='Expert codec (default pv2 = ~265 MiB)')
    ap.add_argument('--out', default=None, help='Output path (default <model-dir>/mtp.safetensors)')
    a = ap.parse_args()

    t0 = time.time()
    out_path = a.out or os.path.join(a.model_dir, 'mtp.safetensors')
    bcq_meta = json.load(open(os.path.join(a.model_dir, 'bcq.json')))
    cb_gu = np.array(bcq_meta['codebooks'][f'cb_gate_up_{a.expert_codec}'], dtype=np.float16).astype(np.float32)
    cb_dn = np.array(bcq_meta['codebooks'][f'cb_down_{a.expert_codec}'], dtype=np.float16).astype(np.float32)

    reader = BF16SafetensorsReader(a.src)
    st_tensors = {}
    tmeta = {}
    dense_bytes = 0

    log('Packing 9 MTP norms (F32, 1.0 + w)...')
    for name in PLUS1_NORM_TENSORS:
        arr = (reader.get_f32(name) + 1.0).astype(np.float32)
        key = name.replace('.', '__')
        st_tensors[key] = arr
        tmeta[name] = {'key': key, 'codec': 'raw', 'dtype': 'F32', 'shape': list(arr.shape), 'norm_plus1': True, 'nbytes': int(arr.nbytes)}
        dense_bytes += arr.nbytes

    log('Packing 2 MTP head HC mixer weights (raw F16)...')
    for name in RAW_F16_TENSORS:
        arr = reader.get_f32(name).astype(np.float16)
        key = name.replace('.', '__')
        st_tensors[key] = arr
        tmeta[name] = {'key': key, 'codec': 'raw', 'dtype': 'F16', 'shape': list(arr.shape), 'norm_plus1': False, 'nbytes': int(arr.nbytes)}
        dense_bytes += arr.nbytes

    log('Quantizing 18 MTP dense matrices to q8r...')
    for name in DENSE_Q8R_TENSORS:
        W = reader.get_f32(name)
        codes, scales = quant_q8r(W)
        blob_u32, hi_off, sc_off, lpr = pack_matrix_xcoal(codes, scales, 'q8r')
        blob_u8 = blob_u32.view(np.uint8)
        key = name.replace('.', '__')
        st_tensors[key] = blob_u8
        tmeta[name] = {
            'key': key, 'codec': 'q8r', 'codec_id': CODEC_ID['q8r'],
            'rotate': False, 'seed': None, 'signs_key': None,
            'shape': list(W.shape), 'hi_off_words': hi_off, 'sc_off_words': sc_off,
            'lpr': lpr, 'nbytes': int(blob_u8.nbytes),
        }
        dense_bytes += blob_u8.nbytes
    log(f'  MTP trunk packed: {dense_bytes / 2**20:.2f} MiB ({time.time() - t0:.1f}s)')

    # Routed experts: 256 x (gate_up [1024, 2048] + down [2048, 512])
    seed_gu, seed_dn = 401001, 401002
    s_gu, w_gu = make_signs(2048, seed_gu)
    s_dn, w_dn = make_signs(512, seed_dn)
    sk_gu = f'signs__{seed_gu}__2048'
    sk_dn = f'signs__{seed_dn}__512'
    st_tensors[sk_gu] = w_gu
    st_tensors[sk_dn] = w_dn

    grp_gu = xcoal_groups(2048, a.expert_codec)
    ord_gu = np.argsort(grp_gu, kind='stable')
    inv_gu = np.argsort(ord_gu)
    assert np.all(ord_gu[1::2] - ord_gu[0::2] == 1)

    grp_dn = xcoal_groups(512, a.expert_codec)
    ord_dn = np.argsort(grp_dn, kind='stable')
    inv_dn = np.argsort(ord_dn)
    assert np.all(ord_dn[1::2] - ord_dn[0::2] == 1)

    log(f'Loading MTP experts BF16 and quantizing 256 experts to {a.expert_codec} (WHT-32 + 3-iter LS)...')
    W_gu_all = reader.get_f32('mtp.layers.0.mlp.experts.gate_up_proj')  # [256, 1024, 2048]
    W_dn_all = reader.get_f32('mtp.layers.0.mlp.experts.down_proj')     # [256, 2048, 512]
    E = W_gu_all.shape[0]
    assert E == 256 and W_gu_all.shape == (256, 1024, 2048) and W_dn_all.shape == (256, 2048, 512)

    blobs = []
    cur_words = 0
    etable = np.zeros((E, 8), dtype=np.uint32)
    cid = CODEC_ID[a.expert_codec]
    t_exp = time.time()
    n_workers = max(1, min(os.cpu_count() or 1, 8))
    log(f'  using {n_workers} CPU workers for {E} experts...')
    tasks = [
        (W_gu_all[e], W_dn_all[e], s_gu, s_dn, cb_gu, cb_dn, ord_gu, inv_gu, ord_dn, inv_dn, a.expert_codec)
        for e in range(E)
    ]
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for e, (b_gu, hi_gu, sc_off_gu, b_dn, hi_dn, sc_off_dn) in enumerate(pool.map(_pack_one_expert, tasks, chunksize=4)):
            etable[e, 0] = cid
            etable[e, 1] = cur_words
            etable[e, 2] = hi_gu
            etable[e, 3] = sc_off_gu
            blobs.append(b_gu)
            cur_words += len(b_gu)

            etable[e, 4] = cid
            etable[e, 5] = cur_words
            etable[e, 6] = hi_dn
            etable[e, 7] = sc_off_dn
            blobs.append(b_dn)
            cur_words += len(b_dn)

            if (e + 1) % 64 == 0:
                log(f'  experts {e + 1}/{E} ({time.time() - t_exp:.1f}s)')

    del W_gu_all, W_dn_all
    exp_blob_u8 = np.concatenate(blobs).view(np.uint8)
    st_tensors['blob'] = exp_blob_u8
    st_tensors['expert_table'] = etable

    mtp_meta = {
        'format_version': 1,
        'arch': 'qwen4_moe_mtp',
        'expert_codec': a.expert_codec,
        'gate_up': {'rotate': True, 'seed': seed_gu, 'signs_key': sk_gu, 'shape': [1024, 2048]},
        'down': {'rotate': True, 'seed': seed_dn, 'signs_key': sk_dn, 'shape': [2048, 512]},
        'blob_bytes': int(exp_blob_u8.nbytes),
        'tensors': tmeta,
    }

    tmp_path = out_path + '.tmp'
    save_st_numpy(st_tensors, tmp_path, metadata={'bcq_mtp_meta': json.dumps(mtp_meta)})
    os.replace(tmp_path, out_path)
    total_mib = os.path.getsize(out_path) / 2**20
    log(f'DONE! Wrote {out_path}: {total_mib:.1f} MiB '
        f'(trunk {dense_bytes/2**20:.1f} MiB + experts {exp_blob_u8.nbytes/2**20:.1f} MiB) in {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
