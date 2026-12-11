#!/usr/bin/env python3
"""Frequency-bucketed BCQ lm_head: hot vocab rows stay q8r, cold rows become nf4b.

Reads an existing pack's q8r lm_head (no BF16 source needed) and writes a new pack dir whose
head.safetensors holds:
  embed_tokens_bf16 : copied unchanged
  lm_head           : q8r blob, the N_hot hot rows in ascending vocab order
  lm_head_cold      : nf4b XCOAL blob, the N_cold other rows in ascending vocab order
  lm_head_perm      : U32[V], physical row -> vocab id (hot rows first, then cold)
Every other file is a symlink to the source pack. bcq.json gets the lm_head_cold.weight entry
and a top-level "head_bucket" block that the p36 loader reads.

Hot set: the fewest rows whose teacher mass (--mass, float64[V]) reaches --hot-mass, plus any
ids in --extra-hot (.npy). Cold rows: q8r rows dequantised to f32, then nf4b with one f16 scale
per 128 weights; the scale is absmax * c, with c chosen per group from --clips to minimise SSE.

  python3 gguf-tools/bcq_pack_head_bucket.py --src PACK --out NEWPACK --mass lm_head_mass.npy
  python3 gguf-tools/bcq_pack_head_bucket.py --verify NEWPACK --src PACK   # bit/err check only
"""
import argparse, json, multiprocessing as mp, os, struct, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bcq_pack import NF4, align_u32, pack_matrix_xcoal, xcoal_k_map  # noqa: E402

G = 128
NF4F = NF4.astype(np.float32)
MID = (NF4F[1:] + NF4F[:-1]) / 2


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def st_read(path):
    f = open(path, 'rb')
    n = struct.unpack('<Q', f.read(8))[0]
    return json.loads(f.read(n)), 8 + n


def st_tensor(path, key):
    h, base = st_read(path)
    e = h[key]
    a, b = e['data_offsets']
    return np.memmap(path, dtype=np.uint8, mode='r', offset=base + a, shape=(b - a,)), e


def q8r_rows(blob, V, K, rows):
    """Dequantise q8r rows -> f32 [len(rows), K]."""
    codes = blob[:V * K].view(np.int8).reshape(V, K)
    sc = blob[V * K:V * K + V * (K // G) * 2].view(np.float16).reshape(V, K // G)
    w = codes[rows].astype(np.float32).reshape(len(rows), K // G, G)
    return (w * sc[rows].astype(np.float32)[:, :, None]).reshape(len(rows), K)


def q8r_take(blob, V, K, rows):
    codes = blob[:V * K].view(np.int8).reshape(V, K)
    sc = blob[V * K:V * K + V * (K // G) * 2].view(np.float16).reshape(V, K // G)
    return np.ascontiguousarray(codes[rows]), np.ascontiguousarray(sc[rows])


def nf4b_quant(w, clips):
    """w f32 [R, K] -> codes u8 [R, K] (0..15), scales f16 [R, K/128]."""
    R, K = w.shape
    g = w.reshape(R, K // G, G)
    amax = np.abs(g).max(axis=2)
    best_err = np.full(amax.shape, np.inf, dtype=np.float32)
    best_sc = np.zeros(amax.shape, dtype=np.float16)
    for c in clips:
        sc = (amax * c).astype(np.float16)
        s = np.where(sc == 0, np.float16(1), sc).astype(np.float32)[:, :, None]
        idx = np.searchsorted(MID, g / s)
        err = ((NF4F[idx] * s - g) ** 2).sum(axis=2)
        better = err < best_err
        best_err[better] = err[better]
        best_sc[better] = sc[better]
    s = np.where(best_sc == 0, np.float16(1), best_sc).astype(np.float32)[:, :, None]
    codes = np.searchsorted(MID, g / s).astype(np.uint8).reshape(R, K)
    return codes, best_sc


def quant_block(job):
    """One block of cold rows -> (nf4b code words, scales, sq err, sq norm). Columns go in scale-group order."""
    src, key, V, K, rows, korder, clips = job
    blob, _ = st_tensor(f'{src}/head.safetensors', key)
    w = q8r_rows(blob, V, K, rows)[:, korder]
    cr, s = nf4b_quant(w, clips)
    c = np.empty_like(cr)
    c[:, korder] = cr
    b, hi, _, lpr = pack_matrix_xcoal(c, s, 'nf4b')
    assert lpr == 32
    return b[:hi], s, float(((nf4b_dequant(cr, s) - w) ** 2).sum()), float((w ** 2).sum())


def nf4b_dequant(codes, sc):
    R, K = codes.shape
    return (NF4F[codes].reshape(R, K // G, G) * sc.astype(np.float32)[:, :, None]).reshape(R, K)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--out')
    ap.add_argument('--mass')
    ap.add_argument('--hot-mass', type=float, default=0.995)
    ap.add_argument('--extra-hot', help='.npy of vocab ids forced hot')
    ap.add_argument('--clips', default='1.0,0.95,0.9,0.85,0.8,0.75,0.7')
    ap.add_argument('--block', type=int, default=8192)
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--verify', help='pack dir to check against --src')
    a = ap.parse_args()
    clips = [float(c) for c in a.clips.split(',')]

    bj = json.load(open(f'{a.src}/bcq.json'))
    ent = bj['tensors']['lm_head.weight']
    V, K = ent['shape']
    blob, _ = st_tensor(f'{a.src}/head.safetensors', ent['key'])
    assert ent['codec'] == 'q8r' and ent['sc_off_words'] * 4 == V * K

    if a.verify:
        return verify(a.verify, blob, V, K)

    m = np.load(a.mass)
    assert m.shape == (V,), m.shape
    order = np.argsort(-m, kind='stable')
    cum = np.cumsum(m[order]) / m.sum()
    n_hot = int(np.searchsorted(cum, a.hot_mass) + 1)
    hot = set(order[:n_hot].tolist())
    if a.extra_hot:
        hot |= set(np.load(a.extra_hot).astype(np.int64).tolist())
    hot = np.array(sorted(hot), dtype=np.int64)
    is_hot = np.zeros(V, bool)
    is_hot[hot] = True
    cold = np.nonzero(~is_hot)[0]
    perm = np.concatenate([hot, cold]).astype(np.uint32)
    log(f'hot {len(hot)} ({len(hot) / V:.2%}) cold {len(cold)}; mass cut {a.hot_mass}')

    # hot: q8r rows copied bit-exact
    hc, hs = q8r_take(blob, V, K, hot)
    hot_blob, _, hot_sc, _ = pack_matrix_xcoal((hc.astype(np.int16) + 128).astype(np.uint8), hs, 'q8r')

    # cold: nf4b, quantised and packed per row block (code words are row-major, so blocks concatenate).
    # An nf4b scale covers XCOAL lanes li = 4g..4g+3 (shader: group li >> 2), not 128 contiguous columns.
    k0, k1, _ = xcoal_k_map(K, 'nf4b')
    korder = np.stack([k0.reshape(K // 32, 16), k1.reshape(K // 32, 16)], axis=1).reshape(-1)
    assert sorted(korder.tolist()) == list(range(K))
    jobs = [(a.src, ent['key'], V, K, cold[i:i + a.block], korder, clips) for i in range(0, len(cold), a.block)]
    with mp.get_context('fork').Pool(a.jobs) as pool:
        res = pool.map(quant_block, jobs)
    code_w = [r[0] for r in res]
    scales = [r[1] for r in res]
    se = sum(r[2] for r in res)
    sw = sum(r[3] for r in res)
    log(f'cold nf4b rel_err {np.sqrt(se / sw):.4f}')
    code_u32 = np.concatenate(code_w)
    sc_u16 = np.concatenate(scales).view(np.uint16).reshape(-1)
    if len(sc_u16) & 1:
        sc_u16 = np.concatenate([sc_u16, np.zeros(1, np.uint16)])
    cold_hi = cold_sc = len(code_u32)
    cold_blob = align_u32(np.concatenate([code_u32, sc_u16.view(np.uint32)]), 16)

    os.makedirs(a.out, exist_ok=True)
    for f in os.listdir(a.src):
        if f in ('head.safetensors', 'bcq.json'):
            continue
        dst = f'{a.out}/{f}'
        if not os.path.lexists(dst):
            os.symlink(os.path.realpath(f'{a.src}/{f}'), dst)
    emb, emb_e = st_tensor(f'{a.src}/head.safetensors', 'embed_tokens_bf16')
    parts = [('embed_tokens_bf16', emb_e['dtype'], emb_e['shape'], emb),
             ('lm_head', 'U8', None, hot_blob.view(np.uint8)),
             ('lm_head_cold', 'U8', None, cold_blob.view(np.uint8)),
             ('lm_head_perm', 'U32', [V], perm.view(np.uint8))]
    hdr, off = {}, 0
    for k, dt, shp, arr in parts:
        hdr[k] = {'dtype': dt, 'shape': shp or [arr.nbytes], 'data_offsets': [off, off + arr.nbytes]}
        off += arr.nbytes
    hb = json.dumps(hdr, separators=(',', ':')).encode()
    hb += b' ' * (-(8 + len(hb)) % 64)  # keep tensor data 64-byte aligned
    with open(f'{a.out}/head.safetensors', 'wb') as f:
        f.write(struct.pack('<Q', len(hb)) + hb)
        for k, _, _, arr in parts:
            for j in range(0, arr.nbytes, 1 << 28):
                f.write(np.asarray(arr[j:j + (1 << 28)]).tobytes())
    log(f'head.safetensors {off / 2**20:.1f} MiB (lm_head {hot_blob.nbytes / 2**20:.1f} + cold '
        f'{cold_blob.nbytes / 2**20:.1f} + perm {perm.nbytes / 2**20:.2f}; was {blob.nbytes / 2**20:.1f})')

    bj['tensors']['lm_head.weight'] = dict(ent, shape=[len(hot), K], hi_off_words=int(hot_sc),
                                           sc_off_words=int(hot_sc), nbytes=int(hot_blob.nbytes))
    bj['tensors']['lm_head_cold.weight'] = {
        'file': 'head.safetensors', 'key': 'lm_head_cold', 'codec': 'nf4b', 'codec_id': 6,
        'rotate': False, 'seed': None, 'shape': [len(cold), K], 'hi_off_words': int(cold_hi),
        'sc_off_words': int(cold_sc), 'lpr': 32, 'nbytes': int(cold_blob.nbytes)}
    bj['head_bucket'] = {'n_hot': int(len(hot)), 'n_vocab': int(V), 'cold': 'lm_head_cold.weight',
                         'perm_key': 'lm_head_perm', 'hot_mass': a.hot_mass,
                         'cold_rel_err': round(float(np.sqrt(se / sw)), 6)}
    json.dump(bj, open(f'{a.out}/bcq.json', 'w'), indent=1)
    log('wrote', a.out)
    verify(a.out, blob, V, K)


def verify(pack, src_blob, V, K):
    """Hot rows bit-identical to the source; cold rows decode (via the XCOAL map) to the nf4b quant."""
    bj = json.load(open(f'{pack}/bcq.json'))
    hb = bj['head_bucket']
    n_hot, n_cold = hb['n_hot'], V - hb['n_hot']
    perm = st_tensor(f'{pack}/head.safetensors', 'lm_head_perm')[0].view(np.uint32)
    assert sorted(perm.tolist()) == list(range(V)), 'perm is not a permutation'
    hot_blob = st_tensor(f'{pack}/head.safetensors', 'lm_head')[0]
    hc = hot_blob[:n_hot * K].view(np.int8).reshape(n_hot, K)
    sc_off = bj['tensors']['lm_head.weight']['sc_off_words'] * 4
    hs = hot_blob[sc_off:sc_off + n_hot * (K // G) * 2].view(np.float16).reshape(n_hot, K // G)
    sc_, ss_ = q8r_take(src_blob, V, K, perm[:n_hot].astype(np.int64))
    assert np.array_equal(hc, sc_) and np.array_equal(hs.view(np.uint16), ss_.view(np.uint16)), 'hot rows differ'
    # cold: unpack a sample of rows through the XCOAL layout and compare with the f32 source
    ce = bj['tensors']['lm_head_cold.weight']
    cb = st_tensor(f'{pack}/head.safetensors', 'lm_head_cold')[0].view(np.uint32)
    nl = K // 32
    k0, k1, _ = xcoal_k_map(K, 'nf4b')
    rows = np.linspace(0, n_cold - 1, 64).astype(np.int64)
    w_lo = cb[:n_cold * nl * 4].reshape(n_cold, nl, 4)[rows]
    s_lo = (np.arange(4, dtype=np.uint32) * 4)[None, None, None, :]
    c0 = (w_lo[:, :, :, None] >> s_lo) & 15
    c1 = (w_lo[:, :, :, None] >> (16 + s_lo)) & 15
    sc = cb[ce['sc_off_words']:].view(np.float16)[:n_cold * (K // G)].reshape(n_cold, K // G)[rows]
    grp = (np.arange(nl) * 32) // G
    out = np.empty((len(rows), K), np.float32)
    out[:, k0] = NF4F[c0] * sc.astype(np.float32)[:, grp][:, :, None, None]
    out[:, k1] = NF4F[c1] * sc.astype(np.float32)[:, grp][:, :, None, None]
    ref = q8r_rows(src_blob, V, K, perm[n_hot:].astype(np.int64)[rows])
    rel = float(np.sqrt(((out - ref) ** 2).sum() / (ref ** 2).sum()))
    log(f'verify: perm ok, {n_hot} hot rows bit-identical, cold sample rel_err {rel:.4f}')
    assert rel < 0.2, rel


if __name__ == '__main__':
    main()
