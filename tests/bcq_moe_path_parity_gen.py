#!/usr/bin/env python3
"""Fixtures for tests/test_bcq_moe_path_parity: one real expert layer of a pack (BCQ v3 or v4) and the reference
output of the NumPy decoder.  usage: bcq_moe_path_parity_gen.py PACK_DIR OUT_DIR [LAYER]"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bcq_decode import BCQContainer, silu  # noqa: E402

M, TOP_K = 24, 8   # 24 rows reach the grouped prefill path; the test also runs the first 1 and 3 rows


def f16x2(a):
    h = np.asarray(a, dtype=np.float16).view(np.uint16).astype(np.uint32)
    return h[..., 0] | (h[..., 1] << 16)


def main():
    pack, out, L = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0
    os.makedirs(out, exist_ok=True)
    bcq = BCQContainer(pack)
    cbs, lm = bcq.meta['codebooks'], bcq.meta['layers'][L]
    cb = {}
    for proj in ('gate_up', 'down'):
        w = cb[proj] = np.zeros(192, dtype=np.uint32)
        w[:16] = np.array(cbs['nf4'], dtype=np.float16).view(np.uint16)
        for base, c in ((32, 'pv2'), (64, 'pv25'), (128, 'pv3')):
            t = f16x2(cbs.get(f'cb_{proj}_{c}', cbs.get(f'cb_{c}')))
            w[base:base + len(t)] = t
    sp = bcq.spinor
    v4 = np.zeros(192 + 3 * 512 if sp else 0, dtype=np.uint32)
    if sp:
        v4[:16] = cb['gate_up'][:16]
        for i, (base, c) in enumerate(((32, 'pv2'), (64, 'pv25'), (128, 'pv3'))):
            t = f16x2(sp[f'cb_{c}'])
            v4[base:base + len(t)] = t
            T = np.einsum('mij,s->msij', sp[f'm64_{c}'], sp['sc2_grid']).reshape(256, 2, 2)   # byte = m * 4 + s
            v4[192 + i * 512:192 + (i + 1) * 512] = f16x2(T.transpose(0, 2, 1)).reshape(-1)   # columns
    fe, tr = bcq._open(lm['experts_file']), bcq._open('trunk.safetensors')
    rng = np.random.default_rng(7)
    X = rng.standard_normal((M, 2048)).astype(np.float32) * 0.5
    ids = np.stack([rng.permutation(256)[:TOP_K] for _ in range(M)]).astype(np.uint32)
    ids[1, :4] = ids[0, :4]                      # shared experts for the dedup path
    wts = rng.dirichlet(np.ones(TOP_K), M).astype(np.float32)
    W, Y = {}, np.zeros((M, 2048), dtype=np.float32)
    for m in range(M):
        for e, t in zip(ids[m], wts[m]):
            if e not in W:
                W[e] = bcq.expert(L, int(e), 'gate_up'), bcq.expert(L, int(e), 'down')
            g, u = np.split(W[e][0] @ X[m], 2)
            Y[m] += t * (W[e][1] @ (silu(g) * u))
    n = {}
    for e in W:
        for p in ('gate_up', 'down'):
            n[p, lm[p]['codecs'][e]] = n.get((p, lm[p]['codecs'][e]), 0) + 1
    assert len(n) == 8, n                        # every codec in both projections
    for name, a in dict(cb_gu=cb['gate_up'], cb_dn=cb['down'], cb_v4=v4, blob=fe.get_tensor('blob'), et=fe.get_tensor('expert_table'),
                        signs=np.concatenate([tr.get_tensor(lm[p]['signs_key']) for p in ('gate_up', 'down')]),
                        x=X, ids=ids, wts=wts, y=Y).items():
        np.ascontiguousarray(a).tofile(f'{out}/{name}.bin')
    print(f'layer {L}, format {bcq.meta["format_version"]}: {len(W)} experts, {n}')


if __name__ == '__main__':
    main()
