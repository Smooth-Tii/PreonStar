#!/usr/bin/env python3
"""Pack BCQ-native FlashHead into head.safetensors (zero +400 MiB RAM duplication).

Reorders lm_head's already-quantized q8r rows into C=512 balanced spherical k-means
clusters of B=485 rows each (512 * 485 = 248,320 exact!), storing:
  - lm_head       : cluster-contiguous q8r blob (identical byte size, zero re-quantization!)
  - lm_head_perm  : U32[V] mapping physical row -> original vocab token id (0.95 MiB)
  - fh_centroids  : F16[C, K] cluster centroids for top-P routing (2.00 MiB)
  - embed_tokens  : untouched BF16 host-mmap table

Updates bcq.json with the "flashhead" metadata block and verifies 0.0 bit-exact parity
between unpermuted cluster-ordered lm_head and the original lm_head.
"""
import argparse
import json
import os
import time
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file as save_st_numpy


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def unpack_q8r_rows(blob_u8, N, K):
    """Extract raw int8 codes [N, K] and f16 scales [N, ng] from a BCQ q8r blob."""
    ng = K // 128
    blob_u32 = blob_u8.view(np.uint32)
    code_words = (N * K) // 4
    codes_i8 = blob_u32[:code_words].view(np.int8).reshape(N, K)
    sc_u16 = blob_u32[code_words:].view(np.uint16)[:N * ng]
    scales_f16 = sc_u16.view(np.float16).reshape(N, ng)
    return codes_i8, scales_f16


def pack_q8r_rows(codes_i8, scales_f16):
    """Repack int8 codes [N, K] and f16 scales [N, ng] into 64B-aligned BCQ q8r u8 blob."""
    code_u32 = np.ascontiguousarray(codes_i8, dtype=np.int8).view(np.uint32).reshape(-1)
    sc_u16 = np.ascontiguousarray(scales_f16, dtype=np.float16).view(np.uint16).reshape(-1)
    if len(sc_u16) & 1:
        sc_u16 = np.concatenate([sc_u16, np.zeros(1, dtype=np.uint16)])
    sc_u32 = sc_u16.view(np.uint32)
    hi_off = len(code_u32)
    sc_off = hi_off
    blob = np.concatenate([code_u32, sc_u32])
    rem = len(blob) % 16
    if rem:
        blob = np.concatenate([blob, np.zeros(16 - rem, dtype=np.uint32)])
    return blob.view(np.uint8), int(hi_off), int(sc_off)


def dequant_q8r(codes_i8, scales_f16):
    """Dequantize q8r [N, K] -> float32 [N, K] in chunks to keep peak RAM low."""
    N, K = codes_i8.shape
    W = np.empty((N, K), dtype=np.float32)
    chunk = 8192
    for i0 in range(0, N, chunk):
        i1 = min(N, i0 + chunk)
        sc = scales_f16[i0:i1].astype(np.float32)  # [c, K//128]
        c = codes_i8[i0:i1].astype(np.float32).reshape(i1 - i0, K // 128, 128)
        W[i0:i1] = (c * sc[:, :, None]).reshape(i1 - i0, K)
    return W


def balanced_spherical_kmeans(W, C=512, mb_steps=40, mb_size=24576, full_iters=4, seed=42):
    """Balanced spherical k-means into C exact-size clusters (N % C == 0).
    Returns:
      perm      : uint32[N] physical_row -> vocab_id
      centroids : float32[C, K] mean raw weight vector per cluster
    """
    N, K = W.shape
    assert N % C == 0, f'N={N} must be divisible by C={C}'
    B = N // C
    rng = np.random.default_rng(seed)

    log(f'Normalizing {N} x {K} lm_head rows...')
    t0 = time.time()
    norms = np.linalg.norm(W, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    U = W / norms  # unit-norm float32 [N, K] (~2.0 GiB)
    log(f'  normalized in {time.time() - t0:.1f}s')

    # k-means++ style seeded init (fast subsample)
    init_pool = rng.choice(N, size=min(N, 32768), replace=False)
    Up = U[init_pool]
    cent = np.empty((C, K), dtype=np.float32)
    cent[0] = Up[rng.integers(len(Up))]
    max_sim = Up @ cent[0]
    for ci in range(1, C):
        # pick farthest (lowest cosine sim) with slight randomness
        probs = np.maximum(1.0 - max_sim, 1e-6) ** 2
        probs /= probs.sum()
        pick = rng.choice(len(Up), p=probs)
        cent[ci] = Up[pick]
        sim = Up @ cent[ci]
        max_sim = np.maximum(max_sim, sim)
    del Up
    log(f'  k-means++ init ({C} centroids) in {time.time() - t0:.1f}s')

    # Mini-batch spherical k-means warm-up
    counts = np.ones(C, dtype=np.float32)
    for step in range(mb_steps):
        idx = rng.integers(0, N, size=mb_size)
        Xb = U[idx]                          # [mb, K]
        sims = Xb @ cent.T                   # [mb, C]
        asgn = sims.argmax(axis=1)           # [mb]
        # Accumulate batch sums per cluster
        bc = np.bincount(asgn, minlength=C).astype(np.float32)
        sums = np.zeros((C, K), dtype=np.float32)
        np.add.at(sums, asgn, Xb)
        nz = bc > 0
        eta = bc[nz] / (counts[nz] + bc[nz])
        cent[nz] = (1.0 - eta[:, None]) * cent[nz] + eta[:, None] * (sums[nz] / bc[nz, None])
        cent[nz] /= np.maximum(np.linalg.norm(cent[nz], axis=1, keepdims=True), 1e-12)
        counts[nz] += bc[nz]
    log(f'  mini-batch k-means ({mb_steps} steps) in {time.time() - t0:.1f}s')

    # Full spherical Lloyd iterations
    chunk = 16384
    for it in range(full_iters):
        sums = np.zeros((C, K), dtype=np.float32)
        cnt = np.zeros(C, dtype=np.int64)
        mean_sim = 0.0
        for i0 in range(0, N, chunk):
            i1 = min(N, i0 + chunk)
            sims = U[i0:i1] @ cent.T
            asgn = sims.argmax(axis=1)
            mean_sim += float(sims[np.arange(i1 - i0), asgn].sum())
            np.add.at(sums, asgn, U[i0:i1])
            cnt += np.bincount(asgn, minlength=C)
        nz = cnt > 0
        cent[nz] = sums[nz] / np.maximum(np.linalg.norm(sums[nz], axis=1, keepdims=True), 1e-12)
        # Re-seed any empty cluster from random point
        if not nz.all():
            for ci in np.where(~nz)[0]:
                cent[ci] = U[rng.integers(N)]
        log(f'  full iter {it + 1}/{full_iters}: mean_cos={mean_sim / N:.4f}, '
            f'min_sz={cnt.min()}, max_sz={cnt.max()} ({time.time() - t0:.1f}s)')

    # Balanced assignment (exact capacity B = N // C per cluster):
    # Compute top-K candidate clusters per token, then greedy assign in order of
    # highest top-1 similarity (tokens strongly belonging to a cluster get first pick).
    K_CAND = 16
    log(f'Running exact balanced assignment (C={C}, B={B}, top-{K_CAND} candidates)...')
    top_idx = np.empty((N, K_CAND), dtype=np.int32)
    top_sim = np.empty((N, K_CAND), dtype=np.float32)
    for i0 in range(0, N, chunk):
        i1 = min(N, i0 + chunk)
        sims = U[i0:i1] @ cent.T  # [c, C]
        part = np.argpartition(-sims, K_CAND, axis=1)[:, :K_CAND]
        pvals = np.take_along_axis(sims, part, axis=1)
        ord_p = np.argsort(-pvals, axis=1)
        top_idx[i0:i1] = np.take_along_axis(part, ord_p, axis=1)
        top_sim[i0:i1] = np.take_along_axis(pvals, ord_p, axis=1)

    # Order tokens by descending best-cluster cosine similarity
    order = np.argsort(-top_sim[:, 0])
    cluster_rows = [[] for _ in range(C)]
    rem_cap = np.full(C, B, dtype=np.int32)
    unassigned = []
    for tok in order:
        placed = False
        cands = top_idx[tok]
        for j in range(K_CAND):
            c = int(cands[j])
            if rem_cap[c] > 0:
                cluster_rows[c].append(int(tok))
                rem_cap[c] -= 1
                placed = True
                break
        if not placed:
            unassigned.append(int(tok))

    if unassigned:
        log(f'  assigning {len(unassigned)} overflow tokens to best remaining clusters...')
        open_c = np.where(rem_cap > 0)[0]
        # Compute exact similarities against remaining open clusters
        for u0 in range(0, len(unassigned), 4096):
            batch_toks = unassigned[u0:u0 + 4096]
            open_c = np.where(rem_cap > 0)[0]
            sims = U[batch_toks] @ cent[open_c].T  # [b, n_open]
            for bi, tok in enumerate(batch_toks):
                row_s = sims[bi]
                # pick best still-open cluster
                ord_o = np.argsort(-row_s)
                for oi in ord_o:
                    c = int(open_c[oi])
                    if rem_cap[c] > 0:
                        cluster_rows[c].append(tok)
                        rem_cap[c] -= 1
                        break

    assert all(len(r) == B for r in cluster_rows), 'Cluster balance failed!'
    perm = np.array([tok for r in cluster_rows for tok in r], dtype=np.uint32)
    assert len(perm) == N and len(np.unique(perm)) == N

    # Compute final centroids in RAW weight space (mean of raw W rows in each cluster)
    # and also evaluate unit-centroid vs raw-centroid recall on synthetic queries.
    raw_cent = np.empty((C, K), dtype=np.float32)
    unit_cent = np.empty((C, K), dtype=np.float32)
    mean_cos = 0.0
    for c in range(C):
        rows = perm[c * B:(c + 1) * B]
        mc = W[rows].mean(axis=0)
        raw_cent[c] = mc
        uc = U[rows].mean(axis=0)
        uc /= max(float(np.linalg.norm(uc)), 1e-12)
        unit_cent[c] = uc
        mean_cos += float((U[rows] @ uc).mean())
    mean_cos /= C
    log(f'  balanced clusters ready in {time.time() - t0:.1f}s (balanced mean_cos={mean_cos:.4f})')

    # Quick recall check using noisy rows of W as realistic hidden states h
    # (in an LLM, hidden state h aligns with target token embedding + noise)
    test_toks = rng.choice(N, size=512, replace=False)
    # Realistic hidden states: linear comb of target row + 5 random rows + isotropic noise
    H = W[test_toks].copy()
    for _ in range(4):
        H += 0.35 * W[rng.choice(N, size=512, replace=False)]
    H += rng.normal(0, float(W.std()) * 0.5, size=H.shape).astype(np.float32)
    exact_top1 = np.empty(512, dtype=np.int32)
    # Compute exact argmax in chunks
    best_v = np.full(512, -1e30, dtype=np.float32)
    for i0 in range(0, N, 16384):
        i1 = min(N, i0 + 16384)
        sc = H @ W[i0:i1].T
        loc_i = sc.argmax(axis=1)
        loc_v = sc[np.arange(512), loc_i]
        m = loc_v > best_v
        best_v = np.where(m, loc_v, best_v)
        exact_top1 = np.where(m, i0 + loc_i, exact_top1)
    # Build inv_perm: vocab_id -> cluster_id
    tok_to_c = np.empty(N, dtype=np.int32)
    tok_to_c[perm] = np.repeat(np.arange(C, dtype=np.int32), B)
    true_c = tok_to_c[exact_top1]
    for label, cm in [('raw_mean', raw_cent), ('unit_mean', unit_cent)]:
        cs = H @ cm.T
        c_ord = np.argsort(-cs, axis=1)
        recs = []
        for P in (8, 16, 24, 32, 48, 64):
            hit = np.any(c_ord[:, :P] == true_c[:, None], axis=1).mean()
            recs.append(f'P={P}:{hit*100:.1f}%')
        log(f'  recall@1 ({label:9s}): ' + '  '.join(recs))

    # Pick whichever centroid type scored better at P=24
    hit_raw = np.any(np.argsort(-(H @ raw_cent.T), axis=1)[:, :24] == true_c[:, None], axis=1).mean()
    hit_unit = np.any(np.argsort(-(H @ unit_cent.T), axis=1)[:, :24] == true_c[:, None], axis=1).mean()
    chosen = raw_cent if hit_raw >= hit_unit else unit_cent
    log(f'  selected {"raw_mean" if hit_raw >= hit_unit else "unit_mean"} centroids')
    return perm, chosen.astype(np.float16)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model-dir', required=True, help='BCQ container directory')
    ap.add_argument('--clusters', type=int, default=512, help='Number of balanced clusters (default 512)')
    ap.add_argument('--full-iters', type=int, default=4, help='Full Lloyd iterations after mini-batch')
    a = ap.parse_args()

    meta_path = os.path.join(a.model_dir, 'bcq.json')
    head_path = os.path.join(a.model_dir, 'head.safetensors')
    meta = json.load(open(meta_path))
    lm_info = meta['tensors']['lm_head.weight']
    assert lm_info['codec'] == 'q8r', f'Expected q8r lm_head, got {lm_info["codec"]}'
    N, K = lm_info['shape']
    assert N % a.clusters == 0, f'V={N} not divisible by C={a.clusters}'
    B = N // a.clusters

    log(f'Opening {head_path} (lm_head {N}x{K}, C={a.clusters}, B={B})...')
    emb_key = meta['tensors']['embed_tokens.weight']['key']
    with safe_open(head_path, framework='numpy') as f:
        orig_blob = f.get_tensor(lm_info['key'])
        embed_u16 = f.get_tensor(emb_key)
        existing_perm = f.get_tensor('lm_head_perm') if 'lm_head_perm' in f.keys() else None

    codes_i8, scales_f16 = unpack_q8r_rows(orig_blob, N, K)
    if existing_perm is not None:
        log('  reversing existing lm_head_perm before re-clustering...')
        inv = np.empty(N, dtype=np.uint32)
        inv[existing_perm] = np.arange(N, dtype=np.uint32)
        codes_i8 = np.ascontiguousarray(codes_i8[inv])
        scales_f16 = np.ascontiguousarray(scales_f16[inv])

    log('Dequantizing q8r lm_head for spherical k-means...')
    W = dequant_q8r(codes_i8, scales_f16)
    perm, centroids_f16 = balanced_spherical_kmeans(W, C=a.clusters, full_iters=a.full_iters)
    del W

    log('Permuting q8r lm_head rows into cluster-contiguous order (zero re-quantization)...')
    new_codes = np.ascontiguousarray(codes_i8[perm])
    new_scales = np.ascontiguousarray(scales_f16[perm])
    new_blob, hi_off, sc_off = pack_q8r_rows(new_codes, new_scales)

    # Bit-exact verification!
    chk_codes, chk_scales = unpack_q8r_rows(new_blob, N, K)
    inv_perm = np.empty(N, dtype=np.uint32)
    inv_perm[perm] = np.arange(N, dtype=np.uint32)
    assert np.array_equal(chk_codes[inv_perm], codes_i8), 'Bit-exact check FAILED on codes_i8!'
    assert np.array_equal(chk_scales[inv_perm].view(np.uint16), scales_f16.view(np.uint16)), 'Bit-exact check FAILED on scales_f16!'
    log('  BIT-EXACT parity check PASSED (0 diffs across all 248,320 rows)!')

    tmp_path = head_path + '.tmp'
    log(f'Writing clustered {tmp_path}...')
    save_st_numpy({
        emb_key: embed_u16,
        lm_info['key']: new_blob,
        'lm_head_perm': perm,
        'fh_centroids': centroids_f16,
    }, tmp_path)
    os.replace(tmp_path, head_path)

    lm_info['hi_off_words'] = hi_off
    lm_info['sc_off_words'] = sc_off
    lm_info['nbytes'] = int(new_blob.nbytes)
    meta['flashhead'] = {
        'n_clusters': int(a.clusters),
        'cluster_size': int(B),
        'centroids_key': 'fh_centroids',
        'perm_key': 'lm_head_perm',
    }
    tmp_meta = meta_path + '.tmp'
    with open(tmp_meta, 'w') as f:
        json.dump(meta, f, indent=2)
    os.replace(tmp_meta, meta_path)
    log(f'DONE! FlashHead metadata added to {meta_path} '
        f'(centroids={centroids_f16.nbytes/1e6:.2f} MB, perm={perm.nbytes/1e6:.2f} MB).')


if __name__ == '__main__':
    main()
