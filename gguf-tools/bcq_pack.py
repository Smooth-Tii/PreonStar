#!/usr/bin/env python3
"""bcq-pack (P6): pack bcq_quant P4/P5 outputs into the BCQ v1 container format.

Container layout (<out>/):
  bcq.json                      version, model config, codebooks, tensor metadata, expert perms
  trunk.safetensors             all non-expert packed U8 blobs + unquantized F32/F16/I64 tensors
  experts_00..NN.safetensors    per layer: contiguous 64B-aligned U8 expert blob + expert_table U32[E, 8]
  head.safetensors              packed lm_head + BF16 embed_tokens (host mmap)
  ple_ngram.bin                 (optional, --pack-ple q4|q8) host-mmap'd quantized PLE n-gram table
  config.json, tokenizer*.json, chat_template.jinja

Bit-packing matches tests/bcq_bench/bcq_gemv.comp LAYOUT=1 (XCOAL) with packed f16 scales:
  codec_id: pv2=2 (2.125 bpw), pv25=3 (2.625), pv3=4 (3.125), nf4b=6 (4.125), q6r=7 (6.125), q8r=8 (8.125).
  pv25/pv3 hi planes: bit 4 of each pair index at hi_off (N*nl words), pv3 bit 5 right after (another N*nl).
  Norms: Qwen4MoeTextRMSNorm stored as (1.0 + w); Qwen4MoeTextRMSNormGated (linear_attn.norm) stays plain w.
  Experts: permuted hot -> cold per layer by P1 routing mass; mlp.gate.weight rows permuted to match.
"""
import argparse
import json
import os
import re
import shutil
import time

import numpy as np
try:
    import torch
except ImportError:  # the codec helpers (pack_matrix_xcoal, NF4) are NumPy-only; main() needs torch
    torch = None
from safetensors import safe_open
from safetensors.numpy import save_file as save_st_numpy

CODEC_ID = {'pv2': 2, 'pv25': 3, 'pv3': 4, 'nf4b': 6, 'q6r': 7, 'q8r': 8}
NF4 = np.array([-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
                0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0], dtype=np.float16)
PV = ('pv2', 'pv25', 'pv3')
PV_HI_BITS = {'pv25': 1, 'pv3': 2}
PFX = 'model.language_model.'

# Qwen4MoeTextRMSNorm (applies x * (1 + w)) vs Qwen4MoeTextRMSNormGated (linear_attn.norm: plain w)
PLAIN_NORM_SUFFIXES = ('linear_attn.norm.weight',)
PLUS1_NORM_PATTERN = re.compile(r'(hc_norm|q_norm|k_norm|q_layernorm|k_layernorm|ple\.norm_(key|query|conv))\.weight$')


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def wpl_of(codec):
    return 32 if codec in ('nf4b', 'q6r', 'q8r') else 64


def xcoal_k_map(K, codec):
    """Return k0[nl, 4, ppw], k1[nl, 4, ppw] indices into 0..K-1 matching bcq_gemv.comp LAYOUT=1 (XCOAL)."""
    W = wpl_of(codec)
    four = W == 32
    ppw = 4 if four else 8
    xpl = W // 8
    nl = K // W
    LPR = min(32, nl)
    xcoal = (K % (LPR * W) == 0)
    li = np.arange(nl, dtype=np.int64)[:, None, None]     # [nl, 1, 1]
    q = np.arange(4, dtype=np.int64)[None, :, None]       # [1, 4, 1]
    p = np.arange(ppw, dtype=np.int64)[None, None, :]     # [1, 1, ppw]
    if four:
        e = q
        sp = p
    else:
        e = 2 * q + (p // 4)
        sp = p % 4
    if xcoal:
        G = ((li // LPR) * xpl + e) * LPR + (li % LPR)
    else:
        G = li * xpl + e
    k0 = G * 8 + 2 * sp
    k1 = k0 + 1
    return k0, k1, (LPR if xcoal else 1)


def align_u32(arr_u32, align_words=16):
    """Pad a 1D uint32 array up to align_words (default 16 u32 = 64 bytes)."""
    rem = len(arr_u32) % align_words
    if rem:
        arr_u32 = np.concatenate([arr_u32, np.zeros(align_words - rem, dtype=np.uint32)])
    return arr_u32


def pack_matrix_xcoal(codes_u8, scales_f16, codec):
    """Pack one 2D matrix: codes_u8 [N, K or K/2], scales_f16 [N, ng].
    Returns (blob_u32 (64B aligned), hi_off_words, sc_off_words, lpr)."""
    N = codes_u8.shape[0]
    ng = scales_f16.shape[1]
    K = codes_u8.shape[1] * (2 if codec in PV else 1)
    assert scales_f16.shape == (N, max(1, (K + 127) // 128)), (codes_u8.shape, scales_f16.shape)

    # Scales: packed float16 -> uint16 -> uint32 words (padded to u32 boundary)
    sc_u16 = np.ascontiguousarray(scales_f16, dtype=np.float16).view(np.uint16).reshape(-1)
    if len(sc_u16) & 1:
        sc_u16 = np.concatenate([sc_u16, np.zeros(1, dtype=np.uint16)])
    sc_u32 = sc_u16.view(np.uint32)

    if codec == 'q8r':
        # Signed int8 [-127, 127] stored row-major as uint32 words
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

    if codec in PV:
        # Pair indices in [0..15], [0..31] or [0..63]; k0 is always even and k1 == k0 + 1
        pair_idx = k0 // 2                                    # [nl, 4, 8]
        c_ord = codes_u8[:, pair_idx].astype(np.uint32)       # [N, nl, 4, 8]
        lo4 = c_ord & 15
        shifts = (np.arange(8, dtype=np.uint32) * 4)[None, None, None, :]
        w_lo = np.bitwise_or.reduce(lo4 << shifts, axis=-1)   # [N, nl, 4]
        code_u32 = np.ascontiguousarray(w_lo, dtype=np.uint32).reshape(-1)
        hi_off = len(code_u32)
        if codec != 'pv2':
            q_s = (np.arange(4, dtype=np.uint32) * 8)[None, None, :, None]
            p_s = np.arange(8, dtype=np.uint32)[None, None, None, :]
            planes = []
            for bit in range(4, 4 + PV_HI_BITS[codec]):       # pv25: bit 4; pv3: bits 4, 5
                hb = ((c_ord >> bit) & 1) << (q_s + p_s)      # [N, nl, 4, 8]
                planes.append(np.bitwise_or.reduce(hb.reshape(N, nl, 32), axis=-1).astype(np.uint32).reshape(-1))
            hi_u32 = np.concatenate(planes)
            sc_off = hi_off + len(hi_u32)
            blob = align_u32(np.concatenate([code_u32, hi_u32, sc_u32]), 16)
        else:
            sc_off = hi_off
            blob = align_u32(np.concatenate([code_u32, sc_u32]), 16)
        return blob, int(hi_off), int(sc_off), int(lpr)

    if codec in ('nf4b', 'q6r'):
        c0 = codes_u8[:, k0].astype(np.uint32)                # [N, nl, 4, 4]
        c1 = codes_u8[:, k1].astype(np.uint32)                # [N, nl, 4, 4]
        s_lo = (np.arange(4, dtype=np.uint32) * 4)[None, None, None, :]
        w_lo = np.bitwise_or.reduce(((c0 & 15) << s_lo) | ((c1 & 15) << (16 + s_lo)), axis=-1)  # [N, nl, 4]
        code_u32 = np.ascontiguousarray(w_lo, dtype=np.uint32).reshape(-1)
        hi_off = len(code_u32)
        if codec == 'q6r':
            # High 2 bits packed into 2 u32 per load (uvec2): q=0,1 in word 0; q=2,3 in word 1
            h0 = (c0 >> 4) & 3                                # [N, nl, 4, 4]
            h1 = (c1 >> 4) & 3
            h_pair = np.zeros((N, nl, 2), dtype=np.uint32)
            for q in range(4):
                widx = q // 2
                qoff = (q % 2) * 8
                for p in range(4):
                    sh = qoff + 2 * p
                    h_pair[:, :, widx] |= (h0[:, :, q, p] << sh) | (h1[:, :, q, p] << (16 + sh))
            hi_u32 = np.ascontiguousarray(h_pair, dtype=np.uint32).reshape(-1)
            sc_off = hi_off + len(hi_u32)
            blob = align_u32(np.concatenate([code_u32, hi_u32, sc_u32]), 16)
        else:
            sc_off = hi_off
            blob = align_u32(np.concatenate([code_u32, sc_u32]), 16)
        return blob, int(hi_off), int(sc_off), int(lpr)

    raise ValueError(f'unknown codec: {codec}')


class SrcReader:
    def __init__(self, src):
        self.src = src
        self.wmap = json.load(open(f'{src}/model.safetensors.index.json'))['weight_map']
        self.files = {}

    def get_torch(self, name):
        f = self.wmap[name]
        if f not in self.files:
            self.files[f] = safe_open(f'{self.src}/{f}', 'pt', device='cpu')
        return self.files[f].get_tensor(name)

    def get_bf16_u16(self, name):
        t = self.get_torch(name)
        assert t.dtype == torch.bfloat16, (name, t.dtype)
        return t.view(torch.uint16).numpy()

    def get_f32(self, name):
        return self.get_torch(name).float().numpy()

    def get_i64(self, name):
        return self.get_torch(name).to(torch.int64).numpy()


def pack_ple_ngram(reader, out_path, mode):
    """Quantize the 128-shard BF16 PLE n-gram table [total_rows, 128] to Q4 or Q8 host-mmap binary."""
    shards = sorted((n for n in reader.wmap if 'ngram_embedding' in n and re.search(r'\.shard_\d+\.weight$', n)),
                    key=lambda n: int(re.search(r'shard_(\d+)', n).group(1)))
    if not shards:
        return None
    total_rows = 0
    dim = None
    t0 = time.time()
    with open(out_path, 'wb') as out:
        for i, name in enumerate(shards):
            W = reader.get_f32(name)  # [rows, 128]
            rows, D = W.shape
            dim = D
            total_rows += rows
            if mode == 'q8':
                amax = np.maximum(np.abs(W).max(axis=1, keepdims=True), 1e-12)
                sc = (amax / 127.0).astype(np.float16)
                q = np.clip(np.round(W / sc.astype(np.float32)), -127, 127).astype(np.int8)
                # Row record: [f16 scale (2B)] [int8 codes (D B)] -> 130 B/row (pad to 132B = 4B align)
                rec = np.zeros((rows, D + 4), dtype=np.uint8)
                rec[:, :2] = sc.view(np.uint8)
                rec[:, 4:4 + D] = q.view(np.uint8)
                out.write(rec.tobytes())
            elif mode == 'q4':
                amax = np.maximum(np.abs(W).max(axis=1, keepdims=True), 1e-12)
                sc = (amax / 7.0).astype(np.float16)
                q = (np.clip(np.round(W / sc.astype(np.float32)), -8, 7).astype(np.int16) + 8).astype(np.uint8)
                packed = (q[:, 0::2] & 15) | ((q[:, 1::2] & 15) << 4)
                # Row record: [f16 scale (2B)] [pad (2B)] [u4x2 codes (D/2 B)] -> 68 B/row
                rec = np.zeros((rows, 4 + D // 2), dtype=np.uint8)
                rec[:, :2] = sc.view(np.uint8)
                rec[:, 4:] = packed
                out.write(rec.tobytes())
            else:
                raise ValueError(mode)
            if (i + 1) % 32 == 0 or i + 1 == len(shards):
                log(f'  ple_ngram ({mode}): shard {i + 1}/{len(shards)} ({time.time() - t0:.0f}s)')
    rec_bytes = (4 + dim) if mode == 'q8' else (4 + dim // 2)
    return {'file': os.path.basename(out_path), 'codec': mode, 'rows': total_rows, 'dim': dim,
            'row_bytes': rec_bytes, 'size_bytes': total_rows * rec_bytes}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', required=True, help='HF BF16 checkpoint directory')
    ap.add_argument('--qdir', required=True, help='P4/P5 output directory (layer00..39.pt + head.pt)')
    ap.add_argument('--stats', required=True, help='P1 stats directory (layer00..39.pt for hot->cold expert perm)')
    ap.add_argument('--out', required=True, help='Output BCQ container directory')
    ap.add_argument('--pack-ple', choices=('skip', 'q4', 'q8'), default='skip',
                    help='Optionally pack the 38 GiB BF16 PLE n-gram table to ple_ngram.bin')
    ap.add_argument('--layers', type=int, default=None, help='Pack only first N layers (for quick smoke tests)')
    a = ap.parse_args()

    t_start = time.time()
    os.makedirs(a.out, exist_ok=True)
    reader = SrcReader(a.src)
    cfg = json.load(open(f'{a.src}/config.json'))
    tcfg = cfg.get('text_config', cfg)
    n_layers = a.layers if a.layers is not None else tcfg['num_hidden_layers']
    E = tcfg['num_experts']

    trunk_tensors = {}
    tensor_meta = {}
    codebooks = {'nf4': NF4.astype(float).tolist()}
    sign_keys = {}
    layers_meta = []
    bytes_trunk = 0
    bytes_experts = 0

    def ensure_signs(seed, K):
        if seed is None:
            return None
        sk = f'signs__{seed}__{K}'
        if sk not in sign_keys:
            g = torch.Generator().manual_seed(int(seed))
            bits = torch.randint(0, 2, (K,), generator=g).numpy().astype(np.uint32)  # 1 -> +1, 0 -> -1
            words = np.bitwise_or.reduce(
                bits.reshape(K // 32, 32) << np.arange(32, dtype=np.uint32)[None, :], axis=1).astype(np.uint32)
            trunk_tensors[sk] = words
            sign_keys[sk] = [int(seed), int(K)]
        return sk

    def add_quant_trunk(full_name, pk, row_perm=None):
        nonlocal bytes_trunk
        m = pk['meta']
        codec = m['codec']
        codes = pk['codes'][0].numpy()
        scales = pk['scales'][0].numpy().astype(np.float16)
        if row_perm is not None:
            codes = codes[row_perm]
            scales = scales[row_perm]
        blob_u32, hi_off, sc_off, lpr = pack_matrix_xcoal(codes, scales, codec)
        blob_u8 = blob_u32.view(np.uint8)
        st_key = full_name.replace('.', '__')
        trunk_tensors[st_key] = blob_u8
        bytes_trunk += len(blob_u8)
        sk = ensure_signs(m['seed'], int(m['shape'][-1])) if m['rotate'] else None
        info = {
            'file': 'trunk.safetensors', 'key': st_key, 'codec': codec, 'codec_id': CODEC_ID[codec],
            'rotate': bool(m['rotate']), 'seed': m['seed'], 'signs_key': sk,
            'shape': [int(codes.shape[0]), int(m['shape'][-1])],
            'hi_off_words': hi_off, 'sc_off_words': sc_off, 'lpr': lpr, 'nbytes': int(len(blob_u8)),
        }
        if 'levels' in pk:
            info['levels'] = pk['levels'].float().numpy().astype(np.float16).astype(float).tolist()
        tensor_meta[full_name] = info

    # ---- Top-level hyper_connection_mixer (tiny: 4.2M params, keep F16 + 1+w norm) ----
    for sub in ('hc_norm.weight', 'input_mix_weight_down.weight', 'input_mix_weight_up.weight'):
        hf_name = f'{PFX}hyper_connection_mixer.{sub}'
        arr = reader.get_f32(hf_name)
        plus1 = bool(PLUS1_NORM_PATTERN.search(sub))
        if plus1:
            arr = (arr + 1.0).astype(np.float32)
            dtype_str = 'F32'
        else:
            arr = arr.astype(np.float16)
            dtype_str = 'F16'
        st_key = f'hyper_connection_mixer.{sub}'.replace('.', '__')
        trunk_tensors[st_key] = arr
        bytes_trunk += arr.nbytes
        tensor_meta[f'hyper_connection_mixer.{sub}'] = {
            'file': 'trunk.safetensors', 'key': st_key, 'codec': 'raw', 'dtype': dtype_str,
            'shape': list(arr.shape), 'norm_plus1': plus1, 'nbytes': int(arr.nbytes),
        }

    # ---- Per-layer packing ----
    for L in range(n_layers):
        t0 = time.time()
        pk = torch.load(f'{a.qdir}/layer{L:02d}.pt', map_location='cpu')
        st = torch.load(f'{a.stats}/layer{L:02d}.pt', map_location='cpu')
        # Hot -> cold expert permutation by P1 routing mass (descending)
        perm = torch.argsort(st['mass'], descending=True, stable=True).numpy().astype(np.int64)
        inv_perm = np.argsort(perm)

        # Save codebooks (verify consistency or record per-layer)
        layer_cbs = {}
        for k, v in pk.items():
            if k.startswith('cb_') and v is not None:
                cb_f16 = v.detach().cpu().numpy().astype(np.float16)
                layer_cbs[k] = cb_f16
                if k not in codebooks:
                    codebooks[k] = cb_f16.astype(float).tolist()
                elif not np.array_equal(np.array(codebooks[k], dtype=np.float16), cb_f16):
                    # Polish may tune codebooks per layer: store per-layer override!
                    layer_cbs[k + '_override'] = cb_f16.astype(float).tolist()

        # 1. Quantized trunk tensors of layer L
        for name, v in pk.items():
            if name.startswith(('cb_', 'experts.')) or name == 'norms':
                continue
            rperm = perm if name == 'mlp.gate.weight' else None
            add_quant_trunk(f'layers.{L}.{name}', v, row_perm=rperm)

        # 2. Unquantized 1D norms, conv1d, A_log, dt_bias, PLE buffers from HF (or P5 tuned norms)
        tuned_norms = pk.get('norms', {})
        lpfx = f'{PFX}layers.{L}.'
        for hf_name in sorted(reader.wmap):
            if not hf_name.startswith(lpfx):
                continue
            sub = hf_name[len(lpfx):]
            if 'ngram_embedding' in sub or 'experts.' in sub or sub in pk:
                continue
            st_key = f'layers.{L}.{sub}'.replace('.', '__')
            t_raw = reader.get_torch(hf_name)
            if t_raw.dtype in (torch.int64, torch.int32):
                arr = t_raw.to(torch.int64).numpy()
                dtype_str = 'I64'
                plus1 = False
            else:
                arr = tuned_norms[sub].float().numpy() if sub in tuned_norms else t_raw.float().numpy()
                plus1 = bool(PLUS1_NORM_PATTERN.search(sub)) and not sub.endswith(PLAIN_NORM_SUFFIXES)
                if plus1:
                    arr = (arr + 1.0).astype(np.float32)
                else:
                    arr = arr.astype(np.float32)
                dtype_str = 'F32'
            trunk_tensors[st_key] = arr
            bytes_trunk += arr.nbytes
            tensor_meta[f'layers.{L}.{sub}'] = {
                'file': 'trunk.safetensors', 'key': st_key, 'codec': 'raw', 'dtype': dtype_str,
                'shape': list(arr.shape), 'norm_plus1': plus1, 'nbytes': int(arr.nbytes),
            }

        # 3. Experts: assemble by original expert id, then pack in hot -> cold order (new_e = 0..E-1)
        by_exp = {'gate_up': {}, 'down': {}}
        exp_rot = {}
        exp_seed = {}
        exp_levels = {}
        for k, v in pk.items():
            if not k.startswith('experts.'):
                continue
            _, proj, codec, _ = k.split('.')
            m = v['meta']
            exp_rot[proj] = bool(m['rotate'])
            exp_seed[proj] = m['seed']
            codes = v['codes'].numpy()
            scales = v['scales'].numpy().astype(np.float16)
            lv = v.get('levels')
            if lv is not None:
                exp_levels[f'{proj}.{codec}'] = lv.float().numpy().astype(np.float16).astype(float).tolist()
            for r, orig_e in enumerate(v['experts']):
                by_exp[proj][int(orig_e)] = (codec, codes[r], scales[r])
        assert len(by_exp['gate_up']) == E and len(by_exp['down']) == E, (L, len(by_exp['gate_up']), len(by_exp['down']))

        blobs = []
        cur_words = 0
        # expert_table[new_e] = [gu_cid, gu_base_w, gu_hi_w, gu_sc_w, dn_cid, dn_base_w, dn_hi_w, dn_sc_w]
        etable = np.zeros((E, 8), dtype=np.uint32)
        gu_codecs, dn_codecs = [], []
        gu_lpr = dn_lpr = 0
        for new_e in range(E):
            orig_e = int(perm[new_e])
            # gate_up
            c_gu, codes_gu, sc_gu = by_exp['gate_up'][orig_e]
            b_gu, hi_gu, sc_off_gu, lpr_g = pack_matrix_xcoal(codes_gu, sc_gu, c_gu)
            etable[new_e, 0] = CODEC_ID[c_gu]
            etable[new_e, 1] = cur_words
            etable[new_e, 2] = hi_gu
            etable[new_e, 3] = sc_off_gu
            blobs.append(b_gu)
            cur_words += len(b_gu)
            gu_codecs.append(c_gu)
            gu_lpr = lpr_g
            # down
            c_dn, codes_dn, sc_dn = by_exp['down'][orig_e]
            b_dn, hi_dn, sc_off_dn, lpr_d = pack_matrix_xcoal(codes_dn, sc_dn, c_dn)
            etable[new_e, 4] = CODEC_ID[c_dn]
            etable[new_e, 5] = cur_words
            etable[new_e, 6] = hi_dn
            etable[new_e, 7] = sc_off_dn
            blobs.append(b_dn)
            cur_words += len(b_dn)
            dn_codecs.append(c_dn)
            dn_lpr = lpr_d

        layer_blob_u8 = np.concatenate(blobs).view(np.uint8)
        efn = f'experts_{L:02d}.safetensors'
        save_st_numpy({'blob': layer_blob_u8, 'expert_table': etable}, f'{a.out}/{efn}')
        bytes_experts += layer_blob_u8.nbytes + etable.nbytes
        gu_sk = ensure_signs(exp_seed['gate_up'], tcfg['hidden_size']) if exp_rot['gate_up'] else None
        dn_sk = ensure_signs(exp_seed['down'], tcfg['moe_intermediate_size']) if exp_rot['down'] else None
        lmeta = {
            'layer': L,
            'layer_type': tcfg['layer_types'][L],
            'experts_file': efn,
            'expert_perm': perm.tolist(),
            'gate_up': {'rotate': exp_rot['gate_up'], 'seed': exp_seed['gate_up'], 'signs_key': gu_sk,
                        'shape': [2 * tcfg['moe_intermediate_size'], tcfg['hidden_size']], 'codecs': gu_codecs},
            'down': {'rotate': exp_rot['down'], 'seed': exp_seed['down'], 'signs_key': dn_sk,
                     'shape': [tcfg['hidden_size'], tcfg['moe_intermediate_size']], 'codecs': dn_codecs},
            'blob_bytes': int(layer_blob_u8.nbytes),
        }
        cb_ov = {k[:-9]: v for k, v in layer_cbs.items() if k.endswith('_override')}
        if cb_ov:
            lmeta['codebook_overrides'] = cb_ov
        if exp_levels:
            lmeta['nf4_levels'] = exp_levels
        layers_meta.append(lmeta)
        if L % 5 == 0 or L == n_layers - 1:
            log(f'P6 pack layer {L:02d}/{n_layers}: {layer_blob_u8.nbytes / 2**20:.1f} MiB ({time.time() - t0:.1f}s)')

    # ---- Save trunk.safetensors ----
    save_st_numpy(trunk_tensors, f'{a.out}/trunk.safetensors')
    log(f'P6 trunk.safetensors: {bytes_trunk / 2**30:.3f} GiB ({len(trunk_tensors)} tensors)')

    # ---- Save head.safetensors (lm_head q8r + embed_tokens BF16 host mmap) ----
    head_pk = torch.load(f'{a.qdir}/head.pt', map_location='cpu')['lm_head']
    hm = head_pk['meta']
    h_blob, h_hi, h_sc, h_lpr = pack_matrix_xcoal(
        head_pk['codes'][0].numpy(), head_pk['scales'][0].numpy().astype(np.float16), hm['codec'])
    h_blob_u8 = h_blob.view(np.uint8)
    emb_u16 = reader.get_bf16_u16(f'{PFX}embed_tokens.weight')
    save_st_numpy({'lm_head': h_blob_u8, 'embed_tokens_bf16': emb_u16}, f'{a.out}/head.safetensors')
    tensor_meta['lm_head.weight'] = {
        'file': 'head.safetensors', 'key': 'lm_head', 'codec': hm['codec'], 'codec_id': CODEC_ID[hm['codec']],
        'rotate': bool(hm['rotate']), 'seed': hm['seed'], 'shape': [int(hm['shape'][1]), int(hm['shape'][2])],
        'hi_off_words': h_hi, 'sc_off_words': h_sc, 'lpr': h_lpr, 'nbytes': int(len(h_blob_u8)),
    }
    tensor_meta['embed_tokens.weight'] = {
        'file': 'head.safetensors', 'key': 'embed_tokens_bf16', 'codec': 'bf16_u16',
        'shape': list(emb_u16.shape), 'host_only': True, 'nbytes': int(emb_u16.nbytes),
    }
    log(f'P6 head.safetensors: lm_head {len(h_blob_u8) / 2**20:.1f} MiB (q8r), embed_tokens {emb_u16.nbytes / 2**20:.1f} MiB (bf16 host)')

    # ---- Optional PLE n-gram table ----
    ple_info = None
    if a.pack_ple != 'skip':
        ple_info = pack_ple_ngram(reader, f'{a.out}/ple_ngram.bin', a.pack_ple)
        log(f'P6 ple_ngram.bin ({a.pack_ple}): {ple_info["size_bytes"] / 2**30:.2f} GiB')

    # ---- Copy tokenizer & config files ----
    for fn in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'generation_config.json'):
        sp = f'{a.src}/{fn}'
        if os.path.exists(sp):
            shutil.copy2(sp, f'{a.out}/{fn}')

    # ---- Write bcq.json ----
    res_bytes = bytes_trunk + bytes_experts + len(h_blob_u8)
    manifest = {
        'format_version': 1,
        'arch': cfg.get('model_type', 'qwen4_moe'),
        'layout': 'XCOAL',
        'scale_group_size': 128,
        'rot_block_size': 32,
        'codec_ids': CODEC_ID,
        'n_layers': n_layers,
        'text_config': tcfg,
        'codebooks': codebooks,
        'budget_bytes': {
            'trunk': int(bytes_trunk),
            'experts': int(bytes_experts),
            'lm_head': int(len(h_blob_u8)),
            'resident_total': int(res_bytes),
            'embed_tokens_host': int(emb_u16.nbytes),
        },
        'ple_ngram': ple_info,
        'tensors': tensor_meta,
        'layers': layers_meta,
    }
    json.dump(manifest, open(f'{a.out}/bcq.json', 'w'), indent=1)
    log(f'P6 DONE in {time.time() - t_start:.1f}s: resident total = {res_bytes / 2**30:.3f} GiB '
        f'(trunk {bytes_trunk / 2**30:.3f} + experts {bytes_experts / 2**30:.3f} + head {len(h_blob_u8) / 2**30:.3f})')


if __name__ == '__main__':
    main()
