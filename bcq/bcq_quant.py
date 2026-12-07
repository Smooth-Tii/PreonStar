#!/usr/bin/env python3
"""bcq-quant: layer-major BCQ quantizer for HF MoE checkpoints (built for an RTX 3080 10 GB + 32 GB RAM).

One BF16 decoder layer lives on the GPU at a time; the residual streams of every calibration / eval
sequence live in RAM and are checkpointed after each layer, so a driver freeze costs one layer.

  corpus  build calib (128K-256K tok, mixed domains) and held-out eval token sets
  stats   P1: teacher pass -> ref_top64 (eval) + per-layer routing mass / E[x^2] / importance (calib)
  sense   P2: per tensor class, RTN only that class to its low codec, KLD on an eval subset -> recipe
  alloc   P3: knapsack over experts from P1 importance and the P0.3 codec error ratios
  gptq    P4: sequential GPTQ (student inputs), packed codes per layer, KLD vs ref_top64 at the end
  polish  P5: blockwise scale/codebook/norm tuning against the teacher streams, then KLD

Everything model-specific sits in RECIPE (name patterns -> codec, rotation) and in the HF modeling code.
"""
import argparse
import json
import math
import os
import re
import sys
import time
import zlib

import numpy as np
import torch
import torch.utils.checkpoint
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bcq_codecs as C  # noqa: E402

PFX = 'model.language_model.'
# P0.3 relative weighted error per codec (rotated gate_up / unrotated down), used by alloc
RATIO = {'gate_up': {'pv2': 0.104, 'pv25': 0.054, 'nf4b': 0.0078},
         'down': {'pv2': 0.098, 'pv25': 0.051, 'nf4b': 0.0068}}

# tensor name (inside a layer) -> (codec, rotate). First match wins. Experts come from allocation.json.
RECIPE = [
    (r'mlp\.experts\.gate_up_proj$', 'alloc', True),
    (r'mlp\.experts\.down_proj$', 'alloc', False),
    (r'mlp\.shared_expert\.(gate|up)_proj\.weight$', 'nf4b', True),
    (r'mlp\.shared_expert\.down_proj\.weight$', 'nf4b', False),
    (r'self_attn\.(q|k|v|o)_proj\.weight$', 'nf4b', True),
    (r'linear_attn\.(in_proj_qkv|in_proj_z|out_proj)\.weight$', 'nf4b', True),
    (r'(mlp\.gate\.weight|shared_expert_gate|in_proj_a|in_proj_b|hyper_connection|indexer|ple\.(key|value)_proj)', 'q8r', False),
]
CLASSES = {  # P2 sensitivity classes: pattern, low codec to try
    'none': (r'^$', 'nf4b'),   # control: nothing quantized, KLD must be ~0
    'experts_gate_up': (r'mlp\.experts\.gate_up_proj$', 'pv2'),
    'experts_down': (r'mlp\.experts\.down_proj$', 'pv2'),
    'attn': (r'self_attn\.(q|k|v|o)_proj\.weight$', 'nf4b'),
    'gdn': (r'linear_attn\.(in_proj_qkv|in_proj_z|out_proj)\.weight$', 'nf4b'),
    'shared_expert': (r'mlp\.shared_expert\.(gate|up|down)_proj\.weight$', 'nf4b'),
    'router': (r'mlp\.gate\.weight$', 'nf4b'),
    'hc': (r'hyper_connection\..*weight$', 'nf4b'),
}


# Compute and stream dtype. bf16 compute is noisy here: batch composition alone moves each layer's output
# ~1% and the 40-layer result by KLD 0.06 (P2 control), so the teacher and every student run in fp32.
DT = getattr(torch, os.environ.get('BCQ_DTYPE', 'float32'))
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def recipe_of(name, recipe=RECIPE):
    for pat, codec, rotate in recipe:
        if re.search(pat, name):
            return codec, rotate
    return None, False


def layer_seed(L, K):
    return zlib.crc32(f'bcq-{L}-{K}'.encode())


# ======================================================================================
# model: HF modules on the meta device, one layer materialized at a time
# ======================================================================================

class MmapEmbedding(nn.Module):
    """Embedding lookup from a list of row shards kept on disk (page cache), output bf16 on the ids' device."""

    def __init__(self, parts):
        super().__init__()
        self.parts = parts
        self.starts = np.cumsum([0] + [p.shape[0] for p in parts])
        self.register_buffer('weight', torch.empty(int(self.starts[-1]), parts[0].shape[1], device='meta'), persistent=False)

    def forward(self, ids):
        flat = ids.reshape(-1).cpu().numpy()
        out = np.empty((flat.size, self.parts[0].shape[1]), np.uint16)
        sh = np.searchsorted(self.starts, flat, side='right') - 1
        for s in np.unique(sh):
            m = sh == s
            r = flat[m] - self.starts[s]
            o = np.argsort(r)
            rows = np.empty((len(r), out.shape[1]), np.uint16)
            rows[o] = self.parts[s][r[o]]
            out[m] = rows
        t = torch.from_numpy(out.view(np.int16)).view(torch.bfloat16)
        return t.reshape(*ids.shape, -1).to(ids.device).to(DT)


class LM:
    def __init__(self, src, dev='cuda'):
        from accelerate import init_empty_weights
        from safetensors import safe_open
        from transformers import AutoConfig
        from transformers.models.qwen4_moe import modeling_qwen4_moe as M
        self.M, self.safe_open = M, safe_open
        self.src, self.dev = src, dev
        cfg = AutoConfig.from_pretrained(src)
        self.cfg = getattr(cfg, 'text_config', cfg)
        self.cfg._attn_implementation = os.environ.get('BCQ_ATTN', 'sdpa')
        torch.set_default_dtype(torch.bfloat16)
        with init_empty_weights(include_buffers=False):
            self.model = M.Qwen4MoeTextModel(self.cfg)
        torch.set_default_dtype(torch.float32)
        self.map = json.load(open(f'{src}/model.safetensors.index.json'))['weight_map']
        self.files = {}
        self.n_layers = self.cfg.num_hidden_layers
        self.eos = self.cfg.eos_token_id if isinstance(self.cfg.eos_token_id, int) else self.cfg.eos_token_id[0]
        # small resident pieces
        self.embed = self.get(PFX + 'embed_tokens.weight', 'cpu')
        self.model.rotary_emb.to(dev)
        self._load_module(self.model.hyper_connection_mixer, PFX + 'hyper_connection_mixer.')
        self.lm_head = None

    def get(self, name, device):
        f = self.map[name]
        if f not in self.files:
            self.files[f] = self.safe_open(f'{self.src}/{f}', 'pt', device='cpu')
        return self.files[f].get_tensor(name).to(device)

    def mmap(self, name):
        """numpy memmap (uint16 = bf16 bits) of one tensor in its safetensors file."""
        path = f'{self.src}/{self.map[name]}'
        with open(path, 'rb') as f:
            n = int.from_bytes(f.read(8), 'little')
            h = json.loads(f.read(n))[name]
        assert h['dtype'] == 'BF16'
        o0, o1 = h['data_offsets']
        return np.memmap(path, np.uint16, 'r', 8 + n + o0, tuple(h['shape']))

    def shape(self, name):
        f = self.map[name]
        if f not in self.files:
            self.files[f] = self.safe_open(f'{self.src}/{f}', 'pt', device='cpu')
        return self.files[f].get_slice(name).get_shape()

    def _load_module(self, mod, prefix, overrides=None):
        names = [k for k in self.map if k.startswith(prefix)]
        shards = sorted((n for n in names if re.search(r'\.shard_\d+\.weight$', n)),
                        key=lambda n: int(re.search(r'shard_(\d+)', n).group(1)))
        if shards:  # sharded lookup table (PLE n-gram, 38 GiB BF16): serve rows from mmap'd shard files
            mname = shards[0][len(prefix):].rsplit('.shard_', 1)[0]
            parent, _, attr = mname.rpartition('.')
            pm = mod.get_submodule(parent)
            setattr(pm, attr, MmapEmbedding([self.mmap(n) for n in shards]))
            names = [n for n in names if n not in shards]
        for n in names:
            sub = n[len(prefix):]
            mname, _, pname = sub.rpartition('.')
            m = mod.get_submodule(mname) if mname else mod
            if pname in m._buffers:
                m._buffers[pname] = self.get(n, self.dev)
                continue

            dev = 'cpu' if 'ngram_embedding' in sub else self.dev
            # cast on the CPU: a bf16 + fp32 pair of a 1 GiB expert tensor does not fit the 10 GB card
            t = overrides[sub] if overrides is not None and sub in overrides else self.get(n, 'cpu')
            t = t.to(dev, DT) if t.is_floating_point() else t.to(dev)
            m._parameters[pname] = nn.Parameter(t, requires_grad=False)
        for m in mod.modules():
            for b, v in list(m._buffers.items()):
                if v is not None and v.device.type != 'meta':
                    m._buffers[b] = v.to(self.dev)
        left = [n for n, p in mod.named_parameters() if p.device.type == 'meta']
        assert not left, f'parameters missing from the checkpoint: {left[:5]}'

    def load_layer(self, i, overrides=None):
        layer = self.model.layers[i]
        self._load_module(layer, f'{PFX}layers.{i}.', overrides)
        return layer

    def unload_layer(self, i):
        for m in self.model.layers[i].modules():
            for p, v in list(m._parameters.items()):
                if v is not None:
                    m._parameters[p] = nn.Parameter(torch.empty(v.shape, dtype=v.dtype, device='meta'), requires_grad=False)
        torch.cuda.empty_cache()

    def head(self):
        if self.lm_head is None:
            self.lm_head = self.get('lm_head.weight', self.dev).to(DT)
        return self.lm_head

    # ---- streams ----
    def embed_ids(self, ids):
        e = F.embedding(ids, self.embed).to(self.dev).to(DT)
        return e.repeat(1, 1, self.cfg.hc_count)

    def run_layer(self, layer, h, ids):
        """h [B, L, hc*H] on GPU, ids [B, L] on GPU -> next h."""
        M = self.M
        B, L, _ = h.shape
        dummy = torch.empty(B, L, self.cfg.hidden_size, device=self.dev, dtype=DT)
        pos = torch.arange(L, device=self.dev).view(1, 1, -1).expand(3, B, -1)
        pe = self.model.rotary_emb(dummy, pos)
        mask_idx = M.create_compression_mask(config=self.cfg, inputs_embeds=dummy, attention_mask=None, cache=None)
        conv_mask = M.create_recurrent_attention_mask(config=self.cfg, inputs_embeds=dummy, attention_mask=None, cache=None)
        ple_ids = ids if conv_mask is None else torch.where(conv_mask.bool(), ids, self.eos)
        return layer(h, position_embeddings=pe, attention_mask=mask_idx, conv_mask=conv_mask, cache=None, ple_input_ids=ple_ids)

    def logits(self, h, head=None):
        x = self.model.hyper_connection_mixer(h)
        return F.linear(x, self.head() if head is None else head).float()


# ======================================================================================
# experts forward with a per-expert callback (stats / Hessians); same math as HF eager
# ======================================================================================

def patch_experts(layer, cb):
    ex = layer.mlp.experts

    def fwd(hidden, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden)
        flat = top_k_index.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=ex.num_experts).tolist()
        tok_all = order // top_k_index.shape[1]
        kpos_all = order % top_k_index.shape[1]
        start = 0
        for e, n in enumerate(counts):
            if n == 0:
                continue
            tok, kp = tok_all[start:start + n], kpos_all[start:start + n]
            start += n
            x = hidden[tok]
            g, u = F.linear(x, ex.gate_up_proj[e]).chunk(2, dim=-1)
            a = ex.act_fn(g) * u
            w = top_k_weights[tok, kp]
            out.index_add_(0, tok, (F.linear(a, ex.down_proj[e]) * w[:, None]).to(out.dtype))
            if cb is not None:
                cb(e, x, a, w)
        return out

    ex.forward = fwd
    return lambda: ex.__dict__.pop('forward', None)


def linear_hooks(layer, fn, select=lambda name: True):
    hs = []
    for name, m in layer.named_modules():
        if isinstance(m, nn.Linear) and select(name + '.weight'):
            hs.append(m.register_forward_pre_hook(lambda mod, inp, name=name: fn(name + '.weight', inp[0])))
    return lambda: [h.remove() for h in hs]


# ======================================================================================
# corpus
# ======================================================================================

def cmd_corpus(a):
    from transformers import AutoTokenizer
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq
    tok = AutoTokenizer.from_pretrained(os.path.join(a.src, 'tokenizer-compat'))  # same BPE vocab, no remote code
    eos = tok.convert_tokens_to_ids('<|endoftext|>')
    api = HfApi()
    rng = np.random.default_rng(0)

    def parquet(repo, prefix, col, n=4000):
        files = sorted(f for f in api.list_repo_files(repo, repo_type='dataset') if f.startswith(prefix) and f.endswith('.parquet'))
        p = hf_hub_download(repo, files[0], repo_type='dataset', cache_dir=a.cache)
        t = pq.read_table(p, columns=[c for c in col] if isinstance(col, list) else [col])
        return t.slice(0, n).to_pylist()

    domains = {}
    txt = open(a.chat, encoding='utf-8', errors='replace').read()
    domains['chat_agent'] = [d.split('=====\n', 1)[-1] for d in txt.split('===== P36_IMATRIX_PROMPT')[1:]]
    code = []
    for path in a.code:
        code += [d for d in open(path, encoding='utf-8', errors='replace').read().split('\n===== FILE ') if len(d) > 400]
    domains['code'] = code
    domains['docs_local'] = [d for d in open(a.docs, encoding='utf-8', errors='replace').read().split('\n===== FILE ') if len(d) > 400]
    rows = parquet('open-r1/OpenR1-Math-220k', 'data/', ['problem', 'generations', 'solution'], 3000)
    reas = []
    for r in rows:
        gen = (r.get('generations') or [None])[0] or r.get('solution') or ''
        if '<think>' not in gen:
            gen = f'<think>\n{r.get("solution", "")}\n</think>\n\n{gen}'
        reas.append(f'<|im_start|>user\n{r["problem"]}<|im_end|>\n<|im_start|>assistant\n{gen}<|im_end|>\n')
    domains['reasoning'] = reas
    multi = []
    for lang in ('pt', 'es', 'zh', 'de', 'ja', 'fr'):
        multi += [r['text'] for r in parquet('wikimedia/wikipedia', f'20231101.{lang}/', 'text', 400) if len(r['text']) > 1500]
    domains['multilingual'] = multi
    domains['wiki_en'] = [r['text'] for r in parquet('wikimedia/wikipedia', '20231101.en/', 'text', 3000) if len(r['text']) > 2000]

    quota_c = dict(chat_agent=18, code=14, reasoning=10, multilingual=10, wiki_en=6, docs_local=6)
    quota_e = dict(chat_agent=8, code=7, reasoning=5, multilingual=5, wiki_en=4, docs_local=3)
    scale = a.calib_rows / sum(quota_c.values())

    def pack(docs, n_rows, L):
        out, cur = [], []
        for d in docs:
            cur += tok(d, add_special_tokens=False)['input_ids'] + [eos]
            while len(cur) >= L:
                out.append(cur[:L])
                cur = cur[L:]
                if len(out) == n_rows:
                    return out
        raise SystemExit(f'not enough text for {n_rows} rows of {L}')

    calib, evals, meta = [], [], {'calib': [], 'eval': []}
    for d, docs in domains.items():
        docs = list(docs)
        rng.shuffle(docs)
        half = len(docs) // 2  # first half calib, second half eval: disjoint documents
        nc = max(1, round(quota_c[d] * scale))
        calib += pack(docs[:half], nc, a.calib_len)
        evals += pack(docs[half:], quota_e[d], a.eval_len)
        meta['calib'] += [d] * nc
        meta['eval'] += [d] * quota_e[d]
        log(f'{d}: {len(docs)} docs -> calib {nc} x {a.calib_len}, eval {quota_e[d]} x {a.eval_len}')
    os.makedirs(a.out, exist_ok=True)
    torch.save({'calib': torch.tensor(calib), 'eval': torch.tensor(evals), 'meta': meta}, f'{a.out}/corpus.pt')
    log(f'corpus: calib {len(calib)} x {a.calib_len} = {len(calib) * a.calib_len} tok, eval {len(evals)} x {a.eval_len}')


# ======================================================================================
# layer-major driver with checkpoints
# ======================================================================================

class Streams:
    """Residual streams for named sets, in RAM (bf16), checkpointed per layer."""

    def __init__(self, ckdir, lm, ids, names):
        self.ckdir, self.lm, self.ids = ckdir, lm, ids
        os.makedirs(ckdir, exist_ok=True)
        st = f'{ckdir}/streams.pt'
        if os.path.exists(st):
            d = torch.load(st)
            self.h, self.next = d['h'], d['next']
            log(f'resume from layer {self.next}')
        else:
            self.h = {n: [lm.embed_ids(ids[s][b:b + 1]).cpu() for b in range(len(ids[s]))] for n, s in names.items()}
            self.next = 0

    def save(self, next_layer):
        self.next = next_layer
        tmp = f'{self.ckdir}/streams.tmp'
        torch.save({'h': self.h, 'next': next_layer}, tmp)
        os.replace(tmp, f'{self.ckdir}/streams.pt')


def batches(lst, bs):
    for b in range(0, len(lst), bs):
        yield b, torch.cat(lst[b:b + bs], 0)


def advance(lm, layer, streams, name, ids, bs, keep=True):
    """Run one layer over a whole set; replace the stream if keep."""
    out = []
    for b, h in batches(streams.h[name], bs):
        y = lm.run_layer(layer, h.to(lm.dev), ids[b:b + h.shape[0]].to(lm.dev))
        out += list(y.cpu().split(1, 0))
    if keep:
        streams.h[name] = out
    return out


def kld_top64(logits, ref_lp, ref_id):
    """KL(teacher || student) over the teacher's top-64 plus one tail bucket. logits [N,V] f32."""
    ls = torch.log_softmax(logits, -1)
    q = ls.gather(-1, ref_id).exp()
    p = ref_lp.exp()
    pt, qt = (1 - p.sum(-1)).clamp_min(1e-10), (1 - q.sum(-1)).clamp_min(1e-10)
    kl = (p * (ref_lp - ls.gather(-1, ref_id))).sum(-1) + pt * (pt.log() - qt.log())
    top1 = (logits.argmax(-1) == ref_id[:, 0]).float()
    return kl, top1


def q8_head(lm):
    """lm_head -> q8r on the CPU (fp32 head + temporaries do not fit the 10 GB card); dequantized head on GPU."""
    lm.lm_head = None
    torch.cuda.empty_cache()
    Q, pk = quant_tensor(lm.get('lm_head.weight', 'cpu').to(DT)[None], 'q8r', False, -1)
    return Q.to(lm.dev), pk


def final_eval(lm, streams, ids_eval, ref, head=None, bs=4):
    kls, t1s = [], []
    for b, h in batches(streams.h['eval'], bs):
        for i in range(h.shape[0]):
            lg = lm.logits(h[i:i + 1].to(lm.dev), head)[0]
            r = b + i
            kl, t1 = kld_top64(lg, ref['lp'][r].to(lm.dev).float(), ref['id'][r].to(lm.dev).long())
            kls.append(kl.cpu())
            t1s.append(t1.cpu())
    kl, t1 = torch.stack(kls), torch.stack(t1s)
    return {'kld_mean': kl.mean().item(), 'kld_p99': kl.flatten().quantile(0.99).item(),
            'top1_agree': t1.mean().item(), 'kld_per_row': kl.mean(1).tolist()}


# ======================================================================================
# P1 stats
# ======================================================================================

def cmd_stats(a):
    corp = torch.load(f'{a.work}/corpus.pt')
    lm = LM(a.src)
    ids = {'calib': corp['calib'], 'eval': corp['eval']}
    S = Streams(f'{a.work}/ck_stats', lm, ids, {'calib': 'calib', 'eval': 'eval'})
    os.makedirs(f'{a.work}/stats', exist_ok=True)
    E, Hd, I = lm.cfg.num_experts, lm.cfg.hidden_size, lm.cfg.moe_intermediate_size
    for L in range(S.next, lm.n_layers):
        t0 = time.time()
        layer = lm.load_layer(L)
        st = {'mass': torch.zeros(E, device=lm.dev, dtype=torch.float64), 'cnt': torch.zeros(E, device=lm.dev, dtype=torch.float64),
              'xgu': torch.zeros(E, Hd, device=lm.dev, dtype=torch.float64), 'xdn': torch.zeros(E, I, device=lm.dev, dtype=torch.float64)}
        lin = {}

        def ecb(e, x, act, w):
            st['mass'][e] += w.double().sum()
            st['cnt'][e] += len(w)
            st['xgu'][e] += x.double().pow(2).sum(0)
            st['xdn'][e] += act.double().pow(2).sum(0)

        def lcb(name, x):
            x = x.reshape(-1, x.shape[-1]).double()
            s = lin.setdefault(name, [torch.zeros(x.shape[-1], device=x.device, dtype=torch.float64), 0])
            s[0] += x.pow(2).sum(0)
            s[1] += x.shape[0]

        un1, un2 = patch_experts(layer, ecb), linear_hooks(layer, lcb)
        with torch.no_grad():
            advance(lm, layer, S, 'calib', ids['calib'], a.bs)
        un1(), un2()
        with torch.no_grad():
            advance(lm, layer, S, 'eval', ids['eval'], a.bs * 2)
        # importance: sum_k E[x_k^2] * sum_r W[r,k]^2 per expert (unrotated basis, as P0.3 measured)
        ex = layer.mlp.experts
        n = st['cnt'].clamp_min(1)
        ex2 = (st['xgu'] / n[:, None]).float()
        imp_gu = torch.einsum('ek,erk->e', ex2, ex.gate_up_proj.float().pow(2))
        ex2d = (st['xdn'] / n[:, None]).float()
        imp_dn = torch.einsum('ek,erk->e', ex2d, ex.down_proj.float().pow(2))
        out = {k: v.float().cpu() for k, v in st.items()}
        out.update(imp_gu=imp_gu.cpu(), imp_dn=imp_dn.cpu(), lin={k: (v[0] / max(v[1], 1)).float().cpu() for k, v in lin.items()})
        torch.save(out, f'{a.work}/stats/layer{L:02d}.pt')
        lm.unload_layer(L)
        S.save(L + 1)
        top20 = torch.sort(st['cnt'], descending=True).values
        log(f'P1 layer {L}: {time.time() - t0:.0f}s, top20% experts take {top20[:E // 5].sum() / top20.sum():.3f} of selections')
    # teacher reference on eval
    if not os.path.exists(f'{a.work}/ref_top64.pt'):
        lps, idsr = [], []
        with torch.no_grad():
            for h in S.h['eval']:
                lg = lm.logits(h.to(lm.dev))[0]
                lp = torch.log_softmax(lg, -1)
                v, i = lp.topk(64, -1)
                lps.append(v.float().cpu())
                idsr.append(i.int().cpu())
        torch.save({'lp': torch.stack(lps), 'id': torch.stack(idsr)}, f'{a.work}/ref_top64.pt')
    log('P1 done')


# ======================================================================================
# quantization of one loaded layer (P2 RTN classes, P4 GPTQ)
# ======================================================================================

def codebooks_for(W, codec, rotate, dev):
    if codec not in ('pv2', 'pv25'):
        return None
    k = 32 if codec == 'pv25' else 16
    return C.gauss_codebook(k, dev) if rotate else C.fit_codebook(W, k, dev)


def quant_tensor(W3, codec, rotate, L, H=None, cb=None):
    """W3 [E,R,K] (bf16, on GPU) -> (dequantized bf16 [E,R,K] in the original basis, packed dict)."""
    E, R, K = W3.shape
    dev = W3.device
    s = C.signs(K, layer_seed(L, K), dev) if rotate else None
    grp = C.xcoal_groups(K, codec)
    out = torch.empty_like(W3)
    packed = {'codes': [], 'scales': []}
    bs = max(1, min(E, int(2 ** 31 // (R * K * 4 * 6 + K * K * 4 * 3))))
    for e0 in range(0, E, bs):
        W = W3[e0:e0 + bs].float()
        if rotate:
            W = C.rot(W, s)
        if H is None:
            Q, codes, sc = C.rtn(W, codec, grp, cb)
        else:
            Hb = H[e0:e0 + bs]
            if rotate:
                Hb = C.rot_hessian(Hb, s)
            Q, codes, sc = C.gptq(W, Hb, codec, grp, cb)
        out[e0:e0 + bs] = (C.unrot(Q, s) if rotate else Q).to(W3.dtype)
        packed['codes'].append(codes.cpu())
        packed['scales'].append(sc.cpu())
    packed = {k: torch.cat(v) for k, v in packed.items()}
    packed['meta'] = {'codec': codec, 'rotate': rotate, 'seed': layer_seed(L, K) if rotate else None, 'shape': [E, R, K]}
    if cb is not None:
        packed['codebook'] = cb.half().cpu()
    return out, packed


def layer_tensors(layer):
    """name -> (module, pname, tensor) for every 2D+ weight in the layer."""
    out = {}
    for mname, m in layer.named_modules():
        for pname, p in m._parameters.items():
            if p is not None and p.dim() >= 2 and not isinstance(m, (nn.Conv1d, nn.Embedding)):
                out[(mname + '.' if mname else '') + pname] = (m, pname, p)
    return out


def set_param(m, pname, t):
    m.__dict__.pop(pname, None)   # polish binds plain tensors as attributes; they would shadow _parameters
    m._parameters[pname] = nn.Parameter(t, requires_grad=False)


# ======================================================================================
# P2 sense
# ======================================================================================

def cmd_sense(a):
    corp = torch.load(f'{a.work}/corpus.pt')
    ref = torch.load(f'{a.work}/ref_top64.pt')
    n = a.rows
    pick = list(range(0, len(corp['eval']), max(1, len(corp['eval']) // n)))[:n]
    ids = {'eval': corp['eval'][pick]}
    refs = {'lp': ref['lp'][pick], 'id': ref['id'][pick]}
    lm = LM(a.src)
    res_path = f'{a.work}/sense.json'
    res = json.load(open(res_path)) if os.path.exists(res_path) else {}
    for cname, (pat, codec) in CLASSES.items():
        if cname in res:
            continue
        t0 = time.time()
        S = Streams(f'{a.work}/ck_sense_{cname}', lm, ids, {'eval': 'eval'})
        nbytes = 0
        for L in range(S.next, lm.n_layers):
            layer = lm.load_layer(L)
            with torch.no_grad():
                for name, (m, pname, p) in layer_tensors(layer).items():
                    if re.search(pat, name):
                        W3 = p if p.dim() == 3 else p[None]
                        rotate = recipe_of(name)[1] and W3.shape[-1] % 32 == 0
                        Q, _ = quant_tensor(W3, codec, rotate, L, cb=codebooks_for(W3, codec, rotate, lm.dev))
                        set_param(m, pname, Q.reshape(p.shape))
                        nbytes += p.numel() * (16 - C.BITS[codec]) / 8
                advance(lm, layer, S, 'eval', ids['eval'], a.bs)
            lm.unload_layer(L)
            S.save(L + 1)
        with torch.no_grad():
            r = final_eval(lm, S, ids['eval'], refs)
        del S
        lm.lm_head = None  # 2 GiB in fp32; reloaded by the next final_eval
        torch.cuda.empty_cache()
        res[cname] = {'codec': codec, 'kld': r['kld_mean'], 'top1': r['top1_agree'], 'bytes_saved_vs_bf16': nbytes}
        json.dump(res, open(res_path, 'w'), indent=1)
        log(f'P2 {cname} -> {codec}: KLD {r["kld_mean"]:.4f} top1 {r["top1_agree"]:.3f} ({time.time() - t0:.0f}s)')
    log('P2 done')


# ======================================================================================
# P3 alloc
# ======================================================================================

def cmd_alloc(a):
    st = [torch.load(f'{a.work}/stats/layer{L:02d}.pt') for L in range(len(os.listdir(f'{a.work}/stats')))]
    E = len(st[0]['mass'])
    items = []  # (layer, expert, proj, importance, n_weights)
    for L, s in enumerate(st):
        for e in range(E):
            for proj, imp in (('gate_up', s['imp_gu'][e]), ('down', s['imp_dn'][e])):
                items.append((L, e, proj, float(s['mass'][e]) * float(imp), 1024 * 2048 if proj == 'gate_up' else 2048 * 512))
    ladder = ['pv2', 'pv25', 'nf4b']
    total_w = sum(it[4] for it in items)
    budget = a.bpw * total_w
    tier = [0] * len(items)
    used = sum(C.BITS['pv2'] * it[4] for it in items)
    import heapq

    def gain(k):
        L, e, proj, imp, n = items[k]
        c0, c1 = ladder[tier[k]], ladder[tier[k] + 1]
        return imp * (RATIO[proj][c0] - RATIO[proj][c1]) / ((C.BITS[c1] - C.BITS[c0]) * n)

    heap = [(-gain(k), k) for k in range(len(items))]
    heapq.heapify(heap)
    while heap:
        g, k = heapq.heappop(heap)
        c0, c1 = ladder[tier[k]], ladder[tier[k] + 1]
        cost = (C.BITS[c1] - C.BITS[c0]) * items[k][4]
        if used + cost > budget:
            continue
        used += cost
        tier[k] += 1
        if tier[k] + 1 < len(ladder):
            heapq.heappush(heap, (-gain(k), k))
    alloc = {str(L): {'gate_up': ['pv2'] * E, 'down': ['pv2'] * E} for L in range(len(st))}
    for k, (L, e, proj, _, _) in enumerate(items):
        alloc[str(L)][proj][e] = ladder[tier[k]]
    counts = {c: sum(1 for k in range(len(items)) if ladder[tier[k]] == c) for c in ladder}
    out = {'bpw_target': a.bpw, 'bpw_experts': used / total_w, 'counts': counts, 'layers': alloc}
    json.dump(out, open(f'{a.work}/{a.name}.json', 'w'))
    log(f'P3 {a.name}: experts {used / total_w:.3f} bpw, {counts}')


# ======================================================================================
# P4 gptq
# ======================================================================================

def cmd_gptq(a):
    corp = torch.load(f'{a.work}/corpus.pt')
    ref = torch.load(f'{a.work}/ref_top64.pt')
    alloc = json.load(open(f'{a.work}/{a.alloc}.json'))['layers']
    lm = LM(a.src)
    ids = {'calib': corp['calib'], 'eval': corp['eval']}
    tag = a.alloc + ('-teacher' if a.teacher_inputs else '')
    S = Streams(f'{a.work}/ck_gptq_{tag}', lm, ids, {'calib': 'calib', 'eval': 'eval'})
    if a.teacher_inputs:
        raise SystemExit('--teacher-inputs: not implemented yet (sequential is the default)')
    outdir = f'{a.work}/q_{tag}'
    os.makedirs(outdir, exist_ok=True)
    E, Hd, I = lm.cfg.num_experts, lm.cfg.hidden_size, lm.cfg.moe_intermediate_size
    for L in range(S.next, lm.n_layers):
        t0 = time.time()
        layer = lm.load_layer(L)
        tens = layer_tensors(layer)
        al = alloc[str(L)]
        packed = {}
        newp = {}
        # ---- trunk Hessians (nf4b tensors) ----
        trunk = {n: recipe_of(n) for n in tens if recipe_of(n)[0] == 'nf4b' and tens[n][2].dim() == 2}
        Hs = {}

        def lcb(name, x):
            if name in trunk:
                x = x.reshape(-1, x.shape[-1]).float()
                Hs[name] = Hs.get(name, 0) + x.T @ x

        # ---- expert Hessians in chunks of experts ----
        ch = a.hchunk
        for e0 in range(0, E, ch):
            e1 = min(E, e0 + ch)
            Hgu = torch.zeros(e1 - e0, Hd, Hd, device=lm.dev)
            Hdn = torch.zeros(e1 - e0, I, I, device=lm.dev)
            cnt = torch.zeros(E)

            def ecb(e, x, act, w):
                cnt[e] += len(w)
                if e0 <= e < e1:
                    xf, af = x.float(), act.float()
                    Hgu[e - e0] += xf.T @ xf
                    Hdn[e - e0] += af.T @ af

            un1 = patch_experts(layer, ecb)
            un2 = linear_hooks(layer, lcb, lambda n: n in trunk) if e0 == 0 else (lambda: None)
            with torch.no_grad():
                advance(lm, layer, S, 'calib', ids['calib'], a.bs, keep=False)
            un1(), un2()
            # blend cold experts with the chunk mean (prior worth a.prior tokens)
            for Hx in (Hgu, Hdn):
                n = cnt[e0:e1].to(lm.dev)
                mean = Hx.sum(0) / n.sum().clamp_min(1)
                Hx += (a.prior - n).clamp_min(0)[:, None, None] * mean
            ex = layer.mlp.experts
            for proj, Hx, rotate in (('gate_up', Hgu, True), ('down', Hdn, False)):
                Wall = getattr(ex, proj + '_proj')
                Qall = newp.setdefault(proj, Wall.detach().to('cpu', copy=True))  # fp32 copy does not fit the GPU
                for codec in ('pv2', 'pv25', 'nf4b'):
                    sel = [e for e in range(e0, e1) if al[proj][e] == codec]
                    if not sel:
                        continue
                    si = torch.tensor(sel, device=lm.dev)
                    W3 = Wall[si]
                    key = f'cb_{proj}_{codec}'
                    if key not in packed:
                        packed[key] = codebooks_for(Wall, codec, rotate, lm.dev)
                    cb = packed[key]
                    with torch.no_grad():
                        Q, pk = quant_tensor(W3, codec, rotate, L, H=Hx[si - e0], cb=cb)
                    Qall[sel] = Q.cpu()
                    packed[f'experts.{proj}.{codec}.{e0}'] = dict(pk, experts=sel)
            del Hgu, Hdn, Wall
            torch.cuda.empty_cache()
        # ---- trunk ----
        with torch.no_grad():
            for name, (m, pname, p) in tens.items():
                codec, rotate = recipe_of(name)
                if codec in (None, 'alloc'):
                    continue
                rotate = rotate and p.shape[-1] % 32 == 0
                H = Hs.get(name)
                Q, pk = quant_tensor(p[None], codec, rotate, L, H=None if H is None else H[None],
                                     cb=None)
                packed[name] = pk
                newp[name] = (m, pname, Q[0])
        # ---- swap in the quantized weights, advance the student streams ----
        ex = layer.mlp.experts
        tens = None  # drop references to the original expert weights before uploading the quantized ones
        for proj in ('gate_up', 'down'):
            ex._parameters[proj + '_proj'] = None
            torch.cuda.empty_cache()
            set_param(ex, proj + '_proj', newp.pop(proj).to(lm.dev))
        for name, (m, pname, Q) in newp.items():
            set_param(m, pname, Q)
        with torch.no_grad():
            advance(lm, layer, S, 'calib', ids['calib'], a.bs)
            advance(lm, layer, S, 'eval', ids['eval'], a.bs * 2)
        torch.save(packed, f'{outdir}/layer{L:02d}.pt')
        lm.unload_layer(L)
        S.save(L + 1)
        log(f'P4 {tag} layer {L}: {time.time() - t0:.0f}s')
    # head: q8r RTN
    with torch.no_grad():
        Hq, pk = q8_head(lm)
        torch.save({'lm_head': pk}, f'{outdir}/head.pt')
        r = final_eval(lm, S, ids['eval'], ref, head=Hq[0])
    r['alloc'] = a.alloc
    json.dump(r, open(f'{outdir}/kld.json', 'w'), indent=1)
    log(f'P4 {tag}: KLD {r["kld_mean"]:.4f} p99 {r["kld_p99"]:.3f} top1 {r["top1_agree"]:.3f}')


# ======================================================================================
# P5 polish: blockwise, trainable scales / codebooks / nf4 levels / norms, codes frozen
# ======================================================================================

class QT(nn.Module):
    """Differentiable dequantizer for one packed entry: codes [n,R,K or K/2], scales [n,R,ng]."""

    def __init__(self, pk, dev, cb_param=None):
        super().__init__()
        m = pk['meta']
        self.codec, self.rotate, self.shape = m['codec'], m['rotate'], m['shape']
        K = self.shape[-1]
        self.register_buffer('codes', pk['codes'].to(dev))  # uint8; widened per slice in forward
        self.register_buffer('s0', pk['scales'].to(dev).float())
        self.register_buffer('grp', C.xcoal_groups(K, self.codec).to(dev))
        self.register_buffer('sg', C.signs(K, m['seed'], dev) if self.rotate else torch.ones(K, device=dev))
        self.theta = nn.Parameter(torch.zeros_like(self.s0))
        self.cb = cb_param
        if self.codec == 'nf4b':
            self.lv = nn.Parameter(C.NF4.to(dev).clone())

    def forward(self, idx=None):
        codes = (self.codes if idx is None else self.codes[idx:idx + 1]).long()
        s = (self.s0 * self.theta.exp()) if idx is None else (self.s0[idx:idx + 1] * self.theta[idx:idx + 1].exp())
        sk = s[..., self.grp]
        if self.codec in ('pv2', 'pv25'):
            v = self.cb[codes].flatten(-2)
        elif self.codec == 'nf4b':
            v = self.lv[codes]
        else:
            v = (codes - 128).float()
        W = v * sk
        return C.unrot(W, self.sg) if self.rotate else W


def cmd_polish(a):
    corp = torch.load(f'{a.work}/corpus.pt')
    ref = torch.load(f'{a.work}/ref_top64.pt')
    qdir = f'{a.work}/q_{a.alloc}'
    outdir = f'{qdir}_{a.tag}'
    os.makedirs(outdir, exist_ok=True)
    lm = LM(a.src)
    ids = {'calib': corp['calib'], 'eval': corp['eval']}
    S = Streams(f'{a.work}/ck_{a.tag}_{a.alloc}', lm, ids, {'calib': 'calib', 'eval': 'eval', 'teacher': 'calib'})
    rows = list(range(min(a.rows, len(ids['calib']))))
    for L in range(S.next, lm.n_layers):
        t0 = time.time()
        layer = lm.load_layer(L)
        with torch.no_grad():
            tgt = advance(lm, layer, S, 'teacher', ids['calib'], a.bs)   # teacher stream moves on unquantized
        for proj in ('gate_up_proj', 'down_proj'):  # experts run from QT below; free the 3 GiB fp32 originals
            layer.mlp.experts._parameters[proj] = None
        torch.cuda.empty_cache()
        pk = torch.load(f'{qdir}/layer{L:02d}.pt', map_location='cpu')
        tens = layer_tensors(layer)
        params, mods = [], nn.ModuleDict()
        cbs = {}
        for k, v in pk.items():
            if k.startswith('cb_') and v is not None:
                cbs[k] = nn.Parameter(v.to(lm.dev).float())
                params.append(cbs[k])
        # trunk tensors
        trunk = {}
        for name, p in pk.items():
            if name.startswith(('cb_', 'experts.')):
                continue
            q = QT(p, lm.dev)
            mods[name.replace('.', '__')] = q
            trunk[name] = q
        # experts: expert -> (QT entry, row)
        emap = {'gate_up': {}, 'down': {}}
        for k, p in pk.items():
            if not k.startswith('experts.'):
                continue
            _, proj, codec, _ = k.split('.')
            q = QT(p, lm.dev, cbs.get(f'cb_{proj}_{codec}'))
            mods[k.replace('.', '__')] = q
            for r, e in enumerate(p['experts']):
                emap[proj][e] = (q, r)
        norms = [p for n, p in layer.named_parameters() if p.dim() == 1 and 'norm' in n]
        for p in norms:
            p.requires_grad_(True)
        opt = torch.optim.Adam([{'params': [q.theta for q in mods.values()], 'lr': a.lr},
                                {'params': [q.lv for q in mods.values() if hasattr(q, 'lv')] + params, 'lr': a.lr * 0.3},
                                {'params': norms, 'lr': a.lr * 0.1}])
        ex = layer.mlp.experts

        def fwd(hidden, top_k_index, top_k_weights):
            out = torch.zeros_like(hidden)
            flat = top_k_index.reshape(-1)
            order = torch.argsort(flat, stable=True)
            counts = torch.bincount(flat, minlength=ex.num_experts).tolist()
            tok_all, kp_all = order // top_k_index.shape[1], order % top_k_index.shape[1]
            st = 0
            for e, n in enumerate(counts):
                if n == 0:
                    continue
                tok, kp = tok_all[st:st + n], kp_all[st:st + n]
                st += n
                qg, rg = emap['gate_up'][e]
                qd, rd = emap['down'][e]

                def one(xs, qg=qg, rg=rg, qd=qd, rd=rd):
                    g, u = F.linear(xs, qg(rg)[0].to(xs.dtype)).chunk(2, dim=-1)
                    return F.linear(ex.act_fn(g) * u, qd(rd)[0].to(xs.dtype))

                # recompute the decoded expert in backward: keeping 256 decoded fp32 experts does not fit
                y = torch.utils.checkpoint.checkpoint(one, hidden[tok], use_reentrant=False) if torch.is_grad_enabled() \
                    else one(hidden[tok])
                y = y * top_k_weights[tok, kp][:, None]
                out = out.index_add(0, tok, y.to(out.dtype))
            return out

        ex.forward = fwd

        def bind():
            for name, q in trunk.items():
                m, pname, p = tens[name]
                W = q()[0].reshape(p.shape).to(p.dtype)
                m._parameters.pop(pname, None)
                setattr(m, pname, W)

        for ep in range(a.epochs):
            perm = torch.randperm(len(rows)).tolist()
            tot = 0.0
            for b in range(0, len(perm), a.bs_train):
                sel = [rows[i] for i in perm[b:b + a.bs_train]]
                # causal model: a prefix's outputs equal the full run's, so train on a.seq-token prefixes
                x = torch.cat([S.h['calib'][i][:, :a.seq] for i in sel]).to(lm.dev)
                y = torch.cat([tgt[i][:, :a.seq] for i in sel]).to(lm.dev)
                bind()
                out = lm.run_layer(layer, x, ids['calib'][sel][:, :a.seq].to(lm.dev))
                loss = (out.float() - y.float()).pow(2).mean() / y.float().pow(2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tot += loss.item() * len(sel)
            log(f'P5 layer {L} epoch {ep}: rel mse {tot / len(rows):.5f}')
        # freeze, write back, advance student streams
        with torch.no_grad():
            bind()
            for name, q in trunk.items():
                m, pname, p = tens[name]
                set_param(m, pname, getattr(m, pname).detach())
            for p in norms:
                p.requires_grad_(False)
            advance(lm, layer, S, 'calib', ids['calib'], a.bs)
            advance(lm, layer, S, 'eval', ids['eval'], a.bs * 2)
            newpk = {}
            for k, v in pk.items():
                if k.startswith('cb_'):
                    newpk[k] = None if v is None else cbs[k].detach().half().cpu()
                    continue
                q = mods[k.replace('.', '__')]
                d = dict(v, scales=(q.s0 * q.theta.exp()).half().cpu())
                if hasattr(q, 'lv'):
                    d['levels'] = q.lv.detach().half().cpu()
                newpk[k] = d
            newpk['norms'] = {n: p.detach().cpu() for n, p in layer.named_parameters() if p.dim() == 1 and 'norm' in n}
            torch.save(newpk, f'{outdir}/layer{L:02d}.pt')
        ex.__dict__.pop('forward', None)
        lm.unload_layer(L)
        S.save(L + 1)
        log(f'P5 layer {L}: {time.time() - t0:.0f}s')
    with torch.no_grad():
        Hq, _ = q8_head(lm)
        r = final_eval(lm, S, ids['eval'], ref, head=Hq[0])
    json.dump(r, open(f'{outdir}/kld.json', 'w'), indent=1)
    log(f'P5 {a.tag} {a.alloc}: KLD {r["kld_mean"]:.4f} p99 {r["kld_p99"]:.3f} top1 {r["top1_agree"]:.3f}')


# ======================================================================================

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--src', default=os.path.expanduser('~/bcq/src'))
    p.add_argument('--work', default=os.path.expanduser('~/bcq/work'))
    sp = p.add_subparsers(dest='cmd', required=True)
    c = sp.add_parser('corpus')
    c.add_argument('--chat', required=True)
    c.add_argument('--code', nargs='+', required=True)
    c.add_argument('--docs', required=True)
    c.add_argument('--cache', default=os.path.expanduser('~/bcq/hfdata'))
    c.add_argument('--calib-rows', type=int, default=64)
    c.add_argument('--calib-len', type=int, default=2048)
    c.add_argument('--eval-len', type=int, default=1024)
    c.add_argument('--out', default=None)
    s = sp.add_parser('stats')
    s.add_argument('--bs', type=int, default=4)
    s = sp.add_parser('sense')
    s.add_argument('--rows', type=int, default=8)
    s.add_argument('--bs', type=int, default=8)
    s = sp.add_parser('alloc')
    s.add_argument('--bpw', type=float, default=2.37)
    s.add_argument('--name', default='alloc500k')
    s = sp.add_parser('gptq')
    s.add_argument('--alloc', default='alloc500k')
    s.add_argument('--bs', type=int, default=4)
    s.add_argument('--hchunk', type=int, default=32)
    s.add_argument('--prior', type=float, default=256)
    s.add_argument('--teacher-inputs', action='store_true')
    s = sp.add_parser('polish')
    s.add_argument('--alloc', default='alloc500k')
    s.add_argument('--bs', type=int, default=4)
    s.add_argument('--bs-train', type=int, default=1)
    s.add_argument('--rows', type=int, default=48)
    s.add_argument('--seq', type=int, default=512)
    s.add_argument('--tag', default='polish', help='output q_<alloc>_<tag>; distill = polish with more steps')
    s.add_argument('--epochs', type=int, default=2)
    s.add_argument('--lr', type=float, default=1e-3)
    a = p.parse_args()
    if a.cmd == 'corpus' and a.out is None:
        a.out = a.work
    torch.manual_seed(0)
    globals()['cmd_' + a.cmd](a)


if __name__ == '__main__':
    main()
