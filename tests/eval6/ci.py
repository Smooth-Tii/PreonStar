#!/usr/bin/env python3
"""Paired bootstrap CI for an eval6 KL difference: python3 ci.py META.json TOKENS.bin A.kl B.kl [--raw] (stdlib only)

Both dumps score the same tokens, so chunks are paired. Resamples chunks with replacement inside each domain
(the domain mix stays fixed) and reports mean KL(A) - KL(B) on assistant-turn tokens (report.py's mask), or on
all scored tokens with --raw, with a 95% percentile interval. An interval that contains 0 is noise."""
import array, json, random, struct, sys

meta, tokf, ka, kb = sys.argv[1:5]
raw = '--raw' in sys.argv
m = json.load(open(meta))
ctx, first = m['ctx'], m['first']
per = ctx - first


def kl_of(path):
    d = open(path, 'rb').read()
    return struct.unpack(f'<{len(d) // 4}f', d)[0::4]


A, B = kl_of(ka), kl_of(kb)
assert len(A) == len(B), 'dumps cover different chunk counts'
nc = len(A) // per
doms = m['domains'][:nc]
if raw:
    mask = [[True] * per for _ in range(nc)]
else:  # same rule as report.py: record p - first is an assistant target if token p is inside an assistant turn
    tj = json.load(open(m.get('tokenizer', '/home/server/bcq-models/qwen4-35b-bcq-short-v3/tokenizer.json')))
    sp = {t['content']: t['id'] for t in tj['added_tokens']}
    IMS, IME, AS = sp['<|im_start|>'], sp['<|im_end|>'], tj['model']['vocab']['assistant']
    tb = open(tokf, 'rb').read()
    T = array.array('i')
    T.frombytes(tb[20:])
    mask = []
    for c in range(nc):
        t, on, row = T[c * ctx:(c + 1) * ctx], -1, [False] * per
        for p in range(1, ctx):
            if t[p - 1] == IMS:
                on = p + 2 if t[p] == AS else -1
            elif on >= 0 and p >= on:
                if p >= first:
                    row[p - first] = True
                if t[p] == IME:
                    on = -1
        mask.append(row)
# per chunk: (sum KL A, sum KL B, n)
S = [(sum(A[c * per + i] for i in range(per) if mask[c][i]), sum(B[c * per + i] for i in range(per) if mask[c][i]),
      sum(mask[c])) for c in range(nc)]
strata = {}
for c, d in enumerate(doms):
    if S[c][2]:
        strata.setdefault(d, []).append(c)


def delta(idx):
    sa = sum(S[c][0] for c in idx); sb = sum(S[c][1] for c in idx); n = sum(S[c][2] for c in idx)
    return (sa - sb) / n, sa / n, sb / n


d0, a0, b0 = delta([c for v in strata.values() for c in v])
rng = random.Random(0)
boot = sorted(delta([rng.choice(v) for v in strata.values() for _ in v])[0] for _ in range(4000))
lo, hi = boot[int(0.025 * len(boot))], boot[int(0.975 * len(boot)) - 1]
print(f'{"raw" if raw else "assistant"} KL  A {a0:.4f}  B {b0:.4f}  A-B {d0:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]'
      f'  {"noise" if lo <= 0 <= hi else "significant"}  ({sum(len(v) for v in strata.values())} chunks)')
