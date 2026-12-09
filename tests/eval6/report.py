#!/usr/bin/env python3
"""Markdown report: python3 report.py META.json REF.bin STUDENT.kl   (stdlib only)
Student dump may cover only the first N chunks (--chunks N); the report then covers those."""
import array, json, math, struct, sys

meta, ref, kl = sys.argv[1:4]
m = json.load(open(meta))
per = m["ctx"] - m["first"]
d = open(kl, "rb").read()
n = len(d) // 16
vals = struct.unpack(f"<{4 * n}f", d[: 16 * n])           # kl, nll_q, q_tail, flags(int bits)
flags = struct.unpack(f"<{4 * n}i", d[: 16 * n])
KL, NLQ, QT, FL = vals[0::4], vals[1::4], vals[2::4], flags[3::4]

# teacher: logp_target per record (record = K*4 ids + K*4 logp + 4 target)
with open(ref, "rb") as f:
    assert f.read(8) == b"BCQREF1\0"
    K, nv, nrec = struct.unpack("<iii", f.read(12))
    rs = 8 * K + 4
    NLP, PT = [], []
    for i in range(n):
        r = f.read(rs)
        lp = struct.unpack_from(f"<{K}f", r, 4 * K)
        NLP.append(-struct.unpack_from("<f", r, 8 * K)[0])
        PT.append(1.0 - sum(math.exp(x) for x in lp))

doms = m["domains"][: n // per]
assert n == len(doms) * per, f"{n} records is not a whole number of chunks"
order = list(dict.fromkeys(doms))
rows = {}
for dn in order:
    idx = [c * per + j for c, x in enumerate(doms) if x == dn for j in range(per)]
    rows[dn] = idx


def stats(idx):
    c = len(idx)
    return dict(n=c, bf=math.exp(sum(NLP[i] for i in idx) / c), q=math.exp(sum(NLQ[i] for i in idx) / c),
                kl=sum(KL[i] for i in idx) / c, t1=100 * sum(FL[i] & 1 for i in idx) / c,
                t5=100 * sum((FL[i] >> 1) & 1 for i in idx) / c)


def line(name, s):
    return f"| {name} | {s['n']:,} | {s['bf']:.3f} | {s['q']:.3f} | {s['kl']:.4f} | {s['t1']:.2f}% | {s['t5']:.2f}% |"


print("| Domain | Tokens | BF16 PPL | BCQ PPL | KL | Top-1 | Top-5 |")
print("|---|---|---|---|---|---|---|")
for dn in order:
    print(line(dn, stats(rows[dn])))
asst = [i for dn in order if dn != "prose" for i in rows[dn]]
if asst and len(asst) < n:
    print(line("Assistant 5-Domain Avg", stats(asst)))
print(line("All-6 Overall", stats(list(range(n)))))

# Optional 4th arg TOKENS.bin: same table on assistant-turn tokens only (targets inside
# <|im_start|>assistant\n ... <|im_end|>), closer to model-written text than raw corpus text.
if len(sys.argv) > 4:
    tj = json.load(open(m.get("tokenizer", "/home/server/bcq-models/qwen4-35b-bcq-short-v3/tokenizer.json")))
    sp = {t["content"]: t["id"] for t in tj["added_tokens"]}
    IMS, IME, AS = sp["<|im_start|>"], sp["<|im_end|>"], tj["model"]["vocab"]["assistant"]
    tb = open(sys.argv[4], "rb").read()
    nc, ctx, first = struct.unpack("<3i", tb[8:20])
    T = array.array("i"); T.frombytes(tb[20:])
    mask = set()
    for c in range(len(doms)):
        t, on = T[c * ctx:(c + 1) * ctx], -1
        for p in range(1, ctx):
            if t[p - 1] == IMS:
                on = p + 2 if t[p] == AS else -1     # content starts after "assistant" + "\n"
            elif on >= 0 and p >= on:
                if p >= first:
                    mask.add(c * per + p - first)
                if t[p] == IME:
                    on = -1
    print("\nAssistant-turn tokens only:\n")
    print("| Domain | Tokens | BF16 PPL | BCQ PPL | KL | Top-1 | Top-5 |")
    print("|---|---|---|---|---|---|---|")
    allm = []
    for dn in order:
        idx = [i for i in rows[dn] if i in mask]
        allm += idx
        if idx:
            print(line(dn, stats(idx)))
    if allm:
        print(line("All assistant tokens", stats(allm)))

s = sorted(KL)
print(f"\nmean p_tail (teacher mass outside top-{K}) = {sum(PT) / n:.3e}; mean q_tail = {sum(QT) / n:.3e}; "
      f"KL median = {s[n // 2]:.5f}, p99 = {s[min(n - 1, int(n * 0.99))]:.5f}  (lumped-tail KL, lower bound of full-vocab KL)")
