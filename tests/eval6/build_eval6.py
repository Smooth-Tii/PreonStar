#!/usr/bin/env python3
"""Build the eval6 token set: 6 domains x 20 chunks x 2048 tokens (BCQTOK1 file + meta json).

usage: python3 -I build_eval6.py [--out ~/bcq-eval6] [--model-dir DIR] [--chunks 20]
                                 [--code-glob '/usr/lib/python3.14/*.py' ...]
Deterministic: fixed row offsets, no randomness. Raw HF rows are cached under OUT/cache.
"""
import array, argparse, re, glob, hashlib, json, os, struct, sys, time, urllib.parse, urllib.request
from tokenizers import Tokenizer
import jinja2

CTX, FIRST = 2048, 1024
EOT = "<|endoftext|>"
HOME = os.path.expanduser("~")
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) eval-builder"}


def fetch(out, dataset, config, split, offset, length=100):
    q = urllib.parse.urlencode(dict(dataset=dataset, config=config, split=split, offset=offset, length=length))
    url = "https://datasets-server.huggingface.co/rows?" + q
    cp = os.path.join(out, "cache", hashlib.sha1(url.encode()).hexdigest() + ".json")
    if os.path.exists(cp):
        return json.load(open(cp))
    for attempt in range(5):
        try:
            data = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
            break
        except Exception as e:
            print(f"  retry {attempt}: {e}", file=sys.stderr)
            time.sleep(2 + 3 * attempt)
    else:
        raise RuntimeError("fetch failed: " + url)
    os.makedirs(os.path.dirname(cp), exist_ok=True)
    open(cp, "wb").write(data)
    return json.loads(data)


def rows(out, dataset, config, split, start, n):
    got = []
    while len(got) < n:
        j = fetch(out, dataset, config, split, start + len(got), min(100, n - len(got)))
        r = [x["row"] for x in j["rows"]]
        if not r:
            break
        got += r
    return got


class Renderer:
    def __init__(self, model_dir):
        self.fallback = False
        try:
            env = jinja2.Environment(loader=jinja2.BaseLoader(), extensions=["jinja2.ext.loopcontrols"])
            env.filters["tojson"] = lambda v, **k: json.dumps(v, ensure_ascii=False)
            def raise_exception(m): raise RuntimeError(m)
            src = open(os.path.join(model_dir, "chat_template.jinja")).read()
            src = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", src)  # HF-only assistant-mask tag
            self.tpl = env.from_string(src)
            self.tpl.globals["raise_exception"] = raise_exception
            self.render([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}])
        except Exception as e:
            print("chat template failed, using ChatML fallback:", e, file=sys.stderr)
            self.fallback = True

    def render(self, msgs):
        if not self.fallback:
            return self.tpl.render(messages=msgs, add_generation_prompt=False, tools=None)
        return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)


def pack(tok, docs, n_chunks, carry=False):
    """Pack docs (separated by EOT) into CTX-token chunks. A doc is cut at the chunk end unless carry."""
    eot = tok.encode(EOT, add_special_tokens=False).ids
    chunks, cur = [], []
    for d in docs:
        ids = tok.encode(d, add_special_tokens=False).ids
        if cur:
            ids = eot + ids
        while ids and len(chunks) < n_chunks:
            room = CTX - len(cur)
            cur += ids[:room]
            ids = ids[room:] if carry else []
            if len(cur) == CTX:
                chunks.append(cur)
                cur = []
                if not carry:
                    break
        if len(chunks) >= n_chunks:
            break
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HOME, "bcq-eval6"))
    ap.add_argument("--model-dir", default=os.path.join(HOME, "bcq-models/qwen4-35b-bcq-short-v3"))
    ap.add_argument("--chunks", type=int, default=20)
    ap.add_argument("--code-glob", nargs="*", default=["/usr/lib/python3.14/*.py"])
    a = ap.parse_args()
    out, N = a.out, a.chunks
    os.makedirs(out, exist_ok=True)
    tok = Tokenizer.from_file(os.path.join(a.model_dir, "tokenizer.json"))
    R = Renderer(a.model_dir)
    D, S = {}, {"template": "ChatML fallback" if R.fallback else "chat_template.jinja"}

    # tools
    rr = rows(out, "NousResearch/hermes-function-calling-v1", "func_calling", "train", 0, 200)
    rmap = {"system": "system", "human": "user", "gpt": "assistant", "tool": "tool"}
    D["tools"] = [R.render([{"role": rmap[m["from"]], "content": m["value"]} for m in r["conversations"]]) for r in rr]
    S["tools"] = "NousResearch/hermes-function-calling-v1 func_calling train rows 0-199"

    # agentic code: observations truncated so more assistant turns fit in a 2048-token window
    rr = rows(out, "nebius/SWE-agent-trajectories", "default", "train", 0, 100)
    def clip(t, n): return t if len(t) <= n else t[:n] + "\n[...truncated...]"
    ag = []
    for r in rr:
        m = []
        for t in r["trajectory"]:
            if t["role"] == "system": m.append({"role": "system", "content": clip(t.get("system_prompt") or t.get("text") or "", 1500)})
            elif t["role"] == "user": m.append({"role": "user", "content": clip(t["text"], 500)})
            else: m.append({"role": "assistant", "content": t["text"]})
        ag.append(R.render(m))
    D["agentic_code"] = ag
    S["agentic_code"] = "nebius/SWE-agent-trajectories train rows 0-99; system prompt clipped 1500 chars, user/observation turns clipped 500 chars; one chunk per trajectory"

    # code: local files, one chunk per file prefix (files shorter than a chunk are packed together)
    files = sorted(f for f in sum((glob.glob(g) for g in a.code_glob), []) if "test" not in os.path.basename(f).lower())
    D["code"] = [f"# {os.path.basename(f)}\n" + open(f, errors="replace").read() for f in files]
    S["code"] = f"{len(files)} local files from {a.code_glob} (sorted, tests skipped); sha1 of list " + hashlib.sha1("\n".join(files).encode()).hexdigest()[:12]

    # math
    rr = rows(out, "HuggingFaceH4/MATH-500", "default", "test", 0, 500)
    D["math"] = [R.render([{"role": "user", "content": r["problem"]}, {"role": "assistant", "content": r["solution"]}]) for r in rr]
    S["math"] = "HuggingFaceH4/MATH-500 test (problem=user, solution=assistant)"

    # chat
    rr = rows(out, "HuggingFaceH4/ultrachat_200k", "default", "test_sft", 0, 200)
    D["chat"] = [R.render([{"role": m["role"], "content": m["content"]} for m in r["messages"]]) for r in rr]
    S["chat"] = "HuggingFaceH4/ultrachat_200k test_sft rows 0-199 (full multi-turn incl. assistant turns)"

    # prose: raw wikitext-2 test, contiguous
    rr = rows(out, "Salesforce/wikitext", "wikitext-2-raw-v1", "test", 0, 4358)
    D["prose"] = ["".join(r["text"] for r in rr)]
    S["prose"] = "Salesforce/wikitext wikitext-2-raw-v1 test, contiguous raw text"

    order = ["tools", "agentic_code", "code", "math", "chat", "prose"]
    chunks, doms = [], []
    for d in order:
        # tools/chat/math/code: pack several docs per chunk; agentic/code files: no carry (chunk starts at a doc start)
        c = pack(tok, D[d], N, carry=(d == "prose"))
        if len(c) < N:
            print(f"WARNING {d}: only {len(c)}/{N} chunks", file=sys.stderr)
        print(f"{d}: {len(c)} chunks")
        chunks += c
        doms += [d] * len(c)
    arr = array.array("i", [t for c in chunks for t in c])  # little-endian host assumed
    with open(os.path.join(out, "eval6.tokens.bin"), "wb") as f:
        f.write(b"BCQTOK1\0" + struct.pack("<iii", len(chunks), CTX, FIRST))
        f.write(arr.tobytes())
    json.dump({"ctx": CTX, "first": FIRST, "domains": doms, "sources": S}, open(os.path.join(out, "eval6.meta.json"), "w"), indent=1)
    print(f"wrote {len(chunks)} chunks, {len(chunks) * (CTX - FIRST)} scored tokens -> {out}")
    for d in order:
        i = doms.index(d)
        print(f"\n--- {d} chunk {i} scored region (first 300 chars) ---")
        print(tok.decode(chunks[i][FIRST:FIRST + 100], skip_special_tokens=False)[:300])


if __name__ == "__main__":
    main()
