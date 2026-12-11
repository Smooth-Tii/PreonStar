#!/usr/bin/env python3
"""Multilingual calibration BCQTOK1 set (disjoint from build_ml.py's eval articles): 20 languages x 3 chunks,
general-topic Wikipedia articles found through English langlinks."""
import array, json, struct, time, urllib.error, urllib.parse, urllib.request
from tokenizers import Tokenizer

CTX, FIRST, N = 2048, 1024, 3
OUT = "/home/server/bcq-eval6/ml"
LANGS = "pt es fr de it ru uk pl nl tr zh ja ko ar fa he hi th vi id".split()
TOPICS = ["Music", "Mathematics", "Water", "Association football", "Computer", "Medicine", "Agriculture",
          "Chemistry", "Literature", "Philosophy", "Astronomy", "Economics"]


def api(lang, **q):
    q.update(action="query", format="json", redirects=1)
    req = urllib.request.Request(f"https://{lang}.wikipedia.org/w/api.php?{urllib.parse.urlencode(q)}",
                                 headers={"User-Agent": "eval-script/1.0"})
    for i in range(6):
        time.sleep(1.5)
        try:
            return json.load(urllib.request.urlopen(req, timeout=30))["query"]["pages"]
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(10 * (i + 1))
    raise RuntimeError("rate limited")


links = {}
for t in TOPICS:
    p = next(iter(api("en", prop="langlinks", titles=t, lllimit=500).values()))
    for ll in p.get("langlinks", []):
        links.setdefault(ll["lang"], []).append(ll["*"])

tok = Tokenizer.from_file("/home/server/bcq-models/qwen4-35b-bcq-short-v3/tokenizer.json")
chunks, doms = [], []
for lang in LANGS:
    ids = []
    for t in links.get(lang, []):
        txt = next(iter(api(lang, prop="extracts", explaintext=1, titles=t).values())).get("extract", "")
        ids += tok.encode(txt + "\n\n", add_special_tokens=False).ids
        if len(ids) >= N * CTX:
            break
    got = [ids[i * CTX:(i + 1) * CTX] for i in range(N) if len(ids) >= (i + 1) * CTX]
    print(lang, len(ids), "tokens ->", len(got), "chunks", flush=True)
    chunks += got
    doms += [lang] * len(got)
arr = array.array("i", [t for c in chunks for t in c])
with open(f"{OUT}/cal.tokens.bin", "wb") as f:
    f.write(b"BCQTOK1\0" + struct.pack("<iii", len(chunks), CTX, FIRST))
    f.write(arr.tobytes())
json.dump({"ctx": CTX, "first": FIRST, "domains": doms}, open(f"{OUT}/cal.meta.json", "w"), indent=1)
