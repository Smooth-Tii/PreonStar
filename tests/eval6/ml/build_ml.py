#!/usr/bin/env python3
"""Multilingual BCQTOK1 set for the lm_head cold-row check: Wikipedia plain text, 2 chunks x 2048 per language."""
import array, json, struct, sys, urllib.parse, urllib.request
from tokenizers import Tokenizer

CTX, FIRST, N = 2048, 1024, 2
OUT = "/home/server/bcq-eval6/ml"
ARTS = {
    "pt": ["Brasil", "Portugal", "São Paulo", "Língua portuguesa", "Rio de Janeiro"],
    "es": ["España", "México", "Idioma español", "Argentina", "Madrid"],
    "zh": ["中国", "北京市", "汉语", "唐朝", "长城"],
    "ja": ["日本", "東京都", "日本語", "江戸時代", "富士山"],
    "ru": ["Россия", "Москва", "Русский язык", "Санкт-Петербург", "Волга"],
    "ar": ["مصر", "القاهرة", "اللغة العربية", "السعودية", "بغداد"],
    "ko": ["대한민국", "서울특별시", "한국어", "조선", "부산광역시"],
}


def fetch(lang, title):
    q = urllib.parse.urlencode({"action": "query", "prop": "extracts", "explaintext": 1, "format": "json",
                                "redirects": 1, "titles": title})
    req = urllib.request.Request(f"https://{lang}.wikipedia.org/w/api.php?{q}", headers={"User-Agent": "eval-script/1.0"})
    pages = json.load(urllib.request.urlopen(req, timeout=30))["query"]["pages"]
    return next(iter(pages.values())).get("extract", "")


tok = Tokenizer.from_file("/home/server/bcq-models/qwen4-35b-bcq-short-v3/tokenizer.json")
chunks, doms = [], []
for lang, titles in ARTS.items():
    ids = []
    for t in titles:
        ids += tok.encode(fetch(lang, t) + "\n\n", add_special_tokens=False).ids
        if len(ids) >= N * CTX:
            break
    got = [ids[i * CTX:(i + 1) * CTX] for i in range(N) if len(ids) >= (i + 1) * CTX]
    print(lang, len(ids), "tokens ->", len(got), "chunks")
    chunks += got
    doms += [lang] * len(got)
arr = array.array("i", [t for c in chunks for t in c])
with open(f"{OUT}/ml.tokens.bin", "wb") as f:
    f.write(b"BCQTOK1\0" + struct.pack("<iii", len(chunks), CTX, FIRST))
    f.write(arr.tobytes())
json.dump({"ctx": CTX, "first": FIRST, "domains": doms, "tokenizer": "/home/server/bcq-models/qwen4-35b-bcq-short-v3/tokenizer.json"},
          open(f"{OUT}/ml.meta.json", "w"), indent=1)
