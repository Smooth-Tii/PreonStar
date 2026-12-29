"""Split a C file into its top-level items. No compiler, no package. strip(): comments and strings blanked, same lines.
items(): for each line number (from 1) the pair (kind, name) of the item that the line belongs to."""
import re
CTRL = {"if", "for", "while", "switch", "return", "sizeof", "do", "else"}

def strip(src):
    """same line count, comments and strings blanked"""
    o = []; i = 0; n = len(src); st = None
    while i < n:
        c = src[i]; d = src[i:i+2]
        if st is None:
            if d == "/*": st = "*"; o.append("  "); i += 2; continue
            if d == "//": st = "/"; o.append("  "); i += 2; continue
            if c in "\"'": st = c; o.append(c); i += 1; continue
            o.append(c)
        elif st == "*":
            if d == "*/": st = None; o.append("  "); i += 2; continue
            o.append(c if c == "\n" else " ")
        elif st == "/":
            if c == "\n" and src[i-1] != "\\": st = None
            o.append(c if c == "\n" else " ")
        else:
            if c == "\\" and i + 1 < n: o.append(" " + ("\n" if src[i+1] == "\n" else " ")); i += 2; continue
            if c == st or c == "\n": st = None
            o.append(c if c in "\"'\n" else " ")
        i += 1
    return "".join(o).split("\n")

def items(src):
    """line number (1-based) -> (kind, name). kind: fn struct enum table proto pp blank other"""
    raw = src.split("\n"); L = strip(src); n = len(L); own = [None] * (n + 2)
    i = 0
    while i < n:
        t = L[i]
        if not t.strip(): i += 1; continue
        if t.lstrip().startswith("#"):
            j = i
            while j + 1 < n and raw[j].rstrip().endswith("\\"): j += 1
            m = re.match(r"\s*#\s*(\w+)\s*(\w*)", t)
            kind = m.group(1) if m else "pp"
            nm = (m.group(2) if m else "") if kind == "define" else raw[i].strip()[:70]
            for k in range(i, j + 1): own[k + 1] = ("pp", kind + " " + nm)
            i = j + 1; continue
        # a declaration: up to ';' at depth 0 or a closing brace in column 0
        j = i; opened = None; depth = 0; par = 0; seen = False; done = False; head = ""
        while j < n and not done:
            s = L[j]
            if s.lstrip().startswith("#"):
                j += 1; continue
            if j > i and s.startswith("}"):
                seen = True; depth = 0
                if ";" in s or re.match(r"^\}\s*$", s) :
                    j += 1; done = True; break
            for ch in s:
                if not seen: head += ch
                if ch == "{": depth += 1; seen = True
                elif ch == "}": depth -= 1
                elif ch == ";" and depth <= 0: done = True; break
            if "{" in s and opened is None: opened = j
            if done and seen and opened != j and not s.startswith("}"): done = False   # inside a body: only a brace in column 0 ends it
            if seen and depth <= 0 and opened == j and s.rstrip().endswith("}"): done = True   # one-line body
            if not seen: head += " "
            j += 1
        h = " ".join(head.split())
        body = "{" in h
        m = re.search(r"(\w+)\s*\(", re.sub(r"__attribute__\s*\(\(.*?\)\)\)?|_Static_assert", "", h))
        if h.startswith("_Static_assert"): kind, nm = "pp", "static_assert"
        elif re.match(r"(typedef\s+)?(struct|union)\b[^(=]*\{", h):
            kind = "struct"; tail = " ".join(L[max(i, j-1):j]); mm = re.match(r"(?:typedef\s+)?(?:struct|union)\s+(\w+)", h)
            e = re.search(r"\}\s*(\w+)", tail); nm = (e.group(1) if e else None) or (mm.group(1) if mm else "?")
        elif re.match(r"(typedef\s+)?(static\s+)?enum\b[^(=]*\{", h):
            kind = "enum"; e = re.search(r"\{\s*(\w+)", " ".join(L[i:j])); nm = e.group(1) if e else "enum"
        elif "=" in h.split("{")[0] and body: kind = "table"; nm = re.split(r"\[|=", h)[0].split()[-1].strip("*")
        elif m and body and m.group(1) not in CTRL: kind, nm = "fn", m.group(1)
        elif re.match(r"typedef\b[^;{]*\(\s*\*\s*\w+\s*\)", h): kind, nm = "var", re.search(r"\(\s*\*\s*(\w+)\s*\)", h)[1]
        elif m and not body and "=" not in h.split("(")[0]: kind, nm = "proto", m.group(1)
        else: kind = "var"; nm = (re.split(r"[\[=;]", h)[0].split() or ["?"])[-1].strip("*")
        for k in range(i, j): own[k + 1] = (kind, nm)
        i = max(j, i + 1)
    # comment/blank lines go to the next item (doc comment), else the previous
    nxt = None
    for k in range(n, 0, -1):
        if own[k] is None: own[k] = nxt
        else: nxt = own[k]
    prv = None
    for k in range(1, n + 1):
        if own[k] is None: own[k] = prv or ("other", "?")
        else: prv = own[k]
    return own
