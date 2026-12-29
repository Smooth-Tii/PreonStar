#!/usr/bin/env python3
"""OFF meter: how far is this tree, without the flag, from main?
Usage: off_meter.py <repo> <commit of main> <tree> [--list] [--objects] [--max N]
For every src/*.c of main, with and without -DP36_NO_GPU: preprocess both, line numbers off, compare the tokens. The same tokens give
the same object. Different text is counted per top-level item, so the number falls while places are moved or hooked.
Also: shaders, tests and scripts of main that changed or are gone, and the commands of `make -n -B all check cpu`.
  --objects  also compile every unit and compare the objects
  --max N    exit 0 when at most N items differ (for a step that must not add any)
Exit 0: OFF is main. 1: it is not (or more than N). 2: something did not run."""
import sys, os, re, subprocess, tempfile, collections, shutil, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from csplit import items
a = sys.argv[1:]; mx = None
if "--max" in a: i = a.index("--max"); mx = int(a[i + 1]); del a[i:i + 2]
ls, ob = "--list" in a, "--objects" in a; a = [x for x in a if x[:2] != "--"]
if len(a) != 3: sys.exit(__doc__)
repo, base, tree = a; tree = os.path.abspath(tree)
W = tempfile.mkdtemp(prefix=".off_meter.", dir=os.path.dirname(tree)); H = os.path.join(W, "main"); os.mkdir(H)
def done(rc): shutil.rmtree(W, ignore_errors=True); sys.exit(rc)
p = subprocess.run("git -C '%s' archive %s | tar -x -C '%s'" % (repo, base, H), shell=True, capture_output=True, text=True)
if p.returncode or not os.path.exists(H + "/Makefile"): print("no export of", base, p.stderr[:300]); done(2)
CF = ('-O3 -ffast-math -march=native -std=c99 -D_GNU_SOURCE -fno-finite-math-only -I. -Isrc -Isrc/core -Isrc/server -Isrc/agent -Isrc/vulkan -Isrc/exp -Isrc/exp/pool -Ithird_party '
      '-DP36_VERSION="x" -Wno-builtin-macro-redefined -D__LINE__=0 -w').split()
def cc(t, *x):
    p = subprocess.run(["nice", "-n", "10", "cc", *CF, *x], cwd=t, capture_output=True)
    if p.returncode: print(p.stderr.decode("utf8", "replace")[:1200]); done(2)
    return p.stdout.decode("utf8", "replace")
TOK = re.compile(r'''"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\w+|[^\w\s]''')   # an empty hook leaves only blanks
def split(s):
    raw = s.split("\n"); o = collections.defaultdict(str)
    for k, x in enumerate(items(s)[1:len(raw) + 1]): o[x] += raw[k] + "\n"
    return {k: TOK.findall(v) for k, v in o.items()}
units = sorted("src/" + f for f in os.listdir(H + "/src") if f.endswith(".c")); tot = set(); eq = 0; objbad = 0
for u in units:
    for mode in ([], ["-DP36_NO_GPU"]):
        nm = u + (" cpu" if mode else "")
        if mode and u == "src/p36_vulkan.c": continue
        if not os.path.exists(os.path.join(tree, u)): print("GONE", u); tot.add((u, "file", "")); break
        X, Y = cc(H, "-E", "-P", *mode, u), cc(tree, "-E", "-P", *mode, u)
        same = TOK.findall(X) == TOK.findall(Y); eq += same
        if same and not ob: continue
        A, B = split(X), split(Y); d = [k for k in set(A) | set(B) if A.get(k) != B.get(k)]
        n = [sum(k not in B for k in d), sum(k in A and k in B for k in d), sum(k not in A for k in d)]
        print("%-28s %4d of main changed, %3d missing, %4d extra" % (nm, n[1], n[0], n[2])); tot |= {(u, *k) for k in d} or (set() if same else {(u, "order", "")})
        if ls:
            for k in sorted(d): print("   ", "missing" if k not in B else "changed" if k in A else "extra", *k)
        if ob:
            h = []
            for t in (H, tree):
                cc(t, "-c", "-o", W + "/x.o", *mode, u); h.append(hashlib.sha256(open(W + "/x.o", "rb").read()).digest())
            print("    object", "equal" if h[0] == h[1] else "differs"); objbad += h[0] != h[1]
ch = []
for r, _, fs in os.walk(H):
    for f in fs:
        q = os.path.relpath(os.path.join(r, f), H)
        if not re.match(r"(vulkan|tests|src|scripts|third_party)/", q): continue
        t = os.path.join(tree, q)
        if not os.path.exists(t): ch.append("gone    " + q)
        elif q[:3] != "src" and open(t, "rb").read() != open(os.path.join(r, f), "rb").read(): ch.append("changed " + q)
def mk(t):
    p = subprocess.run(["make", "--no-print-directory", "-n", "-B", "P36_VERSION=x", "all", "check", "cpu"], cwd=t, capture_output=True, text=True)
    if p.returncode: print(p.stderr[-800:]); done(2)
    return collections.Counter(re.sub(r"\\\n", " ", p.stdout).split("\n"))
P, Q = mk(H), mk(tree); m1, m2 = sum((P - Q).values()), sum((Q - P).values())
if ls: print("\n".join("  " + c for c in sorted(ch)))
print("units with equal text: %d. Items that differ: %d. Files of main (shaders, tests, scripts) changed or gone: %d. Commands of make: %d missing, %d extra" % (eq, len(tot), len(ch), m1, m2))
same = not tot and not ch and not m1 and not m2 and not objbad
print("RESULT:", "OFF IS MAIN" if same else "not main yet"); done(0 if same or (mx is not None and len(tot) <= mx) else 1)
