#!/usr/bin/env python3
"""Per-vocab-row probability mass from a BCQREF1 top-K file -> extra-hot ids for bcq_pack_head_bucket.py.
usage: ml_mass.py REF.bin HOT_MASS_NPY(lm_head_mass.npy) EN_CUT OUT_PREFIX"""
import struct, sys
import numpy as np

ref, en_mass, en_cut, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
f = open(ref, 'rb')
assert f.read(8) == b'BCQREF1\0'
K, nv, n = struct.unpack('<iii', f.read(12))
rec = np.fromfile(f, dtype=np.uint8, count=n * (8 * K + 4)).reshape(n, 8 * K + 4)
ids = rec[:, :4 * K].copy().view(np.int32)
lp = rec[:, 4 * K:8 * K].copy().view(np.float32)
mass = np.zeros(nv, np.float64)
np.add.at(mass, ids.ravel(), np.exp(lp.ravel()).astype(np.float64))
np.save(f'{out}.mass.npy', mass)

en = np.load(en_mass)
o = np.argsort(-en, kind='stable')
en_hot = np.zeros(nv, bool)
en_hot[o[:int(np.searchsorted(np.cumsum(en[o]) / en.sum(), en_cut) + 1)]] = True
tot = mass.sum()
print(f'{n} positions, K={K}, ml mass captured by top-{K}: {tot / n:.4f}/pos')
print(f'english {en_cut} hot set: {en_hot.sum()} rows, covers {mass[en_hot].sum() / tot:.4f} of ml mass')
mo = np.argsort(-mass, kind='stable')
cum = np.cumsum(mass[mo]) / tot
for cut in (0.95, 0.99, 0.995, 0.999):
    sel = mo[:int(np.searchsorted(cum, cut) + 1)]
    extra = sel[~en_hot[sel]]
    print(f'ml cut {cut}: {len(sel)} rows, {len(extra)} not already hot (+{len(extra) * 1024 / 2**20:.1f} MiB)')
    np.save(f'{out}.extra{cut}.npy', extra.astype(np.int64))
