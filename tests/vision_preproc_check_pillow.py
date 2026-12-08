#!/usr/bin/env python3
"""Compare p36's Qwen-VL image preprocessing (tests/vision_preproc_dump output)
with Pillow, which llama.cpp img_tool::resize_pillow ports and HF
Qwen2VLImageProcessor uses: bicubic stretch to (W, H), no pad, then
(x / 255 - 0.5) / 0.5 in the p36 patch order (2x2 merge groups).
Needs Pillow and numpy.

usage: vision_preproc_check_pillow.py IMG P36.f32 W H
       (W H = the first two numbers vision_preproc_dump prints)"""
import sys

import numpy as np
from PIL import Image


def main():
    if len(sys.argv) != 5:
        print(__doc__)
        return 2
    img = Image.open(sys.argv[1]).convert("RGB")
    p36 = np.fromfile(sys.argv[2], dtype=np.float32)
    tw, th = int(sys.argv[3]), int(sys.argv[4])
    if img.size == (tw, th):
        box = np.asarray(img, dtype=np.uint8)
    else:
        box = np.asarray(img.resize((tw, th), Image.BICUBIC), dtype=np.uint8)
    norm = (box.astype(np.float32) / np.float32(255.0) - np.float32(0.5)) / np.float32(0.5)
    gw, gh = tw // 16, th // 16
    pt = []
    for by in range(gh // 2):
        for bx in range(gw // 2):
            for my in range(2):
                for mx in range(2):
                    py, px = by * 2 + my, bx * 2 + mx
                    pt.append(norm[py * 16:(py + 1) * 16, px * 16:(px + 1) * 16, :]
                              .transpose(2, 0, 1).reshape(-1))
    ref = np.concatenate(pt)
    if ref.size != p36.size:
        print("size mismatch: pillow %d values, p36 %d" % (ref.size, p36.size))
        return 1
    d = np.abs(ref - p36)
    print("%s: values %d, exact %d (%.4f%%), max abs %.6f (%.1f u8 steps), mean abs %.6f" % (
        sys.argv[1], ref.size, int(np.sum(d == 0)), 100.0 * np.mean(d == 0),
        d.max(), d.max() * 127.5, d.mean()))
    return 0 if d.max() < 1e-6 else 1


if __name__ == "__main__":
    sys.exit(main())
