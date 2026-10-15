#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Converts the level0/*.raw files written by tests/test_real_textures.cpp into PNGs (uncompressed 1/2/4 byte formats, and BC1/BC4
as a crude endpoint preview for compressed ones) so a de-swizzled real texture can be eyeballed.
usage: view_texture.py <dir with level0/>"""
import glob
import os
import re
import sys

from PIL import Image


def bc1_preview(raw, wb, hb, bpb):
    img = Image.new('RGB', (wb, hb))
    px = img.load()
    for y in range(hb):
        for x in range(wb):
            o = (y * wb + x) * bpb
            c = raw[o] | (raw[o + 1] << 8)
            px[x, y] = (((c >> 11) & 31) * 255 // 31, ((c >> 5) & 63) * 255 // 63, (c & 31) * 255 // 31)
    return img


for p in sorted(glob.glob(os.path.join(sys.argv[1], 'level0', '*.raw'))):
    m = re.search(r'fmt(\d+)_(\d+)x(\d+)_(\d+)x(\d+)_bpb(\d+)', p)
    fmt, w, h, wb, hb, bpb = [int(x) for x in m.groups()]
    raw = open(p, 'rb').read()
    if bpb == 4 and fmt < 0x41:
        img = Image.frombytes('RGBA', (wb, hb), raw)
    elif bpb == 1:
        img = Image.frombytes('L', (wb, hb), raw)
    elif bpb == 2:
        img = Image.frombytes('LA', (wb, hb), raw)
    elif bpb == 8:
        img = bc1_preview(raw, wb, hb, bpb)  # BC1 / BC4 preview from the first two bytes (endpoint 0 / values)
    else:
        continue
    img.save(p[:-4] + '.png')
    print(p[:-4] + '.png')
