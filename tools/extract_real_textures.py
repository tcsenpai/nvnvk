#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Real texel data for the texture tests, without any game hook.

usage: extract_real_textures.py <trace_dir> <pid> <arena_base_hex> <out_dir> [max_textures]

* <trace_dir>: a trace run of the host (core*.bin) - gives every nvnTextureInitialize with its parameters and the
  pool storage address + offset it was placed at (guest virtual addresses; the game's allocator is deterministic, the
  addresses of a later run of the same game match).
* <pid>: a running emulator process of the same game; <arena_base_hex>: host address of guest address 0 (the fastmem arena).
  The pool bytes of each texture are read through /proc/<pid>/mem (needs ptrace permission: same user, ptrace_scope 0).
Output: <out_dir>/manifest.jsonl + manifest.txt (read by tests/test_real_textures.cpp) + <out_dir>/tex_<n>.bin (the raw swizzled storage of the texture, `size` bytes).
Only textures whose data is not all zero are written (render targets stay empty).
Developer tool for the user's OWN running game: the dumps are copyrighted game data and must never be committed. Needs the trace
reader `nvn_trace_report.py` (a developer tool that is not part of this repository) importable from tools/ or PYTHONPATH.
"""
import json
import os
import struct
import sys

import nvn_trace_report as R  # noqa: E402  (a developer tool outside this repository: put it on PYTHONPATH)


def main():
    trace_dir, pid, arena_arg, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    limit = int(sys.argv[5]) if len(sys.argv) > 5 else 1 << 30
    cache = os.path.join(out, 'placements.json')
    if os.path.exists(cache):
        j = json.load(open(cache))
        textures, pool_storage, tex_size = j['textures'], {int(k): v for k, v in j['pools'].items()}, {int(k): v for k, v in j['sizes'].items()}
        for b in textures:
            b['pkb'] = bytes(b['pk']) if b.get('pk') else None
        return dump(pid, arena_arg, out, limit, textures, pool_storage, tex_size)
    t = R.Trace(trace_dir)
    names = t.names
    m32 = lambda x: x & 0xffffffff
    mp_builder = {}   # builder -> [ptr, size]
    pool_storage = {}  # pool addr -> (ptr, size)
    tb = {}           # texture builder -> params
    textures = []
    fresh = lambda: {'width': 1, 'height': 1, 'depth': 1, 'levels': 1, 'samples': 0, 'stride': 0, 'target': 1,
                     'format': 0, 'flags': 0, 'pkb': None, 'pool': 0, 'offset': 0}
    tex_size = {}
    for c in t.calls:
        seq, idx, ints, fl, sp, ret = c
        name = names[idx]
        a = ints[0] if ints else 0
        if name == 'nvnMemoryPoolBuilderSetStorage':
            mp_builder[a] = (ints[1], ints[2])
        elif name == 'nvnMemoryPoolInitialize':
            if ints[1] in mp_builder:
                pool_storage[a] = mp_builder[ints[1]]
        elif name == 'nvnTextureBuilderSetDefaults':
            tb[a] = fresh()
        elif name.startswith('nvnTextureBuilder'):
            b = tb.setdefault(a, fresh())
            f = name[len('nvnTextureBuilder'):]
            if f == 'SetFlags': b['flags'] = m32(ints[1])
            elif f == 'SetFormat': b['format'] = m32(ints[1])
            elif f == 'SetTarget': b['target'] = m32(ints[1])
            elif f == 'SetLevels': b['levels'] = m32(ints[1])
            elif f == 'SetWidth': b['width'] = m32(ints[1])
            elif f == 'SetHeight': b['height'] = m32(ints[1])
            elif f == 'SetDepth': b['depth'] = m32(ints[1])
            elif f == 'SetSize1D': b['width'] = m32(ints[1])
            elif f == 'SetSize2D': b['width'], b['height'] = m32(ints[1]), m32(ints[2])
            elif f == 'SetSize3D': b['width'], b['height'], b['depth'] = m32(ints[1]), m32(ints[2]), m32(ints[3])
            elif f == 'SetStride': b['stride'] = m32(ints[1])
            elif f == 'SetSamples': b['samples'] = m32(ints[1])
            elif f == 'SetStorage': b['pool'], b['offset'] = ints[1], ints[2]
            elif f == 'SetPackagedTextureLayout':
                mem = t.mem.get(seq)
                if mem:
                    b['pkb'] = bytes(mem[0][1][:8])
            elif f == 'GetStorageSize':
                b['size'] = ret[0]
        elif name == 'nvnTextureInitialize':
            b = dict(tb[ints[1]])
            b['tex'] = ints[0]
            textures.append(b)
        elif name == 'nvnTextureGetStorageSize':
            tex_size[ints[0]] = ret[0]
    os.makedirs(out, exist_ok=True)
    json.dump({'textures': [dict(b, pk=list(b['pkb']) if b['pkb'] else None, pkb=None) for b in textures],
               'pools': {str(k): v for k, v in pool_storage.items()}, 'sizes': {str(k): v for k, v in tex_size.items()}},
              open(cache, 'w'))
    if pid <= 0:
        print('parsed %d textures (cache written)' % len(textures))
        return
    dump(pid, arena_arg, out, limit, textures, pool_storage, tex_size)


def dump(pid, arena_arg, out, limit, textures, pool_storage, tex_size):
    mem = open('/proc/%d/mem' % pid, 'rb', buffering=0)
    if arena_arg == 'auto':
        # candidates: start of every mapping >= 16 GiB; pick the one under which the first textures hold data
        cands = []
        for line in open('/proc/%d/maps' % pid):
            a, b = line.split()[0].split('-')
            if int(b, 16) - int(a, 16) >= 16 << 30:
                cands.append(int(a, 16))
        best, best_n = None, 0
        for c in cands:
            n = 0
            for b in textures[:200]:
                pool = pool_storage.get(b['pool'])
                size = tex_size.get(b['tex']) or b.get('size')
                if not pool or not size:
                    continue
                try:
                    mem.seek(c + pool[0] + b['offset'])
                    d = mem.read(min(size, 65536))
                except (OSError, ValueError, OverflowError):
                    continue
                if any(d):
                    n += 1
            print('arena candidate %x: %d textures with data' % (c, n))
            if n > best_n:
                best, best_n = c, n
        if best is None:
            raise SystemExit('no arena candidate holds texture data')
        arena = best
    else:
        arena = int(arena_arg, 16)
    n = 0
    with open(os.path.join(out, 'manifest.jsonl'), 'w') as mf, open(os.path.join(out, 'manifest.txt'), 'w') as tf:
        tf.write('# file target format flags width height depth levels samples stride has_pk pk0..pk7 size\n')
        for b in textures:
            if n >= limit:
                break
            pool = pool_storage.get(b['pool'])
            if not pool:
                continue
            size = tex_size.get(b['tex']) or b.get('size')
            if not size:
                continue
            gaddr = pool[0] + b['offset']
            try:
                mem.seek(arena + gaddr)
                data = mem.read(size)
            except (OSError, ValueError):
                continue
            if len(data) != size or not any(data):
                continue
            fn = 'tex_%d.bin' % n
            open(os.path.join(out, fn), 'wb').write(data)
            rec = {k: v for k, v in b.items() if k != 'pkb'}
            rec['pk'] = list(b['pkb']) if b['pkb'] else None
            rec['size'] = size
            rec['guest_addr'] = gaddr
            rec['file'] = fn
            mf.write(json.dumps(rec) + '\n')
            pk = b['pkb'] or bytes(8)
            tf.write('%s %d %d %d %d %d %d %d %d %d %d %s %d\n' % (
                fn, b['target'], b['format'], b['flags'], b['width'], b['height'], b['depth'], b['levels'], b['samples'],
                b['stride'], 1 if b['pkb'] else 0, ' '.join(str(x) for x in pk), size))
            n += 1
    print('wrote %d textures to %s' % (n, out))


if __name__ == '__main__':
    main()
