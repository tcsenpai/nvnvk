#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Generates the NvnVk API surface from the NVN catalogue.

Usage: gen_nvn_vk_api.py --nnheaders DIR [--main-names FILE] [--out-dir DIR] [--status-table FILE]

The catalogue (function names, kinds, parameter names) is built in memory by gen_nvn_catalog.py from the
nnheaders checkout DIR and the list of API names (default: data/nvn_main.txt); no catalogue file is stored.

Outputs (default: src/ next to tools/; --out-dir changes it, the api/ sources are read from there too):
  nvn_vk_api.h                    one declaration per NVN function, namespace NvnVk::Api
  nvn_vk_api_unimplemented.cpp    loud-failing definitions for every function with no real definition
  nvn_vk_register.inc             NvnDispatcher::Register() glue (include inside a function body)
and, only with --status-table FILE, splices the status table into FILE between the
<!-- BEGIN API TABLE --> / <!-- END API TABLE --> markers.

Status of a function is derived from the sources: a definition in api/nvn_vk_api_stubs.cpp is
"stub" (documented no-op / constant answer, nothing for the Vulkan backend to do), a definition in
any other api/*.cpp is "implemented", otherwise it is "not yet" and gets a generated definition
that logs an Error with the NVN function name and returns 0.
A trailing `// @note: text` on the definition line is copied into the table.
"""
import argparse, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_nvn_catalog

OUT = os.path.join(os.path.dirname(HERE), 'src')  # set from --out-dir in main()
NOTES = None  # --status-table

CT = {  # catalog kind -> C++ type
    'VOID': 'void', 'BOOL': 'bool', 'INT32': 'std::int32_t', 'UINT32': 'std::uint32_t',
    'INT64': 'std::int64_t', 'UINT64': 'std::uint64_t', 'FLOAT': 'float', 'ENUM': 'std::uint32_t',
    'PTR': 'std::uint64_t', 'FUNC_PTR': 'std::uint64_t', 'OBJ_PTR': 'std::uint64_t',
    'STRUCT_PTR': 'std::uint64_t', 'STRUCT_BY_VALUE': 'std::uint64_t',
}

# Signatures missing from the reconstructed headers whose meaning is clear from the name.
# [INFERENCE]: layouts guessed from sibling functions; verify against a runtime trace.
# Catalog rows with a wrong (void) return type: the real functions return a pointer.
OVERRIDES = {
    'nvnMemoryPoolBuilderGetMemory': ('PTR', [('builder', 'OBJ_PTR', 'x0')]),
    'nvnCommandBufferGetMemoryCallbackData': ('PTR', [('cmdBuf', 'OBJ_PTR', 'x0')]),
    'nvnWindowSetNumActiveTextures': ('VOID', [('window', 'OBJ_PTR', 'x0'), ('count', 'INT32', 'x1')]),
    'nvnWindowGetNumActiveTextures': ('INT32', [('window', 'OBJ_PTR', 'x0')]),
    'nvnWindowGetNumTextures': ('INT32', [('window', 'OBJ_PTR', 'x0')]),
    'nvnWindowBuilderSetNumActiveTextures': ('VOID', [('builder', 'OBJ_PTR', 'x0'), ('count', 'INT32', 'x1')]),
    'nvnWindowBuilderGetNumActiveTextures': ('INT32', [('builder', 'OBJ_PTR', 'x0')]),
    'nvnEventGetMemoryPool': ('OBJ_PTR', [('event', 'OBJ_PTR', 'x0')]),
    'nvnEventGetMemoryOffset': ('INT64', [('event', 'OBJ_PTR', 'x0')]),
    'nvnEventBuilderGetMemoryPool': ('OBJ_PTR', [('builder', 'OBJ_PTR', 'x0')]),
    'nvnEventBuilderGetMemoryOffset': ('INT64', [('builder', 'OBJ_PTR', 'x0')]),
    'nvnDeviceSetAutomaticCheckpointsByDebugGroup': ('VOID', [('device', 'OBJ_PTR', 'x0'), ('v', 'UINT64', 'x1')]),
    'nvnDeviceSetAutomaticCheckpointsEnable': ('VOID', [('device', 'OBJ_PTR', 'x0'), ('v', 'UINT64', 'x1')]),
    'nvnDeviceSetAutomaticCheckpointsMask': ('VOID', [('device', 'OBJ_PTR', 'x0'), ('v', 'UINT64', 'x1')]),
    'nvnDeviceSetAutomaticCheckpointsSamplingInterval': ('VOID', [('device', 'OBJ_PTR', 'x0'), ('v', 'UINT64', 'x1')]),
    'nvnDeviceSetCheckpointCallStacksEnable': ('VOID', [('device', 'OBJ_PTR', 'x0'), ('v', 'UINT64', 'x1')]),
    'nvnDeviceSetCheckpointMaxCallStacksDepth': ('VOID', [('device', 'OBJ_PTR', 'x0'), ('v', 'UINT64', 'x1')]),
    'nvnCommandBufferInsertCheckpointDynamic': ('VOID', [('cmdBuf', 'OBJ_PTR', 'x0'), ('a', 'UINT64', 'x1'), ('b', 'UINT64', 'x2')]),
    'nvnCommandBufferInsertCheckpointStatic': ('VOID', [('cmdBuf', 'OBJ_PTR', 'x0'), ('a', 'UINT64', 'x1'), ('b', 'UINT64', 'x2')]),
    'nvnCommandBufferOverrideSubtileSize': ('VOID', [('cmdBuf', 'OBJ_PTR', 'x0'), ('a', 'UINT64', 'x1'), ('b', 'UINT64', 'x2')]),
    'nvnCommandBufferSetCommandMemoryCallbackEnabled': ('VOID', [('cmdBuf', 'OBJ_PTR', 'x0'), ('enable', 'BOOL', 'x1')]),
    'nvnCommandBufferSetControlMemoryCallbackEnabled': ('VOID', [('cmdBuf', 'OBJ_PTR', 'x0'), ('enable', 'BOOL', 'x1')]),
    'nvnCommandBufferSetZCullZF32CompressionEnable': ('VOID', [('cmdBuf', 'OBJ_PTR', 'x0'), ('enable', 'BOOL', 'x1')]),
}


# Entry points owned by the hook layer (it hands out the thunk addresses); never registered by the glue.
NOT_REGISTERED = {'nvnBootstrapLoader', 'nvnDeviceGetProcAddress'}


def load():
    apis = json.loads(json.dumps(gen_nvn_catalog.build_catalog()[0]))  # plain lists/dicts, as the old JSON file had
    out = []
    for e in apis:
        name = e['name']
        if name in OVERRIDES:
            ret, args = OVERRIDES[name]
            args = [dict(name=n, kind=k, reg=r, ctype='') for n, k, r in args]
            sig = 'inferred'
        elif e['ret']['kind'] == 'UNKNOWN_SIG':
            ret = 'UINT64'
            args = [dict(name=f'x{i}', kind='UINT64', reg=f'x{i}', ctype='') for i in range(8)]
            sig = 'raw'
        else:
            ret = e['ret']['kind']
            args = e['args']
            sig = 'header'
        out.append(dict(name=name, obj=e['object'], ret=ret, args=args, sig=sig, ess=e['essential']))
    return out


def ident(n):
    n = re.sub(r'\W', '_', n)
    return n if n not in ('delete', 'new', 'register', 'class') else n + '_'


def decl(a, with_names=True):
    ps = []
    for i, g in enumerate(a['args']):
        ps.append(f"{CT[g['kind']]} {ident(g['name'])}_{i}" if with_names else CT[g['kind']])
    return f"{CT[a['ret']]} {a['name']}({', '.join(ps)})"


DEF_RE = re.compile(r'^(?:[A-Za-z_][\w:<> ]*?\s+\*?|[A-Z][A-Z0-9_]*\(\s*)(nvn[A-Za-z0-9]+)\s*[(,].*?(//\s*@note:\s*(.*))?$')


def scan_defs():
    impl, stub, notes = {}, {}, {}
    for fn in sorted(os.listdir(os.path.join(OUT, 'api'))):
        if not fn.endswith('.cpp'):
            continue
        for line in open(os.path.join(OUT, 'api', fn)):
            m = DEF_RE.match(line.rstrip('\n'))
            if not m or line.rstrip().endswith(';'):
                continue
            n = m.group(1)
            (stub if fn == 'nvn_vk_api_stubs.cpp' else impl)[n] = fn
            if m.group(3):
                notes[n] = m.group(3).strip()
    return impl, stub, notes


def main():
    global OUT, NOTES
    ap = argparse.ArgumentParser(description='Generate nvn_vk_api.h, nvn_vk_api_unimplemented.cpp and nvn_vk_register.inc.')
    ap.add_argument('--nnheaders', required=True, metavar='DIR', help='checkout of the nnheaders repository')
    ap.add_argument('--main-names', metavar='FILE', help='NVN API names (default: data/nvn_main.txt)')
    ap.add_argument('--out-dir', metavar='DIR', default=OUT, help='output directory, also holds api/*.cpp (default: %(default)s)')
    ap.add_argument('--status-table', metavar='FILE', help='markdown file whose API TABLE block is updated')
    args = ap.parse_args()
    OUT = args.out_dir
    NOTES = args.status_table
    gen_nvn_catalog.configure(args.nnheaders, args.main_names)
    apis = load()
    impl, stub, notes = scan_defs()
    names = {a['name'] for a in apis}
    for n in list(impl) + list(stub):
        if n not in names:
            print('WARNING: definition of unknown NVN function', n, file=sys.stderr)
    for n in set(impl) & set(stub):
        print('WARNING: defined twice (impl+stub):', n, file=sys.stderr)

    hdr = ['// Generated by tools/gen_nvn_vk_api.py from the NVN API catalogue. DO NOT EDIT.',
           '// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors',
           '// SPDX-License-Identifier: GPL-3.0-or-later',
           '//'] + gen_nvn_catalog.attribution() + [
           '//',
           '// One function per NVN API function. Arguments are plain guest values: every pointer/object/',
           '// address is a 64-bit guest address, enums are their raw 32-bit value, floats are floats.',
           '// Argument order is the NVN C order (object first); float and integer registers are mapped by',
           '// nvn_vk_register.inc. Functions the Vulkan backend does not implement yet log an Error and return 0.',
           '', '#pragma once', '', '#include <cstdint>', '', 'namespace NvnVk::Api {', '']
    cur = None
    for a in apis:
        if a['obj'] != cur:
            cur = a['obj']
            hdr.append(f'// ---- {cur} ----')
        hdr.append(f"{decl(a)};")
    hdr += ['', '} // namespace NvnVk::Api', '']
    open(os.path.join(OUT, 'nvn_vk_api.h'), 'w').write('\n'.join(hdr))

    un = ['// Generated by tools/gen_nvn_vk_api.py. DO NOT EDIT.',
          '// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors',
          '// SPDX-License-Identifier: GPL-3.0-or-later',
          '//',
          '// Function names and signatures derive from the NVN headers of nnheaders: see the attribution in nvn_vk_api.h.',
          '//',
          '// Loud-failing definitions of the NVN functions the Vulkan backend does not implement yet.',
          '', '#include "nvn_vk_api.h"', '#include "nvn_vk_log.h"', '',
          'namespace NvnVk::Api {', '']
    for a in apis:
        if a['name'] in impl or a['name'] in stub:
            continue
        un.append(f"{decl(a)} {{")
        un.append(f'    ReportNotImplemented("{a["name"]}");')
        if a['ret'] == 'FLOAT':
            un.append('    return 0.0f;')
        elif a['ret'] != 'VOID':
            un.append(f"    return static_cast<{CT[a['ret']]}>(0);")
        un.append('}')
        un.append('')
    un += ['} // namespace NvnVk::Api', '']
    open(os.path.join(OUT, 'nvn_vk_api_unimplemented.cpp'), 'w').write('\n'.join(un))

    reg = ['// Generated by tools/gen_nvn_vk_api.py. DO NOT EDIT.',
           '// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors',
           '// SPDX-License-Identifier: GPL-3.0-or-later',
           '//',
           '// Function names and signatures derive from the NVN headers of nnheaders: see the attribution in nvn_vk_api.h.',
           '//',
           '// Include inside a function body, after `#include "catalog/nvn_dispatch.h"` and',
           '// `#include "nvn_vk_api.h"`, with `using NvnVk::NvnDispatcher; using NvnVk::CallContext;`',
           '// in scope. Registers one handler per NVN function that forwards the AAPCS64 argument registers to',
           '// NvnVk::Api::<name>().', '']
    for a in apis:
        if a['name'] in NOT_REGISTERED:
            continue
        args = []
        for g in a['args']:
            r = g['reg']
            idx = int(r[1:])
            k = g['kind']
            if r[0] == 'd':
                args.append(f'c.FArg({idx})')
            elif k == 'BOOL':
                args.append(f'(c.Arg({idx}) & 0xFF) != 0')
            else:
                args.append(f'static_cast<{CT[k]}>(c.Arg({idx}))')
        call = f"NvnVk::Api::{a['name']}({', '.join(args)})"
        rk = a['ret']
        if rk == 'VOID':
            body = f'{call};'
        elif rk == 'FLOAT':
            body = f'c.SetFReturn({call});'
        elif rk == 'BOOL':
            body = f'c.SetReturn({call} ? 1 : 0);'
        else:
            body = f'c.SetReturn(static_cast<std::uint64_t>({call}));'
        unused = '' if args else '(void)c; '
        reg.append(f'NvnDispatcher::Register("{a["name"]}", [](CallContext& c) {{ {unused}{body} }});')
    open(os.path.join(OUT, 'nvn_vk_register.inc'), 'w').write('\n'.join(reg) + '\n')

    # status table
    rows = ['| Function | Object | Status | Note |', '|---|---|---|---|']
    counts = {'implemented': 0, 'stub': 0, 'not yet': 0}
    for a in apis:
        n = a['name']
        st = 'implemented' if n in impl else 'stub' if n in stub else 'not yet'
        if st == 'implemented' and notes.get(n, '').startswith('not yet:'):
            st = 'not yet'  # wired to a pluggable back end that fails loudly until milestone 2
        counts[st] += 1
        note = notes.get(n, '')
        if note.startswith('not yet:'):
            note = note[len('not yet:'):].strip()
        if a['sig'] != 'header':
            note = (note + ' ' if note else '') + f"(signature {a['sig']})"
        rows.append(f'| `{n}` | {a["obj"]} | {st} | {note} |')
    table = (f"Total {len(apis)}: implemented {counts['implemented']}, stub/n-a {counts['stub']}, "
             f"not yet {counts['not yet']}.\n\n" + '\n'.join(rows))
    if NOTES and os.path.exists(NOTES):
        txt = open(NOTES).read()
        b, e = '<!-- BEGIN API TABLE -->', '<!-- END API TABLE -->'
        if b in txt and e in txt:
            pre = txt.split(b)[0]
            post = txt.split(e)[1]
            open(NOTES, 'w').write(pre + b + '\n' + table + '\n' + e + post)
    print(counts)


if __name__ == '__main__':
    main()
