#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Builds the git history of this repository from a finished source tree: a short linear series of logical commits in dependency order,
# so that every commit is a self-consistent state (every quoted #include resolves inside the commit, the CMake files list only the
# sources that exist at that point). The working history of the project (many branches, agent merge noise) is deliberately not kept.
#
#   tools/maintainer/make_nvnvk_repo.sh [--check] <source-tree> <new-repo-dir> [--tag v0.1.0]
#
#   <source-tree>   a checkout (or export) of the finished tree, e.g. a checkout of the release tag of this repository
#   <new-repo-dir>  must not exist; a fresh repository is created there (no remote, nothing is pushed)
#   --check         only compute the commit plan and verify the include closure of every commit; creates nothing
#
# Re-running it on a checkout of a release tag reproduces the same trees (the commit dates are fixed, the identity is generic), which is
# how the series can be audited: `git rev-parse HEAD^{tree}` of the rebuilt repository equals that of the release.
# Every commit gets the identity `za-nvn contributors <noreply@invalid>` (the project the library was cut out of) and the trailer
# `Assisted-by: AI coding agents (see LEGAL.md)`.
set -euo pipefail
exec python3 - "$@" <<'PY'
import collections, os, re, shutil, subprocess, sys

IDENTITY = ("za-nvn contributors", "noreply@invalid")
TRAILER = "Assisted-by: AI coding agents (see LEGAL.md)"
BASE_EPOCH = 1792054800  # 2026-10-15T09:00:00Z; commit i is 7 minutes after commit i-1

# (key, subject, body)
COMMITS = [
 ("repo", "repo: licences, REUSE metadata, credits, CMake skeleton and pinned dependencies",
  "License texts (GPL-3.0-or-later for the code, CC0-1.0 for the semantics notes, plus the texts of the third-party licences that occur),\n"
  "REUSE.toml, CREDITS, THIRD_PARTY_NOTICES, the top-level CMake file and cmake/NvnvkDeps.cmake, which fetches Vulkan-Headers, fmt, VMA,\n"
  "SPIRV-Headers, sirit and Catch2 pinned by version and SHA-512 (offline: NVNVK_DEPS_DIR)."),
 ("diag", "diag: std-only diagnostics (critical-path trace ring, hitch detector) and the common types",
  "target nvnvk_diag: crit_trace and hitch_log. Compiled in, disabled at run time unless NVNVK_WAITLOG / NVNVK_HITCH are set."),
 ("compat", "compat: log sink, environment access, Vulkan header glue, stand-ins for the host's common/ headers",
  "NvnVk::GetEnv (the only place that reads NVNVK_* switches), the log sink, the cache-directory helpers and the four shim headers\n"
  "(common_types, logging, assert, settings) that the vendored shader recompiler includes."),
 ("catalog", "catalog: generated NVN 53.x function table and types, generators, loud-stub dispatcher, timeline",
  "include/nvnvk/nvn_api_table.inc and src/catalog/nvn_types.h generated from an nnheaders checkout (attribution and the verbatim MIT\n"
  "notice of nvn.h in the generated files), the generators and regen-check.sh, the dispatcher with loud 'not implemented' stubs for\n"
  "all 535 function names, and the call timeline."),
 ("core", "core: object model, struct table, canary sizes, Vulkan context and device selection, guest-memory seam",
  "Handles and objects, the guest struct table with its canary against the real NVN struct sizes, the Vulkan instance/device/queue\n"
  "context with VMA, the runtime that owns the objects, the Host and GuestMemory interfaces, command recording structures, and the\n"
  "leaf headers of the telemetry, pacing, watchdog and usage modules."),
 ("memory", "memory: memory pools, buffers, command buffers",
  "Memory pools (imported guest memory, mirrored and device-local), buffers, command buffer recording."),
 ("texlayout", "texture: format tables, block-linear layout (CPU, AVX2, GPU), ASTC, TIC/TSC, sampler map, depth conversion",
  "Texture layout and format conversion: block-linear (de)swizzle on the CPU, with AVX2, and as compute shaders, the ASTC decoder\n"
  "(compute, derived from the yuzu/Eden shader, upstream notice kept), TIC/TSC parsing, sampler mapping, depth conversion, and the\n"
  "generated SPIR-V of the compute shaders (tools/gen_shaders.sh)."),
 ("texbacking", "texture: guest-write tracker and registry, texture content upload, NVN texture backing",
  "mprotect-based guest write tracker, guest write registry, dirty planning, texture content upload paths and the NVN texture backing\n"
  "that keeps host textures coherent with the guest's memory, plus the texture API."),
 ("recompiler", "third_party: vendor Eden's shader recompiler (SPIR-V subset) with the sync script and the layout canary",
  "Byte-exact snapshot of Eden's src/shader_recompiler (no glsl/glasm back ends) and eight src/common headers at Eden commit\n"
  "fecc1b4ee32bc06f736f2d138680ec948cf13ab1, recorded in SYNC.md with checksums. tools/maintainer/sync-recompiler.sh re-syncs it and\n"
  "re-runs the canary. cmake/NvnvkVendoredRecompiler.cmake builds it (provider 'vendored', the default when nvnvk is the top project)."),
 ("translator", "program: SASS to SPIR-V translator adapter, NVN environment, control-section ABI, shader cache",
  "The control-section ABI, ShaderTranslatorAdapter (the one place that fills Shader::Profile / HostTranslateInfo / RuntimeInfo, with\n"
  "static_assert canaries on their size and member count), the NVN Shader::Environment, the translator with its descriptor remap, the\n"
  "shader binary cache and the used-list, and the problem reporter."),
 ("descriptors", "program: descriptor model, shader manager and program backend, program API",
  "Universal descriptor-set layout, pool resources, the shader manager with its background compile workers, the program device and\n"
  "backend, and the nvnProgram* API."),
 ("draw", "draw: executor, replay, draw path, state and command API",
  "Command replay executor with barrier planning, the draw path, render pass management, nvn state and command-buffer API functions,\n"
  "frame dump and sampler profiling."),
 ("xfb", "xfb: transform feedback and queries",
  "VK_EXT_transform_feedback with the stream-out layout decoded from the shader control section, counters and queries."),
 ("window", "window: swapchain, present, pacing, surface creation, pacing self-test",
  "Swapchain and present with frame pacing policies, surface creation from the host's window description (X11/Wayland/Win32 types),\n"
  "the nvnWindow API and the pacing self-test."),
 ("telemetry", "diag: per-frame telemetry and the stall watchdog",
  "Per-frame telemetry (frame intervals, call timings, pacing statistics) and the stall watchdog with its diagnosis dump."),
 ("api", "api: public library interface (Initialize, Call, Host, Config), device/queue/sync API, stubs",
  "include/nvnvk/nvnvk.h and config.h, src/nvnvk.cpp (Initialize, the Call hot path, counters, reports, shutdown), the device, queue,\n"
  "sync and event API functions and the documented stubs. After this commit the library is complete."),
 ("tests", "tests: unit tests, GPU tests, translator tests on hand-assembled SASS, benchmarks, synthetic data",
  "Catch2 tests (label cpu: no GPU, no game data; label gpu: Vulkan device, skipped cleanly without one), a SASS assembler for the\n"
  "translator tests, synthetic ASTC vectors with their generator, and micro benchmarks."),
 ("docs", "docs: architecture, NVN layer, shader translation, texture backing, pacing, performance, testing, hosting",
  "Architecture and design documents, the hosting guide, developer switches, licensing."),
 ("semantics", "docs: NVN semantics notes (CC0-1.0)",
  "Observed NVN behaviour (control section, handles, constant buffers, queues and sync, present) as documentation only: no code and no\n"
  "game data, dedicated to the public domain."),
 ("release", "release: README, LEGAL, CHANGELOG, CONTRIBUTING, release checks and the history builder",
  "README with status and related work, the AI-assistance disclosure (LEGAL.md), contribution policy, changelog, tools/check-release.sh\n"
  "and this script."),
]
IDX = {k: i for i, (k, _, _) in enumerate(COMMITS)}

# first matching rule wins
RULES = [
 (r'^(LICENSE|LICENSES/|REUSE\.toml|\.gitignore|CREDITS\.md|THIRD_PARTY_NOTICES\.md|cmake/NvnvkDeps\.cmake)', 'repo'),
 (r'^(CMakeLists\.txt|src/nvnvk_sources\.cmake|src/texture/texture_sources\.cmake)$', None),   # written per stage, see write_cmake()
 (r'^include/nvnvk/(types|log)\.h|^include/nvnvk/diag/|^src/diag/', 'diag'),
 (r'^src/(nvn_vk_(log|env|types|vulkan|firstuse|replay_opt))\.|^src/compat/', 'compat'),
 (r'^(tools/(gen_nvn_catalog|gen_nvn_vk_api|gen_format_table|gen_device_info|regen-check)|tools/data/|src/catalog/|'
  r'include/nvnvk/(catalog|call_context|timeline|nvn_api_table)|src/nvn_vk_api\.h|src/nvn_vk_api_unimplemented|src/nvn_vk_register\.inc|'
  r'src/nvn_vk_format_table|src/nvn_vk_device_info|src/texture_layout_formats)', 'catalog'),
 (r'^(include/nvnvk/(host|guest_memory)\.h|src/(nvn_vk_(objects|struct_table|guest_structs|real_sizes|canary|rwlock|runtime|context|'
  r'formats|vma|guest_memory|ordered_worker|commands)|window_surface)|src/nvn_vk_(pacing|telemetry|watchdog|barrier_stats|usage|'
  r'sampler_prof)\.h|src/nvn_vk_usage\.cpp)', 'core'),
 (r'^(src/(nvn_vk_memory_pool|nvn_vk_command_buffer)\.|src/api/nvn_vk_api_(common|memory)\.)', 'memory'),
 (r'^(src/texture_layout\.|src/texture/(block_linear|tex_format|tic|tsc|sampler_map|dirty_plan|depth_convert|astc|vk_compute|vk_util|'
  r'thread_pool|range_index|texture_handle|shaders/)|tools/gen_shaders|tools/gen_astc|tools/(view_texture|extract_real_textures))', 'texlayout'),
 (r'^(src/texture/(write_tracker|guest_write|hash_poll|texture_content|backing/)|src/nvn_vk_texture\.|src/api/nvn_vk_api_texture\.)', 'texbacking'),
 (r'^(third_party/|cmake/NvnvkVendoredRecompiler|tools/maintainer/sync-recompiler)', 'recompiler'),
 (r'^(src/program/(program_abi|program_spec|translator|nvn_environment|shader_translator_adapter|shader_host|shader_cache|used_list)|'
  r'src/nvn_vk_problems)', 'translator'),
 (r'^(src/program/|src/api/nvn_vk_api_program)', 'descriptors'),
 (r'^(src/nvn_vk_(draw|executor|barrier_logic|frame_dump|sampler_prof)|src/api/nvn_vk_api_(state|commands))', 'draw'),
 (r'^src/nvn_vk_xfb', 'xfb'),
 (r'^(src/nvn_vk_(window|pacing|pace_test)|src/api/nvn_vk_api_window)', 'window'),
 (r'^src/nvn_vk_(telemetry|watchdog)\.cpp', 'telemetry'),
 (r'^(include/nvnvk/(nvnvk|config)\.h|src/nvnvk\.cpp|src/nvn_vk_sync\.cpp|src/api/nvn_vk_api_(device|stubs))', 'api'),
 (r'^tests/', 'tests'),
 (r'^docs/semantics/', 'semantics'),
 (r'^(docs/|tools/README\.md)', 'docs'),
 (r'^(README\.md|LEGAL\.md|CHANGELOG\.md|CONTRIBUTING\.md|tools/check-release|tools/maintainer/make_nvnvk)', 'release'),
]

README_STUB = """<!--
SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
SPDX-License-Identifier: GPL-3.0-or-later
-->

# nvnvk

The NVN graphics API (Nintendo Switch GPU API) implemented on Vulkan, as a C++20 static library with a narrow host interface.

This is the first commit of the series; the library is assembled in dependency order and the complete README arrives with the
last commit. Licence: GPL-3.0-or-later (see LICENSES/).
"""
STUBS = {'repo': {'README.md': README_STUB}}

# CMakeLists sections: (anchor line prefix that starts the section, first commit that contains it)
CMAKE_SECTIONS = [
    (None, 'repo'),
    ('# ---- nvnvk_diag:', 'diag'),
    ('# ---- dependencies:', 'compat'),
    ('# ---- shader recompiler provider', 'recompiler'),
    ('# The recompiler-layout canary', 'translator'),
    ('if (NVNVK_BUILD_TESTS)', 'tests'),
]

inc_re = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.M)
INC_ROOTS = ['src', 'include', 'src/compat/shim', 'tests/support', 'tests/units', 'tests/gpu', 'third_party/eden-shader-recompiler',
             'src/texture', 'src/program', 'src/catalog']

def run(*cmd, cwd=None, env=None, check=True, capture=False):
    r = subprocess.run(cmd, cwd=cwd, env=env, check=check, text=True, stdout=subprocess.PIPE if capture else None)
    return r.stdout if capture else None

def list_files(root):
    out = []
    for d, ds, fs in os.walk(root):
        ds[:] = [x for x in ds if x not in ('.git', '__pycache__') and not (d == root and x in ('build', 'out'))]
        for f in fs:
            out.append(os.path.relpath(os.path.join(d, f), root))
    return sorted(out)

def assign(files):
    intended = {}
    for f in files:
        for rx, c in RULES:
            if re.match(rx, f):
                if c is not None:
                    intended[f] = IDX[c]
                break
        else:
            raise SystemExit('make_nvnvk_repo: no commit rule for ' + f)
    return intended

def include_graph(root, files):
    fs = set(files)
    g = {}
    for f in files:
        if not f.endswith(('.h', '.hpp', '.cpp', '.inc')):
            continue
        t = open(os.path.join(root, f), errors='replace').read()
        deps = set()
        for i in inc_re.findall(t):
            c = os.path.normpath(os.path.join(os.path.dirname(f), i))
            if c in fs:
                deps.add(c); continue
            for r in INC_ROOTS:
                c = os.path.normpath(os.path.join(r, i))
                if c in fs:
                    deps.add(c); break
        deps.discard(f)
        g[f] = deps
    return g

def sccs(g):
    idx, low, st, on, res, n = {}, {}, [], set(), [], [0]
    sys.setrecursionlimit(20000)
    def sc(v):
        idx[v] = low[v] = n[0]; n[0] += 1; st.append(v); on.add(v)
        for w in g.get(v, ()):
            if w not in idx:
                sc(w); low[v] = min(low[v], low[w])
            elif w in on:
                low[v] = min(low[v], idx[w])
        if low[v] == idx[v]:
            comp = []
            while True:
                w = st.pop(); on.discard(w); comp.append(w)
                if w == v: break
            res.append(comp)
    for v in list(g):
        if v not in idx: sc(v)
    return res

def plan(root):
    """file -> commit index: the intended commit, pushed later when a quoted include is only added by a later commit."""
    files = [f for f in list_files(root)]
    intended = assign(files)
    g = {f: d for f, d in include_graph(root, files).items() if f in intended}
    comps = sccs(g)
    comp_of = {v: i for i, c in enumerate(comps) for v in c}
    final = dict(intended)
    changed = True
    while changed:
        changed = False
        for c in comps:
            m = max(final[v] for v in c)
            for v in c:
                if final[v] != m: final[v] = m; changed = True
        for v, deps in g.items():
            for d in deps:
                if d in final and final[d] > final[v] and comp_of[d] != comp_of[v]:
                    final[v] = final[d]; changed = True
    return final, intended, g

def split_cmake(text):
    lines = text.split('\n')
    cuts = [0]
    for anchor, _ in CMAKE_SECTIONS[1:]:
        for i, l in enumerate(lines):
            if l.startswith(anchor):
                cuts.append(i); break
        else:
            raise SystemExit('make_nvnvk_repo: CMakeLists.txt has no section "%s"' % anchor)
    cuts.append(len(lines))
    return ['\n'.join(lines[cuts[i]:cuts[i + 1]]) + ('\n' if i + 1 < len(cuts) - 1 else '') for i in range(len(cuts) - 1)]

def cmake_for(root, ci):
    text = open(os.path.join(root, 'CMakeLists.txt')).read()
    secs = split_cmake(text)
    out = ''
    for (anchor, first), body in zip(CMAKE_SECTIONS, secs):
        if IDX[first] <= ci:
            out += body
    return out if out.endswith('\n') else out + '\n'

def filter_sources(text, exists):
    """Drops the source paths of a CMake list file that do not exist yet in this commit."""
    out = []
    for line in text.split('\n'):
        m = re.findall(r'\$\{NVNVK_SRC_DIR\}/[^\s)]+', line)
        if m:
            if line.lstrip().startswith('include('):
                if not exists(m[0].replace('${NVNVK_SRC_DIR}/', 'src/')):
                    continue
            else:
                keep = line
                for p in m:
                    if not exists(p.replace('${NVNVK_SRC_DIR}/', 'src/')):
                        keep = keep.replace(p, '')
                if keep.strip() == '' or keep.strip() in ('list(APPEND NVNVK_SOURCES )',):
                    continue
                line = keep.rstrip()
                if re.match(r'^\s+$', line):
                    continue
        out.append(line)
    return '\n'.join(out)

def write_cmake(root, dest, ci, present):
    exists = lambda p: p in present
    with open(os.path.join(dest, 'CMakeLists.txt'), 'w') as fh:
        fh.write(cmake_for(root, ci))
    for rel in ('src/texture/texture_sources.cmake', 'src/nvnvk_sources.cmake'):
        full = os.path.join(root, rel)
        if not os.path.exists(full):
            continue
        text = open(full).read()
        listed = [p.replace('${NVNVK_SRC_DIR}/', 'src/') for p in re.findall(r'\$\{NVNVK_SRC_DIR\}/[^\s)"]+', text)]
        glob = 'GLOB' in text
        if rel.endswith('texture_sources.cmake'):
            if not any(f.startswith('src/texture/') and f.endswith('.cpp') for f in present):
                continue
        elif IDX['compat'] > ci:
            continue
        os.makedirs(os.path.dirname(os.path.join(dest, rel)), exist_ok=True)
        with open(os.path.join(dest, rel), 'w') as fh:
            fh.write(filter_sources(text, exists) if not rel.endswith('texture_sources.cmake') else text)
        present.add(rel)

def check_closure(root, final, g):
    bad = []
    for f, deps in g.items():
        for d in deps:
            if final[d] > final[f]:
                bad.append((f, d))
    return bad

def main(argv):
    check = False
    tag = 'v0.1.0'
    args = []
    it = iter(argv)
    for a in it:
        if a == '--check': check = True
        elif a == '--tag': tag = next(it)
        elif a in ('-h', '--help'):
            print('usage: make_nvnvk_repo.sh [--check] <source-tree> <new-repo-dir> [--tag v0.1.0]; see the comment at the top of the script'); return 0
        else: args.append(a)
    if len(args) < 1 or (not check and len(args) != 2):
        print('usage: make_nvnvk_repo.sh [--check] <source-tree> <new-repo-dir> [--tag v0.1.0]', file=sys.stderr); return 2
    root = os.path.abspath(args[0])
    final, intended, g = plan(root)
    per = collections.defaultdict(list)
    for f, i in final.items(): per[i].append(f)
    bad = check_closure(root, final, g)
    for f, d in bad:
        print('include closure violated:', f, 'needs', d)
    for i, (k, subj, _) in enumerate(COMMITS):
        moved = sum(1 for f in per[i] if intended[f] != i)
        print('%2d %-12s %3d files%s' % (i + 1, k, len(per[i]), ('  (%d moved up by include closure)' % moved) if moved else ''))
    if bad:
        return 1
    if check:
        print('make_nvnvk_repo: plan OK, include closure holds for all %d commits' % len(COMMITS))
        return 0
    dest = os.path.abspath(args[1])
    if os.path.exists(dest):
        raise SystemExit('make_nvnvk_repo: %s already exists' % dest)
    os.makedirs(dest)
    env = dict(os.environ, GIT_AUTHOR_NAME=IDENTITY[0], GIT_AUTHOR_EMAIL=IDENTITY[1], GIT_COMMITTER_NAME=IDENTITY[0],
               GIT_COMMITTER_EMAIL=IDENTITY[1], GIT_CONFIG_GLOBAL='/dev/null', GIT_CONFIG_SYSTEM='/dev/null')
    run('git', 'init', '-q', '-b', 'main', dest, env=env)
    run('git', 'config', 'user.name', IDENTITY[0], cwd=dest, env=env)
    run('git', 'config', 'user.email', IDENTITY[1], cwd=dest, env=env)
    run('git', 'config', 'commit.gpgsign', 'false', cwd=dest, env=env)
    present = set()
    for i, (k, subj, body) in enumerate(COMMITS):
        for f in per[i]:
            src = os.path.join(root, f)
            if f in STUBS.get(k, {}):
                continue
            dst = os.path.join(dest, f)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            present.add(f)
        for f, text in STUBS.get(k, {}).items():
            with open(os.path.join(dest, f), 'w') as fh: fh.write(text)
        # a stub is replaced by the real file of a later commit
        write_cmake(root, dest, i, present)
        run('git', 'add', '-A', cwd=dest, env=env)
        e = dict(env)
        stamp = '%d +0000' % (BASE_EPOCH + 420 * i)
        e['GIT_AUTHOR_DATE'] = e['GIT_COMMITTER_DATE'] = stamp
        msg = '%s\n\n%s\n\n%s\n' % (subj, body, TRAILER)
        run('git', 'commit', '-q', '-m', msg, cwd=dest, env=e)
    # the final tree must equal the source tree (the special files come out in their final form at the last commit)
    diff = run('diff', '-rq', '--exclude=.git', '--exclude=build', '--exclude=out', root, dest, check=False, capture=True)
    if diff:
        print(diff)
        raise SystemExit('make_nvnvk_repo: the final tree differs from the source tree (see above)')
    run('git', 'tag', '-a', tag, '-m', 'nvnvk %s\n\n%s' % (tag.lstrip('v'), TRAILER), cwd=dest,
        env=dict(env, GIT_COMMITTER_DATE='%d +0000' % (BASE_EPOCH + 420 * len(COMMITS))))
    print('make_nvnvk_repo: %d commits in %s, tag %s' % (len(COMMITS), dest, tag))
    return 0

sys.exit(main(sys.argv[1:]))
PY
