#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
# SPDX-License-Identifier: GPL-3.0-or-later
#
# check-release.sh - publication-hygiene gate of the nvnvk repository.
#
#   tools/check-release.sh [--root DIR] [--strict] [--all]
#
# Scans the files of the repository (`git ls-files` inside a git work tree, every file below DIR otherwise) and fails (exit 1) on:
#   spdx.header      a text file without SPDX-FileCopyrightText / SPDX-License-Identifier lines (files annotated in REUSE.toml, LICENSES/,
#                    and the binary test vectors are exempt)
#   spdx.holder      a first-party file without the holder line `Copyright 2026 nvnvk contributors` (vendored upstream files are exempt)
#   spdx.licenses    a licence identifier used in a file whose text is missing from LICENSES/
#   identity.paths   personal names or absolute home-directory paths (/home/<user>/, /Users/<user>/)
#   forbidden.game   game data or identifiers: keys, firmware/NCA/NSP/XCI/NSO files, screenshots and other images, title ids / game names
#   forbidden.sites  names of ROM/piracy sites
#   key-material     private-key headers, key-like hexadecimal lines
#   size             files over 2 MiB
#   vendored.manifest the vendored shader recompiler differs from the checksums recorded by tools/maintainer/sync-recompiler.sh
#   boundary         an include of a host tree (core/, video_core/, ...) outside the compat shims and the vendored snapshot
#   docs.links       a markdown link to a file that does not exist; references to a private notes/ directory
#   git.authors      (git work tree only) a commit whose author/committer is not the generic identity or that lacks the Assisted-by trailer
# WARN (does not fail unless --strict): `reuse lint` is not installed, files above 512 KiB.
# Sensitive markers are assembled from fragments at run time, so this file passes its own scan. Exit status 0: no FAIL.
set -euo pipefail
NVNVK_CHECK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export NVNVK_CHECK_ROOT
exec python3 - "$@" <<'PY'
import hashlib, os, re, subprocess, sys

args = sys.argv[1:]
root = None
strict = False
show_all = False
i = 0
while i < len(args):
    if args[i] == '--root': root = args[i + 1]; i += 1
    elif args[i] == '--strict': strict = True
    elif args[i] == '--all': show_all = True
    elif args[i] in ('-h', '--help'):
        print('usage: tools/check-release.sh [--root DIR] [--strict] [--all]; see the comment at the top of the script'); sys.exit(0)
    else:
        print('check-release: unknown argument', args[i], file=sys.stderr); sys.exit(2)
    i += 1
if root is None:
    root = os.environ['NVNVK_CHECK_ROOT']
root = os.path.abspath(root)

# generic commit identities: the 0.1.0 history was made as za-nvn contributors, later commits as nvnvk contributors
IDENTS = (('za-nvn contributors', 'noreply@invalid'), ('nvnvk contributors', 'noreply@invalid'))
TRAILER = 'Assisted-by: AI coding agents (see LEGAL.md)'
HOLDER = 'Copyright 2026 nvnvk contributors'
VENDORED = 'third_party/eden-shader-recompiler/'

# markers assembled at run time
p_site = 'roms' + 'ns'
p_dir = 'swi' + 'tch[-_ ]?trans' + 'fer'
p_user = 'tcsen' + 'pai'
p_tid = '0100' + 'F4' + '3008C44000'
p_game = ('pok' + '[eé]mon|legends[ -_]?z-?a\\b')
p_home = '/ho' + 'me/'

def git(*a):
    return subprocess.run(['git', '-C', root] + list(a), check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout

in_git = os.path.isdir(os.path.join(root, '.git'))
if in_git:
    files = [f for f in git('-c', 'core.quotepath=off', 'ls-files', '-z').split('\0') if f]
else:
    files = []
    for d, ds, fs in os.walk(root):
        ds[:] = [x for x in ds if x not in ('.git', '__pycache__') and not (d == root and x in ('build', 'out'))]
        for f in fs:
            files.append(os.path.relpath(os.path.join(d, f), root))
    files.sort()
files = [f for f in files if os.path.isfile(os.path.join(root, f))]

def read(f):
    try:
        data = open(os.path.join(root, f), 'rb').read()
    except OSError:
        return None
    if b'\0' in data[:4096]:
        return None
    return data.decode('utf-8', errors='replace')

text = {}
for f in files:
    t = read(f)
    if t is not None and len(t) <= 2 * 1024 * 1024:
        text[f] = t

results = []   # (status, id, description, [hits])
def emit(status, cid, desc, hits=()):
    results.append((status, cid, desc, list(hits)))
def check(cid, desc, hits, fail='FAIL'):
    emit('PASS' if not hits else fail, cid, desc, hits)

# ---- REUSE.toml annotated paths (exempt from per-file headers) -------------------------------------------------------
import fnmatch
annotated = []
rt = os.path.join(root, 'REUSE.toml')
if os.path.exists(rt):
    body = open(rt).read()
    for m in re.finditer(r'path\s*=\s*\[(.*?)\]', body, re.S):
        annotated += re.findall(r'"([^"]+)"', m.group(1))
def is_annotated(f):
    return any(fnmatch.fnmatch(f, p) for p in annotated)

# ---- spdx.header ---------------------------------------------------------------------------------------------------
hits = []
for f, t in text.items():
    if f.startswith('LICENSES/') or is_annotated(f) or f in ('REUSE.toml',):
        continue
    head = '\n'.join(t.split('\n')[:60])
    if 'SPDX-License-Identifier:' not in head or 'SPDX-FileCopyrightText:' not in head:
        hits.append(f + ': missing SPDX-FileCopyrightText / SPDX-License-Identifier in the first 60 lines')
check('spdx.header', 'every text file carries SPDX lines (or is annotated in REUSE.toml)', hits)

# ---- spdx.holder ---------------------------------------------------------------------------------------------------
hits = []
for f, t in text.items():
    if f.startswith(('LICENSES/', VENDORED)) or is_annotated(f) or f == 'REUSE.toml':
        continue
    head = '\n'.join(t.split('\n')[:60])
    if HOLDER not in head:
        hits.append(f + ': no "' + HOLDER + '" line (first-party files use it; upstream-derived files keep the upstream block and add it)')
check('spdx.holder', 'first-party files name the holder "nvnvk contributors"', hits)

# ---- spdx.licenses -------------------------------------------------------------------------------------------------
ids = {}
for f, t in text.items():
    if f.startswith('LICENSES/') or f == 'tools/check-release.sh':
        continue
    for m in re.finditer(r'SPDX-License-Identifier:\s*([^\n]*)', t):
        raw = re.sub(r'(?:-->|\*/|\\n.*|[\'"].*)$', '', m.group(1)).strip()
        for tok in re.split(r'\s+(?:AND|OR|WITH)\s+|[()]', raw):
            tok = tok.strip()
            if re.fullmatch(r'[A-Za-z0-9.+-]+', tok):
                ids.setdefault(tok, f)
have = {os.path.basename(f)[:-4] for f in files if f.startswith('LICENSES/') and f.endswith('.txt')}
hits = ['%s (first used in %s) has no LICENSES/%s.txt' % (k, v, k) for k, v in sorted(ids.items()) if k not in have and k != 'LicenseRef-nvnvk']
check('spdx.licenses', 'every licence identifier has its text in LICENSES/ (%d identifiers)' % len(ids), hits)

# ---- identity / paths ----------------------------------------------------------------------------------------------
hits = []
home_ok = r'(?:user|username|name|you|yourname|your_name|me|runner|build|builder|docker|ubuntu|vagrant|nobody|test|testuser|foo|bar|example|dev|developer|someone|somebody|myuser)'
rx_home = re.compile(r'(?<!/boot)' + re.escape(p_home) + r'(?!' + home_ok + r'/)[A-Za-z0-9._-]+/')
rx_users = re.compile(r'/Users/(?!(?:Shared|Public|user|username|name|you|yourname|me|runner|foo|bar|example|someone)/)[A-Za-z0-9._-]+/')
rx_win = re.compile(r'[A-Za-z]:\\Users\\(?!(?:user|username|name|you|public)\\)[A-Za-z0-9._-]+\\', re.I)
for f in files:
    if re.search(p_user, f, re.I): hits.append(f + ': file name')
for f, t in text.items():
    if f == 'tools/check-release.sh': continue
    for n, line in enumerate(t.split('\n'), 1):
        if re.search(p_user, line, re.I) or rx_home.search(line) or rx_users.search(line) or rx_win.search(line):
            hits.append('%s:%d: personal name or absolute user path' % (f, n))
check('identity.paths', 'no personal names, no absolute home-directory paths', hits)

# ---- forbidden: game data, identifiers, sites ----------------------------------------------------------------------
hits = []
bad_ext = re.compile(r'\.(nsp|xci|nca|nso|nro|nsz|xcz|nrr|keys|romfs|exefs|npdm|pfs0|ncz|ips|pchtxt|png|jpe?g|gif|webp|bmp|tga|dds|ico|icns|mp4|webm|mkv|ogg|wav|mp3|pdf)$', re.I)
for f in files:
    if bad_ext.search(f) or re.search(r'(^|/)(prod|title|dev)\.keys$', f):
        hits.append(f + ': file type of game data / media (images and media are not accepted in this repository)')
rx_game = re.compile('(?:' + p_tid + '|' + p_game + ')', re.I)
for f, t in text.items():
    if f == 'tools/check-release.sh': continue
    for n, line in enumerate(t.split('\n'), 1):
        if rx_game.search(line):
            hits.append('%s:%d: game title / title id' % (f, n))
check('forbidden.game', 'no game data, no game identifiers, no media files', hits)
rx_site = re.compile('(?:' + p_site + '|' + p_dir + ')', re.I)
hits = []
for f in files:
    if rx_site.search(f): hits.append(f + ': file name')
for f, t in text.items():
    if f == 'tools/check-release.sh': continue
    for n, line in enumerate(t.split('\n'), 1):
        if rx_site.search(line): hits.append('%s:%d: site marker' % (f, n))
check('forbidden.sites', 'no names of ROM / piracy sites', hits)

# ---- key material --------------------------------------------------------------------------------------------------
hits = []
rx_hex = re.compile(r'^\s*(?:[0-9a-fA-F]{32,64}|[A-Za-z_][A-Za-z0-9_]*\s*=\s*[0-9A-Fa-f]{32,})\s*$')
for f, t in text.items():
    if f == 'tools/check-release.sh': continue
    for n, line in enumerate(t.split('\n'), 1):
        if rx_hex.match(line) or re.search(r'-----BEGIN (?:[A-Z]+ )*PRIVATE KEY(?: BLOCK)?-----', line):
            hits.append('%s:%d: key-like line' % (f, n))
check('key-material', 'no private keys or key-like hexadecimal lines', hits)

# ---- size ----------------------------------------------------------------------------------------------------------
big, mid = [], []
for f in files:
    s = os.path.getsize(os.path.join(root, f))
    if s > 2 * 1024 * 1024: big.append('%s: %d bytes' % (f, s))
    elif s > 512 * 1024: mid.append('%s: %d bytes' % (f, s))
check('size', 'no file over 2 MiB', big)
if mid: emit('WARN', 'size.large', 'files over 512 KiB', mid)

# ---- vendored snapshot ----------------------------------------------------------------------------------------------
man = os.path.join(root, VENDORED, 'MANIFEST.sha256')
if os.path.exists(man):
    hits = []
    listed = set()
    for line in open(man):
        parts = line.rstrip('\n').split('  ', 1)
        if len(parts) != 2: continue
        digest, rel = parts
        listed.add(rel)
        p = os.path.join(root, VENDORED, rel)
        if not os.path.exists(p): hits.append(rel + ': listed but missing')
        elif hashlib.sha256(open(p, 'rb').read()).hexdigest() != digest: hits.append(rel + ': modified (the snapshot must stay byte-identical to upstream)')
    for f in files:
        if f.startswith(VENDORED + 'shader_recompiler/') or f.startswith(VENDORED + 'common/'):
            if f[len(VENDORED):] not in listed: hits.append(f + ': not in MANIFEST.sha256')
    check('vendored.manifest', 'the vendored shader recompiler matches MANIFEST.sha256 (%d files)' % len(listed), hits)
else:
    emit('SKIP', 'vendored.manifest', 'no vendored snapshot in this tree')

# ---- boundary: no includes of host trees ---------------------------------------------------------------------------
forbidden = re.compile(r'^(core|common|video_core|hid_core|audio_core|network|frontend_common|qt_common|input_common[^/]*|yuzu[^/]*|dynarmic)/')
inc = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.M)
hits = []
count = 0
for f, t in text.items():
    if not f.endswith(('.h', '.hpp', '.cpp', '.cc', '.inc')): continue
    if f.startswith(VENDORED) or f.startswith('src/compat/shim/'): continue
    count += 1
    for m in inc.finditer(t):
        if forbidden.match(m.group(1)):
            hits.append('%s:%d: includes host header <%s>' % (f, t.count('\n', 0, m.start()) + 1, m.group(1)))
check('boundary', 'first-party sources include no header of a host tree (%d files)' % count, hits)

# ---- docs --------------------------------------------------------------------------------------------------------
hits = []
link = re.compile(r'\]\(([^)#\s]+)(#[^)]*)?\)')
for f, t in text.items():
    if f.endswith('.md'):
        for m in link.finditer(t):
            tgt = m.group(1)
            if re.match(r'^[a-z]+:', tgt) or tgt.startswith('mailto:'): continue
            p = os.path.normpath(os.path.join(os.path.dirname(f), tgt))
            if not os.path.exists(os.path.join(root, p)):
                hits.append('%s:%d: dead link %s' % (f, t.count('\n', 0, m.start()) + 1, tgt))
    if f.endswith(('.md', '.h', '.cpp', '.py', '.sh', '.cmake', '.txt')) and f != 'tools/check-release.sh' and not f.startswith(VENDORED):
        for n, line in enumerate(t.split('\n'), 1):
            if re.search(r'(?<![A-Za-z_/.-])notes/[A-Za-z0-9_.-]+\.md', line):
                hits.append('%s:%d: reference to a private notes/ directory' % (f, n))
check('docs.links', 'markdown links resolve, no references to private notes', hits)

# ---- git authors and trailers ---------------------------------------------------------------------------------------
if in_git:
    hits = []
    log = git('log', '--format=%H%x1f%an%x1f%ae%x1f%cn%x1f%ce%x1f%B%x1e').split('\x1e')
    n = 0
    for rec in log:
        rec = rec.strip('\n')
        if not rec: continue
        h, an, ae, cn, ce, body = rec.split('\x1f', 5)
        n += 1
        if (an, ae) not in IDENTS or (cn, ce) not in IDENTS: hits.append('%s: author/committer %s <%s> / %s <%s>' % (h[:10], an, ae, cn, ce))
        if TRAILER not in body: hits.append(h[:10] + ': missing trailer "' + TRAILER + '"')
    check('git.authors', 'every commit has the generic identity and the Assisted-by trailer (%d commits)' % n, hits)
else:
    emit('SKIP', 'git.authors', 'not a git work tree')

# ---- optional tools -------------------------------------------------------------------------------------------------
if subprocess.run(['sh', '-c', 'command -v reuse >/dev/null 2>&1']).returncode == 0:
    r = subprocess.run(['reuse', '--root', root, 'lint'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    check('reuse.lint', 'reuse lint', [] if r.returncode == 0 else r.stdout.strip().split('\n')[-15:])
else:
    emit('WARN', 'reuse.lint', 'reuse is not installed: `reuse lint` not run (the SPDX checks above cover headers and licence texts)')

# ---- report ------------------------------------------------------------------------------------------------------
limit = None if show_all else 15
counts = {'PASS': 0, 'FAIL': 0, 'WARN': 0, 'SKIP': 0}
for status, cid, desc, hits in results:
    counts[status] += 1
    print('%-4s %-18s %s' % (status, cid, desc))
    for h in (hits if limit is None else hits[:limit]):
        print('       ' + h)
    if limit is not None and len(hits) > limit:
        print('       ... %d more (use --all)' % (len(hits) - limit))
print('check-release: PASS=%d FAIL=%d WARN=%d SKIP=%d' % (counts['PASS'], counts['FAIL'], counts['WARN'], counts['SKIP']))
sys.exit(1 if counts['FAIL'] or (strict and counts['WARN']) else 0)
PY
