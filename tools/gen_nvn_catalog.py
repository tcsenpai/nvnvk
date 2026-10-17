#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Generate the NVN API catalogue (X-macro table) and the C++ type header of nvnvk.

Usage
  gen_nvn_catalog.py --nnheaders DIR [--main-names FILE] [--out-types FILE] [--out-table FILE]
                     [--emit-json FILE] [--emit-notes DIR]

Inputs
  --nnheaders DIR   checkout of the nnheaders repository (https://github.com/open-ead/nnheaders). Read only; nothing
                    of it is copied into this repository. Files used, below DIR/include/nvn/:
                    nvn.h, nvn_FuncPtrBase.h, nvn_FuncPtrInline.h, nvn_CppMethods.h, nvn_Cpp.h,
                    nvn_CppFuncPtrBase.h, nvn_DeviceConstantsNX.h
  --main-names FILE the 535 NVN API names the game actually references (order is kept; function names are
                    interoperability facts: the strings applications pass to nvnDeviceGetProcAddress).
                    Default: data/nvn_main.txt next to this script.

Outputs (all deterministic, rerunning rewrites byte-identical files)
  --out-table FILE  X-macro NVN_API(name, ret, object, args...)  default: ../include/nvnvk/nvn_api_table.inc
  --out-types FILE  structs / enums / size constants             default: ../src/catalog/nvn_types.h
  --emit-json FILE  (opt-in) the full machine-readable catalogue, for inspection only: gen_nvn_vk_api.py builds
                    the same catalogue in memory
  --emit-notes DIR  (opt-in) nvn_objects.md, nvn_api_groups.md, nvn_missing_from_headers.md analysis tables

Signature sources, in order of trust:
  c_inline    nvn_FuncPtrInline.h (full C signature with parameter names)
  cpp_typedef nvn_Cpp.h `typedef R (*XFunc)(args)` (C++ spelling, names lost)
  cpp_decl    nvn_Cpp.h class method declaration whose definition is commented out
  bootstrap   nvnBootstrapLoader from nvn_FuncPtrBase.h
  unknown     not in any header (the game's NVN is newer): UNKNOWN_SIG + guess
  observed    vendor interop names (`*NVX`) that are in no header and not in nvn_main.txt, appended after its names: the
              signature was read from what a real driver does with its registers (INTEROP_OBSERVED below)
"""
import argparse
import json
import re
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
PKG = TOOLS.parent  # repository root
SPDX_HEADER = ('// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors\n'
               '// SPDX-License-Identifier: GPL-3.0-or-later\n')

HDR = None    # <nnheaders>/include/nvn, set by configure()
NAMES = None  # list file of NVN API names, set by configure()


def configure(nnheaders, main_names=None):
    """Point the parser at an nnheaders checkout and the list of API names (shared with gen_nvn_vk_api.py)."""
    global HDR, NAMES
    HDR = Path(nnheaders) / 'include' / 'nvn'
    if not (HDR / 'nvn.h').is_file():
        sys.exit('gen_nvn_catalog: %s/nvn.h not found: --nnheaders must be a checkout of nnheaders' % HDR)
    NAMES = Path(main_names) if main_names else TOOLS / 'data' / 'nvn_main.txt'

# --------------------------------------------------------------------------------------
# Object model
# --------------------------------------------------------------------------------------
# (token, C name stem, category)
OBJECT_LIST = [
    ('DEVICE', 'Device', 'object'),
    ('DEVICE_BUILDER', 'DeviceBuilder', 'builder'),
    ('QUEUE', 'Queue', 'object'),
    ('QUEUE_BUILDER', 'QueueBuilder', 'builder'),
    ('COMMAND_BUFFER', 'CommandBuffer', 'object'),
    ('MEMORY_POOL', 'MemoryPool', 'object'),
    ('MEMORY_POOL_BUILDER', 'MemoryPoolBuilder', 'builder'),
    ('BUFFER', 'Buffer', 'object'),
    ('BUFFER_BUILDER', 'BufferBuilder', 'builder'),
    ('TEXTURE', 'Texture', 'object'),
    ('TEXTURE_BUILDER', 'TextureBuilder', 'builder'),
    ('TEXTURE_VIEW', 'TextureView', 'view'),
    ('SAMPLER', 'Sampler', 'object'),
    ('SAMPLER_BUILDER', 'SamplerBuilder', 'builder'),
    ('TEXTURE_POOL', 'TexturePool', 'object'),
    ('SAMPLER_POOL', 'SamplerPool', 'object'),
    ('PROGRAM', 'Program', 'object'),
    ('SYNC', 'Sync', 'object'),
    ('EVENT', 'Event', 'object'),
    ('EVENT_BUILDER', 'EventBuilder', 'builder'),
    ('WINDOW', 'Window', 'object'),
    ('WINDOW_BUILDER', 'WindowBuilder', 'builder'),
    ('BLEND_STATE', 'BlendState', 'state'),
    ('COLOR_STATE', 'ColorState', 'state'),
    ('DEPTH_STENCIL_STATE', 'DepthStencilState', 'state'),
    ('MULTISAMPLE_STATE', 'MultisampleState', 'state'),
    ('POLYGON_STATE', 'PolygonState', 'state'),
    ('CHANNEL_MASK_STATE', 'ChannelMaskState', 'state'),
    ('VERTEX_ATTRIB_STATE', 'VertexAttribState', 'state'),
    ('VERTEX_STREAM_STATE', 'VertexStreamState', 'state'),
]
OBJ_BY_STEM = {stem: (tok, cat) for tok, stem, cat in OBJECT_LIST}
OBJ_BY_TOKEN = {tok: (stem, cat) for tok, stem, cat in OBJECT_LIST}
OBJ_STEMS_LONGEST_FIRST = sorted(OBJ_BY_STEM, key=len, reverse=True)
BUILDER_OF = {  # object -> its builder (Initialize takes the builder)
    'Device': 'DeviceBuilder', 'Queue': 'QueueBuilder', 'MemoryPool': 'MemoryPoolBuilder',
    'Buffer': 'BufferBuilder', 'Texture': 'TextureBuilder', 'Sampler': 'SamplerBuilder',
    'Event': 'EventBuilder', 'Window': 'WindowBuilder',
}
OBJECT_ORDER = [stem for _, stem, _ in OBJECT_LIST]


def split_name(name):
    """nvnTextureBuilderSetSize2D -> ('TextureBuilder', 'SetSize2D'); nvnBootstrapLoader -> (None, ..)."""
    s = name[3:]
    for stem in OBJ_STEMS_LONGEST_FIRST:
        if s.startswith(stem) and len(s) > len(stem) and s[len(stem)].isupper():
            return stem, s[len(stem):]
    return None, s


# --------------------------------------------------------------------------------------
# Header parsing
# --------------------------------------------------------------------------------------
def read(name):
    return (HDR / name).read_text()


def norm(t):
    t = ' '.join(t.split())
    t = re.sub(r'\s*\*', '*', t)
    t = t.replace('*const', '* const').replace('*,', '*,')
    return t.strip()


def strip_comments(t):
    t = re.sub(r'/\*.*?\*/', '', t, flags=re.S)
    return re.sub(r'//[^\n]*', '', t)


def parse_nvn_h():
    t = read('nvn.h')
    aliases = OrderedDict()  # name -> underlying C type
    for m in re.finditer(r'^typedef\s+([A-Za-z_][\w \*]*?)\s+(NVN\w+);', t, re.M):
        aliases[m.group(2)] = norm(m.group(1))
    structs = OrderedDict()  # name -> list of (ctype, fname, array)
    for m in re.finditer(r'typedef struct\s*\{(.*?)\}\s*(NVN\w+);', t, re.S):
        body = strip_comments(m.group(1))
        fields = []
        for f in body.split(';'):
            f = ' '.join(f.split())
            if not f:
                continue
            fm = re.match(r'(.*?)(\w+)(?:\[(\w+)\])?$', f)
            fields.append((norm(fm.group(1)), fm.group(2), fm.group(3)))
        structs[m.group(2)] = fields
    enums = OrderedDict()  # name -> list of (enumerator, value-text)
    for m in re.finditer(r'typedef enum\s*\{(.*?)\}\s*(NVN\w+);', t, re.S):
        body = strip_comments(m.group(1))
        ents = []
        for e in body.split(','):
            e = ' '.join(e.split())
            if not e:
                continue
            em = re.match(r'(\w+)\s*=\s*(\S+)$', e)
            ents.append((em.group(1), em.group(2)))
        enums[m.group(2)] = ents
    return aliases, structs, enums


def split_params(s):
    out, depth, cur = [], 0, ''
    for ch in s:
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
        if ch == ',' and depth == 0:
            out.append(cur)
            cur = ''
        else:
            cur += ch
    if cur.strip():
        out.append(cur)
    return [' '.join(p.split()) for p in out if p.strip() and p.strip() != 'void']


def parse_c_inline():
    t = strip_comments(read('nvn_FuncPtrInline.h'))
    fns = OrderedDict()
    for m in re.finditer(r'static inline\s+([^;{]*?)\s*\b(nvn\w+)\(([^)]*)\)\s*\{', t, re.S):
        ret = norm(m.group(1))
        params = []
        for p in split_params(m.group(3)):
            pm = re.match(r'(.*?)(\w+)$', p)
            params.append((norm(pm.group(1)), pm.group(2)))
        fns[m.group(2)] = (ret, params)
    return fns


def parse_cpp_typedefs():
    t = strip_comments(read('nvn_Cpp.h'))
    out = OrderedDict()
    for m in re.finditer(r'typedef\s+([^;(]*?)\(\*(\w+)Func\)\s*\(([^;]*?)\);', t, re.S):
        out['nvn' + m.group(2)] = (norm(m.group(1)), [norm(p) for p in split_params(m.group(3))])
    return out


def parse_cpp_class_decls():
    """Method declarations inside the class bodies of nvn_Cpp.h: {(Class, Method): (ret, params)}."""
    # Keep the contents of /* ... */ blocks: the interesting declarations are commented out ("from dark2").
    t = re.sub(r'//[^\n]*', '', read('nvn_Cpp.h'))
    t = t.replace('/*', '').replace('*/', '')
    out = {}
    for cm in re.finditer(r'\n(?:class|struct) (\w+) \{(.*?)\n\};', t, re.S):
        for mm in re.finditer(r'^\s+([A-Za-z_][\w:<>\*& ]*?)\s+(\w+)\(([^)]*)\)( const)?;', cm.group(2), re.M):
            out[(cm.group(1), mm.group(2))] = (norm(mm.group(1)), [norm(p) for p in split_params(mm.group(3))])
    return out


def parse_device_constants():
    t = read('nvn_DeviceConstantsNX.h')
    return [(m.group(1), int(m.group(2))) for m in re.finditer(r'#define NVN_DEVICE_(\w+) (-?\d+)', t)]


# --------------------------------------------------------------------------------------
# Type classification (AAPCS64 oriented)
# --------------------------------------------------------------------------------------
class Types:
    def __init__(self, aliases, structs, enums):
        self.aliases, self.structs, self.enums = aliases, structs, enums
        self.opaque = {n for n, f in structs.items() if len(f) == 1 and f[0][1] == 'reserved'}
        self.placeholder = {n for n, f in structs.items() if len(f) == 1 and f[0][1] == 'dummy'}
        self.cpp_only_enums = set()
        for m in re.finditer(r'\nstruct (\w+) \{\s*enum Enum \{', strip_comments(read('nvn_Cpp.h'))):
            c = 'NVN' + m.group(1)[0].lower() + m.group(1)[1:]
            if c not in enums:
                self.cpp_only_enums.add(c)
        self.cpp_only_structs = {'NVNshaderDataExt'}

    def struct_size(self, name):
        sz = 0
        for ct, _, arr in self.structs[name]:
            n = int(arr, 0) if arr else 1
            sz += n * self.scalar_size(ct)
        return sz

    @staticmethod
    def scalar_size(ct):
        ct = ct.replace('const ', '').strip()
        if ct.endswith('*'):
            return 8
        return {'char': 1, 'unsigned char': 1, 'uint8_t': 1, 'int': 4, 'uint32_t': 4, 'float': 4,
                'uint64_t': 8, 'int64_t': 8, 'size_t': 8, 'ptrdiff_t': 8,
                'NVNbufferAddress': 8}[ct]

    def classify(self, ctype, is_ret=False):
        """Return the AAPCS64 kind token for a C type spelled as in the NVN headers."""
        t = norm(ctype)
        t = re.sub(r'^const ', '', t)
        t = re.sub(r' const$', '', t)
        if t == 'void':
            return 'VOID'
        if '*' in t:
            base = t.replace('const ', '').strip()
            if base.count('*') > 1:
                return 'PTR'  # array of pointers
            base = base[:-1].strip()
            if base.startswith('PFN'):
                return 'FUNC_PTR'
            if base in self.opaque:
                return 'OBJ_PTR'
            if base in self.structs or base in self.cpp_only_structs:
                return 'STRUCT_PTR'
            return 'PTR'
        if t.startswith('PFN'):
            return 'FUNC_PTR'
        if t in ('NVNnativeWindow', 'NVNsubroutineLinkageMapPtr'):
            return 'PTR'  # typedef void*
        if t == 'float':
            return 'FLOAT'
        if t == 'NVNboolean':
            return 'BOOL'
        if t in self.enums or t in self.cpp_only_enums:
            return 'ENUM'
        if t in ('int', 'int32_t', 'NVNdebugDomainId', 'NVNstorageClass'):
            return 'INT32'
        if t == 'uint32_t':
            return 'UINT32'
        if t in ('int64_t', 'ptrdiff_t'):
            return 'INT64'
        if t in ('uint64_t', 'size_t', 'NVNbufferAddress', 'NVNtextureAddress', 'NVNtextureHandle',
                 'NVNimageHandle', 'NVNcommandHandle'):
            return 'UINT64'
        if t in self.structs:
            return 'STRUCT_BY_VALUE'
        raise ValueError('cannot classify type %r' % ctype)

    def cpp_to_c(self, t):
        """Translate a nvn_Cpp.h spelling to the equivalent NVN C spelling."""
        t = norm(t)
        const = t.startswith('const ')
        t = re.sub(r'^const ', '', t)
        ptr = ''
        while t.endswith('*'):
            ptr += '*'
            t = t[:-1].strip()
        t = t.replace('::Enum', '')
        if t.startswith('NVN') or t in ('int', 'float', 'void', 'int64_t', 'uint32_t', 'uint64_t',
                                        'size_t', 'ptrdiff_t', 'int32_t'):
            c = t
        else:
            c = 'NVN' + t[0].lower() + t[1:]
        return ('const ' if const else '') + c + ptr


def aapcs64_assign(kinds):
    """x/d register or stack slot for each argument kind (all NVN args fit one 8-byte slot)."""
    ngrn = nsrn = nstack = 0
    regs = []
    for k in kinds:
        if k == 'FLOAT':
            if nsrn < 8:
                regs.append('d%d' % nsrn)
                nsrn += 1
                continue
        else:
            if ngrn < 8:
                regs.append('x%d' % ngrn)
                ngrn += 1
                continue
        regs.append('stack+0x%x' % (8 * nstack))
        nstack += 1
    return regs


# --------------------------------------------------------------------------------------
# Names missing from every header: hand-curated inference
# --------------------------------------------------------------------------------------
# name: (guess return C type, [guess arg C types after x0 object], nearest neighbour, note)
UNKNOWN_GUESS = {
    'nvnCommandBufferBindUniformBuffersDeferred': (
        'void', ['NVNshaderStage', 'int', 'int', 'const NVNbufferRange*'], 'nvnCommandBufferBindUniformBuffers',
        'newer "Deferred" variant: same shape as the plural bind; the array is probably read at submit time rather than recorded, so the host must copy or resolve it lazily'),
    'nvnCommandBufferBindStorageBuffersDeferred': (
        'void', ['NVNshaderStage', 'int', 'int', 'const NVNbufferRange*'], 'nvnCommandBufferBindStorageBuffers',
        'newer "Deferred" variant of BindStorageBuffers (see BindUniformBuffersDeferred)'),
    'nvnCommandBufferBindTexturesDeferred': (
        'void', ['NVNshaderStage', 'int', 'int', 'const NVNtextureHandle*'], 'nvnCommandBufferBindTextures',
        'newer "Deferred" variant of BindTextures (see BindUniformBuffersDeferred)'),
    'nvnCommandBufferBindImagesDeferred': (
        'void', ['NVNshaderStage', 'int', 'int', 'const NVNimageHandle*'], 'nvnCommandBufferBindImages',
        'newer "Deferred" variant of BindImages (see BindUniformBuffersDeferred)'),
    'nvnCommandBufferBindSeparateTexturesDeferred': (
        'void', ['NVNshaderStage', 'int', 'int', 'const NVNseparateTextureHandle*'], 'nvnCommandBufferBindSeparateTextures',
        'newer "Deferred" variant of BindSeparateTextures (see BindUniformBuffersDeferred)'),
    'nvnCommandBufferBindSeparateSamplersDeferred': (
        'void', ['NVNshaderStage', 'int', 'int', 'const NVNseparateSamplerHandle*'], 'nvnCommandBufferBindSeparateSamplers',
        'newer "Deferred" variant of BindSeparateSamplers (see BindUniformBuffersDeferred)'),
    'nvnCommandBufferInsertCheckpointDynamic': (
        'void', ['const char*'], 'nvnCommandBufferInsertDebugMarker',
        'debug checkpoint marker with a dynamic (string) payload; no rendering effect'),
    'nvnCommandBufferInsertCheckpointStatic': (
        'void', ['const char*'], 'nvnCommandBufferInsertDebugMarkerStatic',
        'debug checkpoint marker with a static (string literal) payload; no rendering effect'),
    'nvnCommandBufferOverrideSubtileSize': (
        'void', ['int', 'int'], 'nvnCommandBufferSetTiledCacheTileSize',
        'tiled-cache sub-tile size override (GPU performance hint); no Vulkan equivalent'),
    'nvnCommandBufferSetCommandMemoryCallbackEnabled': (
        'void', ['NVNboolean'], 'nvnCommandBufferSetMemoryCallback',
        'enable/disable the command-memory-exhausted callback; the host recorder does not consume guest command memory'),
    'nvnCommandBufferSetControlMemoryCallbackEnabled': (
        'void', ['NVNboolean'], 'nvnCommandBufferSetMemoryCallback',
        'enable/disable the control-memory-exhausted callback; the host recorder does not consume guest control memory'),
    'nvnCommandBufferSetProvokingVertexMode': (
        'void', ['int'], 'nvnCommandBufferSetPrimitiveRestart',
        'provoking-vertex mode (first/last); arg is an enum newer than the headers. Maps to VK_EXT_provoking_vertex'),
    'nvnCommandBufferSetZCullZF32CompressionEnable': (
        'void', ['NVNboolean'], 'nvnCommandBufferSetRasterizerDiscard',
        'ZCull ZF32 compression toggle (hardware hint); no Vulkan equivalent'),
    'nvnDeviceSetAutomaticCheckpointsByDebugGroup': (
        'void', ['NVNboolean'], 'nvnDeviceSetIntermediateShaderCache', 'debug-only checkpoint configuration'),
    'nvnDeviceSetAutomaticCheckpointsEnable': (
        'void', ['NVNboolean'], 'nvnDeviceSetIntermediateShaderCache', 'debug-only checkpoint configuration'),
    'nvnDeviceSetAutomaticCheckpointsMask': (
        'void', ['uint32_t'], 'nvnDeviceSetIntermediateShaderCache', 'debug-only checkpoint configuration (bitmask)'),
    'nvnDeviceSetAutomaticCheckpointsSamplingInterval': (
        'void', ['int'], 'nvnDeviceSetIntermediateShaderCache', 'debug-only checkpoint configuration'),
    'nvnDeviceSetCheckpointCallStacksEnable': (
        'void', ['NVNboolean'], 'nvnDeviceSetIntermediateShaderCache', 'debug-only checkpoint configuration'),
    'nvnDeviceSetCheckpointMaxCallStacksDepth': (
        'void', ['int'], 'nvnDeviceSetIntermediateShaderCache', 'debug-only checkpoint configuration'),
    'nvnEventBuilderGetMemoryOffset': (
        'ptrdiff_t', [], 'nvnBufferBuilderGetMemoryOffset',
        'newer split of nvnEventBuilderGetStorage(builder, int64_t* offset) -> pool: returns the offset (likely ptrdiff_t/int64)'),
    'nvnEventBuilderGetMemoryPool': (
        'const NVNmemoryPool*', [], 'nvnBufferBuilderGetMemoryPool',
        'newer split of nvnEventBuilderGetStorage: returns the memory pool set by SetStorage'),
    'nvnEventGetMemoryOffset': (
        'ptrdiff_t', [], 'nvnTextureGetMemoryOffset', 'returns the byte offset of the event within its memory pool'),
    'nvnEventGetMemoryPool': (
        'const NVNmemoryPool*', [], 'nvnTextureGetMemoryPool', 'returns the memory pool backing the event'),
    'nvnProgramGetSubtileSize': (
        'void', ['int*', 'int*'], 'nvnProgramSetShaders',
        'tiled-cache sub-tile size query (width/height out-params, or a packed int return); GPU performance hint, safe to stub'),
    'nvnSyncCreateGLSync': (
        'void*', [], 'nvnSyncInitialize', 'OpenGL interop: creates a GLsync from an NVNsync; unused on Switch, stub returning NULL'),
    'nvnSyncInitializeFromFencedGLSync': (
        'NVNboolean', ['NVNdevice*', 'void*'], 'nvnSyncInitialize', 'OpenGL interop: initialize a sync from a GLsync; unused on Switch, stub returning false'),
    'nvnTextureBuilderGetViewOffset': (
        'ptrdiff_t', ['const NVNtextureView*'], 'nvnTextureGetViewOffset',
        'builder-side twin of nvnTextureGetViewOffset(texture, view): byte offset of a view within the described storage'),
    'nvnWindowBuilderGetNumActiveTextures': (
        'int', [], 'nvnWindowBuilderGetNumTextures', 'getter for the number of active swapchain textures set by SetNumActiveTextures'),
    'nvnWindowBuilderSetNumActiveTextures': (
        'void', ['int'], 'nvnWindowBuilderSetPresentInterval', 'sets how many of the SetTextures() entries are actively cycled (newer NVN)'),
    'nvnWindowGetNumActiveTextures': (
        'int', [], 'nvnWindowGetPresentInterval', 'getter for the active swapchain texture count'),
    'nvnWindowGetNumTextures': (
        'int', [], 'nvnWindowBuilderGetNumTextures', 'getter for the total swapchain texture count given at Initialize'),
    'nvnWindowSetNumActiveTextures': (
        'void', ['int'], 'nvnWindowSetPresentInterval', 'changes the number of actively cycled swapchain textures at runtime (newer NVN)'),
}

# --------------------------------------------------------------------------------------
# Vendor interop names (NVX) in no header: signatures observed from a real driver
# --------------------------------------------------------------------------------------
# Media libraries resolve these through nvnDeviceGetProcAddress next to the 535 regular names. The signatures were read
# from the register use of a real NVN 16.2 driver (which argument registers it reads, where it stores, what it returns)
# and from traced calls; the NvRm types are the platform's own resource-manager structures, opaque here (void*).
# name: (return C type, [(argument C type, name) ...], note)
INTEROP_OBSERVED = OrderedDict([
    ('nvnTextureGetNvRmSurfaceNVX', (
        'void', [('const NVNtexture*', 'texture'), ('const void*', 'reserved'), ('void*', 'surface')],
        'observed: fills a 0x58-byte NvRmSurface (x1 is not read by the driver; traced callers pass NULL)')),
    ('nvnSyncGetNvRmSyncNVX', (
        'NVNboolean', [('const NVNsync*', 'sync'), ('void*', 'nvrm_sync')],
        'observed: exports the sync as an NvRmSync object of the platform library')),
    ('nvnSyncInitializeFromNvRmSyncNVX', (
        'NVNboolean', [('NVNsync*', 'sync'), ('NVNdevice*', 'device'), ('const void*', 'nvrm_sync')],
        'observed: imports the syncpoint fences of an NvRmSync object')),
])

# --------------------------------------------------------------------------------------
# Essentialness for a first rendered frame
# --------------------------------------------------------------------------------------
# level: CORE   - needed for the first rendered frame
#        OPTIONAL - needed for some content; implement when a trace shows the game uses it
#        STUB   - safe to no-op / return a default (debug, tooling, hardware hints)
STUB_RULES = [
    (r'^(Set(Debug)?Label|SetDebugLabel|GetDebugID)$', 'debug label / id (tooling only)'),
    (r'Debug(Marker|Group|Callback|Database|Domain)|DebuggerAttached', 'debug marker / group / callback (tooling only)'),
    (r'Checkpoint', 'debug checkpoint (tooling only)'),
    (r'^GetTotal\w+MemoryUsed$|^ResetMemoryUsageCounts$', 'queue memory statistics (diagnostics only)'),
    (r'^GetError$', 'queue error query (return "no error")'),
    (r'TiledCache|Subtile|ZCull|ColorReduction|StencilCullCriteria|SubpixelPrecisionBias',
     'tiled GPU / hardware performance hint, no Vulkan equivalent'),
    (r'ConservativeRaster|PostDepthCoverage|FragmentCoverage|CoverageModulation|ViewportSwizzle',
     'rare NV-specific rasterizer feature'),
    (r'^(SetIntermediateShaderCache|RegisterFastClear\w+)$', 'optimization hint, no functional effect'),
    (r'^(AddCommandMemory|AddControlMemory|Set\w*MemoryCallback\w*|GetMemoryCallback\w*)$',
     'host recorder does not consume guest command/control memory'),
    (r'GLSync', 'OpenGL interop, unused on Switch'),
]
OPTIONAL_RULES = [
    (r'TransformFeedback', 'transform feedback (only some content)'),
    (r'DispatchCompute|BindStorageBuffer|BindImage|StorageBuffersDeferred|ImagesDeferred|^Set(Patch|Inner|Outer)\w*',
     'compute / storage / image / tessellation (needed once those shaders show up)'),
    (r'Counter|ConditionalRender|ReportValue|ResetCounter', 'queries / counters / conditional render'),

    (r'DrawTexture', 'draw-texture extension (UI blits in some titles)'),
    (r'Indirect|MultiDraw', 'indirect / multi draw'),
    (r'Sparse|MapVirtual|MappingRequest|Virtual|Packaged|^MemoryPoolMappingRequest', 'sparse / virtual memory mapping'),
    (r'SampleLocation|Advanced|BlendAdvanced|SetSampleShading|SetShadersExt|SubroutineLinkage|Provoking',
     'rare extension'),
    (r'^Set(QueuePriority)', 'queue priority (cosmetic)'),
    (r'RawStorageClass|StorageClass', 'storage class query'),
    (r'GetTimestamp|GetCurrentTimestamp', 'timestamp query (return host time)'),
    (r'Reduction$|SetReduction|GetReduction', 'min/max sampler reduction'),
    (r'DepthBounds|AlphaRef|LineWidth|PointSize|PolygonOffsetClamp', 'fixed-function extras (implement when used)'),
]
CORE_RUNTIME_GETTERS = {
    ('Buffer', 'GetAddress'), ('Buffer', 'Map'), ('Buffer', 'GetSize'), ('MemoryPool', 'Map'),
    ('MemoryPool', 'GetSize'), ('MemoryPool', 'FlushMappedRange'), ('MemoryPool', 'InvalidateMappedRange'),
    ('Texture', 'GetTextureAddress'), ('Device', 'GetInteger'), ('Device', 'GetProcAddress'),
    ('Device', 'GetTextureHandle'), ('Device', 'GetTexelFetchHandle'), ('Device', 'GetImageHandle'),
    ('Device', 'GetSeparateTextureHandle'), ('Device', 'GetSeparateSamplerHandle'),
    ('Device', 'GetWindowOriginMode'), ('Device', 'GetDepthMode'),
    ('Window', 'GetNativeWindow'),
}


def essential(obj, method, name):
    stem = obj or ''
    if name == 'nvnBootstrapLoader':
        return 'CORE', 'nnSdk import that hands out every NVN function pointer (hook target)'
    for pat, why in STUB_RULES:
        if re.search(pat, method):
            return 'STUB', why
    if stem == 'Event' or stem == 'EventBuilder':
        return 'OPTIONAL', 'GPU events (fence-like; implement when the game uses them)'
    for pat, why in OPTIONAL_RULES:
        if why and re.search(pat, method):
            return 'OPTIONAL', why
    if method.startswith('Get') or method.startswith('Is') or method == 'Compare':
        cat = OBJ_BY_STEM.get(stem, (None, None))[1]
        if (stem, method) in CORE_RUNTIME_GETTERS:
            return 'CORE', 'runtime query the game relies on'
        if cat in ('builder', 'state', 'view'):
            return 'OPTIONAL', 'read-back of recorded builder/state (trivial once state is stored)'
        return 'OPTIONAL', 'read-back of object state (trivial once state is stored)'
    return 'CORE', 'object lifecycle / setup / recording / submission'


# --------------------------------------------------------------------------------------
# Catalog assembly
# --------------------------------------------------------------------------------------
def build_catalog():
    aliases, structs, enums = parse_nvn_h()
    types = Types(aliases, structs, enums)
    c_fns = parse_c_inline()
    cpp_td = parse_cpp_typedefs()
    cpp_decl = parse_cpp_class_decls()
    names = [l.strip() for l in NAMES.read_text().splitlines() if l.strip()]
    assert len(names) == len(set(names)), 'duplicate names in nvn_main.txt'
    assert not set(names) & set(INTEROP_OBSERVED), 'an observed interop name is also in nvn_main.txt'
    names += list(INTEROP_OBSERVED)
    known = set(names) | set(c_fns) | set(cpp_td)
    for n, g in UNKNOWN_GUESS.items():
        assert n in names, n
        assert g[2] in known, 'guess neighbour %s of %s is not a real NVN function' % (g[2], n)

    cat = []
    for idx, name in enumerate(names):
        stem, method = split_name(name)
        entry = OrderedDict(index=idx, name=name, object=stem, method=method,
                            object_kind=OBJ_BY_STEM[stem][0] if stem else 'GLOBAL')
        notes = []
        if name in c_fns:
            ret, params = c_fns[name]
            src = 'c_inline'
            # The reconstructed C header declares three getters as returning the opaque pool by value
            # (header bug): the C++ header and the real NVN return NVNmemoryPool*.

            if ret in types.opaque:
                notes.append('header declares by-value %s return; treated as %s* (matches nvn_Cpp.h)' % (ret, ret))
                ret = ret + '*'
            plist = [(t, n) for t, n in params]
        elif name == 'nvnBootstrapLoader':
            ret, plist, src = 'PFNNVNGENERICFUNCPTRPROC', [('const char*', 'name')], 'bootstrap'
        elif name in INTEROP_OBSERVED:
            ret, plist, note = INTEROP_OBSERVED[name]
            src = 'observed'
            notes.append(note)
        elif name in cpp_td:
            r, ps = cpp_td[name]
            ret = types.cpp_to_c(r)
            plist = [(types.cpp_to_c(p), 'a%d' % i) for i, p in enumerate(ps)]
            src = 'cpp_typedef'
        elif (stem, method) in cpp_decl:
            r, ps = cpp_decl[(stem, method)]
            ret = types.cpp_to_c(r)
            ret = 'void' if re.fullmatch(r'%s&' % stem, r) else ret
            plist = [(('NVN' + stem[0].lower() + stem[1:] + '*'), 'a0')]
            plist += [(types.cpp_to_c(p), 'a%d' % (i + 1)) for i, p in enumerate(ps)]
            if method.startswith('Get'):
                plist[0] = ('const ' + plist[0][0], 'a0')
            src = 'cpp_decl'
            notes.append('declaration inside a commented-out block of nvn_Cpp.h ("from dark2"); definition '
                         'commented out in nvn_CppMethods.h, no pfncpp_ pointer: signature is the C++ declaration only')
        else:
            ret, plist, src = None, None, 'unknown'
        entry['sig_source'] = src
        if src == 'unknown':
            g = UNKNOWN_GUESS[name]
            this = 'NVN' + (stem[0].lower() + stem[1:]) + '*'
            if g[1] is not None and method.startswith('Get'):
                this = 'const ' + this
            entry['ret'] = OrderedDict(ctype=None, kind='UNKNOWN_SIG')
            entry['args'] = []
            entry['guess'] = OrderedDict(ret=g[0], args=[this] + g[1], neighbour=g[2], note=g[3])
        else:
            kinds = []
            args = []
            for t, n in plist:
                k = types.classify(t)
                kinds.append(k)
                args.append(OrderedDict(name=n, ctype=t, kind=k))
            for a, r in zip(args, aapcs64_assign(kinds)):
                a['reg'] = r
            rk = types.classify(ret, True)
            entry['ret'] = OrderedDict(ctype=ret, kind=rk,
                                       reg=('d0' if rk == 'FLOAT' else None if rk == 'VOID' else 'x0'))
            entry['args'] = args
            if plist and stem:
                first = re.sub(r'^const ', '', plist[0][0])
                if first != 'NVN' + stem[0].lower() + stem[1:] + '*':
                    notes.append('x0 type %s differs from name-derived object %s' % (first, stem))
        lvl, why = essential(stem, method, name)
        entry['essential'] = lvl
        entry['essential_reason'] = why
        entry['notes'] = notes
        cat.append(entry)
    return cat, types, structs, enums, aliases


# --------------------------------------------------------------------------------------
# Emitters
# --------------------------------------------------------------------------------------
GEN_BANNER = (SPDX_HEADER + '\n'
              '// Generated by tools/gen_nvn_catalog.py from the user-reconstructed NVN headers (53.105)\n'
              '// and nvn_main.txt. DO NOT EDIT: rerun the generator instead.\n')


def attribution():
    """Comment lines (no leading/trailing '//' separator): where the catalogue comes from, followed by the MIT notice
    of nnheaders' nvn.h reproduced verbatim from the checkout (its first block comment)."""
    m = re.match(r'\s*/\*(.*?)\*/', (HDR / 'nvn.h').read_text(), re.S)
    notice = [re.sub(r'^\s*\*[ ]?', '', l).rstrip() for l in m.group(1).split('\n')[1:-1]] if m else []
    if not any('Permission is hereby granted' in l for l in notice):
        sys.exit('gen_nvn_catalog: %s/nvn.h does not start with the expected licence notice' % HDR)
    L = ['// Attribution: this file is generated from the names, signatures, enum values and struct sizes of the NVN headers',
         '// of https://github.com/open-ead/nnheaders (include/nvn/, reconstructed from publicly available debug information). No',
         '// header text is copied. Of those headers only nvn.h carries a licence notice, reproduced verbatim here; the',
         '// other headers there carry none.',
         '//']
    L += [('// ' + l) if l else '//' for l in notice]
    return L


def emit_inc(cat):
    L = []
    L.append(GEN_BANNER.rstrip('\n'))
    L.append('//')
    L.extend(attribution())
    L.append('//')
    L.append('// NVN_API(name, ret_kind, object_kind, arg_kinds...)')
    L.append('//   name         NVN C function name (also the key the game passes to nvnDeviceGetProcAddress)')
    L.append('//   ret_kind     VOID BOOL INT32 UINT32 INT64 UINT64 FLOAT ENUM PTR FUNC_PTR OBJ_PTR STRUCT_PTR')
    L.append('//                STRUCT_BY_VALUE, or UNKNOWN_SIG when the name is not in the headers')
    L.append('//   object_kind  object type the name belongs to (GLOBAL for nvnBootstrapLoader)')
    L.append('//   arg_kinds    one kind per argument in call order, INCLUDING the object (x0). Floats go in d0..d7,')
    L.append('//                everything else in x0..x7 then the stack (8 byte slots); BOOL is the low 8 bits of')
    L.append('//                the register, INT32/UINT32/ENUM the low 32 bits. UNKNOWN_SIG rows list a single')
    L.append('//                UNKNOWN_SIG argument; see the comment for the best guess.')
    L.append('//   kind meanings: OBJ_PTR = pointer to an opaque NVN object/state, STRUCT_PTR = pointer to a')
    L.append('//                struct with fields, PTR = any other pointer (void*, char*, scalar*, array of ptrs).')
    L.append('// Rows are in nvn_main.txt order, followed by the observed vendor interop (NVX) names.')
    L.append('#ifndef NVN_API')
    L.append('#error "define NVN_API(name, ret_kind, object_kind, ...) before including nvn_api_table.inc"')
    L.append('#endif')
    L.append('')
    for e in cat:
        if e['sig_source'] == 'unknown':
            g = e['guess']
            L.append('NVN_API(%s, UNKNOWN_SIG, %s, UNKNOWN_SIG) // guess: %s(%s) ~ %s' % (
                e['name'], e['object_kind'], g['ret'], ', '.join(g['args']), g['neighbour']))
        else:
            kinds = [a['kind'] for a in e['args']]
            tail = ''
            if e['sig_source'] in ('cpp_typedef', 'cpp_decl'):
                tail = ' // sig from nvn_Cpp.h (%s)' % e['sig_source']
            elif e['notes']:
                tail = ' // ' + e['notes'][0]
            L.append('NVN_API(%s, %s, %s, %s)%s' % (e['name'], e['ret']['kind'], e['object_kind'],
                                                     ', '.join(kinds), tail))
    L.append('')
    return '\n'.join(L)


def enum_prefix(name, ents):
    snake = re.sub(r'(?<!^)(?=[A-Z])', '_', name[3:]).upper()  # NVNdeviceInfo -> DEVICE_INFO is wrong for camel
    # NVN names are lowerCamel after the NVN prefix: split on case change
    words = re.findall(r'[A-Z]?[a-z0-9]+|[A-Z]+(?![a-z])', name[3:])
    snake = '_'.join(w.upper() for w in words)
    pref = 'NVN_' + snake + '_'
    if all(e.startswith(pref) for e, _ in ents):
        return pref
    # fall back: longest common prefix on a '_' boundary
    names = [e for e, _ in ents]
    cp = names[0]
    for n in names[1:]:
        while not n.startswith(cp):
            cp = cp[:-1]
    cp = cp[:cp.rfind('_') + 1]
    return cp


def cxx_name(n):
    return n[3:4].upper() + n[4:]  # NVNdevice -> Device


def emit_types(types, structs, enums, aliases, consts):
    L = []
    L.append(GEN_BANNER.rstrip('\n'))
    L.append('//')
    L.extend(attribution())
    L.append('//')
    L.append('// Self-contained C++ view of the NVN types the native backend needs. Object structs are opaque')
    L.append('// blobs that live in GUEST memory (the game allocates them); never dereference them on the host,')
    L.append('// only key host state by their guest address. Sizes come from the reconstructed 53.105 headers')
    L.append('// (they match the known Switch NVN ABI: NVNdevice 0x3000, NVNqueue 0x2000, ...); the game ships a')
    L.append('// newer NVN, so treat a size mismatch against a real trace as a catalog bug, not a host bug.')
    L.append('// Check: g++ -std=c++20 -fsyntax-only -x c++ nvn_types.h')
    L.append('')
    L.append('#pragma once')
    L.append('')
    L.append('#include <cstddef>')
    L.append('#include <cstdint>')
    L.append('#include <type_traits>')
    L.append('')
    L.append('namespace Nvn {')
    L.append('')
    L.append('// ---- scalar aliases (guest ABI widths; pointers are 64-bit guest addresses) ----')
    scal = {'NVNboolean': 'std::uint8_t', 'NVNtextureHandle': 'std::uint64_t',
            'NVNimageHandle': 'std::uint64_t', 'NVNcommandHandle': 'std::uint64_t',
            'NVNbufferAddress': 'std::uint64_t', 'NVNtextureAddress': 'std::uint64_t',
            'NVNdebugDomainId': 'std::int32_t', 'NVNstorageClass': 'std::int32_t',
            'NVNsubroutineLinkageMapPtr': 'std::uint64_t', 'NVNnativeWindow': 'std::uint64_t'}
    for n, t in scal.items():
        assert n in aliases, n
        L.append('using %s = %s;' % (cxx_name(n), t))
    L.append('')
    L.append('// ---- enums (enumerators keep the NVN spelling minus the NVN_<ENUM>_ prefix) ----')
    L.append('// *_LARGE = 0x7FFFFFFF sentinels are kept as `LARGE`.')
    L.append('')
    flag_enums = []
    seen_cxx = set()
    for n, ents in enums.items():
        c = cxx_name(n)
        assert c not in seen_cxx, c
        seen_cxx.add(c)
        pref = enum_prefix(n, ents)
        L.append('enum class %s : std::uint32_t {' % c)
        used = set()
        for e, v in ents:
            short = e[len(pref):] if e.startswith(pref) else e
            if short[0].isdigit():
                short = '_' + short
            assert short not in used, (n, short)
            used.add(short)
            L.append('    %s = %s,' % (short, v))
        L.append('};')
        L.append('')
        if re.search(r'(Flags|FlagBits|Bits|Mask)$', n):
            flag_enums.append(c)
    L.append('// ---- bit-flag helpers ----')
    L.append('template <typename E>')
    L.append('inline constexpr bool kIsFlagEnum = false;')
    for c in flag_enums:
        L.append('template <>')
        L.append('inline constexpr bool kIsFlagEnum<%s> = true;' % c)
    L.append('')
    L.append('template <typename E>')
    L.append('    requires(kIsFlagEnum<E>)')
    L.append('constexpr E operator|(E a, E b) {')
    L.append('    return static_cast<E>(static_cast<std::uint32_t>(a) | static_cast<std::uint32_t>(b));')
    L.append('}')
    L.append('template <typename E>')
    L.append('    requires(kIsFlagEnum<E>)')
    L.append('constexpr E operator&(E a, E b) {')
    L.append('    return static_cast<E>(static_cast<std::uint32_t>(a) & static_cast<std::uint32_t>(b));')
    L.append('}')
    L.append('template <typename E>')
    L.append('    requires(kIsFlagEnum<E>)')
    L.append('constexpr bool HasAny(E value, E mask) {')
    L.append('    return (static_cast<std::uint32_t>(value) & static_cast<std::uint32_t>(mask)) != 0;')
    L.append('}')
    L.append('')
    L.append('// ---- structs ----')
    L.append('// Opaque objects: `reserved` bytes owned by the guest. kXxxSize is the NVN ABI size.')
    L.append('// Structs with a layout that is not reconstructed (placeholder `dummy[1]` in nvn.h) have no size')
    L.append('// assertion; treat them as opaque guest memory.')
    L.append('')
    fmap = {'uint64_t': 'std::uint64_t', 'int': 'std::int32_t', 'NVNbufferAddress': 'BufferAddress',
            'const void*': 'std::uint64_t  /* guest pointer */', 'unsigned char': 'std::uint8_t',
            'char': 'std::uint8_t', 'uint32_t': 'std::uint32_t', 'float': 'float'}
    sizes = {}
    for n, fields in structs.items():
        c = cxx_name(n)
        assert c not in seen_cxx, c
        seen_cxx.add(c)
        if n in types.opaque:
            sz = int(fields[0][2], 0)
            sizes[n] = sz
            L.append('inline constexpr std::size_t k%sSize = 0x%X;' % (c, sz))
            L.append('struct %s {' % c)
            L.append('    std::uint8_t reserved[k%sSize];' % c)
            L.append('};')
            L.append('static_assert(sizeof(%s) == k%sSize);' % (c, c))
            L.append('static_assert(std::is_trivially_copyable_v<%s>);' % c)
        elif n in types.placeholder:
            L.append('// Layout not reconstructed (nvn.h has only a placeholder): opaque, size unknown.')
            L.append('struct %s {' % c)
            L.append('    std::uint8_t dummy[1];')
            L.append('};')
        else:
            sz = types.struct_size(n)
            sizes[n] = sz
            L.append('struct %s {' % c)
            for ct, fn, arr in fields:
                t = fmap[ct]
                L.append('    %s %s%s;' % (t.split('  /*')[0], fn, '[%s]' % arr if arr else '') +
                         ('  // guest pointer' if 'guest pointer' in t else ''))
            L.append('};')
            L.append('static_assert(sizeof(%s) == 0x%X);' % (c, sz))
        L.append('')
    L.append('// ---- object size table (opaque NVN objects) ----')
    L.append('struct ObjectSize {')
    L.append('    const char* name;')
    L.append('    std::size_t size;')
    L.append('};')
    L.append('inline constexpr ObjectSize kObjectSizes[] = {')
    for n in structs:
        if n in types.opaque:
            L.append('    {"%s", k%sSize},' % (n, cxx_name(n)))
    L.append('};')
    L.append('')
    L.append('// ---- nvnDeviceGetInteger answers observed on a retail Switch (nvn_DeviceConstantsNX.h) ----')
    L.append('// Named after the DeviceInfo enumerators; value = what nvnDeviceGetInteger returned for them.')
    L.append('namespace DeviceConstantsNX {')
    for k, v in consts:
        L.append('inline constexpr std::int32_t %s = %d;' % (k, v))
    L.append('} // namespace DeviceConstantsNX')
    L.append('')
    L.append('} // namespace Nvn')
    L.append('')
    return '\n'.join(L), sizes


def fmt_sig(e):
    if e['sig_source'] == 'unknown':
        g = e['guess']
        return '(unknown) guess: %s %s(%s)' % (g['ret'], e['name'], ', '.join(g['args']))
    return '%s %s(%s)' % (e['ret']['ctype'], e['name'], ', '.join(a['ctype'] for a in e['args']))


def emit_objects_md(cat, types, sizes):
    by_obj = defaultdict(list)
    for e in cat:
        if e['sig_source'] == 'unknown':
            first = e['object']
        elif e['args']:
            first = re.sub(r'^const ', '', e['args'][0]['ctype']).rstrip('*')
            first = first[3:4].upper() + first[4:]
        else:
            first = None
        by_obj[first].append(e)
    L = ['# NVN object types', '',
         'Generated by `tools/gen_nvn_catalog.py` (do not edit). Sizes are from the reconstructed NVN 53.105',
         'headers (`nvn.h`) and match the Switch NVN ABI; the game links a newer NVN, so verify against a trace.',
         'All objects are opaque blobs in guest memory (the game allocates them); the host keys its own state',
         'by the guest address. "x0 funcs" are the names whose first (x0) argument is this type; `*` marks',
         'names without a header signature (object inferred from the name).', '',
         'Categories: **object** runtime object, **builder** init-parameter object (SetDefaults, Set*, then passed to',
         'the object `Initialize`), **state** value-type state object (SetDefaults/Set*/Get*, bound into a command',
         'buffer), **view** value type used with textures.', '',
         '| Object | C type | Size | Category | Builder | SetDefaults | Initialize | Finalize | #x0 funcs |',
         '|---|---|---|---|---|---|---|---|---|']
    for tok, stem, catg in OBJECT_LIST:
        cn = 'NVN' + stem[0].lower() + stem[1:]
        funcs = by_obj.get(stem, [])
        meths = {e['method'] for e in funcs}
        # Initialize takes the builder or a creation-parameter tuple; show its non-x0 signature
        init = next((e for e in funcs if e['method'] == 'Initialize'), None)
        initsig = ''
        if init:
            initsig = '`%s`' % ', '.join(a['ctype'] for a in init['args'][1:]) if init['args'] else ''
        builder = BUILDER_OF.get(stem, '')
        L.append('| %s | `%s` | 0x%X | %s | %s | %s | %s | %s | %d |' % (
            stem, cn, sizes[cn], catg, ('`NVN%s`' % (builder[0].lower() + builder[1:])) if builder else '-',
            'yes' if 'SetDefaults' in meths else '-', ('yes ' + initsig) if init else '-',
            'yes' if 'Finalize' in meths else '-', len(funcs)))
    L.append('')
    other = [(n, s) for n, s in sizes.items() if n not in {'NVN' + s0[0].lower() + s0[1:] for _, s0, _ in OBJECT_LIST}]
    L.append('Plain structs used by value or by pointer: ' + ', '.join(
        '`%s` (0x%X)' % (n, s) for n, s in other) + '.')
    L.append('Layout-unreconstructed placeholders (opaque, size unknown): ' + ', '.join(
        '`%s`' % n for n in sorted(types.placeholder)) + '.')
    L.append('')
    L.append('Calling convention reminder (AAPCS64): x0 is the `this`-style object for every method; floats arrive in')
    L.append('d0..d7 (low 32 bits = the float), handles/addresses/sizes are full 64-bit x registers, `NVNboolean` is')
    L.append('the low byte, enums/int the low 32 bits. Returns in x0 (or d0 for float); no NVN function returns a')
    L.append('struct through x8 (`NVNseparateTextureHandle`/`NVNseparateSamplerHandle` are 8-byte structs, returned in x0).')
    L.append('')
    L.append('## Functions by first (x0) argument type')
    L.append('')
    for tok, stem, catg in OBJECT_LIST:
        funcs = by_obj.get(stem, [])
        L.append('### %s (`NVN%s`, %d)' % (stem, stem[0].lower() + stem[1:], len(funcs)))
        L.append('')
        L.append(', '.join(('`%s`' % e['method']) + ('*' if e['sig_source'] == 'unknown' else '') for e in funcs))
        L.append('')
    if None in by_obj or any(k not in OBJ_BY_STEM for k in by_obj):
        L.append('### Other')
        L.append('')
        for k, v in by_obj.items():
            if k not in OBJ_BY_STEM:
                L.append(', '.join('`%s`' % e['name'] for e in v) + ' (x0 is not an NVN object)')
        L.append('')
    return '\n'.join(L)


def emit_groups_md(cat):
    LV = ['CORE', 'OPTIONAL', 'STUB']
    by = OrderedDict()
    for tok, stem, catg in OBJECT_LIST:
        by[stem] = []
    by['(global)'] = []
    for e in cat:
        by[e['object'] or '(global)'].append(e)
    tot = {l: sum(1 for e in cat if e['essential'] == l) for l in LV}
    sigs = defaultdict(int)
    for e in cat:
        sigs[e['sig_source']] += 1
    L = ['# NVN API groups', '',
         'Generated by `tools/gen_nvn_catalog.py` (do not edit). %d names from `nvn_main.txt`.' % len(cat), '',
         'Essentialness for a first rendered frame:', '',
         '- **CORE**: lifecycle, setup, recording, submission, present - the first frame needs it.',
         '- **OPTIONAL**: needed by some content (compute, storage/image binds, indirect draws, queries,',
         '  transform feedback, events, sparse memory, extensions) and the trivial read-back getters of',
         '  builders/state/objects. Log-first: implement when a trace shows the game calling it.',
         '- **STUB**: safe to no-op or return a default (debug labels/markers/checkpoints, memory statistics,',
         '  tiled-cache / ZCull / sub-tile hints, fast-clear and shader-cache hints, GL interop).',
         '  There are no Devtools/NVX names in this game\'s list.', '',
         'Totals: CORE %d, OPTIONAL %d, STUB %d.' % (tot['CORE'], tot['OPTIONAL'], tot['STUB']), '',
         'Signature sources: ' + ', '.join('%s %d' % (k, v) for k, v in sorted(sigs.items())) + '.', '',
         '| Object | Total | CORE | OPTIONAL | STUB | No sig |',
         '|---|---|---|---|---|---|']
    for k, v in by.items():
        if not v:
            continue
        c = {l: sum(1 for e in v if e['essential'] == l) for l in LV}
        L.append('| %s | %d | %d | %d | %d | %d |' % (
            k, len(v), c['CORE'], c['OPTIONAL'], c['STUB'], sum(1 for e in v if e['sig_source'] == 'unknown')))
    L.append('| **Total** | %d | %d | %d | %d | %d |' % (
        len(cat), tot['CORE'], tot['OPTIONAL'], tot['STUB'], sigs['unknown']))
    L.append('')
    L.append('## Per object (method names; `*` = no header signature)')
    L.append('')
    for k, v in by.items():
        if not v:
            continue
        L.append('### %s' % k)
        L.append('')
        for l in LV:
            m = [e for e in v if e['essential'] == l]
            if m:
                L.append('- **%s** (%d): %s' % (l, len(m), ', '.join(
                    '`%s`' % (e['method'] if e['object'] else e['name']) + ('*' if e['sig_source'] == 'unknown' else '')
                    for e in m)))
        L.append('')
    return '\n'.join(L)


def emit_missing_md(cat):
    miss = [e for e in cat if e['sig_source'] in ('unknown', 'cpp_typedef', 'cpp_decl', 'bootstrap')]
    unk = [e for e in cat if e['sig_source'] == 'unknown']
    L = ['# NVN names used by the game but missing from the reconstructed headers', '',
         'Generated by `tools/gen_nvn_catalog.py` (do not edit). The headers are NVN 53.105 (reconstructed from',
         'DWARF); the game links a newer NVN.', '',
         'Of the 535 names: %d have a full C signature (`nvn_FuncPtrInline.h`), %d only have a C++-header' % (
             sum(1 for e in cat if e['sig_source'] == 'c_inline'),
             sum(1 for e in cat if e['sig_source'] in ('cpp_typedef', 'cpp_decl'))),
         'signature (`nvn_Cpp.h`), 1 is the bootstrap loader, and %d are in no header at all (`UNKNOWN_SIG`).' % len(unk),
         '', '## A. Not in the C inline header but present in the C++ headers (signature known)', '',
         'Source `cpp_typedef` = `typedef R (*XFunc)(...)` in `nvn_Cpp.h`; `cpp_decl` = class method declaration only',
         '(definition commented out in `nvn_CppMethods.h`, so no verified pfncpp_ pointer).', '',
         '| Name | Source | Signature | Essential |', '|---|---|---|---|']
    for e in cat:
        if e['sig_source'] in ('cpp_typedef', 'cpp_decl'):
            L.append('| `%s` | %s | `%s` | %s |' % (e['name'], e['sig_source'], fmt_sig(e), e['essential']))
    L.append('')
    L.append('`nvnBootstrapLoader` is not an NVN API function but the nnSdk import: `PFNNVNGENERICFUNCPTRPROC '
             'nvnBootstrapLoader(const char*)` (declared in `nvn_FuncPtrBase.h`).')
    L.append('')
    L.append('## B. In no header (%d names): `UNKNOWN_SIG`' % len(unk))
    L.append('')
    L.append('The default dispatch handler logs x0..x7 for these, so the first run will reveal real argument values.')
    L.append('"Guess" is `ret(args)` inferred from the name; "Neighbour" is the nearest known function whose shape')
    L.append('it probably follows. Everything here is a guess unless a trace confirms it.')
    L.append('')
    L.append('| Name | Guess | Neighbour | Essential | Inference |')
    L.append('|---|---|---|---|---|')
    for e in unk:
        g = e['guess']
        L.append('| `%s` | `%s(%s)` | `%s` | %s | %s |' % (
            e['name'], g['ret'], ', '.join(g['args']), g['neighbour'], e['essential'], g['note']))
    L.append('')
    L.append('How the guesses were made: accessor-style names return their value (`GetNumTextures` -> `int`,')
    L.append('`GetMemoryOffset` -> `ptrdiff_t`, `GetMemoryPool` -> `const NVNmemoryPool*`), `Set*` names return `void`,')
    L.append('`*Deferred` binds copy the shape of the non-deferred plural bind, debug/checkpoint setters take a')
    L.append('single bool/int/mask. Lowest confidence: `nvnProgramGetSubtileSize` (out-params vs packed return),')
    L.append('`nvnTextureBuilderGetViewOffset`, `nvnCommandBufferSetProvokingVertexMode` (enum width/values),')
    L.append('`nvnCommandBufferInsertCheckpoint*` (payload type) and the two GL-interop calls.')
    L.append('')
    return '\n'.join(L)


def write_if_changed(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not text.endswith('\n'):
        text += '\n'
    if path.exists() and path.read_text() == text:
        return False
    path.write_text(text)
    return True


def main():
    ap = argparse.ArgumentParser(description='Generate nvn_api_table.inc and nvn_types.h from an nnheaders checkout.')
    ap.add_argument('--nnheaders', required=True, metavar='DIR', help='checkout of the nnheaders repository')
    ap.add_argument('--main-names', metavar='FILE', default=str(TOOLS / 'data' / 'nvn_main.txt'),
                    help='NVN API names, one per line (default: %(default)s)')
    ap.add_argument('--out-table', metavar='FILE', default=str(PKG / 'include' / 'nvnvk' / 'nvn_api_table.inc'))
    ap.add_argument('--out-types', metavar='FILE', default=str(PKG / 'src' / 'catalog' / 'nvn_types.h'))
    ap.add_argument('--emit-json', metavar='FILE', help='also write the full catalogue as JSON (off by default)')
    ap.add_argument('--emit-notes', metavar='DIR', help='also write the three markdown analysis tables (off by default)')
    args = ap.parse_args()
    configure(args.nnheaders, args.main_names)

    cat, types, structs, enums, aliases = build_catalog()
    consts = parse_device_constants()
    types_h, sizes = emit_types(types, structs, enums, aliases, consts)
    res = [
        write_if_changed(args.out_table, emit_inc(cat)),
        write_if_changed(args.out_types, types_h),
    ]
    if args.emit_json:
        res.append(write_if_changed(args.emit_json, json.dumps(cat, indent=1)))
    if args.emit_notes:
        notes = Path(args.emit_notes)
        res += [
            write_if_changed(notes / 'nvn_objects.md', emit_objects_md(cat, types, sizes)),
            write_if_changed(notes / 'nvn_api_groups.md', emit_groups_md(cat)),
            write_if_changed(notes / 'nvn_missing_from_headers.md', emit_missing_md(cat)),
        ]
    src = defaultdict(int)
    for e in cat:
        src[e['sig_source']] += 1
    full = sum(v for k, v in src.items() if k != 'unknown')
    print('names: %d  full signatures: %d  (%s)  UNKNOWN_SIG: %d' % (
        len(cat), full, ', '.join('%s=%d' % kv for kv in sorted(src.items())), src['unknown']))
    lv = defaultdict(int)
    for e in cat:
        lv[e['essential']] += 1
    print('essential: ' + ', '.join('%s=%d' % kv for kv in sorted(lv.items())))
    print('files rewritten: %d/%d' % (sum(res), len(res)))


if __name__ == '__main__':
    sys.exit(main())
