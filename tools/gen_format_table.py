#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Generates nvn_vk_format_table.inc (NVNformat -> Vulkan format rows) and texture_layout_formats.inc (the same
rows reduced to block geometry) from the Format enum in catalog/nvn_types.h.

Usage: gen_format_table.py [--types FILE] [--out-dir DIR]     (defaults: ../src/catalog/nvn_types.h, ../src)

Row: FMT(NVN_NAME, image_format, view_format, vertex_format, block_w, block_h, bytes_per_block, aspect, flags)
and  TRAIT(NVN_NAME, block_w, block_h, bytes_per_block, compressed, depth, stencil)."""
import argparse, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
SPDX = ('// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors\n'
        '// SPDX-License-Identifier: GPL-3.0-or-later\n')
ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
ap.add_argument('--out-dir', default=os.path.join(os.path.dirname(HERE), 'src'), help='default: %(default)s')
ap.add_argument('--types', help='nvn_types.h (default: <out-dir>/catalog/nvn_types.h)')
args = ap.parse_args()
OUT = args.out_dir
src = open(args.types or os.path.join(OUT, 'catalog', 'nvn_types.h')).read()
body = src.split('enum class Format')[1].split('};')[0]
names = re.findall(r'^\s+(\w+) = (0x[0-9A-Fa-f]+),', body, re.M)

COMP = {'R': 'R{b}', 'RG': 'R{b}G{b}', 'RGB': 'R{b}G{b}B{b}', 'RGBA': 'R{b}G{b}B{b}A{b}',
        'RGBX': 'R{b}G{b}B{b}A{b}', 'BGRA': 'B{b}G{b}R{b}A{b}', 'BGRX': 'B{b}G{b}R{b}A{b}'}
NCOMP = {'R': 1, 'RG': 2, 'RGB': 3, 'RGBA': 4, 'RGBX': 4, 'BGRA': 4, 'BGRX': 4}
SUF = {'': 'UNORM', 'SN': 'SNORM', 'UI': 'UINT', 'I': 'SINT', 'F': 'SFLOAT', 'UI2F': 'USCALED', 'I2F': 'SSCALED'}

special = {
    'NONE': ('VK_FORMAT_UNDEFINED',) * 3 + (0, 0, 0, '0', ''),
    'STENCIL8': ('VK_FORMAT_S8_UINT', 'VK_FORMAT_S8_UINT', 'VK_FORMAT_UNDEFINED', 1, 1, 1, 'VK_IMAGE_ASPECT_STENCIL_BIT', 'Stencil'),
    'DEPTH16': ('VK_FORMAT_D16_UNORM', 'VK_FORMAT_D16_UNORM', 'VK_FORMAT_UNDEFINED', 1, 1, 2, 'VK_IMAGE_ASPECT_DEPTH_BIT', 'Depth'),
    'DEPTH24': ('VK_FORMAT_X8_D24_UNORM_PACK32', 'VK_FORMAT_X8_D24_UNORM_PACK32', 'VK_FORMAT_UNDEFINED', 1, 1, 4, 'VK_IMAGE_ASPECT_DEPTH_BIT', 'Depth'),
    'DEPTH32F': ('VK_FORMAT_D32_SFLOAT', 'VK_FORMAT_D32_SFLOAT', 'VK_FORMAT_UNDEFINED', 1, 1, 4, 'VK_IMAGE_ASPECT_DEPTH_BIT', 'Depth'),
    'DEPTH24_STENCIL8': ('VK_FORMAT_D24_UNORM_S8_UINT', 'VK_FORMAT_D24_UNORM_S8_UINT', 'VK_FORMAT_UNDEFINED', 1, 1, 4, 'VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT', 'Depth'),
    'DEPTH32F_STENCIL8': ('VK_FORMAT_D32_SFLOAT_S8_UINT', 'VK_FORMAT_D32_SFLOAT_S8_UINT', 'VK_FORMAT_UNDEFINED', 1, 1, 8, 'VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT', 'Depth'),
    'RGBX8_SRGB': ('VK_FORMAT_R8G8B8A8_UNORM', 'VK_FORMAT_R8G8B8A8_SRGB', 'VK_FORMAT_UNDEFINED', 1, 1, 4, None, 'AlphaOne'),
    'RGBA8_SRGB': ('VK_FORMAT_R8G8B8A8_UNORM', 'VK_FORMAT_R8G8B8A8_SRGB', 'VK_FORMAT_UNDEFINED', 1, 1, 4, None, 'Srgb'),
    'BGRX8_SRGB': ('VK_FORMAT_B8G8R8A8_UNORM', 'VK_FORMAT_B8G8R8A8_SRGB', 'VK_FORMAT_UNDEFINED', 1, 1, 4, None, 'AlphaOne'),
    'BGRA8_SRGB': ('VK_FORMAT_B8G8R8A8_UNORM', 'VK_FORMAT_B8G8R8A8_SRGB', 'VK_FORMAT_UNDEFINED', 1, 1, 4, None, 'Srgb'),
    # 16-bit packed. [INFERENCE] component order follows the GL internal formats NVN mirrors.
    'RGBA4': ('VK_FORMAT_R4G4B4A4_UNORM_PACK16', None, None, 1, 1, 2, None, ''),
    'RGB5': ('VK_FORMAT_R5G5B5A1_UNORM_PACK16', None, None, 1, 1, 2, None, 'AlphaOne'),
    'RGB5A1': ('VK_FORMAT_R5G5B5A1_UNORM_PACK16', None, None, 1, 1, 2, None, ''),
    'RGB565': ('VK_FORMAT_R5G6B5_UNORM_PACK16', None, None, 1, 1, 2, None, ''),
    'BGR565': ('VK_FORMAT_B5G6R5_UNORM_PACK16', None, None, 1, 1, 2, None, ''),
    'BGR5': ('VK_FORMAT_B5G5R5A1_UNORM_PACK16', None, None, 1, 1, 2, None, 'AlphaOne'),
    'BGR5A1': ('VK_FORMAT_B5G5R5A1_UNORM_PACK16', None, None, 1, 1, 2, None, ''),
    'A1BGR5': ('VK_FORMAT_A1B5G5R5_UNORM_PACK16', None, None, 1, 1, 2, None, ''),
    'RGB10A2': ('VK_FORMAT_A2B10G10R10_UNORM_PACK32', None, None, 1, 1, 4, None, ''),
    'RGB10A2UI': ('VK_FORMAT_A2B10G10R10_UINT_PACK32', None, None, 1, 1, 4, None, ''),
    'RGB10A2SN': ('VK_FORMAT_A2B10G10R10_SNORM_PACK32', None, None, 1, 1, 4, None, ''),
    'RGB10A2I': ('VK_FORMAT_A2B10G10R10_SINT_PACK32', None, None, 1, 1, 4, None, ''),
    'RGB10A2_UI2F': ('VK_FORMAT_A2B10G10R10_USCALED_PACK32', None, None, 1, 1, 4, None, 'VertexOnly'),
    'RGB10A2_I2F': ('VK_FORMAT_A2B10G10R10_SSCALED_PACK32', None, None, 1, 1, 4, None, 'VertexOnly'),
    'R11G11B10F': ('VK_FORMAT_B10G11R11_UFLOAT_PACK32', None, None, 1, 1, 4, None, ''),
    'RGB9E5F': ('VK_FORMAT_E5B9G9R9_UFLOAT_PACK32', None, None, 1, 1, 4, None, ''),
}
bc = {
    'RGB_DXT1': ('BC1_RGB_UNORM_BLOCK', 'BC1_RGB_UNORM_BLOCK', 8), 'RGBA_DXT1': ('BC1_RGBA_UNORM_BLOCK', 'BC1_RGBA_UNORM_BLOCK', 8),
    'RGBA_DXT3': ('BC2_UNORM_BLOCK', 'BC2_UNORM_BLOCK', 16), 'RGBA_DXT5': ('BC3_UNORM_BLOCK', 'BC3_UNORM_BLOCK', 16),
    'RGB_DXT1_SRGB': ('BC1_RGB_UNORM_BLOCK', 'BC1_RGB_SRGB_BLOCK', 8), 'RGBA_DXT1_SRGB': ('BC1_RGBA_UNORM_BLOCK', 'BC1_RGBA_SRGB_BLOCK', 8),
    'RGBA_DXT3_SRGB': ('BC2_UNORM_BLOCK', 'BC2_SRGB_BLOCK', 16), 'RGBA_DXT5_SRGB': ('BC3_UNORM_BLOCK', 'BC3_SRGB_BLOCK', 16),
    'RGTC1_UNORM': ('BC4_UNORM_BLOCK', 'BC4_UNORM_BLOCK', 8), 'RGTC1_SNORM': ('BC4_SNORM_BLOCK', 'BC4_SNORM_BLOCK', 8),
    'RGTC2_UNORM': ('BC5_UNORM_BLOCK', 'BC5_UNORM_BLOCK', 16), 'RGTC2_SNORM': ('BC5_SNORM_BLOCK', 'BC5_SNORM_BLOCK', 16),
    'BPTC_UNORM': ('BC7_UNORM_BLOCK', 'BC7_UNORM_BLOCK', 16), 'BPTC_UNORM_SRGB': ('BC7_UNORM_BLOCK', 'BC7_SRGB_BLOCK', 16),
    'BPTC_SFLOAT': ('BC6H_SFLOAT_BLOCK', 'BC6H_SFLOAT_BLOCK', 16), 'BPTC_UFLOAT': ('BC6H_UFLOAT_BLOCK', 'BC6H_UFLOAT_BLOCK', 16),
}

rows = []
traits = []
for name, val in names:
    if name in ('LARGE',):
        continue
    flags = ''
    if name in special:
        img, view, vert, bw, bh, by, aspect, fl = special[name]
        view = view or img
        if vert is None:
            vert = img
        aspect = aspect or 'VK_IMAGE_ASPECT_COLOR_BIT'
        flags = fl
    elif name in bc:
        i, v, by = bc[name]
        img, view, vert = f'VK_FORMAT_{i}', f'VK_FORMAT_{v}', 'VK_FORMAT_UNDEFINED'
        bw = bh = 4
        aspect = 'VK_IMAGE_ASPECT_COLOR_BIT'
        flags = 'Compressed'
    elif name.startswith('RGBA_ASTC_'):
        m = re.match(r'RGBA_ASTC_(\d+)x(\d+)(_SRGB)?', name)
        bw, bh = int(m.group(1)), int(m.group(2))
        img = f'VK_FORMAT_ASTC_{bw}x{bh}_UNORM_BLOCK'
        view = f'VK_FORMAT_ASTC_{bw}x{bh}_{"SRGB" if m.group(3) else "UNORM"}_BLOCK'
        vert = 'VK_FORMAT_UNDEFINED'
        by = 16
        aspect = 'VK_IMAGE_ASPECT_COLOR_BIT'
        flags = 'Compressed | Astc'
    else:
        m = re.match(r'^(RGBX|RGBA|RGB|RG|R|BGRA|BGRX)(8|16|32)(SN|_UI2F|_I2F|UI|I|F)?$', name)
        if not m:
            print('UNHANDLED', name, file=sys.stderr)
            continue
        c, b, s = m.group(1), int(m.group(2)), (m.group(3) or '').lstrip('_')
        comp = COMP[c].format(b=b)
        vk_t = SUF[s]
        img = f'VK_FORMAT_{comp}_{vk_t}'
        vert = img
        if s in ('UI2F', 'I2F') and b == 32:
            vert = 'VK_FORMAT_UNDEFINED'  # Vulkan has no 32-bit *SCALED vertex formats (needs shader conversion)
        if s in ('UI2F', 'I2F'):
            img = 'VK_FORMAT_UNDEFINED'
            flags = 'VertexOnly'
        view = img
        by = NCOMP[c] * b // 8
        bw = bh = 1
        aspect = 'VK_IMAGE_ASPECT_COLOR_BIT'
        if c in ('RGB',):
            flags = 'VertexOnly'
        if c in ('RGBX', 'BGRX'):
            flags = 'AlphaOne'
    rows.append(f'    FMT({name}, {img}, {view}, {vert}, {bw}, {bh}, {by}, {aspect}, {flags or "0"})')
    b = lambda v: 'true' if v else 'false'
    traits.append(f'    TRAIT({name}, {bw}, {bh}, {by}, {b("Compressed" in flags)}, {b("DEPTH" in aspect)}, {b("STENCIL" in aspect)})')

with open(os.path.join(OUT, 'nvn_vk_format_table.inc'), 'w') as f:
    f.write(SPDX + '\n')
    f.write('// Generated by tools/gen_format_table.py from nvn_types.h. DO NOT EDIT.\n')
    f.write('// FMT(nvn_name, image_format, view_format, vertex_format, block_w, block_h, bytes_per_block, aspect, flags)\n')
    f.write(',\n'.join(rows) + ',\n')
with open(os.path.join(OUT, 'texture_layout_formats.inc'), 'w') as f:
    f.write(SPDX + '\n')
    f.write('// Generated by tools/gen_format_table.py from the same rows as nvn_vk_format_table.inc (block geometry only; no Vulkan dependency). One row per NVNformat value. DO NOT EDIT.\n')
    f.write('// TRAIT(name, block_w, block_h, bytes_per_block, compressed, depth, stencil)\n')
    f.write(',\n'.join(traits) + ',\n')
print(len(rows), 'rows')
