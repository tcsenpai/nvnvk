// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// What is known about the in-guest sizes of the NVN object/builder/state structs of the GAME's nnSdk (not of the
// reconstructed 53.105 headers: texture 0x80 instead of 0xC0, texture view 0x10 instead of 0x28, ...).
// `extent` is the highest byte the REAL driver reads or writes through a pointer to that struct (static scan of the
// real implementation, tools/nvn_real_sizes.py): every game allocation is at least that big, no allocation is
// guaranteed to be bigger. The backend NEVER touches the body of such a struct (all host state lives in side tables
// keyed by the guest address); the only users of these numbers are the debug canary (nvn_vk_canary.h) and the notes
// (docs/nvn-layer.md).

#pragma once

#include "nvn_vk_types.h"

namespace NvnVk {

enum class GuestType : u8 {
    Device,
    DeviceBuilder,
    Queue,
    QueueBuilder,
    CommandBuffer,
    MemoryPool,
    MemoryPoolBuilder,
    Buffer,
    BufferBuilder,
    Texture,
    TextureBuilder,
    TextureView,
    Sampler,
    SamplerBuilder,
    TexturePool,
    SamplerPool,
    Program,
    Sync,
    Event,
    EventBuilder,
    Window,
    WindowBuilder,
    BlendState,
    ColorState,
    DepthStencilState,
    MultisampleState,
    PolygonState,
    ChannelMaskState,
    VertexAttribState,
    VertexStreamState,
    Count,
};

struct GuestTypeInfo {
    const char* name;
    u32 header_size; ///< size in the reconstructed NVN 53.105 headers
    u32 extent;      ///< max byte offset+size the real driver accesses (lower bound of the real size)
};

inline constexpr GuestTypeInfo kGuestTypes[] = {
    {"NVNdevice", 0x3000, 0x1b60},
    {"NVNdeviceBuilder", 0x40, 0x18},
    {"NVNqueue", 0x2000, 0x1798},
    {"NVNqueueBuilder", 0x40, 0x3c},
    {"NVNcommandBuffer", 0xa0, 0xa0},
    {"NVNmemoryPool", 0x100, 0x100},
    {"NVNmemoryPoolBuilder", 0x40, 0x40},
    {"NVNbuffer", 0x30, 0x30},
    {"NVNbufferBuilder", 0x40, 0x28},
    {"NVNtexture", 0xc0, 0x80},
    {"NVNtextureBuilder", 0x80, 0x68},
    {"NVNtextureView", 0x28, 0x10},
    {"NVNsampler", 0x30, 0x40},
    {"NVNsamplerBuilder", 0x60, 0x30},
    {"NVNtexturePool", 0x20, 0x20},
    {"NVNsamplerPool", 0x20, 0x20},
    {"NVNprogram", 0xc0, 0x80},
    {"NVNsync", 0x40, 0x38},
    {"NVNevent", 0x40, 0x28},
    {"NVNeventBuilder", 0x20, 0x10},
    {"NVNwindow", 0x180, 0x148},
    {"NVNwindowBuilder", 0x40, 0x30},
    {"NVNblendState", 0x8, 0x8},
    {"NVNcolorState", 0x4, 0x4},
    {"NVNdepthStencilState", 0x8, 0x8},
    {"NVNmultisampleState", 0x18, 0x18},
    {"NVNpolygonState", 0x4, 0x4},
    {"NVNchannelMaskState", 0x4, 0x4},
    {"NVNvertexAttribState", 0x4, 0x4},
    {"NVNvertexStreamState", 0x8, 0x8},
};
static_assert(sizeof(kGuestTypes) / sizeof(kGuestTypes[0]) == static_cast<std::size_t>(GuestType::Count));

[[nodiscard]] constexpr const GuestTypeInfo& InfoOf(GuestType t) {
    return kGuestTypes[static_cast<std::size_t>(t)];
}

} // namespace NvnVk
