// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Host-side state of the value-type NVN structs (builders, state objects, texture views). The game owns the
// guest structs and its NVN is NOT the layout of the reconstructed headers (see nvn_vk_real_sizes.h). Each struct below
// lives in a side table keyed by the guest address (nvn_vk_struct_table.h), except the builders with an in-body encoding
// in builder-state body mode (nvn_vk_builder_state.h, nvn_vk_builder_codec.h: their encoded size is bounded by the real
// extent; the structs here have no size constraint).
//
// Runtime objects (device, queue, memory pool, texture, ...) own Vulkan resources and are kept in side tables
// keyed by the guest address too (see nvn_vk_runtime.h).

#pragma once

#include "catalog/nvn_types.h"
#include "nvn_vk_types.h"

namespace NvnVk::Guest {

struct DeviceBuilderData {
    u32 flags;
};

namespace QueueSet {
inline constexpr u8 Command = 1, Compute = 2, Control = 4, FlushThreshold = 8;
}

struct QueueBuilderData {
    u64 device;
    u32 flags;
    u32 priority; ///< default 100 (real SetDefaults)
    /// The real getters return "was it set" and the stored value (0 if not); unset sizes mean the device defaults.
    u8 set_mask; ///< QueueSet bits
    u32 command_memory_size;
    u32 compute_memory_size;
    u32 control_memory_size;
    u32 command_flush_threshold;
    u64 queue_memory;
    u32 queue_memory_size;
};

struct MemoryPoolBuilderData {
    u64 device;
    u64 storage;
    u64 size;
    u32 flags;
};

struct BufferBuilderData {
    u64 device;
    u64 pool;
    s64 offset;
    u64 size;
};

struct TextureBuilderData {
    u64 device;
    u64 pool;
    s64 offset;
    s64 stride;
    u64 packaged_data;
    bool has_packaged_layout;
    u8 packaged_layout[8];
    s32 width;
    s32 height;
    s32 depth;
    s32 levels;
    s32 samples;
    u32 target;
    u32 format;
    u32 flags;
    u32 ds_mode;
    u32 gl_name;
    u8 swizzle[4];
};

struct SamplerBuilderData {
    float lod_bias;
    float lod_min;
    float lod_max;
    float lod_snap;
    float max_anisotropy;
    u32 border[4]; // raw bits of the border colour
    u8 min_filter;
    u8 mag_filter;
    u8 wrap[3]; // s, t, r
    u8 compare_mode;
    u8 compare_func;
    u8 reduction;
    u8 border_kind; // 0 float, 1 int, 2 uint
};

struct EventBuilderData {
    u64 pool;
    s64 offset;
};

struct WindowBuilderData {
    u64 device;
    u64 native_window;
    u64 textures[Nvn::DeviceConstantsNX::MAX_TEXTURES_PER_WINDOW];
    s32 num_textures;
    s32 num_active;
    s32 present_interval;
};

/// Which fields of a texture view were set; unset fields mean "inherit from the texture".
namespace ViewSet {
inline constexpr u32 Levels = 1u << 0;
inline constexpr u32 Layers = 1u << 1;
inline constexpr u32 Format = 1u << 2;
inline constexpr u32 Target = 1u << 3;
inline constexpr u32 Swizzle = 1u << 4;
inline constexpr u32 DsMode = 1u << 5;
} // namespace ViewSet

struct TextureViewData {
    u32 set_mask;
    s32 base_level;
    s32 num_levels;
    s32 min_layer;
    s32 num_layers;
    u32 format;
    u32 target;
    u32 ds_mode;
    u8 swizzle[4];
};

// ---- state objects (bit packed; all fit their NVN sizes) -------------------------------------------

struct BlendStateData {
    u64 target : 5;       // blend target index + 1 (0 = unset -> -1)
    u64 eq_rgb : 3;
    u64 eq_alpha : 3;
    u64 src_rgb : 7;
    u64 dst_rgb : 7;
    u64 src_alpha : 7;
    u64 dst_alpha : 7;
    u64 adv_mode : 6;
    u64 adv_overlap : 2;
    u64 adv_premultiplied : 1;
    u64 adv_normalized : 1;
};

struct ColorStateData {
    u32 blend_enable : 8;
    u32 logic_op : 5;
    u32 alpha_func : 4;
};

struct DepthStencilStateData {
    u64 depth_func : 4;
    u64 depth_test : 1;
    u64 depth_write : 1;
    u64 stencil_test : 1;
    u64 front_func : 4;
    u64 front_fail : 4;
    u64 front_depth_fail : 4;
    u64 front_depth_pass : 4;
    u64 back_func : 4;
    u64 back_fail : 4;
    u64 back_depth_fail : 4;
    u64 back_depth_pass : 4;
};

struct MultisampleStateData {
    u8 samples;
    u8 raster_samples;
    u8 coverage_to_color_output;
    u8 coverage_modulation;
    u8 grid_w;
    u8 grid_h;
    u8 flags; // MultisampleFlag
};
namespace MultisampleFlag {
inline constexpr u32 Enable = 1u << 0;
inline constexpr u32 AlphaToCoverage = 1u << 1;
inline constexpr u32 AlphaToCoverageDither = 1u << 2;
inline constexpr u32 CoverageToColor = 1u << 3;
inline constexpr u32 SampleLocations = 1u << 4;
inline constexpr u32 SampleLocationsGrid = 1u << 5;
} // namespace MultisampleFlag

struct PolygonStateData {
    u32 cull : 2;
    u32 front_face : 1;
    u32 mode : 2;
    u32 offset_enables : 3;
};

struct ChannelMaskStateData {
    u32 mask; // 4 bits per render target: r=1 g=2 b=4 a=8
};

struct VertexAttribStateData {
    u32 format : 8;
    u32 stream : 5;
    u32 offset : 19;
};

struct VertexStreamStateData {
    u32 stride;
    u32 divisor;
};

} // namespace NvnVk::Guest
