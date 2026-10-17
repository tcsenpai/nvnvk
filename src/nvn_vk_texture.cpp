// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_env.h"
#include "nvn_vk_firstuse.h"
#include <bit>
#include <array>
#include <cstring>
#include <cstdlib>
#include <mutex>
#include <set>

#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#include <vk_mem_alloc.h>

#include "nvn_vk_runtime.h"
#include "nvn_vk_barrier_stats.h"
#include "texture_layout.h"

namespace NvnVk {

namespace {

using Nvn::TextureTarget;

struct ImageShape {
    VkImageType type{};
    VkImageCreateFlags flags{};
    VkExtent3D extent{};
    u32 layers{1};
    bool is_3d{};
};

bool ShapeFor(const TextureParams& p, ImageShape& s) {
    const u32 w = static_cast<u32>(std::max(1, p.width));
    const u32 h = static_cast<u32>(std::max(1, p.height));
    const u32 d = static_cast<u32>(std::max(1, p.depth));
    switch (static_cast<TextureTarget>(p.target)) {
    case TextureTarget::_1D:
        s = {VK_IMAGE_TYPE_1D, 0, {w, 1, 1}, 1, false};
        return true;
    case TextureTarget::_1D_ARRAY:
        s = {VK_IMAGE_TYPE_1D, 0, {w, 1, 1}, h, false}; // NVN: layer count of 1D arrays is the height
        return true;
    case TextureTarget::_2D:
    case TextureTarget::RECTANGLE:
    case TextureTarget::_2D_MULTISAMPLE:
        s = {VK_IMAGE_TYPE_2D, 0, {w, h, 1}, 1, false};
        return true;
    case TextureTarget::_2D_ARRAY:
    case TextureTarget::_2D_MULTISAMPLE_ARRAY:
        // A square array of >= 6 layers may be viewed as a cube map (the game does: 32x32x6 -> CUBEMAP view).
        s = {VK_IMAGE_TYPE_2D, (d >= 6 && w == h && static_cast<TextureTarget>(p.target) == TextureTarget::_2D_ARRAY)
                                   ? static_cast<VkImageCreateFlags>(VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT)
                                   : 0u, {w, h, 1}, d, false};
        return true;
    case TextureTarget::_3D:
        s = {VK_IMAGE_TYPE_3D, VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT, {w, h, d}, 1, true};
        return true;
    case TextureTarget::CUBEMAP:
        s = {VK_IMAGE_TYPE_2D, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, {w, h, 1}, 6, false};
        return true;
    case TextureTarget::CUBEMAP_ARRAY:
        s = {VK_IMAGE_TYPE_2D, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, {w, h, 1}, d, false};
        return true;
    default:
        return false;
    }
}

u32 MaxLevels(const VkExtent3D& e) {
    return std::bit_width(std::max({e.width, e.height, e.depth}));
}

VkSampleCountFlagBits SampleCount(s32 n) {
    switch (n) {
    case 2: return VK_SAMPLE_COUNT_2_BIT;
    case 4: return VK_SAMPLE_COUNT_4_BIT;
    case 8: return VK_SAMPLE_COUNT_8_BIT;
    case 16: return VK_SAMPLE_COUNT_16_BIT;
    default: return VK_SAMPLE_COUNT_1_BIT;
    }
}

VkComponentSwizzle Swz(u8 s, bool alpha_one) {
    using S = Nvn::TextureSwizzle;
    switch (static_cast<S>(s)) {
    case S::ZERO: return VK_COMPONENT_SWIZZLE_ZERO;
    case S::ONE: return VK_COMPONENT_SWIZZLE_ONE;
    case S::R: return VK_COMPONENT_SWIZZLE_R;
    case S::G: return VK_COMPONENT_SWIZZLE_G;
    case S::B: return VK_COMPONENT_SWIZZLE_B;
    case S::A: return alpha_one ? VK_COMPONENT_SWIZZLE_ONE : VK_COMPONENT_SWIZZLE_A;
    default: return VK_COMPONENT_SWIZZLE_IDENTITY;
    }
}

VkImageViewType ViewTypeFor(TextureTarget t) {
    switch (t) {
    case TextureTarget::_1D: return VK_IMAGE_VIEW_TYPE_1D;
    case TextureTarget::_1D_ARRAY: return VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    case TextureTarget::_3D: return VK_IMAGE_VIEW_TYPE_3D;
    case TextureTarget::_2D_ARRAY:
    case TextureTarget::_2D_MULTISAMPLE_ARRAY: return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    case TextureTarget::CUBEMAP: return VK_IMAGE_VIEW_TYPE_CUBE;
    case TextureTarget::CUBEMAP_ARRAY: return VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    default: return VK_IMAGE_VIEW_TYPE_2D;
    }
}

} // namespace

u64 ViewParams::Key() const {
    // 64-bit mix of every field that distinguishes a VkImageView.
    u64 h = 0xcbf29ce484222325ull;
    auto mix = [&](u64 v) {
        h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h *= 0x100000001b3ull;
    };
    mix(base_level);
    mix(level_count);
    mix(base_layer);
    mix(layer_count);
    mix(static_cast<u64>(format));
    mix(static_cast<u64>(type));
    mix(aspect);
    mix(static_cast<u64>(swizzle.r) | static_cast<u64>(swizzle.g) << 8 | static_cast<u64>(swizzle.b) << 16 |
        static_cast<u64>(swizzle.a) << 24);
    return h;
}

std::shared_ptr<Texture> Texture::Create(Context& ctx, const TextureParams& params, std::shared_ptr<MemoryPool> pool,
                                         s64 pool_offset) {
    std::shared_ptr<Texture> tex{new Texture(ctx)};
    tex->params = params;
    tex->pool = std::move(pool);
    tex->pool_offset = pool_offset;
    if (!tex->Init()) {
        return nullptr;
    }
    Runtime::Get().texture_backing->OnTextureCreate(*tex);
    return tex;
}

std::shared_ptr<Texture> Texture::CreateStandalone(Context& ctx, s32 width, s32 height) {
    std::shared_ptr<Texture> tex{new Texture(ctx)};
    tex->standalone = true;
    tex->params.target = static_cast<u32>(Nvn::TextureTarget::_2D);
    tex->params.format = static_cast<u32>(Nvn::Format::RGBA8);
    tex->params.width = width;
    tex->params.height = height;
    tex->params.flags = static_cast<u32>(Nvn::TextureFlags::DISPLAY);
    if (!tex->Init()) {
        return nullptr;
    }
    return tex;
}

static bool BuildImageInfo(Context& ctx, const TextureParams& params, bool gpu_only, ResolvedFormat& fmt, ImageShape& shape,
                           VkImageCreateInfo& ci, VkImageFormatListCreateInfo& list, VkFormat (&formats)[2]) {
    if (static_cast<TextureTarget>(params.target) == TextureTarget::BUFFER) {
        ReportNotImplementedFeature("nvnTextureInitialize", "TEXTURE_BUFFER target (texel buffer views)");
        return false;
    }
    if (!ShapeFor(params, shape)) {
        NVNVK_LOG_ERROR("nvnTextureInitialize: invalid target %u", params.target);
        return false;
    }
    fmt = ResolveFormat(ctx, params.format, gpu_only);
    if (!fmt.supported) {
        NVNVK_LOG_ERROR("nvnTextureInitialize: unsupported format %u", params.format);
        return false;
    }
    ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.flags = shape.flags;
    ci.imageType = shape.type;
    ci.format = fmt.image;
    ci.extent = shape.extent;
    ci.mipLevels = std::clamp(static_cast<u32>(std::max(1, params.levels)), 1u, MaxLevels(shape.extent));
    ci.arrayLayers = shape.layers;
    ci.samples = SampleCount(params.samples);
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = fmt.usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (ci.samples != VK_SAMPLE_COUNT_1_BIT) {
        ci.usage &= ~VK_IMAGE_USAGE_STORAGE_BIT;
    }
    if (fmt.view != fmt.image) {
        formats[0] = fmt.image;
        formats[1] = fmt.view;
        list = {VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
        list.viewFormatCount = 2;
        list.pViewFormats = formats;
        ci.pNext = &list;
        ci.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    }
    return true;
}

bool Texture::Init() {
    ImageShape shape;
    VkImageCreateInfo ci;
    VkImageFormatListCreateInfo list;
    VkFormat formats[2];
    // a CPU_NO_ACCESS pool: the CPU never reads or writes the texels (ResolveFormat may then prefer a renderable format)
    const bool gpu_only = pool && pool->kind == MemoryPool::Kind::DeviceLocal;
    if (!BuildImageInfo(ctx, params, gpu_only, format, shape, ci, list, formats)) {
        return false;
    }
    usage = ci.usage;
    levels = ci.mipLevels;
    layers = shape.layers;
    width = shape.extent.width;
    height = shape.extent.height;
    depth_or_1 = shape.extent.depth;
    samples = ci.samples;
    is_3d = shape.is_3d;
    aspect = format.info->aspect;

    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    ai.priority = 0.5f;
    if (static_cast<u64>(width) * height * layers >= 1024u * 1024u) {
        ai.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
    }
    VmaAllocation alloc{};
    FirstUse::Scope fu_img{FirstUse::kImage};
    const VkResult r = vmaCreateImage(ctx.allocator, &ci, &ai, &image, &alloc, nullptr);
    if (r != VK_SUCCESS) {
        NVNVK_LOG_ERROR("nvnTextureInitialize: image creation failed: %s (%ux%ux%u fmt %s)", VkResultName(r),
                        width, height, depth_or_1, format.info->name);
        image = VK_NULL_HANDLE;
        return false;
    }
    allocation_ = alloc;
    const StorageRequirements req = QueryStorage(params);
    storage_size = req.size;
    storage_alignment = req.alignment;
    return true;
}

Texture::~Texture() {
    if (!image) {
        return;
    }
    if (!standalone) {
        Runtime::Get().texture_backing->OnTextureFinalize(*this);
    }
    Context* c = &ctx;
    VkImage img = image;
    void* alloc = allocation_;
    std::vector<VkImageView> views;
    for (auto& [key, v] : views_) {
        views.push_back(v);
    }
    c->DeferDestroy([c, img, alloc, views = std::move(views)] {
        for (VkImageView v : views) {
            vkDestroyImageView(c->device, v, nullptr);
        }
        vmaDestroyImage(c->allocator, img, static_cast<VmaAllocation>(alloc));
    });
}

TextureLayout::TextureParams Texture::LayoutParams(const TextureParams& params) {
    TextureLayout::TextureParams lp;
    lp.target = params.target;
    lp.format = params.format;
    lp.flags = params.flags;
    lp.width = params.width;
    lp.height = params.height;
    lp.depth = params.depth;
    lp.levels = params.levels;
    lp.samples = params.samples;
    lp.stride = params.stride;
    lp.packaged.present = params.has_packaged_layout;
    std::memcpy(lp.packaged.bytes.data(), params.packaged_layout, 8);
    return lp;
}

Texture::StorageRequirements Texture::QueryStorage(const TextureParams& params) {
    // NVN's answers are the real driver's block-linear / pitch-linear layout, independent of what Vulkan needs for the
    // host image (the texels stay in pool memory in that layout): see texture_layout.h, verified against the real
    // values of all 490 textures of the game.
    const TextureLayout::Layout layout = TextureLayout::ComputeLayout(LayoutParams(params));
    StorageRequirements out;
    if (!layout.valid) {
        NVNVK_LOG_ERROR("texture storage query: %s (target %u format %u flags 0x%x %dx%dx%d levels %d)",
                        layout.error ? layout.error : "invalid parameters", params.target, params.format, params.flags,
                        params.width, params.height, params.depth, params.levels);
        return out;
    }
    out.size = layout.size;
    out.alignment = layout.alignment;
    out.valid = true;
    return out;
}

ViewParams Texture::MakeView(const Guest::TextureViewData* view, ViewPurpose purpose) const {
    using namespace Guest::ViewSet;
    const u32 set = view ? view->set_mask : 0;
    ViewParams v;
    v.base_level = (set & Levels) ? static_cast<u32>(view->base_level) : 0;
    v.level_count = (set & Levels) ? static_cast<u32>(view->num_levels) : levels - v.base_level;
    const u32 total_layers = is_3d ? depth_or_1 : layers;
    v.base_layer = (set & Layers) ? static_cast<u32>(view->min_layer) : 0;
    v.layer_count = (set & Layers) ? static_cast<u32>(view->num_layers) : total_layers - v.base_layer;
    if (v.base_level >= levels) v.base_level = levels - 1;
    v.level_count = std::clamp(v.level_count, 1u, levels - v.base_level);
    if (v.base_layer >= total_layers) v.base_layer = total_layers - 1;
    v.layer_count = std::clamp(v.layer_count, 1u, total_layers - v.base_layer);

    const ResolvedFormat vf = (set & Format) ? ResolveFormat(ctx, view->format, format.gpu_only) : format;
    v.format = vf.supported ? vf.view : format.view;
    const u32 ds_mode = (set & DsMode) ? view->ds_mode : params.ds_mode;
    const u8* swz = (set & Swizzle) ? view->swizzle : params.swizzle;
    const bool alpha_one = format.info->flags & FormatFlag::AlphaOne;
    // NVN channel selection, then what each NVN channel reads from the view format (identity except for the 16-bit packed formats)
    const VkComponentMapping& base = vf.supported ? vf.base_swizzle : format.base_swizzle;
    const VkComponentSwizzle base_of[4] = {base.r, base.g, base.b, base.a};
    auto compose = [&](u32 p) {
        VkComponentSwizzle c = Swz(swz[p], alpha_one);
        if (c == VK_COMPONENT_SWIZZLE_IDENTITY) {
            c = static_cast<VkComponentSwizzle>(VK_COMPONENT_SWIZZLE_R + p);
        }
        if (c >= VK_COMPONENT_SWIZZLE_R && c <= VK_COMPONENT_SWIZZLE_A) {
            const VkComponentSwizzle b = base_of[c - VK_COMPONENT_SWIZZLE_R];
            if (b != VK_COMPONENT_SWIZZLE_IDENTITY) {
                c = b;
            }
        }
        return c;
    };
    v.swizzle = {compose(0), compose(1), compose(2), compose(3)};
    v.aspect = aspect;
    if (purpose == ViewPurpose::Attachment) {
        v.level_count = 1;
        v.type = (v.layer_count > 1 || is_3d) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
        v.swizzle = {};
    } else {
        const TextureTarget target = (set & Target) ? static_cast<TextureTarget>(view->target)
                                                    : static_cast<TextureTarget>(params.target);
        v.type = ViewTypeFor(target);
        if (v.type == VK_IMAGE_VIEW_TYPE_3D) {
            v.base_layer = 0;
            v.layer_count = 1;
        }
        if (format.info->IsDepthStencil() && (aspect & VK_IMAGE_ASPECT_STENCIL_BIT) && (aspect & VK_IMAGE_ASPECT_DEPTH_BIT)) {
            v.aspect = ds_mode == static_cast<u32>(Nvn::TextureDepthStencilMode::STENCIL) ? VK_IMAGE_ASPECT_STENCIL_BIT
                                                                                           : VK_IMAGE_ASPECT_DEPTH_BIT;
        }
    }
    return v;
}

VkImageView Texture::GetView(const ViewParams& vp) {
    const u64 key = vp.Key();
    std::scoped_lock lock{views_mutex_};
    if (const auto it = views_.find(key); it != views_.end()) {
        return it->second;
    }
    VkImageViewUsageCreateInfo usage_info{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
    usage_info.usage = usage;
    if (vp.format != format.image) {
        usage_info.usage &= ~VK_IMAGE_USAGE_STORAGE_BIT; // sRGB views cannot be storage images
    }
    VkImageViewCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ci.pNext = &usage_info;
    ci.image = image;
    ci.viewType = vp.type;
    ci.format = vp.format;
    ci.components = vp.swizzle;
    ci.subresourceRange = {vp.aspect, vp.base_level, vp.level_count, vp.base_layer, vp.layer_count};
    VkImageView view{};
    FirstUse::Scope fu_view{FirstUse::kView};
    const VkResult r = vkCreateImageView(ctx.device, &ci, nullptr, &view);
    if (r != VK_SUCCESS) {
        NVNVK_LOG_ERROR("vkCreateImageView failed: %s (format %d type %d)", VkResultName(r),
                        static_cast<int>(vp.format), static_cast<int>(vp.type));
        return VK_NULL_HANDLE;
    }
    views_.emplace(key, view);
    return view;
}

void FullMemoryBarrier(VkCommandBuffer cmd) {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    NoteBarrier(dep);
    vkCmdPipelineBarrier2(cmd, &dep);
}

namespace {
/// Access flags that belong to an image layout (everything else is covered by the full memory barrier that
/// always precedes layout changes: FullMemoryBarrier is emitted by the callers' PreTransfer/BeginRendering).
VkAccessFlags2 AccessForLayout(VkImageLayout layout, bool as_source) {
    switch (layout) {
    case VK_IMAGE_LAYOUT_UNDEFINED:
        return 0;
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
        return VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | (as_source ? 0 : VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT);
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
        return VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
               (as_source ? 0 : VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT);
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
        return as_source ? 0 : VK_ACCESS_2_TRANSFER_READ_BIT;
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
        return VK_ACCESS_2_TRANSFER_WRITE_BIT;
    default:
        return VK_ACCESS_2_MEMORY_WRITE_BIT | (as_source ? 0 : VK_ACCESS_2_MEMORY_READ_BIT);
    }
}
} // namespace

bool PreciseBarriersEnabled() {
    static const bool on = [] {
        const char* e = ::NvnVk::GetEnv("NVNVK_FULL_BARRIERS");
        return !(e && e[0] == '1');
    }();
    return on;
}

namespace {
constexpr VkPipelineStageFlags2 kShaderStages =
    VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
    VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT | VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |
    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
constexpr VkPipelineStageFlags2 kAttachmentStages =
    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
    VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;

/// The pipeline stages that use an image in `layout` (the accesses an image barrier out of / into that layout has to order):
/// attachment layouts are used by the attachment stages only, shader-read by the shader stages, transfer layouts by the transfer
/// stages; anything else (GENERAL for storage writes, UNDEFINED, PRESENT ...) keeps ALL_COMMANDS.
VkPipelineStageFlags2 StagesForLayout(VkImageLayout layout) {
    switch (layout) {
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
        return VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
        return VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
        return VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | kShaderStages;
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
        return kShaderStages;
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
        return VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    default:
        return VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    }
}
} // namespace

namespace {
std::atomic<u64> g_layout_epoch{1};
}
u64 LayoutEpoch() { return g_layout_epoch.load(std::memory_order_acquire); }
void BumpLayoutEpoch() { g_layout_epoch.fetch_add(1, std::memory_order_release); }

void TransitionTexture(VkCommandBuffer cmd, Texture& tex, VkImageLayout new_layout) {
    if (tex.layout == new_layout) {
        return;
    }
    BumpLayoutEpoch();
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.srcAccessMask = AccessForLayout(tex.layout, true);
    b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.dstAccessMask = AccessForLayout(new_layout, false);
    b.oldLayout = tex.layout;
    b.newLayout = new_layout;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = tex.image;
    // 3D images created 2D_ARRAY_COMPATIBLE: REMAINING covers all depth slices with and without maintenance9.
    b.subresourceRange = {tex.aspect, 0, tex.levels, 0, tex.is_3d ? VK_REMAINING_ARRAY_LAYERS : tex.layers};
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &b;
    NoteBarrier(dep);
    vkCmdPipelineBarrier2(cmd, &dep);
    tex.layout = new_layout;
}

void TransitionTextures(VkCommandBuffer cmd, const std::vector<LayoutTransition>& list, TransitionBarrier memory) {
    std::vector<VkImageMemoryBarrier2> barriers;
    barriers.reserve(list.size());
    const bool precise = PreciseBarriersEnabled();
    for (const LayoutTransition& t : list) {
        Texture& tex = *t.tex;
        if (tex.layout == t.layout) {
            continue;
        }
        BumpLayoutEpoch();
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b.srcStageMask = precise ? StagesForLayout(tex.layout) : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.srcAccessMask = AccessForLayout(tex.layout, true);
        b.dstStageMask = precise ? StagesForLayout(t.layout) : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.dstAccessMask = AccessForLayout(t.layout, false);
        b.oldLayout = tex.layout;
        b.newLayout = t.layout;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = tex.image;
        b.subresourceRange = {tex.aspect, 0, tex.levels, 0, tex.is_3d ? VK_REMAINING_ARRAY_LAYERS : tex.layers};
        barriers.push_back(b);
        tex.layout = t.layout;
    }
    if (barriers.empty() && memory == TransitionBarrier::None) {
        return;
    }
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    if (memory == TransitionBarrier::Attachments) {
        mb.srcStageMask = kAttachmentStages;
        mb.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        mb.dstStageMask = kAttachmentStages;
        mb.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                           VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    } else {
        mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    }
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = memory != TransitionBarrier::None ? 1 : 0;
    dep.pMemoryBarriers = &mb;
    dep.imageMemoryBarrierCount = static_cast<u32>(barriers.size());
    dep.pImageMemoryBarriers = barriers.data();
    NoteBarrier(dep);
    vkCmdPipelineBarrier2(cmd, &dep);
}

ResolvedHandle ResolveTextureHandle(TexturePool& textures, SamplerPool* samplers, u64 handle) {
    ResolvedHandle out;
    const u32 tex_id = static_cast<u32>(handle) & kHandleTextureMask;
    const u32 smp_id = static_cast<u32>(handle >> kHandleSamplerShift) & 0xFFF;
    {
        std::scoped_lock lock{textures.mutex};
        if (tex_id < textures.entries.size()) {
            out.texture = textures.entries[tex_id].texture.lock();
            out.view = out.texture ? textures.entries[tex_id].vk_view : VkImageView{}; // an expired slot is an empty slot
        }
    }
    if (samplers) {
        std::scoped_lock lock{samplers->mutex};
        if (smp_id < samplers->entries.size() && samplers->entries[smp_id]) {
            out.sampler = samplers->entries[smp_id];
            out.vk_sampler = out.sampler->sampler;
        }
    }
    return out;
}

// ---- Sampler ---------------------------------------------------------------------------------------

namespace {

VkSamplerAddressMode Wrap(u32 mode, bool nearest) {
    using W = Nvn::WrapMode;
    switch (static_cast<W>(mode)) {
    case W::REPEAT: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    case W::MIRRORED_REPEAT: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
    case W::CLAMP_TO_EDGE: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    case W::CLAMP_TO_BORDER: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    case W::CLAMP: // GL_CLAMP: same filter dependent choice as Eden's Maxwell->Vulkan mapping
        return nearest ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    case W::MIRROR_CLAMP:
    case W::MIRROR_CLAMP_TO_EDGE:
    case W::MIRROR_CLAMP_TO_BORDER: return VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
    default: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    }
}

VkCompareOp Compare(u32 func) {
    using C = Nvn::CompareFunc;
    switch (static_cast<C>(func)) {
    case C::NEVER: return VK_COMPARE_OP_NEVER;
    case C::LESS: return VK_COMPARE_OP_LESS;
    case C::EQUAL: return VK_COMPARE_OP_EQUAL;
    case C::LEQUAL: return VK_COMPARE_OP_LESS_OR_EQUAL;
    case C::GREATER: return VK_COMPARE_OP_GREATER;
    case C::NOTEQUAL: return VK_COMPARE_OP_NOT_EQUAL;
    case C::GEQUAL: return VK_COMPARE_OP_GREATER_OR_EQUAL;
    default: return VK_COMPARE_OP_ALWAYS;
    }
}

} // namespace

std::shared_ptr<Sampler> Sampler::Create(Context& ctx, const Guest::SamplerBuilderData& d) {
    {
        // One Info line per distinct combination, so a run shows which sampler settings the game really requests (and how the
        // anisotropy ends up clamped), e.g. to compare the sharpness of grazing surfaces with Eden's `1 << TSC code` decode.
        static std::mutex seen_mutex;
        static std::set<std::array<u32, 8>> seen;
        const std::array<u32, 8> key{std::bit_cast<u32>(d.max_anisotropy), d.min_filter, d.mag_filter,
                                     std::bit_cast<u32>(d.lod_bias), std::bit_cast<u32>(d.lod_min), std::bit_cast<u32>(d.lod_max),
                                     d.compare_mode, d.reduction};
        std::scoped_lock lock{seen_mutex};
        if (seen.insert(key).second) {
            NVNVK_LOG_INFO("sampler: max anisotropy %.2f (device max %.1f), min filter %u, mag filter %u, lod bias %.3f clamp [%.3f, %.3f] "
                           "snap %.3f, compare %u, reduction %u",
                           d.max_anisotropy, ctx.caps.max_sampler_anisotropy, d.min_filter, d.mag_filter, d.lod_bias, d.lod_min, d.lod_max,
                           d.lod_snap, d.compare_mode, d.reduction);
        }
    }
    std::shared_ptr<Sampler> s{new Sampler(ctx)};
    s->data = d;
    using M = Nvn::MinFilter;
    const auto min = static_cast<M>(d.min_filter);
    const bool min_linear = min == M::LINEAR || min == M::LINEAR_MIPMAP_NEAREST || min == M::LINEAR_MIPMAP_LINEAR;
    const bool mip_linear = min == M::NEAREST_MIPMAP_LINEAR || min == M::LINEAR_MIPMAP_LINEAR;
    const bool mip_enabled = min != M::NEAREST && min != M::LINEAR;
    VkSamplerCreateInfo ci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    ci.magFilter = d.mag_filter == static_cast<u32>(Nvn::MagFilter::LINEAR) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    ci.minFilter = min_linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    ci.mipmapMode = mip_linear ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    const bool nearest = !min_linear;
    ci.addressModeU = Wrap(d.wrap[0], nearest);
    ci.addressModeV = Wrap(d.wrap[1], nearest);
    ci.addressModeW = Wrap(d.wrap[2], nearest);
    ci.mipLodBias = d.lod_bias;
    // NVNVK_ANISO_FORCE=<ratio>: anisotropic filtering of every trilinear/bilinear mip-mapped colour sampler at least at that ratio
    // (like Eden's `max_anisotropy` setting); default: exactly what the game asked for.
    static const float forced = [] {
        const char* e = ::NvnVk::GetEnv("NVNVK_ANISO_FORCE");
        return e ? static_cast<float>(std::atof(e)) : 0.0f;
    }();
    float aniso = d.max_anisotropy;
    if (forced > aniso && min_linear && mip_enabled &&
        d.compare_mode != static_cast<u32>(Nvn::CompareMode::COMPARE_R_TO_TEXTURE)) {
        aniso = forced;
    }
    ci.anisotropyEnable = aniso > 1.0f ? VK_TRUE : VK_FALSE;
    ci.maxAnisotropy = std::min(aniso, ctx.caps.max_sampler_anisotropy);
    if (d.compare_mode == static_cast<u32>(Nvn::CompareMode::COMPARE_R_TO_TEXTURE)) {
        ci.compareEnable = VK_TRUE;
        ci.compareOp = Compare(d.compare_func);
    }
    ci.minLod = d.lod_min;
    ci.maxLod = mip_enabled ? d.lod_max : 0.25f;
    VkSamplerReductionModeCreateInfo red{VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO};
    if (d.reduction != static_cast<u32>(Nvn::SamplerReduction::AVERAGE)) {
        red.reductionMode = d.reduction == static_cast<u32>(Nvn::SamplerReduction::MIN) ? VK_SAMPLER_REDUCTION_MODE_MIN
                                                                                         : VK_SAMPLER_REDUCTION_MODE_MAX;
        red.pNext = ci.pNext;
        ci.pNext = &red;
    }
    VkSamplerCustomBorderColorCreateInfoEXT border{VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT};
    if (ctx.caps.custom_border_color) {
        std::memcpy(&border.customBorderColor, d.border, sizeof(d.border));
        border.format = VK_FORMAT_UNDEFINED;
        border.pNext = ci.pNext;
        ci.pNext = &border;
        ci.borderColor = d.border_kind == 0 ? VK_BORDER_COLOR_FLOAT_CUSTOM_EXT : VK_BORDER_COLOR_INT_CUSTOM_EXT;
    } else {
        const bool opaque = d.border_kind == 0 ? (std::bit_cast<float>(d.border[3]) > 0.5f) : d.border[3] != 0;
        const bool white = d.border_kind == 0 ? (std::bit_cast<float>(d.border[0]) > 0.5f) : d.border[0] != 0;
        ci.borderColor = !opaque ? VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK
                                 : (white ? VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE : VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK);
    }
    FirstUse::Scope fu_smp{FirstUse::kSampler};
    const VkResult r = vkCreateSampler(ctx.device, &ci, nullptr, &s->sampler);
    if (r != VK_SUCCESS) {
        NVNVK_LOG_ERROR("vkCreateSampler failed: %s", VkResultName(r));
        return nullptr;
    }
    return s;
}

Sampler::~Sampler() {
    if (sampler) {
        Context* c = &ctx;
        VkSampler s = sampler;
        c->DeferDestroy([c, s] { vkDestroySampler(c->device, s, nullptr); });
    }
}

} // namespace NvnVk
