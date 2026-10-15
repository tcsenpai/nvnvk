// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// High-level NVN commands recorded at nvnCommandBuffer* call time and replayed onto a VkCommandBuffer when the
// list is submitted (Executor, nvn_vk_executor.cpp). A recorded command holds shared_ptrs to the host objects it
// references, so it stays valid even if the guest finalizes them before the list is submitted.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <variant>
#include <type_traits>
#include <vector>

#include "nvn_vk_objects.h"
#include "nvn_vk_rwlock.h"

namespace NvnVk {

/// A byte range of a memory pool addressed through an NVNbufferAddress.
struct BufRef {
    std::shared_ptr<MemoryPool> pool;
    u64 offset{};
    u64 size{}; ///< length the command touches (0 = unknown/whole remaining pool)
    [[nodiscard]] bool Valid() const { return pool && pool->HasBuffer(); }
};

struct TexRef {
    std::shared_ptr<Texture> tex;
    std::optional<Guest::TextureViewData> view; ///< the NVNtextureView passed along, if any
};

struct RegionRef {
    bool whole{true}; ///< no region given: the whole level / layer range of the view
    Nvn::CopyRegion region{};
};

struct ClearValue {
    enum class Kind : u8 { Float, Int, Uint } kind{Kind::Float};
    VkClearColorValue value{};
};

// ---- commands ------------------------------------------------------------------------------------

/// The attachments of a SetRenderTargets command. Boxed: 500 bytes of it would make every Command (the variant below) 520 bytes
/// although the 56 k commands of a heavy frame are almost all 88-byte state commands.
struct RenderTargetRefs {
    std::array<TexRef, 8> color;
    TexRef depth_stencil;
};
struct CmdSetRenderTargets {
    u32 count{};
    std::shared_ptr<const RenderTargetRefs> targets;
};
struct CmdClearColor {
    u32 index{};
    ClearValue value;
    u32 mask{0xF};
};
struct CmdClearDepthStencil {
    float depth{};
    bool depth_mask{};
    u32 stencil{};
    u32 stencil_mask{};
};
struct CmdClearTexture {
    TexRef dst;
    RegionRef region;
    ClearValue value;
    u32 mask{0xF};
};
struct CmdClearBuffer {
    BufRef dst;
    u32 value{};
};
struct CmdCopyBufferToBuffer {
    BufRef src, dst;
    u64 size{};
};
struct CmdCopyBufferToTexture {
    BufRef src;
    TexRef dst;
    RegionRef region;
    s64 row_stride{};
    s64 image_stride{};
    u32 flags{};
};
struct CmdCopyTextureToBuffer {
    TexRef src;
    RegionRef region;
    BufRef dst;
    s64 row_stride{};
    s64 image_stride{};
    u32 flags{};
};
struct CmdCopyTextureToTexture {
    TexRef src, dst;
    RegionRef src_region, dst_region;
    u32 flags{};
};
struct CmdDownsample {
    TexRef src, dst;
};
struct CmdBarrier {
    u32 bits{};
};
struct CmdFenceSync {
    std::shared_ptr<Sync> sync;
    u32 condition{};
    u32 flags{};
};
struct CmdWaitSync {
    std::shared_ptr<Sync> sync;
};
struct CmdSignalEvent {
    std::shared_ptr<Event> event;
    Nvn::EventSignalMode mode{};
    u32 value{};
};
struct CmdWaitEvent {
    std::shared_ptr<Event> event;
    Nvn::EventWaitMode mode{};
    u32 value{};
};
struct CmdUpdateBuffer {
    BufRef dst;
    std::vector<u8> data;
};
struct CmdReportValue {
    BufRef dst;
    u32 value{};
};
struct CmdSetViewports {
    u32 first{};
    std::vector<std::array<float, 4>> rects; ///< x, y, w, h
};
struct CmdSetScissors {
    u32 first{};
    std::vector<std::array<s32, 4>> rects; ///< x, y, w, h
};
struct CmdSetDepthRanges {
    u32 first{};
    std::vector<std::array<float, 2>> ranges; ///< near, far
};
/// nvnCommandBufferDraw{Arrays,Elements}*: one record for every draw flavour (index buffer resolved at record time).
struct CmdDraw {
    u32 mode{};         ///< Nvn::DrawPrimitive
    bool indexed{};
    u32 index_type{};   ///< Nvn::IndexType
    u32 count{};        ///< vertices / indices
    s32 first{};        ///< first vertex (non indexed)
    s32 base_vertex{};
    u32 base_instance{};
    u32 instance_count{1};
    BufRef index;       ///< indexed: pool + offset of the first index
    BufRef indirect;    ///< DrawArraysIndirect / DrawElementsIndirect: pool + offset of the command struct (GL layout == Vulkan layout)
    BufRef byte_count;  ///< DrawTransformFeedback: counter buffer (bytes captured into buffer 0); vertex count = bytes / byte_stride
    u32 byte_stride{};
};
struct CmdDispatch {
    u32 x{}, y{}, z{};
};
/// nvnCommandBufferReportCounter / ResetCounter.
struct CmdReportCounter {
    u32 type{}; ///< Nvn::CounterType
    BufRef dst;
};
struct CmdResetCounter {
    u32 type{};
};
/// nvnCommandBufferSetRenderEnable / SetRenderEnableConditional.
struct CmdRenderEnable {
    enum class Kind : u8 { Enable, Disable, Conditional } kind{Kind::Enable};
    u32 mode{}; ///< Nvn::ConditionalRenderMode (Conditional)
    BufRef counter;
};
/// nvnCommandBuffer{Begin,End,Pause,Resume,Draw}TransformFeedback. `counter` is the NVN counter buffer address (4 byte
/// aligned byte count of transform feedback buffer 0); Draw also carries the primitive.
struct CmdTransformFeedback {
    enum class Kind : u8 { Begin, End, Pause, Resume, Draw } kind{Kind::Begin};
    u32 mode{}; ///< Draw: Nvn::DrawPrimitive
    BufRef counter;
};
struct CommandList;
struct CmdCallCommands {
    std::shared_ptr<const CommandList> list;
};

/// Draw-time state and bindings, applied to the executor's persistent graphics state by Executor::Do(CmdState).
/// Buffer bindings carry the resolved pool in `object` (p = device address, f[0] = size).
enum class StateId : u16 {
    BindBlend, BindChannelMask, BindColor, BindDepthStencil, BindMultisample, BindPolygon,
    BindVertexAttribs, BindVertexStreams, BindVertexBuffers, BindUniformBuffers, BindStorageBuffers,
    BindTextures, BindSeparateTextures, BindSeparateSamplers, BindImages, BindProgram,
    BindTransformFeedbackBuffers, SetTexturePool, SetSamplerPool, SetShaderScratchMemory,
    SetBlendColor, SetAlphaRef, SetDepthBounds, SetDepthClamp, SetLineWidth, SetPointSize,
    SetPolygonOffsetClamp, SetPrimitiveRestart, SetRasterizerDiscard, SetSampleMask,
    SetStencilMask, SetStencilRef, SetStencilValueMask, SetPatchSize, SetTessLevels, Count,
};
/// Byte payload of a CmdState (state-object snapshots of 4-8 bytes, texture handle arrays, vertex attribute / stream tables): up to
/// kInline bytes live inside the command, so the ~200 state binds of a frame need no heap allocation (and no free on whichever thread
/// drops the list). Same interface subset as the std::vector<u8> it replaces (empty / size / data); larger payloads use the heap.
class SmallBlob {
public:
    static constexpr std::size_t kInline = 48;

    SmallBlob() noexcept = default;
    /// `n` zero bytes.
    explicit SmallBlob(std::size_t n) : size_(n) {
        if (n > kInline) {
            heap_ = new std::uint8_t[n]();
        } else {
            std::memset(inl_, 0, kInline);
        }
    }
    SmallBlob(const SmallBlob& o) : SmallBlob(o.size_) { std::memcpy(data(), o.data(), size_); }
    SmallBlob(SmallBlob&& o) noexcept : size_(o.size_) {
        if (size_ > kInline) {
            heap_ = o.heap_;
            o.size_ = 0;
        } else {
            std::memcpy(inl_, o.inl_, size_);
        }
    }
    SmallBlob& operator=(const SmallBlob& o) {
        if (this != &o) {
            SmallBlob tmp(o);
            *this = std::move(tmp);
        }
        return *this;
    }
    SmallBlob& operator=(SmallBlob&& o) noexcept {
        if (this != &o) {
            Release();
            size_ = o.size_;
            if (size_ > kInline) {
                heap_ = o.heap_;
                o.size_ = 0;
            } else {
                std::memcpy(inl_, o.inl_, size_);
            }
        }
        return *this;
    }
    ~SmallBlob() { Release(); }

    [[nodiscard]] bool empty() const { return size_ == 0; }
    [[nodiscard]] std::size_t size() const { return size_; }
    [[nodiscard]] std::uint8_t* data() { return size_ > kInline ? heap_ : inl_; }
    [[nodiscard]] const std::uint8_t* data() const { return size_ > kInline ? heap_ : inl_; }

private:
    void Release() {
        if (size_ > kInline) {
            delete[] heap_;
        }
        size_ = 0;
    }
    std::size_t size_{0};
    union {
        std::uint8_t inl_[kInline];
        std::uint8_t* heap_;
    };
};

struct CmdState {
    StateId id{};
    u32 a{}, b{}, c{}, d{};
    u64 p{};
    std::array<float, 4> f{};
    SmallBlob blob; ///< array payloads copied out of guest memory at record time
    std::shared_ptr<void> object; ///< referenced host object (program, pool ...)
};

using Command = std::variant<CmdSetRenderTargets, CmdClearColor, CmdClearDepthStencil, CmdClearTexture,
                             CmdClearBuffer, CmdCopyBufferToBuffer, CmdCopyBufferToTexture,
                             CmdCopyTextureToBuffer, CmdCopyTextureToTexture, CmdDownsample, CmdBarrier,
                             CmdFenceSync, CmdWaitSync, CmdSignalEvent, CmdWaitEvent, CmdUpdateBuffer,
                             CmdReportValue, CmdSetViewports, CmdSetScissors, CmdSetDepthRanges,
                             CmdDraw, CmdDispatch, CmdReportCounter, CmdResetCounter, CmdRenderEnable,
                             CmdCallCommands, CmdTransformFeedback, CmdState>;

struct CommandList {
    std::vector<Command> commands;
    /// The list (or a list it calls) contains an nvnCommandBufferFenceSync: nvnQueueSubmitCommands only walks lists with this set.
    bool has_fences{false};
};

/// Recording state of one nvnCommandBuffer. Recording is single-threaded per command buffer (as in NVN); different
/// command buffers may be recorded on different threads concurrently.
class CommandBuffer {
public:
    explicit CommandBuffer(Context& c) : ctx(c) {}
    Context& ctx;
    bool recording{};
    bool has_fences{false}; ///< see CommandList::has_fences
    std::vector<Command> commands;
    s64 copy_row_stride{};
    s64 copy_image_stride{};
    u64 debug_total_recorded{};
    std::size_t size_hint{0}; ///< command count of the previous recording: Begin() reserves it (no regrowth per list)

    void Begin();
    /// Finishes the list and returns the command handle value (never 0).
    std::shared_ptr<CommandList> End();
    template <typename C>
    void Add(C&& c) {
        if constexpr (std::is_same_v<std::decay_t<C>, CmdFenceSync>) {
            has_fences = true;
        } else if constexpr (std::is_same_v<std::decay_t<C>, CmdCallCommands>) {
            if (c.list && c.list->has_fences) {
                has_fences = true;
            }
        }
        commands.emplace_back(std::forward<C>(c));
        ++debug_total_recorded;
    }
};

} // namespace NvnVk
