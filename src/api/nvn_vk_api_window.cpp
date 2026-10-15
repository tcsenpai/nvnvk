// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Window / window builder entry points (the present call itself is nvnQueuePresentTexture).

#include "api/nvn_vk_api_common.h"
#include "nvn_vk_draw.h"

namespace NvnVk::Api {

namespace {
using WB = Guest::WindowBuilderData;
}

void nvnWindowBuilderSetDefaults(std::uint64_t builder) {
    if (auto* b = SD<WB>(builder, __func__)) {
        b->num_textures = 0;
        b->num_active = 0;
        b->present_interval = 1;
    }
}

void nvnWindowBuilderSetDevice(std::uint64_t builder, std::uint64_t device) {
    if (auto* b = SDev<WB>(builder, __func__)) b->device = device;
}

void nvnWindowBuilderSetNativeWindow(std::uint64_t builder, std::uint64_t native) {
    if (auto* b = S<WB>(builder, __func__)) b->native_window = native;
}

void nvnWindowBuilderSetPresentInterval(std::uint64_t builder, std::int32_t interval) {
    if (auto* b = S<WB>(builder, __func__)) b->present_interval = interval;
}

void nvnWindowBuilderSetTextures(std::uint64_t builder, std::int32_t count, std::uint64_t textures) {
    auto* b = S<WB>(builder, __func__);
    if (!b) return;
    if (count < 0 || count > Nvn::DeviceConstantsNX::MAX_TEXTURES_PER_WINDOW) {
        NVNVK_LOG_ERROR("nvnWindowBuilderSetTextures: %d textures (max %d)", count,
                        Nvn::DeviceConstantsNX::MAX_TEXTURES_PER_WINDOW);
        return;
    }
    b->num_textures = count;
    if (count > 0 && !Mem().ReadBlock(textures, b->textures, static_cast<std::size_t>(count) * sizeof(u64))) {
        NVNVK_LOG_ERROR("nvnWindowBuilderSetTextures: texture array 0x%llx is not mapped", static_cast<unsigned long long>(textures));
        b->num_textures = 0;
    }
}

void nvnWindowBuilderSetNumActiveTextures(std::uint64_t builder, std::int32_t count) { // @note: signature inferred
    if (auto* b = S<WB>(builder, __func__)) b->num_active = count;
}

std::uint64_t nvnWindowBuilderGetDevice(std::uint64_t builder) {
    const auto* b = S<WB>(builder, __func__);
    return b ? b->device : 0;
}

std::uint64_t nvnWindowBuilderGetNativeWindow(std::uint64_t builder) {
    const auto* b = S<WB>(builder, __func__);
    return b ? b->native_window : 0;
}

std::int32_t nvnWindowBuilderGetPresentInterval(std::uint64_t builder) {
    const auto* b = S<WB>(builder, __func__);
    return b ? b->present_interval : 0;
}

std::int32_t nvnWindowBuilderGetNumTextures(std::uint64_t builder) {
    const auto* b = S<WB>(builder, __func__);
    return b ? b->num_textures : 0;
}

std::int32_t nvnWindowBuilderGetNumActiveTextures(std::uint64_t builder) { // @note: signature inferred
    const auto* b = S<WB>(builder, __func__);
    return b ? b->num_active : 0;
}

std::uint64_t nvnWindowBuilderGetTexture(std::uint64_t builder, std::int32_t index) {
    const auto* b = S<WB>(builder, __func__);
    return b && index >= 0 && index < b->num_textures ? b->textures[index] : 0;
}

bool nvnWindowInitialize(std::uint64_t window, std::uint64_t builder) {
    Context* ctx = Ctx(__func__);
    const auto* b = S<WB>(builder, __func__);
    if (!ctx || !b) return false;
    std::vector<std::shared_ptr<Texture>> textures;
    for (s32 i = 0; i < b->num_textures; ++i) {
        auto t = Need(RT().textures, b->textures[i], __func__, "window texture");
        if (!t) return false;
        textures.push_back(std::move(t));
    }
    auto w = Window::Create(*ctx, b->native_window, std::move(textures), b->num_active, b->present_interval);
    if (!w) return false;
    RT().windows.Insert(window, std::move(w));
    return true;
}

void nvnWindowFinalize(std::uint64_t window) {
    if (Context* ctx = RT().Ctx()) {
        GetDrawDevice(*ctx).DrainSubmits(); // NVNVK_ASYNC_SUBMIT: queued presents still use the window
    }
    RT().windows.Erase(window);
}

std::uint32_t nvnWindowAcquireTexture(std::uint64_t window, std::uint64_t sync, std::uint64_t index_out) {
    auto w = Need(RT().windows, window, __func__, "window");
    auto s = Need(RT().syncs, sync, __func__, "sync");
    if (!w || !s) return static_cast<u32>(Nvn::WindowAcquireTextureResult::NATIVE_ERROR);
    s32 index = 0;
    if (!w->Acquire(s, index)) {
        return static_cast<u32>(Nvn::WindowAcquireTextureResult::NATIVE_ERROR);
    }
    StoreOut<s32>(index_out, index, __func__);
    return static_cast<u32>(Nvn::WindowAcquireTextureResult::SUCCESS);
}

std::uint64_t nvnWindowGetNativeWindow(std::uint64_t window) {
    auto w = Need(RT().windows, window, __func__, "window");
    return w ? w->native_window() : 0;
}

void nvnWindowSetCrop(std::uint64_t window, std::int32_t x, std::int32_t y, std::int32_t w_, std::int32_t h) {
    if (auto w = Need(RT().windows, window, __func__, "window")) w->SetCrop(x, y, w_, h);
}

void nvnWindowGetCrop(std::uint64_t window, std::uint64_t out) {
    auto w = Need(RT().windows, window, __func__, "window");
    auto* r = G<Nvn::Rectangle>(out, __func__);
    if (w && r) w->GetCrop(*r);
}

void nvnWindowSetPresentInterval(std::uint64_t window, std::int32_t interval) {
    if (auto w = Need(RT().windows, window, __func__, "window")) w->SetPresentInterval(interval);
}

std::int32_t nvnWindowGetPresentInterval(std::uint64_t window) {
    auto w = Need(RT().windows, window, __func__, "window");
    return w ? w->PresentInterval() : 0;
}

void nvnWindowSetNumActiveTextures(std::uint64_t window, std::int32_t count) { // @note: signature inferred
    if (auto w = Need(RT().windows, window, __func__, "window")) w->SetNumActive(count);
}

std::int32_t nvnWindowGetNumActiveTextures(std::uint64_t window) { // @note: signature inferred
    auto w = Need(RT().windows, window, __func__, "window");
    return w ? w->NumActive() : 0;
}

std::int32_t nvnWindowGetNumTextures(std::uint64_t window) { // @note: signature inferred
    auto w = Need(RT().windows, window, __func__, "window");
    return w ? static_cast<s32>(w->textures.size()) : 0;
}

} // namespace NvnVk::Api
