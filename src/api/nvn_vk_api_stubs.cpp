// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Entry points with nothing to do on the Vulkan backend: debug labels/markers/checkpoints, memory statistics and
// callbacks of the guest-visible command/control memory (commands are recorded in host vectors), hardware cache
// hints (ZCull, tiled cache, sub-pixel precision, ...), storage-class ABI hints, GL interop. Anything that
// changes rendering results is NOT here: that is either implemented in another file or fails loudly.

#include "api/nvn_vk_api_common.h"

namespace NvnVk::Api {

// ---- hook layer owns these ------------------------------------------------------------------------

std::uint64_t nvnBootstrapLoader(std::uint64_t) { // @note: n/a: resolved by the hook layer (hands out thunk addresses)
    return 0;
}

std::uint64_t nvnDeviceGetProcAddress(std::uint64_t, std::uint64_t) { // @note: n/a: resolved by the hook layer
    return 0;
}

// ---- debug / profiling ----------------------------------------------------------------------------

std::int32_t nvnDeviceGenerateDebugDomainId(std::uint64_t, std::uint64_t) { return 0; }
void nvnDeviceInstallDebugCallback(std::uint64_t, std::uint64_t, std::uint64_t, bool) {}
bool nvnDeviceIsExternalDebuggerAttached(std::uint64_t) { return false; }
void nvnDeviceSetDebugLabel(std::uint64_t, std::uint64_t) {}
void nvnDeviceWalkDebugDatabase(std::uint64_t, std::uint32_t, std::uint64_t, std::uint64_t) {}
void nvnDeviceSetAutomaticCheckpointsByDebugGroup(std::uint64_t, std::uint64_t) {}
void nvnDeviceSetAutomaticCheckpointsEnable(std::uint64_t, std::uint64_t) {}
void nvnDeviceSetAutomaticCheckpointsMask(std::uint64_t, std::uint64_t) {}
void nvnDeviceSetAutomaticCheckpointsSamplingInterval(std::uint64_t, std::uint64_t) {}
void nvnDeviceSetCheckpointCallStacksEnable(std::uint64_t, std::uint64_t) {}
void nvnDeviceSetCheckpointMaxCallStacksDepth(std::uint64_t, std::uint64_t) {}
void nvnDeviceSetIntermediateShaderCache(std::uint64_t, std::int32_t) {}
bool nvnDeviceRegisterFastClearColor(std::uint64_t, std::uint64_t, std::uint32_t) { return true; }
bool nvnDeviceRegisterFastClearColori(std::uint64_t, std::uint64_t, std::uint32_t) { return true; }
bool nvnDeviceRegisterFastClearColorui(std::uint64_t, std::uint64_t, std::uint32_t) { return true; }
bool nvnDeviceRegisterFastClearDepth(std::uint64_t, float) { return true; }

void nvnQueueSetDebugLabel(std::uint64_t, std::uint64_t) {}
std::uint32_t nvnQueueGetError(std::uint64_t, std::uint64_t) { return static_cast<u32>(Nvn::QueueGetErrorResult::GPU_NO_ERROR); }
std::uint64_t nvnQueueGetTotalCommandMemoryUsed(std::uint64_t) { return 0; }
std::uint64_t nvnQueueGetTotalComputeMemoryUsed(std::uint64_t) { return 0; }
std::uint64_t nvnQueueGetTotalControlMemoryUsed(std::uint64_t) { return 0; }
void nvnQueueResetMemoryUsageCounts(std::uint64_t) {}

void nvnMemoryPoolSetDebugLabel(std::uint64_t, std::uint64_t) {}
void nvnBufferSetDebugLabel(std::uint64_t, std::uint64_t) {}
std::uint64_t nvnBufferGetDebugID(std::uint64_t buffer) { return buffer; }
void nvnTextureSetDebugLabel(std::uint64_t, std::uint64_t) {}
std::uint64_t nvnTextureGetDebugID(std::uint64_t texture) { return texture; }
void nvnSamplerSetDebugLabel(std::uint64_t, std::uint64_t) {}
std::uint64_t nvnSamplerGetDebugID(std::uint64_t sampler) { return sampler; }
void nvnTexturePoolSetDebugLabel(std::uint64_t, std::uint64_t) {}
void nvnSamplerPoolSetDebugLabel(std::uint64_t, std::uint64_t) {}
void nvnProgramSetDebugLabel(std::uint64_t, std::uint64_t) {}
void nvnSyncSetDebugLabel(std::uint64_t, std::uint64_t) {}
void nvnWindowSetDebugLabel(std::uint64_t, std::uint64_t) {}
void nvnCommandBufferSetDebugLabel(std::uint64_t, std::uint64_t) {}
void nvnCommandBufferInsertDebugMarker(std::uint64_t, std::uint64_t) {}
void nvnCommandBufferInsertDebugMarkerDynamic(std::uint64_t, std::uint32_t, std::uint64_t) {}
void nvnCommandBufferInsertDebugMarkerStatic(std::uint64_t, std::uint32_t, std::uint64_t) {}
void nvnCommandBufferPushDebugGroup(std::uint64_t, std::uint32_t, std::uint64_t) {}
void nvnCommandBufferPushDebugGroupDynamic(std::uint64_t, std::uint32_t, std::uint64_t) {}
void nvnCommandBufferPushDebugGroupStatic(std::uint64_t, std::uint32_t, std::uint64_t) {}
void nvnCommandBufferPopDebugGroup(std::uint64_t) {}
void nvnCommandBufferPopDebugGroupId(std::uint64_t, std::uint32_t) {}
void nvnCommandBufferInsertCheckpointDynamic(std::uint64_t, std::uint64_t, std::uint64_t) {}
void nvnCommandBufferInsertCheckpointStatic(std::uint64_t, std::uint64_t, std::uint64_t) {}

// ---- guest command / control memory (commands live in host vectors) -------------------------------

void nvnCommandBufferAddCommandMemory(std::uint64_t, std::uint64_t, std::int64_t, std::uint64_t) {}
void nvnCommandBufferAddControlMemory(std::uint64_t, std::uint64_t, std::uint64_t) {}
void nvnCommandBufferSetMemoryCallback(std::uint64_t, std::uint64_t) {}
void nvnCommandBufferSetMemoryCallbackData(std::uint64_t, std::uint64_t) {}
std::uint64_t nvnCommandBufferGetMemoryCallback(std::uint64_t) { return 0; }
std::uint64_t nvnCommandBufferGetMemoryCallbackData(std::uint64_t) { return 0; }
void nvnCommandBufferSetCommandMemoryCallbackEnabled(std::uint64_t, bool) {}
void nvnCommandBufferSetControlMemoryCallbackEnabled(std::uint64_t, bool) {}
// Host-side recording never runs out of memory: report plenty free so the guest never needs its callback.
std::uint64_t nvnCommandBufferGetCommandMemorySize(std::uint64_t) { return 1ull << 30; }
std::uint64_t nvnCommandBufferGetCommandMemoryFree(std::uint64_t) { return 1ull << 30; }
std::uint64_t nvnCommandBufferGetCommandMemoryUsed(std::uint64_t) { return 0; }
std::uint64_t nvnCommandBufferGetControlMemorySize(std::uint64_t) { return 1ull << 30; }
std::uint64_t nvnCommandBufferGetControlMemoryFree(std::uint64_t) { return 1ull << 30; }
std::uint64_t nvnCommandBufferGetControlMemoryUsed(std::uint64_t) { return 0; }

// ---- hardware hints --------------------------------------------------------------------------------

void nvnCommandBufferBindCoverageModulationTable(std::uint64_t, std::uint64_t) {}
void nvnCommandBufferOverrideSubtileSize(std::uint64_t, std::uint64_t, std::uint64_t) {}
void nvnCommandBufferRestoreZCullData(std::uint64_t, std::uint64_t, std::uint64_t) {}
void nvnCommandBufferSaveZCullData(std::uint64_t, std::uint64_t, std::uint64_t) {}
void nvnCommandBufferSetZCullZF32CompressionEnable(std::uint64_t, bool) {}
void nvnCommandBufferSetColorReductionEnable(std::uint64_t, bool) {}
void nvnCommandBufferSetColorReductionThresholds(std::uint64_t, std::uint32_t, std::int32_t, std::int32_t) {}
void nvnCommandBufferSetConservativeRasterDilate(std::uint64_t, float) {}
void nvnCommandBufferSetConservativeRasterEnable(std::uint64_t, bool) {}
void nvnCommandBufferSetStencilCullCriteria(std::uint64_t, std::uint32_t, std::int32_t, std::int32_t) {}
void nvnCommandBufferSetSubpixelPrecisionBias(std::uint64_t, std::int32_t, std::int32_t) {}
void nvnCommandBufferSetTiledCacheAction(std::uint64_t, std::uint32_t) {}
void nvnCommandBufferSetTiledCacheTileSize(std::uint64_t, std::int32_t, std::int32_t) {}
void nvnCommandBufferSetViewportSwizzles(std::uint64_t, std::int32_t, std::int32_t, std::uint64_t) {} // @note: needs VK_NV_viewport_swizzle with draws; hint-only until milestone 2
void nvnCommandBufferDiscardColor(std::uint64_t, std::int32_t) {} // @note: invalidate hint; contents are simply preserved
void nvnCommandBufferDiscardDepthStencil(std::uint64_t) {}        // @note: invalidate hint; contents are simply preserved
void nvnCommandBufferResolveDepthBuffer(std::uint64_t) {}         // @note: ZCull resolve; no Vulkan equivalent needed

std::uint64_t nvnProgramGetSubtileSize(std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t,
                                       std::uint64_t, std::uint64_t, std::uint64_t) {
    return 0;
}

// ---- texture ABI hints -----------------------------------------------------------------------------

std::uint64_t nvnTextureGetZCullStorageSize(std::uint64_t) { return 0; }
std::uint64_t nvnTextureBuilderGetZCullStorageSize(std::uint64_t) { return 0; }
std::int32_t nvnTextureGetStorageClass(std::uint64_t) { return 0; }
std::uint32_t nvnTextureGetRawStorageClass(std::uint64_t) { return 0; }
std::int32_t nvnTextureBuilderGetStorageClass(std::uint64_t) { return 0; }
std::uint32_t nvnTextureBuilderGetRawStorageClass(std::uint64_t) { return 0; }

// ---- GL interop ------------------------------------------------------------------------------------

std::uint64_t nvnSyncCreateGLSync(std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t,
                                  std::uint64_t, std::uint64_t, std::uint64_t) {
    return 0;
}
std::uint64_t nvnSyncInitializeFromFencedGLSync(std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t,
                                                std::uint64_t, std::uint64_t, std::uint64_t) {
    return 0;
}

} // namespace NvnVk::Api
