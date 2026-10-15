// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Process-wide count of vkCmdPipelineBarrier2 calls and image barriers recorded by the draw / texture paths (performance
// statistics, docs/performance.md). Cheap relaxed atomics.

#pragma once

#include <atomic>

#include <vulkan/vulkan.h>

#include "nvn_vk_types.h"

namespace NvnVk {

inline std::atomic<u64> g_barrier_calls{0};
inline std::atomic<u64> g_image_barriers{0};

inline void NoteBarrier(const VkDependencyInfo& dep) {
    g_barrier_calls.fetch_add(1, std::memory_order_relaxed);
    g_image_barriers.fetch_add(dep.imageMemoryBarrierCount, std::memory_order_relaxed);
}

} // namespace NvnVk
