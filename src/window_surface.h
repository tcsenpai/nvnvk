// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <vector>

#include "nvn_vk_vulkan.h"
#include "nvnvk/host.h"

namespace NvnVk {

/// VkSurfaceKHR for a host window on an instance owned by the library. The caller owns the returned surface (null for a headless
/// window). Throws std::runtime_error when the window system is not supported.
[[nodiscard]] VkSurfaceKHR CreateSurfaceHandle(VkInstance instance, PFN_vkGetInstanceProcAddr get_instance_proc_addr,
                                               const WindowInfo& window_info);

/// Instance extensions the surface of this window system needs (empty for headless).
[[nodiscard]] std::vector<const char*> WsiInstanceExtensions(WindowInfo::Type type);

} // namespace NvnVk
