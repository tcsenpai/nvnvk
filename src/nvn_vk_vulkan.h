// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Vulkan includes for the NVN backend. The library does not link the Vulkan loader: every command it calls is a pointer of
// nvn_vk_dispatch.h (namespace NvnVk), loaded from the host's vkGetInstanceProcAddr. The library is compiled with
// VK_NO_PROTOTYPES, so a call to a command missing from the dispatch list fails to compile (regenerate the list with
// tools/gen_vk_dispatch.py). Extension entry points that need a check before use are also kept per device in Context::fns.

#pragma once

#include <vulkan/vulkan.h>

#include "nvn_vk_dispatch.h"

#include "nvn_vk_log.h"

namespace NvnVk {

/// Extension / non-exported entry points, loaded per device. Null when the extension is unavailable.
struct DeviceFns {
    PFN_vkGetMemoryHostPointerPropertiesEXT GetMemoryHostPointerProperties{};
    PFN_vkCreateShadersEXT CreateShaders{};
    PFN_vkDestroyShaderEXT DestroyShader{};
    PFN_vkCmdBindShadersEXT CmdBindShaders{};
};

const char* VkResultName(VkResult result);

#define NVNVK_VK_CHECK(expr)                                                                       \
    do {                                                                                           \
        const VkResult nvnvk_r_ = (expr);                                                          \
        if (nvnvk_r_ < 0) {                                                                        \
            NVNVK_LOG_ERROR("Vulkan error %s at %s:%d: %s", ::NvnVk::VkResultName(nvnvk_r_),       \
                            __FILE__, __LINE__, #expr);                                            \
        }                                                                                          \
    } while (false)

} // namespace NvnVk
