// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_dispatch.h"

#include <mutex>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "nvn_vk_log.h"

namespace NvnVk {

#define NVNVK_VK_GLOBAL(name) PFN_##name name = nullptr;
#define NVNVK_VK_INSTANCE(name) PFN_##name name = nullptr;
#define NVNVK_VK_DEVICE(name) PFN_##name name = nullptr;
#include "nvn_vk_dispatch.inc"
#undef NVNVK_VK_GLOBAL
#undef NVNVK_VK_INSTANCE
#undef NVNVK_VK_DEVICE

PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;

namespace {

std::mutex g_mutex;

PFN_vkGetInstanceProcAddr OpenPlatformLoader() {
#if defined(_WIN32)
    HMODULE lib = LoadLibraryA("vulkan-1.dll");
    return lib ? reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(lib, "vkGetInstanceProcAddr")) : nullptr;
#else
    // Never closed: the commands stay valid for the life of the process.
    for (const char* name : {"libvulkan.so.1", "libvulkan.so"}) {
        if (void* lib = dlopen(name, RTLD_NOW | RTLD_LOCAL)) {
            return reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(lib, "vkGetInstanceProcAddr"));
        }
    }
    return nullptr;
#endif
}

} // namespace

bool LoadVulkanLoader(PFN_vkGetInstanceProcAddr get_instance_proc_addr) {
    std::scoped_lock lock{g_mutex};
    PFN_vkGetInstanceProcAddr gipa = get_instance_proc_addr ? get_instance_proc_addr : OpenPlatformLoader();
    if (!gipa) {
        NVNVK_LOG_ERROR("Vulkan: no loader (the host passed no vkGetInstanceProcAddr and libvulkan could not be opened)");
        return false;
    }
    if (vkGetInstanceProcAddr && vkGetInstanceProcAddr != gipa) {
        NVNVK_LOG_WARN("Vulkan: a second, different vkGetInstanceProcAddr replaces the first (one driver per process)");
    }
    vkGetInstanceProcAddr = gipa;
#define NVNVK_VK_GLOBAL(name) name = reinterpret_cast<PFN_##name>(gipa(VK_NULL_HANDLE, #name));
#define NVNVK_VK_INSTANCE(name)
#define NVNVK_VK_DEVICE(name)
#include "nvn_vk_dispatch.inc"
#undef NVNVK_VK_GLOBAL
#undef NVNVK_VK_INSTANCE
#undef NVNVK_VK_DEVICE
    if (!vkCreateInstance) {
        NVNVK_LOG_ERROR("Vulkan: the loader has no vkCreateInstance");
        return false;
    }
    return true;
}

void LoadVulkanInstance(VkInstance instance) {
    std::scoped_lock lock{g_mutex};
    const PFN_vkGetInstanceProcAddr gipa = vkGetInstanceProcAddr;
#define NVNVK_VK_GLOBAL(name)
#define NVNVK_VK_INSTANCE(name) name = reinterpret_cast<PFN_##name>(gipa(instance, #name));
// Device commands through the instance first (dispatching trampolines), so that a command called before a device exists, or by
// a test that creates no device through LoadVulkanDevice, is never null when the driver has it.
#define NVNVK_VK_DEVICE(name) name = reinterpret_cast<PFN_##name>(gipa(instance, #name));
#include "nvn_vk_dispatch.inc"
#undef NVNVK_VK_GLOBAL
#undef NVNVK_VK_INSTANCE
#undef NVNVK_VK_DEVICE
}

void LoadVulkanDevice(VkDevice device) {
    std::scoped_lock lock{g_mutex};
    const PFN_vkGetDeviceProcAddr gdpa = vkGetDeviceProcAddr;
    if (!gdpa) {
        return;
    }
#define NVNVK_VK_GLOBAL(name)
#define NVNVK_VK_INSTANCE(name)
#define NVNVK_VK_DEVICE(name)                                                                                                    \
    if (auto p = reinterpret_cast<PFN_##name>(gdpa(device, #name))) {                                                            \
        name = p;                                                                                                                \
    }
#include "nvn_vk_dispatch.inc"
#undef NVNVK_VK_GLOBAL
#undef NVNVK_VK_INSTANCE
#undef NVNVK_VK_DEVICE
}

} // namespace NvnVk
