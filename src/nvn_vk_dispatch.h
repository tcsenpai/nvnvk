// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Vulkan command dispatch. nvnvk does not link the Vulkan loader: every command it calls is a function pointer in namespace
// NvnVk with the command's own name (so `vkCmdDraw(...)` inside the library reads as before), loaded from one
// vkGetInstanceProcAddr. That entry point is the embedder's choice (Config::vulkan_get_instance_proc_addr): an Android host
// that loaded a driver with adrenotools (Turnip) passes that driver's, so the library runs on the same driver as the host.
// Without one, the platform loader is opened at run time (libvulkan.so.1 / libvulkan.so / vulkan-1.dll).
//
// Levels (the list is src/nvn_vk_dispatch.inc, written by tools/gen_vk_dispatch.py):
//   global commands     loaded by LoadVulkanLoader()
//   instance commands   loaded by LoadVulkanInstance() right after vkCreateInstance
//   device commands     loaded by LoadVulkanDevice() right after vkCreateDevice, through vkGetDeviceProcAddr
// The table is process wide: one Vulkan driver per process (several devices of that driver work, the last device's pointers
// win and are valid for every device of the same driver). A command of an extension the device does not have stays null.

#pragma once

#include <vulkan/vulkan.h>

namespace NvnVk {

#define NVNVK_VK_GLOBAL(name) extern PFN_##name name;
#define NVNVK_VK_INSTANCE(name) extern PFN_##name name;
#define NVNVK_VK_DEVICE(name) extern PFN_##name name;
#include "nvn_vk_dispatch.inc"
#undef NVNVK_VK_GLOBAL
#undef NVNVK_VK_INSTANCE
#undef NVNVK_VK_DEVICE

/// The loader entry point every other command is loaded through.
extern PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr;

/// Sets vkGetInstanceProcAddr (null: open the platform loader) and loads the global commands. False (after logging) when no
/// loader is available. Idempotent for the same entry point.
bool LoadVulkanLoader(PFN_vkGetInstanceProcAddr get_instance_proc_addr);
/// Loads the instance-level commands of `instance`.
void LoadVulkanInstance(VkInstance instance);
/// Loads the device-level commands of `device` (needs LoadVulkanInstance first: vkGetDeviceProcAddr is instance level).
void LoadVulkanDevice(VkDevice device);

} // namespace NvnVk
