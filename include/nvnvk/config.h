// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <string>

#include <vulkan/vulkan_core.h>

namespace NvnVk {

/// Plain data, copied by Initialize(). The ~100 developer switches (NVNVK_* environment variables, listed in
/// docs/dev-switches.md) stay environment-only; this struct holds what an embedding program normally decides.
struct Config {
    /// Directory of the shader binary cache and the end-of-run summary. Empty: $NVNVK_CACHE_DIR, else
    /// $XDG_CACHE_HOME/nvnvk, else $HOME/.cache/nvnvk.
    std::string cache_dir;
    /// Physical device selection: enumeration index (vkEnumeratePhysicalDevices order) >= 0 wins over the heuristic when the
    /// device is usable; -1 = heuristic (discrete NVIDIA first). `preferred_device_name` (case-insensitive substring) is the
    /// alternative. The environment variable NVNVK_DEVICE overrides both.
    int preferred_device_index = -1;
    std::string preferred_device_name;
    /// Enable VK_LAYER_KHRONOS_validation when installed (also: NVNVK_VALIDATION=1).
    bool enable_validation = false;
    /// File the full text report is rewritten to every 5 s and at exit (NVNVK_NATIVE_REPORT). Empty: none.
    std::string report_path;
    /// Run summary file for bug reports (NVNVK_SUMMARY): empty = <cache_dir>/last_run_summary.txt, "0" = off.
    std::string summary_path;
    /// false: the library ignores every NVNVK_* environment variable read after Initialize()
    /// (a closed configuration for embedders; a few switches are read during static initialisation and cannot be closed).
    bool allow_env_overrides = true;
    /// NVN SDK version of the game's NVN driver ("16.2.0"; the host reads it from the guest's nnSdk module, string
    /// "NintendoSDK_NVN-16_2_0"). Empty: unknown. Decides where builder state lives (side tables vs inside the guest builder,
    /// docs/nvn-layer.md "builder state"); NVNVK_BUILDER_STATE overrides.
    std::string nvn_sdk_version;
    /// The Vulkan entry point the library loads every command through. Null (the default) = the platform loader
    /// (libvulkan.so.1 / libvulkan.so / vulkan-1.dll), opened at run time. A host that loaded its own driver (Android:
    /// a Turnip build through adrenotools) passes that driver's vkGetInstanceProcAddr so that the library uses the same
    /// driver. One driver per process.
    PFN_vkGetInstanceProcAddr vulkan_get_instance_proc_addr = nullptr;
};

} // namespace NvnVk
