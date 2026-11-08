// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_env.h"
#include "nvnvk/diag/hitch_log.h"
#include <pthread.h>
#include "nvn_vk_context.h"

#include "nvn_vk_async_writer.h"
#include "nvn_vk_formats.h"
#include "nvn_vk_watchdog.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <utility>

#include "nvn_vk_firstuse.h"
#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#include <vk_mem_alloc.h>

namespace NvnVk {

const char* VkResultName(VkResult r) {
    switch (r) {
    case VK_SUCCESS: return "VK_SUCCESS";
    case VK_NOT_READY: return "VK_NOT_READY";
    case VK_TIMEOUT: return "VK_TIMEOUT";
    case VK_INCOMPLETE: return "VK_INCOMPLETE";
    case VK_SUBOPTIMAL_KHR: return "VK_SUBOPTIMAL_KHR";
    case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
    case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
    case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
    case VK_ERROR_MEMORY_MAP_FAILED: return "VK_ERROR_MEMORY_MAP_FAILED";
    case VK_ERROR_LAYER_NOT_PRESENT: return "VK_ERROR_LAYER_NOT_PRESENT";
    case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
    case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
    case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
    case VK_ERROR_TOO_MANY_OBJECTS: return "VK_ERROR_TOO_MANY_OBJECTS";
    case VK_ERROR_FORMAT_NOT_SUPPORTED: return "VK_ERROR_FORMAT_NOT_SUPPORTED";
    case VK_ERROR_SURFACE_LOST_KHR: return "VK_ERROR_SURFACE_LOST_KHR";
    case VK_ERROR_OUT_OF_DATE_KHR: return "VK_ERROR_OUT_OF_DATE_KHR";
    case VK_ERROR_NATIVE_WINDOW_IN_USE_KHR: return "VK_ERROR_NATIVE_WINDOW_IN_USE_KHR";
    default: return "VK_ERROR_<other>";
    }
}

namespace {

VKAPI_ATTR VkBool32 VKAPI_CALL DebugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                             VkDebugUtilsMessageTypeFlagsEXT,
                                             const VkDebugUtilsMessengerCallbackDataEXT* data,
                                             void* user) {
    auto* ctx = static_cast<Context*>(user);
    ctx->OnValidationMessage((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0,
                             (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) != 0,
                             data->pMessage);
    return VK_FALSE;
}

std::string Lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}

/// The device order of the emulator's GPU list (Eden's vulkan_common/vulkan_wrapper.cpp Instance::EnumeratePhysicalDevices): by name
/// descending, discrete first, NVIDIA > AMD > Intel > the rest, Microsoft Dozen last. The host's device setting (and its
/// GUI's device combobox) index this order, not the loader's, so the layer must use the same one to honour Config::preferred_device_index.
void SortLikeHostList(std::vector<VkPhysicalDevice>& devs) {
    std::vector<std::pair<VkPhysicalDevice, VkPhysicalDeviceProperties>> v;
    for (VkPhysicalDevice d : devs) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(d, &p);
        v.emplace_back(d, p);
    }
    using Entry = std::pair<VkPhysicalDevice, VkPhysicalDeviceProperties>;
    const auto sort = [&](auto&& less) { std::stable_sort(v.begin(), v.end(), [&](const Entry& a, const Entry& b) { return less(a.second, b.second); }); };
    sort([](const auto& l, const auto& r) { return std::string_view{l.deviceName} > std::string_view{r.deviceName}; });
    sort([](const auto& l, const auto& r) {
        return l.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && r.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    });
    for (u32 vendor : {0x8086u, 0x1002u, 0x10DEu}) { // applied last-to-first so that NVIDIA ends up first
        sort([vendor](const auto& l, const auto& r) { return l.vendorID == vendor && r.vendorID != vendor; });
    }
    const auto dozen = [](const char* name) { return std::strstr(name, "Microsoft") != nullptr; };
    sort([&](const auto& l, const auto& r) { return dozen(r.deviceName) && !dozen(l.deviceName); });
    for (std::size_t i = 0; i < v.size(); ++i) {
        devs[i] = v[i].first;
    }
}

bool HasExtension(const std::vector<VkExtensionProperties>& exts, const char* name) {
    return std::any_of(exts.begin(), exts.end(),
                       [&](const VkExtensionProperties& e) { return std::strcmp(e.extensionName, name) == 0; });
}

// Feature structs queried from the physical device; the very same chain (with robustBufferAccess forced off) is
// handed to vkCreateDevice, so everything the device supports in these groups is enabled.
struct FeatureChain {
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceShaderObjectFeaturesEXT shader_object{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT};
    VkPhysicalDeviceExtendedDynamicState2FeaturesEXT eds2{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT};
    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT eds3{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT};
    VkPhysicalDeviceTransformFeedbackFeaturesEXT xfb{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT};
    VkPhysicalDeviceCustomBorderColorFeaturesEXT border{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT};
    VkPhysicalDeviceDepthClipEnableFeaturesEXT clip{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT};
    VkPhysicalDeviceDescriptorBufferFeaturesEXT descriptor_buffer{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT};
    VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT vertex_input{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT};
    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR workgroup_layout{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR};
    VkPhysicalDeviceConditionalRenderingFeaturesEXT conditional{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT};
    VkPhysicalDeviceRobustness2FeaturesEXT robustness2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT};
    /// robustBufferAccess2 (out-of-range uniform/storage/vertex buffer reads return 0 like Maxwell, so a uniform buffer is bound with its
    /// exact NVN size): on by default when the device has it (measured: no GPU/CPU cost, no pixel change in the district);
    /// NVNVK_ROBUSTNESS2=0 turns it off (buffers are then bound with the shader's declared size and reads past the NVN size see memory).
    static bool Robustness2Wanted() {
        const char* e = ::NvnVk::GetEnv("NVNVK_ROBUSTNESS2");
        return !e || e[0] != '0';
    }

    void Link(const std::vector<VkExtensionProperties>& exts) {
        void** tail = &f2.pNext;
        auto add = [&](auto& s) {
            *tail = &s;
            tail = &s.pNext;
        };
        add(f11);
        add(f12);
        add(f13);
        if (HasExtension(exts, VK_EXT_SHADER_OBJECT_EXTENSION_NAME)) add(shader_object);
        if (HasExtension(exts, VK_EXT_EXTENDED_DYNAMIC_STATE_2_EXTENSION_NAME)) add(eds2);
        if (HasExtension(exts, VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME)) add(eds3);
        if (HasExtension(exts, VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME)) add(xfb);
        if (HasExtension(exts, VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME)) add(border);
        if (HasExtension(exts, VK_EXT_DEPTH_CLIP_ENABLE_EXTENSION_NAME)) add(clip);
        if (HasExtension(exts, VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME)) add(descriptor_buffer);
        if (HasExtension(exts, VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME)) add(vertex_input);
        if (HasExtension(exts, VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME)) add(workgroup_layout);
        if (HasExtension(exts, VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME)) add(conditional);
        if (Robustness2Wanted() && HasExtension(exts, VK_EXT_ROBUSTNESS_2_EXTENSION_NAME)) add(robustness2);
        *tail = nullptr;
    }
};

std::vector<VkExtensionProperties> DeviceExtensions(VkPhysicalDevice pd) {
    u32 n = 0;
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> v(n);
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, v.data());
    return v;
}

bool RequiredFeaturesPresent(VkPhysicalDevice pd, const std::vector<VkExtensionProperties>& exts) {
    FeatureChain chain;
    chain.Link(exts);
    vkGetPhysicalDeviceFeatures2(pd, &chain.f2);
    return chain.f13.dynamicRendering && chain.f13.synchronization2 && chain.f12.timelineSemaphore &&
           chain.f12.bufferDeviceAddress && chain.f13.maintenance4;
}

} // namespace

std::unique_ptr<Context> Context::Create(const ContextCreateInfo& info) {
    std::unique_ptr<Context> ctx{new Context()};
    if (!ctx->Init(info)) {
        return nullptr;
    }
    return ctx;
}

bool Context::Init(const ContextCreateInfo& info) {
    create_info = info;
    host_pool_strategy = info.host_pool_strategy;
    format_cache = MakeFormatCache();
    if (!CreateInstance() || !PickPhysicalDevice() || !CreateDevice()) {
        return false;
    }
    StartWorker();
    return true;
}

bool Context::CreateInstance() {
    if (!LoadVulkanLoader(create_info.get_instance_proc_addr)) {
        return false;
    }
    u32 version = 0;
    vkEnumerateInstanceVersion(&version);
    if (version < VK_API_VERSION_1_3) {
        NVNVK_LOG_ERROR("Vulkan instance version %u.%u < 1.3", VK_VERSION_MAJOR(version),
                        VK_VERSION_MINOR(version));
        return false;
    }
    std::vector<const char*> layers;
    std::vector<const char*> exts = create_info.instance_extensions;
    if (PresentFeedbackWanted() &&
        std::any_of(exts.begin(), exts.end(), [](const char* e) { return std::strcmp(e, VK_KHR_SURFACE_EXTENSION_NAME) == 0; })) {
        // surface queries of present timing / present wait (VkPresentTimingSurfaceCapabilitiesEXT ...)
        u32 en = 0;
        vkEnumerateInstanceExtensionProperties(nullptr, &en, nullptr);
        std::vector<VkExtensionProperties> eprops(en);
        vkEnumerateInstanceExtensionProperties(nullptr, &en, eprops.data());
        if (std::any_of(eprops.begin(), eprops.end(), [](const VkExtensionProperties& p) {
                return std::strcmp(p.extensionName, VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME) == 0;
            })) {
            exts.push_back(VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME);
            caps.surface_capabilities2 = true;
        }
    }
    if (create_info.enable_validation) {
        u32 n = 0;
        vkEnumerateInstanceLayerProperties(&n, nullptr);
        std::vector<VkLayerProperties> props(n);
        vkEnumerateInstanceLayerProperties(&n, props.data());
        const bool have = std::any_of(props.begin(), props.end(), [](const VkLayerProperties& p) {
            return std::strcmp(p.layerName, "VK_LAYER_KHRONOS_validation") == 0;
        });
        if (have) {
            layers.push_back("VK_LAYER_KHRONOS_validation");
            exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
            validation_active_ = true;
        } else {
            NVNVK_LOG_WARN("validation requested but VK_LAYER_KHRONOS_validation is not installed "
                           "(set VK_LAYER_PATH?)");
        }
    }
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "nvn_vk";
    app.pEngineName = "eden-nvn-vk";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &app;
    ci.enabledLayerCount = static_cast<u32>(layers.size());
    ci.ppEnabledLayerNames = layers.data();
    ci.enabledExtensionCount = static_cast<u32>(exts.size());
    ci.ppEnabledExtensionNames = exts.data();
    const VkResult r = vkCreateInstance(&ci, nullptr, &instance);
    if (r != VK_SUCCESS) {
        NVNVK_LOG_ERROR("vkCreateInstance failed: %s", VkResultName(r));
        return false;
    }
    LoadVulkanInstance(instance);
    if (validation_active_) {
        auto create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"));
        VkDebugUtilsMessengerCreateInfoEXT mi{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
        mi.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                             VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        mi.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                         VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                         VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        mi.pfnUserCallback = &DebugCallback;
        mi.pUserData = this;
        if (create) {
            create(instance, &mi, nullptr, &messenger_);
        }
    }
    return true;
}

bool Context::PickPhysicalDevice() {
    u32 n = 0;
    vkEnumeratePhysicalDevices(instance, &n, nullptr);
    std::vector<VkPhysicalDevice> devs(n);
    vkEnumeratePhysicalDevices(instance, &n, devs.data());
    SortLikeHostList(devs); // index == the host's device list index (Config::preferred_device_index)
    std::string want = create_info.preferred_device_name;
    int want_index = create_info.preferred_device_index;
    if (const char* env = ::NvnVk::GetEnv("NVNVK_DEVICE"); env && *env) {
        const std::string e = env;
        if (std::all_of(e.begin(), e.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
            want_index = std::atoi(env);
            want.clear();
        } else {
            want = e;
            want_index = -1;
        }
    }
    want = Lower(want);

    long best_score = -1;
    for (std::size_t i = 0; i < devs.size(); ++i) {
        VkPhysicalDevice pd = devs[i];
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(pd, &props);
        if (props.apiVersion < VK_API_VERSION_1_3) {
            NVNVK_LOG_INFO("skipping device %zu %s: Vulkan %u.%u < 1.3", i, props.deviceName,
                           VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion));
            continue;
        }
        const auto exts = DeviceExtensions(pd);
        if (!RequiredFeaturesPresent(pd, exts)) {
            NVNVK_LOG_INFO("skipping device %zu %s: required features missing", i, props.deviceName);
            continue;
        }
        long score = 1;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score += 1000;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) score = 0;
        if (props.vendorID == 0x10DE && props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score += 500;
        if (!want.empty() && Lower(props.deviceName).find(want) != std::string::npos) score += 100000;
        if (want_index >= 0 && static_cast<std::size_t>(want_index) == i) score += 200000;
        NVNVK_LOG_INFO("candidate device %zu %s (score %ld)", i, props.deviceName, score);
        if (score > best_score) {
            best_score = score;
            physical_device = pd;
            properties = props;
            device_index = static_cast<int>(i);
        }
    }
    if (!physical_device) {
        NVNVK_LOG_ERROR("no Vulkan 1.3 device with dynamic rendering / sync2 / timeline / BDA found");
        return false;
    }
    if (want_index >= 0 && device_index != want_index) {
        NVNVK_LOG_WARN("requested Vulkan device index %d is not usable (missing/too old/features); using %d instead",
                       want_index, device_index);
    }
    NVNVK_LOG_INFO("using device %d: %s (vendor %04x, Vulkan %u.%u.%u)", device_index, properties.deviceName,
                   properties.vendorID, VK_VERSION_MAJOR(properties.apiVersion),
                   VK_VERSION_MINOR(properties.apiVersion), VK_VERSION_PATCH(properties.apiVersion));
    return true;
}

bool PresentTimingWanted() {
    static const bool wanted = [] {
        const char* e = ::NvnVk::GetEnv("NVNVK_PRESENT_TIMING");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return wanted;
}

bool PresentFeedbackWanted() {
    static const bool wanted = [] {
        auto on = [](const char* name) {
            const char* e = ::NvnVk::GetEnv(name);
            return e && e[0] != '\0' && e[0] != '0';
        };
        const char* pacing = ::NvnVk::GetEnv("NVNVK_PACING");
        return on("NVNVK_TELEMETRY") || on("NVNVK_PRESENT_TIMING") || on("NVNVK_PACING_TEST") ||
               (pacing && (std::strcmp(pacing, "timed") == 0 || std::strcmp(pacing, "quantised") == 0));
    }();
    return wanted;
}

bool Context::CreateDevice() {
    vkGetPhysicalDeviceMemoryProperties(physical_device, &memory_properties);
    const auto avail = DeviceExtensions(physical_device);
    // NVNVK_PRESENT_TIMING=1 (default off): display-target-time presentation (Window::Present), needs the three extensions below.
    VkPhysicalDevicePresentTimingFeaturesEXT pt_feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_TIMING_FEATURES_EXT};
    VkPhysicalDevicePresentId2FeaturesKHR pid2_feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_2_FEATURES_KHR};
    VkPhysicalDevicePresentWait2FeaturesKHR pw2_feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_2_FEATURES_KHR};
    const bool pt_available = PresentFeedbackWanted() && HasExtension(avail, VK_EXT_PRESENT_TIMING_EXTENSION_NAME) &&
                              HasExtension(avail, VK_KHR_PRESENT_ID_2_EXTENSION_NAME) &&
                              HasExtension(avail, VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
    const bool pw2_available = PresentFeedbackWanted() && HasExtension(avail, VK_KHR_PRESENT_WAIT_2_EXTENSION_NAME) &&
                               HasExtension(avail, VK_KHR_PRESENT_ID_2_EXTENSION_NAME);
    if (PresentFeedbackWanted() && !pt_available) {
        NVNVK_LOG_WARN("presentation telemetry / timing requested: the device lacks VK_EXT_present_timing / VK_KHR_present_id2 / "
                       "VK_KHR_calibrated_timestamps; no display times from present timing%s", pw2_available ? " (present wait is available)" : "");
    }


    FeatureChain chain;
    chain.Link(avail);
    void* const chain_tail = chain.f2.pNext;
    if (pt_available || pw2_available) {
        pw2_feat.pNext = chain.f2.pNext;
        pid2_feat.pNext = pw2_available ? static_cast<void*>(&pw2_feat) : chain.f2.pNext;
        pt_feat.pNext = &pid2_feat;
        chain.f2.pNext = pt_available ? static_cast<void*>(&pt_feat) : static_cast<void*>(&pid2_feat);
    }
    vkGetPhysicalDeviceFeatures2(physical_device, &chain.f2);
    // robustBufferAccess2 requires robustBufferAccess (VUID-VkPhysicalDeviceRobustness2FeaturesEXT-robustBufferAccess2-04000);
    // without robustBufferAccess2 neither is enabled.
    chain.robustness2.robustBufferAccess2 = chain.robustness2.robustBufferAccess2 && chain.f2.features.robustBufferAccess;
    chain.f2.features.robustBufferAccess = chain.robustness2.robustBufferAccess2;
    chain.robustness2.nullDescriptor = VK_FALSE;
    chain.robustness2.robustImageAccess2 = VK_FALSE;

    std::vector<const char*> exts;
    // VK_KHR_swapchain needs VK_KHR_surface on the instance: only when the embedder gave us WSI extensions.
    const bool wsi = std::any_of(create_info.instance_extensions.begin(), create_info.instance_extensions.end(),
                                 [](const char* e) { return std::strcmp(e, VK_KHR_SURFACE_EXTENSION_NAME) == 0; });
    if (wsi) {
        exts.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    }
    auto want_ext = [&](const char* name) {
        if (HasExtension(avail, name)) {
            exts.push_back(name);
            return true;
        }
        return false;
    };
    caps.external_memory_host = want_ext(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
#ifdef __ANDROID__
    // Without VK_EXT_external_memory_host (Adreno: Qualcomm's driver and Turnip) memory pools inside the host's AHardwareBuffer
    // blocks are imported through them instead of mirrored (MemoryPool::InitPlatformImport). NVNVK_POOL_AHB=0: mirrored.
    {
        const char* pool_ahb = ::NvnVk::GetEnv("NVNVK_POOL_AHB");
        if (!caps.external_memory_host && !(pool_ahb && pool_ahb[0] == '0') &&
            HasExtension(avail, "VK_ANDROID_external_memory_android_hardware_buffer") &&
            HasExtension(avail, "VK_EXT_queue_family_foreign")) {
            want_ext("VK_EXT_queue_family_foreign");
            caps.android_hardware_buffer = want_ext("VK_ANDROID_external_memory_android_hardware_buffer");
        }
        NVNVK_LOG_INFO("AHardwareBuffer pool import: %s", caps.android_hardware_buffer ? "enabled"
                                                          : caps.external_memory_host ? "not needed (host pointer import)"
                                                          : pool_ahb && pool_ahb[0] == '0' ? "off (NVNVK_POOL_AHB=0)"
                                                                                            : "the device lacks the extension");
    }
#endif
    caps.shader_object = want_ext(VK_EXT_SHADER_OBJECT_EXTENSION_NAME) && chain.shader_object.shaderObject;
    caps.extended_dynamic_state2 = want_ext(VK_EXT_EXTENDED_DYNAMIC_STATE_2_EXTENSION_NAME);
    caps.extended_dynamic_state3 = want_ext(VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME);
    caps.transform_feedback =
        want_ext(VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME) && chain.xfb.transformFeedback;
    caps.custom_border_color =
        want_ext(VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME) && chain.border.customBorderColors &&
        chain.border.customBorderColorWithoutFormat;
    caps.depth_clip_enable = want_ext(VK_EXT_DEPTH_CLIP_ENABLE_EXTENSION_NAME) && chain.clip.depthClipEnable;
    caps.descriptor_buffer =
        want_ext(VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME) && chain.descriptor_buffer.descriptorBuffer;
    caps.vertex_input_dynamic_state = want_ext(VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME) &&
                                      chain.vertex_input.vertexInputDynamicState;
    caps.workgroup_memory_explicit_layout =
        want_ext(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME) &&
        chain.workgroup_layout.workgroupMemoryExplicitLayout;
    caps.conditional_rendering =
        want_ext(VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME) && chain.conditional.conditionalRendering;
    if (FeatureChain::Robustness2Wanted()) {
        caps.robust_buffer_access2 = want_ext(VK_EXT_ROBUSTNESS_2_EXTENSION_NAME) && chain.robustness2.robustBufferAccess2;
        NVNVK_LOG_INFO("robustBufferAccess2 %s (NVNVK_ROBUSTNESS2=0 turns it off)",
                       caps.robust_buffer_access2 ? "enabled" : "NOT available");
    }
    want_ext(VK_KHR_MAINTENANCE_5_EXTENSION_NAME); // A1B5G5R5 / A8 formats outside Vulkan 1.4
    if (pt_available || pw2_available) {
        const bool pt_ok = pt_available && wsi && pt_feat.presentTiming && pt_feat.presentAtAbsoluteTime && pid2_feat.presentId2;
        const bool pw2_ok = pw2_available && wsi && pw2_feat.presentWait2 && pid2_feat.presentId2;
        if (pt_ok || pw2_ok) {
            if (pt_ok) {
                caps.present_timing = want_ext(VK_EXT_PRESENT_TIMING_EXTENSION_NAME);
                want_ext(VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
            }
            if (pw2_ok) {
                caps.present_wait2 = want_ext(VK_KHR_PRESENT_WAIT_2_EXTENSION_NAME);
            }
            want_ext(VK_KHR_PRESENT_ID_2_EXTENSION_NAME);
            // feature structs of extensions that are not enabled must not reach vkCreateDevice
            void* head = chain_tail;
            if (caps.present_wait2) {
                pw2_feat.pNext = head;
                head = &pw2_feat;
            }
            pid2_feat.pNext = head;
            head = &pid2_feat;
            if (caps.present_timing) {
                pt_feat.pNext = head;
                head = &pt_feat;
            }
            chain.f2.pNext = head;
        } else {
            chain.f2.pNext = chain_tail;
            NVNVK_LOG_WARN("presentation telemetry / timing: features not supported (presentTiming %d, presentAtAbsoluteTime %d, presentWait2 %d, presentId2 %d, WSI %d)",
                           pt_feat.presentTiming, pt_feat.presentAtAbsoluteTime, pw2_feat.presentWait2, pid2_feat.presentId2, wsi);
        }
    }
    // Program backend (docs/nvn-layer.md "Pipeline backend"): shader objects when the device has them, VkPipelines otherwise.
    // NVNVK_PIPELINE_BACKEND=1 forces the pipelines (desktop development of the Android path), =0 keeps shader objects only.
    // VK_EXT_graphics_pipeline_library is enabled only for the pipeline backend (NVNVK_PIPELINE_GPL=0: monolithic pipelines).
    VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT gpl_feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT};
    {
        const char* backend = ::NvnVk::GetEnv("NVNVK_PIPELINE_BACKEND");
        caps.program_pipelines = backend && backend[0] == '1' ? true : backend && backend[0] == '0' ? false : !caps.shader_object;
        const char* gpl_env = ::NvnVk::GetEnv("NVNVK_PIPELINE_GPL");
        const bool gpl_wanted = caps.program_pipelines && !(gpl_env && gpl_env[0] == '0');
        if (gpl_wanted && HasExtension(avail, VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME) &&
            HasExtension(avail, VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME)) {
            VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            f2.pNext = &gpl_feat;
            vkGetPhysicalDeviceFeatures2(physical_device, &f2);
            if (gpl_feat.graphicsPipelineLibrary) {
                want_ext(VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME);
                caps.graphics_pipeline_library = want_ext(VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME);
                gpl_feat.pNext = chain.f2.pNext;
                chain.f2.pNext = &gpl_feat;
            }
        }
    }
    caps.descriptor_indexing = chain.f12.descriptorIndexing && chain.f12.runtimeDescriptorArray &&
                               chain.f12.descriptorBindingPartiallyBound &&
                               chain.f12.shaderSampledImageArrayNonUniformIndexing;
    caps.astc_ldr = chain.f2.features.textureCompressionASTC_LDR;
    caps.bc = chain.f2.features.textureCompressionBC;
    caps.sparse_binding = chain.f2.features.sparseBinding && chain.f2.features.sparseResidencyBuffer;

    // Queue families.
    u32 qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &qn, nullptr);
    std::vector<VkQueueFamilyProperties> qprops(qn);
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &qn, qprops.data());
    graphics_family = ~0u;
    for (u32 i = 0; i < qn; ++i) {
        if ((qprops[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
            (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
            graphics_family = i;
            break;
        }
    }
    if (graphics_family == ~0u) {
        NVNVK_LOG_ERROR("no graphics+compute queue family");
        return false;
    }
    transfer_family = graphics_family;
    bool second_queue_same_family = false;
    for (u32 i = 0; i < qn; ++i) {
        if ((qprops[i].queueFlags & VK_QUEUE_TRANSFER_BIT) && !(qprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
            transfer_family = i;
            break;
        }
    }
    if (transfer_family == graphics_family && qprops[graphics_family].queueCount > 1) {
        second_queue_same_family = true;
    }
    const float prio[2] = {1.0f, 0.5f};
    std::vector<VkDeviceQueueCreateInfo> qcis;
    VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    q.queueFamilyIndex = graphics_family;
    q.queueCount = second_queue_same_family ? 2 : 1;
    q.pQueuePriorities = prio;
    qcis.push_back(q);
    if (transfer_family != graphics_family) {
        VkDeviceQueueCreateInfo t{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        t.queueFamilyIndex = transfer_family;
        t.queueCount = 1;
        t.pQueuePriorities = prio;
        qcis.push_back(t);
    }

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &chain.f2;
    dci.queueCreateInfoCount = static_cast<u32>(qcis.size());
    dci.pQueueCreateInfos = qcis.data();
    dci.enabledExtensionCount = static_cast<u32>(exts.size());
    dci.ppEnabledExtensionNames = exts.data();
    const VkResult r = vkCreateDevice(physical_device, &dci, nullptr, &device);
    if (r != VK_SUCCESS) {
        NVNVK_LOG_ERROR("vkCreateDevice failed: %s", VkResultName(r));
        return false;
    }
    LoadVulkanDevice(device);
    vkGetDeviceQueue(device, graphics_family, 0, &graphics_queue);
    if (transfer_family != graphics_family) {
        vkGetDeviceQueue(device, transfer_family, 0, &transfer_queue);
    } else if (second_queue_same_family) {
        vkGetDeviceQueue(device, graphics_family, 1, &transfer_queue);
    } else {
        transfer_queue = graphics_queue;
    }
    transfer_is_graphics = transfer_queue == graphics_queue;

    // Capabilities / limits.
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT host_props{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
    VkPhysicalDeviceMaintenance4Properties m4{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &m4;
    if (caps.external_memory_host) {
        m4.pNext = &host_props;
    }
    vkGetPhysicalDeviceProperties2(physical_device, &p2);
    caps.device_name = properties.deviceName;
    caps.vendor_id = properties.vendorID;
    caps.api_version = properties.apiVersion;
    caps.is_discrete = properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    caps.max_buffer_size = m4.maxBufferSize;
    caps.min_imported_host_pointer_alignment =
        caps.external_memory_host ? host_props.minImportedHostPointerAlignment : 0;
    caps.max_sampler_anisotropy = properties.limits.maxSamplerAnisotropy;
    caps.non_coherent_atom_size = properties.limits.nonCoherentAtomSize;
    caps.timestamp_period_ns = properties.limits.timestampPeriod;

    // Extension entry points.
    auto load = [&](auto& fn, const char* name) {
        fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(vkGetDeviceProcAddr(device, name));
    };
    if (caps.external_memory_host) load(fns.GetMemoryHostPointerProperties, "vkGetMemoryHostPointerPropertiesEXT");
    if (caps.shader_object) {
        load(fns.CreateShaders, "vkCreateShadersEXT");
        load(fns.DestroyShader, "vkDestroyShaderEXT");
        load(fns.CmdBindShaders, "vkCmdBindShadersEXT");
    }

    // Timeline semaphore.
    VkSemaphoreTypeCreateInfo tci{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    tci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    tci.initialValue = 0;
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    sci.pNext = &tci;
    NVNVK_VK_CHECK(vkCreateSemaphore(device, &sci, nullptr, &timeline));

    // Command pools.
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = graphics_family;
    NVNVK_VK_CHECK(vkCreateCommandPool(device, &pci, nullptr, &command_pool_));
    NVNVK_VK_CHECK(vkCreateCommandPool(device, &pci, nullptr, &immediate_pool_));

    // VMA.
    VmaVulkanFunctions funcs{};
    funcs.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    funcs.vkGetDeviceProcAddr = vkGetDeviceProcAddr;
    VmaAllocatorCreateInfo vci{};
    vci.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    vci.physicalDevice = physical_device;
    vci.device = device;
    vci.instance = instance;
    vci.vulkanApiVersion = VK_API_VERSION_1_3;
    vci.pVulkanFunctions = &funcs;
    if (vmaCreateAllocator(&vci, &allocator) != VK_SUCCESS) {
        NVNVK_LOG_ERROR("vmaCreateAllocator failed");
        return false;
    }

    NVNVK_LOG_INFO("device ready: %s | ext_host=%d (align %llu) shader_object=%d program=%s%s eds3=%d xfb=%d "
                   "border=%d bindless=%d astc=%d bc=%d | transfer queue %s",
                   caps.device_name.c_str(), caps.external_memory_host,
                   static_cast<unsigned long long>(caps.min_imported_host_pointer_alignment),
                   caps.shader_object, caps.program_pipelines ? "pipelines" : "shader objects",
                   caps.program_pipelines ? (caps.graphics_pipeline_library ? " (GPL)" : " (monolithic)") : "",
                   caps.extended_dynamic_state3, caps.transform_feedback,
                   caps.custom_border_color, caps.descriptor_indexing, caps.astc_ldr, caps.bc,
                   transfer_is_graphics ? "= graphics" : (transfer_family != graphics_family ? "dedicated family" : "2nd queue"));
    return true;
}

void Context::StartWorker() {
    StartGarbageThread();
    worker_ = std::thread([this] {
        for (;;) {
            HostOp op;
            {
                std::unique_lock lock{worker_mutex_};
                worker_cv_.wait(lock, [&] { return worker_stop_ || !host_ops_.empty(); });
                if (host_ops_.empty()) {
                    return; // stop requested and drained
                }
                op = std::move(host_ops_.front());
                host_ops_.pop_front();
            }
            WaitTimeline(op.value, ~0ull);
            op.fn();
        }
    });
}

void Context::AddShutdownHook(std::function<void()> fn) {
    std::scoped_lock lock{hooks_mutex_};
    shutdown_hooks_.push_back(std::move(fn));
}

Context::~Context() {
    {
        std::vector<std::function<void()>> hooks;
        {
            std::scoped_lock lock{hooks_mutex_};
            hooks.swap(shutdown_hooks_);
        }
        for (auto& hook : hooks) {
            hook();
        }
    }
    if (device) {
        vkDeviceWaitIdle(device);
    }
    {
        std::scoped_lock lock{worker_mutex_};
        worker_stop_ = true;
    }
    worker_cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
    StopGarbageThread(); // drains what it already holds
    // Run all remaining garbage regardless of value: the device is idle.
    {
        std::deque<Garbage> rest;
        {
            std::scoped_lock lock{garbage_mutex_};
            rest.swap(garbage_);
        }
        for (auto& g : rest) {
            g.fn();
        }
    }
    if (device) {
        if (command_pool_) vkDestroyCommandPool(device, command_pool_, nullptr);
        if (immediate_pool_) vkDestroyCommandPool(device, immediate_pool_, nullptr);
        if (timeline) vkDestroySemaphore(device, timeline, nullptr);
    }
    if (allocator) {
        vmaDestroyAllocator(allocator);
    }
    if (device) {
        vkDestroyDevice(device, nullptr);
    }
    if (messenger_) {
        auto destroy = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT"));
        if (destroy) destroy(instance, messenger_, nullptr);
    }
    if (instance) {
        vkDestroyInstance(instance, nullptr);
    }
}

u64 Context::CompletedValue() const {
    u64 v = 0;
    vkGetSemaphoreCounterValue(device, timeline, &v);
    u64 cur = completed_cache_.load(std::memory_order_relaxed);
    while (v > cur && !completed_cache_.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {
    }
    return v;
}

bool Context::TimelineReached(u64 value) const {
    if (value <= completed_cache_.load(std::memory_order_relaxed)) {
        return true;
    }
    return value <= CompletedValue();
}

VkResult Context::WaitTimeline(u64 value, u64 timeout_ns) const {
    if (value == 0) {
        return VK_SUCCESS;
    }
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &timeline;
    wi.pValues = &value;
    if (timeout_ns == 0) {
        return vkWaitSemaphores(device, &wi, 0);
    }
    Watchdog::BlockScope scope{"vkWaitSemaphores(timeline)", reinterpret_cast<u64>(timeline), value};
    return vkWaitSemaphores(device, &wi, timeout_ns);
}

VkResult Context::WaitTimelineGuest(u64 value, u64 timeout_ns) const {
    if (value == 0) {
        return VK_SUCCESS;
    }
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &timeline;
    wi.pValues = &value;
    if (timeout_ns == 0) {
        return vkWaitSemaphores(device, &wi, 0);
    }
    Watchdog::BlockScope scope{"vkWaitSemaphores(timeline) for a guest thread", reinterpret_cast<u64>(timeline), value};
    constexpr u64 kSliceNs = 100'000'000;
    const auto start = std::chrono::steady_clock::now();
    for (;;) {
        u64 slice = kSliceNs;
        if (timeout_ns != ~0ull) {
            const u64 spent = static_cast<u64>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
            if (spent >= timeout_ns) {
                return VK_TIMEOUT;
            }
            slice = std::min(slice, timeout_ns - spent);
        }
        const VkResult r = vkWaitSemaphores(device, &wi, slice);
        if (r != VK_TIMEOUT) {
            return r;
        }
        if (Watchdog::WaitsAborted()) {
            return VK_ERROR_DEVICE_LOST;
        }
    }
}

Context::QueueSizes Context::GetQueueSizes() {
    QueueSizes q;
    {
        std::scoped_lock lock{garbage_mutex_};
        q.garbage = garbage_.size();
    }
    {
        std::scoped_lock lock{worker_mutex_};
        q.host_ops = host_ops_.size();
    }
    std::unique_lock lock{submit_mutex, std::try_to_lock};
    if (lock.owns_lock()) {
        q.inflight_cmds = inflight_cmds_.size();
        q.free_cmds = free_cmds_.size();
    } else {
        q.inflight_cmds = q.free_cmds = ~std::size_t{0};
    }
    return q;
}

std::string Context::DiagReport() {
    std::string out;
    char buf[768];
    u64 completed = 0;
    const VkResult r = vkGetSemaphoreCounterValue(device, timeline, &completed);
    const u64 submitted = LastSubmittedValue();
    std::snprintf(buf, sizeof(buf),
                  "timeline: last submitted %llu, GPU completed %llu (%llu submits pending), vkGetSemaphoreCounterValue -> %s%s\n",
                  static_cast<unsigned long long>(submitted), static_cast<unsigned long long>(completed),
                  static_cast<unsigned long long>(submitted > completed ? submitted - completed : 0), VkResultName(r),
                  r == VK_ERROR_DEVICE_LOST ? "  ** DEVICE LOST **" : "");
    out += buf;
    {
        std::unique_lock lock{submit_mutex, std::try_to_lock};
        out += lock.owns_lock() ? "submit_mutex: free\n"
                                : "submit_mutex: HELD by another thread (replay / submit / present in progress or stuck)\n";
    }
    {
        std::unique_lock lock{immediate_mutex_, std::try_to_lock};
        out += lock.owns_lock() ? "immediate_mutex: free\n" : "immediate_mutex: HELD\n";
    }
    {
        std::unique_lock lock{garbage_mutex_, std::try_to_lock};
        if (lock.owns_lock()) {
            std::snprintf(buf, sizeof(buf), "deferred destruction queue: %zu entries%s\n", garbage_.size(),
                          garbage_.empty() ? "" : (" (oldest waits for timeline " + std::to_string(garbage_.front().value) + ")").c_str());
            out += buf;
        } else {
            out += "garbage_mutex: HELD\n";
        }
    }
    {
        std::unique_lock lock{worker_mutex_, std::try_to_lock};
        if (lock.owns_lock()) {
            std::snprintf(buf, sizeof(buf), "host-op worker queue: %zu entries%s\n", host_ops_.size(),
                          host_ops_.empty() ? "" : (" (front waits for timeline " + std::to_string(host_ops_.front().value) + ")").c_str());
            out += buf;
        } else {
            out += "worker_mutex: HELD\n";
        }
    }
    const QueueSizes q = GetQueueSizes();
    if (q.inflight_cmds != ~std::size_t{0}) {
        std::snprintf(buf, sizeof(buf), "command buffers: %zu in flight, %zu free\n", q.inflight_cmds, q.free_cmds);
        out += buf;
    }
    out += MemoryReport();
    return out;
}

std::string Context::MemoryReport(const char* json_path) {
    std::string out;
    char buf[512];
    if (!allocator) {
        return "no allocator\n";
    }
    VmaBudget budgets[VK_MAX_MEMORY_HEAPS]{};
    vmaGetHeapBudgets(allocator, budgets);
    for (u32 i = 0; i < memory_properties.memoryHeapCount; ++i) {
        const VmaBudget& b = budgets[i];
        std::snprintf(buf, sizeof(buf),
                      "vk heap %u (%s, %.0f MiB): VMA %llu blocks / %.1f MiB allocated in %llu allocations (%.1f MiB unused in blocks); "
                      "driver usage %.1f MiB of budget %.1f MiB\n",
                      i, (memory_properties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) ? "device" : "host",
                      static_cast<double>(memory_properties.memoryHeaps[i].size) / 1048576.0,
                      static_cast<unsigned long long>(b.statistics.blockCount), static_cast<double>(b.statistics.allocationBytes) / 1048576.0,
                      static_cast<unsigned long long>(b.statistics.allocationCount),
                      static_cast<double>(b.statistics.blockBytes - b.statistics.allocationBytes) / 1048576.0,
                      static_cast<double>(b.usage) / 1048576.0, static_cast<double>(b.budget) / 1048576.0);
        out += buf;
    }
    if (json_path && *json_path) {
        char* stats = nullptr;
        vmaBuildStatsString(allocator, &stats, VK_TRUE);
        if (stats) {
            if (Io::WriteFileAsync(Io::DiagWriter(), json_path, std::string{stats})) {
                out += std::string("VMA detailed stats (vmaBuildStatsString) queued for ") + json_path + "\n";
            }
            vmaFreeStatsString(allocator, stats);
        }
    }
    return out;
}

void Context::WaitIdle() {
    if (drain_submits) {
        drain_submits();
    }
    WaitTimeline(LastSubmittedValue(), ~0ull);
    CollectGarbage(true);
}

void Context::DeferDestroy(std::function<void()> fn) {
    const u64 tag = LastSubmittedValue();
    if (CompletedValue() >= tag) {
        fn();
        return;
    }
    std::scoped_lock lock{garbage_mutex_};
    garbage_.push_back({tag, std::move(fn)});
}

void Context::StartGarbageThread() {
    const char* e = ::NvnVk::GetEnv("NVNVK_GC_THREAD");
    gc_async_ = !(e && e[0] == '0');
    if (!gc_async_) {
        return;
    }
    gc_thread_ = std::thread([this] {
        pthread_setname_np(pthread_self(), "NvnGarbage");
        for (;;) {
            std::deque<std::function<void()>> batch;
            {
                std::unique_lock lock{gc_mutex_};
                gc_busy_ = false;
                gc_idle_cv_.notify_all();
                gc_cv_.wait(lock, [&] { return gc_stop_ || !gc_queue_.empty(); });
                if (gc_queue_.empty()) {
                    return; // stop requested and drained
                }
                batch.swap(gc_queue_);
                gc_busy_ = true;
            }
            NvnVk::Hitch::Scope hitch{"garbage_thread"};
            FirstUse::Scope fu_gc{FirstUse::kGc};
            for (auto& fn : batch) {
                fn();
            }
        }
    });
}

void Context::StopGarbageThread() {
    if (!gc_thread_.joinable()) {
        return;
    }
    {
        std::scoped_lock lock{gc_mutex_};
        gc_stop_ = true;
    }
    gc_cv_.notify_all();
    gc_thread_.join();
    gc_async_ = false;
}

void Context::CollectGarbage(bool sync) {
    const u64 done = CompletedValue();
    std::vector<std::function<void()>> ready;
    {
        std::scoped_lock lock{garbage_mutex_};
        while (!garbage_.empty() && garbage_.front().value <= done) {
            ready.push_back(std::move(garbage_.front().fn));
            garbage_.pop_front();
        }
    }
    if (gc_async_ && !sync) {
        if (ready.empty()) {
            return;
        }
        {
            std::scoped_lock lock{gc_mutex_};
            for (auto& fn : ready) {
                gc_queue_.push_back(std::move(fn));
            }
        }
        gc_cv_.notify_one();
        return;
    }
    if (gc_async_) { // sync: everything the thread still holds goes first
        std::unique_lock lock{gc_mutex_};
        gc_idle_cv_.wait(lock, [&] { return gc_queue_.empty() && !gc_busy_; });
    }
    NvnVk::Hitch::Scope hitch{"garbage_collect"};
    for (auto& fn : ready) {
        fn();
    }
}

void Context::AddHostOp(u64 value, std::function<void()> fn) {
    {
        std::scoped_lock lock{worker_mutex_};
        host_ops_.push_back({value, std::move(fn)});
    }
    worker_cv_.notify_one();
}

VkCommandBuffer Context::AcquireCommandBuffer() {
    const u64 done = CompletedValue();
    while (!inflight_cmds_.empty() && inflight_cmds_.front().value <= done) {
        vkResetCommandBuffer(inflight_cmds_.front().cmd, 0);
        free_cmds_.push_back(inflight_cmds_.front().cmd);
        inflight_cmds_.pop_front();
    }
    if (free_cmds_.empty()) {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = command_pool_;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VkCommandBuffer cmd{};
        NVNVK_VK_CHECK(vkAllocateCommandBuffers(device, &ai, &cmd));
        free_cmds_.push_back(cmd);
    }
    VkCommandBuffer cmd = free_cmds_.back();
    free_cmds_.pop_back();
    return cmd;
}

void Context::RetireCommandBuffer(VkCommandBuffer cmd, u64 done_value) {
    inflight_cmds_.push_back({cmd, done_value});
}

void Context::ImmediateSubmit(const std::function<void(VkCommandBuffer)>& record) {
    const u64 fu_t0 = FirstUse::Enabled() ? FirstUse::MonoNs() : 0;
    FirstUse::Scope fu_imm{FirstUse::kImmediate};
    std::scoped_lock lock{submit_mutex};
    if (fu_t0) FirstUse::GuestWait("immediate_submit_lock", this, fu_t0, FirstUse::MonoNs());
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = immediate_pool_;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd{};
    NVNVK_VK_CHECK(vkAllocateCommandBuffers(device, &ai, &cmd));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    record(cmd);
    vkEndCommandBuffer(cmd);
    const u64 value = NextTimelineValue();
    VkCommandBufferSubmitInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cbi.commandBuffer = cmd;
    VkSemaphoreSubmitInfo sig{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    sig.semaphore = timeline;
    sig.value = value;
    sig.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbi;
    si.signalSemaphoreInfoCount = 1;
    si.pSignalSemaphoreInfos = &sig;
    NVNVK_VK_CHECK(vkQueueSubmit2(graphics_queue, 1, &si, VK_NULL_HANDLE));
    WaitTimeline(value, ~0ull);
    vkFreeCommandBuffers(device, immediate_pool_, 1, &cmd);
}

HostBuffer Context::CreateHostBuffer(u64 size, bool readback) {
    HostBuffer hb;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO;
    ai.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT |
               (readback ? VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT
                         : VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
    VmaAllocationInfo info{};
    if (vmaCreateBuffer(allocator, &bi, &ai, &hb.buffer, &hb.allocation, &info) != VK_SUCCESS) {
        NVNVK_LOG_ERROR("host buffer allocation of %llu bytes failed", static_cast<unsigned long long>(size));
        return {};
    }
    hb.mapped = info.pMappedData;
    hb.size = size;
    return hb;
}

void Context::DestroyHostBuffer(HostBuffer& hb) {
    if (hb.buffer) {
        vmaDestroyBuffer(allocator, hb.buffer, hb.allocation);
    }
    hb = {};
}

void Context::InvalidateHostBuffer(const HostBuffer& hb) {
    vmaInvalidateAllocation(allocator, hb.allocation, 0, VK_WHOLE_SIZE);
}

void Context::FlushHostBuffer(const HostBuffer& hb) {
    vmaFlushAllocation(allocator, hb.allocation, 0, VK_WHOLE_SIZE);
}

u32 Context::FindMemoryType(u32 type_bits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred) const {
    u32 fallback = ~0u;
    for (u32 i = 0; i < memory_properties.memoryTypeCount; ++i) {
        if (!(type_bits & (1u << i))) continue;
        const auto flags = memory_properties.memoryTypes[i].propertyFlags;
        if ((flags & required) != required) continue;
        if ((flags & preferred) == preferred) return i;
        if (fallback == ~0u) fallback = i;
    }
    return fallback;
}

namespace {
std::atomic<u64> g_process_validation_errors{0};
} // namespace

u64 Context::ProcessValidationErrorCount() {
    return g_process_validation_errors.load();
}

void Context::OnValidationMessage(bool is_error, bool is_warning, const char* text) {
    if (is_error) {
        validation_errors_.fetch_add(1);
        g_process_validation_errors.fetch_add(1);
        NVNVK_LOG_ERROR("VALIDATION: %s", text);
    } else if (is_warning) {
        validation_warnings_.fetch_add(1);
        NVNVK_LOG_WARN("VALIDATION: %s", text);
    }
}

VkSurfaceKHR Context::CreateSurface(u64 native_window) {
    if (!create_info.create_surface) {
        NVNVK_LOG_ERROR("no surface provider configured (ContextCreateInfo::create_surface)");
        return VK_NULL_HANDLE;
    }
    return create_info.create_surface(instance, native_window);
}

void Context::DestroySurface(VkSurfaceKHR surface) {
    if (surface) {
        vkDestroySurfaceKHR(instance, surface, nullptr);
    }
}

} // namespace NvnVk
