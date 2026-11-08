// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The platform macros must be defined before the first Vulkan header of this translation unit.
#ifdef _WIN32
#define VK_USE_PLATFORM_WIN32_KHR
#elif defined(__ANDROID__)
#define VK_USE_PLATFORM_ANDROID_KHR
#else
#define VK_USE_PLATFORM_XLIB_KHR
#define VK_USE_PLATFORM_WAYLAND_KHR
#endif

#include <stdexcept>

#include "window_surface.h"

namespace NvnVk {

VkSurfaceKHR CreateSurfaceHandle(VkInstance instance, PFN_vkGetInstanceProcAddr get_instance_proc_addr,
                                 [[maybe_unused]] const WindowInfo& window_info) {
    VkSurfaceKHR surface = VkSurfaceKHR{};

#ifdef _WIN32
    if (window_info.type == WindowInfo::Type::Windows) {
        const HWND hWnd = static_cast<HWND>(window_info.render_surface);
        const VkWin32SurfaceCreateInfoKHR ci{VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR, nullptr, 0, nullptr, hWnd};
        const auto create = reinterpret_cast<PFN_vkCreateWin32SurfaceKHR>(
            get_instance_proc_addr(instance, "vkCreateWin32SurfaceKHR"));
        if (!create || create(instance, &ci, nullptr, &surface) != VK_SUCCESS) {
            throw std::runtime_error{"Failed to initialize Win32 surface"};
        }
    }
#elif defined(__ANDROID__)
    if (window_info.type == WindowInfo::Type::Android) {
        if (!window_info.render_surface) {
            throw std::runtime_error{"no ANativeWindow (the app has no surface, e.g. it is in the background)"};
        }
        // The ANativeWindow belongs to the host (Eden's Android frontend: the Surface of its SurfaceView). Vulkan holds its own
        // reference to it for the lifetime of the VkSurfaceKHR (VK_KHR_android_surface).
        const VkAndroidSurfaceCreateInfoKHR ci{VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR, nullptr, 0,
                                               static_cast<ANativeWindow*>(window_info.render_surface)};
        const auto create = reinterpret_cast<PFN_vkCreateAndroidSurfaceKHR>(
            get_instance_proc_addr(instance, "vkCreateAndroidSurfaceKHR"));
        if (!create || create(instance, &ci, nullptr, &surface) != VK_SUCCESS) {
            throw std::runtime_error{"Failed to initialize Android surface"};
        }
    }
#elif defined(__APPLE__) || defined(__HAIKU__)
#error "nvnvk supports Linux (X11/Wayland), Android and Windows windows only"
#else
    if (window_info.type == WindowInfo::Type::X11) {
        const VkXlibSurfaceCreateInfoKHR ci{VK_STRUCTURE_TYPE_XLIB_SURFACE_CREATE_INFO_KHR, nullptr, 0,
                                            static_cast<Display*>(window_info.display_connection),
                                            reinterpret_cast<Window>(window_info.render_surface)};
        const auto create = reinterpret_cast<PFN_vkCreateXlibSurfaceKHR>(
            get_instance_proc_addr(instance, "vkCreateXlibSurfaceKHR"));
        if (!create || create(instance, &ci, nullptr, &surface) != VK_SUCCESS) {
            throw std::runtime_error{"Failed to initialize Xlib surface"};
        }
    }
    if (window_info.type == WindowInfo::Type::Wayland) {
        const VkWaylandSurfaceCreateInfoKHR ci{VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR, nullptr, 0,
                                               static_cast<wl_display*>(window_info.display_connection),
                                               static_cast<wl_surface*>(window_info.render_surface)};
        const auto create = reinterpret_cast<PFN_vkCreateWaylandSurfaceKHR>(
            get_instance_proc_addr(instance, "vkCreateWaylandSurfaceKHR"));
        if (!create || create(instance, &ci, nullptr, &surface) != VK_SUCCESS) {
            throw std::runtime_error{"Failed to initialize Wayland surface"};
        }
    }
#endif

    if (!surface) {
        if (window_info.type == WindowInfo::Type::Headless) {
            return VkSurfaceKHR{};
        }
        throw std::runtime_error{"Presentation not supported on this platform"};
    }
    return surface;
}

std::vector<const char*> WsiInstanceExtensions(WindowInfo::Type type) {
    using T = WindowInfo::Type;
    switch (type) {
    case T::X11:
        return {"VK_KHR_surface", "VK_KHR_xlib_surface"};
    case T::Wayland:
        return {"VK_KHR_surface", "VK_KHR_wayland_surface"};
    case T::Windows:
        return {"VK_KHR_surface", "VK_KHR_win32_surface"};
    case T::Android:
        return {"VK_KHR_surface", "VK_KHR_android_surface"};
    case T::Headless:
        break;
    }
    return {};
}

VkSurfaceKHR Host::CreateSurface(VkInstance instance, PFN_vkGetInstanceProcAddr get_instance_proc_addr,
                                 [[maybe_unused]] std::uint64_t guest_native_window) {
    WindowInfo info;
    if (!GetWindowInfo(info)) {
        NVNVK_LOG_ERROR("NVN native: no host window to present to (Host::GetWindowInfo returned false)");
        return VK_NULL_HANDLE;
    }
    // `guest_native_window` is the nn::vi native window of the guest: it names the layer, which here is simply the host window.
    try {
        const VkSurfaceKHR surface = CreateSurfaceHandle(instance, get_instance_proc_addr, info);
        NVNVK_LOG_INFO("NVN native: VkSurface for guest native window %#llx created from the host window (type %d, handle %p)",
                       static_cast<unsigned long long>(guest_native_window), static_cast<int>(info.type), info.render_surface);
        return surface;
    } catch (const std::exception& e) {
        NVNVK_LOG_ERROR("NVN native: surface creation failed: %s", e.what());
    } catch (...) {
        NVNVK_LOG_ERROR("NVN native: surface creation failed");
    }
    return VK_NULL_HANDLE;
}

} // namespace NvnVk
