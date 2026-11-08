// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// What the embedding program (the "host": an emulator with a hook layer) provides to the library. nvnvk never sees the
// host's own types: guest memory, the window, logging and the pause/describe hooks of the stall watchdog all come through here.
//
// Threading contract: Initialize() runs once, before the first Call(). Host callbacks are invoked from library threads (the
// replay, present and watchdog threads, the guest core threads for Memory()), so every virtual must be thread-safe. Nothing
// here is called once per NVN call except CallContext (see call_context.h); the per-frame callbacks (present policy, layout,
// frame displayed) run on the presenting thread.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include <vulkan/vulkan_core.h>

#include "nvnvk/guest_memory.h"
#include "nvnvk/log.h"

namespace NvnVk {

/// Native window of the host as the windowing system names it (what vkCreate<Platform>SurfaceKHR needs).
struct WindowInfo {
    enum class Type { Headless, X11, Wayland, Windows, Android };
    Type type = Type::Headless;
    void* display_connection = nullptr; ///< Display* (X11), wl_display* (Wayland), unused on Windows and Android
    void* render_surface = nullptr;     ///< Window (X11), wl_surface* (Wayland), HWND (Windows), ANativeWindow* (Android)
};

/// Where the frame goes inside the window: the render area in device pixels and the destination rectangle of the game image
/// inside it (letterbox). Without it the image is stretched over the whole swapchain.
struct WindowLayout {
    std::uint32_t width{}, height{};  ///< render area, device pixels
    std::uint32_t x{}, y{}, w{}, h{}; ///< destination rectangle of the image inside it
};

/// Which VkPresentModeKHR the swapchain uses (re-queried at every present, a change recreates the swapchain).
enum class PresentPolicy {
    Game,        ///< from the game's NVN present interval: 0 = IMMEDIATE (MAILBOX), >= 1 = FIFO
    Fifo,        ///< vsync
    FifoRelaxed, ///< vsync, tears when late (falls back to FIFO)
    Mailbox,     ///< no vsync stall, latest frame wins (falls back to FIFO)
    Immediate,   ///< tearing allowed (falls back to MAILBOX, then FIFO)
    Unlimited,   ///< MAILBOX, else IMMEDIATE, else FIFO (speed limiter off)
};

class Host {
public:
    virtual ~Host() = default;

    // ---- required ---------------------------------------------------------------------------------------------------
    /// The guest address space (opaque NVN objects, pools, command data all live in it). Must outlive the library.
    virtual GuestMemory& Memory() = 0;
    /// Every log line of the library (formatted, no trailing newline). Any thread.
    virtual void Log(LogLevel level, const char* line) = 0;

    // ---- window (needed to present; a host that never presents, e.g. a headless test, may keep the defaults) ----------------
    /// The window to present to. False: no window (headless).
    virtual bool GetWindowInfo(WindowInfo& out) {
        (void)out;
        return false;
    }
    /// VkSurfaceKHR for the window the game's nvnWindow presents to (`guest_native_window` is the nn::vi native window value
    /// the game passed, informative). The default creates it from GetWindowInfo() for X11/Wayland/Windows. Override for a
    /// toolkit that owns surface creation. The library owns (destroys) the returned surface.
    virtual VkSurfaceKHR CreateSurface(VkInstance instance, PFN_vkGetInstanceProcAddr get_instance_proc_addr,
                                       std::uint64_t guest_native_window);
    virtual bool GetWindowLayout(WindowLayout& out) {
        (void)out;
        return false;
    }
    /// Refresh rate (Hz) of the display the window is on, 0 = unknown (then it is measured from FIFO back-pressure, which is less
    /// reliable). A host that learns it asynchronously calls SetDisplayRefreshHint() instead.
    virtual double DisplayRefreshHz() { return 0.0; }
    virtual PresentPolicy GetPresentPolicy() { return PresentPolicy::Game; }
    /// false = do not pace presents to the game's present interval (speed limiter off / turbo).
    virtual bool FrameLimitActive() { return true; }
    /// Called on the presenting thread after every game present (the host's frame-displayed notification).
    virtual void OnFrameDisplayed() {}

    // ---- stall watchdog -------------------------------------------------------------------------------------------------
    /// While true a missing present is not a stall (emulation paused).
    virtual bool IsPaused() { return false; }
    /// Text for the "guest threads" section of a stall dump (guest threads, kernel view). May be empty.
    virtual std::string DescribeGuest() { return {}; }
    /// Id of the guest thread running on the calling guest core (0 = unknown): the timeline recording, and the bookkeeping of
    /// guest waits that DeferGuestRetry splits into several calls.
    virtual std::uint32_t CurrentGuestThreadId() { return 0; }

    // ---- guest scheduling (optional) ------------------------------------------------------------------------------------
    /// Puts the calling guest thread to sleep for `ns` nanoseconds in the host's emulated kernel right after the current NVN
    /// call returns to the guest, so that the other guest threads of that emulated core run meanwhile (the real driver blocks
    /// the thread in a kernel wait; a host-side sleep inside the call would hold the whole core). Called only from a guest core
    /// thread inside Call(); several requests of one call add up. The guest observes the call returning after the sleep.
    /// False (the default) = unsupported: the library then waits on the calling host thread instead.
    virtual bool DeferGuestSleep(std::uint64_t ns) {
        (void)ns;
        return false;
    }
    /// Like DeferGuestSleep, but after the sleep the guest calls the same NVN function again with the same arguments instead of
    /// returning (the current call's result is discarded). A blocking wait whose condition the library cannot meet quickly
    /// becomes a series of short calls with kernel sleeps in between, so the waiting thread does not hold its emulated core.
    /// The library recognises the repeated call itself (guest thread id + arguments). False (the default) = unsupported.
    virtual bool DeferGuestRetry(std::uint64_t ns) {
        (void)ns;
        return false;
    }

    // ---- media interop (optional) ---------------------------------------------------------------------------------------
    /// A platform memory handle (the guest OS's nvmap handle, NvRmMemHandle) that covers guest memory [address, address + size).
    /// nvnTextureGetNvRmSurfaceNVX hands it to the guest, whose media libraries then let the guest's video decoder / image
    /// compositor engines write decoded frames into an NVN texture's storage. The host must report those engine writes like
    /// any other host write (OnHostWrite) so that the texture's image picks them up. 0 = unsupported (the default).
    virtual std::uint32_t CreateNvRmMemHandle(std::uint64_t address, std::uint64_t size) {
        (void)address;
        (void)size;
        return 0;
    }
    /// Releases a handle of CreateNvRmMemHandle (from nvnMemoryPoolFinalize, before the guest frees the storage).
    virtual void FreeNvRmMemHandle(std::uint32_t handle) { (void)handle; }

    // ---- self test -----------------------------------------------------------------------------------------------------
    /// Write guest memory through the host's OWN write path (the one HLE services and kernel copies use), not through
    /// Memory().HostPtr(): NVNVK_HOST_WRITE_SELFTEST uses it to prove that such writes reach OnHostWrite(). Default: unsupported.
    virtual bool HostWriteBlock(std::uint64_t addr, const void* src, std::size_t len) {
        (void)addr;
        (void)src;
        (void)len;
        return false;
    }
};

} // namespace NvnVk
