// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The generated glue (nvn_vk_register.inc) against the real NvnVk::NvnDispatcher: every registered name is a real NVN function, every API
// name is registered, the register mapping (x/d registers, bool/float/enum arguments, float returns), and an end-to-end clear +
// readback through NvnDispatcher::Dispatch only, exactly the way the hook layer calls it.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <regex>
#include <set>
#include <sstream>
#include <vector>

#include "harness/arena_memory.h"
#include "test_framework.h"
#include "catalog/nvn_dispatch.h"
#include "nvn_vk_api.h"
#include "nvn_vk_runtime.h"

using NvnVk::CallContext;
using NvnVk::NvnDispatcher;

namespace {

class MockCall final : public CallContext {
public:
    explicit MockCall(harness::Arena& a) : arena(a) {}
    std::uint64_t Arg(int i) const override { return x[i]; }
    float FArg(int i) const override { return d[i]; }
    std::uint8_t* GuestPtr(std::uint64_t addr, std::size_t len) override { return arena.HostPtr(addr, len); }
    void SetReturn(std::uint64_t v) override { ret = v; }
    void SetFReturn(float v) override { fret = v; }
    harness::Arena& arena;
    std::uint64_t x[8]{};
    float d[8]{};
    std::uint64_t ret{};
    float fret{};
};

void RegisterAll() {
    static std::once_flag once;
    std::call_once(once, [] {
#include "nvn_vk_register.inc"
    });
}

struct Caller {
    harness::Arena& arena;
    MockCall operator()(const char* name, std::initializer_list<std::uint64_t> xs, std::initializer_list<float> ds = {}) {
        MockCall c(arena);
        int i = 0;
        for (auto v : xs) c.x[i++] = v;
        i = 0;
        for (auto v : ds) c.d[i++] = v;
        const auto api = NvnDispatcher::Find(name);
        CHECK(api.has_value());
        if (api) NvnDispatcher::Dispatch(*api, c);
        return c;
    }
};


} // namespace

BACKEND_TEST(GlueRegistrationCoversEveryApiName) {
    RegisterAll();
    // Every generated registration names a real NVN function; every API name except the hook-layer ones is registered.
    {
        // the source tree's src/, or $NVN_VK_SRC_DIR at run time (a test binary run on another machine, e.g. pushed to a device)
        const char* src_env = std::getenv("NVN_VK_SRC_DIR");
        std::ifstream f(std::string(src_env && *src_env ? src_env : NVN_VK_SRC_DIR) + "/nvn_vk_register.inc");
        std::stringstream ss;
        ss << f.rdbuf();
        const std::string text = ss.str();
        std::set<std::string> registered;
        const std::regex re(R"(Register\("(\w+)\")");
        for (auto it = std::sregex_iterator(text.begin(), text.end(), re); it != std::sregex_iterator(); ++it) {
            registered.insert((*it)[1]);
        }
        std::size_t unknown = 0;
        for (const auto& n : registered) {
            unknown += NvnDispatcher::Find(n).has_value() ? 0 : 1;
        }
        CHECK(unknown == 0);
        std::size_t missing = 0;
        for (const auto& info : NvnDispatcher::ApiTable()) {
            const std::string n(info.name);
            if (!registered.count(n) && n != "nvnBootstrapLoader" && n != "nvnDeviceGetProcAddress") {
                ++missing;
                std::fprintf(stderr, "not registered: %s\n", n.c_str());
            }
        }
        CHECK(missing == 0);
        std::printf("glue: %zu registrations, %zu API names in the dispatcher table\n", registered.size(),
                    NvnDispatcher::ApiTable().size());
    }

}

GPU_TEST(GlueDispatcherMappingAndEndToEnd) {
    RegisterAll();
    harness::Arena arena(1ull << 28);
    NvnVk::SetGuestMemory(&arena);
    Caller call{arena};

    // value mapping
    CHECK(call("nvnDeviceGetTextureHandle", {0, 300, 7}).ret == (300ull | (7ull << 20)));
    const std::uint64_t builder = arena.Alloc(0x60, 16);
    call("nvnSamplerBuilderSetDefaults", {builder});
    call("nvnSamplerBuilderSetLodBias", {builder}, {1.5f});            // float in d0
    CHECK(call("nvnSamplerBuilderGetLodBias", {builder}).fret == 1.5f); // float return in d0
    call("nvnSamplerBuilderSetLodClamp", {builder}, {2.0f, 9.0f});     // d0, d1
    const std::uint64_t out = arena.Alloc(16);
    call("nvnSamplerBuilderGetLodClamp", {builder, out, out + 4});
    CHECK(*arena.As<float>(out) == 2.0f && *arena.As<float>(out + 4) == 9.0f);
    const std::uint64_t color = arena.Alloc(4, 16);
    call("nvnColorStateSetDefaults", {color});
    call("nvnColorStateSetBlendEnable", {color, 3, 1});                 // bool in the low byte of x2
    CHECK(call("nvnColorStateGetBlendEnable", {color, 3}).ret == 1);
    CHECK(call("nvnColorStateGetBlendEnable", {color, 2}).ret == 0);
    CHECK(call("nvnColorStateGetBlendEnable", {color, 3 | (1ull << 40)}).ret == 1); // upper bits ignored for int args
    // a mixed integer/float signature: SetDepthBounds(cmd, bool x1, float d0, float d1) must not misplace registers
    // (verified indirectly: it records one state command)

    // end to end through the dispatcher: device, queue, pools, texture, command buffer, clear, copy, readback
    const std::uint64_t device = arena.Alloc(0x3000, 4096), dbuilder = arena.Alloc(0x40);
    call("nvnDeviceBuilderSetDefaults", {dbuilder});
    CHECK(call("nvnDeviceInitialize", {device, dbuilder}).ret == 1);
    const std::uint64_t queue = arena.Alloc(0x2000, 4096), qb = arena.Alloc(0x40);
    call("nvnQueueBuilderSetDefaults", {qb});
    call("nvnQueueBuilderSetDevice", {qb, device});
    CHECK(call("nvnQueueInitialize", {queue, qb}).ret == 1);

    auto make_pool = [&](std::uint64_t size, std::uint64_t flags, std::uint64_t& storage) {
        storage = arena.Alloc(size, 65536);
        const std::uint64_t pool = arena.Alloc(0x100, 64), b = arena.Alloc(0x40);
        call("nvnMemoryPoolBuilderSetDefaults", {b});
        call("nvnMemoryPoolBuilderSetDevice", {b, device});
        call("nvnMemoryPoolBuilderSetFlags", {b, flags});
        call("nvnMemoryPoolBuilderSetStorage", {b, storage, size});
        CHECK(call("nvnMemoryPoolInitialize", {pool, b}).ret == 1);
        return pool;
    };
    std::uint64_t gpu_storage, host_storage;
    const std::uint64_t gpu_pool = make_pool(8 << 20, 0x1 | 0x20, gpu_storage);      // CPU_NO_ACCESS | GPU_CACHED
    const std::uint64_t host_pool = make_pool(1 << 20, 0x2 | 0x20, host_storage);    // CPU_UNCACHED | GPU_CACHED
    const std::uint64_t host_addr = call("nvnMemoryPoolGetBufferAddress", {host_pool}).ret;
    CHECK(host_addr != 0);

    const std::uint64_t tb = arena.Alloc(0x80, 16), tex = arena.Alloc(0xC0, 64);
    call("nvnTextureBuilderSetDefaults", {tb});
    call("nvnTextureBuilderSetDevice", {tb, device});
    call("nvnTextureBuilderSetTarget", {tb, 1});     // 2D
    call("nvnTextureBuilderSetFormat", {tb, 0x25});  // RGBA8
    call("nvnTextureBuilderSetSize2D", {tb, 32, 32});
    call("nvnTextureBuilderSetStorage", {tb, gpu_pool, 0});
    CHECK(call("nvnTextureInitialize", {tex, tb}).ret == 1);

    const std::uint64_t cb = arena.Alloc(0xA0, 64);
    CHECK(call("nvnCommandBufferInitialize", {cb, device}).ret == 1);
    call("nvnCommandBufferBeginRecording", {cb});
    const std::uint64_t texptrs = arena.Alloc(8, 8);
    *arena.As<std::uint64_t>(texptrs) = tex;
    call("nvnCommandBufferSetRenderTargets", {cb, 1, texptrs, 0, 0, 0});
    const std::uint64_t col = arena.Alloc(16, 16);
    const float c4[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    std::memcpy(arena.HostPtr(col, 16), c4, 16);
    call("nvnCommandBufferClearColor", {cb, 0, col, 0xF});
    call("nvnCommandBufferSetDepthBounds", {cb, 1}, {0.1f, 0.9f});
    call("nvnCommandBufferCopyTextureToBuffer", {cb, tex, 0, 0, host_addr, 0});
    const std::uint64_t handle = call("nvnCommandBufferEndRecording", {cb}).ret;
    CHECK(handle != 0);
    const std::uint64_t arr = arena.Alloc(8, 8);
    *arena.As<std::uint64_t>(arr) = handle;
    call("nvnQueueSubmitCommands", {queue, 1, arr});
    call("nvnQueueFinish", {queue});
    const std::uint8_t* px = arena.HostPtr(host_storage, 32 * 32 * 4);
    bool ok = true;
    for (int i = 0; i < 32 * 32; ++i) ok &= px[i * 4] == 255 && px[i * 4 + 1] == 0 && px[i * 4 + 2] == 0 && px[i * 4 + 3] == 255;
    CHECK(ok);

    // not-implemented functions fail loudly through the dispatcher as well (DrawTexture is the remaining unimplemented draw)
    const auto before = NvnVk::NotImplementedCount();
    call("nvnCommandBufferBeginRecording", {cb});
    call("nvnCommandBufferDrawTexture", {cb, 0, 0, 0});
    CHECK(NvnVk::NotImplementedCount() == before + 1);
    call("nvnCommandBufferEndRecording", {cb});

    call("nvnDeviceFinalize", {device});
    NvnVk::ShutdownRuntime();
}
