// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// NVN -> Vulkan backend executor tests: the NVN API surface (NvnVk::Api::nvn*) driven with guest-memory objects exactly as a
// game would (object lifecycle, clears, copies, synchronisation, threads, memory-pool mirroring, guest struct canaries, format
// sweep) on a real Vulkan device. Run through harness/env.h. The window/present timing test of the old standalone harness needs
// an X server and is covered by the in-binary `--pacing-test` instead.

// NVN -> Vulkan backend (milestone 1) test program.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <thread>

#include "harness/env.h"
#include "nvn_vk_builder_state.h"
#include "nvn_vk_objects.h"
#include "test_framework.h"
#include "texture/block_linear_cpu.h"
#include "texture/guest_write_registry.h"
#include "texture/tex_format.h"
#include "texture_layout.h"

using namespace harness;

namespace {

/// Fails the test when the Vulkan validation layer (NVNVK_VALIDATION=1, if installed) reported errors during it.
struct ExecutorValidationGuard {
    u64 before = g_validation_errors;
    ~ExecutorValidationGuard() { CHECK(g_validation_errors == before); }
};

u64 PutFloats(Env& e, std::initializer_list<float> v) {
    const u64 a = e.arena.Alloc(v.size() * 4, 16);
    std::memcpy(e.arena.HostPtr(a, v.size() * 4), v.begin(), v.size() * 4);
    return a;
}
u64 PutU32(Env& e, std::initializer_list<std::uint32_t> v) {
    const u64 a = e.arena.Alloc(v.size() * 4, 16);
    std::memcpy(e.arena.HostPtr(a, v.size() * 4), v.begin(), v.size() * 4);
    return a;
}
u64 PutRegion(Env& e, int x, int y, int z, int w, int h, int d) {
    const u64 a = e.arena.Alloc(sizeof(Nvn::CopyRegion), 16);
    *e.arena.As<Nvn::CopyRegion>(a) = {x, y, z, w, h, d};
    return a;
}
u64 PutPtrs(Env& e, std::initializer_list<u64> v) {
    const u64 a = e.arena.Alloc(v.size() * 8, 8);
    std::memcpy(e.arena.HostPtr(a, v.size() * 8), v.begin(), v.size() * 8);
    return a;
}

/// Command buffer recording helper.
struct Rec {
    Env& e;
    u64 cb;
    explicit Rec(Env& env) : e(env), cb(env.NewCmdBuf()) { A::nvnCommandBufferBeginRecording(cb); }
    u64 End() { return A::nvnCommandBufferEndRecording(cb); }
    void SetRT(const Tex& t, const Tex* ds = nullptr) {
        const u64 colors = PutPtrs(e, {t.obj});
        A::nvnCommandBufferSetRenderTargets(cb, 1, colors, 0, ds ? ds->obj : 0, 0);
    }
    void Clear(float r, float g, float b, float a, int idx = 0, int mask = 0xF) {
        A::nvnCommandBufferClearColor(cb, idx, PutFloats(e, {r, g, b, a}), mask);
    }
    void ToBuffer(const Tex& t, u64 addr, u64 view = 0, u64 region = 0) {
        A::nvnCommandBufferCopyTextureToBuffer(cb, t.obj, view, region, addr, 0);
    }
    void FromBuffer(u64 addr, const Tex& t, u64 view = 0, u64 region = 0) {
        A::nvnCommandBufferCopyBufferToTexture(cb, addr, t.obj, view, region, 0);
    }
    void Barrier() { A::nvnCommandBufferBarrier(cb, 0x3F); }
};

// Build a texture view struct in guest memory.
u64 MakeView(Env& e, int base_level, int levels, int min_layer, int layers) {
    const u64 v = e.arena.Alloc(Nvn::kTextureViewSize, 16);
    A::nvnTextureViewSetDefaults(v);
    if (levels > 0) A::nvnTextureViewSetLevels(v, base_level, levels);
    if (layers > 0) A::nvnTextureViewSetLayers(v, min_layer, layers);
    return v;
}

NvnVk::ContextCreateInfo BaseConfig() {
    NvnVk::ContextCreateInfo cfg;
    const char* v = std::getenv("NVNVK_VALIDATION");
    cfg.enable_validation = v && v[0] == '1';
    return cfg;
}


// =====================================================================================================
// (1) every object type: create and tear down
// =====================================================================================================
GPU_TEST(ExecutorLifecycle) {
    ExecutorValidationGuard validation_guard_;
    Env e;
    CHECK(e.Init(BaseConfig()));
    if (!e.ready) return;
    NvnVk::Context* rt_ctx = NvnVk::GetContext();
    std::printf("  device: %s (vendor %04x), validation %s\n", rt_ctx->caps.device_name.c_str(), rt_ctx->caps.vendor_id,
                rt_ctx->ValidationActive() ? "ON" : "off");
    CHECK(rt_ctx->caps.vendor_id != 0);

    // device queries
    int v = 0;
    const u64 out = e.arena.Alloc(16);
    A::nvnDeviceGetInteger(e.device, static_cast<u32>(Nvn::DeviceInfo::UNIFORM_BUFFER_ALIGNMENT), out);
    CHECK_EQ(*e.arena.As<int>(out), 256);
    A::nvnDeviceGetInteger(e.device, static_cast<u32>(Nvn::DeviceInfo::API_MAJOR_VERSION), out);
    CHECK_EQ(*e.arena.As<int>(out), 53);
    CHECK_EQ(A::nvnDeviceGetTextureHandle(e.device, 300, 7), (300ull | (7ull << 20)));
    (void)v;

    // memory pools of every kind
    using F = Nvn::MemoryPoolFlags;
    Pool cpu_gpu = e.MakePool(1 << 20, static_cast<u32>(F::CPU_CACHED) | static_cast<u32>(F::GPU_CACHED));
    Pool gpu_only = e.MakePool(1 << 20, static_cast<u32>(F::CPU_NO_ACCESS) | static_cast<u32>(F::GPU_CACHED));
    Pool code = e.MakePool(1 << 20, static_cast<u32>(F::CPU_UNCACHED) | static_cast<u32>(F::GPU_CACHED) | static_cast<u32>(F::SHADER_CODE));
    Pool cpu_only = e.MakePool(1 << 20, static_cast<u32>(F::CPU_CACHED) | static_cast<u32>(F::GPU_NO_ACCESS));
    CHECK(cpu_gpu.obj && gpu_only.obj && code.obj && cpu_only.obj);
    CHECK(cpu_gpu.addr != 0 && gpu_only.addr != 0 && code.addr != 0 && cpu_only.addr != 0);
    CHECK(A::nvnMemoryPoolMap(cpu_gpu.obj) == cpu_gpu.storage);
    CHECK(A::nvnMemoryPoolMap(gpu_only.obj) == 0);
    CHECK_EQ(A::nvnMemoryPoolGetSize(cpu_gpu.obj), 1u << 20);

    // buffers
    const u64 buf = e.MakeBuffer(cpu_gpu, 4096, 8192);
    CHECK(buf != 0);
    CHECK_EQ(A::nvnBufferGetAddress(buf), cpu_gpu.addr + 4096);
    CHECK_EQ(A::nvnBufferMap(buf), cpu_gpu.storage + 4096);
    CHECK_EQ(A::nvnBufferGetSize(buf), 8192);
    CHECK_EQ(A::nvnBufferGetMemoryPool(buf), cpu_gpu.obj);
    CHECK_EQ(e.MakeBuffer(cpu_gpu, 1 << 20, 16), 0); // out of range must fail

    // textures of many shapes
    std::vector<Tex> texs;
    auto add = [&](TexDesc d) {
        Tex t = e.MakeTexture(d);
        CHECK(t.ok);
        texs.push_back(t);
        return t;
    };
    add({TextureTarget::_2D, Format::RGBA8, 128, 128, 1, 4});
    add({TextureTarget::_2D, Format::RGBA8_SRGB, 64, 64, 1, 1});
    add({TextureTarget::_2D, Format::BGRA8, 64, 64, 1, 1});
    add({TextureTarget::_2D, Format::RGB10A2, 64, 64, 1, 1});
    add({TextureTarget::_2D, Format::R11G11B10F, 64, 64, 1, 1});
    add({TextureTarget::_2D, Format::RGBA16F, 64, 64, 1, 1});
    add({TextureTarget::_2D, Format::RGBA32F, 64, 64, 1, 1});
    add({TextureTarget::_2D, Format::DEPTH32F, 64, 64, 1, 1});
    add({TextureTarget::_2D, Format::DEPTH24_STENCIL8, 64, 64, 1, 1});
    add({TextureTarget::_2D, Format::DEPTH16, 64, 64, 1, 1});
    add({TextureTarget::_2D, Format::RGBA_DXT1, 64, 64, 1, 3});
    add({TextureTarget::_2D, Format::RGBA_DXT5_SRGB, 64, 64, 1, 1});
    add({TextureTarget::_2D, Format::BPTC_UNORM, 64, 64, 1, 1});
    add({TextureTarget::_2D, Format::RGBA_ASTC_4x4, 64, 64, 1, 1}); // no native ASTC on this GPU: decoded fallback
    add({TextureTarget::_1D, Format::R8, 128, 1, 1, 1});
    add({TextureTarget::_1D_ARRAY, Format::RGBA8, 128, 4, 1, 1});
    add({TextureTarget::_2D_ARRAY, Format::RGBA8, 32, 32, 6, 3});
    add({TextureTarget::_3D, Format::RGBA8, 32, 32, 16, 2});
    add({TextureTarget::CUBEMAP, Format::RGBA8, 64, 64, 1, 1});
    add({TextureTarget::CUBEMAP_ARRAY, Format::RGBA8, 64, 64, 12, 1});
    add({TextureTarget::_2D_MULTISAMPLE, Format::RGBA8, 64, 64, 1, 1, 4});
    add({TextureTarget::RECTANGLE, Format::RGBA8, 100, 50, 1, 1});
    CHECK(A::nvnTextureGetWidth(texs[0].obj) == 128);
    CHECK(A::nvnTextureGetLevels(texs[0].obj) == 4);
    CHECK(A::nvnTextureGetFormat(texs[1].obj) == static_cast<u32>(Format::RGBA8_SRGB));
    CHECK(A::nvnTextureGetTextureAddress(texs[0].obj) >= gpu_only.addr || true);
    CHECK(A::nvnTextureGetTextureAddress(texs[0].obj) == e.gpu.addr + A::nvnTextureGetMemoryOffset(texs[0].obj));
    CHECK(A::nvnTextureGetStorageSize(texs[0].obj) > 0);
    // LINEAR textures exist (storage = stride * rows, 32-byte aligned); the pool texels are uploaded by the TextureBacking.
    TexDesc lin{TextureTarget::_2D, Format::RGBA8, 64, 64, 1, 1, 0, static_cast<u32>(Nvn::TextureFlags::LINEAR)};
    const NvnVk::u64 ni_lin = NvnVk::NotImplementedCount();
    Tex linear = e.MakeTexture(lin);
    CHECK(linear.ok);
    CHECK(linear.ok && A::nvnTextureGetStorageSize(linear.obj) == 64 * 4 * 64);
    CHECK(NvnVk::NotImplementedCount() == ni_lin);

    // views, samplers, descriptor pools
    const u64 view = MakeView(e, 1, 1, 0, 0);
    CHECK(A::nvnTextureViewCompare(view, view));
    int base = -1, n = -1;
    const u64 po = e.arena.Alloc(8);
    CHECK(A::nvnTextureViewGetLevels(view, po, po + 4));
    base = *e.arena.As<int>(po);
    n = *e.arena.As<int>(po + 4);
    CHECK(base == 1 && n == 1);

    const u64 sb = e.arena.Alloc(Nvn::kSamplerBuilderSize);
    A::nvnSamplerBuilderSetDefaults(sb);
    A::nvnSamplerBuilderSetDevice(sb, e.device);
    A::nvnSamplerBuilderSetMinMagFilter(sb, static_cast<u32>(Nvn::MinFilter::LINEAR_MIPMAP_LINEAR),
                                        static_cast<u32>(Nvn::MagFilter::LINEAR));
    A::nvnSamplerBuilderSetWrapMode(sb, static_cast<u32>(Nvn::WrapMode::CLAMP_TO_EDGE),
                                    static_cast<u32>(Nvn::WrapMode::MIRRORED_REPEAT), static_cast<u32>(Nvn::WrapMode::CLAMP_TO_BORDER));
    A::nvnSamplerBuilderSetMaxAnisotropy(sb, 8.0f);
    A::nvnSamplerBuilderSetBorderColor(sb, PutFloats(e, {0.f, 0.f, 0.f, 1.f}));
    A::nvnSamplerBuilderSetCompare(sb, static_cast<u32>(Nvn::CompareMode::COMPARE_R_TO_TEXTURE), static_cast<u32>(Nvn::CompareFunc::LEQUAL));
    const u64 sampler = e.arena.Alloc(Nvn::kSamplerSize, 16);
    CHECK(A::nvnSamplerInitialize(sampler, sb));
    CHECK_EQ(A::nvnSamplerGetMaxAnisotropy(sampler) > 7.9f, 1);

    Pool tp_mem = e.MakePool(1 << 20, static_cast<u32>(F::CPU_UNCACHED) | static_cast<u32>(F::GPU_CACHED));
    const u64 tpool = e.arena.Alloc(Nvn::kTexturePoolSize, 16);
    CHECK(A::nvnTexturePoolInitialize(tpool, tp_mem.obj, 0, 1024));
    A::nvnTexturePoolRegisterTexture(tpool, 300, texs[0].obj, 0);
    A::nvnTexturePoolRegisterTexture(tpool, 301, texs[0].obj, view);
    A::nvnTexturePoolRegisterImage(tpool, 302, texs[1].obj, 0);
    CHECK_EQ(A::nvnTexturePoolGetSize(tpool), 1024);
    const u64 spool = e.arena.Alloc(Nvn::kSamplerPoolSize, 16);
    CHECK(A::nvnSamplerPoolInitialize(spool, tp_mem.obj, 64 << 10, 512));
    A::nvnSamplerPoolRegisterSampler(spool, 300, sampler);
    A::nvnSamplerPoolRegisterSamplerBuilder(spool, 301, sb);

    // bindless handle -> (image view, sampler) through the pools
    {
        auto tp = NvnVk::Runtime::Get().texture_pools.Find(tpool);
        auto sp = NvnVk::Runtime::Get().sampler_pools.Find(spool);
        const u64 handle = A::nvnDeviceGetTextureHandle(e.device, 300, 301);
        NvnVk::ResolvedHandle rh = NvnVk::ResolveTextureHandle(*tp, sp.get(), handle);
        CHECK(rh.texture != nullptr && rh.view != VK_NULL_HANDLE);
        CHECK(rh.sampler != nullptr && rh.vk_sampler != VK_NULL_HANDLE);
        CHECK(NvnVk::ResolveTextureHandle(*tp, sp.get(), A::nvnDeviceGetTextureHandle(e.device, 17, 0)).texture == nullptr);
    }

    // program object (shader upload is milestone 2)
    const u64 program = e.arena.Alloc(Nvn::kProgramSize, 16);
    CHECK(A::nvnProgramInitialize(program, e.device));

    // sync + event + window-less objects
    const u64 sync = e.NewSync();
    const u64 eb = e.arena.Alloc(Nvn::kEventBuilderSize);
    A::nvnEventBuilderSetDefaults(eb);
    A::nvnEventBuilderSetStorage(eb, cpu_gpu.obj, 128);
    const u64 ev = e.arena.Alloc(Nvn::kEventSize, 16);
    CHECK(A::nvnEventInitialize(ev, eb));
    A::nvnEventSignal(ev, static_cast<u32>(Nvn::EventSignalMode::WRITE), 5);
    CHECK_EQ(A::nvnEventGetValue(ev), 5u);
    A::nvnEventSignal(ev, static_cast<u32>(Nvn::EventSignalMode::ADD), 3);
    CHECK_EQ(*e.arena.As<std::uint32_t>(cpu_gpu.storage + 128), 8u);

    // an empty command buffer round trip
    Rec r(e);
    const u64 h = r.End();
    CHECK(h != 0);
    e.Submit({h});
    CHECK(e.FenceWait());
    A::nvnDeviceFinalizeCommandHandle(e.device, h);

    // teardown, in an order the game might use
    A::nvnEventFinalize(ev);
    A::nvnSyncFinalize(sync);
    A::nvnProgramFinalize(program);
    A::nvnSamplerPoolFinalize(spool);
    A::nvnTexturePoolFinalize(tpool);
    A::nvnSamplerFinalize(sampler);
    for (Tex& t : texs) e.DestroyTexture(t);
    A::nvnBufferFinalize(buf);
    A::nvnMemoryPoolFinalize(cpu_gpu.obj);
    A::nvnMemoryPoolFinalize(gpu_only.obj);
    A::nvnMemoryPoolFinalize(code.obj);
    A::nvnMemoryPoolFinalize(cpu_only.obj);
    A::nvnMemoryPoolFinalize(tp_mem.obj);
    A::nvnCommandBufferFinalize(r.cb);
    e.Shutdown();
}

// A game stopped mid-frame: its command buffers are still recording when the layer shuts down (Runtime::Shutdown without
// EndRecording / Finalize), and their recorded commands reference pools and textures. Neither the recording thread's command
// buffer lookup cache nor that of a thread that already exited may keep them (and their VkBuffer / VkImage) alive past
// vkDestroyDevice: VUID-vkDestroyDevice-device-05137, counted by Env::Shutdown under NVNVK_VALIDATION=1.
GPU_TEST(ExecutorShutdownWhileRecording) {
    ExecutorValidationGuard validation_guard_;
    Env e;
    CHECK(e.Init(BaseConfig()));
    if (!e.ready) return;
    using F = Nvn::MemoryPoolFlags;
    NvnVk::Runtime& rt = NvnVk::Runtime::Get();
    Pool src = e.MakePool(1 << 20, static_cast<u32>(F::CPU_UNCACHED) | static_cast<u32>(F::GPU_CACHED));
    Pool worker_src = e.MakePool(1 << 20, static_cast<u32>(F::CPU_UNCACHED) | static_cast<u32>(F::GPU_CACHED));
    Tex target = e.MakeTexture({});
    CHECK((src.obj && worker_src.obj && target.ok));
    const std::weak_ptr<NvnVk::MemoryPool> src_obj = rt.pools.Find(src.obj);
    const std::weak_ptr<NvnVk::MemoryPool> worker_src_obj = rt.pools.Find(worker_src.obj);
    const std::weak_ptr<NvnVk::Texture> target_obj = rt.textures.Find(target.obj);

    // this thread: recording, never ended
    Rec r(e);
    r.SetRT(target);
    r.Clear(0.25f, 0.5f, 0.75f, 1.0f);
    A::nvnCommandBufferCopyBufferToBuffer(r.cb, src.addr, e.host.addr, 256, 0);
    // a render worker that recorded and exited without ending its command buffer
    const u64 worker_cb = e.NewCmdBuf();
    std::thread worker([&] {
        A::nvnCommandBufferBeginRecording(worker_cb);
        A::nvnCommandBufferCopyBufferToBuffer(worker_cb, worker_src.addr, e.host.addr + 256, 256, 0);
    });
    worker.join();

    e.Shutdown();
    CHECK(src_obj.expired());
    CHECK(worker_src_obj.expired());
    CHECK(target_obj.expired());
}

// =====================================================================================================
// (2) clears and copies with exact readback
// =====================================================================================================
GPU_TEST(ExecutorClears) {
    ExecutorValidationGuard validation_guard_;
    Env e;
    CHECK(e.Init(BaseConfig()));
    if (!e.ready) return;

    // RGBA8 UNORM: exact bytes
    {
        Tex rt = e.MakeTexture({TextureTarget::_2D, Format::RGBA8, 64, 64, 1, 1});
        auto out = e.HostAlloc(64 * 64 * 4);
        Rec r(e);
        r.SetRT(rt);
        r.Clear(51 / 255.f, 102 / 255.f, 153 / 255.f, 204 / 255.f);
        r.ToBuffer(rt, out.addr);
        e.Submit({r.End()});
        e.Finish();
        bool ok = true;
        for (int i = 0; i < 64 * 64; ++i) {
            const u8* p = out.ptr + i * 4;
            ok &= p[0] == 51 && p[1] == 102 && p[2] == 153 && p[3] == 204;
        }
        CHECK(ok);
    }
    // scissored clear: red everywhere, green in the scissor rectangle
    {
        Tex rt = e.MakeTexture({TextureTarget::_2D, Format::RGBA8, 64, 64, 1, 1});
        auto out = e.HostAlloc(64 * 64 * 4);
        Rec r(e);
        r.SetRT(rt);
        r.Clear(1, 0, 0, 1);
        A::nvnCommandBufferSetScissor(r.cb, 8, 16, 20, 10);
        r.Clear(0, 1, 0, 1);
        A::nvnCommandBufferSetScissor(r.cb, 0, 0, 65536, 65536); // GPU state persists across submissions: restore
        r.ToBuffer(rt, out.addr);
        e.Submit({r.End()});
        e.Finish();
        bool ok = true;
        for (int y = 0; y < 64; ++y) {
            for (int x = 0; x < 64; ++x) {
                const u8* p = out.ptr + (y * 64 + x) * 4;
                const bool inside = x >= 8 && x < 28 && y >= 16 && y < 26;
                ok &= inside ? (p[0] == 0 && p[1] == 255 && p[2] == 0) : (p[0] == 255 && p[1] == 0 && p[2] == 0);
            }
        }
        CHECK(ok);
    }
    // multiple render targets, including an empty slot
    {
        Tex a = e.MakeTexture({TextureTarget::_2D, Format::RGBA8, 16, 16, 1, 1});
        Tex b = e.MakeTexture({TextureTarget::_2D, Format::RGBA8, 16, 16, 1, 1});
        auto oa = e.HostAlloc(16 * 16 * 4), ob = e.HostAlloc(16 * 16 * 4);
        Rec r(e);
        A::nvnCommandBufferSetRenderTargets(r.cb, 2, PutPtrs(e, {a.obj, b.obj}), 0, 0, 0);
        r.Clear(1, 0, 0, 1, 0);
        r.Clear(0, 0, 1, 1, 1);
        A::nvnCommandBufferSetRenderTargets(r.cb, 2, PutPtrs(e, {0, b.obj}), 0, 0, 0);
        r.Clear(0, 1, 0, 1, 1);
        r.ToBuffer(a, oa.addr);
        r.ToBuffer(b, ob.addr);
        e.Submit({r.End()});
        e.Finish();
        CHECK(oa.ptr[0] == 255 && oa.ptr[1] == 0 && oa.ptr[2] == 0);
        CHECK(ob.ptr[0] == 0 && ob.ptr[1] == 255 && ob.ptr[2] == 0);
    }
    // sRGB render target: raw bytes of the sRGB encoding of linear 0.5 (188) / 1.0 (255) / 0.0
    {
        Tex rt = e.MakeTexture({TextureTarget::_2D, Format::RGBA8_SRGB, 16, 16, 1, 1});
        auto out = e.HostAlloc(16 * 16 * 4);
        Rec r(e);
        r.SetRT(rt);
        r.Clear(0.5f, 1.0f, 0.0f, 0.5f);
        r.ToBuffer(rt, out.addr);
        e.Submit({r.End()});
        e.Finish();
        CHECK(std::abs(out.ptr[0] - 188) <= 1);
        CHECK_EQ(out.ptr[1], 255);
        CHECK_EQ(out.ptr[2], 0);
        CHECK(std::abs(out.ptr[3] - 128) <= 1); // alpha stays linear
    }
    // integer formats and floats
    {
        Tex ui = e.MakeTexture({TextureTarget::_2D, Format::RGBA8UI, 8, 8, 1, 1});
        auto out = e.HostAlloc(8 * 8 * 4);
        Rec r(e);
        r.SetRT(ui);
        A::nvnCommandBufferClearColorui(r.cb, 0, PutU32(e, {1, 2, 3, 200}), 0xF);
        r.ToBuffer(ui, out.addr);
        e.Submit({r.End()});
        e.Finish();
        CHECK(out.ptr[0] == 1 && out.ptr[1] == 2 && out.ptr[2] == 3 && out.ptr[3] == 200);

        Tex f = e.MakeTexture({TextureTarget::_2D, Format::R32F, 8, 8, 1, 1});
        auto out2 = e.HostAlloc(8 * 8 * 4);
        Rec r2(e);
        r2.SetRT(f);
        r2.Clear(3.5f, 0, 0, 0);
        r2.ToBuffer(f, out2.addr);
        e.Submit({r2.End()});
        e.Finish();
        CHECK(*reinterpret_cast<float*>(out2.ptr) == 3.5f);

        Tex si = e.MakeTexture({TextureTarget::_2D, Format::RG16I, 8, 8, 1, 1});
        auto out3 = e.HostAlloc(8 * 8 * 4);
        Rec r3(e);
        r3.SetRT(si);
        A::nvnCommandBufferClearColori(r3.cb, 0, PutU32(e, {static_cast<std::uint32_t>(-5), 700, 0, 0}), 0xF);
        r3.ToBuffer(si, out3.addr);
        e.Submit({r3.End()});
        e.Finish();
        CHECK(reinterpret_cast<std::int16_t*>(out3.ptr)[0] == -5 && reinterpret_cast<std::int16_t*>(out3.ptr)[1] == 700);
    }
    // depth / stencil
    {
        Tex color = e.MakeTexture({TextureTarget::_2D, Format::RGBA8, 32, 32, 1, 1});
        Tex ds = e.MakeTexture({TextureTarget::_2D, Format::DEPTH32F, 32, 32, 1, 1});
        auto out = e.HostAlloc(32 * 32 * 4);
        Rec r(e);
        r.SetRT(color, &ds);
        A::nvnCommandBufferClearDepthStencil(r.cb, 0.25f, true, 0, 0);
        r.ToBuffer(ds, out.addr);
        e.Submit({r.End()});
        e.Finish();
        bool ok = true;
        for (int i = 0; i < 32 * 32; ++i) ok &= reinterpret_cast<float*>(out.ptr)[i] == 0.25f;
        CHECK(ok);

        Tex ds2 = e.MakeTexture({TextureTarget::_2D, Format::DEPTH24_STENCIL8, 32, 32, 1, 1});
        auto out2 = e.HostAlloc(32 * 32);
        Rec r2(e);
        r2.SetRT(color, &ds2);
        A::nvnCommandBufferClearDepthStencil(r2.cb, 1.0f, true, 0x2A, 0xFF);
        const u64 sview = e.arena.Alloc(Nvn::kTextureViewSize, 16);
        A::nvnTextureViewSetDefaults(sview);
        A::nvnTextureViewSetDepthStencilMode(sview, static_cast<u32>(Nvn::TextureDepthStencilMode::STENCIL));
        r2.ToBuffer(ds2, out2.addr, sview);
        e.Submit({r2.End()});
        e.Finish();
        ok = true;
        for (int i = 0; i < 32 * 32; ++i) ok &= out2.ptr[i] == 0x2A;
        CHECK(ok);
    }
    // ClearTexture on a region + ClearBuffer + UpdateUniformBuffer
    {
        Tex t = e.MakeTexture({TextureTarget::_2D, Format::RGBA8, 32, 32, 1, 1});
        auto out = e.HostAlloc(32 * 32 * 4);
        Rec r(e);
        A::nvnCommandBufferClearTexture(r.cb, t.obj, 0, 0, PutFloats(e, {0, 0, 0, 0}), 0xF);
        A::nvnCommandBufferClearTexture(r.cb, t.obj, 0, PutRegion(e, 4, 4, 0, 8, 8, 1), PutFloats(e, {1, 1, 1, 1}), 0xF);
        r.ToBuffer(t, out.addr);
        e.Submit({r.End()});
        e.Finish();
        bool ok = true;
        for (int y = 0; y < 32; ++y)
            for (int x = 0; x < 32; ++x) {
                const bool in = x >= 4 && x < 12 && y >= 4 && y < 12;
                const std::uint32_t px = *reinterpret_cast<std::uint32_t*>(out.ptr + (y * 32 + x) * 4);
                ok &= px == (in ? 0xFFFFFFFFu : 0u);
            }
        CHECK(ok);

        auto buf = e.HostAlloc(4096);
        std::memset(buf.ptr, 0, 4096);
        Rec r2(e);
        A::nvnCommandBufferClearBuffer(r2.cb, buf.addr, 1024, 0xDEADBEEF);
        const u64 data = e.arena.Alloc(16);
        for (int i = 0; i < 16; ++i) *e.arena.As<u8>(data + i) = static_cast<u8>(0xA0 + i);
        A::nvnCommandBufferUpdateUniformBuffer(r2.cb, buf.addr + 2048, 256, 16, 16, data);
        A::nvnCommandBufferReportValue(r2.cb, 0x12345678, buf.addr + 3000);
        e.Submit({r2.End()});
        e.Finish();
        CHECK(reinterpret_cast<std::uint32_t*>(buf.ptr)[0] == 0xDEADBEEF && reinterpret_cast<std::uint32_t*>(buf.ptr)[255] == 0xDEADBEEF);
        CHECK(reinterpret_cast<std::uint32_t*>(buf.ptr)[256] == 0);
        bool ok2 = true;
        for (int i = 0; i < 16; ++i) ok2 &= buf.ptr[2048 + 16 + i] == 0xA0 + i;
        CHECK(ok2);
        CHECK(*reinterpret_cast<std::uint32_t*>(buf.ptr + 3000) == 0x12345678);
    }
    e.Shutdown();
}

// =====================================================================================================
// copies
// =====================================================================================================
GPU_TEST(ExecutorCopies) {
    ExecutorValidationGuard validation_guard_;
    Env e;
    CHECK(e.Init(BaseConfig()));
    if (!e.ready) return;

    // buffer -> buffer
    {
        auto a = e.HostAlloc(4096), b = e.HostAlloc(4096);
        for (int i = 0; i < 4096; ++i) a.ptr[i] = static_cast<u8>(i * 7);
        std::memset(b.ptr, 0, 4096);
        Rec r(e);
        A::nvnCommandBufferCopyBufferToBuffer(r.cb, a.addr + 64, b.addr + 128, 1000, 0);
        e.Submit({r.End()});
        e.Finish();
        CHECK(std::memcmp(b.ptr + 128, a.ptr + 64, 1000) == 0);
        CHECK(b.ptr[127] == 0 && b.ptr[1128] == 0);
    }
    // buffer -> texture -> buffer with custom strides, and texture -> texture copy
    {
        const int W = 24, H = 16;
        Tex t = e.MakeTexture({TextureTarget::_2D, Format::RGBA8, W, H, 1, 1});
        Tex t2 = e.MakeTexture({TextureTarget::_2D, Format::RGBA8, W, H, 1, 1});
        const int row_stride = 128; // bytes, > 24*4
        auto src = e.HostAlloc(row_stride * H);
        auto dst = e.HostAlloc(W * H * 4);
        std::memset(src.ptr, 0xEE, row_stride * H);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < 4; ++c) src.ptr[y * row_stride + x * 4 + c] = static_cast<u8>(x * 9 + y * 13 + c * 50);
        Rec r(e);
        A::nvnCommandBufferSetCopyRowStride(r.cb, row_stride);
        r.FromBuffer(src.addr, t);
        A::nvnCommandBufferSetCopyRowStride(r.cb, 0);
        A::nvnCommandBufferCopyTextureToTexture(r.cb, t.obj, 0, 0, t2.obj, 0, 0, 0);
        r.ToBuffer(t2, dst.addr);
        e.Submit({r.End()});
        e.Finish();
        bool ok = true;
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < 4; ++c) ok &= dst.ptr[(y * W + x) * 4 + c] == static_cast<u8>(x * 9 + y * 13 + c * 50);
        CHECK(ok);
    }
    // sub-region copy between textures + scaled blit
    {
        Tex a = e.MakeTexture({TextureTarget::_2D, Format::RGBA8, 32, 32, 1, 1});
        Tex b = e.MakeTexture({TextureTarget::_2D, Format::RGBA8, 64, 64, 1, 1});
        auto out = e.HostAlloc(64 * 64 * 4);
        Rec r(e);
        A::nvnCommandBufferClearTexture(r.cb, a.obj, 0, 0, PutFloats(e, {0, 0, 1, 1}), 0xF);
        A::nvnCommandBufferClearTexture(r.cb, b.obj, 0, 0, PutFloats(e, {1, 0, 0, 1}), 0xF);
        // copy a 16x16 piece of a into b at (10,20)
        A::nvnCommandBufferCopyTextureToTexture(r.cb, a.obj, 0, PutRegion(e, 0, 0, 0, 16, 16, 1), b.obj, 0,
                                                PutRegion(e, 10, 20, 0, 16, 16, 1), 0);
        // scaled: a (32x32 blue) -> b (40,40, 20x20) nearest
        A::nvnCommandBufferCopyTextureToTexture(r.cb, a.obj, 0, 0, b.obj, 0, PutRegion(e, 40, 40, 0, 20, 20, 1), 0);
        r.ToBuffer(b, out.addr);
        e.Submit({r.End()});
        e.Finish();
        auto px = [&](int x, int y) { return *reinterpret_cast<std::uint32_t*>(out.ptr + (y * 64 + x) * 4); };
        CHECK_EQ(px(10, 20), 0xFFFF0000u);
        CHECK_EQ(px(25, 35), 0xFFFF0000u);
        CHECK_EQ(px(26, 36), 0xFF0000FFu); // outside the 16x16 copy: still red (ABGR memory order: R=ff -> 0xFF0000FF)
        CHECK_EQ(px(45, 45), 0xFFFF0000u);
        CHECK_EQ(px(5, 5), 0xFF0000FFu);
    }
    // a copy between a linear and an sRGB format converts (encode into / decode from the sRGB side); sRGB -> sRGB moves raw bytes
    {
        const int W = 16, H = 16;
        auto encode = [](double v) { return v <= 0.0031308 ? 12.92 * v : 1.055 * std::pow(v, 1.0 / 2.4) - 0.055; };
        auto decode = [](double v) { return v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4); };
        Tex lin = e.MakeTexture({TextureTarget::_2D, Format::RGBA8, W, H, 1, 1});
        Tex srgb = e.MakeTexture({TextureTarget::_2D, Format::RGBA8_SRGB, W, H, 1, 1});
        Tex srgb2 = e.MakeTexture({TextureTarget::_2D, Format::RGBA8_SRGB, W, H, 1, 1});
        Tex lin2 = e.MakeTexture({TextureTarget::_2D, Format::RGBA8, W, H, 1, 1});
        Tex big = e.MakeTexture({TextureTarget::_2D, Format::RGBA8_SRGB, 2 * W, 2 * H, 1, 1});
        auto in = e.HostAlloc(W * H * 4);
        auto out_enc = e.HostAlloc(W * H * 4), out_dec = e.HostAlloc(W * H * 4), out_raw = e.HostAlloc(W * H * 4);
        auto out_big = e.HostAlloc(4 * W * H * 4);
        for (int i = 0; i < W * H; ++i) {
            in.ptr[i * 4 + 0] = static_cast<u8>(i);
            in.ptr[i * 4 + 1] = static_cast<u8>(255 - i);
            in.ptr[i * 4 + 2] = static_cast<u8>((i * 37) & 0xFF);
            in.ptr[i * 4 + 3] = static_cast<u8>(i ^ 0x5A); // alpha is linear in both formats
        }
        Rec r(e);
        r.FromBuffer(in.addr, lin);
        A::nvnCommandBufferCopyTextureToTexture(r.cb, lin.obj, 0, 0, srgb.obj, 0, 0, 0);  // encodes
        A::nvnCommandBufferCopyTextureToTexture(r.cb, srgb.obj, 0, 0, srgb2.obj, 0, 0, 0); // raw
        A::nvnCommandBufferCopyTextureToTexture(r.cb, srgb.obj, 0, 0, lin2.obj, 0, 0, 0);  // decodes
        A::nvnCommandBufferCopyTextureToTexture(r.cb, lin.obj, 0, 0, big.obj, 0, 0, 0);    // scaled (nearest) + encode
        r.ToBuffer(srgb, out_enc.addr);
        r.ToBuffer(srgb2, out_raw.addr);
        r.ToBuffer(lin2, out_dec.addr);
        r.ToBuffer(big, out_big.addr);
        e.Submit({r.End()});
        e.Finish();
        int bad_enc = 0, bad_dec = 0, bad_alpha = 0, bad_big = 0;
        for (int i = 0; i < W * H * 4; ++i) {
            const bool alpha = (i % 4) == 3;
            const int want = alpha ? in.ptr[i] : static_cast<int>(std::lround(encode(in.ptr[i] / 255.0) * 255.0));
            if (std::abs(out_enc.ptr[i] - want) > 1) ++bad_enc;
            if (alpha && out_dec.ptr[i] != in.ptr[i]) ++bad_alpha;
            if (!alpha && std::abs(out_dec.ptr[i] - static_cast<int>(std::lround(decode(out_enc.ptr[i] / 255.0) * 255.0))) > 1) ++bad_dec;
        }
        for (int y = 0; y < 2 * H; ++y)
            for (int x = 0; x < 2 * W; ++x)
                for (int c = 0; c < 4; ++c) {
                    const int want = out_enc.ptr[((y / 2) * W + x / 2) * 4 + c];
                    if (std::abs(out_big.ptr[(y * 2 * W + x) * 4 + c] - want) > 1) ++bad_big;
                }
        CHECK_EQ(bad_enc, 0);
        CHECK_EQ(bad_dec, 0);
        CHECK_EQ(bad_alpha, 0);
        CHECK_EQ(bad_big, 0);
        CHECK(std::memcmp(out_raw.ptr, out_enc.ptr, W * H * 4) == 0);
    }
    // array layers + mip levels through views and regions (CopyBufferToTexture / TextureToBuffer)
    {
        Tex t = e.MakeTexture({TextureTarget::_2D_ARRAY, Format::RGBA8, 16, 16, 4, 3});
        auto in = e.HostAlloc(16 * 16 * 4 * 2), out = e.HostAlloc(16 * 16 * 4 * 2);
        for (int i = 0; i < 16 * 16 * 4 * 2; ++i) in.ptr[i] = static_cast<u8>(i % 251);
        Rec r(e);
        // layers 1..2 of level 0
        const u64 reg = PutRegion(e, 0, 0, 1, 16, 16, 2);
        r.FromBuffer(in.addr, t, 0, reg);
        r.ToBuffer(t, out.addr, 0, reg);
        e.Submit({r.End()});
        e.Finish();
        CHECK(std::memcmp(in.ptr, out.ptr, 16 * 16 * 4 * 2) == 0);

        // mip level 2 (4x4) through a view
        const u64 v = MakeView(e, 2, 1, 0, 0);
        auto in2 = e.HostAlloc(4 * 4 * 4 * 4), out2 = e.HostAlloc(4 * 4 * 4 * 4);
        for (int i = 0; i < 4 * 4 * 4 * 4; ++i) in2.ptr[i] = static_cast<u8>(255 - i);
        Rec r2(e);
        const u64 reg2 = PutRegion(e, 0, 0, 0, 4, 4, 4);
        r2.FromBuffer(in2.addr, t, v, reg2);
        r2.ToBuffer(t, out2.addr, v, reg2);
        e.Submit({r2.End()});
        e.Finish();
        CHECK(std::memcmp(in2.ptr, out2.ptr, 4 * 4 * 4 * 4) == 0);
    }
    // compressed: BC1 block roundtrip, exact bytes
    {
        Tex t = e.MakeTexture({TextureTarget::_2D, Format::RGBA_DXT1, 16, 16, 1, 1});
        auto in = e.HostAlloc(16 * 8), out = e.HostAlloc(16 * 8);
        for (int i = 0; i < 16 * 8; ++i) in.ptr[i] = static_cast<u8>(i * 3 + 1);
        Rec r(e);
        r.FromBuffer(in.addr, t);
        r.ToBuffer(t, out.addr);
        e.Submit({r.End()});
        e.Finish();
        CHECK(std::memcmp(in.ptr, out.ptr, 16 * 8) == 0);
    }
    // CPU texel access: WriteTexels / ReadTexels on 2D, 3D
    {
        Tex t = e.MakeTexture({TextureTarget::_3D, Format::RGBA8, 8, 8, 4, 1});
        std::vector<u8> in(8 * 8 * 4 * 4), out(8 * 8 * 4 * 4, 0);
        for (size_t i = 0; i < in.size(); ++i) in[i] = static_cast<u8>(i * 13 + 5);
        const u64 gin = e.arena.Alloc(in.size()), gout = e.arena.Alloc(out.size());
        std::memcpy(e.arena.HostPtr(gin, in.size()), in.data(), in.size());
        A::nvnTextureWriteTexels(t.obj, 0, 0, gin);
        A::nvnTextureReadTexels(t.obj, 0, 0, gout);
        CHECK(std::memcmp(e.arena.HostPtr(gout, out.size()), in.data(), in.size()) == 0);
        // strided read of a sub-region
        const u64 gout2 = e.arena.Alloc(2 * 3 * 64);
        A::nvnTextureReadTexelsStrided(t.obj, 0, PutRegion(e, 2, 1, 1, 3, 2, 2), gout2, 64, 64 * 3);
        bool ok = true;
        for (int z = 0; z < 2; ++z)
            for (int y = 0; y < 2; ++y)
                for (int x = 0; x < 3; ++x)
                    ok &= std::memcmp(e.arena.HostPtr(gout2, 2 * 3 * 64) + z * 192 + y * 64 + x * 4,
                                      in.data() + ((z + 1) * 64 + (y + 1) * 8 + (x + 2)) * 4, 4) == 0;
        CHECK(ok);
    }
    e.Shutdown();
}

// =====================================================================================================
// fences, syncs, events, nested lists, threads
// =====================================================================================================
GPU_TEST(ExecutorSync) {
    ExecutorValidationGuard validation_guard_;
    Env e;
    CHECK(e.Init(BaseConfig()));
    if (!e.ready) return;
    using Nvn::SyncWaitResult;
    // a recorded FenceSync + SignalEvent chain
    const u64 eb = e.arena.Alloc(Nvn::kEventBuilderSize);
    A::nvnEventBuilderSetDefaults(eb);
    A::nvnEventBuilderSetStorage(eb, e.host.obj, 4096);
    const u64 ev = e.arena.Alloc(Nvn::kEventSize, 16);
    CHECK(A::nvnEventInitialize(ev, eb));
    const u64 sync = e.NewSync();
    Tex t = e.MakeTexture({TextureTarget::_2D, Format::RGBA8, 256, 256, 1, 1});
    Rec r(e);
    r.SetRT(t);
    for (int i = 0; i < 20; ++i) r.Clear(i / 20.f, 0, 0, 1);
    A::nvnCommandBufferSignalEvent(r.cb, ev, static_cast<u32>(Nvn::EventSignalMode::WRITE), 0, 0, 7);
    A::nvnCommandBufferFenceSync(r.cb, sync, static_cast<u32>(Nvn::SyncCondition::ALL_GPU_COMMANDS_COMPLETE), 0);
    e.Submit({r.End()});
    CHECK_EQ(A::nvnSyncWait(sync, 5'000'000'000ull) != static_cast<u32>(SyncWaitResult::TIMEOUT_EXPIRED), 1);
    // the event is applied by the host worker right after the GPU finished the batch
    for (int i = 0; i < 200 && A::nvnEventGetValue(ev) != 7; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    CHECK_EQ(A::nvnEventGetValue(ev), 7u);
    CHECK_EQ(A::nvnSyncWait(sync, 0), static_cast<u32>(SyncWaitResult::ALREADY_SIGNALED));

    // a sync that was never fenced is signalled (the real driver answers ALREADY_SIGNALED at once), also for nvnQueueWaitSync
    const u64 unfenced = e.NewSync();
    const auto t0 = std::chrono::steady_clock::now();
    CHECK_EQ(A::nvnSyncWait(unfenced, 1'000'000'000ull), static_cast<u32>(SyncWaitResult::ALREADY_SIGNALED));
    CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(500));
    CHECK(A::nvnQueueWaitSync(e.queue, unfenced));

    // WaitEvent blocks the submitting thread (host cut) until the event reaches the value; other work keeps flowing
    auto buf = e.HostAlloc(256);
    std::memset(buf.ptr, 0, 256);
    A::nvnEventSignal(ev, static_cast<u32>(Nvn::EventSignalMode::WRITE), 0);
    Rec w(e);
    A::nvnCommandBufferWaitEvent(w.cb, ev, static_cast<u32>(Nvn::EventWaitMode::EQUAL), 42);
    A::nvnCommandBufferClearBuffer(w.cb, buf.addr, 256, 0x11223344);
    const u64 wh = w.End();
    std::atomic<bool> submitted{false};
    std::thread th([&] {
        e.Submit({wh});
        submitted = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    CHECK(!submitted.load());
    // other threads can still submit while that thread waits (the submit lock is dropped during the wait)
    Rec other(e);
    other.SetRT(t);
    other.Clear(0, 1, 0, 1);
    e.Submit({other.End()});
    CHECK(e.FenceWait());
    CHECK(!submitted.load());
    CHECK_EQ(*reinterpret_cast<std::uint32_t*>(buf.ptr), 0u);
    A::nvnEventSignal(ev, static_cast<u32>(Nvn::EventSignalMode::WRITE), 42);
    th.join();
    e.Finish();
    CHECK(submitted.load());
    CHECK_EQ(*reinterpret_cast<std::uint32_t*>(buf.ptr), 0x11223344u);

    // nested command lists (CallCommands): inner list is replayed inside the outer one
    Rec inner(e);
    A::nvnCommandBufferClearBuffer(inner.cb, buf.addr, 256, 0xAAAAAAAA);
    const u64 ih = inner.End();
    Rec outer(e);
    A::nvnCommandBufferClearBuffer(outer.cb, buf.addr, 256, 0x55555555);
    A::nvnCommandBufferCallCommands(outer.cb, 1, PutPtrs(e, {ih}));
    e.Submit({outer.End()});
    e.Finish();
    CHECK_EQ(*reinterpret_cast<std::uint32_t*>(buf.ptr), 0xAAAAAAAAu);

    // queue-level WaitSync / FenceSync API
    A::nvnQueueFenceSync(e.queue, sync, 0, 0);
    CHECK(A::nvnQueueWaitSync(e.queue, sync));
    e.Shutdown();
}

GPU_TEST(ExecutorThreads) {
    ExecutorValidationGuard validation_guard_;
    Env e;
    CHECK(e.Init(BaseConfig()));
    if (!e.ready) return;
    constexpr int kThreads = 8, kIters = 40;
    struct Slot {
        Env::HostRange out;
        Tex tex;
        u64 cb;
    };
    std::vector<Slot> slots(kThreads);
    for (int i = 0; i < kThreads; ++i) {
        slots[i].tex = e.MakeTexture({TextureTarget::_2D, Format::RGBA8, 64, 64, 1, 1});
        slots[i].out = e.HostAlloc(64 * 64 * 4);
        slots[i].cb = e.NewCmdBuf();
    }
    std::atomic<int> errors{0};
    std::vector<std::thread> threads;
    for (int i = 0; i < kThreads; ++i) {
        threads.emplace_back([&, i] {
            for (int it = 0; it < kIters; ++it) {
                const u8 base = static_cast<u8>(i * 30 + it);
                // arena allocation is locked inside Alloc: safe
                const u64 colors = PutPtrs(e, {slots[i].tex.obj});
                const u64 c = PutFloats(e, {base / 255.f, (255 - base) / 255.f, 0.f, 1.f});
                A::nvnCommandBufferBeginRecording(slots[i].cb);
                A::nvnCommandBufferSetRenderTargets(slots[i].cb, 1, colors, 0, 0, 0);
                A::nvnCommandBufferClearColor(slots[i].cb, 0, c, 0xF);
                A::nvnCommandBufferCopyTextureToBuffer(slots[i].cb, slots[i].tex.obj, 0, 0, slots[i].out.addr, 0);
                const u64 h = A::nvnCommandBufferEndRecording(slots[i].cb);
                const u64 arr = PutPtrs(e, {h});
                A::nvnQueueSubmitCommands(e.queue, 1, arr);
                // wait for this submission, then verify (per-thread data, so no cross-talk possible except via bugs)
                const u64 s = e.NewSync();
                A::nvnQueueFenceSync(e.queue, s, 0, 0);
                A::nvnSyncWait(s, 5'000'000'000ull);
                A::nvnSyncFinalize(s);
                const u8* p = slots[i].out.ptr;
                if (p[0] != base || p[1] != static_cast<u8>(255 - base) || p[2] != 0 || p[3] != 255) {
                    ++errors;
                }
            }
        });
    }
    for (auto& t : threads) t.join();
    e.Finish();
    CHECK_EQ(errors.load(), 0);
    e.Shutdown();
}

// =====================================================================================================
// mirrored pool strategy (device-local buffer + staging re-upload) and import vs mirror
// =====================================================================================================
GPU_TEST(ExecutorMirror) {
    ExecutorValidationGuard validation_guard_;
    Env e;
    NvnVk::ContextCreateInfo cfg = BaseConfig();
    cfg.host_pool_strategy = NvnVk::HostPoolStrategy::Mirror;
    CHECK(e.Init(cfg));
    if (!e.ready) return;
    auto a = e.HostAlloc(8192), b = e.HostAlloc(8192);
    for (int round = 0; round < 3; ++round) {
        for (int i = 0; i < 8192; ++i) a.ptr[i] = static_cast<u8>(i * 5 + round * 17); // CPU writes, no explicit flush
        std::memset(b.ptr, 0, 8192);
        Rec r(e);
        A::nvnCommandBufferCopyBufferToBuffer(r.cb, a.addr, b.addr, 8192, 0);
        e.Submit({r.End()});
        e.Finish();
        A::nvnMemoryPoolInvalidateMappedRange(e.host.obj, 0, e.host.size);
        CHECK(std::memcmp(a.ptr, b.ptr, 8192) == 0);
    }
    // a GPU-written texture readback lands in guest memory as well
    Tex t = e.MakeTexture({TextureTarget::_2D, Format::RGBA8, 16, 16, 1, 1});
    auto out = e.HostAlloc(16 * 16 * 4);
    Rec r(e);
    r.SetRT(t);
    r.Clear(1, 1, 0, 1);
    r.ToBuffer(t, out.addr);
    e.Submit({r.End()});
    e.Finish();
    A::nvnMemoryPoolInvalidateMappedRange(e.host.obj, 0, e.host.size);
    CHECK_EQ(out.ptr[0], 255);
    CHECK_EQ(out.ptr[2], 0);
    e.Shutdown();
}

// =====================================================================================================
// loud failures and API-level behaviour for the not-yet-implemented parts
// =====================================================================================================
GPU_TEST(ExecutorNotImplemented) {
    ExecutorValidationGuard validation_guard_;
    Env e;
    CHECK(e.Init(BaseConfig()));
    if (!e.ready) return;
    // the loud-failing default back ends: another test of this process (random order) may have left the real ones installed
    // (ExecutorNvRmSurfaceInterop uses UseDefaultBackends, and the Runtime keeps its back end pointers across contexts)
    NvnVk::SetProgramBackend(nullptr);
    NvnVk::SetTextureBacking(nullptr);
    const NvnVk::u64 before = NvnVk::NotImplementedCount();
    Rec r(e);
    // draws / dispatch / transform feedback are implemented (draw path, nvn_vk_xfb.cpp); DrawTexture still fails loudly
    A::nvnCommandBufferBeginTransformFeedback(r.cb, 0);
    A::nvnCommandBufferDrawTexture(r.cb, 0, 0, 0);
    CHECK_EQ(NvnVk::NotImplementedCount(), before + 1);
    const u64 prog = e.arena.Alloc(Nvn::kProgramSize, 16);
    CHECK(A::nvnProgramInitialize(prog, e.device));
    NvnVk::u64 b2 = NvnVk::NotImplementedCount();
    const u64 shader_data = e.arena.Alloc(16, 16); // NVNshaderData {code address, control}
    CHECK(!A::nvnProgramSetShaders(prog, 1, shader_data));
    CHECK_EQ(NvnVk::NotImplementedCount(), b2 + 1);
    // block-linear texel upload/download is behind the TextureBacking interface (default: loud failure)
    {
        Tex ft = e.MakeTexture({TextureTarget::_2D, Format::RGBA8, 16, 16, 1, 1});
        b2 = NvnVk::NotImplementedCount();
        A::nvnTextureFlushTexels(ft.obj, 0, 0);
        A::nvnTextureInvalidateTexels(ft.obj, 0, 0);
        CHECK_EQ(NvnVk::NotImplementedCount(), b2 + 2);
    }
    // virtual memory pools fail at init
    b2 = NvnVk::NotImplementedCount();
    Pool vp = e.MakePool(1 << 20, static_cast<u32>(Nvn::MemoryPoolFlags::VIRTUAL) | static_cast<u32>(Nvn::MemoryPoolFlags::GPU_CACHED));
    CHECK(vp.obj == 0);
    CHECK_EQ(NvnVk::NotImplementedCount(), b2 + 1);
    // partial channel mask clears
    Tex t = e.MakeTexture({TextureTarget::_2D, Format::RGBA8, 16, 16, 1, 1});
    Rec r2(e);
    r2.SetRT(t);
    b2 = NvnVk::NotImplementedCount();
    r2.Clear(1, 1, 1, 1, 0, 0x3);
    e.Submit({r2.End()});
    e.Finish();
    CHECK_EQ(NvnVk::NotImplementedCount(), b2 + 1);
    e.Shutdown();
}

// =====================================================================================================
// vendor interop (NVX): a texture handed to the guest's media engines as an NvRmSurface
// =====================================================================================================
GPU_TEST(ExecutorNvRmSurfaceInterop) {
    ExecutorValidationGuard validation_guard_;
    struct Calls {
        std::vector<std::pair<NvnVk::u64, NvnVk::u64>> created;
        std::vector<NvnVk::u32> freed;
    } calls;
    NvnVk::ContextCreateInfo cfg = BaseConfig();
    cfg.create_nvrm_mem_handle = [&calls](NvnVk::u64 address, NvnVk::u64 size) {
        calls.created.emplace_back(address, size);
        return NvnVk::u32{0x40};
    };
    cfg.free_nvrm_mem_handle = [&calls](NvnVk::u32 handle) { calls.freed.push_back(handle); };
    NvnVk::UseDefaultBackends(true); // the real texture backing: pool memory -> image
    Env e;
    CHECK(e.Init(cfg));
    if (!e.ready) {
        NvnVk::UseDefaultBackends(false);
        return;
    }
    const u32 flags = static_cast<u32>(Nvn::MemoryPoolFlags::CPU_UNCACHED) | static_cast<u32>(Nvn::MemoryPoolFlags::GPU_CACHED);
    Pool media = e.MakePool(4ull << 20, flags);
    CHECK(media.obj != 0);
    const int W = 96, H = 54;
    const u32 kVideoDecode = 0x2; // NVN_TEXTURE_FLAGS_VIDEO_DECODE
    Tex t = e.MakeTexture({TextureTarget::_2D, Format::RGBA8, W, H, 1, 1, 0, kVideoDecode}, &media);
    CHECK(t.ok);

    // The texture was cleared by the GPU first (GPU-authoritative) ...
    {
        Rec r(e);
        A::nvnCommandBufferClearTexture(r.cb, t.obj, 0, 0, PutFloats(e, {0, 0, 1, 1}), 0xF);
        e.Submit({r.End()});
        e.Finish();
    }
    // ... then a media library asks for its surface.
    const u64 surf = e.arena.Alloc(0x58 + 16, 16);
    std::memset(e.arena.HostPtr(surf, 0x58 + 16), 0xEE, 0x58 + 16);
    A::nvnTextureGetNvRmSurfaceNVX(t.obj, 0, surf);
    const u8* s = e.arena.HostPtr(surf, 0x58 + 16);
    auto u32at = [&](int off) {
        std::uint32_t v;
        std::memcpy(&v, s + off, 4);
        return v;
    };
    auto u64at = [&](int off) {
        std::uint64_t v;
        std::memcpy(&v, s + off, 8);
        return v;
    };
    CHECK_EQ(u32at(0x00), static_cast<std::uint32_t>(W));
    CHECK_EQ(u32at(0x04), static_cast<std::uint32_t>(H));
    CHECK_EQ(u64at(0x08), 0x0000000200A62120ull); // RGBA8
    CHECK_EQ(u32at(0x10), 3u);                      // block linear
    CHECK_EQ(u32at(0x14), 384u);                    // 96 * 4 bytes, whole GOB widths
    CHECK_EQ(u32at(0x18), 0x40u);                   // the host's handle
    CHECK_EQ(u32at(0x1c), static_cast<std::uint32_t>(t.offset));
    CHECK_EQ(u32at(0x20), 0xfeu);
    CHECK_EQ(u32at(0x24), 1u);                      // video decode: tiles of 2 GOBs
    CHECK_EQ(u64at(0x38), 384ull * 64);             // 54 rows -> 64 (whole 16-row tiles)
    CHECK_EQ(u64at(0x28), 0ull);
    CHECK_EQ(u64at(0x50), 0ull);
    CHECK_EQ(s[0x58], 0xEE); // nothing past the structure
    CHECK_EQ(calls.created.size(), 1u);
    if (!calls.created.empty()) {
        CHECK_EQ(calls.created[0].first, media.storage);
        CHECK_EQ(calls.created[0].second, media.size);
    }

    // An engine writes a frame (block linear, the surface's geometry) into the pool memory and the host reports it: the next
    // read of the texture sees the frame, not the earlier GPU clear.
    NvnVk::TextureLayout::TextureParams lp;
    lp.format = static_cast<u32>(Format::RGBA8);
    lp.flags = kVideoDecode;
    lp.width = W;
    lp.height = H;
    const auto layout = NvnVk::TextureLayout::ComputeLayout(lp);
    const auto& lv = layout.level[0];
    const NvnVk::Tex::BlockLinearSurface bl{lv.width_blocks, lv.height_blocks, 1, 4, lv.tile_h_log2, lv.tile_d_log2};
    std::vector<u8> frame(bl.LinearBytes());
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            for (int c = 0; c < 4; ++c) frame[(y * W + x) * 4 + c] = static_cast<u8>(x * 5 + y * 3 + c * 61);
    NvnVk::Tex::CpuSwizzle(bl, e.arena.HostPtr(media.storage + t.offset, lv.size), frame.data(),
                           NvnVk::Tex::LinearLayout::Tight(bl));
    NvnVk::Tex::GuestWriteRegistry::Instance().OnHostWrite(media.storage + t.offset, lv.size);
    auto dst = e.HostAlloc(W * H * 4);
    {
        Rec r(e);
        r.ToBuffer(t, dst.addr);
        e.Submit({r.End()});
        e.Finish();
    }
    CHECK(std::memcmp(dst.ptr, frame.data(), frame.size()) == 0);

    // A second request reuses the pool's handle; finalizing the pool releases it.
    A::nvnTextureGetNvRmSurfaceNVX(t.obj, 0, surf);
    CHECK_EQ(calls.created.size(), 1u);
    e.DestroyTexture(t);
    A::nvnMemoryPoolFinalize(media.obj);
    CHECK_EQ(calls.freed.size(), 1u);
    if (!calls.freed.empty()) CHECK_EQ(calls.freed[0], 0x40u);

    // The NvRmSync interop is catalogued but not supported: both calls fail (FALSE) and count as not implemented.
    const u64 sync = e.NewSync();
    const NvnVk::u64 b = NvnVk::NotImplementedCount();
    CHECK(!A::nvnSyncGetNvRmSyncNVX(sync, e.arena.Alloc(64, 16)));
    CHECK(!A::nvnSyncInitializeFromNvRmSyncNVX(sync, e.device, e.arena.Alloc(64, 16)));
    CHECK_EQ(NvnVk::NotImplementedCount(), b + 2);
    e.Shutdown();
    NvnVk::UseDefaultBackends(false);
}

// nvnSyncWait from a guest thread whose host can sleep it in its kernel (Host::DeferGuestRetry): a wait that does not end within the
// host-side slice asks for a sleep + repeated call instead of holding the calling thread; the repeated call finds the fence.
GPU_TEST(ExecutorSyncGuestRetry) {
    ExecutorValidationGuard validation_guard_;
    std::vector<NvnVk::u64> retries;
    NvnVk::u32 thread_id = 42;
    NvnVk::ContextCreateInfo cfg = BaseConfig();
    cfg.defer_guest_retry = [&retries](NvnVk::u64 ns) {
        retries.push_back(ns);
        return true;
    };
    cfg.guest_thread_id = [&thread_id] { return thread_id; };
    Env e;
    CHECK(e.Init(cfg));
    if (!e.ready) return;
    using Nvn::SyncWaitResult;
    const auto R = [](SyncWaitResult r) { return static_cast<u32>(r); };
    const u64 sync = e.NewSync();
    const std::shared_ptr<NvnVk::Sync> s = NvnVk::Runtime::Get().syncs.Find(sync);
    CHECK(s != nullptr);
    if (!s) return;

    // a fence queued behind the replay thread and not applied yet: the forever wait returns after the slice with a retry request
    s->NotePendingFence();
    const auto t0 = std::chrono::steady_clock::now();
    CHECK_EQ(A::nvnSyncWait(sync, ~0ull), R(SyncWaitResult::TIMEOUT_EXPIRED));
    CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(100));
    CHECK_EQ(retries.size(), 1u);
    if (!retries.empty()) CHECK_EQ(retries[0], 500'000u);
    // timeout 0 polls: no sleep, no retry, also in the middle of a series
    CHECK_EQ(A::nvnSyncWait(sync, 0), R(SyncWaitResult::TIMEOUT_EXPIRED));
    CHECK_EQ(retries.size(), 1u);
    // the fence lands (nothing outstanding on the GPU): the repeated call reports the wait as satisfied, and the series ends
    s->FenceQueued(NvnVk::GetContext()->LastSubmittedValue());
    CHECK_EQ(A::nvnSyncWait(sync, ~0ull), R(SyncWaitResult::CONDITION_SATISFIED));
    CHECK_EQ(A::nvnSyncWait(sync, ~0ull), R(SyncWaitResult::ALREADY_SIGNALED));
    CHECK_EQ(retries.size(), 1u);

    // a finite timeout is kept across the repeated calls: 3 ms of retries end in TIMEOUT_EXPIRED although each call passes 3 ms again
    const u64 pending = e.NewSync();
    const std::shared_ptr<NvnVk::Sync> p = NvnVk::Runtime::Get().syncs.Find(pending);
    p->NotePendingFence();
    retries.clear();
    const auto t1 = std::chrono::steady_clock::now();
    u32 r = 0;
    for (int i = 0; i < 1000; ++i) {
        const std::size_t before = retries.size();
        r = A::nvnSyncWait(pending, 3'000'000);
        if (retries.size() == before) break;
        std::this_thread::sleep_for(std::chrono::nanoseconds(retries.back())); // the guest's kernel sleep
    }
    const auto spent = std::chrono::steady_clock::now() - t1;
    CHECK_EQ(r, R(SyncWaitResult::TIMEOUT_EXPIRED));
    CHECK(retries.size() >= 2u);
    CHECK(spent >= std::chrono::milliseconds(3));
    CHECK(spent < std::chrono::milliseconds(100));

    // the sync is finalized while its waiter sleeps (another guest thread): the repeated call fails cleanly, and a later wait of the
    // same thread on a new sync at that address does not inherit anything harmful (a never-fenced sync is signalled)
    retries.clear();
    CHECK_EQ(A::nvnSyncWait(pending, ~0ull), R(SyncWaitResult::TIMEOUT_EXPIRED));
    CHECK_EQ(retries.size(), 1u);
    A::nvnSyncFinalize(pending);
    CHECK_EQ(A::nvnSyncWait(pending, ~0ull), R(SyncWaitResult::FAILED));
    CHECK(A::nvnSyncInitialize(pending, e.device));
    const u32 again = A::nvnSyncWait(pending, ~0ull);
    CHECK(again == R(SyncWaitResult::ALREADY_SIGNALED) || again == R(SyncWaitResult::CONDITION_SATISFIED));
    CHECK_EQ(retries.size(), 1u);

    // without a guest thread id the library cannot recognise a repeated call: it waits on the calling thread
    thread_id = 0;
    const u64 q = e.NewSync();
    NvnVk::Runtime::Get().syncs.Find(q)->NotePendingFence();
    CHECK_EQ(A::nvnSyncWait(q, 2'000'000), R(SyncWaitResult::TIMEOUT_EXPIRED));
    CHECK_EQ(retries.size(), 1u);

    // a real GPU fence (submitted work) through the same path
    thread_id = 43;
    const u64 g = e.NewSync();
    A::nvnQueueFenceSync(e.queue, g, static_cast<u32>(Nvn::SyncCondition::ALL_GPU_COMMANDS_COMPLETE), 0);
    for (int i = 0; i < 1000; ++i) {
        const std::size_t before = retries.size();
        r = A::nvnSyncWait(g, ~0ull);
        if (retries.size() == before) break;
        std::this_thread::sleep_for(std::chrono::nanoseconds(retries.back()));
    }
    CHECK(r == R(SyncWaitResult::ALREADY_SIGNALED) || r == R(SyncWaitResult::CONDITION_SATISFIED));
    A::nvnSyncFinalize(sync);
    A::nvnSyncFinalize(q);
    A::nvnSyncFinalize(g);
    A::nvnSyncFinalize(pending);
    e.Shutdown();
}


// =====================================================================================================
// the backend never touches the body of an NVN builder/state/view/object struct (the game's NVN structs are
// smaller than the reconstructed headers: a texture view is 0x10 bytes, not 0x28); canary mode detects guest writes
// =====================================================================================================
GPU_TEST(ExecutorGuestStructs) {
    ExecutorValidationGuard validation_guard_;
    Env e;
    CHECK(e.Init(BaseConfig()));
    if (!e.ready) return;
    namespace C = NvnVk::Canary;
    C::SetEnabledForTesting(false); // first prove the handlers leave the bodies alone without the canary

    auto fill = [&](u64 addr, std::size_t len) { std::memset(e.arena.HostPtr(addr, len), 0xEE, len); };
    auto untouched = [&](u64 addr, std::size_t len) {
        const std::uint8_t* p = e.arena.HostPtr(addr, len);
        for (std::size_t i = 0; i < len; ++i) {
            if (p[i] != 0xEE) return false;
        }
        return true;
    };
    // value structs at a REAL (small) size, with 0xEE guard bytes around them: any write outside/inside is seen
    struct Slot {
        u64 base;
        u64 obj;
        std::size_t size;
    };
    auto slot = [&](std::size_t size) {
        const u64 base = e.arena.Alloc(size + 0x80, 16);
        fill(base, size + 0x80);
        return Slot{base, base + 0x40, size};
    };
    Slot view = slot(0x10), tb = slot(0x68), sb = slot(0x30), bb = slot(0x28), pb = slot(0x40), qb = slot(0x3c),
         wb = slot(0x30), eb = slot(0x10), db = slot(0x18), blend = slot(8), color = slot(4), ds = slot(8),
         ms = slot(0x18), poly = slot(4), cm = slot(4), va = slot(4), vs = slot(8);
    A::nvnTextureViewSetDefaults(view.obj);
    A::nvnTextureViewSetLevels(view.obj, 1, 3);
    A::nvnTextureViewSetLayers(view.obj, 0, 6);
    A::nvnTextureViewSetFormat(view.obj, static_cast<u32>(Format::RGBA8));
    A::nvnTextureViewSetTarget(view.obj, static_cast<u32>(TextureTarget::_2D));
    A::nvnTextureViewSetSwizzle(view.obj, 5, 4, 3, 2);
    A::nvnTextureViewSetDepthStencilMode(view.obj, 1);
    const u64 out = e.arena.Alloc(64);
    CHECK(A::nvnTextureViewGetLevels(view.obj, out, out + 4));
    CHECK_EQ(*e.arena.As<int>(out), 1);
    CHECK_EQ(*e.arena.As<int>(out + 4), 3);
    A::nvnTextureBuilderSetDevice(tb.obj, e.device);
    A::nvnTextureBuilderSetDefaults(tb.obj);
    A::nvnTextureBuilderSetSize2D(tb.obj, 64, 32);
    A::nvnTextureBuilderSetFormat(tb.obj, static_cast<u32>(Format::RGBA8));
    A::nvnTextureBuilderSetFlags(tb.obj, 8);
    A::nvnTextureBuilderSetLevels(tb.obj, 3);
    CHECK_EQ(A::nvnTextureBuilderGetDevice(tb.obj), e.device); // SetDevice survives SetDefaults
    CHECK_EQ(A::nvnTextureBuilderGetWidth(tb.obj), 64);
    CHECK(A::nvnTextureBuilderGetStorageSize(tb.obj) != 0);
    A::nvnSamplerBuilderSetDefaults(sb.obj);
    A::nvnSamplerBuilderSetMinMagFilter(sb.obj, 1, 1);
    A::nvnSamplerBuilderSetLodClamp(sb.obj, 0.0f, 5.0f);
    A::nvnBufferBuilderSetDefaults(bb.obj);
    A::nvnBufferBuilderSetStorage(bb.obj, e.host.obj, 0, 256);
    A::nvnMemoryPoolBuilderSetDefaults(pb.obj);
    A::nvnMemoryPoolBuilderSetFlags(pb.obj, 3);
    A::nvnQueueBuilderSetDefaults(qb.obj);
    A::nvnQueueBuilderSetCommandMemorySize(qb.obj, 0x100000);
    A::nvnQueueBuilderSetComputeMemorySize(qb.obj, 0x40000);
    A::nvnQueueBuilderSetControlMemorySize(qb.obj, 0x80000);
    CHECK_EQ(A::nvnQueueBuilderGetQueueMemorySize(qb.obj), 0x1ca000u); // the real driver's value for the game's queue
    A::nvnWindowBuilderSetDefaults(wb.obj);
    A::nvnWindowBuilderSetPresentInterval(wb.obj, 2);
    A::nvnEventBuilderSetDefaults(eb.obj);
    A::nvnDeviceBuilderSetDefaults(db.obj);
    A::nvnDeviceBuilderSetFlags(db.obj, 0);
    A::nvnBlendStateSetDefaults(blend.obj);
    A::nvnBlendStateSetBlendFunc(blend.obj, 1, 1, 1, 1);
    A::nvnColorStateSetDefaults(color.obj);
    A::nvnColorStateSetBlendEnable(color.obj, 0, 1);
    A::nvnDepthStencilStateSetDefaults(ds.obj);
    A::nvnDepthStencilStateSetDepthTestEnable(ds.obj, 1);
    A::nvnMultisampleStateSetDefaults(ms.obj);
    A::nvnMultisampleStateSetSamples(ms.obj, 4);
    A::nvnPolygonStateSetDefaults(poly.obj);
    A::nvnPolygonStateSetCullFace(poly.obj, 2);
    A::nvnChannelMaskStateSetDefaults(cm.obj);
    A::nvnChannelMaskStateSetChannelMask(cm.obj, 0, 1, 0, 1, 0);
    A::nvnVertexAttribStateSetDefaults(va.obj);
    A::nvnVertexAttribStateSetFormat(va.obj, 1, 4);
    A::nvnVertexStreamStateSetDefaults(vs.obj);
    A::nvnVertexStreamStateSetStride(vs.obj, 16);
    for (const Slot* s : {&view, &tb, &sb, &bb, &pb, &qb, &wb, &eb, &db, &blend, &color, &ds, &ms, &poly, &cm, &va, &vs}) {
        CHECK(untouched(s->base, s->size + 0x80));
    }
    // runtime objects initialised from those builders: bodies untouched as well (texture 0x80, sampler 0x40, buffer 0x30)
    Slot tex = slot(0x80), buf = slot(0x30), smp = slot(0x40), pool = slot(0x100), sync = slot(0x38);
    const Pool p = e.MakePool(1 << 20, 3);
    A::nvnBufferBuilderSetStorage(bb.obj, p.obj, 0, 256);
    CHECK(A::nvnBufferInitialize(buf.obj, bb.obj));
    A::nvnTextureBuilderSetStorage(tb.obj, e.gpu.obj, 0);
    CHECK(A::nvnTextureInitialize(tex.obj, tb.obj));
    CHECK(A::nvnSamplerInitialize(smp.obj, sb.obj));
    CHECK(A::nvnSyncInitialize(sync.obj, e.device));
    (void)pool;
    CHECK(untouched(buf.base, buf.size + 0x80));
    CHECK(untouched(tex.base, tex.size + 0x80));
    CHECK(untouched(smp.base, smp.size + 0x80));
    CHECK(untouched(sync.base, sync.size + 0x80));
    A::nvnSyncFinalize(sync.obj);
    A::nvnSamplerFinalize(smp.obj);
    A::nvnTextureFinalize(tex.obj);
    A::nvnBufferFinalize(buf.obj);

    // ---- canary mode: guest writes into a body are detected, once per (type, function) ----
    C::SetEnabledForTesting(true);
    const NvnVk::u64 d0 = C::Detections();
    Slot v2 = slot(0x10);
    A::nvnTextureViewSetDefaults(v2.obj); // arms the canary over the view's real extent
    A::nvnTextureViewSetLevels(v2.obj, 0, 1);
    CHECK_EQ(C::Detections(), d0);
    *e.arena.HostPtr(v2.obj + 4, 1) = 0x42; // the "game" pokes a field of the opaque struct
    A::nvnTextureViewSetLayers(v2.obj, 0, 1);
    CHECK_EQ(C::Detections(), d0 + 1);
    A::nvnTextureViewSetLayers(v2.obj, 0, 1); // re-armed after a report: clean again
    CHECK_EQ(C::Detections(), d0 + 1);
    // a struct the game copied (memcpy) has no side-table entry: it is served with defaults and reported, not crashed on
    Slot v3 = slot(0x10);
    std::memcpy(e.arena.HostPtr(v3.obj, 0x10), e.arena.HostPtr(v2.obj, 0x10), 0x10);
    CHECK(!A::nvnTextureViewGetLevels(v3.obj, out, out + 4));
    C::SetEnabledForTesting(false);

    // ---- builder-state body mode: the state lives inside the guest builder, within the real extent; a memcpy carries it ----
    namespace BS = NvnVk::BuilderState;
    BS::SetModeForTesting(BS::Mode::Body);
    Slot tb2 = slot(0x68), qb2 = slot(0x3c), sb2 = slot(0x30), bb2 = slot(0x28), pb2 = slot(0x40), db2 = slot(0x18);
    A::nvnTextureBuilderSetDevice(tb2.obj, e.device);
    A::nvnTextureBuilderSetDefaults(tb2.obj);
    A::nvnTextureBuilderSetSize2D(tb2.obj, 64, 32);
    A::nvnTextureBuilderSetFormat(tb2.obj, static_cast<u32>(Format::RGBA8));
    A::nvnTextureBuilderSetStorage(tb2.obj, e.gpu.obj, 0);
    CHECK_EQ(A::nvnTextureBuilderGetDevice(tb2.obj), e.device); // SetDevice survives SetDefaults in the body too
    A::nvnQueueBuilderSetDefaults(qb2.obj);
    A::nvnQueueBuilderSetCommandMemorySize(qb2.obj, 0x100000);
    A::nvnQueueBuilderSetComputeMemorySize(qb2.obj, 0x40000);
    A::nvnQueueBuilderSetControlMemorySize(qb2.obj, 0x80000);
    CHECK_EQ(A::nvnQueueBuilderGetQueueMemorySize(qb2.obj), 0x1ca000u);
    A::nvnSamplerBuilderSetDefaults(sb2.obj);
    A::nvnSamplerBuilderSetLodClamp(sb2.obj, 0.0f, 5.0f);
    A::nvnBufferBuilderSetDefaults(bb2.obj);
    A::nvnBufferBuilderSetStorage(bb2.obj, p.obj, 0, 256);
    A::nvnMemoryPoolBuilderSetDefaults(pb2.obj);
    A::nvnMemoryPoolBuilderSetFlags(pb2.obj, 3);
    A::nvnDeviceBuilderSetDefaults(db2.obj);
    for (const Slot* s : {&tb2, &qb2, &sb2, &bb2, &pb2, &db2}) {
        CHECK(!untouched(s->obj, s->size));          // the state is in the body ...
        CHECK(untouched(s->base, 0x40));               // ... nothing before it ...
        CHECK(untouched(s->obj + s->size, 0x40));      // ... and nothing past the real extent
    }
    // the game's pattern: copy the configured builder, change the copy, initialise a texture from the copy
    Slot tb3 = slot(0x68);
    std::memcpy(e.arena.HostPtr(tb3.obj, 0x68), e.arena.HostPtr(tb2.obj, 0x68), 0x68);
    A::nvnTextureBuilderSetDevice(tb3.obj, e.device);
    A::nvnTextureBuilderSetWidth(tb3.obj, 128);
    CHECK_EQ(A::nvnTextureBuilderGetFormat(tb3.obj), static_cast<u32>(Format::RGBA8));
    CHECK_EQ(A::nvnTextureBuilderGetHeight(tb3.obj), 32);
    CHECK_EQ(A::nvnTextureBuilderGetWidth(tb2.obj), 64); // the source keeps its own state
    Slot tex3 = slot(0x80);
    CHECK(A::nvnTextureInitialize(tex3.obj, tb3.obj));
    CHECK_EQ(A::nvnTextureGetWidth(tex3.obj), 128);
    CHECK_EQ(A::nvnTextureGetFormat(tex3.obj), static_cast<u32>(Format::RGBA8));
    CHECK(untouched(tex3.base, tex3.size + 0x80)); // object bodies are never written
    A::nvnTextureFinalize(tex3.obj);
    // a body that never went through SetDefaults (zeroed memory) is served with zero values, not crashed on
    Slot tb4 = slot(0x68);
    std::memset(e.arena.HostPtr(tb4.obj, 0x68), 0, 0x68);
    CHECK_EQ(A::nvnTextureBuilderGetFormat(tb4.obj), 0u);
    BS::SetModeForTesting(std::nullopt);
    e.Shutdown();
}

// =====================================================================================================
// format sweep: every NVN format on this device
// =====================================================================================================
GPU_TEST(ExecutorFormats) {
    ExecutorValidationGuard validation_guard_;
    Env e;
    CHECK(e.Init(BaseConfig()));
    if (!e.ready) return;
    int supported = 0, decoded = 0, failed = 0, vertex_only = 0;
    std::string failed_names;
    for (u32 f = 1; f <= static_cast<u32>(Format::BGRA8_SRGB); ++f) {
        const NvnVk::FormatInfo* info = NvnVk::GetFormatInfo(f);
        CHECK(info != nullptr);
        if (!info) continue;
        if (info->flags & NvnVk::FormatFlag::VertexOnly) {
            ++vertex_only;
            continue;
        }
        NvnVk::ResolvedFormat r = NvnVk::ResolveFormat(*NvnVk::GetContext(), f);
        if (!info->IsDepthStencil() && !info->IsCompressed()) {
            // the image the texture is created with must be the one the content backing uploads to (else: content not maintained)
            const NvnVk::Tex::DeviceTexFormat dev = NvnVk::Tex::ResolveDeviceFormat(*NvnVk::GetContext(), f);
            if (dev.supported && r.supported) {
                CHECK_EQ(static_cast<int>(r.image), static_cast<int>(dev.storage_image));
                CHECK_EQ(static_cast<int>(r.view), static_cast<int>(dev.storage_view));
            }
        }
        TexDesc d;
        d.format = static_cast<Format>(f);
        d.width = d.height = 48; // multiple of every ASTC block edge
        Tex t = e.MakeTexture(d);
        if (t.ok) {
            ++supported;
            if (r.needs_decode) ++decoded;
            e.DestroyTexture(t);
        } else {
            ++failed;
            failed_names += std::string(info->name) + " ";
        }
    }
    std::printf("  formats: %d texture formats usable (%d of them via RGBA8 decode fallback), %d failed, %d vertex-only\n",
                supported, decoded, failed, vertex_only);
    if (!failed_names.empty()) std::printf("  failed: %s\n", failed_names.c_str());
    // A2B10G10R10 SNORM/SINT are vertex-only on the GPUs the layer was developed on (no sampled/transfer support); other
    // devices may lack a few more formats: this is a coverage sweep, so only a bound is checked.
    CHECK(failed <= 8);
    e.Shutdown();
}

} // namespace
