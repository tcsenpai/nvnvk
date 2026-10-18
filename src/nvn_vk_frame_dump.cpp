// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_env.h"
#include "nvn_vk_frame_dump.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <set>

#include "nvn_vk_async_writer.h"
#include "nvn_vk_runtime.h"

namespace NvnVk::FrameDump {

namespace {

/// The dump files (PNG per render target: large) go through their own generous writer: the replay/present thread that records
/// them never writes to disk itself. Created on first use, never destroyed.
Io::AsyncWriter& DumpWriter() {
    static Io::AsyncWriter* w = new Io::AsyncWriter("NvnDumpIO", std::size_t{1} << 30);
    return *w;
}

struct Config {
    std::string dir;
    std::string trigger; ///< NVNVK_FRAME_DUMP_TRIGGER: file whose appearance arms a dump of the next frame(s)
    std::set<u64> frames;
    bool enabled{};
};

Config& Cfg() {
    static Config cfg = [] {
        Config c;
        const char* env = ::NvnVk::GetEnv("NVNVK_FRAME_DUMP");
        const char* trig = ::NvnVk::GetEnv("NVNVK_FRAME_DUMP_TRIGGER");
        if (trig && *trig) {
            c.trigger = trig;
        }
        if ((!env || !*env) && c.trigger.empty()) {
            return c;
        }
        std::string text = env && *env ? env : "";
        if (text.empty()) {
            // trigger only: dumps go next to the trigger file
            text = std::filesystem::path(c.trigger).parent_path().string();
            if (text.empty()) text = ".";
        }
        std::size_t pos = text.find(',');
        c.dir = text.substr(0, pos);
        while (pos != std::string::npos) {
            const std::size_t next = text.find(',', pos + 1);
            const std::string tok = text.substr(pos + 1, next == std::string::npos ? std::string::npos : next - pos - 1);
            pos = next;
            if (tok.empty()) continue;
            const std::size_t dash = tok.find('-');
            const u64 a = std::strtoull(tok.c_str(), nullptr, 10);
            const u64 b = dash == std::string::npos ? a : std::strtoull(tok.c_str() + dash + 1, nullptr, 10);
            for (u64 f = a; f <= b && f < a + 100000; ++f) c.frames.insert(f);
        }
        if (c.frames.empty() && c.trigger.empty()) {
            c.frames.insert(180);
        }
        DumpWriter().Submit([dir = c.dir] { std::error_code ec; std::filesystem::create_directories(dir, ec); }, c.dir.size());
        c.enabled = true;
        NVNVK_LOG_INFO("frame dump: directory %s, %zu frame(s), first %llu", c.dir.c_str(), c.frames.size(),
                       static_cast<unsigned long long>(*c.frames.begin()));
        return c;
    }();
    return cfg;
}

std::mutex g_mutex;
std::vector<DrawInfo> g_draws;
u64 g_submits = 0, g_commands = 0;
std::atomic<bool> g_active{false};
std::atomic<bool> g_initialised{false};
u64 g_frame = 0; ///< frame being recorded (presents so far)

void Init() {
    if (g_initialised.exchange(true)) return;
    const Config& c = Cfg();
    g_active.store(c.enabled && c.frames.count(0));
}

// ---- PNG (stored deflate blocks: no zlib dependency) --------------------------------------------------

u32 Crc32(const u8* data, std::size_t n, u32 crc = 0) {
    static u32 table[256];
    static bool init = [] {
        for (u32 i = 0; i < 256; ++i) {
            u32 c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            table[i] = c;
        }
        return true;
    }();
    (void)init;
    crc = ~crc;
    for (std::size_t i = 0; i < n; ++i) crc = table[(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
    return ~crc;
}

void Put32(std::vector<u8>& v, u32 x) {
    v.push_back(static_cast<u8>(x >> 24));
    v.push_back(static_cast<u8>(x >> 16));
    v.push_back(static_cast<u8>(x >> 8));
    v.push_back(static_cast<u8>(x));
}

void Chunk(std::vector<u8>& out, const char* type, const std::vector<u8>& data) {
    Put32(out, static_cast<u32>(data.size()));
    std::vector<u8> td(type, type + 4);
    td.insert(td.end(), data.begin(), data.end());
    out.insert(out.end(), td.begin(), td.end());
    Put32(out, Crc32(td.data(), td.size()));
}

bool WritePng(const std::string& path, const std::vector<u8>& rgba, u32 w, u32 h) {
    std::vector<u8> raw;
    raw.reserve((static_cast<std::size_t>(w) * 4 + 1) * h);
    for (u32 y = 0; y < h; ++y) {
        raw.push_back(0);
        raw.insert(raw.end(), rgba.begin() + static_cast<std::size_t>(y) * w * 4,
                   rgba.begin() + static_cast<std::size_t>(y + 1) * w * 4);
    }
    std::vector<u8> z = {0x78, 0x01};
    u32 a = 1, b = 0;
    for (std::size_t i = 0; i < raw.size(); ++i) {
        a = (a + raw[i]) % 65521;
        b = (b + a) % 65521;
    }
    for (std::size_t off = 0; off < raw.size(); off += 65535) {
        const std::size_t n = std::min<std::size_t>(65535, raw.size() - off);
        z.push_back(off + n >= raw.size() ? 1 : 0);
        z.push_back(static_cast<u8>(n));
        z.push_back(static_cast<u8>(n >> 8));
        z.push_back(static_cast<u8>(~n));
        z.push_back(static_cast<u8>((~n) >> 8));
        z.insert(z.end(), raw.begin() + static_cast<std::ptrdiff_t>(off), raw.begin() + static_cast<std::ptrdiff_t>(off + n));
    }
    Put32(z, (b << 16) | a);
    std::vector<u8> png = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    std::vector<u8> ihdr;
    Put32(ihdr, w);
    Put32(ihdr, h);
    ihdr.push_back(8);
    ihdr.push_back(6);
    ihdr.push_back(0);
    ihdr.push_back(0);
    ihdr.push_back(0);
    Chunk(png, "IHDR", ihdr);
    Chunk(png, "IDAT", z);
    Chunk(png, "IEND", {});
    return Io::WriteFileAsync(DumpWriter(), path, std::string(png.begin(), png.end()));
}

// ---- texel conversion -----------------------------------------------------------------------------------

float HalfToFloat(u16 h) {
    const u32 s = (h >> 15) & 1, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    float v;
    if (e == 0) v = std::ldexp(static_cast<float>(m), -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp(static_cast<float>(m | 0x400), static_cast<int>(e) - 25);
    return s ? -v : v;
}

float Small(u32 bits, u32 mantissa_bits, u32 exp_bits) {
    const u32 e = bits >> mantissa_bits, m = bits & ((1u << mantissa_bits) - 1);
    if (e == 0) return std::ldexp(static_cast<float>(m), -14 - static_cast<int>(mantissa_bits));
    if (e == (1u << exp_bits) - 1) return m ? NAN : INFINITY;
    return std::ldexp(1.0f + static_cast<float>(m) / static_cast<float>(1u << mantissa_bits), static_cast<int>(e) - 15);
}

u8 ToByte(float v) {
    if (!(v > 0.0f)) return 0;
    if (v >= 1.0f) return 255;
    return static_cast<u8>(v * 255.0f + 0.5f);
}

/// Reads level 0 / layer 0 of `tex` and converts to RGBA8. False (with a reason) for formats not handled.
bool Readback(Context& ctx, Texture& tex, bool depth, std::vector<u8>& rgba, u32& w, u32& h, std::string& why) {
    w = tex.width;
    h = tex.height;
    if (tex.samples != VK_SAMPLE_COUNT_1_BIT) {
        why = "multisampled";
        return false;
    }
    const VkFormat fmt = tex.format.image;
    u32 bpp = 4;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    switch (fmt) {
    case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_B8G8R8A8_UNORM: case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
    case VK_FORMAT_R32_SFLOAT: break;
    case VK_FORMAT_R8_UNORM: bpp = 1; break;
    case VK_FORMAT_R8G8_UNORM: bpp = 2; break;
    case VK_FORMAT_R16_SFLOAT: bpp = 2; break;
    case VK_FORMAT_R16G16B16A16_SFLOAT: bpp = 8; break;
    case VK_FORMAT_R32G32B32A32_SFLOAT: bpp = 16; break;
    case VK_FORMAT_D32_SFLOAT: aspect = VK_IMAGE_ASPECT_DEPTH_BIT; break;
    case VK_FORMAT_D24_UNORM_S8_UINT: case VK_FORMAT_X8_D24_UNORM_PACK32: aspect = VK_IMAGE_ASPECT_DEPTH_BIT; break;
    case VK_FORMAT_D32_SFLOAT_S8_UINT: aspect = VK_IMAGE_ASPECT_DEPTH_BIT; break;
    default:
        why = std::string("format ") + tex.format.info->name + " not handled";
        return false;
    }
    (void)depth;
    const u64 bytes = static_cast<u64>(w) * h * (aspect == VK_IMAGE_ASPECT_DEPTH_BIT ? 4 : bpp);
    HostBuffer staging = ctx.CreateHostBuffer(bytes, true);
    if (!staging.buffer) {
        why = "staging buffer";
        return false;
    }
    ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
        const VkImageLayout old = tex.layout;
        FullMemoryBarrier(cmd);
        TransitionTexture(cmd, tex, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        VkBufferImageCopy c{};
        c.imageSubresource = {aspect, 0, 0, 1};
        c.imageExtent = {w, h, 1};
        vkCmdCopyImageToBuffer(cmd, tex.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging.buffer, 1, &c);
        VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
        mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(cmd, &dep);
        if (old != VK_IMAGE_LAYOUT_UNDEFINED) {
            TransitionTexture(cmd, tex, old);
        }
    });
    ctx.InvalidateHostBuffer(staging);
    const u8* src = static_cast<const u8*>(staging.mapped);
    rgba.assign(static_cast<std::size_t>(w) * h * 4, 255);
    const std::size_t n = static_cast<std::size_t>(w) * h;
    for (std::size_t i = 0; i < n; ++i) {
        u8* o = &rgba[i * 4];
        switch (fmt) {
        case VK_FORMAT_R8G8B8A8_UNORM:
            std::memcpy(o, src + i * 4, 4);
            break;
        case VK_FORMAT_B8G8R8A8_UNORM:
            o[0] = src[i * 4 + 2]; o[1] = src[i * 4 + 1]; o[2] = src[i * 4]; o[3] = src[i * 4 + 3];
            break;
        case VK_FORMAT_R8_UNORM: o[0] = o[1] = o[2] = src[i]; break;
        case VK_FORMAT_R8G8_UNORM: o[0] = src[i * 2]; o[1] = src[i * 2 + 1]; o[2] = 0; break;
        case VK_FORMAT_R16_SFLOAT: {
            u16 hv; std::memcpy(&hv, src + i * 2, 2);
            o[0] = o[1] = o[2] = ToByte(HalfToFloat(hv));
            break;
        }
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32: {
            u32 v; std::memcpy(&v, src + i * 4, 4);
            o[0] = ToByte(Small(v & 0x7FF, 6, 5));
            o[1] = ToByte(Small((v >> 11) & 0x7FF, 6, 5));
            o[2] = ToByte(Small((v >> 22) & 0x3FF, 5, 5));
            break;
        }
        case VK_FORMAT_R16G16B16A16_SFLOAT: {
            u16 hv[4]; std::memcpy(hv, src + i * 8, 8);
            for (int k = 0; k < 4; ++k) o[k] = ToByte(HalfToFloat(hv[k]));
            o[3] = 255;
            break;
        }
        case VK_FORMAT_R32G32B32A32_SFLOAT: {
            float fv[4]; std::memcpy(fv, src + i * 16, 16);
            for (int k = 0; k < 3; ++k) o[k] = ToByte(fv[k]);
            break;
        }
        case VK_FORMAT_R32_SFLOAT: case VK_FORMAT_D32_SFLOAT: case VK_FORMAT_D32_SFLOAT_S8_UINT: {
            float fv; std::memcpy(&fv, src + i * 4, 4);
            o[0] = o[1] = o[2] = ToByte(fv);
            break;
        }
        case VK_FORMAT_D24_UNORM_S8_UINT: case VK_FORMAT_X8_D24_UNORM_PACK32: {
            u32 v; std::memcpy(&v, src + i * 4, 4);
            o[0] = o[1] = o[2] = static_cast<u8>((v & 0xFFFFFF) >> 16);
            break;
        }
        default: break;
        }
    }
    ctx.DestroyHostBuffer(staging);
    return true;
}

std::string Esc(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        if (static_cast<unsigned char>(c) < 0x20) continue;
        out += c;
    }
    return out;
}

} // namespace

bool Active() {
    Init();
    return g_active.load(std::memory_order_relaxed);
}

void RecordDraw(DrawInfo&& draw) {
    std::scoped_lock lock{g_mutex};
    g_draws.push_back(std::move(draw));
}

void NoteSubmit(u64 commands) {
    if (!Active()) return;
    std::scoped_lock lock{g_mutex};
    ++g_submits;
    g_commands += commands;
}

void OnPresent(Context& ctx, Texture& presented) {
    Init();
    const Config& cfg = Cfg();
    if (!cfg.enabled) return;
    const u64 frame = g_frame++;
    const bool dump_now = g_active.load();
    std::vector<DrawInfo> draws;
    u64 submits = 0, commands = 0;
    if (dump_now) {
        std::scoped_lock lock{g_mutex};
        draws.swap(g_draws);
        submits = g_submits;
        commands = g_commands;
        g_submits = g_commands = 0;
    }
    // the next frame is recorded if it is on the list, or if the trigger file asks for dumps (its content = number of
    // consecutive frames, default 1; the file is consumed)
    static u64 trigger_left = 0;
    static std::atomic<bool> removal_pending{false}; // the file stays until the writer removed it: do not consume it twice
    if (!cfg.trigger.empty() && trigger_left == 0 && !removal_pending.load()) {
        std::error_code ec;
        if (std::filesystem::exists(cfg.trigger, ec)) {
            u64 n = 0;
            if (std::FILE* f = std::fopen(cfg.trigger.c_str(), "rb")) {
                char buf[32]{};
                if (std::fread(buf, 1, sizeof(buf) - 1, f) > 0) n = std::strtoull(buf, nullptr, 10);
                std::fclose(f);
            }
            trigger_left = n ? n : 1;
            removal_pending.store(true);
            DumpWriter().Submit(
                [path = cfg.trigger] {
                    std::error_code e;
                    std::filesystem::remove(path, e);
                    removal_pending.store(false);
                },
                cfg.trigger.size());
            NVNVK_LOG_INFO("frame dump: trigger consumed, dumping the next %llu frame(s)", static_cast<unsigned long long>(trigger_left));
        }
    }
    bool next = cfg.frames.count(frame + 1) != 0;
    if (trigger_left > 0) {
        next = true;
        --trigger_left;
    }
    g_active.store(next);
    if (!dump_now) return;

    char name[64];
    std::snprintf(name, sizeof(name), "frame_%05llu", static_cast<unsigned long long>(frame));
    const std::string base = cfg.dir + "/" + name;
    std::string json = "{\n  \"frame\": " + std::to_string(frame) + ",\n  \"submits\": " + std::to_string(submits) +
                       ",\n  \"command_lists\": " + std::to_string(commands) + ",\n  \"draw_count\": " +
                       std::to_string(draws.size()) + ",\n  \"draws\": [\n";
    std::vector<std::shared_ptr<Texture>> targets;
    for (std::size_t i = 0; i < draws.size(); ++i) {
        const DrawInfo& d = draws[i];
        json += "    {\"i\": " + std::to_string(i) + ", \"mode\": " + std::to_string(d.mode) + ", \"indexed\": " +
                (d.indexed ? "true" : "false") + ", \"count\": " + std::to_string(d.count) + ", \"first\": " +
                std::to_string(d.first) + ", \"base_vertex\": " + std::to_string(d.base_vertex) + ", \"base_instance\": " +
                std::to_string(d.base_instance) + ", \"instances\": " + std::to_string(d.instance_count) + ",\n     \"shaders\": [";
        for (int k = 0; k < 5; ++k) json += std::string(k ? ", " : "") + "\"" + d.shader[k] + "\"";
        json += "],\n     \"targets\": [";
        for (std::size_t k = 0; k < d.color.size(); ++k) {
            const auto& t = d.color[k];
            json += std::string(k ? ", " : "") + "{\"rt\": " + std::to_string(t.index) + ", \"size\": \"" +
                    std::to_string(t.width) + "x" + std::to_string(t.height) + "\", \"format\": \"" + Esc(t.format) +
                    "\", \"addr\": " + std::to_string(t.address) + "}";
        }
        if (d.has_depth) {
            json += std::string(d.color.empty() ? "" : ", ") + "{\"depth\": true, \"size\": \"" + std::to_string(d.depth.width) +
                    "x" + std::to_string(d.depth.height) + "\", \"format\": \"" + Esc(d.depth.format) + "\"}";
        }
        json += "],\n     \"textures\": [";
        for (std::size_t k = 0; k < d.textures.size(); ++k) {
            const auto& t = d.textures[k];
            json += std::string(k ? ",\n       " : "\n       ") + "{\"stage\": \"" + t.stage + "\", \"slot\": " +
                    std::to_string(t.slot) + ", \"handle\": " + std::to_string(t.handle) + ", \"tex\": " +
                    std::to_string(t.handle & 0xFFFFF) + ", \"smp\": " + std::to_string(t.sampler) + ", \"bound\": " +
                    (t.bound ? "true" : "false");
            if (t.bound) {
                json += ", \"size\": \"" + std::to_string(t.width) + "x" + std::to_string(t.height) + "\", \"levels\": " +
                        std::to_string(t.levels) + ", \"layers\": " + std::to_string(t.layers) + ", \"format\": \"" +
                        Esc(t.format) + "\", \"target\": \"" + Esc(t.target) + "\", \"addr\": " + std::to_string(t.address);
            }
            json += "}";
        }
        json += "],\n     \"state\": " + (d.state.empty() ? std::string("{}") : d.state);
        if (!d.problems.empty()) json += ",\n     \"problems\": \"" + Esc(d.problems) + "\"";
        json += "}";
        json += i + 1 < draws.size() ? ",\n" : "\n";
        for (const auto& t : d.render_targets) {
            if (std::find(targets.begin(), targets.end(), t) == targets.end()) targets.push_back(t);
        }
    }
    json += "  ],\n  \"images\": [\n";
    std::vector<std::string> images;
    auto dump = [&](Texture& tex, const std::string& file, bool depth) {
        std::vector<u8> rgba;
        u32 w = 0, h = 0;
        std::string why;
        if (Readback(ctx, tex, depth, rgba, w, h, why) && WritePng(file, rgba, w, h)) {
            images.push_back("    {\"file\": \"" + Esc(std::filesystem::path(file).filename().string()) + "\", \"size\": \"" +
                             std::to_string(w) + "x" + std::to_string(h) + "\", \"format\": \"" + Esc(tex.format.info->name) + "\"}");
        } else {
            images.push_back("    {\"file\": \"" + Esc(std::filesystem::path(file).filename().string()) + "\", \"skipped\": \"" +
                             Esc(why) + "\"}");
        }
    };
    dump(presented, base + "_present.png", false);
    u32 n = 0;
    for (const auto& t : targets) {
        const bool depth = t->format.info->IsDepthStencil();
        char file[160];
        std::snprintf(file, sizeof(file), "%s_rt%02u_%ux%u_%s.png", base.c_str(), n++, t->width, t->height, t->format.info->name);
        dump(*t, file, depth);
    }
    for (std::size_t i = 0; i < images.size(); ++i) json += images[i] + (i + 1 < images.size() ? ",\n" : "\n");
    json += "  ]\n}\n";
    Io::WriteFileAsync(DumpWriter(), base + ".json", std::move(json));
    NVNVK_LOG_INFO("frame dump: frame %llu: %zu draws, %zu images -> %s.json", static_cast<unsigned long long>(frame),
                   draws.size(), images.size(), base.c_str());
}

} // namespace NvnVk::FrameDump
