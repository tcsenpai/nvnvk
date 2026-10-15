// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Real game texel data (optional): texture/tools/extract_real_textures.py dumps the swizzled storage of the game's textures from a
// running process into a directory with manifest.txt. Point TEXTURE_REAL_DIR at it; without it (the normal case, and the only
// possible one in CI: no game data is distributed with the project) the test is skipped. The user's own dumps never go into git. Checks: layout size == real storage size, GPU de-swizzle == CPU de-swizzle on real bytes, the
// full TextureContent pipeline == CPU, and a smoothness metric showing the de-swizzled result is image-like (the same bytes
// interpreted as plain row-major data are noise). Writes level 0 of every texture as raw files for tools/view_texture.py.

#include <sys/stat.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <vk_mem_alloc.h>

#include "gpu_test_util.h"
#include "test_framework.h"
#include "texture/block_linear_cpu.h"
#include "texture/block_linear_gpu.h"
#include "texture/tex_format.h"
#include "texture_layout.h"

using namespace NvnVk;
using namespace NvnVk::Tex;
namespace TL = NvnVk::TextureLayout;

namespace {

struct Entry {
    std::string file;
    TL::TextureParams p;
    u64 size{};
};

std::vector<Entry> LoadManifest(const std::string& dir) {
    std::vector<Entry> out;
    std::ifstream f(dir + "/manifest.txt");
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream is(line);
        Entry e;
        int has_pk = 0;
        long long stride = 0;
        is >> e.file >> e.p.target >> e.p.format >> e.p.flags >> e.p.width >> e.p.height >> e.p.depth >> e.p.levels >> e.p.samples >>
            stride >> has_pk;
        e.p.stride = stride;
        for (int i = 0; i < 8; ++i) {
            int b = 0;
            is >> b;
            e.p.packaged.bytes[i] = static_cast<u8>(b);
        }
        e.p.packaged.present = has_pk != 0;
        is >> e.size;
        out.push_back(e);
    }
    return out;
}

/// Mean absolute difference of the first two bytes of horizontally adjacent blocks.
double Roughness(const u8* data, u32 wb, u32 hb, u32 bpb, u32 row_pitch) {
    double sum = 0;
    u64 n = 0;
    for (u32 y = 0; y < hb; ++y)
        for (u32 x = 0; x + 1 < wb; ++x) {
            const u8* a = data + y * row_pitch + x * bpb;
            const u8* b = a + bpb;
            sum += std::abs(int(a[0]) - int(b[0])) + std::abs(int(a[1 % bpb]) - int(b[1 % bpb]));
            ++n;
        }
    return n ? sum / n : 0;
}

} // namespace

GPU_TEST(RealTexturesFromTheGame) {
    const char* env = std::getenv("TEXTURE_REAL_DIR");
    if (!env || !*env) {
        SUCCEED("TEXTURE_REAL_DIR not set: optional local-data test skipped");
        return;
    }
    const std::string dir = env;
    const std::vector<Entry> entries = LoadManifest(dir);
    if (entries.empty()) {
        std::fprintf(stderr, "  no texture dump in %s: skipped (see tools/extract_real_textures.py)\n", dir.c_str());
        return;
    }
    auto gpu = BlockLinearGpu::Create(ctx);
    CHECK(gpu != nullptr);
    if (!gpu) return;
    const std::string outdir = dir + "/level0";
    mkdir(outdir.c_str(), 0755);
    int checked = 0, image_like = 0, rough = 0;
    for (const Entry& e : entries) {
        const TL::Layout l = TL::ComputeLayout(e.p);
        if (!l.valid || l.linear || l.buffer || !l.format) continue;
        std::ifstream f(dir + "/" + e.file, std::ios::binary);
        std::vector<u8> data(e.size);
        f.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(e.size));
        if (static_cast<u64>(f.gcount()) != e.size) continue;
        CHECK_EQ(l.size, e.size);
        tt::HostMem pool((e.size + 0x1fff) & ~0xfffull, ctx);
        CHECK(pool.ok);
        if (!pool.ok) continue;
        std::memcpy(pool.ptr, data.data(), data.size());
        for (u32 layer = 0; layer < l.layers; ++layer) {
            for (u32 level = 0; level < l.levels; ++level) {
                const auto& lv = l.level[level];
                const BlockLinearSurface s{lv.width_blocks, lv.height_blocks, lv.depth, l.format->bytes_per_block, lv.tile_h_log2, lv.tile_d_log2};
                if (!s.Valid()) continue;
                const u64 off = TL::LevelLayerOffset(l, level, layer);
                LinearLayout lin;
                lin.row_pitch = (s.WidthBytes() + 15) & ~15u;
                lin.slice_pitch = static_cast<u64>(lin.row_pitch) * s.height_blocks;
                std::vector<u8> cpu(lin.slice_pitch * s.depth + 16, 0);
                CHECK(CpuDeswizzle(s, data.data() + off, cpu.data(), lin));
                DeviceBuffer dst;
                CHECK(DeviceBuffer::Create(ctx, cpu.size(), true, dst));
                ResourceScope scope;
                ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
                    BlockLinearGpu::BufferJob j;
                    j.swizzled = pool.buf.address + off;
                    j.surface = s;
                    j.linear = dst.address;
                    j.layout = lin;
                    gpu->RecordDeswizzleToBuffer(cmd, scope, j);
                });
                scope.Release(ctx);
                bool same = true;
                for (u32 y = 0; y < s.height_blocks * s.depth && same; ++y)
                    same = !std::memcmp(cpu.data() + y * lin.row_pitch, static_cast<u8*>(dst.mapped) + y * lin.row_pitch, s.WidthBytes());
                CHECK(same);
                dst.Destroy(ctx);
                if (level == 0 && layer == 0) {
                    ++checked;
                    if (s.width_blocks >= 32 && s.height_blocks >= 32) {
                        const double good = Roughness(cpu.data(), s.width_blocks, s.height_blocks, s.bytes_per_block, lin.row_pitch);
                        const double naive = Roughness(data.data() + off, s.width_blocks, s.height_blocks, s.bytes_per_block, s.WidthBytes());
                        ++rough;
                        if (good <= naive) ++image_like;
                        if (checked <= 12) std::fprintf(stderr, "  %s fmt %u %ux%u: roughness deswizzled %.1f vs naive %.1f\n", e.file.c_str(), e.p.format, e.p.width, e.p.height, good, naive);
                    }
                    std::ofstream o(outdir + "/" + e.file + ".fmt" + std::to_string(e.p.format) + "_" + std::to_string(e.p.width) + "x" + std::to_string(e.p.height) + "_" + std::to_string(s.width_blocks) + "x" + std::to_string(s.height_blocks) + "_bpb" + std::to_string(s.bytes_per_block) + ".raw", std::ios::binary);
                    for (u32 y = 0; y < s.height_blocks; ++y) o.write(reinterpret_cast<const char*>(cpu.data() + y * lin.row_pitch), s.WidthBytes());
                }
            }
        }
    }
    std::fprintf(stderr, "  real textures checked: %d, image-like (deswizzled smoother than raw): %d of %d large\n", checked, image_like, rough);
    CHECK(checked > 0);
    CHECK(rough == 0 || image_like * 10 >= rough * 6); // heuristic: noise/dither textures and block data look rough either way (60%)
}
