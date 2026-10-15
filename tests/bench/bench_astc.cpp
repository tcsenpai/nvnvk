// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// ASTC GPU decode benchmark (GPU timestamp queries). Usage: bench_astc [width=2048] [iterations=20]
// Content: (a) random valid LDR blocks (every feature of the format, complex partitions: heavy), (b) blocks of real
// encoder output (astcenc -thorough, tests/data) tiled over the image: typical content.

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "astc_reference.h"
#include "astc_test_util.h"
#include "nvn_vk_context.h"

using namespace NvnVk;
using namespace NvnVk::Tex;

namespace {

bool LoadBlocks(unsigned bw, unsigned bh, std::vector<u8>& blocks) {
    const auto path = std::filesystem::path(__FILE__).parent_path() / "data" /
                      ("astc_" + std::to_string(bw) + "x" + std::to_string(bh) + "_ldr.bin");
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    unsigned hdr[5];
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    const unsigned nb = ((hdr[0] + bw - 1) / bw) * ((hdr[1] + bh - 1) / bh);
    blocks.resize(16ull * nb);
    f.read(reinterpret_cast<char*>(blocks.data()), static_cast<std::streamsize>(blocks.size()));
    return static_cast<bool>(f);
}

} // namespace

int main(int argc, char** argv) {
    const unsigned dim = argc > 1 ? static_cast<unsigned>(std::atoi(argv[1])) : 2048;
    const unsigned iters = argc > 2 ? static_cast<unsigned>(std::atoi(argv[2])) : 20;
    ContextCreateInfo info;
    info.enable_validation = false;
    info.preferred_device_name = std::getenv("NVNVK_DEVICE") ? std::getenv("NVNVK_DEVICE") : "nvidia";
    auto ctx = Context::Create(info);
    if (!ctx) {
        std::fprintf(stderr, "no Vulkan device\n");
        return 2;
    }
    auto dec = AstcDecoder::Create(*ctx);
    if (!dec) return 2;
    VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qci.queryCount = 2;
    VkQueryPool pool{};
    vkCreateQueryPool(ctx->device, &qci, nullptr, &pool);
    const double period = ctx->caps.timestamp_period_ns;

    std::printf("device: %s, %ux%u texels, %u decodes per measurement (best of 5)\n", ctx->properties.deviceName, dim, dim, iters);
    std::printf("%-8s %-9s %-7s %10s %9s %10s %9s %9s\n", "block", "content", "output", "blocks", "ms", "Mblocks/s", "src GB/s",
                "Mtexel/s");
    static const unsigned sizes[][2] = {{4, 4}, {5, 5}, {6, 6}, {8, 8}, {10, 10}, {12, 12}};
    for (const auto& sz : sizes) {
        const unsigned bw = sz[0], bh = sz[1];
        const unsigned bx = (dim + bw - 1) / bw, by = (dim + bh - 1) / bh;
        const u64 nb = static_cast<u64>(bx) * by;
        for (int content = 0; content < 2; ++content) {
            std::vector<u8> blocks(16 * nb);
            if (content == 0) {
                AstcRef::Rng rng(42 + bw * 13 + bh);
                for (u64 i = 0; i < nb; ++i) AstcRef::GenerateBlock(rng, bw, bh, true, &blocks[16 * i]);
            } else {
                std::vector<u8> real;
                if (!LoadBlocks(bw, bh, real)) {
                    std::fprintf(stderr, "missing real data for %ux%u (only the 14 standard sizes have files)\n", bw, bh);
                    continue;
                }
                for (u64 i = 0; i < nb; ++i) std::memcpy(&blocks[16 * i], &real[16 * (i % (real.size() / 16))], 16);
            }
            DeviceBuffer src;
            if (!DeviceBuffer::Create(*ctx, blocks.size(), true, src)) return 2;
            std::memcpy(src.mapped, blocks.data(), blocks.size());
            for (int buffer_mode = 0; buffer_mode < 2; ++buffer_mode) {
                AstcDecoder::Params p;
                p.src = src.buffer;
                p.block_w = bw;
                p.block_h = bh;
                p.width = dim;
                p.height = dim;
                p.src_row_blocks = bx;
                tt::RgbaImage img;
                DeviceBuffer dst;
                if (buffer_mode) {
                    if (!DeviceBuffer::Create(*ctx, static_cast<u64>(dim) * dim * 4, false, dst)) return 2;
                    p.dst_buffer = dst.buffer;
                    p.dst_row_pitch_bytes = dim * 4;
                } else {
                    if (!img.Create(*ctx, dim, dim, 1)) return 2;
                    p.dst = img.view;
                }
                double best = 1e30;
                for (int rep = 0; rep < 6; ++rep) { // first repetition warms up
                    ResourceScope scope;
                    ctx->ImmediateSubmit([&](VkCommandBuffer cmd) {
                        if (!buffer_mode) img.RecordPrepare(cmd);
                        vkCmdResetQueryPool(cmd, pool, 0, 2);
                        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, pool, 0);
                        for (unsigned i = 0; i < iters; ++i) {
                            dec->Record(cmd, scope, p);
                            BarrierComputeToCompute(cmd);
                        }
                        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, pool, 1);
                    });
                    scope.Release(*ctx);
                    u64 t[2];
                    vkGetQueryPoolResults(ctx->device, pool, 0, 2, sizeof(t), t, sizeof(u64),
                                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
                    if (rep > 0) best = std::min(best, (t[1] - t[0]) * period * 1e-6 / iters);
                }
                const double sec = best * 1e-3;
                std::printf("%2ux%-5u %-9s %-7s %10llu %9.3f %10.1f %9.2f %9.1f\n", bw, bh, content ? "real" : "random",
                            buffer_mode ? "buffer" : "image", static_cast<unsigned long long>(nb), best, nb / sec / 1e6,
                            blocks.size() / sec / 1e9, static_cast<double>(dim) * dim / sec / 1e6);
                std::fflush(stdout);
                if (buffer_mode) dst.Destroy(*ctx);
                else img.Destroy(*ctx);
            }
            src.Destroy(*ctx);
        }
    }
    vkDestroyQueryPool(ctx->device, pool, nullptr);
    ctx->WaitIdle();
    return 0;
}
