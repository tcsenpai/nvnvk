// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Pure (no device) tests of the program backend that need the backend library: descriptor c[0] table, SPIR-V descriptor patching,
// stage interface serialisation, shader disk cache records and files. Synthetic data only.

#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "test_framework.h"
#include "program/pool_resources.h"
#include "program/program_abi.h"
#include "program/shader_cache.h"
#include "program/translator.h"

namespace S = NvnVk::Shaders;
namespace fs = std::filesystem;
using u8 = std::uint8_t;
using u32 = std::uint32_t;

BACKEND_TEST(ProgramC0TableFill) {
    {
        std::vector<u8> c0(S::kC0Size, 0xff);
        S::StageResources r;
        r.storage[0] = {0x1'2345'6780ull, 0x40, 0x40};
        r.storage[15] = {0x9'0000'0010ull, 0x1000, 0x1000};
        S::FillC0Table(c0, S::StageSlot::Vertex, r);
        u32 w[4];
        std::memcpy(w, c0.data() + 0x110, 16);
        CHECK_EQ(w[0], 0x23456780u);
        CHECK_EQ(w[1], 1u);
        CHECK_EQ(w[2], 0x40u);
        std::memcpy(w, c0.data() + 0x200, 16);
        CHECK_EQ(w[0], 0x10u);
        CHECK_EQ(w[1], 9u);
        CHECK_EQ(w[2], 0x1000u);
        CHECK_EQ(c0[0x640], 0);
        CHECK_EQ(c0[0x120], 0); // unbound entries are zero
    }
    {
        // compute: storage buffers at 0x310 + 0x10 * i AND the uniform buffer table at 0x210 + 0x10 * i (all bindings)
        std::vector<u8> c0(S::kC0Size, 0xff);
        S::StageResources r;
        r.storage[1] = {0x2'0000'0100ull, 0x80, 0x80};
        r.uniform[0] = {0x3'0000'0200ull, 0x100, 0x1000};
        r.uniform[6] = {0x4'0000'0300ull, 0x40, 0x40};
        S::FillC0Table(c0, S::StageSlot::Compute, r);
        u32 w[4];
        std::memcpy(w, c0.data() + 0x320, 16);
        CHECK_EQ(w[0], 0x100u);
        CHECK_EQ(w[1], 2u);
        CHECK_EQ(w[2], 0x80u);
        std::memcpy(w, c0.data() + 0x210, 16);
        CHECK_EQ(w[0], 0x200u);
        CHECK_EQ(w[1], 3u);
        CHECK_EQ(w[2], 0x100u); // the NVN size, not the readable bytes
        std::memcpy(w, c0.data() + 0x270, 16);
        CHECK_EQ(w[0], 0x300u);
        CHECK_EQ(w[1], 4u);
        CHECK_EQ(w[2], 0x40u);
        CHECK_EQ(c0[0x220], 0); // unbound uniform buffer 1
        CHECK_EQ(c0[0x200], 0); // group counts are written by the dispatch (WriteC0ComputeGroupCount)
    }
    {
        // graphics stages have no uniform buffer table: 0x210 is the tess control storage buffer window, left zero by the uniforms
        std::vector<u8> c0(S::kC0Size, 0xff);
        S::StageResources r;
        r.uniform[0] = {0x3'0000'0200ull, 0x100, 0x100};
        S::FillC0Table(c0, S::StageSlot::Vertex, r);
        CHECK_EQ(c0[0x210], 0);
        CHECK_EQ(c0[0x214], 0);
    }
}

BACKEND_TEST(ProgramSpirvDescriptorPatch) {
    // --- SPIR-V patch on a synthetic module
    {
        // header(5) + OpDecorate %1 DescriptorSet 0 + OpDecorate %1 Binding 2 + OpDecorate %2 Binding 7 + OpNop
        std::vector<u32> m = {0x07230203, 0x10600, 0, 10, 0,
                              (4u << 16) | 71, 1, 34, 0,
                              (4u << 16) | 71, 1, 33, 2,
                              (4u << 16) | 71, 2, 33, 1,
                              (1u << 16) | 0};
        CHECK(S::PatchSpirvDescriptors(m, {5, 40, 70}, 4));
        CHECK_EQ(m[8], 4u);
        CHECK_EQ(m[12], 70u);
        CHECK_EQ(m[16], 40u);
        std::vector<u32> bad = m;
        CHECK(!S::PatchSpirvDescriptors(bad, {1}, 0)); // binding 70/40 have no remap entry
        std::vector<u32> broken = {0x07230203, 0x10600, 0, 10, 0, (9u << 16) | 71};
        CHECK(!S::PatchSpirvDescriptors(broken, {}, 0));
    }
}

BACKEND_TEST(ProgramInterfaceSerialisationAndDiskCache) {
    // --- interface (de)serialisation and cache records
    {
        S::StageInterface a;
        a.stage = S::StageSlot::Fragment;
        a.ubos = {{0, 800}, {3, 4544}, {16, 64}};
        a.ssbos = {{0, 0x510, false}, {3, 0x540, true}, {6, 0x270, false, S::StageInterface::Ssbo::Source::Uniform}};
        a.textures = {{0, S::TexType::Color2D, false, false, false}, {5, S::TexType::ColorCube, true, false, true},
                      {2, S::TexType::Color2D, false, false, false, true}};
        a.images = {{1, S::TexType::Color2D, true, false, true}};
        a.queries = {{S::QueryKind::Texture, 0}, {S::QueryKind::Texture, 5}, {S::QueryKind::Image, 1}, {S::QueryKind::AlphaTest, 0}};
        a.answers = {S::kDefaultTextureAnswer, S::EncodeTexture(S::TexType::ColorCube, false), S::kDefaultTextureAnswer, 5};
        a.vertex_input_mask = 0x3f;
        a.fragment_color_mask = 0x1f;
        a.fragment_writes_depth = true;
        a.workgroup = {8, 8, 1};
        a.shared_memory_size = 1536;
        a.generic_loads = 0xff;
        a.generic_stores = 0xf0;
        a.c1_bytes = 100;
        std::vector<u8> bytes;
        S::SerializeInterface(a, bytes);
        S::StageInterface b;
        std::size_t off = 0;
        CHECK(S::DeserializeInterface(bytes, off, b));
        CHECK_EQ(off, bytes.size());
        std::vector<u8> again;
        S::SerializeInterface(b, again);
        CHECK(again == bytes);
        CHECK_EQ(b.textures.size(), 3u);
        CHECK(b.textures[1].type == S::TexType::ColorCube && b.textures[1].is_depth && b.textures[1].is_integer);
        CHECK(!b.textures[1].from_image_table);
        CHECK(b.textures[2].from_image_table);
        CHECK_EQ(b.textures[2].Binding(), S::kImgTexBase + 2);
        REQUIRE(b.ssbos.size() == 3u);
        CHECK(b.ssbos[1].source == S::StageInterface::Ssbo::Source::Storage);
        CHECK(b.ssbos[2].source == S::StageInterface::Ssbo::Source::Uniform);
        CHECK_EQ(b.ssbos[2].Binding(), S::kGlobalUboBase + 6);
        CHECK(b.answers == a.answers);
        CHECK(b.queries == a.queries);
        std::size_t o2 = 0;
        S::StageInterface c;
        CHECK(!S::DeserializeInterface(std::span<const u8>{bytes.data(), bytes.size() - 3}, o2, c));

        const S::Hash128 host{1, 2}, blob{3, 4};
        const std::vector<u8> answers = {1, 2, 3};
        const std::vector<u8> binary(1000, 0x5a);
        auto rec = S::EncodeCacheRecord(host, blob, answers, a, binary);
        S::ShaderDiskCache::Record out;
        CHECK(S::DecodeCacheRecord(rec, host, blob, answers, out));
        CHECK(out.binary == binary);
        CHECK_EQ(out.iface.ubos.size(), 3u);
        CHECK(!S::DecodeCacheRecord(rec, S::Hash128{9, 9}, blob, answers, out));          // other host key
        CHECK(!S::DecodeCacheRecord(rec, host, S::Hash128{3, 5}, answers, out));          // other blob
        CHECK(!S::DecodeCacheRecord(rec, host, blob, std::vector<u8>{1, 2}, out));        // other specialisation
        for (std::size_t pos : {std::size_t{5}, std::size_t{40}, rec.size() / 2, rec.size() - 20, rec.size() - 1}) {
            auto bad = rec;
            bad[pos] ^= 0x40;
            CHECK(!S::DecodeCacheRecord(bad, host, blob, answers, out)); // every flipped byte is caught by the checksum
        }
        CHECK(!S::DecodeCacheRecord(std::span<const u8>{rec.data(), rec.size() - 1}, host, blob, answers, out));

        // on disk
        std::string tmpl = (fs::temp_directory_path() / "nvn_cache_test_XXXXXX").string(); // private directory, removed below
        const char* made = ::mkdtemp(tmpl.data());
        REQUIRE(made != nullptr);
        const fs::path dir = made;
        {
            S::ShaderDiskCache cache{dir.string(), host};
            CHECK(cache.Enabled());
            S::ShaderDiskCache::Record r2;
            CHECK(!cache.Load(blob, answers, r2));
            CHECK(cache.Store(blob, answers, a, binary));
            CHECK(cache.Contains(blob, answers)); // queued or written: either way known at once
            CHECK(cache.Load(blob, answers, r2)); // served from the write queue or from the file
            CHECK(r2.binary == binary);
            CHECK(cache.Flush(std::chrono::seconds(10)));
            CHECK(fs::exists(cache.PathFor(blob, answers)));
            CHECK(cache.Load(blob, answers, r2)); // from the file now
            CHECK(r2.binary == binary);
            CHECK(!cache.Load(blob, {}, r2));
            S::ShaderDiskCache other{dir.string(), S::Hash128{7, 7}}; // different host key = different directory
            CHECK(!other.Load(blob, answers, r2));
            // truncated file on disk -> corrupt counted, miss
            fs::resize_file(cache.PathFor(blob, answers), 100);
            CHECK(!cache.Load(blob, answers, r2));
            CHECK_EQ(cache.Stats().corrupt, 1u);
            cache.Erase(blob, answers);
            CHECK(cache.Flush(std::chrono::seconds(10)));
            CHECK(!fs::exists(cache.PathFor(blob, answers)));
            const S::ShaderCacheStats st = cache.Stats();
            CHECK_EQ(st.stores_queued, 1u);
            CHECK_EQ(st.stores, 1u);
            CHECK_EQ(st.stores_dropped, 0u);
            CHECK_EQ(st.erases, 1u);
            CHECK(st.loads >= 3u);
            // a killed session's temp file is removed at the next start; a live session's (this process) is kept
            const fs::path rec_dir = fs::path(cache.PathFor(blob, answers)).parent_path();
            const fs::path stale = rec_dir / "0123-default.nvs.tmp7.999999999";
            const fs::path live = rec_dir / ("0123-default.nvs.tmp8." + std::to_string(::getpid()));
            std::ofstream{stale} << "x";
            std::ofstream{live} << "x";
            {
                S::ShaderDiskCache again{dir.string(), host};
                CHECK(again.Flush(std::chrono::seconds(10)));
                CHECK_EQ(again.Stats().stale_temp_removed, 1u);
            }
            CHECK(!fs::exists(stale));
            CHECK(fs::exists(live));
        }
        // a full write queue drops the store (counted) instead of waiting
        {
            S::ShaderDiskCache tiny{dir.string(), host, 64};
            CHECK(!tiny.Store(S::Hash128{5, 5}, answers, a, binary));
            CHECK_EQ(tiny.Stats().stores_dropped, 1u);
            S::ShaderDiskCache::Record r3;
            CHECK(!tiny.Load(S::Hash128{5, 5}, answers, r3));
        }
        fs::remove_all(dir);
        ::setenv("NVNVK_CACHE_DIR", "somewhere_nvn", 1);
        CHECK(S::ShaderDiskCache::DefaultDirectory() == "somewhere_nvn");
        ::unsetenv("NVNVK_CACHE_DIR");
        CHECK(!S::ShaderDiskCache::DefaultDirectory().empty());
    }
}
