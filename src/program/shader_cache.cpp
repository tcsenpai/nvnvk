// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_env.h"
#include "program/shader_cache.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>

#include <unistd.h>

#include "nvnvk/diag/hitch_log.h"
#include "nvn_vk_log.h"

namespace NvnVk::Shaders {

namespace fs = std::filesystem;

namespace {

constexpr u32 kRecordMagic = 0x4353564e; // "NVSC"
constexpr u32 kRecordVersion = 1;

void Put(std::vector<u8>& out, const void* p, std::size_t n) {
    const u8* b = static_cast<const u8*>(p);
    out.insert(out.end(), b, b + n);
}
void PutU32(std::vector<u8>& out, u32 v) { Put(out, &v, 4); }
void PutU64(std::vector<u8>& out, u64 v) { Put(out, &v, 8); }
void PutHash(std::vector<u8>& out, const Hash128& h) {
    PutU64(out, h.lo);
    PutU64(out, h.hi);
}

struct Cursor {
    std::span<const u8> in;
    std::size_t pos{};
    bool ok{true};
    bool Read(void* dst, std::size_t n) {
        if (pos + n > in.size()) {
            ok = false;
            return false;
        }
        if (n != 0) {
            std::memcpy(dst, in.data() + pos, n);
        }
        pos += n;
        return true;
    }
    u32 U32() { u32 v{}; Read(&v, 4); return v; }
    u64 U64() { u64 v{}; Read(&v, 8); return v; }
    Hash128 Hash() { Hash128 h; h.lo = U64(); h.hi = U64(); return h; }
};

std::string AnswersTag(const std::vector<u8>& answers) {
    if (answers.empty()) {
        return "default";
    }
    char buf[20];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(HashBytes(answers.data(), answers.size(), 0xa5).lo));
    return buf;
}

} // namespace

std::vector<u8> EncodeCacheRecord(const Hash128& host_key, const Hash128& blob, const std::vector<u8>& answers,
                                  const StageInterface& iface, const std::vector<u8>& binary) {
    std::vector<u8> out;
    PutU32(out, kRecordMagic);
    PutU32(out, kRecordVersion);
    PutHash(out, host_key);
    PutHash(out, blob);
    PutU32(out, static_cast<u32>(answers.size()));
    Put(out, answers.data(), answers.size());
    std::vector<u8> iface_bytes;
    SerializeInterface(iface, iface_bytes);
    PutU32(out, static_cast<u32>(iface_bytes.size()));
    Put(out, iface_bytes.data(), iface_bytes.size());
    PutU64(out, binary.size());
    Put(out, binary.data(), binary.size());
    PutHash(out, HashBytes(out.data(), out.size(), 0xc0ffee));
    return out;
}

bool DecodeCacheRecord(std::span<const u8> bytes, const Hash128& host_key, const Hash128& blob,
                       const std::vector<u8>& answers, ShaderDiskCache::Record& out) {
    if (bytes.size() < 16 + 32 + 16) {
        return false;
    }
    // checksum covers everything but its own 16 bytes
    const Hash128 expect = HashBytes(bytes.data(), bytes.size() - 16, 0xc0ffee);
    Cursor tail{bytes.subspan(bytes.size() - 16)};
    if (!(tail.Hash() == expect)) {
        return false;
    }
    Cursor c{bytes.first(bytes.size() - 16)};
    if (c.U32() != kRecordMagic || c.U32() != kRecordVersion) {
        return false;
    }
    if (!(c.Hash() == host_key) || !(c.Hash() == blob)) {
        return false;
    }
    const u32 answers_size = c.U32();
    std::vector<u8> stored(answers_size);
    if (answers_size > 65536 || !c.Read(stored.data(), answers_size) || stored != answers) {
        return false;
    }
    const u32 iface_size = c.U32();
    if (!c.ok || c.pos + iface_size > c.in.size()) {
        return false;
    }
    std::size_t off = c.pos;
    if (!DeserializeInterface(c.in.first(c.pos + iface_size), off, out.iface) || off != c.pos + iface_size) {
        return false;
    }
    c.pos += iface_size;
    const u64 bin_size = c.U64();
    if (!c.ok || bin_size == 0 || bin_size != c.in.size() - c.pos) {
        return false;
    }
    out.binary.assign(c.in.begin() + static_cast<std::ptrdiff_t>(c.pos), c.in.end());
    return true;
}

ShaderDiskCache::ShaderDiskCache(std::string dir, const Hash128& host_key) : host_key_(host_key) {
    if (dir.empty()) {
        return;
    }
    std::error_code ec;
    const fs::path root = fs::path(dir) / "shaders" / host_key.Hex().substr(16);
    fs::create_directories(root, ec);
    if (ec) {
        NVNVK_LOG_WARN("shader cache: cannot create %s (%s): the cache is disabled", root.c_str(), ec.message().c_str());
        return;
    }
    root_ = root.string();
    SeedFromCompatibleDirs();
}

namespace {

bool HasAnyFile(const fs::path& root) {
    std::error_code ec;
    for (fs::recursive_directory_iterator it{root, ec}, end; !ec && it != end; it.increment(ec)) {
        std::error_code e2;
        if (it->is_regular_file(e2)) {
            return true;
        }
    }
    return false;
}

} // namespace

void ShaderDiskCache::SeedFromCompatibleDirs() {
    const char* env = ::NvnVk::GetEnv("NVNVK_CACHE_SEED");
    if (!env || !*env || HasAnyFile(root_)) {
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const fs::path root{root_};
    const fs::path key_dir = root.filename(); // the host key (translator ABI + profile + driver shader-binary identity)
    std::string rest{env};
    for (std::size_t start = 0; start <= rest.size();) {
        const std::size_t colon = rest.find(':', start);
        const std::string item = rest.substr(start, colon == std::string::npos ? std::string::npos : colon - start);
        start = colon == std::string::npos ? rest.size() + 1 : colon + 1;
        if (item.empty()) {
            continue;
        }
        std::error_code ec;
        const fs::path src = fs::path(item) / "shaders" / key_dir;
        if (!fs::is_directory(src, ec) || fs::equivalent(src, root, ec)) {
            continue;
        }
        u64 linked = 0, copied = 0, bytes = 0;
        for (fs::recursive_directory_iterator it{src, ec}, end; !ec && it != end; it.increment(ec)) {
            std::error_code e2;
            if (!it->is_regular_file(e2)) {
                continue;
            }
            const std::string name = it->path().filename().string();
            const bool is_record = it->path().extension() == ".nvs";
            if (!is_record && name != "used.list") {
                continue; // temp files of a writer in progress and anything unknown stay behind
            }
            const fs::path dst = root / fs::relative(it->path(), src, e2);
            fs::create_directories(dst.parent_path(), e2);
            bytes += static_cast<u64>(it->file_size(e2));
            // Records are only ever replaced by rename (Store) or removed (Erase), never written in place: a hard link is safe and
            // costs no space. used.list is appended in place by every session, so it is always a private copy.
            if (is_record) {
                fs::create_hard_link(it->path(), dst, e2);
                if (!e2) {
                    ++linked;
                    continue;
                }
            }
            if (fs::copy_file(it->path(), dst, fs::copy_options::skip_existing, e2)) {
                ++copied;
            }
        }
        if (linked + copied != 0) {
            NVNVK_LOG_INFO("shader cache: seeded %llu records (%.1f MiB; %llu hard links, %llu copies) from the compatible cache %s in %.0f ms",
                           static_cast<unsigned long long>(linked + copied), static_cast<double>(bytes) / 1048576.0,
                           static_cast<unsigned long long>(linked), static_cast<unsigned long long>(copied), src.c_str(),
                           std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            return; // the first compatible cache wins
        }
    }
}

std::string ShaderDiskCache::DefaultDirectory() {
    return CacheDir();
}

std::string ShaderDiskCache::PathFor(const Hash128& blob, const std::vector<u8>& answers) const {
    const std::string hex = blob.Hex();
    return (fs::path(root_) / hex.substr(30) / (hex + "-" + AnswersTag(answers) + ".nvs")).string();
}

bool ShaderDiskCache::Load(const Hash128& blob, const std::vector<u8>& answers, Record& out) {
    if (!Enabled()) {
        return false;
    }
    NvnVk::Hitch::Scope hitch{"cache_load"};
    std::ifstream f(PathFor(blob, answers), std::ios::binary | std::ios::ate);
    if (!f) {
        ++misses;
        return false;
    }
    const auto size = static_cast<std::size_t>(f.tellg());
    std::vector<u8> bytes(size);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
    if (!f || !DecodeCacheRecord(bytes, host_key_, blob, answers, out)) {
        ++corrupt;
        ++misses;
        return false;
    }
    ++hits;
    bytes_read += size;
    return true;
}

void ShaderDiskCache::Store(const Hash128& blob, const std::vector<u8>& answers, const StageInterface& iface,
                            const std::vector<u8>& binary) {
    if (!Enabled()) {
        return;
    }
    NvnVk::Hitch::Scope hitch{"cache_store"};
    const std::vector<u8> bytes = EncodeCacheRecord(host_key_, blob, answers, iface, binary);
    const fs::path path = PathFor(blob, answers);
    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
    // unique temp name per writer, then an atomic rename: concurrent writers/readers never see a partial record
    static std::atomic<u64> counter{0};
    const fs::path tmp = path.string() + ".tmp" + std::to_string(counter++) + "." + std::to_string(::getpid());
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!f) {
            NVNVK_LOG_WARN("shader cache: cannot write %s", tmp.c_str());
            fs::remove(tmp, ec);
            return;
        }
    }
    fs::rename(tmp, path, ec);
    if (ec) {
        fs::remove(tmp, ec);
        return;
    }
    ++stores;
    bytes_written += bytes.size();
}

bool ShaderDiskCache::Contains(const Hash128& blob, const std::vector<u8>& answers) const {
    if (!Enabled()) {
        return false;
    }
    std::error_code ec;
    return fs::exists(PathFor(blob, answers), ec);
}

void ShaderDiskCache::Erase(const Hash128& blob, const std::vector<u8>& answers) {
    if (Enabled()) {
        std::error_code ec;
        fs::remove(PathFor(blob, answers), ec);
    }
}

} // namespace NvnVk::Shaders
