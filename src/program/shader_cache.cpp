// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_env.h"
#include "program/shader_cache.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <thread>
#include <unordered_map>

#include <fcntl.h>
#include <sys/stat.h>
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

struct ShaderDiskCache::IoState {
    std::mutex m;
    /// path -> encoded record queued for writing (served by Load/Contains until the writer renamed it into place)
    std::unordered_map<std::string, std::shared_ptr<const std::vector<u8>>> pending;
    std::atomic<u64> stores_queued{0}, stores{0}, stores_dropped{0}, store_failed{0}, erases{0}, bytes_written{0}, stale_temp_removed{0};
    std::atomic<bool> failure_logged{false};

    void ForgetPending(const std::string& path, const std::vector<u8>* rec) {
        std::scoped_lock lock{m};
        if (auto it = pending.find(path); it != pending.end() && it->second.get() == rec) {
            pending.erase(it);
        }
    }
};

long ShaderDiskCache::TestStoreDelayMs() {
    static const long ms = [] {
        const char* v = ::NvnVk::GetEnv("NVNVK_TEST_STORE_DELAY_MS");
        return v && *v ? std::max(0L, std::strtol(v, nullptr, 10)) : 0L;
    }();
    return ms;
}

std::size_t ShaderDiskCache::DefaultQueueBytes() {
    const char* v = ::NvnVk::GetEnv("NVNVK_SHADER_STORE_QUEUE_MB");
    const long mb = v && *v ? std::strtol(v, nullptr, 10) : 64L;
    return static_cast<std::size_t>(std::max(1L, mb)) << 20;
}

ShaderDiskCache::ShaderDiskCache(std::string dir, const Hash128& host_key, std::size_t queue_bytes)
    : host_key_(host_key), io_{std::make_shared<IoState>()}, writer_{"NvnCacheIO", queue_bytes} {
    if (dir.empty()) {
        return;
    }
    // No directory is created here: the caller may be a guest or render thread. Every record write creates its parent directory
    // on the writer thread; a cache that cannot be written only loses its stores (counted, logged once).
    root_ = (fs::path(dir) / "shaders" / host_key.Hex().substr(16)).string();
    SeedFromCompatibleDirs();
    QueueStaleTempCleanup();
}

ShaderDiskCache::~ShaderDiskCache() {
    Close(Io::AsyncWriter::kDefaultStopTimeout);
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

namespace {

/// Reads a whole file without updating its access time: with relatime the first read of a fresh record would otherwise dirty the
/// inode, and on btrfs that joins (and may wait for) a transaction commit on a shader worker.
bool ReadWholeFile(const std::string& path, std::vector<u8>& out, bool& existed) {
    existed = false;
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOATIME);
    if (fd < 0 && errno == EPERM) { // O_NOATIME needs the file owner: a cache shared between users
        fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    }
    if (fd < 0) {
        return false;
    }
    existed = true;
    struct stat st{};
    bool ok = ::fstat(fd, &st) == 0 && st.st_size > 0;
    if (ok) {
        out.resize(static_cast<std::size_t>(st.st_size));
        std::size_t got = 0;
        while (got < out.size()) {
            const ssize_t n = ::read(fd, out.data() + got, out.size() - got);
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                break;
            }
            got += static_cast<std::size_t>(n);
        }
        ok = got == out.size();
    }
    ::close(fd);
    return ok;
}

void AtomicMax(std::atomic<u64>& slot, u64 value) {
    u64 cur = slot.load(std::memory_order_relaxed);
    while (value > cur && !slot.compare_exchange_weak(cur, value, std::memory_order_relaxed)) {
    }
}

} // namespace

bool ShaderDiskCache::Load(const Hash128& blob, const std::vector<u8>& answers, Record& out) {
    if (!Enabled()) {
        return false;
    }
    NvnVk::Hitch::Scope hitch{"cache_load"};
    const std::string path = PathFor(blob, answers);
    std::shared_ptr<const std::vector<u8>> queued;
    {
        std::scoped_lock lock{io_->m};
        if (auto it = io_->pending.find(path); it != io_->pending.end()) {
            queued = it->second;
        }
    }
    if (queued && DecodeCacheRecord(*queued, host_key_, blob, answers, out)) {
        ++hits_;
        ++hits_from_queue_;
        return true;
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<u8> bytes;
    bool existed = false;
    const bool read_ok = ReadWholeFile(path, bytes, existed);
    const auto us = static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
    ++loads_;
    load_us_total_ += us;
    AtomicMax(load_us_max_, us);
    if (us > 10'000) {
        ++loads_over_10ms_;
    }
    if (!existed) {
        ++misses_;
        return false;
    }
    if (!read_ok || !DecodeCacheRecord(bytes, host_key_, blob, answers, out)) {
        ++corrupt_;
        ++misses_;
        return false;
    }
    ++hits_;
    bytes_read_ += bytes.size();
    return true;
}

bool ShaderDiskCache::Store(const Hash128& blob, const std::vector<u8>& answers, const StageInterface& iface,
                            const std::vector<u8>& binary) {
    if (!Enabled()) {
        return false;
    }
    NvnVk::Hitch::Scope hitch{"cache_store"};
    auto rec = std::make_shared<const std::vector<u8>>(EncodeCacheRecord(host_key_, blob, answers, iface, binary));
    std::string path = PathFor(blob, answers);
    {
        std::scoped_lock lock{io_->m};
        io_->pending[path] = rec;
    }
    const std::size_t bytes = rec->size() + path.size();
    const bool queued = writer_.Submit(
        [io = io_, path, rec] {
            if (const long delay = TestStoreDelayMs(); delay > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(delay));
            }
            std::error_code ec;
            fs::create_directories(fs::path(path).parent_path(), ec);
            // unique temp name per writer, then an atomic rename: concurrent sessions/readers never see a partial record
            static std::atomic<u64> counter{0};
            const std::string tmp = path + ".tmp" + std::to_string(counter++) + "." + std::to_string(::getpid());
            bool ok = false;
            if (std::FILE* f = std::fopen(tmp.c_str(), "wb")) {
                ok = std::fwrite(rec->data(), 1, rec->size(), f) == rec->size();
                ok = std::fclose(f) == 0 && ok;
                ok = ok && std::rename(tmp.c_str(), path.c_str()) == 0;
                if (!ok) {
                    std::remove(tmp.c_str());
                }
            }
            if (ok) {
                ++io->stores;
                io->bytes_written += rec->size();
            } else {
                ++io->store_failed;
                if (!io->failure_logged.exchange(true)) {
                    NVNVK_LOG_WARN("shader cache: cannot write %s (%s): records are not persisted (logged once)", path.c_str(),
                                   std::strerror(errno));
                }
            }
            io->ForgetPending(path, rec.get());
        },
        bytes);
    if (!queued) {
        ++io_->stores_dropped;
        io_->ForgetPending(path, rec.get());
        return false;
    }
    ++io_->stores_queued;
    return true;
}

bool ShaderDiskCache::Contains(const Hash128& blob, const std::vector<u8>& answers) const {
    if (!Enabled()) {
        return false;
    }
    const std::string path = PathFor(blob, answers);
    {
        std::scoped_lock lock{io_->m};
        if (io_->pending.contains(path)) {
            return true;
        }
    }
    std::error_code ec;
    return fs::exists(path, ec);
}

void ShaderDiskCache::Erase(const Hash128& blob, const std::vector<u8>& answers) {
    if (!Enabled()) {
        return;
    }
    std::string path = PathFor(blob, answers);
    {
        std::scoped_lock lock{io_->m};
        io_->pending.erase(path);
    }
    const std::size_t bytes = path.size();
    // queued after any store of the same record: the file ends up removed. Dropped (queue full): the bad record stays and the next
    // session's Load rejects it again.
    writer_.Submit(
        [io = io_, path = std::move(path)] {
            std::error_code ec;
            if (fs::remove(path, ec)) {
                ++io->erases;
            }
        },
        bytes);
}

void ShaderDiskCache::QueueStaleTempCleanup() {
    const auto started = fs::file_time_type::clock::now();
    writer_.Submit(
        [io = io_, root = root_, started] {
            const pid_t self = ::getpid();
            std::error_code ec;
            u64 removed = 0;
            for (fs::recursive_directory_iterator it{root, ec}, end; !ec && it != end; it.increment(ec)) {
                std::error_code e2;
                if (!it->is_regular_file(e2)) {
                    continue;
                }
                const std::string name = it->path().filename().string();
                const std::size_t tmp = name.find(".nvs.tmp");
                if (tmp == std::string::npos) {
                    continue;
                }
                // <record>.nvs.tmp<counter>.<pid>: a temp file of a live session (this one or a concurrent one) is in use
                const std::size_t dot = name.rfind('.');
                char* endp = nullptr;
                const long pid = dot > tmp ? std::strtol(name.c_str() + dot + 1, &endp, 10) : 0;
                bool stale;
                if (pid > 0 && endp && *endp == '\0') {
                    stale = pid != self && ::kill(static_cast<pid_t>(pid), 0) != 0 && errno == ESRCH;
                } else {
                    stale = it->last_write_time(e2) < started;
                }
                if (stale && fs::remove(it->path(), e2)) {
                    ++removed;
                }
            }
            io->stale_temp_removed += removed;
            if (removed != 0) {
                NVNVK_LOG_INFO("shader cache: removed %llu temp files left by killed sessions", static_cast<unsigned long long>(removed));
            }
        },
        root_.size());
}

bool ShaderDiskCache::Flush(std::chrono::milliseconds timeout) {
    return writer_.Flush(timeout);
}

void ShaderDiskCache::Close(std::chrono::milliseconds timeout) {
    const bool complete = writer_.Stop(timeout);
    if (!Enabled()) {
        return;
    }
    const ShaderCacheStats s = Stats();
    if (s.stores_dropped != 0 || !complete || s.store_failed != 0) {
        NVNVK_LOG_WARN("shader cache: %llu records written this session, %llu dropped (writer queue full: slow disk), %llu failed, %llu "
                       "abandoned at exit; the missing ones are translated again next time",
                       static_cast<unsigned long long>(s.stores), static_cast<unsigned long long>(s.stores_dropped),
                       static_cast<unsigned long long>(s.store_failed), static_cast<unsigned long long>(s.writer.abandoned));
    }
}

ShaderCacheStats ShaderDiskCache::Stats() const {
    ShaderCacheStats s;
    s.hits = hits_.load();
    s.misses = misses_.load();
    s.corrupt = corrupt_.load();
    s.bytes_read = bytes_read_.load();
    s.hits_from_queue = hits_from_queue_.load();
    s.loads = loads_.load();
    s.load_ms_total = static_cast<double>(load_us_total_.load()) / 1000.0;
    s.load_ms_max = static_cast<double>(load_us_max_.load()) / 1000.0;
    s.loads_over_10ms = loads_over_10ms_.load();
    s.stores_queued = io_->stores_queued.load();
    s.stores = io_->stores.load();
    s.stores_dropped = io_->stores_dropped.load();
    s.store_failed = io_->store_failed.load();
    s.erases = io_->erases.load();
    s.bytes_written = io_->bytes_written.load();
    s.stale_temp_removed = io_->stale_temp_removed.load();
    s.writer = writer_.Stats();
    return s;
}

} // namespace NvnVk::Shaders
