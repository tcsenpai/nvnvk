// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Persistent cache of compiled shader objects: vkGetShaderBinaryDataEXT blobs plus the StageInterface of each translated stage,
// keyed by (blob hash, specialisation answers) inside a directory named after the host key (translator ABI + profile +
// driver shader-binary UUID/version, ShaderHostInfo::cache_key). A hit needs neither the translator nor the SPIR-V.
//
// Writes never run on the caller: Store/Erase queue the work on the cache's own low-priority writer thread (Io::AsyncWriter, bounded:
// a store that does not fit is dropped and counted, the shader is translated again in a later session). A record still waiting in the
// queue is served from memory by Load/Contains. Loads read on the caller (a shader worker), without updating the access time.

#pragma once

#include <atomic>
#include <chrono>
#include <memory>
#include <string>
#include <vector>

#include "nvn_vk_async_writer.h"
#include "program/program_abi.h"
#include "program/translator.h"

namespace NvnVk::Shaders {

struct ShaderCacheStats {
    u64 hits{}, misses{}, corrupt{}, bytes_read{};
    u64 hits_from_queue{};      ///< records served from memory while still waiting to be written
    u64 loads{};                ///< disk reads attempted (hits + misses that reached the filesystem)
    double load_ms_total{};
    double load_ms_max{};       ///< longest single disk read (open + read), on a shader worker
    u64 loads_over_10ms{};
    u64 stores_queued{};        ///< records handed to the writer
    u64 stores{};               ///< records written (renamed into place)
    u64 stores_dropped{};       ///< not written: the writer queue was full
    u64 store_failed{};         ///< write/rename failed (disk full, permissions)
    u64 erases{};
    u64 bytes_written{};
    u64 stale_temp_removed{};   ///< temp files of killed sessions removed at startup
    Io::WriterStats writer;
};

class ShaderDiskCache {
public:
    struct Record {
        StageInterface iface;
        std::vector<u8> binary;
    };

    /// `dir` empty disables the cache. Directory layout: <dir>/shaders/<host key>/<hh>/<blob hash>-<answers hash>.nvs
    /// `queue_bytes` bounds the records waiting for the writer (default NVNVK_SHADER_STORE_QUEUE_MB, 64 MiB).
    ShaderDiskCache(std::string dir, const Hash128& host_key, std::size_t queue_bytes = DefaultQueueBytes());
    /// Close(AsyncWriter::kDefaultStopTimeout).
    ~ShaderDiskCache();
    ShaderDiskCache(const ShaderDiskCache&) = delete;
    ShaderDiskCache& operator=(const ShaderDiskCache&) = delete;

    /// $NVNVK_CACHE_DIR, else $XDG_CACHE_HOME/nvnvk, else $HOME/.cache/nvnvk ("" when none resolves).
    [[nodiscard]] static std::string DefaultDirectory();
    [[nodiscard]] static std::size_t DefaultQueueBytes();

    [[nodiscard]] bool Enabled() const { return !root_.empty(); }
    [[nodiscard]] const std::string& Root() const { return root_; }
    [[nodiscard]] bool Load(const Hash128& blob, const std::vector<u8>& answers, Record& out);
    /// Encodes the record on the caller and queues the write; returns false when the queue was full (record dropped).
    bool Store(const Hash128& blob, const std::vector<u8>& answers, const StageInterface& iface, const std::vector<u8>& binary);
    /// Removes a record (rejected by the driver); queued like a store.
    void Erase(const Hash128& blob, const std::vector<u8>& answers);
    /// True when a record exists or is queued (not validated: a stale / corrupt one is detected and erased by Load at first use).
    [[nodiscard]] bool Contains(const Hash128& blob, const std::vector<u8>& answers) const;

    [[nodiscard]] std::string PathFor(const Hash128& blob, const std::vector<u8>& answers) const;

    /// Waits until every queued write ran (tests, tools); false on timeout.
    bool Flush(std::chrono::milliseconds timeout);
    /// Writes what is queued within `timeout`, then stops the writer (later stores are dropped). Never blocks longer than the timeout
    /// plus a short grace period, even when the disk is stuck. Idempotent.
    void Close(std::chrono::milliseconds timeout);

    [[nodiscard]] ShaderCacheStats Stats() const;
    /// The writer thread of this cache: the used-variants list appends through it too.
    [[nodiscard]] Io::AsyncWriter& Writer() { return writer_; }

    /// Test hook NVNVK_TEST_STORE_DELAY_MS=<ms>: every record write sleeps that long first (a disk that stalls each store).
    [[nodiscard]] static long TestStoreDelayMs();

    struct IoState; ///< shared with the writer thread (outlives the cache when a write is stuck at exit)

private:
    /// First launch with an empty cache: link/copy the records (+ used.list) of the first cache listed in $NVNVK_CACHE_SEED
    /// (colon separated <dir>s laid out like this one) that has a directory of the same host key. A cache of another driver or
    /// translator version has another key and is never used; records are checksummed and key-checked on load anyway.
    /// Runs once, at startup, only when the user configured a seed (cache.seed_dir) and the cache is empty.
    void SeedFromCompatibleDirs();
    /// Queued at startup: removes the temp files (<record>.tmp<n>.<pid>) that killed sessions left behind.
    void QueueStaleTempCleanup();

    std::string root_;
    Hash128 host_key_;
    std::shared_ptr<IoState> io_;
    std::atomic<u64> hits_{0}, misses_{0}, corrupt_{0}, bytes_read_{0}, hits_from_queue_{0}, loads_{0}, loads_over_10ms_{0};
    std::atomic<u64> load_us_total_{0}, load_us_max_{0};
    Io::AsyncWriter writer_; ///< last member: destroyed (stopped) first
};

/// Serialised record (exposed for tests).
[[nodiscard]] std::vector<u8> EncodeCacheRecord(const Hash128& host_key, const Hash128& blob, const std::vector<u8>& answers,
                                                const StageInterface& iface, const std::vector<u8>& binary);
[[nodiscard]] bool DecodeCacheRecord(std::span<const u8> bytes, const Hash128& host_key, const Hash128& blob,
                                     const std::vector<u8>& answers, ShaderDiskCache::Record& out);

} // namespace NvnVk::Shaders
