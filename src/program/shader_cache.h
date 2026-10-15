// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Persistent cache of compiled shader objects: vkGetShaderBinaryDataEXT blobs plus the StageInterface of each translated stage,
// keyed by (blob hash, specialisation answers) inside a directory named after the host key (translator ABI + profile +
// driver shader-binary UUID/version, ShaderHostInfo::cache_key). A hit needs neither the translator nor the SPIR-V.

#pragma once

#include <atomic>
#include <string>
#include <vector>

#include "program/program_abi.h"
#include "program/translator.h"

namespace NvnVk::Shaders {

class ShaderDiskCache {
public:
    struct Record {
        StageInterface iface;
        std::vector<u8> binary;
    };

    /// `dir` empty disables the cache. Directory layout: <dir>/shaders/<host key>/<hh>/<blob hash>-<answers hash>.nvs
    ShaderDiskCache(std::string dir, const Hash128& host_key);

    /// $NVNVK_CACHE_DIR, else $XDG_CACHE_HOME/nvnvk, else $HOME/.cache/nvnvk ("" when none resolves).
    [[nodiscard]] static std::string DefaultDirectory();

    [[nodiscard]] bool Enabled() const { return !root_.empty(); }
    [[nodiscard]] const std::string& Root() const { return root_; }
    [[nodiscard]] bool Load(const Hash128& blob, const std::vector<u8>& answers, Record& out);
    void Store(const Hash128& blob, const std::vector<u8>& answers, const StageInterface& iface,
               const std::vector<u8>& binary);
    /// Removes a record (rejected by the driver).
    void Erase(const Hash128& blob, const std::vector<u8>& answers);
    /// True when a record file exists (not validated: a stale / corrupt one is detected and erased by Load at first use).
    [[nodiscard]] bool Contains(const Hash128& blob, const std::vector<u8>& answers) const;

    [[nodiscard]] std::string PathFor(const Hash128& blob, const std::vector<u8>& answers) const;

    std::atomic<u64> hits{0}, misses{0}, stores{0}, corrupt{0}, bytes_written{0}, bytes_read{0};

private:
    /// First launch with an empty cache: link/copy the records (+ used.list) of the first cache listed in $NVNVK_CACHE_SEED
    /// (colon separated <dir>s laid out like this one) that has a directory of the same host key. A cache of another driver or
    /// translator version has another key and is never used; records are checksummed and key-checked on load anyway.
    void SeedFromCompatibleDirs();

    std::string root_;
    Hash128 host_key_;
};

/// Serialised record (exposed for tests).
[[nodiscard]] std::vector<u8> EncodeCacheRecord(const Hash128& host_key, const Hash128& blob, const std::vector<u8>& answers,
                                                const StageInterface& iface, const std::vector<u8>& binary);
[[nodiscard]] bool DecodeCacheRecord(std::span<const u8> bytes, const Hash128& host_key, const Hash128& blob,
                                     const std::vector<u8>& answers, ShaderDiskCache::Record& out);

} // namespace NvnVk::Shaders
