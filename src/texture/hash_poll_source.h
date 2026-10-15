// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// DirtySource that needs no write tracker: the dirty pages of a pool are found by hashing them (the fallback for a pool the
// WriteTracker or the GuestWriteRegistry refused, so that the content of its textures is still maintained, only slower).
//
// Every PollRuns hashes the pages of the polled window and compares them with the hash stored by the last poll that looked at the
// page; a change gets a fresh sequence stamp, and a consumer (texture) sees a page as dirty when its stamp is newer than its
// cursor. This is the WriteTracker's cursor protocol with "written since" replaced by "content differs from what any consumer
// saw": a store that races with a hash is caught by the next poll (the hash then differs), a store between two polls changes the
// hash. Cost: one pass over the window per poll (~0.1 us per 4 KiB page from cache), no mprotect, no signals.

#pragma once

#include <atomic>
#include <bit>
#include <cstring>
#include <memory>
#include <vector>

#include "texture/texture_content.h"

namespace NvnVk::Tex {

class HashPollSource final : public DirtySource {
public:
    static constexpr u64 kPageShift = 12;
    static constexpr u64 kPage = u64{1} << kPageShift;

    /// `base` = host pointer of the pool memory (PollRuns offsets are relative to it), `size` bytes (multiple of 4096 expected;
    /// a partial last page is hashed over its existing bytes).
    HashPollSource(const unsigned char* base, u64 size)
        : base_(base), size_(size), pages_((size + kPage - 1) >> kPageShift), hash_(new std::atomic<u64>[pages_]()),
          stamp_(new std::atomic<u64>[pages_]()) {}

    size_t PollRuns(u64 offset, u64 len, u64& cursor, std::vector<DirtyRun>& runs) override {
        runs.clear();
        if (len == 0 || offset >= size_) {
            return 0;
        }
        len = std::min(len, size_ - offset);
        const u64 p0 = offset >> kPageShift;
        const u64 p1 = (offset + len + kPage - 1) >> kPageShift;
        const u64 old_cursor = cursor;
        size_t dirty_pages = 0;
        for (u64 p = p0; p < p1; ++p) {
            const u64 h = HashPage(p);
            u64 prev = hash_[p].load(std::memory_order_acquire);
            if (prev != h) {
                // another poll may race: whoever installs the hash draws the stamp
                if (hash_[p].compare_exchange_strong(prev, h, std::memory_order_acq_rel)) {
                    stamp_[p].store(seq_.fetch_add(1, std::memory_order_acq_rel) + 1, std::memory_order_release);
                }
            }
            u64 st = stamp_[p].load(std::memory_order_acquire);
            if (st == 0) {
                st = seq_.load(std::memory_order_acquire) + 1; // hash installed by a poll that has not stamped yet: dirty
            }
            if (st > old_cursor) {
                ++dirty_pages;
                const u64 b = std::max(p << kPageShift, offset);
                const u64 e = std::min((p + 1) << kPageShift, offset + len);
                if (!runs.empty() && runs.back().offset + runs.back().size == b) {
                    runs.back().size += e - b;
                } else {
                    runs.push_back({b, e - b});
                }
            }
        }
        cursor = seq_.load(std::memory_order_acquire);
        polled_pages_.fetch_add(p1 - p0, std::memory_order_relaxed);
        return dirty_pages;
    }

    void MarkDirty(u64 offset, u64 len) override {
        if (len == 0 || offset >= size_) {
            return;
        }
        len = std::min(len, size_ - offset);
        for (u64 p = offset >> kPageShift; p < (offset + len + kPage - 1) >> kPageShift; ++p) {
            hash_[p].store(0, std::memory_order_release); // the next poll sees a changed page
        }
    }

    [[nodiscard]] u64 PolledPages() const { return polled_pages_.load(std::memory_order_relaxed); }

private:
    u64 HashPage(u64 page) const {
        constexpr u64 kMul = 0x9E3779B97F4A7C15ull;
        constexpr u64 kMul2 = 0xC2B2AE3D27D4EB4Full;
        u64 a = 0x243F6A8885A308D3ull, b = 0x13198A2E03707344ull, c = 0xA4093822299F31D0ull, d = 0x082EFA98EC4E6C89ull;
        const unsigned char* p = base_ + (page << kPageShift);
        const u64 n = std::min<u64>(kPage, size_ - (page << kPageShift));
        u64 i = 0;
        for (; i + 32 <= n; i += 32) {
            u64 v[4];
            std::memcpy(v, p + i, 32);
            a = std::rotl(a ^ v[0], 29) * kMul;
            b = std::rotl(b ^ v[1], 29) * kMul;
            c = std::rotl(c ^ v[2], 29) * kMul;
            d = std::rotl(d ^ v[3], 29) * kMul;
        }
        for (; i < n; ++i) {
            a = std::rotl(a ^ p[i], 7) * kMul;
        }
        u64 h = (a ^ std::rotl(b, 17) ^ std::rotl(c, 34) ^ std::rotl(d, 51)) * kMul2;
        h ^= h >> 32;
        return h ? h : 1; // 0 = "no hash yet / invalidated"
    }

    const unsigned char* base_;
    u64 size_;
    u64 pages_;
    std::unique_ptr<std::atomic<u64>[]> hash_;
    std::unique_ptr<std::atomic<u64>[]> stamp_;
    std::atomic<u64> seq_{0};
    std::atomic<u64> polled_pages_{0};
};

} // namespace NvnVk::Tex
