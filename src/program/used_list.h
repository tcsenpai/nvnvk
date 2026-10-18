// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Persistent list of the shader variants a draw/dispatch actually used in earlier sessions (blob hash + specialisation answers).
// The shader manager realises those first (prefetch priority) the moment the guest hands the blob over, so the first draw of a
// shader the game is known to use never waits for a compile. Text file, one line per variant: "<blob hash hex> <answers hex|->".
// Read at startup; new lines are appended on the shader cache's writer thread (Add runs on the draw path and never touches the disk).
// See docs/shader-translation.md "Shader stalls".

#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "nvn_vk_async_writer.h"
#include "program/program_abi.h"

namespace NvnVk::Shaders {

class UsedList {
public:
    /// `path` empty = in-memory only (nothing read or written). Appends run on `writer`.
    UsedList(std::string path, Io::AsyncWriter& writer);
    ~UsedList();

    /// Answer vectors recorded for `blob` in earlier sessions or this one (an empty vector = the default variant); null = unknown blob.
    /// The returned copy is a snapshot.
    [[nodiscard]] bool Find(const Hash128& blob, std::vector<std::vector<u8>>& answers) const;
    [[nodiscard]] bool Contains(const Hash128& blob) const;
    /// Records a used variant; queues one appended line when it is new. Returns true when it was new.
    bool Add(const Hash128& blob, const std::vector<u8>& answers);

    [[nodiscard]] std::size_t BlobCount() const;
    [[nodiscard]] std::size_t VariantCount() const;
    [[nodiscard]] std::size_t LoadedVariants() const { return loaded_; }
    /// New lines that could not be queued (writer queue full): those variants are not prefetched next session.
    [[nodiscard]] u64 Dropped() const { return dropped_.load(std::memory_order_relaxed); }

    struct AppendFile; ///< writer-thread state (the O_APPEND descriptor)

private:
    std::string path_;
    Io::AsyncWriter& writer_;
    std::shared_ptr<AppendFile> file_;
    mutable std::mutex mutex_;
    std::unordered_map<Hash128, std::vector<std::vector<u8>>, Hash128Hasher> map_;
    std::size_t loaded_{};
    std::size_t variants_{};
    std::atomic<u64> dropped_{0};
};

} // namespace NvnVk::Shaders
