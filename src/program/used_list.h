// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Persistent list of the shader variants a draw/dispatch actually used in earlier sessions (blob hash + specialisation answers).
// The shader manager realises those first (prefetch priority) the moment the guest hands the blob over, so the first draw of a
// shader the game is known to use never waits for a compile. Text file, one line per variant: "<blob hash hex> <answers hex|->".
// See docs/shader-translation.md "Shader stalls".

#pragma once

#include <cstdio>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "program/program_abi.h"

namespace NvnVk::Shaders {

class UsedList {
public:
    /// `path` empty = in-memory only (nothing read or written).
    explicit UsedList(std::string path);
    ~UsedList();

    /// Answer vectors recorded for `blob` in earlier sessions or this one (an empty vector = the default variant); null = unknown blob.
    /// The returned copy is a snapshot.
    [[nodiscard]] bool Find(const Hash128& blob, std::vector<std::vector<u8>>& answers) const;
    [[nodiscard]] bool Contains(const Hash128& blob) const;
    /// Records a used variant; appends one line to the file when it is new. Returns true when it was new.
    bool Add(const Hash128& blob, const std::vector<u8>& answers);

    [[nodiscard]] std::size_t BlobCount() const;
    [[nodiscard]] std::size_t VariantCount() const;
    [[nodiscard]] std::size_t LoadedVariants() const { return loaded_; }

private:
    std::string path_;
    mutable std::mutex mutex_;
    std::unordered_map<Hash128, std::vector<std::vector<u8>>, Hash128Hasher> map_;
    std::size_t loaded_{};
    std::size_t variants_{};
    std::FILE* out_{}; ///< append handle kept open (one write per new variant instead of fopen/fclose on the draw path); NVNVK_USEDLIST_REOPEN=1 = old
};

} // namespace NvnVk::Shaders
