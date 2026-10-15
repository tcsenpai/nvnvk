// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// DirtySource backed by a WriteTracker range (the production source of "which pool pages did the CPU write").

#pragma once

#include <vector>

#include "texture/texture_content.h"
#include "texture/write_tracker.h"

namespace NvnVk::Tex {

/// All textures of one tracked pool range share one instance. Offsets are relative to the base of the registered range
/// (ContentDesc::dirty_base = offset of the texture storage inside the pool range).
class WriteTrackerSource final : public DirtySource {
public:
    explicit WriteTrackerSource(WriteTracker::RangeId range, WriteTracker& tracker = WriteTracker::Instance())
        : range_(range), tracker_(tracker) {}

    size_t PollRuns(u64 offset, u64 len, u64& cursor, std::vector<DirtyRun>& runs) override {
        thread_local std::vector<ByteRun> tmp;
        const size_t pages = tracker_.PollRuns(range_, offset, len, cursor, tmp);
        runs.clear();
        runs.reserve(tmp.size());
        for (const ByteRun& r : tmp) {
            runs.push_back({r.offset, r.len});
        }
        return pages;
    }
    void MarkDirty(u64 offset, u64 len) override { tracker_.MarkDirty(range_, offset, len); }

    [[nodiscard]] WriteTracker::RangeId Range() const { return range_; }

private:
    WriteTracker::RangeId range_;
    WriteTracker& tracker_;
};

} // namespace NvnVk::Tex
