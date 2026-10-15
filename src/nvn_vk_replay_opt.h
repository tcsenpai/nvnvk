// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Replay throughput switches (docs/performance.md). NVNVK_REPLAY_OPT=<hex mask> selects which exact-equivalence optimisations of the
// replay path are active (default: all). =0 restores the previous behaviour of every one of them. Each bit only changes HOW the same
// Vulkan work is computed (host side), never WHAT is recorded.
#pragma once

#include "nvn_vk_env.h"
#include <cstdint>
#include <cstdlib>

namespace NvnVk {

enum ReplayOpt : std::uint32_t {
    kOptDescStage = 1u << 0,   ///< descriptor sets are built in cached memory and copied into the (write-combined) ring as whole lines
    kOptBindNoCopy = 1u << 1,  ///< state commands: no shared_ptr copies for bindings that did not change / only need a raw pointer
    kOptTexOnce = 1u << 2,     ///< textures sampled by a draw are resolved / pinned once per submission, not per draw and per stage
    kOptDynSkip = 1u << 3,     ///< SetupDrawState: skip rebuilding the dynamic state when none of its inputs changed
    kOptPrefetch = 1u << 5,    ///< software prefetch of the next commands of a list and of what the state commands point to
    kOptTexHint = 1u << 6,     ///< Texture -> backing entry hint (no hash lookup per NeedsUpdate)
    kOptClearLoad = 1u << 8,   ///< a full-target clear at the start of a pass becomes the attachment's loadOp CLEAR (default OFF: GPU experiment)
    kOptC0Skip = 1u << 7,      ///< c[0] block: none when the shader does not read it, the shared zero buffer when no storage buffer is bound
    kOptDescCache = 1u << 4,   ///< descriptor bytes of (view, sampler, layout) / (address, range) cached
    kOptDefault = 0xFFFFFFFFu & ~kOptClearLoad, ///< what NVNVK_REPLAY_OPT unset means
};

[[nodiscard]] inline std::uint32_t ReplayOptMask() {
    static const std::uint32_t mask = [] {
        const char* e = ::NvnVk::GetEnv("NVNVK_REPLAY_OPT");
        return e && *e ? static_cast<std::uint32_t>(std::strtoul(e, nullptr, 16)) : static_cast<std::uint32_t>(kOptDefault);
    }();
    return mask;
}

[[nodiscard]] inline bool ReplayOptOn(ReplayOpt bit) {
    return (ReplayOptMask() & bit) != 0;
}

} // namespace NvnVk
