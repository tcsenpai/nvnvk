// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Feature usage counters of the draw/compute path: which topologies, blend modes, compute shaders, skipped draws ... the
// game actually exercises. Cheap enough to stay on in every run; printed as the "feature usage" section of StatsReport()
// (and so of NVNVK_NATIVE_REPORT). See docs/shader-translation.md.

#pragma once

#include <atomic>
#include <string>
#include <string_view>

#include "nvn_vk_types.h"

namespace NvnVk::Usage {

/// Adds `n` to the counter `key` (created on first use). Thread safe; one short mutex section.
void Add(std::string_view key, u64 n = 1);

/// Counter cell of `key` (registered on first use, stable for the life of the process). Counters bumped once per draw cache the
/// cell and do `slot->fetch_add(1, std::memory_order_relaxed)`: no string formatting, no lock, no map lookup on the hot path.
using Slot = std::atomic<u64>;
[[nodiscard]] Slot* GetSlot(std::string_view key);

/// Current value of a counter (0 if never touched).
[[nodiscard]] u64 Get(std::string_view key);

/// One line per counter, sorted by name: "name: count".
[[nodiscard]] std::string Report();

/// Name of an NVN draw primitive / blend equation / blend function / alpha function value (for counter keys).
[[nodiscard]] const char* PrimitiveName(u32 nvn_mode);
[[nodiscard]] const char* BlendEquationName(u32 nvn);
[[nodiscard]] const char* BlendFuncName(u32 nvn);
[[nodiscard]] const char* AlphaFuncName(u32 nvn);

} // namespace NvnVk::Usage
