// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Where the layer keeps the state of the NVN builder structs (device, queue, memory pool, buffer, texture, sampler builders).
//
//   SideTable  host copy keyed by the guest address (nvn_vk_struct_table.h). Cannot follow a guest memcpy of the builder.
//   Body       the state lives in the guest struct itself, in the layer's encoding (nvn_vk_builder_codec.h), within the bytes
//              the real driver writes (its measured extent). A copy of the bytes carries the state, as with the real driver.
//
// Body mode is only chosen automatically for an NVN SDK whose builder extents were measured on its real driver
// (kMeasuredBuilderSdks in nvn_vk_real_sizes.h; the host reports the SDK in Config::nvn_sdk_version). Environment
// NVNVK_BUILDER_STATE=sidetable|body|auto overrides (body on an unmeasured SDK is allowed but logged as a warning). Window and
// event builders, state objects and texture views always use side tables (their state does not fit the real struct).

#pragma once

#include <optional>
#include <string>

#include "nvn_vk_real_sizes.h"

namespace NvnVk::BuilderState {

enum class Mode : u8 { SideTable, Body };

/// Decides the mode (Initialize): environment, then the SDK version the host found ("" = unknown).
void Configure(const std::string& nvn_sdk_version);
[[nodiscard]] Mode Current();
[[nodiscard]] const char* Name(Mode mode);
/// Test hook: force a mode (nullopt: back to the configured one).
void SetModeForTesting(std::optional<Mode> mode);

/// A builder used by a non-SetDefaults/SetDevice function whose body holds no valid encoding: the game hand-built it or it
/// was never initialised. Logged once per function; the call continues with zero values.
void ReportMissingBody(GuestType type, u64 addr, const char* fn);
/// The body of a builder is not mapped guest memory (logged once per function).
void ReportUnmapped(GuestType type, u64 addr, const char* fn);

} // namespace NvnVk::BuilderState
