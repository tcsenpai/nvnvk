// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Debug mode (environment NVNVK_CANARY=1): detects game-side corruption of / reliance on the bodies of NVN structs.
//
// The backend keeps all its state in host side tables keyed by the guest address of the NVN struct and never touches the
// struct body. In canary mode the first `extent` bytes of every struct (extent = what the real driver itself accesses,
// nvn_vk_real_sizes.h) are filled with a recognisable pattern when the struct is created (SetDefaults/Initialize) and
// verified at every later NVN call that receives that struct. A difference means that guest code wrote into the opaque
// struct (a copy, a field poke, a memset, a stack/heap overwrite): the side table is then out of sync with what the game
// believes, or the game is corrupting memory. Each (type, function) pair is reported once as an error, the totals at
// shutdown. Costs nothing when disabled.

#pragma once

#include "nvn_vk_real_sizes.h"

namespace NvnVk::Canary {

[[nodiscard]] bool Enabled();
/// Test hook: force the mode on/off regardless of the environment.
void SetEnabledForTesting(bool enabled);
/// Fill the struct body with the canary pattern (no-op unless enabled or the range is unmapped).
void Arm(u64 guest_addr, GuestType type);
/// Verify the body, report differences once per (type, fn), re-arm.
void Check(u64 guest_addr, GuestType type, const char* fn);
/// Verify one last time and forget (Finalize).
void Disarm(u64 guest_addr, GuestType type, const char* fn);
/// Number of corrupted-body detections so far.
[[nodiscard]] u64 Detections();
/// Logs the summary (also called from Runtime::Shutdown).
void LogSummary();

} // namespace NvnVk::Canary
