// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "nvnvk/guest_memory.h"

namespace NvnVk {

/// Binds the guest memory backend (done by Initialize from Host::Memory()). Must be called before any NVN function (the backend never owns it).
void SetGuestMemory(GuestMemory* memory);
[[nodiscard]] GuestMemory& Mem();

} // namespace NvnVk
