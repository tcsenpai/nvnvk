// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Stand-in for Eden's `common/settings.h` for the VENDORED shader recompiler only (see ../../README.md): the four settings the
// recompiler reads (loop-safety checks, bloom fix, renderer debug, resolution scaling; 5 read sites), as plain values with the defaults
// nvnvk needs: no resolution scaling, no renderer debug, no bloom fix, loop safety checks on.
#pragma once

#include "common/common_types.h"

namespace Settings {

struct Flag {
    bool v{};
    constexpr bool GetValue() const { return v; }
    constexpr operator bool() const { return v; }
};

struct ResolutionScalingInfo {
    u32 up_scale{1};
    u32 down_shift{0};
    u32 up_factor{1};
    u32 down_factor{1};
    bool active{false};
    bool downscale{false};
};

struct Values {
    Flag disable_shader_loop_safety_checks{};
    Flag fix_bloom_effects{};
    Flag renderer_debug{};
    ResolutionScalingInfo resolution_info{};
};

inline Values values{};

} // namespace Settings
