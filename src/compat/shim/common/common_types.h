// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Stand-in for Eden's `common/common_types.h` for the VENDORED shader recompiler only (see ../../README.md). Never on an include path of
// a host that has its own `common/`.
#pragma once

#include <array>
#include <cstdint>
#include <type_traits>
#include <utility>

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using s8 = std::int8_t;
using s16 = std::int16_t;
using s32 = std::int32_t;
using s64 = std::int64_t;
using f32 = float;
using f64 = double;
using VAddr = u64;
using DAddr = u64;
using PAddr = u64;
using GPUVAddr = u64;
using u128 = std::array<std::uint64_t, 2>;
