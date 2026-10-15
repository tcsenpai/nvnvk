// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Synthetic NVN control section shared by the program tests (test_program_abi.cpp, the translator tests): a structurally valid
// section holding only the fields program_abi.h parses; everything else is zero. No shader of any game is involved.

#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include "program/program_abi.h"

namespace nvn_test {

/// `code_offset` 0x30 = graphics (SPH at data+0x30), anything else = compute (first instruction group at that offset).
/// `data_size` is the data section (incl. code), `const_size` the bytes of c[1], `code_size` the shader body bytes (graphics: counted
/// from the SPH, compute: from the first instruction). total size = data + align256(const).
inline std::vector<std::uint8_t> SyntheticCtl(std::uint32_t code_offset, std::uint32_t data_size, std::uint32_t const_size,
                                              std::uint32_t code_size, std::array<std::uint32_t, 3> workgroup = {8, 8, 1},
                                              std::uint32_t shared_size = 0) {
    namespace S = NvnVk::Shaders;
    std::vector<std::uint8_t> ctl(0x880);
    auto put = [&](std::uint32_t off, std::uint32_t v) { std::memcpy(ctl.data() + off, &v, 4); };
    put(0, S::kCtlMagic);
    put(S::kCtlSizeOffset, 0x880);
    put(S::kCtlCodeSizeOffset, code_size);
    put(S::kCtlConstSizeOffset, const_size);
    put(S::kCtlDataSizeOffset, data_size);
    put(S::kCtlTotalSizeOffset, data_size + ((const_size + 255) & ~255u));
    put(S::kCtlCodeOffsetOffset, code_offset);
    put(S::kCtlSharedSizeOffset, shared_size);
    put(S::kCtlWorkgroupOffset, workgroup[0]);
    put(S::kCtlWorkgroupOffset + 4, workgroup[1]);
    put(S::kCtlWorkgroupOffset + 8, workgroup[2]);
    return ctl;
}

} // namespace nvn_test
