// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Reference programs of the translator tests that more than one test file uses (the CPU translator tests and the GPU test that hands the
// translated SPIR-V to the Vulkan driver). All synthetic: written with sass_assembler.h, wrapped by synthetic_shader.h.

#pragma once

#include "program/program_abi.h"
#include "sass_assembler.h"
#include "synthetic_shader.h"

namespace nvn_test::programs {

/// Stores R0 through NVN storage buffer `slot` of a stage whose c[0] window starts at `window` (program_abi.h C0SsboWindowBase): loads
/// the buffer address (lo, hi) from c[0][window + 0x10 * slot] into R2:R3 like compiled NVN shaders do, then STG.E [R2 + offset], R0.
inline void StoreToSsbo(sass::Program& p, std::uint32_t window, std::uint32_t slot, std::int32_t offset = 0) {
    const std::uint32_t entry = window + NvnVk::Shaders::kC0SsboEntrySize * slot;
    p << sass::MovCbuf(2, sass::C(0, entry)) << sass::MovCbuf(3, sass::C(0, entry + 4)) << sass::Stg(2, 0, offset);
}

/// Compute (8x4x2): out[0] = (1.5 + u[4]) * (1.5 + u[4]) with u = NVN uniform buffer 0 (c[3]) and out = NVN storage buffer 0. The store
/// keeps the arithmetic alive (results nothing reads are removed by the recompiler).
inline ShaderBytes ComputeArithmeticStore() {
    using namespace sass;
    Program p;
    p << Mov32f(0, 1.5f) << FaddCbuf(0, 0, C(3, 0x10)) << Fmul(0, 0, 0);
    StoreToSsbo(p, NvnVk::Shaders::C0SsboWindowBase(NvnVk::Shaders::StageSlot::Compute), 0);
    p << Exit();
    return BuildCompute(p, {8, 4, 2});
}

/// Compute (8x4x2): out[0] = u6[0x20 / 4] where u6 = NVN uniform buffer binding `slot` read with LDG through its entry of the compute
/// uniform buffer table c[0][0x210 + 0x10 * slot] (bindings >= 5 have no hardware constant buffer in a compute launch), out = storage
/// buffer 0.
inline ShaderBytes ComputeUniformThroughC0(std::uint32_t slot) {
    using namespace sass;
    const std::uint32_t entry = NvnVk::Shaders::kC0ComputeUboTableBase + NvnVk::Shaders::kC0SsboEntrySize * slot;
    Program p{MovCbuf(4, C(0, entry)), MovCbuf(5, C(0, entry + 4)), Ldg(0, 4, 0x20)};
    StoreToSsbo(p, NvnVk::Shaders::C0SsboWindowBase(NvnVk::Shaders::StageSlot::Compute), 0);
    p << Exit();
    return BuildCompute(p, {8, 4, 2});
}

/// Compute (8x8x1): out[0] = imageSize(image slot `slot`).x, written as the compiler does it: TXQ on the image handle
/// c[2][0x120 + 8 * slot] (Maxwell has no surface size query), out = storage buffer 0.
inline ShaderBytes ComputeImageSizeQuery(std::uint32_t slot) {
    using namespace sass;
    Program p{TxqDimension(0, RZ, NvnVk::Shaders::kC2ImageBase + NvnVk::Shaders::kC2TextureStride * slot, 0x1)};
    StoreToSsbo(p, NvnVk::Shaders::C0SsboWindowBase(NvnVk::Shaders::StageSlot::Compute), 0);
    p << Exit();
    return BuildCompute(p, {8, 8, 1});
}

/// Fragment: constant colour (0.25, 0.5, 0.75, 0.6) to render target 0 (the alpha test specialisation applies to it).
inline ShaderBytes FragmentConstantColor() {
    using namespace sass;
    Program p{Mov32f(0, 0.25f), Mov32f(1, 0.5f), Mov32f(2, 0.75f), Mov32f(3, 0.6f), Exit()};
    return BuildGraphics(Sph::Fragment().ColorTarget(0, 0xF), p);
}

/// Fragment: colour = texture(slot at c[2][0x20 + 8 * slot], (0.25, 0.75)) * u[0], written to render target 0.
inline ShaderBytes FragmentTexturedColor(std::uint32_t slot) {
    using namespace sass;
    Program p;
    p << Mov32f(4, 0.25f) << Mov32f(5, 0.75f)
      << Tex(0, 4, NvnVk::Shaders::kC2TextureBase + NvnVk::Shaders::kC2TextureStride * slot) << FmulCbuf(0, 0, C(3, 0))
      << FmulCbuf(1, 1, C(3, 4)) << FmulCbuf(2, 2, C(3, 8)) << FmulCbuf(3, 3, C(3, 12)) << Exit();
    return BuildGraphics(Sph::Fragment().ColorTarget(0, 0xF), p);
}

/// Vertex: gl_Position = (in0.x + in0.y) in all four components; out1.x = in0.x.
inline ShaderBytes VertexAttributes() {
    using namespace sass;
    Program p{Ald(0, AttrGeneric(0, 0)), Ald(1, AttrGeneric(0, 1)), Fadd(2, 0, 1)};
    for (std::uint32_t c = 0; c < 4; ++c) {
        p << Ast(AttrPosition(c), 2);
    }
    p << Ast(AttrGeneric(1, 0), 0) << Exit();
    return BuildGraphics(Sph::Vertex().InputGeneric(0, 0x3).OutputPosition().OutputGeneric(1, 0x1), p);
}

} // namespace nvn_test::programs
