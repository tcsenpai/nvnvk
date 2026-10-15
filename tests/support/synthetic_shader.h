// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Builders of complete synthetic NVN shader stages (control section + data section) around code written with sass_assembler.h:
//   * the graphics program header (SPH, 0x50 bytes at data+0x30): stage type, which attributes the stage reads/writes, which colour
//     outputs a fragment shader writes,
//   * the graphics data section (0x30 byte driver header, SPH, code) and the compute data section (code at 0x100),
//   * optional c[1] constants behind the data section,
//   * the control section (synthetic_ctl.h).
// Everything is generated from the structural fields the layer and the recompiler read; no captured shader is involved.

#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "program/program_abi.h"
#include "sass_assembler.h"
#include "synthetic_ctl.h"

namespace nvn_test {

/// Program header builder. Byte layout (offsets from the start of the 0x50 byte SPH), as the recompiler's Shader::ProgramHeader reads it
/// (shader_recompiler/program_header.h; tests/units/test_translator_sass.cpp checks this builder against that struct):
///   0x00..0x13  five common words; word 0: bits 4..0 SPH type, 9..5 version, 13..10 shader type (1 VertexB, 2 TessControl, 3 TessEval,
///               4 Geometry, 5 Pixel), 20..17 SASS version
///   0x14..0x4f  stage specific map (15 words):
///     vertex/tessellation/geometry:  +3 imap system B, +4..+19 imap generic vectors (one nibble per generic, bit c = component c),
///                                    +33 omap system B (bit 4..7 = position x..w, bit 3 = point size), +34..+49 omap generic vectors
///     pixel:                         +3 imap system B, +4..+35 imap generic (32 bytes: 2 bits per component, PixelImap), +52 omap
///                                    target mask (4 bits per render target, bit c = component c), +56 omap flags (bit 0 sample mask,
///                                    bit 1 depth)
class Sph {
public:
    enum class Type : std::uint32_t { VertexB = 1, TessControl = 2, TessEval = 3, Geometry = 4, Pixel = 5 };
    enum class PixelImap : std::uint8_t { Unused = 0, Constant = 1, Perspective = 2, ScreenLinear = 3 };

    explicit Sph(Type type) : type_(type) {
        // SPH type 1 (vertex/tessellation/geometry) or 2 (pixel), version 3, SASS version 1: the values the open-source nouveau driver emits
        // (from memory; the recompiler and the layer only read the shader type).
        const std::uint32_t sph_type = type == Type::Pixel ? 2u : 1u;
        Word(0, sph_type | (3u << 5) | (static_cast<std::uint32_t>(type) << 10) | (1u << 17));
    }

    static Sph Vertex() { return Sph{Type::VertexB}; }
    static Sph Fragment() { return Sph{Type::Pixel}; }

    /// vertex/geometry/tessellation stages: the stage stores gl_Position (all four components).
    Sph& OutputPosition() {
        bytes_[kVtgBase + 33] |= 0xF0;
        return *this;
    }
    /// Generic output vector `index` (attribute 0x80 + 16 index): components of `mask` (bit c = component c) are written.
    Sph& OutputGeneric(unsigned index, unsigned mask) {
        Nibble(kVtgBase + 34, index, mask);
        return *this;
    }
    /// Generic input vector `index` of a vertex stage: components of `mask` are read.
    Sph& InputGeneric(unsigned index, unsigned mask) {
        Nibble(kVtgBase + 4, index, mask);
        return *this;
    }
    /// Pixel stage: generic input `index` is interpolated with `mode` for the components of `mask`.
    Sph& PixelInput(unsigned index, unsigned mask, PixelImap mode = PixelImap::Perspective) {
        for (unsigned c = 0; c < 4; ++c) {
            if (mask & (1u << c)) {
                bytes_[kPsBase + 4 + index] |= static_cast<std::uint8_t>(static_cast<unsigned>(mode) << (2 * c));
            }
        }
        return *this;
    }
    /// Pixel stage: render target `rt` receives the components of `mask` (the EXIT of the shader reads R0.. in this order, see below).
    Sph& ColorTarget(unsigned rt, unsigned mask) {
        std::uint32_t target = 0;
        std::memcpy(&target, bytes_.data() + kPsBase + 52, 4);
        target |= (mask & 0xF) << (4 * rt);
        std::memcpy(bytes_.data() + kPsBase + 52, &target, 4);
        return *this;
    }
    Sph& DepthOutput() {
        bytes_[kPsBase + 56] |= 2;
        return *this;
    }

    [[nodiscard]] Type GetType() const { return type_; }
    [[nodiscard]] const std::array<std::uint8_t, 0x50>& Bytes() const { return bytes_; }

    static constexpr unsigned kVtgBase = 0x14;
    static constexpr unsigned kPsBase = 0x14;

private:
    void Word(unsigned index, std::uint32_t value) { std::memcpy(bytes_.data() + 4 * index, &value, 4); }
    void Nibble(unsigned base, unsigned index, unsigned mask) {
        bytes_[base + index / 2] |= static_cast<std::uint8_t>((mask & 0xF) << ((index % 2) * 4));
    }
    Type type_;
    std::array<std::uint8_t, 0x50> bytes_{};
};

/// One stage as the game hands it to nvnProgramSetShaders: control and data section bytes.
struct ShaderBytes {
    std::vector<std::uint8_t> ctl;
    std::vector<std::uint8_t> data; ///< data section followed by the c[1] constants (control: total size)

    /// MakeBlob of the two sections; nullptr + `error` when the ABI parser rejects them.
    [[nodiscard]] std::shared_ptr<NvnVk::Shaders::ShaderBlob> Blob(std::string* error = nullptr) const {
        return NvnVk::Shaders::MakeBlob(data, ctl, error);
    }
};

namespace detail {
inline std::uint32_t AlignUp(std::uint32_t v, std::uint32_t a) { return (v + a - 1) & ~(a - 1); }
inline void AppendConstants(std::vector<std::uint8_t>& data, std::uint32_t data_size, std::span<const std::uint8_t> c1) {
    data.resize(data_size + AlignUp(static_cast<std::uint32_t>(c1.size()), 256));
    if (!c1.empty()) {
        std::memcpy(data.data() + data_size, c1.data(), c1.size());
    }
}
} // namespace detail

/// Graphics stage: data = 0x30 byte driver header (zero), SPH, code groups; padded to 0x100. `c1` = static constants (c[1]).
/// The code size of the control section counts from the SPH (program_abi.h kCtlCodeSizeOffset).
inline ShaderBytes BuildGraphics(const Sph& sph, const sass::Program& program, std::span<const std::uint8_t> c1 = {}) {
    namespace S = NvnVk::Shaders;
    ShaderBytes out;
    const std::uint32_t code_bytes = static_cast<std::uint32_t>(program.ByteSize());
    const std::uint32_t code_size = S::kSphSize + code_bytes;
    const std::uint32_t data_size = detail::AlignUp(S::kGraphicsCodeOffset + code_size, 0x100);
    out.ctl = SyntheticCtl(S::kGraphicsCodeOffset, data_size, static_cast<std::uint32_t>(c1.size()), code_size);
    out.data.assign(data_size, 0);
    std::memcpy(out.data.data() + S::kGraphicsCodeOffset, sph.Bytes().data(), S::kSphSize);
    const std::vector<std::uint8_t> code = program.Bytes();
    std::memcpy(out.data.data() + S::kGraphicsCodeOffset + S::kSphSize, code.data(), code.size());
    detail::AppendConstants(out.data, data_size, c1);
    return out;
}

/// Compute stage: data = 0x100 bytes (zero) then the code groups, padded to 0x100.
inline ShaderBytes BuildCompute(const sass::Program& program, std::array<std::uint32_t, 3> workgroup = {8, 8, 1},
                                std::uint32_t shared_size = 0, std::span<const std::uint8_t> c1 = {}) {
    ShaderBytes out;
    constexpr std::uint32_t kCodeOffset = 0x100;
    const std::uint32_t code_size = static_cast<std::uint32_t>(program.ByteSize());
    const std::uint32_t data_size = detail::AlignUp(kCodeOffset + code_size, 0x100);
    out.ctl = SyntheticCtl(kCodeOffset, data_size, static_cast<std::uint32_t>(c1.size()), code_size, workgroup, shared_size);
    out.data.assign(data_size, 0);
    const std::vector<std::uint8_t> code = program.Bytes();
    std::memcpy(out.data.data() + kCodeOffset, code.data(), code.size());
    detail::AppendConstants(out.data, data_size, c1);
    return out;
}

} // namespace nvn_test

namespace nvn_test {

/// Declares a stream-out buffer in the control section of a graphics stage (field positions as documented in program_abi.h, written
/// here independently of the kCtlXfb* constants): buffer `buffer` (0..3) captures generic output vector `generic`, components x..,
/// `components` of them (1..4), `components * 4` bytes per vertex.
inline void AddTransformFeedback(ShaderBytes& shader, unsigned buffer, unsigned generic, unsigned components) {
    const std::uint32_t vector = 0x20 + generic;
    std::memcpy(shader.ctl.data() + 0x0dc + 0x80 * buffer, &vector, 4);
    std::memcpy(shader.ctl.data() + 0x4dc + 0x80 * buffer, &components, 4);
    const std::uint16_t stride = static_cast<std::uint16_t>(components * 4);
    std::memcpy(shader.ctl.data() + 0x6dc + 2 * buffer, &stride, 2);
    shader.ctl[0x6e8 + buffer] = 1;
}

} // namespace nvn_test
