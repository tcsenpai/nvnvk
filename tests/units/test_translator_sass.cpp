// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Translator tests on SYNTHETIC Maxwell programs: SASS written with the in-test assembler (tests/support/sass_assembler.h), wrapped into
// NVN control/data sections (tests/support/synthetic_shader.h), translated by the layer's own TranslateStage (translator.cpp,
// nvn_environment.cpp) with the shader recompiler, and checked on three levels:
//   * the assembler against the recompiler's decoder (opcode identity + operand fields, group/control word layout);
//   * the StageInterface the draw path reads (UBO / SSBO / texture slots, answers, masks, workgroup);
//   * the SPIR-V itself (descriptor sets and bindings after PatchSpirvDescriptors, image types, operations), validated structurally
//     and, when spirv-val is installed, by spirv-val.
// No byte of a game's shader is used. docs/testing.md describes how to add a program.

#include <algorithm>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#include "shader_recompiler/frontend/maxwell/decode.h"
#include "shader_recompiler/frontend/maxwell/instruction.h"
#include "shader_recompiler/frontend/maxwell/location.h"
#include "shader_recompiler/program_header.h"
#include "synthetic_programs.h"
#include "translator_testing.h"

namespace S = NvnVk::Shaders;
namespace sass = nvn_test::sass;
namespace sp = nvn_test::spirv;
using nvn_test::BuildCompute;
using nvn_test::BuildGraphics;
using nvn_test::ShaderBytes;
using nvn_test::Sph;
using nvn_test::Translate;
using nvn_test::Translation;
using nvn_test::programs::StoreToSsbo;
using Shader::Maxwell::Opcode;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

namespace {

u64 Bits(u64 word, unsigned pos, unsigned width) { return (word >> pos) & ((1ull << width) - 1); }

const S::StageInterface::Ubo* FindUbo(const S::StageInterface& iface, u32 cbuf) {
    for (const auto& u : iface.ubos) {
        if (u.cbuf == cbuf) {
            return &u;
        }
    }
    return nullptr;
}

bool HasQuery(const S::StageInterface& iface, S::QueryKind kind, u32 slot) {
    for (const S::QueryId& q : iface.queries) {
        if (q.kind == kind && q.slot == slot) {
            return true;
        }
    }
    return false;
}

/// The answers of the texture / image / attribute queries (every fragment shader writing render target 0 also carries the five alpha
/// test queries, checked by the alpha test tests).
std::vector<std::uint8_t> NonAlphaAnswers(const S::StageInterface& iface) {
    std::vector<std::uint8_t> out;
    for (std::size_t k = 0; k < iface.queries.size(); ++k) {
        if (iface.queries[k].kind != S::QueryKind::AlphaTest) {
            out.push_back(iface.answers[k]);
        }
    }
    return out;
}

/// Exactly the five alpha test queries (function + four reference bytes), nothing else.
bool OnlyAlphaQueries(const S::StageInterface& iface) {
    if (iface.queries.size() != S::kAlphaQueryCount) {
        return false;
    }
    for (std::uint8_t slot = 0; slot < S::kAlphaQueryCount; ++slot) {
        if (!HasQuery(iface, S::QueryKind::AlphaTest, slot)) {
            return false;
        }
    }
    return true;
}

bool Contains(const std::string& text, const char* needle) { return text.find(needle) != std::string::npos; }

/// Fragment shader writing render target 0 (x, y, z, w = R0..R3) from `insns` (EXIT appended).
ShaderBytes FragmentColor(std::initializer_list<u64> insns, const Sph& sph = Sph::Fragment().ColorTarget(0, 0xF)) {
    sass::Program p(insns);
    p << sass::Exit();
    return BuildGraphics(sph, p);
}

/// Compute shader (8x4x2 threads) from `insns` (EXIT appended).
ShaderBytes Compute(std::initializer_list<u64> insns) {
    sass::Program p(insns);
    p << sass::Exit();
    return BuildCompute(p, {8, 4, 2});
}

constexpr u32 TexOffset(u32 slot) { return S::kC2TextureBase + S::kC2TextureStride * slot; } // c[2][0x20 + 8 * slot]

} // namespace

// ---------------------------------------------------------------------------------------------------------------------------
// The assembler against the recompiler's decoder
// ---------------------------------------------------------------------------------------------------------------------------
TEST(SassEncodingsDecodeBack) {
    using namespace sass;
    struct Case {
        const char* what;
        u64 word;
        Opcode opcode;
    };
    const Case cases[] = {
        {"EXIT", Exit(), Opcode::EXIT},
        {"NOP", Nop(), Opcode::NOP},
        {"MOV R1, R2", Mov(1, 2), Opcode::MOV_reg},
        {"MOV R1, c[3][0x10]", MovCbuf(1, C(3, 0x10)), Opcode::MOV_cbuf},
        {"MOV32I R1, 1.5", Mov32f(1, 1.5f), Opcode::MOV32I},
        {"FADD R4, R5, R6", Fadd(4, 5, 6), Opcode::FADD_reg},
        {"FADD R4, R5, c[3][0x20]", FaddCbuf(4, 5, C(3, 0x20)), Opcode::FADD_cbuf},
        {"FADD32I R4, R5, 2.0", Fadd32f(4, 5, 2.0f), Opcode::FADD32I},
        {"FMUL R4, R5, R6", Fmul(4, 5, 6), Opcode::FMUL_reg},
        {"FMUL R4, R5, c[3][0x20]", FmulCbuf(4, 5, C(3, 0x20)), Opcode::FMUL_cbuf},
        {"FMUL32I R4, R5, 2.0", Fmul32f(4, 5, 2.0f), Opcode::FMUL32I},
        {"FFMA R4, R5, R6, R7", Ffma(4, 5, 6, 7), Opcode::FFMA_reg},
        {"FFMA R4, R5, c[3][0x20], R7", FfmaCbuf(4, 5, C(3, 0x20), 7), Opcode::FFMA_cr},
        {"IADD R4, R5, R6", Iadd(4, 5, 6), Opcode::IADD_reg},
        {"IADD32I R4, R5, 0x1234", Iadd32i(4, 5, 0x1234), Opcode::IADD32I},
        {"S2R R3, SR_TID_X", S2r(3, kSrTidX), Opcode::S2R},
        {"LDC R3, c[4][0x30]", Ldc(3, RZ, 4, 0x30), Opcode::LDC},
        {"LDG.E R4, [R2+8]", Ldg(4, 2, 8), Opcode::LDG},
        {"STG.E [R2+8], R4", Stg(2, 4, 8), Opcode::STG},
        {"ALD R1, a[generic 2.y]", Ald(1, AttrGeneric(2, 1)), Opcode::ALD},
        {"AST a[position.w], R3", Ast(AttrPosition(3), 3), Opcode::AST},
        {"IPA R1, a[generic 1.x]", Ipa(1, AttrGeneric(1, 0)), Opcode::IPA},
        {"TEX R0, R4, c[2][0x38]", Tex(0, 4, 0x38), Opcode::TEX},
        {"TEX.B R0, R4, R6", TexBindless(0, 4, 6), Opcode::TEX_b},
        {"TXQ R0, RZ, c[2][0x38]", TxqDimension(0, RZ, 0x38), Opcode::TXQ},
    };
    for (const Case& c : cases) {
        INFO(c.what << " = 0x" << std::hex << c.word);
        CHECK(Shader::Maxwell::Decode(c.word) == c.opcode);
        // every instruction the assembler emits is unconditional: guard predicate PT, not negated
        const Shader::Maxwell::Instruction insn{c.word};
        CHECK_EQ(insn.Pred().index, 7u);
        CHECK(!insn.Pred().negated);
    }

    // words every Maxwell shader contains (the same bytes in any disassembly of sm_5x code)
    CHECK_EQ(Exit(), 0xE30000000007000Full);
    CHECK_EQ(Nop(), 0x50B0000000070F00ull);

    // operand fields at the positions the recompiler's instruction translators read (frontend/maxwell/translate/impl/*.cpp)
    {
        const u64 w = Fadd(4, 5, 6);
        CHECK_EQ(Bits(w, 0, 8), 4u);
        CHECK_EQ(Bits(w, 8, 8), 5u);
        CHECK_EQ(Bits(w, 20, 8), 6u);
    }
    {
        const u64 w = MovCbuf(9, C(3, 0x14));
        CHECK_EQ(Bits(w, 0, 8), 9u);
        CHECK_EQ(Bits(w, 20, 14), 0x14u / 4);
        CHECK_EQ(Bits(w, 34, 5), 3u);
        CHECK_EQ(Bits(w, 39, 4), 0xFu);
    }
    {
        const u64 w = Mov32f(7, 1.5f);
        CHECK_EQ(Bits(w, 0, 8), 7u);
        CHECK_EQ(Bits(w, 12, 4), 0xFu);
        CHECK_EQ(Bits(w, 20, 32), u64{0x3FC00000});
    }
    {
        const u64 w = Ffma(4, 5, 6, 7);
        CHECK_EQ(Bits(w, 0, 8), 4u);
        CHECK_EQ(Bits(w, 8, 8), 5u);
        CHECK_EQ(Bits(w, 20, 8), 6u);
        CHECK_EQ(Bits(w, 39, 8), 7u);
    }
    {
        const u64 w = Stg(2, 4, 0x10);
        CHECK_EQ(Bits(w, 0, 8), 4u);  // data register
        CHECK_EQ(Bits(w, 8, 8), 2u);  // address register pair R2:R3
        CHECK_EQ(Bits(w, 20, 24), 0x10u);
        CHECK_EQ(Bits(w, 45, 1), 1u); // .E
        CHECK_EQ(Bits(w, 48, 3), 4u); // 32 bit
        CHECK_EQ(Bits(Ldg(4, 2, -8), 20, 24), 0xFFFFF8u); // 24 bit two's complement
    }
    {
        const u64 w = Ldc(3, RZ, 4, 0x30);
        CHECK_EQ(Bits(w, 8, 8), 255u);
        CHECK_EQ(Bits(w, 20, 16), 0x30u);
        CHECK_EQ(Bits(w, 36, 5), 4u);
        CHECK_EQ(Bits(w, 44, 2), 0u); // default addressing mode
        CHECK_EQ(Bits(w, 48, 3), 4u); // 32 bit
    }
    {
        const u64 w = Ald(1, AttrGeneric(2, 1));
        CHECK_EQ(Bits(w, 20, 10), 0xA4u);                // 0x80 + 16 * 2 + 4: the recompiler's attribute index is this / 4
        CHECK_EQ(Bits(w, 8, 8), 255u);                   // no relative register
        CHECK_EQ(Bits(Ipa(1, AttrGeneric(1, 0)), 30, 8), 0x90u / 4);
    }
    {
        const u64 w = Tex(0, 4, TexOffset(3), sass::TexKind::k3D, 0x7);
        CHECK_EQ(Bits(w, 8, 8), 4u);
        CHECK_EQ(Bits(w, 28, 3), 4u);                // 3D
        CHECK_EQ(Bits(w, 31, 4), 0x7u);              // component mask
        CHECK_EQ(Bits(w, 36, 13), TexOffset(3) / 4); // c[2] byte offset / 4
        CHECK_EQ(Bits(w, 51, 3), 7u);                // no sparse predicate (PT)
    }
    {
        const u64 w = TexBindless(8, 4, 6, sass::TexKind::kCube, 0xF, sass::TexLod::LZ);
        CHECK_EQ(Bits(w, 20, 8), 6u); // handle register
        CHECK_EQ(Bits(w, 28, 3), 6u); // cube
        CHECK_EQ(Bits(w, 37, 3), 1u); // LZ
    }
    {
        const u64 w = TxqDimension(2, RZ, TexOffset(4), 0x3);
        CHECK_EQ(Bits(w, 22, 3), 1u); // DIMENSION query
        CHECK_EQ(Bits(w, 36, 13), TexOffset(4) / 4);
    }
    // a value that does not fit its field is a test bug, not a silent truncation
    CHECK_THROWS(Mov32i(256, 0));
    CHECK_THROWS(MovCbuf(0, C(18 + 14, 0)));
    CHECK_THROWS(MovCbuf(0, C(3, 2)));
}

TEST(SassProgramGroupLayout) {
    using namespace sass;
    // Maxwell code = groups of [control word, 3 instructions]
    const Program p{Mov32f(0, 1.0f), Mov32f(1, 2.0f), Fadd(2, 0, 1), Mov32f(3, 4.0f), Exit()};
    CHECK_EQ(p.InstructionCount(), 5u);
    CHECK_EQ(p.ByteSize(), 64u);
    const std::vector<u64> q = p.Qwords();
    REQUIRE(q.size() == 8);
    CHECK_EQ(q[0], kSchedWord);
    CHECK_EQ(q[4], kSchedWord);
    for (unsigned slot = 0; slot < 3; ++slot) {
        CHECK_EQ(Bits(kSchedWord, 21 * slot, 21), kSchedSlot);
    }
    CHECK_EQ(Bits(kSchedWord, 63, 1), 0u);
    CHECK_EQ(q[1], p.Instructions()[0]);
    CHECK_EQ(q[3], p.Instructions()[2]);
    CHECK_EQ(q[5], p.Instructions()[3]);
    CHECK_EQ(q[6], p.Instructions()[4]);
    CHECK_EQ(q[7], Nop()); // the unused slot of the last group
    CHECK_EQ(p.Bytes().size(), 64u);

    // Where the recompiler looks for instruction k: Location skips every fourth qword (the control word), so the k-th instruction of a
    // graphics shader sits at 0x80 + 32 * (k / 3) + 8 + 8 * (k % 3) (SPH ends at 0x80, which is 32-byte aligned).
    const ShaderBytes graphics = BuildGraphics(Sph::Fragment(), p);
    Shader::Maxwell::Location loc{0x80};
    for (unsigned k = 0; k < 5; ++k) {
        const u32 offset = 0x80 + 32 * (k / 3) + 8 + 8 * (k % 3);
        INFO("instruction " << k);
        CHECK_EQ(loc.Offset(), offset);
        u64 word = 0;
        std::memcpy(&word, graphics.data.data() + offset, 8);
        CHECK_EQ(word, p.Instructions()[k]);
        loc = loc + 1;
    }
    // compute: code at 0x100 (control word), first instruction at 0x108
    const ShaderBytes compute = BuildCompute(p);
    Shader::Maxwell::Location cloc{0x100};
    CHECK_EQ(cloc.Offset(), 0x108u);
    u64 first = 0;
    std::memcpy(&first, compute.data.data() + 0x108, 8);
    CHECK_EQ(first, p.Instructions()[0]);
}

TEST(SassSphBuilderMatchesProgramHeader) {
    // the builder's byte layout, read back through the recompiler's own Shader::ProgramHeader
    const Sph v = Sph::Vertex().InputGeneric(0, 0x7).OutputPosition().OutputGeneric(1, 0x3).OutputGeneric(2, 0xF);
    Shader::ProgramHeader h{};
    static_assert(sizeof(h) == 0x50);
    std::memcpy(&h, v.Bytes().data(), sizeof(h));
    CHECK_EQ(h.common0.shader_type.Value(), 1u);
    CHECK_EQ(h.common0.sph_type.Value(), 1u);
    CHECK_EQ(h.common0.version.Value(), 3u);
    CHECK_EQ(h.vtg.omap_systemb.position_x.Value(), 1u);
    CHECK_EQ(h.vtg.omap_systemb.position_w.Value(), 1u);
    CHECK_EQ(h.vtg.omap_systemb.point_size.Value(), 0u);
    const auto in0 = h.vtg.InputGeneric(0);
    CHECK((in0[0] && in0[1] && in0[2] && !in0[3]));
    const auto out1 = h.vtg.OutputGeneric(1);
    CHECK((out1[0] && out1[1] && !out1[2] && !out1[3]));
    const auto out2 = h.vtg.OutputGeneric(2);
    CHECK((out2[0] && out2[1] && out2[2] && out2[3]));
    const auto out0 = h.vtg.OutputGeneric(0);
    CHECK((!out0[0] && !out0[1] && !out0[2] && !out0[3]));

    const Sph f = Sph::Fragment().ColorTarget(0, 0xF).ColorTarget(2, 0x3).DepthOutput().PixelInput(3, 0x5, Sph::PixelImap::Constant);
    std::memcpy(&h, f.Bytes().data(), sizeof(h));
    CHECK_EQ(h.common0.shader_type.Value(), 5u);
    CHECK_EQ(h.common0.sph_type.Value(), 2u);
    CHECK(h.ps.HasOutputComponents(0));
    CHECK(!h.ps.HasOutputComponents(1));
    const auto rt2 = h.ps.EnabledOutputComponents(2);
    CHECK((rt2[0] && rt2[1] && !rt2[2] && !rt2[3]));
    CHECK_EQ(h.ps.omap.depth.Value(), 1u);
    CHECK_EQ(h.ps.omap.sample_mask.Value(), 0u);
    const auto map3 = h.ps.GenericInputMap(3);
    CHECK((map3[0] == Shader::PixelImap::Constant && map3[1] == Shader::PixelImap::Unused && map3[2] == Shader::PixelImap::Constant &&
           map3[3] == Shader::PixelImap::Unused));
    CHECK(h.ps.IsGenericVectorActive(3));
    CHECK(!h.ps.IsGenericVectorActive(2));
}

// ---------------------------------------------------------------------------------------------------------------------------
// EXIT-only programs of every stage
// ---------------------------------------------------------------------------------------------------------------------------
TEST(TranslatorExitOnlyCompute) {
    const sass::Program p{sass::Exit()};
    const Translation t = Translate(BuildCompute(p, {8, 4, 2}, 0x400));
    REQUIRE(t.Ok());
    const S::StageInterface& i = t.stage->iface;
    CHECK(i.stage == S::StageSlot::Compute);
    CHECK((i.workgroup == std::array<u32, 3>{8, 4, 2}));
    CHECK_EQ(i.shared_memory_size, 0x400u);
    CHECK(i.ubos.empty() && i.ssbos.empty() && i.textures.empty() && i.images.empty());
    CHECK(i.queries.empty() && i.answers.empty());
    CHECK_EQ(i.vertex_input_mask, 0u);
    CHECK_EQ(i.fragment_color_mask, 0u);
    CHECK_EQ(i.generic_loads, 0u);
    CHECK_EQ(i.generic_stores, 0u);
    CHECK_EQ(i.c1_bytes, 0u);
    CHECK_EQ(t.report.execution_model, static_cast<int>(sp::ExecutionModel::GLCompute));
    CHECK(t.report.has_local_size);
    CHECK((t.report.local_size == std::array<u32, 3>{8, 4, 2}));
    CHECK(t.report.descriptors.empty());
}

TEST(TranslatorExitOnlyFragment) {
    {
        // no colour output declared: EXIT writes nothing
        const Translation t = Translate(BuildGraphics(Sph::Fragment(), sass::Program{sass::Exit()}));
        REQUIRE(t.Ok());
        CHECK(t.stage->iface.stage == S::StageSlot::Fragment);
        CHECK_EQ(t.stage->iface.fragment_color_mask, 0u);
        CHECK(!t.stage->iface.fragment_writes_depth);
        CHECK(!t.stage->iface.fragment_uses_demote);
        CHECK_EQ(t.stage->iface.generic_loads, 0u);
        CHECK(t.stage->iface.ubos.empty() && t.stage->iface.textures.empty());
        CHECK_EQ(t.report.execution_model, static_cast<int>(sp::ExecutionModel::Fragment));
        CHECK(t.report.descriptors.empty());
    }
    {
        // the SPH declares render target 0 (xyzw): EXIT stores R0..R3 there
        const Translation t = Translate(BuildGraphics(Sph::Fragment().ColorTarget(0, 0xF), sass::Program{sass::Exit()}));
        REQUIRE(t.Ok());
        CHECK_EQ(t.stage->iface.fragment_color_mask, 0x1u);
    }
    {
        // render targets 1 and 3 only
        const Translation t = Translate(BuildGraphics(Sph::Fragment().ColorTarget(1, 0x1).ColorTarget(3, 0xF), sass::Program{sass::Exit()}));
        REQUIRE(t.Ok());
        CHECK_EQ(t.stage->iface.fragment_color_mask, 0xAu);
    }
}

TEST(TranslatorExitOnlyVertex) {
    const Translation t = Translate(BuildGraphics(Sph::Vertex().OutputPosition(), sass::Program{sass::Exit()}));
    REQUIRE(t.Ok());
    const S::StageInterface& i = t.stage->iface;
    CHECK(i.stage == S::StageSlot::Vertex);
    CHECK_EQ(i.vertex_input_mask, 0u);
    CHECK_EQ(i.generic_loads, 0u);
    CHECK_EQ(i.generic_stores, 0u);
    CHECK(i.queries.empty());
    CHECK(i.ubos.empty() && i.ssbos.empty() && i.textures.empty());
    CHECK_EQ(t.report.execution_model, static_cast<int>(sp::ExecutionModel::Vertex));
    CHECK(t.blob->stage == S::StageSlot::Vertex);
}

// ---------------------------------------------------------------------------------------------------------------------------
// Arithmetic, constant buffers
// ---------------------------------------------------------------------------------------------------------------------------
TEST(TranslatorFragmentArithmetic) {
    using namespace sass;
    // R0 = 1.5 + u[4]; R1 = 2 * R0; R2 = R0 * R1 + R1; R3 = R2 * u[5]   (u = NVN uniform buffer 0 = c[3])
    const Translation t = Translate(FragmentColor({
        Mov32f(0, 1.5f),
        Mov32f(1, 2.0f),
        FaddCbuf(0, 0, C(3, 0x10)),
        Fmul(1, 1, 0),
        Ffma(2, 0, 1, 1),
        FmulCbuf(3, 2, C(3, 0x14)),
    }));
    REQUIRE(t.Ok());
    const S::StageInterface& i = t.stage->iface;
    CHECK_EQ(i.fragment_color_mask, 0x1u);
    REQUIRE(i.ubos.size() == 1);
    CHECK_EQ(i.ubos[0].cbuf, 3u);
    CHECK(i.ubos[0].declared_size >= 0x18);
    CHECK(i.ssbos.empty() && i.textures.empty() && i.images.empty());
    CHECK(OnlyAlphaQueries(i)); // writes render target 0: alpha test is its only specialisation
    // SPIR-V: the operations are there, c[3] is a uniform buffer at binding 3 of the fragment stage's set (4)
    CHECK(t.report.Count(sp::Op::FAdd) >= 1);
    CHECK(t.report.Count(sp::Op::FMul) >= 2);
    CHECK(t.report.Count(sp::Op::ExtInst) >= 1); // FFMA -> GLSL.std.450 Fma
    REQUIRE(t.report.DistinctBindings().size() == 1);
    const sp::Descriptor* ubo = t.report.FindBinding(S::kUboBase + 3);
    REQUIRE(ubo != nullptr);
    CHECK_EQ(ubo->set, 4u);
    CHECK_EQ(ubo->storage_class, sp::StorageClass::Uniform);
}

TEST(TranslatorComputeArithmeticThroughStorageBuffer) {
    // out[0] = (1.5 + u[4]) * (1.5 + u[4]); the store is what keeps the arithmetic alive
    const Translation t = Translate(nvn_test::programs::ComputeArithmeticStore());
    REQUIRE(t.Ok());
    CHECK(t.report.Count(sp::Op::FAdd) >= 1);
    CHECK(t.report.Count(sp::Op::FMul) >= 1);
    REQUIRE(t.stage->iface.ssbos.size() == 1);
    CHECK(FindUbo(t.stage->iface, 3) != nullptr);
    CHECK((t.stage->iface.workgroup == std::array<u32, 3>{8, 4, 2}));
}

TEST(TranslatorStaticConstantsAreFoldedIntoTheCode) {
    using namespace sass;
    // c[1] (per-shader constants, behind the data section) are immediate reads: the environment hands the values to the recompiler
    // (is_proprietary_driver), so no uniform buffer binding is needed for them
    const float c1[2] = {2.0f, 4.0f};
    sass::Program p{Mov32f(1, 0.5f), MovCbuf(0, C(1, 0)), FaddCbuf(0, 0, C(3, 0)), Fmul(1, 1, 0)};
    p << Exit();
    std::vector<std::uint8_t> bytes(sizeof(c1));
    std::memcpy(bytes.data(), c1, sizeof(c1));
    const Translation t = Translate(BuildGraphics(Sph::Fragment().ColorTarget(0, 0x3), p, bytes));
    REQUIRE(t.Ok());
    CHECK(FindUbo(t.stage->iface, 1) == nullptr);
    CHECK(FindUbo(t.stage->iface, 3) != nullptr);
    CHECK(t.report.FindBinding(S::kUboBase + 1) == nullptr);
}

TEST(TranslatorFragmentInterpolants) {
    using namespace sass;
    const Sph sph = Sph::Fragment().ColorTarget(0, 0x3).PixelInput(0, 0x3).PixelInput(2, 0x1, Sph::PixelImap::ScreenLinear);
    sass::Program p{Ipa(0, AttrGeneric(0, 0)), Ipa(1, AttrGeneric(0, 1)), Fadd(0, 0, 1), Ipa(1, AttrGeneric(2, 0))};
    p << Exit();
    const Translation t = Translate(BuildGraphics(sph, p));
    REQUIRE(t.Ok());
    CHECK_EQ(t.stage->iface.generic_loads, 0x5u); // generic 0 and 2
    CHECK_EQ(t.stage->iface.generic_stores, 0u);
    CHECK_EQ(t.stage->iface.fragment_color_mask, 0x1u);
}

TEST(TranslatorVertexAttributesAndVariants) {
    using namespace sass;
    const ShaderBytes bytes = nvn_test::programs::VertexAttributes(); // gl_Position = in0.x + in0.y (all components), out1.x = in0.x

    const Translation def = Translate(bytes);
    REQUIRE(def.Ok());
    const S::StageInterface& i = def.stage->iface;
    CHECK_EQ(i.vertex_input_mask, 0x1u);
    CHECK_EQ(i.generic_loads, 0x1u);
    CHECK_EQ(i.generic_stores, 0x2u);
    REQUIRE(i.queries.size() == 1);
    CHECK(HasQuery(i, S::QueryKind::VertexAttribute, 0));
    CHECK((i.answers == std::vector<std::uint8_t>{S::kDefaultAttributeAnswer}));
    CHECK(def.report.descriptors.empty());

    // the data type of the vertex attribute is a specialisation input: another answer = another SPIR-V and another recorded answer
    S::AnswerTable ints;
    ints.queries = {{S::QueryKind::VertexAttribute, 0}};
    ints.answers = {static_cast<std::uint8_t>(S::AttribType::SignedInt)};
    const Translation as_int = Translate(bytes, ints);
    REQUIRE(as_int.Ok());
    CHECK((as_int.stage->iface.answers == std::vector<std::uint8_t>{static_cast<std::uint8_t>(S::AttribType::SignedInt)}));
    CHECK(as_int.stage->spirv != def.stage->spirv);
    // an answer for an attribute the shader does not load changes nothing
    S::AnswerTable other;
    other.queries = {{S::QueryKind::VertexAttribute, 7}};
    other.answers = {static_cast<std::uint8_t>(S::AttribType::UnsignedInt)};
    const Translation unrelated = Translate(bytes, other);
    REQUIRE(unrelated.Ok());
    CHECK(unrelated.stage->spirv == def.stage->spirv);
    CHECK((unrelated.stage->iface.answers == def.stage->iface.answers));
}

// ---------------------------------------------------------------------------------------------------------------------------
// Textures: handles from c[2]
// ---------------------------------------------------------------------------------------------------------------------------
TEST(TranslatorTextureSampleFromC2Slot) {
    using namespace sass;
    for (const u32 slot : {0u, 3u, 31u}) {
        INFO("texture slot " << slot);
        // sample texture `slot` at (0.25, 0.75); the four results are the fragment colour
        const Translation t = Translate(FragmentColor({Mov32f(4, 0.25f), Mov32f(5, 0.75f), Tex(0, 4, TexOffset(slot))}));
        REQUIRE(t.Ok());
        const S::StageInterface& i = t.stage->iface;
        REQUIRE(i.textures.size() == 1);
        CHECK_EQ(i.textures[0].slot, slot);
        CHECK(i.textures[0].type == S::TexType::Color2D);
        CHECK(!i.textures[0].is_depth && !i.textures[0].is_multisample && !i.textures[0].is_integer);
        CHECK(i.ubos.empty()); // the handle table c[2] is never a uniform buffer
        CHECK(HasQuery(i, S::QueryKind::Texture, slot));
        CHECK((NonAlphaAnswers(i) == std::vector<std::uint8_t>{S::kDefaultTextureAnswer}));
        REQUIRE(t.report.DistinctBindings().size() == 1);
        const sp::Descriptor& d = t.report.descriptors[0];
        CHECK_EQ(d.binding, S::kTexBase + slot);
        CHECK_EQ(d.set, 4u); // the fragment stage's set
        CHECK_EQ(d.storage_class, sp::StorageClass::UniformConstant);
        REQUIRE(d.image.has_value());
        CHECK_EQ(d.image->dim, 1u); // 2D
        CHECK(!d.image->arrayed && !d.image->multisampled);
        CHECK_EQ(d.image->sampled, 1u);
        CHECK(d.image->is_float);
    }
}

TEST(TranslatorTextureIntegerAnswerChangesTheModule) {
    using namespace sass;
    const ShaderBytes bytes = FragmentColor({Mov32f(4, 0.25f), Mov32f(5, 0.75f), Tex(0, 4, TexOffset(2))});
    const Translation floats = Translate(bytes);
    S::AnswerTable table;
    table.queries = {{S::QueryKind::Texture, 2}};
    table.answers = {S::EncodeTexture(S::TexType::Color2D, true)};
    const Translation ints = Translate(bytes, table);
    REQUIRE(floats.Ok());
    REQUIRE(ints.Ok());
    CHECK(!floats.stage->iface.textures[0].is_integer);
    CHECK(ints.stage->iface.textures[0].is_integer);
    CHECK((NonAlphaAnswers(ints.stage->iface) == table.answers));
    REQUIRE(floats.report.DistinctBindings().size() == 1);
    REQUIRE(ints.report.DistinctBindings().size() == 1);
    CHECK(floats.report.descriptors[0].image->is_float);
    CHECK(ints.report.descriptors[0].image->is_int);
    CHECK(ints.stage->spirv != floats.stage->spirv);
}

TEST(TranslatorTextureTypeAnswersSelectTheImageType) {
    using namespace sass;
    // a size query takes the dimensionality from the texture the draw state binds (the answer), not from the instruction
    const ShaderBytes bytes = FragmentColor({TxqDimension(0, RZ, TexOffset(2), 0x3)}, Sph::Fragment().ColorTarget(0, 0x3));
    struct Variant {
        S::TexType type;
        u32 dim;
    };
    const Variant variants[] = {{S::TexType::Color1D, 0}, {S::TexType::Color2D, 1}, {S::TexType::Color3D, 2}, {S::TexType::ColorCube, 3}};
    std::vector<std::vector<u32>> modules;
    for (const Variant& v : variants) {
        INFO("answer type " << static_cast<int>(v.type));
        S::AnswerTable table;
        table.queries = {{S::QueryKind::Texture, 2}};
        table.answers = {S::EncodeTexture(v.type, false)};
        const Translation t = Translate(bytes, table);
        REQUIRE(t.Ok());
        REQUIRE(t.stage->iface.textures.size() == 1);
        CHECK(t.stage->iface.textures[0].type == v.type);
        CHECK_EQ(t.stage->iface.textures[0].slot, 2u);
        const sp::Descriptor* d = t.report.FindBinding(S::kTexBase + 2);
        REQUIRE(d != nullptr);
        REQUIRE(d->image.has_value());
        CHECK_EQ(d->image->dim, v.dim);
        modules.push_back(t.stage->spirv);
    }
    for (std::size_t a = 0; a < modules.size(); ++a) {
        for (std::size_t b = a + 1; b < modules.size(); ++b) {
            CHECK(modules[a] != modules[b]); // four variants, four different modules
        }
    }
}

TEST(TranslatorSeveralTexturesKeepTheirBindings) {
    using namespace sass;
    // slot 7 is queried first, slot 1 second: the recompiler numbers them 0 and 1 in that order, the patched module must bind them at
    // kTexBase + 7 / kTexBase + 1 with the image types of their own answers
    const ShaderBytes bytes = FragmentColor({TxqDimension(0, RZ, TexOffset(7), 0x3), TxqDimension(2, RZ, TexOffset(1), 0x3)});
    S::AnswerTable table;
    table.queries = {{S::QueryKind::Texture, 1}, {S::QueryKind::Texture, 7}};
    table.answers = {S::EncodeTexture(S::TexType::Color2D, false), S::EncodeTexture(S::TexType::Color3D, false)};
    const Translation t = Translate(bytes, table);
    REQUIRE(t.Ok());
    const S::StageInterface& i = t.stage->iface;
    REQUIRE(i.textures.size() == 2);
    CHECK_EQ(i.textures[0].slot, 1u); // sorted by slot
    CHECK(i.textures[0].type == S::TexType::Color2D);
    CHECK_EQ(i.textures[1].slot, 7u);
    CHECK(i.textures[1].type == S::TexType::Color3D);
    REQUIRE(t.report.DistinctBindings().size() == 2);
    const sp::Descriptor* d1 = t.report.FindBinding(S::kTexBase + 1);
    const sp::Descriptor* d7 = t.report.FindBinding(S::kTexBase + 7);
    REQUIRE(d1 != nullptr);
    REQUIRE(d7 != nullptr);
    CHECK_EQ(d1->image->dim, 1u);
    CHECK_EQ(d7->image->dim, 2u);
    CHECK(HasQuery(i, S::QueryKind::Texture, 1));
    CHECK(HasQuery(i, S::QueryKind::Texture, 7));
}

TEST(TranslatorBindlessHandleFromC2) {
    using namespace sass;
    // TEX.B: the handle register is loaded from c[2][0x20 + 8 * 5] first; the translator tracks it back to the c[2] slot
    const Translation t = Translate(FragmentColor({
        Mov32f(4, 0.25f),
        Mov32f(5, 0.75f),
        MovCbuf(6, C(2, TexOffset(5))),
        TexBindless(0, 4, 6),
    }));
    REQUIRE(t.Ok());
    REQUIRE(t.stage->iface.textures.size() == 1);
    CHECK_EQ(t.stage->iface.textures[0].slot, 5u);
    CHECK(t.stage->iface.ubos.empty());
    const sp::Descriptor* d = t.report.FindBinding(S::kTexBase + 5);
    REQUIRE(d != nullptr);
    CHECK_EQ(d->set, 4u);
}

TEST(TranslatorTextureInComputeStage) {
    using namespace sass;
    // explicit LOD 0 (no implicit derivatives in a compute shader); the result is stored so that the sample is kept
    sass::Program p{Mov32f(4, 0.25f), Mov32f(5, 0.75f), Tex(0, 4, TexOffset(3), sass::TexKind::k2D, 0x1, sass::TexLod::LZ)};
    StoreToSsbo(p, S::C0SsboWindowBase(S::StageSlot::Compute), 1);
    p << Exit();
    const Translation t = Translate(BuildCompute(p, {8, 8, 1}));
    REQUIRE(t.Ok());
    REQUIRE(t.stage->iface.textures.size() == 1);
    CHECK_EQ(t.stage->iface.textures[0].slot, 3u);
    const sp::Descriptor* d = t.report.FindBinding(S::kTexBase + 3);
    REQUIRE(d != nullptr);
    CHECK_EQ(d->set, 0u); // compute uses set 0 of the shared layout array
    CHECK_EQ(t.report.Count(sp::Op::ImageSampleImplicitLod), 0u);
    CHECK_EQ(t.report.Count(sp::Op::ImageSampleExplicitLod), 1u);
}

// ---------------------------------------------------------------------------------------------------------------------------
// Storage buffers: global memory through the c[0] window
// ---------------------------------------------------------------------------------------------------------------------------
TEST(TranslatorStorageBufferStoreInCompute) {
    using namespace sass;
    for (const u32 slot : {0u, 5u, 15u}) {
        INFO("storage buffer slot " << slot);
        sass::Program p{Mov32f(0, 3.0f)};
        const u32 window = S::C0SsboWindowBase(S::StageSlot::Compute); // 0x310: compute uses the third window
        StoreToSsbo(p, window, slot);
        p << Exit();
        const Translation t = Translate(BuildCompute(p));
        REQUIRE(t.Ok());
        const S::StageInterface& i = t.stage->iface;
        REQUIRE(i.ssbos.size() == 1);
        CHECK_EQ(i.ssbos[0].slot, slot);
        CHECK_EQ(i.ssbos[0].c0_offset, 0x310u + 0x10 * slot);
        CHECK(i.ssbos[0].written);
        // the buffer's low address word is read from c[0] (the driver table) at run time: c[0] is a uniform buffer of the shader
        const S::StageInterface::Ubo* c0 = FindUbo(i, 0);
        REQUIRE(c0 != nullptr);
        CHECK(c0->declared_size >= 0x310 + 0x10 * slot + 4);
        const sp::Descriptor* d = t.report.FindBinding(S::kSsboBase + slot);
        REQUIRE(d != nullptr);
        CHECK_EQ(d->set, 0u);
        CHECK_EQ(d->storage_class, sp::StorageClass::StorageBuffer);
        CHECK(t.report.FindBinding(S::kUboBase + 0) != nullptr);
    }
}

TEST(TranslatorStorageBufferLoadAndStore) {
    using namespace sass;
    // out[slot 5] (+0x10) = in[slot 2] + u[0]
    const u32 window = S::C0SsboWindowBase(S::StageSlot::Compute);
    sass::Program p{
        MovCbuf(4, C(0, window + 0x10 * 2)), MovCbuf(5, C(0, window + 0x10 * 2 + 4)), Ldg(0, 4), FaddCbuf(0, 0, C(3, 0)),
    };
    StoreToSsbo(p, window, 5, 0x10);
    p << Exit();
    const Translation t = Translate(BuildCompute(p));
    REQUIRE(t.Ok());
    const S::StageInterface& i = t.stage->iface;
    REQUIRE(i.ssbos.size() == 2);
    CHECK_EQ(i.ssbos[0].slot, 2u);
    CHECK(!i.ssbos[0].written); // loaded only
    CHECK_EQ(i.ssbos[0].c0_offset, window + 0x20);
    CHECK_EQ(i.ssbos[1].slot, 5u);
    CHECK(i.ssbos[1].written);
    CHECK_EQ(i.ssbos[1].c0_offset, window + 0x50);
    CHECK(t.report.FindBinding(S::kSsboBase + 2) != nullptr);
    CHECK(t.report.FindBinding(S::kSsboBase + 5) != nullptr);
    CHECK(FindUbo(i, 3) != nullptr);
}

TEST(TranslatorStorageBufferWindowOfEachGraphicsStage) {
    using namespace sass;
    // vertex: window 0x110, fragment: window 0x510 (0x110 + 0x100 * stage slot)
    {
        sass::Program p{Mov32f(0, 1.0f)};
        StoreToSsbo(p, S::C0SsboWindowBase(S::StageSlot::Fragment), 1);
        p << Exit();
        const Translation t = Translate(BuildGraphics(Sph::Fragment(), p));
        REQUIRE(t.Ok());
        REQUIRE(t.stage->iface.ssbos.size() == 1);
        CHECK_EQ(t.stage->iface.ssbos[0].slot, 1u);
        CHECK_EQ(t.stage->iface.ssbos[0].c0_offset, 0x520u);
        CHECK(t.stage->iface.ssbos[0].written);
        const sp::Descriptor* d = t.report.FindBinding(S::kSsboBase + 1);
        REQUIRE(d != nullptr);
        CHECK_EQ(d->set, 4u);
    }
    {
        sass::Program p{Mov32f(0, 1.0f)};
        StoreToSsbo(p, S::C0SsboWindowBase(S::StageSlot::Vertex), 0);
        p << Exit();
        const Translation t = Translate(BuildGraphics(Sph::Vertex().OutputPosition(), p));
        REQUIRE(t.Ok());
        REQUIRE(t.stage->iface.ssbos.size() == 1);
        CHECK_EQ(t.stage->iface.ssbos[0].c0_offset, 0x110u);
        const sp::Descriptor* d = t.report.FindBinding(S::kSsboBase);
        REQUIRE(d != nullptr);
        CHECK_EQ(d->set, 0u);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// Compute: uniform buffers through the c[0] uniform buffer table, size queries on image handles
// ---------------------------------------------------------------------------------------------------------------------------
TEST(TranslatorComputeUniformBufferThroughC0Table) {
    using namespace sass;
    // A compute launch has 8 hardware constant buffers, so NVN uniform buffer bindings >= 5 exist only as {addr, size} entries of the
    // compute uniform buffer table c[0][0x210 + 0x10 * i]; compiled shaders read them with LDG. Here: binding 6 (+0x20) is loaded and
    // stored to storage buffer 0 (the store keeps the load alive).
    const u32 entry = S::kC0ComputeUboTableBase + 0x10 * 6;
    sass::Program p{MovCbuf(4, C(0, entry)), MovCbuf(5, C(0, entry + 4)), Ldg(0, 4, 0x20)};
    StoreToSsbo(p, S::C0SsboWindowBase(S::StageSlot::Compute), 0);
    p << Exit();
    const Translation t = Translate(BuildCompute(p));
    REQUIRE(t.Ok());
    const S::StageInterface& i = t.stage->iface;
    REQUIRE(i.ssbos.size() == 2);
    // sorted by binding: storage buffer 0 (kSsboBase), then uniform buffer 6 (kGlobalUboBase + 6)
    CHECK(i.ssbos[0].source == S::StageInterface::Ssbo::Source::Storage);
    CHECK_EQ(i.ssbos[0].slot, 0u);
    CHECK(i.ssbos[0].written);
    CHECK(i.ssbos[1].source == S::StageInterface::Ssbo::Source::Uniform);
    CHECK_EQ(i.ssbos[1].slot, 6u);
    CHECK_EQ(i.ssbos[1].c0_offset, entry);
    CHECK(!i.ssbos[1].written);
    CHECK_EQ(i.ssbos[1].Binding(), S::kGlobalUboBase + 6);
    const sp::Descriptor* d = t.report.FindBinding(S::kGlobalUboBase + 6);
    REQUIRE(d != nullptr);
    CHECK_EQ(d->set, 0u);
    CHECK_EQ(d->storage_class, sp::StorageClass::StorageBuffer);
    CHECK(t.report.FindBinding(S::kSsboBase + 6) == nullptr);
    CHECK(t.report.FindBinding(S::kSsboBase + 0) != nullptr);
    // the address is read from c[0] at run time: the driver table is a uniform buffer of the shader
    const S::StageInterface::Ubo* c0 = FindUbo(i, 0);
    REQUIRE(c0 != nullptr);
    CHECK(c0->declared_size >= entry + 4);
    // the source survives the disk-cache round trip
    std::vector<std::uint8_t> bytes;
    S::SerializeInterface(i, bytes);
    S::StageInterface back;
    std::size_t off = 0;
    REQUIRE(S::DeserializeInterface(bytes, off, back));
    CHECK_EQ(off, bytes.size());
    REQUIRE(back.ssbos.size() == 2);
    CHECK(back.ssbos[1].source == S::StageInterface::Ssbo::Source::Uniform);
    CHECK_EQ(back.ssbos[1].slot, 6u);
}

TEST(TranslatorComputeUniformBufferTableLimits) {
    using namespace sass;
    {
        // a store through a uniform buffer entry: uniform buffers are read-only
        const u32 entry = S::kC0ComputeUboTableBase + 0x10 * 7;
        sass::Program p{Mov32f(0, 1.0f), MovCbuf(2, C(0, entry)), MovCbuf(3, C(0, entry + 4)), Stg(2, 0), Exit()};
        const Translation t = Translate(BuildCompute(p));
        CHECK(!t.Ok());
        INFO(t.error);
        CHECK(Contains(t.error, "writes NVN uniform buffer 7"));
    }
    {
        // graphics stages have no such table: 0x270 is outside the vertex storage buffer window (0x110..0x20f)
        const u32 entry = S::kC0ComputeUboTableBase + 0x10 * 6;
        sass::Program p{MovCbuf(4, C(0, entry)), MovCbuf(5, C(0, entry + 4)), Ldg(0, 4)};
        for (u32 c = 0; c < 4; ++c) {
            p << Ast(AttrPosition(c), 0);
        }
        p << Exit();
        const Translation t = Translate(BuildGraphics(Sph::Vertex().OutputPosition(), p));
        CHECK(!t.Ok());
        INFO(t.error);
        CHECK(Contains(t.error, "outside the stage's NVN storage buffer table"));
    }
    {
        // entry 14 (0x2f0) is past the 14 NVN uniform buffer bindings, and not in the storage buffer window (0x310..)
        const u32 entry = S::kC0ComputeUboTableBase + 0x10 * 14;
        sass::Program p{MovCbuf(4, C(0, entry)), MovCbuf(5, C(0, entry + 4)), Ldg(0, 4)};
        StoreToSsbo(p, S::C0SsboWindowBase(S::StageSlot::Compute), 0);
        p << Exit();
        const Translation t = Translate(BuildCompute(p));
        CHECK(!t.Ok());
        INFO(t.error);
        CHECK(Contains(t.error, "outside the stage's NVN storage buffer table"));
    }
}

TEST(TranslatorTextureQueryOnImageHandle) {
    using namespace sass;
    // imageSize(): Maxwell has no surface size query, the compiler emits TXQ with the IMAGE handle (c[2][0x120 + 8 * slot]); the layer
    // binds the image of that slot as a sampled image at kImgTexBase + slot. The answer for the image slot selects the dimensionality.
    const u32 image_slot = 2;
    sass::Program p{TxqDimension(0, RZ, S::kC2ImageBase + S::kC2TextureStride * image_slot, 0x1)};
    StoreToSsbo(p, S::C0SsboWindowBase(S::StageSlot::Compute), 0);
    p << Exit();
    const ShaderBytes bytes = BuildCompute(p, {8, 8, 1});
    for (const S::TexType type : {S::TexType::Color2D, S::TexType::Color3D}) {
        INFO("image answer " << static_cast<int>(type));
        S::AnswerTable table;
        table.queries = {{S::QueryKind::Image, static_cast<std::uint8_t>(image_slot)}};
        table.answers = {S::EncodeTexture(type, false)};
        const Translation t = Translate(bytes, table);
        REQUIRE(t.Ok());
        const S::StageInterface& i = t.stage->iface;
        REQUIRE(i.textures.size() == 1);
        CHECK(i.textures[0].from_image_table);
        CHECK_EQ(i.textures[0].slot, image_slot);
        CHECK(i.textures[0].type == type);
        CHECK_EQ(i.textures[0].Binding(), S::kImgTexBase + image_slot);
        CHECK(i.images.empty()); // no surface instruction: only the size query
        CHECK(HasQuery(i, S::QueryKind::Image, image_slot));
        CHECK(!HasQuery(i, S::QueryKind::Texture, image_slot));
        const sp::Descriptor* d = t.report.FindBinding(S::kImgTexBase + image_slot);
        REQUIRE(d != nullptr);
        CHECK_EQ(d->set, 0u);
        REQUIRE(d->image.has_value());
        CHECK_EQ(d->image->sampled, 1u);
        CHECK_EQ(d->image->dim, type == S::TexType::Color3D ? 2u : 1u);
        CHECK(t.report.FindBinding(S::kTexBase + image_slot) == nullptr);
        CHECK_EQ(t.report.Count(sp::Op::ImageQuerySizeLod), 1u);
        std::vector<std::uint8_t> ser;
        S::SerializeInterface(i, ser);
        S::StageInterface back;
        std::size_t off = 0;
        REQUIRE(S::DeserializeInterface(ser, off, back));
        REQUIRE(back.textures.size() == 1);
        CHECK(back.textures[0].from_image_table);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// Alpha test (nvnColorStateSetAlphaTest / nvnCommandBufferSetAlphaRef) as a fragment shader specialisation
// ---------------------------------------------------------------------------------------------------------------------------
namespace {

S::AnswerTable AlphaAnswers(u32 nvn_func, float ref) {
    S::SpecInputs in;
    in.alpha_func = nvn_func;
    in.alpha_ref = ref;
    S::AnswerTable table;
    for (std::uint8_t slot = 0; slot < S::kAlphaQueryCount; ++slot) {
        const S::QueryId id{S::QueryKind::AlphaTest, slot};
        table.queries.push_back(id);
        table.answers.push_back(S::AnswerFor(in, S::StageSlot::Fragment, id, 0xAA));
    }
    return table;
}

} // namespace

TEST(AlphaTestAnswersFromDrawState) {
    const auto answer = [](u32 func, float ref, std::uint8_t slot) {
        S::SpecInputs in;
        in.alpha_func = func;
        in.alpha_ref = ref;
        return S::AnswerFor(in, S::StageSlot::Fragment, {S::QueryKind::AlphaTest, slot}, 0xAA);
    };
    // the default state: ALWAYS (NVN 8) = no test; the reference never matters then (no variants for reference changes)
    CHECK_EQ(S::SpecInputs{}.alpha_func, S::kNvnAlphaFuncAlways);
    for (std::uint8_t slot = 0; slot < S::kAlphaQueryCount; ++slot) {
        CHECK_EQ(answer(8, 0.5f, slot), 0u);
        CHECK_EQ(answer(0, 0.5f, slot), 0u);  // invalid NVN values are treated as ALWAYS
        CHECK_EQ(answer(9, 0.5f, slot), 0u);
    }
    // GREATER (NVN 5), reference 0.5f = 0x3f000000 little endian
    CHECK_EQ(answer(5, 0.5f, S::kAlphaQueryFunc), 5u);
    CHECK_EQ(answer(5, 0.5f, S::kAlphaQueryRef + 0), 0x00u);
    CHECK_EQ(answer(5, 0.5f, S::kAlphaQueryRef + 1), 0x00u);
    CHECK_EQ(answer(5, 0.5f, S::kAlphaQueryRef + 2), 0x00u);
    CHECK_EQ(answer(5, 0.5f, S::kAlphaQueryRef + 3), 0x3fu);
    CHECK_EQ(answer(1, 0.25f, S::kAlphaQueryFunc), 1u); // NEVER
    CHECK_EQ(answer(7, 0.25f, S::kAlphaQueryFunc), 7u); // GEQUAL
    CHECK_EQ(S::DefaultAnswer(S::QueryKind::AlphaTest), 0u);
}

TEST(TranslatorAlphaTestSpecialisation) {
    using namespace sass;
    // colour (0.25, 0.5, 0.75, 0.6) to render target 0
    const ShaderBytes bytes = FragmentColor({Mov32f(0, 0.25f), Mov32f(1, 0.5f), Mov32f(2, 0.75f), Mov32f(3, 0.6f)});
    const Translation def = Translate(bytes);
    REQUIRE(def.Ok());
    CHECK(OnlyAlphaQueries(def.stage->iface));
    CHECK((def.stage->iface.answers == std::vector<std::uint8_t>(S::kAlphaQueryCount, 0)));
    CHECK_EQ(def.report.Count(sp::Op::Kill), 0u);

    // GREATER 0.5: compare RT0 alpha with the baked reference, discard on failure
    const S::AnswerTable gt = AlphaAnswers(5, 0.5f);
    const Translation t = Translate(bytes, gt);
    REQUIRE(t.Ok());
    CHECK_EQ(t.report.Count(sp::Op::Kill), 1u);
    CHECK_EQ(t.report.Count(sp::Op::FOrdGreaterThan), 1u);
    CHECK((t.stage->iface.answers == gt.answers)); // the variant records the answers it was translated with
    CHECK(t.stage->spirv != def.stage->spirv);
    // another reference is another module, another function too
    const Translation t2 = Translate(bytes, AlphaAnswers(5, 0.25f));
    REQUIRE(t2.Ok());
    CHECK(t2.stage->spirv != t.stage->spirv);
    const Translation lt = Translate(bytes, AlphaAnswers(2, 0.5f));
    REQUIRE(lt.Ok());
    CHECK_EQ(lt.report.Count(sp::Op::FOrdLessThan), 1u);
    CHECK_EQ(lt.report.Count(sp::Op::Kill), 1u);
    // ALWAYS: byte-identical to the default variant
    const Translation always = Translate(bytes, AlphaAnswers(8, 0.5f));
    REQUIRE(always.Ok());
    CHECK(always.stage->spirv == def.stage->spirv);
    // every function translates to valid SPIR-V (Translate validates)
    for (u32 func = 1; func <= 7; ++func) {
        INFO("NVN alpha func " << func);
        const Translation v = Translate(bytes, AlphaAnswers(func, 0.5f));
        REQUIRE(v.Ok());
        CHECK_EQ(v.report.Count(sp::Op::Kill), 1u);
    }
}

TEST(TranslatorAlphaTestOnlyForRenderTarget0Writers) {
    using namespace sass;
    // no colour output, or only render target 1: the alpha test (of render target 0) does not apply, no queries, no variants
    {
        const Translation t = Translate(BuildGraphics(Sph::Fragment(), sass::Program{sass::Exit()}), AlphaAnswers(5, 0.5f));
        REQUIRE(t.Ok());
        CHECK(t.stage->iface.queries.empty());
        CHECK_EQ(t.report.Count(sp::Op::Kill), 0u);
    }
    {
        const Translation t = Translate(BuildGraphics(Sph::Fragment().ColorTarget(1, 0xF), sass::Program{sass::Exit()}), AlphaAnswers(5, 0.5f));
        REQUIRE(t.Ok());
        CHECK(t.stage->iface.queries.empty());
        CHECK_EQ(t.report.Count(sp::Op::Kill), 0u);
    }
    {
        // vertex shaders never get alpha queries
        const Translation t = Translate(nvn_test::programs::VertexAttributes(), AlphaAnswers(5, 0.5f));
        REQUIRE(t.Ok());
        CHECK(!HasQuery(t.stage->iface, S::QueryKind::AlphaTest, S::kAlphaQueryFunc));
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// Refusals: nullptr + a descriptive error, never a crash
// ---------------------------------------------------------------------------------------------------------------------------
TEST(TranslatorRefusesBindlessHandlesOutsideC2) {
    using namespace sass;
    {
        // the handle comes from a user uniform buffer, c[3]
        const Translation t = Translate(FragmentColor({
            Mov32f(4, 0.25f),
            Mov32f(5, 0.75f),
            MovCbuf(6, C(3, 0x20)),
            TexBindless(0, 4, 6),
        }));
        CHECK(!t.Ok());
        INFO(t.error);
        CHECK(Contains(t.error, "bindless handle outside the c[2] table"));
        CHECK(Contains(t.error, "c[3]"));
    }
    {
        // the handle is a constant the translator cannot attribute to any constant buffer
        const Translation t = Translate(FragmentColor({
            Mov32f(4, 0.25f),
            Mov32f(5, 0.75f),
            Mov32i(6, 0x1234),
            TexBindless(0, 4, 6),
        }));
        CHECK(!t.Ok());
        INFO(t.error);
        CHECK(Contains(t.error, "bindless"));
    }
}

TEST(TranslatorRefusesStorageBuffersOutsideTheStageWindow) {
    using namespace sass;
    {
        // address from a user uniform buffer: not an NVN storage buffer entry
        sass::Program p{Mov32f(0, 1.0f), MovCbuf(2, C(3, 0x20)), MovCbuf(3, C(3, 0x24)), Stg(2, 0), Exit()};
        const Translation t = Translate(BuildCompute(p));
        CHECK(!t.Ok());
        INFO(t.error);
        CHECK(Contains(t.error, "outside the stage's NVN storage buffer table"));
    }
    {
        // a fragment shader reading the compute window (0x310) instead of its own (0x510)
        sass::Program p{Mov32f(0, 1.0f)};
        StoreToSsbo(p, S::C0SsboWindowBase(S::StageSlot::Compute), 0);
        p << Exit();
        const Translation t = Translate(BuildGraphics(Sph::Fragment(), p));
        CHECK(!t.Ok());
        INFO(t.error);
        CHECK(Contains(t.error, "outside the stage's NVN storage buffer table"));
    }
    {
        // address word 8 bytes into an entry: not an entry start of the window
        sass::Program p{Mov32f(0, 1.0f)};
        const u32 window = S::C0SsboWindowBase(S::StageSlot::Compute);
        p << sass::MovCbuf(2, sass::C(0, window + 8)) << sass::MovCbuf(3, sass::C(0, window + 12)) << sass::Stg(2, 0) << sass::Exit();
        const Translation t = Translate(BuildCompute(p));
        CHECK(!t.Ok());
        INFO(t.error);
        CHECK(Contains(t.error, "outside the stage's NVN storage buffer table"));
    }
}

TEST(TranslatorRefusesCodeThatRunsOffTheDataSection) {
    using namespace sass;
    // no EXIT: the walk leaves the code, crosses the zero padding of the data section and reaches its end. Zero words decode as NOP, so
    // only the environment's bounds check stops the translation (the data section ends exactly at the padded size, BuildCompute /
    // BuildGraphics pad to 0x100).
    {
        const Translation t = Translate(BuildCompute(sass::Program{Mov32f(0, 1.0f), Mov32f(1, 2.0f)}));
        CHECK(!t.Ok());
        INFO(t.error);
        CHECK(Contains(t.error, "outside the data section"));
    }
    {
        const Translation t = Translate(BuildGraphics(Sph::Fragment(), sass::Program{Mov32f(0, 1.0f)}));
        CHECK(!t.Ok());
        INFO(t.error);
        CHECK(Contains(t.error, "outside the data section"));
    }
}

TEST(TranslatorRefusesUnimplementedInstructions) {
    // IMUL32I is a valid encoding the recompiler does not implement: it throws NotImplementedException, reported as an error text
    const u64 imul32i = (0x1F00ull << 48) | (7ull << 16);
    CHECK(Shader::Maxwell::Decode(imul32i) == Opcode::IMUL32I);
    sass::Program p{imul32i, sass::Exit()};
    const Translation t = Translate(BuildCompute(p));
    CHECK(!t.Ok());
    INFO(t.error);
    CHECK(Contains(t.error, "shader_recompiler:"));
    CHECK(Contains(t.error, "IMUL32I"));
}

TEST(TranslatorStreamOutNeedsTheDeviceFeature) {
    using namespace sass;
    // vertex shader writing generic 1 (and the position); the control section captures generic 1 .x into stream-out buffer 0
    sass::Program p{Mov32f(0, 1.0f)};
    for (u32 c = 0; c < 4; ++c) {
        p << Ast(AttrPosition(c), 0);
    }
    p << Ast(AttrGeneric(1, 0), 0) << Exit();
    ShaderBytes bytes = BuildGraphics(Sph::Vertex().OutputPosition().OutputGeneric(1, 0x1), p);
    nvn_test::AddTransformFeedback(bytes, 0, 1, 1);

    const Translation refused = Translate(bytes, {}, nvn_test::ReferenceTranslatorConfig(false));
    CHECK(!refused.Ok());
    INFO(refused.error);
    CHECK(Contains(refused.error, "transform feedback"));

    const Translation accepted = Translate(bytes, {}, nvn_test::ReferenceTranslatorConfig(true));
    REQUIRE(accepted.Ok());
    CHECK(accepted.report.decoration_counts.count(sp::Decoration::XfbBuffer) != 0);
    CHECK(accepted.report.decoration_counts.count(sp::Decoration::XfbStride) != 0);
    CHECK_EQ(accepted.stage->iface.generic_stores, 0x2u);
}

TEST(TranslatorStreamOutOfAnUnwrittenAttributeIsRefused) {
    using namespace sass;
    sass::Program p{Mov32f(0, 1.0f)};
    for (u32 c = 0; c < 4; ++c) {
        p << Ast(AttrPosition(c), 0);
    }
    p << Exit();
    ShaderBytes bytes = BuildGraphics(Sph::Vertex().OutputPosition(), p);
    nvn_test::AddTransformFeedback(bytes, 0, 3, 2); // generic 3 is never written
    const Translation t = Translate(bytes, {}, nvn_test::ReferenceTranslatorConfig(true));
    CHECK(!t.Ok());
    INFO(t.error);
    CHECK(Contains(t.error, "never writes"));
}

TEST(TranslatorRefusesMalformedSections) {
    using namespace sass;
    const sass::Program p{Exit()};
    {
        ShaderBytes bytes = BuildCompute(p);
        bytes.ctl[0] ^= 0xFF; // control magic
        const Translation t = Translate(bytes);
        CHECK(!t.blob);
        INFO(t.error);
        CHECK(Contains(t.error, "magic"));
    }
    {
        ShaderBytes bytes = BuildCompute(p);
        bytes.data.resize(bytes.data.size() - 1); // shorter than the control section announces
        const Translation t = Translate(bytes);
        CHECK(!t.blob);
        CHECK(!t.error.empty());
    }
    {
        // an SPH that names the unsupported dual vertex program (VertexA)
        ShaderBytes bytes = BuildGraphics(Sph::Vertex(), p);
        std::uint32_t word0 = 0;
        std::memcpy(&word0, bytes.data.data() + S::kGraphicsCodeOffset, 4);
        word0 &= ~(0xFu << 10);
        std::memcpy(bytes.data.data() + S::kGraphicsCodeOffset, &word0, 4);
        const Translation t = Translate(bytes);
        CHECK(!t.blob);
        INFO(t.error);
        CHECK(Contains(t.error, "VertexA"));
    }
}

// The used size of a cbuf is rounded up to 16 bytes by the recompiler; the exact end of the highest immediate-offset read is kept separately
// (a cbuf bound with 4536 bytes whose last read is a u32 at 4532 is not an overread), and survives the cache round trip; an interface
// record without the trailer (older build) reads back as "unknown" (0).
TEST(TranslatorStaticCbufEnd) {
    using namespace sass;
    const Translation a = Translate(FragmentColor({FaddCbuf(0, 0, C(3, 0x10)), FmulCbuf(1, 1, C(4, 0x24))}));
    REQUIRE(a.Ok());
    const S::StageInterface& i = a.stage->iface;
    REQUIRE(i.ubos.size() == 2u);
    for (const auto& u : i.ubos) {
        if (u.cbuf == 3) {
            CHECK_EQ(u.static_end, 0x14u);
            CHECK_EQ(u.declared_size, 0x20u);
        } else {
            CHECK_EQ(u.cbuf, 4u);
            CHECK_EQ(u.static_end, 0x28u);
            CHECK_EQ(u.declared_size, 0x30u);
        }
    }
    std::vector<std::uint8_t> bytes;
    S::SerializeInterface(i, bytes);
    S::StageInterface back;
    std::size_t off = 0;
    REQUIRE(S::DeserializeInterface(bytes, off, back));
    CHECK_EQ(off, bytes.size());
    CHECK_EQ(back.ubos[0].static_end, i.ubos[0].static_end);
    CHECK_EQ(back.ubos[1].static_end, i.ubos[1].static_end);
    const std::vector<std::uint8_t> old(bytes.begin(), bytes.end() - (4 + 4 * 2)); // record of a build without the trailer
    S::StageInterface legacy;
    off = 0;
    REQUIRE(S::DeserializeInterface(old, off, legacy));
    CHECK_EQ(off, old.size());
    CHECK_EQ(legacy.ubos.size(), 2u);
    CHECK_EQ(legacy.ubos[0].static_end, 0u);
    CHECK_EQ(legacy.ubos[0].declared_size, i.ubos[0].declared_size);
}

// ---------------------------------------------------------------------------------------------------------------------------
// Properties of the whole pipeline
// ---------------------------------------------------------------------------------------------------------------------------
TEST(TranslatorIsDeterministic) {
    using namespace sass;
    const ShaderBytes bytes = FragmentColor({
        Mov32f(4, 0.25f), Mov32f(5, 0.75f), Tex(0, 4, TexOffset(6)), FaddCbuf(0, 0, C(3, 0x10)), FmulCbuf(1, 1, C(4, 0x20)),
    });
    const Translation a = Translate(bytes);
    const Translation b = Translate(bytes); // the translator reuses thread-local pools between calls
    REQUIRE(a.Ok());
    REQUIRE(b.Ok());
    CHECK(a.stage->spirv == b.stage->spirv);
    std::vector<std::uint8_t> sa, sb;
    S::SerializeInterface(a.stage->iface, sa);
    S::SerializeInterface(b.stage->iface, sb);
    CHECK(sa == sb);
    // the interface survives the disk-cache round trip
    S::StageInterface back;
    std::size_t offset = 0;
    CHECK(S::DeserializeInterface(sa, offset, back));
    CHECK_EQ(offset, sa.size());
    CHECK_EQ(back.textures.size(), 1u);
    CHECK_EQ(back.textures[0].slot, 6u);
    CHECK_EQ(back.ubos.size(), 2u);
    // a failed translation in between leaves no state behind
    const Translation bad = Translate(FragmentColor({sass::MovCbuf(6, sass::C(3, 0x20)), sass::TexBindless(0, 4, 6)}));
    CHECK(!bad.Ok());
    const Translation c = Translate(bytes);
    REQUIRE(c.Ok());
    CHECK(c.stage->spirv == a.stage->spirv);
}

TEST(SpirvStructuralValidatorRejectsCorruption) {
    using namespace sass;
    // a module with two storage buffers and a uniform buffer (compute)
    const u32 window = S::C0SsboWindowBase(S::StageSlot::Compute);
    sass::Program p{MovCbuf(4, C(0, window)), MovCbuf(5, C(0, window + 4)), Ldg(0, 4), FaddCbuf(0, 0, C(3, 0))};
    StoreToSsbo(p, window, 1);
    p << Exit();
    const Translation t = Translate(BuildCompute(p));
    REQUIRE(t.Ok());
    const std::vector<u32>& good = t.stage->spirv;
    const u32 model = sp::ExecutionModel::GLCompute;
    CHECK(sp::Check(good, model).Ok());
    CHECK(!sp::Check(good, sp::ExecutionModel::Fragment).Ok()); // wrong stage

    auto reject = [&](const char* what, auto&& corrupt) {
        std::vector<u32> m = good;
        corrupt(m);
        const sp::Report r = sp::Check(m, model);
        INFO(what << ": " << r.error);
        CHECK(!r.Ok());
    };
    // locate the first instruction with `op` (and, for OpDecorate, the given decoration)
    auto find = [](const std::vector<u32>& m, u32 op, u32 decoration = 0) -> std::size_t {
        for (std::size_t pos = 5; pos < m.size(); pos += m[pos] >> 16) {
            if ((m[pos] & 0xFFFF) == op && (decoration == 0 || m[pos + 2] == decoration)) {
                return pos;
            }
        }
        return 0;
    };
    reject("bad magic", [](auto& m) { m[0] = 0x07230204; });
    reject("truncated", [](auto& m) { m.resize(m.size() - 1); });
    reject("bound too small", [](auto& m) { m[3] = 5; });
    reject("missing DescriptorSet decoration", [&](auto& m) {
        const std::size_t at = find(m, sp::Op::Decorate, sp::Decoration::DescriptorSet);
        REQUIRE(at != 0);
        m[at + 2] = 30; // Location
    });
    reject("duplicate (set, binding)", [&](auto& m) {
        const std::size_t first = find(m, sp::Op::Decorate, sp::Decoration::Binding);
        REQUIRE(first != 0);
        // make every Binding equal
        for (std::size_t pos = 5; pos < m.size(); pos += m[pos] >> 16) {
            if ((m[pos] & 0xFFFF) == sp::Op::Decorate && m[pos + 2] == sp::Decoration::Binding) {
                m[pos + 3] = m[first + 3];
            }
        }
    });
    reject("entry point function never defined", [&](auto& m) {
        const std::size_t at = find(m, sp::Op::EntryPoint);
        REQUIRE(at != 0);
        m[at + 2] = 0x7FFFFF; // far above any definition
    });
    reject("duplicate result id", [&](auto& m) {
        const std::size_t f = find(m, sp::Op::Function);
        const std::size_t l = find(m, sp::Op::Label);
        REQUIRE(f != 0);
        REQUIRE(l != 0);
        m[l + 1] = m[f + 2];
    });
}
