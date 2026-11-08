// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// A tiny in-test assembler for Maxwell (sm_50/52/53) machine code, so that the shader translator can be tested on programs that are
// written here instead of captured from a game. Header-only, no dependency on the library or on the shader recompiler.
//
// Where the encodings come from. There is no vendor ISA document; every encoding below was derived from the open sources that
// describe it and then PROVEN against the decoder the layer translates with (the vendored shader recompiler): tests/units/
// test_translator_sass.cpp decodes every word produced here with `Shader::Maxwell::Decode` and checks opcode and operand fields,
// and the translator tests check the meaning end to end (slots, bindings, SPIR-V operations). The bit patterns and field positions
// are facts about the hardware encoding; they were read from the opcode table (frontend/maxwell/maxwell.inc) and the instruction
// translators (frontend/maxwell/translate/impl/*.cpp) of the recompiler, nothing was copied from a dump. The same encodings are
// documented by the open-source gm107 tooling (envytools: the gm107 ISA description used by `envydis`; Mesa NAK's sm50 emitters;
// the `gm107` emitter of the uam shader compiler) -- cited as projects, not verified line by line here.
//
// Instruction word (64 bit, little endian):
//   bits 63..48   opcode (the table of maxwell.inc gives the leading 8..13 bits, the rest are modifiers of that instruction)
//   bits 19..16   guard predicate: bits 18..16 = predicate index (7 = PT, "always"), bit 19 = negate
//   bits  7..0    destination register (R255 = RZ, reads as zero, discards writes)
//   bits 15..8    source register A
//   other bits    per instruction (operand B/C as register at 20/39, constant buffer c[bank][offset/4] at 20..38, immediates)
//
// Scheduling control words. Maxwell code is a sequence of GROUPS of four 64-bit words: one control word followed by three
// instructions. The control word carries 21 bits per instruction (slot i at bit 21*i):
//   bits 3..0 stall count, bit 4 yield, bits 7..5 write barrier, bits 10..8 read barrier, bits 16..11 wait-barrier mask,
//   bits 20..17 operand reuse flags   (layout as documented for the Maxwell ISA by MaxAs, "control codes").
// The recompiler never looks at them: its program counter skips every fourth qword (frontend/maxwell/location.h), so the values only
// matter for realism. This assembler writes the conservative word "stall 15, no barriers" for every slot, and pads the last group
// with NOPs.

#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <vector>

namespace nvn_test::sass {

using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

inline constexpr u32 RZ = 255; ///< zero register
inline constexpr u32 PT = 7;   ///< always-true predicate

/// Constant buffer operand c[bank][byte_offset] (the encoding stores byte_offset / 4 in 14 bits, bank in 5 bits).
struct Cbuf {
    u32 bank;
    u32 byte_offset;
};
constexpr Cbuf C(u32 bank, u32 byte_offset) { return {bank, byte_offset}; }

namespace detail {

/// `value` into bits [pos, pos + width); throws when it does not fit (a test bug, never silently truncated).
constexpr u64 Put(u64 value, unsigned pos, unsigned width) {
    const u64 mask = width >= 64 ? ~0ull : ((1ull << width) - 1);
    if ((value & ~mask) != 0) {
        throw std::out_of_range("sass assembler: field value does not fit");
    }
    return value << pos;
}
/// Signed `value` into bits [pos, pos + width) (two's complement).
constexpr u64 PutSigned(std::int64_t value, unsigned pos, unsigned width) {
    const std::int64_t lo = -(std::int64_t{1} << (width - 1)), hi = (std::int64_t{1} << (width - 1)) - 1;
    if (value < lo || value > hi) {
        throw std::out_of_range("sass assembler: signed field value does not fit");
    }
    const u64 mask = (1ull << width) - 1;
    return (static_cast<u64>(value) & mask) << pos;
}

/// Opcode (the leading 16 bits of the word, '-' bits of the table zero), guard PT.
constexpr u64 Base(u64 top16) { return (top16 << 48) | (static_cast<u64>(PT) << 16); }

constexpr u64 Rd(u32 r) { return Put(r, 0, 8); }
constexpr u64 Ra(u32 r) { return Put(r, 8, 8); }
constexpr u64 Rb(u32 r) { return Put(r, 20, 8); }
constexpr u64 Rc(u32 r) { return Put(r, 39, 8); }
constexpr u64 CbufOperand(Cbuf c) {
    if (c.byte_offset % 4 != 0) {
        throw std::out_of_range("sass assembler: constant buffer offset must be a multiple of 4");
    }
    return Put(c.byte_offset / 4, 20, 14) | Put(c.bank, 34, 5);
}

} // namespace detail

/// Opcode constants: the leading 16 bits of the instruction, with the table's '-' (modifier) bits zero. The comment quotes the
/// bit pattern of the vendored decoder's opcode table (frontend/maxwell/maxwell.inc) they were taken from.
namespace op {
inline constexpr u64 kExit = 0xE300;     // 1110 0011 0000 ----
inline constexpr u64 kNop = 0x50B0;      // 0101 0000 1011 0---
inline constexpr u64 kMovReg = 0x5C98;   // 0101 1100 1001 1---
inline constexpr u64 kMovCbuf = 0x4C98;  // 0100 1100 1001 1---
inline constexpr u64 kMov32i = 0x0100;   // 0000 0001 0000 ----
inline constexpr u64 kFaddReg = 0x5C58;  // 0101 1100 0101 1---
inline constexpr u64 kFaddCbuf = 0x4C58; // 0100 1100 0101 1---
inline constexpr u64 kFadd32i = 0x0800;  // 0000 10-- ---- ----
inline constexpr u64 kFmulReg = 0x5C68;  // 0101 1100 0110 1---
inline constexpr u64 kFmulCbuf = 0x4C68; // 0100 1100 0110 1---
inline constexpr u64 kFmul32i = 0x1E00;  // 0001 1110 ---- ----
inline constexpr u64 kFfmaReg = 0x5980;  // 0101 1001 1--- ----
inline constexpr u64 kFfmaCr = 0x4980;   // 0100 1001 1--- ----   (B = constant buffer, C = register)
inline constexpr u64 kIaddReg = 0x5C10;  // 0101 1100 0001 0---
inline constexpr u64 kIadd32i = 0x1C00;  // 0001 110- ---- ----
inline constexpr u64 kS2r = 0xF0C8;      // 1111 0000 1100 1---
inline constexpr u64 kLdc = 0xEF90;      // 1110 1111 1001 0---
inline constexpr u64 kLdg = 0xEED0;      // 1110 1110 1101 0---
inline constexpr u64 kStg = 0xEED8;      // 1110 1110 1101 1---
inline constexpr u64 kAld = 0xEFD8;      // 1110 1111 1101 1---
inline constexpr u64 kAst = 0xEFF0;      // 1110 1111 1111 0---
inline constexpr u64 kIpa = 0xE000;      // 1110 0000 ---- ----
inline constexpr u64 kTex = 0xC000;      // 1100 0--- ---- ----   (bound handle: c[TextureBoundBuffer][offset])
inline constexpr u64 kTexB = 0xDE80;     // 1101 1110 10-- ----   (bindless: handle in a register)
inline constexpr u64 kTxq = 0xDF48;      // 1101 1111 0100 1---
} // namespace op

// ---- control flow ---------------------------------------------------------------------------------------------------------
/// EXIT (flow test field = T "always", guard PT). Words of real shaders read 0xE30000000007000F.
constexpr u64 Exit() { return detail::Base(op::kExit) | detail::Put(0xF, 0, 5); }
/// NOP (condition code field T). Real words read 0x50B0000000070F00.
constexpr u64 Nop() { return detail::Base(op::kNop) | detail::Put(0xF, 8, 5); }

// ---- moves ---------------------------------------------------------------------------------------------------------------
/// MOV Rd, Rb (all four byte lanes enabled).
constexpr u64 Mov(u32 rd, u32 rb) { return detail::Base(op::kMovReg) | detail::Rd(rd) | detail::Rb(rb) | detail::Put(0xF, 39, 4); }
/// MOV Rd, c[bank][offset].
constexpr u64 MovCbuf(u32 rd, Cbuf c) {
    return detail::Base(op::kMovCbuf) | detail::Rd(rd) | detail::CbufOperand(c) | detail::Put(0xF, 39, 4);
}
/// MOV32I Rd, imm32 (lane mask in bits 15..12).
constexpr u64 Mov32i(u32 rd, u32 imm) {
    return detail::Base(op::kMov32i) | detail::Rd(rd) | detail::Put(0xF, 12, 4) | detail::Put(imm, 20, 32);
}
constexpr u32 FloatBits(float f) {
    return std::bit_cast<u32>(f); // not memcpy: Bionic's fortified memcpy is not constexpr-usable (clang -Winvalid-constexpr)
}
constexpr u64 Mov32f(u32 rd, float value) { return Mov32i(rd, FloatBits(value)); }
/// S2R Rd, SR (special register number: 33 = SR_TID_X, 34 = TID_Y, 35 = TID_Z, 37 = CTAID_X, 17 = INVOCATION_ID, 0 = LANEID).
constexpr u64 S2r(u32 rd, u32 special_register) { return detail::Base(op::kS2r) | detail::Rd(rd) | detail::Put(special_register, 20, 8); }
inline constexpr u32 kSrTidX = 33, kSrTidY = 34, kSrTidZ = 35, kSrCtaidX = 37;

/// LDC Rd, c[bank][ra + offset] (32-bit, default mode). `ra` = RZ for a constant offset.
constexpr u64 Ldc(u32 rd, u32 ra, u32 bank, std::int32_t offset) {
    return detail::Base(op::kLdc) | detail::Rd(rd) | detail::Ra(ra) | detail::PutSigned(offset, 20, 16) | detail::Put(bank, 36, 5) |
           detail::Put(4, 48, 3); // size B32
}

// ---- floating point (32 bit, round to nearest, no modifiers) -----------------------------------------------------------------
constexpr u64 Fadd(u32 rd, u32 ra, u32 rb) { return detail::Base(op::kFaddReg) | detail::Rd(rd) | detail::Ra(ra) | detail::Rb(rb); }
constexpr u64 FaddCbuf(u32 rd, u32 ra, Cbuf c) { return detail::Base(op::kFaddCbuf) | detail::Rd(rd) | detail::Ra(ra) | detail::CbufOperand(c); }
constexpr u64 Fadd32f(u32 rd, u32 ra, float imm) {
    return detail::Base(op::kFadd32i) | detail::Rd(rd) | detail::Ra(ra) | detail::Put(FloatBits(imm), 20, 32);
}
constexpr u64 Fmul(u32 rd, u32 ra, u32 rb) { return detail::Base(op::kFmulReg) | detail::Rd(rd) | detail::Ra(ra) | detail::Rb(rb); }
constexpr u64 FmulCbuf(u32 rd, u32 ra, Cbuf c) { return detail::Base(op::kFmulCbuf) | detail::Rd(rd) | detail::Ra(ra) | detail::CbufOperand(c); }
constexpr u64 Fmul32f(u32 rd, u32 ra, float imm) {
    return detail::Base(op::kFmul32i) | detail::Rd(rd) | detail::Ra(ra) | detail::Put(FloatBits(imm), 20, 32);
}
/// FFMA Rd, Ra, Rb, Rc  (Rd = Ra * Rb + Rc)
constexpr u64 Ffma(u32 rd, u32 ra, u32 rb, u32 rc) {
    return detail::Base(op::kFfmaReg) | detail::Rd(rd) | detail::Ra(ra) | detail::Rb(rb) | detail::Rc(rc);
}
/// FFMA Rd, Ra, c[bank][offset], Rc
constexpr u64 FfmaCbuf(u32 rd, u32 ra, Cbuf b, u32 rc) {
    return detail::Base(op::kFfmaCr) | detail::Rd(rd) | detail::Ra(ra) | detail::CbufOperand(b) | detail::Rc(rc);
}

// ---- integer -------------------------------------------------------------------------------------------------------------
constexpr u64 Iadd(u32 rd, u32 ra, u32 rb) { return detail::Base(op::kIaddReg) | detail::Rd(rd) | detail::Ra(ra) | detail::Rb(rb); }
constexpr u64 Iadd32i(u32 rd, u32 ra, u32 imm) {
    return detail::Base(op::kIadd32i) | detail::Rd(rd) | detail::Ra(ra) | detail::Put(imm, 20, 32);
}

// ---- global memory (LDG/STG) -------------------------------------------------------------------------------------------------
enum class MemSize : u32 { U8, S8, U16, S16, B32, B64, B128 };
/// STG.E [Ra + offset], Rdata  -- `e`: 64-bit address in the register pair Ra:Ra+1 (the form compilers emit; without it the address is a
/// 32-bit register). The translator turns global accesses it can attribute to a c[0] storage-buffer entry into SSBO accesses.
constexpr u64 Stg(u32 addr_reg, u32 data_reg, std::int32_t offset = 0, MemSize size = MemSize::B32, bool e = true) {
    return detail::Base(op::kStg) | detail::Rd(data_reg) | detail::Ra(addr_reg) | detail::PutSigned(offset, 20, 24) |
           detail::Put(e ? 1 : 0, 45, 1) | detail::Put(static_cast<u32>(size), 48, 3);
}
/// LDG.E Rd, [Ra + offset]
constexpr u64 Ldg(u32 rd, u32 addr_reg, std::int32_t offset = 0, MemSize size = MemSize::B32, bool e = true) {
    return detail::Base(op::kLdg) | detail::Rd(rd) | detail::Ra(addr_reg) | detail::PutSigned(offset, 20, 24) |
           detail::Put(e ? 1 : 0, 45, 1) | detail::Put(static_cast<u32>(size), 48, 3);
}

// ---- attributes (vertex/fragment stages) -----------------------------------------------------------------------------------
/// Attribute addresses are byte offsets into the attribute space: Position X..W = 0x70..0x7c, generic n component c = 0x80 + 16 n + 4 c.
constexpr u32 AttrPosition(u32 component) { return 0x70 + 4 * component; }
constexpr u32 AttrGeneric(u32 index, u32 component = 0) { return 0x80 + 16 * index + 4 * component; }
/// ALD Rd, a[attribute] (one 32-bit element; vertex stage: no vertex index, no relative register).
constexpr u64 Ald(u32 rd, u32 attribute_byte_offset) {
    return detail::Base(op::kAld) | detail::Rd(rd) | detail::Ra(RZ) | detail::Put(attribute_byte_offset, 20, 10) | detail::Rc(RZ);
}
/// AST a[attribute], Rsrc (one 32-bit element).
constexpr u64 Ast(u32 attribute_byte_offset, u32 rsrc) {
    return detail::Base(op::kAst) | detail::Rd(rsrc) | detail::Ra(RZ) | detail::Put(attribute_byte_offset, 20, 10) | detail::Rc(RZ);
}
/// IPA Rd, a[attribute] (pass-through interpolation; fragment stage). The attribute is given as a byte offset like for ALD.
constexpr u64 Ipa(u32 rd, u32 attribute_byte_offset) {
    return detail::Base(op::kIpa) | detail::Rd(rd) | detail::Ra(RZ) | detail::Put(attribute_byte_offset / 4, 30, 8);
}

// ---- textures --------------------------------------------------------------------------------------------------------------
enum class TexKind : u32 { k1D, kArray1D, k2D, kArray2D, k3D, kArray3D, kCube, kArrayCube };
enum class TexLod : u32 { None = 0, LZ = 1, LB = 2, LL = 3 };
/// TEX with a BOUND handle: the 32-bit handle is read from c[2][c2_byte_offset] (the layer's handle table: slot s lives at 0x20 + 8 s).
/// Coordinates in Rcoord.., destination Rd.. receives the components selected by `mask`. The extra register (LOD/bias value) of the LB/LL
/// forms is not encoded here; use TexLod::None or LZ.
constexpr u64 Tex(u32 rd, u32 rcoord, u32 c2_byte_offset, TexKind kind = TexKind::k2D, u32 mask = 0xF, TexLod lod = TexLod::None) {
    if (c2_byte_offset % 4 != 0 || lod == TexLod::LB || lod == TexLod::LL) {
        throw std::out_of_range("sass assembler: TEX operand");
    }
    return detail::Base(op::kTex) | detail::Rd(rd) | detail::Ra(rcoord) | detail::Put(static_cast<u32>(kind), 28, 3) | detail::Put(mask, 31, 4) |
           detail::Put(c2_byte_offset / 4, 36, 13) | detail::Put(PT, 51, 3) | detail::Put(static_cast<u32>(lod), 55, 3);
}
/// TEX.B (bindless): the handle is the value of register Rhandle, which a preceding MOV/LDC must load from a constant buffer. The
/// translator accepts the handle only when it tracks back to c[2] (the NVN handle table).
constexpr u64 TexBindless(u32 rd, u32 rcoord, u32 rhandle, TexKind kind = TexKind::k2D, u32 mask = 0xF, TexLod lod = TexLod::None) {
    if (lod == TexLod::LB || lod == TexLod::LL) {
        throw std::out_of_range("sass assembler: TEX.B operand");
    }
    return detail::Base(op::kTexB) | detail::Rd(rd) | detail::Ra(rcoord) | detail::Rb(rhandle) | detail::Put(static_cast<u32>(kind), 28, 3) |
           detail::Put(mask, 31, 4) | detail::Put(PT, 51, 3) | detail::Put(static_cast<u32>(lod), 37, 3);
}
/// TXQ.DIMENSION with a bound handle c[2][c2_byte_offset]: texture size query; Rlod holds the mip level (RZ = 0). The dimensionality of the
/// result comes from the texture type the layer reports for the slot (the specialisation answer), not from the instruction.
constexpr u64 TxqDimension(u32 rd, u32 rlod, u32 c2_byte_offset, u32 mask = 0x3) {
    return detail::Base(op::kTxq) | detail::Rd(rd) | detail::Ra(rlod) | detail::Put(1, 22, 3) | detail::Put(mask, 31, 4) |
           detail::Put(c2_byte_offset / 4, 36, 13);
}

// ---------------------------------------------------------------------------------------------------------------------------
// Program: instruction list -> code bytes with the scheduling control words
// ---------------------------------------------------------------------------------------------------------------------------
inline constexpr u64 kSchedSlot = 0x7EF; ///< stall 15, yield 0, write barrier 7 (none), read barrier 7 (none), wait mask 0, reuse 0
inline constexpr u64 kSchedWord = kSchedSlot | (kSchedSlot << 21) | (kSchedSlot << 42);
inline constexpr u32 kGroupInstructions = 3;
inline constexpr u32 kGroupBytes = 32;

class Program {
public:
    Program() = default;
    Program(std::initializer_list<u64> instructions) : insns_(instructions) {}
    Program& Add(u64 instruction) {
        insns_.push_back(instruction);
        return *this;
    }
    Program& operator<<(u64 instruction) { return Add(instruction); }

    [[nodiscard]] std::size_t InstructionCount() const { return insns_.size(); }
    [[nodiscard]] const std::vector<u64>& Instructions() const { return insns_; }

    /// Bytes of the code: ceil(n / 3) groups of 32 bytes (control word + 3 instruction slots, the unused slots are NOPs).
    [[nodiscard]] std::size_t ByteSize() const { return ((insns_.size() + 2) / 3) * kGroupBytes; }

    /// The qwords of the code including the control words.
    [[nodiscard]] std::vector<u64> Qwords() const {
        std::vector<u64> out;
        out.reserve(ByteSize() / 8);
        for (std::size_t i = 0; i < insns_.size(); i += kGroupInstructions) {
            out.push_back(kSchedWord);
            for (std::size_t k = 0; k < kGroupInstructions; ++k) {
                out.push_back(i + k < insns_.size() ? insns_[i + k] : Nop());
            }
        }
        return out;
    }
    [[nodiscard]] std::vector<u8> Bytes() const {
        const std::vector<u64> q = Qwords();
        std::vector<u8> out(q.size() * 8);
        std::memcpy(out.data(), q.data(), out.size());
        return out;
    }

private:
    std::vector<u64> insns_;
};

} // namespace nvn_test::sass
