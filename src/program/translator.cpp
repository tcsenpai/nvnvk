// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "program/translator.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <exception>

#include "program/shader_translator_adapter.h"
#include "shader_recompiler/backend/bindings.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/maxwell/control_flow.h"
#include "shader_recompiler/frontend/maxwell/translate_program.h"
#include "shader_recompiler/object_pool.h"
#include "shader_recompiler/runtime_info.h"
#include "program/nvn_environment.h"

namespace NvnVk::Shaders {

static_assert(static_cast<u32>(TexType::Color1D) == static_cast<u32>(Shader::TextureType::Color1D));
static_assert(static_cast<u32>(TexType::Color2DRect) == static_cast<u32>(Shader::TextureType::Color2DRect));
static_assert(static_cast<u32>(TexType::ColorArrayCube) == static_cast<u32>(Shader::TextureType::ColorArrayCube));
static_assert(static_cast<u32>(AttribType::Float) == static_cast<u32>(Shader::AttributeType::Float));
static_assert(static_cast<u32>(AttribType::UnsignedScaled) == static_cast<u32>(Shader::AttributeType::UnsignedScaled));
static_assert(static_cast<u32>(AttribType::Disabled) == static_cast<u32>(Shader::AttributeType::Disabled));

namespace {

using Clock = std::chrono::steady_clock;

struct Pools {
    Shader::ObjectPool<Shader::IR::Inst> inst{8192};
    Shader::ObjectPool<Shader::IR::Block> block{32};
    Shader::ObjectPool<Shader::Maxwell::Flow::Block> flow_block{32};
    void Release() {
        flow_block.ReleaseContents();
        block.ReleaseContents();
        inst.ReleaseContents();
    }
};

TexType ToTexType(Shader::TextureType t) { return static_cast<TexType>(t); }

void SetError(std::string* error, std::string text) {
    if (error) {
        *error = std::move(text);
    }
}

/// Dense recompiler binding -> universal binding. Returns an error text when the shader needs something the model cannot
/// express. Dense order = EmitContext order (constant buffers, storage buffers, texture buffers, image buffers, textures,
/// images; one binding per descriptor).
std::string BuildRemap(const Shader::Info& info, StageSlot stage, std::vector<u32>& remap, StageInterface& iface) {
    remap.clear();
    for (const auto& desc : info.constant_buffer_descriptors) {
        if (desc.count != 1) {
            return "constant buffer array (count " + std::to_string(desc.count) + ")";
        }
        if (desc.index >= kNumUbo) {
            return "constant buffer index c[" + std::to_string(desc.index) + "] is out of the NVN range";
        }
        if (desc.index == 2) {
            return "c[2] (texture handle table) is read dynamically as a uniform buffer";
        }
        remap.push_back(kUboBase + desc.index);
        const u32 used = info.uses_global_memory ? 65536u : info.constant_buffer_used_sizes[desc.index];
        iface.ubos.push_back({desc.index, used});
    }
    const auto hex = [](u32 v) {
        char b[16];
        std::snprintf(b, sizeof(b), "%x", v);
        return std::string{b};
    };
    for (const auto& desc : info.storage_buffers_descriptors) {
        if (desc.count != 1) {
            return "storage buffer array (count " + std::to_string(desc.count) + ")";
        }
        const int slot = desc.cbuf_index == 0 ? StorageSlotFromC0Offset(stage, desc.cbuf_offset) : -1;
        if (slot >= 0) {
            StageInterface::Ssbo s{static_cast<u32>(slot), desc.cbuf_offset, desc.is_written};
            remap.push_back(s.Binding());
            iface.ssbos.push_back(s);
            continue;
        }
        // compute: a uniform buffer binding read with global loads through the compute uniform buffer table
        const int ubo = desc.cbuf_index == 0 ? ComputeUniformSlotFromC0Offset(stage, desc.cbuf_offset) : -1;
        if (ubo >= 0) {
            if (desc.is_written) {
                return "compute shader writes NVN uniform buffer " + std::to_string(ubo) + " through its c[0][0x" +
                       hex(desc.cbuf_offset) + "] entry";
            }
            StageInterface::Ssbo s{static_cast<u32>(ubo), desc.cbuf_offset, false, StageInterface::Ssbo::Source::Uniform};
            remap.push_back(s.Binding());
            iface.ssbos.push_back(s);
            continue;
        }
        std::string all;
        for (const auto& d : info.storage_buffers_descriptors) {
            all += " " + std::to_string(d.cbuf_index) + ":0x" + hex(d.cbuf_offset);
        }
        return "storage buffer descriptor at c[" + std::to_string(desc.cbuf_index) + "][0x" + hex(desc.cbuf_offset) +
               "] is outside the stage's NVN storage buffer table (descriptor c[0] offsets:" + all + ")";
    }
    if (!info.texture_buffer_descriptors.empty()) {
        return "texture buffers (TEXTURE_BUFFER targets) are not supported";
    }
    if (!info.image_buffer_descriptors.empty()) {
        return "image buffers are not supported";
    }
    for (const auto& desc : info.texture_descriptors) {
        if (desc.count != 1 || desc.has_secondary) {
            return "texture descriptor arrays / separate sampler handles are not supported";
        }
        StageInterface::Tex t{0, ToTexType(desc.type), desc.is_depth, desc.is_multisample, desc.is_integer};
        int slot = desc.cbuf_index == 2 ? TextureSlotFromC2Offset(desc.cbuf_offset) : -1;
        if (slot < 0 && desc.cbuf_index == 2) {
            // a texture instruction on an image handle (TXQ = imageSize(): Maxwell has no surface size query)
            slot = ImageSlotFromC2Offset(desc.cbuf_offset);
            t.from_image_table = slot >= 0;
        }
        if (slot < 0) {
            return "texture handle read from c[" + std::to_string(desc.cbuf_index) + "][" +
                   std::to_string(desc.cbuf_offset) + "] (bindless handle outside the c[2] table)";
        }
        t.slot = static_cast<u32>(slot);
        remap.push_back(t.Binding());
        iface.textures.push_back(t);
    }
    for (const auto& desc : info.image_descriptors) {
        if (desc.count != 1) {
            return "image descriptor arrays are not supported";
        }
        const int slot = desc.cbuf_index == 2 ? ImageSlotFromC2Offset(desc.cbuf_offset) : -1;
        if (slot < 0) {
            return "image handle read from c[" + std::to_string(desc.cbuf_index) + "][" +
                   std::to_string(desc.cbuf_offset) + "] (outside the c[2] image table)";
        }
        remap.push_back(kImgBase + static_cast<u32>(slot));
        iface.images.push_back({static_cast<u32>(slot), ToTexType(desc.type), desc.is_written, desc.is_read,
                                desc.is_integer});
    }
    return {};
}

/// Exact end (bytes, NOT rounded) of the highest read with an immediate offset per cbuf index, from the final IR. The recompiler's
/// Info::constant_buffer_used_sizes rounds the extent up to 16 bytes, which made every cbuf bound with a size that is not a multiple of
/// 16 look like a static overread (bound 4536 / "used" 4544 when the last read is a u32 at 4532). Dynamic offsets are covered by the
/// recompiler's 64 KiB answer, so only the immediate reads matter here.
std::array<u32, kNumUbo> StaticCbufEnds(const Shader::IR::Program& program) {
    std::array<u32, kNumUbo> end{};
    for (const Shader::IR::Block* block : program.blocks) {
        for (const Shader::IR::Inst& inst : block->Instructions()) {
            u32 bytes = 0;
            switch (inst.GetOpcode()) {
            case Shader::IR::Opcode::GetCbufU8:
            case Shader::IR::Opcode::GetCbufS8: bytes = 1; break;
            case Shader::IR::Opcode::GetCbufU16:
            case Shader::IR::Opcode::GetCbufS16: bytes = 2; break;
            case Shader::IR::Opcode::GetCbufU32:
            case Shader::IR::Opcode::GetCbufF32: bytes = 4; break;
            case Shader::IR::Opcode::GetCbufU32x2: bytes = 8; break;
            default: continue;
            }
            const Shader::IR::Value index{inst.Arg(0)};
            const Shader::IR::Value offset{inst.Arg(1)};
            if (index.IsImmediate() && offset.IsImmediate() && index.U32() < kNumUbo) {
                end[index.U32()] = std::max(end[index.U32()], offset.U32() + bytes);
            }
        }
    }
    return end;
}

u32 GenericMask(const Shader::VaryingState& state) {
    u32 mask = 0;
    for (u32 i = 0; i < 32; ++i) {
        if (state.Generic(i)) {
            mask |= 1u << i;
        }
    }
    return mask;
}

} // namespace

u8 AnswerTable::Lookup(QueryId id) const {
    for (std::size_t i = 0; i < queries.size() && i < answers.size(); ++i) {
        if (queries[i] == id) {
            return answers[i];
        }
    }
    return DefaultAnswer(id.kind);
}

u8 AnswerFor(const SpecInputs& inputs, StageSlot stage, QueryId id, u8 unknown) {
    switch (id.kind) {
    case QueryKind::VertexAttribute:
        if (id.slot < inputs.vertex_attribute_types.size() &&
            inputs.vertex_attribute_types[id.slot] != AttribType::Disabled) {
            return static_cast<u8>(inputs.vertex_attribute_types[id.slot]);
        }
        return unknown;
    case QueryKind::Texture:
    case QueryKind::Image: {
        if (!inputs.textures) {
            return unknown;
        }
        const TextureAnswer a = id.kind == QueryKind::Texture ? inputs.textures->SampledTexture(stage, id.slot)
                                                               : inputs.textures->StorageImage(stage, id.slot);
        return a.valid ? EncodeTexture(a.type, a.is_integer) : unknown;
    }
    case QueryKind::AlphaTest: {
        // always known from draw state; the reference only matters (and only creates variants) while a test is enabled
        const u8 func = EncodeAlphaFunc(inputs.alpha_func);
        if (id.slot == kAlphaQueryFunc) {
            return func;
        }
        if (func == kAlphaFuncAlways || id.slot < kAlphaQueryRef || id.slot >= kAlphaQueryRef + 4) {
            return 0;
        }
        u8 ref[4];
        std::memcpy(ref, &inputs.alpha_ref, sizeof(ref));
        return ref[id.slot - kAlphaQueryRef];
    }
    }
    return 0;
}

bool PatchSpirvDescriptors(std::vector<u32>& spirv, const std::vector<u32>& remap, u32 set_index) {
    constexpr u32 kOpDecorate = 71;
    constexpr u32 kDecorationBinding = 33;
    constexpr u32 kDecorationDescriptorSet = 34;
    if (spirv.size() < 5) {
        return false;
    }
    bool ok = true;
    std::size_t pos = 5; // header
    while (pos < spirv.size()) {
        const u32 word = spirv[pos];
        const u32 count = word >> 16;
        const u32 op = word & 0xffff;
        if (count == 0 || pos + count > spirv.size()) {
            return false;
        }
        if (op == kOpDecorate && count >= 4) {
            if (spirv[pos + 2] == kDecorationBinding) {
                const u32 dense = spirv[pos + 3];
                if (dense < remap.size()) {
                    spirv[pos + 3] = remap[dense];
                } else {
                    ok = false;
                }
            } else if (spirv[pos + 2] == kDecorationDescriptorSet) {
                spirv[pos + 3] = set_index;
            }
        }
        pos += count;
    }
    return ok;
}

namespace {

/// Fills RuntimeInfo::xfb_varyings from the stream-out layout of the control section and checks it against what the shader
/// stores. The recompiler decorates the generic outputs (XfbBuffer / XfbStride / Offset); the layout is a property of the
/// blob, so the translation stays a pure function of it. Returns a problem description or "".
std::string ApplyXfb(const TranslatorConfig& config, const ShaderBlob& blob, const Shader::Info& info,
                     Shader::RuntimeInfo& runtime) {
    const XfbLayout& x = blob.info.xfb;
    if (!x.unsupported.empty()) {
        return x.unsupported;
    }
    if (!x.any) {
        return {};
    }
    if (!config.transform_feedback) {
        return "the program declares transform feedback but VK_EXT_transform_feedback is not enabled on the device";
    }
    u32 count = 0;
    for (u32 k = 0; k < kXfbBuffers; ++k) {
        const XfbBufferLayout& b = x.buffers[k];
        if (!b.active) {
            continue;
        }
        if (!info.stores.Generic(b.generic)) {
            return "transform feedback captures generic " + std::to_string(b.generic) + " which the shader never writes";
        }
        const u32 attribute = static_cast<u32>(Shader::IR::Attribute::Generic0X) + 4 * b.generic;
        runtime.xfb_varyings[attribute] = {.buffer = k, .stream = 0, .stride = b.stride, .offset = 0, .components = b.components};
        count = std::max(count, attribute + 1);
    }
    runtime.xfb_count = count;
    // Stream-out programs are drawn as POINTS: Vulkan requires a statically written PointSize for that topology
    // (VUID-vkCmdDraw-primitiveTopology-10748) and the Maxwell shader may not write one.
    if (!info.stores[Shader::IR::Attribute::PointSize]) {
        runtime.fixed_state_point_size = 1.0f;
    }
    return {};
}

std::unique_ptr<TranslatedStage> TranslateOnce(const TranslatorConfig& config, const ShaderBlob& blob,
                                               const AnswerTable& answers, std::string* error, TranslateStats* stats,
                                               bool* atomic_images) {
    thread_local Pools pools;
    NvnEnvironment env{blob, answers};
    auto result = std::make_unique<TranslatedStage>();
    StageInterface& iface = result->iface;
    iface.stage = blob.stage;
    std::vector<u32> remap;
    std::string problem;
    try {
        const auto t0 = Clock::now();
        Shader::Maxwell::Flow::CFG cfg{env, pools.flow_block, env.CfgStart(), false};
        Shader::IR::Program program =
            Shader::Maxwell::TranslateProgram(pools.inst, pools.block, env, cfg, config.host_info);
        const auto t1 = Clock::now();
        const Shader::Info& info = program.info;
        *atomic_images = info.uses_atomic_image_u32;

        problem = BuildRemap(info, blob.stage, remap, iface);
        if (problem.empty()) {
            const std::array<u32, kNumUbo> ends = StaticCbufEnds(program);
            for (auto& ubo : iface.ubos) {
                ubo.static_end = ubo.cbuf < kNumUbo ? ends[ubo.cbuf] : 0;
            }
        }
        if (problem.empty() && (info.uses_render_area || info.uses_rescaling_uniform)) {
            problem = "shader needs the render-area / resolution-rescaling push constants (disable resolution scaling "
                      "in native NVN mode)";
        }
        if (problem.empty()) {
            if (blob.stage == StageSlot::Compute) {
                result->spirv = Shader::Backend::SPIRV::EmitSPIRV(config.profile, program);
            } else {
                Shader::RuntimeInfo runtime;
                std::array<u32, 32> input_types{};
                for (u32 i = 0; i < 32; ++i) {
                    input_types[i] = blob.stage == StageSlot::Vertex
                                         ? answers.Lookup({QueryKind::VertexAttribute, static_cast<u8>(i)})
                                         : kDefaultAttributeAnswer;
                }
                // alpha test (nvnColorStateSetAlphaTest + nvnCommandBufferSetAlphaRef): a specialisation of fragment shaders that write
                // render target 0; the recompiler compares RT0 alpha with the reference and discards (RuntimeInfo::alpha_test_*)
                u8 alpha_func = kAlphaFuncAlways;
                float alpha_ref = 0.0f;
                if (blob.stage == StageSlot::Fragment) {
                    alpha_func = answers.Lookup({QueryKind::AlphaTest, kAlphaQueryFunc});
                    std::array<u8, 4> ref_bytes{};
                    for (u32 b = 0; b < 4; ++b) {
                        ref_bytes[b] = answers.Lookup({QueryKind::AlphaTest, static_cast<u8>(kAlphaQueryRef + b)});
                    }
                    std::memcpy(&alpha_ref, ref_bytes.data(), sizeof(alpha_ref));
                }
                ShaderTranslatorAdapter::FillRuntimeInfo(runtime, input_types, alpha_func, alpha_ref);
                Shader::Maxwell::ConvertLegacyToGeneric(program, runtime);
                problem = ApplyXfb(config, blob, info, runtime);
                if (problem.empty()) {
                    Shader::Backend::Bindings bindings;
                    result->spirv = Shader::Backend::SPIRV::EmitSPIRV(config.profile, runtime, program, bindings);
                }
            }
        }
        const auto t2 = Clock::now();
        if (stats) {
            stats->front_end_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            stats->back_end_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        }
        // interface facts
        iface.generic_loads = GenericMask(info.loads);
        iface.generic_stores = GenericMask(info.stores);
        if (blob.stage == StageSlot::Vertex) {
            iface.vertex_input_mask = iface.generic_loads;
        }
        for (u32 i = 0; i < 8; ++i) {
            if (info.stores_frag_color[i]) {
                iface.fragment_color_mask |= 1u << i;
            }
        }
        iface.fragment_writes_depth = info.stores_frag_depth;
        iface.fragment_uses_demote = info.uses_demote_to_helper_invocation;
        iface.workgroup = blob.info.workgroup;
        iface.shared_memory_size = blob.info.shared_size;
        for (const auto& ubo : iface.ubos) {
            if (ubo.cbuf == 1) {
                iface.c1_bytes = ubo.declared_size;
            }
        }
    } catch (const Shader::Exception& e) {
        problem = std::string{"shader_recompiler: "} + e.what();
    } catch (const std::exception& e) {
        problem = std::string{"exception: "} + e.what();
    }
    pools.Release();
    if (problem.empty()) {
        for (const std::string& p : env.Problems()) {
            problem += (problem.empty() ? "" : "; ") + p;
        }
    }
    if (problem.empty() && env.OutOfRangeInstructionReads() != 0) {
        problem = std::to_string(env.OutOfRangeInstructionReads()) + " instruction reads outside the data section";
    }
    if (!problem.empty()) {
        SetError(error, problem);
        return nullptr;
    }
    if (!PatchSpirvDescriptors(result->spirv, remap, blob.stage == StageSlot::Compute ? 0 : static_cast<u32>(blob.stage))) {
        SetError(error, "internal: generated SPIR-V has a descriptor binding outside the recompiler's descriptor list");
        return nullptr;
    }
    // queries: what the environment was asked + the vertex attributes the shader loads + the alpha test of render target 0
    std::set<QueryId> queries = env.Queries();
    if (blob.stage == StageSlot::Vertex) {
        for (u32 i = 0; i < 32; ++i) {
            if (iface.vertex_input_mask & (1u << i)) {
                queries.insert({QueryKind::VertexAttribute, static_cast<u8>(i)});
            }
        }
    }
    if (blob.stage == StageSlot::Fragment && (iface.fragment_color_mask & 1u) != 0) {
        for (u8 slot = 0; slot < kAlphaQueryCount; ++slot) {
            queries.insert({QueryKind::AlphaTest, slot});
        }
    }
    for (const QueryId& q : queries) {
        iface.queries.push_back(q);
        iface.answers.push_back(answers.Lookup(q));
    }
    std::sort(iface.ubos.begin(), iface.ubos.end(), [](auto& a, auto& b) { return a.cbuf < b.cbuf; });
    std::sort(iface.ssbos.begin(), iface.ssbos.end(), [](auto& a, auto& b) { return a.Binding() < b.Binding(); });
    std::sort(iface.textures.begin(), iface.textures.end(), [](auto& a, auto& b) { return a.Binding() < b.Binding(); });
    std::sort(iface.images.begin(), iface.images.end(), [](auto& a, auto& b) { return a.slot < b.slot; });
    return result;
}

} // namespace

std::unique_ptr<TranslatedStage> TranslateStage(const TranslatorConfig& config, const ShaderBlob& blob,
                                                const AnswerTable& answers, std::string* error,
                                                TranslateStats* stats) {
    bool atomic_images = false;
    auto result = TranslateOnce(config, blob, answers, error, stats, &atomic_images);
    if (!result || !atomic_images) {
        return result;
    }
    // Image atomics operate on R32_UINT images: the OpImageTexelPointer result type must be the image's *integer* sampled
    // type, so assume integer images for this shader (the draw path's answer for a real R32_UINT image agrees, and
    // VariantFor compares against the answers the default variant was actually translated with).
    AnswerTable fixed;
    fixed.queries = result->iface.queries;
    fixed.answers = result->iface.answers;
    bool changed = false;
    for (std::size_t i = 0; i < fixed.queries.size(); ++i) {
        if (fixed.queries[i].kind == QueryKind::Image && !DecodeIsInteger(fixed.answers[i])) {
            fixed.answers[i] = EncodeTexture(DecodeTexType(fixed.answers[i]), true);
            changed = true;
        }
    }
    if (!changed) {
        return result;
    }
    TranslateStats second;
    auto redone = TranslateOnce(config, blob, fixed, error, stats ? &second : nullptr, &atomic_images);
    if (stats && redone) {
        stats->front_end_ms += second.front_end_ms;
        stats->back_end_ms += second.back_end_ms;
    }
    return redone;
}

// ---------------------------------------------------------------------------------------------------------
// Serialisation
// ---------------------------------------------------------------------------------------------------------
namespace {

struct Writer {
    std::vector<u8>& out;
    void U32(u32 v) {
        const u8* p = reinterpret_cast<const u8*>(&v);
        out.insert(out.end(), p, p + 4);
    }
    void Bool(bool v) { out.push_back(v ? 1 : 0); }
    void Byte(u8 v) { out.push_back(v); }
};

struct Reader {
    std::span<const u8> in;
    std::size_t& pos;
    bool ok{true};
    u32 U32() {
        u32 v{};
        if (pos + 4 > in.size()) {
            ok = false;
            return 0;
        }
        std::memcpy(&v, in.data() + pos, 4);
        pos += 4;
        return v;
    }
    u8 Byte() {
        if (pos + 1 > in.size()) {
            ok = false;
            return 0;
        }
        return in[pos++];
    }
    bool Bool() { return Byte() != 0; }
    u32 Count() {
        const u32 n = U32();
        if (n > 4096) {
            ok = false;
            return 0;
        }
        return n;
    }
};

} // namespace

void SerializeInterface(const StageInterface& iface, std::vector<u8>& out) {
    Writer w{out};
    w.U32(static_cast<u32>(iface.stage));
    w.U32(static_cast<u32>(iface.ubos.size()));
    for (const auto& u : iface.ubos) { w.U32(u.cbuf); w.U32(u.declared_size); }
    w.U32(static_cast<u32>(iface.ssbos.size()));
    for (const auto& s : iface.ssbos) { w.U32(s.slot); w.U32(s.c0_offset); w.Bool(s.written); w.Byte(static_cast<u8>(s.source)); }
    w.U32(static_cast<u32>(iface.textures.size()));
    for (const auto& t : iface.textures) {
        w.U32(t.slot); w.Byte(static_cast<u8>(t.type)); w.Bool(t.is_depth); w.Bool(t.is_multisample); w.Bool(t.is_integer);
        w.Bool(t.from_image_table);
    }
    w.U32(static_cast<u32>(iface.images.size()));
    for (const auto& t : iface.images) {
        w.U32(t.slot); w.Byte(static_cast<u8>(t.type)); w.Bool(t.is_written); w.Bool(t.is_read); w.Bool(t.is_integer);
    }
    w.U32(static_cast<u32>(iface.queries.size()));
    for (std::size_t i = 0; i < iface.queries.size(); ++i) {
        w.Byte(static_cast<u8>(iface.queries[i].kind));
        w.Byte(iface.queries[i].slot);
        w.Byte(iface.answers[i]);
    }
    w.U32(iface.vertex_input_mask);
    w.U32(iface.fragment_color_mask);
    w.Bool(iface.fragment_writes_depth);
    w.Bool(iface.fragment_uses_demote);
    for (u32 v : iface.workgroup) w.U32(v);
    w.U32(iface.shared_memory_size);
    w.U32(iface.generic_loads);
    w.U32(iface.generic_stores);
    w.U32(iface.c1_bytes);
    // optional trailer (records written before it ended at c1_bytes): the exact static read end of every ubo, in ubos order
    w.U32(static_cast<u32>(iface.ubos.size()));
    for (const auto& u : iface.ubos) w.U32(u.static_end);
}

bool DeserializeInterface(std::span<const u8> in, std::size_t& offset, StageInterface& iface) {
    Reader r{in, offset};
    iface = {};
    const u32 stage = r.U32();
    if (stage >= kStageSlotCount) {
        return false;
    }
    iface.stage = static_cast<StageSlot>(stage);
    for (u32 n = r.Count(), i = 0; i < n && r.ok; ++i) {
        StageInterface::Ubo u;
        u.cbuf = r.U32();
        u.declared_size = r.U32();
        iface.ubos.push_back(u);
    }
    for (u32 n = r.Count(), i = 0; i < n && r.ok; ++i) {
        StageInterface::Ssbo s;
        s.slot = r.U32();
        s.c0_offset = r.U32();
        s.written = r.Bool();
        const u8 source = r.Byte();
        if (source > static_cast<u8>(StageInterface::Ssbo::Source::Uniform)) {
            return false;
        }
        s.source = static_cast<StageInterface::Ssbo::Source>(source);
        iface.ssbos.push_back(s);
    }
    for (u32 n = r.Count(), i = 0; i < n && r.ok; ++i) {
        StageInterface::Tex t;
        t.slot = r.U32();
        t.type = static_cast<TexType>(r.Byte());
        t.is_depth = r.Bool();
        t.is_multisample = r.Bool();
        t.is_integer = r.Bool();
        t.from_image_table = r.Bool();
        iface.textures.push_back(t);
    }
    for (u32 n = r.Count(), i = 0; i < n && r.ok; ++i) {
        StageInterface::Img t;
        t.slot = r.U32();
        t.type = static_cast<TexType>(r.Byte());
        t.is_written = r.Bool();
        t.is_read = r.Bool();
        t.is_integer = r.Bool();
        iface.images.push_back(t);
    }
    for (u32 n = r.Count(), i = 0; i < n && r.ok; ++i) {
        QueryId q;
        q.kind = static_cast<QueryKind>(r.Byte());
        q.slot = r.Byte();
        iface.queries.push_back(q);
        iface.answers.push_back(r.Byte());
    }
    iface.vertex_input_mask = r.U32();
    iface.fragment_color_mask = r.U32();
    iface.fragment_writes_depth = r.Bool();
    iface.fragment_uses_demote = r.Bool();
    for (u32& v : iface.workgroup) v = r.U32();
    iface.shared_memory_size = r.U32();
    iface.generic_loads = r.U32();
    iface.generic_stores = r.U32();
    iface.c1_bytes = r.U32();
    if (r.ok && r.pos < r.in.size()) {
        const u32 n = r.Count();
        if (n != iface.ubos.size()) {
            return false;
        }
        for (auto& u : iface.ubos) u.static_end = r.U32();
    }
    return r.ok;
}

} // namespace NvnVk::Shaders
