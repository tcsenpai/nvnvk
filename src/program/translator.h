// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SASS -> SPIR-V translation of one NVN shader stage with src/shader_recompiler (the host's copy, see
// docs/shader-translation.md), the NVN Environment, and the rewrite of the generated descriptor
// decorations onto the universal descriptor model (program_abi.h). Thread-safe: every call uses its own pools/environment.

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/profile.h"
#include "program/program_abi.h"
#include "program/program_spec.h"

namespace NvnVk::Shaders {

/// Translator configuration derived from the Vulkan device (MakeShaderHostConfig in shader_host.h) or hand-built by tests.
struct TranslatorConfig {
    Shader::Profile profile;
    Shader::HostTranslateInfo host_info;
    /// VK_EXT_transform_feedback is enabled on the device: stages whose control section declares a stream-out layout get
    /// XfbBuffer/XfbStride/Offset decorations. Without it such stages fail to translate (loudly).
    bool transform_feedback{};
};

/// Everything the draw path and the pipeline need to know about a translated stage. Serialised into the disk cache next to
/// the shader binary, so a cache hit never needs the SPIR-V.
struct StageInterface {
    StageSlot stage{StageSlot::Vertex};

    struct Ubo {
        u32 cbuf{};          ///< cbuf index = binding = kUboBase + cbuf (0 = driver table, 1 = static, 3.. = NVN uniform buffer cbuf-3)
        u32 declared_size{}; ///< bytes the shader may read (declared array size); the bound range should cover them
        /// exact end of the highest read with an immediate offset (declared_size is that rounded up to 16, or 64 KiB when an offset is
        /// dynamic); 0 = unknown (interface from a cache record written before this field existed)
        u32 static_end{};
    };
    /// A buffer the shader accesses with global loads/stores through a {addr, size} entry of c[0].
    struct Ssbo {
        enum class Source : u8 {
            Storage, ///< NVN storage buffer `slot` (the stage's storage buffer window); binding = kSsboBase + slot
            Uniform, ///< compute: NVN uniform buffer binding `slot` (compute uniform buffer table, read-only); binding = kGlobalUboBase + slot
        };
        u32 slot{};
        u32 c0_offset{};     ///< offset of its {addr, size} entry in c[0]
        bool written{};
        Source source{Source::Storage};
        [[nodiscard]] u32 Binding() const { return (source == Source::Uniform ? kGlobalUboBase : kSsboBase) + slot; }
    };
    struct Tex {
        u32 slot{};          ///< NVN texture binding slot (c[2][0x20 + 8 * slot]), or the image slot when `from_image_table`
        TexType type{};      ///< the image type the shader was compiled for: the bound view must have it
        bool is_depth{};
        bool is_multisample{};
        bool is_integer{};
        /// the texture instruction reads its handle from the image table (c[2][0x120 + 8 * slot]): it uses the IMAGE bound at `slot`
        /// (TXQ for imageSize()); binding = kImgTexBase + slot
        bool from_image_table{};
        [[nodiscard]] u32 Binding() const { return (from_image_table ? kImgTexBase : kTexBase) + slot; }
    };
    struct Img {
        u32 slot{};          ///< NVN image binding slot (c[2][0x120 + 8 * slot]); binding = kImgBase + slot
        TexType type{};
        bool is_written{};
        bool is_read{};
        bool is_integer{};
    };
    std::vector<Ubo> ubos;
    std::vector<Ssbo> ssbos;
    std::vector<Tex> textures;
    std::vector<Img> images;

    /// Specialisation inputs the translator asked for, sorted. Their answers form the variant key.
    std::vector<QueryId> queries;
    /// Answers the interface was translated with (same order as `queries`).
    std::vector<u8> answers;

    u32 vertex_input_mask{};           ///< vertex stage: generic attribute locations the shader loads
    u32 fragment_color_mask{};         ///< fragment stage: colour outputs written (bit i = attachment i)
    bool fragment_writes_depth{};
    bool fragment_uses_demote{};
    std::array<u32, 3> workgroup{};    ///< compute
    u32 shared_memory_size{};          ///< compute
    u32 generic_loads{};               ///< bit i = generic attribute i is read (fragment: interpolants; vertex: inputs)
    u32 generic_stores{};              ///< bit i = generic attribute i is written (vertex/geometry outputs)
    u32 c1_bytes{};                    ///< size of the static constant buffer the shader declares (c[1] used as UBO)
};

struct TranslatedStage {
    std::vector<u32> spirv; ///< descriptor decorations already rewritten
    StageInterface iface;
};

struct TranslateStats {
    double front_end_ms{};
    double back_end_ms{};
};

/// Answers for the specialisation queries of one translation: `answers` is looked up by QueryId, missing ids answer the
/// default. May be empty (all default).
struct AnswerTable {
    std::vector<QueryId> queries;
    std::vector<u8> answers;
    [[nodiscard]] u8 Lookup(QueryId id) const;
};

/// Translates `blob`. On failure returns nullptr and describes the reason (exceptions of the recompiler, features the
/// descriptor model cannot express: texture buffers, descriptor arrays, bindless handles outside c[2], dynamic c[2] reads,
/// SSBOs outside the NVN table window, render-area/rescaling uniforms).
[[nodiscard]] std::unique_ptr<TranslatedStage> TranslateStage(const TranslatorConfig& config, const ShaderBlob& blob,
                                                              const AnswerTable& answers, std::string* error,
                                                              TranslateStats* stats = nullptr);

/// The answer the draw state gives for `id`; `unknown` when the draw state says nothing (nothing bound at that slot,
/// attribute disabled / not provided).
[[nodiscard]] u8 AnswerFor(const SpecInputs& inputs, StageSlot stage, QueryId id, u8 unknown);

/// Rewrites `OpDecorate Binding/DescriptorSet` of a recompiler-generated module: `remap[dense] = universal binding`, set =
/// `set_index`. Exposed for tests. Returns false when a binding has no remap entry.
[[nodiscard]] bool PatchSpirvDescriptors(std::vector<u32>& spirv, const std::vector<u32>& remap, u32 set_index);

/// Serialisation of StageInterface (disk cache). Deserialize returns false on malformed input.
void SerializeInterface(const StageInterface& iface, std::vector<u8>& out);
[[nodiscard]] bool DeserializeInterface(std::span<const u8> in, std::size_t& offset, StageInterface& iface);

/// Flag that identifies the layout/ABI of everything above in cache keys; bump when translation output changes.
/// 2: transform feedback decorations; 3: alpha test queries of fragment shaders, compute uniform buffers through c[0] (Ssbo::source),
/// textures on image handles (Tex::from_image_table) in the serialised interface
inline constexpr u32 kTranslatorAbiVersion = 3;

} // namespace NvnVk::Shaders
