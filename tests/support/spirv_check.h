// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPIR-V checks for the translator tests, independent of SPIRV-Tools:
//   * nvn_test::spirv::Check(): a structural validator written for the subset of SPIR-V the recompiler emits (header, word counts,
//     unique result ids below the bound, result types defined before use, the ids named by the leading operands of the common
//     instructions defined, exactly one entry point of the expected execution model named "main", terminators, and a DescriptorSet and
//     a Binding decoration on every variable in the UniformConstant / Uniform / StorageBuffer storage classes, consistent per (set, binding)).
//     It also reports what the tests assert on: instruction counts, execution mode LocalSize, the (set, binding) of every descriptor
//     variable and the image type behind every sampled image / storage image.
//   * nvn_test::spirv::RunSpirvVal(): when a `spirv-val` binary exists (env NVNVK_SPIRV_VAL, else PATH) the module is written to a file
//     below $TMPDIR and validated with --target-env vulkan1.3. Without the binary nothing runs (the tests print an INFO line).
// This is NOT a general validator: it catches the corruption a broken translator or descriptor patch can produce. The independent
// validators are spirv-val (when installed) and the Vulkan driver (the GPU test).

#pragma once

#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace nvn_test::spirv {

using u32 = std::uint32_t;

// opcodes (SPIR-V 1.6 numbering) used below
namespace Op {
inline constexpr u32 EntryPoint = 15, ExecutionMode = 16, ExtInst = 12, MemoryModel = 14, Capability = 17;
inline constexpr u32 TypeInt = 21, TypeFloat = 22, TypeImage = 25, TypeSampledImage = 27, TypePointer = 32, TypeForwardPointer = 39;
inline constexpr u32 Function = 54, FunctionEnd = 56, FunctionCall = 57, Variable = 59, ImageTexelPointer = 60, Load = 61, Store = 62;
inline constexpr u32 AccessChain = 65, Decorate = 71, CompositeConstruct = 80, CompositeExtract = 81, CompositeInsert = 82;
inline constexpr u32 VectorShuffle = 79, SampledImage = 86, ImageSampleImplicitLod = 87, ImageSampleExplicitLod = 88;
inline constexpr u32 ImageSampleDrefImplicitLod = 89, ImageSampleDrefExplicitLod = 90, ImageFetch = 95, ImageGather = 96, ImageRead = 98;
inline constexpr u32 ImageWrite = 99, Image = 100, ImageQuerySizeLod = 103, Bitcast = 124, FNegate = 127, IAdd = 128, FAdd = 129, ISub = 130;
inline constexpr u32 FSub = 131, IMul = 132, FMul = 133, Select = 169;
inline constexpr u32 FOrdEqual = 180, FOrdLessThan = 184, FOrdGreaterThan = 186;
inline constexpr u32 LoopMerge = 246, SelectionMerge = 247, Label = 248, Branch = 249, BranchConditional = 250, Switch = 251, Kill = 252,
                     Return = 253, ReturnValue = 254, Unreachable = 255, TerminateInvocation = 4416;
} // namespace Op

namespace Decoration {
inline constexpr u32 Binding = 33, DescriptorSet = 34, XfbBuffer = 36, XfbStride = 37;
}
namespace StorageClass {
inline constexpr u32 UniformConstant = 0, Input = 1, Uniform = 2, Output = 3, Workgroup = 4, PushConstant = 9, StorageBuffer = 12;
}
namespace ExecutionModel {
inline constexpr u32 Vertex = 0, TessellationControl = 1, TessellationEvaluation = 2, Geometry = 3, Fragment = 4, GLCompute = 5;
}
namespace ExecMode {
inline constexpr u32 LocalSize = 17;
}

struct ImageType {
    u32 sampled_type{};   ///< result id of the sampled component type
    u32 dim{};            ///< 0 1D, 1 2D, 2 3D, 3 Cube, 4 Rect, 5 Buffer
    bool depth{};
    bool arrayed{};
    bool multisampled{};
    u32 sampled{};        ///< 1 = used with a sampler, 2 = storage image
    bool is_float{};
    bool is_int{};
};

struct Descriptor {
    u32 variable{};
    u32 storage_class{};
    u32 set{};
    u32 binding{};
    std::optional<ImageType> image; ///< sampled / storage images
};

struct Report {
    std::string error; ///< empty = structurally valid
    u32 version{};
    u32 bound{};
    int execution_model{-1};
    bool has_local_size{};
    std::array<u32, 3> local_size{};
    std::map<u32, u32> op_counts;
    std::map<u32, u32> decoration_counts; ///< OpDecorate by decoration number
    std::vector<Descriptor> descriptors;

    [[nodiscard]] bool Ok() const { return error.empty(); }
    [[nodiscard]] u32 Count(u32 op) const {
        const auto it = op_counts.find(op);
        return it == op_counts.end() ? 0 : it->second;
    }
    /// Distinct (set, binding) pairs of the descriptor variables (aliased views of one descriptor count once).
    [[nodiscard]] std::set<std::pair<u32, u32>> DistinctBindings() const {
        std::set<std::pair<u32, u32>> out;
        for (const Descriptor& d : descriptors) {
            out.insert({d.set, d.binding});
        }
        return out;
    }
    /// The descriptor variable with `binding` (every module the layer produces has unique bindings per set).
    [[nodiscard]] const Descriptor* FindBinding(u32 binding) const {
        for (const Descriptor& d : descriptors) {
            if (d.binding == binding) {
                return &d;
            }
        }
        return nullptr;
    }
};

namespace detail {

enum class Form { NoResult, ResultOnly, TypeAndResult };

inline Form FormOf(u32 op) {
    switch (op) {
    case 0: case 2: case 3: case 4: case 5: case 6: case 8: case 10: case 14: case 15: case 16: case 17: case 39:
    case 56: case 62: case 63: case 64: case 71: case 72: case 74: case 75: case 99: case 218: case 219: case 220: case 221: case 224:
    case 225: case 228: case 246: case 247: case 249: case 250: case 251: case 252: case 253: case 254: case 255: case 317: case 319: case 330: case 331:
    case 332: case 4416: case 5380: case 5632: case 5633:
        return Form::NoResult;
    case 7: case 11: case 73: case 248:
        return Form::ResultOnly;
    default:
        return (op >= 19 && op <= 38) ? Form::ResultOnly : Form::TypeAndResult;
    }
}

constexpr u32 kAllIds = 0xFFFF;
/// Number of leading operands (after result type / result id) that are ids; kAllIds when every operand is an id. 0 = unchecked.
inline u32 LeadingIds(u32 op) {
    if ((op >= 109 && op <= 116) || op == 124 || (op >= 126 && op <= 152) || (op >= 154 && op <= 205)) {
        return kAllIds;
    }
    switch (op) {
    case Op::Load: case Op::CompositeExtract: case Op::Image: case Op::Branch: case Op::SelectionMerge: case Op::ReturnValue:
    case Op::ExtInst:
        return 1;
    case Op::Store: case Op::CompositeInsert: case Op::VectorShuffle: case Op::SampledImage: case Op::ImageSampleImplicitLod:
    case Op::ImageSampleExplicitLod: case Op::ImageFetch: case Op::ImageRead: case Op::ImageQuerySizeLod: case Op::LoopMerge:
        return 2;
    case Op::ImageWrite: case Op::ImageSampleDrefImplicitLod: case Op::ImageSampleDrefExplicitLod: case Op::ImageGather:
    case Op::ImageTexelPointer: case Op::BranchConditional:
        return 3;
    case Op::AccessChain: case Op::CompositeConstruct: case Op::FunctionCall:
        return kAllIds;
    default:
        return 0;
    }
}

inline bool IsTerminator(u32 op) {
    return op == Op::Branch || op == Op::BranchConditional || op == Op::Switch || op == Op::Kill || op == Op::Return ||
           op == Op::ReturnValue || op == Op::Unreachable || op == Op::TerminateInvocation;
}

} // namespace detail

/// Validates `words`; `expected_model` = SPIR-V execution model of the stage (ExecutionModel::*).
inline Report Check(const std::vector<u32>& words, u32 expected_model) {
    Report r;
    auto fail = [&](const std::string& what) {
        if (r.error.empty()) {
            r.error = what;
        }
    };
    if (words.size() < 5) {
        fail("module shorter than the 5 word header");
        return r;
    }
    if (words[0] != 0x07230203u) {
        fail("bad magic");
        return r;
    }
    r.version = words[1];
    r.bound = words[3];
    if (r.version < 0x00010000u || r.version > 0x00010600u) {
        fail("unsupported SPIR-V version word 0x" + std::to_string(r.version));
    }
    if (words[4] != 0) {
        fail("reserved header word is not 0");
    }
    if (r.bound == 0 || r.bound > (1u << 22)) {
        fail("implausible id bound " + std::to_string(r.bound));
    }

    struct Use {
        u32 id;
        std::size_t at;
    };
    std::set<u32> defined;
    std::vector<Use> uses;
    std::map<u32, ImageType> image_types;       // type id -> OpTypeImage
    std::map<u32, u32> sampled_image_types;     // OpTypeSampledImage id -> image type id
    std::map<u32, std::pair<u32, u32>> pointer_types; // id -> (storage class, pointee)
    std::set<u32> float_types, int_types;
    std::map<u32, std::map<u32, u32>> decorations; // id -> decoration -> first literal
    struct Var {
        u32 id, type, storage_class;
    };
    std::vector<Var> variables;
    u32 entry_points = 0;
    u32 entry_function = 0;
    std::vector<u32> entry_interface;
    bool in_function = false, block_open = false;

    std::size_t pos = 5;
    while (pos < words.size() && r.error.empty()) {
        const u32 count = words[pos] >> 16;
        const u32 op = words[pos] & 0xFFFF;
        if (count == 0 || pos + count > words.size()) {
            fail("instruction at word " + std::to_string(pos) + " has an invalid word count");
            break;
        }
        ++r.op_counts[op];
        const detail::Form form = detail::FormOf(op);
        std::size_t operand = pos + 1;
        u32 result_type = 0, result = 0;
        if (form == detail::Form::TypeAndResult) {
            if (count < 3) {
                fail("instruction without result type/id at word " + std::to_string(pos));
                break;
            }
            result_type = words[operand++];
            result = words[operand++];
            if (!defined.count(result_type)) {
                fail("result type id " + std::to_string(result_type) + " used before its definition at word " + std::to_string(pos));
                break;
            }
        } else if (form == detail::Form::ResultOnly) {
            if (count < 2) {
                fail("instruction without result id at word " + std::to_string(pos));
                break;
            }
            result = words[operand++];
        }
        if (form != detail::Form::NoResult) {
            if (result == 0 || result >= r.bound) {
                fail("result id " + std::to_string(result) + " outside the id bound " + std::to_string(r.bound));
                break;
            }
            if (!defined.insert(result).second) {
                fail("result id " + std::to_string(result) + " defined twice");
                break;
            }
        }
        const std::size_t end = pos + count;
        // ids named by the leading operands
        const u32 leading = detail::LeadingIds(op);
        if (leading != 0) {
            std::size_t n = 0;
            for (std::size_t i = operand; i < end && (leading == detail::kAllIds || n < leading); ++i, ++n) {
                uses.push_back({words[i], pos});
            }
        }
        // terminators / function structure
        if (op == Op::Function) {
            if (in_function) {
                fail("OpFunction inside a function");
                break;
            }
            in_function = true;
            block_open = false;
        } else if (op == Op::FunctionEnd) {
            if (!in_function || block_open) {
                fail("OpFunctionEnd with an unterminated block");
                break;
            }
            in_function = false;
        } else if (in_function) {
            if (op == Op::Label) {
                if (block_open) {
                    fail("OpLabel inside an unterminated block");
                    break;
                }
                block_open = true;
            } else if (!block_open && op != 55 /* OpFunctionParameter */) {
                fail("instruction outside a block at word " + std::to_string(pos));
                break;
            } else if (detail::IsTerminator(op)) {
                block_open = false;
            }
        }
        switch (op) {
        case Op::EntryPoint: {
            ++entry_points;
            if (count < 4) {
                fail("OpEntryPoint too short");
                break;
            }
            if (words[pos + 1] != expected_model) {
                fail("entry point execution model " + std::to_string(words[pos + 1]) + ", expected " + std::to_string(expected_model));
            }
            r.execution_model = static_cast<int>(words[pos + 1]);
            entry_function = words[pos + 2];
            // name: nul terminated string in words
            std::string name;
            std::size_t i = pos + 3;
            bool terminated = false;
            for (; i < end && !terminated; ++i) {
                for (int b = 0; b < 4; ++b) {
                    const char c = static_cast<char>((words[i] >> (8 * b)) & 0xFF);
                    if (c == 0) {
                        terminated = true;
                        break;
                    }
                    name += c;
                }
            }
            if (!terminated) {
                fail("entry point name is not terminated");
            } else if (name != "main") {
                fail("entry point is named '" + name + "', expected 'main'");
            }
            for (; i < end; ++i) {
                entry_interface.push_back(words[i]);
            }
            break;
        }
        case Op::ExecutionMode:
            if (count >= 6 && words[pos + 2] == ExecMode::LocalSize) {
                r.has_local_size = true;
                r.local_size = {words[pos + 3], words[pos + 4], words[pos + 5]};
            }
            break;
        case Op::TypeFloat:
            float_types.insert(result);
            break;
        case Op::TypeInt:
            int_types.insert(result);
            break;
        case Op::TypeImage:
            if (count >= 9) {
                ImageType t;
                t.sampled_type = words[pos + 2];
                t.dim = words[pos + 3];
                t.depth = words[pos + 4] == 1;
                t.arrayed = words[pos + 5] != 0;
                t.multisampled = words[pos + 6] != 0;
                t.sampled = words[pos + 7];
                t.is_float = float_types.count(t.sampled_type) != 0;
                t.is_int = int_types.count(t.sampled_type) != 0;
                image_types[result] = t;
            }
            break;
        case Op::TypeSampledImage:
            if (count >= 3) {
                sampled_image_types[result] = words[pos + 2];
                uses.push_back({words[pos + 2], pos});
            }
            break;
        case Op::TypePointer:
            if (count >= 4) {
                pointer_types[result] = {words[pos + 2], words[pos + 3]};
                uses.push_back({words[pos + 3], pos});
            }
            break;
        case Op::Variable:
            if (count >= 4) {
                variables.push_back({result, result_type, words[pos + 3]});
            }
            break;
        case Op::Decorate:
            if (count >= 3) {
                uses.push_back({words[pos + 1], pos});
                ++r.decoration_counts[words[pos + 2]];
                auto& map = decorations[words[pos + 1]];
                map.emplace(words[pos + 2], count >= 4 ? words[pos + 3] : 0);
            }
            break;
        default:
            break;
        }
        pos = end;
    }
    if (!r.error.empty()) {
        return r;
    }
    if (in_function) {
        fail("module ends inside a function");
    }
    for (const Use& u : uses) {
        if (!defined.count(u.id)) {
            fail("id " + std::to_string(u.id) + " used at word " + std::to_string(u.at) + " is never defined");
            return r;
        }
    }
    if (entry_points != 1) {
        fail("expected exactly one OpEntryPoint, found " + std::to_string(entry_points));
        return r;
    }
    if (!defined.count(entry_function)) {
        fail("entry point function id is not defined");
        return r;
    }
    for (u32 id : entry_interface) {
        if (!defined.count(id)) {
            fail("entry point interface id " + std::to_string(id) + " is not defined");
            return r;
        }
    }
    // With descriptor aliasing the recompiler declares one variable per element type for the same descriptor (u32 / f32 / u32x2 views of a
    // uniform or storage buffer): several variables may share a (set, binding), but only within one storage class.
    std::map<std::pair<u32, u32>, u32> seen;
    for (const Var& v : variables) {
        if (v.storage_class != StorageClass::UniformConstant && v.storage_class != StorageClass::Uniform &&
            v.storage_class != StorageClass::StorageBuffer) {
            continue;
        }
        const auto dec = decorations.find(v.id);
        if (dec == decorations.end() || !dec->second.count(Decoration::DescriptorSet) || !dec->second.count(Decoration::Binding)) {
            fail("descriptor variable %" + std::to_string(v.id) + " lacks a DescriptorSet or Binding decoration");
            return r;
        }
        Descriptor d;
        d.variable = v.id;
        d.storage_class = v.storage_class;
        d.set = dec->second.at(Decoration::DescriptorSet);
        d.binding = dec->second.at(Decoration::Binding);
        const auto [slot, inserted] = seen.emplace(std::make_pair(d.set, d.binding), d.storage_class);
        if (!inserted && slot->second != d.storage_class) {
            fail("descriptor variables of different storage classes share set " + std::to_string(d.set) + " binding " +
                 std::to_string(d.binding));
            return r;
        }
        if (const auto ptr = pointer_types.find(v.type); ptr != pointer_types.end()) {
            u32 pointee = ptr->second.second;
            if (const auto si = sampled_image_types.find(pointee); si != sampled_image_types.end()) {
                pointee = si->second;
            }
            if (const auto img = image_types.find(pointee); img != image_types.end()) {
                d.image = img->second;
            }
        }
        r.descriptors.push_back(d);
    }
    return r;
}

// ---- spirv-val ----------------------------------------------------------------------------------------------------------------

/// Path of the `spirv-val` binary: env NVNVK_SPIRV_VAL (a file), else the first executable named spirv-val on PATH.
inline std::optional<std::string> FindSpirvVal() {
    if (const char* env = std::getenv("NVNVK_SPIRV_VAL"); env && *env) {
        return ::access(env, X_OK) == 0 ? std::optional<std::string>{env} : std::nullopt;
    }
    const char* path = std::getenv("PATH");
    if (!path) {
        return std::nullopt;
    }
    std::stringstream ss{path};
    std::string dir;
    while (std::getline(ss, dir, ':')) {
        if (dir.empty()) {
            continue;
        }
        const std::string candidate = dir + "/spirv-val";
        struct stat st {};
        if (::stat(candidate.c_str(), &st) == 0 && S_ISREG(st.st_mode) && ::access(candidate.c_str(), X_OK) == 0) {
            return candidate;
        }
    }
    return std::nullopt;
}

struct SpirvValResult {
    bool ran{};
    bool ok{};
    std::string output;
};

namespace detail {
inline std::string ShellQuote(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') {
            out += "'\\''";
        } else {
            out += c;
        }
    }
    return out + "'";
}
} // namespace detail

/// Validates `words` with spirv-val --target-env vulkan1.3. `ran` is false when no binary exists. The module and the tool's output
/// are written to unique files below $TMPDIR (std::filesystem::temp_directory_path) and removed again.
inline SpirvValResult RunSpirvVal(const std::vector<u32>& words) {
    SpirvValResult result;
    const auto tool = FindSpirvVal();
    if (!tool) {
        return result;
    }
    namespace fs = std::filesystem;
    std::string tmpl = (fs::temp_directory_path() / "nvnvk_spirv_XXXXXX").string();
    if (::mkdtemp(tmpl.data()) == nullptr) {
        result.ran = true;
        result.output = "mkdtemp failed";
        return result;
    }
    const fs::path dir = tmpl;
    const fs::path module = dir / "module.spv";
    const fs::path log = dir / "log.txt";
    {
        std::ofstream f(module, std::ios::binary);
        f.write(reinterpret_cast<const char*>(words.data()), static_cast<std::streamsize>(words.size() * sizeof(u32)));
    }
    const std::string cmd = detail::ShellQuote(*tool) + " --target-env vulkan1.3 " + detail::ShellQuote(module.string()) + " > " +
                            detail::ShellQuote(log.string()) + " 2>&1";
    const int rc = std::system(cmd.c_str());
    result.ran = true;
    result.ok = rc == 0;
    {
        std::ifstream f(log);
        std::stringstream buf;
        buf << f.rdbuf();
        result.output = buf.str();
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
    return result;
}

} // namespace nvn_test::spirv
