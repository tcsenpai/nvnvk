// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// DEVELOPER-ONLY translator test over captured shader stages. It does nothing (the test case is SKIPPED) unless
//   NVNVK_TEST_SHADER_DUMPS=<directory>
// names a directory of pairs `<name>.ctl` (the control section) and `<name>.data` (the data section followed by the c[1] constants,
// i.e. the bytes nvnProgramSetShaders handed over). Every pair goes through MakeBlob + TranslateStage with the default answers, and the
// SPIR-V of every successful translation through the structural validator (and spirv-val when installed).
//   * a pair the ABI parser rejects, a translation that throws/crashes, or invalid SPIR-V fails the test;
//   * a translation the translator REFUSES (nullptr + error text: texture buffers, descriptor arrays, ... see translator.h) is reported
//     and counted but does not fail, unless NVNVK_TEST_SHADER_DUMPS_STRICT=1.
// Captured shaders are game data: they are never committed, shared or attached to bug reports (docs/testing.md). The repository contains
// none; every other test uses the synthetic programs of tests/support/sass_assembler.h.

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "translator_testing.h"

namespace fs = std::filesystem;
namespace S = NvnVk::Shaders;

namespace {

bool ReadFile(const fs::path& path, std::vector<std::uint8_t>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}

} // namespace

TEST(TranslatorShaderDumps) {
    const char* dir_env = std::getenv("NVNVK_TEST_SHADER_DUMPS");
    if (dir_env == nullptr || *dir_env == '\0') {
        SKIP("developer-only: set NVNVK_TEST_SHADER_DUMPS=<dir with <name>.ctl + <name>.data pairs> to translate captured stages");
    }
    const fs::path dir = dir_env;
    REQUIRE(fs::is_directory(dir));
    const bool strict = std::getenv("NVNVK_TEST_SHADER_DUMPS_STRICT") != nullptr;

    std::vector<fs::path> controls;
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".ctl") {
            controls.push_back(entry.path());
        }
    }
    std::sort(controls.begin(), controls.end());
    REQUIRE(!controls.empty());

    const S::TranslatorConfig config = nvn_test::ReferenceTranslatorConfig();
    std::size_t translated = 0, refused = 0, rejected = 0, invalid = 0;
    std::string problems;
    for (const fs::path& ctl_path : controls) {
        fs::path data_path = ctl_path;
        data_path.replace_extension(".data");
        const std::string name = ctl_path.stem().string();
        std::vector<std::uint8_t> ctl, data;
        if (!ReadFile(ctl_path, ctl) || !ReadFile(data_path, data)) {
            ++rejected;
            problems += "  " + name + ": cannot read the .ctl/.data pair\n";
            continue;
        }
        std::string error;
        const auto blob = S::MakeBlob(data, ctl, &error);
        if (!blob) {
            ++rejected;
            problems += "  " + name + ": rejected by MakeBlob: " + error + "\n";
            continue;
        }
        const auto stage = S::TranslateStage(config, *blob, S::AnswerTable{}, &error);
        if (!stage) {
            ++refused;
            if (strict) {
                problems += "  " + name + ": refused: " + error + "\n";
            } else {
                INFO(name << ": refused: " << error);
            }
            continue;
        }
        ++translated;
        const nvn_test::spirv::Report report = nvn_test::spirv::Check(stage->spirv, nvn_test::ExecutionModelOf(blob->stage));
        if (!report.Ok()) {
            ++invalid;
            problems += "  " + name + ": invalid SPIR-V: " + report.error + "\n";
            continue;
        }
        const nvn_test::spirv::SpirvValResult val = nvn_test::spirv::RunSpirvVal(stage->spirv);
        if (val.ran && !val.ok) {
            ++invalid;
            problems += "  " + name + ": spirv-val: " + val.output + "\n";
        }
    }
    WARN("translator dumps: " << controls.size() << " pairs, " << translated << " translated, " << refused << " refused by the translator, "
                              << rejected << " rejected by the ABI parser, " << invalid << " with invalid SPIR-V");
    INFO("problems:\n" << problems);
    CHECK(problems.empty());
}
