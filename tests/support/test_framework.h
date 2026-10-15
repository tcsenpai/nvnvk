// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Thin Catch2 adapter used by every NVN-layer test file, so the test bodies stay plain:
//   TEST(name) { CHECK(...); }              CPU only, runs in nvn_tests (tags [nvn][cpu])
//   BACKEND_TEST(name) { ... }              needs the full backend library (shader recompiler, executor) but no device: runs in nvn_gpu_tests
//   GPU_TEST(name) { ... ctx ... }          needs a Vulkan 1.3 device, runs in nvn_gpu_tests (tags [nvn][gpu]); `ctx` is the
//                                           shared NvnVk::Context&. Without a usable device the test is reported as SKIPPED.
// Test files are compiled once per executable: NVN_TESTS_CPU (nvn_tests) registers only TEST, NVN_TESTS_GPU (nvn_gpu_tests)
// registers only GPU_TEST (the other kind is compiled as an unused static function).
// Test names are the identifier given to the macro. NVN_TEST_DATA_DIR (compile definition) points at tests/data.

#pragma once

#include <catch2/catch_test_macros.hpp>

#include <string>

#include "nvn_vk_context.h"
#include "texture/write_tracker.h"

#if !defined(NVN_TESTS_CPU) && !defined(NVN_TESTS_GPU)
#error "define NVN_TESTS_CPU or NVN_TESTS_GPU (see tests/CMakeLists.txt)"
#endif

namespace nvn_test {

/// Lazily creates the shared device context (NVNVK_TEST_DEVICE = device name substring or index, NVNVK_VALIDATION=1 enables
/// the validation layer when installed). nullptr when no suitable device exists: see GpuSkipReason().
NvnVk::Context* GpuDevice();
const std::string& GpuSkipReason();
/// Number of GPU tests skipped because of a missing device (for the exit code of nvn_gpu_tests).
void CountSkipped();
/// Validation errors raised since `before` fail the test.
void CheckValidation(NvnVk::Context& ctx, unsigned long long before);

/// Runs at the start of every test body. Catch2 installs its own SIGSEGV handler for the duration of each test case, which would
/// replace the write tracker's handler that an earlier test installed (the tracker installs it lazily, once): put it back on top.
inline void PreTest() {
    NvnVk::Tex::WriteTracker::Instance().ReinstallHandlerIfNeeded();
}

/// RAII helper of the GPU_TEST wrapper: records the validation error count at entry, reports new errors at exit.
struct ValidationGuard {
    explicit ValidationGuard(NvnVk::Context& c) : ctx(c), before(c.ValidationErrorCount()) {}
    ~ValidationGuard() { CheckValidation(ctx, before); }
    NvnVk::Context& ctx;
    unsigned long long before;
};

} // namespace nvn_test

#define NVN_TT_CAT2(a, b) a##b
#define NVN_TT_CAT(a, b) NVN_TT_CAT2(a, b)

// Catch2's expression decomposition rejects `&&`, `||` and chained comparisons; the test bodies were written with plain boolean
// CHECKs, so wrap the whole expression (the failing expression is still printed, only the operand values are not).
#undef CHECK
#define CHECK(...) INTERNAL_CATCH_TEST("CHECK", Catch::ResultDisposition::ContinueOnFailure, (__VA_ARGS__))
#define CHECK_EQ(a, b) INTERNAL_CATCH_TEST("CHECK_EQ", Catch::ResultDisposition::ContinueOnFailure, (a) == (b))

#if defined(NVN_TESTS_CPU)
#define TEST(name)                                                                                  \
    static void NVN_TT_CAT(nvn_cpu_fn_, name)();                                                    \
    TEST_CASE(#name, "[nvn][cpu]") {                                                                \
        ::nvn_test::PreTest();                                                                      \
        NVN_TT_CAT(nvn_cpu_fn_, name)();                                                            \
    }                                                                                               \
    static void NVN_TT_CAT(nvn_cpu_fn_, name)()
#define GPU_TEST(name) [[maybe_unused]] static void NVN_TT_CAT(nvn_unused_gpu_, name)([[maybe_unused]] ::NvnVk::Context & ctx)
#define BACKEND_TEST(name) [[maybe_unused]] static void NVN_TT_CAT(nvn_unused_backend_, name)()
#else
#define TEST(name) [[maybe_unused]] static void NVN_TT_CAT(nvn_unused_cpu_, name)()
#define BACKEND_TEST(name)                                                                          \
    static void NVN_TT_CAT(nvn_backend_fn_, name)();                                                \
    TEST_CASE(#name, "[nvn][backend]") {                                                            \
        ::nvn_test::PreTest();                                                                      \
        NVN_TT_CAT(nvn_backend_fn_, name)();                                                        \
    }                                                                                               \
    static void NVN_TT_CAT(nvn_backend_fn_, name)()
#define GPU_TEST(name)                                                                              \
    static void NVN_TT_CAT(nvn_gpu_fn_, name)(::NvnVk::Context & ctx);                              \
    TEST_CASE(#name, "[nvn][gpu]") {                                                                \
        ::NvnVk::Context* nvn_ctx_ = ::nvn_test::GpuDevice();                                       \
        if (!nvn_ctx_) {                                                                            \
            ::nvn_test::CountSkipped();                                                             \
            SKIP("no usable Vulkan 1.3 device: " << ::nvn_test::GpuSkipReason());                   \
        }                                                                                           \
        ::nvn_test::PreTest();                                                                      \
        ::nvn_test::ValidationGuard nvn_guard_{*nvn_ctx_};                                          \
        NVN_TT_CAT(nvn_gpu_fn_, name)(*nvn_ctx_);                                                   \
        nvn_ctx_->WaitIdle();                                                                       \
    }                                                                                               \
    static void NVN_TT_CAT(nvn_gpu_fn_, name)(::NvnVk::Context & ctx)
#endif
