// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Entry point of nvn_gpu_tests. Behaviour without a usable Vulkan 1.3 device (headless box, driver without the required
// features): every GPU test reports SKIPPED with the reason, the process prints one clear line and exits with 77, which ctest
// maps to "Skipped" (SKIP_RETURN_CODE), never to a failure. NVNVK_TEST_DEVICE=<name substring|index> selects the device.

#include <cstdio>
#include <cstring>

#include <catch2/catch_session.hpp>
#include <catch2/catch_test_case_info.hpp>
#include <catch2/reporters/catch_reporter_event_listener.hpp>
#include <catch2/reporters/catch_reporter_registrars.hpp>

#include "test_framework.h"

namespace nvn_test {
int SkippedCount();
void ReleaseDevice();
} // namespace nvn_test

namespace {

class CountListener final : public Catch::EventListenerBase {
public:
    using Catch::EventListenerBase::EventListenerBase;
    void testCaseEnded(const Catch::TestCaseStats& stats) override {
        if (stats.totals.testCases.skipped == 0) {
            ++ran;
        }
    }
    static inline int ran = 0;
};
CATCH_REGISTER_LISTENER(CountListener)

} // namespace

int main(int argc, char** argv) {
    Catch::Session session;
    const int parse = session.applyCommandLine(argc, argv);
    if (parse != 0) {
        return parse;
    }
    const int rc = session.run();
    const int skipped = nvn_test::SkippedCount();
    if (skipped > 0) {
        std::printf("\n[nvn_gpu_tests] %d GPU test(s) SKIPPED: no usable Vulkan 1.3 device (%s)\n"
                    "[nvn_gpu_tests] set NVNVK_TEST_DEVICE=<name substring|index> to pick a device; not a failure.\n",
                    skipped, nvn_test::GpuSkipReason().c_str());
    }
    nvn_test::ReleaseDevice();
    if (rc == 0 && skipped > 0 && CountListener::ran == 0) {
        return 77;
    }
    return rc;
}
