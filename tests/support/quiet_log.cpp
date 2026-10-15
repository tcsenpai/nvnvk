// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The tests deliberately provoke error paths of the layer (limits, invalid parameters, ...): the layer's error lines would only
// confuse a reader of the test output. They are dropped unless NVNVK_TEST_VERBOSE is set (then the default stderr sink stays).

#include <cstdlib>

#include "nvn_vk_log.h"

namespace {

void Quiet(NvnVk::LogLevel, const char*) {}

struct InstallQuietLog {
    InstallQuietLog() {
        if (!std::getenv("NVNVK_TEST_VERBOSE")) {
            NvnVk::SetLogSink(&Quiet);
        }
    }
} g_install_quiet_log;

} // namespace
