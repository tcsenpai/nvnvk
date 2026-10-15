// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Environment access of the library. Every developer switch (NVNVK_*) goes through GetEnv so that a host can close the
// configuration (Config::allow_env_overrides = false); the process variables HOME / XDG_* / TMPDIR are always visible.
#pragma once

#include <string>

namespace NvnVk {

/// getenv(), except that NVNVK_* names read as unset after SetEnvOverrides(false).
[[nodiscard]] const char* GetEnv(const char* name);
void SetEnvOverrides(bool allowed);

/// The library's state directory (shader binary cache, run summary, default place of developer dump files): the configured
/// directory, else $NVNVK_CACHE_DIR, else $XDG_CACHE_HOME/nvnvk, else $HOME/.cache/nvnvk. Empty when none can be found.
[[nodiscard]] std::string CacheDir();
void SetCacheDir(std::string dir);

/// `<CacheDir()>/<file>`; when there is no cache directory `<temporary directory>/<file>` (honours $TMPDIR).
[[nodiscard]] std::string StatePath(const char* file);

} // namespace NvnVk
