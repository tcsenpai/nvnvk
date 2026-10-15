# SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Texture-content module of nvnvk (block-linear de-swizzle, formats, ASTC, TIC/TSC, write tracking, texture backing). NVNVK_SRC_DIR must
# point at nvnvk's src directory. Defines NVNVK_TEXTURE_SOURCES (all .cpp files of this directory; tests/ is separate).
file(GLOB NVNVK_TEXTURE_SOURCES CONFIGURE_DEPENDS "${NVNVK_SRC_DIR}/texture/*.cpp")
