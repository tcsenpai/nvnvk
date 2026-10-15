// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_commands.h"

#include "nvn_vk_runtime.h"

namespace NvnVk {

void CommandBuffer::Begin() {
    commands.clear();
    if (RecFastPath() && size_hint != 0) {
        commands.reserve(size_hint + (size_hint >> 3) + 4);
    }
    has_fences = false;
    recording = true;
    copy_row_stride = 0;
    copy_image_stride = 0;
}

std::shared_ptr<CommandList> CommandBuffer::End() {
    auto list = std::make_shared<CommandList>();
    size_hint = commands.size();
    list->commands = std::move(commands);
    list->has_fences = has_fences;
    commands.clear();
    recording = false;
    return list;
}

} // namespace NvnVk
