// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Debug facility: NVNVK_FRAME_DUMP=<dir>[,<frame>|<first>-<last>...] dumps, for the listed frames (a frame = the calls
// between two nvnQueuePresentTexture, counted from 0 = loading phase; default list: 180), a JSON draw list
// (frame_NNNNN.json: program hashes, state summary, render targets, bound textures with formats) plus PNGs: the presented
// texture (frame_NNNNN_present.png) and the final content of every colour / depth render target used in the frame.
// Reading the targets back stalls the GPU: only for frames that are asked for.
// NVNVK_FRAME_DUMP_TRIGGER=<file>: (alone or together with the list above) dumps the next N complete frames whenever <file> appears
// (N = the number written into it, default 1; the file is deleted); dumps go to NVNVK_FRAME_DUMP's directory or next to the file.
// tools/verify/run_session.py `T:dump[:N]` events use it to capture a precise moment of a scripted run.
// NVNVK_FRAME_DUMP_SAMPLED=<text>: additionally dumps every sampled texture whose "WxH_FORMAT" name contains <text>.

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "nvn_vk_objects.h"

namespace NvnVk::FrameDump {

struct DrawInfo {
    u32 mode{};
    bool indexed{};
    u32 index_type{};
    u32 count{};
    s32 first{};
    s32 base_vertex{};
    u32 base_instance{};
    u32 instance_count{};
    std::string shader[5]; ///< hash (hex) per graphics stage slot (VS, TCS, TES, GS, FS), "" when absent
    struct Target {
        u32 index{};
        u32 width{}, height{};
        std::string format;
        u64 address{};
    };
    std::vector<Target> color;
    bool has_depth{};
    Target depth;
    struct Tex {
        std::string stage;
        u32 slot{};
        u32 handle{};
        bool bound{};
        u32 width{}, height{}, levels{}, layers{};
        std::string format;
        std::string target;
        u64 address{};
        u32 sampler{};
    };
    std::vector<Tex> textures;
    std::string state;    ///< JSON object text summarising the fixed-function state
    std::string problems; ///< descriptor problems of the draw
    std::vector<std::shared_ptr<Texture>> render_targets; ///< kept for the end-of-frame readback
};

/// True while the current frame is one of the requested ones (cheap atomic read).
[[nodiscard]] bool Active();
void RecordDraw(DrawInfo&& draw);
/// Called by Window::Present before the blit: writes the dump of the frame that ends here (no-op unless Active()).
void OnPresent(Context& ctx, Texture& presented);
/// Called once per queue submission (statistics of the dumped frame).
void NoteSubmit(u64 commands);

} // namespace NvnVk::FrameDump
