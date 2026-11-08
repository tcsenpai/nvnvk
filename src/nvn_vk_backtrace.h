// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Return addresses of the calling thread's stack, for the watchdog's and the sampling profiler's signal handlers. glibc and Bionic from
// API 33 have backtrace(3) (<execinfo.h>); an Android build for an older API level uses the unwinder directly (<unwind.h>, which is what
// Bionic's backtrace does itself). The functions are inline, so frame 0 is the caller, as with a direct backtrace() call.
#pragma once

#if defined(__ANDROID__) && __ANDROID_API__ < 33
#include <unwind.h>
#define NVNVK_HAVE_EXECINFO 0
#else
#include <execinfo.h>
#define NVNVK_HAVE_EXECINFO 1
#endif

namespace NvnVk {

#if NVNVK_HAVE_EXECINFO
inline int CaptureStack(void** frames, int max) {
    return ::backtrace(frames, max);
}
#else
namespace Detail {
struct UnwindState {
    void** frames;
    int max;
    int n;
};
inline _Unwind_Reason_Code UnwindOne(_Unwind_Context* ctx, void* arg) {
    auto* st = static_cast<UnwindState*>(arg);
    if (st->n >= st->max) {
        return _URC_END_OF_STACK;
    }
    const _Unwind_Ptr pc = _Unwind_GetIP(ctx);
    if (pc != 0) {
        st->frames[st->n++] = reinterpret_cast<void*>(pc);
    }
    return _URC_NO_REASON;
}
} // namespace Detail
inline int CaptureStack(void** frames, int max) {
    Detail::UnwindState st{frames, max, 0};
    _Unwind_Backtrace(&Detail::UnwindOne, &st);
    return st.n;
}
#endif

} // namespace NvnVk
