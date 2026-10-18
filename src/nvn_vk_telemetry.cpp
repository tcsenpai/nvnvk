// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_env.h"
#include "nvn_vk_telemetry.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <chrono>
#include <deque>
#include <limits>
#include <map>
#include <tuple>
#include <mutex>
#include <unordered_map>
#include <vector>

#include <sys/resource.h>
#include "nvn_vk_async_writer.h"
#include "nvn_vk_firstuse.h"
#include "nvn_vk_log.h"
#include "nvn_vk_pacing.h"
#include "nvn_vk_runtime.h"

namespace NvnVk::Telemetry {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kStaleMs = 1500.0;         ///< a row waits at most this long for its display time / its successor's
constexpr double kSummaryPeriodMs = 10000.0;
constexpr std::size_t kMaxCompact = 4'000'000;

double ProcessCpuMs() {
    timespec ts{};
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return static_cast<double>(ts.tv_sec) * 1000.0 + static_cast<double>(ts.tv_nsec) / 1.0e6;
}

extern "C" __attribute__((weak)) unsigned long long dynarmic_compile_stats[4]; // [0] blocks compiled, [1] compile ns (all guest cores)

/// Cumulative values behind the per-frame cause columns (first-use scope times, guest waits, JIT block compiles, page faults).
struct Cum {
    u64 shw_ns{}, shw_n{}, upl_ns{}, upl_n{}, stg_ns{}, stg_n{}, pool_ns{}, pool_n{}, obj_ns{}, ring_ns{}, sub_ns{}, gc_ns{}, oth_ns{};
    u64 gwait_ns{}, bklg_ns{}, jit_ns{}, jit_n{}, minflt{};
};

Cum ReadCum(const PerfSnapshot& snap) {
    using namespace FirstUse;
    Cum c;
    Totals& t = Tot();
    auto job = [&](Cat k) { return t.job_ns[k].load(std::memory_order_relaxed); };
    auto jobn = [&](Cat k) { return t.job_n[k].load(std::memory_order_relaxed); };
    c.shw_ns = job(kShaderWait);
    c.shw_n = jobn(kShaderWait);
    c.upl_ns = job(kTexContent) + job(kTexUpload) + job(kKernel);
    c.upl_n = jobn(kTexUpload) + jobn(kTexContent);
    c.stg_ns = job(kStaging);
    c.stg_n = jobn(kStaging);
    c.pool_ns = job(kPoolImport) + job(kTexTrack) + job(kTrackWatch) + job(kTrackRegister) + job(kTrackRuns) + job(kTrackRegistry);
    c.pool_n = jobn(kPoolImport) + jobn(kTexTrack);
    c.obj_ns = job(kImage) + job(kView) + job(kSampler);
    c.ring_ns = job(kDescRing) + job(kUploadRing) + job(kSubmitLock);
    c.sub_ns = job(kQueueSubmit) + job(kImmediate) + job(kHostWait);
    c.gc_ns = t.oth_ns[kGc].load(std::memory_order_relaxed);
    for (unsigned k = 0; k < kCount; ++k) {
        if (k != kGc) c.oth_ns += t.oth_ns[k].load(std::memory_order_relaxed);
    }
    c.gwait_ns = t.guest_wait_ns.load(std::memory_order_relaxed);
    c.bklg_ns = snap.backlog_ns;
    if (&dynarmic_compile_stats) {
        c.jit_n = __atomic_load_n(&dynarmic_compile_stats[0], __ATOMIC_RELAXED);
        c.jit_ns = __atomic_load_n(&dynarmic_compile_stats[1], __ATOMIC_RELAXED);
    }
    rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        c.minflt = static_cast<u64>(ru.ru_minflt) + static_cast<u64>(ru.ru_majflt);
    }
    return c;
}

/// Per-frame cause columns (deltas of Cum): milliseconds / counts since the previous layer frame.
struct Extra {
    float shw_ms{}, upl_ms{}, stg_ms{}, pool_ms{}, obj_ms{}, ring_ms{}, sub_ms{}, gc_ms{}, oth_ms{}, gwait_ms{}, bklg_ms{}, jit_ms{};
    u32 shw_n{}, upl_n{}, stg_n{}, pool_n{}, jit_n{}, minflt{};
};

Extra Delta(const Cum& a, const Cum& b) { // b - a
    auto ms = [](u64 x, u64 y) { return y > x ? static_cast<float>(static_cast<double>(y - x) / 1.0e6) : 0.0f; };
    auto n = [](u64 x, u64 y) { return y > x ? static_cast<u32>(std::min<u64>(y - x, 0xffffffffull)) : 0u; };
    Extra e;
    e.shw_ms = ms(a.shw_ns, b.shw_ns);
    e.shw_n = n(a.shw_n, b.shw_n);
    e.upl_ms = ms(a.upl_ns, b.upl_ns);
    e.upl_n = n(a.upl_n, b.upl_n);
    e.stg_ms = ms(a.stg_ns, b.stg_ns);
    e.stg_n = n(a.stg_n, b.stg_n);
    e.pool_ms = ms(a.pool_ns, b.pool_ns);
    e.pool_n = n(a.pool_n, b.pool_n);
    e.obj_ms = ms(a.obj_ns, b.obj_ns);
    e.ring_ms = ms(a.ring_ns, b.ring_ns);
    e.sub_ms = ms(a.sub_ns, b.sub_ns);
    e.gc_ms = ms(a.gc_ns, b.gc_ns);
    e.oth_ms = ms(a.oth_ns, b.oth_ns);
    e.gwait_ms = ms(a.gwait_ns, b.gwait_ns);
    e.bklg_ms = ms(a.bklg_ns, b.bklg_ns);
    e.jit_ms = ms(a.jit_ns, b.jit_ns);
    e.jit_n = n(a.jit_n, b.jit_n);
    e.minflt = n(a.minflt, b.minflt);
    return e;
}

struct Row {
    FrameRecord r;
    Extra x;
    double t_display{kNaN};
    DisplaySource src{DisplaySource::None};
    float replay_ms{}, gpu_ms{}, cpu_ms{};
    bool late{};
    double guest_dt{kNaN}; ///< ms since the previous guest present call
    double added_ms{};
};

/// What the summary needs of a written row.
struct Compact {
    float t_s;          ///< guest call time, seconds since the first frame
    float guest_dt;     ///< ms since the previous guest call (0 for the first)
    float disp_dt;      ///< ms on screen (NaN unknown)
    float replay, gpu;  ///< ms
    s16 vblanks;        ///< -1 unknown
    u8 flags;           ///< 1 late, 2 dropped, 4 wrong vblank count, 8 wrong and not near a late guest interval
    u8 repeats;
};

/// Per-frame figures the late-frame attribution of the summary needs (kept apart from Compact: up to kMaxAttr rows).
struct Attr {
    float guest_dt, step, guest, acq, pace, replay, gpu;
    Extra x;
};
constexpr std::size_t kMaxAttr = 1'000'000;

class State {
public:
    static State& Get() {
        static State* s = new State; // never destroyed: threads may still report during teardown
        return *s;
    }

    bool enabled{false};
    bool tried{false};
    std::string path;
    std::mutex m;

    void EnsureInit() {
        if (tried) return;
        tried = true;
        if (const char* e = ::NvnVk::GetEnv("NVNVK_TELEMETRY"); e && *e && !(e[0] == '0' && !e[1])) {
            path = e;
            enabled = true;
        }
    }

    // ---- state under m ----
    /// The CSV: every row is appended on the diagnostics writer thread (OnFrame runs on the present path: it never waits for the
    /// disk; a row the full queue refuses is counted in rows_dropped instead).
    Io::AsyncFile file;
    bool header_written{};
    bool finished{};
    std::vector<std::pair<std::string, std::string>> meta;
    std::vector<std::string> events_before_open;
    double t0_ms{kNaN};
    double prev_t_guest{kNaN};
    double prev_cpu_ms{kNaN};
    PerfSnapshot prev_perf{};
    Cum prev_cum{};
    bool have_perf{};
    std::vector<Attr> attr;
    double refresh_period_ms{0.0};
    bool variable{false};
    std::deque<Row> pending;
    std::unordered_map<u64, u64> id_to_frame;      ///< present id -> frame (first present of a frame)
    std::unordered_map<u64, std::pair<double, DisplaySource>> early_display; ///< display time before the row exists, by frame
    std::vector<Compact> compact;
    u64 rows_written{};
    u64 rows_dropped{}; ///< rows the diagnostics writer refused (queue full: the disk is stuck)
    u64 rows_with_display{};
    double last_summary_ms{0.0};
    double newest_ms{0.0};
    std::map<std::string, u64> policy_counts;
    std::map<std::string, u64> mode_counts;
    std::map<std::string, u64> src_counts;
    std::vector<double> latency_ms; ///< t_display - t_queued (when both exist), capped
    u64 judder_events{};
    // longest stalls: (display interval ms, frame, t_s)
    std::vector<std::tuple<float, u64, float>> stalls;
    double last_step_ms{kNaN};

    void Reset() {
        if (file.Valid()) {
            file.Close();
            file = {};
        }
        header_written = finished = false;
        rows_dropped = 0;
        events_before_open.clear();
        t0_ms = prev_t_guest = prev_cpu_ms = kNaN;
        have_perf = false;
        pending.clear();
        id_to_frame.clear();
        early_display.clear();
        compact.clear();
        attr.clear();
        rows_written = rows_with_display = 0;
        last_summary_ms = 0.0;
        policy_counts.clear();
        mode_counts.clear();
        src_counts.clear();
        latency_ms.clear();
        stalls.clear();
        last_step_ms = kNaN;
    }

    std::string Meta(const std::string& k) const {
        for (const auto& kv : meta) {
            if (kv.first == k) return kv.second;
        }
        return {};
    }

    void OpenIfNeeded() {
        if (file.Valid() || finished) return;
        file = Io::AsyncFile{Io::DiagWriter(), path, "w"};
        std::string head = "# telemetry_version=2\n";
        const std::time_t now = std::time(nullptr);
        char tb[64];
        std::strftime(tb, sizeof(tb), "%Y-%m-%dT%H:%M:%S%z", std::localtime(&now));
        head += std::string{"# start_wall="} + tb + "\n";
        head += MetaLines();
        for (const std::string& e : events_before_open) head += e;
        events_before_open.clear();
        head += "frame,t_guest_ms,t_layer_ms,t_queued_ms,t_done_ms,t_display_ms,disp_src,tgt_ms,disp_dt_ms,shown_vblanks,layer_repeats,late,dropped,"
                "replay_ms,gpu_ms,cpu_ms,guest_ms,acq_wait_ms,pace_wait_ms,mode,policy,"
                "jit_ms,jit_n,minflt,bklg_ms,gwait_ms,shw_ms,shw_n,upl_ms,upl_n,stg_ms,stg_n,pool_ms,pool_n,obj_ms,ring_ms,sub_ms,gc_ms,oth_ms\n";
        file.Append(std::move(head));
        header_written = true;
        NVNVK_LOG_INFO("NVNVK_TELEMETRY: writing %s (+ .summary.txt)", path.c_str());
    }

    void meta_set(const std::string& key, const std::string& value) {
        for (auto& kv : meta) {
            if (kv.first == key) {
                kv.second = value;
                return;
            }
        }
        meta.emplace_back(key, value);
    }

    std::string MetaLines() const {
        std::string out;
        for (const auto& kv : meta) {
            out += "# " + kv.first + "=" + kv.second + "\n";
        }
        return out;
    }

    double Rel(double abs_ms) const { return std::isnan(t0_ms) ? abs_ms : abs_ms - t0_ms; }

    static const char* SrcName(DisplaySource s) {
        switch (s) {
        case DisplaySource::PresentTiming: return "pt";
        case DisplaySource::PresentWait: return "pw";
        default: return "none";
        }
    }

    static void PutNum(std::string& out, double v, int prec = 3) {
        char b[48];
        if (std::isnan(v)) {
            return;
        }
        std::snprintf(b, sizeof(b), "%.*f", prec, v);
        out += b;
    }

    /// Writes `pending.front()`; `next` is its successor with a display time (or null).
    void WriteRow(const Row& row, const Row* next) {
        double disp_dt = kNaN;
        int vblanks = -1;
        if (next && !std::isnan(row.t_display) && !std::isnan(next->t_display)) {
            disp_dt = next->t_display - row.t_display;
            if (!variable && refresh_period_ms > 0.0) {
                vblanks = Pace::ShownVblanks(disp_dt, refresh_period_ms);
            }
        }
        if (!std::isnan(row.t_display)) ++rows_with_display;
        std::string line;
        line.reserve(200);
        line += std::to_string(row.r.frame);
        line += ',';
        PutNum(line, Rel(row.r.t_guest_ms));
        line += ',';
        PutNum(line, Rel(row.r.t_layer_ms));
        line += ',';
        PutNum(line, row.r.t_queued_ms > 0.0 ? Rel(row.r.t_queued_ms) : kNaN);
        line += ',';
        PutNum(line, Rel(row.r.t_done_ms));
        line += ',';
        PutNum(line, std::isnan(row.t_display) ? kNaN : Rel(row.t_display));
        line += ',';
        line += SrcName(row.src);
        line += ',';
        PutNum(line, row.r.target_ms > 0.0 ? Rel(row.r.target_ms) : kNaN);
        line += ',';
        PutNum(line, disp_dt);
        line += ',';
        if (vblanks >= 0) line += std::to_string(vblanks);
        line += ',';
        line += std::to_string(row.r.repeats);
        line += row.late ? ",1" : ",0";
        line += row.r.dropped ? ",1," : ",0,";
        PutNum(line, row.replay_ms);
        line += ',';
        PutNum(line, row.gpu_ms);
        line += ',';
        PutNum(line, row.cpu_ms);
        line += ',';
        PutNum(line, row.r.guest_ms > 0.0 ? row.r.guest_ms : kNaN);
        line += ',';
        PutNum(line, row.r.acq_wait_ms);
        line += ',';
        PutNum(line, row.r.pace_wait_ms);
        line += ',';
        line += row.r.mode;
        line += ',';
        line += row.r.policy;
        const Extra& x = row.x;
        auto putf = [&](float v) {
            line += ',';
            PutNum(line, v, 2);
        };
        auto putn = [&](u32 v) {
            line += ',';
            line += std::to_string(v);
        };
        putf(x.jit_ms);
        putn(x.jit_n);
        putn(x.minflt);
        putf(x.bklg_ms);
        putf(x.gwait_ms);
        putf(x.shw_ms);
        putn(x.shw_n);
        putf(x.upl_ms);
        putn(x.upl_n);
        putf(x.stg_ms);
        putn(x.stg_n);
        putf(x.pool_ms);
        putn(x.pool_n);
        putf(x.obj_ms);
        putf(x.ring_ms);
        putf(x.sub_ms);
        putf(x.gc_ms);
        putf(x.oth_ms);
        line += '\n';
        file.Append(std::move(line));

        // ---- summary data ----
        ++rows_written;
        ++policy_counts[row.r.policy];
        ++mode_counts[row.r.mode];
        ++src_counts[SrcName(row.src)];
        if (row.r.t_queued_ms > 0.0 && !std::isnan(row.t_display) && latency_ms.size() < 1'000'000) {
            latency_ms.push_back(row.t_display - row.r.t_queued_ms);
        }
        if (compact.size() < kMaxCompact) {
            Compact c{};
            c.t_s = static_cast<float>(Rel(row.r.t_guest_ms) / 1000.0);
            c.guest_dt = std::isnan(row.guest_dt) ? 0.0f : static_cast<float>(row.guest_dt);
            c.disp_dt = static_cast<float>(disp_dt);
            c.replay = row.replay_ms;
            c.gpu = row.gpu_ms;
            c.vblanks = static_cast<s16>(vblanks);
            c.repeats = static_cast<u8>(std::min(row.r.repeats, 255));
            c.flags = static_cast<u8>((row.late ? 1 : 0) | (row.r.dropped ? 2 : 0));
            compact.push_back(c);
        }
        if (attr.size() < kMaxAttr) {
            attr.push_back({std::isnan(row.guest_dt) ? 0.0f : static_cast<float>(row.guest_dt), static_cast<float>(row.r.step_ms > 0.0 ? row.r.step_ms : 1000.0 / 60.0),
                            static_cast<float>(row.r.guest_ms), static_cast<float>(row.r.acq_wait_ms), static_cast<float>(row.r.pace_wait_ms), row.replay_ms, row.gpu_ms, row.x});
        }
        if (!std::isnan(disp_dt)) {
            stalls.emplace_back(static_cast<float>(disp_dt), row.r.frame, static_cast<float>(Rel(row.r.t_guest_ms) / 1000.0));
            if (stalls.size() > 64) {
                std::partial_sort(stalls.begin(), stalls.begin() + 8, stalls.end(),
                                  [](const auto& a, const auto& b) { return std::get<0>(a) > std::get<0>(b); });
                stalls.resize(8);
            }
        }
    }

    void Flush(double now_ms, bool force) {
        if (!file.Valid()) return;
        while (!pending.empty()) {
            Row& front = pending.front();
            const bool have_next = pending.size() >= 2;
            const Row* next = have_next ? &pending[1] : nullptr;
            const bool next_has = next && !std::isnan(next->t_display);
            const bool front_has = !std::isnan(front.t_display);
            const bool stale = now_ms - front.added_ms > kStaleMs;
            if (front_has && next_has) {
                WriteRow(front, next);
            } else if (force || stale) {
                // no (successor's) display time within the wait: write what is known
                WriteRow(front, next_has ? next : nullptr);
            } else {
                break;
            }
            pending.pop_front();
        }
        rows_dropped = file.Dropped();
    }
};


Metrics ComputeMetrics(State& st) {
    Metrics m;
    const std::size_t n = st.compact.size();
    m.frames = st.rows_written;
    m.frames_with_display = st.rows_with_display;
    m.variable = st.variable;
    const double dur_s = n ? static_cast<double>(st.compact.back().t_s) : 0.0;
    m.fps = dur_s > 0.0 ? static_cast<double>(n) / dur_s : 0.0;
    const double period = st.refresh_period_ms;
    m.refresh_hz = period > 0.0 ? 1000.0 / period : 0.0;
    const double step = std::isnan(st.last_step_ms) ? 1000.0 / 60.0 : st.last_step_ms;
    m.ideal_vblanks = period > 0.0 ? step / period : 0.0;
    std::vector<float> disp;
    for (std::size_t i = 0; i < n; ++i) {
        const Compact& c = st.compact[i];
        if (!std::isnan(c.disp_dt)) disp.push_back(c.disp_dt);
        m.late += (c.flags & 1) ? 1 : 0;
        m.dropped += (c.flags & 2) ? 1 : 0;
        if (c.vblanks < 0) continue;
        ++m.frames_with_vblanks;
        if (Pace::WrongVblankCount(c.vblanks, m.ideal_vblanks)) {
            ++m.wrong;
            const bool near_late = (c.flags & 1) || (i + 1 < n && (st.compact[i + 1].flags & 1));
            if (!near_late) ++m.wrong_not_late;
        }
    }
    auto pct = [](std::vector<float> v, double p) -> double {
        if (v.empty()) return kNaN;
        std::sort(v.begin(), v.end());
        return v[static_cast<std::size_t>(p / 100.0 * static_cast<double>(v.size() - 1))];
    };
    m.disp_p50_ms = pct(disp, 50);
    m.disp_p99_ms = pct(disp, 99);
    m.disp_max_ms = pct(disp, 100);
    std::vector<float> lat(st.latency_ms.begin(), st.latency_ms.end());
    m.latency_p50_ms = pct(lat, 50);
    m.latency_p99_ms = pct(lat, 99);
    return m;
}


// ---- late-frame attribution ------------------------------------------------------------------------------------------------
// For every game-late frame (guest present interval > 1.25 x step) the excess E = interval - step is split into causes from the columns
// of the row (tools/telemetry_analyze.py implements the same split; both are HEURISTICS built from separately measured times that overlap
// in places, not a profile):
//   waits of the acquire pacing + the layer's pacing waits ............................. "pacing"
//   guest render-call time above the median of the on-time frames (guest_ms - g0) is split into
//     time blocked on the replay thread / GPU (max(backlog, guest-wait)), distributed over the replay-thread categories of that frame
//       (shader waits, texture upload/staging/objects, pool import + tracking, queue submit/rings, remaining draw replay, GPU if it is
//       the slower side) ....... "shader" "upload" "pool" "replay" "gpu"
//     Dynarmic block compilation (capped by the rest) ..................................... "jit"
//     everything else of the guest call ................................................... "guest"
//   remainder (time outside acquire -> present: game logic, loading, OS) ................. "outside"
enum AttrClass { kAcPacing, kAcGuest, kAcJit, kAcShader, kAcUpload, kAcPool, kAcReplay, kAcGpu, kAcOutside, kAcCount };
constexpr const char* kAttrName[kAcCount] = {"pacing", "guest cpu", "jit compile", "shader wait", "texture upload", "pool import/track", "replay draw/submit", "gpu", "outside render call"};

struct AttrResult {
    double ms[kAcCount]{};
    double total{};
    u64 frames{};
    double g0{};
};

AttrResult AttributeRange(const std::vector<Attr>& a, std::size_t i0, std::size_t i1, double g0) {
    AttrResult r;
    r.g0 = g0;
    for (std::size_t i = i0; i < i1; ++i) {
        const Attr& f = a[i];
        if (f.guest_dt <= 0.0f || f.guest_dt <= 1.25f * f.step) continue;
        const double e = f.guest_dt - f.step;
        double c[kAcCount]{};
        c[kAcPacing] = f.acq + f.pace;
        double gexc = f.guest > 0.0f ? std::max(0.0, static_cast<double>(f.guest) - g0) : 0.0;
        const double rw = std::min(gexc, static_cast<double>(std::max(f.x.bklg_ms, f.x.gwait_ms)));
        double w[kAcCount]{};
        const double rep_cat = f.x.shw_ms + f.x.upl_ms + f.x.stg_ms + f.x.obj_ms + f.x.pool_ms + f.x.ring_ms + f.x.sub_ms;
        w[kAcShader] = f.x.shw_ms;
        w[kAcUpload] = f.x.upl_ms + f.x.stg_ms + f.x.obj_ms;
        w[kAcPool] = f.x.pool_ms;
        w[kAcReplay] = std::max(0.0, static_cast<double>(f.replay) - rep_cat) + f.x.ring_ms + f.x.sub_ms;
        w[kAcGpu] = f.gpu > f.replay ? f.gpu : 0.0;
        double wsum = 0.0;
        for (double v : w) wsum += v;
        if (wsum <= 0.0) {
            w[kAcReplay] = 1.0;
            wsum = 1.0;
        }
        for (int k = 0; k < kAcCount; ++k) c[k] += rw * w[k] / wsum;
        const double jit = std::min(static_cast<double>(f.x.jit_ms), gexc - rw);
        c[kAcJit] = std::max(0.0, jit);
        c[kAcGuest] = std::max(0.0, gexc - rw - c[kAcJit]);
        double sum = 0.0;
        for (int k = 0; k < kAcCount; ++k) sum += c[k];
        if (sum > e) {
            for (double& v : c) v *= e / sum;
            sum = e;
        }
        c[kAcOutside] = e - sum;
        for (int k = 0; k < kAcCount; ++k) r.ms[k] += c[k];
        r.total += e;
        ++r.frames;
    }
    return r;
}

std::string AttrLine(const char* label, const AttrResult& r) {
    char b[512];
    int o = std::snprintf(b, sizeof(b), "  %-12s %5llu late, %8.0f ms excess:", label, static_cast<unsigned long long>(r.frames), r.total);
    for (int k = 0; k < kAcCount && o < static_cast<int>(sizeof(b)) - 40; ++k) {
        o += std::snprintf(b + o, sizeof(b) - o, " %s %.0f%%", kAttrName[k], r.total > 0 ? 100.0 * r.ms[k] / r.total : 0.0);
    }
    std::string s{b};
    s += "\n";
    return s;
}

std::string BuildAttribution(const State& st) {
    const std::vector<Attr>& a = st.attr;
    std::string out;
    if (a.empty()) return out;
    std::vector<float> g;
    for (const Attr& f : a) {
        if (f.guest > 0.0f && !(f.guest_dt > 1.25f * f.step)) g.push_back(f.guest);
    }
    double g0 = 0.0;
    if (!g.empty()) {
        std::nth_element(g.begin(), g.begin() + static_cast<std::ptrdiff_t>(g.size() / 2), g.end());
        g0 = g[g.size() / 2];
    }
    char b[256];
    std::snprintf(b, sizeof(b), "late-frame attribution (heuristic split of the excess guest interval over step; on-time guest call median %.2f ms; the cause columns of the CSV: "
                                "jit_ms bklg_ms gwait_ms shw_ms upl_ms stg_ms pool_ms ...):\n", g0);
    out += b;
    out += AttrLine("all", AttributeRange(a, 0, a.size(), g0));
    // per 30 s
    std::size_t i0 = 0;
    const std::size_t n = std::min(a.size(), st.compact.size());
    for (double t = 0.0; i0 < n; t += 30.0) {
        std::size_t i1 = i0;
        while (i1 < n && static_cast<double>(st.compact[i1].t_s) < t + 30.0) ++i1;
        if (i1 == i0) continue;
        std::snprintf(b, sizeof(b), "%4.0f-%4.0f s", t, t + 30.0);
        out += AttrLine(b, AttributeRange(a, i0, i1, g0));
        i0 = i1;
    }
    // totals of the cause columns, to see what exists at all
    double shw = 0, upl = 0, stg = 0, pool = 0, gc = 0, jit = 0, bk = 0, gw = 0;
    u64 shw_n = 0, upl_n = 0, stg_n = 0, pool_n = 0, jit_n = 0, flt = 0;
    for (const Attr& f : a) {
        shw += f.x.shw_ms; upl += f.x.upl_ms; stg += f.x.stg_ms; pool += f.x.pool_ms; gc += f.x.gc_ms; jit += f.x.jit_ms; bk += f.x.bklg_ms; gw += f.x.gwait_ms;
        shw_n += f.x.shw_n; upl_n += f.x.upl_n; stg_n += f.x.stg_n; pool_n += f.x.pool_n; jit_n += f.x.jit_n; flt += f.x.minflt;
    }
    std::snprintf(b, sizeof(b),
                  "cause columns, whole run: shader waits %llu / %.0f ms, texture uploads %llu / %.0f ms, staging %llu / %.0f ms, pool import+tracking %llu / %.0f ms, "
                  "gc thread %.0f ms, JIT blocks %llu / %.0f ms, guest backlog wait %.0f ms (all guest waits %.0f ms), minor faults %llu\n",
                  static_cast<unsigned long long>(shw_n), shw, static_cast<unsigned long long>(upl_n), upl, static_cast<unsigned long long>(stg_n), stg,
                  static_cast<unsigned long long>(pool_n), pool, gc, static_cast<unsigned long long>(jit_n), jit, bk, gw, static_cast<unsigned long long>(flt));
    out += b;
    return out;
}

std::string BuildSummary(State& st, double now_ms) {
    auto pct = [](std::vector<float> v, double p) -> double {
        if (v.empty()) return kNaN;
        std::sort(v.begin(), v.end());
        const double pos = p / 100.0 * static_cast<double>(v.size() - 1);
        const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
        const std::size_t hi = std::min(v.size() - 1, lo + 1);
        return v[lo] + (v[hi] - v[lo]) * (pos - static_cast<double>(lo));
    };
    std::string out;
    char b[512];
    const std::size_t n = st.compact.size();
    const double dur_s = n ? static_cast<double>(st.compact.back().t_s) : 0.0;
    std::snprintf(b, sizeof(b), "NVNVK telemetry summary (%s)\n", st.path.c_str());
    out += b;
    for (const auto& kv : st.meta) {
        out += "  " + kv.first + " = " + kv.second + "\n";
    }
    std::snprintf(b, sizeof(b), "frames written %llu in %.1f s = %.2f fps; display times for %llu of them (sources:",
                  static_cast<unsigned long long>(st.rows_written), dur_s, dur_s > 0 ? static_cast<double>(n) / dur_s : 0.0,
                  static_cast<unsigned long long>(st.rows_with_display));
    out += b;
    for (const auto& kv : st.src_counts) {
        out += " " + kv.first + "=" + std::to_string(kv.second);
    }
    out += ")\n";
    if (st.rows_dropped != 0) {
        std::snprintf(b, sizeof(b), "CSV rows dropped %llu (the background writer's queue was full: the disk stalled; the statistics "
                      "below still include them)\n", static_cast<unsigned long long>(st.rows_dropped));
        out += b;
    }
    std::vector<float> disp, gdt;
    disp.reserve(n);
    gdt.reserve(n);
    for (const Compact& c : st.compact) {
        if (!std::isnan(c.disp_dt)) disp.push_back(c.disp_dt);
        if (c.guest_dt > 0.0f) gdt.push_back(c.guest_dt);
    }
    auto line = [&](const char* name, const std::vector<float>& v) {
        std::snprintf(b, sizeof(b), "%s (n=%zu): p1 %.2f  p50 %.2f  p95 %.2f  p99 %.2f  p99.9 %.2f  max %.2f ms\n", name, v.size(),
                      pct(v, 1), pct(v, 50), pct(v, 95), pct(v, 99), pct(v, 99.9), pct(v, 100));
        out += b;
    };
    line("display interval (time a frame stays on screen)", disp);
    line("guest present interval", gdt);

    const double period = st.refresh_period_ms;
    const double step = std::isnan(st.last_step_ms) ? 1000.0 / 60.0 : st.last_step_ms;
    const double ideal = period > 0.0 ? step / period : 0.0;
    std::snprintf(b, sizeof(b), "refresh period %.4f ms (%.3f Hz), VRR/variable %s, game step %.3f ms -> ideal %.3f vblanks per frame\n",
                  period, period > 0 ? 1000.0 / period : 0.0, st.variable ? "YES (vblank counts not meaningful)" : "no", step, ideal);
    out += b;
    // vblank statistics
    u64 with_v = 0, wrong = 0, wrong_not_late = 0, shorter = 0, longer = 0, dup_extra = 0, lost = 0;
    u64 hist[7]{};
    const int lo = static_cast<int>(std::floor(ideal + 1e-9)), hi = static_cast<int>(std::ceil(ideal - 1e-9));
    for (std::size_t i = 0; i < n; ++i) {
        const Compact& c = st.compact[i];
        if (c.vblanks < 0) continue;
        ++with_v;
        ++hist[std::min<int>(c.vblanks, 6)];
        const bool w = Pace::WrongVblankCount(c.vblanks, ideal);
        const bool near_late = (c.flags & 1) || (i + 1 < n && (st.compact[i + 1].flags & 1));
        if (w) {
            ++wrong;
            if (!near_late) ++wrong_not_late;
        }
        if (c.vblanks < lo) ++shorter;
        if (c.vblanks > hi) {
            ++longer;
            dup_extra += static_cast<u64>(c.vblanks - hi);
        }
        if (!std::isnan(c.disp_dt) && period > 0.0 && c.disp_dt <= 0.3 * period) ++lost;
    }
    if (with_v) {
        std::snprintf(b, sizeof(b),
                      "JUDDER (frames not shown for %d or %d vblanks): %.2f %% (%llu of %llu); excluding frames next to a game-late interval: %.2f %% (%llu)\n",
                      lo, hi, 100.0 * static_cast<double>(wrong) / static_cast<double>(with_v), static_cast<unsigned long long>(wrong),
                      static_cast<unsigned long long>(with_v), 100.0 * static_cast<double>(wrong_not_late) / static_cast<double>(with_v),
                      static_cast<unsigned long long>(wrong_not_late));
        out += b;
        std::snprintf(b, sizeof(b), "short (< %d vblanks) %llu, long (> %d) %llu, duplicate refreshes beyond schedule %llu, lost frames (<= 0.3 refresh) %llu\n", lo,
                      static_cast<unsigned long long>(shorter), hi, static_cast<unsigned long long>(longer),
                      static_cast<unsigned long long>(dup_extra), static_cast<unsigned long long>(lost));
        out += b;
        out += "shown vblanks histogram: 0:" + std::to_string(hist[0]) + " 1:" + std::to_string(hist[1]) + " 2:" + std::to_string(hist[2]) +
               " 3:" + std::to_string(hist[3]) + " 4:" + std::to_string(hist[4]) + " 5:" + std::to_string(hist[5]) + " 6+:" + std::to_string(hist[6]) + "\n";
    } else {
        out += "JUDDER: not available (no display times, variable refresh or unknown refresh period)\n";
    }
    u64 late = 0, dropped = 0, repeats = 0;
    for (const Compact& c : st.compact) {
        late += (c.flags & 1) ? 1 : 0;
        dropped += (c.flags & 2) ? 1 : 0;
        repeats += c.repeats;
    }
    std::snprintf(b, sizeof(b), "game-late frames (guest interval > 1.25 x step) %llu, dropped frames %llu, layer repeat presents %llu\n",
                  static_cast<unsigned long long>(late), static_cast<unsigned long long>(dropped), static_cast<unsigned long long>(repeats));
    out += b;
    if (!st.latency_ms.empty()) {
        std::vector<float> lat(st.latency_ms.begin(), st.latency_ms.end());
        std::snprintf(b, sizeof(b), "present call -> display latency (n=%zu): p50 %.2f  p95 %.2f  p99 %.2f ms\n", lat.size(), pct(lat, 50), pct(lat, 95), pct(lat, 99));
        out += b;
    }
    out += "policy frames:";
    for (const auto& kv : st.policy_counts) out += " " + kv.first + "=" + std::to_string(kv.second);
    out += "   present modes:";
    for (const auto& kv : st.mode_counts) out += " " + kv.first + "=" + std::to_string(kv.second);
    out += "\n";
    auto top = st.stalls;
    std::sort(top.begin(), top.end(), [](const auto& a, const auto& c2) { return std::get<0>(a) > std::get<0>(c2); });
    out += "longest display intervals (ms @ frame, t):";
    for (std::size_t i = 0; i < std::min<std::size_t>(5, top.size()); ++i) {
        std::snprintf(b, sizeof(b), "  %.1f @ #%llu t=%.1fs", std::get<0>(top[i]), static_cast<unsigned long long>(std::get<1>(top[i])), std::get<2>(top[i]));
        out += b;
    }
    out += "\n";
    // per-30 s timeline
    out += "timeline per 30 s: [t0-t1 s] fps | p99 display interval ms | judder % | replay ms | gpu ms | late %\n";
    std::size_t i0 = 0;
    for (double t = 0.0; i0 < n; t += 30.0) {
        std::size_t i1 = i0;
        while (i1 < n && static_cast<double>(st.compact[i1].t_s) < t + 30.0) ++i1;
        if (i1 == i0) continue;
        std::vector<float> d;
        double rep = 0, gpu = 0;
        u64 wv = 0, ww = 0, lt = 0;
        for (std::size_t i = i0; i < i1; ++i) {
            const Compact& c = st.compact[i];
            if (!std::isnan(c.disp_dt)) d.push_back(c.disp_dt);
            rep += c.replay;
            gpu += c.gpu;
            lt += (c.flags & 1) ? 1 : 0;
            if (c.vblanks >= 0) {
                ++wv;
                ww += Pace::WrongVblankCount(c.vblanks, ideal) ? 1 : 0;
            }
        }
        const double span = static_cast<double>(st.compact[i1 - 1].t_s) - static_cast<double>(st.compact[i0].t_s);
        const double cnt = static_cast<double>(i1 - i0);
        std::snprintf(b, sizeof(b), "  [%4.0f-%4.0f] %6.2f | %7.2f | %6.2f | %6.2f | %6.2f | %5.1f\n", t, t + 30.0, span > 0 ? (cnt - 1) / span : 0.0,
                      pct(d, 99), wv ? 100.0 * static_cast<double>(ww) / static_cast<double>(wv) : kNaN, rep / cnt, gpu / cnt, 100.0 * static_cast<double>(lt) / cnt);
        out += b;
        i0 = i1;
    }
    out += BuildAttribution(st);
    (void)now_ms;
    return out;
}

void WriteSummaryFile(State& st, double now_ms) {
    st.last_summary_ms = now_ms;
    if (st.path.empty()) return;
    Io::WriteFileAsync(Io::DiagWriter(), st.path + ".summary.txt", BuildSummary(st, now_ms));
}

} // namespace

bool Enabled() {
    State& st = State::Get();
    std::scoped_lock lock{st.m};
    st.EnsureInit();
    return st.enabled;
}

void SetPath(const std::string& path) {
    State& st = State::Get();
    std::scoped_lock lock{st.m};
    st.tried = true;
    st.path = path;
    st.enabled = !path.empty();
}

void SetMeta(const std::string& key, const std::string& value) {
    State& st = State::Get();
    std::scoped_lock lock{st.m};
    st.EnsureInit();
    if (!st.enabled) return;
    for (auto& kv : st.meta) {
        if (kv.first == key) {
            kv.second = value;
            return;
        }
    }
    st.meta.emplace_back(key, value);
}

void Event(const std::string& text) {
    State& st = State::Get();
    std::scoped_lock lock{st.m};
    st.EnsureInit();
    if (!st.enabled || st.finished) return;
    const double now = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    char b[64];
    std::snprintf(b, sizeof(b), "#event t_ms=%.3f ", st.Rel(now));
    const std::string line = std::string{b} + text + "\n";
    if (st.file.Valid()) {
        st.file.Append(line);
    } else {
        st.events_before_open.push_back(line);
    }
}

void SetRefresh(double period_ms, bool variable) {
    State& st = State::Get();
    std::scoped_lock lock{st.m};
    st.EnsureInit();
    if (!st.enabled) return;
    st.refresh_period_ms = period_ms;
    st.variable = variable;
}

void NotePresentId(u64 present_id, u64 frame) {
    State& st = State::Get();
    std::scoped_lock lock{st.m};
    st.EnsureInit();
    if (!st.enabled || st.finished) return;
    if (st.id_to_frame.size() > 4096) {
        // ids are monotonic: drop the oldest half
        const u64 cut = present_id > 2048 ? present_id - 2048 : 0;
        for (auto it = st.id_to_frame.begin(); it != st.id_to_frame.end();) {
            it = it->first < cut ? st.id_to_frame.erase(it) : std::next(it);
        }
    }
    st.id_to_frame[present_id] = frame;
}

void OnDisplay(u64 present_id, double t_ms, DisplaySource source) {
    State& st = State::Get();
    std::scoped_lock lock{st.m};
    if (!st.enabled || st.finished) return;
    const auto it = st.id_to_frame.find(present_id);
    if (it == st.id_to_frame.end()) return; // a repeat present of a frame (only the first present counts) or an unknown id
    const u64 frame = it->second;
    st.id_to_frame.erase(it);
    for (Row& r : st.pending) {
        if (r.r.frame == frame) {
            r.t_display = t_ms;
            r.src = source;
            st.Flush(t_ms, false);
            return;
        }
    }
    st.early_display[frame] = {t_ms, source};
    if (st.early_display.size() > 256) st.early_display.erase(st.early_display.begin());
}

void OnFrame(const FrameRecord& rec) {
    State& st = State::Get();
    std::scoped_lock lock{st.m};
    st.EnsureInit();
    if (!st.enabled || st.finished) return;
    if (std::isnan(st.t0_ms)) {
        st.t0_ms = rec.t_guest_ms;
        st.meta_set("cause_columns", FirstUse::Enabled() ? "1 (first-use scopes, guest waits, JIT compiles, page faults)" : "0 (first-use accounting off: only jit/minflt/bklg valid)");
    }
    Row row;
    row.r = rec;
    row.added_ms = rec.t_done_ms;
    st.last_step_ms = rec.step_ms > 0.0 ? rec.step_ms : st.last_step_ms;
    const double step = rec.step_ms > 0.0 ? rec.step_ms : 1000.0 / 60.0;
    if (!std::isnan(st.prev_t_guest)) {
        row.guest_dt = rec.t_guest_ms - st.prev_t_guest;
        row.late = row.guest_dt > 1.25 * step;
    }
    st.prev_t_guest = rec.t_guest_ms;
    // per-frame deltas of the process-wide counters (replay CPU = command replay + submit; GPU collected lazily)
    const PerfSnapshot snap = TakePerfSnapshot();
    if (st.have_perf) {
        row.replay_ms = static_cast<float>(static_cast<double>((snap.record_ns - st.prev_perf.record_ns) + (snap.submit_ns - st.prev_perf.submit_ns)) / 1.0e6);
        row.gpu_ms = static_cast<float>(static_cast<double>(snap.gpu_ns - st.prev_perf.gpu_ns) / 1.0e6);
    }
    const Cum cum = ReadCum(snap);
    if (st.have_perf) {
        row.x = Delta(st.prev_cum, cum);
    }
    st.prev_cum = cum;
    st.prev_perf = snap;
    st.have_perf = true;
    const double cpu = ProcessCpuMs();
    row.cpu_ms = std::isnan(st.prev_cpu_ms) ? 0.0f : static_cast<float>(cpu - st.prev_cpu_ms);
    st.prev_cpu_ms = cpu;
    if (const auto e = st.early_display.find(rec.frame); e != st.early_display.end()) {
        row.t_display = e->second.first;
        row.src = e->second.second;
        st.early_display.erase(e);
    }
    st.OpenIfNeeded();
    st.pending.push_back(row);
    st.Flush(rec.t_done_ms, false);
    if (rec.t_done_ms - st.last_summary_ms > kSummaryPeriodMs) {
        WriteSummaryFile(st, rec.t_done_ms);
    }
}

void BeginSession(const std::string& path) {
    State& st = State::Get();
    std::scoped_lock lock{st.m};
    if (st.enabled && !st.finished) {
        const double now = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
        st.Flush(now, true);
        WriteSummaryFile(st, now);
    }
    st.tried = true;
    st.path = path;
    st.enabled = !path.empty();
    st.Reset();
}

Metrics EndSession() {
    State& st = State::Get();
    std::scoped_lock lock{st.m};
    if (!st.enabled) return {};
    const double now = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    st.Flush(now, true);
    WriteSummaryFile(st, now);
    const Metrics m = ComputeMetrics(st);
    if (st.file.Valid()) {
        st.file.Close();
        st.file = {};
    }
    st.finished = true;
    return m;
}

std::string SummaryText() {
    State& st = State::Get();
    std::scoped_lock lock{st.m};
    if (!st.enabled) return {};
    return BuildSummary(st, 0.0);
}

void Finish() {
    State& st = State::Get();
    std::scoped_lock lock{st.m};
    if (!st.enabled || st.finished) return;
    const double now = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    st.Flush(now, true);
    WriteSummaryFile(st, now);
    st.finished = true;
    if (st.file.Valid()) {
        st.file.Close();
        st.file = {};
    }
    NVNVK_LOG_INFO("NVNVK_TELEMETRY: %llu frames queued for %s (%llu rows dropped: the writer queue was full)",
                   static_cast<unsigned long long>(st.rows_written), st.path.c_str(), static_cast<unsigned long long>(st.rows_dropped));
}

} // namespace NvnVk::Telemetry
