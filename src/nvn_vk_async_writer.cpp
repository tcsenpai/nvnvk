// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_async_writer.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <mutex>

#include <pthread.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "nvn_vk_env.h"
#include "nvn_vk_log.h"

namespace NvnVk::Io {

namespace {

using Clock = std::chrono::steady_clock;
constexpr std::size_t kOpOverhead = 128; ///< bookkeeping per queued op (the std::function, the deque slot, the key)

u64 NowNs() {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count());
}

void LowerThisThreadPriority() {
#if defined(__ANDROID__)
    // Bionic: nice 19 for this thread only. No raw ioprio_set: Bionic has no wrapper for it, and an app process runs under a seccomp
    // allowlist where a syscall outside the list kills the process (SIGSYS); not verified for this one, so it is not risked.
    setpriority(PRIO_PROCESS, static_cast<id_t>(::gettid()), 19);
#elif defined(__linux__)
    const auto tid = static_cast<id_t>(::syscall(SYS_gettid));
    setpriority(PRIO_PROCESS, tid, 19);
    // best-effort class, lowest level (7): an idle-class writer could starve forever behind a busy disk
    constexpr int kIoprioWhoProcess = 1, kIoprioClassBe = 2, kIoprioClassShift = 13;
    ::syscall(SYS_ioprio_set, kIoprioWhoProcess, static_cast<int>(tid), (kIoprioClassBe << kIoprioClassShift) | 7);
#endif
}

} // namespace

long TestIoDelayMs() {
    static const long ms = [] {
        const char* v = ::NvnVk::GetEnv("NVNVK_TEST_IO_DELAY_MS");
        return v && *v ? std::max(0L, std::strtol(v, nullptr, 10)) : 0L;
    }();
    return ms;
}

struct AsyncWriter::Shared {
    struct Item {
        Op op;
        std::size_t bytes{};
        std::string key;
    };

    std::string name;
    std::size_t capacity{};
    mutable std::mutex m;
    std::condition_variable work_cv;
    std::condition_variable idle_cv;
    std::deque<Item> queue;
    bool running_op{};
    bool accepting{true};
    bool stop{};
    bool exited{};
    bool inline_mode{};
    bool started{};
    std::atomic<u64> running_since_ns{0};
    WriterStats st;

    void RunOne(Op& op) {
        if (const long delay = TestIoDelayMs(); delay > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(delay));
        }
        op();
    }

    void NoteDone(u64 t0) {
        const double ms = static_cast<double>(NowNs() - t0) / 1e6;
        ++st.completed;
        st.total_op_ms += ms;
        st.max_op_ms = std::max(st.max_op_ms, ms);
        if (ms > 1000.0) {
            ++st.ops_over_1s;
        }
    }

    WriterStats Snapshot() const {
        std::scoped_lock l{m};
        WriterStats w = st;
        w.pending_ops = queue.size();
        const u64 since = running_since_ns.load(std::memory_order_relaxed);
        w.running_ms = since ? static_cast<double>(NowNs() - since) / 1e6 : 0.0;
        return w;
    }

    void Loop() {
        std::unique_lock lock{m};
        for (;;) {
            work_cv.wait(lock, [&] { return stop || !queue.empty(); });
            if (queue.empty()) {
                break; // stop requested and nothing left
            }
            Item item = std::move(queue.front());
            queue.pop_front();
            running_op = true;
            const u64 t0 = NowNs();
            running_since_ns.store(t0, std::memory_order_relaxed);
            lock.unlock();
            RunOne(item.op);
            item.op = nullptr; // release the data outside the lock
            lock.lock();
            running_since_ns.store(0, std::memory_order_relaxed);
            running_op = false;
            st.pending_bytes -= std::min<u64>(st.pending_bytes, item.bytes);
            NoteDone(t0);
            if (queue.empty()) {
                idle_cv.notify_all();
            }
            if (stop && queue.empty()) {
                break;
            }
        }
        exited = true;
        idle_cv.notify_all();
    }
};

namespace {

std::mutex g_registry_mutex;
std::vector<std::weak_ptr<AsyncWriter::Shared>>& Registry() {
    static auto* r = new std::vector<std::weak_ptr<AsyncWriter::Shared>>; // never destroyed: writers may report during teardown
    return *r;
}

} // namespace

bool AsyncWriter::InlineRequested() {
    static const bool on = [] {
        const char* v = ::NvnVk::GetEnv("NVNVK_ASYNC_IO");
        return v && v[0] == '0';
    }();
    return on;
}

AsyncWriter::AsyncWriter(std::string name, std::size_t capacity_bytes) : s_{std::make_shared<Shared>()} {
    s_->name = std::move(name);
    s_->capacity = capacity_bytes;
    s_->st.name = s_->name;
    s_->st.capacity_bytes = capacity_bytes;
    s_->inline_mode = InlineRequested();
    s_->st.inline_mode = s_->inline_mode;
    {
        std::scoped_lock lock{g_registry_mutex};
        auto& reg = Registry();
        std::erase_if(reg, [](const auto& w) { return w.expired(); });
        reg.push_back(s_);
    }
    std::shared_ptr<Shared> s = s_;
    thread_ = std::thread{[s] {
        pthread_setname_np(pthread_self(), s->name.substr(0, 15).c_str());
        LowerThisThreadPriority();
        s->Loop();
    }};
}

AsyncWriter::~AsyncWriter() {
    Stop(kDefaultStopTimeout);
}

void AsyncWriter::SetInline(bool on) {
    std::scoped_lock lock{s_->m};
    if (!s_->started) {
        s_->inline_mode = on;
        s_->st.inline_mode = on;
    }
}

bool AsyncWriter::Submit(Op op, std::size_t bytes, std::string key) {
    Shared& s = *s_;
    const std::size_t cost = bytes + kOpOverhead;
    std::unique_lock lock{s.m};
    s.started = true;
    if (!s.accepting) {
        ++s.st.dropped;
        s.st.dropped_bytes += bytes;
        return false;
    }
    if (s.inline_mode) {
        ++s.st.submitted;
        lock.unlock();
        const u64 t0 = NowNs();
        s.RunOne(op);
        lock.lock();
        s.NoteDone(t0);
        return true;
    }
    if (!key.empty()) {
        for (auto& item : s.queue) {
            if (item.key == key) {
                if (s.st.pending_bytes - item.bytes + cost > s.capacity) {
                    break; // the newer content does not fit: keep the older one, drop this
                }
                s.st.pending_bytes = s.st.pending_bytes - item.bytes + cost;
                s.st.peak_pending_bytes = std::max(s.st.peak_pending_bytes, s.st.pending_bytes);
                Op old = std::move(item.op);
                item.op = std::move(op);
                item.bytes = cost;
                ++s.st.coalesced;
                ++s.st.submitted;
                lock.unlock(); // `old` (and the data it holds) is released outside the lock
                return true;
            }
        }
    }
    if (s.st.pending_bytes + cost > s.capacity) {
        ++s.st.dropped;
        s.st.dropped_bytes += bytes;
        return false;
    }
    s.st.pending_bytes += cost;
    s.st.peak_pending_bytes = std::max(s.st.peak_pending_bytes, s.st.pending_bytes);
    ++s.st.submitted;
    s.queue.push_back({std::move(op), cost, std::move(key)});
    lock.unlock();
    s.work_cv.notify_one();
    return true;
}

bool AsyncWriter::Flush(std::chrono::milliseconds timeout) {
    Shared& s = *s_;
    std::unique_lock lock{s.m};
    return s.idle_cv.wait_for(lock, timeout, [&] { return s.exited || (s.queue.empty() && !s.running_op); }) && s.queue.empty() &&
           !s.running_op;
}

bool AsyncWriter::Stop(std::chrono::milliseconds timeout) {
    Shared& s = *s_;
    {
        std::scoped_lock lock{s.m};
        if (s.st.stopped) {
            return s.queue.empty();
        }
        s.accepting = false;
    }
    const bool flushed = Flush(timeout);
    bool exited;
    std::size_t abandoned = 0;
    {
        std::unique_lock lock{s.m};
        s.st.stopped = true;
        s.stop = true;
        if (!flushed) {
            abandoned = s.queue.size();
            s.st.abandoned += abandoned;
            s.queue.clear();
            s.st.pending_bytes = 0;
        }
        s.work_cv.notify_all();
        // An idle thread exits at once; one blocked inside an op does not, however long we wait.
        exited = s.idle_cv.wait_for(lock, std::chrono::milliseconds(flushed ? 1000 : 50), [&] { return s.exited; });
    }
    if (thread_.joinable()) {
        if (exited) {
            thread_.join();
        } else {
            thread_.detach(); // stuck in the kernel: it co-owns Shared, so it can finish (or never return) safely
        }
    }
    if (!flushed) {
        NVNVK_LOG_WARN("%s: writes still pending after %lld ms at shutdown: %zu queued writes abandoned%s", s.name.c_str(),
                       static_cast<long long>(timeout.count()), abandoned, exited ? "" : " (a write is blocked in the kernel)");
    }
    return flushed;
}

WriterStats AsyncWriter::Stats() const {
    return s_->Snapshot();
}

AsyncWriter& DiagWriter() {
    static AsyncWriter* w = new AsyncWriter("NvnDiagIO", 32u << 20); // never destroyed (see the header)
    return *w;
}

std::vector<WriterStats> AllWriterStats() {
    std::vector<std::shared_ptr<AsyncWriter::Shared>> live;
    {
        std::scoped_lock lock{g_registry_mutex};
        for (const auto& w : Registry()) {
            if (auto p = w.lock()) {
                live.push_back(std::move(p));
            }
        }
    }
    std::vector<WriterStats> out;
    for (const auto& p : live) {
        out.push_back(p->Snapshot());
    }
    return out;
}

std::string FormatWriterStats(const std::vector<WriterStats>& stats) {
    std::string out;
    char buf[400];
    for (const WriterStats& w : stats) {
        std::snprintf(buf, sizeof(buf),
                      "%s: %llu writes (%llu done), %llu dropped (%.1f KiB; queue full), %llu replaced by newer content, %llu abandoned at "
                      "exit; queued now %llu (%.1f KiB), peak %.1f of %.0f KiB; longest write %.0f ms, %llu over 1 s%s%s\n",
                      w.name.c_str(), static_cast<unsigned long long>(w.submitted), static_cast<unsigned long long>(w.completed),
                      static_cast<unsigned long long>(w.dropped), static_cast<double>(w.dropped_bytes) / 1024.0,
                      static_cast<unsigned long long>(w.coalesced), static_cast<unsigned long long>(w.abandoned),
                      static_cast<unsigned long long>(w.pending_ops), static_cast<double>(w.pending_bytes) / 1024.0,
                      static_cast<double>(w.peak_pending_bytes) / 1024.0, static_cast<double>(w.capacity_bytes) / 1024.0, w.max_op_ms,
                      static_cast<unsigned long long>(w.ops_over_1s), w.inline_mode ? " (NVNVK_ASYNC_IO=0: inline on the callers)" : "",
                      w.running_ms > 1000.0 ? " -- A WRITE IS BLOCKED IN THE KERNEL RIGHT NOW" : "");
        out += buf;
        if (w.running_ms > 1000.0) {
            std::snprintf(buf, sizeof(buf), "  (the write in progress has been running for %.0f ms)\n", w.running_ms);
            out += buf;
        }
    }
    return out;
}

bool WriteFileAsync(AsyncWriter& writer, std::string path, std::string data, bool make_dirs) {
    const std::size_t bytes = data.size() + path.size();
    std::string key = "file:" + path;
    return writer.Submit(
        [path = std::move(path), data = std::move(data), make_dirs] {
            namespace fs = std::filesystem;
            std::error_code ec;
            if (make_dirs) {
                fs::create_directories(fs::path(path).parent_path(), ec);
            }
            const std::string tmp = path + ".tmp" + std::to_string(::getpid());
            std::FILE* f = std::fopen(tmp.c_str(), "wb");
            if (!f) {
                return;
            }
            const bool ok = std::fwrite(data.data(), 1, data.size(), f) == data.size();
            if (std::fclose(f) != 0 || !ok || std::rename(tmp.c_str(), path.c_str()) != 0) {
                std::remove(tmp.c_str());
            }
        },
        bytes, std::move(key));
}

struct AsyncFile::State {
    std::string path;
    std::string mode;
    std::FILE* f{};          ///< writer thread only
    bool tried{};            ///< writer thread only
    std::atomic<bool> open_failed{false};
    std::atomic<bool> closed{false};
    std::atomic<u64> dropped{0};
    ~State() {
        if (f) {
            std::fclose(f);
        }
    }
    void Write(const std::string& data) {
        if (!tried) {
            tried = true;
            f = std::fopen(path.c_str(), mode.c_str());
            if (!f) {
                open_failed.store(true);
                NVNVK_LOG_ERROR("cannot open %s for writing", path.c_str());
            }
        }
        if (f) {
            std::fwrite(data.data(), 1, data.size(), f);
            std::fflush(f); // readers (tail -f, analysis tools) see whole rows; the cost is on the writer thread
        }
    }
};

AsyncFile::AsyncFile(AsyncWriter& writer, std::string path, std::string mode)
    : writer_{&writer}, st_{std::make_shared<State>()} {
    st_->path = std::move(path);
    st_->mode = std::move(mode);
}

const std::string& AsyncFile::Path() const {
    static const std::string empty;
    return st_ ? st_->path : empty;
}

bool AsyncFile::Append(std::string data) {
    if (!writer_ || st_->closed.load(std::memory_order_relaxed)) {
        return false;
    }
    const std::size_t bytes = data.size();
    if (!writer_->Submit([st = st_, data = std::move(data)] { st->Write(data); }, bytes)) {
        st_->dropped.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    return true;
}

void AsyncFile::Close() {
    if (!writer_ || st_->closed.exchange(true)) {
        return;
    }
    writer_->Submit(
        [st = st_] {
            if (st->f) {
                std::fclose(st->f);
                st->f = nullptr;
            }
        },
        0);
}

u64 AsyncFile::Dropped() const {
    return st_ ? st_->dropped.load(std::memory_order_relaxed) : 0;
}

bool AsyncFile::OpenFailed() const {
    return st_ && st_->open_failed.load();
}

} // namespace NvnVk::Io
