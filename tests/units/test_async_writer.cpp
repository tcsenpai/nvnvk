// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Unit test of the background file writer (nvn_vk_async_writer.h): ops run in order on the writer thread, the queue is bounded (a
// Submit that does not fit is dropped and counted, without waiting), keyed ops replace queued older content, Flush and Stop keep their
// time limits while an op is stuck (a fake sink that blocks like a write(2) waiting for a filesystem transaction), and a writer left
// behind by Stop finishes safely after its owner is gone. The file helpers write through it.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

#include "nvn_vk_async_writer.h"
#include "test_framework.h"

using namespace NvnVk::Io;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

namespace {

/// The fake sink: an op that blocks until the test opens the gate (a disk stuck in a transaction commit).
struct Gate {
    std::mutex m;
    std::condition_variable cv;
    bool open{false};
    std::atomic<bool> entered{false};
    std::atomic<bool> finished{false};
    void Block() {
        entered.store(true);
        std::unique_lock lock{m};
        cv.wait(lock, [&] { return open; });
        finished.store(true);
    }
    void Open() {
        {
            std::scoped_lock lock{m};
            open = true;
        }
        cv.notify_all();
    }
    void WaitEntered() {
        for (int i = 0; i < 2000 && !entered.load(); ++i) {
            std::this_thread::sleep_for(1ms);
        }
    }
};

double MsSince(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

std::filesystem::path MakeTempDir() {
    std::string tmpl = (std::filesystem::temp_directory_path() / "nvn_writer_test_XXXXXX").string();
    const char* made = ::mkdtemp(tmpl.data());
    REQUIRE(made != nullptr);
    return made;
}

std::string ReadAll(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

} // namespace

TEST(AsyncWriterRunsOpsInOrderOnItsOwnThread) {
    AsyncWriter w{"TestWriter", 1 << 20};
    std::vector<int> order;
    std::mutex m;
    std::atomic<bool> on_caller{false};
    const auto caller = std::this_thread::get_id();
    for (int i = 0; i < 100; ++i) {
        CHECK(w.Submit(
            [&, i] {
                if (std::this_thread::get_id() == caller) {
                    on_caller.store(true);
                }
                std::scoped_lock lock{m};
                order.push_back(i);
            },
            10));
    }
    CHECK(w.Flush(5s));
    REQUIRE(order.size() == 100u);
    for (int i = 0; i < 100; ++i) {
        CHECK_EQ(order[i], i);
    }
    CHECK(!on_caller.load());
    const WriterStats s = w.Stats();
    CHECK_EQ(s.submitted, 100u);
    CHECK_EQ(s.completed, 100u);
    CHECK_EQ(s.dropped, 0u);
    CHECK_EQ(s.pending_bytes, 0u);
    CHECK(w.Stop(1s));
}

TEST(AsyncWriterIsBoundedAndDropsWithoutWaiting) {
    auto gate = std::make_shared<Gate>();
    AsyncWriter w{"TestWriter", 8192};
    CHECK(w.Submit([gate] { gate->Block(); }, 0)); // the writer is stuck in this one
    gate->WaitEntered();
    REQUIRE(gate->entered.load());
    std::atomic<int> ran{0};
    int accepted = 0, refused = 0;
    const auto t0 = Clock::now();
    for (int i = 0; i < 1000; ++i) {
        if (w.Submit([&ran] { ++ran; }, 1000)) {
            ++accepted;
        } else {
            ++refused;
        }
    }
    const double submit_ms = MsSince(t0);
    CHECK(submit_ms < 100.0); // a full queue never makes the caller wait
    CHECK(accepted >= 1);
    CHECK(accepted <= 8); // 8192 bytes hold at most 8 ops of 1000 bytes (+ overhead)
    CHECK_EQ(accepted + refused, 1000);
    WriterStats s = w.Stats();
    CHECK_EQ(s.dropped, static_cast<std::uint64_t>(refused));
    CHECK_EQ(s.dropped_bytes, static_cast<std::uint64_t>(refused) * 1000u);
    CHECK(s.peak_pending_bytes <= 8192u);
    CHECK(s.running_ms > 0.0); // the stuck op is visible (watchdog / summary)
    gate->Open();
    CHECK(w.Flush(5s));
    CHECK_EQ(ran.load(), accepted);
    s = w.Stats();
    CHECK_EQ(s.completed, static_cast<std::uint64_t>(accepted) + 1u);
    CHECK_EQ(s.pending_bytes, 0u);
    // room again once the queue drained
    CHECK(w.Submit([&ran] { ++ran; }, 1000));
    CHECK(w.Flush(5s));
}

TEST(AsyncWriterKeyedOpReplacesQueuedContent) {
    auto gate = std::make_shared<Gate>();
    AsyncWriter w{"TestWriter", 1 << 20};
    CHECK(w.Submit([gate] { gate->Block(); }, 0));
    gate->WaitEntered();
    std::vector<int> seen;
    std::mutex m;
    for (int v = 1; v <= 3; ++v) {
        CHECK(w.Submit(
            [&, v] {
                std::scoped_lock lock{m};
                seen.push_back(v);
            },
            100, "summary"));
    }
    gate->Open();
    CHECK(w.Flush(5s));
    REQUIRE(seen.size() == 1u);
    CHECK_EQ(seen[0], 3); // latest content wins
    CHECK_EQ(w.Stats().coalesced, 2u);
}

TEST(AsyncWriterFlushKeepsItsTimeLimitWhileAWriteBlocks) {
    auto gate = std::make_shared<Gate>();
    AsyncWriter w{"TestWriter", 1 << 20};
    CHECK(w.Submit([gate] { gate->Block(); }, 0));
    gate->WaitEntered();
    const auto t0 = Clock::now();
    CHECK(!w.Flush(100ms));
    const double ms = MsSince(t0);
    CHECK(ms >= 90.0);
    CHECK(ms < 1000.0);
    gate->Open();
    CHECK(w.Flush(5s));
}

TEST(AsyncWriterStopWithAWriteStuckInTheKernelNeverHangs) {
    auto gate = std::make_shared<Gate>();
    auto w = std::make_unique<AsyncWriter>("TestWriter", 1 << 20);
    CHECK(w->Submit([gate] { gate->Block(); }, 0));
    gate->WaitEntered();
    auto ran = std::make_shared<std::atomic<int>>(0);
    for (int i = 0; i < 5; ++i) {
        CHECK(w->Submit([ran] { ++*ran; }, 10));
    }
    const auto t0 = Clock::now();
    CHECK(!w->Stop(200ms)); // not everything was written
    const double ms = MsSince(t0);
    CHECK(ms >= 190.0);
    CHECK(ms < 1500.0);
    const WriterStats s = w->Stats();
    CHECK(s.stopped);
    CHECK_EQ(s.abandoned, 5u);
    CHECK(!w->Submit([ran] { ++*ran; }, 10)); // stopped: refused
    w.reset(); // the owner goes away while its thread is still blocked (detached)
    gate->Open(); // the "disk" comes back: the detached thread finishes its op and exits on state it co-owns
    for (int i = 0; i < 2000 && !gate->finished.load(); ++i) {
        std::this_thread::sleep_for(1ms);
    }
    CHECK(gate->finished.load());
    std::this_thread::sleep_for(20ms);
    CHECK_EQ(ran->load(), 0); // the abandoned ops never ran
}

TEST(AsyncWriterStopFlushesWhatIsQueued) {
    AsyncWriter w{"TestWriter", 1 << 20};
    std::atomic<int> ran{0};
    for (int i = 0; i < 20; ++i) {
        CHECK(w.Submit(
            [&ran] {
                std::this_thread::sleep_for(1ms);
                ++ran;
            },
            10));
    }
    CHECK(w.Stop(5s));
    CHECK_EQ(ran.load(), 20);
    CHECK(w.Stop(5s)); // idempotent
}

TEST(AsyncWriterInlineModeRunsOnTheCaller) {
    AsyncWriter w{"TestWriter", 64};
    w.SetInline(true);
    const auto caller = std::this_thread::get_id();
    bool on_caller = false;
    CHECK(w.Submit([&] { on_caller = std::this_thread::get_id() == caller; }, 1000)); // no capacity check inline
    CHECK(on_caller);
    CHECK(w.Stats().inline_mode);
    CHECK_EQ(w.Stats().completed, 1u);
}

TEST(AsyncWriterFileHelpers) {
    const std::filesystem::path dir = MakeTempDir();
    {
        AsyncWriter w{"TestWriter", 1 << 20};
        AsyncFile f{w, (dir / "log.csv").string(), "w"};
        CHECK(f.Valid());
        CHECK(f.Append("a,b\n"));
        CHECK(f.Append("1,2\n"));
        f.Close();
        CHECK(!f.Append("after close\n"));
        // atomic rewrite: the queued older content is replaced by the newer one while the writer is busy
        auto gate = std::make_shared<Gate>();
        CHECK(w.Submit([gate] { gate->Block(); }, 0));
        gate->WaitEntered();
        CHECK(WriteFileAsync(w, (dir / "sub" / "summary.txt").string(), "old", /*make_dirs=*/true));
        CHECK(WriteFileAsync(w, (dir / "sub" / "summary.txt").string(), "new", /*make_dirs=*/true));
        CHECK(!std::filesystem::exists(dir / "sub" / "summary.txt")); // nothing written by the callers themselves
        gate->Open();
        CHECK(w.Flush(5s));
        CHECK(ReadAll(dir / "log.csv") == "a,b\n1,2\n");
        CHECK(ReadAll(dir / "sub" / "summary.txt") == "new");
        CHECK(!f.OpenFailed());
        AsyncFile bad{w, (dir / "missing_dir" / "x.csv").string(), "w"};
        CHECK(bad.Append("x"));
        CHECK(w.Flush(5s));
        CHECK(bad.OpenFailed());
    }
    std::filesystem::remove_all(dir);
}

TEST(AsyncWriterStatsListEveryLiveWriter) {
    AsyncWriter w{"TestListed", 4096};
    bool found = false;
    for (const WriterStats& s : AllWriterStats()) {
        found = found || s.name == "TestListed";
    }
    CHECK(found);
    const std::string text = FormatWriterStats({w.Stats()});
    CHECK(text.find("TestListed") != std::string::npos);
}
