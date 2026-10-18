// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Background file writer: every file the layer writes while a game runs (shader cache records, the used-variants list, run summaries,
// reports, telemetry, watchdog dumps, debug logs) goes through one of these, so no thread that gates rendering or guest progress ever
// waits for the disk. A filesystem can stall any write-side call for seconds (btrfs: open(O_CREAT), rename, unlink and even the mtime
// update of a plain write(2) wait for the running transaction commit); with the writes on a low-priority thread such a stall only
// delays the file, never a frame.
//
// Bounded: the queue holds at most `capacity_bytes` of data; a Submit that does not fit is dropped and counted (losing a cache record
// or a telemetry row is always better than blocking the caller). Ops run in submission order on one thread. Stop/Flush take a time
// limit and never hang exit: a writer stuck in the kernel is left behind (it only touches state it co-owns).

#pragma once

#include <chrono>
#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "nvnvk/types.h"

namespace NvnVk::Io {

struct WriterStats {
    std::string name;
    u64 submitted{};          ///< ops accepted (queued or run inline)
    u64 completed{};          ///< ops that ran to the end
    u64 dropped{};            ///< ops refused: the queue was full (or the writer stopped)
    u64 dropped_bytes{};
    u64 coalesced{};          ///< queued ops replaced by a newer op with the same key before they ran
    u64 abandoned{};          ///< ops still queued when Stop's time limit expired
    u64 pending_ops{};
    u64 pending_bytes{};
    u64 peak_pending_bytes{};
    u64 capacity_bytes{};
    u64 ops_over_1s{};
    double max_op_ms{};
    double total_op_ms{};
    double running_ms{};      ///< age of the op in progress (0 = idle): a large value = the writer is blocked in the kernel right now
    bool inline_mode{};
    bool stopped{};
};

class AsyncWriter {
public:
    using Op = std::function<void()>;

    /// `name` is also the thread name (<= 15 characters). The thread starts at once (low CPU and I/O priority).
    AsyncWriter(std::string name, std::size_t capacity_bytes);
    /// Stop(kDefaultStopTimeout).
    ~AsyncWriter();
    AsyncWriter(const AsyncWriter&) = delete;
    AsyncWriter& operator=(const AsyncWriter&) = delete;

    static constexpr std::chrono::milliseconds kDefaultStopTimeout{2000};

    /// Queues `op` (runs on the writer thread, in submission order). `bytes` = the memory the op holds (counted against the
    /// capacity; every op also counts a small fixed overhead). A non-empty `key` replaces a queued op with the same key that has not
    /// started yet (latest content wins: periodic rewrites of one file). Returns false when the op was dropped (queue full, stopped).
    bool Submit(Op op, std::size_t bytes, std::string key = {});
    /// Waits until the queue is empty and no op runs; false on timeout.
    bool Flush(std::chrono::milliseconds timeout);
    /// Refuses new ops, flushes with `timeout`, stops the thread. When an op still runs after the time limit the thread is detached
    /// and the ops still queued are abandoned (counted). Idempotent. True when everything queued was written.
    bool Stop(std::chrono::milliseconds timeout);
    [[nodiscard]] WriterStats Stats() const;

    /// NVNVK_ASYNC_IO=0: ops run on the submitting thread (the behaviour before this writer existed; A/B and test switch).
    [[nodiscard]] static bool InlineRequested();
    /// Test seam: run ops on the submitting thread (true) or on the writer thread (false); only before the first Submit.
    void SetInline(bool on);

    struct Shared; ///< implementation detail (co-owned by the writer thread)

private:
    std::shared_ptr<Shared> s_;
    std::thread thread_;
};

/// Process-wide writer for diagnostics files (summaries, reports, telemetry, watchdog dumps, debug logs; 32 MiB): created on first use,
/// never destroyed (threads may still report during teardown); NvnVk::Shutdown flushes it with a time limit.
AsyncWriter& DiagWriter();

/// Statistics of every live writer (run summary, watchdog).
[[nodiscard]] std::vector<WriterStats> AllWriterStats();
/// One line per writer: "name: N writes, D dropped (B bytes), peak P KiB queued, longest write M ms, ...".
[[nodiscard]] std::string FormatWriterStats(const std::vector<WriterStats>& stats);

/// Writes `data` to `path` on `writer`: temp file + rename (readers never see a partial file); a queued, not yet started write of the
/// same path is replaced. `make_dirs` creates the parent directory first. False = dropped.
bool WriteFileAsync(AsyncWriter& writer, std::string path, std::string data, bool make_dirs = false);

/// Append-only file whose open, writes and close all run on the writer thread (fopen `mode` at the first append). Copyable handle.
class AsyncFile {
public:
    AsyncFile() = default;
    AsyncFile(AsyncWriter& writer, std::string path, std::string mode = "wb");
    [[nodiscard]] bool Valid() const { return writer_ != nullptr; }
    [[nodiscard]] const std::string& Path() const;
    /// Queues `data` (written and flushed to the kernel on the writer thread). False = dropped (counted in Dropped()).
    bool Append(std::string data);
    /// Queues the close; later appends are ignored.
    void Close();
    [[nodiscard]] u64 Dropped() const;
    /// True once the writer thread failed to open the file.
    [[nodiscard]] bool OpenFailed() const;

private:
    struct State;
    AsyncWriter* writer_{};
    std::shared_ptr<State> st_;
};

/// Test hook NVNVK_TEST_IO_DELAY_MS=<ms>: every op of every writer sleeps that long first (a disk that stalls each write). Read once.
[[nodiscard]] long TestIoDelayMs();

} // namespace NvnVk::Io
