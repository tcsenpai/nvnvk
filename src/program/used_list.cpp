// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "program/used_list.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

#include <fcntl.h>
#include <unistd.h>

namespace NvnVk::Shaders {

namespace {

bool ParseHash(const std::string& s, Hash128& out) {
    if (s.size() != 32) {
        return false;
    }
    for (char c : s) {
        if (!std::isxdigit(static_cast<unsigned char>(c))) {
            return false;
        }
    }
    out.hi = std::strtoull(s.substr(0, 16).c_str(), nullptr, 16);
    out.lo = std::strtoull(s.substr(16, 16).c_str(), nullptr, 16);
    return true;
}

std::string AnswersHex(const std::vector<u8>& a) {
    if (a.empty()) {
        return "-";
    }
    std::string s;
    char b[4];
    for (u8 v : a) {
        std::snprintf(b, sizeof(b), "%02x", v);
        s += b;
    }
    return s;
}

bool ParseAnswers(const std::string& s, std::vector<u8>& out) {
    out.clear();
    if (s == "-") {
        return true;
    }
    if (s.empty() || s.size() % 2 != 0) {
        return false;
    }
    for (std::size_t i = 0; i < s.size(); i += 2) {
        if (!std::isxdigit(static_cast<unsigned char>(s[i])) || !std::isxdigit(static_cast<unsigned char>(s[i + 1]))) {
            return false;
        }
        out.push_back(static_cast<u8>(std::strtoul(s.substr(i, 2).c_str(), nullptr, 16)));
    }
    return true;
}

} // namespace

struct UsedList::AppendFile {
    std::string path;
    int fd{-1}; ///< writer thread only
    bool tried{};
    ~AppendFile() {
        if (fd >= 0) {
            ::close(fd);
        }
    }
    void Append(const std::string& line) {
        if (!tried) {
            tried = true;
            std::error_code ec;
            std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
            fd = ::open(path.c_str(), O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC, 0644);
        }
        if (fd >= 0) {
            // one O_APPEND write(2) per record: concurrent sessions interleave whole lines
            [[maybe_unused]] const auto n = ::write(fd, line.data(), line.size());
        }
    }
};

UsedList::UsedList(std::string path, Io::AsyncWriter& writer) : path_{std::move(path)}, writer_{writer} {
    if (path_.empty()) {
        return;
    }
    file_ = std::make_shared<AppendFile>();
    file_->path = path_;
    std::ifstream f(path_);
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream ls(line);
        std::string h, a;
        Hash128 hash;
        std::vector<u8> answers;
        if (!(ls >> h >> a) || !ParseHash(h, hash) || !ParseAnswers(a, answers)) {
            continue; // torn last line of a crashed session: ignore
        }
        auto& list = map_[hash];
        if (std::find(list.begin(), list.end(), answers) == list.end()) {
            list.push_back(std::move(answers));
            ++variants_;
            ++loaded_;
        }
    }
    f.clear();
    f.seekg(0, std::ios::end);
    const auto size = f.tellg();
    if (size > 0) {
        f.seekg(-1, std::ios::end);
        if (f.get() != '\n') { // a session died inside a line: end it so the next record starts on a fresh line
            writer_.Submit([file = file_] { file->Append("\n"); }, 1);
        }
    }
}

UsedList::~UsedList() {
    if (file_) {
        // the descriptor is closed by the writer thread too (after the appends still queued)
        writer_.Submit([file = std::move(file_)] {}, 0);
    }
}

bool UsedList::Find(const Hash128& blob, std::vector<std::vector<u8>>& answers) const {
    std::scoped_lock lock{mutex_};
    const auto it = map_.find(blob);
    if (it == map_.end()) {
        return false;
    }
    answers = it->second;
    return true;
}

bool UsedList::Contains(const Hash128& blob) const {
    std::scoped_lock lock{mutex_};
    return map_.contains(blob);
}

bool UsedList::Add(const Hash128& blob, const std::vector<u8>& answers) {
    std::scoped_lock lock{mutex_};
    auto& list = map_[blob];
    if (std::find(list.begin(), list.end(), answers) != list.end()) {
        return false;
    }
    list.push_back(answers);
    ++variants_;
    if (file_) {
        std::string line = blob.Hex() + " " + AnswersHex(answers) + "\n";
        const std::size_t bytes = line.size();
        if (!writer_.Submit([file = file_, line = std::move(line)] { file->Append(line); }, bytes)) {
            dropped_.fetch_add(1, std::memory_order_relaxed);
        }
    }
    return true;
}

std::size_t UsedList::BlobCount() const {
    std::scoped_lock lock{mutex_};
    return map_.size();
}

std::size_t UsedList::VariantCount() const {
    std::scoped_lock lock{mutex_};
    return variants_;
}

} // namespace NvnVk::Shaders
