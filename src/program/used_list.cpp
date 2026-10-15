// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_env.h"
#include "program/used_list.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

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

UsedList::UsedList(std::string path) : path_{std::move(path)} {
    if (path_.empty()) {
        return;
    }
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
            if (std::FILE* out = std::fopen(path_.c_str(), "ab")) {
                std::fputc('\n', out);
                std::fclose(out);
            }
        }
    }
}

UsedList::~UsedList() {
    if (out_) {
        std::fclose(out_);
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
    if (!path_.empty()) {
        static const bool reopen = [] {
            const char* v = ::NvnVk::GetEnv("NVNVK_USEDLIST_REOPEN");
            return v && v[0] == '1';
        }();
        std::error_code ec;
        const std::string line = blob.Hex() + " " + AnswersHex(answers) + "\n";
        if (reopen) {
            std::filesystem::create_directories(std::filesystem::path(path_).parent_path(), ec);
            // O_APPEND single small write per record: concurrent sessions interleave whole lines
            if (std::FILE* f = std::fopen(path_.c_str(), "ab")) {
                std::fwrite(line.data(), 1, line.size(), f);
                std::fclose(f);
            }
        } else {
            if (!out_) {
                std::filesystem::create_directories(std::filesystem::path(path_).parent_path(), ec);
                out_ = std::fopen(path_.c_str(), "ab");
                if (out_) {
                    std::setvbuf(out_, nullptr, _IONBF, 0); // every record is one O_APPEND write(2): whole lines even with several sessions
                }
            }
            if (out_) {
                [[maybe_unused]] const auto n = ::write(::fileno(out_), line.data(), line.size());
            }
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
