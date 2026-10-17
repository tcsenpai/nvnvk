// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_builder_codec.h"

#include <cstring>

namespace NvnVk::BuilderCodec {

namespace {

class Writer {
public:
    explicit Writer(u8* out) : p_{out} {}
    template <typename V>
    void Put(const V& v) {
        std::memcpy(p_, &v, sizeof(V));
        p_ += sizeof(V);
    }
    void Bytes(const void* src, std::size_t n) {
        std::memcpy(p_, src, n);
        p_ += n;
    }
    [[nodiscard]] std::size_t Used(const u8* start) const { return static_cast<std::size_t>(p_ - start); }

private:
    u8* p_;
};

class Reader {
public:
    explicit Reader(const u8* in) : p_{in} {}
    template <typename V>
    void Get(V& v) {
        std::memcpy(&v, p_, sizeof(V));
        p_ += sizeof(V);
    }
    void Bytes(void* dst, std::size_t n) {
        std::memcpy(dst, p_, n);
        p_ += n;
    }
    [[nodiscard]] std::size_t Used(const u8* start) const { return static_cast<std::size_t>(p_ - start); }

private:
    const u8* p_;
};

void PutHeader(Writer& w, GuestType type) {
    w.Put(kMagic);
    w.Put(kVersion);
    w.Put(static_cast<u8>(type));
}

} // namespace

bool HasHeader(const u8* in, GuestType type) {
    u16 magic;
    std::memcpy(&magic, in, 2);
    return magic == kMagic && in[2] == kVersion && in[3] == static_cast<u8>(type);
}

// ---- device builder: flags -------------------------------------------------------------------------------------------
void Codec<Guest::DeviceBuilderData>::Encode(const Guest::DeviceBuilderData& in, u8* out) {
    Writer w{out};
    PutHeader(w, kType);
    w.Put(in.flags);
}
bool Codec<Guest::DeviceBuilderData>::Decode(const u8* in, Guest::DeviceBuilderData& out) {
    if (!HasHeader(in, kType)) return false;
    Reader r{in + kHeaderSize};
    r.Get(out.flags);
    return true;
}

// ---- queue builder ---------------------------------------------------------------------------------------------------
void Codec<Guest::QueueBuilderData>::Encode(const Guest::QueueBuilderData& in, u8* out) {
    Writer w{out};
    PutHeader(w, kType);
    w.Put(in.device);
    w.Put(in.flags);
    w.Put(in.priority);
    w.Put(in.set_mask);
    w.Put(in.command_memory_size);
    w.Put(in.compute_memory_size);
    w.Put(in.control_memory_size);
    w.Put(in.command_flush_threshold);
    w.Put(in.queue_memory);
    w.Put(in.queue_memory_size);
}
bool Codec<Guest::QueueBuilderData>::Decode(const u8* in, Guest::QueueBuilderData& out) {
    if (!HasHeader(in, kType)) return false;
    Reader r{in + kHeaderSize};
    r.Get(out.device);
    r.Get(out.flags);
    r.Get(out.priority);
    r.Get(out.set_mask);
    r.Get(out.command_memory_size);
    r.Get(out.compute_memory_size);
    r.Get(out.control_memory_size);
    r.Get(out.command_flush_threshold);
    r.Get(out.queue_memory);
    r.Get(out.queue_memory_size);
    return true;
}

// ---- memory pool builder -----------------------------------------------------------------------------------------------
void Codec<Guest::MemoryPoolBuilderData>::Encode(const Guest::MemoryPoolBuilderData& in, u8* out) {
    Writer w{out};
    PutHeader(w, kType);
    w.Put(in.device);
    w.Put(in.storage);
    w.Put(in.size);
    w.Put(in.flags);
}
bool Codec<Guest::MemoryPoolBuilderData>::Decode(const u8* in, Guest::MemoryPoolBuilderData& out) {
    if (!HasHeader(in, kType)) return false;
    Reader r{in + kHeaderSize};
    r.Get(out.device);
    r.Get(out.storage);
    r.Get(out.size);
    r.Get(out.flags);
    return true;
}

// ---- buffer builder ----------------------------------------------------------------------------------------------------
void Codec<Guest::BufferBuilderData>::Encode(const Guest::BufferBuilderData& in, u8* out) {
    Writer w{out};
    PutHeader(w, kType);
    w.Put(in.device);
    w.Put(in.pool);
    w.Put(in.offset);
    w.Put(in.size);
}
bool Codec<Guest::BufferBuilderData>::Decode(const u8* in, Guest::BufferBuilderData& out) {
    if (!HasHeader(in, kType)) return false;
    Reader r{in + kHeaderSize};
    r.Get(out.device);
    r.Get(out.pool);
    r.Get(out.offset);
    r.Get(out.size);
    return true;
}

// ---- texture builder ---------------------------------------------------------------------------------------------------
void Codec<Guest::TextureBuilderData>::Encode(const Guest::TextureBuilderData& in, u8* out) {
    Writer w{out};
    PutHeader(w, kType);
    w.Put(in.device);
    w.Put(in.pool);
    w.Put(in.offset);
    w.Put(in.stride);
    w.Put(in.packaged_data);
    w.Put(static_cast<u8>(in.has_packaged_layout ? 1 : 0));
    w.Bytes(in.packaged_layout, sizeof(in.packaged_layout));
    w.Put(in.width);
    w.Put(in.height);
    w.Put(in.depth);
    w.Put(in.levels);
    w.Put(in.samples);
    w.Put(in.target);
    w.Put(in.format);
    w.Put(in.flags);
    w.Put(in.ds_mode);
    w.Put(in.gl_name);
    w.Bytes(in.swizzle, sizeof(in.swizzle));
}
bool Codec<Guest::TextureBuilderData>::Decode(const u8* in, Guest::TextureBuilderData& out) {
    if (!HasHeader(in, kType)) return false;
    Reader r{in + kHeaderSize};
    r.Get(out.device);
    r.Get(out.pool);
    r.Get(out.offset);
    r.Get(out.stride);
    r.Get(out.packaged_data);
    u8 has = 0;
    r.Get(has);
    out.has_packaged_layout = has != 0;
    r.Bytes(out.packaged_layout, sizeof(out.packaged_layout));
    r.Get(out.width);
    r.Get(out.height);
    r.Get(out.depth);
    r.Get(out.levels);
    r.Get(out.samples);
    r.Get(out.target);
    r.Get(out.format);
    r.Get(out.flags);
    r.Get(out.ds_mode);
    r.Get(out.gl_name);
    r.Bytes(out.swizzle, sizeof(out.swizzle));
    return true;
}

// ---- sampler builder (0x30 real bytes: the small enums share bytes, 4 bits each; every NVN value fits) -------------------
void Codec<Guest::SamplerBuilderData>::Encode(const Guest::SamplerBuilderData& in, u8* out) {
    Writer w{out};
    PutHeader(w, kType);
    w.Put(in.lod_bias);
    w.Put(in.lod_min);
    w.Put(in.lod_max);
    w.Put(in.lod_snap);
    w.Put(in.max_anisotropy);
    w.Bytes(in.border, sizeof(in.border));
    w.Put(in.min_filter);
    w.Put(in.mag_filter);
    w.Bytes(in.wrap, sizeof(in.wrap));
    w.Put(static_cast<u8>((in.compare_mode & 0xF) | (in.compare_func << 4)));
    w.Put(static_cast<u8>((in.reduction & 0xF) | (in.border_kind << 4)));
}
bool Codec<Guest::SamplerBuilderData>::Decode(const u8* in, Guest::SamplerBuilderData& out) {
    if (!HasHeader(in, kType)) return false;
    Reader r{in + kHeaderSize};
    r.Get(out.lod_bias);
    r.Get(out.lod_min);
    r.Get(out.lod_max);
    r.Get(out.lod_snap);
    r.Get(out.max_anisotropy);
    r.Bytes(out.border, sizeof(out.border));
    r.Get(out.min_filter);
    r.Get(out.mag_filter);
    r.Bytes(out.wrap, sizeof(out.wrap));
    u8 cmp = 0;
    u8 red = 0;
    r.Get(cmp);
    r.Get(red);
    out.compare_mode = cmp & 0xF;
    out.compare_func = cmp >> 4;
    out.reduction = red & 0xF;
    out.border_kind = red >> 4;
    return true;
}

} // namespace NvnVk::BuilderCodec
