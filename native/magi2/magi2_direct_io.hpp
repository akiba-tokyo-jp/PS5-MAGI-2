// SPDX-License-Identifier: MIT
// 4096-Byte Page-Aligned O_DIRECT NVMe MoE Streamer & PS5 Memory Floor Guard
// for PS5-MAGI-2 (Title PPSA99196). No file-backed model mmap is ever used.
#pragma once

#include "magi2_format.h"

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#include <fcntl.h>
#include <unistd.h>

#if __has_include(<ps5platform/kernel.h>)
#define MAGI2_HAS_PS5_KERNEL 1
#include <ps5platform/kernel.h>
#else
#define MAGI2_HAS_PS5_KERNEL 0
#endif

namespace magi2 {

struct MemoryBudgetReport {
    std::uint64_t resident_trunk_bytes = 0;
    std::uint64_t moe_ring_bytes       = 0;
    std::uint64_t activation_bytes     = 0;
    std::uint32_t direct_ram_banks     = 0;
    std::uint64_t max_single_bank_bytes = 0;
    bool          within_ps5_limits    = false;
};

inline MemoryBudgetReport evaluate_ps5_memory_budget(
    const std::uint64_t * bank_sizes,
    std::uint32_t         num_banks,
    std::uint64_t         moe_ring_bytes,
    std::uint64_t         activation_bytes,
    std::uint64_t         total_ps5_direct_capacity = (13824ull << 20) // ~13.5 GiB user-accessible Direct pool
) noexcept {
    MemoryBudgetReport rep{};
    rep.direct_ram_banks = num_banks;
    rep.moe_ring_bytes = moe_ring_bytes;
    rep.activation_bytes = activation_bytes;
    bool banks_ok = (num_banks <= 6u);
    for (std::uint32_t i = 0; i < num_banks; ++i) {
        rep.resident_trunk_bytes += bank_sizes[i];
        if (bank_sizes[i] > rep.max_single_bank_bytes) {
            rep.max_single_bank_bytes = bank_sizes[i];
        }
        if (bank_sizes[i] > MAGI2_MAX_BANK_BYTES) {
            banks_ok = false;
        }
    }
    const std::uint64_t total_needed = rep.resident_trunk_bytes + rep.moe_ring_bytes + rep.activation_bytes;
    const bool floor_ok = (total_needed + MAGI2_MIN_DIRECT_FLOOR <= total_ps5_direct_capacity);
    rep.within_ps5_limits = banks_ok && floor_ok;
    return rep;
}

class AlignedBuffer {
public:
    AlignedBuffer() noexcept = default;
    ~AlignedBuffer() noexcept { reset(); }

    AlignedBuffer(const AlignedBuffer &) = delete;
    AlignedBuffer & operator=(const AlignedBuffer &) = delete;

    AlignedBuffer(AlignedBuffer && other) noexcept
        : ptr_(other.ptr_), size_(other.size_) {
        other.ptr_ = nullptr;
        other.size_ = 0;
    }

    AlignedBuffer & operator=(AlignedBuffer && other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = other.ptr_;
            size_ = other.size_;
            other.ptr_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    bool allocate(std::size_t nbytes, std::size_t alignment = MAGI2_O_DIRECT_ALIGN) noexcept {
        reset();
        if (nbytes == 0) return true;
        const std::size_t aligned_bytes = (nbytes + alignment - 1u) & ~(alignment - 1u);
        void * p = nullptr;
        if (posix_memalign(&p, alignment, aligned_bytes) != 0 || !p) {
            return false;
        }
        std::memset(p, 0, aligned_bytes);
        ptr_ = static_cast<std::uint8_t *>(p);
        size_ = aligned_bytes;
        return true;
    }

    void reset() noexcept {
        if (ptr_) {
            std::free(ptr_);
            ptr_ = nullptr;
            size_ = 0;
        }
    }

    std::uint8_t *       data() noexcept { return ptr_; }
    const std::uint8_t * data() const noexcept { return ptr_; }
    std::size_t          size() const noexcept { return size_; }

private:
    std::uint8_t * ptr_  = nullptr;
    std::size_t    size_ = 0;
};

inline bool pread_exact(int fd, void * dst, std::size_t nbytes, std::uint64_t offset) noexcept {
    auto * out = static_cast<std::uint8_t *>(dst);
    std::size_t done = 0;
    while (done < nbytes) {
        const ssize_t r = ::pread(fd, out + done, nbytes - done, static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += static_cast<std::size_t>(r);
    }
    return true;
}

// 4-thread parallel 4 MiB chunked O_DIRECT pread (Queue Depth 4 for PS5 PCIe 4.0 NVMe saturation)
inline bool pread_parallel_4m(int fd, void * dst, std::size_t nbytes, std::uint64_t offset) noexcept {
    static constexpr std::size_t kChunkBytes = 4ull << 20; // 4 MiB = 1024 x 4096 B O_DIRECT pages
    if (nbytes < (16ull << 20) || (nbytes % MAGI2_O_DIRECT_ALIGN) != 0u || (offset % MAGI2_O_DIRECT_ALIGN) != 0u) {
        return pread_exact(fd, dst, nbytes, offset);
    }
    auto * out = static_cast<std::uint8_t *>(dst);
    const std::size_t num_chunks = (nbytes + kChunkBytes - 1u) / kChunkBytes;
    std::atomic<std::size_t> next_idx{0};
    std::atomic<bool> ok{true};

    auto worker = [&]() {
        for (;;) {
            const std::size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= num_chunks || !ok.load(std::memory_order_relaxed)) return;
            const std::size_t pos = idx * kChunkBytes;
            const std::size_t len = ((pos + kChunkBytes) <= nbytes) ? kChunkBytes : (nbytes - pos);
            if (!pread_exact(fd, out + pos, len, offset + pos)) {
                ok.store(false, std::memory_order_relaxed);
                return;
            }
        }
    };

    std::thread pool[3];
    const std::size_t n_helpers = (num_chunks >= 4u) ? 3u : (num_chunks - 1u);
    for (std::size_t i = 0; i < n_helpers; ++i) {
        pool[i] = std::thread(worker);
    }
    worker();
    for (std::size_t i = 0; i < n_helpers; ++i) {
        if (pool[i].joinable()) pool[i].join();
    }
    return ok.load(std::memory_order_relaxed);
}

// Per-layer 4096-aligned O_DIRECT MoE bundle reader ("MG2MOE21")
class DirectMoeBundleReader {
public:
    DirectMoeBundleReader() noexcept = default;
    ~DirectMoeBundleReader() noexcept { close(); }

    DirectMoeBundleReader(const DirectMoeBundleReader &) = delete;
    DirectMoeBundleReader & operator=(const DirectMoeBundleReader &) = delete;

    DirectMoeBundleReader(DirectMoeBundleReader && o) noexcept
        : fd_(o.fd_), is_o_direct_(o.is_o_direct_), hdr_(o.hdr_), qtip_luts_(static_cast<AlignedBuffer &&>(o.qtip_luts_)) {
        o.fd_ = -1;
        o.is_o_direct_ = false;
    }

    bool open(const char * path) noexcept {
        close();
        int flags = O_RDONLY;
#if defined(O_DIRECT)
        fd_ = ::open(path, flags | O_DIRECT);
        if (fd_ >= 0) {
            is_o_direct_ = true;
        }
#endif
        if (fd_ < 0) {
            fd_ = ::open(path, flags);
            is_o_direct_ = false;
        }
        if (fd_ < 0) return false;

        AlignedBuffer hdr_page;
        if (!hdr_page.allocate(MAGI2_O_DIRECT_ALIGN, MAGI2_O_DIRECT_ALIGN)) {
            close();
            return false;
        }
        if (!pread_exact(fd_, hdr_page.data(), MAGI2_O_DIRECT_ALIGN, 0)) {
            // Some host tmpfs mounts accept open(O_DIRECT) but reject O_DIRECT pread; fallback cleanly
            ::close(fd_);
            fd_ = ::open(path, O_RDONLY);
            is_o_direct_ = false;
            if (fd_ < 0 || !pread_exact(fd_, hdr_page.data(), MAGI2_O_DIRECT_ALIGN, 0)) {
                close();
                return false;
            }
        }
        std::memcpy(&hdr_, hdr_page.data(), sizeof(Magi2MoeBundleHeader));
        if (std::memcmp(hdr_.magic, MAGI2_MOE_MAGIC_STR, 8) != 0 || hdr_.version != 1u) {
            close();
            return false;
        }
        if ((hdr_.experts_base_offset % MAGI2_O_DIRECT_ALIGN) != 0u ||
            (hdr_.expert_stride_bytes % MAGI2_O_DIRECT_ALIGN) != 0u) {
            close();
            return false;
        }
        if (hdr_.dtype == MAGI2_DTYPE_QTIP_2BIT) {
            if (hdr_.experts_base_offset < MAGI2_O_DIRECT_ALIGN + MAGI2_QTIP_LUTS_BYTES ||
                !qtip_luts_.allocate(MAGI2_QTIP_LUTS_BYTES, MAGI2_O_DIRECT_ALIGN) ||
                !pread_exact(fd_, qtip_luts_.data(), MAGI2_QTIP_LUTS_BYTES, MAGI2_O_DIRECT_ALIGN)) {
                close();
                return false;
            }
        } else if (hdr_.dtype == MAGI2_DTYPE_W3A8) {
            if (hdr_.experts_base_offset < MAGI2_O_DIRECT_ALIGN + MAGI2_W3A8_CB_PAGE_BYTES ||
                !qtip_luts_.allocate(MAGI2_W3A8_CB_PAGE_BYTES, MAGI2_O_DIRECT_ALIGN) ||
                !pread_exact(fd_, qtip_luts_.data(), MAGI2_W3A8_CB_PAGE_BYTES, MAGI2_O_DIRECT_ALIGN)) {
                close();
                return false;
            }
        }
        return true;
    }

    void close() noexcept {
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        is_o_direct_ = false;
        qtip_luts_.reset();
    }

    // Stream 1 or more contiguous experts [first_expert .. first_expert + count - 1] into arbitrary 4K-aligned destination
    bool read_expert_span_raw(std::uint32_t first_expert, std::uint32_t count, void * dst, std::size_t dst_cap) const noexcept {
        if (fd_ < 0 || !dst || count == 0 || first_expert + count > hdr_.total_experts) {
            return false;
        }
        const std::size_t total_bytes = static_cast<std::size_t>(hdr_.expert_stride_bytes) * count;
        if (dst_cap < total_bytes) return false;
        const std::uint64_t off = hdr_.experts_base_offset +
                                  static_cast<std::uint64_t>(first_expert) * hdr_.expert_stride_bytes;
        return pread_parallel_4m(fd_, dst, total_bytes, off);
    }

    // Stream 1 or more contiguous experts [first_expert .. first_expert + count - 1] in a single 4K-aligned pread
    bool read_expert_span(std::uint32_t first_expert, std::uint32_t count, AlignedBuffer & slot_buf) const noexcept {
        if (fd_ < 0 || count == 0 || first_expert + count > hdr_.total_experts) {
            return false;
        }
        const std::size_t total_bytes = static_cast<std::size_t>(hdr_.expert_stride_bytes) * count;
        if (slot_buf.size() < total_bytes) {
            if (!slot_buf.allocate(total_bytes, MAGI2_O_DIRECT_ALIGN)) return false;
        }
        return read_expert_span_raw(first_expert, count, slot_buf.data(), slot_buf.size());
    }

    bool                         is_open() const noexcept { return fd_ >= 0; }
    bool                         uses_o_direct() const noexcept { return is_o_direct_; }
    const Magi2MoeBundleHeader & header() const noexcept { return hdr_; }
    const float *                qtip_luts() const noexcept {
        return qtip_luts_.size() >= MAGI2_QTIP_LUTS_BYTES
                   ? reinterpret_cast<const float *>(qtip_luts_.data())
                   : nullptr;
    }
    const float *                w3a8_codebooks() const noexcept {
        return (hdr_.dtype == MAGI2_DTYPE_W3A8 && qtip_luts_.size() >= 64u)
                   ? reinterpret_cast<const float *>(qtip_luts_.data())
                   : nullptr;
    }

private:
    int                  fd_          = -1;
    bool                 is_o_direct_ = false;
    Magi2MoeBundleHeader hdr_{};
    AlignedBuffer        qtip_luts_{};
};

} // namespace magi2
