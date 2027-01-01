// SPDX-License-Identifier: MIT
// 4096-Byte Page-Aligned O_DIRECT NVMe MoE Streamer & PS5 Memory Floor Guard
// for PS5-MAGI-2 (Title PPSA99196). No file-backed model mmap is ever used.
#pragma once

#include "magi2_format.h"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <pthread.h>
#include <string>
#include <thread>
#include <type_traits>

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

inline bool pread_chunked_16m(int fd, void * dst, std::size_t nbytes, std::uint64_t offset) noexcept {
    static constexpr std::size_t kMaxIoChunk = 16ull << 20; // 16 MiB = 1024 x 16 KiB PS5 O_DIRECT pages
    auto * out = static_cast<std::uint8_t *>(dst);
    std::size_t pos = 0;
    while (pos < nbytes) {
        const std::size_t step = ((nbytes - pos) > kMaxIoChunk) ? kMaxIoChunk : (nbytes - pos);
        if (!pread_exact(fd, out + pos, step, offset + pos)) return false;
        pos += step;
    }
    return true;
}

inline bool pwrite_chunked_16m(int fd, const void * src, std::size_t nbytes, std::uint64_t offset) noexcept {
    static constexpr std::size_t kMaxIoChunk = 16ull << 20;
    const auto * in = static_cast<const std::uint8_t *>(src);
    std::size_t done = 0;
    while (done < nbytes) {
        const std::size_t want = ((nbytes - done) > kMaxIoChunk) ? kMaxIoChunk : (nbytes - done);
        const ssize_t w = ::pwrite(fd, in + done, want, static_cast<off_t>(offset + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        done += static_cast<std::size_t>(w);
    }
    return true;
}

// Persistent 8-Way (7 helper pthreads + caller = all 8 PS5 Zen 2 cores, 8 MiB stack each) 4 MiB (256 x 16 KiB) O_DIRECT NVMe Reader Pool
class DirectPreadTeam {
public:
    static constexpr std::size_t kHelpers    = 7u;
    static constexpr std::size_t kChunkBytes = 4ull << 20; // 4 MiB = 256 x 16384 B PS5 O_DIRECT pages

    DirectPreadTeam() noexcept = default;
    ~DirectPreadTeam() noexcept { stop(); }

    DirectPreadTeam(const DirectPreadTeam &) = delete;
    DirectPreadTeam & operator=(const DirectPreadTeam &) = delete;

    bool ensure_started() noexcept {
        if (started_) return true;
        stop_ = false;
        gen_  = 0u;
        pthread_attr_t attr;
        if (::pthread_attr_init(&attr) != 0) return false;
        (void)::pthread_attr_setstacksize(&attr, 8u << 20);
        std::size_t created = 0u;
        for (; created < kHelpers; ++created) {
            if (::pthread_create(&tids_[created], &attr, &DirectPreadTeam::helper_entry, this) != 0) {
                break;
            }
        }
        (void)::pthread_attr_destroy(&attr);
        if (created < kHelpers) {
            {
                std::lock_guard<std::mutex> lk(mtx_);
                stop_ = true;
            }
            cv_go_.notify_all();
            for (std::size_t i = 0; i < created; ++i) (void)::pthread_join(tids_[i], nullptr);
            return false;
        }
        started_ = true;
        return true;
    }

    void stop() noexcept {
        if (!started_) return;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
        }
        cv_go_.notify_all();
        for (std::size_t i = 0; i < kHelpers; ++i) {
            (void)::pthread_join(tids_[i], nullptr);
        }
        started_ = false;
    }

    bool read_parallel(int fd, void * dst, std::size_t nbytes, std::uint64_t offset) noexcept {
        if (nbytes <= kChunkBytes || (nbytes % MAGI2_O_DIRECT_ALIGN) != 0u || (offset % MAGI2_O_DIRECT_ALIGN) != 0u) {
            return pread_exact(fd, dst, nbytes, offset);
        }
        std::lock_guard<std::mutex> serial_lk(call_mtx_);
        if (!ensure_started()) {
            return pread_exact(fd, dst, nbytes, offset);
        }
        const std::size_t n_chunks = (nbytes + kChunkBytes - 1u) / kChunkBytes;
        if (n_chunks <= 1u) {
            return pread_exact(fd, dst, nbytes, offset);
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            fd_         = fd;
            out_        = static_cast<std::uint8_t *>(dst);
            nbytes_     = nbytes;
            offset_     = offset;
            num_chunks_ = n_chunks;
            next_idx_.store(0u, std::memory_order_relaxed);
            ok_.store(true, std::memory_order_relaxed);
            pending_ = kHelpers;
            ++gen_;
        }
        cv_go_.notify_all();
        drain_chunks();
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_done_.wait(lk, [&]() { return pending_ == 0u; });
        }
        return ok_.load(std::memory_order_relaxed);
    }

private:
    static void * helper_entry(void * arg) noexcept {
        static_cast<DirectPreadTeam *>(arg)->helper_loop();
        return nullptr;
    }

    void drain_chunks() noexcept {
        for (;;) {
            const std::size_t idx = next_idx_.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= num_chunks_ || !ok_.load(std::memory_order_relaxed)) return;
            const std::size_t pos = idx * kChunkBytes;
            const std::size_t len = ((pos + kChunkBytes) <= nbytes_) ? kChunkBytes : (nbytes_ - pos);
            if (!pread_exact(fd_, out_ + pos, len, offset_ + pos)) {
                ok_.store(false, std::memory_order_relaxed);
                return;
            }
        }
    }

    void helper_loop() noexcept {
        std::uint64_t seen = 0u;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_go_.wait(lk, [&]() { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
            }
            drain_chunks();
            {
                std::lock_guard<std::mutex> lk(mtx_);
                if (--pending_ == 0u) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    std::mutex              call_mtx_;
    std::mutex              mtx_;
    std::condition_variable cv_go_;
    std::condition_variable cv_done_;
    pthread_t               tids_[kHelpers]{};
    bool                    started_    = false;
    bool                    stop_       = false;
    std::uint64_t           gen_        = 0u;
    std::size_t             pending_    = 0u;
    int                     fd_         = -1;
    std::uint8_t *          out_        = nullptr;
    std::size_t             nbytes_     = 0u;
    std::uint64_t           offset_     = 0u;
    std::size_t             num_chunks_ = 0u;
    std::atomic<std::size_t> next_idx_{0u};
    std::atomic<bool>        ok_{true};
};

inline DirectPreadTeam & global_direct_pread_team() noexcept {
    static DirectPreadTeam team;
    return team;
}

inline bool pread_parallel_4m(int fd, void * dst, std::size_t nbytes, std::uint64_t offset) noexcept {
    return global_direct_pread_team().read_parallel(fd, dst, nbytes, offset);
}

// Per-layer 4096-aligned O_DIRECT MoE bundle reader ("MG2MOE21")
class DirectMoeBundleReader {
public:
    DirectMoeBundleReader() noexcept = default;
    ~DirectMoeBundleReader() noexcept { close(); }

    DirectMoeBundleReader(const DirectMoeBundleReader &) = delete;
    DirectMoeBundleReader & operator=(const DirectMoeBundleReader &) = delete;

    DirectMoeBundleReader(DirectMoeBundleReader && o) noexcept
        : fd_(o.fd_),
          fd_direct_(o.fd_direct_),
          is_o_direct_(o.is_o_direct_),
          first_direct_errno_(o.first_direct_errno_.load(std::memory_order_relaxed)),
          hdr_(o.hdr_),
          qtip_luts_(static_cast<AlignedBuffer &&>(o.qtip_luts_)) {
        o.fd_ = -1;
        o.fd_direct_ = -1;
        o.is_o_direct_ = false;
    }

    bool open(const char * path) noexcept {
        close();
        fd_ = ::open(path, O_RDONLY);
        if (fd_ < 0) return false;

        AlignedBuffer hdr_page;
        if (!hdr_page.allocate(MAGI2_O_DIRECT_ALIGN, MAGI2_O_DIRECT_ALIGN) ||
            !pread_exact(fd_, hdr_page.data(), MAGI2_O_DIRECT_ALIGN, 0)) {
            close();
            return false;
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

        // Probe hardware 16 KiB-page O_DIRECT (PS5 FreeBSD PAGE_BYTES = 16384; also satisfies Linux 4096 B O_DIRECT!)
        is_o_direct_ = false;
        first_direct_errno_.store(0, std::memory_order_relaxed);
#if defined(O_DIRECT)
        if (hdr_.total_file_bytes >= MAGI2_PS5_PAGE_ALIGN) {
            AlignedBuffer probe16k;
            if (probe16k.allocate(MAGI2_PS5_PAGE_ALIGN, MAGI2_PS5_PAGE_ALIGN)) {
                errno = 0;
                const int dfd = ::open(path, O_RDONLY | O_DIRECT);
                if (dfd >= 0) {
                    errno = 0;
                    if (pread_exact(dfd, probe16k.data(), MAGI2_PS5_PAGE_ALIGN, 0u)) {
                        fd_direct_   = dfd;
                        is_o_direct_ = true;
                    } else {
                        first_direct_errno_.store(errno != 0 ? errno : -1, std::memory_order_relaxed);
                        ::close(dfd);
                    }
                } else {
                    first_direct_errno_.store(errno != 0 ? errno : -2, std::memory_order_relaxed);
                }
            }
        }
#endif
        return true;
    }

    void close() noexcept {
        if (fd_direct_ >= 0) {
            ::close(fd_direct_);
            fd_direct_ = -1;
        }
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

    // Zero-copy 16 KiB-page aligned QD=8 O_DIRECT DMA straight from existing .mg2moe into UMA VkDeviceMemory!
    // Places requested experts at dst_base + *out_lead_off (always 0 mod 4096 -> valid VkBuffer storage offset)
    // with 0 CPU memcpy bytes and 0 extra SSD rewrite!
    bool read_expert_span_aligned16k(
        std::uint32_t first_expert,
        std::uint32_t count,
        void *        dst_base,
        std::size_t   dst_cap,
        std::size_t * out_lead_off
    ) const noexcept {
        if (fd_ < 0 || !dst_base || !out_lead_off || count == 0u || first_expert + count > hdr_.total_experts) {
            return false;
        }
        const std::size_t total_bytes = static_cast<std::size_t>(hdr_.expert_stride_bytes) * count;
        const std::uint64_t raw_off = hdr_.experts_base_offset +
                                      static_cast<std::uint64_t>(first_expert) * hdr_.expert_stride_bytes;
        const std::uint64_t raw_end = raw_off + total_bytes;
#if defined(__PROSPERO__) || defined(__ORBIS__)
        static constexpr std::uintptr_t kPtrAlign = MAGI2_PS5_PAGE_ALIGN;
#else
        static constexpr std::uintptr_t kPtrAlign = MAGI2_O_DIRECT_ALIGN;
#endif
        const std::size_t lead = static_cast<std::size_t>(raw_off & (MAGI2_PS5_PAGE_ALIGN - 1ull));
        const bool can_zc_direct = (fd_direct_ >= 0) &&
            ((reinterpret_cast<std::uintptr_t>(dst_base) & (kPtrAlign - 1u)) == 0u) &&
            (dst_cap >= lead + total_bytes + MAGI2_PS5_PAGE_ALIGN);
        if (!can_zc_direct) {
            *out_lead_off = 0u;
            return read_expert_span_raw(first_expert, count, dst_base, dst_cap);
        }
        const std::uint64_t al_off   = raw_off - lead;
        const std::uint64_t eof_16k  = hdr_.total_file_bytes & ~static_cast<std::uint64_t>(MAGI2_PS5_PAGE_ALIGN - 1ull);
        const std::uint64_t want_end = (raw_end + MAGI2_PS5_PAGE_ALIGN - 1ull) & ~static_cast<std::uint64_t>(MAGI2_PS5_PAGE_ALIGN - 1ull);
        const std::uint64_t al_end   = (want_end <= eof_16k) ? want_end : eof_16k;
        auto * out = static_cast<std::uint8_t *>(dst_base);
        if (al_end > al_off) {
            const std::size_t direct_len = static_cast<std::size_t>(al_end - al_off);
            errno = 0;
            if (!pread_parallel_4m(fd_direct_, out, direct_len, al_off)) {
                int expected = 0;
                first_direct_errno_.compare_exchange_strong(expected, errno != 0 ? errno : -3);
                *out_lead_off = 0u;
                return read_expert_span_raw(first_expert, count, dst_base, dst_cap);
            }
        }
        if (raw_end > al_end) {
            const std::size_t done_bytes = static_cast<std::size_t>(al_end - al_off);
            const std::size_t tail_bytes = static_cast<std::size_t>(raw_end - al_end);
            if (!pread_exact(fd_, out + done_bytes, tail_bytes, al_end)) {
                return false;
            }
        }
        *out_lead_off = lead;
        return true;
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
    int                          first_direct_errno() const noexcept { return first_direct_errno_.load(std::memory_order_relaxed); }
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
    int                      fd_          = -1;
    int                      fd_direct_   = -1;
    bool                     is_o_direct_ = false;
    mutable std::atomic<int> first_direct_errno_{0};
    Magi2MoeBundleHeader     hdr_{};
    AlignedBuffer            qtip_luts_{};
};

// Persistent 8-Lane (7 helper pthreads + caller = 8 PS5 physical Zen 2 cores, 8 MiB stack each)
// Zero-Copy 16 KiB-Aligned O_DIRECT Multi-Vnode Striped NVMe Store ("MG2STRP1")
class StripedMoeStore {
public:
    static constexpr std::uint32_t kStripes = MAGI2_NUM_MOE_STRIPES;
    static constexpr std::uint32_t kHelpers = kStripes - 1u;

    StripedMoeStore() noexcept {
        for (std::uint32_t s = 0u; s < kStripes; ++s) fds_[s] = -1;
    }
    ~StripedMoeStore() noexcept {
        close();
        stop_workers();
    }

    StripedMoeStore(const StripedMoeStore &) = delete;
    StripedMoeStore & operator=(const StripedMoeStore &) = delete;

    bool open(const char * dir_path) noexcept {
        close();
        if (!dir_path || !dir_path[0]) return false;
        AlignedBuffer hdr_page;
        if (!hdr_page.allocate(MAGI2_PS5_PAGE_ALIGN, MAGI2_PS5_PAGE_ALIGN)) return false;

        std::uint32_t od_cnt = 0u;
        for (std::uint32_t s = 0u; s < kStripes; ++s) {
            char fname[64];
            std::snprintf(fname, sizeof(fname), "/moe_stripe_%u.mg2s", s);
            const std::string spath = std::string(dir_path) + fname;
            int fd = -1;
            bool is_od = false;
#if defined(O_DIRECT)
            fd = ::open(spath.c_str(), O_RDONLY | O_DIRECT);
            if (fd >= 0) {
                if (pread_exact(fd, hdr_page.data(), MAGI2_PS5_PAGE_ALIGN, 0u)) {
                    is_od = true;
                } else {
                    ::close(fd);
                    fd = -1;
                }
            }
#endif
            if (fd < 0) {
                fd = ::open(spath.c_str(), O_RDONLY);
                if (fd < 0 || !pread_exact(fd, hdr_page.data(), MAGI2_PS5_PAGE_ALIGN, 0u)) {
                    if (fd >= 0) ::close(fd);
                    close();
                    return false;
                }
                is_od = false;
            }
            fds_[s] = fd;
            if (is_od) ++od_cnt;

            Magi2MoeStripeHeader sh{};
            std::memcpy(&sh, hdr_page.data(), sizeof(sh));
            if (std::memcmp(sh.magic, MAGI2_STRIPE_MAGIC_STR, 8) != 0 ||
                sh.version != 1u || sh.stripe_index != s || sh.num_stripes != kStripes ||
                sh.slice_bytes == 0u || (sh.slice_bytes % MAGI2_PS5_PAGE_ALIGN) != 0u ||
                sh.data_base_offset < MAGI2_PS5_PAGE_ALIGN || (sh.data_base_offset % MAGI2_PS5_PAGE_ALIGN) != 0u) {
                close();
                return false;
            }
            if (s == 0u) {
                hdr_ = sh;
            } else {
                if (sh.dtype != hdr_.dtype ||
                    sh.num_layers_total != hdr_.num_layers_total ||
                    sh.num_heads_per_layer != hdr_.num_heads_per_layer ||
                    sh.experts_per_head != hdr_.experts_per_head ||
                    sh.total_head_ordinals != hdr_.total_head_ordinals ||
                    sh.expert_stride_bytes != hdr_.expert_stride_bytes ||
                    sh.raw_head_bytes != hdr_.raw_head_bytes ||
                    sh.slice_bytes != hdr_.slice_bytes ||
                    sh.data_base_offset != hdr_.data_base_offset) {
                    close();
                    return false;
                }
            }
        }
        o_direct_stripes_ = od_cnt;
        is_open_ = true;
        return ensure_workers_started();
    }

    void close() noexcept {
        for (std::uint32_t s = 0u; s < kStripes; ++s) {
            if (fds_[s] >= 0) {
                ::close(fds_[s]);
                fds_[s] = -1;
            }
        }
        is_open_ = false;
        o_direct_stripes_ = 0u;
        hdr_ = Magi2MoeStripeHeader{};
        bounce_buf_.reset();
    }

    bool                         is_open() const noexcept { return is_open_; }
    bool                         uses_o_direct() const noexcept { return is_open_ && o_direct_stripes_ == kStripes; }
    std::uint32_t                o_direct_count() const noexcept { return o_direct_stripes_; }
    const Magi2MoeStripeHeader & header() const noexcept { return hdr_; }
    std::size_t                  required_head_buffer_bytes() const noexcept {
        return static_cast<std::size_t>(kStripes) * static_cast<std::size_t>(hdr_.slice_bytes);
    }

    bool has_layer(std::uint32_t layer_idx) const noexcept {
        return is_open_ && layer_idx < MAGI2_MAX_MOE_LAYERS && hdr_.layer_first_ordinal[layer_idx] >= 0;
    }

    // Read [first_rel_expert .. first_rel_expert + count) of (layer_idx, head_idx) across 8 independent stripe files/vnodes (QD=8).
    // When dst is 16 KiB-aligned and dst_cap >= 8 * slice_bytes (always true for gpu_moe_ring_ / gpu_moe_cache_banks_),
    // performs 100% zero-copy O_DIRECT DMA into dst with experts placed at their natural full-head offsets [0 .. E * stride).
    bool read_head_span(
        std::uint32_t layer_idx,
        std::uint32_t head_idx,
        std::uint32_t first_rel_expert,
        std::uint32_t count,
        void *        dst,
        std::size_t   dst_cap
    ) noexcept {
        if (!is_open_ || !dst || count == 0u || layer_idx >= MAGI2_MAX_MOE_LAYERS) return false;
        const std::int32_t ord0 = hdr_.layer_first_ordinal[layer_idx];
        if (ord0 < 0 || head_idx >= hdr_.num_heads_per_layer) return false;
        if (first_rel_expert + count > hdr_.experts_per_head) return false;

        const std::uint32_t ord      = static_cast<std::uint32_t>(ord0) + head_idx;
        const std::uint64_t b0       = static_cast<std::uint64_t>(first_rel_expert) * hdr_.expert_stride_bytes;
        const std::uint64_t b1       = static_cast<std::uint64_t>(first_rel_expert + count) * hdr_.expert_stride_bytes;
        const std::size_t   need_cap = required_head_buffer_bytes();
#if defined(__PROSPERO__) || defined(__ORBIS__)
        static constexpr std::uintptr_t kDmaBufAlign = MAGI2_PS5_PAGE_ALIGN;
#else
        static constexpr std::uintptr_t kDmaBufAlign = MAGI2_O_DIRECT_ALIGN;
#endif
        const bool aligned_dma = ((reinterpret_cast<std::uintptr_t>(dst) & (kDmaBufAlign - 1u)) == 0u);

        std::lock_guard<std::mutex> serial_lk(call_mtx_);
        if (aligned_dma && dst_cap >= need_cap) {
            return dispatch_io_op(false, fds_, static_cast<std::uint8_t *>(dst), ord, b0, b1);
        }
        if (dst_cap < static_cast<std::size_t>(b1)) return false;
        if (bounce_buf_.size() < need_cap) {
            if (!bounce_buf_.allocate(need_cap, MAGI2_PS5_PAGE_ALIGN)) return false;
        }
        if (!dispatch_io_op(false, fds_, bounce_buf_.data(), ord, b0, b1)) return false;
        std::memcpy(static_cast<std::uint8_t *>(dst) + b0, bounce_buf_.data() + b0, static_cast<std::size_t>(b1 - b0));
        return true;
    }

    // Build 8 x 16 KiB-aligned O_DIRECT stripe files ("MG2STRP1") on-console or on-host from existing moe_layer_XX.mg2moe readers.
    // Reuses caller-supplied scratch buffer (e.g. gpu_moe_ring_[0].mapped = 341 MiB) so 0 extra Direct/Flexible RAM is allocated!
    bool build_from_readers(
        const char *                  dir_path,
        const DirectMoeBundleReader * readers,
        std::uint32_t                 num_layers_total,
        void *                        ext_scratch = nullptr,
        std::size_t                   ext_scratch_cap = 0u,
        std::atomic<std::uint32_t> *  progress_layers = nullptr,
        double *                      out_write_mib_s = nullptr
    ) noexcept {
        if (!dir_path || !readers || num_layers_total == 0u || num_layers_total > MAGI2_MAX_MOE_LAYERS) return false;
        close();

        Magi2MoeStripeHeader base_hdr{};
        std::memcpy(base_hdr.magic, MAGI2_STRIPE_MAGIC_STR, 8);
        base_hdr.version          = 1u;
        base_hdr.num_stripes      = kStripes;
        base_hdr.num_layers_total = num_layers_total;
        for (std::uint32_t i = 0u; i < MAGI2_MAX_MOE_LAYERS; ++i) base_hdr.layer_first_ordinal[i] = -1;

        bool found_any = false;
        std::uint32_t total_ords = 0u;
        for (std::uint32_t l = 0u; l < num_layers_total; ++l) {
            if (!readers[l].is_open()) continue;
            const Magi2MoeBundleHeader & mh = readers[l].header();
            if (!found_any) {
                base_hdr.dtype               = mh.dtype;
                base_hdr.num_heads_per_layer = mh.num_heads;
                base_hdr.experts_per_head    = mh.experts_per_head;
                base_hdr.expert_stride_bytes = mh.expert_stride_bytes;
                base_hdr.raw_head_bytes      = static_cast<std::uint64_t>(mh.experts_per_head) * mh.expert_stride_bytes;
                const std::uint64_t unit     = static_cast<std::uint64_t>(kStripes) * MAGI2_PS5_PAGE_ALIGN;
                base_hdr.slice_bytes         = ((base_hdr.raw_head_bytes + unit - 1ull) / unit) * MAGI2_PS5_PAGE_ALIGN;
                base_hdr.data_base_offset    = MAGI2_PS5_PAGE_ALIGN;
                found_any = true;
            } else {
                if (mh.dtype != base_hdr.dtype ||
                    mh.num_heads != base_hdr.num_heads_per_layer ||
                    mh.experts_per_head != base_hdr.experts_per_head ||
                    mh.expert_stride_bytes != base_hdr.expert_stride_bytes) {
                    return false;
                }
            }
            base_hdr.layer_first_ordinal[l] = static_cast<std::int32_t>(total_ords);
            total_ords += mh.num_heads;
        }
        if (!found_any || total_ords == 0u) return false;
        base_hdr.total_head_ordinals = total_ords;
        base_hdr.total_file_bytes    = base_hdr.data_base_offset + static_cast<std::uint64_t>(total_ords) * base_hdr.slice_bytes;

        const std::size_t need_scratch = static_cast<std::size_t>(kStripes) * static_cast<std::size_t>(base_hdr.slice_bytes);
        AlignedBuffer local_scratch;
        std::uint8_t * stage_ptr = nullptr;
        if (ext_scratch && ext_scratch_cap >= need_scratch &&
            ((reinterpret_cast<std::uintptr_t>(ext_scratch) & (MAGI2_PS5_PAGE_ALIGN - 1u)) == 0u)) {
            stage_ptr = static_cast<std::uint8_t *>(ext_scratch);
        } else {
            if (!local_scratch.allocate(need_scratch, MAGI2_PS5_PAGE_ALIGN)) return false;
            stage_ptr = local_scratch.data();
        }

        int tmp_fds[kStripes];
        for (std::uint32_t s = 0u; s < kStripes; ++s) tmp_fds[s] = -1;
        auto cleanup_tmp = [&]() noexcept {
            for (std::uint32_t s = 0u; s < kStripes; ++s) {
                if (tmp_fds[s] >= 0) {
                    ::close(tmp_fds[s]);
                    tmp_fds[s] = -1;
                }
                char tname[80];
                std::snprintf(tname, sizeof(tname), "/moe_stripe_%u.mg2s.tmp", s);
                const std::string tpath = std::string(dir_path) + tname;
                (void)::unlink(tpath.c_str());
            }
        };

        AlignedBuffer hdr_page;
        if (!hdr_page.allocate(MAGI2_PS5_PAGE_ALIGN, MAGI2_PS5_PAGE_ALIGN)) return false;
        for (std::uint32_t s = 0u; s < kStripes; ++s) {
            char tname[80];
            std::snprintf(tname, sizeof(tname), "/moe_stripe_%u.mg2s.tmp", s);
            const std::string tpath = std::string(dir_path) + tname;
            (void)::unlink(tpath.c_str());
            tmp_fds[s] = ::open(tpath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
            if (tmp_fds[s] < 0) {
                cleanup_tmp();
                return false;
            }
            Magi2MoeStripeHeader sh = base_hdr;
            sh.stripe_index = s;
            std::memset(hdr_page.data(), 0, MAGI2_PS5_PAGE_ALIGN);
            std::memcpy(hdr_page.data(), &sh, sizeof(sh));
            if (!pwrite_chunked_16m(tmp_fds[s], hdr_page.data(), MAGI2_PS5_PAGE_ALIGN, 0u)) {
                cleanup_tmp();
                return false;
            }
        }

        std::lock_guard<std::mutex> serial_lk(call_mtx_);
        if (!ensure_workers_started()) {
            cleanup_tmp();
            return false;
        }
        hdr_ = base_hdr; // set slice_bytes & data_base_offset for parallel writer workers
        if (progress_layers) progress_layers->store(0u, std::memory_order_relaxed);
        const auto t0 = std::chrono::steady_clock::now();
        std::uint64_t total_written = static_cast<std::uint64_t>(kStripes) * MAGI2_PS5_PAGE_ALIGN;
        std::uint32_t layers_done = 0u;

        for (std::uint32_t l = 0u; l < num_layers_total; ++l) {
            if (!readers[l].is_open()) continue;
            const std::uint32_t ord0 = static_cast<std::uint32_t>(base_hdr.layer_first_ordinal[l]);
            const std::uint32_t E    = base_hdr.experts_per_head;
            for (std::uint32_t h = 0u; h < base_hdr.num_heads_per_layer; ++h) {
                if (need_scratch > base_hdr.raw_head_bytes) {
                    std::memset(stage_ptr + base_hdr.raw_head_bytes, 0, need_scratch - static_cast<std::size_t>(base_hdr.raw_head_bytes));
                }
                if (!readers[l].read_expert_span_raw(h * E, E, stage_ptr, need_scratch)) {
                    hdr_ = Magi2MoeStripeHeader{};
                    cleanup_tmp();
                    return false;
                }
                if (!dispatch_io_op(true, tmp_fds, stage_ptr, ord0 + h, 0u, need_scratch)) {
                    hdr_ = Magi2MoeStripeHeader{};
                    cleanup_tmp();
                    return false;
                }
                total_written += need_scratch;
            }
            ++layers_done;
            if (progress_layers) progress_layers->store(layers_done, std::memory_order_relaxed);
        }
        hdr_ = Magi2MoeStripeHeader{};

        for (std::uint32_t s = 0u; s < kStripes; ++s) {
            if (::fsync(tmp_fds[s]) != 0 || ::close(tmp_fds[s]) != 0) {
                tmp_fds[s] = -1;
                cleanup_tmp();
                return false;
            }
            tmp_fds[s] = -1;
        }
        for (std::uint32_t s = 0u; s < kStripes; ++s) {
            char tname[80], fname[64];
            std::snprintf(tname, sizeof(tname), "/moe_stripe_%u.mg2s.tmp", s);
            std::snprintf(fname, sizeof(fname), "/moe_stripe_%u.mg2s", s);
            const std::string tpath = std::string(dir_path) + tname;
            const std::string fpath = std::string(dir_path) + fname;
            (void)::unlink(fpath.c_str());
            if (::rename(tpath.c_str(), fpath.c_str()) != 0) {
                cleanup_tmp();
                return false;
            }
        }
        const double dt_s = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        if (out_write_mib_s) *out_write_mib_s = (static_cast<double>(total_written) / (1024.0 * 1024.0)) / dt_s;
        return open(dir_path);
    }

    // Measure live cold 8-way O_DIRECT read throughput across up to max_heads distinct heads (e.g. 8 heads = 2.73 GiB)
    double benchmark_read_mib_s(std::uint32_t max_heads, void * dst, std::size_t dst_cap) noexcept {
        if (!is_open_ || !dst || dst_cap < required_head_buffer_bytes() || max_heads == 0u) return 0.0;
        const auto t0 = std::chrono::steady_clock::now();
        std::uint32_t sampled = 0u;
        std::uint64_t bytes = 0u;
        // Stride across distinct layers so reads never hit SSD controller DRAM lookahead on the same LBA!
        for (std::uint32_t l = 0u; l < hdr_.num_layers_total && sampled < max_heads; ++l) {
            if (!has_layer(l)) continue;
            const std::uint32_t h = sampled % hdr_.num_heads_per_layer;
            if (!read_head_span(l, h, 0u, hdr_.experts_per_head, dst, dst_cap)) return 0.0;
            bytes += static_cast<std::uint64_t>(required_head_buffer_bytes());
            ++sampled;
        }
        if (sampled == 0u) return 0.0;
        const double dt_s = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        return (static_cast<double>(bytes) / (1024.0 * 1024.0)) / dt_s;
    }

private:
    struct WorkerArg {
        StripedMoeStore * self    = nullptr;
        std::uint32_t     lane_id = 0u;
    };

    bool ensure_workers_started() noexcept {
        if (workers_started_) return true;
        stop_ = false;
        gen_  = 0u;
        pthread_attr_t attr;
        if (::pthread_attr_init(&attr) != 0) return false;
        (void)::pthread_attr_setstacksize(&attr, 8u << 20);
        std::uint32_t created = 0u;
        for (; created < kHelpers; ++created) {
            wargs_[created].self    = this;
            wargs_[created].lane_id = created + 1u;
            if (::pthread_create(&tids_[created], &attr, &StripedMoeStore::worker_entry, &wargs_[created]) != 0) {
                break;
            }
        }
        (void)::pthread_attr_destroy(&attr);
        if (created < kHelpers) {
            {
                std::lock_guard<std::mutex> lk(mtx_);
                stop_ = true;
            }
            cv_go_.notify_all();
            for (std::uint32_t i = 0u; i < created; ++i) (void)::pthread_join(tids_[i], nullptr);
            return false;
        }
        workers_started_ = true;
        return true;
    }

    void stop_workers() noexcept {
        if (!workers_started_) return;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
        }
        cv_go_.notify_all();
        for (std::uint32_t i = 0u; i < kHelpers; ++i) {
            (void)::pthread_join(tids_[i], nullptr);
        }
        workers_started_ = false;
    }

    static void * worker_entry(void * arg) noexcept {
        auto * a = static_cast<WorkerArg *>(arg);
        a->self->worker_loop(a->lane_id);
        return nullptr;
    }

    bool exec_lane(std::uint32_t s) noexcept {
        const std::uint64_t sl_b  = hdr_.slice_bytes;
        const std::uint64_t s_beg = static_cast<std::uint64_t>(s) * sl_b;
        const std::uint64_t s_end = s_beg + sl_b;
        if (s_end <= op_b0_ || s_beg >= op_b1_) return true; // stripe outside requested expert window
        const int fd = op_fds_[s];
        if (fd < 0) return false;
        const std::uint64_t foff = hdr_.data_base_offset + static_cast<std::uint64_t>(op_ord_) * sl_b;
        std::uint8_t * ptr = op_buf_ + static_cast<std::size_t>(s_beg);
        return op_is_write_ ? pwrite_chunked_16m(fd, ptr, static_cast<std::size_t>(sl_b), foff)
                            : pread_chunked_16m(fd, ptr, static_cast<std::size_t>(sl_b), foff);
    }

    bool dispatch_io_op(
        bool           is_write,
        const int *    fds,
        std::uint8_t * buf,
        std::uint32_t  ord,
        std::uint64_t  b0,
        std::uint64_t  b1
    ) noexcept {
        if (!ensure_workers_started()) return false;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            op_is_write_ = is_write;
            op_fds_      = fds;
            op_buf_      = buf;
            op_ord_      = ord;
            op_b0_       = b0;
            op_b1_       = b1;
            op_ok_.store(true, std::memory_order_relaxed);
            pending_ = kHelpers;
            ++gen_;
        }
        cv_go_.notify_all();
        if (!exec_lane(0u)) op_ok_.store(false, std::memory_order_relaxed);
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_done_.wait(lk, [&]() { return pending_ == 0u; });
        }
        return op_ok_.load(std::memory_order_relaxed);
    }

    void worker_loop(std::uint32_t lane) noexcept {
        std::uint64_t seen = 0u;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_go_.wait(lk, [&]() { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
            }
            if (op_ok_.load(std::memory_order_relaxed)) {
                if (!exec_lane(lane)) op_ok_.store(false, std::memory_order_relaxed);
            }
            {
                std::lock_guard<std::mutex> lk(mtx_);
                if (--pending_ == 0u) cv_done_.notify_one();
            }
        }
    }

    int                     fds_[kStripes]{};
    bool                    is_open_          = false;
    std::uint32_t           o_direct_stripes_ = 0u;
    Magi2MoeStripeHeader    hdr_{};
    AlignedBuffer           bounce_buf_{};
    std::mutex              call_mtx_;
    std::mutex              mtx_;
    std::condition_variable cv_go_;
    std::condition_variable cv_done_;
    pthread_t               tids_[kHelpers]{};
    WorkerArg               wargs_[kHelpers]{};
    bool                    workers_started_ = false;
    bool                    stop_            = false;
    std::uint64_t           gen_             = 0u;
    std::uint32_t           pending_         = 0u;
    bool                    op_is_write_     = false;
    const int *             op_fds_          = nullptr;
    std::uint8_t *          op_buf_          = nullptr;
    std::uint32_t           op_ord_          = 0u;
    std::uint64_t           op_b0_           = 0u;
    std::uint64_t           op_b1_           = 0u;
    std::atomic<bool>       op_ok_{true};
};

// Persistent 8 MiB-stack Streaming FIFO Async MoE Prefetch Coordinator (per-head sequence completion; SSD never idles!)
class AsyncMoePrefetcher {
public:
    static constexpr std::uint32_t kMaxReqs  = 3u;
    static constexpr std::uint32_t kQueueCap = 8u;

    struct SpanReq {
        StripedMoeStore *             stripe_store = nullptr;
        const DirectMoeBundleReader * reader       = nullptr;
        std::uint32_t                 layer_idx    = 0u;
        std::uint32_t                 head_idx     = 0u;
        std::uint32_t                 first_expert = 0u; // relative [0..E) when stripe_store != null, else absolute [0..H*E)
        std::uint32_t                 count        = 0u;
        void *                        dst          = nullptr;
        std::size_t                   dst_cap      = 0u;
        std::size_t *                 out_lead_off = nullptr;
        bool *                        mark_cached  = nullptr;
    };

    AsyncMoePrefetcher() noexcept = default;
    ~AsyncMoePrefetcher() noexcept { stop(); }

    AsyncMoePrefetcher(const AsyncMoePrefetcher &) = delete;
    AsyncMoePrefetcher & operator=(const AsyncMoePrefetcher &) = delete;

    bool ensure_started() noexcept {
        if (started_) return true;
        stop_     = false;
        head_seq_ = 0u;
        tail_seq_ = 0u;
        done_seq_ = 0u;
        err_      = false;
        pthread_attr_t attr;
        if (::pthread_attr_init(&attr) != 0) return false;
        (void)::pthread_attr_setstacksize(&attr, 8u << 20);
        const int rc = ::pthread_create(&tid_, &attr, &AsyncMoePrefetcher::worker_entry, this);
        (void)::pthread_attr_destroy(&attr);
        if (rc != 0) return false;
        started_ = true;
        return true;
    }

    void stop() noexcept {
        if (!started_) return;
        (void)wait();
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
        }
        cv_go_.notify_all();
        (void)::pthread_join(tid_, nullptr);
        started_ = false;
    }

    bool enqueue(const SpanReq & req, std::uint64_t * out_seq = nullptr) noexcept {
        if (!((req.stripe_store || req.reader) && req.count > 0u)) {
            if (out_seq) *out_seq = 0u;
            return true; // cache hit!
        }
        if (!ensure_started()) return false;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_done_.wait(lk, [&]() { return (tail_seq_ - head_seq_) < kQueueCap; });
            q_[tail_seq_ % kQueueCap] = req;
            const std::uint64_t seq = ++tail_seq_;
            if (out_seq) *out_seq = seq;
        }
        cv_go_.notify_one();
        return true;
    }

    bool wait_seq(std::uint64_t seq) noexcept {
        if (seq == 0u || !started_) return true;
        std::unique_lock<std::mutex> lk(mtx_);
        cv_done_.wait(lk, [&]() { return done_seq_ >= seq; });
        const bool ok = !err_;
        if (done_seq_ == tail_seq_) err_ = false;
        return ok;
    }

    bool begin_batch(const SpanReq * reqs, std::uint32_t n_reqs) noexcept {
        if (n_reqs > kMaxReqs) return false;
        for (std::uint32_t i = 0u; i < n_reqs; ++i) {
            if ((reqs[i].stripe_store || reqs[i].reader) && reqs[i].count > 0u) {
                if (!enqueue(reqs[i], nullptr)) return false;
            }
        }
        return true;
    }

    bool begin(const SpanReq & r0, const SpanReq * r1 = nullptr) noexcept {
        SpanReq arr[2] = {r0, r1 ? *r1 : SpanReq{}};
        return begin_batch(arr, r1 ? 2u : 1u);
    }

    bool is_in_flight() noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return done_seq_ < tail_seq_;
    }

    bool wait() noexcept {
        if (!started_) return true;
        std::unique_lock<std::mutex> lk(mtx_);
        const std::uint64_t target = tail_seq_;
        if (done_seq_ < target) {
            cv_done_.wait(lk, [&]() { return done_seq_ >= target; });
        }
        const bool ok = !err_;
        if (done_seq_ == tail_seq_) err_ = false;
        return ok;
    }

private:
    static void * worker_entry(void * arg) noexcept {
        static_cast<AsyncMoePrefetcher *>(arg)->worker_loop();
        return nullptr;
    }

    void worker_loop() noexcept {
        for (;;) {
            SpanReq       sr{};
            std::uint64_t my_seq = 0u;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_go_.wait(lk, [&]() { return stop_ || head_seq_ < tail_seq_; });
                if (stop_ && head_seq_ == tail_seq_) return;
                sr     = q_[head_seq_ % kQueueCap];
                my_seq = ++head_seq_;
            }
            cv_done_.notify_all();

            bool one_ok = true;
            if (sr.count > 0u) {
                one_ok = false;
                if (sr.stripe_store && sr.stripe_store->is_open()) {
                    if (sr.out_lead_off) *sr.out_lead_off = 0u;
                    one_ok = sr.stripe_store->read_head_span(
                        sr.layer_idx, sr.head_idx, sr.first_expert, sr.count, sr.dst, sr.dst_cap);
                } else if (sr.reader) {
                    if (sr.out_lead_off) {
                        one_ok = sr.reader->read_expert_span_aligned16k(
                            sr.first_expert, sr.count, sr.dst, sr.dst_cap, sr.out_lead_off);
                    } else {
                        one_ok = sr.reader->read_expert_span_raw(sr.first_expert, sr.count, sr.dst, sr.dst_cap);
                    }
                }
                if (one_ok && sr.mark_cached) *sr.mark_cached = true;
            }
            {
                std::lock_guard<std::mutex> lk(mtx_);
                if (!one_ok) err_ = true;
                done_seq_ = my_seq;
            }
            cv_done_.notify_all();
        }
    }

    std::mutex              mtx_;
    std::condition_variable cv_go_;
    std::condition_variable cv_done_;
    pthread_t               tid_{};
    bool                    started_  = false;
    bool                    stop_     = false;
    bool                    err_      = false;
    std::uint64_t           head_seq_ = 0u;
    std::uint64_t           tail_seq_ = 0u;
    std::uint64_t           done_seq_ = 0u;
    SpanReq                 q_[kQueueCap]{};
};

// Persistent 4-Way (3 helper pthreads + caller, 8 MiB stack each) CPU Parallel-For Team (zero per-layer pthread_create!)
class CpuParallelTeam {
public:
    static constexpr std::uint32_t kHelpers = 3u;
    static constexpr std::uint32_t kWorkers = 4u;
    using TaskFn = void (*)(void * ctx, std::uint32_t worker_id, std::uint32_t begin_idx, std::uint32_t end_idx) noexcept;

    CpuParallelTeam() noexcept = default;
    ~CpuParallelTeam() noexcept { stop(); }

    CpuParallelTeam(const CpuParallelTeam &) = delete;
    CpuParallelTeam & operator=(const CpuParallelTeam &) = delete;

    bool ensure_started() noexcept {
        if (started_) return true;
        stop_ = false;
        gen_  = 0u;
        pthread_attr_t attr;
        if (::pthread_attr_init(&attr) != 0) return false;
        (void)::pthread_attr_setstacksize(&attr, 8u << 20);
        std::uint32_t created = 0u;
        for (; created < kHelpers; ++created) {
            args_[created].self      = this;
            args_[created].worker_id = created + 1u;
            if (::pthread_create(&tids_[created], &attr, &CpuParallelTeam::helper_entry, &args_[created]) != 0) {
                break;
            }
        }
        (void)::pthread_attr_destroy(&attr);
        if (created < kHelpers) {
            {
                std::lock_guard<std::mutex> lk(mtx_);
                stop_ = true;
            }
            cv_go_.notify_all();
            for (std::uint32_t i = 0u; i < created; ++i) (void)::pthread_join(tids_[i], nullptr);
            return false;
        }
        started_ = true;
        return true;
    }

    void stop() noexcept {
        if (!started_) return;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
        }
        cv_go_.notify_all();
        for (std::uint32_t i = 0u; i < kHelpers; ++i) {
            (void)::pthread_join(tids_[i], nullptr);
        }
        started_ = false;
    }

    template <typename Fn>
    void parallel_for(std::uint32_t count, Fn && fn) noexcept {
        if (count == 0u) return;
        using DecayFn = typename std::remove_reference<Fn>::type;
        auto thunk = +[](void * c, std::uint32_t wid, std::uint32_t b0, std::uint32_t b1) noexcept {
            if (b0 < b1) (*static_cast<DecayFn *>(c))(wid, b0, b1);
        };
        if (count < 2u) {
            fn(0u, 0u, count);
            return;
        }
        std::lock_guard<std::mutex> serial_lk(call_mtx_);
        if (!ensure_started()) {
            fn(0u, 0u, count);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            fn_      = thunk;
            fn_ctx_  = &fn;
            count_   = count;
            pending_ = kHelpers;
            ++gen_;
        }
        cv_go_.notify_all();
        const std::uint32_t b0 = 0u;
        const std::uint32_t b1 = count / kWorkers;
        if (b0 < b1) fn(0u, b0, b1);
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_done_.wait(lk, [&]() { return pending_ == 0u; });
        }
    }

private:
    struct HelperArg {
        CpuParallelTeam * self      = nullptr;
        std::uint32_t     worker_id = 0u;
    };

    static void * helper_entry(void * arg) noexcept {
        auto * a = static_cast<HelperArg *>(arg);
        a->self->helper_loop(a->worker_id);
        return nullptr;
    }

    void helper_loop(std::uint32_t wid) noexcept {
        std::uint64_t seen = 0u;
        for (;;) {
            TaskFn        local_fn  = nullptr;
            void *        local_ctx = nullptr;
            std::uint32_t local_cnt = 0u;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_go_.wait(lk, [&]() { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen      = gen_;
                local_fn  = fn_;
                local_ctx = fn_ctx_;
                local_cnt = count_;
            }
            const std::uint32_t b0 = (local_cnt * wid) / kWorkers;
            const std::uint32_t b1 = (local_cnt * (wid + 1u)) / kWorkers;
            if (local_fn && b0 < b1) local_fn(local_ctx, wid, b0, b1);
            {
                std::lock_guard<std::mutex> lk(mtx_);
                if (--pending_ == 0u) cv_done_.notify_one();
            }
        }
    }

    std::mutex              call_mtx_;
    std::mutex              mtx_;
    std::condition_variable cv_go_;
    std::condition_variable cv_done_;
    pthread_t               tids_[kHelpers]{};
    HelperArg               args_[kHelpers]{};
    bool                    started_ = false;
    bool                    stop_    = false;
    std::uint64_t           gen_     = 0u;
    std::uint32_t           pending_ = 0u;
    TaskFn                  fn_      = nullptr;
    void *                  fn_ctx_  = nullptr;
    std::uint32_t           count_   = 0u;
};

inline CpuParallelTeam & global_cpu_parallel_team() noexcept {
    static CpuParallelTeam team;
    return team;
}

} // namespace magi2
