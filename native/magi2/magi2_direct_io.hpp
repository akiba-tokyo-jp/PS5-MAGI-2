// SPDX-License-Identifier: MIT
// 4096-Byte Page-Aligned O_DIRECT NVMe MoE Streamer & PS5 Memory Floor Guard
// for PS5-MAGI-2 (Title PPSA99196). No file-backed model mmap is ever used.
#pragma once

#include "magi2_format.h"

#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <pthread.h>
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

// Persistent 6-Way (5 helper pthreads + caller, 8 MiB stack each) 4 MiB O_DIRECT NVMe Reader Pool
class DirectPreadTeam {
public:
    static constexpr std::size_t kHelpers    = 5u;
    static constexpr std::size_t kChunkBytes = 4ull << 20; // 4 MiB = 1024 x 4096 B O_DIRECT pages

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
        if (nbytes < (16ull << 20) || (nbytes % MAGI2_O_DIRECT_ALIGN) != 0u || (offset % MAGI2_O_DIRECT_ALIGN) != 0u) {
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

// Persistent 8 MiB-stack Async MoE Prefetch Coordinator (zero per-head pthread_create overhead; supports 1 or 2 spans)
class AsyncMoePrefetcher {
public:
    struct SpanReq {
        const DirectMoeBundleReader * reader       = nullptr;
        std::uint32_t                 first_expert = 0u;
        std::uint32_t                 count        = 0u;
        void *                        dst          = nullptr;
        std::size_t                   dst_cap      = 0u;
        bool *                        mark_cached  = nullptr;
    };

    AsyncMoePrefetcher() noexcept = default;
    ~AsyncMoePrefetcher() noexcept { stop(); }

    AsyncMoePrefetcher(const AsyncMoePrefetcher &) = delete;
    AsyncMoePrefetcher & operator=(const AsyncMoePrefetcher &) = delete;

    bool ensure_started() noexcept {
        if (started_) return true;
        stop_      = false;
        in_flight_ = false;
        gen_       = 0u;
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
        cv_go_.notify_one();
        (void)::pthread_join(tid_, nullptr);
        started_ = false;
    }

    bool begin(const SpanReq & r0, const SpanReq * r1 = nullptr) noexcept {
        if (!ensure_started()) return false;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (in_flight_) return false;
            reqs_[0]   = r0;
            num_reqs_  = 1u;
            if (r1 && r1->reader && r1->count > 0u) {
                reqs_[1]  = *r1;
                num_reqs_ = 2u;
            }
            ok_        = true;
            done_      = false;
            in_flight_ = true;
            ++gen_;
        }
        cv_go_.notify_one();
        return true;
    }

    bool is_in_flight() const noexcept { return in_flight_; }

    bool wait() noexcept {
        if (!started_ || !in_flight_) return true;
        std::unique_lock<std::mutex> lk(mtx_);
        cv_done_.wait(lk, [&]() { return done_; });
        in_flight_ = false;
        return ok_;
    }

private:
    static void * worker_entry(void * arg) noexcept {
        static_cast<AsyncMoePrefetcher *>(arg)->worker_loop();
        return nullptr;
    }

    void worker_loop() noexcept {
        std::uint64_t seen = 0u;
        for (;;) {
            SpanReq local_reqs[2]{};
            std::uint32_t n = 0u;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_go_.wait(lk, [&]() { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
                n = num_reqs_;
                for (std::uint32_t i = 0u; i < n; ++i) local_reqs[i] = reqs_[i];
            }
            bool all_ok = true;
            for (std::uint32_t i = 0u; i < n; ++i) {
                const SpanReq & sr = local_reqs[i];
                if (!sr.reader || sr.count == 0u) continue;
                if (!sr.reader->read_expert_span_raw(sr.first_expert, sr.count, sr.dst, sr.dst_cap)) {
                    all_ok = false;
                    break;
                }
                if (sr.mark_cached) *sr.mark_cached = true;
            }
            {
                std::lock_guard<std::mutex> lk(mtx_);
                ok_   = all_ok;
                done_ = true;
            }
            cv_done_.notify_one();
        }
    }

    std::mutex              mtx_;
    std::condition_variable cv_go_;
    std::condition_variable cv_done_;
    pthread_t               tid_{};
    bool                    started_   = false;
    bool                    stop_      = false;
    bool                    in_flight_ = false;
    bool                    done_      = false;
    bool                    ok_        = true;
    std::uint64_t           gen_       = 0u;
    SpanReq                 reqs_[2]{};
    std::uint32_t           num_reqs_  = 0u;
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
