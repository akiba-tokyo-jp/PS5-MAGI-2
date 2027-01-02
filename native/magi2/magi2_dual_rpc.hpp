// SPDX-License-Identifier: MIT
// Persistent TCP_NODELAY Dual-PS5 Binary RPC (:8091) & Quantized 4-Stream Residual Wire Codec
// for PS5-MAGI-2 (Title PPSA99196). Supports Q4_0 (-85.9% bandwidth), Q8_0 (-73.4%), and F32.
#pragma once

#include "magi2_engine.hpp"
#include "magi2_format.h"
#include "magi2_quants.h"

#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <new>
#include <poll.h>
#include <pthread.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace magi2 {

inline bool socket_write_all(int fd, const void * buf, std::size_t len) noexcept {
    const auto * p = static_cast<const std::uint8_t *>(buf);
    int flags = 0;
#ifdef MSG_NOSIGNAL
    flags |= MSG_NOSIGNAL;
#endif
    static constexpr std::size_t kMaxSendStep = 524288u; // 512 KiB BSD/Orbis-safe syscall slice
    std::size_t sent = 0;
    while (sent < len) {
        const std::size_t chunk = (len - sent > kMaxSendStep) ? kMaxSendStep : (len - sent);
        const ssize_t n = ::send(fd, p + sent, chunk, flags);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<std::size_t>(n);
    }
    return true;
}

inline bool socket_read_all(int fd, void * buf, std::size_t len) noexcept {
    auto * p = static_cast<std::uint8_t *>(buf);
    static constexpr std::size_t kMaxRecvStep = 524288u; // 512 KiB BSD/Orbis-safe syscall slice
    std::size_t got = 0;
    while (got < len) {
        const std::size_t chunk = (len - got > kMaxRecvStep) ? kMaxRecvStep : (len - got);
        const ssize_t n = ::recv(fd, p + got, chunk, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        got += static_cast<std::size_t>(n);
    }
    return true;
}

inline void enable_tcp_nodelay(int fd) noexcept {
    int one = 1;
#ifdef SO_NOSIGPIPE
    (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    // FreeBSD/Orbis OS rejects SO_SNDBUF/SO_RCVBUF > kern.ipc.maxsockbuf with ENOBUFS instead of clamping; cascade down
    const int kBufSizes[5] = {4 << 20, 2 << 20, 1 << 20, 512 << 10, 256 << 10};
    for (int sz : kBufSizes) {
        if (::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sz, sizeof(sz)) == 0) break;
    }
    for (int sz : kBufSizes) {
        if (::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &sz, sizeof(sz)) == 0) break;
    }
}

// Persistent 8 MiB-stack Dual-Thread (TX + RX) Full-Duplex Streaming & Async Overlap Exchanger for TP=2.
// Uses only standard blocking send/recv (100% PS5 Orbis OS BigApp sandbox compliant, 0 thread spawns per step)
// while saturating both directions of 1GbE simultaneously AND overlapping LAN transfers with GPU Vulkan compute!
class TpFullDuplexExchanger {
public:
    TpFullDuplexExchanger() noexcept = default;
    ~TpFullDuplexExchanger() noexcept { stop(); }

    TpFullDuplexExchanger(const TpFullDuplexExchanger &) = delete;
    TpFullDuplexExchanger & operator=(const TpFullDuplexExchanger &) = delete;

    bool start(int tx_fd, int rx_fd = -1) noexcept {
        if (tx_fd < 0) return false;
        const int eff_rx = (rx_fd >= 0) ? rx_fd : tx_fd;
        if (tx_started_ && rx_started_ && !stop_ && !tx_aborted_ && tx_fd_ == tx_fd && rx_fd_ == eff_rx) {
            (void)wait_async();
            return true;
        }
        stop();
        tx_fd_        = tx_fd;
        rx_fd_        = eff_rx;
        stop_         = false;
        in_flight_    = false;
        tx_aborted_   = false;
        gen_          = 0u;
        tx_seen_gen_  = 0u;
        rx_seen_gen_  = 0u;
        tx_ready_     = 0u;
        rx_got_       = 0u;
        rx_milestone_ = 0u;
        tx_done_      = true;
        rx_done_      = true;
        tx_ok_        = true;
        rx_ok_        = true;

        pthread_attr_t attr;
        if (::pthread_attr_init(&attr) != 0) return false;
        (void)::pthread_attr_setstacksize(&attr, 8u << 20);
        const int rc_tx = ::pthread_create(&tx_tid_, &attr, &TpFullDuplexExchanger::tx_entry, this);
        if (rc_tx != 0) {
            (void)::pthread_attr_destroy(&attr);
            return false;
        }
        tx_started_ = true;
        const int rc_rx = ::pthread_create(&rx_tid_, &attr, &TpFullDuplexExchanger::rx_entry, this);
        (void)::pthread_attr_destroy(&attr);
        if (rc_rx != 0) {
            stop();
            return false;
        }
        rx_started_ = true;
        return true;
    }

    void stop() noexcept {
        if (!tx_started_ && !rx_started_) {
            tx_fd_ = -1;
            rx_fd_ = -1;
            return;
        }
        (void)wait_async();
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
        }
        cv_work_.notify_all();
        if (tx_started_) {
            (void)::pthread_join(tx_tid_, nullptr);
            tx_started_ = false;
        }
        if (rx_started_) {
            (void)::pthread_join(rx_tid_, nullptr);
            rx_started_ = false;
        }
        tx_fd_ = -1;
        rx_fd_ = -1;
    }

    bool begin_async_staged(
        const void * tx_buf,
        std::size_t  tx_ready_init,
        std::size_t  tx_total,
        void *       rx_buf,
        std::size_t  rx_total,
        std::size_t  rx_milestone = 0u
    ) noexcept {
        if (tx_total == 0u && rx_total == 0u) return true;
        if (!tx_started_ || !rx_started_ || tx_fd_ < 0 || rx_fd_ < 0) return false;
        if ((tx_total > 0u && !tx_buf) || (rx_total > 0u && !rx_buf)) return false;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            if (in_flight_) return false;
            tx_buf_       = tx_buf;
            rx_buf_       = rx_buf;
            tx_bytes_     = tx_total;
            tx_ready_     = (tx_ready_init <= tx_total) ? tx_ready_init : tx_total;
            tx_aborted_   = false;
            rx_bytes_     = rx_total;
            rx_got_       = 0u;
            rx_milestone_ = (rx_milestone > 0u && rx_milestone <= rx_total) ? rx_milestone : rx_total;
            tx_done_      = false;
            rx_done_      = false;
            tx_ok_        = false;
            rx_ok_        = false;
            in_flight_    = true;
            ++gen_;
        }
        cv_work_.notify_all();
        return true;
    }

    bool begin_async_asym(const void * tx_buf, std::size_t tx_bytes, void * rx_buf, std::size_t rx_bytes) noexcept {
        return begin_async_staged(tx_buf, tx_bytes, tx_bytes, rx_buf, rx_bytes, rx_bytes);
    }

    void commit_tx(std::size_t new_ready) noexcept {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (!in_flight_) return;
            if (new_ready > tx_bytes_) new_ready = tx_bytes_;
            if (new_ready <= tx_ready_) return;
            tx_ready_ = new_ready;
        }
        cv_work_.notify_all();
    }

    void abort_staged() noexcept {
        bool need_wait = false;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (in_flight_) {
                tx_aborted_ = true;
                if (tx_fd_ >= 0) (void)::shutdown(tx_fd_, SHUT_RDWR);
                if (rx_fd_ >= 0 && rx_fd_ != tx_fd_) (void)::shutdown(rx_fd_, SHUT_RDWR);
                need_wait = true;
            }
        }
        cv_work_.notify_all();
        if (need_wait) (void)wait_async();
    }

    bool wait_rx_milestone() noexcept {
        std::unique_lock<std::mutex> lk(mtx_);
        if (!in_flight_) return true;
        cv_done_.wait(lk, [&]() { return rx_done_ || rx_got_ >= rx_milestone_; });
        return (rx_got_ >= rx_milestone_) || rx_ok_;
    }

    bool wait_rx_bytes(std::size_t target) noexcept {
        std::unique_lock<std::mutex> lk(mtx_);
        if (!in_flight_ || target == 0u) return true;
        if (target > rx_bytes_) target = rx_bytes_;
        if (rx_got_ < target && !rx_done_) {
            if (target > rx_milestone_ || rx_got_ >= rx_milestone_) {
                rx_milestone_ = target;
            }
            cv_done_.wait(lk, [&]() { return rx_done_ || rx_got_ >= target; });
        }
        return (rx_got_ >= target) || rx_ok_;
    }

    bool begin_async(const void * tx_buf, void * rx_buf, std::size_t nbytes) noexcept {
        return begin_async_asym(tx_buf, nbytes, rx_buf, nbytes);
    }

    bool wait_async() noexcept {
        std::unique_lock<std::mutex> lk(mtx_);
        if (!in_flight_) return true;
        cv_done_.wait(lk, [&]() { return tx_done_ && rx_done_; });
        in_flight_ = false;
        return tx_ok_ && rx_ok_;
    }

    bool exchange_sync(const void * tx_buf, void * rx_buf, std::size_t nbytes) noexcept {
        if (nbytes == 0u) return true;
        return begin_async(tx_buf, rx_buf, nbytes) && wait_async();
    }

    TpCommChannel make_channel(int wire_dtype) noexcept {
        TpCommChannel ch{};
        ch.exchange           = &TpFullDuplexExchanger::cb_exchange;
        ch.begin_async        = &TpFullDuplexExchanger::cb_begin_async;
        ch.begin_async_asym   = &TpFullDuplexExchanger::cb_begin_async_asym;
        ch.begin_async_staged = &TpFullDuplexExchanger::cb_begin_async_staged;
        ch.commit_tx          = &TpFullDuplexExchanger::cb_commit_tx;
        ch.abort_staged       = &TpFullDuplexExchanger::cb_abort_staged;
        ch.wait_rx_milestone  = &TpFullDuplexExchanger::cb_wait_rx_milestone;
        ch.wait_rx_bytes      = &TpFullDuplexExchanger::cb_wait_rx_bytes;
        ch.wait_async         = &TpFullDuplexExchanger::cb_wait_async;
        ch.user               = this;
        ch.wire_dtype         = wire_dtype;
        return ch;
    }

private:
    static void * tx_entry(void * arg) noexcept {
        static_cast<TpFullDuplexExchanger *>(arg)->tx_loop();
        return nullptr;
    }
    static void * rx_entry(void * arg) noexcept {
        static_cast<TpFullDuplexExchanger *>(arg)->rx_loop();
        return nullptr;
    }

    void tx_loop() noexcept {
        while (true) {
            const std::uint8_t * ptr = nullptr;
            std::size_t          total = 0u;
            std::uint64_t        my_gen = 0u;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_work_.wait(lk, [&]() { return stop_ || tx_seen_gen_ != gen_; });
                if (stop_ && tx_seen_gen_ == gen_) break;
                my_gen = gen_;
                ptr    = static_cast<const std::uint8_t *>(tx_buf_);
                total  = tx_bytes_;
            }
            bool ok = true;
            std::size_t sent = 0u;
            while (sent < total) {
                std::size_t avail = 0u;
                {
                    std::unique_lock<std::mutex> lk(mtx_);
                    cv_work_.wait(lk, [&]() {
                        return stop_ || tx_aborted_ || gen_ != my_gen || tx_ready_ > sent;
                    });
                    if (stop_ || tx_aborted_ || gen_ != my_gen) {
                        ok = false;
                        break;
                    }
                    avail = tx_ready_ - sent;
                }
                if (!socket_write_all(tx_fd_, ptr + sent, avail)) {
                    ok = false;
                    break;
                }
                sent += avail;
            }
            {
                std::lock_guard<std::mutex> lk(mtx_);
                tx_seen_gen_ = my_gen;
                tx_ok_       = ok;
                tx_done_     = true;
                if (rx_done_) cv_done_.notify_all();
            }
        }
    }

    void rx_loop() noexcept {
        while (true) {
            std::uint8_t * ptr = nullptr;
            std::size_t    total = 0u;
            std::size_t    mile = 0u;
            std::uint64_t  my_gen = 0u;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_work_.wait(lk, [&]() { return stop_ || rx_seen_gen_ != gen_; });
                if (stop_ && rx_seen_gen_ == gen_) break;
                my_gen = gen_;
                ptr    = static_cast<std::uint8_t *>(rx_buf_);
                total  = rx_bytes_;
                mile   = rx_milestone_;
            }
            bool ok = true;
            std::size_t got = 0u;
            static constexpr std::size_t kMaxRecvStep = 131072u;
            while (got < total) {
                std::size_t want = (total - got > kMaxRecvStep) ? kMaxRecvStep : (total - got);
                if (got < mile && (mile - got) < want) {
                    want = mile - got;
                }
                const ssize_t n = ::recv(rx_fd_, ptr + got, want, 0);
                if (n < 0) {
                    if (errno == EINTR) continue;
                    ok = false;
                    break;
                }
                if (n == 0) {
                    ok = false;
                    break;
                }
                got += static_cast<std::size_t>(n);
                bool wake = false;
                if (got < total) {
                    std::lock_guard<std::mutex> lk(mtx_);
                    rx_got_ = got;
                    mile    = rx_milestone_;
                    wake    = (got >= mile);
                }
                if (wake) {
                    cv_done_.notify_all();
                }
            }
            {
                std::lock_guard<std::mutex> lk(mtx_);
                rx_got_      = got;
                rx_seen_gen_ = my_gen;
                rx_ok_       = ok;
                rx_done_     = true;
            }
            cv_done_.notify_all();
        }
    }

    static bool cb_exchange(void * u, const void * tx, void * rx, std::size_t n) noexcept {
        return static_cast<TpFullDuplexExchanger *>(u)->exchange_sync(tx, rx, n);
    }
    static bool cb_begin_async(void * u, const void * tx, void * rx, std::size_t n) noexcept {
        return static_cast<TpFullDuplexExchanger *>(u)->begin_async(tx, rx, n);
    }
    static bool cb_begin_async_asym(void * u, const void * tx, std::size_t tx_b, void * rx, std::size_t rx_b) noexcept {
        return static_cast<TpFullDuplexExchanger *>(u)->begin_async_asym(tx, tx_b, rx, rx_b);
    }
    static bool cb_begin_async_staged(
        void * u, const void * tx, std::size_t tx_r0, std::size_t tx_tot,
        void * rx, std::size_t rx_tot, std::size_t rx_mile
    ) noexcept {
        return static_cast<TpFullDuplexExchanger *>(u)->begin_async_staged(tx, tx_r0, tx_tot, rx, rx_tot, rx_mile);
    }
    static void cb_commit_tx(void * u, std::size_t ready) noexcept {
        static_cast<TpFullDuplexExchanger *>(u)->commit_tx(ready);
    }
    static void cb_abort_staged(void * u) noexcept {
        static_cast<TpFullDuplexExchanger *>(u)->abort_staged();
    }
    static bool cb_wait_rx_milestone(void * u) noexcept {
        return static_cast<TpFullDuplexExchanger *>(u)->wait_rx_milestone();
    }
    static bool cb_wait_rx_bytes(void * u, std::size_t target) noexcept {
        return static_cast<TpFullDuplexExchanger *>(u)->wait_rx_bytes(target);
    }
    static bool cb_wait_async(void * u) noexcept {
        return static_cast<TpFullDuplexExchanger *>(u)->wait_async();
    }

    int                     tx_fd_        = -1;
    int                     rx_fd_        = -1;
    pthread_t               tx_tid_{};
    pthread_t               rx_tid_{};
    bool                    tx_started_   = false;
    bool                    rx_started_   = false;
    std::mutex              mtx_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    bool                    stop_         = false;
    bool                    in_flight_    = false;
    bool                    tx_aborted_   = false;
    std::uint64_t           gen_          = 0u;
    std::uint64_t           tx_seen_gen_  = 0u;
    std::uint64_t           rx_seen_gen_  = 0u;
    const void *            tx_buf_       = nullptr;
    void *                  rx_buf_       = nullptr;
    std::size_t             tx_bytes_     = 0u;
    std::size_t             tx_ready_     = 0u;
    std::size_t             rx_bytes_     = 0u;
    std::size_t             rx_got_       = 0u;
    std::size_t             rx_milestone_ = 0u;
    bool                    tx_done_      = true;
    bool                    rx_done_      = true;
    bool                    tx_ok_        = true;
    bool                    rx_ok_        = true;
};

// Fallback stateless lockstep exchange (used only when TpFullDuplexExchanger is not active)
inline bool socket_exchange_fullduplex(int fd, const void * tx_buf, void * rx_buf, std::size_t nbytes) noexcept {
    if (nbytes == 0u) return true;
    if (fd < 0 || !tx_buf || !rx_buf) return false;
    static constexpr std::size_t kChunkBytes = 16384u;
    const auto * tx = static_cast<const std::uint8_t *>(tx_buf);
    auto *       rx = static_cast<std::uint8_t *>(rx_buf);
    std::size_t off = 0u;
    while (off < nbytes) {
        const std::size_t step = (nbytes - off > kChunkBytes) ? kChunkBytes : (nbytes - off);
        if (!socket_write_all(fd, tx + off, step)) return false;
        if (!socket_read_all(fd, rx + off, step)) return false;
        off += step;
    }
    return true;
}

inline bool fd_tp_exchange_cb(void * user, const void * tx_buf, void * rx_buf, std::size_t nbytes) noexcept {
    const int fd = *static_cast<const int *>(user);
    return socket_exchange_fullduplex(fd, tx_buf, rx_buf, nbytes);
}

inline float tp_shift_schedule(float t, float s) noexcept {
    return (s * t) / (1.0f + (s - 1.0f) * t);
}

inline std::size_t wire_row_bytes(int wire_dtype, std::uint32_t wide_hidden) noexcept {
    if (wire_dtype == MAGI2_DTYPE_Q4_0 && (wide_hidden % 32u) == 0u) {
        return static_cast<std::size_t>(wide_hidden / 32u) * sizeof(magi2_block_q4_0);
    }
    if ((wire_dtype == MAGI2_DTYPE_Q8_0 || wire_dtype == MAGI2_DTYPE_Q4_HYBRID) && (wide_hidden % 32u) == 0u) {
        return static_cast<std::size_t>(wide_hidden / 32u) * sizeof(magi2_block_q8_0);
    }
    return static_cast<std::size_t>(wide_hidden) * sizeof(float);
}

inline void encode_wire_rows_into(
    int            wire_dtype,
    const float *  src,
    std::uint32_t  num_rows,
    std::uint32_t  wide_hidden,
    std::uint8_t * dst
) noexcept {
    if (num_rows == 0u) return;
    const std::size_t row_b = wire_row_bytes(wire_dtype, wide_hidden);
    if (wire_dtype != MAGI2_DTYPE_Q4_0 && wire_dtype != MAGI2_DTYPE_Q8_0 && wire_dtype != MAGI2_DTYPE_Q4_HYBRID) {
        std::memcpy(dst, src, static_cast<std::size_t>(num_rows) * row_b);
        return;
    }
    if ((wide_hidden % 32u) != 0u) {
        std::memcpy(dst, src, static_cast<std::size_t>(num_rows) * row_b);
        return;
    }
    auto worker = [&](std::uint32_t r0, std::uint32_t r1) {
        for (std::uint32_t r = r0; r < r1; ++r) {
            const float * sr = src + static_cast<std::size_t>(r) * wide_hidden;
            std::uint8_t * dr = dst + static_cast<std::size_t>(r) * row_b;
            if (wire_dtype == MAGI2_DTYPE_Q4_0) {
                magi2_quantize_row_q4_0(sr, reinterpret_cast<magi2_block_q4_0 *>(dr), wide_hidden);
            } else {
                magi2_quantize_row_q8_0(sr, reinterpret_cast<magi2_block_q8_0 *>(dr), wide_hidden);
            }
        }
    };
    if (num_rows >= 16u && wide_hidden >= 1024u) {
        std::thread thrs[4];
        for (std::uint32_t t = 0; t < 4u; ++t) {
            thrs[t] = std::thread(worker, (num_rows * t) / 4u, (num_rows * (t + 1u)) / 4u);
        }
        for (std::uint32_t t = 0; t < 4u; ++t) thrs[t].join();
    } else {
        worker(0u, num_rows);
    }
}

inline void decode_wire_rows_into(
    int                  wire_dtype,
    const std::uint8_t * src,
    std::uint32_t        num_rows,
    std::uint32_t        wide_hidden,
    float *              dst
) noexcept {
    if (num_rows == 0u) return;
    const std::size_t row_b = wire_row_bytes(wire_dtype, wide_hidden);
    if ((wire_dtype != MAGI2_DTYPE_Q4_0 && wire_dtype != MAGI2_DTYPE_Q8_0 && wire_dtype != MAGI2_DTYPE_Q4_HYBRID) ||
        (wide_hidden % 32u) != 0u) {
        std::memcpy(dst, src, static_cast<std::size_t>(num_rows) * row_b);
        return;
    }
    auto worker = [&](std::uint32_t r0, std::uint32_t r1) {
        for (std::uint32_t r = r0; r < r1; ++r) {
            const std::uint8_t * sr = src + static_cast<std::size_t>(r) * row_b;
            float * dr = dst + static_cast<std::size_t>(r) * wide_hidden;
            if (wire_dtype == MAGI2_DTYPE_Q4_0) {
                magi2_dequantize_row_q4_0(reinterpret_cast<const magi2_block_q4_0 *>(sr), dr, wide_hidden);
            } else {
                magi2_dequantize_row_q8_0(reinterpret_cast<const magi2_block_q8_0 *>(sr), dr, wide_hidden);
            }
        }
    };
    if (num_rows >= 16u && wide_hidden >= 1024u) {
        std::thread thrs[4];
        for (std::uint32_t t = 0; t < 4u; ++t) {
            thrs[t] = std::thread(worker, (num_rows * t) / 4u, (num_rows * (t + 1u)) / 4u);
        }
        for (std::uint32_t t = 0; t < 4u; ++t) thrs[t].join();
    } else {
        worker(0u, num_rows);
    }
}

// Quantize [seq_total, wide_hidden] 4-stream residual for Head->Tail 1GbE LAN wire transfer
inline void encode_wire_residual(
    int                        wire_dtype,
    const float *              src,
    std::uint32_t              seq_total,
    std::uint32_t              wide_hidden,
    std::vector<std::uint8_t> & out_payload
) {
    const std::size_t row_b = wire_row_bytes(wire_dtype, wide_hidden);
    out_payload.resize(static_cast<std::size_t>(seq_total) * row_b);
    encode_wire_rows_into(wire_dtype, src, seq_total, wide_hidden, out_payload.data());
}

inline bool decode_wire_residual_ptr(
    int                  wire_dtype,
    const std::uint8_t * payload,
    std::size_t          payload_bytes,
    std::uint32_t        seq_total,
    std::uint32_t        wide_hidden,
    float *              out_hidden_ptr
) {
    if (!out_hidden_ptr) return false;
    const std::size_t row_b = wire_row_bytes(wire_dtype, wide_hidden);
    if (payload_bytes != static_cast<std::size_t>(seq_total) * row_b) return false;
    decode_wire_rows_into(wire_dtype, payload, seq_total, wide_hidden, out_hidden_ptr);
    return true;
}

inline bool decode_wire_residual(
    int                  wire_dtype,
    const std::uint8_t * payload,
    std::size_t          payload_bytes,
    std::uint32_t        seq_total,
    std::uint32_t        wide_hidden,
    std::vector<float> & out_hidden
) {
    out_hidden.resize(static_cast<std::size_t>(seq_total) * wide_hidden);
    return decode_wire_residual_ptr(wire_dtype, payload, payload_bytes, seq_total, wide_hidden, out_hidden.data());
}

// Persistent Head -> Tail RPC Client
class DualTailRpcClient {
public:
    DualTailRpcClient() noexcept = default;
    ~DualTailRpcClient() noexcept { disconnect(); }

    DualTailRpcClient(const DualTailRpcClient &) = delete;
    DualTailRpcClient & operator=(const DualTailRpcClient &) = delete;

    bool connect_peer(const std::string & host, int port) noexcept {
        disconnect();
        host_ = host;
        port_ = port;
        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return false;
        enable_tcp_nodelay(fd);

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<std::uint16_t>(port));
        if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            ::close(fd);
            return false;
        }
        if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
            ::close(fd);
            return false;
        }
        fd_ = fd;
        if (!ping()) {
            disconnect();
            return false;
        }
        // v12 A-1: Negotiate dedicated unidirectional Tail->Head RX TCP lane on :8091 (zero FreeBSD inpcb lock contention!)
        int rxfd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (rxfd >= 0) {
            enable_tcp_nodelay(rxfd);
            Magi2RpcReqHeader lreq{};
            lreq.magic      = MAGI2_RPC_REQ_MAGIC;
            lreq.cmd        = MAGI2_RPC_OPEN_RX_LANE;
            lreq.session_id = 0x5832474Du; // "MG2X"
            if (socket_write_all(fd_, &lreq, sizeof(lreq)) &&
                ::connect(rxfd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0) {
                Magi2RpcRespHeader lresp{};
                std::uint32_t lane_tok = 0u;
                if (socket_read_all(fd_, &lresp, sizeof(lresp)) &&
                    lresp.magic == MAGI2_RPC_RESP_MAGIC && lresp.status == 0u &&
                    socket_read_all(rxfd, &lane_tok, sizeof(lane_tok)) && lane_tok == 0x5832474Du) {
                    rx_fd_ = rxfd;
                    rxfd   = -1;
                }
            }
            if (rxfd >= 0) ::close(rxfd);
        }
        return true;
    }

    void disconnect() noexcept {
        exchanger_.stop();
        if (rx_fd_ >= 0) {
            ::close(rx_fd_);
            rx_fd_ = -1;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    bool is_connected() const noexcept { return fd_ >= 0; }

    bool ping() noexcept {
        if (fd_ < 0) return false;
        Magi2RpcReqHeader req{};
        req.magic = MAGI2_RPC_REQ_MAGIC;
        req.cmd = MAGI2_RPC_PING_STATUS;
        if (!socket_write_all(fd_, &req, sizeof(req))) return false;
        Magi2RpcRespHeader resp{};
        if (!socket_read_all(fd_, &resp, sizeof(resp))) return false;
        return resp.magic == MAGI2_RPC_RESP_MAGIC && resp.status == 0u;
    }

    // Upload static sequence context once per 6-step Euler clip
    bool init_session(
        std::uint32_t          session_id,
        const ForwardContext & ctx,
        std::uint32_t          head_dim
    ) noexcept {
        if (fd_ < 0) return false;
        const std::uint32_t T = ctx.total;
        const std::size_t i32_bytes = static_cast<std::size_t>(T) * sizeof(std::int32_t);
        const std::size_t rope_bytes = static_cast<std::size_t>(T) * head_dim * sizeof(float);
        const std::size_t total_payload = 3u * sizeof(std::uint32_t) + 3u * i32_bytes + rope_bytes;

        std::vector<std::uint8_t> buf(total_payload);
        std::size_t pos = 0;
        std::memcpy(buf.data() + pos, ctx.sizes, 3u * sizeof(std::uint32_t)); pos += 3u * sizeof(std::uint32_t);
        std::memcpy(buf.data() + pos, ctx.perm.data(), i32_bytes);            pos += i32_bytes;
        std::memcpy(buf.data() + pos, ctx.inv_perm.data(), i32_bytes);        pos += i32_bytes;
        std::memcpy(buf.data() + pos, ctx.mod_sorted.data(), i32_bytes);      pos += i32_bytes;
        std::memcpy(buf.data() + pos, ctx.rope_seq.data(), rope_bytes);       pos += rope_bytes;

        Magi2RpcReqHeader req{};
        req.magic = MAGI2_RPC_REQ_MAGIC;
        req.cmd = MAGI2_RPC_INIT_SESSION;
        req.session_id = session_id;
        req.seq_total = T;
        req.seq_valid = ctx.valid;
        req.wide_hidden = head_dim;
        req.payload_bytes = static_cast<std::uint32_t>(total_payload);

        if (!socket_write_all(fd_, &req, sizeof(req)) || !socket_write_all(fd_, buf.data(), buf.size())) {
            return false;
        }
        Magi2RpcRespHeader resp{};
        return socket_read_all(fd_, &resp, sizeof(resp)) &&
               resp.magic == MAGI2_RPC_RESP_MAGIC && resp.status == 0u;
    }

    // Stream quantized Layer-19 4-stream residual to Tail PS5 and receive [L, out_dim] FP32 velocity
    bool forward_tail_ptr(
        std::uint32_t        session_id,
        std::uint32_t        step_index,
        int                  wire_dtype,
        std::uint32_t        seq_total,
        std::uint32_t        seq_valid,
        std::uint32_t        wide_hidden,
        const float *        hidden_sorted_ptr,
        std::vector<float> & out_velocity,
        std::uint32_t *      out_tail_us = nullptr
    ) noexcept {
        if (fd_ < 0 || !hidden_sorted_ptr) return false;
        int eff_dtype = wire_dtype;
        if ((eff_dtype == MAGI2_DTYPE_Q4_0 || eff_dtype == MAGI2_DTYPE_Q8_0) && (wide_hidden % 32u) != 0u) {
            eff_dtype = MAGI2_DTYPE_F32;
        }
        static constexpr std::uint32_t kWireChunkRows = 64u;
        const std::size_t row_b = wire_row_bytes(eff_dtype, wide_hidden);
        const std::size_t total_wire_bytes = static_cast<std::size_t>(seq_total) * row_b;
        const std::uint32_t chunk_rows = std::min(seq_total, kWireChunkRows);
        wire_buf_.resize(static_cast<std::size_t>(chunk_rows) * row_b);

        Magi2RpcReqHeader req{};
        req.magic = MAGI2_RPC_REQ_MAGIC;
        req.cmd = MAGI2_RPC_FORWARD_TAIL;
        req.wire_dtype = static_cast<std::uint16_t>(eff_dtype);
        req.session_id = session_id;
        req.step_index = step_index;
        req.seq_total = seq_total;
        req.seq_valid = seq_valid;
        req.wide_hidden = wide_hidden;
        req.payload_bytes = static_cast<std::uint32_t>(total_wire_bytes);

        if (!socket_write_all(fd_, &req, sizeof(req))) {
            return false;
        }
        // Stream 64-row chunks (~1.67 MiB) so PS5 Flexible-RAM usage stays near zero even at 20,000+ tokens!
        for (std::uint32_t r0 = 0u; r0 < seq_total; r0 += kWireChunkRows) {
            const std::uint32_t cnt = std::min(kWireChunkRows, seq_total - r0);
            encode_wire_rows_into(
                eff_dtype,
                hidden_sorted_ptr + static_cast<std::size_t>(r0) * wide_hidden,
                cnt,
                wide_hidden,
                wire_buf_.data());
            if (!socket_write_all(fd_, wire_buf_.data(), static_cast<std::size_t>(cnt) * row_b)) {
                return false;
            }
        }
        Magi2RpcRespHeader resp{};
        if (!socket_read_all(fd_, &resp, sizeof(resp)) ||
            resp.magic != MAGI2_RPC_RESP_MAGIC || resp.status != 0u) {
            return false;
        }
        out_velocity.resize(static_cast<std::size_t>(resp.seq_total) * resp.out_channels);
        if (resp.payload_bytes != out_velocity.size() * sizeof(float)) return false;
        if (!socket_read_all(fd_, out_velocity.data(), resp.payload_bytes)) return false;
        if (out_tail_us) *out_tail_us = resp.tail_compute_us;
        last_tail_us_ = resp.tail_compute_us;
        return true;
    }

    bool forward_tail(
        std::uint32_t              session_id,
        std::uint32_t              step_index,
        int                        wire_dtype,
        std::uint32_t              seq_total,
        std::uint32_t              seq_valid,
        std::uint32_t              wide_hidden,
        const std::vector<float> & hidden_sorted,
        std::vector<float> &       out_velocity,
        std::uint32_t *            out_tail_us = nullptr
    ) noexcept {
        return forward_tail_ptr(
            session_id, step_index, wire_dtype, seq_total, seq_valid, wide_hidden,
            hidden_sorted.data(), out_velocity, out_tail_us);
    }

    std::uint32_t last_tail_us() const noexcept { return last_tail_us_; }
    int           raw_fd() const noexcept { return fd_; }

    TpCommChannel make_tp_comm(int wire_dtype) noexcept {
        if (fd_ >= 0 && exchanger_.start(fd_, rx_fd_)) {
            return exchanger_.make_channel(wire_dtype);
        }
        TpCommChannel ch{};
        ch.exchange   = &fd_tp_exchange_cb;
        ch.user       = &fd_;
        ch.wire_dtype = wire_dtype;
        return ch;
    }

    bool warmup_peer_io(std::uint32_t total_tokens) noexcept {
        if (fd_ < 0) return false;
        Magi2RpcReqHeader req{};
        req.magic     = MAGI2_RPC_REQ_MAGIC;
        req.cmd       = MAGI2_RPC_WARMUP_IO;
        req.seq_total = total_tokens;
        if (!socket_write_all(fd_, &req, sizeof(req))) return false;
        Magi2RpcRespHeader resp{};
        return socket_read_all(fd_, &resp, sizeof(resp)) &&
               resp.magic == MAGI2_RPC_RESP_MAGIC && resp.status == 0u;
    }

    bool finish_tp_call_ex(std::uint32_t * out_tail_us = nullptr) noexcept {
        (void)exchanger_.wait_async();
        return finish_tp_call(out_tail_us);
    }

    // Start lockstep TP=2 single step on TP1 peer, run TP0 locally with full-duplex Ring All-Reduces, and await TP1 completion
    bool begin_tp_step(
        std::uint32_t        session_id,
        std::uint32_t        step_index,
        int                  wire_dtype,
        std::uint32_t        total,
        std::uint32_t        valid,
        std::uint32_t        n_text_rows,
        std::uint32_t        coord_cols,
        std::uint32_t        time_dim,
        const void *         raw_step_body,
        std::size_t          raw_step_bytes
    ) noexcept {
        if (fd_ < 0 || !raw_step_body) return false;
        Magi2RpcReqHeader req{};
        req.magic         = MAGI2_RPC_REQ_MAGIC;
        req.cmd           = MAGI2_RPC_TP_STEP;
        req.wire_dtype    = static_cast<std::uint16_t>(wire_dtype);
        req.session_id    = session_id;
        req.step_index    = step_index;
        req.seq_total     = total;
        req.seq_valid     = valid;
        req.wide_hidden   = (n_text_rows & 0xFFFFu) | ((coord_cols & 0xFFu) << 16u) | ((time_dim & 0xFFu) << 24u);
        req.payload_bytes = static_cast<std::uint32_t>(raw_step_bytes);
        return socket_write_all(fd_, &req, sizeof(req)) &&
               socket_write_all(fd_, raw_step_body, raw_step_bytes);
    }

    bool begin_tp_loop(
        std::uint32_t        session_id,
        int                  wire_dtype,
        std::uint32_t        total,
        std::uint32_t        valid,
        const void *         raw_loop_packet,
        std::size_t          raw_loop_bytes
    ) noexcept {
        if (fd_ < 0 || !raw_loop_packet) return false;
        Magi2RpcReqHeader req{};
        req.magic         = MAGI2_RPC_REQ_MAGIC;
        req.cmd           = MAGI2_RPC_TP_LOOP;
        req.wire_dtype    = static_cast<std::uint16_t>(wire_dtype);
        req.session_id    = session_id;
        req.seq_total     = total;
        req.seq_valid     = valid;
        req.payload_bytes = static_cast<std::uint32_t>(raw_loop_bytes);
        return socket_write_all(fd_, &req, sizeof(req)) &&
               socket_write_all(fd_, raw_loop_packet, raw_loop_bytes);
    }

    bool finish_tp_call(std::uint32_t * out_tail_us = nullptr) noexcept {
        (void)exchanger_.wait_async();
        if (fd_ < 0) return false;
        Magi2RpcRespHeader resp{};
        if (!socket_read_all(fd_, &resp, sizeof(resp)) ||
            resp.magic != MAGI2_RPC_RESP_MAGIC || resp.status != 0u) {
            return false;
        }
        if (out_tail_us) *out_tail_us = resp.tail_compute_us;
        last_tail_us_ = resp.tail_compute_us;
        return true;
    }

private:
    int                       fd_           = -1;
    int                       rx_fd_        = -1;
    std::string               host_;
    int                       port_         = 8091;
    std::uint32_t             last_tail_us_ = 0;
    std::vector<std::uint8_t> wire_buf_;
    TpFullDuplexExchanger     exchanger_;
};

// Tail PS5 (:8091) Worker Server handling persistent Head connection(s)
inline bool serve_tail_rpc_connection(
    int                          client_fd,
    Magi2Engine &                tail_engine,
    std::atomic<std::uint32_t> * out_tail_us = nullptr,
    std::atomic<std::uint32_t> * out_steps_done = nullptr,
    int                          rpc_listen_fd_opt = -1
) noexcept {
    enable_tcp_nodelay(client_fd);
    int aux_tx_fd = -1;
    struct AuxFdGuard {
        int & fd;
        ~AuxFdGuard() noexcept {
            if (fd >= 0) {
                ::close(fd);
                fd = -1;
            }
        }
    } aux_guard{aux_tx_fd};
    std::uint32_t active_session = 0;
    TpFullDuplexExchanger srv_ex;
    ForwardContext cached_ctx{};
    std::vector<std::uint8_t> payload;
    std::vector<std::uint8_t> wire_chunk;
    std::vector<float> hidden_sorted;
    std::vector<float> velocity;

    while (true) {
        Magi2RpcReqHeader req{};
        if (!socket_read_all(client_fd, &req, sizeof(req))) {
            return true; // peer closed cleanly
        }
        if (req.magic != MAGI2_RPC_REQ_MAGIC) {
            return false;
        }
        static constexpr std::uint32_t kMaxRpcPayloadBytes = 128u << 20; // 128 MiB bounded RPC body cap
        if (req.cmd != MAGI2_RPC_FORWARD_TAIL) {
            if (req.payload_bytes > kMaxRpcPayloadBytes) {
                return false;
            }
            if (req.payload_bytes > payload.capacity()) {
                std::vector<std::uint8_t>().swap(payload);
                payload.reserve(req.payload_bytes);
            }
            payload.resize(req.payload_bytes);
            if (req.payload_bytes > 0 && !socket_read_all(client_fd, payload.data(), req.payload_bytes)) {
                return false;
            }
        }

        Magi2RpcRespHeader resp{};
        resp.magic = MAGI2_RPC_RESP_MAGIC;
        resp.session_id = req.session_id;
        resp.step_index = req.step_index;

        if (req.cmd == MAGI2_RPC_PING_STATUS) {
            resp.status = tail_engine.is_loaded() ? 0u : 1u;
            if (!socket_write_all(client_fd, &resp, sizeof(resp))) return false;
        } else if (req.cmd == MAGI2_RPC_INIT_SESSION) {
            const std::uint32_t T = req.seq_total;
            const std::uint32_t D = req.wide_hidden;
            const std::size_t i32_b = static_cast<std::size_t>(T) * sizeof(std::int32_t);
            const std::size_t rope_b = static_cast<std::size_t>(T) * D * sizeof(float);
            const std::size_t need = 3u * sizeof(std::uint32_t) + 3u * i32_b + rope_b;
            if (payload.size() != need) {
                resp.status = 2u;
                (void)socket_write_all(client_fd, &resp, sizeof(resp));
                continue;
            }
            active_session = req.session_id;
            cached_ctx.total = T;
            cached_ctx.valid = req.seq_valid;
            cached_ctx.perm.resize(T);
            cached_ctx.inv_perm.resize(T);
            cached_ctx.mod_sorted.resize(T);
            cached_ctx.rope_seq.resize(static_cast<std::size_t>(T) * D);
            std::size_t pos = 0;
            std::memcpy(cached_ctx.sizes, payload.data() + pos, 3u * sizeof(std::uint32_t)); pos += 3u * sizeof(std::uint32_t);
            std::memcpy(cached_ctx.perm.data(), payload.data() + pos, i32_b);                pos += i32_b;
            std::memcpy(cached_ctx.inv_perm.data(), payload.data() + pos, i32_b);            pos += i32_b;
            std::memcpy(cached_ctx.mod_sorted.data(), payload.data() + pos, i32_b);          pos += i32_b;
            std::memcpy(cached_ctx.rope_seq.data(), payload.data() + pos, rope_b);           pos += rope_b;
            if (out_steps_done) out_steps_done->store(0u);

            resp.status = 0u;
            if (!socket_write_all(client_fd, &resp, sizeof(resp))) return false;
        } else if (req.cmd == MAGI2_RPC_FORWARD_TAIL) {
            const auto t0 = std::chrono::steady_clock::now();
            static constexpr std::uint32_t kWireChunkRows = 64u;
            const std::size_t row_b = wire_row_bytes(req.wire_dtype, req.wide_hidden);
            const std::size_t expected_bytes = static_cast<std::size_t>(req.seq_total) * row_b;
            bool ok = (req.session_id == active_session &&
                       cached_ctx.total == req.seq_total &&
                       req.payload_bytes == expected_bytes);
            float * streams_ptr = ok ? tail_engine.acquire_streams_ptr(req.seq_total, hidden_sorted) : nullptr;
            if (ok && !streams_ptr) ok = false;

            if (ok) {
                const std::uint32_t chunk_rows = std::min(req.seq_total, kWireChunkRows);
                wire_chunk.resize(static_cast<std::size_t>(chunk_rows) * row_b);
                for (std::uint32_t r0 = 0u; r0 < req.seq_total; r0 += kWireChunkRows) {
                    const std::uint32_t cnt = std::min(kWireChunkRows, req.seq_total - r0);
                    const std::size_t cb = static_cast<std::size_t>(cnt) * row_b;
                    if (!socket_read_all(client_fd, wire_chunk.data(), cb)) {
                        return false;
                    }
                    decode_wire_rows_into(
                        req.wire_dtype,
                        wire_chunk.data(),
                        cnt,
                        req.wide_hidden,
                        streams_ptr + static_cast<std::size_t>(r0) * req.wide_hidden);
                }
            } else {
                wire_chunk.resize(65536u);
                std::size_t rem = req.payload_bytes;
                while (rem > 0u) {
                    const std::size_t step_b = std::min<std::size_t>(rem, wire_chunk.size());
                    if (!socket_read_all(client_fd, wire_chunk.data(), step_b)) return false;
                    rem -= step_b;
                }
            }

            if (ok) ok = tail_engine.run_owned_layers_ptr(cached_ctx, streams_ptr);
            if (ok) ok = tail_engine.run_unsort_and_post_adapter_ptr(cached_ctx, streams_ptr, nullptr, velocity);
            const auto dt_us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0).count();
            if (out_tail_us) out_tail_us->store(static_cast<std::uint32_t>(dt_us));
            if (ok && out_steps_done) out_steps_done->store(req.step_index + 1u);

            resp.status = ok ? 0u : 3u;
            resp.wire_dtype = MAGI2_DTYPE_F32;
            resp.seq_total = req.seq_total;
            resp.out_channels = std::max(
                tail_engine.header().video_in_channels, tail_engine.header().audio_in_channels);
            resp.payload_bytes = ok ? static_cast<std::uint32_t>(velocity.size() * sizeof(float)) : 0u;
            resp.tail_compute_us = static_cast<std::uint32_t>(dt_us);
            if (!socket_write_all(client_fd, &resp, sizeof(resp))) return false;
            if (ok && !socket_write_all(client_fd, velocity.data(), resp.payload_bytes)) return false;
        } else if (req.cmd == MAGI2_RPC_TP_STEP) {
            const auto t0 = std::chrono::steady_clock::now();
            const std::uint32_t T = req.seq_total;
            const std::uint32_t V = req.seq_valid;
            const std::uint32_t n_txt = req.wide_hidden & 0xFFFFu;
            const std::uint32_t c_cols = (req.wide_hidden >> 16u) & 0xFFu;
            const std::uint32_t t_dim = (req.wide_hidden >> 24u) & 0xFFu;
            const std::size_t x_b   = static_cast<std::size_t>(T) * 64u * sizeof(float);
            const std::size_t txt_b = static_cast<std::size_t>(n_txt) * tail_engine.header().text_in_channels * sizeof(float);
            const std::size_t crd_b = static_cast<std::size_t>(T) * c_cols * sizeof(float);
            const std::size_t mod_b = static_cast<std::size_t>(T) * sizeof(std::int32_t);
            const std::size_t tim_b = static_cast<std::size_t>(T) * t_dim * sizeof(float);
            bool ok = (payload.size() == x_b + txt_b + crd_b + mod_b + tim_b);
            if (ok) {
                const std::uint8_t * p = payload.data();
                const auto * x_seq      = reinterpret_cast<const float *>(p);        p += x_b;
                const auto * text_rows  = reinterpret_cast<const float *>(p);        p += txt_b;
                const auto * coords_seq = reinterpret_cast<const float *>(p);        p += crd_b;
                const auto * mod_seq    = reinterpret_cast<const std::int32_t *>(p); p += mod_b;
                const auto * time_seq   = reinterpret_cast<const float *>(p);
                TpCommChannel comm{};
                if (srv_ex.start(aux_tx_fd >= 0 ? aux_tx_fd : client_fd, client_fd)) {
                    comm = srv_ex.make_channel(static_cast<int>(req.wire_dtype));
                } else {
                    comm.exchange   = &fd_tp_exchange_cb;
                    comm.user       = &client_fd;
                    comm.wire_dtype = static_cast<int>(req.wire_dtype);
                }
                tail_engine.set_tp_comm(comm);

                float * streams_ptr = tail_engine.acquire_streams_ptr(T, hidden_sorted);
                ok = (streams_ptr != nullptr) &&
                     tail_engine.run_pre_adapter_and_sort_ptr(
                         x_seq, text_rows, coords_seq, c_cols, mod_seq, time_seq, t_dim,
                         T, V, cached_ctx, streams_ptr) &&
                     tail_engine.run_owned_layers_ptr(cached_ctx, streams_ptr);
                tail_engine.set_tp_comm(TpCommChannel{});
                if (!ok) srv_ex.abort_staged();
                (void)srv_ex.wait_async();
            }
            const auto dt_us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0).count();
            if (out_tail_us) out_tail_us->store(static_cast<std::uint32_t>(dt_us));
            if (ok && out_steps_done) out_steps_done->store(req.step_index + 1u);
            resp.status = ok ? 0u : 5u;
            resp.tail_compute_us = static_cast<std::uint32_t>(dt_us);
            if (!socket_write_all(client_fd, &resp, sizeof(resp))) return false;
        } else if (req.cmd == MAGI2_RPC_TP_LOOP) {
            #pragma pack(push, 1)
            struct TpLoopHdr {
                char          magic[4];
                std::uint32_t total;
                std::uint32_t valid;
                std::uint32_t video_tokens;
                std::uint32_t video_t_frames;
                std::uint32_t audio_tokens;
                std::uint32_t n_text_rows;
                std::uint32_t coord_cols;
                std::uint32_t steps;
                std::uint32_t has_first_frame;
                std::uint32_t wire_dtype;
                float         video_shift;
                float         audio_shift;
                std::uint32_t session_id;
            };
            #pragma pack(pop)
            bool ok = (payload.size() >= sizeof(TpLoopHdr));
            std::uint32_t last_dt_us = 0u;
            if (ok) {
                TpLoopHdr lh{};
                std::memcpy(&lh, payload.data(), sizeof(lh));
                const std::uint32_t vc = tail_engine.header().video_in_channels;
                const std::uint32_t ac = tail_engine.header().audio_in_channels;
                const std::uint32_t tc = tail_engine.header().text_in_channels;
                const std::uint32_t hw = lh.video_tokens / (lh.video_t_frames > 0u ? lh.video_t_frames : 1u);
                const LoopRuntimeTradeoffFlags rtf = LoopRuntimeTradeoffFlags::decode(lh.has_first_frame);
                const bool has_ff       = rtf.has_first_frame;
                const std::size_t sx_b  = static_cast<std::size_t>(lh.total) * 64u * sizeof(float);
                const std::size_t vi_b  = static_cast<std::size_t>(lh.video_tokens) * vc * sizeof(float);
                const std::size_t ai_b  = static_cast<std::size_t>(lh.audio_tokens) * ac * sizeof(float);
                const std::size_t ff_b  = has_ff ? (static_cast<std::size_t>(hw) * vc * sizeof(float)) : 0u;
                const std::size_t txt_b = static_cast<std::size_t>(lh.n_text_rows) * tc * sizeof(float);
                const std::size_t crd_b = static_cast<std::size_t>(lh.total) * lh.coord_cols * sizeof(float);
                const std::size_t mod_b = static_cast<std::size_t>(lh.total) * sizeof(std::int32_t);
                ok = (std::memcmp(lh.magic, "MG2L", 4) == 0 && lh.steps > 0u && lh.video_t_frames > 0u &&
                      payload.size() == sizeof(lh) + sx_b + vi_b + ai_b + ff_b + txt_b + crd_b + mod_b);
                if (ok) {
                    if (out_steps_done) out_steps_done->store(0u);
                    const std::uint8_t * p = payload.data() + sizeof(lh);
                    const auto * static_x   = reinterpret_cast<const float *>(p);        p += sx_b;
                    const auto * vid_init   = reinterpret_cast<const float *>(p);        p += vi_b;
                    const auto * aud_init   = reinterpret_cast<const float *>(p);        p += ai_b;
                    const auto * ff_tok     = has_ff ? reinterpret_cast<const float *>(p) : nullptr; p += ff_b;
                    const auto * text_rows  = reinterpret_cast<const float *>(p);        p += txt_b;
                    const auto * coords_seq = reinterpret_cast<const float *>(p);        p += crd_b;
                    const auto * mod_seq    = reinterpret_cast<const std::int32_t *>(p);

                    std::vector<float> video(vid_init, vid_init + static_cast<std::size_t>(lh.video_tokens) * vc);
                    std::vector<float> audio(aud_init, aud_init + static_cast<std::size_t>(lh.audio_tokens) * ac);
                    std::vector<float> x_step(static_cast<std::size_t>(lh.total) * 64u);
                    std::vector<float> raw_t(lh.total, 0.0f);
                    std::vector<float> time_feat(static_cast<std::size_t>(lh.total) * 64u);
                    const std::uint32_t out_dim = std::max(vc, ac);

                    TpCommChannel comm{};
                    if (srv_ex.start(aux_tx_fd >= 0 ? aux_tx_fd : client_fd, client_fd)) {
                        comm = srv_ex.make_channel(static_cast<int>(req.wire_dtype));
                    } else {
                        comm.exchange   = &fd_tp_exchange_cb;
                        comm.user       = &client_fd;
                        comm.wire_dtype = static_cast<int>(req.wire_dtype);
                    }
                    tail_engine.set_tp_comm(comm);

                    for (std::uint32_t step = 0; step < lh.steps; ++step) {
                        const auto st0 = std::chrono::steady_clock::now();
                        const float t_cur  = 1.0f - static_cast<float>(step) / static_cast<float>(lh.steps);
                        const float t_next = 1.0f - static_cast<float>(step + 1u) / static_cast<float>(lh.steps);
                        const float vt_cur  = tp_shift_schedule(t_cur, lh.video_shift);
                        const float vt_next = tp_shift_schedule(t_next, lh.video_shift);
                        const float at_cur  = tp_shift_schedule(t_cur, lh.audio_shift);
                        const float at_next = tp_shift_schedule(t_next, lh.audio_shift);

                        if (ff_tok) std::memcpy(video.data(), ff_tok, static_cast<std::size_t>(hw) * vc * sizeof(float));
                        if (step == 0u) {
                            std::memcpy(x_step.data(), static_x, sx_b);
                            std::fill(raw_t.begin(), raw_t.end(), 0.0f);
                        }
                        for (std::uint32_t i = 0; i < lh.video_tokens; ++i) {
                            std::memcpy(x_step.data() + static_cast<std::size_t>(i) * 64u,
                                        video.data() + static_cast<std::size_t>(i) * vc, vc * sizeof(float));
                            raw_t[i] = (ff_tok && (i / hw) == 0u) ? 0.0f : vt_cur;
                        }
                        for (std::uint32_t i = 0; i < lh.audio_tokens; ++i) {
                            std::memcpy(x_step.data() + static_cast<std::size_t>(lh.video_tokens + i) * 64u,
                                        audio.data() + static_cast<std::size_t>(i) * ac, ac * sizeof(float));
                            raw_t[lh.video_tokens + i] = at_cur;
                        }
                        compute_sinusoidal_time_1d(raw_t.data(), lh.total, lh.valid, 64u, time_feat.data());

                        float * streams_ptr = tail_engine.acquire_streams_ptr(lh.total, hidden_sorted);
                        if (!streams_ptr ||
                            !tail_engine.run_pre_adapter_and_sort_ptr(
                                x_step.data(), text_rows, coords_seq, lh.coord_cols, mod_seq,
                                time_feat.data(), 64u, lh.total, lh.valid, cached_ctx, streams_ptr)) {
                            ok = false;
                            break;
                        }
                        cached_ctx.use_spark_step = (rtf.spark_early_steps > 0u)
                            ? (step < rtf.spark_early_steps)
                            : (rtf.legacy_spark && (lh.steps >= 3u && step >= (lh.steps + 4u) / 5u));
                        cached_ctx.force_q8_wire_step  = (lh.steps >= 2u && (step + 1u == lh.steps));
                        cached_ctx.fast_edge_wire_step = (rtf.fast_edge_steps > 0u && step < rtf.fast_edge_steps && !cached_ctx.force_q8_wire_step);
                        cached_ctx.q8_landing_tail     = rtf.q8_landing_tail;
                        cached_ctx.use_fast_gemm       = rtf.use_fast_gemm;
                        cached_ctx.profile_kernels     = rtf.profile_kernels;
                        cached_ctx.compact_q4_scale    = rtf.compact_q4_scale;
                        cached_ctx.use_nf3_wire_step   = (rtf.nf3_early_steps > 0u && step < rtf.nf3_early_steps && !cached_ctx.force_q8_wire_step);
                        cached_ctx.nf3_partial_landing = (cached_ctx.force_q8_wire_step && rtf.nf3_early_steps >= lh.steps);
                        if (rtf.video_early_steps > 0u && step < rtf.video_early_steps &&
                            rtf.video_early_topk >= 2u && rtf.video_early_topk < 8u) {
                            cached_ctx.use_moe_prune_step = true;
                            cached_ctx.moe_video_topk     = rtf.video_early_topk;
                        } else {
                            cached_ctx.use_moe_prune_step = false;
                            cached_ctx.moe_video_topk     = 0u;
                        }
                        const bool need_euler = (step + 1u < lh.steps);
                        if (!tail_engine.run_owned_layers_ptr(cached_ctx, streams_ptr) ||
                            (need_euler && !tail_engine.run_unsort_and_post_adapter_ptr(cached_ctx, streams_ptr, mod_seq, velocity))) {
                            ok = false;
                            break;
                        }

                        if (need_euler) {
                            const float dt_v = vt_cur - vt_next;
                            const float dt_a = at_cur - at_next;
                            for (std::uint32_t i = 0; i < lh.video_tokens; ++i) {
                                const float * vr = velocity.data() + static_cast<std::size_t>(i) * out_dim;
                                float * dst = video.data() + static_cast<std::size_t>(i) * vc;
                                for (std::uint32_t c = 0; c < vc; ++c) dst[c] -= vr[c] * dt_v;
                            }
                            if (ff_tok) std::memcpy(video.data(), ff_tok, static_cast<std::size_t>(hw) * vc * sizeof(float));
                            for (std::uint32_t i = 0; i < lh.audio_tokens; ++i) {
                                const float * ar = velocity.data() + static_cast<std::size_t>(lh.video_tokens + i) * out_dim;
                                float * dst = audio.data() + static_cast<std::size_t>(i) * ac;
                                for (std::uint32_t c = 0; c < ac; ++c) dst[c] -= ar[c] * dt_a;
                            }
                        }

                        last_dt_us = static_cast<std::uint32_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - st0).count());
                        if (out_tail_us) out_tail_us->store(last_dt_us);
                        if (out_steps_done) out_steps_done->store(step + 1u);
                    }
                    tail_engine.set_tp_comm(TpCommChannel{});
                    if (!ok) srv_ex.abort_staged();
                    (void)srv_ex.wait_async();
                }
            }
            // Free per-clip CPU vectors immediately so back-to-back clips never fragment or exhaust PS5 Flexible RAM
            tail_engine.release_transient_cpu_caches();
            cached_ctx = ForwardContext{};
            std::vector<std::uint8_t>().swap(payload);
            std::vector<float>().swap(velocity);
            std::vector<float>().swap(hidden_sorted);
            resp.status = ok ? 0u : 6u;
            resp.tail_compute_us = last_dt_us;
            if (!socket_write_all(client_fd, &resp, sizeof(resp))) return false;
        } else if (req.cmd == MAGI2_RPC_OPEN_RX_LANE) {
            bool lane_ok = false;
            if (rpc_listen_fd_opt >= 0) {
                pollfd pfd{};
                pfd.fd     = rpc_listen_fd_opt;
                pfd.events = POLLIN;
                if (::poll(&pfd, 1u, 3000) > 0 && (pfd.revents & POLLIN) != 0) {
                    sockaddr_in laddr{};
                    socklen_t llen = sizeof(laddr);
                    int afd = ::accept(rpc_listen_fd_opt, reinterpret_cast<sockaddr *>(&laddr), &llen);
                    if (afd >= 0) {
                        enable_tcp_nodelay(afd);
                        srv_ex.stop();
                        if (aux_tx_fd >= 0) ::close(aux_tx_fd);
                        aux_tx_fd = afd;
                        lane_ok   = true;
                    }
                }
            }
            resp.status = lane_ok ? 0u : 1u;
            if (!socket_write_all(client_fd, &resp, sizeof(resp))) return false;
            if (lane_ok) {
                const std::uint32_t lane_tok = req.session_id ? req.session_id : 0x5832474Du;
                if (!socket_write_all(aux_tx_fd, &lane_tok, sizeof(lane_tok))) {
                    ::close(aux_tx_fd);
                    aux_tx_fd = -1;
                }
            }
        } else if (req.cmd == MAGI2_RPC_WARMUP_IO) {
            const bool wok = tail_engine.warmup_for_step(req.seq_total);
            resp.status = wok ? 0u : 1u;
            if (!socket_write_all(client_fd, &resp, sizeof(resp))) return false;
        } else if (req.cmd == MAGI2_RPC_CLOSE_SESSION) {
            active_session = 0;
            resp.status = 0u;
            if (!socket_write_all(client_fd, &resp, sizeof(resp))) return false;
        } else {
            resp.status = 4u;
            if (!socket_write_all(client_fd, &resp, sizeof(resp))) return false;
        }
    }
}

} // namespace magi2
