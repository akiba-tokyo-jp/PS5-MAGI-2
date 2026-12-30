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
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace magi2 {

inline bool socket_write_all(int fd, const void * buf, std::size_t len) noexcept {
    const auto * p = static_cast<const std::uint8_t *>(buf);
    std::size_t sent = 0;
    while (sent < len) {
        const ssize_t n = ::send(fd, p + sent, len - sent, 0);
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
    std::size_t got = 0;
    while (got < len) {
        const ssize_t n = ::recv(fd, p + got, len - got, 0);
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
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    int sndbuf = 4 << 20;
    int rcvbuf = 4 << 20;
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));
}

inline std::size_t wire_row_bytes(int wire_dtype, std::uint32_t wide_hidden) noexcept {
    if (wire_dtype == MAGI2_DTYPE_Q4_0 && (wide_hidden % 32u) == 0u) {
        return static_cast<std::size_t>(wide_hidden / 32u) * sizeof(magi2_block_q4_0);
    }
    if (wire_dtype == MAGI2_DTYPE_Q8_0 && (wide_hidden % 32u) == 0u) {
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
    if (wire_dtype != MAGI2_DTYPE_Q4_0 && wire_dtype != MAGI2_DTYPE_Q8_0) {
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
    if ((wire_dtype != MAGI2_DTYPE_Q4_0 && wire_dtype != MAGI2_DTYPE_Q8_0) || (wide_hidden % 32u) != 0u) {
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
        return ping();
    }

    void disconnect() noexcept {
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

private:
    int                       fd_           = -1;
    std::string               host_;
    int                       port_         = 8091;
    std::uint32_t             last_tail_us_ = 0;
    std::vector<std::uint8_t> wire_buf_;
};

// Tail PS5 (:8091) Worker Server handling persistent Head connection(s)
inline bool serve_tail_rpc_connection(
    int                          client_fd,
    Magi2Engine &                tail_engine,
    std::atomic<std::uint32_t> * out_tail_us = nullptr,
    std::atomic<std::uint32_t> * out_steps_done = nullptr
) noexcept {
    enable_tcp_nodelay(client_fd);
    std::uint32_t active_session = 0;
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
        if (req.cmd != MAGI2_RPC_FORWARD_TAIL) {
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
