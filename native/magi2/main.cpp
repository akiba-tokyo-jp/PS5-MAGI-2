// SPDX-License-Identifier: MIT
// PS5-MAGI-2 Native Dual-PS5 Server Entry Point (Title PPSA99196, HTTP :8090, Dual RPC :8091).
// Compiles cleanly under -std=c++20 -fno-exceptions -fno-rtti on PS5 prospero-clang18 & Linux.

#include "magi2_dual_rpc.hpp"
#include "magi2_engine.hpp"
#include "magi2_format.h"

#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <new>
#include <pthread.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

std::atomic<bool>          g_shutdown_requested{false};
std::atomic<std::uint32_t> g_tail_last_compute_us{0u};
std::atomic<std::uint32_t> g_tail_steps_completed{0u};
std::atomic<std::uint32_t> g_active_layer{0u};
std::atomic<std::uint32_t> g_active_step{0u};
std::atomic<bool>          g_peer_connected{false};
std::mutex                 g_infer_mtx;

struct ServerConfig {
    std::string role        = "auto"; // "head", "tail", "standalone", or "auto"
    std::string runtime_dir = "/data/magi2-runtime";
    int         http_port   = 8090;
    int         rpc_port    = 8091;
    std::string peer_host   = "";
    int         peer_port   = 8091;
    int         wire_dtype  = MAGI2_DTYPE_Q4_HYBRID;
    bool        try_vulkan  = true;
};

// Minimal allocation-safe JSON string/int extractor for /data/magi2-runtime/runtime-role.json
std::string extract_json_string(const std::string & js, const char * key) {
    std::string pat = std::string("\"") + key + "\"";
    std::size_t p = js.find(pat);
    if (p == std::string::npos) return "";
    p = js.find(':', p + pat.size());
    if (p == std::string::npos) return "";
    p = js.find('"', p + 1);
    if (p == std::string::npos) return "";
    std::size_t e = js.find('"', p + 1);
    if (e == std::string::npos) return "";
    return js.substr(p + 1, e - (p + 1));
}

int extract_json_int(const std::string & js, const char * key, int fallback) {
    std::string pat = std::string("\"") + key + "\"";
    std::size_t p = js.find(pat);
    if (p == std::string::npos) return fallback;
    p = js.find(':', p + pat.size());
    if (p == std::string::npos) return fallback;
    ++p;
    while (p < js.size() && (js[p] == ' ' || js[p] == '\t')) ++p;
    if (p >= js.size()) return fallback;
    char * endp = nullptr;
    long v = std::strtol(js.c_str() + p, &endp, 10);
    return (endp != js.c_str() + p) ? static_cast<int>(v) : fallback;
}

void try_load_role_json(ServerConfig & cfg) {
    const char * dirs[3] = {
        "/data/ai/ps5-magi-2/magi2-runtime",
        "/data/magi2-runtime",
        "/app0/magi2-runtime"
    };
    for (const char * d : dirs) {
        std::string p = std::string(d) + "/runtime-role.json";
        int fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) continue;
        char buf[4096]{};
        ssize_t n = ::read(fd, buf, sizeof(buf) - 1);
        ::close(fd);
        if (n <= 0) continue;
        std::string js(buf, static_cast<std::size_t>(n));
        if (cfg.runtime_dir == "/data/magi2-runtime") cfg.runtime_dir = d;
        std::string r = extract_json_string(js, "role");
        if (!r.empty() && cfg.role == "auto") cfg.role = r;
        std::string ph = extract_json_string(js, "peer_host");
        if (!ph.empty() && cfg.peer_host.empty()) cfg.peer_host = ph;
        std::string wq = extract_json_string(js, "wire_quant");
        if (wq == "q4_hybrid") cfg.wire_dtype = MAGI2_DTYPE_Q4_HYBRID;
        else if (wq == "q4_0") cfg.wire_dtype = MAGI2_DTYPE_Q4_0;
        else if (wq == "f32") cfg.wire_dtype = MAGI2_DTYPE_F32;
        else if (wq == "bf16") cfg.wire_dtype = MAGI2_DTYPE_BF16;
        else if (wq == "q8_0") cfg.wire_dtype = MAGI2_DTYPE_Q8_0;
        cfg.http_port = extract_json_int(js, "http_port", cfg.http_port);
        cfg.rpc_port  = extract_json_int(js, "rpc_port", cfg.rpc_port);
        cfg.peer_port = extract_json_int(js, "peer_port", cfg.peer_port);
        break;
    }
}

int create_listen_socket(int port) noexcept {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int one = 1;
    (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
#ifdef SO_REUSEPORT
    (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEPORT, &one, sizeof(one));
#endif
#ifdef SO_NOSIGPIPE
    (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(static_cast<std::uint16_t>(port));
    if (::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 ||
        ::listen(fd, 16) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

// Explicit 8 MiB stack pthread launcher (PS5 Orbis OS default child pthread stack is only 64 KiB).
template <typename Fn>
bool spawn_pthread_8m(pthread_t * out_thr, bool detach, Fn && fn) noexcept {
    using DecayFn = typename std::decay<Fn>::type;
    auto * heap_fn = new (std::nothrow) DecayFn(std::forward<Fn>(fn));
    if (!heap_fn) return false;
    pthread_attr_t attr;
    if (::pthread_attr_init(&attr) != 0) {
        delete heap_fn;
        return false;
    }
    (void)::pthread_attr_setstacksize(&attr, 8u << 20);
    if (detach) {
        (void)::pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    }
    pthread_t tid{};
    auto entry = +[](void * arg) -> void * {
        auto * f = static_cast<DecayFn *>(arg);
        (*f)();
        delete f;
        return nullptr;
    };
    const int rc = ::pthread_create(&tid, &attr, entry, heap_fn);
    (void)::pthread_attr_destroy(&attr);
    if (rc != 0) {
        delete heap_fn;
        return false;
    }
    if (out_thr) *out_thr = tid;
    return true;
}

#pragma pack(push, 1)
struct StepWireHeader {
    char          magic[4]; // "MG2S"
    std::uint32_t total;
    std::uint32_t valid;
    std::uint32_t n_text_rows;
    std::uint32_t coord_cols;
    std::uint32_t time_dim;
    std::uint32_t wire_dtype;
    std::uint32_t session_id;
    std::uint32_t step_index;
};

struct LoopWireHeader {
    char          magic[4]; // "MG2L"
    std::uint32_t total;
    std::uint32_t valid;
    std::uint32_t video_tokens;   // V = T * H * W
    std::uint32_t video_t_frames; // T
    std::uint32_t audio_tokens;   // A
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

static_assert(sizeof(StepWireHeader) == 36, "StepWireHeader must be 36 bytes");
static_assert(sizeof(LoopWireHeader) == 56, "LoopWireHeader must be 56 bytes");

float shift_schedule(float t, float s) noexcept {
    return (s * t) / (1.0f + (s - 1.0f) * t);
}

void send_http_response(
    int                  fd,
    int                  code,
    const char *         status_text,
    const char *         content_type,
    const void *         body,
    std::size_t          body_len
) noexcept {
    char hdr[512];
    int hlen = std::snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n",
        code, status_text, content_type, body_len);
    if (hlen > 0) {
        (void)magi2::socket_write_all(fd, hdr, static_cast<std::size_t>(hlen));
        if (body_len > 0 && body) {
            (void)magi2::socket_write_all(fd, body, body_len);
        }
    }
}

static constexpr std::size_t kMaxHttpHeaderBytes = 16384u;
static constexpr std::size_t kMaxHttpBodyBytes   = 128ull << 20; // 128 MiB hard cap (640x352 5s loop request is ~6.4 MiB)

enum class HttpReadStatus {
    kOk = 0,
    kClosed = 1,
    kBadRequest = 2,
    kPayloadTooLarge = 3,
};

bool ascii_iequals_prefix(const char * s, std::size_t avail, const char * lit) noexcept {
    std::size_t i = 0;
    for (; lit[i] != '\0'; ++i) {
        if (i >= avail) return false;
        char c = s[i];
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if (c != lit[i]) return false;
    }
    return true;
}

HttpReadStatus read_http_request(
    int                         fd,
    std::string &               method,
    std::string &               path,
    std::vector<std::uint8_t> & body
) noexcept {
    std::string raw_hdr;
    raw_hdr.reserve(512u);
    bool hdr_done = false;
    char ch = 0;
    while (raw_hdr.size() < kMaxHttpHeaderBytes) {
        ssize_t n = ::recv(fd, &ch, 1, 0);
        if (n <= 0) return raw_hdr.empty() ? HttpReadStatus::kClosed : HttpReadStatus::kBadRequest;
        raw_hdr.push_back(ch);
        const std::size_t sz = raw_hdr.size();
        if (sz >= 4 &&
            raw_hdr[sz - 4] == '\r' && raw_hdr[sz - 3] == '\n' &&
            raw_hdr[sz - 2] == '\r' && raw_hdr[sz - 1] == '\n') {
            hdr_done = true;
            break;
        }
    }
    if (!hdr_done) return HttpReadStatus::kBadRequest;

    std::size_t sp1 = raw_hdr.find(' ');
    if (sp1 == std::string::npos) return HttpReadStatus::kBadRequest;
    std::size_t sp2 = raw_hdr.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return HttpReadStatus::kBadRequest;
    method = raw_hdr.substr(0, sp1);
    path   = raw_hdr.substr(sp1 + 1, sp2 - (sp1 + 1));

    std::size_t content_len = 0;
    bool seen_cl = false;
    std::size_t line_pos = raw_hdr.find("\r\n");
    while (line_pos != std::string::npos && line_pos + 2u < raw_hdr.size()) {
        const std::size_t ls = line_pos + 2u;
        const std::size_t le = raw_hdr.find("\r\n", ls);
        if (le == std::string::npos || le == ls) break;
        const std::size_t llen = le - ls;
        if (ascii_iequals_prefix(raw_hdr.c_str() + ls, llen, "content-length:")) {
            std::size_t vp = ls + 15u;
            while (vp < le && (raw_hdr[vp] == ' ' || raw_hdr[vp] == '\t')) ++vp;
            if (vp >= le || raw_hdr[vp] < '0' || raw_hdr[vp] > '9') {
                return HttpReadStatus::kBadRequest;
            }
            errno = 0;
            char * endp = nullptr;
            const unsigned long long parsed = std::strtoull(raw_hdr.c_str() + vp, &endp, 10);
            std::size_t ep = static_cast<std::size_t>(endp - raw_hdr.c_str());
            while (ep < le && (raw_hdr[ep] == ' ' || raw_hdr[ep] == '\t')) ++ep;
            if (ep != le) return HttpReadStatus::kBadRequest;
            if (errno == ERANGE || parsed > static_cast<unsigned long long>(kMaxHttpBodyBytes)) {
                return HttpReadStatus::kPayloadTooLarge;
            }
            if (seen_cl && static_cast<std::size_t>(parsed) != content_len) {
                return HttpReadStatus::kBadRequest;
            }
            content_len = static_cast<std::size_t>(parsed);
            seen_cl = true;
        }
        line_pos = le;
    }

    body.resize(content_len);
    if (content_len > 0 && !magi2::socket_read_all(fd, body.data(), content_len)) {
        return HttpReadStatus::kClosed;
    }
    return HttpReadStatus::kOk;
}

bool execute_single_step(
    magi2::Magi2Engine &       engine,
    magi2::DualTailRpcClient & tail_rpc,
    const ServerConfig &       cfg,
    std::uint32_t              session_id,
    std::uint32_t              step_idx,
    bool                       send_session_init,
    int                        wire_dtype,
    const float *              x_seq,
    const float *              text_rows,
    const float *              coords_seq,
    std::uint32_t              coord_cols,
    const std::int32_t *       mod_seq,
    const float *              time_seq,
    std::uint32_t              time_dim,
    std::uint32_t              total,
    std::uint32_t              valid,
    std::vector<float> &       out_velocity
) noexcept {
    magi2::ForwardContext ctx;
    std::vector<float> cpu_fallback;
    float * streams_ptr = engine.acquire_streams_ptr(total, cpu_fallback);
    if (!streams_ptr) return false;

    if (engine.is_tp2()) {
        if (!tail_rpc.is_connected()) {
            if (cfg.peer_host.empty() || !tail_rpc.connect_peer(cfg.peer_host, cfg.peer_port)) {
                return false;
            }
            g_peer_connected.store(true);
        }
        const std::size_t x_b   = static_cast<std::size_t>(total) * 64u * sizeof(float);
        const std::size_t n_txt = [&]() {
            std::size_t cnt = 0;
            for (std::uint32_t i = 0; i < total; ++i) if (mod_seq[i] == MAGI2_MOD_TEXT) ++cnt;
            return cnt;
        }();
        const std::size_t txt_b = n_txt * engine.header().text_in_channels * sizeof(float);
        const std::size_t crd_b = static_cast<std::size_t>(total) * coord_cols * sizeof(float);
        const std::size_t mod_b = static_cast<std::size_t>(total) * sizeof(std::int32_t);
        const std::size_t tim_b = static_cast<std::size_t>(total) * time_dim * sizeof(float);
        std::vector<std::uint8_t> pkt(x_b + txt_b + crd_b + mod_b + tim_b);
        std::uint8_t * wp = pkt.data();
        std::memcpy(wp, x_seq, x_b);      wp += x_b;
        std::memcpy(wp, text_rows, txt_b); wp += txt_b;
        std::memcpy(wp, coords_seq, crd_b); wp += crd_b;
        std::memcpy(wp, mod_seq, mod_b);  wp += mod_b;
        std::memcpy(wp, time_seq, tim_b);
        if (!tail_rpc.begin_tp_step(session_id, step_idx, wire_dtype, total, valid,
                                    static_cast<std::uint32_t>(n_txt), coord_cols, time_dim,
                                    pkt.data(), pkt.size())) {
            return false;
        }
        engine.set_tp_comm(tail_rpc.make_tp_comm(wire_dtype));
        const bool ok_local =
            engine.run_pre_adapter_and_sort_ptr(
                x_seq, text_rows, coords_seq, coord_cols, mod_seq, time_seq, time_dim,
                total, valid, ctx, streams_ptr) &&
            engine.run_owned_layers_ptr(ctx, streams_ptr) &&
            engine.run_unsort_and_post_adapter_ptr(ctx, streams_ptr, mod_seq, out_velocity);
        engine.set_tp_comm(magi2::TpCommChannel{});
        std::uint32_t peer_us = 0u;
        const bool ok_peer = ok_local && tail_rpc.finish_tp_call(&peer_us);
        if (!ok_local || !ok_peer) {
            tail_rpc.disconnect();
            g_peer_connected.store(false);
        }
        if (ok_local && ok_peer) {
            g_tail_last_compute_us.store(peer_us);
            g_tail_steps_completed.store(step_idx + 1u);
        }
        return ok_local && ok_peer;
    }

    if (!engine.run_pre_adapter_and_sort_ptr(
            x_seq, text_rows, coords_seq, coord_cols, mod_seq, time_seq, time_dim,
            total, valid, ctx, streams_ptr)) {
        return false;
    }
    if (!engine.run_owned_layers_ptr(ctx, streams_ptr)) {
        return false;
    }
    if (engine.header().role == MAGI2_ROLE_STANDALONE) {
        return engine.run_unsort_and_post_adapter_ptr(ctx, streams_ptr, mod_seq, out_velocity);
    }
    if (!tail_rpc.is_connected()) {
        if (cfg.peer_host.empty() || !tail_rpc.connect_peer(cfg.peer_host, cfg.peer_port)) {
            return false;
        }
        g_peer_connected.store(true);
    }
    if (send_session_init) {
        if (!tail_rpc.init_session(session_id, ctx, engine.header().head_dim)) {
            return false;
        }
    }
    const std::uint32_t W = engine.header().num_streams * engine.header().hidden_size;
    return tail_rpc.forward_tail_ptr(
        session_id, step_idx, wire_dtype, total, valid, W, streams_ptr, out_velocity);
}

void handle_http_client(
    int                        client_fd,
    int                        listen_http_fd,
    magi2::Magi2Engine &       engine,
    magi2::DualTailRpcClient & tail_rpc,
    const ServerConfig &       cfg
) noexcept {
    magi2::enable_tcp_nodelay(client_fd);
    std::string method, path;
    std::vector<std::uint8_t> body;
    const HttpReadStatus rd_st = read_http_request(client_fd, method, path, body);
    if (rd_st != HttpReadStatus::kOk) {
        if (rd_st == HttpReadStatus::kPayloadTooLarge) {
            const char * msg = "{\"error\":\"content_length_exceeds_128mib_limit\"}\n";
            send_http_response(client_fd, 413, "Payload Too Large", "application/json", msg, std::strlen(msg));
        } else if (rd_st == HttpReadStatus::kBadRequest) {
            const char * msg = "{\"error\":\"bad_http_request\"}\n";
            send_http_response(client_fd, 400, "Bad Request", "application/json", msg, std::strlen(msg));
        }
        ::close(client_fd);
        return;
    }

    if (method == "GET" && path == "/health") {
        if ((cfg.role == "head" || cfg.role == "tp0") && !g_peer_connected.load() && !cfg.peer_host.empty()) {
            if (g_infer_mtx.try_lock()) {
                if (!tail_rpc.is_connected() && tail_rpc.connect_peer(cfg.peer_host, cfg.peer_port)) {
                    g_peer_connected.store(true);
                } else if (tail_rpc.is_connected()) {
                    g_peer_connected.store(true);
                }
                g_infer_mtx.unlock();
            }
        }
        char json[6144];
        const auto & hdr   = engine.header();
        const auto & bud   = engine.budget();
        const auto & vk    = engine.vulkan_info();
        const auto   prof  = engine.last_v5_profile();
        const auto   gprof = engine.last_gpu_profile();
        int len = std::snprintf(
            json, sizeof(json),
            "{\n"
            "  \"status\": \"%s\",\n"
            "  \"title_id\": \"PPSA99196\",\n"
            "  \"model_id\": \"sand-ai/MAGI-2\",\n"
            "  \"role\": \"%s\",\n"
            "  \"runtime_dir\": \"%s\",\n"
            "  \"tp_degree\": %u,\n"
            "  \"tp_rank\": %u,\n"
            "  \"http_port\": %d,\n"
            "  \"dual_rpc_port\": %d,\n"
            "  \"layer_start\": %u,\n"
            "  \"layer_end_inclusive\": %u,\n"
            "  \"dmd2_lora_fused\": %s,\n"
            "  \"peer_connected\": %s,\n"
            "  \"direct_ram_banks\": %u,\n"
            "  \"resident_trunk_bytes\": %llu,\n"
            "  \"gpu_workspace_bytes\": %llu,\n"
            "  \"device_local_heap_bytes\": %llu,\n"
            "  \"moe_unpack_banks\": %u,\n"
            "  \"moe_rings\": %u,\n"
            "  \"fast_workspace_tokens\": %u,\n"
            "  \"max_sequence_tokens\": %u,\n"
            "  \"within_ps5_memory_floors\": %s,\n"
            "  \"vulkan_initialized\": %s,\n"
            "  \"vulkan_device\": \"%s\",\n"
            "  \"gpu_timestamps\": %s,\n"
            "  \"moe_o_direct_layers\": %u,\n"
            "  \"moe_first_direct_errno\": %d,\n"
            "  \"moe_stripes_ready\": %s,\n"
            "  \"moe_stripes_o_direct\": %s,\n"
            "  \"moe_stripes_o_direct_count\": %u,\n"
            "  \"stripe_build_progress\": %u,\n"
            "  \"active_step\": %u,\n"
            "  \"active_layer\": %u,\n"
            "  \"tail_last_compute_us\": %u,\n"
            "  \"tail_steps_completed\": %u,\n"
            "  \"v5_last_step_profile\": {\n"
            "    \"layers\": %u,\n"
            "    \"tr1_rs_gpu_us\": %llu,\n"
            "    \"tr1_rs_wait_us\": %llu,\n"
            "    \"tr1_ag_gpu_us\": %llu,\n"
            "    \"tr1_ag_wait_us\": %llu,\n"
            "    \"tr2_rs_gpu_us\": %llu,\n"
            "    \"tr2_rs_wait_us\": %llu,\n"
            "    \"tr2_ag_gpu_us\": %llu,\n"
            "    \"tr2_ag_wait_us\": %llu,\n"
            "    \"nvme_wait_us\": %llu,\n"
            "    \"nvme_both_idle_us\": %llu\n"
            "  },\n"
            "  \"gpu_kernel_profile\": {\n"
            "    \"cb_submits\": %u,\n"
            "    \"dispatches\": %u,\n"
            "    \"cb_active_us\": %llu,\n"
            "    \"kernel_sum_us\": %llu,\n"
            "    \"barrier_ovh_us\": %llu,\n"
            "    \"inter_cb_gap_us\": %llu,\n"
            "    \"attn_us\": %llu,\n"
            "    \"moe_gemm_us\": %llu,\n"
            "    \"trunk_gemm_us\": %llu,\n"
            "    \"moe_unpack_us\": %llu,\n"
            "    \"trunk_unpack_us\": %llu,\n"
            "    \"mhc_norm_rot_us\": %llu,\n"
            "    \"router_misc_us\": %llu,\n"
            "    \"wire_comm_us\": %llu,\n"
            "    \"trk_qkv_us\": %llu,\n"
            "    \"trk_attn_prj_us\": %llu,\n"
            "    \"trk_split_us\": %llu,\n"
            "    \"trk_merge_us\": %llu,\n"
            "    \"trk_shared_gu_us\": %llu,\n"
            "    \"trk_shared_dn_us\": %llu,\n"
            "    \"trk_mod_gu_us\": %llu,\n"
            "    \"trk_mod_dn_us\": %llu,\n"
            "    \"trk_dense_gu_us\": %llu,\n"
            "    \"trk_dense_dn_us\": %llu,\n"
            "    \"trk_router_gate_us\": %llu,\n"
            "    \"moe_gu_us\": %llu,\n"
            "    \"moe_dn_us\": %llu,\n"
            "    \"attn_p0_us\": %llu,\n"
            "    \"attn_main_us\": %llu\n"
            "  },\n"
            "  \"last_error\": \"%s\"\n"
            "}\n",
            engine.is_loaded() ? "ok" : "error",
            cfg.role.c_str(),
            engine.runtime_dir().c_str(),
            static_cast<unsigned>(hdr.tp_degree ? hdr.tp_degree : 1u),
            static_cast<unsigned>(hdr.tp_rank),
            cfg.http_port,
            cfg.rpc_port,
            hdr.layer_start,
            hdr.layer_end_inclusive,
            hdr.dmd2_lora_fused ? "true" : "false",
            g_peer_connected.load() ? "true" : "false",
            bud.direct_ram_banks,
            static_cast<unsigned long long>(bud.resident_trunk_bytes),
            static_cast<unsigned long long>(bud.activation_bytes),
            static_cast<unsigned long long>(engine.device_local_heap_bytes()),
            engine.moe_unpack_banks(),
            engine.moe_rings(),
            engine.fast_workspace_tokens(),
            engine.max_sequence_tokens(),
            bud.within_ps5_limits ? "true" : "false",
            vk.initialized ? "true" : "false",
            vk.device_name,
            vk.gpu_timestamps ? "true" : "false",
            engine.moe_o_direct_layer_count(),
            engine.moe_first_direct_errno(),
            engine.has_moe_stripes() ? "true" : "false",
            engine.moe_stripes_o_direct() ? "true" : "false",
            engine.moe_stripes_o_direct_count(),
            engine.stripe_build_progress(),
            g_active_step.load(std::memory_order_relaxed),
            g_active_layer.load(std::memory_order_relaxed),
            g_tail_last_compute_us.load(std::memory_order_relaxed),
            g_tail_steps_completed.load(std::memory_order_relaxed),
            prof.layers,
            static_cast<unsigned long long>(prof.tr1_rs_gpu_us),
            static_cast<unsigned long long>(prof.tr1_rs_wait_us),
            static_cast<unsigned long long>(prof.tr1_ag_gpu_us),
            static_cast<unsigned long long>(prof.tr1_ag_wait_us),
            static_cast<unsigned long long>(prof.tr2_rs_gpu_us),
            static_cast<unsigned long long>(prof.tr2_rs_wait_us),
            static_cast<unsigned long long>(prof.tr2_ag_gpu_us),
            static_cast<unsigned long long>(prof.tr2_ag_wait_us),
            static_cast<unsigned long long>(prof.nvme_wait_us),
            static_cast<unsigned long long>(prof.nvme_both_idle_us),
            gprof.cb_submits,
            gprof.dispatches,
            static_cast<unsigned long long>(gprof.cb_active_us),
            static_cast<unsigned long long>(gprof.kernel_sum_us),
            static_cast<unsigned long long>(gprof.barrier_ovh_us),
            static_cast<unsigned long long>(gprof.inter_cb_gap_us),
            static_cast<unsigned long long>(gprof.cat_us[magi2::kGpuCatAttn]),
            static_cast<unsigned long long>(gprof.cat_us[magi2::kGpuCatMoeGemm]),
            static_cast<unsigned long long>(gprof.cat_us[magi2::kGpuCatTrunkGemm]),
            static_cast<unsigned long long>(gprof.cat_us[magi2::kGpuCatMoeUnpack]),
            static_cast<unsigned long long>(gprof.cat_us[magi2::kGpuCatTrunkUnpack]),
            static_cast<unsigned long long>(gprof.cat_us[magi2::kGpuCatMhcNormRot]),
            static_cast<unsigned long long>(gprof.cat_us[magi2::kGpuCatRouterMisc]),
            static_cast<unsigned long long>(gprof.cat_us[magi2::kGpuCatWireComm]),
            static_cast<unsigned long long>(gprof.sub_us[magi2::kGpuSubTrkQkv]),
            static_cast<unsigned long long>(gprof.sub_us[magi2::kGpuSubTrkAttnPrj]),
            static_cast<unsigned long long>(gprof.sub_us[magi2::kGpuSubTrkSplit]),
            static_cast<unsigned long long>(gprof.sub_us[magi2::kGpuSubTrkMerge]),
            static_cast<unsigned long long>(gprof.sub_us[magi2::kGpuSubTrkSharedGu]),
            static_cast<unsigned long long>(gprof.sub_us[magi2::kGpuSubTrkSharedDn]),
            static_cast<unsigned long long>(gprof.sub_us[magi2::kGpuSubTrkModGu]),
            static_cast<unsigned long long>(gprof.sub_us[magi2::kGpuSubTrkModDn]),
            static_cast<unsigned long long>(gprof.sub_us[magi2::kGpuSubTrkDenseGu]),
            static_cast<unsigned long long>(gprof.sub_us[magi2::kGpuSubTrkDenseDn]),
            static_cast<unsigned long long>(gprof.sub_us[magi2::kGpuSubTrkRouterGate]),
            static_cast<unsigned long long>(gprof.sub_us[magi2::kGpuSubMoeGu]),
            static_cast<unsigned long long>(gprof.sub_us[magi2::kGpuSubMoeDn]),
            static_cast<unsigned long long>(gprof.sub_us[magi2::kGpuSubAttnPass0]),
            static_cast<unsigned long long>(gprof.sub_us[magi2::kGpuSubAttnMain]),
            engine.last_error());
        send_http_response(client_fd, 200, "OK", "application/json", json, static_cast<std::size_t>(len));
        ::close(client_fd);
        return;
    }

    if (method == "POST" && path == "/v1/magi2/warmup") {
        std::lock_guard<std::mutex> infer_lk(g_infer_mtx);
        std::uint32_t req_T = 16000u;
        if (body.size() >= sizeof(std::uint32_t)) {
            std::memcpy(&req_T, body.data(), sizeof(std::uint32_t));
            if (req_T == 0u || req_T > 262144u) req_T = 16000u;
        }
        bool peer_ok = true;
        if (engine.is_tp2()) {
            if (!tail_rpc.is_connected() && !cfg.peer_host.empty()) {
                if (tail_rpc.connect_peer(cfg.peer_host, cfg.peer_port)) {
                    g_peer_connected.store(true);
                }
            }
            if (tail_rpc.is_connected()) {
                peer_ok = tail_rpc.warmup_peer_io(req_T);
            }
        }
        const bool loc_ok = engine.warmup_for_step(req_T);
        const bool ok = loc_ok && peer_ok;
        char json[160];
        const int len = std::snprintf(
            json, sizeof(json),
            "{\"status\":\"%s\",\"tokens\":%u,\"peer_warmed\":%s}\n",
            ok ? "ok" : "error", req_T, peer_ok ? "true" : "false");
        send_http_response(client_fd, ok ? 200 : 500, ok ? "OK" : "Internal Server Error",
                           "application/json", json, static_cast<std::size_t>(len > 0 ? len : 0));
        ::close(client_fd);
        return;
    }

    if (method == "POST" && path == "/v1/magi2/bench_nvme") {
        std::lock_guard<std::mutex> infer_lk(g_infer_mtx);
        const double rd_mbs = engine.benchmark_nvme_read_mib_s(8u);
        char json[384];
        const int len = std::snprintf(
            json, sizeof(json),
            "{\n"
            "  \"status\": \"%s\",\n"
            "  \"moe_o_direct_layers\": %u,\n"
            "  \"moe_first_direct_errno\": %d,\n"
            "  \"cold_read_mib_per_s\": %.2f\n"
            "}\n",
            rd_mbs > 0.0 ? "ok" : "error",
            engine.moe_o_direct_layer_count(),
            engine.moe_first_direct_errno(),
            rd_mbs);
        send_http_response(client_fd, rd_mbs > 0.0 ? 200 : 500, rd_mbs > 0.0 ? "OK" : "Internal Server Error",
                           "application/json", json, static_cast<std::size_t>(len > 0 ? len : 0));
        ::close(client_fd);
        return;
    }

    if (method == "POST" && path == "/v1/magi2/build_stripes") {
        std::lock_guard<std::mutex> infer_lk(g_infer_mtx);
        double wr_mbs = 0.0, rd_mbs = 0.0;
        const bool ok = engine.build_and_activate_stripes(&wr_mbs, &rd_mbs);
        char json[512];
        const int len = std::snprintf(
            json, sizeof(json),
            "{\n"
            "  \"status\": \"%s\",\n"
            "  \"moe_stripes_ready\": %s,\n"
            "  \"moe_stripes_o_direct\": %s,\n"
            "  \"o_direct_stripes\": %u,\n"
            "  \"write_mib_per_s\": %.2f,\n"
            "  \"cold_read_mib_per_s\": %.2f,\n"
            "  \"last_error\": \"%s\"\n"
            "}\n",
            ok ? "ok" : "error",
            engine.has_moe_stripes() ? "true" : "false",
            engine.moe_stripes_o_direct() ? "true" : "false",
            engine.moe_stripes_o_direct_count(),
            wr_mbs,
            rd_mbs,
            engine.last_error());
        send_http_response(client_fd, ok ? 200 : 500, ok ? "OK" : "Internal Server Error",
                           "application/json", json, static_cast<std::size_t>(len > 0 ? len : 0));
        ::close(client_fd);
        return;
    }

    if (method == "POST" && path == "/v1/magi2/shutdown") {
        g_shutdown_requested.store(true);
        const char * msg = "{\"status\":\"shutting_down\"}\n";
        send_http_response(client_fd, 200, "OK", "application/json", msg, std::strlen(msg));
        ::close(client_fd);
        if (listen_http_fd >= 0) {
            (void)::shutdown(listen_http_fd, SHUT_RDWR);
        }
        return;
    }

    if (method == "POST" && path == "/v1/magi2/denoise_step") {
        std::lock_guard<std::mutex> infer_lk(g_infer_mtx);
        if (body.size() < sizeof(StepWireHeader)) {
            send_http_response(client_fd, 400, "Bad Request", "text/plain", "short header", 12);
            ::close(client_fd);
            return;
        }
        StepWireHeader sh{};
        std::memcpy(&sh, body.data(), sizeof(sh));
        if (std::memcmp(sh.magic, "MG2S", 4) != 0 || sh.total == 0u || sh.total > 262144u ||
            sh.valid > sh.total || sh.n_text_rows > 65536u || sh.coord_cols > 32u || sh.time_dim > 256u) {
            send_http_response(client_fd, 400, "Bad Request", "text/plain", "bad magic", 9);
            ::close(client_fd);
            return;
        }
        const std::size_t x_b   = static_cast<std::size_t>(sh.total) * 64u * sizeof(float);
        const std::size_t txt_b = static_cast<std::size_t>(sh.n_text_rows) * engine.header().text_in_channels * sizeof(float);
        const std::size_t crd_b = static_cast<std::size_t>(sh.total) * sh.coord_cols * sizeof(float);
        const std::size_t mod_b = static_cast<std::size_t>(sh.total) * sizeof(std::int32_t);
        const std::size_t tim_b = static_cast<std::size_t>(sh.total) * sh.time_dim * sizeof(float);
        if (body.size() != sizeof(sh) + x_b + txt_b + crd_b + mod_b + tim_b) {
            send_http_response(client_fd, 400, "Bad Request", "text/plain", "size mismatch", 13);
            ::close(client_fd);
            return;
        }
        const std::uint8_t * p = body.data() + sizeof(sh);
        const auto * x_seq      = reinterpret_cast<const float *>(p);        p += x_b;
        const auto * text_rows  = reinterpret_cast<const float *>(p);        p += txt_b;
        const auto * coords_seq = reinterpret_cast<const float *>(p);        p += crd_b;
        const auto * mod_seq    = reinterpret_cast<const std::int32_t *>(p); p += mod_b;
        const auto * time_seq   = reinterpret_cast<const float *>(p);        p += tim_b;

        std::vector<float> vel;
        const bool ok = execute_single_step(
            engine, tail_rpc, cfg, sh.session_id, sh.step_index, true,
            static_cast<int>(sh.wire_dtype), x_seq, text_rows, coords_seq, sh.coord_cols,
            mod_seq, time_seq, sh.time_dim, sh.total, sh.valid, vel);
        if (!ok) {
            send_http_response(client_fd, 500, "Internal Server Error", "text/plain", "step failed", 11);
        } else {
            send_http_response(
                client_fd, 200, "OK", "application/octet-stream", vel.data(), vel.size() * sizeof(float));
        }
        ::close(client_fd);
        return;
    }

    if (method == "POST" && path == "/v1/magi2/denoise_loop") {
        std::lock_guard<std::mutex> infer_lk(g_infer_mtx);
        if (body.size() < sizeof(LoopWireHeader)) {
            send_http_response(client_fd, 400, "Bad Request", "text/plain", "short header", 12);
            ::close(client_fd);
            return;
        }
        LoopWireHeader lh{};
        std::memcpy(&lh, body.data(), sizeof(lh));
        if (std::memcmp(lh.magic, "MG2L", 4) != 0 || lh.steps == 0 || lh.steps > 256u ||
            lh.video_t_frames == 0 || lh.total == 0u || lh.total > 262144u || lh.valid > lh.total ||
            lh.video_tokens > lh.total || lh.audio_tokens > lh.total ||
            lh.n_text_rows > 65536u || lh.coord_cols > 32u) {
            send_http_response(client_fd, 400, "Bad Request", "text/plain", "bad loop header", 15);
            ::close(client_fd);
            return;
        }
        const std::uint32_t vc = engine.header().video_in_channels;
        const std::uint32_t ac = engine.header().audio_in_channels;
        const std::uint32_t tc = engine.header().text_in_channels;
        const std::uint32_t hw = lh.video_tokens / lh.video_t_frames;

        const auto rtf          = magi2::LoopRuntimeTradeoffFlags::decode(lh.has_first_frame);
        const bool has_ff       = rtf.has_first_frame;
        const std::size_t sx_b  = static_cast<std::size_t>(lh.total) * 64u * sizeof(float);
        const std::size_t vi_b  = static_cast<std::size_t>(lh.video_tokens) * vc * sizeof(float);
        const std::size_t ai_b  = static_cast<std::size_t>(lh.audio_tokens) * ac * sizeof(float);
        const std::size_t ff_b  = has_ff ? (static_cast<std::size_t>(hw) * vc * sizeof(float)) : 0u;
        const std::size_t txt_b = static_cast<std::size_t>(lh.n_text_rows) * tc * sizeof(float);
        const std::size_t crd_b = static_cast<std::size_t>(lh.total) * lh.coord_cols * sizeof(float);
        const std::size_t mod_b = static_cast<std::size_t>(lh.total) * sizeof(std::int32_t);
        if (body.size() != sizeof(lh) + sx_b + vi_b + ai_b + ff_b + txt_b + crd_b + mod_b) {
            send_http_response(client_fd, 400, "Bad Request", "text/plain", "loop size mismatch", 18);
            ::close(client_fd);
            return;
        }

        const std::uint8_t * p = body.data() + sizeof(lh);
        const auto * static_x   = reinterpret_cast<const float *>(p);        p += sx_b;
        const auto * vid_init   = reinterpret_cast<const float *>(p);        p += vi_b;
        const auto * aud_init   = reinterpret_cast<const float *>(p);        p += ai_b;
        const auto * ff_tok     = has_ff ? reinterpret_cast<const float *>(p) : nullptr; p += ff_b;
        const auto * text_rows  = reinterpret_cast<const float *>(p);        p += txt_b;
        const auto * coords_seq = reinterpret_cast<const float *>(p);        p += crd_b;
        const auto * mod_seq    = reinterpret_cast<const std::int32_t *>(p); p += mod_b;

        std::vector<float> video(vid_init, vid_init + static_cast<std::size_t>(lh.video_tokens) * vc);
        std::vector<float> audio(aud_init, aud_init + static_cast<std::size_t>(lh.audio_tokens) * ac);
        std::vector<float> x_step(static_cast<std::size_t>(lh.total) * 64u);
        std::vector<float> raw_t(lh.total, 0.0f);
        std::vector<float> time_feat(static_cast<std::size_t>(lh.total) * 64u);
        std::vector<float> vel;
        const std::uint32_t out_dim = std::max(vc, ac);

        auto hold_first_frame = [&]() {
            if (ff_tok) {
                std::memcpy(video.data(), ff_tok, static_cast<std::size_t>(hw) * vc * sizeof(float));
            }
        };

        bool ok = true;
        g_tail_steps_completed.store(0u);
        if (engine.is_tp2()) {
            std::vector<float> cpu_fb;
            if (!engine.acquire_streams_ptr(lh.total, cpu_fb)) {
                ok = false;
            }
            if (ok && !tail_rpc.is_connected()) {
                if (cfg.peer_host.empty() || !tail_rpc.connect_peer(cfg.peer_host, cfg.peer_port)) {
                    ok = false;
                } else {
                    g_peer_connected.store(true);
                }
            }
            if (ok && !tail_rpc.begin_tp_loop(lh.session_id, static_cast<int>(lh.wire_dtype),
                                              lh.total, lh.valid, body.data(), body.size())) {
                ok = false;
            }
            if (ok) {
                engine.set_tp_comm(tail_rpc.make_tp_comm(static_cast<int>(lh.wire_dtype)));
                magi2::ForwardContext ctx;
                for (std::uint32_t step = 0; step < lh.steps; ++step) {
                    g_active_step.store(step + 1u, std::memory_order_relaxed);
                    const auto st0 = std::chrono::steady_clock::now();
                    const float t_cur  = 1.0f - static_cast<float>(step) / static_cast<float>(lh.steps);
                    const float t_next = 1.0f - static_cast<float>(step + 1u) / static_cast<float>(lh.steps);
                    const float vt_cur  = shift_schedule(t_cur, lh.video_shift);
                    const float vt_next = shift_schedule(t_next, lh.video_shift);
                    const float at_cur  = shift_schedule(t_cur, lh.audio_shift);
                    const float at_next = shift_schedule(t_next, lh.audio_shift);

                    hold_first_frame();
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
                    magi2::compute_sinusoidal_time_1d(raw_t.data(), lh.total, lh.valid, 64u, time_feat.data());

                    float * streams_ptr = engine.acquire_streams_ptr(lh.total, cpu_fb);
                    if (!streams_ptr ||
                        !engine.run_pre_adapter_and_sort_ptr(
                            x_step.data(), text_rows, coords_seq, lh.coord_cols, mod_seq,
                            time_feat.data(), 64u, lh.total, lh.valid, ctx, streams_ptr)) {
                        ok = false;
                        break;
                    }
                    ctx.use_spark_step = (rtf.spark_early_steps > 0u)
                        ? (step < rtf.spark_early_steps)
                        : (rtf.legacy_spark && (lh.steps >= 3u && step >= (lh.steps + 4u) / 5u));
                    ctx.force_q8_wire_step  = (lh.steps >= 2u && (step + 1u == lh.steps));
                    ctx.fast_edge_wire_step = (rtf.fast_edge_steps > 0u && step < rtf.fast_edge_steps && !ctx.force_q8_wire_step);
                    ctx.q8_landing_tail     = rtf.q8_landing_tail;
                    ctx.use_fast_gemm       = rtf.use_fast_gemm;
                    ctx.profile_kernels     = rtf.profile_kernels;
                    ctx.compact_q4_scale    = rtf.compact_q4_scale;
                    ctx.use_nf3_wire_step   = (rtf.nf3_early_steps > 0u && step < rtf.nf3_early_steps && !ctx.force_q8_wire_step);
                    ctx.nf3_partial_landing = (ctx.force_q8_wire_step && rtf.nf3_early_steps >= lh.steps);
                    if (rtf.video_early_steps > 0u && step < rtf.video_early_steps &&
                        rtf.video_early_topk >= 2u && rtf.video_early_topk < 8u) {
                        ctx.use_moe_prune_step = true;
                        ctx.moe_video_topk     = rtf.video_early_topk;
                    } else {
                        ctx.use_moe_prune_step = false;
                        ctx.moe_video_topk     = 0u;
                    }
                    if (!engine.run_owned_layers_ptr(ctx, streams_ptr) ||
                        !engine.run_unsort_and_post_adapter_ptr(ctx, streams_ptr, mod_seq, vel)) {
                        ok = false;
                        break;
                    }

                    const float dt_v = vt_cur - vt_next;
                    const float dt_a = at_cur - at_next;
                    for (std::uint32_t i = 0; i < lh.video_tokens; ++i) {
                        const float * vr = vel.data() + static_cast<std::size_t>(i) * out_dim;
                        float * dst = video.data() + static_cast<std::size_t>(i) * vc;
                        for (std::uint32_t c = 0; c < vc; ++c) dst[c] -= vr[c] * dt_v;
                    }
                    hold_first_frame();
                    for (std::uint32_t i = 0; i < lh.audio_tokens; ++i) {
                        const float * ar = vel.data() + static_cast<std::size_t>(lh.video_tokens + i) * out_dim;
                        float * dst = audio.data() + static_cast<std::size_t>(i) * ac;
                        for (std::uint32_t c = 0; c < ac; ++c) dst[c] -= ar[c] * dt_a;
                    }
                    const auto step_us = static_cast<std::uint32_t>(
                        std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - st0).count());
                    g_tail_last_compute_us.store(step_us, std::memory_order_relaxed);
                    g_tail_steps_completed.store(step + 1u, std::memory_order_relaxed);
                }
                engine.set_tp_comm(magi2::TpCommChannel{});
                std::uint32_t peer_us = 0u;
                if (ok && !tail_rpc.finish_tp_call(&peer_us)) ok = false;
                if (!ok) {
                    tail_rpc.disconnect();
                    g_peer_connected.store(false);
                }
            }
        } else {
            for (std::uint32_t step = 0; step < lh.steps; ++step) {
                g_active_step.store(step + 1u, std::memory_order_relaxed);
                const float t_cur  = 1.0f - static_cast<float>(step) / static_cast<float>(lh.steps);
                const float t_next = 1.0f - static_cast<float>(step + 1u) / static_cast<float>(lh.steps);
                const float vt_cur  = shift_schedule(t_cur, lh.video_shift);
                const float vt_next = shift_schedule(t_next, lh.video_shift);
                const float at_cur  = shift_schedule(t_cur, lh.audio_shift);
                const float at_next = shift_schedule(t_next, lh.audio_shift);

                hold_first_frame();
                std::memcpy(x_step.data(), static_x, sx_b);
                std::fill(raw_t.begin(), raw_t.end(), 0.0f);

                for (std::uint32_t i = 0; i < lh.video_tokens; ++i) {
                    std::memcpy(x_step.data() + static_cast<std::size_t>(i) * 64u,
                                video.data() + static_cast<std::size_t>(i) * vc,
                                vc * sizeof(float));
                    const std::uint32_t frame_idx = i / hw;
                    raw_t[i] = (ff_tok && frame_idx == 0u) ? 0.0f : vt_cur;
                }
                for (std::uint32_t i = 0; i < lh.audio_tokens; ++i) {
                    std::memcpy(x_step.data() + static_cast<std::size_t>(lh.video_tokens + i) * 64u,
                                audio.data() + static_cast<std::size_t>(i) * ac,
                                ac * sizeof(float));
                    raw_t[lh.video_tokens + i] = at_cur;
                }
                magi2::compute_sinusoidal_time_1d(raw_t.data(), lh.total, lh.valid, 64u, time_feat.data());

                if (!execute_single_step(
                        engine, tail_rpc, cfg, lh.session_id, step, step == 0u,
                        static_cast<int>(lh.wire_dtype), x_step.data(), text_rows, coords_seq,
                        lh.coord_cols, mod_seq, time_feat.data(), 64u, lh.total, lh.valid, vel)) {
                    ok = false;
                    break;
                }
                g_tail_last_compute_us.store(tail_rpc.last_tail_us(), std::memory_order_relaxed);
                g_tail_steps_completed.store(step + 1u, std::memory_order_relaxed);

                const float dt_v = vt_cur - vt_next;
                const float dt_a = at_cur - at_next;
                for (std::uint32_t i = 0; i < lh.video_tokens; ++i) {
                    const float * vr = vel.data() + static_cast<std::size_t>(i) * out_dim;
                    float * dst = video.data() + static_cast<std::size_t>(i) * vc;
                    for (std::uint32_t c = 0; c < vc; ++c) dst[c] -= vr[c] * dt_v;
                }
                hold_first_frame();
                for (std::uint32_t i = 0; i < lh.audio_tokens; ++i) {
                    const float * ar = vel.data() + static_cast<std::size_t>(lh.video_tokens + i) * out_dim;
                    float * dst = audio.data() + static_cast<std::size_t>(i) * ac;
                    for (std::uint32_t c = 0; c < ac; ++c) dst[c] -= ar[c] * dt_a;
                }
            }
        }
        g_active_step.store(0u, std::memory_order_relaxed);
        engine.release_transient_cpu_caches();
        std::vector<float>().swap(vel);
        std::vector<float>().swap(time_feat);
        std::vector<float>().swap(raw_t);
        std::vector<float>().swap(x_step);
        std::vector<std::uint8_t>().swap(body);

        if (!ok) {
            std::string err = std::string("loop failed: ") + engine.last_error();
            send_http_response(client_fd, 500, "Internal Server Error", "text/plain", err.c_str(), err.size());
        } else {
            const std::size_t vid_bytes   = video.size() * sizeof(float);
            const std::size_t aud_bytes   = audio.size() * sizeof(float);
            const std::size_t total_bytes = vid_bytes + aud_bytes;
            char hdr_buf[512];
            const int hlen = std::snprintf(
                hdr_buf, sizeof(hdr_buf),
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: application/octet-stream\r\n"
                "Content-Length: %zu\r\n"
                "Connection: close\r\n\r\n",
                total_bytes);
            if (hlen > 0 && magi2::socket_write_all(client_fd, hdr_buf, static_cast<std::size_t>(hlen))) {
                if (vid_bytes > 0u) (void)magi2::socket_write_all(client_fd, video.data(), vid_bytes);
                if (aud_bytes > 0u) (void)magi2::socket_write_all(client_fd, audio.data(), aud_bytes);
            }
        }
        ::close(client_fd);
        return;
    }

    send_http_response(client_fd, 404, "Not Found", "text/plain", "not found", 9);
    ::close(client_fd);
}

} // namespace

int main(int argc, char ** argv) {
    std::signal(SIGPIPE, SIG_IGN);

    ServerConfig cfg;
    try_load_role_json(cfg);

    for (int i = 1; i < argc; ++i) {
        const char * a = argv[i];
        if (std::strcmp(a, "--role") == 0 && i + 1 < argc) cfg.role = argv[++i];
        else if (std::strcmp(a, "--runtime-dir") == 0 && i + 1 < argc) cfg.runtime_dir = argv[++i];
        else if (std::strcmp(a, "--http-port") == 0 && i + 1 < argc) cfg.http_port = std::atoi(argv[++i]);
        else if (std::strcmp(a, "--rpc-port") == 0 && i + 1 < argc) cfg.rpc_port = std::atoi(argv[++i]);
        else if (std::strcmp(a, "--peer-host") == 0 && i + 1 < argc) cfg.peer_host = argv[++i];
        else if (std::strcmp(a, "--peer-port") == 0 && i + 1 < argc) cfg.peer_port = std::atoi(argv[++i]);
        else if (std::strcmp(a, "--wire-quant") == 0 && i + 1 < argc) {
            std::string w = argv[++i];
            if (w == "q4_hybrid") cfg.wire_dtype = MAGI2_DTYPE_Q4_HYBRID;
            else if (w == "q8_0") cfg.wire_dtype = MAGI2_DTYPE_Q8_0;
            else if (w == "f32") cfg.wire_dtype = MAGI2_DTYPE_F32;
            else if (w == "bf16") cfg.wire_dtype = MAGI2_DTYPE_BF16;
            else cfg.wire_dtype = MAGI2_DTYPE_Q4_0;
        } else if (std::strcmp(a, "--no-vulkan") == 0) {
            cfg.try_vulkan = false;
        }
    }

    // Heap-allocate Magi2Engine (~46 KiB including descriptor/timestamp tables) and DualTailRpcClient
    // so PS5 Orbis OS main()'s 64 KiB default thread stack stays nearly empty (< 1 KiB used).
    std::unique_ptr<magi2::Magi2Engine> engine_ptr(new (std::nothrow) magi2::Magi2Engine());
    if (!engine_ptr) {
        std::fprintf(stderr, "[PS5-MAGI-2] Failed to allocate Magi2Engine\n");
        return 1;
    }
    magi2::Magi2Engine & engine = *engine_ptr;
    if (!engine.load_runtime(cfg.runtime_dir, cfg.try_vulkan)) {
        std::fprintf(stderr, "[PS5-MAGI-2] Failed to load runtime from %s\n", cfg.runtime_dir.c_str());
        return 1;
    }

    engine.set_active_layer_counter(&g_active_layer);

    if (cfg.role == "auto") {
        if (engine.header().role == MAGI2_ROLE_HEAD) cfg.role = "head";
        else if (engine.header().role == MAGI2_ROLE_TAIL) cfg.role = "tail";
        else if (engine.header().role == MAGI2_ROLE_TP0) cfg.role = "tp0";
        else if (engine.header().role == MAGI2_ROLE_TP1) cfg.role = "tp1";
        else cfg.role = "standalone";
    }

    const bool serve_rpc_worker = (cfg.role == "tail" || cfg.role == "tp1" || engine.header().role == MAGI2_ROLE_TP1);

    std::printf(
        "[PS5-MAGI-2] Loaded Title PPSA99196 role=%s layers=[%u..%u] banks=%u trunk=%llu B http=:%d rpc=:%d\n",
        cfg.role.c_str(),
        engine.header().layer_start,
        engine.header().layer_end_inclusive,
        engine.budget().direct_ram_banks,
        static_cast<unsigned long long>(engine.budget().resident_trunk_bytes),
        cfg.http_port,
        cfg.rpc_port);
    std::fflush(stdout);

    int rpc_listen_fd = -1;
    pthread_t tail_rpc_tid{};
    bool tail_rpc_started = false;
    if (serve_rpc_worker) {
        rpc_listen_fd = create_listen_socket(cfg.rpc_port);
        if (rpc_listen_fd < 0) {
            std::fprintf(stderr, "[PS5-MAGI-2] Failed to bind Tail RPC port :%d\n", cfg.rpc_port);
            return 2;
        }
        tail_rpc_started = spawn_pthread_8m(&tail_rpc_tid, false, [&]() noexcept {
            while (!g_shutdown_requested.load()) {
                sockaddr_in caddr{};
                socklen_t clen = sizeof(caddr);
                int cfd = ::accept(rpc_listen_fd, reinterpret_cast<sockaddr *>(&caddr), &clen);
                if (cfd < 0) {
                    if (g_shutdown_requested.load()) break;
                    continue;
                }
                magi2::enable_tcp_nodelay(cfd);
                (void)magi2::serve_tail_rpc_connection(
                    cfd, engine, &g_tail_last_compute_us, &g_tail_steps_completed, rpc_listen_fd);
                ::close(cfd);
            }
        });
        if (!tail_rpc_started) {
            std::fprintf(stderr, "[PS5-MAGI-2] Failed to spawn 8 MiB Tail RPC worker thread\n");
            ::close(rpc_listen_fd);
            return 2;
        }
    }

    int http_fd = create_listen_socket(cfg.http_port);
    if (http_fd < 0) {
        std::fprintf(stderr, "[PS5-MAGI-2] Failed to bind HTTP port :%d\n", cfg.http_port);
        g_shutdown_requested.store(true);
        if (rpc_listen_fd >= 0) {
            ::shutdown(rpc_listen_fd, SHUT_RDWR);
            ::close(rpc_listen_fd);
        }
        if (tail_rpc_started) (void)::pthread_join(tail_rpc_tid, nullptr);
        return 3;
    }

    std::unique_ptr<magi2::DualTailRpcClient> tail_rpc_ptr(new (std::nothrow) magi2::DualTailRpcClient());
    if (!tail_rpc_ptr) {
        ::close(http_fd);
        return 3;
    }
    magi2::DualTailRpcClient & tail_rpc = *tail_rpc_ptr;
    // Persistent 2-worker 8 MiB-stack HTTP pool: serves concurrent /health polls alongside /denoise_loop
    // with ZERO per-request pthread_create calls or Orbis OS libthr Flexible-RAM stack-cache churn.
    std::mutex http_accept_mtx;
    auto http_worker_loop = [&]() noexcept {
        while (!g_shutdown_requested.load()) {
            int cfd = -1;
            {
                std::lock_guard<std::mutex> lk(http_accept_mtx);
                if (g_shutdown_requested.load()) break;
                sockaddr_in caddr{};
                socklen_t clen = sizeof(caddr);
                cfd = ::accept(http_fd, reinterpret_cast<sockaddr *>(&caddr), &clen);
            }
            if (cfd < 0) {
                if (errno == EINTR && !g_shutdown_requested.load()) continue;
                break;
            }
            handle_http_client(cfd, http_fd, engine, tail_rpc, cfg);
        }
    };
    pthread_t http_tids[2]{};
    bool http_started[2]{false, false};
    for (int wi = 0; wi < 2; ++wi) {
        http_started[wi] = spawn_pthread_8m(&http_tids[wi], false, http_worker_loop);
    }
    if (!http_started[0] && !http_started[1]) {
        http_worker_loop();
    } else {
        for (int wi = 0; wi < 2; ++wi) {
            if (http_started[wi]) (void)::pthread_join(http_tids[wi], nullptr);
        }
    }
    {
        std::lock_guard<std::mutex> wait_lk(g_infer_mtx);
    }

    ::close(http_fd);
    if (rpc_listen_fd >= 0) {
        ::shutdown(rpc_listen_fd, SHUT_RDWR);
        ::close(rpc_listen_fd);
    }
    if (tail_rpc_started) {
        (void)::pthread_join(tail_rpc_tid, nullptr);
    }
    return 0;
}
