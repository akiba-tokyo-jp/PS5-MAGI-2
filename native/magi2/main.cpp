// SPDX-License-Identifier: MIT
// PS5-MAGI-2 Native Dual-PS5 Server Entry Point (Title PPSA99196, HTTP :8090, Dual RPC :8091).
// Compiles cleanly under -std=c++20 -fno-exceptions -fno-rtti on PS5 prospero-clang18 & Linux.

#include "magi2_dual_rpc.hpp"
#include "magi2_engine.hpp"
#include "magi2_format.h"

#include <arpa/inet.h>
#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

std::atomic<bool>          g_shutdown_requested{false};
std::atomic<std::uint32_t> g_tail_last_compute_us{0u};
std::atomic<std::uint32_t> g_tail_steps_completed{0u};

struct ServerConfig {
    std::string role        = "auto"; // "head", "tail", "standalone", or "auto"
    std::string runtime_dir = "/data/magi2-runtime";
    int         http_port   = 8090;
    int         rpc_port    = 8091;
    std::string peer_host   = "";
    int         peer_port   = 8091;
    int         wire_dtype  = MAGI2_DTYPE_Q8_0;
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
    const char * dirs[2] = {"/data/magi2-runtime", "/app0/magi2-runtime"};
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
        if (wq == "q4_0") cfg.wire_dtype = MAGI2_DTYPE_Q4_0;
        else if (wq == "f32") cfg.wire_dtype = MAGI2_DTYPE_F32;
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

bool read_http_request(
    int                        fd,
    std::string &              method,
    std::string &              path,
    std::vector<std::uint8_t> & body
) noexcept {
    std::string raw_hdr;
    char ch = 0;
    while (raw_hdr.size() < 16384) {
        ssize_t n = ::recv(fd, &ch, 1, 0);
        if (n <= 0) return false;
        raw_hdr.push_back(ch);
        const std::size_t sz = raw_hdr.size();
        if (sz >= 4 &&
            raw_hdr[sz - 4] == '\r' && raw_hdr[sz - 3] == '\n' &&
            raw_hdr[sz - 2] == '\r' && raw_hdr[sz - 1] == '\n') {
            break;
        }
    }
    std::size_t sp1 = raw_hdr.find(' ');
    if (sp1 == std::string::npos) return false;
    std::size_t sp2 = raw_hdr.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    method = raw_hdr.substr(0, sp1);
    path   = raw_hdr.substr(sp1 + 1, sp2 - (sp1 + 1));

    std::size_t content_len = 0;
    const char * cl_keys[2] = {"Content-Length:", "content-length:"};
    for (const char * ck : cl_keys) {
        std::size_t p = raw_hdr.find(ck);
        if (p != std::string::npos) {
            content_len = static_cast<std::size_t>(std::strtoull(raw_hdr.c_str() + p + std::strlen(ck), nullptr, 10));
            break;
        }
    }
    body.resize(content_len);
    if (content_len > 0 && !magi2::socket_read_all(fd, body.data(), content_len)) {
        return false;
    }
    return true;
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
    magi2::Magi2Engine &       engine,
    magi2::DualTailRpcClient & tail_rpc,
    const ServerConfig &       cfg
) noexcept {
    magi2::enable_tcp_nodelay(client_fd);
    std::string method, path;
    std::vector<std::uint8_t> body;
    if (!read_http_request(client_fd, method, path, body)) {
        ::close(client_fd);
        return;
    }

    if (method == "GET" && path == "/health") {
        if (cfg.role == "head" && !tail_rpc.is_connected() && !cfg.peer_host.empty()) {
            (void)tail_rpc.connect_peer(cfg.peer_host, cfg.peer_port);
        }
        char json[1024];
        const auto & hdr = engine.header();
        const auto & bud = engine.budget();
        const auto & vk  = engine.vulkan_info();
        int len = std::snprintf(
            json, sizeof(json),
            "{\n"
            "  \"status\": \"%s\",\n"
            "  \"title_id\": \"PPSA99196\",\n"
            "  \"model_id\": \"sand-ai/MAGI-2\",\n"
            "  \"role\": \"%s\",\n"
            "  \"http_port\": %d,\n"
            "  \"dual_rpc_port\": %d,\n"
            "  \"layer_start\": %u,\n"
            "  \"layer_end_inclusive\": %u,\n"
            "  \"dmd2_lora_fused\": %s,\n"
            "  \"peer_connected\": %s,\n"
            "  \"direct_ram_banks\": %u,\n"
            "  \"resident_trunk_bytes\": %llu,\n"
            "  \"within_ps5_memory_floors\": %s,\n"
            "  \"vulkan_initialized\": %s,\n"
            "  \"vulkan_device\": \"%s\",\n"
            "  \"tail_last_compute_us\": %u,\n"
            "  \"tail_steps_completed\": %u,\n"
            "  \"last_error\": \"%s\"\n"
            "}\n",
            engine.is_loaded() ? "ok" : "error",
            cfg.role.c_str(),
            cfg.http_port,
            cfg.rpc_port,
            hdr.layer_start,
            hdr.layer_end_inclusive,
            hdr.dmd2_lora_fused ? "true" : "false",
            tail_rpc.is_connected() ? "true" : "false",
            bud.direct_ram_banks,
            static_cast<unsigned long long>(bud.resident_trunk_bytes),
            bud.within_ps5_limits ? "true" : "false",
            vk.initialized ? "true" : "false",
            vk.device_name,
            (cfg.role == "tail") ? g_tail_last_compute_us.load() : tail_rpc.last_tail_us(),
            g_tail_steps_completed.load(),
            engine.last_error());
        send_http_response(client_fd, 200, "OK", "application/json", json, static_cast<std::size_t>(len));
        ::close(client_fd);
        return;
    }

    if (method == "POST" && path == "/v1/magi2/shutdown") {
        g_shutdown_requested.store(true);
        const char * msg = "{\"status\":\"shutting_down\"}\n";
        send_http_response(client_fd, 200, "OK", "application/json", msg, std::strlen(msg));
        ::close(client_fd);
        return;
    }

    if (method == "POST" && path == "/v1/magi2/denoise_step") {
        if (body.size() < sizeof(StepWireHeader)) {
            send_http_response(client_fd, 400, "Bad Request", "text/plain", "short header", 12);
            ::close(client_fd);
            return;
        }
        StepWireHeader sh{};
        std::memcpy(&sh, body.data(), sizeof(sh));
        if (std::memcmp(sh.magic, "MG2S", 4) != 0) {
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
        if (body.size() < sizeof(LoopWireHeader)) {
            send_http_response(client_fd, 400, "Bad Request", "text/plain", "short header", 12);
            ::close(client_fd);
            return;
        }
        LoopWireHeader lh{};
        std::memcpy(&lh, body.data(), sizeof(lh));
        if (std::memcmp(lh.magic, "MG2L", 4) != 0 || lh.steps == 0 || lh.video_t_frames == 0) {
            send_http_response(client_fd, 400, "Bad Request", "text/plain", "bad loop header", 15);
            ::close(client_fd);
            return;
        }
        const std::uint32_t vc = engine.header().video_in_channels;
        const std::uint32_t ac = engine.header().audio_in_channels;
        const std::uint32_t tc = engine.header().text_in_channels;
        const std::uint32_t hw = lh.video_tokens / lh.video_t_frames;

        const std::size_t sx_b  = static_cast<std::size_t>(lh.total) * 64u * sizeof(float);
        const std::size_t vi_b  = static_cast<std::size_t>(lh.video_tokens) * vc * sizeof(float);
        const std::size_t ai_b  = static_cast<std::size_t>(lh.audio_tokens) * ac * sizeof(float);
        const std::size_t ff_b  = lh.has_first_frame ? (static_cast<std::size_t>(hw) * vc * sizeof(float)) : 0u;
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
        const auto * ff_tok     = lh.has_first_frame ? reinterpret_cast<const float *>(p) : nullptr; p += ff_b;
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
        for (std::uint32_t step = 0; step < lh.steps; ++step) {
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

        if (!ok) {
            std::string err = std::string("loop failed: ") + engine.last_error();
            send_http_response(client_fd, 500, "Internal Server Error", "text/plain", err.c_str(), err.size());
        } else {
            std::vector<float> combined;
            combined.reserve(video.size() + audio.size());
            combined.insert(combined.end(), video.begin(), video.end());
            combined.insert(combined.end(), audio.begin(), audio.end());
            send_http_response(
                client_fd, 200, "OK", "application/octet-stream",
                combined.data(), combined.size() * sizeof(float));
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
            if (w == "q8_0") cfg.wire_dtype = MAGI2_DTYPE_Q8_0;
            else if (w == "f32") cfg.wire_dtype = MAGI2_DTYPE_F32;
            else cfg.wire_dtype = MAGI2_DTYPE_Q4_0;
        } else if (std::strcmp(a, "--no-vulkan") == 0) {
            cfg.try_vulkan = false;
        }
    }

    magi2::Magi2Engine engine;
    if (!engine.load_runtime(cfg.runtime_dir, cfg.try_vulkan)) {
        std::fprintf(stderr, "[PS5-MAGI-2] Failed to load runtime from %s\n", cfg.runtime_dir.c_str());
        return 1;
    }

    if (cfg.role == "auto") {
        if (engine.header().role == MAGI2_ROLE_HEAD) cfg.role = "head";
        else if (engine.header().role == MAGI2_ROLE_TAIL) cfg.role = "tail";
        else cfg.role = "standalone";
    }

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
    std::thread tail_rpc_thread;
    if (cfg.role == "tail") {
        rpc_listen_fd = create_listen_socket(cfg.rpc_port);
        if (rpc_listen_fd < 0) {
            std::fprintf(stderr, "[PS5-MAGI-2] Failed to bind Tail RPC port :%d\n", cfg.rpc_port);
            return 2;
        }
        tail_rpc_thread = std::thread([&]() {
            while (!g_shutdown_requested.load()) {
                sockaddr_in caddr{};
                socklen_t clen = sizeof(caddr);
                int cfd = ::accept(rpc_listen_fd, reinterpret_cast<sockaddr *>(&caddr), &clen);
                if (cfd < 0) {
                    if (g_shutdown_requested.load()) break;
                    continue;
                }
                (void)magi2::serve_tail_rpc_connection(
                    cfd, engine, &g_tail_last_compute_us, &g_tail_steps_completed);
                ::close(cfd);
            }
        });
    }

    int http_fd = create_listen_socket(cfg.http_port);
    if (http_fd < 0) {
        std::fprintf(stderr, "[PS5-MAGI-2] Failed to bind HTTP port :%d\n", cfg.http_port);
        g_shutdown_requested.store(true);
        if (rpc_listen_fd >= 0) ::close(rpc_listen_fd);
        if (tail_rpc_thread.joinable()) tail_rpc_thread.join();
        return 3;
    }

    magi2::DualTailRpcClient tail_rpc;
    while (!g_shutdown_requested.load()) {
        sockaddr_in caddr{};
        socklen_t clen = sizeof(caddr);
        int cfd = ::accept(http_fd, reinterpret_cast<sockaddr *>(&caddr), &clen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        handle_http_client(cfd, engine, tail_rpc, cfg);
    }

    ::close(http_fd);
    if (rpc_listen_fd >= 0) {
        ::shutdown(rpc_listen_fd, SHUT_RDWR);
        ::close(rpc_listen_fd);
    }
    if (tail_rpc_thread.joinable()) {
        tail_rpc_thread.join();
    }
    return 0;
}
