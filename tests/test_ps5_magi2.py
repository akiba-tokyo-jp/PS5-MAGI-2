# SPDX-License-Identifier: MIT
"""Offline Verification, Isolation, SPIR-V, & Dual-PS5 Parity Test Suite for PS5-MAGI-2.

Run via:
    python3 -B -m unittest discover -s tests -v
Zero live PlayStation 5 network connections occur in this suite.
"""
from __future__ import annotations

import ctypes
import json
import math
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import build_magi2_ps5_server as builder
import convert_magi2 as converter
import stage_magi2_runtime as stager


_USED_TEST_PORTS: set[int] = set()


def _free_tcp_port() -> int:
    for _ in range(32):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])
        if port not in _USED_TEST_PORTS:
            _USED_TEST_PORTS.add(port)
            return port
    raise RuntimeError("Unable to allocate unique ephemeral TCP port")


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _bf16_round(v: float) -> float:
    bits = struct.unpack("<I", struct.pack("<f", float(v)))[0]
    if (bits & 0x7FFFFFFF) > 0x7F800000:
        b16 = (bits >> 16) | 0x0040
    else:
        b16 = (bits + 0x00007FFF + ((bits >> 16) & 1)) >> 16
    return struct.unpack("<f", struct.pack("<I", (b16 & 0xFFFF) << 16))[0]


def _ref_rms_norm(rows: list[list[float]], weight: list[float] | None, mod_ids: list[int] | None, num_mod: int, bf16_out: bool) -> list[list[float]]:
    out = []
    dim = len(rows[0])
    for r, row in enumerate(rows):
        sq = sum(x * x for x in row) / dim
        inv = 1.0 / math.sqrt(sq + 1e-6)
        m = mod_ids[r] if (num_mod > 1 and mod_ids is not None) else 0
        w_off = m * dim
        nr = []
        for j, x in enumerate(row):
            val = x * inv * (weight[w_off + j] if weight is not None else 1.0)
            nr.append(_bf16_round(val) if bf16_out else val)
        out.append(nr)
    return out


def _ref_grouped_linear(rows: list[list[float]], weight: list[list[float]], mod_ids: list[int], num_mod: int, out_feat: int, bf16_out: bool) -> list[list[float]]:
    res = []
    for r, row in enumerate(rows):
        m = mod_ids[r] if num_mod > 1 else 0
        base = m * out_feat
        yr = []
        for o in range(out_feat):
            wrow = weight[base + o]
            acc = sum(x * w for x, w in zip(row, wrow))
            yr.append(_bf16_round(acc) if bf16_out else acc)
        res.append(yr)
    return res


def _ref_swiglu7(rows: list[list[float]], bf16_out: bool = True) -> list[list[float]]:
    half = len(rows[0]) // 2
    out = []
    for row in rows:
        yr = []
        for j in range(half):
            g = min(row[j], 7.0)
            u = max(-7.0, min(row[half + j], 7.0))
            sig = 1.0 / (1.0 + math.exp(-1.702 * g))
            val = g * sig * (u + 1.0)
            yr.append(_bf16_round(val) if bf16_out else val)
        out.append(yr)
    return out


def _ref_magi2_forward(cfg: dict, weights: dict[str, list], x_seq: list[list[float]], text_rows: list[list[float]], coords_seq: list[list[float]], mod_seq: list[int], time_seq: list[list[float]], valid: int) -> list[list[float]]:
    """Pure-Python reference implementation of upstream sand-ai/MAGI-2 Magi2Transformer.forward."""
    total = len(x_seq)
    C = cfg["hidden_size"]
    N = cfg["mhc_config"]["num_stream"]
    W = N * C
    D = cfg["head_dim"]
    Hq = cfg["num_heads_q"]
    Hkv = cfg["num_heads_kv"]
    mm_layers = set(cfg["mm_layers"])
    moe_cfg = cfg["moe_config"]
    moe_layers = set(moe_cfg["moe_layers"])

    # 1. 4-axis FourierRoPE (upstream FourierRope(hidden_size // num_heads_q, use_multimodal_rope=True))
    rope_dim = (C // Hq) if (Hq > 0 and (C % Hq) == 0 and (C // Hq) <= D) else D
    nb = rope_dim // 8
    half_r = 4 * nb
    bands = [1.0 / (10000.0 ** (b / nb)) for b in range(nb)]
    rope_seq = []
    for c in coords_seq:
        pos = [c[0]]
        for a in range(3):
            thw, sz, ref = c[1 + a], c[4 + a], c[7 + a]
            sc = 1.0 if (ref == 1.0 and sz == 1.0) else ((ref - 1.0) / (sz - 1.0))
            cntr = 0.0 if a == 0 else ((sz - 1.0) * 0.5)
            pos.append((thw - cntr) * sc)
        sins, coss = [], []
        for p in pos:
            for b in bands:
                sins.append(math.sin(p * b))
                coss.append(math.cos(p * b))
        rope_seq.append(sins + coss + [0.0] * (D - 2 * half_r))

    # 2. PreAdapter + time_features[:, :time_dim]
    hidden_seq = []
    t_cur = 0
    for r in range(total):
        m = mod_seq[r]
        if m == 2:
            inp = text_rows[t_cur]
            t_cur += 1
            ew, eb = weights["pre_adapter.text_embedder.weight"], weights["pre_adapter.text_embedder.bias"]
        elif m == 1:
            inp = x_seq[r][: cfg["audio_in_channels"]]
            ew, eb = weights["pre_adapter.audio_embedder.weight"], weights["pre_adapter.audio_embedder.bias"]
        else:
            inp = x_seq[r][: cfg["video_in_channels"]]
            ew, eb = weights["pre_adapter.video_embedder.weight"], weights["pre_adapter.video_embedder.bias"]
        row_out = [sum(iv * wv for iv, wv in zip(inp, ew[o])) + eb[o] for o in range(W)]
        for k, tv in enumerate(time_seq[r]):
            row_out[k] = tv
        hidden_seq.append([_bf16_round(v) for v in row_out])

    # 3. Stable modality sort
    perm = sorted(range(total), key=lambda idx: mod_seq[idx])
    inv_perm = [0] * total
    for sr, seq_r in enumerate(perm):
        inv_perm[seq_r] = sr
    mod_sorted = [mod_seq[seq_r] for seq_r in perm]
    hidden = [hidden_seq[seq_r][:] for seq_r in perm]

    # 4. Layers
    for l_idx in range(cfg["num_layers"]):
        nmod = 3 if l_idx in mm_layers else 1
        pfx = f"block.layers.{l_idx}."

        def run_mhc_pre(s_rows: list[list[float]], tag: str):
            sn = _ref_rms_norm(s_rows, None, None, 1, False)
            pw = weights[f"{pfx}{tag}.proj.weight"]
            pb = weights[f"{pfx}{tag}.bias"]
            lg_rows = _ref_grouped_linear(sn, pw, mod_sorted, nmod, 2 * N + N * N, False)
            h_post_all, h_res_all, bx_all = [], [], []
            for t in range(total):
                lg = [lg_rows[t][k] + pb[k] for k in range(2 * N + N * N)]
                pre_s = [_bf16_round(1.0 / (1.0 + math.exp(-lg[i]))) for i in range(N)]
                post_s = [_bf16_round(2.0 / (1.0 + math.exp(-lg[N + i]))) for i in range(N)]
                mat = []
                for r0 in range(N):
                    sl = lg[2 * N + r0 * N : 2 * N + (r0 + 1) * N]
                    mx = max(sl)
                    ex = [math.exp(v - mx) for v in sl]
                    sm = sum(ex)
                    mat.append([v / sm + 1e-12 for v in ex])
                for _ in range(20):
                    for col in range(N):
                        cs = sum(mat[r0][col] for r0 in range(N)) + 1e-12
                        for r0 in range(N):
                            mat[r0][col] /= cs
                    for r0 in range(N):
                        rs = sum(mat[r0]) + 1e-12
                        mat[r0] = [v / rs for v in mat[r0]]
                mat_b = [[_bf16_round(v) for v in r0] for r0 in mat]
                bx = []
                for c0 in range(C):
                    bx.append(_bf16_round(sum(pre_s[i] * s_rows[t][i * C + c0] for i in range(N))))
                h_post_all.append(post_s)
                h_res_all.append(mat_b)
                bx_all.append(bx)
            return h_post_all, h_res_all, bx_all

        def run_mhc_post(s_rows, b_out, hp, hr):
            new_s = []
            for t in range(total):
                row_s = []
                for i in range(N):
                    for c0 in range(C):
                        acc = hp[t][i] * b_out[t][c0] + sum(hr[t][i][j] * s_rows[t][j * C + c0] for j in range(N))
                        row_s.append(_bf16_round(acc))
                new_s.append(row_s)
            return new_s

        # Attention branch
        hp, hr, bx = run_mhc_pre(hidden, "mhc_attn")
        xn = _ref_rms_norm(bx, weights[f"{pfx}attention.pre_norm.weight"], mod_sorted, nmod, True)
        g_rows = _ref_grouped_linear(xn, weights[f"{pfx}attention.linear_g.weight"], mod_sorted, nmod, Hq, False)
        qkv_rows = _ref_grouped_linear(xn, weights[f"{pfx}attention.linear_qkv.weight"], mod_sorted, nmod, (Hq + 2 * Hkv) * D, True)

        q_seq = [[None] * Hq for _ in range(total)]
        k_seq = [[None] * Hkv for _ in range(total)]
        v_seq = [[None] * Hkv for _ in range(total)]
        qnw = weights[f"{pfx}attention.q_norm.weight"]
        knw = weights[f"{pfx}attention.k_norm.weight"]
        for sr in range(total):
            seq_r = perm[sr]
            m = mod_sorted[sr] if nmod > 1 else 0
            rp = rope_seq[seq_r]
            for h in range(Hq):
                qh = qkv_rows[sr][h * D : (h + 1) * D]
                inv = 1.0 / math.sqrt(sum(v * v for v in qh) / D + 1e-6)
                qn = [qh[d] * inv * qnw[m * D + d] for d in range(D)]
                rot = (
                    [_bf16_round(qn[d] * rp[half_r + d] - qn[half_r + d] * rp[d]) for d in range(half_r)]
                    + [_bf16_round(qn[half_r + d] * rp[half_r + d] + qn[d] * rp[d]) for d in range(half_r)]
                    + [_bf16_round(qn[d]) for d in range(2 * half_r, D)]
                )
                q_seq[seq_r][h] = rot
            for h in range(Hkv):
                kh = qkv_rows[sr][(Hq + h) * D : (Hq + h + 1) * D]
                inv = 1.0 / math.sqrt(sum(v * v for v in kh) / D + 1e-6)
                kn = [kh[d] * inv * knw[m * D + d] for d in range(D)]
                rot = (
                    [_bf16_round(kn[d] * rp[half_r + d] - kn[half_r + d] * rp[d]) for d in range(half_r)]
                    + [_bf16_round(kn[half_r + d] * rp[half_r + d] + kn[d] * rp[d]) for d in range(half_r)]
                    + [_bf16_round(kn[d]) for d in range(2 * half_r, D)]
                )
                k_seq[seq_r][h] = rot
                v_seq[seq_r][h] = qkv_rows[sr][(Hq + Hkv + h) * D : (Hq + Hkv + h + 1) * D]

        sinks = weights[f"{pfx}attention.sinks"]
        sm_scale = 1.0 / math.sqrt(D)
        gqa = Hq // Hkv
        gated_sorted = [[0.0] * (Hq * D) for _ in range(total)]
        for seq_r in range(valid):
            sr = inv_perm[seq_r]
            for h in range(Hq):
                kvh = h // gqa
                scores = [
                    sum(a * b for a, b in zip(q_seq[seq_r][h], k_seq[kvr][kvh])) * sm_scale
                    for kvr in range(valid)
                ]
                mx = max(scores)
                ex = [math.exp(sc - mx) for sc in scores]
                sm = sum(ex)
                lse = mx + math.log(sm)
                sw = 1.0 / (1.0 + math.exp(-(lse - sinks[h])))
                gs = 1.0 / (1.0 + math.exp(-g_rows[sr][h]))
                for d in range(D):
                    val = sum(ex[kvr] * v_seq[kvr][kvh][d] for kvr in range(valid)) / sm
                    ob = _bf16_round(val * sw)
                    gated_sorted[sr][h * D + d] = _bf16_round(ob * gs)

        attn_out = _ref_grouped_linear(gated_sorted, weights[f"{pfx}attention.linear_proj.weight"], mod_sorted, nmod, C, True)
        hidden = run_mhc_post(hidden, attn_out, hp, hr)

        # MLP / MoE branch
        hp, hr, bx = run_mhc_pre(hidden, "mhc_mlp")
        if l_idx not in moe_layers:
            xn = _ref_rms_norm(bx, weights[f"{pfx}mlp.pre_norm.weight"], mod_sorted, nmod, True)
            gu = _ref_grouped_linear(xn, weights[f"{pfx}mlp.gate_up_proj.weight"], mod_sorted, nmod, 2 * cfg["intermediate_size"], True)
            act = _ref_swiglu7(gu, True)
            mlp_out = _ref_grouped_linear(act, weights[f"{pfx}mlp.down_proj.weight"], mod_sorted, nmod, C, True)
        else:
            xn = _ref_rms_norm(bx, weights[f"{pfx}mlp.pre_norm.weight"], mod_sorted, 3, True)
            s_gu = _ref_grouped_linear(xn, weights[f"{pfx}mlp.shared_gate_up_proj.weight"], mod_sorted, 1, 2 * moe_cfg["shared_expert_intermediate_size"], True)
            s_dn = _ref_grouped_linear(_ref_swiglu7(s_gu, True), weights[f"{pfx}mlp.shared_down_proj.weight"], mod_sorted, 1, C, True)
            m_gu = _ref_grouped_linear(xn, weights[f"{pfx}mlp.modality_gate_up_proj.weight"], mod_sorted, 3, 2 * moe_cfg["modality_specific_expert_intermediate_size"], True)
            m_dn = _ref_grouped_linear(_ref_swiglu7(m_gu, True), weights[f"{pfx}mlp.modality_down_proj.weight"], mod_sorted, 3, C, True)

            mid = moe_cfg["split_merge_intermediate_size"]
            Hm = moe_cfg["num_heads"]
            Em = moe_cfg["num_experts"]
            Km = moe_cfg["top_k"]
            dm = mid // Hm
            fm = moe_cfg["expert_intermediate_size"]
            sp = _ref_grouped_linear(xn, weights[f"{pfx}mlp.split_linear.weight"], mod_sorted, 1, mid, True)
            rw = weights[f"{pfx}mlp.moe_mlp.router.weight"]
            rb = weights[f"{pfx}mlp.moe_mlp.router.expert_bias"]
            w_gu = weights[f"{pfx}mlp.moe_mlp.W_gate_up"]
            w_dn = weights[f"{pfx}mlp.moe_mlp.W_down"]

            heads_cat = [[0.0] * mid for _ in range(total)]
            for h in range(Hm):
                for s in range(total):
                    xh = sp[s][h * dm : (h + 1) * dm]
                    scs = [1.0 / (1.0 + math.exp(-sum(a * b for a, b in zip(xh, rw[h * Em + e])))) for e in range(Em)]
                    top = sorted(range(Em), key=lambda e: (-scs[e] - rb[h * Em + e], e))[:Km]
                    l1 = max(sum(scs[e] for e in top), 1e-12)
                    acc_h = [0.0] * dm
                    for e in top:
                        prob = (scs[e] / l1) * moe_cfg["route_scale"]
                        e_gu = w_gu[h * Em + e]
                        e_dn = w_dn[h * Em + e]
                        eh = []
                        for o in range(fm):
                            g = min(sum(a * b for a, b in zip(xh, e_gu[o])), 7.0)
                            u = max(-7.0, min(sum(a * b for a, b in zip(xh, e_gu[fm + o])), 7.0))
                            eh.append(_bf16_round(g * (1.0 / (1.0 + math.exp(-1.702 * g))) * (u + 1.0)))
                        for o in range(dm):
                            eo = _bf16_round(sum(a * b for a, b in zip(eh, e_dn[o])))
                            acc_h[o] += prob * eo
                    for o in range(dm):
                        heads_cat[s][h * dm + o] = _bf16_round(acc_h[o])
            routed = _ref_grouped_linear(heads_cat, weights[f"{pfx}mlp.merge_linear.weight"], mod_sorted, 1, C, True)
            mlp_out = [
                [_bf16_round(routed[t][c0] + _bf16_round(s_dn[t][c0] + m_dn[t][c0])) for c0 in range(C)]
                for t in range(total)
            ]
        hidden = run_mhc_post(hidden, mlp_out, hp, hr)

    # 5. Unsort + PostAdapter
    out_dim = max(cfg["video_in_channels"], cfg["audio_in_channels"])
    fv = weights["post_adapter.final_linear_video.weight"]
    fa = weights["post_adapter.final_linear_audio.weight"]
    vel = []
    for seq_r in range(total):
        sr = inv_perm[seq_r]
        m = mod_seq[seq_r]
        if m not in (0, 1):
            vel.append([0.0] * out_dim)
            continue
        row = hidden[sr]
        inv = 1.0 / math.sqrt(sum(v * v for v in row) / W + 1e-6)
        rn = [v * inv for v in row]
        mat = fv if m == 0 else fa
        ch = cfg["video_in_channels"] if m == 0 else cfg["audio_in_channels"]
        vr = [sum(a * b for a, b in zip(rn, mat[o])) for o in range(ch)] + [0.0] * (out_dim - ch)
        vel.append(vr)
    return vel


class TestPS5Magi2Suite(unittest.TestCase):
    def test_01_isolation_and_memory_contract(self) -> None:
        app_cfg, geom_cfg, dev_cfg = builder.verify_isolation_contract()
        self.assertEqual(app_cfg["title_id"], "PPSA99196")
        self.assertNotEqual(app_cfg["title_id"], "PPSA99195")
        self.assertEqual(app_cfg["http_port"], 8090)
        self.assertEqual(app_cfg["dual_rpc_port"], 8091)
        self.assertEqual(app_cfg["max_http_body_bytes"], 134217728)
        topo = app_cfg["pipeline_topology"]
        self.assertEqual(topo["mode"], "dual-ps5-tp2-sp-40l")
        self.assertEqual(topo["tp_degree"], 2)
        self.assertEqual(topo["head"]["layer_start"], 0)
        self.assertEqual(topo["head"]["layer_end_inclusive"], 39)
        self.assertEqual(topo["tail"]["layer_start"], 0)
        self.assertEqual(topo["tail"]["layer_end_inclusive"], 39)

        for flag in (
            "console_operations_enabled",
            "deployment_enabled",
            "console_validation_enabled",
            "validation_deployment_enabled",
        ):
            self.assertIs(dev_cfg[flag], False)

        # Ensure zero GitHub Actions workflows and zero private LAN IP / local user paths in tracked files
        self.assertFalse((ROOT / ".github/workflows").exists())
        tracked = subprocess.check_output(["git", "-C", str(ROOT), "ls-files"], text=True).splitlines()
        for rel in tracked:
            if rel.startswith("tests/"):
                continue
            txt = (ROOT / rel).read_text(encoding="utf-8", errors="ignore")
            self.assertNotRegex(txt, r"192\.168\.\d+\.\d+", f"Private LAN IP leaked in {rel}")
            self.assertNotIn("/mnt/D/", txt, f"Host path leaked in {rel}")
            self.assertNotIn("/home/mi/", txt, f"Host path leaked in {rel}")

        # Verify exact 4096-byte O_DIRECT zero-padding expert math on full 482B MAGI-2 geometry
        lock_cfg = json.loads((ROOT / "native/magi2/dependencies.lock.json").read_text(encoding="utf-8"))
        ql = lock_cfg["quantization_layout"]
        self.assertEqual(ql["expert_iq2xs_gate_up_bytes"], 4096 * 2 * 74)
        self.assertEqual(ql["expert_iq2xs_down_bytes"], 512 * 8 * 74)
        self.assertEqual(ql["expert_iq2xs_total_bytes"], 909312)
        self.assertEqual(ql["expert_iq2xs_total_bytes"], 222 * 4096)

    def test_02_wave64_spirv_shaders_and_icache_ceiling(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps5_magi2_test_spv_") as tmp:
            hdr_path, receipts = builder.compile_wave64_shaders(Path(tmp))
            self.assertTrue(hdr_path.is_file())
            self.assertEqual(len(receipts), len(builder.SHADER_SPECS))
            for rec in receipts:
                self.assertTrue(rec["under_32k_icache_limit"])
                self.assertLess(rec["spirv_bytes"], 32768)
                self.assertGreater(rec["spirv_bytes"], 1024)

    def test_03_quantizer_roundtrip_fidelity(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps5_magi2_test_q_") as tmp:
            lib = converter.compile_quantizer_lib(Path(tmp))
            nrows, cols = 8, 512
            src = [math.sin(0.17 * i + 0.03 * (i % 37)) * 1.25 for i in range(nrows * cols)]
            src_c = (ctypes.c_float * len(src))(*src)

            for dtype, min_cos in (
                (converter.MAGI2_DTYPE_Q8_0, 0.9999),
                (converter.MAGI2_DTYPE_Q4_0, 0.9900),
                (converter.MAGI2_DTYPE_IQ4_XS, 0.9950),
                (converter.MAGI2_DTYPE_IQ2_XS, 0.9600),
                (converter.MAGI2_DTYPE_W4_INT8, 0.9960),
                (converter.MAGI2_DTYPE_W3A8, 0.9850),
            ):
                mb = int(lib.magi2_matrix_bytes(dtype, nrows, cols))
                self.assertGreater(mb, 0)
                qbuf = (ctypes.c_uint8 * mb)()
                written = int(lib.magi2_quantize_f32_rows(dtype, src_c, qbuf, nrows, cols))
                self.assertEqual(written, mb)
                deq = (ctypes.c_float * len(src))()
                rc = int(lib.magi2_dequantize_rows(dtype, qbuf, deq, nrows, cols))
                self.assertEqual(rc, 0)
                cos = _cosine_similarity(src, list(deq))
                self.assertGreater(cos, min_cos, f"dtype={dtype} cos={cos}")

    def test_04_dual_ps5_live_rpc_and_reference_parity(self) -> None:
        """Spin up live Head + Tail C++20 processes over TCP_NODELAY Q4_0 RPC and verify parity."""
        with tempfile.TemporaryDirectory(prefix="ps5_magi2_test_dual_") as tmp_s:
            tmp = Path(tmp_s)
            build_dir = tmp / "build"
            embedded_hdr, _ = builder.compile_wave64_shaders(build_dir)
            host_rec = builder.build_host_server(build_dir, embedded_hdr)
            server_bin = Path(host_rec["binary"])
            lib = converter.compile_quantizer_lib(build_dir)

            # 4-layer mini MAGI-2 using multiples of 256 so REAL IQ4_XS + REAL IQ2_XS O_DIRECT + REAL Q4_0 RPC run!
            cfg = {
                "num_layers": 4,
                "hidden_size": 256,
                "head_dim": 64,
                "num_heads_q": 4,
                "num_heads_kv": 2,
                "video_in_channels": 16,
                "audio_in_channels": 16,
                "text_in_channels": 256,
                "intermediate_size": 256,
                "mm_layers": [0, 3],
                "mhc_config": {"num_stream": 4},
                "moe_config": {
                    "moe_layers": [1, 2],
                    "num_heads": 1,
                    "num_experts": 4,
                    "top_k": 2,
                    "route_scale": 5.16,
                    "split_merge_intermediate_size": 256,
                    "expert_intermediate_size": 256,
                    "shared_expert_intermediate_size": 256,
                    "modality_specific_expert_intermediate_size": 256,
                },
            }

            rng_state = 123456789

            def rand_vec(n: int, scale: float = 0.08) -> list[float]:
                nonlocal rng_state
                out = []
                for _ in range(n):
                    rng_state = (1103515245 * rng_state + 12345) & 0x7FFFFFFF
                    u = (rng_state / float(0x3FFFFFFF)) - 1.0
                    out.append(u * scale)
                return out

            def rand_mat(r: int, c: int, scale: float = 0.08) -> list[list[float]]:
                return [rand_vec(c, scale) for _ in range(r)]

            def pack_raw_f32_or_quant(mat_or_vec, dtype: int, cols: int) -> tuple[bytes, list]:
                if isinstance(mat_or_vec[0], list):
                    nrows = len(mat_or_vec)
                    flat = [v for row in mat_or_vec for v in row]
                else:
                    nrows = 1
                    flat = list(mat_or_vec)
                c_in = (ctypes.c_float * len(flat))(*flat)
                rb = int(lib.magi2_row_bytes(dtype, cols))
                qbuf = (ctypes.c_uint8 * (nrows * rb))()
                written = int(lib.magi2_quantize_f32_rows(dtype, c_in, qbuf, nrows, cols))
                self.assertEqual(written, nrows * rb)
                # Also get exact dequantized float values so we verify both exact math AND quantized fidelity
                deq_c = (ctypes.c_float * len(flat))()
                lib.magi2_dequantize_rows(dtype, qbuf, deq_c, nrows, cols)
                deq_l = list(deq_c)
                if isinstance(mat_or_vec[0], list):
                    deq_shaped = [deq_l[r * cols : (r + 1) * cols] for r in range(nrows)]
                else:
                    deq_shaped = deq_l
                return bytes(qbuf), deq_shaped

            C, W, D, Hq, Hkv = 256, 1024, 64, 4, 2
            orig_weights: dict[str, list] = {}
            deq_weights: dict[str, list] = {}
            head_tensors = []
            tail_tensors = []

            def add_trk(target_list, name: str, shape: tuple[int, ...], vals, dtype: int):
                cols = shape[-1]
                raw, deq_s = pack_raw_f32_or_quant(vals, dtype, cols)
                orig_weights[name] = vals
                deq_weights[name] = deq_s
                target_list.append((name, dtype, shape, raw))

            add_trk(head_tensors, "pre_adapter.video_embedder.weight", (W, 16), rand_mat(W, 16, 0.12), converter.MAGI2_DTYPE_F32)
            add_trk(head_tensors, "pre_adapter.video_embedder.bias", (W,), rand_vec(W, 0.05), converter.MAGI2_DTYPE_F32)
            add_trk(head_tensors, "pre_adapter.audio_embedder.weight", (W, 16), rand_mat(W, 16, 0.12), converter.MAGI2_DTYPE_F32)
            add_trk(head_tensors, "pre_adapter.audio_embedder.bias", (W,), rand_vec(W, 0.05), converter.MAGI2_DTYPE_F32)
            add_trk(head_tensors, "pre_adapter.text_embedder.weight", (W, 256), rand_mat(W, 256, 0.08), converter.MAGI2_DTYPE_BF16)
            add_trk(head_tensors, "pre_adapter.text_embedder.bias", (W,), rand_vec(W, 0.05), converter.MAGI2_DTYPE_F32)

            add_trk(tail_tensors, "post_adapter.final_linear_video.weight", (16, W), rand_mat(16, W, 0.06), converter.MAGI2_DTYPE_F32)
            add_trk(tail_tensors, "post_adapter.final_linear_audio.weight", (16, W), rand_mat(16, W, 0.06), converter.MAGI2_DTYPE_F32)

            head_dir = tmp / "head_rt"
            tail_dir = tmp / "tail_rt"
            head_dir.mkdir()
            tail_dir.mkdir()

            for l_idx in range(4):
                tlist = head_tensors if l_idx <= 1 else tail_tensors
                rdir = head_dir if l_idx <= 1 else tail_dir
                nmod = 3 if l_idx in (0, 3) else 1
                pfx = f"block.layers.{l_idx}."

                add_trk(tlist, f"{pfx}mhc_attn.proj.weight", (nmod * 24, W), rand_mat(nmod * 24, W, 0.04), converter.MAGI2_DTYPE_F32)
                add_trk(tlist, f"{pfx}mhc_attn.bias", (24,), rand_vec(24, 0.05), converter.MAGI2_DTYPE_F32)
                add_trk(tlist, f"{pfx}mhc_mlp.proj.weight", (nmod * 24, W), rand_mat(nmod * 24, W, 0.04), converter.MAGI2_DTYPE_F32)
                add_trk(tlist, f"{pfx}mhc_mlp.bias", (24,), rand_vec(24, 0.05), converter.MAGI2_DTYPE_F32)

                add_trk(tlist, f"{pfx}attention.pre_norm.weight", (nmod * C,), [1.0 + v for v in rand_vec(nmod * C, 0.1)], converter.MAGI2_DTYPE_F32)
                add_trk(tlist, f"{pfx}attention.linear_g.weight", (nmod * Hq, C), rand_mat(nmod * Hq, C, 0.08), converter.MAGI2_DTYPE_F32)
                add_trk(tlist, f"{pfx}attention.linear_qkv.weight", (nmod * (Hq + 2 * Hkv) * D, C), rand_mat(nmod * (Hq + 2 * Hkv) * D, C, 0.08), converter.MAGI2_DTYPE_IQ4_XS)
                add_trk(tlist, f"{pfx}attention.linear_proj.weight", (nmod * C, Hq * D), rand_mat(nmod * C, Hq * D, 0.08), converter.MAGI2_DTYPE_IQ4_XS)
                add_trk(tlist, f"{pfx}attention.q_norm.weight", (nmod * D,), [1.0 + v for v in rand_vec(nmod * D, 0.1)], converter.MAGI2_DTYPE_F32)
                add_trk(tlist, f"{pfx}attention.k_norm.weight", (nmod * D,), [1.0 + v for v in rand_vec(nmod * D, 0.1)], converter.MAGI2_DTYPE_F32)
                add_trk(tlist, f"{pfx}attention.sinks", (Hq,), rand_vec(Hq, 0.3), converter.MAGI2_DTYPE_F32)

                if l_idx in (0, 3):
                    add_trk(tlist, f"{pfx}mlp.pre_norm.weight", (nmod * C,), [1.0 + v for v in rand_vec(nmod * C, 0.1)], converter.MAGI2_DTYPE_F32)
                    add_trk(tlist, f"{pfx}mlp.gate_up_proj.weight", (nmod * 512, C), rand_mat(nmod * 512, C, 0.08), converter.MAGI2_DTYPE_IQ4_XS)
                    add_trk(tlist, f"{pfx}mlp.down_proj.weight", (nmod * C, 256), rand_mat(nmod * C, 256, 0.08), converter.MAGI2_DTYPE_IQ4_XS)
                else:
                    add_trk(tlist, f"{pfx}mlp.pre_norm.weight", (3 * C,), [1.0 + v for v in rand_vec(3 * C, 0.1)], converter.MAGI2_DTYPE_F32)
                    add_trk(tlist, f"{pfx}mlp.split_linear.weight", (256, C), rand_mat(256, C, 0.08), converter.MAGI2_DTYPE_IQ4_XS)
                    add_trk(tlist, f"{pfx}mlp.merge_linear.weight", (C, 256), rand_mat(C, 256, 0.08), converter.MAGI2_DTYPE_IQ4_XS)
                    add_trk(tlist, f"{pfx}mlp.moe_mlp.router.weight", (4, 256), rand_mat(4, 256, 0.1), converter.MAGI2_DTYPE_F32)
                    add_trk(tlist, f"{pfx}mlp.moe_mlp.router.expert_bias", (4,), rand_vec(4, 0.05), converter.MAGI2_DTYPE_F32)
                    add_trk(tlist, f"{pfx}mlp.shared_gate_up_proj.weight", (512, C), rand_mat(512, C, 0.08), converter.MAGI2_DTYPE_IQ4_XS)
                    add_trk(tlist, f"{pfx}mlp.shared_down_proj.weight", (C, 256), rand_mat(C, 256, 0.08), converter.MAGI2_DTYPE_IQ4_XS)
                    add_trk(tlist, f"{pfx}mlp.modality_gate_up_proj.weight", (3 * 512, C), rand_mat(3 * 512, C, 0.08), converter.MAGI2_DTYPE_IQ4_XS)
                    add_trk(tlist, f"{pfx}mlp.modality_down_proj.weight", (3 * C, 256), rand_mat(3 * C, 256, 0.08), converter.MAGI2_DTYPE_IQ4_XS)

                    # Pack O_DIRECT 4096-aligned MG2MOE21 bundle using REAL IQ2_XS!
                    gu_exps = [rand_mat(512, 256, 0.09) for _ in range(4)]
                    dn_exps = [rand_mat(256, 256, 0.09) for _ in range(4)]
                    orig_weights[f"{pfx}mlp.moe_mlp.W_gate_up"] = gu_exps
                    orig_weights[f"{pfx}mlp.moe_mlp.W_down"] = dn_exps
                    deq_gu_exps = []
                    deq_dn_exps = []

                    gu_rb = int(lib.magi2_row_bytes(converter.MAGI2_DTYPE_IQ2_XS, 256))
                    dn_rb = int(lib.magi2_row_bytes(converter.MAGI2_DTYPE_IQ2_XS, 256))
                    gu_b = 512 * gu_rb
                    dn_b = 256 * dn_rb
                    stride = (gu_b + dn_b + 4095) & ~4095
                    mhdr = struct.pack(
                        "<8s8I5Q",
                        b"MG2MOE21",
                        1,
                        l_idx,
                        converter.MAGI2_DTYPE_IQ2_XS,
                        1,
                        4,
                        4,
                        256,
                        256,
                        gu_b,
                        dn_b,
                        stride,
                        4096,
                        4096 + 4 * stride,
                    )
                    mhdr += b"\x00" * (4096 - len(mhdr))
                    with (rdir / f"moe_layer_{l_idx:02d}.mg2moe").open("wb") as mf:
                        mf.write(mhdr)
                        for e in range(4):
                            gu_raw, gu_deq = pack_raw_f32_or_quant(gu_exps[e], converter.MAGI2_DTYPE_IQ2_XS, 256)
                            dn_raw, dn_deq = pack_raw_f32_or_quant(dn_exps[e], converter.MAGI2_DTYPE_IQ2_XS, 256)
                            deq_gu_exps.append(gu_deq)
                            deq_dn_exps.append(dn_deq)
                            mf.write(gu_raw)
                            mf.write(dn_raw)
                            mf.write(b"\x00" * (stride - len(gu_raw) - len(dn_raw)))
                    deq_weights[f"{pfx}mlp.moe_mlp.W_gate_up"] = deq_gu_exps
                    deq_weights[f"{pfx}mlp.moe_mlp.W_down"] = deq_dn_exps

            converter.pack_trunk_file(
                head_dir / "magi2-head.mg2trk",
                role=converter.MAGI2_ROLE_HEAD,
                cfg=cfg,
                layer_start=0,
                layer_end_inc=1,
                tensors=head_tensors,
                dmd2_fused=True,
            )
            converter.pack_trunk_file(
                tail_dir / "magi2-tail.mg2trk",
                role=converter.MAGI2_ROLE_TAIL,
                cfg=cfg,
                layer_start=2,
                layer_end_inc=3,
                tensors=tail_tensors,
                dmd2_fused=True,
            )

            tail_http = _free_tcp_port()
            tail_rpc = _free_tcp_port()
            head_http = _free_tcp_port()

            tail_proc = subprocess.Popen(
                [
                    str(server_bin),
                    "--role",
                    "tail",
                    "--runtime-dir",
                    str(tail_dir),
                    "--http-port",
                    str(tail_http),
                    "--rpc-port",
                    str(tail_rpc),
                    "--no-vulkan",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            head_proc = subprocess.Popen(
                [
                    str(server_bin),
                    "--role",
                    "head",
                    "--runtime-dir",
                    str(head_dir),
                    "--http-port",
                    str(head_http),
                    "--peer-host",
                    "127.0.0.1",
                    "--peer-port",
                    str(tail_rpc),
                    "--wire-quant",
                    "q4_0",
                    "--no-vulkan",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            try:
                # Wait for Head & Tail HTTP health
                health = None
                for _ in range(100):
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{head_http}/health", timeout=0.5) as r:
                            health = json.loads(r.read().decode("utf-8"))
                        if health.get("status") == "ok" and health.get("peer_connected") is True:
                            break
                    except Exception:
                        pass
                    time.sleep(0.05)
                self.assertIsNotNone(health)
                self.assertEqual(health["title_id"], "PPSA99196")
                self.assertTrue(health["peer_connected"])
                self.assertTrue(health["dmd2_lora_fused"])

                # Build multimodal test sequence (2 video + 2 audio + 2 text + 1 padding = 7 rows, unsorted order!)
                total, valid = 7, 6
                mod_seq = [0, 1, 2, 0, 1, 2, 2]
                x_seq = [rand_vec(64, 0.5) for _ in range(total)]
                text_rows = [rand_vec(256, 0.5) for _ in range(3)]
                coords_seq = [
                    [float(i), float(i % 2), 0.0, 0.0, 2.0, 1.0, 1.0, 2.0, 1.0, 1.0]
                    for i in range(total)
                ]
                time_seq = [rand_vec(64, 0.3) if i < valid else [0.0] * 64 for i in range(total)]

                ref_deq_vel = _ref_magi2_forward(cfg, deq_weights, x_seq, text_rows, coords_seq, mod_seq, time_seq, valid)
                ref_orig_vel = _ref_magi2_forward(cfg, orig_weights, x_seq, text_rows, coords_seq, mod_seq, time_seq, valid)

                # 1) Verify F32 wire RPC achieves cos > 0.99999 against reference MAGI-2 forward
                for w_dtype, min_cos, label in (
                    (converter.MAGI2_DTYPE_F32, 0.99999, "F32_RPC"),
                    (converter.MAGI2_DTYPE_Q8_0, 0.99990, "Q8_0_RPC"),
                    (converter.MAGI2_DTYPE_Q4_0, 0.95000, "Q4_0_RPC"),
                ):
                    shdr = struct.pack("<4s8I", b"MG2S", total, valid, 3, 10, 64, w_dtype, 77, 0)
                    body = b"".join(
                        [
                            shdr,
                            struct.pack(f"<{total * 64}f", *[v for r in x_seq for v in r]),
                            struct.pack(f"<{3 * 256}f", *[v for r in text_rows for v in r]),
                            struct.pack(f"<{total * 10}f", *[v for r in coords_seq for v in r]),
                            struct.pack(f"<{total}i", *mod_seq),
                            struct.pack(f"<{total * 64}f", *[v for r in time_seq for v in r]),
                        ]
                    )
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{head_http}/v1/magi2/denoise_step",
                        data=body,
                        method="POST",
                        headers={"Content-Type": "application/octet-stream"},
                    )
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        raw_vel = resp.read()

                    got_flat = list(struct.unpack(f"<{total * 16}f", raw_vel))
                    ref_deq_flat = [v for r in ref_deq_vel for v in r]
                    cos_deq = _cosine_similarity(ref_deq_flat, got_flat)
                    self.assertGreater(cos_deq, min_cos, f"Dual-PS5 {label} parity cos_deq={cos_deq:.6f}")
                    self.assertEqual(got_flat[6 * 16 : 7 * 16], [0.0] * 16)

                # 2) Verify multi-step shifted Euler loop endpoint (/v1/magi2/denoise_loop) over Dual-PS5 Q8_0 RPC
                mod_loop = [0, 0, 1, 1, 2, 2, 2]
                lhdr = struct.pack(
                    "<4s10I2fI",
                    b"MG2L",
                    7,  # total
                    6,  # valid
                    2,  # video_tokens (T=2, H=1, W=1)
                    2,  # video_t_frames
                    2,  # audio_tokens
                    3,  # n_text_rows (2 valid + 1 pad)
                    10, # coord_cols
                    2,  # steps
                    0,  # has_first_frame
                    converter.MAGI2_DTYPE_Q8_0,
                    7.0,
                    3.0,
                    88,
                )
                vid_init = rand_vec(2 * 16, 0.5)
                aud_init = rand_vec(2 * 16, 0.5)
                lbody = b"".join(
                    [
                        lhdr,
                        struct.pack(f"<{7 * 64}f", *([0.0] * (7 * 64))),
                        struct.pack(f"<{2 * 16}f", *vid_init),
                        struct.pack(f"<{2 * 16}f", *aud_init),
                        struct.pack(f"<{3 * 256}f", *[v for r in text_rows for v in r]),
                        struct.pack(f"<{7 * 10}f", *[v for r in coords_seq for v in r]),
                        struct.pack(f"<{7}i", *mod_loop),
                    ]
                )
                lreq = urllib.request.Request(
                    f"http://127.0.0.1:{head_http}/v1/magi2/denoise_loop",
                    data=lbody,
                    method="POST",
                    headers={"Content-Type": "application/octet-stream"},
                )
                with urllib.request.urlopen(lreq, timeout=15) as lresp:
                    loop_raw = lresp.read()
                loop_out = list(struct.unpack(f"<{4 * 16}f", loop_raw))
                self.assertTrue(all(math.isfinite(v) for v in loop_out))
                self.assertNotEqual(loop_out[:32], vid_init)
            finally:
                for port in (head_http, tail_http):
                    try:
                        urllib.request.urlopen(
                            urllib.request.Request(f"http://127.0.0.1:{port}/v1/magi2/shutdown", data=b"", method="POST"),
                            timeout=1.0,
                        )
                    except Exception:
                        pass
                head_proc.terminate()
                tail_proc.terminate()
                head_proc.communicate(timeout=5)
                tail_proc.communicate(timeout=5)

    def test_05_staging_layout_integrity(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps5_magi2_test_stage_") as tmp_s:
            tmp = Path(tmp_s)
            bdir = tmp / "build"
            (bdir / "PPSA99196").mkdir(parents=True)
            # Fake minimal FSELF magic header for staging layout test
            (bdir / "PPSA99196/eboot.bin").write_bytes(bytes.fromhex("4f153d1d") + b"\x00" * 60)
            rec = stager.stage_node(
                role="head",
                stage_dir=tmp / "stage_head",
                build_dir=bdir,
                converted_dir=None,
                peer_host="10.0.0.2",
                wire_quant="q4_0",
            )
            self.assertEqual(rec["title_id"], "PPSA99196")
            self.assertTrue(rec["eboot_staged"])
            self.assertEqual(rec["PS5_console_operations"], 0)
            role_cfg = json.loads((tmp / "stage_head/data/magi2-runtime/runtime-role.json").read_text(encoding="utf-8"))
            self.assertEqual(role_cfg["http_port"], 8090)
            self.assertEqual(role_cfg["rpc_port"], 8091)

    def test_06_vulkan_gpu_and_qtip_2bit_parity(self) -> None:
        """Verify live Vulkan GPU Wave64 dispatch (all 4 shaders, IQ4_XS + QTIP TCQ 2-bit + IQ2_XS) matches CPU reference."""
        if not Path("/usr/include/vulkan/vulkan.h").is_file():
            self.skipTest("Vulkan headers not installed on host")

        with tempfile.TemporaryDirectory(prefix="ps5_magi2_test_vkgpu_") as tmp_s:
            tmp = Path(tmp_s)
            build_dir = tmp / "build"
            embedded_hdr, _ = builder.compile_wave64_shaders(build_dir)
            host_rec = builder.build_host_server(build_dir, embedded_hdr, enable_host_vulkan=True)
            server_bin = Path(host_rec["binary"])
            lib = converter.compile_quantizer_lib(build_dir)

            # head_dim=128 + multiples of 256 + 2 MoE heads so ALL 4 Wave64 Vulkan shaders & async O_DIRECT prefetch run!
            # Layer 1 uses IQ2_XS MoE; Layer 2 uses QTIP TCQ 2-bit (+ ConvRot-256) MoE!
            cfg = {
                "num_layers": 4,
                "hidden_size": 256,
                "head_dim": 128,
                "num_heads_q": 2,
                "num_heads_kv": 1,
                "video_in_channels": 16,
                "audio_in_channels": 16,
                "text_in_channels": 256,
                "intermediate_size": 256,
                "mm_layers": [0, 3],
                "mhc_config": {"num_stream": 4},
                "moe_config": {
                    "moe_layers": [1, 2],
                    "num_heads": 2,
                    "num_experts": 3,
                    "top_k": 2,
                    "route_scale": 5.16,
                    "split_merge_intermediate_size": 512,  # d_head = 256
                    "expert_intermediate_size": 256,
                    "shared_expert_intermediate_size": 256,
                    "modality_specific_expert_intermediate_size": 256,
                },
            }

            rng = 987654321

            def rvec(n: int, sc: float = 0.08) -> list[float]:
                nonlocal rng
                out = []
                for _ in range(n):
                    rng = (1103515245 * rng + 12345) & 0x7FFFFFFF
                    out.append(((rng / float(0x3FFFFFFF)) - 1.0) * sc)
                return out

            def rmat(r: int, c: int, sc: float = 0.08) -> list[list[float]]:
                return [rvec(c, sc) for _ in range(r)]

            def pack_q(vals, dt: int, cols: int) -> bytes:
                if isinstance(vals[0], list):
                    nrows = len(vals)
                    flat = [v for row in vals for v in row]
                else:
                    nrows = 1
                    flat = list(vals)
                cin = (ctypes.c_float * len(flat))(*flat)
                rb = int(lib.magi2_row_bytes(dt, cols))
                qbuf = (ctypes.c_uint8 * (nrows * rb))()
                w = int(lib.magi2_quantize_f32_rows(dt, cin, qbuf, nrows, cols))
                self.assertEqual(w, nrows * rb)
                return bytes(qbuf)

            C, W, D, Hq, Hkv = 256, 1024, 128, 2, 1
            head_t, tail_t = [], []

            def add_t(lst, name: str, shape: tuple[int, ...], vals, dt: int):
                lst.append((name, dt, shape, pack_q(vals, dt, shape[-1])))

            add_t(head_t, "pre_adapter.video_embedder.weight", (W, 16), rmat(W, 16, 0.1), converter.MAGI2_DTYPE_F32)
            add_t(head_t, "pre_adapter.video_embedder.bias", (W,), rvec(W, 0.04), converter.MAGI2_DTYPE_F32)
            add_t(head_t, "pre_adapter.audio_embedder.weight", (W, 16), rmat(W, 16, 0.1), converter.MAGI2_DTYPE_F32)
            add_t(head_t, "pre_adapter.audio_embedder.bias", (W,), rvec(W, 0.04), converter.MAGI2_DTYPE_F32)
            add_t(head_t, "pre_adapter.text_embedder.weight", (W, 256), rmat(W, 256, 0.07), converter.MAGI2_DTYPE_BF16)
            add_t(head_t, "pre_adapter.text_embedder.bias", (W,), rvec(W, 0.04), converter.MAGI2_DTYPE_F32)

            add_t(tail_t, "post_adapter.final_linear_video.weight", (16, W), rmat(16, W, 0.06), converter.MAGI2_DTYPE_F32)
            add_t(tail_t, "post_adapter.final_linear_audio.weight", (16, W), rmat(16, W, 0.06), converter.MAGI2_DTYPE_F32)

            head_dir = tmp / "head_vk"
            tail_dir = tmp / "tail_vk"
            head_dir.mkdir()
            tail_dir.mkdir()

            for l_idx in range(4):
                tl = head_t if l_idx <= 1 else tail_t
                nmod = 3 if l_idx in (0, 3) else 1
                pfx = f"block.layers.{l_idx}."

                add_t(tl, f"{pfx}mhc_attn.proj.weight", (nmod * 24, W), rmat(nmod * 24, W, 0.04), converter.MAGI2_DTYPE_F32)
                add_t(tl, f"{pfx}mhc_attn.bias", (24,), rvec(24, 0.05), converter.MAGI2_DTYPE_F32)
                add_t(tl, f"{pfx}mhc_mlp.proj.weight", (nmod * 24, W), rmat(nmod * 24, W, 0.04), converter.MAGI2_DTYPE_F32)
                add_t(tl, f"{pfx}mhc_mlp.bias", (24,), rvec(24, 0.05), converter.MAGI2_DTYPE_F32)

                add_t(tl, f"{pfx}attention.pre_norm.weight", (nmod * C,), [1.0 + v for v in rvec(nmod * C, 0.1)], converter.MAGI2_DTYPE_F32)
                add_t(tl, f"{pfx}attention.linear_g.weight", (nmod * Hq, C), rmat(nmod * Hq, C, 0.08), converter.MAGI2_DTYPE_F32)
                add_t(tl, f"{pfx}attention.linear_qkv.weight", (nmod * (Hq + 2 * Hkv) * D, C), rmat(nmod * (Hq + 2 * Hkv) * D, C, 0.08), converter.MAGI2_DTYPE_IQ4_XS)
                add_t(tl, f"{pfx}attention.linear_proj.weight", (nmod * C, Hq * D), rmat(nmod * C, Hq * D, 0.08), converter.MAGI2_DTYPE_IQ4_XS)
                add_t(tl, f"{pfx}attention.q_norm.weight", (nmod * D,), [1.0 + v for v in rvec(nmod * D, 0.1)], converter.MAGI2_DTYPE_F32)
                add_t(tl, f"{pfx}attention.k_norm.weight", (nmod * D,), [1.0 + v for v in rvec(nmod * D, 0.1)], converter.MAGI2_DTYPE_F32)
                add_t(tl, f"{pfx}attention.sinks", (Hq,), rvec(Hq, 0.3), converter.MAGI2_DTYPE_F32)

                if l_idx in (0, 3):
                    add_t(tl, f"{pfx}mlp.pre_norm.weight", (nmod * C,), [1.0 + v for v in rvec(nmod * C, 0.1)], converter.MAGI2_DTYPE_F32)
                    add_t(tl, f"{pfx}mlp.gate_up_proj.weight", (nmod * 512, C), rmat(nmod * 512, C, 0.08), converter.MAGI2_DTYPE_IQ4_XS)
                    add_t(tl, f"{pfx}mlp.down_proj.weight", (nmod * C, 256), rmat(nmod * C, 256, 0.08), converter.MAGI2_DTYPE_IQ4_XS)
                else:
                    add_t(tl, f"{pfx}mlp.pre_norm.weight", (3 * C,), [1.0 + v for v in rvec(3 * C, 0.1)], converter.MAGI2_DTYPE_F32)
                    add_t(tl, f"{pfx}mlp.split_linear.weight", (512, C), rmat(512, C, 0.08), converter.MAGI2_DTYPE_IQ4_XS)
                    add_t(tl, f"{pfx}mlp.merge_linear.weight", (C, 512), rmat(C, 512, 0.08), converter.MAGI2_DTYPE_IQ4_XS)
                    add_t(tl, f"{pfx}mlp.moe_mlp.router.weight", (6, 256), rmat(6, 256, 0.1), converter.MAGI2_DTYPE_F32)
                    add_t(tl, f"{pfx}mlp.moe_mlp.router.expert_bias", (6,), [0.60 * (i % 3) for i in range(6)], converter.MAGI2_DTYPE_F32)
                    add_t(tl, f"{pfx}mlp.shared_gate_up_proj.weight", (512, C), rmat(512, C, 0.08), converter.MAGI2_DTYPE_IQ4_XS)
                    add_t(tl, f"{pfx}mlp.shared_down_proj.weight", (C, 256), rmat(C, 256, 0.08), converter.MAGI2_DTYPE_IQ4_XS)
                    add_t(tl, f"{pfx}mlp.modality_gate_up_proj.weight", (3 * 512, C), rmat(3 * 512, C, 0.08), converter.MAGI2_DTYPE_IQ4_XS)
                    add_t(tl, f"{pfx}mlp.modality_down_proj.weight", (3 * C, 256), rmat(3 * C, 256, 0.08), converter.MAGI2_DTYPE_IQ4_XS)

                    if l_idx == 1:
                        # Layer 1 on Head: IQ2_XS O_DIRECT bundle (6 experts, d_head=256, f_exp=256)
                        rb = int(lib.magi2_row_bytes(converter.MAGI2_DTYPE_IQ2_XS, 256))
                        gu_b, dn_b = 512 * rb, 256 * rb
                        stride = (gu_b + dn_b + 4095) & ~4095
                        mhdr = struct.pack("<8s8I5Q", b"MG2MOE21", 1, 1, converter.MAGI2_DTYPE_IQ2_XS, 2, 3, 6, 256, 256, gu_b, dn_b, stride, 4096, 4096 + 6 * stride)
                        mhdr += b"\x00" * (4096 - len(mhdr))
                        with (head_dir / "moe_layer_01.mg2moe").open("wb") as mf:
                            mf.write(mhdr)
                            for _ in range(6):
                                g_raw = pack_q(rmat(512, 256, 0.08), converter.MAGI2_DTYPE_IQ2_XS, 256)
                                d_raw = pack_q(rmat(256, 256, 0.08), converter.MAGI2_DTYPE_IQ2_XS, 256)
                                mf.write(g_raw + d_raw + b"\x00" * (stride - len(g_raw) - len(d_raw)))
                    else:
                        # Layer 2 on Tail: Official QTIP TCQ 2-bit (+ ConvRot-256) O_DIRECT bundle!
                        gu_b = 512 * ((256 // 4) + (256 // 64) + 4)
                        dn_b = 256 * ((256 // 4) + (256 // 64) + 4)
                        stride = (gu_b + dn_b + 4095) & ~4095
                        base_off = 4096 + 16384
                        mhdr = struct.pack("<8s8I5Q", b"MG2MOE21", 1, 2, converter.MAGI2_DTYPE_QTIP_2BIT, 2, 3, 6, 256, 256, gu_b, dn_b, stride, base_off, base_off + 6 * stride)
                        mhdr += b"\x00" * (4096 - len(mhdr))
                        gu_lut = struct.pack("<2048f", *rvec(2048, 1.0))
                        dn_lut = struct.pack("<2048f", *rvec(2048, 1.0))
                        with (tail_dir / "moe_layer_02.mg2moe").open("wb") as mf:
                            mf.write(mhdr + gu_lut + dn_lut)
                            for e_i in range(6):
                                g_pk = bytes(((e_i * 31 + k * 17) & 0xFF) for k in range(512 * 64))
                                g_sr = bytes([0x38] * (512 * 4))  # 0x38 in E4M3 = 1.0
                                g_sc = struct.pack("<512f", *rvec(512, 0.08))
                                d_pk = bytes(((e_i * 13 + k * 29) & 0xFF) for k in range(256 * 64))
                                d_sr = bytes([0x38] * (256 * 4))
                                d_sc = struct.pack("<256f", *rvec(256, 0.08))
                                pay = g_pk + g_sr + g_sc + d_pk + d_sr + d_sc
                                self.assertEqual(len(pay), gu_b + dn_b)
                                mf.write(pay + b"\x00" * (stride - len(pay)))

            converter.pack_trunk_file(head_dir / "magi2-head.mg2trk", role=converter.MAGI2_ROLE_HEAD, cfg=cfg, layer_start=0, layer_end_inc=1, tensors=head_t, dmd2_fused=True)
            converter.pack_trunk_file(tail_dir / "magi2-tail.mg2trk", role=converter.MAGI2_ROLE_TAIL, cfg=cfg, layer_start=2, layer_end_inc=3, tensors=tail_t, dmd2_fused=True)

            # Use 71 tokens (> 64 so BM=64 multi-tile + partial-tile + 64-row streaming RPC + BM_Q=2 are all exercised!)
            total, valid = 71, 68
            base19 = [0, 1, 2, 0, 0, 1, 2, 0, 1, 0, 2, 0, 1, 0, 0, 1, 2, 0, 1]
            mod_seq = (base19 * 4)[:68] + [2, 2, 2]
            n_txt = sum(1 for m in mod_seq if m == 2)
            x_seq = [rvec(64, 0.5) for _ in range(total)]
            text_rows = [rvec(256, 0.5) for _ in range(n_txt)]
            coords_seq = [[float(i % 3), float(i % 4), 0.0, 0.0, 4.0, 1.0, 1.0, 4.0, 1.0, 1.0] for i in range(total)]
            time_seq = [rvec(64, 0.3) if i < valid else [0.0] * 64 for i in range(total)]

            shdr = struct.pack("<4s8I", b"MG2S", total, valid, n_txt, 10, 64, converter.MAGI2_DTYPE_F32, 99, 0)
            req_body = b"".join(
                [
                    shdr,
                    struct.pack(f"<{total * 64}f", *[v for r in x_seq for v in r]),
                    struct.pack(f"<{n_txt * 256}f", *[v for r in text_rows for v in r]),
                    struct.pack(f"<{total * 10}f", *[v for r in coords_seq for v in r]),
                    struct.pack(f"<{total}i", *mod_seq),
                    struct.pack(f"<{total * 64}f", *[v for r in time_seq for v in r]),
                ]
            )

            def run_pair(use_vulkan: bool) -> tuple[dict, list[float]]:
                th, tr, hh = _free_tcp_port(), _free_tcp_port(), _free_tcp_port()
                vk_flag = [] if use_vulkan else ["--no-vulkan"]
                tp = subprocess.Popen([str(server_bin), "--role", "tail", "--runtime-dir", str(tail_dir), "--http-port", str(th), "--rpc-port", str(tr), *vk_flag], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                hp = subprocess.Popen([str(server_bin), "--role", "head", "--runtime-dir", str(head_dir), "--http-port", str(hh), "--peer-host", "127.0.0.1", "--peer-port", str(tr), "--wire-quant", "f32", *vk_flag], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                try:
                    hlth = None
                    for _ in range(200):
                        try:
                            with urllib.request.urlopen(f"http://127.0.0.1:{hh}/health", timeout=0.5) as r:
                                hlth = json.loads(r.read().decode("utf-8"))
                            if hlth.get("status") == "ok" and hlth.get("peer_connected"):
                                break
                        except Exception:
                            pass
                        time.sleep(0.05)
                    self.assertIsNotNone(hlth)
                    self.assertTrue(hlth.get("peer_connected"))
                    req = urllib.request.Request(f"http://127.0.0.1:{hh}/v1/magi2/denoise_step", data=req_body, method="POST", headers={"Content-Type": "application/octet-stream"})
                    with urllib.request.urlopen(req, timeout=20) as resp:
                        out_b = resp.read()
                    return hlth, list(struct.unpack(f"<{total * 16}f", out_b))
                finally:
                    for p in (hh, th):
                        try:
                            urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{p}/v1/magi2/shutdown", data=b"", method="POST"), timeout=1.0)
                        except Exception:
                            pass
                    hp.terminate()
                    tp.terminate()
                    hp.communicate(timeout=5)
                    tp.communicate(timeout=5)

            cpu_health, cpu_vel = run_pair(use_vulkan=False)
            gpu_health, gpu_vel = run_pair(use_vulkan=True)
            self.assertFalse(cpu_health["vulkan_initialized"])
            if not gpu_health["vulkan_initialized"]:
                self.skipTest("No runtime Vulkan ICD available in test environment")

            cos_gpu_cpu = _cosine_similarity(cpu_vel, gpu_vel)
            self.assertGreater(
                cos_gpu_cpu,
                0.9999,
                f"Vulkan GPU Wave64 vs CPU parity failed: cos={cos_gpu_cpu:.6f} on device={gpu_health['vulkan_device']}",
            )

    def test_07_v3_w3a8_unpack_once_and_fp16_flash_parity(self) -> None:
        """Verify live v3 Vulkan GPU path (W4_INT8 Trunk + W3A8 MoE Unpack-Once + 64x64 FP16 GEMM + Partial-RoPE GQA-4 FP16 FlashAttention + GPU Router Top-K) vs CPU & pure-Python references."""
        if not Path("/usr/include/vulkan/vulkan.h").is_file():
            self.skipTest("Vulkan headers not installed on host")

        with tempfile.TemporaryDirectory(prefix="ps5_magi2_test_v3_") as tmp_s:
            tmp = Path(tmp_s)
            build_dir = tmp / "build"
            embedded_hdr, _ = builder.compile_wave64_shaders(build_dir)
            host_rec = builder.build_host_server(build_dir, embedded_hdr, enable_host_vulkan=True)
            server_bin = Path(host_rec["binary"])
            lib = converter.compile_quantizer_lib(build_dir)

            # num_heads_q=4, num_heads_kv=1, head_dim=128, hidden_size=256 => rope_dim = 256/4 = 64 < 128 AND GQA=4 (BM_Q=16)!
            cfg = {
                "num_layers": 4,
                "hidden_size": 256,
                "head_dim": 128,
                "num_heads_q": 4,
                "num_heads_kv": 1,
                "video_in_channels": 16,
                "audio_in_channels": 16,
                "text_in_channels": 256,
                "intermediate_size": 256,
                "mm_layers": [0, 3],
                "mhc_config": {"num_stream": 4},
                "moe_config": {
                    "moe_layers": [1, 2],
                    "num_heads": 2,
                    "num_experts": 3,
                    "top_k": 2,
                    "route_scale": 5.16,
                    "split_merge_intermediate_size": 512,  # d_head = 256
                    "expert_intermediate_size": 256,
                    "shared_expert_intermediate_size": 256,
                    "modality_specific_expert_intermediate_size": 256,
                },
            }

            rng = 246813579

            def rvec(n: int, sc: float = 0.08) -> list[float]:
                nonlocal rng
                out = []
                for _ in range(n):
                    rng = (1103515245 * rng + 12345) & 0x7FFFFFFF
                    out.append(((rng / float(0x3FFFFFFF)) - 1.0) * sc)
                return out

            def rmat(r: int, c: int, sc: float = 0.08) -> list[list[float]]:
                return [rvec(c, sc) for _ in range(r)]

            def pack_q_and_deq(vals, dt: int, cols: int) -> tuple[bytes, list]:
                if isinstance(vals[0], list):
                    nrows = len(vals)
                    flat = [v for row in vals for v in row]
                else:
                    nrows = 1
                    flat = list(vals)
                cin = (ctypes.c_float * len(flat))(*flat)
                mb = int(lib.magi2_matrix_bytes(dt, nrows, cols))
                qbuf = (ctypes.c_uint8 * mb)()
                w = int(lib.magi2_quantize_f32_rows(dt, cin, qbuf, nrows, cols))
                self.assertEqual(w, mb)
                deq_c = (ctypes.c_float * len(flat))()
                rc = int(lib.magi2_dequantize_rows(dt, qbuf, deq_c, nrows, cols))
                self.assertEqual(rc, 0)
                deq_l = list(deq_c)
                if isinstance(vals[0], list):
                    return bytes(qbuf), [deq_l[r * cols : (r + 1) * cols] for r in range(nrows)]
                return bytes(qbuf), deq_l

            C, W, D, Hq, Hkv = 256, 1024, 128, 4, 1
            head_t, tail_t = [], []
            deq_weights: dict[str, list] = {}

            def add_t(lst, name: str, shape: tuple[int, ...], vals, dt: int):
                raw, deq_s = pack_q_and_deq(vals, dt, shape[-1])
                deq_weights[name] = deq_s
                lst.append((name, dt, shape, raw))

            add_t(head_t, "pre_adapter.video_embedder.weight", (W, 16), rmat(W, 16, 0.1), converter.MAGI2_DTYPE_F32)
            add_t(head_t, "pre_adapter.video_embedder.bias", (W,), rvec(W, 0.04), converter.MAGI2_DTYPE_F32)
            add_t(head_t, "pre_adapter.audio_embedder.weight", (W, 16), rmat(W, 16, 0.1), converter.MAGI2_DTYPE_F32)
            add_t(head_t, "pre_adapter.audio_embedder.bias", (W,), rvec(W, 0.04), converter.MAGI2_DTYPE_F32)
            add_t(head_t, "pre_adapter.text_embedder.weight", (W, 256), rmat(W, 256, 0.07), converter.MAGI2_DTYPE_BF16)
            add_t(head_t, "pre_adapter.text_embedder.bias", (W,), rvec(W, 0.04), converter.MAGI2_DTYPE_F32)

            add_t(tail_t, "post_adapter.final_linear_video.weight", (16, W), rmat(16, W, 0.06), converter.MAGI2_DTYPE_F32)
            add_t(tail_t, "post_adapter.final_linear_audio.weight", (16, W), rmat(16, W, 0.06), converter.MAGI2_DTYPE_F32)

            head_dir = tmp / "head_v3"
            tail_dir = tmp / "tail_v3"
            head_dir.mkdir()
            tail_dir.mkdir()

            for l_idx in range(4):
                tl = head_t if l_idx <= 1 else tail_t
                rdir = head_dir if l_idx <= 1 else tail_dir
                nmod = 3 if l_idx in (0, 3) else 1
                pfx = f"block.layers.{l_idx}."

                add_t(tl, f"{pfx}mhc_attn.proj.weight", (nmod * 24, W), rmat(nmod * 24, W, 0.04), converter.MAGI2_DTYPE_F32)
                add_t(tl, f"{pfx}mhc_attn.bias", (24,), rvec(24, 0.05), converter.MAGI2_DTYPE_F32)
                add_t(tl, f"{pfx}mhc_mlp.proj.weight", (nmod * 24, W), rmat(nmod * 24, W, 0.04), converter.MAGI2_DTYPE_F32)
                add_t(tl, f"{pfx}mhc_mlp.bias", (24,), rvec(24, 0.05), converter.MAGI2_DTYPE_F32)

                add_t(tl, f"{pfx}attention.pre_norm.weight", (nmod * C,), [1.0 + v for v in rvec(nmod * C, 0.1)], converter.MAGI2_DTYPE_F32)
                add_t(tl, f"{pfx}attention.linear_g.weight", (nmod * Hq, C), rmat(nmod * Hq, C, 0.08), converter.MAGI2_DTYPE_F32)
                add_t(tl, f"{pfx}attention.linear_qkv.weight", (nmod * (Hq + 2 * Hkv) * D, C), rmat(nmod * (Hq + 2 * Hkv) * D, C, 0.08), converter.MAGI2_DTYPE_W4_INT8)
                add_t(tl, f"{pfx}attention.linear_proj.weight", (nmod * C, Hq * D), rmat(nmod * C, Hq * D, 0.08), converter.MAGI2_DTYPE_W4_INT8)
                add_t(tl, f"{pfx}attention.q_norm.weight", (nmod * D,), [1.0 + v for v in rvec(nmod * D, 0.1)], converter.MAGI2_DTYPE_F32)
                add_t(tl, f"{pfx}attention.k_norm.weight", (nmod * D,), [1.0 + v for v in rvec(nmod * D, 0.1)], converter.MAGI2_DTYPE_F32)
                add_t(tl, f"{pfx}attention.sinks", (Hq,), rvec(Hq, 0.3), converter.MAGI2_DTYPE_F32)

                if l_idx in (0, 3):
                    add_t(tl, f"{pfx}mlp.pre_norm.weight", (nmod * C,), [1.0 + v for v in rvec(nmod * C, 0.1)], converter.MAGI2_DTYPE_F32)
                    add_t(tl, f"{pfx}mlp.gate_up_proj.weight", (nmod * 512, C), rmat(nmod * 512, C, 0.08), converter.MAGI2_DTYPE_W4_INT8)
                    add_t(tl, f"{pfx}mlp.down_proj.weight", (nmod * C, 256), rmat(nmod * C, 256, 0.08), converter.MAGI2_DTYPE_W4_INT8)
                else:
                    add_t(tl, f"{pfx}mlp.pre_norm.weight", (3 * C,), [1.0 + v for v in rvec(3 * C, 0.1)], converter.MAGI2_DTYPE_F32)
                    add_t(tl, f"{pfx}mlp.split_linear.weight", (512, C), rmat(512, C, 0.08), converter.MAGI2_DTYPE_W4_INT8)
                    add_t(tl, f"{pfx}mlp.merge_linear.weight", (C, 512), rmat(C, 512, 0.08), converter.MAGI2_DTYPE_W4_INT8)
                    add_t(tl, f"{pfx}mlp.moe_mlp.router.weight", (6, 256), rmat(6, 256, 0.1), converter.MAGI2_DTYPE_F32)
                    add_t(tl, f"{pfx}mlp.moe_mlp.router.expert_bias", (6,), [0.55 * (i % 3) for i in range(6)], converter.MAGI2_DTYPE_F32)
                    add_t(tl, f"{pfx}mlp.shared_gate_up_proj.weight", (512, C), rmat(512, C, 0.08), converter.MAGI2_DTYPE_W4_INT8)
                    add_t(tl, f"{pfx}mlp.shared_down_proj.weight", (C, 256), rmat(C, 256, 0.08), converter.MAGI2_DTYPE_W4_INT8)
                    add_t(tl, f"{pfx}mlp.modality_gate_up_proj.weight", (3 * 512, C), rmat(3 * 512, C, 0.08), converter.MAGI2_DTYPE_W4_INT8)
                    add_t(tl, f"{pfx}mlp.modality_down_proj.weight", (3 * C, 256), rmat(3 * C, 256, 0.08), converter.MAGI2_DTYPE_W4_INT8)

                    # Pack O_DIRECT W3A8 MoE bundle (6 experts, d_head=256, f_exp=256)
                    gu_b = 512 * (((256 * 3) // 8) + (256 // 16) + 4)
                    dn_b = 256 * (((256 * 3) // 8) + (256 // 16) + 4)
                    stride = (gu_b + dn_b + 4095) & ~4095
                    base_off = 4096 + 4096
                    mhdr = struct.pack(
                        "<8s8I5Q",
                        b"MG2MOE21",
                        1,
                        l_idx,
                        converter.MAGI2_DTYPE_W3A8,
                        2,
                        3,
                        6,
                        256,
                        256,
                        gu_b,
                        dn_b,
                        stride,
                        base_off,
                        base_off + 6 * stride,
                    )
                    mhdr += b"\x00" * (4096 - len(mhdr))
                    deq_gu_exps = []
                    deq_dn_exps = []
                    cb_gu = b""
                    cb_dn = b""
                    exp_records = []
                    for _ in range(6):
                        g_planar, g_deq = pack_q_and_deq(rmat(512, 256, 0.08), converter.MAGI2_DTYPE_W3A8, 256)
                        d_planar, d_deq = pack_q_and_deq(rmat(256, 256, 0.08), converter.MAGI2_DTYPE_W3A8, 256)
                        cb_gu = g_planar[:32]
                        cb_dn = d_planar[:32]
                        g_pay = g_planar[64:]
                        d_pay = d_planar[64:]
                        self.assertEqual(len(g_pay), gu_b)
                        self.assertEqual(len(d_pay), dn_b)
                        exp_records.append(g_pay + d_pay + b"\x00" * (stride - gu_b - dn_b))
                        deq_gu_exps.append(g_deq)
                        deq_dn_exps.append(d_deq)
                    cb_page = cb_gu + cb_dn + b"\x00" * (4096 - 64)
                    with (rdir / f"moe_layer_{l_idx:02d}.mg2moe").open("wb") as mf:
                        mf.write(mhdr + cb_page)
                        for rec_b in exp_records:
                            mf.write(rec_b)
                    deq_weights[f"{pfx}mlp.moe_mlp.W_gate_up"] = deq_gu_exps
                    deq_weights[f"{pfx}mlp.moe_mlp.W_down"] = deq_dn_exps

            converter.pack_trunk_file(head_dir / "magi2-head.mg2trk", role=converter.MAGI2_ROLE_HEAD, cfg=cfg, layer_start=0, layer_end_inc=1, tensors=head_t, dmd2_fused=True)
            converter.pack_trunk_file(tail_dir / "magi2-tail.mg2trk", role=converter.MAGI2_ROLE_TAIL, cfg=cfg, layer_start=2, layer_end_inc=3, tensors=tail_t, dmd2_fused=True)

            total, valid = 71, 68
            base19 = [0, 1, 2, 0, 0, 1, 2, 0, 1, 0, 2, 0, 1, 0, 0, 1, 2, 0, 1]
            mod_seq = (base19 * 4)[:68] + [2, 2, 2]
            n_txt = sum(1 for m in mod_seq if m == 2)
            x_seq = [rvec(64, 0.5) for _ in range(total)]
            text_rows = [rvec(256, 0.5) for _ in range(n_txt)]
            coords_seq = [[float(i % 3), float(i % 4), 0.0, 0.0, 4.0, 1.0, 1.0, 4.0, 1.0, 1.0] for i in range(total)]
            time_seq = [rvec(64, 0.3) if i < valid else [0.0] * 64 for i in range(total)]

            shdr = struct.pack("<4s8I", b"MG2S", total, valid, n_txt, 10, 64, converter.MAGI2_DTYPE_F32, 107, 0)
            req_body = b"".join(
                [
                    shdr,
                    struct.pack(f"<{total * 64}f", *[v for r in x_seq for v in r]),
                    struct.pack(f"<{n_txt * 256}f", *[v for r in text_rows for v in r]),
                    struct.pack(f"<{total * 10}f", *[v for r in coords_seq for v in r]),
                    struct.pack(f"<{total}i", *mod_seq),
                    struct.pack(f"<{total * 64}f", *[v for r in time_seq for v in r]),
                ]
            )

            def run_pair(use_vulkan: bool) -> tuple[dict, list[float]]:
                th, tr, hh = _free_tcp_port(), _free_tcp_port(), _free_tcp_port()
                vk_flag = [] if use_vulkan else ["--no-vulkan"]
                tp = subprocess.Popen([str(server_bin), "--role", "tail", "--runtime-dir", str(tail_dir), "--http-port", str(th), "--rpc-port", str(tr), *vk_flag], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                hp = subprocess.Popen([str(server_bin), "--role", "head", "--runtime-dir", str(head_dir), "--http-port", str(hh), "--peer-host", "127.0.0.1", "--peer-port", str(tr), "--wire-quant", "f32", *vk_flag], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                try:
                    hlth = None
                    for _ in range(200):
                        try:
                            with urllib.request.urlopen(f"http://127.0.0.1:{hh}/health", timeout=0.5) as r:
                                hlth = json.loads(r.read().decode("utf-8"))
                            if hlth.get("status") == "ok" and hlth.get("peer_connected"):
                                break
                        except Exception:
                            pass
                        time.sleep(0.05)
                    self.assertIsNotNone(hlth)
                    self.assertTrue(hlth.get("peer_connected"))
                    req = urllib.request.Request(f"http://127.0.0.1:{hh}/v1/magi2/denoise_step", data=req_body, method="POST", headers={"Content-Type": "application/octet-stream"})
                    with urllib.request.urlopen(req, timeout=20) as resp:
                        out_b = resp.read()
                    return hlth, list(struct.unpack(f"<{total * 16}f", out_b))
                finally:
                    for p in (hh, th):
                        try:
                            urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{p}/v1/magi2/shutdown", data=b"", method="POST"), timeout=1.0)
                        except Exception:
                            pass
                    hp.terminate()
                    tp.terminate()
                    hp.communicate(timeout=5)
                    tp.communicate(timeout=5)

            cpu_health, cpu_vel = run_pair(use_vulkan=False)
            gpu_health, gpu_vel = run_pair(use_vulkan=True)
            self.assertFalse(cpu_health["vulkan_initialized"])
            if not gpu_health["vulkan_initialized"]:
                self.skipTest("No runtime Vulkan ICD available in test environment")

            cos_gpu_cpu = _cosine_similarity(cpu_vel, gpu_vel)
            self.assertGreater(
                cos_gpu_cpu,
                0.9995,
                f"v3 Vulkan GPU vs CPU parity failed: cos={cos_gpu_cpu:.6f} on device={gpu_health['vulkan_device']}",
            )
            ref_vel = [v for r in _ref_magi2_forward(cfg, deq_weights, x_seq, text_rows, coords_seq, mod_seq, time_seq, valid) for v in r]
            cos_ref_gpu = _cosine_similarity(ref_vel, gpu_vel)
            self.assertGreater(
                cos_ref_gpu,
                0.9995,
                f"v3 Vulkan GPU vs pure-Python reference parity failed: cos={cos_ref_gpu:.6f}",
            )

    def test_08_tp2_full_parallel_40l_allreduce_parity(self) -> None:
        """Verify live TP=2 Full-Parallel (all layers sharded 50/50 across TP0 + TP1 with GPU Aligned-Q8 & BF16 Ring All-Reduces + lockstep Euler loop) matches single-device reference."""
        if not Path("/usr/include/vulkan/vulkan.h").is_file() or converter.torch is None:
            self.skipTest("Vulkan headers or torch not installed on host")

        torch = converter.torch
        with tempfile.TemporaryDirectory(prefix="ps5_magi2_test_tp2_") as tmp_s:
            tmp = Path(tmp_s)
            build_dir = tmp / "build"
            embedded_hdr, _ = builder.compile_wave64_shaders(build_dir)
            host_rec = builder.build_host_server(build_dir, embedded_hdr, enable_host_vulkan=True)
            server_bin = Path(host_rec["binary"])
            lib = converter.compile_quantizer_lib(build_dir)

            # Global config: Hq=4, Hkv=2, D=128, C=512, F=512, mid=4096 (Hm=16, d_head=256), f_shr=512, f_mod=512
            # => Each TP=2 rank gets Hq=2, Hkv=1, Qsz=256, F=256, mid=2048 (Hm=8, d_head=256), f_shr=256, f_mod=256
            #    exercising v6 8-way StripedMoeStore + 3-ring continuous prefetch + 3+2+3 (6/8 head) SP+TP overlap!
            cfg = {
                "num_layers": 4,
                "hidden_size": 512,
                "head_dim": 128,
                "num_heads_q": 4,
                "num_heads_kv": 2,
                "video_in_channels": 16,
                "audio_in_channels": 16,
                "text_in_channels": 256,
                "intermediate_size": 512,
                "mm_layers": [0, 3],
                "mhc_config": {"num_stream": 4},
                "moe_config": {
                    "moe_layers": [1, 2],
                    "num_heads": 16,
                    "num_experts": 3,
                    "top_k": 2,
                    "route_scale": 5.16,
                    "split_merge_intermediate_size": 4096,
                    "expert_intermediate_size": 256,
                    "shared_expert_intermediate_size": 512,
                    "modality_specific_expert_intermediate_size": 512,
                },
            }

            rng = 135792468

            def rvec(n: int, sc: float = 0.06) -> list[float]:
                nonlocal rng
                out = []
                for _ in range(n):
                    rng = (1103515245 * rng + 12345) & 0x7FFFFFFF
                    out.append(((rng / float(0x3FFFFFFF)) - 1.0) * sc)
                return out

            def rmat(r: int, c: int, sc: float = 0.06) -> list[list[float]]:
                return [rvec(c, sc) for _ in range(r)]

            def quant_and_deq_t(t_f32, dt: int):
                raw = converter.quantize_tensor_2d(lib, t_f32, dt)
                t2d = t_f32.unsqueeze(0) if t_f32.ndim == 1 else t_f32
                deq = converter.dequantize_tensor_2d(lib, raw, dt, int(t2d.shape[0]), int(t2d.shape[1]))
                if t_f32.ndim == 1:
                    return raw, deq[0].tolist()
                return raw, deq.tolist()

            C, W, D, Hq, Hkv = 512, 2048, 128, 4, 2
            head_t, tail_t = [], []
            deq_weights: dict[str, list] = {}

            def add_tp_tensor(name: str, vals, dt: int, nmod: int = 1):
                t_full = torch.tensor(vals, dtype=torch.float32)
                s0, s1 = converter.shard_trunk_tensor_tp2(name, t_full, cfg, nmod)
                raw0, deq0 = quant_and_deq_t(s0, dt)
                raw1, deq1 = quant_and_deq_t(s1, dt)
                head_t.append((name, dt, tuple(int(x) for x in s0.shape), raw0))
                tail_t.append((name, dt, tuple(int(x) for x in s1.shape), raw1))
                t0_deq = torch.tensor(deq0, dtype=torch.float32)
                t1_deq = torch.tensor(deq1, dtype=torch.float32)
                # Reconstruct exact combined effective dequantized tensor for pure-Python single-device reference
                if name.endswith(".attention.sinks") or name.endswith(".split_linear.weight") or name.endswith(".router.weight") or name.endswith(".router.expert_bias"):
                    full_deq = torch.cat([t0_deq, t1_deq], dim=0)
                elif name.endswith(".attention.linear_g.weight"):
                    full_deq = torch.cat([t0_deq.view(nmod, Hq // 2, C), t1_deq.view(nmod, Hq // 2, C)], dim=1).reshape(-1, C)
                elif name.endswith(".attention.linear_qkv.weight"):
                    v0 = t0_deq.view(nmod, (Hq // 2) + 2 * (Hkv // 2), D, C)
                    v1 = t1_deq.view(nmod, (Hq // 2) + 2 * (Hkv // 2), D, C)
                    hq2, hkv2 = Hq // 2, Hkv // 2
                    full_deq = torch.cat(
                        [v0[:, :hq2], v1[:, :hq2], v0[:, hq2 : hq2 + hkv2], v1[:, hq2 : hq2 + hkv2], v0[:, hq2 + hkv2 :], v1[:, hq2 + hkv2 :]],
                        dim=1,
                    ).reshape(-1, C)
                elif name.endswith(".linear_proj.weight") or name.endswith("down_proj.weight") or name.endswith(".merge_linear.weight"):
                    full_deq = torch.cat([t0_deq, t1_deq], dim=1)
                elif name.endswith("gate_up_proj.weight"):
                    nm = 3 if ".modality_" in name else (nmod if ".mlp.gate_up_proj" in name else 1)
                    full_deq = torch.cat([t0_deq.view(nm, 2, -1, C), t1_deq.view(nm, 2, -1, C)], dim=2).reshape(-1, C)
                else:
                    full_deq = t0_deq
                deq_weights[name] = full_deq.tolist()

            add_tp_tensor("pre_adapter.video_embedder.weight", rmat(W, 16, 0.1), converter.MAGI2_DTYPE_F32)
            add_tp_tensor("pre_adapter.video_embedder.bias", rvec(W, 0.04), converter.MAGI2_DTYPE_F32)
            add_tp_tensor("pre_adapter.audio_embedder.weight", rmat(W, 16, 0.1), converter.MAGI2_DTYPE_F32)
            add_tp_tensor("pre_adapter.audio_embedder.bias", rvec(W, 0.04), converter.MAGI2_DTYPE_F32)
            add_tp_tensor("pre_adapter.text_embedder.weight", rmat(W, 256, 0.07), converter.MAGI2_DTYPE_BF16)
            add_tp_tensor("pre_adapter.text_embedder.bias", rvec(W, 0.04), converter.MAGI2_DTYPE_F32)
            add_tp_tensor("post_adapter.final_linear_video.weight", rmat(16, W, 0.05), converter.MAGI2_DTYPE_F32)
            add_tp_tensor("post_adapter.final_linear_audio.weight", rmat(16, W, 0.05), converter.MAGI2_DTYPE_F32)

            head_dir = tmp / "tp0_rt"
            tail_dir = tmp / "tp1_rt"
            head_dir.mkdir()
            tail_dir.mkdir()

            for l_idx in range(4):
                nmod = 3 if l_idx in (0, 3) else 1
                pfx = f"block.layers.{l_idx}."
                add_tp_tensor(f"{pfx}mhc_attn.proj.weight", rmat(nmod * 24, W, 0.03), converter.MAGI2_DTYPE_F32, nmod)
                add_tp_tensor(f"{pfx}mhc_attn.bias", rvec(24, 0.04), converter.MAGI2_DTYPE_F32)
                add_tp_tensor(f"{pfx}mhc_mlp.proj.weight", rmat(nmod * 24, W, 0.03), converter.MAGI2_DTYPE_F32, nmod)
                add_tp_tensor(f"{pfx}mhc_mlp.bias", rvec(24, 0.04), converter.MAGI2_DTYPE_F32)

                add_tp_tensor(f"{pfx}attention.pre_norm.weight", [1.0 + v for v in rvec(nmod * C, 0.1)], converter.MAGI2_DTYPE_F32, nmod)
                add_tp_tensor(f"{pfx}attention.linear_g.weight", rmat(nmod * Hq, C, 0.06), converter.MAGI2_DTYPE_F32, nmod)
                add_tp_tensor(f"{pfx}attention.linear_qkv.weight", rmat(nmod * (Hq + 2 * Hkv) * D, C, 0.06), converter.MAGI2_DTYPE_W4_INT8, nmod)
                add_tp_tensor(f"{pfx}attention.linear_proj.weight", rmat(nmod * C, Hq * D, 0.06), converter.MAGI2_DTYPE_W4_INT8, nmod)
                add_tp_tensor(f"{pfx}attention.q_norm.weight", [1.0 + v for v in rvec(nmod * D, 0.1)], converter.MAGI2_DTYPE_F32, nmod)
                add_tp_tensor(f"{pfx}attention.k_norm.weight", [1.0 + v for v in rvec(nmod * D, 0.1)], converter.MAGI2_DTYPE_F32, nmod)
                add_tp_tensor(f"{pfx}attention.sinks", rvec(Hq, 0.3), converter.MAGI2_DTYPE_F32)

                if l_idx in (0, 3):
                    add_tp_tensor(f"{pfx}mlp.pre_norm.weight", [1.0 + v for v in rvec(nmod * C, 0.1)], converter.MAGI2_DTYPE_F32, nmod)
                    add_tp_tensor(f"{pfx}mlp.gate_up_proj.weight", rmat(nmod * 1024, C, 0.06), converter.MAGI2_DTYPE_W4_INT8, nmod)
                    add_tp_tensor(f"{pfx}mlp.down_proj.weight", rmat(nmod * C, 512, 0.06), converter.MAGI2_DTYPE_W4_INT8, nmod)
                else:
                    add_tp_tensor(f"{pfx}mlp.pre_norm.weight", [1.0 + v for v in rvec(3 * C, 0.1)], converter.MAGI2_DTYPE_F32, 3)
                    add_tp_tensor(f"{pfx}mlp.split_linear.weight", rmat(4096, C, 0.06), converter.MAGI2_DTYPE_W4_INT8)
                    add_tp_tensor(f"{pfx}mlp.merge_linear.weight", rmat(C, 4096, 0.06), converter.MAGI2_DTYPE_W4_INT8)
                    add_tp_tensor(f"{pfx}mlp.moe_mlp.router.weight", rmat(48, 256, 0.1), converter.MAGI2_DTYPE_F32)
                    add_tp_tensor(f"{pfx}mlp.moe_mlp.router.expert_bias", [0.45 * (i % 3) for i in range(48)], converter.MAGI2_DTYPE_F32)
                    add_tp_tensor(f"{pfx}mlp.shared_gate_up_proj.weight", rmat(1024, C, 0.06), converter.MAGI2_DTYPE_W4_INT8)
                    add_tp_tensor(f"{pfx}mlp.shared_down_proj.weight", rmat(C, 512, 0.06), converter.MAGI2_DTYPE_W4_INT8)
                    add_tp_tensor(f"{pfx}mlp.modality_gate_up_proj.weight", rmat(3 * 1024, C, 0.06), converter.MAGI2_DTYPE_W4_INT8, 3)
                    add_tp_tensor(f"{pfx}mlp.modality_down_proj.weight", rmat(3 * C, 512, 0.06), converter.MAGI2_DTYPE_W4_INT8, 3)

                    # Pack 24 experts (Heads 0..7) on TP0 and 24 experts (Heads 8..15) on TP1!
                    gu_b = 512 * (((256 * 3) // 8) + (256 // 16) + 4)
                    dn_b = 256 * (((256 * 3) // 8) + (256 // 16) + 4)
                    stride = (gu_b + dn_b + 4095) & ~4095
                    base_off = 8192
                    mhdr = struct.pack("<8s8I5Q", b"MG2MOE21", 1, l_idx, converter.MAGI2_DTYPE_W3A8, 8, 3, 24, 256, 256, gu_b, dn_b, stride, base_off, base_off + 24 * stride)
                    mhdr += b"\x00" * (4096 - len(mhdr))
                    all_deq_gu, all_deq_dn = [], []
                    for rdir in (head_dir, tail_dir):
                        recs = []
                        cb_gu = cb_dn = b""
                        for _ in range(24):
                            gp, gdq = quant_and_deq_t(torch.tensor(rmat(512, 256, 0.06), dtype=torch.float32), converter.MAGI2_DTYPE_W3A8)
                            dp, ddq = quant_and_deq_t(torch.tensor(rmat(256, 256, 0.06), dtype=torch.float32), converter.MAGI2_DTYPE_W3A8)
                            cb_gu, cb_dn = gp[:32], dp[:32]
                            recs.append(gp[64:] + dp[64:] + b"\x00" * (stride - gu_b - dn_b))
                            all_deq_gu.append(gdq)
                            all_deq_dn.append(ddq)
                        with (rdir / f"moe_layer_{l_idx:02d}.mg2moe").open("wb") as mf:
                            mf.write(mhdr + cb_gu + cb_dn + b"\x00" * (4096 - 64))
                            for rb_i in recs:
                                mf.write(rb_i)
                    deq_weights[f"{pfx}mlp.moe_mlp.W_gate_up"] = all_deq_gu
                    deq_weights[f"{pfx}mlp.moe_mlp.W_down"] = all_deq_dn

            tp_cfg = converter.make_tp2_local_cfg(cfg)
            converter.pack_trunk_file(head_dir / "magi2-head.mg2trk", role=converter.MAGI2_ROLE_TP0, cfg=tp_cfg, layer_start=0, layer_end_inc=3, tensors=head_t, dmd2_fused=True, tp_degree=2, tp_rank=0)
            converter.pack_trunk_file(tail_dir / "magi2-tail.mg2trk", role=converter.MAGI2_ROLE_TP1, cfg=tp_cfg, layer_start=0, layer_end_inc=3, tensors=tail_t, dmd2_fused=True, tp_degree=2, tp_rank=1)

            total, valid = 71, 68
            base19 = [0, 1, 2, 0, 0, 1, 2, 0, 1, 0, 2, 0, 1, 0, 0, 1, 2, 0, 1]
            mod_seq = (base19 * 4)[:68] + [2, 2, 2]
            n_txt = sum(1 for m in mod_seq if m == 2)
            x_seq = [rvec(64, 0.5) for _ in range(total)]
            text_rows = [rvec(256, 0.5) for _ in range(n_txt)]
            coords_seq = [[float(i % 3), float(i % 4), 0.0, 0.0, 4.0, 1.0, 1.0, 4.0, 1.0, 1.0] for i in range(total)]
            time_seq = [rvec(64, 0.3) if i < valid else [0.0] * 64 for i in range(total)]

            ref_vel = [v for r in _ref_magi2_forward(cfg, deq_weights, x_seq, text_rows, coords_seq, mod_seq, time_seq, valid) for v in r]

            th, tr, hh = _free_tcp_port(), _free_tcp_port(), _free_tcp_port()
            tp = subprocess.Popen([str(server_bin), "--role", "tail", "--runtime-dir", str(tail_dir), "--http-port", str(th), "--rpc-port", str(tr)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            hp = subprocess.Popen([str(server_bin), "--role", "head", "--runtime-dir", str(head_dir), "--http-port", str(hh), "--peer-host", "127.0.0.1", "--peer-port", str(tr), "--wire-quant", "q8_0"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                hlth = None
                for _ in range(200):
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{hh}/health", timeout=0.5) as r:
                            hlth = json.loads(r.read().decode("utf-8"))
                        if hlth.get("status") == "ok" and hlth.get("peer_connected"):
                            break
                    except Exception:
                        pass
                    time.sleep(0.05)
                self.assertIsNotNone(hlth)
                self.assertTrue(hlth.get("peer_connected"))
                self.assertEqual(hlth["tp_degree"], 2)
                if not hlth["vulkan_initialized"]:
                    self.skipTest("No runtime Vulkan ICD available in test environment")

                # First verify Zero-Rewrite 16 KiB-aligned QD=8 O_DIRECT Lead-Offset DMA (+8192 B VkBuffer offset) on existing .mg2moe!
                for port_i in (hh, th):
                    breq = urllib.request.Request(f"http://127.0.0.1:{port_i}/v1/magi2/bench_nvme", data=b"", method="POST")
                    with urllib.request.urlopen(breq, timeout=20) as bresp:
                        bres = json.loads(bresp.read().decode("utf-8"))
                    self.assertEqual(bres["status"], "ok", f"bench_nvme failed on port {port_i}: {bres}")
                    self.assertGreater(bres["cold_read_mib_per_s"], 0.0)
                shdr0 = struct.pack("<4s8I", b"MG2S", total, valid, n_txt, 10, 64, converter.MAGI2_DTYPE_Q8_0, 207, 0)
                req0_body = b"".join(
                    [
                        shdr0,
                        struct.pack(f"<{total * 64}f", *[v for r in x_seq for v in r]),
                        struct.pack(f"<{n_txt * 256}f", *[v for r in text_rows for v in r]),
                        struct.pack(f"<{total * 10}f", *[v for r in coords_seq for v in r]),
                        struct.pack(f"<{total}i", *mod_seq),
                        struct.pack(f"<{total * 64}f", *[v for r in time_seq for v in r]),
                    ]
                )
                req0 = urllib.request.Request(f"http://127.0.0.1:{hh}/v1/magi2/denoise_step", data=req0_body, method="POST", headers={"Content-Type": "application/octet-stream"})
                with urllib.request.urlopen(req0, timeout=20) as resp0:
                    got0_vel = list(struct.unpack(f"<{total * 16}f", resp0.read()))
                cos0 = _cosine_similarity(ref_vel, got0_vel)
                self.assertGreater(cos0, 0.9995, f"TP2_Q8_ZERO_REWRITE_16K_DIRECT parity failed: cos={cos0:.6f}")

                # Also build and activate 8-way 16 KiB-aligned MG2STRP1 MoE stripe files on both TP0 and TP1!
                for port_i in (hh, th):
                    sreq = urllib.request.Request(f"http://127.0.0.1:{port_i}/v1/magi2/build_stripes", data=b"", method="POST")
                    with urllib.request.urlopen(sreq, timeout=20) as sresp:
                        sres = json.loads(sresp.read().decode("utf-8"))
                    self.assertEqual(sres["status"], "ok", f"build_stripes failed on port {port_i}: {sres}")
                    self.assertTrue(sres["moe_stripes_ready"])
                    self.assertGreater(sres["cold_read_mib_per_s"], 0.0)
                    with urllib.request.urlopen(f"http://127.0.0.1:{port_i}/health", timeout=5) as hresp:
                        hpost = json.loads(hresp.read().decode("utf-8"))
                    self.assertTrue(hpost["moe_stripes_ready"])

                for w_dt, label, min_cos in (
                    (converter.MAGI2_DTYPE_BF16, "TP2_BF16_LOSSLESS_V7", 0.9996),
                    (converter.MAGI2_DTYPE_Q8_0, "TP2_Q8_OVERLAPPED_V7", 0.9995),
                    (converter.MAGI2_DTYPE_Q4_HYBRID, "TP2_Q4_HYBRID_OVERLAPPED_V7", 0.9900),
                    (converter.MAGI2_DTYPE_Q4_0, "TP2_HADAMARD_NF4_OVERLAPPED_V7", 0.9700),
                ):
                    shdr = struct.pack("<4s8I", b"MG2S", total, valid, n_txt, 10, 64, w_dt, 208, 0)
                    req_body = b"".join(
                        [
                            shdr,
                            struct.pack(f"<{total * 64}f", *[v for r in x_seq for v in r]),
                            struct.pack(f"<{n_txt * 256}f", *[v for r in text_rows for v in r]),
                            struct.pack(f"<{total * 10}f", *[v for r in coords_seq for v in r]),
                            struct.pack(f"<{total}i", *mod_seq),
                            struct.pack(f"<{total * 64}f", *[v for r in time_seq for v in r]),
                        ]
                    )
                    req = urllib.request.Request(f"http://127.0.0.1:{hh}/v1/magi2/denoise_step", data=req_body, method="POST", headers={"Content-Type": "application/octet-stream"})
                    with urllib.request.urlopen(req, timeout=20) as resp:
                        got_vel = list(struct.unpack(f"<{total * 16}f", resp.read()))
                    cos = _cosine_similarity(ref_vel, got_vel)
                    self.assertGreater(cos, min_cos, f"{label} parity failed: cos={cos:.6f}")

                # Also verify 3-step lockstep TP=2 /v1/magi2/denoise_loop with Q4_HYBRID vs Q8_0:
                #   - Default (has_first_frame=0): 100% Exact Full-Attention + Modality-Aware Hybrid Wire (Video=Hadamard-NF4, Audio/Text=Always Q8_0!)
                #   - Optional Spark (has_first_frame=2): Spark Sparse Attention on steps 2..3 + Modality-Aware Hybrid Wire!
                tot_l, val_l, vid_l, aud_l, n_txt_l = 530, 528, 512, 8, 10
                mod_loop = [0] * vid_l + [1] * aud_l + [2] * n_txt_l
                txt_l = [rvec(256, 0.5) for _ in range(n_txt_l)]
                coords_l = [[float(i % 4), float(i % 8), 0.0, 0.0, 8.0, 1.0, 1.0, 8.0, 1.0, 1.0] for i in range(tot_l)]
                vid_i = rvec(vid_l * 16, 0.5)
                aud_i = rvec(aud_l * 16, 0.5)
                loop_outs: dict[tuple[int, int], list[float]] = {}
                for loop_dt, loop_ff, sid in (
                    (converter.MAGI2_DTYPE_Q8_0, 0, 209),
                    (converter.MAGI2_DTYPE_Q4_HYBRID, 0, 210),
                    (converter.MAGI2_DTYPE_Q4_HYBRID, 2, 211),
                ):
                    lhdr = struct.pack("<4s10I2fI", b"MG2L", tot_l, val_l, vid_l, 8, aud_l, n_txt_l, 10, 3, loop_ff, loop_dt, 7.0, 3.0, sid)
                    lbody = b"".join(
                        [
                            lhdr,
                            struct.pack(f"<{tot_l * 64}f", *([0.0] * (tot_l * 64))),
                            struct.pack(f"<{vid_l * 16}f", *vid_i),
                            struct.pack(f"<{aud_l * 16}f", *aud_i),
                            struct.pack(f"<{n_txt_l * 256}f", *[v for r in txt_l for v in r]),
                            struct.pack(f"<{tot_l * 10}f", *[v for r in coords_l for v in r]),
                            struct.pack(f"<{tot_l}i", *mod_loop),
                        ]
                    )
                    lreq = urllib.request.Request(f"http://127.0.0.1:{hh}/v1/magi2/denoise_loop", data=lbody, method="POST", headers={"Content-Type": "application/octet-stream"})
                    with urllib.request.urlopen(lreq, timeout=90) as lresp:
                        lout = list(struct.unpack(f"<{(vid_l + aud_l) * 16}f", lresp.read()))
                    self.assertTrue(all(math.isfinite(v) for v in lout))
                    self.assertNotEqual(lout[: vid_l * 16], vid_i)
                    loop_outs[(loop_dt, loop_ff)] = lout
                ref_q8_full = loop_outs[(converter.MAGI2_DTYPE_Q8_0, 0)]
                cnd_q4_full = loop_outs[(converter.MAGI2_DTYPE_Q4_HYBRID, 0)]
                cnd_q4_spk  = loop_outs[(converter.MAGI2_DTYPE_Q4_HYBRID, 2)]
                cos_hybrid_loop = _cosine_similarity(ref_q8_full, cnd_q4_full)
                cos_hybrid_aud  = _cosine_similarity(ref_q8_full[vid_l * 16 :], cnd_q4_full[vid_l * 16 :])
                cos_spark_loop  = _cosine_similarity(ref_q8_full, cnd_q4_spk)
                self.assertGreater(cos_hybrid_loop, 0.9980, f"3-step Full-Attn Q4_HYBRID vs Q8_0 loop parity failed: cos={cos_hybrid_loop:.6f}")
                self.assertGreater(cos_hybrid_aud, 0.9995, f"3-step Modality-Aware Audio Q8_0 parity failed: aud_cos={cos_hybrid_aud:.6f}")
                self.assertGreater(cos_spark_loop, 0.9950, f"3-step Optional-Spark Q4_HYBRID vs Q8_0 loop parity failed: cos={cos_spark_loop:.6f}")
            finally:
                for p in (hh, th):
                    try:
                        urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{p}/v1/magi2/shutdown", data=b"", method="POST"), timeout=1.0)
                    except Exception:
                        pass
                hp.terminate()
                tp.terminate()
                hp.communicate(timeout=5)
                tp.communicate(timeout=5)

            # Verify v8 5-step TP=2 Top-8 MoE denoise_loop (B-5 Intermediate-Step Video-Only Dynamic Expert Pruning + Split-KV FlashAttention!)
            cfg_k8 = {
                "num_layers": 4,
                "hidden_size": 256,
                "head_dim": 128,
                "num_heads_q": 4,
                "num_heads_kv": 2,
                "video_in_channels": 16,
                "audio_in_channels": 16,
                "text_in_channels": 256,
                "intermediate_size": 512,
                "mm_layers": [0, 3],
                "mhc_config": {"num_stream": 4},
                "moe_config": {
                    "moe_layers": [1, 2],
                    "num_heads": 2,
                    "num_experts": 10,
                    "top_k": 8,
                    "route_scale": 5.16,
                    "split_merge_intermediate_size": 512,
                    "expert_intermediate_size": 256,
                    "shared_expert_intermediate_size": 512,
                    "modality_specific_expert_intermediate_size": 512,
                },
            }
            g_k8 = torch.Generator("cpu").manual_seed(20261231)
            ut = lambda shape, sc=0.05: (torch.rand(shape, generator=g_k8, dtype=torch.float32) * 2.0 - 1.0) * sc
            k8_head_t, k8_tail_t = [], []

            def add_k8_tp(name: str, t_full, dt: int, nmod: int = 1):
                s0, s1 = converter.shard_trunk_tensor_tp2(name, t_full, cfg_k8, nmod)
                k8_head_t.append((name, dt, tuple(int(x) for x in s0.shape), converter.quantize_tensor_2d(lib, s0, dt)))
                k8_tail_t.append((name, dt, tuple(int(x) for x in s1.shape), converter.quantize_tensor_2d(lib, s1, dt)))

            W8, C8 = 1024, 256
            add_k8_tp("pre_adapter.video_embedder.weight", ut((W8, 16), 0.1), converter.MAGI2_DTYPE_F32)
            add_k8_tp("pre_adapter.video_embedder.bias", ut((W8,), 0.04), converter.MAGI2_DTYPE_F32)
            add_k8_tp("pre_adapter.audio_embedder.weight", ut((W8, 16), 0.1), converter.MAGI2_DTYPE_F32)
            add_k8_tp("pre_adapter.audio_embedder.bias", ut((W8,), 0.04), converter.MAGI2_DTYPE_F32)
            add_k8_tp("pre_adapter.text_embedder.weight", ut((W8, 256), 0.07), converter.MAGI2_DTYPE_BF16)
            add_k8_tp("pre_adapter.text_embedder.bias", ut((W8,), 0.04), converter.MAGI2_DTYPE_F32)
            add_k8_tp("post_adapter.final_linear_video.weight", ut((16, W8), 0.05), converter.MAGI2_DTYPE_F32)
            add_k8_tp("post_adapter.final_linear_audio.weight", ut((16, W8), 0.05), converter.MAGI2_DTYPE_F32)

            k8_hdir = tmp / "tp0_k8"
            k8_tdir = tmp / "tp1_k8"
            k8_hdir.mkdir()
            k8_tdir.mkdir()
            for l_idx in range(4):
                nmod = 3 if l_idx in (0, 3) else 1
                pfx = f"block.layers.{l_idx}."
                add_k8_tp(f"{pfx}mhc_attn.proj.weight", ut((nmod * 24, W8), 0.03), converter.MAGI2_DTYPE_F32, nmod)
                add_k8_tp(f"{pfx}mhc_attn.bias", ut((24,), 0.04), converter.MAGI2_DTYPE_F32)
                add_k8_tp(f"{pfx}mhc_mlp.proj.weight", ut((nmod * 24, W8), 0.03), converter.MAGI2_DTYPE_F32, nmod)
                add_k8_tp(f"{pfx}mhc_mlp.bias", ut((24,), 0.04), converter.MAGI2_DTYPE_F32)
                add_k8_tp(f"{pfx}attention.pre_norm.weight", 1.0 + ut((nmod * C8,), 0.1), converter.MAGI2_DTYPE_F32, nmod)
                add_k8_tp(f"{pfx}attention.linear_g.weight", ut((nmod * 4, C8), 0.06), converter.MAGI2_DTYPE_F32, nmod)
                add_k8_tp(f"{pfx}attention.linear_qkv.weight", ut((nmod * 8 * 128, C8), 0.06), converter.MAGI2_DTYPE_W4_INT8, nmod)
                add_k8_tp(f"{pfx}attention.linear_proj.weight", ut((nmod * C8, 4 * 128), 0.06), converter.MAGI2_DTYPE_W4_INT8, nmod)
                add_k8_tp(f"{pfx}attention.q_norm.weight", 1.0 + ut((nmod * 128,), 0.1), converter.MAGI2_DTYPE_F32, nmod)
                add_k8_tp(f"{pfx}attention.k_norm.weight", 1.0 + ut((nmod * 128,), 0.1), converter.MAGI2_DTYPE_F32, nmod)
                add_k8_tp(f"{pfx}attention.sinks", ut((4,), 0.3), converter.MAGI2_DTYPE_F32)
                if l_idx in (0, 3):
                    add_k8_tp(f"{pfx}mlp.pre_norm.weight", 1.0 + ut((nmod * C8,), 0.1), converter.MAGI2_DTYPE_F32, nmod)
                    add_k8_tp(f"{pfx}mlp.gate_up_proj.weight", ut((nmod * 1024, C8), 0.06), converter.MAGI2_DTYPE_W4_INT8, nmod)
                    add_k8_tp(f"{pfx}mlp.down_proj.weight", ut((nmod * C8, 512), 0.06), converter.MAGI2_DTYPE_W4_INT8, nmod)
                else:
                    add_k8_tp(f"{pfx}mlp.pre_norm.weight", 1.0 + ut((3 * C8,), 0.1), converter.MAGI2_DTYPE_F32, 3)
                    add_k8_tp(f"{pfx}mlp.split_linear.weight", ut((512, C8), 0.06), converter.MAGI2_DTYPE_W4_INT8)
                    add_k8_tp(f"{pfx}mlp.merge_linear.weight", ut((C8, 512), 0.06), converter.MAGI2_DTYPE_W4_INT8)
                    add_k8_tp(f"{pfx}mlp.moe_mlp.router.weight", ut((20, 256), 1.8), converter.MAGI2_DTYPE_F32)
                    # Strong dynamic range across 10 experts so both Top-6 cap AND < 20/256 L1 cutoff trigger on video tokens!
                    ebias = torch.tensor([1.6 - 0.32 * (i % 10) for i in range(20)], dtype=torch.float32)
                    add_k8_tp(f"{pfx}mlp.moe_mlp.router.expert_bias", ebias, converter.MAGI2_DTYPE_F32)
                    add_k8_tp(f"{pfx}mlp.shared_gate_up_proj.weight", ut((1024, C8), 0.06), converter.MAGI2_DTYPE_W4_INT8)
                    add_k8_tp(f"{pfx}mlp.shared_down_proj.weight", ut((C8, 512), 0.06), converter.MAGI2_DTYPE_W4_INT8)
                    add_k8_tp(f"{pfx}mlp.modality_gate_up_proj.weight", ut((3 * 1024, C8), 0.06), converter.MAGI2_DTYPE_W4_INT8, 3)
                    add_k8_tp(f"{pfx}mlp.modality_down_proj.weight", ut((3 * C8, 512), 0.06), converter.MAGI2_DTYPE_W4_INT8, 3)

                    gu_b8 = 512 * (((256 * 3) // 8) + (256 // 16) + 4)
                    dn_b8 = 256 * (((256 * 3) // 8) + (256 // 16) + 4)
                    stride8 = (gu_b8 + dn_b8 + 4095) & ~4095
                    mhdr8 = struct.pack("<8s8I5Q", b"MG2MOE21", 1, l_idx, converter.MAGI2_DTYPE_W3A8, 1, 10, 10, 256, 256, gu_b8, dn_b8, stride8, 8192, 8192 + 10 * stride8)
                    mhdr8 += b"\x00" * (4096 - len(mhdr8))
                    for rdir8 in (k8_hdir, k8_tdir):
                        recs8 = []
                        cb_gu8 = cb_dn8 = b""
                        for _ in range(10):
                            gp8 = converter.quantize_tensor_2d(lib, ut((512, 256), 0.05), converter.MAGI2_DTYPE_W3A8)
                            dp8 = converter.quantize_tensor_2d(lib, ut((256, 256), 0.05), converter.MAGI2_DTYPE_W3A8)
                            cb_gu8, cb_dn8 = gp8[:32], dp8[:32]
                            recs8.append(gp8[64:] + dp8[64:] + b"\x00" * (stride8 - gu_b8 - dn_b8))
                        with (rdir8 / f"moe_layer_{l_idx:02d}.mg2moe").open("wb") as mf8:
                            mf8.write(mhdr8 + cb_gu8 + cb_dn8 + b"\x00" * (4096 - 64))
                            for rb8 in recs8:
                                mf8.write(rb8)

            tp_cfg8 = converter.make_tp2_local_cfg(cfg_k8)
            converter.pack_trunk_file(k8_hdir / "magi2-head.mg2trk", role=converter.MAGI2_ROLE_TP0, cfg=tp_cfg8, layer_start=0, layer_end_inc=3, tensors=k8_head_t, dmd2_fused=True, tp_degree=2, tp_rank=0)
            converter.pack_trunk_file(k8_tdir / "magi2-tail.mg2trk", role=converter.MAGI2_ROLE_TP1, cfg=tp_cfg8, layer_start=0, layer_end_inc=3, tensors=k8_tail_t, dmd2_fused=True, tp_degree=2, tp_rank=1)

            th8, tr8, hh8 = _free_tcp_port(), _free_tcp_port(), _free_tcp_port()
            tp8 = subprocess.Popen([str(server_bin), "--role", "tail", "--runtime-dir", str(k8_tdir), "--http-port", str(th8), "--rpc-port", str(tr8)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            hp8 = subprocess.Popen([str(server_bin), "--role", "head", "--runtime-dir", str(k8_hdir), "--http-port", str(hh8), "--peer-host", "127.0.0.1", "--peer-port", str(tr8), "--wire-quant", "q4_hybrid"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                hlth8 = None
                for _ in range(200):
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{hh8}/health", timeout=0.5) as r8:
                            hlth8 = json.loads(r8.read().decode("utf-8"))
                        if hlth8.get("status") == "ok" and hlth8.get("peer_connected"):
                            break
                    except Exception:
                        pass
                    time.sleep(0.05)
                self.assertIsNotNone(hlth8)
                self.assertTrue(hlth8.get("peer_connected"))
                tot8, val8, vid8, aud8, txt8 = 340, 338, 320, 8, 12
                mod8 = [0] * vid8 + [1] * aud8 + [2] * txt8
                t_rows8 = ut((txt8, 256), 0.5).reshape(-1).tolist()
                coords8 = [v for i in range(tot8) for v in (float(i % 5), float(i % 8), 0.0, 0.0, 5.0, 1.0, 1.0, 8.0, 1.0, 1.0)]
                vid_i8 = ut((vid8 * 16,), 0.5).tolist()
                aud_i8 = ut((aud8 * 16,), 0.5).tolist()
                outs8: dict[int, list[float]] = {}
                for dt8, sid8 in ((converter.MAGI2_DTYPE_Q8_0, 301), (converter.MAGI2_DTYPE_Q4_HYBRID, 302)):
                    lh8 = struct.pack("<4s10I2fI", b"MG2L", tot8, val8, vid8, 5, aud8, txt8, 10, 5, 0, dt8, 7.0, 3.0, sid8)
                    lb8 = b"".join([
                        lh8,
                        struct.pack(f"<{tot8 * 64}f", *([0.0] * (tot8 * 64))),
                        struct.pack(f"<{vid8 * 16}f", *vid_i8),
                        struct.pack(f"<{aud8 * 16}f", *aud_i8),
                        struct.pack(f"<{txt8 * 256}f", *t_rows8),
                        struct.pack(f"<{tot8 * 10}f", *coords8),
                        struct.pack(f"<{tot8}i", *mod8),
                    ])
                    lreq8 = urllib.request.Request(f"http://127.0.0.1:{hh8}/v1/magi2/denoise_loop", data=lb8, method="POST", headers={"Content-Type": "application/octet-stream"})
                    with urllib.request.urlopen(lreq8, timeout=30) as lr8:
                        o8 = list(struct.unpack(f"<{(vid8 + aud8) * 16}f", lr8.read()))
                    self.assertTrue(all(math.isfinite(v) for v in o8))
                    outs8[dt8] = o8
                cos_k8 = _cosine_similarity(outs8[converter.MAGI2_DTYPE_Q8_0], outs8[converter.MAGI2_DTYPE_Q4_HYBRID])
                self.assertGreater(cos_k8, 0.9900, f"5-step Top-8 Video Dynamic Pruning + Split-KV Q4_HYBRID vs Q8_0 parity failed: cos={cos_k8:.6f}")
            finally:
                for p8 in (hh8, th8):
                    try:
                        urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{p8}/v1/magi2/shutdown", data=b"", method="POST"), timeout=1.0)
                    except Exception:
                        pass
                hp8.terminate()
                tp8.terminate()
                hp8.communicate(timeout=5)
                tp8.communicate(timeout=5)

    def test_09_http_content_length_bounds_and_latent_compare_cli(self) -> None:
        """Verify HTTP Content-Length 128 MiB cap (413 Payload Too Large without OOM crash) and compare_magi2_latents.py CLI."""
        with tempfile.TemporaryDirectory(prefix="ps5_magi2_test_sec_") as tmp_s:
            tmp = Path(tmp_s)
            build_dir = tmp / "build"
            embedded_hdr, _ = builder.compile_wave64_shaders(build_dir)
            host_rec = builder.build_host_server(build_dir, embedded_hdr, enable_host_vulkan=False)
            server_bin = Path(host_rec["binary"])

            cfg = {
                "num_layers": 1,
                "hidden_size": 64,
                "head_dim": 64,
                "num_heads_q": 1,
                "num_heads_kv": 1,
                "video_in_channels": 16,
                "audio_in_channels": 16,
                "text_in_channels": 64,
                "intermediate_size": 64,
                "mm_layers": [0],
                "mhc_config": {"num_stream": 4},
                "moe_config": {
                    "moe_layers": [],
                    "num_heads": 1,
                    "num_experts": 1,
                    "top_k": 1,
                    "route_scale": 5.16,
                    "split_merge_intermediate_size": 64,
                    "expert_intermediate_size": 64,
                    "shared_expert_intermediate_size": 64,
                    "modality_specific_expert_intermediate_size": 64,
                },
            }
            rt_dir = tmp / "rt"
            rt_dir.mkdir()
            z = lambda n: struct.pack(f"<{n}f", *([0.0] * n))
            tensors = [
                ("pre_adapter.video_embedder.weight", converter.MAGI2_DTYPE_F32, (256, 16), z(256 * 16)),
                ("pre_adapter.video_embedder.bias", converter.MAGI2_DTYPE_F32, (256,), z(256)),
            ]
            converter.pack_trunk_file(rt_dir / "magi2-standalone.mg2trk", role=converter.MAGI2_ROLE_STANDALONE, cfg=cfg, layer_start=0, layer_end_inc=0, tensors=tensors, dmd2_fused=True)

            port = _free_tcp_port()
            proc = subprocess.Popen([str(server_bin), "--role", "standalone", "--runtime-dir", str(rt_dir), "--http-port", str(port), "--no-vulkan"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                for _ in range(100):
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.5) as r:
                            if r.status == 200:
                                break
                    except Exception:
                        time.sleep(0.03)

                def raw_http(hdr_bytes: bytes) -> bytes:
                    with socket.create_connection(("127.0.0.1", port), timeout=5.0) as s:
                        s.sendall(hdr_bytes)
                        chunks = []
                        while True:
                            d = s.recv(4096)
                            if not d:
                                break
                            chunks.append(d)
                        return b"".join(chunks)

                # 1) Huge Content-Length (1 TiB) MUST return 413 Payload Too Large immediately without allocating
                resp_huge = raw_http(b"POST /v1/magi2/denoise_step HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 1099511627776\r\n\r\n")
                self.assertIn(b"HTTP/1.1 413 Payload Too Large", resp_huge)

                # 2) ULLONG_MAX overflow Content-Length MUST also return 413 Payload Too Large
                resp_ovf = raw_http(b"POST /v1/magi2/denoise_loop HTTP/1.1\r\nHost: 127.0.0.1\r\ncOnTeNt-LeNgTh: 99999999999999999999999999999\r\n\r\n")
                self.assertIn(b"HTTP/1.1 413 Payload Too Large", resp_ovf)

                # 3) Negative Content-Length MUST return 400 Bad Request (never wrap around via strtoull!)
                resp_neg = raw_http(b"POST /v1/magi2/denoise_step HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: -16\r\n\r\n")
                self.assertIn(b"HTTP/1.1 400 Bad Request", resp_neg)

                # 4) Server MUST remain alive and healthy after all rejected requests
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r2:
                    hlth2 = json.loads(r2.read().decode("utf-8"))
                self.assertEqual(hlth2["status"], "ok")
            finally:
                try:
                    urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/magi2/shutdown", data=b"", method="POST"), timeout=1.0)
                except Exception:
                    pass
                proc.terminate()
                proc.communicate(timeout=5)

            # 5) Verify reproducible tools/compare_magi2_latents.py CLI if torch is available
            if converter.torch is not None:
                torch = converter.torch
                g = torch.Generator("cpu").manual_seed(7)
                v_ref = torch.randn((48, 4, 8, 10), generator=g, dtype=torch.float32)
                a_ref = torch.randn((16, 64), generator=g, dtype=torch.float32)
                v_cnd = v_ref + 0.02 * torch.randn(v_ref.shape, generator=g, dtype=torch.float32)
                a_cnd = a_ref + 0.005 * torch.randn(a_ref.shape, generator=g, dtype=torch.float32)
                p_ref = tmp / "ref.latents.pt"
                p_cnd = tmp / "cand.latents.pt"
                torch.save({"v_lat": v_ref, "a_lat": a_ref, "seed": 42, "steps": 6}, p_ref)
                torch.save({"v_lat": v_cnd, "a_lat": a_cnd, "seed": 42, "steps": 6}, p_cnd)
                out_js = subprocess.check_output(
                    [sys.executable, str(ROOT / "tools/compare_magi2_latents.py"), "--ref", str(p_ref), "--cand", str(p_cnd), "--json"],
                    text=True,
                )
                rep = json.loads(out_js)
                self.assertGreater(rep["video"]["cosine"], 0.999)
                self.assertGreater(rep["audio"]["cosine"], 0.9999)
                self.assertEqual(rep["metadata_mismatches"], [])

    def test_10_v9_6layer_6step_overlapped_parity_and_defaults(self) -> None:
        """Verify q4_hybrid client/stager defaults, 6-layer 6-step BF16 vs v9 overlapped Q8_0 cos (~0.9998), and 4-window wait_async profile."""
        import inspect
        import magi2_client_pipeline as client_pipe

        # 1) Verify q4_hybrid is the canonical default across client CLI, client APIs, and stager
        self.assertEqual(
            inspect.signature(client_pipe.run_dual_ps5_denoise_step).parameters["wire_dtype"].default,
            converter.MAGI2_DTYPE_Q4_HYBRID,
        )
        self.assertEqual(
            inspect.signature(client_pipe.run_dual_ps5_denoise_loop).parameters["wire_dtype"].default,
            converter.MAGI2_DTYPE_Q4_HYBRID,
        )
        self.assertEqual(
            inspect.signature(stager.stage_node).parameters["wire_quant"].default,
            "q4_hybrid",
        )
        help_client = subprocess.check_output(
            [sys.executable, str(ROOT / "tools/magi2_client_pipeline.py"), "--help"], text=True
        )
        self.assertIn("--wire-quant {q4_hybrid,q8_0,q4_0,bf16,f32}", help_client)
        self.assertIn("--preset {exact,balanced,turbo}", help_client)
        self.assertNotIn("{exact,balanced,fast", help_client)
        self.assertIn("default: balanced", help_client)

        if not Path("/usr/include/vulkan/vulkan.h").is_file() or converter.torch is None:
            self.skipTest("Vulkan headers or PyTorch not installed on host")

        torch = converter.torch
        with tempfile.TemporaryDirectory(prefix="ps5_magi2_test_v9_6l6s_") as tmp_s:
            tmp = Path(tmp_s)
            build_dir = tmp / "build"
            embedded_hdr, _ = builder.compile_wave64_shaders(build_dir)
            host_rec = builder.build_host_server(build_dir, embedded_hdr, enable_host_vulkan=True)
            server_bin = Path(host_rec["binary"])
            lib = converter.compile_quantizer_lib(build_dir)

            # 6 layers (0, 5 Dense + 1..4 MoE), 16 heads (8/rank), E=8 == Top-8 (fixed expert selection -> isolates engine parity from discrete Top-8 flips)
            cfg = {
                "num_layers": 6,
                "hidden_size": 512,
                "head_dim": 128,
                "num_heads_q": 8,
                "num_heads_kv": 2,
                "video_in_channels": 16,
                "audio_in_channels": 16,
                "text_in_channels": 256,
                "intermediate_size": 512,
                "mm_layers": [0, 5],
                "mhc_config": {"num_stream": 4},
                "moe_config": {
                    "moe_layers": [1, 2, 3, 4],
                    "num_heads": 16,
                    "num_experts": 8,
                    "top_k": 8,
                    "route_scale": 5.16,
                    "split_merge_intermediate_size": 4096,
                    "expert_intermediate_size": 256,
                    "shared_expert_intermediate_size": 512,
                    "modality_specific_expert_intermediate_size": 512,
                },
            }
            g = torch.Generator("cpu").manual_seed(42)
            ut = lambda shape, sc=0.06: (torch.rand(shape, generator=g, dtype=torch.float32) * 2.0 - 1.0) * sc
            C, W, D, Hq, Hkv = 512, 2048, 128, 8, 2
            head_t, tail_t = [], []

            def add_tp(name: str, t_full, dt: int, nmod: int = 1):
                s0, s1 = converter.shard_trunk_tensor_tp2(name, t_full, cfg, nmod)
                head_t.append((name, dt, tuple(int(x) for x in s0.shape), converter.quantize_tensor_2d(lib, s0, dt)))
                tail_t.append((name, dt, tuple(int(x) for x in s1.shape), converter.quantize_tensor_2d(lib, s1, dt)))

            add_tp("pre_adapter.video_embedder.weight", ut((W, 16), 0.1), converter.MAGI2_DTYPE_F32)
            add_tp("pre_adapter.video_embedder.bias", ut((W,), 0.04), converter.MAGI2_DTYPE_F32)
            add_tp("pre_adapter.audio_embedder.weight", ut((W, 16), 0.1), converter.MAGI2_DTYPE_F32)
            add_tp("pre_adapter.audio_embedder.bias", ut((W,), 0.04), converter.MAGI2_DTYPE_F32)
            add_tp("pre_adapter.text_embedder.weight", ut((W, 256), 0.07), converter.MAGI2_DTYPE_BF16)
            add_tp("pre_adapter.text_embedder.bias", ut((W,), 0.04), converter.MAGI2_DTYPE_F32)
            add_tp("post_adapter.final_linear_video.weight", ut((16, W), 0.05), converter.MAGI2_DTYPE_F32)
            add_tp("post_adapter.final_linear_audio.weight", ut((16, W), 0.05), converter.MAGI2_DTYPE_F32)

            head_dir, tail_dir = tmp / "tp0", tmp / "tp1"
            head_dir.mkdir()
            tail_dir.mkdir()
            for l_idx in range(6):
                nmod = 3 if l_idx in (0, 5) else 1
                pfx = f"block.layers.{l_idx}."
                add_tp(f"{pfx}mhc_attn.proj.weight", ut((nmod * 24, W), 0.03), converter.MAGI2_DTYPE_F32, nmod)
                add_tp(f"{pfx}mhc_attn.bias", ut((24,), 0.04), converter.MAGI2_DTYPE_F32)
                add_tp(f"{pfx}mhc_mlp.proj.weight", ut((nmod * 24, W), 0.03), converter.MAGI2_DTYPE_F32, nmod)
                add_tp(f"{pfx}mhc_mlp.bias", ut((24,), 0.04), converter.MAGI2_DTYPE_F32)
                add_tp(f"{pfx}attention.pre_norm.weight", 1.0 + ut((nmod * C,), 0.1), converter.MAGI2_DTYPE_F32, nmod)
                add_tp(f"{pfx}attention.linear_g.weight", ut((nmod * Hq, C), 0.06), converter.MAGI2_DTYPE_F32, nmod)
                add_tp(f"{pfx}attention.linear_qkv.weight", ut((nmod * (Hq + 2 * Hkv) * D, C), 0.06), converter.MAGI2_DTYPE_W4_INT8, nmod)
                add_tp(f"{pfx}attention.linear_proj.weight", ut((nmod * C, Hq * D), 0.06), converter.MAGI2_DTYPE_W4_INT8, nmod)
                add_tp(f"{pfx}attention.q_norm.weight", 1.0 + ut((nmod * D,), 0.1), converter.MAGI2_DTYPE_F32, nmod)
                add_tp(f"{pfx}attention.k_norm.weight", 1.0 + ut((nmod * D,), 0.1), converter.MAGI2_DTYPE_F32, nmod)
                add_tp(f"{pfx}attention.sinks", ut((Hq,), 0.3), converter.MAGI2_DTYPE_F32)
                if l_idx in (0, 5):
                    add_tp(f"{pfx}mlp.pre_norm.weight", 1.0 + ut((nmod * C,), 0.1), converter.MAGI2_DTYPE_F32, nmod)
                    add_tp(f"{pfx}mlp.gate_up_proj.weight", ut((nmod * 1024, C), 0.06), converter.MAGI2_DTYPE_W4_INT8, nmod)
                    add_tp(f"{pfx}mlp.down_proj.weight", ut((nmod * C, 512), 0.06), converter.MAGI2_DTYPE_W4_INT8, nmod)
                else:
                    add_tp(f"{pfx}mlp.pre_norm.weight", 1.0 + ut((3 * C,), 0.1), converter.MAGI2_DTYPE_F32, 3)
                    add_tp(f"{pfx}mlp.split_linear.weight", ut((4096, C), 0.06), converter.MAGI2_DTYPE_W4_INT8)
                    add_tp(f"{pfx}mlp.merge_linear.weight", ut((C, 4096), 0.06), converter.MAGI2_DTYPE_W4_INT8)
                    add_tp(f"{pfx}mlp.moe_mlp.router.weight", ut((128, 256), 0.4), converter.MAGI2_DTYPE_F32)
                    add_tp(f"{pfx}mlp.moe_mlp.router.expert_bias", ut((128,), 0.3), converter.MAGI2_DTYPE_F32)
                    add_tp(f"{pfx}mlp.shared_gate_up_proj.weight", ut((1024, C), 0.06), converter.MAGI2_DTYPE_W4_INT8)
                    add_tp(f"{pfx}mlp.shared_down_proj.weight", ut((C, 512), 0.06), converter.MAGI2_DTYPE_W4_INT8)
                    add_tp(f"{pfx}mlp.modality_gate_up_proj.weight", ut((3 * 1024, C), 0.06), converter.MAGI2_DTYPE_W4_INT8, 3)
                    add_tp(f"{pfx}mlp.modality_down_proj.weight", ut((3 * C, 512), 0.06), converter.MAGI2_DTYPE_W4_INT8, 3)
                    gu_b = 512 * (((256 * 3) // 8) + (256 // 16) + 4)
                    dn_b = 256 * (((256 * 3) // 8) + (256 // 16) + 4)
                    stride = (gu_b + dn_b + 4095) & ~4095
                    base_off = 8192
                    mhdr = struct.pack("<8s8I5Q", b"MG2MOE21", 1, l_idx, converter.MAGI2_DTYPE_W3A8, 8, 8, 64, 256, 256, gu_b, dn_b, stride, base_off, base_off + 64 * stride)
                    mhdr += b"\x00" * (4096 - len(mhdr))
                    for rdir in (head_dir, tail_dir):
                        recs, cb_gu, cb_dn = [], b"", b""
                        for _ in range(64):
                            gp = converter.quantize_tensor_2d(lib, ut((512, 256), 0.06), converter.MAGI2_DTYPE_W3A8)
                            dp = converter.quantize_tensor_2d(lib, ut((256, 256), 0.06), converter.MAGI2_DTYPE_W3A8)
                            cb_gu, cb_dn = gp[:32], dp[:32]
                            recs.append(gp[64:] + dp[64:] + b"\x00" * (stride - gu_b - dn_b))
                        with (rdir / f"moe_layer_{l_idx:02d}.mg2moe").open("wb") as mf:
                            mf.write(mhdr + cb_gu + cb_dn + b"\x00" * (4096 - 64))
                            for rb_i in recs:
                                mf.write(rb_i)

            tp_cfg = converter.make_tp2_local_cfg(cfg)
            converter.pack_trunk_file(head_dir / "magi2-head.mg2trk", role=converter.MAGI2_ROLE_TP0, cfg=tp_cfg, layer_start=0, layer_end_inc=5, tensors=head_t, dmd2_fused=True, tp_degree=2, tp_rank=0)
            converter.pack_trunk_file(tail_dir / "magi2-tail.mg2trk", role=converter.MAGI2_ROLE_TP1, cfg=tp_cfg, layer_start=0, layer_end_inc=5, tensors=tail_t, dmd2_fused=True, tp_degree=2, tp_rank=1)

            th, tr, hh = _free_tcp_port(), _free_tcp_port(), _free_tcp_port()
            tp = subprocess.Popen([str(server_bin), "--role", "tail", "--runtime-dir", str(tail_dir), "--http-port", str(th), "--rpc-port", str(tr)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            hp = subprocess.Popen([str(server_bin), "--role", "head", "--runtime-dir", str(head_dir), "--http-port", str(hh), "--peer-host", "127.0.0.1", "--peer-port", str(tr)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                hlth = None
                for _ in range(200):
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{hh}/health", timeout=0.5) as r:
                            hlth = json.loads(r.read().decode("utf-8"))
                        if hlth.get("status") == "ok" and hlth.get("peer_connected"):
                            break
                    except Exception:
                        pass
                    time.sleep(0.05)
                self.assertIsNotNone(hlth)
                self.assertTrue(hlth.get("peer_connected"))
                if not hlth["vulkan_initialized"]:
                    self.skipTest("No runtime Vulkan ICD available in test environment")

                # T=276, T_0=192, T_1=84 (T_p0=64 on TP0, T_p0=128 on TP1): exercises full v10 4-bank aliased MoE +
                # Own U Peer Union unpack + 2-chunk staged Tr1 RS & milestone AG + forward Split-KV on BOTH TP0 & TP1!
                tot_l, val_l, vid_l, aud_l = 276, 274, 256, 8
                n_txt_tot = tot_l - vid_l - aud_l
                mod_loop = [0] * vid_l + [1] * aud_l + [2] * n_txt_tot
                txt_l = ut((n_txt_tot, 256), 0.5).reshape(-1).tolist()
                coords_l = [v for i in range(tot_l) for v in (float(i % 4), float(i % 8), 0.0, 0.0, 4.0, 1.0, 1.0, 8.0, 1.0, 1.0)]
                vid_i = ut((vid_l * 16,), 0.5).tolist()
                aud_i = ut((aud_l * 16,), 0.5).tolist()

                outs: dict[int, list[float]] = {}
                for dt, sid in ((converter.MAGI2_DTYPE_BF16, 951), (converter.MAGI2_DTYPE_Q8_0, 952)):
                    lhdr = struct.pack("<4s10I2fI", b"MG2L", tot_l, val_l, vid_l, 4, aud_l, n_txt_tot, 10, 6, 0, dt, 7.0, 3.0, sid)
                    lbody = b"".join([
                        lhdr,
                        struct.pack(f"<{tot_l * 64}f", *([0.0] * (tot_l * 64))),
                        struct.pack(f"<{vid_l * 16}f", *vid_i),
                        struct.pack(f"<{aud_l * 16}f", *aud_i),
                        struct.pack(f"<{n_txt_tot * 256}f", *txt_l),
                        struct.pack(f"<{tot_l * 10}f", *coords_l),
                        struct.pack(f"<{tot_l}i", *mod_loop),
                    ])
                    lreq = urllib.request.Request(f"http://127.0.0.1:{hh}/v1/magi2/denoise_loop", data=lbody, method="POST", headers={"Content-Type": "application/octet-stream"})
                    with urllib.request.urlopen(lreq, timeout=90) as lresp:
                        outs[dt] = list(struct.unpack(f"<{(vid_l + aud_l) * 16}f", lresp.read()))

                vid_cos = _cosine_similarity(outs[converter.MAGI2_DTYPE_BF16][: vid_l * 16], outs[converter.MAGI2_DTYPE_Q8_0][: vid_l * 16])
                aud_cos = _cosine_similarity(outs[converter.MAGI2_DTYPE_BF16][vid_l * 16 :], outs[converter.MAGI2_DTYPE_Q8_0][vid_l * 16 :])
                self.assertGreater(vid_cos, 0.9995, f"6-layer 6-step v9 overlapped Q8_0 vs BF16 video parity failed: {vid_cos:.6f}")
                self.assertGreater(aud_cos, 0.9995, f"6-layer 6-step v9 overlapped Q8_0 vs BF16 audio parity failed: {aud_cos:.6f}")

                # Verify v13 ② runtime-toggleable fast flags (BM=64 256-elem FP16-accum GEMM + early Spark/Top-K/wire)
                # AND verify toggling ② back OFF on the same live server reproduces exact bit-for-bit output (max_abs == 0.0)!
                import magi2_client_pipeline as mcp

                fg_only_flags = mcp.encode_loop_runtime_flags(fast_gemm=True)
                v18_bal_flags = mcp.encode_loop_runtime_flags(
                    fast_gemm=True,
                    compact_q4_scale=True,
                    nf3_early_steps=6,
                    fast_edge_steps=5,
                    q8_landing_layers=0,
                )
                all_on_flags = mcp.encode_loop_runtime_flags(
                    fast_gemm=True,
                    compact_q4_scale=True,
                    spark_early_steps=3,
                    video_early_steps=3,
                    video_early_topk=4,
                    fast_edge_steps=3,
                    q8_landing_layers=1,
                )
                for tag_id, flg, wdt in (
                    (953, fg_only_flags, converter.MAGI2_DTYPE_Q8_0),
                    (956, v18_bal_flags, converter.MAGI2_DTYPE_Q4_HYBRID),
                    (954, all_on_flags, converter.MAGI2_DTYPE_Q4_HYBRID),
                    (955, 0, converter.MAGI2_DTYPE_Q8_0),
                ):
                    lhdr_t = struct.pack("<4s10I2fI", b"MG2L", tot_l, val_l, vid_l, 4, aud_l, n_txt_tot, 10, 6, flg, wdt, 7.0, 3.0, tag_id)
                    lbody_t = b"".join([
                        lhdr_t,
                        struct.pack(f"<{tot_l * 64}f", *([0.0] * (tot_l * 64))),
                        struct.pack(f"<{vid_l * 16}f", *vid_i),
                        struct.pack(f"<{aud_l * 16}f", *aud_i),
                        struct.pack(f"<{n_txt_tot * 256}f", *txt_l),
                        struct.pack(f"<{tot_l * 10}f", *coords_l),
                        struct.pack(f"<{tot_l}i", *mod_loop),
                    ])
                    lreq_t = urllib.request.Request(f"http://127.0.0.1:{hh}/v1/magi2/denoise_loop", data=lbody_t, method="POST", headers={"Content-Type": "application/octet-stream"})
                    with urllib.request.urlopen(lreq_t, timeout=90) as lresp_t:
                        outs[tag_id] = list(struct.unpack(f"<{(vid_l + aud_l) * 16}f", lresp_t.read()))

                fg_vcos = _cosine_similarity(outs[converter.MAGI2_DTYPE_BF16][: vid_l * 16], outs[953][: vid_l * 16])
                fg_acos = _cosine_similarity(outs[converter.MAGI2_DTYPE_BF16][vid_l * 16 :], outs[953][vid_l * 16 :])
                self.assertGreater(fg_vcos, 0.9990, f"v13 fast_gemm video parity failed: {fg_vcos:.6f}")
                self.assertGreater(fg_acos, 0.9990, f"v13 fast_gemm audio parity failed: {fg_acos:.6f}")
                bal_vcos = _cosine_similarity(outs[converter.MAGI2_DTYPE_BF16][: vid_l * 16], outs[956][: vid_l * 16])
                bal_acos = _cosine_similarity(outs[converter.MAGI2_DTYPE_BF16][vid_l * 16 :], outs[956][vid_l * 16 :])
                self.assertGreater(bal_vcos, 0.9650, f"v18 balanced compact_q4+nf3 video parity failed: {bal_vcos:.6f}")
                self.assertGreater(bal_acos, 0.9750, f"v18 balanced compact_q4+nf3 audio parity failed: {bal_acos:.6f}")
                all_vcos = _cosine_similarity(outs[converter.MAGI2_DTYPE_BF16][: vid_l * 16], outs[954][: vid_l * 16])
                all_acos = _cosine_similarity(outs[converter.MAGI2_DTYPE_BF16][vid_l * 16 :], outs[954][vid_l * 16 :])
                self.assertGreater(all_vcos, 0.9700, f"v13 all-on tradeoff video parity failed: {all_vcos:.6f}")
                self.assertGreater(all_acos, 0.9850, f"v13 all-on tradeoff audio parity failed: {all_acos:.6f}")
                revert_max_diff = max(abs(a - b) for a, b in zip(outs[converter.MAGI2_DTYPE_Q8_0], outs[955]))
                self.assertEqual(revert_max_diff, 0.0, f"Toggling ② OFF must bit-identically restore exact mode: max_diff={revert_max_diff}")

                # Also exercise T=588 (T_0=320 >= 256, T_1=268 >= 256) so v18 2-chunk RS_Sum + ws_wire_rx_ag_ +
                # 4-stage AG (25%->50%->75%->100%) + 75% Split-KV + 18 B/blk compact_q4_scale are verified end-to-end!
                tot588, val588, vid588, aud588 = 588, 586, 512, 68
                txt588_n = tot588 - vid588 - aud588
                mod588 = [0] * vid588 + [1] * aud588 + [2] * txt588_n
                txt588 = ut((txt588_n, 256), 0.5).reshape(-1).tolist()
                coords588 = [v for i in range(tot588) for v in (float(i % 4), float(i % 8), 0.0, 0.0, 4.0, 1.0, 1.0, 8.0, 1.0, 1.0)]
                vid588_i = ut((vid588 * 16,), 0.5).tolist()
                aud588_i = ut((aud588 * 16,), 0.5).tolist()
                outs588: dict[int, list[float]] = {}
                for tag_id, flg, wdt in (
                    (961, 0, converter.MAGI2_DTYPE_BF16),
                    (962, v18_bal_flags, converter.MAGI2_DTYPE_Q4_HYBRID),
                    (963, 0, converter.MAGI2_DTYPE_BF16),
                ):
                    lhdr588 = struct.pack("<4s10I2fI", b"MG2L", tot588, val588, vid588, 4, aud588, txt588_n, 10, 2, flg, wdt, 7.0, 3.0, tag_id if tag_id != 963 else 961)
                    lbody588 = b"".join([
                        lhdr588,
                        struct.pack(f"<{tot588 * 64}f", *([0.0] * (tot588 * 64))),
                        struct.pack(f"<{vid588 * 16}f", *vid588_i),
                        struct.pack(f"<{aud588 * 16}f", *aud588_i),
                        struct.pack(f"<{txt588_n * 256}f", *txt588),
                        struct.pack(f"<{tot588 * 10}f", *coords588),
                        struct.pack(f"<{tot588}i", *mod588),
                    ])
                    lreq588 = urllib.request.Request(f"http://127.0.0.1:{hh}/v1/magi2/denoise_loop", data=lbody588, method="POST", headers={"Content-Type": "application/octet-stream"})
                    with urllib.request.urlopen(lreq588, timeout=90) as lresp588:
                        outs588[tag_id] = list(struct.unpack(f"<{(vid588 + aud588) * 16}f", lresp588.read()))
                self.assertTrue(all(math.isfinite(x) for x in outs588[962]), "Non-finite output in T=588 v18 balanced")
                self.assertGreater(_cosine_similarity(outs588[961][: vid588 * 16], outs588[962][: vid588 * 16]), 0.9500)
                self.assertGreater(_cosine_similarity(outs588[961][vid588 * 16 :], outs588[962][vid588 * 16 :]), 0.9850)
                self.assertEqual(max(abs(a - b) for a, b in zip(outs588[961], outs588[963])), 0.0)

                # Verify 4-bank MoE arena + 4-window wait_async & GPU overlap profiler in /health
                for port_i in (hh, th):
                    with urllib.request.urlopen(f"http://127.0.0.1:{port_i}/health", timeout=2.0) as pr:
                        ph = json.loads(pr.read().decode("utf-8"))
                    self.assertGreaterEqual(ph["moe_unpack_banks"], 3)
                    pst = ph["v5_last_step_profile"]
                    self.assertEqual(pst["layers"], 6)
                    for k in ("tr1_rs_gpu_us", "tr1_rs_wait_us", "tr1_ag_gpu_us", "tr1_ag_wait_us", "tr2_rs_gpu_us", "tr2_rs_wait_us", "tr2_ag_gpu_us", "tr2_ag_wait_us", "nvme_wait_us"):
                        self.assertIn(k, pst)

                # Verify v19 Zero-Reallocation Multi-Bank Chunked Long-Video GPU Engine (MAGI2_TEST_LONG_CAP_TOKENS=256, Tc=128):
                #   1. T=588 (>256) spans 3 stream banks (ws_streams_buf_ [0..256), ws_moe_unpack_buf_[2] [256..512), gpu_moe_ring_[3] [512..588))
                #      and matches unchunked outs588[961] BIT-FOR-BIT (max_abs == 0.0) on BF16 wire + high-cosine on v18 Q4_HYBRID!
                #   2. T=740 (>704) spans ALL 4 stream banks (borrowing gpu_moe_ring_[2] too, active_moe_rings=2) cleanly!
                #   3. Zero-restart back-to-back Long(T=588) -> Short(T=192 <= 256, v18 fast path) -> Long(T=588) reproduces exact bits!
                th_lv, tr_lv, hh_lv = _free_tcp_port(), _free_tcp_port(), _free_tcp_port()
                lv_env = dict(os.environ, MAGI2_TEST_LONG_CAP_TOKENS="256")
                tp_lv = subprocess.Popen(
                    [str(server_bin), "--role", "tp1", "--runtime-dir", str(tail_dir), "--http-port", str(th_lv), "--rpc-port", str(tr_lv)],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=lv_env,
                )
                hp_lv = subprocess.Popen(
                    [str(server_bin), "--role", "tp0", "--runtime-dir", str(head_dir), "--http-port", str(hh_lv), "--peer-host", "127.0.0.1", "--peer-port", str(tr_lv), "--wire-quant", "bf16"],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=lv_env,
                )
                try:
                    hlth_lv = None
                    for _ in range(200):
                        try:
                            with urllib.request.urlopen(f"http://127.0.0.1:{hh_lv}/health", timeout=0.5) as r:
                                hlth_lv = json.loads(r.read().decode("utf-8"))
                            if hlth_lv.get("status") == "ok" and hlth_lv.get("peer_connected"):
                                break
                        except Exception:
                            pass
                        time.sleep(0.05)
                    self.assertIsNotNone(hlth_lv)
                    self.assertEqual(hlth_lv["fast_workspace_tokens"], 256)
                    self.assertGreaterEqual(hlth_lv["max_sequence_tokens"], 740)

                    # 1) Long-video T=588 exact BF16 wire vs unchunked outs588[961] -> must be IEEE bit-identical (max_abs == 0.0)!
                    lhdr_lv_bf16 = struct.pack("<4s10I2fI", b"MG2L", tot588, val588, vid588, 4, aud588, txt588_n, 10, 2, 0, converter.MAGI2_DTYPE_BF16, 7.0, 3.0, 961)
                    lbody_lv_bf16 = b"".join([
                        lhdr_lv_bf16,
                        struct.pack(f"<{tot588 * 64}f", *([0.0] * (tot588 * 64))),
                        struct.pack(f"<{vid588 * 16}f", *vid588_i),
                        struct.pack(f"<{aud588 * 16}f", *aud588_i),
                        struct.pack(f"<{txt588_n * 256}f", *txt588),
                        struct.pack(f"<{tot588 * 10}f", *coords588),
                        struct.pack(f"<{tot588}i", *mod588),
                    ])
                    def _post_lv(req_obj: urllib.request.Request) -> bytes:
                        try:
                            with urllib.request.urlopen(req_obj, timeout=90) as resp_obj:
                                return resp_obj.read()
                        except urllib.error.HTTPError as herr:
                            body_txt = herr.read().decode("utf-8", "replace")
                            tail_txt = ""
                            try:
                                with urllib.request.urlopen(f"http://127.0.0.1:{th_lv}/health", timeout=1.0) as tr_r:
                                    tail_txt = tr_r.read().decode("utf-8", "replace")
                            except Exception:
                                pass
                            self.fail(f"Long-video HTTP {herr.code}: {body_txt} | tail={tail_txt}")

                    lreq_lv1 = urllib.request.Request(f"http://127.0.0.1:{hh_lv}/v1/magi2/denoise_loop", data=lbody_lv_bf16, method="POST", headers={"Content-Type": "application/octet-stream"})
                    lv_bf16_out1 = list(struct.unpack(f"<{(vid588 + aud588) * 16}f", _post_lv(lreq_lv1)))
                    lv_max_diff = max(abs(a - b) for a, b in zip(outs588[961], lv_bf16_out1))
                    self.assertEqual(lv_max_diff, 0.0, f"Multi-bank chunked long-video BF16 must match unchunked bit-for-bit: max_diff={lv_max_diff}")

                    # 2) Long-video T=588 overlapped SP+TP Q4_HYBRID (v18 balanced flags)
                    lhdr_lv_bal = struct.pack("<4s10I2fI", b"MG2L", tot588, val588, vid588, 4, aud588, txt588_n, 10, 2, v18_bal_flags, converter.MAGI2_DTYPE_Q4_HYBRID, 7.0, 3.0, 962)
                    lbody_lv_bal = lhdr_lv_bal + lbody_lv_bf16[len(lhdr_lv_bf16) :]
                    lreq_lv_bal = urllib.request.Request(f"http://127.0.0.1:{hh_lv}/v1/magi2/denoise_loop", data=lbody_lv_bal, method="POST", headers={"Content-Type": "application/octet-stream"})
                    with urllib.request.urlopen(lreq_lv_bal, timeout=90) as lresp_lv_bal:
                        lv_bal_out = list(struct.unpack(f"<{(vid588 + aud588) * 16}f", lresp_lv_bal.read()))
                    self.assertTrue(all(math.isfinite(x) for x in lv_bal_out))
                    self.assertGreater(_cosine_similarity(outs588[961][: vid588 * 16], lv_bal_out[: vid588 * 16]), 0.9500)
                    self.assertGreater(_cosine_similarity(outs588[961][vid588 * 16 :], lv_bal_out[vid588 * 16 :]), 0.9850)

                    # 3) Back-to-back Short (T=192 <= 256, v18 3-bank 4-ring fast path) -> 4-Bank Long (T=740) -> Long (T=588) with ZERO restart!
                    for tot_s, val_s, vid_s, aud_s, sid_s, wdt_s in (
                        (192, 190, 128, 32, 971, converter.MAGI2_DTYPE_Q4_HYBRID),
                        (740, 736, 640, 68, 972, converter.MAGI2_DTYPE_Q4_HYBRID),
                    ):
                        nt_s = tot_s - vid_s - aud_s
                        lh_s = struct.pack("<4s10I2fI", b"MG2L", tot_s, val_s, vid_s, 4, aud_s, nt_s, 10, 1, v18_bal_flags, wdt_s, 7.0, 3.0, sid_s)
                        lb_s = b"".join([
                            lh_s,
                            struct.pack(f"<{tot_s * 64}f", *([0.0] * (tot_s * 64))),
                            struct.pack(f"<{vid_s * 16}f", *ut((vid_s * 16,), 0.5).tolist()),
                            struct.pack(f"<{aud_s * 16}f", *ut((aud_s * 16,), 0.5).tolist()),
                            struct.pack(f"<{nt_s * 256}f", *ut((nt_s, 256), 0.5).reshape(-1).tolist()),
                            struct.pack(f"<{tot_s * 10}f", *[v for i in range(tot_s) for v in (float(i % 4), float(i % 8), 0.0, 0.0, 4.0, 1.0, 1.0, 8.0, 1.0, 1.0)]),
                            struct.pack(f"<{tot_s}i", *([0] * vid_s + [1] * aud_s + [2] * nt_s)),
                        ])
                        with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{hh_lv}/v1/magi2/denoise_loop", data=lb_s, method="POST", headers={"Content-Type": "application/octet-stream"}), timeout=90) as rs_s:
                            out_s = list(struct.unpack(f"<{(vid_s + aud_s) * 16}f", rs_s.read()))
                        self.assertTrue(all(math.isfinite(x) for x in out_s))

                    with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{hh_lv}/v1/magi2/denoise_loop", data=lbody_lv_bf16, method="POST", headers={"Content-Type": "application/octet-stream"}), timeout=90) as lresp_lv2:
                        lv_bf16_out2 = list(struct.unpack(f"<{(vid588 + aud588) * 16}f", lresp_lv2.read()))
                    self.assertEqual(max(abs(a - b) for a, b in zip(outs588[961], lv_bf16_out2)), 0.0)
                finally:
                    for p in (hh_lv, th_lv):
                        try:
                            urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{p}/v1/magi2/shutdown", data=b"", method="POST"), timeout=1.0)
                        except Exception:
                            pass
                    hp_lv.terminate()
                    tp_lv.terminate()
                    hp_lv.communicate(timeout=5)
                    tp_lv.communicate(timeout=5)
            finally:
                for p in (hh, th):
                    try:
                        urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{p}/v1/magi2/shutdown", data=b"", method="POST"), timeout=1.0)
                    except Exception:
                        pass
                hp.terminate()
                tp.terminate()
                hp.communicate(timeout=5)
                tp.communicate(timeout=5)


if __name__ == "__main__":
    unittest.main()
