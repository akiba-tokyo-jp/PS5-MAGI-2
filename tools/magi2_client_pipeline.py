#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Phase 1 End-to-End Host Bridge & Dual-PS5 Client Pipeline for PS5-MAGI-2 (Title PPSA99196).

Runs 100% of the 482B 40-layer MAGI-2 Diffusion Transformer denoising loop natively on the
Dual-PS5 cluster (`http://<head-ps5>:8090/v1/magi2/denoise_loop` <-> Tail PS5 `:8091` RPC),
while executing the brief entry/exit steps on the host:
  1. Prompt encoding via streaming W4A8 `Qwen3.5-27B` (`qwen3.5_27b_w4a8_int.safetensors`, < 1.5 GB RAM/VRAM)
  2. Sequence, 4-axis multimodal RoPE coordinates, and deterministic stream noise construction
  3. 6-step DMD2 shifted Euler denoising (`video_shift=7.0`, `audio_shift=3.0`) on Dual-PS5
  4. Video latent decoding (`MAGI-2-TurboVAED`) + 44.1 kHz stereo audio decoding (`EAR_VAE`) + `ffmpeg` MP4 muxing
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import wave
from typing import Any

# Enable ROCm Flash / Memory-Efficient SDPA kernels on AMD GPUs before importing torch
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import convert_magi2 as cm

VIDEO_MOD = 0
AUDIO_MOD = 1
TEXT_MOD = 2

TIME_POS_FPS = 5.0
AUDIO_SAMPLE_RATE = 44100
AUDIO_HOP = 1024
AUDIO_LATENT_FPS = AUDIO_SAMPLE_RATE / AUDIO_HOP


def _snap(frames: float) -> float:
    return round(frames) if math.isclose(frames, round(frames), rel_tol=0.0, abs_tol=1e-6) else frames


def tail_frames(fps: float) -> int:
    return 1 if fps == 25.0 else 0


def latent_lengths(seconds: float, fps: float = 12.5, stride: int = 4) -> tuple[int, int]:
    """Compute (video_latent_t, audio_latent_t) matching upstream MAGI-2 sampling.py."""
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Duration seconds must be positive and finite")
    tail = tail_frames(fps)
    v_t = max(1, math.ceil((_snap(seconds * fps) - 1 - tail) / stride) + 1)
    clip_sec = (1 + stride * (v_t - 1) + tail) / fps
    a_t = max(1, math.ceil(clip_sec * AUDIO_SAMPLE_RATE / AUDIO_HOP))
    return v_t, a_t


def sample_stream_noise(shape: tuple[int, ...], *, seed: int, stream: str) -> Any:
    """Deterministic stream-seeded normal noise ('base_video' / 'base_audio') matching MAGI-2."""
    digest = hashlib.sha256(f"{seed}:{stream}".encode("utf-8")).digest()
    sub_seed = int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)
    gen = torch.Generator("cpu").manual_seed(sub_seed)
    return torch.randn(shape, generator=gen, dtype=torch.float32)


def _get_coords_3d(shape: tuple[int, int, int], ref_shape: tuple[int, int, int], time_pos: Any = None) -> Any:
    t_len, h_len, w_len = shape
    t = torch.arange(t_len, dtype=torch.float32) if time_pos is None else time_pos.float()
    grid = torch.meshgrid(
        t,
        torch.arange(h_len, dtype=torch.float32),
        torch.arange(w_len, dtype=torch.float32),
        indexing="ij",
    )
    flat = torch.stack(grid, dim=-1).reshape(-1, 3)
    meta = torch.tensor([t_len, h_len, w_len, *ref_shape], dtype=torch.float32).expand(flat.shape[0], -1)
    return torch.cat([flat, meta], dim=-1)


def _to_4axis(coords9: Any, text_pos: Any, zero_thw: bool = False) -> Any:
    thw = torch.zeros_like(coords9[:, :3]) if zero_thw else coords9[:, :3]
    return torch.cat([text_pos[:, None].float(), thw, coords9[:, 3:]], dim=-1)


def build_magi2_sequence_inputs(
    *,
    grid: tuple[int, int, int],
    fps: float,
    stride: int,
    audio_len: int,
    text_features: Any,
    pad_multiple: int = 1,
) -> dict[str, Any]:
    """Build exact 4-axis multimodal sequence coordinates, modalities, and static latent buffers."""
    t_len, h_len, w_len = grid
    v_tokens = t_len * h_len * w_len
    txt_len = int(text_features.shape[0])

    v_sec = (1.0 + (t_len - 1) * stride) / fps if t_len > 0 else 0.0
    a_sec = audio_len / AUDIO_LATENT_FPS if audio_len > 0 else 0.0
    seconds = max(v_sec, a_sec)

    if t_len == 1:
        v_pos = torch.zeros(1, dtype=torch.float32)
    else:
        chunk = (seconds - 1.0 / fps) / (t_len - 1)
        idx = torch.arange(t_len - 1, dtype=torch.float32)
        v_pos = torch.cat([torch.zeros(1, dtype=torch.float32), 1.0 / fps + chunk * (idx + 0.5)]) * TIME_POS_FPS

    coords_parts = []
    cursor = 0
    v_c9 = _get_coords_3d((t_len, h_len, w_len), (t_len, h_len, w_len), v_pos)
    coords_parts.append(_to_4axis(v_c9, torch.full((v_tokens,), cursor, dtype=torch.float32)))
    cursor += 1

    if audio_len > 0:
        a_idx = torch.arange(audio_len, dtype=torch.float32)
        a_step = seconds / audio_len
        a_pos = (a_idx + 0.5) * a_step * TIME_POS_FPS
        a_c9 = _get_coords_3d((audio_len, 1, 1), (audio_len, 1, 1), a_pos)
        coords_parts.append(_to_4axis(a_c9, torch.full((audio_len,), cursor, dtype=torch.float32)))
        cursor += 1

    if txt_len > 0:
        t_c9 = _get_coords_3d((txt_len, 1, 1), (1, 1, 1))
        t_axis = torch.arange(cursor, cursor + txt_len, dtype=torch.float32)
        coords_parts.append(_to_4axis(t_c9, t_axis, zero_thw=True))
        cursor += txt_len + 1

    valid = v_tokens + audio_len + txt_len
    total = int(math.ceil(valid / pad_multiple) * pad_multiple)
    pad = total - valid
    if pad > 0:
        p_c9 = _get_coords_3d((pad, 1, 1), (pad, 1, 1))
        coords_parts.append(_to_4axis(p_c9, torch.zeros(pad, dtype=torch.float32), zero_thw=True))

    coords = torch.cat(coords_parts, dim=0).contiguous()
    modality = torch.repeat_interleave(
        torch.tensor([VIDEO_MOD, AUDIO_MOD, TEXT_MOD, TEXT_MOD], dtype=torch.int32),
        torch.tensor([v_tokens, audio_len, txt_len, pad], dtype=torch.int64),
    ).to(torch.int32).contiguous()

    static_x = torch.zeros((total, 64), dtype=torch.float32)
    text_padded = torch.cat(
        [text_features.float(), torch.zeros((pad, text_features.shape[1]), dtype=torch.float32)],
        dim=0,
    ).contiguous()

    return {
        "total": total,
        "valid": valid,
        "video_tokens": v_tokens,
        "video_t_frames": t_len,
        "audio_tokens": audio_len,
        "n_text_rows": int(text_padded.shape[0]),
        "coords": coords,
        "modality": modality,
        "static_x": static_x,
        "text_rows": text_padded,
    }


def check_ps5_head_health(head_url: str, timeout: float = 5.0) -> dict[str, Any]:
    url = head_url.rstrip("/") + "/health"
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        info = json.loads(resp.read().decode("utf-8"))
    if info.get("title_id") != "PPSA99196":
        raise RuntimeError(f"Unexpected PS5 Title ID from {url}: {info.get('title_id')}")
    return info


def run_dual_ps5_denoise_step(
    head_url: str,
    *,
    x_seq: Any,
    text_rows: Any,
    coords_seq: Any,
    mod_seq: Any,
    time_seq: Any,
    valid: int,
    out_channels: int = 64,
    wire_dtype: int = cm.MAGI2_DTYPE_Q4_HYBRID,
    session_id: int = 1,
    step_index: int = 0,
    timeout: float = 600.0,
) -> Any:
    """Invoke a single 40-layer denoising step on Head PS5 (:8090) -> Tail PS5 (:8091)."""
    x_np = x_seq.detach().cpu().float().contiguous().numpy()
    t_np = text_rows.detach().cpu().float().contiguous().numpy()
    c_np = coords_seq.detach().cpu().float().contiguous().numpy()
    m_np = mod_seq.detach().cpu().to(torch.int32).contiguous().numpy()
    tm_np = time_seq.detach().cpu().float().contiguous().numpy()

    total = int(x_np.shape[0])
    hdr = struct.pack(
        "<4s8I",
        b"MG2S",
        total,
        int(valid),
        int(t_np.shape[0]),
        int(c_np.shape[1]),
        int(tm_np.shape[1]),
        int(wire_dtype),
        int(session_id),
        int(step_index),
    )
    payload = b"".join([hdr, x_np.tobytes(), t_np.tobytes(), c_np.tobytes(), m_np.tobytes(), tm_np.tobytes()])
    req = urllib.request.Request(
        head_url.rstrip("/") + "/v1/magi2/denoise_step",
        data=payload,
        method="POST",
        headers={"Content-Type": "application/octet-stream"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_out = resp.read()
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", "replace")
        raise RuntimeError(f"Dual-PS5 HTTP {err.code}: {detail}") from err
    arr = np.frombuffer(raw_out, dtype=np.float32).copy().reshape(total, out_channels)
    return torch.from_numpy(arr)


def encode_loop_runtime_flags(
    *,
    has_first_frame: bool = False,
    enable_spark: bool = False,
    spark_early_steps: int = 0,
    video_early_steps: int = 0,
    video_early_topk: int = 8,
    fast_edge_steps: int = 0,
    q8_landing_layers: int | None = None,
    fast_gemm: bool = False,
    profile_kernels: bool = False,
    compact_q4_scale: bool = False,
    nf3_early_steps: int = 0,
) -> int:
    """Pack v13..v18 runtime-toggleable flags into MG2L `has_first_frame` uint32 (0 = exact parity)."""
    flags = (1 if has_first_frame else 0) | (2 if enable_spark else 0)
    if spark_early_steps > 0:
        flags |= (min(15, int(spark_early_steps)) & 0xF) << 2
    if video_early_steps > 0 and 2 <= int(video_early_topk) < 8:
        flags |= (min(15, int(video_early_steps)) & 0xF) << 6
        flags |= (int(video_early_topk) & 0xF) << 10
    if fast_edge_steps > 0:
        flags |= (min(15, int(fast_edge_steps)) & 0xF) << 14
    if q8_landing_layers is not None and int(q8_landing_layers) != 10:
        q_clamped = max(0, min(16, int(q8_landing_layers)))
        flags |= ((q_clamped + 1) & 0x1F) << 18
    if fast_gemm:
        flags |= 1 << 23
    if profile_kernels:
        flags |= 1 << 24
    if compact_q4_scale:
        flags |= 1 << 25
    if nf3_early_steps > 0:
        flags |= (min(15, int(nf3_early_steps)) & 0xF) << 26
    return flags


def run_dual_ps5_denoise_loop(
    head_url: str,
    *,
    seq_inputs: dict[str, Any],
    video_init: Any,       # [C_v, T, H, W]
    audio_init: Any,       # [A, C_a]
    first_frame: Any = None,  # optional [C_v, 1, H, W]
    steps: int = 6,
    video_shift: float = 7.0,
    audio_shift: float = 3.0,
    wire_dtype: int = cm.MAGI2_DTYPE_Q4_HYBRID,
    enable_spark: bool = False,
    spark_early_steps: int = 0,
    video_early_steps: int = 0,
    video_early_topk: int = 8,
    fast_edge_steps: int = 0,
    q8_landing_layers: int | None = None,
    fast_gemm: bool = False,
    profile_kernels: bool = False,
    compact_q4_scale: bool = False,
    nf3_early_steps: int = 0,
    session_id: int = 1,
    timeout: float = 86400.0,
) -> tuple[Any, Any]:
    """Execute the full N-step shifted Euler denoising loop on the Dual-PS5 cluster."""
    c_v, t_len, h_len, w_len = video_init.shape
    v_tok = video_init.flatten(1).transpose(0, 1).contiguous().float()  # [V, C_v]
    a_tok = audio_init.contiguous().float()                              # [A, C_a]
    has_ff = encode_loop_runtime_flags(
        has_first_frame=(first_frame is not None),
        enable_spark=enable_spark,
        spark_early_steps=spark_early_steps,
        video_early_steps=video_early_steps,
        video_early_topk=video_early_topk,
        fast_edge_steps=fast_edge_steps,
        q8_landing_layers=q8_landing_layers,
        fast_gemm=fast_gemm,
        profile_kernels=profile_kernels,
        compact_q4_scale=compact_q4_scale,
        nf3_early_steps=nf3_early_steps,
    )
    ff_bytes = (
        first_frame.flatten(1).transpose(0, 1).contiguous().float().numpy().tobytes()
        if first_frame is not None
        else b""
    )

    hdr = struct.pack(
        "<4s10I2fI",
        b"MG2L",
        int(seq_inputs["total"]),
        int(seq_inputs["valid"]),
        int(seq_inputs["video_tokens"]),
        int(seq_inputs["video_t_frames"]),
        int(seq_inputs["audio_tokens"]),
        int(seq_inputs["n_text_rows"]),
        int(seq_inputs["coords"].shape[1]),
        int(steps),
        has_ff,
        int(wire_dtype),
        float(video_shift),
        float(audio_shift),
        int(session_id),
    )
    payload = b"".join(
        [
            hdr,
            seq_inputs["static_x"].numpy().tobytes(),
            v_tok.numpy().tobytes(),
            a_tok.numpy().tobytes(),
            ff_bytes,
            seq_inputs["text_rows"].numpy().tobytes(),
            seq_inputs["coords"].numpy().tobytes(),
            seq_inputs["modality"].numpy().tobytes(),
        ]
    )
    req = urllib.request.Request(
        head_url.rstrip("/") + "/v1/magi2/denoise_loop",
        data=payload,
        method="POST",
        headers={"Content-Type": "application/octet-stream"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_out = resp.read()
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", "replace")
        raise RuntimeError(f"Dual-PS5 HTTP {err.code}: {detail}") from err

    floats = np.frombuffer(raw_out, dtype=np.float32).copy()
    v_elems = int(seq_inputs["video_tokens"]) * c_v
    v_clean = torch.from_numpy(floats[:v_elems]).reshape(t_len, h_len, w_len, c_v).permute(3, 0, 1, 2).contiguous()
    a_clean = torch.from_numpy(floats[v_elems:]).reshape(int(seq_inputs["audio_tokens"]), a_tok.shape[1]).contiguous()
    return v_clean, a_clean


MAGI2_QWEN_RULES = (
    "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
    "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
    "请结合参考素材理解后面的 User Prompt。\n\n"
)
MAGI2_USER_PROMPT_LABEL = "User Prompt:"


def _find_subseq(ids: list[int], needle: list[int], after: int = 0) -> int:
    for index in range(after, len(ids) - len(needle) + 1):
        if ids[index : index + len(needle)] == needle:
            return index
    raise ValueError(f"Missing Qwen chat-template marker {needle}")


def _dequant_w4a8_to_bf16_on_dev(
    qdata: Any,
    s_rel: Any,
    s_channel: Any,
    codebook: Any,
    *,
    group_size: int,
    convrot_groupsize: int,
    dev: Any,
    h_cache: dict[int, Any],
    chunk_rows: int = 16384,
) -> Any:
    """Bit-exact GPU-resident BF16 dequantizer (eliminates 162 GB GPU->CPU->GPU PCIe bounce & int64 index blowup)."""
    if dev.type == "cpu":
        return cm.dequant_latentflow_w4a8(
            qdata,
            s_rel,
            s_channel,
            codebook,
            group_size=group_size,
            convrot_groupsize=convrot_groupsize,
            device=dev,
        ).to(device=dev, dtype=torch.bfloat16)

    orig_leading = qdata.shape[:-1]
    n_groups = int(s_rel.shape[-1])
    k_cols = n_groups * group_size
    n_codes = int(codebook.numel())
    if n_codes != 16:
        return cm.dequant_latentflow_w4a8(
            qdata,
            s_rel,
            s_channel,
            codebook,
            group_size=group_size,
            convrot_groupsize=convrot_groupsize,
            device=dev,
        ).to(device=dev, dtype=torch.bfloat16)

    row_q_bytes = k_cols // 2
    q_all = qdata.view(torch.uint8).reshape(-1, row_q_bytes)
    sr_all = s_rel.reshape(-1, n_groups)
    sc_all = s_channel.reshape(-1, 1)
    n_rows = int(q_all.shape[0])

    cb_f = codebook.to(device=dev, dtype=torch.float32).reshape(16)
    idx_b = torch.arange(256, device=dev, dtype=torch.long)
    byte_lut = torch.stack((cb_f[idx_b & 0x0F], cb_f[(idx_b >> 4) & 0x0F]), dim=-1)

    h_mat = None
    if convrot_groupsize:
        h_mat = h_cache.get(convrot_groupsize)
        if h_mat is None:
            h_mat = cm.hadamard_convrot(convrot_groupsize, dev).to(torch.bfloat16).float()
            h_cache[convrot_groupsize] = h_mat

    out = torch.empty((n_rows, k_cols), dtype=torch.bfloat16, device=dev)
    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, n_rows)
        rc = r1 - r0
        q_i32 = q_all[r0:r1].to(device=dev, non_blocking=True).to(torch.int32)
        sr = sr_all[r0:r1].to(device=dev, dtype=torch.float32, non_blocking=True)
        sc = sc_all[r0:r1].to(device=dev, dtype=torch.float32, non_blocking=True)
        cb_picked = byte_lut[q_i32].view(rc, n_groups, group_size)
        del q_i32
        cb_picked.mul_(sr.unsqueeze(-1)).round_().clamp_(-127.0, 127.0)
        rot = cb_picked.view(rc, k_cols)
        rot.mul_(sc)
        if h_mat is not None:
            rot = (rot.view(rc, k_cols // convrot_groupsize, convrot_groupsize) @ h_mat).view(rc, k_cols)
        out[r0:r1] = rot.to(torch.bfloat16)
        del rot, sr, sc
    return out.view(*orig_leading, k_cols)


def encode_prompt_qwen35_w4a8(
    prompt: str,
    models_dir: Path,
    *,
    device: str = "cpu",
    use_cache: bool = True,
) -> Any:
    """Stream-encode prompt through `qwen3.5_27b_w4a8_int.safetensors` with exact SandAI MAGI-2 chat template."""
    tok_dir = models_dir / "text_encoders/Qwen3.5-27B"
    ckpt_path = models_dir / "text_encoders/qwen3.5_27b_w4a8_int.safetensors"
    cache_path: Path | None = None
    if use_cache and ckpt_path.is_file():
        key_src = json.dumps(
            {
                "v": 1,
                "rules": MAGI2_QWEN_RULES,
                "label": MAGI2_USER_PROMPT_LABEL,
                "ckpt_name": ckpt_path.name,
                "ckpt_bytes": int(ckpt_path.stat().st_size),
                "prompt": prompt,
            },
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
        digest = hashlib.sha256(key_src).hexdigest()[:24]
        cache_dir = models_dir / "cache"
        cache_path = cache_dir / f"prompt_qwen35_w4a8_{digest}.pt"
        if cache_path.is_file():
            cached = torch.load(cache_path, map_location="cpu", weights_only=True)
            if isinstance(cached, torch.Tensor) and cached.ndim == 2:
                return cached.to(device="cpu", dtype=torch.bfloat16).float()

    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    if not getattr(tokenizer, "chat_template", None):
        jinja_path = tok_dir / "chat_template.jinja"
        if jinja_path.is_file():
            tokenizer.chat_template = jinja_path.read_text(encoding="utf-8")
    cfg = AutoConfig.from_pretrained(str(tok_dir), local_files_only=True)
    text_cfg = getattr(cfg, "text_config", cfg)

    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": MAGI2_QWEN_RULES + "User Prompt:\n" + prompt}],
        tokenize=False,
        add_generation_prompt=False,
    )
    raw_ids = tokenizer.encode(rendered, add_special_tokens=False)
    label_ids = tokenizer.encode(MAGI2_USER_PROMPT_LABEL, add_special_tokens=False)
    separator = _find_subseq(raw_ids, label_ids) + len(label_ids)
    end_marker = tokenizer.convert_tokens_to_ids("<|im_end|>")
    prompt_end = max((i for i in range(separator, len(raw_ids)) if raw_ids[i] == end_marker), default=len(raw_ids))
    delimiter_ids = tokenizer.encode("\n", add_special_tokens=False)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if not prompt_ids:
        raise ValueError("Prompt produced zero token IDs")
    ids = raw_ids[:separator] + delimiter_ids + prompt_ids + raw_ids[prompt_end:]
    prompt_start = separator + len(delimiter_ids)

    dev = torch.device(device)
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5ForConditionalGeneration,
        Qwen3_5TextRotaryEmbedding,
    )

    with torch.inference_mode():
        with torch.device("meta"):
            full_model = Qwen3_5ForConditionalGeneration(cfg)
        lang = full_model.model.language_model

        n_layers = len(lang.layers)
        # hidden_states tuple is [emb, out_0, out_1, ..., out_{N-1}] (length N+1), so [-3] is out_{N-3} (layer 61 of 64)
        stop_after_layer = n_layers - 3
        h_cache: dict[int, Any] = {}

        with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
            layer_keys_map: list[list[str]] = [[] for _ in range(stop_after_layer + 1)]
            prefix_root = "model.language_model.layers."
            for k in f.keys():
                if k.startswith(prefix_root):
                    rest = k[len(prefix_root) :]
                    dot = rest.find(".")
                    if dot > 0:
                        li_s = rest[:dot]
                        if li_s.isdigit():
                            li_v = int(li_s)
                            if li_v <= stop_after_layer:
                                layer_keys_map[li_v].append(k)

            emb_w = f.get_tensor("model.language_model.embed_tokens.weight")
            emb_s = f.get_tensor("model.language_model.embed_tokens.weight_scale")
            ids_t = torch.tensor([ids], dtype=torch.long)
            hidden = (emb_w[ids_t].float() * emb_s[ids_t].float()).to(device=dev, dtype=torch.bfloat16)
            del emb_w, emb_s

            rotary = Qwen3_5TextRotaryEmbedding(text_cfg).to(dev)
            pos_ids = torch.arange(hidden.shape[1], device=dev).expand(3, 1, -1)
            pos_emb = rotary(hidden, pos_ids)
            attn_mask = None

            # v12 A-7: 3-worker parallel safetensors layer prefetcher with thread-local safe_open descriptors
            # (stripes SSD page-in & tensor slice deserialization across 3 CPU cores behind GPU LUT dequant + forward)
            tl_handle = threading.local()
            open_handles: list[Any] = []
            open_lock = threading.Lock()
            stop_evt = threading.Event()

            def _load_single_layer(p_li: int) -> tuple[int, list[str], dict[str, Any]]:
                if stop_evt.is_set():
                    return (p_li, [], {})
                sf = getattr(tl_handle, "sf", None)
                if sf is None:
                    sf_cm = safe_open(str(ckpt_path), framework="pt", device="cpu")
                    sf = sf_cm.__enter__()
                    tl_handle.sf = sf
                    with open_lock:
                        open_handles.append(sf_cm)
                lkeys_p = layer_keys_map[p_li]
                return (p_li, lkeys_p, {tk: sf.get_tensor(tk) for tk in lkeys_p})

            max_inflight = 2
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            inflight: dict[int, concurrent.futures.Future[Any]] = {}
            next_submit = 0
            total_to_run = stop_after_layer + 1
            while next_submit < min(max_inflight, total_to_run):
                inflight[next_submit] = pool.submit(_load_single_layer, next_submit)
                next_submit += 1

            try:
                for li in range(total_to_run):
                    _, lkeys, tmap = inflight.pop(li).result()
                    if next_submit < total_to_run:
                        inflight[next_submit] = pool.submit(_load_single_layer, next_submit)
                        next_submit += 1
                    layer = lang.layers[li]
                    pstrip = f"model.language_model.layers.{li}."
                    consumed: set[str] = set()

                    for k in lkeys:
                        if not k.endswith(".comfy_quant"):
                            continue
                        pfx = k[: -len(".comfy_quant")]
                        cq = json.loads(bytes(tmap[k].numpy().tobytes()).decode("utf-8").strip("\x00"))
                        fmt = cq.get("format", "")
                        local = pfx[len(pstrip) :]
                        sub = layer.get_submodule(local)
                        consumed.add(k)
                        b_key = f"{pfx}.bias"
                        bias = tmap[b_key].to(device=dev, dtype=torch.bfloat16, non_blocking=True) if b_key in tmap else None
                        if bias is not None:
                            consumed.add(b_key)

                        if fmt == "int8_tensorwise":
                            wk, sk = f"{pfx}.weight", f"{pfx}.weight_scale"
                            consumed.update((wk, sk))
                            w_deq = (
                                tmap[wk].to(device=dev, non_blocking=True).float()
                                * tmap[sk].to(device=dev, non_blocking=True).float()
                            ).to(torch.bfloat16)
                        else:
                            wk, srk, sck, cbk = (
                                f"{pfx}.weight",
                                f"{pfx}.weight_s_rel",
                                f"{pfx}.weight_s_channel",
                                f"{pfx}.weight_codebook",
                            )
                            consumed.update((wk, srk, sck, cbk))
                            w_deq = _dequant_w4a8_to_bf16_on_dev(
                                tmap[wk],
                                tmap[srk],
                                tmap[sck],
                                tmap[cbk],
                                group_size=int(cq.get("group_size", 16)),
                                convrot_groupsize=int(cq.get("convrot_groupsize", 256)),
                                dev=dev,
                                h_cache=h_cache,
                            )

                        sub.weight = nn.Parameter(w_deq, requires_grad=False)
                        if bias is not None:
                            sub.bias = nn.Parameter(bias, requires_grad=False)

                    for k in lkeys:
                        if k in consumed:
                            continue
                        local = k[len(pstrip) :]
                        parts = local.split(".")
                        parent = layer.get_submodule(".".join(parts[:-1])) if len(parts) > 1 else layer
                        setattr(
                            parent,
                            parts[-1],
                            nn.Parameter(tmap[k].to(device=dev, non_blocking=True), requires_grad=False),
                        )

                    del tmap
                    out = layer(hidden, attention_mask=attn_mask, position_ids=pos_ids[0], position_embeddings=pos_emb)
                    hidden = out[0] if isinstance(out, tuple) else out
                    lang.layers[li] = nn.Identity()
            finally:
                stop_evt.set()
                for fut in inflight.values():
                    fut.cancel()
                pool.shutdown(wait=True, cancel_futures=True)
                with open_lock:
                    for cm_h in open_handles:
                        try:
                            cm_h.__exit__(None, None, None)
                        except Exception:
                            pass
                    open_handles.clear()

        feat = hidden[0, prompt_start:].detach().to(device="cpu", dtype=torch.bfloat16).float()
    if cache_path is not None:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_cp = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp")
            torch.save(feat.to(torch.bfloat16), tmp_cp)
            tmp_cp.replace(cache_path)
        except OSError:
            pass
    return feat


def mux_video_and_audio_mp4(
    frames_uint8: Any,   # [F, H, W, 3] uint8
    audio_stereo: Any,   # [2, S] float32 in [-1, 1]
    out_mp4: Path,
    *,
    fps: float = 12.5,
) -> Path:
    """Write decoded RGB video frames and 44.1 kHz stereo PCM audio into an H.264 + AAC MP4."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    f_np = frames_uint8.detach().cpu().numpy() if hasattr(frames_uint8, "detach") else np.asarray(frames_uint8)
    a_np = audio_stereo.detach().cpu().numpy() if hasattr(audio_stereo, "detach") else np.asarray(audio_stereo)
    n_frames, height, width, _ = f_np.shape

    with tempfile.TemporaryDirectory(prefix="ps5_magi2_mux_") as tmp:
        wav_path = Path(tmp) / "audio.wav"
        raw_vid = Path(tmp) / "video.rgb24"
        raw_vid.write_bytes(f_np.astype(np.uint8).tobytes())

        pcm = np.clip(a_np.T, -1.0, 1.0)
        pcm_i16 = (pcm * 32767.0).astype(np.int16)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(AUDIO_SAMPLE_RATE)
            wf.writeframes(pcm_i16.tobytes())

        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            str(raw_vid),
            "-i",
            str(wav_path),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            str(AUDIO_SAMPLE_RATE),
            "-shortest",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return out_mp4


def _decode_video_tiled(
    v_lat: Any,
    models_dir: Path,
    dec_dev: Any,
    tile_px: int,
    preloaded_tvae: Any = None,
) -> Any:
    import torch
    from turbo_vaed_standalone import get_turbo_vaed

    def _tile_w1d(length: int, overlap: int, is_first: bool, is_last: bool) -> Any:
        w = torch.ones(length, dtype=torch.float32)
        if overlap > 0 and length > overlap:
            ramp = torch.linspace(0.0, 1.0, overlap + 2, dtype=torch.float32)[1:-1]
            if not is_first:
                w[:overlap] = ramp
            if not is_last:
                w[-overlap:] = ramp.flip(0)
        return w

    vae_dtype = torch.bfloat16 if dec_dev.type == "cuda" else torch.float32
    tvae = preloaded_tvae
    if tvae is None:
        if dec_dev.type == "cuda":
            torch.cuda.empty_cache()
        tvae = get_turbo_vaed(str(models_dir / "vae/turbo_vae"), device=str(dec_dev), weight_dtype=vae_dtype)
    try:
        with torch.no_grad():
            z_in = v_lat.unsqueeze(0)
            _, _, _, h_l, w_l = z_in.shape
            if tile_px <= 0 or (h_l * 16 <= tile_px and w_l * 16 <= tile_px):
                return tvae.decode(z_in.to(device=dec_dev, dtype=vae_dtype)).float().squeeze(0).detach().cpu()

            t_lat = max(4, tile_px // 16)
            ov_lat = max(2, t_lat // 8)
            st_lat = max(1, t_lat - ov_lat)
            ys = list(range(0, max(1, h_l - t_lat + 1), st_lat))
            if ys[-1] + t_lat < h_l:
                ys.append(max(0, h_l - t_lat))
            xs = list(range(0, max(1, w_l - t_lat + 1), st_lat))
            if xs[-1] + t_lat < w_l:
                xs.append(max(0, w_l - t_lat))
            accum = None
            w_acc = None
            for yi, y0 in enumerate(ys):
                y1 = min(y0 + t_lat, h_l)
                wy = _tile_w1d((y1 - y0) * 16, ov_lat * 16, yi == 0, yi == len(ys) - 1)
                for xi, x0 in enumerate(xs):
                    x1 = min(x0 + t_lat, w_l)
                    wx = _tile_w1d((x1 - x0) * 16, ov_lat * 16, xi == 0, xi == len(xs) - 1)
                    pch = tvae.decode(z_in[:, :, :, y0:y1, x0:x1].to(device=dec_dev, dtype=vae_dtype)).float()[0].detach().cpu()
                    w2d = (wy[:, None] * wx[None, :])[None, None, :, :]
                    if accum is None:
                        accum = torch.zeros(pch.shape[0], pch.shape[1], h_l * 16, w_l * 16, dtype=torch.float32)
                        w_acc = torch.zeros(1, 1, h_l * 16, w_l * 16, dtype=torch.float32)
                    accum[:, :, y0 * 16 : y1 * 16, x0 * 16 : x1 * 16].add_(pch * w2d)
                    w_acc[:, :, y0 * 16 : y1 * 16, x0 * 16 : x1 * 16].add_(w2d)
            return accum / w_acc.clamp_min(1e-6)
    finally:
        del tvae
        gc.collect()
        if dec_dev.type == "cuda":
            torch.cuda.empty_cache()


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head-url", type=str, default="", help="Head PS5 HTTP endpoint (e.g. http://<HEAD_IP>:8090)")
    parser.add_argument("--models-dir", type=Path, required=True, help="Downloaded MAGI-2 encoders/decoders root")
    parser.add_argument("--prompt", type=str, default="", help="Text prompt for joint audio-video generation")
    parser.add_argument("--out", type=Path, required=True, help="Output MP4 path outside Git repository")
    parser.add_argument("--from-latents", type=Path, default=None, help="Decode directly from saved .latents.pt checkpoint")
    parser.add_argument("--width", type=int, default=640, help="Video width (multiple of 16, default: 640)")
    parser.add_argument("--height", type=int, default=352, help="Video height (multiple of 16, default: 352)")
    parser.add_argument("--seconds", type=float, default=5.0, help="Clip duration in seconds (default: 5.0)")
    parser.add_argument("--fps", type=float, default=12.5, help="Frame rate (12.5 or 25.0, default: 12.5)")
    parser.add_argument("--steps", type=int, default=None, help="Euler steps (default: 6 for exact/balanced, 4 for turbo)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic generation seed")
    parser.add_argument("--wire-quant", choices=("q4_hybrid", "q8_0", "q4_0", "bf16", "f32"), default="q4_hybrid")
    parser.add_argument(
        "--preset",
        choices=("exact", "balanced", "turbo"),
        default="balanced",
        help="Runtime speed/quality preset (default: balanced = 6-step 100%% Full-Attn & Top-8 + fast_gemm/compact_q4; exact = bit-exact reference)",
    )
    parser.add_argument("--enable-spark", action="store_true", help="Enable optional Spark sparse attention on all steps after warmup (default: OFF)")
    parser.add_argument("--spark-steps", type=int, default=None, help="Run Spark sparse attention only on first N steps, then 100%% Full-Attention landing (0 = OFF)")
    parser.add_argument("--video-early-topk", type=int, default=None, help="Video-only MoE Top-K cap (2..7) during --video-early-steps (8 = full Top-8)")
    parser.add_argument("--video-early-steps", type=int, default=None, help="Number of early steps using --video-early-topk before full Top-8 landing (0 = OFF)")
    parser.add_argument("--fast-edge-steps", type=int, default=None, help="Number of early steps using q4_hybrid Video wire on edge layers 0,1,38,39 (0 = OFF)")
    parser.add_argument("--q8-landing-layers", type=int, default=None, help="Number of tail layers upgraded to Q8_0 Video wire on final step (default: 10)")
    parser.add_argument("--fast-gemm", dest="fast_gemm", action="store_true", default=None, help="Enable high-occupancy BM=64 + 256-elem FP16-accum GEMM pipeline")
    parser.add_argument("--no-fast-gemm", dest="fast_gemm", action="store_false", help="Use bit-exact BM=64 + 32-elem FP32-flush GEMM pipeline (matches BM=128 exact bit-for-bit)")
    parser.add_argument("--compact-q4-scale", dest="compact_q4_scale", action="store_true", default=None, help="Group 4x32 Video FWHT-NF4 wire blocks with UFP8-E5M3x4 scale (17 B/blk, -15%% LAN bytes)")
    parser.add_argument("--no-compact-q4-scale", dest="compact_q4_scale", action="store_false", help="Use 32-bit FP32 scale per 32-element Video FWHT-NF4 wire block (20 B/blk)")
    parser.add_argument("--nf3-early-steps", type=int, default=None, help="Number of early Euler steps using 13.0 B/blk Quad-UFP8 FWHT-32 NF3 Video wire (0 = disabled)")
    parser.add_argument("--profile-kernels", action="store_true", help="Enable per-dispatch Vulkan GPU timestamp breakdown in /health")
    parser.add_argument("--host-device", type=str, default="cpu", help="Host encoder/decoder device (cpu, cuda, or auto)")
    parser.add_argument("--no-prompt-cache", action="store_true", help="Disable deterministic SHA-256 prompt feature disk cache")
    args = parser.parse_args()

    preset_defaults = {
        "exact":    {"steps": 6, "fast_gemm": False, "compact_q4": False, "nf3_steps": 0, "spark_steps": 0, "v_topk": 8, "v_steps": 0, "edge_steps": 0, "q8_tail": 10},
        "balanced": {"steps": 6, "fast_gemm": True,  "compact_q4": True,  "nf3_steps": 6, "spark_steps": 0, "v_topk": 8, "v_steps": 0, "edge_steps": 5, "q8_tail": 0},
        "turbo":    {"steps": 4, "fast_gemm": True,  "compact_q4": True,  "nf3_steps": 3, "spark_steps": 2, "v_topk": 4, "v_steps": 2, "edge_steps": 2, "q8_tail": 1},
    }[args.preset]

    eff_steps       = int(args.steps) if args.steps is not None else int(preset_defaults["steps"])
    eff_fast_gemm   = bool(args.fast_gemm) if args.fast_gemm is not None else bool(preset_defaults["fast_gemm"])
    eff_compact_q4  = bool(args.compact_q4_scale) if args.compact_q4_scale is not None else bool(preset_defaults["compact_q4"])
    eff_nf3_steps   = int(args.nf3_early_steps) if args.nf3_early_steps is not None else int(preset_defaults["nf3_steps"])
    eff_spark_steps = int(args.spark_steps) if args.spark_steps is not None else int(preset_defaults["spark_steps"])
    eff_v_topk      = int(args.video_early_topk) if args.video_early_topk is not None else int(preset_defaults["v_topk"])
    eff_v_steps     = int(args.video_early_steps) if args.video_early_steps is not None else int(preset_defaults["v_steps"])
    eff_edge_steps  = int(args.fast_edge_steps) if args.fast_edge_steps is not None else int(preset_defaults["edge_steps"])
    eff_q8_tail     = int(args.q8_landing_layers) if args.q8_landing_layers is not None else int(preset_defaults["q8_tail"])
    args.steps = eff_steps

    out_resolved = args.out.resolve()
    out_resolved.parent.mkdir(parents=True, exist_ok=True)
    preloaded_cpu_avae: list[Any] = [None]
    preloaded_tvae_box: list[Any] = [None, None]  # [tvae_model, device_str]
    lat_save_thr: threading.Thread | None = None
    lat_save_err: list[BaseException | None] = [None]

    eff_host_dev = "cuda" if (args.host_device == "auto" and torch.cuda.is_available()) else (
        "cpu" if args.host_device == "auto" else args.host_device
    )

    if args.from_latents is not None:
        ckpt = torch.load(args.from_latents, map_location="cpu", weights_only=True)
        v_lat = ckpt["v_lat"].float()
        a_lat = ckpt["a_lat"].float()
        fps_val = float(ckpt.get("fps", args.fps))
        print(f"[RELOAD] Loaded saved latents from {args.from_latents} (video={tuple(v_lat.shape)}, audio={tuple(a_lat.shape)})", flush=True)
    else:
        if not args.head_url or not args.prompt:
            raise ValueError("--head-url and --prompt are required unless --from-latents is set")
        health = check_ps5_head_health(args.head_url)
        print(f"[PS5-MAGI-2] Connected to Head PS5: {json.dumps(health)}", flush=True)

        v_t, a_t = latent_lengths(args.seconds, fps=args.fps, stride=4)
        h_lat, w_lat = args.height // 16, args.width // 16
        pre_noise_box: list[Any] = [None, None]

        # v12 A-7: Pre-warm Dual-PS5 (2-socket :8091 lane + workspace + Layer 2 Heads 0..2 NVMe DMA)
        # AND sample deterministic stream noise concurrently while host encodes the prompt!
        def _bg_ps5_warmup_and_noise() -> None:
            try:
                est_T = max(64, ((v_t * h_lat * w_lat + a_t + 176 + 63) & ~63))
                wreq = urllib.request.Request(
                    f"{args.head_url.rstrip('/')}/v1/magi2/warmup",
                    data=struct.pack("<I", est_T),
                    method="POST",
                    headers={"Content-Type": "application/octet-stream"},
                )
                with urllib.request.urlopen(wreq, timeout=15.0) as wresp:
                    _ = wresp.read()
            except Exception:
                pass
            try:
                pre_noise_box[0] = sample_stream_noise((48, v_t, h_lat, w_lat), seed=args.seed, stream="base_video")
                pre_noise_box[1] = sample_stream_noise((a_t, 64), seed=args.seed, stream="base_audio")
            except Exception:
                pre_noise_box[0] = None

        warmup_thr = threading.Thread(target=_bg_ps5_warmup_and_noise, daemon=True)
        warmup_thr.start()

        enc_dev = args.host_device
        if enc_dev == "auto":
            enc_dev = "cpu"
            if torch.cuda.is_available():
                try:
                    free_b, _ = torch.cuda.mem_get_info()
                    if free_b >= (2560 << 20):
                        enc_dev = "cuda"
                except Exception:
                    enc_dev = "cpu"

        t_enc0 = time.monotonic()
        print(f"[1/4] Encoding prompt on host ({enc_dev}, cache={not args.no_prompt_cache}) via W4A8 Qwen3.5-27B...", flush=True)
        try:
            text_feat = encode_prompt_qwen35_w4a8(
                args.prompt,
                args.models_dir,
                device=enc_dev,
                use_cache=not args.no_prompt_cache,
            )
        except RuntimeError as exc:
            if enc_dev != "cpu" and "out of memory" in str(exc).lower():
                print("[WARN] Qwen3.5-27B CUDA OOM; falling back to CPU...", flush=True)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                text_feat = encode_prompt_qwen35_w4a8(
                    args.prompt,
                    args.models_dir,
                    device="cpu",
                    use_cache=not args.no_prompt_cache,
                )
            else:
                raise
        print(f"[1.5/4] Prompt features ready ({tuple(text_feat.shape)}) in {time.monotonic() - t_enc0:.2f}s", flush=True)
        # Guard PS5's upfront 15,360-token fast-path workspace against oversized prompts on short clips,
        # and enforce the zero-reallocation multi-bank chunked long-video ceiling (46,272 tokens on Dual-PS5).
        is_ps5_hw = "PlayStation 5" in str(health.get("vulkan_device", ""))
        ps5_ws_token_cap = int(health.get("fast_workspace_tokens") or 15360)
        max_seq_token_cap = int(health.get("max_sequence_tokens") or (46272 if is_ps5_hw else 262144))
        base_va_tokens = v_t * h_lat * w_lat + a_t
        if max_seq_token_cap > 0 and base_va_tokens >= max_seq_token_cap:
            raise ValueError(
                f"Requested {args.width}x{args.height} @ {args.seconds}s ({args.fps} fps) requires {base_va_tokens} "
                f"video+audio tokens, exceeding server max_sequence_tokens={max_seq_token_cap}"
            )
        if is_ps5_hw and base_va_tokens < ps5_ws_token_cap and base_va_tokens + int(text_feat.shape[0]) > ps5_ws_token_cap:
            max_txt = max(1, ps5_ws_token_cap - base_va_tokens)
            print(
                f"[INFO] Clamping prompt features {int(text_feat.shape[0])} -> {max_txt} tokens "
                f"to keep clip inside PS5 {ps5_ws_token_cap}-token fast-path workspace",
                flush=True,
            )
            text_feat = text_feat[:max_txt].contiguous()
        elif max_seq_token_cap > 0 and base_va_tokens < max_seq_token_cap and base_va_tokens + int(text_feat.shape[0]) > max_seq_token_cap:
            max_txt = max(1, max_seq_token_cap - base_va_tokens)
            print(
                f"[INFO] Clamping prompt features {int(text_feat.shape[0])} -> {max_txt} tokens "
                f"to fit {max_seq_token_cap}-token multi-bank long-video ceiling",
                flush=True,
            )
            text_feat = text_feat[:max_txt].contiguous()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        warmup_thr.join(timeout=20.0)
        seq_in = build_magi2_sequence_inputs(
            grid=(v_t, h_lat, w_lat),
            fps=args.fps,
            stride=4,
            audio_len=a_t,
            text_features=text_feat,
        )
        v_noise = pre_noise_box[0] if pre_noise_box[0] is not None else sample_stream_noise((48, v_t, h_lat, w_lat), seed=args.seed, stream="base_video")
        a_noise = pre_noise_box[1] if pre_noise_box[1] is not None else sample_stream_noise((a_t, 64), seed=args.seed, stream="base_audio")

        # v12 A-7: Preload BOTH CPU AudioVAE AND Host GPU TurboVAED (+ MIOpen kernel warmup) while Dual-PS5 runs denoising!
        def _bg_preload_vaes() -> None:
            time.sleep(0.5)
            try:
                from ear_vae_standalone import AudioVAE as _AudioVAE

                preloaded_cpu_avae[0] = _AudioVAE(
                    str(args.models_dir / "vae/ear_vae"),
                    str(args.models_dir / "dit/audio_latent_stats.safetensors"),
                    torch.device("cpu"),
                )
            except Exception:
                preloaded_cpu_avae[0] = None
            try:
                from turbo_vaed_standalone import get_turbo_vaed as _get_turbo_vaed

                v_dt = torch.bfloat16 if eff_host_dev == "cuda" else torch.float32
                tv = _get_turbo_vaed(str(args.models_dir / "vae/turbo_vae"), device=eff_host_dev, weight_dtype=v_dt)
                if eff_host_dev == "cuda":
                    with torch.no_grad():
                        _ = tv.decode(torch.zeros((1, 48, 2, 4, 4), device=eff_host_dev, dtype=v_dt))
                    torch.cuda.synchronize()
                preloaded_tvae_box[0] = tv
                preloaded_tvae_box[1] = eff_host_dev
            except Exception:
                preloaded_tvae_box[0] = None

        preload_thr = threading.Thread(target=_bg_preload_vaes, daemon=True)
        preload_thr.start()

        wmap = {
            "q4_hybrid": cm.MAGI2_DTYPE_Q4_HYBRID,
            "q4_0": cm.MAGI2_DTYPE_Q4_0,
            "q8_0": cm.MAGI2_DTYPE_Q8_0,
            "bf16": cm.MAGI2_DTYPE_BF16,
            "f32": cm.MAGI2_DTYPE_F32,
        }
        t_ps5 = time.monotonic()
        is_long_mode = int(seq_in["total"]) > int(health.get("fast_workspace_tokens") or 15360)
        print(
            f"[2/4] Dispatching {args.steps}-step shifted Euler denoising ({seq_in['valid']} tokens"
            f"{' [LONG-VIDEO RAM-CHUNKED]' if is_long_mode else ''}, "
            f"preset={args.preset}, fast_gemm={eff_fast_gemm}, compact_q4={eff_compact_q4}, nf3_steps={eff_nf3_steps}, spark_steps={eff_spark_steps}, "
            f"vid_topk={eff_v_topk}@{eff_v_steps}, fast_edge={eff_edge_steps}, q8_tail={eff_q8_tail}) to Dual-PS5...",
            flush=True,
        )
        v_lat, a_lat = run_dual_ps5_denoise_loop(
            args.head_url,
            seq_inputs=seq_in,
            video_init=v_noise,
            audio_init=a_noise,
            steps=args.steps,
            wire_dtype=wmap[args.wire_quant],
            enable_spark=args.enable_spark,
            spark_early_steps=eff_spark_steps,
            video_early_steps=eff_v_steps,
            video_early_topk=eff_v_topk,
            fast_edge_steps=eff_edge_steps,
            q8_landing_layers=eff_q8_tail,
            fast_gemm=eff_fast_gemm,
            profile_kernels=args.profile_kernels,
            compact_q4_scale=eff_compact_q4,
            nf3_early_steps=eff_nf3_steps,
        )
        ps5_elapsed = time.monotonic() - t_ps5
        preload_thr.join(timeout=30.0)
        fps_val = float(args.fps)

        lat_ckpt = out_resolved.with_suffix(".latents.pt")
        lat_tmp = lat_ckpt.with_name(lat_ckpt.name + ".tmp")
        v_lat_cpu = v_lat.detach().cpu()
        a_lat_cpu = a_lat.detach().cpu()

        def _bg_save_latents() -> None:
            try:
                torch.save(
                    {
                        "v_lat": v_lat_cpu,
                        "a_lat": a_lat_cpu,
                        "width": args.width,
                        "height": args.height,
                        "seconds": args.seconds,
                        "fps": fps_val,
                        "steps": args.steps,
                        "seed": args.seed,
                        "preset": args.preset,
                        "fast_gemm": eff_fast_gemm,
                        "compact_q4_scale": eff_compact_q4,
                        "nf3_early_steps": eff_nf3_steps,
                        "spark_enabled": bool(args.enable_spark or eff_spark_steps > 0),
                        "spark_early_steps": eff_spark_steps,
                        "video_early_topk": eff_v_topk,
                        "video_early_steps": eff_v_steps,
                        "fast_edge_steps": eff_edge_steps,
                        "q8_landing_layers": eff_q8_tail,
                        "prompt": args.prompt,
                        "ps5_denoise_seconds": round(ps5_elapsed, 3),
                    },
                    lat_tmp,
                )
                lat_tmp.replace(lat_ckpt)
            except BaseException as exc:
                lat_save_err[0] = exc

        lat_save_thr = threading.Thread(target=_bg_save_latents, daemon=True)
        lat_save_thr.start()
        print(
            f"[2.5/4] Dual-PS5 denoising finished in {ps5_elapsed:.2f}s ({ps5_elapsed / max(1, args.steps):.2f}s/step); "
            f"saving checkpoint async -> {lat_ckpt}",
            flush=True,
        )

    t_post = time.monotonic()
    print("[3/4] Decoding video (MAGI-2-TurboVAED) and 44.1 kHz stereo audio (EAR_VAE)...", flush=True)
    from ear_vae_standalone import AudioVAE

    req_dev = torch.device(eff_host_dev)
    if req_dev.type == "cuda":
        attempts: list[tuple[Any, int]] = [(req_dev, 192), (req_dev, 128), (torch.device("cpu"), 192)]
    else:
        attempts = [(torch.device("cpu"), 192)]

    # Decode 44.1 kHz stereo audio on preloaded CPU AudioVAE concurrently while TurboVAED decodes video!
    bg_audio_res: list[Any] = [None, None]  # [wav_stereo, sample_rate]

    def _bg_decode_audio() -> None:
        if preloaded_cpu_avae[0] is None:
            return
        try:
            avae_cpu = preloaded_cpu_avae[0]
            preloaded_cpu_avae[0] = None
            with torch.no_grad():
                bg_audio_res[0] = avae_cpu.decode(a_lat.to(torch.device("cpu"))).float().detach().cpu()
                bg_audio_res[1] = int(avae_cpu.sample_rate)
            del avae_cpu
        except Exception:
            bg_audio_res[0] = None

    aud_thr: threading.Thread | None = None
    if preloaded_cpu_avae[0] is not None:
        aud_thr = threading.Thread(target=_bg_decode_audio, daemon=True)
        aud_thr.start()

    vid_dec = None
    last_err: Exception | None = None
    for cand_dev, cand_tile in attempts:
        try:
            use_pre_tv = preloaded_tvae_box[0] if (preloaded_tvae_box[0] is not None and str(cand_dev) == preloaded_tvae_box[1]) else None
            preloaded_tvae_box[0] = None
            vid_dec = _decode_video_tiled(v_lat, args.models_dir, cand_dev, cand_tile, preloaded_tvae=use_pre_tv)
            break
        except RuntimeError as exc:
            last_err = exc
            if "out of memory" not in str(exc).lower():
                raise
            print(
                f"[WARN] TurboVAED OOM on {cand_dev} (tile_px={cand_tile}px); retrying smaller tile / CPU fallback...",
                flush=True,
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if vid_dec is None:
        raise RuntimeError(f"TurboVAED failed across all device/tile fallbacks: {last_err}")

    n_tail = tail_frames(fps_val)
    if n_tail > 0:
        vid_dec = torch.cat([vid_dec, vid_dec[:, -1:].repeat(1, n_tail, 1, 1)], dim=1)
    frames_u8 = ((vid_dec.clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8).permute(1, 2, 3, 0).contiguous()
    del vid_dec
    gc.collect()

    if aud_thr is not None:
        aud_thr.join()

    wav_stereo = None
    if bg_audio_res[0] is not None and bg_audio_res[1] is not None:
        target_samples = round(frames_u8.shape[0] * int(bg_audio_res[1]) / fps_val)
        wav_stereo = bg_audio_res[0][..., :target_samples].contiguous()
        bg_audio_res[0] = None
    else:
        audio_devs = [req_dev, torch.device("cpu")] if req_dev.type == "cuda" else [torch.device("cpu")]
        for adev in audio_devs:
            try:
                avae = AudioVAE(
                    str(args.models_dir / "vae/ear_vae"),
                    str(args.models_dir / "dit/audio_latent_stats.safetensors"),
                    adev,
                )
                with torch.no_grad():
                    wav_stereo = avae.decode(a_lat.to(adev)).float().detach().cpu()
                target_samples = round(frames_u8.shape[0] * int(avae.sample_rate) / fps_val)
                wav_stereo = wav_stereo[..., :target_samples].contiguous()
                del avae
                break
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower() or adev.type == "cpu":
                    raise
                print("[WARN] EAR_VAE OOM on CUDA; falling back to CPU...", flush=True)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    out_mp4 = mux_video_and_audio_mp4(frames_u8, wav_stereo, out_resolved, fps=fps_val)
    if lat_save_thr is not None:
        lat_save_thr.join()
        if lat_save_err[0] is not None:
            raise lat_save_err[0]
    post_elapsed = time.monotonic() - t_post
    print(f"[4/4] Rendered 44.1 kHz stereo joint audio-video MP4 in {post_elapsed:.2f}s -> {out_mp4}", flush=True)


if __name__ == "__main__":
    main()
