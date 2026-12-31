#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Streaming DMD2-fusing Dual-PS5 Hybrid Quantizer & Packer for PS5-MAGI-2.

Converts `sand-ai/MAGI-2` (from either `Alissonerdx/MAGI-2-ComfyUI` `magi2_lf_non_moe_bf16` +
`w4a8_sharded`, full BF16 shards, or an offline mini-checkpoint directory) into isolated
PS5-MAGI-2 (`Title PPSA99196`) artifacts:
  - `head/magi2-head.mg2trk` (`MG2TRK01`, PreAdapter + Layers 0..19 non-MoE trunk, <= 1.987 GiB banks)
  - `head/moe_layer_02..19.mg2moe` (`MG2MOE21`, 4096-byte O_DIRECT aligned IQ2_XS expert bundles)
  - `tail/magi2-tail.mg2trk` (`MG2TRK01`, Layers 20..39 non-MoE trunk + PostAdapter, <= 1.987 GiB banks)
  - `tail/moe_layer_20..37.mg2moe` (`MG2MOE21`, 4096-byte O_DIRECT aligned IQ2_XS expert bundles)
  - `model-receipt.json`
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import time
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

try:
    from safetensors import safe_open
except ImportError:  # pragma: no cover
    safe_open = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[1]

# Match native/magi2/magi2_format.h enum Magi2DType
MAGI2_DTYPE_F32 = 0
MAGI2_DTYPE_F16 = 1
MAGI2_DTYPE_BF16 = 2
MAGI2_DTYPE_Q4_0 = 3
MAGI2_DTYPE_Q8_0 = 4
MAGI2_DTYPE_IQ4_XS = 5
MAGI2_DTYPE_IQ2_XS = 6
MAGI2_DTYPE_QTIP_2BIT = 7
MAGI2_DTYPE_W3A8 = 8
MAGI2_DTYPE_W4_INT8 = 9
MAGI2_DTYPE_Q4_HYBRID = 10
MAGI2_QTIP_LUTS_BYTES = 16384
MAGI2_W3A8_CB_PAGE_BYTES = 4096
MAGI2_PLANAR_CB_BYTES = 64

MAGI2_ROLE_STANDALONE = 0
MAGI2_ROLE_HEAD = 1
MAGI2_ROLE_TAIL = 2
MAGI2_ROLE_TP0 = 3
MAGI2_ROLE_TP1 = 4

MAGI2_TRUNK_MAGIC = b"MG2TRK01"
MAGI2_MOE_MAGIC = b"MG2MOE21"
MAGI2_O_DIRECT_ALIGN = 4096
MAGI2_MAX_BANK_BYTES = 2133525504  # <= 1.987 GiB Direct-RAM suballocation limit

_H4 = (
    (1.0, 1.0, 1.0, -1.0),
    (1.0, 1.0, -1.0, 1.0),
    (1.0, -1.0, 1.0, 1.0),
    (-1.0, 1.0, 1.0, 1.0),
)
_HADAMARD_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def _align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


def compile_quantizer_lib(build_dir: Path | None = None) -> ctypes.CDLL:
    """Compile tools/magi2_quantizers.c outside the Git repository and return CDLL."""
    bdir = (build_dir or Path(tempfile.gettempdir()) / "ps5_magi2_host_build").resolve()
    if bdir == ROOT or ROOT in bdir.parents:
        raise ValueError(f"Host build directory must stay outside Git repository: {bdir}")
    bdir.mkdir(parents=True, exist_ok=True)
    c_src = ROOT / "tools/magi2_quantizers.c"
    h_fmt = ROOT / "native/magi2/magi2_format.h"
    h_qnt = ROOT / "native/magi2/magi2_quants.h"
    so_path = bdir / "libmagi2_quantizers.so"

    need_build = not so_path.is_file()
    if not need_build:
        so_mtime = so_path.stat().st_mtime
        need_build = any(p.stat().st_mtime > so_mtime for p in (c_src, h_fmt, h_qnt))

    if need_build:
        cc = os.environ.get("CC", "clang")
        cmd = [
            cc,
            "-O3",
            "-march=native",
            "-shared",
            "-fPIC",
            "-pthread",
            str(c_src),
            "-lm",
            "-o",
            str(so_path),
        ]
        subprocess.run(cmd, check=True)

    lib = ctypes.CDLL(str(so_path))
    lib.magi2_row_bytes.argtypes = [ctypes.c_int, ctypes.c_int64]
    lib.magi2_row_bytes.restype = ctypes.c_size_t
    lib.magi2_matrix_bytes.argtypes = [ctypes.c_int, ctypes.c_int64, ctypes.c_int64]
    lib.magi2_matrix_bytes.restype = ctypes.c_size_t
    lib.magi2_quantize_f32_rows.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    lib.magi2_quantize_f32_rows.restype = ctypes.c_size_t
    lib.magi2_quantize_bf16_rows.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    lib.magi2_quantize_bf16_rows.restype = ctypes.c_size_t
    lib.magi2_dequantize_rows.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    lib.magi2_dequantize_rows.restype = ctypes.c_int
    return lib


def quantize_tensor_2d(lib: ctypes.CDLL, weight_f32: torch.Tensor, dtype: int) -> bytes:
    """Quantize a contiguous 2D FP32 tensor [nrows, cols] using the C quantizer library."""
    w = weight_f32.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if w.ndim == 1:
        w = w.unsqueeze(0)
    elif w.ndim == 3:
        w = w.reshape(-1, w.shape[-1]).contiguous()
    nrows, cols = int(w.shape[0]), int(w.shape[1])
    total_bytes = int(lib.magi2_matrix_bytes(dtype, nrows, cols))
    if total_bytes <= 0:
        raise ValueError(f"Unsupported quantization dtype={dtype} for shape=({nrows}, {cols})")
    out_buf = (ctypes.c_uint8 * total_bytes)()
    written = int(lib.magi2_quantize_f32_rows(dtype, w.data_ptr(), ctypes.byref(out_buf), nrows, cols))
    if written != total_bytes:
        raise RuntimeError(f"Quantization failed for shape=({nrows}, {cols}) dtype={dtype}: {written}/{total_bytes}")
    return bytes(out_buf)


def dequantize_tensor_2d(lib: ctypes.CDLL, raw: bytes, dtype: int, nrows: int, cols: int) -> torch.Tensor:
    out = torch.empty((nrows, cols), dtype=torch.float32)
    buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
    rc = int(lib.magi2_dequantize_rows(dtype, ctypes.byref(buf), out.data_ptr(), nrows, cols))
    if rc != 0:
        raise RuntimeError(f"Dequantization failed for dtype={dtype} shape=({nrows}, {cols})")
    return out


def hadamard_convrot(size: int, device: torch.device) -> torch.Tensor:
    key = (size, str(device))
    if key not in _HADAMARD_CACHE:
        base = torch.tensor(_H4, device=device, dtype=torch.float32)
        mat = base
        while mat.shape[0] < size:
            mat = torch.kron(mat, base)
        if mat.shape[0] != size:
            raise ValueError(f"convrot_groupsize must be a power of 4, got {size}")
        _HADAMARD_CACHE[key] = mat / math.sqrt(size)
    return _HADAMARD_CACHE[key]


def dequant_latentflow_w4a8(
    qdata: torch.Tensor,
    s_rel: torch.Tensor,
    s_channel: torch.Tensor,
    codebook: torch.Tensor,
    *,
    group_size: int = 16,
    convrot_groupsize: int = 256,
    device: torch.device | None = None,
    chunk_rows: int = 4096,
) -> torch.Tensor:
    """Bit-exact standalone PyTorch dequantizer for LatentFlow `asym_w4a8_int8` (4-bit) & `w3a8_int8` (3-bit) tensors."""
    dev = device or qdata.device
    orig_leading = qdata.shape[:-1]
    n_groups = int(s_rel.shape[-1])
    k_cols = n_groups * group_size
    n_codes = int(codebook.numel())
    if n_codes not in (8, 16):
        raise ValueError(f"Unsupported integer-grid codebook size: {n_codes}")

    row_q_bytes = (k_cols * 3) // 8 if n_codes == 8 else (k_cols // 2)
    q_all = qdata.view(torch.uint8).reshape(-1, row_q_bytes)
    sr_all = s_rel.reshape(-1, n_groups)
    sc_all = s_channel.reshape(-1, 1)
    n_rows = int(q_all.shape[0])

    cb = codebook.to(device=dev, dtype=torch.float32).view(1, 1, n_codes)
    h_bf16 = hadamard_convrot(convrot_groupsize, dev).to(torch.bfloat16).float() if convrot_groupsize else None

    out_dev = qdata.device if n_rows > chunk_rows else dev
    out = torch.empty((n_rows, k_cols), dtype=torch.float32, device=out_dev)

    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, n_rows)
        q_u8 = q_all[r0:r1].to(device=dev)
        sr = sr_all[r0:r1].to(device=dev, dtype=torch.float32)
        sc = sc_all[r0:r1].to(device=dev, dtype=torch.float32)

        if n_codes == 16:
            codes = torch.empty((r1 - r0, n_groups, group_size), dtype=torch.int64, device=dev)
            codes_flat = codes.view(r1 - r0, k_cols // 2, 2)
            codes_flat[..., 0] = (q_u8 & 0x0F).to(torch.int64)
            codes_flat[..., 1] = ((q_u8 >> 4) & 0x0F).to(torch.int64)
        else:
            lo_bytes = q_u8[:, : k_cols // 4]
            hi_bytes = q_u8[:, k_cols // 4 :]
            lo = torch.empty((r1 - r0, k_cols // 4, 4), dtype=torch.int64, device=dev)
            for b in range(4):
                lo[..., b] = ((lo_bytes >> (2 * b)) & 0x03).to(torch.int64)
            hi = torch.empty((r1 - r0, k_cols // 8, 8), dtype=torch.int64, device=dev)
            for b in range(8):
                hi[..., b] = (((hi_bytes >> b) & 0x01).to(torch.int64)) << 2
            codes = (lo.reshape(r1 - r0, k_cols) | hi.reshape(r1 - r0, k_cols)).view(r1 - r0, n_groups, group_size)
            del lo_bytes, hi_bytes, lo, hi
        del q_u8

        levels = (cb * sr.unsqueeze(-1)).round().clamp_(-127.0, 127.0)
        rot = torch.gather(levels, -1, codes).reshape(r1 - r0, k_cols)
        del levels, codes
        rot.mul_(sc)
        if h_bf16 is not None:
            rot = (rot.reshape(r1 - r0, k_cols // convrot_groupsize, convrot_groupsize) @ h_bf16).reshape(r1 - r0, k_cols)
        out[r0:r1] = rot.to(device=out_dev)
        del rot

    return out.reshape(*orig_leading, k_cols)


def load_dmd2_lora_map(
    lora_path: Path | None,
    *,
    strength: float = 1.0,
    skip_edge_layers: bool = True,
) -> dict[str, tuple[torch.Tensor, torch.Tensor, float]]:
    """Load DMD2 4-6 step LoRA pairs {module_prefix: (lora_A_f32, lora_B_f32, scale)}."""
    if lora_path is None:
        return {}
    mapping: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
    edge = {0, 1, 38, 39} if skip_edge_layers else set()
    with safe_open(str(lora_path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        keys = set(f.keys())
        global_alpha = float(meta["lora_alpha"]) if "lora_alpha" in meta else None
        prefixes = sorted(k[: -len(".lora_A")] for k in keys if k.endswith(".lora_A"))
        for pfx in prefixes:
            if ".layers." in pfx:
                lnum_s = pfx.split(".layers.", 1)[1].split(".", 1)[0]
                if lnum_s.isdigit() and int(lnum_s) in edge:
                    continue
            b_key = f"{pfx}.lora_B"
            if b_key not in keys:
                continue
            a = f.get_tensor(f"{pfx}.lora_A").float()
            b = f.get_tensor(b_key).float()
            rank = int(a.shape[0] if a.ndim == 2 else a.shape[1])
            alpha_key = f"{pfx}.alpha"
            if alpha_key in keys:
                alpha = float(f.get_tensor(alpha_key).float().item())
            elif global_alpha is not None:
                alpha = global_alpha
            else:
                alpha = float(rank)
            mapping[pfx] = (a, b, strength * (alpha / float(rank)))
    return mapping


def fuse_lora_into_weight(
    tensor_name: str,
    weight_f32: torch.Tensor,
    lora_map: dict[str, tuple[torch.Tensor, torch.Tensor, float]],
    num_modality: int = 1,
) -> torch.Tensor:
    if not tensor_name.endswith(".weight"):
        return weight_f32
    pfx = tensor_name[: -len(".weight")]
    if pfx not in lora_map:
        return weight_f32
    a, b, scale = lora_map[pfx]
    w = weight_f32.float().clone()
    if num_modality == 1 or (a.ndim == 2 and b.ndim == 2 and b.shape[0] == w.shape[0]):
        w.add_((b @ a) * scale)
        return w
    out_per_mod = w.shape[0] // num_modality
    w_view = w.view(num_modality, out_per_mod, w.shape[1])
    for m in range(num_modality):
        am = a[m] if a.ndim == 3 else a
        bm = b[m] if b.ndim == 3 else b.view(num_modality, out_per_mod, a.shape[0])[m]
        w_view[m].add_((bm @ am) * scale)
    return w


def choose_trunk_dtype(
    tensor_name: str,
    cols: int,
    prefer_iq4: bool = True,
    trunk_dtype: str | None = None,
) -> int:
    """Select precision preserving all sensitive adapters, mHC, norms, sinks, linear_g, and routers."""
    sensitive_tokens = (
        "pre_adapter.video_embedder.",
        "pre_adapter.audio_embedder.",
        "pre_adapter.text_embedder.bias",
        "post_adapter.",
        ".pre_norm.",
        ".q_norm.",
        ".k_norm.",
        ".sinks",
        ".linear_g.",
        ".mhc_attn.",
        ".mhc_mlp.",
        ".router.",
    )
    if any(tok in tensor_name for tok in sensitive_tokens):
        return MAGI2_DTYPE_F32
    if tensor_name == "pre_adapter.text_embedder.weight":
        return MAGI2_DTYPE_BF16
    if cols >= 256 and (cols % 256) == 0:
        if trunk_dtype == "w4_int8":
            return MAGI2_DTYPE_W4_INT8
        if trunk_dtype == "w3a8":
            return MAGI2_DTYPE_W3A8
        if prefer_iq4 or trunk_dtype in (None, "iq4_xs"):
            return MAGI2_DTYPE_IQ4_XS
    if cols >= 32 and (cols % 32) == 0:
        return MAGI2_DTYPE_Q8_0
    return MAGI2_DTYPE_F32


def pack_trunk_file(
    out_path: Path,
    *,
    role: int,
    cfg: dict[str, Any],
    layer_start: int,
    layer_end_inc: int,
    tensors: list[tuple[str, int, tuple[int, ...], bytes]],
    dmd2_fused: bool,
    tp_degree: int = 1,
    tp_rank: int = 0,
) -> dict[str, Any]:
    """Write an isolated `MG2TRK01` GDDR6 trunk file with <= 1.987 GiB bank suballocation checks."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    num_tensors = len(tensors)
    dir_end = 128 + num_tensors * 128
    data_offset = _align_up(dir_end, MAGI2_O_DIRECT_ALIGN)

    entries_bin = bytearray()
    bank_idx = 0
    bank_used = 0
    bank_sizes: list[int] = [0]
    cur_off = data_offset
    offsets: list[int] = []

    for name, dtype, shape, payload in tensors:
        nbytes = len(payload)
        if nbytes > MAGI2_MAX_BANK_BYTES:
            raise ValueError(f"Single tensor {name} ({nbytes} B) exceeds PS5 Direct-RAM bank cap")
        aligned_bank_pos = _align_up(bank_used, 64)
        if aligned_bank_pos + nbytes > MAGI2_MAX_BANK_BYTES:
            bank_idx += 1
            bank_used = 0
            bank_sizes.append(0)
            aligned_bank_pos = 0
        bank_used = aligned_bank_pos + nbytes
        bank_sizes[bank_idx] = bank_used

        cur_off = _align_up(cur_off, 64)
        offsets.append(cur_off)
        name_bytes = name.encode("utf-8")
        if len(name_bytes) >= 72:
            raise ValueError(f"Tensor name exceeds 71 chars: {name}")
        padded_name = name_bytes + b"\x00" * (72 - len(name_bytes))
        ndim = len(shape)
        s3 = (
            int(shape[0]) if ndim >= 1 else 1,
            int(shape[1]) if ndim >= 2 else 1,
            int(shape[2]) if ndim >= 3 else 1,
        )
        entry = struct.pack(
            "<72sII3QIIQQ",
            padded_name,
            dtype,
            ndim,
            s3[0],
            s3[1],
            s3[2],
            bank_idx,
            0,
            cur_off,
            nbytes,
        )
        assert len(entry) == 128
        entries_bin.extend(entry)
        cur_off += nbytes

    total_file_bytes = _align_up(cur_off, MAGI2_O_DIRECT_ALIGN)
    moe_cfg = cfg.get("moe_config", {})
    mhc_cfg = cfg.get("mhc_config", {})
    hdr = struct.pack(
        "<8s15If8IQQ3B5s",
        MAGI2_TRUNK_MAGIC,
        1,  # version
        role,
        int(cfg["num_layers"]),
        int(layer_start),
        int(layer_end_inc),
        int(cfg["hidden_size"]),
        int(cfg["head_dim"]),
        int(cfg["num_heads_q"]),
        int(cfg["num_heads_kv"]),
        int(mhc_cfg.get("num_stream", 4)),
        int(cfg["intermediate_size"]),
        int(moe_cfg.get("split_merge_intermediate_size") or cfg["hidden_size"]),
        int(moe_cfg["num_heads"]),
        int(moe_cfg["num_experts"]),
        int(moe_cfg["top_k"]),
        float(moe_cfg["route_scale"]),
        int(moe_cfg["expert_intermediate_size"]),
        int(moe_cfg["shared_expert_intermediate_size"]),
        int(moe_cfg["modality_specific_expert_intermediate_size"]),
        int(cfg["video_in_channels"]),
        int(cfg["audio_in_channels"]),
        int(cfg["text_in_channels"]),
        num_tensors,
        len(bank_sizes),
        data_offset,
        total_file_bytes,
        1 if dmd2_fused else 0,
        int(tp_degree),
        int(tp_rank),
        b"\x00" * 5,
    )
    assert len(hdr) == 128

    h = hashlib.sha256()
    with out_path.open("wb") as f:
        f.write(hdr)
        h.update(hdr)
        f.write(entries_bin)
        h.update(entries_bin)
        pad0 = b"\x00" * (data_offset - (128 + len(entries_bin)))
        if pad0:
            f.write(pad0)
            h.update(pad0)
        pos = data_offset
        for (_, _, _, payload), off in zip(tensors, offsets):
            if off > pos:
                gap = b"\x00" * (off - pos)
                f.write(gap)
                h.update(gap)
                pos = off
            f.write(payload)
            h.update(payload)
            pos += len(payload)
        if total_file_bytes > pos:
            tail_pad = b"\x00" * (total_file_bytes - pos)
            f.write(tail_pad)
            h.update(tail_pad)

    role_names = {
        MAGI2_ROLE_HEAD: "head",
        MAGI2_ROLE_TAIL: "tail",
        MAGI2_ROLE_TP0: "tp0",
        MAGI2_ROLE_TP1: "tp1",
    }
    return {
        "path": str(out_path),
        "role": role_names.get(role, "standalone"),
        "tp_degree": tp_degree,
        "tp_rank": tp_rank,
        "bytes": total_file_bytes,
        "sha256": h.hexdigest(),
        "num_tensors": num_tensors,
        "num_banks": len(bank_sizes),
        "bank_bytes": bank_sizes,
    }


def make_tp2_local_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    """Return per-rank local geometry config for TP=2 full-40L Tensor+Head-Parallel execution."""
    out = dict(cfg)
    moe = dict(cfg["moe_config"])
    mid = int(moe.get("split_merge_intermediate_size") or cfg["hidden_size"])
    out["num_heads_q"] = int(cfg["num_heads_q"]) // 2
    out["num_heads_kv"] = int(cfg["num_heads_kv"]) // 2
    out["intermediate_size"] = int(cfg["intermediate_size"]) // 2
    moe["split_merge_intermediate_size"] = mid // 2
    moe["num_heads"] = int(moe["num_heads"]) // 2
    moe["shared_expert_intermediate_size"] = int(moe["shared_expert_intermediate_size"]) // 2
    moe["modality_specific_expert_intermediate_size"] = int(moe["modality_specific_expert_intermediate_size"]) // 2
    out["moe_config"] = moe
    return out


def shard_trunk_tensor_tp2(
    tensor_name: str,
    t_f32: torch.Tensor,
    cfg: dict[str, Any],
    num_mod: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a non-MoE trunk tensor into exact (rank0_shard, rank1_shard) for TP=2."""
    C = int(cfg["hidden_size"])
    D = int(cfg["head_dim"])
    Hq = int(cfg["num_heads_q"])
    Hkv = int(cfg["num_heads_kv"])
    F = int(cfg["intermediate_size"])
    moe_cfg = cfg["moe_config"]
    mid = int(moe_cfg.get("split_merge_intermediate_size") or C)
    Hm = int(moe_cfg["num_heads"])
    Em = int(moe_cfg["num_experts"])
    f_shr = int(moe_cfg["shared_expert_intermediate_size"])
    f_mod = int(moe_cfg["modality_specific_expert_intermediate_size"])

    hq2, hkv2, f2, mid2 = Hq // 2, Hkv // 2, F // 2, mid // 2
    fs2, fm2, re2 = f_shr // 2, f_mod // 2, (Hm // 2) * Em

    if tensor_name.endswith(".attention.sinks"):
        return t_f32[:hq2].contiguous(), t_f32[hq2:].contiguous()
    if tensor_name.endswith(".attention.linear_g.weight"):
        v = t_f32.view(num_mod, Hq, C)
        return v[:, :hq2, :].reshape(-1, C).contiguous(), v[:, hq2:, :].reshape(-1, C).contiguous()
    if tensor_name.endswith(".attention.linear_qkv.weight"):
        v = t_f32.view(num_mod, Hq + 2 * Hkv, D, C)
        r0 = torch.cat([v[:, :hq2], v[:, Hq : Hq + hkv2], v[:, Hq + Hkv : Hq + Hkv + hkv2]], dim=1).reshape(-1, C).contiguous()
        r1 = torch.cat([v[:, hq2:Hq], v[:, Hq + hkv2 : Hq + Hkv], v[:, Hq + Hkv + hkv2 :]], dim=1).reshape(-1, C).contiguous()
        return r0, r1
    if tensor_name.endswith(".attention.linear_proj.weight"):
        return t_f32[:, : hq2 * D].contiguous(), t_f32[:, hq2 * D :].contiguous()
    if tensor_name.endswith(".mlp.gate_up_proj.weight"):
        v = t_f32.view(num_mod, 2, F, C)
        return v[:, :, :f2, :].reshape(-1, C).contiguous(), v[:, :, f2:, :].reshape(-1, C).contiguous()
    if tensor_name.endswith(".mlp.down_proj.weight"):
        return t_f32[:, :f2].contiguous(), t_f32[:, f2:].contiguous()
    if tensor_name.endswith(".mlp.shared_gate_up_proj.weight"):
        v = t_f32.view(2, f_shr, C)
        return v[:, :fs2, :].reshape(-1, C).contiguous(), v[:, fs2:, :].reshape(-1, C).contiguous()
    if tensor_name.endswith(".mlp.shared_down_proj.weight"):
        return t_f32[:, :fs2].contiguous(), t_f32[:, fs2:].contiguous()
    if tensor_name.endswith(".mlp.modality_gate_up_proj.weight"):
        v = t_f32.view(3, 2, f_mod, C)
        return v[:, :, :fm2, :].reshape(-1, C).contiguous(), v[:, :, fm2:, :].reshape(-1, C).contiguous()
    if tensor_name.endswith(".mlp.modality_down_proj.weight"):
        return t_f32[:, :fm2].contiguous(), t_f32[:, fm2:].contiguous()
    if tensor_name.endswith(".mlp.split_linear.weight"):
        return t_f32[:mid2, :].contiguous(), t_f32[mid2:, :].contiguous()
    if tensor_name.endswith(".mlp.merge_linear.weight"):
        return t_f32[:, :mid2].contiguous(), t_f32[:, mid2:].contiguous()
    if tensor_name.endswith(".mlp.moe_mlp.router.weight"):
        return t_f32[:re2, :].contiguous(), t_f32[re2:, :].contiguous()
    if tensor_name.endswith(".mlp.moe_mlp.router.expert_bias"):
        return t_f32[:re2].contiguous(), t_f32[re2:].contiguous()
    return t_f32, t_f32


def pack_moe_layer_bundle(
    lib: ctypes.CDLL,
    out_path: Path,
    *,
    layer_index: int,
    num_heads: int,
    experts_per_head: int,
    w_gate_up_f32_or_iter: Any,
    w_down_f32_or_iter: Any,
    d_head: int,
    expert_interm: int,
    moe_dtype: int | None = None,
) -> dict[str, Any]:
    """Write a 4096-byte O_DIRECT aligned `MG2MOE21` expert bundle for one MoE layer."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_experts = num_heads * experts_per_head
    if moe_dtype is None:
        if d_head >= 256 and (d_head % 256) == 0 and expert_interm >= 256 and (expert_interm % 256) == 0:
            moe_dtype = MAGI2_DTYPE_IQ2_XS
        elif d_head >= 32 and (d_head % 32) == 0 and expert_interm >= 32 and (expert_interm % 32) == 0:
            moe_dtype = MAGI2_DTYPE_Q8_0
        else:
            moe_dtype = MAGI2_DTYPE_F32

    gu_row_bytes = int(lib.magi2_row_bytes(moe_dtype, d_head))
    dn_row_bytes = int(lib.magi2_row_bytes(moe_dtype, expert_interm))
    gate_up_bytes = (2 * expert_interm) * gu_row_bytes
    down_bytes = d_head * dn_row_bytes
    expert_stride = _align_up(gate_up_bytes + down_bytes, MAGI2_O_DIRECT_ALIGN)
    total_file_bytes = MAGI2_O_DIRECT_ALIGN + total_experts * expert_stride

    hdr_core = struct.pack(
        "<8s8I5Q",
        MAGI2_MOE_MAGIC,
        1,
        int(layer_index),
        int(moe_dtype),
        int(num_heads),
        int(experts_per_head),
        int(total_experts),
        int(d_head),
        int(expert_interm),
        int(gate_up_bytes),
        int(down_bytes),
        int(expert_stride),
        MAGI2_O_DIRECT_ALIGN,
        int(total_file_bytes),
    )
    hdr = hdr_core + b"\x00" * (MAGI2_O_DIRECT_ALIGN - len(hdr_core))
    assert len(hdr) == MAGI2_O_DIRECT_ALIGN

    pad_bytes = b"\x00" * (expert_stride - (gate_up_bytes + down_bytes))
    h = hashlib.sha256()
    with out_path.open("wb") as f:
        f.write(hdr)
        h.update(hdr)
        # Support either full 3D tensor [E, rows, cols] or chunked generator yielding (gu_e, dn_e)
        if isinstance(w_gate_up_f32_or_iter, torch.Tensor):
            for e in range(total_experts):
                gu_raw = quantize_tensor_2d(lib, w_gate_up_f32_or_iter[e], moe_dtype)
                dn_raw = quantize_tensor_2d(lib, w_down_f32_or_iter[e], moe_dtype)
                f.write(gu_raw)
                f.write(dn_raw)
                if pad_bytes:
                    f.write(pad_bytes)
                h.update(gu_raw)
                h.update(dn_raw)
                if pad_bytes:
                    h.update(pad_bytes)
        else:
            count = 0
            for gu_e, dn_e in zip(w_gate_up_f32_or_iter, w_down_f32_or_iter):
                gu_raw = quantize_tensor_2d(lib, gu_e, moe_dtype)
                dn_raw = quantize_tensor_2d(lib, dn_e, moe_dtype)
                f.write(gu_raw)
                f.write(dn_raw)
                if pad_bytes:
                    f.write(pad_bytes)
                h.update(gu_raw)
                h.update(dn_raw)
                if pad_bytes:
                    h.update(pad_bytes)
                count += 1
            if count != total_experts:
                raise RuntimeError(f"Expected {total_experts} experts in layer {layer_index}, packed {count}")

    return {
        "layer_index": layer_index,
        "path": str(out_path),
        "dtype": moe_dtype,
        "expert_stride_bytes": expert_stride,
        "gate_up_bytes": gate_up_bytes,
        "down_bytes": down_bytes,
        "bytes": total_file_bytes,
        "sha256": h.hexdigest(),
    }


def _iter_moe_experts_from_shard(
    shard_path: Path,
    layer_idx: int,
    total_experts: int,
    chunk_experts: int = 64,
    device: torch.device | None = None,
) -> tuple[Any, Any]:
    """Stream-dequantize W_gate_up and W_down experts in bounded memory chunks from BF16 or W4A8 shard."""
    gu_base = f"block.layers.{layer_idx}.mlp.moe_mlp.W_gate_up"
    dn_base = f"block.layers.{layer_idx}.mlp.moe_mlp.W_down"
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))

    def _gen(prefix: str):
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            if prefix in keys:
                sl = f.get_slice(prefix)
                for e0 in range(0, total_experts, chunk_experts):
                    e1 = min(total_experts, e0 + chunk_experts)
                    blk = sl[e0:e1].float()
                    for i in range(blk.shape[0]):
                        yield blk[i]
            elif f"{prefix}.weight" in keys:
                cq_raw = bytes(f.get_tensor(f"{prefix}.comfy_quant").numpy().tobytes()).decode("utf-8").strip("\x00")
                cq = json.loads(cq_raw)
                gs = int(cq.get("group_size", 16))
                rot = int(cq.get("convrot_groupsize", 256))
                cb = f.get_tensor(f"{prefix}.weight_codebook")
                q_sl = f.get_slice(f"{prefix}.weight")
                sr_sl = f.get_slice(f"{prefix}.weight_s_rel")
                sc_sl = f.get_slice(f"{prefix}.weight_s_channel")
                for e0 in range(0, total_experts, chunk_experts):
                    e1 = min(total_experts, e0 + chunk_experts)
                    deq = dequant_latentflow_w4a8(
                        q_sl[e0:e1],
                        sr_sl[e0:e1],
                        sc_sl[e0:e1],
                        cb,
                        group_size=gs,
                        convrot_groupsize=rot,
                        device=dev,
                    ).cpu()
                    for i in range(deq.shape[0]):
                        yield deq[i]
            else:
                raise KeyError(f"Missing {prefix} in {shard_path}")

    return _gen(gu_base), _gen(dn_base)


def pack_moe_qtip_layer_bundle(
    out_path: Path,
    *,
    layer_index: int,
    num_heads: int,
    experts_per_head: int,
    d_head: int,
    expert_interm: int,
    qtip_dir: Path,
    weight_map: dict[str, str],
    chunk_experts: int = 128,
) -> dict[str, Any]:
    """Zero-loss O_DIRECT packer for official QTIP TCQ 2-bit (L=10, S=64, V=2, R=2 + ConvRot-256) MoE experts."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_experts = num_heads * experts_per_head
    gu_pfx = f"block.layers.{layer_index}.mlp.moe_mlp.W_gate_up"
    dn_pfx = f"block.layers.{layer_index}.mlp.moe_mlp.W_down"

    gu_rows = 2 * expert_interm
    dn_rows = d_head
    gate_up_bytes = gu_rows * ((d_head // 4) + (d_head // 64) + 4)
    down_bytes = dn_rows * ((expert_interm // 4) + (expert_interm // 64) + 4)
    expert_stride = _align_up(gate_up_bytes + down_bytes, MAGI2_O_DIRECT_ALIGN)
    experts_base_offset = MAGI2_O_DIRECT_ALIGN + MAGI2_QTIP_LUTS_BYTES  # 20,480 B (5 x 4096 B)
    total_file_bytes = experts_base_offset + total_experts * expert_stride

    def _load_full(key: str) -> torch.Tensor:
        sh = qtip_dir / weight_map[key]
        with safe_open(str(sh), framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    gu_cb_raw = _load_full(f"{gu_pfx}.weight_codebook_qtip").to(torch.float32).contiguous().numpy().tobytes()
    dn_cb_raw = _load_full(f"{dn_pfx}.weight_codebook_qtip").to(torch.float32).contiguous().numpy().tobytes()
    if len(gu_cb_raw) != 8192 or len(dn_cb_raw) != 8192:
        raise ValueError(f"Expected 8192-byte [1024, 2] QTIP codebooks, got {len(gu_cb_raw)} / {len(dn_cb_raw)}")

    hdr_core = struct.pack(
        "<8s8I5Q",
        MAGI2_MOE_MAGIC,
        1,
        int(layer_index),
        MAGI2_DTYPE_QTIP_2BIT,
        int(num_heads),
        int(experts_per_head),
        int(total_experts),
        int(d_head),
        int(expert_interm),
        int(gate_up_bytes),
        int(down_bytes),
        int(expert_stride),
        int(experts_base_offset),
        int(total_file_bytes),
    )
    hdr = hdr_core + b"\x00" * (MAGI2_O_DIRECT_ALIGN - len(hdr_core))
    pad_bytes = b"\x00" * (expert_stride - (gate_up_bytes + down_bytes))

    gu_pk_sh = qtip_dir / weight_map[f"{gu_pfx}.weight"]
    gu_sr_sh = qtip_dir / weight_map[f"{gu_pfx}.weight_s_rel"]
    gu_sc_sh = qtip_dir / weight_map[f"{gu_pfx}.weight_s_channel"]
    dn_pk_sh = qtip_dir / weight_map[f"{dn_pfx}.weight"]
    dn_sr_sh = qtip_dir / weight_map[f"{dn_pfx}.weight_s_rel"]
    dn_sc_sh = qtip_dir / weight_map[f"{dn_pfx}.weight_s_channel"]

    # Cache open safe_open handles across the 1..2 shards touched by this layer
    unique_paths = sorted({gu_pk_sh, gu_sr_sh, gu_sc_sh, dn_pk_sh, dn_sr_sh, dn_sc_sh})
    handles = {p: safe_open(str(p), framework="pt", device="cpu") for p in unique_paths}
    h = hashlib.sha256()
    try:
        gu_pk_sl = handles[gu_pk_sh].get_slice(f"{gu_pfx}.weight")
        gu_sr_sl = handles[gu_sr_sh].get_slice(f"{gu_pfx}.weight_s_rel")
        gu_sc_sl = handles[gu_sc_sh].get_slice(f"{gu_pfx}.weight_s_channel")
        dn_pk_sl = handles[dn_pk_sh].get_slice(f"{dn_pfx}.weight")
        dn_sr_sl = handles[dn_sr_sh].get_slice(f"{dn_pfx}.weight_s_rel")
        dn_sc_sl = handles[dn_sc_sh].get_slice(f"{dn_pfx}.weight_s_channel")

        with out_path.open("wb") as out_f:
            for blk in (hdr, gu_cb_raw, dn_cb_raw):
                out_f.write(blk)
                h.update(blk)

            for e0 in range(0, total_experts, chunk_experts):
                e1 = min(total_experts, e0 + chunk_experts)
                g_pk = gu_pk_sl[e0:e1].view(torch.uint8).contiguous().numpy()
                g_sr = gu_sr_sl[e0:e1].view(torch.uint8).contiguous().numpy()
                g_sc = gu_sc_sl[e0:e1].to(torch.float32).contiguous().numpy()
                d_pk = dn_pk_sl[e0:e1].view(torch.uint8).contiguous().numpy()
                d_sr = dn_sr_sl[e0:e1].view(torch.uint8).contiguous().numpy()
                d_sc = dn_sc_sl[e0:e1].to(torch.float32).contiguous().numpy()

                for i in range(e1 - e0):
                    rec_bytes = b"".join(
                        (
                            g_pk[i].tobytes(),
                            g_sr[i].tobytes(),
                            g_sc[i].tobytes(),
                            d_pk[i].tobytes(),
                            d_sr[i].tobytes(),
                            d_sc[i].tobytes(),
                            pad_bytes,
                        )
                    )
                    if len(rec_bytes) != expert_stride:
                        raise RuntimeError(f"QTIP expert record size mismatch: {len(rec_bytes)} != {expert_stride}")
                    out_f.write(rec_bytes)
                    h.update(rec_bytes)
    finally:
        handles.clear()

    return {
        "layer_index": layer_index,
        "path": str(out_path),
        "dtype": MAGI2_DTYPE_QTIP_2BIT,
        "expert_stride_bytes": expert_stride,
        "gate_up_bytes": gate_up_bytes,
        "down_bytes": down_bytes,
        "experts_base_offset": experts_base_offset,
        "bytes": total_file_bytes,
        "sha256": h.hexdigest(),
    }


def pack_moe_w3a8_layer_bundle(
    out_path: Path,
    *,
    layer_index: int,
    num_heads: int,
    experts_per_head: int,
    d_head: int,
    expert_interm: int,
    w3a8_dir: Path,
    weight_map: dict[str, str],
    expert_offset: int = 0,
    chunk_experts: int = 128,
) -> dict[str, Any]:
    """Zero-loss O_DIRECT packer for AtomicChat/MAGI-2-W3A8 3-bit integer-grid (+ ConvRot-256) MoE experts."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_experts = num_heads * experts_per_head
    gu_pfx = f"block.layers.{layer_index}.mlp.moe_mlp.W_gate_up"
    dn_pfx = f"block.layers.{layer_index}.mlp.moe_mlp.W_down"

    gu_rows = 2 * expert_interm
    dn_rows = d_head
    gate_up_bytes = gu_rows * (((d_head * 3) // 8) + (d_head // 16) + 4)
    down_bytes = dn_rows * (((expert_interm * 3) // 8) + (expert_interm // 16) + 4)
    expert_stride = _align_up(gate_up_bytes + down_bytes, MAGI2_O_DIRECT_ALIGN)
    experts_base_offset = MAGI2_O_DIRECT_ALIGN + MAGI2_W3A8_CB_PAGE_BYTES  # 8,192 B (2 x 4096 B)
    total_file_bytes = experts_base_offset + total_experts * expert_stride

    def _load_full(key: str) -> torch.Tensor:
        sh = w3a8_dir / weight_map[key]
        with safe_open(str(sh), framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    gu_cb_raw = _load_full(f"{gu_pfx}.weight_codebook").to(torch.float32).contiguous().numpy().tobytes()
    dn_cb_raw = _load_full(f"{dn_pfx}.weight_codebook").to(torch.float32).contiguous().numpy().tobytes()
    if len(gu_cb_raw) != 32 or len(dn_cb_raw) != 32:
        raise ValueError(f"Expected 32-byte [8] W3A8 codebooks, got {len(gu_cb_raw)} / {len(dn_cb_raw)}")
    cb_page = gu_cb_raw + dn_cb_raw + b"\x00" * (MAGI2_W3A8_CB_PAGE_BYTES - 64)

    hdr_core = struct.pack(
        "<8s8I5Q",
        MAGI2_MOE_MAGIC,
        1,
        int(layer_index),
        MAGI2_DTYPE_W3A8,
        int(num_heads),
        int(experts_per_head),
        int(total_experts),
        int(d_head),
        int(expert_interm),
        int(gate_up_bytes),
        int(down_bytes),
        int(expert_stride),
        int(experts_base_offset),
        int(total_file_bytes),
    )
    hdr = hdr_core + b"\x00" * (MAGI2_O_DIRECT_ALIGN - len(hdr_core))
    pad_bytes = b"\x00" * (expert_stride - (gate_up_bytes + down_bytes))

    gu_pk_sh = w3a8_dir / weight_map[f"{gu_pfx}.weight"]
    gu_sr_sh = w3a8_dir / weight_map[f"{gu_pfx}.weight_s_rel"]
    gu_sc_sh = w3a8_dir / weight_map[f"{gu_pfx}.weight_s_channel"]
    dn_pk_sh = w3a8_dir / weight_map[f"{dn_pfx}.weight"]
    dn_sr_sh = w3a8_dir / weight_map[f"{dn_pfx}.weight_s_rel"]
    dn_sc_sh = w3a8_dir / weight_map[f"{dn_pfx}.weight_s_channel"]

    unique_paths = sorted({gu_pk_sh, gu_sr_sh, gu_sc_sh, dn_pk_sh, dn_sr_sh, dn_sc_sh})
    handles = {p: safe_open(str(p), framework="pt", device="cpu") for p in unique_paths}
    tmp_out = out_path.with_name(out_path.name + ".tmp")
    h = hashlib.sha256()
    try:
        gu_pk_sl = handles[gu_pk_sh].get_slice(f"{gu_pfx}.weight")
        gu_sr_sl = handles[gu_sr_sh].get_slice(f"{gu_pfx}.weight_s_rel")
        gu_sc_sl = handles[gu_sc_sh].get_slice(f"{gu_pfx}.weight_s_channel")
        dn_pk_sl = handles[dn_pk_sh].get_slice(f"{dn_pfx}.weight")
        dn_sr_sl = handles[dn_sr_sh].get_slice(f"{dn_pfx}.weight_s_rel")
        dn_sc_sl = handles[dn_sc_sh].get_slice(f"{dn_pfx}.weight_s_channel")

        with tmp_out.open("wb") as out_f:
            for blk in (hdr, cb_page):
                out_f.write(blk)
                h.update(blk)

            for rel_e0 in range(0, total_experts, chunk_experts):
                rel_e1 = min(total_experts, rel_e0 + chunk_experts)
                e0 = expert_offset + rel_e0
                e1 = expert_offset + rel_e1
                g_pk = gu_pk_sl[e0:e1].view(torch.uint8).contiguous().numpy()
                g_sr = gu_sr_sl[e0:e1].view(torch.uint8).contiguous().numpy()
                g_sc = gu_sc_sl[e0:e1].to(torch.float32).reshape(e1 - e0, gu_rows).contiguous().numpy()
                d_pk = dn_pk_sl[e0:e1].view(torch.uint8).contiguous().numpy()
                d_sr = dn_sr_sl[e0:e1].view(torch.uint8).contiguous().numpy()
                d_sc = dn_sc_sl[e0:e1].to(torch.float32).reshape(e1 - e0, dn_rows).contiguous().numpy()

                for i in range(e1 - e0):
                    rec_bytes = b"".join(
                        (
                            g_pk[i].tobytes(),
                            g_sr[i].tobytes(),
                            g_sc[i].tobytes(),
                            d_pk[i].tobytes(),
                            d_sr[i].tobytes(),
                            d_sc[i].tobytes(),
                            pad_bytes,
                        )
                    )
                    if len(rec_bytes) != expert_stride:
                        raise RuntimeError(f"W3A8 expert record size mismatch: {len(rec_bytes)} != {expert_stride}")
                    out_f.write(rec_bytes)
                    h.update(rec_bytes)
        tmp_out.replace(out_path)
    finally:
        handles.clear()
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)

    return {
        "layer_index": layer_index,
        "path": str(out_path),
        "dtype": MAGI2_DTYPE_W3A8,
        "expert_stride_bytes": expert_stride,
        "gate_up_bytes": gate_up_bytes,
        "down_bytes": down_bytes,
        "experts_base_offset": experts_base_offset,
        "bytes": total_file_bytes,
        "sha256": h.hexdigest(),
    }


def _load_non_moe_tensors_from_indexed_shards(
    sharded_dir: Path,
    weight_map: dict[str, str],
    device: torch.device,
):
    """Stream (canonical_tensor_name, cpu_f32_tensor) one tensor at a time (< 1.5 GB RAM, < 0.6 GB VRAM)."""
    quant_prefixes: set[str] = set()
    plain_keys: list[str] = []
    quant_Sfx = (
        ".weight_s_rel",
        ".weight_s_channel",
        ".weight_codebook",
        ".weight_codebook_qtip",
        ".comfy_quant",
    )
    for k in sorted(weight_map.keys()):
        if ".moe_mlp.W_" in k:
            continue
        if k.endswith(".comfy_quant"):
            quant_prefixes.add(k[: -len(".comfy_quant")])
        elif any(k.endswith(s) for s in quant_Sfx):
            continue
        else:
            plain_keys.append(k)

    for k in sorted(plain_keys):
        if k.endswith(".weight") and k[: -len(".weight")] in quant_prefixes:
            pfx = k[: -len(".weight")]
            def _get(subk: str) -> torch.Tensor:
                sp = sharded_dir / weight_map[subk]
                with safe_open(str(sp), framework="pt", device="cpu") as sf:
                    return sf.get_tensor(subk)
            cq_raw = bytes(_get(f"{pfx}.comfy_quant").view(torch.uint8).numpy().tobytes()).decode("utf-8").strip("\x00")
            cq = json.loads(cq_raw)
            t_f32 = dequant_latentflow_w4a8(
                _get(f"{pfx}.weight"),
                _get(f"{pfx}.weight_s_rel"),
                _get(f"{pfx}.weight_s_channel"),
                _get(f"{pfx}.weight_codebook"),
                group_size=int(cq.get("group_size", 16)),
                convrot_groupsize=int(cq.get("convrot_groupsize", 256)),
                device=device,
            ).cpu()
            yield (f"{pfx}.weight", t_f32)
        else:
            sp = sharded_dir / weight_map[k]
            with safe_open(str(sp), framework="pt", device="cpu") as sf:
                yield (k, sf.get_tensor(k).float())


def convert_downloaded_magi2(
    *,
    models_dir: Path,
    out_dir: Path,
    lora_path: Path | None = None,
    prefer_iq4: bool = True,
    trunk_dtype: str = "iq4_xs",
    moe_source: str = "auto",
    parallel_mode: str = "pp2",
    moe_dtype: int | None = None,
    layers_filter: set[int] | None = None,
    skip_trunk: bool = False,
    skip_moe: bool = False,
) -> dict[str, Any]:
    """Convert downloaded MAGI-2 directory (W3A8, QTIP 2-bit sharded, W4A8 sharded, or BF16) into Head & Tail PS5 bundles."""
    repo_root = ROOT
    out_dir = out_dir.resolve()
    if out_dir == repo_root or repo_root in out_dir.parents:
        raise ValueError(f"Output directory must be outside Git repository: {out_dir}")

    cfg = json.loads((models_dir / "dit/config.json").read_text(encoding="utf-8"))
    num_layers = int(cfg["num_layers"])
    head_end = (num_layers // 2) - 1
    mm_layers = set(cfg.get("mm_layers", [0, 1, num_layers - 2, num_layers - 1]))
    moe_cfg = cfg["moe_config"]
    moe_layers = set(moe_cfg["moe_layers"])

    if lora_path is None:
        cand_lora = models_dir / "loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors"
        if cand_lora.is_file():
            lora_path = cand_lora
    lora_map = load_dmd2_lora_map(lora_path)
    lib = compile_quantizer_lib()

    qtip_dir = models_dir / "dit/qtip_2bit_sharded"
    qtip_idx_path = qtip_dir / "model.safetensors.index.json"
    if not qtip_idx_path.is_file() and (models_dir / "dit/qtip_2bit.index.json").is_file():
        qtip_idx_path = models_dir / "dit/qtip_2bit.index.json"
    qtip_wmap: dict[str, str] = {}
    if qtip_idx_path.is_file():
        qtip_wmap = json.loads(qtip_idx_path.read_text(encoding="utf-8"))["weight_map"]

    w3a8_dir = models_dir / "dit/magi2_w3a8"
    w3a8_idx_path = w3a8_dir / "model.safetensors.index.json"
    w3a8_wmap: dict[str, str] = {}
    if w3a8_idx_path.is_file():
        w3a8_wmap = json.loads(w3a8_idx_path.read_text(encoding="utf-8"))["weight_map"]

    t0 = time.monotonic()
    head_trk_rec: dict[str, Any] | None = None
    tail_trk_rec: dict[str, Any] | None = None

    if not skip_trunk:
        non_moe_path = models_dir / "dit/magi2_lf_non_moe_bf16.safetensors"
        head_tensors: list[tuple[str, int, tuple[int, ...], bytes]] = []
        tail_tensors: list[tuple[str, int, tuple[int, ...], bytes]] = []
        dev = torch.device("cuda") if (torch is not None and torch.cuda.is_available()) else torch.device("cpu")

        def _non_moe_shards_ready(sdir: Path, wmap: dict[str, str]) -> bool:
            if not wmap:
                return False
            needed = {fn for k, fn in wmap.items() if ".moe_mlp.W_" not in k}
            return bool(needed) and all((sdir / fn).is_file() for fn in needed)

        if non_moe_path.is_file():
            with safe_open(str(non_moe_path), framework="pt", device="cpu") as f:
                raw_items = [(k, f.get_tensor(k).float()) for k in sorted(f.keys()) if ".moe_mlp.W_" not in k]
        elif _non_moe_shards_ready(qtip_dir, qtip_wmap):
            raw_items = _load_non_moe_tensors_from_indexed_shards(qtip_dir, qtip_wmap, dev)
        elif (models_dir / "dit/w4a8_sharded/model.safetensors.index.json").is_file():
            w4_dir = models_dir / "dit/w4a8_sharded"
            w4_wmap = json.loads((w4_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
            raw_items = _load_non_moe_tensors_from_indexed_shards(w4_dir, w4_wmap, dev)
        elif _non_moe_shards_ready(w3a8_dir, w3a8_wmap):
            raw_items = _load_non_moe_tensors_from_indexed_shards(w3a8_dir, w3a8_wmap, dev)
        else:
            raise FileNotFoundError(f"No complete non-MoE trunk shards found under {models_dir / 'dit'}")

        if parallel_mode == "tp2":
            for key, t_f32 in raw_items:
                if key.startswith("block.layers."):
                    l_idx = int(key.split(".")[2])
                    num_mod = 3 if (l_idx in mm_layers or ".modality_" in key) else 1
                elif key.startswith("pre_adapter.") or key.startswith("post_adapter."):
                    num_mod = 1
                else:
                    continue
                t_fused = fuse_lora_into_weight(key, t_f32, lora_map, num_modality=num_mod)
                s0, s1 = shard_trunk_tensor_tp2(key, t_fused, cfg, num_mod)
                for rank_t, target in ((s0, head_tensors), (s1, tail_tensors)):
                    shp = tuple(int(s) for s in rank_t.shape)
                    dt = choose_trunk_dtype(key, shp[-1], prefer_iq4=prefer_iq4, trunk_dtype=trunk_dtype)
                    raw = quantize_tensor_2d(lib, rank_t, dt)
                    target.append((key, dt, shp, raw))

            tp_cfg = make_tp2_local_cfg(cfg)
            head_trk_rec = pack_trunk_file(
                out_dir / "head/magi2-head.mg2trk",
                role=MAGI2_ROLE_TP0,
                cfg=tp_cfg,
                layer_start=0,
                layer_end_inc=num_layers - 1,
                tensors=head_tensors,
                dmd2_fused=bool(lora_map),
                tp_degree=2,
                tp_rank=0,
            )
            tail_trk_rec = pack_trunk_file(
                out_dir / "tail/magi2-tail.mg2trk",
                role=MAGI2_ROLE_TP1,
                cfg=tp_cfg,
                layer_start=0,
                layer_end_inc=num_layers - 1,
                tensors=tail_tensors,
                dmd2_fused=bool(lora_map),
                tp_degree=2,
                tp_rank=1,
            )
        else:
            for key, t_f32 in raw_items:
                if key.startswith("block.layers."):
                    l_idx = int(key.split(".")[2])
                    target = head_tensors if l_idx <= head_end else tail_tensors
                    num_mod = 3 if (l_idx in mm_layers or ".modality_" in key) else 1
                elif key.startswith("pre_adapter."):
                    target = head_tensors
                    num_mod = 1
                elif key.startswith("post_adapter."):
                    target = tail_tensors
                    num_mod = 1
                else:
                    continue

                orig_shape = tuple(int(s) for s in t_f32.shape)
                t_fused = fuse_lora_into_weight(key, t_f32, lora_map, num_modality=num_mod)
                cols = orig_shape[-1]
                dt = choose_trunk_dtype(key, cols, prefer_iq4=prefer_iq4, trunk_dtype=trunk_dtype)
                raw = quantize_tensor_2d(lib, t_fused, dt)
                target.append((key, dt, orig_shape, raw))

            head_trk_rec = pack_trunk_file(
                out_dir / "head/magi2-head.mg2trk",
                role=MAGI2_ROLE_HEAD,
                cfg=cfg,
                layer_start=0,
                layer_end_inc=head_end,
                tensors=head_tensors,
                dmd2_fused=bool(lora_map),
            )
            tail_trk_rec = pack_trunk_file(
                out_dir / "tail/magi2-tail.mg2trk",
                role=MAGI2_ROLE_TAIL,
                cfg=cfg,
                layer_start=head_end + 1,
                layer_end_inc=num_layers - 1,
                tensors=tail_tensors,
                dmd2_fused=bool(lora_map),
            )

    moe_receipts = []
    if not skip_moe:
        d_head = int((moe_cfg.get("split_merge_intermediate_size") or cfg["hidden_size"]) // moe_cfg["num_heads"])
        f_exp = int(moe_cfg["expert_intermediate_size"])
        n_heads = int(moe_cfg["num_heads"])
        n_exp = int(moe_cfg["num_experts"])

        for l_idx in sorted(moe_layers):
            if layers_filter is not None and l_idx not in layers_filter:
                continue
            if parallel_mode == "tp2":
                w3a8_needed_keys = [
                    f"block.layers.{l_idx}.mlp.moe_mlp.{mat}.{sfx}"
                    for mat in ("W_gate_up", "W_down")
                    for sfx in ("weight", "weight_s_rel", "weight_s_channel", "weight_codebook")
                ]
                w3a8_ready = bool(w3a8_wmap) and all(
                    k in w3a8_wmap and (w3a8_dir / w3a8_wmap[k]).is_file() for k in w3a8_needed_keys
                )
                if not w3a8_ready:
                    raise FileNotFoundError(f"Missing W3A8 MoE layer {l_idx} shards under {w3a8_dir} for TP=2")
                half_heads = n_heads // 2
                half_experts = half_heads * n_exp
                for role_sub, exp_off in (("head", 0), ("tail", half_experts)):
                    b_out = out_dir / role_sub / f"moe_layer_{l_idx:02d}.mg2moe"
                    print(f"[PACK-W3A8-TP2] Layer {l_idx:02d} (experts {exp_off}..{exp_off + half_experts - 1}) -> {role_sub}/{b_out.name}", flush=True)
                    rec = pack_moe_w3a8_layer_bundle(
                        b_out,
                        layer_index=l_idx,
                        num_heads=half_heads,
                        experts_per_head=n_exp,
                        d_head=d_head,
                        expert_interm=f_exp,
                        w3a8_dir=w3a8_dir,
                        weight_map=w3a8_wmap,
                        expert_offset=exp_off,
                    )
                    moe_receipts.append(rec)
                continue

            role_sub = "head" if l_idx <= head_end else "tail"
            bundle_out = out_dir / role_sub / f"moe_layer_{l_idx:02d}.mg2moe"

            if moe_source in ("auto", "w3a8"):
                w3a8_needed_keys = [
                    f"block.layers.{l_idx}.mlp.moe_mlp.{mat}.{sfx}"
                    for mat in ("W_gate_up", "W_down")
                    for sfx in ("weight", "weight_s_rel", "weight_s_channel", "weight_codebook")
                ]
                w3a8_ready = bool(w3a8_wmap) and all(
                    k in w3a8_wmap and (w3a8_dir / w3a8_wmap[k]).is_file() for k in w3a8_needed_keys
                )
                if w3a8_ready:
                    print(f"[PACK-W3A8] Layer {l_idx:02d} -> {role_sub}/{bundle_out.name}", flush=True)
                    rec = pack_moe_w3a8_layer_bundle(
                        bundle_out,
                        layer_index=l_idx,
                        num_heads=n_heads,
                        experts_per_head=n_exp,
                        d_head=d_head,
                        expert_interm=f_exp,
                        w3a8_dir=w3a8_dir,
                        weight_map=w3a8_wmap,
                    )
                    moe_receipts.append(rec)
                    continue
                if moe_source == "w3a8":
                    raise FileNotFoundError(
                        f"Missing W3A8 MoE layer {l_idx} shards under {w3a8_dir}"
                    )

            # Zero-loss QTIP TCQ 2-bit repacking whenever this layer's QTIP shards are downloaded
            if moe_source in ("auto", "qtip"):
                qtip_needed_keys = [
                    f"block.layers.{l_idx}.mlp.moe_mlp.{mat}.{sfx}"
                    for mat in ("W_gate_up", "W_down")
                    for sfx in ("weight", "weight_s_rel", "weight_s_channel", "weight_codebook_qtip")
                ]
                if qtip_wmap and all(
                    k in qtip_wmap and (qtip_dir / qtip_wmap[k]).is_file() for k in qtip_needed_keys
                ):
                    print(f"[PACK-QTIP] Layer {l_idx:02d} -> {role_sub}/{bundle_out.name}", flush=True)
                    rec = pack_moe_qtip_layer_bundle(
                        bundle_out,
                        layer_index=l_idx,
                        num_heads=n_heads,
                        experts_per_head=n_exp,
                        d_head=d_head,
                        expert_interm=f_exp,
                        qtip_dir=qtip_dir,
                        weight_map=qtip_wmap,
                    )
                    moe_receipts.append(rec)
                    continue
                if moe_source == "qtip":
                    raise FileNotFoundError(
                        f"Missing QTIP MoE layer {l_idx} shards under {qtip_dir}"
                    )

            shard_idx = l_idx + 2
            shard_name = f"model-{shard_idx:05d}-of-00041.safetensors"
            bf16_cand = models_dir / f"dit/bf16_sharded/{shard_name}"
            w4a8_cand = models_dir / f"dit/w4a8_sharded/{shard_name}"
            shard_path = bf16_cand if bf16_cand.is_file() else w4a8_cand
            if not shard_path.is_file():
                raise FileNotFoundError(
                    f"Missing MoE layer {l_idx} shards: checked W3A8 ({w3a8_dir}), QTIP ({qtip_dir}), {bf16_cand}, and {w4a8_cand}"
                )

            print(f"[PACK-IQ2] Layer {l_idx:02d} ({shard_path.name}) -> {role_sub}/{bundle_out.name}", flush=True)
            gu_iter, dn_iter = _iter_moe_experts_from_shard(shard_path, l_idx, n_heads * n_exp)
            rec = pack_moe_layer_bundle(
                lib,
                bundle_out,
                layer_index=l_idx,
                num_heads=n_heads,
                experts_per_head=n_exp,
                w_gate_up_f32_or_iter=gu_iter,
                w_down_f32_or_iter=dn_iter,
                d_head=d_head,
                expert_interm=f_exp,
                moe_dtype=moe_dtype,
            )
            moe_receipts.append(rec)

    receipt = {
        "schema": "ps5-magi2-model-conversion-receipt-v1",
        "title_id": "PPSA99196",
        "model_id": "sand-ai/MAGI-2",
        "dmd2_lora_fused": bool(lora_map),
        "dmd2_lora_name": lora_path.name if lora_path else None,
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "head_trunk": head_trk_rec,
        "tail_trunk": tail_trk_rec,
        "moe_bundles": moe_receipts,
    }
    if not skip_trunk and not skip_moe and layers_filter is None:
        (out_dir / "model-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, required=True, help="Downloaded MAGI-2 assets root")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory outside Git repo")
    parser.add_argument("--lora", type=Path, default=None, help="Optional DMD2 LoRA safetensors override")
    parser.add_argument(
        "--trunk-dtype",
        choices=("iq4_xs", "w4_int8", "w3a8"),
        default="iq4_xs",
        help="Non-MoE trunk linear quantization format (default: iq4_xs; use w4_int8 for v3 engine)",
    )
    parser.add_argument(
        "--moe-source",
        choices=("auto", "w3a8", "qtip", "iq2_xs"),
        default="auto",
        help="MoE bundle source selection (default: auto; use w3a8 for AtomicChat/MAGI-2-W3A8)",
    )
    parser.add_argument(
        "--parallel-mode",
        choices=("pp2", "tp2"),
        default="pp2",
        help="Dual-PS5 execution topology: pp2 (20+20L pipeline) or tp2 (40L full-parallel Tensor+Head split)",
    )
    parser.add_argument(
        "--layers",
        type=str,
        default=None,
        help="Optional comma-separated MoE layer subset (e.g. '2,3,20') for incremental conversion",
    )
    parser.add_argument("--skip-trunk", action="store_true", help="Convert only specified MoE layers")
    parser.add_argument("--skip-moe", action="store_true", help="Convert only Head & Tail trunks")
    args = parser.parse_args()

    lfilter = None
    if args.layers:
        lfilter = {int(x.strip()) for x in args.layers.split(",") if x.strip()}

    rec = convert_downloaded_magi2(
        models_dir=args.models_dir,
        out_dir=args.out_dir,
        lora_path=args.lora,
        trunk_dtype=args.trunk_dtype,
        moe_source=args.moe_source,
        parallel_mode=args.parallel_mode,
        layers_filter=lfilter,
        skip_trunk=args.skip_trunk,
        skip_moe=args.skip_moe,
    )
    print(
        json.dumps(
            {
                "schema": rec["schema"],
                "head_trunk_bytes": rec["head_trunk"]["bytes"] if rec["head_trunk"] else None,
                "tail_trunk_bytes": rec["tail_trunk"]["bytes"] if rec["tail_trunk"] else None,
                "moe_bundles": len(rec["moe_bundles"]),
                "elapsed_seconds": rec["elapsed_seconds"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
