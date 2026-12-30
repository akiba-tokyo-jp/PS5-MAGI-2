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

MAGI2_ROLE_STANDALONE = 0
MAGI2_ROLE_HEAD = 1
MAGI2_ROLE_TAIL = 2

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
    row_bytes = int(lib.magi2_row_bytes(dtype, cols))
    if row_bytes <= 0:
        raise ValueError(f"Unsupported quantization dtype={dtype} for cols={cols}")
    total_bytes = nrows * row_bytes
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
) -> torch.Tensor:
    """Bit-exact standalone PyTorch dequantizer for LatentFlow `asym_w4a8_int8` tensors."""
    dev = device or qdata.device
    orig_leading = qdata.shape[:-1]
    n_groups = int(s_rel.shape[-1])
    k_cols = n_groups * group_size

    q_u8 = qdata.to(device=dev).view(torch.uint8).reshape(-1, k_cols // 2)
    sr = s_rel.to(device=dev, dtype=torch.float32).reshape(-1, n_groups)
    sc = s_channel.to(device=dev, dtype=torch.float32).reshape(-1, 1)
    cb = codebook.to(device=dev, dtype=torch.float32).view(1, 1, 16)

    lo = (q_u8 & 0x0F).to(torch.int64)
    hi = ((q_u8 >> 4) & 0x0F).to(torch.int64)
    codes = torch.stack((lo, hi), dim=-1).reshape(-1, n_groups, group_size)

    levels = (cb * sr.unsqueeze(-1)).round().clamp_(-127.0, 127.0)
    rot = torch.gather(levels, -1, codes).reshape(-1, k_cols) * sc
    if convrot_groupsize:
        h = hadamard_convrot(convrot_groupsize, dev)
        # Upstream stores H in BF16 before inverse rotation
        h_bf16 = h.to(torch.bfloat16).float()
        rot = (rot.reshape(-1, k_cols // convrot_groupsize, convrot_groupsize) @ h_bf16).reshape(-1, k_cols)
    return rot.reshape(*orig_leading, k_cols)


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


def choose_trunk_dtype(tensor_name: str, cols: int, prefer_iq4: bool = True) -> int:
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
    if prefer_iq4 and cols >= 256 and (cols % 256) == 0:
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
        "<8s15If8IQQB7s",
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
        b"\x00" * 7,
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

    return {
        "path": str(out_path),
        "role": "head" if role == MAGI2_ROLE_HEAD else ("tail" if role == MAGI2_ROLE_TAIL else "standalone"),
        "bytes": total_file_bytes,
        "sha256": h.hexdigest(),
        "num_tensors": num_tensors,
        "num_banks": len(bank_sizes),
        "bank_bytes": bank_sizes,
    }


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


def convert_downloaded_magi2(
    *,
    models_dir: Path,
    out_dir: Path,
    lora_path: Path | None = None,
    prefer_iq4: bool = True,
    moe_dtype: int | None = None,
    layers_filter: set[int] | None = None,
) -> dict[str, Any]:
    """Convert downloaded MAGI-2 directory into Head & Tail PS5 bundles."""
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

    non_moe_path = models_dir / "dit/magi2_lf_non_moe_bf16.safetensors"
    if not non_moe_path.is_file():
        raise FileNotFoundError(f"Missing pristine BF16 non-MoE trunk: {non_moe_path}")

    head_tensors: list[tuple[str, int, tuple[int, ...], bytes]] = []
    tail_tensors: list[tuple[str, int, tuple[int, ...], bytes]] = []

    t0 = time.monotonic()
    with safe_open(str(non_moe_path), framework="pt", device="cpu") as f:
        for key in sorted(f.keys()):
            if key.startswith("block.layers."):
                l_idx = int(key.split(".")[2])
                if ".moe_mlp.W_" in key:
                    continue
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

            t_f32 = f.get_tensor(key).float()
            orig_shape = tuple(int(s) for s in t_f32.shape)
            t_fused = fuse_lora_into_weight(key, t_f32, lora_map, num_modality=num_mod)
            cols = orig_shape[-1]
            dt = choose_trunk_dtype(key, cols, prefer_iq4=prefer_iq4)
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
    d_head = int((moe_cfg.get("split_merge_intermediate_size") or cfg["hidden_size"]) // moe_cfg["num_heads"])
    f_exp = int(moe_cfg["expert_intermediate_size"])
    n_heads = int(moe_cfg["num_heads"])
    n_exp = int(moe_cfg["num_experts"])

    for l_idx in sorted(moe_layers):
        if layers_filter is not None and l_idx not in layers_filter:
            continue
        shard_idx = l_idx + 2  # layer 2 -> model-00004-of-00041.safetensors
        shard_name = f"model-{shard_idx:05d}-of-00041.safetensors"
        bf16_cand = models_dir / f"dit/bf16_sharded/{shard_name}"
        w4a8_cand = models_dir / f"dit/w4a8_sharded/{shard_name}"
        shard_path = bf16_cand if bf16_cand.is_file() else w4a8_cand
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing MoE layer {l_idx} shard: checked {bf16_cand} and {w4a8_cand}")

        role_sub = "head" if l_idx <= head_end else "tail"
        bundle_out = out_dir / role_sub / f"moe_layer_{l_idx:02d}.mg2moe"
        print(f"[PACK] Layer {l_idx:02d} ({shard_path.name}) -> {bundle_out.name}", flush=True)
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
    (out_dir / "model-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, required=True, help="Downloaded MAGI-2 assets root")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory outside Git repo")
    parser.add_argument("--lora", type=Path, default=None, help="Optional DMD2 LoRA safetensors override")
    parser.add_argument(
        "--layers",
        type=str,
        default=None,
        help="Optional comma-separated MoE layer subset (e.g. '2,3,20') for incremental conversion",
    )
    args = parser.parse_args()

    lfilter = None
    if args.layers:
        lfilter = {int(x.strip()) for x in args.layers.split(",") if x.strip()}

    rec = convert_downloaded_magi2(
        models_dir=args.models_dir,
        out_dir=args.out_dir,
        lora_path=args.lora,
        layers_filter=lfilter,
    )
    print(
        json.dumps(
            {
                "schema": rec["schema"],
                "head_trunk_bytes": rec["head_trunk"]["bytes"],
                "tail_trunk_bytes": rec["tail_trunk"]["bytes"],
                "moe_bundles": len(rec["moe_bundles"]),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
