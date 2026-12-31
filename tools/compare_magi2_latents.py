#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reproducible Video & Audio Latent Parity Comparison CLI for PS5-MAGI-2.

Compares two `.latents.pt` checkpoints saved by `tools/magi2_client_pipeline.py`
(containing `v_lat` [48, T, H, W] and `a_lat` [A, 64]) in FP64 precision and
reports Cosine Similarity, RMSE, MAE, Max Absolute Error, and Signal-to-Error PSNR.

Important Interpretation Note:
  - Comparing two PS5 `.latents.pt` files (for example, v3 Full-Attention `q8_0`
    vs v6/v7 `Spark` + `q4_hybrid`) measures the approximation drift introduced by
    sparse attention and/or LAN wire compression *within the same quantized
    (`W4_INT8` Trunk + `W3A8` MoE) weight space*.
  - It does NOT measure weight-quantization error relative to the uncompressed
    `BF16` 482B (~964 GB) upstream `sand-ai/MAGI-2` checkpoint unless `--ref` points
    to a `.latents.pt` produced by an uncompressed `BF16` reference run with the
    exact same seed, prompt, resolution, duration, and Euler step schedule.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch


def _tensor_metrics(ref: torch.Tensor, cand: torch.Tensor) -> dict[str, float]:
    if tuple(ref.shape) != tuple(cand.shape):
        raise ValueError(f"Latent shape mismatch: ref={tuple(ref.shape)} vs cand={tuple(cand.shape)}")
    r = ref.detach().cpu().to(torch.float64).reshape(-1)
    c = cand.detach().cpu().to(torch.float64).reshape(-1)
    diff = c - r
    rn = float(torch.linalg.vector_norm(r).item())
    cn = float(torch.linalg.vector_norm(c).item())
    cos = float(torch.dot(r, c).item() / (rn * cn)) if (rn > 0.0 and cn > 0.0) else 0.0
    mse = float(torch.mean(diff * diff).item())
    rmse = math.sqrt(mse)
    mae = float(torch.mean(torch.abs(diff)).item())
    max_abs = float(torch.max(torch.abs(diff)).item()) if diff.numel() > 0 else 0.0
    peak = max(float(torch.max(torch.abs(r)).item()), 1e-12) if r.numel() > 0 else 1.0
    psnr_db = (20.0 * math.log10(peak / rmse)) if rmse > 0.0 else float("inf")
    return {
        "cosine": round(cos, 6),
        "rmse": round(rmse, 6),
        "mae": round(mae, 6),
        "max_abs": round(max_abs, 6),
        "psnr_db": round(psnr_db, 3) if math.isfinite(psnr_db) else float("inf"),
    }


def compare_latent_checkpoints(ref_path: Path, cand_path: Path) -> dict[str, Any]:
    ref_ckpt = torch.load(ref_path, map_location="cpu", weights_only=True)
    cand_ckpt = torch.load(cand_path, map_location="cpu", weights_only=True)
    if not isinstance(ref_ckpt, dict) or not isinstance(cand_ckpt, dict):
        raise ValueError("Expected dictionary `.latents.pt` checkpoints with 'v_lat' and 'a_lat'")
    if "v_lat" not in ref_ckpt or "a_lat" not in ref_ckpt:
        raise ValueError(f"Missing 'v_lat'/'a_lat' in reference checkpoint: {ref_path}")
    if "v_lat" not in cand_ckpt or "a_lat" not in cand_ckpt:
        raise ValueError(f"Missing 'v_lat'/'a_lat' in candidate checkpoint: {cand_path}")

    meta_mismatches: list[str] = []
    for key in ("seed", "width", "height", "seconds", "fps", "steps"):
        if key in ref_ckpt and key in cand_ckpt and ref_ckpt[key] != cand_ckpt[key]:
            meta_mismatches.append(f"{key}: ref={ref_ckpt[key]} vs cand={cand_ckpt[key]}")

    v_metrics = _tensor_metrics(ref_ckpt["v_lat"], cand_ckpt["v_lat"])
    a_metrics = _tensor_metrics(ref_ckpt["a_lat"], cand_ckpt["a_lat"])
    return {
        "ref_path": str(ref_path),
        "cand_path": str(cand_path),
        "video_shape": list(ref_ckpt["v_lat"].shape),
        "audio_shape": list(ref_ckpt["a_lat"].shape),
        "ref_denoise_seconds": ref_ckpt.get("ps5_denoise_seconds"),
        "cand_denoise_seconds": cand_ckpt.get("ps5_denoise_seconds"),
        "metadata_mismatches": meta_mismatches,
        "video": v_metrics,
        "audio": a_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", "--a", dest="ref", type=Path, required=True, help="Baseline `.latents.pt` checkpoint")
    parser.add_argument("--cand", "--b", dest="cand", type=Path, required=True, help="Candidate `.latents.pt` checkpoint")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = parser.parse_args()

    report = compare_latent_checkpoints(args.ref.resolve(), args.cand.resolve())
    if args.json:
        print(json.dumps(report, indent=2), flush=True)
        return

    print(f"Reference : {report['ref_path']} (denoise={report['ref_denoise_seconds']}s)")
    print(f"Candidate : {report['cand_path']} (denoise={report['cand_denoise_seconds']}s)")
    print(f"Shapes    : video={tuple(report['video_shape'])}, audio={tuple(report['audio_shape'])}")
    if report["metadata_mismatches"]:
        print(f"WARNING   : Metadata mismatch detected -> {', '.join(report['metadata_mismatches'])}")
    v = report["video"]
    a = report["audio"]
    print(
        f"Video     : cosine={v['cosine']:.6f}  rmse={v['rmse']:.6f}  mae={v['mae']:.6f}  "
        f"max_abs={v['max_abs']:.6f}  psnr={v['psnr_db']} dB"
    )
    print(
        f"Audio     : cosine={a['cosine']:.6f}  rmse={a['rmse']:.6f}  mae={a['mae']:.6f}  "
        f"max_abs={a['max_abs']:.6f}  psnr={a['psnr_db']} dB"
    )


if __name__ == "__main__":
    main()
