#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""High-throughput resumable parallel HTTP Range downloader for MAGI-2 assets.

Downloads all required Phase 1 encoders/decoders, 6-step DMD2 distillation LoRA,
the pristine BF16 non-MoE 40-layer trunk (`magi2_lf_non_moe_bf16.safetensors`),
and the 36 sharded MoE layers (`w4a8_sharded/model-00004..00039-of-00041.safetensors`,
or full BF16 shards when `--moe-source bf16` is selected) outside the Git repo.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

USER_AGENT = "PS5-MAGI-2-Downloader/1.0"

TIER0_AND_1_ASSETS: list[tuple[str, str, str]] = [
    # (hf_repo, remote_path, local_rel_path)
    ("sand-ai/MAGI-2", "config.json", "dit/config.json"),
    ("sand-ai/MAGI-2", "model.safetensors.index.json", "dit/model.bf16.safetensors.index.json"),
    ("Alissonerdx/MAGI-2-ComfyUI", "audio_latent_stats.safetensors", "dit/audio_latent_stats.safetensors"),
    (
        "Alissonerdx/MAGI-2-ComfyUI",
        "loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors",
        "loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors",
    ),
    (
        "Alissonerdx/MAGI-2-ComfyUI",
        "w4a8_sharded/model.safetensors.index.json",
        "dit/w4a8_sharded/model.safetensors.index.json",
    ),
    # Qwen3.5-27B tokenizer & configs
    ("Qwen/Qwen3.5-27B", "config.json", "text_encoders/Qwen3.5-27B/config.json"),
    ("Qwen/Qwen3.5-27B", "generation_config.json", "text_encoders/Qwen3.5-27B/generation_config.json"),
    ("Qwen/Qwen3.5-27B", "tokenizer.json", "text_encoders/Qwen3.5-27B/tokenizer.json"),
    ("Qwen/Qwen3.5-27B", "tokenizer_config.json", "text_encoders/Qwen3.5-27B/tokenizer_config.json"),
    ("Qwen/Qwen3.5-27B", "vocab.json", "text_encoders/Qwen3.5-27B/vocab.json"),
    ("Qwen/Qwen3.5-27B", "merges.txt", "text_encoders/Qwen3.5-27B/merges.txt"),
    ("Qwen/Qwen3.5-27B", "chat_template.jinja", "text_encoders/Qwen3.5-27B/chat_template.jinja"),
    # Video decoder (MAGI-2-TurboVAED)
    ("sand-ai/MAGI-2-TurboVAED", "config.json", "vae/turbo_vae/config.json"),
    ("sand-ai/MAGI-2-TurboVAED", "model.safetensors", "vae/turbo_vae/model.safetensors"),
    # Audio decoder (EAR_VAE 44.1 kHz stereo)
    ("earlab/EAR_VAE", "config.json", "vae/ear_vae/config.json"),
    ("earlab/EAR_VAE", "config/model_config.json", "vae/ear_vae/config/model_config.json"),
    ("earlab/EAR_VAE", "config/ear_vae_v2.json", "vae/ear_vae/config/ear_vae_v2.json"),
    ("earlab/EAR_VAE", "model/autoencoders.py", "vae/ear_vae/model/autoencoders.py"),
    ("earlab/EAR_VAE", "model/ear_vae.py", "vae/ear_vae/model/ear_vae.py"),
    ("earlab/EAR_VAE", "model/transformer.py", "vae/ear_vae/model/transformer.py"),
    ("earlab/EAR_VAE", "pretrained_weight/ear_vae_44k.pyt", "vae/ear_vae/pretrained_weight/ear_vae_44k.pyt"),
    # Reference frame VAE (Wan 2.2)
    ("Wan-AI/Wan2.2-TI2V-5B", "Wan2.2_VAE.pth", "vae/Wan2.2_VAE.pth"),
    # Streaming W4A8 Qwen3.5-27B text encoder (< 1 GB RAM/VRAM)
    (
        "Alissonerdx/MAGI-2-ComfyUI",
        "qwen3.5_27b_w4a8_int.safetensors",
        "text_encoders/qwen3.5_27b_w4a8_int.safetensors",
    ),
]


def build_asset_plan(moe_source: str) -> list[tuple[str, str, str]]:
    plan = list(TIER0_AND_1_ASSETS)
    if moe_source == "qtip":
        # Recommended 137.3 GB 38-shard official QTIP TCQ 2-bit (includes all 40-layer non-MoE + 36-layer 2-bit MoE)
        plan.append(
            (
                "Alissonerdx/MAGI-2-ComfyUI",
                "qtip_2bit_sharded/model.safetensors.index.json",
                "dit/qtip_2bit_sharded/model.safetensors.index.json",
            )
        )
        for shard_idx in range(1, 39):
            name = f"model-{shard_idx:05d}-of-00038.safetensors"
            plan.append(("Alissonerdx/MAGI-2-ComfyUI", f"qtip_2bit_sharded/{name}", f"dit/qtip_2bit_sharded/{name}"))
        return plan

    # Tier 2: Pristine BF16 non-MoE trunk across all 40 layers (37.37 GB)
    plan.append(
        (
            "Alissonerdx/MAGI-2-ComfyUI",
            "lf_progressive/magi2_lf_non_moe_bf16.safetensors",
            "dit/magi2_lf_non_moe_bf16.safetensors",
        )
    )
    if moe_source == "w4a8":
        # Tier 3: Shards 00004..00039 correspond 1:1 to MoE Layers 2..37
        for shard_idx in range(4, 40):
            name = f"model-{shard_idx:05d}-of-00041.safetensors"
            plan.append(("Alissonerdx/MAGI-2-ComfyUI", f"w4a8_sharded/{name}", f"dit/w4a8_sharded/{name}"))
    elif moe_source == "bf16":
        for shard_idx in range(4, 40):
            name = f"model-{shard_idx:05d}-of-00041.safetensors"
            plan.append(("sand-ai/MAGI-2", name, f"dit/bf16_sharded/{name}"))
    elif moe_source == "none":
        pass
    else:
        raise ValueError(f"Unsupported moe_source: {moe_source}")
    return plan


def probe_remote_file(url: str, token: str | None) -> tuple[str, int, bool]:
    headers = {"User-Agent": USER_AGENT, "Range": "bytes=0-0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        final_url = resp.geturl()
        cr = resp.headers.get("Content-Range", "")
        accept_ranges = "bytes" in cr or resp.status == 206
        if "/" in cr:
            total = int(cr.rsplit("/", 1)[1])
        else:
            cl = resp.headers.get("Content-Length")
            total = int(cl) if cl is not None else -1
        return final_url, total, accept_ranges


def _download_chunk(
    url: str,
    fd: int,
    start: int,
    end_inclusive: int,
    token: str | None,
    retries: int = 6,
) -> int:
    expected = end_inclusive - start + 1
    written = 0
    for attempt in range(retries):
        cur_start = start + written
        if cur_start > end_inclusive:
            return expected
        headers = {"User-Agent": USER_AGENT, "Range": f"bytes={cur_start}-{end_inclusive}"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                while cur_start <= end_inclusive:
                    buf = resp.read(1 << 20)
                    if not buf:
                        break
                    os.pwrite(fd, buf, cur_start)
                    cur_start += len(buf)
                    written += len(buf)
            if written == expected:
                return written
        except Exception as exc:
            if attempt + 1 == retries:
                raise RuntimeError(f"Chunk {start}-{end_inclusive} failed after {retries} attempts: {exc}") from exc
            time.sleep(min(8.0, 0.75 * (2**attempt)))
    if written != expected:
        raise RuntimeError(f"Incomplete chunk {start}-{end_inclusive}: got {written}/{expected}")
    return written


def download_one(
    repo: str,
    remote_path: str,
    dest_path: Path,
    *,
    workers: int = 16,
    chunk_mb: int = 32,
    token: str | None = None,
) -> dict:
    url = f"https://huggingface.co/{repo}/resolve/main/{remote_path}"
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    done_marker = dest_path.with_name(dest_path.name + ".done.json")

    final_url, remote_bytes, accept_ranges = probe_remote_file(url, token)
    if dest_path.is_file() and remote_bytes >= 0 and dest_path.stat().st_size == remote_bytes and done_marker.is_file():
        print(f"[SKIP] {dest_path.name} ({remote_bytes / 1e6:.2f} MB already verified)", flush=True)
        return {"path": str(dest_path), "bytes": remote_bytes, "cached": True}

    t0 = time.monotonic()
    part_path = dest_path.with_name(dest_path.name + ".part")
    print(
        f"[GET ] {repo}/{remote_path} -> {dest_path} ({remote_bytes / 1e6:.2f} MB, workers={workers})",
        flush=True,
    )

    if not accept_ranges or remote_bytes <= (chunk_mb << 20) or workers <= 1:
        headers = {"User-Agent": USER_AGENT}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(url, headers=headers)
        got = 0
        with urllib.request.urlopen(req, timeout=120) as resp, part_path.open("wb") as out:
            while True:
                buf = resp.read(1 << 20)
                if not buf:
                    break
                out.write(buf)
                got += len(buf)
        if remote_bytes >= 0 and got != remote_bytes:
            raise RuntimeError(f"Size mismatch for {dest_path}: {got} != {remote_bytes}")
        actual_bytes = got
    else:
        chunk_bytes = chunk_mb << 20
        state_path = dest_path.with_name(dest_path.name + ".chunks.json")
        completed_chunks: set[int] = set()
        if part_path.is_file() and part_path.stat().st_size == remote_bytes and state_path.is_file():
            try:
                completed_chunks = set(json.loads(state_path.read_text(encoding="utf-8")).get("done", []))
            except Exception:
                completed_chunks = set()

        fd = os.open(str(part_path), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            os.ftruncate(fd, remote_bytes)
            ranges: list[tuple[int, int, int]] = []
            idx = 0
            for pos in range(0, remote_bytes, chunk_bytes):
                end_inc = min(remote_bytes - 1, pos + chunk_bytes - 1)
                if idx not in completed_chunks:
                    ranges.append((idx, pos, end_inc))
                idx += 1
            total_chunks = idx
            done_bytes = sum(
                min(remote_bytes, (i + 1) * chunk_bytes) - i * chunk_bytes for i in completed_chunks
            )
            last_log = time.monotonic()

            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {
                    pool.submit(_download_chunk, final_url, fd, s, e, token): (ci, e - s + 1)
                    for ci, s, e in ranges
                }
                for fut in as_completed(futs):
                    ci, sz = futs[fut]
                    fut.result()
                    completed_chunks.add(ci)
                    done_bytes += sz
                    now = time.monotonic()
                    if now - last_log >= 5.0 or len(completed_chunks) == total_chunks:
                        elapsed = max(0.001, now - t0)
                        mbps = (done_bytes / 1e6) / elapsed
                        pct = 100.0 * done_bytes / max(1, remote_bytes)
                        print(
                            f"  ... {dest_path.name}: {pct:5.1f}% ({done_bytes / 1e9:.2f}/{remote_bytes / 1e9:.2f} GB, ~{mbps:.1f} MB/s)",
                            flush=True,
                        )
                        state_path.write_text(
                            json.dumps({"done": sorted(completed_chunks)}) + "\n", encoding="utf-8"
                        )
                        last_log = now
            os.fsync(fd)
        finally:
            os.close(fd)
        if state_path.is_file():
            state_path.unlink()
        actual_bytes = part_path.stat().st_size
        if actual_bytes != remote_bytes:
            raise RuntimeError(f"Final size mismatch for {dest_path}: {actual_bytes} != {remote_bytes}")

    part_path.replace(dest_path)
    dt = max(0.001, time.monotonic() - t0)
    rec = {
        "repo": repo,
        "remote_path": remote_path,
        "bytes": actual_bytes,
        "seconds": round(dt, 3),
        "mb_per_sec": round((actual_bytes / 1e6) / dt, 2),
    }
    done_marker.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(
        f"[DONE] {dest_path.name} ({actual_bytes / 1e6:.2f} MB in {dt:.1f}s, {rec['mb_per_sec']:.1f} MB/s)",
        flush=True,
    )
    return rec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="External target directory for downloaded MAGI-2 models (outside the Git repository)",
    )
    parser.add_argument(
        "--moe-source",
        choices=("qtip", "w4a8", "bf16", "none"),
        default="qtip",
        help="MoE expert shard source: qtip (137.3 GB recommended QTIP TCQ 2-bit) | w4a8 (271.6 GB) | bf16 (954 GB) | none",
    )
    parser.add_argument("--workers", type=int, default=16, help="Parallel HTTP Range connections per file")
    parser.add_argument("--chunk-mb", type=int, default=32, help="Chunk size in MiB")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    out_dir = args.out_dir.resolve()
    if out_dir == repo_root or repo_root in out_dir.parents:
        raise SystemExit(f"Refusing to download large model weights inside Git repository: {out_dir}")

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    plan = build_asset_plan(args.moe_source)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for idx, (repo, rpath, lrel) in enumerate(plan, start=1):
        print(f"=== [{idx}/{len(plan)}] {repo}/{rpath} ===", flush=True)
        rec = download_one(
            repo,
            rpath,
            out_dir / lrel,
            workers=args.workers,
            chunk_mb=args.chunk_mb,
            token=token,
        )
        summary.append(rec)

    manifest = out_dir / "download-receipt.json"
    manifest.write_text(
        json.dumps({"moe_source": args.moe_source, "files": summary}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"ALL DOWNLOADS COMPLETE -> {manifest}", flush=True)


if __name__ == "__main__":
    main()
