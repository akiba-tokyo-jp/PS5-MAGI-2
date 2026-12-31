#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Stage isolated Head & Tail PS5 Title `PPSA99196` (`/app0` + `/data/magi2-runtime`) folders on the host.

Zero PS5 console network connections or deployments occur in this module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
PS5_FSELF_MAGICS = (bytes.fromhex("5414f5ee"), bytes.fromhex("4f153d1d"))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            blk = f.read(4 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if src.resolve() == dst.resolve():
            return
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def stage_node(
    *,
    role: str,
    stage_dir: Path,
    build_dir: Path,
    converted_dir: Path | None,
    peer_host: str,
    wire_quant: str = "q4_hybrid",
) -> dict:
    if role not in ("head", "tail"):
        raise ValueError(f"role must be 'head' or 'tail', got {role}")
    stage_dir = stage_dir.resolve()
    if stage_dir == ROOT or ROOT in stage_dir.parents:
        raise ValueError("Staging directory must remain outside Git repository")

    app0 = stage_dir / "PPSA99196"
    data_rt = stage_dir / "data/magi2-runtime"
    (app0 / "sce_sys").mkdir(parents=True, exist_ok=True)
    (app0 / "sce_module").mkdir(parents=True, exist_ok=True)
    (app0 / "magi2-runtime").mkdir(parents=True, exist_ok=True)
    data_rt.mkdir(parents=True, exist_ok=True)

    shutil.copy2(ROOT / "sce_sys/param.json", app0 / "sce_sys/param.json")
    shutil.copy2(ROOT / "config/app.json", app0 / "magi2-runtime/app.json")
    shutil.copy2(ROOT / "config/magi2_geometry.json", app0 / "magi2-runtime/magi2_geometry.json")
    (app0 / ".ps5-magi2-title").write_text("PPSA99196\n", encoding="utf-8")

    eboot_src = build_dir / "PPSA99196/eboot.bin"
    eboot_sha = None
    if eboot_src.is_file():
        magic = eboot_src.read_bytes()[:4]
        if magic not in PS5_FSELF_MAGICS:
            raise ValueError(f"Unexpected PS5 SELF/FSELF magic in {eboot_src}: {magic.hex()}")
        _link_or_copy(eboot_src, app0 / "eboot.bin")
        eboot_sha = _sha256_file(app0 / "eboot.bin")

    libc_src = build_dir / "PPSA99196/sce_module/libc.prx"
    if libc_src.is_file():
        _link_or_copy(libc_src, app0 / "sce_module/libc.prx")

    role_cfg = {
        "schema": "ps5-magi2-runtime-role-v1",
        "title_id": "PPSA99196",
        "role": role,
        "http_port": 8090,
        "rpc_port": 8091,
        "peer_host": peer_host if role == "head" else "",
        "peer_port": 8091,
        "wire_quant": wire_quant,
    }
    role_json = json.dumps(role_cfg, indent=2) + "\n"
    (app0 / "magi2-runtime/runtime-role.json").write_text(role_json, encoding="utf-8")
    (data_rt / "runtime-role.json").write_text(role_json, encoding="utf-8")

    staged_weights = []
    if converted_dir is not None:
        role_src = converted_dir / role
        if role_src.is_dir():
            for wf in sorted(role_src.iterdir()):
                if wf.suffix in (".mg2trk", ".mg2moe"):
                    _link_or_copy(wf, data_rt / wf.name)
                    staged_weights.append({"name": wf.name, "bytes": wf.stat().st_size})

    receipt = {
        "schema": "ps5-magi2-stage-receipt-v1",
        "title_id": "PPSA99196",
        "role": role,
        "eboot_staged": eboot_sha is not None,
        "eboot_sha256": eboot_sha,
        "staged_weight_files": staged_weights,
        "PS5_console_operations": 0,
    }
    (app0 / "magi2-runtime/stage-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-dir", type=Path, required=True, help="External staging root")
    parser.add_argument("--build-dir", type=Path, required=True, help="Build directory from build_magi2_ps5_server.py")
    parser.add_argument("--converted-dir", type=Path, default=None, help="Optional converted Head/Tail weights root")
    parser.add_argument("--tail-ip", type=str, default="127.0.0.1", help="Tail PS5 IP address for Head runtime-role.json")
    parser.add_argument("--wire-quant", choices=("q4_hybrid", "q8_0", "q4_0", "bf16", "f32"), default="q4_hybrid")
    args = parser.parse_args()

    head_rec = stage_node(
        role="head",
        stage_dir=args.stage_dir / "head_node",
        build_dir=args.build_dir,
        converted_dir=args.converted_dir,
        peer_host=args.tail_ip,
        wire_quant=args.wire_quant,
    )
    tail_rec = stage_node(
        role="tail",
        stage_dir=args.stage_dir / "tail_node",
        build_dir=args.build_dir,
        converted_dir=args.converted_dir,
        peer_host="",
        wire_quant=args.wire_quant,
    )
    print(json.dumps({"head": head_rec, "tail": tail_rec}, indent=2), flush=True)


if __name__ == "__main__":
    main()
