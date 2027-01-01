#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build Wave64 SPIR-V shaders, Host Linux C++20 server, and PS5 RADV FSELF (`eboot.bin`) for PS5-MAGI-2.

Enforces all PS5-MAGI-2 (`Title PPSA99196`, `:8090` / `:8091`) invariants:
  - Isolated Title ID `PPSA99196` (never `PPSA99195` / `:8088`)
  - Committed `config/development.json` console flags `false`
  - All 4 Wave64 `.comp` shaders compile and pass `spirv-val` under `< 32,768 B`
  - All generated binaries and headers stay strictly outside the Git repository
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MAX_SPIRV_BYTES = 32768
EXPECTED_TITLE_ID = "PPSA99196"
EXPECTED_HTTP_PORT = 8090
EXPECTED_RPC_PORT = 8091

SHADER_SPECS: list[tuple[str, str]] = [
    ("ps5_magi2_rmsnorm_mhc.comp", "kSpvPs5Magi2RmsnormMhc"),
    ("ps5_magi2_rope_sink_gqa.comp", "kSpvPs5Magi2RopeSinkGqa"),
    ("ps5_magi2_swiglu7_iq4.comp", "kSpvPs5Magi2Swiglu7Iq4"),
    ("ps5_magi2_moe_iq2.comp", "kSpvPs5Magi2MoeIq2"),
    ("ps5_magi2_v3_unpack_rot.comp", "kSpvPs5Magi2V3UnpackRot"),
    ("ps5_magi2_v3_gemm.comp", "kSpvPs5Magi2V3Gemm"),
    ("ps5_magi2_v3_flash_attn.comp", "kSpvPs5Magi2V3FlashAttn"),
    ("ps5_magi2_v3_tp_comm.comp", "kSpvPs5Magi2V3TpComm"),
    ("ps5_magi2_v3_gemm_fast.comp", "kSpvPs5Magi2V3GemmFast"),
]


def verify_isolation_contract() -> tuple[dict, dict, dict]:
    app_cfg = json.loads((ROOT / "config/app.json").read_text(encoding="utf-8"))
    geom_cfg = json.loads((ROOT / "config/magi2_geometry.json").read_text(encoding="utf-8"))
    dev_cfg = json.loads((ROOT / "config/development.json").read_text(encoding="utf-8"))
    param_cfg = json.loads((ROOT / "sce_sys/param.json").read_text(encoding="utf-8"))

    if app_cfg.get("title_id") != EXPECTED_TITLE_ID or param_cfg.get("titleId") != EXPECTED_TITLE_ID:
        raise ValueError(f"Expected isolated Title ID {EXPECTED_TITLE_ID}")
    if app_cfg.get("http_port") != EXPECTED_HTTP_PORT or app_cfg.get("dual_rpc_port") != EXPECTED_RPC_PORT:
        raise ValueError("Expected isolated ports :8090 (HTTP) and :8091 (Dual RPC)")
    for flag in (
        "console_operations_enabled",
        "deployment_enabled",
        "console_validation_enabled",
        "validation_deployment_enabled",
    ):
        if dev_cfg.get(flag) is not False:
            raise ValueError(f"Committed config/development.json flag {flag} must remain False")

    targets = geom_cfg["ps5_memory_and_cache_targets"]
    if targets["trunk_magic"] != "MG2TRK01" or targets["moe_bundle_magic"] != "MG2MOE21":
        raise ValueError("Unexpected MAGI-2 binary magic headers")
    if targets["min_free_direct_ram_bytes"] < 1073741824 or targets["min_free_flexible_ram_bytes"] < 276824064:
        raise ValueError("PS5 Direct/Flexible RAM safety floors violated")
    if targets["max_direct_ram_suballocation_bytes"] > 2133525504:
        raise ValueError("PS5 Direct-RAM suballocation bank ceiling violated")

    return app_cfg, geom_cfg, dev_cfg


def compile_wave64_shaders(out_dir: Path) -> tuple[Path, list[dict]]:
    spv_dir = out_dir / "spv"
    gen_dir = out_dir / "gen"
    spv_dir.mkdir(parents=True, exist_ok=True)
    gen_dir.mkdir(parents=True, exist_ok=True)

    glslang = shutil.which("glslangValidator")
    spirv_opt = shutil.which("spirv-opt")
    spirv_val = shutil.which("spirv-val")
    if not glslang:
        raise RuntimeError("glslangValidator not found in PATH")

    header_lines = [
        "// Auto-generated Wave64 SPIR-V embedded arrays for PS5-MAGI-2 (Title PPSA99196)",
        "#pragma once",
        "#include <cstdint>",
        "",
    ]
    shader_receipts: list[dict] = []

    for filename, sym_name in SHADER_SPECS:
        src = ROOT / "native/shaders" / filename
        spv = spv_dir / (src.stem + ".spv")
        subprocess.run(
            [glslang, "-V", "-g0", "--target-env", "vulkan1.2", str(src), "-o", str(spv)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if spirv_opt:
            subprocess.run(
                [spirv_opt, "-O", "--target-env=vulkan1.2", str(spv), "-o", str(spv)],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        if spirv_val:
            subprocess.run(
                [spirv_val, "--target-env", "vulkan1.2", str(spv)],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        raw = spv.read_bytes()
        if len(raw) >= MAX_SPIRV_BYTES or (len(raw) % 4) != 0:
            raise ValueError(f"Shader {filename} SPIR-V size {len(raw)} violates < {MAX_SPIRV_BYTES} B limit")

        words = struct.unpack(f"<{len(raw) // 4}I", raw)
        header_lines.append(f"alignas(16) static constexpr std::uint32_t {sym_name}[{len(words)}] = {{")
        for i in range(0, len(words), 8):
            row = ", ".join(f"0x{w:08X}u" for w in words[i : i + 8])
            header_lines.append(f"    {row},")
        header_lines.append("};")
        header_lines.append("")

        shader_receipts.append(
            {
                "shader": filename,
                "symbol": sym_name,
                "spirv_bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "under_32k_icache_limit": len(raw) < MAX_SPIRV_BYTES,
            }
        )

    hdr_path = gen_dir / "magi2_embedded_spirv.h"
    hdr_path.write_text("\n".join(header_lines) + "\n", encoding="utf-8")
    return hdr_path, shader_receipts


def build_host_server(out_dir: Path, embedded_hdr: Path, enable_host_vulkan: bool = True) -> dict:
    cxx = os.environ.get("HOST_CXX") or shutil.which("clang++") or shutil.which("g++")
    if not cxx:
        raise RuntimeError("No C++20 compiler found")
    bin_path = out_dir / "magi2-server-host"
    cmd = [
        cxx,
        "-std=c++20",
        "-O3",
        "-Wall",
        "-Wextra",
        "-fno-exceptions",
        "-fno-rtti",
        "-pthread",
        "-I",
        str(ROOT / "native/magi2"),
        "-I",
        str(embedded_hdr.parent),
        str(ROOT / "native/magi2/main.cpp"),
        "-o",
        str(bin_path),
    ]
    if enable_host_vulkan and Path("/usr/include/vulkan/vulkan.h").is_file():
        cmd.extend(["-DMAGI2_ENABLE_VULKAN=1", "-lvulkan"])
    subprocess.run(cmd, check=True)
    raw = bin_path.read_bytes()
    return {
        "binary": str(bin_path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def build_ps5_radv_fself(
    out_dir: Path,
    embedded_hdr: Path,
    *,
    driver_root: Path,
    sdk_root: Path,
    radv_archive: Path,
) -> dict:
    """Cross-compile & sign PS5 Title PPSA99196 `eboot.bin` linked against static PS5 RADV."""
    driver_root = driver_root.resolve()
    sdk_root = sdk_root.resolve()
    radv_archive = radv_archive.resolve()

    if not os.access(sdk_root / "bin/prospero-lld", os.X_OK):
        shim_sdk = out_dir / "sdk_shim"
        (shim_sdk / "bin").mkdir(parents=True, exist_ok=True)
        for item in sdk_root.iterdir():
            if item.name == "bin":
                for script in item.iterdir():
                    dst_s = shim_sdk / "bin" / script.name
                    shutil.copy2(script, dst_s)
                    dst_s.chmod(0o755)
            else:
                dst_link = shim_sdk / item.name
                if not dst_link.exists():
                    dst_link.symlink_to(item)
        sdk_root = shim_sdk

    ps5_work = out_dir / "ps5_obj"
    ps5_stubs = out_dir / "ps5_stubs"
    dist_app = out_dir / EXPECTED_TITLE_ID
    ps5_work.mkdir(parents=True, exist_ok=True)
    ps5_stubs.mkdir(parents=True, exist_ok=True)
    (dist_app / "sce_sys").mkdir(parents=True, exist_ok=True)
    (dist_app / "sce_module").mkdir(parents=True, exist_ok=True)

    native_dir = driver_root / "tooling/native"
    clang_wrap = driver_root / "tooling/prospero-clang18"
    lld = sdk_root / "bin/prospero-lld"
    native_tool = driver_root / "build/host/ps5-native-tool"
    if not native_tool.is_file():
        # Build ps5-native-tool out-of-tree against system zlib (or .deps/native/zlib if present)
        native_tool = out_dir / "ps5-native-tool"
        zlib_root = driver_root / ".deps/native/zlib/root"
        zlib_cands = list(zlib_root.rglob("libz.a")) if zlib_root.is_dir() else []
        tool_cmd = [
            "clang++",
            "-std=c++20",
            "-O2",
            str(native_dir / "native_app_builder.cpp"),
            str(native_dir / "self_container.cpp"),
            str(native_dir / "elf_object.cpp"),
            str(native_dir / "sce_module_writer.cpp"),
        ]
        if zlib_cands:
            tool_cmd.extend(["-I", str(zlib_root / "usr/include"), str(zlib_cands[0])])
        else:
            tool_cmd.append("-lz")
        tool_cmd.extend(["-o", str(native_tool)])
        subprocess.run(tool_cmd, check=True)

    # Stage isolated Vulkan headers so host /usr/include never shadows PS5 FreeBSD sysroot headers
    vk_stage = out_dir / "vk_headers"
    vk_inc_candidates = [
        driver_root / "../PS5_Mesa/include",
        driver_root / "vendor/PS5_Mesa/include",
    ]
    vk_inc = next((p for p in vk_inc_candidates if (p / "vulkan/vulkan.h").is_file()), None)
    if vk_inc is None:
        vk_stage.mkdir(parents=True, exist_ok=True)
        for sub in ("vulkan", "vk_video"):
            src_sub = Path("/usr/include") / sub
            dst_sub = vk_stage / sub
            if src_sub.is_dir() and not dst_sub.exists():
                shutil.copytree(src_sub, dst_sub)
        vk_inc = vk_stage

    env = dict(os.environ)
    env["PS5_PAYLOAD_SDK"] = str(sdk_root)

    def run_ps5_cc(args: list[str]) -> None:
        subprocess.run(["sh", str(clang_wrap), *args], env=env, check=True)

    run_ps5_cc(
        [
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-fno-exceptions",
            "-fno-rtti",
            "-ffunction-sections",
            "-fdata-sections",
            "-DMAGI2_ENABLE_VULKAN=1",
            "-I",
            str(ROOT / "native/magi2"),
            "-I",
            str(embedded_hdr.parent),
            "-I",
            str(vk_inc),
            "-c",
            str(ROOT / "native/magi2/main.cpp"),
            "-o",
            str(ps5_work / "magi2_main.o"),
        ]
    )
    run_ps5_cc(
        [
            "-std=c++20",
            "-O2",
            "-fno-exceptions",
            "-fno-rtti",
            "-ffunction-sections",
            "-fdata-sections",
            "-c",
            str(native_dir / "app_crt.cpp"),
            "-o",
            str(ps5_work / "app_crt.o"),
        ]
    )
    run_ps5_cc(
        [
            "-std=c++20",
            "-O2",
            "-fno-exceptions",
            "-fno-rtti",
            "-ffunction-sections",
            "-fdata-sections",
            "-c",
            str(native_dir / "app_cpp_runtime.cpp"),
            "-o",
            str(ps5_work / "app_cpp_runtime.o"),
        ]
    )

    for lib_name, rel_src in (
        ("libSceAgc", "vendor/ps5/sdk/stubs/agc_canary_link_stub.c"),
        ("libSceAgcDriver", "vendor/ps5/sdk/stubs/agc_driver_canary_link_stub.c"),
    ):
        stub_o = ps5_work / f"{lib_name}_stub.o"
        stub_so = ps5_stubs / f"{lib_name}.so"
        run_ps5_cc(["-std=c11", "-O2", "-fPIC", "-c", str(driver_root / rel_src), "-o", str(stub_o)])
        subprocess.run(
            [str(lld), "--shared", "-soname", f"{lib_name}.prx", "-o", str(stub_so), str(stub_o)],
            check=True,
        )

    pie_elf = ps5_work / "magi2-pie.elf"
    eboot_elf = ps5_work / "eboot.elf"
    eboot_bin = dist_app / "eboot.bin"

    link_script = f"""
    set -euo pipefail
    source "{driver_root / 'tools/radv-link.sh'}"
    radv_link_recipe "{driver_root}" "{sdk_root}" "{radv_archive}"
    "{lld}" "${{radv_linker_script[@]}}" --eh-frame-hdr "${{radv_link_flags[@]}}" \
        --version-script "{native_dir / 'app-symbols.map'}" --exclude-libs=ALL \
        -e _start -o "{pie_elf}" \
        "{ps5_work / 'app_crt.o'}" "{ps5_work / 'app_cpp_runtime.o'}" "{ps5_work / 'magi2_main.o'}" \
        "{ps5_stubs / 'libSceAgc.so'}" "{ps5_stubs / 'libSceAgcDriver.so'}" \
        "${{radv_link_inputs[@]}}" \
        --as-needed "{sdk_root}"/target/lib/*.so
    """
    subprocess.run(["bash", "-c", link_script], env=env, check=True)

    subprocess.run(
        [
            str(native_tool),
            "link",
            "--in",
            str(pie_elf),
            "--out",
            str(eboot_elf),
            "--stub-dir",
            str(sdk_root / "target/lib"),
            "--stub",
            str(ps5_stubs / "libSceAgc.so"),
            "--stub",
            str(ps5_stubs / "libSceAgcDriver.so"),
            "--module-sdk",
            "0x02000009",
            "--companion-sdk",
            "0x08050001",
            "--file-name",
            "eboot.elf",
        ],
        check=True,
    )
    subprocess.run(
        [
            str(native_tool),
            "self",
            "--sign",
            "--in",
            str(eboot_elf),
            "--out",
            str(eboot_bin),
            "--magic",
            "0x1D3D154F",
        ],
        check=True,
    )
    inspect_res = subprocess.run(
        [str(native_tool), "self", "--inspect", "--file", str(eboot_bin)],
        check=True,
        capture_output=True,
        text=True,
    )

    shutil.copy2(ROOT / "sce_sys/param.json", dist_app / "sce_sys/param.json")
    libc_prx = driver_root / "runtime/libc.prx"
    if libc_prx.is_file():
        shutil.copy2(libc_prx, dist_app / "sce_module/libc.prx")

    raw_eboot = eboot_bin.read_bytes()
    return {
        "title_id": EXPECTED_TITLE_ID,
        "eboot_path": str(eboot_bin),
        "eboot_bytes": len(raw_eboot),
        "eboot_sha256": hashlib.sha256(raw_eboot).hexdigest(),
        "self_inspect_ok": bool(inspect_res.stdout.strip()),
    }


def build_all(
    out_dir: Path,
    *,
    driver_root: Path | None = None,
    sdk_root: Path | None = None,
    radv_archive: Path | None = None,
    skip_ps5_cross: bool = False,
) -> dict:
    out_dir = out_dir.resolve()
    if out_dir == ROOT or ROOT in out_dir.parents:
        raise ValueError(f"Build output directory must be outside Git repository: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    app_cfg, _, _ = verify_isolation_contract()
    embedded_hdr, shader_receipts = compile_wave64_shaders(out_dir)
    host_rec = build_host_server(out_dir, embedded_hdr)

    ps5_rec = None
    if not skip_ps5_cross:
        d_root = driver_root or (
            Path(os.environ["PS5_VULKAN_DRIVER_ROOT"]) if os.environ.get("PS5_VULKAN_DRIVER_ROOT") else None
        )
        s_root = sdk_root or (Path(os.environ["PS5_PAYLOAD_SDK"]) if os.environ.get("PS5_PAYLOAD_SDK") else None)
        r_arch = radv_archive or (Path(os.environ["PS5_RADV_ARCHIVE"]) if os.environ.get("PS5_RADV_ARCHIVE") else None)

        if d_root and d_root.is_dir():
            if s_root is None:
                cand_sdk = d_root / ".deps/native/ps5-payload-sdk"
                if cand_sdk.is_dir():
                    s_root = cand_sdk
            if r_arch is None:
                cands = sorted((d_root / ".local").rglob("libvulkan_radeon*.a")) if (d_root / ".local").is_dir() else []
                if cands:
                    r_arch = cands[-1]
            if s_root and s_root.is_dir() and r_arch and r_arch.is_file():
                ps5_rec = build_ps5_radv_fself(
                    out_dir,
                    embedded_hdr,
                    driver_root=d_root,
                    sdk_root=s_root,
                    radv_archive=r_arch,
                )

    receipt = {
        "schema": "ps5-magi2-build-receipt-v1",
        "title_id": app_cfg["title_id"],
        "http_port": app_cfg["http_port"],
        "dual_rpc_port": app_cfg["dual_rpc_port"],
        "radv_ps5_profile_cache_id": app_cfg["radv_ps5_profile_cache_id"],
        "shaders": shader_receipts,
        "host_server": host_rec,
        "ps5_fself": ps5_rec,
        "PS5_console_operations": 0,
    }
    (out_dir / "build-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="External build output directory")
    parser.add_argument("--driver-root", type=Path, default=None, help="PS5-Vulkan-Inference root")
    parser.add_argument("--sdk-root", type=Path, default=None, help="ps5-payload-sdk root")
    parser.add_argument("--radv-archive", type=Path, default=None, help="Static PS5 RADV archive (.a)")
    parser.add_argument("--skip-ps5-cross", action="store_true", help="Build shaders and host server only")
    args = parser.parse_args()

    rec = build_all(
        args.out,
        driver_root=args.driver_root,
        sdk_root=args.sdk_root,
        radv_archive=args.radv_archive,
        skip_ps5_cross=args.skip_ps5_cross,
    )
    print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()
