"""Build native NVIDIA TensorRT 10/11 engines for all 6 Robot Vision V3 fast-layer ONNX models.

Targets RTX 5090 (Blackwell SM120) with explicit dynamic-batch optimization profiles matching
Robot Vision V3's static micro-batcher buckets ([1, 4, 8, 16] and [1, 4, 8] for stereo).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path


def register_nvidia_dll_dirs() -> list[str]:
    """Add CUDA Toolkit & pip nvidia/tensorrt wheel bin dirs to Windows DLL search path."""
    added: list[str] = []
    candidates: list[Path] = []
    cuda_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
    if cuda_root.is_dir():
        for ver_dir in sorted(cuda_root.iterdir(), reverse=True):
            for sub in ("bin/x64", "bin"):
                p = ver_dir / sub
                if p.is_dir():
                    candidates.append(p)
    site = Path(sys.prefix) / "Lib" / "site-packages"
    for pattern in ("nvidia/*/bin", "nvidia/*/lib", "tensorrt_libs", "tensorrt_cu13_libs", "tensorrt_cu12_libs"):
        for p in site.glob(pattern):
            if p.is_dir():
                candidates.append(p)
    for p in candidates:
        s = str(p)
        if s not in added:
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(s)
            added.append(s)
    if added:
        os.environ["PATH"] = os.pathsep.join(added) + os.pathsep + os.environ.get("PATH", "")
    return added


@dataclass(frozen=True)
class EngineSpec:
    name: str
    onnx_file: str
    engine_file: str
    profiles: dict[str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]]
    workspace_gib: float = 2.0


DEFAULT_SPECS: list[EngineSpec] = [
    EngineSpec(
        name="rf_detr_small",
        onnx_file="rf_detr_small.onnx",
        engine_file="rf_detr_small_fp16.engine",
        profiles={},  # static [1, 3, 512, 512]
        workspace_gib=2.0,
    ),
    EngineSpec(
        name="rtmw_l_133",
        onnx_file="rtmw_l_133.onnx",
        engine_file="rtmw_l_133_fp16.engine",
        profiles={"input": ((1, 3, 384, 288), (4, 3, 384, 288), (16, 3, 384, 288))},
        workspace_gib=2.0,
    ),
    EngineSpec(
        name="scrfd_10g",
        onnx_file="scrfd_10g.onnx",
        engine_file="scrfd_10g_fp16.engine",
        profiles={"input.1": ((1, 3, 640, 640), (1, 3, 640, 640), (1, 3, 640, 640))},
        workspace_gib=1.0,
    ),
    EngineSpec(
        name="arcface_w600k_r50",
        onnx_file="arcface_w600k_r50.onnx",
        engine_file="arcface_w600k_r50_fp16.engine",
        profiles={"input.1": ((1, 3, 112, 112), (4, 3, 112, 112), (16, 3, 112, 112))},
        workspace_gib=1.5,
    ),
    EngineSpec(
        name="osnet_ain_x1_0",
        onnx_file="osnet_ain_x1_0.onnx",
        engine_file="osnet_ain_x1_0_fp16.engine",
        profiles={"crops": ((1, 3, 256, 128), (4, 3, 256, 128), (16, 3, 256, 128))},
        workspace_gib=1.0,
    ),
    EngineSpec(
        name="fast_foundation_stereo",
        onnx_file="fast_foundation_stereo.onnx",
        engine_file="fast_foundation_stereo_480x256_fp16.engine",
        profiles={
            "left_image": ((1, 3, 256, 480), (2, 3, 256, 480), (4, 3, 256, 480)),
            "right_image": ((1, 3, 256, 480), (2, 3, 256, 480), (4, 3, 256, 480)),
        },
        workspace_gib=4.0,
    ),
]


def build_one(spec: EngineSpec, model_dir: Path, *, force: bool = False) -> bool:
    import tensorrt as trt

    onnx_path = model_dir / spec.onnx_file
    eng_path = model_dir / spec.engine_file
    if not onnx_path.exists():
        print(f"[MISS] {spec.name}: missing {onnx_path}", flush=True)
        return False
    if eng_path.exists() and eng_path.stat().st_size > 100_000 and not force:
        print(f"[SKIP] {spec.name}: {eng_path.name} ({eng_path.stat().st_size / 1e6:.2f} MB) exists", flush=True)
        return True

    print(f"[BUILD] {spec.name}: {onnx_path.name} -> {eng_path.name} ...", flush=True)
    t0 = time.perf_counter()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net_flags = 0
    if hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH"):
        net_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(net_flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        print(f"[FAIL] {spec.name}: ONNX parse failed: {errs[:3]}", flush=True)
        return False

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(spec.workspace_gib * (1 << 30)))
    if hasattr(trt.BuilderFlag, "FP16"):
        config.set_flag(trt.BuilderFlag.FP16)
    if hasattr(trt.BuilderFlag, "TF32"):
        config.set_flag(trt.BuilderFlag.TF32)

    if spec.profiles:
        profile = builder.create_optimization_profile()
        for tensor_name, (mn, opt, mx) in spec.profiles.items():
            profile.set_shape(tensor_name, mn, opt, mx)
        config.add_optimization_profile(profile)

    plan = builder.build_serialized_network(network, config)
    if plan is None:
        print(f"[FAIL] {spec.name}: build_serialized_network returned None", flush=True)
        return False

    tmp = Path(str(eng_path) + ".tmp")
    tmp.write_bytes(bytes(plan))
    tmp.replace(eng_path)
    dt = time.perf_counter() - t0
    print(f"[OK] {spec.name}: built {eng_path.name} ({eng_path.stat().st_size / 1e6:.2f} MB) in {dt:.1f}s", flush=True)
    return True


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build TensorRT engines for Robot Vision V3 fast layer")
    p.add_argument("--model-dir", type=Path, default=Path(r"C:\models\fast_layer"))
    p.add_argument("--only", default="", help="Comma-separated subset of engine names to build")
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)

    register_nvidia_dll_dirs()
    import tensorrt as trt

    print(f"TensorRT {trt.__version__} | model_dir={args.model_dir}", flush=True)
    wanted = {x.strip() for x in args.only.split(",") if x.strip()}
    ok_all = True
    for spec in DEFAULT_SPECS:
        if wanted and spec.name not in wanted:
            continue
        ok = build_one(spec, args.model_dir, force=args.force)
        ok_all = ok_all and ok
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
