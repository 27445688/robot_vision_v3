"""Build native NVIDIA TensorRT 10/11 engines for all 6 Robot Vision V3 fast-layer ONNX models.

Targets RTX 5090 (Blackwell SM120) with:
  1. Dynamic-batch optimization profiles across all 6 models (including RF-DETR & SCRFD).
  2. True FP16 weights & TensorCore execution on TensorRT 11+ via strongly-typed mixed-precision
     FP16 ONNX conversion (keeping I/O and numerically sensitive normalization/reduction ops FP32)
     while remaining compatible with TensorRT 10's BuilderFlag.FP16.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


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


# Numerically sensitive ops kept in FP32 during strongly-typed FP16 conversion so
# Transformer LayerNorm/Softmax/Deformable-Attention, SimCC, and Stereo correlation never overflow.
SAFE_FP32_OP_BLOCK_LIST: tuple[str, ...] = (
    "LayerNormalization",
    "InstanceNormalization",
    "GroupNormalization",
    "Softmax",
    "LogSoftmax",
    "ReduceMean",
    "ReduceSum",
    "ReduceL2",
    "Pow",
    "Sqrt",
    "Reciprocal",
    "Div",
    "Exp",
    "Erf",
    "Log",
    "Sigmoid",
    "GridSample",
    "ScatterND",
    "NonMaxSuppression",
    "TopK",
    "RoiAlign",
    "Resize",
    "Range",
    "CumSum",
    "ArgMax",
    "NonZero",
    "Where",
    "Floor",
    "Ceil",
    "Round",
)


@dataclass(frozen=True)
class EngineSpec:
    name: str
    onnx_candidates: tuple[str, ...]
    engine_file: str
    # Maps input tensor name (or "*" for first input) -> (min_shape, opt_shape, max_shape)
    profiles: dict[str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]]
    workspace_gib: float = 2.0
    extra_fp32_ops: tuple[str, ...] = ()
    allow_fp16: bool = True


DEFAULT_SPECS: list[EngineSpec] = [
    EngineSpec(
        name="rf_detr_small",
        onnx_candidates=("rf_detr_small_dyn.onnx", "rf_detr_small.onnx"),
        engine_file="rf_detr_small_fp16.engine",
        profiles={"*": ((1, 3, 512, 512), (4, 3, 512, 512), (16, 3, 512, 512))},
        workspace_gib=3.0,
    ),
    EngineSpec(
        name="rtmw_l_133",
        onnx_candidates=("rtmw_l_133.onnx",),
        engine_file="rtmw_l_133_fp16.engine",
        profiles={"input": ((1, 3, 384, 288), (4, 3, 384, 288), (16, 3, 384, 288))},
        workspace_gib=2.0,
    ),
    EngineSpec(
        name="scrfd_10g",
        onnx_candidates=("scrfd_10g_dyn.onnx", "scrfd_10g.onnx"),
        engine_file="scrfd_10g_fp16.engine",
        profiles={"input.1": ((1, 3, 640, 640), (4, 3, 640, 640), (16, 3, 640, 640))},
        workspace_gib=1.5,
    ),
    EngineSpec(
        name="arcface_w600k_r50",
        onnx_candidates=("arcface_w600k_r50.onnx",),
        engine_file="arcface_w600k_r50_fp16.engine",
        profiles={"input.1": ((1, 3, 112, 112), (4, 3, 112, 112), (16, 3, 112, 112))},
        workspace_gib=1.5,
    ),
    EngineSpec(
        name="osnet_ain_x1_0",
        onnx_candidates=("osnet_ain_x1_0.onnx",),
        engine_file="osnet_ain_x1_0_fp16.engine",
        profiles={"crops": ((1, 3, 256, 128), (4, 3, 256, 128), (16, 3, 256, 128))},
        workspace_gib=1.5,
    ),
    EngineSpec(
        name="fast_foundation_stereo",
        onnx_candidates=("fast_foundation_stereo_480x256_slim.onnx", "fast_foundation_stereo.onnx"),
        engine_file="fast_foundation_stereo_480x256_fp16.engine",
        profiles={
            "left_image": ((1, 3, 256, 480), (2, 3, 256, 480), (4, 3, 256, 480)),
            "right_image": ((1, 3, 256, 480), (2, 3, 256, 480), (4, 3, 256, 480)),
        },
        workspace_gib=4.0,
    ),
]


def ensure_scrfd_dynamic_onnx(model_dir: Path) -> Path | None:
    """Auto-generate dynamic-batch scrfd_10g_dyn.onnx from static scrfd_10g.onnx if absent."""
    dyn_path = model_dir / "scrfd_10g_dyn.onnx"
    src_path = model_dir / "scrfd_10g.onnx"
    if dyn_path.exists():
        return dyn_path
    if not src_path.exists():
        return None
    import onnx
    from onnx import numpy_helper

    m = onnx.load(str(src_path))
    inp = m.graph.input[0]
    inp.type.tensor_type.shape.dim[0].ClearField("dim_value")
    inp.type.tensor_type.shape.dim[0].dim_param = "batch"
    for n in m.graph.node:
        if n.op_type == "Transpose":
            for a in n.attribute:
                if a.name == "perm" and list(a.ints) == [2, 3, 0, 1]:
                    a.ints[:] = [0, 2, 3, 1]
    for init in m.graph.initializer:
        arr = numpy_helper.to_array(init)
        if arr.ndim == 1 and arr.tolist() in ([-1, 1], [-1, 4], [-1, 10]):
            init.CopyFrom(numpy_helper.from_array(np.array([0, -1, int(arr[1])], dtype=np.int64), name=init.name))
    for o in m.graph.output:
        last_dim = int(o.type.tensor_type.shape.dim[-1].dim_value)
        del o.type.tensor_type.shape.dim[:]
        o.type.tensor_type.shape.dim.add().dim_param = "batch"
        o.type.tensor_type.shape.dim.add().dim_param = "num_anchors"
        o.type.tensor_type.shape.dim.add().dim_value = last_dim
    del m.graph.value_info[:]
    onnx.save(m, str(dyn_path))
    print(f"[PREP] Generated dynamic-batch {dyn_path.name}", flush=True)
    return dyn_path


def _fix_mixed_dtype_edges(model: "onnx.ModelProto") -> "onnx.ModelProto":
    """Repair any mixed FP16/FP32 edges by inserting explicit FP16->FP32 Casts for TRT STRONGLY_TYPED."""
    import onnx
    from onnx import TensorProto, helper

    try:
        model = onnx.shape_inference.infer_shapes(model)
    except Exception:
        pass

    FLOAT = TensorProto.FLOAT
    FLOAT16 = TensorProto.FLOAT16
    BOOL = TensorProto.BOOL
    INT64 = TensorProto.INT64

    dtype_map: dict[str, int] = {}
    for vi in list(model.graph.input) + list(model.graph.value_info):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type:
            dtype_map[vi.name] = vi.type.tensor_type.elem_type
    for init in model.graph.initializer:
        dtype_map[init.name] = init.data_type
    declared_out_dtypes: dict[str, int] = {}
    for vo in model.graph.output:
        if vo.type.HasField("tensor_type") and vo.type.tensor_type.elem_type:
            declared_out_dtypes[vo.name] = vo.type.tensor_type.elem_type

    same_type_ops = {
        "Add", "Sub", "Mul", "Div", "Min", "Max", "Sum", "Mean", "Pow", "Mod",
        "Concat", "Equal", "Less", "Greater", "LessOrEqual", "GreaterOrEqual",
        "MatMul", "Gemm", "Conv", "ConvTranspose", "BatchNormalization", "GridSample",
        "Clip", "ScatterElements", "ScatterND", "LayerNormalization", "InstanceNormalization",
        "GroupNormalization", "Range", "Einsum", "Pad", "Scatter",
    }
    bool_out_ops = {"Equal", "Less", "Greater", "LessOrEqual", "GreaterOrEqual", "And", "Or", "Not", "IsNaN", "IsInf"}
    int64_out_ops = {"Shape", "Size", "ArgMax", "ArgMin", "NonZero"}

    new_nodes: list[onnx.NodeProto] = []
    existing_names: set[str] = {n.name for n in model.graph.node if n.name}
    for n in model.graph.node:
        existing_names.update(o for o in n.output if o)
    cast_cache: dict[tuple[str, int], str] = {}
    cast_counter = 0

    def ensure_cast(tensor_name: str, target_dtype: int) -> str:
        nonlocal cast_counter
        key = (tensor_name, target_dtype)
        if key in cast_cache:
            return cast_cache[key]
        while True:
            cast_counter += 1
            out_name = f"__st_cast_{cast_counter}_{tensor_name}"
            node_name = f"__st_cast_node_{cast_counter}"
            if out_name not in existing_names and node_name not in existing_names:
                existing_names.add(out_name)
                existing_names.add(node_name)
                break
        new_nodes.append(
            helper.make_node("Cast", inputs=[tensor_name], outputs=[out_name], to=target_dtype, name=node_name)
        )
        dtype_map[out_name] = target_dtype
        cast_cache[key] = out_name
        return out_name

    for node in model.graph.node:
        op = node.op_type
        if op == "Constant":
            for a in node.attribute:
                if a.name == "value":
                    dtype_map[node.output[0]] = a.t.data_type
            new_nodes.append(node)
            continue
        if op == "Cast":
            to_dt = next((a.i for a in node.attribute if a.name == "to"), FLOAT)
            dtype_map[node.output[0]] = to_dt
            new_nodes.append(node)
            continue

        # Determine which inputs must share float dtype
        check_indices: list[int] = []
        if op == "Where":
            check_indices = [1, 2]
        elif op in same_type_ops:
            check_indices = [i for i, inp in enumerate(node.input) if inp]

        if check_indices:
            in_dts = [dtype_map.get(node.input[i]) for i in check_indices]
            float_dts = {dt for dt in in_dts if dt in (FLOAT, FLOAT16)}
            if len(float_dts) > 1:
                # For heavy weighted ops with FP16 weights, cast activations to FP16 to keep TensorCore speed;
                # for elementwise/norm/sampling ops, promote FP16 inputs to FP32 to avoid precision loss.
                prefer_fp16 = op in ("Conv", "ConvTranspose", "Gemm", "MatMul") and len(node.input) >= 2 and dtype_map.get(node.input[1]) == FLOAT16
                target_dt = FLOAT16 if prefer_fp16 else FLOAT
                for i in check_indices:
                    inp = node.input[i]
                    if dtype_map.get(inp) in (FLOAT, FLOAT16) and dtype_map.get(inp) != target_dt:
                        node.input[i] = ensure_cast(inp, target_dt)
                out_float_dt = target_dt
            elif len(float_dts) == 1:
                out_float_dt = next(iter(float_dts))
            else:
                out_float_dt = None
        else:
            in_float_dts = [dtype_map.get(inp) for inp in node.input if inp and dtype_map.get(inp) in (FLOAT, FLOAT16)]
            out_float_dt = in_float_dts[0] if in_float_dts else None

        new_nodes.append(node)

        # Propagate output dtypes deterministically
        if op in bool_out_ops:
            for o in node.output:
                if o:
                    dtype_map[o] = BOOL
        elif op in int64_out_ops:
            for o in node.output:
                if o:
                    dtype_map[o] = INT64
        elif op == "ConstantOfShape":
            dt = FLOAT
            for a in node.attribute:
                if a.name == "value":
                    dt = a.t.data_type
            for o in node.output:
                if o:
                    dtype_map[o] = dt
        elif op == "TopK":
            if node.output and node.output[0] and out_float_dt is not None:
                dtype_map[node.output[0]] = out_float_dt
            if len(node.output) > 1 and node.output[1]:
                dtype_map[node.output[1]] = INT64
        elif out_float_dt is not None:
            for o in node.output:
                if o:
                    dtype_map[o] = out_float_dt

    # Ensure graph outputs match declared keep_io_types dtypes
    for vo in model.graph.output:
        want = declared_out_dtypes.get(vo.name)
        have = dtype_map.get(vo.name)
        if want in (FLOAT, FLOAT16) and have in (FLOAT, FLOAT16) and want != have:
            # Rename producer output and append final Cast to vo.name
            tmp_name = f"__st_pre_out_{vo.name}"
            for n in reversed(new_nodes):
                for idx, o in enumerate(n.output):
                    if o == vo.name:
                        n.output[idx] = tmp_name
                        break
            cast_counter += 1
            new_nodes.append(
                helper.make_node("Cast", inputs=[tmp_name], outputs=[vo.name], to=want, name=f"__st_out_cast_{cast_counter}")
            )

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    del model.graph.value_info[:]
    if cast_counter:
        print(f"[FP16] Repaired {cast_counter} mixed FP16/FP32 edges for STRONGLY_TYPED", flush=True)
    return model


def convert_onnx_to_strongly_typed_fp16(
    src_onnx: Path,
    dst_onnx: Path,
    *,
    extra_fp32_ops: tuple[str, ...] = (),
    force: bool = False,
) -> Path:
    """Convert an FP32 ONNX graph to safe mixed-precision FP16 (FP32 I/O + safe op block list)."""
    if dst_onnx.exists() and dst_onnx.stat().st_size > 100_000 and not force:
        return dst_onnx
    import onnx
    from onnxconverter_common import float16

    t0 = time.perf_counter()
    model = onnx.load(str(src_onnx))
    block_list = sorted(set(float16.DEFAULT_OP_BLOCK_LIST) | set(SAFE_FP32_OP_BLOCK_LIST) | set(extra_fp32_ops))
    fp16_model = float16.convert_float_to_float16(
        model,
        keep_io_types=True,
        op_block_list=block_list,
        disable_shape_infer=True,
    )
    fp16_model = _fix_mixed_dtype_edges(fp16_model)
    tmp = Path(str(dst_onnx) + ".tmp")
    onnx.save(fp16_model, str(tmp))
    tmp.replace(dst_onnx)
    print(
        f"[FP16] Converted {src_onnx.name} -> {dst_onnx.name} ({dst_onnx.stat().st_size / 1e6:.2f} MB) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return dst_onnx


def _resolve_onnx(spec: EngineSpec, model_dir: Path) -> Path | None:
    if spec.name == "scrfd_10g":
        ensure_scrfd_dynamic_onnx(model_dir)
    for cand in spec.onnx_candidates:
        p = model_dir / cand
        if p.exists():
            return p
    return None


def build_one(
    spec: EngineSpec,
    model_dir: Path,
    *,
    precision: str = "fp16",
    force: bool = False,
) -> bool:
    import tensorrt as trt

    src_onnx = _resolve_onnx(spec, model_dir)
    eng_path = model_dir / spec.engine_file
    if src_onnx is None:
        print(f"[MISS] {spec.name}: missing any of {spec.onnx_candidates} in {model_dir}", flush=True)
        return False
    if eng_path.exists() and eng_path.stat().st_size > 100_000 and not force:
        print(f"[SKIP] {spec.name}: {eng_path.name} ({eng_path.stat().st_size / 1e6:.2f} MB) exists", flush=True)
        return True

    use_strongly_typed_fp16 = (
        precision == "fp16"
        and spec.allow_fp16
        and not hasattr(trt.BuilderFlag, "FP16")
        and hasattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED")
    )
    parse_onnx = src_onnx
    if use_strongly_typed_fp16:
        fp16_dir = model_dir / "_fp16_onnx"
        fp16_dir.mkdir(parents=True, exist_ok=True)
        parse_onnx = convert_onnx_to_strongly_typed_fp16(
            src_onnx,
            fp16_dir / f"{src_onnx.stem}_st_fp16.onnx",
            extra_fp32_ops=spec.extra_fp32_ops,
            force=force,
        )

    mode_tag = "STRONGLY_TYPED-FP16" if use_strongly_typed_fp16 else precision.upper()
    print(f"[BUILD] {spec.name} ({mode_tag}): {parse_onnx.name} -> {eng_path.name} ...", flush=True)
    t0 = time.perf_counter()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net_flags = 0
    if use_strongly_typed_fp16:
        net_flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    elif hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH"):
        net_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(net_flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(parse_onnx)):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        print(f"[FAIL] {spec.name}: ONNX parse failed: {errs[:4]}", flush=True)
        return False

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(spec.workspace_gib * (1 << 30)))
    if not use_strongly_typed_fp16:
        if precision == "fp16" and spec.allow_fp16 and hasattr(trt.BuilderFlag, "FP16"):
            config.set_flag(trt.BuilderFlag.FP16)
        if hasattr(trt.BuilderFlag, "TF32"):
            config.set_flag(trt.BuilderFlag.TF32)

    # Set dynamic-batch optimization profiles only when network input actually has dynamic dims (-1)
    has_dynamic_input = any(
        any(d < 0 for d in network.get_input(i).shape) for i in range(network.num_inputs)
    )
    if has_dynamic_input and spec.profiles:
        profile = builder.create_optimization_profile()
        for i in range(network.num_inputs):
            inp_tensor = network.get_input(i)
            tname = inp_tensor.name
            prof = spec.profiles.get(tname) or (spec.profiles.get("*") if i == 0 else None)
            if prof is not None:
                mn, opt, mx = prof
                profile.set_shape(tname, mn, opt, mx)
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
    p.add_argument(
        "--model-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "models",
        help="Project-local fast-layer models directory (default: <repo>/models)",
    )
    p.add_argument("--only", default="", help="Comma-separated subset of engine names to build")
    p.add_argument("--precision", choices=("fp16", "tf32"), default="fp16")
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)

    register_nvidia_dll_dirs()
    import tensorrt as trt

    print(f"TensorRT {trt.__version__} | precision={args.precision} | model_dir={args.model_dir}", flush=True)
    wanted = {x.strip() for x in args.only.split(",") if x.strip()}
    ok_all = True
    for spec in DEFAULT_SPECS:
        if wanted and spec.name not in wanted:
            continue
        ok = build_one(spec, args.model_dir, precision=args.precision, force=args.force)
        ok_all = ok_all and ok
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
