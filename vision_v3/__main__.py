"""CLI entrypoint for Robot Vision V3 (serve, make-cert, check-config, export-schema, bench)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from vision_v3.config import (
    LiveCalibrationStore,
    load_calibration_config,
    load_robot_registry,
    load_server_config,
)
from vision_v3.contracts.messages import export_json_schemas


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "replay":
        from benchmarks.replay_video import main as replay_main

        return replay_main(raw_argv[1:])

    parser = argparse.ArgumentParser(prog="robot-vision-v3", description="Robot Vision V3 Cloud Service")
    sub = parser.add_subparsers(dest="command", required=True)

    check_p = sub.add_parser("check-config", help="Validate server, calibration, and robot registry JSONs")
    check_p.add_argument("--server", default="config/server.json")
    check_p.add_argument("--calibration", default="config/calibration.json")
    check_p.add_argument("--robots", default="config/robots.example.json")

    token_p = sub.add_parser("camera-token", help="Print the LiveKit token for the board of one robot")
    token_p.add_argument("robot")
    token_p.add_argument("--robots", default="config/robots.example.json")
    token_p.add_argument("--days", type=int, default=365)

    cert_p = sub.add_parser("make-cert", help="Encrypt V3's port: make a certificate for this machine's public address")
    cert_p.add_argument("host", help="public IP address or domain by which the brain reaches V3")
    cert_p.add_argument("--dir", type=Path, default=Path("runtime_state/tls"))
    cert_p.add_argument("--port", type=int, default=8780)
    cert_p.add_argument("--days", type=int, default=3650)
    cert_p.add_argument("--renew", action="store_true", help="replace the certificate that is there")

    schema_p = sub.add_parser("export-schema", help="Export 3-end JSON Schemas for Embedded & Brain CI")
    schema_p.add_argument("--output", type=Path, default=None)

    serve_p = sub.add_parser("serve", help="Run the FastAPI cloud gateway")
    serve_p.add_argument("--server", default="config/server.json")
    serve_p.add_argument("--calibration", default="config/calibration.json")
    serve_p.add_argument("--robots", default="config/robots.example.json")

    bench_p = sub.add_parser("bench", help="Run offline multi-robot concurrency & 6-stage clock benchmark")
    bench_p.add_argument("--robots", type=int, default=16)
    bench_p.add_argument("--frames", type=int, default=12)

    replay_p = sub.add_parser(
        "replay",
        add_help=False,
        help="Replay a real RGB video through V3 and emit backtest report + MP4",
    )
    replay_p.add_argument("replay_args", nargs=argparse.REMAINDER, help="Arguments forwarded to benchmarks.replay_video")

    args = parser.parse_args(raw_argv)
    if args.command == "check-config":
        srv = load_server_config(args.server)
        cal = load_calibration_config(args.calibration)
        reg = load_robot_registry(args.robots)
        print(
            json.dumps(
                {
                    "ok": True,
                    "port": srv.service.port,
                    "max_concurrent_robots": srv.service.max_concurrent_robots,
                    "det_pose_buckets": srv.gpu_pool.det_pose.batch_buckets,
                    "stereo_backend": srv.gpu_pool.stereo_depth.backend,
                    "robots_configured": sorted(reg.robots.keys()),
                    "live_cameras": {rid: p.live_camera.room for rid, p in sorted(reg.robots.items()) if p.live_camera},
                    "send_gaze_target": cal.attention.send_gaze_target,
                    "attention_doa_cone_deg": cal.attention.doa_cone_deg,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "camera-token":
        from vision_v3.ingest.livekit_camera import camera_token

        try:
            print(camera_token(args.robot, load_robot_registry(args.robots), days=args.days))
        except RuntimeError as exc:
            parser.exit(1, f"{exc}\n")
        return 0

    if args.command == "make-cert":
        from vision_v3.gateway.tls import CERT, KEY, TLS_DIR_ENV, certificate_line, make_certificate, token_for

        if args.renew or not all((args.dir / name).is_file() for name in (CERT, KEY)):
            try:
                make_certificate(args.host, args.dir, days=args.days)
            except ImportError:
                parser.exit(1, f"needs one more package: {sys.executable} -m pip install cryptography\n")
        token = os.environ.get("VISION_V3_API_TOKEN", "").strip() or token_for(args.dir)
        print(
            f"""# V3, runtime_state/env.5090.bat (keep your token if you have one), then restart V3:
set "VISION_V3_API_TOKEN={token}"
set "{TLS_DIR_ENV}={args.dir}"

# Annie Harbor, .env, then restart it:
ANNIE_VISION_V3_URL=wss://{args.host}:{args.port}
ANNIE_VISION_V3_TOKEN={token}
ANNIE_VISION_V3_CERT={certificate_line(args.dir)}"""
        )
        return 0

    if args.command == "export-schema":
        text = json.dumps(export_json_schemas(), ensure_ascii=False, indent=2) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
        else:
            print(text)
        return 0

    if args.command == "bench":
        from benchmarks.bench_concurrency import run_benchmark

        report = asyncio.run(run_benchmark(num_robots=args.robots, frames_per_robot=args.frames))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    if args.command == "replay":
        from benchmarks.replay_video import main as replay_main

        return replay_main(list(args.replay_args))

    if args.command == "serve":
        import uvicorn

        from vision_v3.gateway.auth import resolve_expected_token
        from vision_v3.gateway.http_api import create_app
        from vision_v3.gateway.tls import tls_files
        from vision_v3.session.manager import SessionManager

        srv = load_server_config(args.server)
        tls = tls_files()
        if resolve_expected_token(srv.service.auth_token_env) is None and srv.service.host not in ("127.0.0.1", "::1"):
            print(
                f"[WARN] No {srv.service.auth_token_env or 'auth_token_env'}: whoever reaches port {srv.service.port} "
                "can use the cameras' descriptions and change the faces V3 knows",
                file=sys.stderr,
                flush=True,
            )
        cal = LiveCalibrationStore(load_calibration_config(args.calibration))
        reg = load_robot_registry(args.robots)
        mgr = SessionManager(srv, calibration_store=cal, robot_registry=reg)
        app = create_app(mgr)
        uvicorn.run(
            app,
            host=srv.service.host,
            port=srv.service.port,
            ws_max_size=16 * 1024 * 1024,
            ssl_certfile=tls[0] if tls else None,
            ssl_keyfile=tls[1] if tls else None,
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
