"""Universal CLI entrypoint (`colab-video-studio`) for open-source video models on Google Colab."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from typing import Any, Dict, List, Optional

from . import __version__
from .client import ColabVideoClient, ColabVideoError
from .config import load_config
from .jobs import cancel_job, get_job_status
from .models import VALID_VIDEO_MODELS


def _print_json(payload: Dict[str, Any], *, compact: bool = False) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=None if compact else 2))


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="colab-video-studio",
        description="Universal CLI for open-source video generation on Google Colab (Wan 2.2/2.1, LTX-2.5, HunyuanVideo, CogVideoX 1.5, custom Diffusers).",
    )
    p.add_argument("--version", action="version", version=f"colab-video-studio {__version__}")
    p.add_argument("--config", default=None)
    p.add_argument("--compact", action="store_true")

    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("models", help="List all supported open-source video models.")
    sub.add_parser("doctor", help="Check colab CLI, auth, quota, and HF_TOKEN.")
    sub.add_parser("login", help="Run interactive Google Colab OAuth login.")
    sub.add_parser("sessions", help="List active Colab sessions.")

    ps = sub.add_parser("status", help="Show session status and Compute Units balance.")
    ps.add_argument("-s", "--session", default=None)
    ps.add_argument("--probe", action="store_true")
    ps.add_argument("--no-usage", action="store_true")

    pst = sub.add_parser("start", help="Start or reuse a persistent Colab GPU session.")
    pst.add_argument("-s", "--session", default=None)
    pst.add_argument("--gpu", default=None)
    pst.add_argument("--tpu", default=None)
    pst.add_argument("--high-mem", action="store_true", default=None)
    pst.add_argument("--model", default=None, choices=list(VALID_VIDEO_MODELS))
    pst.add_argument("--model-id", default=None)
    pst.add_argument("--model-dir", default=None)
    pst.add_argument("--offload-mode", default=None, choices=["auto", "none", "model_cpu", "sequential_cpu", "disk"])
    pst.add_argument("--quantization", default=None, choices=["auto", "none", "fp8-cast", "fp8-scaled-mm", "bnb-4bit", "bnb-8bit"])
    pst.add_argument("--dtype", default=None, choices=["auto", "bfloat16", "float16"])
    pst.add_argument("--video-vae", default=None, choices=["auto", "conv", "diffusion"])
    pst.add_argument("--warmup", action="store_true")
    pst.add_argument("--recreate", action="store_true")

    pg = sub.add_parser("generate", aliases=["gen"], help="Generate video on Colab and download locally.")
    pg.add_argument("-p", "--prompt", required=True)
    pg.add_argument("-m", "--model", default=None, choices=list(VALID_VIDEO_MODELS))
    pg.add_argument("--model-id", default=None)
    pg.add_argument("--model-dir", default=None)
    pg.add_argument("--negative-prompt", default=None)
    pg.add_argument("-r", "--ref-image", default=None)
    pg.add_argument("--last-image", default=None)
    pg.add_argument("--image-strength", type=float, default=None)
    pg.add_argument("--enhance-prompt", action="store_true", default=None)
    pg.add_argument("--aspect-ratio", default=None, choices=["16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3"])
    pg.add_argument("--width", type=int, default=None)
    pg.add_argument("--height", type=int, default=None)
    pg.add_argument("--duration", type=float, default=None)
    pg.add_argument("--num-frames", type=int, default=None)
    pg.add_argument("--fps", type=int, default=None)
    pg.add_argument("--steps", type=int, default=None)
    pg.add_argument("--guidance-scale", type=float, default=None)
    pg.add_argument("--guidance-scale-2", type=float, default=None)
    pg.add_argument("--flow-shift", type=float, default=None)
    pg.add_argument("--embedded-guidance-scale", type=float, default=None)
    pg.add_argument("--use-dynamic-cfg", action="store_true", default=None)
    pg.add_argument("--seed", type=int, default=None)
    pg.add_argument("--lora-path", default=None)
    pg.add_argument("--lora-weight-name", default=None)
    pg.add_argument("--lora-scale", type=float, default=None)
    pg.add_argument("--offload-mode", default=None, choices=["auto", "none", "model_cpu", "sequential_cpu", "disk"])
    pg.add_argument("--quantization", default=None, choices=["auto", "none", "fp8-cast", "fp8-scaled-mm", "bnb-4bit", "bnb-8bit"])
    pg.add_argument("--dtype", default=None, choices=["auto", "bfloat16", "float16"])
    pg.add_argument("--video-vae", default=None, choices=["auto", "conv", "diffusion"])
    pg.add_argument("--vae-tiling", action="store_true", default=None)
    pg.add_argument("--vae-slicing", action="store_true", default=None)
    pg.add_argument("--upscale-2x", action="store_true", default=None)
    pg.add_argument("--upscale-scale", type=float, default=None)
    pg.add_argument("--upscale-model", default=None, choices=["realesrgan-x2", "realesrgan-x4", "realesrgan-anime"])
    pg.add_argument("--upscale-tile-size", type=int, default=None)
    pg.add_argument("--rife-2x", action="store_true", default=None)
    pg.add_argument("--rife-multiplier", type=float, default=None)
    pg.add_argument("--rife-target-fps", type=float, default=None)
    pg.add_argument("--post-crf", type=int, default=None)
    pg.add_argument("--qc-strip", action="store_true", default=None)
    pg.add_argument("--qc-frames", type=int, default=None)
    pg.add_argument("--save-last-frame", action="store_true", default=None)
    pg.add_argument("--max-session-retries", type=int, default=1)
    pg.add_argument("-o", "--output-dir", default=None)
    pg.add_argument("--output-name", default=None)
    pg.add_argument("-s", "--session", default=None)
    pg.add_argument("--gpu", default=None)
    pg.add_argument("--extra-json", default=None)
    pg.add_argument("--reload-model", action="store_true")
    pg.add_argument("--no-auto-start", action="store_true")
    pg.add_argument("--stop-after", action="store_true")

    pb = sub.add_parser("batch", help="Generate a multi-shot storyboard batch from a JSON file on one warm VM.")
    pb.add_argument("--shots-file", required=True, help="Path to JSON file containing an array of shot objects.")
    pb.add_argument("-m", "--model", default=None, choices=list(VALID_VIDEO_MODELS))
    pb.add_argument("--aspect-ratio", default=None, choices=["16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3"])
    pb.add_argument("--width", type=int, default=None)
    pb.add_argument("--height", type=int, default=None)
    pb.add_argument("--duration", type=float, default=None)
    pb.add_argument("--fps", type=int, default=None)
    pb.add_argument("--seed", type=int, default=None)
    pb.add_argument("--upscale-2x", action="store_true", default=None)
    pb.add_argument("--upscale-scale", type=float, default=None)
    pb.add_argument("--upscale-model", default=None, choices=["realesrgan-x2", "realesrgan-x4", "realesrgan-anime"])
    pb.add_argument("--rife-2x", action="store_true", default=None)
    pb.add_argument("--rife-multiplier", type=float, default=None)
    pb.add_argument("--rife-target-fps", type=float, default=None)
    pb.add_argument("--no-qc-strip", action="store_true")
    pb.add_argument("--chain-last-frame", action="store_true")
    pb.add_argument("--fail-fast", action="store_true")
    pb.add_argument("--max-session-retries", type=int, default=2)
    pb.add_argument("-o", "--output-dir", default=None)
    pb.add_argument("-s", "--session", default=None)
    pb.add_argument("--gpu", default=None)
    pb.add_argument("--keep-session", action="store_true", help="Do not stop Colab session after batch completes.")

    pr = sub.add_parser("restart", help="Restart remote kernel (clears VRAM).")
    pr.add_argument("-s", "--session", default=None)

    pj = sub.add_parser("job-status", help="Inspect background job status or list recent jobs.")
    pj.add_argument("job_id", nargs="?", default=None)
    pj.add_argument("--wait", type=float, default=0.0)

    pjc = sub.add_parser("job-cancel", help="Cancel a running background job.")
    pjc.add_argument("job_id")

    px = sub.add_parser("stop", help="Stop one or all Colab sessions.")
    px.add_argument("-s", "--session", default=None)
    px.add_argument("--all", action="store_true")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        client = ColabVideoClient(load_config(args.config))
        if args.command == "models":
            _print_json(client.list_models(), compact=args.compact)
            return 0
        if args.command == "login":
            return subprocess.run(client._base_cmd() + ["sessions"], env=client._subprocess_env(), check=False).returncode
        if args.command == "doctor":
            r = client.doctor()
            _print_json(r, compact=args.compact)
            return 0 if r.get("ok") else 1
        if args.command == "sessions":
            _print_json(client.list_sessions(), compact=args.compact)
            return 0
        if args.command == "status":
            _print_json(
                client.status(args.session, include_usage=not args.no_usage, probe_remote=args.probe),
                compact=args.compact,
            )
            return 0
        if args.command == "start":
            extra = {
                k: getattr(args, k)
                for k in ("model_id", "model_dir", "offload_mode", "quantization", "dtype", "video_vae")
                if getattr(args, k, None) is not None
            }
            _print_json(
                client.start_session(
                    session_name=args.session,
                    gpu=args.gpu,
                    tpu=args.tpu,
                    high_mem=args.high_mem,
                    warmup=args.warmup,
                    model=args.model,
                    params=extra,
                    force_recreate=args.recreate,
                ),
                compact=args.compact,
            )
            return 0
        if args.command in {"generate", "gen"}:
            params: Dict[str, Any] = {}
            if args.extra_json:
                parsed = json.loads(args.extra_json)
                if not isinstance(parsed, dict):
                    raise ValueError("--extra-json must be a JSON object.")
                params["extra_params"] = parsed
            for key in (
                "model_id", "model_dir", "negative_prompt", "image_strength", "enhance_prompt",
                "aspect_ratio", "width", "height", "duration", "num_frames", "fps", "steps",
                "guidance_scale", "guidance_scale_2", "flow_shift", "embedded_guidance_scale",
                "use_dynamic_cfg", "seed", "lora_path", "lora_weight_name", "lora_scale",
                "offload_mode", "quantization", "dtype", "video_vae", "vae_tiling", "vae_slicing",
                "upscale_2x", "upscale_scale", "upscale_model", "upscale_tile_size",
                "rife_2x", "rife_multiplier", "rife_target_fps", "post_crf",
                "qc_strip", "qc_frames", "save_last_frame",
            ):
                val = getattr(args, key, None)
                if val is not None:
                    params[key] = val
            _print_json(
                client.generate(
                    prompt=args.prompt,
                    model=args.model,
                    ref_image=args.ref_image,
                    last_image=args.last_image,
                    output_dir=args.output_dir,
                    output_name=args.output_name,
                    session_name=args.session,
                    gpu=args.gpu,
                    params=params,
                    reload_model=args.reload_model,
                    auto_start=False if args.no_auto_start else None,
                    stop_after=args.stop_after,
                    max_session_retries=args.max_session_retries,
                ),
                compact=args.compact,
            )
            return 0
        if args.command == "batch":
            with open(args.shots_file, "r", encoding="utf-8") as fh:
                shots_data = json.load(fh)
            if not isinstance(shots_data, list):
                raise ValueError("--shots-file must contain a JSON array of shot objects.")
            shared: Dict[str, Any] = {}
            for key in (
                "aspect_ratio", "width", "height", "duration", "fps", "seed",
                "upscale_2x", "upscale_scale", "upscale_model",
                "rife_2x", "rife_multiplier", "rife_target_fps",
            ):
                val = getattr(args, key, None)
                if val is not None:
                    shared[key] = val
            if args.no_qc_strip:
                shared["qc_strip"] = False
            res = client.generate_batch(
                shots=shots_data,
                model=args.model,
                output_dir=args.output_dir,
                session_name=args.session,
                gpu=args.gpu,
                shared_params=shared,
                chain_last_frame=args.chain_last_frame,
                continue_on_error=not args.fail_fast,
                max_session_retries=args.max_session_retries,
                stop_after=not args.keep_session,
            )
            _print_json(res, compact=args.compact)
            return 0 if res.get("ok") else 1
        if args.command == "restart":
            _print_json(client.restart_kernel(args.session), compact=args.compact)
            return 0
        if args.command == "job-status":
            r = get_job_status(client.config, job_id=args.job_id, wait_seconds=args.wait)
            _print_json(r, compact=args.compact)
            return 0 if r.get("ok") else 1
        if args.command == "job-cancel":
            r = cancel_job(client.config, job_id=args.job_id)
            _print_json(r, compact=args.compact)
            return 0 if r.get("ok") else 1
        if args.command == "stop":
            _print_json(client.stop_session(session_name=args.session, stop_all=args.all), compact=args.compact)
            return 0
        raise ValueError(f"Unknown command: {args.command}")
    except ColabVideoError as exc:
        payload: Dict[str, Any] = {"ok": False, "error": str(exc)}
        if exc.returncode is not None:
            payload["returncode"] = exc.returncode
        if exc.remote_traceback:
            payload["remote_traceback"] = exc.remote_traceback
        _print_json(payload, compact=args.compact)
        return 1
    except Exception as exc:
        _print_json({"ok": False, "error": str(exc)}, compact=args.compact)
        return 1


if __name__ == "__main__":
    sys.exit(main())
