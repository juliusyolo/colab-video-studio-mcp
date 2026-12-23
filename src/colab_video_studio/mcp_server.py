"""Universal Zero-Dependency Stdio MCP Server for Colab Video Studio.

Supports Lightricks LTX-2.5, Wan 2.2 / 2.1, Tencent HunyuanVideo, Zhipu CogVideoX 1.5,
and arbitrary Hugging Face Diffusers video repos on Google Colab GPUs.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from typing import Any, Dict, List, Optional, TextIO

from . import __version__
from .client import ColabVideoClient, ColabVideoError
from .config import VideoStudioConfig, load_config
from .jobs import cancel_job, get_job_status, start_background_job
from .models import VALID_VIDEO_MODELS

SERVER_NAME = "colab-video-studio-mcp"
DEFAULT_PROTOCOL_VERSION = "2024-11-05"

SERVER_INSTRUCTIONS = (
    "Colab Video Studio generates videos on Google Colab GPUs using mainstream open-source video models:\n"
    "- Wan 2.2 (`wan-2.2-ti2v-5b` ungated 720p T2V+I2V, `wan-2.2-t2v-14b`, `wan-2.2-i2v-14b`) & Wan 2.1 (`wan-2.1-t2v-1.3b` T4-friendly, `wan-2.1-i2v-14b`)\n"
    "- Lightricks LTX-2.5 (`ltx-2.5`: 22B distilled T2V/I2V/FLF2V with native 48kHz synchronized audio)\n"
    "- Tencent HunyuanVideo (`hunyuan-video`)\n"
    "- Zhipu CogVideoX 1.5 (`cogvideox-1.5-5b`, `cogvideox-1.5-5b-i2v`)\n"
    "- Any custom Diffusers video repo via `model='custom'` + `model_id`.\n\n"
    "Built-in v1.3.0 One-Stop Post-Processing & Multi-Shot Batch:\n"
    "- Enable `upscale_2x` (or `upscale_scale` + `upscale_model`: Real-ESRGAN x2/x4/anime via spandrel), `rife_2x` (or `rife_multiplier`/`rife_target_fps`: RIFE v4.25 optical-flow interpolation preserving audio), `qc_strip` (automatic 6-frame motion QC PNG), and `save_last_frame` directly inside the SAME Colab VM with zero extra hops.\n"
    "- Use `video_generate_batch` to render an entire multi-shot storyboard sequentially on one warm VM with automatic WebSocket disconnect self-healing, optional `chain_last_frame`, automatic QC strips, `batch_manifest.json`, and `stop_after=true` auto-shutdown.\n\n"
    "Workflow:\n"
    "1. Call `video_list_models` to inspect available models, VRAM tiers, and defaults, or `video_doctor` to check Colab auth & CU balance.\n"
    "2. Call `video_generate`, `video_generate_batch`, or `video_start_session`. Long operations run in a detached background job and return early within `wait_seconds` (default 18s) with `job_id` so MCP client timeouts are never exceeded.\n"
    "3. If `status == 'running'`, poll `video_job_status(job_id=..., wait_seconds=20)` until `status == 'completed'`.\n"
    "4. Always call `video_stop_session` (or pass `stop_after=true`) when finished to stop Google Colab Compute Units billing."
)

_MAX_MCP_WAIT_SECONDS = 540.0


def _clamp_wait(raw: Any, default: float = 18.0) -> float:
    if raw is None:
        return default
    try:
        return max(0.0, min(_MAX_MCP_WAIT_SECONDS, float(raw)))
    except Exception:
        return default

_MODEL_ENUM = list(VALID_VIDEO_MODELS)
_GPU_ENUM = ["AUTO", "H100", "A100", "L4", "G4", "T4", "CPU"]
_UPSCALE_MODEL_ENUM = ["realesrgan-x2", "realesrgan-x4", "realesrgan-anime"]

_POST_PROCESS_PROPS: Dict[str, Any] = {
    "upscale_2x": {"type": "boolean", "description": "Shortcut to run in-VM 2x Real-ESRGAN spatial super-resolution (audio-preserving) right after generation."},
    "upscale_scale": {"type": "number", "minimum": 1.0, "maximum": 4.0, "description": "Custom in-VM Real-ESRGAN upscale factor (e.g. 1.5, 2.0, 3.0, 4.0; >1.0 enables upscaling)."},
    "upscale_model": {"type": "string", "enum": _UPSCALE_MODEL_ENUM, "description": "Real-ESRGAN weight preset via spandrel (auto-picks realesrgan-x2 for <=2.2x, realesrgan-x4 otherwise)."},
    "upscale_tile_size": {"type": "integer", "minimum": 256, "maximum": 1024, "description": "Tile size for tiled GPU super-resolution (default 512)."},
    "rife_2x": {"type": "boolean", "description": "Shortcut to run in-VM RIFE v4.25 2x optical-flow frame interpolation (e.g. 16fps -> 32fps, audio-preserving) right after generation."},
    "rife_multiplier": {"type": "number", "minimum": 1.0, "maximum": 8.0, "description": "In-VM RIFE v4.25 frame-rate multiplier (e.g. 2.0, 4.0; >1.0 enables RIFE)."},
    "rife_target_fps": {"type": "number", "minimum": 1.0, "maximum": 120.0, "description": "Explicit target FPS for in-VM RIFE v4.25 interpolation (e.g. 30, 32, 60; overrides rife_multiplier)."},
    "post_crf": {"type": "integer", "minimum": 0, "maximum": 51, "description": "H.264 CRF quality for in-VM upscale/RIFE encoding (default 17)."},
    "qc_strip": {"type": "boolean", "description": "Generate and download a timestamped motion QC contact sheet PNG (<stem>_qc.png) alongside the MP4."},
    "qc_frames": {"type": "integer", "minimum": 2, "maximum": 16, "description": "Number of evenly sampled frames in the QC contact sheet (default 6)."},
    "save_last_frame": {"type": "boolean", "description": "Extract and download the final RGB frame PNG (<stem>_last_frame.png) for seamless next-shot chaining."},
}

_BATCH_SHOT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "prompt": {"type": "string", "minLength": 1, "description": "Shot visual, camera motion, and (for LTX-2.5) audio prompt."},
        "shot_id": {"type": "string", "description": "Optional shot identifier used for logging and default filename (e.g. 'shot_00')."},
        "name": {"type": "string", "description": "Alias for shot_id."},
        "output_name": {"type": "string", "description": "Optional explicit MP4 filename for this shot."},
        "model": {"type": "string", "enum": _MODEL_ENUM},
        "model_id": {"type": "string"},
        "negative_prompt": {"type": "string"},
        "ref_image": {"type": "string", "description": "Optional local path or http(s) URL to first-frame image (overrides chain_last_frame for this shot)."},
        "last_image": {"type": "string", "description": "Optional local path or http(s) URL to end-frame image (FLF2V)."},
        "image_strength": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "enhance_prompt": {"type": "boolean"},
        "aspect_ratio": {"type": "string", "enum": ["16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3"]},
        "width": {"type": "integer", "minimum": 128},
        "height": {"type": "integer", "minimum": 128},
        "duration": {"type": "number", "minimum": 0.5},
        "num_frames": {"type": "integer", "minimum": 5},
        "fps": {"type": "integer", "minimum": 1},
        "steps": {"type": "integer", "minimum": 1},
        "guidance_scale": {"type": "number", "minimum": 0.0},
        "guidance_scale_2": {"type": "number", "minimum": 0.0},
        "flow_shift": {"type": "number", "minimum": 0.1},
        "embedded_guidance_scale": {"type": "number", "minimum": 0.0},
        "use_dynamic_cfg": {"type": "boolean"},
        "seed": {"type": "integer"},
        "lora_path": {"type": "string"},
        "lora_weight_name": {"type": "string"},
        "lora_scale": {"type": "number", "minimum": 0.0, "maximum": 2.0},
        "extra_params": {"type": "object"},
        "reload_model": {"type": "boolean"},
        **_POST_PROCESS_PROPS,
    },
    "required": ["prompt"],
    "additionalProperties": False,
}

TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "video_list_models",
        "description": "List all built-in mainstream open-source video models with repo IDs, T2V/I2V support, native audio, default resolution/fps/frames, license, gated status, and recommended GPUs.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "video_doctor",
        "description": "Check bundled/local Google Colab CLI, OAuth/ADC login status, Compute Units balance, HF_TOKEN readiness, and actionable setup steps.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "video_sessions",
        "description": "List all active Google Colab sessions on the authenticated account.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "video_status",
        "description": "Check target Colab session status and Compute Units balance; optionally probe remote GPU hardware and cached video models.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {"type": "string", "description": "Optional Colab session name."},
                "probe_remote": {"type": "boolean", "description": "Probe remote GPU model, VRAM, RAM, disk, and cached models."},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "video_start_session",
        "description": "Start or reuse a persistent Colab GPU runtime (with AUTO capacity fallback A100 -> L4 -> T4), sync worker, and optionally pre-warm a selected open-source video model.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {"type": "string"},
                "gpu": {"type": "string", "enum": _GPU_ENUM},
                "high_mem": {"type": "boolean"},
                "model": {"type": "string", "enum": _MODEL_ENUM},
                "model_id": {"type": "string", "description": "Hugging Face repo ID override (required for model='custom')."},
                "model_dir": {"type": "string", "description": "Remote cache/checkpoint dir on Colab VM or Google Drive."},
                "offload_mode": {"type": "string", "enum": ["auto", "none", "model_cpu", "sequential_cpu", "disk"]},
                "quantization": {"type": "string", "enum": ["auto", "none", "fp8-cast", "fp8-scaled-mm", "bnb-4bit", "bnb-8bit"]},
                "dtype": {"type": "string", "enum": ["auto", "bfloat16", "float16"]},
                "video_vae": {"type": "string", "enum": ["auto", "conv", "diffusion"]},
                "warmup": {"type": "boolean"},
                "force_recreate": {"type": "boolean"},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 540, "description": "Max seconds to wait before returning running job_id (default 18s; set up to 540s on hosts supporting long MCP timeouts)."},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "video_generate",
        "description": (
            "Generate a video (T2V, I2V, or First-Last-Frame FLF2V) on Google Colab using any built-in mainstream "
            "open-source video model (Wan 2.2/2.1, LTX-2.5 with 48kHz audio, HunyuanVideo, CogVideoX 1.5, or custom HF repo) "
            "with optional in-VM Real-ESRGAN upscaling, RIFE v4.25 frame interpolation, automatic 6-frame QC strip, and last-frame extraction."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "minLength": 1, "description": "Detailed visual, motion, camera, and (for LTX-2.5) audio/SFX/dialogue prompt."},
                "model": {"type": "string", "enum": _MODEL_ENUM, "description": "Open-source video model preset (default: wan-2.2-ti2v-5b)."},
                "model_id": {"type": "string", "description": "Custom Hugging Face Diffusers repo ID (required when model='custom', optional override otherwise)."},
                "model_dir": {"type": "string", "description": "Remote weights/cache directory on Colab VM or mounted Google Drive."},
                "negative_prompt": {"type": "string", "description": "Negative prompt (used by Wan 2.2/2.1, HunyuanVideo, CogVideoX 1.5, custom)."},
                "ref_image": {"type": "string", "description": "Optional local path or http(s) URL to first-frame conditioning image (I2V)."},
                "last_image": {"type": "string", "description": "Optional local path or http(s) URL to end-frame conditioning image (FLF2V, supported by LTX-2.5 and compatible Wan/custom models)."},
                "image_strength": {"type": "number", "minimum": 0.0, "maximum": 1.0, "description": "First/last frame conditioning strength (LTX-2.5, default 1.0)."},
                "enhance_prompt": {"type": "boolean", "description": "Enable LTX-2.5 built-in Gemma prompt enhancer."},
                "aspect_ratio": {"type": "string", "enum": ["16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3"], "description": "Aspect ratio preset auto-mapped to model's optimal snapped resolution."},
                "width": {"type": "integer", "minimum": 128, "description": "Explicit output width in pixels (auto-snapped to model's required stride)."},
                "height": {"type": "integer", "minimum": 128, "description": "Explicit output height in pixels (auto-snapped to model's required stride)."},
                "duration": {"type": "number", "minimum": 0.5, "description": "Target duration in seconds (ignored when num_frames is specified)."},
                "num_frames": {"type": "integer", "minimum": 5, "description": "Exact frame count (auto-snapped to model's temporal grid: 4k+1 or 8k+1)."},
                "fps": {"type": "integer", "minimum": 1, "description": "Video frame rate (e.g. 24 for Wan2.2-5B/LTX-2.5, 16 for Wan2.2-14B/CogVideoX1.5, 15 for HunyuanVideo)."},
                "steps": {"type": "integer", "minimum": 1, "description": "Denoising steps (`num_inference_steps`) for Diffusers models."},
                "guidance_scale": {"type": "number", "minimum": 0.0, "description": "Classifier-free guidance scale (CFG)."},
                "guidance_scale_2": {"type": "number", "minimum": 0.0, "description": "Secondary low-noise expert guidance scale (for Wan 2.2 A14B MoE models)."},
                "flow_shift": {"type": "number", "minimum": 0.1, "description": "Scheduler flow_shift (for Wan 2.1/2.2 UniPCMultistepScheduler: e.g. 3.0 for 480p, 5.0 for 720p)."},
                "embedded_guidance_scale": {"type": "number", "minimum": 0.0, "description": "Embedded guidance scale (for HunyuanVideo)."},
                "use_dynamic_cfg": {"type": "boolean", "description": "Enable dynamic CFG scheduling (for CogVideoX 1.5)."},
                "seed": {"type": "integer", "description": "Deterministic random seed."},
                "lora_path": {"type": "string", "description": "Optional Hugging Face LoRA repo ID or remote .safetensors path."},
                "lora_weight_name": {"type": "string", "description": "Optional specific .safetensors filename inside lora_path repo."},
                "lora_scale": {"type": "number", "minimum": 0.0, "maximum": 2.0, "description": "LoRA fusion strength (default 1.0)."},
                "offload_mode": {"type": "string", "enum": ["auto", "none", "model_cpu", "sequential_cpu", "disk"], "description": "Memory offload strategy (auto adapts to detected GPU VRAM)."},
                "quantization": {"type": "string", "enum": ["auto", "none", "fp8-cast", "fp8-scaled-mm", "bnb-4bit", "bnb-8bit"], "description": "Weight quantization policy (fp8-* for LTX-2.5; bnb-4bit/bnb-8bit for Diffusers)."},
                "dtype": {"type": "string", "enum": ["auto", "bfloat16", "float16"], "description": "Compute precision (auto uses bfloat16 on Ampere+/L4/A100/H100 and float16 on T4)."},
                "video_vae": {"type": "string", "enum": ["auto", "conv", "diffusion"], "description": "LTX-2.5 video VAE variant."},
                "vae_tiling": {"type": "boolean", "description": "Enable VAE spatial/temporal tiling to reduce peak VRAM."},
                "vae_slicing": {"type": "boolean", "description": "Enable VAE slicing to reduce peak VRAM."},
                **_POST_PROCESS_PROPS,
                "output_dir": {"type": "string", "description": "Local output directory override."},
                "output_name": {"type": "string", "description": "Optional output MP4 filename."},
                "session_name": {"type": "string", "description": "Optional Colab session name."},
                "gpu": {"type": "string", "enum": _GPU_ENUM, "description": "GPU type to request if auto-starting."},
                "extra_params": {"type": "object", "description": "Additional pipeline-specific keyword arguments forwarded directly to the model."},
                "reload_model": {"type": "boolean", "description": "Force reloading cached model weights."},
                "max_session_retries": {"type": "integer", "minimum": 0, "maximum": 5, "description": "Automatic Colab VM recreation retries if the Jupyter WebSocket drops mid-run (default 1)."},
                "stop_after": {"type": "boolean", "description": "Immediately stop Colab VM after download to stop billing."},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 540, "description": "Max seconds to wait before returning running job_id (default 18s; set up to 540s on hosts supporting long MCP timeouts)."},
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "video_generate_batch",
        "description": (
            "Generate a multi-shot storyboard batch (up to 32 shots) on a single warm Google Colab GPU VM with "
            "optional in-VM Real-ESRGAN upscaling + RIFE v4.25 frame interpolation, automatic 6-frame QC strips, "
            "optional last-frame chaining (`chain_last_frame`), automatic Colab WebSocket disconnect self-healing, "
            "incremental `batch_manifest.json`, and automatic session shutdown (`stop_after=true` by default)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "shots": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 32,
                    "items": _BATCH_SHOT_SCHEMA,
                    "description": "Ordered list of shots to generate sequentially on the warm Colab VM.",
                },
                "model": {"type": "string", "enum": _MODEL_ENUM, "description": "Default video model preset for all shots unless overridden per shot."},
                "model_id": {"type": "string"},
                "model_dir": {"type": "string"},
                "negative_prompt": {"type": "string"},
                "image_strength": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "enhance_prompt": {"type": "boolean"},
                "aspect_ratio": {"type": "string", "enum": ["16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3"]},
                "width": {"type": "integer", "minimum": 128},
                "height": {"type": "integer", "minimum": 128},
                "duration": {"type": "number", "minimum": 0.5},
                "num_frames": {"type": "integer", "minimum": 5},
                "fps": {"type": "integer", "minimum": 1},
                "steps": {"type": "integer", "minimum": 1},
                "guidance_scale": {"type": "number", "minimum": 0.0},
                "guidance_scale_2": {"type": "number", "minimum": 0.0},
                "flow_shift": {"type": "number", "minimum": 0.1},
                "embedded_guidance_scale": {"type": "number", "minimum": 0.0},
                "use_dynamic_cfg": {"type": "boolean"},
                "seed": {"type": "integer", "description": "Optional base deterministic seed (auto-incremented +idx for shots without an explicit seed)."},
                "lora_path": {"type": "string"},
                "lora_weight_name": {"type": "string"},
                "lora_scale": {"type": "number", "minimum": 0.0, "maximum": 2.0},
                "offload_mode": {"type": "string", "enum": ["auto", "none", "model_cpu", "sequential_cpu", "disk"]},
                "quantization": {"type": "string", "enum": ["auto", "none", "fp8-cast", "fp8-scaled-mm", "bnb-4bit", "bnb-8bit"]},
                "dtype": {"type": "string", "enum": ["auto", "bfloat16", "float16"]},
                "video_vae": {"type": "string", "enum": ["auto", "conv", "diffusion"]},
                "vae_tiling": {"type": "boolean"},
                "vae_slicing": {"type": "boolean"},
                **_POST_PROCESS_PROPS,
                "output_dir": {"type": "string", "description": "Local output directory for all MP4s, QC PNGs, and batch_manifest.json."},
                "session_name": {"type": "string"},
                "gpu": {"type": "string", "enum": _GPU_ENUM},
                "extra_params": {"type": "object"},
                "chain_last_frame": {"type": "boolean", "description": "Automatically feed shot i-1's extracted final frame as ref_image into shot i when shot i has no explicit ref_image (default false)."},
                "continue_on_error": {"type": "boolean", "description": "Continue remaining shots if one shot fails with a non-recoverable error (default true)."},
                "max_session_retries": {"type": "integer", "minimum": 0, "maximum": 5, "description": "Automatic Colab VM recreation retries per shot on dropped WebSocket/session errors (default 2)."},
                "stop_after": {"type": "boolean", "description": "Automatically stop the Colab GPU VM when the batch finishes or exits (default true to prevent idle CU burn)."},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 540, "description": "Max seconds to wait before returning running job_id (default 18s)."},
            },
            "required": ["shots"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "video_job_status",
        "description": "Poll a running background video_start_session, video_generate, or video_generate_batch job (waiting up to wait_seconds) or list recent jobs if job_id is omitted.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "Background job ID returned by video_start_session or video_generate. Omit to list recent jobs."},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 540, "description": "Max seconds to wait for completion before returning current status & log_tail (default 18s)."},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "video_job_cancel",
        "description": "Cancel a running local background job process by job_id.",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "video_restart_kernel",
        "description": "Restart the remote Colab kernel to clear GPU VRAM and cached models without terminating the VM.",
        "inputSchema": {
            "type": "object",
            "properties": {"session_name": {"type": "string"}},
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "video_stop_session",
        "description": "Terminate one or all active Google Colab GPU sessions immediately to stop Compute Units billing.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {"type": "string"},
                "stop_all": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": True},
    },
]

_GEN_PARAM_KEYS = (
    "model_id", "model_dir", "negative_prompt", "image_strength", "enhance_prompt",
    "aspect_ratio", "width", "height", "duration", "num_frames", "fps", "steps",
    "guidance_scale", "guidance_scale_2", "flow_shift", "embedded_guidance_scale",
    "use_dynamic_cfg", "seed", "lora_path", "lora_weight_name", "lora_scale",
    "offload_mode", "quantization", "dtype", "video_vae", "vae_tiling", "vae_slicing",
    "upscale_2x", "upscale_scale", "upscale_model", "upscale_tile_size",
    "rife_2x", "rife_multiplier", "rife_target_fps", "post_crf",
    "qc_strip", "qc_frames", "save_last_frame",
    "extra_params",
)


class VideoStudioMcpServer:
    def __init__(self, client: ColabVideoClient) -> None:
        self.client = client

    def _call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(arguments, dict):
            return self._err("Tool arguments must be a JSON object.")
        try:
            if name == "video_list_models":
                return self._ok(self.client.list_models())
            if name == "video_doctor":
                res = self.client.doctor()
                return self._ok(res, is_error=not res.get("ok", False))
            if name == "video_sessions":
                return self._ok(self.client.list_sessions())
            if name == "video_status":
                return self._ok(
                    self.client.status(
                        session_name=arguments.get("session_name"),
                        probe_remote=bool(arguments.get("probe_remote", False)),
                    )
                )
            if name == "video_start_session":
                extra = {
                    k: arguments[k]
                    for k in ("model_id", "model_dir", "offload_mode", "quantization", "dtype", "video_vae")
                    if k in arguments and arguments[k] is not None
                }
                res = start_background_job(
                    self.client.config,
                    action="start_session",
                    kwargs={
                        "session_name": arguments.get("session_name"),
                        "gpu": arguments.get("gpu"),
                        "high_mem": arguments.get("high_mem"),
                        "warmup": bool(arguments.get("warmup", False)),
                        "model": arguments.get("model"),
                        "params": extra,
                        "force_recreate": bool(arguments.get("force_recreate", False)),
                    },
                    wait_seconds=_clamp_wait(arguments.get("wait_seconds"), default=18.0),
                )
                return self._ok(res, is_error=not res.get("ok", False))
            if name == "video_generate":
                prompt = arguments.get("prompt")
                if not isinstance(prompt, str) or not prompt.strip():
                    return self._err("Missing required non-empty string parameter: prompt")
                params = {
                    k: arguments[k]
                    for k in _GEN_PARAM_KEYS
                    if k in arguments and arguments[k] is not None
                }
                res = start_background_job(
                    self.client.config,
                    action="generate",
                    kwargs={
                        "prompt": prompt,
                        "model": arguments.get("model"),
                        "ref_image": arguments.get("ref_image"),
                        "last_image": arguments.get("last_image"),
                        "output_dir": arguments.get("output_dir"),
                        "output_name": arguments.get("output_name"),
                        "session_name": arguments.get("session_name"),
                        "gpu": arguments.get("gpu"),
                        "params": params,
                        "reload_model": bool(arguments.get("reload_model", False)),
                        "max_session_retries": int(arguments.get("max_session_retries", 1)),
                        "stop_after": bool(arguments.get("stop_after", False)),
                    },
                    wait_seconds=_clamp_wait(arguments.get("wait_seconds"), default=18.0),
                )
                return self._ok(res, is_error=not res.get("ok", False))
            if name == "video_generate_batch":
                shots = arguments.get("shots")
                if not isinstance(shots, list) or not shots:
                    return self._err("Missing required non-empty array parameter: shots")
                shared = {
                    k: arguments[k]
                    for k in _GEN_PARAM_KEYS
                    if k in arguments and arguments[k] is not None
                }
                res = start_background_job(
                    self.client.config,
                    action="generate_batch",
                    kwargs={
                        "shots": shots,
                        "model": arguments.get("model"),
                        "output_dir": arguments.get("output_dir"),
                        "session_name": arguments.get("session_name"),
                        "gpu": arguments.get("gpu"),
                        "shared_params": shared,
                        "chain_last_frame": bool(arguments.get("chain_last_frame", False)),
                        "continue_on_error": bool(arguments.get("continue_on_error", True)),
                        "max_session_retries": int(arguments.get("max_session_retries", 2)),
                        "stop_after": bool(arguments.get("stop_after", True)),
                    },
                    wait_seconds=_clamp_wait(arguments.get("wait_seconds"), default=18.0),
                )
                return self._ok(res, is_error=not res.get("ok", False))
            if name == "video_job_status":
                res = get_job_status(
                    self.client.config,
                    job_id=arguments.get("job_id"),
                    wait_seconds=_clamp_wait(arguments.get("wait_seconds"), default=18.0 if arguments.get("job_id") else 0.0),
                )
                return self._ok(res, is_error=not res.get("ok", False))
            if name == "video_job_cancel":
                jid = arguments.get("job_id")
                if not isinstance(jid, str) or not jid.strip():
                    return self._err("Missing required string parameter: job_id")
                res = cancel_job(self.client.config, job_id=jid)
                return self._ok(res, is_error=not res.get("ok", False))
            if name == "video_restart_kernel":
                return self._ok(self.client.restart_kernel(arguments.get("session_name")))
            if name == "video_stop_session":
                return self._ok(
                    self.client.stop_session(
                        session_name=arguments.get("session_name"),
                        stop_all=bool(arguments.get("stop_all", False)),
                    )
                )
            return self._err(f"Unknown tool: {name}")
        except ColabVideoError as exc:
            payload: Dict[str, Any] = {"ok": False, "error": str(exc)}
            if exc.returncode is not None:
                payload["returncode"] = exc.returncode
            if exc.remote_traceback:
                payload["remote_traceback"] = exc.remote_traceback
            return self._ok(payload, is_error=True)
        except Exception as exc:
            return self._err(str(exc))

    @staticmethod
    def _ok(payload: Dict[str, Any], *, is_error: bool = False) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}]
        }
        if is_error:
            out["isError"] = True
        return out

    @staticmethod
    def _err(msg: str) -> Dict[str, Any]:
        return {
            "isError": True,
            "content": [{"type": "text", "text": json.dumps({"ok": False, "error": msg}, ensure_ascii=False)}],
        }

    def handle_message(self, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        method = message.get("method")
        if method is None or "id" not in message:
            return None
        req_id = message.get("id")
        params = message.get("params") or {}
        try:
            if method == "initialize":
                proto = (
                    params.get("protocolVersion")
                    if isinstance(params, dict) and params.get("protocolVersion")
                    else DEFAULT_PROTOCOL_VERSION
                )
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": proto,
                        "serverInfo": {"name": SERVER_NAME, "version": __version__},
                        "capabilities": {"tools": {}},
                        "instructions": SERVER_INSTRUCTIONS,
                    },
                }
            if method == "ping":
                return {"jsonrpc": "2.0", "id": req_id, "result": {}}
            if method == "tools/list":
                return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_DEFINITIONS}}
            if method == "tools/call":
                if not isinstance(params, dict) or not isinstance(params.get("name"), str):
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32602, "message": "Invalid tools/call params."},
                    }
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": self._call_tool(params["name"], params.get("arguments") or {}),
                }
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}
        except Exception as exc:
            print(f"[{SERVER_NAME}] Unhandled error:\n{traceback.format_exc()}", file=sys.stderr)
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32603, "message": str(exc)}}

    def serve_stdio(self, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> None:
        for raw in stdin:
            line = raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                self._write(stdout, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Invalid JSON."}})
                continue
            if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
                self._write(
                    stdout,
                    {
                        "jsonrpc": "2.0",
                        "id": msg.get("id") if isinstance(msg, dict) else None,
                        "error": {"code": -32600, "message": "Invalid JSON-RPC request."},
                    },
                )
                continue
            resp = self.handle_message(msg)
            if resp is not None:
                self._write(stdout, resp)

    @staticmethod
    def _write(stdout: TextIO, payload: Dict[str, Any]) -> None:
        stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
        stdout.flush()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Colab Video Studio Stdio MCP Server")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    cfg: VideoStudioConfig = load_config(args.config)
    VideoStudioMcpServer(ColabVideoClient(cfg)).serve_stdio()
    return 0


if __name__ == "__main__":
    sys.exit(main())
