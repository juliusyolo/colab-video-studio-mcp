"""Remote multi-model video worker executed inside a persistent Google Colab kernel.

Supports mainstream open-source video models:
  - Lightricks LTX-2.5 (`ltx-2.5`, 22B distilled T2V/I2V + 48kHz native audio via Lightricks/LTX-2)
  - Wan 2.2 & Wan 2.1 (`wan-2.2-ti2v-5b`, `wan-2.2-t2v-14b`, `wan-2.2-i2v-14b`, `wan-2.1-t2v-1.3b`, `wan-2.1-i2v-14b`)
  - Tencent HunyuanVideo (`hunyuan-video`)
  - Zhipu CogVideoX 1.5 (`cogvideox-1.5-5b`, `cogvideox-1.5-5b-i2v`)
  - Any custom Hugging Face Diffusers video repo (`custom` + `model_id`)
  - Built-in zero-weight smoke test (`demo`)
"""

from __future__ import annotations

import builtins
import gc
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

RESULT_SENTINEL = "__COLAB_VIDEO_STUDIO_RESULT_JSON__:"
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

LTX2_REPO_URL = "https://github.com/Lightricks/LTX-2.git"
LTX2_REPO_DIR = "/content/LTX-2"
LTX25_DEFAULT_HF_REPO = "Lightricks/LTX-2.5"
LTX25_DEFAULT_MODEL_DIR = "/content/models/ltx-2.5"

LTX25_WEIGHT_FILES = {
    "transformer": "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
    "text_encoder": "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
    "video_vae_conv": "vae/ltx-2.5-video-vae-conv-bf16.safetensors",
    "video_vae_diffusion": "vae/ltx-2.5-video-vae-bf16.safetensors",
    "audio_vae": "vae/ltx-2.5-audio-vae-bf16.safetensors",
    "spatial_upsampler": "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
}

LTX25_PIP_DEPS = [
    "huggingface_hub>=0.30.0",
    "hf_xet>=1.0.0",
    "transformers>=5.8.0,<5.15",
    "accelerate>=1.0.0",
    "safetensors>=0.4.5",
    "einops>=0.8.0",
    "colour-science>=0.4.4",
    "scipy>=1.14",
    "av>=12.0.0",
    "pillow>=10.0.0",
    "tqdm>=4.66.0",
    "openimageio>=2.5.0",
    "cloudpickle>=3.1",
]

DIFFUSERS_VIDEO_PIP_DEPS = [
    "diffusers>=0.35.0",
    "transformers>=4.49.0",
    "accelerate>=1.0.0",
    "huggingface_hub>=0.30.0",
    "hf_xet>=1.0.0",
    "safetensors>=0.4.5",
    "sentencepiece>=0.2.0",
    "protobuf>=7.36.1",
    "ftfy>=6.2.0",
    "imageio[ffmpeg]>=2.36.0",
    "av>=12.0.0",
    "pillow>=10.0.0",
    "einops>=0.8.0",
]

# Self-contained preset metadata mirror (worker.py runs standalone inside Colab VM)
MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "wan-2.2-ti2v-5b": {
        "family": "wan",
        "repo_id": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        "modes": ["t2v", "i2v"],
        "default_width": 1280,
        "default_height": 704,
        "default_fps": 24,
        "default_num_frames": 81,
        "default_steps": 40,
        "default_guidance": 5.0,
        "res_divisor": 32,
        "frame_step": 4,
    },
    "wan-2.2-t2v-14b": {
        "family": "wan",
        "repo_id": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        "modes": ["t2v"],
        "default_width": 832,
        "default_height": 480,
        "default_fps": 16,
        "default_num_frames": 81,
        "default_steps": 40,
        "default_guidance": 4.0,
        "res_divisor": 16,
        "frame_step": 4,
    },
    "wan-2.2-i2v-14b": {
        "family": "wan",
        "repo_id": "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
        "modes": ["i2v"],
        "default_width": 832,
        "default_height": 480,
        "default_fps": 16,
        "default_num_frames": 81,
        "default_steps": 40,
        "default_guidance": 3.5,
        "res_divisor": 16,
        "frame_step": 4,
    },
    "wan-2.1-t2v-1.3b": {
        "family": "wan",
        "repo_id": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "modes": ["t2v"],
        "default_width": 832,
        "default_height": 480,
        "default_fps": 16,
        "default_num_frames": 81,
        "default_steps": 35,
        "default_guidance": 5.0,
        "res_divisor": 16,
        "frame_step": 4,
    },
    "wan-2.1-i2v-14b": {
        "family": "wan",
        "repo_id": "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers",
        "modes": ["i2v"],
        "default_width": 832,
        "default_height": 480,
        "default_fps": 16,
        "default_num_frames": 81,
        "default_steps": 40,
        "default_guidance": 5.0,
        "res_divisor": 16,
        "frame_step": 4,
    },
    "ltx-2.5": {
        "family": "ltx25",
        "repo_id": "Lightricks/LTX-2.5",
        "modes": ["t2v", "i2v"],
        "default_width": 1024,
        "default_height": 576,
        "default_fps": 24,
        "default_num_frames": 121,
        "default_steps": 12,
        "default_guidance": 1.0,
        "res_divisor": 64,
        "frame_step": 8,
    },
    "hunyuan-video": {
        "family": "hunyuan",
        "repo_id": "hunyuanvideo-community/HunyuanVideo",
        "modes": ["t2v"],
        "default_width": 848,
        "default_height": 480,
        "default_fps": 15,
        "default_num_frames": 61,
        "default_steps": 30,
        "default_guidance": 6.0,
        "res_divisor": 16,
        "frame_step": 4,
    },
    "cogvideox-1.5-5b": {
        "family": "cogvideox",
        "repo_id": "zai-org/CogVideoX1.5-5B",
        "modes": ["t2v"],
        "default_width": 1024,
        "default_height": 768,
        "default_fps": 16,
        "default_num_frames": 81,
        "default_steps": 50,
        "default_guidance": 6.0,
        "res_divisor": 16,
        "frame_step": 8,
    },
    "cogvideox-1.5-5b-i2v": {
        "family": "cogvideox",
        "repo_id": "zai-org/CogVideoX1.5-5B-I2V",
        "modes": ["i2v"],
        "default_width": 1024,
        "default_height": 768,
        "default_fps": 16,
        "default_num_frames": 81,
        "default_steps": 50,
        "default_guidance": 6.0,
        "res_divisor": 16,
        "frame_step": 8,
    },
    "custom": {
        "family": "diffusers_generic",
        "repo_id": "",
        "modes": ["t2v", "i2v"],
        "default_width": 832,
        "default_height": 480,
        "default_fps": 16,
        "default_num_frames": 49,
        "default_steps": 30,
        "default_guidance": 5.0,
        "res_divisor": 16,
        "frame_step": 4,
    },
    "demo": {
        "family": "demo",
        "repo_id": "builtin/demo",
        "modes": ["t2v", "i2v"],
        "default_width": 768,
        "default_height": 432,
        "default_fps": 24,
        "default_num_frames": 49,
        "default_steps": 1,
        "default_guidance": 1.0,
        "res_divisor": 2,
        "frame_step": 1,
    },
}

_ASPECT_RATIOS: Dict[str, Tuple[int, int]] = {
    "16:9": (16, 9),
    "9:16": (9, 16),
    "1:1": (1, 1),
    "4:3": (4, 3),
    "3:4": (3, 4),
    "3:2": (3, 2),
    "2:3": (2, 3),
}

POST_SR_SPECS: Dict[str, Dict[str, Any]] = {
    "realesrgan-x2": {
        "native_scale": 2,
        "weight_filename": "RealESRGAN_x2plus.pth",
        "weight_url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
    },
    "realesrgan-x4": {
        "native_scale": 4,
        "weight_filename": "RealESRGAN_x4plus.pth",
        "weight_url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    },
    "realesrgan-anime": {
        "native_scale": 4,
        "weight_filename": "RealESRGAN_x4plus_anime_6B.pth",
        "weight_url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
    },
}

RIFE_V425_SPEC: Dict[str, str] = {
    "weight_filename": "flownet_v4.25.pkl",
    "weight_url": "https://github.com/HolyWu/vs-rife/releases/download/model/flownet_v4.25.pkl",
    "hf_fallback_repo": "Upsampler/rife-4-25",
    "hf_fallback_file": "flownet.pkl",
}


def _get_cache() -> Dict[str, Any]:
    cache = getattr(builtins, "__colab_video_studio_cache__", None)
    if cache is None:
        cache = {}
        setattr(builtins, "__colab_video_studio_cache__", cache)
    return cache


def _get_post_cache() -> Dict[str, Any]:
    """Separate lightweight cache for Real-ESRGAN / RIFE so post-processing never evicts 14B/22B video models."""
    cache = getattr(builtins, "__colab_video_studio_post_cache__", None)
    if cache is None:
        cache = {}
        setattr(builtins, "__colab_video_studio_post_cache__", cache)
    return cache


def clear_model_cache() -> None:
    cache = _get_cache()
    cache.clear()
    post_cache = _get_post_cache()
    post_cache.clear()
    try:
        gc.collect()
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _system_ram_gb() -> Optional[float]:
    try:
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return round((pages * page_size) / (1024**3), 2)
    except Exception:
        pass
    return None


def _probe_runtime() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "cwd": os.getcwd(),
        "ram_total_gb": _system_ram_gb(),
        "cuda_available": False,
        "gpu_name": None,
        "vram_total_gb": None,
        "cuda_cc": None,
    }
    try:
        usage = shutil.disk_usage("/content" if os.path.isdir("/content") else ".")
        info["disk_free_gb"] = round(usage.free / (1024**3), 2)
    except Exception:
        pass
    try:
        import torch  # type: ignore

        info["torch_version"] = getattr(torch, "__version__", None)
        if torch.cuda.is_available():
            info["cuda_available"] = True
            info["gpu_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["vram_total_gb"] = round(props.total_memory / (1024**3), 2)
            info["cuda_cc"] = f"{props.major}.{props.minor}"
    except Exception:
        pass
    return info


def _snap_res(width: int, height: int, divisor: int) -> Tuple[int, int]:
    min_dim = max(128, divisor * 2)
    w = max(min_dim, int(round(int(width) / divisor)) * divisor)
    h = max(min_dim, int(round(int(height) / divisor)) * divisor)
    return w, h


def _resolve_dims(spec: Dict[str, Any], params: Dict[str, Any]) -> Tuple[int, int]:
    div = int(spec.get("res_divisor", 16))
    req_w = params.get("width")
    req_h = params.get("height")
    if req_w is not None and req_h is not None:
        return _snap_res(int(req_w), int(req_h), div)
    ar = str(params.get("aspect_ratio") or "").strip()
    def_w, def_h = int(spec["default_width"]), int(spec["default_height"])
    if ar in _ASPECT_RATIOS:
        rw, rh = _ASPECT_RATIOS[ar]
        area = float(def_w * def_h)
        tw = (area * (rw / rh)) ** 0.5
        th = tw * (rh / rw)
        return _snap_res(int(round(tw)), int(round(th)), div)
    return _snap_res(int(req_w or def_w), int(req_h or def_h), div)


def _resolve_frames(spec: Dict[str, Any], params: Dict[str, Any], fps: float) -> int:
    step = int(spec.get("frame_step", 4))
    if params.get("num_frames") is not None:
        raw = int(params["num_frames"])
    elif params.get("duration") is not None:
        raw = int(round(float(params["duration"]) * float(fps))) + 1
    else:
        raw = int(spec.get("default_num_frames", 81))
    if step <= 1:
        return max(1, raw)
    if raw <= step + 1:
        return step + 1
    return ((raw - 1) // step) * step + 1


def _pip_install(packages: List[str]) -> None:
    uv_bin = shutil.which("uv")
    if uv_bin:
        cmd = [uv_bin, "pip", "install", "--python", sys.executable, "--quiet"] + packages
    else:
        cmd = [sys.executable, "-m", "pip", "install", "-q"] + packages
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 and uv_bin:
        cmd = [sys.executable, "-m", "pip", "install", "-q"] + packages
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Package install failed:\n{proc.stderr[-1200:]}")
    importlib.invalidate_caches()


def _purge_modules(prefixes: Tuple[str, ...]) -> None:
    """Drop previously imported packages so newly upgraded wheels take effect in-process."""
    for mod_name in list(sys.modules.keys()):
        if any(mod_name == p or mod_name.startswith(p + ".") for p in prefixes):
            sys.modules.pop(mod_name, None)
    importlib.invalidate_caches()


def _parse_ver_tuple(ver_str: str) -> Tuple[int, ...]:
    nums: List[int] = []
    for part in ver_str.split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        if digits:
            nums.append(int(digits))
        else:
            break
    return tuple(nums)


def _hf_token() -> Optional[str]:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None


def _filter_kwargs(fn: Any, candidate_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Pass only kwargs accepted by `fn` (unless `fn` accepts **kwargs)."""
    sig = inspect.signature(fn)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if has_var_kw:
        return {k: v for k, v in candidate_kwargs.items() if v is not None}
    accepted = set(sig.parameters.keys())
    return {k: v for k, v in candidate_kwargs.items() if k in accepted and v is not None}


def _select_ltx25_profile(
    vram_gb: Optional[float],
    ram_gb: Optional[float],
    params: Dict[str, Any],
    gpu_name: Optional[str],
) -> Dict[str, str]:
    offload = str(params.get("offload_mode") or "auto").strip().lower()
    if offload in {"model_cpu", "sequential_cpu"}:
        offload = "cpu"
    quant = str(params.get("quantization") or "auto").strip().lower()
    if quant in {"bnb-4bit", "bnb-8bit"}:
        quant = "fp8-cast"
    vae = str(params.get("video_vae") or "auto").strip().lower()

    high_vram = vram_gb is not None and vram_gb >= 75.0
    low_ram = ram_gb is not None and ram_gb < 42.0
    if offload == "auto":
        offload = "none" if high_vram else ("disk" if low_ram else "cpu")
    if quant == "auto":
        quant = "none" if high_vram else "fp8-cast"
    if vae == "auto":
        vae = "conv"
    return {
        "offload_mode": offload,
        "quantization": quant,
        "video_vae": vae,
        "gpu_name": gpu_name or "unknown",
    }


def _ensure_ltx2_installed(repo_dir: str = LTX2_REPO_DIR) -> None:
    core_src = os.path.join(repo_dir, "packages", "ltx-core", "src")
    pipe_src = os.path.join(repo_dir, "packages", "ltx-pipelines", "src")
    for p in (core_src, pipe_src):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)

    needs_deps = False
    try:
        vt = _parse_ver_tuple(importlib.metadata.version("transformers"))
        if vt < (5, 8) or vt >= (5, 15):
            needs_deps = True
        import OpenImageIO  # noqa: F401
        import ltx_pipelines.distilled  # noqa: F401
    except Exception:
        needs_deps = True

    if not os.path.isdir(pipe_src):
        print(f"[colab-video-studio] Cloning {LTX2_REPO_URL} ...", flush=True)
        proc = subprocess.run(
            ["git", "clone", "--depth", "1", LTX2_REPO_URL, repo_dir],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to clone Lightricks/LTX-2: {proc.stderr[-800:]}")

    if needs_deps:
        print("[colab-video-studio] Installing LTX-2.5 dependencies...", flush=True)
        _pip_install(LTX25_PIP_DEPS)
        _purge_modules(("transformers", "huggingface_hub", "accelerate", "ltx_core", "ltx_pipelines"))

    for p in (core_src, pipe_src):
        if p not in sys.path:
            sys.path.insert(0, p)

    import torch  # type: ignore

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available in this Colab session.")
    import ltx_pipelines.distilled  # noqa: F401


def _load_ltx25(params: Dict[str, Any]) -> Dict[str, Any]:
    repo_dir = str(params.get("ltx2_repo_dir") or LTX2_REPO_DIR)
    repo_id = str(params.get("model_id") or LTX25_DEFAULT_HF_REPO)
    model_dir = str(params.get("model_dir") or LTX25_DEFAULT_MODEL_DIR)

    _ensure_ltx2_installed(repo_dir)
    runtime = _probe_runtime()
    profile = _select_ltx25_profile(
        runtime.get("vram_total_gb"),
        runtime.get("ram_total_gb"),
        params,
        runtime.get("gpu_name"),
    )

    vae_key = "video_vae_diffusion" if profile["video_vae"] == "diffusion" else "video_vae_conv"
    wanted = {
        "transformer": LTX25_WEIGHT_FILES["transformer"],
        "text_encoder": LTX25_WEIGHT_FILES["text_encoder"],
        "video_vae": LTX25_WEIGHT_FILES[vae_key],
        "audio_vae": LTX25_WEIGHT_FILES["audio_vae"],
        "spatial_upsampler": LTX25_WEIGHT_FILES["spatial_upsampler"],
    }
    _ensure_disk_headroom(min_free_gb=80.0, keep_substr="ltx")
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    from huggingface_hub import hf_hub_download  # type: ignore

    paths: Dict[str, str] = {}
    for comp, rel in wanted.items():
        local_f = os.path.join(model_dir, rel)
        if os.path.isfile(local_f):
            paths[comp] = local_f
            continue
        print(f"[colab-video-studio] Downloading {repo_id}/{rel} ...", flush=True)
        try:
            paths[comp] = hf_hub_download(
                repo_id=repo_id, filename=rel, local_dir=model_dir, token=_hf_token()
            )
        except Exception as exc:
            if any(c in str(exc) for c in ("401", "403", "GatedRepo", "gated")):
                raise RuntimeError(
                    f"Hugging Face denied access to gated repo '{repo_id}'. "
                    f"Accept the license at https://huggingface.co/{repo_id} and configure `hfToken`."
                ) from exc
            raise

    from ltx_core.loader.registry import ModelRegistry  # type: ignore
    from ltx_pipelines.distilled import DistilledPipeline  # type: ignore
    from ltx_pipelines.utils.model_paths import ModelPaths  # type: ignore
    from ltx_pipelines.utils.types import OffloadMode  # type: ignore

    quant_policy = None
    if profile["quantization"] == "fp8-cast":
        from ltx_core.quantization.fp8_cast import build_policy as build_fp8_cast  # type: ignore

        quant_policy = build_fp8_cast(paths["transformer"])
    elif profile["quantization"] == "fp8-scaled-mm":
        from ltx_core.quantization.fp8_scaled_mm import build_policy as build_fp8_mm  # type: ignore

        quant_policy = build_fp8_mm(paths["transformer"])

    offload_map = {"none": OffloadMode.NONE, "cpu": OffloadMode.CPU, "disk": OffloadMode.DISK}
    model_paths = ModelPaths.from_split(
        transformer_path=paths["transformer"],
        text_encoder_path=paths["text_encoder"],
        video_vae_path=paths["video_vae"],
        audio_vae_path=paths["audio_vae"],
    )
    registry = ModelRegistry(cache_models=True, cache_metadata=True)
    pipeline = DistilledPipeline(
        model_paths=model_paths,
        spatial_upsampler_path=paths["spatial_upsampler"],
        loras=[],
        quantization=quant_policy,
        registry=registry,
        offload_mode=offload_map[profile["offload_mode"]],
    )
    return {
        "kind": "ltx25",
        "repo_id": repo_id,
        "profile": profile,
        "pipeline": pipeline,
        "runtime": runtime,
    }


def _run_ltx25(
    bundle: Dict[str, Any],
    spec: Dict[str, Any],
    prompt: str,
    ref_image_path: Optional[str],
    last_image_path: Optional[str],
    output_path: str,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    import torch  # type: ignore
    from ltx_core.model.video_vae import AUTO_TILING  # type: ignore
    from ltx_pipelines.utils.media_io import encode_media_segments  # type: ignore
    from ltx_pipelines.utils.types import ImageConditioningInput  # type: ignore

    width, height = _resolve_dims(spec, params)
    fps = float(params.get("fps") or spec["default_fps"])
    num_frames = _resolve_frames(spec, params, fps)
    seed = int(params["seed"]) if params.get("seed") is not None else random.randint(0, 2**31 - 1)
    enhance_prompt = bool(params.get("enhance_prompt", False))
    image_strength = float(params.get("image_strength", 1.0))

    images: List[Any] = []
    if ref_image_path:
        images.append(ImageConditioningInput.at(ref_image_path, frame_idx=0, strength=image_strength))
    if last_image_path:
        images.append(
            ImageConditioningInput.at(
                last_image_path, frame_idx=max(0, num_frames - 1), strength=image_strength
            )
        )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        chunks, actual_frames, _ = bundle["pipeline"].stream_chunks(
            prompt=prompt,
            seed=seed,
            height=height,
            width=width,
            num_frames=num_frames,
            frame_rate=fps,
            images=images,
            tiling_config=AUTO_TILING,
            enhance_prompt=enhance_prompt,
        )
        encode_media_segments(chunks, fps=fps, output_path=output_path, video_chunks_number=None)

    return {
        "model": bundle["repo_id"],
        "mode": "flf2v" if (ref_image_path and last_image_path) else ("i2v" if ref_image_path else "t2v"),
        "has_audio": True,
        "width": width,
        "height": height,
        "num_frames": int(actual_frames),
        "fps": fps,
        "duration_seconds": round(int(actual_frames) / fps, 2),
        "seed": seed,
        "profile": bundle["profile"],
    }


def _ensure_diffusers_video(needed_class: Optional[str] = None, need_bnb: bool = False) -> None:
    pkgs_missing = any(
        importlib.util.find_spec(pkg) is None
        for pkg in ("diffusers", "transformers", "accelerate", "imageio", "ftfy", "sentencepiece", "av", "google.protobuf")
    )
    if not pkgs_missing:
        try:
            pb_ver = _parse_ver_tuple(importlib.metadata.version("protobuf"))
            if pb_ver < (7, 36, 1):
                pkgs_missing = True
        except Exception:
            pass
    if pkgs_missing:
        print("[colab-video-studio] Installing Diffusers video dependencies...", flush=True)
        _pip_install(DIFFUSERS_VIDEO_PIP_DEPS)
        _purge_modules(("diffusers", "transformers", "huggingface_hub", "accelerate", "ftfy", "google.protobuf", "sentencepiece"))

    if need_bnb and importlib.util.find_spec("bitsandbytes") is None:
        _pip_install(["bitsandbytes>=0.45.0"])
        _purge_modules(("bitsandbytes", "diffusers", "transformers"))

    if needed_class:
        import diffusers  # type: ignore

        if not hasattr(diffusers, needed_class):
            print(
                f"[colab-video-studio] Upgrading diffusers from git main for `{needed_class}`...",
                flush=True,
            )
            _pip_install(["git+https://github.com/huggingface/diffusers.git"])
            _purge_modules(("diffusers",))
            import diffusers  # type: ignore  # noqa: F401


def _resolve_torch_dtype(dtype_pref: str, runtime: Dict[str, Any]) -> Any:
    import torch  # type: ignore

    pref = (dtype_pref or "auto").strip().lower()
    if pref == "float16":
        return torch.float16
    if pref == "bfloat16":
        return torch.bfloat16
    # Use bfloat16 on Ampere+ (cc >= 8.0: A100/H100/L4), float16 fallback on Turing (T4 cc 7.5)
    cc = runtime.get("cuda_cc")
    if isinstance(cc, str) and cc:
        try:
            major = int(cc.split(".")[0])
            if major < 8:
                return torch.float16
        except Exception:
            pass
    return torch.bfloat16


def _prune_orphaned_hf_blobs(hub_dir: Path) -> None:
    """Reclaim unreferenced blobs in huggingface_hub >= 1.x shared hub/blobs/ cache."""
    shared_blobs = hub_dir / "blobs"
    if not shared_blobs.is_dir():
        return
    referenced: set[str] = set()
    for repo_dir in hub_dir.glob("models--*"):
        if not repo_dir.is_dir():
            continue
        for root, _dirs, files in os.walk(repo_dir):
            for fn in files:
                p = os.path.join(root, fn)
                try:
                    if os.path.islink(p):
                        referenced.add(os.path.realpath(p))
                except Exception:
                    continue
    for root, _dirs, files in os.walk(shared_blobs):
        for fn in files:
            fp = os.path.join(root, fn)
            try:
                if os.path.realpath(fp) not in referenced:
                    os.unlink(fp)
            except Exception:
                continue


def _ensure_disk_headroom(min_free_gb: float = 85.0, keep_substr: str = "") -> None:
    """Prune oldest Hugging Face hub model caches (incl. HF 1.x shared hub/blobs) when Colab disk runs low."""
    target = "/content" if os.path.isdir("/content") else "."
    try:
        free_gb = shutil.disk_usage(target).free / (1024**3)
    except Exception:
        return
    if free_gb >= min_free_gb:
        return

    hub_dir = Path(os.environ.get("HF_HUB_CACHE") or (Path.home() / ".cache" / "huggingface" / "hub"))
    candidates: List[Path] = []
    if hub_dir.is_dir():
        for item in hub_dir.glob("models--*"):
            if keep_substr and keep_substr.lower() in item.name.lower():
                continue
            candidates.append(item)
    ltx_dir = Path(LTX25_DEFAULT_MODEL_DIR)
    if ltx_dir.is_dir() and "ltx" not in keep_substr.lower():
        candidates.append(ltx_dir)

    candidates.sort(key=lambda p: p.stat().st_mtime)
    for victim in candidates:
        try:
            print(
                f"[colab-video-studio] Low disk ({free_gb:.1f} GB free < {min_free_gb:.0f} GB); pruning cached weights: {victim}",
                flush=True,
            )
            shutil.rmtree(victim, ignore_errors=True)
            _prune_orphaned_hf_blobs(hub_dir)
            free_gb = shutil.disk_usage(target).free / (1024**3)
            if free_gb >= min_free_gb:
                break
        except Exception:
            continue

    if free_gb < min_free_gb and hub_dir.is_dir():
        _prune_orphaned_hf_blobs(hub_dir)
        xet_dir = hub_dir.parent / "xet"
        if xet_dir.is_dir():
            shutil.rmtree(xet_dir, ignore_errors=True)


def _apply_video_memory_opts(
    pipe: Any,
    runtime: Dict[str, Any],
    params: Dict[str, Any],
    model_key: str = "",
    quant: str = "none",
) -> Dict[str, Any]:
    vram = runtime.get("vram_total_gb") or 16.0
    heavy_14b = model_key in {"wan-2.2-t2v-14b", "wan-2.2-i2v-14b", "wan-2.1-i2v-14b", "hunyuan-video"}
    is_quantized = quant in {"bnb-4bit", "bnb-8bit"}
    offload = str(params.get("offload_mode") or "auto").strip().lower()
    if offload == "auto":
        if is_quantized:
            offload = "none" if vram >= 75.0 else "model_cpu"
        elif heavy_14b:
            if vram >= 36.0:
                offload = "model_cpu"
            else:
                offload = "sequential_cpu"
        elif vram >= 75.0:
            offload = "none"
        elif vram >= 22.0:
            offload = "model_cpu"
        else:
            offload = "sequential_cpu"

    if offload == "none":
        pipe.to("cuda")
    elif offload == "model_cpu" and hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload()
    elif hasattr(pipe, "enable_sequential_cpu_offload"):
        pipe.enable_sequential_cpu_offload()
    elif hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")

    vae_tiling = bool(params.get("vae_tiling", vram < 75.0))
    vae_slicing = bool(params.get("vae_slicing", vram < 75.0))
    if hasattr(pipe, "vae") and pipe.vae is not None:
        if vae_tiling and hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()
        if vae_slicing and hasattr(pipe.vae, "enable_slicing"):
            pipe.vae.enable_slicing()

    return {
        "offload_mode": offload,
        "vae_tiling": vae_tiling,
        "vae_slicing": vae_slicing,
        "gpu_name": runtime.get("gpu_name") or "unknown",
    }


def _load_diffusers_video(
    model_key: str,
    spec: Dict[str, Any],
    params: Dict[str, Any],
    is_i2v: bool,
) -> Dict[str, Any]:
    family = spec["family"]
    repo_id = str(params.get("model_id") or spec.get("repo_id") or "").strip()
    if not repo_id:
        raise ValueError("`model_id` is required when model='custom'.")

    runtime = _probe_runtime()
    vram = runtime.get("vram_total_gb") or 16.0
    heavy_14b = model_key in {"wan-2.2-t2v-14b", "wan-2.2-i2v-14b", "wan-2.1-i2v-14b", "hunyuan-video"}
    quant = str(params.get("quantization") or "auto").strip().lower()
    if quant == "auto":
        # Auto-enable NF4 4-bit transformer quantization for 13B/14B models on <=26 GB GPUs (L4/T4)
        # so they fit in VRAM with model_cpu offload (~15x faster than bf16 sequential_cpu offload).
        quant = "bnb-4bit" if (heavy_14b and vram <= 26.0) else "none"
    need_bnb = quant in {"bnb-4bit", "bnb-8bit"}

    needed_cls: Optional[str] = None
    if family == "wan":
        needed_cls = "WanImageToVideoPipeline" if is_i2v else "WanPipeline"
    elif family == "hunyuan":
        needed_cls = "HunyuanVideoPipeline"
    elif family == "cogvideox":
        needed_cls = "CogVideoXImageToVideoPipeline" if is_i2v else "CogVideoXPipeline"

    _ensure_diffusers_video(needed_class=needed_cls, need_bnb=need_bnb)

    import diffusers  # type: ignore
    import torch  # type: ignore

    runtime = _probe_runtime()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available in this Colab session.")

    torch_dtype = _resolve_torch_dtype(str(params.get("dtype") or "auto"), runtime)
    load_kwargs: Dict[str, Any] = {"torch_dtype": torch_dtype}
    token = _hf_token()
    if token:
        load_kwargs["token"] = token
    if params.get("model_dir"):
        load_kwargs["cache_dir"] = str(params["model_dir"])

    if need_bnb:
        try:
            from diffusers.quantizers import PipelineQuantizationConfig  # type: ignore

            q_kwargs: Dict[str, Any] = (
                {
                    "load_in_4bit": True,
                    "bnb_4bit_quant_type": "nf4",
                    "bnb_4bit_compute_dtype": torch_dtype,
                }
                if quant == "bnb-4bit"
                else {"load_in_8bit": True}
            )
            comps = (
                ["transformer", "transformer_2"]
                if model_key in {"wan-2.2-t2v-14b", "wan-2.2-i2v-14b"}
                else ["transformer"]
            )
            load_kwargs["quantization_config"] = PipelineQuantizationConfig(
                quant_backend="bitsandbytes_4bit" if quant == "bnb-4bit" else "bitsandbytes_8bit",
                quant_kwargs=q_kwargs,
                components_to_quantize=comps,
            )
        except Exception as exc:
            print(
                f"[colab-video-studio] PipelineQuantizationConfig unavailable ({exc}); proceeding without quantization.",
                flush=True,
            )
            quant = "none"

    # Wan models require float32 AutoencoderKLWan for clean artifact-free color decoding
    if family == "wan" and hasattr(diffusers, "AutoencoderKLWan"):
        vae_kw = {"subfolder": "vae", "torch_dtype": torch.float32}
        if token:
            vae_kw["token"] = token
        try:
            load_kwargs["vae"] = diffusers.AutoencoderKLWan.from_pretrained(repo_id, **vae_kw)
        except Exception:
            pass

    cls = getattr(diffusers, needed_cls, None) if needed_cls else None
    if cls is None:
        cls = diffusers.DiffusionPipeline

    _ensure_disk_headroom(min_free_gb=90.0, keep_substr=repo_id.replace("/", "--"))
    print(f"[colab-video-studio] Loading {cls.__name__} from {repo_id} ({torch_dtype})...", flush=True)
    try:
        pipe = cls.from_pretrained(repo_id, **load_kwargs)
    except Exception as first_exc:
        if any(tok in str(first_exc) for tok in ("expand_timesteps", "unexpected keyword", "boundary_ratio")):
            print(
                f"[colab-video-studio] Installed diffusers lacks support for {repo_id} ({first_exc}); "
                "upgrading diffusers from GitHub main and retrying...",
                flush=True,
            )
            _pip_install(["git+https://github.com/huggingface/diffusers.git"])
            _purge_modules(("diffusers",))
            import diffusers  # type: ignore

            cls = getattr(diffusers, needed_cls, None) if needed_cls else diffusers.DiffusionPipeline
            if cls is None:
                cls = diffusers.DiffusionPipeline
            if family == "wan" and hasattr(diffusers, "AutoencoderKLWan"):
                vae_kw = {"subfolder": "vae", "torch_dtype": torch.float32}
                if token:
                    vae_kw["token"] = token
                try:
                    load_kwargs["vae"] = diffusers.AutoencoderKLWan.from_pretrained(repo_id, **vae_kw)
                except Exception:
                    pass
            pipe = cls.from_pretrained(repo_id, **load_kwargs)
        elif cls is not diffusers.DiffusionPipeline:
            pipe = diffusers.DiffusionPipeline.from_pretrained(repo_id, **load_kwargs)
        else:
            raise

    # Optional flow_shift for Wan UniPCMultistepScheduler
    flow_shift = params.get("flow_shift")
    if family == "wan" and flow_shift is not None and hasattr(diffusers, "UniPCMultistepScheduler"):
        try:
            pipe.scheduler = diffusers.UniPCMultistepScheduler.from_config(
                pipe.scheduler.config, flow_shift=float(flow_shift)
            )
        except Exception:
            pass

    # Optional LoRA loading
    lora_path = params.get("lora_path")
    if lora_path and hasattr(pipe, "load_lora_weights"):
        lora_kw: Dict[str, Any] = {}
        if params.get("lora_weight_name"):
            lora_kw["weight_name"] = str(params["lora_weight_name"])
        if token:
            lora_kw["token"] = token
        pipe.load_lora_weights(str(lora_path), **lora_kw)
        if params.get("lora_scale") is not None and hasattr(pipe, "fuse_lora"):
            pipe.fuse_lora(lora_scale=float(params["lora_scale"]))

    profile = _apply_video_memory_opts(pipe, runtime, params, model_key=model_key, quant=quant)
    profile["dtype"] = str(torch_dtype).replace("torch.", "")
    profile["quantization"] = quant
    profile["pipeline_class"] = pipe.__class__.__name__

    return {
        "kind": "diffusers",
        "model_key": model_key,
        "repo_id": repo_id,
        "pipeline": pipe,
        "profile": profile,
        "runtime": runtime,
    }


def _run_diffusers_video(
    bundle: Dict[str, Any],
    spec: Dict[str, Any],
    prompt: str,
    ref_image_path: Optional[str],
    last_image_path: Optional[str],
    output_path: str,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    import torch  # type: ignore
    from diffusers.utils import export_to_video, load_image  # type: ignore

    pipe = bundle["pipeline"]
    width, height = _resolve_dims(spec, params)
    fps = int(round(float(params.get("fps") or spec["default_fps"])))
    num_frames = _resolve_frames(spec, params, float(fps))
    steps = int(params.get("steps") or spec.get("default_steps", 35))
    guidance = (
        float(params["guidance_scale"])
        if params.get("guidance_scale") is not None
        else float(spec.get("default_guidance", 5.0))
    )
    seed = int(params["seed"]) if params.get("seed") is not None else random.randint(0, 2**31 - 1)
    gen = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(seed)

    candidate: Dict[str, Any] = {
        "prompt": prompt,
        "negative_prompt": params.get("negative_prompt"),
        "width": width,
        "height": height,
        "num_frames": num_frames,
        "num_inference_steps": steps,
        "guidance_scale": guidance,
        "guidance_scale_2": (
            float(params["guidance_scale_2"]) if params.get("guidance_scale_2") is not None else None
        ),
        "embedded_guidance_scale": (
            float(params["embedded_guidance_scale"])
            if params.get("embedded_guidance_scale") is not None
            else None
        ),
        "use_dynamic_cfg": params.get("use_dynamic_cfg"),
        "generator": gen,
        "num_videos_per_prompt": 1,
    }

    if ref_image_path:
        img = load_image(ref_image_path).convert("RGB").resize((width, height))
        candidate["image"] = img
    if last_image_path:
        candidate["last_image"] = load_image(last_image_path).convert("RGB").resize((width, height))

    extra = params.get("extra_params")
    if isinstance(extra, dict):
        candidate.update(extra)

    call_kwargs = _filter_kwargs(pipe.__call__, candidate)
    print(
        f"[colab-video-studio] Running {pipe.__class__.__name__}: "
        f"{width}x{height}, {num_frames}f @ {fps}fps, steps={steps}, cfg={guidance}, seed={seed}",
        flush=True,
    )
    with torch.inference_mode():
        out = pipe(**call_kwargs)

    frames = out.frames[0] if hasattr(out, "frames") else out[0]
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    export_to_video(frames, output_path, fps=fps)

    return {
        "model": bundle["repo_id"],
        "pipeline_class": pipe.__class__.__name__,
        "mode": "flf2v" if (ref_image_path and last_image_path) else ("i2v" if ref_image_path else "t2v"),
        "has_audio": False,
        "width": width,
        "height": height,
        "num_frames": len(frames) if hasattr(frames, "__len__") else num_frames,
        "fps": fps,
        "duration_seconds": round((len(frames) if hasattr(frames, "__len__") else num_frames) / max(1, fps), 2),
        "steps": steps,
        "guidance_scale": guidance,
        "seed": seed,
        "profile": bundle["profile"],
    }


def _run_demo_video(
    spec: Dict[str, Any],
    prompt: str,
    ref_image_path: Optional[str],
    output_path: str,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    width, height = _resolve_dims(spec, params)
    fps = int(round(float(params.get("fps") or 24)))
    dur = float(params.get("duration") or 2.0)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        if ref_image_path and os.path.isfile(ref_image_path):
            cmd = [
                ffmpeg, "-y", "-loop", "1", "-i", ref_image_path, "-t", f"{dur:.2f}",
                "-vf", f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=#101828,setsar=1",
                "-r", str(fps), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", output_path,
            ]
        else:
            cmd = [
                ffmpeg, "-y", "-f", "lavfi", "-i", f"testsrc2=size={width}x{height}:rate={fps}:duration={dur:.2f}",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", output_path,
            ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg demo synthesis failed: {proc.stderr[-500:]}")
    else:
        # Minimal valid MP4 header bytes fallback when ffmpeg is absent in unit test env
        Path(output_path).write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")
    return {
        "model": "builtin/demo",
        "mode": "i2v" if ref_image_path else "t2v",
        "has_audio": False,
        "width": width,
        "height": height,
        "fps": fps,
        "duration_seconds": dur,
    }


class _Heartbeat:
    def __init__(self, label: str, interval_sec: float = 20.0) -> None:
        self.label = label
        self.interval_sec = interval_sec
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._start = 0.0

    def __enter__(self) -> "_Heartbeat":
        self._start = time.time()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(self.interval_sec):
            print(
                f"[colab-video-studio] {self.label} in progress... ({int(time.time() - self._start)}s)",
                flush=True,
            )

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


def _get_or_load(
    model_key: str, params: Dict[str, Any], is_i2v: bool, reload_model: bool
) -> Tuple[Any, bool]:
    spec = MODEL_SPECS.get(model_key)
    if spec is None:
        raise ValueError(f"Unknown video model '{model_key}'.")

    repo_id = str(params.get("model_id") or spec.get("repo_id") or "")
    cache_key = "|".join(
        [
            model_key,
            repo_id,
            "i2v" if is_i2v else "t2v",
            str(params.get("offload_mode") or "auto"),
            str(params.get("quantization") or "auto"),
            str(params.get("dtype") or "auto"),
            str(params.get("lora_path") or ""),
        ]
    )
    cache = _get_cache()
    if reload_model and cache_key in cache:
        clear_model_cache()
    if cache_key in cache:
        return cache[cache_key], True

    # Evict other heavy models from RAM/VRAM before loading a new model family
    if cache:
        clear_model_cache()

    with _Heartbeat(f"loading {model_key}"):
        if spec["family"] == "demo":
            bundle = {"kind": "demo", "runtime": _probe_runtime()}
        elif spec["family"] == "ltx25":
            bundle = _load_ltx25(params)
        else:
            bundle = _load_diffusers_video(model_key, spec, params, is_i2v=is_i2v)
    cache[cache_key] = bundle
    return bundle, False


def _materialize_remote_url(value: Optional[str], label: str, jid: str) -> Optional[str]:
    if not value or not str(value).strip():
        return None
    raw = str(value).strip()
    if not raw.lower().startswith(("http://", "https://")):
        return raw
    root = os.environ.get("COLAB_VIDEO_REMOTE_ROOT") or "/content/colab_video_studio_worker"
    in_dir = Path(root) / "inputs"
    in_dir.mkdir(parents=True, exist_ok=True)
    ct_map = {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/jpg": ".jpg",
        "image/webp": ".webp",
        "image/bmp": ".bmp",
        "image/tiff": ".tiff",
    }
    valid_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
    last_exc: Optional[Exception] = None
    data = b""
    ctype = ""
    for attempt in range(4):
        req = urllib.request.Request(raw, headers={"User-Agent": "colab-video-studio/1.3.0"})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
                ctype = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(1.5 * (attempt + 1))
    if last_exc is not None:
        raise RuntimeError(f"Colab worker failed to download {label} URL: {last_exc}") from last_exc
    if not data:
        raise RuntimeError(f"Colab worker downloaded empty {label} URL.")
    ext = Path(urllib.parse.urlparse(raw).path).suffix.lower()
    if ext not in valid_exts:
        ext = ct_map.get(ctype, ".png")
    dest = in_dir / f"{label}_{jid}{ext}"
    dest.write_bytes(data)
    print(f"[colab-video-studio] Downloaded {label} directly on Colab ({len(data)} bytes) -> {dest}", flush=True)
    return str(dest)


# =============================================================================
# In-VM Post-Processing: Real-ESRGAN (spandrel), RIFE v4.25, QC Strip & Last Frame
# =============================================================================
def _remote_weights_dir() -> Path:
    root = os.environ.get("COLAB_VIDEO_REMOTE_ROOT") or "/content/colab_video_studio_worker"
    d = Path(root) / "weights"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _pip_install_keep_core(packages: List[str]) -> None:
    """Install lightweight post-processing deps without touching installed torch/transformers/diffusers."""
    lines: List[str] = []
    for pkg in ("torch", "torchvision", "torchaudio", "transformers", "diffusers", "accelerate", "huggingface-hub", "numpy"):
        try:
            ver = importlib.metadata.version(pkg)
            if ver:
                lines.append(f"{pkg}=={ver}")
        except Exception:
            continue
    constraints_path: Optional[str] = None
    extra: List[str] = []
    if lines:
        fd, constraints_path = tempfile.mkstemp(prefix="video_post_constraints_", suffix=".txt")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        extra = ["-c", constraints_path]

    uv_bin = shutil.which("uv")
    try:
        cmd = (
            [uv_bin, "pip", "install", "--python", sys.executable, "--quiet"] + extra + packages
            if uv_bin
            else [sys.executable, "-m", "pip", "install", "-q"] + extra + packages
        )
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 and constraints_path:
            # Fallback to --no-deps for pure-PyTorch helpers like spandrel so core stack stays untouched
            cmd2 = (
                [uv_bin, "pip", "install", "--python", sys.executable, "--quiet", "--no-deps"] + packages
                if uv_bin
                else [sys.executable, "-m", "pip", "install", "-q", "--no-deps"] + packages
            )
            proc = subprocess.run(cmd2, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Post-processing package install failed:\n{proc.stderr[-1000:]}")
    finally:
        if constraints_path:
            try:
                os.unlink(constraints_path)
            except OSError:
                pass
    importlib.invalidate_caches()


def _download_weight(url: str, dest: Path, label: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 1024:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[colab-video-studio] Downloading {url} -> {dest}", flush=True)
    with _Heartbeat(label, interval_sec=15.0):
        req = urllib.request.Request(url, headers={"User-Agent": "colab-video-studio/1.3.0"})
        with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as fh:
            shutil.copyfileobj(resp, fh, length=1024 * 1024)
    if not tmp.is_file() or tmp.stat().st_size < 1024:
        raise RuntimeError(f"Downloaded weight file is empty: {url}")
    os.replace(tmp, dest)
    return dest


def _probe_video_info(video_path: str) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "width": 0,
        "height": 0,
        "fps": 24.0,
        "frame_count": 0,
        "duration": 0.0,
        "has_audio": False,
    }
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        proc = subprocess.run(
            [ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", video_path],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            try:
                data = json.loads(proc.stdout)
                for st in data.get("streams") or []:
                    if st.get("codec_type") == "video" and not info["width"]:
                        info["width"] = int(st.get("width") or 0)
                        info["height"] = int(st.get("height") or 0)
                        rate = str(st.get("r_frame_rate") or st.get("avg_frame_rate") or "24/1")
                        if "/" in rate:
                            n, d = rate.split("/", 1)
                            info["fps"] = float(n) / max(1.0, float(d))
                        else:
                            info["fps"] = float(rate)
                        if st.get("nb_frames") and str(st["nb_frames"]).isdigit():
                            info["frame_count"] = int(st["nb_frames"])
                    elif st.get("codec_type") == "audio":
                        info["has_audio"] = True
                fmt = data.get("format") or {}
                if fmt.get("duration"):
                    info["duration"] = float(fmt["duration"])
            except Exception:
                pass
    if info["width"] == 0:
        try:
            import cv2  # type: ignore

            cap = cv2.VideoCapture(video_path)
            if cap.isOpened():
                info["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                info["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
                info["fps"] = fps if fps > 0 else 24.0
                info["frame_count"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()
        except Exception:
            pass
    if info["duration"] <= 0 and info["frame_count"] > 0 and info["fps"] > 0:
        info["duration"] = info["frame_count"] / info["fps"]
    return info


def _encode_frames_to_mp4(
    frame_iter: Iterator[Any],
    width: int,
    height: int,
    fps: float,
    output_path: str,
    *,
    crf: int = 17,
    audio_source: Optional[str] = None,
) -> Tuple[str, int, int, int]:
    """Stream RGB uint8 numpy frames directly into ffmpeg H.264 MP4 while preserving original audio."""
    import numpy as np  # type: ignore

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("`ffmpeg` is required to encode post-processed MP4 videos.")

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    enc_w = width - (width % 2)
    enc_h = height - (height % 2)
    if enc_w <= 0 or enc_h <= 0:
        raise ValueError(f"Invalid video dimensions: {width}x{height}")

    has_audio = bool(audio_source and _probe_video_info(audio_source).get("has_audio"))
    cmd = [
        ffmpeg, "-y", "-v", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{enc_w}x{enc_h}", "-r", f"{fps:.4f}",
        "-i", "pipe:0",
    ]
    if has_audio and audio_source:
        cmd.extend(["-i", audio_source, "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-b:a", "192k", "-shortest"])
    cmd.extend([
        "-c:v", "libx264", "-preset", "medium", "-crf", str(max(0, min(51, int(crf)))),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_p),
    ])

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    written = 0
    try:
        for frame in frame_iter:
            arr = np.asarray(frame, dtype=np.uint8)
            if arr.ndim == 2:
                arr = np.stack([arr, arr, arr], axis=-1)
            elif arr.shape[2] == 4:
                arr = arr[:, :, :3]
            if arr.shape[0] != enc_h or arr.shape[1] != enc_w:
                arr = arr[:enc_h, :enc_w, :]
            proc.stdin.write(np.ascontiguousarray(arr).tobytes())
            written += 1
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
    stderr_bytes = proc.stderr.read() if proc.stderr else b""
    rc = proc.wait()
    if rc != 0 or not out_p.is_file():
        raise RuntimeError(f"ffmpeg post-process encode failed (rc={rc}): {stderr_bytes.decode('utf-8', 'replace')[-800:]}")
    return str(out_p), enc_w, enc_h, written


def _tiled_sr_rgb(
    img_rgb_u8: Any,
    *,
    infer_tile_fn: Any,
    native_scale: int,
    tile_size: int = 512,
    tile_pad: int = 32,
) -> Any:
    import numpy as np  # type: ignore

    h, w, _ = img_rgb_u8.shape
    out_h, out_w = h * native_scale, w * native_scale
    if h <= tile_size and w <= tile_size:
        res = infer_tile_fn(img_rgb_u8)
        return res[:out_h, :out_w, :]

    output = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    tiles_x = math.ceil(w / tile_size)
    tiles_y = math.ceil(h / tile_size)
    for y in range(tiles_y):
        for x in range(tiles_x):
            in_x0 = x * tile_size
            in_x1 = min(in_x0 + tile_size, w)
            in_y0 = y * tile_size
            in_y1 = min(in_y0 + tile_size, h)
            pad_x0 = max(in_x0 - tile_pad, 0)
            pad_x1 = min(in_x1 + tile_pad, w)
            pad_y0 = max(in_y0 - tile_pad, 0)
            pad_y1 = min(in_y1 + tile_pad, h)

            tile_out = infer_tile_fn(img_rgb_u8[pad_y0:pad_y1, pad_x0:pad_x1, :])
            cx0 = (in_x0 - pad_x0) * native_scale
            cx1 = (in_x1 - pad_x0) * native_scale
            cy0 = (in_y0 - pad_y0) * native_scale
            cy1 = (in_y1 - pad_y0) * native_scale
            output[in_y0 * native_scale : in_y1 * native_scale, in_x0 * native_scale : in_x1 * native_scale, :] = (
                tile_out[cy0:cy1, cx0:cx1, :]
            )
    return output


def _build_rife_v425(weight_path: Path, device: Any, dtype: Any) -> Any:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore

    def _warp(ten_input: Any, ten_flow: Any, ten_flow_div: Any, backwarp_grid: Any) -> Any:
        orig_dtype = ten_input.dtype
        ten_in_f = ten_input.to(torch.float32)
        ten_fl_f = ten_flow.to(torch.float32)
        flow_norm = torch.cat([ten_fl_f[:, 0:1] / ten_flow_div[0], ten_fl_f[:, 1:2] / ten_flow_div[1]], dim=1)
        g = (backwarp_grid + flow_norm).permute(0, 2, 3, 1)
        return F.grid_sample(
            input=ten_in_f, grid=g, mode="bilinear", padding_mode="border", align_corners=True
        ).to(orig_dtype)

    def _conv(in_planes: int, out_planes: int, kernel_size: int = 3, stride: int = 1, padding: int = 1, dilation: int = 1):
        return nn.Sequential(
            nn.Conv2d(in_planes, out_planes, kernel_size, stride, padding, dilation, bias=True),
            nn.LeakyReLU(0.2, True),
        )

    class Head(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cnn0 = nn.Conv2d(3, 16, 3, 2, 1)
            self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1)
            self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1)
            self.cnn3 = nn.ConvTranspose2d(16, 4, 4, 2, 1)
            self.relu = nn.LeakyReLU(0.2, True)

        def forward(self, x: Any) -> Any:
            x = x.clamp(0.0, 1.0)
            x = self.relu(self.cnn0(x))
            x = self.relu(self.cnn1(x))
            x = self.relu(self.cnn2(x))
            return self.cnn3(x)

    class ResConv(nn.Module):
        def __init__(self, c: int, dilation: int = 1) -> None:
            super().__init__()
            self.conv = nn.Conv2d(c, c, 3, 1, dilation, dilation=dilation, groups=1)
            self.beta = nn.Parameter(torch.ones((1, c, 1, 1)), requires_grad=True)
            self.relu = nn.LeakyReLU(0.2, True)

        def forward(self, x: Any) -> Any:
            return self.relu(self.conv(x) * self.beta + x)

    class IFBlock(nn.Module):
        def __init__(self, in_planes: int, c: int = 64) -> None:
            super().__init__()
            self.conv0 = nn.Sequential(_conv(in_planes, c // 2, 3, 2, 1), _conv(c // 2, c, 3, 2, 1))
            self.convblock = nn.Sequential(*(ResConv(c) for _ in range(8)))
            self.lastconv = nn.Sequential(nn.ConvTranspose2d(c, 4 * 13, 4, 2, 1), nn.PixelShuffle(2))

        def forward(self, x: Any, flow: Any = None, scale: float = 1.0) -> Tuple[Any, Any, Any]:
            x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
            if flow is not None:
                flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False) / scale
                x = torch.cat((x, flow), dim=1)
            feat = self.convblock(self.conv0(x))
            tmp = F.interpolate(self.lastconv(feat), scale_factor=scale, mode="bilinear", align_corners=False)
            return tmp[:, :4] * scale, tmp[:, 4:5], tmp[:, 5:]

    class IFNetV425(nn.Module):
        def __init__(self, scale: float = 1.0) -> None:
            super().__init__()
            self.block0 = IFBlock(7 + 8, c=192)
            self.block1 = IFBlock(8 + 4 + 8 + 8, c=128)
            self.block2 = IFBlock(8 + 4 + 8 + 8, c=96)
            self.block3 = IFBlock(8 + 4 + 8 + 8, c=64)
            self.block4 = IFBlock(8 + 4 + 8 + 8, c=32)
            self.encode = Head()
            self.scale_list = [16.0 / scale, 8.0 / scale, 4.0 / scale, 2.0 / scale, 1.0 / scale]

        def forward(
            self, img0: Any, img1: Any, timestep: Any, ten_flow_div: Any, backwarp_grid: Any, f0: Any, f1: Any
        ) -> Any:
            img0 = img0.clamp(0.0, 1.0)
            img1 = img1.clamp(0.0, 1.0)
            warped_img0, warped_img1 = img0, img1
            flow = None
            mask = None
            feat = None
            for i, blk in enumerate((self.block0, self.block1, self.block2, self.block3, self.block4)):
                if flow is None:
                    flow, mask, feat = blk(
                        torch.cat((img0, img1, f0, f1, timestep), dim=1), None, scale=self.scale_list[i]
                    )
                else:
                    wf0 = _warp(f0, flow[:, :2], ten_flow_div, backwarp_grid)
                    wf1 = _warp(f1, flow[:, 2:4], ten_flow_div, backwarp_grid)
                    fd, m0, feat = blk(
                        torch.cat((warped_img0, warped_img1, wf0, wf1, timestep, mask, feat), dim=1),
                        flow,
                        scale=self.scale_list[i],
                    )
                    mask = m0
                    flow = flow + fd
                warped_img0 = _warp(img0, flow[:, :2], ten_flow_div, backwarp_grid)
                warped_img1 = _warp(img1, flow[:, 2:4], ten_flow_div, backwarp_grid)
            mask = torch.sigmoid(mask)
            return warped_img0 * mask + warped_img1 * (1.0 - mask)

    raw_sd = torch.load(str(weight_path), map_location="cpu", weights_only=False)
    sd = {k.replace("module.", ""): v for k, v in raw_sd.items()}
    flownet = IFNetV425(scale=1.0)
    flownet.load_state_dict(sd, strict=False)
    flownet.eval().to(device=device, dtype=dtype)
    return flownet


def _select_upscale_model(params: Dict[str, Any], scale: float) -> str:
    raw = str(params.get("upscale_model") or "").strip().lower().replace("_", "-")
    if raw:
        if raw not in POST_SR_SPECS:
            raise ValueError(f"Unsupported upscale_model '{raw}'. Valid options: {', '.join(POST_SR_SPECS)}.")
        return raw
    return "realesrgan-x2" if scale <= 2.2 else "realesrgan-x4"


def _resolve_post_options(params: Dict[str, Any]) -> Dict[str, Any]:
    upscale_scale: Optional[float] = None
    if params.get("upscale_scale") is not None:
        val = float(params["upscale_scale"])
        if val > 1.001:
            upscale_scale = max(1.0, min(4.0, val))
    elif bool(params.get("upscale_2x", False)):
        upscale_scale = 2.0

    upscale_model = _select_upscale_model(params, upscale_scale) if upscale_scale is not None else None
    upscale_tile_size = max(256, min(1024, int(params.get("upscale_tile_size") or 512)))

    rife_target_fps: Optional[float] = None
    rife_multiplier: Optional[float] = None
    if params.get("rife_target_fps") is not None:
        tfps = float(params["rife_target_fps"])
        if tfps > 0:
            rife_target_fps = max(1.0, min(120.0, tfps))
    elif params.get("rife_multiplier") is not None:
        mult = float(params["rife_multiplier"])
        if mult > 1.001:
            rife_multiplier = max(1.0, min(8.0, mult))
    elif bool(params.get("rife_2x", False)):
        rife_multiplier = 2.0

    post_crf = max(0, min(51, int(params.get("post_crf") if params.get("post_crf") is not None else 17)))
    qc_strip = bool(params.get("qc_strip", False))
    qc_frames = max(2, min(16, int(params.get("qc_frames") or 6)))
    save_last_frame = bool(params.get("save_last_frame", False))

    return {
        "upscale_scale": upscale_scale,
        "upscale_model": upscale_model,
        "upscale_tile_size": upscale_tile_size,
        "rife_target_fps": rife_target_fps,
        "rife_multiplier": rife_multiplier,
        "post_crf": post_crf,
        "qc_strip": qc_strip,
        "qc_frames": qc_frames,
        "save_last_frame": save_last_frame,
    }


def _run_in_vm_upscale(
    src_video: str,
    dst_video: str,
    *,
    audio_source: str,
    scale: float,
    model_key: str,
    tile_size: int = 512,
    crf: int = 17,
    is_demo: bool = False,
    fallback_width: Optional[int] = None,
    fallback_height: Optional[int] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    vi = _probe_video_info(src_video)
    iw = vi["width"] or int(fallback_width or 384)
    ih = vi["height"] or int(fallback_height or 640)
    target_w = max(2, int(round(iw * scale)))
    target_h = max(2, int(round(ih * scale)))
    target_w -= target_w % 2
    target_h -= target_h % 2

    if is_demo:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg and vi["width"] > 0:
            cmd = [
                ffmpeg, "-y", "-v", "error", "-i", src_video,
                "-vf", f"scale={target_w}:{target_h}:flags=lanczos",
                "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart",
                dst_video,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode == 0 and os.path.isfile(dst_video):
                return {
                    "model": f"{model_key} (demo)",
                    "scale": scale,
                    "input_width": iw,
                    "input_height": ih,
                    "width": target_w,
                    "height": target_h,
                    "elapsed_seconds": round(time.time() - t0, 3),
                }
        shutil.copy2(src_video, dst_video)
        return {
            "model": f"{model_key} (demo)",
            "scale": scale,
            "input_width": iw,
            "input_height": ih,
            "width": target_w,
            "height": target_h,
            "elapsed_seconds": round(time.time() - t0, 3),
        }

    if importlib.util.find_spec("spandrel") is None:
        _pip_install_keep_core(["spandrel>=0.4.2"])
    if importlib.util.find_spec("cv2") is None:
        _pip_install_keep_core(["opencv-python-headless>=4.9.0"])

    import cv2  # type: ignore
    import numpy as np  # type: ignore
    import spandrel  # type: ignore
    import torch  # type: ignore

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    spec = POST_SR_SPECS[model_key]
    weight_path = _remote_weights_dir() / str(spec["weight_filename"])
    _download_weight(str(spec["weight_url"]), weight_path, label=f"downloading {model_key}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    post_cache = _get_post_cache()
    ckey = f"sr|{model_key}"
    if ckey in post_cache:
        model_desc = post_cache[ckey]
        model_desc.to(device)
    else:
        with _Heartbeat(f"loading {model_key} via spandrel"):
            model_desc = spandrel.ModelLoader(device=device).load_from_file(str(weight_path))
            model_desc.eval()
            post_cache[ckey] = model_desc

    use_half = device.type == "cuda" and getattr(model_desc, "supports_half", False)
    if use_half:
        model_desc.model.half()
    native_scale = int(getattr(model_desc, "scale", spec["native_scale"]))

    def _infer_tile(tile_rgb_u8: Any) -> Any:
        t = torch.from_numpy(np.ascontiguousarray(tile_rgb_u8)).permute(2, 0, 1).unsqueeze(0).to(device)
        t = t.half().div_(255.0) if use_half else t.float().div_(255.0)
        with torch.inference_mode():
            out = model_desc(t).float().clamp_(0.0, 1.0)
        return (out[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)

    cap = cv2.VideoCapture(src_video)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video for Real-ESRGAN upscaling: {src_video}")

    def _gen_frames() -> Iterator[Any]:
        try:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                sr = _tiled_sr_rgb(rgb, infer_tile_fn=_infer_tile, native_scale=native_scale, tile_size=tile_size, tile_pad=32)
                if (sr.shape[1], sr.shape[0]) != (target_w, target_h):
                    sr = cv2.resize(sr, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
                yield sr
        finally:
            cap.release()

    try:
        with _Heartbeat(f"upscaling video {iw}x{ih} -> {target_w}x{target_h} ({model_key})"):
            _, ew, eh, nframes = _encode_frames_to_mp4(
                _gen_frames(), target_w, target_h, vi["fps"], dst_video, crf=crf, audio_source=audio_source
            )
    finally:
        # Park lightweight SR weights back on CPU so VRAM stays 100% free for the next diffusion shot
        try:
            model_desc.to("cpu")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    return {
        "model": model_key,
        "native_scale": native_scale,
        "scale": scale,
        "input_width": iw,
        "input_height": ih,
        "width": ew,
        "height": eh,
        "frame_count": nframes,
        "fps": round(vi["fps"], 3),
        "elapsed_seconds": round(time.time() - t0, 3),
    }


def _run_in_vm_rife(
    src_video: str,
    dst_video: str,
    *,
    audio_source: str,
    fps_multiplier: Optional[float] = None,
    target_fps: Optional[float] = None,
    crf: int = 17,
    is_demo: bool = False,
    fallback_fps: Optional[float] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    vi = _probe_video_info(src_video)
    src_fps = float(vi["fps"]) if vi["width"] > 0 and vi["fps"] > 0 else float(fallback_fps or vi["fps"] or 16.0)
    if target_fps is not None:
        out_fps = float(target_fps)
        eff_mult = out_fps / max(1e-3, src_fps)
    else:
        eff_mult = max(1.0, float(fps_multiplier or 2.0))
        out_fps = src_fps * eff_mult

    if is_demo:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg and vi["width"] > 0:
            cmd = [
                ffmpeg, "-y", "-v", "error", "-i", src_video,
                "-r", f"{out_fps:.4f}",
                "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart",
                dst_video,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode == 0 and os.path.isfile(dst_video):
                vi2 = _probe_video_info(dst_video)
                return {
                    "model": "rife-v4.25 (demo)",
                    "source_fps": round(src_fps, 3),
                    "output_fps": round(out_fps, 3),
                    "fps_multiplier": round(eff_mult, 3),
                    "frame_count": vi2.get("frame_count") or 0,
                    "elapsed_seconds": round(time.time() - t0, 3),
                }
        shutil.copy2(src_video, dst_video)
        return {
            "model": "rife-v4.25 (demo)",
            "source_fps": round(src_fps, 3),
            "output_fps": round(out_fps, 3),
            "fps_multiplier": round(eff_mult, 3),
            "elapsed_seconds": round(time.time() - t0, 3),
        }

    if importlib.util.find_spec("cv2") is None:
        _pip_install_keep_core(["opencv-python-headless>=4.9.0"])

    import cv2  # type: ignore
    import numpy as np  # type: ignore
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    weight_path = _remote_weights_dir() / RIFE_V425_SPEC["weight_filename"]
    if not (weight_path.is_file() and weight_path.stat().st_size > 1024):
        try:
            _download_weight(RIFE_V425_SPEC["weight_url"], weight_path, label="downloading RIFE v4.25")
        except Exception as dl_exc:
            print(f"[colab-video-studio] Primary RIFE download failed ({dl_exc}); trying HF fallback...", flush=True)
            from huggingface_hub import hf_hub_download  # type: ignore

            hf_p = hf_hub_download(
                repo_id=RIFE_V425_SPEC["hf_fallback_repo"],
                filename=RIFE_V425_SPEC["hf_fallback_file"],
            )
            weight_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(hf_p, weight_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rife_dtype = torch.float16 if device.type == "cuda" else torch.float32
    post_cache = _get_post_cache()
    ckey = "rife|v4.25"
    if ckey in post_cache:
        flownet = post_cache[ckey]
        flownet.to(device=device, dtype=rife_dtype)
    else:
        with _Heartbeat("loading RIFE v4.25 IFNet"):
            flownet = _build_rife_v425(weight_path, device, rife_dtype)
            post_cache[ckey] = flownet

    w, h = int(vi["width"]), int(vi["height"])
    modulo = 64
    pw = math.ceil(w / modulo) * modulo
    ph = math.ceil(h / modulo) * modulo
    pad_box = (0, pw - w, 0, ph - h)

    ten_flow_div = torch.tensor([(pw - 1.0) / 2.0, (ph - 1.0) / 2.0], dtype=torch.float32, device=device)
    ten_h = torch.linspace(-1.0, 1.0, pw, dtype=torch.float32, device=device).view(1, 1, 1, pw).expand(-1, -1, ph, -1)
    ten_v = torch.linspace(-1.0, 1.0, ph, dtype=torch.float32, device=device).view(1, 1, ph, 1).expand(-1, -1, -1, pw)
    backwarp_grid = torch.cat([ten_h, ten_v], dim=1)

    def _frame_to_t(rgb_u8: Any) -> Any:
        t = torch.from_numpy(np.ascontiguousarray(rgb_u8)).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=rife_dtype)
        t = t / 255.0
        if pad_box[1] or pad_box[3]:
            t = F.pad(t, pad_box)
        return t

    def _t_to_frame(ten: Any) -> Any:
        cropped = ten[0, :, :h, :w].float().clamp_(0.0, 1.0)
        return (cropped.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)

    is_int_mult = abs(eff_mult - round(eff_mult)) < 1e-3 and round(eff_mult) >= 1
    int_mult = int(round(eff_mult)) if is_int_mult else 0
    sc_thresh = 0.35

    cap = cv2.VideoCapture(src_video)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video for RIFE interpolation: {src_video}")

    def _gen_rife_frames() -> Iterator[Any]:
        try:
            ok, bgr0 = cap.read()
            if not ok:
                return
            rgb0 = cv2.cvtColor(bgr0, cv2.COLOR_BGR2RGB)
            t0_img = _frame_to_t(rgb0)
            with torch.inference_mode():
                f0 = flownet.encode(t0_img)

            if is_int_mult:
                while True:
                    yield rgb0
                    ok, bgr1 = cap.read()
                    if not ok:
                        break
                    rgb1 = cv2.cvtColor(bgr1, cv2.COLOR_BGR2RGB)
                    t1_img = _frame_to_t(rgb1)
                    with torch.inference_mode():
                        f1 = flownet.encode(t1_img)
                        diff = float((t0_img - t1_img).abs().mean().item())
                        for step in range(1, int_mult):
                            if diff > sc_thresh:
                                yield rgb0
                            else:
                                ts = torch.full((1, 1, ph, pw), step / float(int_mult), dtype=rife_dtype, device=device)
                                mid = flownet(t0_img, t1_img, ts, ten_flow_div, backwarp_grid, f0, f1)
                                yield _t_to_frame(mid)
                    rgb0, t0_img, f0 = rgb1, t1_img, f1
            else:
                src_idx = 0
                out_idx = 0
                ok1, bgr1 = cap.read()
                if not ok1:
                    yield rgb0
                    return
                rgb1 = cv2.cvtColor(bgr1, cv2.COLOR_BGR2RGB)
                t1_img = _frame_to_t(rgb1)
                with torch.inference_mode():
                    f1 = flownet.encode(t1_img)
                while True:
                    src_pos = out_idx * src_fps / max(1e-3, out_fps)
                    while src_pos > src_idx + 1.0:
                        ok_next, bgr_next = cap.read()
                        if not ok_next:
                            yield rgb1
                            return
                        rgb0, t0_img, f0 = rgb1, t1_img, f1
                        rgb1 = cv2.cvtColor(bgr_next, cv2.COLOR_BGR2RGB)
                        t1_img = _frame_to_t(rgb1)
                        with torch.inference_mode():
                            f1 = flownet.encode(t1_img)
                        src_idx += 1
                    frac = max(0.0, min(1.0, src_pos - src_idx))
                    if frac < 1e-3:
                        yield rgb0
                    elif frac > 1.0 - 1e-3:
                        yield rgb1
                    else:
                        with torch.inference_mode():
                            diff = float((t0_img - t1_img).abs().mean().item())
                            if diff > sc_thresh:
                                yield rgb0 if frac < 0.5 else rgb1
                            else:
                                ts = torch.full((1, 1, ph, pw), frac, dtype=rife_dtype, device=device)
                                mid = flownet(t0_img, t1_img, ts, ten_flow_div, backwarp_grid, f0, f1)
                                yield _t_to_frame(mid)
                    out_idx += 1
        finally:
            cap.release()

    try:
        with _Heartbeat(f"interpolating with RIFE v4.25 ({src_fps:.1f}fps -> {out_fps:.1f}fps)"):
            _, ew, eh, nframes = _encode_frames_to_mp4(
                _gen_rife_frames(), w, h, out_fps, dst_video, crf=crf, audio_source=audio_source
            )
    finally:
        try:
            flownet.to("cpu")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    return {
        "model": "rife-v4.25",
        "source_fps": round(src_fps, 3),
        "output_fps": round(out_fps, 3),
        "fps_multiplier": round(eff_mult, 3),
        "width": ew,
        "height": eh,
        "frame_count": nframes,
        "elapsed_seconds": round(time.time() - t0, 3),
    }


def _write_stdlib_png(dest: Path, width: int = 96, height: int = 64) -> str:
    """Zero-dependency valid PNG fallback for headless/no-Pillow test environments."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        for x in range(width):
            rows.extend((int(30 + 180 * x / max(1, width - 1)), int(40 + 140 * y / max(1, height - 1)), 120))
    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    dest.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(bytes(rows), level=6))
        + _chunk(b"IEND", b"")
    )
    return str(dest)


def _sample_video_frames(video_path: str, num_frames: int) -> Tuple[List[Tuple[float, Any]], Dict[str, Any]]:
    """Sample `num_frames` RGB PIL images evenly across `video_path` using cv2 or ffmpeg fallback."""
    vi = _probe_video_info(video_path)
    frames_out: List[Tuple[float, Any]] = []
    try:
        from PIL import Image  # type: ignore
    except Exception:
        return [], vi

    # Prefer OpenCV when available
    try:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or vi["fps"] or 24.0)
            if total <= 0:
                all_rgb: List[Any] = []
                while True:
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    all_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                cap.release()
                if all_rgb:
                    total = len(all_rgb)
                    idxs = (
                        [int(round(i * (total - 1) / max(1, num_frames - 1))) for i in range(num_frames)]
                        if total > 1
                        else [0]
                    )
                    for idx in idxs:
                        frames_out.append((idx / max(1e-3, fps), Image.fromarray(all_rgb[idx], mode="RGB")))
                    return frames_out, vi
            else:
                idxs = (
                    [int(round((i + 0.5) * total / num_frames)) for i in range(num_frames)]
                    if total >= num_frames
                    else list(range(total))
                )
                idxs = [max(0, min(total - 1, idx)) for idx in idxs]
                for idx in idxs:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ok, bgr = cap.read()
                    if ok:
                        frames_out.append((idx / max(1e-3, fps), Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), mode="RGB")))
                cap.release()
                if frames_out:
                    return frames_out, vi
    except Exception:
        pass

    # Fallback: ffmpeg timestamp extraction
    ffmpeg = shutil.which("ffmpeg")
    dur = float(vi.get("duration") or 0.0)
    if ffmpeg and dur > 0:
        with tempfile.TemporaryDirectory(prefix="qc_sample_") as tmpd:
            for i in range(num_frames):
                ts = max(0.0, min(dur - 0.02, (i + 0.5) * dur / num_frames))
                fp = Path(tmpd) / f"f_{i:02d}.png"
                proc = subprocess.run(
                    [ffmpeg, "-y", "-v", "error", "-ss", f"{ts:.3f}", "-i", video_path, "-frames:v", "1", str(fp)],
                    capture_output=True,
                    check=False,
                )
                if proc.returncode == 0 and fp.is_file():
                    frames_out.append((ts, Image.open(fp).convert("RGB")))
    return frames_out, vi


def _make_qc_contact_sheet(
    video_path: str,
    qc_path: str,
    *,
    num_frames: int = 6,
    title: str = "",
) -> Dict[str, Any]:
    out_p = Path(qc_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    samples, vi = _sample_video_frames(video_path, num_frames)
    if not samples:
        saved = _write_stdlib_png(out_p, 384, 96)
        return {"path": saved, "num_frames": 0, "width": 384, "height": 96}

    from PIL import Image, ImageDraw  # type: ignore

    cols = min(len(samples), 6 if len(samples) <= 6 else (7 if len(samples) <= 14 else 8))
    rows = math.ceil(len(samples) / max(1, cols))
    sample_w, sample_h = samples[0][1].size
    aspect = sample_w / max(1.0, float(sample_h))
    if aspect < 0.85:
        cell_w, cell_h = 200, int(round(200 / max(0.3, aspect)))
    else:
        cell_w, cell_h = 260, int(round(260 / max(0.3, aspect)))
    cell_h = max(120, min(420, cell_h))

    pad = 12
    header_h = 42
    label_h = 24
    sheet_w = pad + cols * (cell_w + pad)
    sheet_h = header_h + pad + rows * (cell_h + label_h + pad)

    canvas = Image.new("RGB", (sheet_w, sheet_h), (14, 17, 23))
    draw = ImageDraw.Draw(canvas)
    hdr_text = title or f"{Path(video_path).name}  |  {vi.get('width') or sample_w}x{vi.get('height') or sample_h}  |  {vi.get('fps', 0):.1f}fps  |  {vi.get('duration', 0):.2f}s"
    draw.text((pad, 13), hdr_text[:120], fill=(235, 240, 248))

    for i, (ts, img) in enumerate(samples):
        r = i // cols
        c = i % cols
        x0 = pad + c * (cell_w + pad)
        y0 = header_h + pad + r * (cell_h + label_h + pad)
        tile = img.resize((cell_w, cell_h), Image.LANCZOS)
        canvas.paste(tile, (x0, y0))
        draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + cell_h - 1], outline=(55, 65, 81), width=1)
        draw.rectangle([x0, y0 + cell_h, x0 + cell_w - 1, y0 + cell_h + label_h - 1], fill=(24, 29, 39))
        draw.text((x0 + 6, y0 + cell_h + 6), f"#{i + 1:02d}  {ts:05.2f}s", fill=(190, 204, 224))

    canvas.save(str(out_p), format="PNG", optimize=True)
    return {
        "path": str(out_p),
        "num_frames": len(samples),
        "width": sheet_w,
        "height": sheet_h,
    }


def _extract_last_frame(video_path: str, dest_path: str) -> Dict[str, Any]:
    out_p = Path(dest_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    # Try OpenCV first
    try:
        import cv2  # type: ignore
        from PIL import Image  # type: ignore

        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            last_bgr = None
            if total > 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total - 1))
                ok, bgr = cap.read()
                if ok and bgr is not None:
                    last_bgr = bgr
            if last_bgr is None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                while True:
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    last_bgr = bgr
            cap.release()
            if last_bgr is not None:
                rgb = cv2.cvtColor(last_bgr, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb, mode="RGB")
                img.save(str(out_p), format="PNG")
                return {"path": str(out_p), "width": img.width, "height": img.height}
    except Exception:
        pass

    # Fallback: ffmpeg sseof
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        proc = subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-sseof", "-0.1", "-i", video_path, "-update", "1", "-frames:v", "1", str(out_p)],
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and out_p.is_file() and out_p.stat().st_size > 64:
            vi = _probe_video_info(video_path)
            return {"path": str(out_p), "width": vi.get("width") or 0, "height": vi.get("height") or 0}

    saved = _write_stdlib_png(out_p, 96, 96)
    return {"path": saved, "width": 96, "height": 96}


def _apply_post_pipeline(
    video_path: str,
    *,
    params: Dict[str, Any],
    meta: Dict[str, Any],
    is_demo: bool,
    qc_strip_path: Optional[str] = None,
    last_frame_path: Optional[str] = None,
) -> Dict[str, Any]:
    opts = _resolve_post_options(params)
    need_sr = opts["upscale_scale"] is not None
    need_rife = opts["rife_multiplier"] is not None or opts["rife_target_fps"] is not None
    post_report: Dict[str, Any] = {}
    temps: List[Path] = []
    cur_video = video_path
    orig_audio = video_path

    try:
        if need_sr or need_rife:
            # Stage raw generated video so original audio stays intact while writing final output to `video_path`
            raw_copy = Path(video_path).with_suffix(".raw_stage.mp4")
            os.replace(video_path, raw_copy)
            temps.append(raw_copy)
            cur_video = str(raw_copy)
            orig_audio = str(raw_copy)

            meta["raw_width"] = meta.get("width")
            meta["raw_height"] = meta.get("height")
            meta["raw_fps"] = meta.get("fps")

            if need_sr and opts["upscale_scale"] is not None and opts["upscale_model"] is not None:
                sr_out = str(Path(video_path).with_suffix(".sr_stage.mp4")) if need_rife else video_path
                if sr_out != video_path:
                    temps.append(Path(sr_out))
                sr_info = _run_in_vm_upscale(
                    cur_video,
                    sr_out,
                    audio_source=orig_audio,
                    scale=float(opts["upscale_scale"]),
                    model_key=str(opts["upscale_model"]),
                    tile_size=int(opts["upscale_tile_size"]),
                    crf=int(opts["post_crf"]),
                    is_demo=is_demo,
                    fallback_width=meta.get("width"),
                    fallback_height=meta.get("height"),
                )
                post_report["upscale"] = sr_info
                cur_video = sr_out
                meta["width"] = sr_info["width"]
                meta["height"] = sr_info["height"]

            if need_rife:
                rife_info = _run_in_vm_rife(
                    cur_video,
                    video_path,
                    audio_source=orig_audio,
                    fps_multiplier=opts["rife_multiplier"],
                    target_fps=opts["rife_target_fps"],
                    crf=int(opts["post_crf"]),
                    is_demo=is_demo,
                    fallback_fps=meta.get("fps"),
                )
                post_report["rife"] = rife_info
                cur_video = video_path
                meta["fps"] = rife_info["output_fps"]
                if rife_info.get("frame_count"):
                    meta["num_frames"] = rife_info["frame_count"]
                    meta["duration_seconds"] = round(
                        int(rife_info["frame_count"]) / max(1e-3, float(rife_info["output_fps"])), 2
                    )

        # Final video sits at `video_path`
        extra_files: Dict[str, Any] = {}
        if opts["qc_strip"]:
            qdest = qc_strip_path or str(Path(video_path).with_name(f"{Path(video_path).stem}_qc.png"))
            badges: List[str] = []
            if "upscale" in post_report:
                badges.append(f"{post_report['upscale']['model']} ({post_report['upscale']['scale']}x)")
            if "rife" in post_report:
                badges.append(f"RIFE {post_report['rife']['output_fps']:.0f}fps")
            badge_str = f"  |  {' + '.join(badges)}" if badges else ""
            title = (
                f"{Path(video_path).name}  |  {meta.get('width', '?')}x{meta.get('height', '?')} "
                f"@ {meta.get('fps', '?')}fps ({meta.get('duration_seconds', '?')}s){badge_str}"
            )
            qc_info = _make_qc_contact_sheet(video_path, qdest, num_frames=opts["qc_frames"], title=title)
            post_report["qc_strip"] = qc_info
            extra_files["qc_strip_path"] = qc_info["path"]

        if opts["save_last_frame"]:
            ldest = last_frame_path or str(Path(video_path).with_name(f"{Path(video_path).stem}_last_frame.png"))
            lf_info = _extract_last_frame(video_path, ldest)
            post_report["last_frame"] = lf_info
            extra_files["last_frame_path"] = lf_info["path"]

        if post_report:
            meta["post_processing"] = post_report
        return extra_files
    finally:
        for tp in temps:
            try:
                if tp.is_file():
                    tp.unlink()
            except OSError:
                pass


def run_job(job: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    action = str(job.get("action", "generate"))
    if action == "probe":
        return {
            "ok": True,
            "action": "probe",
            "cached_models": sorted(_get_cache().keys()),
            "runtime": _probe_runtime(),
        }
    if action == "clear_cache":
        clear_model_cache()
        return {"ok": True, "action": "clear_cache", "runtime": _probe_runtime()}

    model_key = str(job.get("model") or "wan-2.2-ti2v-5b")
    spec = MODEL_SPECS.get(model_key)
    if spec is None:
        raise ValueError(f"Unknown video model '{model_key}'.")

    params = dict(job.get("params") or {})
    reload_model = bool(job.get("reload_model", False))
    ref_image_path = job.get("ref_image_path")
    last_image_path = job.get("last_image_path")
    is_i2v = bool(ref_image_path) or (spec["modes"] == ["i2v"])

    if action == "warmup":
        bundle, cache_hit = _get_or_load(model_key, params, is_i2v=is_i2v, reload_model=reload_model)
        return {
            "ok": True,
            "action": "warmup",
            "model": model_key,
            "cache_hit": cache_hit,
            "profile": bundle.get("profile") if isinstance(bundle, dict) else None,
            "elapsed_seconds": round(time.time() - t0, 3),
            "runtime": _probe_runtime(),
        }

    jid = str(job.get("job_id") or "job")
    prompt = str(job.get("prompt") or "")
    output_path = str(job["output_path"])
    ref_image_path = _materialize_remote_url(ref_image_path, "ref", jid)
    last_image_path = _materialize_remote_url(last_image_path, "last", jid)
    if ref_image_path and not os.path.isfile(ref_image_path):
        raise FileNotFoundError(f"Uploaded reference image not found on VM: {ref_image_path}")
    if last_image_path and not os.path.isfile(last_image_path):
        raise FileNotFoundError(f"Uploaded last_image not found on VM: {last_image_path}")

    bundle, cache_hit = _get_or_load(model_key, params, is_i2v=is_i2v, reload_model=reload_model)
    with _Heartbeat(f"generating {model_key}"):
        if spec["family"] == "demo":
            meta = _run_demo_video(spec, prompt, ref_image_path, output_path, params)
        elif spec["family"] == "ltx25":
            meta = _run_ltx25(bundle, spec, prompt, ref_image_path, last_image_path, output_path, params)
        else:
            meta = _run_diffusers_video(
                bundle, spec, prompt, ref_image_path, last_image_path, output_path, params
            )

    if not os.path.isfile(output_path) or os.path.getsize(output_path) == 0:
        raise RuntimeError(f"Generation finished without writing file: {output_path}")

    extra_files = _apply_post_pipeline(
        output_path,
        params=params,
        meta=meta,
        is_demo=(spec["family"] == "demo"),
        qc_strip_path=job.get("qc_strip_path"),
        last_frame_path=job.get("last_frame_path"),
    )

    out_payload: Dict[str, Any] = {
        "ok": True,
        "action": "generate",
        "model": model_key,
        "output_path": output_path,
        "file_size_bytes": os.path.getsize(output_path),
        "cache_hit": cache_hit,
        "elapsed_seconds": round(time.time() - t0, 3),
        "metadata": meta,
        "runtime": _probe_runtime(),
    }
    if extra_files.get("qc_strip_path"):
        out_payload["qc_strip_path"] = extra_files["qc_strip_path"]
    if extra_files.get("last_frame_path"):
        out_payload["last_frame_path"] = extra_files["last_frame_path"]
    return out_payload


def main_from_env() -> None:
    job_path = os.environ.get("COLAB_VIDEO_JOB_PATH")
    if not job_path:
        raise RuntimeError("Missing COLAB_VIDEO_JOB_PATH environment variable.")
    with open(job_path, "r", encoding="utf-8") as fh:
        job = json.load(fh)
    result_path = job.get("result_path")
    try:
        result = run_job(job)
    except Exception as exc:
        import traceback

        result = {"ok": False, "error": str(exc), "traceback": traceback.format_exc()}
        if result_path:
            Path(result_path).parent.mkdir(parents=True, exist_ok=True)
            Path(result_path).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(RESULT_SENTINEL + json.dumps(result, ensure_ascii=False), flush=True)
        raise

    if result_path:
        Path(result_path).parent.mkdir(parents=True, exist_ok=True)
        Path(result_path).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(RESULT_SENTINEL + json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main_from_env()
