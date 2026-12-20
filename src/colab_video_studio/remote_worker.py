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
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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


def _get_cache() -> Dict[str, Any]:
    cache = getattr(builtins, "__colab_video_studio_cache__", None)
    if cache is None:
        cache = {}
        setattr(builtins, "__colab_video_studio_cache__", cache)
    return cache


def clear_model_cache() -> None:
    cache = _get_cache()
    cache.clear()
    try:
        import gc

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
        req = urllib.request.Request(raw, headers={"User-Agent": "colab-video-studio/1.2.5"})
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

    return {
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
