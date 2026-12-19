"""Registry of mainstream open-source video generation models & geometry helpers."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

VIDEO_MODELS: Dict[str, Dict[str, Any]] = {
    "wan-2.2-ti2v-5b": {
        "name": "Wan 2.2 TI2V 5B",
        "family": "wan",
        "repo_id": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        "modes": ["t2v", "i2v"],
        "has_audio": False,
        "gated": False,
        "license": "Apache-2.0",
        "recommended_gpus": ["A100", "H100", "L4"],
        "default_width": 1280,
        "default_height": 704,
        "default_fps": 24,
        "default_num_frames": 81,
        "default_steps": 40,
        "default_guidance": 5.0,
        "res_divisor": 32,
        "frame_step": 4,
        "summary": "Unified 5B 720p Text-to-Video & Image-to-Video (ungated Apache-2.0, great speed/quality balance).",
    },
    "wan-2.2-t2v-14b": {
        "name": "Wan 2.2 T2V A14B (MoE)",
        "family": "wan",
        "repo_id": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        "modes": ["t2v"],
        "has_audio": False,
        "gated": False,
        "license": "Apache-2.0",
        "recommended_gpus": ["H100", "A100"],
        "default_width": 832,
        "default_height": 480,
        "default_fps": 16,
        "default_num_frames": 81,
        "default_steps": 40,
        "default_guidance": 4.0,
        "res_divisor": 16,
        "frame_step": 4,
        "summary": "Flagship 14B Mixture-of-Experts Text-to-Video with cinematic physics (ungated Apache-2.0).",
    },
    "wan-2.2-i2v-14b": {
        "name": "Wan 2.2 I2V A14B (MoE)",
        "family": "wan",
        "repo_id": "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
        "modes": ["i2v"],
        "has_audio": False,
        "gated": False,
        "license": "Apache-2.0",
        "recommended_gpus": ["H100", "A100"],
        "default_width": 832,
        "default_height": 480,
        "default_fps": 16,
        "default_num_frames": 81,
        "default_steps": 40,
        "default_guidance": 3.5,
        "res_divisor": 16,
        "frame_step": 4,
        "summary": "Flagship 14B Mixture-of-Experts Image-to-Video (ungated Apache-2.0).",
    },
    "wan-2.1-t2v-1.3b": {
        "name": "Wan 2.1 T2V 1.3B (Fast)",
        "family": "wan",
        "repo_id": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "modes": ["t2v"],
        "has_audio": False,
        "gated": False,
        "license": "Apache-2.0",
        "recommended_gpus": ["T4", "L4", "A100"],
        "default_width": 832,
        "default_height": 480,
        "default_fps": 16,
        "default_num_frames": 81,
        "default_steps": 35,
        "default_guidance": 5.0,
        "res_divisor": 16,
        "frame_step": 4,
        "summary": "Lightweight 1.3B Text-to-Video that runs comfortably even on Colab T4.",
    },
    "wan-2.1-i2v-14b": {
        "name": "Wan 2.1 I2V 14B 480P",
        "family": "wan",
        "repo_id": "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers",
        "modes": ["i2v"],
        "has_audio": False,
        "gated": False,
        "license": "Apache-2.0",
        "recommended_gpus": ["H100", "A100"],
        "default_width": 832,
        "default_height": 480,
        "default_fps": 16,
        "default_num_frames": 81,
        "default_steps": 40,
        "default_guidance": 5.0,
        "res_divisor": 16,
        "frame_step": 4,
        "summary": "Battle-tested Wan 2.1 14B Image-to-Video (480p).",
    },
    "ltx-2.5": {
        "name": "Lightricks LTX-2.5 (22B Distilled + 48kHz Audio)",
        "family": "ltx25",
        "repo_id": "Lightricks/LTX-2.5",
        "modes": ["t2v", "i2v"],
        "has_audio": True,
        "gated": True,
        "license": "LTX-2 Community License",
        "recommended_gpus": ["H100", "A100", "L4", "T4"],
        "default_width": 1024,
        "default_height": 576,
        "default_fps": 24,
        "default_num_frames": 121,
        "default_steps": 12,
        "default_guidance": 1.0,
        "res_divisor": 64,
        "frame_step": 8,
        "summary": "22B two-stage distilled T2V & I2V with native 48kHz synchronized audio/dialogue/foley (requires gated HF token).",
    },
    "hunyuan-video": {
        "name": "Tencent HunyuanVideo",
        "family": "hunyuan",
        "repo_id": "hunyuanvideo-community/HunyuanVideo",
        "modes": ["t2v"],
        "has_audio": False,
        "gated": False,
        "license": "Tencent Hunyuan Community License",
        "recommended_gpus": ["H100", "A100", "L4"],
        "default_width": 848,
        "default_height": 480,
        "default_fps": 15,
        "default_num_frames": 61,
        "default_steps": 30,
        "default_guidance": 6.0,
        "res_divisor": 16,
        "frame_step": 4,
        "summary": "Tencent 13B open-source cinematic Text-to-Video (Diffusers community format, ungated).",
    },
    "cogvideox-1.5-5b": {
        "name": "CogVideoX 1.5 5B (T2V)",
        "family": "cogvideox",
        "repo_id": "zai-org/CogVideoX1.5-5B",
        "modes": ["t2v"],
        "has_audio": False,
        "gated": False,
        "license": "CogVideoX License",
        "recommended_gpus": ["H100", "A100", "L4"],
        "default_width": 1024,
        "default_height": 768,
        "default_fps": 16,
        "default_num_frames": 81,
        "default_steps": 50,
        "default_guidance": 6.0,
        "res_divisor": 16,
        "frame_step": 8,
        "summary": "Zhipu AI 5B arbitrary-ratio Text-to-Video up to 1360x768 @ 16fps (ungated).",
    },
    "cogvideox-1.5-5b-i2v": {
        "name": "CogVideoX 1.5 5B (I2V)",
        "family": "cogvideox",
        "repo_id": "zai-org/CogVideoX1.5-5B-I2V",
        "modes": ["i2v"],
        "has_audio": False,
        "gated": False,
        "license": "CogVideoX License",
        "recommended_gpus": ["H100", "A100", "L4"],
        "default_width": 1024,
        "default_height": 768,
        "default_fps": 16,
        "default_num_frames": 81,
        "default_steps": 50,
        "default_guidance": 6.0,
        "res_divisor": 16,
        "frame_step": 8,
        "summary": "Zhipu AI 5B high-res Image-to-Video up to 1360x768 @ 16fps (ungated).",
    },
    "custom": {
        "name": "Custom Hugging Face Diffusers Video Model",
        "family": "diffusers_generic",
        "repo_id": "",
        "modes": ["t2v", "i2v"],
        "has_audio": False,
        "gated": False,
        "license": "Model-specific",
        "recommended_gpus": ["A100", "H100", "L4", "T4"],
        "default_width": 832,
        "default_height": 480,
        "default_fps": 16,
        "default_num_frames": 49,
        "default_steps": 30,
        "default_guidance": 5.0,
        "res_divisor": 16,
        "frame_step": 4,
        "summary": "Load any Hugging Face Diffusers video repo via `model_id` using `DiffusionPipeline`.",
    },
    "demo": {
        "name": "Zero-Weight Pipeline Smoke Test",
        "family": "demo",
        "repo_id": "builtin/demo",
        "modes": ["t2v", "i2v"],
        "has_audio": False,
        "gated": False,
        "license": "MIT",
        "recommended_gpus": ["CPU", "T4"],
        "default_width": 768,
        "default_height": 432,
        "default_fps": 24,
        "default_num_frames": 49,
        "default_steps": 1,
        "default_guidance": 1.0,
        "res_divisor": 2,
        "frame_step": 1,
        "summary": "Instant 0-weight ffmpeg test MP4 generator to verify Colab connectivity before downloading weights.",
    },
}

VALID_VIDEO_MODELS = tuple(VIDEO_MODELS.keys())
DEFAULT_VIDEO_MODEL = "wan-2.2-ti2v-5b"

# Friendly aliases so natural prompts / legacy names resolve cleanly
_MODEL_ALIASES = {
    "ltx25": "ltx-2.5",
    "ltx2.5": "ltx-2.5",
    "wan2.2": "wan-2.2-ti2v-5b",
    "wan2.2-5b": "wan-2.2-ti2v-5b",
    "wan2.2-t2v": "wan-2.2-t2v-14b",
    "wan2.2-i2v": "wan-2.2-i2v-14b",
    "wan2.1": "wan-2.1-t2v-1.3b",
    "hunyuan": "hunyuan-video",
    "cogvideox": "cogvideox-1.5-5b",
    "cogvideox-i2v": "cogvideox-1.5-5b-i2v",
}

ASPECT_RATIO_BASE_AREAS: Dict[str, Tuple[int, int]] = {
    "16:9": (16, 9),
    "9:16": (9, 16),
    "1:1": (1, 1),
    "4:3": (4, 3),
    "3:4": (3, 4),
    "3:2": (3, 2),
    "2:3": (2, 3),
}


def normalize_video_model(model: Optional[str]) -> str:
    """Normalize a preset name or alias into a canonical key from VIDEO_MODELS."""
    if not model or not model.strip():
        return DEFAULT_VIDEO_MODEL
    key = model.strip().lower().replace("_", "-")
    key = _MODEL_ALIASES.get(key, key)
    if key not in VIDEO_MODELS:
        raise ValueError(
            f"Unsupported video model '{model}'. Valid presets: {', '.join(VALID_VIDEO_MODELS)}."
        )
    return key


def snap_resolution(width: int, height: int, divisor: int = 16) -> Tuple[int, int]:
    """Snap width/height to nearest multiples of `divisor`."""
    if divisor <= 0:
        raise ValueError("divisor must be positive")
    min_dim = max(128, divisor * 2)
    w = max(min_dim, int(round(int(width) / divisor)) * divisor)
    h = max(min_dim, int(round(int(height) / divisor)) * divisor)
    return w, h


def resolve_video_dimensions(
    spec: Dict[str, Any],
    *,
    width: Optional[int] = None,
    height: Optional[int] = None,
    aspect_ratio: Optional[str] = None,
) -> Tuple[int, int]:
    """Resolve target (width, height) from explicit pixels, aspect_ratio, or preset defaults."""
    div = int(spec.get("res_divisor", 16))
    if width is not None and height is not None:
        return snap_resolution(width, height, div)

    def_w = int(spec["default_width"])
    def_h = int(spec["default_height"])
    if aspect_ratio and aspect_ratio.strip() in ASPECT_RATIO_BASE_AREAS:
        rw, rh = ASPECT_RATIO_BASE_AREAS[aspect_ratio.strip()]
        area = float(def_w * def_h)
        target_w = (area * (rw / rh)) ** 0.5
        target_h = target_w * (rh / rw)
        return snap_resolution(int(round(target_w)), int(round(target_h)), div)

    return snap_resolution(width or def_w, height or def_h, div)


def resolve_num_frames(
    num_frames: Optional[int],
    duration: Optional[float],
    fps: float,
    frame_step: int,
    default_frames: int,
) -> int:
    """Snap frame count onto `k * frame_step + 1` grid (e.g. 4k+1 for Wan/Hunyuan, 8k+1 for LTX/CogVideoX)."""
    if num_frames is not None:
        raw = int(num_frames)
    elif duration is not None:
        raw = int(round(float(duration) * float(fps))) + 1
    else:
        raw = int(default_frames)

    if frame_step <= 1:
        return max(1, raw)
    if raw <= frame_step + 1:
        return frame_step + 1
    return ((raw - 1) // frame_step) * frame_step + 1


def list_models_payload() -> List[Dict[str, Any]]:
    """Return structured list of all presets for CLI & MCP `video_list_models`."""
    rows: List[Dict[str, Any]] = []
    for key, spec in VIDEO_MODELS.items():
        row = {"id": key}
        row.update(spec)
        rows.append(row)
    return rows
