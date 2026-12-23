# Colab Video Studio (`colab-video-studio-mcp`)

Universal, zero-clone, cross-platform **MCP Server & CLI** for running mainstream **open-source AI video generation models** on **Google Colab GPUs** — deployable in one click via **Avemo Service Marketplace** or **`uvx`** on **macOS, Linux, and Windows**.

---

## Supported Open-Source Video Models

| Model Preset | Official Hugging Face Repo | Modes | Audio | Default Res / FPS / Frames | Gated? | Recommended GPU |
| :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| `wan-2.2-ti2v-5b` *(default)* | `Wan-AI/Wan2.2-TI2V-5B-Diffusers` | T2V + I2V | — | `1280×704` · 24fps · 81f | **No** | A100 / H100 / L4 |
| `wan-2.2-t2v-14b` | `Wan-AI/Wan2.2-T2V-A14B-Diffusers` | T2V | — | `832×480` · 16fps · 81f | **No** | H100 / A100 |
| `wan-2.2-i2v-14b` | `Wan-AI/Wan2.2-I2V-A14B-Diffusers` | I2V | — | `832×480` · 16fps · 81f | **No** | H100 / A100 |
| `wan-2.1-t2v-1.3b` | `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | T2V | — | `832×480` · 16fps · 81f | **No** | **T4** / L4 / A100 |
| `wan-2.1-i2v-14b` | `Wan-AI/Wan2.1-I2V-14B-480P-Diffusers` | I2V | — | `832×480` · 16fps · 81f | **No** | H100 / A100 |
| `ltx-2.5` | `Lightricks/LTX-2.5` | T2V + I2V + FLF2V | **48kHz** | `1024×576` · 24fps · 121f | Yes | H100 / A100 / L4 / T4 |
| `hunyuan-video` | `hunyuanvideo-community/HunyuanVideo` | T2V | — | `848×480` · 15fps · 61f | **No** | H100 / A100 / L4 |
| `cogvideox-1.5-5b` | `zai-org/CogVideoX1.5-5B` | T2V | — | `1024×768` · 16fps · 81f | **No** | H100 / A100 / L4 |
| `cogvideox-1.5-5b-i2v` | `zai-org/CogVideoX1.5-5B-I2V` | I2V | — | `1024×768` · 16fps · 81f | **No** | H100 / A100 / L4 |
| `custom` | Any Hugging Face Diffusers repo (`model_id`) | T2V / I2V | Auto | Configurable | Repo-dep. | Auto |
| `demo` | Built-in zero-weight ffmpeg generator | T2V / I2V | — | `768×432` · 24fps | No | CPU / T4 |

---

## Comprehensive Model Parameters

`video_generate` exposes full model-specific controls while staying zero-config when omitted:
- **Conditioning**: `prompt`, `negative_prompt`, `ref_image` (first frame), `last_image` (end frame / FLF2V), `image_strength`, `enhance_prompt` (LTX-2.5 Gemma enhancer)
- **Geometry & Timing**: `aspect_ratio` (`16:9`/`9:16`/`1:1`/`4:3`/`3:4`/`3:2`/`2:3`), `width`, `height`, `duration`, `num_frames`, `fps` (auto-snapped cleanly per model's spatial stride & temporal grid)
- **Sampling & Model-Specific Guidance**: `steps`, `guidance_scale`, `guidance_scale_2` (Wan 2.2 MoE dual-expert), `flow_shift` (Wan UniPC scheduler), `embedded_guidance_scale` (HunyuanVideo), `use_dynamic_cfg` (CogVideoX 1.5), `seed`
- **LoRA & Hardware Tuning**: `lora_path`, `lora_weight_name`, `lora_scale`, `offload_mode` (`auto`/`none`/`model_cpu`/`sequential_cpu`/`disk`), `quantization` (`auto`/`none`/`fp8-cast`/`fp8-scaled-mm`/`bnb-4bit`/`bnb-8bit`), `dtype`, `video_vae` (`conv`/`diffusion`), `vae_tiling`, `vae_slicing`, `extra_params`
- **One-Stop In-VM Post-Processing (v1.3.0)**:
  - **Super-Resolution**: `upscale_2x: true` or `upscale_scale` (`1.0–4.0`) + `upscale_model` (`realesrgan-x2`, `realesrgan-x4`, `realesrgan-anime` via `spandrel`, audio-preserving)
  - **Optical-Flow Frame Interpolation**: `rife_2x: true` or `rife_multiplier` / `rife_target_fps` (RIFE v4.25, audio-preserving)
  - **Instant Motion QC & Chaining**: `qc_strip: true` (`qc_frames`, default 6) downloads `<stem>_qc.png`; `save_last_frame: true` downloads `<stem>_last_frame.png`
- **Multi-Shot Batch Queue (`video_generate_batch`, v1.3.0)**:
  - Render up to 32 shots sequentially on a single warm Colab VM with automatic Colab WebSocket disconnect self-healing (`max_session_retries`), optional `chain_last_frame`, automatic per-shot QC strips, incremental `batch_manifest.json`, and `stop_after: true` auto-shutdown.

---

## One-Click Universal Install

### 1. Avemo Service Marketplace
Install **`Colab Video Studio`** (`colab-video-studio`) in one click.

### 2. Any Stdio MCP Host (Claude, Cursor, Codex, LibTV, etc.)
```json
{
  "mcpServers": {
    "colab-video-studio": {
      "command": "uvx",
      "args": [
        "--quiet",
        "--from",
        "git+https://github.com/juliusyolo/colab-video-studio-mcp@v1.3.0",
        "colab-video-studio-mcp"
      ],
      "env": {
        "COLAB_VIDEO_MODEL": "wan-2.2-ti2v-5b",
        "COLAB_GPU": "AUTO",
        "COLAB_HIGH_MEM": "true",
        "COLAB_VIDEO_OUTPUT_DIR": "~/colab-video-outputs"
      }
    }
  }
}
```

### 3. Standalone CLI
```bash
uvx --quiet --from git+https://github.com/juliusyolo/colab-video-studio-mcp@v1.3.0 colab-video-studio models
uvx --quiet --from git+https://github.com/juliusyolo/colab-video-studio-mcp@v1.3.0 colab-video-studio doctor
uvx --quiet --from git+https://github.com/juliusyolo/colab-video-studio-mcp@v1.3.0 colab-video-studio generate \
  --model ltx-2.5 --aspect-ratio 9:16 --duration 5 --upscale-2x --rife-2x --qc-strip \
  --prompt "A cinematic 35mm tracking shot of glowing paper lanterns floating down a misty river at dusk."
uvx --quiet --from git+https://github.com/juliusyolo/colab-video-studio-mcp@v1.3.0 colab-video-studio batch \
  --shots-file storyboard.json --model ltx-2.5 --upscale-2x --rife-2x --chain-last-frame
uvx --quiet --from git+https://github.com/juliusyolo/colab-video-studio-mcp@v1.3.0 colab-video-studio stop --all
```

---

## One-Time Prerequisites
1. Install [`uv`](https://docs.astral.sh/uv/) (`google-colab-cli` is bundled automatically inside `uvx`).
2. Authenticate Google Colab once in a terminal: `uvx --from google-colab-cli colab --auth oauth2 sessions`.
3. Optional: set `hfToken` / `HF_TOKEN` only if using gated models such as `Lightricks/LTX-2.5`.

## License
MIT
