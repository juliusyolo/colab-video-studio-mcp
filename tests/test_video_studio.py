"""Unit and integration tests for Colab Video Studio (models, config, worker, client, MCP)."""

from __future__ import annotations

import builtins
import io
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from colab_video_studio import remote_worker
from colab_video_studio.client import ColabVideoClient
from colab_video_studio.config import VideoStudioConfig, load_config
from colab_video_studio.mcp_server import VideoStudioMcpServer
from colab_video_studio.models import (
    VIDEO_MODELS,
    normalize_video_model,
    resolve_num_frames,
    resolve_video_dimensions,
)

_FAKE_COLAB = r"""#!/usr/bin/env python3
import json, os, shutil, subprocess, sys
from pathlib import Path

STATE = Path(os.environ["FAKE_VIDEO_COLAB_STATE"])
STATE.mkdir(parents=True, exist_ok=True)
SF = STATE / "sessions.json"
F503 = STATE / "fail_503.json"
FDROP = STATE / "fail_drop_once.json"

def load_s():
    return json.loads(SF.read_text()) if SF.is_file() else {}
def save_s(d):
    SF.write_text(json.dumps(d))
def mpath(s, p):
    return STATE / "vms" / s / p.lstrip("/")

args = sys.argv[1:]
while args and args[0].startswith("--"):
    opt = args.pop(0)
    if opt in ("--auth", "--config") and args:
        args.pop(0)
cmd = args.pop(0)

if cmd == "version":
    print("Version: 0.8.1-fake"); sys.exit(0)
if cmd == "usage":
    print("Current balance: 999.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0"); sys.exit(0)
if cmd == "sessions":
    s = load_s()
    print("[colab] No active sessions found on server." if not s else "\n".join(s.keys()))
    sys.exit(0)
if cmd == "new":
    name, gpu = "default", "CPU"
    i = 0
    while i < len(args):
        if args[i] in ("-s", "--session"): name = args[i+1]; i += 2
        elif args[i] == "--gpu": gpu = args[i+1]; i += 2
        else: i += 1
    if F503.is_file() and gpu in json.loads(F503.read_text()):
        print(f"Backend returned HTTP 503 while allocating {gpu}", file=sys.stderr); sys.exit(1)
    s = load_s(); s[name] = {"gpu": gpu}; save_s(s)
    (STATE / "vms" / name / "content").mkdir(parents=True, exist_ok=True)
    print(f"Created {name} ({gpu})"); sys.exit(0)
if cmd == "status":
    name = "default"
    for i, t in enumerate(args):
        if t in ("-s", "--session") and i+1 < len(args): name = args[i+1]
    s = load_s()
    if name not in s: print("Session not found", file=sys.stderr); sys.exit(1)
    print(f"[{name}] Hardware: {s[name]['gpu']} IDLE"); sys.exit(0)
if cmd == "stop":
    s = load_s()
    if "--all" in args: s.clear()
    else:
        for i, t in enumerate(args):
            if t in ("-s", "--session") and i+1 < len(args): s.pop(args[i+1], None)
    save_s(s); print("Stopped"); sys.exit(0)
if cmd == "restart-kernel":
    print("Restarted"); sys.exit(0)
if cmd in ("upload", "download"):
    name, pos = "default", []
    i = 0
    while i < len(args):
        if args[i] in ("-s", "--session"): name = args[i+1]; i += 2
        else: pos.append(args[i]); i += 1
    if cmd == "upload":
        dst = mpath(name, pos[1]); dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(pos[0], dst)
    else:
        src = mpath(name, pos[0]); Path(pos[1]).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, pos[1])
    sys.exit(0)
if cmd == "exec":
    name, envp = "default", {}
    i = 0
    while i < len(args):
        if args[i] in ("-s", "--session"): name = args[i+1]; i += 2
        elif args[i] == "--env": k, v = args[i+1].split("=", 1); envp[k] = v; i += 2
        elif args[i] in ("--timeout", "-f", "--file"): i += 2
        else: i += 1
    code = sys.stdin.read()
    vm = STATE / "vms" / name
    env = dict(os.environ)
    for k, v in envp.items():
        env[k] = str(vm / v.lstrip("/")) if v.startswith("/content") else v
    jp_s = env.get("COLAB_VIDEO_JOB_PATH")
    if jp_s and os.path.isfile(jp_s):
        jp = Path(jp_s); job = json.loads(jp.read_text())
        if FDROP.is_file() and job.get("action") == "generate":
            drop_cfg = json.loads(FDROP.read_text())
            rem = int(drop_cfg.get("trigger_on_call", 0))
            if rem == 1:
                FDROP.unlink()
                print("RuntimeError: Connection was lost.", file=sys.stderr)
                sys.exit(1)
            elif rem > 1:
                drop_cfg["trigger_on_call"] = rem - 1
                FDROP.write_text(json.dumps(drop_cfg))
        for f in ("output_path", "result_path", "ref_image_path", "last_image_path", "qc_strip_path", "last_frame_path"):
            val = job.get(f)
            if isinstance(val, str) and val.startswith("/content"):
                job[f] = str(vm / val.lstrip("/"))
        jp.write_text(json.dumps(job))
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    sys.stdout.write(p.stdout.replace(str(vm) + "/", "/"))
    sys.stderr.write(p.stderr)
    sys.exit(p.returncode)
sys.exit(2)
"""


class ModelHelpersTests(unittest.TestCase):
    def test_aliases_and_geometry(self) -> None:
        self.assertEqual(normalize_video_model("ltx25"), "ltx-2.5")
        self.assertEqual(normalize_video_model("wan2.2"), "wan-2.2-ti2v-5b")
        self.assertEqual(normalize_video_model("hunyuan"), "hunyuan-video")
        self.assertEqual(normalize_video_model("cogvideox-i2v"), "cogvideox-1.5-5b-i2v")
        with self.assertRaises(ValueError):
            normalize_video_model("nonexistent-model")

        # 9:16 portrait snapped to 64px for LTX-2.5
        w, h = resolve_video_dimensions(VIDEO_MODELS["ltx-2.5"], aspect_ratio="9:16")
        self.assertEqual(w % 64, 0)
        self.assertEqual(h % 64, 0)
        self.assertLess(w, h)

        # 4k+1 for Wan 2.2, 8k+1 for LTX-2.5
        self.assertEqual(resolve_num_frames(None, 3.0, 24.0, 8, 121), 73)
        self.assertEqual(resolve_num_frames(82, None, 16.0, 4, 81), 81)

    def test_filter_kwargs_prevents_unexpected_arg_errors(self) -> None:
        def fake_pipe(prompt: str, width: int = 512, guidance_scale: float = 5.0) -> None:
            return None

        filtered = remote_worker._filter_kwargs(
            fake_pipe,
            {
                "prompt": "hi",
                "width": 832,
                "guidance_scale": 4.5,
                "guidance_scale_2": 3.0,
                "embedded_guidance_scale": 6.0,
                "use_dynamic_cfg": True,
            },
        )
        self.assertEqual(filtered, {"prompt": "hi", "width": 832, "guidance_scale": 4.5})


class IntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.fake = self.tmp / "fake_colab"
        self.fake.write_text(_FAKE_COLAB, encoding="utf-8")
        self.fake.chmod(self.fake.stat().st_mode | stat.S_IXUSR)
        self.state = self.tmp / "fake_state"
        self.state.mkdir()
        self._prev = os.environ.get("FAKE_VIDEO_COLAB_STATE")
        os.environ["FAKE_VIDEO_COLAB_STATE"] = str(self.state)
        self.cfg = VideoStudioConfig(
            colab_bin=str(self.fake),
            session_name="vid-test",
            gpu="AUTO",
            default_model="demo",
            output_dir=self.tmp / "out",
            state_dir=self.tmp / "state",
        ).validate()
        self.client = ColabVideoClient(self.cfg)

    def tearDown(self) -> None:
        if self._prev is None:
            os.environ.pop("FAKE_VIDEO_COLAB_STATE", None)
        else:
            os.environ["FAKE_VIDEO_COLAB_STATE"] = self._prev
        self._tmp.cleanup()

    def test_mcp_all_8_tools_and_503_fallback(self) -> None:
        (self.state / "fail_503.json").write_text(json.dumps(["A100"]))
        srv = VideoStudioMcpServer(self.client)
        reqs = [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "video_list_models", "arguments": {}}}),
            json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "video_start_session", "arguments": {"gpu": "AUTO"}}}),
            json.dumps({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "video_generate", "arguments": {"prompt": "Rainy neon alley", "model": "demo", "aspect_ratio": "9:16", "duration": 1.0, "flow_shift": 5.0}}}),
            json.dumps({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "video_stop_session", "arguments": {"stop_all": True}}}),
        ]
        out = io.StringIO()
        srv.serve_stdio(stdin=io.StringIO("\n".join(reqs) + "\n"), stdout=out)
        lines = [json.loads(x) for x in out.getvalue().splitlines() if x.strip()]
        self.assertEqual(len(lines), 6)

        tools = [t["name"] for t in lines[1]["result"]["tools"]]
        self.assertEqual(len(tools), 11)
        self.assertIn("video_list_models", tools)
        self.assertIn("video_generate", tools)
        self.assertIn("video_generate_batch", tools)
        self.assertIn("video_job_status", tools)
        self.assertIn("video_job_cancel", tools)

        models_body = json.loads(lines[2]["result"]["content"][0]["text"])
        model_ids = [m["id"] for m in models_body["models"]]
        for must_have in ("wan-2.2-ti2v-5b", "wan-2.2-t2v-14b", "ltx-2.5", "hunyuan-video", "cogvideox-1.5-5b", "custom"):
            self.assertIn(must_have, model_ids)

        start_body = json.loads(lines[3]["result"]["content"][0]["text"])
        self.assertEqual(start_body["gpu"], "L4")

        gen_body = json.loads(lines[4]["result"]["content"][0]["text"])
        self.assertTrue(gen_body["ok"])
        self.assertTrue(Path(gen_body["output_path"]).is_file())

    def test_async_job_detached_poll(self) -> None:
        srv = VideoStudioMcpServer(self.client)
        r1 = srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "video_generate",
                    "arguments": {
                        "prompt": "Async detached smoke clip",
                        "model": "demo",
                        "duration": 1.0,
                        "wait_seconds": 0,
                    },
                },
            }
        )
        body1 = json.loads(r1["result"]["content"][0]["text"])
        self.assertTrue(body1["ok"])
        self.assertIn("job_id", body1)

        r2 = srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "video_job_status",
                    "arguments": {"job_id": body1["job_id"], "wait_seconds": 20},
                },
            }
        )
        body2 = json.loads(r2["result"]["content"][0]["text"])
        self.assertTrue(body2["ok"], f"Unexpected job failure: {body2}")
        self.assertEqual(body2["status"], "completed")
        self.assertTrue(Path(body2["output_path"]).is_file())

    def test_ref_image_http_url_download(self) -> None:
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import threading

        png_bytes = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc`\x00\x00\x00\x02\x00\x01"
            b"\xe2!\xbc3\x00\x00\x00\x00IEND\xaeB`\x82"
        )

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(png_bytes)))
                self.end_headers()
                self.wfile.write(png_bytes)

            def log_message(self, format: str, *args: Any) -> None:
                pass

        httpd = HTTPServer(("127.0.0.1", 0), _Handler)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            res = self.client.generate(
                prompt="URL ref test",
                model="demo",
                ref_image=f"http://127.0.0.1:{port}/signed-frame?sig=abc",
                params={"duration": 1.0},
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["remote_metadata"]["mode"], "i2v")
            self.assertTrue(Path(res["output_path"]).is_file())
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_post_processing_helpers_and_stale_detection(self) -> None:
        from colab_video_studio.client import ColabVideoError

        opts = remote_worker._resolve_post_options({"upscale_2x": True, "rife_2x": True, "qc_strip": True, "save_last_frame": True})
        self.assertEqual(opts["upscale_scale"], 2.0)
        self.assertEqual(opts["upscale_model"], "realesrgan-x2")
        self.assertEqual(opts["rife_multiplier"], 2.0)
        self.assertTrue(opts["qc_strip"])
        self.assertTrue(opts["save_last_frame"])

        opts4 = remote_worker._resolve_post_options({"upscale_scale": 4.0, "rife_target_fps": 60})
        self.assertEqual(opts4["upscale_model"], "realesrgan-x4")
        self.assertEqual(opts4["rife_target_fps"], 60.0)

        self.assertTrue(
            ColabVideoClient._is_recoverable_session_error(
                ColabVideoError("Remote Colab execution did not return structured result: RuntimeError: Connection was lost.")
            )
        )
        self.assertFalse(
            ColabVideoClient._is_recoverable_session_error(
                ColabVideoError("Remote video worker error: RuntimeError: Connection was lost.")
            )
        )

    def test_single_generate_with_in_vm_post_processing(self) -> None:
        res = self.client.generate(
            prompt="Cinematic snowy canyon",
            model="demo",
            output_name="hero_clip.mp4",
            params={
                "width": 192,
                "height": 320,
                "fps": 16,
                "duration": 1.0,
                "upscale_2x": True,
                "rife_2x": True,
                "qc_strip": True,
                "qc_frames": 4,
                "save_last_frame": True,
            },
            stop_after=True,
        )
        self.assertTrue(res["ok"])
        self.assertTrue(res["session_stopped"])
        self.assertTrue(Path(res["output_path"]).is_file())
        self.assertTrue(Path(res["qc_strip_path"]).is_file())
        self.assertTrue(Path(res["last_frame_path"]).is_file())
        meta = res["remote_metadata"]
        self.assertEqual(meta["width"], 384)
        self.assertEqual(meta["height"], 640)
        self.assertAlmostEqual(meta["fps"], 32.0, places=1)
        self.assertIn("upscale", meta["post_processing"])
        self.assertIn("rife", meta["post_processing"])
        self.assertIn("qc_strip", meta["post_processing"])
        self.assertIn("last_frame", meta["post_processing"])

    def test_batch_chain_auto_recovery_and_auto_stop(self) -> None:
        # Simulate a stale Colab WebSocket disconnect on the 2nd shot
        (self.state / "fail_drop_once.json").write_text(json.dumps({"trigger_on_call": 2}))
        srv = VideoStudioMcpServer(self.client)
        r1 = srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 20,
                "method": "tools/call",
                "params": {
                    "name": "video_generate_batch",
                    "arguments": {
                        "model": "demo",
                        "width": 192,
                        "height": 320,
                        "fps": 16,
                        "duration": 1.0,
                        "seed": 100,
                        "upscale_2x": True,
                        "rife_2x": True,
                        "chain_last_frame": True,
                        "stop_after": True,
                        "wait_seconds": 30,
                        "shots": [
                            {"shot_id": "shot_00", "prompt": "Opening frosted pine canopy"},
                            {"shot_id": "shot_01", "prompt": "Plunging golden waterfall gorge"},
                            {"shot_id": "shot_02", "prompt": "Warm Gothic Christmas parlor"},
                        ],
                    },
                },
            }
        )
        body = json.loads(r1["result"]["content"][0]["text"])
        if body.get("status") == "running":
            r2 = srv.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 21,
                    "method": "tools/call",
                    "params": {
                        "name": "video_job_status",
                        "arguments": {"job_id": body["job_id"], "wait_seconds": 30},
                    },
                }
            )
            body = json.loads(r2["result"]["content"][0]["text"])

        self.assertTrue(body["ok"], f"Batch failed: {body}")
        self.assertEqual(body["succeeded_count"], 3)
        self.assertEqual(body["failed_count"], 0)
        self.assertGreaterEqual(body["session_recoveries"], 1)
        self.assertTrue(body["session_stopped"])
        self.assertFalse(self.client.session_exists("vid-test"))
        self.assertTrue(Path(body["manifest_path"]).is_file())
        self.assertEqual(len(body["results"]), 3)
        self.assertFalse(body["results"][0]["chained_from_prev"])
        self.assertTrue(body["results"][1]["chained_from_prev"])
        self.assertTrue(body["results"][2]["chained_from_prev"])
        self.assertEqual(body["results"][1]["remote_metadata"]["mode"], "i2v")
        self.assertEqual(body["results"][2]["remote_metadata"]["mode"], "i2v")
        for item in body["results"]:
            self.assertTrue(Path(item["output_path"]).is_file())
            self.assertTrue(Path(item["qc_strip_path"]).is_file())

    def test_manifest_matches_mcp_tools(self) -> None:
        from colab_video_studio import __version__
        from colab_video_studio.mcp_server import TOOL_DEFINITIONS

        manifest_path = Path(__file__).resolve().parent.parent / "manifest.avemo.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["version"], __version__)
        self.assertIn(f"@v{__version__}", " ".join(manifest["driver"]["args"]))
        manifest_names = [a["name"] for a in manifest["actions"]]
        server_names = [t["name"] for t in TOOL_DEFINITIONS]
        self.assertEqual(manifest_names, server_names)


if __name__ == "__main__":
    unittest.main()
