# `video-read-mcp`

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/harshavarthan6767/video-read-mcp/blob/main/notebooks/colab_omni_server.ipynb)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](packages/video-read-mcp/pyproject.toml)

**Backend-agnostic agentic video perception for any AI coding agent**, modeled after GPT-6.3 Astra's `video_read(start, end, fps)` coarse-to-fine workflow.

Instead of blindly dumping periodic screenshots into context or locking you into one cloud vendor, `video-read-mcp` pairs a zero-GPU **CPU Event Radar** (`video_index`) with a pluggable **`video_read`** tool so your outer AI agent (Claude, Gemini, GPT, or local models) locates motion/scene/audio spikes locally and inspects only targeted windows at high FPS across **Google Colab / vLLM-Omni**, **Gemini**, **OpenAI**, or offline **Ollama** — or directly over HTTP.

```mermaid
flowchart LR
    Agent["Outer AI Agent (Claude / Gemini / GPT / Local)"] -->|"1. video_index"| CPU["CPU Event Radar (OpenCV diff + Scene Cuts + Audio RMS, 0 GPU tokens)"]
    CPU -->|"Candidate Windows + Timestamps"| Agent
    Agent -->|"2. video_read: start to end @ fps"| Router["Pluggable Backend Router"]
    Router --> B1["Colab / vLLM-Omni (Qwen2.5-Omni / Qwen3-Omni)"]
    Router --> B2["Gemini API (Native Video+Audio)"]
    Router --> B3["OpenAI API (gpt-6.3-astra)"]
    Router --> B4["Ollama Local (Qwen2.5-VL / MiniCPM-V)"]
```

---

## Process Demos — 100% Real Footage, Live App, Closed-Loop Humanoid & Neon Postgres Audit

Every demo below uses **real media and live tool calls** (no synthetic/placeholder test clips) executed end-to-end through MCP stdio -> Colab `Tesla T4` (`Qwen/Qwen2.5-Omni-3B`, 4-bit) and audited in a live **Neon Postgres** database (`frosty-mode-84627390`, tables `vrm_verification_runs` & `vrm_humanoid_cycles`). Click any HD MP4 link for the full `1280×720` recording.

| Process & Real Source | Interactive Preview | Verified Pipeline & Neon SQL Audit |
| --- | :---: | --- |
| **1. Real OSS Next.js App · HTTP 502 Glitch**<br>[`neondatabase/examples` (`01-getting-started`)](https://github.com/neondatabase/examples) in Chromium<br>[HD MP4 (`0.15 MB`)](assets/demos/01_real_app_502_glitch.mp4) | ![Real Demo 01: OSS Next.js App HTTP 502 Glitch](assets/demos/01_real_app_502_glitch.gif) | `video_index` scanned `16.32s` in `0.754s` CPU, localized the `502` failure spike (`7.2–9.2s`, `peak 8.2s`, `score 6.39`), and `video_read(5.0 fps)` read `"502 ... Bad Gateway: Neon edge action upstream failed"`. Logged as Neon `vrm_verification_runs` row `#1` (`verified=true`). |
| **2. Closed-Loop AI Driving MuJoCo DR02 Humanoid**<br>Real `DR02-std` (`dr02_std_mjx.xml` + `ckpt_stage3_omni_walk.pt`)<br>[HD MP4 (`0.74 MB`)](assets/demos/02_ai_driven_humanoid_mujoco.mp4) | ![Real Demo 02: Closed-Loop AI Driving MuJoCo Humanoid](assets/demos/02_ai_driven_humanoid_mujoco.gif) | Over 5 live `2.4s` cycles (`12.0s`), `video_read` inspected `overview_cam` + `head_cam` POV, observed obstacles (orange crate, blue barrel, green poles), and returned live `(vx, vy, yaw_rate)` steering commands logged to Neon `vrm_humanoid_cycles` rows `#1–#5` and `vrm_verification_runs` row `#2`. |
| **3. Real OSS Next.js App · Multi-Step Timeline**<br>[`neondatabase/examples` (`01-getting-started`)](https://github.com/neondatabase/examples) + Drizzle/Neon<br>[HD MP4 (`0.14 MB`)](assets/demos/03_real_app_timeline.mp4) | ![Real Demo 03: OSS Next.js App Timeline](assets/demos/03_real_app_timeline.gif) | `video_index` scanned `23.08s` in `1.168s` CPU (`peak 1.44s`, `score 9.652`), and `extract_video_timeline(fps=1.0)` returned chronological JSON covering task creation, checkboxes, and page reload persistence. Logged as Neon `vrm_verification_runs` row `#3`. |
| **4. Real OpenCV Oxford Street CCTV Triage**<br>[`opencv/opencv` (`vtest.avi`, Apache-2.0)](https://github.com/opencv/opencv/blob/master/samples/data/vtest.avi)<br>[HD MP4 (`0.74 MB`)](assets/demos/04_real_cctv_triage.mp4) | ![Real Demo 04: Real Oxford Street CCTV Triage](assets/demos/04_real_cctv_triage.gif) | `video_index` scanned `25.0s` of real street CCTV in `0.378s` CPU (`peak 23.2s`, `score 2.247`), and `video_read(22.2, 24.2, 3.0 fps)` identified pedestrians, tripod camera operator, white/blue vans, cones, and pole sign. Logged as Neon `vrm_verification_runs` row `#4`. |

---

## 1. Installation

### Option A — Install directly from GitHub (recommended for users)
```bash
pip install "git+https://github.com/harshavarthan6767/video-read-mcp.git#subdirectory=packages/video-read-mcp"

# Include Gemini & OpenAI official SDKs if you want cloud backends too:
pip install "video-read-mcp[all] @ git+https://github.com/harshavarthan6767/video-read-mcp.git#subdirectory=packages/video-read-mcp"
```

### Option B — Clone for local development
```bash
git clone https://github.com/harshavarthan6767/video-read-mcp.git
cd video-read-mcp
pip install -e "./packages/video-read-mcp[all,dev]"
```

Verify the MCP server CLI and local CPU radar are available:
```bash
python -c "import video_read_mcp; print('video-read-mcp ready')"
video-read-mcp --help
```

*(Optional)* Install `ffmpeg` / `ffprobe` on your machine if you want local RMS audio-spike extraction in `video_index`. Visual frame diff and scene-cut detection work out of the box with pure OpenCV.

---

## 2. Host the Free GPU Server on Google Colab

`notebooks/colab_omni_server.ipynb` starts a native audio+video FastAPI server powered by `Qwen/Qwen2.5-Omni-3B` (4-bit NF4 on a free `16 GB` `Tesla T4`, or auto-upgrades to `Qwen/Qwen2.5-Omni-7B` on `L4`/`A100` `>= 22 GB` VRAM) and exposes it over a public HTTPS tunnel.

1. Click **[Open In Colab](https://colab.research.google.com/github/harshavarthan6767/video-read-mcp/blob/main/notebooks/colab_omni_server.ipynb)**.
2. Select **Runtime -> Change runtime type -> `T4 GPU`** (free tier works cleanly; model takes ~14.5 GB RAM + ~4.7 GB VRAM).
3. *(Optional)* Protect your public endpoint with a Bearer token before running Cell 5:
   ```python
   import os
   os.environ["OMNI_VIDEO_API_KEY"] = "your-secret-token"
   ```
4. Run Cells **1 -> 5** in order:
   - **Cell 1:** Installs `transformers>=4.51.0`, `accelerate`, `bitsandbytes`, `qwen-omni-utils[decord]`, `fastapi`, `uvicorn`, `opencv-python`, and `cloudflared`.
   - **Cell 2:** Downloads and quantizes `Qwen/Qwen2.5-Omni-3B` (or `7B` on L4/A100).
   - **Cell 3:** Defines `analyze_video_native()` with `transformers` v5 audio/video fixes (`load_audio_from_video`, `audio_from_video_indices`, `eos_token_id`, `cap_pixels_per_frame`, and `< 0.8s` `torchcodec` window clamping).
   - **Cell 4:** Runs an offline synthetic audio+visual sanity check.
   - **Cell 5:** Launches `uvicorn` on `127.0.0.1:8000` and brings up an HTTPS tunnel automatically:
     1. Tries Cloudflare Quick Tunnel (`*.trycloudflare.com`).
     2. If Cloudflare returns `429` or times out from Colab's shared IP, automatically falls back to **Pinggy SSH (`a.pinggy.io`)**.
     3. If Pinggy is unavailable, automatically falls back to **`localhost.run` (`*.lhr.life`)**.
5. Copy the printed public URL:
   ```text
   ================================================================
   video-read-mcp COLAB SERVER LIVE AT: https://<your-tunnel>.free.pinggy.net
   ================================================================
   ```

> **Tip (Colab CLI):** You can also launch and stop headless Colab runtimes from your terminal using `colab new -s omni-server --gpu T4` and `colab stop -s omni-server` to conserve compute units.

---

## 3. Use as a Standalone HTTP API (Without MCP)

Once the Colab notebook (or any self-hosted vLLM/FastAPI instance running Cell 5) is up, any language or script can call the REST endpoints directly.

### API Endpoints

| Method & Path | Purpose | Key Parameters |
| --- | --- | --- |
| `GET /health` | Check model readiness & GPU VRAM | None |
| `POST /index` | Server-side motion spike locator | Multipart `file`, `top_k` (`int`, default `5`) |
| `POST /analyze` | Targeted `video_read` / full-clip inference | `file` or `video_url`, `prompt`, `fps` (`1.5`), `start_sec`, `end_sec`, `use_audio` (`true`), `max_pixels` (`151200`), `max_new_tokens` (`512`) |
| `POST /timeline` | Chronological JSON event extraction | `file` or `video_url`, `focus`, `fps` (`1.0`), `use_audio` (`true`) |

*(If you set `OMNI_VIDEO_API_KEY` on Colab, pass `-H "Authorization: Bearer your-secret-token"` on `/index`, `/analyze`, and `/timeline`.)*

### `curl` Examples

```bash
ENDPOINT="https://<your-tunnel-url>"

# 1. Health check
curl -s "$ENDPOINT/health"

# 2. Scan for motion spikes
curl -s -X POST "$ENDPOINT/index" \
  -F "file=@./assets/demos/04_real_cctv_triage.mp4" \
  -F "top_k=3"

# 3. Inspect a targeted window at high FPS (Astra video_read style)
curl -s -X POST "$ENDPOINT/analyze" \
  -F "file=@./assets/demos/04_real_cctv_triage.mp4" \
  -F "start_sec=3.0" \
  -F "end_sec=6.0" \
  -F "fps=4.0" \
  -F "use_audio=false" \
  -F "prompt=Describe the scene, pedestrians, and overlay telemetry."

# 4. Extract chronological timeline JSON
curl -s -X POST "$ENDPOINT/timeline" \
  -F "file=@./assets/demos/03_real_app_timeline.mp4" \
  -F "fps=1.0"
```

### Python (`httpx`) Example

```python
import httpx

ENDPOINT = "https://<your-tunnel-url>"
HEADERS = {}  # Add {"Authorization": "Bearer your-secret-token"} if OMNI_VIDEO_API_KEY is set

with httpx.Client(timeout=180.0) as client:
    print("Health:", client.get(f"{ENDPOINT}/health").json())

    with open("recording.mp4", "rb") as f:
        resp = client.post(
            f"{ENDPOINT}/analyze",
            headers=HEADERS,
            files={"file": ("recording.mp4", f, "video/mp4")},
            data={
                "prompt": "Read any transient error banner and describe what triggered it.",
                "start_sec": 7.2,
                "end_sec": 9.2,
                "fps": 5.0,
                "use_audio": "false",
            },
        )
    resp.raise_for_status()
    print(resp.json()["answer"])
```

---

## 4. Connect to Any AI Agent via MCP

Add `video-read-mcp` to your MCP client configuration (Antigravity `mcp_config.json`, Claude Code `.mcp.json`, Cursor, or Windsurf):

```json
{
  "mcpServers": {
    "video-read": {
      "command": "video-read-mcp",
      "args": []
    }
  }
}
```

Or invoke directly through your virtual environment Python interpreter:

```json
{
  "mcpServers": {
    "video-read": {
      "command": "/path/to/venv/bin/python",
      "args": ["-m", "video_read_mcp.server"]
    }
  }
}
```

### Switch Backends Dynamically at Runtime (`configure_backend`)
From inside chat (or via MCP client), select any supported backend—your choice persists to `~/.config/video_read_mcp/config.json`:

- **Free Colab T4 / Remote Omni:**
  ```python
  configure_backend(backend="remote_omni", endpoint_url="https://<your-tunnel-url>", api_key="")
  ```
- **Google Gemini API (Native Video + Audio):**
  ```python
  configure_backend(backend="gemini", api_key="YOUR_GEMINI_API_KEY", model="gemini-2.5-flash")
  ```
- **OpenAI API (`gpt-6.3-astra` or `gpt-4o`):**
  ```python
  configure_backend(backend="openai", api_key="YOUR_OPENAI_API_KEY", model="gpt-6.3-astra")
  ```
- **100% Offline Ollama (e.g. `qwen2.5vl:7b` / `minicpm-v`):**
  ```python
  configure_backend(backend="ollama", model="qwen2.5vl:7b", ollama_host="http://127.0.0.1:11434")
  ```

---

## 5. How to Operate (`video-read-mcp` Tools & Playbook)

| Tool | Runs Where | Parameters | Purpose |
| --- | --- | --- | --- |
| `get_video_info` | Local CPU | `video_path` | Read duration, FPS, resolution, and frame count instantly (`0` tokens). |
| `video_index` | Local CPU | `video_path`, `top_k=5`, `sample_fps=4.0`, `window_pad_sec=1.0` | **CPU Event Radar:** detects visual frame diffs, 3D BGR histogram scene cuts, and audio RMS peaks (`ffmpeg`), returning ranked `[start_sec, end_sec]` windows. |
| `video_read` | Active Backend | `source`, `start`, `end`, `question`, `fps=5.0`, `use_audio=True`, `max_pixels=235200`, `backend=None` | Inspect a targeted `[start, end]` window at high FPS and resolution (supports local paths or `http(s)://` URLs). |
| `watch_video` | Active Backend | `source`, `question`, `fps=1.5`, `start_sec=None`, `end_sec=None`, `use_audio=True`, `max_new_tokens=512`, `backend=None` | Coarse overview pass over a full clip or time slice without extracting standalone screenshots. |
| `extract_video_timeline` | Active Backend | `source`, `focus="..."`, `fps=1.0`, `use_audio=True`, `backend=None` | Produce a chronological JSON array of visual events, UI transitions, and audio cues. |
| `configure_backend` | Local Config | `backend`, `endpoint_url`, `api_key`, `model`, `ollama_host` | Switch and `/health`-verify `remote_omni`, `gemini`, `openai`, or `ollama`. |

### Recommended Agent Workflow (Coarse-to-Fine)
1. **Probe & Scan (`0 GPU tokens`):** Call `video_index(video_path="...", top_k=4)` to locate candidate timestamps (`start_sec`, `end_sec`, `peak_sec`, `score`, `kind`).
2. **Surgical Zoom (`video_read`):** Inspect only the highest-scoring window(s) at `4.0–6.0 FPS`:
   `video_read(source="...", start=7.2, end=9.2, fps=5.0, question="What error banner appeared?")`.
3. **Timeline Synthesis (`extract_video_timeline`):** For multi-scene UI walkthroughs or robotics episodes, run `extract_video_timeline(source="...", fps=1.0)` for structured JSON logs.

---

## 6. Packages, Smoke Benchmarks & RL Training

- **`packages/video-read-mcp/`**: Installable MCP server & backend router (`remote_omni`, `gemini`, `openai`, `ollama`) + unit tests in [`tests/`](tests/).
- **`packages/colab-video-bench/`**: Lightweight 3-track smoke benchmark (`Video-MME` Short, `MVBench` 1F vs. 16F Temporal Delta, `Needle-in-a-Video` MAE) using **HTTP 206 byte-range ZIP extraction** (downloads only sampled clips instead of 40+ GB archives).
- **`notebooks/zoom_rl_grpo_train.ipynb`**: Phase 2 SFT + GRPO recipe (inspired by *Time-R1* `tIoU` and *Zoom-Zero*) for training a small model's `<video_read>` zoom policy.

### Observed Colab `Tesla T4` Smoke-Benchmark Results (`30`-Clip Sample)
> **Honest positioning:** These numbers are a `30`-clip smoke benchmark on a free `Tesla T4` (`4-bit` `Qwen/Qwen2.5-Omni-3B`), not a full-dataset leaderboard claim or direct parity with frontier `gpt-6.3-astra`.

| Model | Accuracy (%) | Video-MME Short (%) | MVBench 16F (%) | Temporal Delta (16F - 1F) | Needle MAE (±s) | Recall@±2s (%) | Peak VRAM | Parse Errors |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen2.5-Omni-3B` (4-bit Thinker) | **65.0%** | **66.7%** (20/30) | **63.3%** (19/30) | **+26.7%** (36.7% → 63.3%) | **1.90s** | **66.7%** (4/6 synthetic) | **4.69 GB** | **0** |
| `gpt-6.3-astra` (Published Reference) | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 0 |

*(Published `gpt-6.3-astra` reference on LVBench is `90.6%` at `$0.26`/answer; tracks without an official published score remain `N/A` unless evaluated live via `--baseline-mode api`.)*

---

## Dataset Licenses
This repository distributes code and templates only—never redistributed Video-MME or MVBench media. Accept the upstream research terms on Hugging Face (`lmms-lab/Video-MME`, `OpenGVLab/MVBench`) before running `colab-video-bench`.

## License
Apache-2.0 — see [LICENSE](LICENSE).
