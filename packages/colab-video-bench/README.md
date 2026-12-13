# colab-video-bench

Lightweight, crash-resilient 3-track smoke benchmark for video-language models on Google Colab (`T4` / `L4`) using **HTTP 206 byte-range ZIP streaming** (fetches only the sampled `.mp4` files instead of 40+ GB of full archives).

## Tracks

- **Track A (`track_a_videomme`)**: Stratified `30`-clip sample (`seed=42`) from `lmms-lab/Video-MME` Short (`< 2 min`).
- **Track B (`track_b_mvbench`)**: `30` temporal-reasoning clips (`action_sequence`, `action_prediction`, `counterfactual_inference`, `fine_grained_action`) from `OpenGVLab/MVBench`, evaluating `num_frames=1` vs `num_frames=16` to measure **Temporal Delta**.
- **Track C (`track_c_needle`)**: Timestamp localization (`needle_manifest.json`), measuring **MAE (±s)** and **Recall@±2s**.

## Quick Start

```bash
# Dry-run pipeline verification (no GPU required)
python benchmark.py --dry-run --tracks all --limit 6 --frames 1,16

# Real local Colab GPU run
pip install -r requirements.txt
python benchmark.py --tracks all --limit 30 --frames 1,16 --model qwen-omni --baseline-mode reference

# Benchmark any live video-read-mcp / Colab / vLLM-Omni server
python benchmark.py --tracks all --limit 30 --frames 1,16 --model remote --backend-url https://<your-tunnel>.trycloudflare.com
```

## Dataset Licenses & Terms
This repository ships code and templates only—**never** redistributed Video-MME or MVBench media. Before running real benchmarks, review and accept the upstream research dataset terms on Hugging Face (`lmms-lab/Video-MME` and `OpenGVLab/MVBench`).
