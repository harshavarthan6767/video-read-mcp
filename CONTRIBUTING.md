# Contributing to `video-read-mcp`

1. Fork the repository and create a feature branch.
2. Install the MCP package in editable mode with dev dependencies:
   ```bash
   pip install -e "./packages/video-read-mcp[dev]"
   ```
3. Run linting, unit/MCP tests, and the benchmark dry-run before opening a PR:
   ```bash
   ruff check .
   pytest tests/ -v
   python packages/colab-video-bench/benchmark.py --dry-run --tracks all --limit 4 --frames 1,16
   ```
4. Never commit downloaded Video-MME or MVBench media clips or fabricated benchmark numbers.
