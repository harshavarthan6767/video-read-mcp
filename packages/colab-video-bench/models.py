"""Model wrapper interfaces for the Colab Video Model Benchmark Suite."""

from __future__ import annotations

import hashlib
import os
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

import cv2


def get_video_duration_sec(video_path: str) -> float:
    """Read video duration in seconds via OpenCV without writing frames to disk."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0.0
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        return (frames / fps) if fps > 0 else 0.0
    finally:
        cap.release()


def sample_uniform_pil_frames(video_path: str, num_frames: int) -> list[Any]:
    """Sample `num_frames` RGB PIL images uniformly in memory (used by 1-frame / multi-frame ablations)."""
    from PIL import Image

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            raise RuntimeError(f"Empty video: {video_path}")
        if num_frames <= 1:
            indices = [total // 2]
        else:
            indices = sorted({min(total - 1, int(round(i * (total - 1) / (num_frames - 1)))) for i in range(num_frames)})

        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if ok and bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frames.append(Image.fromarray(rgb))
        if not frames:
            raise RuntimeError(f"Failed to decode frames from {video_path}")
        return frames
    finally:
        cap.release()


class BaseVideoModel(ABC):
    """Unified interface for local Colab models, Astra 6.3 API, and dry-run mock models."""

    name: str = "base"
    supports_audio: bool = False
    is_dry_run: bool = False

    @abstractmethod
    def predict(
        self,
        video_path: str,
        prompt: str,
        num_frames: int = 16,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run inference on `video_path` and return:
        {raw_output, parsed_answer, latency_sec, peak_vram_mb, ...}
        """


class DummyMockModel(BaseVideoModel):
    """Deterministic dummy model used ONLY by `--dry-run` to validate pipeline wiring."""

    def __init__(self) -> None:
        self.name = "DummyMockModel"
        self.supports_audio = False
        self.is_dry_run = True

    def predict(
        self,
        video_path: str,
        prompt: str,
        num_frames: int = 16,
        **kwargs: Any,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        digest = int(hashlib.md5(f"{Path(video_path).name}:{num_frames}:{prompt[:40]}".encode()).hexdigest(), 16)
        task_kind = kwargs.get("task_kind", "mcq")
        if task_kind == "timestamp":
            sec = round(1.0 + (digest % 110) / 10.0, 1)
            raw = f"The target event occurs at {sec} seconds."
        else:
            choices = ["A", "B", "C", "D"]
            raw = f"Answer: {choices[digest % 4]}"
        return {
            "raw_output": raw,
            "parsed_answer": None,  # Populated by benchmark runner's strict parser
            "latency_sec": round(time.perf_counter() - t0 + 0.01, 4),
            "peak_vram_mb": 0.0,
            "audio_enabled": False,
        }


class LocalColabModel(BaseVideoModel):
    """Colab GPU model wrapper with CUDA peak VRAM tracking and cache cleanup.

    Defaults to our verified 4-bit `Qwen/Qwen2.5-Omni-3B` Thinker-only pipeline.
    To plug in your own custom model, replace the body of `_load_model()` and `_infer()`.
    """

    QWEN_OMNI_SYSTEM_PROMPT = (
        "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
        "capable of perceiving auditory and visual inputs, as well as generating text and speech."
    )

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-Omni-3B",
        use_audio: bool = True,
        four_bit: Optional[bool] = None,
        max_pixels: int = 360 * 420,
    ) -> None:
        self.name = model_id
        self.model_id = model_id
        self.use_audio = use_audio
        self.supports_audio = use_audio
        self.four_bit = four_bit
        self.max_pixels = max_pixels
        self._model = None
        self._processor = None
        self._load_model()

    def _load_model(self) -> None:
        """Load the local video-language model onto CUDA/CPU.

        TODO: Replace this method if evaluating a non-Qwen2.5-Omni architecture.
        """
        import torch
        from transformers import (
            BitsAndBytesConfig,
            Qwen2_5OmniProcessor,
            Qwen2_5OmniThinkerForConditionalGeneration,
        )

        has_cuda = torch.cuda.is_available()
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if has_cuda else 0.0
        use_4bit = (vram_gb < 18.0) if (self.four_bit is None and has_cuda) else bool(self.four_bit)

        self._processor = Qwen2_5OmniProcessor.from_pretrained(self.model_id)
        kwargs: dict[str, Any] = {
            "device_map": "auto" if has_cuda else "cpu",
            "torch_dtype": torch.float16 if has_cuda else torch.float32,
        }
        if use_4bit and has_cuda:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
        self._model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(self.model_id, **kwargs)
        self._model.eval()

    def _infer(self, video_path: str, prompt: str, num_frames: int) -> tuple[str, bool]:
        """Run inference for `num_frames` (1-frame center ablation vs multi-frame + audio).

        TODO: Replace this method if wrapping your own `predict(video_path, prompt, num_frames)`.
        """
        import subprocess

        import torch
        from qwen_omni_utils import process_mm_info

        # Check whether video actually contains an audio track
        has_audio = False
        if self.use_audio and num_frames > 1:
            try:
                out = subprocess.check_output(
                    ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_type", "-of", "csv=p=0", video_path],
                    text=True,
                ).strip()
                has_audio = len(out) > 0
            except Exception:
                has_audio = False

        if num_frames <= 1:
            # Strict 1-frame ablation: duplicate the exact center frame once to satisfy Qwen2.5-VL's
            # temporal_patch_size=2 with zero motion information and audio disabled.
            center = sample_uniform_pil_frames(video_path, 1)[0]
            video_payload: Any = [center, center]
            effective_audio = False
        else:
            video_payload = video_path
            effective_audio = has_audio

        video_ele: dict[str, Any] = {
            "type": "video",
            "video": video_payload,
            "max_pixels": int(self.max_pixels),
        }
        if isinstance(video_payload, str):
            # Pass nframes cleanly as an even multiple >= 2 for Qwen2.5 temporal conv
            video_ele["nframes"] = max(2, int(num_frames) - (int(num_frames) % 2))

        conversation = [
            {"role": "system", "content": [{"type": "text", "text": self.QWEN_OMNI_SYSTEM_PROMPT}]},
            {"role": "user", "content": [video_ele, {"type": "text", "text": prompt}]},
        ]
        text = self._processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        audios, images, videos = process_mm_info(conversation, use_audio_in_video=effective_audio)

        proc_kwargs: dict[str, Any] = {
            "text": text,
            "audio": audios if effective_audio else None,
            "images": images,
            "videos": videos,
            "return_tensors": "pt",
            "padding": True,
            "load_audio_from_video": effective_audio,
            "cap_pixels_per_frame": True,
        }
        if effective_audio and audios:
            proc_kwargs["audio_from_video_indices"] = list(range(len(audios)))

        inputs = self._processor(**proc_kwargs).to(self._model.device)
        im_end_id = self._processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
        eos_ids = [i for i in {self._processor.tokenizer.eos_token_id, im_end_id} if i is not None and i >= 0]

        with torch.inference_mode():
            out_ids = self._model.generate(
                **inputs,
                use_audio_in_video=effective_audio,
                max_new_tokens=96,
                do_sample=False,
                repetition_penalty=1.1,
                eos_token_id=eos_ids,
                pad_token_id=self._processor.tokenizer.pad_token_id or self._processor.tokenizer.eos_token_id,
            )

        generated = out_ids[:, inputs["input_ids"].shape[1]:]
        raw = self._processor.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
        return raw, effective_audio

    def predict(
        self,
        video_path: str,
        prompt: str,
        num_frames: int = 16,
        **kwargs: Any,
    ) -> dict[str, Any]:
        import gc

        import torch

        has_cuda = torch.cuda.is_available()
        if has_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        raw_output, audio_enabled = self._infer(video_path, prompt, num_frames)
        if has_cuda:
            torch.cuda.synchronize()
            peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
        else:
            peak_mb = 0.0
        latency = round(time.perf_counter() - t0, 4)

        if has_cuda:
            gc.collect()
            torch.cuda.empty_cache()

        return {
            "raw_output": raw_output,
            "parsed_answer": None,
            "latency_sec": latency,
            "peak_vram_mb": peak_mb,
            "audio_enabled": audio_enabled,
        }


class RemoteOmniBenchModel(BaseVideoModel):
    """Evaluates a live Colab FastAPI / vLLM-Omni server via POST /analyze."""

    def __init__(
        self,
        endpoint_url: str,
        api_key: str = "",
        use_audio: bool = True,
        name: str = "remote-omni",
    ) -> None:
        self.endpoint_url = endpoint_url.strip().rstrip("/")
        self.api_key = api_key.strip()
        self.use_audio = use_audio
        self.supports_audio = use_audio
        self.name = name

    def predict(
        self,
        video_path: str,
        prompt: str,
        num_frames: int = 16,
        **kwargs: Any,
    ) -> dict[str, Any]:
        import requests

        dur = max(get_video_duration_sec(video_path), 1.0)
        fps = max(0.5, round(num_frames / dur, 2)) if num_frames > 1 else 0.5
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        t0 = time.perf_counter()
        with Path(video_path).open("rb") as fh:
            resp = requests.post(
                f"{self.endpoint_url}/analyze",
                data={
                    "prompt": prompt,
                    "fps": str(fps),
                    "use_audio": str(self.use_audio and num_frames > 1).lower(),
                    "max_new_tokens": "96",
                },
                files={"file": (Path(video_path).name, fh, "video/mp4")},
                headers=headers,
                timeout=300,
            )
        resp.raise_for_status()
        data = resp.json()
        return {
            "raw_output": str(data.get("answer", "")).strip(),
            "parsed_answer": None,
            "latency_sec": round(time.perf_counter() - t0, 4),
            "peak_vram_mb": 0.0,
            "audio_enabled": bool(data.get("used_audio", False)),
        }


# Only include documented published numbers; unverified tracks remain None (never fabricated).
PUBLISHED_ASTRA_REFERENCE: dict[str, Any] = {
    "model": "gpt-6.3-astra (Published Reference)",
    "notes": "Published figures only (LVBench=90.6% at $0.26/answer). Tracks without official published scores remain null.",
    "lvbench_accuracy_pct": 90.6,
    "lvbench_cost_usd_per_answer": 0.26,
    "tracks": {
        "videomme_short_acc_pct": None,
        "mvbench_acc_pct": None,
        "mvbench_temporal_delta_pct": None,
        "needle_mae_sec": None,
    },
}


class AstraBaselineModel(BaseVideoModel):
    """Baseline wrapper supporting live `gpt-6.3-astra` API calls or published reference metrics."""

    def __init__(self, mode: str = "reference", api_key: Optional[str] = None) -> None:
        if mode not in ("reference", "api"):
            raise ValueError("AstraBaselineModel mode must be 'reference' or 'api'")
        self.mode = mode
        self.name = "gpt-6.3-astra"
        self.supports_audio = True
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY", "").strip()
        self._client = None
        if self.mode == "api":
            if not self._api_key:
                raise EnvironmentError("OPENAI_API_KEY is required when baseline mode='api'")
            from openai import OpenAI

            self._client = OpenAI(api_key=self._api_key)

    def predict(
        self,
        video_path: str,
        prompt: str,
        num_frames: int = 16,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if self.mode == "reference":
            raise RuntimeError("AstraBaselineModel(mode='reference') provides published aggregate scores only; use get_reference_summary().")

        t0 = time.perf_counter()
        with Path(video_path).open("rb") as fh:
            uploaded = self._client.files.create(file=fh, purpose="user_data")

        try:
            resp = self._client.responses.create(
                model="gpt-6.3-astra",
                input=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_video", "file_id": uploaded.id},
                            {"type": "input_text", "text": prompt},
                        ],
                    }
                ],
            )
            raw = getattr(resp, "output_text", None) or str(resp)
        finally:
            try:
                self._client.files.delete(uploaded.id)
            except Exception:
                pass

        return {
            "raw_output": raw.strip(),
            "parsed_answer": None,
            "latency_sec": round(time.perf_counter() - t0, 4),
            "peak_vram_mb": 0.0,
            "audio_enabled": True,
        }

    @staticmethod
    def get_reference_summary() -> dict[str, Any]:
        return PUBLISHED_ASTRA_REFERENCE


def judge_open_ended(
    question: str,
    reference_answer: str,
    model_answer: str,
    judge_model: str = "gpt-4.1-mini",
) -> dict[str, Any]:
    """Optional LLM-as-a-Judge hook scoring Factual Accuracy, Temporal Order, and Hallucination Rate (1-5)."""
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return {"skipped": True, "reason": "OPENAI_API_KEY not set"}

    import json

    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    judge_prompt = (
        "Score the model's video answer against the reference on a 1-5 integer scale "
        "(5=best for factual_accuracy & temporal_order; 1=no hallucinations, 5=severe hallucinations for hallucination_rate). "
        "Return strict JSON only: "
        '{"factual_accuracy": int, "temporal_order": int, "hallucination_rate": int, "notes": str}\n\n'
        f"Question: {question}\nReference: {reference_answer}\nModel Answer: {model_answer}"
    )
    resp = client.responses.create(model=judge_model, input=judge_prompt)
    text = getattr(resp, "output_text", "").strip()
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return {"skipped": False, "parse_error": True, "raw": text}
    try:
        return {"skipped": False, **json.loads(m.group(0))}
    except Exception:
        return {"skipped": False, "parse_error": True, "raw": text}
