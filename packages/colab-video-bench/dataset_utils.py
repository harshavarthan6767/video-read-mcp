"""On-demand dataset streaming (HTTP 206 byte-range ZIP extraction) and Track A/B/C loaders."""

from __future__ import annotations

import io
import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests

# MVBench task -> remote zip & internal prefix on OpenGVLab/MVBench
MVBENCH_ZIP_MAP: dict[str, tuple[str, str]] = {
    "action_sequence": ("video/star.zip", "star/Charades_v1_480/"),
    "action_prediction": ("video/star.zip", "star/Charades_v1_480/"),
    "counterfactual_inference": ("video/clevrer.zip", "clevrer/video_validation/"),
    "fine_grained_action": ("video/Moments_in_Time_Raw.zip", "Moments_in_Time_Raw/videos/"),
    "action_antonym": ("video/ssv2_video.zip", "ssv2_video/"),
    "unexpected_action": ("video/FunQA_test.zip", "FunQA_test/"),
}


class HttpRangeFile(io.RawIOBase):
    """Seekable HTTP range file so zipfile.ZipFile downloads only requested members."""

    def __init__(self, url: str, chunk_bytes: int = 2 * 1024 * 1024) -> None:
        self.url = url
        self.session = requests.Session()
        head = self.session.head(url, allow_redirects=True, timeout=25)
        head.raise_for_status()
        self.size = int(head.headers["Content-Length"])
        self.pos = 0
        self.chunk = chunk_bytes
        self._cache: dict[int, bytes] = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = max(0, offset)
        elif whence == io.SEEK_CUR:
            self.pos = max(0, self.pos + offset)
        elif whence == io.SEEK_END:
            self.pos = max(0, self.size + offset)
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self.size - self.pos
        if size <= 0 or self.pos >= self.size:
            return b""
        end = min(self.size, self.pos + size)
        out = bytearray()
        cur = self.pos
        while cur < end:
            blk = cur // self.chunk
            if blk not in self._cache:
                b0 = blk * self.chunk
                b1 = min(self.size - 1, b0 + self.chunk - 1)
                resp = self.session.get(
                    self.url,
                    headers={"Range": f"bytes={b0}-{b1}"},
                    allow_redirects=True,
                    timeout=60,
                )
                resp.raise_for_status()
                self._cache[blk] = resp.content
                # Cap in-memory block cache to ~64 MB per archive
                if len(self._cache) > 32:
                    self._cache.pop(next(iter(self._cache)))
            data = self._cache[blk]
            off = cur % self.chunk
            take = min(len(data) - off, end - cur)
            out.extend(data[off : off + take])
            cur += take
        self.pos = end
        return bytes(out)


def extract_member_from_remote_zip(zip_url: str, member_path: str, dest_path: Path) -> Path:
    """Extract one file from a remote zip via HTTP byte-range requests without downloading the whole zip."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return dest_path
    with zipfile.ZipFile(HttpRangeFile(zip_url)) as zf:
        with zf.open(member_path) as src, dest_path.open("wb") as dst:
            while True:
                buf = src.read(512 * 1024)
                if not buf:
                    break
                dst.write(buf)
    print(f"[stream] Extracted {dest_path.name} ({dest_path.stat().st_size / 1024:.1f} KB)", flush=True)
    return dest_path


def make_synthetic_video(path: Path, duration_sec: float = 4.0, event_sec: float | None = None, color_rgb: tuple[int, int, int] = (220, 40, 40)) -> Path:
    """Create a small valid MP4 clip for dry-run verification or synthetic Track C needles."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return path
    fps = 10
    w, h = 320, 240
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    bgr_highlight = (color_rgb[2], color_rgb[1], color_rgb[0])
    n_frames = max(10, int(round(duration_sec * fps)))
    for i in range(n_frames):
        t = i / fps
        frame = np.full((h, w, 3), 28, dtype=np.uint8)
        active = event_sec is not None and (event_sec <= t <= event_sec + 1.2)
        box_color = bgr_highlight if active else (200, 120, 40)
        x = int(30 + (w - 90) * (t / max(duration_sec, 0.1)))
        cv2.rectangle(frame, (x, 80), (x + 50, 130), box_color, -1)
        if active:
            cv2.putText(frame, "TARGET_EVENT", (25, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, f"t={t:.1f}s", (20, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)
        writer.write(frame)
    writer.release()
    return path


def _build_videomme_index(cache_dir: Path) -> dict[str, tuple[str, str]]:
    """Index videoID -> (zip_url, member_name) across Video-MME's 20 chunked zips using only central directories."""
    index_path = cache_dir / "videomme_zip_index.json"
    if index_path.exists():
        return json.loads(index_path.read_text(encoding="utf-8"))

    index: dict[str, tuple[str, str]] = {}
    for i in range(1, 21):
        zurl = f"https://huggingface.co/datasets/lmms-lab/Video-MME/resolve/main/videos_chunked_{i:02d}.zip"
        try:
            with zipfile.ZipFile(HttpRangeFile(zurl)) as zf:
                for member in zf.namelist():
                    if member.endswith(".mp4"):
                        vid_id = Path(member).stem
                        index[vid_id] = (zurl, member)
        except Exception:
            continue
    cache_dir.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    return index


def load_videomme_short(limit: int = 30, seed: int = 42, cache_dir: Path = Path("bench_cache"), dry_run: bool = False) -> list[dict[str, Any]]:
    """Load a deterministic stratified sample of Video-MME Short (< 2 min) QA items."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    pq_path = hf_hub_download("lmms-lab/Video-MME", "videomme/test-00000-of-00001.parquet", repo_type="dataset")
    rows = [r for r in pq.read_table(pq_path).to_pylist() if r.get("duration") == "short"]

    # Stratify evenly across domains
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_domain[r["domain"]].append(r)

    rng = random.Random(seed)
    for dom in by_domain:
        rng.shuffle(by_domain[dom])

    vm_cache = cache_dir / "videomme"
    zip_index = None if dry_run else _build_videomme_index(cache_dir)

    # Flatten stratified pool so we can skip any missing archive members and still reach `limit`
    domains = sorted(by_domain.keys())
    ordered_rows: list[dict[str, Any]] = []
    idx = 0
    while any(by_domain.values()):
        dom = domains[idx % len(domains)]
        if by_domain[dom]:
            ordered_rows.append(by_domain[dom].pop())
        idx += 1

    items: list[dict[str, Any]] = []
    seen_qids: set[str] = set()
    for row in ordered_rows:
        if len(items) >= limit:
            break
        if row["question_id"] in seen_qids:
            continue
        vid_key = row["videoID"]
        local_clip = vm_cache / f"{vid_key}.mp4"
        if dry_run:
            make_synthetic_video(vm_cache / f"dry_{vid_key}.mp4", duration_sec=3.0)
            local_clip = vm_cache / f"dry_{vid_key}.mp4"
        else:
            if not local_clip.exists():
                entry = zip_index.get(vid_key) if zip_index else None
                if not entry:
                    continue
                try:
                    extract_member_from_remote_zip(entry[0], entry[1], local_clip)
                except Exception as exc:
                    print(f"[Track A] Skipping {vid_key} ({exc})")
                    continue

        seen_qids.add(row["question_id"])
        options_str = "\n".join(row["options"])
        items.append({
            "track": "track_a_videomme",
            "task_kind": "mcq",
            "subtask": row["domain"],
            "video_id": row["question_id"],
            "video_path": str(local_clip),
            "question": row["question"],
            "options_text": options_str,
            "answer": row["answer"].strip().upper(),
        })
    return items


def load_mvbench(limit: int = 30, seed: int = 42, cache_dir: Path = Path("bench_cache"), dry_run: bool = False) -> list[dict[str, Any]]:
    """Load deterministic multi-frame temporal reasoning items from OpenGVLab/MVBench."""
    from huggingface_hub import hf_hub_download

    tasks = ["action_sequence", "action_prediction", "counterfactual_inference", "fine_grained_action"]
    rng = random.Random(seed)
    per_task: dict[str, list[dict[str, Any]]] = {}

    for t in tasks:
        jp = hf_hub_download("OpenGVLab/MVBench", f"json/{t}.json", repo_type="dataset")
        data = json.loads(Path(jp).read_text(encoding="utf-8"))
        rng.shuffle(data)
        per_task[t] = data

    ordered: list[tuple[str, dict[str, Any]]] = []
    i = 0
    while any(per_task.values()):
        t = tasks[i % len(tasks)]
        if per_task[t]:
            ordered.append((t, per_task[t].pop()))
        i += 1

    mv_cache = cache_dir / "mvbench"
    letters = ["A", "B", "C", "D"]
    items: list[dict[str, Any]] = []

    for idx, (task_name, row) in enumerate(ordered):
        if len(items) >= limit:
            break
        rel_video = row["video"]
        zip_rel, prefix = MVBENCH_ZIP_MAP[task_name]
        local_clip = mv_cache / task_name / Path(rel_video).name
        if dry_run:
            local_clip = mv_cache / f"dry_{task_name}_{idx}.mp4"
            make_synthetic_video(local_clip, duration_sec=3.0)
        else:
            if not local_clip.exists():
                zip_url = f"https://huggingface.co/datasets/OpenGVLab/MVBench/resolve/main/{zip_rel}"
                member = f"{prefix}{rel_video}"
                try:
                    extract_member_from_remote_zip(zip_url, member, local_clip)
                except Exception as exc:
                    print(f"[Track B] Skipping {member} ({exc})")
                    continue

        candidates = list(row["candidates"][:4])
        answer_text = row["answer"]
        answer_letter = letters[candidates.index(answer_text)] if answer_text in candidates else "A"
        options_str = "\n".join(f"{letters[j]}. {c}" for j, c in enumerate(candidates))
        items.append({
            "track": "track_b_mvbench",
            "task_kind": "mcq",
            "subtask": task_name,
            "video_id": f"{task_name}_{Path(rel_video).stem}_{idx}",
            "video_path": str(local_clip),
            "question": row["question"],
            "options_text": options_str,
            "answer": answer_letter,
        })
    return items


def load_needle_manifest(
    manifest_path: Path,
    generate_samples: bool = True,
) -> list[dict[str, Any]]:
    """Load Track C Needle-in-a-Video manifest; optionally synthesize sample clips if missing."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_dir = manifest_path.parent
    palette = [
        (220, 40, 40),   # red
        (40, 200, 70),   # green
        (230, 220, 40),  # yellow
        (210, 50, 210),  # magenta
        (40, 210, 230),  # cyan
        (240, 140, 30),  # orange
    ]
    items: list[dict[str, Any]] = []
    for idx, entry in enumerate(data.get("clips", [])):
        vpath = Path(entry["video_path"])
        if not vpath.is_absolute():
            vpath = base_dir / vpath
        if not vpath.exists() and generate_samples:
            dur = max(14.0, float(entry["end_sec"]) + 2.5)
            make_synthetic_video(vpath, duration_sec=dur, event_sec=float(entry["start_sec"]), color_rgb=palette[idx % len(palette)])
        if vpath.exists():
            items.append({
                "track": "track_c_needle",
                "task_kind": "timestamp",
                "subtask": "needle_localization",
                "video_id": entry["video_id"],
                "video_path": str(vpath),
                "question": entry["question"],
                "start_sec": float(entry["start_sec"]),
                "end_sec": float(entry["end_sec"]),
                "answer": 0.5 * (float(entry["start_sec"]) + float(entry["end_sec"])),
            })
    return items
