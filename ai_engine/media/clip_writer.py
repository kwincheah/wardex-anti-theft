"""Atomic grid JPEG / 10s MP4 clip writers and configurable disk retention."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import threading
import time
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


def save_grid_jpeg(grid_bgr: np.ndarray, out_path: str | Path, quality: int = 88) -> str:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.stem + ".tmp" + p.suffix)
    ok, buf = cv2.imencode(".jpg", grid_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError(f"Failed to encode grid JPEG for {p}")
    with tmp.open("wb") as fh:
        fh.write(buf.tobytes())
    os.replace(tmp, p)
    return str(p)


def write_ring_clip_mp4(
    ring_frames: List[Tuple[float, bytes]],
    out_path: str | Path,
    default_fps: float = 8.0,
) -> Optional[str]:
    """Decode JPEG ring buffer frames into an MP4 file atomically."""
    if not ring_frames:
        return None
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    decoded: List[np.ndarray] = []
    for _, jpg in ring_frames:
        if not jpg:
            continue
        frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is not None and frame.size > 0:
            decoded.append(frame)

    if not decoded:
        return None

    h, w = decoded[0].shape[:2]
    fps = max(1.0, min(30.0, float(default_fps)))
    if len(ring_frames) >= 2:
        dt = max(0.1, float(ring_frames[-1][0] - ring_frames[0][0]))
        est = (len(ring_frames) - 1) / dt
        if 1.0 <= est <= 30.0:
            fps = est

    tmp = p.with_name(p.stem + ".tmp" + p.suffix)
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        return None
    try:
        for frame in decoded:
            if frame.shape[0] != h or frame.shape[1] != w:
                frame = cv2.resize(frame, (w, h))
            writer.write(frame)
    finally:
        writer.release()

    if not tmp.is_file() or tmp.stat().st_size == 0:
        return None
    os.replace(tmp, p)
    return str(p)


def encode_ring_clip_mp4_bytes(
    ring_frames: List[Tuple[float, bytes]],
    default_fps: float = 8.0,
    max_dim: int = 640,
    max_bytes: int = 12 * 1024 * 1024,
    crop_norm: Optional[Sequence[float]] = None,
) -> Optional[bytes]:
    """Encode ring-buffer JPEG frames into in-memory MP4 bytes for native video VLM APIs."""
    if not ring_frames or len(ring_frames) < 2:
        return None

    decoded: List[np.ndarray] = []
    valid_ts: List[float] = []
    for ts, jpg in ring_frames:
        if not jpg:
            continue
        frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is not None and frame.size > 0:
            decoded.append(frame)
            valid_ts.append(float(ts))

    if len(decoded) < 2:
        return None

    fps = max(1.0, min(30.0, float(default_fps)))
    if len(valid_ts) >= 2:
        dt = max(0.1, float(valid_ts[-1] - valid_ts[0]))
        est = (len(valid_ts) - 1) / dt
        if 1.0 <= est <= 30.0:
            fps = est

    def _encode_at(dim_cap: int) -> Optional[bytes]:
        src_h, src_w = decoded[0].shape[:2]
        crop_slice: Optional[Tuple[int, int, int, int]] = None
        if isinstance(crop_norm, (list, tuple)) and len(crop_norm) == 4:
            try:
                nx, ny, nw, nh = (float(crop_norm[0]), float(crop_norm[1]), float(crop_norm[2]), float(crop_norm[3]))
                if nw > 0.05 and nh > 0.05 and (nw * nh) < 0.90:
                    cx1 = max(0, min(src_w - 32, int(round(nx * src_w))))
                    cy1 = max(0, min(src_h - 32, int(round(ny * src_h))))
                    cx2 = max(cx1 + 32, min(src_w, int(round((nx + nw) * src_w))))
                    cy2 = max(cy1 + 32, min(src_h, int(round((ny + nh) * src_h))))
                    if (cx2 - cx1) >= 32 and (cy2 - cy1) >= 32:
                        crop_slice = (cx1, cy1, cx2, cy2)
            except (TypeError, ValueError):
                crop_slice = None

        eff_w = (crop_slice[2] - crop_slice[0]) if crop_slice is not None else src_w
        eff_h = (crop_slice[3] - crop_slice[1]) if crop_slice is not None else src_h
        scale = min(1.0, float(dim_cap) / float(max(1, eff_w, eff_h)))
        out_w = max(16, int(round(eff_w * scale)) & ~1)
        out_h = max(16, int(round(eff_h * scale)) & ~1)

        tmp_path: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
                tmp_path = tf.name
            writer = cv2.VideoWriter(tmp_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
            if not writer.isOpened():
                return None
            try:
                for fr in decoded:
                    if crop_slice is not None:
                        fh, fw = fr.shape[:2]
                        cx1, cy1, cx2, cy2 = crop_slice
                        if fw != src_w or fh != src_h:
                            sx1 = max(0, min(fw - 1, int(round(float(cx1) / max(1, src_w) * fw))))
                            sy1 = max(0, min(fh - 1, int(round(float(cy1) / max(1, src_h) * fh))))
                            sx2 = max(sx1 + 1, min(fw, int(round(float(cx2) / max(1, src_w) * fw))))
                            sy2 = max(sy1 + 1, min(fh, int(round(float(cy2) / max(1, src_h) * fh))))
                            fr = fr[sy1:sy2, sx1:sx2]
                        else:
                            fr = fr[cy1:cy2, cx1:cx2]
                    if fr.shape[1] != out_w or fr.shape[0] != out_h:
                        fr = cv2.resize(fr, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
                    writer.write(fr)
            finally:
                writer.release()
            data = Path(tmp_path).read_bytes()
            return data if len(data) > 0 else None
        finally:
            if tmp_path:
                try:
                    Path(tmp_path).unlink(missing_ok=True)
                except OSError:
                    pass

    data = _encode_at(max(240, int(max_dim)))
    if data and len(data) <= max_bytes:
        return data
    if max_dim > 480:
        data_small = _encode_at(480)
        if data_small and len(data_small) <= max_bytes:
            return data_small
    return None


class RetentionManager:
    """Periodic cleanup enforcing retention_days, max_evidence_gb, and log retention limits."""

    _ACTIVE_LOG_FILES = {"ai_engine.log", "desktop_app.log", "vlm_calls.jsonl"}

    def __init__(
        self,
        evidence_dir: str | Path,
        retention_days: int = 30,
        max_evidence_gb: float = 20.0,
        *,
        logs_dir: Optional[str | Path] = None,
        log_retention_days: int = 7,
        max_logs_mb: float = 100.0,
    ):
        self.evidence_dir = Path(evidence_dir)
        self.retention_days = max(1, int(retention_days))
        self.max_evidence_gb = max(0.01, float(max_evidence_gb))
        self.logs_dir = Path(logs_dir) if logs_dir is not None else None
        self.log_retention_days = max(1, min(self.retention_days, int(log_retention_days)))
        self.max_logs_mb = max(5.0, float(max_logs_mb))
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def update_limits(self, retention_days: int, max_evidence_gb: float) -> None:
        with self._lock:
            self.retention_days = max(1, int(retention_days))
            self.max_evidence_gb = max(0.01, float(max_evidence_gb))
            self.log_retention_days = max(1, min(self.retention_days, self.log_retention_days))

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run_loop, name="wardex-retention", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _run_loop(self) -> None:
        while not self._stop_evt.is_set():
            self.prune_now()
            self._stop_evt.wait(3600.0)

    def prune_now(self, *, now_epoch: Optional[float] = None) -> int:
        removed = 0
        now_ts = now_epoch if now_epoch is not None else time.time()
        with self._lock:
            if self.evidence_dir.is_dir():
                cutoff = now_ts - (self.retention_days * 86400.0)
                max_bytes = int(self.max_evidence_gb * (1024 ** 3))

                files: List[Tuple[float, int, Path]] = []
                for p in self.evidence_dir.rglob("*"):
                    if p.is_file() and ".tmp" not in p.name:
                        st = p.stat()
                        files.append((st.st_mtime, st.st_size, p))

                files.sort(key=lambda item: item[0])  # oldest first
                total_bytes = sum(sz for _, sz, _ in files)

                for mtime, sz, path in files:
                    if mtime < cutoff or total_bytes > max_bytes:
                        try:
                            path.unlink()
                            total_bytes -= sz
                            removed += 1
                        except OSError:
                            pass

            removed += self._prune_logs_unlocked(now_ts)
            return removed

    def prune_logs_now(self, *, now_epoch: Optional[float] = None) -> int:
        now_ts = now_epoch if now_epoch is not None else time.time()
        with self._lock:
            return self._prune_logs_unlocked(now_ts)

    def _prune_logs_unlocked(self, now_ts: float) -> int:
        if self.logs_dir is None or not self.logs_dir.is_dir():
            return 0
        log_cutoff = now_ts - (self.log_retention_days * 86400.0)
        max_log_bytes = int(self.max_logs_mb * 1024 * 1024)
        removed = 0

        files: List[Tuple[float, int, Path]] = []
        for p in self.logs_dir.rglob("*"):
            if p.is_file() and ".tmp" not in p.name:
                try:
                    st = p.stat()
                    files.append((st.st_mtime, st.st_size, p))
                except OSError:
                    pass

        files.sort(key=lambda item: item[0])
        total_bytes = sum(sz for _, sz, _ in files)

        for mtime, sz, path in files:
            if path.name in self._ACTIVE_LOG_FILES:
                continue
            if mtime < log_cutoff or total_bytes > max_log_bytes:
                try:
                    path.unlink()
                    total_bytes -= sz
                    removed += 1
                except OSError:
                    pass

        jsonl_path = self.logs_dir / "vlm_calls.jsonl"
        if jsonl_path.is_file():
            try:
                sz = jsonl_path.stat().st_size
                if sz > 20 * 1024 * 1024:
                    with open(jsonl_path, "rb") as f:
                        f.seek(max(0, sz - 10 * 1024 * 1024))
                        tail = f.read()
                    nl = tail.find(b"\n")
                    if nl >= 0:
                        tail = tail[nl + 1:]
                    tmp = jsonl_path.with_suffix(".jsonl.tmp")
                    tmp.write_bytes(tail)
                    tmp.replace(jsonl_path)
            except OSError:
                pass

        for name in ("ai_engine.log", "desktop_app.log"):
            lp = self.logs_dir / name
            if lp.is_file():
                try:
                    if lp.stat().st_size > max_log_bytes:
                        with open(lp, "r+b") as f:
                            f.truncate(0)
                except OSError:
                    pass

        return removed
