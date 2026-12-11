"""Event-driven Person ReID embedder and Staff Suppression Cache.

Never runs per-frame. Invoked only on:
1. Shelf pickup recording (`RecentPickupsPool.record_pickup`)
2. Path B (`shelf_free_tuck`) dispatch / `no_shelf` pickup matching
3. VLM `staff_stocking` / `staff_or_byob_indicator` suppression feedback
"""
from __future__ import annotations

import os
from pathlib import Path
import threading
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def is_informative_crop(crop_bgr: Optional[np.ndarray]) -> bool:
    """Return True if crop has enough spatial detail/variance for hard ReID matching."""
    if crop_bgr is None or not isinstance(crop_bgr, np.ndarray) or crop_bgr.size == 0:
        return False
    if crop_bgr.ndim < 3 or crop_bgr.shape[2] < 3:
        return False
    h, w = crop_bgr.shape[:2]
    if h < 24 or w < 16:
        return False
    return float(crop_bgr.std()) >= 6.0


def cosine_similarity(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    """Cosine similarity in [0.0, 1.0] between two L2-normalized vectors."""
    if a is None or b is None:
        return 0.0
    if not isinstance(a, np.ndarray) or not isinstance(b, np.ndarray):
        return 0.0
    if a.shape != b.shape or a.size == 0:
        return 0.0
    sim = float(np.dot(a.ravel(), b.ravel()))
    return max(0.0, min(1.0, sim))


class PersonReIDEmbedder:
    """Event-driven person appearance embedder with optional ONNX ReID model + 3-part fallback."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ort_session = None
        self._ort_input_name: str = ""
        self._ort_hw: Tuple[int, int] = (256, 128)
        self._ort_checked = False

    def _maybe_load_onnx(self) -> None:
        if self._ort_checked:
            return
        self._ort_checked = True
        candidates: List[Path] = []
        env_model = str(os.environ.get("APEX_REID_MODEL", "") or "").strip()
        if env_model:
            candidates.append(Path(env_model))
        models_dir = str(os.environ.get("APEX_MODELS_DIR", "") or "").strip()
        if models_dir:
            md = Path(models_dir)
            candidates.extend([md / "osnet_x0_25.onnx", md / "osnet_x0_5.onnx", md / "reid.onnx"])

        model_path = next((p for p in candidates if p.is_file()), None)
        if model_path is None:
            return
        try:
            import onnxruntime as ort

            avail = ort.get_available_providers()
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
            sess = ort.InferenceSession(str(model_path), providers=providers)
            inp = sess.get_inputs()[0]
            shape = inp.shape
            ih = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) and shape[2] > 0 else 256
            iw = int(shape[3]) if len(shape) >= 4 and isinstance(shape[3], int) and shape[3] > 0 else 128
            self._ort_session = sess
            self._ort_input_name = inp.name
            self._ort_hw = (ih, iw)
        except Exception:
            self._ort_session = None

    def has_onnx_model(self) -> bool:
        """Return True if an ONNX person ReID model is loaded."""
        with self._lock:
            self._maybe_load_onnx()
            return self._ort_session is not None

    def extract_embedding(self, crop_bgr: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """Extract an L2-normalized appearance embedding from a person BGR crop."""
        if crop_bgr is None or not isinstance(crop_bgr, np.ndarray) or crop_bgr.size == 0:
            return None
        if crop_bgr.ndim == 2:
            crop_bgr = cv2.cvtColor(crop_bgr, cv2.COLOR_GRAY2BGR)
        elif crop_bgr.ndim < 3 or crop_bgr.shape[2] < 3:
            return None
        h, w = crop_bgr.shape[:2]
        if h < 12 or w < 12:
            return None

        with self._lock:
            self._maybe_load_onnx()
            sess = self._ort_session
            inp_name = self._ort_input_name
            hw = self._ort_hw

        if sess is not None:
            try:
                ih, iw = hw
                rgb = cv2.cvtColor(cv2.resize(crop_bgr, (iw, ih), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
                arr = rgb.astype(np.float32) / 255.0
                mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
                std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
                arr = ((arr - mean) / std).transpose(2, 0, 1)[None, ...]
                out = sess.run(None, {inp_name: arr})[0]
                vec = np.asarray(out, dtype=np.float32).reshape(-1)
                norm = float(np.linalg.norm(vec))
                if norm > 1e-6:
                    return (vec / norm).astype(np.float32)
            except Exception:
                pass

        return self._extract_spatial_descriptor(crop_bgr)

    @staticmethod
    def _extract_spatial_descriptor(crop_bgr: np.ndarray) -> Optional[np.ndarray]:
        """3-part (head/torso/legs) HSV + CIE-Lab + Sobel orientation L2-normalized vector."""
        resized = cv2.resize(crop_bgr, (64, 128), interpolation=cv2.INTER_AREA)
        inner = resized[:, 10:54]
        hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(inner, cv2.COLOR_BGR2LAB)
        gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY).astype(np.float32)

        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)
        ang = (np.arctan2(gy, gx) * (180.0 / np.pi)) % 180.0

        bands = ((6, 32), (28, 74), (70, 122))
        parts: List[np.ndarray] = []
        for y1, y2 in bands:
            h_hsv = cv2.calcHist([hsv[y1:y2]], [0, 1], None, [12, 8], [0, 180, 0, 256]).astype(np.float32).ravel()
            h_ab = cv2.calcHist([lab[y1:y2]], [1, 2], None, [8, 8], [0, 256, 0, 256]).astype(np.float32).ravel()
            h_l = cv2.calcHist([lab[y1:y2]], [0], None, [8], [0, 256]).astype(np.float32).ravel()
            ang_band = ang[y1:y2].ravel()
            mag_band = mag[y1:y2].ravel()
            h_hog, _ = np.histogram(ang_band, bins=8, range=(0.0, 180.0), weights=mag_band)
            h_hog = h_hog.astype(np.float32)

            for sub, w_sub in ((h_hsv, 1.2), (h_ab, 1.0), (h_l, 0.5), (h_hog, 0.6)):
                sn = float(np.linalg.norm(sub))
                if sn > 1e-6:
                    parts.append((sub / sn) * w_sub)
                else:
                    parts.append(sub)

        feat = np.concatenate(parts).astype(np.float32)
        norm = float(np.linalg.norm(feat))
        if norm <= 1e-6:
            return None
        return (feat / norm).astype(np.float32)


_SHARED_REID_EMBEDDER: Optional[PersonReIDEmbedder] = None
_SHARED_REID_LOCK = threading.Lock()


def get_shared_reid_embedder() -> PersonReIDEmbedder:
    global _SHARED_REID_EMBEDDER
    with _SHARED_REID_LOCK:
        if _SHARED_REID_EMBEDDER is None:
            _SHARED_REID_EMBEDDER = PersonReIDEmbedder()
        return _SHARED_REID_EMBEDDER


class StaffSuppressionCache:
    """Thread-safe rolling cache of staff/worker ReID embeddings from VLM feedback."""

    def __init__(self, ttl_sec: float = 600.0, max_entries: int = 32) -> None:
        self.ttl_sec = max(30.0, float(ttl_sec))
        self.max_entries = max(1, int(max_entries))
        self._lock = threading.RLock()
        self._entries: List[Dict[str, object]] = []

    def _prune_unlocked(self, now_ts: float) -> None:
        self._entries = [
            e for e in self._entries
            if 0.0 <= (now_ts - float(e["ts"])) <= self.ttl_sec
        ]
        if len(self._entries) > self.max_entries:
            self._entries.sort(key=lambda e: float(e["ts"]), reverse=True)
            self._entries = self._entries[: self.max_entries]

    def record_staff(
        self,
        camera_id: str,
        embedding: Optional[np.ndarray],
        ts: float,
        reason: str = "staff_stocking",
    ) -> None:
        if embedding is None or not isinstance(embedding, np.ndarray) or embedding.size == 0:
            return
        now = float(ts)
        with self._lock:
            self._prune_unlocked(now)
            self._entries.append({
                "camera_id": str(camera_id),
                "ts": now,
                "embedding": embedding.copy(),
                "reason": str(reason or "staff_stocking"),
            })
            if len(self._entries) > self.max_entries:
                self._entries.sort(key=lambda e: float(e["ts"]), reverse=True)
                self._entries = self._entries[: self.max_entries]

    def is_suppressed(
        self,
        camera_id: str,
        embedding: Optional[np.ndarray],
        now_ts: float,
        threshold: float = 0.80,
    ) -> bool:
        if embedding is None or not isinstance(embedding, np.ndarray) or embedding.size == 0:
            return False
        now = float(now_ts)
        cam_s = str(camera_id)
        with self._lock:
            self._prune_unlocked(now)
            for e in self._entries:
                sim = cosine_similarity(embedding, e["embedding"])  # type: ignore[arg-type]
                req = float(threshold) if e["camera_id"] == cam_s else max(float(threshold), 0.86)
                if sim >= req:
                    return True
        return False
