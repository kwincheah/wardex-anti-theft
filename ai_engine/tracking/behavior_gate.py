"""Behavioral state machine, 2x3 visual sequence grid builder, and cross-camera pickup pool for Apex Vision."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import importlib.util
import os
import sys
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


def _load_local(name: str):
    pkg = __package__ or ""
    full = f"{pkg}.{name}" if pkg else name
    if full in sys.modules:
        return sys.modules[full]
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{name}.py")
    spec = importlib.util.spec_from_file_location(full, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(full, None)
        raise
    return mod


LocalizedShelfDeltaTracker = _load_local("shelf_delta").LocalizedShelfDeltaTracker


@dataclass
class PixelZone:
    name: str
    role: str = "shelf"
    x_norm: float = 0.0
    y_norm: float = 0.0
    w_norm: float = 0.0
    h_norm: float = 0.0
    pixel_rect: Optional[Tuple[int, int, int, int]] = None
    points_norm: List[List[float]] = field(default_factory=list)

    def to_pixel_rect(self, frame_w: int, frame_h: int) -> Optional[Tuple[int, int, int, int]]:
        if self.w_norm > 0.0 and self.h_norm > 0.0:
            x = max(0, min(frame_w - 1, int(round(self.x_norm * frame_w))))
            y = max(0, min(frame_h - 1, int(round(self.y_norm * frame_h))))
            w = max(1, min(frame_w - x, int(round(self.w_norm * frame_w))))
            h = max(1, min(frame_h - y, int(round(self.h_norm * frame_h))))
            return (x, y, w, h)
        if self.pixel_rect is not None:
            rx, ry, rw, rh = self.pixel_rect
            if rw > 0 and rh > 0:
                x = max(0, min(frame_w - 1, int(rx)))
                y = max(0, min(frame_h - 1, int(ry)))
                w = max(1, min(frame_w - x, int(rw)))
                h = max(1, min(frame_h - y, int(rh)))
                return (x, y, w, h)
        return None

    def to_pixel_polygon(self, frame_w: int, frame_h: int) -> Optional[np.ndarray]:
        if len(self.points_norm) < 3 or frame_w <= 0 or frame_h <= 0:
            return None
        pts = np.array(
            [
                [
                    max(0, min(frame_w - 1, int(round(p[0] * frame_w)))),
                    max(0, min(frame_h - 1, int(round(p[1] * frame_h)))),
                ]
                for p in self.points_norm
            ],
            dtype=np.int32,
        )
        return pts if len(pts) >= 3 else None


def _clean_points_norm(raw_pts: Any) -> List[List[float]]:
    pts: List[List[float]] = []
    if isinstance(raw_pts, (list, tuple)):
        for p in raw_pts:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                try:
                    pts.append([round(max(0.0, min(1.0, float(p[0]))), 6), round(max(0.0, min(1.0, float(p[1]))), 6)])
                except (TypeError, ValueError):
                    continue
    return pts if len(pts) >= 3 else []


def coerce_zones(zones: Optional[Sequence[Any]]) -> List[PixelZone]:
    out: List[PixelZone] = []
    for idx, z in enumerate(zones or ()):
        if isinstance(z, PixelZone):
            out.append(z)
        elif isinstance(z, dict):
            name = str(z.get("name") or f"zone_{idx + 1}")
            role = str(z.get("role") or "shelf").strip().lower()
            if role not in ("shelf", "aisle"):
                role = "aisle" if "aisle" in name.lower() else "shelf"
            pts_n = _clean_points_norm(z.get("points_norm"))
            rn = z.get("rect_norm")
            if pts_n and not (isinstance(rn, (list, tuple)) and len(rn) == 4 and float(rn[2]) > 0):
                xs, ys = [p[0] for p in pts_n], [p[1] for p in pts_n]
                rn = [min(xs), min(ys), max(0.0, max(xs) - min(xs)), max(0.0, max(ys) - min(ys))]
            if isinstance(rn, (list, tuple)) and len(rn) == 4:
                out.append(PixelZone(name=name, role=role, x_norm=float(rn[0]), y_norm=float(rn[1]), w_norm=float(rn[2]), h_norm=float(rn[3]), points_norm=pts_n))
            else:
                rect = z.get("rect")
                if isinstance(rect, (list, tuple)) and len(rect) == 4:
                    rx, ry, rw, rh = [int(v) for v in rect]
                    out.append(PixelZone(name=name, role=role, pixel_rect=(rx, ry, rw, rh), points_norm=pts_n))
        elif hasattr(z, "to_pixel_rect"):
            pts_n = _clean_points_norm(getattr(z, "points_norm", None))
            rn = getattr(z, "rect_norm", None)
            if isinstance(rn, (list, tuple)) and len(rn) == 4:
                zx, zy, zw, zh = float(rn[0]), float(rn[1]), float(rn[2]), float(rn[3])
            else:
                zx = float(getattr(z, "x_norm", 0.0) or 0.0)
                zy = float(getattr(z, "y_norm", 0.0) or 0.0)
                zw = float(getattr(z, "w_norm", 0.0) or 0.0)
                zh = float(getattr(z, "h_norm", 0.0) or 0.0)
            out.append(
                PixelZone(
                    name=str(getattr(z, "name", f"zone_{idx + 1}")),
                    role=str(getattr(z, "role", "shelf")),
                    x_norm=zx,
                    y_norm=zy,
                    w_norm=zw,
                    h_norm=zh,
                    points_norm=pts_n,
                )
            )
    return out


def _decode_jpg(raw: bytes) -> Optional[np.ndarray]:
    if not raw:
        return None
    return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)


def _ensure_bgr_u8(img: np.ndarray) -> np.ndarray:
    """Normalize arbitrary grayscale/BGRA/multi-channel/non-uint8 arrays to uint8 3-channel BGR."""
    if img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 3:
        return img
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3:
        c = img.shape[2]
        if c == 1:
            return cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
        if c == 2:
            return np.dstack([img[:, :, 0], img[:, :, 1], img[:, :, 0]])
        if c == 4:
            return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        if c > 3:
            return np.ascontiguousarray(img[:, :, :3])
    return img


def _encode_jpg_crop(
    frame_bgr: np.ndarray,
    crop_rect: Optional[Tuple[int, int, int, int]] = None,
    max_dim: int = 640,
    quality: int = 85,
) -> bytes:
    if frame_bgr is None or frame_bgr.size == 0:
        return b""
    work = _ensure_bgr_u8(frame_bgr)
    h, w = work.shape[:2]
    if crop_rect is not None:
        cx, cy, cw, ch = [int(v) for v in crop_rect]
        if cw >= 32 and ch >= 32:
            x1 = max(0, min(w - 1, cx))
            y1 = max(0, min(h - 1, cy))
            x2 = max(x1 + 1, min(w, cx + cw))
            y2 = max(y1 + 1, min(h, cy + ch))
            if (x2 - x1) >= 32 and (y2 - y1) >= 32:
                work = work[y1:y2, x1:x2]
    ah, aw = work.shape[:2]
    if max(ah, aw) > max_dim:
        s = max_dim / float(max(ah, aw))
        work = cv2.resize(work, (max(1, int(aw * s)), max(1, int(ah * s))))
    ok, buf = cv2.imencode(".jpg", work, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok else b""


def _fit_tile(arr: np.ndarray, size: int, title: str, color: Tuple[int, int, int]) -> np.ndarray:
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    if arr is None or arr.size == 0:
        return canvas
    ah, aw = arr.shape[:2]
    top = 24
    scale = min(size / float(max(1, aw)), (size - top) / float(max(1, ah)))
    nw, nh = max(1, int(aw * scale)), max(1, int(ah * scale))
    rsz = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x0 = (size - nw) // 2
    y0 = top + ((size - top) - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = rsz
    cv2.putText(canvas, title, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return canvas


def build_2x3_grid(track_state: Dict[str, Any], fallback_overview_bgr: np.ndarray, tile_px: int = 384) -> np.ndarray:
    """Assemble 1 overview tile + 5 chronological phase tiles into a 2x3 grid."""
    samples = list(track_state.get("samples") or [])
    if not samples:
        return fallback_overview_bgr.copy() if fallback_overview_bgr is not None else np.zeros((tile_px * 2, tile_px * 3, 3), dtype=np.uint8)

    def nearest(target: float | None, lo: int, hi: int, phases: Tuple[str, ...] = ()) -> int:
        cands = [i for i in range(lo, hi + 1) if samples[i][2] in phases] if phases else []
        if cands:
            return cands[0] if target is None else min(cands, key=lambda i: abs(samples[i][0] - target))
        return (lo + hi) // 2 if target is None else min(range(lo, hi + 1), key=lambda i: abs(samples[i][0] - target))

    n = len(samples)
    mid_ts = (
        track_state.get("last_conceal_ts")
        or track_state.get("tuck_ts")
        or track_state.get("bladed_ts")
        or track_state.get("crouch_ts")
        or track_state.get("armed_ts")
    )
    i_mid = nearest(mid_ts, 0, n - 1, ("TUCK", "BLADED", "CROUCH"))
    i_reach = nearest(track_state.get("reach_peak_ts") or track_state.get("reach_ts"), 0, i_mid, ("REACH",))
    i_pre = nearest(samples[i_reach][0] - 1.8, 0, i_reach, ("PRE", "BROWSE"))
    post_ts = samples[i_mid][0] + 1.5 if i_mid < n - 1 else None
    i_post = nearest(post_ts, min(n - 1, i_mid), n - 1, ("POST",))

    idxs = sorted({i_pre, i_reach, i_mid, i_post, n - 1})
    for idx in np.linspace(0, n - 1, 5, dtype=int).tolist():
        if len(idxs) >= 5:
            break
        if idx not in idxs:
            idxs.append(idx)
    idxs.sort()
    while len(idxs) < 5:
        idxs.append(idxs[-1])

    ov = _decode_jpg(track_state.get("peak_ov", b""))
    if ov is None:
        ov = fallback_overview_bgr

    tiles = [_fit_tile(ov, tile_px, "1. AISLE OVERVIEW", (210, 225, 240))]
    t0 = samples[idxs[0]][0]
    for k, si in enumerate(idxs[:5], start=2):
        ts, jpg, _phase = samples[si]
        crop = _decode_jpg(jpg)
        if crop is None:
            crop = ov
        tiles.append(_fit_tile(crop, tile_px, f"{k}. t+{max(0.0, ts - t0):.1f}s", (210, 225, 240)))

    return np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:6])])


def compute_subject_video_crop_norm(
    bbox_history: Sequence[Sequence[float]],
    fallback_bbox: Optional[Sequence[float]],
    frame_w: int,
    frame_h: int,
) -> Optional[List[float]]:
    """Compute a normalized [x, y, w, h] crop centered around the subject with generous aisle/floor context."""
    if frame_w <= 0 or frame_h <= 0:
        return None
    boxes: List[Tuple[float, float, float, float]] = []
    for b in bbox_history or ():
        if len(b) >= 4 and float(b[2]) > 0.0 and float(b[3]) > 0.0:
            boxes.append((float(b[0]), float(b[1]), float(b[2]), float(b[3])))
    if not boxes and fallback_bbox is not None and len(fallback_bbox) >= 4:
        bx, by, bw, bh = [float(v) for v in fallback_bbox[:4]]
        if bw > 0.0 and bh > 0.0:
            boxes.append((bx, by, bw, bh))
    if not boxes:
        return None

    px1 = min(b[0] for b in boxes)
    py1 = min(b[1] for b in boxes)
    px2 = max(b[0] + b[2] for b in boxes)
    py2 = max(b[1] + b[3] for b in boxes)
    pw = max(1.0, px2 - px1)
    ph = max(1.0, py2 - py1)
    cx = (px1 + px2) * 0.5
    cy = (py1 + py2) * 0.5

    pad_x = max(pw * 0.65, ph * 0.55, float(frame_w) * 0.14)
    pad_top = max(ph * 0.30, float(frame_h) * 0.08)
    pad_bot = max(ph * 0.45, float(frame_h) * 0.14)

    x1 = px1 - pad_x
    x2 = px2 + pad_x
    y1 = py1 - pad_top
    y2 = py2 + pad_bot

    min_w = min(float(frame_w), max(float(frame_w) * 0.40, 360.0))
    min_h = min(float(frame_h), max(float(frame_h) * 0.45, 320.0))
    if (x2 - x1) < min_w:
        x1 = cx - min_w * 0.5
        x2 = cx + min_w * 0.5
    if (y2 - y1) < min_h:
        cy_adj = cy + 0.05 * ph
        y1 = cy_adj - min_h * 0.5
        y2 = cy_adj + min_h * 0.5

    if x1 < 0.0:
        x2 += -x1
        x1 = 0.0
    if x2 > float(frame_w):
        x1 -= (x2 - float(frame_w))
        x2 = float(frame_w)
    x1 = max(0.0, x1)
    x2 = min(float(frame_w), x2)

    if y1 < 0.0:
        y2 += -y1
        y1 = 0.0
    if y2 > float(frame_h):
        y1 -= (y2 - float(frame_h))
        y2 = float(frame_h)
    y1 = max(0.0, y1)
    y2 = min(float(frame_h), y2)

    cw = max(1.0, x2 - x1)
    ch = max(1.0, y2 - y1)
    if (cw * ch) >= 0.88 * float(frame_w * frame_h):
        return None
    return [
        round(x1 / float(frame_w), 5),
        round(y1 / float(frame_h), 5),
        round(cw / float(frame_w), 5),
        round(ch / float(frame_h), 5),
    ]


def extract_sequence_frames(track_state: Dict[str, Any], max_frames: int = 14) -> List[bytes]:
    """Select up to `max_frames` chronological JPEG crops prioritizing dense action transitions."""
    samples = list(track_state.get("samples") or [])
    if not samples:
        pre = track_state.get("pre_reach_jpg")
        return [pre] if pre else []
    limit = max(2, int(max_frames))
    pre_jpg = track_state.get("pre_reach_jpg") or b""

    if len(samples) <= limit:
        seq = [jpg for _, jpg, _ in samples if jpg]
    else:
        chosen: set[int] = {0, len(samples) - 1}
        mid_ts = (
            track_state.get("tuck_ts")
            or track_state.get("bladed_ts")
            or track_state.get("crouch_ts")
            or track_state.get("armed_ts")
        )
        reach_ts = track_state.get("reach_peak_ts") or track_state.get("reach_ts")
        last_conceal_ts = track_state.get("last_conceal_ts")

        # Prioritize dense consecutive samples around [reach - 0.5 .. last_conceal + 2.0] so
        # critical hand-to-bag/pocket transitions aren't lost in sparse uniform sampling.
        win_idxs: List[int] = []
        anchors = [float(t) for t in (reach_ts, mid_ts, last_conceal_ts) if t is not None]
        if anchors:
            win_lo = min(anchors) - 0.5
            win_hi = max(anchors) + 2.0
            win_idxs = [
                i
                for i, (ts, _, ph) in enumerate(samples)
                if (win_lo <= ts <= win_hi) or ph in ("REACH", "TUCK", "BLADED", "CROUCH", "POST", "RELEASE")
            ]
        else:
            win_idxs = [
                i
                for i, (_, _, ph) in enumerate(samples)
                if ph in ("REACH", "TUCK", "BLADED", "CROUCH", "POST", "RELEASE")
            ]

        action_budget = max(0, limit - len(chosen))
        if win_idxs and action_budget > 0:
            if len(win_idxs) <= action_budget:
                chosen.update(win_idxs)
            else:
                for pos in np.linspace(0, len(win_idxs) - 1, action_budget, dtype=int).tolist():
                    chosen.add(int(win_idxs[int(pos)]))

        if len(chosen) < limit:
            for idx in np.linspace(0, len(samples) - 1, limit, dtype=int).tolist():
                if len(chosen) >= limit:
                    break
                chosen.add(int(idx))

        seq = [samples[i][1] for i in sorted(chosen)[:limit] if samples[i][1]]

    if pre_jpg and seq and pre_jpg != seq[0]:
        if len(seq) < limit:
            seq = [pre_jpg] + seq
        elif len(seq) > 2:
            seq = [pre_jpg] + seq[1:]
        else:
            seq = [pre_jpg, seq[-1]]
    return seq[:limit]


def augment_sequence_with_ring_context(
    sequence_frames: List[bytes],
    ring_frames: List[Tuple[float, bytes]],
    *,
    first_sample_ts: Optional[float] = None,
    clean_scene_jpg: bytes = b"",
    crop_rect: Optional[Tuple[int, int, int, int]] = None,
    max_frames: int = 14,
) -> List[bytes]:
    """Prepend earlier chronological pre-reach/entry context frames from the rolling ring buffer."""
    seq = [f for f in (sequence_frames or []) if f]
    limit = max(2, int(max_frames))

    prepended: List[bytes] = []
    if ring_frames:
        if first_sample_ts is not None:
            earlier = [(ts, jpg) for ts, jpg in ring_frames if jpg and float(ts) < (float(first_sample_ts) - 0.5)]
        else:
            earlier = []

        if not earlier and len(seq) < limit:
            span_n = max(1, len(ring_frames) // 2)
            earlier = [(ts, jpg) for ts, jpg in ring_frames[:span_n] if jpg]

        if earlier:
            # Take up to 2..4 earliest/approach context frames spaced chronologically
            target_extra = min(4, max(2, limit - len(seq)))
            idxs = (
                list(range(len(earlier)))
                if len(earlier) <= target_extra
                else np.linspace(0, len(earlier) - 1, target_extra, dtype=int).tolist()
            )
            seen_pos = set()
            for idx in idxs:
                if idx in seen_pos:
                    continue
                seen_pos.add(idx)
                _, raw_jpg = earlier[idx]
                if crop_rect is not None:
                    decoded = _decode_jpg(raw_jpg)
                    enc = _encode_jpg_crop(decoded, crop_rect=crop_rect) if decoded is not None else raw_jpg
                    prepended.append(enc or raw_jpg)
                else:
                    prepended.append(raw_jpg)

    if not prepended and clean_scene_jpg and len(seq) < limit and (not seq or clean_scene_jpg != seq[0]):
        if crop_rect is not None:
            decoded = _decode_jpg(clean_scene_jpg)
            enc = _encode_jpg_crop(decoded, crop_rect=crop_rect) if decoded is not None else clean_scene_jpg
            prepended.append(enc or clean_scene_jpg)
        else:
            prepended.append(clean_scene_jpg)

    if not prepended:
        if len(seq) <= limit:
            return seq
        pick_idxs = sorted({int(i) for i in np.linspace(0, len(seq) - 1, limit, dtype=int).tolist()})
        return [seq[i] for i in pick_idxs]

    combined = prepended + seq
    if len(combined) <= limit:
        return combined

    # Preserve prepended early baseline frames + final departure frame + evenly thinned middle frames
    keep_head = min(len(prepended), 3)
    tail_count = limit - keep_head
    rest = combined[keep_head:]
    if len(rest) <= tail_count:
        return combined[:keep_head] + rest
    pick_idxs = sorted({int(i) for i in np.linspace(0, len(rest) - 1, tail_count, dtype=int).tolist()})
    return combined[:keep_head] + [rest[i] for i in pick_idxs]

def compute_upper_color_hist(crop_bgr: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Compute a normalized upper-torso HSV histogram for rush-hour tie-breaking.

    Returns ``None`` if the crop is missing or too small to isolate the torso.
    Never used as a hard identity filter — only as a soft ranking tie-breaker
    when more than ``max_tiles`` pickups are active simultaneously.
    """
    if crop_bgr is None or not isinstance(crop_bgr, np.ndarray) or crop_bgr.size == 0:
        return None
    if crop_bgr.ndim < 3 or crop_bgr.shape[2] < 3:
        return None
    h, w = crop_bgr.shape[:2]
    if h < 12 or w < 12:
        return None

    y1 = max(0, int(round(h * 0.12)))
    y2 = min(h, max(y1 + 4, int(round(h * 0.55))))
    x1 = max(0, int(round(w * 0.15)))
    x2 = min(w, max(x1 + 4, int(round(w * 0.85))))
    torso = crop_bgr[y1:y2, x1:x2]
    if torso.size == 0:
        return None

    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [12, 8], [0, 180, 0, 256]).astype(np.float32).flatten()
    norm = float(np.linalg.norm(hist))
    if norm <= 1e-6:
        return None
    return hist / norm


def _hist_similarity(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    """Cosine similarity in [0.0, 1.0] between two normalized color histograms."""
    if a is None or b is None:
        return 0.0
    if a.shape != b.shape:
        return 0.0
    sim = float(np.dot(a, b))
    return max(0.0, min(1.0, sim))


def _encode_crop_jpeg(crop_bgr: np.ndarray, max_dim: int = 288, quality: int = 80) -> Optional[bytes]:
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    crop_bgr = _ensure_bgr_u8(crop_bgr)
    h, w = crop_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return None
    scale = min(1.0, float(max_dim) / float(max(h, w)))
    resized = (
        cv2.resize(crop_bgr, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else crop_bgr
    )
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return bytes(buf) if ok else None


@dataclass
class PickupEntry:
    camera_id: str
    track_id: int
    ts: float
    crop_jpeg: bytes
    shelf_zone: str = ""
    delta_score: float = 0.0
    upper_color_hist: Optional[np.ndarray] = None
    reid_embedding: Optional[np.ndarray] = None
    informative_crop: bool = False
    resolution: str = "pending"
    extra: Dict[str, Any] = field(default_factory=dict)


class RecentPickupsPool:
    """Thread-safe rolling store of recent shelf pickups across all cameras."""

    def __init__(self, ttl_sec: float = 120.0, max_entries: int = 24) -> None:
        self.ttl_sec = max(5.0, float(ttl_sec))
        self.max_entries = max(1, int(max_entries))
        self._lock = threading.RLock()
        self._entries: List[PickupEntry] = []

    def prune(self, now_ts: float) -> None:
        with self._lock:
            self._prune_unlocked(float(now_ts))

    def _prune_unlocked(self, now_ts: float) -> None:
        self._entries = [
            e for e in self._entries
            if 0.0 <= (now_ts - e.ts) <= self.ttl_sec or (now_ts < e.ts and (e.ts - now_ts) <= 2.0)
        ]
        # Keep only up to max_entries newest
        if len(self._entries) > self.max_entries:
            self._entries.sort(key=lambda e: e.ts, reverse=True)
            self._entries = self._entries[: self.max_entries]

    def record_pickup(
        self,
        *,
        camera_id: str,
        track_id: int,
        ts: float,
        person_crop_bgr: Optional[np.ndarray] = None,
        crop_jpeg: Optional[bytes] = None,
        shelf_zone: str = "",
        delta_score: float = 0.0,
        upper_color_hist: Optional[np.ndarray] = None,
        reid_embedding: Optional[np.ndarray] = None,
        resolution: str = "pending",
        dedup_sec: float = 6.0,
    ) -> Optional[PickupEntry]:
        now = float(ts)
        jpeg_bytes = crop_jpeg if crop_jpeg else (
            _encode_crop_jpeg(person_crop_bgr) if person_crop_bgr is not None else None
        )
        if not jpeg_bytes:
            return None

        reid_mod = _load_local("reid_embedder")
        hist = upper_color_hist if upper_color_hist is not None else compute_upper_color_hist(person_crop_bgr)
        emb = reid_embedding
        if emb is None and person_crop_bgr is not None:
            emb = reid_mod.get_shared_reid_embedder().extract_embedding(person_crop_bgr)
        informative = reid_mod.is_informative_crop(person_crop_bgr)
        entry = PickupEntry(
            camera_id=str(camera_id),
            track_id=int(track_id),
            ts=now,
            crop_jpeg=jpeg_bytes,
            shelf_zone=str(shelf_zone or "shelf"),
            delta_score=float(delta_score),
            upper_color_hist=hist,
            reid_embedding=emb,
            informative_crop=informative,
            resolution=str(resolution or "pending"),
        )

        with self._lock:
            self._prune_unlocked(now)
            # Deduplicate rapid updates for the exact same (camera_id, track_id)
            replaced = False
            for idx, existing in enumerate(self._entries):
                if (
                    existing.camera_id == entry.camera_id
                    and existing.track_id == entry.track_id
                    and abs(now - existing.ts) <= dedup_sec
                ):
                    if existing.resolution == "carried_openly" and entry.resolution == "pending":
                        entry.resolution = "carried_openly"
                    if entry.upper_color_hist is None:
                        entry.upper_color_hist = existing.upper_color_hist
                    if entry.reid_embedding is None:
                        entry.reid_embedding = existing.reid_embedding
                        entry.informative_crop = existing.informative_crop
                    self._entries[idx] = entry
                    replaced = True
                    break
            if not replaced:
                self._entries.append(entry)
            if len(self._entries) > self.max_entries:
                self._entries.sort(key=lambda e: e.ts, reverse=True)
                self._entries = self._entries[: self.max_entries]
        return entry

    def mark_resolution(
        self,
        camera_id: str,
        track_id: int,
        resolution: str,
        now_ts: Optional[float] = None,
    ) -> bool:
        """Update resolution of matching recent pickup (`carried_openly`, `returned`, `concealed`)."""
        cam_s = str(camera_id)
        tid = int(track_id)
        res = str(resolution or "").strip().lower()
        updated = False
        with self._lock:
            if now_ts is not None:
                self._prune_unlocked(float(now_ts))
            for idx in range(len(self._entries) - 1, -1, -1):
                if self._entries[idx].camera_id == cam_s and self._entries[idx].track_id == tid:
                    if res == "returned":
                        self._entries.pop(idx)
                    else:
                        self._entries[idx].resolution = res
                    updated = True
                    break
        return updated

    def get_active(
        self,
        now_ts: float,
        exclude_camera_track: Optional[Tuple[str, int]] = None,
    ) -> List[PickupEntry]:
        now = float(now_ts)
        with self._lock:
            self._prune_unlocked(now)
            items = [
                e for e in self._entries
                if e.resolution != "returned"
                and (exclude_camera_track is None or (e.camera_id, e.track_id) != exclude_camera_track)
            ]
            items.sort(key=lambda e: e.ts, reverse=True)
            return list(items)

    def has_reid_match(
        self,
        now_ts: float,
        query_embedding: Optional[np.ndarray],
        *,
        query_informative: bool = True,
        min_reid_sim: float = 0.58,
        exclude_camera_track: Optional[Tuple[str, int]] = None,
    ) -> bool:
        """Return True if any active pickup matches ``query_embedding`` above ``min_reid_sim``."""
        candidates = self.get_active(now_ts, exclude_camera_track=exclude_camera_track)
        if not candidates or query_embedding is None or not query_informative:
            return False
        reid_mod = _load_local("reid_embedder")
        for e in candidates:
            if e.reid_embedding is None or not e.informative_crop:
                continue
            if reid_mod.cosine_similarity(query_embedding, e.reid_embedding) >= min_reid_sim:
                return True
        return False

    def build_reference_sheet(
        self,
        now_ts: float,
        query_hist: Optional[np.ndarray] = None,
        max_tiles: int = 6,
        tile_px: int = 240,
        exclude_camera_track: Optional[Tuple[str, int]] = None,
        query_embedding: Optional[np.ndarray] = None,
        query_informative: bool = False,
        min_reid_sim: float = 0.0,
    ) -> Tuple[Optional[bytes], List[Dict[str, Any]]]:
        """Build a 1x2 / 2x2 / 2x3 JPEG contact sheet of recent store pickups.

        Returns ``(sheet_jpeg_bytes, selected_metadata_list)`` or ``(None, [])``
        when no active pickups exist inside the 2-minute window (or none match ReID).
        """
        now = float(now_ts)
        cap = max(1, min(6, int(max_tiles)))
        candidates = self.get_active(now, exclude_camera_track=exclude_camera_track)
        if not candidates:
            return None, []

        reid_mod = _load_local("reid_embedder")

        def _entry_sim(e: PickupEntry) -> float:
            if query_embedding is not None and e.reid_embedding is not None:
                return reid_mod.cosine_similarity(query_embedding, e.reid_embedding)
            return _hist_similarity(query_hist, e.upper_color_hist)

        if min_reid_sim > 0.0 and query_embedding is not None and query_informative:
            candidates = [
                e for e in candidates
                if e.informative_crop and e.reid_embedding is not None and _entry_sim(e) >= min_reid_sim
            ]
            if not candidates:
                return None, []

        scored: List[Tuple[float, PickupEntry, float]] = []
        if len(candidates) <= cap:
            for e in candidates:
                sim = _entry_sim(e)
                scored.append((e.ts, e, sim))
            scored.sort(key=lambda item: item[0], reverse=True)
        else:
            # Rush-hour soft tie-breaker: recency + ReID/upper-torso similarity
            for e in candidates:
                age = max(0.0, now - e.ts)
                recency = max(0.0, 1.0 - (age / self.ttl_sec))
                sim = _entry_sim(e)
                rank = 0.50 * recency + 0.50 * sim
                scored.append((rank, e, sim))
            scored.sort(key=lambda item: (item[0], item[1].ts), reverse=True)

        selected = scored[:cap]
        n = len(selected)
        cols = 2 if n <= 4 else 3
        rows = 1 if n <= 2 else 2

        banner_h = 28
        label_h = 22
        t_w = max(160, int(tile_px))
        t_h = max(160, int(tile_px))
        canvas = np.full((banner_h + rows * t_h, cols * t_w, 3), (20, 24, 32), dtype=np.uint8)

        # Header banner
        cv2.rectangle(canvas, (0, 0), (cols * t_w, banner_h), (29, 36, 48), -1)
        cv2.line(canvas, (0, banner_h - 1), (cols * t_w, banner_h - 1), (56, 72, 96), 1)
        cv2.putText(
            canvas,
            f"EARLIER AISLE APPEARANCES (LAST {int(self.ttl_sec)}s) - UNVERIFIED",
            (10, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (240, 244, 248),
            1,
            cv2.LINE_AA,
        )

        meta: List[Dict[str, Any]] = []
        for idx, (_score, entry, sim) in enumerate(selected):
            r = idx // cols
            c = idx % cols
            x0 = c * t_w
            y0 = banner_h + r * t_h

            arr = np.frombuffer(entry.crop_jpeg, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            inner_h = t_h - label_h - 4
            inner_w = t_w - 4
            if img is not None and img.size > 0:
                ih, iw = img.shape[:2]
                scale = min(float(inner_w) / float(max(1, iw)), float(inner_h) / float(max(1, ih)))
                nw = max(1, int(round(iw * scale)))
                nh = max(1, int(round(ih * scale)))
                resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
                px = x0 + 2 + (inner_w - nw) // 2
                py = y0 + label_h + 2 + (inner_h - nh) // 2
                canvas[py : py + nh, px : px + nw] = resized

            # Top label bar per tile
            strip_bg = (34, 42, 56)
            cv2.rectangle(canvas, (x0, y0), (x0 + t_w - 1, y0 + label_h), strip_bg, -1)

            age_s = max(0, int(round(now - entry.ts)))
            zone_short = (entry.shelf_zone or "shelf")[:14]
            label_text = f"#{idx + 1} {entry.camera_id} | {age_s}s ago | {zone_short}"
            cv2.putText(
                canvas,
                label_text[:40],
                (x0 + 6, y0 + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (245, 248, 252),
                1,
                cv2.LINE_AA,
            )
            cv2.rectangle(canvas, (x0, y0), (x0 + t_w - 1, y0 + t_h - 1), (56, 68, 88), 1)

            meta.append({
                "tile": idx + 1,
                "camera_id": entry.camera_id,
                "track_id": entry.track_id,
                "age_sec": round(max(0.0, now - entry.ts), 2),
                "shelf_zone": entry.shelf_zone,
                "delta_score": round(entry.delta_score, 3),
                "resolution": entry.resolution,
                "color_sim": round(sim, 3),
                "reid_sim": round(sim, 3),
            })

        ok, out_buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return None, []
        return bytes(out_buf), meta

PixelRect = Tuple[int, int, int, int]

_PERSONAL_BAG_CLASSES = {"backpack", "handbag", "suitcase", "tote bag", "tote", "purse", "bag"}
_BENIGN_VESSEL_CLASSES = {"shopping basket", "shopping cart", "basket", "cart"}
_PHONE_CLASSES = {"cell phone", "smartphone", "phone"}


def _pt_in_any(px: float, py: float, rects: Sequence[PixelRect], pad: int = 0) -> bool:
    for rx, ry, rw, rh in rects:
        if (rx - pad) <= px <= (rx + rw + pad) and (ry - pad) <= py <= (ry + rh + pad):
            return True
    return False


def _pt_in_zone(px: float, py: float, rect: PixelRect, poly: Optional[np.ndarray], pad: int = 0) -> bool:
    rx, ry, rw, rh = rect
    if not ((rx - pad) <= px <= (rx + rw + pad) and (ry - pad) <= py <= (ry + rh + pad)):
        return False
    if poly is not None and len(poly) >= 3:
        return float(cv2.pointPolygonTest(poly, (float(px), float(py)), True)) >= -float(pad)
    return True


def _in_aisle(
    bbox: Tuple[int, int, int, int],
    aisle_rects: Sequence[PixelRect],
    aisle_polys: Optional[Sequence[Optional[np.ndarray]]] = None,
) -> bool:
    if not aisle_rects:
        return True
    x, y, bw, bh = bbox
    cx = x + bw * 0.5
    p1y, p2y = y + bh * 0.55, y + bh * 0.92
    for idx, rect in enumerate(aisle_rects):
        poly = aisle_polys[idx] if (aisle_polys is not None and idx < len(aisle_polys)) else None
        if _pt_in_zone(cx, p1y, rect, poly) or _pt_in_zone(cx, p2y, rect, poly):
            return True
    return False


def _derive_hr_rects(aisle_rects: List[PixelRect], shelf_rects: List[PixelRect], w: int, h: int) -> List[PixelRect]:
    if aisle_rects:
        return aisle_rects
    derived: List[PixelRect] = []
    for sx, sy, sw, sh in shelf_rects:
        px, py = max(80, int(sw * 0.85)), max(60, int(sh * 0.45))
        x1, y1 = max(0, sx - px), max(0, sy - py // 2)
        x2, y2 = min(w, sx + sw + px), min(h, sy + sh + py)
        derived.append((x1, y1, max(1, x2 - x1), max(1, y2 - y1)))
    return derived


def _boxes_close(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int], m: int = 36) -> bool:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    return not (x1 + w1 + m < x2 or x2 + w2 + m < x1 or y1 + h1 + m < y2 or y2 + h2 + m < y1)


def _encode_jpg(arr: np.ndarray, max_dim: int = 640, quality: int = 85) -> bytes:
    if arr is None or arr.size == 0:
        return b""
    arr = _ensure_bgr_u8(arr)
    ah, aw = arr.shape[:2]
    if max(ah, aw) > max_dim:
        s = max_dim / float(max(ah, aw))
        arr = cv2.resize(arr, (max(1, int(aw * s)), max(1, int(ah * s))))
    ok, buf = cv2.imencode(".jpg", arr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok else b""


def _crop_person(frame_bgr: np.ndarray, x: int, y: int, bw: int, bh: int, w_img: int, h_img: int) -> Optional[np.ndarray]:
    if frame_bgr is None or frame_bgr.size == 0 or bw <= 0 or bh <= 0:
        return None
    pad_x = max(16, int(round(bw * 0.14)))
    pad_y = max(12, int(round(bh * 0.08)))
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(w_img, x + bw + pad_x)
    y2 = min(h_img, y + bh + pad_y)
    if x2 <= x1 or y2 <= y1:
        return None
    crop = frame_bgr[y1:y2, x1:x2]
    return crop.copy() if crop.size > 0 else None


def _is_likely_store_basket(
    frame_bgr: np.ndarray,
    box: PixelRect,
    label: str,
    person_bbox: PixelRect,
) -> bool:
    """Return True if a COCO 'handbag'/'suitcase' detection is likely a plastic store shopping basket."""
    if label not in ("handbag", "suitcase"):
        return False
    bx, by, bw_b, bh_b = box
    px, py, _pw, ph = person_bbox
    if bw_b <= 0 or bh_b <= 0 or ph <= 0:
        return False
    box_cy = by + bh_b * 0.5
    if box_cy < py + 0.52 * ph:
        return False
    if label == "suitcase" and box_cy >= py + 0.58 * ph and bw_b >= bh_b * 0.90:
        return True
    h_img, w_img = frame_bgr.shape[:2]
    mx = int(round(bw_b * 0.15))
    my = int(round(bh_b * 0.15))
    x1 = max(0, min(w_img, bx + mx))
    y1 = max(0, min(h_img, by + my))
    x2 = max(x1, min(w_img, bx + bw_b - mx))
    y2 = max(y1, min(h_img, by + bh_b - my))
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 8 or float(crop.std()) < 10.0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    vivid = (s_ch >= 110) & (v_ch >= 70)
    blue = vivid & (h_ch >= 95) & (h_ch <= 130)
    green = vivid & (h_ch >= 38) & (h_ch <= 85)
    orange = vivid & (h_ch >= 5) & (h_ch <= 22)
    pink_red = (s_ch >= 120) & (v_ch >= 70) & ((h_ch >= 155) | (h_ch <= 5))
    frac = float(np.mean(blue | green | orange | pink_red))
    return frac >= 0.30


def _pose_cues(
    kps: List[Any],
    p_bbox: PixelRect,
    shelf_rects: List[PixelRect],
    bag_boxes: List[PixelRect],
    basket_boxes: List[PixelRect],
    phone_boxes: List[PixelRect],
    shelf_polys: Optional[Sequence[Optional[np.ndarray]]] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "reach_side": "",
        "touched_shelf_idx": None,
        "wrist_pts": [],
        "tucked": False,
        "occluded": False,
        "in_core_or_bag": False,
        "in_core": False,
        "tight_core": False,
        "in_personal_bag": False,
        "wrist_open": False,
        "two_hands_torso": False,
        "in_benign_basket": False,
        "holding_phone": False,
        "upper_chest_pose": False,
        "norm_sh": None,
        "has_lower_body_kps": False,
        "pose_crouch": False,
    }
    if not isinstance(kps, list) or len(kps) < 13:
        return out

    def pt(idx: int) -> Optional[Tuple[float, float]]:
        p = kps[idx]
        if not isinstance(p, (list, tuple)) or len(p) < 2:
            return None
        conf = float(p[2]) if len(p) > 2 else 0.9
        x, y = float(p[0]), float(p[1])
        if conf < 0.30 or (x <= 0 and y <= 0):
            return None
        return (x, y)

    ls, rs = pt(5), pt(6)
    le, re = pt(7), pt(8)
    lw, rw = pt(9), pt(10)
    lh, rh = pt(11), pt(12)
    lk = pt(13) if len(kps) >= 15 else None
    rk = pt(14) if len(kps) >= 15 else None
    nose = pt(0)
    px, py, pw, ph = p_bbox

    torso_h = max(24.0, ph * 0.42)
    if (ls or rs) and (lh or rh):
        sy = float(np.mean([p[1] for p in (ls, rs) if p is not None]))
        hy = float(np.mean([p[1] for p in (lh, rh) if p is not None]))
        torso_h = max(20.0, abs(hy - sy))
    if ls and rs:
        out["norm_sh"] = abs(ls[0] - rs[0]) / torso_h

    sh_cx = float(np.mean([p[0] for p in (ls, rs) if p is not None])) if (ls or rs) else (px + pw * 0.5)
    sh_cy = float(np.mean([p[1] for p in (ls, rs) if p is not None])) if (ls or rs) else (py + ph * 0.28)
    waist_y = float(np.mean([p[1] for p in (lh, rh) if p is not None])) if (lh or rh) else (py + ph * 0.55)

    if (lh or rh) and (lk or rk):
        out["has_lower_body_kps"] = True
        hy_c = float(np.mean([p[1] for p in (lh, rh) if p is not None]))
        ky_c = float(np.mean([p[1] for p in (lk, rk) if p is not None]))
        out["pose_crouch"] = bool((ky_c - hy_c) < 0.65 * torso_h or (hy_c - sh_cy) < 0.25 * ph)

    reach_sides: List[str] = []
    for side, wp in (("left", lw), ("right", rw)):
        if wp is None:
            continue
        out["wrist_pts"].append((int(round(wp[0])), int(round(wp[1]))))
        stretch = ((wp[0] - sh_cx) ** 2 + (wp[1] - sh_cy) ** 2) ** 0.5
        if shelf_rects:
            for s_idx, s_rect in enumerate(shelf_rects):
                s_poly = shelf_polys[s_idx] if (shelf_polys is not None and s_idx < len(shelf_polys)) else None
                if _pt_in_zone(wp[0], wp[1], s_rect, s_poly):
                    reach_sides.append(side)
                    if out["touched_shelf_idx"] is None:
                        out["touched_shelf_idx"] = s_idx
                    break
        elif (
            not _pt_in_any(wp[0], wp[1], bag_boxes)
            and not _pt_in_any(wp[0], wp[1], basket_boxes)
            and wp[1] <= sh_cy + 0.55 * torso_h
            and stretch > max(0.90 * torso_h, 0.50 * pw)
            and abs(wp[0] - sh_cx) > max(0.85 * pw, 0.90 * torso_h)
        ):
            reach_sides.append(side)

    if reach_sides:
        out["reach_side"] = "+".join(reach_sides)

    torso_arms = 0
    upper_chest_wrists = 0
    for side, wp in (("left", lw), ("right", rw)):
        if wp is None:
            continue
        in_basket = _pt_in_any(wp[0], wp[1], basket_boxes, pad=10)
        on_phone = _pt_in_any(wp[0], wp[1], phone_boxes, pad=14)
        in_bag = _pt_in_any(wp[0], wp[1], bag_boxes)
        in_core = abs(wp[0] - sh_cx) <= max(28.0, 0.36 * pw) and (sh_cy + 0.45 * torso_h) <= wp[1] <= (waist_y + 0.30 * torso_h)
        tight_core = abs(wp[0] - sh_cx) <= max(12.0, 0.22 * pw) and (sh_cy + 0.45 * torso_h) <= wp[1] <= (waist_y + 0.30 * torso_h)
        in_upper_chest = (
            side not in reach_sides
            and not in_bag
            and not in_basket
            and abs(wp[0] - sh_cx) <= max(26.0, 0.34 * pw)
            and (sh_cy + 0.05 * torso_h) <= wp[1] < (sh_cy + 0.48 * torso_h)
        )
        if in_upper_chest:
            upper_chest_wrists += 1

        if side in reach_sides:
            out["wrist_open"] = True
            continue

        if in_core or in_bag:
            torso_arms += 1
        elif not in_basket and not on_phone:
            out["wrist_open"] = True

        if in_basket and not in_bag:
            out["in_benign_basket"] = True
            continue
        if on_phone and not in_bag:
            out["holding_phone"] = True
        if in_bag:
            out["in_personal_bag"] = True
        if in_core and not on_phone:
            out["in_core"] = True
        if tight_core and not on_phone:
            out["tight_core"] = True
        if (in_core and not on_phone) or in_bag:
            out["in_core_or_bag"] = True
            out["tucked"] = True

    if (upper_chest_wrists >= 2 or (upper_chest_wrists >= 1 and out["holding_phone"])) and not out["in_personal_bag"]:
        out["upper_chest_pose"] = True

    if torso_arms >= 2 or (torso_arms >= 1 and len(out["wrist_pts"]) < 2):
        out["two_hands_torso"] = True

    if shelf_rects or nose is not None:
        for ep, wp in ((le, lw), (re, rw)):
            if ep is not None and wp is None:
                if _pt_in_any(ep[0], ep[1], basket_boxes, pad=14) and not _pt_in_any(ep[0], ep[1], bag_boxes):
                    out["in_benign_basket"] = True
                    continue
                if abs(ep[0] - sh_cx) <= max(35.0, 0.45 * pw) and (sh_cy - 10.0) <= ep[1] <= (waist_y + 0.35 * torso_h):
                    out["occluded"] = True
                    break
    return out


class BehaviorGate:
    """Isolated per-camera behavioral state machine + rolling crop buffer."""

    BUFFER_SEC = 12.0
    SAMPLE_SEC = 0.35
    ACTION_SAMPLE_SEC = 0.25
    TUCK_WIN_SEC = 7.0
    MERCH_TTL_SEC = 60.0
    BAG_RECENT_TTL_SEC = 3.0
    CARRY_ESCALATION_HOLD_SEC = 0.40
    BASKET_LATCH_FRAMES = 3
    BAG_STUFF_HOLD_SEC = 0.58
    STRICT_BAG_STUFF_HOLD_SEC = 0.59
    GARMENT_HOLD_SEC = 1.40
    CROUCH_HOLD_SEC = 1.10
    PHONE_LATCH_TTL_SEC = 4.0
    PHONE_POSE_HOLD_SEC = 1.5
    PHONE_POSE_LATCH_SEC = 2.5
    REACH_HOLD_SEC = 0.35
    BLADE_DROP = 0.40
    CROUCH_DROP = 0.28
    ID_LOSS_GRACE_SEC = 0.8
    MIN_FRAMES = 4
    TILE_PX = 384

    def __init__(
        self,
        camera_id: str,
        camera_name: str,
        *,
        dwell_sec: float = 3.0,
        release_wait_sec: float = 3.5,
        cooldown_sec: float = 12.0,
        zones: Sequence[Any] = (),
        strict_path_b: bool = False,
        high_recall_mode: bool = False,
        min_person_height_frac: float = 0.14,
        tuck_confirm_sec: float = 0.30,
        path_b_require_bag: bool = True,
        path_b_max_speed: float = 0.25,
        path_b_min_stopped_sec: float = 1.5,
        path_b_ignore_occlusion_only: bool = True,
        path_b_bag_hold_sec: float = 0.60,
        path_b_require_bag_crouch: bool = True,
        path_b_require_fresh_bag_entry: bool = True,
        path_b_bag_fresh_sec: float = 1.5,
        episode_mode: bool = False,
        episode_min_dwell_sec: float = 3.0,
        episode_reach_hold_sec: float = 0.25,
        episode_max_sec: float = 11.0,
        episode_depart_frac: float = 0.65,
    ):
        self.camera_id = camera_id
        self.camera_name = camera_name
        self.dwell_sec = float(dwell_sec)
        self.release_wait_sec = float(release_wait_sec)
        self.cooldown_sec = float(cooldown_sec)
        self.strict_path_b = bool(strict_path_b)
        self.high_recall_mode = bool(high_recall_mode)
        self.min_person_height_frac = max(0.0, float(min_person_height_frac))
        self.tuck_confirm_sec = max(0.0, float(tuck_confirm_sec))
        # Path B (shelf-free concealment) tightening. Occlusion-only hand cues and slow walking
        # used to be enough to arm a track; these bounds require a real bag/garment interaction
        # on a near-stationary shopper.
        self.path_b_require_bag = bool(path_b_require_bag)
        self.path_b_max_speed = max(0.02, float(path_b_max_speed))
        self.path_b_min_stopped_sec = max(0.0, float(path_b_min_stopped_sec))
        self.path_b_ignore_occlusion_only = bool(path_b_ignore_occlusion_only)
        self.path_b_bag_hold_sec = max(0.10, float(path_b_bag_hold_sec))
        self.path_b_require_bag_crouch = bool(path_b_require_bag_crouch)
        self.path_b_require_fresh_bag_entry = bool(path_b_require_fresh_bag_entry)
        self.path_b_bag_fresh_sec = max(0.2, float(path_b_bag_fresh_sec))
        self.episode_mode = bool(episode_mode)
        self.episode_min_dwell_sec = max(0.2, float(episode_min_dwell_sec))
        self.episode_reach_hold_sec = max(0.05, float(episode_reach_hold_sec))
        self.episode_max_sec = max(2.0, float(episode_max_sec))
        self.episode_depart_frac = max(0.2, float(episode_depart_frac))

        self._lock = threading.Lock()
        self._zones: List[Any] = coerce_zones(zones)
        self._tracks: Dict[int, Dict[str, Any]] = {}
        self._dispatch_queue: Deque[Tuple[np.ndarray, Dict[str, Any]]] = deque(maxlen=16)
        self._pickup_events: Deque[Dict[str, Any]] = deque(maxlen=32)
        self._prev_raw_ts: Optional[float] = None
        self._ts_offset: float = 0.0
        self._shelf_delta = LocalizedShelfDeltaTracker()
        self._clean_scene_jpg: bytes = b""
        self._clean_scene_ts: float = -1e9

    def pop_pickup_events(self) -> List[Dict[str, Any]]:
        """Drain recent shelf-pickup crop events captured by this camera."""
        with self._lock:
            items = list(self._pickup_events)
            self._pickup_events.clear()
            return items

    def mark_carried_openly(self, track_id: int, ttl_sec: float = 60.0) -> None:
        """Keep Path A open-carry merchandise memory active when VLM reports carried_openly."""
        with self._lock:
            st = self._tracks.get(int(track_id))
            if st is None:
                return
            now_ref = float(st["last_seen"])
            until = now_ref + max(5.0, float(ttl_sec))
            st["has_merchandise_until"] = max(float(st.get("has_merchandise_until") or 0.0), until)
            st["carried_openly_confirmed_until"] = until
            st["carry_escalation_ready"] = True
            st["carry_escalation_since"] = None
            st["carry_escalation_not_before"] = float(st.get("last_dispatch_ts") or now_ref) + 2.0

    def mark_staff(self, track_id: int, ttl_sec: float = 180.0) -> None:
        """Suppress a track identified as staff/cashier/worker for ``ttl_sec`` seconds."""
        with self._lock:
            st = self._tracks.get(int(track_id))
            if st is None:
                return
            now_ref = float(st["last_seen"])
            st["staff_until"] = max(float(st.get("staff_until") or 0.0), now_ref + max(10.0, float(ttl_sec)))
            self._reset_armed_cycle(st)

    def mark_decision_rejected(self, track_id: int, extra_sec: float = 12.0, escalation_ttl_sec: float = 45.0) -> None:
        """Apply a short cooldown after Decision Gate REJECT while allowing strong concealment cues to break through."""
        with self._lock:
            st = self._tracks.get(int(track_id))
            if st is None:
                return
            now_ref = float(st["last_seen"])
            st["cooldown"] = max(float(st.get("cooldown") or 0.0), now_ref + max(3.0, float(extra_sec)))
            until = now_ref + max(10.0, float(escalation_ttl_sec))
            st["has_merchandise_until"] = max(float(st.get("has_merchandise_until") or 0.0), until)
            st["carry_escalation_ready"] = True
            st["carry_escalation_since"] = None
            st["carry_escalation_not_before"] = float(st.get("last_dispatch_ts") or now_ref) + 1.0

    def extend_cooldown(self, track_id: int, extra_sec: float = 30.0) -> None:
        """Extend re-trigger cooldown after a low-confidence regular_browsing VLM verdict."""
        with self._lock:
            st = self._tracks.get(int(track_id))
            if st is None:
                return
            now_ref = float(st["last_seen"])
            st["cooldown"] = max(float(st.get("cooldown") or 0.0), now_ref + max(5.0, float(extra_sec)))

    def clear_merchandise(self, track_id: int) -> None:
        """Clear open-carry/merchandise memory after a benign VLM verdict (e.g., returned_to_shelf)."""
        with self._lock:
            st = self._tracks.get(int(track_id))
            if st is None:
                return
            st["has_merchandise_until"] = None
            st["carried_openly_confirmed_until"] = None
            st["carry_escalation_ready"] = False
            st["carry_escalation_since"] = None
            st["carry_escalation_not_before"] = 0.0

    def update_zones(self, zones: Sequence[Any]) -> None:
        new_zones = coerce_zones(zones)
        sig_new = [(z.name, z.role, round(z.x_norm, 6), round(z.y_norm, 6), round(z.w_norm, 6), round(z.h_norm, 6), z.pixel_rect, tuple(tuple(p) for p in z.points_norm)) for z in new_zones]
        with self._lock:
            sig_old = [(z.name, z.role, round(z.x_norm, 6), round(z.y_norm, 6), round(z.w_norm, 6), round(z.h_norm, 6), z.pixel_rect, tuple(tuple(p) for p in z.points_norm)) for z in self._zones]
            zones_changed = sig_new != sig_old
            self._zones = new_zones
            if zones_changed:
                self._shelf_delta.reset()

    def update_timing(self, *, camera_name: str, dwell_sec: float, release_wait_sec: float, cooldown_sec: float, zones: Sequence[Any], high_recall_mode: Optional[bool] = None) -> None:
        new_zones = coerce_zones(zones)
        sig_new = [(z.name, z.role, round(z.x_norm, 6), round(z.y_norm, 6), round(z.w_norm, 6), round(z.h_norm, 6), z.pixel_rect, tuple(tuple(p) for p in z.points_norm)) for z in new_zones]
        with self._lock:
            sig_old = [(z.name, z.role, round(z.x_norm, 6), round(z.y_norm, 6), round(z.w_norm, 6), round(z.h_norm, 6), z.pixel_rect, tuple(tuple(p) for p in z.points_norm)) for z in self._zones]
            zones_changed = sig_new != sig_old
            self.camera_name = camera_name
            self.dwell_sec = float(dwell_sec)
            self.release_wait_sec = float(release_wait_sec)
            self.cooldown_sec = float(cooldown_sec)
            if high_recall_mode is not None:
                self.high_recall_mode = bool(high_recall_mode)
            self._zones = new_zones
            if zones_changed:
                self._shelf_delta.reset()

    def has_armed_tracks(self) -> bool:
        with self._lock:
            return any(st.get("armed_ts") is not None for st in self._tracks.values()) or len(self._dispatch_queue) > 0

    def get_track_states(self) -> Dict[int, Dict[str, Any]]:
        """Return lightweight status snapshot per active track for live camera overlays."""
        with self._lock:
            return {
                int(tid): {
                    "phase": str(st.get("last_phase") or ""),
                    "armed": st.get("armed_ts") is not None,
                    "dwell": round(float(st.get("dwell") or 0.0), 1),
                    "in_zone": bool(st.get("in_zone")),
                }
                for tid, st in self._tracks.items()
            }

    def flush_armed_on_clip_end(self, frame_bgr: Optional[np.ndarray]) -> List[Tuple[np.ndarray, Dict[str, Any]]]:
        """Drain queued candidates and finalize any still-armed tracks at local clip EOF, then reset gate."""
        with self._lock:
            out: List[Tuple[np.ndarray, Dict[str, Any]]] = list(self._dispatch_queue)
            self._dispatch_queue.clear()
            if frame_bgr is not None and frame_bgr.size > 0:
                zone_names = [z.name for z in self._zones]
                for st in list(self._tracks.values()):
                    if (
                        st.get("armed_ts") is not None
                        and not self._should_suppress_active_browse(st, strict_mode=(self.strict_path_b and not self.high_recall_mode))
                        and float(st.get("last_seen", 0.0)) >= float(st.get("cooldown", 0.0))
                    ):
                        out.append(self._build_candidate(st, frame_bgr, "clip_end", zone_names))
            self._tracks.clear()
            self._shelf_delta.reset()
            self._clean_scene_jpg = b""
            self._clean_scene_ts = -1e9
            return out

    def reset_all(self) -> None:
        """Completely clear all tracks, buffers, timestamps, and shelf baselines."""
        with self._lock:
            self._tracks.clear()
            self._dispatch_queue.clear()
            self._pickup_events.clear()
            self._prev_raw_ts = None
            self._ts_offset = 0.0
            self._shelf_delta.reset()
            self._clean_scene_jpg = b""
            self._clean_scene_ts = -1e9

    def on_video_loop_restart(self) -> None:
        """Reset loop cooldowns and shelf baselines when a local video file rewinds to frame 0."""
        with self._lock:
            self._shelf_delta.reset()
            self._clean_scene_jpg = b""
            self._clean_scene_ts = -1e9
            for tid, st in list(self._tracks.items()):
                if st.get("armed_ts") is not None:
                    st["cooldown"] = 0.0
                    st["carried_openly_confirmed_until"] = None
                    st["has_merchandise_until"] = None
                    st["carry_escalation_ready"] = False
                    st["carry_escalation_since"] = None
                    st["carry_escalation_not_before"] = 0.0
                    st["bag_seen_ts"].clear()
                    st["bags"].clear()
                    st["episode_bags"].clear()
                else:
                    self._tracks.pop(tid, None)

    def _monotonic_ts(self, raw_ts: float) -> float:
        cur = float(raw_ts)
        if self._prev_raw_ts is not None and cur + 0.05 < self._prev_raw_ts:
            self._ts_offset += self._prev_raw_ts + (1.0 / 24.0)
        self._prev_raw_ts = cur
        return self._ts_offset + cur

    def _build_candidate(
        self,
        st: Dict[str, Any],
        frame_bgr: np.ndarray,
        cause: str,
        zone_names: List[str],
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if st["samples"]:
            ts_l, jpg_l, _ = st["samples"][-1]
            st["samples"][-1] = (ts_l, jpg_l, "RELEASE")
        grid = build_2x3_grid(st, frame_bgr, self.TILE_PX)
        seq_frames = extract_sequence_frames(st, max_frames=14)
        samples = st.get("samples") or []
        first_ts = st.get("first_sample_raw_ts")
        if first_ts is None and samples:
            first_ts = max(0.0, float(samples[0][0]) - self._ts_offset)
        ep_start_mono = st.get("reach_ts") or st.get("armed_ts") or st.get("first_sample_ts")
        ep_start_ts = max(0.0, float(ep_start_mono) - self._ts_offset) if ep_start_mono is not None else first_ts
        trig_ts = float(st.get("last_raw_ts") if st.get("last_raw_ts") is not None else max(0.0, float(st["last_seen"]) - self._ts_offset))
        tid = int(st["id"])
        delta_status = str(st.get("shelf_delta_status") or "none")
        delta_score = float(st.get("shelf_delta_score") or 0.0)
        delta_confirmed = bool(st.get("shelf_delta_confirmed"))
        trigger_mode = str(st.get("trigger_mode") or "shelf_reach_and_delta")
        video_crop_norm = compute_subject_video_crop_norm(
            [b[1:] for b in (st.get("bbox_history") or ())],
            st.get("bbox"),
            frame_bgr.shape[1],
            frame_bgr.shape[0],
        )
        cand = {
            "camera_id": self.camera_id,
            "camera_name": self.camera_name,
            "track_id": tid,
            "bbox": list(st["bbox"]),
            "dwell_sec": round(st["dwell"], 2),
            "reach_side": st["reach_side"],
            "behaviors": list(st["reasons"]),
            "nearby_bags": sorted(st["bags"] | set(st.get("episode_bags") or ())),
            "context_vessels": sorted(st.get("vessels") or ()),
            "has_store_vessel": bool(st.get("has_store_vessel")),
            "zone_names": zone_names or ["full_frame"],
            "dispatch_cause": cause,
            "trigger_mode": trigger_mode,
            "shelf_delta_status": delta_status,
            "shelf_delta_score": delta_score,
            "shelf_delta_confirmed": delta_confirmed,
            "high_priority": bool(
                delta_confirmed
                or ("bag_stuff" in st["reasons"])
                or bool(st["bags"] | set(st.get("episode_bags") or ()))
            ),
            "sequence_frames": seq_frames,
            "first_sample_ts": first_ts,
            "episode_start_ts": ep_start_ts,
            "trigger_ts": trig_ts,
            "pre_reach_jpg": st.get("pre_reach_jpg") or b"",
            "clean_scene_jpg": self._clean_scene_jpg or b"",
            "union_crop_rect": st.get("union_crop_rect"),
            "video_crop_norm": video_crop_norm,
            "upper_color_hist": st.get("upper_color_hist"),
            "person_reid_embedding": st.get("reid_embedding"),
            "person_crop_informative": bool(st.get("crop_informative")),
            "reason_hint": (
                f"Track ID #{tid} mode={trigger_mode} dwell={st['dwell']:.1f}s cause={cause} "
                f"shelf_delta={delta_status}({delta_score:.2f}) "
                f"vessels={','.join(sorted(st.get('vessels') or ())) or 'none'}"
            ),
        }
        return grid, cand

    def _path_b_garment_condition(self, cues: Dict[str, Any], st: Dict[str, Any], *, bladed_frame: bool) -> bool:
        """Corroborated shelf-free (Path B) concealment cue.

        Historical behaviour armed on "hands hidden near the torso while moving slowly", which
        fires on ordinary browsing and on walkers whose wrists are momentarily undetected.
        Path B now requires near-stationary motion plus a real personal-bag interaction, and
        occlusion-only evidence is ignored entirely.
        """
        if bool(cues.get("holding_phone")) or bool(cues.get("in_benign_basket")):
            return False
        if float(st.get("norm_speed") or 0.0) > self.path_b_max_speed:
            return False
        bag_contact = bool(cues.get("in_personal_bag"))
        hand_at_body = bool(bag_contact or cues.get("in_core") or cues.get("tight_core"))
        if self.path_b_require_bag:
            return bag_contact and hand_at_body
        if self.path_b_ignore_occlusion_only and bool(cues.get("occluded")) and not hand_at_body:
            return False
        # Relaxed variant (path_b_require_bag=False): still require the strongest body-language
        # signal (tight hands at the torso while bladed), never plain in_core browsing.
        return bool(cues.get("tight_core")) and bool(bladed_frame)

    @staticmethod
    def _should_suppress_active_browse(st: Dict[str, Any], *, strict_mode: bool = False) -> bool:
        req_reaches = 1 if strict_mode else 2
        if (
            st.get("trigger_mode") == "shelf_reach_and_delta"
            and not st["shelf_delta_confirmed"]
            and not st.get("armed_bag_contact")
            and int(st.get("post_arm_reach_frames") or 0) >= req_reaches
        ):
            return True
        if (
            strict_mode
            and st.get("trigger_mode") == "shelf_reach_and_delta"
            and st.get("shelf_delta_status") == "unchanged"
            and float(st.get("shelf_delta_score") or 0.0) < 0.08
            and not st["shelf_delta_confirmed"]
            and not st.get("armed_bag_contact")
        ):
            return True
        return False

    @staticmethod
    def _reset_armed_cycle(st: Dict[str, Any]) -> None:
        st["armed_ts"] = st["reach_ts"] = st["reach_peak_ts"] = st["tuck_ts"] = st["bladed_ts"] = st["crouch_ts"] = None
        st["last_conceal_ts"] = None
        st["bag_stuff_since"] = st["garment_hide_since"] = st["crouch_hide_since"] = None
        st["tuck_since"] = st["crouch_since"] = None
        st["tuck_hold_sec"] = 0.0
        st["wrist_was_open"] = False
        st["bag_free_ts"] = None
        st["bag_entry_fresh"] = False
        st["bag_entry_ts"] = None
        st["reach_hold_since"] = None
        st["reach_confirmed"] = False
        st["trigger_mode"] = "shelf_reach_and_delta"
        st["pickup_delta_logged"] = False
        st["post_arm_reach_frames"] = 0
        st["armed_bag_contact"] = False
        st["reasons"].clear()
        st["episode_bags"].clear()
        st["shelf_delta_status"] = "none"
        st["shelf_delta_score"] = 0.0
        st["shelf_delta_confirmed"] = False
        st["wrist_open_since_reach"] = False
        st["union_crop_rect"] = None
        st["ep_dwell"] = 0.0
        st["ep_fast_streak"] = 0.0
        st["ep_reach_sec"] = 0.0
        st["ep_reach_miss_ts"] = None
        st["ep_bag_sec"] = 0.0
        st["ep_bag_miss_ts"] = None
        st["ep_corridor_sec"] = 0.0
        st["ep_corridor_miss_ts"] = None
        st["ep_anchor"] = None
        st["ep_depart_since"] = None

    def step(
        self,
        frame_bgr: np.ndarray,
        raw_ts: float,
        tracks: List[Dict[str, Any]],
        bag_dets: List[Dict[str, Any]],
        *,
        recent_pickups: Any = None,
        staff_cache: Any = None,
    ) -> Tuple[Optional[np.ndarray], Optional[Dict[str, Any]], Dict[str, Any]]:
        if frame_bgr is None or frame_bgr.size == 0:
            return None, None, {"tracks": 0, "gate_state": "NO_IMAGE"}

        with self._lock:
            h_img, w_img = frame_bgr.shape[:2]
            now = self._monotonic_ts(raw_ts)

            shelf_rects: List[PixelRect] = []
            shelf_polys: List[Optional[np.ndarray]] = []
            shelf_zone_names: List[str] = []
            aisle_rects: List[PixelRect] = []
            aisle_polys: List[Optional[np.ndarray]] = []
            zone_names: List[str] = []
            for z in self._zones:
                rect = z.to_pixel_rect(w_img, h_img)
                if rect is None:
                    continue
                poly = z.to_pixel_polygon(w_img, h_img) if hasattr(z, "to_pixel_polygon") else None
                zone_names.append(z.name)
                if z.role == "shelf":
                    shelf_rects.append(rect)
                    shelf_polys.append(poly)
                    shelf_zone_names.append(z.name)
                else:
                    aisle_rects.append(rect)
                    aisle_polys.append(poly)
            hr_rects = _derive_hr_rects(aisle_rects, shelf_rects, w_img, h_img)
            hr_polys = aisle_polys if aisle_rects else None

            bags = [b for b in (bag_dets or []) if isinstance(b, dict) and isinstance(b.get("Box") or b.get("bbox"), (list, tuple))]
            bag_boxes: List[PixelRect] = [tuple(int(round(float(v))) for v in (b.get("Box") or b.get("bbox"))[:4]) for b in bags]
            bag_labels: List[str] = [str(b.get("Class", b.get("label", "bag"))).strip().lower() for b in bags]

            # Pass 1: associate vessels and compute pose cues for all active tracks
            prepared: List[Tuple[int, Dict[str, Any], PixelRect, Dict[str, Any], List[PixelRect], bool]] = []
            delta_inputs: List[Dict[str, Any]] = []
            seen = set()

            for tr in tracks or []:
                if not isinstance(tr, dict):
                    continue
                tid = int(tr.get("track_id", -1))
                bb = tr.get("bbox") or []
                if tid < 0 or len(bb) < 4:
                    continue
                x, y, bw, bh = [int(v) for v in bb[:4]]
                if h_img >= 360 and self.min_person_height_frac > 0.0 and bh < self.min_person_height_frac * float(h_img):
                    continue
                seen.add(tid)
                st = self._tracks.setdefault(
                    tid,
                    {
                        "id": tid, "last_seen": now, "last_ts": None, "fc": 0, "in_zone": False, "enter_ts": None, "exit_ts": None,
                        "dwell": 0.0, "samples": deque(maxlen=80), "last_samp": -1e9, "sh": deque(maxlen=40),
                        "zone_sh": deque(maxlen=40), "heights": deque(maxlen=40), "last_y2": None,
                        "reach_ts": None, "reach_peak_ts": None, "reach_side": "", "tuck_ts": None,
                        "bladed_ts": None, "crouch_ts": None, "armed_ts": None, "reasons": [], "peak_ov": b"",
                        "last_conceal_ts": None, "last_dispatch_ts": None, "last_phase": "",
                        "cooldown": 0.0, "staff_until": 0.0, "tuck_hold_sec": 0.0,
                        "bags": set(), "bag_seen_ts": {}, "episode_bags": set(),
                        "vessels": set(), "bbox": [x, y, bw, bh],
                        "last_touched_shelf_idx": None, "shelf_delta_status": "none",
                        "shelf_delta_score": 0.0, "shelf_delta_confirmed": False,
                        "basket_hits": 0, "basket_miss": 0, "has_store_vessel": False,
                        "wrist_was_open": False, "wrist_open_since_reach": False,
                        "last_wrist_pts": None, "last_wrist_move_ts": 0.0,
                        "bag_stuff_since": None, "bag_free_ts": None, "bag_entry_fresh": False, "bag_entry_ts": None,
                        "tuck_since": None, "crouch_since": None,
                        "garment_hide_since": None, "crouch_hide_since": None,
                        "last_center": None, "norm_speed": 0.0, "stopped_sec": 0.0, "path_b_stopped_sec": 0.0,
                        "has_merchandise_until": None, "carried_openly_confirmed_until": None,
                        "carry_escalation_ready": False, "carry_escalation_since": None, "carry_escalation_not_before": 0.0,
                        "last_pickup_recorded_ts": -1e9, "pickup_delta_logged": False,
                        "trigger_mode": "shelf_reach_and_delta", "upper_color_hist": None,
                        "reid_embedding": None, "crop_informative": False,
                        "pre_reach_jpg": b"", "pre_reach_ts": None, "post_arm_reach_frames": 0,
                        "armed_bag_contact": False,
                        "phone_seen_until": 0.0, "phone_pose_since": None, "phone_pose_until": 0.0,
                        "reach_hold_since": None, "reach_confirmed": False,
                        "first_sample_ts": None, "union_crop_rect": None, "bbox_history": deque(maxlen=150),
                    },
                )
                cx_t, cy_t = x + bw * 0.5, y + bh * 0.5
                prev_c = st.get("last_center")
                if prev_c is not None and (now - prev_c[0]) > 1e-4:
                    dt_c = now - prev_c[0]
                    dist_c = ((cx_t - prev_c[1]) ** 2 + (cy_t - prev_c[2]) ** 2) ** 0.5
                    st["norm_speed"] = (dist_c / dt_c) / max(40.0, float(bh))
                else:
                    st["norm_speed"] = 0.0
                st["last_center"] = (now, cx_t, cy_t)
                st["last_seen"] = now
                st["last_raw_ts"] = float(raw_ts)
                st["fc"] += 1
                st["bbox"] = [x, y, bw, bh]
                bh_hist = st.get("bbox_history")
                if bh_hist is not None:
                    eff_buf = max(self.BUFFER_SEC, 14.0) if self.episode_mode else self.BUFFER_SEC
                    bh_hist.append((now, x, y, bw, bh))
                    while bh_hist and (now - bh_hist[0][0]) > eff_buf:
                        bh_hist.popleft()

                margin = max(30, int(bw * 0.25))
                near_bags: List[PixelRect] = []
                near_baskets: List[PixelRect] = []
                near_phones: List[PixelRect] = []
                near_all_vessels: List[PixelRect] = []
                for idx_b, bb_i in enumerate(bag_boxes):
                    if not _boxes_close((x, y, bw, bh), bb_i, margin):
                        continue
                    lbl = bag_labels[idx_b]
                    st["vessels"].add(lbl)
                    if lbl in _BENIGN_VESSEL_CLASSES:
                        near_baskets.append(bb_i)
                        near_all_vessels.append(bb_i)
                    elif lbl in _PHONE_CLASSES:
                        near_phones.append(bb_i)
                    elif lbl in ("handbag", "suitcase") and _is_likely_store_basket(frame_bgr, bb_i, lbl, (x, y, bw, bh)):
                        st["vessels"].add("shopping basket")
                        near_baskets.append(bb_i)
                        near_all_vessels.append(bb_i)
                    elif lbl in _PERSONAL_BAG_CLASSES or "bag" in lbl:
                        near_bags.append(bb_i)
                        near_all_vessels.append(bb_i)
                        st["bag_seen_ts"][lbl] = now

                stale_bags = [lbl_b for lbl_b, ts_b in st["bag_seen_ts"].items() if (now - float(ts_b)) > self.BAG_RECENT_TTL_SEC]
                for lbl_b in stale_bags:
                    st["bag_seen_ts"].pop(lbl_b, None)
                st["bags"] = set(st["bag_seen_ts"].keys())
                if st["reach_ts"] is not None or st["armed_ts"] is not None:
                    st["episode_bags"].update(st["bags"])

                if near_baskets:
                    st["basket_hits"] = min(12, int(st["basket_hits"]) + 1)
                    st["basket_miss"] = 0
                    if st["basket_hits"] >= self.BASKET_LATCH_FRAMES:
                        st["has_store_vessel"] = True
                else:
                    st["basket_miss"] = int(st["basket_miss"]) + 1
                    if st["basket_miss"] >= 15:
                        st["has_store_vessel"] = False
                        st["basket_hits"] = 0

                in_hr = _in_aisle((x, y, bw, bh), hr_rects, hr_polys)
                cues = _pose_cues(tr.get("keypoints") or [], (x, y, bw, bh), shelf_rects, near_bags, near_baskets, near_phones, shelf_polys=shelf_polys)
                # Distinguish a fresh hand-in-bag entry (stuffing) from simply carrying an open tote
                # with the hand resting inside it. Continuous contact from before the track was first
                # seen has no "fresh" transition, so it cannot arm either Path A or Path B.
                raw_in_bag = bool(cues["in_personal_bag"])
                if not raw_in_bag:
                    st["bag_free_ts"] = now
                    st["bag_entry_fresh"] = False
                    st["bag_entry_ts"] = None
                else:
                    if (
                        not st.get("bag_entry_fresh")
                        and st.get("bag_free_ts") is not None
                        and (now - float(st["bag_free_ts"])) <= self.path_b_bag_fresh_sec
                    ):
                        st["bag_entry_fresh"] = True
                        st["bag_entry_ts"] = now
                    fresh_entry = bool(st.get("bag_entry_fresh")) and (
                        st.get("bag_entry_ts") is None
                        or (now - float(st["bag_entry_ts"])) <= max(8.0, self.path_b_bag_fresh_sec * 4.0)
                    )
                    if (self.high_recall_mode or self.strict_path_b) and self.path_b_require_fresh_bag_entry and not fresh_entry:
                        cues["in_personal_bag"] = False
                        cues["tucked"] = bool(cues["in_core"] and not cues["holding_phone"])
                        cues["in_core_or_bag"] = cues["tucked"]
                if cues["wrist_open"]:
                    st["wrist_was_open"] = True
                    if st.get("reach_ts") is not None:
                        st["wrist_open_since_reach"] = True
                w_pts = cues["wrist_pts"]
                prev_w_pts = st.get("last_wrist_pts")
                if w_pts and prev_w_pts and len(w_pts) == len(prev_w_pts):
                    max_w_disp = max(
                        ((wp[0] - pwp[0]) ** 2 + (wp[1] - pwp[1]) ** 2) ** 0.5
                        for wp, pwp in zip(w_pts, prev_w_pts)
                    )
                    if max_w_disp >= max(4.0, float(bh) * 0.03):
                        st["last_wrist_move_ts"] = now
                elif w_pts and not prev_w_pts:
                    st["last_wrist_move_ts"] = now
                st["last_wrist_pts"] = list(w_pts) if w_pts else None
                if cues["touched_shelf_idx"] is not None:
                    st["last_touched_shelf_idx"] = cues["touched_shelf_idx"]
                if near_phones or cues["holding_phone"]:
                    st["phone_seen_until"] = max(float(st.get("phone_seen_until") or 0.0), now + self.PHONE_LATCH_TTL_SEC)

                prepared.append((tid, st, (x, y, bw, bh), cues, near_all_vessels, in_hr))
                delta_inputs.append({
                    "tid": tid,
                    "bbox": (x, y, bw, bh),
                    "wrists": cues["wrist_pts"],
                    "reach_active": bool(cues["reach_side"]),
                    "touched_shelf_idx": cues["touched_shelf_idx"],
                })

            if not self._clean_scene_jpg or (len(prepared) == 0 and (now - self._clean_scene_ts) >= 5.0):
                clean_enc = _encode_jpg(frame_bgr)
                if clean_enc:
                    self._clean_scene_jpg = clean_enc
                    self._clean_scene_ts = now

            if self.episode_mode:
                return self._step_episode_mode(
                    frame_bgr=frame_bgr,
                    raw_ts=raw_ts,
                    now=now,
                    w_img=w_img,
                    h_img=h_img,
                    prepared=prepared,
                    seen=seen,
                    shelf_rects=shelf_rects,
                    shelf_zone_names=shelf_zone_names,
                    zone_names=zone_names,
                    staff_cache=staff_cache,
                )

            delta_map = self._shelf_delta.step(frame_bgr, now, shelf_rects, delta_inputs, shelf_polys=shelf_polys)

            # Pass 2: update track state machines, multi-shelf crops, and dispatch queue
            for tid, st, (x, y, bw, bh), cues, near_all_vessels, in_hr in prepared:
                d_res = delta_map.get(tid) or {}
                d_status = str(d_res.get("status") or "none")
                d_score = float(d_res.get("score") or 0.0)
                d_conf = bool(d_res.get("confirmed"))

                if d_conf:
                    st["shelf_delta_status"] = "confirmed"
                    st["shelf_delta_score"] = max(float(st.get("shelf_delta_score") or 0.0), d_score)
                    st["shelf_delta_confirmed"] = True
                elif not st.get("shelf_delta_confirmed") and d_status != "none":
                    st["shelf_delta_status"] = d_status
                    st["shelf_delta_score"] = d_score

                if in_hr:
                    st["in_zone"] = True
                    st["exit_ts"] = None
                    if st["enter_ts"] is None:
                        st["enter_ts"] = now
                    st["dwell"] = now - st["enter_ts"]
                else:
                    if st["exit_ts"] is None:
                        st["exit_ts"] = now
                    if (now - st["exit_ts"]) > 0.5:
                        if st["armed_ts"] is not None and now >= st["cooldown"]:
                            recent_disp = st.get("last_dispatch_ts") is not None and (now - float(st["last_dispatch_ts"])) < min(2.0, self.cooldown_sec)
                            if (
                                not recent_disp
                                and len(st["samples"]) >= 2
                                and not self._should_suppress_active_browse(st, strict_mode=(self.strict_path_b and not self.high_recall_mode))
                            ):
                                self._dispatch_queue.append(self._build_candidate(st, frame_bgr, "zone_exit", zone_names))
                                st["last_dispatch_ts"] = now
                                st["cooldown"] = now + self.cooldown_sec
                        st["in_zone"] = False
                        st["enter_ts"] = None
                        st["dwell"] = 0.0
                        st["path_b_stopped_sec"] = 0.0
                        st["zone_sh"].clear()
                        self._reset_armed_cycle(st)
                        self._shelf_delta.clear_episode(tid)

                mature = st["in_zone"] and st["dwell"] >= self.dwell_sec and st["fc"] >= self.MIN_FRAMES
                fast_shelf_ready = (
                    st["in_zone"]
                    and st["dwell"] >= min(self.dwell_sec, 0.5)
                    and st["fc"] >= 3
                    and bool(st["shelf_delta_confirmed"])
                    and not cues["in_benign_basket"]
                )
                reach_now = bool(cues["reach_side"])
                if cues["upper_chest_pose"] and not cues["in_personal_bag"] and not reach_now:
                    if st.get("phone_pose_since") is None:
                        st["phone_pose_since"] = now
                    elif (now - float(st["phone_pose_since"])) >= self.PHONE_POSE_HOLD_SEC:
                        st["phone_pose_until"] = max(float(st.get("phone_pose_until") or 0.0), now + self.PHONE_POSE_LATCH_SEC)
                else:
                    st["phone_pose_since"] = None

                if self.high_recall_mode or self.strict_path_b:
                    reach_hold_req = 0.25 if self.high_recall_mode else self.REACH_HOLD_SEC
                    if reach_now and float(st.get("norm_speed") or 0.0) <= 0.70:
                        if st.get("reach_hold_since") is None:
                            st["reach_hold_since"] = now
                        if (now - float(st["reach_hold_since"])) >= reach_hold_req:
                            st["reach_confirmed"] = True
                    elif not reach_now:
                        st["reach_hold_since"] = None
                        st["reach_confirmed"] = False
                    reach_valid = bool(st.get("reach_confirmed")) or d_conf
                else:
                    reach_valid = reach_now or d_conf

                pre_reach_path_b = (
                    st["armed_ts"] is not None
                    and st.get("trigger_mode") == "shelf_free_tuck"
                    and st["reach_ts"] is None
                    and "bag_stuff" not in st["reasons"]
                    and "crouch_hide" not in st["reasons"]
                )
                if pre_reach_path_b and (reach_valid or d_conf):
                    self._reset_armed_cycle(st)
                    if d_conf:
                        st["shelf_delta_status"] = "confirmed"
                        st["shelf_delta_score"] = d_score
                        st["shelf_delta_confirmed"] = True
                if reach_valid:
                    if reach_now and st["armed_ts"] is None:
                        if st["reach_ts"] is None:
                            st["reach_ts"] = now
                        st["reach_peak_ts"] = now
                        st["reach_side"] = cues["reach_side"]
                    merch_ttl = 30.0 if self.strict_path_b else self.MERCH_TTL_SEC
                    st["has_merchandise_until"] = max(float(st.get("has_merchandise_until") or 0.0), now + merch_ttl)
                    need_pickup_log = (now - float(st["last_pickup_recorded_ts"])) >= 4.0 or (
                        d_conf and not st.get("pickup_delta_logged")
                    )
                    if need_pickup_log:
                        p_crop = _crop_person(frame_bgr, x, y, bw, bh, w_img, h_img)
                        if p_crop is not None:
                            lsi = st.get("last_touched_shelf_idx")
                            z_lbl = (
                                shelf_zone_names[int(lsi)]
                                if lsi is not None and 0 <= int(lsi) < len(shelf_zone_names)
                                else (shelf_zone_names[0] if shelf_zone_names else (zone_names[0] if zone_names else "aisle"))
                            )
                            self._pickup_events.append({
                                "camera_id": self.camera_id,
                                "track_id": tid,
                                "ts": float(raw_ts),
                                "person_crop_bgr": p_crop,
                                "shelf_zone": z_lbl,
                                "delta_score": float(st.get("shelf_delta_score") or d_score),
                                "upper_color_hist": compute_upper_color_hist(p_crop),
                            })
                            st["last_pickup_recorded_ts"] = now
                            if d_conf:
                                st["pickup_delta_logged"] = True

                phone_active = (
                    cues["holding_phone"]
                    or now <= float(st.get("phone_seen_until") or 0.0)
                    or now <= float(st.get("phone_pose_until") or 0.0)
                )
                phone_suppress = phone_active and not cues["in_personal_bag"]

                pool = st["zone_sh"] if len(st["zone_sh"]) >= 4 else st["sh"]
                norm_sh_ok = cues["norm_sh"] is not None and len(pool) >= 3 and cues["norm_sh"] <= float(np.percentile(list(pool), 85)) * (1.0 - self.BLADE_DROP)

                if self.strict_path_b and not self.high_recall_mode:
                    occ_allowed = cues["occluded"] and (cues["in_personal_bag"] or st["shelf_delta_confirmed"])
                    raw_tucked = cues["tucked"] or occ_allowed
                else:
                    occ_corroborated = cues["occluded"] and (
                        cues["in_personal_bag"] or cues["in_core"] or cues["two_hands_torso"]
                    )
                    raw_tucked = cues["tucked"] or occ_corroborated

                effective_tuck = raw_tucked and not cues["in_benign_basket"] and not phone_suppress
                conc = bool(effective_tuck or len(cues["wrist_pts"]) < 2)

                dt_frame = 0.35 if st.get("last_ts") is None else min(1.0, max(0.05, now - float(st["last_ts"])))
                st["last_ts"] = now
                if st["fc"] >= 2 and float(st.get("norm_speed") or 0.0) <= 0.45:
                    st["stopped_sec"] = min(60.0, float(st.get("stopped_sec") or 0.0) + dt_frame)
                else:
                    st["stopped_sec"] = 0.0
                if st["fc"] >= 2 and float(st.get("norm_speed") or 0.0) <= self.path_b_max_speed:
                    st["path_b_stopped_sec"] = min(60.0, float(st.get("path_b_stopped_sec") or 0.0) + dt_frame)
                else:
                    st["path_b_stopped_sec"] = 0.0
                if effective_tuck:
                    if self.high_recall_mode or self.strict_path_b:
                        if st.get("tuck_since") is None:
                            st["tuck_since"] = now
                        st["tuck_hold_sec"] = max(0.0, now - float(st["tuck_since"]))
                    else:
                        st["tuck_hold_sec"] = float(st.get("tuck_hold_sec") or 0.0) + dt_frame
                else:
                    st["tuck_since"] = None
                    st["tuck_hold_sec"] = 0.0
                tuck_req = 0.22 if (cues["in_personal_bag"] or st["shelf_delta_confirmed"]) else self.tuck_confirm_sec

                bladed_frame = (
                    (not reach_now or conc)
                    and conc
                    and not cues["in_benign_basket"]
                    and norm_sh_ok
                )
                crouch_frame = False
                if (not reach_now or conc) and not cues["in_benign_basket"] and len(st["heights"]) >= 3 and float(st.get("norm_speed") or 0.0) <= 0.55:
                    bh_base = float(np.percentile(list(st["heights"]), 90))
                    y2 = y + bh
                    steady = st["last_y2"] is None or abs(y2 - st["last_y2"]) <= max(28.0, bh_base * 0.12)
                    if self.strict_path_b and not self.high_recall_mode:
                        if cues.get("has_lower_body_kps"):
                            crouch_frame = bh_base > 30.0 and bh <= bh_base * (1.0 - self.CROUCH_DROP) and steady and bool(cues.get("pose_crouch"))
                        else:
                            crouch_frame = (
                                bh_base > 30.0
                                and bh <= bh_base * (1.0 - max(self.CROUCH_DROP, 0.28))
                                and steady
                                and float(st.get("norm_speed") or 0.0) <= 0.40
                            )
                    else:
                        crouch_frame = bh_base > 30.0 and bh <= bh_base * (1.0 - self.CROUCH_DROP) and steady
                if not crouch_frame and self.high_recall_mode and bool(cues.get("pose_crouch")) and float(st.get("norm_speed") or 0.0) <= 0.45 and not cues["in_benign_basket"]:
                    crouch_frame = True
                if crouch_frame:
                    if st.get("crouch_since") is None:
                        st["crouch_since"] = now
                else:
                    st["crouch_since"] = None

                tuck_now = bladed_now = crouch_now = False
                bag_stuff_hit = garment_hit = crouch_hide_hit = False
                has_merchandise_active = st["has_merchandise_until"] is not None and now <= float(st["has_merchandise_until"])
                is_staff_suppressed = float(st.get("staff_until") or 0.0) > now
                cd_ok = (now >= st["cooldown"]) and (not is_staff_suppressed)
                if (
                    not cd_ok
                    and st.get("carry_escalation_ready")
                    and has_merchandise_active
                    and st["armed_ts"] is None
                    and now >= float(st.get("carry_escalation_not_before") or 0.0)
                ):
                    strong_carry_cue = (
                        not reach_now
                        and not cues["in_benign_basket"]
                        and not phone_suppress
                        and (
                            cues["in_personal_bag"]
                            or st["shelf_delta_confirmed"]
                            or (crouch_frame and (cues["in_core"] or cues["in_personal_bag"] or cues["occluded"]))
                        )
                    )
                    if strong_carry_cue:
                        if st["carry_escalation_since"] is None:
                            st["carry_escalation_since"] = now
                        elif (now - float(st["carry_escalation_since"])) >= self.CARRY_ESCALATION_HOLD_SEC:
                            st["cooldown"] = now
                            cd_ok = True
                            st["carry_escalation_ready"] = False
                            st["carry_escalation_since"] = None
                    else:
                        st["carry_escalation_since"] = None
                elif st["armed_ts"] is not None or not has_merchandise_active:
                    st["carry_escalation_since"] = None
                fast_reach_tuck = (
                    st["in_zone"]
                    and st["dwell"] >= min(self.dwell_sec, 1.0)
                    and st["fc"] >= self.MIN_FRAMES
                    and st["reach_ts"] is not None
                    and not cues["in_benign_basket"]
                    and not phone_suppress
                    and (
                        cues["in_personal_bag"]
                        or (not self.strict_path_b and cues["in_core"] and cues["two_hands_torso"])
                    )
                )

                if (mature or fast_shelf_ready or fast_reach_tuck) and st["armed_ts"] is None and not is_staff_suppressed:
                    if reach_valid and reach_now:
                        if st["reach_ts"] is None:
                            st["reach_ts"] = now
                        st["reach_peak_ts"] = now
                        st["reach_side"] = cues["reach_side"]
                    dt_r = (now - st["reach_ts"]) if st["reach_ts"] is not None else -1.0
                    rec_r = st["reach_ts"] is not None and 0.15 <= dt_r <= self.TUCK_WIN_SEC

                    if rec_r and effective_tuck and st["tuck_hold_sec"] >= tuck_req:
                        tuck_now = True
                        st["tuck_ts"] = now
                    if rec_r and bladed_frame and (
                        (effective_tuck and st["tuck_hold_sec"] >= tuck_req)
                        or st["shelf_delta_confirmed"]
                        or cues["in_personal_bag"]
                    ):
                        bladed_now = True
                        st["bladed_ts"] = now
                    crouch_held = st.get("crouch_since") is not None and (now - float(st["crouch_since"])) >= 0.45
                    if rec_r and crouch_frame and (
                        not (self.high_recall_mode or self.strict_path_b)
                        or (crouch_held and (effective_tuck or cues["in_personal_bag"] or cues["occluded"] or st["shelf_delta_confirmed"]))
                    ):
                        crouch_now = True
                        st["crouch_ts"] = now

                    # Path A delayed open-carry fallback within pickup/reach memory window
                    if has_merchandise_active and not rec_r and not reach_now:
                        wrist_active = bool(st.get("wrist_open_since_reach")) or (now - float(st.get("last_wrist_move_ts") or 0.0)) <= 2.5
                        delayed_ok = (
                            cues["in_personal_bag"]
                            or st["shelf_delta_confirmed"]
                            or (st["tuck_hold_sec"] >= 0.45 and wrist_active)
                        )
                        if delayed_ok:
                            if effective_tuck:
                                tuck_now = True
                                st["tuck_ts"] = now
                            if bladed_frame and (effective_tuck or cues["occluded"]):
                                bladed_now = True
                                st["bladed_ts"] = now
                            if crouch_frame:
                                crouch_now = True
                                st["crouch_ts"] = now
                            if tuck_now or bladed_now or crouch_now:
                                st["trigger_mode"] = "carry_delayed"

                if not bladed_frame and not bladed_now and cues["norm_sh"] is not None:
                    st["sh"].append(float(cues["norm_sh"]))
                    if in_hr and not reach_now:
                        st["zone_sh"].append(float(cues["norm_sh"]))
                if not crouch_frame and not crouch_now:
                    st["heights"].append(float(bh))
                st["last_y2"] = float(y + bh)

                # Path B: Smart Shelf-Free Tuck (catches cross-cam concealment with event-driven ReID)
                dwell_b_req = min(self.dwell_sec, 2.0) if self.strict_path_b else min(self.dwell_sec, 0.8)
                mature_b = st["in_zone"] and st["dwell"] >= dwell_b_req and st["fc"] >= self.MIN_FRAMES
                vessel_suppress = st["has_store_vessel"] and not cues["in_personal_bag"]
                if self.high_recall_mode:
                    path_b_eligible = (
                        mature_b
                        and float(st.get("path_b_stopped_sec") or 0.0) >= self.path_b_min_stopped_sec
                        and cd_ok
                        and st["armed_ts"] is None
                        and not cues["in_benign_basket"]
                        and not vessel_suppress
                        and not phone_suppress
                    )
                else:
                    path_b_eligible = (
                        mature_b
                        and cd_ok
                        and st["armed_ts"] is None
                        and st["reach_ts"] is None
                        and not reach_now
                        and not st["shelf_delta_confirmed"]
                        and not has_merchandise_active
                        and st["wrist_was_open"]
                        and not cues["in_benign_basket"]
                        and not vessel_suppress
                        and not phone_suppress
                    )
                if path_b_eligible:
                    bag_cond = (
                        cues["in_personal_bag"]
                        and not cues["holding_phone"]
                        and float(st.get("norm_speed") or 0.0) <= self.path_b_max_speed
                    )
                    slowed_down = float(st.get("norm_speed") or 0.0) <= 0.85
                    if self.strict_path_b and not self.high_recall_mode:
                        garment_cond = (
                            not cues["holding_phone"]
                            and not cues["in_benign_basket"]
                            and slowed_down
                            and (
                                (cues["tight_core"] and bladed_frame)
                                or (cues["occluded"] and bladed_frame and cues["two_hands_torso"])
                            )
                        )
                    elif self.high_recall_mode:
                        garment_cond = False if self.path_b_require_bag else self._path_b_garment_condition(cues, st, bladed_frame=bladed_frame)
                    else:
                        garment_cond = (
                            (cues["in_core"] or (cues["occluded"] and bladed_frame))
                            and slowed_down
                            and (cues["two_hands_torso"] or bladed_frame)
                            and not cues["holding_phone"]
                        )
                    crouch_cond = (
                        crouch_frame
                        and (self.high_recall_mode or cues["in_core"] or cues["in_personal_bag"] or cues["occluded"])
                        and not cues["holding_phone"]
                        and (
                            not (self.high_recall_mode or self.strict_path_b)
                            or not self.path_b_require_bag_crouch
                            or cues["in_personal_bag"]
                            or st["shelf_delta_confirmed"]
                        )
                    )

                    bag_req = self.path_b_bag_hold_sec if self.high_recall_mode else (self.STRICT_BAG_STUFF_HOLD_SEC if self.strict_path_b else self.BAG_STUFF_HOLD_SEC)
                    if bag_cond:
                        # A hand that has been resting in an open tote since the track appeared is
                        # "carrying", not "stuffing": require a fresh entry into the bag box.
                        fresh_entry = (not (self.high_recall_mode or self.strict_path_b)) or (not self.path_b_require_fresh_bag_entry) or bool(st.get("bag_entry_fresh"))
                        if not fresh_entry:
                            st["bag_stuff_since"] = None
                        elif st["bag_stuff_since"] is None:
                            st["bag_stuff_since"] = now
                        elif (now - st["bag_stuff_since"]) >= bag_req:
                            bag_stuff_hit = True
                    else:
                        st["bag_stuff_since"] = None

                    garment_req = 0.45 if self.high_recall_mode else (self.GARMENT_HOLD_SEC if self.strict_path_b else 0.70)
                    if garment_cond:
                        if st["garment_hide_since"] is None:
                            st["garment_hide_since"] = now
                        elif (now - st["garment_hide_since"]) >= garment_req:
                            garment_hit = True
                    else:
                        st["garment_hide_since"] = None

                    crouch_req = 0.45 if self.high_recall_mode else (self.CROUCH_HOLD_SEC if self.strict_path_b else 0.60)
                    if crouch_cond:
                        if st["crouch_hide_since"] is None:
                            st["crouch_hide_since"] = now
                        elif (now - st["crouch_hide_since"]) >= crouch_req:
                            crouch_hide_hit = True
                    else:
                        st["crouch_hide_since"] = None
                else:
                    st["bag_stuff_since"] = st["garment_hide_since"] = st["crouch_hide_since"] = None

                if self.strict_path_b and not self.high_recall_mode and (garment_hit or crouch_hide_hit):
                    # In strict mode, Path B garment/crouch concealment requires an ONNX ReID model and a recent pickup match
                    reid_ok = False
                    if recent_pickups is not None:
                        reid_mod = _load_local("reid_embedder")
                        embedder = reid_mod.get_shared_reid_embedder()
                        if embedder.has_onnx_model():
                            p_crop_chk = _crop_person(frame_bgr, x, y, bw, bh, w_img, h_img)
                            emb_chk = embedder.extract_embedding(p_crop_chk) if p_crop_chk is not None else None
                            inf_chk = reid_mod.is_informative_crop(p_crop_chk)
                            reid_ok = recent_pickups.has_reid_match(
                                float(raw_ts),
                                emb_chk,
                                query_informative=inf_chk,
                                min_reid_sim=0.68,
                                exclude_camera_track=(self.camera_id, tid),
                            )
                    if not reid_ok:
                        garment_hit = False
                        crouch_hide_hit = False

                path_b_hit = bag_stuff_hit or garment_hit or crouch_hide_hit

                phase = (
                    "STAFF" if is_staff_suppressed else
                    "TUCK" if (tuck_now or bag_stuff_hit or garment_hit) else
                    "BLADED" if bladed_now else
                    "CROUCH" if (crouch_now or crouch_hide_hit) else
                    "PRE" if not (mature or fast_shelf_ready or mature_b) else
                    "REACH" if reach_now else
                    "POST" if st["armed_ts"] is not None else
                    "BROWSE"
                )
                def _append_sample(phase_lbl: str) -> None:
                    ux1, uy1, ux2, uy2 = x, y, x + bw, y + bh
                    for bx, by, bbw, bbh in near_all_vessels:
                        ux1, uy1, ux2, uy2 = min(ux1, bx), min(uy1, by), max(ux2, bx + bbw), max(uy2, by + bbh)

                    target_shelf: Optional[PixelRect] = None
                    lsi = st.get("last_touched_shelf_idx")
                    if lsi is not None and 0 <= int(lsi) < len(shelf_rects):
                        target_shelf = shelf_rects[int(lsi)]
                    elif shelf_rects:
                        pcx = x + bw * 0.5
                        target_shelf = min(shelf_rects, key=lambda r: abs((r[0] + r[2] * 0.5) - pcx))

                    if target_shelf is not None:
                        sx_t, sy_t, sw_t, sh_t = target_shelf
                        if bh < 0.35 * float(h_img):
                            reach_r = max(120, int(bh * 1.5))
                            sx1 = max(sx_t, x - reach_r)
                            sy1 = max(sy_t, y - reach_r // 2)
                            sx2 = min(sx_t + sw_t, x + bw + reach_r)
                            sy2 = min(sy_t + sh_t, y + bh + reach_r // 2)
                            if sx2 > sx1 and sy2 > sy1:
                                ux1 = min(ux1, sx1)
                                uy1 = min(uy1, sy1)
                                ux2 = max(ux2, sx2)
                                uy2 = max(uy2, sy2)
                        elif (sw_t * sh_t) <= 0.45 * float(w_img * h_img):
                            ux1 = min(ux1, sx_t)
                            uy1 = min(uy1, sy_t)
                            ux2 = max(ux2, sx_t + sw_t)
                            uy2 = max(uy2, sy_t + sh_t)
                        else:
                            ux1 = min(ux1, sx_t + sw_t // 3)
                            ux2 = max(ux2, sx_t + (2 * sw_t) // 3)
                            uy2 = max(uy2, sy_t + sh_t)

                    pad_x, pad_y = max(35, int((ux2 - ux1) * 0.25)), max(25, int((uy2 - uy1) * 0.12))
                    cx1, cy1 = max(0, ux1 - pad_x), max(0, uy1 - pad_y)
                    cx2, cy2 = min(w_img, ux2 + pad_x), min(h_img, uy2 + pad_y)
                    prev_u = st.get("union_crop_rect")
                    if prev_u is None:
                        st["union_crop_rect"] = (cx1, cy1, max(1, cx2 - cx1), max(1, cy2 - cy1))
                    else:
                        ux_p, uy_p, uw_p, uh_p = prev_u
                        nx1 = min(ux_p, cx1)
                        ny1 = min(uy_p, cy1)
                        nx2 = max(ux_p + uw_p, cx2)
                        ny2 = max(uy_p + uh_p, cy2)
                        st["union_crop_rect"] = (nx1, ny1, max(1, nx2 - nx1), max(1, ny2 - ny1))

                    jpg = _encode_jpg(frame_bgr[cy1:cy2, cx1:cx2])
                    if jpg:
                        st["samples"].append((now, jpg, phase_lbl))
                        st["last_samp"] = now
                        if st["first_sample_ts"] is None:
                            st["first_sample_ts"] = now
                            st["first_sample_raw_ts"] = float(raw_ts)
                        if phase_lbl != "RELEASE" and (st["reach_ts"] is None or not st["pre_reach_jpg"]):
                            st["pre_reach_jpg"] = jpg
                            st["pre_reach_ts"] = now

                is_action_phase = phase in ("REACH", "TUCK", "BLADED", "CROUCH")
                phase_changed = is_action_phase and phase != st.get("last_phase")
                sample_interval = self.ACTION_SAMPLE_SEC if is_action_phase else self.SAMPLE_SEC
                if st["in_zone"] and (phase_changed or (now - st["last_samp"]) >= sample_interval or not st["samples"]):
                    _append_sample(phase)
                if st["in_zone"]:
                    st["last_phase"] = phase
                popped_samples = False
                while st["samples"] and (now - st["samples"][0][0]) > self.BUFFER_SEC:
                    st["samples"].popleft()
                    popped_samples = True
                if popped_samples and st["samples"]:
                    st["first_sample_ts"] = st["samples"][0][0]
                    st["first_sample_raw_ts"] = max(0.0, float(st["samples"][0][0]) - self._ts_offset)

                if self.strict_path_b and not self.high_recall_mode:
                    fast_delta_hit = fast_shelf_ready and (
                        tuck_now
                        or bladed_now
                        or crouch_now
                        or cues["in_personal_bag"]
                        or (cues["in_core"] and cues["two_hands_torso"])
                    )
                    has_path_a_cue = tuck_now or bladed_now or crouch_now
                    path_a_corroborated = has_path_a_cue and (
                        st["shelf_delta_confirmed"]
                        or (cues["in_personal_bag"] and st["tuck_hold_sec"] >= 0.45)
                        or (
                            st["tuck_hold_sec"] >= 0.85
                            and cues["two_hands_torso"]
                            and (bladed_now or crouch_now or bladed_frame or crouch_frame)
                        )
                    )
                    path_a_hit = (
                        cd_ok
                        and (((mature or fast_reach_tuck) and path_a_corroborated) or fast_delta_hit)
                        and not cues["in_benign_basket"]
                    )
                else:
                    fast_delta_hit = fast_shelf_ready and (
                        tuck_now
                        or bladed_now
                        or crouch_now
                        or cues["in_personal_bag"]
                        or cues["in_core"]
                        or (cues["occluded"] and bladed_frame)
                    )
                    path_a_hit = (
                        cd_ok
                        and (((mature or fast_reach_tuck) and (tuck_now or bladed_now or crouch_now)) or fast_delta_hit)
                        and not cues["in_benign_basket"]
                    )
                hit = path_a_hit or (path_b_hit and not cues["in_benign_basket"])

                if path_b_hit and not path_a_hit and st["armed_ts"] is None:
                    st["trigger_mode"] = "shelf_free_tuck"
                elif path_a_hit and st["armed_ts"] is None and st.get("trigger_mode") != "carry_delayed":
                    st["trigger_mode"] = "shelf_reach_and_delta"

                if cd_ok and (hit or st["armed_ts"] is not None):
                    for flag, lbl in (
                        (tuck_now, "reach_and_tuck"),
                        (bladed_now, "blading"),
                        (crouch_now, "crouch"),
                        (fast_delta_hit, "shelf_item_removed"),
                        (st.get("trigger_mode") == "carry_delayed" and (tuck_now or bladed_now or crouch_now), "carry_delayed"),
                        (bag_stuff_hit, "bag_stuff"),
                        (garment_hit, "garment_hide"),
                        (crouch_hide_hit, "crouch_hide"),
                    ):
                        if flag and lbl not in st["reasons"]:
                            st["reasons"].append(lbl)
                conceal_active_now = (
                    not reach_now
                    and not cues["in_benign_basket"]
                    and not phone_suppress
                    and (
                        cues["in_personal_bag"]
                        or cues["occluded"]
                        or bladed_frame
                        or crouch_frame
                        or cues["tight_core"]
                    )
                )
                if hit and st["armed_ts"] is None:
                    p_crop = _crop_person(frame_bgr, x, y, bw, bh, w_img, h_img)
                    reid_mod = _load_local("reid_embedder")
                    emb = reid_mod.get_shared_reid_embedder().extract_embedding(p_crop) if p_crop is not None else None
                    inf = reid_mod.is_informative_crop(p_crop)
                    if staff_cache is not None and emb is not None and inf and staff_cache.is_suppressed(self.camera_id, emb, time.monotonic()):
                        st["staff_until"] = now + 180.0
                        self._reset_armed_cycle(st)
                        hit = False
                    else:
                        st["armed_ts"] = now
                        st["last_conceal_ts"] = now
                        st["armed_bag_contact"] = bool(cues["in_personal_bag"])
                        st["episode_bags"].update(st["bags"])
                        st["upper_color_hist"] = compute_upper_color_hist(p_crop)
                        st["reid_embedding"] = emb
                        st["crop_informative"] = inf
                        ov = frame_bgr.copy()
                        cv2.rectangle(ov, (x, y), (x + bw, y + bh), (220, 220, 220), 2)
                        st["peak_ov"] = _encode_jpg(ov, max_dim=768)
                elif st["armed_ts"] is not None:
                    if cues["in_personal_bag"]:
                        st["armed_bag_contact"] = True
                    if reach_now and now > st["armed_ts"]:
                        st["post_arm_reach_frames"] = int(st.get("post_arm_reach_frames") or 0) + 1
                    if conceal_active_now:
                        st["last_conceal_ts"] = now

                if st["armed_ts"] is not None:
                    min_arm_sec = min(self.release_wait_sec, max(0.35, self.release_wait_sec * 0.65))
                    post_quiet_sec = min(1.75, max(0.25, self.release_wait_sec * 0.50))
                    max_arm_sec = min(self.BUFFER_SEC - 2.0, self.release_wait_sec + min(4.0, self.release_wait_sec * 1.15))
                    last_c = float(st["last_conceal_ts"] if st.get("last_conceal_ts") is not None else st["armed_ts"])
                    armed_elapsed = now - float(st["armed_ts"])
                    quiet_elapsed = now - last_c
                    ready_to_release = (
                        (armed_elapsed >= min_arm_sec and quiet_elapsed >= post_quiet_sec)
                        or armed_elapsed >= max_arm_sec
                    )
                    if ready_to_release:
                        recent_disp = st.get("last_dispatch_ts") is not None and (now - float(st["last_dispatch_ts"])) < min(2.0, self.cooldown_sec)
                        if recent_disp or len(st["samples"]) < 2 or self._should_suppress_active_browse(st, strict_mode=(self.strict_path_b and not self.high_recall_mode)):
                            self._reset_armed_cycle(st)
                            self._shelf_delta.clear_episode(tid)
                            confirmed_until = st.get("carried_openly_confirmed_until")
                            if confirmed_until is None or float(confirmed_until) < now:
                                st["has_merchandise_until"] = None
                        else:
                            if st["in_zone"] and (now - st["last_samp"]) >= 0.15:
                                _append_sample("RELEASE")
                            self._dispatch_queue.append(self._build_candidate(st, frame_bgr, "natural_release", zone_names))
                            st["last_dispatch_ts"] = now
                            self._reset_armed_cycle(st)
                            self._shelf_delta.clear_episode(tid)
                            st["cooldown"] = now + self.cooldown_sec

                if st["armed_ts"] is None and st["reach_ts"] is not None and (now - st["reach_ts"]) > self.TUCK_WIN_SEC:
                    st["reach_ts"] = None

            for tid, st in list(self._tracks.items()):
                if tid in seen:
                    continue
                miss = now - st["last_seen"]
                if st["armed_ts"] is not None and miss >= self.ID_LOSS_GRACE_SEC and now >= st["cooldown"]:
                    recent_disp = st.get("last_dispatch_ts") is not None and (now - float(st["last_dispatch_ts"])) < min(2.0, self.cooldown_sec)
                    if not recent_disp and len(st["samples"]) >= 2 and not self._should_suppress_active_browse(st, strict_mode=(self.strict_path_b and not self.high_recall_mode)):
                        self._dispatch_queue.append(self._build_candidate(st, frame_bgr, "id_disappearance", zone_names))
                    self._tracks.pop(tid, None)
                    self._shelf_delta.clear_episode(tid)
                elif miss > 15.0:
                    self._tracks.pop(tid, None)
                    self._shelf_delta.clear_track(tid)

            if self._dispatch_queue:
                grid_out, cand_out = self._dispatch_queue.popleft()
                return grid_out, cand_out, {"tracks": len(seen), "queued": len(self._dispatch_queue), "gate_state": "DISPATCH"}

            return None, None, {
                "tracks": len(seen),
                "queued": 0,
                "gate_state": "ARMED" if any(s["armed_ts"] is not None for s in self._tracks.values()) else "MONITORING",
            }

    def _step_episode_mode(
        self,
        *,
        frame_bgr: np.ndarray,
        raw_ts: float,
        now: float,
        w_img: int,
        h_img: int,
        prepared: List[Tuple[int, Dict[str, Any], PixelRect, Dict[str, Any], List[PixelRect], bool]],
        seen: set[int],
        shelf_rects: List[PixelRect],
        shelf_zone_names: List[str],
        zone_names: List[str],
        staff_cache: Any,
    ) -> Tuple[Optional[np.ndarray], Optional[Dict[str, Any]], Dict[str, Any]]:
        """Episode-based Stage 1: Stop -> Engage (shelf reach or bag) -> Depart/MaxChunk."""
        eff_buf = max(self.BUFFER_SEC, 14.0)
        for tid, st, (x, y, bw, bh), cues, near_all_vessels, in_hr in prepared:
            cx_t, cy_t = x + bw * 0.5, y + bh * 0.5

            if in_hr:
                st["in_zone"] = True
                st["exit_ts"] = None
                if st["enter_ts"] is None:
                    st["enter_ts"] = now
                st["dwell"] = now - st["enter_ts"]
            else:
                if st["exit_ts"] is None:
                    st["exit_ts"] = now
                if (now - st["exit_ts"]) > 0.5:
                    if st["armed_ts"] is not None and now >= st["cooldown"] and len(st["samples"]) >= 2:
                        recent_disp = st.get("last_dispatch_ts") is not None and (now - float(st["last_dispatch_ts"])) < min(2.0, self.cooldown_sec)
                        if not recent_disp:
                            self._dispatch_queue.append(self._build_candidate(st, frame_bgr, "zone_exit", zone_names))
                            st["last_dispatch_ts"] = now
                            st["cooldown"] = now + min(self.cooldown_sec, 12.0)
                    st["in_zone"] = False
                    st["enter_ts"] = None
                    st["dwell"] = 0.0
                    st["path_b_stopped_sec"] = 0.0
                    st["zone_sh"].clear()
                    self._reset_armed_cycle(st)

            dt_frame = 0.35 if st.get("last_ts") is None else min(1.0, max(0.05, now - float(st["last_ts"])))
            st["last_ts"] = now
            spd = float(st.get("norm_speed") or 0.0)
            if st["fc"] >= 2 and spd <= 0.45:
                st["stopped_sec"] = min(60.0, float(st.get("stopped_sec") or 0.0) + dt_frame)
            else:
                st["stopped_sec"] = 0.0
            if st["fc"] >= 2 and spd <= self.path_b_max_speed:
                st["path_b_stopped_sec"] = min(60.0, float(st.get("path_b_stopped_sec") or 0.0) + dt_frame)
            else:
                st["path_b_stopped_sec"] = 0.0

            if st["in_zone"] and st["fc"] >= 2 and spd <= 0.55:
                st["ep_dwell"] = min(60.0, float(st.get("ep_dwell") or 0.0) + dt_frame)
                st["ep_fast_streak"] = 0.0
            else:
                st["ep_fast_streak"] = float(st.get("ep_fast_streak") or 0.0) + dt_frame
                if st["armed_ts"] is None and st["ep_fast_streak"] > 0.5:
                    st["ep_dwell"] = 0.0

            # Shelf reach accumulation with 0.35s grace window
            reach_now = bool(cues["reach_side"])
            ep_reach = float(st.get("ep_reach_sec") or 0.0)
            if reach_now:
                ep_reach += dt_frame
                st["ep_reach_sec"] = ep_reach
                st["ep_reach_miss_ts"] = None
                if st["armed_ts"] is None:
                    if st["reach_ts"] is None:
                        st["reach_ts"] = now
                    st["reach_peak_ts"] = now
                    st["reach_side"] = cues["reach_side"]
                st["has_merchandise_until"] = max(float(st.get("has_merchandise_until") or 0.0), now + self.MERCH_TTL_SEC)
                if (now - float(st["last_pickup_recorded_ts"])) >= 4.0:
                    p_crop = _crop_person(frame_bgr, x, y, bw, bh, w_img, h_img)
                    if p_crop is not None:
                        lsi = st.get("last_touched_shelf_idx")
                        z_lbl = (
                            shelf_zone_names[int(lsi)]
                            if lsi is not None and 0 <= int(lsi) < len(shelf_zone_names)
                            else (shelf_zone_names[0] if shelf_zone_names else (zone_names[0] if zone_names else "aisle"))
                        )
                        self._pickup_events.append({
                            "camera_id": self.camera_id,
                            "track_id": tid,
                            "ts": float(raw_ts),
                            "person_crop_bgr": p_crop,
                            "shelf_zone": z_lbl,
                            "delta_score": 0.0,
                            "upper_color_hist": compute_upper_color_hist(p_crop),
                        })
                        st["last_pickup_recorded_ts"] = now
            elif ep_reach > 0.0:
                miss_ts = st.get("ep_reach_miss_ts")
                if miss_ts is None:
                    st["ep_reach_miss_ts"] = now
                elif (now - float(miss_ts)) > 0.35 and st["armed_ts"] is None and ep_reach < self.episode_reach_hold_sec:
                    st["ep_reach_sec"] = 0.0
                    st["ep_reach_miss_ts"] = None

            # Fresh bag contact accumulation with 0.35s grace window
            fresh_bag = (
                bool(cues["in_personal_bag"])
                and not cues["holding_phone"]
                and not cues["in_benign_basket"]
                and spd <= 0.35
            )
            ep_bag = float(st.get("ep_bag_sec") or 0.0)
            if fresh_bag:
                ep_bag += dt_frame
                st["ep_bag_sec"] = ep_bag
                st["ep_bag_miss_ts"] = None
            elif ep_bag > 0.0:
                b_miss = st.get("ep_bag_miss_ts")
                if b_miss is None:
                    st["ep_bag_miss_ts"] = now
                elif (now - float(b_miss)) > 0.35:
                    st["ep_bag_sec"] = 0.0
                    st["ep_bag_miss_ts"] = None

            # Corridor engagement when camera has no shelf zones (bag or sustained tight_core only)
            corridor_active = (
                not shelf_rects
                and not cues["holding_phone"]
                and not cues["in_benign_basket"]
                and not st["has_store_vessel"]
                and spd <= 0.30
                and (
                    cues["in_personal_bag"]
                    or cues["tight_core"]
                )
            )
            ep_corr = float(st.get("ep_corridor_sec") or 0.0)
            if corridor_active:
                ep_corr += dt_frame
                st["ep_corridor_sec"] = ep_corr
                st["ep_corridor_miss_ts"] = None
            elif ep_corr > 0.0:
                c_miss = st.get("ep_corridor_miss_ts")
                if c_miss is None:
                    st["ep_corridor_miss_ts"] = now
                elif (now - float(c_miss)) > 0.35:
                    st["ep_corridor_sec"] = 0.0
                    st["ep_corridor_miss_ts"] = None

            is_staff_suppressed = float(st.get("staff_until") or 0.0) > now
            cd_ok = (now >= st["cooldown"]) and (not is_staff_suppressed)
            has_merch_active = st["has_merchandise_until"] is not None and now <= float(st["has_merchandise_until"])
            if (
                not cd_ok
                and st.get("carry_escalation_ready")
                and has_merch_active
                and st["armed_ts"] is None
                and now >= float(st.get("carry_escalation_not_before") or 0.0)
            ):
                if fresh_bag and not reach_now:
                    if st["carry_escalation_since"] is None:
                        st["carry_escalation_since"] = now
                    elif (now - float(st["carry_escalation_since"])) >= self.CARRY_ESCALATION_HOLD_SEC:
                        st["cooldown"] = now
                        cd_ok = True
                        st["carry_escalation_ready"] = False
                        st["carry_escalation_since"] = None
                else:
                    st["carry_escalation_since"] = None

            ep_dwell = float(st.get("ep_dwell") or 0.0)
            ep_reach = float(st.get("ep_reach_sec") or 0.0)
            ep_bag = float(st.get("ep_bag_sec") or 0.0)
            ep_corr = float(st.get("ep_corridor_sec") or 0.0)

            engaged = False
            mode_lbl = "shelf_episode"
            if cd_ok and st["armed_ts"] is None and st["in_zone"] and st["fc"] >= self.MIN_FRAMES:
                if shelf_rects:
                    engaged = (
                        (ep_dwell >= self.episode_min_dwell_sec and ep_reach >= self.episode_reach_hold_sec)
                        or (ep_dwell >= min(self.episode_min_dwell_sec, 1.2) and ep_bag >= 0.50)
                    )
                    mode_lbl = "shelf_episode"
                else:
                    engaged = (
                        float(st.get("path_b_stopped_sec") or 0.0) >= max(self.episode_min_dwell_sec, 2.5)
                        and (ep_bag >= 0.50 or ep_corr >= 0.80)
                    )
                    mode_lbl = "shelf_free_tuck"

            phase = (
                "STAFF" if is_staff_suppressed else
                "TUCK" if ep_bag >= 0.50 else
                "REACH" if reach_now else
                "POST" if st["armed_ts"] is not None else
                "PRE" if ep_dwell < self.episode_min_dwell_sec else
                "BROWSE"
            )

            def _append_ep_sample(phase_lbl: str) -> None:
                ux1, uy1, ux2, uy2 = x, y, x + bw, y + bh
                for bx, by, bbw, bbh in near_all_vessels:
                    ux1, uy1, ux2, uy2 = min(ux1, bx), min(uy1, by), max(ux2, bx + bbw), max(uy2, by + bbh)
                pad_x, pad_y = max(35, int((ux2 - ux1) * 0.25)), max(25, int((uy2 - uy1) * 0.12))
                cx1, cy1 = max(0, ux1 - pad_x), max(0, uy1 - pad_y)
                cx2, cy2 = min(w_img, ux2 + pad_x), min(h_img, uy2 + pad_y)
                prev_u = st.get("union_crop_rect")
                if prev_u is None:
                    st["union_crop_rect"] = (cx1, cy1, max(1, cx2 - cx1), max(1, cy2 - cy1))
                else:
                    ux_p, uy_p, uw_p, uh_p = prev_u
                    st["union_crop_rect"] = (
                        min(ux_p, cx1), min(uy_p, cy1),
                        max(1, max(ux_p + uw_p, cx2) - min(ux_p, cx1)),
                        max(1, max(uy_p + uh_p, cy2) - min(uy_p, cy1)),
                    )
                jpg = _encode_jpg(frame_bgr[cy1:cy2, cx1:cx2])
                if jpg:
                    st["samples"].append((now, jpg, phase_lbl))
                    st["last_samp"] = now
                    if st["first_sample_ts"] is None:
                        st["first_sample_ts"] = now
                        st["first_sample_raw_ts"] = float(raw_ts)
                    if phase_lbl != "RELEASE" and (st["reach_ts"] is None or not st["pre_reach_jpg"]):
                        st["pre_reach_jpg"] = jpg
                        st["pre_reach_ts"] = now

            is_action = phase in ("REACH", "TUCK", "POST")
            sample_interval = self.ACTION_SAMPLE_SEC if is_action else self.SAMPLE_SEC
            if st["in_zone"] and ((is_action and phase != st.get("last_phase")) or (now - st["last_samp"]) >= sample_interval or not st["samples"]):
                _append_ep_sample(phase)
            if st["in_zone"]:
                st["last_phase"] = phase
            popped_s = False
            while st["samples"] and (now - st["samples"][0][0]) > eff_buf:
                st["samples"].popleft()
                popped_s = True
            if popped_s and st["samples"]:
                st["first_sample_ts"] = st["samples"][0][0]
                st["first_sample_raw_ts"] = max(0.0, float(st["samples"][0][0]) - self._ts_offset)

            if engaged and st["armed_ts"] is None:
                p_crop = _crop_person(frame_bgr, x, y, bw, bh, w_img, h_img)
                reid_mod = _load_local("reid_embedder")
                emb = reid_mod.get_shared_reid_embedder().extract_embedding(p_crop) if p_crop is not None else None
                inf = reid_mod.is_informative_crop(p_crop)
                if staff_cache is not None and emb is not None and inf and staff_cache.is_suppressed(self.camera_id, emb, time.monotonic()):
                    st["staff_until"] = now + 180.0
                    self._reset_armed_cycle(st)
                else:
                    st["armed_ts"] = now
                    st["last_conceal_ts"] = now
                    st["trigger_mode"] = mode_lbl
                    st["ep_anchor"] = (cx_t, cy_t)
                    st["ep_depart_since"] = None
                    st["armed_bag_contact"] = ep_bag >= 0.50
                    st["episode_bags"].update(st["bags"])
                    st["reasons"] = [mode_lbl]
                    if ep_reach >= self.episode_reach_hold_sec and "reach" not in st["reasons"]:
                        st["reasons"].append("reach")
                    if ep_bag >= 0.50 and "bag_stuff" not in st["reasons"]:
                        st["reasons"].append("bag_stuff")
                    st["upper_color_hist"] = compute_upper_color_hist(p_crop)
                    st["reid_embedding"] = emb
                    st["crop_informative"] = inf
                    ov = frame_bgr.copy()
                    cv2.rectangle(ov, (x, y), (x + bw, y + bh), (220, 220, 220), 2)
                    st["peak_ov"] = _encode_jpg(ov, max_dim=768)

            elif st["armed_ts"] is not None:
                if ep_bag >= 0.50:
                    st["armed_bag_contact"] = True
                    if "bag_stuff" not in st["reasons"]:
                        st["reasons"].append("bag_stuff")
                if ep_reach >= self.episode_reach_hold_sec and "reach" not in st["reasons"]:
                    st["reasons"].append("reach")
                st["episode_bags"].update(st["bags"])

                ep_elapsed = now - float(st["armed_ts"])
                ax, ay = st.get("ep_anchor") or (cx_t, cy_t)
                dist_norm = (((cx_t - ax) ** 2 + (cy_t - ay) ** 2) ** 0.5) / max(40.0, float(bh))
                departed = False
                if ep_elapsed >= 1.5 and dist_norm >= self.episode_depart_frac:
                    if st.get("ep_depart_since") is None:
                        st["ep_depart_since"] = now
                    elif (now - float(st["ep_depart_since"])) >= 0.35:
                        departed = True
                else:
                    st["ep_depart_since"] = None

                hit_max = ep_elapsed >= self.episode_max_sec
                if (departed or hit_max) and len(st["samples"]) >= 2:
                    recent_disp = st.get("last_dispatch_ts") is not None and (now - float(st["last_dispatch_ts"])) < min(2.0, self.cooldown_sec)
                    if not recent_disp:
                        if st["in_zone"] and (now - st["last_samp"]) >= 0.15:
                            _append_ep_sample("RELEASE")
                        cause = "episode_departure" if departed else "episode_max_window"
                        self._dispatch_queue.append(self._build_candidate(st, frame_bgr, cause, zone_names))
                        st["last_dispatch_ts"] = now
                        self._reset_armed_cycle(st)
                        st["ep_dwell"] = 0.0
                        st["cooldown"] = now + max(self.cooldown_sec, 30.0)

        for tid, st in list(self._tracks.items()):
            if tid in seen:
                continue
            miss = now - st["last_seen"]
            if st["armed_ts"] is not None and miss >= 1.5 and now >= st["cooldown"]:
                recent_disp = st.get("last_dispatch_ts") is not None and (now - float(st["last_dispatch_ts"])) < min(2.0, self.cooldown_sec)
                if not recent_disp and len(st["samples"]) >= 2:
                    self._dispatch_queue.append(self._build_candidate(st, frame_bgr, "id_disappearance", zone_names))
                self._tracks.pop(tid, None)
            elif miss > 15.0:
                self._tracks.pop(tid, None)

        if self._dispatch_queue:
            grid_out, cand_out = self._dispatch_queue.popleft()
            return grid_out, cand_out, {"tracks": len(seen), "queued": len(self._dispatch_queue), "gate_state": "DISPATCH"}

        return None, None, {
            "tracks": len(seen),
            "queued": 0,
            "gate_state": "ARMED" if any(s["armed_ts"] is not None for s in self._tracks.values()) else "MONITORING",
        }
