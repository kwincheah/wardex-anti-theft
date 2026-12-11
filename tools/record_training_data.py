"""Standalone On-Demand Action-Recognition Training Data Recorder for Wardex.

Runs ONLY when explicitly launched by the user. Never started automatically by Wardex.
Supports:
  - Piggybacking on a running Wardex AI engine (zero extra RTSP/YOLO load) via HTTP + WebSocket
  - Direct RTSP / local video fallback using Wardex's ONNX Pose + BoT-SORT + BehaviorGate
  - Event-triggered recording (pre/post buffer around Stage 1 / VLM events + manual hotkeys)
  - Continuous segmented recording for staged demos or negative-data collection
"""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import queue
import re
import sys
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import cv2
import numpy as np
import requests

WARDEX_ROOT = Path(__file__).resolve().parent.parent
if str(WARDEX_ROOT) not in sys.path:
    sys.path.insert(0, str(WARDEX_ROOT))

from ai_engine.config import AppConfig, load_config, mask_rtsp_url  # noqa: E402

_PERSONAL_BAG_CLASSES = {"backpack", "handbag", "suitcase", "tote bag", "tote", "purse", "bag"}


def _safe_slug(val: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_\-]+", "_", str(val or "").strip())
    return s.strip("_") or "unlabeled"


def _pt_in_zone_dict(px: float, py: float, zone: Dict[str, Any], w_img: int, h_img: int) -> bool:
    if w_img <= 0 or h_img <= 0:
        return False
    pts_norm = zone.get("points_norm")
    if isinstance(pts_norm, (list, tuple)) and len(pts_norm) >= 3:
        poly = np.array(
            [[int(round(float(p[0]) * w_img)), int(round(float(p[1]) * h_img))] for p in pts_norm if len(p) >= 2],
            dtype=np.int32,
        )
        if len(poly) >= 3:
            return float(cv2.pointPolygonTest(poly, (float(px), float(py)), False)) >= 0.0
    rn = zone.get("rect_norm")
    if isinstance(rn, (list, tuple)) and len(rn) >= 4 and float(rn[2]) > 0 and float(rn[3]) > 0:
        x1 = float(rn[0]) * w_img
        y1 = float(rn[1]) * h_img
        x2 = x1 + float(rn[2]) * w_img
        y2 = y1 + float(rn[3]) * h_img
        return x1 <= px <= x2 and y1 <= py <= y2
    return False


def _select_target_track(frames_data: Sequence[Dict[str, Any]], preferred_tid: int) -> int:
    if preferred_tid > 0:
        for fr in frames_data:
            for tr in fr.get("tracks") or []:
                if int(tr.get("track_id", -1)) == preferred_tid:
                    return preferred_tid
    counts: Dict[int, float] = {}
    for fr in frames_data:
        for tr in fr.get("tracks") or []:
            tid = int(tr.get("track_id", -1))
            bb = tr.get("bbox") or [0, 0, 0, 0]
            if tid >= 0 and len(bb) >= 4:
                counts[tid] = counts.get(tid, 0.0) + max(1.0, float(bb[2]) * float(bb[3]))
    if not counts:
        return max(0, int(preferred_tid))
    return max(counts.items(), key=lambda kv: kv[1])[0]


def _boxes_close(b1: Sequence[float], b2: Sequence[float], margin: float = 36.0) -> bool:
    x1, y1, w1, h1 = [float(v) for v in b1[:4]]
    x2, y2, w2, h2 = [float(v) for v in b2[:4]]
    return not (x1 + w1 + margin < x2 or x2 + w2 + margin < x1 or y1 + h1 + margin < y2 or y2 + h2 + margin < y1)


def _write_mp4(frames_bgr: Sequence[np.ndarray], out_path: Path, fps: float) -> Optional[str]:
    if not frames_bgr:
        return None
    h, w = frames_bgr[0].shape[:2]
    if h <= 0 or w <= 0:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for codec in ("avc1", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(out_path), fourcc, max(1.0, float(fps)), (w, h))
        if writer.isOpened():
            for fr in frames_bgr:
                if fr.shape[:2] != (h, w):
                    fr = cv2.resize(fr, (w, h))
                writer.write(fr)
            writer.release()
            if out_path.is_file() and out_path.stat().st_size > 100:
                return str(out_path)
    return None


def save_training_sample(
    *,
    session_dir: Path,
    camera_id: str,
    camera_name: str,
    track_id: int,
    frames_data: Sequence[Dict[str, Any]],
    zones: Sequence[Dict[str, Any]],
    fps: float = 8.0,
    crop_size: int = 384,
    label: str = "unlabeled",
    capture_source: str = "wardex_api",
    trigger_info: Optional[Dict[str, Any]] = None,
    save_frames: bool = False,
) -> Optional[Dict[str, Any]]:
    """Persist raw_full.mp4, person_crop.mp4, tracks_pose.jsonl, skeleton.npz, and metadata.json."""
    if not frames_data:
        return None

    target_tid = _select_target_track(frames_data, track_id)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lbl_slug = _safe_slug(label)
    sample_id = f"{stamp}_{_safe_slug(camera_id)}_t{target_tid}_{lbl_slug}"
    sample_dir = session_dir / "samples" / sample_id
    suffix = 2
    while sample_dir.exists():
        sample_dir = session_dir / "samples" / f"{sample_id}_{suffix}"
        suffix += 1
    sample_dir.mkdir(parents=True, exist_ok=True)

    raw_frames: List[np.ndarray] = []
    crop_frames: List[np.ndarray] = []
    T = len(frames_data)
    kps_norm = np.zeros((T, 17, 3), dtype=np.float32)
    kps_px = np.zeros((T, 17, 3), dtype=np.float32)
    bboxes_norm = np.zeros((T, 4), dtype=np.float32)
    timestamps = np.zeros((T,), dtype=np.float64)
    bag_prox = np.zeros((T,), dtype=np.float32)
    roi_flags = np.zeros((T, 2), dtype=np.uint8)  # [in_aisle_poly, wrist_in_shelf_poly]

    shelf_zones = [z for z in zones if str(z.get("role") or "shelf").lower() == "shelf"]
    aisle_zones = [z for z in zones if str(z.get("role") or "shelf").lower() == "aisle"]

    last_bbox: Optional[List[float]] = None
    smoothed_center: Optional[Tuple[float, float, float]] = None
    pose_jsonl_lines: List[str] = []

    h0, w0 = frames_data[0]["frame_bgr"].shape[:2]
    frames_jpg_dir = sample_dir / "frames"
    if save_frames:
        frames_jpg_dir.mkdir(parents=True, exist_ok=True)

    for idx, item in enumerate(frames_data):
        fr: np.ndarray = item["frame_bgr"]
        h_img, w_img = fr.shape[:2]
        raw_frames.append(fr)
        ts_val = float(item.get("ts") or (idx / max(1.0, fps)))
        timestamps[idx] = ts_val

        tracks = list(item.get("tracks") or [])
        bags = list(item.get("bags") or [])

        # Find target track
        t_match = next((tr for tr in tracks if int(tr.get("track_id", -1)) == target_tid), None)
        if t_match is not None:
            bb = [float(v) for v in (t_match.get("bbox") or [0, 0, 0, 0])[:4]]
            if bb[2] > 0 and bb[3] > 0:
                last_bbox = bb
                bboxes_norm[idx] = [bb[0] / w_img, bb[1] / h_img, bb[2] / w_img, bb[3] / h_img]
            kps = t_match.get("keypoints") or []
            for k_i in range(min(17, len(kps))):
                kp = kps[k_i]
                if isinstance(kp, (list, tuple)) and len(kp) >= 2:
                    kx = float(kp[0])
                    ky = float(kp[1])
                    kc = float(kp[2]) if len(kp) > 2 else 0.9
                    kps_px[idx, k_i] = [kx, ky, kc]
                    kps_norm[idx, k_i] = [kx / max(1.0, float(w_img)), ky / max(1.0, float(h_img)), kc]

            # ROI polygon flags
            if aisle_zones and bb[2] > 0 and bb[3] > 0:
                cx_t, cy_mid, cy_ft = bb[0] + bb[2] * 0.5, bb[1] + bb[3] * 0.55, bb[1] + bb[3] * 0.92
                if any(_pt_in_zone_dict(cx_t, cy_mid, az, w_img, h_img) or _pt_in_zone_dict(cx_t, cy_ft, az, w_img, h_img) for az in aisle_zones):
                    roi_flags[idx, 0] = 1
            elif not aisle_zones:
                roi_flags[idx, 0] = 1

            if shelf_zones:
                for w_idx in (9, 10):
                    if w_idx < len(kps):
                        kp = kps[w_idx]
                        if isinstance(kp, (list, tuple)) and len(kp) >= 2:
                            kc = float(kp[2]) if len(kp) > 2 else 0.9
                            wx, wy = float(kp[0]), float(kp[1])
                            if kc >= 0.30 and (wx > 0 or wy > 0):
                                if any(_pt_in_zone_dict(wx, wy, sz, w_img, h_img) for sz in shelf_zones):
                                    roi_flags[idx, 1] = 1
                                    break

            # Bag proximity
            if bb[2] > 0 and bb[3] > 0:
                margin = max(30.0, bb[2] * 0.25)
                for bg in bags:
                    cls_name = str(bg.get("Class", bg.get("label", ""))).strip().lower()
                    b_box = bg.get("Box") or bg.get("bbox")
                    if b_box and len(b_box) >= 4 and (cls_name in _PERSONAL_BAG_CLASSES or "bag" in cls_name):
                        if _boxes_close(bb, b_box, margin=margin):
                            bag_prox[idx] = 1.0
                            break

        # Stabilized person crop
        crop_box = last_bbox if last_bbox is not None else [w_img * 0.25, h_img * 0.15, w_img * 0.5, h_img * 0.7]
        cx_b = crop_box[0] + crop_box[2] * 0.5
        cy_b = crop_box[1] + crop_box[3] * 0.5
        side_b = max(crop_box[2], crop_box[3]) * 1.35
        if smoothed_center is None:
            smoothed_center = (cx_b, cy_b, side_b)
        else:
            smoothed_center = (
                0.7 * smoothed_center[0] + 0.3 * cx_b,
                0.7 * smoothed_center[1] + 0.3 * cy_b,
                0.75 * smoothed_center[2] + 0.25 * side_b,
            )
        scx, scy, sside = smoothed_center
        half = max(48.0, sside * 0.5)
        x1 = max(0, int(round(scx - half)))
        y1 = max(0, int(round(scy - half)))
        x2 = min(w_img, int(round(scx + half)))
        y2 = min(h_img, int(round(scy + half)))
        patch = fr[y1:y2, x1:x2] if (x2 > x1 + 8 and y2 > y1 + 8) else fr
        crop_resized = cv2.resize(patch, (crop_size, crop_size), interpolation=cv2.INTER_AREA)
        crop_frames.append(crop_resized)

        if save_frames:
            cv2.imwrite(str(frames_jpg_dir / f"frame_{idx:04d}.jpg"), fr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

        pose_jsonl_lines.append(
            json.dumps(
                {
                    "frame_idx": idx,
                    "ts": round(ts_val, 4),
                    "wall_utc": item.get("wall_utc", ""),
                    "frame_w": w_img,
                    "frame_h": h_img,
                    "tracks": tracks,
                    "bags": bags,
                    "motion_roi": item.get("motion_roi", [0, 0, 0, 0]),
                },
                separators=(",", ":"),
            )
        )

    raw_mp4 = _write_mp4(raw_frames, sample_dir / "raw_full.mp4", fps=fps)
    crop_mp4 = _write_mp4(crop_frames, sample_dir / f"person_crop_t{target_tid}.mp4", fps=fps)
    (sample_dir / "tracks_pose.jsonl").write_text("\n".join(pose_jsonl_lines) + "\n", encoding="utf-8")

    np.savez_compressed(
        sample_dir / f"skeleton_t{target_tid}.npz",
        keypoints=kps_norm,
        keypoints_px=kps_px,
        bboxes=bboxes_norm,
        timestamps=timestamps,
        bag_proximity=bag_prox,
        roi_flags=roi_flags,
    )

    meta = {
        "sample_id": sample_dir.name,
        "camera_id": camera_id,
        "camera_name": camera_name,
        "target_track_id": target_tid,
        "human_label": label,
        "capture_source": capture_source,
        "fps": round(float(fps), 2),
        "num_frames": T,
        "frame_dims": [w0, h0],
        "zones": list(zones),
        "trigger_info": trigger_info or {},
        "vlm_verdict": None,
        "files": {
            "raw_full_mp4": Path(raw_mp4).name if raw_mp4 else None,
            "person_crop_mp4": Path(crop_mp4).name if crop_mp4 else None,
            "tracks_pose_jsonl": "tracks_pose.jsonl",
            "skeleton_npz": f"skeleton_t{target_tid}.npz",
        },
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (sample_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    manifest_path = session_dir / "manifest.jsonl"
    with open(manifest_path, "a", encoding="utf-8") as mf:
        mf.write(json.dumps(meta, separators=(",", ":")) + "\n")
    return meta


def _patch_vlm_verdict(sample_dir: Path, verdict: Dict[str, Any]) -> None:
    meta_path = sample_dir / "metadata.json"
    if not meta_path.is_file():
        return
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["vlm_verdict"] = verdict
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    except Exception:
        pass


def _probe_wardex_api(api_base: str) -> bool:
    try:
        r = requests.get(f"{api_base.rstrip('/')}/health", timeout=2.0)
        return r.status_code == 200
    except Exception:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Wardex Standalone Action-Recognition Training Data Recorder")
    parser.add_argument("--mode", choices=["auto", "wardex", "rtsp"], default="auto", help="Capture source mode")
    parser.add_argument("--api", default="http://127.0.0.1:8700", help="Running Wardex AI engine HTTP URL")
    parser.add_argument("--config", default=str(WARDEX_ROOT / "runtime_data" / "cameras.json"), help="Path to cameras.json for RTSP fallback")
    parser.add_argument("--cameras", default="all", help="Comma-separated camera IDs (e.g. cam_24,cam_27) or 'all'")
    parser.add_argument("--capture", choices=["events", "continuous"], default="events", help="Record around triggers/manual hits or continuous segments")
    parser.add_argument("--label", default="unlabeled", help="Default ground-truth class label for recorded samples")
    parser.add_argument("--out", default=str(WARDEX_ROOT / "training_data"), help="Output dataset root directory")
    parser.add_argument("--fps", type=float, default=8.0, help="Target capture FPS (1..15)")
    parser.add_argument("--pre-sec", type=float, default=6.0, help="Seconds before trigger to include")
    parser.add_argument("--post-sec", type=float, default=5.0, help="Seconds after trigger to include")
    parser.add_argument("--clip-sec", type=float, default=15.0, help="Segment duration in continuous mode")
    parser.add_argument("--crop-size", type=int, default=384, help="Square person crop video size")
    parser.add_argument("--save-frames", action="store_true", help="Also export individual JPEG frames")
    parser.add_argument("--max-duration", type=float, default=0.0, help="Optional auto-stop duration in seconds (0 = run until q/Ctrl+C)")
    args = parser.parse_args()

    fps = max(1.0, min(15.0, float(args.fps)))
    api_base = args.api.rstrip("/")
    mode = args.mode
    if mode == "auto":
        mode = "wardex" if _probe_wardex_api(api_base) else "rtsp"

    session_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    session_dir = Path(args.out) / f"session_{session_stamp}"
    session_dir.mkdir(parents=True, exist_ok=True)

    cam_filter = None if args.cameras.strip().lower() == "all" else {c.strip() for c in args.cameras.split(",") if c.strip()}
    stop_evt = threading.Event()
    ring_lock = threading.RLock()
    rings: Dict[str, Deque[Dict[str, Any]]] = {}
    zones_by_cam: Dict[str, List[Dict[str, Any]]] = {}
    cam_names: Dict[str, str] = {}
    pending_jobs: List[Dict[str, Any]] = []
    recent_samples: Deque[Tuple[str, int, float, Path]] = deque(maxlen=64)
    current_label = args.label

    if mode == "wardex":
        r_cams = requests.get(f"{api_base}/cameras", timeout=5.0)
        r_cams.raise_for_status()
        raw_cams = r_cams.json().get("cameras", [])
        active_cams = [
            c for c in raw_cams
            if c.get("enabled", True)
            and not c.get("preview_only", False)
            and (cam_filter is None or c.get("camera_id") in cam_filter)
        ]
        for c in active_cams:
            cid = str(c["camera_id"])
            cam_names[cid] = str(c.get("name") or cid)
            zones_by_cam[cid] = list(c.get("zones") or [])
            rings[cid] = deque(maxlen=max(16, int((args.pre_sec + args.post_sec + 4.0) * fps)))
    else:
        cfg: AppConfig = load_config(args.config)
        active_cams = [
            c for c in cfg.cameras
            if c.enabled
            and not getattr(c, "preview_only", False)
            and (cam_filter is None or c.camera_id in cam_filter)
        ]
        for c in active_cams:
            cam_names[c.camera_id] = c.name
            zones_by_cam[c.camera_id] = [z.model_dump() for z in c.zones]
            rings[c.camera_id] = deque(maxlen=max(16, int((args.pre_sec + args.post_sec + 4.0) * fps)))

    if not active_cams:
        print("No matching active non-preview-only cameras found. Exiting.")
        return 1

    (session_dir / "camera_rois.json").write_text(json.dumps(zones_by_cam, indent=2), encoding="utf-8")
    print(f"[Recorder] Mode={mode} | Capture={args.capture} | Cameras={list(rings.keys())} | Out={session_dir}")
    print("[Recorder] Commands while running: <Enter> = manual capture all | r <cam_id> [label] | l <new_label> | q = quit")

    def _schedule_capture(cam_id: str, tid: int, trigger_info: Dict[str, Any], lbl: str) -> None:
        now = time.monotonic()
        with ring_lock:
            for job in pending_jobs:
                if job["camera_id"] == cam_id and abs(now - job["trigger_mono"]) < 2.0:
                    return
            pending_jobs.append({
                "camera_id": cam_id,
                "track_id": tid,
                "trigger_mono": now,
                "ready_mono": now + max(0.5, float(args.post_sec)),
                "label": lbl,
                "trigger_info": trigger_info,
            })

    # WS listener in Wardex mode
    def _ws_loop() -> None:
        try:
            import websockets.sync.client as ws_client
        except Exception:
            return
        parsed = urlparse(api_base)
        ws_url = f"ws://{parsed.netloc}/ws/events"
        while not stop_evt.is_set():
            try:
                with ws_client.connect(ws_url, open_timeout=3.0) as ws:
                    while not stop_evt.is_set():
                        raw = ws.recv(timeout=1.0)
                        msg = json.loads(raw)
                        etype = str(msg.get("type") or "")
                        pl = msg.get("payload") or {}
                        cid = str(pl.get("camera_id") or "")
                        if cid not in rings:
                            continue
                        tid = int(pl.get("track_id") or 0)
                        if etype in ("STAGE1_TRIGGER", "ALERT") and args.capture == "events":
                            _schedule_capture(cid, tid, {"ws_type": etype, **pl}, current_label)
                        if etype in ("ALERT", "VLM_VERDICT"):
                            with ring_lock:
                                for s_cid, s_tid, s_ts, s_dir in reversed(recent_samples):
                                    if s_cid == cid and (s_tid == tid or tid == 0) and (time.monotonic() - s_ts) <= 30.0:
                                        _patch_vlm_verdict(s_dir, pl)
                                        break
            except TimeoutError:
                continue
            except Exception:
                stop_evt.wait(2.0)

    def _poll_wardex_cam(cam_id: str) -> None:
        period = 1.0 / fps
        sess = requests.Session()
        while not stop_evt.is_set():
            t0 = time.monotonic()
            try:
                r_img = sess.get(f"{api_base}/cameras/{cam_id}/snapshot?overlays=false", timeout=2.5)
                if r_img.status_code == 200 and r_img.content:
                    arr = np.frombuffer(r_img.content, dtype=np.uint8)
                    fr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if fr is not None:
                        telem = {}
                        r_trk = sess.get(f"{api_base}/cameras/{cam_id}/tracks", timeout=1.5)
                        if r_trk.status_code == 200:
                            telem = r_trk.json()
                            if telem.get("zones"):
                                zones_by_cam[cam_id] = telem["zones"]
                        entry = {
                            "mono_ts": time.monotonic(),
                            "ts": float(telem.get("ts") or time.monotonic()),
                            "wall_utc": datetime.now(timezone.utc).isoformat(),
                            "frame_bgr": fr,
                            "tracks": telem.get("tracks") or [],
                            "bags": telem.get("bags") or [],
                            "motion_roi": telem.get("motion_roi") or [0, 0, 0, 0],
                        }
                        with ring_lock:
                            rings[cam_id].append(entry)
            except Exception:
                pass
            dt = time.monotonic() - t0
            stop_evt.wait(max(0.01, period - dt))

    def _run_rtsp_cam(cam_cfg: Any) -> None:
        from apex_vision.core.registry import create_tool_instance
        from apex_vision.sdk import ensure_theft_plugin_loaded
        from ai_engine.tracking.behavior_gate import BehaviorGate

        ensure_theft_plugin_loaded()
        pose_t = create_tool_instance("YOLO Pose", f"rec_pose_{cam_cfg.camera_id}")
        pose_t.set_param("model_path", str(WARDEX_ROOT / "models" / "yolo11n-pose.onnx"))
        bag_t = create_tool_instance("Context Object Detector", f"rec_bag_{cam_cfg.camera_id}")
        bag_t.set_param("model_path", str(WARDEX_ROOT / "models" / "yolo11n.onnx"))
        bot_t = create_tool_instance("BoT-SORT Tracker", f"rec_bot_{cam_cfg.camera_id}")
        bot_t.set_param("frame_rate", int(round(fps)))
        gate = BehaviorGate(
            cam_cfg.camera_id,
            cam_cfg.name,
            dwell_sec=cam_cfg.dwell_sec,
            release_wait_sec=cam_cfg.release_wait_sec,
            cooldown_sec=cam_cfg.cooldown_sec,
            zones=cam_cfg.zones,
            strict_path_b=True,
        )
        cap = cv2.VideoCapture(cam_cfg.rtsp_url)
        period = 1.0 / fps
        while not stop_evt.is_set():
            t0 = time.monotonic()
            ok, fr = cap.read()
            if not ok or fr is None:
                stop_evt.wait(0.25)
                continue
            ts = time.monotonic()
            rp = pose_t.execute({"Image": fr})
            rbg = bag_t.execute({"Image": fr, "Person_Count": rp.outputs["Count"], "Timestamp": ts})
            rb = bot_t.execute({"Image": fr, "Detections": rp.outputs["Detections"], "Keypoints": rp.outputs["Keypoints"]})
            tracks = rb.outputs["Tracks"]
            bags = rbg.outputs["Detections"]
            _, cand, _ = gate.step(fr, ts, tracks, bags)
            entry = {
                "mono_ts": ts,
                "ts": ts,
                "wall_utc": datetime.now(timezone.utc).isoformat(),
                "frame_bgr": fr,
                "tracks": tracks,
                "bags": bags,
                "motion_roi": [0, 0, 0, 0],
            }
            with ring_lock:
                rings[cam_cfg.camera_id].append(entry)
            if cand is not None and args.capture == "events":
                _schedule_capture(cam_cfg.camera_id, int(cand.get("track_id", 0)), cand, current_label)
            dt = time.monotonic() - t0
            stop_evt.wait(max(0.01, period - dt))
        cap.release()

    threads: List[threading.Thread] = []
    if mode == "wardex":
        t_ws = threading.Thread(target=_ws_loop, daemon=True)
        t_ws.start()
        threads.append(t_ws)
        for c in active_cams:
            t = threading.Thread(target=_poll_wardex_cam, args=(str(c["camera_id"]),), daemon=True)
            t.start()
            threads.append(t)
    else:
        for c in active_cams:
            t = threading.Thread(target=_run_rtsp_cam, args=(c,), daemon=True)
            t.start()
            threads.append(t)

    # Non-blocking stdin reader
    cmd_q: queue.Queue[str] = queue.Queue()

    def _stdin_loop() -> None:
        while not stop_evt.is_set():
            try:
                line = sys.stdin.readline()
                if not line:
                    break
                cmd_q.put(line.strip())
            except Exception:
                break

    if sys.stdin and not sys.stdin.closed:
        threading.Thread(target=_stdin_loop, daemon=True).start()

    start_wall = time.monotonic()
    last_cont = start_wall
    saved_count = 0

    try:
        while not stop_evt.is_set():
            now = time.monotonic()
            if args.max_duration > 0 and (now - start_wall) >= args.max_duration:
                break

            while not cmd_q.empty():
                cmd = cmd_q.get_nowait()
                if cmd.lower() in ("q", "quit", "exit"):
                    stop_evt.set()
                    break
                elif cmd.lower().startswith("l "):
                    current_label = cmd[2:].strip() or "unlabeled"
                    print(f"[Recorder] Active label set to: {current_label}")
                elif cmd == "" or cmd.lower().startswith("r"):
                    parts = cmd.split()
                    if len(parts) >= 2 and parts[1] in rings:
                        lbl_use = parts[2] if len(parts) >= 3 else current_label
                        _schedule_capture(parts[1], 0, {"manual": True}, lbl_use)
                        print(f"[Recorder] Scheduled manual capture on {parts[1]} (label={lbl_use})")
                    else:
                        for cid in rings:
                            _schedule_capture(cid, 0, {"manual": True}, current_label)
                        print(f"[Recorder] Scheduled manual capture on all cameras (label={current_label})")

            if args.capture == "continuous" and (now - last_cont) >= max(3.0, float(args.clip_sec)):
                last_cont = now
                for cid in list(rings.keys()):
                    with ring_lock:
                        buf = [e for e in rings[cid] if (now - e["mono_ts"]) <= float(args.clip_sec)]
                    if buf:
                        meta = save_training_sample(
                            session_dir=session_dir,
                            camera_id=cid,
                            camera_name=cam_names.get(cid, cid),
                            track_id=0,
                            frames_data=buf,
                            zones=zones_by_cam.get(cid, []),
                            fps=fps,
                            crop_size=args.crop_size,
                            label=current_label,
                            capture_source=mode,
                            trigger_info={"continuous_segment": True},
                            save_frames=args.save_frames,
                        )
                        if meta:
                            saved_count += 1
                            print(f"[Recorder] Saved continuous sample #{saved_count}: {meta['sample_id']} ({meta['num_frames']} frames)")

            due_jobs: List[Dict[str, Any]] = []
            with ring_lock:
                still: List[Dict[str, Any]] = []
                for job in pending_jobs:
                    if now >= job["ready_mono"]:
                        due_jobs.append(job)
                    else:
                        still.append(job)
                pending_jobs[:] = still

            for job in due_jobs:
                cid = job["camera_id"]
                t_min = job["trigger_mono"] - float(args.pre_sec)
                t_max = job["ready_mono"]
                with ring_lock:
                    buf = [e for e in rings.get(cid, ()) if t_min <= e["mono_ts"] <= t_max]
                if buf:
                    meta = save_training_sample(
                        session_dir=session_dir,
                        camera_id=cid,
                        camera_name=cam_names.get(cid, cid),
                        track_id=int(job["track_id"]),
                        frames_data=buf,
                        zones=zones_by_cam.get(cid, []),
                        fps=fps,
                        crop_size=args.crop_size,
                        label=job["label"],
                        capture_source=mode,
                        trigger_info=job["trigger_info"],
                        save_frames=args.save_frames,
                    )
                    if meta:
                        saved_count += 1
                        s_dir = session_dir / "samples" / meta["sample_id"]
                        with ring_lock:
                            recent_samples.append((cid, int(meta["target_track_id"]), now, s_dir))
                        print(f"[Recorder] Saved sample #{saved_count}: {meta['sample_id']} ({meta['num_frames']} frames)")

            stop_evt.wait(0.25)
    except KeyboardInterrupt:
        pass
    finally:
        stop_evt.set()

    print(f"[Recorder] Stopped. Total samples saved: {saved_count} in {session_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
