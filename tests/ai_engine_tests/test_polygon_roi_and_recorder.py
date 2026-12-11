"""Tests for polygon ROIs, GET /cameras/{id}/tracks endpoint, and standalone training data recorder."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.config import ZoneConfig  # noqa: E402
from ai_engine.rtsp.motion_gate import MotionGate  # noqa: E402
from tools.record_training_data import save_training_sample  # noqa: E402


def test_zone_config_polygon_containment_and_motion_gate():
    z = ZoneConfig(
        name="aisle_poly",
        role="aisle",
        points_norm=[[0.5, 0.0], [1.0, 0.0], [1.0, 1.0]],
    )
    assert len(z.points_norm) == 3
    assert z.rect_norm == [0.5, 0.0, 0.5, 1.0]
    # Point (170, 150) on 320x180 is inside bounding box [160..320, 0..180] but outside upper-right triangle
    assert z.contains_point(170, 150, 320, 180) is False
    assert z.contains_point(290, 40, 320, 180) is True

    mg = MotionGate(diff_thresh=20, ratio_thresh=0.01, tail_sec=0.5)
    base = np.zeros((180, 320, 3), dtype=np.uint8)
    assert mg.check(base, 0.0, [z]) is True
    outside_tri = base.copy()
    outside_tri[140:175, 165:195] = 255
    assert mg.check(outside_tri, 1.0, [z]) is False
    inside_tri = outside_tri.copy()
    inside_tri[20:70, 260:310] = 255
    assert mg.check(inside_tri, 1.5, [z]) is True


def test_training_data_recorder_writes_all_modalities(tmp_path: Path):
    zones = [
        {"name": "shelf_diag", "role": "shelf", "points_norm": [[0.0, 0.0], [0.4, 0.0], [0.0, 0.7]], "rect_norm": [0.0, 0.0, 0.4, 0.7]},
        {"name": "aisle_1", "role": "aisle", "rect_norm": [0.2, 0.1, 0.7, 0.85]},
    ]
    frames_data = []
    for i in range(6):
        fr = np.full((360, 640, 3), 40 + i * 10, dtype=np.uint8)
        cv2.rectangle(fr, (200, 90), (290, 290), (30, 180, 220), -1)
        kps = [[245.0, 100.0 + k * 8.0, 0.9] for k in range(17)]
        kps[9] = [50.0, 50.0, 0.95] if i >= 3 else [215.0, 190.0, 0.95]  # Wrist enters shelf_diag polygon at frame 3
        frames_data.append({
            "ts": 10.0 + i * 0.125,
            "wall_utc": "2026-11-29T09:00:00Z",
            "frame_bgr": fr,
            "tracks": [{"track_id": 7, "bbox": [200, 90, 90, 200], "confidence": 0.92, "phase": "REACH", "armed": False, "keypoints": kps}],
            "bags": [{"Class": "backpack", "Box": [220, 160, 50, 70]}],
            "motion_roi": [180, 70, 240, 240],
        })

    session_dir = tmp_path / "session_test"
    meta = save_training_sample(
        session_dir=session_dir,
        camera_id="cam_28",
        camera_name="Aisle 28",
        track_id=7,
        frames_data=frames_data,
        zones=zones,
        fps=8.0,
        crop_size=256,
        label="concealment",
        capture_source="wardex_api",
        trigger_info={"trigger_mode": "shelf_reach_and_delta"},
    )
    assert meta is not None
    s_dir = session_dir / "samples" / meta["sample_id"]
    assert (s_dir / "raw_full.mp4").is_file()
    assert (s_dir / "person_crop_t7.mp4").is_file()
    assert (s_dir / "tracks_pose.jsonl").is_file()
    assert (s_dir / "skeleton_t7.npz").is_file()
    assert (s_dir / "metadata.json").is_file()
    assert (session_dir / "manifest.jsonl").is_file()

    npz = np.load(s_dir / "skeleton_t7.npz")
    assert npz["keypoints"].shape == (6, 17, 3)
    assert npz["keypoints_px"].shape == (6, 17, 3)
    assert npz["bboxes"].shape == (6, 4)
    assert npz["bag_proximity"].sum() == 6.0
    assert list(npz["roi_flags"][:, 0]) == [1, 1, 1, 1, 1, 1]
    assert list(npz["roi_flags"][:, 1]) == [0, 0, 0, 1, 1, 1]

    loaded_meta = json.loads((s_dir / "metadata.json").read_text(encoding="utf-8"))
    assert loaded_meta["human_label"] == "concealment"
    assert loaded_meta["zones"][0]["points_norm"] == [[0.0, 0.0], [0.4, 0.0], [0.0, 0.7]]
