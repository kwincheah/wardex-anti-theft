from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.apex_bootstrap import ensure_apex_vision_loaded

ensure_apex_vision_loaded()

from apex_vision.sdk.runtime import get_theft_submodule
from ai_engine.config import CameraConfig, ZoneConfig

BehaviorGate = get_theft_submodule("behavior_core").BehaviorGate


def _kps(
    cx: float = 250.0,
    top: float = 80.0,
    h: float = 220.0,
    lw=None,
    rw=None,
    sh_span: float = 48.0,
):
    pts = [[0.0, 0.0, 0.0] for _ in range(17)]
    sy = top + h * 0.23
    hy = top + h * 0.59
    pts[0] = [cx, top + h * 0.08, 0.9]
    pts[5] = [cx - sh_span * 0.5, sy, 0.9]
    pts[6] = [cx + sh_span * 0.5, sy, 0.9]
    pts[7] = [cx - sh_span * 0.65, sy + h * 0.14, 0.9]
    pts[8] = [cx + sh_span * 0.65, sy + h * 0.14, 0.9]
    pts[11] = [cx - 18.0, hy, 0.9]
    pts[12] = [cx + 18.0, hy, 0.9]
    if lw is not None:
        pts[9] = [float(lw[0]), float(lw[1]), 0.92]
    if rw is not None:
        pts[10] = [float(rw[0]), float(rw[1]), 0.92]
    return pts


def test_upper_chest_phone_or_label_reading_does_not_trigger():
    zones = [
        ZoneConfig(name="shelf_left", role="shelf", rect_norm=[0.0, 0.1, 0.22, 0.8]),
        ZoneConfig(name="aisle_main", role="aisle", rect_norm=[0.18, 0.05, 0.72, 0.9]),
    ]
    frame = np.full((360, 640, 3), 75, dtype=np.uint8)
    gate = BehaviorGate(
        "cam_01",
        "Aisle",
        dwell_sec=1.0,
        release_wait_sec=1.0,
        cooldown_sec=25.0,
        zones=zones,
        strict_path_b=True,
    )
    p_box = [215, 80, 70, 220]
    open_kps = _kps(cx=250.0, lw=(195.0, 170.0), rw=(305.0, 170.0))
    # Chest-level hands (reading label / holding phone at sh_cy + 0.25*torso_h -> y ~ 150)
    chest_kps = _kps(cx=250.0, lw=(244.0, 150.0), rw=(256.0, 152.0))

    for ts in (0.0, 0.4, 0.8, 1.2):
        _, c, _ = gate.step(frame, ts, [{"track_id": 1, "bbox": p_box, "keypoints": open_kps}], [])
        assert c is None

    for ts in (1.6, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0):
        _, c, _ = gate.step(frame, ts, [{"track_id": 1, "bbox": p_box, "keypoints": chest_kps}], [])
        assert c is None
    assert gate._tracks[1]["armed_ts"] is None


def test_strided_yolo_phone_latch_suppresses_tuck():
    zones = [
        ZoneConfig(name="shelf_left", role="shelf", rect_norm=[0.0, 0.1, 0.22, 0.8]),
        ZoneConfig(name="aisle_main", role="aisle", rect_norm=[0.18, 0.05, 0.72, 0.9]),
    ]
    frame = np.full((360, 640, 3), 75, dtype=np.uint8)
    gate = BehaviorGate(
        "cam_01",
        "Aisle",
        dwell_sec=0.8,
        release_wait_sec=1.0,
        cooldown_sec=25.0,
        zones=zones,
        strict_path_b=True,
    )
    p_box = [215, 80, 70, 220]
    open_kps = _kps(cx=250.0, lw=(195.0, 170.0), rw=(305.0, 170.0))
    reach_kps = _kps(cx=250.0, lw=(55.0, 145.0), rw=(300.0, 170.0))
    waist_kps = _kps(cx=250.0, lw=(246.0, 195.0), rw=(255.0, 195.0))
    phone_det = [{"Class": "cell phone", "Box": [230, 175, 36, 40]}]

    for ts in (0.0, 0.4, 0.9):
        gate.step(frame, ts, [{"track_id": 2, "bbox": p_box, "keypoints": open_kps}], [])
    for ts in (1.1, 1.35, 1.6):
        gate.step(frame, ts, [{"track_id": 2, "bbox": p_box, "keypoints": reach_kps}], [])
    # Phone detected on stride frame 1.8, then omitted on 2.1..3.2 (bag_infer_stride=3)
    gate.step(frame, 1.8, [{"track_id": 2, "bbox": p_box, "keypoints": waist_kps}], phone_det)
    for ts in (2.1, 2.4, 2.7, 3.0, 3.5):
        _, c, _ = gate.step(frame, ts, [{"track_id": 2, "bbox": p_box, "keypoints": waist_kps}], [])
        assert c is None


def test_walkby_single_frame_shelf_brush_does_not_arm_strict_path_a():
    zones = [
        ZoneConfig(name="shelf_left", role="shelf", rect_norm=[0.0, 0.1, 0.22, 0.8]),
        ZoneConfig(name="aisle_main", role="aisle", rect_norm=[0.18, 0.05, 0.72, 0.9]),
    ]
    frame = np.full((360, 640, 3), 75, dtype=np.uint8)
    gate = BehaviorGate(
        "cam_01",
        "Aisle",
        dwell_sec=0.8,
        release_wait_sec=1.0,
        cooldown_sec=25.0,
        zones=zones,
        strict_path_b=True,
    )
    p_box = [215, 80, 70, 220]
    open_kps = _kps(cx=250.0, lw=(195.0, 170.0), rw=(305.0, 170.0))
    reach_kps = _kps(cx=250.0, lw=(55.0, 145.0), rw=(300.0, 170.0))
    waist_kps = _kps(cx=250.0, lw=(246.0, 195.0), rw=(255.0, 195.0))

    for ts in (0.0, 0.4, 0.9):
        gate.step(frame, ts, [{"track_id": 3, "bbox": p_box, "keypoints": open_kps}], [])
    # Single brief 0.1s brush into shelf ROI (< REACH_HOLD_SEC = 0.35s)
    gate.step(frame, 1.1, [{"track_id": 3, "bbox": p_box, "keypoints": reach_kps}], [])
    gate.step(frame, 1.2, [{"track_id": 3, "bbox": p_box, "keypoints": open_kps}], [])
    assert gate._tracks[3]["reach_ts"] is None
    for ts in (1.5, 2.0, 2.5, 3.5):
        _, c, _ = gate.step(frame, ts, [{"track_id": 3, "bbox": p_box, "keypoints": waist_kps}], [])
        assert c is None


def test_shelf_camera_path_b_requires_reid_for_garment_but_allows_bag_stuff():
    zones = [
        ZoneConfig(name="shelf_left", role="shelf", rect_norm=[0.0, 0.1, 0.22, 0.8]),
        ZoneConfig(name="aisle_main", role="aisle", rect_norm=[0.18, 0.05, 0.72, 0.9]),
    ]
    frame = np.full((360, 640, 3), 75, dtype=np.uint8)
    p_box = [215, 80, 70, 220]
    open_kps = _kps(cx=250.0, lw=(195.0, 170.0), rw=(305.0, 170.0))
    waist_kps = _kps(cx=250.0, lw=(246.0, 195.0), rw=(255.0, 195.0))

    # 1. Garment hide without ReID pickup match on shelf camera is blocked in strict_path_b=True
    gate_g = BehaviorGate("cam_s", "Aisle", dwell_sec=0.8, release_wait_sec=0.8, cooldown_sec=25.0, zones=zones, strict_path_b=True)
    for ts in (0.0, 0.5, 1.0):
        gate_g.step(frame, ts, [{"track_id": 4, "bbox": p_box, "keypoints": open_kps}], [])
    for ts in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
        _, c, _ = gate_g.step(frame, ts, [{"track_id": 4, "bbox": p_box, "keypoints": waist_kps}], [])
        assert c is None

    # 2. Sustained bag_stuff (>= 0.75s) on shelf camera still triggers
    gate_b = BehaviorGate("cam_s2", "Aisle", dwell_sec=0.8, release_wait_sec=0.8, cooldown_sec=25.0, zones=zones, strict_path_b=True)
    bag_det = [{"Class": "backpack", "Box": [230, 165, 60, 85]}]
    bag_kps = _kps(cx=250.0, lw=(195.0, 170.0), rw=(260.0, 195.0))
    for ts in (0.0, 0.5, 1.0):
        gate_b.step(frame, ts, [{"track_id": 5, "bbox": p_box, "keypoints": open_kps}], bag_det)
    dispatched = None
    for ts in (1.5, 1.85, 2.35, 3.2, 4.0):
        _, c, _ = gate_b.step(frame, ts, [{"track_id": 5, "bbox": p_box, "keypoints": bag_kps if ts <= 2.35 else open_kps}], bag_det if ts <= 2.35 else [])
        if c is not None:
            dispatched = c
            break
    assert dispatched is not None
    assert "bag_stuff" in dispatched["behaviors"]


def test_reid_benign_cooldown_is_camera_scoped_and_expires():
    reid_mod = get_theft_submodule("reid_embedder")
    cache = reid_mod.StaffSuppressionCache(ttl_sec=600.0)
    emb = np.zeros(128, dtype=np.float32)
    emb[0] = 1.0

    cache.record_staff("cam_01", emb, ts=100.0, reason="benign_cooldown", ttl_sec=60.0)
    assert cache.is_suppressed("cam_01", emb, now_ts=120.0) is True
    assert cache.is_suppressed("cam_02", emb, now_ts=120.0) is False
    assert cache.is_suppressed("cam_01", emb, now_ts=165.0) is False
    assert CameraConfig(camera_id="c1").cooldown_sec == 25.0


def test_reid_has_reid_match_fails_closed_on_non_informative_crops():
    beh_mod = get_theft_submodule("behavior_core")
    pool = beh_mod.RecentPickupsPool(ttl_sec=120.0, max_entries=8)
    # Non-informative flat crop -> must fail closed (never match anyone)
    flat_crop = np.full((120, 60, 3), 128, dtype=np.uint8)
    pool.record_pickup(camera_id="cam_01", track_id=1, ts=100.0, person_crop_bgr=flat_crop)
    q_emb = np.ones(128, dtype=np.float32)
    q_emb /= np.linalg.norm(q_emb)
    assert pool.has_reid_match(105.0, q_emb, query_informative=True, min_reid_sim=0.50) is False
    assert pool.has_reid_match(105.0, q_emb, query_informative=False, min_reid_sim=0.50) is False


def test_perspective_shrink_upright_walking_does_not_trigger_crouch_hide():
    zones = [
        ZoneConfig(name="shelf_left", role="shelf", rect_norm=[0.0, 0.1, 0.22, 0.8]),
        ZoneConfig(name="aisle_main", role="aisle", rect_norm=[0.18, 0.05, 0.72, 0.9]),
    ]
    frame = np.full((360, 640, 3), 75, dtype=np.uint8)
    gate = BehaviorGate("cam_c", "Aisle", dwell_sec=0.8, release_wait_sec=0.8, cooldown_sec=25.0, zones=zones, strict_path_b=True)

    def upright_kps(cx: float, top: float, h: float):
        pts = _kps(cx=cx, top=top, h=h, lw=(cx - 6.0, top + h * 0.45), rw=(cx + 6.0, top + h * 0.45))
        # Upright knees well below hips
        pts[13] = [cx - 12.0, top + h * 0.80, 0.9]
        pts[14] = [cx + 12.0, top + h * 0.80, 0.9]
        return pts

    for i, ts in enumerate((0.0, 0.4, 0.8, 1.2)):
        gate.step(frame, ts, [{"track_id": 11, "bbox": [215, 80, 70, 220], "keypoints": upright_kps(250.0, 80.0, 220.0)}], [])

    # Bounding box height shrinks by 30% due to perspective/occlusion while knees stay upright
    for ts in (1.6, 2.0, 2.4, 2.8, 3.2, 3.6):
        _, c, _ = gate.step(frame, ts, [{"track_id": 11, "bbox": [222, 146, 56, 154], "keypoints": upright_kps(250.0, 146.0, 154.0)}], [])
        assert c is None
    assert gate._tracks[11]["armed_ts"] is None


def test_vivid_blue_store_basket_handbag_suppresses_bag_stuff():
    zones = [
        ZoneConfig(name="shelf_left", role="shelf", rect_norm=[0.0, 0.1, 0.22, 0.8]),
        ZoneConfig(name="aisle_main", role="aisle", rect_norm=[0.18, 0.05, 0.72, 0.9]),
    ]
    frame = np.full((360, 640, 3), 75, dtype=np.uint8)
    # Vivid blue plastic store basket held below waist (BGR = 220, 90, 20)
    frame[200:265, 225:295] = (220, 90, 20)
    gate = BehaviorGate("cam_bk", "Aisle", dwell_sec=0.8, release_wait_sec=0.8, cooldown_sec=25.0, zones=zones, strict_path_b=True)
    p_box = [215, 80, 70, 220]
    open_kps = _kps(cx=250.0, lw=(195.0, 170.0), rw=(305.0, 170.0))
    basket_kps = _kps(cx=250.0, lw=(195.0, 170.0), rw=(260.0, 225.0))
    coco_basket_det = [{"Class": "handbag", "Box": [225, 200, 70, 65]}]

    for ts in (0.0, 0.4, 0.9):
        gate.step(frame, ts, [{"track_id": 21, "bbox": p_box, "keypoints": open_kps}], coco_basket_det)
    for ts in (1.3, 1.7, 2.1, 2.5, 3.0, 3.5):
        _, c, _ = gate.step(frame, ts, [{"track_id": 21, "bbox": p_box, "keypoints": basket_kps}], coco_basket_det)
        assert c is None
    assert gate._tracks[21]["has_store_vessel"] is True


def test_unchanged_shelf_delta_suppresses_shelf_reach_in_strict_mode():
    beh_mod = get_theft_submodule("behavior_core")
    st_unchanged = {
        "trigger_mode": "shelf_reach_and_delta",
        "shelf_delta_confirmed": False,
        "shelf_delta_status": "unchanged",
        "shelf_delta_score": 0.0,
        "armed_bag_contact": False,
        "post_arm_reach_frames": 0,
    }
    assert beh_mod.BehaviorGate._should_suppress_active_browse(st_unchanged, strict_mode=True) is True
    assert beh_mod.BehaviorGate._should_suppress_active_browse(st_unchanged, strict_mode=False) is False

    st_bag = dict(st_unchanged, armed_bag_contact=True)
    assert beh_mod.BehaviorGate._should_suppress_active_browse(st_bag, strict_mode=True) is False


def test_strict_minimal_user_prompt_no_leakage():
    vlm_mod = get_theft_submodule("vlm_core")
    expected = (
        "Review this ~10-second CCTV clip for shoplifting or concealment.\n"
        "Track the main shopper's hands, whether any store item leaves a shelf/display, and its final destination "
        "(returned to shelf, store basket/cart, carried openly, or concealed into personal bag/pocket/clothing).\n"
        "Evaluate objectively and return ONLY the JSON object."
    )
    sys_p, usr_p = vlm_mod.build_vlm_prompts({"camera_name": "UNV Channel 13", "zone_names": ["Checkout"], "trigger_mode": "shelf_free_tuck"})
    assert usr_p == expected
    assert "UNV Channel 13" not in usr_p
    assert "Checkout" not in usr_p
    assert "hand_target_area" in sys_p


def test_narrow_aisle_occluded_and_bladed_turn_does_not_trigger():
    zones = [
        ZoneConfig(name="shelf_left", role="shelf", rect_norm=[0.0, 0.1, 0.25, 0.8]),
        ZoneConfig(name="aisle_main", role="aisle", rect_norm=[0.20, 0.05, 0.70, 0.9]),
    ]
    frame = np.full((360, 640, 3), 80, dtype=np.uint8)
    gate = BehaviorGate("cam_24", "Channel 24", dwell_sec=0.8, release_wait_sec=0.8, cooldown_sec=60.0, zones=zones, strict_path_b=True)
    p_box = [220, 80, 70, 220]
    wide_open = _kps(cx=255.0, lw=(195.0, 170.0), rw=(315.0, 170.0))
    reach_shelf = _kps(cx=255.0, lw=(120.0, 150.0), rw=(295.0, 175.0))

    # Build wide shoulder baseline, then reach toward shelf
    for ts in (0.0, 0.4, 0.8, 1.2):
        gate.step(frame, ts, [{"track_id": 254, "bbox": p_box, "keypoints": wide_open}], [])
    for ts in (1.6, 2.0):
        gate.step(frame, ts, [{"track_id": 254, "bbox": p_box, "keypoints": reach_shelf}], [])

    # Turn sideways/back in narrow aisle: narrow shoulders + one occluded wrist, no bag, no shelf delta
    turned = _kps(cx=255.0, lw=(252.0, 180.0), rw=(256.0, 180.0))
    turned[5] = [245.0, 125.0, 0.9]
    turned[6] = [265.0, 125.0, 0.9]
    turned[10][2] = 0.05  # far wrist occluded
    for ts in (2.4, 2.8, 3.2, 3.6, 4.0, 4.4, 4.8, 5.2):
        _, cand, _ = gate.step(frame, ts, [{"track_id": 254, "bbox": p_box, "keypoints": turned}], [])
        assert cand is None


def test_static_standing_in_core_after_reach_does_not_trigger_carry_delayed():
    zones = [
        ZoneConfig(name="shelf_left", role="shelf", rect_norm=[0.0, 0.1, 0.25, 0.8]),
        ZoneConfig(name="aisle_main", role="aisle", rect_norm=[0.20, 0.05, 0.70, 0.9]),
    ]
    frame = np.full((360, 640, 3), 80, dtype=np.uint8)
    gate = BehaviorGate("cam_25", "Channel 25", dwell_sec=0.8, release_wait_sec=0.8, cooldown_sec=60.0, zones=zones, strict_path_b=True)
    p_box = [220, 80, 70, 220]
    wide_open = _kps(cx=255.0, lw=(195.0, 170.0), rw=(315.0, 170.0))
    reach_shelf = _kps(cx=255.0, lw=(120.0, 150.0), rw=(295.0, 175.0))
    static_core = _kps(cx=255.0, lw=(248.0, 175.0), rw=(262.0, 175.0))

    for ts in (0.0, 0.4, 0.8, 1.2):
        gate.step(frame, ts, [{"track_id": 290, "bbox": p_box, "keypoints": wide_open}], [])
    gate.step(frame, 1.6, [{"track_id": 290, "bbox": p_box, "keypoints": reach_shelf}], [])

    # Wait past TUCK_WIN_SEC (12s) with completely static wrists in core -> carry_delayed must NOT fire
    dispatched = None
    for ts in [2.0 + i * 0.5 for i in range(32)]:
        _, cand, _ = gate.step(frame, ts, [{"track_id": 290, "bbox": p_box, "keypoints": static_core}], [])
        if cand is not None:
            dispatched = cand
            break
    assert dispatched is None


def test_personal_bag_concealment_triggers_with_high_priority():
    zones = [
        ZoneConfig(name="shelf_left", role="shelf", rect_norm=[0.0, 0.1, 0.25, 0.8]),
        ZoneConfig(name="aisle_main", role="aisle", rect_norm=[0.20, 0.05, 0.70, 0.9]),
    ]
    frame = np.full((360, 640, 3), 80, dtype=np.uint8)
    gate = BehaviorGate("cam_01", "Channel 1", dwell_sec=0.8, release_wait_sec=0.6, cooldown_sec=60.0, zones=zones, strict_path_b=True)
    p_box = [220, 80, 70, 220]
    bag_det = [{"Class": "backpack", "Box": [240, 160, 48, 60]}]
    wide_open = _kps(cx=255.0, lw=(195.0, 170.0), rw=(315.0, 170.0))
    reach_shelf = _kps(cx=255.0, lw=(120.0, 150.0), rw=(295.0, 175.0))
    into_bag = _kps(cx=255.0, lw=(258.0, 185.0), rw=(264.0, 185.0))

    for ts in (0.0, 0.4, 0.8, 1.2):
        gate.step(frame, ts, [{"track_id": 1, "bbox": p_box, "keypoints": wide_open}], bag_det)
    gate.step(frame, 1.6, [{"track_id": 1, "bbox": p_box, "keypoints": reach_shelf}], bag_det)

    dispatched = None
    for ts in (2.0, 2.4, 2.8, 3.2, 3.6, 4.0, 4.4, 4.8):
        _, cand, _ = gate.step(frame, ts, [{"track_id": 1, "bbox": p_box, "keypoints": into_bag}], bag_det)
        if cand is not None:
            dispatched = cand
            break
    assert dispatched is not None
    assert dispatched["high_priority"] is True


def test_vlm_worker_daily_budget_hourly_cap_and_quiet_hours():
    from datetime import datetime, timedelta, timezone
    vlm_mod = get_theft_submodule("vlm_core")
    gmt8 = timezone(timedelta(hours=8))

    assert vlm_mod._in_quiet_hours_gmt8("00:00-07:00", datetime(2026, 11, 30, 3, 30, tzinfo=gmt8)) is True
    assert vlm_mod._in_quiet_hours_gmt8("00:00-07:00", datetime(2026, 11, 30, 14, 0, tzinfo=gmt8)) is False
    assert vlm_mod._in_quiet_hours_gmt8("23:00-06:00", datetime(2026, 11, 30, 23, 30, tzinfo=gmt8)) is True

    cfg = vlm_mod.VlmRuntimeConfig(
        provider="gemini",
        daily_vlm_budget=10,
        max_low_priority_per_cam_per_hour=2,
        quiet_hours_gmt8="",
    )
    worker = vlm_mod.VlmWorker(cfg, on_verdict=lambda *a: None, on_error=lambda *a: None)
    try:
        # dry_run always bypasses budget
        assert worker._should_drop_for_budget(cfg, {"camera_id": "c1", "high_priority": False}, "dry_run") is None

        # Per-camera low-priority hourly soft cap (max=2)
        assert worker._should_drop_for_budget(cfg, {"camera_id": "c1", "high_priority": False}, "gemini") is None
        assert worker._should_drop_for_budget(cfg, {"camera_id": "c1", "high_priority": False}, "gemini") is None
        assert worker._should_drop_for_budget(cfg, {"camera_id": "c1", "high_priority": False}, "gemini") == "cam_hourly_low_priority_cap"

        # High-priority bypasses per-cam low-priority cap
        assert worker._should_drop_for_budget(cfg, {"camera_id": "c1", "high_priority": True}, "gemini") is None

        # Push daily_count to 80% reserve (8/10): low-priority dropped, high-priority allowed until 10/10
        worker._daily_count = 8
        assert worker._should_drop_for_budget(cfg, {"camera_id": "c2", "high_priority": False}, "gemini") == "daily_vlm_budget_reserve"
        assert worker._should_drop_for_budget(cfg, {"camera_id": "c2", "high_priority": True}, "gemini") is None
        assert worker._should_drop_for_budget(cfg, {"camera_id": "c2", "high_priority": True}, "gemini") is None
        assert worker._should_drop_for_budget(cfg, {"camera_id": "c2", "high_priority": True}, "gemini") == "daily_vlm_budget_exhausted"
    finally:
        worker.stop()
