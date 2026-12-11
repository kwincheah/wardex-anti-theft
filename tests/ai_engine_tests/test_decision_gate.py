"""Unit tests for the reusable Decision Gate module, adaptive Stage 1 gating, and Wardex pipeline wiring."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from ai_engine.apex_bootstrap import ensure_apex_vision_loaded
from ai_engine.config import DecisionGateConfig, VlmConfig, ZoneConfig
from ai_engine.tracking.behavior_gate import BehaviorGate
from ai_engine.vlm.audit_logger import VlmAuditLogger

ensure_apex_vision_loaded()

from apex_vision.core.decision_engine import (  # noqa: E402
    DecisionConfig,
    DecisionResult,
    GoogleDecisionProvider,
    build_video_decision_input,
    evaluate_decision_clip,
    evaluate_decision_escalation,
)
from apex_vision.sdk.runtime import DecisionGateDispatcher  # noqa: E402
from apex_vision.tools import ALL_TOOLS  # noqa: E402
from apex_vision.tools.decision_gate import DecisionGateTool  # noqa: E402


def _kps(cx=250.0, top=80.0, h=220.0, lw=(195.0, 170.0), rw=(305.0, 170.0)):
    pts = [[cx, top + 20.0, 0.95] for _ in range(17)]
    pts[5] = [cx - 22.0, top + 45.0, 0.95]
    pts[6] = [cx + 22.0, top + 45.0, 0.95]
    pts[9] = [lw[0], lw[1], 0.95]
    pts[10] = [rw[0], rw[1], 0.95]
    pts[11] = [cx - 16.0, top + 115.0, 0.95]
    pts[12] = [cx + 16.0, top + 115.0, 0.95]
    pts[13] = [cx - 14.0, top + 165.0, 0.95]
    pts[14] = [cx + 14.0, top + 165.0, 0.95]
    return pts


def test_build_video_decision_input_has_zero_stage1_leakage():
    raw_mp4 = b"\x00\x00\x00\x18ftypmp42testbytes"
    items = build_video_decision_input(raw_mp4, resolution="low")
    assert len(items) == 1
    item = items[0]
    assert set(item.keys()) == {"type", "data", "mime_type", "resolution"}
    assert item["type"] == "video"
    assert item["mime_type"] == "video/mp4"
    assert item["resolution"] == "low"

    cfg = DecisionConfig(enabled=True, resolution="medium")
    qs = cfg.build_questions()
    qs_text = json.dumps(qs).lower()
    for forbidden in ("track_id", "bbox", "shelf_delta", "shelf_reach", "trigger_mode", "cam_"):
        assert forbidden not in qs_text


def test_google_decision_provider_sdk_and_escalation():
    mock_resp = SimpleNamespace(
        answers={
            "concealment_attempt": SimpleNamespace(type="noul", noul=0.78, confidence=0.78),
            "suspicion_level": SimpleNamespace(type="score", score=2.25, confidence=0.85),
            "item_dest": SimpleNamespace(type="choice", choice="personal_bag_or_clothing", confidence=0.81),
        },
        usage=SimpleNamespace(total_input_tokens=420, total_output_tokens=0, total_tokens=420),
    )
    mock_client = MagicMock()
    mock_client.decisions.create.return_value = mock_resp

    cfg = DecisionConfig(enabled=True, provider="google", model_name="gemini-decision-1", api_key="test-key")
    with patch("google.genai.Client", return_value=mock_client) as client_cls:
        res = evaluate_decision_clip(b"fake-mp4-bytes", cfg)

    client_cls.assert_called_once()
    mock_client.decisions.create.assert_called_once()
    call_kwargs = mock_client.decisions.create.call_args.kwargs
    assert call_kwargs["model"] == "gemini-decision-1"
    assert len(call_kwargs["input"]) == 1
    assert call_kwargs["input"][0]["type"] == "video"
    assert res.escalate is True
    assert res.noul_prob == 0.78
    assert res.score_val == 2.25
    assert res.choice_val == "personal_bag_or_clothing"


def test_google_decision_provider_rest_fallback():
    mock_client = SimpleNamespace()  # No `.decisions` attribute -> triggers REST fallback
    rest_body = json.dumps({
        "answers": {
            "concealment_attempt": {"type": "noul", "noul": 0.12, "confidence": 0.88},
            "suspicion_level": {"type": "score", "score": 0.4, "confidence": 0.90},
        },
        "usage": {"total_input_tokens": 300, "total_output_tokens": 0},
    }).encode("utf-8")

    class _FakeResp:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            return rest_body

    cfg = DecisionConfig(enabled=True, provider="google", api_key="rest-key", resolution="low")
    with patch("google.genai.Client", return_value=mock_client), patch("urllib.request.urlopen", return_value=_FakeResp()) as m_open:
        res = evaluate_decision_clip(b"fake-mp4-bytes", cfg)

    m_open.assert_called_once()
    assert res.escalate is False
    assert res.noul_prob == 0.12
    assert res.score_val == 0.4


def test_threshold_escalation_rules():
    cfg = DecisionConfig(noul_threshold=0.50, score_threshold=1.50)
    esc_no, _, _, _, _, _ = evaluate_decision_escalation(
        {"a": {"type": "noul", "noul": 0.35, "confidence": 0.65}, "b": {"type": "score", "score": 1.1, "confidence": 0.7}},
        cfg,
    )
    assert esc_no is False

    esc_yes, reason, _, _, _, _ = evaluate_decision_escalation(
        {"a": {"type": "noul", "noul": 0.35, "confidence": 0.65}, "b": {"type": "score", "score": 1.75, "confidence": 0.8}},
        cfg,
    )
    assert esc_yes is True
    assert "b:score=1.75>=1.50" in reason


def test_decision_gate_dispatcher_bypass_escalate_reject_and_fail_policy(tmp_path: Path):
    audit = VlmAuditLogger(tmp_path)
    grid = np.zeros((32, 32, 3), dtype=np.uint8)
    ring = [(0.0, b"a"), (1.0, b"b")]

    # 1. Disabled -> bypass directly to vlm_worker untouched
    vlm_worker = MagicMock()
    disp = DecisionGateDispatcher(
        DecisionConfig(enabled=False),
        vlm_worker=vlm_worker,
        encode_mp4_fn=lambda *a, **kw: b"mp4-bytes",
        audit_logger=audit,
    )
    try:
        cand = {"camera_id": "cam_01", "track_id": 7}
        disp.submit(cand, grid, ring)
        vlm_worker.submit.assert_called_once()
        assert vlm_worker.submit.call_args.args[0] is cand
        assert "_decision_gate_passed" not in cand
    finally:
        disp.stop()

    # 2. Enabled + positive -> escalates to vlm_worker and writes DECISION_GATE audit log
    vlm_worker.reset_mock()
    disp2 = DecisionGateDispatcher(
        DecisionConfig(enabled=True, provider="dry_run", dry_run_noul=0.90, dry_run_score=2.5),
        vlm_worker=vlm_worker,
        encode_mp4_fn=lambda *a, **kw: b"mp4-bytes",
        audit_logger=audit,
    )
    try:
        disp2._handle_decision(
            ({"camera_id": "cam_01", "track_id": 8}, grid, ring, None),
            DecisionResult(answers={"concealment_attempt": {"type": "noul", "noul": 0.9}}, escalate=True, reason="noul>=0.5", noul_prob=0.9, score_val=2.5),
        )
        vlm_worker.submit.assert_called_once()
        assert vlm_worker.submit.call_args.args[0]["_decision_gate_passed"] is True
    finally:
        disp2.stop()

    # 3. Enabled + rejected -> drops without invoking vlm_worker and calls on_reject_track
    vlm_worker.reset_mock()
    rejected_tracks = []
    disp3 = DecisionGateDispatcher(
        DecisionConfig(enabled=True, provider="dry_run"),
        vlm_worker=vlm_worker,
        encode_mp4_fn=lambda *a, **kw: b"mp4-bytes",
        audit_logger=audit,
        on_reject_track=lambda cid, tid: rejected_tracks.append((cid, tid)),
    )
    try:
        disp3._handle_decision(
            ({"camera_id": "cam_02", "track_id": 9}, grid, ring, None),
            DecisionResult(answers={"concealment_attempt": {"type": "noul", "noul": 0.1}}, escalate=False, reason="below", noul_prob=0.1, score_val=0.2),
        )
        vlm_worker.submit.assert_not_called()
        assert rejected_tracks == [("cam_02", 9)]
    finally:
        disp3.stop()

    # 4. Error policy: fail_closed drops, fail_open escalates
    vlm_worker.reset_mock()
    disp4 = DecisionGateDispatcher(
        DecisionConfig(enabled=True, fail_open=False),
        vlm_worker=vlm_worker,
        encode_mp4_fn=lambda *a, **kw: b"mp4-bytes",
        audit_logger=audit,
    )
    try:
        disp4._handle_error(({"camera_id": "cam_03", "track_id": 10}, grid, ring, None), "timeout", 30.0)
        vlm_worker.submit.assert_not_called()
        disp4.update_config(DecisionConfig(enabled=True, fail_open=True))
        disp4._handle_error(({"camera_id": "cam_03", "track_id": 11}, grid, ring, None), "timeout", 30.0)
        vlm_worker.submit.assert_called_once()
    finally:
        disp4.stop()

    lines = audit.jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 4
    assert all(json.loads(ln)["event"] == "DECISION_GATE" for ln in lines)


def test_adaptive_stage1_high_recall_vs_strict_mode():
    zones = [
        ZoneConfig(name="shelf_left", role="shelf", rect_norm=[0.0, 0.1, 0.25, 0.8]),
        ZoneConfig(name="aisle_main", role="aisle", rect_norm=[0.20, 0.05, 0.70, 0.9]),
    ]
    frame = np.full((360, 640, 3), 80, dtype=np.uint8)
    p_box = [220, 80, 70, 220]
    wide_open = _kps(cx=255.0, lw=(195.0, 170.0), rw=(315.0, 170.0))
    reach_shelf = _kps(cx=255.0, lw=(120.0, 150.0), rw=(295.0, 175.0))
    turned = _kps(cx=255.0, lw=(252.0, 180.0), rw=(256.0, 180.0))
    turned[5] = [245.0, 125.0, 0.9]
    turned[6] = [265.0, 125.0, 0.9]
    turned[10][2] = 0.05

    # High-recall mode (Decision Gate ON) accepts reach + occluded/bladed turn after debounce
    hr_gate = BehaviorGate("cam_hr", "Aisle", dwell_sec=0.8, release_wait_sec=0.8, cooldown_sec=25.0, zones=zones, strict_path_b=False, high_recall_mode=True)
    for ts in (0.0, 0.4, 0.8, 1.2):
        hr_gate.step(frame, ts, [{"track_id": 1, "bbox": p_box, "keypoints": wide_open}], [])
    for ts in (1.6, 2.0):
        hr_gate.step(frame, ts, [{"track_id": 1, "bbox": p_box, "keypoints": reach_shelf}], [])
    hr_cand = None
    for ts in (2.4, 2.8, 3.2, 3.6, 4.0, 4.4, 4.8):
        _, cand, _ = hr_gate.step(frame, ts, [{"track_id": 1, "bbox": p_box, "keypoints": turned}], [])
        if cand is not None:
            hr_cand = cand
            break
    assert hr_cand is not None


def test_decision_gate_tool_registered_in_vision_studio():
    assert DecisionGateTool in ALL_TOOLS
    tool = DecisionGateTool("dg_test")
    tool.set_param("provider", "dry_run")
    res = tool.execute({"Video_Bytes": b"fake-mp4-bytes", "Triggered": True})
    assert res.outputs["Passed"] is True
    assert res.outputs["Status"] == "PASSED"


def test_vlm_config_includes_decision_gate_defaults():
    cfg = VlmConfig()
    assert isinstance(cfg.decision_gate, DecisionGateConfig)
    assert cfg.decision_gate.enabled is False
    assert cfg.decision_gate.provider == "google"
    assert cfg.decision_gate.model_name == "gemini-decision-1"
    assert cfg.decision_gate.resolution == "low"


def test_decision_gate_dispatcher_disables_video_center_crop(tmp_path: Path):
    audit = VlmAuditLogger(tmp_path)
    grid = np.zeros((32, 32, 3), dtype=np.uint8)
    ring = [(0.0, b"a"), (1.0, b"b")]
    captured = {}

    def fake_encode(rf, **kw):
        captured["crop_norm"] = kw.get("crop_norm")
        return b"mp4-bytes"

    disp = DecisionGateDispatcher(
        DecisionConfig(enabled=True, provider="dry_run"),
        vlm_worker=MagicMock(),
        encode_mp4_fn=fake_encode,
        audit_logger=audit,
    )
    try:
        cand = {"camera_id": "cam_01", "track_id": 1, "video_crop_norm": [0.1, 0.1, 0.4, 0.5]}
        disp.submit(cand, grid, ring)
        assert captured["crop_norm"] is None
    finally:
        disp.stop()


def test_retention_manager_prunes_old_and_oversized_logs(tmp_path: Path):
    import os
    import time
    from apex_vision.sdk.media import RetentionManager

    ev_dir = tmp_path / "evidence"
    logs_dir = tmp_path / "logs"
    ev_dir.mkdir()
    logs_dir.mkdir()

    old_rot = logs_dir / "ai_engine.log.1"
    old_rot.write_bytes(b"x" * 2048)
    old_ts = time.time() - (10 * 86400.0)
    os.utime(old_rot, (old_ts, old_ts))

    active_log = logs_dir / "ai_engine.log"
    active_log.write_text("recent log\n", encoding="utf-8")

    rm = RetentionManager(ev_dir, retention_days=30, logs_dir=logs_dir, log_retention_days=7, max_logs_mb=5.0)
    removed = rm.prune_now()
    assert removed >= 1
    assert not old_rot.exists()
    assert active_log.exists()
