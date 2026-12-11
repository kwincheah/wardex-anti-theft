from __future__ import annotations

import json
from pathlib import Path
import sys
from unittest.mock import MagicMock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.apex_bootstrap import ensure_apex_vision_loaded

ensure_apex_vision_loaded()

from apex_vision.core import dl_engine
from apex_vision.sdk import runtime
from apex_vision.sdk.runtime import get_theft_submodule
from ai_engine.config import VlmConfig


def _fake_ring_frames():
    frames = []
    for i in range(4):
        img = np.full((120, 160, 3), 40 + i * 30, dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", img)
        assert ok
        frames.append((float(i) * 0.25, buf.tobytes()))
    return frames


def test_resolve_onnx_device_supports_directml_when_cuda_missing(monkeypatch):
    import onnxruntime as ort

    monkeypatch.setattr(dl_engine, "_ensure_gpu_dlls_preloaded", lambda: None)
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])

    providers_auto, gpu_auto = dl_engine.resolve_onnx_device("auto")
    assert gpu_auto is True
    assert providers_auto == ["DmlExecutionProvider", "CPUExecutionProvider"]

    providers_cuda, gpu_cuda = dl_engine.resolve_onnx_device("cuda:0")
    assert gpu_cuda is True
    assert providers_cuda == [("DmlExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]


def test_get_device_capabilities_reports_dml_and_gtx1050_fallback_hint(monkeypatch):
    monkeypatch.setattr(
        runtime,
        "get_onnx_execution_capabilities",
        lambda: {
            "available_providers": ["DmlExecutionProvider", "CPUExecutionProvider"],
            "cuda_available": False,
            "tensorrt_available": False,
            "dml_available": True,
        },
    )
    monkeypatch.setattr(runtime, "resolve_onnx_device", lambda _dev: (["DmlExecutionProvider", "CPUExecutionProvider"], True))
    monkeypatch.setattr(runtime, "_probe_nvidia_smi_gpu_name", lambda: "NVIDIA GeForce GTX 1050")

    caps = runtime.get_device_capabilities()
    assert caps["using_gpu"] is True
    assert caps["resolved_device"] == "dml"
    assert caps["onnx_dml_available"] is True
    assert caps["gpu_name"] == "NVIDIA GeForce GTX 1050"
    assert caps["fallback_note"] == ""

    # Now simulate CPU-only onnxruntime while nvidia-smi sees GTX 1050
    monkeypatch.setattr(
        runtime,
        "get_onnx_execution_capabilities",
        lambda: {
            "available_providers": ["CPUExecutionProvider"],
            "cuda_available": False,
            "tensorrt_available": False,
            "dml_available": False,
        },
    )
    monkeypatch.setattr(runtime, "resolve_onnx_device", lambda _dev: (["CPUExecutionProvider"], False))
    caps_cpu = runtime.get_device_capabilities()
    assert caps_cpu["using_gpu"] is False
    assert caps_cpu["resolved_device"] == "cpu"
    assert "NVIDIA GeForce GTX 1050" in caps_cpu["fallback_note"]
    assert "onnxruntime-directml" in caps_cpu["fallback_note"]


def test_openrouter_gemini_sends_video_url_and_non_gemini_sends_images(monkeypatch):
    vlm_core = get_theft_submodule("vlm_core")
    ring = _fake_ring_frames()
    grid = np.zeros((200, 300, 3), dtype=np.uint8)
    _, ref_buf = cv2.imencode(".jpg", np.full((80, 80, 3), 120, dtype=np.uint8))
    ref_bytes = ref_buf.tobytes()

    captured = []

    def fake_post(url, headers=None, json=None, timeout=None):
        captured.append((url, json))
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": '{"person_detected": true, "object_seen_in_hand": "none", "action_near_bag_or_pocket": false, "item_removed_from_shelf": "no", "visible_destination": "unclear", "likely_personal_object": false, "staff_or_byob_indicator": false, "behavior_category": "regular_browsing", "confidence_score": 0.1, "justification": "ok"}'
                    },
                }
            ]
        }
        return resp

    import requests

    monkeypatch.setattr(requests, "post", fake_post)

    # 1. OpenRouter + Gemini model sends data:video/mp4;base64,... via video_url (+ reference sheet image_url)
    cfg_gem = VlmConfig(provider="openrouter", model_name="google/gemini-2.5-flash", api_key="or-test", use_native_video=True)
    res1 = vlm_core.call_cloud_vlm(
        cfg=cfg_gem,
        system_prompt="sys",
        user_prompt="usr",
        grid_bgr=grid,
        sequence_frames=[ref_bytes],
        ring_frames=ring,
        has_reference_sheet=True,
    )
    assert res1["behavior_category"] == "regular_browsing"
    assert len(captured) == 1
    url1, payload1 = captured[0]
    assert url1 == "https://openrouter.ai/api/v1/chat/completions"
    content1 = payload1["messages"][1]["content"]
    assert any(p.get("type") == "video_url" and p["video_url"]["url"].startswith("data:video/mp4;base64,") for p in content1)
    assert any(p.get("type") == "image_url" and p["image_url"]["url"].startswith("data:image/jpeg;base64,") for p in content1)

    # 2. OpenRouter + GPT-4o-mini sends JPEG frames only (no video_url)
    captured.clear()
    cfg_gpt = VlmConfig(provider="openrouter", model_name="openai/gpt-4o-mini", api_key="or-test", use_native_video=True)
    vlm_core.call_cloud_vlm(
        cfg=cfg_gpt,
        system_prompt="sys",
        user_prompt="usr",
        grid_bgr=grid,
        sequence_frames=[ref_bytes],
        ring_frames=ring,
        has_reference_sheet=False,
    )
    assert len(captured) == 1
    content2 = captured[0][1]["messages"][1]["content"]
    assert not any(p.get("type") == "video_url" for p in content2)
    assert any(p.get("type") == "image_url" for p in content2)


def test_openrouter_video_falls_back_to_jpegs_on_http_400(monkeypatch):
    vlm_core = get_theft_submodule("vlm_core")
    ring = _fake_ring_frames()
    grid = np.zeros((200, 300, 3), dtype=np.uint8)
    _, f_buf = cv2.imencode(".jpg", np.full((80, 80, 3), 90, dtype=np.uint8))

    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(json)
        content = json["messages"][1]["content"]
        resp = MagicMock()
        if any(p.get("type") == "video_url" for p in content):
            resp.status_code = 400
            resp.text = "video_url unsupported for this route"
            resp.json.return_value = {"error": {"message": "video_url unsupported"}}
            return resp
        resp.status_code = 200
        resp.json.return_value = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": '{"person_detected": true, "object_seen_in_hand": "none", "action_near_bag_or_pocket": false, "item_removed_from_shelf": "no", "visible_destination": "unclear", "likely_personal_object": false, "staff_or_byob_indicator": false, "behavior_category": "regular_browsing", "confidence_score": 0.12, "justification": "fallback ok"}'
                    },
                }
            ]
        }
        return resp

    import requests

    monkeypatch.setattr(requests, "post", fake_post)
    cfg_gem = VlmConfig(provider="openrouter", model_name="google/gemini-2.5-flash", api_key="or-test", use_native_video=True)
    res = vlm_core.call_cloud_vlm(
        cfg=cfg_gem,
        system_prompt="sys",
        user_prompt="usr",
        grid_bgr=grid,
        sequence_frames=[f_buf.tobytes()],
        ring_frames=ring,
        has_reference_sheet=False,
    )
    assert res["behavior_category"] == "regular_browsing"
    assert len(calls) >= 2
    assert any(p.get("type") == "video_url" for p in calls[0]["messages"][1]["content"])
    assert not any(p.get("type") == "video_url" for p in calls[-1]["messages"][1]["content"])


def test_media_resolution_and_thinking_level_payloads(monkeypatch):
    vlm_core = get_theft_submodule("vlm_core")
    ring = _fake_ring_frames()
    grid = np.zeros((200, 300, 3), dtype=np.uint8)
    _, f_buf = cv2.imencode(".jpg", np.full((80, 80, 3), 90, dtype=np.uint8))

    sent = []

    def fake_post(url, headers=None, json=None, timeout=None):
        sent.append((url, json))
        resp = MagicMock()
        resp.status_code = 200
        if "generateContent" in url:
            resp.json.return_value = {
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "parts": [
                                {
                                    "text": '{"person_detected": true, "object_seen_in_hand": "none", "action_near_bag_or_pocket": false, "item_removed_from_shelf": "no", "visible_destination": "unclear", "likely_personal_object": false, "staff_or_byob_indicator": false, "behavior_category": "regular_browsing", "confidence_score": 0.1, "justification": "ok"}'
                                }
                            ]
                        },
                    }
                ]
            }
        else:
            resp.json.return_value = {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": '{"person_detected": true, "object_seen_in_hand": "none", "action_near_bag_or_pocket": false, "item_removed_from_shelf": "no", "visible_destination": "unclear", "likely_personal_object": false, "staff_or_byob_indicator": false, "behavior_category": "regular_browsing", "confidence_score": 0.1, "justification": "ok"}'
                        },
                    }
                ]
            }
        return resp

    import requests

    monkeypatch.setattr(requests, "post", fake_post)

    # 1. Gemini 3+ native video: mediaResolution=MEDIA_RESOLUTION_HIGH + thinkingLevel=high
    cfg3 = VlmConfig(
        provider="gemini",
        model_name="gemini-3.5-flash-lite",
        api_key="gem-test",
        use_native_video=True,
        media_resolution="high",
        thinking_level="high",
    )
    vlm_core.call_cloud_vlm(
        cfg=cfg3, system_prompt="sys", user_prompt="usr", grid_bgr=grid, sequence_frames=[f_buf.tobytes()], ring_frames=ring
    )
    gen3 = sent[-1][1]["generationConfig"]
    assert gen3["mediaResolution"] == "MEDIA_RESOLUTION_HIGH"
    assert gen3["thinkingConfig"] == {"thinkingLevel": "high"}

    # 2. Gemini 2.5 native video: mediaResolution=MEDIA_RESOLUTION_LOW + thinkingBudget=2048 for medium
    cfg25 = VlmConfig(
        provider="gemini",
        model_name="gemini-2.5-flash",
        api_key="gem-test",
        use_native_video=True,
        media_resolution="low",
        thinking_level="medium",
    )
    vlm_core.call_cloud_vlm(
        cfg=cfg25, system_prompt="sys", user_prompt="usr", grid_bgr=grid, sequence_frames=[f_buf.tobytes()], ring_frames=ring
    )
    gen25 = sent[-1][1]["generationConfig"]
    assert gen25["mediaResolution"] == "MEDIA_RESOLUTION_LOW"
    assert gen25["thinkingConfig"] == {"thinkingBudget": 2048}

    # 3. OpenRouter reasoning.enabled=false for off, reasoning.effort=high for high, image_url.detail=low
    cfg_or_off = VlmConfig(
        provider="openrouter",
        model_name="openai/gpt-4o-mini",
        api_key="or-test",
        use_native_video=False,
        media_resolution="low",
        thinking_level="off",
    )
    vlm_core.call_cloud_vlm(
        cfg=cfg_or_off, system_prompt="sys", user_prompt="usr", grid_bgr=grid, sequence_frames=[f_buf.tobytes()]
    )
    p_or_off = sent[-1][1]
    assert p_or_off["reasoning"] == {"enabled": False}
    img_parts = [p for p in p_or_off["messages"][1]["content"] if p.get("type") == "image_url"]
    assert img_parts[0]["image_url"]["detail"] == "low"

    cfg_or_hi = VlmConfig(
        provider="openrouter",
        model_name="google/gemini-2.5-flash",
        api_key="or-test",
        use_native_video=True,
        media_resolution="high",
        thinking_level="high",
    )
    vlm_core.call_cloud_vlm(
        cfg=cfg_or_hi, system_prompt="sys", user_prompt="usr", grid_bgr=grid, sequence_frames=[f_buf.tobytes()], ring_frames=ring
    )
    assert sent[-1][1]["reasoning"] == {"effort": "high"}
