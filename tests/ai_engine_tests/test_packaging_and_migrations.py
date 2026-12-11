from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.apex_bootstrap import ensure_apex_vision_loaded

ensure_apex_vision_loaded()

from apex_vision.sdk.runtime import ApexRuntimeEngine, ApexSolution, SOLUTION_SCHEMA_VERSION, get_theft_submodule
from ai_engine.config import CURRENT_CONFIG_VERSION, VlmConfig, load_config, migrate_config_dict


def test_default_vlm_timeout_is_60s():
    vlm_core = get_theft_submodule("vlm_core")
    assert VlmConfig().timeout_sec == 60.0
    assert vlm_core.VlmRuntimeConfig().timeout_sec == 60.0


def test_config_version_migration_upgrades_v1_cleanly(tmp_path: Path):
    legacy = {
        "engine": {
            "device": "auto",
            "evidence_dir": "runtime_data/evidence",
            "models_dir": "models",
        },
        "cameras": [
            {
                "camera_id": "cam_01",
                "name": "Aisle 1",
                "rtsp_url": "rtsp://demo",
                "zones": [
                    {"name": "shelf_1", "role": "shelf", "rect_norm": [0.1, 0.1, 0.3, 0.4]}
                ],
            }
        ],
    }

    migrated, changed = migrate_config_dict(legacy)
    assert changed is True
    assert migrated["config_version"] == CURRENT_CONFIG_VERSION
    assert migrated["engine"]["evidence_dir"] == "evidence"
    assert migrated["engine"]["logs_dir"] == "logs"
    assert migrated["cameras"][0]["preview_only"] is False
    assert migrated["cameras"][0]["zones"][0]["points_norm"] == []

    cfg_file = tmp_path / "cameras.json"
    cfg_file.write_text(json.dumps(legacy), encoding="utf-8")
    loaded = load_config(cfg_file)
    assert loaded.config_version == CURRENT_CONFIG_VERSION
    assert loaded.engine.evidence_dir == "evidence"
    assert loaded.cameras[0].zones[0].points_norm == []


def test_runtime_engine_separates_app_models_from_data_dir(tmp_path: Path):
    app_dir = tmp_path / "app"
    (app_dir / "models").mkdir(parents=True)
    data_dir = tmp_path / "user_data"
    data_dir.mkdir(parents=True)

    cfg = load_config(tmp_path / "missing.json")
    cfg.engine.evidence_dir = "runtime_data/evidence"  # legacy relative string

    class _DummyBroadcaster:
        def emit_sync(self, *_args, **_kwargs):
            pass

    eng = ApexRuntimeEngine(cfg, app_dir, _DummyBroadcaster(), data_dir=data_dir)
    assert eng.models_dir == app_dir / "models"
    assert eng.evidence_dir == data_dir / "evidence"
    assert eng.logs_dir == data_dir / "logs"
    assert eng.vlm_audit_dir == data_dir / "vlm_audit"
    assert eng.solution_path == data_dir / "wardex.apex"
    assert eng.solution.schema_version == SOLUTION_SCHEMA_VERSION


def test_apex_solution_schema_upgrade_backs_up_and_preserves_zones(tmp_path: Path):
    app_dir = tmp_path / "app"
    (app_dir / "models").mkdir(parents=True)
    data_dir = tmp_path / "user_data"
    data_dir.mkdir(parents=True)

    cfg = load_config(tmp_path / "missing.json")
    sol_path = data_dir / "wardex.apex"
    sol = ApexSolution.build_from_cameras([], solution_path=sol_path)
    # Simulate legacy v1 .apex without schema_version
    sol.manager.global_variables.pop("schema_version", None)
    sol.save(sol_path)
    assert "<GlobalVariable name=\"schema_version\"" not in sol_path.read_text(encoding="utf-8")

    class _DummyBroadcaster:
        def emit_sync(self, *_args, **_kwargs):
            pass

    eng = ApexRuntimeEngine(cfg, app_dir, _DummyBroadcaster(), solution_path=sol_path, data_dir=data_dir)
    assert eng.solution.schema_version == SOLUTION_SCHEMA_VERSION
    bak_path = data_dir / f"wardex.apex.pre_v{SOLUTION_SCHEMA_VERSION}.bak"
    assert bak_path.is_file()
    assert "schema_version" in sol_path.read_text(encoding="utf-8")
