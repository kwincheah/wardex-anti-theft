"""CLI & FastAPI ASGI entrypoint for Wardex headless AI engine."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import faulthandler
import logging
import os
from pathlib import Path
import threading
from typing import Optional

from fastapi import FastAPI
import uvicorn

from .api.routes import build_router
from .api.ws_events import EventBroadcaster
from .config import AppConfig, load_config, mask_rtsp_url
from .inference.gpu_scheduler import EngineOrchestrator

os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
os.environ.setdefault("OPENCV_VIDEOIO_PRIORITY_MSMF", "0")


def create_app(
    *,
    config_path: str | Path,
    base_dir: Optional[str | Path] = None,
    config_override: Optional[AppConfig] = None,
    solution_path: Optional[str | Path] = None,
    data_dir: Optional[str | Path] = None,
) -> FastAPI:
    cfg_path = Path(config_path)
    env_data_dir = os.environ.get("WARDEX_DATA_DIR", "").strip()
    resolved_data_dir = (
        Path(data_dir)
        if data_dir is not None
        else (Path(env_data_dir) if env_data_dir else cfg_path.parent)
    )
    sol_path = Path(solution_path) if solution_path is not None else (resolved_data_dir / "wardex.apex")
    root_dir = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent.parent
    broadcaster = EventBroadcaster()
    state: dict = {"orch": None, "server": None}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        broadcaster.bind_loop(asyncio.get_running_loop())
        cfg = config_override if config_override is not None else load_config(cfg_path)
        for cam in cfg.cameras:
            logging.getLogger("wardex").info("Configured camera %s (%s) url=%s zones=%d", cam.camera_id, cam.name, mask_rtsp_url(cam.rtsp_url), len(cam.zones))
        orch = EngineOrchestrator(cfg, root_dir, broadcaster, solution_path=sol_path, data_dir=resolved_data_dir)
        state["orch"] = orch
        orch.start()
        try:
            yield
        finally:
            orch.stop()

    def trigger_shutdown() -> None:
        srv = state.get("server")
        if srv is not None:
            threading.Timer(0.1, lambda: setattr(srv, "should_exit", True)).start()

    app = FastAPI(title="Wardex AI Engine", version="1.0.0", lifespan=lifespan)
    app.state.wardex = state
    app.include_router(
        build_router(
            get_orchestrator=lambda: state["orch"],
            get_broadcaster=lambda: broadcaster,
            get_config_path=lambda: cfg_path,
            trigger_shutdown=trigger_shutdown,
        )
    )
    return app


def main() -> int:
    try:
        faulthandler.enable()
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="Wardex Multi-Stream AI Engine (Apex Vision Runtime)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8700)
    parser.add_argument("--data-dir", default=None, help="Mutable runtime data directory (cameras.json, wardex.apex, evidence, logs)")
    parser.add_argument("--config", default=None)
    parser.add_argument("--solution", default=None, help="Path to multi-flow wardex.apex solution file")
    args = parser.parse_args()

    default_data_dir = (
        Path(args.data_dir)
        if args.data_dir
        else (
            Path(os.environ["WARDEX_DATA_DIR"])
            if os.environ.get("WARDEX_DATA_DIR", "").strip()
            else (Path(__file__).resolve().parent.parent / "runtime_data")
        )
    )
    cfg_path = args.config if args.config else str(default_data_dir / "cameras.json")

    GMT_PLUS_8 = timezone(timedelta(hours=8))
    logging.Formatter.converter = lambda *_args: datetime.now(GMT_PLUS_8).timetuple()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    for noisy_logger in (
        "uvicorn.access",
        "httpx",
        "httpcore",
        "urllib3",
        "google_genai",
        "PIL",
        "matplotlib",
    ):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)
    app = create_app(config_path=cfg_path, solution_path=args.solution, data_dir=default_data_dir)
    config = uvicorn.Config(app, host=args.host, port=args.port, log_level="warning", access_log=False)
    server = uvicorn.Server(config)
    app.state.wardex["server"] = server
    server.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
