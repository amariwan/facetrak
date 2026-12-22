# AGENTS.md — FaceTrak

## Commands (use `just`, venv is `.venv/bin/python`)

- `just setup` — install package editable (`pip install -e .`); extras: `pip install -e ".[full]"` (YOLO/audio/hardware; `picamera2`, `RPi.GPIO` are Linux-only)
- `just run` — Tkinter GUI (`python -m facetrak`); requires display, macOS-oriented
- `just api-serve [port]` — headless REST API, default 8765 (`python -m facetrak.servers.rest`)
- `just mcp-serve` — MCP server over stdio (`python -m facetrak.servers.mcp`)
- `just sim` — pan-tilt simulation, no camera needed
- `just list-faces` / `just forget NAME` / `just clear-faces` — manage `faces/data/*.npy`
- Tests: `tests/{ai,camera,sensors}/` are pure-logic (mocked landmarks/sensors, no hardware). No pytest config in repo; install pytest first: `.venv/bin/pip install pytest`, then `.venv/bin/python -m pytest tests/ -q`. There is no lint/typecheck configured.
- Entry points in `pyproject.toml [project.scripts]`: `facetrak`, `facetrak-mcp`, `facetrak-api`.

## Architecture

- Central orchestrator: `facetrak/core/engine.py` `FaceEngine` — lifecycle `start(cam_idx?) → step()` loop `→ stop()`. GUI (`viz/ui.py` `MainWindow`) and both servers (`servers/mcp.py`, `servers/rest.py`) all drive one engine instance.
- Package boundaries: `core/` (config, engine) · `models/` (detection/track/metrics dataclasses) · `recog/` (YuNet detector, SFace `FaceDatabase`, `FaceTracker` IoU+majority-vote, quality, age/gender) · `analysis/` (MediaPipe blendshapes, liveness) · `camera/` (`from_config()` factory: usb/rtsp/onvif/pi) · `hardware/` (servo serial, MP4 recorder) · `sensors/` (audio/PIR/depth) · `ai/` (YOLO objects, pose, gestures) · `storage/` (SQLite `facetrak.db`: presence/crowd/emotion timeline) · `viz/` (ui, overlay, heatmap, simulation) · `utils/notifier.py`.
- Lazy/heavy loads happen in `FaceEngine.start()`: `analyzer.load_model()`, `age_gender.load()`, `object_detector/pose/gesture.load()`, audio/PIR/depth start — all gated by `*_enabled` config flags (default off). Keep that pattern when adding subsystems: construct in `__init__`, load in `start()`, release in `stop()`, persist flag via `core/config.py` + `save()`.

## Gotchas

- `docs/DEVELOPER.md` is STALE (describes old flat layout `engine.py`/`facedb.py` with HOG+Haar). Trust the code: packaged layout, YuNet detection + SFace 128-d embeddings, cosine matching. Don't follow its file paths.
- `config.json` is auto-created with defaults-merge on load (`core/config.py`); nested keys use dot notation (e.g. `servo.smooth`).
- `recog_threshold` default `0.36`: any value `> 0.5` is silently reset to `0.36` in `FaceEngine.__init__` (`core/engine.py:91-95`).
- Face data lives in `faces/data/*.npy` (not `faces/` root, despite `just list-faces` listing `faces/`). Registration needs ≥3 of up to 20 quality-filtered embeddings (`_MIN_REG_SAMPLES`/`_MAX_SAMPLES`); `register()` clears all track names on success.
- Model files (`.onnx`, `.caffemodel`, `.task`, ~37 MB SFace) auto-download on first `load()` and sit in repo root — never commit new ones, never delete.
- Servo baud mismatch: firmware `facetracker.ino` uses `115200`, but `config.json`/`servo.py` default to `9600`. Set `servo.port` (e.g. `/dev/ttyACM0`) AND baud explicitly when wiring hardware. Protocol: `P<pan>T<tilt>\n` → `OK …`/`ERR`.
- `Notifier` uses macOS-only `osascript`; GUI/notifications don't work headless or on Linux/Pi — use `facetrak-api` / `facetrak-mcp` there. On Pi, set `detect_width: 320` in `config.json` for frame rate.
- `step()` returns `None` when camera not running or frame read fails — servers/tests must handle `None`, not assume a frame.
- `just sync` uses `sed -i ''` (BSD/macOS syntax) — breaks on Linux.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

When the user types `/graphify`, use the installed graphify skill or instructions before doing anything else.

Rules:
- For codebase questions, first run `graphify query "<question>"` when graphify-out/graph.json exists. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- Dirty graphify-out/ files are expected after hooks or incremental updates; dirty graph files are not a reason to skip graphify. Only skip graphify if the task is about stale or incorrect graph output, or the user explicitly says not to use it.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
